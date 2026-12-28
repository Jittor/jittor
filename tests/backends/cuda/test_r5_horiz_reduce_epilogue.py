"""Horizontal trailing reductions and inference-only binary row prologues."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.dispatch import backend_op


pytestmark = pytest.mark.cuda
DTYPES = ("float32", "float16", "bfloat16")


@pytest.fixture(autouse=True)
def strict_cuda():
    capability.require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, use_nvrtc=1, jit_tier="1", backend_fallback="error",
                       cuda_kernel_math="strict", cuda_allow_tf32=0):
        yield


def horizontal(outputs, count):
    before = jt.core._nvrtc_stats()
    with jt.log_capture_scope(log_v=0, log_vprefix="nvrtc_compiler=1000") as logs:
        # Keep unrelated live holders outside this execution batch.
        jt.sync(outputs, True, False)
    after = jt.core._nvrtc_stats()
    assert all(y.location() == "device" for y in outputs)
    hits = [item["msg"] for item in logs if "NVRTC transform reduce" in item["msg"]]
    assert len(hits) == 1 and f"reductions {count}" in hits[0], logs
    assert after[4] == before[4]
    assert after[3] > before[3]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", (128, 257, 4096, 4099))
def test_four_reductions(dtype, width):
    with jt.no_grad():
        a = np.zeros((43, width), np.float32)
        a[:, 0], a[:, 17], a[:, -1] = 2, -3, 5
        x = jt.array(a).cast(dtype).sync()
        out = [x.sum(-1), (x*x).sum(-1), x.max(-1), x.min(-1)]
        horizontal(out, 4)
        for y, ref in zip(out, (4, 38, 5, -3)):
            np.testing.assert_array_equal(y.float32().numpy(), np.full(43, ref))


@pytest.mark.parametrize("dtype", DTYPES)
def test_shared_prologue_and_special_values(dtype):
    with jt.no_grad():
        a = np.ones((37, 7, 256), np.float32)
        a[0, 0, 0] = a[1, -1, -1] = a[2, 3, 47] = np.nan
        a[3], a[4] = -np.inf, np.inf
        x = jt.array(a).cast(dtype).sync()
        z = -x
        out = [z.min([1, 2]), z.max([1, 2])]
        del z
        horizontal(out, 2)
        for y, ref in zip(out, (np.min, np.max)):
            np.testing.assert_array_equal(y.float32().numpy(), ref(-a, axis=(1, 2)))


@pytest.mark.parametrize("dtype", DTYPES)
def test_mean_and_second_moment(dtype):
    with jt.no_grad():
        a = np.full((41, 4096), 0.25, np.float32)
        a[:, 0] = 64.25
        x = jt.array(a).cast(dtype).sync()
        out = [x.mean(-1), (x*x).mean(-1)]
        horizontal(out, 2)
        # Round multiplication at the storage boundary, then accumulate in FP32.
        for y, inp in zip(out, (x, x*x)):
            mean = inp.float32().numpy().mean(-1)
            ref = jt.array(mean).cast(dtype).float32().numpy()
            np.testing.assert_array_equal(y.float32().numpy(), ref)


def test_forwarded_column_sum_cached_shapes():
    with jt.no_grad():
        for rows, cols in ((255, 97), (7, 41), (513, 128)):
            a = np.arange(rows*cols, dtype=np.float32).reshape(rows, cols) % 11
            x = jt.array(a).sync()
            weights = jt.ones((cols, 3)).sync()
            # Keep z alive as a second output via a non-fusible reader.
            z = x*x
            out = [z.sum(0), jt.matmul(z, weights)]
            horizontal(out, 1)
            np.testing.assert_array_equal(out[0].numpy(), (a*a).sum(0))
            np.testing.assert_array_equal(out[1].numpy(), (a*a) @ np.ones((cols, 3)))


def test_nonadjacent_readers_and_limit():
    with jt.no_grad():
        a = np.arange(31*128, dtype=np.float32).reshape(31, 128)
        x = jt.array(a).sync()
        lo = x.min(-1)
        other = x + 1
        hi = x.max(-1)
        horizontal([lo, hi], 2)
        assert not other.is_finished
        np.testing.assert_array_equal(lo.numpy(), a.min(-1))
        np.testing.assert_array_equal(hi.numpy(), a.max(-1))
        np.testing.assert_array_equal(other.numpy(), a + 1)
        with jt.flag_scope(fuse_op_hard_limit=1):
            lo, hi = x.min(-1), x.max(-1)
            with jt.log_capture_scope(log_v=0, log_vprefix="nvrtc_compiler=1000") as logs:
                jt.sync([lo, hi], True)
            assert not any("reductions 2" in item["msg"] for item in logs)
            np.testing.assert_array_equal(lo.numpy(), a.min(-1))
            np.testing.assert_array_equal(hi.numpy(), a.max(-1))


@pytest.mark.parametrize("rtc", (0, 1))
def test_fallback_and_backward(rtc):
    with jt.flag_scope(use_nvrtc=rtc):
        a = np.arange(23*512, dtype=np.float32).reshape(23, 512) % 8
        x = jt.array(a).start_grad().sync()
        s, q = x.sum(-1), (x*x).sum(-1)
        jt.sync([s, q], True)
        np.testing.assert_array_equal(s.numpy(), a.sum(-1))
        np.testing.assert_array_equal(q.numpy(), (a*a).sum(-1))
        np.testing.assert_array_equal(jt.grad((s + q).sum(), x).numpy(), 1 + 2*a)
        # A reduction feeding a second reduction cannot be a sibling.
        x = jt.array(a).sync()
        lo = x.min(-1, keepdims=True)
        hi = (x - lo).max(-1)
        col = x.sum(0)
        jt.sync([lo, hi, col], True)
        np.testing.assert_array_equal(hi.numpy(), np.ptp(a, axis=-1))
        np.testing.assert_array_equal(col.numpy(), a.sum(0))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("width", (128, 1024, 4096))
def test_absorbed_rows(dtype, width):
    with jt.no_grad():
        rng = np.random.default_rng(722)
        x, r, w, b = [jt.array(rng.normal(size=s).astype(np.float32)).cast(dtype).sync()
                      for s in ((37, width), (37, width), (width,), (width,))]
        for expr, fn in [
            (lambda: x+r, lambda z: jt.nn.rms_norm(z, w)),
            (lambda: x+r, lambda z: backend_op("layer_norm")(z, w, b, 1e-5)),
            (lambda: x*0.125, lambda z: jt.nn.softmax(z, -1)),
            (lambda: x+r, lambda z: jt.nn.softmax(z, -1)),
            (lambda: x+b, lambda z: jt.nn.softmax(z, -1)),
            (lambda: b+x, lambda z: jt.nn.softmax(z, -1)),
        ]:
            z = expr()
            y = fn(z)
            assert y.is_finished and y.location() == "device", y._producer_op()
            assert not z.is_finished
            ref = fn(z.sync())
            np.testing.assert_allclose(y.float32().numpy(), ref.float32().numpy(),
                                       rtol=2e-6 if dtype == "float32" else 0.009, atol=1e-7)


def test_three_siblings_with_strided_storage():
    with jt.no_grad():
        a = np.arange(35*518, dtype=np.float32).reshape(35, 518) % 13
        base = jt.array(a).sync()
        # Transpose permits sibling fusion. A stepped slice can carry a
        # stop-fuse boundary and must still produce the same logical result.
        for x, ref, fuse in [(base.transpose(1, 0).sync(), a.T, True),
                             (base[:, 1::2].sync(), a[:, 1::2], False)]:
            for rtc in (1, 0):
                with jt.flag_scope(use_nvrtc=rtc):
                    out = [x.sum(-1), x.max(-1), x.min(-1)]
                    if rtc and fuse:
                        horizontal(out, 3)
                    else:
                        before = jt.core._nvrtc_stats()
                        jt.sync(out, True, False)
                        if not rtc:
                            assert jt.core._nvrtc_stats()[3] == before[3]
                    for y, fn in zip(out, (np.sum, np.max, np.min)):
                        np.testing.assert_array_equal(y.numpy(), fn(ref, axis=-1))


def test_declines_alias_hooks_layout_and_extra_reader():
    with jt.no_grad():
        x, r = [jt.randn((33, 512)).sync() for _ in range(2)]
        z = x + r
        other = z * 2
        y = jt.nn.softmax(z, -1)
        assert not y.is_finished
        jt.sync([other, y], True)
        np.testing.assert_array_equal(other.numpy(), 2*(x.numpy()+r.numpy()))
        assert not jt.nn.softmax(x+x, -1).is_finished
        assert not jt.nn.softmax(x[:, ::2]+r[:, ::2], -1).is_finished
        z = x + r
        z._jt_op_dispatch = True
        assert not backend_op("softmax")(z, -1, False).is_finished


@pytest.mark.parametrize("norm", ("rms_norm", "layer_norm"))
def test_residual_training(norm):
    rng = np.random.default_rng(71)
    x, r, w, b = [jt.array(rng.normal(size=s).astype(np.float32)).start_grad().sync()
                  for s in ((23, 256), (23, 256), (256,), (256,))]
    z = x + r
    if norm == "rms_norm":
        y = jt.nn.rms_norm(z, w)
    else:
        y = jt.nn.layer_norm(z, (256,), w, b)
    gx, gr = jt.grad((y*y).sum(), [x, r])
    np.testing.assert_array_equal(gx.numpy(), gr.numpy())
    assert np.isfinite(gx.numpy()).all() and np.any(gx.numpy())


def test_softmax_grad_and_masked_rows():
    a = np.arange(19*256, dtype=np.float32).reshape(19, 256) % 13
    x = jt.array(a).start_grad().sync()
    y = jt.nn.softmax(x*0.125, -1)
    grad = jt.grad((y * jt.array(a)).sum(), x)
    p = np.exp(a*0.125)
    p /= p.sum(-1, keepdims=True)
    np.testing.assert_allclose(grad.numpy(), p*(a-(a*p).sum(-1, keepdims=True))*0.125,
                               atol=2e-7)
    with jt.no_grad():
        a[0] = -np.inf
        a[1, 12] = np.nan
        mask = jt.array(a).sync()
        x = jt.ones(a.shape).sync()
        y = jt.nn.softmax(x+mask, -1)
        assert y.is_finished
        assert np.isnan(y.numpy()[:2]).all()
