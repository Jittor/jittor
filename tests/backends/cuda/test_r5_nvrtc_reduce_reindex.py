"""CUDA NVRTC reductions and checked affine reindexing."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from _helpers.child_process import run_child_script


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def strict_cuda():
    capability.require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, use_nvrtc=1, jit_tier="1", backend_fallback="error",
                       cuda_kernel_math="strict", auto_convert_64_to_32=0):
        yield


def check_transform(kind, build, expected, *, eligible=True):
    # An independent pointwise epilogue may hit NVRTC even when the
    # reduction went through nvcc. Check the specific kernel as well.
    jt.sync_all(True)
    before = jt.core._nvrtc_stats()
    with jt.log_capture_scope(log_v=0, log_vprefix="nvrtc_compiler=1000") as logs:
        y = build().sync(True)
    after = jt.core._nvrtc_stats()
    assert y.location() == "device"
    assert after[4] == before[4], logs
    assert any("NVRTC transform " + kind in line["msg"] for line in logs) == eligible, logs
    if eligible:
        assert after[3] > before[3]
    np.testing.assert_array_equal(y.numpy(), expected)
    return y


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("name", ["sum", "mean", "max", "min", "prod"])
def test_reduce_cached_widths(dtype, name):
    with jt.no_grad():
        for n in (128, 257, 1024, 4099):
            a = np.ones((37, n), np.float32)
            # Exact prologue, plus a nontrivial product and mean.
            a[::2, 0] = -1
            a[1::2, -1] = 2
            x = jt.array(a).cast(dtype).sync()
            expected = getattr(a, name)(axis=-1, keepdims=True)
            expected = jt.array(expected).cast(dtype).float32().numpy()
            check_transform("reduce", lambda: getattr(-(-x), name)(-1, keepdims=True)
                            .float32() + 0.5, expected + 0.5)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("name", ["sum", "max", "min", "prod"])
def test_integer_reduce(dtype, name):
    a = np.ones((43, 521), dtype=dtype)
    a[:, 2] = -3
    x = jt.array(a).sync()
    check_transform("reduce", lambda: getattr(x * 2 - x, name)(-1), getattr(a, name)(-1))


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_extrema_special_values(dtype):
    a = np.zeros((32, 1024), np.float32)
    a[0, 0] = a[1, -1] = a[2, 639] = np.nan
    a[3], a[4] = -np.inf, np.inf
    a[5, 2:4] = [-np.inf, np.inf]
    x = jt.array(a).cast(dtype).sync()
    for name in ("max", "min"):
        check_transform("reduce", lambda: getattr(-x, name)(-1).float32(),
                        getattr(-a, name)(axis=-1))


def test_broadcast_index_strides_and_collapsed_axes():
    a = np.arange(31 * 7 * 34, dtype=np.float32).reshape(31, 7, 34) % 11
    b = np.arange(17, dtype=np.float32).reshape(1, 1, 17)
    x, bias = jt.array(a).sync(), jt.array(b).sync()
    check_transform("reduce", lambda: (x[:, :, ::2] + bias).sum([1, 2]),
                    (a[:, :, ::2] + b).sum((1, 2)))
    check_transform("reduce", lambda: (x + jt.index(x.shape, 2)).sum(-1),
                    (a + np.arange(34)).sum(-1))


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_affine_reindex(dtype):
    a = np.arange(29 * 61, dtype=np.float32).reshape(29, 61) % 31
    x = jt.array(a).cast(dtype).sync()
    for indexes, expected in [
        (["i0+1", "2 * (i1 + 1)"], a[1:, 2::2]),
        (["28-i0", "60 - i1"], a[::-1, ::-1]),
        (["i1", "i0"], a.T),
        (["i0", "i1-1"], np.pad(a, ((0, 0), (1, 0)))[:, :-1]),
    ]:
        check_transform("reindex", lambda: x.reindex(expected.shape, indexes).float32() * 2 + 1,
                        expected * 2 + 1)
    padded = np.pad(a, ((1, 1), (2, 2)), constant_values=-7)
    padded[2:5, 3:] = -7
    padded[:, 7] = -7
    check_transform("reindex", lambda: x.reindex(
        padded.shape, ["i0-1", "i1-2"], -7,
        ["(i0>=2 && i0<5) && i1>=3", "i1 == 7"]).float32() - 1, padded - 1)


def test_reindex_layout_on_cache_hit():
    a = np.arange(23 * 46, dtype=np.float32).reshape(23, 46)
    x = jt.array(a).sync()
    for view, ref in [(x, a), (x[:, ::2], a[:, ::2]), (x.transpose(1, 0), a.T)]:
        check_transform("reindex", lambda: view.reindex([23, 23], ["i1", "i0"]) + 1,
                        ref[:23, :23].T + 1)


def test_affine_mixed_bounds_and_coordinates():
    a = np.arange(17 * 64, dtype=np.float32).reshape(17, 64)
    x = jt.array(a).sync()
    for n in (64, 63, 72):
        # A row can include left padding, right padding and a masked lane
        # inside an otherwise in-bounds vector pack.
        ref = np.pad(a, ((0, 0), (1, 7)), constant_values=-9)[:, :n]
        ref[:, 2] = -9
        check_transform("reindex", lambda: x.reindex(
            [17, n], ["i0", "i1-1"], -9, ["i1 == 2"]) + jt.index([17, n], 1),
            ref + np.arange(n))
    check_transform("reindex", lambda: x.reindex(
        [17, 4, 16], ["i0", "16*i1+i2"]).float32() + 1, a.reshape(17, 4, 16) + 1)


def test_non_affine_and_dynamic_index_fallback():
    a = np.arange(31, dtype=np.float32)
    x, idx = jt.array(a).sync(), jt.array([1, 7, 4]).sync()
    check_transform("reindex", lambda: x.reindex([3], ["@e0(i0)"], extras=[idx]) + 1,
                    a[[1, 7, 4]] + 1, eligible=False)
    check_transform("reindex", lambda: x.reindex([5], ["i0*i0"]) + 1,
                    a[np.arange(5)**2] + 1, eligible=False)
    check_transform("reindex", lambda: x.reindex([5], ["i0"], -1, ["i0%2==1"]) + 1,
                    np.array([1, 0, 3, 0, 5]), eligible=False)


def test_backward():
    a = np.arange(19 * 37, dtype=np.float32).reshape(19, 37) % 11
    x = jt.array(a).start_grad().sync()
    y = check_transform("reduce", lambda: (x * x + 1).sum(-1), (a * a + 1).sum(-1))
    np.testing.assert_array_equal(jt.grad(y.sum(), x).numpy(), 2 * a)
    z = check_transform("reindex", lambda: x.reindex([19, 19], ["i0", "2*i1"]) * 3,
                        a[:, ::2] * 3)
    grad = np.zeros_like(a)
    grad[:, ::2] = 3
    np.testing.assert_array_equal(jt.grad(z.sum(), x).numpy(), grad)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_float_accumulator_and_misaligned_input(dtype):
    # Repeated small summands would disappear in a low precision accumulator.
    a = np.full((33, 4097), 0.25, np.float32)
    a[:, 1] = 1024
    x = jt.array(a).cast(dtype).sync()
    check_transform("reduce", lambda: (-x[:, 1:]).sum(-1).float32(),
                    np.full(33, -2048, np.float32))


def test_empty_and_nontrailing_reductions():
    x = jt.array(np.empty((21, 0), np.float32)).sync()
    np.testing.assert_array_equal((-x).sum(-1).numpy(), np.zeros(21))
    np.testing.assert_array_equal((-x).prod(-1).numpy(), np.ones(21))
    a = np.arange(17 * 13, dtype=np.float32).reshape(17, 13)
    t = jt.array(a).sync()
    check_transform("reduce", lambda: (t * t + 2).sum(0),
                    (a * a + 2).sum(0), eligible=False)


def test_reload_transform_binaries():
    # No cache deletion. Both a cold first run and an already warm one
    # must populate a fresh process exclusively from the persistent cache.
    script = """
import numpy as np
import jittor as jt
with jt.flag_scope(use_cuda=1, use_nvrtc=1, jit_tier='1', cuda_kernel_math='strict'), jt.no_grad():
    x = jt.array(np.ones((27, 149), np.float32)).sync()
    before = jt.core._nvrtc_stats()
    (x*x + 1).sum(-1).sync(True)
    (x.reindex([27, 73], ['i0', '2*i1+1']) + 2).sync(True)
    after = jt.core._nvrtc_stats()
    delta = [a-b for a, b in zip(after, before)]
    assert delta[1] + delta[2] >= 2 and delta[3] >= 2 and delta[4] == 0, delta
    if RELOAD:
        assert delta[1] == 0 and delta[2] >= 2, delta
"""
    for reload in (False, True):
        proc = run_child_script(script.replace("RELOAD", str(reload)),
                                without_torch_mode=True, text=True, timeout=180)
        assert proc.returncode == 0, proc.stdout + proc.stderr
