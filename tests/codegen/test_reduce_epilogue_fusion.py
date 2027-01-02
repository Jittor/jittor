"""Tests for sound Reduce -> Elementwise epilogue fusion (`fuse_reduce_epilogue`).

Covers CPU and CUDA (both NVRTC and PassManager/nvcc paths) numerical parity,
kernel-count reduction proofs, autograd, and safety guards against partial
cross-block reductions, sequential reductions, shape mismatches, and stale
ExecPlan cache hits.
"""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability


def _has_cuda():
    try:
        return bool(jt.has_cuda)
    except Exception:
        return False


def _devices():
    devs = ["cpu"]
    if _has_cuda():
        devs.append("cuda")
    return devs


def _device_ctx(device, **extra):
    flags = {"use_cuda": 1 if device == "cuda" else 0, "auto_convert_64_to_32": 0}
    if device == "cuda":
        flags["backend_fallback"] = "error"
    flags.update(extra)
    return jt.flag_scope(**flags)


def _profile_kernel_count(fn):
    with jt.profile_scope() as rep:
        out = fn()
        if isinstance(out, (list, tuple)):
            jt.sync(list(out), True, False)
        else:
            jt.sync([out], True, False)
    # rep[0] is the header row; remaining rows are executed ops/kernels.
    return len(rep) - 1, out


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", ("float32", "float64", "float16", "bfloat16"))
@pytest.mark.parametrize("use_nvrtc", (1, 0))
def test_reduce_epilogue_core_patterns_parity(device, dtype, use_nvrtc):
    if device == "cpu" and use_nvrtc == 0:
        pytest.skip("use_nvrtc only varies on CUDA")
    rng = np.random.default_rng(101)
    x_np = rng.normal(size=(32, 128)).astype(np.float32) * 0.5
    s_np = rng.normal(size=(32,)).astype(np.float32)
    b_np = rng.normal(size=(32,)).astype(np.float32)
    s_kd_np = s_np[:, None]
    b_kd_np = b_np[:, None]

    rtol = 1e-5 if dtype == "float32" else 1e-11 if dtype == "float64" else 2e-2
    atol = 1e-5 if dtype == "float32" else 1e-11 if dtype == "float64" else 2e-2

    with _device_ctx(device, use_nvrtc=use_nvrtc), jt.no_grad():
        x = jt.array(x_np).cast(dtype).sync()
        s = jt.array(s_np).cast(dtype).sync()
        b = jt.array(b_np).cast(dtype).sync()
        s_kd = jt.array(s_kd_np).cast(dtype).sync()
        b_kd = jt.array(b_kd_np).cast(dtype).sync()

        cases = [
            lambda: x.sum(-1) * s + b,
            lambda: (x * x).mean(-1).sqrt(),
            lambda: ((x * x).mean(-1, keepdims=True) + 1e-4).sqrt() * s_kd + b_kd,
            lambda: x.max(-1).exp(),
            lambda: (x.min(-1) + b).abs(),
            lambda: ((x * 0.5 + 0.25).sum(-1) * s + b).tanh() * 2.0 - 0.3,
            lambda: x.max(-1) - x.min(-1),
            lambda: (x * x).mean(-1) - x.mean(-1).sqr(),
        ]
        for fn in cases:
            with jt.flag_scope(fuse_reduce_epilogue=1):
                y_on = fn().sync().float32().numpy()
            with jt.flag_scope(fuse_reduce_epilogue=0):
                y_off = fn().sync().float32().numpy()
            np.testing.assert_allclose(y_on, y_off, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("use_nvrtc", (1, 0))
def test_reduce_cast_epilogue_chain(device, use_nvrtc):
    if device == "cpu" and use_nvrtc == 0:
        pytest.skip("use_nvrtc only varies on CUDA")
    rng = np.random.default_rng(202)
    x_np = rng.normal(size=(48, 256)).astype(np.float32) * 0.25
    s_np = rng.normal(size=(48,)).astype(np.float32)
    with _device_ctx(device, use_nvrtc=use_nvrtc), jt.no_grad():
        x = jt.array(x_np).sync()
        s16 = jt.array(s_np).cast("float16").sync()
        sbf = jt.array(s_np).cast("bfloat16").sync()
        for target_dt, sc in (("float16", s16), ("bfloat16", sbf)):
            with jt.flag_scope(fuse_reduce_epilogue=1):
                y_on = (x.sum(-1).cast(target_dt) * sc + 0.5).sync().float32().numpy()
            with jt.flag_scope(fuse_reduce_epilogue=0):
                y_off = (x.sum(-1).cast(target_dt) * sc + 0.5).sync().float32().numpy()
            np.testing.assert_allclose(y_on, y_off, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("shape,dims,keepdims", [
    ((64, 4), -1, False),
    ((64, 17), -1, True),
    ((16, 257), -1, False),
    ((16, 4096), -1, False),
    ((8, 16384), -1, False),
    ((64, 128), 0, False),
    ((64, 128), 0, True),
    ((8, 64, 32), 1, False),
    ((8, 64, 32), 1, True),
    ((16, 8, 32), (1, 2), False),
    ((16, 8, 32), (1, 2), True),
    ((2, 4, 8, 16), -1, False),
    ((2, 4, 8, 16), (-2, -1), True),
])
def test_reduce_epilogue_shapes_axes_and_lengths(device, shape, dims, keepdims):
    rng = np.random.default_rng(303)
    x_np = rng.normal(size=shape).astype(np.float32) * 0.2
    ref_sum = x_np.sum(axis=dims, keepdims=keepdims)
    s_np = rng.normal(size=ref_sum.shape).astype(np.float32)
    b_np = rng.normal(size=ref_sum.shape).astype(np.float32)

    with _device_ctx(device), jt.no_grad():
        x = jt.array(x_np).sync()
        s = jt.array(s_np).sync()
        b = jt.array(b_np).sync()
        with jt.flag_scope(fuse_reduce_epilogue=1):
            y_on = (x.sum(dims, keepdims=keepdims) * s + b).sync().numpy()
        with jt.flag_scope(fuse_reduce_epilogue=0):
            y_off = (x.sum(dims, keepdims=keepdims) * s + b).sync().numpy()
        np.testing.assert_allclose(y_on, y_off, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(y_on, ref_sum * s_np + b_np, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _devices())
def test_reduce_epilogue_non_contiguous_inputs(device):
    rng = np.random.default_rng(404)
    base_np = rng.normal(size=(64, 96)).astype(np.float32)
    with _device_ctx(device), jt.no_grad():
        base = jt.array(base_np).sync()
        for x, x_ref in [
            (base.transpose(1, 0), base_np.T),
            (base[:, ::2], base_np[:, ::2]),
            (base[::2, 1::3], base_np[::2, 1::3]),
        ]:
            s = jt.array(rng.normal(size=(x.shape[0],)).astype(np.float32)).sync()
            with jt.flag_scope(fuse_reduce_epilogue=1):
                y_on = (x.sum(-1) * s + 1.0).sync().numpy()
            with jt.flag_scope(fuse_reduce_epilogue=0):
                y_off = (x.sum(-1) * s + 1.0).sync().numpy()
            np.testing.assert_allclose(y_on, y_off, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(y_on, x_ref.sum(-1) * s.numpy() + 1.0, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("use_nvrtc", (1, 0))
def test_reduce_epilogue_autograd(device, use_nvrtc):
    if device == "cpu" and use_nvrtc == 0:
        pytest.skip("use_nvrtc only varies on CUDA")
    rng = np.random.default_rng(505)
    x_np = rng.normal(size=(24, 64)).astype(np.float32)
    s_np = rng.normal(size=(24,)).astype(np.float32)
    b_np = rng.normal(size=(24,)).astype(np.float32)

    def run_case(flag):
        with _device_ctx(device, use_nvrtc=use_nvrtc), jt.flag_scope(fuse_reduce_epilogue=flag):
            x = jt.array(x_np).start_grad().sync()
            s = jt.array(s_np).start_grad().sync()
            b = jt.array(b_np).start_grad().sync()
            y1 = x.sum(-1) * s + b
            y2 = ((x * x).mean(-1) + 1e-3).sqrt()
            y3 = (x * 0.25).max(-1).exp()
            loss = (y1 * y1).sum() + y2.sum() + y3.sum()
            gx, gs, gb = jt.grad(loss, [x, s, b])
            jt.sync([y1, y2, y3, gx, gs, gb], True)
            return [t.numpy() for t in (y1, y2, y3, gx, gs, gb)]

    res_on = run_case(1)
    res_off = run_case(0)
    for a, b_arr in zip(res_on, res_off):
        np.testing.assert_allclose(a, b_arr, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _devices())
def test_reduce_epilogue_fewer_kernels_proof(device):
    rng = np.random.default_rng(606)
    x_np = rng.normal(size=(64, 256)).astype(np.float32)
    s_np = rng.normal(size=(64,)).astype(np.float32)
    b_np = rng.normal(size=(64,)).astype(np.float32)

    with _device_ctx(device), jt.no_grad():
        x = jt.array(x_np).sync()
        s = jt.array(s_np).sync()
        b = jt.array(b_np).sync()

        patterns = [
            ("sum_scale_bias", lambda: x.sum(-1) * s + b),
            ("rms_sqrt", lambda: ((x * x).mean(-1) + 1e-5).sqrt()),
            ("reduce_cast_scale", lambda: x.sum(-1).cast("float16") * s.cast("float16")),
        ]
        for name, fn in patterns:
            # Warmup both paths so JIT compilation is excluded from profiler count.
            with jt.flag_scope(fuse_reduce_epilogue=1):
                fn().sync()
            with jt.flag_scope(fuse_reduce_epilogue=0):
                fn().sync()

            with jt.flag_scope(fuse_reduce_epilogue=1):
                k_on, y_on = _profile_kernel_count(fn)
            with jt.flag_scope(fuse_reduce_epilogue=0):
                k_off, y_off = _profile_kernel_count(fn)

            assert k_on == 1, f"{device}/{name}: expected 1 fused kernel, got {k_on} (unfused={k_off})"
            assert k_on < k_off, f"{device}/{name}: expected k_on ({k_on}) < k_off ({k_off})"
            np.testing.assert_allclose(
                y_on.float32().numpy(), y_off.float32().numpy(), rtol=1e-2, atol=1e-2
            )


@pytest.mark.cuda
def test_reduce_epilogue_cuda_nvrtc_single_kernel():
    capability.require_accelerator("cuda")
    rng = np.random.default_rng(707)
    x_np = rng.normal(size=(64, 512)).astype(np.float32)
    s_np = rng.normal(size=(64,)).astype(np.float32)
    b_np = rng.normal(size=(64,)).astype(np.float32)

    with _device_ctx("cuda", use_nvrtc=1, jit_tier="1", fuse_reduce_epilogue=1), jt.no_grad():
        x = jt.array(x_np).sync()
        s = jt.array(s_np).sync()
        b = jt.array(b_np).sync()
        before = jt.core._nvrtc_stats()
        with jt.log_capture_scope(log_v=0, log_vprefix="nvrtc_compiler=1000") as logs:
            y = ((x * x).mean(-1) + 1e-5).sqrt() * s + b
            jt.sync([y], True, False)
        after = jt.core._nvrtc_stats()
        assert y.location() == "device"
        hits = [m["msg"] for m in logs if "NVRTC transform reduce" in m["msg"]]
        assert len(hits) == 1, logs
        assert after[3] > before[3] and after[4] == before[4]
        ref = np.sqrt((x_np * x_np).mean(-1) + 1e-5) * s_np + b_np
        np.testing.assert_allclose(y.numpy(), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _devices())
def test_reduce_epilogue_safety_negative_cases(device):
    rng = np.random.default_rng(808)
    with _device_ctx(device), jt.no_grad():
        # 1. Full scalar reduction must remain exact (never serialized on GPU).
        x_full = jt.array(rng.normal(size=(128, 128)).astype(np.float32)).sync()
        with jt.flag_scope(fuse_reduce_epilogue=1):
            y_full_on = (x_full * x_full).sum().sqrt().sync().numpy()
        with jt.flag_scope(fuse_reduce_epilogue=0):
            y_full_off = (x_full * x_full).sum().sqrt().sync().numpy()
        np.testing.assert_allclose(y_full_on, y_full_off, rtol=1e-4, atol=1e-4)

        # 2. Giant near-scalar reduction on CUDA (y->num < 16 && inner > 65536).
        if device == "cuda":
            x_giant = jt.array(rng.normal(size=(4, 70000)).astype(np.float32)).sync()
            with jt.flag_scope(fuse_reduce_epilogue=1):
                g_on = ((x_giant * x_giant).mean(-1) + 1e-4).sqrt().sync().numpy()
            with jt.flag_scope(fuse_reduce_epilogue=0):
                g_off = ((x_giant * x_giant).mean(-1) + 1e-4).sqrt().sync().numpy()
            np.testing.assert_allclose(g_on, g_off, rtol=1e-4, atol=1e-4)

        # 3. Sequential reductions (Hazard A: reduce -> elem -> reduce).
        x_seq = jt.array(rng.normal(size=(32, 64)).astype(np.float32)).sync()
        with jt.flag_scope(fuse_reduce_epilogue=1):
            seq_on = (x_seq * x_seq).sum(-1).sqrt().sum().sync().numpy()
        with jt.flag_scope(fuse_reduce_epilogue=0):
            seq_off = (x_seq * x_seq).sum(-1).sqrt().sum().sync().numpy()
        np.testing.assert_allclose(seq_on, seq_off, rtol=1e-4, atol=1e-4)

        # 4. Two different-shape reductions feeding one epilogue (Hazard B).
        x1 = jt.array(rng.normal(size=(32, 64)).astype(np.float32)).sync()
        x2 = jt.array(rng.normal(size=(32, 128)).astype(np.float32)).sync()
        with jt.flag_scope(fuse_reduce_epilogue=1):
            diff_on = (x1.sum(-1) + x2.sum(-1)).sync().numpy()
        with jt.flag_scope(fuse_reduce_epilogue=0):
            diff_off = (x1.sum(-1) + x2.sum(-1)).sync().numpy()
        np.testing.assert_allclose(diff_on, diff_off, rtol=1e-4, atol=1e-4)

        # 5. Shared reduce output read both externally and by epilogue.
        s_scale = jt.array(rng.normal(size=(32,)).astype(np.float32)).sync()
        for flag in (1, 0):
            with jt.flag_scope(fuse_reduce_epilogue=flag):
                red = x1.sum(-1)
                ep = red * s_scale + 2.0
                bcast_use = x1 - red.unsqueeze(-1)
                jt.sync([red, ep, bcast_use], True)
            if flag == 1:
                on_triple = (red.numpy(), ep.numpy(), bcast_use.numpy())
            else:
                off_triple = (red.numpy(), ep.numpy(), bcast_use.numpy())
        for a, b_arr in zip(on_triple, off_triple):
            np.testing.assert_allclose(a, b_arr, rtol=1e-4, atol=1e-4)

        # 6. ExecPlan cache invalidation when toggling fuse_reduce_epilogue.
        for _ in range(3):
            with jt.flag_scope(fuse_reduce_epilogue=1):
                k1, v1 = _profile_kernel_count(lambda: x1.sum(-1) * s_scale + 1.0)
            with jt.flag_scope(fuse_reduce_epilogue=0):
                k0, v0 = _profile_kernel_count(lambda: x1.sum(-1) * s_scale + 1.0)
            assert k1 == 1 and k0 > k1
            np.testing.assert_allclose(v1.numpy(), v0.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("use_nvrtc", (0, 1))
def test_reduce_epilogue_interleaved_sibling_reductions(device, use_nvrtc):
    """Sibling reductions with interleaved epilogue ops must keep every
    post-reduce epilogue after the merged inner reduction loop."""
    if device == "cpu" and use_nvrtc == 0:
        pytest.skip("use_nvrtc only applies on CUDA")
    rng = np.random.default_rng(909)
    x_np = rng.normal(size=(24, 96)).astype(np.float32)
    with _device_ctx(device, use_nvrtc=use_nvrtc), jt.no_grad():
        x = jt.array(x_np).sync()
        with jt.flag_scope(fuse_reduce_epilogue=1):
            y_rms = ((x * x).mean(-1) + 1e-3).sqrt()
            y_max = (x * 0.25).max(-1).exp()
            y_sum = x.sum(-1) * 2.0 - 1.0
            jt.sync([y_rms, y_max, y_sum], True)
        ref_rms = np.sqrt((x_np * x_np).mean(-1) + 1e-3)
        ref_max = np.exp((x_np * 0.25).max(-1))
        ref_sum = x_np.sum(-1) * 2.0 - 1.0
        np.testing.assert_allclose(y_rms.numpy(), ref_rms, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(y_max.numpy(), ref_max, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(y_sum.numpy(), ref_sum, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("use_nvrtc", (0, 1))
def test_reduce_epilogue_chained_reduction_with_backward(device, use_nvrtc):
    """Outputs leaving a fused reduce+epilogue group must not be recomputed
    into a downstream reduction kernel via sharegraph expansion."""
    if device == "cpu" and use_nvrtc == 0:
        pytest.skip("use_nvrtc only applies on CUDA")
    rng = np.random.default_rng(1337)
    x_np = rng.normal(size=(64, 128)).astype(np.float32)

    def _run(flag):
        with _device_ctx(device, use_nvrtc=use_nvrtc):
            x = jt.array(x_np)
            with jt.flag_scope(fuse_reduce_epilogue=flag):
                d = x * 1.25
                rms = ((d * d).mean(-1) + 1e-5).sqrt()
                y = (rms * 0.1).exp() - 1.0
                loss = y.sum() + (rms * 0.5).sum()
                gx = jt.grad(loss, x)
                jt.sync([loss, y, gx], True)
            return float(loss.item()), y.numpy(), gx.numpy()

    loss_on, y_on, gx_on = _run(1)
    loss_off, y_off, gx_off = _run(0)
    np.testing.assert_allclose(loss_on, loss_off, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(y_on, y_off, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gx_on, gx_off, rtol=1e-4, atol=1e-4)
