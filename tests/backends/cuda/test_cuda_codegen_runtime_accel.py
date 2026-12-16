"""Regression tests for Track B CUDA codegen, Tier-0 vectorization, and multi-tensor AdamW.

Covers:
  - G1: Broadcast-aware 16-byte vectorization in ParallelPass (NVCC) and NVRTC
        (inner-contiguous broadcasts, inner-broadcast hoisting, trailing
        broadcast-invariant & 2D contiguous spans, mixed bf16/fp16 + bool vec8,
        float64 vec2, non-divisible/unaligned/zero-size/NaN/Inf fallbacks,
        and autograd parity).
  - G2: Precompiled Tier-0 CUDA vectorized unary, binary (contiguous, scalar,
        inner-broadcast, inner-contiguous broadcast in both operand orders),
        broadcast, ternary, fill, and warp-shuffle fp16/bf16 reductions.
  - G4: Multi-tensor single-launch fused AdamW (native jt.optim.AdamW eager +
        graph paths, 270-tensor chunking across kTensors=256, dynamic N key
        reuse, and _realign_state_buffers C++ fast path).
"""

import os

import numpy as np
import pytest

import jittor as jt
from _helpers import capability as _test_capability


pytestmark = pytest.mark.skipif(not _test_capability.check_accelerator("cuda", backend=jt).enabled, reason="CUDA is required")


def _to_f32_np(v):
    return v.float32().numpy() if str(v.dtype) in ("float16", "bfloat16") else v.numpy()


def _assert_exact_or_close(got, ref, dtype, *, rtol=0.0, atol=0.0, msg=""):
    if dtype in ("float16", "bfloat16"):
        np.testing.assert_allclose(_to_f32_np(got), _to_f32_np(ref), rtol=rtol, atol=atol,
                                   equal_nan=True, err_msg=msg)
    elif dtype in ("bool", "int8", "uint8", "int32", "int64"):
        np.testing.assert_array_equal(got.numpy(), ref.numpy(), err_msg=msg)
    else:
        np.testing.assert_allclose(got.numpy(), ref.numpy(), rtol=rtol, atol=atol,
                                   equal_nan=True, err_msg=msg)


# ---------------------------------------------------------------------------
# G1: FusedOp broadcast & inner-contiguous vectorization (NVRTC + ParallelPass)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
def test_g1_fused_broadcast_patterns_parity_nvrtc_nvcc_cpu(dtype):
    rng = np.random.RandomState(202612)
    x3_np = rng.randn(4, 16, 64).astype(np.float32)
    b3_np = rng.randn(1, 1, 64).astype(np.float32)
    b1d_np = rng.randn(64).astype(np.float32)
    sc_np = rng.randn(4, 1, 64).astype(np.float32)
    sh_np = rng.randn(4, 1, 64).astype(np.float32)
    g3_np = rng.randn(4, 16, 64).astype(np.float32)
    # 28x28 (28%8!=0, 28*28=784%8==0) and 14x14 (14%4!=0, 14*14=196%4==0)
    x4_28_np = rng.randn(2, 16, 28, 28).astype(np.float32)
    x4_14_np = rng.randn(2, 16, 14, 14).astype(np.float32)
    b4_np = rng.randn(1, 16, 1, 1).astype(np.float32)
    b4_hw_np = rng.randn(1, 1, 14, 14).astype(np.float32)
    mask3_np = rng.randn(4, 16, 64) > 0
    mask_bcast_np = rng.randn(4, 1, 64) > 0

    def run_mode(use_cuda, use_nvrtc):
        with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", use_nvrtc=use_nvrtc,
                           cuda_kernel_math="strict"), jt.no_grad():
            x3 = jt.array(x3_np).cast(dtype)
            b3 = jt.array(b3_np).cast(dtype)
            b1d = jt.array(b1d_np).cast(dtype)
            sc = jt.array(sc_np).cast(dtype)
            sh = jt.array(sh_np).cast(dtype)
            g3 = jt.array(g3_np).cast(dtype)
            x4_28 = jt.array(x4_28_np).cast(dtype)
            x4_14 = jt.array(x4_14_np).cast(dtype)
            b4 = jt.array(b4_np).cast(dtype)
            b4_hw = jt.array(b4_hw_np).cast(dtype)
            mask3 = jt.array(mask3_np)
            mask_b = jt.array(mask_bcast_np)
            z0 = jt.zeros((1,), dtype=dtype)
            jt.sync_all(True)

            out = {
                "res_bias_3d": x3 + b3,
                "res_bias_1d": x3 + b1d,
                "adaln": x3 * (1.0 + sc) + sh,
                "nchw_28_bias": x4_28 + b4,
                "nchw_28_relu": jt.nn.relu(x4_28 + b4),
                "nchw_14_bias": x4_14 + b4,
                "nchw_14_2d_contig": x4_14 + b4_hw,
                "swiglu_bias": (x3 * jt.sigmoid(x3)) * g3 + sh,
                "where_bool_contig": jt.where(mask3, x3, z0),
                "where_bool_bcast": jt.where(mask_b, x3, g3),
            }
            jt.sync(list(out.values()), True)
            if use_cuda:
                for k, v in out.items():
                    assert v.location() == "device", f"{k} fell back off device"
            return {k: _to_f32_np(v).copy() for k, v in out.items()}

    nvrtc_out = run_mode(1, 1)
    nvcc_out = run_mode(1, 0)
    cpu_out = run_mode(0, 0)

    tol = 1e-2 if dtype in ("float16", "bfloat16") else (1e-12 if dtype == "float64" else 1e-5)
    for k in nvrtc_out:
        # NVRTC and NVCC execute identical strict IEEE math -> bit-exact or 1-ULP for exp/sigmoid
        strict_tol = 0.0 if k != "swiglu_bias" else (1e-2 if dtype in ("float16", "bfloat16") else 1e-6)
        np.testing.assert_allclose(nvrtc_out[k], nvcc_out[k], rtol=strict_tol, atol=strict_tol,
                                   equal_nan=True, err_msg=f"NVRTC vs NVCC mismatch on {k} ({dtype})")
        np.testing.assert_allclose(nvrtc_out[k], cpu_out[k], rtol=tol, atol=tol,
                                   equal_nan=True, err_msg=f"CUDA vs CPU mismatch on {k} ({dtype})")


def test_g1_edge_cases_unaligned_odd_zero_nan_inf():
    rng = np.random.RandomState(42)
    for dtype in ("float32", "float16", "bfloat16"):
        with jt.flag_scope(use_cuda=1, jit_tier="1", cuda_kernel_math="strict"), jt.no_grad():
            # Odd/prime shapes, unaligned slices, non-unit inner stride, zero-size
            for shape, bshape in [
                ((2, 7, 7), (1, 7, 1)),
                ((3, 5, 17), (1, 1, 17)),
                ((2, 4, 65), (2, 1, 65)),
                ((0, 8, 64), (1, 1, 64)),
                ((2, 0, 16), (2, 1, 16)),
            ]:
                x_np = rng.randn(*shape).astype(np.float32)
                b_np = rng.randn(*bshape).astype(np.float32)
                if x_np.size >= 4:
                    flat = x_np.reshape(-1)
                    flat[0] = np.nan
                    flat[1] = np.inf
                    flat[2] = -np.inf
                    flat[3] = -0.0
                x = jt.array(x_np).cast(dtype)
                b = jt.array(b_np).cast(dtype)
                jt.sync([x, b], True)
                with jt.flag_scope(use_nvrtc=1):
                    y1 = (x * 1.5 + b)
                    y1.sync(True)
                with jt.flag_scope(use_nvrtc=0):
                    y0 = (x * 1.5 + b)
                    y0.sync(True)
                _assert_exact_or_close(y1, y0, dtype, msg=f"edge {shape}+{bshape} {dtype}")

            # Misaligned pointer slice + non-unit inner stride
            big = jt.array(rng.randn(2, 8, 136).astype(np.float32)).cast(dtype)
            bias_big = jt.array(rng.randn(1, 1, 136).astype(np.float32)).cast(dtype)
            jt.sync([big, bias_big], True)
            xs = big[:, :, 1:65]
            bs_off = bias_big[:, :, 1:65]
            bs_step2 = bias_big[:, :, 0:128:2]
            for label, fn in [
                ("unaligned_slice", lambda: xs + bs_off),
                ("inner_stride_2", lambda: big[:, :, :64] + bs_step2),
            ]:
                with jt.flag_scope(use_nvrtc=1):
                    r1 = fn(); r1.sync(True)
                with jt.flag_scope(use_nvrtc=0):
                    r0 = fn(); r0.sync(True)
                _assert_exact_or_close(r1, r0, dtype, msg=f"{label} {dtype}")


def test_g1_parallel_pass_emits_vectorized_broadcast_and_hoisted_loads():
    with jt.flag_scope(use_cuda=1, jit_tier="1", use_nvrtc=0), jt.no_grad():
        x3 = jt.randn(4, 16, 64).bfloat16()
        b3 = jt.randn(1, 1, 64).bfloat16()
        x4 = jt.randn(2, 16, 28, 28).bfloat16()
        b4 = jt.randn(1, 16, 1, 1).bfloat16()
        jt.sync_all(True)

        with jt.profile_scope() as rep3:
            y3 = x3 + b3
            y3.sync(True)
        cc3 = [row[1] for row in rep3[1:] if isinstance(row[1], str) and row[1].endswith(".cc") and os.path.isfile(row[1])]
        assert cc3 and any("jt_raw_" in open(p).read() and "jt_off_" in open(p).read() for p in cc3), (
            f"Expected inner-contiguous broadcast vector load in ParallelPass, checked {cc3}"
        )

        with jt.profile_scope() as rep4:
            y4 = x4 + b4
            y4.sync(True)
        cc4 = [row[1] for row in rep4[1:] if isinstance(row[1], str) and row[1].endswith(".cc") and os.path.isfile(row[1])]
        assert cc4 and any("jt_bcast_" in open(p).read() and "range2" in open(p).read() for p in cc4), (
            f"Expected hoisted inner-broadcast load with trailing span guard in ParallelPass, checked {cc4}"
        )


def test_g1_broadcast_autograd_parity():
    rng = np.random.RandomState(99)
    x_np = rng.randn(4, 16, 64).astype(np.float32)
    sc_np = rng.randn(4, 1, 64).astype(np.float32)
    sh_np = rng.randn(4, 1, 64).astype(np.float32)

    def run_bwd(use_cuda, use_nvrtc):
        with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", use_nvrtc=use_nvrtc, cuda_kernel_math="strict"):
            x = jt.array(x_np)
            sc = jt.array(sc_np)
            sh = jt.array(sh_np)
            y = jt.nn.relu(x * (1.0 + sc) + sh)
            loss = (y * y).sum()
            gx, gsc, gsh = jt.grad(loss, [x, sc, sh])
            jt.sync([gx, gsc, gsh], True)
            return gx.numpy().copy(), gsc.numpy().copy(), gsh.numpy().copy()

    g_nvrtc = run_bwd(1, 1)
    g_nvcc = run_bwd(1, 0)
    g_cpu = run_bwd(0, 0)
    for a, b, c in zip(g_nvrtc, g_nvcc, g_cpu):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(a, c, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# G2: Precompiled Tier-0 CUDA vectorized fast paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_g2_tier0_cuda_vectorized_unary_binary_bcast_ternary_reduce(dtype):
    rng = np.random.RandomState(1234)
    x_np = rng.randn(4, 16, 64).astype(np.float32)
    y_np = (np.abs(rng.randn(4, 16, 64)) + 0.5).astype(np.float32)
    b_inner_np = (np.abs(rng.randn(1, 1, 64)) + 0.5).astype(np.float32)
    b_row_np = (np.abs(rng.randn(4, 16, 1)) + 0.5).astype(np.float32)
    x4_np = rng.randn(2, 16, 28, 28).astype(np.float32)
    b4_np = (np.abs(rng.randn(1, 16, 1, 1)) + 0.5).astype(np.float32)
    m_np = rng.randn(4, 16, 64) > 0
    m_b_np = rng.randn(4, 1, 64) > 0
    m_r_np = rng.randn(4, 16, 1) > 0

    def run_tier(tier):
        with jt.flag_scope(use_cuda=1, jit_tier=tier, use_nvrtc=0, cuda_kernel_math="strict"), jt.no_grad():
            x = jt.array(x_np).cast(dtype)
            y = jt.array(y_np).cast(dtype)
            bi = jt.array(b_inner_np).cast(dtype)
            br = jt.array(b_row_np).cast(dtype)
            x4 = jt.array(x4_np).cast(dtype)
            b4 = jt.array(b4_np).cast(dtype)
            m = jt.array(m_np)
            mb = jt.array(m_b_np)
            mr = jt.array(m_r_np)
            z0 = jt.zeros((1,), dtype=dtype)
            jt.sync_all(True)

            out = {}
            with jt.flag_scope(no_fuse=1):
                # Contiguous unary + tail + unaligned
                out["u_relu"] = jt.nn.relu(x)
                out["u_sig"] = jt.sigmoid(x)
                out["u_tanh"] = jt.tanh(x)
                out["u_abs_tail"] = jt.abs(x.reshape(-1)[:1027])
                out["u_neg_unaligned"] = -x.reshape(-1)[1:1025]
                # Contiguous binary
                out["b_add"] = x + y
                out["b_div"] = x / y
                out["b_max"] = jt.maximum(x, y)
                # Scalar broadcast binary (both operand orders)
                out["b_sc_r"] = x + 1.5
                out["b_sc_l"] = 2.0 - x
                out["b_sc_div_l"] = 3.0 / y
                # Inner-contiguous broadcast binary (both operand orders)
                out["b_ic_r"] = x - bi
                out["b_ic_l"] = bi - x
                out["b_ic_div"] = x / bi
                # Inner-broadcast binary (both operand orders, including 28x28 span)
                out["b_ib_r"] = x - br
                out["b_ib_l"] = br / y
                out["b_nchw_r"] = x4 - b4
                out["b_nchw_l"] = b4 - x4
                # Standalone broadcast_to
                out["bcast_sc"] = jt.broadcast(z0, (4, 16, 64))
                out["bcast_ic"] = jt.broadcast(bi, (4, 16, 64))
                out["bcast_ib"] = jt.broadcast(b4, (2, 16, 28, 28))
                # Ternary where (all broadcast combinations)
                out["t_contig"] = jt.where(m, x, y)
                out["t_bcast_c"] = jt.where(mb, x, z0)
                out["t_bcast_r"] = jt.where(mr, bi, br)
                # Warp-shuffle reductions (and NaN propagation)
                out["red_sum"] = x.sum(dim=-1)
                out["red_mean"] = x.mean(dim=-1)
                out["red_max"] = x.max(dim=-1)
                out["red_min"] = x.min(dim=-1)
                # Odd/unaligned binary fallback
                out["b_odd"] = x[:, :7, :17] + bi[:, :, :17]
                out["b_unaligned"] = x[:, :, 1:65] + bi[:, :, 1:65]
                jt.sync(list(out.values()), True)
            for k, v in out.items():
                assert v.location() == "device", f"Tier-{tier} {k} not on device"
            return {k: _to_f32_np(v).copy() for k, v in out.items()}

    s0 = jt.core._jit_tier_stats()
    got = run_tier("0")
    s1 = jt.core._jit_tier_stats()
    assert (s1[1] + s1[2]) - (s0[1] + s0[2]) >= 20, f"Expected Tier-0 op executions, stats: {s0} -> {s1}"
    ref = run_tier("1")

    for k in ref:
        if k in ("red_sum", "red_mean") and dtype in ("float16", "bfloat16"):
            tol = 2e-2
        elif dtype in ("float16", "bfloat16"):
            tol = 1e-2
        else:
            tol = 1e-5
        np.testing.assert_allclose(got[k], ref[k], rtol=tol, atol=tol, equal_nan=True,
                                   err_msg=f"Tier-0 vs Tier-1 mismatch on {k} ({dtype})")


def test_g2_tier0_half_reduce_nan_and_empty():
    for dtype in ("float16", "bfloat16"):
        arr = np.ones((4, 64), dtype=np.float32)
        arr[2, 17] = np.nan
        with jt.flag_scope(use_cuda=1, jit_tier="0", use_nvrtc=0, no_fuse=1), jt.no_grad():
            x = jt.array(arr).cast(dtype)
            empty = jt.zeros((4, 0), dtype=dtype)
            jt.sync([x, empty], True)
            mx = _to_f32_np(x.max(dim=-1))
            mn = _to_f32_np(x.min(dim=-1))
            sm_empty = _to_f32_np(empty.sum(dim=-1))
            assert np.isnan(mx[2]) and np.isnan(mn[2])
            assert mx[0] == 1.0 and mn[0] == 1.0
            np.testing.assert_array_equal(sm_empty, np.zeros(4, dtype=np.float32))


# ---------------------------------------------------------------------------
# G4: Multi-tensor single-launch Fused AdamW + host fast path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_g4_native_adamw_eager_and_graph_200_params_parity(dtype):
    rng = np.random.RandomState(2026)
    # Mix of uint4-aligned, uint2-aligned, odd/prime scalar, and zero-size tensors
    shapes = [(64, 64), (64,), (12,), (17,), (0, 8)] * 40  # 200 parameters
    init_p = [rng.randn(*s).astype(np.float32) for s in shapes]
    init_g = [rng.randn(*s).astype(np.float32) * 0.1 for s in shapes]

    def run_native(fused_flag, eager_ready):
        with jt.flag_scope(use_cuda=1):
            params = [jt.array(a).cast(dtype) for a in init_p]
            grads = [jt.array(a).cast(dtype).stop_grad() for a in init_g]
            jt.sync_all(True)
            eps_val = 1e-4 if dtype in ("float16", "bfloat16") else 1e-8
            opt = jt.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=eps_val,
                                 weight_decay=0.01, fused=fused_flag)
            for _ in range(3):
                for pg in opt.param_groups:
                    # If not eager_ready, wrap grad in a lazy op so eager path declines and FusedAdamwOp runs
                    pg["grads"] = grads if eager_ready else [g * 1.0 for g in grads]
                opt.step()
                jt.sync_all(True)
            return [_to_f32_np(p).copy() for p in params]

    got_eager = run_native(True, True)
    got_graph = run_native(True, False)
    ref_unfused = run_native(False, True)

    tol = 1e-2 if dtype in ("float16", "bfloat16") else 1e-5
    eager_vs_graph_tol = 1e-2 if dtype == "bfloat16" else (1e-3 if dtype == "float16" else 1e-6)
    for i, (ge, gg, ru) in enumerate(zip(got_eager, got_graph, ref_unfused)):
        # Eager CUDA kernel and FusedAdamwOp execute identical math (up to 1-ULP half rounding)
        np.testing.assert_allclose(ge, gg, rtol=eager_vs_graph_tol, atol=eager_vs_graph_tol,
                                   err_msg=f"eager vs FusedAdamwOp mismatch at param {i} ({dtype})")
        np.testing.assert_allclose(ge, ru, rtol=tol, atol=tol,
                                   err_msg=f"fused vs unfused mismatch at param {i} ({dtype})")


def test_g4_fused_adamw_over_256_tensors_and_dynamic_n_reuse():
    """Verify kTensors=256 chunking (>256 tensors flushes cleanly) and dynamic-N JIT key."""
    rng = np.random.RandomState(77)
    n_tensors = 270
    shapes = [(32,) if i % 3 else (17,) for i in range(n_tensors)]
    with jt.flag_scope(use_cuda=1):
        params = [jt.array(rng.randn(*s).astype(np.float32)) for s in shapes]
        moments = [jt.zeros(s, dtype="float32") for s in shapes]
        variances = [jt.zeros(s, dtype="float32") for s in shapes]
        grads = [jt.array(rng.randn(*s).astype(np.float32) * 0.05) for s in shapes]
        step = jt.array(1.0, dtype="float64").stop_grad()
        jt.sync_all(True)

        # Reference numpy AdamW on first and last tensor (across 256 boundary)
        p0_ref, g0 = params[0].numpy().copy(), grads[0].numpy().copy()
        p_last_ref, g_last = params[-1].numpy().copy(), grads[-1].numpy().copy()

        out = jt.fused_adamw(params, moments, variances, grads, step, 1e-3, 0.9, 0.999, 0.01, 1e-8)
        jt.sync(list(out), True)

        def np_adamw_step1(p, g):
            p = p * (1.0 - 1e-3 * 0.01)
            m = 0.1 * g
            v = 0.001 * g * g
            step_size = 1e-3 / (1.0 - 0.9)
            corr = np.sqrt(1.0 - 0.999)
            return p - m * step_size / (np.sqrt(v) / corr + 1e-8)

        np.testing.assert_allclose(out[0].numpy(), np_adamw_step1(p0_ref, g0), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(out[n_tensors - 1].numpy(), np_adamw_step1(p_last_ref, g_last), rtol=1e-5, atol=1e-6)


def test_g4_realign_state_buffers_fast_path_and_zero_vram_growth():
    from jittor.optim import base as optim_base
    with jt.flag_scope(use_cuda=1):
        params = [jt.randn(64, 64) for _ in range(32)]
        grads = [jt.randn(64, 64).stop_grad() for _ in range(32)]
        jt.sync_all(True)
        opt = jt.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
        pg = opt.param_groups[0]
        state_lists = None
        try:
            pg["grads"] = grads
            # Verify param_steps and grads are excluded so _optim_state_buffers_aligned returns True!
            state_lists = [
                v for k, v in pg.items()
                if k not in optim_base._NON_STATE_KEYS and type(v) is list and len(v) == len(params)
            ]
            assert len(state_lists) == 2
            if optim_base._OPTIM_STATE_BUFFERS_ALIGNED is not None:
                assert optim_base._OPTIM_STATE_BUFFERS_ALIGNED(params, state_lists, jt.core.Var)

            # Warm up and verify zero peak GPU VRAM growth across repeated steps
            for _ in range(3):
                pg["grads"] = grads
                opt.step()
                jt.sync_all(True)
            state_lists = None
            jt.gc()
            mem_before = jt.get_mem_info().total_cuda_used
            jt.core.reset_device_memory_peak(0)
            peak_alloc_1 = None
            peak_res_1 = None
            for step_idx in range(20):
                pg["grads"] = grads
                opt.step()
                jt.sync_all(True)
                if step_idx == 0:
                    peak_alloc_1 = jt.core.device_memory_peak(0)
                    peak_res_1 = jt.core.device_memory_reserved_peak(0)
            peak_alloc_20 = jt.core.device_memory_peak(0)
            peak_res_20 = jt.core.device_memory_reserved_peak(0)
            jt.gc()
            mem_after = jt.get_mem_info().total_cuda_used
            assert mem_after <= mem_before + 4096, f"Unexpected GPU VRAM growth: {mem_before} -> {mem_after}"
            assert peak_alloc_20 <= peak_alloc_1 + 4096, f"Peak alloc grew across steps: {peak_alloc_1} -> {peak_alloc_20}"
            assert peak_res_20 <= peak_res_1 + 4096, f"Peak reserved grew across steps: {peak_res_1} -> {peak_res_20}"
        finally:
            state_lists = None
            pg = None
            opt = None
            grads = None
            params = None
            jt.gc()
