"""Regression tests for CUDA vertical activation fusion and precision-policy alignment.

Verifies:
1. Gradient-free lazy elementwise/broadcast producers fuse vertically with
   NVRTC-compatible activations (F.silu, nn.SiLU, F.gelu, nn.GELU, F.relu,
   F.leaky_relu, F.hardsigmoid, F.hardtanh, F.softplus, F.mish,
   F.logsigmoid, F.softsign, F.tanhshrink, torch.clamp, torch.rsqrt, torch.log2,
   torch.deg2rad, torch.rad2deg) into a single NVRTC kernel with strictly lower
   allocated VRAM than two-step materialized execution.
2. Materialized standalone inputs, non-fusible producers (e.g. F.linear),
   stop_fuse() inputs, excluded ops (e.g. F.hardswish), tight fuse_op_limit /
   fuse_op_hard_limit budgets, and grad-enabled training inputs stay on
   precompiled fast_silu / fast_unary_ext / cuda_eager_gelu paths.
3. Extreme-value parity across all allowlisted FP32 ops (<= 1 ULP, zero NaN/inf
   divergence), exhaustive 65,536-value bit-exact FP16 & BF16 sweeps, forward &
   backward parity, multi-consumer DAGs, 0-size, scalars, >8D, non-contiguous
   views, in-place identity & aliasing, and torch.compile.
"""

import math
import re
import unittest

import jittor as jt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _profile_region(fn):
    """Warm up once, then return (kernel_count, total_alloc_mib, summary_text, out)."""
    out = fn()
    torch.cuda.synchronize()
    del out
    with jt.profile() as prof:
        out = fn()
        torch.cuda.synchronize()
    txt = prof.summary()
    m_k = re.search(r"kernels\s+[0-9.]+\s+ms\s+in\s+(\d+)\s+launches", txt)
    assert m_k is not None, f"Could not parse kernel count from profile:\n{txt}"
    kernels = int(m_k.group(1))
    m_alloc = re.search(r"allocations / frees in region\s+\d+\s*/\s*\d+\s*\(([0-9.]+)\s+MiB allocated", txt)
    alloc_mib = float(m_alloc.group(1)) if m_alloc else 0.0
    return kernels, alloc_mib, txt, out


def _ulp_diff_f32(a, b):
    ai = a.view(np.int32)
    bi = b.view(np.int32)
    ai = np.where(ai < 0, np.int32(-2147483648) - ai, ai)
    bi = np.where(bi < 0, np.int32(-2147483648) - bi, bi)
    return np.abs(ai.astype(np.int64) - bi.astype(np.int64))


class TestVerticalActivationFusion(unittest.TestCase):
    def setUp(self):
        if not jt.has_cuda or getattr(jt.compiler, "has_rocm", False):
            self.skipTest("CUDA required")

    def test_single_kernel_nvrtc_fusion_and_materialized_fast_paths(self):
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            x_nchw = torch.randn(4, 32, 32, 32, device="cuda", dtype=torch.float32)
            sc = torch.randn(1, 32, 1, 1, device="cuda", dtype=torch.float32)
            bi = torch.randn(1, 32, 1, 1, device="cuda", dtype=torch.float32)
            x_bf = x_nchw.to(torch.bfloat16)
            sc_bf = sc.to(torch.bfloat16)
            bi_bf = bi.to(torch.bfloat16)
            x_16 = x_nchw.to(torch.float16)
            sc_16 = sc.to(torch.float16)
            bi_16 = bi.to(torch.float16)

            x_bsd = torch.randn(4, 64, 128, device="cuda", dtype=torch.float32)
            b_d = torch.randn(1, 1, 128, device="cuda", dtype=torch.float32)
            m_bs = (torch.randn(4, 64, 1, device="cuda") > 0).to(torch.float32)
            xb_bf = x_bsd.to(torch.bfloat16)
            bd_bf = b_d.to(torch.bfloat16)
            mb_bf = m_bs.to(torch.bfloat16)
            xb_16 = x_bsd.to(torch.float16)
            bd_16 = b_d.to(torch.float16)
            mb_16 = m_bs.to(torch.float16)

            x_pos = x_nchw.abs() + 0.5
            jt.sync_all(True)

            silu_mod = nn.SiLU()
            gelu_mod = nn.GELU()

            # 1. Lazy elementwise/broadcast chains fuse into 1 single NVRTC kernel.
            fused_cases = [
                ("F.silu fp32", lambda: F.silu(x_nchw * sc + bi)),
                ("F.silu bf16", lambda: F.silu(x_bf * sc_bf + bi_bf)),
                ("F.silu fp16", lambda: F.silu(x_16 * sc_16 + bi_16)),
                ("nn.SiLU fp32", lambda: silu_mod(x_nchw * sc + bi)),
                ("nn.SiLU bf16", lambda: silu_mod(x_bf * sc_bf + bi_bf)),
                ("F.gelu(none) fp32", lambda: F.gelu((x_bsd + b_d) * m_bs)),
                ("F.gelu(none) bf16", lambda: F.gelu((xb_bf + bd_bf) * mb_bf)),
                ("F.gelu(none) fp16", lambda: F.gelu((xb_16 + bd_16) * mb_16)),
                ("F.gelu(tanh) fp32", lambda: F.gelu((x_bsd + b_d) * m_bs, approximate="tanh")),
                ("nn.GELU fp32", lambda: gelu_mod((x_bsd + b_d) * m_bs)),
                ("F.relu fp32", lambda: F.relu(x_nchw * sc + bi)),
                ("F.leaky_relu fp32", lambda: F.leaky_relu(x_nchw * sc + bi, 0.1)),
                ("F.hardsigmoid fp32", lambda: F.hardsigmoid(x_nchw * sc + bi)),
                ("F.hardsigmoid bf16", lambda: F.hardsigmoid(x_bf * sc_bf + bi_bf)),
                ("F.hardsigmoid fp16", lambda: F.hardsigmoid(x_16 * sc_16 + bi_16)),
                ("F.hardtanh fp32", lambda: F.hardtanh(x_nchw * sc + bi, -1.0, 1.0)),
                ("F.hardtanh bf16", lambda: F.hardtanh(x_bf * sc_bf + bi_bf, -1.0, 1.0)),
                ("F.hardtanh fp16", lambda: F.hardtanh(x_16 * sc_16 + bi_16, -1.0, 1.0)),
                ("F.softplus fp32", lambda: F.softplus(x_nchw * sc + bi)),
                ("F.mish fp32", lambda: F.mish(x_nchw * sc + bi)),
                ("F.logsigmoid fp32", lambda: F.logsigmoid(x_nchw * sc + bi)),
                ("F.softsign fp32", lambda: F.softsign(x_nchw * sc + bi)),
                ("F.tanhshrink fp32", lambda: F.tanhshrink(x_nchw * sc + bi)),
                ("torch.clamp fp32", lambda: torch.clamp((x_bsd + b_d) * m_bs, -1.0, 1.0)),
                ("torch.clamp bf16", lambda: torch.clamp((xb_bf + bd_bf) * mb_bf, -1.0, 1.0)),
                ("torch.clamp fp16", lambda: torch.clamp((xb_16 + bd_16) * mb_16, -1.0, 1.0)),
                ("torch.rsqrt fp32", lambda: torch.rsqrt(x_pos * 1.5 + 0.25)),
                ("torch.log2 fp32", lambda: torch.log2(x_pos * 1.5 + 0.25)),
                ("torch.deg2rad fp32", lambda: torch.deg2rad(x_nchw * sc + bi)),
                ("torch.rad2deg fp32", lambda: torch.rad2deg(x_nchw * sc + bi)),
            ]
            for label, fn in fused_cases:
                kcnt, _, txt, _ = _profile_region(fn)
                self.assertEqual(kcnt, 1, msg=f"{label}: expected 1 fused kernel, got {kcnt}\n{txt}")
                self.assertIn("jittor_nvrtc_kernel", txt, msg=f"{label}: expected NVRTC kernel\n{txt}")

            # 2. Standalone materialized inputs MUST stay on precompiled fast_* kernels.
            materialized_cases = [
                ("standalone F.silu fp32", lambda: F.silu(x_nchw), "k_fast_unary_f32_vec4<38>"),
                ("standalone F.silu bf16", lambda: F.silu(x_bf), "k_silu_16f_vec2<true>"),
                ("standalone nn.SiLU fp32", lambda: silu_mod(x_nchw), "k_fast_unary_f32_vec4<38>"),
                ("standalone F.gelu fp32", lambda: F.gelu(x_bsd), "k_fast_unary_f32_vec4<37>"),
                ("standalone F.gelu bf16", lambda: F.gelu(xb_bf), "k_fast_unary_16f_vec8<37, true>"),
                ("standalone F.hardtanh fp16", lambda: F.hardtanh(x_16, -1.0, 1.0), "k_fast_unary_16f_vec8<30, false>"),
            ]
            for label, fn, expected_kernel in materialized_cases:
                kcnt, _, txt, _ = _profile_region(fn)
                self.assertEqual(kcnt, 1, msg=f"{label}: expected 1 kernel, got {kcnt}\n{txt}")
                self.assertIn(expected_kernel, txt, msg=f"{label}: expected precompiled {expected_kernel}\n{txt}")
                self.assertNotIn("jittor_nvrtc_kernel", txt, msg=f"{label}: should not use NVRTC\n{txt}")

            # 3. Excluded op (F.hardswish), stop_fuse(), and non-fusible producers keep fast_*.
            self.assertEqual(F.hardswish(x_nchw * sc + bi)._producer_op(), "fast_unary_ext")
            zf = (x_nchw * sc + bi).stop_fuse()
            self.assertEqual(F.silu(zf)._producer_op(), "fast_silu")
            w_lin = torch.randn(128, 128, device="cuda", dtype=torch.float32)
            lin_out = F.linear(x_bsd, w_lin)
            self.assertEqual(F.silu(lin_out)._producer_op(), "fast_silu")

    def test_fuse_op_limit_does_not_increase_launches(self):
        """Under tight fuse_op_limit / fuse_op_hard_limit, keep precompiled fast_* ops."""
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            x16 = torch.randn(4, 16, 16, 16, device="cuda", dtype=torch.float16)
            s16 = torch.randn(1, 16, 1, 1, device="cuda", dtype=torch.float16)
            b16 = torch.randn(1, 16, 1, 1, device="cuda", dtype=torch.float16)
            x32, s32, b32 = x16.float(), s16.float(), b16.float()
            jt.sync_all(True)

            with jt.flag_scope(fuse_op_limit=2):
                for label, fn, expected_op in (
                    ("fp16 hardtanh L=2", lambda: F.hardtanh(x16 * s16 + b16, -1.0, 1.0), "fast_unary_ext"),
                    ("fp16 clamp L=2", lambda: torch.clamp((x16 + b16) * s16, -1.0, 1.0), "fast_unary_ext"),
                    ("fp16 silu L=2", lambda: F.silu(x16 * s16 + b16), "fast_silu"),
                    ("fp16 gelu L=2", lambda: F.gelu(x16 * s16 + b16), "fast_unary_ext"),
                    ("fp16 hardsigmoid L=2", lambda: F.hardsigmoid(x16 * s16 + b16), "fast_unary_ext"),
                ):
                    self.assertEqual(fn()._producer_op(), expected_op, msg=f"{label}: should keep {expected_op}")
                    kcnt, _, txt, _ = _profile_region(fn)
                    self.assertLessEqual(
                        kcnt, 2, msg=f"{label}: expected <= 2 launches under fuse_op_limit=2, got {kcnt}\n{txt}"
                    )

            with jt.flag_scope(fuse_op_hard_limit=4):
                for label, fn in (
                    ("fp32 gelu H=4", lambda: F.gelu(x32 * s32 + b32)),
                    ("fp32 softplus H=4", lambda: F.softplus(x32 * s32 + b32)),
                    ("fp32 logsigmoid H=4", lambda: F.logsigmoid(x32 * s32 + b32)),
                ):
                    self.assertEqual(fn()._producer_op(), "fast_unary_ext", msg=f"{label}: should keep fast_unary_ext")
                    kcnt, _, txt, _ = _profile_region(fn)
                    self.assertLessEqual(
                        kcnt, 2, msg=f"{label}: expected <= 2 launches under fuse_op_hard_limit=4, got {kcnt}\n{txt}"
                    )

    def test_extreme_values_and_exhaustive_fp16_bf16_parity(self):
        """Audit extreme FP32 values (including Hardswish) and all 65,536 FP16/BF16 values."""
        with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
            vals_f32 = np.array([
                3.4028235e38, -3.4028235e38, 1e38, -1e38, 1e20, -1e20,
                100.0, -100.0, 20.0, -20.0,
                np.nextafter(np.float32(-6.0), np.float32(-np.inf)), -6.0, np.nextafter(np.float32(-6.0), np.float32(0.0)),
                np.nextafter(np.float32(6.0), np.float32(0.0)), 6.0, np.nextafter(np.float32(6.0), np.float32(np.inf)),
                np.nextafter(np.float32(-3.0), np.float32(-np.inf)), -3.0, np.nextafter(np.float32(-3.0), np.float32(0.0)),
                np.nextafter(np.float32(3.0), np.float32(0.0)), 3.0, np.nextafter(np.float32(3.0), np.float32(np.inf)),
                np.nextafter(np.float32(0.0), np.float32(-1.0)), np.nextafter(np.float32(0.0), np.float32(1.0)),
                1.0, -1.0, 1e-6, -1e-6, 1e-38, -1e-38, 1.4e-45, -1.4e-45,
                0.0, -0.0, float("inf"), float("-inf"), float("nan"),
                -2.724609375, 0.5, -0.5,
            ], dtype=np.float32)
            x32 = torch.tensor(vals_f32, device="cuda", dtype=torch.float32)
            one32 = torch.ones((1,), device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            # Hardswish stays on fast_unary_ext: 1e38 -> 1e38 (not inf), -inf -> 0.0 (not NaN).
            hw_lazy = F.hardswish(x32 * one32)
            self.assertEqual(hw_lazy._producer_op(), "fast_unary_ext")
            hw_ref = F.hardswish(x32)
            hw_l = hw_lazy.cpu().numpy()
            hw_r = hw_ref.cpu().numpy()
            idx_1e38 = int(np.where(vals_f32 == np.float32(1e38))[0][0])
            idx_ninf = int(np.where(np.isneginf(vals_f32))[0][0])
            self.assertTrue(np.isfinite(hw_l[idx_1e38]) and hw_l[idx_1e38] == hw_r[idx_1e38], f"hardswish(1e38)={hw_l[idx_1e38]}")
            self.assertEqual(float(hw_l[idx_ninf]), 0.0, f"hardswish(-inf)={hw_l[idx_ninf]}")
            np.testing.assert_array_equal(np.isnan(hw_l), np.isnan(hw_r))

            # Every allowlisted FP32 op matches materialized fast_* on extremes (<= 1 ULP).
            for name, fn in (
                ("silu", F.silu),
                ("gelu_none", lambda t: F.gelu(t, approximate="none")),
                ("gelu_tanh", lambda t: F.gelu(t, approximate="tanh")),
                ("hardsigmoid", F.hardsigmoid),
                ("clamp", lambda t: torch.clamp(t, -2.0, 3.0)),
                ("hardtanh", lambda t: F.hardtanh(t, -2.0, 3.0)),
                ("leaky_relu", lambda t: F.leaky_relu(t, 0.1)),
                ("softplus", F.softplus),
                ("mish", F.mish),
                ("logsigmoid", F.logsigmoid),
                ("softsign", F.softsign),
                ("tanhshrink", F.tanhshrink),
                ("rsqrt", torch.rsqrt),
                ("log2", torch.log2),
                ("deg2rad", torch.deg2rad),
                ("rad2deg", torch.rad2deg),
            ):
                r_np = fn(x32).cpu().numpy()
                l_np = fn(x32 * one32).cpu().numpy()
                nan_r, nan_l = np.isnan(r_np), np.isnan(l_np)
                inf_r, inf_l = np.isinf(r_np), np.isinf(l_np)
                np.testing.assert_array_equal(nan_l, nan_r, err_msg=f"fp32:{name} NaN mismatch")
                np.testing.assert_array_equal(inf_l, inf_r, err_msg=f"fp32:{name} inf mismatch")
                both_inf = inf_r & inf_l
                if np.any(both_inf):
                    np.testing.assert_array_equal(
                        np.sign(l_np[both_inf]), np.sign(r_np[both_inf]),
                        err_msg=f"fp32:{name} inf sign mismatch",
                    )
                fin = ~(nan_r | inf_r)
                if np.any(fin):
                    max_ulp = int(np.max(_ulp_diff_f32(r_np[fin], l_np[fin])))
                    self.assertLessEqual(max_ulp, 1, msg=f"fp32:{name} exceeded 1 ULP on extremes (max={max_ulp})")

            # Exhaustive 65,536-value FP16 & BF16 bit-exact sweep for all half-precision allowlisted ops.
            all_u16 = np.arange(65536, dtype=np.uint16)
            x16 = torch.tensor(all_u16.view(np.float16), device="cuda", dtype=torch.float16)
            one16 = torch.ones((1,), device="cuda", dtype=torch.float16)
            all_f32_bf16 = (all_u16.astype(np.uint32) << 16).view(np.float32)
            xbf = torch.tensor(all_f32_bf16, device="cuda", dtype=torch.float32).bfloat16()
            onebf = torch.ones((1,), device="cuda", dtype=torch.bfloat16)
            jt.sync_all(True)

            half_ops = (
                ("silu", F.silu),
                ("gelu_none", lambda t: F.gelu(t, approximate="none")),
                ("hardsigmoid", F.hardsigmoid),
                ("clamp", lambda t: torch.clamp(t, -2.0, 3.0)),
                ("hardtanh", lambda t: F.hardtanh(t, -2.0, 3.0)),
            )
            for dt_label, xt, onet in (("fp16", x16, one16), ("bf16", xbf, onebf)):
                for name, fn in half_ops:
                    r_np = fn(xt).float().cpu().numpy()
                    l_np = fn(xt * onet).float().cpu().numpy()
                    nan_r, nan_l = np.isnan(r_np), np.isnan(l_np)
                    np.testing.assert_array_equal(nan_l, nan_r, err_msg=f"{dt_label}:{name} NaN mismatch")
                    non_nan = ~nan_r
                    diff_cnt = int(np.sum(r_np.view(np.uint32)[non_nan] != l_np.view(np.uint32)[non_nan]))
                    self.assertEqual(diff_cnt, 0, msg=f"{dt_label}:{name} had {diff_cnt} bit diffs across 65,536 values")

    def test_lazy_chain_strictly_reduces_allocated_vram(self):
        with jt.flag_scope(use_cuda=1), torch.no_grad():
            x = torch.randn(16, 128, 56, 56, device="cuda", dtype=torch.float32)  # ~24.5 MiB
            sc = torch.randn(1, 128, 1, 1, device="cuda", dtype=torch.float32)
            bi = torch.randn(1, 128, 1, 1, device="cuda", dtype=torch.float32)
            jt.sync_all(True)

            # Warm up both paths first.
            F.silu(x * sc + bi).sync()
            z0 = x * sc + bi
            z0.sync()
            F.silu(z0).sync()
            del z0

            def measure_peak(fn):
                torch.cuda.synchronize()
                jt.gc()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                out = fn()
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()
                del out
                return peak

            peak_fused_silu = measure_peak(lambda: F.silu(x * sc + bi))

            def two_step_silu():
                z = x * sc + bi
                z.sync()
                return F.silu(z)

            peak_two_step_silu = measure_peak(two_step_silu)
            tensor_bytes = x.numel() * 4
            self.assertLessEqual(
                peak_fused_silu + int(tensor_bytes * 0.8),
                peak_two_step_silu,
                msg=f"Fused SiLU peak {peak_fused_silu} should save ~1 tensor ({tensor_bytes} B) vs two-step {peak_two_step_silu}",
            )

            peak_fused_gelu = measure_peak(lambda: F.gelu(x * sc + bi))

            def two_step_gelu():
                z = x * sc + bi
                z.sync()
                return F.gelu(z)

            peak_two_step_gelu = measure_peak(two_step_gelu)
            self.assertLessEqual(
                peak_fused_gelu + int(tensor_bytes * 0.8),
                peak_two_step_gelu,
                msg=f"Fused GELU peak {peak_fused_gelu} should save ~1 tensor ({tensor_bytes} B) vs two-step {peak_two_step_gelu}",
            )

    def test_parity_edge_cases_and_training_grad_safety(self):
        rng = np.random.default_rng(20261215)
        with jt.flag_scope(use_cuda=1):
            # 1. Forward + backward numerical parity across fp32/fp16/bf16
            for dt, rtol, atol in (
                (torch.float32, 1e-4, 1e-5),
                (torch.float16, 2e-2, 2e-2),
                (torch.bfloat16, 4e-2, 4e-2),
            ):
                x_np = rng.standard_normal((2, 8, 6, 6)).astype(np.float32)
                s_np = rng.standard_normal((1, 8, 1, 1)).astype(np.float32)
                b_np = rng.standard_normal((1, 8, 1, 1)).astype(np.float32)

                xg = torch.tensor(x_np, device="cuda", dtype=dt, requires_grad=True)
                sg = torch.tensor(s_np, device="cuda", dtype=dt, requires_grad=True)
                bg = torch.tensor(b_np, device="cuda", dtype=dt, requires_grad=True)

                # Training forward on lazy chain stays on fast_silu (no extra saved intermediates).
                y_silu = F.silu(xg * sg + bg)
                self.assertEqual(y_silu._producer_op(), "fast_silu")

                for name, fn in (
                    ("silu", F.silu),
                    ("gelu", F.gelu),
                    ("gelu_tanh", lambda z: F.gelu(z, approximate="tanh")),
                    ("leaky_relu", lambda z: F.leaky_relu(z, 0.1)),
                    ("hardswish", F.hardswish),
                    ("hardsigmoid", F.hardsigmoid),
                    ("hardtanh", lambda z: F.hardtanh(z, -1.0, 1.0)),
                    ("softplus", lambda z: F.softplus(z, beta=1.5, threshold=15.0)),
                    ("mish", F.mish),
                    ("logsigmoid", F.logsigmoid),
                    ("softsign", F.softsign),
                    ("tanhshrink", F.tanhshrink),
                    ("clamp", lambda z: torch.clamp(z, -1.0, 1.0)),
                ):
                    with torch.no_grad():
                        z_mat = xg.detach() * sg.detach() + bg.detach()
                        z_mat.sync()
                        y_mat = fn(z_mat)
                        y_inf = fn(xg.detach() * sg.detach() + bg.detach())
                        np.testing.assert_allclose(
                            y_inf.float().cpu().numpy(),
                            y_mat.float().cpu().numpy(),
                            rtol=rtol,
                            atol=atol,
                            err_msg=f"infer parity failed for {name} {dt}",
                        )

                    y_tr = fn(xg * sg + bg)
                    gx, gs, gb = torch.autograd.grad(y_tr.float().sum(), [xg, sg, bg])
                    # Materialized-intermediate GPU reference (identical dtype quantization).
                    z_tr_mat = xg * sg + bg
                    z_tr_mat.sync()
                    y_tr_mat = fn(z_tr_mat)
                    gxm, gsm, gbm = torch.autograd.grad(y_tr_mat.float().sum(), [xg, sg, bg])
                    np.testing.assert_allclose(y_tr.float().cpu().numpy(), y_tr_mat.float().cpu().numpy(), rtol=rtol, atol=atol, err_msg=f"train mat fwd {name} {dt}")
                    np.testing.assert_allclose(gx.float().cpu().numpy(), gxm.float().cpu().numpy(), rtol=rtol, atol=atol, err_msg=f"train mat gx {name} {dt}")
                    np.testing.assert_allclose(gs.float().cpu().numpy(), gsm.float().cpu().numpy(), rtol=rtol, atol=atol, err_msg=f"train mat gs {name} {dt}")
                    np.testing.assert_allclose(gb.float().cpu().numpy(), gbm.float().cpu().numpy(), rtol=rtol, atol=atol, err_msg=f"train mat gb {name} {dt}")

                    # CPU fp32 reference for fp32 and smooth low-precision ops (piecewise
                    # kink ops like clamp/hardtanh can quantize across exact boundaries in bf16/fp16).
                    if dt == torch.float32 or name not in ("clamp", "hardtanh", "leaky_relu", "hardsigmoid", "hardswish"):
                        xc = xg.detach().float().cpu().requires_grad_(True)
                        sc_c = sg.detach().float().cpu().requires_grad_(True)
                        bc_c = bg.detach().float().cpu().requires_grad_(True)
                        yc = fn(xc * sc_c + bc_c)
                        gxc, gsc, gbc = torch.autograd.grad(yc.sum(), [xc, sc_c, bc_c])
                        np.testing.assert_allclose(y_tr.float().cpu().numpy(), yc.detach().numpy(), rtol=rtol, atol=atol, err_msg=f"train cpu fwd {name} {dt}")
                        np.testing.assert_allclose(gx.float().cpu().numpy(), gxc.numpy(), rtol=rtol, atol=atol, err_msg=f"train cpu gx {name} {dt}")
                        np.testing.assert_allclose(gs.float().cpu().numpy(), gsc.numpy(), rtol=rtol, atol=atol, err_msg=f"train cpu gs {name} {dt}")
                        np.testing.assert_allclose(gb.float().cpu().numpy(), gbc.numpy(), rtol=rtol, atol=atol, err_msg=f"train cpu gb {name} {dt}")

            # 2. Multi-consumer, 0-size, scalar, >8D, non-contiguous, in-place, torch.compile
            with torch.no_grad():
                x = torch.randn(4, 16, 8, 8, device="cuda")
                s = torch.randn(1, 16, 1, 1, device="cuda")
                b = torch.randn(1, 16, 1, 1, device="cuda")
                z_ref = x * s + b
                z_ref.sync()

                # Multi-consumer (both elementwise and matmul sibling)
                z = x * s + b
                y1 = F.silu(z)
                y2 = z + 1.0
                np.testing.assert_allclose(y1.cpu().numpy(), F.silu(z_ref).cpu().numpy(), rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(y2.cpu().numpy(), (z_ref + 1.0).cpu().numpy(), rtol=1e-5, atol=1e-6)

                w = torch.randn(8, 8, device="cuda")
                z = x * s + b
                y1 = F.silu(z)
                y2 = z @ w
                np.testing.assert_allclose(y1.cpu().numpy(), F.silu(z_ref).cpu().numpy(), rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(y2.cpu().numpy(), (z_ref @ w).cpu().numpy(), rtol=1e-4, atol=1e-5)

                # 0-size & scalar & >8D
                x0 = torch.randn(0, 16, 8, 8, device="cuda")
                self.assertEqual(tuple(F.silu(x0 * s + b).shape), (0, 16, 8, 8))
                self.assertEqual(tuple(F.gelu(x0 * s + b).shape), (0, 16, 8, 8))

                xs = torch.randn((), device="cuda")
                ss = torch.randn((), device="cuda")
                zs = xs * ss + 0.5
                zs.sync()
                np.testing.assert_allclose(F.silu(xs * ss + 0.5).cpu().numpy(), F.silu(zs).cpu().numpy(), rtol=1e-5, atol=1e-6)

                x9 = torch.randn(1, 1, 1, 1, 1, 1, 2, 2, 4, device="cuda")
                s9 = torch.randn(1, 1, 1, 1, 1, 1, 1, 1, 4, device="cuda")
                z9 = x9 * s9 + 0.1
                z9.sync()
                np.testing.assert_allclose(F.silu(x9 * s9 + 0.1).cpu().numpy(), F.silu(z9).cpu().numpy(), rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(F.gelu(x9 * s9 + 0.1).cpu().numpy(), F.gelu(z9).cpu().numpy(), rtol=1e-5, atol=1e-6)

                # Non-contiguous view + in-place identity & alias visibility
                xt = x.transpose(1, 2)
                np.testing.assert_allclose(F.silu(xt).cpu().numpy(), F.silu(xt.contiguous()).cpu().numpy(), rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(F.gelu(xt).cpu().numpy(), F.gelu(xt.contiguous()).cpu().numpy(), rtol=1e-5, atol=1e-6)

                z_ip = x * s + b
                alias_ip = z_ip.view_as(z_ip)
                r_ip = F.hardtanh(z_ip, -0.5, 0.5, inplace=True)
                expected_ip = np.clip(z_ref.cpu().numpy(), -0.5, 0.5)
                self.assertIs(r_ip, z_ip)
                np.testing.assert_allclose(r_ip.cpu().numpy(), expected_ip, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(z_ip.cpu().numpy(), expected_ip, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(alias_ip.cpu().numpy(), expected_ip, rtol=1e-5, atol=1e-6)

                # torch.compile(mode="reduce-overhead")
                def compiled_block(a, sc_, bi_):
                    return F.silu(a * sc_ + bi_), F.gelu(a * sc_ + bi_)

                c_block = torch.compile(compiled_block, mode="reduce-overhead")
                try:
                    for _ in range(5):
                        r1, r2 = c_block(x, s, b)
                    e1, e2 = compiled_block(x, s, b)
                    np.testing.assert_allclose(r1.cpu().numpy(), e1.cpu().numpy(), rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(r2.cpu().numpy(), e2.cpu().numpy(), rtol=1e-5, atol=1e-6)
                finally:
                    c_block.invalidate()


if __name__ == "__main__":
    unittest.main()
