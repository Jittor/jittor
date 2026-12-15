"""Regression tests for CUDA vertical activation fusion and precision-policy alignment.

Verifies:
1. Gradient-free lazy elementwise/broadcast producers fuse vertically with
   NVRTC-compatible activations (F.silu, nn.SiLU, F.gelu, nn.GELU, F.relu,
   F.leaky_relu, F.hardswish, F.hardsigmoid, F.hardtanh, F.softplus, F.mish,
   F.logsigmoid, F.softsign, F.tanhshrink, torch.clamp, torch.rsqrt, torch.log2)
   into a single NVRTC kernel with strictly lower allocated VRAM than two-step
   materialized execution.
2. Materialized standalone inputs, non-fusible producers (e.g. F.linear),
   stop_fuse() inputs, and grad-enabled training inputs stay on precompiled
   fast_silu / fast_unary_ext paths (zero standalone or training VRAM regression).
3. Exact numerical parity (forward & backward across fp32/fp16/bf16, multi-consumer
   DAGs, 0-size, scalars, >8D, non-contiguous views, in-place, and torch.compile).
"""

import re
import unittest

import jittor as jt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _profile_region(fn):
    """Warm up once, then return (kernel_count, total_alloc_mib, summary_text)."""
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


class TestVerticalActivationFusion(unittest.TestCase):
    def setUp(self):
        if not jt.has_cuda:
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

            silu_mod = nn.SiLU()
            gelu_mod = nn.GELU()
            jt.sync_all(True)

            # 1. Lazy elementwise/broadcast chains MUST fuse into 1 NVRTC kernel.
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
                ("F.leaky_relu fp32", lambda: F.leaky_relu((x_bsd + b_d) * m_bs, 0.1)),
                ("F.hardswish fp32", lambda: F.hardswish((x_bsd + b_d) * m_bs)),
                ("F.hardsigmoid fp32", lambda: F.hardsigmoid((x_bsd + b_d) * m_bs)),
                ("F.hardsigmoid bf16", lambda: F.hardsigmoid((xb_bf + bd_bf) * mb_bf)),
                ("F.hardtanh fp32", lambda: F.hardtanh((x_bsd + b_d) * m_bs, -1.0, 1.0)),
                ("F.hardtanh bf16", lambda: F.hardtanh((xb_bf + bd_bf) * mb_bf, -1.0, 1.0)),
                ("F.softplus fp32", lambda: F.softplus((x_bsd + b_d) * m_bs, beta=1.5, threshold=15.0)),
                ("F.mish fp32", lambda: F.mish((x_bsd + b_d) * m_bs)),
                ("F.logsigmoid fp32", lambda: F.logsigmoid((x_bsd + b_d) * m_bs)),
                ("F.softsign fp32", lambda: F.softsign((x_bsd + b_d) * m_bs)),
                ("F.tanhshrink fp32", lambda: F.tanhshrink((x_bsd + b_d) * m_bs)),
                ("torch.clamp fp32", lambda: torch.clamp((x_bsd + b_d) * m_bs, -1.0, 1.0)),
                ("torch.clamp bf16", lambda: torch.clamp((xb_bf + bd_bf) * mb_bf, -1.0, 1.0)),
            ]
            for label, fn in fused_cases:
                kcnt, _, txt, _ = _profile_region(fn)
                self.assertEqual(kcnt, 1, msg=f"{label}: expected 1 fused kernel, got {kcnt}\n{txt}")
                self.assertIn("jittor_nvrtc_kernel", txt, msg=f"{label}: expected NVRTC kernel\n{txt}")
                self.assertNotIn("fast_silu", txt, msg=f"{label}: unexpected fast_silu launch\n{txt}")
                self.assertNotIn("fast_unary_ext", txt, msg=f"{label}: unexpected fast_unary_ext launch\n{txt}")

            xp = x_bsd.abs() + 0.5
            bp = b_d.abs() + 0.5
            mp = m_bs + 0.5
            jt.sync_all(True)
            for label, fn in (
                ("torch.rsqrt fp32", lambda: torch.rsqrt((xp + bp) * mp)),
                ("torch.log2 fp32", lambda: torch.log2((xp + bp) * mp)),
            ):
                kcnt, _, txt, _ = _profile_region(fn)
                self.assertEqual(kcnt, 1, msg=f"{label}: expected 1 fused kernel, got {kcnt}\n{txt}")
                self.assertIn("jittor_nvrtc_kernel", txt, msg=f"{label}: expected NVRTC kernel\n{txt}")

            # 2. Standalone materialized inputs MUST remain on precompiled fast_* ops.
            for label, fn in (
                ("standalone F.silu fp32", lambda: F.silu(x_nchw)),
                ("standalone F.silu bf16", lambda: F.silu(x_bf)),
                ("standalone nn.SiLU fp32", lambda: silu_mod(x_nchw)),
                ("standalone F.gelu fp32", lambda: F.gelu(x_bsd)),
                ("standalone F.gelu bf16", lambda: F.gelu(xb_bf)),
            ):
                kcnt, _, txt, _ = _profile_region(fn)
                self.assertEqual(kcnt, 1, msg=f"{label}: expected 1 kernel, got {kcnt}\n{txt}")
                self.assertNotIn("jittor_nvrtc_kernel", txt, msg=f"{label}: should stay on precompiled fast path\n{txt}")

            # 3. stop_fuse() and non-fusible producers (F.linear) keep fast_silu.
            zf = (x_nchw * sc + bi).stop_fuse()
            self.assertEqual(F.silu(zf)._producer_op(), "fast_silu")
            w_lin = torch.randn(128, 128, device="cuda", dtype=torch.float32)
            lin_out = F.linear(x_bsd, w_lin)
            self.assertEqual(F.silu(lin_out)._producer_op(), "fast_silu")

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
                ):
                    with torch.no_grad():
                        y_inf = fn(xg * sg + bg)
                        z_mat = xg * sg + bg
                        z_mat.sync()
                        y_mat = fn(z_mat)
                        np.testing.assert_allclose(
                            y_inf.float().cpu().numpy(),
                            y_mat.float().cpu().numpy(),
                            rtol=rtol,
                            atol=atol,
                            err_msg=f"infer parity failed for {name} {dt}",
                        )

                    y_tr = fn(xg * sg + bg)
                    gx, gs, gb = torch.autograd.grad(y_tr.float().sum(), [xg, sg, bg])
                    xc = xg.detach().float().cpu().requires_grad_(True)
                    sc_c = sg.detach().float().cpu().requires_grad_(True)
                    bc_c = bg.detach().float().cpu().requires_grad_(True)
                    yc = fn(xc * sc_c + bc_c)
                    gxc, gsc, gbc = torch.autograd.grad(yc.sum(), [xc, sc_c, bc_c])
                    np.testing.assert_allclose(y_tr.float().cpu().numpy(), yc.detach().numpy(), rtol=rtol, atol=atol, err_msg=f"train fwd {name} {dt}")
                    np.testing.assert_allclose(gx.float().cpu().numpy(), gxc.numpy(), rtol=rtol, atol=atol, err_msg=f"train gx {name} {dt}")
                    np.testing.assert_allclose(gs.float().cpu().numpy(), gsc.numpy(), rtol=rtol, atol=atol, err_msg=f"train gs {name} {dt}")
                    np.testing.assert_allclose(gb.float().cpu().numpy(), gbc.numpy(), rtol=rtol, atol=atol, err_msg=f"train gb {name} {dt}")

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

                # Non-contiguous view + in-place
                xt = x.transpose(1, 2)
                np.testing.assert_allclose(F.silu(xt).cpu().numpy(), F.silu(xt.contiguous()).cpu().numpy(), rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(F.gelu(xt).cpu().numpy(), F.gelu(xt.contiguous()).cpu().numpy(), rtol=1e-5, atol=1e-6)

                z_ip = x * s + b
                r_ip = F.hardtanh(z_ip, -0.5, 0.5, inplace=True)
                np.testing.assert_allclose(r_ip.cpu().numpy(), np.clip(z_ref.cpu().numpy(), -0.5, 0.5), rtol=1e-5, atol=1e-6)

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
