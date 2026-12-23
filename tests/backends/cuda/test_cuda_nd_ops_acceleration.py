"""Targeted CUDA regression tests for ND operator accelerations:

1. 2D/3D/5D GroupNorm CUDA fast path (fwd + bwd, optional affine, half vectorization, SiLU fusion).
2. 3D Convolution cuDNN Backend Graph API (fwd + bwd_x + bwd_w, groups, TF32, ndhwc, plan cache).
3. Lock-free output-centric CUDA ISTFT overlap-add (real & complex, fwd + bwd, stop_grad window, VRAM).
4. 3D & 5D F.pad CUDA fast path (constant/replicate/reflect/circular, fwd + lock-free bwd + double-bwd).
"""

import unittest
import numpy as np
import jittor as jt
import jittor.nn as nn
from _helpers import capability as _test_capability
from _helpers.runtime_policy import preserve_policy as _test_preserve_policy
from jittor._runtime.dispatch import override_kernel
from jittor.backends.cuda.kernels.nn.group_norm_cuda import _group_norm_cuda
from jittor.backends.cuda.kernels.misc.istft_cuda import _istft_overlap_add_cuda
from jittor.backends.cuda.kernels.nn.pad_nd_cuda import _pad_nd_cuda

_HAS_CUDA = _test_capability.check_accelerator("cuda", backend=jt).enabled


def _rel_err(got, ref):
    scale = max(1.0, float(np.abs(ref).max()))
    return float(np.abs(got - ref).max()) / scale


@unittest.skipUnless(_HAS_CUDA, "CUDA required")
class TestGroupNormNDCuda(unittest.TestCase):
    def tearDown(self):
        jt.sync_all()

    def test_nd_forward_and_backward_dtypes(self):
        cases = (
            ((2, 16), 4, "float32"),
            ((2, 16, 32), 4, "float32"),
            ((2, 16, 13), 4, "float32"),
            ((2, 32, 64), 8, "bfloat16"),
            ((2, 32, 64), 8, "float16"),
            ((1, 32, 4, 8, 8), 8, "float32"),
            ((1, 32, 4, 8, 8), 8, "bfloat16"),
            ((1, 32, 4, 8, 8), 8, "float16"),
            ((2, 32, 3, 5, 7), 8, "bfloat16"),
        )
        for shape, groups, dt in cases:
            with self.subTest(shape=shape, groups=groups, dtype=dt):
                rng = np.random.RandomState(sum(shape))
                x_np = rng.randn(*shape).astype("float32")
                w_np = rng.randn(shape[1]).astype("float32")
                b_np = rng.randn(shape[1]).astype("float32")
                cot_np = rng.randn(*shape).astype("float32")

                def run(use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda):
                        x = jt.array(x_np).cast(dt)
                        w = jt.array(w_np).cast(dt)
                        b = jt.array(b_np).cast(dt)
                        if use_cuda:
                            self.assertIsNotNone(_group_norm_cuda(x, groups, w, b, 1e-5))
                        y = nn.group_norm(x, groups, w, b, 1e-5)
                        self.assertEqual(tuple(y.shape), shape)
                        self.assertEqual(str(y.dtype), dt)
                        cot = jt.array(cot_np).cast(dt)
                        grads = jt.grad((y.float32() * cot.float32()).sum(), [x, w, b])
                        return [t.float32().numpy() for t in [y] + list(grads)]

                ref = run(0)
                got = run(1)
                tol = 2e-3 if dt == "float32" else 4e-2
                for lbl, g, r in zip(("y", "gx", "gw", "gb"), got, ref):
                    self.assertLess(_rel_err(g, r), tol, f"{shape} {dt} {lbl}")

    def test_optional_weight_bias_none(self):
        cases = (
            ((2, 16, 32), 4, "float32", False, False),
            ((2, 16, 32), 4, "bfloat16", True, False),
            ((2, 16, 32), 4, "float16", False, True),
            ((1, 32, 4, 8, 8), 8, "bfloat16", False, False),
        )
        for shape, groups, dt, has_w, has_b in cases:
            with self.subTest(shape=shape, dtype=dt, has_w=has_w, has_b=has_b):
                rng = np.random.RandomState(17)
                x_np = rng.randn(*shape).astype("float32")
                w_np = rng.randn(shape[1]).astype("float32") if has_w else None
                b_np = rng.randn(shape[1]).astype("float32") if has_b else None
                cot_np = rng.randn(*shape).astype("float32")

                def run(use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda):
                        x = jt.array(x_np).cast(dt)
                        w = jt.array(w_np).cast(dt) if has_w else None
                        b = jt.array(b_np).cast(dt) if has_b else None
                        y = nn.group_norm(x, groups, w, b, 1e-5)
                        cot = jt.array(cot_np).cast(dt)
                        targets = [x] + ([w] if has_w else []) + ([b] if has_b else [])
                        grads = jt.grad((y.float32() * cot.float32()).sum(), targets)
                        return [t.float32().numpy() for t in [y] + list(grads)]

                ref = run(0)
                got = run(1)
                tol = 2e-3 if dt == "float32" else 4e-2
                for idx, (g, r) in enumerate(zip(got, ref)):
                    self.assertLess(_rel_err(g, r), tol, f"out#{idx}")

    def test_nd_silu_vertical_fusion_and_non_contiguous(self):
        rng = np.random.RandomState(23)
        for shape, dt in (((1, 64, 1024), "bfloat16"), ((1, 32, 4, 8, 8), "bfloat16")):
            x_np = rng.randn(*shape).astype("float32")
            w_np = rng.randn(shape[1]).astype("float32")
            b_np = rng.randn(shape[1]).astype("float32")
            cot_np = rng.randn(*shape).astype("float32")

            def run(use_cuda, fused=True, noncontig=False):
                with jt.flag_scope(use_cuda=use_cuda):
                    x = jt.array(x_np).cast(dt)
                    if noncontig and len(shape) == 5:
                        x = x.transpose(0, 2, 1, 3, 4).sync().transpose(0, 2, 1, 3, 4)
                    w = jt.array(w_np).cast(dt)
                    b = jt.array(b_np).cast(dt)
                    y = nn.group_norm(x, 8, w, b, 1e-5)
                    out = nn.silu(y if fused else (y + 0.0))
                    cot = jt.array(cot_np).cast(dt)
                    grads = jt.grad((out.float32() * cot.float32()).sum(), [x, w, b])
                    return [out] + list(grads)

            ref = [t.float32().numpy() for t in run(0, fused=True)]
            got = [t.float32().numpy() for t in run(1, fused=True, noncontig=(len(shape) == 5))]
            for g, r in zip(got, ref):
                self.assertLess(_rel_err(g, r), 4e-2)

            # Verify vertical fusion takes fewer CUDA kernel launches than unfused
            def count_kernels(fused):
                jt.sync(run(1, fused=fused), True)
                with jt.flag_scope(use_cuda=1), jt.profile() as p:
                    jt.sync(run(1, fused=fused), True)
                return len(p.result.kernel_records)

            self.assertLess(count_kernels(True), count_kernels(False))

    def test_5d_bf16_vram_not_worse_than_generic(self):
        shape = (1, 128, 8, 32, 32)
        with jt.flag_scope(use_cuda=1):
            x = jt.randn(shape).bfloat16()
            w = jt.ones((shape[1],)).bfloat16()
            b = jt.zeros((shape[1],)).bfloat16()
            dy = jt.randn(shape).bfloat16()
            jt.sync([x, w, b, dy], True)

            def measure_peak(use_fast):
                jt.sync_all(True)
                jt.gc()
                jt.core.reset_device_memory_peak(0)
                ctx = override_kernel("nn.group_norm", "cuda", None) if not use_fast else None
                if ctx is not None:
                    ctx.__enter__()
                try:
                    xi = x.detach().start_grad()
                    wi = w.detach().start_grad()
                    bi = b.detach().start_grad()
                    y = nn.silu(nn.group_norm(xi, 32, wi, bi, 1e-6))
                    grads = jt.grad((y * dy).sum(), [xi, wi, bi])
                    jt.sync(list(grads), True)
                finally:
                    if ctx is not None:
                        ctx.__exit__(None, None, None)
                return int(jt.core.device_memory_peak(0))

            # Warm up both paths once
            measure_peak(False)
            measure_peak(True)
            peak_generic = measure_peak(False)
            peak_fast = measure_peak(True)
            self.assertLessEqual(peak_fast, peak_generic)


    def test_constant_input_affine_bias_no_cancellation(self):
        cases = (
            ("float32", (2, 4, 7), 1000.0, 1e-6),
            ("float32", (2, 4, 7), 100000.0, 1e-6),
            ("float16", (2, 4, 8), 1024.0, 1e-4),
            ("bfloat16", (2, 4, 8), 1024.0, 1e-4),
            ("float32", (1, 4, 2, 4, 4), 1000.0, 1e-6),
        )
        for dt, shape, val, tol in cases:
            with self.subTest(dtype=dt, shape=shape, val=val):
                with jt.flag_scope(use_cuda=1):
                    x = jt.array(np.full(shape, val, dtype="float32")).cast(dt)
                    w = jt.ones((shape[1],)).cast(dt)
                    b = jt.full((shape[1],), 0.01).cast(dt)
                    y = nn.group_norm(x, 2, w, b, 1e-5).float32().numpy()
                    want = float(b[0].float32().numpy())
                    self.assertLessEqual(float(np.max(np.abs(y - want))), tol)
        # Also verify 4D NHWC channels-last path has no affine bias cancellation.
        with jt.flag_scope(use_cuda=1):
            x_nhwc = jt.array(np.full((1, 4, 4, 8), 1000.0, dtype="float32"))
            x_view = x_nhwc.transpose(0, 3, 1, 2)
            w = jt.ones((8,))
            b = jt.full((8,), 0.01)
            y_nhwc = nn.group_norm(x_view, 2, w, b, 1e-5).float32().numpy()
            self.assertLessEqual(float(np.max(np.abs(y_nhwc - 0.01))), 1e-6)

    def test_nd_second_derivatives_match_cpu(self):
        rng = np.random.RandomState(109)
        cases = (
            ("3d_no_wb", (2, 4, 5), 2, False, False, False),
            ("3d_wb", (2, 4, 5), 2, True, True, False),
            ("4d_wb_silu", (2, 8, 4, 4), 4, True, True, True),
            ("5d_wb_silu", (2, 8, 3, 4, 4), 4, True, True, True),
            ("5d_w_only", (2, 8, 3, 4, 4), 4, True, False, True),
            ("5d_b_only", (2, 8, 3, 4, 4), 4, False, True, True),
        )
        for label, shape, num_groups, has_w, has_b, silu in cases:
            with self.subTest(case=label):
                x_np = rng.randn(*shape).astype("float32")
                w_np = rng.randn(shape[1]).astype("float32")
                b_np = rng.randn(shape[1]).astype("float32")
                c_np = rng.randn(*shape).astype("float32")
                vx_np = rng.randn(*shape).astype("float32")
                vw_np = rng.randn(shape[1]).astype("float32")
                vb_np = rng.randn(shape[1]).astype("float32")

                def run_hvp(use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda):
                        x = jt.array(x_np).start_grad()
                        w = jt.array(w_np).start_grad() if has_w else None
                        b = jt.array(b_np).start_grad() if has_b else None
                        y = nn.group_norm(x, num_groups, w, b, 1e-5)
                        if silu:
                            y = nn.silu(y)
                        targets = [x] + ([w] if has_w else []) + ([b] if has_b else [])
                        grads = jt.grad((y * jt.array(c_np)).sum(), targets)
                        h_loss = (grads[0] * jt.array(vx_np)).sum()
                        idx = 1
                        if has_w:
                            h_loss = h_loss + (grads[idx] * jt.array(vw_np)).sum()
                            idx += 1
                        if has_b:
                            h_loss = h_loss + (grads[idx] * jt.array(vb_np)).sum()
                        h_targets = [x] + ([w] if has_w else []) + ([b] if (has_b and silu) else [])
                        hvps = jt.grad(h_loss, h_targets)
                        return [h.numpy() for h in hvps]

                cpu_h = run_hvp(0)
                gpu_h = run_hvp(1)
                self.assertGreater(float(np.max(np.abs(cpu_h[0]))), 1e-2)
                for got, ref in zip(gpu_h, cpu_h):
                    self.assertLessEqual(_rel_err(got, ref), 1e-4, label)

        # Also verify 4D NHWC training path second derivatives.
        x_np = rng.randn(2, 4, 4, 8).astype("float32")
        w_np = rng.randn(8).astype("float32")
        b_np = rng.randn(8).astype("float32")
        c_np = rng.randn(2, 8, 4, 4).astype("float32")
        vx_np = rng.randn(2, 4, 4, 8).astype("float32")
        vw_np = rng.randn(8).astype("float32")
        vb_np = rng.randn(8).astype("float32")

        def run_nhwc_hvp(use_cuda):
            with jt.flag_scope(use_cuda=use_cuda):
                x_nhwc = jt.array(x_np).start_grad()
                w = jt.array(w_np).start_grad()
                b = jt.array(b_np).start_grad()
                y = nn.silu(nn.group_norm(x_nhwc.transpose(0, 3, 1, 2), 4, w, b, 1e-5))
                gx, gw, gb = jt.grad((y * jt.array(c_np)).sum(), [x_nhwc, w, b])
                h_loss = (gx * jt.array(vx_np)).sum() + (gw * jt.array(vw_np)).sum() + (gb * jt.array(vb_np)).sum()
                hx, hw, hb = jt.grad(h_loss, [x_nhwc, w, b])
                return hx.numpy(), hw.numpy(), hb.numpy()

        for got, ref in zip(run_nhwc_hvp(1), run_nhwc_hvp(0)):
            self.assertLessEqual(_rel_err(got, ref), 1e-4, "nhwc_hvp")

        # Constant-input HVP must not suffer catastrophic mean cancellation.
        for val in (0.0, 0.9, 1000.0, 1000.1):
            with self.subTest(const_hvp_val=val):
                x_c = np.full((2, 4, 7), val, dtype="float32")
                c_c = rng.randn(2, 4, 7).astype("float32")
                v_c = rng.randn(2, 4, 7).astype("float32")
                with jt.flag_scope(use_cuda=1):
                    x = jt.array(x_c).start_grad()
                    y = nn.group_norm(x, 2, None, None, 1e-5)
                    (g,) = jt.grad((y * jt.array(c_c)).sum(), [x])
                    (h,) = jt.grad((g * jt.array(v_c)).sum(), [x])
                    self.assertLess(float(np.max(np.abs(h.numpy()))), 1e-5, f"const val={val}")
        # Constant-input 4D NHWC HVP (no SiLU).
        x_nhwc_c = np.full((1, 4, 4, 8), 1000.1, dtype="float32")
        w_c = np.ones((8,), dtype="float32")
        b_c = np.full((8,), 0.01, dtype="float32")
        c_nhwc = rng.randn(1, 8, 4, 4).astype("float32")
        v_nhwc = rng.randn(1, 4, 4, 8).astype("float32")
        with jt.flag_scope(use_cuda=1):
            x_nhwc = jt.array(x_nhwc_c).start_grad()
            w = jt.array(w_c).start_grad()
            b = jt.array(b_c).start_grad()
            y = nn.group_norm(x_nhwc.transpose(0, 3, 1, 2), 2, w, b, 1e-5)
            (gx,) = jt.grad((y * jt.array(c_nhwc)).sum(), [x_nhwc])
            (hx,) = jt.grad((gx * jt.array(v_nhwc)).sum(), [x_nhwc])
            self.assertLess(float(np.max(np.abs(hx.numpy()))), 1e-5, "nhwc const 1000.1")

    def test_large_numel_grid_stride_no_overflow(self):
        # Exercises total > 2**31 - stride (2,076,313,536 fp16 elems = ~4.15 GB input + 4.15 GB output).
        total_ram = int(jt.get_mem_info().total_cuda_ram)
        if total_ram < 12 * (1024 ** 3):
            self.skipTest("needs >= 12 GiB CUDA memory for 2B-element fp16 tensor")
        with jt.flag_scope(use_cuda=1):
            jt.sync_all(True)
            jt.gc()
            x = jt.zeros((1, 64, 1023, 1023, 31), dtype="float16")
            w = jt.ones((64,), dtype="float16")
            b = jt.full((64,), 0.5, dtype="float16")
            y = nn.group_norm(x, 8, w, b, 1e-5)
            y.sync(True)
            np.testing.assert_allclose(y[0, 0, 0, 0, :4].float32().numpy(), 0.5, atol=1e-3)
            np.testing.assert_allclose(y[0, 63, 1022, 1022, -4:].float32().numpy(), 0.5, atol=1e-3)
            del x, w, b, y
            jt.sync_all(True)
            jt.gc()


@_test_preserve_policy(jt, "use_cuda", "cuda_allow_cudnn_tf32", "float32_cudnn_precision")
@unittest.skipUnless(_HAS_CUDA, "CUDA required")
@_test_capability.library_required("cudnn", backend=jt)
class TestConv3dBackendPlan(unittest.TestCase):
    def tearDown(self):
        jt.sync_all()

    def test_conv3d_backend_plan_dtypes_groups_and_ndhwc(self):
        cudnn = jt.cudnn
        self.addCleanup(cudnn.cudnn_clear_plan_cache)
        cudnn.cudnn_clear_plan_cache()
        cases = (
            ("fp32_strict", (2, 8, 5, 6, 6), (8, 8, 3, 3, 3), 1, 1, 1, 1, "float32", False, False),
            ("fp32_tf32", (2, 16, 5, 6, 6), (16, 16, 3, 3, 3), 1, 1, 1, 1, "float32", True, False),
            ("bf16", (2, 16, 5, 6, 6), (16, 16, 3, 3, 3), 1, 1, 1, 1, "bfloat16", False, False),
            ("fp16", (2, 16, 5, 6, 6), (16, 16, 3, 3, 3), 1, 1, 1, 1, "float16", False, False),
            ("groups4_bf16", (2, 16, 5, 6, 6), (16, 4, 3, 3, 3), 1, 1, 1, 4, "bfloat16", False, False),
            ("stride_dil", (2, 6, 8, 8, 8), (8, 6, 3, 3, 3), 2, 2, 2, 1, "float32", False, False),
            ("ndhwc_bf16", (2, 16, 5, 6, 6), (16, 16, 3, 3, 3), 1, 1, 1, 1, "bfloat16", False, True),
        )
        for name, xsh, wsh, stride, pad, dil, groups, dt, tf32, ndhwc in cases:
            with self.subTest(name=name):
                rng = np.random.RandomState(41)
                x_np = rng.randn(*xsh).astype("float32")
                w_np = rng.randn(*wsh).astype("float32")
                with jt.flag_scope(use_cuda=0):
                    xc, wc = jt.array(x_np), jt.array(w_np)
                    yc = nn.conv3d(xc, wc, None, stride, pad, dil, groups)
                    cot_np = rng.randn(*yc.shape).astype("float32")
                    gxc, gwc = jt.grad((yc * jt.array(cot_np)).sum(), [xc, wc])
                    ref = (yc.numpy(), gxc.numpy(), gwc.numpy())
                with jt.flag_scope(
                    use_cuda=1,
                    cuda_allow_cudnn_tf32=int(tf32),
                    float32_cudnn_precision="high" if tf32 else "highest",
                ):
                    before = cudnn.cudnn_plan_cache_size()
                    xg, wg = jt.array(x_np).cast(dt), jt.array(w_np).cast(dt)
                    if ndhwc:
                        yg = jt.cudnn.ops.cudnn_conv3d(
                            xg.transpose(0, 2, 3, 4, 1), wg,
                            stride, stride, stride, pad, pad, pad, dil, dil, dil, groups, "ndhwc"
                        ).transpose(0, 4, 1, 2, 3)
                    else:
                        yg = nn.conv3d(xg, wg, None, stride, pad, dil, groups)
                    gxg, gwg = jt.grad((yg.float32() * jt.array(cot_np)).sum(), [xg, wg])
                    got = tuple(t.float32().numpy() for t in (yg, gxg, gwg))
                    after = cudnn.cudnn_plan_cache_size()
                self.assertGreaterEqual(after, before + 3, f"{name} did not populate 3D backend plans")
                tol = 3e-2 if (tf32 or dt != "float32") else 2e-3
                for lbl, g, r in zip(("y", "dx", "dw"), got, ref):
                    self.assertLess(_rel_err(g, r), tol, f"{name} {lbl}")

    def test_conv3d_plan_cache_reuse_and_workspace_ratio_key(self):
        cudnn = jt.cudnn
        self.addCleanup(cudnn.cudnn_clear_plan_cache)
        self.addCleanup(cudnn.set_max_workspace_ratio, 0.25)
        cudnn.cudnn_clear_plan_cache()
        with jt.flag_scope(use_cuda=1):
            x = jt.randn((1, 8, 5, 6, 6)).bfloat16()
            w = jt.randn((8, 8, 3, 3, 3)).bfloat16()
            cudnn.set_max_workspace_ratio(0.25)
            nn.conv3d(x, w, padding=1).sync()
            n1 = cudnn.cudnn_plan_cache_size()
            self.assertEqual(n1, 1)
            nn.conv3d(x, w, padding=1).sync()
            self.assertEqual(cudnn.cudnn_plan_cache_size(), 1)
            cudnn.set_max_workspace_ratio(0.1)
            nn.conv3d(x, w, padding=1).sync()
            self.assertEqual(cudnn.cudnn_plan_cache_size(), 2)


    def test_conv3d_fp64_ndhwc_fwd_and_backward(self):
        rng = np.random.RandomState(47)
        x_np = rng.randn(2, 4, 5, 6, 7).astype("float64")
        w_np = rng.randn(6, 2, 3, 2, 3).astype("float64")
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            x_nc = jt.array(x_np, dtype="float64").start_grad()
            w_nc = jt.array(w_np, dtype="float64").start_grad()
            y_nc = jt.cudnn.ops.cudnn_conv3d(x_nc, w_nc, 1, 2, 1, 1, 0, 2, 2, 1, 2, 2, "ncdhw")
            c_np = rng.randn(*y_nc.shape).astype("float64")
            gx_nc, gw_nc = jt.grad((y_nc * jt.array(c_np, dtype="float64")).sum(), [x_nc, w_nc])

            x_nd = jt.array(x_np.transpose(0, 2, 3, 4, 1).copy(), dtype="float64").start_grad()
            w_nd = jt.array(w_np, dtype="float64").start_grad()
            y_nd = jt.cudnn.ops.cudnn_conv3d(x_nd, w_nd, 1, 2, 1, 1, 0, 2, 2, 1, 2, 2, "ndhwc")
            c_nd = jt.array(c_np.transpose(0, 2, 3, 4, 1).copy(), dtype="float64")
            gx_nd, gw_nd = jt.grad((y_nd * c_nd).sum(), [x_nd, w_nd])

            self.assertEqual(str(y_nd.dtype), "float64")
            self.assertEqual(str(gx_nd.dtype), "float64")
            self.assertEqual(str(gw_nd.dtype), "float64")
            np.testing.assert_allclose(y_nd.numpy().transpose(0, 4, 1, 2, 3), y_nc.numpy(), atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(gx_nd.numpy().transpose(0, 4, 1, 2, 3), gx_nc.numpy(), atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(gw_nd.numpy(), gw_nc.numpy(), atol=1e-11, rtol=1e-11)


@unittest.skipUnless(_HAS_CUDA, "CUDA required")
class TestIstftCudaOverlapAdd(unittest.TestCase):
    def tearDown(self):
        jt.sync_all()
        jt.fft._dft_mat_cache.clear()
        jt.fft._interleaved_dft_cache.clear()
        jt.fft._interleaved_dft_cache_bytes = 0
        jt.gc()

    def test_istft_real_and_complex_fwd_bwd(self):
        cases = (
            ("real_center_v4", 2, 256, 64, 256, 16, True, True, None, False, True),
            ("real_nocenter_v4", 2, 256, 64, 256, 16, False, True, None, False, True),
            ("real_len_short", 1, 256, 64, 256, 16, True, True, 700, False, True),
            ("real_len_long", 1, 256, 64, 256, 16, True, True, 1400, False, True),
            ("real_unaligned_scalar", 2, 130, 33, 130, 14, True, True, None, False, True),
            ("real_win_stop_grad", 2, 256, 64, 256, 16, True, True, None, False, False),
            ("real_win_short", 2, 256, 64, 192, 14, True, True, None, False, True),
            ("complex_center", 2, 128, 32, 128, 12, True, False, None, True, True),
            ("complex_stop_grad_win", 1, 128, 32, 128, 12, False, False, 350, True, False),
        )
        for name, B, n_fft, hop, win_len, n_frames, center, onesided, length, ret_c, win_grad in cases:
            with self.subTest(name=name):
                rng = np.random.RandomState(53)
                n_freq = n_fft // 2 + 1 if onesided else n_fft
                spec_np = rng.randn(B, n_freq, n_frames, 2).astype("float32")
                win_np = np.hanning(win_len + 1)[:-1].astype("float32") + 0.1

                def run(use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda):
                        s = jt.array(spec_np)
                        w = jt.array(win_np)
                        if not win_grad:
                            w = w.stop_grad()
                        y = jt.fft.istft(
                            s, n_fft=n_fft, hop_length=hop, win_length=win_len,
                            window=w, center=center, onesided=onesided,
                            length=length, return_complex=ret_c,
                        )
                        y_real = jt.nn.view_as_real(y) if ret_c else y
                        cot = jt.array(np.random.RandomState(59).randn(*y_real.shape).astype("float32"))
                        targets = [s, w] if win_grad else [s]
                        grads = jt.grad((y_real * cot).sum(), targets)
                        return [y_real.numpy()] + [g.numpy() for g in grads]

                ref = run(0)
                got = run(1)
                for idx, (g, r) in enumerate(zip(got, ref)):
                    self.assertLess(_rel_err(g, r), 2e-4, f"{name} out#{idx}")

    def test_istft_cuda_peak_vram_not_worse_than_reference(self):
        B, n_fft, hop, F = 2, 1024, 256, 500
        with jt.flag_scope(use_cuda=1):
            spec = jt.randn((B, n_fft // 2 + 1, F, 2)).float32()
            win = jt.array(np.hanning(n_fft + 1)[:-1].astype("float32"))
            y0 = jt.fft.istft(spec, n_fft=n_fft, hop_length=hop, window=win, center=True)
            y0.sync(True)
            dy = jt.randn(y0.shape).float32()
            del y0
            jt.sync([spec, win, dy], True)

            def peak(use_fast):
                jt.sync_all(True)
                jt.gc()
                jt.core.reset_device_memory_peak(0)
                ctx = override_kernel("fft.istft_overlap_add", "cuda", None) if not use_fast else None
                if ctx is not None:
                    ctx.__enter__()
                try:
                    si = spec.detach().start_grad()
                    wi = win.detach().start_grad()
                    y = jt.fft.istft(si, n_fft=n_fft, hop_length=hop, window=wi, center=True)
                    gs, gw = jt.grad((y * dy).sum(), [si, wi])
                    jt.sync([gs, gw], True)
                finally:
                    if ctx is not None:
                        ctx.__exit__(None, None, None)
                return int(jt.core.device_memory_peak(0))

            peak(False)
            peak(True)
            self.assertLessEqual(peak(True), peak(False))


    def test_istft_second_derivatives_frames_and_window(self):
        rng = np.random.RandomState(83)
        for is_complex in (False, True):
            with self.subTest(is_complex=is_complex):
                n_fft, hop, n_frames = 32, 8, 10
                n_freq = n_fft if is_complex else (n_fft // 2 + 1)
                sp_np = rng.randn(1, n_freq, n_frames, 2).astype("float32")
                w_np = np.hanning(n_fft + 1)[:-1].astype("float32")
                vs_np = rng.randn(*sp_np.shape).astype("float32")
                vw_np = rng.randn(n_fft).astype("float32")

                def run_hvp(use_cuda, win_first_order):
                    with jt.flag_scope(use_cuda=use_cuda):
                        sp = jt.array(sp_np).start_grad()
                        w = jt.array(w_np).start_grad()
                        y = jt.fft.istft(
                            sp, n_fft=n_fft, hop_length=hop, window=w, center=True,
                            onesided=not is_complex, return_complex=is_complex,
                        )
                        y_real = jt.nn.view_as_real(y) if is_complex else y
                        c_np = np.random.RandomState(99).randn(*y_real.shape).astype("float32")
                        if win_first_order:
                            gs, gw = jt.grad((y_real * jt.array(c_np)).sum(), [sp, w])
                            h_loss = (gs * jt.array(vs_np)).sum() + (gw * jt.array(vw_np)).sum()
                            hs, hw = jt.grad(h_loss, [sp, w])
                            return hs.numpy(), hw.numpy()
                        (gs,) = jt.grad((y_real * jt.array(c_np)).sum(), [sp])
                        (hw,) = jt.grad((gs * jt.array(vs_np)).sum(), [w])
                        return (hw.numpy(),)

                for win_first_order in (True, False):
                    cpu_h = run_hvp(0, win_first_order)
                    gpu_h = run_hvp(1, win_first_order)
                    self.assertGreater(float(np.max(np.abs(cpu_h[-1]))), 1e-2)
                    for got, ref in zip(gpu_h, cpu_h):
                        self.assertLessEqual(_rel_err(got, ref), 1e-4, (is_complex, win_first_order))


    def test_istft_second_derivatives_small_positive_window(self):
        rng = np.random.RandomState(137)
        for is_complex in (False, True):
            with self.subTest(is_complex=is_complex):
                n_fft, hop, n_frames = 8, 4, 3
                n_freq = n_fft if is_complex else (n_fft // 2 + 1)
                sp_np = rng.randn(1, n_freq, n_frames, 2).astype("float32")
                w_np = np.full((n_fft,), 1e-6, dtype="float32")
                vs_np = rng.randn(*sp_np.shape).astype("float32")
                vw_np = rng.randn(n_fft).astype("float32")

                def run_hvp(use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda):
                        sp = jt.array(sp_np).start_grad()
                        w = jt.array(w_np).start_grad()
                        y = jt.fft.istft(
                            sp, n_fft=n_fft, hop_length=hop, window=w, center=True,
                            onesided=not is_complex, return_complex=is_complex,
                        )
                        y_real = jt.nn.view_as_real(y) if is_complex else y
                        c_np = np.random.RandomState(141).randn(*y_real.shape).astype("float32")
                        gs, gw = jt.grad((y_real * jt.array(c_np)).sum(), [sp, w])
                        h_loss = (gs * jt.array(vs_np)).sum() + (gw * jt.array(vw_np)).sum()
                        hs, hw = jt.grad(h_loss, [sp, w])
                        return hs.numpy(), hw.numpy()

                cpu_hs, cpu_hw = run_hvp(0)
                gpu_hs, gpu_hw = run_hvp(1)
                self.assertGreater(float(np.max(np.abs(cpu_hs))), 1e2)
                self.assertGreater(float(np.max(np.abs(cpu_hw))), 1e2)
                self.assertLessEqual(_rel_err(gpu_hs, cpu_hs), 1e-4, f"small_win hs complex={is_complex}")
                self.assertLessEqual(_rel_err(gpu_hw, cpu_hw), 1e-4, f"small_win hw complex={is_complex}")

    def test_istft_second_derivatives_fixed_window(self):
        from jittor.backends.cuda.kernels.misc.istft_cuda import _IstftOverlapAddCudaBwdFramesOnly
        rng = np.random.RandomState(149)
        for is_complex in (False, True):
            with self.subTest(is_complex=is_complex):
                n_fft, hop, n_frames = 32, 8, 10
                n_freq = n_fft if is_complex else (n_fft // 2 + 1)
                sp_np = rng.randn(1, n_freq, n_frames, 2).astype("float32")
                w_np = np.hanning(n_fft + 1)[:-1].astype("float32")
                vs_np = rng.randn(*sp_np.shape).astype("float32")
                c_len = n_fft + hop * (n_frames - 1) - n_fft
                c_shape = (1, c_len, 2) if is_complex else (1, c_len)
                c_np = rng.randn(*c_shape).astype("float32")

                def run_fixed_win_hvp(use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda):
                        sp = jt.array(sp_np).start_grad()
                        w = jt.array(w_np).stop_grad()
                        c = jt.array(c_np).start_grad()
                        y = jt.fft.istft(
                            sp, n_fft=n_fft, hop_length=hop, window=w, center=True,
                            onesided=not is_complex, return_complex=is_complex,
                        )
                        y_real = jt.nn.view_as_real(y) if is_complex else y
                        (gs,) = jt.grad((y_real * c).sum(), [sp])
                        (hc,) = jt.grad((gs * jt.array(vs_np)).sum(), [c])
                        return hc.numpy()

                cpu_hc = run_fixed_win_hvp(0)
                calls = [0]
                orig_grad = _IstftOverlapAddCudaBwdFramesOnly.grad

                def traced_grad(fn_self, gg_frames):
                    calls[0] += 1
                    return orig_grad(fn_self, gg_frames)

                _IstftOverlapAddCudaBwdFramesOnly.grad = traced_grad
                try:
                    gpu_hc = run_fixed_win_hvp(1)
                finally:
                    _IstftOverlapAddCudaBwdFramesOnly.grad = orig_grad
                self.assertEqual(calls[0], 1, f"expected _IstftOverlapAddCudaBwdFramesOnly.grad to run (complex={is_complex})")
                self.assertGreater(float(np.max(np.abs(cpu_hc))), 1e-2)
                self.assertLessEqual(_rel_err(gpu_hc, cpu_hc), 1e-4, f"fixed_win hc complex={is_complex}")


@unittest.skipUnless(_HAS_CUDA, "CUDA required")
class TestPadNDCuda(unittest.TestCase):
    def tearDown(self):
        jt.sync_all()

    def test_pad_3d_all_modes_dtypes_and_double_grad(self):
        cases = (
            ((2, 4, 32), (8, 8), "constant", 1.5, "float32"),
            ((2, 4, 32), (8, 8), "constant", -0.5, "bfloat16"),
            ((2, 4, 32), (8, 8), "constant", 0.25, "float16"),
            ((2, 4, 15), (3, 5), "constant", 2.0, "float64"),
            ((2, 4, 32), (8, 8), "replicate", 0.0, "float32"),
            ((2, 4, 32), (8, 8), "replicate", 0.0, "bfloat16"),
            ((2, 4, 1), (3, 4), "replicate", 0.0, "float32"),
            ((2, 4, 32), (8, 8), "reflect", 0.0, "float32"),
            ((2, 4, 32), (8, 8), "reflect", 0.0, "bfloat16"),
            ((2, 4, 15), (5, 7), "reflect", 0.0, "float32"),
            ((2, 4, 32), (8, 8), "circular", 0.0, "float32"),
            ((2, 4, 16), (16, 16), "circular", 0.0, "bfloat16"),
        )
        for shape, pad, mode, val, dt in cases:
            with self.subTest(shape=shape, pad=pad, mode=mode, dtype=dt):
                rng = np.random.RandomState(61)
                np_dt = "float64" if dt == "float64" else "float32"
                x_np = rng.randn(*shape).astype(np_dt)
                out_shape = (shape[0], shape[1], shape[2] + pad[0] + pad[1])
                dy_np = rng.randn(*out_shape).astype(np_dt)
                ddx_np = rng.randn(*shape).astype(np_dt)

                def run(use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda):
                        x = jt.array(x_np).cast(dt)
                        if use_cuda:
                            self.assertIsNotNone(_pad_nd_cuda(x, pad, mode, val))
                        y = nn.pad(x, pad, mode=mode, value=val)
                        dy = jt.array(dy_np).cast(dt)
                        loss = (y.float64() * dy.float64()).sum() if dt == "float64" else (y.float32() * dy.float32()).sum()
                        (gx,) = jt.grad(loss, [x])
                        ddx = jt.array(ddx_np).cast(dt)
                        loss2 = (gx.float64() * ddx.float64()).sum() if dt == "float64" else (gx.float32() * ddx.float32()).sum()
                        (gdy,) = jt.grad(loss2, [dy])
                        return y.float64().numpy(), gx.float64().numpy(), gdy.float64().numpy()

                ref = run(0)
                got = run(1)
                tol = 1e-12 if dt == "float64" else (1e-5 if dt == "float32" else 3e-2)
                for lbl, g, r in zip(("y", "gx", "gdy"), got, ref):
                    self.assertLessEqual(_rel_err(g, r), tol, f"3D {mode} {dt} {lbl}")

        with jt.flag_scope(auto_convert_64_to_32=0):
            for dt in ("int32", "int64"):
                base = (1 << 45) if dt == "int64" else 0
                x_np = (np.arange(2 * 3 * 16, dtype=dt) + base).reshape(2, 3, 16)
                for mode in ("constant", "replicate", "reflect", "circular"):
                    with jt.flag_scope(use_cuda=0):
                        xc = jt.array(x_np, dtype=dt)
                        self.assertEqual(str(xc.dtype), dt)
                        ref = nn.pad(xc, (4, 4), mode=mode, value=9)
                        self.assertEqual(str(ref.dtype), dt)
                        ref_np = ref.numpy()
                    with jt.flag_scope(use_cuda=1):
                        xg = jt.array(x_np, dtype=dt)
                        self.assertEqual(str(xg.dtype), dt)
                        got = nn.pad(xg, (4, 4), mode=mode, value=9)
                        self.assertEqual(str(got.dtype), dt)
                        got_np = got.numpy()
                    np.testing.assert_array_equal(got_np, ref_np)

    def test_pad_5d_all_modes_dtypes_and_double_grad(self):
        cases = (
            ((2, 3, 5, 6, 7), (1, 2, 1, 1, 2, 0), "constant", -1.25, "float32", False),
            ((2, 3, 5, 6, 7), (1, 2, 1, 1, 2, 0), "constant", 0.5, "bfloat16", False),
            ((2, 3, 5, 6, 7), (1, 2, 1, 1, 2, 0), "constant", 0.25, "float16", False),
            ((2, 3, 5, 6, 7), (1, 2, 1, 1, 2, 0), "constant", 2.0, "float64", False),
            ((2, 3, 5, 6, 7), (2, 1, 1, 2, 2, 1), "replicate", 0.0, "float32", True),
            ((2, 3, 5, 6, 7), (2, 1, 1, 2, 2, 1), "replicate", 0.0, "bfloat16", False),
            ((2, 3, 5, 6, 7), (2, 3, 2, 1, 2, 1), "reflect", 0.0, "float32", False),
            ((2, 3, 5, 6, 7), (2, 3, 2, 1, 2, 1), "reflect", 0.0, "bfloat16", False),
            ((2, 3, 5, 6, 7), (3, 4, 2, 3, 2, 3), "circular", 0.0, "float32", False),
            ((2, 3, 5, 6, 7), (3, 4, 2, 3, 2, 3), "circular", 0.0, "bfloat16", False),
            # Partial pads & negative pad fallback
            ((2, 3, 5, 6, 7), (2, 3), "reflect", 0.0, "float32", False),
            ((2, 3, 5, 6, 7), (1, 2, 2, 1), "replicate", 0.0, "bfloat16", False),
            ((2, 3, 5, 6, 7), (-1, 2, 1, -1, 2, 0), "constant", 0.0, "float32", False),
        )
        for shape, pad, mode, val, dt, noncontig in cases:
            with self.subTest(shape=shape, pad=pad, mode=mode, dtype=dt, noncontig=noncontig):
                rng = np.random.RandomState(71)
                np_dt = "float64" if dt == "float64" else "float32"
                x_np = rng.randn(*shape).astype(np_dt)
                pl, pr = pad[0], pad[1]
                pt = pad[2] if len(pad) >= 4 else 0
                pb = pad[3] if len(pad) >= 4 else 0
                pd0 = pad[4] if len(pad) == 6 else 0
                pd1 = pad[5] if len(pad) == 6 else 0
                out_shape = (shape[0], shape[1], shape[2] + pd0 + pd1, shape[3] + pt + pb, shape[4] + pl + pr)
                dy_np = rng.randn(*out_shape).astype(np_dt)
                ddx_np = rng.randn(*shape).astype(np_dt)

                def run(use_cuda):
                    with jt.flag_scope(use_cuda=use_cuda):
                        x = jt.array(x_np).cast(dt)
                        if noncontig:
                            x = x.transpose(0, 2, 1, 3, 4).sync().transpose(0, 2, 1, 3, 4)
                        y = nn.pad(x, pad, mode=mode, value=val)
                        dy = jt.array(dy_np).cast(dt)
                        loss = (y.float64() * dy.float64()).sum() if dt == "float64" else (y.float32() * dy.float32()).sum()
                        (gx,) = jt.grad(loss, [x])
                        ddx = jt.array(ddx_np).cast(dt)
                        loss2 = (gx.float64() * ddx.float64()).sum() if dt == "float64" else (gx.float32() * ddx.float32()).sum()
                        (gdy,) = jt.grad(loss2, [dy])
                        return y.float64().numpy(), gx.float64().numpy(), gdy.float64().numpy()

                ref = run(0)
                got = run(1)
                tol = 1e-12 if dt == "float64" else (1e-5 if dt == "float32" else 3e-2)
                for lbl, g, r in zip(("y", "gx", "gdy"), got, ref):
                    self.assertLessEqual(_rel_err(g, r), tol, f"5D {mode} {dt} {lbl}")

        with jt.flag_scope(auto_convert_64_to_32=0):
            for dt in ("int32", "int64"):
                base = (1 << 45) if dt == "int64" else 0
                x_np = (np.arange(2 * 3 * 4 * 5 * 6, dtype=dt) + base).reshape(2, 3, 4, 5, 6)
                for mode in ("constant", "replicate", "reflect", "circular"):
                    with jt.flag_scope(use_cuda=0):
                        xc = jt.array(x_np, dtype=dt)
                        self.assertEqual(str(xc.dtype), dt)
                        ref = nn.pad(xc, (1, 2, 1, 1, 2, 0), mode=mode, value=7)
                        self.assertEqual(str(ref.dtype), dt)
                        ref_np = ref.numpy()
                    with jt.flag_scope(use_cuda=1):
                        xg = jt.array(x_np, dtype=dt)
                        self.assertEqual(str(xg.dtype), dt)
                        got = nn.pad(xg, (1, 2, 1, 1, 2, 0), mode=mode, value=7)
                        self.assertEqual(str(got.dtype), dt)
                        got_np = got.numpy()
                    np.testing.assert_array_equal(got_np, ref_np)


if __name__ == "__main__":
    unittest.main()
