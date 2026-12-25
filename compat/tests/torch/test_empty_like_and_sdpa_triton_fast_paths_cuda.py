"""Regression tests for Track C fast paths:
- CUDA `torch.empty_like` / `torch.zeros_like` with safe kwargs and fallbacks.
- SDPA forward/backward verified routes, BF16 wide training forward + stats,
  cuDNN `LAYOUT_DO_FLIP` mixed `grad_out` layouts, and dynamic guard checks.
- Triton `Autotuner`/`Heuristics` fused launchers (JSON-safe `Config.__dict__`,
  config mutation invalidation) and `torch.autograd.Function` / `autograd.grad`.
"""
import contextlib
import importlib.util
import json
import unittest

import numpy as np
import torch
import torch.nn.functional as F
import jittor as jt

from _helpers import capability
from _helpers.sdpa_reference import reference as sdpa_reference
from jittor._runtime.dispatch import override_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as cudnn_attn
from jittor.compat.diagnostics import sdpa_flash_stats, set_sdpa_flash_stats
from jittor.compat.torch.installers.nn import attention as sdpa_frontend


def _cuda_ready():
    return capability.check_accelerator("cuda", backend=jt).enabled


def _cudnn_ready():
    return _cuda_ready() and importlib.util.find_spec("cudnn") is not None


def _triton_ready():
    return _cuda_ready() and importlib.util.find_spec("triton") is not None


class _CustomTensorSubclass(torch.Tensor):
    @staticmethod
    def __new__(cls, data):
        return data.as_subclass(cls)


@unittest.skipUnless(_cuda_ready(), "needs a real CUDA runtime")
class TestEmptyLikeAndZerosLikeFastPathsCuda(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.addCleanup(self.scope.close)

    def test_empty_like_and_zeros_like_kwargs_materialize_on_cuda(self):
        base = torch.randn((4, 8, 16), device="cuda", dtype=torch.bfloat16)
        base.sync()

        for dt in (torch.float32, torch.float16, torch.bfloat16, torch.int64, None):
            expected_dt = base.dtype if dt is None else dt
            e = torch.empty_like(base, dtype=dt)
            z = torch.zeros_like(base, dtype=dt)
            for t in (e, z):
                self.assertEqual(tuple(t.shape), (4, 8, 16))
                self.assertEqual(t.dtype, expected_dt)
                self.assertEqual(t.device.type, "cuda")
                self.assertFalse(t.requires_grad)
                self.assertTrue(t.is_contiguous())
                # Fast CUDA path allocates directly rather than creating a lazy op.
                self.assertTrue(t.is_finished)
                self.assertEqual(t.location(), "device")
            self.assertEqual(float(z.float().abs().max().item()), 0.0)

        # Pending/unfinished CUDA tensor inside a graph also hits the fast path.
        pending = base + 1.0
        e_pend = torch.empty_like(pending, dtype=torch.float32)
        self.assertTrue(e_pend.is_finished)
        self.assertEqual(e_pend.dtype, torch.float32)
        self.assertEqual(e_pend.location(), "device")

    def test_empty_like_device_memory_format_requires_grad_and_edge_cases(self):
        x = torch.randn((2, 3, 4), device="cuda", dtype=torch.float16)
        x.sync()

        # Same-device string and torch.device spellings.
        for dev in (None, "cuda", "cuda:0", torch.device("cuda"), torch.device("cuda", 0)):
            e = torch.empty_like(x, dtype=torch.float32, device=dev,
                                 requires_grad=False, pin_memory=False,
                                 memory_format=torch.preserve_format)
            self.assertTrue(e.is_finished)
            self.assertEqual(e.device.type, "cuda")
            self.assertEqual(e.dtype, torch.float32)
            self.assertEqual(tuple(e.shape), (2, 3, 4))

        # Cross-device fallbacks: CUDA -> CPU and CPU -> CUDA.
        e_cpu = torch.empty_like(x, device="cpu", dtype=torch.float32)
        self.assertEqual(e_cpu.device.type, "cpu")
        self.assertEqual(e_cpu.dtype, torch.float32)

        x_cpu = torch.randn((3, 5), device="cpu", dtype=torch.float32)
        e_gpu = torch.empty_like(x_cpu, device="cuda", dtype=torch.bfloat16)
        self.assertEqual(e_gpu.device.type, "cuda")
        self.assertEqual(e_gpu.dtype, torch.bfloat16)

        # requires_grad=True must fall back and preserve autograd.
        e_rg = torch.empty_like(x, dtype=torch.float32, requires_grad=True)
        self.assertTrue(e_rg.requires_grad)
        z_rg = torch.zeros_like(x, dtype=torch.float32, requires_grad=True)
        self.assertTrue(z_rg.requires_grad)
        (g,) = torch.autograd.grad((z_rg * 2.0).sum(), (z_rg,))
        np.testing.assert_allclose(g.cpu().numpy(), np.full((2, 3, 4), 2.0, dtype=np.float32))

        # Strided input with preserve_format vs contiguous_format.
        strided = x.transpose(1, 2)
        self.assertFalse(strided.is_contiguous())
        e_contig = torch.empty_like(strided, dtype=torch.float32,
                                    memory_format=torch.contiguous_format)
        self.assertTrue(e_contig.is_contiguous())
        self.assertEqual(tuple(e_contig.shape), (2, 4, 3))
        e_pres = torch.empty_like(strided, memory_format=torch.preserve_format)
        self.assertEqual(tuple(e_pres.shape), (2, 4, 3))

        # 0-d scalar and 0-element tensors.
        scalar = torch.tensor(3.5, device="cuda", dtype=torch.float32)
        z_scalar = torch.zeros_like(scalar, dtype=torch.bfloat16)
        self.assertEqual(tuple(z_scalar.shape), ())
        self.assertEqual(z_scalar.dtype, torch.bfloat16)
        self.assertEqual(float(z_scalar.item()), 0.0)

        empty_t = torch.empty((2, 0, 4), device="cuda", dtype=torch.float32)
        z_empty = torch.zeros_like(empty_t, dtype=torch.float16)
        self.assertEqual(tuple(z_empty.shape), (2, 0, 4))
        self.assertEqual(z_empty.dtype, torch.float16)

        # Meta tensor fallback.
        meta_x = torch.empty((2, 3), device="meta", dtype=torch.float32)
        meta_y = torch.empty_like(meta_x, dtype=torch.bfloat16)
        self.assertEqual(meta_y.device.type, "meta")
        self.assertEqual(meta_y.dtype, torch.bfloat16)
        self.assertEqual(tuple(meta_y.shape), (2, 3))

    def test_empty_like_respects_step_capture(self):
        from jittor._runtime import step_capture
        x = torch.randn((4, 4), device="cuda", dtype=torch.float32)
        x.sync()
        with step_capture.trace_context() if hasattr(step_capture, "trace_context") else contextlib.nullcontext():
            y = torch.zeros_like(x, dtype=torch.float16)
            self.assertEqual(tuple(y.shape), (4, 4))
            self.assertEqual(y.dtype, torch.float16)
            self.assertEqual(float(y.float().abs().max().item()), 0.0)


@unittest.skipUnless(_cudnn_ready(), "needs CUDA and nvidia-cudnn-frontend headers")
class TestSdpaFastPathsAndLayoutDoFlipCuda(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.scope.enter_context(forbid_backend_fallbacks())
        self.addCleanup(self.scope.close)
        self.addCleanup(sdpa_frontend._ROUTES.clear)
        self.addCleanup(cudnn_attn._MASK_TERMS.clear)
        self.addCleanup(torch.backends.cuda.enable_flash_sdp, True)
        self.addCleanup(torch.backends.cuda.enable_mem_efficient_sdp, True)
        self.addCleanup(torch.backends.cuda.enable_math_sdp, True)
        self.addCleanup(torch.backends.cuda.enable_cudnn_sdp, True)

    def _check_parity(self, actual, expected, rel_budget, abs_floor=2e-2):
        obs = actual.detach().float().cpu().numpy()
        self.assertTrue(np.isfinite(obs).all())
        err = float(np.max(np.abs(obs - expected)))
        scale = max(1e-6, float(np.max(np.abs(expected))))
        self.assertLessEqual(err, max(abs_floor, rel_budget * scale))

    def test_sdpa_fwd_bwd_mixed_grad_out_layouts_gqa_mha_causal(self):
        rng = np.random.RandomState(2026)
        configs = [
            # Exercises BF16 wide D=128 FA2 training forward + cuDNN LAYOUT_DO_FLIP (BSHD Q + BHSD dO)
            ("bshd_q_bhsd_do_gqa_causal_d128", 1, 16, 8, 256, 128, True, True, False),
            # Exercises MHA non-causal D=128 (BSHD Q + BHSD dO)
            ("bshd_q_bhsd_do_mha_noncausal_d128", 1, 8, 8, 256, 128, False, True, False),
            # Exercises reverse LAYOUT_DO_FLIP (BHSD Q + BSHD dO)
            ("bhsd_q_bshd_do_gqa_causal_d128", 1, 16, 8, 256, 128, True, False, True),
            # Exercises matching BHSD Q + BHSD dO
            ("bhsd_q_bhsd_do_mha_causal_d128", 1, 8, 8, 128, 128, True, False, False),
            # Exercises D=64 GQA causal (hits SM80 FA2 unpacked backward + FA2 forward)
            ("bshd_q_bhsd_do_gqa_causal_d64", 1, 8, 4, 128, 64, True, True, False),
        ]
        for label, b, h, hkv, seq, d, is_causal, q_bshd, do_bshd in configs:
            with self.subTest(label=label):
                q_np = (rng.randn(b, h, seq, d) * 0.5).astype(np.float32)
                k_np = (rng.randn(b, hkv, seq, d) * 0.5).astype(np.float32)
                v_np = (rng.randn(b, hkv, seq, d) * 0.5).astype(np.float32)
                do_np = (rng.randn(b, h, seq, d) * 0.5).astype(np.float32)

                def _make(arr, bshd, grad):
                    if bshd:
                        base = torch.tensor(
                            arr.transpose(0, 2, 1, 3).copy(),
                            device="cuda", dtype=torch.bfloat16, requires_grad=grad,
                        )
                        return base.transpose(1, 2)
                    return torch.tensor(arr, device="cuda", dtype=torch.bfloat16, requires_grad=grad)

                q = _make(q_np, q_bshd, True)
                k = _make(k_np, q_bshd, True)
                v = _make(v_np, q_bshd, True)
                do = _make(do_np, do_bshd, False)

                # Reference in FP64 on rounded BF16 inputs.
                q_r = q.detach().float().cpu().numpy()
                k_r = k.detach().float().cpu().numpy()
                v_r = v.detach().float().cpu().numpy()
                do_r = do.detach().float().cpu().numpy()
                if h != hkv:
                    rep = h // hkv
                    k_ref_in = np.repeat(k_r, rep, axis=1)
                    v_ref_in = np.repeat(v_r, rep, axis=1)
                else:
                    k_ref_in, v_ref_in = k_r, v_r
                ref_out, ref_dq, ref_dk_full, ref_dv_full = sdpa_reference(
                    q_r, k_ref_in, v_ref_in, None, is_causal, do_r)
                if h != hkv:
                    ref_dk = ref_dk_full.reshape(b, hkv, h // hkv, seq, d).sum(axis=2)
                    ref_dv = ref_dv_full.reshape(b, hkv, h // hkv, seq, d).sum(axis=2)
                else:
                    ref_dk, ref_dv = ref_dk_full, ref_dv_full

                # Run twice to exercise both cold route selection and warm _ROUTES fast hit.
                for step in range(2):
                    with torch.no_grad():
                        out_inf = F.scaled_dot_product_attention(
                            q, k, v, is_causal=is_causal, enable_gqa=(h != hkv))
                        self.assertEqual(out_inf.device.type, "cuda")
                        self.assertFalse(out_inf.requires_grad)
                        self._check_parity(out_inf, ref_out, rel_budget=0.02)

                    out = F.scaled_dot_product_attention(
                        q, k, v, is_causal=is_causal, enable_gqa=(h != hkv))
                    dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
                    for t in (out, dq, dk, dv):
                        t.sync()
                        self.assertEqual(t.location(), "device")
                        self.assertEqual(t.dtype, torch.bfloat16)
                    self._check_parity(out, ref_out, rel_budget=0.02)
                    self._check_parity(dq, ref_dq, rel_budget=0.05)
                    self._check_parity(dk, ref_dk, rel_budget=0.05)
                    self._check_parity(dv, ref_dv, rel_budget=0.05)

    def test_sdpa_fast_route_guards_sdp_toggles_autocast_override_and_masks(self):
        torch.manual_seed(7)
        q = torch.randn((1, 128, 16, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        k = torch.randn((1, 128, 8, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        v = torch.randn((1, 128, 8, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)

        # Warm up _ROUTES.
        sdpa_frontend._ROUTES.clear()
        with torch.no_grad():
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            ref.sync()
            self.assertGreater(len(sdpa_frontend._ROUTES), 0)

            # Verify sdpa_flash_stats tracks misses on cached hits and honors set_sdpa_flash_stats.
            orig_stats = sdpa_flash_stats(jt)
            custom_stats = {"hits": 0, "misses": {}, "casts": {}, "backend": None}
            set_sdpa_flash_stats(custom_stats, jt)
            try:
                out2 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                out2.sync()
                self.assertGreater(sum(custom_stats["misses"].values()), 0)
            finally:
                set_sdpa_flash_stats(orig_stats, jt)

            # Guard 1: disabling flash + cudnn + mem_efficient must NOT reuse cached fast route.
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_cudnn_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            out_math = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            out_math.sync()
            np.testing.assert_allclose(
                out_math.float().cpu().numpy(), ref.float().cpu().numpy(), atol=3e-2, rtol=2e-2)

            # All disabled must raise RuntimeError even with warm _ROUTES.
            torch.backends.cuda.enable_math_sdp(False)
            with self.assertRaises(RuntimeError):
                F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_cudnn_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)

            # Guard 2: autocast on FP32 inputs must cast to BF16 instead of reusing FP32 route.
            qf = q.float()
            kf = k.float()
            vf = v.float()
            out_fp32 = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True, enable_gqa=True)
            self.assertEqual(out_fp32.dtype, torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_ac = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True, enable_gqa=True)
                self.assertEqual(out_ac.dtype, torch.bfloat16)

            # Guard 3: override_kernel must invalidate cached route via dispatch.generation.
            called = []
            def _custom_gqa(qq, kk, vv, **kwargs):
                called.append(True)
                return torch.zeros_like(qq)

            with override_kernel("nn.fused_attention_gqa", "cuda", _custom_gqa):
                out_ov = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                self.assertTrue(called)
                self.assertEqual(float(out_ov.float().abs().max().item()), 0.0)

        # Guard 4: explicit bool mask with fully-masked row gives exact zero output & grad.
        qm = torch.randn((1, 4, 8, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        km = torch.randn((1, 4, 8, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        vm = torch.randn((1, 4, 8, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        mask = torch.ones((8, 8), device="cuda", dtype=torch.bool)
        mask[3, :] = False
        om = F.scaled_dot_product_attention(qm, km, vm, attn_mask=mask)
        dqm, dkm, dvm = torch.autograd.grad(om, (qm, km, vm), torch.ones_like(om))
        self.assertEqual(float(om[:, :, 3, :].float().abs().max().item()), 0.0)
        self.assertEqual(float(dqm[:, :, 3, :].float().abs().max().item()), 0.0)


@unittest.skipUnless(_triton_ready(), "needs CUDA and Triton")
class TestTritonFusedLaunchersAndAutogradFastPathsCuda(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.addCleanup(self.scope.close)

    def test_triton_autotuner_fused_config_json_safe_and_mutation_invalidation(self):
        import triton
        import triton.language as tl

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK": 64, "SCALE": 1.0}, num_warps=2),
                triton.Config({"BLOCK": 128, "SCALE": 1.0}, num_warps=4),
            ],
            key=["n"],
        )
        @triton.jit
        def _scale_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr, SCALE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            x = tl.load(x_ptr + offs, mask=m, other=0.0)
            tl.store(y_ptr + offs, x * SCALE, mask=m)

        x = torch.arange(256, device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        grid = lambda meta: (triton.cdiv(256, meta["BLOCK"]),)

        # Warm up into fused autotuner plan.
        for _ in range(3):
            _scale_kernel[grid](x, y, 256)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(256, dtype=np.float32))
        self.assertTrue(getattr(_scale_kernel, "_jt_fused_plans", None))

        # Config.__dict__ must remain clean (no _jt_* attributes) and JSON-serializable.
        for cfg in _scale_kernel.configs:
            for k in cfg.__dict__:
                self.assertFalse(k.startswith("_jt_"), f"polluted Config.__dict__ with {k}")
            json.dumps(cfg.__dict__)

        # Mutating the winning config's kwargs must invalidate the inline guard and take effect.
        best_cfg = next(iter(_scale_kernel.cache.values()))
        best_cfg.kwargs["SCALE"] = 2.0
        _scale_kernel[grid](x, y, 256)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(256, dtype=np.float32) * 2.0)

        # Signed-zero & int/float type distinction in inline config guard.
        best_cfg.kwargs["SCALE"] = 0.0
        _scale_kernel[grid](x, y, 256)
        jt.sync_all(True)
        self.assertEqual(float(y.abs().max().item()), 0.0)

        best_cfg.kwargs["SCALE"] = -0.0
        _scale_kernel[grid](x, y, 256)
        jt.sync_all(True)
        self.assertEqual(float(y.abs().max().item()), 0.0)

    def test_triton_heuristics_fused_launcher_and_autograd_function_fast_paths(self):
        import triton
        import triton.language as tl

        @triton.heuristics({"IS_DOUBLE": lambda args: args["scale"] > 1.5})
        @triton.jit
        def _heur_add_kernel(x_ptr, y_ptr, n, scale, BLOCK: tl.constexpr, IS_DOUBLE: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            x = tl.load(x_ptr + offs, mask=m, other=0.0)
            out = x * 2.0 if IS_DOUBLE else x + 1.0
            tl.store(y_ptr + offs, out, mask=m)

        class _TritonLinearFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, scale):
                ctx.scale = scale
                ctx.save_for_backward(x)
                y = torch.empty_like(x)
                _heur_add_kernel[(4,)](x_ptr=x, y_ptr=y, n=x.numel(), scale=scale, BLOCK=64)
                return y

            @staticmethod
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                gx = grad_out * (2.0 if ctx.scale > 1.5 else 1.0)
                return gx, None

        x_ng = torch.arange(256, device="cuda", dtype=torch.float32)
        for _ in range(3):
            out1 = _TritonLinearFn.apply(x_ng, 1.0)
        jt.sync_all(True)
        self.assertFalse(out1.requires_grad)
        np.testing.assert_allclose(out1.cpu().numpy(), np.arange(256, dtype=np.float32) + 1.0)
        self.assertTrue(getattr(_heur_add_kernel, "_jt_heur_fused", None))

        # Changing heuristic outcome must invalidate and pick the IS_DOUBLE=True branch.
        out2 = _TritonLinearFn.apply(x_ng, 2.0)
        jt.sync_all(True)
        np.testing.assert_allclose(out2.cpu().numpy(), np.arange(256, dtype=np.float32) * 2.0)

        # Differentiable path: exercises _jt_uses_triton batch tape sync + _VJPSeedDirect.
        x_rg = torch.arange(256, device="cuda", dtype=torch.float32, requires_grad=True)
        y_rg = _TritonLinearFn.apply(x_rg, 2.0)
        self.assertTrue(y_rg.requires_grad)
        w = torch.full((256,), 3.0, device="cuda", dtype=torch.float32)
        (gx,) = torch.autograd.grad(y_rg, (x_rg,), w)
        self.assertFalse(gx.requires_grad)
        np.testing.assert_allclose(gx.cpu().numpy(), np.full(256, 6.0, dtype=np.float32))

    def test_autograd_grad_vjp_direct_create_graph_callbacks_and_unused(self):
        x = torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float32, requires_grad=True)
        u = torch.tensor([4.0, 5.0], device="cuda", dtype=torch.float32, requires_grad=True)
        y = x * x * x
        w = torch.tensor([1.0, 0.5, 2.0], device="cuda", dtype=torch.float32)

        # Normal VJP with retain_graph, allow_unused, materialize_grads, and queue_callback.
        cb_fired = []
        class _CbFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                return inp * 1.0
            @staticmethod
            def backward(ctx, go):
                torch.autograd.Variable._execution_engine.queue_callback(lambda: cb_fired.append(True))
                return go

        y_cb = _CbFn.apply(y)
        gx, gu = torch.autograd.grad(y_cb, (x, u), w, retain_graph=True,
                                     allow_unused=True, materialize_grads=True)
        self.assertEqual(cb_fired, [True])
        self.assertFalse(gx.requires_grad)
        self.assertFalse(gu.requires_grad)
        np.testing.assert_allclose(gx.cpu().numpy(), np.array([3.0, 6.0, 54.0], dtype=np.float32))
        np.testing.assert_allclose(gu.cpu().numpy(), np.zeros(2, dtype=np.float32))

        # Higher-order (create_graph=True) must NOT use _VJPSeedDirect and must preserve 2nd deriv.
        (g1,) = torch.autograd.grad(y, (x,), w, create_graph=True)
        self.assertTrue(g1.requires_grad)
        (g2,) = torch.autograd.grad(g1.sum(), (x,))
        np.testing.assert_allclose(g2.cpu().numpy(), np.array([6.0, 6.0, 36.0], dtype=np.float32))

        # Dtype-mismatched grad_outputs must still cast and produce exact input-dtype grad.
        x_bf = torch.tensor([2.0, 3.0], device="cuda", dtype=torch.bfloat16, requires_grad=True)
        (g_bf,) = torch.autograd.grad(x_bf * 4.0, (x_bf,), torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float32))
        self.assertEqual(g_bf.dtype, torch.bfloat16)
        np.testing.assert_allclose(g_bf.float().cpu().numpy(), np.array([4.0, 8.0], dtype=np.float32))


    def test_autograd_needs_input_grad_under_no_grad_and_vjp_device_check_and_preserve_strides(self):
        # P1-3: ctx.needs_input_grad reflects input requires_grad even inside torch.no_grad().
        seen = []

        class _NeedsGradProbe(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b):
                seen.append(ctx.needs_input_grad)
                return a + 3.0 if ctx.needs_input_grad[0] else a + 7.0

            @staticmethod
            def backward(ctx, g):
                return g, None

        xa = torch.tensor([2.0], device="cuda", requires_grad=True)
        xb = torch.tensor([1.0], device="cuda", requires_grad=False)
        with torch.no_grad():
            out_ng = _NeedsGradProbe.apply(xa, xb)
        self.assertEqual(seen, [(True, False)])
        self.assertFalse(out_ng.requires_grad)
        np.testing.assert_allclose(out_ng.cpu().numpy(), np.array([5.0], dtype=np.float32))

        # P1-4: _VJPSeedDirect must reject CPU grad_outputs for CUDA outputs (including identity & views).
        xc = torch.tensor([2.0, 3.0], device="cuda", requires_grad=True)
        cpu_seed = torch.ones(2, device="cpu")
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(xc, xc, grad_outputs=cpu_seed)
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(xc.reshape(2), xc, grad_outputs=cpu_seed)
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(xc * xc, xc, grad_outputs=cpu_seed)

        # P2-2: empty_like / zeros_like with preserve_format must keep non-canonical singleton-axis strides.
        xt = torch.ones((2, 1, 3), device="cuda").transpose(0, 1)
        self.assertEqual(tuple(xt.stride()), (3, 3, 1))
        ye = torch.empty_like(xt, dtype=torch.float16, memory_format=torch.preserve_format)
        yz = torch.zeros_like(xt, dtype=torch.float16, memory_format=torch.preserve_format)
        self.assertEqual(tuple(ye.stride()), (3, 3, 1))
        self.assertEqual(tuple(yz.stride()), (3, 3, 1))
        # Explicit contiguous_format still produces canonical strides (6, 3, 1).
        yc = torch.empty_like(xt, dtype=torch.float16, memory_format=torch.contiguous_format)
        self.assertEqual(tuple(yc.stride()), (6, 3, 1))

if __name__ == "__main__":
    unittest.main()
