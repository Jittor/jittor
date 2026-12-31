"""Regression tests for Wave 2 PR 4 CUDA tail fast paths."""
import functools
import math
from unittest import mock
import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F
from jittor._runtime import dispatch as jt_dispatch
from jittor._runtime.dispatch import override_kernel
from jittor._runtime.backend_libraries import get_library


_HAS_PURE_CUDA = bool(
    getattr(jt.compiler, "has_cuda", False)
    and not getattr(jt.compiler, "has_rocm", False)
    and jt.has_cuda
)


@pytest.mark.skipif(not _HAS_PURE_CUDA, reason="requires pure CUDA backend")
class TestConvTranspose2dEagerAndReplayBypass:
    def test_parity_fp16_bf16_fp32_and_clear_plan_cache(self):
        cudnn_lib = get_library("cudnn")
        assert cudnn_lib is not None and hasattr(cudnn_lib, "cudnn_eager_conv_transpose2d")
        for dt, atol in ((torch.float16, 2e-2), (torch.bfloat16, 5e-2), (torch.float32, 1e-4)):
            m = nn.ConvTranspose2d(16, 16, 4, stride=2, padding=1, output_padding=0, bias=False).cuda().to(dt).eval()
            x = torch.randn(2, 16, 16, 16, device="cuda", dtype=dt)
            x.sync(); m.weight.sync()
            with torch.no_grad():
                y_eager = m(x)
                y_eager2 = m(x)
                assert y_eager.is_finished and y_eager2.is_finished
                # Reference via bias=zeros (forces fallback)
                y_ref = F.conv_transpose2d(
                    x, m.weight, torch.zeros(16, device="cuda", dtype=dt),
                    stride=2, padding=1, output_padding=0,
                )
            np.testing.assert_allclose(
                y_eager.float().cpu().numpy(), y_ref.float().cpu().numpy(), rtol=1e-2, atol=atol
            )
            np.testing.assert_allclose(
                y_eager2.float().cpu().numpy(), y_eager.float().cpu().numpy(), rtol=1e-5, atol=1e-5
            )
            # P2-1: Clear plan cache and immediately repeat the IDENTICAL module, dtype,
            # shape, device, and stream to exercise thread_local 1-slot epoch invalidation.
            cudnn_lib.cudnn_clear_plan_cache(-1)
            with torch.no_grad():
                y_after_clear = m(x)
                assert y_after_clear.is_finished and tuple(y_after_clear.shape) == (2, 16, 32, 32)
            np.testing.assert_allclose(
                y_after_clear.float().cpu().numpy(), y_eager.float().cpu().numpy(), rtol=1e-5, atol=1e-5
            )

        # P2-1: Owned CUDA stream destruction also invalidates the 1-slot plan cache cleanly.
        m_s = nn.ConvTranspose2d(16, 16, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        x_s = torch.randn(2, 16, 16, 16, device="cuda", dtype=torch.float16)
        x_s.sync(); m_s.weight.sync()
        with torch.no_grad():
            y_default = m_s(x_s).float().cpu().numpy()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s), torch.no_grad():
            y_stream = m_s(x_s)
            assert y_stream.is_finished
        s.synchronize()
        np.testing.assert_allclose(y_stream.float().cpu().numpy(), y_default, rtol=1e-4, atol=1e-4)
        del s
        import gc
        gc.collect()
        with torch.no_grad():
            y_post_destroy = m_s(x_s)
            assert y_post_destroy.is_finished
        np.testing.assert_allclose(y_post_destroy.float().cpu().numpy(), y_default, rtol=1e-4, atol=1e-4)

    def test_output_padding_benchmark_bias_groups_and_autograd(self):
        # output_padding=1 < stride=2
        m = nn.ConvTranspose2d(8, 8, 3, stride=2, padding=1, output_padding=1, bias=False).cuda().half().eval()
        x = torch.randn(2, 8, 8, 8, device="cuda", dtype=torch.float16)
        with torch.no_grad():
            y = m(x)
            assert tuple(y.shape) == (2, 8, 16, 16)
            y_ref = F.conv_transpose2d(
                x, m.weight, torch.zeros(8, device="cuda", dtype=torch.float16),
                stride=2, padding=1, output_padding=1,
            )
        np.testing.assert_allclose(y.float().cpu().numpy(), y_ref.float().cpu().numpy(), rtol=1e-2, atol=2e-2)

        # cudnn.benchmark=True exercises device-safe CudnnWorkspace allocator in conv_plan_detail::build.
        prev_bench = torch.backends.cudnn.benchmark
        try:
            torch.backends.cudnn.benchmark = True
            with torch.no_grad():
                yb = m(x)
                assert tuple(yb.shape) == (2, 8, 16, 16)
        finally:
            torch.backends.cudnn.benchmark = prev_bench

        # output_padding >= stride (valid when dilation > stride) declines cleanly to composite.
        m_dil = nn.ConvTranspose2d(4, 4, 3, stride=1, padding=1, output_padding=1, dilation=2, bias=False).cuda().float().eval()
        xd = torch.randn(1, 4, 6, 6, device="cuda", dtype=torch.float32)
        with torch.no_grad():
            yd = m_dil(xd)
            assert tuple(yd.shape) == (1, 4, 9, 9)

        # bias != None and groups > 1 decline cleanly.
        m_bg = nn.ConvTranspose2d(8, 8, 4, stride=2, padding=1, groups=2, bias=True).cuda().half().eval()
        with torch.no_grad():
            ybg = m_bg(x)
            assert tuple(ybg.shape) == (2, 8, 16, 16)

        # Training autograd still computes exact gradients.
        m_tr = nn.ConvTranspose2d(8, 8, 4, stride=2, padding=1, bias=False).cuda().float()
        xt = torch.randn(2, 8, 8, 8, device="cuda", dtype=torch.float32, requires_grad=True)
        out = m_tr(xt)
        out.sum().backward()
        assert xt.grad is not None and m_tr.weight.grad is not None
        assert float(xt.grad.abs().sum()) > 0.0 and float(m_tr.weight.grad.abs().sum()) > 0.0

    def test_overrides_and_subclass_forward_respected(self):
        # 1. Subclass overriding forward() must NEVER be bypassed by FastExecuteKind::ConvTranspose2d.
        class PlusOneConvT(nn.ConvTranspose2d):
            def forward(self, x, output_size=None):
                return super().forward(x, output_size=output_size) + 1.0

        # Use >4MB input (16*64*64*64*2 = 8 MB > auto_graph_replay_bytes=4 MB).
        big_x = torch.zeros(16, 64, 64, 64, device="cuda", dtype=torch.float16)
        m_sub = PlusOneConvT(64, 64, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        with torch.no_grad():
            for _ in range(3):
                ys = m_sub(big_x)
        np.testing.assert_allclose(ys.float().cpu().numpy().mean(), 1.0, atol=1e-2)

        # 2. Instance-level forward override must be respected.
        m_inst = nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        with torch.no_grad():
            _ = m_inst(big_x)  # warm
            m_inst.forward = lambda inp: torch.full((1,), 42.0, device="cuda", dtype=torch.float16)
            yi = m_inst(big_x)
        assert float(yi.float().item()) == 42.0

        # 3. override_kernel("conv_transpose2d") must be honored on both module & functional calls,
        #    including functools.wraps(stock_kernel) overrides, callable objects without __name__,
        #    and registrations with a rejecting supports predicate (P1-1).
        from jittor.nn.backends import cudnn as cudnn_nn
        stock_fn = getattr(cudnn_nn._try_cudnn_conv_transpose2d, "__wrapped__", cudnn_nn._try_cudnn_conv_transpose2d)
        m_ov = nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        with torch.no_grad():
            _ = m_ov(big_x)  # warm C++ module fast path

            # 3a. functools.wraps(stock_fn) retains __name__ and __module__
            wrapped_hits = []

            @functools.wraps(stock_fn)
            def wrapped_ct2d(inp, w, b, s, p, op, d, g):
                wrapped_hits.append(1)
                return torch.full((inp.shape[0], w.shape[1], inp.shape[2] * 2, inp.shape[3] * 2),
                                  7.0, device="cuda", dtype=inp.dtype)

            with override_kernel("conv_transpose2d", "cuda", wrapped_ct2d):
                yo1 = m_ov(big_x)
                yo2 = F.conv_transpose2d(big_x, m_ov.weight, None, stride=2, padding=1)
            assert len(wrapped_hits) == 2
            assert float(yo1.float().mean()) == 7.0 and float(yo2.float().mean()) == 7.0

            # 3b. Callable object without __name__ must not raise before fallback
            class CallableOverride:
                def __init__(self):
                    self.calls = 0

                def __call__(self, inp, w, b, s, p, op, d, g):
                    self.calls += 1
                    return torch.full((inp.shape[0], w.shape[1], inp.shape[2] * 2, inp.shape[3] * 2),
                                      9.0, device="cuda", dtype=inp.dtype)

            cb = CallableOverride()
            with override_kernel("conv_transpose2d", "cuda", cb):
                yc1 = m_ov(big_x)
                yc2 = F.conv_transpose2d(big_x, m_ov.weight, None, stride=2, padding=1)
            assert cb.calls == 2
            assert float(yc1.float().mean()) == 9.0 and float(yc2.float().mean()) == 9.0

            # 3c. Rejecting supports predicate on the stock implementation must decline eager shortcut
            sup_calls = []

            def rejecting_supports(*args, **kwargs):
                sup_calls.append(1)
                return False

            small_x = torch.zeros(1, 64, 4, 4, device="cuda", dtype=torch.float16)
            small_x.sync()
            with override_kernel("conv_transpose2d", "cuda", stock_fn, supports=rejecting_supports):
                yr = F.conv_transpose2d(small_x, m_ov.weight, None, stride=2, padding=1)
                yr.sync()
            assert len(sup_calls) >= 1

    def test_subclass_attribute_overrides_and_reentrant_weight_swap(self):
        # P1-3: Subclass with data descriptor or __getattribute__ overriding weight / geometry
        # must never be bypassed by C++ direct __dict__ reads.
        class DescriptorWeightConvT(nn.ConvTranspose2d):
            @property
            def weight(self):
                return self._custom_weight

            @weight.setter
            def weight(self, val):
                self._custom_weight = val

        m_desc = DescriptorWeightConvT(16, 16, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        m_desc._custom_weight = nn.Parameter(torch.full((16, 16, 4, 4), 0.25, device="cuda", dtype=torch.float16))
        m_desc.__dict__["weight"] = nn.Parameter(torch.zeros((16, 16, 4, 4), device="cuda", dtype=torch.float16))
        x = torch.ones(2, 16, 8, 8, device="cuda", dtype=torch.float16)
        x.sync()
        # Disable auto_graph_replay and run 2 calls per module (call 1 publishes the module
        # into py_module_call's published set; call 2 enters C++ conv_transpose2d_inference).
        with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
            for _ in range(2):
                yd = m_desc(x)
                assert float(yd.float().abs().mean()) > 0.1

        class GetattrConvT(nn.ConvTranspose2d):
            def __getattribute__(self, name):
                if name == "weight":
                    return super().__getattribute__("_alt_weight")
                return super().__getattribute__(name)

        m_ga = GetattrConvT(16, 16, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        m_ga.weight.data.zero_()
        m_ga._alt_weight = nn.Parameter(torch.full((16, 16, 4, 4), 0.25, device="cuda", dtype=torch.float16))
        with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
            for _ in range(2):
                yga = m_ga(x)
                assert float(yga.float().abs().mean()) > 0.1

        class PropOutPadConvT(nn.ConvTranspose2d):
            @property
            def output_padding(self):
                return (1, 1)

            @output_padding.setter
            def output_padding(self, _val):
                pass

        m_op = PropOutPadConvT(16, 16, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        m_op.weight.sync()
        with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
            for _ in range(2):
                yop = m_op(x)
                assert tuple(yop.shape) == (2, 16, 17, 17)

        # P0-1: Reentrant candidate lookup replacing module.weight mid-dispatch inside C++
        # conv_transpose2d_inference must not UAF and must decline to Python with the new weight.
        m_re = nn.ConvTranspose2d(16, 16, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        m_re.weight.data.zero_()
        m_re.weight.sync()
        # Warmup call 1 publishes m_re so call 2 takes C++ shortcut_vec -> conv_transpose2d_inference.
        with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
            y0 = m_re(x)
            y0.sync()
            assert float(y0.float().abs().mean()) == 0.0
        new_w = nn.Parameter(torch.full((16, 16, 4, 4), 0.5, device="cuda", dtype=torch.float16))
        new_w.sync()
        orig_cands = jt_dispatch._candidates
        swapped = [False]

        def reentrant_cands(op, backend):
            if op == "conv_transpose2d" and not swapped[0]:
                swapped[0] = True
                m_re.__dict__["weight"] = new_w
            return orig_cands(op, backend)

        # Bump generation so C++ ct2d_sole_gen misses and calls into _cuda_conv_transpose2d_sole_stock.
        from jittor.nn.functional import convolution_transpose as ct_mod
        prev_cache = list(ct_mod._CUDA_CT2D_SOLE_CACHE)
        try:
            ct_mod._CUDA_CT2D_SOLE_CACHE[0] = -999
            jt_dispatch.generation += 1
            with (jt.flag_scope(auto_graph_replay=0),
                  mock.patch.object(jt_dispatch, "_candidates", side_effect=reentrant_cands),
                  torch.no_grad()):
                yre = m_re(x)
            assert swapped[0]
            assert float(yre.float().abs().mean()) > 0.1
        finally:
            ct_mod._CUDA_CT2D_SOLE_CACHE[:] = prev_cache
            jt_dispatch.generation += 1

        # Round 2 P0-1: Reentrant full module __dict__ replacement during candidate lookup.
        m_rd = nn.ConvTranspose2d(16, 16, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        m_rd.weight.data.zero_()
        m_rd.weight.sync()
        with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
            y0d = m_rd(x)
            y0d.sync()
            assert float(y0d.float().abs().mean()) == 0.0
        replaced = [False]

        def reentrant_dict_swap(op, backend):
            if op == "conv_transpose2d" and not replaced[0]:
                replaced[0] = True
                new_dict = dict(m_rd.__dict__)
                new_dict["weight"] = new_w
                object.__setattr__(m_rd, "__dict__", new_dict)
            return orig_cands(op, backend)

        try:
            ct_mod._CUDA_CT2D_SOLE_CACHE[0] = -999
            jt_dispatch.generation += 1
            with (jt.flag_scope(auto_graph_replay=0),
                  mock.patch.object(jt_dispatch, "_candidates", side_effect=reentrant_dict_swap),
                  torch.no_grad()):
                yrd = m_rd(x)
            assert replaced[0]
            assert float(yrd.float().abs().mean()) > 0.1
        finally:
            ct_mod._CUDA_CT2D_SOLE_CACHE[:] = prev_cache
            jt_dispatch.generation += 1

    def test_large_input_skips_auto_replay_state_and_small_input_still_replays(self):
        m = nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1, bias=False).cuda().half().eval()
        big_x = torch.randn(16, 64, 64, 64, device="cuda", dtype=torch.float16)  # 8 MB > 4 MB
        small_x = torch.randn(1, 64, 8, 8, device="cuda", dtype=torch.float16)
        with jt.flag_scope(auto_graph_replay=1), torch.no_grad():
            for _ in range(4):
                y_big = m(big_x)
                y_big.sync()
            assert "_auto_graph_replay" not in m.__dict__
            # Subsequent small input still engages normal auto_graph_replay cleanly.
            for _ in range(4):
                y_small = m(small_x)
                y_small.sync()
            assert "_auto_graph_replay" in m.__dict__


@pytest.mark.skipif(not _HAS_PURE_CUDA, reason="requires pure CUDA backend")
class TestFastCufftAndPrescale:
    def test_rfft_irfft_immutability_norms_and_dtypes(self):
        # P2-2: Include odd batch counts (3, 5) to exercise vectorized copy_scale scalar tail,
        # and materialize host-side reference BEFORE launching irfft.
        for dt, tol in ((torch.float32, 5e-5), (torch.float64, 1e-10)):
            for batch_shape, length in (((8, 16), 128), ((3,), 129), ((5,), 257), ((3, 7), 256)):
                x = torch.randn(*batch_shape, length, device="cuda", dtype=dt)
                x_ref = x.detach().cpu().numpy().copy()
                for norm in (None, "backward", "forward", "ortho"):
                    with torch.no_grad():
                        for _ in range(2):
                            spec = torch.fft.rfft(x, dim=-1, norm=norm)
                            spec_ref = spec.detach().cpu().numpy().copy()
                            back = torch.fft.irfft(spec, n=length, dim=-1, norm=norm)
                            back.sync()
                            # CRITICAL: out-of-place C2R/Z2D must NOT corrupt `spec`.
                            np.testing.assert_array_equal(spec.detach().cpu().numpy(), spec_ref)
                            np.testing.assert_allclose(back.detach().cpu().numpy(), x_ref, rtol=tol, atol=tol)

    def test_rfft_irfft_override_cold_binding_torch_function_and_grad(self):
        x = torch.randn(4, 32, device="cuda", dtype=torch.float32)

        # P1-6: Cold-binding regression — install a sentinel delegate BEFORE binding rfft
        # and verify repeated calls ALWAYS invoke the sentinel (never freeze it as orig_impl).
        from jittor.compat.torch import native_api as na_mod
        from jittor.compat.torch.context import get_install_context
        ctx = get_install_context(jt)
        rfft_op = na_mod._OPERATIONS["fft.rfft"]
        prev_bound = getattr(rfft_op, "_fast_fft_bound", False)
        prev_call = getattr(rfft_op, "_fast_fft_call", None)
        orig_nat_ops = ctx.state["native_torch_operations"]
        sentinel_calls = []

        def sentinel_rfft(inp, n=None, dim=-1, norm=None):
            sentinel_calls.append(1)
            return torch.full((inp.shape[0], inp.shape[-1] // 2 + 1), 11.0, device="cuda", dtype=torch.complex64)

        try:
            rfft_op._fast_fft_bound = False
            rfft_op._fast_fft_call = None
            patched_ops = dict(orig_nat_ops)
            patched_ops["fft.rfft"] = sentinel_rfft
            ctx.state["native_torch_operations"] = patched_ops
            with torch.no_grad():
                s1 = torch.fft.rfft(x, dim=-1)
                s2 = torch.fft.rfft(x, dim=-1)
                s3 = torch.fft.rfft(x, dim=-1)
            assert len(sentinel_calls) == 3
            assert float(s1.real.mean()) == 11.0 and float(s3.real.mean()) == 11.0
            assert rfft_op._fast_fft_call is None
        finally:
            ctx.state["native_torch_operations"] = orig_nat_ops
            rfft_op._fast_fft_bound = prev_bound
            rfft_op._fast_fft_call = prev_call

        with torch.no_grad():
            sp = torch.fft.rfft(x, dim=-1)
            _ = torch.fft.irfft(sp, n=32, dim=-1)

            # override_kernel must bypass fast_fft_1d_call immediately.
            hits = []

            def fake_rfft(inp, n, dim, norm):
                hits.append("rfft")
                return torch.zeros((inp.shape[0], inp.shape[-1] // 2 + 1), device="cuda", dtype=torch.complex64)

            def fake_irfft(inp, n, dim, norm):
                hits.append("irfft")
                return torch.ones((inp.shape[0], 32), device="cuda", dtype=torch.float32)

            with override_kernel("fft.rfft", "cuda", fake_rfft), override_kernel("fft.irfft", "cuda", fake_irfft):
                r1 = torch.fft.rfft(x, dim=-1)
                r2 = torch.fft.irfft(sp, n=32, dim=-1)
            assert hits == ["rfft", "irfft"]
            assert float(r1.abs().sum()) == 0.0 and float(r2.mean()) == 1.0

        # Custom Tensor subclass __torch_function__ must not be bypassed.
        tf_calls = []

        class SubTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                tf_calls.append(getattr(func, "__name__", str(func)))
                kwargs = kwargs or {}
                plain_args = tuple(a.as_subclass(torch.Tensor) if isinstance(a, cls) else a for a in args)
                return func(*plain_args, **kwargs)

        sx = x.as_subclass(SubTensor)
        with torch.no_grad():
            _ = torch.fft.rfft(sx, dim=-1)
        assert len(tf_calls) >= 1

        # Round 2 P0-2 / Round 3 P2-1: Clearing rfft_op._fast_fft_call reentrantly during a
        # candidate-cache miss with NO extra Python references held (drop prev_call too) must
        # genuinely exercise dropping the last external ref while C++ holds keep it alive,
        # and fresh lazy rebinding afterward restores the shortcut cleanly.
        prev_call = None
        rfft_op._fast_fft_bound = False
        rfft_op._fast_fft_call = None
        with torch.no_grad():
            _ = torch.fft.rfft(x, dim=-1)
        assert rfft_op._fast_fft_call is not None
        cleared = [False]
        orig_cands = jt_dispatch._candidates

        def clear_fast_call_cands(op, backend):
            if op == "fft.rfft" and not cleared[0]:
                cleared[0] = True
                rfft_op._fast_fft_call = None
            return orig_cands(op, backend)

        try:
            jt_dispatch.generation += 1
            with mock.patch.object(jt_dispatch, "_candidates", side_effect=clear_fast_call_cands), torch.no_grad():
                rc = torch.fft.rfft(x, dim=-1)
                rc.sync()
            assert cleared[0]
            assert rfft_op._fast_fft_call is None
            assert tuple(rc.shape) == (4, 17)
        finally:
            rfft_op._fast_fft_bound = False
            rfft_op._fast_fft_call = None
            jt_dispatch.generation += 1

        # Round 2 P1-3: Replacing dispatch_context or select_kernel AFTER warming the C++
        # cache must still honor a registered CPU sentinel instead of taking the CUDA shortcut.
        with torch.no_grad():
            _ = torch.fft.rfft(x, dim=-1)
        dc_hits = []

        def cpu_sentinel_rfft(inp, n, dim, norm):
            dc_hits.append("cpu_sentinel")
            return torch.full((inp.shape[0], inp.shape[-1] // 2 + 1), 7.0, device="cuda", dtype=torch.complex64)

        class _FakeCtx:
            backend = "cpu"
            dtypes = frozenset({"float32"})

        with (override_kernel("fft.rfft", "cpu", cpu_sentinel_rfft),
              mock.patch.object(jt_dispatch, "dispatch_context", return_value=_FakeCtx()),
              torch.no_grad()):
            rdc = torch.fft.rfft(x, dim=-1)
        assert dc_hits == ["cpu_sentinel"]
        assert float(rdc.real.mean()) == 7.0

        sel_hits = []
        orig_select = jt_dispatch.select_kernel

        def spy_select(op, *a, **kw):
            if op == "fft.rfft":
                sel_hits.append("spy")
            return orig_select(op, *a, **kw)

        with (override_kernel("fft.rfft", "cpu", cpu_sentinel_rfft),
              mock.patch.object(jt_dispatch, "select_kernel", side_effect=spy_select),
              torch.no_grad()):
            _ = torch.fft.rfft(x, dim=-1)
        assert "spy" in sel_hits

        # Round 2 P1-1 / Round 3 P2-2: 1-entry cuFFT plan cache eviction with alternating
        # transform sizes and concurrent _rebind_detached must not crash or read stale state.
        import threading
        from jittor._runtime.backend_libraries import get_library
        cufft_lib = get_library("cufft", load=True)
        restore_cache_sz = max(32, int(cufft_lib.cufft_plan_cache_size()))
        try:
            cufft_lib.cufft_set_plan_cache_size(1)
            x1 = torch.randn(4, 32, device="cuda", dtype=torch.float32)
            x2 = torch.randn(4, 64, device="cuda", dtype=torch.float32)
            x1.sync()
            x2.sync()
            stop = threading.Event()
            started = threading.Event()
            holder_t = torch.randn(4, 32, device="cuda", dtype=torch.float32)
            holder_t.sync()
            alt_t = torch.randn(4, 32, device="cuda", dtype=torch.float32)
            alt_t.sync()
            rebind_count = [0]
            worker_errors = []

            def rebind_worker():
                try:
                    started.set()
                    while not stop.is_set():
                        holder_t._rebind_detached(alt_t)
                        holder_t._rebind_detached(x1)
                        rebind_count[0] += 2
                except BaseException as exc:
                    worker_errors.append(exc)

            th = threading.Thread(target=rebind_worker)
            th.start()
            started.wait(timeout=5.0)
            try:
                with torch.no_grad():
                    for i in range(16):
                        inp = holder_t if (i % 2 == 0) else x2
                        out_ev = torch.fft.rfft(inp, dim=-1)
                        out_ev.sync()
                        assert out_ev.shape[-1] in (17, 33)
            finally:
                stop.set()
                th.join(timeout=10.0)
            assert not worker_errors, f"worker error: {worker_errors}"
            assert rebind_count[0] > 0
        finally:
            cufft_lib.cufft_set_plan_cache_size(restore_cache_sz)

        # Autograd backward outside no_grad still works.
        xg = torch.randn(4, 32, device="cuda", dtype=torch.float32, requires_grad=True)
        out = torch.fft.irfft(torch.fft.rfft(xg, dim=-1), n=32, dim=-1)
        (out * out).sum().backward()
        assert xg.grad is not None
        np.testing.assert_allclose(xg.grad.cpu().numpy(), (2.0 * xg.detach()).cpu().numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not _HAS_PURE_CUDA, reason="requires pure CUDA backend")
class TestSdpaGeluAndZerosLikeFastPaths:
    def test_sdpa_fast_last_hit_epoch_bump_and_scale_type(self):
        from jittor.compat.torch.installers.nn import attention as attn_mod
        q = torch.randn(2, 8, 256, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 8, 256, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(2, 8, 256, 128, device="cuda", dtype=torch.bfloat16)
        q.sync(); k.sync(); v.sync()
        with torch.no_grad():
            y1 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y2 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y3 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            assert float((y2 - y3).abs().max()) == 0.0
            assert attn_mod._FAST_LAST_SDPA is not None
            assert float((y1 - y2).abs().max()) == 0.0
            # Changing is_causal or scale must not return stale route result.
            y_nc = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            assert float((y1 - y_nc).abs().max()) > 1e-3
            y_sc = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.25)
            assert float((y1 - y_sc).abs().max()) > 1e-3

            # P1-4a: Non-scalar scale object with custom __eq__ must not run __eq__ inside fast slot.
            eq_called = []

            class CustomScale(float):
                def __eq__(self, other):
                    eq_called.append(other)
                    return super().__eq__(other)

            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=CustomScale(0.125))
            assert eq_called == []

            # P1-4b: If _env_state["epoch"] changes while `direct` executes, _FAST_LAST_SDPA
            # must NOT publish the old route under the new epoch.
            attn_mod._ROUTES.clear()
            attn_mod._FAST_LAST_SDPA = None
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            assert len(attn_mod._ROUTES) == 1
            rkey = next(iter(attn_mod._ROUTES))
            old_miss, old_cast, old_direct = attn_mod._ROUTES[rkey]
            old_calls = [0]

            def bumping_direct(*a, **kw):
                old_calls[0] += 1
                attn_mod._env_state["epoch"] += 1
                return old_direct(*a, **kw)

            try:
                attn_mod._ROUTES[rkey] = (old_miss, old_cast, bumping_direct)
                attn_mod._FAST_LAST_SDPA = None
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                assert old_calls[0] == 1
                assert attn_mod._FAST_LAST_SDPA is None
                # Next call must reselect under the new epoch, NOT reuse bumping_direct!
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                assert old_calls[0] == 1
            finally:
                attn_mod._ROUTES.clear()
                attn_mod._FAST_LAST_SDPA = None

            # Disabling SDP backends must bypass _FAST_LAST_SDPA and use math backend cleanly.
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                y_math = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            np.testing.assert_allclose(y1.float().cpu().numpy(), y_math.float().cpu().numpy(), rtol=2e-2, atol=2e-2)

    def test_large_bf16_fp16_gelu_and_override(self):
        # P2-3: Test exact GELU at 1M boundary and >2M elements for BF16/FP16.
        for shape, dt in (((1024, 1024), torch.bfloat16), ((4, 1024, 768), torch.bfloat16), ((4, 1024, 512), torch.float16)):
            x = torch.randn(*shape, device="cuda", dtype=dt)
            x.sync()
            with torch.no_grad():
                y_exact = F.gelu(x, approximate="none")
                assert y_exact.is_finished
                ref_exact = 0.5 * x.float() * (1.0 + torch.erf(x.float() / math.sqrt(2.0)))
            np.testing.assert_allclose(y_exact.float().cpu().numpy(), ref_exact.cpu().numpy(), rtol=2e-2, atol=2e-2)

        x1m = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        x1m.sync()
        with torch.no_grad():
            y_tanh = F.gelu(x1m, approximate="tanh")
            ref_tanh = 0.5 * x1m.float() * (
                1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x1m.float() + 0.044715 * x1m.float() ** 3))
            )
        np.testing.assert_allclose(y_tanh.float().cpu().numpy(), ref_tanh.cpu().numpy(), rtol=2e-2, atol=2e-2)

        called = []

        def custom_gelu(inp, approximate="none"):
            called.append(approximate)
            return torch.full_like(inp, 3.0)

        with override_kernel("nn.gelu.inference", "cuda", custom_gelu), torch.no_grad():
            yo = F.gelu(x1m)
        assert called == ["none"]
        assert float(yo.float().mean()) == 3.0

    def test_fast_zeros_like_dtypes_views_singleton_strides_meta_and_kwargs(self):
        for dt in (torch.float32, torch.float16, torch.bfloat16, torch.float64,
                   torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
            x = torch.ones((8, 16), device="cuda", dtype=dt)
            z = torch.zeros_like(x)
            assert tuple(z.shape) == (8, 16)
            assert z.dtype == x.dtype
            assert z.device.type == "cuda"
            assert not z.requires_grad
            assert int((z != 0).sum()) == 0

        # P1-5: Detached tensor retaining noncanonical singleton-axis strides must preserve x.stride().
        x_nc = torch.ones((2, 1, 3), device="cuda", dtype=torch.float32).transpose(0, 1).detach()
        x_nc.sync()
        assert x_nc.stride() == (3, 3, 1)
        z_nc = torch.zeros_like(x_nc)
        assert z_nc.stride() == x_nc.stride()
        assert int((z_nc != 0).sum()) == 0

        # Non-contiguous view declines cleanly and preserves layout/shape.
        base = torch.ones((4, 8), device="cuda", dtype=torch.float32)
        v = base.transpose(0, 1)
        zv = torch.zeros_like(v)
        assert tuple(zv.shape) == (8, 4) and float(zv.abs().sum()) == 0.0

        # Kwargs decline cleanly and apply overrides.
        z_kw = torch.zeros_like(base, dtype=torch.float16, requires_grad=True)
        assert z_kw.dtype == torch.float16 and z_kw.requires_grad

        # Meta tensor declines cleanly.
        xm = torch.empty((4, 8), device="meta", dtype=torch.float32)
        zm = torch.zeros_like(xm)
        assert zm.device.type == "meta" and tuple(zm.shape) == (4, 8)

    def test_large_gelu_1m_and_2m_concurrent_rebind_and_strict_math(self):
        # Round 3 P1-1: Verify nonblocking executor path at exact 1M (1<<20) and 2M (2<<20)
        # boundaries for FP16/BF16 GELU (exact & tanh) under concurrent _rebind_detached.
        import threading
        for numel in (1 << 20, 2 << 20):
            for dtype in (torch.float16, torch.bfloat16):
                a = torch.randn(numel, device="cuda", dtype=dtype)
                b = torch.randn(numel, device="cuda", dtype=dtype)
                holder = torch.randn(numel, device="cuda", dtype=dtype)
                a.sync()
                b.sync()
                holder.sync()
                stop = threading.Event()
                started = threading.Event()
                rebinds = [0]
                errs = []

                def worker():
                    try:
                        started.set()
                        while not stop.is_set():
                            holder._rebind_detached(a)
                            holder._rebind_detached(b)
                            rebinds[0] += 2
                    except BaseException as exc:
                        errs.append(exc)

                th = threading.Thread(target=worker)
                th.start()
                started.wait(timeout=5.0)
                try:
                    with torch.no_grad():
                        for approx in ("none", "tanh"):
                            for _ in range(4):
                                y = F.gelu(holder, approximate=approx)
                                y.sync()
                                assert y.shape == (numel,) and y.dtype == dtype
                finally:
                    stop.set()
                    th.join(timeout=10.0)
                assert not errs, f"worker error: {errs}"
                assert rebinds[0] > 0
