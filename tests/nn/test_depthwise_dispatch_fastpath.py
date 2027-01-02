import numpy as np
import pytest

import jittor as jt
from jittor import nn
from jittor._runtime import dispatch as _dispatch
from jittor._runtime.dispatch import override_kernel
from jittor.nn.functional._layout import channels_last_view
from jittor.nn.modules import depthwise
from _helpers import capability


def test_depthwise_cpu_never_uses_cuda_fastpath():
    with jt.flag_scope(use_cuda=0):
        x = jt.array(np.random.randn(2, 4, 6, 6).astype(np.float32))
        w = jt.array(np.random.randn(4, 1, 3, 3).astype(np.float32))
        assert not depthwise._is_cuda_depthwise_fast(x, w)
        y = nn.conv2d(x, w, None, (1, 1), (1, 1), (1, 1), 4)
        ref = nn.conv2d(x, w, None, (1, 1), (1, 1), (1, 1), 4, _depthwise_fast_path=False)
        np.testing.assert_allclose(y.numpy(), ref.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.cuda
def test_depthwise_cuda_fastpath_parity_and_invalidation():
    capability.require_accelerator("cuda")
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((2, 16, 8, 8)).astype(np.float32)
    w_np = rng.standard_normal((16, 1, 3, 3)).astype(np.float32)
    b_np = rng.standard_normal((16,)).astype(np.float32)

    with jt.flag_scope(use_cuda=1):
        # 1. Inference (no_grad) and training (with grad) match generic grouped conv.
        with jt.no_grad():
            x = jt.array(x_np)
            w = jt.array(w_np)
            b = jt.array(b_np)
            assert depthwise._is_cuda_depthwise_fast(x, w)
            y_no_bias = nn.conv2d(x, w, None, (1, 1), (1, 1), (1, 1), 16)
            ref_no_bias = nn.conv2d(x, w, None, (1, 1), (1, 1), (1, 1), 16, _depthwise_fast_path=False)
            np.testing.assert_allclose(y_no_bias.numpy(), ref_no_bias.numpy(), rtol=1e-5, atol=1e-5)

            y_bias = nn.conv2d(x, w, b, (1, 1), (1, 1), (1, 1), 16)
            ref_bias = nn.conv2d(x, w, b, (1, 1), (1, 1), (1, 1), 16, _depthwise_fast_path=False)
            np.testing.assert_allclose(y_bias.numpy(), ref_bias.numpy(), rtol=1e-5, atol=1e-5)

            y_direct = depthwise.DepthwiseConv((1, 1), (1, 1), (1, 1))(x, w)
            np.testing.assert_allclose(y_direct.numpy(), ref_no_bias.numpy(), rtol=1e-5, atol=1e-5)

        x1, w1, b1 = jt.array(x_np), jt.array(w_np), jt.array(b_np)
        x2, w2, b2 = jt.array(x_np), jt.array(w_np), jt.array(b_np)
        y1 = nn.conv2d(x1, w1, b1, (1, 1), (1, 1), (1, 1), 16)
        y2 = nn.conv2d(x2, w2, b2, (1, 1), (1, 1), (1, 1), 16, _depthwise_fast_path=False)
        dx1, dw1, db1 = jt.grad(y1.sum(), [x1, w1, b1])
        dx2, dw2, db2 = jt.grad(y2.sum(), [x2, w2, b2])
        np.testing.assert_allclose(y1.numpy(), y2.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dx1.numpy(), dx2.numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(dw1.numpy(), dw2.numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(db1.numpy(), db2.numpy(), rtol=1e-4, atol=1e-4)

        # 2. override_kernel on ("depthwise_conv2d", "cuda") invalidates the fast path.
        seen = []
        sentinel = jt.zeros((2, 16, 8, 8), dtype="float32")

        def custom_cuda(inp, wt, op):
            seen.append("cuda")
            return sentinel

        with override_kernel("depthwise_conv2d", "cuda", custom_cuda, priority=10):
            assert not depthwise._is_cuda_depthwise_fast(x1, w1)
            with jt.no_grad():
                assert nn.conv2d(x1, w1, None, (1, 1), (1, 1), (1, 1), 16) is sentinel
            assert depthwise.DepthwiseConv((1, 1), (1, 1), (1, 1))(x1, w1) is sentinel
        assert seen == ["cuda", "cuda"]
        assert depthwise._is_cuda_depthwise_fast(x1, w1)

        # 3. override_kernel on ("depthwise_conv2d", "*") with higher priority invalidates too.
        seen.clear()

        def custom_wild(inp, wt, op):
            seen.append("wild")
            return sentinel

        with override_kernel("depthwise_conv2d", "*", custom_wild, priority=10):
            assert not depthwise._is_cuda_depthwise_fast(x1, w1)
            with jt.no_grad():
                assert nn.conv2d(x1, w1, None, (1, 1), (1, 1), (1, 1), 16) is sentinel
        assert seen == ["wild"]

        # 4. Monkeypatching DepthwiseConv.execute, select_kernel, and dispatch_context is honored.
        seen.clear()
        orig_exec = depthwise.DepthwiseConv.execute

        def spy_exec(self, inp, wt, bias=None):
            seen.append("exec")
            return orig_exec(self, inp, wt, bias)

        depthwise.DepthwiseConv.execute = spy_exec
        try:
            with jt.no_grad():
                _ = nn.conv2d(x1, w1, None, (1, 1), (1, 1), (1, 1), 16)
                _ = depthwise.DepthwiseConv((1, 1), (1, 1), (1, 1))(x1, w1)
        finally:
            depthwise.DepthwiseConv.execute = orig_exec
        assert seen == ["exec", "exec"]

        seen.clear()
        orig_ctx = _dispatch.dispatch_context

        def spy_ctx(*args, **kwargs):
            seen.append("ctx")
            return orig_ctx(*args, **kwargs)

        _dispatch.dispatch_context = spy_ctx
        try:
            assert not depthwise._is_cuda_depthwise_fast(x1, w1)
            with jt.no_grad():
                _ = nn.conv2d(x1, w1, None, (1, 1), (1, 1), (1, 1), 16)
        finally:
            _dispatch.dispatch_context = orig_ctx
        assert seen

        # 5. Early NHWC rejection for NCHW/non-depthwise still accepts valid NHWC depthwise.
        with jt.no_grad():
            assert not depthwise._supports_depthwise_nhwc(
                x1, w1, None, (1, 1), (1, 1), (1, 1), 16
            )
            raw_nhwc = jt.array(rng.standard_normal((2, 16, 16, 16)).astype(np.float32)).contiguous()
            x_nhwc = channels_last_view(raw_nhwc)
            assert depthwise._supports_depthwise_nhwc(
                x_nhwc, w1, None, (1, 1), (1, 1), (1, 1), 16
            )
            assert not depthwise._supports_depthwise_nhwc(
                x_nhwc, w1, None, (1, 1), (1, 1), (1, 1), 1
            )
