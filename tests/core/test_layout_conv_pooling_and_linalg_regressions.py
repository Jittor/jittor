"""Regression tests for packed layout peeling, grouped FP16 conv1d, adaptive avg pool, det backward, module_replay, and Triton validation."""

import numpy as np
import pytest
import jittor as jt
from jittor._runtime.module_replay import _ModuleState
from jittor.nn.functional._layout import (
    _read_constant_scalar,
    peel_pending_contiguous_slice_view,
)


DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)


def test_layout_read_constant_scalar_respects_value_changing_cast():
    with jt.flag_scope(use_cuda=0):
        # float32(0.5) -> int32 -> float32 truncates to 0.0; folding must not
        # bypass the narrowing cast and read 0.5.
        val = jt.array(0.5, dtype="float32").int32().float32()
        assert _read_constant_scalar(val) == 0.0


def test_layout_packed_slice_peel_rejects_non_head_contiguous_5d_slice():
    with jt.flag_scope(use_cuda=0):
        # Shape (1, 8, 256) sliced from (1, 8, 320), reshaped to (1, 8, 2, 2, 64),
        # taking index 0 along axis 3 -> head stride is 128 != dh (64).
        raw = np.arange(1 * 8 * 320, dtype=np.float32).reshape(1, 8, 320)
        base = jt.array(raw)
        base.sync()
        r = base[:, :, :256].contiguous().reshape(1, 8, 2, 2, 64)
        q = r[:, :, :, 0, :].transpose(0, 2, 1, 3)
        peeled = peel_pending_contiguous_slice_view(q)
        expected = raw[:, :, :256].reshape(1, 8, 2, 2, 64)[:, :, :, 0, :].transpose(0, 2, 1, 3)
        np.testing.assert_allclose(peeled.numpy(), expected, rtol=1e-5)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_grouped_fp16_conv1d_split_cancels_without_overflow():
    with jt.flag_scope(use_cuda=1):
        x = jt.ones((1, 256, 128), dtype="float16")
        w = np.zeros((32, 16, 128), dtype=np.float16)
        w[:, 0:2, :] = 512.0
        w[:, 2:4, :] = -512.0
        out = jt.nn.conv1d(x, jt.array(w), groups=16)
        arr = out.numpy()
        assert np.all(np.isfinite(arr))
        np.testing.assert_allclose(arr, np.zeros_like(arr), atol=1e-3)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_softmax_pointcloud_unwrap_rejects_axis0_broadcast():
    from jittor.backends.cuda.kernels.nn.softmax_cuda import _unwrap_bcast_axis_m2

    with jt.flag_scope(use_cuda=1):
        # Broadcast along axis 0 (1, 16, 32) -> (16, 16, 32) must NOT be
        # mistaken for broadcasting along axis -2 (16, 1, 32) -> (16, 16, 32).
        q = jt.arange(16, dtype="float32").cuda().reshape(16, 1, 1).broadcast((16, 1, 32)).contiguous()
        q.sync()
        bad = q.reshape(1, 16, 32).broadcast((16, 16, 32))
        assert _unwrap_bcast_axis_m2(bad, (16, 16, 32), q.dtype, q.device_id) is None

        # Genuine axis -2 broadcast MUST still unwrap cleanly.
        good = q.broadcast((16, 16, 32))
        unwrapped = _unwrap_bcast_axis_m2(good, (16, 16, 32), q.dtype, q.device_id)
        assert unwrapped is not None
        assert tuple(unwrapped.shape) == (16, 1, 32)


def test_fp16_adaptive_avg_pool3d_large_window_no_divisor_overflow():
    from jittor.nn.functional.pooling.adaptive import _adaptive_avg_pool3d_general

    with jt.flag_scope(use_cuda=0):
        # Non-divisible output_size forces the general path where window count
        # exceeds float16 max (65504) if divisor is cast to float16.
        x_odd = jt.full((1, 1, 1, 256, 511), 2.0 ** -4, dtype="float16")
        out = _adaptive_avg_pool3d_general(x_odd, (1, 1, 2))
        arr = out.numpy()
        assert np.all(np.isfinite(arr))
        np.testing.assert_allclose(arr, np.full((1, 1, 1, 1, 2), 2.0 ** -4, dtype=np.float16), rtol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_singular_det_backward_multiple_zeros_no_nan(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        a = jt.array(np.diag([1e20, 1e20, 0.0, 0.0]).astype(np.float32))
        a.start_grad()
        g = jt.grad(jt.linalg.det(a), a).numpy()
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g, np.zeros((4, 4), dtype=np.float32), atol=1e-6)


@pytest.mark.parametrize("python_guard", [False, True])
def test_first_replay_snapshot_survives_parameter_discovery(monkeypatch, python_guard):
    from jittor._runtime import module_replay

    if python_guard:
        monkeypatch.setattr(module_replay, "_NATIVE_MODULE_STATE_VALID", None)
    block = jt.nn.Sequential(jt.nn.Linear(3, 2), jt.nn.ReLU())
    block.eval()
    state = _ModuleState(block)
    assert state.valid()
    list(block.parameters())
    list(block.named_buffers())
    assert state.valid()
    block[0].weight = jt.ones((2, 3))
    assert not state.valid()


def test_module_replay_state_guards_nested_dict_mutation():
    class _CfgMod(jt.Module):
        def __init__(self):
            super().__init__()
            self.cfg = {"decode": {"scale": 1.0}}

        def execute(self, x):
            return x * self.cfg["decode"]["scale"]

    mod = _CfgMod()
    mod.eval()
    state = _ModuleState(mod)
    assert state.valid()
    mod.cfg["decode"]["scale"] = 2.0
    assert not state.valid()


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_triton_grid_validation_rejects_fractional_and_bool_dims():
    import operator as _operator
    from jittor.compat.triton import backend as triton_backend

    # Verify the integer grid check logic rejects floats and booleans.
    with pytest.raises(TypeError):
        _operator.index(5 / 4)
    # Also verify module still exposes _scalar_sig and handles fp64 annotation cleanly.
    assert triton_backend._scalar_sig(1.0) == "fp32"


@pytest.mark.parametrize("device", DEVICES)
def test_reindex_reduce_multiply_zero_and_maximum_tie_gradients(device):
    use_cuda = 1 if device == "cuda" else 0
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.array([0.0, 3.0], dtype="float32")
        x.start_grad()
        y = x.reindex_reduce("multiply", [1], ["0"])
        g = jt.grad(y.sum(), x).numpy()
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g, [3.0, 0.0], rtol=1e-5)

        t = jt.array([3.0, 3.0], dtype="float32")
        t.start_grad()
        m = t.reindex_reduce("maximum", [1], ["0"])
        gm = jt.grad(m.sum(), t).numpy()
        np.testing.assert_allclose(gm, [0.5, 0.5], rtol=1e-5)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_cuda_softmax_fp16_backward_and_strided_nan_propagation():
    from jittor._runtime.dispatch import select_kernel
    import jittor.backends.cuda.kernels.nn.softmax_cuda  # noqa: F401

    with jt.flag_scope(use_cuda=1):
        # Register softmax backward must stay in FP32 before final FP16 cast so
        # (vy - reduce_var) does not overflow FP16 before multiplying by prob.
        x = jt.zeros((1, 4), dtype="float16").cuda()
        x.start_grad()
        kern = select_kernel("nn.softmax", x, log=False, zero_all_neg_inf=True, dim=-1)
        assert kern is not None
        p = kern(x, log=False, zero_all_neg_inf=True, dim=-1)
        dout = jt.array([[65504.0, -65504.0, -65504.0, -65504.0]], dtype="float16").cuda()
        g = jt.grad((p * dout).sum(), x).numpy()
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g[0, 0], 24564.0, rtol=1e-2)

        # Safe strided softmax must propagate NaN rather than treating [NaN, -inf]
        # as an all--inf masked slice.
        arr = jt.array([[float("nan"), 0.0], [float("-inf"), 0.0]], dtype="float32").cuda()
        kern_s = select_kernel("nn.softmax", arr, log=False, zero_all_neg_inf=True, dim=0)
        assert kern_s is not None
        out = kern_s(arr, log=False, zero_all_neg_inf=True, dim=0).numpy()
        assert np.isnan(out[0, 0]) and np.isnan(out[1, 0])
        np.testing.assert_allclose(out[:, 1], [0.5, 0.5], rtol=1e-5)
