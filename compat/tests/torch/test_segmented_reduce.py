"""Torch-mode tests for jt.segmented_* and torch.segment_reduce."""

import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


from _helpers import capability


def _require_nvidia_cuda():
    capability.require_accelerator("cuda")
    if getattr(jt.compiler, "has_rocm", False) or getattr(jt.compiler, "has_corex", False):
        pytest.skip("requires NVIDIA CUDA")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        _require_nvidia_cuda()
    return request.param
DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.float64)


def _to_np(t):
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.detach().cpu().numpy()


def _graph_ops():
    return [
        node.split(",", 1)[1].split("->", 1)[0]
        for node in jt.dump_all_graphs().nodes_info
        if node.startswith("Op(")
    ]


def _ref_segment_reduce(data_np, intervals, reduce_op, initial=None):
    out_shape = (len(intervals),) + data_np.shape[1:]
    out = np.empty(out_shape, dtype=np.float64)
    for idx, (lo, hi) in enumerate(intervals):
        part = data_np[lo:hi].astype(np.float64)
        if len(part) == 0:
            if initial is not None:
                out[idx] = float(initial)
            elif reduce_op == "sum":
                out[idx] = 0.0
            elif reduce_op == "mean":
                out[idx] = np.nan
            elif reduce_op == "prod":
                out[idx] = 1.0
            elif reduce_op in ("max", "amax"):
                out[idx] = -np.inf
            else:
                out[idx] = np.inf
        elif reduce_op == "sum":
            v = part.sum(axis=0)
            out[idx] = v + float(initial) if initial is not None else v
        elif reduce_op == "mean":
            v = part.sum(axis=0)
            out[idx] = (v + float(initial)) / len(part) if initial is not None else v / len(part)
        elif reduce_op == "prod":
            v = part.prod(axis=0)
            out[idx] = v * float(initial) if initial is not None else v
        elif reduce_op in ("max", "amax"):
            v = np.maximum.reduce(part, axis=0)
            if initial is not None:
                if np.isnan(initial):
                    v = np.full_like(v, np.nan)
                else:
                    v = np.where(np.isnan(v), np.nan, np.maximum(v, float(initial)))
            out[idx] = v
        else:
            v = np.minimum.reduce(part, axis=0)
            if initial is not None:
                if np.isnan(initial):
                    v = np.full_like(v, np.nan)
                else:
                    v = np.where(np.isnan(v), np.nan, np.minimum(v, float(initial)))
            out[idx] = v
    return out


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_torch_mode_direct_jt_segmented_ops(device, index_dtype):
    rng = np.random.default_rng(101)
    raw = rng.integers(-16, 17, (7, 4)).astype(np.float32) / 4.0
    # Transposed data + sliced offsets exercise storage views in Torch mode.
    x = torch.tensor(raw.T, dtype=torch.float32, device=device).transpose(0, 1)
    raw_off = torch.tensor([0, -1, 0, -1, 3, -1, 3, -1, 7], dtype=index_dtype, device=device)
    offsets = raw_off[::2]
    with forbid_backend_fallbacks():
        for mode in ("sum", "mean", "max", "min", "softmax"):
            fn = getattr(jt, "segmented_" + mode)
            out = fn(x, offsets)
            out.sync()
            assert out.device.type == device
            if mode == "softmax":
                assert tuple(out.shape) == (7, 4)
            else:
                assert tuple(out.shape) == (4, 4)
        with pytest.raises(TypeError, match="int32 or int64"):
            jt.segmented_sum(x, torch.tensor([0.0, 7.0], dtype=torch.float32, device=device))


@pytest.mark.parametrize("reduce_op", ["sum", "mean", "max", "amax", "min", "amin", "prod"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(), (7,), (32,), (2, 3)])
def test_segment_reduce_lengths_and_offsets_forward(device, reduce_op, dtype, shape):
    lengths_vals = [0, 2, 0, 5, 1, 0]
    offsets_vals = np.cumsum([0] + lengths_vals).tolist()
    n = offsets_vals[-1]
    rng = np.random.default_rng(2026)
    data_np = rng.integers(-8, 9, (n,) + shape).astype(np.float64 if dtype == torch.float64 else np.float32) / 4.0
    intervals = list(zip(offsets_vals[:-1], offsets_vals[1:]))
    expected = _ref_segment_reduce(data_np, intervals, reduce_op)
    tol = {torch.float64: 1e-12, torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 2e-2}[dtype]

    x = torch.tensor(data_np, dtype=dtype, device=device)
    with forbid_backend_fallbacks():
        for idx_dt in (torch.int32, torch.int64):
            y_len = torch.segment_reduce(
                x, reduce_op, lengths=torch.tensor(lengths_vals, dtype=idx_dt, device=device)
            )
            y_off = torch.segment_reduce(
                x, reduce_op, offsets=torch.tensor(offsets_vals, dtype=idx_dt, device=device)
            )
            assert y_len.dtype == dtype and y_off.dtype == dtype
            assert y_len.device.type == device and y_off.device.type == device
            np.testing.assert_allclose(_to_np(y_len), expected, rtol=tol, atol=tol, equal_nan=True)
            np.testing.assert_allclose(_to_np(y_off), expected, rtol=tol, atol=tol, equal_nan=True)
        # Preserve Python list/tuple lengths compatibility extension.
        y_list = torch.segment_reduce(x, reduce_op, lengths=lengths_vals)
        y_tuple = torch.segment_reduce(x, reduce_op, lengths=tuple(lengths_vals))
        np.testing.assert_allclose(_to_np(y_list), expected, rtol=tol, atol=tol, equal_nan=True)
        np.testing.assert_allclose(_to_np(y_tuple), expected, rtol=tol, atol=tol, equal_nan=True)


def test_segment_reduce_partial_coverage_zero_segments_and_views(device):
    with forbid_backend_fallbacks():
        # Partial offsets [1, 1, 3] on N=4 (both safe and unsafe)
        for unsafe in (False, True):
            x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
            off = torch.tensor([1, 1, 3], dtype=torch.int64, device=device)
            y = torch.segment_reduce(x, "sum", offsets=off, unsafe=unsafe)
            np.testing.assert_allclose(_to_np(y), [0.0, 5.0])
            gx, = torch.autograd.grad(y, x, grad_outputs=torch.tensor([10.0, 10.0], device=device))
            np.testing.assert_allclose(_to_np(gx), [0.0, 10.0, 10.0, 0.0])

        # Incomplete unsafe lengths [2, 1] on N=4
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
        y = torch.segment_reduce(
            x, "sum", lengths=torch.tensor([2, 1], dtype=torch.int64, device=device), unsafe=True
        )
        np.testing.assert_allclose(_to_np(y), [3.0, 3.0])
        gx, = torch.autograd.grad(y, x, grad_outputs=torch.tensor([10.0, 10.0], device=device))
        np.testing.assert_allclose(_to_np(gx), [10.0, 10.0, 10.0, 0.0])

        # Single-element offsets [0] with non-empty data -> 0 segments, zero grad
        for unsafe in (False, True):
            x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
            y = torch.segment_reduce(
                x, "mean", offsets=torch.tensor([0], dtype=torch.int64, device=device), unsafe=unsafe
            )
            assert tuple(y.shape) == (0,)
            gx, = torch.autograd.grad(y.sum(), x)
            np.testing.assert_allclose(_to_np(gx), [0.0, 0.0, 0.0, 0.0])

        # All-empty offsets [0, 0, 0] on empty data and non-empty data
        x0 = torch.zeros((0, 3), dtype=torch.float32, device=device, requires_grad=True)
        y0 = torch.segment_reduce(x0, "mean", offsets=torch.tensor([0, 0, 0], device=device))
        assert tuple(y0.shape) == (2, 3)
        assert np.isnan(_to_np(y0)).all()
        gx0, = torch.autograd.grad(y0, x0, grad_outputs=torch.ones_like(y0))
        assert tuple(gx0.shape) == (0, 3)

        # All-empty lengths [0, 0] on non-empty data with unsafe=True
        x4 = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
        y4 = torch.segment_reduce(
            x4, "mean", lengths=torch.tensor([0, 0], device=device), unsafe=True
        )
        assert np.isnan(_to_np(y4)).all()
        gx4, = torch.autograd.grad(
            y4, x4, grad_outputs=torch.tensor([float("nan"), 1.0], device=device)
        )
        np.testing.assert_allclose(_to_np(gx4), [0.0, 0.0, 0.0, 0.0])

        # Zero-width trailing dimension (4, 0)
        xz = torch.empty((4, 0), dtype=torch.float32, device=device, requires_grad=True)
        yz = torch.segment_reduce(xz, "mean", lengths=torch.tensor([2, 0, 2], device=device))
        assert tuple(yz.shape) == (3, 0)
        gxz, = torch.autograd.grad(yz.sum(), xz)
        assert tuple(gxz.shape) == (4, 0)

        # Transposed non-contiguous data
        raw = np.arange(24, dtype=np.float32).reshape(4, 6)
        xt = torch.tensor(raw, device=device).transpose(0, 1).requires_grad_()
        yt = torch.segment_reduce(xt, "sum", lengths=torch.tensor([2, 4], device=device))
        expected = np.stack([raw.T[:2].sum(0), raw.T[2:].sum(0)], axis=0)
        np.testing.assert_allclose(_to_np(yt), expected)


def test_segment_reduce_empty_mean_nan_safe_backward_and_extrema_ties(device):
    with forbid_backend_fallbacks():
        # Empty mean -> NaN forward, finite token grads even with NaN dout at empty slot.
        for use_offsets in (False, True):
            for unsafe in (False, True):
                x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
                kw = (
                    {"offsets": torch.tensor([0, 2, 2, 4], device=device)}
                    if use_offsets
                    else {"lengths": torch.tensor([2, 0, 2], device=device)}
                )
                y = torch.segment_reduce(x, "mean", unsafe=unsafe, **kw)
                y_np = _to_np(y)
                assert y_np[0] == pytest.approx(1.5)
                assert np.isnan(y_np[1])
                assert y_np[2] == pytest.approx(3.5)
                dout = torch.tensor([6.0, float("nan"), 10.0], device=device)
                gx, = torch.autograd.grad(y, x, grad_outputs=dout)
                np.testing.assert_allclose(_to_np(gx), [3.0, 3.0, 5.0, 5.0])

        # Tied extrema (both positive and negative upstream grads, plus multiple winning NaNs)
        for op in ("max", "min"):
            for sign in (1.0, -1.0):
                x = torch.tensor([2.0, 2.0, 1.0, 5.0], device=device, requires_grad=True)
                y = torch.segment_reduce(x, op, lengths=torch.tensor([2, 0, 2], device=device))
                gx, = torch.autograd.grad(
                    y, x, grad_outputs=torch.tensor([10.0 * sign, 100.0, 20.0 * sign], device=device)
                )
                exp_tail = [0.0, 20.0 * sign] if op == "max" else [20.0 * sign, 0.0]
                np.testing.assert_allclose(_to_np(gx), [5.0 * sign, 5.0 * sign] + exp_tail)

            xn = torch.tensor([float("nan"), 1.0, float("nan")], device=device, requires_grad=True)
            yn = torch.segment_reduce(xn, op, lengths=torch.tensor([3], device=device))
            assert np.isnan(_to_np(yn)).all()
            gxn, = torch.autograd.grad(yn, xn, grad_outputs=torch.tensor([6.0], device=device))
            np.testing.assert_allclose(_to_np(gxn), [3.0, 0.0, 3.0])


def test_segment_reduce_initial_and_2d_lengths(device):
    with forbid_backend_fallbacks():
        # initial for sum/mean/prod/max/min (including empty segment and ties)
        for op, init, exp_y, exp_gx in [
            ("sum", 10.0, [14.0, 10.0, 16.0], [10.0, 10.0, 20.0, 20.0]),
            ("mean", 10.0, [7.0, 10.0, 8.0], [5.0, 5.0, 10.0, 10.0]),
            ("prod", 5.0, [20.0, 5.0, 25.0], [100.0, 100.0, 500.0, 100.0]),
            ("max", 2.0, [2.0, 2.0, 5.0], [5.0, 5.0, 0.0, 20.0]),
            ("max", 10.0, [10.0, 10.0, 10.0], [0.0, 0.0, 0.0, 0.0]),
            ("min", 2.0, [2.0, 2.0, 1.0], [5.0, 5.0, 20.0, 0.0]),
            ("min", 0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
        ]:
            x = torch.tensor([2.0, 2.0, 1.0, 5.0], device=device, requires_grad=True)
            y = torch.segment_reduce(
                x, op, lengths=torch.tensor([2, 0, 2], device=device), initial=init
            )
            np.testing.assert_allclose(_to_np(y), exp_y, rtol=1e-5, atol=1e-5)
            gx, = torch.autograd.grad(
                y, x, grad_outputs=torch.tensor([10.0, 100.0, 20.0], device=device)
            )
            np.testing.assert_allclose(_to_np(gx), exp_gx, rtol=1e-5, atol=1e-5)

        # initial=NaN on max/min
        x = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
        for op in ("max", "min"):
            y = torch.segment_reduce(
                x, op, lengths=torch.tensor([2], device=device), initial=float("nan")
            )
            assert np.isnan(_to_np(y)).all()

        # 2D lengths with axis=1 and axis=-1
        x2 = torch.arange(12, dtype=torch.float32, device=device).reshape(2, 6)
        lens2 = torch.tensor([[2, 4], [3, 3]], device=device)
        for ax in (1, -1):
            y2 = torch.segment_reduce(x2, "sum", lengths=lens2, axis=ax)
            np.testing.assert_allclose(_to_np(y2), [[1.0, 14.0], [21.0, 30.0]])

        # When both lengths and offsets are given, offsets takes precedence (PyTorch 2.11).
        xb = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
        yb = torch.segment_reduce(
            xb, "sum",
            lengths=torch.tensor([1, 3], device=device),
            offsets=torch.tensor([0, 2, 4], device=device),
        )
        np.testing.assert_allclose(_to_np(yb), [3.0, 7.0])


def test_segment_reduce_validation_and_cuda_trap_safety(device):
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    with pytest.raises(ValueError, match="Unsupported"):
        torch.segment_reduce(x, "median", lengths=torch.tensor([2, 2], device=device))
    with pytest.raises(NotImplementedError, match="indices"):
        torch.segment_reduce(
            x, "sum",
            lengths=torch.tensor([2, 2], device=device),
            indices=torch.tensor([0, 1, 2, 3], device=device),
        )
    with pytest.raises(RuntimeError, match="Either lengths or offsets"):
        torch.segment_reduce(x, "sum")
    with pytest.raises(RuntimeError, match="int32 or int64"):
        torch.segment_reduce(x, "sum", lengths=torch.tensor([2, 2], dtype=torch.int16, device=device))
    with pytest.raises(RuntimeError, match="last dimension"):
        torch.segment_reduce(
            torch.arange(12.0, device=device).reshape(2, 6),
            "sum",
            lengths=torch.tensor([2, 4], device=device),
            axis=1,
        )
    # Safe-mode validation errors (must raise cleanly without CUDA __trap)
    with pytest.raises(RuntimeError):
        torch.segment_reduce(x, "sum", lengths=torch.tensor([-1, 5], device=device))
    with pytest.raises(RuntimeError):
        torch.segment_reduce(x, "sum", lengths=torch.tensor([1, 2], device=device))
    with pytest.raises(RuntimeError):
        torch.segment_reduce(
            x, "sum", lengths=torch.tensor([2**62, 2**62], dtype=torch.int64, device=device)
        )
    with pytest.raises(RuntimeError):
        torch.segment_reduce(x, "sum", lengths=torch.empty((0,), dtype=torch.int64, device=device))
    with pytest.raises(RuntimeError):
        torch.segment_reduce(x, "sum", offsets=torch.tensor([0, 3, 2, 4], device=device))
    with pytest.raises(RuntimeError):
        torch.segment_reduce(x, "sum", offsets=torch.tensor([0, 2, 5], device=device))
    with pytest.raises(RuntimeError):
        torch.segment_reduce(x, "sum", offsets=torch.tensor([-1, 2, 4], device=device))
    with pytest.raises(RuntimeError):
        torch.segment_reduce(x, "sum", offsets=torch.empty((0,), dtype=torch.int64, device=device))

    # Unsafe-mode defensive clamping: invalid metadata MUST NOT poison CUDA context.
    for kw in (
        {"lengths": torch.tensor([-3, 10, 2**62], dtype=torch.int64, device=device)},
        {"offsets": torch.tensor([-2, 5, 1, 99], dtype=torch.int64, device=device)},
        {"lengths": torch.empty((0,), dtype=torch.int64, device=device)},
    ):
        y = torch.segment_reduce(x, "sum", unsafe=True, **kw)
        y.sync()

    # Verify context is completely healthy after all invalid/unsafe calls.
    check = (x + 1.0) * 2.0
    np.testing.assert_allclose(_to_np(check), [4.0, 6.0, 8.0, 10.0])

    # Second-order gradient rejected cleanly (matches PyTorch 2.11).
    xg = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
    yg = torch.segment_reduce(xg, "sum", lengths=torch.tensor([2, 2], device=device))
    g1, = torch.autograd.grad(yg.square().sum(), xg, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(g1.sum(), xg)


def test_segment_reduce_device_mismatch_and_native_graph_lowering():
    _require_nvidia_cuda()
    x_cuda = torch.ones((64, 16), device="cuda")
    lens_cpu = torch.full((16,), 4, dtype=torch.int64, device="cpu")
    with pytest.raises(RuntimeError, match="same device"):
        torch.segment_reduce(x_cuda, "sum", lengths=lens_cpu)

    # Graph lowering proof: single native SegmentedOp (not O(S) slice/reduce/concat).
    lens_cuda = torch.full((16,), 4, dtype=torch.int64, device="cuda")
    off_cuda = torch.arange(0, 65, 4, dtype=torch.int64, device="cuda")
    with jt.flag_scope(auto_flush_ops=0), forbid_backend_fallbacks():
        jt.sync_all()
        before = _graph_ops().count("segmented")
        y1 = torch.segment_reduce(x_cuda, "sum", lengths=lens_cuda, unsafe=True)
        after = _graph_ops().count("segmented")
        assert after == before + 1
        y1.sync()
        assert y1.location() == "device"

        before = _graph_ops().count("segmented")
        y2 = torch.segment_reduce(x_cuda, "mean", offsets=off_cuda, unsafe=True)
        after = _graph_ops().count("segmented")
        assert after == before + 1
        y2.sync()
        assert y2.location() == "device"


def test_segment_reduce_nan_extrema_initial_and_fallback(device):
    from jittor.compat.torch.installers import core as _core

    with forbid_backend_fallbacks():
        # P1.1: NaN winners MUST receive gradients for both finite and NaN initial,
        # on both the native SegmentedOp path and the non-native fallback path,
        # including multi-D trailing features.
        raw = np.array(
            [
                [np.nan, 1.0, 2.0],
                [1.0, 2.0, 2.0],
                [np.nan, 3.0, 1.0],
            ],
            dtype=np.float32,
        )
        for op in ("max", "min"):
            for init in (float("nan"), 5.0, -5.0):
                for use_fallback in (False, True):
                    x = torch.tensor(raw, device=device, requires_grad=True)
                    lens = torch.tensor([3], dtype=torch.int64, device=device)
                    if use_fallback:
                        y = _core._segment_reduce_fallback_1d(x, op, lens, False, False, init)
                    else:
                        y = torch.segment_reduce(x, op, lengths=lens, initial=init)
                    g = torch.tensor([[6.0, 6.0, 6.0]], device=device)
                    gx, = torch.autograd.grad(y, x, grad_outputs=g)
                    gx_np = _to_np(gx)
                    # Column 0 has two NaNs -> both share grad 6 -> [3, 0, 3] regardless of init.
                    assert np.isnan(_to_np(y)[0, 0])
                    np.testing.assert_allclose(gx_np[:, 0], [3.0, 0.0, 3.0], atol=1e-5)
                    # Columns 1 & 2 have no NaN: when init is NaN, grad is 0; otherwise
                    # standard initial comparison applies.
                    if np.isnan(init):
                        assert np.isnan(_to_np(y)[0, 1]) and np.isnan(_to_np(y)[0, 2])
                        np.testing.assert_allclose(gx_np[:, 1], [0.0, 0.0, 0.0], atol=1e-5)
                        np.testing.assert_allclose(gx_np[:, 2], [0.0, 0.0, 0.0], atol=1e-5)
                    elif op == "max" and init == 5.0:
                        np.testing.assert_allclose(gx_np[:, 1], [0.0, 0.0, 0.0], atol=1e-5)
                    elif op == "max" and init == -5.0:
                        np.testing.assert_allclose(gx_np[:, 1], [0.0, 0.0, 6.0], atol=1e-5)
                        np.testing.assert_allclose(gx_np[:, 2], [3.0, 3.0, 0.0], atol=1e-5)
                    elif op == "min" and init == -5.0:
                        np.testing.assert_allclose(gx_np[:, 1], [0.0, 0.0, 0.0], atol=1e-5)
                    elif op == "min" and init == 5.0:
                        np.testing.assert_allclose(gx_np[:, 1], [6.0, 0.0, 0.0], atol=1e-5)
                        np.testing.assert_allclose(gx_np[:, 2], [0.0, 0.0, 6.0], atol=1e-5)


def test_segment_reduce_strict_arg_validation_and_edge_coverage(device):
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    lens = torch.tensor([2, 2], device=device)

    # P2.1: Strict argument type checks (match PyTorch 2.11 rejections)
    with pytest.raises(TypeError):
        torch.segment_reduce(x, "sum", lengths=lens, axis=0.9)
    with pytest.raises(TypeError):
        torch.segment_reduce(x, "sum", lengths=lens, axis=True)
    with pytest.raises(TypeError):
        torch.segment_reduce(x, "sum", lengths=lens, unsafe="False")
    with pytest.raises(TypeError):
        torch.segment_reduce(x, "sum", lengths=lens, initial=[1.0, 2.0])
    with pytest.raises(TypeError):
        torch.segment_reduce(x, "sum", lengths=lens, initial=torch.tensor([1.0], device=device))
    with pytest.raises(TypeError):
        torch.segment_reduce(x, "sum", lengths=[1.5, 2.5])
    with pytest.raises(TypeError):
        torch.segment_reduce(x, "sum", lengths=[True, True])

    with forbid_backend_fallbacks():
        # P2.5: All-empty prod and initial with requires_grad=True
        for op, init in (("prod", None), ("sum", 5.0), ("mean", 5.0), ("max", 5.0), ("min", 5.0), ("prod", 5.0)):
            xe = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
            ye = torch.segment_reduce(
                xe, op, lengths=torch.tensor([0, 0], device=device), unsafe=True, initial=init
            )
            gxe, = torch.autograd.grad(ye.sum(), xe)
            np.testing.assert_allclose(_to_np(gxe), [0.0, 0.0, 0.0, 0.0])

        # P2.5: FP16/BF16 initial values & gradients
        for dt in (torch.float16, torch.bfloat16):
            for op, init in (("sum", 2.0), ("mean", 2.0), ("max", 2.0), ("min", 2.0), ("prod", 2.0)):
                xh = torch.tensor([2.0, 2.0, 1.0, 4.0], dtype=dt, device=device, requires_grad=True)
                yh = torch.segment_reduce(
                    xh, op, lengths=torch.tensor([2, 0, 2], device=device), initial=init
                )
                assert yh.dtype == dt
                gxh, = torch.autograd.grad(yh.sum(), xh)
                assert gxh.dtype == dt
                assert np.isfinite(_to_np(gxh)).all()

        # P2.5: Multidimensional offsets with partial coverage and backward
        x2 = torch.arange(12.0, device=device).reshape(2, 6).detach().requires_grad_(True)
        offs2 = torch.tensor([[1, 1, 4], [2, 5, 5]], dtype=torch.int64, device=device)
        y2 = torch.segment_reduce(x2, "sum", offsets=offs2, axis=1)
        np.testing.assert_allclose(_to_np(y2), [[0.0, 6.0], [27.0, 0.0]])
        gx2, = torch.autograd.grad(
            y2, x2, grad_outputs=torch.tensor([[10.0, 2.0], [3.0, 10.0]], device=device)
        )
        np.testing.assert_allclose(
            _to_np(gx2),
            [[0.0, 2.0, 2.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 3.0, 3.0, 0.0]],
        )

        # P2.5: Noncontiguous tensor metadata (sliced lengths & offsets) through Torch adapter
        xn = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], device=device, requires_grad=True)
        raw_l = torch.tensor([2, 99, 0, 99, 4], dtype=torch.int64, device=device)
        raw_o = torch.tensor([0, 99, 2, 99, 2, 99, 6], dtype=torch.int64, device=device)
        yl = torch.segment_reduce(xn, "mean", lengths=raw_l[::2])
        yo = torch.segment_reduce(xn, "mean", offsets=raw_o[::2])
        np.testing.assert_allclose(_to_np(yl), [1.5, np.nan, 4.5], equal_nan=True)
        np.testing.assert_allclose(_to_np(yo), [1.5, np.nan, 4.5], equal_nan=True)

        # P2.5: Unsafe nonmonotonic offsets explicit expected output & gradients
        # offsets=[-2, 5, 1, 99] on N=4 -> clamped [0, 4, 1, 4] -> cummax [0, 4, 4, 4]
        xu = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device, requires_grad=True)
        yu = torch.segment_reduce(
            xu, "sum", offsets=torch.tensor([-2, 5, 1, 99], dtype=torch.int64, device=device), unsafe=True
        )
        np.testing.assert_allclose(_to_np(yu), [10.0, 0.0, 0.0])
        gxu, = torch.autograd.grad(yu, xu, grad_outputs=torch.tensor([3.0, 7.0, 9.0], device=device))
        np.testing.assert_allclose(_to_np(gxu), [3.0, 3.0, 3.0, 3.0])

        # P2.5: Multi-tile metadata lengths (2048, 2049, 4097) exercising multi-tile integer scans
        for num_segs in (2048, 2049, 4097):
            lens_mt = torch.ones((num_segs,), dtype=torch.int64, device=device)
            offs_mt = torch.arange(num_segs + 1, dtype=torch.int64, device=device)
            x_mt = torch.arange(num_segs, dtype=torch.float32, device=device)
            for unsafe in (False, True):
                yl_mt = torch.segment_reduce(x_mt, "sum", lengths=lens_mt, unsafe=unsafe)
                yo_mt = torch.segment_reduce(x_mt, "sum", offsets=offs_mt, unsafe=unsafe)
                np.testing.assert_allclose(_to_np(yl_mt), np.arange(num_segs, dtype=np.float32))
                np.testing.assert_allclose(_to_np(yo_mt), np.arange(num_segs, dtype=np.float32))


def test_segment_reduce_unsafe_zero_host_readback():
    _require_nvidia_cuda()
    x = torch.randn((4096, 64), device="cuda")
    lens = torch.full((64,), 64, dtype=torch.int64, device="cuda")
    offs = torch.arange(0, 4097, 64, dtype=torch.int64, device="cuda")

    # Warm kernels once
    for op in ("sum", "mean", "max", "min"):
        torch.segment_reduce(x, op, lengths=lens, unsafe=True).sync()
        torch.segment_reduce(x, op, offsets=offs, unsafe=True).sync()
    jt.sync_all(True)

    # Positive control: prove _host_readback_count() increments on real CUDA .item()
    rb0 = jt.core._host_readback_count()
    _ = lens[0].item()
    assert jt.core._host_readback_count() > rb0

    # Measure warmed unsafe=True calls with full realization -> zero host readbacks
    with forbid_backend_fallbacks():
        rb_before = jt.core._host_readback_count()
        for op in ("sum", "mean", "max", "min"):
            y1 = torch.segment_reduce(x, op, lengths=lens, unsafe=True)
            y2 = torch.segment_reduce(x, op, offsets=offs, unsafe=True)
            y1.sync()
            y2.sync()
        jt.sync_all(True)
        assert jt.core._host_readback_count() == rb_before
