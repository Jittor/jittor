"""Regression tests for in-place graph and storage preservation under torch.no_grad()."""
import math

import numpy as np
import pytest
import torch

from _helpers.device_types import instantiate_device_type_tests


_UNARY_OPS = (
    "abs_",
    "exp_",
    "neg_",
    "sigmoid_",
    "sqrt_",
    "floor_",
    "ceil_",
    "round_",
    "trunc_",
    "sign_",
    "log_",
    "log2_",
    "erf_",
    "tanh_",
    "reciprocal_",
    "rsqrt_",
    "relu_",
    "absolute_",
    "erfinv_",
    "deg2rad_",
    "rad2deg_",
)

_ISSUE_UNARY_OPS = (
    "abs_",
    "exp_",
    "neg_",
    "sigmoid_",
    "sqrt_",
    "floor_",
    "ceil_",
    "round_",
    "log_",
    "erf_",
    "tanh_",
)

_SIBLING_1D_OPS = (
    "true_divide_",
    "gt_",
    "lt_",
    "ge_",
    "le_",
    "eq_",
    "ne_",
    "index_add_",
    "index_fill_",
    "scatter_",
    "scatter_add_",
    "scatter_reduce_",
    "masked_fill_",
    "index_put_acc",
    "nan_to_num_",
)

_SIBLING_2D_OPS = ("tril_", "triu_")

_GRAD_ALIAS_UNARY_OPS = (
    "abs_",
    "absolute_",
    "exp_",
    "neg_",
    "sigmoid_",
    "sqrt_",
    "log_",
    "log2_",
    "erf_",
    "erfinv_",
    "tanh_",
    "reciprocal_",
    "rsqrt_",
    "relu_",
    "deg2rad_",
    "rad2deg_",
)


def _apply_sibling_1d(y, op_name):
    dev = y.device
    if op_name == "true_divide_":
        return y.true_divide_(2.0)
    if op_name in ("gt_", "lt_", "ge_", "le_", "eq_", "ne_"):
        return getattr(y, op_name)(0.5)
    if op_name == "index_add_":
        return y.index_add_(
            0,
            torch.tensor([0], device=dev, dtype=torch.int64),
            torch.tensor([1.0], device=dev, dtype=y.dtype),
        )
    if op_name == "index_fill_":
        return y.index_fill_(
            0,
            torch.tensor([0], device=dev, dtype=torch.int64),
            1.0,
        )
    if op_name == "scatter_":
        return y.scatter_(
            0,
            torch.tensor([0], device=dev, dtype=torch.int64),
            torch.tensor([1.0], device=dev, dtype=y.dtype),
        )
    if op_name == "scatter_add_":
        return y.scatter_add_(
            0,
            torch.tensor([0], device=dev, dtype=torch.int64),
            torch.tensor([1.0], device=dev, dtype=y.dtype),
        )
    if op_name == "scatter_reduce_":
        return y.scatter_reduce_(
            0,
            torch.tensor([0], device=dev, dtype=torch.int64),
            torch.tensor([1.0], device=dev, dtype=y.dtype),
            reduce="sum",
        )
    if op_name == "masked_fill_":
        return y.masked_fill_(torch.tensor([True, False], device=dev), 1.0)
    if op_name == "index_put_acc":
        return y.index_put_(
            (torch.tensor([0], device=dev, dtype=torch.int64),),
            torch.tensor([1.0], device=dev, dtype=y.dtype),
            accumulate=True,
        )
    if op_name == "nan_to_num_":
        return torch.nan_to_num_(y)
    raise AssertionError(f"Unknown sibling op: {op_name}")


def _unary_input_values(op_name):
    if op_name in ("abs_", "absolute_"):
        return [-1.5, 0.5]
    if op_name == "erfinv_":
        return [0.25, 0.35]
    return [1.5, 0.5]


def _expected_grad_mul2(op_name, x_vals):
    out = []
    for xv in x_vals:
        yv = 2.0 * xv
        if op_name in ("abs_", "absolute_"):
            dy = 1.0 if yv > 0 else -1.0
        elif op_name == "exp_":
            dy = math.exp(yv)
        elif op_name == "neg_":
            dy = -1.0
        elif op_name == "sigmoid_":
            s = 1.0 / (1.0 + math.exp(-yv))
            dy = s * (1.0 - s)
        elif op_name == "sqrt_":
            dy = 0.5 / math.sqrt(yv)
        elif op_name == "log_":
            dy = 1.0 / yv
        elif op_name == "log2_":
            dy = 1.0 / (yv * math.log(2.0))
        elif op_name == "erf_":
            dy = (2.0 / math.sqrt(math.pi)) * math.exp(-(yv * yv))
        elif op_name == "erfinv_":
            ev = float(torch.erfinv(torch.tensor(yv)).item())
            dy = (math.sqrt(math.pi) / 2.0) * math.exp(ev * ev)
        elif op_name == "tanh_":
            t = math.tanh(yv)
            dy = 1.0 - t * t
        elif op_name == "reciprocal_":
            dy = -1.0 / (yv * yv)
        elif op_name == "rsqrt_":
            dy = -0.5 * (yv ** -1.5)
        elif op_name == "relu_":
            dy = 1.0 if yv > 0 else 0.0
        elif op_name == "deg2rad_":
            dy = math.pi / 180.0
        elif op_name == "rad2deg_":
            dy = 180.0 / math.pi
        else:
            raise AssertionError(f"Unexpected op: {op_name}")
        out.append(2.0 * dy)
    return out


class TestNoGradInplaceGraphPreservation:
    def test_no_grad_unary_inplace_preserves_nonleaf_graph(self, device):
        for op_name in _UNARY_OPS:
            vals = _unary_input_values(op_name)
            x = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
            y = x * 2.0
            v0 = y._version
            with torch.no_grad():
                r = getattr(y, op_name)()
            assert r is y, op_name
            assert y.requires_grad is True, op_name
            assert y.is_leaf is False, op_name
            assert y.grad_fn is not None, op_name
            assert type(y.grad_fn).__name__ == "MulBackward0", op_name
            assert y._version > v0, op_name

            z = y * 4.0
            z.sum().backward()
            assert x.grad is not None, op_name
            np.testing.assert_allclose(
                x.grad.detach().cpu().numpy(),
                [8.0, 8.0],
                rtol=1e-5,
                atol=1e-5,
                err_msg=op_name,
            )

    def test_no_grad_sibling_1d_inplace_preserves_nonleaf_graph(self, device):
        for op_name in _SIBLING_1D_OPS:
            x = torch.tensor([0.25, 0.35], device=device, dtype=torch.float32, requires_grad=True)
            y = x * 2.0
            v0 = y._version
            with torch.no_grad():
                r = _apply_sibling_1d(y, op_name)
            assert r is y, op_name
            assert y.requires_grad is True, op_name
            assert y.is_leaf is False, op_name
            assert y.grad_fn is not None, op_name
            assert type(y.grad_fn).__name__ == "MulBackward0", op_name
            assert y._version > v0, op_name

            z = y * 4.0
            z.sum().backward()
            assert x.grad is not None, op_name
            np.testing.assert_allclose(
                x.grad.detach().cpu().numpy(),
                [8.0, 8.0],
                rtol=1e-5,
                atol=1e-5,
                err_msg=op_name,
            )

    def test_no_grad_triangular_inplace_preserves_nonleaf_graph(self, device):
        for op_name in _SIBLING_2D_OPS:
            x = torch.tensor(
                [[0.25, 0.35], [0.45, 0.55]],
                device=device,
                dtype=torch.float32,
                requires_grad=True,
            )
            y = x * 2.0
            v0 = y._version
            with torch.no_grad():
                r = getattr(y, op_name)()
            assert r is y, op_name
            assert y.requires_grad is True, op_name
            assert y.is_leaf is False, op_name
            assert y.grad_fn is not None, op_name
            assert type(y.grad_fn).__name__ == "MulBackward0", op_name
            assert y._version > v0, op_name

            z = y * 4.0
            z.sum().backward()
            assert x.grad is not None, op_name
            np.testing.assert_allclose(
                x.grad.detach().cpu().numpy(),
                [[8.0, 8.0], [8.0, 8.0]],
                rtol=1e-5,
                atol=1e-5,
                err_msg=op_name,
            )

    def test_no_grad_inplace_triggers_saved_tensor_version_mismatch(self, device):
        for op_name in _UNARY_OPS:
            vals = [0.25, 0.35] if op_name == "erfinv_" else [0.5, 1.0]
            x = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
            y = x.sigmoid()
            with torch.no_grad():
                getattr(y, op_name)()
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                y.sum().backward()

    def test_no_grad_view_of_nonleaf_preserves_base_and_view_graph(self, device):
        for op_name in _ISSUE_UNARY_OPS:
            x = torch.tensor([1.5, 0.5], device=device, dtype=torch.float32, requires_grad=True)
            y = x * 2.0
            v = y[:1]
            v0 = y._version
            with torch.no_grad():
                r = getattr(v, op_name)()
            assert r is v, op_name
            assert v.requires_grad is True and v.is_leaf is False and v.grad_fn is not None, op_name
            assert y.requires_grad is True and y.is_leaf is False, op_name
            assert type(y.grad_fn).__name__ == "MulBackward0", op_name
            assert y._version > v0, op_name

            z = y * 4.0
            z.sum().backward()
            assert x.grad is not None, op_name
            np.testing.assert_allclose(
                x.grad.detach().cpu().numpy(),
                [8.0, 8.0],
                rtol=1e-5,
                atol=1e-5,
                err_msg=op_name,
            )

    def test_no_grad_leaf_frozen_and_leaf_view_boundaries(self, device):
        for op_name in _ISSUE_UNARY_OPS:
            p = torch.tensor([1.5, 0.5], device=device, dtype=torch.float32, requires_grad=True)
            v0 = p._version
            with torch.no_grad():
                r = getattr(p, op_name)()
            assert r is p, op_name
            assert p.requires_grad is True and p.is_leaf is True and p.grad_fn is None, op_name
            assert p._version > v0, op_name
            (p * 4.0).sum().backward()
            np.testing.assert_allclose(
                p.grad.detach().cpu().numpy(),
                [4.0, 4.0],
                rtol=1e-5,
                atol=1e-5,
                err_msg=op_name,
            )

            frozen = torch.tensor([1.5, 0.5], device=device, dtype=torch.float32, requires_grad=False)
            with torch.no_grad():
                rf = getattr(frozen, op_name)()
            assert rf is frozen, op_name
            assert frozen.requires_grad is False and frozen.is_leaf is True and frozen.grad_fn is None, op_name

            p2 = torch.tensor([1.5, 0.5], device=device, dtype=torch.float32, requires_grad=True)
            view = p2[:1]
            pv0 = p2._version
            with torch.no_grad():
                rv = getattr(view, op_name)()
            assert rv is view, op_name
            assert p2.requires_grad is True and p2.is_leaf is True and p2.grad_fn is None, op_name
            assert view.requires_grad is True and view.is_leaf is False and view.grad_fn is not None, op_name
            assert p2._version > pv0, op_name

    def test_grad_mode_nonleaf_preserves_detached_alias_and_backward(self, device):
        for op_name in _GRAD_ALIAS_UNARY_OPS:
            vals = _unary_input_values(op_name)
            x = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
            y = x * 2.0
            alias = y.detach()
            r = getattr(y, op_name)()
            assert r is y, op_name
            np.testing.assert_allclose(
                alias.detach().cpu().numpy(),
                r.detach().cpu().numpy(),
                rtol=1e-5,
                atol=1e-5,
                err_msg=op_name,
            )
            r.sum().backward()
            assert x.grad is not None, op_name
            expected = _expected_grad_mul2(op_name, vals)
            np.testing.assert_allclose(
                x.grad.detach().cpu().numpy(),
                expected,
                rtol=1e-4,
                atol=1e-4,
                err_msg=op_name,
            )

    def test_grad_mode_leaf_and_leaf_view_still_rejected(self, device):
        for op_name in _UNARY_OPS:
            vals = _unary_input_values(op_name)
            x = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
            with pytest.raises(RuntimeError, match="leaf Variable"):
                getattr(x, op_name)()
            v = x[:1]
            with pytest.raises(RuntimeError, match="view of a leaf Variable"):
                getattr(v, op_name)()

    def test_grad_mode_materialized_and_aliased_nonleaf_keeps_real_grad_fn(self, device):
        cases = (
            ("floor_", "FloorBackward0", [0.0, 0.0, 0.0]),
            ("ceil_", "CeilBackward0", [0.0, 0.0, 0.0]),
            ("round_", "RoundBackward0", [0.0, 0.0, 0.0]),
            ("trunc_", "TruncBackward0", [0.0, 0.0, 0.0]),
            ("sign_", "SignBackward0", [0.0, 0.0, 0.0]),
            ("abs_", "AbsBackward0", [-2.0, 2.0, 2.0]),
            ("exp_", "ExpBackward0", [2.0 * math.exp(-4.75), 2.0 * math.exp(1.0), 2.0 * math.exp(3.25)]),
        )
        for op_name, expected_grad_fn, expected_grad in cases:
            # Materialized without alias (`data_ptr()` called before in-place op).
            x = torch.tensor([-2.375, 0.5, 1.625], device=device, dtype=torch.float32, requires_grad=True)
            y = x * 2.0
            _ = y.data_ptr()
            r = getattr(y, op_name)()
            assert r is y, op_name
            assert y.grad_fn is not None, op_name
            assert type(y.grad_fn).__name__ == expected_grad_fn, (
                f"{op_name} (materialized): got {type(y.grad_fn).__name__}, expected {expected_grad_fn}"
            )
            y.sum().backward()
            assert x.grad is not None, op_name
            np.testing.assert_allclose(
                x.grad.detach().cpu().numpy(),
                expected_grad,
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"{op_name} (materialized)",
            )

            # Live detached alias (`detach()` called before in-place op).
            x2 = torch.tensor([-2.375, 0.5, 1.625], device=device, dtype=torch.float32, requires_grad=True)
            y2 = x2 * 2.0
            alias = y2.detach()
            r2 = getattr(y2, op_name)()
            assert r2 is y2, op_name
            assert y2.grad_fn is not None, op_name
            assert type(y2.grad_fn).__name__ == expected_grad_fn, (
                f"{op_name} (aliased): got {type(y2.grad_fn).__name__}, expected {expected_grad_fn}"
            )
            np.testing.assert_allclose(
                alias.detach().cpu().numpy(),
                y2.detach().cpu().numpy(),
                rtol=1e-5,
                atol=1e-5,
                err_msg=f"{op_name} (alias values)",
            )
            y2.sum().backward()
            assert x2.grad is not None, op_name
            np.testing.assert_allclose(
                x2.grad.detach().cpu().numpy(),
                expected_grad,
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"{op_name} (aliased)",
            )

    def test_triangular_inplace_overlapping_views(self, device):
        for op_name, diag, expected in (
            ("tril_", 0, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            ("triu_", 0, [[0.0, 0.0, 3.0], [0.0, 0.0, 3.0], [0.0, 0.0, 3.0]]),
            ("tril_", 1, [[1.0, 2.0, 0.0], [1.0, 2.0, 0.0], [1.0, 2.0, 0.0]]),
            ("triu_", 1, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            ("tril_", 5, [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]),
        ):
            base = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=torch.float32)
            view = base.expand(3, 3)
            out = getattr(view, op_name)(diag)
            assert out is view
            np.testing.assert_allclose(view.detach().cpu().numpy(), expected, rtol=1e-5, atol=1e-5)

        for op_name in ("tril_", "triu_"):
            base = torch.arange(6.0, device=device, dtype=torch.float32)
            view = base.as_strided((3, 3), (1, 1))
            out = getattr(view, op_name)()
            assert out is view
            np.testing.assert_allclose(
                view.detach().cpu().numpy(),
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 4.0]],
                rtol=1e-5,
                atol=1e-5,
            )

        # Leaf overlapping view rejected in grad mode.
        x_leaf = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=torch.float32, requires_grad=True)
        with pytest.raises(RuntimeError, match="view.*leaf"):
            x_leaf.expand(3, 3).tril_()

        # Non-leaf overlapping view rejected in grad mode with single memory location error.
        x_nl = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=torch.float32, requires_grad=True)
        with pytest.raises(RuntimeError, match="single memory location"):
            (x_nl * 2.0).expand(3, 3).tril_().sum().backward()

        # Non-leaf overlapping view under no_grad preserves base graph.
        x_ng = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=torch.float32, requires_grad=True)
        y_ng = x_ng * 2.0
        v_ng = y_ng.expand(3, 3)
        with torch.no_grad():
            r_ng = v_ng.tril_()
        assert r_ng is v_ng
        assert y_ng.requires_grad is True and y_ng.is_leaf is False
        assert type(y_ng.grad_fn).__name__ == "MulBackward0"
        np.testing.assert_allclose(
            v_ng.detach().cpu().numpy(),
            [[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            rtol=1e-5,
            atol=1e-5,
        )
        (y_ng * 4.0).sum().backward()
        np.testing.assert_allclose(x_ng.grad.detach().cpu().numpy(), [8.0, 8.0, 8.0], rtol=1e-5, atol=1e-5)

    def test_scatter_reduce_inplace_preserves_pre_mutation_self_for_src_grad(self, device):
        idx = torch.tensor([0, 2], device=device, dtype=torch.int64)
        for reduce_name, expected_out, expected_grad in (
            ("prod", [10.0, 3.0, 4.0], [2.0, 4.0]),
            ("amax", [5.0, 3.0, 4.0], [1.0, 0.0]),
            ("amin", [2.0, 3.0, 1.0], [0.0, 1.0]),
        ):
            base = torch.tensor([2.0, 3.0, 4.0], device=device, dtype=torch.float32)
            alias = base.detach()
            _ = base.data_ptr()
            src = torch.tensor([5.0, 1.0], device=device, dtype=torch.float32, requires_grad=True)
            out = base.scatter_reduce_(0, idx, src, reduce=reduce_name, include_self=True)
            assert out is base
            assert base.requires_grad is True
            np.testing.assert_allclose(base.detach().cpu().numpy(), expected_out, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(alias.detach().cpu().numpy(), expected_out, rtol=1e-5, atol=1e-5)
            base.sum().backward()
            assert src.grad is not None, reduce_name
            np.testing.assert_allclose(
                src.grad.detach().cpu().numpy(),
                expected_grad,
                rtol=1e-5,
                atol=1e-5,
                err_msg=reduce_name,
            )

    def test_lazy_unaliased_non_grad_inplace_stays_lazy_without_sync(self, device):
        if not hasattr(torch, "_torch_compat_install_context"):
            return
        import jittor as jt

        q = torch.ones((2, 4, 8), device=device, dtype=torch.float32)
        k = torch.ones((2, 4, 8), device=device, dtype=torch.float32)
        mask = torch.zeros((2, 4, 4), device=device, dtype=torch.bool)
        a = torch.ones((4,), device=device, dtype=torch.float32)
        b = torch.full((4,), -3.0, device=device, dtype=torch.float32)
        sync_calls = []
        orig_sync = jt.Var.sync

        def _counting_sync(self_var, *args, **kwargs):
            sync_calls.append(int(self_var.id))
            return orig_sync(self_var, *args, **kwargs)

        jt.Var.sync = _counting_sync
        try:
            with torch.no_grad():
                scores = q @ k.mT
                scores.masked_fill_(mask, -1e9)
                tri = torch.ones((4, 4), device=device, dtype=torch.float32)
                tri.triu_(1)
                h = a + b
                h.abs_()
                assert len(sync_calls) == 0, f"Unexpected Var.sync calls: {sync_calls}"
                assert scores._mem_ptr_now == 0
                assert tri._mem_ptr_now == 0
                assert h._mem_ptr_now == 0
        finally:
            jt.Var.sync = orig_sync

        np.testing.assert_allclose(scores.cpu().numpy(), np.full((2, 4, 4), 8.0), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(tri.cpu().numpy(), np.triu(np.ones((4, 4)), 1), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(h.cpu().numpy(), np.full((4,), 2.0), rtol=1e-5, atol=1e-5)


def test_meta_no_grad_inplace_preserves_nonleaf_graph():
    for op_name in _ISSUE_UNARY_OPS:
        x = torch.empty((2,), device="meta", dtype=torch.float32, requires_grad=True)
        y = x * 2.0
        with torch.no_grad():
            r = getattr(y, op_name)()
        assert r is y, op_name
        assert y.requires_grad is True, op_name
        assert y.is_leaf is False, op_name
        assert y.grad_fn is not None, op_name
        assert type(y.grad_fn).__name__ == "MulBackward0", op_name


def test_shape_absolute_helper_preserves_nonleaf_graph():
    try:
        from jittor.compat.torch.installers.tensor.shape_api import _shape_absolute_
    except ImportError:
        pytest.skip("Jittor compat helper only")
    x = torch.tensor([-1.5, 0.5], dtype=torch.float32, requires_grad=True)
    y = x * 2.0
    with torch.no_grad():
        r = _shape_absolute_(y)
    assert r is y
    assert y.requires_grad is True and y.is_leaf is False
    assert type(y.grad_fn).__name__ == "MulBackward0"
    (y * 4.0).sum().backward()
    np.testing.assert_allclose(x.grad.detach().cpu().numpy(), [8.0, 8.0], rtol=1e-5, atol=1e-5)


instantiate_device_type_tests(TestNoGradInplaceGraphPreservation, globals())
