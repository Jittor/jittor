"""Regression tests for F.relu(inplace=True) and torch.ops.aten view/reshape."""
import inspect
import numpy as np
import pytest
import torch
import torch.nn.functional as F


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


class _CountBool:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __bool__(self):
        self.calls += 1
        return self.value


class _BoomBool:
    def __bool__(self):
        raise RuntimeError("boom-inplace")


def test_f_relu_signature_matches_pytorch():
    params = list(inspect.signature(F.relu).parameters)
    assert params == ["input", "inplace"]
    x = torch.tensor([-1.0, 2.0])
    np.testing.assert_allclose(F.relu(input=x).numpy(), [0.0, 2.0], atol=0)


@pytest.mark.parametrize("device", _devices())
def test_f_relu_inplace_mutates_buffer_and_supports_relu2_pattern(device):
    x = torch.tensor([[-2.0, 0.5, 3.0], [-0.25, 0.0, 1.5]], dtype=torch.float32, device=device)
    alias = x.view_as(x)
    ptr_before = x.data_ptr()
    ret = F.relu(x, inplace=True)
    assert ret is x
    assert x.data_ptr() == ptr_before
    expected_relu = np.array([[0.0, 0.5, 3.0], [0.0, 0.0, 1.5]], dtype=np.float32)
    np.testing.assert_allclose(x.cpu().numpy(), expected_relu, atol=0)
    np.testing.assert_allclose(alias.cpu().numpy(), expected_relu, atol=0)

    # Downstream discarded-return pattern (e.g. vLLM ReLU2): F.relu(inp, inplace=True); inp.square()
    inp = torch.tensor([[-3.0, 2.0, -0.5, 4.0]], dtype=torch.float32, device=device)
    F.relu(inp, inplace=True)
    out = torch.square(inp)
    np.testing.assert_allclose(out.cpu().numpy(), [[0.0, 4.0, 0.0, 16.0]], rtol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_f_relu_inplace_autograd_leaf_guards_and_bool_eval(device):
    # Trainable leaf rejected
    leaf = torch.tensor([-1.0, 2.0], device=device, requires_grad=True)
    with pytest.raises(RuntimeError, match="leaf"):
        F.relu(leaf, inplace=True)

    # View of trainable leaf rejected
    leaf2 = torch.tensor([-1.0, 2.0, -3.0, 4.0], device=device, requires_grad=True)
    with pytest.raises(RuntimeError, match="leaf"):
        F.relu(leaf2[:2], inplace=True)

    # Non-leaf trainable mutates in place and preserves exact gradients
    x = torch.tensor([-2.0, 0.0, 3.0], device=device, requires_grad=True)
    z = x * 1.0
    alias = z.view_as(z)
    y = F.relu(z, inplace=True)
    assert y is z
    np.testing.assert_allclose(alias.detach().cpu().numpy(), [0.0, 0.0, 3.0], atol=0)
    y.sum().backward()
    np.testing.assert_allclose(x.grad.cpu().numpy(), [0.0, 0.0, 1.0], atol=0)

    # Custom __bool__ evaluated exactly once; raising __bool__ propagates
    for flag in (False, True):
        cb = _CountBool(flag)
        t = torch.tensor([-1.0, 2.0], device=device)
        out = F.relu(t, inplace=cb)
        assert cb.calls == 1
        assert (out is t) is flag
        expected = [0.0, 2.0] if flag else [-1.0, 2.0]
        np.testing.assert_allclose(t.cpu().numpy(), expected, atol=0)

    with pytest.raises(RuntimeError, match="boom-inplace"):
        F.relu(torch.tensor([-1.0, 2.0], device=device), inplace=_BoomBool())
    with pytest.raises(RuntimeError, match="boom-inplace"):
        F.relu("not-a-tensor", inplace=_BoomBool())
    with pytest.raises(TypeError):
        F.relu("not-a-tensor", inplace=True)


@pytest.mark.parametrize("device", _devices())
def test_aten_reshape_view_and_unsafe_view_args_kwargs_and_contiguity(device):
    x = torch.arange(6, dtype=torch.float32, device=device)
    np.testing.assert_array_equal(
        torch.ops.aten.reshape.default(x, [2, 3]).cpu().numpy(),
        np.arange(6, dtype=np.float32).reshape(2, 3),
    )
    np.testing.assert_array_equal(
        torch.ops.aten.reshape.default(x, shape=(3, 2)).cpu().numpy(),
        np.arange(6, dtype=np.float32).reshape(3, 2),
    )
    np.testing.assert_array_equal(
        torch.ops.aten.reshape.default(self=x, shape=[2, -1]).cpu().numpy(),
        np.arange(6, dtype=np.float32).reshape(2, 3),
    )
    np.testing.assert_array_equal(
        torch.ops.aten.reshape(self=x, shape=[3, 2]).cpu().numpy(),
        np.arange(6, dtype=np.float32).reshape(3, 2),
    )
    np.testing.assert_array_equal(
        torch.ops.aten.view.default(x, size=[2, 3]).cpu().numpy(),
        np.arange(6, dtype=np.float32).reshape(2, 3),
    )
    np.testing.assert_array_equal(
        torch.ops.aten._unsafe_view.default(self=x, size=(3, 2)).cpu().numpy(),
        np.arange(6, dtype=np.float32).reshape(3, 2),
    )

    # Python bool accepted (matching PyTorch [True, 6] -> (1, 6)); SymInt / numpy int / 1-element int tensors accepted
    assert tuple(torch.ops.aten.reshape.default(x, [True, 6]).shape) == (1, 6)
    dim_np = np.int64(2)
    dim_t = torch.tensor(3, dtype=torch.int64)
    r_sym = torch.ops.aten.reshape.default(x, [dim_np, dim_t])
    assert tuple(r_sym.shape) == (2, 3)
    assert tuple(torch.ops.aten.reshape.default(x, [torch.tensor([2]), 3]).shape) == (2, 3)
    assert tuple(torch.ops.aten.view.default(x, [torch.tensor([[2]]), 3]).shape) == (2, 3)

    scalar = torch.ops.aten.reshape.default(torch.tensor([42.0], device=device), ())
    assert tuple(scalar.shape) == ()
    assert float(scalar.cpu().item()) == 42.0

    # Non-contiguous transpose: reshape succeeds, view / _unsafe_view reject
    transposed = x.reshape(2, 3).t()
    reshaped = torch.ops.aten.reshape.default(transposed, [6])
    np.testing.assert_array_equal(
        reshaped.cpu().numpy(), np.array([0, 3, 1, 4, 2, 5], dtype=np.float32)
    )
    with pytest.raises(RuntimeError):
        torch.ops.aten.view.default(transposed, [6])
    with pytest.raises(RuntimeError):
        torch.ops.aten._unsafe_view.default(transposed, [6])

    # _unsafe_view on a trainable leaf shares storage with _is_view() == False
    leaf = torch.arange(6, dtype=torch.float32, device=device, requires_grad=True)
    uv = torch.ops.aten._unsafe_view.default(leaf, [2, 3])
    assert not uv._is_view()
    assert not uv.is_leaf
    assert uv._base is None
    assert uv.data_ptr() == leaf.data_ptr()
    uv.add_(1.0)
    assert uv.data_ptr() == leaf.data_ptr()
    np.testing.assert_allclose(leaf.detach().cpu().numpy(), np.arange(1, 7, dtype=np.float32))
    uv.add_(2.0)
    np.testing.assert_allclose(leaf.detach().cpu().numpy(), np.arange(3, 9, dtype=np.float32))
    uv.sum().backward()
    np.testing.assert_allclose(leaf.grad.cpu().numpy(), np.ones(6, dtype=np.float32))

    # _unsafe_view on a non-leaf with mul_, direct copy_, setitem, strided slice, and frozen->grad
    x2 = torch.arange(6, dtype=torch.float32, device=device, requires_grad=True)
    y2 = x2 * 2.0
    uv2 = torch.ops.aten._unsafe_view.default(y2, [2, 3])
    uv2.mul_(3.0)
    np.testing.assert_allclose(y2.detach().cpu().numpy(), np.arange(6, dtype=np.float32) * 6.0)
    uv2.sum().backward()
    np.testing.assert_allclose(x2.grad.cpu().numpy(), np.full(6, 6.0, dtype=np.float32))

    leaf_copy = torch.arange(6, dtype=torch.float32, device=device, requires_grad=True)
    uv_copy = torch.ops.aten._unsafe_view.default(leaf_copy, [2, 3])
    src_copy = torch.full((2, 3), 5.0, dtype=torch.float32, device=device, requires_grad=True)
    uv_copy.copy_(src_copy)
    np.testing.assert_allclose(leaf_copy.detach().cpu().numpy(), np.full(6, 5.0, dtype=np.float32))
    uv_copy.sum().backward()
    np.testing.assert_allclose(leaf_copy.grad.cpu().numpy(), np.zeros(6, dtype=np.float32))
    np.testing.assert_allclose(src_copy.grad.cpu().numpy(), np.ones((2, 3), dtype=np.float32))

    leaf_si = torch.arange(6, dtype=torch.float32, device=device, requires_grad=True)
    uv_si = torch.ops.aten._unsafe_view.default(leaf_si, [2, 3])
    uv_si[0] = 9.0
    np.testing.assert_allclose(
        leaf_si.detach().cpu().numpy(), np.array([9, 9, 9, 3, 4, 5], dtype=np.float32)
    )
    uv_si.sum().backward()
    np.testing.assert_allclose(
        leaf_si.grad.cpu().numpy(), np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    )

    base_s = torch.arange(12, dtype=torch.float32, device=device, requires_grad=True)
    uv_s = torch.ops.aten._unsafe_view.default(base_s.reshape(3, 4)[:, :2], [3, 1, 2])
    uv_s.add_(10.0)
    np.testing.assert_allclose(
        base_s.detach().cpu().numpy(),
        np.array([10, 11, 2, 3, 14, 15, 6, 7, 18, 19, 10, 11], dtype=np.float32),
    )
    uv_s.sum().backward()
    np.testing.assert_allclose(
        base_s.grad.cpu().numpy(),
        np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0], dtype=np.float32),
    )

    leaf_ng = torch.arange(6, dtype=torch.float32, device=device)
    uv_ng = torch.ops.aten._unsafe_view.default(leaf_ng, [2, 3])
    g_rhs = torch.ones((2, 3), dtype=torch.float32, device=device, requires_grad=True)
    uv_ng.add_(g_rhs)
    assert uv_ng.requires_grad
    np.testing.assert_allclose(leaf_ng.detach().cpu().numpy(), np.arange(1, 7, dtype=np.float32))
    uv_ng.sum().backward()
    np.testing.assert_allclose(g_rhs.grad.cpu().numpy(), np.ones((2, 3), dtype=np.float32))

    # Version isolation: mutating uv must NOT bump owner's version (saved owner backward stays valid),
    # while mutating uv DOES bump uv's version (saved uv backward raises RuntimeError).
    x_exp = torch.zeros(2, dtype=torch.float32, device=device, requires_grad=True)
    y_exp = x_exp.exp()
    uv_exp = torch.ops.aten._unsafe_view.default(y_exp, [1, 2])
    uv_exp.add_(1.0)
    assert y_exp._version == 0
    assert uv_exp._version == 1
    uv_exp.sum().backward()
    np.testing.assert_allclose(x_exp.grad.cpu().numpy(), [2.0, 2.0])

    x_sv = torch.ones(2, dtype=torch.float32, device=device, requires_grad=True)
    uv_sv = torch.ops.aten._unsafe_view.default(x_sv, [1, 2])
    z_sv = uv_sv * uv_sv
    uv_sv.add_(1.0)
    assert x_sv._version == 0
    assert uv_sv._version == 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        z_sv.sum().backward()

    # Detached alias and ordinary view of uv stay version-coherent with uv
    # across differentiable writes, while remaining isolated from the owner.
    x_det = torch.ones(2, dtype=torch.float32, device=device, requires_grad=True)
    uv_det = torch.ops.aten._unsafe_view.default(x_det, [1, 2])
    v_det = uv_det.view(2)
    d_det = uv_det.detach()
    uv_det.add_(1.0)
    z_det = uv_det * uv_det
    z_v = v_det * v_det
    d_det.add_(1.0)
    assert x_det._version == 0
    assert uv_det._version == 2
    assert v_det._version == 2
    assert d_det._version == 2
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        z_det.sum().backward()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        z_v.sum().backward()

    # Valid zero-element shape inferences
    z0 = torch.empty(0, dtype=torch.float32, device=device)
    for op in (torch.ops.aten.reshape.default, torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default):
        assert tuple(op(z0, [2, -1]).shape) == (2, 0)
        assert tuple(op(z0, [-1]).shape) == (0,)
        assert tuple(op(z0, [0, 0]).shape) == (0, 0)

    # Iterable shape arguments: bytes, bytearray, and multi-dim tensors whose
    # elements are single-element integral tensors match PyTorch ATen acceptance.
    for shape_arg in (bytes([2, 3]), bytearray([2, 3]), torch.tensor([[2], [3]])):
        for op in (
            torch.ops.aten.reshape.default,
            torch.ops.aten.view.default,
            torch.ops.aten._unsafe_view.default,
        ):
            assert tuple(op(x, shape_arg).shape) == (2, 3)

    # Schema / shape / element validation errors match PyTorch RuntimeError
    for bad in (
        lambda: torch.ops.aten.reshape.default(7, [1]),
        lambda: torch.ops.aten.reshape.default(self=7, shape=[1]),
        lambda: torch.ops.aten.reshape.default(x, [2, 3], shape=[2, 3]),
        lambda: torch.ops.aten.reshape.default(x, size=[2, 3]),
        lambda: torch.ops.aten.view.default(x, shape=[2, 3]),
        lambda: torch.ops.aten.reshape.default(x, [torch.tensor(True), 6]),
        lambda: torch.ops.aten.reshape.default(x, [torch.tensor(2.0), 3]),
        lambda: torch.ops.aten.reshape.default(x, [torch.tensor([2, 3]), 1]),
        lambda: torch.ops.aten.reshape.default(x, torch.tensor(6)),
        lambda: torch.ops.aten.reshape.default(x, torch.tensor([[2, 3]])),
        lambda: torch.ops.aten.reshape.default(x, 6),
        lambda: torch.ops.aten.reshape.default(x, "23"),
        lambda: torch.ops.aten.reshape.default(x),
        lambda: torch.ops.aten.reshape.default(x, [-2, 3]),
        lambda: torch.ops.aten.view.default(x, [-2, 3]),
        lambda: torch.ops.aten._unsafe_view.default(x, [-2, 3]),
        lambda: torch.ops.aten.reshape.default(x, [-1, -1]),
        lambda: torch.ops.aten._unsafe_view.default(x, [4, -1]),
        lambda: torch.ops.aten.reshape.default(z0, [0, -1]),
        lambda: torch.ops.aten.view.default(z0, [0, -1]),
        lambda: torch.ops.aten._unsafe_view.default(z0, [0, -1]),
        lambda: torch.ops.aten._unsafe_view.default(z0, []),
    ):
        with pytest.raises(RuntimeError):
            bad()


def test_aten_unsafe_view_meta_differentiable_inplace():
    for op_name in ("copy_", "add_"):
        x = torch.empty(2, device="meta")
        uv = torch.ops.aten._unsafe_view.default(x, [1, 2])
        g = torch.ones_like(uv, requires_grad=True)
        getattr(uv, op_name)(g)
        assert uv.requires_grad
        assert uv.is_meta
        uv.sum().backward()
        assert g.grad is not None and g.grad.is_meta and tuple(g.grad.shape) == (1, 2)

    for op_name in ("copy_", "add_"):
        x = torch.empty(2, device="meta", requires_grad=True)
        uv = torch.ops.aten._unsafe_view.default(x, [1, 2])
        g = torch.ones_like(uv, requires_grad=True)
        getattr(uv, op_name)(g)
        uv.sum().backward()
        assert x.grad is not None and x.grad.is_meta and tuple(x.grad.shape) == (2,)
        assert g.grad is not None and g.grad.is_meta and tuple(g.grad.shape) == (1, 2)

    # Non-contiguous upstream meta gradient reshapes cleanly back to input shape
    x_nc = torch.empty(6, device="meta", requires_grad=True)
    uv_nc = torch.ops.aten._unsafe_view.default(x_nc, [2, 3])
    grad_nc = torch.autograd.grad(uv_nc, x_nc, torch.empty(3, 2, device="meta").t())[0]
    assert grad_nc.is_meta and tuple(grad_nc.shape) == (6,)

    # Meta version coherence: detached alias and ordinary view stay on uv's
    # version counter across differentiable copy_ / add_ (both trainable and
    # frozen->grad), while keeping the original owner isolated.
    for req_grad in (True, False):
        for op_name in ("copy_", "add_"):
            x_m = torch.empty(2, device="meta", requires_grad=req_grad)
            uv_m = torch.ops.aten._unsafe_view.default(x_m, [1, 2])
            v_m = uv_m.view(2)
            d_m = uv_m.detach()
            g_m = torch.ones_like(uv_m, requires_grad=True)
            getattr(uv_m, op_name)(g_m)
            assert uv_m.requires_grad and v_m.requires_grad
            z_uv = uv_m * uv_m
            z_view = v_m * v_m
            d_m.add_(1.0)
            assert x_m._version == 0
            assert uv_m._version == 2
            assert v_m._version == 2
            assert d_m._version == 2
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                z_uv.sum().backward()
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                z_view.sum().backward()

    # Cross-device real -> meta differentiable copy_ preserves autograd and view/detach version coherence
    for req_grad in (True, False):
        x_cm = torch.empty(2, device="meta", requires_grad=req_grad)
        uv_cm = torch.ops.aten._unsafe_view.default(x_cm, [1, 2])
        v_cm = uv_cm.view(2)
        d_cm = uv_cm.detach()
        g_cpu = torch.ones((1, 2), requires_grad=True)
        uv_cm.copy_(g_cpu)
        assert uv_cm.is_meta and uv_cm.requires_grad and v_cm.requires_grad
        assert x_cm._version == 0
        assert uv_cm._version == 1 and v_cm._version == 1 and d_cm._version == 1
        z_cm = v_cm * v_cm
        d_cm.add_(1.0)
        assert uv_cm._version == 2 and v_cm._version == 2
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            z_cm.sum().backward()

    # Non-contiguous and offset meta targets preserve strides and storage_offset across copy_ / add_
    x_tr = torch.empty((2, 3), device="meta", requires_grad=True)
    uv_tr = torch.ops.aten._unsafe_view.default(x_tr.t(), [3, 2])
    assert uv_tr.stride() == (1, 3) and not uv_tr.is_contiguous()
    g_tr = torch.empty((3, 2), device="meta", requires_grad=True)
    uv_tr.copy_(g_tr)
    assert uv_tr.stride() == (1, 3) and not uv_tr.is_contiguous()
    with pytest.raises(RuntimeError):
        uv_tr.view(-1)
    uv_tr.add_(g_tr)
    assert uv_tr.stride() == (1, 3) and not uv_tr.is_contiguous()
    uv_tr.sum().backward()
    assert x_tr.grad is not None and x_tr.grad.is_meta and tuple(x_tr.grad.shape) == (2, 3)
    assert g_tr.grad is not None and g_tr.grad.is_meta and tuple(g_tr.grad.shape) == (3, 2)

    x_off = torch.empty(8, device="meta", requires_grad=True)
    uv_off = torch.ops.aten._unsafe_view.default(x_off[2:8], [2, 3])
    assert uv_off.storage_offset() == 2 and uv_off.stride() == (3, 1)
    g_off = torch.empty((2, 3), device="meta", requires_grad=True)
    uv_off.copy_(g_off)
    assert uv_off.storage_offset() == 2 and uv_off.stride() == (3, 1)
    uv_off.add_(g_off)
    assert uv_off.storage_offset() == 2 and uv_off.stride() == (3, 1)


@pytest.mark.parametrize("device", _devices())
def test_aten_unsafe_view_inference_unary_inplace_and_capture_rejection(device):
    import jittor as jt

    # P1-1: Ordinary unary inplace ops under inference must preserve storage aliasing
    # on _unsafe_view while keeping independent version counters.
    with torch.no_grad():
        for op_name, init_vals, expected in (
            ("neg_", [2.0, -4.0], [-2.0, 4.0]),
            ("exp_", [0.0, 1.0], [1.0, float(np.e)]),
            ("sqrt_", [4.0, 9.0], [2.0, 3.0]),
            ("sigmoid_", [0.0, 0.0], [0.5, 0.5]),
        ):
            owner = torch.tensor(init_vals, dtype=torch.float32, device=device)
            ptr_before = owner.data_ptr()
            v = torch.ops.aten._unsafe_view.default(owner, [1, 2])
            assert v.data_ptr() == ptr_before
            assert owner._version == 0 and v._version == 0
            ret = getattr(v, op_name)()
            assert ret is v
            assert v.data_ptr() == ptr_before
            assert owner.data_ptr() == ptr_before
            assert owner._version == 0
            assert v._version == 1
            np.testing.assert_allclose(owner.cpu().numpy(), expected, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(v.cpu().numpy().reshape(-1), expected, rtol=1e-6, atol=1e-6)

    # P1-2: Explicit capture rejection prevents silent version-token divergence.
    x_cap = torch.arange(4, dtype=torch.float32, device=device)
    with jt.flag_scope(keep_graph=1):
        with pytest.raises(RuntimeError, match="capture"):
            torch.ops.aten._unsafe_view.default(x_cap, [2, 2])
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="capture"):
                torch.ops.aten._unsafe_view.default(x_cap, [2, 2])


@pytest.mark.parametrize("device", _devices())
def test_f_relu_inplace_materialized_nonleaf_preserves_detached_alias(device):
    # P1-3: Differentiable F.relu(inplace=True) on a materialized non-leaf must
    # write in place so previously detached storage aliases stay synchronized.
    x = torch.tensor([-2.0, 3.0], dtype=torch.float32, device=device, requires_grad=True)
    y = x * 1.0
    y.sync()
    alias = y.detach()
    ptr_before = y.data_ptr()
    assert alias.data_ptr() == ptr_before

    ret = F.relu(y, inplace=True)
    assert ret is y
    assert y.data_ptr() == ptr_before
    assert alias.data_ptr() == ptr_before
    np.testing.assert_allclose(alias.cpu().tolist(), [0.0, 3.0], atol=0)
    np.testing.assert_allclose(y.detach().cpu().tolist(), [0.0, 3.0], atol=0)

    y.sum().backward()
    np.testing.assert_allclose(x.grad.cpu().numpy(), [0.0, 1.0], atol=0)

    # Subsequent mutation through alias stays visible in y and coherent on version counter.
    alias.add_(5.0)
    np.testing.assert_allclose(y.detach().cpu().tolist(), [5.0, 8.0], atol=0)
    assert y._version == alias._version

    # Earlier saved-tensor consumers still catch the version bump after F.relu(inplace=True).
    x2 = torch.tensor([-2.0, 3.0], dtype=torch.float32, device=device, requires_grad=True)
    y2 = x2 * 1.0
    y2.sync()
    alias2 = y2.detach()
    F.relu(y2, inplace=True)
    z2 = y2 * y2
    alias2.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        z2.sum().backward()


@pytest.mark.parametrize("device", _devices())
def test_aten_view_dtype_overload_and_overloads_list(device):
    # P2-6: ATen overload identity routes aten.view.dtype to dtype reinterpretation.
    assert "dtype" in torch.ops.aten.view.overloads()
    x = torch.tensor([1.0, -2.0], dtype=torch.float32, device=device)
    reinterpreted = torch.ops.aten.view.dtype(x, torch.int32)
    expected_bits = np.array([1.0, -2.0], dtype=np.float32).view(np.int32)
    np.testing.assert_array_equal(reinterpreted.cpu().numpy(), expected_bits)

    reinterpreted_kw = torch.ops.aten.view.dtype(self=x, dtype=torch.int32)
    np.testing.assert_array_equal(reinterpreted_kw.cpu().numpy(), expected_bits)

    with pytest.raises(RuntimeError):
        torch.ops.aten.view.dtype(x, [2])
    with pytest.raises(RuntimeError):
        torch.ops.aten.view.default(x, torch.int32)

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("via_alias", [False, True])
def test_f_relu_inplace_saved_output_mutation_guard(device, materialize, via_alias):
    """P1-2: Mutating committed ReLU output (directly or via detached alias) must raise in backward."""
    x = torch.tensor([-2.0, 3.0], requires_grad=True, device=device)
    y = x * 1.0
    if materialize:
        y.sync()
    alias = y.detach() if via_alias else y
    ret = F.relu(y, inplace=True)
    assert ret is y
    alias.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(y.sum(), x)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_f_relu_double_backward_without_materialize_grads(device, materialize, inplace):
    """P1-3: ReLU preserves a differentiable zero edge for default create_graph=True double backward."""
    x = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True, device=device)
    z = x * 1.0
    if materialize:
        z.sync()
    y = F.relu(z, inplace=inplace)
    (g1,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    np.testing.assert_allclose(g1.detach().cpu().numpy(), [0.0, 0.0, 1.0], atol=0)
    (g2,) = torch.autograd.grad(g1.sum(), x)
    np.testing.assert_allclose(g2.cpu().numpy(), [0.0, 0.0, 0.0], atol=0)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("inplace", [False, True])
def test_f_relu_preserves_nan_signed_zero_and_infinities(device, dtype, inplace):
    """P1-4: ReLU preserves NaN and -0.0 in forward and passes incoming grad at NaN in backward."""
    vals = [float("nan"), float("-inf"), -2.0, -0.0, 0.0, 2.0, float("inf")]
    go = torch.tensor([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=dtype, device=device)

    # Inference (no_grad) forward check
    with torch.no_grad():
        x_inf = torch.tensor(vals, dtype=dtype, device=device)
        y_inf = F.relu(x_inf.clone(), inplace=inplace)
        y_np = y_inf.float().cpu().numpy()
        assert np.isnan(y_np[0])
        np.testing.assert_allclose(y_np[1:], [0.0, 0.0, 0.0, 0.0, 2.0, float("inf")], atol=0)
        assert bool(np.signbit(y_np[3])) is True

    # Trainable forward + backward check
    x = torch.tensor(vals, dtype=dtype, device=device, requires_grad=True)
    z = x * 1.0
    y = F.relu(z, inplace=inplace)
    y_np = y.detach().float().cpu().numpy()
    assert np.isnan(y_np[0])
    np.testing.assert_allclose(y_np[1:], [0.0, 0.0, 0.0, 0.0, 2.0, float("inf")], atol=0)
    (g,) = torch.autograd.grad(y, x, grad_outputs=go)
    np.testing.assert_allclose(g.float().cpu().numpy(), [2.0, 0.0, 0.0, 0.0, 0.0, 7.0, 8.0], atol=0)


@pytest.mark.parametrize("device", _devices())
def test_aten_view_packet_selects_dtype_overload_and_default_stays_strict(device):
    """P2-1: torch.ops.aten.view(x, dtype) routes to .dtype while .default stays strict."""
    x = torch.tensor([1.0, -2.5, 3.25, 0.0], dtype=torch.float32, device=device)
    expected = x.view(torch.int32).cpu().numpy()
    np.testing.assert_array_equal(torch.ops.aten.view(x, torch.int32).cpu().numpy(), expected)
    np.testing.assert_array_equal(torch.ops.aten.view(self=x, dtype=torch.int32).cpu().numpy(), expected)
    with pytest.raises(RuntimeError):
        torch.ops.aten.view.default(x, torch.int32)


def test_merge_attn_states_cuda_dot_data_replacement_reads_original_storage():
    """P1-1: Replacing base.data on CUDA must not redirect merge_attn_states views to replacement storage."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import jittor as jt

    p_base = torch.arange(2 * 2 * 8, dtype=torch.float32, device="cuda").reshape(2, 2, 8) + 1.0
    s_base = torch.arange(2 * 2 * 8, dtype=torch.float32, device="cuda").reshape(2, 2, 8) * 0.5 + 10.0
    pl_base = torch.full((4, 4), 1.5, dtype=torch.float32, device="cuda")
    sl_base = torch.full((4, 4), 2.5, dtype=torch.float32, device="cuda")

    p_view = p_base[:, :, 1:5]
    s_view = s_base[:, :, 2:6]
    pl_view = pl_base[1:3, 1:3]
    sl_view = sl_base[1:3, 1:3]

    with torch.no_grad():
        ref_out, ref_lse = jt.nn.merge_attn_states(
            p_view.contiguous(), pl_view.contiguous(), s_view.contiguous(), sl_view.contiguous(),
            return_lse=True,
        )
        ref_out_np = ref_out.float().cpu().numpy()
        ref_lse_np = ref_lse.float().cpu().numpy()

    # Replace .data on ALL FOUR base tensors with sentinel values (999.0 / -999.0)
    p_base.data = torch.full_like(p_base, 999.0)
    s_base.data = torch.full_like(s_base, -999.0)
    pl_base.data = torch.full_like(pl_base, 50.0)
    sl_base.data = torch.full_like(sl_base, -50.0)

    with torch.no_grad():
        got_out, got_lse = jt.nn.merge_attn_states(p_view, pl_view, s_view, sl_view, return_lse=True)
    np.testing.assert_allclose(got_out.float().cpu().numpy(), ref_out_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_lse.float().cpu().numpy(), ref_lse_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("inplace", [False, True])
def test_f_relu_discarded_trainable_forwards_have_no_ownership_cycle(device, inplace):
    """R2-P1-1: Repeatedly discarding trainable F.relu outputs must not retain Vars, Ops, or _TorchReLU contexts."""
    import gc
    import weakref
    import jittor as jt
    from jittor.compat.torch.installers.nn.functional import _TorchReLU

    # Warm up once and establish steady-state baseline
    def _one_step():
        x = torch.tensor([-2.0, 3.0], requires_grad=True, device=device)
        y = x * 1.0
        y.sync()
        out = F.relu(y, inplace=inplace)
        return out

    _one_step()
    gc.collect()
    base_hold = jt.core.number_of_hold_vars()
    base_lived_vars = jt.core.number_of_lived_vars()
    base_lived_ops = jt.core.number_of_lived_ops()

    ctx_refs = []
    orig_init = _TorchReLU.__init__
    def _track_init(self, *a, **kw):
        orig_init(self, *a, **kw)
        ctx_refs.append(weakref.ref(self))

    _TorchReLU.__init__ = _track_init
    try:
        for _ in range(32):
            _one_step()
    finally:
        _TorchReLU.__init__ = orig_init

    gc.collect()
    assert len(ctx_refs) >= 32
    alive = sum(1 for r in ctx_refs if r() is not None)
    assert alive == 0, f"{alive} _TorchReLU contexts leaked after gc.collect()"
    assert jt.core.number_of_hold_vars() == base_hold
    assert jt.core.number_of_lived_vars() == base_lived_vars
    assert jt.core.number_of_lived_ops() == base_lived_ops


@pytest.mark.parametrize("device", _devices())
def test_f_relu_deleted_output_holder_still_detects_alias_mutation(device):
    """Cycle-free storage handle detects alias mutation even after the output VarHolder is dropped."""
    x = torch.tensor([-2.0, 3.0], requires_grad=True, device=device)
    y = x * 1.0
    y.sync()
    alias = y.detach()
    loss = F.relu(y, inplace=True).sum()
    del y
    alias.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(loss, x)


@pytest.mark.parametrize("device", _devices())
def test_f_relu_inplace_after_residual_add_takes_fastpath_and_preserves_alias_guards(device):
    """Residual `x = bn(conv(inp)); x += shortcut; F.relu(x, inplace=True)` takes the C++ fast path
    when private, matches non-inplace gradients, and still rejects when aliases exist."""
    from jittor.compat.torch.installers.nn import functional as compat_F

    rng = np.random.default_rng(77)
    x_np = rng.standard_normal((4, 8, 8, 8)).astype(np.float32)
    s_np = rng.standard_normal((4, 8, 8, 8)).astype(np.float32)

    bn_ref = torch.nn.BatchNorm2d(8).to(device).train()
    bn_fast = torch.nn.BatchNorm2d(8).to(device).train()
    bn_fast.load_state_dict(bn_ref.state_dict())

    # Reference non-inplace path
    x_ref = torch.tensor(x_np, device=device, requires_grad=True)
    s_ref = torch.tensor(s_np, device=device, requires_grad=True)
    y_ref = F.relu(bn_ref(x_ref) + s_ref, inplace=False)
    (y_ref * y_ref).sum().backward()

    # In-place residual add + in-place ReLU must avoid _inplace_relu fallback
    fallbacks = []
    orig_ip = compat_F._inplace_relu
    def _spy(inp, src, dispatched_value=None):
        fallbacks.append(1)
        return orig_ip(inp, src, dispatched_value)

    compat_F._inplace_relu = _spy
    try:
        x_fast = torch.tensor(x_np, device=device, requires_grad=True)
        s_fast = torch.tensor(s_np, device=device, requires_grad=True)
        h = bn_fast(x_fast)
        h += s_fast
        y_fast = F.relu(h, inplace=True)
        assert y_fast is h
        (y_fast * y_fast).sum().backward()
    finally:
        compat_F._inplace_relu = orig_ip

    assert fallbacks == [], "private residual `h += s; F.relu(h, inplace=True)` should stay on C++ fast path"
    np.testing.assert_allclose(y_fast.detach().cpu().numpy(), y_ref.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(x_fast.grad.cpu().numpy(), x_ref.grad.cpu().numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(s_fast.grad.cpu().numpy(), s_ref.grad.cpu().numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(bn_fast.weight.grad.cpu().numpy(), bn_ref.weight.grad.cpu().numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(bn_fast.bias.grad.cpu().numpy(), bn_ref.bias.grad.cpu().numpy(), rtol=1e-4, atol=1e-4)

    # Alias created before `+=` or after `+=` must preserve Torch alias & version-guard semantics
    x_al = torch.tensor(x_np, device=device, requires_grad=True)
    s_al = torch.tensor(s_np, device=device, requires_grad=True)
    h_al = x_al * 2.0
    h_al += s_al
    det = h_al.detach()
    y_al = F.relu(h_al, inplace=True)
    np.testing.assert_allclose(det.cpu().numpy(), y_al.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)
    loss_al = y_al.sum()
    det.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_al.backward()

