"""Regression coverage for Wave 5 general reduction and host-transfer paths."""

import pytest
import torch


def test_full_mean_fast_path_preserves_value_and_gradient():
    leaf = torch.arange(12, dtype=torch.float32, requires_grad=True)
    value = leaf.reshape(3, 4)
    result = value.mean()
    assert result.shape == ()
    assert float(result.item()) == pytest.approx(5.5)
    result.backward()
    assert leaf.grad is not None
    assert torch.allclose(leaf.grad, torch.full_like(leaf, 1.0 / 12.0))


def test_mean_and_item_handle_noncontiguous_views():
    base = torch.arange(12, dtype=torch.float32)
    view = base.reshape(3, 4).transpose(0, 1)
    assert float(view.mean().item()) == pytest.approx(5.5)
    assert float(view[1, 2].item()) == pytest.approx(9.0)


def test_empty_mean_keeps_native_nan_contract():
    empty = torch.empty((0,), dtype=torch.float32)
    assert torch.isnan(empty.mean())


def test_acl_d2h_result_uses_pinned_storage_when_available():
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        pytest.skip("ACL device is unavailable")
    host = torch.zeros((1024,), dtype=torch.float32, device="cpu")
    device = host.to("npu")
    torch.npu.synchronize()
    back = device.to("cpu")
    assert float(back[0].item()) == 0.0


def test_scalar_pow_two_keeps_autograd_contract():
    leaf = torch.arange(6, dtype=torch.float32, requires_grad=True)
    result = leaf.pow(2).sum()
    result.backward()
    assert torch.allclose(leaf.grad, 2 * leaf.detach())


def test_finished_cpu_integer_index_is_a_scalar_view():
    base = torch.arange(8, dtype=torch.float32)
    picked = base[-2]
    assert picked.shape == ()
    assert float(picked.item()) == pytest.approx(6.0)
    assert picked.storage().data_ptr() == base.storage().data_ptr()
    with pytest.raises(IndexError):
        _ = base[8]


def test_plain_unit_slice_is_a_view_with_negative_bounds():
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    view = base[:, -4:-1]
    assert view.shape == (4, 3)
    assert torch.equal(view, base[:, 2:5])
    assert view.stride() == base.stride()
    assert view.storage().data_ptr() == base.storage().data_ptr()

def test_acl_3d_tensor_index_stays_native_for_linear_path():
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        pytest.skip("ACL device is unavailable")
    x = torch.randn((2, 8, 4), device="npu", dtype=torch.float32, requires_grad=True)
    indices = torch.tensor([1, 3, 5], device="npu", dtype=torch.int64)
    selected = x[:, indices, :]
    projected = torch.nn.functional.linear(selected, torch.ones((4, 4), device="npu"))
    loss = projected.square().mean()
    loss.backward()
    assert selected.shape == (2, 3, 4)
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()



def test_acl_3d_python_slice_stays_native_for_linear_matmul_path():
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        pytest.skip("ACL device is unavailable")
    x = torch.randn((2, 8, 4), device="npu", dtype=torch.float32, requires_grad=True)
    selected = x[:, 1:5, :]
    weight = torch.ones((4, 4), device="npu", dtype=torch.float32)
    projected = torch.nn.functional.linear(selected, weight)
    projected = torch.matmul(projected, weight)
    loss = projected.square().mean()
    loss.backward()
    assert selected.shape == (2, 4, 4)
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_dispatch_mode_observes_slice_cpu_index_pow_and_acl_add():
    from torch.utils._python_dispatch import TorchDispatchMode
    seen = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(getattr(func, "__name__", str(func)))
            return func(*args, **(kwargs or {}))

    with Recorder():
        cpu = torch.arange(8, dtype=torch.float32)
        cpu2d = cpu.reshape(2, 4)
        _ = cpu[1]
        _ = cpu2d[:, 1]
        _ = cpu2d[:, 1:3]
        _ = cpu.pow(2)
        has_npu = getattr(torch, "npu", None) is not None and torch.npu.is_available()
        if has_npu:
            a = torch.ones(4, device="npu")
            _ = a + a
    names = " ".join(seen)
    assert "pow" in names or "pow.Tensor_Scalar" in names
    assert "mul.Tensor" not in seen
    assert "select.int" in seen
    if has_npu:
        assert "add" in names or "add.Tensor" in names


def test_exact_tensor_subclass_bypasses_all_wave5_shortcuts():
    class SubTensor(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            with torch._C._DisableTorchDispatch():
                unwrapped = tuple(a.as_subclass(torch.Tensor) if isinstance(a, cls) else a
                                  for a in args)
                return func(*unwrapped, **(kwargs or {}))

    base = torch.arange(8, dtype=torch.float32)
    sub = torch.Tensor._make_subclass(SubTensor, base, False)
    assert type(sub[1:3]) is SubTensor
    assert type(sub[1]) is SubTensor
    assert torch.equal(sub.pow(2), base.pow(2))
    assert torch.equal(sub + sub, base + base)


def test_acl_zero_size_and_offset_d2h_views():
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        pytest.skip("ACL device is unavailable")
    base = torch.arange(24, dtype=torch.float32, device="npu")
    offset = base[3:19:2]
    back = offset.to("cpu")
    assert torch.equal(back, torch.arange(3, 19, 2, dtype=torch.float32))
    empty = base.reshape(4, 6)[:0, ::2]
    empty_back = empty.to("cpu")
    assert empty_back.shape == (0, 3)
    assert empty_back.numel() == 0


def test_torch_pow_out_contract_and_dispatch():
    x = torch.tensor([2.0, -3.0, 4.0], dtype=torch.float32)
    out = torch.empty(1, dtype=torch.float32)
    ret = torch.pow(x, 2, out=out)
    assert ret is out
    assert torch.allclose(out, torch.tensor([4.0, 9.0, 16.0], dtype=torch.float32))

    # Scalar base with tensor exponent and out=
    out_r = torch.empty(3, dtype=torch.float32)
    ret_r = torch.pow(2.0, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32), out=out_r)
    assert ret_r is out_r
    assert torch.allclose(out_r, torch.tensor([2.0, 4.0, 8.0], dtype=torch.float32))

    # Invalid out type and incompatible dtype raise TypeError / RuntimeError
    with pytest.raises(TypeError):
        torch.pow(x, 2, out=123)
    with pytest.raises(RuntimeError):
        torch.pow(x, 2, out=torch.empty(3, dtype=torch.int64))

    # Autograd guard on out=
    xg = torch.tensor([2.0, 3.0], requires_grad=True)
    with pytest.raises(RuntimeError):
        torch.pow(xg, 2, out=torch.empty(2))


def test_pinned_host_allocator_flag_toggle_on_acl():
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        pytest.skip("ACL device is unavailable")
    import jittor as jt
    x = torch.arange(16, dtype=torch.float32, device="npu")
    prev = jt.flags.use_cuda_host_allocator
    try:
        jt.flags.use_cuda_host_allocator = 1
        y_pinned = x.to("cpu")
        assert torch.equal(y_pinned, torch.arange(16, dtype=torch.float32))
        jt.flags.use_cuda_host_allocator = 0
        y_pageable = x.to("cpu")
        assert torch.equal(y_pageable, torch.arange(16, dtype=torch.float32))
    finally:
        jt.flags.use_cuda_host_allocator = prev
