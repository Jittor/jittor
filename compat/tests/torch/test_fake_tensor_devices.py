"""Logical NPU metadata over genuine Meta storage; never an ACL execution test."""
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode


def assert_meta(value, device):
    import jittor as jt
    assert isinstance(value, FakeTensor)
    assert value._is_meta and value.location() == "meta"
    assert value.data_ptr() == value.untyped_storage().data_ptr() == 0
    assert str(value.device) == device
    assert str(value.untyped_storage().device) == "meta"
    assert not jt.compiler.has_acl and not jt.compiler.has_cuda


@pytest.mark.parametrize("ordinal", [0, 2, 65536])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_explicit_logical_ordinal_requires_no_device_or_real_storage(ordinal, dtype):
    device = "npu:" + str(ordinal)
    with FakeTensorMode():
        value = torch.empty((2, 3), dtype=dtype, device=device)
        assert_meta(value, device)
        assert value.dtype == dtype and tuple(value.stride()) == (3, 1)
        assert not value.is_cpu and value.is_cuda and not value.is_meta
        result = value + 1
        assert_meta(result, device)
        assert result.untyped_storage()._cdata != value.untyped_storage()._cdata


def test_logical_npu_views_preserve_alias_extent_offset_and_clone_is_independent():
    mode = FakeTensorMode()
    value = mode.empty_strided((3, 4), (8, 1), dtype=torch.float32, device="npu:3")
    view = value[:, 1:3]
    for alias in (view, view.detach(), view.transpose(0, 1)):
        assert_meta(alias, "npu:3")
        assert alias.untyped_storage()._cdata == value.untyped_storage()._cdata
    assert tuple(view.stride()) == (8, 1) and view.storage_offset() == 1
    assert view.untyped_storage().nbytes() == value.untyped_storage().nbytes()
    clone = view.clone()
    assert_meta(clone, "npu:3")
    assert clone.untyped_storage()._cdata != view.untyped_storage()._cdata
    with pytest.raises(RuntimeError, match="logical device"):
        mode._wrap(view, torch.device("npu:4"))
    with pytest.raises(RuntimeError, match="logical device"):
        mode._from_storage(value.untyped_storage(), (3, 4), (8, 1), 0,
                           value.dtype, torch.device("npu:4"), False)


@pytest.mark.parametrize("other", ["npu:1", "cpu", "meta"])
def test_cross_logical_device_binary_op_is_refused(other):
    with FakeTensorMode():
        value = torch.empty(2, device="npu:0")
        different = torch.empty(2, device=other)
        with pytest.raises(RuntimeError, match="common logical device"):
            torch.add(value, different)


@pytest.mark.parametrize("device", ["npu", "npu:-1", "cuda:0", "xpu:0"])
def test_implicit_ordinal_and_unsupported_backend_are_refused(device):
    with FakeTensorMode(), pytest.raises((RuntimeError, ValueError)):
        torch.empty(2, device=device)


def test_logical_metadata_custom_fake_never_invokes_real_kernel():
    import uuid
    calls = []
    lib = torch.library.Library("fake_npu_" + uuid.uuid4().hex, "DEF")
    lib.define("f(Tensor x) -> Tensor")
    lib.impl("f", lambda x: calls.append(1) or x, "CPU")
    op = getattr(getattr(torch.ops, lib.ns), "f").default
    torch.library.register_fake(op, lambda x: torch.empty_like(x))
    with FakeTensorMode():
        value = torch.empty((2, 3), device="npu:2")
        result = op(value)
    assert_meta(result, "npu:2")
    assert calls == []
    for reader in (result.numpy, result.tolist, result.item):
        with pytest.raises(RuntimeError): reader()
    with pytest.raises(RuntimeError, match="migration"):
        result.cpu()


def test_real_cpu_conversion_unchanged_and_logical_npu_not_real_aot_input():
    from jittor.compat.torch.auto_functionalize import _check_tensor
    mode = FakeTensorMode()
    real = torch.ones(3, device="cpu")
    cpu = mode.from_tensor(real)
    assert_meta(cpu, "cpu")
    fake = mode.empty_strided((3,), (1,), device="npu:2")
    with pytest.raises(NotImplementedError): _check_tensor(fake, torch)
    assert real.tolist() == [1., 1., 1.]


def test_custom_device_keyword_cannot_bypass_mixed_ordinal_check():
    import uuid
    lib = torch.library.Library("fake_npu_kwarg_" + uuid.uuid4().hex, "DEF")
    lib.define("f(Tensor x, Tensor y, str device) -> Tensor")
    calls = []
    lib.impl("f", lambda x, y, device: calls.append("real") or x, "CPU")
    op = getattr(getattr(torch.ops, lib.ns), "f").default
    torch.library.register_fake(op, lambda x, y, device: calls.append("fake") or torch.empty_like(x))
    with FakeTensorMode():
        x = torch.empty(2, device="npu:0")
        y = torch.empty(2, device="npu:1")
        with pytest.raises(NotImplementedError, match="common logical device"):
            op(x, y, device="npu:0")
        # An actual allocation factory may explicitly choose a new logical
        # device; it produces independent metadata storage, never a migration.
        other = torch.empty_like(x, device="npu:1")
    assert_meta(other, "npu:1")
    assert other.untyped_storage()._cdata != x.untyped_storage()._cdata
    assert calls == []


@pytest.mark.parametrize("device,ordinal,accelerator", [("cpu", -1, False), ("meta", -1, False), ("npu:0", 0, True), ("npu:7", 7, True)])
def test_logical_device_properties_preserve_frontend_classification(device, ordinal, accelerator):
    value = FakeTensorMode().empty_strided((2, 3), (3, 1), device=device)
    assert value.get_device() == ordinal
    assert value.is_cuda is accelerator
    assert str(value.device) == device
    assert value.location() == "meta" and value.data_ptr() == 0
