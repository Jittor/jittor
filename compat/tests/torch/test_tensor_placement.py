"""Actual CPU/Meta physical-admission tests; no simulated ACL positive path."""
import uuid
import pytest
import torch
from jittor.compat.torch.tensor_placement import (
    _native_state, _require_acl_core, real_tensor_device, storage_pointer)
from jittor.compat.torch.auto_functionalize import _check_tensor
from jittor.compat.torch.aot_inference import compile_operator
from torch._subclasses.fake_tensor import FakeTensorMode


def test_native_cpu_placement_and_pointer_ignore_instance_metadata_shadows():
    x = torch.ones((2, 3), device="cpu")
    pointer = torch.Tensor.data_ptr(x)
    x.__dict__.update(placement_backend=2, device_id=99, _is_meta=False,
                      device=torch.device("npu:99"), location=lambda: "device",
                      data_ptr=lambda: 123)
    assert _native_state(x) == (False, 0, -1, "cpu")
    assert real_tensor_device(x, torch) == ("cpu", -1)
    assert storage_pointer(x, torch) == pointer
    assert _check_tensor(x, torch) == ("cpu", -1, pointer)


@pytest.mark.parametrize("label", ["npu:0", "npu:99", "npu", "cuda:0", "xpu:0"])
def test_custom_subclass_cannot_impersonate_actual_accelerator_storage(label):
    class Forged(torch.Tensor):
        @property
        def device(self): return torch.device(label)
        @property
        def placement_backend(self): return 2
        @property
        def device_id(self): return 99
        def location(self): return "device"
        def data_ptr(self): return 123
    value = torch.Tensor._make_subclass(Forged, torch.ones(2, device="cpu"), False)
    assert _native_state(value)[:3] == (False, 0, -1)
    with pytest.raises((NotImplementedError, RuntimeError)):
        real_tensor_device(value, torch)
    with pytest.raises((NotImplementedError, RuntimeError)):
        FakeTensorMode().from_tensor(value)


def test_real_meta_and_logical_npu_fake_are_not_physical_acl_inputs():
    meta = torch.empty((2, 3), device="meta")
    fake = FakeTensorMode().empty_strided((2, 3), (3, 1), device="npu:4")
    for value in (meta, fake):
        with pytest.raises(NotImplementedError, match="Meta/Fake"):
            real_tensor_device(value, torch)
    with pytest.raises(NotImplementedError, match="ACL Core"):
        _require_acl_core()


def test_cpu_parameter_conversion_retains_real_owner_and_device_key():
    mode = FakeTensorMode()
    value = torch.nn.Parameter(torch.ones((2, 3), device="cpu"))
    fake = mode.from_tensor(value)
    assert str(fake.device) == "cpu" and fake._is_meta
    assert all(key[:2] == ("cpu", -1) for key in mode.storage_memo)
    assert mode.from_tensor(value) is fake
    assert value.tolist() == [[1., 1., 1.], [1., 1., 1.]]


def test_storage_alias_key_includes_native_backend_and_ordinal():
    parent = torch.arange(12., device="cpu").reshape(3, 4)
    view = parent[:, 1:3]
    first, second = _check_tensor(parent, torch), _check_tensor(view, torch)
    assert first == second and first[:2] == ("cpu", -1)


def test_compiled_artifact_binds_physical_device_before_any_kernel():
    lib = torch.library.Library("device_guard_" + uuid.uuid4().hex, "DEF")
    lib.define("f(Tensor(a!) x) -> ()")
    calls = []
    def kernel(x): calls.append(1); x.add_(1)
    lib.impl("f", kernel, "CPU")
    op = getattr(getattr(torch.ops, lib.ns), "f").default
    value = torch.ones(2, device="cpu")
    compiled = compile_operator(op, (value,))
    dtype, shape, strides, physical = compiled.tensor_specs["x"]
    assert physical == ("cpu", -1)
    # Corrupt only the artifact metadata; never fabricate a real device tensor.
    compiled.tensor_specs["x"] = (dtype, shape, strides, ("acl", 3))
    with pytest.raises(RuntimeError, match="backend/ordinal"):
        compiled(value)
    assert calls == [] and value.tolist() == [1., 1.]


@pytest.mark.parametrize("entry", ["wrap", "constructor"])
def test_real_cpu_subclass_cannot_impersonate_meta_backing(entry):
    import jittor as jt
    from jittor.compat.torch.fake_tensor import _MetaStorage, make_fake_tensor_type
    class Forged(torch.Tensor):
        @property
        def _is_meta(self): return True
        def location(self): return "meta"
    value = torch.Tensor._make_subclass(Forged, torch.ones(2, device="cpu"), False)
    assert not _native_state(value)[0]
    mode = FakeTensorMode()
    with pytest.raises(ValueError, match="genuine native Meta"):
        if entry == "wrap":
            mode._wrap(value, torch.device("npu:0"))
        else:
            make_fake_tensor_type(torch.Tensor)(mode, value, "npu:0", _MetaStorage(8))
    assert not _native_state(value)[0]
    assert not jt.compiler.has_acl


@pytest.mark.parametrize("output_kind", ["meta", "forged"])
def test_lowering_refuses_nonphysical_or_forged_return_device(output_kind):
    from jittor.compat.torch.auto_functionalize import auto_functionalized
    lib = torch.library.Library("return_device_" + uuid.uuid4().hex, "DEF")
    lib.define("f(Tensor(a!) x) -> Tensor")
    calls = []
    class Forged(torch.Tensor):
        @property
        def device(self): return torch.device("npu:0")
    def kernel(x):
        calls.append(1)
        x.add_(1)
        if output_kind == "meta":
            return torch.empty(x.shape, device="meta")
        return torch.Tensor._make_subclass(Forged, torch.ones(x.shape, device="cpu"), False)
    lib.impl("f", kernel, "CPU")
    op = getattr(getattr(torch.ops, lib.ns), "f").default
    value = torch.ones(2, device="cpu")
    with pytest.raises(NotImplementedError):
        auto_functionalized(op, x=value)
    assert calls == [1] and value.tolist() == [1., 1.]
