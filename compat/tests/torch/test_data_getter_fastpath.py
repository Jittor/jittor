"""Data getters retain alias, fallback and frontend ownership contracts."""
import gc
import weakref

import numpy as np
import pytest
import torch
import jittor as jt
from _rng_init_support import _array


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["tensor", "parameter", "view"])
def test_plain_data_getter_shares_storage_with_independent_version(device, kind):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    factory = getattr(jt.core, "_make_plain_data_metadata", None)
    assert factory is not None, "native plain-data getter is unavailable"
    value = torch.tensor([1., 2., 3.], device=device)
    if kind == "parameter":
        value = torch.nn.Parameter(value)
    if kind == "view":
        value = value.view(3)
        assert value._view_base_object() is not None
    predicate = factory((torch.Tensor, torch.nn.Parameter))
    assert predicate(value) is True
    alias = value.data
    assert type(alias) is torch.Tensor and not alias.requires_grad
    assert alias.data_ptr() == value.data_ptr()
    version = value._version
    alias.add_(2)
    assert value._version == version
    np.testing.assert_array_equal(_array(value), [3., 4., 5.])
    np.testing.assert_array_equal(_array(alias), [3., 4., 5.])


@pytest.mark.parametrize("kind", ["shared_view", "marker", "false_marker", "subclass", "descriptor", "view_method"])
def test_special_metadata_keeps_original_getter(kind, monkeypatch):
    factory = getattr(jt.core, "_make_plain_data_metadata", None)
    assert factory is not None
    value = torch.tensor([1., 2., 3.])
    predicate = factory((torch.Tensor, torch.nn.Parameter))
    if kind == "shared_view":
        value._torch_shared_memory_spec = ("sentinel",)
        value = value.view(3, 1)
    elif kind == "marker":
        value._torch_shared_memory_handle = "sentinel"
        value._torch_shared_memory_spec = ("sentinel",)
    elif kind == "false_marker":
        value._torch_shared_memory_spec = False
    elif kind == "subclass":
        class Derived(torch.Tensor):
            pass
        value = value.as_subclass(Derived)
    elif kind == "view_method":
        monkeypatch.setattr(torch.Tensor, "_view_base_object", lambda self: None)
    else:
        monkeypatch.setattr(torch.Tensor, "_torch_0d", property(lambda self: False), raising=False)
    assert predicate(value) is False
    alias = value.data
    if kind == "false_marker":
        assert alias.data_ptr() == value.data_ptr()
    else:
        np.testing.assert_array_equal(_array(alias).reshape(-1), [1., 2., 3.])
    if kind == "marker":
        assert alias._torch_shared_memory_handle == "sentinel"
        assert alias._torch_shared_memory_spec == ("sentinel",)
    if kind == "false_marker":
        assert alias._torch_shared_memory_spec is False


def test_parameter_meta_slot_distinguishes_materialized_and_empty_weights(monkeypatch):
    value = torch.nn.Parameter(torch.ones(2))
    meta = torch.nn.Parameter(torch.empty(2, device="meta"))
    predicate = jt.core._plain_data_metadata
    assert "_jittor_torch_meta" not in vars(meta)
    assert predicate(value) and not predicate(meta)
    value._jittor_torch_meta = False
    assert predicate(value)
    value._jittor_torch_meta = True
    assert not predicate(value)
    del value._jittor_torch_meta
    assert predicate(value)
    value._torch_shared_memory_spec = ("owned", 1)
    assert not predicate(value)
    del value._torch_shared_memory_spec

    def unexpected_read(self):
        raise AssertionError("the native predicate must not run a Python descriptor")

    monkeypatch.setattr(torch.nn.Parameter, "_jittor_torch_meta", property(unexpected_read))
    assert not predicate(value)
    # Descriptors present before binding are just as unsafe as late replacements.
    assert not jt.core._make_plain_data_metadata((torch.nn.Parameter,))(value)


def test_native_data_and_scalar_data_remain_distinct():
    native = jt.array([1., 2.])
    assert isinstance(native.data, np.ndarray)
    scalar = torch.tensor(3.)
    assert tuple(scalar.data.shape) == () and float(scalar.data) == 3.


def test_getter_factory_context_is_gc_visible():
    class Temporary(torch.Tensor):
        pass
    reference = weakref.ref(Temporary)
    getter = jt.core._make_plain_data_metadata((Temporary,))
    Temporary._getter_cycle = property(getter)
    del getter, Temporary
    gc.collect()
    assert reference() is None


def test_public_data_getter_binds_parameter_after_nn_installation():
    parameter_probe = torch.nn.Parameter(torch.tensor([2., 3.]))
    assert jt.core._plain_data_metadata(parameter_probe.view(2)) is True
    parameter = torch.nn.Parameter(torch.tensor([2., 3.]))
    alias = parameter.view(2).data
    alias.add_(1)
    np.testing.assert_array_equal(_array(parameter), [3., 4.])
