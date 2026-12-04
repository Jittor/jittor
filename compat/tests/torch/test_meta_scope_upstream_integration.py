"""Native-shared meta semantics across current frontend/storage implementations."""
import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake


def test_real_meta_and_fake_identity_are_distinct():
    real = torch.ones(2, device='cpu')
    meta = torch.empty(2, device='meta')
    mode = FakeTensorMode()
    fake = mode.from_tensor(real, static_shapes=True)
    assert not is_fake(real) and not is_fake(meta) and is_fake(fake)
    assert fake.device.type == 'cpu' and fake.data_ptr() == 0
    assert real.tolist() == [1., 1.]


def test_explicit_real_placement_restores_nested_meta_scope():
    with torch.device('meta'):
        assert torch.ones(2).is_meta
        assert torch.ones(2, device='cpu').tolist() == [1., 1.]
        with pytest.raises((RuntimeError, ValueError)):
            torch.empty(2, device='unsupported_test_device')
        assert torch.ones(2).is_meta
    assert torch.ones(2).device.type == 'cpu'


def test_meta_conversion_keeps_numpy_shape_and_dtype_without_storage():
    source = np.arange(30., dtype=np.float64).reshape(5, 6)[:, ::2]
    meta = torch.tensor(source, device='meta')
    assert tuple(meta.shape) == (5, 3)
    assert meta.dtype == torch.float64
    assert meta.is_meta and meta.data_ptr() == 0
    np.testing.assert_array_equal(source, np.arange(30.).reshape(5, 6)[:, ::2])


def test_real_module_dtype_conversion_preserves_parameter_leaf_and_identity():
    module = torch.nn.Linear(3, 2, bias=False, dtype=torch.float32)
    weight = module.weight
    with torch.no_grad():
        weight.fill_(3)
    module.to(dtype=torch.float64)
    assert module.weight is weight and module.weight.is_leaf
    assert module.weight.requires_grad and module.weight.dtype == torch.float64
    torch.testing.assert_close(module.weight, torch.full((2, 3), 3., dtype=torch.float64), rtol=0, atol=0)


def test_meta_parameter_materialization_replaces_holder_not_missing_storage():
    with torch.device('meta'):
        module = torch.nn.Linear(3, 2, bias=False)
    old = module.weight
    module.to_empty(device='cpu')
    assert module.weight is not old and old.is_meta
    assert module.weight.device.type == 'cpu' and module.weight.is_leaf
    with torch.no_grad():
        module.weight.fill_(2)
    torch.testing.assert_close(module(torch.ones(1, 3)), torch.full((1, 2), 6.), rtol=0, atol=0)


def test_tensor_to_meta_string_uses_normalized_device_semantics():
    real = torch.ones((2, 3), dtype=torch.float64)
    meta = real.to('meta')
    assert meta.is_meta and meta.dtype == real.dtype and tuple(meta.shape) == (2, 3)
    assert meta.data_ptr() == 0
    assert real.tolist() == [[1., 1., 1.], [1., 1., 1.]]
    with pytest.raises((RuntimeError, NotImplementedError)):
        meta.to('cpu')


class Pair(torch.Tensor):
    def __new__(cls, first, second):
        return torch.Tensor._make_wrapper_subclass(
            cls, first.shape, dtype=first.dtype, device=first.device, requires_grad=False)

    def __init__(self, first, second):
        self.first, self.second = first, second

    def __tensor_flatten__(self):
        return ['first', 'second'], None

    @classmethod
    def __tensor_unflatten__(cls, values, metadata, outer_size, outer_stride):
        return cls(values['first'], values['second'])

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise NotImplementedError('Pair only exposes the flattening protocol in this test')


def test_fake_identity_inspects_real_wrapper_payloads_and_rejects_mixed_owners():
    real = torch.ones(2, device='cpu')
    mode = FakeTensorMode()
    fake = mode.from_tensor(real, static_shapes=True)
    assert not is_fake(Pair(real, real))
    assert is_fake(Pair(fake, fake))
    with pytest.raises(AssertionError, match='mixed fake and real'):
        is_fake(Pair(fake, real))
