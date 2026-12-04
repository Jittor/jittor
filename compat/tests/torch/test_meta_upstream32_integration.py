"""Public semantics retained when upstream utility/metadata owners move."""
import pytest
import torch


def test_fake_conversion_is_real_owned_metadata_not_input_identity():
    from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
    real = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    mode, other = FakeTensorMode(), FakeTensorMode()
    fake = mode.from_tensor(real)
    assert fake is not real
    assert is_fake(fake) and mode.is_our_fake(fake) and not other.is_our_fake(fake)
    assert not mode.is_our_fake(real)
    assert mode.from_tensor(real) is fake
    assert tuple(fake.shape) == tuple(real.shape) and fake.dtype == real.dtype
    assert fake.device == real.device


def test_real_dispatch_disable_restores_owner_after_exception():
    from torch.utils._python_dispatch import (
        TorchDispatchMode, _get_current_dispatch_mode, _disable_current_modes,
    )
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))
    mode = Observe()
    with mode:
        assert _get_current_dispatch_mode() is mode
        with pytest.raises(ValueError, match="owned-control"):
            with _disable_current_modes():
                assert _get_current_dispatch_mode() is None
                assert torch.ones(2).sum().item() == 2
                raise ValueError("owned-control")
        assert _get_current_dispatch_mode() is mode
    assert _get_current_dispatch_mode() is None


def test_pretrained_embedding_retains_real_storage_dtype_and_freeze():
    weight = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    module = torch.nn.Embedding.from_pretrained(weight, freeze=False)
    assert module.weight.dtype == torch.float64
    assert module.weight.data_ptr() == weight.data_ptr()
    assert module.weight.requires_grad
    with torch.no_grad():
        weight[1, 2] = 91
    assert module(torch.tensor([1]))[0, 2].item() == 91
    with torch.no_grad():
        module.weight[2, 0] = -7
    assert weight[2, 0].item() == -7
    frozen = torch.nn.Embedding.from_pretrained(weight, freeze=True)
    assert not frozen.weight.requires_grad
    assert frozen.weight.data_ptr() == weight.data_ptr()


def test_embedding_in_explicit_meta_scope_stays_storage_free():
    with torch.device("meta"):
        module = torch.nn.Embedding(4, 3, dtype=torch.float64)
    assert module.weight.device.type == "meta"
    assert module.weight.dtype == torch.float64
    assert tuple(module.weight.shape) == (4, 3)
    with pytest.raises((RuntimeError, TypeError, NotImplementedError)):
        module.weight.cpu()
