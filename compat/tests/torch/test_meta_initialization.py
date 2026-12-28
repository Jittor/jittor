"""Metadata-only initialization preserves validation, versions and RNG state."""

import numpy as np
import pytest

import torch


@pytest.mark.parametrize("name", [
    "uniform_", "normal_", "trunc_normal_", "kaiming_uniform_", "kaiming_normal_",
    "xavier_uniform_", "xavier_normal_",
])
@pytest.mark.parametrize("private", [False, True])
def test_random_initializers_preserve_stream_and_tensor(name, private, monkeypatch):
    def reject_host_draw(*args, **kwargs):
        pytest.fail("a meta initializer must not sample a host array")

    tensor = torch.empty((17, 8), device="meta", requires_grad=True)
    generator = torch.Generator().manual_seed(750) if private else None
    state = generator.get_state if private else torch.get_rng_state
    before = state().clone()
    version = tensor._version
    monkeypatch.setattr(np.random, "uniform", reject_host_draw)
    fn = getattr(torch.nn.init, name)
    assert fn(tensor, generator=generator) is tensor
    assert tensor._version - version == (5 if name == "trunc_normal_" else 1)
    assert tensor.requires_grad and tensor.is_leaf
    assert tensor.is_meta and tensor.data_ptr() == 0
    assert torch.equal(state(), before)


@pytest.mark.parametrize("fn,args", [
    ("zeros_", ()), ("ones_", ()), ("constant_", (1.5,)),
])
def test_constant_initializers_write_metadata_once(fn, args):
    tensor = torch.empty((2, 5), device="meta", dtype=torch.float16, requires_grad=True)
    before = tensor._version
    assert getattr(torch.nn.init, fn)(tensor, *args) is tensor
    assert tensor._version == before + 1 and tensor.requires_grad and tensor.is_leaf
    assert tensor.is_meta and tensor.data_ptr() == 0


def test_invalid_arguments_do_not_modify_meta():
    tensor = torch.empty((2, 4), device="meta")
    before = tensor._version
    with pytest.raises(RuntimeError):
        torch.nn.init.normal_(tensor, std=-1)
    with pytest.raises(TypeError):
        torch.nn.init.constant_(tensor, "bad")
    with pytest.raises(TypeError):
        torch.nn.init.trunc_normal_(tensor, generator=object())
    with pytest.raises(ValueError):
        torch.nn.init.kaiming_normal_(tensor, mode="wrong")
    assert tensor._version == before


def test_meta_uniform_has_no_data_kernel_bounds_check():
    x = torch.empty(5, device="meta")
    before = x._version
    assert torch.nn.init.uniform_(x, 5.0, 3.0) is x
    assert x.is_meta and x._version == before + 1


@pytest.mark.parametrize("name", ["rand", "randn", "randint"])
def test_factories_accept_a_private_generator_without_consuming_it(name):
    factory = getattr(torch, name)
    gen = torch.Generator().manual_seed(903)
    before = gen.get_state().clone()
    args = (7, (2, 4)) if name == "randint" else ((2, 4),)
    x = factory(*args, device="meta", generator=gen)
    assert x.is_meta and tuple(x.shape) == (2, 4)
    assert torch.equal(gen.get_state(), before)
    with pytest.raises(TypeError):
        factory(*args, device="meta", generator=object())
