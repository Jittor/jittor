"""Torch MHA resets use the live public initialization namespace."""
import sys
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('accelerator unavailable')
    return request.param


@pytest.fixture(params=[False, True], ids=['packed', 'separate'])
def separate(request):
    return request.param


def _make_attention(separate, bias, device):
    kwargs = dict(kdim=5, vdim=6) if separate else {}
    return nn.MultiheadAttention(8, 2, bias=bias, add_bias_kv=True, **kwargs).to(device=device)


def _reset_targets(separate, bias):
    names = ['q_proj_weight', 'k_proj_weight', 'v_proj_weight'] if separate else ['in_proj_weight']
    calls = [('xavier_uniform_', name, ()) for name in names]
    if bias:
        calls.extend([('constant_', 'in_proj_bias', (0.0,)),
                      ('constant_', 'out_proj.bias', (0.0,))])
    calls.extend([('xavier_normal_', 'bias_k', ()), ('xavier_normal_', 'bias_v', ())])
    return calls


@pytest.mark.parametrize('bias', [False, True])
def test_reset_uses_replaced_public_initializers_and_preserves_parameters(device, separate, bias):
    module = _make_attention(separate, bias, device)
    parameters = dict(module.named_parameters())
    with torch.no_grad():
        for i, parameter in enumerate(parameters.values()):
            parameter.fill_(i + 2)
    before = {name: p.detach().cpu().numpy().copy() for name, p in parameters.items()}
    calls = []

    def record_initializer(kind):
        def initialize(tensor, *args, **kwargs):
            # User code may protect already loaded Parameters from init writes.
            name = next(k for k, p in parameters.items() if tensor is p)
            calls.append((kind, name, args))
            return tensor
        return initialize

    with ExitStack() as stack:
        for kind in ('xavier_uniform_', 'constant_', 'xavier_normal_'):
            replacement = record_initializer(kind)
            stack.enter_context(patch.object(nn.init, kind, replacement))
            # Native Torch binds the aliases in activation.py. Users patch
            # both public modules when guarding initializers in existing code.
            activation = sys.modules.get('torch.nn.modules.activation')
            if activation is not None and activation is not nn.init and hasattr(activation, kind):
                stack.enter_context(patch.object(activation, kind, replacement))
        module._reset_parameters()

    assert calls == _reset_targets(separate, bias)
    actual = dict(module.named_parameters())
    assert actual.keys() == parameters.keys()
    for name, value in actual.items():
        assert value is parameters[name] and value.requires_grad
        # The existing child projection owner may retain native Tensor
        # parameters. Reset must preserve that child role and identity too;
        # changing child adoption is unrelated to the initialization owner.
        if not name.startswith('out_proj.'):
            assert isinstance(value, nn.Parameter)
        assert str(value.device).split(':')[0] == device
        np.testing.assert_array_equal(value.detach().cpu().numpy(), before[name])


def test_normal_reset_preserves_parameter_dtype_device_and_trainability(device, separate):
    module = _make_attention(separate, True, device).to(dtype=torch.float64)
    parameters = dict(module.named_parameters())
    with torch.no_grad():
        for p in parameters.values():
            p.fill_(42)
    module._reset_parameters()
    actual = dict(module.named_parameters())
    assert actual.keys() == parameters.keys()
    for name, value in actual.items():
        assert value is parameters[name]
        if not name.startswith('out_proj.'):
            assert isinstance(value, nn.Parameter)
        assert value.dtype == torch.float64 and value.requires_grad
        assert str(value.device).split(':')[0] == device
        array = value.detach().cpu().numpy()
        assert np.isfinite(array).all()
        if name == 'out_proj.weight':
            np.testing.assert_array_equal(array, np.full(array.shape, 42.0))
        elif name.endswith('bias'):
            np.testing.assert_array_equal(array, np.zeros_like(array))
        else:
            assert not np.all(array == 42.)
