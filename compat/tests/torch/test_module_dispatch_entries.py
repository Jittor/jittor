"""Nested calls use the same native dispatch policy with tuples and vectors."""
import jittor as jt
import pytest
import torch
from jittor._core.module import Module
from jittor.compat.torch import nn_frontend
from _rng_init_support import preserve_random_streams, require_rng_device


class Nested(torch.nn.Module):
    def __init__(self, layer, packed):
        super().__init__()
        self.child = layer
        self.packed = packed

    def forward(self, *args, **kwargs):
        assert Module._call_depth == 1
        if self.packed:
            assert nn_frontend._NATIVE_CALL is jt.core._module_call
            return nn_frontend.module_call(self.child, *args, **kwargs)
        return self.child(*args, **kwargs)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_both_native_entries_observe_hooks_replacement_and_recovery(device, packed):
    require_rng_device(device)
    with preserve_random_streams(), torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        layer = torch.nn.Linear(2, 1, bias=False).to(device)
        outer = Nested(layer, packed).eval()
        layer.weight.fill_(1)
        x = torch.tensor([[2., 3.]], device=device)
        assert outer(x).item() == 5
        assert outer(x).item() == 5  # Both instances are published.

        def reject(module, inputs, result):
            raise ValueError("rejected by hook")

        hook = layer.register_forward_hook(reject)
        try:
            with pytest.raises(ValueError, match="rejected by hook"):
                outer(x)
            assert Module._call_depth == 0
        finally:
            hook.remove()
        layer.weight.fill_(2)
        assert outer(x).item() == 10
        layer.forward = lambda value: value.sum(dim=-1) * 4
        actual = outer(x)
        assert actual.item() == 20 and actual.device.type == device
        assert Module._call_depth == 0


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("count", [0, 1, 9])
def test_nested_rms_fallback_preserves_arguments(packed, count):
    # An RMSNorm spelling alone cannot determine a valid fused contract.
    class CustomRMSNorm(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return args, kwargs

    model = Nested(CustomRMSNorm(), packed)
    values = tuple(object() for _ in range(count))
    with jt.flag_scope(auto_graph_replay=0):
        for _ in range(3):
            args, kwargs = model(*values)
            assert args == values and not kwargs
        marker = object()
        args, kwargs = model(*values, first=marker, second=values)
        assert args == values and list(kwargs) == ["first", "second"]
        assert kwargs["first"] is marker and kwargs["second"] is values
        assert Module._call_depth == 0


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nested_transpose_convolution_respects_output_size(device, packed):
    require_rng_device(device)
    with preserve_random_streams(), torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        layer = torch.nn.ConvTranspose2d(2, 1, 2, stride=2, bias=False).to(device)
        layer.weight.fill_(1)
        outer = Nested(layer, packed).eval()
        x = torch.ones((1, 2, 3, 3), device=device)
        for _ in range(2):
            assert tuple(outer(x).shape) == (1, 1, 6, 6)
        padded = outer(x, output_size=[7, 7])
        assert padded.device.type == device
        expected = [[2.] * 6 + [0.] for _ in range(6)] + [[0.] * 7]
        assert padded.cpu().tolist() == [[expected]]
        with pytest.raises(ValueError):
            outer(x, output_size=[9, 9])
        assert Module._call_depth == 0
        assert tuple(outer(x).shape) == (1, 1, 6, 6)
