"""Regression tests for nn.Parameter adoption and assign=True parameter loading.

Covers:
1. torch.nn.Conv1d.bias (whose native implementation delegates to an internal
   Conv2d helper) must be a torch.nn.Parameter on CPU, CUDA, and meta devices,
   not a plain Tensor protected by ChildAdoption.
2. torch.nn.MultiheadAttention.out_proj.{weight,bias} (and composite
   Transformer layers wrapping MultiheadAttention) must be torch.nn.Parameter
   instances across CPU, CUDA, meta, bias=True/False, and floating dtypes.
3. Module.load_state_dict(..., assign=True) must wrap plain Tensor values as
   nn.Parameter whenever the target slot is registered in _parameter_names
   (preserving requires_grad), including meta-to-device materialization.
"""

import numpy as np
import torch
import torch.nn as nn

from _helpers.device_types import instantiate_device_type_tests


class TestNNParamAdoptionAndAssignLoad:
    def test_conv1d_parameters_are_nn_parameter_and_assign_loads_from_meta(self, device):
        for target_dev in (device, "meta"):
            with torch.device(target_dev):
                conv = nn.Conv1d(4, 6, kernel_size=3, padding=1, bias=True)
            assert isinstance(conv.weight, nn.Parameter)
            assert isinstance(conv.bias, nn.Parameter)
            assert conv.weight.requires_grad is True
            assert conv.bias.requires_grad is True
            for pname, param in conv.named_parameters():
                assert isinstance(param, nn.Parameter), f"{target_dev}: {pname} is {type(param)}"

        with torch.device("meta"):
            conv_meta = nn.Conv1d(4, 6, kernel_size=3, padding=1, bias=True)
        w = torch.full((6, 4, 3), 0.25, device=device, dtype=torch.float32)
        b = torch.arange(6, device=device, dtype=torch.float32) * 0.5
        # Plain Tensor values (exact path used by transformers _load_parameter_into_model)
        conv_meta.load_state_dict({"weight": w}, strict=False, assign=True)
        conv_meta.load_state_dict({"bias": b}, strict=False, assign=True)
        assert isinstance(conv_meta.weight, nn.Parameter)
        assert isinstance(conv_meta.bias, nn.Parameter)
        assert conv_meta.weight.device.type == device
        assert conv_meta.bias.device.type == device
        assert conv_meta.weight.requires_grad is True
        assert conv_meta.bias.requires_grad is True

        x = torch.ones((2, 4, 5), device=device, dtype=torch.float32, requires_grad=True)
        y = conv_meta(x)
        # Center positions see full 3x4=12 kernel taps * 0.25 = 3.0 + bias
        expected_center = 3.0 + np.arange(6, dtype=np.float32) * 0.5
        np.testing.assert_allclose(
            y[0, :, 2].detach().cpu().numpy(), expected_center, rtol=1e-5, atol=1e-5
        )
        y.sum().backward()
        assert x.grad is not None and conv_meta.weight.grad is not None and conv_meta.bias.grad is not None
        np.testing.assert_allclose(conv_meta.bias.grad.cpu().numpy(), np.full((6,), 10.0), rtol=1e-5, atol=1e-5)

        # bias=False sibling control
        with torch.device("meta"):
            conv_nobias = nn.Conv1d(4, 6, kernel_size=3, bias=False)
        assert isinstance(conv_nobias.weight, nn.Parameter)
        assert conv_nobias.bias is None

    def test_multihead_and_transformer_out_proj_parameters_are_nn_parameter(self, device):
        factories = [
            lambda: nn.MultiheadAttention(8, 2, bias=True),
            lambda: nn.MultiheadAttention(8, 2, bias=False),
            lambda: nn.MultiheadAttention(8, 2, bias=True, dtype=torch.float16),
            lambda: nn.TransformerEncoderLayer(8, 2, 16),
            lambda: nn.TransformerDecoderLayer(8, 2, 16),
            lambda: nn.Transformer(8, 2, 1, 1, 16),
        ]
        for target_dev in (device, "meta"):
            for idx, make in enumerate(factories):
                with torch.device(target_dev):
                    mod = make()
                for pname, param in mod.named_parameters():
                    assert isinstance(param, nn.Parameter), (
                        f"factory {idx} on {target_dev}: {pname} is {type(param)}"
                    )

        # Meta -> device assign=True with plain Tensor state_dict (transformers pattern)
        with torch.device("meta"):
            mha = nn.MultiheadAttention(8, 2, bias=True, batch_first=True)
        plain_sd = {
            name: torch.full(tuple(p.shape), 0.1, device=device, dtype=torch.float32)
            for name, p in mha.named_parameters()
        }
        mha.load_state_dict(plain_sd, strict=True, assign=True)
        assert isinstance(mha.out_proj.weight, nn.Parameter)
        assert isinstance(mha.out_proj.bias, nn.Parameter)
        assert mha.out_proj.weight.device.type == device
        assert mha.out_proj.bias.device.type == device
        assert mha.out_proj.weight.requires_grad is True
        assert mha.out_proj.bias.requires_grad is True

        q = torch.ones((2, 3, 8), device=device, dtype=torch.float32, requires_grad=True)
        out, _ = mha(q, q, q, need_weights=False)
        out.sum().backward()
        assert q.grad is not None
        assert mha.out_proj.weight.grad is not None
        assert mha.out_proj.bias.grad is not None

    def test_assign_load_wraps_plain_tensor_for_registered_parameter_slot(self, device):
        # Even if a module carries a non-Parameter Tensor in a _parameter_names
        # slot (e.g. a custom native layer), assign=True must wrap incoming plain
        # Tensors as nn.Parameter and preserve target.requires_grad.
        mod = nn.Module()
        raw_target = torch.zeros((3,), device=device, dtype=torch.float32)
        raw_target.requires_grad_(False)
        object.__setattr__(mod, "custom_bias", raw_target)
        vars(mod).setdefault("_parameter_names", set()).add("custom_bias")

        incoming = torch.tensor([1.0, 2.0, 3.0], device=device, dtype=torch.float32)
        mod.load_state_dict({"custom_bias": incoming}, strict=True, assign=True)
        assert isinstance(mod.custom_bias, nn.Parameter)
        assert mod.custom_bias.requires_grad is False
        np.testing.assert_allclose(
            mod.custom_bias.detach().cpu().numpy(), [1.0, 2.0, 3.0], rtol=1e-6, atol=1e-6
        )


instantiate_device_type_tests(TestNNParamAdoptionAndAssignLoad, globals(), only_for=("cpu", "cuda"))
