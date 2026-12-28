"""Public eager QAT fusion contracts for activation pairs and custom fusers."""
import importlib
import pickle

import pytest
import torch


def test_linear_relu_copy_and_identity():
    from torch.ao.quantization import fuse_modules_qat
    from torch.ao.nn.intrinsic import LinearReLU
    assert importlib.import_module("torch.ao.quantization.fuse_modules").fuse_modules_qat is fuse_modules_qat
    assert pickle.loads(pickle.dumps(LinearReLU)) is LinearReLU
    net = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.ReLU())
    x = torch.tensor([[1., 2., -1.], [-3., 4., 5.]])
    reference = net(x).detach().clone()
    fused = fuse_modules_qat(net, ["0", "1"])
    assert fused is not net and type(net[0]) is torch.nn.Linear
    assert isinstance(fused[0], LinearReLU) and isinstance(fused[1], torch.nn.Identity)
    assert fused[0][0].weight is not net[0].weight
    torch.testing.assert_close(fused(x), reference)


def test_nested_activation_pairs_inplace():
    from torch.ao.quantization import fuse_modules_qat
    from torch.ao.nn.intrinsic import ConvReLU2d
    conv = torch.nn.Conv2d(1, 2, 1)
    mlp = torch.nn.Linear(2, 3)
    net = torch.nn.Sequential(
        torch.nn.Sequential(conv, torch.nn.ReLU()),
        torch.nn.Sequential(mlp, torch.nn.ReLU()),
    )
    x = torch.tensor([[[[-1., 1.], [2., 0.]]]])
    expected = net[0](x).detach().clone()
    groups = [["0.0", "0.1"], ["1.0", "1.1"]]
    assert fuse_modules_qat(net, groups, inplace=True) is net
    assert isinstance(net[0][0], ConvReLU2d) and net[0][0][0] is conv
    assert net[1][0][0] is mlp
    assert isinstance(net[0][1], torch.nn.Identity)
    torch.testing.assert_close(net[0](x), expected)


def test_custom_fuser_and_invalid_pair():
    from torch.ao.quantization import fuse_modules_qat
    net = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Sigmoid())
    with pytest.raises(AssertionError):
        fuse_modules_qat(net, ["0", "1"], inplace=True)
    calls = []

    def custom(layers, is_qat, mapping):
        calls.append((layers, is_qat, mapping))
        return [torch.nn.Sequential(*layers), torch.nn.Identity()]

    layers = [net[0], net[1]]
    mapping = {(type(net[0]), type(net[1])): custom}
    config = {"additional_fuser_method_mapping": mapping}
    fuse_modules_qat(net, ["0", "1"], inplace=True, fuser_func=custom, fuse_custom_config_dict=config)
    assert calls == [(layers, True, mapping)]
    assert net[0][0] is layers[0] and isinstance(net[1], torch.nn.Identity)


@pytest.mark.parametrize("inplace", [True, False])
def test_boundary_hooks_run_once_on_group_and_preserve_outputs(inplace):
    from torch.ao.quantization import fuse_modules_qat

    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.ReLU())
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2))
    events = []

    def before(mod, args):
        events.append(("before", mod))
        return (args[0] + 1,)

    def after(mod, args, result):
        events.append(("after", mod))
        return result + 2

    model[0].register_forward_pre_hook(before)
    model[1].register_forward_hook(after)
    fused = fuse_modules_qat(model, ["0", "1"], inplace=inplace)
    x = torch.tensor([[-2., 3.]])
    torch.testing.assert_close(fused(x), torch.tensor([[2., 6.]]))
    assert events == [("before", fused[0]), ("after", fused[0])]
    if not inplace:
        events.clear()
        torch.testing.assert_close(model(x), torch.tensor([[2., 6.]]))
        assert events == [("before", model[0]), ("after", model[1])]


def test_intrinsic_keyword_arguments():
    from torch.ao.nn.intrinsic import ConvReLU2d, LinearReLU

    linear = torch.nn.Linear(2, 3)
    conv = torch.nn.Conv2d(1, 2, 3)
    relu = torch.nn.ReLU()
    assert LinearReLU(linear=linear, relu=relu)[0] is linear
    assert ConvReLU2d(conv=conv, relu=relu)[1] is relu
    with pytest.raises(TypeError):
        LinearReLU(layer=linear, activation=relu)
