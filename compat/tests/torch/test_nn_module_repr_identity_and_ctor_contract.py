"""Regression tests for nn module/activation repr, class identity, MaxPool children, and ctor errors."""
from collections import OrderedDict
import pickle
import pytest
import torch
import torch.nn as nn


def test_common_layer_repr_and_str_match_pytorch():
    cases = [
        (nn.Linear(3, 4, bias=False), "Linear(in_features=3, out_features=4, bias=False)"),
        (
            nn.Conv2d(3, 8, 3, stride=2, padding=1, dilation=2, bias=False, padding_mode="reflect"),
            "Conv2d(3, 8, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), dilation=(2, 2), bias=False, padding_mode=reflect)",
        ),
        (nn.Conv1d(2, 4, 3, stride=1, padding=2), "Conv1d(2, 4, kernel_size=(3,), stride=(1,), padding=(2,))"),
        (nn.ConvTranspose2d(3, 4, 2, stride=2), "ConvTranspose2d(3, 4, kernel_size=(2, 2), stride=(2, 2))"),
        (
            nn.BatchNorm1d(4, eps=1e-3, momentum=0.2, affine=False, track_running_stats=False),
            "BatchNorm1d(4, eps=0.001, momentum=0.2, affine=False, track_running_stats=False)",
        ),
        (nn.BatchNorm2d(8), "BatchNorm2d(8, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)"),
        (nn.GroupNorm(2, 4, eps=1e-4, affine=False), "GroupNorm(2, 4, eps=0.0001, affine=False)"),
        (
            nn.LayerNorm((4, 5), eps=1e-5, elementwise_affine=False, bias=False),
            "LayerNorm((4, 5), eps=1e-05, elementwise_affine=False)",
        ),
        (
            nn.InstanceNorm1d(4, eps=1e-4, momentum=0.2, affine=True, track_running_stats=True),
            "InstanceNorm1d(4, eps=0.0001, momentum=0.2, affine=True, track_running_stats=True)",
        ),
        (
            nn.Embedding(10, 4, padding_idx=1, max_norm=2.0, norm_type=2.0, scale_grad_by_freq=True, sparse=True),
            "Embedding(10, 4, padding_idx=1, max_norm=2.0, scale_grad_by_freq=True, sparse=True)",
        ),
        (
            nn.LSTM(4, 5, 2, bias=False, batch_first=True, dropout=0.1, bidirectional=True),
            "LSTM(4, 5, num_layers=2, bias=False, batch_first=True, dropout=0.1, bidirectional=True)",
        ),
        (nn.GRU(4, 5, 1, batch_first=True), "GRU(4, 5, batch_first=True)"),
        (
            nn.MultiheadAttention(4, 2, dropout=0.1, bias=False, batch_first=True),
            "MultiheadAttention(\n  (out_proj): NonDynamicallyQuantizableLinear(in_features=4, out_features=4, bias=False)\n)",
        ),
        (nn.Flatten(1, 2), "Flatten(start_dim=1, end_dim=2)"),
        (nn.Unflatten(1, (2, 2)), "Unflatten(dim=1, unflattened_size=(2, 2))"),
        (nn.Upsample(scale_factor=2, mode="nearest"), "Upsample(scale_factor=2.0, mode='nearest')"),
        (nn.PixelShuffle(2), "PixelShuffle(upscale_factor=2)"),
        (nn.RMSNorm(4, eps=1e-5), "RMSNorm((4,), eps=1e-05, elementwise_affine=True)"),
        (nn.LocalResponseNorm(3, alpha=1e-4, beta=0.5, k=2.0), "LocalResponseNorm(3, alpha=0.0001, beta=0.5, k=2.0)"),
        (nn.CosineSimilarity(dim=1, eps=1e-6), "CosineSimilarity()"),
        (nn.PairwiseDistance(p=2, eps=1e-6, keepdim=True), "PairwiseDistance()"),
        (nn.AvgPool2d(3, stride=2, padding=1, ceil_mode=True, count_include_pad=False), "AvgPool2d(kernel_size=3, stride=2, padding=1)"),
        (nn.AdaptiveAvgPool2d((2, 3)), "AdaptiveAvgPool2d(output_size=(2, 3))"),
        (nn.ReplicationPad2d((1, 2, 3, 4)), "ReplicationPad2d((1, 2, 3, 4))"),
        (nn.ZeroPad2d((1, 2, 3, 4)), "ZeroPad2d((1, 2, 3, 4))"),
        (nn.ConstantPad2d((1, 2, 3, 4), 0.5), "ConstantPad2d(padding=(1, 2, 3, 4), value=0.5)"),
    ]
    for module, expected in cases:
        assert repr(module) == expected
        assert str(module) == expected


def test_containers_nested_modules_and_parent_extra_repr():
    seq = nn.Sequential(nn.Tanh(), nn.Linear(2, 3))
    expected_seq = "Sequential(\n  (0): Tanh()\n  (1): Linear(in_features=2, out_features=3, bias=True)\n)"
    assert repr(seq) == expected_seq and str(seq) == expected_seq

    named = nn.Sequential(OrderedDict([("act", nn.Tanh()), ("fc", nn.Linear(2, 3))]))
    expected_named = "Sequential(\n  (act): Tanh()\n  (fc): Linear(in_features=2, out_features=3, bias=True)\n)"
    assert repr(named) == expected_named

    ml = nn.ModuleList([nn.Tanh(), nn.Linear(2, 3)])
    assert repr(ml) == "ModuleList(\n  (0): Tanh()\n  (1): Linear(in_features=2, out_features=3, bias=True)\n)"

    md = nn.ModuleDict({"act": nn.Tanh(), "fc": nn.Linear(2, 3)})
    assert repr(md) == "ModuleDict(\n  (act): Tanh()\n  (fc): Linear(in_features=2, out_features=3, bias=True)\n)"

    class WithReprChildless(nn.Module):
        def extra_repr(self):
            return "alpha=0.5"

    class WithReprChild(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = nn.Linear(2, 3)

        def extra_repr(self):
            return "alpha=0.5"

    assert repr(WithReprChildless()) == "WithReprChildless(alpha=0.5)"
    assert repr(WithReprChild()) == "WithReprChild(\n  alpha=0.5\n  (child): Linear(in_features=2, out_features=3, bias=True)\n)"
    assert repr(nn.Sequential()) == "Sequential()"
    assert repr(nn.ModuleList()) == "ModuleList()"
    assert repr(nn.ModuleDict()) == "ModuleDict()"
    assert repr(nn.Module()) == "Module()"


def test_class_identity_submodule_paths_and_pickle_roundtrip():
    expected = {
        "Module": ("Module", "torch.nn.modules.module"),
        "Sequential": ("Sequential", "torch.nn.modules.container"),
        "ModuleList": ("ModuleList", "torch.nn.modules.container"),
        "ModuleDict": ("ModuleDict", "torch.nn.modules.container"),
        "Linear": ("Linear", "torch.nn.modules.linear"),
        "Conv1d": ("Conv1d", "torch.nn.modules.conv"),
        "Conv2d": ("Conv2d", "torch.nn.modules.conv"),
        "Conv3d": ("Conv3d", "torch.nn.modules.conv"),
        "ConvTranspose2d": ("ConvTranspose2d", "torch.nn.modules.conv"),
        "BatchNorm2d": ("BatchNorm2d", "torch.nn.modules.batchnorm"),
        "LayerNorm": ("LayerNorm", "torch.nn.modules.normalization"),
        "Embedding": ("Embedding", "torch.nn.modules.sparse"),
        "LSTM": ("LSTM", "torch.nn.modules.rnn"),
        "GRU": ("GRU", "torch.nn.modules.rnn"),
        "RNN": ("RNN", "torch.nn.modules.rnn"),
        "MultiheadAttention": ("MultiheadAttention", "torch.nn.modules.activation"),
        "MaxPool2d": ("MaxPool2d", "torch.nn.modules.pooling"),
        "AvgPool2d": ("AvgPool2d", "torch.nn.modules.pooling"),
        "AdaptiveAvgPool2d": ("AdaptiveAvgPool2d", "torch.nn.modules.pooling"),
        "Flatten": ("Flatten", "torch.nn.modules.flatten"),
        "Upsample": ("Upsample", "torch.nn.modules.upsampling"),
        "PixelShuffle": ("PixelShuffle", "torch.nn.modules.pixelshuffle"),
    }
    for attr, (cls_name, mod_name) in expected.items():
        cls = getattr(nn, attr)
        assert cls.__name__ == cls_name
        assert cls.__qualname__ == cls_name
        assert cls.__module__ == mod_name
        assert pickle.loads(pickle.dumps(cls)) is cls

    conv2d = nn.Conv2d(1, 2, 3, padding=1)
    assert isinstance(conv2d, nn.Conv2d) and isinstance(conv2d, nn.Conv)
    assert tuple(conv2d(torch.ones(1, 1, 4, 4)).shape) == (1, 2, 4, 4)


def test_maxpool_hides_internal_layer_and_runs_forward():
    p1 = nn.MaxPool1d(3)
    p2 = nn.MaxPool2d(3, stride=2, padding=1, return_indices=True)
    p3 = nn.MaxPool3d(2, return_indices=True)
    assert repr(p1) == "MaxPool1d(kernel_size=3, stride=3, padding=0, dilation=1, ceil_mode=False)"
    assert repr(p2) == "MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)"
    assert repr(p3) == "MaxPool3d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)"
    assert list(p2.named_children()) == []
    assert list(p3.named_children()) == []
    out2, idx2 = p2(torch.arange(16.0).reshape(1, 1, 4, 4))
    assert tuple(out2.shape) == (1, 1, 2, 2) and tuple(idx2.shape) == (1, 1, 2, 2)
    out3, idx3 = p3(torch.arange(8.0).reshape(1, 1, 2, 2, 2))
    assert tuple(out3.shape) == (1, 1, 1, 1, 1) and tuple(idx3.shape) == (1, 1, 1, 1, 1)


def test_activation_repr_extra_repr_and_inplace_truthiness():
    cases = [
        (nn.LeakyReLU(0.2), "LeakyReLU(negative_slope=0.2)"),
        (nn.ELU(0.5), "ELU(alpha=0.5)"),
        (nn.RReLU(0.1, 0.4), "RReLU(lower=0.1, upper=0.4)"),
        (nn.Threshold(0.5, 1.0), "Threshold(threshold=0.5, value=1.0)"),
        (nn.CELU(0.5), "CELU(alpha=0.5)"),
        (nn.Softplus(2.0, 10.0), "Softplus(beta=2.0, threshold=10.0)"),
        (nn.Hardshrink(0.3), "Hardshrink(0.3)"),
        (nn.Softshrink(0.3), "Softshrink(0.3)"),
        (nn.Softmax(1), "Softmax(dim=1)"),
        (nn.LogSoftmax(1), "LogSoftmax(dim=1)"),
        (nn.Softmin(1), "Softmin(dim=1)"),
        (nn.GELU(), "GELU(approximate='none')"),
        (nn.GELU(approximate="tanh"), "GELU(approximate='tanh')"),
        (nn.PReLU(), "PReLU(num_parameters=1)"),
        (nn.PReLU(num_parameters=2), "PReLU(num_parameters=2)"),
        (nn.GLU(1), "GLU(dim=1)"),
        (nn.Hardswish(inplace=True), "Hardswish()"),
        (nn.Hardsigmoid(inplace=True), "Hardsigmoid()"),
        (nn.Hardtanh(-2.0, 2.0, inplace=True), "Hardtanh(min_val=-2.0, max_val=2.0, inplace=True)"),
    ]
    for module, expected in cases:
        assert repr(module) == expected and str(module) == expected

    for cls in (nn.ReLU, nn.ReLU6, nn.SiLU, nn.Mish, nn.SELU):
        for truthy in (True, 1, "yes"):
            assert repr(cls(inplace=truthy)) == f"{cls.__name__}(inplace=True)"
        assert repr(cls(inplace=False)) == f"{cls.__name__}()"

    for cls, args, prefix in (
        (nn.LeakyReLU, (0.2,), "negative_slope=0.2"),
        (nn.ELU, (0.5,), "alpha=0.5"),
        (nn.RReLU, (0.1, 0.4), "lower=0.1, upper=0.4"),
        (nn.Threshold, (0.5, 1.0), "threshold=0.5, value=1.0"),
        (nn.CELU, (0.5,), "alpha=0.5"),
    ):
        for truthy in (True, 1, "yes"):
            assert repr(cls(*args, inplace=truthy)) == f"{cls.__name__}({prefix}, inplace=True)"
        assert repr(cls(*args, inplace=False)) == f"{cls.__name__}({prefix})"

    seq = nn.Sequential(nn.ReLU(), nn.LeakyReLU(0.2), nn.Softmax(dim=1))
    assert repr(seq) == "Sequential(\n  (0): ReLU()\n  (1): LeakyReLU(negative_slope=0.2)\n  (2): Softmax(dim=1)\n)"


def test_constructor_validation_base_module_mixins_and_class_prefixed_errors():
    class Empty(nn.Module):
        pass

    class Mixin:
        def __init__(self, tag):
            self.tag = tag

    class WithMixin(nn.Module, Mixin):
        def __init__(self, tag):
            super().__init__(tag)

    assert WithMixin("ok").tag == "ok"
    assert repr(nn.Identity(bad_kw=1)) == "Identity()"
    assert repr(nn.Identity(1)) == "Identity()"

    error_cases = [
        (lambda: nn.Module(bad_kw=1), r"Module\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.Module(1), r"Module\.__init__\(\) takes 1 positional argument but 2 were given"),
        (lambda: Empty(bad_kw=1), r"Empty\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: Empty(1), r"Empty\.__init__\(\) takes 1 positional argument but 2 were given"),
        (lambda: nn.Tanhshrink(inplace=True), r"Tanhshrink\.__init__\(\) got an unexpected keyword argument 'inplace'"),
        (lambda: nn.Tanhshrink(1), r"Tanhshrink\.__init__\(\) takes 1 positional argument but 2 were given"),
        (lambda: nn.LogSigmoid(bad_kw=1), r"LogSigmoid\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.LogSigmoid(1), r"LogSigmoid\.__init__\(\) takes 1 positional argument but 2 were given"),
        (lambda: nn.Hardshrink(inplace=True), r"Hardshrink\.__init__\(\) got an unexpected keyword argument 'inplace'"),
        (lambda: nn.Hardshrink(0.2, True), r"Hardshrink\.__init__\(\) takes from 1 to 2 positional arguments but 3 were given"),
        (lambda: nn.Linear(3, 4, bad_kw=1), r"Linear\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.Linear(), r"Linear\.__init__\(\) missing 2 required positional arguments"),
        (lambda: nn.Embedding(10, 4, bad_kw=1), r"Embedding\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.Conv2d(3, 8, 3, bad_kw=1), r"Conv2d\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.Conv2d(3, 8), r"Conv2d\.__init__\(\) missing 1 required positional argument: 'kernel_size'"),
        (lambda: nn.ConvTranspose2d(3, 4, 2, bad_kw=1), r"ConvTranspose2d\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.BatchNorm2d(8, bad_kw=1), r"_BatchNorm\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.GroupNorm(2, 4, bad_kw=1), r"GroupNorm\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.GroupNorm(2), r"GroupNorm\.__init__\(\) missing 1 required positional argument: 'num_channels'"),
        (lambda: nn.LayerNorm((4, 5), bad_kw=1), r"LayerNorm\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.InstanceNorm2d(4, bad_kw=1), r"_InstanceNorm\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.LSTM(4, 8, bad_kw=1), r"RNNBase\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.LSTM(4), r"RNNBase\.__init__\(\) missing 1 required positional argument: 'hidden_size'"),
        (lambda: nn.MaxPool2d(2, bad_kw=1), r"_MaxPoolNd\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.MaxPool2d(), r"_MaxPoolNd\.__init__\(\) missing 1 required positional argument: 'kernel_size'"),
        (lambda: nn.AdaptiveAvgPool2d(2, bad_kw=1), r"_AdaptiveAvgPoolNd\.__init__\(\) got an unexpected keyword argument 'bad_kw'"),
        (lambda: nn.Sigmoid(1), r"Sigmoid\.__init__\(\) takes 1 positional argument but 2 were given"),
        (lambda: nn.Dropout1d(0.5, False, 1), r"_DropoutNd\.__init__\(\) takes from 1 to 3 positional arguments but 4 were given"),
    ]
    for fn, pattern in error_cases:
        with pytest.raises(TypeError, match=pattern):
            fn()
