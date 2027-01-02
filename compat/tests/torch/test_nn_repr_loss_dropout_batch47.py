"""Regression tests for Batch 47 nn contracts (#19606, #19607, #19612, #19614)."""

from collections import OrderedDict
import inspect
import pickle
import pytest
try:
    import jittor as jt
except ImportError:
    jt = None
import torch
import torch.nn as nn
import torch.nn.functional as F


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_loss_legacy_reduction_and_forward_values_19606(device):
    x = torch.tensor([1.0, -2.0, 3.0], device=device)
    y = torch.zeros(3, device=device)

    for mod in (
        nn.MSELoss(None, None, "sum"),
        nn.MSELoss(size_average=False, reduce=True),
        nn.MSELoss(size_average=False),
        nn.MSELoss(0),
    ):
        assert mod.reduction == "sum"
        assert float(mod(x, y).item()) == pytest.approx(14.0)

    m_none = nn.MSELoss(0, 0)
    assert m_none.reduction == "none"
    assert m_none(x, y).detach().cpu().tolist() == pytest.approx([1.0, 4.0, 9.0])

    m_mean = nn.MSELoss(1)
    assert m_mean.reduction == "mean"
    assert float(m_mean(x, y).item()) == pytest.approx(14.0 / 3.0)

    for mod in (
        nn.L1Loss(0),
        nn.L1Loss(size_average=False),
        nn.L1Loss(None, None, "sum"),
    ):
        assert mod.reduction == "sum"
        assert float(mod(x, y).item()) == pytest.approx(6.0)

    kl_in = torch.tensor([[0.2, 0.5, 0.3], [0.1, 0.6, 0.3]], device=device)
    kl_t = torch.tensor([[0.3, 0.4, 0.3], [0.2, 0.5, 0.3]], device=device)
    for mod in (
        nn.KLDivLoss(None, None, "sum"),
        nn.KLDivLoss(size_average=False, reduce=True),
        nn.KLDivLoss(0),
    ):
        assert mod.reduction == "sum"
        assert round(float(mod(kl_in, kl_t).item()), 5) == -2.87855

    kl_lt = nn.KLDivLoss(0, log_target=True)
    assert kl_lt.reduction == "sum" and kl_lt.log_target is True
    expected_lt = F.kl_div(kl_in, kl_t.log(), reduction="sum", log_target=True)
    assert float(kl_lt(kl_in, kl_t.log()).item()) == pytest.approx(float(expected_lt.item()))


def test_loss_buffer_validation_and_error_messages_19606():
    with pytest.raises(
        TypeError,
        match=r"^_Loss\.__init__\(\) got an unexpected keyword argument 'foo'$",
    ):
        nn.MSELoss(foo=1)

    buf_msg = r"^cannot assign 'int' object to buffer 'weight' \(torch Tensor or None required\)$"
    for cls in (nn.BCELoss, nn.BCEWithLogitsLoss, nn.CrossEntropyLoss, nn.NLLLoss):
        with pytest.raises(TypeError, match=buf_msg):
            cls(0)

    with pytest.raises(
        TypeError,
        match=r"^cannot assign 'int' object to buffer 'pos_weight' \(torch Tensor or None required\)$",
    ):
        nn.BCEWithLogitsLoss(pos_weight=0)

    x = torch.tensor([1.0, -2.0, 3.0])
    y = torch.zeros(3)
    kl_in = torch.tensor([[0.2, 0.5, 0.3], [0.1, 0.6, 0.3]])
    kl_t = torch.tensor([[0.3, 0.4, 0.3], [0.2, 0.5, 0.3]])
    logits = torch.tensor([[0.1, 0.2, 0.7], [0.6, 0.2, 0.2]])
    tg = torch.tensor([0, 2])

    with pytest.raises(ValueError, match=r"^0 is not a valid value for reduction$"):
        nn.MSELoss(reduction=0)(x, y)

    for fn in (
        lambda: nn.MSELoss(reduction="bad")(x, y),
        lambda: nn.KLDivLoss(reduction="bad")(kl_in, kl_t),
        lambda: nn.CrossEntropyLoss(reduction="bad")(logits, tg),
        lambda: F.mse_loss(x, y, reduction="bad"),
        lambda: F.l1_loss(x, y, reduction="bad"),
        lambda: F.kl_div(kl_in, kl_t, reduction="bad"),
        lambda: F.cross_entropy(logits, tg, reduction="bad"),
    ):
        with pytest.raises(ValueError, match=r"^bad is not a valid value for reduction$"):
            fn()

    shape_msg = (
        r"^weight tensor should be defined either for all 3 classes or no classes "
        r"but got weight tensor of shape: \[2\]$"
    )
    with pytest.raises(RuntimeError, match=shape_msg):
        nn.CrossEntropyLoss(weight=torch.ones(2))(logits, tg)
    with pytest.raises(RuntimeError, match=shape_msg):
        nn.NLLLoss(weight=torch.ones(2))(F.log_softmax(logits, dim=1), tg)

    assert issubclass(nn.MSELoss, nn.modules.loss._Loss)
    assert issubclass(nn.L1Loss, nn.modules.loss._Loss)
    assert issubclass(nn.KLDivLoss, nn.modules.loss._Loss)
    assert issubclass(nn.CrossEntropyLoss, nn.modules.loss._WeightedLoss)
    assert issubclass(nn.NLLLoss, nn.modules.loss._WeightedLoss)
    assert issubclass(nn.BCELoss, nn.modules.loss._WeightedLoss)


@pytest.mark.parametrize(
    "cls",
    [nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout],
)
def test_dropout_type_preservation_repr_and_is_train_rejection_19607(cls):
    for p_val, expected_type, p_text in (
        (True, bool, "True"),
        (False, bool, "False"),
        (0, int, "0"),
        (1, int, "1"),
        (0.3, float, "0.3"),
    ):
        mod = cls(p_val)
        assert type(mod.p) is expected_type
        assert mod.p == p_val
        assert type(mod.inplace) is bool and mod.inplace is False
        assert mod.extra_repr() == f"p={p_text}, inplace=False"
        assert repr(mod) == f"{cls.__name__}(p={p_text}, inplace=False)"

    mod_bool_inp = cls(0.3, True)
    assert type(mod_bool_inp.inplace) is bool and mod_bool_inp.inplace is True
    assert mod_bool_inp.extra_repr() == "p=0.3, inplace=True"

    mod_int_inp = cls(0.3, inplace=1)
    assert type(mod_int_inp.inplace) is int and mod_int_inp.inplace == 1
    assert mod_int_inp.extra_repr() == "p=0.3, inplace=1"
    assert repr(mod_int_inp) == f"{cls.__name__}(p=0.3, inplace=1)"

    with pytest.raises(
        TypeError,
        match=r"^_DropoutNd\.__init__\(\) got an unexpected keyword argument 'is_train'$",
    ):
        cls(0.5, is_train=True)


@pytest.mark.parametrize("device", DEVICES)
def test_dropout_execution_with_bool_and_int_params_19607(device):
    shapes = {
        nn.Dropout: (2, 4),
        nn.Dropout1d: (2, 3, 4),
        nn.Dropout2d: (2, 3, 4, 4),
        nn.Dropout3d: (2, 3, 2, 2, 2),
        nn.AlphaDropout: (2, 4),
    }
    for cls, shape in shapes.items():
        x = torch.ones(shape, device=device)
        out_keep = cls(False)(x)
        assert torch.equal(out_keep, x)
        out_int0 = cls(0, inplace=1)(x.clone())
        assert torch.equal(out_int0, x)

    x_drop = torch.ones((2, 4), device=device)
    d_all = nn.Dropout(True)
    assert float(d_all(x_drop).abs().sum().item()) == 0.0
    d_all.eval()
    assert torch.equal(d_all(x_drop), x_drop)


def test_common_layer_repr_and_str_parity_19612():
    cases = [
        (lambda: nn.Linear(3, 4, bias=False), "Linear(in_features=3, out_features=4, bias=False)"),
        (
            lambda: nn.Conv2d(3, 8, 3, stride=2, padding=1, dilation=2, bias=False, padding_mode="reflect"),
            "Conv2d(3, 8, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), dilation=(2, 2), bias=False, padding_mode=reflect)",
        ),
        (lambda: nn.Conv1d(2, 4, 3, stride=1, padding=2), "Conv1d(2, 4, kernel_size=(3,), stride=(1,), padding=(2,))"),
        (lambda: nn.ConvTranspose2d(3, 4, 2, stride=2), "ConvTranspose2d(3, 4, kernel_size=(2, 2), stride=(2, 2))"),
        (
            lambda: nn.BatchNorm1d(4, eps=1e-3, momentum=0.2, affine=False, track_running_stats=False),
            "BatchNorm1d(4, eps=0.001, momentum=0.2, affine=False, track_running_stats=False)",
        ),
        (lambda: nn.BatchNorm2d(8), "BatchNorm2d(8, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)"),
        (lambda: nn.GroupNorm(2, 4, eps=1e-4, affine=False), "GroupNorm(2, 4, eps=0.0001, affine=False)"),
        (
            lambda: nn.LayerNorm((4, 5), eps=1e-5, elementwise_affine=False, bias=False),
            "LayerNorm((4, 5), eps=1e-05, elementwise_affine=False)",
        ),
        (
            lambda: nn.InstanceNorm1d(4, eps=1e-4, momentum=0.2, affine=True, track_running_stats=True),
            "InstanceNorm1d(4, eps=0.0001, momentum=0.2, affine=True, track_running_stats=True)",
        ),
        (
            lambda: nn.Embedding(10, 4, padding_idx=1, max_norm=2.0, norm_type=2.0, scale_grad_by_freq=True, sparse=True),
            "Embedding(10, 4, padding_idx=1, max_norm=2.0, scale_grad_by_freq=True, sparse=True)",
        ),
        (
            lambda: nn.LSTM(4, 5, 2, bias=False, batch_first=True, dropout=0.1, bidirectional=True),
            "LSTM(4, 5, num_layers=2, bias=False, batch_first=True, dropout=0.1, bidirectional=True)",
        ),
        (lambda: nn.GRU(4, 5, 1, batch_first=True), "GRU(4, 5, batch_first=True)"),
        (
            lambda: nn.MultiheadAttention(4, 2, dropout=0.1, bias=False, batch_first=True),
            "MultiheadAttention(\n  (out_proj): NonDynamicallyQuantizableLinear(in_features=4, out_features=4, bias=False)\n)",
        ),
        (lambda: nn.Flatten(1, 2), "Flatten(start_dim=1, end_dim=2)"),
        (lambda: nn.Unflatten(1, (2, 2)), "Unflatten(dim=1, unflattened_size=(2, 2))"),
        (lambda: nn.Upsample(scale_factor=2, mode="nearest"), "Upsample(scale_factor=2.0, mode='nearest')"),
        (lambda: nn.PixelShuffle(2), "PixelShuffle(upscale_factor=2)"),
        (lambda: nn.RMSNorm(4, eps=1e-5), "RMSNorm((4,), eps=1e-05, elementwise_affine=True)"),
        (lambda: nn.LocalResponseNorm(3, alpha=1e-4, beta=0.5, k=2.0), "LocalResponseNorm(3, alpha=0.0001, beta=0.5, k=2.0)"),
        (lambda: nn.CosineSimilarity(dim=1, eps=1e-6), "CosineSimilarity()"),
        (lambda: nn.PairwiseDistance(p=2, eps=1e-6, keepdim=True), "PairwiseDistance()"),
        (
            lambda: nn.MaxPool2d(3, stride=2, padding=1, dilation=2, ceil_mode=True, return_indices=True),
            "MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=2, ceil_mode=True)",
        ),
        (
            lambda: nn.AvgPool2d(3, stride=2, padding=1, ceil_mode=True, count_include_pad=False),
            "AvgPool2d(kernel_size=3, stride=2, padding=1)",
        ),
        (lambda: nn.AdaptiveAvgPool2d((2, 3)), "AdaptiveAvgPool2d(output_size=(2, 3))"),
        (lambda: nn.ReplicationPad2d((1, 2, 3, 4)), "ReplicationPad2d((1, 2, 3, 4))"),
        (lambda: nn.ZeroPad2d((1, 2, 3, 4)), "ZeroPad2d((1, 2, 3, 4))"),
        (lambda: nn.ConstantPad2d((1, 2, 3, 4), 0.5), "ConstantPad2d(padding=(1, 2, 3, 4), value=0.5)"),
    ]
    for factory, expected in cases:
        mod = factory()
        assert repr(mod) == expected
        assert str(mod) == expected
    mha_params = list(inspect.signature(nn.MultiheadAttention).parameters)
    assert "embed_dim" in mha_params and mha_params[:2] == ["embed_dim", "num_heads"]


def test_containers_nested_tree_and_parent_extra_repr_19612():
    seq = nn.Sequential(nn.Tanh(), nn.Linear(2, 3))
    seq_expected = "Sequential(\n  (0): Tanh()\n  (1): Linear(in_features=2, out_features=3, bias=True)\n)"
    assert repr(seq) == seq_expected and str(seq) == seq_expected

    named = nn.Sequential(OrderedDict([("act", nn.Tanh()), ("fc", nn.Linear(2, 3))]))
    named_expected = "Sequential(\n  (act): Tanh()\n  (fc): Linear(in_features=2, out_features=3, bias=True)\n)"
    assert repr(named) == named_expected and str(named) == named_expected

    ml = nn.ModuleList([nn.Tanh(), nn.Linear(2, 3)])
    ml_expected = "ModuleList(\n  (0): Tanh()\n  (1): Linear(in_features=2, out_features=3, bias=True)\n)"
    assert repr(ml) == ml_expected and str(ml) == ml_expected

    ml_rep = nn.ModuleList([nn.Linear(2, 3), nn.Linear(2, 3), nn.ReLU(), nn.Linear(2, 3)])
    ml_rep_expected = (
        "ModuleList(\n"
        "  (0-1): 2 x Linear(in_features=2, out_features=3, bias=True)\n"
        "  (2): ReLU()\n"
        "  (3): Linear(in_features=2, out_features=3, bias=True)\n"
        ")"
    )
    assert repr(ml_rep) == ml_rep_expected and str(ml_rep) == ml_rep_expected

    ml_nested_rep = nn.ModuleList([
        nn.Sequential(nn.ReLU(), nn.Linear(2, 3)),
        nn.Sequential(nn.ReLU(), nn.Linear(2, 3)),
        nn.Tanh(),
    ])
    ml_nested_expected = (
        "ModuleList(\n"
        "  (0-1): 2 x Sequential(\n"
        "    (0): ReLU()\n"
        "    (1): Linear(in_features=2, out_features=3, bias=True)\n"
        "  )\n"
        "  (2): Tanh()\n"
        ")"
    )
    assert repr(ml_nested_rep) == ml_nested_expected and str(ml_nested_rep) == ml_nested_expected

    md = nn.ModuleDict({"act": nn.Tanh(), "fc": nn.Linear(2, 3)})
    md_expected = "ModuleDict(\n  (act): Tanh()\n  (fc): Linear(in_features=2, out_features=3, bias=True)\n)"
    assert repr(md) == md_expected and str(md) == md_expected

    assert repr(nn.Sequential()) == "Sequential()"
    assert repr(nn.ModuleList()) == "ModuleList()"
    assert repr(nn.ModuleDict()) == "ModuleDict()"
    assert repr(nn.Module()) == "Module()"

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 2, 3, padding=1)
            self.bn = nn.BatchNorm2d(2)
            self.act = nn.Tanh()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Block()
            self.head = nn.Linear(2, 3)

    class WithReprChildless(nn.Module):
        def __init__(self):
            super().__init__()
            self.alpha = 0.5

        def extra_repr(self):
            return f"alpha={self.alpha}"

    class WithReprChild(nn.Module):
        def __init__(self):
            super().__init__()
            self.alpha = 0.5
            self.child = nn.Linear(2, 3)

        def extra_repr(self):
            return f"alpha={self.alpha}"

    expected_net = (
        "Net(\n"
        "  (block): Block(\n"
        "    (conv): Conv2d(1, 2, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))\n"
        "    (bn): BatchNorm2d(2, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)\n"
        "    (act): Tanh()\n"
        "  )\n"
        "  (head): Linear(in_features=2, out_features=3, bias=True)\n"
        ")"
    )
    assert repr(Net()) == expected_net and str(Net()) == expected_net
    assert repr(WithReprChildless()) == "WithReprChildless(alpha=0.5)"

    expected_with_child = (
        "WithReprChild(\n"
        "  alpha=0.5\n"
        "  (child): Linear(in_features=2, out_features=3, bias=True)\n"
        ")"
    )
    assert repr(WithReprChild()) == expected_with_child
    assert str(WithReprChild()) == expected_with_child
    assert repr(nn.Sequential(WithReprChild())) == (
        "Sequential(\n"
        "  (0): WithReprChild(\n"
        "    alpha=0.5\n"
        "    (child): Linear(in_features=2, out_features=3, bias=True)\n"
        "  )\n"
        ")"
    )


def test_class_identities_and_pickle_roundtrip_19612():
    expected_modules = {
        "Module": "torch.nn.modules.module",
        "Sequential": "torch.nn.modules.container",
        "ModuleList": "torch.nn.modules.container",
        "ModuleDict": "torch.nn.modules.container",
        "Linear": "torch.nn.modules.linear",
        "Conv1d": "torch.nn.modules.conv",
        "Conv2d": "torch.nn.modules.conv",
        "Conv3d": "torch.nn.modules.conv",
        "ConvTranspose2d": "torch.nn.modules.conv",
        "BatchNorm2d": "torch.nn.modules.batchnorm",
        "LayerNorm": "torch.nn.modules.normalization",
        "Embedding": "torch.nn.modules.sparse",
        "LSTM": "torch.nn.modules.rnn",
        "GRU": "torch.nn.modules.rnn",
        "RNN": "torch.nn.modules.rnn",
        "MultiheadAttention": "torch.nn.modules.activation",
        "MaxPool2d": "torch.nn.modules.pooling",
        "AvgPool2d": "torch.nn.modules.pooling",
        "AdaptiveAvgPool2d": "torch.nn.modules.pooling",
        "Flatten": "torch.nn.modules.flatten",
        "Upsample": "torch.nn.modules.upsampling",
        "PixelShuffle": "torch.nn.modules.pixelshuffle",
    }
    for name, mod_path in expected_modules.items():
        cls = getattr(nn, name)
        assert cls.__name__ == name
        assert cls.__qualname__ == name
        assert cls.__module__ == mod_path
        submod_name = mod_path.rsplit(".", 1)[-1]
        assert getattr(getattr(nn.modules, submod_name), name) is cls
        assert pickle.loads(pickle.dumps(cls)) is cls

    for inst in (nn.Conv2d(2, 4, 3), nn.ConvTranspose2d(2, 4, 2), nn.MaxPool2d(3, stride=2, dilation=2)):
        restored = pickle.loads(pickle.dumps(inst))
        assert type(restored) is type(inst)
        assert repr(restored) == repr(inst)


@pytest.mark.parametrize("device", DEVICES)
def test_maxpool_no_hidden_child_and_forward_backward_19612(device):
    pool_specs = [
        (nn.MaxPool1d, {"kernel_size": 3}, "MaxPool1d(kernel_size=3, stride=3, padding=0, dilation=1, ceil_mode=False)"),
        (
            nn.MaxPool1d,
            {"kernel_size": 3, "stride": 2, "padding": 1, "dilation": 2, "ceil_mode": True, "return_indices": True},
            "MaxPool1d(kernel_size=3, stride=2, padding=1, dilation=2, ceil_mode=True)",
        ),
        (nn.MaxPool2d, {"kernel_size": 3}, "MaxPool2d(kernel_size=3, stride=3, padding=0, dilation=1, ceil_mode=False)"),
        (nn.MaxPool2d, {"kernel_size": 3, "stride": 2}, "MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1, ceil_mode=False)"),
        (
            nn.MaxPool2d,
            {"kernel_size": 3, "stride": 2, "padding": 1, "dilation": 2},
            "MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=2, ceil_mode=False)",
        ),
        (nn.MaxPool2d, {"kernel_size": 3, "padding": 2}, "MaxPool2d(kernel_size=3, stride=3, padding=2, dilation=1, ceil_mode=False)"),
        (nn.MaxPool3d, {"kernel_size": 3, "return_indices": True}, "MaxPool3d(kernel_size=3, stride=3, padding=0, dilation=1, ceil_mode=False)"),
    ]
    for cls, kw, expected in pool_specs:
        m = cls(**kw)
        assert list(m.named_children()) == []
        assert "_layer" not in m._modules
        assert repr(m) == expected and str(m) == expected

    if jt is not None:
        native_pool = jt.nn.MaxPool2d(2)
        assert "_layer" in native_pool.__dict__

    x1 = torch.arange(12.0, device=device).reshape(1, 2, 6).requires_grad_(True)
    y1, idx1 = nn.MaxPool1d(2, stride=2, return_indices=True)(x1)
    assert tuple(y1.shape) == (1, 2, 3) and tuple(idx1.shape) == (1, 2, 3)
    y1.sum().backward()
    assert x1.grad is not None and float(x1.grad.sum().item()) == 6.0

    x2 = torch.arange(float(2 * 7 * 7), device=device).reshape(1, 2, 7, 7).requires_grad_(True)
    y2, idx2 = nn.MaxPool2d(3, stride=2, padding=1, dilation=2, return_indices=True)(x2)
    assert tuple(y2.shape) == (1, 2, 3, 3) and tuple(idx2.shape) == (1, 2, 3, 3)
    assert float(y2.sum().item()) == pytest.approx(1065.0)
    y2.sum().backward()
    assert x2.grad is not None and float(x2.grad.sum().item()) == 18.0

    x3 = torch.arange(float(16), device=device).reshape(1, 1, 2, 2, 4)
    y3 = nn.MaxPool3d((2, 2, 2))(x3)
    assert tuple(y3.shape) == (1, 1, 1, 1, 2)
    assert y3.flatten().detach().cpu().tolist() == [13.0, 15.0]


def test_activation_repr_extra_repr_and_constructor_validation_19614():
    defaults = [
        ("ReLU", (), "ReLU()", ""),
        ("ReLU6", (), "ReLU6()", ""),
        ("SiLU", (), "SiLU()", ""),
        ("Mish", (), "Mish()", ""),
        ("Hardswish", (), "Hardswish()", ""),
        ("Hardsigmoid", (), "Hardsigmoid()", ""),
        ("LeakyReLU", (0.2,), "LeakyReLU(negative_slope=0.2)", "negative_slope=0.2"),
        ("ELU", (0.5,), "ELU(alpha=0.5)", "alpha=0.5"),
        ("RReLU", (0.1, 0.4), "RReLU(lower=0.1, upper=0.4)", "lower=0.1, upper=0.4"),
        ("Threshold", (0.5, 1.0), "Threshold(threshold=0.5, value=1.0)", "threshold=0.5, value=1.0"),
        ("CELU", (0.5,), "CELU(alpha=0.5)", "alpha=0.5"),
        ("SELU", (), "SELU()", ""),
        ("Hardtanh", (-1.0, 1.0), "Hardtanh(min_val=-1.0, max_val=1.0)", "min_val=-1.0, max_val=1.0"),
        ("Softplus", (), "Softplus(beta=1.0, threshold=20.0)", "beta=1.0, threshold=20.0"),
        ("Softplus", (2.0, 10.0), "Softplus(beta=2.0, threshold=10.0)", "beta=2.0, threshold=10.0"),
        ("Softsign", (), "Softsign()", ""),
        ("Tanhshrink", (), "Tanhshrink()", ""),
        ("Hardshrink", (0.3,), "Hardshrink(0.3)", "0.3"),
        ("Softshrink", (0.3,), "Softshrink(0.3)", "0.3"),
        ("Softmax", (1,), "Softmax(dim=1)", "dim=1"),
        ("LogSoftmax", (1,), "LogSoftmax(dim=1)", "dim=1"),
        ("Softmin", (1,), "Softmin(dim=1)", "dim=1"),
        ("GELU", (), "GELU(approximate='none')", "approximate='none'"),
        ("PReLU", (), "PReLU(num_parameters=1)", "num_parameters=1"),
        ("GLU", (1,), "GLU(dim=1)", "dim=1"),
        ("LogSigmoid", (), "LogSigmoid()", ""),
        ("Tanh", (), "Tanh()", ""),
        ("Sigmoid", (), "Sigmoid()", ""),
        ("Identity", (), "Identity()", ""),
    ]
    for name, args, exp_repr, exp_extra in defaults:
        mod = getattr(nn, name)(*args)
        assert repr(mod) == exp_repr
        assert str(mod) == exp_repr
        assert mod.extra_repr() == exp_extra

    inplace_specs = [
        ("ReLU", (), "inplace=True", ""),
        ("ReLU6", (), "inplace=True", ""),
        ("SiLU", (), "inplace=True", ""),
        ("Mish", (), "inplace=True", ""),
        ("Hardswish", (), "", ""),
        ("Hardsigmoid", (), "", ""),
        ("SELU", (), "inplace=True", ""),
        ("LeakyReLU", (0.2,), "negative_slope=0.2, inplace=True", "negative_slope=0.2"),
        ("ELU", (0.5,), "alpha=0.5, inplace=True", "alpha=0.5"),
        ("RReLU", (0.1, 0.4), "lower=0.1, upper=0.4, inplace=True", "lower=0.1, upper=0.4"),
        ("Threshold", (0.5, 1.0), "threshold=0.5, value=1.0, inplace=True", "threshold=0.5, value=1.0"),
        ("CELU", (0.5,), "alpha=0.5, inplace=True", "alpha=0.5"),
        ("Hardtanh", (-1.0, 1.0), "min_val=-1.0, max_val=1.0, inplace=True", "min_val=-1.0, max_val=1.0"),
    ]
    for name, args, truthy_extra, falsy_extra in inplace_specs:
        cls = getattr(nn, name)
        for truthy_val in (True, 1, "yes"):
            mod_t = cls(*args, inplace=truthy_val)
            assert mod_t.extra_repr() == truthy_extra
            assert repr(mod_t) == (f"{name}({truthy_extra})" if truthy_extra else f"{name}()")
        mod_f = cls(*args, inplace=False)
        assert mod_f.extra_repr() == falsy_extra
        assert repr(mod_f) == (f"{name}({falsy_extra})" if falsy_extra else f"{name}()")

    assert repr(nn.GELU(approximate="tanh")) == "GELU(approximate='tanh')"
    assert repr(nn.PReLU(num_parameters=2)) == "PReLU(num_parameters=2)"
    assert repr(nn.GLU(dim=2)) == "GLU(dim=2)"

    for cls_name, bad_kw in (
        ("Hardshrink", "inplace"),
        ("Softsign", "inplace"),
        ("Tanhshrink", "inplace"),
        ("Softplus", "inplace"),
        ("Softshrink", "inplace"),
        ("GELU", "inplace"),
        ("PReLU", "inplace"),
        ("ReLU", "bad_kw"),
        ("LeakyReLU", "bad_kw"),
    ):
        cls = getattr(nn, cls_name)
        with pytest.raises(
            TypeError,
            match=rf"^{cls_name}\.__init__\(\) got an unexpected keyword argument '{bad_kw}'$",
        ):
            cls(**{bad_kw: True})

    with pytest.raises(
        TypeError,
        match=r"^Hardshrink\.__init__\(\) takes from 1 to 2 positional arguments but 3 were given$",
    ):
        nn.Hardshrink(0.2, True)

    seq_act = nn.Sequential(nn.ReLU(), nn.LeakyReLU(0.2), nn.Softmax(dim=1))
    expected_seq = "Sequential(\n  (0): ReLU()\n  (1): LeakyReLU(negative_slope=0.2)\n  (2): Softmax(dim=1)\n)"
    assert repr(seq_act) == expected_seq and str(seq_act) == expected_seq
