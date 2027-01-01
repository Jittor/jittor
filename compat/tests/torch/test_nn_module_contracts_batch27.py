"""PyTorch 2.11 module contracts for #19252 and #19257–#19260."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.parameter import is_lazy


def check_values(actual, expected):
    np.testing.assert_allclose(actual.detach().cpu().numpy(), expected, rtol=2e-6, atol=2e-6)


def test_bilinear_features_and_disabled_bias():
    layer = nn.Bilinear(3, 4, 5)
    assert (layer.in1_features, layer.in2_features, layer.out_features) == (3, 4, 5)
    assert isinstance(layer.bias, nn.Parameter)
    layer = nn.Bilinear(3, 4, 5, bias=False)
    assert layer.bias is None and list(layer.state_dict()) == ["weight"]
    with torch.no_grad():
        layer.weight.copy_(torch.arange(60, dtype=torch.float32).reshape(5, 3, 4) / 100)
    out = layer(torch.tensor([[1., 2., 3.]]), torch.tensor([[.5, -1., 2., .25]]))
    check_values(out, [[.785, 2.045, 3.305, 4.565, 5.825001]])


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_constant_padding_and_transpose_defaults(rank):
    pad = getattr(nn, f"ConstantPad{rank}d")
    widths = tuple(range(1, rank * 2 + 1))
    layer = pad(widths, .5)
    assert layer.padding == widths and layer.value == .5
    assert pad(2, 0).padding == (2,) * (2 * rank)
    conv = getattr(nn, f"ConvTranspose{rank}d")
    assert conv(2, 3, 2).padding_mode == "zeros"
    assert conv(2, 3, 2, padding_mode="zeros").padding_mode == "zeros"
    with pytest.raises(ValueError):
        conv(2, 3, 2, padding_mode="reflect")


def test_activation_arguments_and_parameters():
    assert nn.MaxPool1d(3, stride=2, padding=1, dilation=1, ceil_mode=True).dilation == 1
    assert nn.GELU().approximate == "none"
    assert nn.GELU(approximate="tanh").approximate == "tanh"
    for cls in (nn.Softmax, nn.LogSoftmax):
        assert cls().dim is None and cls(1).dim == cls(dim=1).dim == 1
        layer = cls(1)
        layer.dim = 0
        check_values(layer(torch.zeros(2, 3)), np.full((2, 3), .5 if cls is nn.Softmax else np.log(.5)))
    layer = nn.PReLU(3, init=.5)
    assert isinstance(layer.weight, nn.Parameter)
    assert layer.num_parameters == 3 and layer.init == .5
    check_values(layer.weight, [.5] * 3)


@pytest.mark.parametrize("cls,kwargs,mode", [
    (nn.RNN, {}, "RNN_TANH"),
    (nn.RNN, {"nonlinearity": "relu"}, "RNN_RELU"),
    (nn.LSTM, {}, "LSTM"),
    (nn.GRU, {}, "GRU"),
    (nn.RNN, dict(num_layers=2, bias=False, bidirectional=True, batch_first=True), "RNN_TANH"),
    (nn.LSTM, dict(num_layers=2, proj_size=2, bidirectional=True), "LSTM"),
])
def test_rnn_flat_weights_follow_checkpoint_order(cls, kwargs, mode):
    layer = cls(3, 5, **kwargs)
    assert layer.mode == mode
    if cls is nn.RNN:
        assert layer.nonlinearity == mode[4:].lower()
    else:
        assert not hasattr(layer, "nonlinearity")
    names = ["weight_ih", "weight_hh"]
    if kwargs.get("bias", True):
        names += ["bias_ih", "bias_hh"]
    if "proj_size" in kwargs:
        names.append("weight_hr")
    blocks = ["l0", "l0_reverse", "l1", "l1_reverse"] if kwargs.get("bidirectional") else ["l0"]
    expected = [f"{name}_{block}" for block in blocks for name in names]
    assert layer._flat_weights_names == expected
    assert list(dict(layer.named_parameters())) == list(layer.state_dict()) == expected
    assert layer.flatten_parameters() is None
    assert [len(group) for group in layer.all_weights] == [len(names)] * len(blocks)
    params = [getattr(layer, key) for key in expected]
    assert list(map(id, params)) == list(map(id, layer._flat_weights))
    assert list(map(id, params)) == [id(p) for group in layer.all_weights for p in group]
    if "proj_size" in kwargs:
        assert [tuple(p.shape) for p in layer.all_weights[2]] == [(20, 4), (20, 2), (20,), (20,), (2, 5)]
    replacement = nn.Parameter(torch.ones_like(layer.weight_ih_l0))
    layer.weight_ih_l0 = replacement
    assert layer._flat_weights[0] is replacement and layer.all_weights[0][0] is replacement


@pytest.mark.parametrize("cls", [nn.RNNCell, nn.LSTMCell, nn.GRUCell])
def test_recurrent_cell_sizes(cls):
    cell = cls(3, 5)
    assert (cell.input_size, cell.hidden_size) == (3, 5)
    assert hasattr(cell, "nonlinearity") == (cls is nn.RNNCell)


BN_BUFFERS = ["running_mean", "running_var", "num_batches_tracked"]


@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("affine,track", [(True, True), (True, False), (False, True), (False, False)])
def test_batchnorm_optional_state_and_lazy_materialization(rank, affine, track):
    eager_cls = getattr(nn, f"BatchNorm{rank}d")
    lazy_cls = getattr(nn, f"LazyBatchNorm{rank}d")
    assert eager_cls is getattr(nn.modules.batchnorm, eager_cls.__name__)
    assert lazy_cls is getattr(nn.modules.batchnorm, lazy_cls.__name__)
    kwargs = dict(affine=affine, track_running_stats=track)
    eager, lazy = eager_cls(3, **kwargs), lazy_cls(**kwargs)
    assert lazy.num_features == 0 and lazy.has_uninitialized_params() == (affine or track)
    params = ["weight", "bias"] if affine else []
    buffers = BN_BUFFERS if track else []
    holders = [lazy.weight, lazy.bias, lazy.running_mean, lazy.running_var]
    assert [is_lazy(x) for x in holders] == [affine, affine, track, track]
    for layer in (eager, lazy):
        assert list(dict(layer.named_parameters())) == params
        assert list(dict(layer.named_buffers())) == buffers
        assert list(layer.state_dict()) == params + buffers
        if not affine:
            assert layer.weight is layer.bias is None
        if not track:
            assert layer.running_mean is layer.running_var is layer.num_batches_tracked is None
    shape = (2, 3) + ((4,), (2, 2), (2, 1, 2))[rank - 1]
    x = torch.arange(24, dtype=torch.float32).reshape(shape) / 8.
    output = eager(x)
    check_values(output.reshape(-1)[:4], [-1.228837, -1.064992, -.901147, -.737302])
    check_values(lazy(input=x), output.detach().numpy())
    assert type(lazy) is eager_cls
    assert all(a is b for a, b in zip(holders, (lazy.weight, lazy.bias, lazy.running_mean, lazy.running_var)))
    assert lazy.num_features == (3 if affine or track else 0)
    for layer in (eager, lazy):
        assert list(layer.state_dict()) == params + buffers
        if track:
            check_values(layer.running_mean, [.09375, .14375, .19375])
            check_values(layer.running_var, [.966518] * 3)
            assert layer.num_batches_tracked.item() == 1
        else:
            check_values(layer.eval()(x), output.detach().numpy())


def test_lazy_batchnorm_load_preserves_checkpoint_and_dtype():
    source = nn.BatchNorm1d(3, dtype=torch.float64)
    with torch.no_grad():
        source.weight.fill_(2.)
        source.running_mean.fill_(.75)
    lazy = nn.LazyBatchNorm1d(dtype=torch.float64)
    weight = lazy.weight
    lazy.load_state_dict(source.state_dict())
    x = torch.ones(2, 3, dtype=torch.float64)
    check_values(lazy.eval()(x), source.eval()(x).detach().numpy())
    assert lazy.weight is weight and weight.dtype == torch.float64
    assert lazy.running_mean.dtype == torch.float64 and lazy.num_features == 0


def test_groupnorm_and_batchnorm_without_affine():
    layer = nn.GroupNorm(2, 4, affine=False)
    assert layer.weight is layer.bias is None
    assert not layer.state_dict()
    check_values(layer(torch.arange(4, dtype=torch.float32).reshape(1, 4)), [[-.99998, .99998] * 2])
    x = torch.tensor([[[0., 1.], [2., 3.]]])
    check_values(nn.BatchNorm1d(2, affine=False)(x), [[[-.99998, .99998]] * 2])


@pytest.mark.parametrize("shape,kwargs", [(3, {}), ((2, 3), {"eps": 1e-6}), (3, {"elementwise_affine": False})])
def test_rmsnorm_affine(shape, kwargs):
    layer = nn.RMSNorm(shape, **kwargs)
    assert layer.elementwise_affine is kwargs.get("elementwise_affine", True)
    assert layer.normalized_shape == ((3,) if shape == 3 else shape)
    assert layer.eps == kwargs.get("eps")
    assert (layer.weight is not None) == layer.elementwise_affine
    assert list(layer.state_dict()) == (["weight"] if layer.elementwise_affine else [])


@pytest.mark.parametrize("cls", [nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d])
@pytest.mark.parametrize("affine,track", [(True, True), (False, False)])
def test_sync_batchnorm_replaces_only_batchnorm(cls, affine, track):
    layer = cls(3, eps=.002, momentum=None, affine=affine, track_running_stats=track).eval()
    group = object()
    result = nn.SyncBatchNorm.convert_sync_batchnorm(layer, group)
    assert result is not layer and type(layer) is cls
    assert not hasattr(layer, "sync") and not hasattr(layer, "process_group")
    assert type(result) is nn.modules.batchnorm.SyncBatchNorm is nn.SyncBatchNorm
    assert not isinstance(result, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    assert not hasattr(result, "sync") and result.process_group is group
    assert result.training is False and result.eps == .002 and result.momentum is None
    assert result.affine is affine and result.track_running_stats is track
    assert list(result.state_dict()) == list(layer.state_dict())
    for key in ["weight", "bias"] + BN_BUFFERS:
        assert getattr(result, key) is getattr(layer, key)


def test_sync_batchnorm_nested_conversion_and_forward():
    bn = nn.BatchNorm2d(3)
    model = nn.Sequential(bn, nn.ReLU(), nn.Sequential(nn.BatchNorm1d(3)))
    before = model.state_dict()
    assert nn.SyncBatchNorm.convert_sync_batchnorm(model) is model
    assert type(model[0]) is type(model[2][0]) is nn.SyncBatchNorm
    assert model[0].process_group is None and type(bn) is nn.BatchNorm2d
    assert list(model.state_dict()) == list(before)
    model.load_state_dict(before)
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
    check_values(model[0](x), nn.BatchNorm2d(3)(x).detach().numpy())


@pytest.mark.parametrize("options", [
    {}, {"include_last_offset": True}, {"padding_idx": 0}, {"max_norm": .5},
    {"norm_type": 1.}, {"scale_grad_by_freq": True}, {"sparse": True},
])
def test_embedding_bag_constructor_and_forward(options):
    layer = nn.EmbeddingBag(8, 4, **options)
    for name, value in options.items():
        assert getattr(layer, name) == value
    assert list(layer.state_dict()) == ["weight"]
    if "padding_idx" in options:
        check_values(layer.weight[0], np.zeros(4))
    with torch.no_grad():
        layer.weight.copy_(torch.arange(32, dtype=torch.float32).reshape(8, 4) / 10.)
    if options.get("include_last_offset"):
        y = layer(torch.tensor([1, 2, 3, 0, 2, 5, 7, 1, 1, 1]), torch.tensor([0, 4, 8, 10]))
        assert tuple(y.shape) == (3, 4)
        check_values(y[0], [.6, .7, .8, .9])
    else:
        y = layer(torch.tensor([[1, 2, 3, 4], [0, 2, 5, 7], [1, 1, 1, 1]]))
        if "max_norm" in options:
            check_values(y[0], [.209207, .235055, .260902, .28675])
            check_values(layer.weight.sum(), 16.765591)
        else:
            check_values(y[0], [1., 1.1, 1.2, 1.3])
        if "padding_idx" in options:
            check_values(y[1], np.arange(4) / 10 + 5.6 / 3)


def test_embedding_bag_supplied_weight_and_padding_checks():
    data = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    layer = nn.EmbeddingBag(4, 3, None, 2., False, "sum", False, data, False, -1)
    assert layer.padding_idx == 3 and layer.mode == "sum"
    assert isinstance(layer.weight, nn.Parameter) and layer.weight.requires_grad
    assert layer.weight.dtype == torch.float64 and not data.requires_grad
    check_values(layer(torch.tensor([[1, 2, 3]])), [[9., 11., 13.]])
    restored = nn.EmbeddingBag(4, 3, device="cpu", dtype=torch.float64)
    assert restored.weight.device.type == "cpu" and restored.weight.dtype == torch.float64
    restored.load_state_dict(layer.state_dict())
    check_values(restored.weight, data.numpy())
    for invalid in (-5, 4):
        with pytest.raises(AssertionError, match="padding_idx"):
            nn.EmbeddingBag(4, 3, padding_idx=invalid)
    with pytest.raises(AssertionError, match="Shape"):
        nn.EmbeddingBag(3, 4, _weight=data)
