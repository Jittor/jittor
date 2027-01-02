"""Regression tests for nn constructor positional mapping and visible signatures."""
import inspect
import numpy as np
import pytest
import torch
import torch.nn as nn


@pytest.mark.parametrize("cls", (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
def test_batchnorm_positional_track_running_stats_device_dtype_and_errors(cls):
    m_pos = cls(1, 1e-5, 0.1, True, False)
    m_kw = cls(1, track_running_stats=False)
    for m in (m_pos, m_kw):
        assert m.training is True
        assert m.track_running_stats is False
        assert not hasattr(m, "sync")
        assert m.running_mean is None
        assert m.running_var is None
        assert m.num_batches_tracked is None
        assert sorted(m.state_dict().keys()) == ["bias", "weight"]

    if cls is nn.BatchNorm2d:
        x = torch.arange(1.0, 9.0).reshape(2, 1, 2, 2)
        out_pos = m_pos(x).detach().numpy().reshape(-1)
        out_kw = m_kw(x).detach().numpy().reshape(-1)
        expected = np.array(
            [-1.5275, -1.0911, -0.6547, -0.2182, 0.2182, 0.6547, 1.0911, 1.5275],
            dtype=np.float32,
        )
        np.testing.assert_allclose(out_pos, expected, atol=1e-4)
        np.testing.assert_allclose(out_kw, expected, atol=1e-4)

    m_dt = cls(8, 1e-5, 0.1, True, True, None, torch.float64)
    assert m_dt.training is True
    assert m_dt.track_running_stats is True
    assert not hasattr(m_dt, "sync")
    assert m_dt.weight.dtype == torch.float64
    assert m_dt.running_mean.dtype == torch.float64
    assert m_dt.running_var.dtype == torch.float64

    m_dev = cls(8, 1e-5, 0.1, True, True, "cpu")
    assert not hasattr(m_dev, "sync")
    assert m_dev.weight.device.type == "cpu"

    with pytest.raises(
        TypeError,
        match=r"_BatchNorm\.__init__\(\) takes from 2 to 8 positional arguments but 9 were given",
    ):
        cls(8, 1e-5, 0.1, True, True, None, None, 1)
    with pytest.raises(
        TypeError,
        match=r"_BatchNorm\.__init__\(\) got an unexpected keyword argument 'is_train'",
    ):
        cls(8, is_train=False)
    with pytest.raises(
        TypeError,
        match=r"_BatchNorm\.__init__\(\) got an unexpected keyword argument 'sync'",
    ):
        cls(8, sync=False)


@pytest.mark.parametrize(
    "cls,expected_shape",
    (
        (nn.ConvTranspose1d, (3, 4, 2)),
        (nn.ConvTranspose2d, (3, 4, 2, 2)),
        (nn.ConvTranspose3d, (3, 4, 2, 2, 2)),
    ),
)
def test_conv_transpose_positional_padding_mode_device_dtype(cls, expected_shape):
    m10 = cls(3, 4, 2, 1, 0, 0, 1, True, 1, "zeros")
    assert m10.padding_mode == "zeros"
    assert tuple(m10.weight.shape) == expected_shape
    assert m10.weight.dtype == torch.float32

    m12 = cls(3, 4, 2, 1, 0, 0, 1, True, 1, "zeros", None, torch.float64)
    assert m12.padding_mode == "zeros"
    assert tuple(m12.weight.shape) == expected_shape
    assert m12.weight.dtype == torch.float64

    with pytest.raises(ValueError, match="padding mode"):
        cls(3, 4, 2, 1, 0, 0, 1, True, 1, "reflect")


def test_internal_keywords_rejected_on_norm_and_attention():
    with pytest.raises(
        TypeError,
        match=r"_InstanceNorm\.__init__\(\) got an unexpected keyword argument 'is_train'",
    ):
        nn.InstanceNorm2d(4, is_train=False)
    with pytest.raises(
        TypeError,
        match=r"_InstanceNorm\.__init__\(\) got an unexpected keyword argument 'sync'",
    ):
        nn.InstanceNorm2d(4, sync=False)
    with pytest.raises(
        TypeError,
        match=r"GroupNorm\.__init__\(\) got an unexpected keyword argument 'is_train'",
    ):
        nn.GroupNorm(2, 4, is_train=False)
    with pytest.raises(
        TypeError,
        match=r"MultiheadAttention\.__init__\(\) got an unexpected keyword argument 'self_attention'",
    ):
        nn.MultiheadAttention(4, 2, self_attention=True)
    with pytest.raises(
        TypeError,
        match=r"MultiheadAttention\.__init__\(\) got an unexpected keyword argument 'encoder_decoder_attention'",
    ):
        nn.MultiheadAttention(4, 2, encoder_decoder_attention=True)
    with pytest.raises(
        TypeError,
        match=r"ModuleList\.__init__\(\) takes from 1 to 2 positional arguments but 3 were given",
    ):
        nn.ModuleList([nn.ReLU()], [nn.Tanh()])


def test_modulelist_slicing_preserves_type_and_fast_path():
    from unittest import mock

    class HelperModuleList(nn.ModuleList):
        def count_items(self):
            return len(self)

    items = [nn.ReLU(), nn.Tanh(), nn.Identity(), nn.Sigmoid()]
    ml = nn.ModuleList(modules=items)
    sub = HelperModuleList(items)
    owner = nn.Module._nn_frontend_owner

    with mock.patch.object(owner, "external_objects", wraps=owner.external_objects) as spy:
        sl_full = ml[:]
        sl_mid = ml[1:3]
        sl_sub = sub[1:4]
        assert spy.call_count == 0

    assert type(sl_full) is nn.ModuleList
    assert type(sl_mid) is nn.ModuleList
    assert type(sl_sub) is HelperModuleList
    assert list(sl_full) == items
    assert list(sl_mid) == items[1:3]
    assert list(sl_sub) == items[1:4]
    assert sl_sub.count_items() == 3


def test_visible_constructor_signatures_match_torch():
    expected_params = {
        "BatchNorm1d": ["num_features", "eps", "momentum", "affine", "track_running_stats", "device", "dtype"],
        "BatchNorm2d": ["num_features", "eps", "momentum", "affine", "track_running_stats", "device", "dtype"],
        "BatchNorm3d": ["num_features", "eps", "momentum", "affine", "track_running_stats", "device", "dtype"],
        "SyncBatchNorm": ["num_features", "eps", "momentum", "affine", "track_running_stats", "process_group", "device", "dtype"],
        "LazyBatchNorm2d": ["eps", "momentum", "affine", "track_running_stats", "device", "dtype"],
        "InstanceNorm2d": ["num_features", "eps", "momentum", "affine", "track_running_stats", "device", "dtype"],
        "GroupNorm": ["num_groups", "num_channels", "eps", "affine", "device", "dtype"],
        "LayerNorm": ["normalized_shape", "eps", "elementwise_affine", "bias", "device", "dtype"],
        "ConvTranspose1d": ["in_channels", "out_channels", "kernel_size", "stride", "padding", "output_padding", "groups", "bias", "dilation", "padding_mode", "device", "dtype"],
        "ConvTranspose2d": ["in_channels", "out_channels", "kernel_size", "stride", "padding", "output_padding", "groups", "bias", "dilation", "padding_mode", "device", "dtype"],
        "ConvTranspose3d": ["in_channels", "out_channels", "kernel_size", "stride", "padding", "output_padding", "groups", "bias", "dilation", "padding_mode", "device", "dtype"],
        "MultiheadAttention": ["embed_dim", "num_heads", "dropout", "bias", "add_bias_kv", "add_zero_attn", "kdim", "vdim", "batch_first", "device", "dtype"],
        "ModuleList": ["modules"],
    }
    for name, params in expected_params.items():
        cls = getattr(nn, name)
        cls_params = list(inspect.signature(cls).parameters)
        init_params = list(inspect.signature(cls.__init__).parameters)
        assert cls_params == params, (name, cls_params)
        assert init_params == ["self"] + params, (name, init_params)
