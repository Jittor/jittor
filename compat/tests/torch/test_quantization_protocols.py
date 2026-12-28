"""Quantization configuration and state controls without a hardware backend."""
import inspect
import pickle

import pytest
import torch


def test_qconfig():
    from torch.ao.quantization.qconfig import QConfig
    from torch.quantization import QConfig as LegacyConfig
    assert LegacyConfig is QConfig is torch.ao.quantization.QConfig
    cfg = QConfig(activation=torch.nn.Identity, weight=torch.nn.ReLU)
    assert isinstance(cfg, tuple) and tuple(cfg) == (cfg.activation, cfg.weight)
    assert cfg.activation() is not cfg.activation()
    assert pickle.loads(pickle.dumps(cfg)) == cfg
    with pytest.raises(ValueError):
        QConfig(torch.nn.Identity(), torch.nn.ReLU)
    with pytest.raises(ValueError):
        QConfig(torch.nn.Identity, torch.nn.ReLU())


def test_fake_quantize_base():
    from torch.quantization import FakeQuantizeBase
    from torch.ao.quantization.fake_quantize import FakeQuantizeBase as Base
    assert FakeQuantizeBase is Base is torch.ao.quantization.FakeQuantizeBase
    assert issubclass(Base, torch.nn.Module) and inspect.isabstract(Base)
    with pytest.raises(TypeError):
        Base()

    class Example(Base):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, x):
            return x * self.scale if self.fake_quant_enabled[0].item() else x

        def calculate_qparams(self, **kwargs):
            return self.scale

    factory = Example.with_args(scale=3)
    assert factory.with_args(scale=5)().scale == 5
    scales = iter([7, 9])
    deferred = factory.with_callable_args(scale=lambda: next(scales))
    assert deferred().scale == 7
    assert deferred(scale=11).scale == 11
    assert deferred().scale == 9
    example = factory()
    value = torch.tensor([2.])
    assert example(value).item() == 6 and example.calculate_qparams() == 3
    flags = dict(example.named_buffers())
    assert set(flags) == {"fake_quant_enabled", "observer_enabled"}
    assert all(v.dtype == torch.uint8 and v.tolist() == [1] for v in flags.values())
    example.disable_observer()
    assert example.observer_enabled.item() == 0 and example.fake_quant_enabled.item() == 1
    example.disable_fake_quant()
    assert example(value).item() == 2
    assert example.state_dict()["fake_quant_enabled"].item() == 0
    example.enable_fake_quant()
    example.enable_observer()
    assert all(v.item() == 1 for v in flags.values())
