"""Torchvision model builders translate only the supported constructor options."""

import inspect
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("name", ("vgg16", "alexnet", "squeezenet1_1", "resnet50"))
def test_model_builders_return_the_classifier_and_translate_weights(monkeypatch, name):
    from jittor import models as native
    from torchvision import models

    calls = []
    model = SimpleNamespace(features=object())

    def build(**kwargs):
        calls.append(kwargs)
        return model

    monkeypatch.setattr(native, name, build)
    factory = getattr(models, name)
    assert str(inspect.signature(factory)) == "(pretrained=False, weights=None, progress=True, **kwargs)"
    assert factory() is model
    assert factory(True, None, False, num_classes=7) is model
    options = {"weights": "default", "progress": False, "init_weights": False, "num_classes": 13}
    assert factory(**options) is model
    assert calls == [
        {"pretrained": False},
        {"pretrained": True, "num_classes": 7},
        {"pretrained": True, "num_classes": 13},
    ]
    assert options["init_weights"] is False


def test_builder_preserves_native_argument_errors(monkeypatch):
    from jittor import models as native
    from torchvision import models

    def reject(*, pretrained):
        raise ValueError("invalid classifier")

    monkeypatch.setattr(native, "resnet50", reject)
    with pytest.raises(TypeError, match="unsupported"):
        models.resnet50(unsupported=True)
    with pytest.raises(ValueError, match="invalid classifier"):
        models.resnet50()
