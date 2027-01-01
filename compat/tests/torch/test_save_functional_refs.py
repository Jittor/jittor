"""Public functional references should survive whole-model checkpointing."""

import io
import pickle

import numpy as np
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize("name", ["gelu", "linear", "relu"])
def test_functional_reference_in_module_and_container(name, tmp_path):
    activation = getattr(F, name)
    model = torch.nn.Linear(2, 2)
    model.activation = activation
    x = torch.tensor([[-0.5, 1.0]])
    path = tmp_path / "functional.pt"
    torch.save({"model": model, "same": [activation, activation]}, path)
    saved = torch.load(path, weights_only=False)
    assert saved["model"].activation is activation
    assert all(fn is activation for fn in saved["same"])
    np.testing.assert_allclose(saved["model"](x).detach().numpy(), model(x).detach().numpy())
    if name == "gelu":
        np.testing.assert_allclose(
            saved["model"].activation(input=x, approximate="tanh").detach().numpy(),
            F.gelu(x, approximate="tanh").detach().numpy(),
        )


def test_functional_reference_does_not_relax_weights_only():
    stream = io.BytesIO()
    torch.save(F.gelu, stream)
    stream.seek(0)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(stream, weights_only=True)
    stream.seek(0)
    assert torch.load(stream, weights_only=False) is F.gelu


def test_local_function_with_public_name_is_not_the_installed_binding(monkeypatch):
    def gelu(x):
        return x

    monkeypatch.setattr(F, "gelu", gelu)
    model = torch.nn.Linear(2, 2)
    model.activation = gelu
    with pytest.raises((AttributeError, pickle.PicklingError)):
        torch.save(model, io.BytesIO())


def test_load_rejects_replaced_functional(monkeypatch):
    stream = io.BytesIO()
    torch.save(F.gelu, stream)
    monkeypatch.setattr(F, "gelu", lambda x: x)
    stream.seek(0)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(stream, weights_only=False)
