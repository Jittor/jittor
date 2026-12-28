"""Registered initializers retain module identity across serialization."""
import importlib
import pickle

import pytest

import torch


def test_init_module_restores_public_identity_and_guard():
    restored = pickle.loads(pickle.dumps(torch.nn.init))
    assert restored is importlib.import_module("torch.nn.init") is torch.nn.init
    original = restored.ones_
    try:
        restored.ones_ = lambda value: value
        assert restored.ones_ is original
        value = torch.zeros(3)
        restored.ones_(value)
        assert value.tolist() == [1., 1., 1.]
    finally:
        restored.ones_ = original


def test_private_init_copy_cannot_impersonate_public_module():
    private = type(torch.nn.init)("torch.nn.init")
    with pytest.raises((TypeError, pickle.PicklingError)):
        pickle.dumps(private)


def test_closure_capturing_init_uses_registered_module():
    cloudpickle = pytest.importorskip("cloudpickle")
    init = torch.nn.init
    get_init = cloudpickle.loads(cloudpickle.dumps(lambda: init))
    assert get_init() is init


def test_closure_restores_registered_init_in_fresh_interpreter(tmp_path):
    from _helpers.child_process import run_python_child

    cloudpickle = pytest.importorskip("cloudpickle")
    init = torch.nn.init
    path = tmp_path / "initializer.pkl"
    path.write_bytes(cloudpickle.dumps(lambda: init))
    script = """
import cloudpickle
import sys
import torch
with open(sys.argv[1], 'rb') as stream:
    restored = cloudpickle.load(stream)()
assert restored is torch.nn.init
value = torch.zeros(2)
restored.ones_(value)
assert value.tolist() == [1., 1.]
"""
    result = run_python_child(["-c", script, str(path)])
    assert result.returncode == 0, result.stderr
