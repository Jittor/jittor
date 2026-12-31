"""The gradient checker retains the original import and pickle paths."""
import importlib
import pickle

import torch


def test_gradcheck_public_owner_and_legacy_imports():
    owner = importlib.import_module("jittor.compat.torch.gradcheck")
    assert owner.gradcheck is torch.autograd.gradcheck
    assert owner.gradgradcheck is torch.autograd.gradgradcheck
    assert owner.GradcheckError is torch.autograd.GradcheckError
    assert pickle.loads(pickle.dumps(owner.gradcheck)) is owner.gradcheck
    for path in (owner.__name__, "jittor.compat.torch.grad", "jittor.compat.torch.autograd"):
        legacy = importlib.import_module(path)
        assert legacy.gradcheck is owner.gradcheck
        assert legacy._gradcheck_evaluate is owner._gradcheck_evaluate
        # A saved global uses the module path at the time of serialization.
        saved = f"c{path}\ngradcheck\n.".encode("ascii")
        assert pickle.loads(saved) is owner.gradcheck
