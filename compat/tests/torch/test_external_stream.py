"""Public CUDA stream imports and validation that require no CUDA allocation."""

import importlib
import inspect
import pickle
import types

import pytest
import torch

from jittor.compat.torch.fidelity import Fidelity, fidelity_of
from jittor.compat.torch.namespace import bind_published_namespace, independent_torch_namespace
from jittor.compat.transaction import ActivationTransaction


def test_external_stream_public_contract():
    from torch.cuda.streams import ExternalStream

    assert torch.cuda.ExternalStream is ExternalStream
    assert issubclass(ExternalStream, torch.cuda.Stream)
    assert str(inspect.signature(ExternalStream)) == "(stream_ptr, device=None, **kwargs)"
    assert pickle.loads(pickle.dumps(ExternalStream)) is ExternalStream
    assert "ExternalStream" not in vars(torch)
    streams = importlib.import_module("torch.cuda.streams")
    assert torch.cuda.streams is streams
    assert streams.Stream is torch.cuda.Stream
    assert streams.Event is torch.cuda.Event
    for name in ("torch.cuda.ExternalStream", "torch.cuda.streams.ExternalStream"):
        entry = fidelity_of(name)
        assert entry.implementation is ExternalStream
        assert entry.level is Fidelity.APPROXIMATE
        assert "Non-owning" in entry.detail


def test_streams_namespace_reentry_and_rollback():
    namespace = independent_torch_namespace(types.ModuleType("jittor"))
    cuda = types.ModuleType("torch.cuda")
    published = {"torch.cuda": cuda, "torch.cuda.streams": torch.cuda.streams}
    for _ in range(2):
        transaction = ActivationTransaction("cuda-streams")
        transaction.acquire()
        try:
            bind_published_namespace(namespace, published, transaction=transaction)
            assert namespace.cuda.streams.ExternalStream is torch.cuda.ExternalStream
        finally:
            try:
                transaction.rollback()
            finally:
                transaction.release()
        assert "streams" not in vars(cuda)
        assert "cuda" not in vars(namespace)


def test_external_stream_rejects_unsupported_arguments(monkeypatch):
    external = torch.cuda.ExternalStream
    for ptr in (None, False, "2", 1.0):
        with pytest.raises(TypeError, match="stream_ptr"):
            external(ptr)
    for ptr in (0, -1, 1 << 64):
        with pytest.raises(ValueError, match="stream_ptr"):
            external(ptr)
    # CUDA's per-thread stream sentinel. No driver operation is needed.
    for device in ("cpu", torch.device("cpu")):
        with pytest.raises(ValueError, match="cuda device"):
            external(2, device=device)
    with pytest.raises(TypeError, match="unexpected_kw"):
        external(2, unexpected_kw=True)
    with pytest.raises(ValueError, match="priority"):
        external(2, priority=-1)
    from jittor.compat.torch.installers.cuda import api
    monkeypatch.setattr(api, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA backend"):
        external(2)
