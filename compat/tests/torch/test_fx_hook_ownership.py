"""FX borrows class slots during tracing. Restore ownership as well as values."""
import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.fx as fx

import jittor as jt
from jittor.compat.transaction import TransactionConflict


_MISSING = object()


def _slots(*extra):
    return {
        (cls, key): vars(cls).get(key, _MISSING)
        for cls in (jt.nn.Module, torch.nn.Module, *extra)
        for key in ("__getattribute__", "_dispatch_call")
    }


def _check_restored(before):
    for (cls, key), original in before.items():
        assert vars(cls).get(key, _MISSING) is original, (cls, key)


@pytest.mark.parametrize("fail", [False, True])
def test_trace_restores_inherited_slots(fail):
    class Block(torch.nn.Module):
        def forward(self, value):
            if fail:
                raise ValueError("forward failed")
            return self.child(value) + 1

    block = Block()
    block.child = torch.nn.ReLU()
    before = _slots(Block)
    if fail:
        with pytest.raises(ValueError, match="forward failed"):
            fx.symbolic_trace(block)
    else:
        graph = fx.symbolic_trace(block)
        assert graph(torch.tensor([-1.0, 2.0])).tolist() == [1.0, 3.0]
    _check_restored(before)


def test_partial_patch_is_reverted():
    class Reject(type(torch.nn.Module)):
        def __setattr__(cls, name, value):
            if name == "_dispatch_call":
                raise RuntimeError("blocked patch")
            super().__setattr__(name, value)

    class Block(torch.nn.Module, metaclass=Reject):
        def _dispatch_call(self, *args, **kwargs):
            return super()._dispatch_call(*args, **kwargs)

        def forward(self, value):
            return value

    block = Block()
    before = _slots(Block)
    with pytest.raises(RuntimeError, match="blocked patch"):
        fx.symbolic_trace(block)
    _check_restored(before)


def test_trace_preserves_an_external_replacement():
    def replacement(self, value):
        return value

    class Block(torch.nn.Module):
        def _dispatch_call(self, *args, **kwargs):
            return super()._dispatch_call(*args, **kwargs)

        def forward(self, value):
            Block._dispatch_call = replacement
            return value

    before = _slots()
    with pytest.raises(TransactionConflict, match="_dispatch_call"):
        fx.symbolic_trace(Block())
    assert vars(Block)["_dispatch_call"] is replacement
    _check_restored(before)


def test_overlapping_traces_use_thread_local_hooks_and_release_tracers():
    entered = threading.Barrier(2, timeout=15)
    ready = threading.Event()
    release = threading.Event()

    class Block(torch.nn.Module):
        def forward(self, value):
            ready.set()
            entered.wait()
            if self.wait:
                assert release.wait(15)
            return self.child(value) + self.bias

    def trace(wait):
        layer = Block()
        layer.wait = wait
        layer.child = torch.nn.ReLU()
        layer.bias = torch.nn.Parameter(torch.ones(1))
        tracer = fx.Tracer()
        graph = tracer.trace(layer)
        assert ("call_module", "child") in [(n.op, n.target) for n in graph.nodes]
        assert ("get_attr", "bias") in [(n.op, n.target) for n in graph.nodes]
        return weakref.ref(tracer)

    ordinary = Block()
    ordinary.bias = torch.nn.Parameter(torch.ones(1))
    before = _slots(Block)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(trace, False)
        assert ready.wait(15)
        second = pool.submit(trace, True)
        try:
            a = first.result(timeout=20)
            assert isinstance(ordinary.bias, torch.nn.Parameter)
            assert torch.nn.ReLU()(torch.tensor([-1.])).item() == 0
        finally:
            release.set()
        b = second.result(timeout=20)
    _check_restored(before)
    gc.collect()
    assert a() is None and b() is None
