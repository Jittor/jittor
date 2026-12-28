"""FX borrows class slots during tracing. Restore ownership as well as values."""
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
