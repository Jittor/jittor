"""Default DDP hook imports work while unsupported hooks fail explicitly."""
import unittest

import pytest
import torch


class TestDDPCommHooks(unittest.TestCase):
    def test_import_graph(self):
        from torch.distributed.algorithms import ddp_comm_hooks
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks, powerSGD_hook

        self.assertIs(ddp_comm_hooks.default_hooks, default_hooks)
        self.assertIs(ddp_comm_hooks.powerSGD_hook, powerSGD_hook)
        self.assertIs(torch.distributed.algorithms.ddp_comm_hooks, ddp_comm_hooks)

    def test_unsupported_hooks_raise(self):
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks, powerSGD_hook

        for hook in (default_hooks.fp16_compress_hook,
                     default_hooks.bf16_compress_hook,
                     default_hooks.fp16_compress_wrapper,
                     default_hooks.bf16_compress_wrapper,
                     powerSGD_hook.powerSGD_hook,
                     powerSGD_hook.batched_powerSGD_hook,
                     powerSGD_hook.PowerSGDState):
            with self.subTest(hook=hook), self.assertRaises(NotImplementedError):
                hook(None, None)


def test_ddp_preserves_registered_default_hook_on_invalid_replacement():
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(2, 1))
    assert model.register_comm_hook(None, default_hooks.allreduce_hook) is None
    with pytest.raises(TypeError, match="callable"):
        model.register_comm_hook(object(), None)
    with pytest.raises(NotImplementedError, match="communication hooks"):
        model.register_comm_hook(object(), default_hooks.fp16_compress_hook)
    assert model._comm_hook is default_hooks.allreduce_hook
    assert model._comm_hook_state is None


def test_ddp_rejects_custom_comm_hook_at_registration():
    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(2, 1))
    with pytest.raises(NotImplementedError, match="communication hooks"):
        model.register_comm_hook(None, lambda state, bucket: bucket)


def test_failed_hook_registration_preserves_sync_mode():
    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(2, 1))
    calls = []
    with model.no_sync():
        with pytest.raises(NotImplementedError, match="communication hooks"):
            model.register_comm_hook(state=None, hook=lambda *args: calls.append(args))
        assert not model.require_backward_grad_sync
    assert model.require_backward_grad_sync
    assert not calls


def test_hook_error_restores_the_callers_sync_flag():
    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(2, 1))
    model.require_backward_grad_sync = False
    state = model._jittor_ddp_state
    original = state.sync_enabled
    calls = []
    with pytest.raises(NotImplementedError, match="communication hooks"):
        with model.no_sync():
            model.register_comm_hook(state=calls, hook=lambda log, bucket: log.append(bucket))
    assert not model.require_backward_grad_sync
    assert state.sync_enabled is original
    assert not calls


def test_nested_no_sync_restores_each_entry_after_hook_error():
    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(2, 1))
    guard = model.no_sync()
    state = model._jittor_ddp_state
    with guard:
        with pytest.raises(NotImplementedError, match="communication hooks"):
            with guard:
                model.register_comm_hook(None, lambda *args: pytest.fail("hook must not run"))
        assert not state.sync_enabled
        assert not model.require_backward_grad_sync
    assert state.sync_enabled
    assert model.require_backward_grad_sync
