"""Automatic inference replay must honor an instance's Python forward override."""
import numpy as np
import pytest
import torch
import jittor as jt


class AddFour(torch.nn.Module):
    def forward(self, value):
        return value + 4.0


@pytest.mark.parametrize("prime", [False, True])
def test_instance_forward_observations_run_once_per_public_call(prime):
    initial_fallbacks = int(jt.core.backend_fallback_count())
    with jt.flag_scope(use_cuda=0, auto_graph_replay=1, auto_graph_replay_bytes=1_048_576), torch.no_grad():
        module = AddFour().eval()
        value = torch.tensor([[1., 2., 3., 4.]], dtype=torch.float32, device="cpu")
        expected = np.array([[5., 6., 7., 8.]], dtype=np.float32)
        if prime:
            for _ in range(3):
                np.testing.assert_array_equal(module(value).numpy(), expected)
            assert module.__dict__["_auto_graph_replay"].replay is not None
        original = module.forward
        effects = []

        def observe_forward(*args, **kwargs):
            result = original(*args, **kwargs)
            effects.append(result.detach().cpu().numpy().copy())
            return result

        module.forward = observe_forward
        for index in range(4):
            np.testing.assert_array_equal(module(value).numpy(), expected)
            assert len(effects) == index + 1
            np.testing.assert_array_equal(effects[-1], expected)
        # Removing the instance override restores ordinary automatic replay;
        # rejecting this particular dynamic callable is not a global opt-out.
        del module.forward
        for _ in range(3):
            np.testing.assert_array_equal(module(value).numpy(), expected)
        assert len(effects) == 4
        replay = module.__dict__["_auto_graph_replay"].replay
        assert replay is not None and replay.stats["captured"] >= 1
    assert int(jt.core.backend_fallback_count()) == initial_fallbacks


def test_grad_enabled_call_retires_the_existing_capture_without_train():
    with jt.flag_scope(use_cuda=0, auto_graph_replay=1):
        module = AddFour().eval()
        value = torch.tensor([1., 2., 3.], device="cpu", requires_grad=True)
        with torch.no_grad():
            for _ in range(3):
                np.testing.assert_array_equal(module(value).numpy(), [5., 6., 7.])
        state = module.__dict__["_auto_graph_replay"]
        old = state.replay
        assert old is not None and old.stats["captured"] >= 1
        module(value).sum().backward()
        np.testing.assert_array_equal(value.grad.numpy(), [1., 1., 1.])
        assert state.replay is None and state.seen == 0
        assert old._capture is None


def test_replay_budget_counts_all_positional_inputs_and_includes_exact_limit():
    class PairSum(torch.nn.Module):
        def forward(self, left, right):
            return left + right

    with jt.flag_scope(use_cuda=0, auto_graph_replay=1), torch.no_grad():
        module = PairSum().eval()
        left = torch.tensor([1., 2.], dtype=torch.float32)
        right = torch.tensor([3., 4.], dtype=torch.float32)
        with jt.flag_scope(auto_graph_replay_bytes=15):
            for _ in range(3):
                assert module(left, right).tolist() == [4., 6.]
            assert "_auto_graph_replay" not in module.__dict__
        with jt.flag_scope(auto_graph_replay_bytes=16):
            for _ in range(3):
                assert module(left, right).tolist() == [4., 6.]
            assert module.__dict__["_auto_graph_replay"].replay is not None
