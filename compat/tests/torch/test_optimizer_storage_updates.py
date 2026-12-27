"""Optimizer writes keep retained Tensor storage and pending readers valid."""
import numpy as np
import pytest
import torch

from _helpers.device_types import instantiate_device_type_tests


def _saved_output_survives_step(device, derived):
    for kind in ("sgd", "adamw"):
        for fused in ((False, True) if kind == "sgd" else (False,)):
            p = torch.nn.Parameter(torch.zeros((2, 2), device=device))
            if kind == "sgd":
                optimizer = torch.optim.SGD([p], lr=.125, foreach=False, fused=fused)
            else:
                optimizer = torch.optim.AdamW([p], lr=.125, eps=.125,
                                              betas=(.5, .5), weight_decay=.25,
                                              foreach=False, fused=fused)
            # Leave this forward unobserved. Reducing it must not discard
            # an exp output which its later backward saves independently
            # of the parameter's storage and input-saving version guards.
            old_output = (p + 1).exp().sum() if derived else p.exp().sum()
            (p * torch.tensor([[.25, .5], [.75, 1.]], device=device)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
            old_output.backward()
            assert p.grad is not None and p.grad.device.type == device
            expected = np.full((2, 2), np.e if derived else 1.)
            np.testing.assert_allclose(p.grad.detach().cpu().numpy(), expected,
                                       rtol=2e-6, atol=2e-7)


class TestOptimizerStorageUpdates:
    def test_portable_sgd_keeps_aliases_and_published_gradients(self, device):
        for momentum, nesterov, dampening in ((0., False, 0.),
                                               (.9, False, .25), (.9, True, 0.)):
            p = torch.tensor([1., 2.], device=device, requires_grad=True)
            alias = p.detach()
            view = alias.view(1, 2)
            pointer = p.data_ptr()
            optimizer = torch.optim.SGD([p], lr=.125, momentum=momentum,
                                        nesterov=nesterov, dampening=dampening,
                                        weight_decay=.25, fused=False)
            expected = np.array([1., 2.], dtype="float64")
            velocity = None
            retained_momentum = None
            for step in range(2):
                optimizer.zero_grad()
                # Do not materialize this clone before the write: it is a
                # pending reader of the old storage in a lazy implementation.
                snapshot = p.detach().clone()
                before = expected.copy()
                gradient = np.array([.25, .5], dtype="float32") * (step + 1)
                (p * torch.tensor(gradient, device=device)).sum().backward()
                published = p.grad
                optimizer.step()
                update = gradient + .25 * before
                if momentum:
                    velocity = (update if velocity is None else
                                momentum * velocity + (1 - dampening) * update)
                    direction = update + momentum * velocity if nesterov else velocity
                    buffer = optimizer.state[p]["momentum_buffer"]
                    if retained_momentum is None:
                        retained_momentum = buffer.detach()
                    np.testing.assert_allclose(retained_momentum.cpu().numpy(), velocity,
                                               rtol=1e-6, atol=1e-7)
                else:
                    direction = update
                expected -= .125 * direction
                assert p.grad is published
                assert p.is_leaf and p.requires_grad
                assert p.data_ptr() == pointer == alias.data_ptr() == view.data_ptr()
                for tensor in (p, alias, view):
                    np.testing.assert_allclose(tensor.detach().cpu().numpy().ravel(),
                                               expected, rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(snapshot.cpu().numpy(), before, rtol=1e-6)
                np.testing.assert_array_equal(published.cpu().numpy(), gradient)

    def test_fused_adamw_invalidates_only_saved_inputs_it_writes(self, device):
        p = torch.nn.Parameter(torch.tensor([1., -2.], device=device))
        skipped = torch.nn.Parameter(torch.tensor([3.], device=device))
        opt = torch.optim.AdamW([p, skipped], fused=True, lr=.125, weight_decay=.125,
                                betas=(0., 0.), eps=0.)
        view = p.view(2, 1)
        saved = (view * view).sum()
        untouched = (skipped * skipped).sum()
        pending = p.detach() + 1
        version = skipped._version

        p.grad = torch.tensor([1., -1.], device=device)
        opt.step()
        np.testing.assert_array_equal(pending.cpu().numpy(), [2., -1.])
        np.testing.assert_array_equal(view.detach().cpu().numpy(), [[.859375], [-1.84375]])
        assert view._version == p._version
        assert skipped._version == version
        untouched.backward()
        np.testing.assert_array_equal(skipped.grad.cpu().numpy(), [6.])

        # A stale square would silently differentiate the updated weights.
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            saved.backward()

    def test_saved_output_survives_step(self, device):
        _saved_output_survives_step(device, derived=False)

    def test_transitive_saved_output_survives_step(self, device):
        _saved_output_survives_step(device, derived=True)

    def test_strided_parameter_updates_its_retained_storage(self, device):
        p = torch.tensor([[1., 2.], [3., 4.]], device=device).t().detach().requires_grad_(True)
        alias = p.detach()
        pointer = p.data_ptr()
        # Isolate the storage-write contract from gradient initialization.
        p.grad = torch.full_like(p, 2.)
        torch.optim.SGD([p], lr=.125, fused=False).step()
        assert p.data_ptr() == pointer == alias.data_ptr()
        assert p.stride() == alias.stride() == (1, 2)
        expected = [[.75, 2.75], [1.75, 3.75]]
        for tensor in (p, alias):
            np.testing.assert_array_equal(tensor.detach().cpu().numpy(), expected)

    def test_other_optimizer_writes_use_the_same_storage_contract(self, device):
        for optimizer_type in (torch.optim.AdamW, torch.optim.RMSprop):
            p = torch.tensor([1., 2.], device=device, requires_grad=True)
            alias = p.detach()
            pointer = p.data_ptr()
            options = {"foreach": False} if optimizer_type is torch.optim.AdamW else {}
            optimizer = optimizer_type([p], lr=.125, weight_decay=0., **options)
            for _ in range(2):
                optimizer.zero_grad()
                p.square().sum().backward()
                optimizer.step()
                assert p.data_ptr() == pointer == alias.data_ptr()
                np.testing.assert_array_equal(p.detach().cpu().numpy(), alias.cpu().numpy())
                assert np.isfinite(p.detach().cpu().numpy()).all()
                assert p.is_leaf and p.requires_grad


instantiate_device_type_tests(TestOptimizerStorageUpdates, globals(), only_for=("cpu", "cuda"))


def test_single_adamw_preserves_readers_without_global_sync(monkeypatch):
    import jittor as jt

    param = torch.nn.Parameter(torch.tensor([1., -2.]))
    opt = torch.optim.AdamW([param], lr=.125, betas=(.5, .5), weight_decay=0.,
                            eps=.25, foreach=False)
    param.grad = torch.tensor([.25, -.25])
    alias = param.detach()
    before = alias.clone()
    calls = []
    sync = jt.sync_all

    def record(*args, **kwargs):
        calls.append(True)
        return sync(*args, **kwargs)

    monkeypatch.setattr(jt, "sync_all", record)
    opt.step()
    assert not calls
    np.testing.assert_array_equal(before.cpu().numpy(), [1., -2.])
    np.testing.assert_array_equal(alias.cpu().numpy(), [.9375, -1.9375])
    assert opt.state[param]["step"].item() == 1


def test_optimizer_writer_grad_scope(monkeypatch):
    from unittest.mock import patch

    import jittor as jt
    import pytest
    from jittor.compat.torch.installers.tensor import method_api

    param = torch.nn.Parameter(torch.tensor([1.]))
    value = torch.tensor([2.])

    def fail(*args, **kwargs):
        assert not torch.is_grad_enabled()
        raise RuntimeError("write failed")

    with torch.enable_grad(), patch.object(jt, "no_grad", wraps=jt.no_grad) as scope:
        param._optimizer_update(value)
        assert torch.is_grad_enabled() and param.is_leaf
        monkeypatch.setattr(method_api, "_ip", fail)
        for mode in (torch.enable_grad, torch.no_grad):
            with mode():
                with pytest.raises(RuntimeError, match="write failed"):
                    param._optimizer_update(value)
                assert torch.is_grad_enabled() == (mode is torch.enable_grad)
        # The single-flag writer should never allocate a generic flag scope.
        scope.assert_not_called()
