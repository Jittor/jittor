"""Batched optimizer stores retain native writes and decline before mutation."""
import numpy as np
import jittor as jt
import torch

from _helpers.device_types import instantiate_device_type_tests, onlyCUDA
from jittor.compat.torch import optimizer_adam
from jittor.compat.torch.installers.tensor import method_api as tensor_methods
from jittor.compat.torch.installers.tensor.method_api import _optimizer_update


def _arrays(tensors):
    return [x.detach().cpu().numpy().copy() for x in tensors]


def test_tracked_optimizer_group_keeps_identity_across_batched_writes():
    param = torch.nn.Parameter(torch.tensor([1., -2.], device="cpu"))
    opt = torch.optim.SGD([param], lr=.125)
    params = opt.param_groups[0]["params"]
    assert type(params) is not list
    version = params._version
    previous = param._version
    with torch.no_grad():
        update = param.detach()
        jt.sync_all()
        assert tensor_methods._optimizer_write_batch(params, (update,))
    assert opt.param_groups[0]["params"] is params and params[0] is param
    assert params._version == version
    assert param._version == previous + 1
    np.testing.assert_array_equal(_arrays([param])[0], [1., -2.])


def test_batch_writer_leaves_custom_sequences_for_the_normal_writer():
    class CustomGroup(list):
        def __iter__(self):
            raise AssertionError("the batch path must not consume the group")

    target = torch.ones(2, device="cpu")
    update = target.detach()
    values = iter([update])
    assert not tensor_methods._optimizer_write_batch(CustomGroup([target]), (update,))
    assert not tensor_methods._optimizer_write_batch([target], values)
    assert next(values) is update


def _packing_case():
    parameter = torch.nn.Parameter(torch.tensor([1., 2.], device='cpu'))
    moment, variance, gradient = [torch.zeros(2, device='cpu') for _ in range(3)]
    values = tuple(torch.ones(2, device='cpu') for _ in range(3))
    active = [(parameter, moment, variance, gradient, 0)]
    frontend = optimizer_adam.get_install_context(jt).target_namespace
    return active, [values], (jt.Var, frontend.Tensor, frontend.nn.Parameter)


def test_packed_updates_keep_identity_order_and_live_replacements():
    active, updates, types = _packing_case()
    first = jt.core._try_pack_optimizer_updates(
        active, updates, types, _optimizer_update, optimizer_adam._BATCH_UPDATE_PROTOCOL)
    assert first is not None
    assert all(a is b for a, b in zip(first[0], active[0][:3]))
    assert all(a is b for a, b in zip(first[1], updates[0]))
    replacement = torch.nn.Parameter(torch.tensor([3., 4.], device='cpu'))
    active[0] = (replacement, *active[0][1:])
    updates[0] = tuple(torch.full((2,), 5., device='cpu') for _ in range(3))
    second = jt.core._try_pack_optimizer_updates(
        active, updates, types, _optimizer_update, optimizer_adam._BATCH_UPDATE_PROTOCOL)
    assert second is not None and second[0][0] is replacement
    assert all(a is b for a, b in zip(second[1], updates[0]))
    assert first[0][0] is not replacement


def test_update_iterators_are_left_for_the_ordinary_writer():
    active, updates, _ = _packing_case()
    producer = iter(updates)
    assert not optimizer_adam._try_batch_update(active, producer)
    assert next(producer) is updates[0]


def test_packing_preserves_custom_global_getters():
    from unittest.mock import patch

    active, updates, _ = _packing_case()
    calls = []

    def observed(owner, name, default=None):
        calls.append((owner, name))
        return getattr(owner, name, default)

    with patch.object(optimizer_adam, 'getattr', observed, create=True):
        with tensor_methods._optimizer_write_scope():
            optimizer_adam._try_batch_update(active, updates)
    assert calls == [(type(target), '_optimizer_update') for target in active[0][:3]]


def test_writer_descriptors_are_observed_only_by_python_fallback():
    from unittest.mock import patch

    calls = []

    class Meta(type):
        @property
        def _optimizer_update(cls):
            calls.append(cls)
            return _optimizer_update

    class Target(metaclass=Meta):
        _optimizer_update = _optimizer_update

    target = Target()
    assert jt.core._try_optimizer_writers(
        [target], _optimizer_update, tensor_methods._BATCH_WRITE_PROTOCOL) is None
    assert not calls
    with patch.object(jt.core, '_commit_shared_updates', return_value=False):
        with tensor_methods._optimizer_write_scope():
            assert not tensor_methods._optimizer_update_many([target], [target])
    assert calls == [Target]


class TestOptimizerBatchWriteback:
    def test_dense_stores_preserve_storage_aliases_and_versions(self, device):
        targets = [torch.tensor([1., 2.], device=device) for _ in range(3)]
        values = [torch.tensor([3., 4.], device=device) for _ in targets]
        aliases = [x.detach() for x in targets]
        pointers = [x.data_ptr() for x in targets]
        versions = [x._autograd_version() for x in targets]
        jt.sync_all()
        with torch.no_grad():
            accepted = jt.core._try_optimizer_copies(targets, values)
        assert accepted == (device == 'cuda')
        for target, alias, pointer, version in zip(targets, aliases, pointers, versions):
            assert target.data_ptr() == alias.data_ptr() == pointer
            assert target._autograd_version() == alias._autograd_version() == version + int(accepted)
            np.testing.assert_array_equal(alias.cpu().numpy(), [3., 4.] if accepted else [1., 2.])

    def test_invalid_last_pair_declines_without_writing_first(self, device):
        for reason in ('shape', 'dtype', 'view', 'pending', 'not_tensor'):
            first = torch.tensor([1., 2.], device=device)
            last = torch.tensor([5., 6.], device=device)
            good = torch.tensor([3., 4.], device=device)
            if reason == 'shape':
                bad = torch.ones(3, device=device)
            elif reason == 'dtype':
                bad = torch.ones(2, device=device, dtype=torch.float64)
            elif reason == 'view':
                bad = torch.ones(4, device=device)[:2]
            else:
                bad = torch.ones(2, device=device)
            jt.sync_all()
            if reason == 'pending':
                bad = bad + 1
            elif reason == 'not_tensor':
                bad = object()
            version = first._autograd_version()
            with torch.no_grad():
                assert not jt.core._try_optimizer_copies([first, last], [good, bad]), reason
            assert first._autograd_version() == version
            np.testing.assert_array_equal(first.cpu().numpy(), [1., 2.])

    def test_grad_recording_declines_without_mutation(self, device):
        target = torch.ones(2, device=device, requires_grad=True)
        value = torch.zeros(2, device=device)
        jt.sync_all()
        with torch.enable_grad():
            assert not jt.core._try_optimizer_copies([target], [value])
        np.testing.assert_array_equal(target.detach().cpu().numpy(), [1., 1.])

    def test_scalar_adamw_counts_decay_without_a_second_store(self, device):
        from unittest.mock import patch

        p = torch.nn.Parameter(torch.tensor([1., -2.], device=device))
        unused = torch.nn.Parameter(torch.ones(1, device=device))
        opt = torch.optim.AdamW([p, unused], lr=.125, betas=(0., 0.), eps=0., foreach=False)
        alias = p.detach().view(2, 1)
        pointer = p.data_ptr()
        skipped = unused._version
        for decay, increment in ((.125, 2), (0., 1)):
            opt.param_groups[0]['weight_decay'] = decay
            p.grad = torch.tensor([1., -1.], device=device)
            before = _arrays([p])[0]
            pending = alias + 1
            version = p._version
            storage = p._saved_storage_version()[-1]
            with patch.object(type(p), '_optimizer_update', autospec=True,
                              side_effect=_optimizer_update) as writer:
                opt.step()
            writer.assert_called_once()
            assert p._version == alias._version == version + increment
            assert unused._version == skipped
            assert p._saved_storage_version()[-1] == storage + 1
            assert p.data_ptr() == alias.data_ptr() == pointer
            np.testing.assert_array_equal(_arrays([pending])[0].ravel(), before + 1)
            expected = before * (1 - .125 * decay) - np.array([.125, -.125])
            np.testing.assert_array_equal(_arrays([alias])[0].ravel(), expected)

    def test_scalar_adamw_declined_writer_keeps_version(self, device):
        from unittest.mock import patch

        p = torch.nn.Parameter(torch.ones(1, device=device))
        opt = torch.optim.AdamW([p], weight_decay=.125, foreach=False)
        p.grad = torch.ones_like(p)
        version = p._version
        with patch.object(type(p), '_optimizer_update', return_value=None) as writer:
            opt.step()
        writer.assert_called_once()
        assert p._version == version

    def test_foreach_adamw_decay_counts_once_per_active_parameter(self, device):
        for options in ([dict(foreach=True), {}] if device == 'cuda' else [dict(foreach=True)]):
            p = torch.nn.Parameter(torch.tensor([1., -2.], device=device))
            unused = torch.nn.Parameter(torch.ones(1, device=device))
            opt = torch.optim.AdamW([p, unused], lr=.125, betas=(0., 0.), eps=0., **options)
            alias = p.detach().view(2, 1)
            skipped = unused._version
            for decay in (.125, 0.):
                opt.param_groups[0]['weight_decay'] = decay
                p.grad = torch.tensor([1., -1.], device=device)
                before = _arrays([p])[0]
                pending = alias + 1
                version, storage = p._version, p._saved_storage_version()[-1]
                opt.step()
                assert alias._version == p._version == version + 1 + bool(decay)
                assert unused._version == skipped
                assert p._saved_storage_version()[-1] == storage + 1
                np.testing.assert_array_equal(_arrays([pending])[0].ravel(), before + 1)
                expected = before * (1 - .125 * decay) - np.array([.125, -.125])
                np.testing.assert_array_equal(_arrays([alias])[0].ravel(), expected)

    def test_foreach_adamw_respects_custom_writers(self, device):
        from unittest.mock import patch

        p = torch.nn.Parameter(torch.ones(1, device=device))
        opt = torch.optim.AdamW([p], foreach=True, weight_decay=.125)
        for writer, increment in ((lambda p, v: None, 0), (_optimizer_update, 2)):
            p.grad = torch.ones_like(p)
            version = p._version
            with patch.object(type(p), '_optimizer_update', autospec=True, side_effect=writer) as call:
                opt.step()
            call.assert_called_once()
            assert p._version == version + increment

    def test_adamw_scalar_and_default_bf16_decay_versions(self, device):
        for options in (dict(fused=False), {}, dict(foreach=True), dict(fused=True)):
            p = torch.nn.Parameter(torch.ones(2, device=device, dtype=torch.bfloat16))
            opt = torch.optim.AdamW([p], lr=.007, **options)
            p.grad = torch.full_like(p, .125)
            for _ in range(2):
                version = p._version
                opt.step()
                assert p._version - version == (1 if options.get("fused") else 2)

    def test_decoupled_adam_respects_double_counted_writers(self, device):
        from unittest.mock import patch

        def twice(target, value):
            _optimizer_update(target, value)
            _optimizer_update(target, value)

        p = torch.nn.Parameter(torch.ones(1, device=device))
        opt = torch.optim.Adam([p], weight_decay=.1, decoupled_weight_decay=True,
                               foreach=True, maximize=True)
        p.grad = torch.ones_like(p)
        version = p._version
        with patch.object(type(p), "_optimizer_update", twice):
            opt.step()
        assert p._version == version + 2

    def test_scalar_adamw_variance_counts_both_ops_in_one_store(self, device):
        from unittest.mock import patch

        p = torch.nn.Parameter(torch.ones(2, device=device))
        late = torch.nn.Parameter(torch.ones_like(p))
        opt = torch.optim.AdamW([p, late], foreach=False, betas=(.5, .75), weight_decay=0.)
        p.grad = torch.ones_like(p)
        opt.step()
        mean, variance = (opt.state[p][k] for k in ('exp_avg', 'exp_avg_sq'))
        assert variance._version == 2
        alias = variance.detach().view(2, 1)
        pointer = variance.data_ptr()
        writes = []

        def writer(target, value):
            if target is variance:
                writes.append(target._version)
            return _optimizer_update(target, value)

        for beta, expected in ((.75, [1.1875, .1875]), (0., [4., 0.])):
            opt.param_groups[0]['betas'] = (.5, beta)
            p.grad = torch.tensor([2., 0.], device=device)
            before = _arrays([variance])[0]
            pending = alias + 1
            version = variance._version
            storage = variance._saved_storage_version()[-1]
            other = p._version, mean._version
            with patch.object(type(variance), '_optimizer_update', writer):
                opt.step()
            assert writes == [version]
            writes.clear()
            assert variance._version == alias._version == version + 2
            assert (p._version, mean._version) == (other[0] + 1, other[1] + 1)
            assert variance._saved_storage_version()[-1] == storage + 1
            assert variance.data_ptr() == alias.data_ptr() == pointer
            np.testing.assert_array_equal(_arrays([pending])[0].ravel(), before + 1)
            np.testing.assert_array_equal(_arrays([alias])[0].ravel(), expected)
        opt.zero_grad(set_to_none=True)
        late.grad = torch.ones_like(late)
        opt.step()
        assert variance._version == version + 2
        assert opt.state[late]['exp_avg_sq']._version == 2

    def test_scalar_adamw_variance_respects_declined_write(self, device):
        from unittest.mock import patch

        p = torch.nn.Parameter(torch.ones(1, device=device))
        opt = torch.optim.AdamW([p], foreach=False)
        p.grad = torch.ones_like(p)
        opt.step()
        variance = opt.state[p]['exp_avg_sq']
        version = variance._version

        def writer(target, value):
            if target is not variance:
                return _optimizer_update(target, value)

        with patch.object(type(variance), '_optimizer_update', writer):
            opt.step()
        assert variance._version == version

    @onlyCUDA
    def test_scalar_adamw_variance_after_move_and_clip(self, device):
        model = torch.nn.Linear(2, 1, bias=False, device="cpu")
        opt = torch.optim.AdamW(model.parameters(), foreach=False)
        model.to(device)
        p = model.weight
        p.grad = torch.ones_like(p)
        opt.clip_grad_norm(1.)
        variance = opt.param_groups[0]["values"][0]
        assert variance.device.type == device
        assert variance._version == 1
        for expected in (2, 4):
            opt.step()
            assert opt.state[p]["exp_avg_sq"] is variance
            assert variance._version == expected

    @onlyCUDA
    def test_scalar_adamw_relocated_replacement_variance(self, device):
        model = torch.nn.Linear(2, 1, bias=False, device="cpu")
        opt = torch.optim.AdamW(model.parameters(), foreach=False)
        model.weight.grad = torch.ones_like(model.weight)
        opt.step()
        variance = torch.zeros_like(model.weight)
        opt.state[model.weight]["exp_avg_sq"] = variance
        model.to(device)
        model.weight.grad = torch.ones_like(model.weight)
        opt.clip_grad_norm(1.)
        assert variance.device.type == device
        assert variance._version == 1
        opt.step()
        assert opt.state[model.weight]["exp_avg_sq"] is variance
        assert variance._version == 3

    @onlyCUDA
    def test_scalar_adamw_variance_relocation_expires_on_intervening_write(self, device):
        model = torch.nn.Linear(2, 1, bias=False, device="cpu")
        opt = torch.optim.AdamW(model.parameters(), foreach=False)
        model.to(device)
        opt.clip_grad_norm(1.)
        variance = opt.param_groups[0]["values"][0]
        variance.zero_()
        before = variance._version
        model.weight.grad = torch.ones_like(model.weight)
        opt.step()
        assert variance._version == before + 2

    def test_adamw_uses_batch_and_preserves_custom_writer(self, device):
        from unittest.mock import patch
        native = optimizer_adam._optimizer_update_many
        outcomes, writes = [], []

        def observe(*args):
            accepted = native(*args)
            outcomes.append(accepted)
            return accepted

        def custom(target, value):
            writes.append(target)
            return _optimizer_update(target, value)

        parameter = torch.nn.Parameter(torch.tensor([1., 2.], device=device))
        optimizer = torch.optim.AdamW([parameter], lr=.125, weight_decay=0.)
        with patch.object(optimizer_adam, '_optimizer_update_many', observe):
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            if device == 'cuda':
                assert True in outcomes
            before = _arrays([parameter])[0]
            with patch.object(torch.nn.Parameter, '_optimizer_update', custom):
                parameter.grad = torch.ones_like(parameter)
                optimizer.step()
        assert len(writes) == 1 and writes[0] is parameter
        np.testing.assert_allclose(_arrays([parameter])[0], before - .125, atol=1e-6)

    def test_subclasses_and_capture_decline(self, device):
        from unittest.mock import patch
        from jittor._runtime import step_capture

        class CustomParameter(torch.nn.Parameter):
            pass

        p = CustomParameter(torch.ones(2, device=device))
        m, v, value = [torch.zeros(2, device=device) for _ in range(3)]
        active = [(p, m, v, value, 0)]
        updates = [(value, value, value)]
        with patch.object(optimizer_adam, '_optimizer_update_many', side_effect=AssertionError('must decline')):
            assert not optimizer_adam._try_batch_update(active, updates)
            p = torch.nn.Parameter(torch.ones(2, device=device))
            active[0] = (p, m, v, value, 0)
            for name in ('active', 'tracing'):
                with patch.object(step_capture, name, return_value=True):
                    assert not optimizer_adam._try_batch_update(active, updates)

    def test_tracked_param_list_and_tuple_values_commit_cleanly(self, device):
        from jittor.compat.torch.optim_frontend import _TrackedParamList
        from jittor.optim.base import _update_many_preserve_dtype

        p0 = torch.nn.Parameter(torch.tensor([1., 2.], device=device))
        p1 = torch.nn.Parameter(torch.tensor([3., 4.], device=device))
        a0, a1 = p0.detach(), p1.detach()
        v0 = torch.tensor([5., 6.], device=device)
        v1 = torch.tensor([7., 8.], device=device)
        jt.sync_all()

        targets = _TrackedParamList([p0, p1])
        # Shared-storage tuple values (as returned by ACL fused SGD) commit via C++ fast path
        ver0, ver1 = p0._autograd_version(), p1._autograd_version()
        assert tensor_methods._optimizer_write_batch(targets, (a0, a1))
        assert p0._autograd_version() == ver0 + 1
        assert p1._autograd_version() == ver1 + 1

        # Separate-storage tuple values decline cleanly (no JittorTypeError) and update via fallback
        assert not tensor_methods._optimizer_write_batch(targets, (v0, v1))
        _update_many_preserve_dtype(targets, (v0, v1))
        np.testing.assert_allclose(_arrays([p0])[0], [5., 6.], atol=1e-6)
        np.testing.assert_allclose(_arrays([p1])[0], [7., 8.], atol=1e-6)

        # End-to-end Torch SGD step with _TrackedParamList param_group
        opt = torch.optim.SGD([p0, p1], lr=0.1, momentum=0.9)
        p0.grad = torch.ones_like(p0)
        p1.grad = torch.full_like(p1, 2.0)
        opt.step()
        np.testing.assert_allclose(_arrays([p0])[0], [4.9, 5.9], atol=1e-5)
        np.testing.assert_allclose(_arrays([p1])[0], [6.8, 7.8], atol=1e-5)

        # Native trainable jt.Var params updated inside no_grad must retain start_grad
        nv0 = jt.array([1.0, 2.0]).float32()
        nv1 = jt.array([3.0, 4.0]).float32()
        nv0.start_grad()
        nv1.start_grad()
        with jt.no_grad():
            u0 = (nv0 + 1.0).stop_grad()
            u1 = (nv1 + 1.0).stop_grad()
            _update_many_preserve_dtype([nv0, nv1], (u0, u1))
        assert not nv0.is_stop_grad() and not nv1.is_stop_grad()
        np.testing.assert_allclose(nv0.numpy(), [2.0, 3.0], atol=1e-6)
        np.testing.assert_allclose(nv1.numpy(), [4.0, 5.0], atol=1e-6)


instantiate_device_type_tests(TestOptimizerBatchWriteback, globals(), only_for=('cpu', 'cuda'))


def test_batch_writer_rejects_inference_before_recording_a_write():
    first = torch.ones(2, device="cpu")
    with torch.inference_mode():
        last = torch.ones_like(first)
    targets = (first, last)
    for t in targets:
        t.sync()
    before = [t._saved_storage_version() for t in targets]
    with np.testing.assert_raises_regex(RuntimeError, "Inplace update to inference tensor"):
        tensor_methods._optimizer_write_batch(targets, targets)
    assert [t._saved_storage_version() for t in targets] == before


def test_packing_declines_replaced_tensor_metaclass_getter(monkeypatch):
    active, updates, types = _packing_case()
    meta = type(torch.nn.Parameter)
    original = meta.__getattribute__
    calls = []

    def observe(cls, name):
        if name == "_optimizer_update":
            calls.append(cls)
        return original(cls, name)

    monkeypatch.setattr(meta, "__getattribute__", observe)
    assert jt.core._try_pack_optimizer_updates(
        active, updates, types, _optimizer_update, optimizer_adam._BATCH_UPDATE_PROTOCOL) is None
    assert not calls
