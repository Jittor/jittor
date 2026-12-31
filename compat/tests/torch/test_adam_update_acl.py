"""Current-runtime ACL Adam tests, independent of the frozen overlay receipt."""

import os

import numpy as np
import pytest
import torch
import jittor as jt

from jittor.backends.acl.kernels.ops import adam_update as acl_adam
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.compat.torch.installers.tensor.method_api import _optimizer_write_scope
from jittor.optim.algorithms import adam
from jittor.optim.base import _update_preserve_dtype


pytestmark = pytest.mark.skipif(
    os.environ.get("JITTOR_TEST_DEVICES") != "npu", reason="requires an allocated ACL device")


@pytest.fixture(autouse=True)
def _acl_runtime():
    assert jt.compiler.has_acl and jt.flags.use_cuda
    assert torch.Tensor._frontend_backend is jt
    assert jt.core.backend_fallback_count() == 0
    with forbid_backend_fallbacks():
        yield
        jt.sync_all(True)
    assert jt.core.backend_fallback_count() == 0


def _host(value):
    value.sync()
    return value.detach().float().cpu().numpy().copy()


def _state(count, fresh):
    rng = np.random.default_rng(235)
    result = []
    for i, (lo, hi) in enumerate([(-.25, .25), (-.04, .04), (.05, .15), (-.1, .1)]):
        values = rng.uniform(lo, hi, count).astype(np.float32)
        if fresh and i >= 2:
            values.fill(0)
        item = torch.tensor(values, dtype=torch.bfloat16, device="npu", requires_grad=i == 0)
        item.sync()
        result.append(item)
    return result


def _pending_read(tensor):
    # A public clone may now copy immediately on ACL. Keep that snapshot
    # and queue a graph CopyOp so the write must also drain a pending reader.
    snapshot = tensor.clone()
    pending = jt.Var.copy(tensor, True)
    return snapshot, pending


def _check_readers(readers, expected):
    for reader in readers:
        np.testing.assert_array_equal(_host(reader), expected)


def _options(step, decoupled):
    return dict(lr=1e-4, eps=1e-8, weight_decay=.1, betas=(.9, .95), step=step,
                decoupled_weight_decay=decoupled, torch_math=True)


@pytest.mark.parametrize("fresh", [True, False])
@pytest.mark.parametrize("decoupled", [True, False])
def test_tiled_adam_matches_every_state_and_pending_reader(fresh, decoupled):
    # With a large pre-existing second moment the BF16 rounding difference
    # between alpha * g * g and alpha * (g * g) can disappear entirely.
    tile = 4096
    whole, tiled = (_state(3 * tile + 17, fresh) for _ in range(2))
    pointers = [t._storage_address for t in tiled]
    for step in (1, 2, 3):
        options = _options(step, decoupled)
        with _optimizer_write_scope():
            _update_preserve_dtype(whole[0], adam.adam_update(*whole, **options))
        before = [_host(t) for t in tiled]
        pending = [_pending_read(t) for t in tiled]
        assert all(not reader._mem_ptr_now for _, reader in pending)
        with _optimizer_write_scope():
            assert acl_adam.try_tiled_adam_update(*tiled, **options, tile_elements=tile)
        assert pointers == [t._storage_address for t in tiled]
        for old, readers, reference, updated in zip(before, pending, whole, tiled):
            _check_readers(readers, old)
            np.testing.assert_array_equal(_host(updated), _host(reference))


@pytest.mark.parametrize("decoupled", [False, True])
def test_public_step_selects_per_parameter_and_preserves_live_state(monkeypatch, decoupled):
    sizes = (acl_adam.TILE_ELEMENTS + 17, 19)
    actual = [_state(n, True) for n in sizes]
    expected = [_state(n, True) for n in sizes]
    parameters = [state[0] for state in actual]
    optimizer_class = torch.optim.AdamW if decoupled else torch.optim.Adam
    optimizer = optimizer_class(parameters, lr=1e-4, eps=1e-8, weight_decay=.1,
                                betas=(.9, .95), fused=False, foreach=False)
    group = optimizer.param_groups[0]
    # Live state may have been installed by a checkpoint loader.
    group["values"] = [state[2] for state in actual]
    group["m"] = [state[3] for state in actual]
    addresses = [[x._storage_address for x in state] for state in actual]
    original = acl_adam.try_tiled_adam_update
    seen = []

    def track(*args, **kwargs):
        used = original(*args, **kwargs)
        seen.append((int(args[0].numel()), used))
        return used

    monkeypatch.setattr(acl_adam, "try_tiled_adam_update", track)
    steps = [0, 0]
    for active in ((0, 1), (0,), (1,)):
        for i, p in enumerate(parameters):
            p.grad = actual[i][1] if i in active else None
        before = [[_host(x) for x in state] for state in actual]
        pending = [[_pending_read(x) for x in state] for state in actual]
        assert all(not reader._mem_ptr_now for row in pending for _, reader in row)
        seen.clear()
        optimizer.step()
        assert seen == [(sizes[i], i == 0) for i in active]
        for i in active:
            steps[i] += 1
            with _optimizer_write_scope():
                updated = adam.adam_update(*expected[i], **_options(steps[i], decoupled))
                _update_preserve_dtype(expected[i][0], updated)
        for i, state in enumerate(actual):
            p = state[0]
            assert int(optimizer.state[p]["step"].item()) == steps[i]
            assert (p.grad is None) == (i not in active)
            if p.grad is not None:
                np.testing.assert_array_equal(_host(p.grad), before[i][1])
            live = (p, state[1], group["values"][i], group["m"][i])
            assert [x._storage_address for x in live] == addresses[i]
            for x, y, readers, old in zip(live, expected[i], pending[i], before[i]):
                _check_readers(readers, old)
                np.testing.assert_array_equal(_host(x), _host(y))


@pytest.mark.parametrize("reason", ["alias", "overlap", "strided", "active", "tracing", "dtype", "size"])
def test_unsupported_layout_or_capture_declines_before_writing(monkeypatch, reason):
    from jittor._runtime import step_capture

    state = _state(128, False)
    if reason == "alias":
        state[1] = state[0]
    elif reason == "overlap":
        base = _state(129, False)[1]
        state[1], state[2] = base[:-1], base[1:]
        assert state[1]._storage_address + 2 == state[2]._storage_address
    elif reason == "strided":
        state = [x.view(64, 2).transpose(0, 1) for x in state]
        assert not state[0]._storage_is_contiguous()
    elif reason == "dtype":
        state[-1] = state[-1].float()
    before = [_host(x) for x in state]
    tile = 128 if reason == "size" else 16
    with monkeypatch.context() as patch:
        if reason in ("active", "tracing"):
            patch.setattr(step_capture, reason, lambda: True)
        assert not acl_adam.try_tiled_adam_update(*state, **_options(1, True), tile_elements=tile)
    for original, current in zip(before, state):
        np.testing.assert_array_equal(_host(current), original)


def test_tile_count_does_not_multiply_public_storage_versions():
    state = _state(113, False)
    aliases = [t.detach() for t in state]
    previous = [(t._autograd_version(), t._saved_storage_version()[-1]) for t in state]
    with _optimizer_write_scope():
        assert acl_adam.try_tiled_adam_update(*state, **_options(1, False), tile_elements=32)
    for tensor, alias, (version, storage), delta in zip(state, aliases, previous, (1, 0, 1, 1)):
        assert tensor._autograd_version() == alias._autograd_version() == version + delta
        assert tensor._saved_storage_version()[-1] == storage + delta


@pytest.mark.parametrize("slot", [0, 2, 3], ids=["param", "variance", "momentum"])
@pytest.mark.parametrize("target_is_view", [False, True], ids=["sibling", "view"])
def test_materialized_logical_view_declines_before_first_tile(slot, target_is_view):
    state = _state(128, False)
    target = state[slot]
    sibling = target.detach().clone()
    sibling.sync()
    assert sibling._storage_address != target._storage_address
    view, base = (target, sibling) if target_is_view else (sibling, target)
    view._set_view_of(base, Ellipsis)
    assert not view._storage_view_is_physical()
    before = [(_host(t), t._autograd_version()) for t in [*state, sibling]]
    with _optimizer_write_scope():
        assert not acl_adam.try_tiled_adam_update(*state, **_options(1, True), tile_elements=16)
    for t, (data, version) in zip([*state, sibling], before):
        assert t._autograd_version() == version
        np.testing.assert_array_equal(_host(t), data)
