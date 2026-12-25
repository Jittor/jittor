"""Retained native holders keep pending readouts after other holders disappear."""
import gc
import numpy as np
import pytest
import jittor as jt
import torch


def _require_device(device):
    if device == 'cuda' and (not jt.compiler.has_rocm or not torch.cuda.is_available()):
        pytest.skip('actual ROCm device required')


def _data(device):
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    return values, torch.tensor(values, device=device)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('how', ['add', 'copy', 'native'])
def test_temporary_assignment_holder_keeps_source_snapshots(device, how):
    _require_device(device)
    def mutate(source, value):
        if how == 'add':
            source.add_(value)
        elif how == 'copy':
            source.copy_(source + value)
        else:
            rhs = source + value
            rhs.sync(False, False)
            source._copy_into(rhs, False)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, auto_graph_replay=0, backend_fallback='error'):
        a_np, a = _data(device)
        b_np = a_np + 5
        b = torch.tensor(b_np, device=device)
        a.sync(False, False)
        b.sync(False, False)
        destination = torch.empty((3, 8), device=device)
        # An ordinary functional node, followed by native holder assignment.
        # No experimental deferral guard is enabled for this regression.
        destination.assign(destination.setitem((Ellipsis, slice(None, None, 2)), a))
        assert not destination._mem_ptr_now
        va, vb, vx = a._version, b._version, destination._version
        mutate(a, 100)
        destination.assign(destination.setitem((Ellipsis, slice(1, None, 2)), b))
        mutate(b, 200)
        expected = np.empty((3, 8), dtype=np.float32)
        expected[:, ::2], expected[:, 1::2] = a_np, b_np
        np.testing.assert_array_equal(destination.numpy(), expected)
        np.testing.assert_array_equal(a.numpy(), a_np + 100)
        np.testing.assert_array_equal(b.numpy(), b_np + 200)
        assert a._version == va + 1 and b._version == vb + 1
        assert destination._version == vx + 1


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('survivor', [0, 1, 2])
@pytest.mark.parametrize('remove', ['destruct', 'release', 'rebind'])
def test_readout_survives_any_owner_unlink(device, survivor, remove):
    _require_device(device)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, auto_graph_replay=0, backend_fallback='error'):
        values, source = _data(device)
        source.sync(False, False)
        new_value = torch.full_like(source, 99)
        new_value.sync(False, False)
        readout = source * 3
        holders = [readout, readout._alias(), readout._alias()]
        assert all(not t._mem_ptr_now for t in holders)
        del readout
        retained = holders[survivor]
        removed = [t for i, t in enumerate(holders) if i != survivor]
        del holders
        if remove == 'release':
            for t in removed:
                t.release_from_holders()
                t.release_from_holders()
            del t
        elif remove == 'rebind':
            for t in removed:
                t.assign(torch.zeros_like(source))
            del t
        del removed
        gc.collect()
        unrelated = new_value + 17
        assert not unrelated._mem_ptr_now and not retained._mem_ptr_now
        old_version = source._version
        source._copy_into(new_value, False)
        assert source._version == old_version + 1
        assert not unrelated._mem_ptr_now
        np.testing.assert_array_equal(retained.numpy(), values * 3)
        np.testing.assert_array_equal(source.numpy(), np.full(values.shape, 99))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_fusion_retains_intermediate_after_alias_gc(device):
    _require_device(device)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, auto_graph_replay=0, backend_fallback='error'):
        values, source = _data(device)
        source.sync(False, False)
        retained = source * 3
        temporary = retained._alias()
        del temporary
        gc.collect()
        later = retained + 7
        later.sync(False, False)
        source.add_(100)
        np.testing.assert_array_equal(later.numpy(), values * 3 + 7)
        np.testing.assert_array_equal(retained.numpy(), values * 3)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('self_swap', [False, True])
def test_swap_transfers_readout_ownership(device, self_swap):
    _require_device(device)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, auto_graph_replay=0, backend_fallback='error'):
        values, source = _data(device)
        source.sync(False, False)
        replacement = torch.full_like(source, 99)
        replacement.sync(False, False)
        retained, temporary = source * 3, source + 7
        if self_swap:
            retained.swap(retained)
        else:
            temporary.swap(retained)
            retained, temporary = temporary, retained
        del temporary
        gc.collect()
        source._copy_into(replacement, False)
        np.testing.assert_array_equal(retained.numpy(), values * 3)
        np.testing.assert_array_equal(source.numpy(), np.full(values.shape, 99))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_physical_alias_readout_and_storage_version(device):
    _require_device(device)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, auto_graph_replay=0, backend_fallback='error'):
        values, source = _data(device)
        source.sync(False, False)
        view = source.view(-1)
        view.sync(False, False)
        assert view._storage_view_is_physical()
        source_id = source._saved_storage_version()
        view_id = view._saved_storage_version()
        assert source_id[1:] == view_id[1:]
        pointer, version = source._mem_ptr_now, source._version
        retained = view * 3
        tmp = retained._alias()
        del tmp
        source.copy_(source + 100)
        assert source._mem_ptr_now == pointer == view._mem_ptr_now
        assert source._version == view._version == version + 1
        assert source._saved_storage_version() == [source_id[0], source_id[1], source_id[2] + 1]
        assert view._saved_storage_version() == [view_id[0], view_id[1], view_id[2] + 1]
        np.testing.assert_array_equal(retained.numpy(), (values * 3).reshape(-1))
        np.testing.assert_array_equal(view.numpy(), (values + 100).reshape(-1))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_alias_in_exception_cycle_preserves_input_holder(device):
    _require_device(device)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, auto_graph_replay=0, backend_fallback='error'):
        values, source = _data(device)
        source.sync(False, False)
        retained = source * 3
        consumer = retained + 7

        def temporary_owner():
            # The _input wrapper is another holder of the same Var. A
            # traceback/cycle may postpone its destruction until GC runs.
            cycle = [consumer._input(0)]
            cycle.append(cycle)
            raise LookupError('aborted construction')

        try:
            temporary_owner()
        except LookupError:
            pass
        gc.collect()
        # The consumer is also removed, so only the intermediate holder
        # can establish that the source mutation must preserve a readout.
        del consumer
        source.add_(100)
        np.testing.assert_array_equal(retained.numpy(), values * 3)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_storage_replay_on_changing_inputs(device):
    _require_device(device)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, auto_graph_replay=0, backend_fallback='error'):
        def step(x):
            old = x * 3
            tmp = old._alias()
            del tmp
            return old + 1
        runner = torch.compile(step, mode='reduce-overhead')
        previous = []
        try:
            for i in range(6):
                values = np.arange(12, dtype=np.float32).reshape(3, 4) + i
                x = torch.tensor(values, device=device)
                expected = values * 3 + 1
                output = runner(x)
                output.sync(False, False)
                np.testing.assert_array_equal(output.numpy(), expected)
                previous.append((output, expected))
                x.add_(100)
            assert runner.stats['replayed'] >= 2, runner.stats
            for output, expected in previous:
                np.testing.assert_array_equal(output.numpy(), expected)
        finally:
            runner.invalidate()
