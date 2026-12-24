"""Native checkpoint snapshots and CUDA graph staging lifetimes."""

import gc
import weakref
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from _helpers.device_types import instantiate_device_type_tests, onlyCUDA
from jittor._runtime import checkpoint_replay as replay
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.autograd import checkpoint
from jittor.autograd._checkpoint_capture import Capture


@pytest.fixture(autouse=True)
def enable_replay(monkeypatch):
    monkeypatch.delenv("JITTOR_CHECKPOINT_REPLAY", raising=False)
    with jt.flag_scope(auto_graph_replay=1), forbid_backend_fallbacks():
        yield


class Scale(jt.Module):
    def __init__(self):
        self.weight = jt.ones((8,)).start_grad()
        self.factor = 1.

    def execute(self, x):
        return x * self.weight * self.factor


def _step(layer, rows, value=1):
    x = jt.full((rows, 8), float(value)).start_grad()
    y = checkpoint(layer, x)
    dx, dw = jt.grad(y.sum(), [x, layer.weight])
    np.testing.assert_array_equal(y.numpy(), value * layer.factor)
    np.testing.assert_array_equal(dx.numpy(), layer.factor)
    np.testing.assert_array_equal(dw.numpy(), rows * value * layer.factor)


class TestCheckpointCaptureReplay:
    def test_no_buffers(self, device):
        capture = Capture(Scale(), (), {})
        with patch.object(jt, "sync", wraps=jt.sync) as sync:
            capture.prepare_buffers()
            sync.assert_not_called()
        assert capture.buffers == {}

    def test_unique_snapshots(self, device):
        layer = jt.Module()
        for dtype in ("float32", "float16", "bfloat16", "int64", "bool"):
            value = jt.array([0, 1, 1]).cast(dtype).stop_grad()
            layer.register_buffer("buf_" + dtype, value)
        layer.register_buffer("alias", layer.buf_float32, persistent=False)
        layer.register_buffer("empty", jt.empty((0, 3)).stop_grad())
        capture = Capture(layer, (), {})
        assert len(capture.buffer_slots) == 7
        with patch.object(jt, "sync", wraps=jt.sync) as sync:
            capture.prepare_buffers()
            sync.assert_called_once_with(list(capture.buffers.values()), False, False)
        assert len(capture.buffers) == 6
        # Overwrite the original storage before inspecting any snapshot.
        with jt.no_grad():
            layer.buf_float32._copy_into(jt.zeros((3,)))
        np.testing.assert_array_equal(layer.buf_float32.numpy(), 0.)
        for _, _, key, value in capture.buffer_slots:
            saved = capture.buffers[key]
            assert saved.is_finished and not saved.requires_grad
            assert saved.dtype == value.dtype and tuple(saved.shape) == tuple(value.shape)
            if value.numel():
                np.testing.assert_array_equal(saved.float32().numpy(), [0, 1, 1])
        with capture.replay([]):
            assert layer.alias is layer.buf_float32
            np.testing.assert_array_equal(layer.alias.numpy(), [0, 1, 1])
        np.testing.assert_array_equal(layer.alias.numpy(), 0.)

    def test_async_snapshot_before_mutation(self, device):
        with jt.flag_scope(async_execution=1, auto_flush_ops=1, async_flush_ops=1,
                           async_min_caller_us=0):
            layer = jt.Module()
            layer.register_buffer("first", jt.full((4096,), 2.).stop_grad())
            layer.register_buffer("second", jt.full((4096,), 3.).stop_grad())
            capture = Capture(layer, (), {})
            replacement = jt.zeros((4096,)).sync()
            capture.prepare_buffers()
            with jt.no_grad():
                layer.first._copy_into(replacement)
                layer.second._copy_into(replacement)
            for name, value in (("first", 2.), ("second", 3.)):
                live = getattr(layer, name)
                np.testing.assert_array_equal(live.numpy(), 0.)
                np.testing.assert_array_equal(capture.buffers[live.id].numpy(), value)

    @onlyCUDA
    def test_two_gpu_snapshots(self, device):
        if capability.device_count("cuda") < 2:
            pytest.skip("requires two CUDA devices")
        layer = jt.Module()
        for index in range(2):
            value = jt.full((8,), float(index + 1)).to(f"cuda:{index}").stop_grad()
            layer.register_buffer(f"buf{index}", value)
        capture = Capture(layer, (), {})
        capture.prepare_buffers()
        for index in range(2):
            saved = capture.buffers[getattr(layer, f"buf{index}").id]
            assert saved.placement_backend == 1 and saved.device_id == index
            np.testing.assert_array_equal(saved.numpy(), index + 1)

    @onlyCUDA
    def test_mixed_placement(self, device):
        layer = jt.Module()
        layer.register_buffer("host", jt.ones((3,)).to("cpu").stop_grad())
        layer.register_buffer("gpu", jt.full((5,), 2.).to("cuda").stop_grad())
        capture = Capture(layer, (), {})
        capture.prepare_buffers()
        assert {v.placement_backend for v in capture.buffers.values()} == {0, 1}
        for _, _, key, value in capture.buffer_slots:
            saved = capture.buffers[key]
            assert saved.placement_backend == value.placement_backend
            if value.placement_backend == 1:
                assert saved.device_id == value.device_id
            np.testing.assert_array_equal(saved.numpy(), value.numpy())

    def test_batch_norm_updates_once(self, device):
        layer = jt.nn.Sequential(jt.nn.BatchNorm(4), jt.nn.BatchNorm(4))
        layer[0].num_batches_tracked = jt.zeros((1,), dtype="int64").stop_grad()
        x = jt.array(np.arange(32, dtype=np.float32).reshape(8, 4)).start_grad()
        capture = Capture(layer, (), {})
        assert len(capture.buffer_slots) == 6
        y = checkpoint(layer, x)
        states = [(m, name, getattr(m, name).numpy().copy())
                  for m, name, _, _ in capture.buffer_slots]
        assert np.any(layer[0].running_mean.numpy() != 0)
        jt.grad(y.sqr().sum(), x).sync()
        for m, name, saved in states:
            np.testing.assert_array_equal(getattr(m, name).numpy(), saved)
        assert layer not in replay._sites

    def test_backward_uses_pre_forward_snapshot(self, device):
        class Buffered(jt.Module):
            def __init__(self):
                self.register_buffer("scale", jt.full((3,), 2.).stop_grad())

            def execute(self, x):
                return x * self.scale

        layer = Buffered()
        x = jt.ones((3,)).start_grad()
        y = checkpoint(layer, x)
        y.sync()
        with jt.no_grad():
            layer.scale._copy_into(jt.full((3,), 7.))
        np.testing.assert_array_equal(jt.grad(y.sum(), x).numpy(), 2.)
        np.testing.assert_array_equal(layer.scale.numpy(), 7.)

    def test_replay_and_scalar_change(self, device):
        layer = Scale()
        for step, factor in enumerate((1., 1., 1., 2., 2., 2.)):
            layer.factor = factor
            _step(layer, 4, step + 1)
            if device == "cpu":
                assert layer not in replay._sites
            else:
                plans = replay._sites[layer].plans
                if step % 3:
                    assert [plans[b].replays for b in (False, True)] == [step % 3] * 2
                else:
                    assert not plans

    def test_dropout_masks_and_rng(self, device):
        from jittor.distributed.checkpoint import _restore_rng, _rng_snapshot

        class Dropouts(Scale):
            def execute(self, x):
                return (jt.nn.dropout(x, 0.5, True) * self.weight,
                        jt.nn.dropout(x, 0.75, True))

        def run(enabled):
            layer = Dropouts()
            results = []
            with jt.flag_scope(auto_graph_replay=enabled):
                for _ in range(4):
                    x = jt.ones((7, 8)).start_grad()
                    a, b = checkpoint(layer, x)
                    dx = jt.grad(a.sum() + b.sum(), x)
                    np.testing.assert_array_equal(dx.numpy(), (a + b).numpy())
                    results.append([v.numpy().copy() for v in (a, b, dx, jt.rand((19,)))])
            if enabled and device == "cuda":
                for backward in (False, True):
                    plan = replay._sites[layer].plans[backward]
                    assert plan.replays == 3 and plan.batch is not None
                    assert len(plan.draws) == 2
            return results

        state = _rng_snapshot()
        try:
            expected = run(0)
            _restore_rng(state)
            observed = run(1)
        finally:
            _restore_rng(state)
        for actual, reference in zip(observed, expected):
            for value, target in zip(actual, reference):
                np.testing.assert_array_equal(value, target)

    def test_transposed_output(self, device):
        class Transposed(Scale):
            def execute(self, x):
                return (x * self.weight).transpose(0, 1)

        layer = Transposed()
        with jt.flag_scope(transpose_storage_view=1):
            for _ in range(3):
                x = jt.ones((4, 8)).start_grad()
                y = checkpoint(layer, x)
                assert tuple(y._storage_strides()) == (1, 8)
                np.testing.assert_array_equal(jt.grad(y.sum(), x).numpy(), 1.)
        if device == "cuda":
            assert replay._sites[layer].plans[False] is None

    @onlyCUDA
    def test_rejected_recording_keeps_private_views(self, device):
        class Views(Scale):
            def execute(self, x):
                data = x._storage_data_alias()  # Native equivalent of Torch's x.data.
                return x.transpose(0, 1), x, x * self.weight, data.transpose(0, 1)

        writer = Scale()
        reader = Views()
        with jt.flag_scope(transpose_storage_view=1):
            for _ in range(2):
                _step(writer, 4)
            data = np.arange(32, dtype=np.float32).reshape(4, 8)
            eager = checkpoint(reader, jt.array(data).start_grad())
            x = jt.array(data).start_grad()
            view, direct, product, detached = checkpoint(reader, x)
            assert replay._sites[reader].plans[False] is None
            _step(writer, 4, 99)
            assert replay._sites[writer].plans[False].replays == 2
            assert tuple(view._storage_strides()) == (1, 8)
            assert view.requires_grad and direct.requires_grad
            assert view._saved_storage_version()[1] == direct._saved_storage_version()[1]
            assert detached.requires_grad == eager[-1].requires_grad
            assert tuple(detached._storage_strides()) == (1, 8)
            assert detached._mem_ptr_now == direct._mem_ptr_now
            assert detached._saved_storage_version()[1] != direct._saved_storage_version()[1]
            np.testing.assert_array_equal(detached.numpy(), data.T)
            np.testing.assert_array_equal(view.numpy(), data.T)
            np.testing.assert_array_equal(direct.numpy(), data)
            np.testing.assert_array_equal(product.numpy(), data)
            dx = jt.grad(view.sum() + direct.sum() + product.sum(), x)
            np.testing.assert_array_equal(dx.numpy(), 3.)

    @onlyCUDA
    def test_rejected_complex_pair_view(self, device):
        data = np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex64)
        with jt.no_grad(), jt.flag_scope(transpose_storage_view=1):
            x = jt.array(data)
            plan = replay._Plan([x])
            plan.draws = []
            buf = plan.inputs[0]
            buf._copy_into(x)
            pair = jt.nn.view_as_real(buf).transpose(0, 1)
            saved, sibling = plan.fallback_outputs([pair, buf])
            buf._copy_into(jt.zeros_like(x))
            assert saved.dtype == pair.dtype and saved.device_id == pair.device_id
            assert tuple(saved._storage_strides()) == (1, 2)
            assert saved._mem_ptr_now == sibling._mem_ptr_now
            np.testing.assert_array_equal(saved.numpy(), data.view(np.float32).reshape(-1, 2).T)

    @onlyCUDA
    def test_rejected_partial_dtype_view(self, device):
        data = np.arange(9, dtype=np.float32)
        with jt.no_grad():
            x = jt.array(data)
            plan = replay._Plan([x])
            plan.draws = []
            buf = plan.inputs[0]
            buf._copy_into(x)
            # Only the first eight floats are viewed as int64. The ninth
            # still belongs to the sibling output.
            prefix = buf._strided_view((8,), (1,), 0)
            wide = jt.reinterpret_view(prefix, (4,), "int64")
            tail = wide._storage_data_alias()._strided_view((2,), (2,), 1)
            pairs = jt.nn.view_as_complex(prefix._strided_view((4, 2), (2, 1), 0))
            saved, offset, sibling, complex_view = plan.fallback_outputs([wide, tail, buf, pairs])
            buf._copy_into(jt.zeros_like(x))
            assert saved.dtype == wide.dtype and saved.device_id == wide.device_id
            assert saved._mem_ptr_now == sibling._mem_ptr_now
            assert complex_view._mem_ptr_now == sibling._mem_ptr_now
            assert offset._mem_ptr_now == sibling._mem_ptr_now + 8
            assert offset._storage_offset() == 1 and tuple(offset._storage_strides()) == (2,)
            np.testing.assert_array_equal(saved.numpy(), data[:8].view(np.int64))
            np.testing.assert_array_equal(offset.numpy(), data[:8].view(np.int64)[1::2])
            np.testing.assert_array_equal(complex_view.numpy(), data[:8].view(np.complex64))
            np.testing.assert_array_equal(sibling.numpy(), data)

    @onlyCUDA
    def test_rejected_draw_preserves_offset_and_stride(self, device):
        with jt.no_grad():
            plan = replay._Plan([])
            mask = jt.array([False, True, False, True, False])
            buf = plan._stage("draw", 0, mask)
            buf._copy_into(mask)
            plan.draws = [(buf, tuple(mask.shape), 0.5)]
            odd = buf._strided_view((2,), (2,), 1)
            saved, unused = plan.fallback_outputs([odd, None])
            buf._copy_into(jt.zeros_like(mask))
            assert unused is None and not saved.requires_grad
            assert saved.dtype == odd.dtype and saved.device_id == odd.device_id
            assert tuple(saved._storage_strides()) == (2,) and saved._storage_offset() == 1
            np.testing.assert_array_equal(saved.numpy(), [True, True])

    @onlyCUDA
    def test_forward_invalidation_releases_backward(self, device):
        layer = Scale()
        _step(layer, 13)
        with patch.object(jt.core, "graph_release", wraps=jt.core.graph_release) as release:
            _step(layer, 13)
            plans = replay._sites[layer].plans
            arena = plans[True].arena
            handle = plans[True].handle
            backward = weakref.ref(plans[True])
            keys = {key for key, slot in arena.buffers.items()
                    if slot in plans[True]._staging_slots and slot not in plans[False]._staging_slots}
            assert keys
            with patch.object(jt.core, "graph_leaves_moved", return_value=True):
                _step(layer, 13)
            gc.collect()
            assert plans[False] is None and plans[True] is None
            assert backward() is None
            release.assert_any_call(handle)
            assert keys.isdisjoint(arena.buffers)

    @onlyCUDA
    def test_backward_invalidation_keeps_forward(self, device):
        layer = Scale()
        for _ in range(2):
            _step(layer, 4)
        plans = replay._sites[layer].plans
        forward = plans[False]
        x = jt.ones((4, 8)).start_grad()
        loss = checkpoint(layer, x).sum()
        with patch.object(jt.core, "graph_leaves_moved", return_value=True):
            np.testing.assert_array_equal(jt.grad(loss, x).numpy(), 1.)
        assert plans[True] is None and plans[False] is forward
        _step(layer, 4)
        assert forward.replays == 3

    @onlyCUDA
    def test_record_exception_releases_graph(self, device):
        plan = replay._Plan([])
        root = jt.ones((8,))
        with (
            patch.object(jt.core, "graph_host_work", return_value=False),
            patch.object(jt.core, "graph_capture_begin", return_value=True),
            patch.object(jt.core, "graph_capture_end", return_value=123) as end,
            patch.object(jt.core, "graph_release") as release,
            patch.object(jt, "sync", side_effect=[None, RuntimeError("capture failed")]),
        ):
            with pytest.raises(RuntimeError, match="capture failed"):
                plan.record([root])
            end.assert_called_once_with()
            release.assert_called_once_with(123)
            assert not plan.handle

    @onlyCUDA
    def test_record_twice(self, device):
        layer = Scale()
        for _ in range(2):
            _step(layer, 4)
        plan = replay._sites[layer].plans[False]
        with pytest.raises(RuntimeError, match="already recorded"):
            plan.record([])
        _step(layer, 4)
        assert plan.replays == 2

    @onlyCUDA
    def test_standalone_staging(self, device):
        arena = replay._Arena()
        x = jt.ones((13,))
        buf = arena.staging("input", 0, x)
        assert type(buf) is type(x)
        gc.collect()
        buf._copy_into(x)
        np.testing.assert_array_equal(buf.numpy(), 1.)
        del buf
        gc.collect()
        assert not arena.buffers

    @onlyCUDA
    def test_shared_arena_evicts_unique_shapes(self, device):
        def warm(rows):
            layer = Scale()
            for _ in range(3):
                _step(layer, rows)
            return layer

        first = warm(5)
        other = warm(5)
        unique = warm(11)
        plan = replay._sites[first].plans[False]
        arena = plan.arena
        assert replay._sites[other].plans[False].inputs[0] is plan.inputs[0]
        assert replay._sites[unique].plans[False].arena is arena
        keys = {key for key in arena.buffers if key[2][1] == (11, 8)}
        assert keys
        ref = weakref.ref(unique)
        del unique
        gc.collect()
        assert ref() is None
        assert keys.isdisjoint(arena.buffers)
        del other
        gc.collect()
        _step(first, 5, 2)
        assert plan.replays == 3


instantiate_device_type_tests(TestCheckpointCaptureReplay, globals(), only_for=("cpu", "cuda"))
