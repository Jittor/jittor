"""Native DDP and Jittor optimizer lifecycle contracts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import gc
import unittest
import weakref
from unittest.mock import patch

import jittor as jt
from jittor import nn
from jittor import distributed
from jittor.nn.parallel import DistributedDataParallel
from jittor.nn.parallel import distributed_data_parallel as ddp


_TEST_HANDLE = 10000


class _Group:
    def __init__(self, size=2, ranks=None):
        self._size = size
        self.ranks = list(range(size)) if ranks is None else list(ranks)

    def size(self):
        return self._size


def _canonical_group(world_size):
    global _TEST_HANDLE
    from jittor.distributed import process_group as pg_mod

    _TEST_HANDLE += 1
    group = pg_mod.ProcessGroup(list(range(world_size)), "native-test")
    group._backend_kind = "mpi"
    group._backend_handle = _TEST_HANDLE
    return group


@contextmanager
def _native_dist(world_size, all_reduce=None, broadcast=None):
    """Supply the public API contract while exercising native DDP/Optimizer."""
    from jittor.distributed import process_group as pg_mod

    group = _canonical_group(world_size)
    calls = {"all_reduce": [], "broadcast": []}

    def reduce(tensor, op="sum", group=None):
        calls["all_reduce"].append((tuple(tensor.shape), op))
        if all_reduce is None:
            return tensor
        return all_reduce(tensor, op)

    def send(tensor, src=0, group=None):
        calls["broadcast"].append((tuple(tensor.shape), src))
        if broadcast is None:
            return tensor
        return broadcast(tensor, src)

    with patch.object(distributed, "is_initialized", return_value=world_size > 1,
                      create=True), \
            patch.object(distributed, "get_world_size", return_value=world_size,
                         create=True), \
            patch.object(distributed, "get_default_group", return_value=group,
                         create=True), \
            patch.object(distributed, "all_reduce", side_effect=reduce,
                         create=True), \
            patch.object(distributed, "broadcast", side_effect=send,
                         create=True):
        try:
            yield group, calls
        finally:
            pg_mod.destroy_process_group(group)


class _OneWeight(nn.Module):
    def __init__(self):
        self.weight = jt.array([2.0], dtype="float32")
        self.register_buffer("running", jt.array([5.0], dtype="float32"),
                             persistent=False)

    def execute(self, x):
        return self.weight * x


class _TwoWeights(_OneWeight):
    def __init__(self):
        super().__init__()
        self.second = jt.array([4.0], dtype="float32")

    def execute(self, x):
        return (self.weight + self.second) * x


class _UnusedWeight(_OneWeight):
    def __init__(self):
        super().__init__()
        self.unused = jt.array([7.0], dtype="float32")

    def execute(self, x):
        return self.weight * x


class TestNativeDistributedDataParallel(unittest.TestCase):
    def test_world_one_is_identity_and_optimizer_stays_native(self):
        with _native_dist(1) as (_group, calls):
            model = DistributedDataParallel(_OneWeight())
            optimizer = jt.optim.SGD(model.parameters(), lr=0.1)
            optimizer.step(model(jt.array([3.0])).sum())
            self.assertAlmostEqual(float(model.module.weight.numpy()[0]), 1.7, places=5)
            self.assertEqual(calls["all_reduce"], [])
            self.assertEqual(calls["broadcast"], [])
            self.assertEqual(model.named_parameters()[0][0], "module.weight")
            self.assertNotIn("module.running", model.state_dict())

    def test_constructor_broadcasts_parameters_and_all_buffers(self):
        with _native_dist(2) as (_group, calls):
            model = DistributedDataParallel(_OneWeight())
            self.assertEqual(calls["broadcast"], [((1,), 0), ((1,), 0)])
            self.assertEqual(model.buffers()[0].numpy().tolist(), [5.0])

    def test_no_sync_accumulates_then_means_once_before_step(self):
        # Pretend the remote rank's accumulated gradient is 4. Rank 0 has two
        # local micro-batches whose gradients sum to 2, so the global mean is 3.
        def average_with_remote(tensor, op):
            if tuple(tensor.shape) == (1,):
                return (tensor + 4.0) / 2.0
            return tensor

        with _native_dist(2, all_reduce=average_with_remote) as (_group, calls):
            model = DistributedDataParallel(_OneWeight())
            optimizer = jt.optim.SGD(model.parameters(), lr=0.1)
            with model.no_sync():
                optimizer.backward(model(jt.array([1.0])).sum())

            self.assertEqual(
                len([item for item in calls["all_reduce"] if item[0] == (1,)]), 0
            )
            with self.assertRaisesRegex(RuntimeError, "still local"):
                optimizer.step()

            optimizer.backward(model(jt.array([1.0])).sum())
            grad = optimizer.param_groups[0]["grads"][0]
            self.assertAlmostEqual(float(grad.numpy()[0]), 3.0, places=5)
            self.assertEqual(
                len([item for item in calls["all_reduce"] if item[0] == (1,)]), 1,
                "each DDP parameter must be reduced exactly once per synced backward",
            )
            optimizer.step()
            self.assertAlmostEqual(float(model.module.weight.numpy()[0]), 1.7, places=5)

    def test_ready_collective_result_or_input(self):
        for ready_result in (True, False):
            def reduce(value, op):
                if tuple(value.shape) != (1,):
                    return value  # Parameter/step signature exchange.
                result = value + 4.0
                result.sync()
                return result if ready_result else result + 0.0

            with self.subTest(ready_result=ready_result), _native_dist(2, all_reduce=reduce):
                model = DistributedDataParallel(_OneWeight())
                grad = jt.array([1.0])
                _, pending = ddp._sync_optimizer_gradients([(model.module.weight, grad)])
                self.assertEqual(pending, [])
                self.assertEqual(grad.numpy().tolist(), [5.0])

    def test_ready_collective_keeps_the_previous_pending_dependency(self):
        done = jt.array([3.0])
        done.sync()
        pending = [jt.array([7.0]) + 1.0]
        self.assertIs(ddp._chain_dependency(done, pending), pending)
        self.assertIs(ddp._chain_dependency(done, pending, through_input=False), pending)
        self.assertIs(ddp._chain_dependency(done + 0.0, pending), pending)
        with self.assertRaisesRegex(RuntimeError, "unexecuted tensor"):
            done._add_dependency(pending)

    def test_pending_collectives_are_still_ordered(self):
        first = jt.array([1.0]) + 2.0
        second = jt.array([3.0]) * 2.0
        chain = ddp._chain_dependency(first + 1.0, [])
        self.assertEqual(len(chain), 1)
        chain = ddp._chain_dependency(second + 1.0, chain)
        self.assertEqual(len(chain), 1)
        self.assertFalse(first.is_finished)
        chain[0].sync()
        self.assertTrue(first.is_finished)
        self.assertEqual(second.numpy().tolist(), [6.0])

    def test_pending_broadcast_links_the_output_itself(self):
        previous = jt.array([5.0]) + 1.0
        broadcast = jt.array([7.0]) * 3.0
        pending = ddp._chain_dependency(broadcast, [previous], through_input=False)
        self.assertIs(pending[0], broadcast)
        self.assertFalse(previous.is_finished)
        broadcast.sync()
        self.assertTrue(previous.is_finished)
        self.assertEqual(broadcast.numpy().tolist(), [21.0])

    def test_static_steps_only_verify_the_first_synced_backward(self):
        with _native_dist(2) as (_, calls), patch.object(
            ddp, "_signature_check", wraps=ddp._signature_check
        ) as check:
            model = DistributedDataParallel(_OneWeight())
            optimizer = jt.optim.SGD(model.parameters(), lr=0.1)
            with model.no_sync():
                optimizer.backward(model(jt.array([1.0])).sum())
            self.assertEqual(check.call_count, 1)  # constructor only
            self.assertIsNone(model._jittor_ddp_state.verified_step_signature)
            optimizer.step(model(jt.array([1.0])).sum())
            self.assertEqual(check.call_count, 2)
            self.assertIsNotNone(model._jittor_ddp_state.verified_step_signature)
            calls["all_reduce"].clear()
            with patch.object(jt.Var, "numpy", side_effect=AssertionError("host read")):
                for _ in range(3):
                    optimizer.step(model(jt.array([2.0])).sum())
            self.assertEqual(check.call_count, 2)
            self.assertEqual(calls["all_reduce"], [((1,), "mean")] * 3)
            self.assertAlmostEqual(float(model.module.weight.numpy()[0]), 1.2, places=5)

    def test_world_one_rejects_replaced_parameter(self):
        with _native_dist(1):
            model = DistributedDataParallel(_OneWeight())
            original = model.module.weight
            model.module.weight = jt.ones_like(original)
            with self.assertRaisesRegex(jt.JittorError, "parameters or buffers changed"):
                ddp._sync_optimizer_gradients([(original, jt.ones_like(original))])

    def test_first_step_checks_metadata_on_construction_device(self):
        placements = []

        def observe(tensor, op):
            placements.append(jt.core.dispatch_context([tensor]))
            return tensor

        with jt.flag_scope(use_cuda=0), _native_dist(2, all_reduce=observe):
            model = DistributedDataParallel(_OneWeight())
            weight = model.module.weight
            # Simulate a move before the first backward even on CPU-only hosts.
            with patch.object(ddp, "_value_placement", return_value=("cuda", 1)):
                with self.assertRaisesRegex(jt.JittorError, "parameters or buffers changed"):
                    ddp._sync_optimizer_gradients([(weight, jt.ones(1))])
            self.assertEqual(placements, [("cpu", -1)] * 2)

    def test_second_wrapper_invalidates_exclusive_cache(self):
        metadata = []

        def observe(tensor, op):
            if tuple(tensor.shape) == (32,):
                metadata.append(tensor.numpy().tobytes())
            return tensor

        def sync(model):
            ddp._sync_optimizer_gradients([(model.module.weight, jt.ones(1))])

        with _native_dist(2, all_reduce=observe):
            first = DistributedDataParallel(_OneWeight())
            sync(first)
            self.assertIsNotNone(first._jittor_ddp_state.verified_step_signature)
            second = DistributedDataParallel(_OneWeight())
            self.assertIsNone(first._jittor_ddp_state.verified_step_signature)
            self.assertEqual(first._jittor_ddp_state.wrapper_index, 1)
            self.assertEqual(second._jittor_ddp_state.wrapper_index, 2)
            metadata.clear()
            for model in (first, second, first, second):
                sync(model)
            self.assertEqual(len(metadata), 4)
            self.assertNotEqual(metadata[0], metadata[1])
            self.assertEqual(metadata[:2], metadata[2:])

    def test_shared_group_rejects_crossed_wrappers_on_both_ranks(self):
        from jittor.distributed.gloo import GlooCommunicator
        from jittor.distributed.store import Store

        from jittor.distributed import process_group as pg_mod

        store = Store(timeout=10)
        groups = [pg_mod.ProcessGroup([0, 1], "gloo-shared") for _ in range(2)]
        with jt.flag_scope(use_cuda=0), _native_dist(2), ThreadPoolExecutor(2) as pool:
            def connect(rank):
                return GlooCommunicator(store, rank, 2, timeout=10)

            for group, comm in zip(groups, pool.map(connect, range(2))):
                self.addCleanup(comm.close)
                group._gloo_comm = comm
                group._backend_kind = "gloo"

            def reduce(tensor, op, group):
                reduced = group._gloo_comm.all_reduce_var(tensor, op)
                # The two ranks have identical unit gradients. Keep the original
                # holder for these eager Gloo results, which have no graph producer.
                return reduced if tuple(tensor.shape) == (32,) else tensor

            def construct(rank):
                return DistributedDataParallel(_OneWeight(), process_group=groups[rank])

            def sync(model):
                ddp._sync_optimizer_gradients([(model.module.weight, jt.ones(1))])

            with patch.object(distributed, "all_reduce", reduce):
                first = list(pool.map(construct, range(2)))
                second = list(pool.map(construct, range(2)))
                for pair in (first, second):
                    list(pool.map(sync, pair))

                def crossed(rank):
                    for pair in ((first, second) if rank == 0 else (second, first)):
                        sync(pair[rank])

                def asymmetric(rank):
                    with (first if rank == 0 else second)[rank].no_sync():
                        sync(first[rank])
                        sync(second[rank])

                for step in (crossed, asymmetric):
                    with self.subTest(step=step.__name__):
                        futures = [pool.submit(step, rank) for rank in range(2)]
                        for future in futures:
                            with self.assertRaisesRegex(jt.JittorError, "ranks have different"):
                                future.result(timeout=15)

    def test_first_step_rank_disagreement_is_not_cached(self):
        def disagree(tensor, op):
            if diverged:
                # Nonzero variance in the first metadata word.
                return tensor + jt.array([0.] * 16 + [1.] + [0.] * 15)
            return tensor

        diverged = False
        with _native_dist(2, all_reduce=disagree) as (_, calls):
            model = DistributedDataParallel(_OneWeight())
            diverged = True
            with self.assertRaisesRegex(jt.JittorError, "ranks have different"):
                ddp._sync_optimizer_gradients([(model.module.weight, jt.ones(1))])
            self.assertIsNone(model._jittor_ddp_state.verified_step_signature)
            self.assertEqual(calls["all_reduce"], [((32,), "mean")] * 2)

    def test_cached_step_rejects_module_changes_before_any_reduction(self):
        mutations = {
            "added": lambda m: setattr(m, "extra", jt.ones(1)),
            "removed": lambda m: delattr(m, "second"),
            "replaced": lambda m: setattr(m, "second", jt.ones(1)),
            "shape": lambda m: m.second.assign(jt.ones(2)),
            "dtype": lambda m: m.second.assign(jt.ones(1, dtype="float64")),
            "requires_grad": lambda m: m.second.stop_grad(),
            "buffer": lambda m: m.register_buffer("running", jt.ones(2)),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name), _native_dist(2) as (_, calls):
                model = DistributedDataParallel(_TwoWeights())
                entries = [(p, jt.ones_like(p)) for p in model.parameters()]
                ddp._sync_optimizer_gradients(entries)
                calls["all_reduce"].clear()
                mutate(model.module)
                with self.assertRaisesRegex(jt.JittorError, "parameters or buffers changed"):
                    ddp._sync_optimizer_gradients(entries)
                self.assertEqual(calls["all_reduce"], [])

    def test_cached_step_rejects_changed_local_device(self):
        with _native_dist(2) as (_, calls):
            model = DistributedDataParallel(_OneWeight())
            entries = [(model.module.weight, jt.ones(1))]
            ddp._sync_optimizer_gradients(entries)
            calls["all_reduce"].clear()
            backend, ordinal = model._jittor_ddp_state.placement
            with patch.object(ddp, "_value_placement", return_value=(backend, ordinal + 1)):
                with self.assertRaisesRegex(jt.JittorError, "parameters or buffers changed"):
                    ddp._sync_optimizer_gradients(entries)
            self.assertEqual(calls["all_reduce"], [])

    def test_cached_step_rejects_optimizer_coverage_changes(self):
        with _native_dist(2) as (_, calls):
            model = DistributedDataParallel(_TwoWeights())
            entries = [(p, jt.ones_like(p)) for p in model.parameters()]
            ddp._sync_optimizer_gradients(entries)
            calls["all_reduce"].clear()
            for invalid, message in ((entries[:1], "missing from the optimizer"),
                                     (entries + entries[:1], "more than once")):
                with self.assertRaisesRegex(jt.JittorError, message):
                    ddp._sync_optimizer_gradients(invalid)
                self.assertEqual(calls["all_reduce"], [])
            # A local error must not reintroduce a first-step collective on retry.
            ddp._sync_optimizer_gradients(entries[::-1])
            self.assertEqual(calls["all_reduce"], [((1,), "mean")] * 2)

    def test_optimizer_duplicate_parameter_is_rejected_before_reduction(self):
        with _native_dist(2) as (_group, calls):
            model = DistributedDataParallel(_OneWeight())
            parameter = model.module.weight
            optimizer = jt.optim.SGD([parameter, parameter], lr=0.1)
            with self.assertRaisesRegex(RuntimeError, "more than once"):
                optimizer.backward(model(jt.array([1.0])).sum())
            self.assertEqual(
                len([item for item in calls["all_reduce"] if item[0] == (1,)]), 0
            )

    def test_unused_trainable_parameter_reduces_zero_gradient(self):
        with _native_dist(2) as (_group, calls):
            model = DistributedDataParallel(_UnusedWeight())
            optimizer = jt.optim.SGD(model.parameters(), lr=0.1)
            optimizer.backward(model(jt.array([2.0])).sum())
            gradients = [gradient.numpy().tolist()
                         for gradient in optimizer.param_groups[0]["grads"]]
            self.assertEqual(gradients, [[2.0], [0.0]])
            self.assertEqual(
                len([item for item in calls["all_reduce"] if item[0] == (1,)]), 2,
                "all trainable parameters, including unused leaves, keep the same "
                "collective sequence on every rank",
            )

    def test_zero_grad_discards_unsynced_local_accumulation(self):
        with _native_dist(2) as (_group, calls):
            model = DistributedDataParallel(_OneWeight())
            optimizer = jt.optim.SGD(model.parameters(), lr=0.1)
            with model.no_sync():
                optimizer.backward(model(jt.array([1.0])).sum())
            optimizer.zero_grad()
            before = model.module.weight.numpy().copy()
            optimizer.step()
            self.assertEqual(model.module.weight.numpy(), before)
            self.assertEqual(
                len([item for item in calls["all_reduce"] if item[0] == (1,)]), 0
            )

    def test_missing_optimizer_parameter_is_rejected(self):
        with _native_dist(2):
            model = DistributedDataParallel(_TwoWeights())
            optimizer = jt.optim.SGD([model.module.weight], lr=0.1)
            with self.assertRaisesRegex(RuntimeError, "missing from the optimizer"):
                optimizer.backward(model(jt.array([1.0])).sum())


    def test_communicator_aliases_share_wrapper_registry(self):
        from jittor.distributed.gloo import GlooCommunicator
        from jittor.distributed import process_group as pg_mod
        from jittor.distributed.store import Store

        store = Store(timeout=10)
        groups = [pg_mod.ProcessGroup([0, 1], "gloo-alias") for _ in range(2)]
        with jt.flag_scope(use_cuda=0), _native_dist(2), ThreadPoolExecutor(2) as pool:
            def connect(rank):
                return GlooCommunicator(store, rank, 2, timeout=10)

            for group, comm in zip(groups, pool.map(connect, range(2))):
                self.addCleanup(comm.close)
                group._gloo_comm = comm
                group._backend_kind = "gloo"

            aliases = [copy.copy(group) for group in groups]

            def reduce(tensor, op, group):
                reduced = group._gloo_comm.all_reduce_var(tensor, op)
                return reduced if tuple(tensor.shape) == (32,) else tensor

            def sync(model):
                ddp._sync_optimizer_gradients([(model.module.weight, jt.ones(1))])

            with patch.object(distributed, "all_reduce", reduce):
                first = list(pool.map(
                    lambda r: DistributedDataParallel(_OneWeight(), process_group=groups[r]),
                    range(2),
                ))
                second = list(pool.map(
                    lambda r: DistributedDataParallel(_OneWeight(), process_group=aliases[r]),
                    range(2),
                ))
                for rank in range(2):
                    self.assertIs(first[rank]._jittor_ddp_state.group_wrappers,
                                  second[rank]._jittor_ddp_state.group_wrappers)
                    self.assertEqual(second[rank]._jittor_ddp_state.group_wrappers.count, 2)
                for pair in (first, second):
                    list(pool.map(sync, pair))

                def crossed(rank):
                    for pair in ((first, second) if rank == 0 else (second, first)):
                        sync(pair[rank])

                def asymmetric(rank):
                    with (first if rank == 0 else second)[rank].no_sync():
                        sync(first[rank])
                        sync(second[rank])

                for step in (crossed, asymmetric):
                    with self.subTest(step=step.__name__):
                        futures = [pool.submit(step, rank) for rank in range(2)]
                        for future in futures:
                            with self.assertRaisesRegex(jt.JittorError, "ranks have different"):
                                future.result(timeout=15)

        # WORLD views and shallow-copied backend-handle groups share registries
        # and are released on destroy_process_group.
        saved_state = dict(pg_mod._STATE)
        saved_pg_map = dict(pg_mod._STATE["pg_map"])
        saved_comm_state = dict(pg_mod._STATE["comm_state"])
        saved_backend = pg_mod._WORLD._backend_kind
        saved_gloo = pg_mod._WORLD._gloo_comm
        try:
            pg_mod._STATE["initialized"] = True
            pg_mod._STATE["destroyed"] = False
            pg_mod._STATE["world_size"] = 2
            pg_mod._STATE["comm_state"].clear()
            pg_mod._WORLD._backend_kind = "mpi"
            pg_mod._WORLD._gloo_comm = None
            with _native_dist(2):
                world_alias = pg_mod.ProcessGroup(name="world-alias")
                world_alias._backend_kind = "mpi"
                w1 = DistributedDataParallel(_OneWeight(), process_group=pg_mod._WORLD)
                ddp._sync_optimizer_gradients([(w1.module.weight, jt.ones(1))])
                self.assertIsNotNone(w1._jittor_ddp_state.verified_step_signature)
                w2 = DistributedDataParallel(_OneWeight(), process_group=world_alias)
                self.assertIs(w1._jittor_ddp_state.group_wrappers,
                              w2._jittor_ddp_state.group_wrappers)
                self.assertIsNone(w1._jittor_ddp_state.verified_step_signature)

                sub = pg_mod.ProcessGroup([0, 1], "mpi-sub")
                sub._backend_kind = "mpi"
                sub._backend_handle = 99
                sub_alias = copy.copy(sub)
                s1 = DistributedDataParallel(_OneWeight(), process_group=sub)
                s2 = DistributedDataParallel(_OneWeight(), process_group=sub_alias)
                self.assertIs(s1._jittor_ddp_state.group_wrappers,
                              s2._jittor_ddp_state.group_wrappers)
                self.assertIn(("mpi", 99), pg_mod._STATE["comm_state"])
                pg_mod.destroy_process_group(sub)
                self.assertNotIn(("mpi", 99), pg_mod._STATE["comm_state"])
                self.assertIn(("mpi", 0), pg_mod._STATE["comm_state"])
                pg_mod.destroy_process_group()
                self.assertEqual(pg_mod._STATE["comm_state"], {})
        finally:
            pg_mod._STATE.clear()
            pg_mod._STATE.update(saved_state)
            pg_mod._STATE["pg_map"] = saved_pg_map
            pg_mod._STATE["comm_state"] = saved_comm_state
            pg_mod._WORLD._backend_kind = saved_backend
            pg_mod._WORLD._gloo_comm = saved_gloo

    def test_asymmetric_gc_preserves_sequential_wrapper_ordinals(self):
        from jittor.distributed.gloo import GlooCommunicator
        from jittor.distributed import process_group as pg_mod
        from jittor.distributed.store import Store

        store = Store(timeout=10)
        groups = [pg_mod.ProcessGroup([0, 1], "gloo-gc") for _ in range(2)]
        with jt.flag_scope(use_cuda=0), _native_dist(2), ThreadPoolExecutor(2) as pool:
            def connect(rank):
                return GlooCommunicator(store, rank, 2, timeout=10)

            for group, comm in zip(groups, pool.map(connect, range(2))):
                self.addCleanup(comm.close)
                group._gloo_comm = comm
                group._backend_kind = "gloo"

            def reduce(tensor, op, group):
                reduced = group._gloo_comm.all_reduce_var(tensor, op)
                return reduced if tuple(tensor.shape) == (32,) else tensor

            class _BufferOnly(nn.Module):
                def __init__(self):
                    self.register_buffer("running", jt.array([5.0], dtype="float32"),
                                         persistent=False)

                def execute(self, x):
                    return x + self.running

            def construct_first(rank):
                return DistributedDataParallel(_BufferOnly(), process_group=groups[rank])

            def construct_second(rank):
                return DistributedDataParallel(_OneWeight(), process_group=groups[rank])

            def sync(model):
                ddp._sync_optimizer_gradients([(model.module.weight, jt.ones(1))])

            with patch.object(distributed, "all_reduce", reduce):
                first = list(pool.map(construct_first, range(2)))
                self.assertEqual([m._jittor_ddp_state.wrapper_index for m in first], [1, 1])
                # Drop rank 0 wrapper and collect only rank 0; keep rank 1 alive
                # until replacement construction to mirror asymmetric GC timing.
                first_ref = weakref.ref(first[0])
                state_ref = weakref.ref(first[0]._jittor_ddp_state)
                first[0] = None
                gc.collect()
                self.assertIsNone(first_ref())
                self.assertIsNone(state_ref())
                second = list(pool.map(construct_second, range(2)))
                self.assertEqual([m._jittor_ddp_state.wrapper_index for m in second], [2, 2])
                list(pool.map(sync, second))


    def test_singleton_subgroup_destroy_preserves_world_registry(self):
        from jittor.distributed import process_group as pg_mod

        saved_state = dict(pg_mod._STATE)
        saved_pg_map = dict(pg_mod._STATE["pg_map"])
        saved_comm_state = dict(pg_mod._STATE["comm_state"])
        saved_backend = pg_mod._WORLD._backend_kind
        saved_gloo = pg_mod._WORLD._gloo_comm
        try:
            pg_mod._STATE["initialized"] = True
            pg_mod._STATE["destroyed"] = False
            pg_mod._STATE["world_size"] = 2
            pg_mod._STATE["comm_state"].clear()
            pg_mod._WORLD._backend_kind = "mpi"
            pg_mod._WORLD._gloo_comm = None
            with _native_dist(2):
                w1 = DistributedDataParallel(_OneWeight(), process_group=pg_mod._WORLD)
                ddp._sync_optimizer_gradients([(w1.module.weight, jt.ones(1))])
                self.assertIsNotNone(w1._jittor_ddp_state.verified_step_signature)
                self.assertIn(("mpi", 0), pg_mod._STATE["comm_state"])

                # Creating and destroying a singleton subgroup (handle == 0) must
                # never evict WORLD's communicator registry.
                singleton = pg_mod.ProcessGroup([0], "singleton")
                singleton._backend_kind = "mpi"
                singleton._backend_handle = 0
                pg_mod.destroy_process_group(singleton)
                self.assertIn(("mpi", 0), pg_mod._STATE["comm_state"])

                w2 = DistributedDataParallel(_OneWeight(), process_group=pg_mod._WORLD)
                self.assertIs(w1._jittor_ddp_state.group_wrappers,
                              w2._jittor_ddp_state.group_wrappers)
                self.assertEqual(w2._jittor_ddp_state.group_wrappers.count, 2)
                self.assertIsNone(w1._jittor_ddp_state.verified_step_signature)
        finally:
            pg_mod._STATE.clear()
            pg_mod._STATE.update(saved_state)
            pg_mod._STATE["pg_map"] = saved_pg_map
            pg_mod._STATE["comm_state"] = saved_comm_state
            pg_mod._WORLD._backend_kind = saved_backend
            pg_mod._WORLD._gloo_comm = saved_gloo

    def test_custom_proxy_and_unbound_gloo_communicator_resolution(self):
        from jittor.distributed.gloo import GlooCommunicator
        from jittor.distributed import process_group as pg_mod
        from jittor.distributed.store import Store

        class _ProxyGroup:
            def __init__(self, target):
                self.target = target
                self.ranks = [0, 1]

            def size(self):
                return 2

        # Unbound Gloo ProcessGroup and foreign non-Jittor groups must not cache.
        unbound = pg_mod.ProcessGroup(name="unbound-gloo")
        unbound._backend_kind = "gloo"
        unbound._gloo_comm = None
        self.assertFalse(ddp._group_wrappers(unbound).cacheable)
        self.assertFalse(ddp._group_wrappers(_Group(2)).cacheable)

        # Shallow-copied proxies delegating to the same Gloo communicator resolve
        # to that communicator's registry, invalidating exclusive caching and
        # rejecting crossed steps even for identical module shapes.
        store = Store(timeout=10)
        groups = [pg_mod.ProcessGroup([0, 1], "gloo-proxy") for _ in range(2)]
        with jt.flag_scope(use_cuda=0), _native_dist(2), ThreadPoolExecutor(2) as pool:
            def connect(rank):
                return GlooCommunicator(store, rank, 2, timeout=10)

            for group, comm in zip(groups, pool.map(connect, range(2))):
                self.addCleanup(comm.close)
                group._gloo_comm = comm
                group._backend_kind = "gloo"

            proxies_a = [_ProxyGroup(g) for g in groups]
            proxies_b = [copy.copy(p) for p in proxies_a]

            def reduce(tensor, op, group):
                reduced = group.target._gloo_comm.all_reduce_var(tensor, op)
                return reduced + 0.0

            def sync(model):
                p = model.parameters()[0]
                ddp._sync_optimizer_gradients([(p, jt.ones(1))])

            with patch.object(distributed, "all_reduce", reduce):
                first = list(pool.map(
                    lambda r: DistributedDataParallel(_OneWeight(), process_group=proxies_a[r]),
                    range(2),
                ))
                second = list(pool.map(
                    lambda r: DistributedDataParallel(_OneWeight(), process_group=proxies_b[r]),
                    range(2),
                ))
                for r in range(2):
                    self.assertIs(first[r]._jittor_ddp_state.group_wrappers,
                                  second[r]._jittor_ddp_state.group_wrappers)
                    self.assertEqual(second[r]._jittor_ddp_state.group_wrappers.count, 2)
                for pair in (first, second):
                    list(pool.map(sync, pair))
                    for model in pair:
                        self.assertIsNone(model._jittor_ddp_state.verified_step_signature)

                def crossed(rank):
                    for pair in ((first, second) if rank == 0 else (second, first)):
                        sync(pair[rank])

                futures = [pool.submit(crossed, rank) for rank in range(2)]
                for future in futures:
                    with self.assertRaisesRegex(jt.JittorError, "ranks have different"):
                        future.result(timeout=15)

    def test_mixed_native_and_proxy_wrappers_reject_crossed_32elem_gradients(self):
        from jittor.distributed.gloo import GlooCommunicator
        from jittor.distributed import process_group as pg_mod
        from jittor.distributed.store import Store

        class _ProxyGroup:
            def __init__(self, target):
                self.target = target
                self.ranks = [0, 1]

            def size(self):
                return 2

        class _Vec32Weight(nn.Module):
            def __init__(self, name):
                setattr(self, name, jt.ones(32, dtype="float32"))

            def execute(self, x):
                return x

        for order in ("native_first", "proxy_first", "worker_native_first", "worker_proxy_first"):
            store = Store(timeout=10)
            groups = [pg_mod.ProcessGroup([0, 1], f"gloo-mixed-{order}") for _ in range(2)]
            with self.subTest(order=order), jt.flag_scope(use_cuda=0), \
                    _native_dist(2), ThreadPoolExecutor(2) as pool:
                def connect(rank):
                    return GlooCommunicator(store, rank, 2, timeout=10)

                for group, comm in zip(groups, pool.map(connect, range(2))):
                    self.addCleanup(comm.close)
                    group._gloo_comm = comm
                    group._backend_kind = "gloo"

                proxies = [_ProxyGroup(g) for g in groups]

                worker_pool = ThreadPoolExecutor(2) if order.startswith("worker_") else None
                if worker_pool is not None:
                    self.addCleanup(worker_pool.shutdown, True)

                def reduce(tensor, op, group):
                    if worker_pool is not None and hasattr(group, "target"):
                        reduced = worker_pool.submit(
                            group.target._gloo_comm.all_reduce_var, tensor, op
                        ).result()
                    else:
                        target = getattr(group, "target", group)
                        reduced = target._gloo_comm.all_reduce_var(tensor, op)
                    return reduced + 0.0

                def sync_vec(model, value):
                    p = model.parameters()[0]
                    grad = jt.full((32,), float(value), dtype="float32")
                    ddp._sync_optimizer_gradients([(p, grad)])
                    return grad.numpy().tolist()

                with patch.object(distributed, "all_reduce", reduce):
                    if order.endswith("native_first"):
                        native = list(pool.map(
                            lambda r: DistributedDataParallel(_Vec32Weight("w_native"), process_group=groups[r]),
                            range(2),
                        ))
                        # Warm native exclusive cache before proxy construction.
                        list(pool.map(lambda r: sync_vec(native[r], 512 + r), range(2)))
                        for r in range(2):
                            self.assertIsNotNone(native[r]._jittor_ddp_state.verified_step_signature)
                        proxy = list(pool.map(
                            lambda r: DistributedDataParallel(_Vec32Weight("w_proxy"), process_group=proxies[r]),
                            range(2),
                        ))
                    else:
                        proxy = list(pool.map(
                            lambda r: DistributedDataParallel(_Vec32Weight("w_proxy"), process_group=proxies[r]),
                            range(2),
                        ))
                        native = list(pool.map(
                            lambda r: DistributedDataParallel(_Vec32Weight("w_native"), process_group=groups[r]),
                            range(2),
                        ))

                    for r in range(2):
                        self.assertIs(native[r]._jittor_ddp_state.group_wrappers,
                                      proxy[r]._jittor_ddp_state.group_wrappers)
                        self.assertEqual(native[r]._jittor_ddp_state.group_wrappers.count, 2)
                        self.assertIsNone(native[r]._jittor_ddp_state.verified_step_signature)
                        self.assertIsNone(proxy[r]._jittor_ddp_state.verified_step_signature)

                    # Matching order must succeed cleanly with exact averages.
                    native_means = list(pool.map(lambda r: sync_vec(native[r], 512 + r), range(2)))
                    proxy_means = list(pool.map(lambda r: sync_vec(proxy[r], 768 + r), range(2)))
                    self.assertEqual(native_means, [[512.5] * 32, [512.5] * 32])
                    self.assertEqual(proxy_means, [[768.5] * 32, [768.5] * 32])

                    # Crossed order with 32-element float32 gradients must reject on both ranks.
                    def crossed(rank):
                        if rank == 0:
                            sync_vec(native[0], 512)
                            sync_vec(proxy[0], 768)
                        else:
                            sync_vec(proxy[1], 769)
                            sync_vec(native[1], 513)

                    futures = [pool.submit(crossed, rank) for rank in range(2)]
                    for future in futures:
                        with self.assertRaisesRegex(jt.JittorError, "ranks have different"):
                            future.result(timeout=15)

    def test_three_process_opaque_subgroup_preserves_world_protocol(self):
        import os
        import subprocess
        import tempfile
        from _helpers.child_process import PYTHON, child_env

        worker = """
import sys
from unittest.mock import patch
import jittor as jt
from jittor import nn, distributed
from jittor.distributed import process_group as pg_mod
from jittor.distributed.gloo import GlooCommunicator
from jittor.distributed.store import FileStore
from jittor.nn.parallel import DistributedDataParallel, distributed_data_parallel as ddp

jt.flags.use_cuda = 0
rank = int(sys.argv[1])
mode = sys.argv[2]
store_file = sys.argv[3]

store = FileStore(store_file, world_size=3, timeout=30)
world_comm = GlooCommunicator(store, rank=rank, world_size=3, prefix=f"world-{mode}", timeout=30)
world_pg = pg_mod.ProcessGroup([0, 1, 2], "world")
world_pg._backend_kind = "gloo"
world_pg._gloo_comm = world_comm

sub_comm = None
sub_proxy = None
if rank in (0, 1):
    if mode == "foreign_sub_first":
        class _ForeignProxy:
            ranks = [0, 1]
            def size(self): return 2
        sub_proxy = _ForeignProxy()
    else:
        sub_comm = GlooCommunicator(store, rank=rank, world_size=2, prefix=f"sub-{mode}", timeout=30)
        sub_pg = pg_mod.ProcessGroup([0, 1], "sub")
        sub_pg._backend_kind = "gloo"
        sub_pg._gloo_comm = sub_comm
        class _SubProxy:
            def __init__(self, target):
                self.target = target
                self.ranks = [0, 1]
            def size(self): return 2
        sub_proxy = _SubProxy(sub_pg)

class _ScalarModel(nn.Module):
    def __init__(self):
        self.weight = jt.array([1.0], dtype="float32")
    def execute(self, x):
        return self.weight * x

def reduce_fn(tensor, op="mean", group=None):
    target = getattr(group, "target", group)
    comm = getattr(target, "_gloo_comm", None)
    if comm is None:
        return tensor
    return comm.all_reduce_var(tensor, op) + 0.0

def broadcast_fn(tensor, src=0, group=None):
    target = getattr(group, "target", group)
    comm = getattr(target, "_gloo_comm", None)
    if comm is None:
        return tensor
    return comm.broadcast_var(tensor, root=0)

def sync_scalar(model, value):
    p = model.parameters()[0]
    g = jt.array([float(value)], dtype="float32")
    ddp._sync_optimizer_gradients([(p, g)])
    return float(g.numpy()[0])

try:
    with patch.object(distributed, "is_initialized", return_value=True), \
         patch.object(distributed, "get_world_size", return_value=3), \
         patch.object(distributed, "get_default_group", return_value=world_pg), \
         patch.object(distributed, "all_reduce", reduce_fn), \
         patch.object(distributed, "broadcast", broadcast_fn):
        if mode == "world_first":
            w_world = DistributedDataParallel(_ScalarModel(), process_group=world_pg)
            assert abs(sync_scalar(w_world, 512 + rank) - 513.0) < 1e-5
            assert w_world._jittor_ddp_state.verified_step_signature is not None
            if rank in (0, 1):
                w_sub = DistributedDataParallel(_ScalarModel(), process_group=sub_proxy)
                assert abs(sync_scalar(w_sub, 768 + rank) - 768.5) < 1e-5
            # All 3 ranks resume WORLD backward with matching exclusive-cache protocol.
            assert abs(sync_scalar(w_world, 512 + rank) - 513.0) < 1e-5
            assert w_world._jittor_ddp_state.verified_step_signature is not None
        else:
            if rank in (0, 1):
                w_sub = DistributedDataParallel(_ScalarModel(), process_group=sub_proxy)
                expected_sub = float(768 + rank) if mode == "foreign_sub_first" else 768.5
                assert abs(sync_scalar(w_sub, 768 + rank) - expected_sub) < 1e-5
            w_world = DistributedDataParallel(_ScalarModel(), process_group=world_pg)
            assert abs(sync_scalar(w_world, 512 + rank) - 513.0) < 1e-5
            assert w_world._jittor_ddp_state.verified_step_signature is not None
            assert abs(sync_scalar(w_world, 512 + rank) - 513.0) < 1e-5
finally:
    if sub_comm is not None:
        sub_comm.close()
    world_comm.close()
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            for mode in ("world_first", "sub_first", "foreign_sub_first"):
                with self.subTest(mode=mode):
                    store_file = os.path.join(tmpdir, f"store_{mode}")
                    procs = [
                        subprocess.Popen(
                            [PYTHON, "-c", worker, str(rank), mode, store_file],
                            env=child_env({"JT_USE_CUDA": "0"}),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                        )
                        for rank in range(3)
                    ]
                    outputs = []
                    for rank, proc in enumerate(procs):
                        out, err = proc.communicate(timeout=45)
                        outputs.append((rank, proc.returncode, out, err))
                    for rank, rc, out, err in outputs:
                        self.assertEqual(
                            rc, 0,
                            f"mode={mode} rank={rank} failed rc={rc}\nstdout={out}\nstderr={err}",
                        )

    def test_asymmetric_worker_thread_proxy_delegation_matches_native(self):
        import os
        import subprocess
        import tempfile
        from _helpers.child_process import PYTHON, child_env

        worker = """
from concurrent.futures import ThreadPoolExecutor
import sys
from unittest.mock import patch
import jittor as jt
from jittor import nn, distributed
from jittor.distributed import process_group as pg_mod
from jittor.distributed.gloo import GlooCommunicator
from jittor.distributed.store import FileStore
from jittor.nn.parallel import DistributedDataParallel, distributed_data_parallel as ddp

jt.flags.use_cuda = 0
rank = int(sys.argv[1])
store_file = sys.argv[2]

store = FileStore(store_file, world_size=2, timeout=30)
comm = GlooCommunicator(store, rank=rank, world_size=2, prefix="asym-worker", timeout=30)
pg = pg_mod.ProcessGroup([0, 1], "asym-worker")
pg._backend_kind = "gloo"
pg._gloo_comm = comm

class _WorkerProxy:
    def __init__(self, target):
        self.target = target
        self.ranks = [0, 1]
        self.pool = ThreadPoolExecutor(1)
    def size(self):
        return 2

class _Model(nn.Module):
    def __init__(self):
        self.weight = jt.ones(32, dtype="float32")
    def execute(self, x):
        return x

proxy = _WorkerProxy(pg) if rank == 1 else None
group_for_rank = proxy if rank == 1 else pg

def reduce_fn(tensor, op="mean", group=None):
    if isinstance(group, _WorkerProxy):
        # Delegate through a worker thread, stripping the jt.Var to raw numpy too.
        arr = tensor.numpy()
        out = group.pool.submit(group.target._gloo_comm.all_reduce_array, arr, op).result()
        return jt.array(out) + 0.0
    return group._gloo_comm.all_reduce_var(tensor, op) + 0.0

def broadcast_fn(tensor, src=0, group=None):
    if isinstance(group, _WorkerProxy):
        return group.pool.submit(group.target._gloo_comm.broadcast_var, tensor, 0).result()
    return group._gloo_comm.broadcast_var(tensor, root=0)

def sync_vec(model, value):
    p = model.parameters()[0]
    g = jt.full((32,), float(value), dtype="float32")
    ddp._sync_optimizer_gradients([(p, g)])
    return g.numpy().tolist()

try:
    with patch.object(distributed, "is_initialized", return_value=True), \
         patch.object(distributed, "get_world_size", return_value=2), \
         patch.object(distributed, "get_default_group", return_value=pg), \
         patch.object(distributed, "all_reduce", reduce_fn), \
         patch.object(distributed, "broadcast", broadcast_fn):
        # Rank 0 uses native pg on main thread; rank 1 uses a worker-thread proxy
        # stripping jt.Var to numpy. Both must resolve to comm and stay in sync.
        model = DistributedDataParallel(_Model(), process_group=group_for_rank)
        for step in range(3):
            mean = sync_vec(model, 512 + step * 10 + rank)
            expected = 512.5 + step * 10
            assert all(abs(x - expected) < 1e-5 for x in mean), (rank, step, mean[0], expected)
            assert model._jittor_ddp_state.verified_step_signature is not None
finally:
    if proxy is not None:
        proxy.pool.shutdown(wait=True)
    comm.close()
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store_file = os.path.join(tmpdir, "store_asym_worker")
            procs = [
                subprocess.Popen(
                    [PYTHON, "-c", worker, str(rank), store_file],
                    env=child_env({"JT_USE_CUDA": "0"}),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for rank in range(2)
            ]
            for rank, proc in enumerate(procs):
                out, err = proc.communicate(timeout=45)
                self.assertEqual(
                    proc.returncode, 0,
                    f"asymmetric worker-thread rank={rank} failed rc={proc.returncode}\nstdout={out}\nstderr={err}",
                )

    def test_concurrent_identical_raw_numpy_probes_preserve_communicator_ownership(self):
        import os
        import subprocess
        import tempfile
        from _helpers.child_process import PYTHON, child_env

        worker = """
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
from unittest.mock import patch
import jittor as jt
from jittor import nn, distributed
from jittor.distributed import process_group as pg_mod
from jittor.distributed.gloo import GlooCommunicator
from jittor.distributed.store import FileStore
from jittor.nn.parallel import DistributedDataParallel, distributed_data_parallel as ddp

jt.flags.use_cuda = 0
rank = int(sys.argv[1])
store_file = sys.argv[2]

store = FileStore(store_file, world_size=2, timeout=30)
comm_a = GlooCommunicator(store, rank=rank, world_size=2, prefix="conc-a", timeout=30)
comm_b = GlooCommunicator(store, rank=rank, world_size=2, prefix="conc-b", timeout=30)
pg_a = pg_mod.ProcessGroup([0, 1], "conc-a")
pg_a._backend_kind = "gloo"
pg_a._gloo_comm = comm_a
pg_b = pg_mod.ProcessGroup([0, 1], "conc-b")
pg_b._backend_kind = "gloo"
pg_b._gloo_comm = comm_b

class _RawNumpyWorkerProxy:
    def __init__(self, target, barrier):
        self.target = target
        self.ranks = [0, 1]
        self.barrier = barrier
        self.pool = ThreadPoolExecutor(1)
    def size(self):
        return 2

class _IdenticalModel(nn.Module):
    def __init__(self):
        self.weight = jt.ones(32, dtype="float32")
    def execute(self, x):
        return x

def sync_vec(model, value):
    p = model.parameters()[0]
    g = jt.full((32,), float(value), dtype="float32")
    ddp._sync_optimizer_gradients([(p, g)])
    return g.numpy().tolist()

barrier = threading.Barrier(2, timeout=15)
proxy_a = _RawNumpyWorkerProxy(pg_a, barrier)
proxy_b = _RawNumpyWorkerProxy(pg_b, barrier)
sync_probes = [False]

def reduce_fn(tensor, op="mean", group=None):
    if isinstance(group, _RawNumpyWorkerProxy):
        arr = tensor.numpy()
        def run_worker():
            if sync_probes[0]:
                # Hold both identical-metadata probes open concurrently before either reduces.
                group.barrier.wait()
            return group.target._gloo_comm.all_reduce_array(arr, op)
        out = group.pool.submit(run_worker).result()
        return jt.array(out) + 0.0
    return group._gloo_comm.all_reduce_var(tensor, op) + 0.0

def broadcast_fn(tensor, src=0, group=None):
    if isinstance(group, _RawNumpyWorkerProxy):
        return group.pool.submit(group.target._gloo_comm.broadcast_var, tensor, 0).result()
    return group._gloo_comm.broadcast_var(tensor, root=0)

try:
    with patch.object(distributed, "is_initialized", return_value=True), \
         patch.object(distributed, "get_world_size", return_value=2), \
         patch.object(distributed, "get_default_group", return_value=pg_a), \
         patch.object(distributed, "all_reduce", reduce_fn), \
         patch.object(distributed, "broadcast", broadcast_fn):
        # Warm a native wrapper on comm_a so its exclusive cache is populated.
        native_a = DistributedDataParallel(_IdenticalModel(), process_group=pg_a)
        mean = sync_vec(native_a, 512 + rank)
        assert all(abs(x - 512.5) < 1e-5 for x in mean)
        assert native_a._jittor_ddp_state.verified_step_signature is not None

        # Concurrently construct TWO identical-metadata models on independent
        # communicators (comm_a and comm_b) via raw-NumPy worker-thread proxies,
        # synchronizing via barrier so BOTH probes are active simultaneously.
        sync_probes[0] = True
        with ThreadPoolExecutor(2) as ctor_pool:
            fut_a = ctor_pool.submit(DistributedDataParallel, _IdenticalModel(), process_group=proxy_a)
            fut_b = ctor_pool.submit(DistributedDataParallel, _IdenticalModel(), process_group=proxy_b)
            wrapped_a = fut_a.result(timeout=20)
            wrapped_b = fut_b.result(timeout=20)
        sync_probes[0] = False

        # wrapped_a MUST resolve to comm_a (sharing native_a's registry, count=2,
        # invalidating native_a's exclusive cache); wrapped_b MUST resolve to comm_b (count=1).
        assert wrapped_a._jittor_ddp_state.group_wrappers is native_a._jittor_ddp_state.group_wrappers
        assert native_a._jittor_ddp_state.group_wrappers.count == 2
        assert native_a._jittor_ddp_state.verified_step_signature is None
        assert wrapped_b._jittor_ddp_state.group_wrappers is not native_a._jittor_ddp_state.group_wrappers
        assert wrapped_b._jittor_ddp_state.group_wrappers.count == 1

        # Matching order succeeds on comm_a and comm_b.
        assert all(abs(x - 512.5) < 1e-5 for x in sync_vec(native_a, 512 + rank))
        assert all(abs(x - 768.5) < 1e-5 for x in sync_vec(wrapped_a, 768 + rank))
        assert all(abs(x - 900.5) < 1e-5 for x in sync_vec(wrapped_b, 900 + rank))
        assert wrapped_b._jittor_ddp_state.verified_step_signature is not None

        # Crossed 32-element gradients between native_a and wrapped_a MUST reject on BOTH ranks.
        raised = False
        try:
            if rank == 0:
                sync_vec(native_a, 512)
                sync_vec(wrapped_a, 768)
            else:
                sync_vec(wrapped_a, 769)
                sync_vec(native_a, 513)
        except getattr(jt, "JittorError", RuntimeError) as exc:
            assert "ranks have different" in str(exc), str(exc)
            raised = True
        assert raised, f"rank={rank} did not reject crossed 32-element gradients"
finally:
    proxy_a.pool.shutdown(wait=True)
    proxy_b.pool.shutdown(wait=True)
    comm_a.close()
    comm_b.close()
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store_file = os.path.join(tmpdir, "store_conc_raw")
            procs = [
                subprocess.Popen(
                    [PYTHON, "-c", worker, str(rank), store_file],
                    env=child_env({"JT_USE_CUDA": "0"}),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for rank in range(2)
            ]
            for rank, proc in enumerate(procs):
                out, err = proc.communicate(timeout=45)
                self.assertEqual(
                    proc.returncode, 0,
                    f"concurrent raw-numpy probe rank={rank} failed rc={proc.returncode}\nstdout={out}\nstderr={err}",
                )

if __name__ == "__main__":
    unittest.main()
