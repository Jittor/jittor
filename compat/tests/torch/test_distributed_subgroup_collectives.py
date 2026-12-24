"""Subgroup collective routing and multi-rank NCCL tests for torch.distributed."""

import unittest
from unittest import mock

import numpy as np
import pytest

import jittor as jt
import torch
import torch.distributed as dist

from _helpers import capability as _test_capability
from jittor.compat.fsdp2 import common as fsdp2_common
from jittor.compat.torch.installers import distributed as dist_installer


_HAS_CUDA = _test_capability.check_accelerator("cuda", backend=jt).enabled


class _FakeSubgroup:
    def __init__(self, ranks, local_rank):
        self.ranks = tuple(ranks)
        self._local_rank = local_rank
        self.barrier_calls = 0

    def size(self):
        return len(self.ranks)

    def rank(self):
        return self._local_rank

    def barrier(self):
        self.barrier_calls += 1


class TestSubgroupCollectiveRouting(unittest.TestCase):
    def _registered_group(self, local_rank):
        # This four-rank routing fixture owns its WORLD and membership map.
        # A previous test may have legitimately destroyed the process WORLD.
        world = _FakeSubgroup(range(4), local_rank=3)
        group = _FakeSubgroup((2, 3), local_rank=local_rank)
        state = dist_installer.get_install_context(jt).state
        api = dict(state["distributed_api"], world_group=world,
                   pg_map={world: ("nccl",), group: ("nccl",)})
        patcher = mock.patch.dict(state, distributed_api=api)
        patcher.start()
        self.addCleanup(patcher.stop)
        return group

    def test_subgroup_collectives_dispatch_instead_of_refusing(self):
        group = self._registered_group(local_rank=1)
        with mock.patch.object(dist_installer, "_distributed_world_size", return_value=4), \
                mock.patch.object(dist_installer._process_group, "is_initialized", return_value=False), \
                mock.patch.object(dist_installer._process_group, "all_gather") as mock_ag, \
                mock.patch.object(dist_installer._process_group, "broadcast") as mock_bc:
            mock_ag.return_value = jt.array(np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32))
            mock_bc.return_value = jt.array(np.array([7.0, 8.0], dtype=np.float32))

            local = torch.tensor([30.0, 40.0], dtype=torch.float32)
            out_list = [torch.zeros(2, dtype=torch.float32), torch.zeros(2, dtype=torch.float32)]
            dist.all_gather(out_list, local, group=group)
            mock_ag.assert_called_once()
            np.testing.assert_allclose(out_list[0].numpy(), [10.0, 20.0])
            np.testing.assert_allclose(out_list[1].numpy(), [30.0, 40.0])

            out_flat = torch.zeros((2, 2), dtype=torch.float32)
            dist.all_gather_into_tensor(out_flat, local, group=group)
            np.testing.assert_allclose(out_flat.numpy(), [[10.0, 20.0], [30.0, 40.0]])

            bcast_buf = torch.zeros(2, dtype=torch.float32)
            dist.broadcast(bcast_buf, src=2, group=group)
            mock_bc.assert_called_once()
            self.assertEqual(mock_bc.call_args.kwargs["src"], 2)
            self.assertIs(mock_bc.call_args.kwargs["group"], group)
            np.testing.assert_allclose(bcast_buf.numpy(), [7.0, 8.0])

            # Barrier must use the subgroup's own barrier, never WORLD mpi_all_reduce.
            dist.barrier(group=group)
            self.assertEqual(group.barrier_calls, 1)

    def test_subgroup_object_collectives_translate_global_and_group_ranks(self):
        group = self._registered_group(local_rank=1)

        def fake_all_gather_obj(out_list, obj, g=None):
            self.assertIs(g, group)
            out_list[:] = [["from-rank2"], ["from-rank3"]]

        with mock.patch.object(dist_installer, "_distributed_world_size", return_value=4), \
                mock.patch.object(dist_installer, "_native_all_gather_object", side_effect=fake_all_gather_obj):
            payload = [None]
            dist.broadcast_object_list(payload, src=2, group=group)
            self.assertEqual(payload, ["from-rank2"])

            payload2 = [None]
            dist.broadcast_object_list(payload2, group_src=1, group=group)
            self.assertEqual(payload2, ["from-rank3"])

            gathered = [None, None]
            dist.gather_object(["from-rank3"], gathered, dst=3, group=group)
            self.assertEqual(gathered, [["from-rank2"], ["from-rank3"]])

    def test_non_member_rank_short_circuits_subgroup_collectives(self):
        group = self._registered_group(local_rank=-1)
        with mock.patch.object(dist_installer, "_distributed_world_size", return_value=4), \
                mock.patch.object(dist_installer._process_group, "all_gather") as mock_ag, \
                mock.patch.object(dist_installer._process_group, "broadcast") as mock_bc:
            t = torch.zeros(2, dtype=torch.float32)
            dist.all_gather([torch.zeros(2), torch.zeros(2)], t, group=group)
            dist.all_gather_into_tensor(torch.zeros(4), t, group=group)
            dist.broadcast(t, src=2, group=group)
            dist.barrier(group=group)
            objs = [None, None]
            dist.all_gather_object(objs, "x", group=group)
            dist.broadcast_object_list(["orig"], src=2, group=group)
            dist.gather_object("x", None, dst=2, group=group)
            mock_ag.assert_not_called()
            mock_bc.assert_not_called()
            self.assertEqual(group.barrier_calls, 0)


@pytest.mark.cuda
@unittest.skipUnless(
    _HAS_CUDA and int(jt.world_size) >= 2 and fsdp2_common._in_true_distributed(),
    "requires a multi-rank NCCL launch",
)
class TestSubgroupCollectivesMultiRank(unittest.TestCase):
    def test_nccl_subgroup_all_gather_broadcast_barrier_and_objects(self):
        rank = int(jt.rank)
        world = int(jt.world_size)
        if world >= 4:
            g0 = dist.new_group(ranks=[0, 1])
            g1 = dist.new_group(ranks=[2, 3])
            my_group = g0 if rank < 2 else g1
            my_ranks = (0, 1) if rank < 2 else (2, 3)
        else:
            my_group = dist.new_group(ranks=list(range(world)))
            my_ranks = tuple(range(world))

        with jt.flag_scope(use_cuda=1, backend_fallback="error"):
            local = torch.full((4,), float(rank + 1), device="cuda", dtype=torch.float32)
            out_list = [torch.empty_like(local) for _ in range(len(my_ranks))]
            dist.all_gather(out_list, local, group=my_group)
            for idx, member_rank in enumerate(my_ranks):
                np.testing.assert_allclose(
                    out_list[idx].cpu().numpy(),
                    np.full((4,), float(member_rank + 1), dtype=np.float32),
                )

            out_flat = torch.empty((len(my_ranks), 4), device="cuda", dtype=torch.float32)
            dist.all_gather_into_tensor(out_flat, local, group=my_group)
            for idx, member_rank in enumerate(my_ranks):
                np.testing.assert_allclose(
                    out_flat[idx].cpu().numpy(),
                    np.full((4,), float(member_rank + 1), dtype=np.float32),
                )

            bcast = torch.full((4,), float(rank + 100), device="cuda", dtype=torch.float32)
            dist.broadcast(bcast, src=my_ranks[0], group=my_group)
            np.testing.assert_allclose(
                bcast.cpu().numpy(),
                np.full((4,), float(my_ranks[0] + 100), dtype=np.float32),
            )

            dist.barrier(group=my_group)

            objs = [None] * len(my_ranks)
            dist.all_gather_object(objs, {"rank": rank}, group=my_group)
            self.assertEqual(objs, [{"rank": r} for r in my_ranks])

            bcast_obj = [f"leader-{rank}" if rank == my_ranks[0] else None]
            dist.broadcast_object_list(bcast_obj, src=my_ranks[0], group=my_group)
            self.assertEqual(bcast_obj, [f"leader-{my_ranks[0]}"])

            gathered = [None] * len(my_ranks) if rank == my_ranks[-1] else None
            dist.gather_object(rank * 10, gathered, dst=my_ranks[-1], group=my_group)
            if rank == my_ranks[-1]:
                self.assertEqual(gathered, [r * 10 for r in my_ranks])


if __name__ == "__main__":
    unittest.main()


def test_autograd_all_reduce_rejects_destroyed_nonmember_group():
    import torch.distributed as dist
    dist_nn = dist.nn

    class _FakeNonMemberGroup:
        def rank(self):
            return -1

    fake = _FakeNonMemberGroup()
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises((ValueError, RuntimeError)):
        dist_nn.all_reduce(x, group=fake)


def test_autograd_all_reduce_rejects_destroyed_implicit_world():
    from jittor.compat.torch.context import get_install_context

    world = get_install_context(jt).state["distributed_api"]["world_group"]
    prev_destroyed = getattr(world, "_compat_destroyed", False)
    world._compat_destroyed = True
    try:
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        with pytest.raises(RuntimeError, match="destroyed"):
            dist.nn.all_reduce(x)
        with pytest.raises(RuntimeError, match="destroyed"):
            dist.nn.all_reduce(x, group=dist.group.WORLD)
    finally:
        world._compat_destroyed = prev_destroyed
