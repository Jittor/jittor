"""HCCL bucket scheduling with fake ranks and the real Torch frontend."""
from types import SimpleNamespace

import jittor as jt
import torch
from jittor.compat.torch.installers.tensor import distributed as dist_mod


def test_hccl_rank0_schedule_broadcast_reconciles_differing_local_bucket_caps():
    """Regression (P0): rank 0 must broadcast the complete bucket schedule
    (parameter order + exact bucket lengths) so ranks with different local
    bucket_cap_bytes / first_bucket_bytes execute identical collectives."""

    # Build 6 synthetic gradient tensors totaling ~10 MB (> 1 MB, < 25 MB):
    # - Rank 0 (bucket_cap_bytes=4 MB, first_bucket_bytes=2 MB) produces multiple buckets.
    # - Rank 1 (bucket_cap_bytes=25 MB, first_bucket_bytes=25 MB) would locally produce 1 bucket.
    shapes = [(512, 512), (512, 512), (1024, 512), (1024, 512), (512, 512), (512, 512)]
    grads_r0 = [jt.zeros(s, dtype="float32") for s in shapes]
    grads_r1 = [jt.zeros(s, dtype="float32") for s in shapes]
    state_r0 = SimpleNamespace(process_group=None, bucket_cap_bytes=4 << 20, first_bucket_bytes=2 << 20)
    state_r1 = SimpleNamespace(process_group=None, bucket_cap_bytes=25 << 20, first_bucket_bytes=25 << 20)
    pending_r0 = [(i, g, state_r0) for i, g in enumerate(grads_r0)]
    pending_r1 = [(i, g, state_r1) for i, g in enumerate(grads_r1)]

    # Verify rank 0 and rank 1 WOULD disagree locally without schedule broadcast.
    sched_r0_local = dist_mod._build_hccl_bucket_schedule(
        list(reversed(pending_r0)), 4 << 20, 2 << 20, 256
    )
    sched_r1_local = dist_mod._build_hccl_bucket_schedule(
        pending_r1, 25 << 20, 25 << 20, 256
    )
    assert sched_r0_local[1] != sched_r1_local[1], (sched_r0_local, sched_r1_local)

    # Simulate rank 0 broadcasting its encoded schedule to rank 1 via hccl_broadcast.
    broadcast_buf = {}
    recorded_fast_calls = []

    class _FakeHcclOps:
        def __init__(self, rank):
            self.rank = rank

        def hccl_broadcast(self, var, root, group_id):
            arr = var.numpy().reshape(-1).copy()
            if self.rank == root:
                broadcast_buf["payload"] = arr
            return jt.array(broadcast_buf["payload"], dtype="int64")

    class _FakeCollectives:
        @staticmethod
        def _raw_collective_ops(jt_mod, is_hccl=False):
            assert is_hccl is True
            return (None, jt.Var, None, None, None, None, object(), None, None)

    class _FakeHcclLib:
        def __init__(self, rank):
            self.rank = rank

        def hccl_ddp_all_reduce_buckets(self, flat_grads, bucket_sizes, inv_world, group_id):
            recorded_fast_calls.append((self.rank, len(flat_grads), tuple(bucket_sizes)))
            return True

    orig_get_lib = jt.compile_extern.get_library
    try:
        for rank, pending in ((0, pending_r0), (1, pending_r1)):
            jt.compile_extern.get_library = lambda name, r=rank: _FakeHcclLib(r) if name == "hccl" else orig_get_lib(name)
            owner = SimpleNamespace(jt=jt, _collectives=_FakeCollectives)
            dist_mod._ddp_all_reduce_hccl_bucketed(owner, pending, _FakeHcclOps(rank), world_size=2)
    finally:
        jt.compile_extern.get_library = orig_get_lib

    assert state_r0.hccl_bucket_schedule == state_r1.hccl_bucket_schedule
    assert state_r0.hccl_bucket_param_order == state_r1.hccl_bucket_param_order
    assert len(recorded_fast_calls) == 2
    assert recorded_fast_calls[0][1:] == recorded_fast_calls[1][1:]
    assert recorded_fast_calls[0][2] == sched_r0_local[1]


def test_hccl_multi_ddp_instances_preserve_all_gradients():
    """Regression (P0): multiple DDP instances in the same backward pass each
    number _jittor_ddp_order starting at 0; bucketing must preserve and reduce
    every gradient from both instances without dropping or duplicating any."""

    ga0 = jt.ones((8, 8), dtype="float32") * 1.0
    ga1 = jt.ones((8, 8), dtype="float32") * 2.0
    gb0 = jt.ones((8, 8), dtype="float32") * 3.0
    gb1 = jt.ones((8, 8), dtype="float32") * 4.0
    # Verify real DDP construction assigns strictly monotonic rank-stable ordinals.
    m1 = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(4, 4))
    m2 = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(4, 4))
    assert m1._jittor_ddp_state.instance_ordinal < m2._jittor_ddp_state.instance_ordinal

    # Simulate rank 0 and rank 1 with REVERSED leaf enumeration order.
    r0_a = SimpleNamespace(instance_ordinal=0, process_group=None, bucket_cap_bytes=4 << 20, first_bucket_bytes=2 << 20)
    r0_b = SimpleNamespace(instance_ordinal=1, process_group=None, bucket_cap_bytes=4 << 20, first_bucket_bytes=2 << 20)
    r1_a = SimpleNamespace(instance_ordinal=0, process_group=None, bucket_cap_bytes=4 << 20, first_bucket_bytes=2 << 20)
    r1_b = SimpleNamespace(instance_ordinal=1, process_group=None, bucket_cap_bytes=4 << 20, first_bucket_bytes=2 << 20)

    r0_pending = [
        (0, ga0, r0_a),
        (0, gb0, r0_b),
        (1, ga1, r0_a),
        (1, gb1, r0_b),
    ]
    # Rank 1 enumerates model B before model A and param 1 before param 0.
    r1_pending = [
        (1, gb1, r1_b),
        (0, gb0, r1_b),
        (1, ga1, r1_a),
        (0, ga0, r1_a),
    ]
    labels = {id(ga0): "A0", id(ga1): "A1", id(gb0): "B0", id(gb1): "B1"}

    reduced_seq = []
    broadcast_calls = []

    class _FakeHcclOps:
        def hccl_broadcast(self, var, root, group_id):
            broadcast_calls.append(tuple(var.numpy().reshape(-1).tolist()))
            return var

    class _FakeCollectives:
        @staticmethod
        def _raw_collective_ops(jt_mod, is_hccl=False):
            assert is_hccl is True
            return (None, jt.Var, None, None, None, None, object(), None, None)

    class _FakeHcclLib:
        def hccl_ddp_all_reduce_buckets(self, flat_grads, bucket_sizes, inv_world, group_id):
            assert sum(bucket_sizes) == len(flat_grads)
            reduced_seq.append([labels.get(id(g), id(g)) for g in flat_grads])
            return True

    orig_get_lib = jt.compile_extern.get_library
    try:
        jt.compile_extern.get_library = lambda name: _FakeHcclLib() if name == "hccl" else orig_get_lib(name)
        owner = SimpleNamespace(jt=jt, _collectives=_FakeCollectives)

        dist_mod._ddp_all_reduce_hccl_bucketed(owner, r0_pending, _FakeHcclOps(), world_size=2)
        r0_seq = list(reduced_seq)
        assert len(r0_seq) == 2 and set(r0_seq[0]) == {"A0", "A1"} and set(r0_seq[1]) == {"B0", "B1"}, (
            f"rank 0 instance partitioning mismatch: {r0_seq}"
        )
        assert len(broadcast_calls) == 2

        reduced_seq.clear()
        broadcast_calls.clear()
        dist_mod._ddp_all_reduce_hccl_bucketed(owner, r1_pending, _FakeHcclOps(), world_size=2)
        r1_seq = list(reduced_seq)
        assert r1_seq == r0_seq, (
            f"cross-rank multi-DDP collective order diverged: r0={r0_seq}, r1={r1_seq}"
        )
        assert len(broadcast_calls) == 2

        # Also verify duplicate order keys with state=None preserve every gradient without collision.
        reduced_seq.clear()
        gn0 = jt.ones((4, 4), dtype="float32") * 5.0
        gn1 = jt.ones((4, 4), dtype="float32") * 6.0
        dist_mod._ddp_all_reduce_hccl_bucketed(
            owner, [(0, gn0, None), (0, gn1, None)], _FakeHcclOps(), world_size=2
        )
        assert reduced_seq == [[id(gn0), id(gn1)]]
    finally:
        jt.compile_extern.get_library = orig_get_lib
