"""Distributed owner identity and simulated group/collective routing."""
import ast
import inspect
import pickle
import textwrap
from types import MappingProxyType

import numpy as np
import pytest
import jittor as jt
from jittor.compat.torch.context import get_install_context
from jittor.compat.torch.tensor_state import compatibility_owner
from jittor.compat.torch.installers import distributed as owner


class Group:
    def __init__(self, ranks=(0, 1, 2, 3), name="world", rank=2):
        self.ranks = tuple(ranks)
        self.name = name
        self.global_rank = rank
        self.created = 0
        self.reductions = []

    def size(self):
        return len(self.ranks)

    def rank(self):
        return self.ranks.index(self.global_rank) if self.global_rank in self.ranks else -100

    def _get_backend_name(self):
        return "nccl"

    def _create_backend_communicator(self):
        self.created += 1

    def _all_reduce(self, tensor, operation):
        self.reductions.append((tensor, operation))
        return Tensor(tensor.values + 100)

    def broadcast(self, tensor, root):
        return tensor.mpi_broadcast(root)


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape
        self.roots = []

    def update(self, other):
        self.values = other.values.copy()
        self.shape = self.values.shape

    def reshape(self, shape):
        return Tensor(self.values.reshape(shape))

    def __getitem__(self, index):
        return Tensor(self.values[index])

    def mpi_broadcast(self, root):
        self.roots.append(root)
        return Tensor(self.values + root)


@pytest.fixture
def distributed_state(monkeypatch):
    context = get_install_context(jt)
    world = Group()
    state = {"initialized": False, "store": None}
    groups = {world: ("nccl",)}
    monkeypatch.setitem(context.state, "distributed_api", MappingProxyType({
        "state": state, "world_group": world, "pg_map": groups,
        "dist": compatibility_owner(jt).distributed,
    }))
    monkeypatch.setattr(owner, "_distributed_rank", lambda: 2)
    monkeypatch.setattr(owner, "_distributed_world_size", lambda: 4)
    monkeypatch.setattr(owner, "_native_distributed_active", lambda: False)
    return state, world, groups


def test_installer_and_bootstrap_bind_stable_implementations():
    for function in (owner._install_distributed, owner._bootstrap_native_distributed):
        node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        assert not [child for child in ast.walk(node) if child is not node and
                    isinstance(child, (ast.FunctionDef, ast.ClassDef, ast.Lambda))]
    dist = compatibility_owner(jt).distributed
    for name, implementation in (
        ("all_reduce", owner._all_reduce), ("all_gather", owner._all_gather),
        ("broadcast", owner._broadcast), ("get_rank", owner._get_rank),
        ("new_group", owner._new_group), ("init_process_group", owner._init_process_group),
        ("P2POp", owner.P2POp), ("Backend", owner.Backend),
    ):
        assert getattr(dist, name) is implementation
        assert pickle.loads(pickle.dumps(implementation)) is implementation
    assert dist.ProcessGroup is owner._JittorProcessGroup
    assert dist.distributed_c10d.Work is owner._JittorWork
    if dist.is_initialized():
        assert dist.distributed_c10d._get_default_group() is dist.group.WORLD
    else:
        assert dist.group.WORLD is None
        with pytest.raises(ValueError, match="Default process group has not been initialized"):
            dist.distributed_c10d._get_default_group()


@pytest.mark.parametrize("ranks, local_rank", [([0, 2], 1), ([0, 1], -1)])
def test_gloo_subgroup_registration_and_cleanup(distributed_state, monkeypatch, ranks, local_rank):
    from unittest.mock import Mock
    from jittor.distributed import gloo

    state, world, groups = distributed_state
    state["store"] = object()
    native = owner._process_group
    shared = native._get_state()
    monkeypatch.setitem(shared, "pg_map", {})
    monkeypatch.setitem(shared, "comm_state", {})
    monkeypatch.setattr(native, "get_rank", lambda: 2)
    monkeypatch.setenv("JT_RENDEZVOUS_TIMEOUT_S", "23")
    create = Mock()
    monkeypatch.setattr(gloo, "GlooCommunicator", create)

    monkeypatch.setattr(owner, "_GLOO_SUBGROUP_SEQ", 0)
    if local_rank < 0:
        # Public new_group returns a token, but subgroup enumeration keeps
        # a group object on every rank for ordered cleanup and rollback.
        token = owner._new_group(ranks, backend="gloo")
        assert token == owner._NON_GROUP_MEMBER
        assert groups == {world: ("nccl",)}
        assert shared["pg_map"] == {}
        assert owner._GLOO_SUBGROUP_SEQ == 1
        create.assert_not_called()
        group = owner._new_group(ranks, backend="gloo", _return_nonmember_token=False)
    else:
        group = owner._new_group(ranks, backend="gloo")
    assert group.rank() == local_rank
    assert groups[group] == shared["pg_map"][group] == ("gloo",)
    if local_rank >= 0:
        create.assert_called_once_with(
            state["store"], rank=local_rank, world_size=len(ranks),
            prefix="jittor/torch/gloo/subgroup/1", timeout=23.0,
        )
        assert group._gloo_comm is create.return_value
    else:
        create.assert_not_called()

    owner._destroy_process_group(group)
    assert groups == {world: ("nccl",)}
    assert shared["pg_map"] == {}
    if local_rank >= 0:
        create.return_value.close.assert_called_once_with()
        assert group._gloo_comm is None


def test_group_creation_and_rank_maps(distributed_state, monkeypatch):
    _, _, groups = distributed_state
    native = owner._process_group
    monkeypatch.setattr(native, "get_world_size", lambda: 4)
    monkeypatch.setattr(native, "ProcessGroup", Group)
    monkeypatch.setitem(native._STATE, "pg_map", {})
    group = owner._new_group([0, 2])
    assert group.ranks == (0, 2) and group.created == 1
    assert groups[group] == native._STATE["pg_map"][group] == ("nccl",)
    assert owner._get_rank(group) == 1
    assert owner._get_world_size(group) == 2
    assert owner._api_dist_get_global_rank(group, 1) == 2
    assert owner._api_dist_get_process_group_ranks(group) == [0, 2]
    with pytest.raises(ValueError, match="unique"):
        owner._new_group([2, 2])
    with pytest.raises(ValueError, match="outside WORLD"):
        owner._new_group([4])


@pytest.mark.parametrize("partition", [
    None, [], [[]], [[0, 1, 2, 2]], [[0, 1, 2, 4]], [[0], [2, 0]], [[1], [4]],
])
def test_bad_partition_never_opens_a_communicator(distributed_state, monkeypatch, partition):
    def unexpected(*args, **kwargs):
        pytest.fail("Partial registration before validating all ranks")
    monkeypatch.setattr(owner, "_new_group", unexpected)
    with pytest.raises(ValueError):
        owner._new_subgroups_by_enumeration(partition)


def test_partition_cleanup_and_nonmembership(distributed_state, monkeypatch):
    _, world, registry = distributed_state
    native = owner._process_group
    monkeypatch.setattr(native, "get_world_size", lambda: 4)
    monkeypatch.setattr(native, "ProcessGroup", Group)
    monkeypatch.setitem(native._STATE, "pg_map", {})
    current, groups = owner._new_subgroups_by_enumeration([[0], [1]])
    assert current is None and [g.ranks for g in groups] == [(0,), (1,)]
    for group in groups:
        owner._destroy_process_group(group)

    def fail_late(group):
        if group.ranks == (2, 3):
            raise RuntimeError("second communicator failed")
    monkeypatch.setattr(Group, "_create_backend_communicator", fail_late)
    with pytest.raises(RuntimeError, match="second communicator failed"):
        owner._new_subgroups_by_enumeration([[0, 1], [2, 3]])
    assert native._STATE["pg_map"] == {}
    assert registry == {world: ("nccl",)}
    world._compat_destroyed = True
    with pytest.raises(RuntimeError, match="destroyed"):
        owner._new_subgroups_by_enumeration([[0, 1, 2, 3]])


def test_nonmember_token_and_unregistered_group_are_distinct(distributed_state):
    _, _, groups = distributed_state
    token = compatibility_owner(jt).distributed.GroupMember.NON_GROUP_MEMBER
    tensor = Tensor([1, 2])
    assert owner._get_rank(token) == owner._get_world_size(token) == -1
    assert owner._all_reduce(tensor, group=token) is None
    np.testing.assert_array_equal(tensor.values, [1, 2])

    stale = Group()
    assert stale not in groups
    with pytest.raises(RuntimeError, match="not registered"):
        owner._all_reduce(tensor, group=stale)
    assert not stale.reductions

    # Even a non-member rank must reject a destroyed/unregistered subgroup.
    destroyed_nonmember = Group((0, 1), rank=3)
    assert destroyed_nonmember not in groups
    with pytest.raises(RuntimeError, match="not registered"):
        owner._all_reduce(tensor, group=destroyed_nonmember)
    assert not destroyed_nonmember.reductions


def test_collective_group_identity_reduction_and_work(distributed_state):
    _, group, groups = distributed_state
    tensor = Tensor([1, 2])
    work = owner._all_reduce(tensor, owner._ReduceOp.MAX, group, async_op=True)
    assert group.reductions == [(tensor, "max")]
    assert isinstance(work, owner._JittorWork)
    assert work.wait() is tensor
    np.testing.assert_array_equal(tensor.values, [101, 102])
    absent = Group((0, 1), rank=3)
    groups[absent] = ("nccl",)
    owner._all_reduce(tensor, group=absent)
    assert absent.reductions == []
    assert owner._autograd_all_reduce(tensor, group=absent) is tensor


def test_gather_and_broadcast_argument_routes(distributed_state, monkeypatch):
    _, group, _ = distributed_state
    source = Tensor([7, 8])
    calls = []
    def gather(tensor, group=None):
        calls.append((tensor, group))
        return Tensor(np.arange(8))
    monkeypatch.setattr(owner, "_native_all_gather_flat", gather)
    output = [Tensor([0, 0]) for _ in range(4)]
    owner._all_gather(output, source, group)
    for index, value in enumerate(output):
        np.testing.assert_array_equal(value.values, [2 * index, 2 * index + 1])
    combined = Tensor(np.zeros((4, 2)))
    owner._all_gather_into_tensor(combined, source, group)
    np.testing.assert_array_equal(combined.values, np.arange(8).reshape(4, 2))
    assert calls == [(source, group), (source, group)]
    owner._broadcast(source, src=3, group=group, group_src=1)
    assert source.roots == [1]
    with pytest.raises(ValueError, match="shorter"):
        owner._all_gather([], source, group)


def test_flat_gather_consumes_the_explicit_native_group(distributed_state, monkeypatch):
    _, group, _ = distributed_state
    source = Tensor([[1., 2.]])
    calls = []
    def gather(value, group=None):
        calls.append((value.shape, group))
        return value
    monkeypatch.setattr(owner._process_group, "all_gather", gather)
    result = owner._native_all_gather_flat(source, group=group)
    np.testing.assert_array_equal(result.values, [1., 2.])
    assert calls == [((2,), group)]


def test_init_destroy_store_and_backend_validation(distributed_state, monkeypatch):
    state, _, _ = distributed_state
    class Store:
        closed = 0
        def close(self):
            self.closed += 1
    store = Store()
    owner._init_process_group(backend="gloo", rank=0, world_size=1, store=store)
    assert state == {"initialized": True, "store": store}
    assert owner._api_c10d_get_default_store() is store
    owner._destroy_process_group()
    assert store.closed == 1 and state == {"initialized": False, "store": None}
    monkeypatch.setattr(owner, "_native_distributed_active", lambda: True)
    with pytest.raises(RuntimeError, match="does not match"):
        owner._init_process_group(backend="hccl", rank=2, world_size=4)
    owner._init_process_group(backend="cpu:gloo,cuda:nccl", rank=2, world_size=4)
    assert state["initialized"]


def test_checkpoint_apis_have_importable_owner_and_require_location(monkeypatch):
    from jittor.compat import stub_policy
    dist = compatibility_owner(jt).distributed
    monkeypatch.setattr(stub_policy, "allow_stub", lambda: False)
    for name in ("load", "save", "load_state_dict", "save_state_dict"):
        function = getattr(dist.checkpoint, name)
        assert "<locals>" not in function.__qualname__
        assert pickle.loads(pickle.dumps(function)) is function
        assert not hasattr(function, "_jittor_unimplemented")
        with pytest.raises(RuntimeError, match="checkpoint_id"):
            function({})


@pytest.mark.parametrize("backend", ["cpu:gloo,cuda:nccl", "CUDA:NCCL, cpu:gloo"])
def test_compound_backend_bootstraps_nccl(distributed_state, monkeypatch, backend):
    def bootstrap(rank, world_size, **kwargs):
        assert (rank, world_size, kwargs["backend"]) == (2, 4, backend)
        monkeypatch.setattr(owner, "_native_distributed_active", lambda: True)
        return True

    monkeypatch.setattr(owner, "_bootstrap_native_distributed", bootstrap)
    monkeypatch.setattr(owner._process_group, "init_process_group",
                        lambda **kwargs: pytest.fail("unexpected CPU bootstrap"))
    owner._init_process_group(backend, rank=2, world_size=4)
    assert distributed_state[0]["initialized"]


def test_ray_single_device_local_size_requires_launcher_metadata(monkeypatch):
    pg = owner._process_group
    assert pg._is_gloo_request("cpu:gloo") and pg._is_gloo_request("gloo")
    monkeypatch.delenv("RAY_JOB_ID", raising=False)
    monkeypatch.delenv("RAY_LOCAL_WORLD_SIZE", raising=False)
    with pytest.raises(ValueError):
        pg._local_world_size(1, 1, 2)
    monkeypatch.setenv("RAY_JOB_ID", "job")
    assert pg._local_world_size(1, 1, 2) == 2
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", "2")
    assert pg._local_world_size(1, 1, 8) == 2
    for rank, size in ((-1, 1), (2, 1), (0, 0), (2, 2)):
        with pytest.raises(ValueError):
            pg._local_world_size(rank, size, 2)
