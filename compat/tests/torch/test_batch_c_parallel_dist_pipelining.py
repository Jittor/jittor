"""Regression tests for PR 3 contracts:
- #19324: torch.nn.parallel.scatter / gather container, namedtuple, dict, warning contracts
- #19323: torch.nn.DataParallel & torch.nn.parallel.data_parallel placement/attributes
- #19325: torch.nn.parallel.DistributedDataParallel attributes, comm hooks, logging, no_sync
- #19349: torch.distributed.get_node_local_rank signature and fallback contract
- #19347: torch.distributed default process group lifecycle & nccl backend name
- #19348: torch.distributed init_process_group, rendezvous, and new_group validation
- #19350: torch.distributed.pipelining microbatch shape validation & schedule surface
"""

from collections import namedtuple
import datetime
import inspect
import os
import shutil
import subprocess
import tempfile

from _helpers.child_process import PYTHON, child_env
import warnings

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.distributed.pipelining as pl
import torch.nn as nn

from _helpers.capability import require_accelerator


NT = namedtuple("NT", ["a", "b"])


def _clean_dist():
    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# #19324: scatter / gather contracts
# ---------------------------------------------------------------------------


def test_scatter_gather_cpu_containers_and_validation():
    res_tuple = nn.parallel.scatter((5,), ["cpu"])
    assert isinstance(res_tuple, list) and res_tuple == [(5,)]

    res_nt = nn.parallel.scatter(NT(1, 2), ["cpu"])
    assert isinstance(res_nt, list) and len(res_nt) == 1
    assert isinstance(res_nt[0], NT) and res_nt[0] == NT(1, 2)

    res_nested_nt = nn.parallel.scatter((NT(1, 2),), ["cpu"])
    assert res_nested_nt == [(NT(1, 2),)] and isinstance(res_nested_nt[0][0], NT)

    assert nn.parallel.scatter(([],), ["cpu"]) == [([],)]
    assert nn.parallel.scatter(({"a": 1, "b": 2},), ["cpu"]) == [({"a": 1, "b": 2},)]
    assert nn.parallel.scatter((5,), []) == []

    with pytest.raises(RuntimeError, match="Expected at least one device to scatter to"):
        nn.parallel.scatter((torch.ones(2),), [])

    with pytest.raises(ValueError, match="Expected a non cpu device"):
        nn.parallel.scatter((torch.ones(2),), ["cpu"])

    assert nn.parallel.gather([None, None], "cpu") is None

    with pytest.raises(AssertionError, match="Gather function not implemented for CPU tensors"):
        nn.parallel.gather(
            [NT(torch.ones(2), torch.ones(3)), NT(torch.ones(2), torch.ones(3))],
            "cpu",
        )

    with pytest.raises(ValueError, match="All dicts must have the same number of keys"):
        nn.parallel.gather(
            [{"a": torch.ones(2)}, {"a": torch.ones(2), "b": torch.ones(2)}],
            "cpu",
        )


def test_scatter_gather_cuda_namedtuple_and_scalar_warning():
    require_accelerator("cuda")
    dev = torch.device("cuda:0")
    nt_in = NT(torch.arange(4, device=dev), torch.arange(2, device=dev))
    scattered = nn.parallel.scatter((nt_in,), [0, 0])
    assert isinstance(scattered, list) and len(scattered) == 2
    assert isinstance(scattered[0][0], NT) and isinstance(scattered[1][0], NT)
    assert tuple(scattered[0][0].a.shape) == (2,) and scattered[0][0].a.device == dev

    nt0 = NT(torch.ones(2, device=dev), torch.ones(3, device=dev))
    nt1 = NT(torch.ones(2, device=dev), torch.ones(3, device=dev))
    gathered = nn.parallel.gather([nt0, nt1], "cpu")
    assert isinstance(gathered, NT)
    assert tuple(gathered.a.shape) == (4,) and gathered.a.device.type == "cpu"
    assert tuple(gathered.b.shape) == (6,) and gathered.b.device.type == "cpu"

    with pytest.warns(UserWarning, match="all input tensors were scalars"):
        vec = nn.parallel.gather(
            [torch.tensor(1.0, device=dev), torch.tensor(2.0, device=dev)],
            "cpu",
        )
    assert tuple(vec.shape) == (2,)
    np.testing.assert_allclose(vec.numpy(), [1.0, 2.0])


# ---------------------------------------------------------------------------
# #19323: DataParallel & nn.parallel.data_parallel
# ---------------------------------------------------------------------------


def test_dataparallel_cpu_only_and_cuda_contracts(monkeypatch):
    def make_linear():
        m = nn.Linear(2, 2)
        with torch.no_grad():
            m.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            m.bias.copy_(torch.tensor([0.5, -0.5]))
        return m

    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert callable(nn.parallel.data_parallel)

    if not torch.cuda.is_available():
        dp = nn.DataParallel(make_linear())
        assert dp.device_ids == []
        assert not hasattr(dp, "output_device")
        assert not hasattr(dp, "src_device_obj")
        y = dp(x)
        assert y.device.type == "cpu"
        np.testing.assert_allclose(
            y.detach().reshape(-1).numpy(), [1.5, 2.5, 2.5, 3.5, 3.5, 6.5]
        )
        with pytest.raises(RuntimeError, match="device type could not be determined"):
            nn.parallel.data_parallel(make_linear(), (x,))
    else:
        dp = nn.DataParallel(make_linear())
        assert dp.device_ids == list(range(torch.cuda.device_count()))
        assert dp.output_device == 0
        assert dp.dim == 0
        assert dp.src_device_obj == torch.device("cuda", 0)
        assert dp.module.weight.device == torch.device("cuda", 0)
        y = dp(x)
        assert y.device == torch.device("cuda", 0)
        np.testing.assert_allclose(
            y.detach().cpu().reshape(-1).numpy(), [1.5, 2.5, 2.5, 3.5, 3.5, 6.5]
        )

        with pytest.raises(IndexError):
            nn.DataParallel(make_linear(), device_ids=[])
        with pytest.raises(AssertionError, match="Invalid device id"):
            nn.DataParallel(make_linear(), device_ids=[99])

        m_gpu = make_linear().to("cuda:0")
        y_fn = nn.parallel.data_parallel(m_gpu, (x,), device_ids=[0])
        assert y_fn.device == torch.device("cuda", 0)
        np.testing.assert_allclose(
            y_fn.detach().cpu().reshape(-1).numpy(), [1.5, 2.5, 2.5, 3.5, 3.5, 6.5]
        )


# ---------------------------------------------------------------------------
# #19325: DistributedDataParallel surface, hooks, logging, and validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_ddp_attributes_methods_hooks_and_logging(device):
    if device == "cuda":
        require_accelerator("cuda")
    _clean_dist()
    backend = "nccl" if device == "cuda" else "gloo"
    dist.init_process_group(backend, store=dist.HashStore(), rank=0, world_size=1)
    try:
        assert dist.get_backend() == backend
        m = nn.Linear(2, 2).to(device)
        ddp = nn.parallel.DistributedDataParallel(m)
        assert ddp.device_ids is None
        assert ddp.output_device is None
        assert ddp.dim == 0
        assert not hasattr(ddp, "src_device_obj")
        assert ddp.broadcast_buffers is True
        assert ddp.bucket_bytes_cap == 26214400
        assert ddp.find_unused_parameters is False
        assert ddp.require_backward_grad_sync is True
        assert ddp.require_forward_param_sync is True
        assert ddp.gradient_as_bucket_view is False
        assert ddp.static_graph is False
        assert ddp.mixed_precision is None
        assert ddp.is_multi_device_module is False
        assert ddp.process_group is dist.group.WORLD

        ctx = ddp.no_sync()
        with ctx as entered:
            assert entered is None
            assert ddp.require_backward_grad_sync is False
        assert ddp.require_backward_grad_sync is True

        with ddp.join():
            out = ddp(torch.ones(3, 2, device=device))
            out.sum().backward()
            assert ddp.module.weight.grad is not None

        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        assert hasattr(default_hooks, "allreduce_hook")
        assert ddp.register_comm_hook(None, default_hooks.allreduce_hook) is None

        log_data = ddp._get_ddp_logging_data()
        assert log_data["backend_name"] == backend
        assert log_data["bucket_cap_bytes"] == 26214400
        assert log_data["world_size"] == 1
        assert ddp._set_ddp_runtime_logging_sample_rate(10) is None
        with pytest.raises(ValueError, match="equal or greater than 1"):
            ddp._set_ddp_runtime_logging_sample_rate(-1)

        ddp._set_static_graph()
        assert ddp.static_graph is True
        assert ddp._check_global_requires_backward_grad_sync() is True

        with pytest.raises(AssertionError, match="bucket_cap_mb should be set by now"):
            nn.parallel.DistributedDataParallel(nn.Linear(2, 2).to(device), bucket_cap_mb=0)
        assert nn.parallel.DistributedDataParallel(
            nn.Linear(2, 2).to(device), bucket_cap_mb=-5
        ) is not None
        with pytest.raises(
            ValueError, match="device_ids can only be None or contain a single element"
        ):
            nn.parallel.DistributedDataParallel(
                nn.Linear(2, 2).to(device), device_ids=[0, 1]
            )
    finally:
        _clean_dist()


# ---------------------------------------------------------------------------
# #19349, #19347, #19348: torch.distributed lifecycle, backend, rendezvous, new_group
# ---------------------------------------------------------------------------


def test_get_node_local_rank_contract(monkeypatch):
    assert str(inspect.signature(dist.get_node_local_rank)) == (
        "(fallback_rank: int | None = None) -> int"
    )
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with pytest.raises(RuntimeError, match="LOCAL_RANK is not in the environment"):
        dist.get_node_local_rank()
    with pytest.raises(RuntimeError, match="LOCAL_RANK is not in the environment"):
        dist.get_node_local_rank(None)
    assert dist.get_node_local_rank(7) == 7

    monkeypatch.setenv("LOCAL_RANK", "3")
    assert dist.get_node_local_rank() == 3

    monkeypatch.setenv("LOCAL_RANK", "")
    with pytest.raises(ValueError):
        dist.get_node_local_rank()


def test_process_group_lifecycle_and_backend_validation(monkeypatch, tmp_path):
    _clean_dist()
    for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)

    assert dist.is_initialized() is False
    assert dist.group.WORLD is None
    assert dist.GroupMember.WORLD is None
    for fn in (
        dist.get_rank,
        dist.get_world_size,
        dist.get_backend,
        lambda: dist.get_process_group_ranks(None),
        dist.barrier,
        lambda: dist.all_reduce(torch.ones(2)),
        lambda: dist.broadcast(torch.ones(2), src=0),
        lambda: dist.all_gather([torch.zeros(2)], torch.ones(2)),
    ):
        with pytest.raises(ValueError, match="Default process group has not been initialized"):
            fn()
    with pytest.raises(AssertionError, match="Process group cannot be None"):
        dist.destroy_process_group()

    with pytest.raises(ValueError, match="MASTER_ADDR expected, but not set"):
        dist.init_process_group("gloo", rank=0, world_size=1)
    with pytest.raises(AssertionError, match="Unknown backend type bogus"):
        dist.init_process_group("bogus", store=dist.HashStore(), rank=0, world_size=1)
    with pytest.raises(AssertionError, match="Unknown c10d backend type GLOO,NCCL"):
        dist.init_process_group("gloo,nccl", store=dist.HashStore(), rank=0, world_size=1)
    if not dist.is_backend_available("mpi"):
        with pytest.raises(RuntimeError, match="doesn't have MPI built in"):
            dist.init_process_group("mpi", store=dist.HashStore(), rank=0, world_size=1)

    with pytest.raises(ValueError, match="RANK expected, but not set"):
        next(dist.rendezvous("env://"))
    with pytest.raises(ValueError, match="rank parameter missing"):
        next(dist.rendezvous("file://" + str(tmp_path / "rdv_file")))
    with pytest.raises(RuntimeError, match="No rendezvous handler for bogus://"):
        next(dist.rendezvous("bogus://x"))

    dist.init_process_group(None, store=dist.HashStore(), rank=0, world_size=1)
    try:
        assert dist.is_initialized() is True
        assert dist.get_backend() == "undefined"
        assert dist.group.WORLD is dist.GroupMember.WORLD
        assert dist.group.WORLD is not None
        with pytest.raises(ValueError, match="trying to initialize the default process group twice"):
            dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        with pytest.raises(AssertionError, match="Unknown backend type bogus"):
            dist.new_group([0], backend="bogus")
        with pytest.raises(ValueError, match="not registered"):
            dist.get_global_rank(None, 0)
        with pytest.raises(ValueError, match="not registered"):
            dist.get_group_rank(None, 0)
    finally:
        dist.destroy_process_group()

    assert dist.is_initialized() is False
    assert dist.group.WORLD is None
    with pytest.raises(AssertionError, match="Process group cannot be None"):
        dist.destroy_process_group()
    with pytest.raises(ValueError, match="Default process group has not been initialized"):
        dist.barrier()


_TWO_RANK_SUBGROUP_SCRIPT = """
import datetime, os, sys
import torch
import torch.distributed as dist

rank = int(os.environ["SUBGROUP_TEST_RANK"])
rdv = os.environ["SUBGROUP_TEST_RDV"]
dist.init_process_group(
    "gloo", init_method="file://" + rdv, rank=rank, world_size=2,
    timeout=datetime.timedelta(seconds=30),
)
g = dist.new_group([0])
if rank == 0:
    assert g is not dist.GroupMember.NON_GROUP_MEMBER
    assert dist.get_rank(g) == 0
    assert dist.get_world_size(g) == 1
    assert dist.get_global_rank(g, 0) == 0
    assert dist.get_group_rank(g, 0) == 0
else:
    assert g == dist.GroupMember.NON_GROUP_MEMBER
    assert dist.get_rank(g) == -1
    assert dist.get_world_size(g) == -1
dist.destroy_process_group()
print("RANK_OK", rank)
"""


def test_two_rank_new_group_nonmember_semantics():
    root = tempfile.mkdtemp(prefix="jt_new_group_mp2_")
    try:
        script_path = os.path.join(root, "worker.py")
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write(_TWO_RANK_SUBGROUP_SCRIPT)
        procs = []
        for rank in (0, 1):
            procs.append(
                subprocess.Popen(
                    [PYTHON, script_path],
                    env=child_env({
                        "SUBGROUP_TEST_RANK": str(rank),
                        "SUBGROUP_TEST_RDV": os.path.join(root, "rdv"),
                        "CUDA_VISIBLE_DEVICES": "",
                    }),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for rank, proc in enumerate(procs):
            out, err = proc.communicate(timeout=120)
            assert proc.returncode == 0, f"rank {rank} failed: {err}\n{out}"
            assert f"RANK_OK {rank}" in out
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_new_group_preserves_active_hccl_backend_for_nccl_alias(monkeypatch):
    import types
    jt = pytest.importorskip("jittor")
    from jittor.compat.torch.installers import distributed as dist_installer
    from jittor.distributed import process_group as pg

    _clean_dist()
    fake_compiler = types.SimpleNamespace(has_acl=True)
    monkeypatch.setattr(jt, "compiler", fake_compiler, raising=False)
    monkeypatch.setattr(dist_installer, "_native_distributed_active", lambda: True)
    monkeypatch.setattr(dist_installer, "_distributed_world_size", lambda: 2)
    monkeypatch.setattr(dist_installer, "_distributed_rank", lambda: 0)
    monkeypatch.setattr(pg, "_default_backend_name", lambda: "hccl")

    def fake_new_group(ranks=None):
        grp = pg.ProcessGroup(ranks=tuple(ranks) if ranks is not None else None, name="sub")
        grp._backend_kind = "hccl"
        return grp

    def fake_new_group_unset(ranks=None):
        grp = pg.ProcessGroup(ranks=tuple(ranks) if ranks is not None else None, name="sub_unset")
        grp._backend_kind = None
        return grp

    dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=2)
    try:
        assert dist.get_backend() == "hccl"

        monkeypatch.setattr(pg, "new_group", fake_new_group)
        sub = dist.new_group([0, 1], backend="nccl")
        assert sub._backend_kind == "hccl"
        assert sub._collective_backend() == "hccl"
        assert dist.get_backend(sub) == "hccl"

        sub_mapped = dist.new_group([0, 1], backend="cuda:nccl,cpu:gloo")
        assert sub_mapped._backend_kind == "hccl"
        assert dist.get_backend(sub_mapped) == "hccl"

        assert dist_installer._backend_matches_active("npu:hccl,cpu:gloo", "hccl") is True
        assert dist_installer._backend_matches_active("npu:gloo,cuda:nccl", "hccl") is False

        monkeypatch.setattr(pg, "new_group", fake_new_group_unset)
        sub_unset = dist.new_group([0, 1], backend="nccl")
        assert sub_unset._backend_kind is None
        assert sub_unset._collective_backend() == "hccl"
        assert dist.get_backend(sub_unset) == "hccl"
    finally:
        _clean_dist()


# ---------------------------------------------------------------------------
# #19350: torch.distributed.pipelining microbatch shape validation & surface
# ---------------------------------------------------------------------------


def test_pipelining_shape_validation_and_schedule_surface():
    _clean_dist()
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Linear(4, 8)
                self.second = nn.Linear(8, 2)

            def forward(self, x):
                return self.second(torch.nn.functional.relu(self.first(x)))

        model = MLP()
        pipe = pl.pipeline(model, mb_args=(torch.ones(1, 4),), split_spec={})
        for name in ("ScheduleGPipe", "Schedule1F1B", "ScheduleDualPipeV", "build_stage"):
            assert hasattr(pl, name), name
        assert hasattr(pl.Pipe, "from_tracing")
        assert isinstance(pipe.info().graph, torch.fx.Graph)
        assert isinstance(pipe.get_stage_module(0), torch.fx.GraphModule)
        assert pipe.get_stage_module(0) is not model

        stage = pipe.build_stage(0, device=torch.device("cpu"))
        out = pl.ScheduleGPipe(stage, 2).step(torch.ones(2, 4))
        assert tuple(out.shape) == (2, 2)

        out_1f1b = pl.Schedule1F1B(stage, 2).step(torch.ones(2, 4))
        np.testing.assert_allclose(out_1f1b.detach().numpy(), out.detach().numpy())

        with pytest.raises(
            pl.PipeliningShapeError,
            match=r"Stage 0 forward inputs: value 0 has a shape mismatch: expected torch\.Size\(\[1, 4\]\) actual torch\.Size\(\[2, 4\]\)",
        ):
            pl.ScheduleGPipe(stage, 2).step(torch.ones(4, 4))

        p2 = pl.pipeline(model, mb_args=(torch.ones(2, 4),), split_spec={})
        s2 = p2.build_stage(0, device=torch.device("cpu"))
        with pytest.raises(
            pl.PipeliningShapeError,
            match=r"expected torch\.Size\(\[2, 4\]\) actual torch\.Size\(\[1, 4\]\)",
        ):
            pl.ScheduleGPipe(s2, 3).step(torch.ones(5, 4))

        with pytest.raises(TypeError, match="chunk_spec"):
            pl.microbatch.merge_chunks([torch.ones(2, 2), torch.ones(3, 2)])
    finally:
        _clean_dist()
