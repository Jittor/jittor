"""Regression tests for DTensor core (#19376), TP parallelize/distribute_module (#19377),
and torch.distributed.checkpoint wire format, contracts, and multi-rank resharding (#19378, #19379).
"""

import os
import pickle
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.tensor import (
    DTensor,
    Partial,
    Replicate,
    Shard,
    distribute_module,
    distribute_tensor,
    init_device_mesh,
    ones,
    zeros,
)
from torch.distributed.tensor.experimental import implicit_replication
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)

from _helpers.child_process import PYTHON, child_env


def _ensure_clean_pg():
    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# #19376: DTensor identity, shape/size, op dispatch, uneven sharding, factories
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_dtensor_single_rank_identity_shape_and_ops(device_type):
    _ensure_clean_pg()
    backend = "nccl" if device_type == "cuda" else "gloo"
    dist.init_process_group(backend, store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh(device_type, (1,), mesh_dim_names=("dp",))
        local = torch.arange(6.0, device=device_type).reshape(2, 3)
        dt = DTensor.from_local(local, mesh, [Shard(0)])
        assert dt is not local
        assert not isinstance(local, DTensor)
        assert dt.to_local() is not local
        assert type(dt) is DTensor
        assert isinstance(dt, torch.Tensor)
        assert torch.is_tensor(dt)
        assert isinstance(dt.to_local(), torch.Tensor)

        dt_shape = DTensor.from_local(
            torch.zeros(2, 3, device=device_type),
            mesh,
            [Shard(0)],
            shape=(4, 3),
            stride=(3, 1),
        )
        assert tuple(dt_shape.shape) == (4, 3)
        assert tuple(dt_shape.size()) == (4, 3)
        assert dt_shape.stride() == (3, 1)
        assert tuple(dt_shape.to_local().shape) == (2, 3)

        d = distribute_tensor(torch.arange(6.0, device=device_type).reshape(2, 3), mesh, [Shard(0)])
        d_plus = d + 1
        assert type(d_plus) is DTensor and d_plus.placements == (Shard(0),)
        d_rplus = 1 + d
        assert type(d_rplus) is DTensor and d_rplus.placements == (Shard(0),)
        d_sum = d.sum()
        assert type(d_sum) is DTensor and d_sum.placements == (Partial("sum"),) and tuple(d_sum.shape) == ()
        d_t = d.T
        assert type(d_t) is DTensor and d_t.placements == (Shard(1),) and tuple(d_t.shape) == (3, 2)

        plain = torch.ones(2, 3, device=device_type)
        with pytest.raises(RuntimeError, match="got mixed torch.Tensor and DTensor"):
            _ = d + plain
        with pytest.raises(RuntimeError, match="got mixed torch.Tensor and DTensor"):
            _ = plain + d
        with pytest.raises(RuntimeError, match="got mixed torch.Tensor and DTensor"):
            _ = torch.add(d, plain)

        with implicit_replication():
            imp = d + plain
            assert isinstance(imp, DTensor)

        zf = zeros((2, 3), device_mesh=mesh, placements=[Shard(0)])
        of = ones((2, 3), device_mesh=mesh, placements=[Replicate()])
        assert type(zf) is DTensor and isinstance(zf, torch.Tensor)
        assert type(of) is DTensor and tuple(of.to_local().shape) == (2, 3)
    finally:
        _ensure_clean_pg()


# ---------------------------------------------------------------------------
# #19377: distribute_module & parallelize_module contracts
# ---------------------------------------------------------------------------


def test_distribute_module_and_parallelize_module_single_rank():
    _ensure_clean_pg()
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("tp",))
        calls = []
        in_calls = []
        out_calls = []

        def partition_fn(name, mod, dev_mesh):
            calls.append(name)

        def input_fn(mod, inputs, dev_mesh):
            in_calls.append(type(mod).__name__)
            return (DTensor.from_local(inputs[0], dev_mesh, [Replicate()]),)

        def output_fn(mod, outputs, dev_mesh):
            out_calls.append(type(mod).__name__)
            return outputs.to_local() if isinstance(outputs, DTensor) else outputs

        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
        distribute_module(model, mesh, partition_fn=partition_fn, input_fn=input_fn, output_fn=output_fn)
        assert calls == ["", "0", "1"]
        assert all(isinstance(p, DTensor) for _, p in model.named_parameters())
        assert in_calls == [] and out_calls == []

        out = model(torch.ones(2, 4))
        assert tuple(out.shape) == (2, 4)
        assert in_calls == ["Sequential"] and out_calls == ["Sequential"]

        with pytest.raises(RuntimeError, match="only be called once"):
            distribute_module(model, mesh)

        col = parallelize_module(nn.Linear(4, 6), mesh, ColwiseParallel())
        assert type(col.weight) is DTensor and isinstance(col.weight, nn.Parameter)
        assert col.weight.placements == (Shard(0),)
        assert len(col._forward_pre_hooks) == 1 and len(col._forward_hooks) == 1

        row = parallelize_module(nn.Linear(6, 4), mesh, RowwiseParallel())
        assert type(row.weight) is DTensor and row.weight.placements == (Shard(1),)
        assert len(row._forward_pre_hooks) == 1 and len(row._forward_hooks) == 1

        seq_ln = parallelize_module(nn.LayerNorm(4), mesh, SequenceParallel())
        assert type(seq_ln.weight) is DTensor and seq_ln.weight.placements == (Replicate(),)
        seq_out = seq_ln(torch.ones(2, 3, 4))
        assert isinstance(seq_out, DTensor) and seq_out.placements == (Shard(1),)

        seq = parallelize_module(
            nn.Sequential(nn.Linear(4, 6), nn.Linear(6, 4)),
            mesh,
            {"0": ColwiseParallel(), "1": RowwiseParallel()},
        )
        assert seq[0].weight.placements == (Shard(0),)
        assert seq[1].weight.placements == (Shard(1),)
        assert tuple(seq(torch.ones(2, 4)).shape) == (2, 4)

        with pytest.raises(TypeError):
            parallelize_module(nn.Linear(4, 4), mesh, 123)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            parallelize_module(nn.Sequential(nn.Linear(4, 4)), mesh, {"nope": ColwiseParallel()})
        assert len(caught) == 1 and "nope" in str(caught[0].message)
    finally:
        _ensure_clean_pg()


# ---------------------------------------------------------------------------
# #19378: DCP single-rank wire layout, Metadata return, and exception contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_dcp_single_rank_contract_and_exceptions(device_type):
    _ensure_clean_pg()
    with tempfile.TemporaryDirectory() as root:
        ckpt = os.path.join(root, "ckpt")
        sd = {
            "model": {
                "w": torch.arange(6.0, device=device_type).reshape(2, 3),
                "b": torch.ones(3, device=device_type),
            },
            "step": 7,
            "name": "abc",
        }
        ret = dcp.save(sd, checkpoint_id=ckpt)
        assert isinstance(ret, dcp.Metadata)
        assert sorted(os.listdir(ckpt)) == [".metadata", "__0_0.distcp"]
        with open(os.path.join(ckpt, ".metadata"), "rb") as handle:
            disk_meta = pickle.load(handle)
        assert isinstance(disk_meta, dcp.Metadata)
        assert sorted(disk_meta.state_dict_metadata.keys()) == ["model.b", "model.w", "name", "step"]
        assert isinstance(disk_meta.state_dict_metadata["model.w"], dcp.TensorStorageMetadata)
        assert isinstance(disk_meta.state_dict_metadata["step"], dcp.BytesStorageMetadata)

        loaded = {
            "model": {
                "w": torch.zeros(2, 3, device=device_type),
                "b": torch.zeros(3, device=device_type),
            },
            "step": 0,
            "name": "",
        }
        dcp.load(loaded, checkpoint_id=ckpt)
        assert loaded["model"]["w"].cpu().tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
        assert loaded["step"] == 7 and loaded["name"] == "abc"

        with pytest.raises(RuntimeError):
            dcp.save({"a": torch.zeros(2)})
        with pytest.raises(RuntimeError):
            dcp.load({"a": torch.zeros(2)})
        with pytest.raises(AttributeError):
            dcp.save(torch.zeros(2, 3), checkpoint_id=os.path.join(root, "nonmap"))

        with pytest.raises(dcp.CheckpointException) as missing_exc:
            dcp.load({"model": {"w": torch.zeros(2, 3), "extra": torch.zeros(2)}}, checkpoint_id=ckpt)
        assert sorted(missing_exc.value.failures.keys()) == [0]

        with pytest.raises(dcp.CheckpointException) as shape_exc:
            dcp.load({"model": {"w": torch.zeros(3, 2)}}, checkpoint_id=ckpt)
        assert sorted(shape_exc.value.failures.keys()) == [0]

        with pytest.raises(dcp.CheckpointException):
            dcp.load({"a": torch.zeros(2)}, checkpoint_id=os.path.join(root, "nonexistent_dir"))

        with pytest.raises(dcp.CheckpointException):
            dcp.save({"a": {"b": torch.zeros(2)}, "a.b": torch.ones(2)}, checkpoint_id=os.path.join(root, "dup"))

        writer_dir = os.path.join(root, "writer_ckpt")
        w_meta = dcp.save(
            {"a": torch.arange(4.0, device=device_type)},
            storage_writer=dcp.FileSystemWriter(writer_dir),
            planner=dcp.default_planner.DefaultSavePlanner(),
        )
        assert isinstance(w_meta, dcp.Metadata)
        w_target = {"a": torch.zeros(4, device=device_type)}
        dcp.load(
            w_target,
            storage_reader=dcp.FileSystemReader(writer_dir),
            planner=dcp.default_planner.DefaultLoadPlanner(),
        )
        assert w_target["a"].cpu().tolist() == [0.0, 1.0, 2.0, 3.0]


# ---------------------------------------------------------------------------
# #19376, #19377, #19379: 2-rank gloo DTensor, TP forward, and DCP resharding
# ---------------------------------------------------------------------------

_TWO_RANK_WORKER = r"""
import datetime
import os
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor, init_device_mesh, zeros
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

rank = int(os.environ["PR4_TEST_RANK"])
rdv = os.environ["PR4_TEST_RDV"]
root = os.environ["PR4_TEST_ROOT"]

dist.init_process_group(
    "gloo", init_method="file://" + rdv, rank=rank, world_size=2,
    timeout=datetime.timedelta(seconds=45),
)
mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",))

# 1. #19376: DTensor 2-rank full_tensor, uneven Shard, factories, T, mixed op error
d = distribute_tensor(torch.arange(8.0).reshape(4, 2), mesh, [Shard(0)])
assert type(d) is DTensor and isinstance(d, torch.Tensor)
assert tuple(d.shape) == (4, 2) and tuple(d.size()) == (4, 2)
assert tuple(d.to_local().shape) == (2, 2)
full = d.full_tensor()
assert tuple(full.shape) == (4, 2)
assert full.tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]

uneven = distribute_tensor(torch.arange(10.0).reshape(5, 2), mesh, [Shard(0)])
assert tuple(uneven.shape) == (5, 2)
assert tuple(uneven.to_local().shape) == ((3, 2) if rank == 0 else (2, 2))
assert tuple(uneven.full_tensor().shape) == (5, 2)

fz = zeros((4, 2), device_mesh=mesh, placements=[Shard(0)])
assert type(fz) is DTensor and tuple(fz.to_local().shape) == (2, 2)
dt_t = d.T
assert type(dt_t) is DTensor and tuple(dt_t.shape) == (2, 4) and dt_t.placements == (Shard(1),)

try:
    _ = d + torch.ones(2, 2)
    raise AssertionError("expected RuntimeError on mixed Tensor + DTensor")
except RuntimeError as exc:
    assert "got mixed torch.Tensor and DTensor" in str(exc)

# 2. #19377: 2-rank ColwiseParallel & RowwiseParallel numerical parity
torch.manual_seed(42)
ref_l1 = nn.Linear(4, 6)
ref_l2 = nn.Linear(6, 4)
x = torch.arange(8.0).reshape(2, 4) / 4.0
ref_out = ref_l2(ref_l1(x))

tp_seq = nn.Sequential(nn.Linear(4, 6), nn.Linear(6, 4))
with torch.no_grad():
    tp_seq[0].weight.copy_(ref_l1.weight)
    tp_seq[0].bias.copy_(ref_l1.bias)
    tp_seq[1].weight.copy_(ref_l2.weight)
    tp_seq[1].bias.copy_(ref_l2.bias)
parallelize_module(tp_seq, mesh, {"0": ColwiseParallel(), "1": RowwiseParallel()})
assert tuple(tp_seq[0].weight.to_local().shape) == (3, 4)
assert tuple(tp_seq[1].weight.to_local().shape) == (4, 3)
col_local_out = tp_seq[0](x)
assert tuple(col_local_out.shape) == (2, 3)
tp_out = tp_seq(x)
assert tuple(tp_out.shape) == (2, 4)
np.testing.assert_allclose(tp_out.detach().numpy(), ref_out.detach().numpy(), rtol=1e-5, atol=1e-5)

# 3. #19379: 2-rank replicated dedup + DTensor <-> plain Tensor skeleton cross-loading
rep_ckpt = os.path.join(root, "rep_ckpt")
rep_sd = {"model": {"w": torch.full((2, 2), float(rank)), "tag": "shared"}, "step": 7}
rep_meta = dcp.save(rep_sd, checkpoint_id=rep_ckpt)
assert isinstance(rep_meta, dcp.Metadata)
assert sorted(os.listdir(rep_ckpt)) == [".metadata", "__0_0.distcp", "__1_0.distcp"]
rep_loaded = {"model": {"w": torch.zeros(2, 2), "tag": ""}, "step": 0}
dcp.load(rep_loaded, checkpoint_id=rep_ckpt)
assert rep_loaded["model"]["w"].tolist() == [[0.0, 0.0], [0.0, 0.0]]
assert rep_loaded["model"]["tag"] == "shared" and rep_loaded["step"] == 7

# Plain replicated (2, 2) checkpoint -> 2-rank DTensor Shard(0) (local 1x2) skeleton
dt_from_plain = {"model": {"w": zeros((2, 2), device_mesh=mesh, placements=[Shard(0)]), "tag": ""}, "step": 0}
dcp.load(dt_from_plain, checkpoint_id=rep_ckpt)
assert tuple(dt_from_plain["model"]["w"].shape) == (2, 2)
assert dt_from_plain["model"]["w"].to_local().tolist() == [[0.0, 0.0]]

# 2-rank DTensor Shard(0) (4, 2) checkpoint -> 2-rank DTensor & plain Tensor (4, 2) skeleton
dt_ckpt = os.path.join(root, "dt_ckpt")
dcp.save({"w": d}, checkpoint_id=dt_ckpt)
dt_reload = {"w": zeros((4, 2), device_mesh=mesh, placements=[Shard(0)])}
dcp.load(dt_reload, checkpoint_id=dt_ckpt)
assert dt_reload["w"].full_tensor().tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]

plain_from_dt = {"w": torch.zeros(4, 2)}
dcp.load(plain_from_dt, checkpoint_id=dt_ckpt)
assert plain_from_dt["w"].tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]

dist.destroy_process_group()
print("PR4_RANK_OK", rank)
"""


def test_two_rank_dtensor_tp_and_dcp_portability():
    _ensure_clean_pg()
    root = tempfile.mkdtemp(prefix="jt_pr4_mp2_")
    try:
        script_path = os.path.join(root, "worker.py")
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write(_TWO_RANK_WORKER)
        procs = []
        for rank in (0, 1):
            procs.append(
                subprocess.Popen(
                    [PYTHON, script_path],
                    env=child_env(
                        {
                            "PR4_TEST_RANK": str(rank),
                            "PR4_TEST_RDV": os.path.join(root, "rdv"),
                            "PR4_TEST_ROOT": root,
                            "CUDA_VISIBLE_DEVICES": "",
                        }
                    ),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for rank, proc in enumerate(procs):
            out, err = proc.communicate(timeout=180)
            assert proc.returncode == 0, f"rank {rank} failed:\nSTDERR:\n{err}\nSTDOUT:\n{out}"
            assert f"PR4_RANK_OK {rank}" in out

        # Single-rank / uninitialized-PG loads of 2-rank replicated and DTensor checkpoints (#19379)
        single_rep = {"model": {"w": torch.zeros(2, 2), "tag": ""}, "step": 0}
        dcp.load(single_rep, checkpoint_id=os.path.join(root, "rep_ckpt"))
        assert single_rep["model"]["w"].tolist() == [[0.0, 0.0], [0.0, 0.0]]
        assert single_rep["model"]["tag"] == "shared" and single_rep["step"] == 7

        single_dt = {"w": torch.zeros(4, 2)}
        dcp.load(single_dt, checkpoint_id=os.path.join(root, "dt_ckpt"))
        assert single_dt["w"].tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
    finally:
        shutil.rmtree(root, ignore_errors=True)
