"""Regression tests for HCCL DDP bucketed backward-allreduce overlap.

Covers:
1. Static contract check (runs on CPU-only hosts as well): verifies that
   `hccl_wrapper.cc` performs per-bucket incremental `sync(..., false, false)`
   (weak_sync=false), triple-buffers flat slots (`kNumSlots = 3`), and
   preserves the `JT_HCCL_COLLECTIVE_SYNC=full` serialization path.
2. Real 2-NPU hardware parity test (runs via `jittor.distributed.launch
   --backend hccl -n 2` when >=2 Ascend NPUs are visible; skips cleanly on
   CPU-only or single-NPU hosts): verifies multi-bucket FP32 and BF16 DDP
   training under BOTH `JT_HCCL_COLLECTIVE_SYNC=stream-order` and `full`
   against an independent single-NPU exact gradient-average oracle subprocess
   (zero shared HCCL/process state), checks backward-order discovery, enforces
   `backend_fallback="error"`, and performs clean symmetric shutdown.
"""

from pathlib import Path
import json
import os
import subprocess
import tempfile
import textwrap

import numpy as np
import pytest
import jittor as jt
from _helpers.child_process import run_python_child


_ROOT = Path(__file__).resolve().parents[4]
_HCCL_WRAPPER = _ROOT / "backends" / "comm" / "hccl" / "src" / "hccl_wrapper.cc"


def test_hccl_ddp_overlap_static_invariants():
    src = _HCCL_WRAPPER.read_text()
    assert "kNumSlots = 3" in src
    assert "sync(pb.unfinished_holders, /*device_sync=*/false, /*weak_sync=*/false)" in src
    assert "hccl_collective_full_sync()" in src
    # P0/P1 regression guards: RAII stream drain, live-output guard, CPU placement guard.
    assert "struct CommDrainGuard" in src
    assert "quarantined_vars" in src
    assert "finished_ptrs.insert(v->mem_ptr)" in src
    assert "saved_storage_readers(all_vars)" in src
    assert "saved_storage_readers(all_written_and_chain)" in src
    assert "hccl_ddp_last_call_overlapped" in src
    assert "vh->var_holder_next != vh" in src
    assert "st.in_flight" in src
    assert src.index("if (st.in_flight)") < src.index("vh->var_holder_next != vh")
    assert "v->share_src || v->share_next || !v->_outputs.empty()" in src
    assert "v->placement.device.backend != BackendId::Acl" in src
    # P1 regression guards: preserve #18671 is_hccl=True & isolate NCCL from HCCL overlap flag.
    dist_src = (_ROOT / "compat" / "torch" / "installers" / "tensor" / "distributed.py").read_text()
    auto_src = (_ROOT / "compat" / "torch" / "installers" / "tensor" / "autograd_api.py").read_text()
    assert "collectives._raw_collective_ops(jt, is_hccl=True)" in dist_src
    assert "_HCCL_OVERLAP_BUCKETS" in dist_src
    assert "_HCCL_OVERLAP_BUCKETS" in auto_src
    assert "not _EAGER_BUCKETS.get()" not in auto_src


def _visible_ascend_devices():
    if not getattr(jt.compiler, "has_acl", False):
        return []
    vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if vis:
        return [d.strip() for d in vis.split(",") if d.strip()]
    try:
        out = subprocess.check_output(["npu-smi", "info", "-l"], text=True, timeout=10)
        ids = []
        for line in out.splitlines():
            if "NPU ID" in line and ":" in line:
                ids.append(line.split(":", 1)[1].strip())
        return ids
    except Exception:
        return []


def _run_python_clean(args, env, timeout=120):
    proc = run_python_child(args, env=env, inherit=False, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


_COMMON_HEADER = textwrap.dedent(r"""
import json, os, sys
import numpy as np
import jittor as jt
jt.flags.use_cuda = 1
if hasattr(jt.flags, "acl_allow_hf32"):
    jt.flags.acl_allow_hf32 = 0
import torch
import torch.nn as nn

dtype_name = sys.argv[1]
out_prefix = sys.argv[2]
torch_dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16

def build_model():
    torch.manual_seed(1234)
    # 6-layer MLP (>21 MB FP32 / >10.5 MB BF16) with bucket_cap_mb=8 forces
    # multiple progressive buckets in reverse-layer backward order.
    return nn.Sequential(
        nn.Linear(1024, 1024), nn.GELU(),
        nn.Linear(1024, 1024), nn.GELU(),
        nn.Linear(1024, 1024), nn.GELU(),
        nn.Linear(1024, 1024), nn.GELU(),
        nn.Linear(1024, 1024), nn.GELU(),
        nn.Linear(1024, 256),
    ).to(device="cuda", dtype=torch_dtype)

rng0 = np.random.default_rng(100)
rng1 = np.random.default_rng(200)
steps_x = [
    (rng0.standard_normal((16, 1024)).astype(np.float32),
     rng1.standard_normal((16, 1024)).astype(np.float32))
    for _ in range(4)
]
steps_t = [
    (rng0.standard_normal((16, 256)).astype(np.float32),
     rng1.standard_normal((16, 256)).astype(np.float32))
    for _ in range(4)
]
""")


_ORACLE_SCRIPT = _COMMON_HEADER + textwrap.dedent(r"""
with jt.flag_scope(use_cuda=1, backend_fallback="error"):
    ref = build_model()
    ref_opt = torch.optim.SGD(ref.parameters(), lr=0.05)
    ref_losses = []
    for step in range(4):
        x0 = torch.from_numpy(steps_x[step][0]).to(device="cuda", dtype=torch_dtype)
        t0 = torch.from_numpy(steps_t[step][0]).to(device="cuda", dtype=torch_dtype)
        ref_opt.zero_grad()
        y0 = ref(x0)
        l0 = ((y0 - t0) ** 2).mean()
        (0.5 * l0).backward()
        jt.sync_all(True)
        ref_losses.append(float(l0.detach().float().cpu().item()))

        x1 = torch.from_numpy(steps_x[step][1]).to(device="cuda", dtype=torch_dtype)
        t1 = torch.from_numpy(steps_t[step][1]).to(device="cuda", dtype=torch_dtype)
        y1 = ref(x1)
        l1 = ((y1 - t1) ** 2).mean()
        (0.5 * l1).backward()
        ref_opt.step()
        jt.sync_all(True)

    ref_params = [p.detach().float().cpu().numpy().copy() for p in ref.parameters()]
    np.savez(out_prefix + "_params.npz", *ref_params)
    with open(out_prefix + ".json", "w") as f:
        json.dump({"losses": ref_losses, "num_params": len(ref_params)}, f)
""")


_DDP_WORKER_SCRIPT = _COMMON_HEADER + textwrap.dedent(r"""
import torch.distributed as dist

dist.init_process_group(backend="hccl")
rank = int(dist.get_rank())
world_size = int(dist.get_world_size())
assert world_size == 2

with jt.flag_scope(use_cuda=1, backend_fallback="error"):
    model = build_model()
    hccl_lib = jt.compile_extern.get_library("hccl")
    orig_ddp_buckets = hccl_lib.hccl_ddp_all_reduce_buckets
    bucket_calls = []

    def _traced_ddp_buckets(flat_grads, bucket_sizes, inv_world, group_id=0):
        unfin = sum(1 for g in flat_grads if not g.is_finished)
        ok = orig_ddp_buckets(flat_grads, bucket_sizes, inv_world, group_id)
        overlapped = bool(hccl_lib.hccl_ddp_last_call_overlapped())
        bucket_calls.append({
            "n_grads": len(flat_grads),
            "n_buckets": len(bucket_sizes),
            "unfinished": unfin,
            "ok": bool(ok),
            "overlapped": overlapped,
        })
        return ok

    hccl_lib.hccl_ddp_all_reduce_buckets = _traced_ddp_buckets
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[0], bucket_cap_mb=8)
    opt = torch.optim.SGD(ddp.parameters(), lr=0.05)

    ddp_losses = []
    for step in range(4):
        x = torch.from_numpy(steps_x[step][rank]).to(device="cuda", dtype=torch_dtype)
        t = torch.from_numpy(steps_t[step][rank]).to(device="cuda", dtype=torch_dtype)
        opt.zero_grad()
        y = ddp(x)
        loss = ((y - t) ** 2).mean()
        loss.backward()
        opt.step()
        jt.sync_all(True)
        ddp_losses.append(float(loss.detach().float().cpu().item()))

    if rank == 0:
        ddp_params = [p.detach().float().cpu().numpy().copy() for p in model.parameters()]
        st = next(iter(model.parameters()))._jittor_ddp_state
        cached_order = list(getattr(st, "hccl_bucket_param_order", ()) or ())
        np.savez(out_prefix + "_params.npz", *ddp_params)
        with open(out_prefix + ".json", "w") as f:
            json.dump({
                "losses": ddp_losses,
                "cached_order": cached_order,
                "num_params": len(ddp_params),
                "bucket_calls": bucket_calls,
            }, f)

dist.barrier()
dist.destroy_process_group()
""")


_ORACLE_CACHE = {}


def _get_single_rank_oracle(dtype_name, device_id):
    if dtype_name in _ORACLE_CACHE:
        return _ORACLE_CACHE[dtype_name]
    with tempfile.TemporaryDirectory(prefix="jt_hccl_oracle_") as tmp:
        script_py = os.path.join(tmp, "oracle.py")
        out_prefix = os.path.join(tmp, "ref")
        with open(script_py, "w") as f:
            f.write(_ORACLE_SCRIPT)
        env = os.environ.copy()
        for k in list(env):
            if k.startswith("JT_HCCL_"):
                env.pop(k, None)
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(device_id)
        rc, stdout, stderr = _run_python_clean(
            [script_py, dtype_name, out_prefix],
            env=env,
            timeout=120,
        )
        if rc != 0:
            raise AssertionError(
                f"Single-NPU oracle failed (rc={rc}, dtype={dtype_name})\n"
                f"stdout={stdout[-1000:]}\nstderr={stderr[-1000:]}"
            )
        meta = json.loads(Path(out_prefix + ".json").read_text())
        npz = np.load(out_prefix + "_params.npz")
        params = [npz[f"arr_{i}"].copy() for i in range(meta["num_params"])]
        result = (meta["losses"], params)
        _ORACLE_CACHE[dtype_name] = result
        return result


@pytest.mark.parametrize("sync_mode", ["stream-order", "full"])
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_hccl_ddp_bucket_overlap_matches_exact_oracle(sync_mode, dtype_name):
    devices = _visible_ascend_devices()
    if len(devices) < 2:
        pytest.skip("requires at least 2 Ascend NPUs for real 2-rank HCCL DDP verification")
    dev_pair = f"{devices[0]},{devices[1]}"

    ref_losses, ref_params = _get_single_rank_oracle(dtype_name, devices[0])

    with tempfile.TemporaryDirectory(prefix="jt_hccl_ddp_ovl_") as tmp:
        worker_py = os.path.join(tmp, "worker.py")
        out_prefix = os.path.join(tmp, "ddp")
        log_dir = os.path.join(tmp, "logs")
        with open(worker_py, "w") as f:
            f.write(_DDP_WORKER_SCRIPT)

        env = os.environ.copy()
        env["JT_HCCL_COLLECTIVE_SYNC"] = sync_mode
        env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        args = [
            "-m", "jittor.distributed.launch",
            "--backend", "hccl",
            "-n", "2",
            "--device-ids", dev_pair,
            "--log-dir", log_dir,
            worker_py, dtype_name, out_prefix,
        ]
        rc, stdout, stderr = _run_python_clean(args, env=env, timeout=120)
        if rc != 0:
            r0 = Path(log_dir) / "rank0.log"
            r1 = Path(log_dir) / "rank1.log"
            tail0 = r0.read_text()[-2000:] if r0.exists() else ""
            tail1 = r1.read_text()[-2000:] if r1.exists() else ""
            raise AssertionError(
                f"2-NPU HCCL DDP worker failed (rc={rc}, sync={sync_mode}, dtype={dtype_name})\n"
                f"stdout={stdout[-1000:]}\nstderr={stderr[-1000:]}\nrank0={tail0}\nrank1={tail1}"
            )

        meta = json.loads(Path(out_prefix + ".json").read_text())
        npz = np.load(out_prefix + "_params.npz")
        ddp_params = [npz[f"arr_{i}"].copy() for i in range(meta["num_params"])]

        cached_order = meta["cached_order"]
        assert len(cached_order) == meta["num_params"]
        # Verify backward-order discovery placed the output layer's grads first,
        # not registration order 0.
        assert cached_order[0] >= meta["num_params"] - 2, f"unexpected order: {cached_order}"
        bucket_calls = meta["bucket_calls"]
        assert len(bucket_calls) == 4, f"expected 4 bucketed DDP calls, got {bucket_calls}"
        steady_calls = bucket_calls[1:]
        assert all(c["ok"] for c in steady_calls), (
            f"steady-state hccl_ddp_all_reduce_buckets rejected pending grads: {steady_calls}"
        )
        assert all(c["unfinished"] == meta["num_params"] for c in steady_calls), (
            f"expected pending backward grads in steady state: {steady_calls}"
        )
        expected_overlap = (sync_mode == "stream-order")
        assert all(c["overlapped"] is expected_overlap for c in steady_calls), (
            f"sync_mode={sync_mode} expected overlapped={expected_overlap}, got {steady_calls}"
        )

        max_loss_diff = max(abs(a - b) for a, b in zip(meta["losses"], ref_losses))
        max_param_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ddp_params, ref_params))
        tol = 1e-5 if dtype_name == "float32" else 3e-2
        assert max_loss_diff <= tol, f"loss mismatch ({max_loss_diff}): ddp={meta['losses']} ref={ref_losses}"
        assert max_param_diff <= tol, f"param mismatch ({max_param_diff}) for {dtype_name}/{sync_mode}"


_EDGE_GUARD_WORKER = textwrap.dedent(r"""
import numpy as np
import jittor as jt
jt.flags.use_cuda = 1
import torch
import torch.distributed as dist

dist.init_process_group(backend="hccl")
hccl_lib = jt.compile_extern.get_library("hccl")
fast_ddp = hccl_lib.hccl_ddp_all_reduce_buckets

# 1) Finished grad with pending lazy consumer (_outputs non-empty) must return False
#    cleanly (never overwrite in-place while lazy consumer still reads it).
g0 = jt.array(np.ones((64,), dtype=np.float32))
g1 = jt.array(np.ones((64,), dtype=np.float32) * 2.0)
jt.sync_all(True)
lazy_consumer = g0 + 3.0  # creates a pending edge in g0._outputs
ok_live_out = fast_ddp([g0, g1], [1, 1], 0.5, 0)
assert ok_live_out is False, f"expected False for finished grad with non-empty _outputs, got {ok_live_out}"
jt.sync_all(True)
np.testing.assert_allclose(lazy_consumer.numpy(), np.full((64,), 4.0, dtype=np.float32))

# 2) Explicit CPU pending grad must return False cleanly instead of crashing with LOGf.
with jt.flag_scope(use_cuda=0):
    c0 = jt.array(np.ones((32,), dtype=np.float32)).cpu()
    c1 = jt.array(np.ones((32,), dtype=np.float32)).cpu()
    jt.sync_all(True)
    p_cpu0 = (c0 + 1.0)
    p_cpu1 = (c1 + 2.0)
ok_cpu = fast_ddp([p_cpu0, p_cpu1], [1, 1], 0.5, 0)
assert ok_cpu is False, f"expected False for explicit CPU pending grad, got {ok_cpu}"
jt.sync_all(True)
np.testing.assert_allclose(p_cpu0.numpy(), np.full((32,), 2.0, dtype=np.float32))

# 3) Pending detached grad with an extra exact-Var alias (`g._alias()`) must return
#    False cleanly (never mutate the external alias in place) and keep overlapped=False.
#    Use rank-dependent values so an accidental all-reduce/average would change the value.
rank = dist.get_rank()
local_val = float((rank + 1) * 5.0)
x_alias = jt.array(np.full((64,), local_val, dtype=np.float32))
y_alias = jt.array(np.full((64,), local_val + 2.0, dtype=np.float32))
jt.sync_all(True)
p_a0 = (x_alias * 2.0).detach()
p_a1 = (y_alias * 2.0).detach()
assert not p_a0.is_finished and not p_a1.is_finished, "expected unfinished detached gradients"
extra_alias = p_a0._alias()
ok_alias = fast_ddp([p_a0, p_a1], [1, 1], 0.5, 0)
assert ok_alias is False, f"expected False for exact-Var alias, got {ok_alias}"
assert hccl_lib.hccl_ddp_last_call_overlapped() is False
jt.sync_all(True)
np.testing.assert_allclose(extra_alias.numpy(), np.full((64,), local_val * 2.0, dtype=np.float32))

dist.barrier()
dist.destroy_process_group()
""")


def test_hccl_ddp_bucket_guards_live_outputs_and_cpu_pending_grad():
    devices = _visible_ascend_devices()
    if len(devices) < 2:
        pytest.skip("requires at least 2 Ascend NPUs for real 2-rank HCCL DDP guard verification")
    dev_pair = f"{devices[0]},{devices[1]}"
    with tempfile.TemporaryDirectory(prefix="jt_hccl_ddp_guards_") as tmp:
        worker_py = os.path.join(tmp, "edge_worker.py")
        log_dir = os.path.join(tmp, "logs")
        with open(worker_py, "w") as f:
            f.write(_EDGE_GUARD_WORKER)
        env = os.environ.copy()
        env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        args = [
            "-m", "jittor.distributed.launch",
            "--backend", "hccl",
            "-n", "2",
            "--device-ids", dev_pair,
            "--log-dir", log_dir,
            worker_py,
        ]
        rc, stdout, stderr = _run_python_clean(args, env=env, timeout=120)
        if rc != 0:
            r0 = Path(log_dir) / "rank0.log"
            r1 = Path(log_dir) / "rank1.log"
            tail0 = r0.read_text()[-2000:] if r0.exists() else ""
            tail1 = r1.read_text()[-2000:] if r1.exists() else ""
            raise AssertionError(
                f"2-NPU HCCL DDP guard worker failed (rc={rc})\n"
                f"stdout={stdout[-1000:]}\nstderr={stderr[-1000:]}\nrank0={tail0}\nrank1={tail1}"
            )


def test_hccl_rank0_schedule_broadcast_reconciles_differing_local_bucket_caps():
    """Regression (P0): rank 0 must broadcast the complete bucket schedule
    (parameter order + exact bucket lengths) so ranks with different local
    bucket_cap_bytes / first_bucket_bytes execute identical collectives."""
    from types import SimpleNamespace
    from jittor.compat.torch.installers.tensor import distributed as dist_mod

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
    from types import SimpleNamespace
    from jittor.compat.torch.installers.tensor import distributed as dist_mod

    ga0 = jt.ones((8, 8), dtype="float32") * 1.0
    ga1 = jt.ones((8, 8), dtype="float32") * 2.0
    gb0 = jt.ones((8, 8), dtype="float32") * 3.0
    gb1 = jt.ones((8, 8), dtype="float32") * 4.0
    # Verify real DDP construction assigns strictly monotonic rank-stable ordinals.
    import torch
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
