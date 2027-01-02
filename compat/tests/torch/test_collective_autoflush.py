import os
import subprocess
import unittest

import jittor as jt
from _helpers.child_process import PYTHON, child_env


def _nccl_2gpu_available() -> bool:
    if not jt.has_cuda:
        return False
    try:
        return jt.get_device_count() >= 2
    except Exception:
        return False


def _run_2gpu_script(script: str, timeout: float = 45.0) -> None:
    base_extra = {
        "JITTOR_TORCH_SHIM": "1",
        "JT_USE_CUDA": "1",
        "JT_BUILD_USE_NCCL": "1",
        "NCCL_P2P_DISABLE": os.environ.get("NCCL_P2P_DISABLE", "1"),
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(29600 + (os.getpid() % 1000)),
        "WORLD_SIZE": "2",
        "JT_NCCL_WORLD_SIZE": "2",
    }

    procs = []
    try:
        for rank in (0, 1):
            rank_extra = dict(base_extra)
            rank_extra["RANK"] = str(rank)
            rank_extra["LOCAL_RANK"] = str(rank)
            rank_extra["JT_NCCL_RANK"] = str(rank)
            rank_extra["JT_NCCL_LOCAL_RANK"] = str(rank)
            procs.append(
                subprocess.Popen(
                    [PYTHON, "-c", script],
                    env=child_env(rank_extra),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        outputs = []
        for rank, proc in enumerate(procs):
            try:
                out, err = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                for p in procs:
                    if p.poll() is None:
                        p.kill()
                for p in procs:
                    try:
                        p.wait(timeout=5)
                    except Exception:
                        pass
                raise AssertionError(
                    f"2-GPU collective test timed out after {timeout}s (likely NCCL deadlock on rank {rank})"
                ) from exc
            outputs.append((rank, proc.returncode, out, err))
        for rank, rc, out, err in outputs:
            if rc != 0:
                raise AssertionError(
                    f"rank {rank} exited with {rc}\n--- stdout ---\n{out}\n--- stderr ---\n{err}"
                )
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                try:
                    p.wait(timeout=5)
                except Exception:
                    pass


class TestCollectiveAutoFlush(unittest.TestCase):
    @unittest.skipUnless(jt.has_cuda, "CUDA required")
    def test_auto_flush_still_fires_without_pending_collectives(self):
        with jt.flag_scope(use_cuda=1, lazy_execution=1, auto_flush_ops=16, auto_flush_bytes=0):
            x = jt.ones((64, 64), dtype="float32")
            w = jt.ones((64, 64), dtype="float32")
            jt.sync_all(True)
            before = int(jt.flags.exec_called)
            y = x
            for _ in range(40):
                y = jt.matmul(y * 0.01, w)
            after = int(jt.flags.exec_called)
            self.assertGreater(
                after,
                before,
                "auto_flush should still fire normally when no collective ops are pending",
            )
            y.sync()

    @unittest.skipUnless(_nccl_2gpu_available(), "2 CUDA GPUs required")
    def test_fsdp2_dynamic_branch_and_seq_len_no_deadlock(self):
        script = r'''
import os
import jittor as jt
import torch
from torch import nn
from torch.distributed.fsdp import fully_shard

os.environ["JITTOR_FSDP2_FLAT"] = "0"

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
jt.flags.use_cuda = 1
torch.cuda.set_device(rank)
if not torch.distributed.is_initialized():
    torch.distributed.init_process_group(backend="nccl", rank=rank, world_size=world_size)

try:
    def run_variant(auto_flush_ops_val):
        torch.manual_seed(1234)
        layers = nn.ModuleList([nn.Linear(64, 64, bias=True) for _ in range(80)])
        class Net(nn.Module):
            def __init__(self, blocks):
                super().__init__()
                self.blocks = blocks
            def forward(self, x, mask):
                h = self.blocks[0](x)
                # Rank-divergent host sync + control flow matching transformers SDPA mask check:
                if torch.all(mask == 1):
                    bias = 0.0
                else:
                    m = mask.to(dtype=h.dtype).unsqueeze(-1)
                    for _ in range(12):
                        m = m * 0.5 + 0.5
                    bias = m.mean() * 0.01
                h = h + bias
                for blk in self.blocks[1:]:
                    h = torch.relu(blk(h))
                return h.mean()

        model = Net(layers).cuda()
        fully_shard(model)
        opt = torch.optim.SGD(model.parameters(), lr=1e-2)

        losses = []
        with jt.flag_scope(auto_flush_ops=auto_flush_ops_val, auto_flush_bytes=0):
            for step in range(3):
                seq = 16 if rank == 0 else 28
                g = torch.Generator(device="cpu").manual_seed(100 + step * 10 + rank)
                x = torch.randn((2, seq, 64), generator=g).cuda()
                mask = torch.ones((2, seq), dtype=torch.int64).cuda()
                if rank == 1:
                    mask[0, -1] = 0
                opt.zero_grad()
                loss = model(x, mask)
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))

            model.eval()
            with torch.no_grad():
                for step in range(2):
                    seq = 12 if rank == 0 else 24
                    g = torch.Generator(device="cpu").manual_seed(200 + step * 10 + rank)
                    x = torch.randn((2, seq, 64), generator=g).cuda()
                    mask = torch.ones((2, seq), dtype=torch.int64).cuda()
                    if rank == 1:
                        mask[0, -1] = 0
                    val = model(x, mask)
                    losses.append(float(val.item()))

        return losses

    ref_losses = run_variant(0)
    flushed_losses = run_variant(16)
    for a, b in zip(ref_losses, flushed_losses):
        assert abs(a - b) < 1e-4, f"rank {rank} mismatch: ref={a} flushed={b}"
finally:
    torch.distributed.destroy_process_group()
'''
        _run_2gpu_script(script, timeout=90.0)

    @unittest.skipUnless(_nccl_2gpu_available(), "2 CUDA GPUs required")
    def test_weak_sync_and_explicit_flush_do_not_launch_bystander_collectives(self):
        script = r'''
import gc
import os
import jittor as jt
import torch

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
jt.flags.use_cuda = 1
torch.cuda.set_device(rank)
if not torch.distributed.is_initialized():
    torch.distributed.init_process_group(backend="nccl", rank=rank, world_size=world_size)

try:
    with jt.flag_scope(lazy_execution=1, auto_flush_ops=16, auto_flush_bytes=0):
        # 1) Create an older pending collective `c0` AND a collective `c1` sharing
        #    unfinished input `x` with a rank-0-only scalar check `flag.item()`.
        a = jt.full((32, 32), float(rank + 1), dtype="float32")
        b = jt.full((32, 32), 2.0, dtype="float32")
        x = a + b
        y = jt.full((32, 32), float(rank + 10), dtype="float32") + 1.0
        c0 = jt.distributed.all_reduce(y, op="sum")
        c1 = jt.distributed.all_reduce(x, op="sum")
        w = jt.ones((32, 32), dtype="float32")
        z = jt.matmul(c1, w)

        if rank == 0:
            # Triggers run_sync({flag}, device_sync=True, weak_sync=True):
            # - top_weak_sync must skip older collective roots `c0` and `z`
            # - build_exec_plan must NOT walk forward along `x._outputs` into `c1`
            flag = (x.sum() > 0)
            assert bool(flag.item()) is True
            # Rank-0-only heuristic flushes must also skip collective-dependent roots.
            jt.core._flush_pending_non_kept()
            jt.core._flush_at_module_boundary()

        # Now both ranks explicitly sync the collectives in lockstep.
        c0_val = float(c0.mean().item())
        z_val = float(z.mean().item())
        assert abs(c0_val - 23.0) < 1e-4, f"unexpected c0={c0_val}"
        assert abs(z_val - 224.0) < 1e-4, f"unexpected z={z_val}"

        # 2) Unexecuted (garbage-collected) collective op must release tracking so
        #    auto_flush resumes normally afterwards.
        dead = jt.distributed.all_reduce(jt.ones((8, 8), dtype="float32"), op="sum")
        del dead
        gc.collect()

        jt.sync_all(True)
        before = int(jt.flags.exec_called)
        p = jt.ones((64, 64), dtype="float32")
        q = jt.ones((64, 64), dtype="float32")
        for _ in range(40):
            p = jt.matmul(p * 0.01, q)
        after = int(jt.flags.exec_called)
        assert after > before, f"auto_flush failed to resume after collective teardown: {before} -> {after}"
        p.sync()
finally:
    torch.distributed.destroy_process_group()
'''
        _run_2gpu_script(script, timeout=90.0)

    @unittest.skipUnless(_nccl_2gpu_available(), "2 CUDA GPUs required")
    def test_fetch_op_does_not_bridge_or_widen_pending_collectives(self):
        script = r'''
import os
import jittor as jt
import torch

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
jt.flags.use_cuda = 1
torch.cuda.set_device(rank)
if not torch.distributed.is_initialized():
    torch.distributed.init_process_group(backend="nccl", rank=rank, world_size=world_size)

try:
    with jt.flag_scope(lazy_execution=1, auto_flush_ops=16, auto_flush_bytes=0):
        # Case A: Shared unfinished Var `x` has BOTH a queued FetchOp (`NodeFlags::_fetch`)
        # AND an older pending collective consumer `c_shared`. A rank-0-only weak_sync
        # readout (`flag.item()`) must NOT pull `c_shared` via `x._outputs`.
        a = jt.full((32, 32), float(rank + 1), dtype="float32")
        b = jt.full((32, 32), 2.0, dtype="float32")
        x = a + b
        fetched_x = []
        jt.fetch(x, lambda arr: fetched_x.append(float(arr.mean())))
        c_shared = jt.distributed.all_reduce(x, op="sum")
        c_other = jt.distributed.all_reduce(
            jt.full((32, 32), float(rank + 10), dtype="float32") + 1.0, op="sum"
        )

        if rank == 0:
            flag = (x.sum() > 0)
            assert bool(flag.item()) is True

        # Now both ranks explicitly sync in identical order (`c_other` then `c_shared`).
        # If rank 0 had launched `c_shared` during `flag.item()`, rank 0's `c_shared` (3.0)
        # would match rank 1's `c_other` (12.0) and corrupt the result to 15.0!
        v_other = float(c_other.mean().item())
        v_shared = float(c_shared.mean().item())
        assert abs(v_other - 23.0) < 1e-4, f"unexpected c_other={v_other}"
        assert abs(v_shared - 7.0) < 1e-4, f"unexpected c_shared={v_shared}"
        jt.sync_all(True)
        assert fetched_x and abs(fetched_x[0] - float(rank + 3)) < 1e-4

        # Case B: Multi-var FetchOp `jt.fetch([x2, c_linked], cb)` bridges non-collective
        # `x2` to pending collective `c_linked`. A rank-0-only flush or auto_flush on
        # downstream `y2 = matmul(x2, w)` must see the FetchOp bridge and skip it.
        x2 = jt.full((32, 32), float(rank + 5), dtype="float32") + 1.0
        c_linked = jt.distributed.all_reduce(
            jt.full((32, 32), float(rank + 20), dtype="float32") + 1.0, op="sum"
        )
        c_first = jt.distributed.all_reduce(
            jt.full((32, 32), float(rank + 30), dtype="float32") + 1.0, op="sum"
        )
        fetched_pair = []
        jt.fetch(
            x2,
            c_linked,
            lambda a_arr, b_arr: fetched_pair.append((float(a_arr.mean()), float(b_arr.mean()))),
        )
        w = jt.ones((32, 32), dtype="float32")
        y2 = jt.matmul(x2, w)

        if rank == 0:
            # Must skip `y2` because collecting `y2` -> `x2` -> FetchOp -> `c_linked`!
            jt.core._flush_pending_non_kept()
            jt.core._flush_at_module_boundary()
            u = (jt.ones((4, 4), dtype="float32").sum() > 0)
            assert bool(u.item()) is True

        v_first = float(c_first.mean().item())
        v_linked = float(c_linked.mean().item())
        v_y2 = float(y2.mean().item())
        assert abs(v_first - 63.0) < 1e-4, f"unexpected c_first={v_first}"
        assert abs(v_linked - 43.0) < 1e-4, f"unexpected c_linked={v_linked}"
        assert abs(v_y2 - float((rank + 6) * 32)) < 1e-4, f"unexpected y2={v_y2}"
        jt.sync_all(True)
        assert fetched_pair and abs(fetched_pair[0][1] - 43.0) < 1e-4
finally:
    torch.distributed.destroy_process_group()
'''
        _run_2gpu_script(script, timeout=90.0)


if __name__ == "__main__":
    unittest.main()
