"""Regression tests for DDP CUDA device context and deferred NCCL bootstrap."""

from datetime import timedelta
import os
import socket
import subprocess
import tempfile
import textwrap

import numpy as np
import pytest
import torch

from _helpers.child_process import PYTHON, child_env


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_ddp_device_ids_sets_current_cuda_device_in_init_and_forward():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")

    seen_devices = []

    class ParameterAndBufferModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32))
            self.register_buffer("offset", torch.tensor([1.0], dtype=torch.float32))

        def forward(self, x):
            seen_devices.append(torch.cuda.current_device())
            return x * self.scale + self.offset

    class BufferOnlyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("offset", torch.tensor([3.0], dtype=torch.float32))

        def forward(self, x):
            seen_devices.append(torch.cuda.current_device())
            return x + self.offset

    torch.cuda.set_device(0)
    try:
        model = ParameterAndBufferModule().to("cuda:1")
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[1])
        x = torch.tensor([4.0], dtype=torch.float32, device="cuda:0")
        out = ddp(x)
        assert seen_devices[-1] == 1
        assert torch.cuda.current_device() == 0
        assert out.device.index == 1
        np.testing.assert_allclose(out.detach().cpu().numpy(), [9.0])

        buf_only = BufferOnlyModule().to("cuda:1")
        ddp_buf = torch.nn.parallel.DistributedDataParallel(buf_only, device_ids=[1])
        out_buf = ddp_buf(torch.tensor([5.0], dtype=torch.float32, device="cuda:0"))
        assert seen_devices[-1] == 1
        assert torch.cuda.current_device() == 0
        assert out_buf.device.index == 1
        np.testing.assert_allclose(out_buf.detach().cpu().numpy(), [8.0])
    finally:
        torch.cuda.set_device(0)


_WORKER_SCRIPT = textwrap.dedent("""
    from datetime import timedelta
    import os
    import time
    import numpy as np
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    host = os.environ["TEST_MASTER_ADDR"]
    port = int(os.environ["TEST_MASTER_PORT"])
    target_dev = 1 if rank == 0 else 0

    torch.cuda.set_device(target_dev)
    store = dist.TCPStore(
        host_name=host,
        port=port,
        world_size=2,
        is_master=(rank == 0),
        timeout=timedelta(seconds=2),
    )
    # Omit timeout= and device_id= to test Store-timeout propagation and
    # deferred device preservation when LOCAL_RANK / CUDA_VISIBLE_DEVICES are unset.
    dist.init_process_group(backend="nccl", store=store, rank=rank, world_size=2)
    assert torch.cuda.current_device() == target_dev, (
        f"rank {rank}: current_device={torch.cuda.current_device()} != {target_dev}"
    )

    class TinyLinear(torch.nn.Module):
        def __init__(self, init_val):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([init_val], dtype=torch.float32))

        def forward(self, x):
            assert torch.cuda.current_device() == target_dev
            return x * self.w

    # Deliberately keep current device on 0 before DDP on rank 0? No, rank 0 is
    # already target_dev=1, while rank 1 is target_dev=0; also verify DDP on
    # another current device preserves target_dev inside forward.
    torch.cuda.set_device(0)
    model = TinyLinear(5.0 if rank == 0 else -9.0).to(f"cuda:{target_dev}")
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[target_dev])
    assert torch.cuda.current_device() == 0
    np.testing.assert_allclose(model.w.detach().cpu().numpy(), [5.0], rtol=1e-5, atol=1e-5)

    x = torch.tensor([float(rank + 1)], dtype=torch.float32, device=f"cuda:{target_dev}")
    loss = ddp(x).sum()
    loss.backward()
    # Grad before avg: rank 0 -> 1.0, rank 1 -> 2.0 => mean = 1.5
    np.testing.assert_allclose(model.w.grad.detach().cpu().numpy(), [1.5], rtol=1e-5, atol=1e-5)

    # Normal barrier must succeed cleanly even while caller current_device differs
    # from the NCCL communicator's bound device.
    dist.barrier()
    assert torch.cuda.current_device() == 0

    # Sibling device-less object collective under the same current_device mismatch.
    obj_list = ["hello" if rank == 0 else None]
    dist.broadcast_object_list(obj_list, src=0)
    assert obj_list == ["hello"]
    assert torch.cuda.current_device() == 0

    # Rank 1 skips the second barrier; rank 0 must fail within the Store's 2s timeout.
    if rank == 0:
        t0 = time.monotonic()
        try:
            dist.barrier()
        except RuntimeError:
            elapsed = time.monotonic() - t0
            assert elapsed < 8.0, f"barrier timeout took too long: {elapsed:.2f}s"
        else:
            raise AssertionError("expected RuntimeError when peer skipped barrier")
    else:
        time.sleep(3.0)

    dist.destroy_process_group()
    print(f"RANK_{rank}_OK", flush=True)
""")


def test_auto_init_preserves_preselected_device_and_store_barrier_timeout():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")

    port = _free_port()
    base_env = os.environ.copy()
    base_env["JITTOR_TORCH_SHIM"] = "1"
    base_env["JITTOR_TORCH_DISTRIBUTED_AUTO_INIT"] = "1"
    base_env["JT_BUILD_USE_NCCL"] = "1"
    base_env["JT_BUILD_USE_MPI"] = "0"
    base_env["NCCL_P2P_DISABLE"] = base_env.get("NCCL_P2P_DISABLE", "1")
    base_env["TEST_MASTER_ADDR"] = "127.0.0.1"
    base_env["TEST_MASTER_PORT"] = str(port)
    base_env.pop("LOCAL_RANK", None)
    base_env.pop("JT_NCCL_LOCAL_RANK", None)
    base_env.pop("JT_NCCL_RANK", None)
    base_env.pop("JT_NCCL_WORLD_SIZE", None)
    base_env.pop("JT_NCCL_ROOTINFO_FILE", None)
    base_env.pop("CUDA_VISIBLE_DEVICES", None)

    with tempfile.TemporaryDirectory(prefix="jt_ddp_nccl_") as tmp:
        script_path = os.path.join(tmp, "worker.py")
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write(_WORKER_SCRIPT)

        procs = []
        for rank in (0, 1):
            env = base_env.copy()
            env["RANK"] = str(rank)
            env["WORLD_SIZE"] = "2"
            env["JT_NCCL_ROOTINFO_FILE"] = os.path.join(tmp, "rootinfo.bin")
            # Reuse existing JITTOR_HOME if set, or give each rank an isolated sub-cache
            if "JITTOR_HOME" in base_env:
                env["JITTOR_HOME"] = base_env["JITTOR_HOME"]
            else:
                rhome = os.path.join(tmp, f"home_{rank}")
                os.makedirs(rhome, exist_ok=True)
                env["JITTOR_HOME"] = rhome
            procs.append(subprocess.Popen(
                [PYTHON, script_path],
                env=child_env(env, inherit=False),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ))

        outputs = []
        for rank, proc in enumerate(procs):
            out, err = proc.communicate(timeout=90)
            outputs.append((rank, proc.returncode, out, err))

        for rank, rc, out, err in outputs:
            assert rc == 0, f"rank {rank} failed (rc={rc}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            assert f"RANK_{rank}_OK" in out, f"rank {rank} missing OK:\n{out}\n{err}"
