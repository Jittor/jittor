"""Regression tests for scalar ArrayOp CPU/CUDA backend flags."""

import numpy as np
import pytest

import jittor as jt
import torch
from _helpers.child_process import run_python_child


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
def test_scalar_array_created_under_cuda_executes_on_cpu_before_first_gpu_launch():
    # Before the first CUDA kernel launches, use_pinned_host_memory() is False.
    # A _force_fuse scalar ArrayOp constructed while use_cuda=1 must keep
    # OpFlags::_cpu so it can still execute when placed onto CPU.
    script = """
import numpy as np
import jittor as jt
import jittor.compat
import torch

jt.flags.use_cuda = 1

# Case 1: standalone float32 scalar ArrayOp consumed by a CPU tensor
s32 = jt.array(1.0)
x32 = torch.arange(0, 8, dtype=torch.float32, device="cpu")
y32 = s32 + x32

# Case 2: float64 scalar ArrayOp consumed by a CPU float64 tensor
with jt.flag_scope(auto_convert_64_to_32=0):
    s64 = jt.array(np.float64(2.5), dtype="float64")
    assert str(s64.dtype) == "float64", f"expected float64 scalar, got {s64.dtype}"
    x64 = torch.arange(0, 8, dtype=torch.float64, device="cpu")
    y64 = s64 + x64

# Case 3: RoPE buffer expression followed by Module.to(cuda)
inv_freq = 1.0 / (1000000.0 ** (
    torch.arange(0, 64, 2, dtype=torch.int64).to(device="cpu", dtype=torch.float32) / 64
))
mod = torch.nn.Module()
mod.register_buffer("inv_freq", inv_freq, persistent=False)
mod.to(device="cuda", dtype=torch.bfloat16)
jt.sync_all(True)

np.testing.assert_allclose(y32.numpy(), np.arange(1, 9, dtype=np.float32))
y64_np = y64.numpy()
assert y64_np.dtype == np.float64, f"expected float64 result, got {y64_np.dtype}"
np.testing.assert_allclose(y64_np, np.arange(0, 8, dtype=np.float64) + 2.5)
expected_rope = 1.0 / (1000000.0 ** (np.arange(0, 64, 2, dtype=np.float32) / 64.0))
np.testing.assert_allclose(
    mod.inv_freq.float().cpu().numpy(), expected_rope, rtol=2e-2, atol=2e-2
)
"""
    proc = run_python_child(
        ["-c", script],
        env={"JT_USE_CUDA": "1", "JITTOR_TORCH_SHIM": "1"},
    )
    assert proc.returncode == 0, (
        f"subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@cuda
def test_scalar_array_cpu_and_unfused_cuda_when_pinned_host_disabled():
    # Disabling use_cuda_host_allocator forces !use_pinned_host_memory() even
    # after CUDA launches. Verify both CPU execution and unfused CUDA execution
    # of scalar ArrayOp (including >=16 consumers where fuser clears _force_fuse).
    with jt.flag_scope(use_cuda=1, use_cuda_host_allocator=0):
        s_cpu = jt.array(3.0)
        x_cpu = torch.arange(0, 4, dtype=torch.float32, device="cpu")
        y_cpu = s_cpu + x_cpu
        jt.sync_all(True)
        np.testing.assert_allclose(y_cpu.numpy(), np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32))

        # Unfused CUDA scalar: 16 distinct CUDA consumers cause fuser.cc to
        # clear _force_fuse and materialize the scalar via ArrayOp::run().
        s_cuda = jt.array(2.5)
        base = torch.arange(0, 4, dtype=torch.float32, device="cuda")
        outs = [base + (s_cuda * float(i + 1)) for i in range(18)]
        jt.sync(outs, True)
        assert str(s_cuda.device).startswith("cuda")
        assert outs[0].device.type == "cuda"
        np.testing.assert_allclose(s_cuda.numpy(), np.float32(2.5))
        np.testing.assert_allclose(
            outs[0].cpu().numpy(), np.arange(0, 4, dtype=np.float32) + 2.5
        )
        np.testing.assert_allclose(
            outs[-1].cpu().numpy(), np.arange(0, 4, dtype=np.float32) + 2.5 * 18.0
        )
