"""Regression tests for GraphMutationMutex vs Python GIL lock ordering.

Verifies that releasing and reacquiring the Python GIL while contending for or
suspending ``graph_mutation_mutex()`` never deadlocks with core graph mutation
paths (e.g. ``Node::own_both_liveness`` / ``SetupFreeBuffer``) that acquire
``std::lock_guard<GraphMutationMutex>`` while holding the GIL.
"""

import os

import pytest

from _helpers.child_process import run_python_child


_BACKGROUND_READBACK_SCRIPT = r"""
import queue
import sys
from concurrent.futures import ThreadPoolExecutor
import jittor as jt
import numpy as np
import torch

device = sys.argv[1]
if device == "cuda":
    assert torch.cuda.is_available()

# Warm up kernels on the main thread so the timed stress loop exercises steady
# async batch handover and concurrent host readback.
w = torch.randn(64, 64, device=device, dtype=torch.float32)
buf = torch.zeros(64, 64, device=device, dtype=torch.float32)
for _ in range(3):
    for _ in range(8):
        buf = torch.relu(buf @ w * 0.05 + 0.01)
    _ = buf.cpu().float().numpy()

q = queue.Queue()
saved = []
errors = []


def consumer():
    while True:
        item = q.get()
        if item is None:
            return
        idx, tensor = item
        try:
            arr = tensor.cpu().float().numpy()
            saved.append((idx, float(arr.mean())))
        except BaseException as exc:
            errors.append(exc)
            return


with ThreadPoolExecutor(max_workers=2) as pool:
    fut1 = pool.submit(consumer)
    fut2 = pool.submit(consumer)
    x = torch.ones(64, 64, device=device, dtype=torch.float32) * 0.01
    for step in range(40):
        with torch.no_grad():
            y = x
            acc = torch.zeros(64, 64, device=device, dtype=torch.float32)
            for _ in range(32):
                y = torch.relu(y @ w * 0.05 + 0.01)
                acc += y
                acc[0, 0] = acc[0, 0] + 0.001
            q.put((step, acc))
    q.put(None)
    q.put(None)
    fut1.result()
    fut2.result()

assert not errors, f"consumer errors: {errors}"
assert len(saved) == 40, f"expected 40 saved items, got {len(saved)}"
assert all(np.isfinite(val) for _, val in saved)
print("GRAPH_LOCK_GIL_ORDER_READBACK_OK", device, len(saved))
"""


_CONCURRENT_SYNC_MUTATION_SCRIPT = r"""
import sys
import threading
import jittor as jt
import torch

device = sys.argv[1]
if device == "cuda":
    assert torch.cuda.is_available()

w = torch.randn(128, 128, device=device, dtype=torch.float32) * 0.05
# Warm up kernels before spawning concurrent threads.
for _ in range(3):
    z = torch.relu(w @ w + 0.1)
    _ = float(z.sum().item())

stop = threading.Event()
errors = []
sync_counts = [0, 0]


def sync_worker(slot):
    try:
        x = torch.ones(128, 128, device=device, dtype=torch.float32) * (0.01 * (slot + 1))
        for _ in range(25):
            with torch.no_grad():
                y = x
                for _ in range(12):
                    y = torch.relu(y @ w + 0.01)
                val = float(y.sum().item())
                assert val == val
                if device == "cuda":
                    torch.cuda.synchronize()
                else:
                    jt.sync_all(True)
                sync_counts[slot] += 1
    except BaseException as exc:
        errors.append(("sync", slot, exc))


def mutate_worker():
    try:
        x = torch.ones(64, 64, device=device, dtype=torch.float32) * 0.02
        w_small = w[:64, :64]
        while not stop.is_set():
            with torch.no_grad():
                acc = torch.zeros(64, 64, device=device, dtype=torch.float32)
                for _ in range(16):
                    acc = acc + torch.relu(x @ w_small + 0.01)
                    acc[0, 0] = acc[0, 0] + 0.001
                del acc
    except BaseException as exc:
        errors.append(("mutate", exc))


mut = threading.Thread(target=mutate_worker, daemon=True)
s0 = threading.Thread(target=sync_worker, args=(0,), daemon=True)
s1 = threading.Thread(target=sync_worker, args=(1,), daemon=True)
mut.start()
s0.start()
s1.start()
s0.join()
s1.join()
stop.set()
mut.join()

assert not errors, f"worker errors: {errors}"
assert sync_counts == [25, 25], f"unexpected sync_counts: {sync_counts}"
print("GRAPH_LOCK_GIL_ORDER_SYNC_OK", device, sync_counts)
"""


def _run_child(script, device, marker):
    extra = {"JITTOR_TORCH_SHIM": "1"}
    if device == "cpu":
        extra["JT_USE_CUDA"] = "0"
    proc = run_python_child(
        ["-c", script, device],
        env=extra,
        timeout=60,
        merge_stderr=True,
    )
    assert proc.returncode == 0, f"device={device} rc={proc.returncode}\n{proc.stdout}"
    assert marker in proc.stdout, f"missing marker {marker!r}\n{proc.stdout}"


def test_concurrent_background_readback_no_gil_graph_deadlock_cpu():
    _run_child(
        _BACKGROUND_READBACK_SCRIPT,
        "cpu",
        "GRAPH_LOCK_GIL_ORDER_READBACK_OK cpu 40",
    )


@pytest.mark.skipif(
    os.environ.get("JT_USE_CUDA", "1") == "0",
    reason="CUDA disabled by environment",
)
def test_concurrent_background_readback_no_gil_graph_deadlock_cuda():
    import jittor as jt

    if not jt.has_cuda:
        pytest.skip("CUDA not available")
    _run_child(
        _BACKGROUND_READBACK_SCRIPT,
        "cuda",
        "GRAPH_LOCK_GIL_ORDER_READBACK_OK cuda 40",
    )


def test_concurrent_sync_and_graph_mutation_no_deadlock_cpu():
    _run_child(
        _CONCURRENT_SYNC_MUTATION_SCRIPT,
        "cpu",
        "GRAPH_LOCK_GIL_ORDER_SYNC_OK cpu [25, 25]",
    )


@pytest.mark.skipif(
    os.environ.get("JT_USE_CUDA", "1") == "0",
    reason="CUDA disabled by environment",
)
def test_concurrent_sync_and_graph_mutation_no_deadlock_cuda():
    import jittor as jt

    if not jt.has_cuda:
        pytest.skip("CUDA not available")
    _run_child(
        _CONCURRENT_SYNC_MUTATION_SCRIPT,
        "cuda",
        "GRAPH_LOCK_GIL_ORDER_SYNC_OK cuda [25, 25]",
    )
