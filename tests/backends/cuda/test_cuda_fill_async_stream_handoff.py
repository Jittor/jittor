# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Caller-side fills and H2D writes must be visible to the async worker."""

import unittest

import jittor as jt
from _helpers import capability as _test_capability
from _helpers.child_process import run_python_child


# Start a fresh interpreter so another test's Python threads cannot disable
# async execution. A single reduction is the only eligible pending root.
_HANDOFF = r"""
import sys
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1
shape = (1024, 1024)
device = jt.current_device()
ready = jt.ones((1,))
jt.sync_all(True)

def worker_sum(x):
    before = jt.core.async_exec_batches()
    out = x.sum(1)
    # Wait for host submission only, without submitting out ourselves.
    ready.sync(False, False)
    if jt.core.async_exec_batches() == before:
        return None
    assert out.is_finished, "worker did not consume the target buffer"
    return out

with jt.flag_scope(async_execution=1, auto_flush_ops=1, auto_flush_bytes=0,
                   async_min_caller_us=0, auto_graph_replay=0,
                   backend_fallback="error"), jt.no_grad():
    buf = jt.core._cuda_fast_empty(shape, "float32", jt.Var, device)
    assert buf is not None
    host = np.full(shape, 3, dtype=np.float32)
    buf._write_inplace(host)
    warm = worker_sum(buf)
    if warm is None:
        print("NO_WORKER")
        sys.exit(0)
    np.testing.assert_array_equal(warm.numpy(), 3 * shape[1])

    mask = jt.core._cuda_fast_empty(shape, "bool", jt.Var, device)
    assert mask is not None
    results = []
    reused = False
    for i in range(12):
        host.fill(i + 1)
        buf._write_inplace(host)
        results.append((worker_sum(buf), (i + 1) * shape[1]))
        assert buf._try_fill_zero_cuda()
        results.append((worker_sum(buf), 0))

        value = bool(i % 2)
        assert mask._try_fill_bool_cuda(value)
        results.append((worker_sum(mask.float32()), int(value) * shape[1]))

        # Release the only owner of a dirty allocation. device_ptr_ready
        # reads its address without synchronizing the device.
        buf._write_inplace(host)
        address = buf.device_ptr_ready
        del buf
        buf = jt.core._cuda_fast_zeros(shape, "float32", jt.Var, device)
        assert buf is not None
        reused |= buf.device_ptr_ready == address
        results.append((worker_sum(buf), 0))

    assert reused, "fast zeros never reused the dirty allocation"
    for out, expected in results:
        assert out is not None, "target reduction was not submitted to the worker"
        np.testing.assert_array_equal(out.numpy(), expected)
print("HANDOFF_OK")
"""


@unittest.skipIf(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    "No CUDA found",
)
class TestCudaFillAsyncStreamHandoff(unittest.TestCase):
    def test_worker_reads_after_fill_and_write_inplace(self):
        proc = run_python_child(["-c", _HANDOFF], without_torch_mode=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        if "NO_WORKER" in proc.stdout:
            self.skipTest("no core to place the worker on next to this thread")
        self.assertIn("HANDOFF_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
