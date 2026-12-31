"""Check the tensor request and its padded pool allocation independently."""

import jittor as jt
import numpy as np
import pytest

from _helpers import capability as _test_capability
from jittor import profiling
from jittor._runtime.fallback import forbid_backend_fallbacks


def test_acl_partition_builds_one_full_gradient(request):
    if not _test_capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    data = np.random.default_rng(11).standard_normal((32, 32, 96)).astype(np.float32)
    expected = data.copy()
    expected[:, :, 32:64] *= -2.0
    expected[:, :, 64:96] *= 0.5
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(data.copy()).start_grad()
        x.sync()
        profiling.record_memory_history(context=None, clear_history=True)
        try:
            with jt.profile(device=False, memory=True) as prof:
                q, k, v = x[:, :, :32], x[:, :, 32:64], x[:, :, 64:96]
                loss = (q * q * 0.5).sum() + (k * k * -1.0).sum() + (v * v * 0.25).sum()
                gx = jt.grad(loss, x)
                gx.sync()
            snapshot = profiling.memory_snapshot()
        finally:
            profiling.record_memory_history(None)
        assert gx.location() == "device"
        # Trace entries use the requested size. The live block includes the
        # ACL safety margin and pool alignment. Tie both to the result address.
        allocations = [ev for trace in snapshot["device_traces"] for ev in trace
                       if ev["action"] == "alloc" and ev["size"] == data.nbytes]
        assert len(allocations) == 1
        addr = allocations[0]["addr"]
        assert addr == gx._storage_address
        block, = [b for segment in snapshot["segments"] for b in segment["blocks"]
                  if b["address"] == addr and b["state"] == "active_allocated"]
        assert block["requested_size"] == data.nbytes
        assert block["size"] >= data.nbytes
        recorded = [ev for ev in prof.result.memory.events
                    if ev["kind"] == 0 and ev["bytes"] == block["size"]]
        assert len(recorded) == 1
        request.node.user_properties.extend([
            ("requested_bytes", data.nbytes),
            ("pool_block_bytes", block["size"]),
        ])
        np.testing.assert_allclose(gx.numpy(), expected, rtol=1e-5, atol=1e-5)
