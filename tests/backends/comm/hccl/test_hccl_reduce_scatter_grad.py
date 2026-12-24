"""Reference gradient tests for HCCL AllGather and ReduceScatter ops (2+ Ascend NPUs)."""

import unittest
import numpy as np
import jittor as jt


class TestHcclReduceScatterGrad(unittest.TestCase):
    def _skip_if_no_multi_npu(self):
        is_acl = (
            bool(getattr(getattr(jt, "compiler", None), "has_acl", False))
            and bool(getattr(jt.flags, "use_cuda", 0))
        )
        if not is_acl or (not getattr(jt, "in_mpi", False) and not getattr(jt.compile_extern, "use_hccl", False)):
            self.skipTest("Multi-NPU HCCL runtime required")

    def test_hccl_all_gather_and_reduce_scatter_grads(self):
        self._skip_if_no_multi_npu()
        hops = getattr(jt.compile_extern, "hccl_ops", None)
        if hops is None or not hasattr(hops, "hccl_reduce_scatter"):
            self.skipTest("hccl_ops not initialized")
        x = jt.ones((16,), dtype="float32"); x.start_grad()
        gathered = hops.hccl_all_gather(x)
        gx = jt.grad((gathered * 2.0).sum(), x)
        self.assertEqual(tuple(gx.shape), (16,))
        scattered = hops.hccl_reduce_scatter(gathered)
        gs = jt.grad(scattered.sum(), gathered)
        self.assertEqual(tuple(gs.shape), tuple(gathered.shape))
