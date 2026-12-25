# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for DLPack CPU placement, fast_nonzero CUDA graph capture,
zero-base fast_scatter backward after input storage release, and _dynamo.utils."""

import unittest

import numpy as np

import jittor as jt
import torch
import torch.nn as nn


_HAS_CUDA = bool(torch.cuda.is_available() and getattr(jt.compiler, "has_cuda", False))


class TestDataloaderDlpackAndCaptureRegressions(unittest.TestCase):
    def test_dynamo_utils_is_compile_supported_importable(self):
        from torch._dynamo.utils import is_compile_supported

        self.assertFalse(is_compile_supported("cuda"))
        self.assertFalse(is_compile_supported("cpu"))

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_dlpack_cpu_import_and_dataloader_ipc_decode_under_use_cuda(self):
        """Importing a kDLCPU tensor via jt.from_dlpack and wrapping it in
        torch.Tensor(...) (as DataLoader IPC decode_batch does) must succeed
        even while jt.flags.use_cuda == 1."""
        from jittor.compat.torch._dataloader_ipc import decode_batch, encode_batch

        with jt.flag_scope(use_cuda=1):
            arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
            jt_cpu = jt.from_dlpack(arr, copy=False).stop_grad()
            self.assertEqual(jt_cpu.placement_backend, 0)
            wrapped = torch.Tensor(jt_cpu)
            self.assertEqual(wrapped.device.type, "cpu")
            np.testing.assert_array_equal(wrapped.numpy(), arr)

            cpu_t = torch.tensor(arr, device="cpu")
            decoded = decode_batch(encode_batch({"x": cpu_t, "y": torch.tensor([1, 2], dtype=torch.int64)}))
            self.assertEqual(decoded["x"].device.type, "cpu")
            np.testing.assert_array_equal(decoded["x"].numpy(), arr)
            np.testing.assert_array_equal(decoded["y"].numpy(), np.array([1, 2], dtype=np.int64))

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_fast_nonzero_inside_cuda_graph_step_capture(self):
        """torch.nonzero (CUDA fast_nonzero) must hoist into the dynamic host
        prefix so CUDA Graph recording succeeds instead of failing with
        cudaErrorStreamCaptureUnsupported."""
        torch.manual_seed(7)
        lin = nn.Linear(16, 16).cuda()
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, fused=True)
        mask = torch.tensor([True, False, True, True, False, True, True, False], device="cuda")

        def step(x):
            opt.zero_grad(set_to_none=True)
            idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            sel = lin(x).index_select(0, idx)
            loss = (sel * sel).mean()
            loss.backward()
            opt.step()
            return loss

        compiled = torch.compile(step, mode="reduce-overhead")
        rng = np.random.default_rng(7)
        for _ in range(5):
            x = torch.tensor(rng.standard_normal((8, 16)).astype(np.float32), device="cuda")
            loss = compiled(x)
            self.assertTrue(np.isfinite(float(loss.detach().cpu().item())))
        self.assertGreater(
            int(compiled.stats["graph"]), 0,
            msg=f"CUDA graph failed to record with fast_nonzero: stats={compiled.stats} graph_refused={compiled.graph_refused}",
        )

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_fast_gather_and_embedding_backward_after_forward_input_release(self):
        """Zero-base fast_scatter created by fast_gather / fast_embedding backward
        must not depend on forward input storage that has already been released."""
        torch.manual_seed(11)
        base = nn.Parameter(torch.randn(1024, 3, device="cuda"))
        scale = nn.Parameter(torch.randn(1024, 3, device="cuda"))
        idx = torch.randint(0, 1024, (256,), device="cuda", dtype=torch.int64)

        # Intermediate tensor `inter` is gathered via index_select, materialized
        # only through `out`, and its own storage is eligible for release before
        # backward runs `fast_scatter` (matching Gaussian Splatting training).
        inter = base * scale + 0.5
        out = inter.index_select(0, idx)
        jt.sync([out], device_sync=True)
        jt.gc()
        loss = (out * out).sum()
        loss.backward()

        self.assertIsNotNone(base.grad)
        self.assertIsNotNone(scale.grad)
        # Verify exact numerical parity against reference
        b_np = base.detach().cpu().numpy().astype(np.float64)
        s_np = scale.detach().cpu().numpy().astype(np.float64)
        i_np = idx.cpu().numpy()
        inter_np = b_np * s_np + 0.5
        d_inter = np.zeros_like(inter_np)
        np.add.at(d_inter, i_np, 2.0 * inter_np[i_np])
        np.testing.assert_allclose(base.grad.cpu().numpy(), d_inter * s_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(scale.grad.cpu().numpy(), d_inter * b_np, rtol=1e-4, atol=1e-4)

        # Also check gather (mode=0) and take/index_select on embedding backward
        emb_w = nn.Parameter(torch.randn(256, 16, device="cuda"))
        emb_idx = torch.randint(0, 256, (64,), device="cuda", dtype=torch.int64)
        emb_inter = emb_w * 2.0
        emb_out = torch.nn.functional.embedding(emb_idx, emb_inter)
        jt.sync([emb_out], device_sync=True)
        jt.gc()
        (emb_out * emb_out).sum().backward()
        self.assertIsNotNone(emb_w.grad)


if __name__ == "__main__":
    unittest.main()
