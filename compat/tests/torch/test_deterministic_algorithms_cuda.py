# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""CUDA deterministic-algorithm policy through ``torch.use_deterministic_algorithms``."""

import unittest

import numpy as np

import jittor as jt
import torch
from _helpers import capability as _test_capability


_HAS_CUDA = _test_capability.check_accelerator("cuda", backend=jt).enabled


@unittest.skipUnless(_HAS_CUDA, "needs CUDA")
class TestDeterministicAlgorithmsCuda(unittest.TestCase):
    def setUp(self):
        self._scope = jt.flag_scope(use_cuda=1)
        self._scope.__enter__()
        self._prev = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(self._restore)

    def _restore(self):
        try:
            torch.use_deterministic_algorithms(self._prev)
        finally:
            self._scope.__exit__(None, None, None)

    def test_policy_toggle_and_guards(self):
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        torch.use_deterministic_algorithms(True)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertTrue(jt.core.backend_deterministic_algorithms_enabled())

        with jt.flag_scope(use_cuda=0):
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(jt.core.backend_deterministic_algorithms_enabled())
            torch.use_deterministic_algorithms(False)
            with self.assertRaises(RuntimeError):
                torch.use_deterministic_algorithms(True)

        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        with self.assertRaises(NotImplementedError):
            torch.use_deterministic_algorithms(True, warn_only=True)
        with self.assertRaises(TypeError):
            torch.use_deterministic_algorithms(1)

        torch.use_deterministic_algorithms(False)
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        self.assertFalse(jt.core.backend_deterministic_algorithms_enabled())

    def test_cublas_matmul_and_linear_repeatable(self):
        rng = np.random.default_rng(20261202)
        x_np = rng.standard_normal((128, 256)).astype("float32")
        w_np = rng.standard_normal((512, 256)).astype("float32")
        b_np = rng.standard_normal((512,)).astype("float32")
        go_np = rng.standard_normal((128, 512)).astype("float32")

        torch.use_deterministic_algorithms(True)
        results = []
        for _ in range(3):
            x = torch.tensor(x_np, device="cuda", requires_grad=True)
            w = torch.tensor(w_np, device="cuda", requires_grad=True)
            b = torch.tensor(b_np, device="cuda", requires_grad=True)
            y = torch.nn.functional.linear(x, w, b)
            (y * torch.tensor(go_np, device="cuda")).sum().backward()
            results.append((
                y.detach().cpu().numpy(),
                x.grad.cpu().numpy(),
                w.grad.cpu().numpy(),
                b.grad.cpu().numpy(),
            ))
        for run in results[1:]:
            # y, x.grad, and w.grad execute through cuBLAS GEMMs (with atomics
            # disabled and timing-based cuBLASLt tuning bypassed) and must be
            # bit-exact across runs. b.grad is a general CUDA reduce(add) over
            # the batch dimension and is verified numerically here.
            for got, ref in zip(run[:3], results[0][:3]):
                np.testing.assert_array_equal(got, ref)
            np.testing.assert_allclose(run[3], results[0][3], rtol=1e-5, atol=1e-5)

        # Pure batched/2-D matmul forward + backward must also be bit-exact.
        mm_runs = []
        for _ in range(3):
            a = torch.tensor(x_np, device="cuda", requires_grad=True)
            b = torch.tensor(w_np.T, device="cuda", requires_grad=True)
            out = torch.matmul(a, b)
            (out * torch.tensor(go_np, device="cuda")).sum().backward()
            mm_runs.append((out.detach().cpu().numpy(), a.grad.cpu().numpy(), b.grad.cpu().numpy()))
        for run in mm_runs[1:]:
            for got, ref in zip(run, mm_runs[0]):
                np.testing.assert_array_equal(got, ref)

    def test_cudnn_conv2d_and_conv3d_repeatable(self):
        rng = np.random.default_rng(20261203)
        torch.use_deterministic_algorithms(True)

        # 2-D float32 and float16 forward + backward (both backend plan and legacy paths).
        for dtype, np_dtype in ((torch.float32, "float32"), (torch.float16, "float16")):
            x_np = rng.standard_normal((4, 64, 16, 16)).astype(np_dtype)
            w_np = rng.standard_normal((64, 64, 3, 3)).astype(np_dtype)
            go_np = rng.standard_normal((4, 64, 16, 16)).astype(np_dtype)
            runs = []
            for _ in range(3):
                x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
                w = torch.tensor(w_np, device="cuda", dtype=dtype, requires_grad=True)
                y = torch.nn.functional.conv2d(x, w, padding=1)
                (y * torch.tensor(go_np, device="cuda", dtype=dtype)).sum().backward()
                runs.append((y.detach().cpu().numpy(), x.grad.cpu().numpy(), w.grad.cpu().numpy()))
            for run in runs[1:]:
                for got, ref in zip(run, runs[0]):
                    np.testing.assert_array_equal(got, ref)

        # 3-D float32 forward + backward (legacy cuDNN conv3d path).
        x3_np = rng.standard_normal((2, 8, 6, 8, 8)).astype("float32")
        w3_np = rng.standard_normal((8, 8, 3, 3, 3)).astype("float32")
        go3_np = rng.standard_normal((2, 8, 6, 8, 8)).astype("float32")
        runs3 = []
        for _ in range(3):
            x = torch.tensor(x3_np, device="cuda", requires_grad=True)
            w = torch.tensor(w3_np, device="cuda", requires_grad=True)
            y = torch.nn.functional.conv3d(x, w, padding=1)
            (y * torch.tensor(go3_np, device="cuda")).sum().backward()
            runs3.append((y.detach().cpu().numpy(), x.grad.cpu().numpy(), w.grad.cpu().numpy()))
        for run in runs3[1:]:
            for got, ref in zip(run, runs3[0]):
                np.testing.assert_array_equal(got, ref)

    def test_sdpa_training_repeatable(self):
        rng = np.random.default_rng(20261204)
        q_np = rng.standard_normal((2, 4, 64, 32)).astype("float32")
        k_np = rng.standard_normal((2, 4, 64, 32)).astype("float32")
        v_np = rng.standard_normal((2, 4, 64, 32)).astype("float32")
        go_np = rng.standard_normal((2, 4, 64, 32)).astype("float32")

        torch.use_deterministic_algorithms(True)
        for dtype in (torch.float32, torch.bfloat16):
            runs = []
            for _ in range(3):
                q = torch.tensor(q_np, device="cuda", dtype=dtype, requires_grad=True)
                k = torch.tensor(k_np, device="cuda", dtype=dtype, requires_grad=True)
                v = torch.tensor(v_np, device="cuda", dtype=dtype, requires_grad=True)
                out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
                (out * torch.tensor(go_np, device="cuda", dtype=dtype)).sum().backward()
                runs.append((
                    out.detach().float().cpu().numpy(),
                    q.grad.float().cpu().numpy(),
                    k.grad.float().cpu().numpy(),
                    v.grad.float().cpu().numpy(),
                ))
            for run in runs[1:]:
                for got, ref in zip(run, runs[0]):
                    np.testing.assert_array_equal(got, ref)


if __name__ == "__main__":
    unittest.main()
