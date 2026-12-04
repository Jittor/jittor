"""Regression tests for Wave 47 Diffusion, Video DiT, and LLM cuBLASLt/cuDNN paths."""

import unittest

import numpy as np

import jittor as jt
import jittor.compat  # noqa: F401
import torch
import torch.nn as nn
import torch.nn.functional as F


def _has_cuda():
    return bool(torch.cuda.is_available())


class TestWave47DiffusionDiTContracts(unittest.TestCase):
    """Host-safe source/policy checks for cuBLASLt and cuDNN capture tuning."""

    def test_lt_linear_capture_floor_covers_medium_half_projections(self):
        from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as lt

        src = lt._source_cublaslt(512, 1280, 1280, "float16", capture=True, act="")
        self.assertIn("jt_lt_check_algo_plans", src)
        self.assertIn("CUBLASLT_REDUCTION_SCHEME_NONE", src)

        src_bf16 = lt._source_cublaslt(2240, 5120, 13824, "bfloat16", capture=False, act="gelu_tanh")
        self.assertIn("jt_lt_check_algo_plans", src_bf16)
        self.assertIn("CUDA_R_16BF", src_bf16)

        src_gemm = lt._gemm_source("fwd", 512, 1536, 12288, "bfloat16",
                                   capture_tuning=True, bf16_inference=True, act="gelu_tanh")
        self.assertIn("jt_lt_check_algo_plans", src_gemm)
        self.assertIn("plain_op", src_gemm)

    def test_lt_algo_plan_search_handles_fixed_stage_kernels(self):
        from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as lt

        self.assertIn("const size_t n_stages = has_stages", lt._HEADER)
        self.assertIn("CUBLASLT_ALGO_CAP_TILE_IDS", lt._HEADER)
        self.assertIn("CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT", lt._HEADER)
        self.assertIn("jt_lt_is_fast_stage", lt._HEADER)
        self.assertIn("CUBLASLT_MATMUL_TILE_128x64", lt._HEADER)
        self.assertIn("CUBLASLT_MATMUL_TILE_128x128", lt._HEADER)


@unittest.skipIf(not _has_cuda(), "CUDA is unavailable")
class TestWave47DiffusionDiTCUDA(unittest.TestCase):
    """GPU numerical parity and capture-replay tests for BF16/FP16 GEMM and Conv2d."""

    def setUp(self):
        self.rng = np.random.default_rng(47)

    def test_bf16_biased_linear_and_gelu_tanh_parity_and_capture(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(512, 1536, bias=True)
                self.fc2 = nn.Linear(1536, 512, bias=True)

            def forward(self, x):
                return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))

        model = Block().to(device="cuda", dtype=torch.bfloat16).eval()
        x_np = self.rng.normal(0.0, 0.2, (1, 512, 512)).astype(np.float32)
        x = torch.from_numpy(x_np).to(device="cuda", dtype=torch.bfloat16)

        # FP32 reference on host
        w1 = model.fc1.weight.detach().float().cpu().numpy()
        b1 = model.fc1.bias.detach().float().cpu().numpy()
        w2 = model.fc2.weight.detach().float().cpu().numpy()
        b2 = model.fc2.bias.detach().float().cpu().numpy()
        x_bf16_f32 = x.detach().float().cpu().numpy()
        h = x_bf16_f32 @ w1.T + b1
        h = 0.5 * h * (1.0 + np.tanh(0.7978845608028654 * (h + 0.044715 * h * h * h)))
        ref = h @ w2.T + b2

        compiled = torch.compile(model, mode="reduce-overhead")
        with torch.no_grad():
            eager_out = model(x).float().cpu().numpy()
            for _ in range(4):
                comp_out = compiled(x)
            torch.cuda.synchronize()
            comp_np = comp_out.float().cpu().numpy()

        np.testing.assert_allclose(eager_out, ref, atol=4e-2, rtol=3e-2)
        np.testing.assert_allclose(comp_np, ref, atol=4e-2, rtol=3e-2)
        replay = compiled.__dict__.get("_replay")
        self.assertIsNotNone(replay)
        self.assertGreaterEqual(replay.stats.get("graph", 0), 1)

    def test_bf16_biasfree_deep_k_and_gelu_capture_parity(self):
        class GatedMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(512, 2048, bias=False)
                self.up = nn.Linear(512, 2048, bias=False)
                self.down = nn.Linear(2048, 512, bias=False)

            def forward(self, x):
                return self.down(F.gelu(self.gate(x), approximate="tanh") * self.up(x))

        model = GatedMLP().to(device="cuda", dtype=torch.bfloat16).eval()
        x_np = self.rng.normal(0.0, 0.2, (1, 512, 512)).astype(np.float32)
        x = torch.from_numpy(x_np).to(device="cuda", dtype=torch.bfloat16)

        with torch.no_grad():
            eager_out = model(x).float().cpu().numpy()
        compiled = torch.compile(model, mode="reduce-overhead")
        with torch.no_grad():
            for _ in range(4):
                comp_out = compiled(x)
            torch.cuda.synchronize()
            comp_np = comp_out.float().cpu().numpy()

        np.testing.assert_allclose(comp_np, eager_out, atol=3e-2, rtol=3e-2)
        replay = compiled.__dict__.get("_replay")
        self.assertIsNotNone(replay)
        self.assertGreaterEqual(replay.stats.get("graph", 0), 1)

    def test_fp16_medium_linear_and_conv_capture_parity_with_cudnn_benchmark_false(self):
        saved_bench = torch.backends.cudnn.benchmark
        self.addCleanup(setattr, torch.backends.cudnn, "benchmark", saved_bench)
        torch.backends.cudnn.benchmark = False

        class TinyUNetStep(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
                self.conv2 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
                self.q_proj = nn.Linear(64, 64, bias=False)
                self.out_proj = nn.Linear(64, 64, bias=True)

            def forward(self, x):
                h = F.silu(self.conv1(x))
                h = self.conv2(h)
                b, c, hh, ww = h.shape
                t = h.permute(0, 2, 3, 1).reshape(b, hh * ww, c)
                t = self.out_proj(self.q_proj(t))
                return t.reshape(b, hh, ww, c).permute(0, 3, 1, 2) + x

        model = TinyUNetStep().to(device="cuda", dtype=torch.float16).eval()
        x = torch.from_numpy(
            self.rng.normal(0.0, 0.2, (2, 64, 32, 32)).astype(np.float32)
        ).to(device="cuda", dtype=torch.float16)

        with torch.no_grad():
            eager_out = model(x).float().cpu().numpy()

        compiled = torch.compile(model, mode="reduce-overhead")
        with torch.no_grad():
            for _ in range(4):
                comp_out = compiled(x)
            torch.cuda.synchronize()
            comp_np = comp_out.float().cpu().numpy()

        np.testing.assert_allclose(comp_np, eager_out, atol=2e-2, rtol=2e-2)
        replay = compiled.__dict__.get("_replay")
        self.assertIsNotNone(replay)
        self.assertGreaterEqual(replay.stats.get("graph", 0), 1)


if __name__ == "__main__":
    unittest.main()
