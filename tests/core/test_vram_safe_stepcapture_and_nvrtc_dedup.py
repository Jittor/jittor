# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for dynamic-shape NVRTC dedup, VRAM-safe StepCapture, and lazy grad index."""

import glob
import os
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from jittor import nn
from jittor._runtime.step_capture import (
    StepCapture,
    _cuda_free_and_total_bytes,
    _make_capture_linear_discovery,
    _make_capture_packed_linears,
)
from _helpers.capability import require_accelerator


def _count_jit_so():
    jit_dir = os.path.join(jt.compiler.cache_path, "jit")
    if not os.path.isdir(jit_dir):
        return 0
    return len(glob.glob(os.path.join(jit_dir, "*.so")))


@pytest.mark.cuda
def test_dynamic_shape_4d_strided_dedup_uses_nvrtc():
    """Varying 4D strided/broadcast shapes under auto_compile_shapes_rank=4 reuse NVRTC without nvcc explosion."""
    require_accelerator("cuda")
    rng = np.random.default_rng(20261215)
    with jt.flag_scope(use_cuda=1, use_nvrtc=1, auto_compile_shapes_rank=4):
        jt.sync_all(True)
        so_before = _count_jit_so()
        avail, comp0, _, launch0, _ = jt.core._nvrtc_stats()
        if not avail:
            pytest.skip("NVRTC unavailable on this host")

        nchw_shapes = [
            (2, 32, 12, 12),
            (2, 32, 16, 20),
            (2, 32, 24, 18),
            (2, 32, 28, 28),
            (2, 32, 32, 24),
            (2, 32, 36, 36),
            (2, 32, 40, 32),
            (2, 32, 48, 44),
        ]
        for N, C, H, W in nchw_shapes:
            x_np = rng.standard_normal((N, C, H, W)).astype("float32")
            sc_np = rng.standard_normal((1, C, 1, 1)).astype("float32")
            bi_np = rng.standard_normal((1, C, 1, 1)).astype("float32")
            x = jt.array(x_np)
            sc = jt.array(sc_np)
            bi = jt.array(bi_np)
            jt.sync([x, sc, bi])
            h = x * sc + bi
            y = h * jt.sigmoid(h)
            got = y.numpy()
            ref_h = x_np * sc_np + bi_np
            ref = ref_h / (1.0 + np.exp(-ref_h))
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

        attn_shapes = [
            (2, 4, 64, 32),
            (2, 4, 96, 32),
            (2, 4, 128, 32),
            (2, 4, 160, 32),
            (2, 4, 192, 32),
            (2, 4, 256, 32),
        ]
        for B, H, S, D in attn_shapes:
            q_np = rng.standard_normal((B, H, S, D)).astype("float32")
            b_np = rng.standard_normal((1, H, 1, D)).astype("float32")
            m_np = rng.standard_normal((1, 1, S, 1)).astype("float32")
            q = jt.array(q_np)
            b = jt.array(b_np)
            m = jt.array(m_np)
            jt.sync([q, b, m])
            z = (q + b) * m + 0.5
            got = z.numpy()
            ref = (q_np + b_np) * m_np + 0.5
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

        jt.sync_all(True)
        so_after = _count_jit_so()
        _, comp1, _, launch1, _ = jt.core._nvrtc_stats()

        # Every dynamic shape execution must launch via NVRTC without per-shape .so proliferation.
        total_shapes = len(nchw_shapes) + len(attn_shapes)
        assert launch1 - launch0 >= total_shapes, (
            f"Expected >= {total_shapes} NVRTC launches, got {launch1 - launch0}"
        )
        assert comp1 - comp0 <= 4, (
            f"Expected at most 4 NVRTC compiles across {total_shapes} shapes, got {comp1 - comp0}"
        )
        assert so_after - so_before == 0, (
            f"Expected 0 new nvcc .so artifacts for NVRTC-eligible dynamic 4D ops, got {so_after - so_before}"
        )


@pytest.mark.cuda
def test_explicit_compile_shapes_and_zero_override_respected():
    """Explicit compile_shapes=1 still uses nvcc shape specialization; compile_shapes=0 stays NVRTC-eligible."""
    require_accelerator("cuda")
    rng = np.random.default_rng(20261216)
    with jt.flag_scope(use_cuda=1, use_nvrtc=1, auto_compile_shapes_rank=4):
        avail = jt.core._nvrtc_stats()[0]
        if not avail:
            pytest.skip("NVRTC unavailable on this host")

        x_np = rng.standard_normal((2, 16, 12, 12)).astype("float32")
        sc_np = rng.standard_normal((1, 16, 1, 1)).astype("float32")
        x = jt.array(x_np)
        sc = jt.array(sc_np)
        jt.sync([x, sc])

        # Explicit compile_shapes=0 must not be overwritten by auto_compile_shapes_rank=4
        # and must stay eligible for NVRTC.
        launch_before = jt.core._nvrtc_stats()[3]
        with jt.flag_scope(compile_options={"compile_shapes": 0}):
            y0 = x * sc + 1.25
            got0 = y0.numpy()
        launch_after_zero = jt.core._nvrtc_stats()[3]
        np.testing.assert_allclose(got0, x_np * sc_np + 1.25, rtol=1e-5, atol=1e-5)
        assert launch_after_zero > launch_before, (
            "Explicit compile_shapes=0 should stay eligible for NVRTC"
        )

        # Explicit compile_shapes=1 must bypass NVRTC and preserve shape-baked nvcc key.
        launch_before_one = jt.core._nvrtc_stats()[3]
        with jt.flag_scope(compile_options={"compile_shapes": 1}):
            y1 = x * sc + 2.5
            got1 = y1.numpy()
        launch_after_one = jt.core._nvrtc_stats()[3]
        np.testing.assert_allclose(got1, x_np * sc_np + 2.5, rtol=1e-5, atol=1e-5)
        assert launch_after_one == launch_before_one, (
            "Explicit compile_shapes=1 must bypass NVRTC and respect user compile_options"
        )


@pytest.mark.cuda
def test_step_capture_vram_safe_fence_pool_reclaim_and_shape_switch():
    """StepCapture avoids fake fence_capture peak spikes, reclaims warmup segments on pool reuse, and handles shape switch."""
    require_accelerator("cuda")
    if not jt.core.graph_capture_supported():
        pytest.skip("CUDA graph capture unavailable")

    class ResConvBlock(nn.Module):
        def __init__(self, c=64):
            super().__init__()
            self.g1 = nn.GroupNorm(8, c)
            self.c1 = nn.Conv(c, c, 3, padding=1)
            self.g2 = nn.GroupNorm(8, c)
            self.c2 = nn.Conv(c, c, 3, padding=1)

        def execute(self, x):
            h = self.c1(nn.silu(self.g1(x)))
            h = self.c2(nn.silu(self.g2(h)))
            return x + h

    with jt.flag_scope(use_cuda=1):
        # First create and invalidate a dummy StepCapture so C++ GraphPool object reuse is exercised.
        def dummy_fn(z):
            return nn.relu(z * 2.0 + 1.0)

        dummy_cap = StepCapture(dummy_fn)
        z_in = jt.ones((4, 64, 16, 16), dtype="float32")
        jt.sync([z_in])
        with jt.no_grad():
            for _ in range(5):
                dummy_cap(z_in).sync()
        assert dummy_cap.stats["graph"] > 0
        dummy_cap.invalidate()
        del dummy_cap, z_in
        jt.gc()

        # Build two identical models + optimizers: eager reference vs StepCapture.
        jt.set_global_seed(42)
        m_eager = nn.Sequential(ResConvBlock(64), ResConvBlock(64))
        m_cap = nn.Sequential(ResConvBlock(64), ResConvBlock(64))
        for pe, pc in zip(m_eager.parameters(), m_cap.parameters()):
            pc.assign(pe.detach().clone())
        jt.sync_all(True)

        opt_eager = jt.optim.SGD(m_eager.parameters(), lr=1e-3)
        opt_cap = jt.optim.SGD(m_cap.parameters(), lr=1e-3)

        def make_train_step(model, opt):
            def step(x, target):
                loss = ((model(x) - target) ** 2).mean()
                opt.step(loss)
                return loss.detach().stop_grad()
            return step

        eager_step = make_train_step(m_eager, opt_eager)
        captured_step = StepCapture(make_train_step(m_cap, opt_cap))
        dev = int(jt.core.current_device())

        rng = np.random.default_rng(7)
        peak_replay = 0
        peak_record = 0
        try:
            # 6 steps at shape (4, 64, 32, 32): warmup(0), capture(1), replay(2,3), record+graph(4), graph(5)
            for idx in range(6):
                x_np = rng.standard_normal((4, 64, 32, 32)).astype("float32")
                y_np = rng.standard_normal((4, 64, 32, 32)).astype("float32")
                xe = jt.array(x_np).stop_grad()
                ye = jt.array(y_np).stop_grad()
                xc = jt.array(x_np).stop_grad()
                yc = jt.array(y_np).stop_grad()
                jt.sync([xe, ye, xc, yc])

                with jt.flag_scope(auto_graph_replay=0):
                    le = eager_step(xe, ye)
                    le_val = float(le.item())

                jt.sync_all(True)
                live_before = int(jt.core.device_memory_used(dev))
                jt.core.reset_device_memory_peak(dev)
                lc = captured_step(xc, yc)
                lc_val = float(lc.item())
                jt.sync_all(True)
                step_peak = int(jt.core.device_memory_peak(dev)) - live_before
                if idx == 2:
                    peak_replay = step_peak
                elif idx == 4:
                    peak_record = step_peak
                np.testing.assert_allclose(lc_val, le_val, rtol=1e-4, atol=1e-4)

            assert captured_step.refused is None
            assert captured_step.stats["graph"] >= 2
            # fence_capture must not artificially inflate peak_alloc on the active private graph pool.
            assert peak_record <= peak_replay + (4 << 20), (
                f"Graph recording peak ({peak_record / 2**20:.1f} MiB) exceeded replay peak "
                f"({peak_replay / 2**20:.1f} MiB) by more than 4 MiB"
            )

            # Shape switch must cleanly invalidate, recapture, and preserve numerical parity.
            for idx in range(5):
                x_np = rng.standard_normal((2, 64, 24, 24)).astype("float32")
                y_np = rng.standard_normal((2, 64, 24, 24)).astype("float32")
                xe = jt.array(x_np).stop_grad()
                ye = jt.array(y_np).stop_grad()
                xc = jt.array(x_np).stop_grad()
                yc = jt.array(y_np).stop_grad()
                jt.sync([xe, ye, xc, yc])
                with jt.flag_scope(auto_graph_replay=0):
                    le_val = float(eager_step(xe, ye).item())
                lc_val = float(captured_step(xc, yc).item())
                np.testing.assert_allclose(lc_val, le_val, rtol=1e-4, atol=1e-4)
            assert captured_step.stats["captured"] >= 2
        finally:
            captured_step.invalidate()


@pytest.mark.cuda
def test_step_capture_packed_linears_and_retained_budget():
    """PackedLinears + FP32 transposed weights and graph_bytes strictly respect max_retained_bytes."""
    require_accelerator("cuda")
    if not jt.core.graph_capture_supported():
        pytest.skip("CUDA graph capture unavailable")

    with jt.flag_scope(use_cuda=1):
        free_b, total_b = _cuda_free_and_total_bytes()
        assert total_b > 0 and 0 <= free_b <= total_b

        # Build parallel FP32 biased linears (3 x 256x256 = 768 KiB weights) + 1 standalone (256 KiB).
        x = jt.randn((64, 256), dtype="float32").stop_grad()
        w1 = jt.randn((256, 256), dtype="float32").stop_grad()
        b1 = jt.randn((256,), dtype="float32").stop_grad()
        w2 = jt.randn((256, 256), dtype="float32").stop_grad()
        b2 = jt.randn((256,), dtype="float32").stop_grad()
        w3 = jt.randn((256, 256), dtype="float32").stop_grad()
        b3 = jt.randn((256,), dtype="float32").stop_grad()
        w4 = jt.randn((256, 256), dtype="float32").stop_grad()
        b4 = jt.randn((256,), dtype="float32").stop_grad()
        jt.sync([x, w1, b1, w2, b2, w3, b3, w4, b4])

        disc = _make_capture_linear_discovery([x])
        disc(x, w1, b1)
        disc(x, w2, b2)
        disc(x, w3, b3)
        disc(x + 1.0, w4, b4)  # separate input mark -> standalone fp32_nn candidate
        groups = disc.groups()
        nn_cands = disc.fp32_nn_candidates()
        assert len(groups) == 1
        assert len(nn_cands) >= 1

        # Tight budget (1 MiB) with 256 KiB reserved for private inputs -> <= 768 KiB available.
        tight_cap = 1 << 20
        reserved_in = 256 << 10
        packed = _make_capture_packed_linears(
            groups, nn_cands, max_retained_bytes=tight_cap, reserved_bytes=reserved_in
        )
        assert packed.retained_bytes <= tight_cap - reserved_in, (
            f"retained_bytes={packed.retained_bytes} exceeded budget={tight_cap - reserved_in}"
        )

        # Even tighter budget where reserved_bytes >= max_retained_bytes -> packs nothing.
        packed_zero = _make_capture_packed_linears(
            groups, nn_cands, max_retained_bytes=512 << 10, reserved_bytes=512 << 10
        )
        assert packed_zero.retained_bytes == 0

        # When free VRAM is simulated as tiny (4 MiB), unbounded max_retained_bytes still caps to free//4 (1 MiB).
        with patch("jittor._runtime.step_capture._cuda_free_and_total_bytes", return_value=(4 << 20, 16 << 20)):
            packed_tight_free = _make_capture_packed_linears(groups, nn_cands, max_retained_bytes=None)
            assert packed_tight_free.retained_bytes <= (1 << 20)

        # End-to-end StepCapture with tiny max_retained_bytes skips creating a wasted _GraphPool
        # while still replaying numerically accurately through the executor.
        def linear_block(inp):
            q = nn.linear(inp, w1, b1)
            k = nn.linear(inp, w2, b2)
            v = nn.linear(inp, w3, b3)
            return nn.linear(nn.relu(q + k + v), w4, b4)

        cap_limited = StepCapture(linear_block, max_retained_bytes=4096)
        try:
            with jt.no_grad():
                ref = linear_block(x).numpy()
                for _ in range(5):
                    got = cap_limited(x).numpy()
                    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
            assert cap_limited._pool is None, "Over-budget capture must not allocate a private graph pool"
            assert cap_limited.stats["graph"] == 0
            assert cap_limited._graph_refused is not None
        finally:
            cap_limited.invalidate()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_grad_lazy_consumed_grouped_ops_nongrouped_and_grouped(device):
    """Lazy consumed_grouped_ops works cleanly on large non-grouped graphs and interleaved grouped ops."""
    if device == "cuda":
        require_accelerator("cuda")

    class MultiOutScale(jt.Function):
        def execute(self, a, b):
            return a * 2.0 + b, a - b * 3.0

        def grad(self, g0, g1):
            return g0 * 2.0 + g1, g0 - g1 * 3.0

    with jt.flag_scope(use_cuda=1 if device == "cuda" else 0):
        # 1. Repeated large non-grouped backward graphs (0 OpFlags::_grads ops).
        for step in range(3):
            x = jt.array(np.full((8,), 0.5 + 0.1 * step, dtype="float32")).start_grad()
            y = x
            for _ in range(400):
                y = y * 1.001 + 0.002
            loss = y.sum()
            (gx,) = jt.grad(loss, [x])
            expected = np.full((8,), 1.001 ** 400, dtype="float32")
            np.testing.assert_allclose(gx.numpy(), expected, rtol=1e-4, atol=1e-4)

        # 2. Grouped multi-output / OpFlags::_grads backward graph (jt.Function + conv + layernorm).
        a = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype="float32")).start_grad()
        b = jt.array(np.array([0.5, -1.0, 2.0, 1.5], dtype="float32")).start_grad()
        fn = MultiOutScale()
        o0, o1 = fn(a, b)
        loss_g = (o0 * 3.0).sum() + (o1 * 5.0).sum()
        ga, gb = jt.grad(loss_g, [a, b])
        # d(3*(2a+b) + 5*(a-3b))/da = 6 + 5 = 11; d(...)/db = 3 - 15 = -12
        np.testing.assert_allclose(ga.numpy(), np.full((4,), 11.0, dtype="float32"), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gb.numpy(), np.full((4,), -12.0, dtype="float32"), rtol=1e-5, atol=1e-5)

        # 3. Interleaved non-grouped backward again after grouped backward (verifies clean scratch release).
        x2 = jt.array(np.array([2.0, 3.0, 4.0], dtype="float32")).start_grad()
        y2 = x2
        for _ in range(50):
            y2 = y2 + x2 * 0.5
        (gx2,) = jt.grad(y2.sum(), [x2])
        np.testing.assert_allclose(gx2.numpy(), np.full((3,), 1.0 + 50 * 0.5, dtype="float32"), rtol=1e-5, atol=1e-5)
