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

        # Genuine realized non-contiguous 4D strided views (triggers high_rank_strided=true
        # in FusedOp::prepare_fused_key, directly exercising the !nvrtc_can_compile(this) guard).
        strided_shapes = [
            (2, 8, 24, 16),
            (2, 8, 32, 24),
            (2, 8, 40, 32),
            (2, 8, 48, 20),
            (2, 8, 56, 28),
            (2, 8, 64, 36),
        ]
        for B, C, H, W in strided_shapes:
            base_np = rng.standard_normal((B, C, H, W)).astype("float32")
            base = jt.array(base_np)
            jt.sync([base])
            sliced = base[:, :, ::2, :]
            jt.sync([sliced])
            assert not sliced._storage_is_contiguous(), "expected non-contiguous 4D sliced view"
            out_s = sliced * 1.5 - 0.25
            np.testing.assert_allclose(out_s.numpy(), base_np[:, :, ::2, :] * 1.5 - 0.25, rtol=1e-5, atol=1e-5)

            exp_base_np = rng.standard_normal((B, 1, H // 2, W)).astype("float32")
            exp_base = jt.array(exp_base_np)
            jt.sync([exp_base])
            expanded = exp_base.expand((B, C, H // 2, W))
            jt.sync([expanded])
            assert not expanded._storage_is_contiguous(), "expected non-contiguous 4D expanded view"
            out_e = expanded * 0.75 + 0.125
            ref_e = np.broadcast_to(exp_base_np, (B, C, H // 2, W)) * 0.75 + 0.125
            np.testing.assert_allclose(out_e.numpy(), ref_e, rtol=1e-5, atol=1e-5)

        jt.sync_all(True)
        so_after = _count_jit_so()
        _, comp1, _, launch1, _ = jt.core._nvrtc_stats()

        # Every dynamic shape execution must launch via NVRTC without per-shape .so proliferation.
        total_shapes = len(nchw_shapes) + len(attn_shapes) + 2 * len(strided_shapes)
        assert launch1 - launch0 >= total_shapes, (
            f"Expected >= {total_shapes} NVRTC launches, got {launch1 - launch0}"
        )
        assert comp1 - comp0 <= 8, (
            f"Expected at most 8 NVRTC compiles across {total_shapes} shapes, got {comp1 - comp0}"
        )
        assert so_after - so_before == 0, (
            f"Expected 0 new nvcc .so artifacts for NVRTC-eligible dynamic 4D ops, got {so_after - so_before}"
        )


def test_nvrtc_choices_allowed_parser_edge_cases():
    """Tightened nvrtc_choices_allowed rejects malformed tokens/values and non-zero custom options."""
    fn = jt.core._nvrtc_choices_allowed
    for allowed in (
        "",
        "compile_shapes:0,",
        "compile_shapes:0",
        "FLAGS: -O3 :1,",
        "FLAGS: -O3 :0,",
        "FLAGS: -O2 :0,",
        "compile_shapes:0,FLAGS: -O3 :1,",
        "compile_shapes:0,FLAGS: -O3 :1",
    ):
        assert fn(allowed) is True, f"Expected allowed for {allowed!r}"

    for rejected in (
        "compile_shapes:1,",
        "compile_shapes:1",
        "compile_shapes:-1,",
        "FLAGS: -O2 :1,",
        "compile_shapes:0,unroll:4,",
        ",",
        ",,",
        ",compile_shapes:0,",
        "compile_shapes:0,,",
        "compile_shapes:0,,FLAGS: -O3 :1,",
        "FLAGS: -O3 :,",
        "compile_shapes:,",
        ":0,",
        "FLAGS: -O3 :abc,",
        "FLAGS: -O3 :+,",
        "compile_shapes",
    ):
        assert fn(rejected) is False, f"Expected rejected for {rejected!r}"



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
def test_cuda_free_and_total_bytes_excludes_private_graph_pool_and_handles_unavailable():
    """Native driver mem info excludes private GraphPool reservations (live & cached) and never inflates on error."""
    require_accelerator("cuda")
    if not jt.core.graph_capture_supported():
        pytest.skip("CUDA graph capture unavailable")
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        jt.sync_all(True)
        jt.gc()
        free_before, total = _cuda_free_and_total_bytes()
        assert free_before is not None and total is not None
        assert total > 0 and 0 <= free_before <= total

        # Allocate 64 MiB inside a private GraphPool and verify available VRAM drops by ~64 MiB
        # both while live AND after freeing inside the private pool (unused private segments).
        alloc_bytes = 64 << 20
        pool = jt.core._graph_pool_create()
        try:
            tok = jt.core._graph_pool_scope_begin(pool, True)
            try:
                buf = jt.ones((16, 1024, 1024), dtype="float32")
                jt.sync([buf])
            finally:
                jt.core._graph_pool_scope_end(tok)

            free_live, total_live = _cuda_free_and_total_bytes()
            assert total_live == total
            assert free_before - free_live >= alloc_bytes - (8 << 20), (
                f"Expected ~64 MiB drop while private pool tensor live: "
                f"before={free_before}, live={free_live}"
            )

            # Drop the tensor while keeping the private pool open: its 64 MiB segment now sits
            # in private PoolAllocator.unused_memory and must NOT be counted as globally reclaimable.
            del buf
            jt.sync_all(True)
            pool_used, pool_res, _, _ = jt.core._graph_pool_stats(pool)
            assert pool_used == 0 and pool_res >= alloc_bytes, (
                f"Expected 64 MiB cached inside private pool, got used={pool_used}, res={pool_res}"
            )
            free_cached_private, _ = _cuda_free_and_total_bytes()
            assert free_before - free_cached_private >= alloc_bytes - (8 << 20), (
                f"Private pool unused bytes must not inflate available VRAM: "
                f"before={free_before}, cached_private={free_cached_private}"
            )
        finally:
            jt.core._graph_pool_release(pool)

        jt.sync_all(True)
        jt.gc()
        free_after, _ = _cuda_free_and_total_bytes()
        assert free_after >= free_live + (alloc_bytes - (8 << 20)), (
            f"Expected available VRAM to recover after releasing private pool: "
            f"live={free_live}, after={free_after}"
        )

        # When driver telemetry is unavailable, return (None, None) without inflating to total_cuda_ram.
        with patch.object(jt.core, "_device_driver_mem_info", return_value=[]):
            assert _cuda_free_and_total_bytes() == (None, None)


@pytest.mark.cuda
def test_step_capture_packed_linears_and_retained_budget():
    """PackedLinears + FP32 transposed weights and early/replay pools strictly enforce VRAM & retention budgets."""
    require_accelerator("cuda")
    if not jt.core.graph_capture_supported():
        pytest.skip("CUDA graph capture unavailable")
    from jittor.nn.functional._parallel_linear import parallel_linear_scope

    rng = np.random.default_rng(777)
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        jt.sync_all(True)
        jt.gc()
        free_b, total_b = _cuda_free_and_total_bytes()
        assert free_b is not None and total_b is not None
        assert total_b > 0 and 0 <= free_b <= total_b

        # Build 4 parallel FP32 projections (~1 MiB each = 4 MiB total) + 1 standalone projection.
        x = jt.array(rng.standard_normal((64, 512)).astype("float32"))
        w1 = jt.array(rng.standard_normal((512, 512)).astype("float32"))
        b1 = jt.array(rng.standard_normal((512,)).astype("float32"))
        w2 = jt.array(rng.standard_normal((512, 512)).astype("float32"))
        b2 = jt.array(rng.standard_normal((512,)).astype("float32"))
        w3 = jt.array(rng.standard_normal((512, 512)).astype("float32"))
        b3 = jt.array(rng.standard_normal((512,)).astype("float32"))
        w4 = jt.array(rng.standard_normal((512, 512)).astype("float32"))
        b4 = jt.array(rng.standard_normal((512,)).astype("float32"))
        jt.sync([x, w1, b1, w2, b2, w3, b3, w4, b4])

        discovery = _make_capture_linear_discovery([x])
        with jt.no_grad(), parallel_linear_scope(discovery):
            q = nn.linear(x, w1, b1)
            k = nn.linear(x, w2, b2)
            v = nn.linear(x, w3, b3)
            out = nn.linear(nn.relu(q + k + v), w4, b4)
            jt.sync([out])
        groups = discovery.groups()
        nn_cands = discovery.fp32_nn_candidates()
        assert groups or nn_cands

        # Tight max_retained_bytes (1 MiB) with 256 KiB reserved_bytes -> retained <= 768 KiB.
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

        # P1.2: Valid free_bytes == 0 must yield vram_cap == 0 (never fall back to 512 MiB).
        with patch("jittor._runtime.step_capture._cuda_free_and_total_bytes", return_value=(0, 24 << 30)):
            packed_exhausted = _make_capture_packed_linears(groups, nn_cands, max_retained_bytes=None)
            assert packed_exhausted.retained_bytes == 0
            assert not packed_exhausted.by_parameter
            assert packed_exhausted.used_retained_bytes() == 0

        # P1.2: Unavailable telemetry (None, None) conservatively disables speculative packing.
        with patch("jittor._runtime.step_capture._cuda_free_and_total_bytes", return_value=(None, None)):
            packed_unavail = _make_capture_packed_linears(groups, nn_cands, max_retained_bytes=None)
            assert packed_unavail.retained_bytes == 0
            assert not packed_unavail.by_parameter
            assert packed_unavail.used_retained_bytes() == 0

        # P1.3 + Opus M2: Over-budget StepCapture must NEVER allocate/use a private graph pool
        # on calls 2, 3, 4, OR 5 under BOTH high free VRAM (16 GiB) and low free VRAM (2 GiB),
        # even when inputs alone fit within max_retained_bytes while intermediates exceed it.
        x_small = jt.array(rng.standard_normal((4, 64)).astype("float32"))  # 1024 B <= 4096 B
        w_expand = jt.array(rng.standard_normal((4096, 64)).astype("float32"))
        w_proj = jt.array(rng.standard_normal((64, 4096)).astype("float32"))
        jt.sync([x_small, w_expand, w_proj])

        def large_intermediate_block(inp):
            h = nn.relu(nn.linear(inp, w_expand))  # 4 * 4096 * 4 = 64 KiB >> 4096 B
            return nn.linear(h, w_proj)

        dev = int(jt.core.current_device())
        for label, fake_mem in (("high_vram", (16 << 30, 24 << 30)), ("low_vram", (2 << 30, 24 << 30))):
            jt.sync_all(True)
            jt.gc()
            priv_before = max(
                0,
                int(jt.core.device_memory_reserved(dev))
                - int(jt.core.device_memory_used(dev))
                - int(jt.core._device_global_unused_memory(dev)),
            )
            cap_limited = StepCapture(large_intermediate_block, max_retained_bytes=4096)
            try:
                with jt.no_grad(), patch(
                    "jittor._runtime.step_capture._cuda_free_and_total_bytes",
                    return_value=fake_mem,
                ):
                    ref = large_intermediate_block(x_small).numpy()
                    for call_idx in range(1, 6):
                        got = cap_limited(x_small).numpy()
                        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
                        priv_now = max(
                            0,
                            int(jt.core.device_memory_reserved(dev))
                            - int(jt.core.device_memory_used(dev))
                            - int(jt.core._device_global_unused_memory(dev)),
                        )
                        assert priv_now <= priv_before, (
                            f"[{label}] call {call_idx}: private pool reserved grew from {priv_before} to {priv_now}"
                        )
                        if call_idx >= 2:
                            assert cap_limited._pool is None, (
                                f"[{label}] call {call_idx}: over-budget capture must not hold a private pool"
                            )
                            assert cap_limited.graph_refused is not None, (
                                f"[{label}] call {call_idx}: expected graph_refused reason to be recorded"
                            )
                            assert "recording would keep" in cap_limited.graph_refused
                            assert cap_limited.stats["graph"] == 0
            finally:
                cap_limited.invalidate()


@pytest.mark.cuda
def test_mixed_biased_and_biasless_packed_linears_budget():
    """Mixed biased + biasless packed linears count synthesized zero-bias bytes uniformly across all accounting."""
    require_accelerator("cuda")
    from jittor.nn.functional._parallel_linear import PackedLinears, parallel_linear_scope

    rng = np.random.default_rng(2026)
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        # 2 FP32 256x256 weights: w1 has bias b1 (256,), w2 has no bias.
        # Actual packed bytes = 2 * (256*256*4) + 2 * (256*4) = 526,336 (includes 1024 B synthesized zero bias).
        x = jt.array(rng.standard_normal((32, 256)).astype("float32"))  # 32 <= rows < 48 -> packed, no FP32 wt transpose
        w1 = jt.array(rng.standard_normal((256, 256)).astype("float32"))
        b1 = jt.array(rng.standard_normal((256,)).astype("float32"))
        w2 = jt.array(rng.standard_normal((256, 256)).astype("float32"))
        jt.sync([x, w1, b1, w2])

        discovery = _make_capture_linear_discovery([x])
        with jt.no_grad(), parallel_linear_scope(discovery):
            y1_ref = nn.linear(x, w1, b1)
            y2_ref = nn.linear(x, w2, None)
            jt.sync([y1_ref, y2_ref])
        groups = discovery.groups()
        assert len(groups) == 1

        exact_bytes = 2 * 256 * 256 * 4 + 2 * 256 * 4  # 526,336
        short_bytes = exact_bytes - 256 * 4             # 525,312 (omits synthesized zero bias)

        # 1 KiB short of synthesized zero-bias cost: must NOT pack in either PackedLinears or _CapturePackedLinears.
        base_short = PackedLinears(groups, short_bytes)
        assert not base_short.by_parameter
        cap_short = _make_capture_packed_linears(groups, (), max_retained_bytes=short_bytes)
        assert not cap_short.by_parameter
        assert cap_short.retained_bytes == 0
        assert cap_short.used_retained_bytes() == 0

        # Exact budget (526,336): packs cleanly, retained_bytes == used_retained_bytes() == exact_bytes, exact parity.
        cap_exact = _make_capture_packed_linears(groups, (), max_retained_bytes=exact_bytes)
        assert len(cap_exact.by_parameter) == 2
        assert cap_exact.retained_bytes == exact_bytes
        with jt.no_grad():
            y1_got = cap_exact(x, w1, b1)
            y2_got = cap_exact(x, w2, None)
            assert y1_got is not None and y2_got is not None
            np.testing.assert_allclose(y1_got.numpy(), y1_ref.numpy(), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(y2_got.numpy(), y2_ref.numpy(), rtol=1e-4, atol=1e-4)
        assert cap_exact.used_retained_bytes() == exact_bytes
        assert cap_exact.used_retained_bytes() == cap_exact.retained_bytes <= exact_bytes


@pytest.mark.cuda
def test_step_capture_over_budget_refusal_clears_on_smaller_shape_and_preserves_record_false():
    """P1.6: Over-budget refusal is capture-scoped and clears on smaller shapes, while record=False persists."""
    require_accelerator("cuda")
    if not jt.core.graph_capture_supported():
        pytest.skip("CUDA graph capture unavailable")

    rng = np.random.default_rng(1616)

    def elem_step(x):
        return nn.relu(x * 1.5 + 0.25)

    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
        x_big = jt.array(rng.standard_normal((512, 512)).astype("float32"))  # 1 MiB >> 64 KiB
        x_small = jt.array(rng.standard_normal((16, 32)).astype("float32"))  # 2 KiB << 64 KiB
        jt.sync([x_big, x_small])
        ref_big = elem_step(x_big).numpy()
        ref_small = elem_step(x_small).numpy()

        runner = StepCapture(elem_step, max_retained_bytes=64 << 10)
        try:
            for _ in range(2):
                got_big = runner(x_big).numpy()
                np.testing.assert_allclose(got_big, ref_big, rtol=1e-5, atol=1e-5)
            assert runner._pool is None
            assert runner.graph_refused is not None and "recording would keep" in runner.graph_refused
            assert runner.stats["graph"] == 0

            for _ in range(7):
                got_small = runner(x_small).numpy()
                np.testing.assert_allclose(got_small, ref_small, rtol=1e-5, atol=1e-5)
            assert runner.graph_refused is None, f"Budget refusal leaked across shape change: {runner.graph_refused}"
            assert runner.stats["graph"] >= 3, f"Expected >= 3 graph launches on small shape, got {runner.stats}"
        finally:
            runner.invalidate()

        # Explicit record=False must remain refused even after switching from oversized to small shapes.
        runner_norec = StepCapture(elem_step, record=False, max_retained_bytes=64 << 10)
        try:
            for _ in range(2):
                np.testing.assert_allclose(runner_norec(x_big).numpy(), ref_big, rtol=1e-5, atol=1e-5)
            for _ in range(7):
                np.testing.assert_allclose(runner_norec(x_small).numpy(), ref_small, rtol=1e-5, atol=1e-5)
            assert runner_norec.stats["graph"] == 0
            assert runner_norec.graph_refused == "recording was turned off"
        finally:
            runner_norec.invalidate()


@pytest.mark.cuda
def test_module_regions_budget_does_not_double_count_private_inputs():
    """P1.7: ModuleRegions accounts feeds once and captures two 1 MiB-in/1 MiB-out regions under a 5 MiB budget."""
    require_accelerator("cuda")
    if not jt.core.graph_capture_supported():
        pytest.skip("CUDA graph capture unavailable")
    from jittor._runtime.module_replay import ModuleRegions

    class _LeafOp(nn.Module):
        def __init__(self, scale, bias):
            super().__init__()
            self.scale = jt.array(np.float32(scale)).stop_grad()
            self.bias = jt.array(np.float32(bias)).stop_grad()

        def execute(self, x):
            return nn.relu(x * self.scale + self.bias)

    class _RegionMod(nn.Module):
        def __init__(self, scale, bias):
            super().__init__()
            self.leaf = _LeafOp(scale, bias)

        def execute(self, x):
            return self.leaf(x)

    rng = np.random.default_rng(1717)
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), jt.no_grad():
        reg1 = _RegionMod(1.25, 0.5)
        reg2 = _RegionMod(0.75, -0.1)
        reg1.eval()
        reg2.eval()
        x = jt.array(rng.standard_normal((256, 1024)).astype("float32"))  # 1 MiB input
        jt.sync([x, reg1.leaf.scale, reg1.leaf.bias, reg2.leaf.scale, reg2.leaf.bias])
        ref = reg2(reg1(x)).numpy()

        stats = {}
        regions = ModuleRegions.__new__(ModuleRegions)
        regions.stats = stats
        stats.update(region_graph=0, region_captured=0, region_replayed=0)
        regions.modules = {}
        regions._composite = {}
        regions._observing = False
        regions._empty_steps = 0
        regions._step_progress = False
        regions.variants = 0
        regions.retained = 0
        regions._pool_scratch = 0
        regions.pool = None
        regions.scalar_types = (type(None), bool, int, float, str)
        regions.precision = lambda: ()
        regions.device = int(jt.core.current_device())
        regions.budget = 5 << 20  # 5 MiB total budget for two 1 MiB-in + 1 MiB-out regions

        def eager(mod, args, kwargs):
            return mod.execute(*args, **kwargs)

        try:
            with patch("jittor._runtime.module_replay._MIN_HOST_TIME", 0.0):
                for _ in range(4):
                    regions.begin_step()
                    h = regions.call(reg1, (x,), {}, eager)
                    y = regions.call(reg2, (h,), {}, eager)
                    regions.end_step()
                    np.testing.assert_allclose(y.numpy(), ref, rtol=1e-5, atol=1e-5)

            assert stats["region_captured"] == 2, f"Expected both regions captured, got stats={stats}, retained={regions.retained}"
            assert stats["region_graph"] >= 4, f"Expected >= 4 CUDA graph launches across 2 regions, got stats={stats}"
            assert regions.retained <= regions.budget, f"retained={regions.retained} exceeded budget={regions.budget}"
            assert regions._pool_scratch == 0, f"Expected 0 fake shared scratch, got {regions._pool_scratch}"
        finally:
            for entry in list(regions.modules.values()):
                for variant in entry[2].values():
                    if hasattr(variant, "step"):
                        variant.step.invalidate()
            regions.modules.clear()
            regions.pool = None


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


@pytest.mark.cuda
def test_nvrtc_fuses_strided_contiguous_read_with_activation():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, use_nvrtc=1, auto_compile_shapes_rank=4,
                       auto_flush_ops=0):
        if not jt.core._nvrtc_stats()[0]:
            pytest.skip("NVRTC unavailable on this host")
        rng = np.random.default_rng(28)
        for depth in (7, 11, 7):
            data = rng.standard_normal((2, depth, 6, 5, 32)).astype("float32")
            x = jt.array(data).sync()
            view = x[:, :, :, :, ::2].sync()
            assert not view._storage_is_contiguous()
            before = jt.core._nvrtc_stats()[3]
            dense = view.contiguous()
            y = dense * jt.sigmoid(dense)
            del dense
            result = y.numpy()
            assert jt.core._nvrtc_stats()[3] > before
            expected = data[:, :, :, :, ::2]
            np.testing.assert_allclose(result, expected / (1 + np.exp(-expected)),
                                       rtol=2e-6, atol=1e-7)
