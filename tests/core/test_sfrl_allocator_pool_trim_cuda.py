"""CUDA regression tests for SFRL cross-class pool trimming and giant-segment protection."""

import os
import textwrap
import pytest
import jittor as jt
from _helpers.child_process import run_child_script

pytestmark = pytest.mark.cuda

_SKIP_EXIT_CODE = 99

_CHILD_PREAMBLE = """
import gc
import sys
import jittor as jt
from jittor.profiling import memory_stats, reset_accumulated_memory_stats

_MIB = 1 << 20
_SKIP_CODE = 99

def _skip(reason):
    print("SKIP:", reason)
    sys.exit(_SKIP_CODE)

if not getattr(jt.compiler, "has_cuda", False):
    _skip("CUDA backend required")

jt.flags.use_cuda = 1
jt.flags.sfrl_trim_before_grow = 1
jt.sync_all(True)
jt.gc()

def _alloc_mib(mib):
    buf = jt.empty((mib, _MIB // 4), dtype="float32")
    buf.sync()
    return buf

def _alloc_kib(kib):
    buf = jt.empty((kib, 256), dtype="float32")
    buf.sync()
    return buf

def _ptr(var):
    return int(var._storage_address)

def _advance_alloc_clock(n):
    for _ in range(n):
        tmp = jt.empty((64,), dtype="float32")
        tmp.sync()
        del tmp

def _mem_info_warm():
    mem_info_fn = getattr(jt.core, "_device_driver_mem_info", None)
    if mem_info_fn is None:
        _skip("_device_driver_mem_info required")
    warm = _alloc_mib(1)
    del warm
    gc.collect()
    jt.sync_all(True)
    jt.gc()
    return mem_info_fn(0)

def _pressure_ballast_mib(free, total, extra_mib=1024):
    target_mib = int((total // 3) // _MIB) + 64
    if free < (target_mib + extra_mib) * _MIB:
        _skip("insufficient free CUDA memory for pressure test")
    return target_mib

def _assert_stats_consistent(st):
    assert st["reserved_bytes.all.current"] == (
        st["reserved_bytes.small_pool.current"] + st["reserved_bytes.large_pool.current"]
    ), st
    assert st["allocated_bytes.all.current"] == (
        st["allocated_bytes.small_pool.current"] + st["allocated_bytes.large_pool.current"]
    ), st
    assert st["segment.all.current"] == (
        st["segment.small_pool.current"] + st["segment.large_pool.current"]
    ), st
    assert st["reserved_bytes.all.current"] >= st["allocated_bytes.all.current"], st
"""


@pytest.fixture(autouse=True)
def _require_cuda():
    if not getattr(jt.compiler, "has_cuda", False):
        pytest.skip("CUDA backend required")
    if os.environ.get("JITTOR_USE_CUDA") == "0":
        pytest.skip("CUDA disabled via JITTOR_USE_CUDA=0")


def _run_isolated(body):
    """Run a test body in a fresh Python child so SFRL `held_high` starts at 0."""
    script = _CHILD_PREAMBLE + "\n" + textwrap.dedent(body)
    env = {"JITTOR_USE_CUDA": "1"}
    res = run_child_script(
        script,
        env=env,
        text=True,
        merge_stderr=True,
        without_torch_mode=True,
    )
    if res.returncode == _SKIP_EXIT_CODE:
        reason = "skipped in child process"
        for line in res.stdout.splitlines():
            if line.startswith("SKIP:"):
                reason = line.split("SKIP:", 1)[1].strip()
                break
        pytest.skip(reason)
    assert res.returncode == 0, f"isolated SFRL child failed (rc={res.returncode}):\n{res.stdout}"


def test_giant_whole_segment_not_split_below_pressure_while_medium_packs():
    """Below 1/3 capacity, giant stranding (>=50% and >=total/32) is skipped while medium segments still pack."""
    _run_isolated("""
        free, total = _mem_info_warm()
        thresh_mib = max(64, int((total // 32) // _MIB))
        giant_mib = ((thresh_mib * 2 + 128 + 1) // 2) * 2
        sub_mib = max(32, ((giant_mib // 4) // 2) * 2)
        if giant_mib * _MIB >= total // 3 or free < (giant_mib + sub_mib + 512) * _MIB:
            _skip("device capacity unsuitable for below-pressure giant-segment test")

        # 1. Giant whole segment: splitting for `sub_mib` strands >=50% and >=total/32 -> skip & preserve whole.
        giant = _alloc_mib(giant_mib)
        giant_ptr = _ptr(giant)
        del giant
        gc.collect()

        persistent = _alloc_mib(sub_mib)
        p_ptr = _ptr(persistent)
        assert not (giant_ptr <= p_ptr < giant_ptr + giant_mib * _MIB), (giant_ptr, p_ptr)

        st = memory_stats()
        _assert_stats_consistent(st)
        assert st["inactive_split_bytes.large_pool.current"] == 0

        reused = _alloc_mib(giant_mib)
        assert _ptr(reused) == giant_ptr
        del persistent, reused
        gc.collect()
        jt.sync_all(True)
        jt.gc()

        # 2. Converse: medium whole segment whose slack is < total/32 packs cleanly below 1/3 capacity.
        med_mib = max(64, ((max(64, thresh_mib // 2)) // 2) * 2)
        piece_mib = max(24, ((med_mib // 3) // 2) * 2)
        if (med_mib - piece_mib) * _MIB < total // 32:
            med = _alloc_mib(med_mib)
            med_ptr = _ptr(med)
            del med
            gc.collect()
            piece = _alloc_mib(piece_mib)
            assert med_ptr <= _ptr(piece) < med_ptr + med_mib * _MIB
            del piece
            gc.collect()
    """)


def test_aged_alternating_giant_and_sub_below_pressure_zero_thrash():
    """Below pressure, aged alternating giant/sub allocations must settle with 0 allocs/frees per cycle."""
    _run_isolated("""
        free, total = _mem_info_warm()
        thresh_mib = max(64, int((total // 32) // _MIB))
        giant_mib = ((thresh_mib * 2 + 256 + 1) // 2) * 2
        sub_mib = max(32, ((giant_mib // 4) // 2) * 2)
        if (giant_mib + sub_mib) * _MIB >= total // 3 or free < (giant_mib + sub_mib + 512) * _MIB:
            _skip("device capacity unsuitable for below-pressure alternating test")

        def _cycle(gap_allocs):
            g = _alloc_mib(giant_mib)
            g_ptr = _ptr(g)
            del g
            gc.collect()
            _advance_alloc_clock(gap_allocs)
            s = _alloc_mib(sub_mib)
            s_ptr = _ptr(s)
            del s
            gc.collect()
            _advance_alloc_clock(gap_allocs)
            return g_ptr, s_ptr

        # Warmup cycle: both size classes settle into cache (Pass 1 protects skipped giant).
        g0, s0 = _cycle(24)
        assert not (g0 <= s0 < g0 + giant_mib * _MIB)

        # Steady state across both kTrimIdle (16) and kTrimIdleCross (64) gaps: zero churn.
        st0 = memory_stats()
        for gap in (24, 24, 72, 72, 72, 72):
            g_ptr, s_ptr = _cycle(gap)
            assert g_ptr == g0
            assert s_ptr == s0
        st1 = memory_stats()
        _assert_stats_consistent(st1)
        assert st1["num_device_alloc"] == st0["num_device_alloc"], (st0, st1)
        assert st1["num_device_free"] == st0["num_device_free"], (st0, st1)
    """)


def test_cross_class_trim_reclaims_cold_shared_and_small_under_pressure():
    """Under pressure (>=1/3 capacity), dedicated misses past held_high reclaim deep-idle shared and small segments."""
    _run_isolated("""
        free, total = _mem_info_warm()
        ballast_mib = _pressure_ballast_mib(free, total, extra_mib=1024)

        ballast = _alloc_mib(ballast_mib)
        reset_accumulated_memory_stats()

        smalls = [_alloc_kib(512) for _ in range(48)]
        shared = [_alloc_mib(8) for _ in range(24)]
        del smalls, shared
        gc.collect()

        st_before = memory_stats()
        assert st_before["reserved_bytes.small_pool.current"] >= 20 * _MIB
        assert st_before["reserved_bytes.large_pool.current"] >= (ballast_mib + 160) * _MIB
        res_before = st_before["reserved_bytes.all.current"]
        frees_before = st_before["num_device_free"]

        # Age init segments past kTrimIdleSmall (256) and kTrimIdleCross (64).
        _advance_alloc_clock(270)

        big = _alloc_mib(384)
        st_after = memory_stats()
        _assert_stats_consistent(st_after)

        assert st_after["num_device_free"] > frees_before
        assert st_after["reserved_bytes.all.current"] < res_before + 256 * _MIB
        assert st_after["reserved_bytes.small_pool.current"] < st_before["reserved_bytes.small_pool.current"]
        del big, ballast
        gc.collect()
    """)


def test_pass2_preserves_small_dedicated_segments_and_respects_63_64_idle_boundary():
    """Pass 2 never defeats Pass 1's kTrimFraction protection for dedicated segments, and obeys the 63/64 age boundary for shared segments."""
    # Part A: alternating dedicated 384 MiB & 32 MiB under pressure past age 64 -> 0 alloc/free.
    _run_isolated("""
        free, total = _mem_info_warm()
        ballast_mib = _pressure_ballast_mib(free, total, extra_mib=1024)
        ballast = _alloc_mib(ballast_mib)

        def _cycle():
            big = _alloc_mib(384)
            big_ptr = _ptr(big)
            del big
            gc.collect()
            _advance_alloc_clock(72)
            small_ded = _alloc_mib(32)
            sd_ptr = _ptr(small_ded)
            del small_ded
            gc.collect()
            _advance_alloc_clock(72)
            return big_ptr, sd_ptr

        # First cycle establishes both dedicated segments in the pool.
        b0, s0 = _cycle()
        b1, s1 = _cycle()
        assert (b1, s1) == (b0, s0)

        # Steady state: Pass 1 protects 32 MiB (32*8 < 384) and Pass 2 ignores dedicated segments.
        st0 = memory_stats()
        for _ in range(5):
            _cycle()
        st1 = memory_stats()
        _assert_stats_consistent(st1)
        assert st1["num_device_alloc"] == st0["num_device_alloc"], (st0, st1)
        assert st1["num_device_free"] == st0["num_device_free"], (st0, st1)
        del ballast
        gc.collect()
    """)

    # Part B: exact 63 vs 64 idle-age boundary for shared-origin segments in Pass 2.
    _run_isolated("""
        free, total = _mem_info_warm()
        ballast_mib = _pressure_ballast_mib(free, total, extra_mib=1280)
        ballast = _alloc_mib(ballast_mib)

        # Warm one small-pool block so advancing the alloc clock hits cached small_blocks
        # without mutating large_blocks or growing held_high unexpectedly.
        _advance_alloc_clock(2)

        # Case 1: age == 63 at trim_before_growing (62 clock allocs + 1 for the 384 MiB alloc).
        shared1 = [_alloc_mib(8) for _ in range(12)]
        del shared1
        gc.collect()
        _advance_alloc_clock(62)

        st0 = memory_stats()
        big1 = _alloc_mib(384)
        st1 = memory_stats()
        _assert_stats_consistent(st1)
        assert st1["num_device_free"] == st0["num_device_free"], (
            f"shared segments aged 63 must not be trimmed by Pass 2: {st0['num_device_free']} -> {st1['num_device_free']}"
        )
        del big1
        gc.collect()
        del ballast
        gc.collect()
    """)

    _run_isolated("""
        free, total = _mem_info_warm()
        ballast_mib = _pressure_ballast_mib(free, total, extra_mib=1280)
        ballast = _alloc_mib(ballast_mib)
        _advance_alloc_clock(2)

        # Case 2: age == 64 at trim_before_growing (63 clock allocs + 1 for the 384 MiB alloc).
        shared2 = [_alloc_mib(8) for _ in range(12)]
        del shared2
        gc.collect()
        _advance_alloc_clock(63)

        st0 = memory_stats()
        big2 = _alloc_mib(384)
        st1 = memory_stats()
        _assert_stats_consistent(st1)
        assert st1["num_device_free"] > st0["num_device_free"], (
            f"shared segments aged 64 must be trimmed by Pass 2: {st0['num_device_free']} -> {st1['num_device_free']}"
        )
        del big2, ballast
        gc.collect()
    """)


def test_shared_miss_preserves_small_pool_and_huge_dedicated():
    """Even under pressure, a 20 MiB shared miss must not raid small_blocks or evict huge dedicated segments."""
    _run_isolated("""
        free, total = _mem_info_warm()
        ballast_mib = _pressure_ballast_mib(free, total, extra_mib=1024)

        ballast = _alloc_mib(ballast_mib)
        reset_accumulated_memory_stats()

        huge = _alloc_mib(448)
        huge_ptr = _ptr(huge)
        smalls = [_alloc_kib(512) for _ in range(48)]
        del huge, smalls
        gc.collect()

        st_before = memory_stats()
        small_before = st_before["reserved_bytes.small_pool.current"]
        frees_before = st_before["num_device_free"]
        assert small_before >= 20 * _MIB

        _advance_alloc_clock(270)

        # Acyclic trimming: shared misses never raid small_blocks or evict dedicated segments.
        shared = _alloc_mib(8)
        st_mid = memory_stats()
        _assert_stats_consistent(st_mid)
        assert st_mid["reserved_bytes.small_pool.current"] >= small_before
        assert st_mid["num_device_free"] == frees_before

        huge2 = _alloc_mib(448)
        assert _ptr(huge2) == huge_ptr
        del shared, huge2, ballast
        gc.collect()
    """)


def test_steady_state_training_cycle_has_zero_device_alloc_or_free():
    """Under pressure, once warmed up, alternating small + shared + dedicated phases must not thrash."""
    _run_isolated("""
        free, total = _mem_info_warm()
        ballast_mib = _pressure_ballast_mib(free, total, extra_mib=1024)

        ballast = _alloc_mib(ballast_mib)

        def _step():
            smalls = [_alloc_kib(512) for _ in range(32)]
            acts = [_alloc_mib(8) for _ in range(12)]
            logits = _alloc_mib(192)
            del logits
            grads = [_alloc_mib(6) for _ in range(8)]
            del smalls, acts, grads
            gc.collect()

        _step()
        _step()

        st0 = memory_stats()
        for _ in range(8):
            _step()
        st1 = memory_stats()
        _assert_stats_consistent(st1)

        assert st1["num_device_alloc"] == st0["num_device_alloc"]
        assert st1["num_device_free"] == st0["num_device_free"]
        del ballast
        gc.collect()
    """)


def test_sfrl_trim_before_grow_flag_zero_disables_trim_and_giant_skip():
    """sfrl_trim_before_grow=0 disables both pre-grow trimming and below-pressure giant-tail rejection."""
    _run_isolated("""
        free, total = _mem_info_warm()
        thresh_mib = max(64, int((total // 32) // _MIB))
        giant_mib = ((thresh_mib * 2 + 128 + 1) // 2) * 2
        sub_mib = max(32, ((giant_mib // 4) // 2) * 2)
        if giant_mib * _MIB >= total // 3 or free < (giant_mib + sub_mib + 512) * _MIB:
            _skip("device capacity unsuitable for flag=0 giant-tail test")

        jt.flags.sfrl_trim_before_grow = 0

        # Part A: below pressure, giant-tail rejection is disabled when flag=0 -> packs into giant.
        giant = _alloc_mib(giant_mib)
        giant_ptr = _ptr(giant)
        del giant
        gc.collect()

        sub = _alloc_mib(sub_mib)
        assert giant_ptr <= _ptr(sub) < giant_ptr + giant_mib * _MIB
        del sub
        gc.collect()
        jt.sync_all(True)
        jt.gc()

        # Part B: under pressure, pre-grow trimming is disabled when flag=0.
        ballast_mib = _pressure_ballast_mib(free, total, extra_mib=1024)
        ballast = _alloc_mib(ballast_mib)
        shared = [_alloc_mib(8) for _ in range(20)]
        del shared
        gc.collect()
        _advance_alloc_clock(270)

        st0 = memory_stats()
        big = _alloc_mib(512)
        st1 = memory_stats()
        _assert_stats_consistent(st1)
        assert st1["num_device_free"] == st0["num_device_free"]
        del big, ballast
        gc.collect()
    """)


def test_stream_filtered_lookup_enforces_giant_tail_protection():
    """Presence of an unrelated foreign-stream block must not let stream-filtered lookup split a giant whole segment."""
    _run_isolated("""
        required = (
            "_cuda_user_stream_create",
            "_cuda_user_stream_destroy",
            "_cuda_user_stream_synchronize",
            "_cuda_user_stream_get_current",
            "_cuda_user_stream_set_current",
        )
        if not all(hasattr(jt.core, name) for name in required):
            _skip("CUDA user stream hooks required")

        free, total = _mem_info_warm()
        thresh_mib = max(64, int((total // 32) // _MIB))
        giant_mib = ((thresh_mib * 2 + 128 + 1) // 2) * 2
        sub_mib = max(32, ((giant_mib // 4) // 2) * 2)
        if (2 * giant_mib + sub_mib + 128) * _MIB >= total // 3 or free < (2 * giant_mib + sub_mib + 512) * _MIB:
            _skip("device capacity unsuitable for stream-filtered giant-tail test")

        s1 = jt.core._cuda_user_stream_create(0)
        prev = jt.core._cuda_user_stream_get_current(0)
        sub = None
        reused = None
        try:
            # Place a tagged foreign-stream block into large_blocks so need_stream_filter() is active.
            jt.core._cuda_user_stream_set_current(0, s1)
            foreign = _alloc_mib(32)
            fy = foreign + 1.0
            fy.sync()
            del fy, foreign
            gc.collect()

            # Switch back to default stream and cache a giant whole segment owned by the requesting stream.
            jt.core._cuda_user_stream_set_current(0, prev)
            giant = _alloc_mib(giant_mib)
            gy = giant + 1.0
            gy.sync()
            giant_ptrs = (_ptr(giant), _ptr(gy))
            del gy, giant
            gc.collect()

            # Requesting `sub_mib` on default stream must still skip the giant whole segment
            # even though stream filtering is active.
            sub = _alloc_mib(sub_mib)
            sub_ptr = _ptr(sub)
            for gp in giant_ptrs:
                assert not (gp <= sub_ptr < gp + giant_mib * _MIB), (gp, sub_ptr)

            reused = _alloc_mib(giant_mib)
            assert _ptr(reused) in giant_ptrs
        finally:
            sub = None
            reused = None
            gc.collect()
            jt.core._cuda_user_stream_synchronize(0, s1)
            jt.core._cuda_user_stream_set_current(0, prev)
            jt.core._cuda_user_stream_destroy(0, s1)
    """)


def test_foreign_stream_whole_segment_never_trimmed_by_default_stream():
    """trim_before_growing must never free whole segments still owned by a foreign CUDA stream."""
    _run_isolated("""
        required = (
            "_cuda_user_stream_create",
            "_cuda_user_stream_destroy",
            "_cuda_user_stream_synchronize",
            "_cuda_user_stream_get_current",
            "_cuda_user_stream_set_current",
        )
        if not all(hasattr(jt.core, name) for name in required):
            _skip("CUDA user stream hooks required")

        free, total = _mem_info_warm()
        ballast_mib = _pressure_ballast_mib(free, total, extra_mib=1280)

        s1 = jt.core._cuda_user_stream_create(0)
        prev = jt.core._cuda_user_stream_get_current(0)
        ballast = None
        main_buf = None
        reused = None
        try:
            ballast = _alloc_mib(ballast_mib)
            jt.core._cuda_user_stream_set_current(0, s1)
            foreign = _alloc_mib(192)
            foreign_ptr = _ptr(foreign)
            y = foreign + 1.0
            y.sync()
            y_ptr = _ptr(y)
            del y, foreign
            gc.collect()

            jt.core._cuda_user_stream_set_current(0, prev)
            _advance_alloc_clock(270)

            st0 = memory_stats()
            main_buf = _alloc_mib(576)
            st1 = memory_stats()
            _assert_stats_consistent(st1)
            assert st1["reserved_bytes.large_pool.current"] >= (ballast_mib + 192 + 576) * _MIB
            assert st1["num_device_free"] == st0["num_device_free"]

            jt.core._cuda_user_stream_set_current(0, s1)
            reused = _alloc_mib(192)
            assert _ptr(reused) in (foreign_ptr, y_ptr)
        finally:
            reused = None
            main_buf = None
            ballast = None
            gc.collect()
            jt.core._cuda_user_stream_synchronize(0, s1)
            jt.core._cuda_user_stream_set_current(0, prev)
            jt.core._cuda_user_stream_destroy(0, s1)
    """)


def test_cuda_graph_capture_reuses_giant_segment_and_never_trims():
    """Active CUDA graph capture must reuse cached giant segments, capture real GPU work, and replay cleanly."""
    _run_isolated("""
        if not getattr(jt.core, "graph_capture_supported", lambda: False)():
            _skip("CUDA graph capture required")

        free, total = _mem_info_warm()
        thresh_mib = max(64, int((total // 32) // _MIB))
        giant_mib = ((thresh_mib * 2 + 128 + 1) // 2) * 2
        sub_mib = max(32, ((giant_mib // 4) // 2) * 2)
        if free < (giant_mib + sub_mib * 2 + 512) * _MIB:
            _skip("insufficient free CUDA memory for graph-capture test")

        with jt.flag_scope(auto_graph_replay=0), jt.no_grad():
            # Warm up the exact add-scalar CUDA kernel on the target shape before capture.
            src = jt.full((sub_mib, _MIB // 4), 2.5, dtype="float32")
            src.sync()
            warm_out = src + 1.0
            warm_out.sync()
            del warm_out
            gc.collect()
            jt.sync_all(True)
            jt.gc()

            # Leave a zero-filled giant whole segment cached and aged past kTrimIdleCross.
            giant = jt.zeros((giant_mib, _MIB // 4), dtype="float32")
            giant.sync()
            giant_ptr = _ptr(giant)
            del giant
            gc.collect()
            _advance_alloc_clock(270)
            jt.sync_all(True)

            st0 = memory_stats()
            assert jt.core.graph_capture_begin(), "expected CUDA graph capture to begin"
            graph = 0
            out = None
            try:
                # Normally `giant_stranding_split` would skip `giant`, but during active graph
                # capture SFRL must reuse the cached segment without cudaMalloc/cudaFree.
                out = src + 1.0
                jt.sync([out], False, False)
                out_ptr = _ptr(out)
                assert giant_ptr <= out_ptr < giant_ptr + giant_mib * _MIB, (giant_ptr, out_ptr)
            finally:
                graph = jt.core.graph_capture_end()

            assert graph != 0, "expected nonzero CUDA graph handle with captured device work"
            try:
                st1 = memory_stats()
                _assert_stats_consistent(st1)
                assert st1["num_device_alloc"] == st0["num_device_alloc"]
                assert st1["num_device_free"] == st0["num_device_free"]

                # Replay the captured graph and verify device output values.
                jt.core.graph_launch(graph)
                jt.sync_all(True)
                assert float(out[0, 0].item()) == 3.5
                assert float(out[-1, -1].item()) == 3.5
            finally:
                jt.core.graph_release(graph)
                out = None
                src = None
                gc.collect()
                jt.sync_all(True)
    """)


def test_near_capacity_headroom_spills_partial_shortfall_into_small_pool():
    """Near device capacity, headroom trimming spills only (shortfall - large_released) into small_blocks."""
    _run_isolated("""
        free, total = _mem_info_warm()
        if free < total * 7 // 8 or free < 4096 * _MIB:
            _skip("requires an idle CUDA device with >= 4 GiB free")

        # Leave ~1344 MiB before cached_large (128 MiB) + cached smalls (384 MiB),
        # so ~832 MiB (1344 - 128 - 384) remains free at the driver. With
        # headroom=min(512 MiB, total/32), a 640 MiB miss has nominal shortfall
        # ~= 320 MiB (1152 - 832): large_blocks releases its exact 128 MiB share
        # (< shortfall) and small_blocks releases only the remaining ~192 MiB
        # shortfall (rounded up to a 1 MiB small segment), leaving ~192 MiB intact.
        ballast_mib = int(free // _MIB) - 1344
        if ballast_mib * _MIB < total * 3 // 4:
            _skip("device capacity too small to exceed 3/4 threshold with 1344 MiB reserve")

        ballast = _alloc_mib(ballast_mib)
        cached_large = _alloc_mib(128)
        smalls = [_alloc_kib(512) for _ in range(768)]
        del cached_large, smalls
        gc.collect()
        jt.sync_all(True)

        avail_before, total_now = jt.core._device_driver_mem_info(0)
        headroom = min(1 << 29, total_now // 32)
        need = 640 * _MIB
        shortfall = need + headroom - avail_before
        if not (128 * _MIB < shortfall < 380 * _MIB):
            _skip(f"driver free memory shifted unexpectedly (shortfall={shortfall // _MIB} MiB)")

        st0 = memory_stats()
        large_before = st0["reserved_bytes.large_pool.current"]
        small_before = st0["reserved_bytes.small_pool.current"]
        retries_before = st0["num_alloc_retries"]
        frees_before = st0["num_device_free"]
        assert small_before >= 380 * _MIB, small_before
        assert large_before >= (ballast_mib + 128) * _MIB, large_before

        large = _alloc_mib(640)
        st1 = memory_stats()
        _assert_stats_consistent(st1)

        # Verify large_blocks released its exact positive 128 MiB share (< shortfall)
        # AND small_blocks released only (shortfall - large_released) < shortfall.
        large_released = (large_before + need) - st1["reserved_bytes.large_pool.current"]
        small_released = small_before - st1["reserved_bytes.small_pool.current"]
        assert large_released == 128 * _MIB, (large_released, shortfall)
        assert 0 < large_released < shortfall, (large_released, shortfall)
        remaining = shortfall - large_released
        assert remaining <= small_released < remaining + _MIB, (small_released, remaining, shortfall, large_released)
        assert st1["reserved_bytes.small_pool.current"] > 0, "expected partial shortfall, not full small_pool drain"
        assert st1["num_device_free"] > frees_before
        assert st1["num_alloc_retries"] == retries_before

        del large, ballast
        gc.collect()
        jt.sync_all(True)
        jt.gc()
    """)


def test_crossing_pressure_boundary_three_dedicated_sizes_zero_thrash():
    """Three recurring sizes crossing device_capacity/3 must settle to zero allocs and frees."""
    _run_isolated("""
        free, total = _mem_info_warm()
        third_mib = int((total // 3) // _MIB)
        # Above 48 GiB, 2048 - 512 MiB no longer reaches total/32. Round
        # the minimum tail up to 2 MiB and shrink ballast by the same amount.
        tail_mib = 2 * ((total // 32 + 2 * _MIB - 1) // (2 * _MIB))
        giant_mib = max(2048, 512 + tail_mib)
        ballast_mib = ((third_mib - giant_mib - 128) // 2) * 2
        needed_mib = ballast_mib + giant_mib + 512 + 256 + 512
        if ballast_mib < 256 or free < needed_mib * _MIB:
            _skip("insufficient CUDA memory to cross the 1/3 pressure boundary")
        held_mib = ballast_mib + giant_mib + 1  # include the clock segment
        assert held_mib * _MIB < total // 3 < (held_mib + 512) * _MIB

        ballast = _alloc_mib(ballast_mib)
        clock_seed = _alloc_mib(1)
        del clock_seed
        gc.collect()

        def _one_cycle():
            ptrs = []
            for sz in (giant_mib, 512, 256):
                buf = _alloc_mib(sz)
                ptrs.append(_ptr(buf))
                del buf
                gc.collect()
                _advance_alloc_clock(72)
            return tuple(ptrs)

        # Warmup cycles let all 3 dedicated segments settle in cache.
        _one_cycle()
        p_giant_0, p512_0, p256_0 = _one_cycle()
        assert not (p_giant_0 <= p512_0 < p_giant_0 + giant_mib * _MIB), (p_giant_0, p512_0)
        assert not (p_giant_0 <= p256_0 < p_giant_0 + giant_mib * _MIB), (p_giant_0, p256_0)
        assert not (p512_0 <= p256_0 < p512_0 + 512 * _MIB), (p512_0, p256_0)

        st0 = memory_stats()
        assert st0["reserved_bytes.all.current"] >= total // 3, st0
        assert st0["reserved_bytes.all.peak"] <= (held_mib + 512 + 256) * _MIB
        for _ in range(4):
            p_giant, p512, p256 = _one_cycle()
            assert (p_giant, p512, p256) == (p_giant_0, p512_0, p256_0)
        st1 = memory_stats()
        _assert_stats_consistent(st1)
        assert st1["num_device_alloc"] == st0["num_device_alloc"], (
            f"reciprocal thrash across pressure boundary: alloc delta={st1['num_device_alloc'] - st0['num_device_alloc']}"
        )
        assert st1["num_device_free"] == st0["num_device_free"], (
            f"reciprocal thrash across pressure boundary: free delta={st1['num_device_free'] - st0['num_device_free']}"
        )

        del ballast
        gc.collect()
        jt.gc()
    """)


def test_stream_filtered_under_pressure_dedicated_pair_zero_thrash():
    """Stream-filtered alternating 384 / 96 MiB under pressure must settle to 0 alloc/free."""
    _run_isolated("""
        required = (
            "_cuda_user_stream_create",
            "_cuda_user_stream_destroy",
            "_cuda_user_stream_synchronize",
            "_cuda_user_stream_get_current",
            "_cuda_user_stream_set_current",
        )
        if not all(hasattr(jt.core, name) for name in required):
            _skip("CUDA user stream hooks required")

        free, total = _mem_info_warm()
        ballast_mib = int((total // 3) // _MIB) + 128
        if free < (ballast_mib + 384 + 96 + 512) * _MIB:
            _skip("requires idle CUDA device to exceed 1/3 pressure threshold")

        s1 = jt.core._cuda_user_stream_create(0)
        prev = jt.core._cuda_user_stream_get_current(0)
        ballast = None
        reused_foreign = None
        try:
            # Put a foreign-stream segment in large_blocks so stream filtering stays active.
            jt.core._cuda_user_stream_set_current(0, s1)
            foreign = _alloc_mib(32)
            fy = foreign + 1.0
            fy.sync()
            foreign_ptrs = (_ptr(foreign), _ptr(fy))
            del fy, foreign
            gc.collect()

            jt.core._cuda_user_stream_set_current(0, prev)
            ballast = _alloc_mib(ballast_mib)

            def _one_cycle():
                a = jt.zeros((384, _MIB // 4), dtype="float32")
                a.sync()
                ap = _ptr(a)
                del a
                gc.collect()
                _advance_alloc_clock(24)
                b = jt.zeros((96, _MIB // 4), dtype="float32")
                b.sync()
                bp = _ptr(b)
                del b
                gc.collect()
                _advance_alloc_clock(24)
                return ap, bp

            _one_cycle()
            ap0, bp0 = _one_cycle()
            assert not (ap0 <= bp0 < ap0 + 384 * _MIB), (ap0, bp0)

            st0 = memory_stats()
            assert st0["reserved_bytes.all.current"] >= total // 3, st0
            for _ in range(4):
                ap, bp = _one_cycle()
                assert (ap, bp) == (ap0, bp0)
            st1 = memory_stats()
            _assert_stats_consistent(st1)
            assert st1["num_device_alloc"] == st0["num_device_alloc"], (
                f"stream-filtered reciprocal thrash: alloc delta={st1['num_device_alloc'] - st0['num_device_alloc']}"
            )
            assert st1["num_device_free"] == st0["num_device_free"], (
                f"stream-filtered reciprocal thrash: free delta={st1['num_device_free'] - st0['num_device_free']}"
            )

            # Confirm foreign-stream block stayed cached & tagged throughout.
            jt.core._cuda_user_stream_set_current(0, s1)
            reused_foreign = _alloc_mib(32)
            assert _ptr(reused_foreign) in foreign_ptrs
        finally:
            reused_foreign = None
            ballast = None
            gc.collect()
            jt.core._cuda_user_stream_synchronize(0, s1)
            jt.core._cuda_user_stream_set_current(0, prev)
            jt.core._cuda_user_stream_destroy(0, s1)
            jt.gc()
    """)
