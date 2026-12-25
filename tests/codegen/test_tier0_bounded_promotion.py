"""Bounded Tier-0 auto-promotion tracking under changing shapes and cache eviction."""

import json
import pytest

from _helpers.capability import check_accelerator
from _helpers.child_process import run_child_script


def _run_child(script: str, extra_env: dict):
    proc = run_child_script(
        script,
        env=extra_env,
        without_torch_mode=True,
        timeout=240,
        merge_stderr=True,
    )
    output = proc.stdout.decode("utf-8", "replace")
    assert proc.returncode == 0, output[-3000:]
    for line in reversed(output.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise AssertionError("Missing RESULT_JSON in child output:\n" + output[-3000:])


BOUNDED_AND_HOT_KEY_SCRIPT = r"""
import json
import numpy as np
import jittor as jt

USE_CUDA = {use_cuda}

with jt.flag_scope(
    use_cuda=USE_CUDA,
    backend_fallback="error",
    auto_flush_ops=0,
    async_flush_ops=0,
), jt.no_grad():
    x_np = np.arange(16, dtype=np.float32)
    x = jt.array(x_np)
    x.sync(True)

    # 1. Warm a hot key twice (threshold=3, so it enters SLRU warm segment without promoting yet).
    hot_opt = {{"FLAGS: -DT0_BOUND_HOT=1 ": 1}}
    for _ in range(2):
        with jt.flag_scope(compile_options=hot_opt):
            y = jt.tanh(x * 1.5 + 0.25)
            y.sync(True)
    s_after_warm = jt.core._jit_tier_stats()

    # 2. Flood 5,000 unique one-shot keys (> 4,096 cap) through Tier-0 auto mode.
    #    Each key is seen only once (hits=1 < threshold=3), so none is promoted,
    #    yet an unbounded hit_counts map would grow to >5,000 entries.
    max_tracked = 0
    max_in_flight = 0
    max_suppressed = 0
    for batch in range(100):
        outs = []
        for j in range(50):
            i = batch * 50 + j
            with jt.flag_scope(compile_options={{"FLAGS: -DT0_COLD_FLOOD_%d=1 " % i: 1}}):
                outs.append((x + 1.0) * 2.0)
        jt.sync(outs, True)
        if (batch + 1) % 20 == 0:
            st = jt.core._jit_tier_stats()
            max_tracked = max(max_tracked, st[6])
            max_in_flight = max(max_in_flight, st[7])
            max_suppressed = max(max_suppressed, st[8])
    s_after_flood = jt.core._jit_tier_stats()
    max_tracked = max(max_tracked, s_after_flood[6])
    max_in_flight = max(max_in_flight, s_after_flood[7])
    max_suppressed = max(max_suppressed, s_after_flood[8])

    # 3. Third hit on the warm hot key must STILL promote immediately despite
    #    5,000 intervening cold one-shot keys!
    with jt.flag_scope(compile_options=hot_opt):
        y3 = jt.tanh(x * 1.5 + 0.25)
        y3.sync(True)
    jt.core._jit_tier_wait_bg()
    s_after_promote = jt.core._jit_tier_stats()

    # 4. Fourth hit must execute on promoted Tier-1/NVRTC (no extra Tier-0 fused exec).
    with jt.flag_scope(compile_options=hot_opt):
        y4 = jt.tanh(x * 1.5 + 0.25)
        y4.sync(True)
    s_after_hit = jt.core._jit_tier_stats()

    expected = np.tanh(x_np * 1.5 + 0.25)
    np.testing.assert_allclose(y3.numpy(), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(y4.numpy(), expected, rtol=1e-5, atol=1e-6)
    assert jt.core.backend_fallback_count() == 0

    print("RESULT_JSON:" + json.dumps({{
        "s_after_warm": s_after_warm,
        "s_after_flood": s_after_flood,
        "s_after_promote": s_after_promote,
        "s_after_hit": s_after_hit,
        "max_tracked": max_tracked,
        "max_in_flight": max_in_flight,
        "max_suppressed": max_suppressed,
    }}))
"""


WARM_OVERFLOW_AND_SUPPRESSION_SCRIPT = r"""
import json
import numpy as np
import jittor as jt

with jt.flag_scope(use_cuda=0, auto_flush_ops=0, async_flush_ops=0), jt.no_grad():
    x = jt.array(np.arange(16, dtype=np.float32))
    x.sync(True)

    # 1. Saturate the SLRU warm segment (> 2,048 keys each hit twice with threshold=4)
    #    and verify total tracked entries stay strictly bounded <= 4,096.
    max_tracked = 0
    for batch in range(52):
        # Hit each of 50 keys twice (2,600 total unique keys entering warm).
        for _ in range(2):
            outs = []
            for j in range(50):
                i = batch * 50 + j
                with jt.flag_scope(compile_options={"FLAGS: -DT0_WARM_SAT_%d=1 " % i: 1}):
                    outs.append((x + 2.0) * 3.0)
            jt.sync(outs, True)
        max_tracked = max(max_tracked, jt.core._jit_tier_stats()[6])
    s_after_warm_sat = jt.core._jit_tier_stats()

    # 2. Saturate both the in_flight queue (300 > 256 cap in one wave) and the
    #    suppressed table (> 512 distinct failing keys across waves), verifying
    #    in_flight <= 257, suppressed saturates at 512, and in_flight drains to 0.
    max_suppressed = 0
    max_in_flight = 0
    with jt.flag_scope(jit_tier1_threshold=1, log_silent=1):
        key_id = 0
        for wave_size in (300, 300, 100):
            outs = []
            for _ in range(wave_size):
                bad_opt = {"FLAGS: -include /nonexistent_tier0_suppress_%d.h " % key_id: 1}
                key_id += 1
                with jt.flag_scope(compile_options=bad_opt):
                    outs.append((x + 1.0).sin())
            jt.sync(outs, True)
            st = jt.core._jit_tier_stats()
            max_in_flight = max(max_in_flight, st[7])
            max_suppressed = max(max_suppressed, st[8])
            jt.core._jit_tier_wait_bg()
            st2 = jt.core._jit_tier_stats()
            max_suppressed = max(max_suppressed, st2[8])
    s_after_suppress = jt.core._jit_tier_stats()
    max_suppressed = max(max_suppressed, s_after_suppress[8])

    print("RESULT_JSON:" + json.dumps({
        "s_after_warm_sat": s_after_warm_sat,
        "s_after_suppress": s_after_suppress,
        "max_tracked": max_tracked,
        "max_in_flight": max_in_flight,
        "max_suppressed": max_suppressed,
    }))
"""


REPROMOTE_AND_THRESHOLD1_SCRIPT = r"""
import json
import numpy as np
import jittor as jt

with jt.flag_scope(use_cuda=0, jit_cache_size=4, auto_flush_ops=0, async_flush_ops=0), jt.no_grad():
    x_np = np.arange(16, dtype=np.float32)
    x = jt.array(x_np)
    x.sync(True)

    # With threshold=1, hit_counts must not allocate entries and in_flight must drain to 0.
    hot_opt = {"FLAGS: -DT0_REPROMOTE_HOT=1 ": 1}
    with jt.flag_scope(compile_options=hot_opt):
        y1 = jt.sin(x + 0.5) * 2.0
        y1.sync(True)
    jt.core._jit_tier_wait_bg()
    s_first = jt.core._jit_tier_stats()

    # Evict the promoted key from the tiny jit_cache_size=4 table using 6 distinct Tier-1 keys.
    with jt.flag_scope(jit_tier="1"):
        for i in range(6):
            with jt.flag_scope(compile_options={"FLAGS: -DT0_EVICT_%d=1 " % i: 1}):
                e = jt.cos(x + float(i)) + 1.0
                e.sync(True)

    # Re-running the evicted hot key under jit_tier="auto" must re-promote cleanly
    # (an unbounded permanent `enqueued` set previously blocked re-promotion forever).
    with jt.flag_scope(compile_options=hot_opt):
        y2 = jt.sin(x + 0.5) * 2.0
        y2.sync(True)
    jt.core._jit_tier_wait_bg()
    s_second = jt.core._jit_tier_stats()

    # Next hit executes on re-promoted Tier-1 (Tier-0 fused count unchanged).
    with jt.flag_scope(compile_options=hot_opt):
        y3 = jt.sin(x + 0.5) * 2.0
        y3.sync(True)
    s_third = jt.core._jit_tier_stats()

    expected = np.sin(x_np + 0.5) * 2.0
    np.testing.assert_allclose(y1.numpy(), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(y2.numpy(), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(y3.numpy(), expected, rtol=1e-5, atol=1e-6)

    print("RESULT_JSON:" + json.dumps({
        "s_first": s_first,
        "s_second": s_second,
        "s_third": s_third,
    }))
"""


@pytest.mark.parametrize("use_cuda", [0, 1])
def test_tier0_promotion_tables_bounded_and_preserve_hot_keys(use_cuda):
    if use_cuda and not check_accelerator("cuda").enabled:
        pytest.skip("requires CUDA")
    res = _run_child(
        BOUNDED_AND_HOT_KEY_SCRIPT.format(use_cuda=use_cuda),
        {"JT_JIT_TIER": "auto", "JT_JIT_TIER1_THRESHOLD": "3", "JT_USE_NVRTC": "1"},
    )
    assert len(res["s_after_warm"]) == 9
    assert res["s_after_warm"][0] == 2
    assert res["s_after_warm"][3] == 0, f"Should not enqueue before threshold=3: {res}"
    assert res["s_after_flood"][3] == 0, f"One-shot cold keys must not enqueue: {res}"
    assert res["max_tracked"] <= 4096, f"hit_counts exceeded bound: {res}"
    assert res["s_after_flood"][6] == 4096, f"Expected cap saturation at 4096: {res}"
    assert res["max_in_flight"] <= 257, f"in_flight exceeded bound: {res}"
    assert res["max_suppressed"] <= 512, f"suppressed exceeded bound: {res}"
    assert res["s_after_promote"][4] == res["s_after_flood"][4] + 1, (
        f"Warm hot key must still promote on 3rd hit after 5,000 cold keys: {res}"
    )
    assert res["s_after_promote"][7] == 0, f"in_flight must drain to 0 after wait_bg: {res}"
    assert res["s_after_hit"][2] == res["s_after_promote"][2], (
        f"4th call must hit promoted Tier-1 instead of Tier-0: {res}"
    )


def test_tier0_warm_overflow_and_suppressed_table_bounded():
    res = _run_child(
        WARM_OVERFLOW_AND_SUPPRESSION_SCRIPT,
        {"JT_JIT_TIER": "auto", "JT_JIT_TIER1_THRESHOLD": "4", "JT_USE_NVRTC": "0"},
    )
    assert len(res["s_after_warm_sat"]) == 9
    assert res["max_tracked"] <= 4096, f"SLRU hit_counts exceeded 4096 on warm overflow: {res}"
    assert res["s_after_warm_sat"][6] == 2600, f"Expected 2,600 warm+demoted keys tracked: {res}"
    assert res["max_in_flight"] <= 257, f"in_flight exceeded 257 under saturation: {res}"
    assert res["max_suppressed"] <= 512, f"suppressed exceeded 512 bound: {res}"
    assert res["s_after_suppress"][8] == 512, f"Expected suppressed table to saturate at 512: {res}"
    assert res["s_after_suppress"][7] == 0, f"in_flight must drain to 0 after wait_bg: {res}"


def test_tier0_in_flight_clears_and_allows_repromotion_after_cache_eviction():
    res = _run_child(
        REPROMOTE_AND_THRESHOLD1_SCRIPT,
        {"JT_JIT_TIER": "auto", "JT_JIT_TIER1_THRESHOLD": "1", "JT_USE_NVRTC": "0"},
    )
    assert len(res["s_first"]) == 9
    assert res["s_first"][4] >= 1, f"Initial threshold=1 promotion failed: {res}"
    assert res["s_first"][6] == 0, f"threshold=1 must not populate hit_counts: {res}"
    assert res["s_first"][7] == 0, f"in_flight must clear after promotion: {res}"
    assert res["s_second"][4] == res["s_first"][4] + 1, (
        f"Evicted hot key must re-promote cleanly: {res}"
    )
    assert res["s_second"][7] == 0, f"in_flight must clear after re-promotion: {res}"
    assert res["s_third"][2] == res["s_second"][2], (
        f"Call after re-promotion must hit Tier-1: {res}"
    )
