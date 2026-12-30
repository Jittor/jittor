"""Regression tests for direct ExecPlanCache verification, FastExtVarMap
(inline / spill / rehash), exact LRU promotion under deterministic quick-hash
collisions, direct-hit vs full-key fallback discrimination, exact Pass 4
(_force_fuse flags2) and Pass 5 (shape_class) mismatch isolation, table growth,
zero Var/Op retention, and strict CUDA peak VRAM parity."""

import gc
import numpy as np
import pytest


_DIRECT_HIT_PROBE = r"""
#pragma once
#include "core/exec_plan.h"
namespace jittor {
// @pyjt(probe_direct_plan_hits)
int64 probe_direct_plan_hits() {
    return exec_plan_cache_direct_hits();
}
}
"""


def _probe(jt):
    import jittor_utils
    return jittor_utils.compile_module(_DIRECT_HIT_PROBE, jt.compiler.cc_flags)


def _stats(probe):
    import jittor as jt
    s = jt.core._exec_plan_cache_stats()
    return {
        "plan_hits": s[0],
        "plan_misses": s[1],
        "plan_bypasses": s[2],
        "plan_entries": s[3],
        "plan_bytes": s[4],
        "seg_wire_hits": s[5],
        "direct_hits": probe.probe_direct_plan_hits(),
    }


@pytest.mark.parametrize("n_ext", [16, 17, 48, 49, 64])
def test_direct_verify_ext_var_map_boundaries_and_alias_miss(n_ext):
    """Exercise FastExtVarMap inline (16), spill (17), load-limit (48), and
    table growth (49/64), asserting direct-verification hits on identical
    topology and misses on external aliasing changes."""
    import jittor as jt

    probe = _probe(jt)
    jt.core._exec_plan_cache_set_config(1, 512, 2048)
    jt.core._exec_plan_cache_clear()
    try:
        with jt.flag_scope(use_cuda=0, lazy_execution=1):
            xs = [
                jt.array(np.full((4, 4), float(i + 1), dtype=np.float32)).sync()
                for i in range(n_ext)
            ]

            def run_chain(inputs):
                acc = inputs[0] + inputs[1]
                for v in inputs[2:]:
                    acc = acc + v
                return (acc * 0.5).numpy()

            ref = run_chain(xs)
            # 1st quick-filter miss, 2nd exact-hash sight, 3rd admit, 4th+5th direct hits
            for _ in range(4):
                np.testing.assert_allclose(run_chain(xs), ref)
            st_before = _stats(probe)
            assert st_before["plan_hits"] >= 2
            assert st_before["direct_hits"] >= 2
            assert st_before["plan_entries"] >= 1

            # Alias last input to first input: identical op/var counts, distinct
            # canonical external-input aliasing -> MUST miss (not falsely hit)!
            aliased = list(xs)
            aliased[-1] = xs[0]
            out_aliased = run_chain(aliased)
            st_after = _stats(probe)
            assert st_after["plan_misses"] > st_before["plan_misses"]
            assert st_after["direct_hits"] == st_before["direct_hits"]
            expected = np.full(
                (4, 4), (sum(range(1, n_ext)) + 1) * 0.5, dtype=np.float32
            )
            np.testing.assert_allclose(out_aliased, expected)
    finally:
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()


def test_deterministic_quick_hash_collision_lru_and_fallback():
    """Construct deterministic quick_hash collisions via independent `node_order`
    flags on successive ops (encoded in PlanOpDesc.flags, omitted from
    quick_hash / PlanHeader) and verify:
      1. Rejected colliding candidate preserves LRU recency (no premature promotion).
      2. Verified colliding candidate promotes the matched resident to MRU.
      3. 6 colliding residents (> kMaxQuickCand=4) hit BOTH direct verification
         (4 direct hits) AND full-key fallback (2 fallback hits).
      4. Secondary quick_buckets table growth (>32 entries -> 64 -> 128)."""
    import jittor as jt

    probe = _probe(jt)
    jt.core._exec_plan_cache_set_config(1, 512, 2048)
    jt.core._exec_plan_cache_clear()
    try:
        with jt.flag_scope(use_cuda=0, lazy_execution=1):
            x = jt.array(np.ones((4, 4), dtype=np.float32)).sync()

            def run_t1(no1=0, no2=0):
                with jt.flag_scope(node_order=no1):
                    t = x + 1.0
                with jt.flag_scope(node_order=no2):
                    t = t * 2.0
                return (t + 3.0).numpy()

            def run_t2():
                return (((x + 1.0) * 2.0 + 3.0) * 4.0).numpy()

            def run_t3():
                return (((x + 1.0) * 2.0 + 3.0) * 4.0 + 5.0).numpy()

            # 1. Rejected colliding candidate MUST NOT promote LRU entry B.
            #    Admit B (T1, no1=1, no2=0), then admit A (T2) -> LRU=[A(MRU), B(LRU)].
            jt.core._exec_plan_cache_set_config(1, 2, 64)
            jt.core._exec_plan_cache_clear()
            for _ in range(3):
                np.testing.assert_allclose(run_t1(1, 0), np.full((4, 4), 7.0, dtype=np.float32))
            for _ in range(3):
                np.testing.assert_allclose(run_t2(), np.full((4, 4), 28.0, dtype=np.float32))
            assert _stats(probe)["plan_entries"] == 2

            # Probe T1 with (2, 0) ONCE: collides quick_hash with B,
            # verify_cached_plan_direct rejects B, and 1st sight is NOT admitted.
            st_pre_rej = _stats(probe)
            np.testing.assert_allclose(run_t1(2, 0), np.full((4, 4), 7.0, dtype=np.float32))
            st_post_rej = _stats(probe)
            assert st_post_rej["plan_hits"] == st_pre_rej["plan_hits"]
            assert st_post_rej["direct_hits"] == st_pre_rej["direct_hits"]
            assert st_post_rej["plan_misses"] > st_pre_rej["plan_misses"]

            # Admit D (T3) -> must evict B (still LRU), leaving A (T2) resident!
            for _ in range(3):
                np.testing.assert_allclose(run_t3(), np.full((4, 4), 33.0, dtype=np.float32))
            assert _stats(probe)["plan_entries"] == 2

            # Calling A (T2) must still be a direct hit (proving B was NOT promoted on reject).
            st_pre_a = _stats(probe)
            np.testing.assert_allclose(run_t2(), np.full((4, 4), 28.0, dtype=np.float32))
            st_post_a = _stats(probe)
            assert st_post_a["direct_hits"] == st_pre_a["direct_hits"] + 1
            assert st_post_a["plan_hits"] == st_pre_a["plan_hits"] + 1

            # 2. Verified colliding candidate MUST promote matched resident A to MRU.
            #    Admit A (T1, 0, 0), then B (T1, 1, 0, SAME quick_hash!) -> [B(MRU), A(LRU)].
            jt.core._exec_plan_cache_set_config(1, 2, 64)
            jt.core._exec_plan_cache_clear()
            for _ in range(3):
                np.testing.assert_allclose(run_t1(0, 0), np.full((4, 4), 7.0, dtype=np.float32))
            for _ in range(3):
                np.testing.assert_allclose(run_t1(1, 0), np.full((4, 4), 7.0, dtype=np.float32))
            assert _stats(probe)["plan_entries"] == 2

            # Direct-hit A -> must promote A to MRU -> [A(MRU), B(LRU)].
            st_pre_hit = _stats(probe)
            np.testing.assert_allclose(run_t1(0, 0), np.full((4, 4), 7.0, dtype=np.float32))
            st_post_hit = _stats(probe)
            assert st_post_hit["direct_hits"] == st_pre_hit["direct_hits"] + 1

            # Admit C (T2) -> must evict B, keeping A resident!
            for _ in range(3):
                np.testing.assert_allclose(run_t2(), np.full((4, 4), 28.0, dtype=np.float32))
            assert _stats(probe)["plan_entries"] == 2

            st_pre_chk = _stats(probe)
            np.testing.assert_allclose(run_t1(0, 0), np.full((4, 4), 7.0, dtype=np.float32))
            st_post_chk = _stats(probe)
            assert st_post_chk["direct_hits"] == st_pre_chk["direct_hits"] + 1

            # 3. Direct verification vs full-key fallback discrimination:
            #    Admit 6 distinct residents sharing IDENTICAL quick_hash (> kMaxQuickCand=4)
            #    via independent node_order on op0 and op1.
            jt.core._exec_plan_cache_set_config(1, 32, 128)
            jt.core._exec_plan_cache_clear()
            combos = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
            for no1, no2 in combos:
                for _ in range(3):
                    np.testing.assert_allclose(
                        run_t1(no1, no2),
                        np.full((4, 4), 7.0, dtype=np.float32),
                    )
            assert _stats(probe)["plan_entries"] == 6

            direct_hits = 0
            fallback_hits = 0
            for no1, no2 in combos:
                before = _stats(probe)
                np.testing.assert_allclose(
                    run_t1(no1, no2),
                    np.full((4, 4), 7.0, dtype=np.float32),
                )
                after = _stats(probe)
                assert after["plan_hits"] == before["plan_hits"] + 1
                if after["direct_hits"] == before["direct_hits"] + 1:
                    direct_hits += 1
                else:
                    fallback_hits += 1
            assert direct_hits == 4
            assert fallback_hits == 2

            # 4. Table growth (>32 admitted plans forces buckets + quick_buckets rehash 64 -> 128)
            jt.core._exec_plan_cache_set_config(1, 128, 512)
            jt.core._exec_plan_cache_clear()
            for depth in range(2, 42):
                for _ in range(4):
                    z = x
                    for _ in range(depth):
                        z = z + 1.0
                    np.testing.assert_allclose(
                        z.numpy(), np.full((4, 4), float(depth + 1), dtype=np.float32)
                    )
            st = _stats(probe)
            assert st["plan_entries"] == 40
            assert st["direct_hits"] >= 40
            assert st["plan_bytes"] <= 32 * 1024 * 1024
    finally:
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()


def test_direct_verify_scalar_chain_rejects_same_rank_tensor():
    """A change in scalar traits must reject the old plan even without broadcasts."""
    import jittor as jt

    probe = _probe(jt)
    jt.core._exec_plan_cache_set_config(1, 512, 2048)
    try:
        with jt.flag_scope(use_cuda=0, lazy_execution=1):
            scalar = np.array([[2.0]], dtype=np.float32)
            matrix = np.arange(6, dtype=np.float32).reshape(2, 3)
            x, y = jt.array(scalar).sync(), jt.array(matrix).sync()
            jt.core._exec_plan_cache_clear()

            def run(v, a):
                np.testing.assert_array_equal(((v * v + v) * v).numpy(), (a * a + a) * a)

            for _ in range(5):
                run(x, scalar)
            warm = _stats(probe)
            assert warm["direct_hits"] >= 2

            run(y, matrix)
            changed = _stats(probe)
            assert changed["plan_misses"] > warm["plan_misses"]
            assert changed["direct_hits"] == warm["direct_hits"]

            for _ in range(4):
                run(y, matrix)
            both = _stats(probe)
            assert both["direct_hits"] >= changed["direct_hits"] + 2
            run(x, scalar)
            assert _stats(probe)["direct_hits"] == both["direct_hits"] + 1
    finally:
        jt.core._exec_plan_cache_clear()


def test_direct_verify_shape_class_tiny_sibling_and_force_fuse_mismatches():
    """Verify verify_cached_plan_direct rejects exact same-topology mismatches in:
      1. Tiny-sibling bit 5 (`num=1` vs `num=8 <= 16` vs `num=64 > 16`).
      2. Pass 5 (`shape_class` for fuse_into_reduce): explicit ReindexOp
         preserving identical op count, op types, ranks, and edges while
         varying ONLY local shape equality (`(4, 8)` vs `(4, 6)`).
      3. Pass 4 (`_force_fuse` `flags2` bit 0): pending 1-element ArrayOp
         (`_force_fuse=1`) feeding two explicit BroadcastToOps with zero
         reduce ops, varying ONLY whether consumer shapes agree (`(4, 8)/(4, 8)`
         vs `(4, 8)/(5, 8)`)."""
    import jittor as jt

    probe = _probe(jt)
    jt.core._exec_plan_cache_set_config(1, 512, 2048)
    jt.core._exec_plan_cache_clear()
    try:
        with jt.flag_scope(use_cuda=0, lazy_execution=1):
            # 1. Tiny-sibling bit 5 mismatch
            def run_sib(x):
                a = x + 1.0
                b = x * 2.0
                return (a + b).numpy()

            x1 = jt.ones((1,), dtype="float32").sync()
            x8 = jt.ones((8,), dtype="float32").sync()
            x64 = jt.ones((64,), dtype="float32").sync()
            for _ in range(3):
                np.testing.assert_allclose(run_sib(x1), np.full((1,), 4.0, dtype=np.float32))
            st1 = _stats(probe)
            np.testing.assert_allclose(run_sib(x8), np.full((8,), 4.0, dtype=np.float32))
            st2 = _stats(probe)
            assert st2["plan_misses"] > st1["plan_misses"]
            assert st2["direct_hits"] == st1["direct_hits"]
            for _ in range(2):
                np.testing.assert_allclose(run_sib(x8), np.full((8,), 4.0, dtype=np.float32))
            st3 = _stats(probe)
            np.testing.assert_allclose(run_sib(x64), np.full((64,), 4.0, dtype=np.float32))
            st4 = _stats(probe)
            assert st4["plan_misses"] > st3["plan_misses"]
            assert st4["direct_hits"] == st3["direct_hits"]

            # 2. Exact Pass 5 (`shape_class`) mismatch using explicit ReindexOp
            #    (OpType::broadcast) -> ReduceOp: identical 3-op topology, ranks,
            #    and descriptors across Pass 1..4; ONLY Pass 5 shape_class differs!
            jt.core._exec_plan_cache_clear()
            x_rc = jt.ones((4, 8), dtype="float32").sync()

            def run_reindex_reduce(out_shape):
                t1 = x_rc + x_rc
                t2 = t1.reindex(out_shape, ["i0", "i1"])
                return t2.sum(dim=-1).numpy()

            for _ in range(4):
                np.testing.assert_allclose(
                    run_reindex_reduce((4, 8)),
                    np.full((4,), 16.0, dtype=np.float32),
                )
            st_r1 = _stats(probe)
            assert st_r1["direct_hits"] >= 1

            # Same 3-op topology & rank-2 non-tiny shapes, differing local shape_class!
            out_r2 = run_reindex_reduce((4, 6))
            st_r2 = _stats(probe)
            assert st_r2["plan_misses"] > st_r1["plan_misses"]
            assert st_r2["direct_hits"] == st_r1["direct_hits"]
            np.testing.assert_allclose(out_r2, np.full((4,), 12.0, dtype=np.float32))

            # 3. Exact Pass 4 (`_force_fuse` `flags2` bit 0) mismatch:
            #    Pending 1-element ArrayOp (`_force_fuse=1`) -> two BroadcastToOps,
            #    ZERO reduce ops (so Pass 5 is inactive). Passes 1..3 are identical;
            #    ONLY Pass 4 `flags2` bit 0 differs between agreeing vs differing
            #    consumer shapes `(4, 8)/(4, 8)` vs `(4, 8)/(5, 8)`!
            jt.core._exec_plan_cache_clear()

            def run_force_fuse_pair(shape2):
                s = jt.array(np.array([2.0], dtype=np.float32))
                b1 = s.broadcast((4, 8))
                b2 = s.broadcast(shape2)
                jt.sync([b1, b2])
                return b1.numpy(), b2.numpy()

            for _ in range(4):
                o1, o2 = run_force_fuse_pair((4, 8))
                np.testing.assert_allclose(o1, np.full((4, 8), 2.0, dtype=np.float32))
                np.testing.assert_allclose(o2, np.full((4, 8), 2.0, dtype=np.float32))
            st_f1 = _stats(probe)
            assert st_f1["direct_hits"] >= 1

            o1_d, o2_d = run_force_fuse_pair((5, 8))
            st_f2 = _stats(probe)
            assert st_f2["plan_misses"] > st_f1["plan_misses"]
            assert st_f2["direct_hits"] == st_f1["direct_hits"]
            np.testing.assert_allclose(o1_d, np.full((4, 8), 2.0, dtype=np.float32))
            np.testing.assert_allclose(o2_d, np.full((5, 8), 2.0, dtype=np.float32))
    finally:
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()


def test_direct_verify_zero_retention_and_cuda_vram_parity():
    """Verify zero live Var/Op retention and strictly <= 0 B CUDA peak VRAM
    delta (both active peak and reserved peak) with resident cache hits."""
    import jittor as jt

    probe = _probe(jt)

    def run_workload(enable_cache, use_cuda, steps=20):
        jt.core._exec_plan_cache_set_config(enable_cache, 512, 2048)
        jt.core._exec_plan_cache_clear()
        jt.sync_all(True)
        gc.collect()
        jt.gc()
        with jt.flag_scope(use_cuda=use_cuda, lazy_execution=1):
            if use_cuda:
                jt.core.reset_device_memory_peak(0)
            x = jt.array(np.ones((64, 64), dtype=np.float32))
            jt.sync([x])
            for _ in range(steps):
                z = x
                for _ in range(4):
                    m = z.mean(-1, keepdims=True)
                    z = jt.nn.relu((z - m) * 0.9 + 0.01)
                jt.sync([z])
                del m, z
            del x
        jt.sync_all(True)
        gc.collect()
        jt.gc()
        peak_alloc = jt.core.device_memory_peak(0) if use_cuda else 0
        peak_res = jt.core.device_memory_reserved_peak(0) if use_cuda else 0
        after_used = jt.core.device_memory_used(0) if use_cuda else 0
        after_vars = jt.number_of_lived_vars()
        after_ops = jt.number_of_lived_ops()
        return after_vars, after_ops, after_used, peak_alloc, peak_res

    try:
        # CPU zero Var/Op retention check
        run_workload(0, use_cuda=0, steps=1)
        base_v = jt.number_of_lived_vars()
        base_o = jt.number_of_lived_ops()
        v_off, o_off, _, _, _ = run_workload(0, use_cuda=0)
        v_on, o_on, _, _, _ = run_workload(1, use_cuda=0)
        st_cpu = _stats(probe)
        assert st_cpu["plan_entries"] > 0
        assert st_cpu["plan_hits"] >= 15
        assert st_cpu["direct_hits"] >= 15
        assert v_on == base_v == v_off
        assert o_on == base_o == o_off

        if jt.has_cuda:
            run_workload(0, use_cuda=1, steps=1)
            base_v_cu = jt.number_of_lived_vars()
            base_o_cu = jt.number_of_lived_ops()
            base_u_cu = jt.core.device_memory_used(0)
            v_off, o_off, u_off, pa_off, pr_off = run_workload(0, use_cuda=1)
            v_on, o_on, u_on, pa_on, pr_on = run_workload(1, use_cuda=1)
            st_cu = _stats(probe)
            assert st_cu["plan_entries"] > 0
            assert st_cu["plan_hits"] >= 15
            assert st_cu["direct_hits"] >= 15
            assert v_on == base_v_cu == v_off
            assert o_on == base_o_cu == o_off
            assert u_on == base_u_cu == u_off
            assert pa_on <= pa_off
            assert pr_on <= pr_off
    finally:
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()
