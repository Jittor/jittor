# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file LICENSE.txt, which is part of this source code package.
# ***************************************************************
"""Correctness, alignment, NaN, tie-break, graph-capture, and scratch-leak tests
for vectorized single-pass and multi-block wide-row CUDA argmax/argmin."""

import unittest
import numpy as np
import jittor as jt
from _helpers import capability as _test_capability


def _has_cuda():
    return _test_capability.check_accelerator("cuda", backend=jt).enabled


def _ref_arg_reduce(arr_np, op, axis=-1):
    idx = np.argmax(arr_np, axis=axis) if op == "max" else np.argmin(arr_np, axis=axis)
    val = np.take_along_axis(arr_np, np.expand_dims(idx, axis=axis), axis=axis)
    val = np.squeeze(val, axis=axis)
    return idx.astype(np.int32), val


def _assert_matches_ref(tc, got_idx, got_val, ref_idx, ref_val, is_float, msg=""):
    np.testing.assert_array_equal(got_idx, ref_idx, err_msg=f"idx mismatch {msg}")
    if is_float:
        np.testing.assert_array_equal(
            np.isnan(got_val), np.isnan(ref_val), err_msg=f"nan mask mismatch {msg}"
        )
        finite = ~np.isnan(ref_val)
        np.testing.assert_array_equal(
            got_val[finite], ref_val[finite], err_msg=f"val mismatch {msg}"
        )
    else:
        np.testing.assert_array_equal(got_val, ref_val, err_msg=f"val mismatch {msg}")


@unittest.skipUnless(_has_cuda(), "CUDA is required")
class TestCudaArgmaxWideRow(unittest.TestCase):
    def test_wide_row_matrix_all_dtypes_and_paths(self):
        """Exercise warp, 1-block, stage2_warp (splits<=32), and stage2_block (splits>32)."""
        rng = np.random.default_rng(20261226)
        shapes = [
            (1, 1),
            (1, 7),
            (1, 17),
            (1, 2049),
            (1, 16385),
            (1, 151936),
            (1, 151937),
            (4, 151936),
            (4, 151937),
            (8, 151936),
            (16, 151936),
            (32, 32769),
            (64, 16385),
            (130, 4099),
        ]
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            # BF16 (quantize through bfloat16 first so numpy reference matches exact BF16 values)
            for b, n in shapes:
                raw_f32 = rng.standard_normal((b, n)).astype(np.float32)
                x = jt.array(raw_f32, dtype="float32").cast("bfloat16")
                exact_np = x.float32().numpy()
                for op in ("max", "min"):
                    idx, val = jt.arg_reduce(x, op, -1, False)
                    ref_i, ref_v = _ref_arg_reduce(exact_np, op, axis=-1)
                    _assert_matches_ref(
                        self, idx.numpy(), val.float32().numpy(), ref_i, ref_v, True,
                        msg=f"bf16 shape={(b, n)} op={op}",
                    )

            # FP16, FP32, FP64
            for np_dt, jt_dt in (
                (np.float16, "float16"),
                (np.float32, "float32"),
                (np.float64, "float64"),
            ):
                for b, n in [(1, 17), (1, 151936), (4, 151937), (8, 32769), (16, 16385), (130, 1025)]:
                    arr = rng.standard_normal((b, n)).astype(np_dt)
                    x = jt.array(arr, dtype=jt_dt)
                    for op in ("max", "min"):
                        idx, val = jt.arg_reduce(x, op, -1, False)
                        ref_i, ref_v = _ref_arg_reduce(arr, op, axis=-1)
                        _assert_matches_ref(
                            self, idx.numpy(), val.numpy(), ref_i, ref_v, True,
                            msg=f"{jt_dt} shape={(b, n)} op={op}",
                        )

            # Integer & bool dtypes
            for np_dt, jt_dt, lo, hi in (
                (np.int32, "int32", -100000, 100000),
                (np.int64, "int64", -10**12, 10**12),
                (np.uint32, "uint32", 0, 100000),
                (np.uint64, "uint64", 0, 10**12),
                (np.int16, "int16", -30000, 30000),
                (np.uint16, "uint16", 0, 60000),
                (np.int8, "int8", -120, 120),
                (np.uint8, "uint8", 0, 250),
                (np.bool_, "bool", 0, 2),
            ):
                for b, n in [(1, 33), (1, 65537), (4, 32769), (8, 16385), (32, 2049)]:
                    arr = rng.integers(lo, hi, size=(b, n), dtype=np_dt)
                    x = jt.array(arr, dtype=jt_dt)
                    for op in ("max", "min"):
                        idx, val = jt.arg_reduce(x, op, -1, False)
                        ref_i, ref_v = _ref_arg_reduce(arr, op, axis=-1)
                        _assert_matches_ref(
                            self, idx.numpy(), val.numpy(), ref_i, ref_v, False,
                            msg=f"{jt_dt} shape={(b, n)} op={op}",
                        )

    def test_first_occurrence_tie_break_across_lanes_and_splits(self):
        """Smallest index must win ties across prolog, same-uint4 lanes, warps, and splits."""
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            # Floating point ties including signed zeros and +/-inf across wide split paths
            for dt_name, is_bf16 in (("bfloat16", True), ("float16", False), ("float32", False), ("float64", False)):
                n = 151937
                base = np.zeros((6, n), dtype=np.float32 if is_bf16 else np.dtype(dt_name))
                # Row 0: all equal zeros -> index 0
                # Row 1: exact max ties inside same uint4 (prolog + body + tail) and min ties
                base[1, 3] = 100.0
                base[1, 5] = 100.0
                base[1, 75001] = 100.0
                base[1, n - 1] = 100.0
                base[1, 1026] = -100.0
                base[1, 1029] = -100.0
                base[1, n - 2] = -100.0
                # Row 2: +/-inf ties across splits
                base[2, 2047] = np.inf
                base[2, 120000] = np.inf
                base[2, 2048] = -np.inf
                base[2, 120001] = -np.inf
                # Row 3: signed zero ties for max (-0.0 at 0 beats +0.0 at 1,90000 by index)
                base[3, :] = -1.0
                base[3, 0] = -0.0
                base[3, 1] = +0.0
                base[3, 90000] = +0.0
                # Row 4: signed zero ties for min (-0.0 at 0 beats +0.0 at 1,90000 by index)
                base[4, :] = +1.0
                base[4, 0] = -0.0
                base[4, 1] = +0.0
                base[4, 90000] = +0.0
                # Row 5: signed zero ties (+0.0 at 0 beats -0.0 at 1,90000 by index)
                base[5, :] = -1.0
                base[5, 0] = +0.0
                base[5, 1] = -0.0
                base[5, 90000] = -0.0

                x = jt.array(base, dtype="float32").cast("bfloat16") if is_bf16 else jt.array(base, dtype=dt_name)
                ref_np = x.float32().numpy() if is_bf16 else base
                for op in ("max", "min"):
                    idx, val = jt.arg_reduce(x, op, -1, False)
                    ref_i, ref_v = _ref_arg_reduce(ref_np, op, axis=-1)
                    got_i = idx.numpy()
                    got_v = val.float32().numpy() if is_bf16 else val.numpy()
                    _assert_matches_ref(self, got_i, got_v, ref_i, ref_v, True,
                                        msg=f"ties {dt_name} {op}")
                    # Verify winning signed-zero signbit is preserved faithfully.
                    if op == "max":
                        self.assertEqual(int(got_i[3]), 0)
                        self.assertTrue(bool(np.signbit(got_v[3])), f"{dt_name} max row3 should keep -0.0")
                        self.assertEqual(int(got_i[5]), 0)
                        self.assertFalse(bool(np.signbit(got_v[5])), f"{dt_name} max row5 should keep +0.0")
                    else:
                        self.assertEqual(int(got_i[4]), 0)
                        self.assertTrue(bool(np.signbit(got_v[4])), f"{dt_name} min row4 should keep -0.0")

            # Integer boundary values (INT_MIN / INT_MAX ties)
            for np_dt, jt_dt in ((np.int32, "int32"), (np.int64, "int64")):
                info = np.iinfo(np_dt)
                arr = np.zeros((2, 40001), dtype=np_dt)
                arr[0, 17] = info.max
                arr[0, 39999] = info.max
                arr[0, 19] = info.min
                arr[0, 39998] = info.min
                arr[1, :] = info.min
                x = jt.array(arr, dtype=jt_dt)
                for op in ("max", "min"):
                    idx, val = jt.arg_reduce(x, op, -1, False)
                    ref_i, ref_v = _ref_arg_reduce(arr, op, axis=-1)
                    _assert_matches_ref(self, idx.numpy(), val.numpy(), ref_i, ref_v, False,
                                        msg=f"int ties {jt_dt} {op}")

    def test_nan_propagation_earliest_wins_across_wide_splits(self):
        """Earliest NaN must win over +inf/-inf and later NaNs across prolog, same uint4, and splits."""
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            for dt_name, is_bf16 in (("bfloat16", True), ("float16", False), ("float32", False), ("float64", False)):
                for b, n in ((1, 151936), (1, 151937), (4, 151937), (8, 65537)):
                    arr = np.ones((b, n), dtype=np.float32 if is_bf16 else np.dtype(dt_name))
                    arr[:, 0] = np.inf
                    arr[:, 1] = -np.inf
                    # Put multiple NaNs across prolog, same uint4, middle splits, and epilog
                    expected_nan_idx = []
                    for r in range(b):
                        if r % 4 == 0:
                            first = 2
                            arr[r, 2] = np.nan
                            arr[r, 5] = np.nan
                            arr[r, n - 1] = np.nan
                        elif r % 4 == 1:
                            first = 1026
                            arr[r, 1026] = np.nan
                            arr[r, 1029] = np.nan
                            arr[r, 90000 % n] = np.nan
                        elif r % 4 == 2:
                            first = n - 1
                            arr[r, n - 1] = np.nan
                        else:
                            first = 40963 % n
                            arr[r, first] = np.nan
                            arr[r, min(first + 3, n - 1)] = np.nan
                        expected_nan_idx.append(first)
                    x = jt.array(arr, dtype="float32").cast("bfloat16") if is_bf16 else jt.array(arr, dtype=dt_name)
                    for op in ("max", "min"):
                        idx, val = jt.arg_reduce(x, op, -1, False)
                        np.testing.assert_array_equal(
                            idx.numpy(), np.array(expected_nan_idx, dtype=np.int32),
                            err_msg=f"NaN idx mismatch {dt_name} shape={(b, n)} op={op}",
                        )
                        v_np = val.float32().numpy() if is_bf16 else val.numpy()
                        self.assertTrue(
                            np.all(np.isnan(v_np)),
                            f"NaN val lost for {dt_name} shape={(b, n)} op={op}: {v_np}",
                        )

    def test_unaligned_pointer_offsets_and_non_uniform_direct_cub_offsets(self):
        """Non-16B-aligned storage views and custom non-uniform/empty/out-of-range offsets."""
        rng = np.random.default_rng(77)
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            # 1D storage offset views (pointer misaligned by 1, 2, 3, 5, 7 elements)
            for dt_name, is_bf16 in (("bfloat16", True), ("float16", False), ("float32", False), ("int32", False)):
                n_total = 151950
                if dt_name == "int32":
                    base_np = rng.integers(-50000, 50000, size=(n_total,), dtype=np.int32)
                    base = jt.array(base_np, dtype="int32")
                else:
                    base_np = rng.standard_normal((n_total,)).astype(np.float32 if is_bf16 else np.dtype(dt_name))
                    base = jt.array(base_np, dtype="float32").cast("bfloat16") if is_bf16 else jt.array(base_np, dtype=dt_name)
                    if is_bf16:
                        base_np = base.float32().numpy()
                jt.sync([base], True)
                for off in (1, 2, 3, 5, 7):
                    sub = base[off:off + 151937]
                    sub_np = base_np[off:off + 151937]
                    for op in ("max", "min"):
                        idx, val = jt.arg_reduce(sub, op, 0, False)
                        ref_i, ref_v = _ref_arg_reduce(sub_np, op, axis=0)
                        got_v = val.float32().numpy() if is_bf16 else val.numpy()
                        _assert_matches_ref(
                            self, idx.numpy(), got_v, ref_i, ref_v, dt_name != "int32",
                            msg=f"unaligned off={off} {dt_name} {op}",
                        )

            # Direct cub_arg_reduce with non-uniform + empty + out-of-range offsets on split-reduce shape
            cub = jt.compile_extern.cub_ops
            x_np = rng.standard_normal((4, 40000)).astype(np.float32)
            x = jt.array(x_np, dtype="float32").cast("bfloat16")
            exact_flat = x.float32().numpy().reshape(-1)
            # seg 0: [0, 3) tiny; seg 1: [3, 3) empty; seg 2: [3, 80003) huge; seg 3: [80003, 160000)
            offs = jt.array([0, 3, 3, 80003, 160000], dtype="int32")
            idx, val = cub.cub_arg_reduce(x, offs, "maximum", False)
            got_i, got_v = idx.numpy().tolist(), val.float32().numpy().tolist()
            self.assertEqual(got_i[0], int(np.argmax(exact_flat[0:3])))
            self.assertEqual(got_i[1], 0)
            self.assertEqual(got_v[1], 0.0)
            self.assertEqual(got_i[2], int(np.argmax(exact_flat[3:80003])))
            self.assertEqual(got_i[3], int(np.argmax(exact_flat[80003:160000])))

            # Out-of-range segment on multi-block split path must deterministically output (0, 0)
            bad_offs = jt.array([0, 10, 20, 30, 200000], dtype="int32")
            idx_b, val_b = cub.cub_arg_reduce(x, bad_offs, "maximum", False)
            self.assertEqual(idx_b.numpy()[0], int(np.argmax(exact_flat[0:10])))
            self.assertEqual(int(idx_b.numpy()[3]), 0)
            self.assertEqual(float(val_b.float32().numpy()[3]), 0.0)

            # Empty reduction axis [4, 0]
            empty_x = jt.zeros((4, 0), dtype="bfloat16")
            zero_offs = jt.zeros((5,), dtype="int32")
            idx_e, val_e = cub.cub_arg_reduce(empty_x, zero_offs, "maximum", False)
            self.assertEqual(idx_e.numpy().tolist(), [0, 0, 0, 0])
            self.assertEqual(val_e.float32().numpy().tolist(), [0.0, 0.0, 0.0, 0.0])

            # Rank-0 scalar direct cub_arg_reduce (must not leave outputs uninitialized)
            scalar_offs = jt.array(np.array([0, 1], dtype=np.int32))
            for dt_name, val_in in (("float32", -55.0), ("bfloat16", -55.0), ("int32", -55)):
                sx = (
                    jt.array(np.array([val_in], dtype=np.float32)).cast("bfloat16").reshape(())
                    if dt_name == "bfloat16"
                    else jt.array(np.array([val_in], dtype=dt_name)).reshape(())
                )
                for cub_op in ("maximum", "minimum"):
                    for kd in (False, True):
                        si, sv = cub.cub_arg_reduce(sx, scalar_offs, cub_op, kd)
                        got_si = si.numpy().reshape(-1).tolist()
                        got_sv = (sv.float32() if dt_name == "bfloat16" else sv).numpy().reshape(-1).tolist()
                        self.assertEqual(got_si, [0], f"rank0 {dt_name} {cub_op} kd={kd}")
                        self.assertEqual(got_sv, [val_in], f"rank0 {dt_name} {cub_op} kd={kd}")

    def test_large_grid_segments_keepdims_non_last_dim_and_grad(self):
        """Test >65535 segments (BF16), keepdims, non-last dim, and backward grad."""
        rng = np.random.default_rng(123)
        with jt.flag_scope(use_cuda=1):
            # > 65535 segments in BF16 (exercises grid-stride loop across segments)
            x_many = np.zeros((65540, 19), dtype=np.float32)
            x_many[0, 5] = 3.0
            x_many[65535, 2] = np.nan
            x_many[65535, 17] = 9.0
            x_many[65539, 18] = 4.0
            xm = jt.array(x_many, dtype="float32").cast("bfloat16")
            idx, val = jt.arg_reduce(xm, "max", -1, False)
            got_i = idx.numpy()
            self.assertEqual(int(got_i[0]), 5)
            self.assertEqual(int(got_i[65535]), 2)
            self.assertTrue(np.isnan(val.float32().numpy()[65535]))
            self.assertEqual(int(got_i[65539]), 18)

            # > 65535 * 8 = 524280 segments (exercises warp_seg_arg_reduce grid-stride reuse)
            n_big = 524289
            x_wrap = np.zeros((n_big, 5), dtype=np.float32)
            x_wrap[0, 1] = 2.0
            x_wrap[524280, 3] = 7.0
            x_wrap[524288, 4] = 9.0
            xw_big = jt.array(x_wrap, dtype="float32").cast("bfloat16")
            idx_b, val_b = jt.arg_reduce(xw_big, "max", -1, False)
            got_ib = idx_b.numpy()
            got_vb = val_b.float32().numpy()
            self.assertEqual(int(got_ib[0]), 1)
            self.assertEqual(int(got_ib[524280]), 3)
            self.assertEqual(float(got_vb[524280]), 7.0)
            self.assertEqual(int(got_ib[524288]), 4)
            self.assertEqual(float(got_vb[524288]), 9.0)

            # keepdims + non-last dim
            x3 = rng.standard_normal((2, 33, 5)).astype(np.float32)
            idx3, val3 = jt.arg_reduce(jt.array(x3), "max", 1, True)
            self.assertEqual(tuple(idx3.shape), (2, 1, 5))
            np.testing.assert_array_equal(idx3.numpy(), np.argmax(x3, axis=1, keepdims=True))

            # Backward grad through wide-row arg_reduce
            xw = jt.array(rng.standard_normal((2, 40001)).astype(np.float32))
            _, v = jt.arg_reduce(xw, "max", -1, False)
            g = jt.grad(v.sum(), xw).numpy()
            self.assertEqual(float(g.sum()), 2.0)

    def test_cuda_graph_capture_and_replay(self):
        """CUDA Graph capture/replay executes graph hits across 1-stage, stage2_warp, stage2_block, and 2-reduction."""
        if not jt.graph_capture_supported():
            self.skipTest("CUDA graph capture unavailable")
        rng = np.random.default_rng(999)
        with jt.flag_scope(use_cuda=1):
            for b, n in ((1, 4096), (1, 151936), (8, 151936)):
                def fn(inp):
                    idx, val = jt.arg_reduce(inp, "max", -1, False)
                    return idx, val

                replay = jt.graph_replay(fn)
                # Run enough iterations past default record_delay so graph replay executes.
                for step in range(6):
                    arr = rng.standard_normal((b, n)).astype(np.float32)
                    peaks = [(step * 997 + r * 313 + 7) % n for r in range(b)]
                    expected_vals = []
                    for r, p in enumerate(peaks):
                        v_peak = float(500 + step * 2 + r)
                        arr[r, p] = v_peak
                        expected_vals.append(v_peak)
                    x = jt.array(arr, dtype="float32").cast("bfloat16")
                    jt.sync([x], True)
                    with jt.no_grad():
                        idx, val = replay(x)
                    np.testing.assert_array_equal(
                        idx.numpy(), np.array(peaks, dtype=np.int32),
                        err_msg=f"graph_replay idx mismatch shape={(b, n)} step={step}",
                    )
                    np.testing.assert_allclose(
                        val.float32().numpy(), np.array(expected_vals, dtype=np.float32),
                        atol=1e-2, rtol=1e-2,
                        err_msg=f"graph_replay val mismatch shape={(b, n)} step={step}",
                    )
                self.assertGreater(
                    replay.stats["graph"], 0,
                    f"Expected CUDA graph replay hits for {(b, n)}, refused={getattr(replay, '_graph_refused', None)}",
                )

            # Two back-to-back wide reductions (argmax + argmin) inside one captured graph
            def fn_both(inp):
                hi_i, hi_v = jt.arg_reduce(inp, "max", -1, False)
                lo_i, lo_v = jt.arg_reduce(inp, "min", -1, False)
                return hi_i, hi_v, lo_i, lo_v

            replay_both = jt.graph_replay(fn_both)
            for step in range(6):
                arr = rng.standard_normal((2, 151936)).astype(np.float32)
                hi_peaks = [(step * 1009 + 11) % 151936, (step * 1009 + 70003) % 151936]
                lo_peaks = [(hi_peaks[0] + 12345) % 151936, (hi_peaks[1] + 54321) % 151936]
                for r in range(2):
                    arr[r, hi_peaks[r]] = float(600 + step * 2 + r)
                    arr[r, lo_peaks[r]] = float(-600 - step * 2 - r)
                x = jt.array(arr, dtype="float32").cast("bfloat16")
                jt.sync([x], True)
                with jt.no_grad():
                    hi_i, hi_v, lo_i, lo_v = replay_both(x)
                np.testing.assert_array_equal(hi_i.numpy(), np.array(hi_peaks, dtype=np.int32))
                np.testing.assert_array_equal(lo_i.numpy(), np.array(lo_peaks, dtype=np.int32))
                np.testing.assert_allclose(
                    hi_v.float32().numpy(), np.array([600 + step * 2, 601 + step * 2], dtype=np.float32),
                    atol=1e-2, rtol=1e-2,
                )
                np.testing.assert_allclose(
                    lo_v.float32().numpy(), np.array([-600 - step * 2, -601 - step * 2], dtype=np.float32),
                    atol=1e-2, rtol=1e-2,
                )
            self.assertGreater(
                replay_both.stats["graph"], 0,
                f"Expected CUDA graph replay hits for 2-reduction graph, refused={getattr(replay_both, '_graph_refused', None)}",
            )

    def test_zero_scratch_leak_with_stat_allocator(self):
        """Multi-block split-reduce balances temp_allocator alloc/free bytes under use_stat_allocator=2."""
        with jt.flag_scope(use_cuda=1, use_stat_allocator=2):
            x_leak = jt.randn((4, 151936)).cast("bfloat16")
            jt.sync([x_leak], True)
            for _ in range(5):
                idx, val = jt.arg_reduce(x_leak, "max", -1, False)
                jt.sync([idx, val], True)
                del idx, val
            jt.gc()
            jt.sync_all(True)
            alloc_before = int(jt.flags.stat_allocator_total_alloc_byte)
            free_before = int(jt.flags.stat_allocator_total_free_byte)
            for _ in range(100):
                idx, val = jt.arg_reduce(x_leak, "max", -1, False)
                jt.sync([idx, val], True)
                del idx, val
            jt.gc()
            jt.sync_all(True)
            alloc_after = int(jt.flags.stat_allocator_total_alloc_byte)
            free_after = int(jt.flags.stat_allocator_total_free_byte)
            alloc_delta = alloc_after - alloc_before
            free_delta = free_after - free_before
            self.assertGreater(alloc_delta, 0, "stat allocator did not observe allocations")
            self.assertEqual(
                alloc_delta, free_delta,
                f"Scratch leak detected across 100 wide argmax runs: alloc_delta={alloc_delta}, free_delta={free_delta}",
            )


if __name__ == "__main__":
    unittest.main()
