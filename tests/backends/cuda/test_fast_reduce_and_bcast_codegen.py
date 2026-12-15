# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Adversarial & edge-case tests for Wave 2A zero-workspace CUDA reductions
(`reduce_scan.cu`, `exec_runner.cc`) and non-NVRTC strided/broadcast codegen
(`binary_op.jit.cc`, `unary_op.jit.cc`, `ternary_op.jit.cc`).
"""

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.dispatch import backend_op


pytestmark = pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")


def _to_cuda(arr, dtype):
    v = jt.array(arr).cast(dtype)
    v.sync(device_sync=True)
    return v


def _f64_ref_of(v):
    return v.cast("float32").numpy().astype(np.float64)


def _run_standalone(fn, amp_native_16f=False):
    """Execute a single op and sync before any cast/host fetch so
    `try_run_single_cuda_op_fast` dispatches directly to `reduce_scan.cu`."""
    if amp_native_16f:
        with jt.flag_scope(amp_reg=32):
            out = fn()
            out.sync(device_sync=True)
    else:
        out = fn()
        out.sync(device_sync=True)
    res = out.cast("float32").numpy()
    del out
    return res


def _np_logsumexp(x_f64, axis=-1):
    m = np.max(x_f64, axis=axis, keepdims=True)
    shift = np.where(np.isinf(m), 0.0, m)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        s = np.sum(np.exp(x_f64 - shift), axis=axis)
        return np.squeeze(shift, axis=axis) + np.log(s)


def _tol_for(dtype, op, reduce_len):
    if op in ("max", "min"):
        return 0.0
    if dtype == "float32":
        if op == "sum":
            return max(1e-5, 1e-6 * np.sqrt(reduce_len))
        return 1e-5
    if dtype == "float16":
        if op == "sum":
            return max(1e-2, 5e-3 * np.sqrt(reduce_len))
        return 1e-2
    if op == "sum":
        return max(5e-2, 2e-2 * np.sqrt(reduce_len))
    return 5e-2


def _assert_close_with_specials(got, ref, atol, rtol=1e-3, msg=""):
    got_f = np.asarray(got, dtype=np.float64)
    ref_f = np.asarray(ref, dtype=np.float64)
    assert got_f.shape == ref_f.shape, f"shape mismatch {got_f.shape} vs {ref_f.shape} ({msg})"
    nan_g = np.isnan(got_f)
    nan_r = np.isnan(ref_f)
    assert np.array_equal(nan_g, nan_r), f"NaN mask mismatch ({msg}): got={got_f} ref={ref_f}"
    pos_g = np.isposinf(got_f)
    pos_r = np.isposinf(ref_f)
    assert np.array_equal(pos_g, pos_r), f"+inf mask mismatch ({msg}): got={got_f} ref={ref_f}"
    neg_g = np.isneginf(got_f)
    neg_r = np.isneginf(ref_f)
    assert np.array_equal(neg_g, neg_r), f"-inf mask mismatch ({msg}): got={got_f} ref={ref_f}"
    fin = np.isfinite(ref_f)
    if np.any(fin):
        err = np.max(np.abs(got_f[fin] - ref_f[fin]))
        lim = atol + rtol * np.max(np.abs(ref_f[fin]))
        assert err <= lim, f"max_err={err:.3e} > lim={lim:.3e} ({msg})"


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_lastdim_reduce_aligned_odd_and_regime_boundaries(dtype):
    """Covers warp (rows>=8, w<=1024), block-256, block-512, block-1024, odd widths."""
    rng = np.random.RandomState(101)
    reduce_ext = backend_op("reduce_ext")
    shapes = [
        (1, 1),
        (1, 3),
        (1, 7),
        (7, 31),
        (8, 33),
        (9, 127),
        (16, 771),
        (8, 1025),
        (33, 4099),
        (64, 8195),
        (1, 65536),
        (8, 65536),
    ]
    is_16f = dtype != "float32"
    with jt.flag_scope(use_cuda=1):
        for rows, width in shapes:
            arr = (rng.randn(rows, width) * 0.2).astype(np.float32)
            x = _to_cuda(arr, dtype)
            ref_x = _f64_ref_of(x)

            for op, fn, ref_v, use_amp in [
                ("sum", lambda x=x: x.sum(dim=-1), ref_x.sum(axis=-1), is_16f),
                ("mean", lambda x=x: x.mean(dim=-1), ref_x.mean(axis=-1), is_16f),
                ("max", lambda x=x: x.max(dim=-1), ref_x.max(axis=-1), False),
                ("min", lambda x=x: x.min(dim=-1), ref_x.min(axis=-1), False),
                ("lse", lambda x=x: reduce_ext(x, 3, 0.0, False), _np_logsumexp(ref_x, axis=-1), False),
            ]:
                got = _run_standalone(fn, amp_native_16f=use_amp)
                atol = _tol_for(dtype, op, width)
                rtol = 0.0 if op in ("max", "min") else (1e-5 if dtype == "float32" else 2e-2)
                _assert_close_with_specials(
                    got, ref_v, atol=atol, rtol=rtol,
                    msg=f"lastdim {op} {dtype} ({rows}, {width})",
                )
            del x
    jt.sync_all(True)
    jt.gc()


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_lastdim_reduce_misaligned_base_pointer_slices(dtype):
    """Slices non-16B-aligned offsets to verify per-row peeling handles arbitrary alignment."""
    rng = np.random.RandomState(202)
    reduce_ext = backend_op("reduce_ext")
    is_16f = dtype != "float32"
    with jt.flag_scope(use_cuda=1):
        for rows, width in [(9, 129), (16, 515), (4, 4099)]:
            buf_np = (rng.randn(rows * width + 11) * 0.25).astype(np.float32)
            buf = _to_cuda(buf_np, dtype)
            for offset in (1, 2, 3, 5, 7):
                x = buf[offset : offset + rows * width].reshape((rows, width))
                x.sync(device_sync=True)
                ref_x = _f64_ref_of(x)
                for op, fn, ref_v, use_amp in [
                    ("sum", lambda x=x: x.sum(dim=-1), ref_x.sum(axis=-1), is_16f),
                    ("mean", lambda x=x: x.mean(dim=-1), ref_x.mean(axis=-1), is_16f),
                    ("max", lambda x=x: x.max(dim=-1), ref_x.max(axis=-1), False),
                    ("min", lambda x=x: x.min(dim=-1), ref_x.min(axis=-1), False),
                    ("lse", lambda x=x: reduce_ext(x, 3, 0.0, False), _np_logsumexp(ref_x, axis=-1), False),
                ]:
                    got = _run_standalone(fn, amp_native_16f=use_amp)
                    atol = _tol_for(dtype, op, width)
                    rtol = 0.0 if op in ("max", "min") else (1e-5 if dtype == "float32" else 2e-2)
                    _assert_close_with_specials(
                        got, ref_v, atol=atol, rtol=rtol,
                        msg=f"misaligned offset={offset} {op} {dtype} ({rows},{width})",
                    )
                del x
            del buf
    jt.sync_all(True)
    jt.gc()


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_lastdim_reduce_extreme_ieee_values_and_lse_race(dtype):
    """NaN at first/mid/last, +/-inf, mixed +/-inf, +/-0.0, near-max fp16, multi-row lse."""
    reduce_ext = backend_op("reduce_ext")
    is_16f = dtype != "float32"
    with jt.flag_scope(use_cuda=1):
        for width in (31, 64, 1025, 4099):
            rows = 12
            arr = np.full((rows, width), 0.5, dtype=np.float32)
            arr[0, 0] = np.nan
            arr[1, width // 2] = np.nan
            arr[2, -1] = np.nan
            arr[3, :] = -np.inf
            arr[4, :] = np.inf
            arr[5, :] = -np.inf
            arr[5, width // 3] = np.inf
            arr[6, -1] = np.inf
            arr[7, 0] = -np.inf
            arr[8, :] = 0.0
            arr[9, :] = -0.0
            arr[10, :] = 60000.0 if dtype == "float16" else 1e4
            arr[11, :] = -30.0
            arr[11, width // 2] = -10.0

            x = _to_cuda(arr, dtype)
            ref_x = _f64_ref_of(x)
            for op, fn, ref_v in [
                ("max", lambda x=x: x.max(dim=-1), ref_x.max(axis=-1)),
                ("min", lambda x=x: x.min(dim=-1), ref_x.min(axis=-1)),
                ("lse", lambda x=x: reduce_ext(x, 3, 0.0, False), _np_logsumexp(ref_x, axis=-1)),
            ]:
                got = _run_standalone(fn, amp_native_16f=False)
                for r in range(rows):
                    if op == "lse" and dtype == "float16" and r == 10:
                        assert np.isfinite(got[r]) or np.isposinf(got[r])
                        continue
                    _assert_close_with_specials(
                        got[r : r + 1],
                        ref_v[r : r + 1],
                        atol=1e-4 if dtype == "float32" else 5e-2,
                        rtol=1e-4 if dtype == "float32" else 2e-2,
                        msg=f"extreme row={r} {op} {dtype} width={width}",
                    )
            # Default mean preserves precision for near-max fp16 (60000.0) without overflow.
            mean_def = _run_standalone(lambda x=x: x.mean(dim=-1), amp_native_16f=False)
            assert np.isnan(mean_def[0]) and np.isnan(mean_def[1]) and np.isnan(mean_def[2])
            assert np.isfinite(mean_def[10]) and abs(mean_def[10] - ref_x[10].mean()) <= (
                1.0 if dtype == "float32" else 512.0
            )
            # Native 16f path (amp_reg=32) preserves NaN propagation and finite-sum rows.
            mean_nat = _run_standalone(lambda x=x: x.mean(dim=-1), amp_native_16f=is_16f)
            assert np.isnan(mean_nat[0]) and np.isnan(mean_nat[1]) and np.isnan(mean_nat[2])
            assert abs(mean_nat[8]) == 0.0 and abs(mean_nat[9]) == 0.0
            del x

        # Multi-row logsumexp stress test (catches any s_max/s_buf shared-memory reuse race).
        rng = np.random.RandomState(303)
        shifts = np.linspace(-40.0, 40.0, 128, dtype=np.float32)[:, None]
        arr_lse = shifts + (rng.randn(128, 4099) * 0.5).astype(np.float32)
        x_lse = _to_cuda(arr_lse, dtype)
        ref_lse = _np_logsumexp(_f64_ref_of(x_lse), axis=-1)
        got_lse = _run_standalone(lambda x=x_lse: reduce_ext(x, 3, 0.0, False), amp_native_16f=False)
        _assert_close_with_specials(
            got_lse, ref_lse,
            atol=1e-4 if dtype == "float32" else 2e-1,
            rtol=1e-4 if dtype == "float32" else 2e-2,
            msg=f"multi-row lse race stress {dtype}",
        )
        del x_lse
    jt.sync_all(True)
    jt.gc()


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_strided_reduce_shapes_odd_inner_and_extremes(dtype):
    """Covers small_k, TY=8/16/32, vec2/scalar, odd inner, widened sum/mean 1x16384x256, NaN/inf."""
    rng = np.random.RandomState(404)
    is_16f = dtype != "float32"
    cases = [
        ((1, 1, 1), 1),
        ((2, 1, 3), 1),
        ((3, 5, 7), 1),
        ((1, 4, 4096), 1),        # small_k fast path
        ((1, 8, 2048), 1),        # small_k boundary
        ((1, 9, 31), 1),
        ((1, 31, 33), 1),
        ((2, 33, 64), 1),
        ((1, 128, 1027), 1),      # odd inner
        ((4, 128, 64, 64), 1),
        ((8, 64, 1024), (0, 1)),  # outer=1, dim=512, inner=1024
        ((1, 16384, 256), 1),     # widened ReduceStrided sum/mean fast path
    ]
    with jt.flag_scope(use_cuda=1):
        for shape, dims in cases:
            arr = (rng.randn(*shape) * 0.15).astype(np.float32)
            x = _to_cuda(arr, dtype)
            ref_x = _f64_ref_of(x)
            dims_tuple = (dims,) if isinstance(dims, int) else dims
            red_len = int(np.prod([shape[d] for d in dims_tuple]))
            for op, fn, ref_v, use_amp in [
                ("sum", lambda x=x, d=dims_tuple: x.sum(dims=d), ref_x.sum(axis=dims_tuple), is_16f),
                ("mean", lambda x=x, d=dims_tuple: x.mean(dims=d), ref_x.mean(axis=dims_tuple), is_16f),
                ("max", lambda x=x, d=dims_tuple: x.max(dims=d), ref_x.max(axis=dims_tuple), False),
                ("min", lambda x=x, d=dims_tuple: x.min(dims=d), ref_x.min(axis=dims_tuple), False),
            ]:
                got = _run_standalone(fn, amp_native_16f=use_amp)
                atol = _tol_for(dtype, op, red_len)
                rtol = 0.0 if op in ("max", "min") else (1e-5 if dtype == "float32" else 2e-2)
                _assert_close_with_specials(
                    got, ref_v, atol=atol, rtol=rtol,
                    msg=f"strided {op} {dtype} shape={shape} dims={dims}",
                )
            del x

        # Extreme values in strided reduction (even & odd inner).
        for inner in (64, 67):
            dim_sz = 300
            arr = np.full((1, dim_sz, inner), 0.25, dtype=np.float32)
            arr[0, 0, 0] = np.nan
            arr[0, dim_sz // 2, 1] = np.nan
            arr[0, -1, inner - 1] = np.nan
            arr[0, :, 2] = -np.inf
            arr[0, :, 3] = np.inf
            arr[0, :, 4] = -np.inf
            arr[0, dim_sz // 2, 4] = np.inf
            arr[0, :, 5] = 0.0
            arr[0, :, 6] = -0.0
            x = _to_cuda(arr, dtype)
            ref_x = _f64_ref_of(x)
            with np.errstate(invalid="ignore"):
                ref_sum = ref_x.sum(axis=1)
                ref_mean = ref_x.mean(axis=1)
                ref_max = ref_x.max(axis=1)
                ref_min = ref_x.min(axis=1)
            for op, fn, ref_v, use_amp in [
                ("sum", lambda x=x: x.sum(dims=(1,)), ref_sum, is_16f),
                ("mean", lambda x=x: x.mean(dims=(1,)), ref_mean, is_16f),
                ("max", lambda x=x: x.max(dims=(1,)), ref_max, False),
                ("min", lambda x=x: x.min(dims=(1,)), ref_min, False),
            ]:
                got = _run_standalone(fn, amp_native_16f=use_amp)
                _assert_close_with_specials(
                    got, ref_v,
                    atol=1e-4 if dtype == "float32" else 5e-2,
                    rtol=1e-4 if dtype == "float32" else 2e-2,
                    msg=f"strided extreme {op} {dtype} inner={inner}",
                )
            del x
    jt.sync_all(True)
    jt.gc()


def test_lastdim_int_reduce_vectorized():
    """Verify int32 & int64 vectorized k_reduce_int_warp with aligned and odd widths."""
    rng = np.random.RandomState(505)
    with jt.flag_scope(use_cuda=1):
        for dt_name, np_dt in [("int32", np.int32), ("int64", np.int64)]:
            for shape in [(1, 1), (9, 31), (16, 128), (16, 771)]:
                arr = rng.randint(-1000, 1000, size=shape).astype(np_dt)
                x = _to_cuda(arr, dt_name)
                s = x.sum(dim=-1); s.sync(device_sync=True)
                mx = x.max(dim=-1); mx.sync(device_sync=True)
                mn = x.min(dim=-1); mn.sync(device_sync=True)
                np.testing.assert_array_equal(s.numpy(), arr.sum(axis=-1))
                np.testing.assert_array_equal(mx.numpy(), arr.max(axis=-1))
                np.testing.assert_array_equal(mn.numpy(), arr.min(axis=-1))
                del x, s, mx, mn
    jt.sync_all(True)
    jt.gc()


def test_zero_extra_workspace_vram_for_fast_reductions():
    """Verify last-dim and strided reductions allocate zero extra GPU workspace."""
    with jt.flag_scope(use_cuda=1):
        x_ld = _to_cuda(np.ones((64, 32000), dtype=np.float32), "float32")
        x_st = _to_cuda(np.ones((16, 512, 1024), dtype=np.float32), "float32")
        reduce_ext = backend_op("reduce_ext")
        # Warmup once
        for fn in (
            lambda: x_ld.sum(dim=-1),
            lambda: reduce_ext(x_ld, 3, 0.0, False),
            lambda: x_st.sum(dims=(0, 1)),
        ):
            t = fn(); t.sync(device_sync=True); del t
        jt.gc()
        used_before = int(jt.get_mem_info().total_cuda_used)

        for name, fn in (
            ("ld_sum", lambda: x_ld.sum(dim=-1)),
            ("ld_max", lambda: x_ld.max(dim=-1)),
            ("ld_lse", lambda: reduce_ext(x_ld, 3, 0.0, False)),
            ("st_sum", lambda: x_st.sum(dims=(0, 1))),
            ("st_max", lambda: x_st.max(dims=(0, 1))),
        ):
            out = fn()
            out.sync(device_sync=True)
            used_now = int(jt.get_mem_info().total_cuda_used)
            delta = used_now - used_before
            # Output is <= 4 KB; strictly below any input-sized workspace copy (8-32 MiB).
            assert delta <= 4 * 1024 * 1024, f"{name}: unexpected extra VRAM delta={delta} bytes"
            del out
            jt.gc()
        del x_ld, x_st
    jt.sync_all(True)
    jt.gc()


@pytest.mark.parametrize("use_cuda,dtype", [(1, "float32"), (1, "bfloat16"), (0, "float32")])
def test_non_nvrtc_strided_and_broadcast_fast_divmod_codegen(use_cuda, dtype):
    """Verify binary/unary/ternary fast-divmod codegen on non-power-of-two, 1D-5D, and empty shapes."""
    rng = np.random.RandomState(606)
    with jt.flag_scope(use_cuda=use_cuda, use_nvrtc=0):
        # 1. Prime / non-power-of-two 5D two-strided binary + ternary
        a5 = rng.randn(3, 1, 7, 1, 13).astype(np.float32)
        b5 = rng.randn(1, 5, 1, 11, 13).astype(np.float32)
        c5 = (rng.randn(3, 5, 1, 11, 1) > 0)
        ja = jt.array(a5).cast(dtype)
        jb = jt.array(b5).cast(dtype)
        jc = jt.array(c5)
        ref_a = ja.cast("float32").numpy().astype(np.float64)
        ref_b = jb.cast("float32").numpy().astype(np.float64)

        out_add = (ja + jb).cast("float32").numpy()
        _assert_close_with_specials(
            out_add, ref_a + ref_b,
            atol=1e-5 if dtype == "float32" else 5e-2,
            rtol=1e-5 if dtype == "float32" else 2e-2,
            msg=f"5D binary add cuda={use_cuda} {dtype}",
        )

        full_shape = (3, 5, 7, 11, 13)
        out_where = jt.ternary(
            jc.broadcast(full_shape),
            ja.broadcast(full_shape),
            jb.broadcast(full_shape),
        ).cast("float32").numpy()
        ref_where = np.where(
            np.broadcast_to(c5, full_shape),
            np.broadcast_to(ref_a, full_shape),
            np.broadcast_to(ref_b, full_shape),
        )
        _assert_close_with_specials(
            out_where, ref_where,
            atol=0.0, rtol=0.0,
            msg=f"5D ternary cuda={use_cuda} {dtype}",
        )

        # 2. Fused affine broadcast (4D NCHW)
        x4 = jt.array(rng.randn(4, 17, 9, 11).astype(np.float32)).cast(dtype)
        s4 = jt.array(rng.randn(1, 17, 1, 1).astype(np.float32)).cast(dtype)
        bi4 = jt.array(rng.randn(1, 17, 1, 1).astype(np.float32)).cast(dtype)
        out_aff = (x4 * s4 + bi4).cast("float32").numpy()
        ref_aff = (
            x4.cast("float32").numpy().astype(np.float64)
            * s4.cast("float32").numpy().astype(np.float64)
            + bi4.cast("float32").numpy().astype(np.float64)
        )
        _assert_close_with_specials(
            out_aff, ref_aff,
            atol=1e-5 if dtype == "float32" else 5e-2,
            rtol=1e-5 if dtype == "float32" else 2e-2,
            msg=f"4D fused affine cuda={use_cuda} {dtype}",
        )

        # 3. Strided unary (1D step slice + 4D permute)
        x1 = jt.array(rng.randn(37).astype(np.float32)).cast(dtype)
        out_u1 = (-x1[::3]).cast("float32").numpy()
        np.testing.assert_allclose(out_u1, -(x1.cast("float32").numpy()[::3]), atol=0.0)
        out_u4 = (-x4.permute(0, 2, 3, 1)).cast("float32").numpy()
        np.testing.assert_allclose(
            out_u4, -np.transpose(x4.cast("float32").numpy(), (0, 2, 3, 1)), atol=0.0
        )

        # 4. Size-1 and zero-size (empty) strided tensors: must NOT SIGFPE in host divisor setup!
        e_a = jt.zeros((4, 0, 5), dtype=dtype)
        e_b = jt.zeros((1, 0, 5), dtype=dtype)
        e_c = jt.zeros((4, 0, 1), dtype="bool")
        e_sum = e_a + e_b
        e_un = -e_a.transpose(0, 2)
        e_tern = jt.ternary(e_c.broadcast((4, 0, 5)), e_a, e_b.broadcast((4, 0, 5)))
        assert e_sum.shape == [4, 0, 5]
        assert e_un.shape == [5, 0, 4]
        assert e_tern.shape == [4, 0, 5]
        e_sum.sync(device_sync=True)
        e_un.sync(device_sync=True)
        e_tern.sync(device_sync=True)
        del ja, jb, jc, x4, s4, bi4, x1, e_a, e_b, e_c, e_sum, e_un, e_tern
    jt.sync_all(True)
    jt.gc()


def test_32bit_reciprocal_formula_exact_and_pow2_size1_strided_cuda():
    # Verify the exact 32-bit Granlund-Montgomery reciprocal used in
    # binary_op.jit.cc / unary_op.jit.cc / ternary_op.jit.cc across all
    # critical divisors (1, powers of 2, primes like 7, INT32_MAX) and
    # worst-case dividends up to INT32_MAX = 2^31 - 1.
    # Note: NanoVector::get_nbits(v) == v.bit_length() + 1 for v >= 0.
    max_u = (1 << 31) - 1
    divisors = list(range(1, 512))
    for k in range(1, 31):
        base = 1 << k
        for d in range(base - 2, base + 3):
            if 1 <= d <= max_u:
                divisors.append(d)
    divisors.extend([max_u - 2, max_u - 1, max_u])
    for d in sorted(set(divisors)):
        if d > 1:
            get_nbits = (d - 1).bit_length() + 1
            s = 30 + get_nbits
            m = ((1 << s) + d - 1) // d
            assert 0 < m < (1 << 32), f"uint32 overflow for d={d}: m={m}"
        else:
            s = 0
            m = 1
        qmax = max_u // d
        for u in (0, 1, max(0, d - 1), d, min(max_u, d + 1),
                  max(0, qmax * d - 1), qmax * d, min(max_u, qmax * d + d - 1),
                  max_u - 1, max_u):
            got = (u * m) >> s
            assert got == u // d, f"div mismatch d={d} u={u}: {got} != {u // d}"

    # Runtime CUDA check with power-of-2 & size-1 dimensions (exercises s=0,32,33,...)
    # and dim_size=3 strided mean exact IEEE division on aligned float2/uint32 paths.
    rng = np.random.RandomState(2026)
    with jt.flag_scope(use_cuda=1, use_nvrtc=0):
        a = jt.array(rng.randn(2, 1, 8, 4, 1).astype(np.float32))
        b = jt.array(rng.randn(1, 4, 1, 4, 16).astype(np.float32))
        c = jt.array(rng.randint(0, 2, size=(2, 4, 1, 1, 16)).astype(np.bool_))
        out_add = (a + b).numpy()
        np.testing.assert_allclose(out_add, a.numpy() + b.numpy(), atol=0.0, rtol=0.0)
        full = (2, 4, 8, 4, 16)
        out_w = jt.ternary(c.broadcast(full), a.broadcast(full), b.broadcast(full)).numpy()
        ref_w = np.where(
            np.broadcast_to(c.numpy(), full),
            np.broadcast_to(a.numpy(), full),
            np.broadcast_to(b.numpy(), full),
        )
        np.testing.assert_allclose(out_w, ref_w, atol=0.0, rtol=0.0)

        # Aligned wide even-inner odd dim_size=129 strided mean (hits vec2 kernels in fp32/fp16/bf16)
        for dtype in ("float32", "float16", "bfloat16"):
            x = jt.array((rng.randn(16, 129, 256) * 0.05).astype(np.float32)).cast(dtype)
            x.sync(device_sync=True)
            ref = x.cast("float32").numpy().astype(np.float64).mean(axis=1)
            out = _run_standalone(lambda x=x: x.mean(dim=1), amp_native_16f=(dtype != "float32"))
            tol = 1e-6 if dtype == "float32" else (2e-3 if dtype == "float16" else 2e-2)
            np.testing.assert_allclose(out, ref, atol=tol, rtol=tol)
            del x
        del a, b, c
    jt.sync_all(True)
    jt.gc()
