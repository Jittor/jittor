import numpy as np
import pytest
import jittor as jt


def _skip_if_no_cuda():
    if not jt.has_cuda:
        pytest.skip("CUDA not available")


def _misaligned_view_from_device(x_dev):
    """Create a verified non-16B-aligned contiguous view from an exact device tensor (offset=1)."""
    x_sync = x_dev.detach().sync()
    assert x_sync.location() == "device"
    prefix = jt.zeros((1,), dtype=x_sync.dtype)
    base = jt.concat([prefix, x_sync.reshape((-1,))], dim=0).sync()
    strides = []
    stride = 1
    for s in reversed(x_sync.shape):
        strides.append(stride)
        stride *= int(s)
    strides.reverse()
    v = base._strided_view(tuple(int(s) for s in x_sync.shape), tuple(strides), 1).sync()
    assert v.location() == "device"
    assert v._storage_address % 16 != 0, f"Expected misaligned address, got {v._storage_address}"
    return v


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(8, 9), (8, 17), (16, 64), (8, 512), (4, 4096), (4, 4103)])
def test_prod_fp_vectorized_peeled_extreme_and_grad(dtype, shape):
    """Exercises precompiled aligned & odd-row peeled misaligned prod + grad + non-zero storage_offset view."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(101 + shape[1])
        vals = rng.uniform(0.998, 1.002, size=shape).astype(np.float32)
        x = jt.array(vals).cast(dtype).sync().start_grad()
        x_ref = np.asarray(x.float32().numpy())
        y = jt.prod(x, dim=-1)
        assert y.sync().location() == "device"
        ref = np.prod(x_ref.astype(np.float64), axis=-1).astype(np.float32)
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)
        np.testing.assert_allclose(np.asarray(y.float32().numpy()), ref, rtol=rtol, atol=atol)

        if shape[1] <= 64 and dtype == "float32":
            dy_np = rng.uniform(-1.0, 1.0, size=(shape[0],)).astype(np.float32)
            gx = jt.grad((y * jt.array(dy_np)).sum(), x)
            assert gx.sync().location() == "device"
            gref = (ref[:, None] / x_ref) * dy_np[:, None]
            np.testing.assert_allclose(np.asarray(gx.numpy()), gref.astype(np.float32), rtol=1e-4, atol=1e-4)

        # P1-2: materialize misaligned offset-view reduction across ALL dtypes and shapes
        # (including long FP16/BF16 rows (8, 512), (4, 4096), (4, 4103)).
        xm = _misaligned_view_from_device(x)
        np.testing.assert_array_equal(np.asarray(xm.float32().numpy()), x_ref)
        ym = jt.prod(xm, dim=-1)
        assert ym.sync().location() == "device"
        np.testing.assert_allclose(np.asarray(ym.float32().numpy()), ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(8, 9), (8, 17), (16, 64)])
def test_prod_fp_misaligned_fused_cast_expression(dtype, shape):
    """Separate fused deferred-cast check for misaligned offset views."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(202 + shape[1])
        vals = rng.uniform(0.998, 1.002, size=shape).astype(np.float32)
        x = jt.array(vals).cast(dtype).sync()
        x_ref = np.asarray(x.float32().numpy())
        ref = np.prod(x_ref.astype(np.float64), axis=-1).astype(np.float32)
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)
        xm = _misaligned_view_from_device(x)
        np.testing.assert_array_equal(np.asarray(xm.float32().numpy()), x_ref)
        ym_fused = jt.prod(xm, dim=-1).float32()
        assert ym_fused.sync().location() == "device"
        np.testing.assert_allclose(np.asarray(ym_fused.numpy()), ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("width", [9, 64, 4096])
def test_p1_1_prod_extreme_magnitudes_nan_inf_signed_zero(width):
    """Scaled-mantissa fallback preserves finite product on balanced extreme magnitudes + exact NaN/Inf/-0."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x_np = np.ones((8, width), dtype=np.float32)
        x_np[0, :4] = [1e30, 1e30, 1e-30, 1e-30]
        x_np[1, :4] = [-1e30, 1e30, 1e-30, 1e-30]
        x_np[2, :4] = [1e-30, 1e-30, 1e30, 1e20]
        x_np[3, :2] = [np.inf, 0.0]
        x_np[4, :2] = [np.nan, 2.0]
        x_np[5, :2] = [-0.0, 2.0]
        x_np[6, :3] = [np.float32(2.0 ** -140), np.float32(2.0 ** 100), np.float32(2.0 ** 40)]
        x_np[7, :2] = [np.float32(2.0 ** -149), np.float32(1.0)]
        x = jt.array(x_np).sync()
        y = jt.prod(x, dim=-1)
        assert y.sync().location() == "device"
        got = np.asarray(y.numpy())
        np.testing.assert_allclose(got[0], 1.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got[1], -1.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got[2], 1e-10, rtol=1e-5, atol=1e-15)
        assert np.isnan(got[3])
        assert np.isnan(got[4])
        assert got[5] == 0.0 and np.signbit(got[5])
        np.testing.assert_allclose(got[6], 1.0, rtol=1e-5, atol=1e-5)
        assert got[7] == np.float32(2.0 ** -149)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("rows", [6, 9])
@pytest.mark.parametrize("width", [9, 17, 4097])
def test_p0_2_prod_recoverable_subnormal_fp32_bf16(dtype, rows, width):
    """P0-2: materialized device input hits precompiled ReduceProd and triggers scaled fallback (exact 1.5)."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x_np = np.ones((rows, width), dtype=np.float32)
        x_np[:, :5] = [2.0 ** -75, 1.5 * (2.0 ** -75), 2.0 ** 75, 1.0, 2.0 ** 75]
        x = jt.array(x_np).cast(dtype).sync()
        y = jt.prod(x, dim=-1)
        assert y.sync().location() == "device"
        got = np.asarray(y.float32().numpy())
        np.testing.assert_allclose(got, np.full((rows,), 1.5, dtype=np.float32), rtol=0, atol=0)


@pytest.mark.parametrize("width", [25, 4097])
def test_p0_2_prod_recoverable_subnormal_fp16(width):
    """P0-2: FP16 representable subnormal-intermediate rows return identical exact 1.5 across all row alignments."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x_np = np.ones((8, width), dtype=np.float16)
        x_np[:, :8] = np.float16(2.0 ** -19)
        x_np[:, 0] = np.float16(1.5 * (2.0 ** -17))
        x_np[:, 8:23] = np.float16(2.0 ** 10)
        x = jt.array(x_np.astype(np.float32)).cast("float16").sync()
        y = jt.prod(x, dim=-1)
        assert y.sync().location() == "device"
        got = np.asarray(y.float32().numpy())
        np.testing.assert_allclose(got, np.full((8,), 1.5, dtype=np.float32), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("shape", [(8, 17), (16, 64), (4, 4096)])
def test_p1_5_prod_int_exact_dtype_and_overflow_wrap(dtype, shape):
    """Explicit int32/int64 dtype with auto_convert_64_to_32=0 + deliberate modular overflow."""
    _skip_if_no_cuda()
    np_dt = np.dtype(dtype)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, backend_fallback="error"):
        vals = np.ones(shape, dtype=np_dt)
        if dtype == "int32":
            vals[:, 0] = np.int32(2147483647)
            vals[:, 1] = np.int32(-3)
            vals[:, 2] = np.int32(1000003)
            vals[0, 3] = np.int32(-2147483648)
        else:
            vals[:, 0] = np.int64(1 << 40)
            vals[:, 1] = np.int64(-3)
            vals[:, 2] = np.int64((1 << 35) + 7)
            vals[0, 3] = np.int64(-(1 << 63))
        x = jt.array(vals, dtype=dtype).sync()
        assert str(x.dtype) == dtype
        y = jt.prod(x, dim=-1)
        assert y.sync().location() == "device"
        assert str(y.dtype) == dtype
        ref = np.ones(shape[0], dtype=np.uint64)
        for col in range(shape[1]):
            ref = ref * vals[:, col].astype(np.int64).astype(np.uint64)
        if dtype == "int32":
            ref_signed = ref.astype(np.uint32).view(np.int32)
        else:
            ref_signed = ref.view(np.int64)
        np.testing.assert_array_equal(np.asarray(y.numpy()), ref_signed)

        xm = _misaligned_view_from_device(x)
        ym = jt.prod(xm, dim=-1)
        assert ym.sync().location() == "device"
        np.testing.assert_array_equal(np.asarray(ym.numpy()), ref_signed)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("rows", [6, 9])
@pytest.mark.parametrize("width", [17, 64, 1024, 4096])
@pytest.mark.parametrize("is_min", [False, True])
def test_p0_1_p1_2_fast_arg_reduce_earliest_nan_and_ties(dtype, rows, width, is_min):
    """Direct jt.ops.fast_arg_reduce covering both block (rows=6) and warp (rows=9) paths, NaN, ties, -0.0 signbit."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x_np = np.zeros((rows, width), dtype=np.float32)
        x_np[0, 1] = np.nan
        x_np[0, 2] = -9.0 if is_min else 9.0
        x_np[1, 3] = np.nan
        x_np[1, width - 2] = np.nan
        x_np[1, 0] = -10.0 if is_min else 10.0
        x_np[2, width - 1] = np.nan
        x_np[2, 0] = -5.0 if is_min else 5.0
        ext = -7.0 if is_min else 7.0
        x_np[3, 5] = ext
        x_np[3, width - 3] = ext
        x_np[4, :] = 1.0 if is_min else -1.0
        x_np[4, 0] = -0.0
        x_np[4, 1] = +0.0
        rng = np.random.default_rng(555 + width + rows)
        for r in range(5, rows):
            x_np[r] = rng.uniform(-3.0, 3.0, size=(width,)).astype(np.float32)

        x_base = jt.array(x_np).cast(dtype).sync()
        for use_misaligned in (False, True):
            x = _misaligned_view_from_device(x_base) if use_misaligned else x_base
            vals, idxs = jt.ops.fast_arg_reduce(x, is_min, False)
            assert vals.sync().location() == "device"
            assert idxs.sync().location() == "device"
            got_v = np.asarray(vals.float32().numpy())
            got_i = np.asarray(idxs.numpy())

            assert np.isnan(got_v[0]) and got_i[0] == 1
            assert np.isnan(got_v[1]) and got_i[1] == 3
            assert np.isnan(got_v[2]) and got_i[2] == width - 1
            assert got_v[3] == ext and got_i[3] == 5
            assert got_i[4] == 0 and got_v[4] == 0.0 and np.signbit(got_v[4])
            for r in range(5, rows):
                xr = np.asarray(x[r].float32().numpy())
                exp_i = int(np.argmin(xr) if is_min else np.argmax(xr))
                assert got_i[r] == exp_i
                assert got_v[r] == xr[exp_i]


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("rows", [6, 9])
@pytest.mark.parametrize("width", [17, 64, 1024, 4096])
@pytest.mark.parametrize("is_min", [False, True])
def test_p1_2_p1_5_fast_arg_reduce_int_exact_dtype(dtype, rows, width, is_min):
    """Direct integer fast_arg_reduce across both block (rows=6) and warp (rows=9) paths verifying values + indices."""
    _skip_if_no_cuda()
    np_dt = np.dtype(dtype)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, backend_fallback="error"):
        arr = np.zeros((rows, width), dtype=np_dt)
        if dtype == "int64":
            hi = np.int64((1 << 50) + 123)
            lo = np.int64(-(1 << 50) - 456)
            ext0 = lo if is_min else hi
            ext1 = np.int64(-(1 << 63)) if is_min else np.int64((1 << 63) - 1)
        else:
            hi = np.int32(2147483647)
            lo = np.int32(-2147483648)
            ext0 = lo if is_min else hi
            ext1 = ext0
        arr[:, 0] = 5
        arr[0, 3] = ext0
        arr[0, width - 2] = ext0
        arr[1, width - 1] = ext1
        x = jt.array(arr, dtype=dtype).sync()
        assert str(x.dtype) == dtype
        vals, idxs = jt.ops.fast_arg_reduce(x, is_min, False)
        assert vals.sync().location() == "device"
        assert idxs.sync().location() == "device"
        got_v = np.asarray(vals.numpy())
        got_i = np.asarray(idxs.numpy())
        assert got_i[0] == 3 and got_v[0] == ext0
        assert got_i[1] == width - 1 and got_v[1] == ext1


@pytest.mark.parametrize("width", [8, 128, 512])
def test_p0_2_fp32_cumprod_no_spurious_overflow_and_grad(width):
    """FP32 cumprod must not overflow intermediate packs on [1,1,1,2^-80,2^80,1,2^80,0]."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x_np = np.ones((4, width), dtype=np.float32)
        x_np[:, :8] = [1.0, 1.0, 1.0, 2.0 ** -80, 2.0 ** 80, 1.0, 2.0 ** 80, 0.0]
        x = jt.array(x_np).sync()
        y = jt.cumprod(x, dim=-1)
        assert y.sync().location() == "device"
        got = np.asarray(y.numpy())
        np.testing.assert_allclose(got[:, 4], 1.0, rtol=0, atol=0)
        np.testing.assert_allclose(got[:, 5], 1.0, rtol=0, atol=0)
        np.testing.assert_allclose(got[:, 6], 2.0 ** 80, rtol=0, atol=0)
        assert np.all(got[:, 7] == 0.0) and not np.any(np.isnan(got[:, 7]))

        rng = np.random.default_rng(77 + width)
        xs_np = rng.uniform(0.95, 1.05, size=(4, min(width, 32))).astype(np.float32)
        dy_np = rng.uniform(-1.0, 1.0, size=xs_np.shape).astype(np.float32)
        xs = jt.array(xs_np).sync().start_grad()
        ys = jt.cumprod(xs, dim=-1)
        gx = jt.grad((ys * jt.array(dy_np)).sum(), xs)
        x64 = xs_np.astype(np.float64)
        p64 = np.cumprod(x64, axis=-1)
        gref = np.cumsum((dy_np.astype(np.float64) * p64)[:, ::-1], axis=-1)[:, ::-1] / x64
        np.testing.assert_allclose(np.asarray(gx.numpy()), gref.astype(np.float32), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("width", [132, 256, 508, 511, 512, 1024])
def test_p0_1_fp32_cumsum_extreme_cancellation_and_grad(width):
    """P0-1: FP32 cumsum across warp and block thresholds preserves finite cancellation across warp boundaries."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x_np = np.zeros((4, width), dtype=np.float32)
        x_np[:, :8] = [0.0, 0.0, 0.0, -(2.0 ** 127), 2.0 ** 127, 0.0, 2.0 ** 127, -(2.0 ** 127)]
        x_np[1, :] = 0.0
        x_np[1, 31:36] = [-(2.0 ** 127), 2.0 ** 127, 0.0, 2.0 ** 127, -(2.0 ** 127)]
        x = jt.array(x_np).sync().start_grad()
        y = jt.cumsum(x, dim=-1)
        assert y.sync().location() == "device"
        got = np.asarray(y.numpy())
        assert np.all(np.isfinite(got))
        np.testing.assert_array_equal(got[0, 4:9], np.array([0.0, 0.0, 2.0 ** 127, 0.0, 0.0], dtype=np.float32))
        np.testing.assert_array_equal(got[1, 32:37], np.array([0.0, 0.0, 2.0 ** 127, 0.0, 0.0], dtype=np.float32))

        rng = np.random.default_rng(88 + width)
        xr_np = rng.uniform(-1.0, 1.0, size=(4, width)).astype(np.float32)
        dy_np = rng.uniform(-1.0, 1.0, size=(4, width)).astype(np.float32)
        xr = jt.array(xr_np).sync().start_grad()
        yr = jt.cumsum(xr, dim=-1)
        gx = jt.grad((yr * jt.array(dy_np)).sum(), xr)
        gref = np.cumsum(dy_np.astype(np.float64)[:, ::-1], axis=-1)[:, ::-1].astype(np.float32)
        np.testing.assert_allclose(np.asarray(gx.numpy()), gref, rtol=1e-4, atol=1e-4)


def test_p0_1_fp32_cumsum_large_outer_warp_path():
    """P0-1: outer > 2048 at width=512 selects k_scan_warp_f32 and stays overflow-free via warp-uniform FP64 fallback."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x_np = np.zeros((2050, 512), dtype=np.float32)
        x_np[2049, 31:36] = [-(2.0 ** 127), 2.0 ** 127, 0.0, 2.0 ** 127, -(2.0 ** 127)]
        x_np[0, 255:260] = [-(2.0 ** 127), 2.0 ** 127, 0.0, 2.0 ** 127, -(2.0 ** 127)]
        y = jt.cumsum(jt.array(x_np).sync(), dim=-1)
        assert y.sync().location() == "device"
        got = np.asarray(y.numpy())
        assert np.all(np.isfinite(got))
        np.testing.assert_array_equal(got[2049, 32:37], np.array([0.0, 0.0, 2.0 ** 127, 0.0, 0.0], dtype=np.float32))
        np.testing.assert_array_equal(got[0, 256:261], np.array([0.0, 0.0, 2.0 ** 127, 0.0, 0.0], dtype=np.float32))


@pytest.mark.parametrize("width", [132, 256, 508, 511, 512, 1024, 1025])
def test_p1_1_fp32_cumsum_prefix_consistency_across_suffixes(width):
    """P1-1: identical finite prefixes remain bitwise identical regardless of NaN/Inf/overflow suffixes."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x_np = np.zeros((4, width), dtype=np.float32)
        x_np[:, :3] = [2.0 ** 26, 1.0, -(2.0 ** 26)]
        # Row 0: zero suffix (baseline FP32 prefix)
        # Row 1: NaN suffix at last element
        x_np[1, -1] = np.nan
        # Row 2: finite overflow-producing suffix at last two elements
        x_np[2, -2:] = [2.0 ** 127, 2.0 ** 127]
        # Row 3: Inf inside tile 0 at index 10 (after prefix 0..2)
        x_np[3, 10] = np.inf
        y = jt.cumsum(jt.array(x_np).sync(), dim=-1)
        assert y.sync().location() == "device"
        got = np.asarray(y.numpy())
        # Unaffected prefixes must be bitwise identical to the zero-suffix row.
        np.testing.assert_array_equal(got[1, :width - 1], got[0, :width - 1])
        np.testing.assert_array_equal(got[2, :width - 2], got[0, :width - 2])
        np.testing.assert_array_equal(got[3, :10], got[0, :10])
        assert np.isnan(got[1, -1])
        assert np.isinf(got[2, -1]) and got[2, -1] > 0
        assert np.isinf(got[3, 10]) and got[3, 10] > 0


def test_p1_2_fp16_cumsum_exact_cancellation():
    """FP16 cumsum preserves exact 32-lane FP32 arithmetic order."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x_np = np.zeros((3, 8), dtype=np.float16)
        x_np[:, :3] = [np.float16(2.0 ** -10), np.float16(32768.0), np.float16(-32768.0)]
        x = jt.array(x_np.astype(np.float32)).cast("float16").sync()
        y = jt.cumsum(x, dim=-1)
        assert y.sync().location() == "device"
        got = np.asarray(y.float32().numpy())
        np.testing.assert_allclose(got[:, 2], 2.0 ** -10, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("width", [16, 64, 256, 512])
@pytest.mark.parametrize("op_name", ["cummax", "cummin"])
def test_p2_1_cumminmax_earliest_tie_nan_signed_zero(dtype, width, op_name):
    """P2-1: cummax/cummin retain earliest index + exact -0.0 signbit on repeated extrema, NaNs, and +/-0.0 ties."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(303 + width)
        x_np = rng.uniform(-2.0, 2.0, size=(5, width)).astype(np.float32)
        ext = -5.0 if op_name == "cummin" else 5.0
        x_np[0, 3] = ext
        x_np[0, width // 2] = ext
        x_np[1, 4] = np.nan
        x_np[1, 10] = np.nan
        x_np[2, :] = 1.0 if op_name == "cummin" else -1.0
        x_np[2, 0] = -0.0
        x_np[2, 1] = +0.0

        x = jt.array(x_np).cast(dtype).sync()
        x_ref = np.asarray(x.float32().numpy())
        vals, idxs = getattr(jt, op_name)(x, dim=-1)
        assert vals.sync().location() == "device"
        assert idxs.sync().location() == "device"
        got_v = np.asarray(vals.float32().numpy())
        got_i = np.asarray(idxs.numpy())

        ref_v = np.empty_like(x_ref)
        ref_i = np.empty((5, width), dtype=np.int64)
        for r in range(5):
            bv = x_ref[r, 0]
            bi = 0
            ref_v[r, 0] = bv
            ref_i[r, 0] = bi
            for c in range(1, width):
                v = x_ref[r, c]
                if np.isnan(bv):
                    pass
                elif np.isnan(v) or (v < bv if op_name == "cummin" else v > bv):
                    bv = v
                    bi = c
                ref_v[r, c] = bv
                ref_i[r, c] = bi
        np.testing.assert_array_equal(got_i, ref_i)
        finite_mask = ~np.isnan(ref_v)
        np.testing.assert_allclose(got_v[finite_mask], ref_v[finite_mask], rtol=0, atol=0)
        assert np.all(np.isnan(got_v[~finite_mask]))
        zero_mask = finite_mask & (ref_v == 0.0)
        if np.any(zero_mask):
            np.testing.assert_array_equal(np.signbit(got_v[zero_mask]), np.signbit(ref_v[zero_mask]))


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("rows", [6, 9])
@pytest.mark.parametrize("width", [17, 64, 4096])
def test_p1_3_fast_reduce_ext_norm_p2_nan_inf_and_grad(dtype, rows, width):
    """P1-3: direct jt.ops.fast_reduce_ext(x, 2, 0.0, False) exercises k_norm_p2_warp/block forward & backward."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(404 + width + rows)
        x_np = rng.uniform(-2.0, 2.0, size=(rows, width)).astype(np.float32)
        x_np[0, 5] = np.nan
        x_np[1, 7] = np.inf
        x = jt.array(x_np).cast(dtype).sync()
        y = jt.ops.fast_reduce_ext(x, 2, 0.0, False)
        assert y.sync().location() == "device"
        got = np.asarray(y.float32().numpy())
        assert np.isnan(got[0])
        assert np.isinf(got[1])
        x_ref = np.asarray(x[2:].float32().numpy()).astype(np.float64)
        ref = np.sqrt(np.sum(x_ref * x_ref, axis=-1)).astype(np.float32)
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)
        np.testing.assert_allclose(got[2:], ref, rtol=rtol, atol=atol)

        xf = jt.array(x_np[2:]).cast(dtype).sync().start_grad()
        yf = jt.ops.fast_reduce_ext(xf, 2, 0.0, False)
        dy_np = rng.uniform(0.5, 1.5, size=(rows - 2,)).astype(np.float32)
        dy = jt.array(dy_np).cast(dtype).sync()
        gx = jt.grad((yf * dy).sum(), xf)
        assert gx.sync().location() == "device"
        gref = (x_ref / ref[:, None]) * np.asarray(dy.float32().numpy())[:, None]
        np.testing.assert_allclose(np.asarray(gx.float32().numpy()), gref.astype(np.float32), rtol=rtol, atol=atol)


@pytest.mark.parametrize("rows", [6, 9])
@pytest.mark.parametrize("width", [17, 64, 4096])
def test_p1_3_bool_any_all_and_count_nonzero_swar_noncanonical_bytes(rows, width):
    """P1-3: exercises k_reduce_bool_or_cnz_{warp,block}<DT, 5/6/7> with noncanonical bool bytes and FP/int count_nonzero."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, backend_fallback="error"):
        raw = np.zeros((rows, width), dtype=np.uint8)
        raw[1, width - 1] = 2
        raw[2, :] = 5
        raw[3, :] = 255
        raw[3, width // 2] = 0
        raw[4, 0] = 7
        raw[4, 7] = 128
        raw[5, ::3] = 3
        if rows > 6:
            raw[6, :] = 42
            raw[7, 1::2] = 9
            raw[8, 0] = 254

        x = jt.array(raw.view(np.bool_)).sync()
        assert str(x.dtype) == "bool"
        # P2-2: verify raw noncanonical byte payloads ({2,5,7,9,42,128,254,255}) remain uncanonicalized on device.
        np.testing.assert_array_equal(np.asarray(x.numpy()).view(np.uint8), raw)

        y_any = jt.any(x, dim=-1)
        y_all = jt.all(x, dim=-1)
        y_cnz = jt.count_nonzero(x, dim=-1)
        assert y_any.sync().location() == "device"
        assert y_all.sync().location() == "device"
        assert y_cnz.sync().location() == "device"
        assert str(y_cnz.dtype) == "int64"

        ref_bool = raw != 0
        np.testing.assert_array_equal(np.asarray(y_any.numpy()), ref_bool.any(axis=-1))
        np.testing.assert_array_equal(np.asarray(y_all.numpy()), ref_bool.all(axis=-1))
        np.testing.assert_array_equal(np.asarray(y_cnz.numpy()), ref_bool.sum(axis=-1, dtype=np.int64))

        for dt in ("float32", "float16", "bfloat16"):
            f_np = np.zeros((rows, width), dtype=np.float32)
            f_np[0, 0] = -0.0
            f_np[1, 3] = np.nan
            f_np[2, :5] = [1.0, -0.0, 0.0, -2.5, np.nan]
            xf = jt.array(f_np).cast(dt).sync()
            cf = jt.count_nonzero(xf, dim=-1)
            assert cf.sync().location() == "device"
            assert str(cf.dtype) == "int64"
            got_cf = np.asarray(cf.numpy())
            assert got_cf[0] == 0
            assert got_cf[1] == 1
            assert got_cf[2] == 3

        for dt in ("int32", "int64"):
            i_np = np.zeros((rows, width), dtype=np.dtype(dt))
            i_np[1, 0] = 7
            i_np[1, width - 1] = -3
            i_np[2, ::2] = 2
            xi = jt.array(i_np, dtype=dt).sync()
            ci = jt.count_nonzero(xi, dim=-1)
            assert ci.sync().location() == "device"
            assert str(ci.dtype) == "int64"
            np.testing.assert_array_equal(np.asarray(ci.numpy()), np.count_nonzero(i_np, axis=-1))


@pytest.mark.parametrize("shape", [(32, 160, 512), (32, 161, 516), (128, 160, 512)])
def test_p1_4_p2_2_strided_f32_vec4_and_streaming_dispatch(shape):
    """P1-4 & P2-2: exercises tiles_v4 >= 128 && dim_size >= 128 including >32 MiB streaming threshold."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(707 + shape[0] + shape[1])
        x_np = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
        x = jt.array(x_np).sync()
        for op_name, np_fn in [("sum", np.sum), ("mean", np.mean), ("max", np.max), ("min", np.min)]:
            y = getattr(x, op_name)(dim=1)
            assert y.sync().location() == "device"
            ref = np_fn(x_np.astype(np.float64), axis=1).astype(np.float32)
            np.testing.assert_allclose(np.asarray(y.numpy()), ref, rtol=1e-4, atol=1e-4)


def test_p1_6_p2_2_empty_dimensions_and_identities():
    """P1-6 & P2-2: zero-row (0, 64), zero-width (4, 0) identities, and empty-axis arg-reduction rejection."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
        xe = jt.zeros((0, 64), dtype="float32").sync()
        assert jt.prod(xe, dim=-1).shape == [0]
        assert jt.cumsum(xe, dim=-1).shape == [0, 64]
        assert jt.any(jt.zeros((0, 64), dtype="bool").sync(), dim=-1).shape == [0]

        zw = jt.zeros((4, 0), dtype="float32").sync()
        np.testing.assert_array_equal(np.asarray(jt.prod(zw, dim=-1).numpy()), np.ones((4,), dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(jt.sum(zw, dim=-1).numpy()), np.zeros((4,), dtype=np.float32))
        zw_b = jt.zeros((4, 0), dtype="bool").sync()
        np.testing.assert_array_equal(np.asarray(jt.any(zw_b, dim=-1).numpy()), np.zeros((4,), dtype=bool))
        np.testing.assert_array_equal(np.asarray(jt.all(zw_b, dim=-1).numpy()), np.ones((4,), dtype=bool))
        np.testing.assert_array_equal(np.asarray(jt.count_nonzero(zw_b, dim=-1).numpy()), np.zeros((4,), dtype=np.int64))

        with pytest.raises(RuntimeError, match="non-empty reduction dim"):
            v, i = jt.ops.fast_arg_reduce(zw, False, False)
            v.sync()
