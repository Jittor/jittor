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


def _seq_cumminmax_ref(x_ref, is_min):
    """Independent sequential PyTorch-exact reference (latest tie, latest NaN, winning signed zero)."""
    rows, width = x_ref.shape
    ref_v = np.empty_like(x_ref)
    ref_i = np.empty((rows, width), dtype=np.int64)
    for r in range(rows):
        bv = x_ref[r, 0]
        bi = 0
        ref_v[r, 0] = bv
        ref_i[r, 0] = 0
        for c in range(1, width):
            v = x_ref[r, c]
            if np.isnan(v) or (not np.isnan(bv) and (v <= bv if is_min else v >= bv)):
                bv = v
                bi = c
            ref_v[r, c] = bv
            ref_i[r, c] = bi
    return ref_v, ref_i


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize(
    "width",
    [4, 7, 12, 31, 32, 33, 60, 64, 65, 68, 72, 124, 128, 129, 132, 248, 256, 257, 260, 264, 520],
)
@pytest.mark.parametrize("op_name", ["cummax", "cummin"])
def test_p2_1_cumminmax_latest_tie_nan_signed_zero_all_kernels(dtype, width, op_name):
    """PyTorch-exact latest-tie, latest-NaN, winning signed-zero, and all-inf across all CUDA kernel paths."""
    _skip_if_no_cuda()
    is_min = (op_name == "cummin")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(303 + width)
        rows = 7  # odd row count exercises half-warp participation in subwarp vec4
        x_np = rng.uniform(-2.0, 2.0, size=(rows, width)).astype(np.float32)
        ext = -5.0 if is_min else 5.0
        # Row 0: repeated extrema across tile/subwarp/vec boundaries
        for pos in (0, 3, 4, 7, 8, 31, 32, 63, 64, 127, 128, 255, 256, width // 2, width - 1):
            if pos < width:
                x_np[0, pos] = ext
        # Row 1: repeated NaNs across boundaries
        for pos in (1, 4, 7, 8, 31, 32, 127, 128, 255, 256, width - 1):
            if pos < width:
                x_np[1, pos] = np.nan
        # Row 2: leading NaN + later NaN
        x_np[2, 0] = np.nan
        if width > 2:
            x_np[2, width - 1] = np.nan
        # Row 3: alternating -0.0 / +0.0 winning ties
        x_np[3, :] = 1.0 if is_min else -1.0
        x_np[3, 0] = -0.0
        if width > 1:
            x_np[3, 1] = +0.0
        if width > 2:
            x_np[3, 2] = -0.0
        # Row 4: all extremal infinities (-inf for cummax, +inf for cummin) -> checks inactive suffix sentinel safety
        x_np[4, :] = np.inf if is_min else -np.inf
        # Row 5: all equal finite ties
        x_np[5, :] = -3.0

        # Check both direct materialized stop_grad execution and differentiable graph execution
        for stop_in in (True, False):
            x = jt.array(x_np).cast(dtype)
            if stop_in:
                x = x.stop_grad().sync()
            else:
                x = x.sync().start_grad()
            x_ref = np.asarray(x.float32().numpy())
            vals, idxs = getattr(jt, op_name)(x, dim=-1)
            assert vals.sync().location() == "device"
            assert idxs.sync().location() == "device"
            assert idxs.is_stop_grad()
            got_v = np.asarray(vals.float32().numpy())
            got_i = np.asarray(idxs.numpy())

            ref_v, ref_i = _seq_cumminmax_ref(x_ref, is_min)
            np.testing.assert_array_equal(got_i, ref_i)
            finite_mask = ~np.isnan(ref_v)
            np.testing.assert_allclose(got_v[finite_mask], ref_v[finite_mask], rtol=0, atol=0)
            assert np.all(np.isnan(got_v[~finite_mask]))
            zero_mask = finite_mask & (ref_v == 0.0)
            if np.any(zero_mask):
                np.testing.assert_array_equal(np.signbit(got_v[zero_mask]), np.signbit(ref_v[zero_mask]))

            if not stop_in and width in (7, 64, 129, 256):
                w_np = rng.uniform(0.5, 2.0, size=(rows, width)).astype(np.float32)
                w = jt.array(w_np).cast(dtype).stop_grad()
                w_q = np.asarray(w.float32().numpy())
                dx = jt.grad((vals * w).sum(), x)
                assert dx.sync().location() == "device"
                ref_dx = np.zeros_like(w_q)
                for r in range(rows):
                    np.add.at(ref_dx[r], ref_i[r], w_q[r])
                tol = 1e-4 if dtype == "float32" else (3e-2 if dtype == "bfloat16" else 2e-2)
                np.testing.assert_allclose(np.asarray(dx.float32().numpy()), ref_dx, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("op_name", ["cummax", "cummin"])
def test_cumminmax_strided_noncontig_discarded_idx_and_fp32_grad_acc(dtype, op_name):
    """Strided fibers, non-contiguous transpose/slice views, discarded indices backward, and FP16/BF16 FP32 grad acc."""
    _skip_if_no_cuda()
    is_min = (op_name == "cummin")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(707)
        # 1. Strided fibers along middle dim (3, 129, 7), dim=1
        arr = rng.uniform(-2.0, 2.0, size=(3, 129, 7)).astype(np.float32)
        ext = -5.0 if is_min else 5.0
        arr[0, 5, :] = ext
        arr[0, 99, :] = ext
        arr[1, 10, :] = np.nan
        arr[1, 100, :] = np.nan
        x = jt.array(arr).cast(dtype).start_grad()
        x_q = np.asarray(x.float32().numpy())
        vals, idxs = getattr(jt, op_name)(x, dim=1)
        assert idxs.is_stop_grad()
        got_v = np.asarray(vals.float32().numpy())
        got_i = np.asarray(idxs.numpy())
        x_flat = np.moveaxis(x_q, 1, -1).reshape(-1, 129)
        rv, ri = _seq_cumminmax_ref(x_flat, is_min)
        rv = np.moveaxis(rv.reshape(3, 7, 129), -1, 1)
        ri = np.moveaxis(ri.reshape(3, 7, 129), -1, 1)
        np.testing.assert_array_equal(got_i, ri)
        fin = ~np.isnan(rv)
        np.testing.assert_allclose(got_v[fin], rv[fin], rtol=0, atol=0)
        assert np.all(np.isnan(got_v[~fin]))

        # 2. Non-contiguous transposed view + immediately discarded indices still differentiates accurately
        x_base = jt.array(arr).cast(dtype).start_grad()
        x_t = x_base.transpose(0, 2, 1)  # (3, 7, 129), non-contiguous
        w_t = jt.array(rng.uniform(0.5, 1.5, size=(3, 7, 129)).astype(np.float32)).cast(dtype).stop_grad()
        w_q = np.asarray(w_t.float32().numpy())
        y_only = getattr(jt, op_name)(x_t, dim=-1).values
        y_only.sync()
        dx_base = jt.grad((y_only * w_t).sum(), x_base)
        dx_t_got = np.transpose(np.asarray(dx_base.float32().numpy()), (0, 2, 1))
        ref_dx = np.zeros_like(w_q)
        ri_t = np.transpose(ri, (0, 2, 1))
        for b in range(3):
            for c in range(7):
                np.add.at(ref_dx[b, c], ri_t[b, c], w_q[b, c])
        tol = 1e-4 if dtype == "float32" else (3e-2 if dtype == "bfloat16" else 2e-2)
        np.testing.assert_allclose(dx_t_got, ref_dx, rtol=tol, atol=tol)

        # 3. Long-run FP16/BF16 backward accumulation (L=4096, avoids BF16@256 / FP16@2048 saturation)
        #    and cancellation ([40000, 40000, -40000] -> 40000) and repeated-NaN long gap
        if dtype in ("float16", "bfloat16"):
            a_np = np.zeros((4096,), dtype=np.float32)
            a_np[0] = -10.0 if is_min else 10.0
            xa = jt.array(a_np).cast(dtype).start_grad()
            va = getattr(jt, op_name)(xa, dim=0).values
            dxa = jt.grad(va.float32().sum(), xa)
            assert float(dxa[0].float32().item()) == 4096.0
            assert float(dxa[1:].float32().abs().max().item()) == 0.0

            b_np = np.array([-10.0 if is_min else 10.0, 0.0, 0.0], dtype=np.float32)
            xb = jt.array(b_np).cast(dtype).start_grad()
            vb = getattr(jt, op_name)(xb, dim=0).values
            wb = jt.array(np.array([40000.0, 40000.0, -40000.0], dtype=np.float32)).cast(dtype).stop_grad()
            dxb = jt.grad((vb * wb).sum(), xb)
            expected_b = float(jt.array([40000.0]).cast(dtype).float32().item())
            assert float(dxb[0].float32().item()) == expected_b

            c_np = np.zeros((4096,), dtype=np.float32)
            c_np[0] = np.nan
            c_np[2048] = np.nan
            xc = jt.array(c_np).cast(dtype).start_grad()
            vc = getattr(jt, op_name)(xc, dim=0).values
            dxc = jt.grad(vc.float32().sum(), xc)
            assert float(dxc[0].float32().item()) == 2048.0
            assert float(dxc[2048].float32().item()) == 2048.0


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


def test_cumminmax_explicit_cpu_tensor_under_cuda():
    """Explicit CPU tensor must keep CPU placement inside cummax/cummin when use_cuda=1."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1):
        arr = np.array([1.0, 3.0, 3.0, np.nan, 5.0, np.nan], dtype=np.float32)
        x_cpu = jt.array(arr).cpu().start_grad()
        v, i = jt.cummax(x_cpu, dim=0)
        assert v.placement_backend == 0 and i.placement_backend == 0
        np.testing.assert_array_equal(np.asarray(i.numpy()), np.array([0, 1, 2, 3, 3, 5], dtype=np.int64))
        w = jt.array(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)).cpu().stop_grad()
        dx = jt.grad((v * w).sum(), x_cpu)
        assert dx.placement_backend == 0
        np.testing.assert_allclose(np.asarray(dx.numpy()), np.array([1.0, 2.0, 3.0, 9.0, 0.0, 6.0], dtype=np.float32))

        x_empty = jt.zeros((2, 0), dtype="float32").cpu()
        ve, ie = jt.cummin(x_empty, dim=1)
        assert ve.placement_backend == 0 and ie.placement_backend == 0
        assert tuple(ve.shape) == (2, 0) and tuple(ie.shape) == (2, 0)
