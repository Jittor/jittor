import numpy as np
import pytest
import jittor as jt
from jittor._runtime.dispatch import backend_op


def _skip_if_no_cuda():
    if not jt.has_cuda:
        pytest.skip("CUDA not available")


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(4, 17), (8, 64), (8, 512), (2, 4097)])
def test_reduce_ext_kinds_5_to_9_parity_and_grad(dtype, shape):
    """Unified reduce_ext kinds 5..9 (prod, sum, mean, amax, amin) fwd + bwd + direct/lazy parity."""
    _skip_if_no_cuda()
    reduce_ext = backend_op("reduce_ext")
    assert reduce_ext is not None

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(701 + shape[1])
        # Keep prod inputs near 1 to avoid fp16/bf16 overflow on wide rows.
        prod_np = rng.uniform(0.999, 1.001, size=shape).astype(np.float32)
        gen_np = rng.uniform(-2.0, 2.0, size=shape).astype(np.float32)
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)

        for kind, vals, np_fn in (
            (5, prod_np, lambda a: np.prod(a.astype(np.float64), axis=-1)),
            (6, gen_np, lambda a: np.sum(a.astype(np.float64), axis=-1)),
            (7, gen_np, lambda a: np.mean(a.astype(np.float64), axis=-1)),
            (8, gen_np, lambda a: np.max(a.astype(np.float64), axis=-1)),
            (9, gen_np, lambda a: np.min(a.astype(np.float64), axis=-1)),
        ):
            x = jt.array(vals).cast(dtype).sync().stop_grad()
            x_ref = np.asarray(x.float32().numpy())
            y_direct = reduce_ext(x, kind, 0.0, False)
            assert y_direct is not None
            y_lazy = reduce_ext(x + 0.0, kind, 0.0, False)
            assert y_lazy is not None

            ref = np_fn(x_ref).astype(np.float32)
            np.testing.assert_allclose(np.asarray(y_direct.float32().numpy()), ref, rtol=rtol, atol=atol)
            np.testing.assert_allclose(
                np.asarray(y_direct.float32().numpy()),
                np.asarray(y_lazy.float32().numpy()),
                rtol=rtol,
                atol=atol,
            )

            # Backward check on representative shapes
            if shape[1] <= 64:
                xt = jt.array(vals).cast(dtype).sync().start_grad()
                yt = reduce_ext(xt, kind, 0.0, False)
                w = jt.array(rng.uniform(0.5, 1.5, size=(shape[0],)).astype(np.float32)).cast(dtype).sync().stop_grad()
                loss = (yt * w).sum()
                gx = np.asarray(jt.grad(loss, xt).float32().numpy())
                w_ref = np.asarray(w.float32().numpy(), dtype=np.float64)[:, None]
                xr64 = x_ref.astype(np.float64)
                if kind == 5:
                    # Exact product gradient
                    p = np.prod(xr64, axis=-1, keepdims=True)
                    g_ref = w_ref * (p / xr64)
                elif kind == 6:
                    g_ref = np.broadcast_to(w_ref, xr64.shape)
                elif kind == 7:
                    g_ref = np.broadcast_to(w_ref / xr64.shape[-1], xr64.shape)
                elif kind == 8:
                    mx = np.max(xr64, axis=-1, keepdims=True)
                    mask = (xr64 == mx).astype(np.float64)
                    g_ref = w_ref * mask / np.sum(mask, axis=-1, keepdims=True)
                else:
                    mn = np.min(xr64, axis=-1, keepdims=True)
                    mask = (xr64 == mn).astype(np.float64)
                    g_ref = w_ref * mask / np.sum(mask, axis=-1, keepdims=True)
                np.testing.assert_allclose(gx, g_ref.astype(np.float32), rtol=rtol, atol=atol)


def test_reduce_ext_prod_zero_and_amax_tie_gradients():
    """Verify exact prod grad for 0/1/2+ zeros and tie-splitting + NaN for amax/amin."""
    _skip_if_no_cuda()
    reduce_ext = backend_op("reduce_ext")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        # Prod with 0, 1, and 2 zeros
        arr = np.array([
            [2.0, 3.0, 4.0, 5.0],
            [2.0, 0.0, 4.0, 5.0],
            [0.0, 3.0, 0.0, 5.0],
        ], dtype=np.float32)
        x = jt.array(arr).sync().start_grad()
        w = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32)).sync().stop_grad()
        y = reduce_ext(x, 5, 0.0, False)
        gx = np.asarray(jt.grad((y * w).sum(), x).numpy())
        expected = np.array([
            [60.0, 40.0, 30.0, 24.0],
            [0.0, 80.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float32)
        np.testing.assert_allclose(gx, expected, rtol=1e-5, atol=1e-5)

        # Tie-splitting on amax/amin
        tie_arr = np.array([
            [3.0, 1.0, 3.0, 2.0],
            [-5.0, -5.0, -5.0, 1.0],
        ], dtype=np.float32)
        xt = jt.array(tie_arr).sync().start_grad()
        ymax = reduce_ext(xt, 8, 0.0, False)
        gmax = np.asarray(jt.grad(ymax.sum(), xt).numpy())
        np.testing.assert_allclose(
            gmax,
            np.array([[0.5, 0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )
        xt2 = jt.array(tie_arr).sync().start_grad()
        ymin = reduce_ext(xt2, 9, 0.0, False)
        gmin = np.asarray(jt.grad(ymin.sum(), xt2).numpy())
        np.testing.assert_allclose(
            gmin,
            np.array([[0.0, 1.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]], dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.parametrize("shape", [(4, 17), (4, 512), (2, 4097)])
def test_reduce_ext_int32_to_int64_and_bool_any_all(shape):
    """Verify int32->int64 prod/sum without int32 overflow, int64/int32 amax/amin, and bool any/all."""
    _skip_if_no_cuda()
    reduce_ext = backend_op("reduce_ext")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        # int32->int64 sum exceeding int32 max
        big_sum = np.full(shape, 200_000_000, dtype=np.int32)
        xs = jt.array(big_sum).sync().stop_grad()
        ys = reduce_ext(xs, 6, 1.0, False)
        assert str(ys.dtype) == "int64"
        np.testing.assert_array_equal(np.asarray(ys.numpy()), np.sum(big_sum.astype(np.int64), axis=-1))

        # int32->int64 prod exceeding int32 max
        p_arr = np.ones(shape, dtype=np.int32)
        p_arr[:, :4] = np.array([1000, 1000, 1000, 1000], dtype=np.int32)
        xp = jt.array(p_arr).sync().stop_grad()
        yp = reduce_ext(xp, 5, 1.0, False)
        assert str(yp.dtype) == "int64"
        np.testing.assert_array_equal(np.asarray(yp.numpy()), np.full((shape[0],), 10**12, dtype=np.int64))

        # int32 amax/amin
        rng = np.random.default_rng(77 + shape[1])
        ia = rng.integers(-10000, 10000, size=shape, dtype=np.int32)
        xi = jt.array(ia).sync().stop_grad()
        np.testing.assert_array_equal(np.asarray(reduce_ext(xi, 8, 0.0, False).numpy()), ia.max(axis=-1))
        np.testing.assert_array_equal(np.asarray(reduce_ext(xi, 9, 0.0, False).numpy()), ia.min(axis=-1))

        # bool any / all via public jt.any / jt.all and reduce_ext kinds 10 / 11
        ba = np.zeros(shape, dtype=np.bool_)
        ba[0, :] = True
        ba[1, -1] = True
        xb = jt.array(ba).sync().stop_grad()
        np.testing.assert_array_equal(np.asarray(jt.any(xb, dim=-1).numpy()), ba.any(axis=-1))
        np.testing.assert_array_equal(np.asarray(jt.all(xb, dim=-1).numpy()), ba.all(axis=-1))


@pytest.mark.parametrize("width", [16, 32, 64, 512, 2048])
def test_cumprod_adversarial_zero_overflow_subnormal(width):
    """Exact sequential fallback in warp & block cumprod kernels must never produce NaN on zero*inf rows."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        arr = np.ones((4, width), dtype=np.float32)
        # Row 0: zero followed by huge values (prefix scan without zero-guard gives 0 * inf = NaN)
        arr[0, 0] = 0.0
        arr[0, 1] = 1e30
        arr[0, 2] = 1e30
        arr[0, width // 2] = 1e30
        # Row 1: subnormal & huge recovery
        arr[1, 0] = 1e-30
        arr[1, 1] = 1e30
        arr[1, 2] = 1e30
        arr[1, 3] = 1e-30
        # Row 2: zero mid-row after huge values
        arr[2, 0] = 1e20
        arr[2, 1] = 1e20
        arr[2, 2] = 0.0
        arr[2, 3] = 2.0
        # Row 3: alternating signs
        arr[3, :8] = np.array([1.0, -2.0, 0.5, -1.0, 2.0, -0.5, 1.0, -1.0], dtype=np.float32)

        x = jt.array(arr).sync().stop_grad()
        y = jt.cumprod(x, dim=-1)
        out = np.asarray(y.numpy())
        # Compute exact FP32 sequential reference
        ref = np.empty_like(arr)
        for r in range(arr.shape[0]):
            acc = np.float32(1.0)
            for c in range(width):
                acc = np.float32(acc * arr[r, c])
                ref[r, c] = acc
        # Row 0 must be all zeros (no NaN)
        assert not np.isnan(out[0]).any(), f"Row 0 had NaN for width={width}"
        np.testing.assert_array_equal(out[0], ref[0])
        # Row 1 & Row 3 exact match
        np.testing.assert_allclose(out[1], ref[1], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out[3], ref[3], rtol=1e-5, atol=1e-5)
        # Row 2: inf*0 -> NaN matches sequential FP32 semantics
        np.testing.assert_array_equal(np.isnan(out[2]), np.isnan(ref[2]))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_cumminmax_and_arg_reduce_parity_and_misaligned(dtype):
    """Verify cummax, cummin, argmax, argmin, max/min(dim=-1), var, std on aligned & misaligned inputs."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(88)
        arr = rng.uniform(-5.0, 5.0, size=(8, 129)).astype(np.float32)
        x_sync = jt.array(arr).cast(dtype).detach().sync()
        base = jt.concat([jt.zeros((1,), dtype=x_sync.dtype), x_sync.reshape((-1,))], dim=0).sync()
        x = base._strided_view((8, 129), (129, 1), 1).sync()
        assert x._storage_address % 16 != 0
        xr = np.asarray(x.float32().numpy())
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)

        def _ref_idx(a, is_min):
            out = np.empty(a.shape, dtype=np.int64)
            for r in range(a.shape[0]):
                bv, bi = a[r, 0], 0
                out[r, 0] = 0
                for c in range(1, a.shape[1]):
                    v = a[r, c]
                    if np.isnan(v) or (not np.isnan(bv) and (v <= bv if is_min else v >= bv)):
                        bv, bi = v, c
                    out[r, c] = bi
            return out

        cm_vals, cm_idx = jt.cummax(x, dim=-1)
        cn_vals, cn_idx = jt.cummin(x, dim=-1)
        ref_max = np.maximum.accumulate(xr, axis=-1)
        ref_min = np.minimum.accumulate(xr, axis=-1)
        np.testing.assert_allclose(np.asarray(cm_vals.float32().numpy()), ref_max, rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(cn_vals.float32().numpy()), ref_min, rtol=rtol, atol=atol)
        np.testing.assert_array_equal(np.asarray(cm_idx.numpy()), _ref_idx(xr, False))
        np.testing.assert_array_equal(np.asarray(cn_idx.numpy()), _ref_idx(xr, True))

        # Vector-width (256) misaligned view (offset 1): alignment alone gates vec4/vec8 eligibility
        arr256 = rng.uniform(-5.0, 5.0, size=(4, 256)).astype(np.float32)
        arr256[0, 10] = arr256[0, 200] = 6.0
        arr256[1, 10] = arr256[1, 200] = -6.0
        arr256[2, 5] = arr256[2, 130] = np.nan
        xs256 = jt.array(arr256).cast(dtype).detach().sync()
        b256 = jt.concat([jt.zeros((1,), dtype=xs256.dtype), xs256.reshape((-1,))], dim=0).sync()
        x256 = b256._strided_view((4, 256), (256, 1), 1).sync()
        assert x256._storage_address % 16 != 0
        xr256 = np.asarray(x256.float32().numpy())
        for fn, is_min in ((jt.cummax, False), (jt.cummin, True)):
            vv, ii = fn(x256, dim=-1)
            np.testing.assert_array_equal(np.asarray(ii.numpy()), _ref_idx(xr256, is_min))

        idx_max, val_max = jt.argmax(x, dim=-1)
        idx_min, val_min = jt.argmin(x, dim=-1)
        np.testing.assert_allclose(np.asarray(val_max.float32().numpy()), xr.max(axis=-1), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(val_min.float32().numpy()), xr.min(axis=-1), rtol=rtol, atol=atol)
        np.testing.assert_array_equal(np.asarray(idx_max.numpy()), xr.argmax(axis=-1))
        np.testing.assert_array_equal(np.asarray(idx_min.numpy()), xr.argmin(axis=-1))

        np.testing.assert_allclose(
            np.asarray(jt.var(x, dim=-1, unbiased=True).float32().numpy()),
            xr.astype(np.float64).var(axis=-1, ddof=1).astype(np.float32),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            np.asarray(jt.std(x, dim=-1).float32().numpy()),
            xr.astype(np.float64).std(axis=-1, ddof=1).astype(np.float32),
            rtol=rtol,
            atol=atol,
        )


@pytest.mark.parametrize("width", [64, 512])
def test_cumprod_near_fltmax_reassociation_and_multitile_carry(width):
    """Exact sequential parity near FLT_MAX where 1-ULP reassociation can flip overflow & tile carry."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        arr = np.ones((3, width), dtype=np.float32)
        # Row 0: near-FLT_MAX sequential overflow at lane 1 followed by 0.5 recovery; carry to tile 1 must be +inf
        arr[0, 0] = np.float32(2.0e38)
        arr[0, 1] = np.float32(1.8)
        arr[0, 2] = np.float32(0.5)
        arr[0, 32] = np.float32(0.25)
        # Row 1: exact boundary 1.7014118e38 * 2.0000002 -> +inf sequentially, then 0.5
        arr[1, 0] = np.float32(1.7014118e38)
        arr[1, 1] = np.float32(2.0000002)
        arr[1, 2] = np.float32(0.5)
        # Row 2: near-underflow recovery across tile boundary
        arr[2, 30] = np.float32(1.0e-20)
        arr[2, 31] = np.float32(1.0e-20)
        arr[2, 32] = np.float32(1.0e20)

        x = jt.array(arr).sync().stop_grad()
        yd = jt.cumprod(x, dim=-1)
        yl = jt.cumprod(x + 0.0, dim=-1)
        assert yd.is_finished and yd.location() == "device"
        assert not yl.is_finished

        ref = np.empty_like(arr)
        for r in range(arr.shape[0]):
            acc = np.float32(1.0)
            for c in range(width):
                acc = np.float32(acc * arr[r, c])
                ref[r, c] = acc

        out_d = np.asarray(yd.numpy())
        out_l = np.asarray(yl.numpy())
        np.testing.assert_array_equal(np.isinf(out_d), np.isinf(ref))
        np.testing.assert_array_equal(out_d, ref)
        np.testing.assert_array_equal(out_l, ref)


def test_direct_exec_flags_override_and_i32_cast_unwrap():
    """Verify is_finished on direct-exec, lazy fallback on pending, custom all/any override, and i32->i64 cast unwrap."""
    _skip_if_no_cuda()
    from jittor._runtime.dispatch import override_kernel
    reduce_ext = backend_op("reduce_ext")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x = jt.array(np.ones((8, 64), dtype=np.float32)).sync().stop_grad()
        for kind in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
            yd = reduce_ext(x, kind, 0.0, False)
            yl = reduce_ext(x + 0.0, kind, 0.0, False)
            assert yd.is_finished and yd.location() == "device", f"kind={kind} did not direct-exec"
            assert not yl.is_finished, f"kind={kind} lazy unexpectedly finished"

        # Unwrap lazy int32->int64 cast into direct int32->int64 prod/sum
        xi = jt.array(np.full((4, 32), 2, dtype=np.int32)).sync().stop_grad()
        y_prod = reduce_ext(xi.int64(), 5, 0.0, False)
        assert y_prod.is_finished and str(y_prod.dtype) == "int64"
        np.testing.assert_array_equal(np.asarray(y_prod.numpy()), np.full((4,), 2**32, dtype=np.int64))

        # Custom override for tensor.all / tensor.any preserved
        xb = jt.array(np.ones((4, 8), dtype=np.bool_)).sync().stop_grad()
        seen = []
        with override_kernel("tensor.all", "cuda", lambda a, d=(), k=False: (seen.append("all") or jt.zeros((4,), dtype="bool"))):
            out = jt.all(xb, dim=-1)
            np.testing.assert_array_equal(np.asarray(out.numpy()), np.zeros((4,), dtype=np.bool_))
        with override_kernel("tensor.any", "cuda", lambda a, d=(), k=False: (seen.append("any") or jt.zeros((4,), dtype="bool"))):
            out = jt.any(xb, dim=-1)
            np.testing.assert_array_equal(np.asarray(out.numpy()), np.zeros((4,), dtype=np.bool_))
        assert seen == ["all", "any"]

def test_int_warp_and_block_and_native_i64_reductions():
    """Exercise int32/int64 warp (rows>=8, small width) and block (rows<8 & width>2048) kernels."""
    _skip_if_no_cuda()
    reduce_ext = backend_op("reduce_ext")
    rng = np.random.default_rng(123)
    with jt.flag_scope(use_cuda=1, backend_fallback="error", auto_convert_64_to_32=0):
        # (8, 64): warp; (4, 64): block (rows<8); (8, 2050): block (width>2048 for sum/extrema, >1024 for prod)
        for shape in ((8, 64), (4, 64), (8, 2050)):
            a32 = rng.integers(-3, 4, size=shape, dtype=np.int32)
            # Keep product values in {-1, 1} for wide shapes to avoid signed integer overflow
            a32_prod = rng.choice(np.array([-1, 1], dtype=np.int32), size=shape) if shape[1] > 32 else rng.integers(-2, 3, size=shape, dtype=np.int32)
            x32 = jt.array(a32, dtype="int32").sync().stop_grad()
            xp32 = jt.array(a32_prod, dtype="int32").sync().stop_grad()
            assert str(x32.dtype) == "int32"
            y_s32 = reduce_ext(x32, 6, 0.0, False)
            y_s64 = reduce_ext(x32, 6, 1.0, False)
            assert y_s32.is_finished and str(y_s32.dtype) == "int32"
            assert y_s64.is_finished and str(y_s64.dtype) == "int64"
            np.testing.assert_array_equal(np.asarray(y_s32.numpy()), a32.sum(axis=-1, dtype=np.int32))
            np.testing.assert_array_equal(np.asarray(y_s64.numpy()), a32.sum(axis=-1, dtype=np.int64))
            y_p32 = reduce_ext(xp32, 5, 0.0, False)
            y_p64 = reduce_ext(xp32, 5, 1.0, False)
            assert y_p32.is_finished and str(y_p32.dtype) == "int32"
            assert y_p64.is_finished and str(y_p64.dtype) == "int64"
            np.testing.assert_array_equal(np.asarray(y_p32.numpy()), a32_prod.prod(axis=-1, dtype=np.int32))
            np.testing.assert_array_equal(np.asarray(y_p64.numpy()), a32_prod.prod(axis=-1, dtype=np.int64))
            np.testing.assert_array_equal(np.asarray(reduce_ext(x32, 8, 0.0, False).numpy()), a32.max(axis=-1))
            np.testing.assert_array_equal(np.asarray(reduce_ext(x32, 9, 0.0, False).numpy()), a32.min(axis=-1))
            np.testing.assert_array_equal(np.asarray(reduce_ext(x32, 10, 0.0, False).numpy()), np.any(a32 != 0, axis=-1))
            np.testing.assert_array_equal(np.asarray(reduce_ext(x32, 11, 0.0, False).numpy()), np.all(a32 != 0, axis=-1))

            # Native int64 inputs across both warp and block paths
            a64 = rng.integers(-5, 6, size=shape, dtype=np.int64)
            a64_prod = rng.choice(np.array([-1, 1], dtype=np.int64), size=shape) if shape[1] > 32 else rng.integers(-2, 3, size=shape, dtype=np.int64)
            x64 = jt.array(a64, dtype="int64").sync().stop_grad()
            xp64 = jt.array(a64_prod, dtype="int64").sync().stop_grad()
            assert str(x64.dtype) == "int64" and str(xp64.dtype) == "int64"
            ys64 = reduce_ext(x64, 6, 0.0, False)
            yp64 = reduce_ext(xp64, 5, 0.0, False)
            assert ys64.is_finished and str(ys64.dtype) == "int64"
            assert yp64.is_finished and str(yp64.dtype) == "int64"
            np.testing.assert_array_equal(np.asarray(ys64.numpy()), a64.sum(axis=-1, dtype=np.int64))
            np.testing.assert_array_equal(np.asarray(yp64.numpy()), a64_prod.prod(axis=-1, dtype=np.int64))
            np.testing.assert_array_equal(np.asarray(reduce_ext(x64, 8, 0.0, False).numpy()), a64.max(axis=-1))
            np.testing.assert_array_equal(np.asarray(reduce_ext(x64, 9, 0.0, False).numpy()), a64.min(axis=-1))


def test_cumprod_cross_tile_carry_exclusive_safety_and_16f_block_fallback():
    """Regression for Astra P1-1 bit-exact cross-tile replay, P1-2 exclusive safety, and 16f block fallback."""
    _skip_if_no_cuda()
    scan_op = backend_op("scan")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        arr = np.ones((2, 64), dtype=np.float32)
        arr[0, 1:4] = np.array([1.1, 1.2, 1.004], dtype=np.float32)
        arr[0, 32] = np.float32(2.5676260879381826e38)
        arr[0, 33] = np.float32(0.0)
        arr[1, 0] = np.float32(0.0)
        arr[1, 1] = np.float32(1e30)
        arr[1, 2] = np.float32(1e30)
        ref = np.empty_like(arr)
        for r in range(2):
            acc = np.float32(1.0)
            for c in range(64):
                acc = np.float32(acc * arr[r, c])
                ref[r, c] = acc

        x = jt.array(arr).sync().stop_grad()
        yd = jt.cumprod(x, dim=-1)
        yl = jt.cumprod(x + 0.0, dim=-1)
        yg = scan_op(x + 0.0, -1, True)
        assert yd.is_finished
        assert not yl.is_finished and not yg.is_finished
        for out in (yd, yl, yg):
            got = np.asarray(out.numpy())
            assert np.all(np.isfinite(got)), f"unexpected non-finite cumprod: {got}"
            np.testing.assert_array_equal(got, ref)

        # P2-2: AMP-enabled adversarial cumprod stays safe (uses FastScanOp graph, never legacy warp kernel)
        with jt.flag_scope(amp_reg=1):
            for x_in in (x, x + 0.0):
                y_amp = jt.cumprod(x_in, dim=-1)
                assert not y_amp.is_finished
                assert str(y_amp.dtype) == "float32"
                got_amp = np.asarray(y_amp.numpy())
                assert np.all(np.isfinite(got_amp)), got_amp
                np.testing.assert_array_equal(got_amp, ref)

        # P1-2 / P2-1: Torch-mode short-row exclusive cat pattern must never select unsafe warp fusion
        import textwrap
        from _helpers.child_process import run_child_script
        child_code = textwrap.dedent("""
            import numpy as np
            import torch
            import jittor as jt
            from jittor.backends.cuda.kernels.misc import tensor_ops as top
            with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
                x = torch.tensor([[0.0, 1e30, 1e30, 1.0]], device="cuda", requires_grad=True)
                cp = torch.cumprod(x, dim=1)
                assert cp.id not in top._CUMPROD_PENDING, "short row must not register unsafe warp exclusive fusion"
                ones = torch.ones((1, 1), device="cuda", dtype=x.dtype)
                excl = torch.cat((ones, cp[:, :-1]), dim=1)
                got = excl.detach().cpu().numpy()
                assert np.all(np.isfinite(got)), got
                np.testing.assert_array_equal(got, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
            print("TORCH_SHORT_EXCL_SAFE_OK")
        """)
        proc = run_child_script(
            child_code, text=True, timeout=180,
            env={"JITTOR_TORCH_SHIM": "1"},
            name="r3_short_exclusive_cumprod",
        )
        assert proc.returncode == 0 and "TORCH_SHORT_EXCL_SAFE_OK" in proc.stdout, (proc.stdout, proc.stderr)

        # FP16 & BF16 width=512 (exercises k_scan_block_t<DTYPE, 1>)
        for dt_str in ("float16", "bfloat16"):
            a = np.ones((2, 512), dtype=np.float32)
            a[0, 0] = 0.0
            a[0, 1:5] = 256.0
            a[0, 260] = 256.0
            a[1, 250:255] = 2.0
            a[1, 255] = 0.0
            a[1, 256:265] = 256.0
            xt = jt.array(a).cast(dt_str).sync().stop_grad()
            y_d = jt.cumprod(xt, dim=-1)
            y_l = jt.cumprod(xt + 0.0, dim=-1)
            assert y_d.is_finished
            assert not y_l.is_finished
            gd = np.asarray(y_d.float32().numpy())
            gl = np.asarray(y_l.float32().numpy())
            assert np.all(np.isfinite(gd)) and np.all(np.isfinite(gl))
            np.testing.assert_array_equal(gd, gl)
            np.testing.assert_array_equal(gd[0], np.zeros(512, dtype=np.float32))
            np.testing.assert_array_equal(gd[1, 255:], np.zeros(512 - 255, dtype=np.float32))


def test_prod_backward_scaled_overflow_underflow_and_nan_extrema_grad():
    """Verify scaled prod grad on overflow/underflow/mixed-scale/width=1, NaN extrema, and FP64 fallbacks."""
    _skip_if_no_cuda()
    from jittor._runtime.dispatch import select_kernel
    reduce_ext = backend_op("reduce_ext")
    with jt.flag_scope(use_cuda=1, backend_fallback="error", auto_convert_64_to_32=0):
        # Astra P1-3 mixed-scale intermediate-overflow counterexample & reverse
        x_mix = jt.array(np.array([[1e20, 1e20, 1e-20, 0.0]], dtype=np.float32)).start_grad()
        dx_mix = np.asarray(jt.grad(reduce_ext(x_mix, 5, 0.0, False).sum(), x_mix).numpy())
        assert np.all(np.isfinite(dx_mix)), dx_mix
        np.testing.assert_allclose(dx_mix, np.array([[0.0, 0.0, 0.0, 1e20]], dtype=np.float32), rtol=1e-5)

        x_rev = jt.array(np.array([[0.0, 1e-20, 1e20, 1e20]], dtype=np.float32)).start_grad()
        dx_rev = np.asarray(jt.grad(reduce_ext(x_rev, 5, 0.0, False).sum(), x_rev).numpy())
        assert np.all(np.isfinite(dx_rev)), dx_rev
        np.testing.assert_allclose(dx_rev, np.array([[1e20, 0.0, 0.0, 0.0]], dtype=np.float32), rtol=1e-5)

        # Overflow counterexample: x=[1e19, 1e19], dout=10 -> true grad [1e20, 1e20]
        x_ov = jt.array(np.array([[1e19, 1e19]], dtype=np.float32)).start_grad()
        dx_ov = np.asarray(jt.grad((reduce_ext(x_ov, 5, 0.0, False) * 10.0).sum(), x_ov).numpy())
        assert np.all(np.isfinite(dx_ov)), dx_ov
        np.testing.assert_allclose(dx_ov, np.array([[1e20, 1e20]], dtype=np.float32), rtol=1e-5)

        # Underflow counterexample: x=[1e-25, 1e-25], dout=1e10 -> true grad [1e-15, 1e-15]
        x_un = jt.array(np.array([[1e-25, 1e-25]], dtype=np.float32)).start_grad()
        dx_un = np.asarray(jt.grad((reduce_ext(x_un, 5, 0.0, False) * 1e10).sum(), x_un).numpy())
        assert np.all(np.isfinite(dx_un)), dx_un
        np.testing.assert_allclose(dx_un, np.array([[1e-15, 1e-15]], dtype=np.float32), rtol=1e-5)

        # Signed negatives + width == 1
        x_neg = jt.array(np.array([[-2.0, 3.0, -4.0]], dtype=np.float32)).start_grad()
        dx_neg = np.asarray(jt.grad((reduce_ext(x_neg, 5, 0.0, False) * (-5.0)).sum(), x_neg).numpy())
        np.testing.assert_allclose(dx_neg, np.array([[60.0, -40.0, 30.0]], dtype=np.float32), rtol=1e-5)

        x_w1 = jt.array(np.array([[0.0], [3.5]], dtype=np.float32)).start_grad()
        dx_w1 = np.asarray(jt.grad((reduce_ext(x_w1, 5, 0.0, False) * jt.array(np.array([7.0, -2.0], dtype=np.float32))).sum(), x_w1).numpy())
        np.testing.assert_allclose(dx_w1, np.array([[7.0], [-2.0]], dtype=np.float32), rtol=1e-6)

        # NaN extrema gradients for amax (kind=8) and amin (kind=9)
        arr_nan = np.array([[1.0, np.nan, 3.0, np.nan], [2.0, 2.0, 1.0, 0.0]], dtype=np.float32)
        for kind, exp_row1 in ((8, [0.5, 0.5, 0.0, 0.0]), (9, [0.0, 0.0, 0.0, 1.0])):
            xn = jt.array(arr_nan, dtype="float32").start_grad()
            yn = reduce_ext(xn, kind, 0.0, False)
            dxn = np.asarray(jt.grad(yn.sum(), xn).numpy())
            np.testing.assert_allclose(dxn[0], np.array([0.0, 0.5, 0.0, 0.5], dtype=np.float32), rtol=1e-6)
            np.testing.assert_allclose(dxn[1], np.array(exp_row1, dtype=np.float32), rtol=1e-6)

        # P1-4: zero upstream gradient on huge finite row must produce exact 0 (never 0 * Inf = NaN)
        x_huge = jt.array(np.array([[0.0] + [1e35] * 10], dtype=np.float32), dtype="float32").start_grad()
        y_huge = reduce_ext(x_huge, 5, 0.0, False)
        dx_huge = np.asarray(jt.grad((y_huge * 0.0).sum(), x_huge).numpy())
        assert np.all(np.isfinite(dx_huge)), dx_huge
        np.testing.assert_array_equal(dx_huge, np.zeros((1, 11), dtype=np.float32))

        # P1-3: 2nd-order Hessian-vector products at 1-zero and 2-zero rows via reduce_ext kind=5
        v_hvp = jt.array(np.array([[1.0, 2.0, 3.0]], dtype=np.float32), dtype="float32").stop_grad()
        x_1z = jt.array(np.array([[2.0, 0.0, 3.0]], dtype=np.float32), dtype="float32").start_grad()
        g1_1z = jt.grad(reduce_ext(x_1z, 5, 0.0, False).sum(), x_1z)
        hvp_1z = np.asarray(jt.grad((g1_1z * v_hvp).sum(), x_1z).numpy())
        np.testing.assert_allclose(hvp_1z, np.array([[6.0, 9.0, 4.0]], dtype=np.float32), rtol=1e-5, atol=1e-5)

        x_2z = jt.array(np.array([[0.0, 0.0, 3.0]], dtype=np.float32), dtype="float32").start_grad()
        g1_2z = jt.grad(reduce_ext(x_2z, 5, 0.0, False).sum(), x_2z)
        hvp_2z = np.asarray(jt.grad((g1_2z * v_hvp).sum(), x_2z).numpy())
        np.testing.assert_allclose(hvp_2z, np.array([[6.0, 3.0, 0.0]], dtype=np.float32), rtol=1e-5, atol=1e-5)

        # Stationary-point HVP where dout == 0: loss = (prod([2, 3]) - 6)^2 -> H = [[18, 12], [12, 8]]
        x_st = jt.array(np.array([[2.0, 3.0]], dtype=np.float32), dtype="float32").start_grad()
        v_st = jt.array(np.array([[1.0, 2.0]], dtype=np.float32), dtype="float32").stop_grad()
        p_st = reduce_ext(x_st, 5, 0.0, False)
        loss_st = ((p_st - 6.0) * (p_st - 6.0)).sum()
        g1_st = jt.grad(loss_st, x_st)
        hvp_st = np.asarray(jt.grad((g1_st * v_st).sum(), x_st).numpy())
        np.testing.assert_allclose(hvp_st, np.array([[42.0, 28.0]], dtype=np.float32), rtol=1e-5, atol=1e-5)

        # P1-2 / P2-1: Explicit FP64 fallback coverage (rows >= 8) for _ProdLastdimCuda & _VarStdLastdimCuda
        import jittor.backends.cuda.kernels.math.pointwise_cuda  # noqa: F401
        rng = np.random.default_rng(77)
        x64_np = rng.uniform(0.7, 1.3, size=(8, 16)).astype(np.float64)
        x64_np[0, 3] = 0.0
        x64 = jt.array(x64_np, dtype="float64").start_grad()
        assert str(x64.dtype) == "float64"
        k_prod = select_kernel("math.prod_lastdim", x64, -1, False)
        assert k_prod is not None
        y_p64 = k_prod(x64, -1, False)
        assert y_p64 is not None and str(y_p64.dtype) == "float64"
        g_p64 = np.asarray(jt.grad(y_p64.sum(), x64).numpy())
        ref_p64 = np.empty_like(x64_np)
        for r in range(8):
            for c in range(16):
                ref_p64[r, c] = np.prod(np.delete(x64_np[r], c))
        np.testing.assert_allclose(g_p64, ref_p64, rtol=1e-10, atol=1e-10)

        x64v = jt.array(x64_np, dtype="float64").start_grad()
        k_var = select_kernel("math.var_std_lastdim", x64v, -1, 1.0, False, False)
        assert k_var is not None
        y_v64 = k_var(x64v, -1, 1.0, False, False)
        assert y_v64 is not None and str(y_v64.dtype) == "float64"
        g_v64 = np.asarray(jt.grad(y_v64.sum(), x64v).numpy())
        ref_v64 = 2.0 * (x64_np - x64_np.mean(axis=-1, keepdims=True)) / 15.0
        np.testing.assert_allclose(g_v64, ref_v64, rtol=1e-10, atol=1e-10)


def test_cummin_override_cast_unwrap_negative_and_slot_metadata_parity():
    """Verify cummin override (active & declining), cast-unwrap negative eligibility, and slot metadata parity."""
    _skip_if_no_cuda()
    from jittor._runtime.dispatch import override_kernel
    reduce_ext = backend_op("reduce_ext")
    arg_reduce = backend_op("arg_reduce")
    count_nz = backend_op("count_nonzero")
    with jt.flag_scope(use_cuda=1, backend_fallback="error", auto_convert_64_to_32=0):
        # P1-5 & P2-3: custom tensor.cummin override respected and declining override called once
        x = jt.array(np.array([[3.0, 1.0, 2.0]], dtype=np.float32)).sync().stop_grad()
        seen = []
        def custom_cummin(t, d):
            seen.append(d)
            return jt.full_like(t, 42.0), jt.zeros(t.shape, dtype="int64")
        with override_kernel("tensor.cummin", "cuda", custom_cummin):
            vals, idx = jt.cummin(x, dim=-1)
            np.testing.assert_array_equal(np.asarray(vals.numpy()), np.full((1, 3), 42.0, dtype=np.float32))
            np.testing.assert_array_equal(np.asarray(idx.numpy()), np.zeros((1, 3), dtype=np.int64))
        assert seen == [1]

        declined = []
        def declining_cummin(t, d):
            declined.append(d)
            return None
        xi_c = jt.array(np.array([[3, 1, 2]], dtype=np.int32), dtype="int32").sync().stop_grad()
        with override_kernel("tensor.cummin", "cuda", declining_cummin):
            vals_d, idx_d = jt.cummin(xi_c, dim=-1)
            np.testing.assert_array_equal(np.asarray(vals_d.numpy()), np.array([[3, 1, 1]], dtype=np.int32))
        assert declined == [1], f"declining override called {len(declined)} times"

        # P1-4: cast-unwrap rejects non-contiguous source and cast with multiple consumers
        xi_nc = jt.array(np.arange(16, dtype=np.int32).reshape(4, 4), dtype="int32").sync().stop_grad().transpose(0, 1)
        y_nc = reduce_ext(xi_nc.int64(), 6, 0.0, False)
        assert not y_nc.is_finished, "non-contiguous int32 source must not unwrap into direct-exec"
        np.testing.assert_array_equal(np.asarray(y_nc.numpy()), np.arange(16, dtype=np.int64).reshape(4, 4).T.sum(axis=-1))

        xi_ok = jt.array(np.full((4, 8), 3, dtype=np.int32), dtype="int32").sync().stop_grad()
        c_shared = xi_ok.int64()
        _extra_consumer = c_shared + 1
        y_sh = reduce_ext(c_shared, 6, 0.0, False)
        assert not y_sh.is_finished, "cast with existing consumer must not unwrap"
        np.testing.assert_array_equal(np.asarray(y_sh.numpy()), np.full((4,), 24, dtype=np.int64))

        # Direct vs graph scalar & stop_grad parity across slots
        x1d = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)).sync().stop_grad()
        for kind in (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11):
            yd = reduce_ext(x1d, kind, 0.0, False)
            yl = reduce_ext(x1d + 0.0, kind, 0.0, False)
            assert yd.is_finished and not yl.is_finished
            assert yd.shape == yl.shape and str(yd.dtype) == str(yl.dtype)
            assert yd.is_stop_grad() == yl.is_stop_grad()
            np.testing.assert_allclose(np.asarray(yd.numpy()), np.asarray(yl.numpy()), rtol=1e-5, atol=1e-5)

        vd, idxd = arg_reduce(x1d, False, False)
        vl, idxl = arg_reduce(x1d + 0.0, False, False)
        assert vd.is_finished and idxd.is_finished and not vl.is_finished
        assert vd.shape == vl.shape and idxd.shape == idxl.shape
        assert idxd.is_stop_grad() and idxl.is_stop_grad()

        cd = count_nz(x1d)
        cl = count_nz(x1d + 0.0)
        assert cd.is_finished and not cl.is_finished
        assert cd.shape == cl.shape and cd.is_stop_grad() and cl.is_stop_grad()
