import numpy as np
import pytest
import jittor as jt
from _helpers.capability import require_accelerator


@pytest.fixture(autouse=True)
def _cuda_scope():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
        yield


def _to_f32(v):
    return v.cast("float32").numpy() if str(v.dtype) in ("float16", "bfloat16") else v.numpy()


def _ref_topk(arr_f32, k, largest=True):
    rows, cols = arr_f32.shape
    out_v = np.empty((rows, k), dtype=arr_f32.dtype)
    out_i = np.empty((rows, k), dtype=np.int64)
    for r in range(rows):
        row = arr_f32[r]
        is_nan = np.isnan(row)
        keys = np.where(is_nan, np.inf, np.where(row == 0.0, 0.0, row))
        idx = np.arange(cols, dtype=np.int64)
        if largest:
            order = np.lexsort((idx, -keys, -is_nan.astype(np.int8)))
        else:
            order = np.lexsort((idx, keys, is_nan.astype(np.int8)))
        top = order[:k]
        out_v[r] = row[top]
        out_i[r] = top
    return out_v, out_i


def test_radix_select_topk_dtypes_shapes_largest_and_sorted_contract():
    from jittor.backends.cuda.kernels.misc.topk_cuda import wide_topk_cuda
    rng = np.random.default_rng(2026)

    cases = [
        ((16, 1025), 1),
        ((16, 1025), 33),
        ((64, 8192), 64),
        ((16, 4096), 128),
        ((8, 2048), 255),
        ((8, 2048), 256),
        ((8, 4097), 512),
        ((4, 8, 2048), 64),
        ((16384,), 32),
    ]
    for dt in ("float32", "float16", "bfloat16"):
        for shape, k in cases:
            arr = rng.normal(size=shape).astype(np.float32)
            x = jt.array(arr).cast(dt).stop_grad()
            x.sync()
            xq = _to_f32(x).reshape(-1, shape[-1])
            for largest in (True, False):
                ref_v, ref_i = _ref_topk(xq, k, largest=largest)
                for sorted_flag in (True, False):
                    vals, ids = wide_topk_cuda(x, k, dim=-1, largest=largest, sorted=sorted_flag)
                    assert tuple(vals.shape) == shape[:-1] + (k,)
                    assert tuple(ids.shape) == shape[:-1] + (k,)
                    assert str(ids.dtype) == "int64"
                    got_v = _to_f32(vals).reshape(-1, k)
                    got_i = ids.numpy().reshape(-1, k)
                    np.testing.assert_array_equal(got_v, ref_v)
                    np.testing.assert_array_equal(got_i, ref_i)

    # Explicit P1-1 counterexample: sorted=False preserves exact sorted order.
    x_ord = np.zeros((8, 4097), dtype=np.float32)
    x_ord[:, 0] = 1.0
    x_ord[:, 256] = 2.0
    v_ord, i_ord = wide_topk_cuda(jt.array(x_ord).stop_grad(), 2, dim=-1, largest=True, sorted=False)
    np.testing.assert_array_equal(v_ord.numpy(), np.tile(np.array([2.0, 1.0], dtype=np.float32), (8, 1)))
    np.testing.assert_array_equal(i_ord.numpy(), np.tile(np.array([256, 0], dtype=np.int64), (8, 1)))


def test_radix_select_topk_ties_nan_inf_signed_zero():
    from jittor.backends.cuda.kernels.misc.topk_cuda import wide_topk_cuda
    cols = 2049
    for dt in ("float32", "float16", "bfloat16"):
        rows_data = []
        # Row 0: all zeros
        rows_data.append(np.zeros(cols, dtype=np.float32))
        # Row 1: alternating +0.0 and -0.0 (verify signbit preservation!)
        r1 = np.zeros(cols, dtype=np.float32)
        r1[1::2] = -0.0
        rows_data.append(r1)
        # Row 2: heavy ties at threshold boundary
        r2 = np.full(cols, -1.0, dtype=np.float32)
        r2[10:40] = np.linspace(10.0, 20.0, 30, dtype=np.float32)
        r2[100:1100] = 5.0
        rows_data.append(r2)
        # Row 3: NaN, +Inf, -Inf mixed
        r3 = np.linspace(-10.0, 10.0, cols, dtype=np.float32)
        r3[5] = np.nan
        r3[500] = np.nan
        r3[12] = np.inf
        r3[1900] = -np.inf
        r3[2000] = np.inf
        rows_data.append(r3)
        # Row 4: all -Inf except 10 NaNs at end
        r4 = np.full(cols, -np.inf, dtype=np.float32)
        r4[-10:] = np.nan
        rows_data.append(r4)
        # Row 5: all NaN row
        rows_data.append(np.full(cols, np.nan, dtype=np.float32))
        # Row 6: mostly NaN + 16 finite values so largest=False with k=32/64 must select NaNs too!
        r6 = np.full(cols, np.nan, dtype=np.float32)
        r6[100:116] = np.linspace(-5.0, 5.0, 16, dtype=np.float32)
        rows_data.append(r6)
        # Row 7..11: constant negative & duplicates
        rows_data.append(np.full(cols, -3.5, dtype=np.float32))
        while len(rows_data) < 12:
            rows_data.append(rows_data[len(rows_data) % 7].copy())

        arr = np.stack(rows_data, axis=0)
        x = jt.array(arr).cast(dt).stop_grad()
        x.sync()
        xq = _to_f32(x)
        for k in (1, 32, 64, 128, 257, 511, 512):
            for largest in (True, False):
                ref_v, ref_i = _ref_topk(xq, k, largest=largest)
                for sorted_flag in (True, False):
                    vals, ids = wide_topk_cuda(x, k, dim=-1, largest=largest, sorted=sorted_flag)
                    got_v = _to_f32(vals)
                    got_i = ids.numpy()
                    np.testing.assert_array_equal(np.isnan(got_v), np.isnan(ref_v))
                    fin = ~np.isnan(ref_v)
                    np.testing.assert_array_equal(got_v[fin], ref_v[fin])
                    np.testing.assert_array_equal(got_i, ref_i)
                    # Explicit signbit preservation on alternating +0.0/-0.0 row (row 1).
                    np.testing.assert_array_equal(np.signbit(got_v[1]), np.signbit(ref_v[1]))


def test_radix_select_dispatch_boundaries_and_public_jt_topk_autograd():
    from jittor.backends.cuda.kernels.misc import topk_cuda as tk
    rng = np.random.default_rng(7)

    # Spy radix kernel selection across exact dispatch boundaries.
    radix_hits = [0]
    orig_radix = tk._radix_select_topk_kernel
    def spy_radix(*args, **kwargs):
        radix_hits[0] += 1
        return orig_radix(*args, **kwargs)
    tk._radix_select_topk_kernel = spy_radix
    try:
        # cols=1024 -> 1-pass CUB (not radix)
        radix_hits[0] = 0
        tk.wide_topk_cuda(jt.array(rng.normal(size=(8, 1024)).astype(np.float32)).stop_grad(), 64)
        assert radix_hits[0] == 0

        # cols=1025, rows=8 -> radix
        radix_hits[0] = 0
        tk.wide_topk_cuda(jt.array(rng.normal(size=(8, 1025)).astype(np.float32)).stop_grad(), 64)
        assert radix_hits[0] == 1

        # cols=4096, rows=4 -> radix (cols <= 4096)
        radix_hits[0] = 0
        tk.wide_topk_cuda(jt.array(rng.normal(size=(4, 4096)).astype(np.float32)).stop_grad(), 64)
        assert radix_hits[0] == 1

        # cols=8192, rows=7 -> multi-tile CUB fallback (rows < 8 and cols > 4096)
        radix_hits[0] = 0
        tk.wide_topk_cuda(jt.array(rng.normal(size=(7, 8192)).astype(np.float32)).stop_grad(), 64)
        assert radix_hits[0] == 0

        # cols=8192, rows=8 -> radix (cols <= 8192 and rows >= 8)
        radix_hits[0] = 0
        tk.wide_topk_cuda(jt.array(rng.normal(size=(8, 8192)).astype(np.float32)).stop_grad(), 64)
        assert radix_hits[0] == 1

        # cols=8193, rows=16 -> multi-tile CUB fallback (cols > 8192)
        radix_hits[0] = 0
        tk.wide_topk_cuda(jt.array(rng.normal(size=(16, 8193)).astype(np.float32)).stop_grad(), 64)
        assert radix_hits[0] == 0

        # cols=8192, k=128 FP32 or cols=8192, k=64 BF16 -> multi-tile CUB fallback (max_radix_cols=4096)
        radix_hits[0] = 0
        tk.wide_topk_cuda(jt.array(rng.normal(size=(8, 8192)).astype(np.float32)).stop_grad(), 128)
        assert radix_hits[0] == 0
        radix_hits[0] = 0
        tk.wide_topk_cuda(jt.array(rng.normal(size=(8, 8192)).astype(np.float32)).cast("bfloat16").stop_grad(), 64)
        assert radix_hits[0] == 0

        # Public jt.topk (cols=4096 > 2048 native FastOrderOp cap) forward + backward hits radix!
        radix_hits[0] = 0
        arr = rng.normal(size=(16, 4096)).astype(np.float32)
        x = jt.array(arr).start_grad()
        vals, ids = jt.topk(x, 64, dim=-1, largest=True, sorted=True)
        assert radix_hits[0] == 1
        ref_v, ref_i = _ref_topk(arr, 64, largest=True)
        np.testing.assert_array_equal(vals.numpy(), ref_v)
        np.testing.assert_array_equal(ids.numpy(), ref_i)
        g = rng.normal(size=(16, 64)).astype(np.float32)
        dx = jt.grad((vals * jt.array(g)).sum(), x).numpy()
        ref_dx = np.zeros_like(arr)
        for r in range(16):
            ref_dx[r, ref_i[r]] = g[r]
        np.testing.assert_allclose(dx, ref_dx, rtol=1e-5, atol=1e-5)
    finally:
        tk._radix_select_topk_kernel = orig_radix

    # Non-contiguous transposed input (explicitly assert non-contiguous storage!).
    xt = jt.array(rng.normal(size=(2048, 16)).astype(np.float32)).transpose(0, 1).stop_grad()
    assert not xt._storage_is_contiguous()
    vt, it = tk.wide_topk_cuda(xt, 64, dim=-1, largest=True, sorted=True)
    ref_v, ref_i = _ref_topk(xt.numpy(), 64, largest=True)
    np.testing.assert_array_equal(vt.numpy(), ref_v)
    np.testing.assert_array_equal(it.numpy(), ref_i)
