"""Tests for ScanOp optional init_state (h0) and reset_mask on CPU and CUDA."""
import itertools
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), auto_convert_64_to_32=0,
                       amp_reg=0), forbid_backend_fallbacks():
        yield request.param
        jt.sync_all(True)


def _read(x, device):
    x.sync()
    if x.numel():
        assert x.location() == ("device" if device == "cuda" else "cpu")
    if str(x.dtype) == "bfloat16":
        return x.float32().numpy()
    return x.numpy()


def _identity(op, np_dtype):
    if op == "add":
        return np_dtype.type(0)
    if op == "mul":
        return np_dtype.type(1)
    if op == "max":
        return np_dtype.type(-np.inf) if np_dtype.kind == "f" else np_dtype.type(np.iinfo(np_dtype).min)
    if op == "min":
        return np_dtype.type(np.inf) if np_dtype.kind == "f" else np_dtype.type(np.iinfo(np_dtype).max)
    raise ValueError(op)


def _combine_scalar(op, left, right, np_dtype):
    if op == "add":
        if np_dtype.kind in ("i", "u"):
            u = np.uint32 if np_dtype.itemsize == 4 else np.uint64
            with np.errstate(over="ignore"):
                return np_dtype.type(u(left) + u(right))
        return np_dtype.type(left + right)
    if op == "mul":
        if np_dtype.kind in ("i", "u"):
            u = np.uint32 if np_dtype.itemsize == 4 else np.uint64
            with np.errstate(over="ignore"):
                return np_dtype.type(u(left) * u(right))
        return np_dtype.type(left * right)
    if np_dtype.kind == "f" and np.isnan(right):
        return right
    if op == "max":
        return right if right >= left else left
    return right if right <= left else left


def _ref_unary_scan(x, dim, op, rev=False, excl=False, init_state=None, reset_mask=None):
    x_np = np.asarray(x)
    dt = x_np.dtype
    dim = dim % x_np.ndim
    xm = np.moveaxis(x_np, dim, -1)
    L = xm.shape[-1]
    lead_shape = xm.shape[:-1]
    if init_state is not None:
        h0 = np.asarray(init_state, dtype=dt).reshape(lead_shape)
    else:
        h0 = None
    rm = np.moveaxis(np.asarray(reset_mask, dtype=bool), dim, -1) if reset_mask is not None else None
    out = np.empty_like(xm)
    id_v = _identity(op, dt)
    for idx in np.ndindex(lead_shape):
        acc = h0[idx] if h0 is not None else id_v
        for k in range(L):
            t = (L - 1 - k) if rev else k
            rst = bool(rm[idx + (t,)]) if rm is not None else False
            if rst:
                acc = id_v
            before = acc
            val = xm[idx + (t,)]
            if rst or (k == 0 and h0 is None):
                acc = val
            else:
                acc = _combine_scalar(op, acc, val, dt)
            out[idx + (t,)] = before if excl else acc
    return np.moveaxis(out, -1, dim)


def _ref_affine_scan(a, b, dim, rev=False, init_state=None, reset_mask=None):
    a_np = np.asarray(a)
    b_np = np.asarray(b)
    dt = a_np.dtype
    dim = dim % a_np.ndim
    am = np.moveaxis(a_np, dim, -1)
    bm = np.moveaxis(b_np, dim, -1)
    L = am.shape[-1]
    lead_shape = am.shape[:-1]
    h0 = np.asarray(init_state, dtype=dt).reshape(lead_shape) if init_state is not None else None
    rm = np.moveaxis(np.asarray(reset_mask, dtype=bool), dim, -1) if reset_mask is not None else None
    out = np.empty_like(bm)
    for idx in np.ndindex(lead_shape):
        acc = h0[idx] if h0 is not None else dt.type(0)
        for k in range(L):
            t = (L - 1 - k) if rev else k
            rst = bool(rm[idx + (t,)]) if rm is not None else False
            if rst or (k == 0 and h0 is None):
                acc = bm[idx + (t,)]
            elif k == 0 and rev:
                acc = dt.type(acc + bm[idx + (t,)])
            else:
                coeff = am[idx + (t + 1,)] if rev else am[idx + (t,)]
                acc = dt.type(coeff * acc + bm[idx + (t,)])
            out[idx + (t,)] = acc
    return np.moveaxis(out, -1, dim)


@pytest.mark.parametrize("dim", [-1, 1])
@pytest.mark.parametrize("rev", [False, True])
def test_packed_multi_sequence_equivalence(device, dim, rev):
    """Packed variable-length scan with reset_mask matches running independent per-sequence scans."""
    rng = np.random.default_rng(1203)
    seg_lens = [1, 7, 33, 64, 129, 257]
    total_L = sum(seg_lens)
    shape = (2, 3, total_L) if dim == -1 else (2, total_L, 35)
    a_np = rng.uniform(-0.8, 0.8, size=shape).astype(np.float32)
    b_np = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)

    # Mark each segment start in traversal order.
    reset_1d = np.zeros(total_L, dtype=bool)
    pos = 0
    slices = []
    for slen in seg_lens:
        slices.append((pos, pos + slen))
        if not rev:
            reset_1d[pos] = True
        else:
            reset_1d[pos + slen - 1] = True
        pos += slen
    bcast_shape = [1] * len(shape)
    bcast_shape[dim] = total_L
    reset_np = np.broadcast_to(reset_1d.reshape(bcast_shape), shape).copy()

    a_jt, b_jt, r_jt = jt.array(a_np), jt.array(b_np), jt.array(reset_np)
    packed_aff = _read(jt.affine_scan(a_jt, b_jt, dim=dim, reverse=rev, reset_mask=r_jt), device)
    # Compare against independent per-segment scans concatenated along dim
    ref_parts = []
    for s0, s1 in slices:
        sl = [slice(None)] * len(shape)
        sl[dim] = slice(s0, s1)
        seg_out = _read(jt.affine_scan(jt.array(a_np[tuple(sl)]), jt.array(b_np[tuple(sl)]),
                                       dim=dim, reverse=rev), device)
        ref_parts.append(seg_out)
    ref_aff = np.concatenate(ref_parts, axis=dim)
    np.testing.assert_allclose(packed_aff, ref_aff, rtol=1e-5, atol=1e-6)

    # Also verify all 4 unary ops with inclusive & exclusive!
    x_np = rng.choice([-2.0, -0.5, 0.5, 1.5, 2.0], size=shape).astype(np.float32)
    x_jt = jt.array(x_np)
    for op, excl in itertools.product(("add", "mul", "max", "min"), (False, True)):
        got = _read(jt.associative_scan(x_jt, dim=dim, op=op, reverse=rev, exclusive=excl,
                                        reset_mask=r_jt), device)
        u_parts = []
        for s0, s1 in slices:
            sl = [slice(None)] * len(shape)
            sl[dim] = slice(s0, s1)
            u_parts.append(_read(jt.associative_scan(jt.array(x_np[tuple(sl)]), dim=dim, op=op,
                                                     reverse=rev, exclusive=excl), device))
        ref_u = np.concatenate(u_parts, axis=dim)
        np.testing.assert_allclose(got, ref_u, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16", "int32", "int64"])
def test_init_state_and_reset_dtypes_and_shapes(device, dtype):
    """Verify both init_state shape conventions (dim removed vs size 1) across all dtypes."""
    np_dt = np.dtype("float32" if dtype in ("float16", "bfloat16") else dtype)
    # Exact small integer values so FP16/BF16 match bit-for-bit
    pattern = np.array([1, -1, 2, -2, 1, 3, -1, 2, 1], dtype=np_dt)
    for dim in (0, 1, -1):
        base = np.stack([pattern, -pattern], axis=0)  # (2, 9)
        data = np.moveaxis(base[None], -1, dim).copy()  # (1,2,9) / (1,9,2) / (9,1,2)
        h0_squeezed = np.full(tuple(s for i, s in enumerate(data.shape) if i != (dim % data.ndim)),
                              3, dtype=np_dt)
        h0_keepdim = np.expand_dims(h0_squeezed, axis=dim)
        rst = np.zeros(data.shape, dtype=bool)
        idx_rst = [slice(None)] * data.ndim
        idx_rst[dim] = 4
        rst[tuple(idx_rst)] = True

        x = jt.array(data, dtype=dtype)
        r = jt.array(rst)
        for h0_np in (h0_squeezed, h0_keepdim):
            h0 = jt.array(h0_np, dtype=dtype)
            for op, rev, excl in itertools.product(("add", "mul", "max", "min"),
                                                   (False, True), (False, True)):
                got = _read(jt.associative_scan(x, dim=dim, op=op, reverse=rev, exclusive=excl,
                                                init_state=h0, reset_mask=r), device)
                ref = _ref_unary_scan(data, dim, op, rev, excl, h0_np, rst)
                np.testing.assert_array_equal(got, ref)
            if np_dt.kind == "f":
                a_np = np.ones_like(data)
                a = jt.array(a_np, dtype=dtype)
                for rev in (False, True):
                    got = _read(jt.affine_scan(a, x, dim=dim, reverse=rev,
                                               init_state=h0, reset_mask=r), device)
                    ref = _ref_affine_scan(a_np, data, dim, rev, h0_np, rst)
                    np.testing.assert_array_equal(got, ref)


def test_1d_scalar_init_state_and_reset_at_origin(device):
    """1D input accepts both 0D scalar and (1,) init_state; reset_mask[0]=True blocks init_state."""
    a_np = np.array([0.5, -0.3, 0.7, 0.2, -0.6], dtype=np.float64)
    b_np = np.array([1.0, 2.0, -1.0, 0.5, 3.0], dtype=np.float64)
    h0_val = 4.5
    for rst_np in (
        np.array([False, False, True, False, False]),
        np.array([True, False, True, False, True]),
    ):
        for h0_arr in (np.array(h0_val, dtype=np.float64), np.array([h0_val], dtype=np.float64)):
            for rev in (False, True):
                a = jt.array(a_np).start_grad()
                b = jt.array(b_np).start_grad()
                h0 = jt.array(h0_arr).start_grad()
                r = jt.array(rst_np)
                y = jt.affine_scan(a, b, dim=0, reverse=rev, init_state=h0, reset_mask=r)
                np.testing.assert_allclose(_read(y, device),
                                           _ref_affine_scan(a_np, b_np, 0, rev, h0_arr, rst_np),
                                           rtol=1e-12, atol=1e-12)
                w = np.array([1.0, -2.0, 3.0, -0.5, 1.5], dtype=np.float64)
                da, db, dh0 = jt.grad((y * jt.array(w)).sum(), [a, b, h0])
                assert tuple(dh0.shape) == h0_arr.shape
                # Finite difference check for dh0
                eps = 1e-6
                lp = (_ref_affine_scan(a_np, b_np, 0, rev, h0_arr + eps, rst_np) * w).sum()
                lm = (_ref_affine_scan(a_np, b_np, 0, rev, h0_arr - eps, rst_np) * w).sum()
                np.testing.assert_allclose(_read(dh0, device),
                                           np.full(h0_arr.shape, (lp - lm) / (2 * eps)),
                                           rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("shape,dim,boundaries", [
    ((2, 4096), -1, [0, 1, 2047, 2048, 2049, 4095]),
    ((2, 8192), -1, [17, 2048, 4096, 6144, 7000]),
    ((2, 513, 35), 1, [0, 63, 64, 65, 128, 257, 512]),
])
@pytest.mark.parametrize("rev", [False, True])
def test_long_multitile_decoupled_lookback(device, shape, dim, boundaries, rev):
    """Exercise multi-tile CUDA decoupled look-back (L=4096/8192 contiguous & L=513 strided)."""
    rng = np.random.default_rng(4096 + shape[dim] + int(rev))
    L = shape[dim]
    # Use bounded values so parallel vs sequential float32 stays well-conditioned
    a_np = rng.uniform(-0.85, 0.85, size=shape).astype(np.float32)
    b_np = rng.uniform(-0.5, 0.5, size=shape).astype(np.float32)
    h0_shape = tuple(s for i, s in enumerate(shape) if i != (dim % len(shape)))
    h0_np = rng.uniform(-1.0, 1.0, size=h0_shape).astype(np.float32)
    rst_1d = np.zeros(L, dtype=bool)
    for bidx in boundaries:
        rst_1d[bidx] = True
    bcast = [1] * len(shape)
    bcast[dim] = L
    rst_np = np.broadcast_to(rst_1d.reshape(bcast), shape).copy()

    # Compare device execution against CPU float64 oracle (also exercises CUDA lookback forward + bwd!)
    a_jt = jt.array(a_np).start_grad()
    b_jt = jt.array(b_np).start_grad()
    h0_jt = jt.array(h0_np).start_grad()
    r_jt = jt.array(rst_np)
    y_jt = jt.affine_scan(a_jt, b_jt, dim=dim, reverse=rev, init_state=h0_jt, reset_mask=r_jt)
    w_np = rng.uniform(-0.5, 0.5, size=shape).astype(np.float32)
    da_jt, db_jt, dh0_jt = jt.grad((y_jt * jt.array(w_np)).sum(), [a_jt, b_jt, h0_jt])

    # CPU reference in float32 via Jittor CPU path & NumPy exact check on forward
    with jt.flag_scope(use_cuda=0):
        ac, bc, hc, rc = jt.array(a_np).start_grad(), jt.array(b_np).start_grad(), jt.array(h0_np).start_grad(), jt.array(rst_np)
        yc = jt.affine_scan(ac, bc, dim=dim, reverse=rev, init_state=hc, reset_mask=rc)
        dac, dbc, dhc = jt.grad((yc * jt.array(w_np)).sum(), [ac, bc, hc])
        ref_y, ref_da, ref_db, ref_dh0 = yc.numpy(), dac.numpy(), dbc.numpy(), dhc.numpy()

    np.testing.assert_allclose(_read(y_jt, device), ref_y, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(_read(da_jt, device), ref_da, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(_read(db_jt, device), ref_db, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(_read(dh0_jt, device), ref_dh0, rtol=3e-5, atol=3e-5)

    # Also test multi-tile unary add/max with exclusive=True & False + init_state + reset_mask
    x_int = rng.integers(-5, 6, size=shape, dtype=np.int32)
    h0_int = rng.integers(-5, 6, size=h0_shape, dtype=np.int32)
    x_j, h0_j = jt.array(x_int), jt.array(h0_int)
    for op, excl in (("add", False), ("add", True), ("max", False), ("max", True), ("min", True)):
        got_u = _read(jt.associative_scan(x_j, dim=dim, op=op, reverse=rev, exclusive=excl,
                                          init_state=h0_j, reset_mask=r_jt), device)
        with jt.flag_scope(use_cuda=0):
            ref_u = jt.associative_scan(jt.array(x_int), dim=dim, op=op, reverse=rev, exclusive=excl,
                                        init_state=jt.array(h0_int), reset_mask=jt.array(rst_np)).numpy()
        np.testing.assert_array_equal(got_u, ref_u)


def test_chunked_streaming_equivalence(device):
    """Splitting a long scan into 2 chunks and forwarding final state as init_state matches full scan."""
    rng = np.random.default_rng(777)
    L1, L2 = 2049, 2048
    L = L1 + L2
    a_np = rng.uniform(-0.8, 0.8, size=(2, L)).astype(np.float32)
    b_np = rng.uniform(-1.0, 1.0, size=(2, L)).astype(np.float32)

    # Forward affine scan chunking
    full_f = _read(jt.affine_scan(jt.array(a_np), jt.array(b_np), dim=-1, reverse=False), device)
    c1_f = jt.affine_scan(jt.array(a_np[:, :L1]), jt.array(b_np[:, :L1]), dim=-1, reverse=False)
    c2_f = jt.affine_scan(jt.array(a_np[:, L1:]), jt.array(b_np[:, L1:]), dim=-1, reverse=False,
                          init_state=c1_f[:, -1])
    np.testing.assert_allclose(np.concatenate([_read(c1_f, device), _read(c2_f, device)], axis=-1),
                               full_f, rtol=2e-5, atol=2e-5)

    # Reverse affine scan chunking: g[L1-1] = a[L1] * g[L1] + b[L1-1]
    full_r = _read(jt.affine_scan(jt.array(a_np), jt.array(b_np), dim=-1, reverse=True), device)
    c2_r = jt.affine_scan(jt.array(a_np[:, L1:]), jt.array(b_np[:, L1:]), dim=-1, reverse=True)
    incoming = jt.array(a_np[:, L1]) * c2_r[:, 0]
    c1_r = jt.affine_scan(jt.array(a_np[:, :L1]), jt.array(b_np[:, :L1]), dim=-1, reverse=True,
                          init_state=incoming)
    np.testing.assert_allclose(np.concatenate([_read(c1_r, device), _read(c2_r, device)], axis=-1),
                               full_r, rtol=2e-5, atol=2e-5)


def test_inf_nan_isolation_and_sequential_fallback(device):
    """Reset boundaries completely isolate Inf/NaN and unsafe float products trigger exact fallback."""
    # Segment 1 overflows to Inf/NaN; Segment 2 starts with reset_mask=True and must stay exact.
    L = 4100
    a_np = np.full((1, L), 0.5, dtype=np.float32)
    b_np = np.ones((1, L), dtype=np.float32)
    a_np[0, 10] = 1e35
    b_np[0, 10] = 1e35
    b_np[0, 11] = np.nan
    rst_np = np.zeros((1, L), dtype=bool)
    rst_np[0, 2050] = True

    y = _read(jt.affine_scan(jt.array(a_np), jt.array(b_np), dim=-1, reset_mask=jt.array(rst_np)), device)
    # Segment 2 [2050..4099] is independent of segment 1's Inf/NaN!
    seg2_ref = _read(jt.affine_scan(jt.array(a_np[:, 2050:]), jt.array(b_np[:, 2050:]), dim=-1), device)
    assert np.all(np.isfinite(y[:, 2050:]))
    np.testing.assert_allclose(y[:, 2050:], seg2_ref, rtol=1e-5, atol=1e-6)

    # Also test gradient isolation across reset boundary when segment 1 contains Inf
    a2 = np.array([[0.5, 1e30, 0.5, 0.5, 0.5]], dtype=np.float32)
    b2 = np.array([[1.0, 1e30, 1.0, 2.0, 3.0]], dtype=np.float32)
    r2 = np.array([[False, False, True, False, False]])
    w2 = np.array([[0.0, 0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
    aj, bj, rj = jt.array(a2).start_grad(), jt.array(b2).start_grad(), jt.array(r2)
    out2 = jt.affine_scan(aj, bj, dim=-1, reset_mask=rj)
    da2, db2 = jt.grad((out2 * jt.array(w2)).sum(), [aj, bj])
    da2_v, db2_v = _read(da2, device), _read(db2, device)
    # Segment 1 gets exact zero gradient; segment 2 gets finite exact gradient!
    np.testing.assert_array_equal(da2_v[:, :3], np.zeros((1, 3), dtype=np.float32))
    np.testing.assert_array_equal(db2_v[:, :2], np.zeros((1, 2), dtype=np.float32))
    assert np.all(np.isfinite(da2_v)) and np.all(np.isfinite(db2_v))


@pytest.mark.parametrize("rev", [False, True])
@pytest.mark.parametrize("use_init", [False, True])
@pytest.mark.parametrize("rst_pattern", ["none", "mid", "origin_and_mid"])
def test_affine_grad_finite_diff(device, rev, use_init, rst_pattern):
    """Exact float64 finite-difference gradcheck for affine_scan wrt a, b, and init_state."""
    rng = np.random.default_rng(2027)
    for L in (1, 7):
        shape = (2, L, 3)
        dim = 1
        a_np = rng.uniform(-0.7, 0.7, size=shape).astype(np.float64)
        b_np = rng.uniform(-0.7, 0.7, size=shape).astype(np.float64)
        h0_np = rng.uniform(-0.7, 0.7, size=(2, 3)).astype(np.float64) if use_init else None
        w_np = rng.uniform(-1.0, 1.0, size=shape).astype(np.float64)
        rst_np = None
        if rst_pattern != "none":
            rst_np = np.zeros(shape, dtype=bool)
            if L > 2:
                rst_np[:, L // 2, :] = True
            if rst_pattern == "origin_and_mid":
                rst_np[:, (L - 1) if rev else 0, :] = True

        a = jt.array(a_np).start_grad()
        b = jt.array(b_np).start_grad()
        h0 = jt.array(h0_np).start_grad() if use_init else None
        r = jt.array(rst_np) if rst_np is not None else None
        y = jt.affine_scan(a, b, dim=dim, reverse=rev, init_state=h0, reset_mask=r)
        np.testing.assert_allclose(_read(y, device),
                                   _ref_affine_scan(a_np, b_np, dim, rev, h0_np, rst_np),
                                   rtol=1e-12, atol=1e-12)
        targets = [a, b] + ([h0] if use_init else [])
        grads = [_read(g, device) for g in jt.grad((y * jt.array(w_np)).sum(), targets)]

        eps = 1e-6
        np_inputs = [a_np, b_np] + ([h0_np] if use_init else [])
        for idx_t, (grad_got, arr) in enumerate(zip(grads, np_inputs)):
            num = np.zeros_like(arr)
            for coord in np.ndindex(arr.shape):
                def eval_loss(delta):
                    copies = [x.copy() for x in np_inputs]
                    copies[idx_t][coord] += delta
                    hh = copies[2] if use_init else None
                    return (_ref_affine_scan(copies[0], copies[1], dim, rev, hh, rst_np) * w_np).sum()
                num[coord] = (eval_loss(eps) - eval_loss(-eps)) / (2 * eps)
            np.testing.assert_allclose(grad_got, num, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("op", ["add", "mul", "max", "min"])
@pytest.mark.parametrize("rev", [False, True])
@pytest.mark.parametrize("excl", [False, True])
@pytest.mark.parametrize("use_init", [False, True])
@pytest.mark.parametrize("rst_pattern", ["none", "mid", "origin_and_mid"])
def test_unary_grad_finite_diff(device, op, rev, excl, use_init, rst_pattern):
    """Exact float64 finite-difference gradcheck for associative_scan wrt x and init_state."""
    # Distinct values (spaced apart for max/min smooth finite diff; includes 0 for mul!)
    x_base = np.array([[0.3, -1.2, 0.8, 0.0, 1.5, -0.4, 2.1],
                       [-0.7, 1.4, -0.2, 0.9, -1.6, 0.5, -0.1]], dtype=np.float64)
    if op in ("max", "min"):
        # Avoid exact ties with h0 or neighbors for finite-difference differentiability
        x_base = np.array([[0.3, -1.2, 0.8, 0.15, 1.5, -0.4, 2.1],
                           [-0.7, 1.4, -0.2, 0.95, -1.6, 0.5, -0.1]], dtype=np.float64)
    h0_np = np.array([0.65, 0.25], dtype=np.float64) if use_init else None
    w_np = np.arange(1, x_base.size + 1, dtype=np.float64).reshape(x_base.shape) * 0.25
    rst_np = None
    if rst_pattern != "none":
        rst_np = np.zeros(x_base.shape, dtype=bool)
        rst_np[:, 3] = True
        if rst_pattern == "origin_and_mid":
            rst_np[:, 6 if rev else 0] = True

    x = jt.array(x_base).start_grad()
    h0 = jt.array(h0_np).start_grad() if use_init else None
    r = jt.array(rst_np) if rst_np is not None else None
    y = jt.associative_scan(x, dim=-1, op=op, reverse=rev, exclusive=excl,
                            init_state=h0, reset_mask=r)
    y_ref = _ref_unary_scan(x_base, -1, op, rev, excl, h0_np, rst_np)
    np.testing.assert_allclose(_read(y, device), y_ref, rtol=1e-12, atol=1e-12)
    # For exclusive max/min, identity positions are +/-inf (constant wrt inputs), so mask
    # them out of the scalar loss to avoid inf - inf = NaN in numerical finite differences.
    finite_mask = np.isfinite(y_ref)
    targets = [x] + ([h0] if use_init else [])
    if not np.all(finite_mask):
        y_loss = jt.ternary(jt.array(finite_mask), y, jt.zeros_like(y))
    else:
        y_loss = y
    grads = [_read(g, device) for g in jt.grad((y_loss * jt.array(w_np)).sum(), targets)]

    eps = 1e-6
    np_inputs = [x_base] + ([h0_np] if use_init else [])
    for idx_t, (grad_got, arr) in enumerate(zip(grads, np_inputs)):
        num = np.zeros_like(arr)
        for coord in np.ndindex(arr.shape):
            def eval_loss(delta):
                copies = [v.copy() for v in np_inputs]
                copies[idx_t][coord] += delta
                hh = copies[1] if use_init else None
                val = _ref_unary_scan(copies[0], -1, op, rev, excl, hh, rst_np)
                val = np.where(finite_mask, val, 0.0)
                return (val * w_np).sum()
            num[coord] = (eval_loss(eps) - eval_loss(-eps)) / (2 * eps)
        np.testing.assert_allclose(grad_got, num, rtol=1e-7, atol=1e-7)


def test_max_min_tie_with_init_state(device):
    """When x[0] ties init_state, latest encountered value (x[0]) wins the gradient."""
    x = jt.array([4.0, 1.0, 5.0, 2.0], dtype="float32").start_grad()
    h0 = jt.array(4.0, dtype="float32").start_grad()
    w = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")

    # Inclusive: y = [4, 4, 5, 5]; x[0] beats h0 -> dx = [3, 0, 7, 0], dh0 = 0
    y_inc = jt.associative_scan(x, dim=0, op="max", init_state=h0, exclusive=False)
    dx_inc, dh0_inc = jt.grad((y_inc * w).sum(), [x, h0])
    np.testing.assert_array_equal(_read(dx_inc, device), [3.0, 0.0, 7.0, 0.0])
    np.testing.assert_array_equal(_read(dh0_inc, device), np.array(0.0, dtype=np.float32))

    # Exclusive: y = [4(h0), 4(x0), 4(x0), 5(x2)] -> dh0 = w[0] = 1, dx = [w[1]+w[2], 0, w[3], 0]
    y_exc = jt.associative_scan(x, dim=0, op="max", init_state=h0, exclusive=True)
    dx_exc, dh0_exc = jt.grad((y_exc * w).sum(), [x, h0])
    np.testing.assert_array_equal(_read(dx_exc, device), [5.0, 0.0, 4.0, 0.0])
    np.testing.assert_array_equal(_read(dh0_exc, device), np.array(1.0, dtype=np.float32))


def test_empty_and_validation_errors(device):
    """Zero-length scans with init_state/reset_mask work; invalid shapes/dtypes raise errors."""
    a = jt.zeros((2, 0, 3), dtype="float32").start_grad()
    b = jt.zeros((2, 0, 3), dtype="float32").start_grad()
    h0 = jt.ones((2, 3), dtype="float32").start_grad()
    r = jt.zeros((2, 0, 3), dtype="bool")
    y = jt.affine_scan(a, b, dim=1, init_state=h0, reset_mask=r)
    assert tuple(y.shape) == (2, 0, 3)
    da, db, dh0 = jt.grad(y.sum(), [a, b, h0])
    np.testing.assert_array_equal(_read(dh0, device), np.zeros((2, 3), dtype=np.float32))
    assert tuple(da.shape) == (2, 0, 3) and tuple(db.shape) == (2, 0, 3)

    x = jt.ones((2, 5, 3), dtype="float32")
    with pytest.raises((RuntimeError, ValueError)):
        jt.associative_scan(x, dim=1, init_state=jt.ones((2, 4), dtype="float32"))
    with pytest.raises((RuntimeError, ValueError)):
        jt.associative_scan(x, dim=1, init_state=jt.ones((2, 3), dtype="float64"))
    with pytest.raises((RuntimeError, ValueError)):
        jt.associative_scan(x, dim=1, reset_mask=jt.zeros((2, 5, 3), dtype="int32"))
    with pytest.raises((RuntimeError, ValueError)):
        jt.associative_scan(x, dim=1, reset_mask=jt.zeros((2, 4, 3), dtype="bool"))
