"""Real Ascend 910B tests for native ACL ScanOp (unary scans + AscendC Mamba affine_scan)."""

import itertools
import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


def _require_acl():
    require_accelerator("acl")


OPS = dict(add=np.add, mul=np.multiply, max=np.maximum, min=np.minimum)


def _reference_unary(x, dim, op, rev, excl):
    moved = np.moveaxis(x, dim, -1)
    seq = moved[..., ::-1] if rev else moved
    ufunc = {"add": np.add, "mul": np.multiply, "max": np.maximum, "min": np.minimum}[op]
    acc = ufunc.accumulate(seq, axis=-1, dtype=moved.dtype) if seq.shape[-1] else seq.copy()
    if excl and acc.shape[-1]:
        shifted = np.empty_like(acc)
        shifted[..., 1:] = acc[..., :-1]
        if moved.dtype.kind == "f":
            ident = {"add": 0.0, "mul": 1.0, "max": -np.inf, "min": np.inf}[op]
        else:
            info = np.iinfo(moved.dtype)
            ident = {"add": 0, "mul": 1, "max": info.min, "min": info.max}[op]
        shifted[..., 0] = ident
        acc = shifted
    return np.moveaxis(acc[..., ::-1] if rev else acc, -1, dim)


def _reference_affine(a, b, dim, rev):
    a_m = np.moveaxis(a.astype(np.float64), dim, -1)
    b_m = np.moveaxis(b.astype(np.float64), dim, -1)
    L = a_m.shape[-1]
    y = np.zeros_like(b_m)
    if L == 0:
        return np.moveaxis(y, -1, dim).astype(np.float32)
    h = np.zeros(a_m.shape[:-1], dtype=np.float64)
    if not rev:
        for t in range(L):
            h = a_m[..., t] * h + b_m[..., t]
            y[..., t] = h
    else:
        for t in range(L - 1, -1, -1):
            coeff = a_m[..., t + 1] if t < L - 1 else 0.0
            h = coeff * h + b_m[..., t]
            y[..., t] = h
    return np.moveaxis(y, -1, dim).astype(np.float32)


def _reference_affine_bwd(a, b, dy, dim, rev):
    y = _reference_affine(a, b, dim, rev)
    dh = _reference_affine(a, dy, dim, not rev)
    # previous(x, dim, reverse=False): shift right by 1 with 0 fill
    def prev_fwd(arr):
        m = np.moveaxis(arr, dim, -1)
        out = np.zeros_like(m)
        if m.shape[-1] > 1:
            out[..., 1:] = m[..., :-1]
        return np.moveaxis(out, -1, dim)

    da = (y * prev_fwd(dh)) if rev else (dh * prev_fwd(y))
    return y, da.astype(np.float32), dh.astype(np.float32)


def _read_npu(v):
    v.sync()
    if v.numel():
        assert v.location() == "device"
    if str(v.dtype) == "bfloat16":
        return v.float32().numpy()
    return v.numpy()


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "int32", "int64"])
def test_acl_scan_matrix_all_ops_no_fallback(dtype):
    _require_acl()
    np_type = "float32" if dtype in ("float16", "bfloat16") else dtype
    lengths = (0, 1, 7, 32, 33, 256, 2048, 4097)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0, amp_reg=0), forbid_backend_fallbacks():
        for n, dim in itertools.product(lengths, (0, 1, -1)):
            pattern = np.resize(np.array([1, -1, -1, 1, 1, 1, -1, -1], np_type), n)
            data = np.moveaxis(np.stack((pattern, -pattern))[None], -1, dim).copy()
            x = jt.array(data, dtype=dtype)
            for rev, excl, op in itertools.product((False, True), (False, True), OPS):
                y = jt.associative_scan(x, dim, op, rev, excl)
                assert str(y.dtype) == dtype
                np.testing.assert_array_equal(_read_npu(y), _reference_unary(data, dim, op, rev, excl))
            if np.dtype(np_type).kind == "f":
                a = jt.array(np.ones_like(data), dtype=dtype)
                for rev in (False, True):
                    y = jt.affine_scan(a, x, dim, rev)
                    assert str(y.dtype) == dtype
                    np.testing.assert_array_equal(_read_npu(y), _reference_unary(data, dim, "add", rev, False))
        jt.sync_all(True)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((4, 128, 64), 1),     # Regime 0: Batched-Time SIMD (D=64, D%16==0)
        ((2, 64, 256), 1),     # Regime 0: Batched-Time SIMD (D=256)
        ((2, 137, 35), 1),     # Regime 1: Wide-D SIMD (odd D=35)
        ((2, 16, 2304), 1),    # Regime 1: Wide-D SIMD (> DTILE=2048)
        ((2, 3, 4097), -1),    # Regime 2: Narrow-D (D=1, L=4097)
        ((2, 513, 3), 1),      # Regime 2: Narrow-D (D=3)
    ],
)
@pytest.mark.parametrize("rev", [False, True])
def test_acl_affine_scan_forward_and_backward_no_fallback(dtype, shape, dim, rev):
    _require_acl()
    rng = np.random.RandomState(534)
    aa = rng.uniform(-0.85, 0.85, shape).astype(np.float32)
    bb = rng.uniform(-0.85, 0.85, shape).astype(np.float32)
    ww = rng.uniform(-0.85, 0.85, shape).astype(np.float32)

    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        a = jt.array(aa, dtype=dtype)
        b = jt.array(bb, dtype=dtype)
        w = jt.array(ww, dtype=dtype)
        # Quantized inputs for fair FP16/BF16 reference comparison
        a_q = _read_npu(a).astype(np.float32)
        b_q = _read_npu(b).astype(np.float32)
        w_q = _read_npu(w).astype(np.float32)
        ref_y, ref_da, ref_db = _reference_affine_bwd(a_q, b_q, w_q, dim, rev)

        out = jt.affine_scan(a, b, dim, rev)
        da, db = jt.grad((out.float32() * w.float32()).sum(), [a, b])
        jt.sync_all(True)

        atol = 1e-4 if dtype == "float32" else 5e-2
        rtol = 1e-4 if dtype == "float32" else 5e-2
        np.testing.assert_allclose(_read_npu(out).astype(np.float32), ref_y, rtol=rtol, atol=atol)
        np.testing.assert_allclose(_read_npu(da).astype(np.float32), ref_da, rtol=rtol, atol=atol)
        np.testing.assert_allclose(_read_npu(db).astype(np.float32), ref_db, rtol=rtol, atol=atol)


@pytest.mark.parametrize("op", ["add", "mul", "max", "min"])
def test_acl_unary_scan_grad_no_fallback(op):
    _require_acl()
    values = np.array([[2, 0, -3, -3, 0, 4, 4], [0, 2, 2, -1, 1, 1, 3]], np.float32)
    weights = np.arange(1, values.size + 1, dtype=np.float32).reshape(values.shape)

    for rev, excl in itertools.product((False, True), repeat=2):
        # Compute exact finite-difference / analytical reference on CPU
        with jt.flag_scope(use_cuda=0):
            xc = jt.array(values)
            yc = jt.associative_scan(xc, -1, op, rev, excl)
            dxc = jt.grad((yc * jt.array(weights)).sum(), xc).numpy()

        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            x = jt.array(values)
            y = jt.associative_scan(x, -1, op, rev, excl)
            dx = jt.grad((y * jt.array(weights)).sum(), x)
            jt.sync_all(True)
            np.testing.assert_allclose(_read_npu(dx), dxc, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_acl_scan_wide_fp32_accumulator_and_grad(dtype):
    """A narrow accumulator stops incrementing at 256 (BF16) or 2048 (FP16)."""
    _require_acl()
    values = np.ones((2, 4096), dtype=np.float32)
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        a = jt.array(values, dtype=dtype)
        b = jt.array(values, dtype=dtype)
        y = jt.affine_scan(a, b)
        da, db = jt.grad(y.float32().sum(), [a, b])
        u = jt.associative_scan(b, -1, "add")
        jt.sync_all(True)
        np.testing.assert_array_equal(_read_npu(y)[:, -1], [4096, 4096])
        np.testing.assert_array_equal(_read_npu(db)[:, 0], [4096, 4096])
        np.testing.assert_array_equal(_read_npu(da)[:, :1], np.zeros((2, 1)))
        np.testing.assert_array_equal(_read_npu(u)[:, -1], [4096, 4096])


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_acl_scan_modular_arithmetic(dtype):
    _require_acl()
    limits = np.iinfo(dtype)
    data = np.array([limits.max, 2, 3, limits.min, -1, 7], dtype=dtype)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0), forbid_backend_fallbacks():
        for op in OPS:
            y = jt.associative_scan(jt.array(data), op=op)
            jt.sync_all(True)
            np.testing.assert_array_equal(_read_npu(y), _reference_unary(data, -1, op, False, False))


@pytest.mark.parametrize("op", ["max", "min"])
def test_acl_scan_latest_nan_wins_and_grad_no_fallback(op):
    _require_acl()
    values = np.array([1, 1, np.nan, 8, np.nan, 0, 1], np.float32)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(values)
        y = jt.associative_scan(x, op=op)
        dx = jt.grad(y.sum(), x)
        jt.sync_all(True)
        np.testing.assert_array_equal(_read_npu(dx), [1, 1, 2, 0, 3, 0, 0])


def test_acl_scan_noncontiguous_and_nan():
    _require_acl()
    data = np.array([[1, 0, np.nan, 3, np.nan], [1, -2, 4, -5, 3]], np.float32)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(data).transpose(0, 1)
        for op in OPS:
            y = jt.associative_scan(x, 0, op)
            np.testing.assert_array_equal(_read_npu(y), _reference_unary(data.T, 0, op, False, False))
        a = jt.array(np.ones_like(data)).transpose(0, 1)
        ya = jt.affine_scan(a, x, 0)
        jt.sync_all(True)
        np.testing.assert_array_equal(_read_npu(ya), data.T.cumsum(0))


@pytest.mark.parametrize("width", [1, 64, 2560])
@pytest.mark.parametrize("length", [4, 8192])
@pytest.mark.parametrize("rev,excl", list(itertools.product((False, True), repeat=2)))
def test_acl_cumsum_compensated_cancellation(width, length, rev, excl):
    _require_acl()
    seq = np.tile(np.array([2**24, 1, -(2**24), 1], np.float32), length // 4)
    values = np.repeat(seq[:, None], width, axis=1)

    def check(var, reverse):
        ref = _reference_unary(seq.astype(np.float64), 0, "add", reverse, excl)
        assert str(var.dtype) == "float32"
        np.testing.assert_array_equal(_read_npu(var), np.broadcast_to(ref.astype(np.float32)[:, None], values.shape))

    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        if not rev and not excl:
            check(jt.cumsum(jt.array(values).stop_grad().sync(), dim=0), False)
        x = jt.array(values)
        y = jt.associative_scan(x, 0, "add", rev, excl)
        dx = jt.grad((y * jt.array(values)).sum(), x)
        check(y, rev)
        check(dx, not rev)
        jt.sync_all(True)


@pytest.mark.parametrize("width", [1, 64, 2560])
@pytest.mark.parametrize("length", [4, 8192])
def test_acl_cumsum_compensated_complex64(width, length):
    _require_acl()
    h = 2**24
    seq = np.tile(np.array([complex(h, h), 1-1j, complex(-h, -h), 1+2j], np.complex64), length // 4)
    data = np.repeat(seq[:, None], width, axis=1)
    ref = np.cumsum(seq, dtype=np.complex128).astype(np.complex64)

    def check(v, expected):
        assert str(v.dtype) == "complex64"
        np.testing.assert_array_equal(_read_npu(v), np.broadcast_to(expected[:, None], data.shape))

    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        with jt.no_grad():
            check(jt.cumsum(jt.array(data).stop_grad().sync(), 0), ref)
        with jt.enable_grad():
            x = jt.array(data).start_grad()
            y = jt.cumsum(x, -2)
            check(y, ref)
            # Reverse the seed so the VJP encounters the same cancellation.
            weights = jt.array(data[::-1].copy().view(np.float32).reshape(length, width, 2))
            loss = (jt.reinterpret_view(y, [length, width, 2], "float32") * weights).sum()
            check(jt.grad(loss, x), ref[::-1])
        jt.sync_all(True)


@pytest.mark.parametrize("layout", ["transpose", "broadcast"])
def test_acl_cumsum_compensated_complex_views(layout):
    _require_acl()
    h = 2**24
    seq = np.array([complex(h, h), 1-1j, complex(-h, -h), 1+2j], np.complex64)
    data = np.broadcast_to(seq[None, :, None], (2, 4, 3)).copy()
    with jt.flag_scope(use_cuda=1, amp_reg=0, transpose_storage_view=1), forbid_backend_fallbacks():
        x = jt.array(data).start_grad().transpose((0, 2, 1))
        assert not x._storage_is_contiguous()
        y = jt.cumsum(x, -1)
        viewed = y.transpose((0, 2, 1)) if layout == "transpose" else y.sum(1)
        pattern = seq[::-1, None] if layout == "transpose" else seq[::-1]
        w = np.broadcast_to(pattern, tuple(viewed.shape)).copy()
        seed = w.transpose(0, 2, 1) if layout == "transpose" else np.broadcast_to(w[:, None, :], x.shape)
        lanes = jt.reinterpret_view(viewed, list(viewed.shape) + [2], "float32")
        loss = (lanes * jt.array(w.view(np.float32).reshape(tuple(lanes.shape)))).sum()
        # jt.grad can return an independent dense copy of a zero-stride
        # target. Check the actual cotangent passed into cumsum's VJP.
        seen = []
        def check_layout(dout):
            if layout == "broadcast":
                # sum(1) gives identical rows. Explicitly expand one row
                # so this test also covers runtimes with a dense sum VJP.
                # Slice float lanes to keep this test independent of complex indexing.
                pairs = jt.reinterpret_view(dout.contiguous(), [2, 3, 4, 2], "float32")
                row = jt.reinterpret_view(pairs[:, 0].contiguous(), [2, 4], "complex64").sync()
                dout = row.broadcast(y.shape, dims=[1])
            assert not dout._storage_is_contiguous()
            seen.append(dout)
            return dout

        handle = y.register_hook(check_layout)
        try:
            dy, dx = jt.grad(loss, [y, x])
        finally:
            handle.remove()
        assert len(seen) == 1
        np.testing.assert_array_equal(_read_npu(seen[0]), seed)
        np.testing.assert_array_equal(_read_npu(y), data.transpose(0, 2, 1).cumsum(-1, dtype=np.complex128).astype(np.complex64))
        np.testing.assert_array_equal(_read_npu(dy), seed)
        np.testing.assert_array_equal(_read_npu(dx), seed[..., ::-1].cumsum(-1, dtype=np.complex128).astype(np.complex64)[..., ::-1])
        jt.sync_all(True)


def test_acl_cumsum_compensated_complex_rank8():
    _require_acl()
    data = np.arange(48, dtype=np.float32).reshape(2, 1, 2, 3, 1, 2, 1, 2) + 1j
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        x = jt.array(data).start_grad()
        y = jt.cumsum(x, 3)
        np.testing.assert_array_equal(_read_npu(y), data.cumsum(3))
        loss = jt.reinterpret_view(y.reshape(-1), [data.size, 2], "float32").sum()
        dx = jt.grad(loss, x)
        np.testing.assert_array_equal(_read_npu(dx), np.full_like(data, 1+1j).cumsum(3)[:, :, :, ::-1])
        jt.sync_all(True)


def test_acl_cumsum_compensated_complex_declines_cumprod():
    from jittor._runtime.dispatch import backend_op
    from jittor.backends.acl.kernels import tensor

    _require_acl()
    data = np.array([1+2j, 3-1j, 2j], np.complex64)
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        x = jt.array(data).stop_grad().sync()
        assert backend_op("scan")(x, 0, True) is None
        assert tensor.cumprod_acl(x, 0) is None
        with pytest.raises(NotImplementedError, match="Bool"):
            tensor.cumsum_acl(jt.array([True, False]), 0)


@pytest.mark.parametrize("width", [1, 7, 8, 35, 64, 512, 513, 2049, 2560])
def test_acl_cumsum_compensated_special_values(width):
    _require_acl()
    # Interleave finite and exceptional lanes, including across tile boundaries.
    lanes = np.array([
        [np.inf, 1, -np.inf, 2], [-np.inf, 1, 2, 3], [1, np.nan, 2, 3],
        [-0., -0., 0., -0.], [np.inf, 1, 2, 3], [1, 2, 3, 4],
    ], np.float32)
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks(), np.errstate(invalid="ignore"):
        for length in (0, 1, 4):
            data = lanes[(np.arange(len(lanes))[:, None] + np.arange(width)) % len(lanes)]
            data = data.transpose(0, 2, 1)[:, :length, :].copy()
            x = jt.array(data)
            for rev, excl in itertools.product((False, True), repeat=2):
                got = _read_npu(jt.associative_scan(x, 1, "add", rev, excl))
                ref = _reference_unary(data, 1, "add", rev, excl)
                np.testing.assert_array_equal(got, ref)
                zeros = ref == 0
                np.testing.assert_array_equal(np.signbit(got[zeros]), np.signbit(ref[zeros]))
        jt.sync_all(True)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("adapter", [False, True])
def test_acl_cumsum_double_backward(dtype, adapter):
    from jittor.backends.acl.kernels import tensor

    _require_acl()
    data = np.arange(1, 13, dtype=np.float32).reshape(4, 3)
    if dtype == "complex64":
        data = data + 1j * data[::-1]
    lanes = data.view(np.float32).reshape(4, -1)
    weights = np.arange(1, lanes.size + 1, dtype=np.float32).reshape(lanes.shape)
    direction = weights[::-1].copy()

    def as_real(v):
        if dtype == "float32":
            return v
        return jt.reinterpret_view(v, [4, 3, 2], "float32").reshape(4, 6)

    def adjoint(value):
        scaled = 2 * weights * value.cumsum(0)
        return scaled[::-1].cumsum(0)[::-1]

    with jt.flag_scope(use_cuda=1, amp_reg=0), jt.enable_grad(), forbid_backend_fallbacks():
        x = jt.array(data).start_grad()
        y = as_real((tensor.cumsum_acl if adapter else jt.cumsum)(x, 0))
        g = jt.grad((y * y * jt.array(weights).stop_grad()).sum(), x, retain_graph=True)
        h = jt.grad((as_real(g) * jt.array(direction).stop_grad()).sum(), x)
        np.testing.assert_array_equal(_read_npu(as_real(g)), adjoint(lanes))
        np.testing.assert_array_equal(_read_npu(as_real(h)), adjoint(direction))


def test_acl_cumsum_complex_slices_and_expansion():
    from jittor.backends.acl.kernels import tensor

    _require_acl()
    data = np.arange(48, dtype=np.float32).reshape(6, 8)
    data = data + 1j * data[::-1]
    with jt.flag_scope(use_cuda=1, amp_reg=0), jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array(data).sync()
        for v, ref in ((x[1:], data[1:]), (x[1:, 1::2], data[1:, 1::2]),
                       (x.broadcast([3, 6, 8], dims=[0]), np.broadcast_to(data, (3, 6, 8)))):
            v.sync()
            for fn in (jt.cumsum, tensor.cumsum_acl):
                np.testing.assert_array_equal(_read_npu(fn(v, -2)), ref.cumsum(-2))


def test_acl_cumsum_complex_nonfinite_lanes():
    _require_acl()
    parts = np.array([[-0., -0.], [-0., np.inf], [1., 2.], [np.nan, -np.inf]], np.float32)
    data = parts.view(np.complex64).reshape(4)
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks(), np.errstate(invalid="ignore"):
        actual = _read_npu(jt.cumsum(jt.array(data), 0)).view(np.float32).reshape(4, 2)
        ref = parts.cumsum(0)
        np.testing.assert_array_equal(actual, ref)
        np.testing.assert_array_equal(np.signbit(actual[ref == 0]), np.signbit(ref[ref == 0]))


def _ref_cumminmax(arr, dim, is_min):
    m = np.ascontiguousarray(np.moveaxis(arr.astype(np.float32), dim, -1))
    L = m.shape[-1]
    out_v = np.empty_like(m)
    out_i = np.empty(m.shape, dtype=np.int64)
    flat = m.reshape(-1, L)
    fv = out_v.reshape(-1, L)
    fi = out_i.reshape(-1, L)
    for r in range(flat.shape[0]):
        bv = flat[r, 0]
        bi = 0
        fv[r, 0] = bv
        fi[r, 0] = 0
        for c in range(1, L):
            v = flat[r, c]
            if np.isnan(v) or (not np.isnan(bv) and (v <= bv if is_min else v >= bv)):
                bv = v
                bi = c
            fv[r, c] = bv
            fi[r, c] = bi
    return np.moveaxis(out_v, -1, dim), np.moveaxis(out_i, -1, dim)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((4, 64, 64), 1),      # Batched-Time (D=64)
        ((2, 32, 256), 1),     # Batched-Time (D=256)
        ((2, 24, 35), 1),      # Wide-D (odd D=35)
        ((2, 8, 2100), 1),     # Wide-D (> TILE_D=2048)
        ((32, 64), -1),        # Narrow-D Batched-Row (D=1)
        ((2, 25, 3), 1),       # Narrow-D (D=3)
    ],
)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("rev,excl", [(False, False), (True, False), (False, True), (True, True)])
def test_acl_unary_ascendc_regimes_no_fallback(dtype, shape, dim, op, rev, excl):
    _require_acl()
    rng = np.random.RandomState(701)
    if op == "mul":
        data = rng.choice([-1.0, 0.5, 1.0, 1.5], size=shape).astype(np.float32)
    else:
        data = rng.uniform(-2.0, 2.0, size=shape).astype(np.float32)
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        x = jt.array(data, dtype=dtype)
        x_q = _read_npu(x).astype(np.float32)
        y = jt.associative_scan(x, dim, op, rev, excl)
        got = _read_npu(y).astype(np.float32)
        ref = _reference_unary(x_q, dim, op, rev, excl).astype(np.float32)
        rtol = 1e-4 if dtype == "float32" else (2e-2 if dtype == "bfloat16" else 1e-2)
        atol = 1e-4 if dtype == "float32" else (2e-2 if dtype == "bfloat16" else 1e-2)
        np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)
        jt.sync_all(True)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("op_name", ["cummax", "cummin"])
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((5, 64), -1),         # Narrow-D Batched-Row (D=1)
        ((3, 4097), -1),       # Narrow-D streaming branch (L*D > 4096, D=1)
        ((3, 12, 3), 1),       # Narrow-D (D=3)
        ((3, 1367, 3), 1),     # Narrow-D streaming branch (L*D > 4096, D=3)
        ((3, 16, 64), 1),      # Batched-Time (D=64)
        ((3, 66, 64), 1),      # Batched-Time (> 4096 staging boundary)
        ((2, 10, 35), 1),      # Wide-D (odd D=35)
        ((2, 6, 1100), 1),     # Wide-D (> TILE_D=1024)
    ],
)
def test_acl_cummax_cummin_latest_tie_nan_signed_zero_no_fallback(dtype, op_name, shape, dim):
    _require_acl()
    rng = np.random.default_rng(910 + shape[-1])
    x_np = rng.uniform(-2.0, 2.0, size=shape).astype(np.float32)
    ext = -5.0 if op_name == "cummin" else 5.0
    m = np.moveaxis(x_np, dim, -1)
    L = m.shape[-1]
    if L >= 6 and m.shape[0] >= 2:
        m[0, ..., 1] = ext
        m[0, ..., 3] = ext
        m[1, ..., 2] = np.nan
        m[1, ..., 4] = np.nan
        if m.shape[0] >= 3:
            m[2, ...] = 1.0 if op_name == "cummin" else -1.0
            m[2, ..., 0] = -0.0
            m[2, ..., 1] = +0.0
    x_np = np.moveaxis(m, -1, dim).copy()

    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        # Test direct eager path (stop_grad materialized) AND lazy path
        for eager_stop in (True, False):
            x = jt.array(x_np, dtype=dtype)
            if eager_stop:
                x = x.stop_grad().sync()
            x_ref = _read_npu(x).astype(np.float32)
            vals, idxs = getattr(jt, op_name)(x, dim=dim)
            got_v = _read_npu(vals).astype(np.float32)
            got_i = _read_npu(idxs)
            assert got_i.dtype == np.int64
            ref_v, ref_i = _ref_cumminmax(x_ref, dim, op_name == "cummin")
            np.testing.assert_array_equal(got_i, ref_i)
            fin = ~np.isnan(ref_v)
            np.testing.assert_allclose(got_v[fin], ref_v[fin], rtol=0, atol=0)
            assert np.all(np.isnan(got_v[~fin]))
            zmask = fin & (ref_v == 0.0)
            if np.any(zmask):
                np.testing.assert_array_equal(np.signbit(got_v[zmask]), np.signbit(ref_v[zmask]))
        jt.sync_all(True)


@pytest.mark.parametrize("op_name", ["cummax", "cummin"])
def test_acl_cummax_cummin_grad_no_fallback(op_name):
    _require_acl()
    x_np = np.array(
        [
            [2.0, 5.0, 5.0, 1.0, 7.0],
            [3.0, -1.0, 4.0, -1.0, 2.0],
            [1.0, np.nan, 3.0, np.nan, 2.0],
        ],
        dtype=np.float32,
    )
    w_np = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [0.5, 1.5, 2.5, 3.5, 4.5],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ],
        dtype=np.float32,
    )
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        for dim in (0, 1, -1):
            x = jt.array(x_np)
            w = jt.array(w_np)
            vals, idxs = getattr(jt, op_name)(x, dim=dim)
            dx = jt.grad((vals * w).sum(), x)
            got_dx = _read_npu(dx)
            _, ref_i = _ref_cumminmax(x_np, dim, op_name == "cummin")
            ref_dx = np.zeros_like(x_np)
            if dim == 0:
                for c in range(x_np.shape[1]):
                    for r in range(x_np.shape[0]):
                        ref_dx[ref_i[r, c], c] += w_np[r, c]
            else:
                for r in range(x_np.shape[0]):
                    for c in range(x_np.shape[1]):
                        ref_dx[r, ref_i[r, c]] += w_np[r, c]
            np.testing.assert_allclose(got_dx, ref_dx, rtol=1e-5, atol=1e-5)
        jt.sync_all(True)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_acl_cumsum_cumprod_eager_and_grad_no_fallback(dtype):
    _require_acl()
    x_np = np.array([[1.5, 0.0, 2.0, -1.0], [2.0, -0.5, 1.5, 3.0]], dtype=np.float32)
    w_np = np.array([[1.0, 2.0, 3.0, 4.0], [0.5, 1.0, 1.5, 2.0]], dtype=np.float32)
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        # Eager no_grad path
        x_e = jt.array(x_np, dtype=dtype).stop_grad().sync()
        x_q = _read_npu(x_e).astype(np.float32)
        cs = jt.cumsum(x_e, dim=-1)
        cp = jt.cumprod(x_e, dim=-1)
        tol = 1e-4 if dtype == "float32" else 2e-2
        np.testing.assert_allclose(_read_npu(cs), np.cumsum(x_q, axis=-1), rtol=tol, atol=tol)
        np.testing.assert_allclose(_read_npu(cp), np.cumprod(x_q, axis=-1), rtol=tol, atol=tol)
        # Differentiable path including zero in cumprod
        x_g = jt.array(x_np, dtype=dtype)
        w = jt.array(w_np, dtype=dtype)
        dcs = jt.grad((jt.cumsum(x_g, dim=-1) * w).sum(), x_g)
        dcp = jt.grad((jt.cumprod(x_g, dim=-1) * w).sum(), x_g)
        np.testing.assert_allclose(
            _read_npu(dcs), np.cumsum(w_np[:, ::-1], axis=-1)[:, ::-1], rtol=tol, atol=tol
        )
        # Exact reference grad for cumprod at zeros
        ref_dcp = np.zeros_like(x_q)
        for r in range(x_q.shape[0]):
            for j in range(x_q.shape[1]):
                acc = 0.0
                for k in range(j, x_q.shape[1]):
                    prod = 1.0
                    for m in range(k + 1):
                        if m != j:
                            prod *= x_q[r, m]
                    acc += w_np[r, k] * prod
                ref_dcp[r, j] = acc
        np.testing.assert_allclose(_read_npu(dcp), ref_dcp, rtol=tol, atol=tol)
        jt.sync_all(True)


def test_acl_cumsum_cumprod_dispatch_survives_ops_scan_submodule_import():
    """Regression for #19040 shadowing: importing `jittor.ops.scan` binds the
    submodule onto `jt.ops.scan`, which must not break ACL cumsum/cumprod."""
    _require_acl()
    import importlib

    prev_scan = getattr(jt.ops, "scan", None)
    try:
        scan_mod = importlib.import_module("jittor.ops.scan")
        # Ensure shadowing holds even when jittor.ops.scan is already cached in sys.modules.
        setattr(jt.ops, "scan", scan_mod)
        assert getattr(jt.ops, "scan", None) is scan_mod

        rng = np.random.default_rng(123)
        x_np = rng.uniform(0.5, 1.5, size=(4, 8, 16)).astype(np.float32)
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            x = jt.array(x_np).stop_grad()
            x_q = _read_npu(x).astype(np.float32)
            for dim in (-1, 0, 1, -2):
                out_cp = jt.cumprod(x, dim=dim)
                out_cs = jt.cumsum(x, dim=dim)
                np.testing.assert_allclose(
                    _read_npu(out_cp), np.cumprod(x_q, axis=dim), rtol=1e-4, atol=1e-4
                )
                np.testing.assert_allclose(
                    _read_npu(out_cs), np.cumsum(x_q, axis=dim), rtol=1e-4, atol=1e-4
                )
        # Out-of-range negative/positive dim must be rejected safely, never double-normalized.
        with jt.flag_scope(use_cuda=1):
            x2 = jt.ones((3, 4), dtype="float32")
            for bad_dim in (-3, 2):
                with pytest.raises((IndexError, RuntimeError)):
                    jt.cumprod(x2, dim=bad_dim)
                with pytest.raises((IndexError, RuntimeError)):
                    jt.cumsum(x2, dim=bad_dim)
    finally:
        if prev_scan is not None:
            setattr(jt.ops, "scan", prev_scan)
        elif hasattr(jt.ops, "scan"):
            delattr(jt.ops, "scan")
