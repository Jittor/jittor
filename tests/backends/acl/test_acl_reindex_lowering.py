"""Real Ascend 910B tests for native ACL ReindexOp and ReindexReduceOp lowering."""

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


def _require_acl():
    require_accelerator("acl")


def _to_jt_dtype(np_arr, dtype_str):
    x = jt.array(np_arr)
    if dtype_str == "bfloat16":
        return x.bfloat16()
    if dtype_str == "float16":
        return x.float16()
    if dtype_str == "float32":
        return x.float32()
    if dtype_str == "int32":
        return x.int32()
    if dtype_str == "int64":
        return x.int64()
    if dtype_str == "bool":
        return x.bool()
    raise ValueError(dtype_str)


def _quantize_ref(arr, dtype_str):
    if dtype_str == "float16":
        return arr.astype(np.float16).astype(np.float32)
    if dtype_str == "bfloat16":
        u = arr.astype(np.float32).view(np.uint32)
        u = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
        return u.view(np.float32)
    return arr


@pytest.mark.parametrize("dtype_str", ["float32", "float16", "bfloat16", "int32", "int64"])
@pytest.mark.parametrize("shift_int,fill", [(-1, 0.0), (1, 3.0), (-2, -1.5)])
def test_acl_reindex_shift_and_backward_no_fallback(dtype_str, shift_int, fill):
    _require_acl()
    rng = np.random.RandomState(42)
    shift = f"{shift_int:+d}"
    if dtype_str.startswith("int"):
        x_np = rng.randint(-10, 10, size=(4, 17, 8)).astype(dtype_str)
        dy_np = rng.randint(-5, 5, size=(4, 17, 8)).astype(dtype_str)
        fill_val = int(fill)
        ref_y = np.full_like(x_np, fill_val)
    else:
        x_np = _quantize_ref(rng.randn(4, 17, 8).astype(np.float32), dtype_str)
        dy_np = _quantize_ref(rng.randn(4, 17, 8).astype(np.float32), dtype_str)
        fill_val = fill
        ref_y = np.full_like(x_np, fill_val, dtype=np.float32)

    L = x_np.shape[1]
    ref_dx = np.zeros_like(x_np, dtype=np.float32)
    for i in range(L):
        src = i + shift_int
        if 0 <= src < L:
            ref_y[:, i, :] = x_np[:, src, :]
            if not dtype_str.startswith("int"):
                ref_dx[:, src, :] += dy_np[:, i, :]

    with jt.flag_scope(use_cuda=1):
        x = _to_jt_dtype(x_np, dtype_str)
        dy = _to_jt_dtype(dy_np, dtype_str)
        jt.sync_all(True)
        with forbid_backend_fallbacks():
            y = x.reindex(x.shape, ["i0", f"i1{shift}", "i2"], overflow_value=fill_val)
            if dtype_str.startswith("int"):
                jt.sync_all(True)
                np.testing.assert_array_equal(y.numpy(), ref_y)
            else:
                dx = jt.grad((y * dy).sum(), x)
                jt.sync_all(True)
                atol = 1e-5 if dtype_str == "float32" else 2e-2
                np.testing.assert_allclose(y.float32().numpy(), ref_y, rtol=atol, atol=atol)
                np.testing.assert_allclose(dx.float32().numpy(), ref_dx, rtol=atol, atol=atol)


@pytest.mark.parametrize("dtype_str", ["float32", "float16", "bfloat16", "bool"])
def test_acl_reindex_pad_slice_flip_permute_broadcast(dtype_str):
    _require_acl()
    rng = np.random.RandomState(7)
    if dtype_str == "bool":
        x_np = (rng.rand(3, 8, 6) > 0.5)
    else:
        x_np = _quantize_ref(rng.randn(3, 8, 6).astype(np.float32), dtype_str)

    # 1. ConstantPad: [3, 12, 10], ["i0", "i1-2", "i2-1"], fill=1.0
    ref1 = np.pad(x_np, ((0, 0), (2, 2), (1, 3)), mode="constant",
                  constant_values=(True if dtype_str == "bool" else 1.0))
    # 2. Negative stride + pad + flip: [3, 6, 6], ["i0", "7 - 2*i1", "xshape2 - 1 - i2"]
    ref2 = np.full((3, 6, 6), False if dtype_str == "bool" else 0.0, dtype=x_np.dtype)
    for i1 in range(6):
        s1 = 7 - 2 * i1
        if 0 <= s1 < 8:
            ref2[:, i1, :] = x_np[:, s1, ::-1]
    # 3. Permute + broadcast: [2, 6, 3, 8], ["i2", "i3", "i1"]
    ref3 = np.broadcast_to(np.transpose(x_np, (2, 0, 1))[None, ...], (2, 6, 3, 8)).copy()
    # 4. Constant axis slice + broadcast: [4, 6], ["1", "3", "i1"]
    ref4 = np.broadcast_to(x_np[1, 3, :][None, :], (4, 6)).copy()
    # 5. Full overflow: [3, 4, 6], ["i0", "i1+20", "i2"], fill=1.0
    ref5 = np.full((3, 4, 6), True if dtype_str == "bool" else 1.0, dtype=x_np.dtype)
    # 6. Non-contiguous transposed input + shift
    xt = np.transpose(x_np, (0, 2, 1))
    ref6 = np.full_like(xt, False if dtype_str == "bool" else 0.0)
    ref6[:, :, 1:] = xt[:, :, :-1]

    fns_refs = [
        (lambda x: x.reindex([3, 12, 10], ["i0", "i1-2", "i2-1"], overflow_value=1.0), ref1),
        (lambda x: x.reindex([3, 6, 6], ["i0", "7 - 2*i1", "xshape2 - 1 - i2"], overflow_value=0.0), ref2),
        (lambda x: x.reindex([2, 6, 3, 8], ["i2", "i3", "i1"]), ref3),
        (lambda x: x.reindex([4, 6], ["1", "3", "i1"]), ref4),
        (lambda x: x.reindex([3, 4, 6], ["i0", "i1+20", "i2"], overflow_value=1.0), ref5),
        (lambda x: x.transpose(0, 2, 1).reindex([3, 6, 8], ["i0", "i1", "i2-1"], overflow_value=0.0), ref6),
    ]

    with jt.flag_scope(use_cuda=1):
        x = _to_jt_dtype(x_np, dtype_str)
        jt.sync_all(True)
        for fn, ref_np in fns_refs:
            with forbid_backend_fallbacks():
                got = fn(x)
                jt.sync_all(True)
            if dtype_str == "bool":
                np.testing.assert_array_equal(got.numpy(), ref_np)
            else:
                atol = 1e-5 if dtype_str == "float32" else 2e-2
                np.testing.assert_allclose(got.float32().numpy(), ref_np, rtol=atol, atol=atol)


def test_acl_reindex_fused_with_elementwise_no_fallback():
    """FusedOp containing ReindexOp (like ScanOp::grads previous(y) * dh) must stay on NPU."""
    _require_acl()
    rng = np.random.RandomState(13)
    x_np = rng.randn(8, 32, 16).astype(np.float32)
    w_np = rng.randn(8, 32, 16).astype(np.float32)

    prev = np.zeros_like(x_np)
    prev[:, 1:, :] = x_np[:, :-1, :]
    pre = prev * w_np + 1.0
    ref_y = np.maximum(pre, 0.0)
    dpre = (pre > 0).astype(np.float32)
    ref_dx = np.zeros_like(x_np)
    ref_dx[:, :-1, :] = (dpre * w_np)[:, 1:, :]

    with jt.flag_scope(use_cuda=1):
        x = jt.array(x_np)
        w = jt.array(w_np)
        jt.sync_all(True)
        with forbid_backend_fallbacks():
            p = x.reindex(x.shape, ["i0", "i1-1", "i2"], overflow_value=0.0)
            y = jt.nn.relu(p * w + 1.0)
            dx = jt.grad(y.sum(), x)
            jt.sync_all(True)
        np.testing.assert_allclose(y.numpy(), ref_y, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dx.numpy(), ref_dx, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype_str", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_acl_reindex_index_select_and_backward_with_oob(dtype_str, dim):
    _require_acl()
    rng = np.random.RandomState(100 + dim)
    shape = [5, 7, 6]
    x_np = _quantize_ref(rng.randn(*shape).astype(np.float32), dtype_str)
    L = shape[dim]
    idx_np = np.array([-2, 0, L - 1, 1, 1, L, L + 3, 2], dtype=np.int32)
    out_shape = list(shape)
    out_shape[dim] = len(idx_np)
    dy_np = _quantize_ref(rng.randn(*out_shape).astype(np.float32), dtype_str)
    exprs = [f"i{k}" if k != dim else f"@e0(i{dim})" for k in range(3)]

    ref_y = np.full(out_shape, -3.5, dtype=np.float32)
    ref_dx = np.zeros(shape, dtype=np.float32)
    for k, ix in enumerate(idx_np):
        if 0 <= ix < L:
            sl_out = [slice(None)] * 3
            sl_in = [slice(None)] * 3
            sl_out[dim] = k
            sl_in[dim] = int(ix)
            ref_y[tuple(sl_out)] = x_np[tuple(sl_in)]
            ref_dx[tuple(sl_in)] += dy_np[tuple(sl_out)]

    with jt.flag_scope(use_cuda=1):
        x = _to_jt_dtype(x_np, dtype_str)
        idx = jt.array(idx_np)
        dy = _to_jt_dtype(dy_np, dtype_str)
        jt.sync_all(True)
        with forbid_backend_fallbacks():
            y = x.reindex(out_shape, exprs, overflow_value=-3.5, extras=[idx])
            dx = jt.grad((y * dy).sum(), x)
            jt.sync_all(True)
        atol = 1e-5 if dtype_str == "float32" else 3e-2
        np.testing.assert_allclose(y.float32().numpy(), ref_y, rtol=atol, atol=atol)
        np.testing.assert_allclose(dx.float32().numpy(), ref_dx, rtol=atol, atol=atol)


@pytest.mark.parametrize("shape,coords", [
    ((3, 5), ([2, 0, 2, 1, 1, 0, -1, 3], [1, 4, 1, -1, 5, 0, 1, 0])),
    ((2, 3, 4), ([[1, 0, 1], [1, 1, 0]], [[2, 1, 2], [-1, 3, 0]],
                 [[0, 2, 0], [1, 1, 1 << 34]])),
])
def test_acl_reindex_var_coordinate_order_and_gradient(shape, coords):
    _require_acl()
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    indices = [np.array(c, dtype=np.int32 if i % 2 else np.int64)
               for i, c in enumerate(coords)]
    valid = np.logical_and.reduce([(c >= 0) & (c < length)
                                   for c, length in zip(indices, shape)])
    locations = tuple(c[valid] for c in indices)
    expected = np.full(valid.shape, -3.5, dtype=np.float32)
    expected[valid] = values[locations]
    # Repeated locations accumulate different weights. Invalid coordinates
    # can alias valid flat offsets, but must never contribute a gradient.
    weights = np.arange(1, valid.size + 1, dtype=np.float32).reshape(valid.shape)
    grad = np.zeros_like(values)
    np.add.at(grad, locations, weights[valid])
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(values)
        # Transpose back on device to exercise non-contiguous coordinates.
        ids = [jt.array(c.T.copy(), dtype=str(c.dtype)).transpose(1, 0)
               if c.ndim == 2 else jt.array(c, dtype=str(c.dtype)) for c in indices]
        y = x.reindex_var(ids, overflow_value=-3.5)
        dx = jt.grad((y * jt.array(weights)).sum(), x)
        jt.sync_all(True)
        np.testing.assert_array_equal(y.numpy(), expected)
        np.testing.assert_array_equal(dx.numpy(), grad)


def test_acl_reindex_var_empty_coordinates_zero_gradient():
    _require_acl()
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4))
        ids = [jt.empty((0,), dtype="int64") for _ in range(2)]
        y = x.reindex_var(ids)
        dx = jt.grad(y.sum(), x)
        jt.sync_all(True)
        assert tuple(y.shape) == (0,)
        np.testing.assert_array_equal(dx.numpy(), np.zeros((3, 4), dtype=np.float32))


def test_acl_reindex_nd_index_select_and_const_coord_extra():
    """Tests ND embedding-style gather and sparse/coo-style @e0(1, i0)."""
    _require_acl()
    rng = np.random.RandomState(23)
    x_np = rng.randn(10, 12).astype(np.float32)
    idx2d_np = rng.randint(-1, 11, size=(4, 5)).astype(np.int64)
    coo_idx_np = rng.randint(-1, 11, size=(2, 9)).astype(np.int32)

    ref_y1 = np.full((4, 5, 12), 2.0, dtype=np.float32)
    ref_dx = np.zeros_like(x_np)
    for i in range(4):
        for j in range(5):
            ix = int(idx2d_np[i, j])
            if 0 <= ix < 10:
                ref_y1[i, j] = x_np[ix]
                ref_dx[ix] += 1.0
    ref_y2 = np.full((9, 12), -1.0, dtype=np.float32)
    for i in range(9):
        ix = int(coo_idx_np[1, i])
        if 0 <= ix < 10:
            ref_y2[i] = x_np[ix]
            ref_dx[ix] += 1.0

    with jt.flag_scope(use_cuda=1):
        x = jt.array(x_np)
        idx2d = jt.array(idx2d_np)
        coo_idx = jt.array(coo_idx_np)
        jt.sync_all(True)
        with forbid_backend_fallbacks():
            y1 = x.reindex([4, 5, 12], ["@e0(i0, i1)", "i2"], overflow_value=2.0, extras=[idx2d])
            y2 = x.reindex([9, 12], ["@e0(1, i0)", "i1"], overflow_value=-1.0, extras=[coo_idx])
            dx = jt.grad(y1.sum() + y2.sum(), x)
            jt.sync_all(True)
        np.testing.assert_allclose(y1.numpy(), ref_y1, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(y2.numpy(), ref_y2, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dx.numpy(), ref_dx, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype_str", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_acl_reindex_same_rank_gather_and_backward_with_oob(dtype_str, dim):
    _require_acl()
    rng = np.random.RandomState(200 + dim)
    shape = [4, 6, 5]
    x_np = _quantize_ref(rng.randn(*shape).astype(np.float32), dtype_str)
    out_shape = list(shape)
    out_shape[dim] = 7
    L = shape[dim]
    idx_np = rng.randint(-1, L + 2, size=out_shape).astype(np.int64)
    dy_np = _quantize_ref(rng.randn(*out_shape).astype(np.float32), dtype_str)
    exprs = [f"i{k}" if k != dim else "@e0(i0,i1,i2)" for k in range(3)]

    ref_y = np.full(out_shape, 4.25, dtype=np.float32)
    ref_dx = np.zeros(shape, dtype=np.float32)
    for i0 in range(out_shape[0]):
        for i1 in range(out_shape[1]):
            for i2 in range(out_shape[2]):
                ix = int(idx_np[i0, i1, i2])
                if 0 <= ix < L:
                    coord = [i0, i1, i2]
                    coord[dim] = ix
                    ref_y[i0, i1, i2] = x_np[tuple(coord)]
                    ref_dx[tuple(coord)] += dy_np[i0, i1, i2]

    with jt.flag_scope(use_cuda=1):
        x = _to_jt_dtype(x_np, dtype_str)
        idx = jt.array(idx_np)
        dy = _to_jt_dtype(dy_np, dtype_str)
        jt.sync_all(True)
        with forbid_backend_fallbacks():
            y = x.reindex(out_shape, exprs, overflow_value=4.25, extras=[idx])
            dx = jt.grad((y * dy).sum(), x)
            jt.sync_all(True)
        atol = 1e-5 if dtype_str == "float32" else 3e-2
        np.testing.assert_allclose(y.float32().numpy(), ref_y, rtol=atol, atol=atol)
        np.testing.assert_allclose(dx.float32().numpy(), ref_dx, rtol=atol, atol=atol)


@pytest.mark.parametrize("op_name", ["add", "multiply", "maximum", "minimum"])
@pytest.mark.parametrize("dtype_str", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("pattern", ["g1_dim0", "g1_dim1", "g1_dim2", "g2_dim0", "g2_dim1"])
def test_acl_reindex_reduce_scatter_modes_with_oob(op_name, dtype_str, pattern):
    _require_acl()
    rng = np.random.RandomState(300)
    x_shape = [4, 5, 6]
    dim = int(pattern[-1])
    L = x_shape[dim]

    if pattern.startswith("g1"):
        y_shape = list(x_shape)
        y_shape[dim] = 9
        idx_np = rng.randint(-1, L + 1, size=y_shape).astype(np.int32)
        exprs = [f"i{k}" if k != dim else "@e0(i0,i1,i2)" for k in range(3)]
    else:
        y_shape = list(x_shape)
        y_shape[dim] = 9
        idx_np = np.array([-1, 0, 1, 2, 3, L - 1, 1, L, 0], dtype=np.int32)
        exprs = [f"i{k}" if k != dim else f"@e0(i{dim})" for k in range(3)]

    y_np = _quantize_ref((rng.randn(*y_shape) * 0.5 + 1.2).astype(np.float32), dtype_str)

    init_val = {"add": 0.0, "multiply": 1.0, "maximum": -np.inf, "minimum": np.inf}[op_name]
    ref = np.full(x_shape, init_val, dtype=np.float32)
    for i0 in range(y_shape[0]):
        for i1 in range(y_shape[1]):
            for i2 in range(y_shape[2]):
                ix = int(idx_np[i0, i1, i2]) if pattern.startswith("g1") else int(idx_np[[i0, i1, i2][dim]])
                if 0 <= ix < L:
                    coord = [i0, i1, i2]
                    coord[dim] = ix
                    val = y_np[i0, i1, i2]
                    cur = ref[tuple(coord)]
                    if op_name == "add":
                        ref[tuple(coord)] = cur + val
                    elif op_name == "multiply":
                        ref[tuple(coord)] = cur * val
                    elif op_name == "maximum":
                        ref[tuple(coord)] = max(cur, val)
                    else:
                        ref[tuple(coord)] = min(cur, val)

    with jt.flag_scope(use_cuda=1):
        y = _to_jt_dtype(y_np, dtype_str)
        idx = jt.array(idx_np)
        jt.sync_all(True)
        with forbid_backend_fallbacks():
            out = y.reindex_reduce(op_name, x_shape, exprs, extras=[idx])
            jt.sync_all(True)
        got = out.float32().numpy()
    atol = 1e-4 if dtype_str == "float32" else 5e-2
    np.testing.assert_allclose(got, ref, rtol=atol, atol=atol)


def test_acl_reindex_reduce_affine_reduction_and_backward():
    """Affine ReindexReduceOp with unreferenced axes (permute + pad + flip + reduce)."""
    _require_acl()
    rng = np.random.RandomState(77)
    y_np = rng.randn(3, 6, 5).astype(np.float32)

    def ref_reduce(arr, mode):
        init_val = {"add": 0.0, "multiply": 1.0, "maximum": -np.inf, "minimum": np.inf}[mode]
        out = np.full((7, 8), init_val, dtype=np.float32)
        for i0 in range(3):
            for i1 in range(6):
                for i2 in range(5):
                    x0 = i2 + 1
                    x1 = 5 - i1
                    if 0 <= x0 < 7 and 0 <= x1 < 8:
                        v = arr[i0, i1, i2]
                        if mode == "add":
                            out[x0, x1] += v
                        elif mode == "multiply":
                            out[x0, x1] *= v
                        elif mode == "maximum":
                            out[x0, x1] = max(out[x0, x1], v)
                        else:
                            out[x0, x1] = min(out[x0, x1], v)
        return out

    y_mul_np = y_np * 0.2 + 1.0
    refs = (
        ref_reduce(y_np, "add"),
        ref_reduce(y_np, "maximum"),
        ref_reduce(y_np, "minimum"),
        ref_reduce(y_mul_np, "multiply"),
    )

    with jt.flag_scope(use_cuda=1):
        y = jt.array(y_np)
        jt.sync_all(True)
        with forbid_backend_fallbacks():
            out_add = y.reindex_reduce("add", [7, 8], ["i2+1", "5-i1"])
            out_max = y.reindex_reduce("maximum", [7, 8], ["i2+1", "5-i1"])
            out_min = y.reindex_reduce("minimum", [7, 8], ["i2+1", "5-i1"])
            out_mul = (y * 0.2 + 1.0).reindex_reduce("multiply", [7, 8], ["i2+1", "5-i1"])
            jt.sync_all(True)
        gots = (out_add.numpy(), out_max.numpy(), out_min.numpy(), out_mul.numpy())
    for r, g in zip(refs, gots):
        np.testing.assert_allclose(g, r, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("op_name", ["maximum", "minimum"])
@pytest.mark.parametrize("pattern", ["g1_dim1", "g2_dim0"])
def test_acl_reindex_reduce_scatter_maxmin_int32(op_name, pattern):
    """Covers native Ascend C int32 scatter max/min kernels (G1 and G2) with OOB."""
    _require_acl()
    rng = np.random.RandomState(404)
    x_shape = [4, 5, 6]
    dim = int(pattern[-1])
    L = x_shape[dim]
    y_shape = list(x_shape)
    y_shape[dim] = 9
    if pattern.startswith("g1"):
        idx_np = rng.randint(-1, L + 1, size=y_shape).astype(np.int32)
        exprs = [f"i{k}" if k != dim else "@e0(i0,i1,i2)" for k in range(3)]
    else:
        idx_np = np.array([-1, 0, 1, 2, 3, L - 1, 1, L, 0], dtype=np.int32)
        exprs = [f"i{k}" if k != dim else f"@e0(i{dim})" for k in range(3)]
    y_np = rng.randint(-50, 50, size=y_shape).astype(np.int32)
    init_val = np.iinfo(np.int32).min if op_name == "maximum" else np.iinfo(np.int32).max
    ref = np.full(x_shape, init_val, dtype=np.int32)
    for i0 in range(y_shape[0]):
        for i1 in range(y_shape[1]):
            for i2 in range(y_shape[2]):
                ix = int(idx_np[i0, i1, i2]) if pattern.startswith("g1") else int(idx_np[[i0, i1, i2][dim]])
                if 0 <= ix < L:
                    coord = [i0, i1, i2]
                    coord[dim] = ix
                    val = int(y_np[i0, i1, i2])
                    cur = int(ref[tuple(coord)])
                    ref[tuple(coord)] = max(cur, val) if op_name == "maximum" else min(cur, val)

    with jt.flag_scope(use_cuda=1):
        y = jt.array(y_np)
        idx = jt.array(idx_np)
        jt.sync_all(True)
        with forbid_backend_fallbacks():
            out = y.reindex_reduce(op_name, x_shape, exprs, extras=[idx])
            jt.sync_all(True)
        np.testing.assert_array_equal(out.numpy(), ref)


def test_acl_reindex_unsupported_pattern_falls_back_cleanly():
    """Complex symbolic patterns (im2col i1+i2, overflow_conditions) still work via fallback."""
    _require_acl()
    from _helpers.child_process import run_python_child

    code = """
import numpy as np
import jittor as jt
rng = np.random.RandomState(55)
x_np = rng.randn(2, 8).astype(np.float32)
ref_win = np.stack([x_np[:, i:i + 3] for i in range(6)], axis=1)
ref_tri = x_np.copy()
ref_tri[:, :2] = -9.0
with jt.flag_scope(use_cuda=1), jt.runtime.scope(backend_fallback="allow"):
    x = jt.array(x_np)
    win = x.reindex([2, 6, 3], ["i0", "i1+i2"])
    tri = x.reindex([2, 8], ["i0", "i1"], overflow_conditions=["i1 < 2"], overflow_value=-9.0)
    jt.sync_all(True)
    np.testing.assert_allclose(win.numpy(), ref_win, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tri.numpy(), ref_tri, rtol=1e-5, atol=1e-5)
print("FALLBACK_OK")
"""
    proc = run_python_child(["-c", code], check=True)
    assert "FALLBACK_OK" in proc.stdout
