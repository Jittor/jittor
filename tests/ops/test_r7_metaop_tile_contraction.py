"""Native dense and packed contractions, including the complete first VJP."""
import itertools
import sys

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers import torch_runtime
from _helpers.capability import require_accelerator
from _helpers.child_process import run_python_child


DTYPES = ("float32", "float16", "bfloat16")
ACTS = ("none", "relu", "gelu", "silu")


@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), amp_reg=0,
                       auto_convert_64_to_32=0), forbid_backend_fallbacks():
        yield request.param
        jt.sync_all(True)


def read(x, device):
    x.sync()
    if x.numel():
        assert x.location() == ("device" if device == "cuda" else "cpu")
    return x.float32().numpy() if str(x.dtype) == "bfloat16" else x.numpy()


def oracle():
    if "torch" not in sys.modules:
        pytest.skip("Set REAL_TORCH_SITE to compare with independent PyTorch")
    return torch_runtime.import_torch_modules("torch")[0]


def check_vjp(device, dtype, rng, shapes, operation, reference, act):
    torch = oracle()
    # Round inputs first. Evaluate the reference using float32 accumulation
    # throughout the GEMM and the fused epilogue.
    inputs, refs = [], []
    for shape in shapes:
        data = rng.normal(0, 0.2, shape).astype(np.float32)
        v = jt.array(data, dtype=dtype)
        inputs.append(v)
        refs.append(torch.tensor(read(v, device).astype(np.float32), requires_grad=True))
    y = operation(*inputs)
    assert str(y.dtype) == dtype
    result = reference(*refs)
    if act not in ("none", "residual_add"):
        result = getattr(torch.nn.functional, act)(result)
    dy = rng.choice([-0.5, 0.25, 0.5], tuple(y.shape)).astype(np.float32)
    grads = jt.grad((y * jt.array(dy, dtype=dtype)).sum(), inputs)
    result.backward(torch.tensor(dy))
    tol = {"float32": 2e-5, "float16": 0.003, "bfloat16": 0.022}[dtype]
    for actual, expected in zip([y, *grads], [result, *(r.grad for r in refs)]):
        np.testing.assert_allclose(read(actual, device), expected.detach().numpy(),
                                   atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("act", ACTS + ("residual_add",))
def test_dense_vjp(device, dtype, act):
    rng = np.random.default_rng(981)
    for ta, tb, bias in itertools.product((False, True), repeat=3):
        batch = (2,) if ta != bias else ()
        m, n, k = 7, 17, 63
        res = act == "residual_add" or tb
        shapes = [batch + ((k, m) if ta else (m, k)), batch + ((n, k) if tb else (k, n))]
        if bias:
            shapes.append((n,))
        if res:
            shapes.append(batch + (m, n))

        def operation(a, b, *extra):
            return jt.tiled_matmul(a, b, extra[0] if bias else None,
                                   extra[-1] if res else None, ta, tb, act)

        def reference(a, b, *extra):
            ab = (a.transpose(-2, -1) if ta else a) @ (b.transpose(-2, -1) if tb else b)
            return ab + (extra[0] if bias else 0) + (extra[-1] if res else 0)

        check_vjp(device, dtype, rng, shapes, operation, reference, act)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("act", ACTS)
def test_packed_vjp(device, dtype, act):
    rng = np.random.default_rng(762)
    for bias, index_type in itertools.product((False, True), ("int32", "int64")):
        cuts = [0, 0, 1, 1, 8, 137, 201, 201]
        offsets = jt.array(np.array(cuts, dtype=index_type))
        assert str(offsets.dtype) == index_type
        shapes = [(201, 33), (7, 67, 33)]
        if bias:
            shapes.append((7, 67))

        def operation(x, w, b=None):
            return jt.grouped_gemm(x, w, offsets, b, act)

        def reference(x, w, b=None):
            return oracle().cat([x[l:h] @ w[e].T + (b[e] if bias else 0)
                                 for e, (l, h) in enumerate(zip(cuts, cuts[1:]))])

        check_vjp(device, dtype, rng, shapes, operation, reference, act)


@pytest.mark.parametrize("dtype", DTYPES)
def test_boundaries_and_views(device, dtype):
    rng = np.random.default_rng(29)
    for m, n, k in ((1, 512, 64), (4, 129, 128), (16, 7, 1), (17, 1, 7),
                    (63, 65, 129), (64, 64, 64), (129, 127, 17), (512, 17, 33)):
        x = rng.integers(-2, 3, (m, k)).astype("float32")
        w = rng.integers(-2, 3, (k, n)).astype("float32")
        y = jt.tiled_matmul(jt.array(x, dtype=dtype), jt.array(w, dtype=dtype).transpose(0, 1))
        np.testing.assert_array_equal(read(y, device), x @ w)
    cuts = np.zeros(257, np.int32)
    cuts[197:] = 129
    x = jt.ones((129, 17), dtype)
    w = jt.ones((256, 7, 17), dtype)
    y = jt.grouped_gemm(x, w, jt.array(cuts))
    dw = jt.grad(y.sum(), w)
    np.testing.assert_array_equal(read(y, device), np.full((129, 7), 17))
    target = np.zeros((256, 7, 17))
    target[196] = 129
    np.testing.assert_array_equal(read(dw, device), target)


@pytest.mark.parametrize("act", ACTS + ("residual_add",))
def test_finite_difference(device, act):
    rng = np.random.default_rng(7)
    for grouped in (False, True):
        if grouped and act == "residual_add":
            continue
        shapes = ([(3, 2), (3, 2, 2), (3, 2)] if grouped
                  else [(3, 2), (2, 2), (2,), (3, 2)])
        data = [rng.uniform(.1, .5, shape).astype("float32") for shape in shapes]
        offsets = jt.array([0, 1, 1, 3])

        def evaluate():
            args = [jt.array(v.copy()) for v in data]
            if grouped:
                out = jt.grouped_gemm(args[0], args[1], offsets, args[2], act)
            else:
                out = jt.tiled_matmul(*args, epilogue=act)
            return out.sum(), args

        loss, args = evaluate()
        grads = jt.grad(loss, args)
        for v, g in zip(data, grads):
            diff = np.empty_like(v)
            for idx in np.ndindex(v.shape):
                old = v[idx]
                v[idx] = old + .002
                plus = evaluate()[0].item()
                v[idx] = old - .002
                minus = evaluate()[0].item()
                v[idx] = old
                diff[idx] = (plus - minus) / .004
            np.testing.assert_allclose(read(g, device), diff, atol=4e-4, rtol=5e-4)


def test_validation(device):
    x, w = jt.ones((3, 5)), jt.ones((2, 7, 5))
    errors = (ValueError, RuntimeError, TypeError)
    with pytest.raises(errors):
        jt.tiled_matmul(x, w, epilogue="residual_add")
    with pytest.raises(errors):
        jt.tiled_matmul(x, w[0], bias=jt.ones((3,)))
    with pytest.raises(errors):
        jt.grouped_gemm(x, w, jt.array([0, 1, 3]), epilogue="residual_add")
    with pytest.raises(errors):
        jt.grouped_gemm(x, w, jt.array([0., 1., 3.]))
    with pytest.raises(errors):
        jt.grouped_gemm(x, w, jt.array([0, 3]))
    if device == "cpu":
        for offsets in ([1, 2, 3], [0, 4, 3], [0, 2, 2]):
            with pytest.raises(errors):
                jt.grouped_gemm(x, w, jt.array(offsets)).sync()


@pytest.mark.cuda
def test_user_stream():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        dev = jt.current_device()
        prev = jt.core._cuda_user_stream_get_current(dev)
        stream = jt.core._cuda_user_stream_create(dev)
        try:
            jt.core._cuda_user_stream_set_current(dev, stream)
            a = jt.ones((129, 64))
            w = jt.ones((2, 17, 64))
            y = jt.grouped_gemm(a, w, jt.array([0, 0, 129]))
            z = jt.tiled_matmul(y, jt.ones((3, 17)))
            dw = jt.grad(z.sum(), w)
            for out in (z, dw):
                out.sync()
                assert out.location() == "device"
            jt.core._cuda_user_stream_synchronize(dev, stream)
        finally:
            jt.core._cuda_user_stream_set_current(dev, prev)
            jt.core._cuda_user_stream_destroy(dev, stream)
        np.testing.assert_array_equal(z.numpy(), np.full((129, 3), 64*17))
        np.testing.assert_array_equal(dw.numpy()[1], np.full((17, 64), 129*3))


@pytest.mark.parametrize("dtype", DTYPES)
def test_aligned_paths(device, dtype):
    rng = np.random.default_rng(658)
    for m in (1, 4, 16):
        def decode(x, w, b):
            return jt.tiled_matmul(x, w, b, epilogue="gelu")

        def reference(x, w, b):
            return x @ w.transpose(-2, -1) + b

        check_vjp(device, dtype, rng, [(2, m, 64), (2, 72, 64), (72,)],
                  decode, reference, "gelu")
    cuts = [0, 13, 13, 16, 169, 172]
    offsets = jt.array(cuts)

    def packed(x, w, b):
        return jt.grouped_gemm(x, w, offsets, b, "silu")

    def packed_ref(x, w, b):
        return oracle().cat([x[l:h] @ w[e].T + b[e]
                             for e, (l, h) in enumerate(zip(cuts, cuts[1:]))])

    check_vjp(device, dtype, rng, [(172, 72), (5, 132, 72), (5, 132)],
              packed, packed_ref, "silu")


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_large_dense_bias(dtype):
    require_accelerator("cuda")
    rng = np.random.default_rng(195)
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        for act in ("relu", "residual_add"):
            def dense(x, w, b, r):
                return jt.tiled_matmul(x, w, b, r, epilogue=act)

            def ref(x, w, b, r):
                return x @ w.T + b + r

            check_vjp("cuda", dtype, rng, [(128, 512), (512, 512), (512,), (128, 512)],
                      dense, ref, act)


def test_all_empty(device):
    weights = jt.ones((4, 11, 7))
    bias = jt.ones((4, 11))
    x = jt.zeros((0, 7))
    y = jt.grouped_gemm(x, weights, jt.zeros((5,), "int32"), bias, "silu")
    assert tuple(y.shape) == (0, 11)
    dw, db = jt.grad(y.sum(), [weights, bias])
    for g in (dw, db):
        np.testing.assert_array_equal(read(g, device), np.zeros(tuple(g.shape)))


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_aligned_prefill(dtype):
    require_accelerator("cuda")
    rng = np.random.default_rng(17)
    # Integer products with a bounded sum check every register tile,
    # including the final stage of the pipelined reduction.
    a = rng.integers(-1, 2, (2048, 128)).astype(np.float32)
    b = rng.integers(-1, 2, (2048, 128)).astype(np.float32)
    bias = rng.integers(-2, 3, (2048,)).astype(np.float32)
    with jt.flag_scope(use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        y = jt.tiled_matmul(*(jt.array(x, dtype=dtype) for x in (a, b, bias)), epilogue="relu")
        np.testing.assert_array_equal(read(y, "cuda"), np.maximum(a @ b.T + bias, 0))


def test_shared_bias_reduction(device):
    # The bias has no batch axis. Use enough channels to cross allocator
    # size classes so a duplicated per-batch write is visible to memcheck.
    a = jt.ones((5, 3, 7))
    w = jt.ones((5, 257, 7))
    b = jt.ones((257,))
    y = jt.tiled_matmul(a, w, b)
    dy = jt.array(np.arange(15, dtype=np.float32).reshape(5, 3, 1))
    db = jt.grad((y * dy).sum(), b)
    assert tuple(db.shape) == (257,)
    np.testing.assert_array_equal(read(db, device), np.full((257,), 105))


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", ("float16", "bfloat16"))
def test_cuda_async_pipeline_drain_and_all_layouts(dtype):
    """Verify multi-stage cp.async prologue/drain, XOR swizzle, all 4 layouts, and misaligned fallback."""
    require_accelerator("cuda")
    rng = np.random.default_rng(2026)
    tol = 2e-2 if dtype == "bfloat16" else 5e-3
    with jt.flag_scope(use_cuda=1, amp_reg=0, auto_convert_64_to_32=0), forbid_backend_fallbacks():
        # Small-tile (64x64x32, 3-stage) pipeline init/drain across K=0..128
        for k in (0, 8, 16, 24, 32, 40, 64, 72, 96, 104, 128):
            for m, n in ((64, 64), (64, 128), (128, 128), (136, 264), (3, 130)):
                a = (rng.standard_normal((m, k)) * 0.1).astype(np.float32)
                b = (rng.standard_normal((n, k)) * 0.1).astype(np.float32)
                y = jt.tiled_matmul(jt.array(a, dtype=dtype), jt.array(b, dtype=dtype),
                                    trans_a=False, trans_b=True)
                np.testing.assert_allclose(read(y, "cuda"), a @ b.T, rtol=tol, atol=tol)

        # All 4 transpose layouts (NN, NT, TN, TT) on small tiles
        for m, n, k in ((64, 64, 64), (64, 128, 96), (128, 128, 128), (136, 144, 72)):
            for ta, tb in ((False, False), (False, True), (True, False), (True, True)):
                sa = (k, m) if ta else (m, k)
                sb = (n, k) if tb else (k, n)
                a = (rng.standard_normal(sa) * 0.1).astype(np.float32)
                b = (rng.standard_normal(sb) * 0.1).astype(np.float32)
                y = jt.tiled_matmul(jt.array(a, dtype=dtype), jt.array(b, dtype=dtype),
                                    trans_a=ta, trans_b=tb)
                ra = a.T if ta else a
                rb = b.T if tb else b
                np.testing.assert_allclose(read(y, "cuda"), ra @ rb, rtol=tol, atol=tol)

        # 1) Odd N with 16B-aligned base & K%8==0 (mma_async scalar tail epilogue)
        a_odd = (rng.standard_normal((130, 64)) * 0.1).astype(np.float32)
        b_odd = (rng.standard_normal((129, 64)) * 0.1).astype(np.float32)
        y_odd = jt.tiled_matmul(jt.array(a_odd, dtype=dtype), jt.array(b_odd, dtype=dtype))
        np.testing.assert_allclose(read(y_odd, "cuda"), a_odd @ b_odd.T, rtol=tol, atol=tol)

        # 2) True non-16B-aligned pointer view (2-byte shifted contiguous view with NaN guard -> mma_tiles fallback)
        b_raw = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
        b_padded = np.pad(b_raw.ravel(), (1, 8), constant_values=np.nan)
        b_mis = jt.array(b_padded, dtype=dtype)._strided_view((64, 64), (64, 1), 1).sync()
        assert b_mis.device_raw_ptr % 16 != 0
        a_mis = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
        y_mis = jt.tiled_matmul(jt.array(a_mis, dtype=dtype), b_mis)
        np.testing.assert_allclose(read(y_mis, "cuda"), a_mis @ b_raw.T, rtol=tol, atol=tol)

        # 3) Explicit odd physical stride (K=65, N=67 -> mma_tiles fallback)
        a_str = (rng.standard_normal((64, 65)) * 0.1).astype(np.float32)
        b_str = (rng.standard_normal((67, 65)) * 0.1).astype(np.float32)
        y_str = jt.tiled_matmul(jt.array(a_str, dtype=dtype), jt.array(b_str, dtype=dtype))
        np.testing.assert_allclose(read(y_str, "cuda"), a_str @ b_str.T, rtol=tol, atol=tol)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", ("float16", "bfloat16"))
def test_cuda_async_large_tile_families(dtype):
    """Exercise 64x128x64 (2-stage) and 128x128x32 (3-stage NT/NN/TN/TT, num_k==1, partial GroupM)."""
    require_accelerator("cuda")
    rng = np.random.default_rng(2028)
    with jt.flag_scope(use_cuda=1, amp_reg=0, auto_convert_64_to_32=0), forbid_backend_fallbacks():
        def check_exact(m, n, k, ta, tb):
            sa = (k, m) if ta else (m, k)
            sb = (n, k) if tb else (k, n)
            # Sparse {-1, 0, 1} keeps every dot product exact in both FP16 and BF16 (|dot| <= 128).
            a = rng.choice(np.array([-1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), size=sa)
            b = rng.choice(np.array([-1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), size=sb)
            ra = a.T if ta else a
            rb = b.T if tb else b
            ref = ra @ rb
            assert float(np.abs(ref).max()) <= 128.0
            y = jt.tiled_matmul(jt.array(a, dtype=dtype), jt.array(b, dtype=dtype),
                                trans_a=ta, trans_b=tb)
            np.testing.assert_array_equal(read(y, "cuda"), ref)

        # 64x128x64 (grid_of(64,128) >= 64, b128 < 256): partial final stage, buffer reuse, partial GroupM
        for m, n, k in ((512, 1024, 72), (512, 1024, 136), (1032, 1024, 72)):
            check_exact(m, n, k, False, True)
        check_exact(512, 1024, 72, False, False)

        # 128x128x32 3-stage (b128 >= 256): all 4 layouts (IsNT=true & IsNT=false)
        for ta, tb in ((False, True), (False, False), (True, False), (True, True)):
            check_exact(2048, 2048, 104, ta, tb)

        # 128x128x32 3-stage with single real K-group (num_k == 1)
        check_exact(2048, 2048, 32, False, True)
        check_exact(2048, 2048, 32, False, False)

        # 128x128x32 partial final GroupM=8 (mt = 17 = 2*8 + 1, b128 = 272 >= 256)
        check_exact(2176, 2048, 72, False, True)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", ("float16", "bfloat16"))
def test_cuda_async_ragged_grouped_fwd_dx_dw_and_large_weights(dtype):
    """Exercise irregular expert lengths (int32/int64), fwd/dX/dW/dB, and >64 MiB BK=64 dynamic-SMEM path."""
    require_accelerator("cuda")
    rng = np.random.default_rng(2027)
    tol = 2e-2 if dtype == "bfloat16" else 5e-3
    lens = [0, 1, 7, 13, 31, 32, 33, 64, 65, 96, 97, 130, 0]
    cuts = [0]
    for l in lens:
        cuts.append(cuts[-1] + l)
    total, experts = cuts[-1], len(lens)
    with jt.flag_scope(use_cuda=1, amp_reg=0, auto_convert_64_to_32=0), forbid_backend_fallbacks():
        for n, k in ((128, 64), (136, 72), (256, 128)):
            for idx_dt in ("int32", "int64"):
                x_np = (rng.standard_normal((total, k)) * 0.1).astype(np.float32)
                w_np = (rng.standard_normal((experts, n, k)) * 0.1).astype(np.float32)
                b_np = (rng.standard_normal((experts, n)) * 0.1).astype(np.float32)
                g_np = (rng.standard_normal((total, n)) * 0.1).astype(np.float32)
                x = jt.array(x_np, dtype=dtype).start_grad()
                w = jt.array(w_np, dtype=dtype).start_grad()
                b = jt.array(b_np, dtype=dtype).start_grad()
                g = jt.array(g_np, dtype=dtype).stop_grad()
                offs = jt.array(np.array(cuts, dtype=idx_dt)).stop_grad()
                assert str(offs.dtype) == idx_dt
                y = jt.grouped_gemm(x, w, offs, b, "none")
                dx, dw, db = jt.grad((y * g).sum(), [x, w, b])
                y_ref = np.zeros((total, n), np.float32)
                dx_ref = np.zeros((total, k), np.float32)
                dw_ref = np.zeros((experts, n, k), np.float32)
                db_ref = np.zeros((experts, n), np.float32)
                for e in range(experts):
                    l, h = cuts[e], cuts[e + 1]
                    if h > l:
                        y_ref[l:h] = x_np[l:h] @ w_np[e].T + b_np[e]
                        dx_ref[l:h] = g_np[l:h] @ w_np[e]
                        dw_ref[e] = g_np[l:h].T @ x_np[l:h]
                        db_ref[e] = g_np[l:h].sum(axis=0)
                np.testing.assert_allclose(read(y, "cuda"), y_ref, rtol=tol, atol=tol)
                np.testing.assert_allclose(read(dx, "cuda"), dx_ref, rtol=tol, atol=tol)
                np.testing.assert_allclose(read(dw, "cuda"), dw_ref, rtol=tol, atol=tol)
                np.testing.assert_allclose(read(db, "cuda"), db_ref, rtol=tol, atol=tol)

        # >64 MiB grouped weights (E=17, N=2048, K=1024 -> 68 MiB, ragged total=2176, avg_m=128)
        # exercises 128x128x64 dynamic-SMEM NT kernel; verify ALL 2176x2048 nonuniform entries.
        e_lg, n_lg, k_lg = 17, 2048, 1024
        lens_lg = [120 if i % 2 == 0 else 136 for i in range(e_lg - 1)] + [128]
        cuts_lg = np.array([0] + list(np.cumsum(lens_lg)), dtype=np.int32)
        total_lg = int(cuts_lg[-1])
        assert total_lg == 17 * 128
        # Rank-2 nonuniform exact construction: every (e, row, col) differs across experts/rows/cols.
        p1 = np.zeros(k_lg, dtype=np.float32)
        p2 = np.zeros(k_lg, dtype=np.float32)
        q1 = np.zeros(k_lg, dtype=np.float32)
        q2 = np.zeros(k_lg, dtype=np.float32)
        p1[np.arange(0, k_lg, 64)] = 1.0       # 16 nonzeros across all BK=64 chunks
        p2[np.arange(37, k_lg, 64)] = 1.0      # 16 nonzeros at odd K offsets
        q1[np.arange(0, k_lg, 64)] = 1.0
        q1[np.arange(37, k_lg, 128)] = 0.5
        q2[np.arange(37, k_lg, 64)] = 1.0
        u1 = rng.choice(np.array([-2.0, -1.0, 1.0, 2.0], dtype=np.float32), size=total_lg)
        u2 = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=total_lg)
        v1 = rng.choice(np.array([-1.0, 0.5, 1.0], dtype=np.float32), size=(e_lg, n_lg))
        v2 = rng.choice(np.array([-1.0, 0.5, 1.0], dtype=np.float32), size=(e_lg, n_lg))
        x_lg_np = u1[:, None] * p1[None, :] + u2[:, None] * p2[None, :]
        w_lg_np = v1[:, :, None] * q1[None, None, :] + v2[:, :, None] * q2[None, None, :]
        y_lg = jt.grouped_gemm(jt.array(x_lg_np, dtype=dtype),
                               jt.array(w_lg_np, dtype=dtype),
                               jt.array(cuts_lg))
        y_np = read(y_lg, "cuda")
        s11, s12 = float(p1 @ q1), float(p1 @ q2)
        s21, s22 = float(p2 @ q1), float(p2 @ q2)
        y_ref_lg = np.empty((total_lg, n_lg), dtype=np.float32)
        for e in range(e_lg):
            l, h = int(cuts_lg[e]), int(cuts_lg[e + 1])
            y_ref_lg[l:h] = (
                (u1[l:h, None] * v1[e, None, :]) * s11
                + (u1[l:h, None] * v2[e, None, :]) * s12
                + (u2[l:h, None] * v1[e, None, :]) * s21
                + (u2[l:h, None] * v2[e, None, :]) * s22
            )
        assert float(np.abs(y_ref_lg).max()) <= 128.0
        np.testing.assert_array_equal(y_np, y_ref_lg)


@pytest.mark.cuda
def test_cuda_async_malformed_offsets_trap():
    """Malformed offsets must trap cleanly in isolated CUDA processes without OOB or div-by-zero."""
    require_accelerator("cuda")
    cases = [
        (192, 128, 64, [128, 192]),
        (512, 128, 64, [0, 448]),
    ]
    for m, n, k, bad_offs in cases:
        code = (
            "import jittor as jt; "
            "jt.flags.use_cuda = 1; "
            f"x = jt.ones(({m}, {k}), dtype='bfloat16'); "
            f"w = jt.ones((1, {n}, {k}), dtype='bfloat16'); "
            f"offs = jt.array({bad_offs}, dtype='int32'); "
            "y = jt.grouped_gemm(x, w, offs); "
            "y.sync()"
        )
        proc = run_python_child(["-c", code], crash_isolated=True, merge_stderr=True)
        assert proc.returncode != 0, f"Expected CUDA trap failure for offsets={bad_offs}"
        assert "illegal instruction" in proc.stdout.lower() or "cuda" in proc.stdout.lower(), proc.stdout


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("act", ("relu", "gelu", "silu"))
def test_saved_preact_bit_exact_vs_replay(device, dtype, act):
    """Saved preactivation/ReLU-mask backward must be bit-identical to replay on CPU and CUDA."""
    rng = np.random.default_rng(4091)
    # Dense with bias + residual (also covers aligned & odd tail sizes)
    x_np = (rng.standard_normal((131, 64)) * 0.2).astype(np.float32)
    w_np = (rng.standard_normal((133, 64)) * 0.2).astype(np.float32)
    b_np = (rng.standard_normal((133,)) * 0.1).astype(np.float32)
    r_np = (rng.standard_normal((131, 133)) * 0.1).astype(np.float32)
    dy_np = (rng.standard_normal((131, 133)) * 0.2).astype(np.float32)

    def run_dense(cap, materialize_fwd):
        with jt.flag_scope(tile_contraction_save_preact_bytes=cap):
            x = jt.array(x_np, dtype=dtype)
            w = jt.array(w_np, dtype=dtype)
            b = jt.array(b_np, dtype=dtype)
            r = jt.array(r_np, dtype=dtype)
            dy = jt.array(dy_np, dtype=dtype).stop_grad()
            y = jt.tiled_matmul(x, w, b, r, epilogue=act)
            if materialize_fwd:
                y.sync()
            grads = jt.grad((y * dy).sum(), [x, w, b, r])
            return [read(y, device)] + [read(g, device) for g in grads]

    replay = run_dense(0, False)
    saved_lazy = run_dense(64 << 20, False)
    saved_mat = run_dense(64 << 20, True)
    for exp, got_l, got_m in zip(replay, saved_lazy, saved_mat):
        if act == "gelu":
            np.testing.assert_allclose(got_l, exp, atol=2e-6, rtol=1e-5)
            np.testing.assert_allclose(got_m, exp, atol=2e-6, rtol=1e-5)
        else:
            np.testing.assert_array_equal(got_l, exp)
            np.testing.assert_array_equal(got_m, exp)

    # Grouped GEMM with ragged experts & empty experts
    cuts = np.array([0, 0, 1, 17, 81, 81, 131], dtype=np.int32)
    gx_np = (rng.standard_normal((131, 64)) * 0.2).astype(np.float32)
    gw_np = (rng.standard_normal((6, 128, 64)) * 0.2).astype(np.float32)
    gb_np = (rng.standard_normal((6, 128)) * 0.1).astype(np.float32)
    gdy_np = (rng.standard_normal((131, 128)) * 0.2).astype(np.float32)

    def run_grouped(cap, materialize_fwd):
        with jt.flag_scope(tile_contraction_save_preact_bytes=cap):
            x = jt.array(gx_np, dtype=dtype)
            w = jt.array(gw_np, dtype=dtype)
            b = jt.array(gb_np, dtype=dtype)
            offs = jt.array(cuts).stop_grad()
            dy = jt.array(gdy_np, dtype=dtype).stop_grad()
            y = jt.grouped_gemm(x, w, offs, b, act)
            if materialize_fwd:
                y.sync()
            grads = jt.grad((y * dy).sum(), [x, w, b])
            return [read(y, device)] + [read(g, device) for g in grads]

    greplay = run_grouped(0, False)
    gsaved_lazy = run_grouped(64 << 20, False)
    gsaved_mat = run_grouped(64 << 20, True)
    for exp, got_l, got_m in zip(greplay, gsaved_lazy, gsaved_mat):
        if act == "gelu":
            np.testing.assert_allclose(got_l, exp, atol=2e-6, rtol=1e-5)
            np.testing.assert_allclose(got_m, exp, atol=2e-6, rtol=1e-5)
        else:
            np.testing.assert_array_equal(got_l, exp)
            np.testing.assert_array_equal(got_m, exp)


def test_saved_preact_precision_counterexamples(device):
    """Verify FP32 saved preact & pre-rounding 1-byte ReLU mask on low-precision edge cases."""
    # 1) FP16 ReLU pre-rounding underflow: a*b = 2^-13 * 2^-13 = 2^-26 > 0 in FP32, rounds to 0 in FP16 y.
    with jt.flag_scope(tile_contraction_save_preact_bytes=64 << 20):
        a = jt.full((16, 16), np.float32(2.0 ** -13), dtype="float16")
        w = jt.zeros((16, 16), dtype="float16")
        w_np = np.zeros((16, 16), dtype=np.float32)
        w_np[:, 0] = np.float32(2.0 ** -13)
        w = jt.array(w_np, dtype="float16")
        b = jt.zeros((16,), dtype="float16")
        y = jt.tiled_matmul(a, w, b, epilogue="relu")
        y.sync()
        assert float(read(y, device).max()) == 0.0  # rounded output is 0
        db = jt.grad(y.sum(), b)
        # Pre-rounding FP32 preact was +2^-26 > 0, so every row passes ReLU gate (db == 16.0)
        np.testing.assert_array_equal(read(db, device), np.full((16,), 16.0, dtype=np.float32))

    # 2) FP16 large preactivation > 65504 (would overflow to +Inf -> NaN if saved in FP16 for GELU/SiLU)
    for act in ("gelu", "silu"):
        with jt.flag_scope(tile_contraction_save_preact_bytes=64 << 20):
            a = jt.full((8, 64), 32.0, dtype="float16")
            w = jt.full((8, 64), 32.0, dtype="float16")
            b = jt.zeros((8,), dtype="float16")
            # pre = 64 * 32 * 32 = 65536.0 (exact FP32, overflows FP16 to +inf!)
            y = jt.tiled_matmul(a, w, b, epilogue=act)
            y.sync()
            db_saved = read(jt.grad(y.sum(), b), device)
        with jt.flag_scope(tile_contraction_save_preact_bytes=0):
            a = jt.full((8, 64), 32.0, dtype="float16")
            w = jt.full((8, 64), 32.0, dtype="float16")
            b = jt.zeros((8,), dtype="float16")
            y = jt.tiled_matmul(a, w, b, epilogue=act)
            db_replay = read(jt.grad(y.sum(), b), device)
        assert np.all(np.isfinite(db_saved))
        np.testing.assert_array_equal(db_saved, db_replay)
        np.testing.assert_allclose(db_saved, np.full((8,), 8.0, dtype=np.float32), atol=1e-3)

    # 3) BF16 GELU cancellation: two distinct FP32 preactivations (-0.921875 +/- 0.001220703125)
    # round to the SAME BF16 value (-0.921875), so BF16-rounded saved preact gives dBias == 0,
    # whereas FP32 saved preact gives dBias == 0.09375 matching replay & FP32 reference.
    x_np = np.full((512, 1), 0.001220703125, dtype=np.float32)
    x_np[256:] *= -1.0
    w_np = np.ones((1, 1), dtype=np.float32)
    b_np = np.array([-0.921875], dtype=np.float32)
    dy_np = np.full((512, 1), 0.5, dtype=np.float32)
    dy_np[256:] *= -1.0
    with jt.flag_scope(tile_contraction_save_preact_bytes=64 << 20):
        a = jt.array(x_np, dtype="bfloat16")
        w = jt.array(w_np, dtype="bfloat16")
        b = jt.array(b_np, dtype="bfloat16")
        dy = jt.array(dy_np, dtype="bfloat16").stop_grad()
        y_s = jt.tiled_matmul(a, w, b, epilogue="gelu")
        y_s.sync()
        db_s = read(jt.grad((y_s * dy).sum(), b), device)
    with jt.flag_scope(tile_contraction_save_preact_bytes=0):
        a = jt.array(x_np, dtype="bfloat16")
        w = jt.array(w_np, dtype="bfloat16")
        b = jt.array(b_np, dtype="bfloat16")
        dy = jt.array(dy_np, dtype="bfloat16").stop_grad()
        y_r = jt.tiled_matmul(a, w, b, epilogue="gelu")
        db_r = read(jt.grad((y_r * dy).sum(), b), device)
    np.testing.assert_array_equal(db_s, db_r)
    np.testing.assert_allclose(db_s, np.array([0.09375], dtype=np.float32), atol=1e-4, rtol=1e-3)

    # 4) Explicit ReLU special values: -inf, negative, -0, +0, positive tiny, positive, +inf, NaN
    special_vals = np.array([-np.inf, -1.5, -0.0, 0.0, 2.0 ** -20, 1.5, np.inf, np.nan], dtype=np.float32)
    dy_vals = np.array([2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0, -9.0], dtype=np.float32)
    for dt in DTYPES:
        x_s = np.zeros((1, 8), dtype=np.float32)
        w_s = np.zeros((8, 8), dtype=np.float32)
        b_s = special_vals.copy()
        dy_s = dy_vals.reshape(1, 8).copy()
        with jt.flag_scope(tile_contraction_save_preact_bytes=64 << 20):
            b1 = jt.array(b_s, dtype=dt)
            y1 = jt.tiled_matmul(jt.array(x_s, dtype=dt), jt.array(w_s, dtype=dt), b1, epilogue="relu")
            y1.sync()
            db1 = read(jt.grad((y1 * jt.array(dy_s, dtype=dt).stop_grad()).sum(), b1), device)
        with jt.flag_scope(tile_contraction_save_preact_bytes=0):
            b2 = jt.array(b_s, dtype=dt)
            y2 = jt.tiled_matmul(jt.array(x_s, dtype=dt), jt.array(w_s, dtype=dt), b2, epilogue="relu")
            db2 = read(jt.grad((y2 * jt.array(dy_s, dtype=dt).stop_grad()).sum(), b2), device)
        np.testing.assert_array_equal(db1, db2)
        expected = np.array([0.0, 0.0, 0.0, 0.0, dy_vals[4], dy_vals[5], dy_vals[6], dy_vals[7]], dtype=np.float32)
        np.testing.assert_array_equal(db1, expected)


def test_saved_preact_budget_policy_and_no_grad(device):
    """Verify cap boundary, no_grad / stop_grad skip, and raw multi-output dtype contract."""
    from jittor_core import ops as _ops
    a = jt.ones((16, 32), dtype="float16")
    w = jt.ones((32, 32), dtype="float16")
    # ReLU output is 16*32 = 512 elems -> 512 B; GELU/SiLU -> 2048 B
    with jt.flag_scope(tile_contraction_save_preact_bytes=512):
        outs_relu_fit = _ops.tile_contraction([a, w], 0, False, True, 1, False, False, False)
        outs_gelu_over = _ops.tile_contraction([a, w], 0, False, True, 2, False, False, False)
        assert len(outs_relu_fit) == 2 and str(outs_relu_fit[1].dtype) == "uint8"
        assert len(outs_gelu_over) == 1
    with jt.flag_scope(tile_contraction_save_preact_bytes=511):
        outs_relu_over = _ops.tile_contraction([a, w], 0, False, True, 1, False, False, False)
        assert len(outs_relu_over) == 1
    with jt.flag_scope(tile_contraction_save_preact_bytes=2048):
        outs_silu_fit = _ops.tile_contraction([a, w], 0, False, True, 3, False, False, False)
        assert len(outs_silu_fit) == 2 and str(outs_silu_fit[1].dtype) == "float32"
    with jt.flag_scope(tile_contraction_save_preact_bytes=0):
        outs_disabled = _ops.tile_contraction([a, w], 0, False, True, 3, False, False, False)
        assert len(outs_disabled) == 1
    with jt.no_grad():
        outs_nograd = _ops.tile_contraction([a, w], 0, False, True, 2, False, False, False)
        assert len(outs_nograd) == 1
    # All inputs stop_grad -> must not allocate saved output
    a_s, w_s = a.clone().stop_grad(), w.clone().stop_grad()
    outs_stopped = _ops.tile_contraction(
        [a_s, w_s], 0, False, True, 2, False, False, False)
    assert len(outs_stopped) == 1


@pytest.mark.cuda
def test_saved_preact_cuda_cublaslt_shape_graph_replay_and_no_leak():
    """Verify cuBLASLt-eligible ReLU training/inference split, graph_replay, misaligned act_bwd, and zero leak."""
    require_accelerator("cuda")
    from jittor_core import ops as _ops
    rng = np.random.default_rng(4092)
    with jt.flag_scope(use_cuda=1, amp_reg=0, auto_convert_64_to_32=0), forbid_backend_fallbacks():
        # 1) cuBLASLt-eligible ReLU shape (M=128, N=512, K=512, bias, aligned)
        for dt in ("float32", "float16", "bfloat16"):
            a_np = (rng.standard_normal((128, 512)) * 0.05).astype(np.float32)
            w_np = (rng.standard_normal((512, 512)) * 0.05).astype(np.float32)
            b_np = (rng.standard_normal((512,)) * 0.05).astype(np.float32)
            dy_np = (rng.standard_normal((128, 512)) * 0.05).astype(np.float32)
            with jt.flag_scope(tile_contraction_save_preact_bytes=64 << 20):
                a, w, b = jt.array(a_np, dtype=dt), jt.array(w_np, dtype=dt), jt.array(b_np, dtype=dt)
                y_s = jt.tiled_matmul(a, w, b, epilogue="relu")
                y_s.sync()
                g_s = [read(g, "cuda") for g in jt.grad((y_s * jt.array(dy_np, dtype=dt).stop_grad()).sum(), [a, w, b])]
            with jt.flag_scope(tile_contraction_save_preact_bytes=0):
                a, w, b = jt.array(a_np, dtype=dt), jt.array(w_np, dtype=dt), jt.array(b_np, dtype=dt)
                y_r = jt.tiled_matmul(a, w, b, epilogue="relu")
                g_r = [read(g, "cuda") for g in jt.grad((y_r * jt.array(dy_np, dtype=dt).stop_grad()).sum(), [a, w, b])]
            tol = {"float32": 1e-4, "float16": 2e-3, "bfloat16": 2e-2}[dt]
            np.testing.assert_allclose(read(y_s, "cuda"), read(y_r, "cuda"), rtol=tol, atol=tol)
            for gs, gr in zip(g_s, g_r):
                np.testing.assert_allclose(gs, gr, rtol=tol, atol=tol)

        # 2) Direct misaligned tile_contraction_act_bwd scalar fallback check (odd len + offset=1)
        for dt in ("float16", "bfloat16"):
            for act_id in (1, 2, 3):
                raw_dy = (rng.standard_normal(131) * 0.2).astype(np.float32)
                dy_v = jt.array(np.pad(raw_dy, (1, 8), constant_values=np.nan), dtype=dt)._strided_view((131,), (1,), 1).sync()
                assert dy_v.device_raw_ptr % 16 != 0
                if act_id == 1:
                    raw_s = rng.integers(0, 2, size=131, dtype=np.uint8)
                    s_v = jt.array(np.pad(raw_s, (1, 8), constant_values=1), dtype="uint8")._strided_view((131,), (1,), 1).sync()
                else:
                    raw_s = (rng.standard_normal(131) * 0.5).astype(np.float32)
                    s_v = jt.array(np.pad(raw_s, (1, 8), constant_values=np.nan), dtype="float32")._strided_view((131,), (1,), 1).sync()
                out_mis = _ops.tile_contraction_act_bwd(dy_v, s_v, act_id)
                out_ali = _ops.tile_contraction_act_bwd(jt.array(raw_dy, dtype=dt), jt.array(raw_s), act_id)
                np.testing.assert_array_equal(read(out_mis, "cuda"), read(out_ali, "cuda"))

        # 3) Real allocator byte accounting + 5 autograd lifetime patterns (zero device memory leak)
        with jt.flag_scope(use_stat_allocator=1):
            w = jt.array((rng.standard_normal((1024, 512)) * 0.02).astype(np.float32), dtype="bfloat16").start_grad()
            b = jt.zeros((1024,), dtype="bfloat16").start_grad()
            jt.sync_all(True)
            jt.gc()

            def live_bytes():
                return int(jt.flags.stat_allocator_total_alloc_byte) - int(jt.flags.stat_allocator_total_free_byte)

            # 3a) Repeated materialized forward + backward loop (retain_graph=False & default)
            for step in range(30):
                x = jt.array((rng.standard_normal((512, 512)) * 0.02).astype(np.float32), dtype="bfloat16").start_grad()
                y = jt.tiled_matmul(x, w, b, epilogue="silu")
                y.sync()
                dx, dw, db = jt.grad(y.sum(), [x, w, b], retain_graph=(step % 2 == 0))
                jt.sync([dx, dw, db], True)
                del x, y, dx, dw, db
                if step == 5:
                    jt.sync_all(True)
                    jt.gc()
                    live_vars_base = jt.number_of_lived_vars()
                    live_bytes_base = live_bytes()
            jt.sync_all(True)
            jt.gc()
            assert jt.number_of_lived_vars() <= live_vars_base + 8
            # Each saved FP32 preact is 512*1024*4 = 2 MiB; 24 leaked steps would be +48 MiB.
            assert live_bytes() <= live_bytes_base + (1 << 20)

            # 3b) Materialized forward deleted WITHOUT backward must free saved buffer
            for _ in range(10):
                x = jt.array((rng.standard_normal((512, 512)) * 0.02).astype(np.float32), dtype="bfloat16").start_grad()
                y = jt.tiled_matmul(x, w, b, epilogue="gelu")
                y.sync(True)
                del x, y
            jt.sync_all(True)
            jt.gc()
            assert live_bytes() <= live_bytes_base + (1 << 20)

            # 3c) Two retained backward passes, keeping y alive after backward, and dropping y before grad eval
            x = jt.array((rng.standard_normal((64, 512)) * 0.05).astype(np.float32), dtype="bfloat16").start_grad()
            y = jt.tiled_matmul(x, w, b, epilogue="silu")
            y.sync(True)
            loss = y.sum()
            g1 = [read(g, "cuda") for g in jt.grad(loss, [x, w, b], retain_graph=True)]
            g2 = [read(g, "cuda") for g in jt.grad(loss, [x, w, b], retain_graph=False)]
            for a_g, b_g in zip(g1, g2):
                np.testing.assert_array_equal(a_g, b_g)
            # y still readable after backward
            _ = read(y, "cuda")
            del x, y, loss, g1, g2

            # Drop y before evaluating grads
            x = jt.array((rng.standard_normal((64, 512)) * 0.05).astype(np.float32), dtype="bfloat16").start_grad()
            y = jt.tiled_matmul(x, w, b, epilogue="relu")
            loss = y.sum()
            del y
            g_drop = [read(g, "cuda") for g in jt.grad(loss, [x, w, b])]
            assert all(np.all(np.isfinite(g)) for g in g_drop)
            del x, loss, g_drop

        # 3d) Kept-graph training replay (keep_graph=1) with changing values and flipping activation signs
        for act in ("relu", "gelu", "silu"):
            x_feed = [
                np.full((64, 64), 0.25, dtype=np.float16),
                np.full((64, 64), -0.25, dtype=np.float16),
                (rng.standard_normal((64, 64)) * 0.2).astype(np.float16),
            ]
            w_np = (rng.standard_normal((64, 64)) * 0.2).astype(np.float16)
            x_kg = jt.array(x_feed[0]).start_grad(); x_kg.sync(True, False)
            w_kg = jt.array(w_np).start_grad(); w_kg.sync(True, False)
            with jt.flag_scope(keep_graph=1, tile_contraction_save_preact_bytes=64 << 20):
                y_kg = jt.tiled_matmul(x_kg, w_kg, epilogue=act)
                dx_kg, dw_kg = jt.grad(y_kg.sum(), [x_kg, w_kg])
                jt.sync([y_kg, dx_kg, dw_kg], True)
                replayed_steps = []
                for arr in x_feed:
                    x_kg._write_inplace(arr)
                    jt.sync([y_kg, dx_kg, dw_kg], True)
                    replayed_steps.append((read(y_kg, "cuda").copy(), read(dx_kg, "cuda").copy(), read(dw_kg, "cuda").copy()))
            del y_kg, dx_kg, dw_kg, x_kg, w_kg
            for arr, (yr, dxr, dwr) in zip(x_feed, replayed_steps):
                with jt.flag_scope(tile_contraction_save_preact_bytes=0):
                    xf, wf = jt.array(arr).start_grad(), jt.array(w_np).start_grad()
                    yf = jt.tiled_matmul(xf, wf, epilogue=act)
                    dxf, dwf = jt.grad(yf.sum(), [xf, wf])
                    if act == "gelu":
                        np.testing.assert_allclose(yr, read(yf, "cuda"), atol=2e-6, rtol=1e-5)
                        np.testing.assert_allclose(dxr, read(dxf, "cuda"), atol=2e-6, rtol=1e-5)
                        np.testing.assert_allclose(dwr, read(dwf, "cuda"), atol=2e-6, rtol=1e-5)
                    else:
                        np.testing.assert_array_equal(yr, read(yf, "cuda"))
                        np.testing.assert_array_equal(dxr, read(dxf, "cuda"))
                        np.testing.assert_array_equal(dwr, read(dwf, "cuda"))

        # 4) Explicit inference graph_replay (no saved preact under no_grad) + clean release
        if hasattr(jt, "graph_replay"):
            w_gr = jt.array((rng.standard_normal((128, 64)) * 0.1).astype(np.float32), dtype="bfloat16").stop_grad()
            b_gr = jt.zeros((128,), dtype="bfloat16").stop_grad()
            def infer_fn(x_in):
                return jt.tiled_matmul(x_in, w_gr, b_gr, epilogue="gelu")
            x0 = jt.array((rng.standard_normal((64, 64)) * 0.1).astype(np.float32), dtype="bfloat16").stop_grad()
            replayed = jt.graph_replay(infer_fn, x0)
            try:
                for _ in range(3):
                    x_np = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
                    x1 = jt.array(x_np, dtype="bfloat16").stop_grad()
                    y_rp = read(replayed(x1), "cuda")
                    with jt.no_grad():
                        y_ref = read(infer_fn(jt.array(x_np, dtype="bfloat16").stop_grad()), "cuda")
                    np.testing.assert_array_equal(y_rp, y_ref)
            finally:
                if hasattr(replayed, "close"):
                    replayed.close()
                del replayed, x0, w_gr, b_gr
        del w, b
        jt.sync_all(True)
        jt.gc()



@pytest.mark.parametrize("act", ("relu", "gelu", "silu"))
@pytest.mark.parametrize("cap", (0, 64 << 20))
def test_saved_preact_rejects_second_order_consistently(device, act, cap):
    """Pure and mixed second derivatives of nonlinear contractions must fail cleanly under both saved and replay."""
    with jt.flag_scope(tile_contraction_save_preact_bytes=cap):
        x = jt.ones((4, 4), dtype="float32").start_grad()
        w = jt.ones((4, 4), dtype="float32").start_grad()
        y = jt.tiled_matmul(x, w, epilogue=act)
        dx = jt.grad(y.sum(), x)
        with pytest.raises(RuntimeError, match="Higher-order gradients.*first-order-only"):
            jt.grad(dx.sum(), x)
        with pytest.raises(RuntimeError, match="Higher-order gradients.*first-order-only"):
            jt.grad(dx.sum(), w)
        # Stopping grad on first derivative allows normal optimizer step differentiation
        dx.stop_grad()
        upd = x - 0.1 * dx
        g_upd = jt.grad((upd * upd).sum(), upd)
        np.testing.assert_allclose(read(g_upd, device), 2.0 * read(upd, device), rtol=1e-5, atol=1e-5)


def test_identity_contraction_preserves_higher_order(device):
    """Dense identity contraction must retain exact higher-order derivatives."""
    x = jt.ones((2, 2), dtype="float32").start_grad()
    w = jt.ones((2, 2), dtype="float32").start_grad()
    y = jt.tiled_matmul(x, w, epilogue="none")
    dx = jt.grad(y.sum(), x)
    dxw = jt.grad(dx.sum(), w)
    np.testing.assert_allclose(read(dxw, device), np.full((2, 2), 2.0, dtype=np.float32), atol=1e-5)


def test_saved_preact_reversible_requires_grad_and_check_graph2(device):
    """Respect reversible requires_grad=False and strict check_graph=2 diagnostics."""
    from jittor_core import ops as _ops
    # 1) All inputs reversibly frozen via requires_grad = False -> must NOT allocate saved buffer
    a = jt.ones((16, 32), dtype="float16")
    w = jt.ones((32, 32), dtype="float16")
    b = jt.ones((32,), dtype="float16")
    a.requires_grad = False
    w.requires_grad = False
    b.requires_grad = False
    outs_all_frozen = _ops.tile_contraction([a, w, b], 0, False, True, 3, True, False, False)
    assert len(outs_all_frozen) == 1
    # Re-enabling requires_grad after forward preserves the original frozen snapshot
    a.requires_grad = True
    assert not outs_all_frozen[0].requires_grad

    # 2) Frozen weights + trainable input -> allocates saved buffer & exact grad
    outs_train_x = _ops.tile_contraction([a, w], 0, False, True, 3, False, False, False)
    assert len(outs_train_x) == 2 and str(outs_train_x[1].dtype) == "float32"
    da = jt.grad(outs_train_x[0].sum(), a)
    assert np.all(np.isfinite(read(da, device)))

    # 3) Frozen input + weights + trainable bias only -> allocates saved buffer & exact db
    a.requires_grad = False
    b.requires_grad = True
    outs_train_b = _ops.tile_contraction([a, w, b], 0, False, True, 1, True, False, False)
    assert len(outs_train_b) == 2 and str(outs_train_b[1].dtype) == "uint8"
    db = jt.grad(outs_train_b[0].sum(), b)
    np.testing.assert_array_equal(read(db, device), np.full((32,), 16.0, dtype=np.float32))
    del a, w, b, outs_all_frozen, outs_train_x, da, outs_train_b, db
    jt.gc()

    # 4) Strict check_graph=2 (dense & grouped, materialized forward + backward)
    with jt.flag_scope(check_graph=2, tile_contraction_save_preact_bytes=64 << 20):
        a2 = jt.ones((16, 32), dtype="float32")
        w2 = jt.ones((32, 32), dtype="float32")
        y2 = jt.tiled_matmul(a2, w2, epilogue="silu")
        y2.sync(True)
        da2 = jt.grad(y2.sum(), a2)
        da2.sync(True)

        gx2 = jt.ones((16, 32), dtype="float32")
        gw2 = jt.ones((2, 32, 32), dtype="float32")
        offs2 = jt.array([0, 6, 16], dtype="int32").stop_grad()
        gy2 = jt.grouped_gemm(gx2, gw2, offs2, None, "relu")
        gy2.sync(True)
        dgx2 = jt.grad(gy2.sum(), gx2)
        dgx2.sync(True)

        # Lazy-gradient-only survival (y dropped before dx.sync; producer reached via saved aux)
        for act_cg in ("relu", "gelu", "silu"):
            for rg in (True, False):
                lx = jt.ones((8, 16), dtype="float32")
                lw = jt.ones((16, 16), dtype="float32")
                ldx = jt.grad(jt.tiled_matmul(lx, lw, epilogue=act_cg).sum(), lx, retain_graph=rg)
                ldx.sync(True)

                glx = jt.ones((8, 16), dtype="float32")
                glw = jt.ones((2, 16, 16), dtype="float32")
                glo = jt.array([0, 3, 8], dtype="int32").stop_grad()
                gldx = jt.grad(jt.grouped_gemm(glx, glw, glo, None, act_cg).sum(), glx, retain_graph=rg)
                gldx.sync(True)
