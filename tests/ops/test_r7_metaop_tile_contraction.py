"""Native dense and packed contractions, including the complete first VJP."""
import itertools
import sys

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers import torch_runtime
from _helpers.capability import require_accelerator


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
