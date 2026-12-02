"""Real CUDA kernels, native Jittor graph execution, no Torch shim required."""
import numpy as np
import pytest
import jittor as jt
from jittor.kernels import TensorSpec, triton_call, tilelang_call

pytestmark = pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")


@pytest.fixture(autouse=True)
def cuda():
    with jt.flag_scope(use_cuda=1):
        yield


def add_kernel():
    triton = pytest.importorskip("triton")
    import triton.language as tl
    @triton.jit
    def add(X, Y, O, N: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(O + i, tl.load(X + i, i < N, 0) + tl.load(Y + i, i < N, 0), i < N)
    return add


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("lazy", [0, 1])
def test_triton_pipeline_and_gradient(dtype, lazy):
    kernel = add_kernel()
    class Add(jt.Function):
        def execute(self, x, y):
            return triton_call(kernel, x, y, TensorSpec(x.shape, dtype),
                               N=x.numel(), BLOCK=128, grid=lambda m: ((m["N"] + 127) // 128,))
        def grad(self, dout):
            return dout, dout
    with jt.flag_scope(lazy_execution=lazy):
        for shift in (0, 2, -3):
            data = np.arange(257, dtype=np.float32) / 256 + shift
            x = jt.array(data).cast(dtype)
            y = jt.full((257,), 0.5, dtype=dtype)
            z = Add.apply(x * 2, y)
            assert z.location() in ("none", "device")
            np.testing.assert_allclose(z.float32().numpy(), data * 2 + 0.5, atol=0.04, rtol=0.01)
            dx, dy = jt.grad(z.float32().sum(), [x, y])
            np.testing.assert_array_equal(dx.float32().numpy(), np.full(257, 2))
            np.testing.assert_array_equal(dy.float32().numpy(), np.ones(257))
            assert z.location() == "device"


def test_triton_strides_and_multiple_outputs():
    triton = pytest.importorskip("triton")
    import triton.language as tl
    @triton.jit
    def split(X, A, B, M: tl.constexpr, N: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr):
        i = tl.program_id(0) * 128 + tl.arange(0, 128)
        x = tl.load(X + (i // N) * S0 + (i % N) * S1, i < M * N, 0)
        tl.store(A + i, x + 1, i < M * N)
        tl.store(B + i, x * 2, i < M * N)
    data = np.arange(15, dtype=np.float32).reshape(3, 5)
    x = jt.array(data).transpose(1, 0)
    a, b = triton_call(split, x, TensorSpec(x.shape), TensorSpec(x.shape),
                       M=5, N=3, S0=x._storage_strides()[0], S1=x._storage_strides()[1], grid=(1,))
    np.testing.assert_array_equal(a.numpy(), data.T + 1)
    np.testing.assert_array_equal(b.numpy(), data.T * 2)


def test_triton_matmul():
    triton = pytest.importorskip("triton")
    import triton.language as tl
    @triton.jit
    def matmul(A, B, C):
        m = tl.arange(0, 16)
        k = tl.arange(0, 32)
        n = tl.arange(0, 16)
        a = tl.load(A + m[:, None] * 32 + k[None, :])
        b = tl.load(B + k[:, None] * 16 + n[None, :])
        c = tl.dot(a, b)
        tl.store(C + m[:, None] * 16 + n[None, :], c)
    rng = np.random.default_rng(14)
    a = rng.normal(size=(16, 32)).astype(np.float16)
    b = rng.normal(size=(32, 16)).astype(np.float16)
    c = triton_call(matmul, jt.array(a), jt.array(b), TensorSpec((16, 16)), grid=(1,))
    np.testing.assert_allclose(c.numpy(), a.astype(np.float32) @ b.astype(np.float32), atol=1e-4, rtol=1e-4)


def make_tilelang_add(n):
    tilelang = pytest.importorskip("tilelang")
    import tilelang.language as T
    @T.prim_func
    def add(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32"), C: T.Tensor((n,), "float32")):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for i in T.Parallel(128):
                index = block * 128 + i
                if index < n:
                    C[index] = A[index] + B[index]
    return tilelang.compile(add, out_idx=[], target="cuda", execution_backend="tvm_ffi")


@pytest.mark.parametrize("lazy", [0, 1])
def test_tilelang_pipeline_and_gradient(lazy):
    kernel = make_tilelang_add(257)
    class Add(jt.Function):
        def execute(self, x, y):
            return tilelang_call(kernel, x, y, TensorSpec(x.shape))
        def grad(self, dout):
            return dout, dout
    with jt.flag_scope(lazy_execution=lazy):
        for shift in (0, 1, 5):
            data = np.arange(257, dtype=np.float32) + shift
            x = jt.array(data)
            y = jt.full((257,), 0.5)
            z = Add.apply(x * 3, y)
            np.testing.assert_array_equal((z + 1).numpy(), data * 3 + 1.5)
            dx, dy = jt.grad(z.sum(), [x, y])
            np.testing.assert_array_equal(dx.numpy(), np.full(257, 3))
            np.testing.assert_array_equal(dy.numpy(), np.ones(257))
            assert z.location() == "device"


def test_tilelang_matmul():
    tilelang = pytest.importorskip("tilelang")
    import tilelang.language as T
    @T.prim_func
    def matmul(A: T.Tensor((16, 32), "float16"), B: T.Tensor((32, 16), "float16"),
               C: T.Tensor((16, 16), "float32")):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16, 32), "float16")
            b = T.alloc_shared((32, 16), "float16")
            c = T.alloc_fragment((16, 16), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.clear(c)
            T.gemm(a, b, c)
            T.copy(c, C)
    kernel = tilelang.compile(matmul, out_idx=[], target="cuda", execution_backend="tvm_ffi")
    rng = np.random.default_rng(15)
    a = rng.normal(size=(16, 32)).astype(np.float16)
    b = rng.normal(size=(32, 16)).astype(np.float16)
    c = tilelang_call(kernel, jt.array(a), jt.array(b), TensorSpec((16, 16)))
    np.testing.assert_allclose(c.numpy(), a.astype(np.float32) @ b.astype(np.float32), atol=1e-4, rtol=1e-4)


def test_triton_reduction_and_kernel_backward():
    triton = pytest.importorskip("triton")
    import triton.language as tl
    @triton.jit
    def softmax(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        x = tl.load(X + i, i < N, -float("inf"))
        exp = tl.exp(x - tl.max(x, axis=0))
        tl.store(Y + i, exp / tl.sum(exp, axis=0), i < N)
    @triton.jit
    def backward(Y, DY, DX, N: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        y = tl.load(Y + i, i < N, 0)
        dy = tl.load(DY + i, i < N, 0)
        tl.store(DX + i, y * (dy - tl.sum(y * dy, axis=0)), i < N)
    class Softmax(jt.Function):
        def execute(self, x):
            self.y = triton_call(softmax, x, TensorSpec(x.shape), N=97, BLOCK=128, grid=(1,))
            return self.y
        def grad(self, dout):
            return triton_call(backward, self.y, dout, TensorSpec(dout.shape), N=97, BLOCK=128, grid=(1,))
    data = np.linspace(-3, 3, 97, dtype=np.float32)
    weights = np.linspace(-1, 2, 97, dtype=np.float32)
    expected = np.exp(data - data.max())
    expected /= expected.sum()
    x = jt.array(data)
    y = Softmax.apply(x)
    dx = jt.grad((y * jt.array(weights)).sum(), x)
    np.testing.assert_allclose(y.numpy(), expected, atol=1e-7, rtol=1e-5)
    np.testing.assert_allclose(dx.numpy(), expected * (weights - (expected * weights).sum()), atol=1e-7, rtol=1e-5)


def test_tilelang_kernel_backward():
    kernel = make_tilelang_add(257)
    class Double(jt.Function):
        def execute(self, x):
            return tilelang_call(kernel, x, x, TensorSpec(x.shape))
        def grad(self, dout):
            return tilelang_call(kernel, dout, dout, TensorSpec(dout.shape))
    x = jt.array(np.arange(257, dtype=np.float32) / 256)
    y = Double.apply(x)
    np.testing.assert_allclose(jt.grad((y * y).sum(), x).numpy(), np.arange(257) / 32)


@pytest.mark.parametrize("automatic", [False, True])
def test_replay_does_not_omit_kernel(automatic):
    kernel = add_kernel()
    class Model(jt.nn.Module):
        def execute(self, x):
            return triton_call(kernel, x, x, TensorSpec(x.shape), N=257, BLOCK=128, grid=(3,)) + 1
    with jt.flag_scope(auto_graph_replay=int(automatic), async_execution=1, auto_flush_ops=23), jt.no_grad():
        model = Model()
        run = model if automatic else jt.graph_replay(model)
        for value in (1, 3, 5, 7):
            x = jt.full((257,), value, dtype="float32")
            np.testing.assert_array_equal(run(x).numpy(), np.full(257, 2 * value + 1))


@pytest.mark.parametrize("asynchronous", [0, 1])
def test_producers_and_consumers_share_the_execution_stream(asynchronous):
    kernel = add_kernel()
    with jt.flag_scope(async_execution=asynchronous, auto_flush_ops=8,
                       async_min_caller_us=0), jt.no_grad():
        x = jt.full((1025,), 0.125, dtype="float32")
        expected = np.full(1025, 0.125, dtype=np.float32)
        for _ in range(32):
            x = x * 0.75 + 0.25
            expected = expected * 0.75 + 0.25
        z = triton_call(kernel, x, x, TensorSpec(x.shape), N=1025, BLOCK=128, grid=(9,))
        np.testing.assert_allclose((z * 3).numpy(), expected * 6, atol=2e-6, rtol=2e-6)


def test_triton_does_not_require_torch():
    pytest.importorskip("triton")
    from _helpers.child_process import run_child_script
    result = run_child_script('''
import sys
import importlib.abc
class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("Torch intentionally unavailable", name=fullname)
sys.meta_path.insert(0, NoTorch())
import numpy as np
import jittor as jt
import triton
import triton.language as tl
from jittor.kernels import TensorSpec, triton_call
@triton.jit
def double(X, Y):
    i = tl.arange(0, 32)
    tl.store(Y + i, tl.load(X + i) * 2)
with jt.flag_scope(use_cuda=1):
    x = jt.array(np.arange(32, dtype=np.float32))
    y = triton_call(double, x, TensorSpec(x.shape), grid=(1,))
    np.testing.assert_array_equal(y.numpy(), np.arange(32) * 2)
assert "torch" not in sys.modules
print("native Triton without Torch passed")
''', timeout=120, text=True, merge_stderr=True, without_torch_mode=True)
    assert result.returncode == 0, result.stdout
    assert "native Triton without Torch passed" in result.stdout


def test_triton_scalar_int_grid():
    triton = pytest.importorskip("triton")
    kernel = add_kernel()
    a = jt.array(np.arange(257, dtype=np.float32))
    b = jt.full((257,), 1.5, dtype="float32")
    y_lit = triton_call(kernel, a, b, TensorSpec(a.shape), N=257, BLOCK=128, grid=3)
    y_fn = triton_call(
        kernel, a, b, TensorSpec(a.shape),
        N=257, BLOCK=128, grid=lambda meta: triton.cdiv(meta["N"], meta["BLOCK"]),
    )
    expected = np.arange(257, dtype=np.float32) + 1.5
    np.testing.assert_array_equal(y_lit.numpy(), expected)
    np.testing.assert_array_equal(y_fn.numpy(), expected)


def test_triton_zero_input_generator():
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def fill_seq(O, offset, N: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(O + i, i.to(tl.float32) + offset, i < N)

    y = triton_call(fill_seq, TensorSpec((257,), "float32"), 2.5, N=257, BLOCK=128, grid=3)
    np.testing.assert_array_equal(y.numpy(), np.arange(257, dtype=np.float32) + 2.5)


def test_triton_cuda_graph_replay():
    kernel = add_kernel()

    class Model(jt.nn.Module):
        def execute(self, x):
            return triton_call(kernel, x, x, TensorSpec(x.shape), N=257, BLOCK=128, grid=3) + 1.0

    with jt.flag_scope(auto_graph_replay=0, async_execution=1), jt.no_grad():
        model = Model()
        replay = jt.graph_replay(model)
        before = jt.core.graph_launch_count()
        for value in (1.0, 3.0, 5.0, 7.0, 9.0):
            x = jt.full((257,), value, dtype="float32")
            out = replay(x)
            np.testing.assert_array_equal(out.numpy(), np.full(257, 2.0 * value + 1.0, dtype=np.float32))
        assert jt.core.graph_launch_count() > before


def test_triton_capture_step_training():
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def mul_add_fwd(X, W, Y, N: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        tl.store(Y + i, tl.load(X + i, m, 0.0) * tl.load(W + i, m, 0.0), m)

    @triton.jit
    def mul_add_bwd(X, W, DY, DX, DW, N: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        dy = tl.load(DY + i, m, 0.0)
        tl.store(DX + i, dy * tl.load(W + i, m, 0.0), m)
        tl.store(DW + i, dy * tl.load(X + i, m, 0.0), m)

    class TritonMul(jt.Function):
        def execute(self, x, w):
            self.x, self.w = x, w
            return triton_call(
                mul_add_fwd, x, w, TensorSpec(x.shape, "float32"),
                N=256, BLOCK=128, grid=2,
            )

        def grad(self, dy):
            return triton_call(
                mul_add_bwd, self.x, self.w, dy,
                TensorSpec(self.x.shape, "float32"),
                TensorSpec(self.w.shape, "float32"),
                N=256, BLOCK=128, grid=2,
            )

    init_w = np.linspace(0.5, 1.5, 256, dtype=np.float32)
    w_cap = jt.array(init_w.copy())
    w_ref = init_w.copy()
    lr = 0.05
    inputs = [np.full(256, float(i + 1) * 0.25, dtype=np.float32) for i in range(6)]
    jt_inputs = [jt.array(arr) for arr in inputs]
    jt.sync([w_cap, *jt_inputs], True, False)

    def train_step(x):
        y = TritonMul.apply(x, w_cap)
        loss = (y * y).sum()
        dw = jt.grad(loss, w_cap)
        w_cap.update(w_cap - lr * dw)
        return loss

    captured = jt.capture_step(train_step)
    before = jt.core.graph_launch_count()
    try:
        for arr, x in zip(inputs, jt_inputs):
            loss = captured(x)
            ref_y = arr * w_ref
            ref_loss = float(np.sum(ref_y * ref_y))
            ref_dw = 2.0 * ref_y * arr
            w_ref = w_ref - lr * ref_dw
            np.testing.assert_allclose(loss.numpy(), ref_loss, rtol=1e-4, atol=1e-4)
        assert jt.core.graph_launch_count() > before
    finally:
        captured.invalidate()
    np.testing.assert_allclose(w_cap.numpy(), w_ref, rtol=1e-4, atol=1e-4)


def test_triton_autotune_preserves_inputs_and_matches_reference():
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK": 64}, num_warps=2),
            triton.Config({"BLOCK": 128}, num_warps=4),
        ],
        key=["N"],
    )
    @triton.jit
    def tuned_add_and_touch(X, Y, O, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        x = tl.load(X + i, m, 0.0)
        y = tl.load(Y + i, m, 0.0)
        # Even if a buggy kernel wrote into X, tuning runs on clones; here we
        # verify clean outputs and unmutated inputs.
        tl.store(O + i, x * 2.0 + y, m)

    rng = np.random.default_rng(123)
    x_np = rng.normal(size=(513,)).astype(np.float32)
    y_np = rng.normal(size=(513,)).astype(np.float32)
    x = jt.array(x_np)
    y = jt.array(y_np)
    jt.sync([x, y], True, False)

    out1 = triton_call(
        tuned_add_and_touch, x, y, TensorSpec(x.shape, "float32"), 513,
        grid=lambda meta: triton.cdiv(meta["N"], meta["BLOCK"]),
    )
    assert tuned_add_and_touch.best_config is not None
    out2 = triton_call(
        tuned_add_and_touch, x, y, TensorSpec(x.shape, "float32"), 513,
        grid=lambda meta: triton.cdiv(meta["N"], meta["BLOCK"]),
    )
    expected = x_np * 2.0 + y_np
    np.testing.assert_allclose(out1.numpy(), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out2.numpy(), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(x.numpy(), x_np)
    np.testing.assert_array_equal(y.numpy(), y_np)

    # Prove tuning benchmarks run on isolated clones: a kernel that mutates a
    # BoundOutput must apply only the single real launch, not the tuning trials.
    from jittor.kernels import BoundOutput

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK": 64}, num_warps=2),
            triton.Config({"BLOCK": 128}, num_warps=4),
        ],
        key=["N"],
    )
    @triton.jit
    def inc_bound(B, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        tl.store(B + i, tl.load(B + i, m, 0.0) + 1.0, m)

    with jt.no_grad():
        buf = jt.zeros((256,), dtype="float32")
        buf.sync(True, False)
        out_b = triton_call(
            inc_bound, BoundOutput(buf), 256,
            grid=lambda meta: triton.cdiv(meta["N"], meta["BLOCK"]),
        )
        out_b.sync(True, False)
        # Exactly +1.0 from the single real launch (0 mutations from tuning!).
        np.testing.assert_array_equal(buf.numpy(), np.ones(256, dtype=np.float32))


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_tilelang_dtypes(dtype):
    tilelang = pytest.importorskip("tilelang")
    import tilelang.language as T

    @T.prim_func
    def add_typed(
        A: T.Tensor((256,), dtype),
        B: T.Tensor((256,), dtype),
        C: T.Tensor((256,), dtype),
    ):
        with T.Kernel(2, threads=128) as block:
            for i in T.Parallel(128):
                idx = block * 128 + i
                C[idx] = A[idx] + B[idx]

    kernel = tilelang.compile(add_typed, out_idx=[], target="cuda", execution_backend="tvm_ffi")
    data = np.linspace(-2.0, 2.0, 256, dtype=np.float32)
    a = jt.array(data).cast(dtype)
    b = jt.full((256,), 0.5, dtype=dtype)
    c = tilelang_call(kernel, a, b, TensorSpec((256,), dtype))
    np.testing.assert_allclose(c.float32().numpy(), data + 0.5, atol=0.04, rtol=0.02)


def test_tilelang_zero_input_and_cuda_graph_replay():
    tilelang = pytest.importorskip("tilelang")
    import tilelang.language as T
    from jittor.kernels import BoundOutput

    @T.prim_func
    def fill_const(C: T.Tensor((256,), "float32")):
        with T.Kernel(2, threads=128) as block:
            for i in T.Parallel(128):
                idx = block * 128 + i
                C[idx] = T.cast(idx, "float32") + 1.5

    fill_k = tilelang.compile(fill_const, out_idx=[], target="cuda", execution_backend="tvm_ffi")
    filled = tilelang_call(fill_k, TensorSpec((256,), "float32"))
    np.testing.assert_array_equal(filled.numpy(), np.arange(256, dtype=np.float32) + 1.5)

    add_k = make_tilelang_add(257)

    class Model(jt.nn.Module):
        def execute(self, x):
            return tilelang_call(add_k, x, x, TensorSpec((257,), "float32")) + 2.0

    with jt.flag_scope(auto_graph_replay=0, async_execution=1), jt.no_grad():
        model = Model()
        replay = jt.graph_replay(model)
        before = jt.core.graph_launch_count()
        for value in (1.0, 3.0, 5.0, 7.0):
            x = jt.full((257,), value, dtype="float32")
            out = replay(x)
            np.testing.assert_array_equal(out.numpy(), np.full(257, 2.0 * value + 2.0, dtype=np.float32))
        assert jt.core.graph_launch_count() > before

        # BoundOutput in inference mode preserves storage address and writes in place.
        buf = jt.zeros((257,), dtype="float32")
        src = jt.full((257,), 4.0, dtype="float32")
        jt.sync([buf, src], True, False)
        ptr = buf._mem_ptr_now
        out = tilelang_call(add_k, src, src, BoundOutput(buf))
        out.sync(True, False)
        assert out._mem_ptr_now == ptr
        assert buf._mem_ptr_now == ptr
        np.testing.assert_array_equal(buf.numpy(), np.full(257, 8.0, dtype=np.float32))


def test_triton_async_worker_execution():
    kernel = add_kernel()
    with jt.flag_scope(async_execution=1, auto_flush_ops=8, async_min_caller_us=0), jt.no_grad():
        warm = jt.full((257,), 0.25, dtype="float32")
        _ = triton_call(kernel, warm, warm, TensorSpec((257,), "float32"), N=257, BLOCK=128, grid=3).numpy()

        before = jt.core.async_exec_batches()
        x = jt.full((257,), 0.5, dtype="float32")
        expected = np.full(257, 0.5, dtype=np.float32)
        for _ in range(16):
            x = triton_call(kernel, x, x, TensorSpec((257,), "float32"), N=257, BLOCK=128, grid=3) * 0.5 + 0.125
            expected = (expected * 2.0) * 0.5 + 0.125
        actual = x.numpy()
        assert jt.core.async_exec_batches() > before
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_tilelang_async_worker_execution():
    kernel = make_tilelang_add(257)
    with jt.flag_scope(async_execution=1, auto_flush_ops=8, async_min_caller_us=0), jt.no_grad():
        warm = jt.full((257,), 0.25, dtype="float32")
        _ = tilelang_call(kernel, warm, warm, TensorSpec((257,), "float32")).numpy()

        before = jt.core.async_exec_batches()
        x = jt.full((257,), 0.5, dtype="float32")
        expected = np.full(257, 0.5, dtype=np.float32)
        for _ in range(16):
            x = tilelang_call(kernel, x, x, TensorSpec((257,), "float32")) * 0.5 + 0.125
            expected = (expected * 2.0) * 0.5 + 0.125
        actual = x.numpy()
        assert jt.core.async_exec_batches() > before
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_triton_alignment_specialization_and_unaligned_slice():
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def scale_add(X, Y, O, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        tl.store(O + i, tl.load(X + i, m, 0.0) * 2.0 + tl.load(Y + i, m, 0.0), m)

    # Contiguous/lazy tensors + divisible-by-16 N specialize all 4 runtime args.
    x = jt.array(np.arange(256, dtype=np.float32)) + 0.0
    y = jt.full((256,), 1.5, dtype="float32")
    out = triton_call(scale_add, x, y, TensorSpec((256,), "float32"), 256, BLOCK=128, grid=2)
    np.testing.assert_allclose(out.numpy(), np.arange(256, dtype=np.float32) * 2.0 + 1.5)
    aligned_keys = [k[4] for k in scale_add.__dict__.get("_jt_native_compiled", {})]
    if hasattr(scale_add, "_pack_args"):
        assert any((0, 1, 2, 3) == ak for ak in aligned_keys), f"expected full 16B alignment, got {aligned_keys}"

    # Unaligned sliced view (offset=1 float32 = 4 bytes) and non-16-divisible N must NOT crash.
    base = jt.array(np.arange(140, dtype=np.float32))
    base.sync(True, False)
    unaligned_x = base[1:130]  # 129 elems, offset 4 bytes
    y2 = jt.full((129,), 0.5, dtype="float32")
    out2 = triton_call(scale_add, unaligned_x, y2, TensorSpec((129,), "float32"), 129, BLOCK=128, grid=2)
    np.testing.assert_allclose(out2.numpy(), np.arange(1, 130, dtype=np.float32) * 2.0 + 0.5)
    aligned_keys_after = [k[4] for k in scale_add.__dict__.get("_jt_native_compiled", {})]
    if hasattr(scale_add, "_pack_args"):
        # Slot 0 (unaligned_x) and slot 3 (N=129) must not be marked aligned.
        assert any(0 not in ak and 3 not in ak and 1 in ak and 2 in ak for ak in aligned_keys_after), (
            f"expected safe partial alignment for unaligned slice, got {aligned_keys_after}"
        )


def test_triton_autotune_hooks_cuda_event_and_disk_cache(tmp_path, monkeypatch):
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from unittest import mock
    from jittor.compat.triton import backend

    monkeypatch.setenv("JITTOR_HOME", str(tmp_path))
    monkeypatch.setenv("JITTOR_TRITON_AUTOTUNE_CACHE", "1")

    hook_events = {"pre": 0, "post": 0, "cfg_pre": 0}

    def user_pre(nargs, reset_only=False):
        hook_events["pre"] += 1

    def user_post(nargs, exception=None):
        hook_events["post"] += 1

    def cfg_zero_out(nargs):
        hook_events["cfg_pre"] += 1
        out_v = nargs["O"]
        out_v.assign(jt.zeros_like(out_v))

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK": 64}, num_warps=2, pre_hook=cfg_zero_out),
            triton.Config({"BLOCK": 128}, num_warps=4, pre_hook=cfg_zero_out),
        ],
        key=["N"],
        pre_hook=user_pre,
        post_hook=user_post,
    )
    @triton.jit
    def atomic_accum(X, O, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        tl.atomic_add(O + i, tl.load(X + i, m, 0.0), mask=m)

    data = np.linspace(1.0, 5.0, 256, dtype=np.float32)
    x = jt.array(data)
    out = triton_call(
        atomic_accum, x, TensorSpec((256,), "float32"), 256,
        grid=lambda meta: triton.cdiv(meta["N"], meta["BLOCK"]),
    )
    # Without cfg_zero_out on the final real launch, atomic_add onto uninitialized empty() would fail!
    np.testing.assert_allclose(out.numpy(), data, rtol=1e-5, atol=1e-5)
    assert hook_events["pre"] >= 2
    assert hook_events["post"] >= 2
    assert hook_events["cfg_pre"] >= 3

    cache_files = list((tmp_path / "cache" / "triton_autotune").glob("*.json"))
    assert len(cache_files) == 1, f"expected 1 autotune disk cache file, got {cache_files}"

    # Clear in-memory autotune cache and prove the second call hits disk cache without re-timing.
    atomic_accum.__dict__["_jt_native_autotune_cache"].clear()
    with mock.patch.object(backend._Driver, "time_fn", side_effect=AssertionError("should hit disk cache")):
        out_cached = triton_call(
            atomic_accum, x, TensorSpec((256,), "float32"), 256,
            grid=lambda meta: triton.cdiv(meta["N"], meta["BLOCK"]),
        )
    np.testing.assert_allclose(out_cached.numpy(), data, rtol=1e-5, atol=1e-5)

    # Also test reset_to_zero without Torch shim on BoundOutput
    from jittor.kernels import BoundOutput

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK": 64}, num_warps=2),
            triton.Config({"BLOCK": 128}, num_warps=4),
        ],
        key=["N"],
        reset_to_zero=["O"],
    )
    @triton.jit
    def add_into(X, O, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        tl.store(O + i, tl.load(O + i, m, 0.0) + tl.load(X + i, m, 0.0), m)

    with jt.no_grad():
        buf = jt.full((256,), 10.0, dtype="float32")
        buf.sync(True, False)
        res = triton_call(
            add_into, x, BoundOutput(buf), 256,
            grid=lambda meta: triton.cdiv(meta["N"], meta["BLOCK"]),
        )
        res.sync(True, False)
        np.testing.assert_allclose(buf.numpy(), data + 10.0, rtol=1e-5, atol=1e-5)


def test_triton_cooperative_grid_and_maxnreg():
    kernel = add_kernel()
    a = jt.array(np.arange(256, dtype=np.float32))
    b = jt.full((256,), 3.0, dtype="float32")
    y = triton_call(
        kernel, a, b, TensorSpec((256,), "float32"),
        N=256, BLOCK=128, grid=(2,),
        launch_cooperative_grid=True, maxnreg=64,
    )
    np.testing.assert_allclose(y.numpy(), np.arange(256, dtype=np.float32) + 3.0)

    class CoopModel(jt.nn.Module):
        def execute(self, x):
            return triton_call(
                kernel, x, x, TensorSpec(x.shape, "float32"),
                N=256, BLOCK=128, grid=(2,),
                launch_cooperative_grid=True, maxnreg=64,
            ) + 1.0

    with jt.flag_scope(auto_graph_replay=0, async_execution=1), jt.no_grad():
        replay = jt.graph_replay(CoopModel())
        before = jt.core.graph_launch_count()
        for v in (1.0, 2.0, 4.0, 6.0):
            out = replay(jt.full((256,), v, dtype="float32"))
            np.testing.assert_array_equal(out.numpy(), np.full(256, 2.0 * v + 1.0, dtype=np.float32))
        assert jt.core.graph_launch_count() > before
