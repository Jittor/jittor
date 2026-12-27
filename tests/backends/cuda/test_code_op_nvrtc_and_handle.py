"""Tests for Phase 3 jt.code 3-tier acceleration:
- L1: PyObject* source-identity cache & jt.compile_code (CompiledCodeHandle)
- L2: In-process NVRTC raw kernel API (jt.compile_cuda_kernel via CudaLaunchOp)
      and transparent Auto-NVRTC for qualifying jt.code kernels with nvcc fallback
- L3: Cached templates in channel_bias_cuda and topk_cuda
"""

from contextlib import contextmanager
import numpy as np
import pytest

import jittor as jt
from _helpers import capability as _test_capability


def _require_cuda():
    if not _test_capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")


@contextmanager
def _placement_scope(backend_id, device_id=0):
    token = jt.core._set_tensor_placement(backend_id, device_id)
    prev = jt.core._set_construction_placement(backend_id, device_id)
    try:
        yield
    finally:
        jt.core._restore_construction_placement(prev)
        jt.core._reset_tensor_placement(token)


def test_l1_jt_code_source_identity_cache_and_error_parity():
    _require_cuda()
    src = """
    __global__ static void l1_scale_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        int stride = blockDim.x * gridDim.x;
        for (; i < in0_shape0; i += stride)
            @out0(i) = @in0(i) * (in0_type)2.0f + (in0_type)1.0f;
    }
    l1_scale_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
    """
    with jt.flag_scope(use_cuda=1):
        x = jt.array(np.arange(1024, dtype=np.float32))
        before_hits, _ = jt.core._code_source_cache_stats()
        y0 = jt.code(x.shape, x.dtype, [x], cuda_src=src)
        y1 = jt.code(x.shape, x.dtype, [x], cuda_src=src)
        y2 = jt.code(x.shape, x.dtype, [x], cuda_src=src)
        after_hits, _ = jt.core._code_source_cache_stats()
        assert after_hits >= before_hits + 2, f"expected PyObject* cache hits, got {before_hits} -> {after_hits}"
        expected = np.arange(1024, dtype=np.float32) * 2.0 + 1.0
        np.testing.assert_allclose(y0.numpy(), expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(y2.numpy(), expected, rtol=1e-5, atol=1e-5)

        # Invalid arguments still fall back to jt.ops.code and report help(jt.ops.code)
        with pytest.raises(Exception) as exc_info:
            jt.code("bad_shape", "bad_dtype")
        assert "help(jt.ops.code)" in str(exc_info.value)


def test_l1_compile_code_handle_scalars_multi_out_and_grad():
    _require_cuda()
    kernel = jt.compile_code(
        cuda_src="""
        __global__ static void affine_fwd_k(
            const in0_type* __restrict__ x,
            out0_type* __restrict__ y,
            int64_t n,
            float a,
            float b
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = (out0_type)(a * (float)x[i] + b);
        }
        int64_t n = in0->num;
        affine_fwd_k<<<(n + 255) / 256, 256>>>(in0_p, out0_p, n, (float)alpha, (float)beta);
        CHECK(0 == cudaGetLastError());
        """,
        cuda_grad_src=["""
        __global__ static void affine_bwd_k(
            const in1_type* __restrict__ dy,
            out0_type* __restrict__ dx,
            int64_t n,
            float a
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) dx[i] = (out0_type)(a * (float)dy[i]);
        }
        int64_t n = in0->num;
        affine_bwd_k<<<(n + 255) / 256, 256>>>(in1_p, out0_p, n, (float)alpha);
        CHECK(0 == cudaGetLastError());
        """],
        scalar_names=("alpha", "beta"),
    )
    with jt.flag_scope(use_cuda=1):
        x_np = np.linspace(-2.0, 2.0, 513, dtype=np.float32)
        for alpha, beta in ((1.5, -0.25), (-3.0, 4.0), (0.5, 0.0)):
            x = jt.array(x_np)
            y = kernel(x.shape, x.dtype, [x], scalars=(alpha, beta))
            g = jt.grad(y.sum(), x)
            np.testing.assert_allclose(y.numpy(), alpha * x_np + beta, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g.numpy(), np.full_like(x_np, alpha), rtol=1e-5, atol=1e-5)

        # Multi-output handle
        pair_k = jt.compile_code(
            cuda_src="""
            __global__ static void pair_k(@ARGS_DEF) {
                @PRECALC
                int i = threadIdx.x + blockIdx.x * blockDim.x;
                if (i < in0_shape0) {
                    @out0(i) = @in0(i) + (in0_type)1.0f;
                    @out1(i) = @in0(i) * (in0_type)3.0f;
                }
            }
            pair_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
            """,
        )
        x = jt.array(x_np)
        o0, o1 = pair_k([x.shape, x.shape], [x.dtype, x.dtype], [x])
        np.testing.assert_allclose(o0.numpy(), x_np + 1.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(o1.numpy(), x_np * 3.0, rtol=1e-5, atol=1e-5)


def test_l2_compile_cuda_kernel_nvrtc_and_cuda_launch_op():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    fwd_k = jt.compile_cuda_kernel(
        source=r"""
        extern "C" __global__ void saxpy_nvrtc(
            const float* __restrict__ x,
            const float* __restrict__ y,
            float* __restrict__ out,
            int64_t n,
            float alpha
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) out[i] = alpha * x[i] + y[i];
        }
        """,
        name="saxpy_nvrtc",
        scalar_types=("i64", "f32"),
    )
    assert fwd_k.sm_arch > 0

    bwd_k = jt.compile_cuda_kernel(
        source=r"""
        extern "C" __global__ void saxpy_bwd_nvrtc(
            const float* __restrict__ dout,
            float* __restrict__ dx,
            float* __restrict__ dy,
            int64_t n,
            float alpha
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                float g = dout[i];
                dx[i] = alpha * g;
                dy[i] = g;
            }
        }
        """,
        name="saxpy_bwd_nvrtc",
        scalar_types=("i64", "f32"),
    )

    def _saxpy_grad(saved_inputs, saved_outputs, grad_out):
        x, y = saved_inputs
        n = int(x.numel())
        return bwd_k(
            grid=((n + 255) // 256,),
            block=(256,),
            inputs=[grad_out],
            outputs=[(x.shape, x.dtype), (y.shape, y.dtype)],
            scalars=(n, 2.5),
        )

    diff_k = jt.compile_cuda_kernel(
        source=r"""
        extern "C" __global__ void saxpy_nvrtc(
            const float* __restrict__ x,
            const float* __restrict__ y,
            float* __restrict__ out,
            int64_t n,
            float alpha
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) out[i] = alpha * x[i] + y[i];
        }
        """,
        name="saxpy_nvrtc",
        scalar_types=("i64", "f32"),
        grad_fn=_saxpy_grad,
    )

    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(77)
        x_np = rng.standard_normal(4099).astype(np.float32)
        y_np = rng.standard_normal(4099).astype(np.float32)
        x = jt.array(x_np)
        y = jt.array(y_np)
        n = x_np.size
        out = diff_k(
            grid=((n + 255) // 256,),
            block=(256,),
            inputs=[x, y],
            outputs=(x.shape, x.dtype),
            scalars=(n, 2.5),
        )
        gx, gy = jt.grad((out * jt.array(y_np)).sum(), [x, y])
        np.testing.assert_allclose(out.numpy(), 2.5 * x_np + y_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gx.numpy(), 2.5 * y_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gy.numpy(), y_np, rtol=1e-5, atol=1e-5)

        # Explicit params reordering + BF16 prelude test
        bf16_k = jt.compile_cuda_kernel(
            source=r"""
            extern "C" __global__ void bf16_double_k(
                bfloat16* __restrict__ out,
                const bfloat16* __restrict__ x,
                int64_t n
            ) {
                int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n) out[i] = bfloat16((float)x[i] * 2.0f);
            }
            """,
            name="bf16_double_k",
        )
        xb = jt.array(x_np[:256]).bfloat16()
        yb = bf16_k(
            grid=(1,),
            block=(256,),
            inputs=[xb],
            outputs=(xb.shape, xb.dtype),
            params=[("out", 0), ("in", 0), ("i64", 256)],
        )
        np.testing.assert_allclose(yb.float32().numpy(), xb.float32().numpy() * 2.0, rtol=1e-2, atol=1e-2)

    # Syntax error reports NVRTC log cleanly
    with pytest.raises(Exception) as exc_info:
        jt.compile_cuda_kernel(
            source='extern "C" __global__ void bad_k() { undeclared_symbol(); }',
            name="bad_k",
        )
    assert "NVRTC compilation failed" in str(exc_info.value)


@pytest.mark.parametrize("policy", ["strict", "fast", "backend"])
def test_nvrtc_flat_code_matches_nvcc_subnormal_bits(policy):
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    src = """
    __global__ static void scale(const float* x, float* y, int64_t n, float a) {
        int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n) y[i] = x[i] * a;
    }
    const int64_t n = out0->num;
    if (n) scale<<<(n + 31) / 32, 32>>>(in0_p, out0_p, n, data["a"]);
    """
    with jt.flag_scope(use_cuda=1, cuda_kernel_math=policy):
        x = jt.array(np.array([2.0**-126, -2.0**-126, 1.0], np.float32))

        def bits(source):
            y = jt.code(x.shape, x.dtype, [x], data={"a": 0.5}, cuda_src=source)
            return y.numpy().view(np.uint32)

        # Changing use_nvrtc alone can reuse an already compiled CodeOp.
        before = jt.core._nvrtc_code_stats()[2]
        with jt.flag_scope(use_nvrtc=0):
            reference = bits(src.replace("scale", "scale_nvcc"))
        assert jt.core._nvrtc_code_stats()[2] == before
        with jt.flag_scope(use_nvrtc=1):
            actual = bits(src)
        np.testing.assert_array_equal(actual, reference)
        assert jt.core._nvrtc_code_stats()[2] - before == int(policy != "backend")


def test_nvrtc_flat_code_refreshes_float_arguments():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    src = """
    __global__ static void affine(const float* x, float* y, int64_t size, float a, float b) {
        int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < size) y[i] = fmaf(a, x[i], b);
    }
    const int64_t count = out0->num;
    if (count) affine<<<(count + 63) / 64, 64>>>(in0_p, out0_p, count, data["a"], data["b"]);
    """
    with jt.flag_scope(use_cuda=1, use_nvrtc=1):
        before = jt.core._nvrtc_code_stats()
        for n, a, b in [(65, .25, -1.5), (0, 1., 0.), (129, -.5, .125)]:
            x = np.arange(n, dtype=np.float32)
            y = jt.code(x.shape, "float32", [jt.array(x)], data={"b": b, "a": a}, cuda_src=src)
            np.testing.assert_array_equal(y.numpy(), x * a + b)
        after = jt.core._nvrtc_code_stats()
        assert after[0] - before[0] <= 1
        assert after[2] - before[2] == 2
        assert after[3] == before[3]

        # A double requires a different launch ABI and must stay on nvcc.
        other = src.replace("float a", "double a").replace("fmaf(a,", "fmaf(float(a),")
        z = jt.code(x.shape, "float32", [jt.array(x)], data={"a": a, "b": b}, cuda_src=other)
        np.testing.assert_array_equal(z.numpy(), x * a + b)
        # Do not drop host-side arithmetic when binding a data key.
        scaled = src.replace('data["a"]', '2 * data["a"]')
        z = jt.code(x.shape, "float32", [jt.array(x)], data={"a": a, "b": b}, cuda_src=scaled)
        np.testing.assert_array_equal(z.numpy(), x * (2 * a) + b)
        assert jt.core._nvrtc_code_stats()[2:] == after[2:]


def test_nvrtc_flat_interpolation_reuses_two_input_kernel():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    src = """
    __global__ static void blend(const float* x, const float* y, float* z, int64_t n, float w) {
        int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n) z[i] = fmaf(w, __fsub_rn(y[i], x[i]), x[i]);
    }
    const int64_t n = out0->num;
    if (n) blend<<<(n + 31) / 32, 32>>>(in0_p, in1_p, out0_p, n, data["weight"]);
    """
    with jt.flag_scope(use_cuda=1, use_nvrtc=1):
        x = jt.array([.07, -.07], dtype="float32")
        y = jt.array([-.4, .4], dtype="float32")
        before = jt.core._nvrtc_code_stats()
        # For w=.1, rounding the product before adding x changes the last bit.
        for weight, expected in [(.1, .023), (.25, -.0475)]:
            z = jt.code(x.shape, x.dtype, [x, y], data={"weight": weight}, cuda_src=src)
            np.testing.assert_array_equal(z.numpy(), np.array([expected, -expected], np.float32))
        after = jt.core._nvrtc_code_stats()
        assert after[0] - before[0] <= 1
        assert after[2] - before[2] == 2
        assert after[3] == before[3]


def test_nvrtc_flat_independent_float_coefficients():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    src = """
    __global__ static void accumulate(const float* x, const float* y, float* z,
                                      int64_t n, float a, float b) {
        int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n) z[i] = fmaf(b, __fmul_rn(y[i], y[i]), __fmul_rn(a, x[i]));
    }
    const int64_t n = out0->num;
    if (n) accumulate<<<(n + 63) / 64, 64>>>(in0_p, in1_p, out0_p, n, data["a"], data["b"]);
    """
    with jt.flag_scope(use_cuda=1, use_nvrtc=1):
        x = jt.array([.00049, 0.], dtype="float32")
        y = jt.array([-.4, 1.], dtype="float32")
        before = jt.core._nvrtc_code_stats()
        # The first case distinguishes fmaf from a split multiply and add.
        # In the second, a rounds to 1 in FP32 but b must stay nonzero.
        cases = [(.999, .00064951), (1 - 2**-26, .0004900024)]
        # Queue both calls before materializing either result.
        outputs = [jt.code(x.shape, x.dtype, [x, y], data={"a": a, "b": 1 - a}, cuda_src=src)
                   for a, _ in cases]
        for z, (a, expected) in zip(outputs, cases):
            np.testing.assert_array_equal(z.numpy(), np.array([expected, 1 - a], np.float32))
        after = jt.core._nvrtc_code_stats()
        assert after[0] - before[0] <= 1
        assert after[2] - before[2] == 2
        assert after[3] == before[3]


def test_l2_transparent_auto_nvrtc_for_code_op_and_nvcc_fallback():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    # 1. Qualifying 2D dim3 @ARGS_DEF/@ARGS jt.code with backward -> auto-NVRTC!
    fwd_src = """
    __global__ static void auto_nvrtc_mul_2d(@ARGS_DEF) {
        @PRECALC
        int i = blockIdx.y * blockDim.y + threadIdx.y;
        int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < in0_shape0 && j < in0_shape1) {
            @out0(i, j) = @in0(i, j) * @in1(i, j) + @in0(i, j);
        }
    }
    auto_nvrtc_mul_2d<<<dim3((in0_shape1 + 15) / 16, (in0_shape0 + 15) / 16), dim3(16, 16)>>>(@ARGS);
    CHECK(0 == cudaGetLastError());
    """
    grad0_src = """
    __global__ static void auto_nvrtc_mul_2d_g0(@ARGS_DEF) {
        @PRECALC
        int i = blockIdx.y * blockDim.y + threadIdx.y;
        int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < in0_shape0 && j < in0_shape1) {
            @out0(i, j) = @dout(i, j) * (@in1(i, j) + (in0_type)1.0f);
        }
    }
    auto_nvrtc_mul_2d_g0<<<dim3((in0_shape1 + 15) / 16, (in0_shape0 + 15) / 16), dim3(16, 16)>>>(@ARGS);
    """

    rng = np.random.default_rng(123)
    a_np = rng.standard_normal((37, 53)).astype(np.float32)
    b_np = rng.standard_normal((37, 53)).astype(np.float32)

    with jt.flag_scope(use_cuda=1, use_nvrtc=1):
        before = jt.core._nvrtc_code_stats()
        a = jt.array(a_np)
        b = jt.array(b_np)
        out = jt.code(a.shape, a.dtype, [a, b], cuda_src=fwd_src, cuda_grad_src=[grad0_src, ""])
        ga = jt.grad(out.sum(), a)
        out_nvrtc = out.numpy()
        ga_nvrtc = ga.numpy()
        after = jt.core._nvrtc_code_stats()
        assert after[2] >= before[2] + 2, f"expected >=2 NVRTC CodeOp launches (fwd+bwd), got {before} -> {after}"

    with jt.flag_scope(use_cuda=1, use_nvrtc=0):
        a2 = jt.array(a_np)
        b2 = jt.array(b_np)
        out2 = jt.code(a2.shape, a2.dtype, [a2, b2], cuda_src=fwd_src, cuda_grad_src=[grad0_src, ""])
        ga2 = jt.grad(out2.sum(), a2)
        np.testing.assert_allclose(out_nvrtc, out2.numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ga_nvrtc, ga2.numpy(), rtol=1e-6, atol=1e-6)

    # 2. Non-qualifying jt.code (compile_options FLAGS:) silently falls back to nvcc!
    with jt.flag_scope(use_cuda=1, use_nvrtc=1):
        a3 = jt.array(np.ones(16, dtype=np.float32))
        y3 = jt.code(
            a3.shape, a3.dtype, [a3],
            cuda_src="""
            __global__ static void flag_fb_k(@ARGS_DEF) {
                @PRECALC
                int i = threadIdx.x + blockIdx.x * blockDim.x;
                if (i < in0_shape0) @out0(i) = @in0(i) * (in0_type)MY_SCALE_VAL;
            }
            flag_fb_k<<<1, 32>>>(@ARGS);
            """,
        )
        y3.compile_options = {"FLAGS: -DMY_SCALE_VAL=7.0f": 1}
        np.testing.assert_allclose(y3.numpy(), np.full(16, 7.0, dtype=np.float32), rtol=1e-5, atol=1e-5)


def test_l3_channel_bias_varying_batch_and_topk_cached_templates():
    _require_cuda()
    rng = np.random.default_rng(456)
    with jt.flag_scope(use_cuda=1):
        # Varying batch sizes on channel_bias should work smoothly without error
        for batch in (2, 5, 3):
            x_np = rng.standard_normal((batch, 16, 8, 8)).astype(np.float32)
            b_np = rng.standard_normal((16,)).astype(np.float32)
            x = jt.array(x_np)
            b = jt.array(b_np)
            from jittor.backends.cuda.kernels.nn.channel_bias_cuda import _channel_bias_cuda_cls
            y = _channel_bias_cuda_cls(16, 64)()(x, b)
            gx, gb = jt.grad(y.sum(), [x, b])
            np.testing.assert_allclose(y.numpy(), x_np + b_np[None, :, None, None], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(gx.numpy(), np.ones_like(x_np), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(gb.numpy(), np.full(16, float(batch * 64), dtype=np.float32), rtol=1e-4, atol=1e-4)

        # Cached topk templates across small-row, warp-select, and 1-pass paths
        from jittor.backends.cuda.kernels.misc.topk_cuda import wide_topk_cuda
        for shape, k in (((32, 32), 4), ((40, 256), 8), ((8, 512), 16)):
            arr = rng.standard_normal(shape).astype(np.float32)
            vals, idx = wide_topk_cuda(jt.array(arr), k, largest=True, sorted=True)
            ref = np.sort(arr, axis=-1)[:, ::-1][:, :k]
            np.testing.assert_allclose(vals.numpy(), ref, rtol=1e-5, atol=1e-5)
            assert idx.shape == (shape[0], k)


def test_compile_code_generator_inputs_lifetime():
    """Generator yielding fresh temporary Vars must stay alive through CodeOp construction."""
    handle = jt.compile_code(
        cpu_src="""
        for (int i = 0; i < in0_shape0; i++)
            @out0(i) = @in0(i) + @in1(i);
        """,
        cuda_src="""
        __global__ static void gen_add_k(@ARGS_DEF) {
            @PRECALC
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i < in0_shape0) @out0(i) = @in0(i) + @in1(i);
        }
        gen_add_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
        """,
    )
    a_np = np.arange(64, dtype=np.float32)
    b_np = np.arange(64, dtype=np.float32) * 2.0 + 1.0

    with jt.flag_scope(use_cuda=0):
        out_cpu = handle(
            [64], "float32",
            (jt.array(arr) * 1.0 for arr in (a_np, b_np)),
        )
        np.testing.assert_allclose(out_cpu.numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)

    if _test_capability.check_accelerator("cuda", backend=jt).enabled:
        with jt.flag_scope(use_cuda=1):
            out_cuda = handle(
                [64], "float32",
                (jt.array(arr) * 1.0 for arr in (a_np, b_np)),
            )
            np.testing.assert_allclose(out_cuda.numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)


def test_compile_code_zero_input_placement_and_data_isolation():
    """Zero-input handle with both CPU and CUDA sources must never reuse a CPU entry on CUDA."""
    _require_cuda()
    handle = jt.compile_code(
        cpu_src="""
        for (int i = 0; i < out0_shape0; i++)
            @out0(i) = (out0_type)(10.0f + data["bias"]);
        """,
        cuda_src="""
        __global__ static void zero_in_fill_k(out0_type* __restrict__ out0_p, int64_t n, float bias) {
            int64_t i = (int64_t)threadIdx.x + (int64_t)blockIdx.x * blockDim.x;
            if (i < n) out0_p[i] = (out0_type)(20.0f + bias);
        }
        zero_in_fill_k<<<(out0_shape0 + 255) / 256, 256>>>(out0_p, (int64_t)out0_shape0, (float)data["bias"]);
        """,
    )
    with jt.flag_scope(use_cuda=1):
        with _placement_scope(0, 0):
            y_cpu = handle([32], "float32", [], data={"bias": 1.0})
        with _placement_scope(1, 0):
            y_cuda = handle([32], "float32", [], data={"bias": 1.0})
            y_cuda_b = handle([32], "float32", [], data={"bias": 5.0})
        np.testing.assert_allclose(y_cpu.numpy(), np.full(32, 11.0, dtype=np.float32))
        np.testing.assert_allclose(y_cuda.numpy(), np.full(32, 21.0, dtype=np.float32))
        np.testing.assert_allclose(y_cuda_b.numpy(), np.full(32, 25.0, dtype=np.float32))

    # Also test zero-input handle WITHOUT data (uses CodeEntrySlot) across CPU/CUDA placements.
    slot_handle = jt.compile_code(
        cpu_src="""
        for (int i = 0; i < out0_shape0; i++)
            @out0(i) = (out0_type)101.0f;
        """,
        cuda_src="""
        __global__ static void zero_in_slot_k(@ARGS_DEF) {
            @PRECALC
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i < out0_shape0) @out0(i) = (out0_type)202.0f;
        }
        zero_in_slot_k<<<(out0_shape0 + 255) / 256, 256>>>(@ARGS);
        """,
    )
    with jt.flag_scope(use_cuda=1):
        with _placement_scope(0, 0):
            s_cpu = slot_handle([32], "float32", [])
        np.testing.assert_allclose(s_cpu.numpy(), np.full(32, 101.0, dtype=np.float32))
        with _placement_scope(1, 0):
            s_cuda = slot_handle([32], "float32", [])
        np.testing.assert_allclose(s_cuda.numpy(), np.full(32, 202.0, dtype=np.float32))


def test_auto_nvrtc_index_t_matches_standard_jit():
    """Auto-NVRTC must honor the JIT key's index_t width (int32 for small tensors)."""
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    src_nvrtc = """
    __global__ static void sizeof_index_nvrtc_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < out0_shape0) @out0(i) = (out0_type)sizeof(index_t);
    }
    sizeof_index_nvrtc_k<<<1, 32>>>(@ARGS);
    """
    src_nvcc = """
    __global__ static void sizeof_index_nvcc_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < out0_shape0) @out0(i) = (out0_type)sizeof(index_t);
    }
    sizeof_index_nvcc_k<<<1, 32>>>(@ARGS);
    """
    with jt.flag_scope(use_cuda=1, use_nvrtc=1):
        before = jt.core._nvrtc_code_stats()
        x = jt.ones([16], dtype="float32")
        y_nvrtc = jt.code(x.shape, "int32", [x], cuda_src=src_nvrtc).numpy()
        after = jt.core._nvrtc_code_stats()
        assert after[2] >= before[2] + 1

    with jt.flag_scope(use_cuda=1, use_nvrtc=0):
        before_nvcc = jt.core._nvrtc_code_stats()
        x2 = jt.ones([16], dtype="float32")
        y_nvcc = jt.code(x2.shape, "int32", [x2], cuda_src=src_nvcc).numpy()
        after_nvcc = jt.core._nvrtc_code_stats()
        assert after_nvcc[2] == before_nvcc[2]

    np.testing.assert_array_equal(y_nvrtc, y_nvcc)
    np.testing.assert_array_equal(y_nvrtc, np.full(16, 4, dtype=np.int32))


def test_compile_code_mutable_inputs_and_flags_isolation():
    """Mutable input lists cleared during scalar conversion stay alive; FLAGS isolate JIT keys."""
    _require_cuda()
    handle = jt.compile_code(
        cuda_src="""
        __global__ static void mut_scale_k(
            const in0_type* __restrict__ x,
            out0_type* __restrict__ y,
            int64_t n,
            float s
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = (out0_type)((float)x[i] * s);
        }
        int64_t n = in0->num;
        mut_scale_k<<<(n + 255) / 256, 256>>>(in0_p, out0_p, n, (float)scale);
        """,
        scalar_names=("scale",),
    )
    with jt.flag_scope(use_cuda=1):
        src_arr = np.arange(32, dtype=np.float32) + 1.0
        inp_holder = jt.array(src_arr) * 1.0
        inputs_list = [inp_holder]
        scalars_list = []

        class _MutatingScalar:
            def __float__(self):
                inputs_list.clear()
                scalars_list.clear()
                inp_holder.assign(jt.zeros([32], dtype="float32"))
                return 3.0

        scalars_list.append(_MutatingScalar())
        scalars_list.append(2.0)

        # Also cover mutating data dict during __float__ conversion.
        data_dict = {}

        class _MutatingDataVal:
            def __float__(self):
                data_dict.pop("k", None)
                return 1.0

        data_dict["k"] = _MutatingDataVal()
        y = handle([32], "float32", inputs_list, scalars=scalars_list, data=data_dict)
        np.testing.assert_allclose(y.numpy(), src_arr * 3.0, rtol=1e-5, atol=1e-5)

        # Identical source with distinct compile_options FLAGS (including -DFLAGS=7)
        # must not share a JIT key and must not pollute macro definitions.
        flag_src = """
        __global__ static void flag_iso_k(@ARGS_DEF) {
            @PRECALC
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i < in0_shape0) @out0(i) = @in0(i) * (in0_type)FLAGS;
        }
        flag_iso_k<<<1, 32>>>(@ARGS);
        """
        a = jt.ones([16], dtype="float32")
        o1 = jt.code(a.shape, a.dtype, [a], cuda_src=flag_src)
        o1.compile_options = {"FLAGS: -DFLAGS=7.0f": 1}
        o2 = jt.code(a.shape, a.dtype, [a], cuda_src=flag_src)
        o2.compile_options = {"FLAGS: -DFLAGS=11.0f": 1}
        np.testing.assert_allclose(o1.numpy(), np.full(16, 7.0, dtype=np.float32), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(o2.numpy(), np.full(16, 11.0, dtype=np.float32), rtol=1e-5, atol=1e-5)


def test_compile_cuda_kernel_handle_reuse_and_multigpu_context():
    """Repeated compile_cuda_kernel reuses handle ID; multi-GPU launch binds target device context."""
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    src = r"""
    extern "C" __global__ void add_const_nvrtc_reuse(
        const float* __restrict__ x,
        float* __restrict__ out,
        int64_t n
    ) {
        int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) out[i] = x[i] + 3.0f;
    }
    """
    k1 = jt.compile_cuda_kernel(source=src, name="add_const_nvrtc_reuse", scalar_types=("i64",))
    k2 = jt.compile_cuda_kernel(source=src, name="add_const_nvrtc_reuse", scalar_types=("i64",))
    assert k1._handle_id == k2._handle_id

    if jt.get_device_count() >= 2:
        with jt.flag_scope(use_cuda=1):
            with jt.flag_scope(device_id=1):
                x1 = jt.array(np.arange(64, dtype=np.float32))
                x1.sync()
            with jt.flag_scope(device_id=0):
                y1 = k1(grid=(1,), block=(64,), inputs=[x1], outputs=(x1.shape, x1.dtype), scalars=(64,))
            assert int(y1.device_id) == 1
            np.testing.assert_allclose(y1.numpy(), np.arange(64, dtype=np.float32) + 3.0, rtol=1e-5, atol=1e-5)
