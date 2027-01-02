"""Tests for structured CodeOp Auto-NVRTC fallback diagnostics and lexical splitting.

Covers:
- Pure source-level dry-run analysis via `jt.core._nvrtc_code_explain_source`
  (runs deterministically on both CPU-only and CUDA builds without a GPU).
- Live unexecuted CodeOp inspection via `jt.core._nvrtc_code_explain_var`
  (zero compile/execute side effects).
- Thread-safe fallback reason recording via `jt.core._nvrtc_code_last_fallback`.
- CUDA-guarded end-to-end Auto-NVRTC execution with leading comments, helpers,
  and nvcc fallback verification.
"""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability as _test_capability


def _require_cuda():
    if not _test_capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")


def _explain_source(cuda_src, cuda_header="", in_dims=(1,), in_dtypes=("float32",),
                    out_dims=(1,), out_dtypes=("float32",)):
    res = jt.core._nvrtc_code_explain_source(
        cuda_header, cuda_src, list(in_dims), list(in_dtypes), list(out_dims), list(out_dtypes)
    )
    assert isinstance(res, list) and len(res) == 2
    return tuple(res)


# ---------------------------------------------------------------------------
# Pure source-level tests (run on BOTH CPU-only and CUDA builds)
# ---------------------------------------------------------------------------


def test_explain_source_qualifying_1d_and_2d():
    src_1d = """
    __global__ static void scale_1d(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i) * (in0_type)2.0f;
    }
    scale_1d<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
    """
    assert _explain_source(src_1d) == ("nvrtc", "")

    src_2d = """
    __global__ static void mul_2d(@ARGS_DEF) {
        @PRECALC
        int i = blockIdx.y * blockDim.y + threadIdx.y;
        int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < in0_shape0 && j < in0_shape1) {
            @out0(i, j) = @in0(i, j) * @in1(i, j);
        }
    }
    mul_2d<<<dim3((in0_shape1 + 15) / 16, (in0_shape0 + 15) / 16), dim3(16, 16)>>>(@ARGS);
    CHECK(0 == cudaGetLastError());
    """
    assert _explain_source(
        src_2d,
        in_dims=(2, 2),
        in_dtypes=("float32", "float32"),
        out_dims=(2,),
        out_dtypes=("float32",),
    ) == ("nvrtc", "")


def test_explain_source_leading_comments_braces_in_literals_and_crlf():
    src = (
        "// Leading line comment mentioning __global__ void fake_k() {}\r\n"
        "/* Multi-line block comment with { unmatched braces } and cub:: and #include */\r\n"
        "__global__ static void comment_lit_k(@ARGS_DEF) {\r\n"
        "    @PRECALC\r\n"
        "    // Comment with } brace\r\n"
        "    /* Block comment with { brace */\r\n"
        "    const char* s = \"}}} string with braces {{{\";\r\n"
        "    char c = '}';\r\n"
        "    char q = '\\'';\r\n"
        "    const char* raw = R\"tag( } { )tag\";\r\n"
        "    int limit = 1'000'000;\r\n"
        "    (void)s; (void)c; (void)q; (void)raw; (void)limit;\r\n"
        "    int i = threadIdx.x + blockIdx.x * blockDim.x;\r\n"
        "    if (i < in0_shape0) @out0(i) = @in0(i) + (in0_type)1.0f;\r\n"
        "}\r\n"
        "// Trailing comment before launch\r\n"
        "comment_lit_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);\r\n"
    )
    assert _explain_source(src) == ("nvrtc", "")


def test_explain_source_device_helpers_and_qualifiers():
    src_static_dev = """
    // Helper with static __device__
    static __device__ float sq_helper(float x) {
        return x * x;
    }
    inline __device__ float shift_helper(float x) {
        return x + 1.0f;
    }
    static __global__ __launch_bounds__(256) void helper_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = shift_helper(sq_helper(@in0(i)));
    }
    helper_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
    """
    assert _explain_source(src_static_dev) == ("nvrtc", "")


def test_explain_source_flat_path_and_math_policy():
    flat_src = """
    // Flat elementwise kernel with leading comment
    __global__ static void flat_scale(const float* x, float* y, int64_t n, float a) {
        int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n) y[i] = x[i] * a;
    }
    // Host launch comment
    const int64_t n = out0->num;
    if (n) flat_scale<<<(n + 31) / 32, 32>>>(in0_p, out0_p, n, data["a"]);
    """
    with jt.flag_scope(cuda_kernel_math="strict"):
        assert _explain_source(flat_src) == ("nvrtc", "")
    with jt.flag_scope(cuda_kernel_math="backend"):
        backend, reason = _explain_source(flat_src)
        assert backend == "nvcc"
        assert "math policy" in reason

    # Non-float32 input violates flat preconditions
    backend, reason = _explain_source(flat_src, in_dtypes=("float16",), out_dtypes=("float32",))
    assert backend == "nvcc"
    assert "flat path requires" in reason


@pytest.mark.parametrize(
    "construct,snippet",
    [
        ("#include", "#include <stdio.h>\n"),
        ("cub::", "int v = cub::WarpReduce<int>::TempStorage;\n"),
        ("template", "template <typename T> __device__ T id(T x) { return x; }\n"),
        ("printf(", "printf(\"%d\\n\", 1);\n"),
        ("cudaMemcpy", "cudaMemcpy(out0_p, in0_p, 4, cudaMemcpyDeviceToDevice);\n"),
    ],
)
def test_explain_source_disallowed_constructs(construct, snippet):
    src = f"""
    {snippet}
    __global__ static void disallowed_k(@ARGS_DEF) {{
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }}
    disallowed_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
    """
    backend, reason = _explain_source(src)
    assert backend == "nvcc"
    assert f"'{construct}'" in reason, f"expected construct {construct!r} in {reason!r}"
    assert "disallowed construct" in reason


def test_explain_source_host_launch_and_args_failures():
    # 1a. Simple host local integer variable is now eligible for Auto-NVRTC
    simple_local = """
    __global__ static void multi_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    int n = in0_shape0;
    multi_k<<<(n + 255) / 256, 256>>>(@ARGS);
    """
    backend, reason = _explain_source(simple_local)
    assert backend == "nvrtc"
    assert reason == ""

    # 1b. Unsupported host mutation statement before launch falls back to nvcc
    multi_stmt = """
    __global__ static void multi_mut_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    int n = in0_shape0;
    n += 1;
    multi_mut_k<<<(n + 255) / 256, 256>>>(@ARGS);
    """
    backend, reason = _explain_source(multi_stmt)
    assert backend == "nvcc"
    assert "<<<grid, block[, smem]>>>" in reason

    # 2. Static host variable before launch must NOT be lifted as device code
    static_host = """
    __global__ static void static_host_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    static int n = in0_shape0;
    static_host_k<<<(n + 255) / 256, 256>>>(@ARGS);
    """
    backend, reason = _explain_source(static_host)
    assert backend == "nvcc"
    assert "<<<grid, block[, smem]>>>" in reason

    # 3. @ARGS_DEF present, but @ARGS missing completely
    missing_args = """
    __global__ static void missing_args_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    missing_args_k<<<(in0_shape0 + 255) / 256, 256>>>(in0_p, out0_p);
    """
    backend, reason = _explain_source(missing_args)
    assert backend == "nvcc"
    assert "@ARGS_DEF" in reason and "@ARGS" in reason

    # 4. @ARGS present, but extra argument breaks exact signature match
    mismatched_args = """
    __global__ static void mismatch_k(@ARGS_DEF, int extra) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i) + (in0_type)extra;
    }
    mismatch_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS, 1);
    """
    backend, reason = _explain_source(mismatched_args)
    assert backend == "nvcc"
    assert "launch arguments do not match" in reason

    # 5. Unsupported trailing statement after kernel launch
    trailing = """
    __global__ static void trailing_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    trailing_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
    cudaDeviceSynchronize();
    """
    backend, reason = _explain_source(trailing)
    assert backend == "nvcc"
    assert "trailing statements" in reason

    # 6. Unparseable launch dimensions
    bad_dims = """
    __global__ static void bad_dims_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    bad_dims_k<<<compute_grid(), 256>>>(@ARGS);
    """
    backend, reason = _explain_source(bad_dims)
    assert backend == "nvcc"
    assert "grid/block/smem" in reason

    # 7. Launched kernel name does not match any __global__ definition
    missing_def = """
    __global__ static void defined_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    other_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
    """
    backend, reason = _explain_source(missing_def)
    assert backend == "nvcc"
    assert "could not locate matching __global__ kernel definition 'other_k'" in reason


def test_explain_source_dtype_rank_and_io_limits():
    valid_src = """
    __global__ static void ok_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    ok_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
    """
    # Unsupported dtype
    backend, reason = _explain_source(valid_src, in_dtypes=("complex64",), out_dtypes=("complex64",))
    assert backend == "nvcc"
    assert "unsupported input/output dtype 'complex64'" in reason

    # Dynamic shape or rank > 8
    backend, reason = _explain_source(valid_src, in_dims=(-1,))
    assert backend == "nvcc"
    assert "dynamic shape or unsupported rank" in reason

    backend, reason = _explain_source(valid_src, in_dims=(9,))
    assert backend == "nvcc"
    assert "dynamic shape or unsupported rank" in reason

    # Exceeds input/output count limits
    backend, reason = _explain_source(
        valid_src,
        in_dims=tuple([1] * 25),
        in_dtypes=tuple(["float32"] * 25),
    )
    assert backend == "nvcc"
    assert "exceeds auto-NVRTC limits" in reason

    backend, reason = _explain_source(valid_src, out_dims=(), out_dtypes=())
    assert backend == "nvcc"
    assert "exceeds auto-NVRTC limits" in reason


def test_explain_var_cpu_and_invalid_vars():
    assert isinstance(jt.core._nvrtc_code_last_fallback(), str)

    with jt.flag_scope(use_cuda=0):
        x = jt.array(np.arange(8, dtype=np.float32))
        y = jt.code(
            x.shape,
            x.dtype,
            [x],
            cpu_src="""
            for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i) + 1.0f;
            """,
        )
        backend, reason = jt.core._nvrtc_code_explain_var(y)
        assert backend == "cpu"
        assert "CPU" in reason

        # Confirm _nvrtc_code_explain_var did not execute y, then execute and confirm
        # finished Var is rejected cleanly.
        np.testing.assert_allclose(y.numpy(), np.arange(8, dtype=np.float32) + 1.0)
        with pytest.raises(RuntimeError, match="unexecuted jt.code"):
            jt.core._nvrtc_code_explain_var(y)

        # Non-CodeOp Vars must raise a clear error
        with pytest.raises(RuntimeError, match="unexecuted jt.code"):
            jt.core._nvrtc_code_explain_var(x)
        z = x + 2.0
        with pytest.raises(RuntimeError, match="unexecuted jt.code"):
            jt.core._nvrtc_code_explain_var(z)


# ---------------------------------------------------------------------------
# CUDA-guarded end-to-end tests
# ---------------------------------------------------------------------------


def test_cuda_auto_nvrtc_leading_comments_and_helper_executes():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    src = """
    // Leading comment before helper & kernel (mentions __global__ void fake() {})
    /* Multi-line comment with { braces } */
    static __device__ float diag_sq_add(float v) {
        return v * v + 1.0f;
    }
    __global__ static void diag_comment_nvrtc_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) {
            @out0(i) = (out0_type)diag_sq_add((float)@in0(i));
        }
    }
    diag_comment_nvrtc_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS);
    """
    with jt.flag_scope(use_cuda=1, use_nvrtc=1):
        x_np = np.linspace(-3.0, 3.0, 257, dtype=np.float32)
        x = jt.array(x_np)
        y = jt.code(x.shape, x.dtype, [x], cuda_src=src)

        before = jt.core._nvrtc_code_stats()
        backend, reason = jt.core._nvrtc_code_explain_var(y)
        assert (backend, reason) == ("nvrtc", "")
        # Dry-run explain must NOT compile or launch the op
        assert jt.core._nvrtc_code_stats() == before

        out = y.numpy()
        after = jt.core._nvrtc_code_stats()
        assert after[2] >= before[2] + 1, f"expected Auto-NVRTC launch, got {before} -> {after}"
        np.testing.assert_allclose(out, x_np * x_np + 1.0, rtol=1e-5, atol=1e-5)


def test_cuda_fallback_diagnostics_flags_and_include():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    # 1. Custom compile_options FLAGS: -> nvcc with exact diagnostic reason
    flags_src = """
    __global__ static void diag_flags_fb_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i) * (in0_type)DIAG_SCALE_X;
    }
    diag_flags_fb_k<<<1, 32>>>(@ARGS);
    """
    with jt.flag_scope(use_cuda=1, use_nvrtc=1):
        a = jt.ones([16], dtype="float32")
        y = jt.code(a.shape, a.dtype, [a], cuda_src=flags_src)
        y.compile_options = {"FLAGS: -DDIAG_SCALE_X=5.0f": 1}
        assert tuple(jt.core._nvrtc_code_explain_var(y)) == (
            "nvcc",
            "custom compile_options FLAGS specified",
        )
        np.testing.assert_allclose(y.numpy(), np.full(16, 5.0, dtype=np.float32), rtol=1e-5, atol=1e-5)
        assert jt.core._nvrtc_code_last_fallback() == "custom compile_options FLAGS specified"

    # 2. Disallowed construct (#include) -> nvcc with exact construct name
    inc_header = "#include <cmath>\n"
    inc_src = """
    __global__ static void diag_inc_fb_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i) + (in0_type)2.0f;
    }
    diag_inc_fb_k<<<1, 32>>>(@ARGS);
    """
    with jt.flag_scope(use_cuda=1, use_nvrtc=1):
        a = jt.ones([16], dtype="float32")
        y = jt.code(a.shape, a.dtype, [a], cuda_header=inc_header, cuda_src=inc_src)
        assert tuple(jt.core._nvrtc_code_explain_var(y)) == (
            "nvcc",
            "source contains disallowed construct '#include'",
        )
        np.testing.assert_allclose(y.numpy(), np.full(16, 3.0, dtype=np.float32), rtol=1e-5, atol=1e-5)
        assert jt.core._nvrtc_code_last_fallback() == "source contains disallowed construct '#include'"

    # 3. use_nvrtc=0 -> explain_var reports disabled flag without compiling
    with jt.flag_scope(use_cuda=1, use_nvrtc=0):
        a = jt.ones([16], dtype="float32")
        y = jt.code(a.shape, a.dtype, [a], cuda_src=inc_src)
        assert tuple(jt.core._nvrtc_code_explain_var(y)) == (
            "nvcc",
            "use_nvrtc flag is disabled",
        )
