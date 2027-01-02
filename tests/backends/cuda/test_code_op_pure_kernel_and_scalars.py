"""Tests for Phase 2 jt.code pure NVRTC kernel DSL and expanded Auto-NVRTC.

Covers:
- Python 3.7 AST compatibility gate for ``python/jittor/_core/cuda_kernel_dsl.py``.
- Lexical ``__global__`` kernel detection & ``extern "C"`` source preparation.
- High-level DSL normalization helpers (``NamedOutputs``, ``params``, ``launch``,
  ``defines``/``debug`` NVRTC options).
- Expanded Auto-NVRTC ``CodeOp`` source analysis for ``compile_code`` scalar
  bindings (``const double x = scalar_args[i]; #line ...``), host local integer
  variables, flat pointer + scalar kernels, and strict ABI type-mismatch rejection.
- CUDA-guarded end-to-end execution:
  * ``jt.compile_code(..., scalar_names=...)`` hitting Auto-NVRTC (fwd + bwd)
  * ``jt.code`` with host local dim/block variables hitting Auto-NVRTC
  * ``run_cuda_kernel_code`` / ``_run_cuda_kernel_raw`` end-to-end (auto name +
    ``extern "C"``, ``launch="1d"`` + empty 0-element tensors, typed ``params``,
    ``scratch`` isolation, ``NamedOutputs``, ``defines``, ``debug=True``,
    ``float16``/``bfloat16`` comparison & compound ops, ``TensorView<T, D>``,
    and ``grad_fn`` including 2nd-order derivatives).
"""

import ast
import pathlib
import numpy as np
import pytest

import jittor as jt
from jittor._core.cuda_kernel_dsl import (
    NamedOutputs,
    _format_nvrtc_options,
    _normalize_params,
    _resolve_launch_config,
    _run_cuda_kernel_raw,
    clear_cuda_kernel_cache,
    detect_cuda_kernel_name,
    prepare_nvrtc_kernel_source,
    run_cuda_kernel_code,
)
from _helpers import capability as _test_capability


def _require_cuda():
    if not _test_capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")


def _explain_source(
    cuda_src,
    cuda_header="",
    in_dims=(1,),
    in_dtypes=("float32",),
    out_dims=(1,),
    out_dtypes=("float32",),
):
    res = jt.core._nvrtc_code_explain_source(
        cuda_header,
        cuda_src,
        list(in_dims),
        list(in_dtypes),
        list(out_dims),
        list(out_dtypes),
    )
    assert isinstance(res, list) and len(res) == 2
    return tuple(res)


# ---------------------------------------------------------------------------
# CPU-executable tests (run on BOTH CPU-only and CUDA builds)
# ---------------------------------------------------------------------------


def test_cuda_kernel_dsl_python37_ast_compatible():
    dsl_path = (
        pathlib.Path(__file__).resolve().parents[3]
        / "python"
        / "jittor"
        / "_core"
        / "cuda_kernel_dsl.py"
    )
    src = dsl_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(dsl_path), feature_version=(3, 7))
    assert isinstance(tree, ast.Module)


def test_detect_and_prepare_nvrtc_kernel_source():
    # 1. Plain __global__ kernel -> auto-detect + prepend extern "C"
    src_plain = """
    __global__ void scale_k(const float* x, float* y, int64_t n) {
        int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = x[i] * 2.0f;
    }
    """
    assert detect_cuda_kernel_name(src_plain) == "scale_k"
    prep, name = prepare_nvrtc_kernel_source(src_plain)
    assert name == "scale_k"
    assert 'extern "C" __global__ void scale_k(' in prep

    # 2. Comments, strings, raw strings, preprocessor lines, __device__ helpers,
    #    static __global__, and __launch_bounds__
    src_complex = (
        "// __global__ void fake_line_comment(float* a) {}\n"
        "/* __global__ void fake_block_comment(float* a) {} */\n"
        "#define FAKE_MACRO __global__ void fake_macro(float* a) {}\n"
        "static __device__ const char* fake_str() {\n"
        '    const char* s = "__global__ void fake_str_k(float* a) {}";\n'
        '    const char* r = R"tag(__global__ void fake_raw_k(float* a) {})tag";\n'
        "    int big = 1'000'000;\n"
        "    return big ? s : r;\n"
        "}\n"
        "static __device__ __forceinline__ float sq(float v) { return v * v; }\n"
        "static __global__ __launch_bounds__(256, 2) void real_entry_k(const float* x, float* y) {\n"
        "    int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
        "    y[i] = sq(x[i]);\n"
        "}\n"
    )
    assert detect_cuda_kernel_name(src_complex) == "real_entry_k"
    prep2, name2 = prepare_nvrtc_kernel_source(src_complex)
    assert name2 == "real_entry_k"
    assert 'extern "C" __global__ __launch_bounds__(256, 2) void real_entry_k(' in prep2
    # Helper's `static __device__` must NOT be touched!
    assert "static __device__ __forceinline__ float sq(" in prep2

    # 3. __global__ static void and void __global__ orders
    src_order1 = "__global__ static __launch_bounds__(128) void k_ord1(float* y) { y[0] = 1.0f; }"
    prep_o1, name_o1 = prepare_nvrtc_kernel_source(src_order1)
    assert name_o1 == "k_ord1"
    assert 'extern "C" __global__ __launch_bounds__(128) void k_ord1(' in prep_o1

    src_order2 = "static void __global__ k_ord2(float* y) { y[0] = 2.0f; }"
    prep_o2, name_o2 = prepare_nvrtc_kernel_source(src_order2)
    assert name_o2 == "k_ord2"
    assert 'extern "C" void __global__ k_ord2(' in prep_o2

    # 4. Already extern "C" -> no duplicate extern "C"
    src_ext = 'extern "C" __global__ void already_ext(float* y) { y[0] = 0.0f; }'
    prep_ext, name_ext = prepare_nvrtc_kernel_source(src_ext)
    assert name_ext == "already_ext"
    assert prep_ext.count('extern "C"') == 1

    # 5. Inside extern "C" { ... } block -> no duplicate extern "C", strips static
    src_block = 'extern "C" {\nstatic __global__ void in_block_k(float* y) { y[0] = 0.0f; }\n}'
    prep_blk, name_blk = prepare_nvrtc_kernel_source(src_block)
    assert name_blk == "in_block_k"
    assert prep_blk.count('extern "C"') == 1
    assert "static " not in prep_blk

    # 6. Forward declaration + definition of same kernel -> 1 unique kernel, both prepared
    src_fwd = (
        "static __global__ void fwd_def_k(float* y);\n"
        "static __global__ void fwd_def_k(float* y) { y[0] = 3.0f; }\n"
    )
    assert detect_cuda_kernel_name(src_fwd) == "fwd_def_k"
    prep_fwd, _ = prepare_nvrtc_kernel_source(src_fwd)
    assert prep_fwd.count('extern "C" __global__ void fwd_def_k(') == 2
    assert "static " not in prep_fwd

    # 7. Multiple distinct __global__ kernels -> ValueError unless kernel_name specified
    src_multi = (
        "__global__ void k_a(float* y) { y[0] = 1.0f; }\n"
        "__global__ void k_b(float* y) { y[0] = 2.0f; }\n"
    )
    with pytest.raises(ValueError, match="Multiple __global__"):
        detect_cuda_kernel_name(src_multi)
    prep_kb, name_kb = prepare_nvrtc_kernel_source(src_multi, kernel_name="k_b")
    assert name_kb == "k_b"
    assert 'extern "C" __global__ void k_b(' in prep_kb
    assert 'extern "C" __global__ void k_a(' not in prep_kb

    # 8. Missing kernel / template kernel errors
    with pytest.raises(ValueError, match="Could not detect"):
        detect_cuda_kernel_name("__device__ float only_helper(float x) { return x; }")
    with pytest.raises(ValueError, match="Could not find"):
        prepare_nvrtc_kernel_source(src_plain, kernel_name="nonexistent_k")
    with pytest.raises(ValueError, match="template"):
        prepare_nvrtc_kernel_source(
            "template <typename T> __global__ void tmpl_k(T* y) { y[0] = 0; }"
        )


def test_cuda_kernel_dsl_helpers():
    # NamedOutputs behavior
    nout = NamedOutputs(["y", "z"], [10, 20])
    assert isinstance(nout, tuple)
    a, b = nout
    assert (a, b) == (10, 20)
    assert nout[0] == 10 and nout[1] == 20
    assert nout["y"] == 10 and nout["z"] == 20
    assert nout.y == 10 and nout.z == 20
    assert "y" in nout and "missing" not in nout
    assert nout.as_dict() == {"y": 10, "z": 20}
    with pytest.raises(KeyError):
        _ = nout["missing"]
    with pytest.raises(AttributeError):
        _ = nout.missing

    # _normalize_params
    assert _normalize_params(None) == ()
    assert _normalize_params([True, 42, 1.5, ("f64", 2.5), ("i32", -3), ("u32", 7)]) == (
        ("bool", True),
        ("i64", 42),
        ("f32", 1.5),
        ("f64", 2.5),
        ("i32", -3),
        ("u32", 7),
    )
    assert _normalize_params({"flag": False, "n": np.int32(16), "s": np.float64(3.25)}) == (
        ("bool", False),
        ("i32", 16),
        ("f64", 3.25),
    )
    with pytest.raises(ValueError, match="Unsupported scalar type tag"):
        _normalize_params([("bad_tag", 1)])
    with pytest.raises(TypeError, match="Unsupported scalar parameter type"):
        _normalize_params(["not_a_scalar"])

    # _resolve_launch_config
    g1, b1 = _resolve_launch_config(None, None, "1d", [((1000,), "float32")], [])
    assert g1 == (4, 1, 1) and b1 == (256, 1, 1)
    g2, b2 = _resolve_launch_config(None, None, ("1d", 128), [((257,), "float32")], [])
    assert g2 == (3, 1, 1) and b2 == (128, 1, 1)
    g0, b0 = _resolve_launch_config(None, None, "1d", [((0, 4), "float32")], [])
    assert g0 == (0, 1, 1) and b0 == (256, 1, 1)
    g3, b3 = _resolve_launch_config((2, 3), (16, 8), None, [((16,), "float32")], [])
    assert g3 == (2, 3, 1) and b3 == (16, 8, 1)
    with pytest.raises(ValueError, match="Cannot specify both"):
        _resolve_launch_config((1,), None, "1d", [((16,), "float32")], [])
    with pytest.raises(ValueError, match="positive"):
        _resolve_launch_config((1,), (0,), None, [((16,), "float32")], [])

    # _format_nvrtc_options
    opts = _format_nvrtc_options(
        options=("--use_fast_math",),
        defines={"TILE": 32, "FLAG_ON": True, "EMPTY_DEF": None},
        debug=True,
    )
    assert opts == (
        "--use_fast_math",
        "-DTILE=32",
        "-DFLAG_ON=1",
        "-DEMPTY_DEF",
        "-DJT_CODE_DEBUG=1",
        "-lineinfo",
    )
    with pytest.raises(ValueError, match="Invalid C preprocessor identifier"):
        _format_nvrtc_options(defines={"123BAD": 1})


def test_explain_source_compile_code_scalars_and_host_locals():
    # 1. compile_code scalar_args + #line + @ARGS kernel
    src_args_scalars = """
    __global__ static void args_sc_k(@ARGS_DEF, float a, double b, int c, int64_t d) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) {
            @out0(i) = @in0(i) * (in0_type)a + (in0_type)b + (in0_type)c + (in0_type)d;
        }
    }
    const double alpha = scalar_args[0];
    const double beta = scalar_args[1];
    #line 10 "jt.code source"
    int64_t n = in0->num;
    int blocks = (n + 255) / 256;
    args_sc_k<<<blocks, 256>>>(@ARGS, (float)alpha, beta, static_cast<int>(alpha), static_cast<int64_t>(n));
    CHECK(0 == cudaGetLastError());
    """
    assert _explain_source(src_args_scalars) == ("nvrtc", "")

    # 2. compile_code scalar_args + #line + flat pointer kernel
    src_flat_scalars = """
    __global__ static void flat_sc_k(
        const in0_type* __restrict__ x,
        out0_type* __restrict__ y,
        int64_t n,
        float a,
        float b
    ) {
        int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = (out0_type)(a * (float)x[i] + b);
    }
    const double alpha = scalar_args[0];
    const double beta = scalar_args[1];
    #line 12 "jt.code source"
    int64_t n = in0->num;
    flat_sc_k<<<(n + 255) / 256, 256>>>(in0_p, out0_p, n, (float)alpha, static_cast<float>(beta));
    CHECK(0 == cudaGetLastError());
    """
    with jt.flag_scope(cuda_kernel_math="strict"):
        assert _explain_source(src_flat_scalars) == ("nvrtc", "")
        # Also works on fp16 / bf16 inputs with in0_type / out0_type
        assert _explain_source(
            src_flat_scalars, in_dtypes=("float16",), out_dtypes=("float16",)
        ) == ("nvrtc", "")

    # 3. Simple host local integer variables (int64_t, int, unsigned, size_t, index_t, auto, min/max)
    src_locals = """
    __global__ static void locals_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        int stride = blockDim.x * gridDim.x;
        for (; i < in0_shape0; i += stride) @out0(i) = @in0(i) * (in0_type)2.0f;
    }
    int64_t n = in0->num;
    const unsigned tpb = 256;
    size_t raw_blocks = (n + tpb - 1) / tpb;
    int blocks = std::min((int)raw_blocks, 1024);
    auto grid_x = max(blocks, 1);
    locals_k<<<grid_x, tpb>>>(@ARGS);
    """
    assert _explain_source(src_locals) == ("nvrtc", "")

    # 4. Type mismatch between host cast and kernel param -> cleanly rejected!
    src_mismatch_dbl_flt = """
    __global__ static void mis_df_k(@ARGS_DEF, float a) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i) * a;
    }
    const double alpha = scalar_args[0];
    #line 7 "jt.code source"
    mis_df_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS, (double)alpha);
    """
    backend, reason = _explain_source(src_mismatch_dbl_flt)
    assert backend == "nvcc"
    assert "type" in reason

    # Bare `alpha` (double) passed to `float a` -> rejected!
    src_mismatch_bare = src_mismatch_dbl_flt.replace("(double)alpha", "alpha")
    backend, reason = _explain_source(src_mismatch_bare)
    assert backend == "nvcc"
    assert "type" in reason

    # `(float)alpha` passed to `double a` -> rejected!
    src_mismatch_flt_dbl = src_mismatch_dbl_flt.replace("float a", "double a").replace(
        "(double)alpha", "(float)alpha"
    )
    backend, reason = _explain_source(src_mismatch_flt_dbl)
    assert backend == "nvcc"
    assert "type" in reason

    # `(int)alpha` passed to `int64_t a` -> rejected!
    src_mismatch_i32_i64 = """
    __global__ static void mis_i_k(@ARGS_DEF, int64_t k) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i) + (in0_type)k;
    }
    const double alpha = scalar_args[0];
    mis_i_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS, (int)alpha);
    """
    backend, reason = _explain_source(src_mismatch_i32_i64)
    assert backend == "nvcc"
    assert "type" in reason

    # Flat pointer dtype mismatch (`const float*` on float16 tensor) -> rejected!
    src_flat_bad_ptr = """
    __global__ static void bad_ptr_k(const float* x, float* y, int64_t n, float a) {
        int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = x[i] * a;
    }
    const double alpha = scalar_args[0];
    int64_t n = in0->num;
    bad_ptr_k<<<(n + 255) / 256, 256>>>(in0_p, out0_p, n, (float)alpha);
    """
    backend, reason = _explain_source(
        src_flat_bad_ptr, in_dtypes=("float16",), out_dtypes=("float16",)
    )
    assert backend == "nvcc"
    assert "pointer type" in reason

    # Host `static int` and `auto` deducing `double` -> rejected!
    src_static = """
    __global__ static void st_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    static int n = in0_shape0;
    st_k<<<(n + 255) / 256, 256>>>(@ARGS);
    """
    assert _explain_source(src_static)[0] == "nvcc"

    src_auto_dbl = """
    __global__ static void auto_d_k(@ARGS_DEF) {
        @PRECALC
        int i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i < in0_shape0) @out0(i) = @in0(i);
    }
    auto x = scalar_args[0];
    auto_d_k<<<(int)x, 256>>>(@ARGS);
    """
    assert _explain_source(src_auto_dbl)[0] == "nvcc"


def test_cuda_kernel_dsl_mocked_pipeline_cache_scratch_empty_and_second_order_grad(monkeypatch):
    """Exercise full DSL orchestration on CPU using a mocked CompiledCudaKernel."""
    clear_cuda_kernel_cache()
    compile_calls = []
    launch_calls = []

    class _FakeCompiledKernel:
        def __init__(self, src, name, opts):
            self.src = src
            self.name = name
            self.opts = tuple(opts)

        def _launch_raw(self, grid, block, inputs, outputs, *, scalars=(), params=None, shared_mem=0):
            launch_calls.append({
                "name": self.name,
                "grid": grid,
                "block": block,
                "n_inputs": len(inputs),
                "outputs": list(outputs),
                "scalars": tuple(scalars),
                "shared_mem": shared_mem,
            })
            x = inputs[0]
            # Return one buffer per requested output (including trailing scratch buffers).
            outs = []
            for idx, (sh, dt) in enumerate(outputs):
                if idx == 0:
                    outs.append((x * x * x).cast(dt))
                elif idx == 1:
                    outs.append((x + 1.0).cast(dt))
                else:
                    outs.append(jt.zeros(sh, dtype=dt))
            return outs[0] if len(outs) == 1 else outs

    def _fake_compile_cuda_kernel(source, name, *, options=(), scalar_types=(), grad_fn=None, prelude=True):
        compile_calls.append((source, name, tuple(options), prelude))
        return _FakeCompiledKernel(source, name, options)

    monkeypatch.setattr(jt, "compile_cuda_kernel", _fake_compile_cuda_kernel)

    src = """
    static __global__ void mock_cube_k(const float* x, float* y, float* scratch, int64_t n) {
        int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) { scratch[i] = x[i] * x[i]; y[i] = scratch[i] * x[i]; }
    }
    """

    saved_records = {}

    def _cube_grad(saved_inputs, saved_outputs, grad_out):
        saved_records["n_inputs"] = len(saved_inputs)
        saved_records["saved_is_var"] = isinstance(saved_outputs, jt.Var)
        (x_s,) = saved_inputs
        return 3.0 * x_s * x_s * grad_out

    with jt.flag_scope(use_cuda=0):
        x_np = np.array([-2.0, -0.5, 1.0, 2.5], dtype=np.float32)
        x = jt.array(x_np)

        # 1. Single output + scratch stripped + grad_fn with 2nd-order derivative!
        y = run_cuda_kernel_code(
            outputs=(x.shape, x.dtype),
            inputs={"x": x},
            cuda_kernel=src,
            launch="1d",
            scratch=[(x.shape, x.dtype)],
            params={"n": x_np.size},
            defines={"TILE": 32},
            grad_fn=_cube_grad,
        )
        assert isinstance(y, jt.Var)
        g1 = jt.grad(y.sum(), x)
        g2 = jt.grad(g1.sum(), x)
        np.testing.assert_allclose(y.numpy(), x_np ** 3, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g1.numpy(), 3.0 * x_np ** 2, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g2.numpy(), 6.0 * x_np, rtol=1e-5, atol=1e-5)
        assert saved_records == {"n_inputs": 1, "saved_is_var": True}
        assert len(compile_calls) == 1
        assert 'extern "C" __global__ void mock_cube_k(' in compile_calls[0][0]
        assert compile_calls[0][1] == "mock_cube_k"
        assert compile_calls[0][2] == ("-DTILE=32",)
        # Scratch buffer was passed as 2nd output to _launch_raw, then stripped from return
        assert len(launch_calls[-1]["outputs"]) == 2
        assert launch_calls[-1]["scalars"] == (("i64", 4),)

        # 2. Second call with identical source/defines hits LRU cache (no recompile)
        named = run_cuda_kernel_code(
            outputs={"cube": (x.shape, x.dtype), "plus1": (x.shape, x.dtype)},
            inputs=[x],
            cuda_kernel=src,
            launch=("1d", 64),
            scratch={"tmp": (x.shape, x.dtype)},
            params=[x_np.size],
            defines={"TILE": 32},
        )
        assert len(compile_calls) == 1
        assert isinstance(named, NamedOutputs)
        assert len(named) == 2
        assert len(launch_calls[-1]["outputs"]) == 3
        np.testing.assert_allclose(named.cube.numpy(), x_np ** 3, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(named["plus1"].numpy(), x_np + 1.0, rtol=1e-5, atol=1e-5)

        # 3. _run_cuda_kernel_raw returns raw list[Var] with scratch stripped
        raw_outs = _run_cuda_kernel_raw(
            [(x.shape, x.dtype), (x.shape, x.dtype)],
            [x],
            src,
            launch="1d",
            scratch=[(x.shape, x.dtype)],
            params=[x_np.size],
            defines={"TILE": 32},
        )
        assert isinstance(raw_outs, list) and len(raw_outs) == 2
        assert len(compile_calls) == 1

        # 4. debug=True misses cache and adds -DJT_CODE_DEBUG=1 and -lineinfo
        prev_launches = len(launch_calls)
        x_empty = jt.zeros((0,), dtype="float32")
        y_empty = run_cuda_kernel_code(
            outputs=(x_empty.shape, x_empty.dtype),
            inputs=[x_empty],
            cuda_kernel=src,
            launch="1d",
            params=[0],
            defines={"TILE": 32},
            debug=True,
        )
        assert len(compile_calls) == 2
        assert "-DJT_CODE_DEBUG=1" in compile_calls[1][2]
        assert "-lineinfo" in compile_calls[1][2]
        # 0-element tensor must NOT invoke _launch_raw!
        assert len(launch_calls) == prev_launches
        assert tuple(y_empty.shape) == (0,)

    clear_cuda_kernel_cache()


# ---------------------------------------------------------------------------
# CUDA-guarded end-to-end tests
# ---------------------------------------------------------------------------


def test_cuda_compile_code_scalars_and_locals_hit_auto_nvrtc():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    # 1. Flat pointer compile_code(..., scalar_names=("alpha", "beta")) with forward + backward
    flat_handle = jt.compile_code(
        cuda_src="""
        __global__ static void nvrtc_affine_fwd_k(
            const in0_type* __restrict__ x,
            out0_type* __restrict__ y,
            int64_t n,
            float a,
            double b
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = (out0_type)((double)a * (double)x[i] + b);
        }
        int64_t n = in0->num;
        int blocks = (n + 255) / 256;
        nvrtc_affine_fwd_k<<<blocks, 256>>>(in0_p, out0_p, n, (float)alpha, beta);
        CHECK(0 == cudaGetLastError());
        """,
        cuda_grad_src=["""
        __global__ static void nvrtc_affine_bwd_k(
            const in1_type* __restrict__ dy,
            out0_type* __restrict__ dx,
            int64_t n,
            float a
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) dx[i] = (out0_type)(a * (float)dy[i]);
        }
        int64_t n = in0->num;
        nvrtc_affine_bwd_k<<<(n + 255) / 256, 256>>>(in1_p, out0_p, n, (float)alpha);
        CHECK(0 == cudaGetLastError());
        """],
        scalar_names=("alpha", "beta"),
    )

    # 2. @ARGS compile_code(..., scalar_names=("scale", "bias_i"))
    args_handle = jt.compile_code(
        cuda_src="""
        __global__ static void nvrtc_args_sc_k(@ARGS_DEF, float s, int b) {
            @PRECALC
            int i = threadIdx.x + blockIdx.x * blockDim.x;
            if (i < in0_shape0) @out0(i) = @in0(i) * (in0_type)s + (in0_type)b;
        }
        int64_t n = in0->num;
        int blocks = (n + 255) / 256;
        nvrtc_args_sc_k<<<blocks, 256>>>(@ARGS, (float)scale, static_cast<int>(bias_i));
        """,
        scalar_names=("scale", "bias_i"),
    )

    with jt.flag_scope(use_cuda=1, use_nvrtc=1, cuda_kernel_math="strict"):
        x_np = np.linspace(-2.5, 2.5, 513, dtype=np.float32)

        before = jt.core._nvrtc_code_stats()
        for alpha, beta in ((1.5, -0.25), (-2.0, 3.75), (0.25, 0.5)):
            x = jt.array(x_np)
            y = flat_handle(x.shape, x.dtype, [x], scalars=(alpha, beta))
            g = jt.grad(y.sum(), x)
            np.testing.assert_allclose(y.numpy(), alpha * x_np + beta, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g.numpy(), np.full_like(x_np, alpha), rtol=1e-5, atol=1e-5)
        after = jt.core._nvrtc_code_stats()
        # 3 forward + 3 backward launches all hit Auto-NVRTC
        assert after[2] >= before[2] + 6, f"expected >=6 Auto-NVRTC launches, got {before} -> {after}"

        before2 = jt.core._nvrtc_code_stats()
        for s, b in ((2.0, 3), (-0.5, -4)):
            x = jt.array(x_np)
            y = args_handle(x.shape, x.dtype, [x], scalars=(s, b))
            np.testing.assert_allclose(y.numpy(), x_np * s + b, rtol=1e-5, atol=1e-5)
        after2 = jt.core._nvrtc_code_stats()
        assert after2[2] >= before2[2] + 2, f"expected >=2 Auto-NVRTC launches, got {before2} -> {after2}"

        # 3. Direct jt.code with host local integer vars hits Auto-NVRTC
        before3 = jt.core._nvrtc_code_stats()
        x = jt.array(x_np)
        y_loc = jt.code(
            x.shape,
            x.dtype,
            [x],
            cuda_src="""
            __global__ static void nvrtc_locals_e2e_k(@ARGS_DEF) {
                @PRECALC
                int i = threadIdx.x + blockIdx.x * blockDim.x;
                if (i < in0_shape0) @out0(i) = @in0(i) * (in0_type)3.0f - (in0_type)1.0f;
            }
            int64_t n = in0->num;
            int blocks = (n + 255) / 256;
            nvrtc_locals_e2e_k<<<blocks, 256>>>(@ARGS);
            """,
        )
        assert tuple(jt.core._nvrtc_code_explain_var(y_loc)) == ("nvrtc", "")
        np.testing.assert_allclose(y_loc.numpy(), x_np * 3.0 - 1.0, rtol=1e-5, atol=1e-5)
        after3 = jt.core._nvrtc_code_stats()
        assert after3[2] >= before3[2] + 1, f"expected Auto-NVRTC launch, got {before3} -> {after3}"


def test_cuda_run_cuda_kernel_code_dsl_e2e():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    clear_cuda_kernel_cache()

    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(2027)
        x_np = rng.standard_normal(1027).astype(np.float32)
        x = jt.array(x_np)

        # 1. Auto kernel name + auto extern "C" + launch="1d" + typed params + defines
        src_affine = """
        static __device__ float apply_bias(float v) {
            return v + (float)EXTRA_BIAS;
        }
        static __global__ __launch_bounds__(256) void dsl_affine_k(
            const float* __restrict__ x,
            float* __restrict__ y,
            int64_t n,
            float alpha,
            double beta,
            int32_t shift,
            bool negate
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                float v = apply_bias(alpha * x[i] + (float)beta + (float)shift);
                y[i] = negate ? -v : v;
            }
        }
        """
        y = run_cuda_kernel_code(
            outputs=(x.shape, x.dtype),
            inputs={"x": x},
            cuda_kernel=src_affine,
            launch="1d",
            params={
                "n": int(x_np.size),
                "alpha": 2.5,
                "beta": ("f64", -0.75),
                "shift": ("i32", 3),
                "negate": True,
            },
            defines={"EXTRA_BIAS": 1.25},
        )
        expected = -(2.5 * x_np - 0.75 + 3.0 + 1.25)
        np.testing.assert_allclose(y.numpy(), expected, rtol=1e-5, atol=1e-5)

        # 2. Empty 0-element tensor with launch="1d" skips launch cleanly
        x_empty = jt.zeros((0,), dtype="float32")
        y_empty = run_cuda_kernel_code(
            outputs=(x_empty.shape, x_empty.dtype),
            inputs=[x_empty],
            cuda_kernel=src_affine,
            launch=("1d", 128),
            params=[0, 2.5, ("f64", 0.0), ("i32", 0), False],
            defines={"EXTRA_BIAS": 0.0},
        )
        assert tuple(y_empty.shape) == (0,)
        assert y_empty.numpy().size == 0

        # 3. Scratch buffer + NamedOutputs + _run_cuda_kernel_raw
        src_scratch = """
        __global__ void dsl_scratch_k(
            const float* __restrict__ x,
            float* __restrict__ out_sum,
            float* __restrict__ out_sq,
            float* __restrict__ tmp_scratch,
            int64_t n
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                tmp_scratch[i] = x[i] + 1.0f;
                out_sum[i] = tmp_scratch[i] * 2.0f;
                out_sq[i] = tmp_scratch[i] * tmp_scratch[i];
            }
        }
        """
        named = run_cuda_kernel_code(
            outputs={"doubled": (x.shape, x.dtype), "squared": (x.shape, x.dtype)},
            inputs=[x],
            cuda_kernel=src_scratch,
            launch="1d",
            scratch={"tmp": (x.shape, x.dtype)},
            params=[int(x_np.size)],
        )
        assert isinstance(named, NamedOutputs)
        assert len(named) == 2
        assert named.names == ("doubled", "squared")
        np.testing.assert_allclose(named.doubled.numpy(), (x_np + 1.0) * 2.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(named["squared"].numpy(), (x_np + 1.0) ** 2, rtol=1e-5, atol=1e-5)

        raw_list = _run_cuda_kernel_raw(
            [(x.shape, x.dtype), (x.shape, x.dtype)],
            [x],
            src_scratch,
            launch="1d",
            scratch=[(x.shape, x.dtype)],
            params=[int(x_np.size)],
        )
        assert isinstance(raw_list, list) and len(raw_list) == 2
        np.testing.assert_allclose(raw_list[0].numpy(), (x_np + 1.0) * 2.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(raw_list[1].numpy(), (x_np + 1.0) ** 2, rtol=1e-5, atol=1e-5)


def test_cuda_nvrtc_prelude_fp16_bf16_ops_and_tensor_view():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    with jt.flag_scope(use_cuda=1):
        # 1. float16 comparison (<, <=, >, >=, ==, !=) and compound (+=, -=, *=, /=)
        src_fp16 = """
        __global__ void fp16_ops_k(
            const float16* __restrict__ a,
            const float16* __restrict__ b,
            float16* __restrict__ out,
            int64_t n
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                float16 v = a[i];
                if (v < b[i]) {
                    v += b[i];
                } else if (v > b[i]) {
                    v -= b[i];
                }
                if (v >= float16(0.0f) && v != float16(0.0f)) {
                    v *= float16(2.0f);
                }
                if (v <= float16(100.0f)) {
                    v /= float16(2.0f);
                }
                out[i] = (v == v) ? v : float16(0.0f);
            }
        }
        """
        a_np = np.array([-2.0, 0.5, 3.0, 4.0, -1.5, 2.0], dtype=np.float16)
        b_np = np.array([1.0, 2.5, 1.0, 4.0, -3.0, 2.0], dtype=np.float16)
        y_fp16 = run_cuda_kernel_code(
            outputs=(a_np.shape, "float16"),
            inputs=[jt.array(a_np), jt.array(b_np)],
            cuda_kernel=src_fp16,
            launch="1d",
            params=[a_np.size],
        )
        # Expected:
        # i=0: -2 < 1 -> -1.0 -> (<= 100.0) /= 2.0 -> -0.5
        # i=1: 0.5 < 2.5 -> 3.0 -> *2/2 = 3.0
        # i=2: 3 > 1 -> 2.0 -> *2/2 = 2.0
        # i=3: 4 == 4 -> 4.0 -> *2/2 = 4.0
        # i=4: -1.5 > -3 -> 1.5 -> *2/2 = 1.5
        # i=5: 2 == 2 -> 2.0 -> *2/2 = 2.0
        exp_fp16 = np.array([-0.5, 3.0, 2.0, 4.0, 1.5, 2.0], dtype=np.float32)
        np.testing.assert_allclose(y_fp16.float32().numpy(), exp_fp16, rtol=1e-2, atol=1e-2)

        # 2. bfloat16 comparison (<, >) and compound (+=, *=)
        src_bf16 = """
        __global__ void bf16_ops_k(
            const bfloat16* __restrict__ a,
            bfloat16* __restrict__ out,
            int64_t n
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                bfloat16 v = a[i];
                if (v < 0.0f) {
                    v = bfloat16(0.0f);
                } else {
                    v += bfloat16(1.5f);
                    v *= 2.0f;
                }
                out[i] = v;
            }
        }
        """
        bf_in = jt.array(np.array([-2.0, 0.0, 1.0, 3.5], dtype=np.float32)).bfloat16()
        y_bf16 = run_cuda_kernel_code(
            outputs=(bf_in.shape, "bfloat16"),
            inputs=[bf_in],
            cuda_kernel=src_bf16,
            launch="1d",
            params=[4],
        )
        np.testing.assert_allclose(
            y_bf16.float32().numpy(),
            np.array([0.0, 3.0, 5.0, 10.0], dtype=np.float32),
            rtol=1e-2,
            atol=1e-2,
        )

        # 3. TensorView<T, D> (D=0, 1, 2, 3) with debug=True (in-bounds checks active!)
        src_tv = """
        __global__ void tv_3d_k(
            const float* __restrict__ x_p,
            const float* __restrict__ s_p,
            float* __restrict__ y_p,
            int64_t d0,
            int64_t d1,
            int64_t d2
        ) {
            TensorView<const float, 3> x(x_p, d0, d1, d2);
            TensorView<const float, 0> sc(s_p);
            TensorView<float, 3> y(y_p, d0, d1, d2);
            int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (tid < y.numel()) {
                int64_t k = tid % y.size(2);
                int64_t j = (tid / y.size(2)) % y.size(1);
                int64_t i = tid / (y.size(1) * y.size(2));
                // Mix operator(), at(), operator[] chaining, and 0-D scalar view
                float a = x(i, j, k);
                float b = x[i][j][k];
                y.at(i, j, k) = (a + b) * 0.5f + sc();
            }
        }
        """
        x3_np = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        sc_np = np.array(5.0, dtype=np.float32)
        y3 = run_cuda_kernel_code(
            outputs=(x3_np.shape, "float32"),
            inputs=[jt.array(x3_np), jt.array(sc_np)],
            cuda_kernel=src_tv,
            launch="1d",
            params=[2, 3, 4],
            debug=True,
        )
        np.testing.assert_allclose(y3.numpy(), x3_np + 5.0, rtol=1e-5, atol=1e-5)


def test_cuda_run_cuda_kernel_code_grad_and_second_order_derivative():
    _require_cuda()
    if not jt.core._nvrtc_stats()[0]:
        pytest.skip("NVRTC not available in this runtime")

    # Compute y = x^3 via pure NVRTC kernel with a scratch buffer,
    # and differentiate TWICE: dy/dx = 3*x^2, d^2y/dx^2 = 6*x!
    src_cube = """
    __global__ void cube_with_scratch_k(
        const float* __restrict__ x,
        float* __restrict__ y,
        float* __restrict__ scratch_sq,
        int64_t n
    ) {
        int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            float v = x[i];
            scratch_sq[i] = v * v;
            y[i] = scratch_sq[i] * v;
        }
    }
    """

    seen_saved = {}

    def cube_grad_fn(saved_inputs, saved_outputs, grad_out):
        # saved_outputs must be ONLY the single user output Var (scratch stripped!).
        seen_saved["inputs_len"] = len(saved_inputs)
        seen_saved["outputs_is_var"] = isinstance(saved_outputs, jt.Var)
        (x_saved,) = saved_inputs
        # Return differentiable Jittor expression so 2nd-order jt.grad works!
        return 3.0 * x_saved * x_saved * grad_out

    with jt.flag_scope(use_cuda=1):
        x_np = np.linspace(-2.0, 2.0, 65, dtype=np.float32)
        x = jt.array(x_np)
        y = run_cuda_kernel_code(
            outputs=(x.shape, x.dtype),
            inputs=[x],
            cuda_kernel=src_cube,
            launch="1d",
            scratch=[(x.shape, x.dtype)],
            params=[x_np.size],
            grad_fn=cube_grad_fn,
        )
        g1 = jt.grad(y.sum(), x)
        g2 = jt.grad(g1.sum(), x)

        np.testing.assert_allclose(y.numpy(), x_np ** 3, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g1.numpy(), 3.0 * (x_np ** 2), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g2.numpy(), 6.0 * x_np, rtol=1e-5, atol=1e-5)
        assert seen_saved == {"inputs_len": 1, "outputs_is_var": True}
