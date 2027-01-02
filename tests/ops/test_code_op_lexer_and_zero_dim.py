"""Tests for jt.code lexical kernel lifting, 0-D scalar macros, jt_stream, and @alias #line mapping."""

from pathlib import Path
import re
import subprocess
import sysconfig
import tempfile
import unittest

import numpy as np

from _helpers import capability as _test_capability
import jittor as jt


ROOT = Path(__file__).resolve().parents[2]


class TestCodeSourceSplitLexer(unittest.TestCase):
    """Pure C++ harness tests for src/ops/composite/code_source_split.h."""

    def test_lexical_splitter_handles_qualifiers_comments_literals_and_host_statements(self):
        harness = r'''
#include <cassert>
#include <iostream>
#include <string>
#include "ops/composite/code_source_split.h"

using jittor::find_code_host_body_offset;

static void expect_split(const char* name, const std::string& src,
                         const std::string& expected_host_prefix,
                         bool expect_lifted_nonempty) {
    size_t off = find_code_host_body_offset(src);
    if (off > src.size()) {
        std::cerr << name << ": offset out of bounds: " << off << "\n";
        std::exit(1);
    }
    std::string lifted = src.substr(0, off);
    std::string host = src.substr(off);
    bool has_non_ws_lifted = lifted.find_first_not_of(" \t\r\n\f\v") != std::string::npos;
    if (has_non_ws_lifted != expect_lifted_nonempty) {
        std::cerr << name << ": unexpected lifted state (expected="
                  << expect_lifted_nonempty << ", got=" << has_non_ws_lifted
                  << ")\n  lifted=[" << lifted << "]\n  host=[" << host << "]\n";
        std::exit(2);
    }
    if (host.compare(0, expected_host_prefix.size(), expected_host_prefix) != 0) {
        std::cerr << name << ": host mismatch\n  expected prefix=["
                  << expected_host_prefix << "]\n  actual host=[" << host << "]\n";
        std::exit(3);
    }
}

int main() {
    // 1. Leading // and /* */ comments before __global__ are lifted with the kernel,
    //    while comments directly before the host body stay inside the host body.
    expect_split(
        "leading_and_host_comments",
        "// kernel doc { }\n"
        "/* block comment } { */\n"
        "__global__ void k(float* out) { out[0] = 1.0f; }\n"
        "// host comment stays in host\n"
        "k<<<1, 1>>>(out0_p);\n",
        "// host comment stays in host\n",
        true);

    // 2. Comments without any kernel stay in host body.
    expect_split(
        "comments_only_host",
        "  // host comment\n  /* another */\n  out0_p[0] = 1;\n",
        "// host comment\n",
        false);

    // 3. template <typename T> __global__ with nested templates and shifted expressions.
    expect_split(
        "template_global",
        "template <typename T, int N = (1 << 4), bool Ok = (N > 0), typename P = std::pair<int, int>>\n"
        "__global__ __launch_bounds__(256) void tk(T* out) { out[0] = T(N); }\n"
        "tk<float><<<1, 1>>>(out0_p);\n",
        "tk<float><<<1, 1>>>(out0_p);",
        true);

    // 4. Standalone template helper (no CUDA qualifier) must still be lifted for C++.
    expect_split(
        "standalone_template_cpu",
        "template <typename T>\n"
        "T add_one(T x) { return x + T(1); }\n"
        "out0_p[0] = add_one(in0_p[0]);\n",
        "out0_p[0] = add_one(in0_p[0]);",
        true);

    // 5. static __device__, inline __device__, __host__ __device__, __forceinline__, __noinline__, extern "C".
    expect_split(
        "qualifier_variants",
        "static __device__ float f1(float x) { return x; }\n"
        "inline __device__ __forceinline__ float f2(float x) { return f1(x); }\n"
        "__host__ __device__ __noinline__ float f3(float x) { return f2(x); }\n"
        "static __constant__ float kTab[2] = {1.0f, 2.0f};\n"
        "__managed__ int g_flag = 0;\n"
        "extern \"C\" __global__ void k(float* out) { out[0] = f3(kTab[0]); }\n"
        "k<<<1, 1>>>(out0_p);\n",
        "k<<<1, 1>>>(out0_p);",
        true);

    // 6. Forward declarations ending with ';' followed by __global__.
    expect_split(
        "forward_decl_before_global",
        "__device__ float helper(float x);\n"
        "__global__ void k(float* out) { out[0] = helper(1.0f); }\n"
        "__device__ float helper(float x) { return x + 1.0f; }\n"
        "k<<<1, 1>>>(out0_p);\n",
        "k<<<1, 1>>>(out0_p);",
        true);

    // 7. Leading helper declarations (struct/class/enum/using/typedef/constexpr/static)
    //    lifted ONLY when followed by a CUDA/template declaration.
    expect_split(
        "helpers_before_kernel",
        "using scalar_t = float;\n"
        "typedef struct { scalar_t v; } Box;\n"
        "constexpr int kThreads = 64;\n"
        "enum class Mode : int { A = 0, B = 1 };\n"
        "struct Helper { scalar_t a; scalar_t b; };\n"
        "static int host_side_const = 7;\n"
        "__global__ void k(scalar_t* out) { Helper h{1.0f, 2.0f}; out[0] = h.a + h.b; }\n"
        "static int trailing_local = 3;\n"
        "k<<<1, kThreads>>>(out0_p);\n",
        "static int trailing_local = 3;\n",
        true);

    // 8. Pure CPU host code starting with struct / using / static / constexpr stays in host body!
    expect_split(
        "pure_cpu_struct_stays_host",
        "struct Local { int a; int b; };\n"
        "Local loc{1, 2};\n"
        "out0_p[0] = loc.a + loc.b;\n",
        "struct Local { int a; int b; };\n",
        false);

    expect_split(
        "pure_cpu_using_static_stays_host",
        "using namespace std;\n"
        "static int counter = 0;\n"
        "constexpr int kScale = 2;\n"
        "out0_p[0] = max(in0_p[0], (in0_type)0) * kScale + counter;\n",
        "using namespace std;\n",
        false);

    // 9. Braces inside //, /* */, strings (with escapes), chars, raw strings, and C++14 digit separators.
    expect_split(
        "tricky_braces_in_comments_and_literals",
        "__global__ void tricky(float* out) {\n"
        "    // }\n"
        "    /* { {{{ */\n"
        "    const char* s1 = \"}}} \\\" } \\\\\";\n"
        "    const char c1 = '}';\n"
        "    const char c2 = '{';\n"
        "    const char* r1 = R\"({)\";\n"
        "    const char* r2 = R\"delim( }}} \" )delim\";\n"
        "    const char* r3 = u8R\"(})\";\n"
        "    int big = 1'000'000;\n"
        "    out[0] = (s1[0] + c1 + c2 + r1[0] + r2[0] + r3[0] + big) ? 1.0f : 0.0f;\n"
        "}\n"
        "tricky<<<1, 1>>>(out0_p);\n",
        "tricky<<<1, 1>>>(out0_p);",
        true);

    // 10. CRLF line endings.
    expect_split(
        "crlf_endings",
        "// crlf comment\r\n"
        "__global__ void k(float* out) {\r\n"
        "    // }\r\n"
        "    out[0] = 2.0f;\r\n"
        "}\r\n"
        "// host crlf\r\n"
        "k<<<1, 1>>>(out0_p);\r\n",
        "// host crlf\r\n",
        true);

    // 11. Host statements starting with '_' MUST NEVER be lifted!
    expect_split(
        "underscore_host_assign",
        "    _n = in0->num;\n    out0_p[0] = _n;\n",
        "_n = in0->num;\n",
        false);

    expect_split(
        "underscore_host_tmp",
        "_tmp = 1; out0_p[0] = _tmp;",
        "_tmp = 1; out0_p[0] = _tmp;",
        false);

    // 12. Existing Jittor __inline_static__ + @python.jittor.auto_parallel stays lifted.
    expect_split(
        "jittor_inline_static_auto_parallel",
        "__inline_static__\n"
        "@python.jittor.auto_parallel(1)\n"
        "void kernel(int n0, int i0, in0_type* x, out0_type* y) {\n"
        "    y[i0] = x[i0];\n"
        "}\n"
        "kernel(in0->num, 0, in0_p, out0_p);\n",
        "kernel(in0->num, 0, in0_p, out0_p);",
        true);

    // 13. Boundary / malformed inputs do not hang or go out of bounds.
    assert(find_code_host_body_offset("") == 0);
    assert(find_code_host_body_offset("   \r\n\t ") == 7);
    assert(find_code_host_body_offset("/* unterminated comment") == 0);
    {
        const std::string unterm_str = "__global__ void k() { \"unterminated";
        assert(find_code_host_body_offset(unterm_str) == unterm_str.size());
        const std::string unterm_raw = "__global__ void k() { R\"tag(unterminated";
        assert(find_code_host_body_offset(unterm_raw) == unterm_raw.size());
    }
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "test_split.cc"
            bin_path = Path(tmpdir) / "test_split"
            src_path.write_text(harness, encoding="utf-8")
            compiled = subprocess.run(
                [
                    "g++", "-std=c++14", "-Wall", "-Wextra", "-Werror",
                    "-I", str(ROOT / "src"),
                    str(src_path), "-o", str(bin_path),
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(
                compiled.returncode, 0,
                f"g++ failed:\nstdout:\n{compiled.stdout}\nstderr:\n{compiled.stderr}",
            )
            res = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=10)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)


class TestCodeOpZeroDimAndDiagnostics(unittest.TestCase):
    """End-to-end CPU tests for 0-D scalars, lexical lifting, and @alias #line preservation."""

    @jt.flag_scope(use_cuda=0)
    def test_zero_dim_scalar_input_and_output_pointers_and_macros(self):
        x = jt.array(3.5, dtype="float32").reshape(())
        y_ptr = jt.code((), "float32", [x], cpu_src="out0_p[0] = in0_p[0] * 2.0f;")
        self.assertEqual(tuple(y_ptr.shape), ())
        np.testing.assert_allclose(y_ptr.numpy(), np.array(7.0, dtype=np.float32))

        y_macro = jt.code(
            (), "float32", [x],
            cpu_src="@alias(a, in0)\n@out() = @a() + @in0() * 3.0f;\n",
        )
        self.assertEqual(tuple(y_macro.shape), ())
        np.testing.assert_allclose(y_macro.numpy(), np.array(14.0, dtype=np.float32))

        # Verify zero-input 0-D output and multi-output (all 0-D and mixed 0-D + 1-D).
        z = jt.code((), "float32", [], data={"v": 42.0}, cpu_src="@out0() = data[\"v\"];")
        self.assertEqual(tuple(z.shape), ())
        np.testing.assert_allclose(z.numpy(), np.array(42.0, dtype=np.float32))

        o0, o1 = jt.code(
            [(), (3,)], ["float32", "float32"], [x],
            cpu_src="""
                @out0() = @in0() + 1.0f;
                for (int i = 0; i < out1_shape0; ++i)
                    @out1(i) = @in0() + i;
            """,
        )
        self.assertEqual(tuple(o0.shape), ())
        self.assertEqual(tuple(o1.shape), (3,))
        np.testing.assert_allclose(o0.numpy(), np.array(4.5, dtype=np.float32))
        np.testing.assert_allclose(o1.numpy(), np.array([3.5, 4.5, 5.5], dtype=np.float32))

    @jt.flag_scope(use_cuda=0)
    def test_zero_dim_scalar_backward_with_cpu_grad_src(self):
        x = jt.array(4.0, dtype="float32").reshape(())
        y = jt.code(
            (), "float32", [x],
            cpu_src="@out() = @in0() * @in0() * @in0();",
            cpu_grad_src=["@out() = @dout() * 3.0f * @in0() * @in0();"],
        )
        gx = jt.grad(y, x)
        self.assertEqual(tuple(y.shape), ())
        self.assertEqual(tuple(gx.shape), ())
        np.testing.assert_allclose(y.numpy(), np.array(64.0, dtype=np.float32))
        np.testing.assert_allclose(gx.numpy(), np.array(48.0, dtype=np.float32))

    @jt.flag_scope(use_cuda=0)
    def test_zero_dim_generated_source_omits_negative_stride_macro(self):
        x = jt.array(2.0, dtype="float32").reshape(())
        # Compile with -Werror so invalid `#define in0_stride-1 1` cannot slip through.
        y = jt.code(
            (), "float32", [x],
            cpu_src="out0_p[0] = in0_p[0] + 5.0f;",
        )
        y.compile_options = {"FLAGS: -Werror ": 1}
        np.testing.assert_allclose(y.numpy(), np.array(7.0, dtype=np.float32))

    def test_code_op_precompile_template_emits_jt_stream_and_omits_0d_negative_strides(self):
        raw = (ROOT / "src/ops/composite/code_op.cc").read_text(encoding="utf-8")
        defs_cuda = {
            "JIT": "1",
            "JIT_cuda": "1",
            "index_t": "int32",
            "IN_SIZE": "1",
            "in0_dim": "0",
            "in0_type": "float32",
            "OUT_SIZE": "1",
            "out0_dim": "0",
            "out0_type": "float32",
            "HEADER": (
                '#line 1 "jt.code header"\n\nnamespace jittor {\n'
                '#line 1 "jt.code source"\n\n}\n'
                '#line 1 "jt.code generated wrapper"\n'
            ),
            "CODE": '#line 1 "jt.code source"\n@alias(a, in0)\n@out() = @a();\n',
        }
        expanded_cuda = jt.core.op_compiler.precompile(defs_cuda, raw)
        self.assertNotIn("in0_stride-1", expanded_cuda)
        self.assertNotIn("out0_stride-1", expanded_cuda)
        self.assertIn("#if defined(IS_ROCM)", expanded_cuda)
        self.assertIn("#elif defined(IS_CUDA)", expanded_cuda)
        self.assertIn("hipStream_t jt_stream", expanded_cuda)
        self.assertIn("cudaStream_t jt_stream", expanded_cuda)
        self.assertIn("out_p[0] = a_p[0];", expanded_cuda)

        defs_cpu = dict(defs_cuda)
        del defs_cpu["JIT_cuda"]
        defs_cpu["JIT_cpu"] = "1"
        expanded_cpu = jt.core.op_compiler.precompile(defs_cpu, raw)
        self.assertNotIn("jt_stream", expanded_cpu)
        self.assertNotIn("in0_stride-1", expanded_cpu)
        self.assertNotIn("out0_stride-1", expanded_cpu)

        py_inc = sysconfig.get_path("include")
        preamble_cuda = "\n".join(
            f"#define {k} {v}" for k, v in defs_cuda.items() if k not in ("HEADER", "CODE")
        ) + "\n"
        preamble_cpu = "\n".join(
            f"#define {k} {v}" for k, v in defs_cpu.items() if k not in ("HEADER", "CODE")
        ) + "\n"
        configs = [
            ("cuda", "struct CUstream_st; typedef CUstream_st* cudaStream_t;\n",
             preamble_cuda + expanded_cuda, ["-DHAS_ACCELERATOR", "-DHAS_CUDA", "-DIS_CUDA"]),
            ("rocm", "struct ihipStream_t; typedef ihipStream_t* hipStream_t;\n",
             preamble_cuda + expanded_cuda, ["-DHAS_ACCELERATOR", "-DHAS_CUDA", "-DIS_ROCM"]),
            ("acl", "", preamble_cuda + expanded_cuda,
             ["-DHAS_ACCELERATOR", "-DHAS_CUDA", "-DIS_ACL"]),
            ("cpu_only", "", preamble_cpu + expanded_cpu, []),
            ("cpu_in_cuda_build", "", preamble_cpu + expanded_cpu,
             ["-DHAS_ACCELERATOR", "-DHAS_CUDA", "-DIS_CUDA"]),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for label, extra_hdr, source, flags in configs:
                with self.subTest(backend=label):
                    path = Path(tmpdir) / f"code_op_{label}.cc"
                    path.write_text(extra_hdr + source, encoding="utf-8")
                    res = subprocess.run(
                        [
                            "g++", "-std=c++14", "-Wall", "-Wextra", "-Werror",
                            "-Wno-unused-parameter", "-Wno-sign-compare",
                            "-fsyntax-only", "-I", str(ROOT / "src"), "-I", py_inc,
                            *flags, str(path),
                        ],
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(res.returncode, 0, f"{label}:\n{res.stderr}")

    @jt.flag_scope(use_cuda=0)
    def test_empty_index_call_on_1d_tensor_and_indexed_call_on_0d_tensor_raise(self):
        x1 = jt.ones((3,), dtype="float32")
        with self.assertRaisesRegex(Exception, "dimension does not match"):
            jt.code(x1.shape, x1.dtype, [x1], cpu_src="@out(0) = @in0();").sync()

        x0 = jt.array(1.0, dtype="float32").reshape(())
        with self.assertRaisesRegex(Exception, "dimension does not match"):
            jt.code((), "float32", [x0], cpu_src="@out() = @in0(0);").sync()

    @jt.flag_scope(use_cuda=0)
    def test_cpu_host_statements_with_underscore_struct_using_and_template_helper(self):
        x = jt.array([1.0, 2.0, 3.0], dtype="float32")
        # Leading underscore identifier assignment in host body must NOT be lifted.
        y1 = jt.code(
            x.shape, x.dtype, [x],
            cpu_header="int _n = 0;",
            cpu_src="_n = in0->num;\nfor (int i = 0; i < _n; ++i) out0_p[i] = in0_p[i] * 2.0f;\n",
        )
        np.testing.assert_allclose(y1.numpy(), [2.0, 4.0, 6.0])

        # Leading struct / using / static in pure CPU host code stays inside jit_run().
        y2 = jt.code(
            x.shape, x.dtype, [x],
            cpu_src="""
                using namespace std;
                struct LocalScale { float s; };
                static constexpr float kBias = 1.0f;
                LocalScale ls{3.0f};
                for (int i = 0; i < in0_shape0; ++i)
                    out0_p[i] = max(in0_p[i] * ls.s + kBias, 0.0f);
            """,
        )
        np.testing.assert_allclose(y2.numpy(), [4.0, 7.0, 10.0])

        # Leading template helper in cpu_src is lifted to namespace scope cleanly.
        y3 = jt.code(
            x.shape, x.dtype, [x],
            cpu_src="""
                template <typename T>
                T square_plus_one(T v) { return v * v + T(1); }
                for (int i = 0; i < in0_shape0; ++i)
                    out0_p[i] = square_plus_one(in0_p[i]);
            """,
        )
        np.testing.assert_allclose(y3.numpy(), [2.0, 5.0, 10.0])

    @jt.flag_scope(use_cuda=0)
    def test_alias_preserves_exact_line_numbers_in_source_and_header(self):
        x = jt.ones((2,), dtype="float32")

        # Line 1: comment with fake #line (must be ignored)
        # Line 2: @alias(a, in0)
        # Line 3: @alias(b, out0)
        # Line 4: int k = 0;
        # Line 5: @b(k) = not_a_defined_symbol;
        src = (
            "// fake #line 999 \"bogus\"\n"
            "@alias(a, in0)\n"
            "@alias(b, out0)\n"
            "int k = 0;\n"
            "@b(k) = not_a_defined_symbol;\n"
        )
        with self.assertRaises(Exception) as caught:
            jt.code(x.shape, x.dtype, [x], cpu_src=src).sync()
        msg = str(caught.exception)
        self.assertIn("jt.code source:5:", msg, msg)
        self.assertNotIn("code_op.cc", msg, msg)

        # Same-line code immediately after @alias(a, in0) also keeps its exact line number (line 2).
        src_same_line = (
            "int ok = 1;\n"
            "@alias(a, in0) out0_p[0] = another_missing_symbol;\n"
        )
        with self.assertRaises(Exception) as caught_same:
            jt.code(x.shape, x.dtype, [x], cpu_src=src_same_line).sync()
        self.assertIn("jt.code source:2:", str(caught_same.exception), str(caught_same.exception))

        # @alias inside cpu_header preserves line numbering in "jt.code header" (line 4).
        hdr = (
            "#include <algorithm>\n"
            "@alias(a, in0)\n"
            "int ok_hdr = 1;\n"
            "int broken_hdr = ;\n"
        )
        with self.assertRaises(Exception) as caught_hdr:
            jt.code(x.shape, x.dtype, [x], cpu_header=hdr, cpu_src="out0_p[0] = 1;").sync()
        self.assertIn("jt.code header:4:", str(caught_hdr.exception), str(caught_hdr.exception))


class TestCodeOpCudaLexerStreamAndZeroDim(unittest.TestCase):
    """CUDA end-to-end tests for lexer lifting, jt_stream, 0-D scalars, and @alias #line."""

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "No CUDA found",
    )
    @jt.flag_scope(use_cuda=1)
    def test_cuda_lexer_lifts_comments_helpers_forward_decl_templates_and_tricky_literals(self):
        x = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
        y = jt.code(
            x.shape, x.dtype, [x],
            cuda_src=r'''
                // Leading comment with stray } before helper and forward decl
                struct ScalePair { float mul; float add; };
                __device__ float apply_pair(float v, ScalePair p);

                template <typename T>
                __global__ __launch_bounds__(64) void scale_kernel(const T* in_p, T* out_p, int n, ScalePair p) {
                    // }
                    /* { */
                    const char* marker = R"({)";
                    int i = blockIdx.x * blockDim.x + threadIdx.x;
                    if (i < n && marker[0] == '{') {
                        out_p[i] = apply_pair(in_p[i], p);
                    }
                }

                __device__ float apply_pair(float v, ScalePair p) {
                    return v * p.mul + p.add;
                }

                // Host comment stays in host body
                ScalePair p{2.0f, 1.0f};
                scale_kernel<in0_type><<<1, 64, 0, jt_stream>>>(in0_p, out0_p, (int)in0_shape0, p);
            ''',
        )
        np.testing.assert_allclose(y.numpy(), [3.0, 5.0, 7.0, 9.0])

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "No CUDA found",
    )
    @jt.flag_scope(use_cuda=1)
    def test_cuda_builtin_jt_stream_works_for_memset_and_kernel_launch(self):
        x = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
        y = jt.code(
            x.shape, x.dtype, [x],
            cuda_src=r'''
                __global__ void add_one(const float* x, float* y, int n) {
                    int i = blockIdx.x * blockDim.x + threadIdx.x;
                    if (i < n) y[i] += x[i] + 1.0f;
                }
                cudaMemsetAsync(out0_p, 0, out0->size, jt_stream);
                add_one<<<1, 32, 0, jt_stream>>>(in0_p, out0_p, (int)in0_shape0);
            ''',
        )
        np.testing.assert_allclose(y.numpy(), [2.0, 3.0, 4.0, 5.0])

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "No CUDA found",
    )
    @jt.flag_scope(use_cuda=1)
    def test_cuda_zero_dim_scalar_forward_and_backward(self):
        x = jt.array(5.0, dtype="float32").reshape(())
        y = jt.code(
            (), "float32", [x],
            cuda_src='''
                __global__ void sq_scalar(@ARGS_DEF) {
                    @PRECALC
                    if (threadIdx.x == 0) @out() = @in0() * @in0();
                }
                sq_scalar<<<1, 1, 0, jt_stream>>>(@ARGS);
            ''',
            cuda_grad_src=['''
                __global__ void sq_scalar_bwd(@ARGS_DEF) {
                    @PRECALC
                    if (threadIdx.x == 0) @out() = @dout() * 2.0f * @in0();
                }
                sq_scalar_bwd<<<1, 1, 0, jt_stream>>>(@ARGS);
            '''],
        )
        gx = jt.grad(y, x)
        self.assertEqual(tuple(y.shape), ())
        self.assertEqual(tuple(gx.shape), ())
        np.testing.assert_allclose(y.numpy(), np.array(25.0, dtype=np.float32))
        np.testing.assert_allclose(gx.numpy(), np.array(10.0, dtype=np.float32))

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "No CUDA found",
    )
    @jt.flag_scope(use_cuda=1)
    def test_cuda_alias_preserves_exact_line_number(self):
        x = jt.ones((4,), dtype="float32")
        src = (
            "__global__ void k(@ARGS_DEF) {\n"
            "    if (threadIdx.x == 0) out0_p[0] = in0_p[0];\n"
            "}\n"
            "@alias(a, in0)\n"
            "int ok = 0;\n"
            "int broken = undefined_cuda_host_sym;\n"
            "k<<<1, 1, 0, jt_stream>>>(@ARGS);\n"
        )
        with self.assertRaises(Exception) as caught:
            jt.code(x.shape, x.dtype, [x], cuda_src=src).sync()
        msg = str(caught.exception)
        self.assertIsNotNone(
            re.search(r"jt\.code source(?:\(6\)|:6:)", msg),
            msg,
        )


if __name__ == "__main__":
    unittest.main()
