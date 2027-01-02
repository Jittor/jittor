"""Tests for jt.code TensorView<T, D>, @VIEWS_DEF/@VIEWS, @alias view forwarding, and JT_CODE_DEBUG bounds checks."""

from pathlib import Path
import subprocess
import sysconfig
import tempfile
import unittest

import numpy as np

from _helpers import capability as _test_capability
import jittor as jt


ROOT = Path(__file__).resolve().parents[2]


class TestTensorViewCppHarness(unittest.TestCase):
    """Pure C++ tests for src/ops/composite/tensor_view.h under C++14/C++17 and release/debug modes."""

    def _run_tensor_view_harness(self, std_flag: str, debug: bool):
        harness = r'''
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include "ops/composite/tensor_view.h"

using jittor::TensorView;
using jittor::jt_code_check_bounds;
using jittor::jt_code_checked_axis;

static_assert(std::is_trivially_copyable<TensorView<float, 0>>::value, "0D mutable trivially copyable");
static_assert(std::is_trivially_copyable<TensorView<const float, 0>>::value, "0D const trivially copyable");
static_assert(std::is_trivially_copyable<TensorView<float, 1>>::value, "1D mutable trivially copyable");
static_assert(std::is_trivially_copyable<TensorView<const float, 2>>::value, "2D const trivially copyable");
static_assert(std::is_trivially_copyable<TensorView<double, 3>>::value, "3D mutable trivially copyable");

static float read_const_2d(TensorView<const float, 2> v, int r, int c) {
    return v(r, c);
}

static float read_const_0d(TensorView<const float, 0> v) {
    return v();
}

template <typename Fn>
static void expect_oob(const char* label, Fn&& fn, const std::string& expected_sub) {
    try {
        fn();
    } catch (const std::out_of_range& e) {
        std::string msg = e.what();
        if (msg.find(expected_sub) == std::string::npos) {
            std::cerr << label << ": unexpected message: " << msg
                      << " (expected substring: " << expected_sub << ")\n";
            std::exit(2);
        }
        return;
    }
    std::cerr << label << ": expected std::out_of_range but did not throw\n";
    std::exit(1);
}

int main() {
    // 0-D scalar
    float s = 4.25f;
    TensorView<float, 0> v0{&s};
    assert(v0.rank() == 0);
    assert(v0.numel() == 1);
    assert(v0.data() == &s);
    assert(v0() == 4.25f);
    assert(v0.at() == 4.25f);
    assert(v0[0] == 4.25f);
    v0() = 9.5f;
    assert(s == 9.5f);
    assert(read_const_0d(v0) == 9.5f);

    // 1-D vector
    float a1[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    TensorView<float, 1> v1{a1, {4}, {1}};
    assert(v1.rank() == 1);
    assert(v1.size(0) == 4);
    assert(v1.stride_at(0) == 1);
    assert(v1.numel() == 4);
    assert(v1.data() == a1);
    assert(v1(2) == 30.0f);
    assert(v1.at(3) == 40.0f);
    assert(v1[1] == 20.0f);

    // 2-D contiguous and custom-strided (transposed view)
    float a2[6] = {1, 2, 3, 4, 5, 6};
    TensorView<float, 2> v2{a2, {2, 3}, {3, 1}};
    assert(v2.rank() == 2);
    assert(v2.size(0) == 2 && v2.size(1) == 3);
    assert(v2.stride_at(0) == 3 && v2.stride_at(1) == 1);
    assert(v2.numel() == 6);
    assert(v2(1, 2) == 6.0f);
    assert(v2.at(0, 2) == 3.0f);
    assert(v2[4] == 5.0f);
    assert(read_const_2d(v2, 1, 0) == 4.0f);

    TensorView<const float, 2> v2_t{a2, {3, 2}, {1, 3}};
    assert(v2_t(2, 1) == 6.0f);
    assert(v2_t.at(1, 0) == 2.0f);

    // 3-D tensor
    float a3[24];
    for (int i = 0; i < 24; ++i) a3[i] = static_cast<float>(i);
    TensorView<float, 3> v3{a3, {2, 3, 4}, {12, 4, 1}};
    assert(v3.rank() == 3);
    assert(v3.numel() == 24);
    assert(v3(1, 2, 3) == 23.0f);
    assert(v3.at(1, 1, 2) == 18.0f);
    v3.at(0, 2, 1) = 99.0f;
    assert(a3[9] == 99.0f);

    // at() ALWAYS bounds-checks even without JT_CODE_DEBUG
    expect_oob("at_1d_neg", [&]() { (void)v1.at(-1); }, "axis 0: -1 not in [0, 4)");
    expect_oob("at_1d_hi", [&]() { (void)v1.at(4); }, "axis 0: 4 not in [0, 4)");
    expect_oob("at_2d_axis0", [&]() { (void)v2.at(2, 0); }, "axis 0: 2 not in [0, 2)");
    expect_oob("at_2d_axis1", [&]() { (void)v2.at(0, 3); }, "axis 1: 3 not in [0, 3)");
    expect_oob("at_3d_axis2", [&]() { (void)v3.at(1, 2, -2); }, "axis 2: -2 not in [0, 4)");

#ifdef JT_CODE_DEBUG
    assert(jt_code_checked_axis(1, 2, 3) == 2);
    expect_oob("checked_axis_hi", [&]() { (void)jt_code_checked_axis(1, 3, 3); }, "axis 1: 3 not in [0, 3)");
    expect_oob("checked_axis_neg", [&]() { (void)jt_code_checked_axis(0, -1, 5); }, "axis 0: -1 not in [0, 5)");
    expect_oob("op_call_2d_hi", [&]() { (void)v2(0, 3); }, "axis 1: 3 not in [0, 3)");
    expect_oob("op_call_2d_neg", [&]() { (void)v2(-1, 0); }, "axis 0: -1 not in [0, 2)");
    expect_oob("op_bracket_2d_hi", [&]() { (void)v2[6]; }, "axis 0: 6 not in [0, 6)");
    expect_oob("op_bracket_2d_neg", [&]() { (void)v2[-1]; }, "axis 0: -1 not in [0, 6)");
    expect_oob("op_bracket_0d_hi", [&]() { (void)v0[1]; }, "axis 0: 1 not in [0, 1)");
    expect_oob("op_bracket_0d_neg", [&]() { (void)v0[-1]; }, "axis 0: -1 not in [0, 1)");
    expect_oob("size_oob", [&]() { (void)v2.size(2); }, "axis 0: 2 not in [0, 2)");
    expect_oob("stride_oob", [&]() { (void)v2.stride_at(-1); }, "axis 0: -1 not in [0, 2)");
#else
    // Without JT_CODE_DEBUG, jt_code_check_bounds / jt_code_checked_axis compile out to no-ops.
    jt_code_check_bounds(0, -1, 4);
    assert(jt_code_checked_axis(1, 99, 3) == 99);
#endif
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "test_tv.cc"
            bin_path = Path(tmpdir) / "test_tv"
            src_path.write_text(harness, encoding="utf-8")
            cmd = [
                "g++", std_flag, "-Wall", "-Wextra", "-Werror",
                "-I", str(ROOT / "src"),
            ]
            if debug:
                cmd.append("-DJT_CODE_DEBUG=1")
            cmd += [str(src_path), "-o", str(bin_path)]
            compiled = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            self.assertEqual(
                compiled.returncode, 0,
                f"g++ ({std_flag}, debug={debug}) failed:\n{compiled.stdout}\n{compiled.stderr}",
            )
            res = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=10)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_tensor_view_cpp_release_and_debug_modes(self):
        for std_flag in ("-std=c++14", "-std=c++17"):
            for debug in (False, True):
                with self.subTest(std=std_flag, debug=debug):
                    self._run_tensor_view_harness(std_flag, debug)

    def test_code_op_template_precompile_with_views_and_debug_syntax_checks(self):
        raw = (ROOT / "src/ops/composite/code_op.cc").read_text(encoding="utf-8")
        defs_base = {
            "JIT": "1",
            "index_t": "int32",
            "IN_SIZE": "1",
            "in0_dim": "2",
            "in0_type": "float32",
            "OUT_SIZE": "1",
            "out0_dim": "2",
            "out0_type": "float32",
            "__JT_CODE_DEBUG": "1",
            "HEADER": (
                '#line 1 "jt.code header"\n\nnamespace jittor {\n'
                '#line 1 "jt.code source"\n'
                "static void dummy_k(@VIEWS_DEF) {\n"
                "    out0_view(0, 0) = in0_view(0, 0);\n"
                "}\n"
                "}\n"
                '#line 1 "jt.code generated wrapper"\n'
            ),
            "CODE": (
                '#line 1 "jt.code source"\n'
                "@alias(x, in0)\n"
                "@alias(y, out0)\n"
                "dummy_k(@VIEWS);\n"
                "@y(0, 0) = @x(0, 0) + x_view(0, 0);\n"
            ),
        }
        defs_cuda = dict(defs_base, JIT_cuda="1")
        expanded_cuda = jt.core.op_compiler.precompile(defs_cuda, raw)
        self.assertIn("#define JT_CODE_DEBUG 1", expanded_cuda)
        self.assertIn('#include "ops/composite/tensor_view.h"', expanded_cuda)
        self.assertIn("jittor::TensorView<const in0_type, in0_dim> in0_view", expanded_cuda)
        self.assertIn("#define x_view in0_view", expanded_cuda)
        self.assertIn("#define y_view out0_view", expanded_cuda)
        self.assertIn("jittor::jt_code_checked_axis(0,(0),x_shape0)", expanded_cuda)
        self.assertIn("cudaDeviceSynchronize()", expanded_cuda)
        self.assertIn("hipDeviceSynchronize()", expanded_cuda)

        defs_cpu = dict(defs_base, JIT_cpu="1")
        expanded_cpu = jt.core.op_compiler.precompile(defs_cpu, raw)
        self.assertIn("#define JT_CODE_DEBUG 1", expanded_cpu)
        self.assertNotIn("cudaDeviceSynchronize()", expanded_cpu)

        py_inc = sysconfig.get_path("include")
        preamble_cuda = "\n".join(
            f"#define {k} {v}" for k, v in defs_cuda.items()
            if k not in ("HEADER", "CODE", "__JT_CODE_DEBUG")
        ) + "\n"
        preamble_cpu = "\n".join(
            f"#define {k} {v}" for k, v in defs_cpu.items()
            if k not in ("HEADER", "CODE", "__JT_CODE_DEBUG")
        ) + "\n"
        cuda_stub = (
            "struct CUstream_st; typedef CUstream_st* cudaStream_t;\n"
            "enum cudaError_t { cudaSuccess = 0 };\n"
            "extern cudaError_t cudaGetLastError();\n"
            "extern cudaError_t cudaDeviceSynchronize();\n"
            "extern const char* cudaGetErrorString(cudaError_t);\n"
        )
        hip_stub = (
            "struct ihipStream_t; typedef ihipStream_t* hipStream_t;\n"
            "enum hipError_t { hipSuccess = 0 };\n"
            "extern hipError_t hipGetLastError();\n"
            "extern hipError_t hipDeviceSynchronize();\n"
            "extern const char* hipGetErrorString(hipError_t);\n"
        )
        configs = [
            ("cuda_debug", cuda_stub, preamble_cuda + expanded_cuda,
             ["-DHAS_ACCELERATOR", "-DHAS_CUDA", "-DIS_CUDA"]),
            ("rocm_debug", hip_stub, preamble_cuda + expanded_cuda,
             ["-DHAS_ACCELERATOR", "-DHAS_CUDA", "-DIS_ROCM"]),
            ("acl_debug", "", preamble_cuda + expanded_cuda,
             ["-DHAS_ACCELERATOR", "-DHAS_CUDA", "-DIS_ACL"]),
            ("cpu_only_debug", "", preamble_cpu + expanded_cpu, []),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for label, extra_hdr, source, flags in configs:
                with self.subTest(backend=label):
                    path = Path(tmpdir) / f"code_op_{label}.cc"
                    path.write_text(extra_hdr + source, encoding="utf-8")
                    res = subprocess.run(
                        [
                            "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-Wno-unused-parameter", "-Wno-sign-compare",
                            "-fsyntax-only", "-I", str(ROOT / "src"), "-I", py_inc,
                            *flags, str(path),
                        ],
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(res.returncode, 0, f"{label}:\n{res.stderr}")


class TestCodeOpTensorViewAndDebugCPU(unittest.TestCase):
    """End-to-end CPU jt.code tests for TensorView, @alias view forwarding, and JT_CODE_DEBUG."""

    def test_op_compiler_precompile_bounds_macro_toggle(self):
        base_defs = {
            "in0_dim": "2",
            "in0_type": "float32",
            "out0_dim": "0",
            "out0_type": "float32",
        }
        normal = jt.core.op_compiler.precompile(base_defs, "@in0(i, j); @out0();")
        self.assertEqual(normal, "in0_p[(i)*in0_stride0+( j)*in0_stride1]; out0_p[0];")

        dbg_defs = dict(base_defs, __JT_CODE_DEBUG="1")
        debug = jt.core.op_compiler.precompile(dbg_defs, "@in0(i, j); @out0();")
        self.assertEqual(
            debug,
            "in0_p[jittor::jt_code_checked_axis(0,(i),in0_shape0)*in0_stride0+"
            "jittor::jt_code_checked_axis(1,( j),in0_shape1)*in0_stride1]; out0_p[0];",
        )

    @jt.flag_scope(use_cuda=0)
    def test_tensor_view_2d_direct_and_helper_function(self):
        x = jt.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
        y = jt.code(
            (3, 2), "float32", [x],
            cpu_header="""
                static float weighted_elem(jittor::TensorView<const float, 2> src, int r, int c) {
                    return src(r, c) * 2.0f + static_cast<float>(src.stride_at(0));
                }
                static void transpose_fill(
                    jittor::TensorView<const float, 2> src,
                    jittor::TensorView<float, 2> dst
                ) {
                    for (int r = 0; r < src.size(0); ++r) {
                        for (int c = 0; c < src.size(1); ++c) {
                            dst(c, r) = weighted_elem(src, r, c);
                        }
                    }
                }
                static float sum_const_view(jittor::TensorView<const float, 2> v) {
                    float total = 0.0f;
                    for (int i = 0; i < v.numel(); ++i) total += v[i];
                    return total;
                }
            """,
            cpu_src="""
                transpose_fill(in0_view, out0_view);
                // Verify implicit conversion from mutable out0_view -> TensorView<const float, 2>
                // and out_view alias for single output.
                float total = sum_const_view(out_view);
                out_view(0, 0) += (total > 0.0f ? 0.5f : 0.0f);
            """,
        )
        expected = x.numpy().T * 2.0 + 3.0
        expected[0, 0] += 0.5
        np.testing.assert_allclose(y.numpy(), expected)

    @jt.flag_scope(use_cuda=0)
    def test_tensor_view_with_alias(self):
        x = jt.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype="float32")
        y = jt.code(
            x.shape, x.dtype, [x],
            cpu_src="""
                @alias(mat, in0)
                @alias(dst, out)
                for (int r = 0; r < mat_view.size(0); ++r) {
                    for (int c = 0; c < mat_view.size(1); ++c) {
                        dst_view(r, c) = mat_view(r, c) * 3.0f - 1.0f;
                    }
                }
            """,
        )
        np.testing.assert_allclose(y.numpy(), x.numpy() * 3.0 - 1.0)

    @jt.flag_scope(use_cuda=0)
    def test_tensor_view_zero_dim_scalar(self):
        x = jt.array(7.5, dtype="float32").reshape(())
        y = jt.code(
            (), "float32", [x],
            cpu_header="""
                static float scale_scalar(jittor::TensorView<const float, 0> v) {
                    return v() * 4.0f + static_cast<float>(v.rank() + v.numel());
                }
            """,
            cpu_src="""
                out0_view() = scale_scalar(in0_view);
            """,
        )
        self.assertEqual(tuple(y.shape), ())
        np.testing.assert_allclose(y.numpy(), np.array(31.0, dtype=np.float32))

    @jt.flag_scope(use_cuda=0)
    def test_tensor_view_at_always_checks_without_debug(self):
        x = jt.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
        ok = jt.code(
            (1,), "float32", [x],
            cpu_src="out0_view.at(0) = in0_view.at(1, 2);",
        )
        np.testing.assert_allclose(ok.numpy(), [6.0])

        with self.assertRaises(Exception) as caught:
            jt.code(
                (1,), "float32", [x],
                cpu_src="out0_view.at(0) = in0_view.at(2, 0);",
            ).sync()
        msg = str(caught.exception)
        self.assertIn("out of bounds", msg)
        self.assertIn("axis 0: 2 not in [0, 2)", msg)

    @jt.flag_scope(use_cuda=0)
    def test_debug_mode_valid_and_oob_macros_and_views(self):
        x = jt.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")

        # Valid access passes in debug mode for both @in0/@out0 and TensorView.
        ok = jt.code(
            x.shape, x.dtype, [x],
            data={"_jt_code_debug": 1},
            cpu_src="""
                for (int r = 0; r < in0_shape0; ++r) {
                    for (int c = 0; c < in0_shape1; ++c) {
                        @out0(r, c) = @in0(r, c) + in0_view(r, c);
                    }
                }
            """,
        )
        np.testing.assert_allclose(ok.numpy(), x.numpy() * 2.0)

        # Out-of-bounds @in0(r, c) on axis 1 raises exact error.
        with self.assertRaises(Exception) as caught_macro:
            jt.code(
                (1,), "float32", [x],
                data={"_jt_code_debug": 1, "bad_c": 3},
                cpu_src="int c = (int)data[\"bad_c\"]; @out0(0) = @in0(0, c);",
            ).sync()
        msg = str(caught_macro.exception)
        self.assertIn("out of bounds", msg)
        self.assertIn("axis 1: 3 not in [0, 3)", msg)

        # Negative out-of-bounds @out0(r, c) on axis 0 raises exact error.
        with self.assertRaises(Exception) as caught_neg:
            jt.code(
                x.shape, x.dtype, [x],
                data={"_jt_code_debug": 1, "bad_r": -1},
                cpu_src="int r = (int)data[\"bad_r\"]; @out0(r, 0) = 1.0f;",
            ).sync()
        msg = str(caught_neg.exception)
        self.assertIn("out of bounds", msg)
        self.assertIn("axis 0: -1 not in [0, 2)", msg)

        # Out-of-bounds TensorView::operator() raises exact error.
        with self.assertRaises(Exception) as caught_view:
            jt.code(
                (1,), "float32", [x],
                data={"_jt_code_debug": 1, "bad_r": 2},
                cpu_src="int r = (int)data[\"bad_r\"]; out0_view(0) = in0_view(r, 0);",
            ).sync()
        msg = str(caught_view.exception)
        self.assertIn("out of bounds", msg)
        self.assertIn("axis 0: 2 not in [0, 2)", msg)

        # Out-of-bounds TensorView::operator[] raises exact error.
        with self.assertRaises(Exception) as caught_lin:
            jt.code(
                (1,), "float32", [x],
                data={"_jt_code_debug": 1, "bad_i": 6},
                cpu_src="int idx = (int)data[\"bad_i\"]; out0_view[0] = in0_view[idx];",
            ).sync()
        msg = str(caught_lin.exception)
        self.assertIn("out of bounds", msg)
        self.assertIn("axis 0: 6 not in [0, 6)", msg)

        # Out-of-bounds 0-D TensorView::operator[] raises exact error.
        s = jt.array(2.0, dtype="float32").reshape(())
        with self.assertRaises(Exception) as caught_0d:
            jt.code(
                (), "float32", [s],
                data={"_jt_code_debug": 1, "bad_i": 1},
                cpu_src="int idx = (int)data[\"bad_i\"]; out0_view() = in0_view[idx];",
            ).sync()
        msg = str(caught_0d.exception)
        self.assertIn("out of bounds", msg)
        self.assertIn("axis 0: 1 not in [0, 1)", msg)

    @jt.flag_scope(use_cuda=0)
    def test_debug_and_non_debug_do_not_share_jit_cache(self):
        x = jt.array([10.0, 20.0, 30.0], dtype="float32")
        shared_src = """
            int idx = (int)data["idx"];
            #ifdef JT_CODE_DEBUG
            float dbg_flag = 100.0f;
            #else
            float dbg_flag = 0.0f;
            #endif
            if (idx < in0_shape0) {
                @out0(0) = @in0(idx) + dbg_flag;
            } else {
                @out0(0) = @in0(idx);
            }
        """

        # 1. Compile and run in normal mode first (valid index).
        y_normal = jt.code((1,), "float32", [x], data={"idx": 1}, cpu_src=shared_src)
        np.testing.assert_allclose(y_normal.numpy(), [20.0])

        # 2. Same source in debug mode MUST NOT reuse normal cached kernel:
        #    (a) valid index observes JT_CODE_DEBUG=1 (+100.0f)
        y_dbg_ok = jt.code(
            (1,), "float32", [x],
            data={"idx": 1, "_jt_code_debug": 1},
            cpu_src=shared_src,
        )
        np.testing.assert_allclose(y_dbg_ok.numpy(), [120.0])

        #    (b) out-of-bounds index throws in debug mode
        with self.assertRaises(Exception) as caught:
            jt.code(
                (1,), "float32", [x],
                data={"idx": 3, "_jt_code_debug": 1},
                cpu_src=shared_src,
            ).sync()
        self.assertIn("out of bounds", str(caught.exception))
        self.assertIn("axis 0: 3 not in [0, 3)", str(caught.exception))

        # 3. Normal mode afterwards still runs the non-debug kernel (no cross-contamination).
        y_normal_again = jt.code((1,), "float32", [x], data={"idx": 2}, cpu_src=shared_src)
        np.testing.assert_allclose(y_normal_again.numpy(), [30.0])

    @jt.flag_scope(use_cuda=0)
    def test_debug_mode_propagates_to_backward(self):
        x = jt.array([1.0, 2.0, 3.0], dtype="float32")
        y_ok = jt.code(
            x.shape, x.dtype, [x],
            data={"_jt_code_debug": 1},
            cpu_src="for (int i = 0; i < in0_shape0; ++i) out0_view(i) = in0_view(i) * 2.0f;",
            cpu_grad_src=["for (int i = 0; i < out0_shape0; ++i) out0_view(i) = dout_view(i) * 2.0f;"],
        )
        gx = jt.grad(y_ok.sum(), x)
        np.testing.assert_allclose(gx.numpy(), [2.0, 2.0, 2.0])

        y_bad_bwd = jt.code(
            x.shape, x.dtype, [x],
            data={"_jt_code_debug": 1},
            cpu_src="for (int i = 0; i < in0_shape0; ++i) out0_view(i) = in0_view(i) * 2.0f;",
            cpu_grad_src=["out0_view(0) = dout_view(3);"],
        )
        with self.assertRaises(Exception) as caught:
            jt.grad(y_bad_bwd.sum(), x).sync()
        msg = str(caught.exception)
        self.assertIn("out of bounds", msg)
        self.assertIn("axis 0: 3 not in [0, 3)", msg)

    @jt.flag_scope(use_cuda=0)
    def test_tensor_view_zero_inputs_multi_output_and_vary_shape(self):
        # Zero inputs (IN_SIZE == 0) + multi-output with TensorView
        a, b = jt.code(
            [(3,), (2, 2)], ["float32", "float32"], [],
            cpu_src="""
                for (int i = 0; i < out0_view.size(0); ++i)
                    out0_view(i) = static_cast<float>(i + 1);
                for (int r = 0; r < out1_view.size(0); ++r)
                    for (int c = 0; c < out1_view.size(1); ++c)
                        out1_view(r, c) = static_cast<float>(r * 10 + c);
            """,
        )
        np.testing.assert_allclose(a.numpy(), [1.0, 2.0, 3.0])
        np.testing.assert_allclose(b.numpy(), [[0.0, 1.0], [10.0, 11.0]])

        # Vary shape (-5,) exposes positive capacity 5 via out0_view.size(0)
        src = jt.array([5.0, -4.0, 3.0, -2.0, 1.0], dtype="float32")
        pos = jt.code(
            (-5,), "float32", [src],
            data={"_jt_code_debug": 1},
            cpu_src="""
                int k = 0;
                for (int i = 0; i < in0_view.size(0); ++i) {
                    if (in0_view(i) > 0.0f && k < out0_view.size(0)) {
                        out0_view(k++) = in0_view(i);
                    }
                }
                out0->set_shape({k});
            """,
        )
        np.testing.assert_allclose(pos.numpy(), [5.0, 3.0, 1.0])


class TestCodeOpTensorViewAndDebugCUDA(unittest.TestCase):
    """CUDA end-to-end tests for @VIEWS_DEF/@VIEWS, TensorView device helpers, @alias, and debug mode."""

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "No CUDA found",
    )
    @jt.flag_scope(use_cuda=1)
    def test_cuda_views_def_and_device_helper(self):
        x = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
        y = jt.code(
            x.shape, x.dtype, [x],
            cuda_src="""
                __device__ float transform_elem(jittor::TensorView<const float, 1> v, int i) {
                    return v(i) * 3.0f + 1.0f;
                }
                __global__ void k(@VIEWS_DEF) {
                    int i = blockIdx.x * blockDim.x + threadIdx.x;
                    if (i < in0_view.size(0)) {
                        out0_view(i) = transform_elem(in0_view, i);
                    }
                }
                k<<<1, 32, 0, jt_stream>>>(@VIEWS);
            """,
        )
        np.testing.assert_allclose(y.numpy(), [4.0, 7.0, 10.0, 13.0])

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "No CUDA found",
    )
    @jt.flag_scope(use_cuda=1)
    def test_cuda_2d_tensor_view_with_alias(self):
        x = jt.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
        y = jt.code(
            (3, 2), "float32", [x],
            cuda_header="""
                @alias(src, in0)
                @alias(dst, out0)
            """,
            cuda_src="""
                __global__ void transpose_k(@VIEWS_DEF) {
                    int r = blockIdx.y * blockDim.y + threadIdx.y;
                    int c = blockIdx.x * blockDim.x + threadIdx.x;
                    if (r < src_view.size(0) && c < src_view.size(1)) {
                        dst_view(c, r) = src_view(r, c) + 10.0f;
                    }
                }
                dim3 block(8, 8);
                dim3 grid(1, 1);
                transpose_k<<<grid, block, 0, jt_stream>>>(@VIEWS);
            """,
        )
        np.testing.assert_allclose(y.numpy(), x.numpy().T + 10.0)

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "No CUDA found",
    )
    @jt.flag_scope(use_cuda=1)
    def test_cuda_debug_mode_valid_run(self):
        x = jt.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")

        # Valid debug run with @VIEWS_DEF + TensorView bounds checks + cudaDeviceSynchronize
        y_view = jt.code(
            x.shape, x.dtype, [x],
            data={"_jt_code_debug": 1},
            cuda_src="""
                __global__ void dbg_view_k(@VIEWS_DEF) {
                    int r = blockIdx.y * blockDim.y + threadIdx.y;
                    int c = blockIdx.x * blockDim.x + threadIdx.x;
                    if (r < in0_view.size(0) && c < in0_view.size(1)) {
                        out0_view(r, c) = in0_view(r, c) * 2.0f;
                    }
                }
                dim3 block(8, 8);
                dim3 grid(1, 1);
                dbg_view_k<<<grid, block, 0, jt_stream>>>(@VIEWS);
            """,
        )
        np.testing.assert_allclose(y_view.numpy(), x.numpy() * 2.0)

        # Valid debug run with @ARGS_DEF + @in0/@out0 checked-axis bounds checks
        with jt.flag_scope(use_nvrtc=0):
            y_macro = jt.code(
                x.shape, x.dtype, [x],
                data={"_jt_code_debug": 1},
                cuda_src="""
                    __global__ void dbg_macro_k(@ARGS_DEF) {
                        @PRECALC
                        int r = blockIdx.y * blockDim.y + threadIdx.y;
                        int c = blockIdx.x * blockDim.x + threadIdx.x;
                        if (r < in0_shape0 && c < in0_shape1) {
                            @out0(r, c) = @in0(r, c) + 5.0f;
                        }
                    }
                    dim3 block(8, 8);
                    dim3 grid(1, 1);
                    dbg_macro_k<<<grid, block, 0, jt_stream>>>(@ARGS);
                """,
            )
            np.testing.assert_allclose(y_macro.numpy(), x.numpy() + 5.0)


if __name__ == "__main__":
    unittest.main()
