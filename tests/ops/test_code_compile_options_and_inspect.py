import ast
from pathlib import Path
import re
import unittest

import numpy as np
import pytest

import jittor as jt
from jittor._core.code_compile import _format_compile_flags


class TestCodeCompileOptionsAndInspect:
    def test_jt_code_identity_preserved(self):
        assert jt.code is jt._native_code
        assert hasattr(jt, "dump_code_source")
        assert hasattr(jt, "inspect_code")
        assert "dump_code_source" in jt.__all__
        assert "inspect_code" in jt.__all__

    def test_code_compile_module_parses_as_python37(self):
        path = Path(jt.__file__).resolve().parent / "_core" / "code_compile.py"
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 7))

    def test_format_compile_flags_and_validation(self):
        assert _format_compile_flags() == ""
        assert _format_compile_flags(flags="", include_dirs=(), defines={}) == ""
        assert _format_compile_flags(flags="   ", include_dirs=[], defines=None) == ""

        formatted = _format_compile_flags(
            flags=["-O2", "-DFROM_FLAG=7"],
            include_dirs=["/tmp/simple_inc", Path("/tmp/dir with spaces")],
            defines={"MY_VAL": 42, "FLAG_ONLY": None, "FLAG_T": True, "FLAG_F": False},
        )
        assert formatted.startswith("FLAGS: ")
        assert formatted.endswith(" ")
        assert "-I/tmp/simple_inc" in formatted
        assert "-I'/tmp/dir with spaces'" in formatted or '-I"/tmp/dir with spaces"' in formatted
        assert "-DMY_VAL=42" in formatted
        assert "-DFLAG_ONLY" in formatted
        assert "-DFLAG_T=1" in formatted
        assert "-DFLAG_F=0" in formatted
        assert "-O2 -DFROM_FLAG=7" in formatted

        seq_def = _format_compile_flags(defines=("ALPHA", "BETA_2"))
        assert seq_def == "FLAGS: -DALPHA -DBETA_2 "

        # Newlines / CR rejected in every field
        for kwargs in (
            {"flags": "-DFOO=1\n-DBAR=2"},
            {"flags": ["-DFOO=1\r"]},
            {"include_dirs": ["/tmp/bad\npath"]},
            {"include_dirs": ["/tmp/bad\rpath"]},
            {"defines": {"FOO\n": 1}},
            {"defines": {"FOO": "1\n2"}},
            {"defines": {"FOO": "1\r2"}},
        ):
            with pytest.raises(ValueError):
                _format_compile_flags(**kwargs)

        # Invalid C identifiers rejected
        for bad_name in ("", "123ABC", "FOO-BAR", "FOO BAR", "FOO=1", "a.b"):
            with pytest.raises(ValueError):
                _format_compile_flags(defines={bad_name: 1})

        # Bare path / bare string footguns rejected
        with pytest.raises(TypeError):
            _format_compile_flags(include_dirs="/tmp/not_a_sequence")
        with pytest.raises(TypeError):
            _format_compile_flags(include_dirs=Path("/tmp/not_a_sequence"))
        with pytest.raises(TypeError):
            _format_compile_flags(defines="NOT_A_MAPPING")

        # Quotes inside include_dirs rejected
        with pytest.raises(ValueError):
            _format_compile_flags(include_dirs=["/tmp/bad'quote"])
        with pytest.raises(ValueError):
            _format_compile_flags(include_dirs=['/tmp/bad"quote'])

    def test_jt_code_defines_flags_and_include_dirs_all_overloads(self, tmp_path):
        inc_plain = tmp_path / "inc_plain"
        inc_plain.mkdir()
        (inc_plain / "plain_const.h").write_text("#define PLAIN_HDR_VAL 19\n", encoding="utf-8")

        inc_space = tmp_path / "dir with spaces"
        inc_space.mkdir()
        (inc_space / "space_const.h").write_text("#define SPACE_HDR_VAL 23\n", encoding="utf-8")

        a = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

        with jt.flag_scope(use_cuda=0):
            # 1. Single-output overload with defines, flags, and include_dirs (including spaces)
            out1 = jt.code(
                a.shape,
                a.dtype,
                [a],
                cpu_header='#include "plain_const.h"\n#include "space_const.h"\n',
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @out0(i) = @in0(i) + MY_VAL + FLAG_VAL + PLAIN_HDR_VAL + SPACE_HDR_VAL;
                    }
                """,
                defines={"MY_VAL": 42},
                flags="-DFLAG_VAL=7",
                include_dirs=[str(inc_plain), inc_space],
            )
            np.testing.assert_allclose(out1.numpy(), a.numpy() + 42 + 7 + 19 + 23)

            # 2. defines with None / True / False and sequence form
            out_bool = jt.code(
                [4],
                "int32",
                [],
                cpu_src="""
                    #ifdef FLAG_ONLY
                        @out0(0) = 1;
                    #else
                        @out0(0) = 0;
                    #endif
                    @out0(1) = FLAG_TRUE;
                    @out0(2) = FLAG_FALSE;
                    @out0(3) = EXTRA_SEQ;
                """,
                defines={"FLAG_ONLY": None, "FLAG_TRUE": True, "FLAG_FALSE": False},
                flags=["-DEXTRA_SEQ=9"],
            )
            np.testing.assert_array_equal(out_bool.numpy(), np.array([1, 1, 0, 9], dtype=np.int32))

            out_seq_def = jt.code(
                [2],
                "int32",
                [],
                cpu_src="""
                    #ifdef SEQ_A
                        @out0(0) = 11;
                    #else
                        @out0(0) = 0;
                    #endif
                    #ifdef SEQ_B
                        @out0(1) = 22;
                    #else
                        @out0(1) = 0;
                    #endif
                """,
                defines=("SEQ_A", "SEQ_B"),
            )
            np.testing.assert_array_equal(out_seq_def.numpy(), np.array([11, 22], dtype=np.int32))

            # 3. Multi-output overload with defines & include_dirs
            b, c = jt.code(
                [a.shape, a.shape],
                [a.dtype, a.dtype],
                [a],
                cpu_header='#include "space_const.h"\n',
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @out0(i) = @in0(i) * MULT_A;
                        @out1(i) = @in0(i) + SPACE_HDR_VAL;
                    }
                """,
                defines={"MULT_A": 3},
                include_dirs=[str(inc_space)],
            )
            np.testing.assert_allclose(b.numpy(), a.numpy() * 3)
            np.testing.assert_allclose(c.numpy(), a.numpy() + 23)

            # 4. Explicit-output overload with defines & flags
            dst = jt.zeros((4,), dtype="float32")
            dst.sync()
            jt.code(
                [a],
                [dst],
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @out0(i) = @in0(i) + EXPLICIT_ADD + EXPLICIT_FLAG;
                    }
                """,
                defines={"EXPLICIT_ADD": 100},
                flags="-DEXPLICIT_FLAG=5",
            )
            np.testing.assert_allclose(dst.numpy(), a.numpy() + 105)

            # 5. Keyword-only invocation (nargs_pos == 0)
            kw_out = jt.code(
                shape=a.shape,
                dtype=a.dtype,
                inputs=[a],
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i) + KW_VAL;",
                defines={"KW_VAL": 13},
            )
            np.testing.assert_allclose(kw_out.numpy(), a.numpy() + 13)

            # 6. Preserving pre-existing compile_options in flag_scope
            with jt.flag_scope(compile_options={"FLAGS: -DEXISTING_OPT=31 ": 1}):
                merged = jt.code(
                    [1],
                    "int32",
                    [],
                    cpu_src="@out0(0) = EXISTING_OPT + ADDED_OPT;",
                    defines={"ADDED_OPT": 12},
                )
                assert int(merged.item()) == 43

            # 7. Eager execution (lazy_execution=0) works with defines
            with jt.flag_scope(lazy_execution=0):
                eager = jt.code(
                    [1],
                    "int32",
                    [],
                    cpu_src="@out0(0) = EAGER_DEF;",
                    defines={"EAGER_DEF": 77},
                )
                assert int(eager.item()) == 77

            # 8. Expression define containing spaces works through shsplit + shell
            expr_out = jt.code(
                [1],
                "int32",
                [],
                cpu_src="@out0(0) = (MY_EXPR) * 2;",
                defines={"MY_EXPR": "1 + 2"},
            )
            assert int(expr_out.item()) == 6

            # 9. Empty compile options attach no FLAGS: entry
            with jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
                empty_opt = jt.code(
                    [1],
                    "int32",
                    [],
                    cpu_src="@out0(0) = 5;",
                    flags="",
                    include_dirs=(),
                    defines={},
                )
                assert not any(k.startswith("FLAGS:") for k in empty_opt.compile_options)
                assert int(empty_opt.item()) == 5

            # 10. Validation errors propagate directly from jt.code
            with pytest.raises(ValueError):
                jt.code([1], "int32", [], cpu_src="@out0(0) = 1;", flags="-DX=1\n-DY=2")
            with pytest.raises(ValueError):
                jt.code([1], "int32", [], cpu_src="@out0(0) = 1;", defines={"1BAD": 1})

    def test_compile_code_default_data_and_compile_options_isolation(self, tmp_path):
        inc_dir = tmp_path / "compile code inc"
        inc_dir.mkdir()
        (inc_dir / "cc_hdr.h").write_text("#define CC_OFFSET 4\n", encoding="utf-8")

        shared_src = """
            for (int i = 0; i < in0_shape0; ++i) {
                @out0(i) = @in0(i) * SCALE + data["bias"] + data["extra"] + CC_OFFSET + EXTRA_F;
            }
        """

        k1 = jt.compile_code(
            cpu_header='#include "cc_hdr.h"\n',
            cpu_src=shared_src,
            default_data={"bias": 3.0, "extra": 2.0},
            defines={"SCALE": 5},
            include_dirs=[inc_dir],
            flags="-DEXTRA_F=1",
        )
        # Same source & header, different defines -> must stay isolated!
        k2 = jt.compile_code(
            cpu_header='#include "cc_hdr.h"\n',
            cpu_src=shared_src,
            default_data={"bias": 3.0, "extra": 2.0},
            defines={"SCALE": 17},
            include_dirs=[str(inc_dir)],
            flags="-DEXTRA_F=10",
        )

        x = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        with jt.flag_scope(use_cuda=0):
            # Default data
            y1 = k1(x.shape, x.dtype, [x])
            np.testing.assert_allclose(y1.numpy(), x.numpy() * 5 + 3.0 + 2.0 + 4 + 1)

            # Call-time data override preserves non-overridden default_data keys
            y1_ovr = k1(x.shape, x.dtype, [x], data={"bias": 10.0})
            np.testing.assert_allclose(y1_ovr.numpy(), x.numpy() * 5 + 10.0 + 2.0 + 4 + 1)

            # Second handle with identical source uses its own defines/flags
            y2 = k2(x.shape, x.dtype, [x])
            np.testing.assert_allclose(y2.numpy(), x.numpy() * 17 + 3.0 + 2.0 + 4 + 10)

            # Multi-output compile_code with defines and eager mode
            k_multi = jt.compile_code(
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @out0(i) = @in0(i) * M_SCALE;
                        @out1(i) = @in0(i) + M_BIAS;
                    }
                """,
                defines={"M_SCALE": 6, "M_BIAS": 8},
            )
            with jt.flag_scope(lazy_execution=0):
                m0, m1 = k_multi([x.shape, x.shape], [x.dtype, x.dtype], [x])
                np.testing.assert_allclose(m0.numpy(), x.numpy() * 6)
                np.testing.assert_allclose(m1.numpy(), x.numpy() + 8)

            # compile_code preserves pre-existing compile_options in flag_scope
            k_merge = jt.compile_code(
                cpu_src="@out0(0) = SCOPE_OPT + HANDLE_OPT;",
                defines={"HANDLE_OPT": 9},
            )
            with jt.flag_scope(compile_options={"FLAGS: -DSCOPE_OPT=20 ": 1}):
                assert int(k_merge([1], "int32", []).item()) == 29

        # Validation errors on compile_code
        with pytest.raises(ValueError):
            jt.compile_code(cpu_src="@out0(0) = 1;", flags="-DA=1\n")
        with pytest.raises(ValueError):
            jt.compile_code(cpu_src="@out0(0) = 1;", defines={"BAD-ID": 1})

    def test_dump_code_source_and_inspect_code(self, monkeypatch):
        x = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))

        with jt.flag_scope(use_cuda=0, lazy_execution=1, auto_flush_ops=0):
            # 1. Lazy jt.code CPU output
            y = jt.code(
                x.shape,
                x.dtype,
                [x],
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @out0(i) = @in0(i) * 2.0f;
                    }
                """,
            )
            src = jt.dump_code_source(y)
            assert '#line 1 "jt.code source"' in src
            assert "#define JIT_cpu 1" in src
            assert "out0_p[" in src
            assert "in0_p[" in src

            info = jt.inspect_code(y)
            assert set(info.keys()) == {
                "source",
                "compile_backend",
                "nvrtc_eligible",
                "nvrtc_reason",
            }
            assert info["source"] == src
            assert info["compile_backend"] == "cpu"
            assert info["nvrtc_eligible"] is False
            assert isinstance(info["nvrtc_reason"], str)

            # Inspecting did not break subsequent execution
            np.testing.assert_allclose(y.numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32))

            # 2. Finished Var raises a helpful error
            with pytest.raises(RuntimeError, match=r"unexecuted.*lazy_execution|sync"):
                jt.dump_code_source(y)
            with pytest.raises(RuntimeError, match=r"unexecuted.*lazy_execution|sync"):
                jt.inspect_code(y)

            # 3. Non-CodeOp lazy Var and leaf Var raise RuntimeError
            add_var = x + x
            with pytest.raises(RuntimeError, match=r"jt\.code"):
                jt.dump_code_source(add_var)
            with pytest.raises(RuntimeError, match=r"unexecuted|jt\.code"):
                jt.dump_code_source(x)

            # 4. Lazy compile_code output with scalar_names
            handle = jt.compile_code(
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @out0(i) = @in0(i) * alpha + beta;
                    }
                """,
                scalar_names=("alpha", "beta"),
            )
            z = handle(x.shape, x.dtype, [x], scalars=(3.0, 1.0))
            z_src = jt.dump_code_source(z)
            assert "const double alpha = scalar_args[0];" in z_src
            assert "const double beta = scalar_args[1];" in z_src
            assert '#line 2 "jt.code source"' in z_src
            assert "out0_p[" in z_src
            np.testing.assert_allclose(z.numpy(), np.array([4.0, 7.0, 10.0], dtype=np.float32))

            # 5. CUDA-only jt.code source expansion works even under use_cuda=0
            #    (no GPU execution or nvcc invocation required).
            cuda_src_text = (
                "__global__ static void my_inspect_k(@ARGS_DEF) {\n"
                "    @PRECALC\n"
                "    // } brace in comment\n"
                "    const char* s = \"}\";\n"
                "    char c = '}';\n"
                "    int i = threadIdx.x;\n"
                "    if (i < in0_shape0) @out0(i) = @in0(i) + 1;\n"
                "}\n"
                "my_inspect_k<<<1, 32>>>(@ARGS);\n"
            )
            cuda_var = jt.code(x.shape, x.dtype, [x], cuda_src=cuda_src_text)
            c_info = jt.inspect_code(cuda_var)
            assert "#define JIT_cuda 1" in c_info["source"]
            assert "my_inspect_k" in c_info["source"]
            assert "out0_p[" in c_info["source"]
            assert c_info["compile_backend"] in ("nvcc", "nvrtc")
            assert c_info["nvrtc_eligible"] is (c_info["compile_backend"] == "nvrtc")

            # 6. Dual-source (cpu_src + cuda_src) inspected under use_cuda=0 selects CPU
            dual_var = jt.code(
                x.shape,
                x.dtype,
                [x],
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i) + 2;",
                cuda_src=cuda_src_text,
            )
            dual_info = jt.inspect_code(dual_var)
            assert "#define JIT_cpu 1" in dual_info["source"]
            assert dual_info["compile_backend"] == "cpu"
            assert dual_info["nvrtc_eligible"] is False

            # 7. inspect_code delegates to core._nvrtc_code_explain_var when present
            monkeypatch.setattr(
                jt.core,
                "_nvrtc_code_explain_var",
                lambda v: ("nvrtc", ""),
                raising=False,
            )
            mocked_nvrtc = jt.inspect_code(cuda_var)
            assert mocked_nvrtc["compile_backend"] == "nvrtc"
            assert mocked_nvrtc["nvrtc_eligible"] is True
            assert mocked_nvrtc["nvrtc_reason"] == ""

            monkeypatch.setattr(
                jt.core,
                "_nvrtc_code_explain_var",
                lambda v: ("nvcc", "custom FLAGS"),
                raising=False,
            )
            mocked_nvcc = jt.inspect_code(cuda_var)
            assert mocked_nvcc["compile_backend"] == "nvcc"
            assert mocked_nvcc["nvrtc_eligible"] is False
            assert mocked_nvcc["nvrtc_reason"] == "custom FLAGS"

            # 8. CUDA compile_code with scalar_names + comments/strings with '}' in __global__
            cuda_handle = jt.compile_code(
                cuda_src=(
                    "__global__ static void my_scalar_k(@ARGS_DEF, double a) {\n"
                    "    // } unmatched brace in comment\n"
                    "    const char* s = \"}\";\n"
                    "    char c = '}';\n"
                    "    @PRECALC\n"
                    "    int i = threadIdx.x;\n"
                    "    if (i < in0_shape0) @out0(i) = @in0(i) + a;\n"
                    "}\n"
                    "my_scalar_k<<<1, 32>>>(@ARGS, alpha);\n"
                ),
                scalar_names=("alpha", "beta"),
            )
            ch_var = cuda_handle(x.shape, x.dtype, [x], scalars=(2.0, 3.0))
            ch_src = jt.dump_code_source(ch_var)
            # Scalar bindings must be injected after __global__ body, with #line 9
            idx_body_end = ch_src.index("@out0(i) = @in0(i) + a;") if "@out0" in ch_src else ch_src.index("out0_p[")
            idx_bindings = ch_src.index("const double alpha = scalar_args[0];")
            idx_line9 = ch_src.index('#line 9 "jt.code source"')
            idx_launch = ch_src.index("my_scalar_k<<<1, 32>>>")
            assert idx_body_end < idx_bindings < idx_line9 < idx_launch
            # Release CUDA-only lazy Vars created purely for inspection under
            # use_cuda=0 so exiting flag_scope does not flush them on CPU.
            del cuda_var, ch_var

    def test_compile_code_scalar_bindings_preserve_line_numbers(self):
        # Line 1: empty (after opening triple quote)
        # Line 2: double v = alpha;
        # Line 3: double w = beta;
        # Line 4: // comment line
        # Line 5: UNDEFINED_SYNTAX_ERROR_LINE_5;
        src_err_line5 = (
            "\n"
            "double v = alpha;\n"
            "double w = beta;\n"
            "// comment line\n"
            "UNDEFINED_SYNTAX_ERROR_LINE_5;\n"
            "out0_p[0] = v + w;\n"
        )
        handle5 = jt.compile_code(
            cpu_src=src_err_line5,
            scalar_names=("alpha", "beta"),
        )

        # Also check line 1 directly (no leading newline)
        src_err_line1 = "UNDEFINED_SYNTAX_ERROR_LINE_1 + alpha + beta + gamma;\n"
        handle1 = jt.compile_code(
            cpu_src=src_err_line1,
            scalar_names=("alpha", "beta", "gamma"),
        )

        with jt.flag_scope(use_cuda=0):
            with pytest.raises(RuntimeError) as exc5:
                handle5([1], "float32", [], scalars=(1.0, 2.0)).sync()
            msg5 = str(exc5.value)
            assert re.search(r'jt\.code source"?[: ]+5\b', msg5), (
                f"Expected compile error to report jt.code source line 5, got:\n{msg5}"
            )

            with pytest.raises(RuntimeError) as exc1:
                handle1([1], "float32", [], scalars=(1.0, 2.0, 3.0)).sync()
            msg1 = str(exc1.value)
            assert re.search(r'jt\.code source"?[: ]+1\b', msg1), (
                f"Expected compile error to report jt.code source line 1, got:\n{msg1}"
            )

    def test_inspect_code_integrates_live_nvrtc_diagnostics(self):
        with jt.flag_scope(use_cuda=0, lazy_execution=1):
            x = jt.array(np.arange(4, dtype=np.float32))
            cpu_var = jt.code(
                x.shape, x.dtype, [x],
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out(i) = @in0(i);",
            )
            info = jt.inspect_code(cpu_var)
            assert info["compile_backend"] == "cpu"
            assert info["nvrtc_eligible"] is False
            assert "CPU" in info["nvrtc_reason"] or info["nvrtc_reason"] == ""
            assert "void CodeOp::jit_run()" in info["source"]

        from _helpers import capability as _test_capability
        if not _test_capability.check_accelerator("cuda", backend=jt).enabled:
            return
        if not jt.core._nvrtc_stats()[0]:
            return

        with jt.flag_scope(use_cuda=1, use_nvrtc=1, lazy_execution=1):
            x = jt.array(np.arange(16, dtype=np.float32))
            good_var = jt.code(
                x.shape, x.dtype, [x],
                cuda_src=(
                    "// leading comment before kernel\n"
                    "__global__ static void inspect_ok_k(@ARGS_DEF) {\n"
                    "    @PRECALC\n"
                    "    int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                    "    if (i < in0_shape0) @out0(i) = @in0(i) + (in0_type)1.0f;\n"
                    "}\n"
                    "inspect_ok_k<<<1, 32>>>(@ARGS);\n"
                ),
            )
            good_info = jt.inspect_code(good_var)
            assert good_info["compile_backend"] == "nvrtc"
            assert good_info["nvrtc_eligible"] is True
            assert good_info["nvrtc_reason"] == ""
            assert "inspect_ok_k" in good_info["source"]

            flagged_var = jt.code(
                x.shape, x.dtype, [x],
                cuda_src=(
                    "__global__ static void inspect_flag_k(@ARGS_DEF) {\n"
                    "    @PRECALC\n"
                    "    int i = threadIdx.x + blockIdx.x * blockDim.x;\n"
                    "    if (i < in0_shape0) @out0(i) = @in0(i) * (in0_type)MY_K;\n"
                    "}\n"
                    "inspect_flag_k<<<1, 32>>>(@ARGS);\n"
                ),
                defines={"MY_K": 3},
            )
            flagged_info = jt.inspect_code(flagged_var)
            assert flagged_info["compile_backend"] == "nvcc"
            assert flagged_info["nvrtc_eligible"] is False
            assert "FLAGS" in flagged_info["nvrtc_reason"]
            np.testing.assert_allclose(
                flagged_var.numpy(), np.arange(16, dtype=np.float32) * 3.0
            )


if __name__ == "__main__":
    unittest.main()
