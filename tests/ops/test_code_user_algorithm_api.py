import ast
from pathlib import Path
import re
import sys
import types
import unittest

import numpy as np
import pytest

import jittor as jt
from jittor._core.code_compile import NamedOutputs


class TestCodeUserAlgorithmAPI:
    def test_python37_ast_compatibility(self):
        core_dir = Path(jt.__file__).resolve().parent / "_core"
        for filename in ("code_user_api.py", "code_compile.py"):
            path = core_dir / filename
            ast.parse(
                path.read_text(encoding="utf-8"),
                filename=str(path),
                feature_version=(3, 7),
            )

    def test_exports_and_native_code_identity(self):
        assert jt.code is jt._native_code
        assert jt.NamedOutputs is NamedOutputs
        assert "NamedOutputs" in jt.__all__
        assert hasattr(jt.core, "_code_host_body_offset")

    def test_named_outputs_container_semantics(self):
        with jt.flag_scope(use_cuda=0, lazy_execution=1, auto_flush_ops=0):
            a = jt.array(np.array([1.0, 2.0], dtype=np.float32))
            b = jt.array(np.array([3.0, 4.0, 5.0], dtype=np.float32))
            out = NamedOutputs(("first", "second"), (a, b))
            assert isinstance(out, tuple)
            assert len(out) == 2
            x0, x1 = out
            assert x0 is a and x1 is b
            assert out[0] is a and out[1] is b
            assert out[:1] == (a,)
            assert out["first"] is a and out["second"] is b
            assert out.first is a and out.second is b
            assert out.keys() == ("first", "second")
            assert out.items() == (("first", a), ("second", b))
            assert out.as_dict() == {"first": a, "second": b}
            assert "first" in dir(out) and "second" in dir(out)

            rep = repr(out)
            assert "NamedOutputs(" in rep
            assert "first=Var(" in rep
            assert "second=Var(" in rep

            with pytest.raises(KeyError):
                _ = out["missing"]
            with pytest.raises(AttributeError):
                _ = out.missing
            with pytest.raises(ValueError):
                NamedOutputs(("a",), (a, b))
            with pytest.raises(ValueError):
                NamedOutputs(("dup", "dup"), (a, b))

    def test_named_io_like_output_names_and_explicit_dict(self):
        x = jt.array(np.array([3.0, -2.0, 7.0, 1.0], dtype=np.float32))
        y = jt.array(np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32))

        with jt.flag_scope(use_cuda=0):
            # 1. like=x + named inputs dict
            out_like = jt.code(
                like=x,
                inputs={"lhs": x, "rhs": y},
                cpu_src="""
                    for (int i = 0; i < lhs_shape0; ++i) {
                        @out0(i) = @lhs(i) + @rhs(i);
                    }
                """,
            )
            assert isinstance(out_like, jt.Var)
            np.testing.assert_allclose(out_like.numpy(), x.numpy() + y.numpy())

            # 2. single output + output_names=("res",) returns single Var
            out_single_named = jt.code(
                x.shape,
                x.dtype,
                [x, y],
                input_names=("a_in", "b_in"),
                output_names=("res",),
                cpu_src="""
                    for (int i = 0; i < a_in_shape0; ++i) {
                        @res(i) = @a_in(i) * 2.0f + @b_in(i);
                    }
                """,
            )
            assert isinstance(out_single_named, jt.Var)
            np.testing.assert_allclose(
                out_single_named.numpy(), x.numpy() * 2.0 + y.numpy()
            )

            # 3. outputs={"min_v": ..., "max_v": ...} returns NamedOutputs
            stats = jt.code(
                outputs={"min_v": ((1,), x.dtype), "max_v": ((1,), x.dtype)},
                inputs={"vals": x},
                cpu_src="""
                    float mn = @vals(0);
                    float mx = @vals(0);
                    for (int i = 1; i < vals_shape0; ++i) {
                        float v = @vals(i);
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    @min_v(0) = mn;
                    @max_v(0) = mx;
                """,
            )
            assert isinstance(stats, NamedOutputs)
            assert isinstance(stats, tuple)
            mn_v, mx_v = stats
            assert float(mn_v.item()) == -2.0
            assert float(mx_v.item()) == 7.0
            assert stats.min_v is mn_v
            assert stats["max_v"] is mx_v
            assert set(stats.as_dict().keys()) == {"min_v", "max_v"}

            # 4. Positional dict outputs: jt.code({"y": (shape, dtype)}, {"x": x}, ...)
            pos_named = jt.code(
                {"scaled": (x.shape, x.dtype)},
                {"src": x},
                cpu_src="""
                    for (int i = 0; i < src_shape0; ++i) {
                        @scaled(i) = @src(i) * 3.0f;
                    }
                """,
            )
            assert isinstance(pos_named, NamedOutputs)
            assert pos_named.keys() == ("scaled",)
            np.testing.assert_allclose(pos_named.scaled.numpy(), x.numpy() * 3.0)

            # 5. Positional (shape, dtype, dict_inputs)
            pos_dict_in = jt.code(
                x.shape,
                x.dtype,
                {"vec": x},
                cpu_src="""
                    for (int i = 0; i < vec_shape0; ++i) {
                        @out0(i) = @vec(i) + 5.0f;
                    }
                """,
            )
            assert isinstance(pos_dict_in, jt.Var)
            np.testing.assert_allclose(pos_dict_in.numpy(), x.numpy() + 5.0)

            # 6. Explicit-output in-place dict: outputs={"cache": cache}
            cache = jt.array(np.zeros((3, 4), dtype=np.float32))
            res_exp = jt.code(
                inputs={"row": x},
                outputs={"cache": cache},
                cpu_src="""
                    for (int i = 0; i < row_shape0; ++i) {
                        @cache(1, i) = @row(i) + 1.0f;
                    }
                """,
            )
            assert isinstance(res_exp, NamedOutputs)
            assert res_exp.keys() == ("cache",)
            arr = cache.numpy()
            np.testing.assert_allclose(arr[1], x.numpy() + 1.0)
            np.testing.assert_allclose(arr[0], np.zeros(4, dtype=np.float32))
            np.testing.assert_allclose(arr[2], np.zeros(4, dtype=np.float32))

            # Positional explicit-output dict: jt.code([x], {"cache": cache}, ...)
            res_exp2 = jt.code(
                [y],
                {"cache": cache},
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @cache(2, i) = @in0(i);
                    }
                """,
            )
            assert isinstance(res_exp2, NamedOutputs)
            arr2 = cache.numpy()
            np.testing.assert_allclose(arr2[1], x.numpy() + 1.0)
            np.testing.assert_allclose(arr2[2], y.numpy())

    def test_validation_errors(self):
        x = jt.array(np.array([1.0, 2.0], dtype=np.float32))
        cache = jt.zeros((2,), dtype="float32")
        src = "for (int i = 0; i < out0_shape0; ++i) @out0(i) = 0;"

        # Mutual exclusivity of like=
        with pytest.raises(ValueError):
            jt.code(x.shape, x.dtype, like=x, cpu_src=src)
        with pytest.raises(ValueError):
            jt.code(like=x, shape=x.shape, dtype=x.dtype, cpu_src=src)
        with pytest.raises(ValueError):
            jt.code(like=x, outputs={"y": (x.shape, x.dtype)}, cpu_src=src)
        with pytest.raises(TypeError):
            jt.code(like=(2,), inputs=[x], cpu_src=src)

        # Invalid identifiers
        for bad in ("", "1bad", "a-b", "a b", "foo.bar"):
            with pytest.raises(ValueError):
                jt.code(like=x, inputs={bad: x}, cpu_src=src)
            with pytest.raises(ValueError):
                jt.code(outputs={bad: (x.shape, x.dtype)}, inputs=[x], cpu_src=src)
            with pytest.raises(ValueError):
                jt.code(like=x, inputs=[x], scratch={bad: (x.shape, x.dtype)}, cpu_src=src)
            with pytest.raises(ValueError):
                jt.code(like=x, inputs=[x], params={bad: 1}, cpu_src=src)

        # Duplicate names across inputs, outputs, scratch, params
        with pytest.raises(ValueError):
            jt.code(outputs={"dup": (x.shape, x.dtype)}, inputs={"dup": x}, cpu_src=src)
        with pytest.raises(ValueError):
            jt.code(like=x, inputs={"dup": x}, scratch={"dup": (x.shape, x.dtype)}, cpu_src=src)
        with pytest.raises(ValueError):
            jt.code(like=x, inputs={"dup": x}, params={"dup": 1}, cpu_src=src)
        with pytest.raises(ValueError):
            jt.code(
                outputs={"dup": (x.shape, x.dtype)},
                inputs=[x],
                scratch={"dup": (x.shape, x.dtype)},
                cpu_src=src,
            )
        with pytest.raises(ValueError):
            jt.code(
                outputs={"dup": (x.shape, x.dtype)},
                inputs=[x],
                params={"dup": 1},
                cpu_src=src,
            )
        with pytest.raises(ValueError):
            jt.code(
                like=x,
                inputs=[x],
                scratch={"dup": (x.shape, x.dtype)},
                params={"dup": 1},
                cpu_src=src,
            )

        # Mixed Var and (shape, dtype) in outputs dict
        with pytest.raises(ValueError):
            jt.code(outputs={"a": (x.shape, x.dtype), "b": cache}, inputs=[x], cpu_src=src)
        # Empty outputs dict
        with pytest.raises(ValueError):
            jt.code(outputs={}, inputs=[x], cpu_src=src)
        # Scratch with explicit outputs
        with pytest.raises(ValueError):
            jt.code(
                inputs=[x],
                outputs={"cache": cache},
                scratch={"tmp": (x.shape, x.dtype)},
                cpu_src=src,
            )
        # Bare string footguns
        with pytest.raises(TypeError):
            jt.code(like=x, inputs=[x], input_names="ab", cpu_src=src)
        with pytest.raises(TypeError):
            jt.code(like=x, inputs=[x], output_names="ab", cpu_src=src)
        # Unknown kwarg
        with pytest.raises(TypeError):
            jt.code(like=x, inputs=[x], cpu_src=src, totally_unknown_kwarg=123)
        # pure + uses_rng conflict
        with pytest.raises(ValueError):
            jt.code(like=x, inputs=[x], cpu_src=src, pure=True, uses_rng=True)
        # cuda_kernel + cuda_src conflict
        with pytest.raises(ValueError):
            jt.code(
                like=x,
                inputs=[x],
                cuda_kernel="__global__ void k() {}",
                cuda_src="/* conflict */",
            )

    def test_typed_params_bit_exact_int64_zero_recompile_and_line_numbers(self):
        big_pos = (1 << 60) + 12345
        big_neg = -(1 << 61) - 7
        i64_max = (1 << 63) - 1
        i64_min = -(1 << 63)
        u64_big = (1 << 64) - 13

        with jt.flag_scope(use_cuda=0):
            # 1. Bit-exact 64-bit signed & unsigned integers + bool/i32/u32/f32/f64
            i64_src = """
                // 中文注释验证 UTF-8 offset 正确性
                @out0(0) = p_pos;
                @out0(1) = p_neg;
                @out0(2) = p_max;
                @out0(3) = p_min;
                @out0(4) = static_cast<int64_t>(p_i32);
                @out0(5) = static_cast<int64_t>(p_u32);
                @out0(6) = p_flag ? 1 : 0;
            """
            res_i64 = jt.code(
                [7],
                "int64",
                [],
                cpu_src=i64_src,
                params={
                    "p_pos": big_pos,
                    "p_neg": big_neg,
                    "p_max": ("i64", i64_max),
                    "p_min": ("i64", i64_min),
                    "p_i32": ("i32", -123456789),
                    "p_u32": ("u32", 3000000000),
                    "p_flag": True,
                },
            )
            np.testing.assert_array_equal(
                res_i64.numpy(),
                np.array(
                    [big_pos, big_neg, i64_max, i64_min, -123456789, 3000000000, 1],
                    dtype=np.int64,
                ),
            )

            res_u64 = jt.code(
                [1],
                "uint64",
                [],
                cpu_src="@out0(0) = p_u64;",
                params={"p_u64": ("u64", u64_big)},
            )
            assert int(res_u64.numpy()[0]) == u64_big

            res_flt = jt.code(
                [3],
                "float64",
                [],
                cpu_src="""
                    @out0(0) = p_f64;
                    @out0(1) = static_cast<double>(p_f32);
                    @out0(2) = p_bool ? 10.0 : -10.0;
                """,
                params={
                    "p_f64": 1.25e-9,
                    "p_f32": ("f32", 3.5),
                    "p_bool": ("bool", False),
                },
            )
            np.testing.assert_allclose(
                res_flt.numpy(), np.array([1.25e-9, 3.5, -10.0], dtype=np.float64)
            )

            # 2. Range errors on integer params
            with pytest.raises(ValueError):
                jt.code([1], "int64", [], cpu_src="@out0(0) = x;", params={"x": 1 << 63})
            with pytest.raises(ValueError):
                jt.code([1], "int64", [], cpu_src="@out0(0) = x;", params={"x": -(1 << 63) - 1})
            with pytest.raises(ValueError):
                jt.code([1], "int64", [], cpu_src="@out0(0) = x;", params={"x": ("i32", 1 << 31)})
            with pytest.raises(ValueError):
                jt.code([1], "int64", [], cpu_src="@out0(0) = x;", params={"x": ("u32", -1)})
            with pytest.raises(ValueError):
                jt.code([1], "int64", [], cpu_src="@out0(0) = x;", params={"x": ("u64", -1)})
            with pytest.raises(ValueError):
                jt.code([1], "int64", [], cpu_src="@out0(0) = x;", params={"x": ("badtag", 1)})

            # 3. Changing param values (and key order) produces IDENTICAL source (zero recompile)
            zero_recomp_src = """
                @out0(0) = static_cast<double>(cX) + eps + (flag ? 1.0 : 0.0);
            """
            with jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
                v1 = jt.code(
                    [1],
                    "float64",
                    [],
                    cpu_src=zero_recomp_src,
                    params={"cX": 128, "eps": 1e-5, "flag": True},
                )
                s1 = jt.dump_code_source(v1)
                v2 = jt.code(
                    [1],
                    "float64",
                    [],
                    cpu_src=zero_recomp_src,
                    params={"flag": False, "eps": 2.5, "cX": big_pos},
                )
                s2 = jt.dump_code_source(v2)
                assert s1 == s2
                assert abs(float(v1.item()) - (128.0 + 1e-5 + 1.0)) < 1e-9
                assert abs(float(v2.item()) - (float(big_pos) + 2.5)) < 1e6

            # 4. Params work inside cpu_grad_src too
            a = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
            y_param = jt.code(
                like=a,
                inputs={"a": a},
                params={"scale": ("f32", 4.5)},
                cpu_src="for (int i = 0; i < a_shape0; ++i) @out0(i) = @a(i) * scale;",
                cpu_grad_src=["for (int i = 0; i < a_shape0; ++i) @out0(i) = @dout(i) * scale;"],
            )
            ga = jt.grad(y_param.sum(), a)
            np.testing.assert_allclose(y_param.numpy(), a.numpy() * 4.5)
            np.testing.assert_allclose(ga.numpy(), np.full(3, 4.5, dtype=np.float32))

            # 5. Exact #line preservation on syntax error when params are injected
            err_src_line5 = (
                "\n"
                "int64_t v = cX;\n"
                "double w = eps;\n"
                "// comment on line 4\n"
                "SYNTAX_ERROR_ON_LINE_5_PARAMS;\n"
                "@out0(0) = static_cast<float>(v) + static_cast<float>(w);\n"
            )
            with pytest.raises(RuntimeError) as exc5:
                jt.code(
                    [1],
                    "float32",
                    [],
                    cpu_src=err_src_line5,
                    params={"cX": 7, "eps": 0.5},
                ).sync()
            assert re.search(r'jt\.code source"?[: ]+5\b', str(exc5.value)), str(exc5.value)

            err_src_line1 = "SYNTAX_ERROR_ON_LINE_1_PARAMS + cX;\n"
            with pytest.raises(RuntimeError) as exc1:
                jt.code(
                    [1],
                    "float32",
                    [],
                    cpu_src=err_src_line1,
                    params={"cX": 7},
                ).sync()
            assert re.search(r'jt\.code source"?[: ]+1\b', str(exc1.value)), str(exc1.value)

    def test_scratch_cpu_grad_fn_and_cpu_grad_src(self):
        x = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

        with jt.flag_scope(use_cuda=0):
            # 1. Dict scratch with two-pass algorithm (single output -> returns single Var)
            two_pass_src = """
                for (int i = 0; i < x_shape0; ++i) {
                    @tmp(i) = @x(i) * @x(i);
                }
                for (int i = 0; i < x_shape0; ++i) {
                    @out0(i) = tmp_p[i] + 10.0f;
                }
            """
            y = jt.code(
                like=x,
                inputs={"x": x},
                scratch={"tmp": (x.shape, x.dtype)},
                cpu_src=two_pass_src,
            )
            assert isinstance(y, jt.Var)
            np.testing.assert_allclose(y.numpy(), x.numpy() ** 2 + 10.0)

            # 2. Sequence scratch [(shape, dtype)] aliased as scratch0
            y_seq = jt.code(
                outputs={"y": (x.shape, x.dtype)},
                inputs={"x": x},
                scratch=[(x.shape, x.dtype)],
                cpu_src="""
                    for (int i = 0; i < x_shape0; ++i) @scratch0(i) = @x(i) + 1.0f;
                    for (int i = 0; i < x_shape0; ++i) @y(i) = @scratch0(i) * 2.0f;
                """,
            )
            assert isinstance(y_seq, NamedOutputs)
            assert y_seq.keys() == ("y",)
            np.testing.assert_allclose(y_seq.y.numpy(), (x.numpy() + 1.0) * 2.0)

            # 3. Scratch + grad_fn: scratch is NOT saved or returned
            seen_saved_outputs = []

            def grad_fn(saved_in, saved_out, dy):
                seen_saved_outputs.append(saved_out)
                return dy * (2.0 * saved_in[0])

            y_gf = jt.code(
                like=x,
                inputs={"x": x},
                scratch={"tmp": (x.shape, x.dtype)},
                cpu_src=two_pass_src,
                grad_fn=grad_fn,
            )
            assert isinstance(y_gf, jt.Var)
            gx_gf = jt.grad(y_gf.sum(), x)
            np.testing.assert_allclose(gx_gf.numpy(), 2.0 * x.numpy())
            assert len(seen_saved_outputs) == 1
            assert isinstance(seen_saved_outputs[0], jt.Var)

            # 4. Scratch + single-grad cpu_grad_src
            y_sg = jt.code(
                like=x,
                inputs={"x": x},
                scratch={"tmp": (x.shape, x.dtype)},
                cpu_src=two_pass_src,
                cpu_grad_src=[
                    "for (int i = 0; i < x_shape0; ++i) @out0(i) = @dout(i) * 2.0f * @x(i);"
                ],
            )
            gx_sg = jt.grad(y_sg.sum(), x)
            np.testing.assert_allclose(gx_sg.numpy(), 2.0 * x.numpy())

            # 5. Scratch + multi_grad=True excludes scratch from backward outputs by default
            b = jt.array(np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32))
            res_mg = jt.code(
                outputs={"y": (x.shape, x.dtype)},
                inputs={"x": x, "b": b},
                scratch={"tmp": (x.shape, x.dtype)},
                cpu_src="""
                    for (int i = 0; i < x_shape0; ++i) @tmp(i) = @x(i) * @b(i);
                    for (int i = 0; i < x_shape0; ++i) @y(i) = @tmp(i) + @x(i);
                """,
                cpu_grad_src=["""
                    // Backward should receive only in0(x), in1(b), in2(dout), in3(pout0=y)
                    // (tmp was excluded from multi_grad_read_outputs_mask).
                    for (int i = 0; i < x_shape0; ++i) {
                        @out0(i) = @dout(i) * (@b(i) + 1.0f);
                        @out1(i) = @dout(i) * @x(i);
                    }
                """],
                multi_grad=True,
                grad_output="y",
            )
            gx_mg, gb_mg = jt.grad(res_mg.y.sum(), [x, b])
            np.testing.assert_allclose(gx_mg.numpy(), b.numpy() + 1.0)
            np.testing.assert_allclose(gb_mg.numpy(), x.numpy())

        # Optional CUDA smoke test for scratch when CUDA is active
        from _helpers import capability as _test_capability
        if _test_capability.check_accelerator("cuda", backend=jt).enabled:
            with jt.flag_scope(use_cuda=1):
                xc = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
                yc = jt.code(
                    like=xc,
                    inputs={"x": xc},
                    scratch={"tmp": (xc.shape, xc.dtype)},
                    cuda_src="""
                        __global__ static void p1(@ARGS_DEF) {
                            @PRECALC
                            int i = threadIdx.x;
                            if (i < x_shape0) @tmp(i) = @x(i) * @x(i);
                        }
                        __global__ static void p2(@ARGS_DEF) {
                            @PRECALC
                            int i = threadIdx.x;
                            if (i < x_shape0) @out0(i) = @tmp(i) + 1.0f;
                        }
                        p1<<<1, 32>>>(@ARGS);
                        p2<<<1, 32>>>(@ARGS);
                    """,
                )
                assert isinstance(yc, jt.Var)
                np.testing.assert_allclose(yc.numpy(), xc.numpy() ** 2 + 1.0)

    def test_grad_fn_and_second_order_on_code_and_compile_code(self):
        x = jt.array(np.array([2.0, -1.5, 3.0], dtype=np.float32))

        def cube_grad_fn(saved_inputs, saved_outputs, dy):
            (xin,) = saved_inputs
            return dy * (3.0 * xin * xin)

        with jt.flag_scope(use_cuda=0):
            # 1. jt.code with grad_fn + 2nd-order derivative
            y = jt.code(
                like=x,
                inputs=[x],
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i)*@in0(i)*@in0(i);",
                grad_fn=cube_grad_fn,
            )
            np.testing.assert_allclose(y.numpy(), x.numpy() ** 3)
            g1 = jt.grad(y.sum(), x)
            np.testing.assert_allclose(g1.numpy(), 3.0 * x.numpy() ** 2)
            g2 = jt.grad(g1.sum(), x)
            np.testing.assert_allclose(g2.numpy(), 6.0 * x.numpy())

            # 2. jt.code NamedOutputs + grad_fn (multi-output)
            def multi_grad_fn(saved_inputs, saved_outputs, dy0, dy1):
                assert isinstance(saved_outputs, NamedOutputs)
                (xin,) = saved_inputs
                g = None
                if dy0 is not None:
                    g = dy0 * (2.0 * xin)
                if dy1 is not None:
                    term = dy1 * (3.0 * xin * xin)
                    g = term if g is None else (g + term)
                return g

            mo = jt.code(
                outputs={"sq": (x.shape, x.dtype), "cb": (x.shape, x.dtype)},
                inputs={"x": x},
                cpu_src="""
                    for (int i = 0; i < x_shape0; ++i) {
                        @sq(i) = @x(i) * @x(i);
                        @cb(i) = @x(i) * @x(i) * @x(i);
                    }
                """,
                grad_fn=multi_grad_fn,
            )
            assert isinstance(mo, NamedOutputs)
            loss = (mo.sq * 2.0 + mo.cb).sum()
            gm1 = jt.grad(loss, x)
            np.testing.assert_allclose(gm1.numpy(), 4.0 * x.numpy() + 3.0 * x.numpy() ** 2)
            gm2 = jt.grad(gm1.sum(), x)
            np.testing.assert_allclose(gm2.numpy(), 4.0 + 6.0 * x.numpy())

            # 3. jt.no_grad() skips Function wrapping (direct CodeOp -> dump_code_source works!)
            with jt.no_grad(), jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
                y_ng = jt.code(
                    like=x,
                    inputs=[x],
                    cpu_src="for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i)*@in0(i)*@in0(i);",
                    grad_fn=cube_grad_fn,
                )
                # Direct CodeOp (not TapeOp from Function)!
                src_ng = jt.dump_code_source(y_ng)
                assert "CodeOp::jit_run()" in src_ng
                np.testing.assert_allclose(y_ng.numpy(), x.numpy() ** 3)

            # 4. stop_grad input also skips Function wrapping
            # (use a separate Var because .stop_grad() mutates in-place in Jittor)
            x_sg = jt.array(x.numpy()).stop_grad()
            with jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
                y_sg = jt.code(
                    like=x_sg,
                    inputs=[x_sg],
                    cpu_src="for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i)*@in0(i)*@in0(i);",
                    grad_fn=cube_grad_fn,
                )
                assert "CodeOp::jit_run()" in jt.dump_code_source(y_sg)
                np.testing.assert_allclose(y_sg.numpy(), x.numpy() ** 3)

            # 5. jt.compile_code with grad_fn=None vs grad_fn!=None + 2nd-order derivative
            raw_handle = jt.compile_code(
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i)*@in0(i)*@in0(i);",
            )
            assert type(raw_handle).__name__ == "CompiledCodeHandle"

            grad_handle = jt.compile_code(
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i)*@in0(i)*@in0(i);",
                grad_fn=cube_grad_fn,
            )
            assert hasattr(grad_handle, "handle")
            assert type(grad_handle.handle).__name__ == "CompiledCodeHandle"

            yc = grad_handle(x.shape, x.dtype, [x])
            np.testing.assert_allclose(yc.numpy(), x.numpy() ** 3)
            gc1 = jt.grad(yc.sum(), x)
            np.testing.assert_allclose(gc1.numpy(), 3.0 * x.numpy() ** 2)
            gc2 = jt.grad(gc1.sum(), x)
            np.testing.assert_allclose(gc2.numpy(), 6.0 * x.numpy())

            # Multi-output compile_code with scalars + grad_fn + 2nd-order derivative
            def scaled_multi_grad(saved_inputs, saved_outputs, dy0, dy1):
                (xin,) = saved_inputs
                return dy0 * (2.0 * xin) + dy1 * (3.0 * xin * xin)

            grad_multi_handle = jt.compile_code(
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @out0(i) = @in0(i) * @in0(i) + bias;
                        @out1(i) = @in0(i) * @in0(i) * @in0(i);
                    }
                """,
                scalar_names=("bias",),
                grad_fn=scaled_multi_grad,
            )
            m0, m1 = grad_multi_handle(
                [x.shape, x.shape], [x.dtype, x.dtype], [x], scalars=(5.0,)
            )
            np.testing.assert_allclose(m0.numpy(), x.numpy() ** 2 + 5.0)
            np.testing.assert_allclose(m1.numpy(), x.numpy() ** 3)
            gm_c1 = jt.grad((m0 + m1).sum(), x)
            np.testing.assert_allclose(gm_c1.numpy(), 2.0 * x.numpy() + 3.0 * x.numpy() ** 2)
            gm_c2 = jt.grad(gm_c1.sum(), x)
            np.testing.assert_allclose(gm_c2.numpy(), 2.0 + 6.0 * x.numpy())

            # no_grad skips Function on compile_code too
            with jt.no_grad(), jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
                yc_ng = grad_handle(x.shape, x.dtype, [x])
                assert "CodeOp::jit_run()" in jt.dump_code_source(yc_ng)
                np.testing.assert_allclose(yc_ng.numpy(), x.numpy() ** 3)

            # Validation: grad_fn incompatible with grad_src / multi_grad
            with pytest.raises(ValueError):
                jt.code(
                    like=x,
                    inputs=[x],
                    cpu_src="@out0(0) = @in0(0);",
                    cpu_grad_src=["@out0(0) = @dout(0);"],
                    grad_fn=cube_grad_fn,
                )
            with pytest.raises(ValueError):
                jt.code(
                    like=x,
                    inputs=[x],
                    cpu_src="@out0(0) = @in0(0);",
                    multi_grad=True,
                    grad_fn=cube_grad_fn,
                )
            with pytest.raises(ValueError):
                jt.compile_code(
                    cpu_src="@out0(0) = @in0(0);",
                    cpu_grad_src=["@out0(0) = @dout(0);"],
                    grad_fn=cube_grad_fn,
                )
            with pytest.raises(ValueError):
                jt.compile_code(
                    cpu_src="@out0(0) = @in0(0);",
                    multi_grad=True,
                    grad_fn=cube_grad_fn,
                )

    def test_explicit_multi_grad_save_inputs_save_outputs_named(self):
        a = jt.array(np.array([2.0, 3.0, 4.0], dtype=np.float32))
        b = jt.array(np.array([5.0, 6.0, 7.0], dtype=np.float32))
        c = jt.array(np.array([1.0, 1.0, 1.0], dtype=np.float32))

        with jt.flag_scope(use_cuda=0):
            # save_inputs=["a"], save_outputs=[], grad_output="y", grad_input_count=2
            # Forward: aux = a + b + c, y = a * a + 3 * b
            # Backward only needs `a` (not `b`, not `c`, not `y`, not `aux`)!
            res = jt.code(
                outputs={"aux": (a.shape, a.dtype), "y": (a.shape, a.dtype)},
                inputs={"a": a, "b": b, "c": c},
                cpu_src="""
                    for (int i = 0; i < a_shape0; ++i) {
                        @aux(i) = @a(i) + @b(i) + @c(i);
                        @y(i) = @a(i) * @a(i) + 3.0f * @b(i);
                    }
                """,
                cpu_grad_src=["""
                    for (int i = 0; i < a_shape0; ++i) {
                        @out0(i) = @dout(i) * 2.0f * @a(i);
                        @out1(i) = @dout(i) * 3.0f;
                    }
                """],
                multi_grad=True,
                grad_output="y",
                grad_input_count=2,
                save_inputs=["a"],
                save_outputs=[],
            )
            ga, gb = jt.grad(res.y.sum(), [a, b])
            np.testing.assert_allclose(ga.numpy(), 2.0 * a.numpy())
            np.testing.assert_allclose(gb.numpy(), np.full(3, 3.0, dtype=np.float32))

            # save_inputs=["b"] (non-zero index compacted to in0 via pin1!)
            # Forward: y = a * b -> dy/da = b (uses @b via pin1!), dy/db = 0 for test
            res_b = jt.code(
                outputs={"y": (a.shape, a.dtype)},
                inputs={"a": a, "b": b},
                cpu_src="""
                    for (int i = 0; i < a_shape0; ++i) {
                        @y(i) = @a(i) * @b(i);
                    }
                """,
                cpu_grad_src=["""
                    for (int i = 0; i < b_shape0; ++i) {
                        @out0(i) = @dout(i) * @b(i);
                    }
                """],
                multi_grad=True,
                grad_output="y",
                grad_input_count=1,
                save_inputs=["b"],
                save_outputs=[],
            )
            ga_only = jt.grad(res_b.y.sum(), a)
            np.testing.assert_allclose(ga_only.numpy(), b.numpy())

            # Validation errors for multi_grad controls
            with pytest.raises(ValueError):
                jt.code(
                    outputs={"y": (a.shape, a.dtype)},
                    inputs={"a": a},
                    cpu_src="@y(0) = @a(0);",
                    save_inputs=["a"],  # missing multi_grad=True
                )
            with pytest.raises(ValueError):
                jt.code(
                    outputs={"y": (a.shape, a.dtype)},
                    inputs={"a": a},
                    cpu_src="@y(0) = @a(0);",
                    cpu_grad_src=["@out0(0) = @dout(0);"],
                    multi_grad=True,
                    grad_output="nonexistent",
                )

    def test_uses_rng_pure_and_eager_compile(self, monkeypatch):
        x = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))

        with jt.flag_scope(use_cuda=0):
            # 1. uses_rng=True executes cleanly
            yr = jt.code(
                like=x,
                inputs=[x],
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i) + 1.0f;",
                uses_rng=True,
            )
            np.testing.assert_allclose(yr.numpy(), x.numpy() + 1.0)

            # 2. pure=True registers outputs via _remember_pure_code when keep_graph == 2
            import jittor._runtime.step_capture as step_capture

            recorded = []

            def fake_remember(v):
                recorded.append(v)
                return v

            monkeypatch.setattr(step_capture, "_remember_pure_code", fake_remember)
            with jt.flag_scope(keep_graph=2, lazy_execution=1, auto_flush_ops=0):
                yp = jt.code(
                    outputs={"p0": (x.shape, x.dtype), "p1": (x.shape, x.dtype)},
                    inputs={"x": x},
                    cpu_src="""
                        for (int i = 0; i < x_shape0; ++i) {
                            @p0(i) = @x(i);
                            @p1(i) = @x(i) * 2.0f;
                        }
                    """,
                    pure=True,
                )
                assert len(recorded) == 2
                assert recorded[0] is yp.p0 and recorded[1] is yp.p1
                np.testing.assert_allclose(yp.p1.numpy(), x.numpy() * 2.0)

            # 3. eager_compile=True fails IMMEDIATELY inside lazy_execution=1!
            with jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
                with pytest.raises(RuntimeError):
                    jt.code(
                        [1],
                        "float32",
                        [],
                        cpu_src="DELIBERATE_EAGER_COMPILE_SYNTAX_ERROR;",
                        eager_compile=True,
                    )

    def test_debug_flag_on_code_and_compile_code(self):
        debug_src = """
            #ifdef JT_CODE_DEBUG
                @out0(0) = 100 + EXTRA_MACRO + FLAG_MACRO;
            #else
                @out0(0) = 1 + EXTRA_MACRO + FLAG_MACRO;
            #endif
        """
        with jt.flag_scope(use_cuda=0):
            with jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
                y_dbg = jt.code(
                    [1],
                    "int32",
                    [],
                    cpu_src=debug_src,
                    debug=True,
                    defines={"EXTRA_MACRO": 7},
                    flags="-DFLAG_MACRO=3",
                )
                src_dbg = jt.dump_code_source(y_dbg)
                assert "JT_CODE_DEBUG" in src_dbg
                assert any(
                    "-DJT_CODE_DEBUG=1" in k for k in y_dbg.compile_options
                ), y_dbg.compile_options
                assert int(y_dbg.item()) == 110

            y_nodbg = jt.code(
                [1],
                "int32",
                [],
                cpu_src=debug_src,
                debug=False,
                defines={"EXTRA_MACRO": 7},
                flags="-DFLAG_MACRO=3",
            )
            assert int(y_nodbg.item()) == 11

            # compile_code(..., debug=True)
            k_dbg = jt.compile_code(
                cpu_src=debug_src,
                debug=True,
                defines={"EXTRA_MACRO": 5},
                flags="-DFLAG_MACRO=2",
            )
            k_nodbg = jt.compile_code(
                cpu_src=debug_src,
                debug=False,
                defines={"EXTRA_MACRO": 5},
                flags="-DFLAG_MACRO=2",
            )
            with jt.flag_scope(lazy_execution=1, auto_flush_ops=0):
                v_dbg = k_dbg([1], "int32", [])
                assert "JT_CODE_DEBUG" in jt.dump_code_source(v_dbg)
                assert any("-DJT_CODE_DEBUG=1" in k for k in v_dbg.compile_options)
                assert int(v_dbg.item()) == 107
            assert int(k_nodbg([1], "int32", []).item()) == 8

    def test_cuda_kernel_cpu_fallback_and_dsl_delegation(self, monkeypatch):
        x = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))

        with jt.flag_scope(use_cuda=0):
            # 1. Under use_cuda=0 with cpu_src provided, runs CPU path seamlessly
            y_cpu = jt.code(
                like=x,
                inputs={"x": x},
                cpu_src="for (int i = 0; i < x_shape0; ++i) @out0(i) = @x(i) * 4.0f;",
                cuda_kernel="__global__ void unused_k(const float* x, float* y) {}",
                launch="1d",
            )
            np.testing.assert_allclose(y_cpu.numpy(), x.numpy() * 4.0)

            # 2. Pure cuda_kernel (no cpu_src) delegates to cuda_kernel_dsl._run_cuda_kernel_raw
            captured = {}
            fake_mod = types.ModuleType("jittor._core.cuda_kernel_dsl")

            def fake_run_cuda_kernel_raw(
                output_specs,
                inputs,
                cuda_kernel,
                *,
                kernel_name=None,
                grid=None,
                block=None,
                launch=None,
                params=None,
                scratch=None,
                shared_mem=0,
                options=(),
                defines=None,
                debug=False,
                grad_fn=None,
            ):
                captured["output_specs"] = output_specs
                captured["inputs"] = inputs
                captured["cuda_kernel"] = cuda_kernel
                captured["kernel_name"] = kernel_name
                captured["grid"] = grid
                captured["block"] = block
                captured["launch"] = launch
                captured["params"] = params
                captured["scratch"] = scratch
                captured["shared_mem"] = shared_mem
                captured["options"] = options
                captured["defines"] = defines
                captured["debug"] = debug
                captured["grad_fn"] = grad_fn
                # Return user outputs matching output_specs
                return [inputs[0] * inputs[0] * inputs[0]]

            fake_mod._run_cuda_kernel_raw = fake_run_cuda_kernel_raw
            monkeypatch.setitem(sys.modules, "jittor._core.cuda_kernel_dsl", fake_mod)

            def my_grad(saved_in, saved_out, dy):
                assert isinstance(saved_out, NamedOutputs)
                return dy * (3.0 * saved_in[0] * saved_in[0])

            out = jt.code(
                outputs={"y": (x.shape, x.dtype)},
                inputs={"x": x},
                scratch={"tmp": (x.shape, x.dtype)},
                cuda_kernel="__global__ void cube_k(const float* x, float* y) {}",
                kernel_name="cube_k",
                launch=("1d", 128),
                params={"n": 3, "alpha": ("f32", 2.0)},
                shared_mem=256,
                flags="-O3",
                defines={"FOO": 9},
                debug=True,
                grad_fn=my_grad,
            )
            assert isinstance(out, NamedOutputs)
            assert out.keys() == ("y",)
            assert captured["output_specs"] == [((3,), x.dtype)]
            assert captured["kernel_name"] == "cube_k"
            assert captured["launch"] == ("1d", 128)
            assert captured["params"] == {"n": ("i64", 3), "alpha": ("f32", 2.0)}
            assert captured["scratch"] == [((3,), x.dtype)]
            assert captured["shared_mem"] == 256
            assert captured["options"] == ("-O3",)
            assert captured["defines"] == {"FOO": 9, "JT_CODE_DEBUG": 1}
            assert captured["debug"] is True
            assert captured["grad_fn"] is None  # Handled uniformly by code_user_api

            # Verify 1st & 2nd order gradients through delegated cuda_kernel
            g1 = jt.grad(out.y.sum(), x)
            np.testing.assert_allclose(g1.numpy(), 3.0 * x.numpy() ** 2)
            g2 = jt.grad(g1.sum(), x)
            np.testing.assert_allclose(g2.numpy(), 6.0 * x.numpy())

    def test_hot_path_pyobject_source_cache_non_regression(self):
        # Verify legacy jt.code(shape, dtype, [x], cuda_src=...) still hits the
        # C++ PyObject* source-identity cache with zero Phase 2 routing overhead.
        src = (
            "__global__ static void hot_path_nonreg_k(@ARGS_DEF) {\n"
            "    @PRECALC\n"
            "    int i = threadIdx.x;\n"
            "    if (i < in0_shape0) @out0(i) = @in0(i) + 1;\n"
            "}\n"
            "hot_path_nonreg_k<<<1, 32>>>(@ARGS);\n"
        )
        with jt.flag_scope(use_cuda=0, lazy_execution=1, auto_flush_ops=0):
            x = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
            # Prime cache once
            v0 = jt.code(x.shape, x.dtype, [x], cuda_src=src)
            hits_before, misses_before = jt.core._code_source_cache_stats()
            v1 = jt.code(x.shape, x.dtype, [x], cuda_src=src)
            v2 = jt.code(x.shape, x.dtype, [x], cuda_src=src)
            hits_after, misses_after = jt.core._code_source_cache_stats()
            assert hits_after - hits_before >= 2
            assert misses_after == misses_before
            # Drop CUDA-only lazy Vars before exiting use_cuda=0 scope
            del v0, v1, v2

    def test_cuda_source_expansion_with_named_io_scratch_and_params(self):
        # Verify CUDA-only source expansion puts @alias before lifted __global__
        # kernel and injects typed param bindings right before host launch with
        # preserved #line, even on CPU-only test runs.
        cuda_src = (
            "// 中文前缀注释\n"
            "__global__ static void lifted_param_k(@ARGS_DEF, int64_t step, float scale) {\n"
            "    @PRECALC\n"
            "    int i = threadIdx.x;\n"
            "    if (i < x_shape0) {\n"
            "        @tmp(i) = @x(i) * scale;\n"
            "        @y(i) = @tmp(i) + (float)step;\n"
            "    }\n"
            "}\n"
            "lifted_param_k<<<1, 32>>>(@ARGS, step, scale);\n"
        )
        with jt.flag_scope(use_cuda=0, lazy_execution=1, auto_flush_ops=0):
            x = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
            out = jt.code(
                outputs={"y": (x.shape, x.dtype)},
                inputs={"x": x},
                scratch={"tmp": (x.shape, x.dtype)},
                params={"step": (1 << 60) + 5, "scale": ("f32", 2.0)},
                cuda_src=cuda_src,
            )
            assert isinstance(out, NamedOutputs)
            assert out.keys() == ("y",)
            expanded = jt.dump_code_source(out.y)
            idx_kernel = expanded.index("lifted_param_k(")
            idx_param_decl = expanded.index("const int64_t step =")
            idx_line10 = expanded.index('#line 10 "jt.code source"')
            idx_launch = expanded.index("lifted_param_k<<<1, 32>>>")
            assert idx_kernel < idx_param_decl < idx_line10 < idx_launch
            del out

    def test_cross_module_named_tensor_view_and_debug_oob(self):
        with jt.flag_scope(use_cuda=0):
            x_np = np.arange(12, dtype=np.float32).reshape(3, 4)
            x = jt.array(x_np)
            # Named inputs/outputs expose x_view and y_view via @alias + TensorView
            res = jt.code(
                outputs={"y": (x.shape, x.dtype)},
                inputs={"x": x},
                cpu_src="""
                    for (int i = 0; i < x_view.size(0); ++i)
                        for (int j = 0; j < x_view.size(1); ++j)
                            y_view(i, j) = x_view(i, j) * 2.0f + 1.0f;
                """,
            )
            assert isinstance(res, jt.NamedOutputs)
            np.testing.assert_allclose(res.y.numpy(), x_np * 2.0 + 1.0)

            # debug=True catches out-of-bounds @x(...) and x_view(...) on CPU
            with pytest.raises(Exception, match="out of bounds"):
                jt.code(
                    outputs={"y": (x.shape, x.dtype)},
                    inputs={"x": x},
                    debug=True,
                    cpu_src="""
                        for (int i = 0; i <= x_shape0; ++i)
                            @y(i, 0) = @x(i, 0);
                    """,
                ).y.sync()

            with pytest.raises(Exception, match="out of bounds"):
                jt.code(
                    like=x,
                    inputs={"x": x},
                    debug=True,
                    cpu_src="""
                        out0_view(0, 0) = x_view(0, x_view.size(1));
                    """,
                ).sync()

    def test_cross_module_jt_code_cuda_kernel_with_scratch_params_and_grad_fn(self):
        from _helpers import capability as _test_capability
        if not _test_capability.check_accelerator("cuda", backend=jt).enabled:
            pytest.skip("requires CUDA")
        if not jt.core._nvrtc_stats()[0]:
            pytest.skip("requires NVRTC")

        kernel_src = r"""
        __global__ void scaled_cube_with_scratch(
            const float* __restrict__ x,
            float* __restrict__ y,
            float* __restrict__ tmp,
            float scale,
            int64_t n
        ) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                float v = x[i];
                tmp[i] = v * v;
                y[i] = scale * tmp[i] * v;
            }
        }
        """

        def bwd(saved_inputs, saved_outputs, dy):
            (x_in,) = saved_inputs
            return 3.0 * 2.5 * x_in * x_in * dy

        with jt.flag_scope(use_cuda=1):
            x_np = np.linspace(-2.0, 2.0, 129, dtype=np.float32)
            x = jt.array(x_np)
            y = jt.code(
                like=x,
                inputs={"x": x},
                scratch={"tmp": (x.shape, x.dtype)},
                params={"scale": ("f32", 2.5), "n": ("i64", x_np.size)},
                cuda_kernel=kernel_src,
                launch="1d",
                grad_fn=bwd,
            )
            np.testing.assert_allclose(y.numpy(), 2.5 * (x_np ** 3), rtol=1e-5, atol=1e-5)
            g1 = jt.grad(y.sum(), x)
            np.testing.assert_allclose(g1.numpy(), 7.5 * (x_np ** 2), rtol=1e-5, atol=1e-5)
            g2 = jt.grad(g1.sum(), x)
            np.testing.assert_allclose(g2.numpy(), 15.0 * x_np, rtol=1e-5, atol=1e-5)

            # Named outputs through jt.code(..., cuda_kernel=...) returns jt.NamedOutputs
            named = jt.code(
                outputs={"y": (x.shape, x.dtype)},
                inputs={"x": x},
                scratch={"tmp": (x.shape, x.dtype)},
                params={"scale": ("f32", 2.0), "n": ("i64", x_np.size)},
                cuda_kernel=kernel_src,
                launch="1d",
            )
            assert isinstance(named, jt.NamedOutputs)
            assert named.keys() == ("y",)
            np.testing.assert_allclose(named.y.numpy(), 2.0 * (x_np ** 3), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
