
from _helpers import capability as _test_capability
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: Dun Liang <randonlang@gmail.com>. 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
import numpy as np
from jittor import Function

class TestCodeOp(unittest.TestCase):
    def test_repeated_source_can_use_distinct_headers_and_inputs(self):
        source = "for (int i=0; i<out_shape0; ++i) @out(i) = @in0(i) + OFFSET;"
        with jt.flag_scope(use_cuda=0), jt.no_grad():
            for base, offset in [(1, 2), (3, 4), (5, 2), (7, 4), (9, 2)]:
                x = jt.full((3,), base, dtype="float32")
                y = jt.code(x.shape, x.dtype, [x], cpu_src=source,
                            cpu_header=f"#define OFFSET {offset}")
                np.testing.assert_array_equal(y.numpy(), np.full(3, base + offset))

    def test_bound_output_orders_readers_in_a_large_alias_ring(self):
        with jt.flag_scope(use_cuda=0, lazy_execution=1), jt.no_grad():
            state = jt.full((8,), 2.0)
            jt.sync([state], False, False)
            aliases = [jt.core._ready_step_gradient(state) for _ in range(256)]
            pending = aliases[-1].copy()
            unrelated = jt.full((16,), 7.0) * 2
            assert not pending.is_finished and not unrelated.is_finished

            result, = jt.code([jt.full((8,), 9.0)], [aliases[0]],
                              cpu_src="""
                                  for (int i = 0; i < in0_shape0; ++i)
                                      @out0(i) = @in0(i);
                              """, data={"_order_prepared_storage_writes": 1})
            jt.sync([result], False, False)
            assert not unrelated.is_finished
            np.testing.assert_array_equal(pending.numpy(), np.full(8, 2.0))
            np.testing.assert_array_equal(result.numpy(), np.full(8, 9.0))
            np.testing.assert_array_equal(state.numpy(), np.full(8, 9.0))


    def test_bound_output_keeps_readers_outside_its_input_graph(self):
        with jt.flag_scope(use_cuda=0, lazy_execution=1), jt.no_grad():
            for hold_other_reader in (False, True):
                with self.subTest(hold_other_reader=hold_other_reader):
                    state = jt.full((8,), 2.0)
                    jt.sync([state], False, False)
                    upstream = state + 1
                    other = state.copy() if hold_other_reader else None
                    value = upstream * 3
                    result, = jt.code(
                        [value], [state],
                        cpu_src="for (int i = 0; i < in0_shape0; ++i) @out0(i) = @in0(i);",
                        data={"_order_prepared_storage_writes": 1},
                    )
                    jt.sync([result], False, False)
                    # The result uses the upstream value before the write.
                    # Only the independent reader must keep its old snapshot.
                    np.testing.assert_array_equal(result.numpy(), np.full(8, 9.0))
                    np.testing.assert_array_equal(state.numpy(), np.full(8, 9.0))
                    if other is not None:
                        np.testing.assert_array_equal(other.numpy(), np.full(8, 2.0))

    def test_multi_grad_dout_dtype_can_follow_the_forward_output(self):
        class NarrowVjp(Function):
            def execute(self, value):
                return value * 2

            def grad(self, upstream):
                return (upstream * 2).bfloat16()

        def block(value, match):
            # Model a downstream low-precision VJP feeding an FP32 kernel.
            data = {"multi_grad": 1, "expected_bytes": 4 if match else 2}
            if match:
                data["multi_grad_match_output_dtype"] = 1
            result = jt.code(
                value.shape,
                value.dtype,
                [value],
                cpu_src="for (int i=0; i<in0_shape0; ++i) @out(i) = @in0(i);",
                cpu_grad_src=["""
                    if (data.count("multi_grad_match_output_dtype"))
                        throw std::runtime_error("dtype control leaked into backward");
                    if (sizeof(in1_type) != data.at("expected_bytes"))
                        throw std::runtime_error("wrong upstream dtype");
                    for (int i=0; i<in0_shape0; ++i)
                        @out0(i) = float(@dout(i));
                """],
                data=data,
            )
            return NarrowVjp()(result)

        with jt.flag_scope(use_cuda=0):
            for replay in (False, True):
                for match in (True, False):
                    with self.subTest(replay=replay, match=match):
                        value = jt.array(np.array([1., 2., 3.], dtype="float32"))
                        if replay:
                            out = jt.autograd.checkpoint(block, value, match)
                        else:
                            out = block(value, match)
                        seed = jt.array(np.array([0.25, -1., 2.], dtype="float32"))
                        gradient = jt.grad((out * seed).sum(), value)
                        self.assertEqual(str(gradient.dtype), "float32")
                        np.testing.assert_array_equal(gradient.numpy(), [0.5, -2., 4.])

    def test_multi_output_grad_preserves_data_without_gradient_controls(self):
        a = jt.array(np.array([1.0, 2.0], dtype="float32"))
        b = jt.array(np.array([3.0, 4.0], dtype="float32"))
        result = jt.code(
            a.shape,
            a.dtype,
            [a, b],
            cpu_src="""
                for (int i=0; i<in0_shape0; ++i)
                    @out(i) = data.at("scale") * @in0(i) * @in1(i);
            """,
            cpu_grad_src=[
                """
                if (data.count("multi_grad") || data.count("multi_grad_output") ||
                    data.count("multi_grad_input_count"))
                    throw std::runtime_error("gradient control leaked into backward");
                for (int i=0; i<in0_shape0; ++i) {
                    @out0(i) = data.at("scale") * @dout(i) * @in1(i);
                    @out1(i) = data.at("scale") * @dout(i) * @in0(i);
                }
            """
            ],
            data={
                "scale": 3.5,
                "multi_grad": 1,
                "multi_grad_output": 0,
                "multi_grad_input_count": 2,
            },
        )
        ga, gb = jt.grad(result.sum(), [a, b])
        np.testing.assert_allclose(ga.numpy(), 3.5 * b.numpy())
        np.testing.assert_allclose(gb.numpy(), 3.5 * a.numpy())

    def test_multi_output_grad(self):
        a = jt.array(np.array([1.0, 2.0, 3.0], dtype="float32"))
        b = jt.array(np.array([4.0, 5.0, 6.0], dtype="float32"))
        c = jt.code(
            a.shape,
            a.dtype,
            [a, b],
            cpu_src='''
                for (int i=0; i<in0_shape0; i++)
                    @out(i) = @in0(i) * @in1(i);
            ''',
            cpu_grad_src=['''
                for (int i=0; i<in0_shape0; i++) {
                    @out0(i) = @dout(i) * @in1(i);
                    @out1(i) = @dout(i) * @in0(i);
                }
            '''],
            data={"multi_grad": 1, "multi_grad_output": 0},
        )
        grad_a, grad_b = jt.grad(c.sum(), [a, b])
        np.testing.assert_allclose(grad_a.numpy(), b.numpy())
        np.testing.assert_allclose(grad_b.numpy(), a.numpy())

    def test_selected_output_partial_input_grads(self):
        a = jt.array(np.array([1.0, 2.0, 3.0], dtype="float32"))
        b = jt.array(np.array([4.0, 5.0, 6.0], dtype="float32"))
        unused = jt.array(np.array([7.0, 8.0, 9.0], dtype="float32"))
        _, result = jt.code(
            [a.shape, a.shape],
            [a.dtype, a.dtype],
            [a, b, unused],
            cpu_src='''
                for (int i=0; i<in0_shape0; i++) {
                    @out0(i) = @in0(i) + @in1(i) + @in2(i);
                    @out1(i) = @in0(i) * @in1(i);
                }
            ''',
            cpu_grad_src=['''
                for (int i=0; i<in0_shape0; i++) {
                    @out0(i) = @dout(i) * @in1(i);
                    @out1(i) = @dout(i) * @in0(i);
                }
            '''],
            data={
                "multi_grad": 1,
                "multi_grad_output": 1,
                "multi_grad_input_count": 2,
            },
        )
        grad_a, grad_b = jt.grad(result.sum(), [a, b])
        np.testing.assert_allclose(grad_a.numpy(), b.numpy())
        np.testing.assert_allclose(grad_b.numpy(), a.numpy())

    def test(self):
        a = jt.random([10])
        b = jt.code(a.shape, a.dtype, [a],
            cpu_src='''
                for (int i=0; i<in0_shape0; i++)
                    @out(i) = @in0(i)*@in0(i)*2;
            ''',
            cpu_grad_src = ['''
                for (int i=0; i<in0_shape0; i++) {
                    @out(i) = @dout(i)*@in0(i)*4;
                }
            '''])
        na, nb = jt.fetch_sync([a,b])
        assert np.allclose(na*na*2, nb)
        
        c = jt.random([10])
        da = jt.grad(c*b, a)
        assert np.allclose(c.data*na*4, da.data), (c.data*na*4, da.data)

    def test_exflags(self):
        a = jt.random([10])
        b = jt.code(a.shape, a.dtype, [a],
            cpu_src='''
                LOGir << HAHAHA;
                @out0(0) = HAHAHA;
            ''')
        b.compile_options = {"FLAGS: -DHAHAHA=233 -I/any/include/path ": 1}
        # print(b[0])
        assert b[0].item() == 233

    def test_global_var(self):
        header = """
        namespace jittor {
            extern int a_global_int_var;
        }
        """
        src = """
        namespace jittor {
            int a_global_int_var = 123;
        }
        """
        with jt.flag_scope(compile_options={"FLAGS:-DGLOBAL_VAR":1}):
            jt.code([1], "int", [], cpu_header=header+src, cpu_src=" ").sync()

        # use the global var
        assert jt.code([1], "int", [], cpu_header=header, 
            cpu_src="out0_p[0] = ++a_global_int_var; ").item() == 124
        assert jt.code([1], "int", [], cpu_header=header,
            cpu_src="out0_p[0] = ++a_global_int_var; ").item() == 125
    
    def test_ten_args(self):
        a = jt.random([10])
        b = jt.code([a.shape]*11, [a.dtype]*11, [jt.random([10])]*10+[a],
            cpu_src='''
                for (int i=0; i<in10_shape0; i++)
                    @out10(i) = @in10(i)*@in10(i)*2;
            ''',
            cpu_grad_src = ['']*10+['''
                for (int i=0; i<in10_shape0; i++) {
                    @out0(i) = @dout(i)*@in10(i)*4;
                }
            '''])[-1]
        na, nb = jt.fetch_sync([a,b])
        assert np.allclose(na*na*2, nb)
        
        c = jt.random([10])
        da = jt.grad(c*b, a)
        assert np.allclose(c.data*na*4, da.data), (c.data*na*4, da.data)


    def test_use_func(self):
        class Func(Function):
            def execute(self, x):
                self.save_vars = x
                return jt.code(x.shape, x.dtype, [x],
                    cpu_src='''
                        for (int i=0; i<in0_shape0; i++)
                            @out(i) = @in0(i)*@in0(i)*2;
                    ''')

            def grad(self, grad_x):
                x = self.save_vars
                return jt.code(x.shape, x.dtype, [x, grad_x],
                    cpu_src='''
                        for (int i=0; i<in0_shape0; i++)
                            @out(i) = @in1(i)*@in0(i)*4;
                    ''')

        a = jt.random([10])
        func = Func()
        b = func(a)

        na, nb = jt.fetch_sync([a,b])
        assert np.allclose(na*na*2, nb)
        
        c = jt.random([10])
        da = jt.grad(c*b, a)
        assert np.allclose(c.data*na*4, da.data), (c.data*na*4, da.data)

    def test_multi_input(self):
        a = jt.random([10])
        b = jt.random([10])
        c = jt.code(a.shape, a.dtype, [a,b],
            cpu_src='''
                for (int i=0; i<in0_shape0; i++)
                    @out(i) = @in0(i)*@in1(i);
            ''',
            cpu_grad_src = ['''
                for (int i=0; i<in0_shape0; i++) {
                    @out(i) = @dout(i)*@in1(i);
                }
            ''', '''
                for (int i=0; i<in0_shape0; i++) {
                    @out(i) = @dout(i)*@in0(i);
                }
            '''])
        da, db = jt.grad(c, [a, b])
        assert np.allclose(c.data, a.data*b.data), (c.data, a.data*b.data)
        assert np.allclose(da.data, b.data)
        assert np.allclose(db.data, a.data)

    def test_header(self):
        a = jt.array([3,2,1])
        b = jt.code(a.shape, a.dtype, [a],
            cpu_header="""
                #include <algorithm>
                @alias(a, in0)
                @alias(b, out)
            """,
            cpu_src="""
                for (int i=0; i<a_shape0; i++)
                    @b(i) = @a(i);
                std::sort(&@b(0), &@b(in0_shape0));
            """
        )
        assert (b.data==[1,2,3]).all()

    def test_multi_output(self):
        a = jt.array([3,2,1])
        b,c = jt.code([[2],[4]], ["float32", "float64"], [a],
            cpu_src="""
                @alias(a, in0)
                @alias(b, out0)
                @alias(c, out1)
                for (int i=0; i<a_shape0; i++) {
                    if (i<b_shape0) @b(i) = @a(i);
                    if (i<c_shape0) @c(i) = @a(i);
                }
            """
        )
        assert b.shape == [2]
        assert c.shape == [4]
        assert b.dtype == "float32"
        assert c.dtype == "float64"
        assert (b.data == [3,2]).all()
        assert (c.data[:3] == [3,2,1]).all()

    def test_return_multi_output(self):
        a = jt.array([3,2,1])
        b = jt.array([1,2])
        c = jt.array([3,4,5,6])
        jt.code([a], [b,c],
            cpu_src="""
                @alias(a, in0)
                @alias(b, out0)
                @alias(c, out1)
                for (int i=0; i<a_shape0; i++) {
                    if (i<b_shape0) @b(i) += @a(i);
                    if (i<c_shape0) @c(i) += @a(i);
                }
            """
        )
        assert b.shape == [2]
        assert c.shape == [4]
        assert (b.data == [4,4]).all()
        assert (c.data[:3] == [6,6,6]).all()

    def test_multi_output2(self):
        a = jt.array([3,2,1])
        b,c = jt.code([(1,), (1,)], [a.dtype, a.dtype], [a],
            cpu_header="""
                #include <iostream>
                using namespace std;
            """,
            cpu_src="""
                @alias(a, in0)
                @alias(b, out0)
                @alias(c, out1)
                @b(0) = @c(0) = @a(0);
                for (int i=0; i<a_shape0; i++) {
                    @b(0) = std::min(@b(0), @a(i));
                    @c(0) = std::max(@c(0), @a(i));
                }
                cout << "min:" << @b(0) << " max:" << @c(0) << endl;
            """
        )
        assert b.data == 1, b
        assert c.data == 3, c

    def test_vary_shape(self):
        a = jt.array([5,-4,3,-2,1])
        
        # negtive shape for max size of vary dimension
        b,c = jt.code([(-5,), (-5,)], [a.dtype, a.dtype], [a],
            cpu_src="""
                @alias(a, in0)
                @alias(b, out0)
                @alias(c, out1)
                int num_b=0, num_c=0;
                for (int i=0; i<a_shape0; i++) {
                    if (@a(i)>0)
                        @b(num_b++) = @a(i);
                    else
                        @c(num_c++) = @a(i);
                }
                b->set_shape({num_b});
                c->set_shape({num_c});
            """
        )
        assert (b.data == [5,3,1]).all()
        assert (c.data == [-4,-2]).all()

    def test_comment(self):
        a = jt.array([3,2,1])
        b = jt.code(a.shape, a.dtype, [a],
            cpu_header='''
            #include <algorithm>
            // asd
            /* asd
            */
            ''',
            cpu_src="""
                // test comment
                /*
                multi line
                */
                @alias(a, in0)
                for (int i=0; i<a_shape0; i++)
                    @out(i) = @a(i);
                std::sort(&@out(0), &@out(a_shape0));
            """
        )
        assert (b.data==[1,2,3]).all()

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_cuda(self):
        a = jt.random([100000])
        b = jt.random([100000])
        c = jt.code(a.shape, a.dtype, [a,b],
            cuda_src='''
            __global__ static void kernel1(@ARGS_DEF) {
                @PRECALC
                int i = threadIdx.x + blockIdx.x * blockDim.x;
                int stride = blockDim.x * gridDim.x;
                for (; i<in0_shape0; i+=stride)
                    @out(i) = @in0(i)*@in1(i);
            }
                kernel1<<<(in0_shape0-1)/1024+1, 1024>>>(@ARGS);
            ''',
            cuda_grad_src = ['''
            __global__ static void kernel2(@ARGS_DEF) {
                @PRECALC
                int i = threadIdx.x + blockIdx.x * blockDim.x;
                int stride = blockDim.x * gridDim.x;
                for (; i<in0_shape0; i+=stride)
                    @out(i) = @dout(i)*@in1(i);
            }
                kernel2<<<(in0_shape0-1)/1024+1, 1024>>>(@ARGS);
            ''', '''
            __global__ static void kernel3(@ARGS_DEF) {
                @PRECALC
                int i = threadIdx.x + blockIdx.x * blockDim.x;
                int stride = blockDim.x * gridDim.x;
                for (; i<in0_shape0; i+=stride)
                    @out(i) = @dout(i)*@in0(i);
            }
                kernel3<<<(in0_shape0-1)/1024+1, 1024>>>(@ARGS);
            '''])
        da, db = jt.grad(c, [a, b])
        assert np.allclose(c.data, a.data*b.data), (c.data, a.data*b.data)
        assert np.allclose(da.data, b.data)
        assert np.allclose(db.data, a.data)

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_cuda2(self):
        a = jt.random((100,100))
        b = jt.random((100,100))
        c = jt.code(a.shape, a.dtype, [a,b],
            cuda_src='''
                __global__ static void kernel1(@ARGS_DEF) {
                    @PRECALC
                    for (int i=blockIdx.x; i<in0_shape0; i+=gridDim.x)
                    for (int j=threadIdx.x; j<in0_shape1; j+=blockDim.x)
                        @out(i,j) = @in0(i,j)*@in1(i,j);
                }
                kernel1<<<32, 32>>>(@ARGS);
            ''',
            cuda_grad_src = ['''
                __global__ static void kernel(@ARGS_DEF) {
                    @PRECALC
                    for (int i=blockIdx.x; i<in0_shape0; i+=gridDim.x)
                    for (int j=threadIdx.x; j<in0_shape1; j+=blockDim.x)
                        @out(i,j) = @dout(i,j)*@in1(i,j);
                }
                kernel<<<32, 32>>>(@ARGS);
            ''', '''
                __global__ static void kernel(@ARGS_DEF) {
                    @PRECALC
                    @pout(0,0);
                    for (int i=blockIdx.x; i<in0_shape0; i+=gridDim.x)
                    for (int j=threadIdx.x; j<in0_shape1; j+=blockDim.x)
                        @out(i,j) = @dout(i,j)*@in0(i,j);
                }
                kernel<<<32, 32>>>(@ARGS);
            '''])
        da, db = jt.grad(c, [a, b])
        assert np.allclose(c.data, a.data*b.data), (c.data, a.data*b.data)
        assert np.allclose(da.data, b.data)
        assert np.allclose(db.data, a.data)

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_cuda2_use_func(self):
        class Func(Function):
            def execute(self, a, b):
                self.save_vars = a, b
                return jt.code(a.shape, a.dtype, [a,b],
                    cuda_src='''
                        __global__ static void kernel1(@ARGS_DEF) {
                            @PRECALC
                            for (int i=blockIdx.x; i<in0_shape0; i+=gridDim.x)
                            for (int j=threadIdx.x; j<in0_shape1; j+=blockDim.x)
                                @out(i,j) = @in0(i,j)*@in1(i,j);
                        }
                        kernel1<<<32, 32>>>(@ARGS);
                    ''')

            def grad(self, grad):
                a, b = self.save_vars
                return jt.code([a.shape, b.shape], [a.dtype, b.dtype], [a, b, grad],
                    cuda_src='''
                        __global__ static void kernel2(@ARGS_DEF) {
                            @PRECALC
                            for (int i=blockIdx.x; i<in0_shape0; i+=gridDim.x)
                            for (int j=threadIdx.x; j<in0_shape1; j+=blockDim.x) {
                                @out0(i,j) = @in2(i,j)*@in1(i,j);
                                @out1(i,j) = @in2(i,j)*@in0(i,j);
                            }
                        }
                        kernel2<<<32, 32>>>(@ARGS);
                    ''')

        a = jt.random((100,100))
        b = jt.random((100,100))
        
        func = Func()
        c = func(a,b)
        da, db = jt.grad(c, [a, b])
        assert np.allclose(c.data, a.data*b.data), (c.data, a.data*b.data)
        assert np.allclose(da.data, b.data)
        assert np.allclose(db.data, a.data)

    def test_sources_keep_their_own_kernels(self):
        # A source is named in the operator's key by a digest of its text
        # (src/ops/composite/code_source.h). Texts that differ in one
        # character, the same text twice, and a long text each get the kernel
        # their own text compiles to.
        a = jt.array(np.arange(6, dtype="float32"))
        pad = " " * 20000

        def scaled(k, padding=""):
            return jt.code(a.shape, a.dtype, [a], cpu_src=padding + """
                for (int i=0; i<in0_shape0; i++) @out0(i) = @in0(i) * %d;
            """ % k)
        for k in (2, 3, 2, 7):
            np.testing.assert_array_equal(scaled(k).numpy(), np.arange(6) * k)
        np.testing.assert_array_equal(scaled(5, pad).numpy(), np.arange(6) * 5)
        np.testing.assert_array_equal(scaled(6, pad).numpy(), np.arange(6) * 6)

    def test_simple_var(self):
        a = jt.code([1], "float32", inputs=[], 
            data = {"x":123},
            cpu_src='''
                @out0(0) = data["x"];
            ''').sync()
        assert a.item() == 123
    def test_second_derivative_through_a_code_gradient_raises(self):
        # The backward is the user's grad source; nothing says how to
        # differentiate it again. That used to answer 0 with only a
        # "does not depend on the loss" warning.
        x = jt.array(np.array([2.0, -1.5], dtype="float32"))
        y = jt.code(
            x.shape, x.dtype, [x],
            cpu_src="for (int i=0; i<in0_shape0; i++) @out(i) = @in0(i)*@in0(i)*@in0(i);",
            cpu_grad_src=["for (int i=0; i<in0_shape0; i++) @out(i) = @dout(i)*3*@in0(i)*@in0(i);"],
        )
        first = jt.grad(y.sum(), x)
        np.testing.assert_allclose(first.numpy(), [12.0, 6.75])
        with self.assertRaisesRegex(RuntimeError, "cannot differentiate a jt.code gradient again"):
            jt.grad(first.sum(), x)

    @jt.flag_scope(use_cuda=0)
    def test_explicit_outputs_write_into_the_given_vars(self):
        cache = jt.array(np.zeros((4, 8), dtype="float32"))
        row = jt.array(np.ones(8, dtype="float32"))
        jt.code([row], [cache],
            cpu_src='''
                for (int i=0; i<in0_shape0; i++)
                    @out0(2,i) = @in0(i);
            ''')
        updated = cache.numpy()
        assert (updated[2] == 1).all(), updated
        assert (updated[[0,1,3]] == 0).all(), updated
        # The write is tracked: operations created afterwards see it.
        assert float(cache.sum().numpy()) == 8.0

        # A second call builds on the first and leaves row 2 alone.
        jt.code([row], [cache],
            cpu_src='''
                for (int i=0; i<in0_shape0; i++)
                    @out0(1,i) = @in0(i) * 2;
            ''')
        updated = cache.numpy()
        assert (updated[1] == 2).all(), updated
        assert (updated[2] == 1).all(), updated

    @jt.flag_scope(use_cuda=0)
    def test_explicit_output_can_alias_an_input_on_disjoint_rows(self):
        cache = jt.arange(32, dtype="float32").reshape((4, 8))
        row = jt.array(np.ones(8, dtype="float32"))
        jt.code([cache, row], [cache],
            cpu_src='''
                for (int i=0; i<in1_shape0; i++)
                    @out0(3,i) = @in0(0,i) + @in1(i);
            ''')
        updated = cache.numpy()
        assert np.allclose(updated[3], np.arange(8) + 1), updated
        assert np.allclose(updated[0], np.arange(8)), updated


if __name__ == "__main__":
    unittest.main()
