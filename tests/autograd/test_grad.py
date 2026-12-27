# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: Dun Liang <randonlang@gmail.com>. 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
import numpy as np
from _helpers.assertions import expect_error
from _helpers.numerical_grad import ngrad

def equal_size(x, y):
    return x.dtype == y.dtype and x.shape == y.shape

class TestGrad(unittest.TestCase):
    def test_grad(self):
        x = jt.array([1.0, 2.0])
        y = jt.array([3.0, 4.0])
        z = x*y
        dx, dy, dz = jt.grad(z, [x,y,z])
        assert equal_size(dx, x) and equal_size(dy, y), f"{x} {y} {dx} {dy}"
        assert (dy.data == x.data).all(), f"{dy.data} {x.data}"
        assert (dx.data == y.data).all(), f"{dx.data} {y.data}"
        assert (dz.data == 1).all()
        
    def test_mixed_derivative_through_hooked_broadcast(self):
        for shape in ((3,), (1, 1, 1, 3), (1, 1, 1, 1, 3)):
            with self.subTest(shape=shape):
                x = jt.array([1., 2., 3.]).reshape(shape)
                scale = jt.array(2.)
                coefficient = scale.broadcast(shape)
                seen = []

                def double(grad):
                    seen.append(tuple(grad.shape))
                    return grad * 2.

                coefficient.register_hook(double)
                dx = jt.grad((x * coefficient).sum(), x)
                self.assertEqual(seen, [])
                mixed = jt.grad(dx.sum(), scale)
                self.assertEqual(seen, [shape])
                self.assertEqual(mixed.item(), 6.)

    def test_check_float(self):
        x = jt.array(1)
        y = x*x
        expect_error(
            lambda: jt.grad(y, [x]),
            exc_type=RuntimeError,
            match="Loss should be float",
        )
        
    def test_grad2(self):
        def test(n):
            x = jt.array(2.0)
            y = x
            for _ in range(n-1): y = y*x
            dx, = jt.grad(y, [x])
            assert dx.data == n*2**(n-1), f"{dx.data} {x.data}, {y.data}"
        test(5)
        test(6)
        test(7)
        test(8)
        
    def test_var_index(self):
        x = jt.array(2.0)
        y = x-x
        dx, = jt.grad(y, [x])
        assert dx.data == 0, dx.data
        x = jt.array(2.0)
        y = x/x
        dx, = jt.grad(x, [y])
        assert dx.data == 0
        
    def test_random_graph(self):
        @jt.flag_scope(auto_convert_64_to_32=0)
        def test(num_vars, num_ops, seed):
            np.random.seed(seed)
            vars = []
            for _ in range(num_vars):
                vars.append(np.random.rand(1))
            def random_func(vars):
                np.random.seed(seed+1)
                vars = list(vars)
                for i in range(num_ops):
                    v1 = len(vars)-1-np.random.randint(num_vars)
                    v2 = len(vars)-1-np.random.randint(num_vars)
                    rop = "+-*/"[np.random.randint(4)]
                    if (rop == '/' or rop == '-') and v1 is v2:
                        rop = '+'
                    vout = eval(f"vars[v1]{rop}vars[v2]")
                    vars.append(vout)
                if type(vars[i]) == jt.Var:
                    for i in range(len(vars)):
                        vars[i].name("v"+str(i))
                return vout
            np_out, np_dout = ngrad(random_func, vars, 1e-7)
            
            jt_vars = [ jt.array(v) for v in vars ]
            jt_out = random_func(jt_vars)
            assert (np.abs(jt_out.data-np_out) < 1e-5).all(), (jt_out.data, np_out)
            jt_dout = jt.grad(jt_out, jt_vars)
            jt_dout = [ v.data for v in jt_dout ]
            for jt_d, np_d in zip(jt_dout, np_dout):
                assert abs(jt_d - np_d) < 1e-3, f"{jt_d} {np_d}"
        test(1,1,0)
        # test(3,3,1)
        test(3,6,0)
        test(10,100,2)
        test(30,100,4)
        test(50,100,6)
        
    @jt.flag_scope(auto_convert_64_to_32=0)
    def test_gradient_data_views_across_backward_and_independent_graphs(self):
        if not jt.flags.use_cuda:
            self.skipTest("requires active accelerator execution for storage migration")
        saved = []
        inputs = np.array([0.75, 1.25], dtype="float64")
        for coefficient in (2.0, 3.0, 5.0):
            x = jt.array(inputs)
            loss = (x * x * x * coefficient).sum()
            first = jt.grad(loss, x, retain_graph=True)
            first_host = first.data
            second = jt.grad(loss, x, retain_graph=True)
            second_host = second.data
            accumulated_host = (first + second).data
            expected = 3 * coefficient * inputs ** 2
            saved.extend(((first_host, expected), (second_host, expected),
                          (accumulated_host, 2 * expected)))
        # Later lazy gradient executions must not recycle any exported buffer.
        for actual, expected in saved:
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_top_sort(self):
        x = jt.array(2.0)
        x.name('x')
        y1 = x*x # 2
        y1.name('y1')
        y2 = x*x # 2
        y2.name('y2')
        y3 = y1*y2 # 4
        y3.name('y3')
        y4 = y3*y1 # 6
        y4.name('y4')
        y5 = y4*y1 # 8
        y5.name('y5')
        y6 = y5*y1 # 10
        y6.name('y6')
        vars = [x,y1,y2,y3,y4,y5,y6]
        grads = [ g.data for g in jt.grad(y6, vars) ]
        dx = grads[0]
        assert dx == 10*2**9, f"{grads}"
        
    def test_int_grad(self):
        x = jt.array(2.0)
        z = x*x*x*x*x
        dx, = jt.grad(z, [x])
        self.assertEqual(dx.data, 5*2**4)
        
        y1 = jt.int(x)
        y2 = jt.float(x)
        z = x*x*y1*y1*y2
        expect_error(
            lambda: jt.grad(z, [y1]),
            exc_type=RuntimeError,
            match="Targets of grad should be float or complex",
        )
        dx, = jt.grad(z, [x])
        self.assertEqual(dx.data, 48)

    def test_int_enable_grad(self):
        a = jt.int([1,2,3])
        a.requires_grad = True
        a.start_grad()
        
    def test_nth_grad(self):
        x = jt.array(2.0)
        y = x*x*x*x
        dx = jt.grad(y, x)
        ddx = jt.grad(dx, x)
        dddx = jt.grad(ddx, x)
        self.assertEqual(y.data, 2**4)
        self.assertEqual(dx.data, 4*2**3)
        self.assertEqual(ddx.data, 4*3*2**2)
        self.assertEqual(dddx.data, 4*3*2*2**1)

    def test_no_grad(self):
        # `live_vars` is process-global and carries a floor from whatever cached
        # Vars the process already holds: `jittor.fft._dft_mat_cache` and the
        # attention need-length cache keep theirs for the life of the
        # interpreter, so *whichever file ran first* decides the number --
        # measured 28 with `tests/ops/test_fft_op.py` collected first, 9 in the
        # native half of the gate, and 2 when this file runs alone. The absolute
        # `== 2` was therefore an assertion about the session, not about this
        # test; `tests/_helpers/state_leaks.py` states the rule for this counter
        # class. The clean before the snapshot makes the baseline the floor: vars
        # left over by earlier tests are released by this test's own `jt.clean()`,
        # so a baseline taken without one is higher than the count returns to
        # (same idiom as tests/ops/test_merge_single_array_op.py::test6).
        jt.clean()
        floor = jt.introspection.counters.live_vars
        a = jt.array(1.0)
        with jt.no_grad():
            b = a
            for i in range(10):
                b = b.clone() + 1
        assert b.data == 11
        jt.clean()
        # The ten no_grad clones are gone; this test's own two Vars survive.
        assert jt.introspection.counters.live_vars == floor + 2

    def test_requires_grad(self):
        a = jt.array(2.0)
        assert a.requires_grad == True
        a.requires_grad = False
        assert a.requires_grad == False
        assert jt.grad(a**2, a) == 0
        a.requires_grad = True
        assert a.requires_grad == True
        assert jt.grad(a**2, a) == 4


if __name__ == "__main__":
    unittest.main()
