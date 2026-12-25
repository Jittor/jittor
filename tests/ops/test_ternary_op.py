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
from _helpers.devices import cuda_test_case
from _helpers.numerical_grad import ngrad

class TestTernaryOp(unittest.TestCase):
    def test_shape_mismatch_is_a_catchable_user_error(self):
        with self.assertRaisesRegex(RuntimeError, "Shape not match"):
            jt.ternary(
                jt.ones((2, 3)), jt.ones((3, 2)), jt.zeros((2, 3)))

    def test_with_np(self):
        np.random.seed(0)
        a = np.random.rand(5,10).astype("float32")
        b = np.random.rand(5,10).astype("float32")
        ja = jt.array(a)
        jb = jt.array(b)
        jc = jt.ternary(ja>jb, ja, jb)
        assert (jc.data==np.maximum(a,b)).all(), f"\n{jc.data}\n{np.maximum(a,b)}\n{a}\n{b}"
        jda, jdb = jt.grad(jc, [ja, jb])
        assert (jda.data==(a>b)*1).all()
        assert (jdb.data==1-(a>b)).all()

    def test_where(self):
        np.random.seed(0)
        a = np.random.rand(5,10).astype("float32")
        b = np.random.rand(5,10).astype("float32")
        ja = jt.array(a)
        jb = jt.array(b)
        jc = jt.where(ja>jb, ja, jb)
        assert (jc.data==np.maximum(a,b)).all(), f"\n{jc.data}\n{np.maximum(a,b)}\n{a}\n{b}"
        jda, jdb = jt.grad(jc, [ja, jb])
        assert (jda.data==(a>b)*1).all()
        assert (jdb.data==1-(a>b)).all()

    def test_min(self):
        np.random.seed(1)
        a = np.random.rand(5,10).astype("float32")
        b = np.random.rand(5,10).astype("float32")
        ja = jt.array(a)
        jb = jt.array(b)
        jc = jt.minimum(ja,jb)
        assert (jc.data==np.minimum(a,b)).all(), f"\n{jc.data}\n{np.minimum(a,b)}\n{a}\n{b}"
        jda, jdb = jt.grad(jc, [ja, jb])
        assert (jda.data==(a<b)*1).all()
        assert (jdb.data==1-(a<b)).all()

    def test_selects_a_value_the_same_kernel_stores(self):
        # A pending view keeps `y` an output of the fused kernel that also
        # reads it back through the select; the read must see the store, not
        # what `y`'s memory held before (here, the freed float32 source).
        a = np.random.RandomState(0).randn(2, 5, 6, 8).astype("float32")
        for dtype in ("float16", "float32"):
            with self.subTest(dtype=dtype):
                x = jt.array(a).cast(dtype)
                x.sync()
                s = a.astype(dtype).astype("float32")
                with jt.no_grad():
                    y = x + 1.0
                    z = jt.ternary(y > 0.5, y, x)
                    y_view = y.reshape(-1)
                    z.reshape(-1).sync()
                np.testing.assert_allclose(
                    z.numpy().astype("float32"),
                    np.where(s + 1 > 0.5, s + 1, s), atol=1e-2)

    def test_dynamic_producer_broadcast_and_empty_axis(self):
        import jittor_utils
        if not hasattr(TestTernaryOp, "_dyn_probe"):
            TestTernaryOp._dyn_probe = jittor_utils.compile_module(r'''
#include "core/executor.h"
#include "core/var_holder.h"
#include "ops/op_register.h"
namespace jittor {
DECLARE_FLAG(int, exec_called);

// @pyjt(ternary_with_dynamic_x)
VarHolder* ternary_with_dynamic_x(VarHolder* mask, VarHolder* cond, VarHolder* y) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    int before = exec_called;
    auto dyn_x = make_where(mask->var, ns_int32).at(0);
    CHECK(dyn_x->num < 0);
    auto out = make_ternary(cond->var, dyn_x.ptr, y->var);
    CHECK(exec_called == before);
    return new VarHolder(out.ptr);
}

// @pyjt(ternary_two_same_placeholder_dynamic)
VarHolder* ternary_two_same_placeholder_dynamic(VarHolder* m_cond, VarHolder* m_x, VarHolder* m_y) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    int before = exec_called;
    auto c = make_where(m_cond->var, ns_int32).at(0);
    auto x = make_where(m_x->var, ns_int32).at(0);
    auto y = make_where(m_y->var, ns_int32).at(0);
    CHECK(c->shape == x->shape && x->shape == y->shape && c->num < 0);
    auto out = make_ternary(c.ptr, x.ptr, y.ptr);
    CHECK(exec_called == before);
    return new VarHolder(out.ptr);
}

// @pyjt(ternary_dynamic_with_zero_axis)
VarHolder* ternary_dynamic_with_zero_axis(VarHolder* mask, VarHolder* x_empty, VarHolder* y_empty) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_broadcast = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    int before = exec_called;
    auto dyn_c = make_where(mask->var, ns_int32).at(0);
    // Add trailing size-1 axis without syncing dyn_c -> placeholder shape (-3, 1).
    auto dyn_c2 = make_broadcast(dyn_c.ptr, NanoVector({1}), NanoVector({1}));
    CHECK(dyn_c2->shape.size() == 2 && dyn_c2->shape[0] < 0 && dyn_c2->shape[1] == 1);
    auto out = make_ternary(dyn_c2.ptr, x_empty->var, y_empty->var);
    CHECK(exec_called == before);
    return new VarHolder(out.ptr);
}

// @pyjt(ternary_preresolved_producer)
VarHolder* ternary_preresolved_producer(VarHolder* mask, VarHolder* cond, VarHolder* y) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    int before = exec_called;
    auto dyn_x = make_where(mask->var, ns_int32).at(0);
    CHECK(dyn_x->num < 0);
    auto out = make_ternary(cond->var, dyn_x.ptr, y->var);
    CHECK(exec_called == before);
    // Sync dyn_x in an earlier batch before syncing out.
    runtime_executor().run_sync({dyn_x.ptr}, false, false);
    CHECK(dyn_x->is_finished() && dyn_x->num >= 0);
    runtime_executor().run_sync({out.ptr}, false, false);
    return new VarHolder(out.ptr);
}

// @pyjt(ternary_different_nanovector_packing)
VarHolder* ternary_different_nanovector_packing(VarHolder* cond, VarHolder* x, VarHolder* y) {
    auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
    NanoVector s_push;
    s_push.push_back(1);
    s_push.push_back(2);
    NanoVector s_res;
    s_res.reserve(100, 2);
    s_res.set_data(0, 1);
    s_res.set_data(1, 2);
    CHECK(s_push != s_res && nano_vector_content_eq(s_push, s_res));
    cond->var->set_shape(s_push);
    x->var->set_shape(s_res);
    y->var->set_shape(s_push);
    auto out = make_ternary(cond->var, x->var, y->var);
    return new VarHolder(out.ptr);
}

// @pyjt(where_2d_dual_unary_batch)
vector<VarHolder*> where_2d_dual_unary_batch(VarHolder* cond2d) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
    int before = exec_called;
    auto coords = make_where(cond2d->var, ns_int32);
    CHECK(coords.size() == 2 && coords[0]->num < 0 && coords[1]->num < 0);
    auto u1 = make_unary(coords[0].ptr, ns_negative);
    auto u2 = make_unary(coords[1].ptr, ns_negative);
    CHECK(exec_called == before);
    runtime_executor().run_sync({u1.ptr, u2.ptr}, false, false);
    CHECK(u1->num >= 0 && u2->num >= 0);
    return {new VarHolder(u1.ptr), new VarHolder(u2.ptr)};
}
}''', jt.compiler.cc_flags)
        probe = TestTernaryOp._dyn_probe

        with jt.flag_scope(lazy_execution=1):
            # 1. Placeholder (-3,) combined with static (2,) resolves to (2,).
            m = jt.array([1, 0, 1], dtype="int32")
            cond = jt.array([True, False])
            y = jt.array([10, 20], dtype="int32")
            m.sync(); cond.sync(); y.sync()
            out1 = probe.ternary_with_dynamic_x(m, cond, y)
            np.testing.assert_array_equal(out1.numpy(), [0, 20])

            # 2. Identical (-3,) placeholders resolving to broadcastable (1,), (3,), (1,).
            mc = jt.array([0, 1, 0], dtype="int32")
            mx = jt.array([1, 1, 1], dtype="int32")
            my = jt.array([1, 0, 0], dtype="int32")
            mc.sync(); mx.sync(); my.sync()
            out2 = probe.ternary_two_same_placeholder_dynamic(mc, mx, my)
            np.testing.assert_array_equal(out2.numpy(), [0, 1, 2])

            # 3. Negative dynamic dim (-3, 1) combined with zero-length axis (1, 0) -> (2, 0).
            xe = jt.zeros((1, 0), dtype="float32")
            ye = jt.ones((1, 0), dtype="float32")
            xe.sync(); ye.sync()
            out3 = probe.ternary_dynamic_with_zero_axis(m, xe, ye)
            self.assertEqual(tuple(out3.shape), (2, 0))

            # 4. Runtime incompatible resolved sizes (3,) vs (2,) must still raise.
            m3 = jt.array([1, 1, 1], dtype="int32")
            m3.sync()
            with self.assertRaisesRegex(RuntimeError, "Shape not match"):
                out4 = probe.ternary_with_dynamic_x(m3, cond, y)
                out4.sync()

            # 5. Pre-resolved dynamic producer (synced in an earlier batch after consumer
            # construction) must still re-infer broadcast masks and reject mismatches.
            out_p1 = probe.ternary_preresolved_producer(m, cond, y)
            np.testing.assert_array_equal(out_p1.numpy(), [0, 20])

            out_p2 = probe.ternary_preresolved_producer(mc, cond, y)
            np.testing.assert_array_equal(out_p2.numpy(), [1, 20])

            with self.assertRaisesRegex(RuntimeError, "Shape not match"):
                probe.ternary_preresolved_producer(m3, cond, y)

            cond0 = jt.zeros((0,), dtype="bool")
            y0 = jt.zeros((0,), dtype="int32")
            cond0.sync(); y0.sync()
            with self.assertRaisesRegex(RuntimeError, "Shape not match"):
                probe.ternary_preresolved_producer(m3, cond0, y0)

            out_z_ok = probe.ternary_preresolved_producer(mc, cond0, y0)
            self.assertEqual(tuple(out_z_ok.shape), (0,))

            # 6. Logically equal shapes with distinct NanoVector packed encodings must not recurse.
            pc = jt.array([[True, False]])
            px = jt.array([[10, 20]], dtype="int32")
            py = jt.array([[1, 2]], dtype="int32")
            pc.sync(); px.sync(); py.sync()
            out_pack = probe.ternary_different_nanovector_packing(pc, px, py)
            np.testing.assert_array_equal(out_pack.numpy(), [[10, 2]])

            # 7. Multi-output dynamic producer (2-D where) feeding two consumers submitted in one batch.
            cond2d = jt.array([[0, 1, 0], [1, 0, 1]], dtype="int32")
            cond2d.sync()
            u1, u2 = probe.where_2d_dual_unary_batch(cond2d)
            np.testing.assert_array_equal(u1.numpy(), [0, -1, -1])
            np.testing.assert_array_equal(u2.numpy(), [-1, 0, -2])

class TestTernaryOpCuda(TestTernaryOp, cuda_test_case(2)):
    pass

if __name__ == "__main__":
    unittest.main()
