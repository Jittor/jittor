# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for core autograd, indexing, reduce, matmul, optimizer,
and module grad-preservation invariants."""

import unittest

import numpy as np

import jittor as jt
from jittor import nn


_HAS_CUDA = bool(getattr(jt.compiler, "has_cuda", False))


class TestAutogradAndIndexingRegressions(unittest.TestCase):
    def test_grad_repeated_targets_and_retain_graph_false(self):
        x = jt.array([2.0, -3.0], dtype="float32")
        gx1, gx2 = jt.grad((x * x).sum(), [x, x])
        np.testing.assert_allclose(gx1.numpy(), [4.0, -6.0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gx2.numpy(), [4.0, -6.0], rtol=1e-5, atol=1e-5)

        y = jt.array([1.5, 2.5], dtype="float32")
        z = y * y
        gz = jt.grad(z.sum(), z, retain_graph=False)
        np.testing.assert_allclose(gz.numpy(), [1.0, 1.0], rtol=1e-5, atol=1e-5)

        # Custom Function returning mismatched gradient shape must raise instead of silently accepting.
        class _BadShapeGrad(jt.Function):
            def execute(self, a):
                return a * 2.0

            def grad(self, grad_out):
                return grad_out.reshape(-1)

        bad_x = jt.ones((2, 3), dtype="float32")
        with self.assertRaises(Exception):
            jt.grad(_BadShapeGrad.apply(bad_x).sum(), bad_x).sync()

    def test_liveness_repeated_input_and_transpose_inplace_safety(self):
        # Repeated input `t + t` must not prematurely release pending liveness.
        x = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
        t = x * 2.0
        y = t + t
        loss = (y * y).sum()
        gx = jt.grad(loss, x).numpy()
        np.testing.assert_allclose(gx, [32.0, 64.0, 96.0, 128.0], rtol=1e-5, atol=1e-5)

        # In-place update on a transposed expression must not clobber unread elements.
        m = jt.arange(9, dtype="float32").reshape(3, 3)
        expected = m.numpy().T + 1.0
        m.assign(m.transpose(1, 0) + 1.0)
        np.testing.assert_allclose(m.numpy(), expected, rtol=1e-5, atol=1e-5)

    def test_storage_data_alias_write_invalidates_scalar_cache(self):
        x = jt.array([3.0], dtype="float32").stop_grad()
        self.assertAlmostEqual(float(x.item()), 3.0)
        alias = x.data
        alias[0] = 7.0
        self.assertAlmostEqual(float(x.item()), 7.0)

    def test_int64_out_of_range_index_not_narrowed_before_bounds_check(self):
        # 2**32 narrows to 0 in int32; fused reindex must validate the 64-bit value first.
        # Run under explicit CPU scope in-process (and in an isolated subprocess on CUDA
        # because a CUDA indexing fault makes the process CUDA context sticky).
        with jt.flag_scope(use_cuda=0):
            x = jt.array([10.0, 20.0], dtype="float32")
            idx = jt.array([1 << 32, 1], dtype="int64")
            with self.assertRaises(Exception):
                (x[idx] + 1.0).numpy()
        if _HAS_CUDA:
            from _helpers.child_process import run_python_child
            code = (
                "import jittor as jt; jt.flags.use_cuda = 1; "
                "x = jt.array([10.0, 20.0], dtype='float32'); "
                "idx = jt.array([1 << 32, 1], dtype='int64'); "
                "(x[idx] + 1.0).numpy()"
            )
            proc = run_python_child(["-c", code], merge_stderr=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("4294967296", proc.stdout)

    def test_setitem_strided_index_tensor(self):
        x = jt.zeros((6,), dtype="float32")
        idx = jt.array([0, 5, 2, 4, 4, 3], dtype="int64")
        x[idx[::2]] = jt.array([10.0, 20.0, 30.0], dtype="float32")
        np.testing.assert_allclose(x.numpy(), [10.0, 0.0, 20.0, 0.0, 30.0, 0.0])

    def test_fp16_max_backward_large_tie_count_in_fp32(self):
        # 4096 equal FP16 entries exceed FP16 integer precision (2048); tie-count must accumulate in FP32.
        n = 4096
        x = jt.ones((n,), dtype="float16")
        g = jt.grad(x.max(), x).float32().numpy()
        np.testing.assert_allclose(g.sum(), 1.0, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(g, np.full((n,), 1.0 / n, dtype=np.float32), rtol=1e-2, atol=1e-5)

    def test_grouped_conv_transpose3d_preserves_bias(self):
        x = jt.zeros((1, 2, 1, 1, 1), dtype="float32")
        w = jt.ones((2, 1, 1, 1, 1), dtype="float32")
        b = jt.array([2.0, 3.0], dtype="float32")
        out = nn.conv_transpose3d(x, w, bias=b, groups=2).numpy()
        np.testing.assert_allclose(out.reshape(2), [2.0, 3.0], rtol=1e-5, atol=1e-5)

    def test_empty_stepped_slice_shape(self):
        x = jt.arange(6, dtype="float32")
        y = x[1:1:2]
        self.assertEqual(tuple(y.shape), (0,))
        z = x.reshape(2, 3)[:, 2:2:3]
        self.assertEqual(tuple(z.shape), (2, 0))

    def test_strided_index_tensor_getitem(self):
        x = jt.arange(10, dtype="float32") * 10.0
        idx = jt.array([0, 9, 2, 8, 4, 7], dtype="int64")
        strided = idx[::2]
        out = x[strided]
        np.testing.assert_allclose(out.numpy(), [0.0, 20.0, 40.0])

    def test_nonempty_index_into_zero_axis_raises(self):
        x = jt.zeros((0, 3), dtype="float32")
        idx = jt.array([0], dtype="int64")
        with self.assertRaises(Exception):
            x[idx].sync()

    def test_prod_backward_single_zero_no_nan(self):
        x = jt.array([0.0, 3.0, 4.0], dtype="float32")
        y = jt.prod(x)
        g = jt.grad(y, x).numpy()
        np.testing.assert_allclose(g, [12.0, 0.0, 0.0], rtol=1e-5, atol=1e-5)

    def test_matmul_1d_by_batched_3d_contracts_penultimate_axis(self):
        a = jt.array([1.0, 2.0], dtype="float32")
        b = jt.array([[[1.0], [3.0]], [[2.0], [4.0]]], dtype="float32")
        out = jt.matmul(a, b).numpy()
        np.testing.assert_allclose(out, [[7.0], [10.0]], rtol=1e-5, atol=1e-5)

    def test_native_module_to_preserves_trainability_across_grad_modes(self):
        class _TwoParam(nn.Module):
            def __init__(self):
                super().__init__()
                self.w_train = jt.array([1.0, 2.0], dtype="float32")
                self.w_frozen = jt.array([3.0, 4.0], dtype="float32").stop_grad()

            def execute(self, x):
                return x * self.w_train + self.w_frozen

        m = _TwoParam()
        with jt.no_grad():
            m.to("float64")
        self.assertFalse(m.w_train.is_stop_grad())
        self.assertTrue(m.w_frozen.is_stop_grad())
        self.assertEqual(str(m.w_train.dtype), "float64")

        m.to("float32")
        self.assertFalse(m.w_train.is_stop_grad())
        self.assertTrue(m.w_frozen.is_stop_grad())

    def test_parameter_list_append_after_deletion(self):
        pl = nn.ParameterList([jt.array([1.0]), jt.array([2.0])])
        del pl._parameters["0"]
        pl.append(jt.array([3.0]))
        vals = sorted(float(p.item()) for p in pl.parameters())
        np.testing.assert_allclose(vals, [2.0, 3.0])

    def test_grad_scaler_multi_optimizer_unscale_isolation(self):
        p_a = jt.array([10.0], dtype="float32")
        p_b = jt.array([10.0], dtype="float32")
        opt_a = jt.optim.SGD([p_a], lr=1.0)
        opt_b = jt.optim.SGD([p_b], lr=1.0)
        scaler = jt.amp.GradScaler(init_scale=8.0, enabled=True)

        opt_a.backward(scaler.scale((p_a * 1.0).sum()))
        opt_b.backward(scaler.scale((p_b * 1.0).sum()))
        scaler.unscale_(opt_a)
        scaler.step(opt_b)
        scaler.step(opt_a)
        scaler.update()

        np.testing.assert_allclose(p_a.numpy(), [9.0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(p_b.numpy(), [9.0], rtol=1e-5, atol=1e-5)

    def test_pending_view_inplace_write_orders_after_base_reader(self):
        x = jt.array([1.0, 2.0], dtype="float32").stop_grad()
        x.sync()
        r = x.sum()
        v = x[:1]
        v.assign(jt.zeros((1,), dtype="float32"))
        self.assertAlmostEqual(float(r.item()), 3.0, places=5)
        np.testing.assert_allclose(x.numpy(), [0.0, 2.0])

    def test_non_contiguous_numpy_data_assignment(self):
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        strided = arr[:, ::2]
        self.assertFalse(strided.flags["C_CONTIGUOUS"])
        x = jt.zeros((3, 2), dtype="float32")
        x.data = strided
        np.testing.assert_allclose(x.numpy(), strided)

    def test_fused_adamw_dtype_validation(self):
        p64 = jt.array([1.0], dtype="float64")
        m64 = jt.zeros((1,), dtype="float64")
        v64 = jt.zeros((1,), dtype="float64")
        g64 = jt.array([1e-9], dtype="float64")
        p32 = jt.array([1.0], dtype="float32")
        m32 = jt.zeros((1,), dtype="float32")
        v32 = jt.zeros((1,), dtype="float32")
        g32 = jt.array([1.0], dtype="float32")
        step = jt.array([1.0], dtype="float64")
        with self.assertRaises(Exception):
            jt.core.ops.fused_adamw(
                [p64, p32], [m64, m32], [v64, v32], [g64, g32],
                step, 1e-3, 0.9, 0.999, 0.0, 1e-8
            )
        pi = jt.array([1], dtype="int32")
        with self.assertRaises(Exception):
            jt.core.ops.fused_adamw(
                [pi], [pi], [pi], [pi], step, 1e-3, 0.9, 0.999, 0.0, 1e-8
            )

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_cuda_fused_adamw_float64_precision(self):
        with jt.flag_scope(use_cuda=1):
            p = jt.array([1.0], dtype="float64")
            m = jt.zeros((1,), dtype="float64")
            v = jt.zeros((1,), dtype="float64")
            g = jt.array([1e-9], dtype="float64")
            step = jt.array([1.0], dtype="float64")
            out = jt.core.ops.fused_adamw(
                [p], [m], [v], [g], step, 1e-3, 0.9, 0.999, 0.0, 1e-8
            )
            out[0].sync()
            # With lr=1e-3, g=1e-9, eps=1e-8, step=1: bias-corrected m_hat=g, v_hat=g^2 -> step = lr * g / (|g| + eps).
            expected = 1.0 - 1e-3 * 1e-9 / (1e-9 + 1e-8)
            self.assertAlmostEqual(float(out[0].item()), expected, places=10)

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_cuda_fast_embedding_padding_idx_and_zero_vocab(self):
        with jt.flag_scope(use_cuda=1):
            w = jt.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype="float32")
            idx = jt.array([2, 0], dtype="int64")
            out = jt.core.ops.fast_embedding(w, idx, 2)
            gw = jt.grad(out.sum(), w).numpy()
            # Row 2 == padding_idx receives 0 grad; row 0 receives [1, 1].
            np.testing.assert_allclose(gw, [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])

            # Nonempty index into 0-row embedding must raise cleanly in infer_shape.
            w_empty = jt.zeros((0, 4), dtype="float32")
            with self.assertRaises(Exception):
                jt.core.ops.fast_embedding(w_empty, jt.array([0], dtype="int64"), -1).sync()

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_cuda_fast_reduce_ext_var_zero_denom_and_normalize_nan(self):
        with jt.flag_scope(use_cuda=1):
            # kind=0 (var), param=1.0 (correction=1) -> denom = width - 1 = 0 -> NaN grad.
            x = jt.array([[2.0]], dtype="float32")
            v = jt.core.ops.fast_reduce_ext(x, 0, 1.0, False)
            gv = jt.grad(v.sum(), x).numpy()
            self.assertTrue(np.isnan(gv).all())

            # kind=4 (normalize_p2): NaN input must propagate NaN grad.
            y = jt.array([[float("nan"), 0.0]], dtype="float32")
            n = jt.core.ops.fast_reduce_ext(y, 4, 1e-12, False)
            gn = jt.grad(n.sum(), y).numpy()
            self.assertTrue(np.isnan(gn[0, 0]))

            # kind=3 (logsumexp): BF16 backward recomputes FP32 softmax accurately.
            z = jt.array([[1.0, 2.0, 3.0]], dtype="bfloat16")
            lse = jt.core.ops.fast_reduce_ext(z, 3, 0.0, False)
            gz = jt.grad(lse.sum(), z).float32().numpy()
            ref_sm = np.exp([1.0, 2.0, 3.0])
            ref_sm = ref_sm / ref_sm.sum()
            np.testing.assert_allclose(gz[0], ref_sm, rtol=2e-2, atol=2e-2)

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_cuda_fast_order_and_fast_gather_scatter_edge_cases(self):
        with jt.flag_scope(use_cuda=1):
            # mode=0 (topk) with k > width must raise.
            x = jt.array([[1.0, 2.0]], dtype="float32")
            with self.assertRaises(Exception):
                jt.core.ops.fast_order(x, 3, True, 0, False)

            # width == 0 sort (mode=3) must return empty shape without error.
            empty = jt.zeros((2, 0), dtype="float32")
            s_vals, s_idx = jt.core.ops.fast_order(empty, 0, False, 3, False)
            self.assertEqual(tuple(s_vals.shape), (2, 0))
            self.assertEqual(tuple(s_idx.shape), (2, 0))

            # Nonempty index into size-0 axis must raise on fast_gather / fast_scatter.
            zero_src = jt.zeros((2, 0), dtype="float32")
            idx = jt.zeros((2, 1), dtype="int64")
            with self.assertRaises(Exception):
                jt.core.ops.fast_gather(zero_src, 1, idx).sync()
            with self.assertRaises(Exception):
                jt.core.ops.fast_scatter(zero_src, 1, idx, jt.ones((2, 1), dtype="float32"), "assign").sync()

            # fast_layer_norm allows hidden == 0.
            empty_ln = jt.zeros((2, 0), dtype="float32").stop_grad()
            ln_out = jt.core.ops.fast_layer_norm(empty_ln, 1e-5)
            self.assertEqual(tuple(ln_out.shape), (2, 0))

            # Overlapping write_back must stage cleanly without corrupting copied bytes.
            buf = jt.arange(16, dtype="float32").stop_grad()
            buf.sync()
            dst_view = buf[2:10]
            src_view = buf[0:8]
            expected = np.arange(16, dtype=np.float32)
            expected[2:10] = np.arange(8, dtype=np.float32)
            jt.core.ops.write_back([dst_view], [src_view])[0].sync()
            np.testing.assert_allclose(buf.numpy(), expected)

    def test_divide_backward_after_forward_sync_preserves_quotient_output(self):
        # BinaryOp::grad for divide reads the quotient z (-dout * z / y) when
        # differentiating w.r.t. the denominator. Materializing forward before
        # backward (as Torch Tensor.backward does) must keep z backed even when
        # no external holder pins it and consumers like topk/argsort do not
        # mark their input _needed_by_backward.
        with jt.flag_scope(use_cuda=0):
            rng = np.random.default_rng(42)
            x_np = rng.standard_normal((4, 16)).astype(np.float32)
            w_np = rng.standard_normal((16, 8)).astype(np.float32)

            x1 = jt.array(x_np)
            w1 = jt.array(w_np)
            probs1 = jt.nn.softmax(jt.matmul(x1, w1), dim=-1)
            weights1, _ = jt.topk(probs1, 2, dim=-1)
            loss1 = weights1.sum()
            del probs1, weights1
            loss1.sync(weak_sync=False)
            g1 = jt.grad(loss1, w1).numpy()

            x2 = jt.array(x_np)
            w2 = jt.array(w_np)
            probs2 = jt.nn.softmax(jt.matmul(x2, w2), dim=-1)
            weights2, _ = jt.topk(probs2, 2, dim=-1)
            loss2 = weights2.sum()
            g2 = jt.grad(loss2, w2).numpy()

            np.testing.assert_allclose(g1, g2, rtol=1e-5, atol=1e-5)

    def test_split_backward_zero_initializes_accumulator(self):
        # Regression for GetitemOp::grads: when split slices accumulate into a
        # shared input gradient with ns_add, the base accumulator must be
        # zero-initialized rather than make_empty (which left uninitialized
        # memory in slices 0..N-2 when accumulating higher-order gradients).
        with jt.flag_scope(use_cuda=0):
            x = jt.arange(1, 6, dtype="float32")
            parts = jt.split(x, 1, dim=0)
            acc = [parts[0]]
            for part in parts[1:]:
                acc.append(acc[-1] * part)
            y = jt.concat(acc, dim=0)
            g1 = jt.grad(y.sum(), x, retain_graph=True)
            g2 = jt.grad(g1.sum(), x)
            np.testing.assert_allclose(g1.numpy(), [153.0, 76.0, 50.0, 36.0, 24.0], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g2.numpy(), [186.0, 131.0, 95.0, 72.0, 50.0], rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_cuda_grouped_conv_transpose3d_bias(self):
        with jt.flag_scope(use_cuda=1):
            x = jt.zeros((1, 2, 1, 1, 1), dtype="float32")
            w = jt.ones((2, 1, 1, 1, 1), dtype="float32")
            b = jt.array([2.0, 3.0], dtype="float32")
            out = nn.conv_transpose3d(x, w, bias=b, groups=2).numpy()
            np.testing.assert_allclose(out.reshape(2), [2.0, 3.0], rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
