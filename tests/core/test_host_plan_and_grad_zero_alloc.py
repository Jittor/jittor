"""Regression tests for zero-alloc host execution planning, dying-input reuse,
and backward graph construction (`exec_runner.cc`, `grad.cc`, `fuser.cc`).

Covers:
  - `reads_before_writing` / `dies_after` / `reuse_dying_inputs_of` edge cases:
    diamond DAGs, multi-output fused groups, views/aliases, inputs still read
    by a downstream op inside the same fused group (non-elementwise or feeding
    another output), inputs with external consumers outside `fused.ops`,
    repeated reads of the same input, and deep chains (>60 ops) on tensors
    >= 256 KiB verified against `reuse_dying_inputs=0` on CPU and CUDA.
  - `grad()` edge cases:
    high-fanout shared Vars, multi-output ops (`OpFlags::_grads` and standard),
    duplicate targets, higher-order / nested `jt.grad` (including inside a
    tensor hook to verify `GradScratchLease` re-entrancy), `retain_graph=True`
    vs `False` release enforcement, disconnected branches, deep graphs (>200
    ops), shared/many live background `VarHolder`s, and slice-partition grads
    verified against numerical finite differences / reference on CPU and CUDA.
"""

import unittest

import numpy as np

import jittor as jt
from _helpers.common import JittorTestCase
from _helpers.device_types import instantiate_device_type_tests


def _randn(seed, *shape):
    return np.random.RandomState(seed).randn(*shape).astype("float32")


class _MultiOutPair(jt.Function):
    """Exact two-input, two-output Function for grouped `op->grads` verification."""

    def execute(self, x, y):
        self.x = x
        self.y = y
        return x * y + x, y * y - x

    def grad(self, g1, g2):
        # d(x*y + x)/dx = y + 1, d(y*y - x)/dx = -1
        # d(x*y + x)/dy = x,     d(y*y - x)/dy = 2*y
        gx = None
        gy = None
        if g1 is not None:
            gx = g1 * (self.y + 1.0)
            gy = g1 * self.x
        if g2 is not None:
            gx = (-g2) if gx is None else (gx - g2)
            gy2 = g2 * (2.0 * self.y)
            gy = gy2 if gy is None else (gy + gy2)
        return gx, gy


class TestReuseDyingInputsEdgeCases(JittorTestCase):
    """Edge cases for O(|E|) stamp-based `reads_before_writing` & `dies_after`."""

    # Every tensor here is >= 256 KiB (65536 fp32 elements) so reuse triggers.
    pass

    def test_diamond_single_output_and_multi_output_no_clobber(self, device):
        a = _randn(10, *(256, 256)) * 0.2
        b = _randn(11, *(256, 256)) * 0.2

        def run_single_out_diamond(flag):
            with jt.flag_scope(reuse_dying_inputs=flag, auto_graph_replay=0):
                x = jt.array(a) + 0.1
                y = jt.array(b) - 0.1
                jt.sync([x, y])
                p = x * 1.5 + 0.25
                q = x * (-0.75) + y * 0.5
                r = (p + q) * (p - q) + x * 0.1
                del x, y
                return r.numpy()

        ref1 = run_single_out_diamond(0)
        for flag in (1, 2):
            np.testing.assert_allclose(run_single_out_diamond(flag), ref1, rtol=1e-5, atol=1e-5)

        def run_multi_out_diamond(flag):
            # Input `x` feeds BOTH `out1` and `out2` in the same fused group:
            # neither `out1` nor `out2` may clobber `x` while the other reads it.
            with jt.flag_scope(reuse_dying_inputs=flag, auto_graph_replay=0):
                x = jt.array(a) + 0.1
                y = jt.array(b) - 0.1
                jt.sync([x, y])
                mid = x * 2.0 + 0.5
                out1 = mid * 0.5 + y * 0.3
                out2 = mid * (-0.25) + x * 0.7 - y * 0.2
                del x, y, mid
                jt.sync([out1, out2])
                return out1.numpy(), out2.numpy()

        ref_o1, ref_o2 = run_multi_out_diamond(0)
        for flag in (1, 2):
            got_o1, got_o2 = run_multi_out_diamond(flag)
            np.testing.assert_allclose(got_o1, ref_o1, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(got_o2, ref_o2, rtol=1e-5, atol=1e-5)

    def test_downstream_non_elementwise_or_external_consumer_no_clobber(self, device):
        a = _randn(12, *(256, 256)) * 0.2

        def run_with_transpose_consumer(flag):
            # `m` is read elementwise for `out1` AND transposed for `out2` inside
            # the same batch; `out1` must not overwrite `m` in place.
            with jt.flag_scope(reuse_dying_inputs=flag, auto_graph_replay=0):
                m = jt.array(a) * 1.2 + 0.3
                jt.sync([m])
                out1 = m * 3.0 - 1.0
                out2 = m.transpose(1, 0) * 0.5 + 2.0
                del m
                jt.sync([out1, out2])
                return out1.numpy(), out2.numpy()

        r1, r2 = run_with_transpose_consumer(0)
        for flag in (1, 2):
            g1, g2 = run_with_transpose_consumer(flag)
            np.testing.assert_allclose(g1, r1, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g2, r2, rtol=1e-5, atol=1e-5)

        def run_with_external_consumer(flag):
            # `m` is consumed by `out1` (synced first) AND by `ext` (synced later).
            # Because `ext` holds pending liveness on `m` outside `out1`'s fused group,
            # `out1` must not overwrite `m`.
            with jt.flag_scope(reuse_dying_inputs=flag, auto_graph_replay=0):
                m = jt.array(a) * 1.1 + 0.2
                jt.sync([m])
                out1 = m * 2.0 + 5.0
                ext = m * (-3.0) + 1.0
                del m
                jt.sync([out1])
                v1 = out1.numpy()
                jt.sync([ext])
                v2 = ext.numpy()
                return v1, v2

        e1, e2 = run_with_external_consumer(0)
        for flag in (1, 2):
            g1, g2 = run_with_external_consumer(flag)
            np.testing.assert_allclose(g1, e1, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g2, e2, rtol=1e-5, atol=1e-5)

    def test_view_alias_and_repeated_reads_in_single_op(self, device):
        a = _randn(13, *(256, 256)) * 0.2

        def run_view_and_repeat(flag):
            with jt.flag_scope(reuse_dying_inputs=flag, auto_graph_replay=0):
                m = jt.array(a) + 0.5
                jt.sync([m])
                # View alias keeps underlying storage shared; must not corrupt view.
                v = m.reshape(512, 128)
                # Repeated read `m * m + m` tests duplicate edges in `v->outputs()`.
                y = m * m + m + 0.25
                del m
                jt.sync([y, v])
                return y.numpy(), v.numpy()

        ry, rv = run_view_and_repeat(0)
        for flag in (1, 2):
            gy, gv = run_view_and_repeat(flag)
            np.testing.assert_allclose(gy, ry, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(gv, rv, rtol=1e-5, atol=1e-5)

    def test_deep_chain_over_60_ops_exact_parity(self, device):
        a = _randn(14, *(256, 256)) * 0.1

        def run_chain(flag):
            with jt.flag_scope(reuse_dying_inputs=flag, auto_graph_replay=0):
                u = jt.array(a) + 0.05
                jt.sync([u])
                h = u
                del u
                # 64 elementwise ops (32 mul + 32 add) in one fused segment
                for i in range(32):
                    h = h * 0.995 + (0.002 if (i % 2 == 0) else -0.001)
                return h.numpy()

        ref = run_chain(0)
        for flag in (1, 2):
            np.testing.assert_allclose(run_chain(flag), ref, rtol=1e-5, atol=1e-5)

    def test_high_fanout_shared_input_across_many_segments(self, device):
        # One shared >=256 KiB unheld input consumed by 256 separate fused
        # segments (exceeding fuser sibling cutoff of 16): must not clobber
        # early, must release cleanly on the final reader (flag=2), and must
        # not scale quadratically in global fanout.
        a = _randn(15, 256, 256) * 0.05
        n_readers = 256

        def run(flag):
            with jt.flag_scope(reuse_dying_inputs=flag, auto_graph_replay=0):
                shared = jt.array(a) + 0.1
                jt.sync([shared])
                outs = []
                for k in range(n_readers):
                    # Each consumer produces a 256 KiB elementwise output and
                    # stops fusion into a single segment via stop_fuse so each
                    # triggers `reuse_dying_inputs_of` independently.
                    y = (shared * (1.0 + 0.001 * k) + 0.01 * k).stop_fuse()
                    outs.append(y.sum())
                del shared
                total = outs[0]
                for o in outs[1:]:
                    total = total + o
                return float(total.item())

        ref = run(0)
        for flag in (1, 2):
            np.testing.assert_allclose(run(flag), ref, rtol=1e-4, atol=1e-3)


class TestGradZeroAllocEdgeCases(JittorTestCase):
    """Edge cases for flat CSR `GradOpSnapshot`, `GradScratch`, and `held_vars`."""

    def test_high_fanout_shared_var_matches_finite_diff(self, device):
        x_np = _randn(20, 6, 8) * 0.3
        w_nps = [_randn(21 + k, 8, 8) * 0.2 for k in range(10)]

        def eval_np(xv):
            acc = np.zeros_like(xv)
            for k, w in enumerate(w_nps):
                branch = np.maximum(xv @ w + (k + 1) * 0.05 * xv, 0.0)
                acc = acc + branch * (0.2 + 0.03 * k)
            acc = acc + xv * xv * 0.5
            return float(np.sum(acc * acc))

        x = jt.array(x_np)
        ws = [jt.array(w) for w in w_nps]
        acc = jt.zeros_like(x)
        for k, w in enumerate(ws):
            branch = jt.nn.relu(jt.matmul(x, w) + (k + 1) * 0.05 * x)
            acc = acc + branch * (0.2 + 0.03 * k)
        acc = acc + x * x * 0.5
        loss = (acc * acc).sum()
        gx = jt.grad(loss, x).numpy()

        eps = 1e-3
        num_gx = np.zeros_like(x_np)
        for idx in np.ndindex(x_np.shape):
            xp = x_np.copy(); xp[idx] += eps
            xm = x_np.copy(); xm[idx] -= eps
            num_gx[idx] = (eval_np(xp) - eval_np(xm)) / (2.0 * eps)
        np.testing.assert_allclose(gx, num_gx, rtol=2e-2, atol=2e-2)

    def test_multi_output_grouped_op_and_duplicate_targets(self, device):
        x_np = _randn(30, 8, 6) * 0.5
        y_np = _randn(31, 8, 6) * 0.5
        x = jt.array(x_np)
        y = jt.array(y_np)
        o1, o2 = _MultiOutPair.apply(x, y)
        loss = (o1 * 1.3 + o2 * (-0.7)).sum()
        gx1, gx2, gy1, gx3 = jt.grad(loss, [x, x, y, x])

        expected_gx = 1.3 * (y_np + 1.0) + (-0.7) * (-1.0)
        expected_gy = 1.3 * x_np + (-0.7) * (2.0 * y_np)
        for gx in (gx1, gx2, gx3):
            np.testing.assert_allclose(gx.numpy(), expected_gx, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gy1.numpy(), expected_gy, rtol=1e-5, atol=1e-5)

    def test_higher_order_grad_retain_graph_and_nested_hook_reentrancy(self, device):
        # 1. Higher-order grad + retain_graph=True followed by retain_graph=False
        x_np = np.array([1.5, -2.0, 0.75, 3.0], dtype="float32")
        x = jt.array(x_np)
        y = (x * x * x + 2.0 * x * x - 5.0 * x).sum()
        g1_a = jt.grad(y, x, retain_graph=True)
        g2 = jt.grad((g1_a * g1_a).sum(), x, retain_graph=True)
        # Second backward on retained graph must succeed identically
        g1_b = jt.grad(y, x, retain_graph=False)
        # Third backward after retain_graph=False (while graph edges are still
        # pending) must raise on the released graph instead of returning zeros.
        with self.assertRaisesRegex(RuntimeError, r"backward through the graph a second time"):
            jt.grad(y, x)
        np.testing.assert_allclose(g1_a.numpy(), 3 * x_np**2 + 4 * x_np - 5, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g1_b.numpy(), g1_a.numpy(), rtol=1e-5, atol=1e-5)
        # d/dx[(3x^2 + 4x - 5)^2] = 2 * (3x^2 + 4x - 5) * (6x + 4)
        expected_g2 = 2.0 * (3 * x_np**2 + 4 * x_np - 5) * (6 * x_np + 4)
        np.testing.assert_allclose(g2.numpy(), expected_g2, rtol=1e-4, atol=1e-4)

        # 2. Nested jt.grad inside a tensor hook (stresses GradScratchLease fallback)
        hook_called = []
        a = jt.array([2.0, -3.0, 4.0], dtype="float32")
        mid = a * a + a

        def reentrant_hook(g):
            # Trigger an independent nested jt.grad() while outer GradScratch is in_use!
            z = jt.array([1.0, 2.0, 3.0], dtype="float32")
            gz = jt.grad((z * z * z).sum(), z)
            hook_called.append(gz.numpy())
            return g * 2.0

        mid.register_hook(reentrant_hook)
        loss = (mid * 3.0).sum()
        ga = jt.grad(loss, a)
        self.assertEqual(len(hook_called), 1)
        np.testing.assert_allclose(hook_called[0], [3.0, 12.0, 27.0], rtol=1e-5, atol=1e-5)
        # d(3*(a^2+a))/d(mid) = 3 -> hook doubles to 6 -> * (2a + 1)
        a_np = np.array([2.0, -3.0, 4.0], dtype="float32")
        np.testing.assert_allclose(ga.numpy(), 6.0 * (2.0 * a_np + 1.0), rtol=1e-5, atol=1e-5)

    def test_disconnected_branches_and_empty_gvars(self, device):
        x = jt.array([1.0, 2.0, 3.0], dtype="float32")
        u = jt.array([4.0, 5.0], dtype="float32")
        loss = (x * x).sum()

        # Mixed connected + disconnected targets
        gx, gu = jt.grad(loss, [x, u])
        np.testing.assert_allclose(gx.numpy(), [2.0, 4.0, 6.0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(gu.numpy(), [0.0, 0.0], rtol=1e-5, atol=1e-5)

        # Completely disconnected target -> empty gvars path in retain_graph=False
        gu_only = jt.grad(loss, u, retain_graph=False)
        np.testing.assert_allclose(gu_only.numpy(), [0.0, 0.0], rtol=1e-5, atol=1e-5)

    def test_deep_graph_over_200_ops_with_many_and_shared_holders(self, device):
        # Create many background holders to exercise the zero-alloc held-var path
        bg_holders = [jt.array([float(i % 13)]) for i in range(500)]
        jt.sync(bg_holders)

        x_np = _randn(40, 4, 8) * 0.2
        x = jt.array(x_np)
        # Keep an extra held reference to an intermediate and release one alias
        h = x
        saved_mid = None
        for i in range(110):
            # 2+ ops per step -> >220 ops total
            h = h * 0.99 + 0.01
            h = h + 0.005 * (h * h)
            if i == 50:
                saved_mid = h
        loss = (h * h).sum()
        # Run backward with retain_graph=False while saved_mid and bg_holders are alive
        gx = jt.grad(loss, x, retain_graph=False)
        jt.sync([gx, saved_mid])

        # Verify against numpy reference forward + finite diff on a subset of entries
        def fwd_np(xv):
            v = xv.astype("float64")
            for _ in range(110):
                v = v * 0.99 + 0.01
                v = v + 0.005 * (v * v)
            return float(np.sum(v * v))

        gx_got = gx.numpy()
        eps = 1e-3
        for idx in [(0, 0), (1, 3), (2, 5), (3, 7)]:
            xp = x_np.copy(); xp[idx] += eps
            xm = x_np.copy(); xm[idx] -= eps
            ref = (fwd_np(xp) - fwd_np(xm)) / (2.0 * eps)
            np.testing.assert_allclose(gx_got[idx], ref, rtol=1e-2, atol=1e-2)

        # Verify saved_mid still carries valid values after non-retained backward
        v = x_np.astype("float64")
        for _ in range(51):
            v = v * 0.99 + 0.01
            v = v + 0.005 * (v * v)
        np.testing.assert_allclose(saved_mid.numpy(), v.astype("float32"), rtol=1e-4, atol=1e-4)
        del bg_holders

    def test_slice_partition_and_batched_scalar_slice_grads(self, device):
        # 1. Complete single-axis slice partition via direct getitem (e.g. QKV split)
        x_np = _randn(50, 4, 12)
        x = jt.array(x_np)
        q, k, v = x[:, :4], x[:, 4:8], x[:, 8:]
        loss = (q * 1.5 + k * (-2.0) + v * 0.5).sum()
        gx = jt.grad(loss, x).numpy()
        expected = np.concatenate([
            np.full((4, 4), 1.5, dtype="float32"),
            np.full((4, 4), -2.0, dtype="float32"),
            np.full((4, 4), 0.5, dtype="float32"),
        ], axis=1)
        np.testing.assert_allclose(gx, expected, rtol=1e-5, atol=1e-5)

        # 2. Complete slice partition via reshape -> getitem (`single_slice_info`)
        x2 = jt.array(x_np)
        r1 = x2.reshape(4, 3, 4)[:, 0, :]
        r2 = x2.reshape(4, 3, 4)[:, 1, :]
        r3 = x2.reshape(4, 3, 4)[:, 2, :]
        loss2 = (r1 * 2.0 + r2 * (-1.0) + r3 * 3.0).sum()
        gx2 = jt.grad(loss2, x2).numpy()
        expected2 = np.concatenate([
            np.full((4, 4), 2.0, dtype="float32"),
            np.full((4, 4), -1.0, dtype="float32"),
            np.full((4, 4), 3.0, dtype="float32"),
        ], axis=1)
        np.testing.assert_allclose(gx2, expected2, rtol=1e-5, atol=1e-5)

        # 3. Batched one-element integer slices (`batch_slice_grads >= 4`)
        p_np = _randn(51, 8)
        p = jt.array(p_np)
        loss3 = sum(p[i] * float(i + 1) for i in range(6))
        gp = jt.grad(loss3, p).numpy()
        expected3 = np.array([1, 2, 3, 4, 5, 6, 0, 0], dtype="float32")
        np.testing.assert_allclose(gp, expected3, rtol=1e-5, atol=1e-5)

    def test_fuser_reduce_candidate_and_bounded_fusion_parity(self, device):
        x_np = _randn(60, 8, 32, 64) * 0.3
        g_np = _randn(61, 1, 1, 64) * 0.5 + 1.0
        b_np = _randn(62, 1, 1, 64) * 0.1

        def run(fuse_reduce, hard_limit):
            with jt.flag_scope(
                fuse_into_reduce=fuse_reduce,
                fuse_op_hard_limit=hard_limit,
                auto_graph_replay=0,
            ):
                x = jt.array(x_np)
                g = jt.array(g_np)
                b = jt.array(b_np)
                h = x
                for _ in range(4):
                    m = h.mean(dim=-1, keepdims=True)
                    d = h - m
                    v = (d * d).mean(dim=-1, keepdims=True)
                    h = h + (d / jt.sqrt(v + 1e-5)) * g + b
                loss = (h * h).sum()
                gx, gg, gb = jt.grad(loss, [x, g, b])
                jt.sync([loss, gx, gg, gb])
                return loss.item(), gx.numpy(), gg.numpy(), gb.numpy()

        ref = run(0, 128)
        for fuse_reduce, hard_limit in [(1, 128), (1, 12), (0, 12)]:
            got = run(fuse_reduce, hard_limit)
            np.testing.assert_allclose(got[0], ref[0], rtol=1e-4, atol=1e-4)
            for a, b in zip(got[1:], ref[1:]):
                np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)

    def test_grad_scratch_recovers_after_exception_in_hook_or_custom_backward(self, device):
        class _BoomFn(jt.Function):
            def execute(self, x):
                return x * 2.0
            def grad(self, g):
                raise RuntimeError("intentional backward boom")

        # 1. Exception inside custom op backward unwinds GradScratchLease cleanly
        x = jt.array([1.0, 2.0, 3.0], dtype="float32")
        y = _BoomFn.apply(x).sum()
        with self.assertRaisesRegex(RuntimeError, "intentional backward boom"):
            jt.grad(y, x)

        # 2. Exception inside tensor hook unwinds GradScratchLease cleanly
        x2 = jt.array([2.0, -1.0, 4.0], dtype="float32")
        m2 = x2 * x2
        def boom_hook(g):
            raise RuntimeError("intentional hook boom")
        m2.register_hook(boom_hook)
        with self.assertRaisesRegex(RuntimeError, "intentional hook boom"):
            jt.grad(m2.sum(), x2)

        # 3. Subsequent grad() calls must work cleanly with zero stale NodeIndex keys
        x3 = jt.array([1.5, -2.5, 3.5], dtype="float32")
        g3 = jt.grad((x3 * x3 * x3).sum(), x3)
        np.testing.assert_allclose(g3.numpy(), [6.75, 18.75, 36.75], rtol=1e-5, atol=1e-5)


instantiate_device_type_tests(TestReuseDyingInputsEdgeCases, globals())
instantiate_device_type_tests(TestGradZeroAllocEdgeCases, globals())


if __name__ == "__main__":
    unittest.main()
