# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: Dun Liang <randonlang@gmail.com>. 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
import numpy as np

from _helpers.common import JittorTestCase, kernel_launches
from _helpers.device_types import instantiate_device_type_tests


class TestFuser(unittest.TestCase):
    def test_wrong_fuse(self):
        a = jt.array([1])
        b = jt.random([10,])
        c = (a * b).sum() + (a + 1)
        print(c)

    def test_wrong_fuse2(self):
        a = jt.array([1])
        b = jt.random([10,])
        c = jt.random([100,])
        bb = a*b
        cc = a*c
        jt.sync([bb,cc])
        np.testing.assert_allclose(b.data, bb.data)
        np.testing.assert_allclose(c.data, cc.data)

    def test_for_fuse(self):
        arr = []
        x = 0
        for i in range(100):
            arr.append(jt.array(1))
            x += arr[-1]
        x.sync()
        for i in range(100):
            # print(arr[i].debug_msg())
            assert ",0)" not in arr[i].debug_msg()

    def test_array_bc(self):
        # a = jt.array(1)
        with jt.profile_scope() as rep:
            b = jt.array(1).broadcast([10])
            b.sync()
        assert len(rep) == 2

    # `fuse_op_limit` bounds how many operators one fused kernel may hold, and
    # it ships on because the bound is free: it fires only on half-precision
    # chains, since a float32 chain stops itself on its own dtype casts and
    # bounding it just buys a write-out (8.1% on a 40-operator float32 chain).
    #
    # The mechanism is pinned in tests/codegen/test_fuse_op_limit.py: that limit
    # 16 splits a float16 chain, that a float32 chain survives even limit 1, and
    # that the result is bit-identical either way. What that file does not pin
    # is the *default* -- every one of its cases sets the flag by hand, so
    # flipping the default back to 0 would break the H3 decode again and leave
    # the suite green. Hence one assertion here.

    def test_fuse_op_limit_ships_enabled(self):
        # A bound that defaults to 0 removes nothing, so assert "on", not a
        # particular value: the sweep in section 47 of
        # docs/results/2026-09-14-vllm-omni-h3-enablement.md shows 8 is a little
        # faster than 16 and is not free, so the number is measured, not fixed.
        self.assertGreater(jt.flags.fuse_op_limit, 0)



def _plans_and_agrees(build, limit):
    """``build`` under ``fuse_op_limit=limit`` plans, and agrees with unbounded."""
    with jt.flag_scope(fuse_op_limit=0):
        unbounded = [v.float32().numpy() for v in build()]
    with jt.flag_scope(fuse_op_limit=limit):
        bounded = [v.float32().numpy() for v in build()]
    for a, b in zip(unbounded, bounded):
        # Not bit-identical on every backend: a wider kernel can keep an
        # intermediate in float32 that a narrower one writes out as half.
        np.testing.assert_allclose(a, b, rtol=1e-2, atol=1e-3)


def _finished_input(dtype):
    x = jt.array(np.linspace(0.1, 1, 32, dtype="float32")).cast(dtype)
    x.sync()        # finished: a boundary of the batch below, as a weight is
    return x


class TestFuseOpLimitKeepsThePlanAcyclic(JittorTestCase):
    """A bounded fusion partition must still order: its groups form a DAG.

    ``count_fuse`` unions same-level neighbours into fused groups, and
    ``build_exec_plan`` phase 4 topologically sorts those groups. Unbounded,
    a whole level component becomes one group, so no path can leave a group and
    come back. ``fuse_op_limit`` keeps only part of a half-precision component
    together, and a greedy per-edge bound used to union A with C while refusing
    the B on A -> B -> C -- or, one level up, union two ops that only a third
    group connects. Phase 4 then dequeued nothing of the cycle and died on
    ``exec_plan.cc: [check failed: queue.size() == roots.size()]``. Under
    torch-shim ``autocast`` that is what reading the gradients of
    ``nn.Sequential(Linear, GELU, Linear)`` reached at the default limit
    (compat/tests/torch/test_torch_amp_training_loop.py); these graphs reach
    it natively with a small limit. The bug is in the planner, so it is
    device-independent and runs on every device.
    """

    def test_control_path_between_fusable_ops(self, device):
        values = np.arange(33, dtype=np.float32)
        x = jt.array(values).stop_grad()
        y = jt.array(values + 10).stop_grad()
        jt.sync([x, y], device_sync=True)

        a = x + 2
        b = y + 3
        b._add_dependency([a])
        result = a + 4
        result._add_dependency([b])
        # Fusing the data edge a -> result would leave the path via b across
        # two segments, each waiting for the other.
        del a, b
        jt.sync([result], device_sync=True)
        np.testing.assert_array_equal(result.numpy(), values + 6)

    def test_rank_can_increase_inside_a_fused_group(self, device):
        x_values = np.linspace(-0.9, 0.9, 33, dtype=np.float32)
        y_values = np.linspace(0.2, 1.1, 33, dtype=np.float32)
        with jt.flag_scope(fuse_into_reduce=0, fuse_scalar_chains=0,
                           fuse_tiny_op_limit=0, fuse_op_limit=0, fuse_op_hard_limit=2):
            x = jt.array(x_values).stop_grad()
            y = jt.array(y_values).stop_grad()
            x.sync()
            y.sync()
            a = x.sin()
            b = y.sin()
            c = b.sin()
            d = a + c
            e = c + d
            s = e + c
            f = a.sin()
            t = b + f
            # The original op ranks decrease along every edge, but this does
            # not bound a path across groups formed by earlier merges.
            del a, b, c, d, e, f
            jt.sync([s, t], device_sync=True)
        a_ref = np.sin(x_values)
        b_ref = np.sin(y_values)
        c_ref = np.sin(b_ref)
        np.testing.assert_allclose(s.numpy(), (c_ref + (a_ref + c_ref)) + c_ref,
                                   rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(t.numpy(), b_ref + np.sin(a_ref),
                                   rtol=2e-6, atol=2e-6)

    def test_an_op_on_the_path_between_two_merged_ops(self, device):
        for dtype in ("float16", "bfloat16"):
            with self.subTest(dtype=dtype):
                def build():
                    x = _finished_input(dtype)
                    a = x * x
                    b = a * a
                    c = b + a
                    d = x + c
                    return [a + d]
                _plans_and_agrees(build, 2)

    def test_two_groups_joined_only_through_a_third(self, device):
        """Group {cast, x*n5, x+x} is entered at one op and left from another.

        No op-level path runs through it, so a check that walks ops finds
        nothing; the group-level quotient still has the cycle.
        """
        def build():
            x = _finished_input("float16")
            n1 = -x
            n2 = x + x
            n3 = n2 * n1
            n4 = n2 * n3            # a sink of the same batch
            n5 = n1 + n1
            n6 = x * n5
            return [n6, n4]
        _plans_and_agrees(build, 3)

    def test_merged_group_jumping_above_static_op_rank_keeps_plan_acyclic(self, device):
        """A path through a merged group can enter below `dst`'s op rank and exit above it.

        Static op-rank pruning (`rank_hi[r] < rank_lo[dst]`) used to prune `{b}`
        on the path `{m0} -> {b} -> {c1, c2} -> {d}` because `rank[b] < rank[d]`,
        even though `{c1, c2}` exits at `c2` with `rank[c2] > rank[d]`, allowing
        `{m0, d}` to merge into a 3-group cycle.
        """
        def build():
            x = _finished_input("float16")
            y = _finished_input("float16")
            z = _finished_input("float16")
            m0 = y + y
            b = m0 + z
            bz = z + z
            c1 = x + b
            c2 = x + x
            d = c2 + y
            dt = d
            for _ in range(6):
                dt = dt + dt
            return [c1, bz, dt]
        _plans_and_agrees(build, 2)


instantiate_device_type_tests(TestFuseOpLimitKeepsThePlanAcyclic, globals())


def _fused_run(build, enabled):
    with jt.flag_scope(fuse_into_reduce=enabled):
        outs = build()
        jt.sync(outs)
        return [o.numpy() for o in outs]


def _fused_kernels(build, enabled):
    with jt.flag_scope(fuse_into_reduce=enabled):
        jt.sync(build())
        jt.sync_all(True)
        with jt.profile() as p:
            jt.sync(build())
            jt.sync_all(True)
    return len(p.result.kernel_records)


class TestFuseIntoReduce(JittorTestCase):
    """A reduction takes in the elementwise group producing its input.

    `fuse_into_reduce`: the input is also read by a matmul, which cannot fuse
    and so puts the producer on another fuse level; the reduction still runs in
    the producer's kernel, which writes the input out as well. A bias gradient
    is this shape: the column sum of an activation gradient that also feeds
    the weight gradient.
    """

    def test_the_reduction_and_its_producer_share_a_kernel(self, device):
        rng = np.random.RandomState(0)
        x = jt.array(rng.randn(256, 96).astype("float32"))
        g = jt.array(rng.randn(256, 96).astype("float32"))
        w = jt.array(rng.randn(96, 32).astype("float32"))
        jt.sync([x, g, w])

        def build():
            y = (x * 0.5 + 1.0) * g
            return [y.sum(0), jt.matmul(y, w)]
        on, off = _fused_run(build, 1), _fused_run(build, 0)
        for a, b in zip(on, off):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-4)
        if jt.flags.use_cuda:
            self.assertEqual(_fused_kernels(build, 1), _fused_kernels(build, 0) - 1)

    def test_the_reduction_reads_what_it_stores_from_a_register(self, device):
        # The kernel writes `y` out for the matmul and sums it; the sum reads
        # the value it just computed rather than loading it back, which every
        # iteration used to wait on behind its own store.
        import re
        rng = np.random.RandomState(2)
        x = jt.array(rng.randn(256, 96).astype("float32"))
        g = jt.array(rng.randn(256, 96).astype("float32"))
        w = jt.array(rng.randn(96, 32).astype("float32"))
        jt.sync([x, g, w])
        with jt.flag_scope(fuse_into_reduce=1), jt.profile_scope() as rep:
            y = (x * 0.5 + 1.0) * g
            s = y.sum(0)
            jt.sync([s, jt.matmul(y, w)])
        sources = []
        for record in rep[1:]:
            try:
                with open(record[1], encoding="utf-8") as f:
                    sources.append(f.read())
            except (OSError, TypeError, IndexError):
                continue
        fused = [src for src in sources if re.search(r"(op\d+_z)p\[\w+\] = \1d;", src)]
        self.assertEqual(len(fused), 1, "no kernel stores a forwarded value")
        stored = re.search(r"(op\d+_z)p\[\w+\] = \1d;", fused[0]).group(1)
        body = fused[0].split("__global__", 1)[-1]
        self.assertNotRegex(body, r"=[^;]*\b" + stored + r"p\[")
        # The register is declared at the var's own type, spelled as a type:
        # an op's type macros are named after its template parameters, and
        # `broadcast_to` stores its `z` as `Tx`, so `opN_Tz` did not compile.
        self.assertRegex(body, r"\bfloat32 " + stored + r"d = ")
        ref = ((x.numpy() * 0.5 + 1.0) * g.numpy()).sum(0)
        np.testing.assert_allclose(s.numpy(), ref, rtol=1e-4, atol=1e-3)

    def test_a_reduction_whose_input_needs_the_matmul_stays_ordered(self, device):
        # The reduction reads the matmul's result too: merging it with the
        # elementwise group that feeds the matmul would be a cycle.
        rng = np.random.RandomState(1)
        x = jt.array(rng.randn(64, 32).astype("float32"))
        w = jt.array(rng.randn(32, 32).astype("float32"))
        jt.sync([x, w])

        def build():
            y = x * 2.0 + 1.0
            m = jt.matmul(y, w)
            return [(y * m).sum(0), m]
        on, off = _fused_run(build, 1), _fused_run(build, 0)
        for a, b in zip(on, off):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-3)

    def test_a_slice_written_in_place_keeps_the_reduction_that_fills_it(self, device):
        # The in-place setitem computes the value straight into the target's
        # storage and orders it after the target's own fill with a control
        # edge. That edge was read as a data input here, so the `zeros` fill
        # joined the reduction's kernel and overwrote the slice's first
        # element. Without MKL every CPU matmul gradient through `x[t]` (an
        # RNN's backward) took this route.
        rng = np.random.RandomState(3)
        p = rng.randn(2, 4, 5).astype("float32")
        q = rng.randn(2, 4, 5).astype("float32")
        ref = (p * q).sum(-1)
        for k in range(3):
            with self.subTest(k=k), jt.flag_scope(fuse_into_reduce=1):
                z = jt.zeros((3, 2, 4))
                z[k] = (jt.array(p) * jt.array(q)).sum(-1)
                got = z.numpy()
                np.testing.assert_allclose(got[k], ref, rtol=1e-5, atol=1e-5)
                np.testing.assert_array_equal(np.delete(got, k, 0), 0)


instantiate_device_type_tests(TestFuseIntoReduce, globals())

class TestScalarChainsFuse(JittorTestCase):
    """A Python number fuses into a consumer that is one element too.

    `count_fuse` keeps a one-element var in memory unless a broadcast reads
    it, so a scalar is not recomputed for every element of a large consumer.
    A one-element consumer reads a number once, and the number was a kernel
    of its own that wrote the constant out.
    """

    def test_a_number_in_scalar_arithmetic_is_not_a_kernel(self, device):
        s = jt.array(np.array([3.0], "float32"))
        s.sync()
        # `s * 2` and `> 1`, each with its number; four kernels before, two
        # before scalar chains fused, one now.
        count, value = kernel_launches(lambda: bool(s * 2 > 1))
        self.assertTrue(value)
        self.assertEqual(count, 1)
        count, value = kernel_launches(lambda: (s - 1).item())
        self.assertEqual(value, 2.0)
        self.assertEqual(count, 1)

    def test_scalar_ops_chain_into_one_kernel(self, device):
        # One-element elementwise ops fuse (`fuse_scalar_chains`): a gate
        # built from one parameter was a kernel per op.
        s = jt.array(np.array([3.0], "float32"))
        t = jt.array(np.array([4.0], "float32"))
        jt.sync([s, t])
        count, value = kernel_launches(lambda: ((s * t) * t).item())
        self.assertEqual(value, 48.0)
        self.assertEqual(count, 1)
        with jt.flag_scope(fuse_scalar_chains=0):
            count, value = kernel_launches(lambda: ((s * t) * t).item())
        self.assertEqual(value, 48.0)
        self.assertEqual(count, 2)

    def test_a_scalar_chain_feeds_a_tiny_broadcast(self, device):
        p = jt.array(np.array([0.1, 0.2, 0.3], "float32"))
        eye = jt.array(np.eye(2, dtype="float32"))
        flip = jt.array(np.array([[0, 1], [1, 0]], "float32"))
        jt.sync([p, eye, flip])

        def gate():
            h = p[1] / 2
            return (jt.cos(h) * eye + jt.sin(h) * flip).numpy()
        count, value = kernel_launches(gate)
        np.testing.assert_allclose(
            value, np.cos(0.1) * np.eye(2) + np.sin(0.1) * np.array([[0, 1], [1, 0]]),
            rtol=1e-5)
        with jt.flag_scope(fuse_scalar_chains=0):
            unfused, _ = kernel_launches(gate)
        self.assertLess(count, unfused)

    def test_a_scalar_accumulation_loop_is_bounded(self, device):
        # `x += a[i]` in a loop: the chain fuses, but `fuse_tiny_op_limit` bounds
        # each kernel, so the kernels a loop compiles do not grow with its
        # length (the Python numbers it reads join through their own rule).
        a = jt.array(np.arange(200, dtype="float32"))
        a.sync()

        def accumulate(n):
            x = 0
            for i in range(n):
                x = x + a[i] * 2
            return x.item()
        widest = []
        for n in (100, 200):
            with jt.profile_scope() as rep:
                value = accumulate(n)
                jt.sync_all(True)
            self.assertEqual(value, float(n * (n - 1)))
            widest.append(max(row[0].count("opkey") for row in rep[1:]))
        self.assertEqual(widest[0], widest[1])
        self.assertLessEqual(widest[1], 2 * jt.flags.fuse_tiny_op_limit)
        count, _ = kernel_launches(lambda: accumulate(100))
        self.assertLess(count, 100)

    def test_a_reduction_still_writes_its_scalar_out(self, device):
        u = jt.array(np.arange(240).astype("int32"))
        u.sync()
        # The reduction is one kernel, the constant and the subtraction one.
        count, value = kernel_launches(lambda: (u.min() - 5).item())
        self.assertEqual(value, -5)
        self.assertEqual(count, 2)

    def test_a_scalar_read_by_a_large_op_is_computed_once(self, device):
        s = jt.array(np.array([3.0], "float32"))
        x = jt.array(np.arange(1000).astype("float32"))
        jt.sync([s, x])
        # `s * 2` is one element and its consumer a thousand: it stays a
        # kernel of its own rather than being recomputed per element.
        count, value = kernel_launches(lambda: (x + s * 2).numpy())
        np.testing.assert_array_equal(value, np.arange(1000, dtype="float32") + 6)
        self.assertEqual(count, 2)


class TestGateGradientsStayBounded(JittorTestCase):
    """Forty gates built from one parameter each, differentiated together.

    Their backward passes share only constants, and with the per-slice
    gradients stacked into one scatter nothing kept them apart: the fuser made
    one ~700-operator kernel the code generator never finished. Every kernel
    now stays under `fuse_op_hard_limit`, and the gradient is the vectorised one.
    """

    def test_forty_gates(self, device):
        K = 40
        eye = jt.array(np.eye(2).astype(np.complex64))
        flip = jt.array(np.array([[0, 1], [1, 0]], np.complex64))
        neg_i = jt.array(np.complex64(-1j))
        theta = np.linspace(0.1, 1.2, K).astype(np.float32)
        p = jt.array(theta)

        def gates(p, per_slice):
            if per_slice:
                acc = 0
                for k in range(K):
                    h = p[k].astype("complex64") / 2
                    u = jt.cos(h) * eye + neg_i * jt.sin(h) * flip
                    acc = acc + (u * u).real.sum()
                return acc
            h = (p.astype("complex64") / 2).reshape(K, 1, 1)
            u = jt.cos(h) * eye + neg_i * jt.sin(h) * flip
            return (u * u).real.sum()
        want = jt.grad(gates(p, False), p).numpy()
        with jt.profile_scope() as rep:
            got = jt.grad(gates(p, True), p).numpy()
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
        widest = max(row[0].count("opkey") for row in rep[1:])
        self.assertLessEqual(widest, jt.flags.fuse_op_hard_limit)


class TestControlDependencyAcyclicity(JittorTestCase):
    """Control edges must cut fuse levels so fused groups stay acyclic.

    When op P has a control edge to an unfusable op M (e.g. ``fused_adamw``
    via ``order_after_readers`` or explicit ``_add_dependency``) and M feeds a
    downstream elementwise op Q that also reads P, ignoring control edges in
    ``count_fuse`` pass 2 leaves ``fuse_level[P] <= fuse_level[M]``. Pass 3
    then unions P and Q into one group that both precedes and depends on M,
    failing ``build_exec_plan`` phase 4 on ``queue.size() == roots.size()``.
    """

    def test_control_dep_to_unfusable_consumer_keeps_plan_acyclic(self, device):
        x_np = np.arange(16, dtype="float32").reshape(4, 4)
        y_np = np.ones((4, 4), dtype="float32")
        w_np = np.full((4, 4), 0.5, dtype="float32")
        x, y, w = jt.array(x_np), jt.array(y_np), jt.array(w_np)
        jt.sync([x, y, w])

        # With a live holder on `a`.
        a = x + 1.0
        b = jt.matmul(y, w)
        b._add_dependency([a])
        c = a + b
        np.testing.assert_allclose(c.numpy(), (x_np + 1.0) + (y_np @ w_np), rtol=1e-5, atol=1e-5)

        # Without a holder on `a` (tests materialization across the control cut).
        a2 = x * 2.0 + 1.0
        b2 = jt.matmul(y, w)
        b2._add_dependency([a2])
        c2 = a2 + b2
        del a2
        np.testing.assert_allclose(
            c2.numpy(), (x_np * 2.0 + 1.0) + (y_np @ w_np), rtol=1e-5, atol=1e-5
        )

    def test_control_ordered_intermediate_not_recomputed_after_inplace_update(self, device):
        # `a` reads `w` before AdamW overwrites `w` in place, and `c` consumes
        # both `a` and the updated `w` with no external holder left on `a`.
        # `a` must stay materialized before the update instead of being shared
        # and recomputed inside `c` from the overwritten `w`.
        w_init = np.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
        w = jt.array(w_init)
        jt.sync([w])
        opt = jt.optim.AdamW([w], lr=0.1, weight_decay=0.0)

        a = w * 2.0
        loss = (w * w).sum()
        opt.step(loss)
        _ = float(loss.item())
        c = a + w
        del a

        c_val = c.numpy()
        w_new = w.numpy()
        self.assertFalse(np.allclose(w_new, w_init))
        np.testing.assert_allclose(c_val, w_init * 2.0 + w_new, rtol=1e-5, atol=1e-5)

    def test_control_only_producer_not_pulled_into_sharegraph(self, device):
        rng = np.random.default_rng(17)
        a_np = rng.standard_normal((8, 4, 4)).astype("float32")
        b_np = rng.standard_normal((8, 4, 4)).astype("float32")
        reduced = (jt.array(a_np) * jt.array(b_np)).sum(-1)
        side = jt.array(0.0, dtype="float32").broadcast((3, 8, 4))
        side_reader = side + 1.0
        reduced._add_dependency([side])
        del side
        jt.sync([reduced, side_reader])
        np.testing.assert_allclose(reduced.numpy(), (a_np * b_np).sum(-1), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(side_reader.numpy(), np.ones((3, 8, 4), dtype="float32"))

    def test_batchnorm_train_then_eval_without_sync(self, device):
        from jittor import nn

        class TinyNet(nn.Module):
            def __init__(self, num_classes=4):
                super().__init__()
                # bias=False before BatchNorm avoids exact-zero bias gradients
                # turning CUDA reduction rounding noise into random AdamW steps.
                self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(16)
                self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(32)
                self.fc = nn.Linear(32, num_classes)

            def execute(self, x):
                x = nn.relu(self.bn1(self.conv1(x)))
                x = nn.relu(self.bn2(self.conv2(x)))
                x = x.mean(dims=[2, 3])
                return self.fc(x)

        rng = np.random.default_rng(42)
        xs_np = np.zeros((16, 3, 8, 8), dtype=np.float32)
        ys_np = np.arange(16, dtype=np.int32) % 4
        for i in range(16):
            c_id = ys_np[i]
            xs_np[i] = rng.normal(0.0, 0.2, size=(3, 8, 8)).astype(np.float32)
            xs_np[i, c_id % 3, :, :] += 2.0 if c_id < 3 else -2.0

        jt.set_global_seed(42)
        init_state = {k: v.numpy().copy() for k, v in TinyNet(4).state_dict().items()}

        def run(sync_before_eval):
            model = TinyNet(4)
            model.load_state_dict({k: jt.array(v) for k, v in init_state.items()})
            jt.sync_all()
            opt = jt.optim.AdamW(model.parameters(), lr=3e-2, weight_decay=1e-4)
            x_train, y_train = jt.array(xs_np), jt.array(ys_np)
            model.train()
            for _ in range(5):
                loss = nn.cross_entropy_loss(model(x_train), y_train)
                opt.step(loss)
                _ = float(loss.item())
            if sync_before_eval:
                jt.sync_all()
            model.eval()
            with jt.no_grad():
                return model(x_train).numpy()

        ref = run(sync_before_eval=True)
        got = run(sync_before_eval=False)
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def _bounded_tree_build(x, y, steps=13):
    for i in range(steps):
        x = (x * 0.75 - (y + (i % 3) * 0.125)).abs()
    return x


def _bounded_tree_reference(x, y, steps=13):
    for i in range(steps):
        x = np.abs(x * np.float32(0.75) - (y + np.float32((i % 3) * 0.125)))
    return x


class TestBoundedExpressionTrees(JittorTestCase):
    """Hard-limit partitioning keeps single-use branches with their readers."""

    def test_single_use_broadcast_branches_are_not_separate_kernels(self, device):
        rng = np.random.RandomState(12)
        x, y = [rng.randn(8, 16).astype(np.float32) for _ in range(2)]
        a, b = jt.array(x), jt.array(y)
        jt.sync([a, b])
        with jt.no_grad(), jt.flag_scope(fuse_op_hard_limit=24, auto_flush_ops=0):
            # Warm the exact structure before counting device launches.
            _bounded_tree_build(a, b).sync()
            with jt.profile_scope() as rep:
                result = _bounded_tree_build(a, b).numpy()
        np.testing.assert_allclose(result, _bounded_tree_reference(x, y), rtol=1e-5, atol=1e-6)
        if jt.flags.use_cuda:
            self.assertLessEqual(sum(int(row[2]) for row in rep[1:]), 5)
            self.assertLessEqual(max(row[0].count("opkey") for row in rep[1:]), 24)
            for row in rep[1:]:
                # No detached full-size fill kernel for a scalar literal.
                if "broadcast_to" in row[0]:
                    self.assertIn("binary", row[0])

    def test_bounded_tree_replay_reads_new_inputs(self, device):
        class Branches(jt.nn.Module):
            def execute(self, x, y):
                return _bounded_tree_build(x, y)
        run = jt.graph_replay(Branches().eval())
        rng = np.random.RandomState(17)
        with jt.no_grad(), jt.flag_scope(fuse_op_hard_limit=24, auto_flush_ops=0):
            for _ in range(4):
                x, y = [rng.randn(8, 16).astype(np.float32) for _ in range(2)]
                a, b = jt.array(x), jt.array(y)
                jt.sync([a, b])
                np.testing.assert_allclose(run(a, b).numpy(), _bounded_tree_reference(x, y),
                                           rtol=1e-5, atol=1e-6)
        self.assertGreater(run.stats["replayed"], 0)

    def test_shared_producers_and_multiple_sinks_remain_acyclic(self, device):
        rng = np.random.RandomState(19)
        x, y = [rng.randn(8, 16).astype(np.float32) for _ in range(2)]
        a, b = jt.array(x), jt.array(y)
        jt.sync([a, b])
        with jt.no_grad(), jt.flag_scope(fuse_op_hard_limit=12, auto_flush_ops=0):
            shared = _bounded_tree_build(a, b, 5)
            outs = [_bounded_tree_build(shared, b, 5), _bounded_tree_build(shared, a, 5), shared]
            jt.sync(outs)
            got = [v.numpy() for v in outs]
        ref = _bounded_tree_reference(x, y, 5)
        for result, expected in zip(got, [_bounded_tree_reference(ref, y, 5), _bounded_tree_reference(ref, x, 5), ref]):
            np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


instantiate_device_type_tests(TestScalarChainsFuse, globals())
instantiate_device_type_tests(TestGateGradientsStayBounded, globals())
instantiate_device_type_tests(TestControlDependencyAcyclicity, globals())
instantiate_device_type_tests(TestBoundedExpressionTrees, globals())


if __name__ == "__main__":
    unittest.main()
