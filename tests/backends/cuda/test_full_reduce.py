"""Whole-Var ``sum``/``mean`` on CUDA go through the two-stage reduction.

The generated kernel has every thread atomically add into the single output
element, so its cost tracks the thread count rather than the data and its
accuracy suffers from accumulating a million terms into one float. The fast path
folds per block instead. It must produce the same answer, keep gradients, and
decline every case it does not cover.
"""

from _helpers import capability as _test_capability
import unittest

import numpy as np

import jittor as jt

from jittor.backends.cuda.kernels.nn.full_reduce_cuda import _full_reduce_cuda, _full_sum_cuda_cls


class TestFullReduceDispatch(unittest.TestCase):
    """Which calls the fast path accepts. Runs without a GPU."""

    def test_explicit_cpu_skips_empty_registry_but_honors_overrides(self):
        from unittest.mock import patch
        from jittor._runtime.dispatch import override_kernel
        from jittor.backends.cuda.kernels.nn import full_reduce_cuda, spatial_mean_cuda

        with jt.flag_scope(use_cuda=0):
            x = jt.array(np.arange(8, dtype="float32").reshape(1, 2, 2, 2)).cpu()
            with patch.object(full_reduce_cuda, "_full_reduce_cuda") as full, \
                    patch.object(spatial_mean_cuda, "_spatial_mean_cuda") as spatial:
                sums = x.sum(), jt.sum(x)
                means = x.mean(), jt.mean(x)
                planes = x.mean((2, 3))
                full.assert_not_called()
                spatial.assert_not_called()
            for result in sums:
                self.assertEqual(result.item(), 28)
            for result in means:
                self.assertEqual(result.item(), 3.5)
            np.testing.assert_array_equal(planes.numpy(), [[1.5, 5.5]])

            with override_kernel("nn.full_reduce", "cpu", lambda x, divisor: x):
                self.assertIs(x.sum(), x)
            with override_kernel("nn.spatial_mean", "*", lambda x, keepdim: x):
                self.assertIs(jt.mean(x, dims=(2, 3)), x)
            self.assertEqual(x.sum().item(), 28)

    def test_full_reduce_contexts_leave_module_views_lazy(self):
        for mean in (False, True):
            function = _full_sum_cuda_cls("float32", mean)
            first, second = function(), function()
            for name in ("_modules", "_parameters", "_buffers"):
                self.assertNotIn(name, vars(first))
                self.assertIsNot(getattr(first, name), getattr(second, name))

    def test_declines_without_cuda(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.array(np.zeros(1 << 16, "float32"))
            self.assertIsNone(_full_reduce_cuda(x))

    def test_spatial_mean_dispatch_reads_axes_once(self):
        from jittor._runtime.dispatch import override_kernel
        from jittor.backends.cuda.kernels.nn.full_reduce_cuda import _route
        from unittest.mock import Mock

        class Axes(list):
            reads = 0

            def __iter__(self):
                self.reads += 1
                return super().__iter__()

        native, provider = Mock(), Mock()
        mean = _route(native, mean=True)
        with jt.flag_scope(use_cuda=0), override_kernel("nn.spatial_mean", "cpu", None):
            x = jt.zeros((1, 2, 8, 8))
            with override_kernel("nn.spatial_mean", "*", provider):
                axes = Axes([-1, 2])
                self.assertIs(mean(x, axes, True), provider.return_value)
                provider.assert_called_once_with(x, keepdim=True)
                self.assertEqual(axes.reads, 1)

                with override_kernel("nn.spatial_mean", "cpu", lambda x, keepdim: None):
                    self.assertIs(mean(x, dims=(2, -1)), native.return_value)
                    native.assert_called_once_with(x, dims=(2, -1))
                for kwargs in (dict(dim=(2, -2)), dict(axis=(2, 3.0)),
                               dict(dims=(2, 3), keepdim=1), dict(dim=(2, 3), dims=None),
                               dict(dim=(2, 3), keepdim=False, keepdims=True)):
                    self.assertIs(mean(x, **kwargs), native.return_value)
                self.assertEqual(provider.call_count, 1)

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "CUDA is required")
    def test_declines_non_float32_and_small_inputs(self):
        with jt.flag_scope(use_cuda=1):
            # ``jt.array`` narrows a float64 buffer to float32, so ask for the
            # wide dtype explicitly -- otherwise this asserts nothing.
            wide = jt.array(np.zeros(1 << 16, "float32")).cast("float64")
            self.assertEqual(str(wide.dtype), "float64")
            self.assertIsNone(_full_reduce_cuda(wide))
            self.assertIsNone(
                _full_reduce_cuda(jt.array(np.zeros(1 << 16, "int32"))))
            # Small enough that the generated kernel is not contended.
            self.assertIsNone(
                _full_reduce_cuda(jt.array(np.zeros(64, "float32"))))


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "CUDA is required")
class TestFullReduce(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(20260828)

    def test_sum_and_mean_match_a_float64_reference(self):
        with jt.flag_scope(use_cuda=1):
            for shape in ((1 << 20,), (8, 197, 768), (2048, 4096)):
                reference = self.rng.randn(*shape).astype("float32")
                x = jt.array(reference)
                wide = reference.astype("float64")
                got_sum = float(x.sum().numpy().reshape(-1)[0])
                got_mean = float(x.mean().numpy().reshape(-1)[0])
                np.testing.assert_allclose(got_sum, wide.sum(), rtol=1e-5,
                                           err_msg="sum %s" % (shape,))
                np.testing.assert_allclose(got_mean, wide.mean(), rtol=1e-5,
                                           err_msg="mean %s" % (shape,))

    def test_result_is_reproducible(self):
        # Folding per block removes the atomics, so repeated runs agree bit for
        # bit rather than depending on the order the atomics landed.
        with jt.flag_scope(use_cuda=1):
            x = jt.array(self.rng.randn(1 << 20).astype("float32"))
            values = {float(x.sum().numpy().reshape(-1)[0]) for _ in range(5)}
            self.assertEqual(len(values), 1, values)

    def test_axis_reductions_and_keepdims_are_untouched(self):
        with jt.flag_scope(use_cuda=1):
            reference = self.rng.randn(64, 128).astype("float32")
            x = jt.array(reference)
            np.testing.assert_allclose(x.sum(dim=0).numpy(), reference.sum(0),
                                       atol=1e-3, rtol=1e-4)
            np.testing.assert_allclose(x.sum(dim=1).numpy(), reference.sum(1),
                                       atol=1e-3, rtol=1e-4)
            np.testing.assert_allclose(x.mean(dim=1).numpy(), reference.mean(1),
                                       atol=1e-5, rtol=1e-5)
            kept = x.sum(keepdims=True)
            self.assertEqual(list(kept.shape), [1, 1])
            np.testing.assert_allclose(float(kept.numpy().reshape(-1)[0]),
                                       reference.astype("float64").sum(),
                                       rtol=1e-4)

    def test_integer_sum_still_works(self):
        with jt.flag_scope(use_cuda=1):
            x = jt.array(np.arange(1 << 16, dtype="int32"))
            expected = int(np.arange(1 << 16, dtype="int64").sum())
            self.assertEqual(int(x.sum().numpy().reshape(-1)[0]), expected)

    def test_gradients(self):
        with jt.flag_scope(use_cuda=1):
            reference = self.rng.randn(512, 512).astype("float32")
            x = jt.array(reference)
            np.testing.assert_allclose(jt.grad(x.sum(), x).numpy(),
                                       np.ones_like(reference), atol=1e-6)
            np.testing.assert_allclose(jt.grad(x.mean(), x).numpy(),
                                       np.full_like(reference, 1.0 / x.numel()),
                                       rtol=1e-5)
            # Through a product, the shape a real loss has.
            np.testing.assert_allclose(jt.grad((x * x).sum(), x).numpy(),
                                       2 * reference, atol=1e-4)

    def test_small_row_partials_use_native_sum_and_original_mean_divisor(self):
        from unittest.mock import patch
        from jittor.backends.cuda.kernels.nn import full_reduce_cuda

        cases = (
            # Input shape, decline native provider, expected dispatches.
            ((5, 53, 127), False, True),
            ((128, 128, 7), False, True),  # 16384 row partials
            ((16385, 7), False, False),
            ((128, 128, 7), True, True),
        )
        for shape, decline, eligible in cases:
            with self.subTest(shape=shape, decline=decline), jt.flag_scope(
                    use_cuda=1, para_opt_level=3, backend_fallback="error"):
                data = self.rng.normal(size=shape).astype("float32")
                x = jt.array(data)
                with patch.object(full_reduce_cuda, "_REDUCE_EXT",
                                  wraps=full_reduce_cuda._REDUCE_EXT) as native, \
                     patch.object(full_reduce_cuda, "_full_sum_cuda_cls",
                                  wraps=_full_sum_cuda_cls) as taped:
                    if decline:
                        native.return_value = None
                    loss = (x * x).mean()
                if eligible:
                    native.assert_called_once()
                    partial, kind, param, keepdims = native.call_args[0]
                    self.assertEqual(tuple(partial.shape), (data.size // shape[-1],))
                    self.assertEqual((kind, param, keepdims), (6, 0.0, False))
                else:
                    native.assert_not_called()
                if eligible and not decline:
                    taped.assert_not_called()
                else:
                    taped.assert_called_once_with("float32", True)
                grad = jt.grad(loss, x)
                self.assertEqual(tuple(loss.shape), ())
                np.testing.assert_allclose(loss.numpy(), (data.astype("float64")**2).mean(), rtol=1e-6)
                np.testing.assert_allclose(grad.numpy(), 2 * data / data.size, rtol=1e-6)

    def test_pending_broadcast_producer_does_not_materialize(self):
        # Every spelling the fast path redirects must stay under the same
        # budget: a materialized 4096x4096 float32 producer is 64 MiB, four
        # times the whole allowance here.
        cases = (("Var.sum", lambda p: p.sum(), False),
                 ("Var.mean", lambda p: p.mean(), True),
                 ("jt.sum", jt.sum, False),
                 ("jt.mean", jt.mean, True))
        with jt.flag_scope(use_cuda=1):
            base = jt.ones((4096, 1))
            base.sync()
            for name, reduce, is_mean in cases:
                with jt.flag_scope(use_stat_allocator=1):
                    before = jt.introspection.counters.allocator.allocated_bytes
                    total = reduce(base.expand(4096, 4096) * 2)
                    total.sync()
                    grew = jt.introspection.counters.allocator.allocated_bytes - before
                expected = 2.0 if is_mean else 4096 * 4096 * 2
                self.assertEqual(float(total.numpy()), expected, name)
                self.assertLess(grew, 4096 * 4096, (name, grew))

    def test_fused_producers_keep_accuracy_repeatability_and_gradients(self):
        with jt.flag_scope(use_cuda=1):
            for shape, expanded in (((4096, 1), (4096, 4096)),
                                    ((257, 257), (257, 257)),
                                    ((2, 513, 1), (2, 513, 33))):
                data = np.random.RandomState(711).randn(*shape).astype("float32")
                repeats = int(np.prod(expanded)) // data.size
                for mean in (False, True):
                    divisor = int(np.prod(expanded)) if mean else 1
                    reference = 2 * data.astype("float64").sum() * repeats / divisor
                    values = []
                    for trial in range(5):
                        base = jt.array(data)
                        producer = base.expand(expanded) * 2
                        result = producer.mean() if mean else producer.sum()
                        values.append(float(result.numpy()))
                        if trial == 0:
                            np.testing.assert_allclose(jt.grad(result, base).numpy(),
                                                       2 * repeats / divisor,
                                                       rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(values, reference, rtol=1e-5)
                    self.assertEqual(len(set(values)), 1, (shape, mean, values))

    def test_disabled_block_fold_and_lower_level_keep_full_reduce(self):
        data = np.random.RandomState(712).randn(128, 256).astype("float32")
        for options in ({"compile_options": {"use_shared_reduce": 0}},
                        {"para_opt_level": 0}):
            with jt.flag_scope(use_cuda=1, **options):
                x = jt.array(data)
                np.testing.assert_allclose(float((x * 2).sum().numpy()),
                                           2 * data.astype("float64").sum(), rtol=1e-5)
                np.testing.assert_allclose(jt.grad((x * 2).mean(), x).numpy(),
                                           2 / data.size, rtol=1e-5)

    def test_cpu_results_are_unchanged(self):
        # A float32 sum is order-dependent, and the CPU reduction's order is not
        # fixed: hoisting the accumulator out of the output store let the compiler
        # vectorise the loop, so this now sums in 8 lanes rather than one at a
        # time. Both are valid; which lands closer to the float64 value is down to
        # the data. These 2^18 standard normals cancel down to ~42 out of ~209000
        # of total magnitude, so a fixed relative tolerance here measures that luck
        # rather than the implementation -- the plain serial order happens to beat
        # 8 lanes on this sample. Hold the reduction to the textbook error bound
        # for floating-point summation instead: |err| <= n * eps * sum|x|, using
        # log2(n) for n since a vectorised/blocked sum accumulates in that many
        # sequential steps, not in `size` of them.
        reference = self.rng.randn(1 << 18).astype("float32")
        exact = reference.astype("float64").sum()
        bound = (np.log2(reference.size) * np.finfo("float32").eps
                 * np.abs(reference).astype("float64").sum())
        with jt.flag_scope(use_cuda=0):
            x = jt.array(reference)
            got = float(x.sum().numpy().reshape(-1)[0])
        self.assertLessEqual(
            abs(got - exact), bound,
            "cpu sum %r is off the float64 value %r by more than a float32 "
            "summation can account for (bound %r)" % (got, exact, bound))


if __name__ == "__main__":
    unittest.main()
