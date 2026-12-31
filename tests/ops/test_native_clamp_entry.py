"""``Var.clamp`` built natively gives what ``_clamp_cpu`` gives.

With only the default kernel registered, ``clamp`` hands Python int/float
bounds to the native builder (``_fast_clamp`` in
``src/bindings/pyjt/py_compat_fast.h``), which renders ``_clamp_cpu``'s graph
op for op. The oracle is ``_clamp_cpu`` itself, reached by hiding the native
entry: dtype, values (NaN positions included) and gradients must agree for
every dtype and every bound form the native path accepts, and the forms it
declines must still work.
"""

from _helpers import capability as _test_capability

import contextlib
import math
import unittest

import numpy as np

import jittor as jt
from jittor._runtime import dispatch


@contextlib.contextmanager
def python_path():
    saved = getattr(dispatch.try_dispatch, "_native_clamp", None)
    dispatch.try_dispatch._native_clamp = None
    try:
        yield
    finally:
        dispatch.try_dispatch._native_clamp = saved


_FLOATS = ("float16", "float32", "float64")
_INTS = ("int8", "int32", "int64", "uint8")
_BOUNDS = [(0, 5), (0.5, 4.25), (None, 3), (2, None), (None, 2.5), (1.5, None), (4, 1),
           (3.5, 0.5), (0, 0), (-1e9, 1e9), (2, 2.75), (2.25, 6), (float("nan"), 3),
           (1, float("nan")), (float("-inf"), float("inf")), (-3, 100)]


def _data(dtype):
    raw = np.array([-2.0, 0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 9.0])
    if dtype in _FLOATS:
        raw = np.concatenate([raw, [np.nan, np.inf, -np.inf]])
    if dtype == "uint8":
        raw = np.abs(raw)
    return raw.astype(dtype)


class _Clamp:
    use_cuda = 0

    def setUp(self):
        self._scope = jt.flag_scope(use_cuda=self.use_cuda)
        self._scope.__enter__()

    def tearDown(self):
        self._scope.__exit__(None, None, None)

    def test_scalar_provider_precedes_the_unary_shortcut(self):
        from unittest.mock import patch
        from jittor._core import var

        x = jt.array([-1., 0.5, 3.]).stop_grad()
        x.sync()
        backend = "cuda" if self.use_cuda else "cpu"
        for target in (backend, "*"):
            with self.subTest(target=target), dispatch.override_kernel(
                    "clamp.scalar", target, lambda value, lo, hi: value):
                with patch.object(var, "_BACKEND_UNARY_EXT", wraps=var._BACKEND_UNARY_EXT) as unary:
                    self.assertIs(x.clamp(0., 1.), x)
                    unary.assert_not_called()
        np.testing.assert_array_equal(x.clamp(0., 1.).numpy(), [0., 0.5, 1.])

    def test_native_entry_is_bound_and_taken(self):
        self.assertIsNotNone(getattr(dispatch.try_dispatch, "_native_clamp", None))
        x = jt.array(_data("float32"))
        self.assertIsNot(jt.core._fast_clamp(x, 0.0, 1.0), NotImplemented)

    def test_declined_kernel_builds_the_broadcast_graph(self):
        calls = []

        def decline(x, lo, hi):
            calls.append((tuple(lo.shape), hi))
            return None

        x = jt.array([-2., 1., 3.])
        bound = jt.array([[0.], [2.]])
        backend = "cuda" if self.use_cuda else "cpu"
        with dispatch.override_kernel("clamp", backend, decline):
            y = x.clamp(bound)
        self.assertEqual(calls, [((2, 1), None)])
        np.testing.assert_array_equal(y.numpy(), [[0., 1., 3.], [2., 2., 3.]])
        dx, db = jt.grad(y.sum(), [x, bound])
        np.testing.assert_array_equal(dx.numpy(), [0., 1., 2.])
        np.testing.assert_array_equal(db.numpy(), [[1.], [2.]])

    def test_values_and_dtypes_match_the_python_path(self):
        for dtype in _FLOATS + _INTS:
            for lo, hi in _BOUNDS:
                with self.subTest(dtype=dtype, lo=lo, hi=hi):
                    raw = _data(dtype)
                    got = jt.array(raw).clamp(lo, hi)
                    with python_path():
                        want = jt.array(raw).clamp(lo, hi)
                    self.assertEqual(str(got.dtype), str(want.dtype))
                    np.testing.assert_array_equal(got.numpy(), want.numpy())

    def test_gradients_match_the_python_path(self):
        for dtype in ("float32", "float64"):
            for lo, hi in ((0.5, 4.0), (2.0, 2.0), (None, 3.0), (1, None), (5, 1)):
                with self.subTest(dtype=dtype, lo=lo, hi=hi):
                    x = jt.array(_data(dtype)[:11])
                    w = jt.array(np.arange(11).astype(dtype))
                    g = jt.grad((x.clamp(lo, hi) * w).sum(), x)
                    with python_path():
                        g2 = jt.grad((x.clamp(lo, hi) * w).sum(), x)
                    np.testing.assert_array_equal(g.numpy(), g2.numpy())

    def test_nan_input_gradient_matches(self):
        x = jt.array(np.array([np.nan, 1.0, 9.0], "float32"))
        g = jt.grad(x.clamp(0.0, 5.0).sum(), x)
        with python_path():
            g2 = jt.grad(x.clamp(0.0, 5.0).sum(), x)
        np.testing.assert_array_equal(g.numpy(), g2.numpy())

    def test_declined_forms_still_work(self):
        x = jt.array(_data("float32"))
        cases = [(jt.array(1.0), 4.0), (np.float32(1), 3), (True, 3), (0, 2 ** 40),
                 (None, None)]
        for lo, hi in cases:
            with self.subTest(lo=type(lo).__name__, hi=type(hi).__name__):
                got = x.clamp(lo, hi)
                with python_path():
                    want = x.clamp(lo, hi)
                np.testing.assert_array_equal(got.numpy(), want.numpy())
        b = jt.array(np.array([True, False]))
        np.testing.assert_array_equal(b.clamp(0, 1).numpy(), jt.array(np.array([True, False])).clamp(0, 1).numpy())
        empty = jt.zeros((0,), "float32")
        self.assertIs(empty.clamp(0, 1), empty)

    def test_empty_clamp_no_grad_does_not_return_a_trainable_input(self):
        x = jt.zeros((0, 2), "float32").start_grad()
        bound = jt.ones((1, 2), "float32").start_grad()
        with jt.no_grad():
            scalar = x.clamp(0., 1.)
            tensor = x.clamp(bound, None)
        self.assertTrue(x.requires_grad)
        self.assertTrue(bound.requires_grad)
        for y in (scalar, tensor):
            self.assertFalse(y.requires_grad)
            self.assertEqual(tuple(y.shape), (0, 2))
            self.assertEqual(str(y.dtype), "float32")
        self.assertIs(x.clamp(0., 1.), x)

    def test_empty_broadcast_tracks_all_gradient_targets(self):
        x = jt.zeros((0, 1)).start_grad()
        lo = jt.ones((1, 3)).start_grad()
        hi = jt.ones((1, 1)).start_grad()
        y = x.clamp(lo, hi)
        self.assertEqual(tuple(y.shape), (0, 3))
        inputs = [x, lo, hi]
        for g, v in zip(jt.grad(y.sum(), inputs), inputs):
            self.assertEqual(tuple(g.shape), tuple(v.shape))
            np.testing.assert_array_equal(g.numpy(), np.zeros(tuple(v.shape)))
        with self.assertRaisesRegex(RuntimeError, "not broadcastable"):
            x.clamp(lo, jt.ones((1, 2)))

    def test_a_registered_kernel_is_still_dispatched(self):
        calls = []

        def kernel(x, lo, hi):
            calls.append((lo, hi))
            return x

        with dispatch.override_kernel("clamp", "cpu" if not self.use_cuda else "cuda", kernel):
            x = jt.array(_data("float32"))
            self.assertIs(x.clamp(0, 1), x)
        self.assertEqual(calls, [(0, 1)])


class TestNativeClampCPU(_Clamp, unittest.TestCase):
    use_cuda = 0

    def test_unary_shortcut_cannot_bypass_a_registered_kernel_or_empty_policy(self):
        from unittest.mock import patch
        from jittor._core import var

        x = jt.array([0., 2.])
        empty = jt.zeros((0,), "float32")
        with patch.object(var, "_BACKEND_UNARY_EXT", side_effect=AssertionError("bypassed dispatch")):
            with dispatch.override_kernel("clamp", "cpu", lambda value, lo, hi: value):
                self.assertIs(x.clamp(0, 1), x)
            self.assertEqual(tuple(empty.clamp(0, 1).shape), (0,))

    def test_scalar_override_is_scoped_to_the_construction_backend(self):
        def foreign(*args):
            raise AssertionError("a foreign provider ran on a CPU tensor")

        x = jt.array([-1., 0.5, 3.])
        with dispatch.override_kernel("clamp.scalar", "acl", foreign):
            result = jt.core._fast_clamp(x, 0., 1.)
            self.assertIsNot(result, NotImplemented)
            np.testing.assert_array_equal(result.numpy(), [0., 0.5, 1.])
            for target in ("cpu", "*"):
                with self.subTest(target=target), dispatch.override_kernel("clamp.scalar", target, foreign):
                    self.assertIs(jt.core._fast_clamp(x, 0., 1.), NotImplemented)
                self.assertIsNot(jt.core._fast_clamp(x, 0., 1.), NotImplemented)


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestNativeClampCUDA(_Clamp, unittest.TestCase):
    use_cuda = 1


class TestACLClampSelection(unittest.TestCase):
    @jt.flag_scope(use_cuda=0)
    def test_acl_scalar_override_reaches_the_bound_provider(self):
        from unittest.mock import patch
        from jittor.backends.acl.kernels import tensor

        x = jt.array([-2., 0.5, 3.]).stop_grad()
        fast = jt.array([0., 0.5, 1.]).stop_grad()
        calls = []

        def replacement(value, lo, hi):
            self.assertIsInstance(lo, jt.Var)
            self.assertIsInstance(hi, jt.Var)
            calls.append((lo, hi))
            return value

        context = dispatch.DispatchContext("acl", 0, ("float32",))
        with patch.object(dispatch, "dispatch_context", return_value=context), \
                patch.object(tensor, "_lazy_op", return_value=lambda *args: fast) as emit, \
                dispatch.override_kernel("clamp", "acl", tensor.clamp_acl), \
                dispatch.override_kernel("clamp.scalar", "acl", tensor._clamp_acl):
            self.assertIs(x.clamp(0., 1.), fast)
            with dispatch.override_kernel("clamp.scalar", "acl", replacement):
                self.assertIs(x.clamp(0., 1.), x)
            with dispatch.override_kernel("clamp.scalar", "*", replacement, priority=1):
                self.assertIs(x.clamp(0., 1.), x)
            self.assertIs(x.clamp(0., 1.), fast)
        self.assertEqual(len(calls), 2)
        self.assertEqual(emit.call_count, 2)


class TestToSpellingCache(unittest.TestCase):

    def test_spellings_give_what_parsing_gives(self):
        from jittor.ops import tensor_protocol
        x = jt.array(np.arange(4, dtype="float32"))
        for spelling in ("int64", "float32", "cpu", jt.int64, jt.float32, jt.bool):
            with self.subTest(spelling=spelling):
                for _ in range(2):  # the second call is answered from the table
                    out = x.to(spelling)
                    self.assertEqual(tensor_protocol._parse_to((spelling,), {}),
                                     tensor_protocol._TO_SPELLINGS.get(spelling,
                                     tensor_protocol._parse_to((spelling,), {})))
                self.assertEqual(out.numpy().tolist(), x.numpy().astype(
                    str(out.dtype) if str(out.dtype) != "bool" else bool).tolist())

    def test_a_rejected_spelling_is_not_remembered(self):
        from jittor.ops import tensor_protocol
        x = jt.array([1.0])
        for _ in range(2):
            with self.assertRaises(TypeError):
                x.to("cuda1")
        self.assertNotIn("cuda1", tensor_protocol._TO_SPELLINGS)

    def test_bound_builtins_are_not_cached(self):
        from jittor.ops import tensor_protocol
        x = jt.array([1.0])
        self.assertFalse(tensor_protocol._cacheable_spelling(x.numpy))
        self.assertTrue(tensor_protocol._cacheable_spelling(jt.int64))


if __name__ == "__main__":
    unittest.main()
