# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""``unique`` sorts by the value it was given, not by a truncated copy of it.

The CPU kernel's comparator read every element into an ``int``::

    int lhs = @input_flatten(a, i), rhs = @input_flatten(b, i);
    if (lhs != rhs) return lhs < rhs;

so 1.5 and 1.2 were "equal" and 2**32+7 and 7 were "equal". The pass that drops
duplicates afterwards compares the *real* values of neighbours, so it only ever
merges equal elements that the sort put next to each other. Truncation kept them
apart, and the result came back **containing duplicates and out of order** --
silently, and for the two most ordinary dtypes there are.

The comment above the CUDA dispatcher called the CPU path "the (correct) CPU
implementation" and routed float and wide-integer inputs to it, so on CUDA those
dtypes reached the truncating comparator *by design*.

numpy is the oracle: ``np.unique`` is an independent implementation of the same
contract (sorted uniques, plus inverse and counts).
"""

from _helpers import capability as _test_capability
from _helpers.child_process import run_child_script

import json
import textwrap
import unittest
from unittest.mock import patch

import numpy as np

import jittor as jt


# Inputs chosen so that truncating the sort key to int collides. With the
# ordinary [1, 3, 2, 3] the two implementations agree and the defect is
# invisible, which is why it survived.
_COLLIDING = {
    "float32": np.array([1.5, 1.2, 1.5, -1.2, -1.5, 1.2], dtype="float32"),
    "float64": np.array([1.5, 1.2, 1.5, -1.2, -1.5, 1.2], dtype="float64"),
    "int64": np.array([2 ** 32 + 7, 7, 2 ** 32 + 7, 2 ** 33, 7],
                      dtype="int64"),
    # int32 fits an int, so this one always worked -- it is the control
    "int32": np.array([3, 1, 2, 1, 3], dtype="int32"),
}

_MULTI_COLUMN = {
    "float32": np.array([[1.5, 0.0], [1.2, 0.0], [1.5, 0.0]], dtype="float32"),
    "int64": np.array([[2 ** 32 + 7, 0], [7, 0], [2 ** 32 + 7, 0]],
                      dtype="int64"),
}


class _Unique:

    use_cuda = 0

    def _check(self, raw, dtype, dim=None):
        want = np.unique(raw, return_inverse=True, return_counts=True, axis=dim)
        with jt.flag_scope(use_cuda=self.use_cuda, backend_fallback="error"):
            # jt.array() narrows float64/int64 numpy arrays unless told not to,
            # and narrowing would hide the very inputs under test
            x = jt.array(raw, dtype=dtype)
            self.assertEqual(str(x.dtype), dtype)
            # Var.__bool__ reads item(). The backend may resolve the dynamic
            # length, but Python dispatch must not inspect the input values.
            with patch.object(jt.Var, "item", side_effect=AssertionError(
                    "unique read a tensor scalar")):
                plain = jt.unique(x, dim=dim)
                values, inverse, counts = jt.unique(x, True, True, True, dim)
            self.assertEqual(tuple(plain.shape), want[0].shape)
            self.assertEqual(tuple(values.shape), want[0].shape)
            for output in (plain, values, inverse, counts):
                output.sync()
                self.assertEqual(output.location(), "device" if self.use_cuda else "cpu")
            np.testing.assert_array_equal(plain.numpy(), want[0])
            got = (values.numpy(), inverse.numpy(), counts.numpy())
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1].reshape(want[1].shape), want[1])
        np.testing.assert_array_equal(got[2], want[2])

    def test_flat_values_that_collide_when_truncated(self):
        for dtype, raw in _COLLIDING.items():
            with self.subTest(dtype=dtype):
                self._check(raw, dtype)

    def test_along_a_dim_with_values_that_collide_when_truncated(self):
        for dtype, raw in _MULTI_COLUMN.items():
            with self.subTest(dtype=dtype):
                self._check(raw, dtype, dim=0)

    def test_result_is_sorted_and_free_of_duplicates(self):
        """The two properties the defect broke, stated on their own."""
        raw = _COLLIDING["float32"]
        with jt.flag_scope(use_cuda=self.use_cuda):
            got = jt.unique(jt.array(raw, dtype="float32")).numpy()
        self.assertEqual(len(got), len(set(got.tolist())),
                         "unique returned a duplicate")
        np.testing.assert_array_equal(got, np.sort(got))

    def test_uniform_dtype_coverage(self):
        """Every dtype answers the same question, including the narrow ones."""
        raw = np.array([3, 1, 2, 1, 3])
        for dtype in ("int8", "int16", "int32", "int64", "uint8",
                      "float16", "float32", "float64"):
            with self.subTest(dtype=dtype):
                with jt.flag_scope(use_cuda=self.use_cuda):
                    got = jt.unique(jt.array(raw.astype(dtype),
                                             dtype=dtype)).numpy()
                np.testing.assert_array_equal(got, np.array([1, 2, 3], dtype))

    def test_nan_in_the_first_sorted_row(self):
        """A NaN sorted to the front used to shift every CUDA inverse index.

        Row 0's "starts a new value" flag was computed as
        ``not all(x[0:1] == x[0:1])``, which is True for a NaN, and the CUDA
        kernel's scan reads that flag: three NaNs came back with inverse
        [1, 2, 3], and ``return_counts`` then scattered past the end of
        ``counts`` -- a sticky launch failure that ends the CUDA context, hence
        the child process. An all-NaN input puts a NaN first on every path.
        Each NaN is its own value, as in torch and in the CPU kernel; the order
        among NaNs is not specified, so the inverse is checked as a permutation.
        """
        for shape in ((3,), (1,), (2, 2)):
            with self.subTest(shape=shape):
                n = int(np.prod(shape))
                source = textwrap.dedent(f"""
                    import json, jittor as jt
                    with jt.flag_scope(use_cuda={self.use_cuda}):
                        x = jt.full({shape!r}, float("nan"), "float32")
                        v, i, c = jt.unique(x, True, True, True)
                        print("RESULT", json.dumps([v.numpy().tolist(),
                                                    i.numpy().reshape(-1).tolist(),
                                                    c.numpy().tolist()]))
                """)
                result = run_child_script(source, text=True, timeout=300)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                line = [l for l in result.stdout.splitlines() if l.startswith("RESULT ")][-1]
                values, inverse, counts = json.loads(line[len("RESULT "):])
                self.assertEqual(len(values), n)
                self.assertTrue(np.isnan(np.array(values, dtype="float32")).all(), values)
                self.assertEqual(sorted(inverse), list(range(n)))
                self.assertEqual(counts, [1] * n)

    def test_empty_and_single(self):
        for raw in (np.array([], dtype="float32"),
                    np.array([7.5], dtype="float32")):
            with self.subTest(n=raw.size):
                with jt.flag_scope(use_cuda=self.use_cuda):
                    got = jt.unique(jt.array(raw, dtype="float32")).numpy()
                np.testing.assert_array_equal(got, np.unique(raw))


class TestUniqueCPU(_Unique, unittest.TestCase):
    use_cuda = 0


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestUniqueCUDA(_Unique, unittest.TestCase):
    use_cuda = 1


class TestUniqueHasOneImplementation(unittest.TestCase):

    def test_no_host_synchronisation_and_no_cpu_detour(self):
        """Python dispatch must not read tensor values or switch devices.

        The old Python dispatcher used
        ``bool(((x <= 2147483647) & (x >= -2147483648)).all())`` to decide
        whether to narrow integers or switch to the CPU. That range check
        synchronized the host before the backend computed the output length.

        Only the three boolean call options may be normalized with bool().
        """
        import ast
        import inspect
        import textwrap

        tree = ast.parse(textwrap.dedent(inspect.getsource(jt.misc.unique)))
        options = {"sorted", "return_inverse", "return_counts"}
        for call in ast.walk(tree):
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "bool"):
                self.assertTrue(
                    len(call.args) == 1 and not call.keywords
                    and isinstance(call.args[0], ast.Name) and call.args[0].id in options,
                    f"unexpected truth test in unique at line {call.lineno}")
        keywords = {kw.arg for node in ast.walk(tree)
                    if isinstance(node, ast.Call) for kw in node.keywords}
        self.assertNotIn("use_cuda", keywords,
                         "unique switches devices behind the caller again")


@unittest.skipUnless(jt.has_cuda, "CUDA runtime required")
class TestUniqueOffTheAmbientDevice(unittest.TestCase):
    """`unique` must not build its prepended element on the ambient device.

    The prepend is ``jt.concat([Var([False]), diff], 0)``, and ``Var([False])``
    is created on the *ambient* device. So whenever the input lives anywhere
    else, the concat raised

        dispatch_context.cc:52: Expected all tensor inputs on the same backend
        and device ..., first input backend=1 index=0 but another input has
        backend=1 index=1

    which is every worker whose device is not the process default -- i.e. every
    rank but the first of a multi-process run. MiniMax-H3's denoise loop reaches
    it through ``torch.unique(timesteps, sorted=True, return_inverse=True)`` to
    build the AdaLN row index of the first denoise step. The element is built
    from the input now, so it carries the input's device.
    """

    def test_inverse_on_a_device_that_is_not_the_ambient_one(self):
        if jt.get_device_count() < 2:
            self.skipTest("needs a second device to differ from the ambient one")
        raw = np.array([0.75, 0.40, 0.75, 1.0, 0.40, 0.75], dtype="float32")
        expected, expected_inverse, expected_counts = np.unique(raw, return_inverse=True, return_counts=True)
        saved = jt.flags.device_id
        try:
            jt.flags.device_id = 0
            x = jt.array(raw).to_device(1)
            assert x.device_id == 1
            unique, inverse, counts = jt.unique(x, sorted=True, return_inverse=True, return_counts=True)
            assert counts.device_id == 1
            np.testing.assert_array_equal(unique.numpy(), expected)
            np.testing.assert_array_equal(inverse.numpy(), expected_inverse)
            np.testing.assert_array_equal(counts.numpy(), expected_counts)
        finally:
            jt.flags.device_id = saved


if __name__ == "__main__":
    unittest.main()
