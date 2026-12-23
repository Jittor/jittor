"""Run compression preserves values, inverse indices and counts on its device."""

import unittest

import numpy as np
import jittor as jt

from _helpers.capability import accelerator_required
from jittor._runtime.fallback import forbid_backend_fallbacks


def _reference(raw):
    """Independent sequential definition, including disjoint equal runs."""
    values, inverse, counts = [], [], []
    for value in raw.reshape(-1).tolist():
        if not values or value != values[-1]:
            values.append(value)
            counts.append(0)
        counts[-1] += 1
        inverse.append(len(values) - 1)
    return (np.asarray(values, dtype=raw.dtype),
            np.asarray(inverse, dtype=np.int64).reshape(raw.shape),
            np.asarray(counts, dtype=np.int64))


class _ConsecutiveCases:
    acl = False

    def _check(self, raw):
        before = jt.core.backend_fallback_count()
        with jt.flag_scope(use_acl=int(self.acl), use_cuda=int(self.acl)):
            with forbid_backend_fallbacks():
                # Explicit dtype keeps the large-integer precision case intact.
                x = jt.array(raw, dtype=raw.dtype.name)
                values, inverse, counts = jt.unique_consecutive(
                    x, return_inverse=True, return_counts=True)
                self.assertEqual(str(values.dtype), raw.dtype.name)
                self.assertEqual(str(inverse.dtype), "int64")
                self.assertEqual(str(counts.dtype), "int64")
                for actual, expected in zip((values, inverse, counts),
                                            _reference(raw)):
                    actual.sync()
                    if self.acl:
                        self.assertEqual(actual.location(), "device")
                        self.assertEqual(actual.placement_backend, 2)
                        self.assertEqual(actual.device_id, x.device_id)
                    np.testing.assert_array_equal(actual.numpy(), expected)
                jt.sync_all(True)
        self.assertEqual(jt.core.backend_fallback_count(), before)

    def test_empty(self):
        self._check(np.array([], dtype=np.int64))

    def test_singleton(self):
        self._check(np.array([-7], dtype=np.int64))

    def test_one_run(self):
        self._check(np.array([3, 3, 3, 3], dtype=np.int32))

    def test_window_sequence_25(self):
        # Repeated cumulative boundaries, including zero, are not sorted away.
        self._check(np.repeat(np.array([0, 16, 32, 48, 64], np.int32), 5))

    def test_int64_low_bits_and_disjoint_equal_runs(self):
        a, b = 2**53 + 1, 2**62 + 1
        self._check(np.array([a, a, b, b, -a, -a, a], dtype=np.int64))

    def test_flattened_input_preserves_inverse_shape(self):
        self._check(np.array([[1, 1, 2], [2, 1, 1]], dtype=np.int64))


class TestUniqueConsecutiveCPU(_ConsecutiveCases, unittest.TestCase):
    pass


@accelerator_required("acl")
class TestUniqueConsecutiveACL(_ConsecutiveCases, unittest.TestCase):
    acl = True


if __name__ == "__main__":
    unittest.main()
