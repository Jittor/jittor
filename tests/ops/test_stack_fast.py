
from _helpers import capability as _test_capability
# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# Maintainers:
#     Jittor contributors.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest

import numpy as np

import jittor as jt


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestStackFast(unittest.TestCase):

    def test_no_grad_cuda_stack_matches_numpy(self):
        rng = np.random.RandomState(241)

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            for n in (2, 3):
                for dim in (0, 1, -1, 3):
                    arrays = [
                        rng.randn(2, 3, 5).astype("float16")
                        for _ in range(n)
                    ]
                    out = jt.stack([jt.array(a) for a in arrays], dim=dim)
                    ref = np.stack(arrays, axis=dim)
                    np.testing.assert_array_equal(out.numpy(), ref)

    def test_cat_n_materializes_only_incompatible_rows(self):
        from jittor._runtime.dispatch import backend_op

        with jt.flag_scope(use_cuda=1):
            data = np.arange(27, dtype=np.float32).reshape(3, 9)
            source = jt.array(data).start_grad()
            rows = source._strided_view((3, 4), (9, 1), 1)
            columns = source._strided_view((3, 4), (9, 2), 1)
            self.assertFalse(rows._storage_is_contiguous())
            self.assertFalse(columns._storage_is_contiguous())
            # Cover both the by-value and device-staged descriptor paths.
            for count in (3, 33):
                for stack in (False, True):
                    with self.subTest(count=count, stack=stack):
                        inputs = [rows] * (count - 1) + [columns]
                        result = backend_op("cat_n")(inputs, 1, stack)
                        self.assertEqual(result._producer_name(), "fast_cat_n")
                        packed = [x._storage_is_contiguous() for x in result._inputs()]
                        self.assertEqual(packed, [False] * (count - 1) + [True])
                        combine = np.stack if stack else np.concatenate
                        arrays = [data[:, 1:5]] * (count - 1) + [data[:, 1::2]]
                        np.testing.assert_array_equal(result.numpy(), combine(arrays, axis=1))

    def test_no_grad_cuda_unbind_matches_numpy(self):
        rng = np.random.RandomState(242)

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            for shape, dim in (
                ((8, 3, 12, 128), 1),
                ((1, 16, 3, 12, 128), 2),
                ((8, 2, 12, 128), -3),
                ((1, 1029, 2, 12, 128), 2),
            ):
                arr = rng.randn(*shape).astype("float16")
                outs = jt.unbind(jt.array(arr), dim=dim)
                refs = np.split(arr, arr.shape[dim], axis=dim)
                refs = [np.squeeze(ref, axis=dim) for ref in refs]
                self.assertEqual(len(outs), len(refs))
                for out, ref in zip(outs, refs):
                    np.testing.assert_array_equal(out.numpy(), ref)


if __name__ == "__main__":
    unittest.main()
