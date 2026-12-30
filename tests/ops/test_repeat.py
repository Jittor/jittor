# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Zheng-Ning Liu <lzhengning@gmail.com>
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************


import unittest
import jittor as jt
import numpy as np


class TestRepeatOp(unittest.TestCase):
    def test_repeat(self):
        np_a = np.arange(5)
        jt_a = jt.array(np_a)

        np_b = np.tile(np_a, (2, 3))
        jt_b = jt.repeat(jt_a, (2, 3))

        assert np.allclose(np_b, jt_b.data)

        np_b = np.tile(np_a, (2, 3, 1))
        jt_b = jt.repeat(jt_a, (2, 3, 1))

        assert np.allclose(np_b, jt_b.data)

        np_a = np.arange(24).reshape(2, 3, 4)
        jt_a = jt.array(np_a)

        np_b = np.tile(np_a, (2, 3))
        jt_b = jt.repeat(jt_a, (2, 3))

        assert np.allclose(np_b, jt_b.data)


    def test_repeat_results_are_their_own_dense_storage(self):
        # Both ops are copies in torch. Built as expand + reshape they were
        # stride-0 views: an in-place write through the result was refused and
        # the result kept the source's storage (PEFT's OFT expands an identity
        # with repeat and then adds into it; HRA trains a repeat_interleave
        # result in place).
        source = jt.array(np.array([[1., 2.], [3., 4.]], dtype="float32"))
        repeated = jt.repeat(source, 2, 2)
        self.assertTrue(repeated._storage_is_contiguous())
        self.assertEqual(list(repeated._storage_strides()), [4, 1])
        interleaved = jt.repeat_interleave(source, 2, dim=0)
        self.assertTrue(interleaved._storage_is_contiguous())
        self.assertEqual(list(interleaved._storage_strides()), [2, 1])

    def test_scalar_integer_counts_and_boundaries(self):
        source = np.array([1., -2., 5.], dtype=np.float32)
        for count in (jt.array(0), jt.array(1), jt.array(3, dtype="int64"), np.array(2, dtype=np.uint32)):
            n = int(count.item())
            x = jt.array(source).start_grad()
            y = jt.repeat(x, (jt.array(2), count))
            np.testing.assert_array_equal(y.numpy(), np.tile(source, (2, n)))
            np.testing.assert_array_equal(jt.grad(y.sum(), x).numpy(), np.full_like(source, 2 * n))
        for bad in (True, np.bool_(True), jt.array(True), jt.array(1.0), np.array(1.0), jt.array([2])):
            with self.assertRaises(TypeError):
                jt.repeat(x, bad)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            jt.repeat(x, jt.array(-1))

    def test_captured_scalar_count_tracks_value_changes(self):
        with jt.no_grad():
            x = jt.array([1., 2.])
            count = jt.array(2)
            step = jt.capture_step(lambda a: jt.repeat(a, count))
            for n in (2, 2, 3, 1):
                count.update(jt.array(n))
                np.testing.assert_array_equal(step(x).numpy(), np.tile([1., 2.], n))
            self.assertIsNone(step.refused)

    def test_highdim(self):
        np_a = np.arange(64).reshape(2, 2, 2, 2, 2, 2)
        jt_a = jt.array(np_a)

        np_b = np.tile(np_a, (2, 3))
        jt_b = jt.repeat(jt_a, (2, 3))

        assert np.allclose(np_b, jt_b.data)

        np_b = np.tile(np_a, (2, 1, 1, 3))
        jt_b = jt.repeat(jt_a, (2, 1, 1, 3))

        assert np.allclose(np_b, jt_b.data)

        np_b = np.tile(np_a, (2, 1, 1, 1, 3, 1))
        jt_b = jt.repeat(jt_a, (2, 1, 1, 1, 3, 1))

        assert np.allclose(np_b, jt_b.data)

if __name__ == "__main__":
    unittest.main()