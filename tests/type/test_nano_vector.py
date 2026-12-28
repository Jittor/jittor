# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: Dun Liang <randonlang@gmail.com>. 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
import time
from _helpers.assertions import expect_error

class TestNanoVector(unittest.TestCase):
    def test_shape_is_iterable(self):
        from collections.abc import Iterable
        for dims in ([], [0, 3], [2, 3], [1 << 40, 2]):
            shape = jt.NanoVector(dims)
            self.assertIsInstance(shape, Iterable)
            self.assertEqual(list(iter(shape)), dims)
        shape = jt.ones((2, 3)).shape
        self.assertIsInstance(shape, jt.NanoVector)
        self.assertIsInstance(shape, Iterable)
        self.assertEqual(tuple(shape), (2, 3))

    def test(self):
        nvector = jt.NanoVector
        nv = nvector()
        nv.append(1)
        nv.append(2)
        nv.append(3)
        nv.append(1<<40)
        assert nv[3] == (1<<40)
        assert str(nv) == "[1,2,3,1099511627776,]"
        assert nv == [1,2,3,1099511627776,]
        # Past 64 packed bits the vector spills to the heap instead of failing;
        # only the entry count is bounded.
        spilled = nvector(list(nv))
        spilled.append(1<<40)
        assert spilled == [1,2,3,1<<40,1<<40], spilled
        full = nvector(list(range(64)))
        expect_error(lambda : full.append(1), exc_type=RuntimeError,
                     match="supports at most")
        assert len(nv)==4, nv
        s = 0
        for a in nv:
            s += a
        assert (s==1+2+3+(1<<40))
        s = max(nv)
        assert s == (1<<40)
        a, b, c, d = nv
        assert [a,b,c,d] == nv
        assert nv[-1] == (1<<40)
        assert nv[:2] == [1,2]
        assert nv[:-2] == [1,2]
        assert nv[::-1] == list(nv)[::-1], (list(nv)[::-1], nv[::-1])
        assert (nvector([1,2]) + nvector([3,4])) == [1,2,3,4]
        a = nvector([1,2])
        a += [3,4]
        assert a == [1,2,3,4], a

    def test_slice_bug(self):
        a = jt.NanoVector([2,3,4,5])
        assert a[:] == [2,3,4,5]
        assert a[1:] == [3,4,5]

    def test_numel(self):
        self.assertEqual(jt.NanoVector().numel(), 1)
        self.assertEqual(jt.NanoVector([2, 3, 4, 5]).numel(), 120)
        self.assertEqual(jt.NanoVector([2, 0, 4]).numel(), 0)
        self.assertEqual(jt.NanoVector([2, 3, 4])[1:].numel(), 12)


if __name__ == "__main__":
    unittest.main()
