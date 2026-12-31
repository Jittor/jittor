# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: Dun Liang <randonlang@gmail.com>. 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
import numpy as np

class TestIndexOp(unittest.TestCase):
    def test(self):
        assert (jt.index([2,2], 0).data==[[0,0],[1,1]]).all()
        assert (jt.index([2,2], 1).data==[[0,1],[0,1]]).all()
        a = jt.index([2,2], 0)
        b = jt.index([2,2], 1)
        c = a+b
        assert (c.data==[[0,1],[1,2]]).all(), c.data

    @forbid_backend_fallbacks()
    def test_native_integer_range_and_fused_offsets(self):
        # Exercise the underlying C++ entry used by stride and sort graphs.
        # The Python index wrapper has a separate accelerator implementation.
        for dtype in ("int32", "int64"):
            for n in (1, 3, 263):
                for fused in (False, True):
                    with self.subTest(dtype=dtype, length=n, fused=fused):
                        x = jt.ops.index([n], 0, dtype)
                        expected = np.arange(n, dtype=dtype)
                        if fused:
                            x = x * 3 + 1
                            expected = expected * 3 + 1
                        self.assertEqual(str(x.dtype), dtype)
                        if jt.flags.use_cuda:
                            x.sync()
                            self.assertEqual(x.location(), "device")
                        np.testing.assert_array_equal(x.numpy(), expected)

    def test_multioutput(self):
        a,b = jt.index([2,2])
        jt.sync([a,b])
        assert (a.data==[[0,0],[1,1]]).all()
        assert (b.data==[[0,1],[0,1]]).all(), b.data

    def test_multioutput2(self):
        a,b = jt.index([3,3])
        assert (a.data==[[0,0,0],[1,1,1],[2,2,2]]).all()
        assert (b.data==[[0,1,2],[0,1,2],[0,1,2]]).all(), b.data
        a,b = jt.index([3,3])
        c = a+b
        assert (c.data==[[0,1,2],[1,2,3],[2,3,4]]).all(), c.data

    def test_multioutput3(self):
        a,b = jt.index([3,3])
        del a
        assert (b.data==[[0,1,2],[0,1,2],[0,1,2]]).all(), b.data

    def test_vary_shape_dep(self):
        a, = jt.where([1,0,1])
        b, = a.index_var()
        assert (b.data==[0,1]).all()
        
    def test_vary_shape_dep2(self):
        a = jt.array([[1,2,3],[4,5,6],[7,8,9]])
        index0, = jt.where(a.sum(1)>7) # [1,2]
        index0 = index0.broadcast([1,3], dims=[1]) # [[1,1,1],[2,2,2]]
        index1 = index0.index_var(1) # [[0,1,2],[0,1,2]]
        b = a.reindex_var([index0, index1])
        assert (b.data==[[4,5,6],[7,8,9]]).all()
        assert (index0.data==[[1,1,1],[2,2,2]]).all()
        assert (index1.data==[[0,1,2],[0,1,2]]).all()

    def test_doc(self):
        assert "Index Operator" in jt.index.__doc__

    def test_wrong_fuse(self):
        a,b = jt.index([10,10])
        c = jt.zeros([10,10])
        c = c.reindex([b+1,a])
        x = b.clone()
        jt.sync([c, x])

if __name__ == "__main__":
    unittest.main()