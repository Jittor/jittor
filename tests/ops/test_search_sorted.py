
from _helpers import capability as _test_capability

# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import unittest
import jittor as jt
import numpy as np
from _helpers.torch_runtime import import_torch_modules, modules_available

skip_this_test = not modules_available("torch")
torch = None
tnn = None


def setUpModule():
    global torch, tnn
    if not skip_this_test:
        torch, tnn = import_torch_modules("torch", "torch.nn")

# TODO: more test
@unittest.skipIf(skip_this_test, "No Torch found")
class TestSearchSorted(unittest.TestCase):
    def test_origin(self):
        sorted = jt.array([[1, 3, 5, 7, 9], [2, 4, 6, 8, 10]])
        values = jt.array([[3, 6, 9], [3, 6, 9]])
        ret = jt.searchsorted(sorted, values)
        assert (ret == [[1, 3, 4], [1, 2, 4]]).all(), ret

        ret = jt.searchsorted(sorted, values, right=True)
        assert (ret == [[2, 3, 5], [1, 3, 4]]).all(), ret

        sorted_1d = jt.array([1, 3, 5, 7, 9])
        ret = jt.searchsorted(sorted_1d, values)
        assert (ret == [[1, 3, 4], [1, 3, 4]]).all(), ret

    def test_scalar_value(self):
        sorted_1d = jt.array([1.0, 2.0, 3.0])
        ret = jt.searchsorted(sorted_1d, 1.5)
        assert ret.dtype == "int64", ret.dtype
        assert ret.item() == 1, ret

        ret = jt.searchsorted(sorted_1d, jt.array(2.0), right=True)
        assert ret.item() == 2, ret

        ret = jt.searchsorted(sorted_1d, 1.5, out_int32=True)
        assert ret.dtype == "int32", ret.dtype
        assert ret.item() == 1, ret

        ret = jt.searchsorted(sorted_1d, 2.0, side="right")
        assert ret.item() == 2, ret

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_cuda(self):
        self.test_origin()
        self.test_scalar_value()


    def test_searchsorted_cpu(self):
        for i in range(1,3):
            s = np.sort(np.random.rand(*((10,)*i)),-1)
            v = np.random.rand(*((10,)*i))
            s_jt = jt.array(s)
            v_jt = jt.array(v)
            s_tc = torch.from_numpy(s)
            v_tc = torch.from_numpy(v)

            y_tc = torch.searchsorted(s_tc, v_tc, right=True)
            y_jt = jt.searchsorted(s_jt, v_jt, right=True)
            assert np.allclose(y_jt.numpy(), y_tc.data)
            y_jt = jt.searchsorted(s_jt, v_jt, right=False)
            y_tc = torch.searchsorted(s_tc, v_tc, right=False)
            assert np.allclose(y_jt.numpy(), y_tc.data)

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_searchsorted_gpu(self):
        self.test_searchsorted_cpu()


class TestSearchSortedNativeContracts(unittest.TestCase):
    def _run_native_contracts(self):
        unsorted = jt.array([5, 1, 7, 3], dtype="int64")
        sorter = jt.array([1, 3, 0, 2], dtype="int64")
        q = jt.array([2, 3, 6, 8], dtype="int64")
        assert jt.searchsorted(unsorted, q, sorter=sorter).numpy().tolist() == [1, 1, 3, 4]
        assert jt.searchsorted(
            unsorted, jt.array([1, 3, 5, 7], dtype="int64"), right=True, sorter=sorter
        ).numpy().tolist() == [1, 2, 3, 4]
        assert jt.searchsorted(
            unsorted, jt.array([1, 3, 5, 7], dtype="int64"), side="right", sorter=sorter
        ).numpy().tolist() == [1, 2, 3, 4]

        # 2D batch + sorter
        b2 = jt.array([[5, 1, 7, 3], [8, 2, 6, 4]], dtype="int64")
        q2 = jt.array([[2, 3], [3, 5]], dtype="int64")
        s2 = jt.array([[1, 3, 0, 2], [1, 3, 2, 0]], dtype="int64")
        assert jt.searchsorted(b2, q2, sorter=s2).numpy().tolist() == [[1, 1], [1, 2]]

        # Non-contiguous sorter & empty boundaries
        nc_sorter = jt.array([1, 9, 3, 9, 0, 9, 2], dtype="int64")[::2]
        assert jt.searchsorted(
            unsorted, jt.array([2, 6], dtype="int64"), sorter=nc_sorter
        ).numpy().tolist() == [1, 3]
        assert jt.searchsorted(
            jt.empty((0,), dtype="float32"),
            jt.array([1.0, 2.0], dtype="float32"),
            sorter=jt.empty((0,), dtype="int64"),
        ).numpy().tolist() == [0, 0]

        # Validation: sorter shape, dtype, bounds
        with self.assertRaisesRegex(RuntimeError, "boundary and sorter must have the same size"):
            jt.searchsorted(unsorted, q, sorter=jt.array([1, 3], dtype="int64"))
        with self.assertRaisesRegex(RuntimeError, "sorter must be a tensor of long dtype"):
            jt.searchsorted(unsorted, q, sorter=jt.array([1, 3, 0, 2], dtype="int32"))
        with self.assertRaisesRegex(RuntimeError, "sorter index out of range"):
            jt.searchsorted(unsorted, q, sorter=jt.array([-1, 0, 1, 2], dtype="int64"))
        with self.assertRaisesRegex(RuntimeError, "sorter index out of range"):
            jt.searchsorted(unsorted, q, sorter=jt.array([0, 1, 2, 4], dtype="int64"))

        # side / right conflicts & invalid side
        b = jt.array([1, 3, 5, 7], dtype="int64")
        with self.assertRaisesRegex(RuntimeError, "side can only be 'left' or 'right'"):
            jt.searchsorted(b, jt.array([1, 3], dtype="int64"), side="middle")
        with self.assertRaisesRegex(RuntimeError, "side and right can't be set to opposites"):
            jt.searchsorted(b, jt.array([1, 3], dtype="int64"), right=True, side="left")

        # Effective dtype guard: bool/complex rejected, bool+int promoted OK
        with self.assertRaises(NotImplementedError):
            jt.searchsorted(jt.array([False, True]), jt.array([False, True]))
        with self.assertRaises(NotImplementedError):
            jt.searchsorted(
                jt.array([1 + 0j, 3 + 0j], dtype="complex64"),
                jt.array([2 + 0j], dtype="complex64"),
            )
        assert jt.searchsorted(
            jt.array([False, True]), jt.array([0, 2], dtype="int64")
        ).numpy().tolist() == [0, 2]

    @jt.flag_scope(use_cuda=0)
    def test_native_contracts_cpu(self):
        self._run_native_contracts()

    @unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
    @jt.flag_scope(use_cuda=1)
    def test_native_contracts_cuda(self):
        self._run_native_contracts()

        

if __name__ == "__main__":
    unittest.main()
