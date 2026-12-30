"""Native scans must respect an explicit stop_grad on their only input."""

import jittor as jt
import numpy as np

from _helpers import common as cu
from _helpers.device_types import instantiate_device_type_tests


class TestCumulativeGrad(cu.JittorTestCase):
    def test_stopped_input(self, device):
        x = jt.array([2., 3., 1.]).stop_grad()
        for scan, expected in (
            (jt.cumprod, [2, 6, 6]),
            (jt.cumsum, [2, 5, 6]),
            (jt.cummax, [2, 3, 3]),
            (jt.cummin, [2, 2, 1]),
        ):
            with self.subTest(scan=scan.__name__):
                result = scan(x, 0)
                if isinstance(result, tuple):
                    result, indices = result
                    self.assertTrue(indices.is_stop_grad())
                self.assertTrue(result.is_stop_grad())
                result.sync()
                self.assertEqual(result.location(), "cpu" if device == "cpu" else "device")
                np.testing.assert_array_equal(result.numpy(), expected)

    def test_cumminmax_latest_tie_nan_signed_zero_grad_and_edge_shapes(self, device):
        w = jt.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype="float32").stop_grad()
        # Ties: [1, 5, 3, 5, 2] -> latest index 3 wins for cummax; [5, 1, 3, 1, 2] -> latest index 3 wins for cummin
        for fn, arr, exp_i, exp_g in (
            (jt.cummax, [1.0, 5.0, 3.0, 5.0, 2.0], [0, 1, 1, 3, 3], [1.0, 5.0, 0.0, 9.0, 0.0]),
            (jt.cummin, [5.0, 1.0, 3.0, 1.0, 2.0], [0, 1, 1, 3, 3], [1.0, 5.0, 0.0, 9.0, 0.0]),
            (jt.cummax, [1.0, float("nan"), 3.0, float("nan"), 2.0], [0, 1, 1, 3, 3], [1.0, 5.0, 0.0, 9.0, 0.0]),
            (jt.cummin, [1.0, float("nan"), 3.0, float("nan"), 2.0], [0, 1, 1, 3, 3], [1.0, 5.0, 0.0, 9.0, 0.0]),
        ):
            for dt in (("float32",) if device == "npu" else ("float32", "float64")):
                x = jt.array(arr, dtype=dt).start_grad()
                vals, idxs = fn(x, dim=0)
                self.assertTrue(idxs.is_stop_grad())
                np.testing.assert_array_equal(idxs.numpy(), exp_i)
                dx = jt.grad((vals * w.cast(dt)).sum(), x)
                np.testing.assert_allclose(dx.numpy(), exp_g, rtol=1e-5, atol=1e-5)

        # Signed zero winning operand signbit
        for arr, exp_sb_max, exp_sb_min in (
            ([-0.0, 0.0, -1.0], [1, 0, 0], [1, 0, 1]),
            ([0.0, -0.0, -1.0], [0, 1, 1], [0, 1, 1]),
        ):
            x = jt.array(arr, dtype="float32")
            vmax, imax = jt.cummax(x, dim=0)
            vmin, imin = jt.cummin(x, dim=0)
            np.testing.assert_array_equal(imax.numpy(), [0, 1, 1])
            np.testing.assert_array_equal(imin.numpy(), [0, 1, 2])
            np.testing.assert_array_equal(np.signbit(vmax.numpy()).astype(np.int64), exp_sb_max)
            np.testing.assert_array_equal(np.signbit(vmin.numpy()).astype(np.int64), exp_sb_min)

        # Exact int64 > 2**53 (no float32 precision loss) and bool latest ties
        big = (1 << 54) + 1
        xi64 = jt.array([big, big + 1, big + 1, big], dtype="int64")
        v64, i64 = jt.cummax(xi64, dim=0)
        self.assertEqual(str(v64.dtype), "int64")
        np.testing.assert_array_equal(v64.numpy(), [big, big + 1, big + 1, big + 1])
        np.testing.assert_array_equal(i64.numpy(), [0, 1, 2, 2])
        xb = jt.array([False, True, False, True], dtype="bool")
        vb_max, ib_max = jt.cummax(xb, dim=0)
        vb_min, ib_min = jt.cummin(xb, dim=0)
        self.assertEqual(str(vb_max.dtype), "bool")
        self.assertEqual(str(vb_min.dtype), "bool")
        np.testing.assert_array_equal(vb_max.numpy(), [False, True, True, True])
        np.testing.assert_array_equal(ib_max.numpy(), [0, 1, 1, 3])
        np.testing.assert_array_equal(vb_min.numpy(), [False, False, False, False])
        np.testing.assert_array_equal(ib_min.numpy(), [0, 0, 2, 2])

        # Scalar (0-D), empty tensors, and invalid dim bounds
        for fn in (jt.cummax, jt.cummin):
            xs = jt.array(3.5, dtype="float32").start_grad()
            for dim in (0, -1):
                vs, is_ = fn(xs, dim=dim)
                self.assertEqual(tuple(vs.shape), ())
                self.assertEqual(tuple(is_.shape), ())
                self.assertTrue(is_.is_stop_grad())
                self.assertEqual(float(vs.item()), 3.5)
                self.assertEqual(int(is_.item()), 0)
                self.assertEqual(float(jt.grad(vs * 2.0, xs).item()), 2.0)
            with self.assertRaises(IndexError):
                fn(xs, dim=1)
            for shape, dim in (((0,), 0), ((2, 0, 3), 1), ((0, 4), 1)):
                xe = jt.zeros(shape, dtype="float32").start_grad()
                ve, ie = fn(xe, dim=dim)
                self.assertEqual(tuple(ve.shape), shape)
                self.assertEqual(tuple(ie.shape), shape)
                self.assertEqual(str(ie.dtype), "int64")
                self.assertTrue(ie.is_stop_grad())
            x2d = jt.zeros((2, 3), dtype="float32")
            # NumPy integer indices are accepted
            vnp0, inp0 = fn(x2d, dim=np.int64(0))
            vnp1, inp1 = fn(x2d, dim=np.int32(-1))
            self.assertEqual(tuple(vnp0.shape), (2, 3))
            self.assertEqual(tuple(inp1.shape), (2, 3))
            for bad_dim in (-3, 2):
                with self.assertRaises(IndexError):
                    fn(x2d, dim=bad_dim)
            for non_int_dim in (0.5, -2.5, "0", True, False):
                with self.assertRaises(TypeError):
                    fn(x2d, dim=non_int_dim)

    def test_cumminmax_narrow_float_long_run_grad(self, device):
        if device == "npu":
            # NPU ACL backward is tested separately in test_acl_scan_op.py.
            return
        with jt.flag_scope(amp_reg=0):
            for dt in ("float16", "bfloat16"):
                for fn, lead in ((jt.cummax, 10.0), (jt.cummin, -10.0)):
                    # Case A: 4096 unit gradients at winner index 0 (no FP16=2048 / BF16=256 saturation)
                    a = np.zeros(4096, dtype=np.float32)
                    a[0] = lead
                    x = jt.array(a).cast(dt).start_grad()
                    vals, idxs = fn(x, dim=0)
                    self.assertEqual(str(vals.dtype), dt)
                    self.assertTrue(idxs.is_stop_grad())
                    dx = jt.grad(vals.float32().sum(), x)
                    self.assertEqual(str(dx.dtype), dt)
                    dx_np = dx.float32().numpy()
                    self.assertEqual(float(dx_np[0]), 4096.0)
                    np.testing.assert_array_equal(dx_np[1:], np.zeros(4095, dtype=np.float32))

                    # Case B: two NaNs separated by 2048 positions -> 2048.0 each
                    b = np.zeros(4096, dtype=np.float32)
                    b[0] = np.nan
                    b[2048] = np.nan
                    xb = jt.array(b).cast(dt).start_grad()
                    vb, ib = fn(xb, dim=0)
                    self.assertEqual(str(vb.dtype), dt)
                    self.assertTrue(ib.is_stop_grad())
                    dxb = jt.grad(vb.float32().sum(), xb).float32().numpy()
                    self.assertEqual(float(dxb[0]), 2048.0)
                    self.assertEqual(float(dxb[2048]), 2048.0)
                    dxb[0] = 0.0
                    dxb[2048] = 0.0
                    np.testing.assert_array_equal(dxb, np.zeros(4096, dtype=np.float32))

                    # Case C: FP16 cancellation [40000, 40000, -40000] -> 40000 (not +inf)
                    if dt == "float16":
                        xc = jt.array(np.array([lead, 0.0, 0.0], dtype=np.float32)).cast(dt).start_grad()
                        vc, ic = fn(xc, dim=0)
                        w = jt.array(np.array([40000.0, 40000.0, -40000.0], dtype=np.float32)).cast(dt).stop_grad()
                        dxc = jt.grad((vc.float32() * w.float32()).sum(), xc).float32().numpy()
                        self.assertEqual(float(dxc[0]), 40000.0)
                        np.testing.assert_array_equal(dxc[1:], np.zeros(2, dtype=np.float32))

                # Signed zero signbit preserved on differentiable FP16/BF16 path
                for arr, exp_sb_max, exp_sb_min in (
                    ([-0.0, 0.0, -1.0], [1, 0, 0], [1, 0, 1]),
                    ([0.0, -0.0, -1.0], [0, 1, 1], [0, 1, 1]),
                ):
                    xz = jt.array(np.array(arr, dtype=np.float32)).cast(dt).start_grad()
                    vmax, imax = jt.cummax(xz, dim=0)
                    vmin, imin = jt.cummin(xz, dim=0)
                    self.assertEqual(str(vmax.dtype), dt)
                    self.assertEqual(str(vmin.dtype), dt)
                    self.assertTrue(imax.is_stop_grad() and imin.is_stop_grad())
                    np.testing.assert_array_equal(np.signbit(vmax.float32().numpy()).astype(np.int64), exp_sb_max)
                    np.testing.assert_array_equal(np.signbit(vmin.float32().numpy()).astype(np.int64), exp_sb_min)


instantiate_device_type_tests(TestCumulativeGrad, globals())
