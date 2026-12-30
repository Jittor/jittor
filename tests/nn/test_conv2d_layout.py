"""Storage order must survive both derivatives of a 2-D convolution."""
import numpy as np

import jittor as jt
from jittor._runtime.backend_libraries import get_library_ops

from _helpers.capability import require_library
from _helpers.common import JittorTestCase
from _helpers.device_types import instantiate_device_type_tests


def _reference(x, w, dy):
    # Stride (2, 1), padding (1, 0), dilation (1, 2). Small integers give an
    # exact result even when the two libraries reduce in a different order.
    dx, dw, y = map(np.zeros_like, (x, w, dy))
    for row, col in np.ndindex(dy.shape[2:]):
        grad = dy[:, :, row, col]
        for kh, kw in np.ndindex(w.shape[2:]):
            h, v = 2 * row - 1 + kh, col + 2 * kw
            if 0 <= h < x.shape[2]:
                dx[:, :, h, v] += grad @ w[:, :, kh, kw]
                dw[:, :, kh, kw] += grad.T @ x[:, :, h, v]
                y[:, :, row, col] += x[:, :, h, v] @ w[:, :, kh, kw].T
    return dx, dw, y


def _ordered(value, logical, physical):
    order = [logical.index(axis) for axis in physical]
    return np.ascontiguousarray(value.transpose(order))


class TestConv2dLayout(JittorTestCase):
    def test_bad_formats_reject_each_entry_and_leave_runtime_usable(self, device):
        library = "mkl" if device == "cpu" else "cudnn"
        require_library(library)
        ops = get_library_ops(library)
        x = jt.ones((1, 4, 6, 7))
        w = jt.ones((6, 4, 3, 2))
        dy = jt.ones((1, 6, 4, 6))
        calls = (("", (x, w)), ("_backward_x", (w, dy, 6, 7)),
                 ("_backward_w", (x, dy, 3, 2)))
        message = "invalid layout" if device == "cpu" else "Not a valid format"
        for suffix, args in calls:
            conv = getattr(ops, library + "_conv" + suffix)
            for formats in (("abc", "oihw", "abcd"), ("abcd", "oihh", "abcd"),
                            ("abcd", "oihw", "abcz")):
                with self.subTest(op=suffix, formats=formats):
                    with self.assertRaisesRegex(RuntimeError, message):
                        conv(*args, 1, 1, 0, 0, 1, 1, 1, *formats).sync()
                    self.assertEqual(float((x * 2).sum().item()), 336.0)

    def test_transpose_backward_reads_logical_kernel_axes(self, device):
        library = "mkl" if device == "cpu" else "cudnn"
        require_library(library)
        ops = get_library_ops(library)
        transpose = ops.mkl_conv_backward_x if device == "cpu" else ops.cudnn_conv_backward_x
        rng = np.random.RandomState(931)
        x = rng.randint(-2, 3, (2, 4, 6, 7)).astype(np.float32)
        w = rng.randint(-2, 3, (6, 4, 3, 2)).astype(np.float32)
        dy = rng.randint(-2, 3, (2, 6, 3, 5)).astype(np.float32)
        dx, dw, y = _reference(x, w, dy)
        # A 3x2 kernel with 4 input and 6 output channels exposes both a
        # channel read as a spatial extent and a swapped height and width.
        layouts = [("abcd", "oihw", "abcd"), ("acdb", "ohwi", "acdb")]
        if device == "cpu":
            layouts.append(("acdb", "hwio", "abcd"))
        for xf, wf, yf in layouts:
            with self.subTest(xformat=xf, wformat=wf, yformat=yf):
                seed = jt.array(_ordered(x, "abcd", xf)).stop_grad()
                kernel = jt.array(_ordered(w, "oihw", wf)).start_grad()
                value = jt.array(_ordered(dy, "abcd", yf)).start_grad()
                out = transpose(kernel, value, 6, 7, 2, 1, 1, 0, 1, 2, 1, xf, wf, yf)
                dk, dv = jt.grad((out * seed).sum(), [kernel, value])
                jt.sync([out, dk, dv], True, False)
                np.testing.assert_array_equal(out.numpy(), _ordered(dx, "abcd", xf))
                np.testing.assert_array_equal(dk.numpy(), _ordered(dw, "oihw", wf))
                np.testing.assert_array_equal(dv.numpy(), _ordered(y, "abcd", yf))

    def test_cudnn_rejects_unsupported_filter_layouts_while_onednn_computes_iohw(self, device):
        library = "mkl" if device == "cpu" else "cudnn"
        require_library(library)
        ops = get_library_ops(library)
        if device == "cuda":
            x = jt.ones((1, 2, 4, 4))
            w = jt.ones((2, 3, 1, 1))
            dy = jt.ones((1, 3, 4, 4))
            for wf in ("hwio", "iohw"):
                with self.subTest(wformat=wf):
                    with self.assertRaisesRegex(RuntimeError, "Not a valid format"):
                        ops.cudnn_conv(x, w, 1, 1, 0, 0, 1, 1, 1, "abcd", wf, "abcd").sync()
                    with self.assertRaisesRegex(RuntimeError, "Not a valid format"):
                        ops.cudnn_conv_backward_x(w, dy, 4, 4, 1, 1, 0, 0, 1, 1, 1, "abcd", wf, "abcd").sync()
                    with self.assertRaisesRegex(RuntimeError, "Not a valid format"):
                        ops.cudnn_conv_backward_w(x, dy, 1, 1, 1, 1, 0, 0, 1, 1, 1, "abcd", wf, "abcd").sync()
        else:
            # oneDNN preserves broader filter permutations including exact iohw arithmetic
            w_iohw = np.arange(1, 7, dtype=np.float32).reshape(2, 3, 1, 1)
            dy = np.array([[[[1.0]], [[0.0]], [[0.0]]]], dtype=np.float32)
            dx = ops.mkl_conv_backward_x(
                jt.array(w_iohw), jt.array(dy), 1, 1, 1, 1, 0, 0, 1, 1, 1, "abcd", "iohw", "abcd"
            )
            dx.sync(True, False)
            np.testing.assert_array_equal(dx.numpy().reshape(-1), np.array([1.0, 4.0], dtype=np.float32))

    def test_undersized_input_for_kernel_is_rejected_before_division(self, device):
        library = "mkl" if device == "cpu" else "cudnn"
        require_library(library)
        ops = get_library_ops(library)
        conv = ops.mkl_conv if device == "cpu" else ops.cudnn_conv
        x = jt.ones((1, 2, 2, 2))
        w = jt.ones((3, 2, 3, 3))
        with self.assertRaises(RuntimeError):
            conv(x, w, 2, 2, 0, 0, 1, 1, 1, "abcd", "oihw", "abcd").sync()


instantiate_device_type_tests(TestConv2dLayout, globals(), only_for=("cpu", "cuda"))
