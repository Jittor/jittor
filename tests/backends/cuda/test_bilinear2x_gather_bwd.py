"""Strict CUDA tests for the transpose of 2x bilinear sampling."""

import numpy as np
import pytest

from _helpers.capability import require_accelerator
import jittor as jt


pytestmark = pytest.mark.cuda
DTYPES = ("float32", "float16", "bfloat16")
SHAPES = (
    (1, 1, 1, 1), (1, 3, 1, 7), (2, 4, 7, 1), (1, 2, 2, 2),
    (2, 3, 2, 5), (2, 5, 3, 2), (2, 7, 5, 7), (2, 8, 15, 17),
    (2, 16, 32, 32), (4, 64, 64, 64), (1, 66000, 1, 2),
    (1, 3, 9, 132),  # crosses a block boundary in both vector kernels
)


def _coordinates(size, out, align, tf):
    o = np.arange(out, dtype=np.float64)
    if align:
        x = o * (size - 1) / max(1, out - 1)
    elif tf:
        x = o * size / out
    else:
        x = (o + 0.5) * size / out - 0.5
    x = x.clip(0, size - 1)
    lo = x.astype(np.int64)
    return lo, np.minimum(lo + 1, size - 1), x - lo


def _reference(dy, h, w, align, tf):
    # Scatter from the forward coordinates, independent of the gather stencil.
    result = dy.astype(np.float64)
    for axis, size in ((3, w), (2, h)):
        g = np.moveaxis(result, axis, 0)
        lo, hi, t = _coordinates(size, len(g), align, tf)
        t = t[:, None, None, None]
        dx = np.zeros((size, *g.shape[1:]), dtype=np.float64)
        # Scatter positive weights only. Opposite infinities may legitimately
        # meet, but zero-weight samples must never inject a NaN.
        with np.errstate(invalid="ignore"):
            np.add.at(dx, lo, g * (1 - t))
            active = t[:, 0, 0, 0] != 0
            np.add.at(dx, hi[active], g[active] * t[active])
        result = np.moveaxis(dx, 0, axis)
    return result


def _forward_reference(x, tf, size=None, align=False):
    if size is None:
        size = (2 * x.shape[2], 2 * x.shape[3])
    result = x.astype(np.float64)
    for axis in (2, 3):
        a = np.moveaxis(result, axis, 0)
        lo, hi, t = _coordinates(len(a), size[axis - 2], align, tf)
        out = a[lo].copy()
        active = t != 0
        weight = t[active, None, None, None]
        with np.errstate(invalid="ignore"):
            out[active] = out[active] * (1 - weight) + a[hi[active]] * weight
        result = np.moveaxis(out, 0, axis)
    return result


def _cpu_backward(shape, dy, align, tf):
    with jt.flag_scope(use_cuda=0, amp_reg=0, auto_convert_64_to_32=0):
        x = jt.zeros(shape, dtype="float64").start_grad()
        y = jt.nn.interpolate(x, size=dy.shape[-2:], mode="bilinear",
                              align_corners=align, tf_mode=tf)
        return jt.grad((y * jt.array(dy, dtype="float64")).sum(), x).numpy()


def _device_result(dx, dtype):
    dx.sync()
    assert dx.location() == "device"
    assert str(dx.dtype) == dtype
    return dx.float32().numpy()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("align,tf", [(False, False), (False, True), (True, False), (True, True)])
def test_bilinear_backward(shape, align, tf):
    require_accelerator("cuda")
    n, c, h, w = shape
    # Dyadic values small enough for even BF16 to represent the complete
    # unaligned-corners transpose exactly (including the larger TF end tap).
    dy = np.random.default_rng(62).integers(-3, 4, (n, c, 2 * h, 2 * w)).astype(np.float32) / 4
    expected = _reference(dy, h, w, align, tf)
    cpu = _cpu_backward(shape, dy, align, tf)
    np.testing.assert_allclose(cpu, expected, rtol=1e-10, atol=1e-10)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error",
                       auto_flush_ops=0, amp_reg=0):
        for dtype in DTYPES:
            x = jt.zeros(shape, dtype=dtype).start_grad()
            y = jt.nn.resize(x, (2 * h, 2 * w), "bilinear", align, tf)
            assert y._producer_op() == "fast_resize"
            dx = jt.grad((y * jt.array(dy).cast(dtype)).sum(), x)
            actual = _device_result(dx, dtype)
            if align:
                # Generic scatter still rounds every atomic update.
                tol = {"float32": 5e-5, "float16": 5e-3, "bfloat16": 4e-2}[dtype]
                np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)
                np.testing.assert_allclose(actual, cpu, rtol=tol, atol=tol)
            else:
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(actual, cpu)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tf", [False, True])
@pytest.mark.parametrize("layout", ["dense", "offset", "transpose"])
def test_single_rounding_and_dy_views(dtype, tf, layout):
    require_accelerator("cuda")
    h, w = 5, 36
    shape = (2, 3, 2 * h, 2 * w)
    # Exactly representable inputs, but the weighted sums require FP32.
    values = np.random.default_rng(63).integers(-255, 256, shape).astype(np.float32) / 128
    expected = _reference(values, h, w, False, tf).astype(np.float32)
    if dtype == "float16":
        expected = expected.astype(np.float16).astype(np.float32)
    elif dtype == "bfloat16":
        bits = expected.view(np.uint32)
        bits += 0x7fff + ((bits >> 16) & 1)
        bits &= np.uint32(0xffff0000)

    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error",
                       transpose_storage_view=1), jt.no_grad():
        if layout == "offset":
            # FastResizeBwdOp always allocates dx. Only dy accepts an offset view.
            padded = np.pad(values.ravel(), 1, constant_values=np.nan)
            strides = tuple(s // values.itemsize for s in values.strides)
            dy = jt.array(padded).cast(dtype).sync()._strided_view(shape, strides, 1).sync()
            assert dy._storage_is_contiguous()
            assert dy._storage_offset() == 1
        elif layout == "transpose":
            data = values.swapaxes(2, 3).copy()
            dy = jt.array(data).cast(dtype)._storage_permute((0, 1, 3, 2)).sync()
            assert not dy._storage_is_contiguous()
        else:
            dy = jt.array(values).cast(dtype)
        dx = jt.ops.fast_resize_bwd(dy, h, w, 0, False, tf)
        np.testing.assert_array_equal(_device_result(dx, dtype), expected)


@pytest.mark.parametrize("tf", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_bilinear_double_backward(dtype, tf):
    require_accelerator("cuda")
    h, w = 3, 8
    rng = np.random.default_rng(64)
    direction = rng.integers(-3, 4, (1, 2, h, w)).astype(np.float32)
    # Differentiating the VJP with respect to dy applies forward resize.
    expected = _forward_reference(direction, tf)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error", amp_reg=0):
        x = jt.ones(direction.shape, dtype=dtype).start_grad()
        dy = jt.ones(expected.shape, dtype=dtype).start_grad()
        y = jt.nn.interpolate(x, size=expected.shape[-2:], mode="bilinear", tf_mode=tf)
        dx = jt.grad((y * dy).sum(), x, retain_graph=True)
        ddy = jt.grad((dx * jt.array(direction).cast(dtype)).sum(), dy)
        np.testing.assert_array_equal(_device_result(ddy, dtype), expected)


@pytest.mark.parametrize("out", [(6, 9), (7, 8)])
def test_only_one_doubled_axis_keeps_generic_backward(out):
    require_accelerator("cuda")
    dy = np.random.default_rng(65).normal(size=(2, 3, *out)).astype(np.float32)
    expected = _reference(dy, 3, 4, False, False)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error"):
        dx = jt.ops.fast_resize_bwd(jt.array(dy), 3, 4, 0, False, False)
        np.testing.assert_allclose(_device_result(dx, "float32"), expected, rtol=3e-6, atol=3e-6)


@pytest.mark.parametrize("tf", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("w", [1, 4])  # singleton reproducer and vector loads
def test_scale_before_row_sum(dtype, tf, w):
    require_accelerator("cuda")
    dy = np.zeros((1, 1, 4, 2 * w), np.float32)
    dy[0, 0, 1, :] = 2.0**127
    expected = _reference(dy, 2, w, False, tf)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error"):
        dx = jt.ops.fast_resize_bwd(jt.array(dy).cast(dtype), 2, w, 0, False, tf)
        actual = _device_result(dx, dtype)
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("tf", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("w", [1, 4])
def test_overflow_before_cancellation(dtype, tf, w):
    require_accelerator("cuda")
    dy = np.zeros((1, 1, 4, 2 * w), np.float32)
    dy[:, :, 2, :] = -(2.0**127)
    dy[:, :, 3, :] = 2.0**127
    expected = _reference(dy, 2, w, False, tf)
    np.testing.assert_array_equal(expected[:, :, 1, :], 0.0 if tf else 2.0**126)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error"):
        dx = jt.ops.fast_resize_bwd(jt.array(dy).cast(dtype), 2, w, 0, False, tf)
        np.testing.assert_array_equal(_device_result(dx, dtype), expected)


@pytest.mark.parametrize("tf", [False, True])
@pytest.mark.parametrize("width,probe", [(2049, 4094), (3073, 5461)])
@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("other_out", [1, 2])  # generic scatter vs gather
def test_wide_axis_adjoint(width, probe, tf, vertical, other_out):
    require_accelerator("cuda")
    # The old float32 multiply/divide perturbs the impulse at these indices.
    x = np.zeros((1, 2, 1, width), np.float32)
    x[0, 0, 0, probe // 2] = 1
    x[0, 1, 0] = np.arange(width) % 7 - 3
    dy = np.zeros((1, 2, other_out, 2 * width), np.float32)
    dy[0, 0, 0, probe] = 1
    dy[0, 1, -1] = np.arange(2 * width) % 5 - 2
    if vertical:
        x, dy = x.swapaxes(2, 3).copy(), dy.swapaxes(2, 3).copy()
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error"):
        y = jt.nn.resize(jt.array(x), dy.shape[-2:], "bilinear", False, tf)
        dx = jt.ops.fast_resize_bwd(jt.array(dy), *x.shape[-2:], 0, False, tf)
        out = _device_result(y, "float32")
        grad = _device_result(dx, "float32")
    if other_out == 2:
        np.testing.assert_array_equal(out, _forward_reference(x, tf))
    np.testing.assert_array_equal((out.astype(np.float64) * dy).sum((2, 3)),
                                  (x.astype(np.float64) * grad).sum((2, 3)))


def _nonfinite_inputs(h, w):
    # Separate channels isolate the affected support, including corners,
    # TF integer coordinates, and pairs with overlapping opposite infinities.
    data = np.ones((1, 12, h, w), np.float32)
    for k, (i, j) in enumerate(((0, 0), (h // 2, w // 2), (h - 1, w - 1))):
        data[0, 4 * k:4 * k + 4, i, j] = (np.nan, np.inf, -np.inf, np.inf)
        data[0, 4 * k + 3, i, j - 1 if j else 1] = -np.inf
    return data


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tf", [False, True])
@pytest.mark.parametrize("w", [5, 8])
def test_sparse_nonfinite_support(dtype, tf, w):
    require_accelerator("cuda")
    h = 4
    x = _nonfinite_inputs(h, w)
    dy = _nonfinite_inputs(2 * h, 2 * w)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error"):
        y = jt.nn.resize(jt.array(x).cast(dtype), dy.shape[-2:], "bilinear", False, tf)
        dx = jt.ops.fast_resize_bwd(jt.array(dy).cast(dtype), h, w, 0, False, tf)
        np.testing.assert_array_equal(_device_result(y, dtype), _forward_reference(x, tf))
        np.testing.assert_array_equal(_device_result(dx, dtype), _reference(dy, h, w, False, tf))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("out,align,tf", [
    ((8, 8), False, False), ((8, 8), False, True),   # height doubled
    ((4, 12), False, False), ((4, 12), False, True), # width doubled
])
def test_generic_sparse_nonfinite_support(dtype, out, align, tf):
    require_accelerator("cuda")
    # Dyadic coordinates also keep the generic atomic scatter exact in BF16.
    h, w = 4, 6
    x, dy = _nonfinite_inputs(h, w), _nonfinite_inputs(*out)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error"):
        y = jt.nn.resize(jt.array(x).cast(dtype), out, "bilinear", align, tf)
        dx = jt.ops.fast_resize_bwd(jt.array(dy).cast(dtype), h, w, 0, align, tf)
        np.testing.assert_array_equal(_device_result(y, dtype), _forward_reference(x, tf, out, align))
        np.testing.assert_array_equal(_device_result(dx, dtype), _reference(dy, h, w, align, tf))


@pytest.mark.parametrize("shape", [(0, 2, 3, 4), (1, 0, 3, 4), (1, 2, 0, 4), (1, 2, 3, 0)])
def test_empty_gradient(shape):
    require_accelerator("cuda")
    n, c, h, w = shape
    # Public resize rejects empty spatial dimensions. Exercise the native op.
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error"):
        dy = jt.empty((n, c, 2 * h, 2 * w))
        dx = jt.ops.fast_resize_bwd(dy, h, w, 0, False, False).sync()
        assert tuple(dx.shape) == shape and dx.numel() == 0


@pytest.mark.parametrize("h,w", [(65535 * 32 + 1, 1), (1, 65535 * 32 + 1)])
def test_spatial_grid_stride(h, w):
    require_accelerator("cuda")
    # W=1 gives by=32. Odd W forces the scalar path with bx=32 for wide rows.
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error"):
        dy = jt.ones((1, 1, 2 * h, 2 * w))
        dx = jt.ops.fast_resize_bwd(dy, h, w, 0, False, False)
        np.testing.assert_array_equal(_device_result(dx, "float32"), 4.0)


@pytest.mark.parametrize("out_w", [1, 2])  # generic scatter and specialized gather
def test_tall_resize_forward_backward_and_double_backward(out_w):
    require_accelerator("cuda")
    h = 262145  # ceil(2*h/8) exceeds the CUDA grid.y limit.
    shape = (1, 1, h, 1)
    out = (2 * h, out_w)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error", amp_reg=0):
        x = jt.ones(shape).start_grad()
        dy = jt.ones((1, 1, *out)).start_grad()
        y = jt.nn.resize(x, out, "bilinear", False, False)
        dx = jt.grad((y * dy).sum(), x, retain_graph=True)
        ddy = jt.grad((dx * 3.0).sum(), dy)
        np.testing.assert_array_equal(_device_result(y, "float32"), 1.0)
        np.testing.assert_array_equal(_device_result(dx, "float32"), 2.0 * out_w)
        np.testing.assert_array_equal(_device_result(ddy, "float32"), 3.0)


@pytest.mark.parametrize("mode", [1, 2])  # nearest and nearest-exact
@pytest.mark.parametrize("w", [1, 4])     # generic and vectorizable 2x nearest
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_tall_nearest_grid_stride(mode, w, dtype):
    require_accelerator("cuda")
    h = 262145  # ceil(2*h/8) exceeds CUDA grid.y limit.
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error", amp_reg=0):
        x = jt.ones((1, 1, h, w), dtype=dtype)
        y = jt.ops.fast_resize(x, 2 * h, 2 * w, mode, False, False)
        dx = jt.ops.fast_resize_bwd(jt.ones((1, 1, 2 * h, 2 * w), dtype=dtype), h, w, mode, False, False)
        np.testing.assert_array_equal(_device_result(y, dtype), 1.0)
        np.testing.assert_array_equal(_device_result(dx, dtype), 4.0)
