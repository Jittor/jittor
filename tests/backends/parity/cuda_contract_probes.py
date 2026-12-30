"""Numerical probes for CUDA-only registry entries.

Use the registered operator directly. A high-level expression could select
another implementation and leave the declared kernel completely untested.
The CPU leg evaluates a small independent NumPy oracle. Inputs are copied
for each run, including the operations which write through an alias.
"""

import numpy as np


def _probe(name, args, expected, *, output=None):
    def run(jt):
        if not jt.flags.use_cuda:
            return np.array(expected, copy=True)

        def materialize(arg):
            if isinstance(arg, np.ndarray):
                return jt.array(arg.copy()).stop_grad()
            if isinstance(arg, list):
                return [materialize(v) for v in arg]
            return arg

        with jt.no_grad():
            tensors = [materialize(v) for v in args]
            value = getattr(jt.core.ops, name)(*tensors)
            if output is not None:
                value = value[output]
            return _read_device(value)

    return run


def _read_device(value):
    value.sync(device_sync=True, weak_sync=False)
    assert value.location() == "device"
    return value.numpy()


def _softmax(x):
    numerator = np.exp(x - x.max(axis=-1, keepdims=True))
    return numerator / numerator.sum(axis=-1, keepdims=True)


def _elementwise():
    x = np.array([[-2, 1, 3, 0], [2, -1, 0, -3]], dtype=np.float32)
    y = np.array([[2, -3, 0, 1], [4, 2, -1, 3]], dtype=np.float32)
    w = np.array([.5, 1., -.5, 2.], dtype=np.float32)
    p = _softmax(x)
    sigmoid = 1 / (1 + np.exp(-x))
    glu = x[:, :2] * sigmoid[:, 2:]
    centered = x - x.mean(axis=-1, keepdims=True)
    layer = centered / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
    rms = x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)
    cosine = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    # FastUnaryOp::Exp and FastBinaryOp::Atan2 in runtime/cuda_fast_ops.h.
    yield "fast_unary_ext", (x, 0), np.exp(x)
    yield "fast_binary_ext", (x + .5, w, 1), np.arctan2(x + .5, w)
    yield "fast_softmax", (x, -1, False), p
    yield "fast_softmax_bwd", (p, y, -1, False), p * (y - (y * p).sum(1, keepdims=True))
    yield "fast_silu", (x,), x * sigmoid
    yield "fast_glu", (x, 1), glu
    yield "fast_prelu", (x, w), np.where(x > 0, x, x * w)
    yield "fast_layer_norm", (x, 1e-5), layer
    yield "fast_rms_norm", (x, w, 1e-6), rms * w
    yield "fast_dot", (x[0], y[0]), np.dot(x[0], y[0])
    yield "fast_linalg_pair", (x[0], y[0], 0, 0), np.outer(x[0], y[0])
    yield "fast_cosine_sim", (x, y, 1, 1e-8), cosine
    yield "fast_reduce_ext", (x, 0, 0., False), x.var(-1)
    yield "fast_count_nonzero", (x, 1), np.count_nonzero(x, axis=1)
    yield "fast_scan", (x, 1, False), x.cumsum(1)
    # Prefix products include one zero, so division by the input is invalid.
    z = np.array([[2., 0., 3., 4.]], dtype=np.float32)
    yield "fast_cumprod_bwd", (z, np.ones_like(z), 1), np.array([[1., 32., 0., 0.]])
    yield "fast_multi_tensor_l2_norm", ([x, y], False, True), np.sqrt((x * x + y * y).sum())


def _indexing():
    x = np.array([[2, 1, 5, 3], [-2, 1, 3, -4]], dtype=np.float32)
    index = np.array([[0, 2], [3, 1]], dtype=np.int32)
    source = np.array([[6, 7], [8, 9]], dtype=np.float32)
    table_rows = np.array([1, 0, 1], dtype=np.int32)
    sorted_row = np.array([1., 2., 5., 7.], dtype=np.float32)
    mask = x > 1
    scattered = x.copy()
    np.put_along_axis(scattered, index, source, axis=1)
    sliced = x.copy()
    sliced[:, 1::2] = 13.
    yield "fast_cat2", (x, source, 1, False), np.concatenate((x, source), 1)
    yield "fast_cat_n", ([x, source, x], 1), np.concatenate((x, source, x), 1)
    yield "fast_shape", (x, 1, 1, 1), np.roll(x, 1, axis=1)
    yield "fast_repeat", (x, (2, 1)), np.tile(x, (2, 1))
    yield "fast_gather", (x, index, 1, 0), np.take_along_axis(x, index, axis=1)
    yield "fast_scatter", (x, index, source, 1), scattered
    yield "fast_slice_fill", (x, (0, 1), (2, 2), (1, 2), 13.), sliced
    yield "fast_masked_fill", (x, mask, -1.), np.where(mask, -1., x)
    yield "fast_masked_select", (x, mask), x[mask]
    yield "fast_nonzero", (mask,), np.argwhere(mask)
    yield "fast_unique", (x.flatten(),), np.unique(x)
    yield "fast_embedding", (x, table_rows), x[table_rows]
    yield "fast_searchsorted", (sorted_row, x, True), np.searchsorted(sorted_row, x, side="right")


def _losses():
    x = np.array([[.25, 1., -1.], [0., .125, 2.]], dtype=np.float32)
    t = np.array([1, 0], dtype=np.int32)
    log_probs = np.log(_softmax(x))
    delta = np.abs(x - .5)
    smooth = np.where(delta < 1., .5 * delta**2, delta - .5)
    yield "fast_loss", (x, np.full_like(x, .5), 0, 1., 0), smooth
    yield "fast_nll_loss", (log_probs, t, -100, 0), -log_probs[np.arange(2), t]


def _vision():
    image = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4)
    pooled = np.array([[[[1., 2.], [3., 4.]]]], dtype=np.float32)
    kernel = stride = (2, 2)
    pad = (0, 0)
    params = (kernel, stride, pad)
    windows = image.reshape(1, 1, 2, 2, 2, 2)
    expanded = pooled.repeat(2, 2).repeat(2, 3)
    yield "fast_avg_pool", (image, *params, (2, 2), False, 0), windows.mean((3, 5))
    yield "fast_avg_pool_bwd", (pooled, *params, (4, 4), False, 0), expanded / 4
    yield "fast_resize", (pooled, 4, 4, 1), expanded
    yield "fast_resize_bwd", (image, 2, 2, 1, False, False), windows.sum((3, 5))
    yield "fast_pad4d", (image, 1, 2, 2, 1, 0, -2.), np.pad(
        image, [(0, 0), (0, 0), (2, 1), (1, 2)], constant_values=-2.)
    yield "fast_pad4d_bwd", (image, 2, 2, 1, 1, 1, 1, 0), image[:, :, 1:3, 1:3]
    theta = np.array([[[1., 0., .25], [0., 1., -.5]]], dtype=np.float32)
    grid = np.array([[[[-1., -1.], [0., 0.], [1., 1.]]]], dtype=np.float32)
    affine = np.array([[[[-.75, -1.5], [1.25, -1.5]],
                        [[-.75, .5], [1.25, .5]]]], dtype=np.float32)
    yield "fast_affine_grid", (theta, 2, 2, True), affine
    yield "fast_grid_sample", (pooled, grid, 0, 0, True), np.array([[[[1., 2.5, 4.]]]])
    grad = np.ones((1, 1, 1, 3), dtype=np.float32)
    yield "fast_grid_sample_bwd", (pooled, grid, grad, 0, 0, True, False), np.array(
        [[[[1.25, .25], [.25, 1.25]]]])


def _attention():
    def tensor(n, shift):
        values = np.arange(n * 64, dtype=np.float32)
        return np.sin(values / 19. + shift).reshape(1, 1, n, 64)

    q, k, v = tensor(4, 0.), tensor(5, .2), tensor(5, .7)
    expected = _softmax(q @ k.swapaxes(-1, -2) / 8) @ v
    yield "fast_sdpa", (q, k, v), expected
    yield "sdpa_decode", (q[:, :, :1], k, v), expected[:, :, :1]


def _cross_entropy_backward(jt):
    x = np.array([[.25, 1., -1.], [0., .125, 2.]], dtype=np.float32)
    t = np.array([1, 0], dtype=np.int32)
    if not jt.flags.use_cuda:
        return _softmax(x) - np.eye(3, dtype=np.float32)[t]
    with jt.enable_grad():
        logits, targets = jt.array(x).start_grad(), jt.array(t)
        _, saved = jt.core.ops.fast_cross_entropy(logits, targets, True, -100, 0)
        dy = jt.array(np.ones(2, dtype=np.float32))
        return _read_device(jt.core.ops.fast_cross_entropy_bwd(logits, targets, saved, dy, 0))


def _max_pool_backward(jt):
    image = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4)
    dy = np.array([[[[1., 2.], [3., 4.]]]], dtype=np.float32)
    if not jt.flags.use_cuda:
        expected = np.zeros_like(image)
        expected[:, :, 1::2, 1::2] = dy
        return expected
    with jt.no_grad():
        _, indices = jt.core.ops.fast_max_pool(
            jt.array(image), (2, 2), (2, 2), (0, 0), (2, 2), True)
        return _read_device(jt.core.ops.fast_max_pool_bwd(jt.array(dy), indices, image.shape))


def _group_norm(jt, backward):
    x = np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2) / 4
    dy = np.cos(x)
    if not jt.flags.use_cuda:
        rows = x.reshape(2, -1)
        scale = 1 / np.sqrt(rows.var(1, keepdims=True) + 1e-5)
        y = (rows - rows.mean(1, keepdims=True)) * scale
        if not backward:
            return y.reshape(x.shape)
        d = dy.reshape(rows.shape)
        dx = (d - d.mean(1, keepdims=True) - y * (d * y).mean(1, keepdims=True)) * scale
        return dx.reshape(x.shape)
    with jt.enable_grad():
        value = jt.array(x).start_grad()
        y, mean, rstd = jt.core.ops.fast_group_norm([value], 2, 1e-5, False, False, 1., 0.)
        if not backward:
            return _read_device(y)
        args = [jt.array(dy), value, mean, rstd]
        dx, = jt.core.ops.fast_group_norm_bwd(
            args, 2, False, False, 1., 0., 0, True, False, False)
        return _read_device(dx)


def _multiple_outputs():
    # Keep the comparison on the primary output or the selected index.
    x = np.array([[3., 0., -1., 4.], [-2., 5., 1., 2.]], dtype=np.float32)
    t = np.array([1, 0], dtype=np.int32)
    image = x.reshape(1, 1, 2, 4)
    norm = np.array([8.], dtype=np.float32)
    yield "fast_arg_reduce", (x, False, False), x.argmax(1), 1
    yield "fast_order", (x, 2, True, 0), np.sort(x)[:, -1:-3:-1], 0
    yield "fast_cumminmax", (x, 1, False), np.maximum.accumulate(x, axis=1), 0
    yield "fast_multi_tensor_clip_scale", ([x], norm, 4., 1e-6), x * (4. / (8. + 1e-6)), 0
    yield "fast_cross_entropy", (x, t, True, -100, 0), -np.log(_softmax(x)[np.arange(2), t]), 0
    args = (image, (2, 2), (2, 2), (0, 0), (1, 2), True)
    yield "fast_max_pool", args, np.array([[[[5., 4.]]]]), 0


def _build_probes():
    result = {
        "fast_cross_entropy_bwd": _cross_entropy_backward,
        "fast_max_pool_bwd": _max_pool_backward,
        "fast_group_norm": lambda jt: _group_norm(jt, False),
        "fast_group_norm_bwd": lambda jt: _group_norm(jt, True),
    }
    for cases in (_elementwise, _indexing, _losses, _vision, _attention):
        for name, args, expected in cases():
            assert name not in result
            result[name] = _probe(name, args, expected)
    for name, args, expected, output in _multiple_outputs():
        assert name not in result
        result[name] = _probe(name, args, expected, output=output)
    return result


CUDA_PROBES = _build_probes()
