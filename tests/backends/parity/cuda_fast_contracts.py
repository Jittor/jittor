"""Small, deterministic CPU oracles for the CUDA-only fast_* constructors.

Call the registered implementation directly. A public frontend may legitimately
select a generic implementation, which would leave the fast kernel untested.
"""

import numpy as np


def _cases():
    x = np.array([[1, -2, 0, 3], [0, 2, 4, -1]], dtype=np.float32)
    y = np.array([2, -1, 1, 3], dtype=np.float32)
    ix = np.array([[1, 3], [2, 0]], dtype=np.int32)
    labels = np.array([3, 2], dtype=np.int32)
    prob = np.exp(x) / np.exp(x).sum(-1, keepdims=True)
    logp = np.log(prob)
    mean_loss = -logp[np.arange(2), labels].mean()
    grad_loss = (prob - np.eye(4, dtype=x.dtype)[labels]) / len(labels)
    weight = np.array([0.25], dtype=x.dtype)
    masked = x < 0
    gathered = np.take_along_axis(x, ix, axis=1)
    scattered = np.zeros_like(x)
    np.put_along_axis(scattered, ix, gathered, axis=1)
    sliced = x.copy()
    sliced[:, 1::2] = -7
    centered = x - x.mean(-1, keepdims=True)
    norm = np.linalg.norm(x)
    image = np.arange(16, dtype=x.dtype).reshape(1, 1, 4, 4)
    pooled = image[:, :, 1::2, 1::2].copy()
    grad = np.array([[[[1, 2], [3, 4]]]], dtype=x.dtype)
    repeated = grad.repeat(2, axis=2).repeat(2, axis=3)
    maxima_grad = np.zeros_like(image)
    maxima_grad[:, :, 1::2, 1::2] = grad
    grid = np.array([[[[-.5, -.5], [.5, .5]]]], dtype=x.dtype)
    # align_corners=False maps normalized coordinates to half-pixel
    # centers. Nearest mode breaks ties at 0.5 and 2.5 towards even.
    columns, rows = np.rint((grid[0, 0] + 1) * 2 - .5).astype(np.int64).T
    grid_grad = np.zeros_like(image)
    grid_grad[:, :, rows, columns] = [2, -3]
    # Numeric operation selectors follow src/runtime/cuda_fast_ops.h and the
    # individual fast_* declarations. Compare multi-output indices as well.
    return {
        "fast_affine_grid": ((np.eye(2, 3, dtype=x.dtype)[None], 1, 2),
                             np.array([[[[-.5, 0], [.5, 0]]]], dtype=x.dtype)),
        "fast_arg_reduce": ((x,), (x.max(-1), x.argmax(-1))),
        "fast_avg_pool": ((image, (2, 2), (2, 2), (0, 0), (2, 2), True, 0), pooled - 2.5),
        "fast_avg_pool_bwd": ((grad, (2, 2), (2, 2), (0, 0), (4, 4), True, 0), repeated / 4),
        "fast_binary_ext": ((x, y, 1), np.arctan2(x, y)),
        "fast_cat2": ((x, x, 1), np.concatenate((x, x), axis=1)),
        "fast_cat_n": (([x, x, x], 0), np.tile(x, (3, 1))),
        "fast_cosine_sim": ((x, x[::-1].copy(), 1),
                            (x * x[::-1]).sum(-1) / np.prod(np.linalg.norm(x, axis=1))),
        "fast_count_nonzero": ((x, 1), np.count_nonzero(x, axis=1)),
        "fast_cross_entropy": ((x, labels), mean_loss),
        "fast_cross_entropy_bwd": ((x, labels), grad_loss),
        "fast_cumminmax": ((x, 1), (np.maximum.accumulate(x, axis=1),
                                    np.array([[0, 0, 0, 3], [0, 1, 2, 2]]))),
        "fast_cumprod_bwd": ((x, np.ones_like(x), 1),
                             np.array([[-1, 1, -8, 0], [3, 0, 0, 0]], dtype=x.dtype)),
        "fast_dot": ((y, y), np.dot(y, y)),
        "fast_embedding": ((x, np.array([0, 1, 0], dtype=np.int32)), x[[0, 1, 0]]),
        "fast_gather": ((x, ix, 1, 0), gathered),
        "fast_glu": ((x, 1), x[:, :2] / (1 + np.exp(-x[:, 2:]))),
        "fast_grid_sample": ((image, grid, 1), image[:, :, rows, columns][:, :, None, :]),
        "fast_grid_sample_bwd": ((image, grid, np.array([[[[2., -3.]]]], dtype=x.dtype),
                                  1, 0, False, False), grid_grad),
        "fast_layer_norm": ((x,), centered / np.sqrt((centered ** 2).mean(-1, keepdims=True) + 1e-5)),
        "fast_linalg_pair": ((y, y, 0, 0), np.outer(y, y)),
        "fast_loss": ((x, -x, 3), ((2 * x) ** 2).mean()),
        "fast_masked_fill": ((x, masked, -5), np.where(masked, -5, x)),
        "fast_masked_select": ((x, masked), x[masked]),
        "fast_max_pool": ((image, (2, 2), (2, 2), (0, 0), (2, 2), True),
                          (pooled, pooled.astype(np.int64))),
        "fast_max_pool_bwd": ((grad, pooled.astype(np.int64), image.shape), maxima_grad),
        "fast_multi_tensor_clip_scale": (([x, y], np.array([7.], dtype=x.dtype), 3.5, 0.),
                                         (x / 2, y / 2)),
        "fast_multi_tensor_l2_norm": (([x, y],), np.sqrt(norm ** 2 + np.dot(y, y))),
        "fast_nll_loss": ((logp, labels), mean_loss),
        "fast_nonzero": ((x,), np.argwhere(x)),
        "fast_order": ((x, 2, True, 0), (np.sort(-x, axis=-1)[:, :2] * -1, (-x).argsort(-1)[:, :2])),
        "fast_pad4d": ((grad, 1, 1, 1, 1), np.pad(grad, ((0, 0), (0, 0), (1, 1), (1, 1)))),
        "fast_pad4d_bwd": ((image, 2, 2, 1, 1, 1, 1, 0), image[:, :, 1:3, 1:3]),
        "fast_prelu": ((x, weight), np.where(x >= 0, x, x * weight)),
        "fast_reduce_ext": ((x, 0, 0.), x.var(axis=-1)),
        "fast_repeat": ((x, (2, 1)), np.tile(x, (2, 1))),
        "fast_resize": ((grad, 4, 4, 1), repeated),
        "fast_resize_bwd": ((repeated, 2, 2, 1, False, False), grad * 4),
        "fast_rms_norm": ((x, y), x * y / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)),
        "fast_scan": ((x, 1), x.cumsum(axis=1)),
        "fast_scatter": ((np.zeros_like(x), ix, gathered, 1), scattered),
        "fast_searchsorted": ((np.sort(y), x), np.searchsorted(np.sort(y), x)),
        "fast_shape": ((x, 1, 0, 0), x[:, ::-1]),
        "fast_silu": ((x,), x / (1 + np.exp(-x))),
        "fast_slice_fill": ((x, (0, 1), (2, 2), (1, 2), -7), sliced),
        "fast_softmax": ((x,), prob),
        "fast_softmax_bwd": ((prob, x), prob * (x - (x * prob).sum(-1, keepdims=True))),
        "fast_unary_ext": ((x, 5), np.expm1(x)),
        "fast_unique": ((x,), np.unique(x)),
    }


def _probe(name, args, expected):
    def run(jt):
        reference = expected if isinstance(expected, tuple) else (expected,)
        if not jt.flags.use_cuda:
            return reference[0]

        def convert(arg):
            if isinstance(arg, np.ndarray):
                return jt.array(arg.copy(), dtype=arg.dtype.name)
            if isinstance(arg, list):
                return [convert(value) for value in arg]
            return arg

        scope = jt.enable_grad if name == "fast_cross_entropy_bwd" else jt.no_grad
        with scope():
            inputs = tuple(convert(arg) for arg in args)
            if name == "fast_cross_entropy_bwd":
                logits, labels = inputs
                _, saved = jt.ops.fast_cross_entropy(logits.start_grad(), labels)
                inputs += (saved, jt.ones(()))
            out = getattr(jt.ops, name)(*inputs)
            if name == "fast_cross_entropy":
                out = out[0]  # The internal training workspace is tested by the backward.
            values = out if isinstance(out, (tuple, list)) else (out,)
            assert len(values) == len(reference)
            for value in values:
                if not value.is_finished:
                    assert value._producer_op() == name, value._producer_op()
                value.sync()
                assert value.location() == "device"
            for value, target in zip(values[1:], reference[1:]):
                np.testing.assert_array_equal(value.numpy(), target)
            return values[0].numpy()

    return run


PROBES = {name: _probe(name, *case) for name, case in _cases().items()}
