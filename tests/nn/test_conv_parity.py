# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""``nn.Conv2d`` and ``nn.functional.conv2d`` are one implementation.

They used to be two independent transcriptions of the same reindex, and they
had already drifted:

* the module set ``compile_options = {"G": G, "C": C}`` on *both* operands of
  the grouped path, the functional set ``{"G": G}`` on one of them -- so the
  same layer produced two different fused-op keys depending on how it was
  called;
* the module raised for a non-4-D input, a wrong channel count and a
  non-positive output size; the functional validated nothing and failed later
  with an empty ``AssertionError`` or "not enough values to unpack";
* the module took a CUDA depthwise kernel that the functional did not.

And ``Conv._conv_forward`` -- torch's documented hook, which mmdet's
``NormedConv2d`` calls -- went to the *functional*, so calling a layer and
calling its own ``_conv_forward`` did different things.

``execute`` now goes through ``_conv_forward`` into ``jt.nn.conv2d``.
"""

from _helpers import capability as _test_capability

import unittest

import numpy as np

import jittor as jt


_NUMPY_PAD_MODES = {"zeros": "constant", "reflect": "reflect",
                    "replicate": "edge", "circular": "wrap"}


def _numpy_conv(x, weight, bias, pads, mode, dilation, groups):
    """Stride-1 N-D convolution of ``x`` padded by ``pads`` [(before, after)]."""
    x = np.pad(x.astype(np.float64), [(0, 0), (0, 0)] + list(pads),
               mode=_NUMPY_PAD_MODES[mode])
    rank = x.ndim - 2
    kernel = weight.shape[2:]
    out_shape = [x.shape[2 + i] - dilation[i] * (kernel[i] - 1) for i in range(rank)]
    out = np.zeros((x.shape[0], weight.shape[0], *out_shape))
    in_group, out_group = x.shape[1] // groups, weight.shape[0] // groups
    for g in range(groups):
        for offset in np.ndindex(*kernel):
            window = tuple(slice(offset[i] * dilation[i], offset[i] * dilation[i] + out_shape[i])
                           for i in range(rank))
            patch = x[(slice(None), slice(g * in_group, (g + 1) * in_group)) + window]
            taps = weight[(slice(g * out_group, (g + 1) * out_group), slice(None)) + offset]
            out[:, g * out_group:(g + 1) * out_group] += np.einsum("nc...,oc->no...", patch, taps)
    return out + bias.reshape((1, -1) + (1,) * rank)


def _same_pads(kernel, dilation):
    """torch's split: total d*(k-1), the odd element after."""
    return [(d * (k - 1) // 2, d * (k - 1) - d * (k - 1) // 2)
            for k, d in zip(kernel, dilation)]


class _ConvParity:
    """Plain mixin; the CPU and CUDA classes below pick ``use_cuda``."""

    use_cuda = 0

    def setUp(self):
        self.rng = np.random.default_rng(20260903)

    def test_integer_like_convolution_geometry(self):
        for rank in (1, 2, 3):
            with self.subTest(rank=rank), jt.flag_scope(use_cuda=self.use_cuda), jt.no_grad():
                tail = (1,) * (rank - 1)
                x = jt.array(np.arange(9, dtype=np.float32)).reshape((1, 1, 9) + tail)
                weight = jt.ones((1, 1, 3) + tail)
                geometry = dict(
                    stride=(np.int64(2),) + tail,
                    padding=(np.int64(1),) + (0,) * (rank - 1),
                    dilation=(np.int64(1),) + tail,
                    groups=np.int64(1),
                )
                result = getattr(jt.nn, f"conv{rank}d")(x, weight, **geometry)
                result.sync()
                self.assertEqual(result.location(), "device" if self.use_cuda else "cpu")
                np.testing.assert_array_equal(result.numpy().reshape(-1), [1, 6, 12, 18, 15])

    def test_conv1d_spatial_sequences_match_numpy(self):
        # Even kernels with dilation must retain asymmetric 'same' padding.
        x = self.rng.standard_normal((2, 2, 11)).astype("float32")
        for sequence in (tuple, list):
            for padding in (sequence([2]), "same"):
                with self.subTest(sequence=sequence, padding=padding):
                    with jt.flag_scope(use_cuda=self.use_cuda):
                        layer = jt.nn.Conv1d(2, 3, sequence([4]), stride=sequence([1]),
                                             padding=padding, dilation=sequence([3]))
                        actual = layer(jt.array(x)).numpy()
                        weight, bias = layer.weight.numpy(), layer.bias.numpy()
                    pads = _same_pads((4,), (3,)) if padding == "same" else [(2, 2)]
                    expected = _numpy_conv(x, weight, bias, pads, "zeros", (3,), 1)
                    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)

    def test_conv1d_rejects_non_singleton_spatial_sequences(self):
        for name in ("kernel_size", "stride", "padding", "dilation"):
            for value in ([], [1, 2], (), (1, 2)):
                options = dict(kernel_size=3, stride=1, padding=0, dilation=1)
                options[name] = value
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, "one-element sequence"):
                        jt.nn.Conv1d(2, 3, **options)

    def _layer_and_input(self, in_channels, out_channels, groups, **kwargs):
        with jt.flag_scope(use_cuda=self.use_cuda):
            layer = jt.nn.Conv2d(in_channels, out_channels, 3, groups=groups,
                                 **kwargs)
        x = self.rng.standard_normal((2, in_channels, 9, 10)).astype("float32")
        return layer, x

    def _assert_module_matches_functional(self, layer, x):
        with jt.flag_scope(use_cuda=self.use_cuda):
            seed = jt.array(self.rng.standard_normal(
                tuple(layer(jt.array(x)).shape)).astype("float32"))

            xa = jt.array(x)
            ya = layer(xa)
            ga = jt.grad((ya * seed).sum(), [xa, layer.weight])

            xb = jt.array(x)
            yb = jt.nn.conv2d(xb, layer.weight, layer.bias, layer.stride,
                              layer.padding, layer.dilation, layer.groups)
            gb = jt.grad((yb * seed).sum(), [xb, layer.weight])

            xc = jt.array(x)
            yc = layer._conv_forward(xc, layer.weight, layer.bias)

            values = [v.numpy() for v in
                      (ya, yb, yc, ga[0], ga[1], gb[0], gb[1])]
        ya, yb, yc, gxa, gwa, gxb, gwb = values
        # Same graph -> bit-equal forward. A second transcription with
        # different compile options would not be, even where a tolerance would
        # let it through.
        np.testing.assert_array_equal(ya, yb)
        np.testing.assert_array_equal(ya, yc)
        if self.use_cuda:
            # CUDA gradients are not bit-reproducible call to call: cuDNN
            # picks its backward algorithm at runtime and the depthwise
            # backward accumulates with atomicAdd. Repeating the *identical*
            # call already differs in the last bit
            # (TestCudaGradientReproducibility below pins that), so
            # bit-equality here would be flaky regardless of whether the two
            # spellings share an implementation.
            np.testing.assert_allclose(gxa, gxb, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(gwa, gwb, rtol=1e-5, atol=1e-5)
        else:
            np.testing.assert_array_equal(gxa, gxb)
            np.testing.assert_array_equal(gwa, gwb)

    def test_plain_convolution(self):
        layer, x = self._layer_and_input(4, 6, 1, padding=1)
        self._assert_module_matches_functional(layer, x)

    def test_grouped_convolution(self):
        """The path whose compile options differed between the two copies."""
        layer, x = self._layer_and_input(6, 9, 3, padding=1, stride=2)
        self._assert_module_matches_functional(layer, x)

    def test_depthwise_convolution(self):
        layer, x = self._layer_and_input(4, 4, 4, padding=1)
        self._assert_module_matches_functional(layer, x)

    def test_dilated_and_strided(self):
        layer, x = self._layer_and_input(3, 5, 1, padding=2, stride=2,
                                         dilation=2, bias=False)
        self._assert_module_matches_functional(layer, x)

    def test_unbatched_convolution_matches_singleton_batch(self):
        layer, batched = self._layer_and_input(4, 6, 1)
        sample = batched[0]
        self._assert_module_matches_functional(layer, sample)
        with jt.flag_scope(use_cuda=self.use_cuda):
            actual = layer(jt.array(sample))
            reference = layer(jt.array(batched[:1]))
            self.assertEqual(tuple(actual.shape), (6, 7, 8))
            np.testing.assert_array_equal(actual.numpy(), reference.numpy()[0])

    def test_convolution_rejects_invalid_ranks_and_unbatched_channels(self):
        layer, _ = self._layer_and_input(4, 6, 1)
        with jt.flag_scope(use_cuda=self.use_cuda):
            for shape, reason in (
                ((9, 10), "3-D or 4-D input"),
                ((2, 1, 4, 9, 10), "3-D or 4-D input"),
                ((5, 9, 10), "4 channels"),
            ):
                with self.subTest(shape=shape):
                    x = jt.array(self.rng.standard_normal(shape).astype("float32"))
                    with self.assertRaisesRegex(ValueError, reason):
                        jt.nn.conv2d(x, layer.weight)
                    with self.assertRaisesRegex(ValueError, reason):
                        layer(x)

    def test_functional_validates_what_the_module_used_to_validate_alone(self):
        weight = jt.array(self.rng.standard_normal((6, 4, 3, 3)).astype("float32"))
        with jt.flag_scope(use_cuda=self.use_cuda):
            with self.assertRaises(ValueError) as ctx:
                jt.nn.conv2d(jt.array(self.rng.standard_normal(
                    (4, 9, 10)).astype("float32")), weight)
            self.assertIn("4-D input", str(ctx.exception))

            with self.assertRaises(ValueError) as ctx:
                jt.nn.conv2d(jt.array(self.rng.standard_normal(
                    (2, 5, 9, 10)).astype("float32")), weight)
            self.assertIn("4 channels", str(ctx.exception))

            with self.assertRaises(ValueError) as ctx:
                jt.nn.conv2d(jt.array(self.rng.standard_normal(
                    (2, 4, 2, 2)).astype("float32")), weight)
            self.assertIn("non-positive", str(ctx.exception))

    def test_module_raises_the_same_way_as_the_functional(self):
        layer, _ = self._layer_and_input(4, 6, 1)
        with jt.flag_scope(use_cuda=self.use_cuda):
            for bad, needle in (
                ((4, 9, 10), "4-D input"),
                ((2, 5, 9, 10), "4 channels"),
                ((2, 4, 2, 2), "non-positive"),
            ):
                with self.subTest(shape=bad):
                    with self.assertRaises(ValueError) as ctx:
                        layer(jt.array(
                            self.rng.standard_normal(bad).astype("float32")))
                    self.assertIn(needle, str(ctx.exception))


    def test_padding_modes_and_same_padding_match_explicit_padding(self):
        """torch's ``padding_mode`` and ``'same'``/``'valid'`` for 1-, 2- and 3-D.

        ``padding_mode`` used to be ignored with a warning (zero padding), and
        a string padding failed. ``'same'`` with an even kernel or dilation > 1
        pads asymmetrically: total ``d*(k-1)``, the odd element after.
        """
        layers = {1: jt.nn.Conv1d, 2: jt.nn.Conv2d, 3: jt.nn.Conv3d}
        functionals = {1: jt.nn.conv1d, 2: jt.nn.conv2d, 3: jt.nn.conv3d}
        spatial = {1: (11,), 2: (9, 10), 3: (6, 7, 5)}
        cases = ((3, 1, 1, "reflect"), (3, 1, 2, "replicate"), (3, 2, 2, "circular"),
                 (3, 1, "same", "zeros"), (4, 1, "same", "zeros"), (3, 2, "same", "zeros"),
                 (4, 3, "same", "zeros"), (2, 2, "same", "zeros"), (4, 1, "same", "reflect"),
                 (3, 2, "same", "replicate"), (4, 2, "same", "circular"),
                 (3, 1, "valid", "zeros"))
        with jt.flag_scope(use_cuda=self.use_cuda):
            for rank, (kernel, dilation, padding, mode) in (
                    (rank, case) for rank in (1, 2, 3) for case in cases):
                with self.subTest(rank=rank, kernel=kernel, dilation=dilation,
                                  padding=padding, mode=mode):
                    layer = layers[rank](4, 6, kernel, padding=padding, dilation=dilation,
                                         groups=2, padding_mode=mode)
                    self.assertEqual(layer.padding_mode, mode)
                    x = self.rng.standard_normal((2, 4) + spatial[rank]).astype("float32")
                    weight = self.rng.standard_normal(
                        (6, 2) + (kernel,) * rank).astype("float32")
                    bias = self.rng.standard_normal(6).astype("float32")
                    layer.weight.assign(jt.array(weight))
                    layer.bias.assign(jt.array(bias))
                    if padding == "same":
                        pads = _same_pads((kernel,) * rank, (dilation,) * rank)
                    elif padding == "valid":
                        pads = [(0, 0)] * rank
                    else:
                        pads = [(padding, padding)] * rank
                    expected = _numpy_conv(x, weight, bias, pads, mode,
                                           (dilation,) * rank, 2)
                    got = layer(jt.array(x)).numpy()
                    self.assertEqual(got.shape, expected.shape)
                    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
                    if mode == "zeros":
                        got = functionals[rank](jt.array(x), jt.array(weight), jt.array(bias),
                                                padding=padding, dilation=dilation,
                                                groups=2).numpy()
                        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_padding_option_errors(self):
        with jt.flag_scope(use_cuda=self.use_cuda):
            for layer in (jt.nn.Conv1d, jt.nn.Conv2d, jt.nn.Conv3d):
                with self.subTest(layer=layer.__name__):
                    with self.assertRaisesRegex(ValueError, "padding_mode must be one of"):
                        layer(2, 2, 3, padding_mode="bogus")
                    with self.assertRaisesRegex(ValueError, "strided convolutions"):
                        layer(2, 2, 3, stride=2, padding="same")
                    with self.assertRaisesRegex(ValueError, "Invalid padding string"):
                        layer(2, 2, 3, padding="full")
            x = jt.array(self.rng.standard_normal((1, 2, 6, 6)).astype("float32"))
            weight = jt.array(self.rng.standard_normal((2, 2, 3, 3)).astype("float32"))
            with self.assertRaisesRegex(RuntimeError, "strided convolutions"):
                jt.nn.conv2d(x, weight, stride=2, padding="same")
            with self.assertRaisesRegex(RuntimeError, "Invalid padding string"):
                jt.nn.conv2d(x, weight, padding="full")

    def test_padding_mode_set_after_construction_is_honoured(self):
        """As in torch, ``padding_mode`` is read per call (seamless tiling sets it)."""
        with jt.flag_scope(use_cuda=self.use_cuda):
            layer = jt.nn.Conv2d(2, 3, 3, padding=1)
            x = self.rng.standard_normal((1, 2, 5, 6)).astype("float32")
            weight = layer.weight.numpy()
            bias = layer.bias.numpy()
            layer.padding_mode = "circular"
            np.testing.assert_allclose(
                layer(jt.array(x)).numpy(),
                _numpy_conv(x, weight, bias, [(1, 1), (1, 1)], "circular", (1, 1), 1),
                rtol=1e-4, atol=1e-4)


class TestConvParityCPU(_ConvParity, unittest.TestCase):
    use_cuda = 0


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "no CUDA")
class TestConvParityCUDA(_ConvParity, unittest.TestCase):
    use_cuda = 1


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "no CUDA")
class TestCudaGradientReproducibility(unittest.TestCase):
    """Why the parity test above compares CUDA gradients with a tolerance.

    The depthwise CUDA backward accumulates the weight gradient with atomicAdd,
    so repeating the *identical* call does not give bit-identical gradients.
    ``nn.Conv2d`` has always taken that kernel; what changed is that
    ``nn.functional.conv2d`` takes it too, which is the point of the merge --
    one implementation means one set of properties, including this one. torch
    classifies its own depthwise conv backward as non-deterministic in exactly
    the same way.

    The plain and grouped paths do reproduce bit for bit, so this is specific
    and measured rather than assumed. If the depthwise kernel is ever made
    deterministic, this test fails and the parity assertions above should
    tighten back to ``assert_array_equal``.
    """

    def _repeat_grads(self, in_ch, out_ch, groups, **kwargs):
        rng = np.random.default_rng(11)
        x = rng.standard_normal((2, in_ch, 9, 10)).astype("float32")
        w = rng.standard_normal((out_ch, in_ch // groups, 3, 3)).astype("float32")
        runs = []
        with jt.flag_scope(use_cuda=1, float32_cudnn_precision="highest"):
            seed = None
            for _ in range(5):
                xv, wv = jt.array(x), jt.array(w)
                y = jt.nn.conv2d(xv, wv, None, 1, 1, 1, groups, **kwargs)
                if seed is None:
                    seed = jt.array(
                        rng.standard_normal(tuple(y.shape)).astype("float32"))
                runs.append([g.numpy()
                             for g in jt.grad((y * seed).sum(), [xv, wv])])
        return runs

    @staticmethod
    def _bitwise_stable(runs):
        return all(np.array_equal(first, other)
                   for run in runs[1:]
                   for first, other in zip(runs[0], run))

    def test_depthwise_backward_is_not_bit_reproducible(self):
        runs = self._repeat_grads(4, 4, 4)
        self.assertFalse(
            self._bitwise_stable(runs),
            "the depthwise CUDA backward became bit-reproducible; tighten "
            "_assert_module_matches_functional back to assert_array_equal")
        for run in runs[1:]:
            for first, other in zip(runs[0], run):
                np.testing.assert_allclose(first, other, rtol=1e-5, atol=1e-5)

    def test_the_generic_paths_do_reproduce_bit_for_bit(self):
        """So the tolerance above is about one kernel, not about CUDA at large."""
        for in_ch, out_ch, groups in ((4, 6, 1), (6, 9, 3)):
            with self.subTest(groups=groups):
                self.assertTrue(
                    self._bitwise_stable(
                        self._repeat_grads(in_ch, out_ch, groups)))
        # the same depthwise geometry, with the fast path off
        self.assertTrue(
            self._bitwise_stable(
                self._repeat_grads(4, 4, 4, _depthwise_fast_path=False)))

    def test_depthwise_backward_dispatch_respects_the_fast_path_switch(self):
        from unittest.mock import patch
        from jittor.nn.modules import depthwise

        with patch.object(depthwise, "depthwise_backward",
                          wraps=depthwise.depthwise_backward) as backward:
            fast = self._repeat_grads(4, 4, 4)
            self.assertEqual(backward.call_count, 5)
            backward.reset_mock()
            generic = self._repeat_grads(4, 4, 4, _depthwise_fast_path=False)
            backward.assert_not_called()
        for dx, dw in fast + generic:
            self.assertEqual(dx.shape, (2, 4, 9, 10))
            self.assertEqual(dw.shape, (4, 1, 3, 3))
            for grad in (dx, dw):
                self.assertEqual(grad.dtype, np.float32)
                self.assertTrue(np.isfinite(grad).all())

    def test_depthwise_kernel_agrees_with_the_generic_path(self):
        fast = self._repeat_grads(4, 4, 4)[0]
        generic = self._repeat_grads(4, 4, 4, _depthwise_fast_path=False)[0]
        for a, b in zip(fast, generic):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "no CUDA")
class TestDepthwiseSelectionIsPerCall(unittest.TestCase):
    """The fast path is chosen when the layer runs, not when it is built.

    ``Conv.__init__`` used to build a ``DepthwiseConv`` only if
    ``jt.flags.use_cuda`` was already on, so a model constructed before the
    flag was set silently never took it -- and the two orders gave different
    (both correct, differently rounded) numbers.
    """

    def test_layer_built_on_cpu_still_takes_the_cuda_kernel(self):
        rng = np.random.default_rng(7)
        with jt.flag_scope(use_cuda=0):
            layer = jt.nn.Conv2d(4, 4, 3, groups=4, padding=1)
        x = rng.standard_normal((2, 4, 9, 10)).astype("float32")
        with jt.flag_scope(use_cuda=1):
            fast = layer(jt.array(x)).numpy()
            generic = jt.nn.conv2d(
                jt.array(x), layer.weight, layer.bias, layer.stride,
                layer.padding, layer.dilation, layer.groups,
                _depthwise_fast_path=False).numpy()
        np.testing.assert_allclose(fast, generic, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
