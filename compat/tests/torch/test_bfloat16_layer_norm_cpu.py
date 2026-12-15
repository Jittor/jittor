"""CPU non-mixed BF16 LayerNorm statistics and affine gradient boundaries."""
import importlib
from unittest.mock import patch

import numpy as np
import torch
import jittor as jt
from jittor._runtime import forbid_backend_fallbacks
from _helpers.device_types import instantiate_device_type_tests


_X = [[0., 1., 2., 3.], [1.25, 1.5, 1.75, 2.]]
_DY = [[.125, -.25, .5, -1.], [-.375, .75, -1.5, 3.]]
_OUTPUT = [[-.796875, -.197265625, .294921875, 3.1875]] * 2
_DX = [[-.318359375, -.1337890625, 1.2265625, -.76953125],
       [3.828125, 1.609375, -14.6875, 9.25]]


def _snapshot(value):
    value.sync()
    assert value.location() == "cpu"
    return value.detach().float().numpy()


class TestBFloat16LayerNormCpu:
    def test_saved_statistics_and_bfloat16_affine_partials(self, device):
        # Golden observations use independent binary Torch 2.11 CPU, four
        # threads, two rows. Unrounded FP32 statistics or wide affine partials
        # give different input/weight gradients on these exact BF16 inputs.
        with forbid_backend_fallbacks():
            for shape in ((2, 4), (2, 2, 2)):
                x = torch.tensor(_X, dtype=torch.bfloat16).reshape(shape).requires_grad_()
                weight = torch.tensor([.5, 1., 1.5, 2.], dtype=torch.bfloat16).reshape(shape[1:]).requires_grad_()
                bias = torch.tensor([-.125, .25, -.375, .5], dtype=torch.bfloat16).reshape(shape[1:]).requires_grad_()
                dy = torch.tensor(_DY, dtype=torch.bfloat16).reshape(shape)
                output = torch.nn.functional.layer_norm(x, shape[1:], weight, bias)
                dx, dw, db = torch.autograd.grad((output.float() * dy.float()).sum(),
                                                (x, weight, bias), create_graph=True)
                for value in (output, dx, dw, db):
                    assert value.dtype == torch.bfloat16
                np.testing.assert_array_equal(_snapshot(output).reshape(2, 4), _OUTPUT)
                np.testing.assert_array_equal(_snapshot(dx).reshape(2, 4), _DX)
                np.testing.assert_array_equal(_snapshot(dw).reshape(4), [.3359375, -.224609375, -.44921875, 2.6875])
                np.testing.assert_array_equal(_snapshot(db).reshape(4), [-.25, .5, -1., 2.])
                seed = torch.tensor([[1., -2., .5, 3.], [-.5, 1.5, -2., .25]], dtype=torch.bfloat16).reshape(shape)
                second = torch.autograd.grad((dx.float() * seed.float()).sum(), weight)[0]
                assert second.dtype == torch.bfloat16
                # The CPU BF16 second derivative retains a one-ULP rounding
                # difference, within the existing ecosystem gradient budget.
                np.testing.assert_allclose(_snapshot(second).reshape(4),
                                           [.859375, 4.875, 9.125, 5.71875], rtol=.01, atol=0)

    def test_no_affine_and_mixed_parameters_keep_their_domains(self, device):
        owner = importlib.import_module("jittor.nn.functional.normalization")
        with forbid_backend_fallbacks():
            x = torch.tensor(_X, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.tensor(_DY, dtype=torch.bfloat16)
            out = torch.nn.functional.layer_norm(x, (4,))
            dx = torch.autograd.grad((out.float() * dy.float()).sum(), x)[0]
            np.testing.assert_array_equal(_snapshot(out), [[-1.34375, -.447265625, .447265625, 1.34375]] * 2)
            np.testing.assert_array_equal(_snapshot(dx), [[-.1005859375, -.201171875, .703125, -.40234375],
                                                        [1.2109375, 2.421875, -8.4375, 4.84375]])
            weight = torch.tensor([.5, 1., 1.5, 2.], dtype=torch.float32, requires_grad=True)
            bias = torch.tensor([-.125, .25, -.375, .5], dtype=torch.float32, requires_grad=True)
            with patch.object(owner, "_ln_function_cls", wraps=owner._ln_function_cls) as selected:
                out = torch.nn.functional.layer_norm(x, (4,), weight, bias)
                gradients = torch.autograd.grad((out.float() * dy.float()).sum(), (x, weight, bias))
            assert selected.call_count == 1
            assert selected.call_args.kwargs.get("cpu_bf16_mixed") is True
            assert out.dtype == gradients[0].dtype == torch.bfloat16
            assert gradients[1].dtype == gradients[2].dtype == torch.float32
            np.testing.assert_array_equal(_snapshot(out), _OUTPUT)
            np.testing.assert_array_equal(_snapshot(gradients[0]), _DX)

    def test_mixed_affine_partials_follow_cpu_threads(self, device):
        # Independent native Torch 2.13 CPU/OpenMP observations. Seven rows
        # exercise ceil-divided chunks; the four-thread result merges BF16
        # partials in FP32 and is deliberately not representable in BF16.
        expected = {
            1: [-.08837890625, -.703125, -.392578125, -.404296875],
            4: [-.08935546875, -.703125, -.3935546875, -.3984375],
        }
        indices = np.arange(28).reshape(7, 4)
        values = ((indices * indices + 3 * indices) % 37 - 18).astype(np.float32) / 8
        incoming = ((indices * 7) % 19 - 9).astype(np.float32) / 16
        seed = ((indices * 5) % 13 - 6).astype(np.float32) / 8
        previous = torch.get_num_threads()
        try:
            with forbid_backend_fallbacks():
                for threads in (1, 4):
                    torch.set_num_threads(threads)
                    for shape in ((7, 4), (7, 2, 2)):
                        for with_bias in (False, True):
                            x = torch.tensor(values, dtype=torch.bfloat16).reshape(shape).requires_grad_()
                            weight = torch.tensor([.5, 1., 1.5, 2.], dtype=torch.float32).reshape(shape[1:]).requires_grad_()
                            bias = torch.tensor(np.linspace(-.125, .5, 4, dtype=np.float32)).reshape(shape[1:]).requires_grad_() if with_bias else None
                            dy = torch.tensor(incoming, dtype=torch.bfloat16).reshape(shape)
                            with torch.autocast("cpu", dtype=torch.bfloat16):
                                out = torch.nn.functional.layer_norm(x, shape[1:], weight, bias)
                            targets = (x, weight, bias) if with_bias else (x, weight)
                            gradients = torch.autograd.grad((out.float() * dy.float()).sum(), targets, create_graph=True)
                            assert out.dtype == gradients[0].dtype == torch.bfloat16
                            assert gradients[1].dtype == torch.float32
                            np.testing.assert_array_equal(_snapshot(gradients[1]).reshape(4), expected[threads])
                            if with_bias:
                                assert gradients[2].dtype == torch.float32
                                np.testing.assert_array_equal(_snapshot(gradients[2]).reshape(4), [.75, .25, -.25, -.75])
                            v = torch.tensor(seed, dtype=torch.bfloat16).reshape(shape)
                            second = torch.autograd.grad((gradients[0].float() * v.float()).sum(), weight)[0]
                            assert second.dtype == torch.float32
                            # Retain the established LN higher-derivative budget.
                            np.testing.assert_allclose(_snapshot(second).reshape(4),
                                                       [-1.4765625, -.28125, 1.109375, .25390625], rtol=.01, atol=0)
        finally:
            torch.set_num_threads(previous)

    def test_mixed_affine_small_batch_vector_tail_and_empty(self, device):
        # Native 2.13 goldens: M < four threads and N is not a SIMD width.
        expected = {1: [1.015625, 0.6484375, -0.2001953125, -0.33984375, 0.83984375, -1.140625, -0.0301513671875, -0.035888671875, -0.6640625, -0.39453125, 0.62109375, 0.439453125, 0.26953125, -0.337890625, -0.2451171875, -0.828125, 0.0595703125], 4: [1.02197265625, 0.6513671875, -0.201171875, -0.33905029296875, 0.83984375, -1.14013671875, -0.0301513671875, -0.03564453125, -0.66259765625, -0.394775390625, 0.62060546875, 0.438934326171875, 0.267578125, -0.33966064453125, -0.24517822265625, -0.8280029296875, 0.05859375]}
        previous = torch.get_num_threads()
        try:
            with forbid_backend_fallbacks():
                for threads in (1, 4):
                    torch.set_num_threads(threads)
                    for rows in (0, 3):
                        i = np.arange(rows * 17).reshape(rows, 17)
                        x = torch.tensor(((i * i + 3 * i) % 37 - 18) / 8, dtype=torch.bfloat16, requires_grad=True)
                        dy = torch.tensor(((i * 7) % 19 - 9) / 16, dtype=torch.bfloat16)
                        weight = torch.tensor(np.linspace(.5, 2, 17, dtype=np.float32), requires_grad=True)
                        bias = torch.zeros(17, dtype=torch.float32, requires_grad=True)
                        out = torch.nn.functional.layer_norm(x, (17,), weight, bias)
                        dx, dw, db = torch.autograd.grad((out.float() * dy.float()).sum(), (x, weight, bias))
                        assert tuple(dx.shape) == (rows, 17)
                        np.testing.assert_array_equal(_snapshot(dw), expected[threads] if rows else np.zeros(17))
                        if not rows:
                            np.testing.assert_array_equal(_snapshot(db), np.zeros(17))
        finally:
            torch.set_num_threads(previous)

    def test_zero_normalized_dimensions_keep_shapes_and_gradient_domains(self, device):
        # Native Torch 2.13 accepts zero normalized dimensions, including
        # nonempty outer dimensions. Both affine gradients are empty FP32.
        with forbid_backend_fallbacks():
            for shape, normalized in (((2, 0), (0,)), ((0, 0), (0,)),
                                      ((2, 3, 0), (3, 0))):
                for affine in (False, True):
                    x = torch.empty(shape, dtype=torch.bfloat16, requires_grad=True)
                    weight = torch.empty(normalized, dtype=torch.float32, requires_grad=True) if affine else None
                    bias = torch.empty(normalized, dtype=torch.float32, requires_grad=True) if affine else None
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        out = torch.nn.functional.layer_norm(x, normalized, weight, bias)
                    targets = (x, weight, bias) if affine else (x,)
                    gradients = torch.autograd.grad(out.float().sum(), targets)
                    assert tuple(out.shape) == shape and out.dtype == torch.bfloat16
                    for gradient, target in zip(gradients, targets):
                        assert tuple(gradient.shape) == tuple(target.shape)
                        assert gradient.dtype == target.dtype
                        assert _snapshot(gradient).size == 0

    def test_mixed_affine_reduction_remains_differentiable(self, device):
        i = np.arange(28).reshape(7, 4)
        values = ((i * i + 3 * i) % 37 - 18).astype(np.float32) / 8
        incoming = ((i * 7) % 19 - 9).astype(np.float32) / 16
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(4)
            with forbid_backend_fallbacks():
                x = torch.tensor(values, dtype=torch.bfloat16, requires_grad=True)
                dy = torch.tensor(incoming, dtype=torch.bfloat16, requires_grad=True)
                weight = torch.tensor([.5, 1., 1.5, 2.], requires_grad=True)
                bias = torch.zeros(4, requires_grad=True)
                out = torch.nn.functional.layer_norm(x, (4,), weight, bias)
                dw, db = torch.autograd.grad((out.float() * dy.float()).sum(), (weight, bias), create_graph=True)
                seed = torch.tensor([1., -.5, .25, 2.])
                dwdx, dwdg = torch.autograd.grad((dw * seed).sum(), (x, dy), retain_graph=True)
                dbdg = torch.autograd.grad((db * seed).sum(), dy)[0]
                np.testing.assert_allclose(_snapshot(dwdx), [[-0.50390625, 0.345703125, 0.53125, -0.37109375], [-0.0654296875, 0.0189208984375, -0.01531982421875, 0.061279296875], [0.58984375, -0.2099609375, 0.087890625, -0.466796875], [0.083984375, -0.11474609375, -0.07568359375, 0.1064453125], [2.3125, -1.640625, -0.1162109375, -0.546875], [-0.034912109375, -0.03564453125, 0.03662109375, 0.03369140625], [0.13671875, -0.46484375, -0.1240234375, 0.451171875]], rtol=.01, atol=0)
                np.testing.assert_allclose(_snapshot(dwdg), [[-1.1796875, 0.294921875, 0.07373046875, 2.953125], [0.671875, 0.75, -0.07080078125, 2.21875], [-0.41796875, -0.7734375, 0.0184326171875, -2.40625], [1.4609375, -0.158203125, -0.142578125, -2.40625], [-0.333984375, 0.5, -0.08349609375, 3.34375], [-0.341796875, -0.197265625, 0.333984375, -2.78125], [-0.69140625, -0.51953125, -0.31640625, 1.84375]], rtol=.01, atol=0)
                np.testing.assert_array_equal(_snapshot(dbdg), [[1., -.5, .25, 2.]] * 7)
        finally:
            torch.set_num_threads(previous)

    def test_mixed_bias_rounds_partials_before_fp32_merge(self, device):
        previous = torch.get_num_threads()
        try:
            with forbid_backend_fallbacks():
                for threads, expected in ((1, [1., 2., -1., -2.]),
                                          (4, [1.01953125, 2.0390625, -1.01953125, -2.0390625])):
                    torch.set_num_threads(threads)
                    x = torch.tensor([[0., 1., 2., 3.]] * 7, dtype=torch.bfloat16)
                    weight = torch.ones(4, dtype=torch.float32)
                    bias = torch.zeros(4, dtype=torch.float32, requires_grad=True)
                    dy = torch.tensor([[1., 2., -1., -2.]] + [[.00390625, .0078125, -.00390625, -.0078125]] * 6,
                                      dtype=torch.bfloat16)
                    out = torch.nn.functional.layer_norm(x, (4,), weight, bias)
                    db = torch.autograd.grad((out.float() * dy.float()).sum(), bias)[0]
                    np.testing.assert_array_equal(_snapshot(db), expected)
        finally:
            torch.set_num_threads(previous)

    def test_mixed_saved_holders_and_versions(self, device):
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with forbid_backend_fallbacks():
                x = torch.tensor(_X, dtype=torch.bfloat16, requires_grad=True)
                weight = torch.tensor([.5, 1., 1.5, 2.], requires_grad=True)
                bias = torch.zeros(4, requires_grad=True)
                xholder, wholder = (jt.ops.reshape(v, v.shape) for v in (x, weight))
                out = torch.nn.functional.layer_norm(xholder, (4,), wholder, bias)
                out.sync()
                xholder.swap(torch.full(x.shape, 7., dtype=torch.bfloat16))
                wholder.swap(torch.full(weight.shape, 7., dtype=torch.float32))
                dy = torch.tensor(_DY, dtype=torch.bfloat16)
                dx, dw = torch.autograd.grad((out.float() * dy.float()).sum(), (x, weight))
                np.testing.assert_array_equal(_snapshot(dx), _DX)
                np.testing.assert_array_equal(_snapshot(dw), [.3359375, -.2236328125, -.447265625, 2.6875])
                for changed in ('input', 'weight'):
                    x = torch.tensor(_X, dtype=torch.bfloat16, requires_grad=True)
                    weight = torch.ones(4, dtype=torch.float32, requires_grad=True)
                    out = torch.nn.functional.layer_norm(x, (4,), weight, bias)
                    out.sync()
                    with torch.no_grad():
                        target = x if changed == 'input' else weight
                        target.copy_(torch.full_like(target, 3.))
                    with self.assertRaisesRegex(RuntimeError, "inplace|in-place|version"):
                        torch.autograd.grad(out.sum(), x)
        finally:
            torch.set_num_threads(previous)

    def test_backward_keeps_values_when_callers_rebind_input_holders(self, device):
        with forbid_backend_fallbacks():
            x = torch.tensor(_X, dtype=torch.bfloat16, requires_grad=True)
            weight = torch.tensor([.5, 1., 1.5, 2.], dtype=torch.bfloat16, requires_grad=True)
            bias = torch.tensor([-.125, .25, -.375, .5], dtype=torch.bfloat16, requires_grad=True)
            xholder, wholder = (jt.ops.reshape(v, v.shape) for v in (x, weight))
            output = torch.nn.functional.layer_norm(xholder, (4,), wholder, bias)
            output.sync()
            # swap rebinds a holder. assign is an in-place tensor operation
            # under Torch's policy and correctly invalidates saved versions.
            xholder.swap(torch.full(x.shape, 7., dtype=torch.bfloat16))
            wholder.swap(torch.full(weight.shape, 7., dtype=torch.bfloat16))
            dy = torch.tensor(_DY, dtype=torch.bfloat16)
            dx, dw, db = torch.autograd.grad((output.float() * dy.float()).sum(), (x, weight, bias))
            np.testing.assert_array_equal(_snapshot(dx), _DX)
            np.testing.assert_array_equal(_snapshot(dw), [.3359375, -.224609375, -.44921875, 2.6875])
            np.testing.assert_array_equal(_snapshot(db), [-.25, .5, -1., 2.])

    def test_inplace_writes_still_invalidate_saved_layer_norm_inputs(self, device):
        with forbid_backend_fallbacks():
            for name in ('input', 'weight'):
                for method in ('assign', 'copy_'):
                    with self.subTest(name=name, method=method):
                        x = torch.tensor(_X, dtype=torch.bfloat16, requires_grad=True)
                        weight = torch.ones(4, dtype=torch.bfloat16, requires_grad=True)
                        xholder, wholder = (jt.ops.reshape(v, v.shape) for v in (x, weight))
                        output = torch.nn.functional.layer_norm(xholder, (4,), wholder)
                        output.sync()
                        target = xholder if name == 'input' else wholder
                        with torch.no_grad():
                            getattr(target, method)(torch.full(target.shape, 7., dtype=torch.bfloat16))
                        with self.assertRaisesRegex(RuntimeError, 'modified by an inplace operation'):
                            torch.autograd.grad(output.float().sum(), (x, weight))


instantiate_device_type_tests(TestBFloat16LayerNormCpu, globals(), only_for=("cpu",))
