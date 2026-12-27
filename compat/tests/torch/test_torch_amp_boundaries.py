"""Numerical AMP boundaries measured against independent PyTorch CPU/CUDA.

The large values distinguish bfloat16's exponent range from float16; every
case executes its outputs and gradients on the selected device. Expected
scaler values are from PyTorch 2.11, including CUDA's float-valued finite check
for a double gradient and overflow introduced by unscale itself.
"""

from functools import wraps
import unittest

import numpy as np

import jittor as jt
import torch

from jittor._runtime import forbid_backend_fallbacks
from _helpers import common as cu
from _helpers.device_types import instantiate_device_type_tests


def _region(device):
    return "cpu" if device == "cpu" else "cuda"


def _no_fallbacks(function):
    @wraps(function)
    def run(self, device):
        with forbid_backend_fallbacks():
            try:
                return function(self, device)
            finally:
                jt.sync_all(True)
    return run


def _resident(test, value, device):
    value.sync()
    test.assertEqual(value.location(), "cpu" if device == "cpu" else "device")


def _scaler_case(device, scale, gradient, dtype=torch.float32):
    parameter = torch.nn.Parameter(torch.tensor([1.], dtype=dtype, device=device))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scaler = torch.amp.GradScaler(_region(device), init_scale=scale,
                                  growth_factor=4., growth_interval=1)
    scaler.scale(parameter.sum())
    parameter.grad = torch.tensor([gradient], dtype=dtype, device=device)
    return parameter, optimizer, scaler


class TestAmpBoundaries(cu.JittorTestCase):
    @_no_fallbacks
    def test_all_fp32_matmul_really_uses_bfloat16_in_forward_and_backward(self, device):
        x = torch.nn.Parameter(torch.full((2, 2), 1e5, device=device))
        weight = torch.nn.Parameter(torch.eye(2, device=device))
        optimizer = torch.optim.SGD([x, weight], lr=0.1)
        optimizer.zero_grad()
        with torch.autocast(_region(device), dtype=torch.bfloat16):
            output = x @ weight
        self.assertEqual(str(output.dtype), "torch.bfloat16")
        _resident(self, output, device)
        np.testing.assert_array_equal(output.float().numpy(), np.full((2, 2), 99840.))
        # Backward runs after autocast exited. The op's AMP snapshot must retain
        # the bfloat16 bit, including through its shared high node flag bits.
        output.float().sum().backward()
        for grad in (x.grad, weight.grad):
            self.assertEqual(str(grad.dtype), "torch.float32")
            _resident(self, grad, device)
        np.testing.assert_array_equal(x.grad.numpy(), np.ones((2, 2)))
        np.testing.assert_array_equal(weight.grad.numpy(), np.full((2, 2), 199680.))

    @_no_fallbacks
    def test_fp32_linear_and_convolution_bias_keep_bfloat16(self, device):
        for operation in ("linear", "conv2d", "conv_transpose2d"):
            convolution = operation != "linear"
            with self.subTest(operation=operation):
                shape = (1, 2, 3, 3) if convolution else (2, 2)
                x = torch.nn.Parameter(torch.full(shape, 1e5, device=device))
                weight = torch.eye(2, device=device)
                if convolution:
                    weight = weight.reshape(2, 2, 1, 1)
                weight = torch.nn.Parameter(weight)
                bias = torch.nn.Parameter(torch.zeros(2, device=device))
                optimizer = torch.optim.SGD([x, weight, bias], lr=0.1)
                optimizer.zero_grad()
                fn = getattr(torch.nn.functional, operation)
                with torch.autocast(_region(device), dtype=torch.bfloat16):
                    output = fn(x, weight, bias)
                self.assertEqual(str(output.dtype), "torch.bfloat16")
                _resident(self, output, device)
                np.testing.assert_array_equal(output.float().numpy(), np.full(shape, 99840.))
                output.float().sum().backward()
                for grad in (x.grad, weight.grad, bias.grad):
                    self.assertEqual(str(grad.dtype), "torch.float32")
                    _resident(self, grad, device)
                    self.assertTrue(np.isfinite(grad.numpy()).all())
                np.testing.assert_array_equal(x.grad.numpy(), np.ones(shape))
                count = 9 if convolution else 2
                if convolution:
                    # The portable CPU contraction rounds an intermediate in
                    # bf16: 892928 versus the independent Torch value 897024.
                    np.testing.assert_allclose(weight.grad.numpy(), 897024., rtol=0.01)
                else:
                    np.testing.assert_array_equal(weight.grad.numpy(), np.full((2, 2), 199680.))
                np.testing.assert_array_equal(bias.grad.numpy(), np.full(2, count))

    @_no_fallbacks
    def test_cuda_depthwise_conv2d_autocasts_operands_before_multiplication(self, device):
        if device != "cuda":
            self.skipTest("requires CUDA depthwise dispatch")
        # Both operands round to 1 in BF16. Casting their FP32 product
        # instead would give 1.0078125 even without the bias.
        for channels in (1, 2):
            with self.subTest(channels=channels):
                layer = torch.nn.Conv2d(channels, channels, 1, groups=channels).to(device)
                x = torch.full((1, channels, 2, 2), 1.003, device=device, requires_grad=True)
                with torch.no_grad():
                    layer.weight.fill_(1.003)
                    layer.bias.fill_(0.009)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = layer(x)
                    with torch.autocast("cuda", enabled=False):
                        self.assertEqual(str(layer(x).dtype), "torch.float32")
                    plain = torch.nn.functional.conv2d(x, layer.weight, groups=channels)
                for result, expected in ((y, 1.0078125), (plain, 1.)):
                    self.assertEqual(str(result.dtype), "torch.bfloat16")
                    _resident(self, result, device)
                    np.testing.assert_array_equal(result.float().numpy(), expected)
                y.float().sum().backward()
                for value, original, grad in ((x, 1.003, 1.), (layer.weight, 1.003, 4.),
                                              (layer.bias, 0.009, 4.)):
                    self.assertEqual(str(value.dtype), "torch.float32")
                    self.assertEqual(str(value.grad.dtype), "torch.float32")
                    _resident(self, value.grad, device)
                    np.testing.assert_array_equal(value.numpy(), np.float32(original))
                    np.testing.assert_array_equal(value.grad.numpy(), grad)

    @_no_fallbacks
    def test_cuda_autocast_depthwise_bias_seeds_float_accumulator(self, device):
        if device != "cuda":
            self.skipTest("requires CUDA depthwise dispatch")
        # Half a BF16 ulp at one. The last channel distinguishes a bias
        # seeded accumulator from adding bias after the FP32 reduction.
        delta = 2. ** -8
        filters = np.zeros((3, 1, 3, 3), dtype=np.float32)
        filters[:, 0, 0] = [[1, delta, 0], [1, delta, -1], [2**26, -(2**26), 1]]
        for size in (3, 40):  # spatial and row-reuse kernels
            x = torch.ones((1, 3, size, size), device=device, requires_grad=True)
            w = torch.tensor(filters, device=device, requires_grad=True)
            b = torch.tensor([-1., 0., 1.], device=device, requires_grad=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                plain = torch.nn.functional.conv2d(x, w, groups=3)
                with torch.autocast("cuda", enabled=False):
                    full = torch.nn.functional.conv2d(x, w, b, groups=3)
                y = torch.nn.functional.conv2d(x, w, b, groups=3)
            for result, dtype, expected in (
                    (plain, torch.bfloat16, [1, delta, 1]),
                    (full, torch.float32, [delta, delta, 2]),
                    (y, torch.bfloat16, [delta, delta, 1])):
                self.assertEqual(str(result.dtype), str(dtype))
                _resident(self, result, device)
                reference = np.array(expected)[None, :, None, None]
                np.testing.assert_array_equal(result.float().numpy(), np.broadcast_to(reference, result.shape))
            if size == 3:
                y.float().sum().backward()
                for value, expected in ((x, filters.reshape(x.shape)), (w, np.ones_like(filters)),
                                        (b, np.ones(3))):
                    self.assertEqual(str(value.grad.dtype), "torch.float32")
                    _resident(self, value.grad, device)
                    np.testing.assert_array_equal(value.grad.numpy(), expected)

    @_no_fallbacks
    def test_cuda_depthwise_separate_bias_for_single_channel_and_short_signals(self, device):
        if device != "cuda":
            self.skipTest("requires CUDA depthwise dispatch")
        for channels, width in ((1, 2), (2, 64)):
            x = torch.ones((1, channels, 1, width), device=device)
            w = torch.tensor([[[[1., 2. ** -8]]]] * channels, device=device)
            b = torch.full((channels,), -1., device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = torch.nn.functional.conv2d(x, w, b, groups=channels)
            _resident(self, y, device)
            self.assertEqual(str(y.dtype), "torch.bfloat16")
            np.testing.assert_array_equal(y.float().numpy(), 0.)

    @_no_fallbacks
    def test_bfloat16_request_overrides_a_float16_operand(self, device):
        x = torch.full((2, 2), 1e5, device=device)
        weight = torch.eye(2, dtype=torch.float16, device=device)
        with torch.autocast(_region(device), dtype=torch.bfloat16):
            output = torch.nn.functional.linear(x, weight)
        self.assertEqual(str(output.dtype), "torch.bfloat16")
        _resident(self, output, device)
        np.testing.assert_array_equal(output.float().numpy(), np.full((2, 2), 99840.))

    @_no_fallbacks
    def test_zero_scale_uses_ieee_reciprocal_and_checks_incoming_gradients(self, device):
        parameter, optimizer, scaler = _scaler_case(device, 0., 0.)
        scaler.unscale_(optimizer)
        self.assertTrue(np.isnan(parameter.grad.numpy()).all())
        scaler.step(optimizer)
        scaler.update()
        _resident(self, parameter, device)
        self.assertTrue(np.isnan(parameter.numpy()).all())
        self.assertEqual(scaler.get_scale(), 0.)

    @_no_fallbacks
    def test_backoff_may_go_below_one_and_keeps_nonfinite_gradients(self, device):
        parameter, optimizer, scaler = _scaler_case(device, 0.25, np.inf)
        scaler.step(optimizer)
        scaler.update()
        self.assertEqual(parameter.item(), 1.)
        self.assertIsNotNone(parameter.grad)
        self.assertTrue(np.isinf(parameter.grad.numpy()).all())
        self.assertEqual(scaler.get_scale(), 0.125)

    @_no_fallbacks
    def test_unscale_overflow_does_not_reclassify_a_finite_gradient(self, device):
        parameter, optimizer, scaler = _scaler_case(device, 1e-10, 1e38)
        scaler.step(optimizer)
        scaler.update()
        self.assertTrue(np.isneginf(parameter.numpy()).all())
        self.assertAlmostEqual(scaler.get_scale() / 4.000000053405728e-10, 1.)

    @_no_fallbacks
    def test_float64_check_domain_matches_each_device(self, device):
        parameter, optimizer, scaler = _scaler_case(device, 2., 1e300, torch.float64)
        scaler.unscale_(optimizer)
        np.testing.assert_allclose(parameter.grad.numpy(), [5e299], rtol=1e-14)
        scaler.step(optimizer)
        scaler.update()
        if device == "cuda":
            # PyTorch CUDA's isfinite_ensure_cuda_math takes a float.
            self.assertEqual(parameter.item(), 1.)
            self.assertEqual(scaler.get_scale(), 1.)
        else:
            np.testing.assert_allclose(parameter.numpy(), [-5e298], rtol=3e-8)
            self.assertEqual(scaler.get_scale(), 8.)

    @_no_fallbacks
    def test_growth_preserves_the_old_scale_if_float32_would_overflow(self, device):
        parameter, optimizer, scaler = _scaler_case(device, 1e38, 1.)
        scaler.step(optimizer)
        scaler.update()
        self.assertEqual(scaler.get_scale(), float(np.float32(1e38)))
        self.assertEqual(scaler.state_dict()["_growth_tracker"], 0)
        self.assertEqual(parameter.item(), 1.)

    @_no_fallbacks
    def test_nonfinite_initial_scales_follow_ieee_arithmetic(self, device):
        for initial in (np.inf, -np.inf, np.nan):
            with self.subTest(initial=initial):
                parameter, optimizer, scaler = _scaler_case(device, initial, 1.)
                scaler.step(optimizer)
                scaler.update()
                _resident(self, parameter, device)
                if np.isnan(initial):
                    self.assertTrue(np.isnan(parameter.item()))
                    self.assertTrue(np.isnan(scaler.get_scale()))
                else:
                    self.assertEqual(parameter.item(), 1.)
                    self.assertEqual(scaler.get_scale(), initial)

    @_no_fallbacks
    def test_manual_scale_update_accepts_scalars_and_checks_tensor_shape(self, device):
        parameter, _, scaler = _scaler_case(device, 2., 1.)
        for value in (0., 0.25, np.inf, np.nan):
            scaler.update(new_scale=float(value))
            if np.isnan(value):
                self.assertTrue(np.isnan(scaler.get_scale()))
            else:
                self.assertEqual(scaler.get_scale(), value)
        scaler.update(new_scale=torch.tensor(0.5, device=device))
        self.assertEqual(scaler.get_scale(), 0.5)
        with self.assertRaisesRegex(RuntimeError, "broadcast shape"):
            scaler.update(new_scale=torch.tensor([0.5], device=device))
        self.assertEqual(scaler.get_scale(), 0.5)
        with self.assertRaisesRegex(AssertionError, "1-element tensor"):
            scaler.update(new_scale=torch.tensor([0.5, 1.], device=device))
        with self.assertRaisesRegex(AssertionError, "requires_grad=False"):
            scaler.update(new_scale=torch.tensor(0.5, device=device, requires_grad=True))
        with self.assertRaisesRegex(TypeError, "new_scale"):
            scaler.update(new_scale=1)
        _resident(self, parameter, device)

    @_no_fallbacks
    def test_fp16_gradients_are_rejected_before_mutation(self, device):
        parameter, optimizer, scaler = _scaler_case(device, 2., 1., torch.float16)
        with self.assertRaisesRegex(ValueError, "unscale FP16 gradients"):
            scaler.unscale_(optimizer)
        self.assertEqual(parameter.grad.item(), 1.)

    @_no_fallbacks
    def test_unscale_walks_once_and_validates_before_any_write(self, device):
        p, optimizer, scaler = _scaler_case(device, 4., 8.)
        q = torch.nn.Parameter(torch.ones(2, dtype=torch.float16, device=device))
        q.grad = torch.ones_like(q)
        optimizer.add_param_group({"params": [q]})
        with self.assertRaisesRegex(ValueError, "unscale FP16 gradients"):
            scaler.unscale_(optimizer)
        self.assertEqual(p.grad.item(), 8.)
        q.grad = None
        from unittest.mock import patch
        with patch.object(scaler, "_grads", wraps=scaler._grads) as collect:
            scaler.unscale_(optimizer)
            collect.assert_called_once_with(optimizer)
        self.assertEqual(p.grad.item(), 2.)

    @_no_fallbacks
    def test_cuda_unscale_on_user_stream(self, device):
        if device != "cuda":
            self.skipTest("requires CUDA streams")
        from jittor.amp.grad_scaler import _try_unscale

        def delay():
            return jt.code((1,), "int32", [], cuda_header=r"""
                __global__ void amp_delay(int* out) {
                    const auto start = clock64();
                    unsigned long long elapsed;
                    do { elapsed = clock64() - start; } while (elapsed < 600000000ULL);
                    out[0] = int(elapsed);
                }
            """, cuda_src="amp_delay<<<1, 1, 0, cudaStreamPerThread>>>(out0_p);")

        # Warm the launch, allocation and user stream before starting the delay.
        stream = torch.cuda.Stream()
        ptds = torch.cuda.default_stream()
        delay().sync(device_sync=True)
        with torch.cuda.stream(stream):
            grad = torch.tensor([8., -4., float("inf")], device=device).sync()
            warm = _try_unscale([grad], None, 1., False)
            self.assertIsNotNone(warm)
            self.assertEqual(warm.item(), 1)
            del warm
        stream.synchronize()

        pending = delay().sync(False, False)
        try:
            self.assertFalse(ptds.query(), "PTDS must still be busy before unscale")
            with torch.cuda.stream(stream):
                flag = _try_unscale([grad], None, .25, False)
                self.assertIsNotNone(flag)
                self.assertTrue(flag.is_finished)
            stream.synchronize()
            self.assertFalse(ptds.query(), "eager unscale drained unrelated PTDS work")
            self.assertEqual(flag.item(), 1)
            np.testing.assert_array_equal(grad.numpy(), [2., -1., np.inf])
        finally:
            ptds.synchronize()
        self.assertGreaterEqual(pending.item(), 600000000)

    @_no_fallbacks
    def test_failed_overflow_check_cannot_commit_a_local_step(self, device):
        from unittest.mock import patch
        parameter, optimizer, scaler = _scaler_case(device, 4., 8.)
        with patch.object(scaler, "_synchronize_found_inf", side_effect=RuntimeError("sync failed")):
            with self.assertRaisesRegex(RuntimeError, "sync failed"):
                scaler.step(optimizer)
        with self.assertRaisesRegex(RuntimeError, "synchronization failed"):
            scaler.step(optimizer)
        with self.assertRaisesRegex(RuntimeError, "synchronization failed"):
            scaler.update()
        self.assertEqual(parameter.item(), 1.)
        self.assertEqual(parameter.grad.item(), 2.)

    @_no_fallbacks
    def test_empty_optimizer_does_not_invalidate_a_finite_check(self, device):
        _, first, scaler = _scaler_case(device, 4., 8.)
        q = torch.nn.Parameter(torch.ones(1, device=device))
        second = torch.optim.SGD([q], lr=.1)
        scaler.step(first)
        scaler.unscale_(second)
        with self.assertRaisesRegex(AssertionError, "No inf checks"):
            scaler.step(second)
        scaler.update()
        self.assertEqual(scaler.get_scale(), 16.)

    @_no_fallbacks
    def test_overflow_releases_only_skipped_step_inputs(self, device):
        first, second, other = [torch.nn.Parameter(torch.ones(1, device=device))
                                for _ in range(3)]
        optimizer = torch.optim.SGD([{"params": [first]}, {"params": [second]}],
                                    lr=0.25, momentum=0.5)
        peer = torch.optim.SGD([other], lr=0.25)
        scaler = torch.amp.GradScaler(_region(device), init_scale=8., growth_interval=2)
        scaler.scale((first + second).sum()).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale((first * float("inf") + second * 2. + other).sum()).backward()
        scaler.unscale_(optimizer)
        visible = first.grad
        scaler.unscale_(peer)
        scaler.step(optimizer)
        for group in optimizer.param_groups:
            self.assertIsNone(group.get("grads"))
        self.assertIs(first.grad, visible)
        self.assertEqual(first.grad.item(), float("inf"))
        self.assertEqual(second.grad.item(), 2.)
        for parameter in (first, second):
            self.assertEqual(parameter.item(), 0.75)
            self.assertEqual(optimizer.state[parameter]["momentum_buffer"].item(), 1.)
        scaler.step(peer)
        scaler.update()
        self.assertEqual(other.item(), 0.75)
        self.assertEqual(scaler.get_scale(), 4.)
        self.assertIs(first.grad, visible)

        optimizer.zero_grad(set_to_none=True)
        self.assertIsNone(first.grad)
        self.assertIsNone(second.grad)
        scaler.scale((first + second).sum()).backward()
        scaler.step(optimizer)
        scaler.update()
        for parameter in (first, second):
            self.assertEqual(parameter.grad.item(), 1.)
            self.assertEqual(parameter.item(), 0.375)
            self.assertEqual(optimizer.state[parameter]["momentum_buffer"].item(), 1.5)
        self.assertEqual(scaler.get_scale(), 4.)

    @_no_fallbacks
    def test_adamw_rechecks_retained_inf_after_partial_grad_replacement(self, device):
        p, q = (torch.nn.Parameter(torch.ones(1, device=device)) for _ in range(2))
        optimizer = torch.optim.AdamW([p, q], lr=.125, weight_decay=0., betas=(.5, .5))
        scaler = torch.amp.GradScaler(_region(device), init_scale=8.)
        # Initialize nonzero moments before the two skipped steps.
        scaler.scale((p + q).sum()).backward()
        scaler.step(optimizer)
        scaler.update()
        p.grad = torch.full_like(p, float("inf"))
        for scale in (4., 2.):
            # Only q gets a fresh gradient. AdamW still reads p.grad.
            q.grad = torch.full_like(q, 8.)
            scaler.step(optimizer)
            scaler.update()
            self.assertEqual(scaler.get_scale(), scale)
            self.assertEqual(p.grad.item(), float("inf"))
            self.assertEqual(q.grad.item(), 4. / scale)
            for parameter in (p, q):
                _resident(self, parameter, device)
                self.assertEqual(parameter.item(), .875)
                state = optimizer.state[parameter]
                self.assertEqual(state["step"].item(), 1.)
                self.assertEqual(state["exp_avg"].item(), .5)
                self.assertEqual(state["exp_avg_sq"].item(), .5)

    @_no_fallbacks
    def test_each_optimizer_has_its_own_unscale_and_step_stage(self, device):
        p, first, scaler = _scaler_case(device, 4., 8.)
        q = torch.nn.Parameter(torch.tensor([1.], device=device))
        second = torch.optim.SGD([q], lr=0.1)
        q.grad = torch.tensor([12.], device=device)
        scaler.unscale_(first)
        scaler.unscale_(second)
        scaler.step(first)
        scaler.step(second)
        np.testing.assert_allclose([p.item(), q.item()], [0.8, 0.7], rtol=1e-6)
        with self.assertRaisesRegex(RuntimeError, "step.*already been called"):
            scaler.step(first)
        with self.assertRaisesRegex(RuntimeError, "after step"):
            scaler.unscale_(first)
        scaler.update()
        self.assertEqual(scaler.get_scale(), 16.)

    @_no_fallbacks
    def test_initialization_and_duplicate_unscale_are_checked(self, device):
        parameter = torch.nn.Parameter(torch.tensor([1.], device=device))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        for operation in ("update", "step", "unscale_"):
            with self.subTest(operation=operation):
                scaler = torch.amp.GradScaler(_region(device))
                with self.assertRaisesRegex(AssertionError, "_scale is None"):
                    getattr(scaler, operation)(*(() if operation == "update" else (optimizer,)))
        scaler.scale(parameter.sum())
        with self.assertRaisesRegex(AssertionError, "No inf checks"):
            scaler.update()
        parameter.grad = torch.ones_like(parameter)
        scaler.unscale_(optimizer)
        with self.assertRaisesRegex(RuntimeError, "unscale_.*already been called"):
            scaler.unscale_(optimizer)
        scaler.update(new_scale=0.25)
        self.assertEqual(scaler.get_scale(), 0.25)
        parameter.grad = torch.ones_like(parameter)
        scaler.step(optimizer)


instantiate_device_type_tests(TestAmpBoundaries, globals())


if __name__ == "__main__":
    unittest.main()
