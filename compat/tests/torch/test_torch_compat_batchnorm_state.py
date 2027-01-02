"""BatchNorm's public Torch counter stays scalar, int64 and persistent."""

import io
import os
import unittest

import numpy as np
import pytest
import torch
import jittor as jt


@pytest.mark.cuda
@pytest.mark.parametrize('shape', [(8, 4, 7, 9), (4, 32, 16, 16)])
@pytest.mark.parametrize('frozen', [False, True])
@pytest.mark.parametrize('captured', [False, True])
@jt.flag_scope(backend_fallback='error')
def test_training_statistics_without_autograd_keep_local_running_updates(shape, frozen, captured):
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    rng = np.random.RandomState(41)
    layer = torch.nn.BatchNorm2d(shape[1], momentum=.2).cuda()
    weight = rng.uniform(.5, 1.5, shape[1]).astype('float32')
    bias = rng.uniform(-.3, .3, shape[1]).astype('float32')
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(weight, device='cuda'))
        layer.bias.copy_(torch.tensor(bias, device='cuda'))
    for parameter in layer.parameters():
        parameter.requires_grad_(not frozen)
    runner = torch.compile(layer, mode='reduce-overhead', dynamic=False) if captured else layer
    mean = np.zeros(shape[1], 'float64')
    variance = np.ones(shape[1], 'float64')
    observations, references = [], []
    for index in range(8):
        data = (rng.randn(*shape)+index*.3).astype('float32')
        x = torch.tensor(data, device='cuda')
        # Both a frozen backbone in grad mode and an explicit no_grad call
        # still normalize with batch statistics and update the live buffers.
        with torch.set_grad_enabled(frozen and not captured):
            out = runner(x)
        assert not out.requires_grad and out.device.type == 'cuda'
        reference = data.astype('float64')
        average = reference.mean((0, 2, 3))
        biased = reference.var((0, 2, 3))
        count = shape[0]*shape[2]*shape[3]
        mean = .8*mean+.2*average
        variance = .8*variance+.2*biased*count/(count-1)
        axes = (1, shape[1], 1, 1)
        expected = ((reference-average.reshape(axes))/np.sqrt(biased.reshape(axes)+layer.eps)
                    * weight.reshape(axes)+bias.reshape(axes))
        observations.append(tuple(value.detach().clone() for value in (
            out, layer.running_mean, layer.running_var)))
        references.append((expected, mean.copy(), variance.copy()))
    for observed, expected in zip(observations, references):
        for index, (value, reference) in enumerate(zip(observed, expected)):
            np.testing.assert_allclose(value.cpu().numpy(), reference,
                                       atol=2e-5 if index == 0 else 2e-6, rtol=2e-5)
    assert layer.num_batches_tracked.item() == 8
    if captured:
        replay = runner.__dict__['_training_replay']
        try:
            assert replay.stats['graph'] >= 2, replay._graph_refused
        finally:
            replay.invalidate()


class BatchNormState(unittest.TestCase):
    def devices(self):
        for device in os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(","):
            self.assertIn(device, ("cpu", "cuda"))
            if device == "cuda":
                self.assertTrue(torch.cuda.is_available(), "selected CUDA must actually execute")
            yield device

    def assert_counter(self, model, value, device):
        counter = model.num_batches_tracked
        self.assertEqual(tuple(counter.shape), ())
        self.assertEqual(counter.dtype, torch.int64)
        self.assertEqual(counter.detach().cpu().numpy().shape, ())
        self.assertEqual(counter.item(), value)
        self.assertEqual(counter.device.type, device)
        self.assertFalse(counter.requires_grad)
        self.assertIn("num_batches_tracked", dict(model.named_buffers()))
        self.assertNotIn("num_batches_tracked", dict(model.named_parameters()))
        self.assertIn("num_batches_tracked", model.state_dict())

    def test_counter_updates_and_checkpoint_roundtrip_on_actual_device(self):
        shapes = (
            ("BatchNorm1d", (2, 3)),
            ("BatchNorm2d", (2, 3, 4, 4)),
            ("BatchNorm3d", (2, 3, 2, 2, 2)),
        )
        for device in self.devices():
            for layer, shape in shapes:
                with self.subTest(device=device, layer=layer):
                    model = getattr(torch.nn, layer)(3).to(device)
                    self.assert_counter(model, 0, device)
                    for step in range(3):
                        values = np.random.RandomState(step).randn(*shape).astype("float32")
                        output = model(torch.from_numpy(values).to(device))
                        self.assertEqual(output.device.type, device)
                        self.assert_counter(model, step + 1, device)
                    model.eval()
                    model(torch.from_numpy(values).to(device))
                    self.assert_counter(model, 3, device)
                    checkpoint = io.BytesIO()
                    torch.save(model.state_dict(), checkpoint)
                    checkpoint.seek(0)
                    restored = getattr(torch.nn, layer)(3).to(device)
                    restored.load_state_dict(
                        torch.load(checkpoint, weights_only=False), strict=True
                    )
                    self.assert_counter(restored, 3, device)
                    restored.train()
                    restored(torch.from_numpy(values).to(device))
                    self.assert_counter(restored, 4, device)
                    restored.to(dtype=torch.float64)
                    self.assert_counter(restored, 4, device)

    def test_counter_is_none_when_running_statistics_are_disabled(self):
        for device in self.devices():
            model = torch.nn.BatchNorm2d(3, track_running_stats=False).to(device)
            self.assertIsNone(model.num_batches_tracked)
            self.assertNotIn("num_batches_tracked", model.state_dict())
            model(torch.ones((2, 3, 4, 4), device=device))
            self.assertIsNone(model.num_batches_tracked)

    def test_frontend_counter_does_not_change_native_checkpoint_format(self):
        import jittor as jt

        native = jt.nn.BatchNorm(3)
        frontend = torch.nn.BatchNorm2d(3)
        self.assertNotIn("num_batches_tracked", native.state_dict())
        self.assertEqual(tuple(native.num_batches_tracked.shape), (1,))
        self.assertEqual(str(native.num_batches_tracked.dtype), "int32")
        self.assertIn("num_batches_tracked", frontend.state_dict())
        self.assertIsNot(type(native), type(frontend))


@pytest.mark.cuda
@pytest.mark.parametrize("momentum", [0.1, None, 0.0, 1.0])
@pytest.mark.parametrize("shape", [(4, 64, 16, 16), (4, 8, 64, 64), (4, 16, 12), (2, 8, 4, 4, 4)])
@jt.flag_scope(backend_fallback="error")
def test_cuda_fused_running_stats_matches_fp64_reference(momentum, shape):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    cls = {3: torch.nn.BatchNorm1d, 4: torch.nn.BatchNorm2d, 5: torch.nn.BatchNorm3d}[len(shape)]
    c = shape[1]
    layer = cls(c, momentum=momentum).cuda()
    rng = np.random.default_rng(101 + len(shape) * 17 + (0 if momentum is None else int(momentum * 100)))
    weight = rng.uniform(0.5, 1.5, c).astype("float32")
    bias = rng.uniform(-0.3, 0.3, c).astype("float32")
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(weight, device="cuda"))
        layer.bias.copy_(torch.tensor(bias, device="cuda"))
    ref_rm = np.zeros(c, dtype="float64")
    ref_rv = np.ones(c, dtype="float64")
    axes = (0,) + tuple(range(2, len(shape)))
    count = int(np.prod([shape[a] for a in axes]))
    for step in range(1, 5):
        data = (rng.standard_normal(shape) + 0.25 * step).astype("float32")
        x = torch.tensor(data, device="cuda", requires_grad=True)
        out = layer(x)
        out.sum().backward()
        ref_x = data.astype("float64")
        mean = ref_x.mean(axis=axes)
        var = ref_x.var(axis=axes)
        uvar = var * (count / (count - 1))
        factor = 1.0 / step if momentum is None else float(momentum)
        ref_rm = ref_rm + (mean - ref_rm) * factor
        ref_rv = ref_rv + (uvar - ref_rv) * factor
        assert layer.num_batches_tracked.item() == step
        assert tuple(layer.num_batches_tracked.shape) == ()
        assert layer.num_batches_tracked.dtype == torch.int64
        np.testing.assert_allclose(layer.running_mean.cpu().numpy(), ref_rm, rtol=1e-5, atol=2e-6)
        np.testing.assert_allclose(layer.running_var.cpu().numpy(), ref_rv, rtol=1e-5, atol=2e-6)


@pytest.mark.cuda
@jt.flag_scope(backend_fallback="error")
def test_cuda_fused_running_stats_nhwc_functional_and_error_counter():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    rng = np.random.default_rng(2027)
    # 1. Channels-last NHWC storage + fused running stats + ReLU fusion
    layer = torch.nn.BatchNorm2d(16, momentum=0.2).cuda()
    nhwc = rng.standard_normal((4, 8, 8, 16)).astype("float32")
    x = torch.tensor(nhwc, device="cuda").permute(0, 3, 1, 2)
    assert x.stride() == (8 * 8 * 16, 1, 8 * 16, 16)
    y = torch.nn.functional.relu(layer(x))
    y.sum().backward()
    nchw = nhwc.transpose(0, 3, 1, 2).astype("float64")
    mean = nchw.mean(axis=(0, 2, 3))
    uvar = nchw.var(axis=(0, 2, 3)) * (256 / 255)
    assert layer.num_batches_tracked.item() == 1
    np.testing.assert_allclose(layer.running_mean.cpu().numpy(), 0.2 * mean, rtol=1e-5, atol=2e-6)
    np.testing.assert_allclose(layer.running_var.cpu().numpy(), 0.8 + 0.2 * uvar, rtol=1e-5, atol=2e-6)

    # 2. Functional batch_norm(training=True) with no num_batches_tracked
    rm = torch.zeros(16, device="cuda")
    rv = torch.ones(16, device="cuda")
    w = torch.ones(16, device="cuda", requires_grad=True)
    b = torch.zeros(16, device="cuda", requires_grad=True)
    out_f = torch.nn.functional.batch_norm(
        torch.tensor(nchw.astype("float32"), device="cuda"),
        rm, rv, w, b, training=True, momentum=0.2,
    )
    out_f.sum().backward()
    np.testing.assert_allclose(rm.cpu().numpy(), 0.2 * mean, rtol=1e-5, atol=2e-6)
    np.testing.assert_allclose(rv.cpu().numpy(), 0.8 + 0.2 * uvar, rtol=1e-5, atol=2e-6)

    # 3. Torch error contract: validation failure still increments num_batches_tracked
    bad = torch.nn.BatchNorm2d(16).cuda()
    with pytest.raises(ValueError, match="Expected more than 1 value per channel"):
        bad(torch.ones((1, 16, 1, 1), device="cuda"))
    assert bad.num_batches_tracked.item() == 1
    with pytest.raises(RuntimeError, match="should contain"):
        bad(torch.ones((2, 8, 4, 4), device="cuda"))
    assert bad.num_batches_tracked.item() == 2

