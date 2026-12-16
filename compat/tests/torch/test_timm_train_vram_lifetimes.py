"""Frozen feature extractors inside a gradient-enabled training step."""

import numpy as np
import pytest

import jittor as jt
import torch


devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))]


@pytest.mark.parametrize("device", devices)
def test_freeze_only_cuts_edges_built_while_frozen(device):
    weight = torch.nn.Parameter(torch.tensor([2., 3.], device=device))
    old = weight * weight
    weight.requires_grad_(False)
    features = weight * weight + weight
    assert features.is_leaf and not features.requires_grad
    head = torch.nn.Parameter(torch.ones_like(features))
    prediction = features * head
    weight.requires_grad_(True)
    (prediction + old).sum().backward()
    np.testing.assert_array_equal(head.grad.cpu().numpy(), [6., 12.])
    np.testing.assert_array_equal(weight.grad.cpu().numpy(), [4., 6.])


@pytest.mark.parametrize("device", devices)
def test_frozen_features_can_become_independent_leaves(device):
    source = torch.nn.Parameter(torch.tensor([2., 3.], device=device))
    source.requires_grad_(False)
    features = (source * 2).requires_grad_(True)
    source.requires_grad_(True)
    (features * source).sum().backward()
    np.testing.assert_array_equal(features.grad.cpu().numpy(), [2., 3.])
    np.testing.assert_array_equal(source.grad.cpu().numpy(), [4., 6.])


@pytest.mark.parametrize("device", devices)
def test_frozen_residuals_release_intermediate_activations(device):
    # Each branch expands the input, then reduces it to a residual.
    up = torch.nn.Linear(64, 256, bias=False, device=device)
    down = torch.nn.Linear(256, 64, bias=False, device=device)
    up.requires_grad_(False)
    down.requires_grad_(False)
    x = torch.ones((2048, 64), device=device)
    index = -1 if device == "cpu" else torch.cuda.current_device()
    jt.sync_all(True)
    before = jt.core.device_memory_used(index)
    jt.core.reset_device_memory_peak(index)
    for _ in range(16):
        x = x + down(torch.nn.functional.gelu(up(x)))
    jt.sync([x], device_sync=True)
    assert not x.requires_grad
    # Allow several live buffers and workspace, but not one expansion
    # per layer. No allocator cache flush or intermediate sync is needed.
    expansion = x.shape[0] * up.out_features * x.element_size()
    assert jt.core.device_memory_peak(index) - before < 10 * expansion


@pytest.mark.parametrize("device", devices)
def test_functional_gelu_preserves_input_grad_policy(device):
    x = torch.zeros(16, device=device)
    assert not torch.nn.functional.gelu(x).requires_grad
    x.requires_grad_(True)
    torch.nn.functional.gelu(x).sum().backward()
    np.testing.assert_allclose(x.grad.cpu().numpy(), 0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_validation_releases_guarded_training_graph_and_can_resume():
    model = torch.nn.Linear(4, 1, bias=False, device="cuda")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
    x = torch.ones((1, 4), device="cuda")
    initial = model.weight.detach().cpu().numpy().copy()

    def step(inputs):
        loss = model(inputs).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        return loss.detach()

    run = torch.compile(step, mode="reduce-overhead", dynamic=False)
    for _ in range(8):
        run(x).item()
    assert run.stats["graph"] > 0
    torch.nn.Identity().eval()
    assert run._cuda_graph
    model.eval()
    assert not run._cuda_graph
    np.testing.assert_allclose(model.weight.detach().cpu().numpy(), initial - 1, atol=1e-6)
    model.train()
    for _ in range(8):
        run(x).item()
    assert run._cuda_graph
    np.testing.assert_allclose(model.weight.detach().cpu().numpy(), initial - 2, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("with_bias", [False, True])
def test_large_channels_last_depthwise_handles_partial_tiles(with_bias):
    from jittor.nn.functional._layout import channels_last_view
    from jittor.backends.cuda.kernels.nn.depthwise_nhwc_cuda import supports_depthwise_nhwc

    rng = np.random.default_rng(748)
    values = rng.normal(size=(17, 35, 37, 128)).astype(np.float32)
    kernels = rng.normal(size=(128, 1, 5, 7)).astype(np.float32)
    offsets = rng.normal(size=128).astype(np.float32) if with_bias else None
    with torch.no_grad():
        x = channels_last_view(torch.tensor(values, device="cuda"))
        w = torch.tensor(kernels, device="cuda")
        bias = torch.tensor(offsets, device="cuda") if with_bias else None
        assert supports_depthwise_nhwc(x, w, bias, (1, 1), (2, 3), (1, 1), 128)
        y = torch.nn.functional.conv2d(x, w, bias, padding=(2, 3), groups=128)
        assert y.is_cuda
        actual = y.cpu().numpy().transpose(0, 2, 3, 1)
    expected = np.zeros_like(values, dtype=np.float64)
    padded = np.pad(values, ((0, 0), (2, 2), (3, 3), (0, 0)))
    for row in range(5):
        for col in range(7):
            expected += padded[:, row:row + 35, col:col + 37] * kernels[:, 0, row, col]
    if with_bias:
        expected += offsets
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5)
