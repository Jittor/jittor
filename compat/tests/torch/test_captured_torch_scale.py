"""AMP state is a device coefficient, never a source of gradients."""

import os

import pytest
import torch


@pytest.fixture(params=os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(","))
def device(request):
    return request.param


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("restore", [False, True])
def test_scale_after_replacing_captured_state(device, dtype, restore):
    import jittor as jt
    from jittor._runtime import forbid_backend_fallbacks

    initial = 32768. if device == "cuda" else 65536.
    scaler = torch.amp.GradScaler(device, init_scale=initial)
    x = torch.tensor([.25, -.125], dtype=dtype, device=device)
    run = jt.capture_step(scaler.scale)
    with forbid_backend_fallbacks():
        for scale in (initial, initial / 2):
            previous = run.stats["replayed"]
            for step in range(4):
                y = run(x)
                assert y.dtype == x.dtype and y.device == x.device
                assert not y.requires_grad, (step, run.stats)
                assert y.tolist() == [.25 * scale, -.125 * scale]
            assert run.stats["replayed"] > previous
            if scale == initial:
                if restore:
                    scaler.load_state_dict({**scaler.state_dict(), "scale": initial / 2})
                else:
                    scaler.update(initial / 2)


def test_scale_keeps_the_gradient_edge_to_a_trainable_loss(device):
    initial = 32768. if device == "cuda" else 65536.
    x = torch.tensor([.25, -.125], device=device, dtype=torch.float16, requires_grad=True)
    scaler = torch.amp.GradScaler(device, init_scale=initial)
    y = scaler.scale(x)
    assert y.device == x.device and y.dtype == x.dtype
    assert y.tolist() == [.25 * initial, -.125 * initial]
    y.backward(torch.tensor([.125, .5], device=device, dtype=x.dtype))
    assert x.grad.tolist() == [.125 * initial, .5 * initial]
