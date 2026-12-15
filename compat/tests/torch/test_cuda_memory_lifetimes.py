"""Memory lifetimes during checkpoint loading, training and CUDA capture."""

import numpy as np
import pytest

import jittor as jt
import torch


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mean_divisor_does_not_enable_autograd(device, dtype):
    x = torch.ones((2, 3, 4), device=device, dtype=dtype)
    assert not x.mean(dim=-1, keepdim=True).requires_grad
    assert not torch.mean(x, dim=(0, 2)).requires_grad
    x.requires_grad_(True)
    x.mean(dim=-1).sum().backward()
    np.testing.assert_allclose(x.grad.cpu().numpy(), 0.25)


@cuda
def test_checkpoint_upload_reuses_staging_memory():
    model = torch.nn.ModuleList([torch.nn.Linear(1024, 1024, bias=False)
                                 for _ in range(8)]).cuda()
    state = {f"{i}.weight": torch.full((1024, 1024), float(i), device="cpu")
             for i in range(len(model))}
    jt.sync_all(True)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model.load_state_dict(state)
    jt.sync_all(True)
    assert torch.cuda.max_memory_allocated() - before < 4 * 1024 * 1024 * 4
    for i, layer in enumerate(model):
        np.testing.assert_array_equal(layer.weight.detach().cpu().numpy(), float(i))
        assert state[f"{i}.weight"].device.type == "cpu"


@cuda
def test_adam_materializes_frozen_state_on_first_update():
    frozen = torch.nn.Parameter(torch.ones((1024, 1024)), requires_grad=False)
    active = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.Adam([frozen, active], lr=0.1)
    frozen.data = frozen.data.cuda()
    active.data = active.data.cuda()
    active.grad = torch.ones_like(active)
    opt.step()
    group = opt.param_groups[0]
    for name in ("m", "values"):
        assert group[name][0].placement_backend != frozen.placement_backend
    frozen.requires_grad_(True)
    frozen.grad = torch.ones_like(frozen)
    opt.step()
    np.testing.assert_allclose(frozen.detach().cpu().numpy(), 0.9, atol=1e-5)


@cuda
def test_capture_does_not_retain_transposed_linear_weights():
    from jittor._runtime.step_capture import _make_capture_packed_linears
    from jittor.nn.functional._parallel_linear import _signature, _version

    layers = [torch.nn.Linear(512, 512).cuda() for _ in range(3)]
    calls = []
    for layer in layers:
        pair = (layer.weight, layer.bias)
        calls.append((_signature(*pair), pair, tuple(map(_version, pair))))
    mark = (0, (64, 512), "float32", layers[0].weight.device_id)
    jt.sync_all(True)
    before = torch.cuda.memory_allocated()
    with torch.no_grad():
        planner = _make_capture_packed_linears([(mark, calls)], (), None)
    assert len(planner.by_parameter) == len(layers)
    assert 3 << 20 <= torch.cuda.memory_allocated() - before < 4 << 20


@cuda
def test_convolution_search_does_not_allocate_gigabyte_scratch():
    import jittor.compile_extern as ce

    cudnn = ce.cudnn
    previous = cudnn.get_benchmark()
    try:
        cudnn.cudnn_clear_plan_cache()
        cudnn.set_benchmark(1)
        with torch.no_grad():
            x = torch.ones((1, 128, 64, 64), device="cuda")
            w = torch.ones((64, 128, 3, 3), device="cuda")
            jt.sync_all(True)
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            y = torch.nn.functional.conv2d(x, w, padding=1)
            jt.sync([y], device_sync=True)
            assert torch.cuda.max_memory_allocated() - before < 64 << 20
            np.testing.assert_allclose(y.cpu().numpy()[..., 1:-1, 1:-1], 128 * 9, rtol=1e-5)
    finally:
        cudnn.set_benchmark(previous)
        cudnn.cudnn_clear_plan_cache()
