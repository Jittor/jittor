"""Half scalar arithmetic boundaries from PyTorch 2.11 eager."""

import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def test_half_alpha_checks_the_promoted_dtype(device):
    x = torch.tensor([.25, -.125], dtype=torch.float16, device=device)
    zero = torch.zeros_like(x)
    assert torch.add(zero, x, alpha=65504.).tolist() == [16376., -8188.]
    mixed = zero.float().add(x, alpha=65505.)
    assert mixed.dtype == torch.float32
    assert mixed.tolist() == [16376.25, -8188.125]
    if device == "cuda":
        assert zero.add(x, alpha=65536.).tolist() == [16384., -8192.]
        return
    for alpha in (65504.1, 65505, -65536.):
        for op in (torch.add, torch.sub, torch.Tensor.add, torch.Tensor.sub,
                   torch.Tensor.add_, torch.Tensor.sub_):
            with pytest.raises(RuntimeError, match="without overflow"):
                op(zero, x, alpha=alpha)
        assert zero.tolist() == [0., 0.]
    assert zero.add(x, alpha=float("inf")).tolist() == [float("inf"), -float("inf")]
    assert zero.add(torch.tensor([.75, -.75], dtype=x.dtype, device=device), alpha=2.3).tolist() == [
        1.7255859375, -1.7255859375]


def test_typed_scale_and_weak_scalar(device):
    x = torch.tensor([.25, -.125], device=device, dtype=torch.float16, requires_grad=True)
    finite = [16384., -8192.]
    overflow = [float("inf"), -float("inf")]
    for y in (x * 65536, 65536. * x, x.mul(65536.), torch.mul(x, 65536.),
              torch.multiply(x, 65536.)):
        assert y.dtype == x.dtype and y.device == x.device
        assert y.tolist() == finite
    scale = torch.tensor(65536., device=device, dtype=torch.float32, requires_grad=True)
    scaler = torch.amp.GradScaler(device)
    expected = finite if device == "cpu" else overflow
    for y in (x * scale, x.mul(scale), torch.mul(x, scale), torch.multiply(x, scale),
              scaler.scale(x)):
        assert y.dtype == x.dtype and y.device == x.device
        assert y.tolist() == expected
    assert (scale * x).tolist() == overflow
    assert (x * scale.reshape(1)).dtype == torch.float32
    assert scaler.scale(x.sum()).dtype == torch.float32
    (x * scale).backward(torch.tensor([.125, .5], device=device, dtype=x.dtype))
    assert x.grad.tolist() == ([8192., 32768.] if device == "cpu" else [float("inf")] * 2)
    assert scale.grad.dtype == torch.float32
    assert scale.grad.item() == -.03125


def test_cpu_half_scalar_rounding_and_gradient():
    x = torch.tensor([.23, .44, .789], dtype=torch.float16, device="cpu", requires_grad=True)
    scale = torch.tensor(1.0006, dtype=torch.float32, device="cpu", requires_grad=True)
    y = x * scale
    assert y.tolist() == [.2301025390625, .440185546875, .78955078125]
    y.backward(torch.full_like(y, .15))
    assert x.grad.tolist() == [.150146484375] * 3
    assert scale.grad.item() == .2188720703125
    assert torch.add(scale, x, alpha=1.0006).dtype == torch.float16
    with pytest.raises(RuntimeError, match="without overflow"):
        torch.add(scale, x, alpha=65505.)


def test_cpu_trainable_scale_mixed_derivatives():
    x = torch.tensor([.23, .44, .05], dtype=torch.float16, device="cpu", requires_grad=True)
    scale = torch.tensor(1.0006, dtype=torch.float32, device="cpu", requires_grad=True)
    view = x.view(1, 1, 1, 1, 3)
    dy = torch.full_like(view, .15)
    dx, ds = torch.autograd.grad(view * scale, (view, scale), dy, create_graph=True)
    assert torch.autograd.grad(ds, view, retain_graph=True)[0].tolist() == dy.tolist()
    mixed, = torch.autograd.grad(dx, scale, view.detach())
    # Rounding only after reduction would give .1080322265625.
    assert ds.item() == mixed.item() == .10797119140625


def test_cpu_trainable_scale_rounding_is_local_to_each_product():
    x = torch.tensor([.23, .44, .789], dtype=torch.float16, device="cpu", requires_grad=True)
    scale = torch.tensor(1.0006, dtype=torch.float32, device="cpu", requires_grad=True)
    dy = torch.full_like(x, .15)
    # Only the two half products round their contributions. The caller's
    # hook must still see the complete FP32 gradient including the third use.
    seen = []
    scale.register_hook(lambda grad: seen.append(grad.item()))
    torch.autograd.backward([x * scale, x[:1] * scale, scale * .123456],
                            [dy, dy[:1], torch.ones_like(scale)])
    assert seen == [.3768434524536133]
    assert scale.grad.item() == seen[0]


@pytest.mark.parametrize("alpha", [np.float32(65505.), np.int64(65505)])
def test_cpu_numpy_half_alpha_range_and_rounding(alpha):
    x = torch.tensor([.75], dtype=torch.float16, device="cpu")
    for op in (torch.add, torch.sub, torch.Tensor.add, torch.Tensor.sub,
               torch.Tensor.add_, torch.Tensor.sub_):
        zero = torch.zeros_like(x)
        with pytest.raises(RuntimeError, match="without overflow"):
            op(zero, x, alpha=alpha)
        assert zero.item() == 0.
        assert abs(op(zero, x, alpha=np.float32(2.3)).item()) == 1.7255859375


def test_half_weak_integer_both_orders(device):
    x = torch.tensor([.25, -.125], device=device, dtype=torch.float16, requires_grad=True)
    for result in (x * 65536, 65536 * x, x.mul(65536), torch.mul(65536, x)):
        assert result.dtype == x.dtype and result.device == x.device
        assert result.tolist() == [16384., -8192.]
        grad, = torch.autograd.grad(result, x, torch.full_like(result, .125))
        assert grad.tolist() == [8192., 8192.]
