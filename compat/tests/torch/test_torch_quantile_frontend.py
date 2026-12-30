"""Regression tests for torch.quantile / torch.nanquantile frontend tensor return (#19119)."""
import pytest
import torch


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quantile_and_nanquantile_return_torch_tensor_frontend(device, dtype):
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=device)
    q_out = torch.quantile(x, 0.5)
    assert type(q_out) is torch.Tensor
    assert q_out.device.type == device
    assert q_out.dtype == dtype
    assert abs(float(q_out.item()) - 2.5) < 1e-6

    x_nan = torch.tensor([1.0, float("nan"), 3.0, 4.0], dtype=dtype, device=device)
    nq_out = torch.nanquantile(x_nan, 0.5)
    assert type(nq_out) is torch.Tensor
    assert nq_out.device.type == device
    assert nq_out.dtype == dtype
    assert abs(float(nq_out.item()) - 3.0) < 1e-6

    q_vec = torch.quantile(x, torch.tensor([0.25, 0.75], dtype=dtype, device=device))
    assert type(q_vec) is torch.Tensor
    assert q_vec.device.type == device
    assert q_vec.dtype == dtype
    assert tuple(q_vec.shape) == (2,)
    assert abs(float(q_vec[0].item()) - 1.75) < 1e-6
    assert abs(float(q_vec[1].item()) - 3.25) < 1e-6

    out_buf = torch.empty((), dtype=dtype, device=device)
    ret = torch.quantile(x, 0.5, out=out_buf)
    assert ret is out_buf
    assert type(ret) is torch.Tensor
    assert abs(float(ret.item()) - 2.5) < 1e-6
