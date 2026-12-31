"""Regression tests for NaN ordering/unique/median/nanmedian and KL/cosine loss edge parity."""
import math
import pytest
import torch
import torch.nn.functional as F

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_sort_argsort_topk_kthvalue_nan_ordering(device, dtype):
    nan = float("nan")
    x = torch.tensor([1.0, nan, 2.0], dtype=dtype, device=device)

    for stable in (False, True):
        asc_v, asc_i = torch.sort(x, stable=stable)
        assert asc_v[:2].tolist() == [1.0, 2.0]
        assert math.isnan(float(asc_v[2].item()))
        assert asc_i.tolist() == [0, 2, 1]

        desc_v, desc_i = torch.sort(x, descending=True, stable=stable)
        assert math.isnan(float(desc_v[0].item()))
        assert desc_v[1:].tolist() == [2.0, 1.0]
        assert desc_i.tolist() == [1, 2, 0]

    assert torch.argsort(x).tolist() == [0, 2, 1]
    assert torch.argsort(x, descending=True).tolist() == [1, 2, 0]

    tk_v, tk_i = torch.topk(x, 2, largest=True)
    assert math.isnan(float(tk_v[0].item()))
    assert float(tk_v[1].item()) == 2.0
    assert tk_i.tolist() == [1, 2]

    ts_v, ts_i = torch.topk(x, 2, largest=False)
    assert ts_v.tolist() == [1.0, 2.0]
    assert ts_i.tolist() == [0, 2]

    k1_v, k1_i = torch.kthvalue(x, 1)
    k2_v, k2_i = torch.kthvalue(x, 2)
    k3_v, k3_i = torch.kthvalue(x, 3)
    assert float(k1_v.item()) == 1.0 and int(k1_i.item()) == 0
    assert float(k2_v.item()) == 2.0 and int(k2_i.item()) == 2
    assert math.isnan(float(k3_v.item())) and int(k3_i.item()) == 1

    x2 = torch.tensor([[1.0, nan], [nan, 2.0], [0.0, 3.0]], dtype=dtype, device=device)
    s2_v, s2_i = torch.sort(x2, dim=0)
    assert s2_v[:2].tolist() == [[0.0, 2.0], [1.0, 3.0]]
    assert all(math.isnan(float(v)) for v in s2_v[2].tolist())
    assert s2_i.tolist() == [[2, 1], [0, 2], [1, 0]]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_unique_nan_1d_and_dim_deduplication(device, dtype):
    nan = float("nan")
    x = torch.tensor([nan, 1.0, nan, 2.0, 1.0], dtype=dtype, device=device)
    u = torch.unique(x)
    assert int(u.numel()) == 4
    assert u[:2].tolist() == [1.0, 2.0]
    assert math.isnan(float(u[2].item())) and math.isnan(float(u[3].item()))

    u_aux, inv, cnt = torch.unique(x, return_inverse=True, return_counts=True)
    assert int(u_aux.numel()) == 4
    assert cnt.tolist() == [2, 1, 1, 1]
    assert inv.tolist() == [2, 0, 3, 1, 0]

    u0_in = torch.tensor([[2.0, 5.0], [nan, 2.0], [2.0, 5.0], [nan, 2.0]], dtype=dtype, device=device)
    u0, inv0, cnt0 = torch.unique(u0_in, dim=0, return_inverse=True, return_counts=True)
    assert tuple(u0.shape) == (3, 2)
    assert sorted(cnt0.tolist()) == [1, 1, 2]
    rec0 = torch.index_select(u0, 0, inv0)
    assert bool((torch.isnan(rec0) == torch.isnan(u0_in)).all().item())
    assert bool((torch.where(torch.isnan(u0_in), torch.zeros_like(u0_in), rec0) ==
                 torch.where(torch.isnan(u0_in), torch.zeros_like(u0_in), u0_in)).all().item())

    u1_in = torch.tensor([[1.0, nan, 1.0], [2.0, 5.0, 2.0]], dtype=dtype, device=device)
    u1, inv1, cnt1 = torch.unique(u1_in, dim=1, return_inverse=True, return_counts=True)
    assert tuple(u1.shape) == (2, 2)
    assert sorted(cnt1.tolist()) == [1, 2]
    rec1 = torch.index_select(u1, 1, inv1)
    assert bool((torch.isnan(rec1) == torch.isnan(u1_in)).all().item())
    assert bool((torch.where(torch.isnan(u1_in), torch.zeros_like(u1_in), rec1) ==
                 torch.where(torch.isnan(u1_in), torch.zeros_like(u1_in), u1_in)).all().item())


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_median_dim_nan_propagation_and_first_nan_index(device, dtype):
    nan = float("nan")
    x1 = torch.tensor([1.0, 2.0, nan], dtype=dtype, device=device, requires_grad=True)
    r1 = torch.median(x1, dim=0)
    assert type(r1.values) is torch.Tensor and type(r1.indices) is torch.Tensor
    assert math.isnan(float(r1.values.item()))
    assert int(r1.indices.item()) == 2
    r1.values.backward()
    assert x1.grad.tolist() == [0.0, 0.0, 1.0]

    x_multi = torch.tensor([1.0, nan, 2.0, nan], dtype=dtype, device=device, requires_grad=True)
    rm = x_multi.median(dim=0)
    assert math.isnan(float(rm.values.item())) and int(rm.indices.item()) == 1
    rm.values.backward()
    assert x_multi.grad.tolist() == [0.0, 1.0, 0.0, 0.0]

    x2 = torch.tensor([[1.0, nan], [nan, 2.0], [0.0, 3.0]], dtype=dtype, device=device)
    r2_0 = torch.median(x2, dim=0)
    assert all(math.isnan(float(v)) for v in r2_0.values.tolist())
    assert r2_0.indices.tolist() == [1, 0]

    r2_1 = torch.median(x2, dim=1, keepdim=True)
    assert tuple(r2_1.values.shape) == (3, 1) and tuple(r2_1.indices.shape) == (3, 1)
    assert math.isnan(float(r2_1.values[0, 0].item()))
    assert math.isnan(float(r2_1.values[1, 0].item()))
    assert float(r2_1.values[2, 0].item()) == 0.0
    assert r2_1.indices.tolist() == [[1], [0], [0]]

    ov = torch.empty(2, dtype=dtype, device=device)
    oi = torch.empty(2, dtype=torch.int64, device=device)
    ro = torch.median(x2, dim=0, out=(ov, oi))
    assert ro.values is ov and ro.indices is oi
    assert all(math.isnan(float(v)) for v in ov.tolist()) and oi.tolist() == [1, 0]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_nanmedian_returns_torch_tensor_frontend_and_validates_args(device, dtype):
    nan = float("nan")
    x1 = torch.tensor([1.0, nan, 3.0], dtype=dtype, device=device, requires_grad=True)
    full = torch.nanmedian(x1)
    assert type(full) is torch.Tensor
    assert full.device.type == device and full.dtype == dtype and tuple(full.shape) == ()
    assert float(full.item()) == 1.0
    full.backward()
    assert x1.grad.tolist() == [1.0, 0.0, 0.0]

    with pytest.raises(TypeError):
        torch.nanmedian(x1.detach(), keepdim=True)

    x2 = torch.tensor([[1.0, nan, 3.0], [nan, 5.0, 2.0], [nan, nan, nan]], dtype=dtype, device=device)
    res_fn = torch.nanmedian(x2, dim=1)
    res_m = x2.nanmedian(dim=1)
    for res in (res_fn, res_m):
        assert type(res.values) is torch.Tensor
        assert type(res.indices) is torch.Tensor
        assert res.values.device.type == device and res.values.dtype == dtype
        assert res.indices.device.type == device and res.indices.dtype == torch.int64
        assert res.values[:2].tolist() == [1.0, 2.0]
        assert math.isnan(float(res.values[2].item()))
        assert res.indices.tolist() == [0, 2, 0]

    res_kd = torch.nanmedian(x2, dim=0, keepdim=True)
    assert type(res_kd.values) is torch.Tensor and type(res_kd.indices) is torch.Tensor
    assert tuple(res_kd.values.shape) == (1, 3) and tuple(res_kd.indices.shape) == (1, 3)


@pytest.mark.parametrize("device", _DEVICES)
def test_kl_div_tiny_zero_and_negative_targets_parity(device):
    base_x = [-1.0, -2.0, -0.5]

    # Tiny positive target (< 1e-12): no artificial 1e-12 clamp
    x = torch.tensor(base_x, dtype=torch.float32, device=device, requires_grad=True)
    t = torch.tensor([0.2, 1e-13, 0.8], dtype=torch.float32, device=device, requires_grad=True)
    out = F.kl_div(x, t, reduction="none", log_target=False)
    out.sum().backward()
    assert abs(float(out[1].item()) - (1e-13 * (math.log(1e-13) - (-2.0)))) < 1e-17
    assert abs(float(x.grad[1].item()) - (-1e-13)) < 1e-19
    assert abs(float(t.grad[1].item()) - (math.log(1e-13) + 1.0 - (-2.0))) < 1e-4

    # Zero target: forward 0, grad_x 0, grad_t NaN
    xz = torch.tensor(base_x, dtype=torch.float32, device=device, requires_grad=True)
    tz = torch.tensor([0.2, 0.0, 0.8], dtype=torch.float32, device=device, requires_grad=True)
    oz = F.kl_div(xz, tz, reduction="none", log_target=False)
    oz.sum().backward()
    assert float(oz[1].item()) == 0.0
    assert float(xz.grad[1].item()) == 0.0
    assert math.isnan(float(tz.grad[1].item()))

    # Negative target: forward NaN, grad_x = -target, grad_t NaN
    xn = torch.tensor(base_x, dtype=torch.float32, device=device, requires_grad=True)
    tn = torch.tensor([0.2, -0.3, 0.8], dtype=torch.float32, device=device, requires_grad=True)
    on = F.kl_div(xn, tn, reduction="none", log_target=False)
    on.sum().backward()
    assert math.isnan(float(on[1].item()))
    assert abs(float(xn.grad[1].item()) - 0.3) < 1e-6
    assert math.isnan(float(tn.grad[1].item()))


@pytest.mark.parametrize("device", _DEVICES)
def test_cosine_embedding_loss_tiny_norm_and_clamp_boundary_parity(device):
    # Zero vector: denominator eps = 1e-12 -> norm ~ 1e-6 -> grad_a = -1e6 (not -1e8)
    a0 = torch.tensor([[0.0, 0.0]], dtype=torch.float32, device=device, requires_grad=True)
    b0 = torch.tensor([[1.0, 0.0]], dtype=torch.float32, device=device, requires_grad=True)
    l0 = F.cosine_embedding_loss(a0, b0, torch.tensor([1.0], device=device))
    l0.backward()
    assert abs(float(l0.item()) - 1.0) < 1e-6
    assert abs(float(a0.grad[0, 0].item()) - (-1e6)) < 10.0

    # ||a|| = 1e-6: loss = 1 - 1/sqrt(2) ~= 0.292893, grad_a ~= -353553.4
    a1 = torch.tensor([[1e-6, 0.0]], dtype=torch.float32, device=device, requires_grad=True)
    b1 = torch.tensor([[1.0, 0.0]], dtype=torch.float32, device=device, requires_grad=True)
    l1 = F.cosine_embedding_loss(a1, b1, torch.tensor([1.0], device=device))
    l1.backward()
    assert abs(float(l1.item()) - (1.0 - 1.0 / math.sqrt(2.0))) < 1e-5
    assert abs(float(a1.grad[0, 0].item()) - (-353553.4)) < 50.0

    # Clamp boundary (cos - margin == 0 exactly): clamp_min passes gradient at equality
    ab = torch.tensor([[1.0, 0.0]], dtype=torch.float32, device=device, requires_grad=True)
    bb = torch.tensor([[0.5, 0.8660254]], dtype=torch.float32, device=device, requires_grad=True)
    lb = F.cosine_embedding_loss(ab, bb, torch.tensor([-1.0], device=device), margin=0.5)
    lb.backward()
    assert abs(float(lb.item())) < 1e-6
    assert abs(float(ab.grad[0, 0].item()) - 0.0) < 1e-5
    assert abs(float(ab.grad[0, 1].item()) - 0.8660254) < 1e-4
    assert abs(float(bb.grad[0, 0].item()) - 0.75) < 1e-4
    assert abs(float(bb.grad[0, 1].item()) - (-0.4330127)) < 1e-4
