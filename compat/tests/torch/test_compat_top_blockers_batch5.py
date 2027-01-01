"""Targeted CPU + CUDA regression tests for Compatibility Defect Database #301-#400 (Batch 5)."""

from collections import defaultdict
import math
import multiprocessing
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


_DEVICES = ["cpu", "cuda"] if jt.has_cuda else ["cpu"]


def test_batch5a_cpu_int4pack_and_eigh_uplo_u():
    # #303 / #304 CPU int4pack conversion & quantized matmul
    w_int = torch.randint(0, 16, (4, 8), dtype=torch.int32)
    packed = torch._convert_weight_to_int4pack_for_cpu(w_int, 2)
    assert tuple(packed.shape) == (4, 4) and packed.dtype == torch.uint8
    sz = torch.ones((2, 4, 2), dtype=torch.float32)
    sz[:, :, 0] = 0.5
    sz[:, :, 1] = 0.25
    A = torch.randn((3, 8), dtype=torch.float32)
    out_q = torch._weight_int4pack_mm_for_cpu(A, packed, 4, sz)
    w_ref = ((w_int.numpy().astype(np.float32).reshape(4, 2, 4) - 8.0) * 0.5 + 0.25).reshape(4, 8)
    assert np.allclose(out_q.numpy(), A.numpy() @ w_ref.T, atol=1e-4)

    # #307 torch.linalg.eigh(UPLO='U') ignores strict lower triangle
    U_mat = torch.tensor([[2.0, 1.0], [999.0, 3.0]])
    w_u, v_u = torch.linalg.eigh(U_mat, UPLO="U")
    ref_w, _ = np.linalg.eigh(np.array([[2.0, 1.0], [1.0, 3.0]], dtype=np.float32))
    assert np.allclose(w_u.numpy(), ref_w, atol=1e-4)
    assert tuple(v_u.shape) == (2, 2)


@pytest.mark.parametrize("device", _DEVICES)
def test_batch5a_linalg_sparse_and_tensor_ops(device):
    # #306 pinverse & #375 linalg.pinv(rcond=)
    M = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device=device)
    ref_pi = np.linalg.pinv(M.cpu().numpy(), rcond=1e-5)
    assert np.allclose(torch.pinverse(M).cpu().numpy(), ref_pi, atol=1e-4)
    assert np.allclose(torch.linalg.pinv(M, rcond=1e-5).cpu().numpy(), ref_pi, atol=1e-4)

    # #309 Tensor.scatter(value=...) & #310 randint_like(input, high=...)
    sc_base = torch.zeros((2, 4), device=device)
    sc_idx = torch.tensor([[0, 2], [1, 3]], dtype=torch.int64, device=device)
    assert np.allclose(sc_base.scatter(1, sc_idx, value=5.0).cpu().numpy(), [[5, 0, 5, 0], [0, 5, 0, 5]])
    ref_t = torch.zeros((2, 3), dtype=torch.int64, device=device)
    ri = torch.randint_like(ref_t, high=5)
    assert tuple(ri.shape) == (2, 3) and ri.device.type == device

    # #313 gt_, #324 true_divide_, #366 log1p_, #331 torch.clamp_
    gt_t = torch.tensor([1.0, 5.0, 3.0], device=device)
    assert gt_t.gt_(2.0) is gt_t
    assert np.allclose(gt_t.cpu().numpy(), [0.0, 1.0, 1.0])
    td_t = torch.tensor([4.0, 9.0], device=device)
    assert td_t.true_divide_(2.0) is td_t
    assert np.allclose(td_t.cpu().numpy(), [2.0, 4.5])
    l1_t = torch.tensor([0.0, math.e - 1.0], device=device)
    assert l1_t.log1p_() is l1_t
    assert np.allclose(l1_t.cpu().numpy(), [0.0, 1.0], atol=1e-4)
    cl_t = torch.tensor([-2.0, 0.5, 5.0], device=device)
    assert torch.clamp_(cl_t, min=0.0, max=1.0) is cl_t
    assert np.allclose(cl_t.cpu().numpy(), [0.0, 0.5, 1.0])

    # #314 sparse_coo_tensor(size=...)
    sp_empty = torch.sparse_coo_tensor(size=(2, 3), dtype=torch.float32, device=device)
    assert tuple(sp_empty.shape) == (2, 3)
    assert np.allclose(sp_empty.to_dense().cpu().numpy(), np.zeros((2, 3)))

    # #318 cholesky_inverse & #319 linalg.cholesky(upper=True)
    spd = torch.tensor([[4.0, 1.0], [1.0, 3.0]], device=device)
    U_chol = torch.linalg.cholesky(spd, upper=True)
    assert np.allclose((U_chol.mT @ U_chol).cpu().numpy(), spd.cpu().numpy(), atol=1e-4)
    assert np.allclose(
        torch.cholesky_inverse(U_chol, upper=True).cpu().numpy(),
        np.linalg.inv(spd.cpu().numpy()),
        atol=1e-4,
    )

    # #320 multinomial(input=...)
    probs = torch.tensor([0.1, 0.2, 0.7], device=device)
    assert tuple(torch.multinomial(input=probs, num_samples=5, replacement=True).shape) == (5,)

    # #327 rsqrt(out=), #354 mul(out=), #355 addcmul(out=)
    x_pos = torch.tensor([1.0, 4.0, 16.0], device=device)
    out_r = torch.empty(3, device=device)
    assert torch.rsqrt(x_pos, out=out_r) is out_r
    assert np.allclose(out_r.cpu().numpy(), [1.0, 0.5, 0.25], atol=1e-5)
    out_m = torch.empty(3, device=device)
    assert torch.mul(x_pos, torch.tensor([2.0, 3.0, 4.0], device=device), out=out_m) is out_m
    assert np.allclose(out_m.cpu().numpy(), [2.0, 12.0, 64.0], atol=1e-5)
    out_ac = torch.empty(3, device=device)
    assert torch.addcmul(x_pos, x_pos, torch.ones(3, device=device), value=2.0, out=out_ac) is out_ac
    assert np.allclose(out_ac.cpu().numpy(), [3.0, 12.0, 48.0], atol=1e-5)

    # #329 topk(dim=<0) on (2, 1)
    t21 = torch.tensor([[3.0], [1.0]], device=device)
    assert np.allclose(torch.topk(t21, k=1, dim=-2).values.cpu().numpy(), [[3.0]])
    assert np.allclose(torch.topk(t21, k=1, dim=-1).values.cpu().numpy(), [[3.0], [1.0]])

    # #336 quantile(interpolation='higher'/'lower') + dtype preservation
    q_in = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64, device=device)
    qh = torch.quantile(q_in, 0.4, interpolation="higher")
    ql = torch.quantile(q_in, 0.4, interpolation="lower")
    assert qh.dtype == torch.float64 and abs(float(qh.item()) - 3.0) < 1e-6
    assert ql.dtype == torch.float64 and abs(float(ql.item()) - 2.0) < 1e-6

    # #339 Tensor.cumprod int64 dtype preservation
    cp_in = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
    cp_out = cp_in.cumprod(dim=0)
    assert cp_out.dtype == torch.int64 and np.array_equal(cp_out.cpu().numpy(), [1, 2, 6, 24])

    # #344 Tensor.nanmedian
    nm_in = torch.tensor([[1.0, float("nan"), 3.0, 2.0], [float("nan"), float("nan"), 5.0, 1.0]], device=device)
    assert abs(float(nm_in.nanmedian().item()) - 2.0) < 1e-5
    nm_dim = nm_in.nanmedian(dim=1)
    assert np.allclose(nm_dim.values.cpu().numpy(), [2.0, 1.0])
    assert np.array_equal(nm_dim.indices.cpu().numpy(), [3, 3])

    # #345 torch._grouped_mm (3D batched + 2D jagged offs)
    ga = torch.randn((2, 3, 4), device=device)
    gb = torch.randn((2, 4, 5), device=device)
    assert np.allclose(torch._grouped_mm(ga, gb).cpu().numpy(), (ga @ gb).cpu().numpy(), atol=1e-4)
    ga2 = torch.randn((5, 4), device=device)
    gout2 = torch._grouped_mm(ga2, gb, offs=torch.tensor([2, 5], dtype=torch.int32, device=device))
    assert np.allclose(gout2[:2].cpu().numpy(), (ga2[:2] @ gb[0]).cpu().numpy(), atol=1e-4)
    assert np.allclose(gout2[2:].cpu().numpy(), (ga2[2:] @ gb[1]).cpu().numpy(), atol=1e-4)

    # #362 cummax & #363 cummin (int64 + float32 NaN propagation)
    cm_i = torch.tensor([[5, 2, 4, 1], [1, 3, 2, 4]], dtype=torch.int64, device=device)
    assert np.array_equal(torch.cummin(cm_i, dim=1).values.cpu().numpy(), [[5, 2, 2, 1], [1, 1, 1, 1]])
    assert np.array_equal(torch.cummax(cm_i, dim=1).values.cpu().numpy(), [[5, 5, 5, 5], [1, 3, 3, 4]])
    cm_f = torch.tensor([1.0, float("nan"), 5.0], device=device)
    cmax_f = torch.cummax(cm_f, dim=0)
    vals_f = cmax_f.values.cpu().numpy()
    assert vals_f[0] == 1.0 and np.isnan(vals_f[1]) and np.isnan(vals_f[2])

    # #372 Tensor.mH
    mh_in = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device)
    assert np.allclose(mh_in.mH.cpu().numpy(), mh_in.cpu().numpy().T)


@pytest.mark.parametrize("device", _DEVICES)
def test_batch5b_nn_functional_and_conv_parity(device):
    # #321 conv2d(input=...) & #365 conv2d(dilation=list[int])
    x2 = torch.randn(2, 4, 8, 8, device=device)
    w2 = torch.randn(4, 2, 3, 3, device=device)
    y2 = F.conv2d(input=x2, weight=w2, stride=(2, 2), padding=(1, 1), dilation=[1, 1], groups=2)
    assert tuple(y2.shape) == (2, 4, 4, 4) and y2.device.type == device

    # #332 conv3d(input=...)
    x3 = torch.randn(1, 2, 4, 4, 4, device=device)
    w3 = torch.randn(3, 2, 2, 2, 2, device=device)
    y3 = F.conv3d(input=x3, weight=w3, stride=[1, 1, 1], padding=[0, 0, 0])
    assert tuple(y3.shape) == (1, 3, 3, 3, 3) and y3.device.type == device

    # #364 conv_transpose2d(stride=list[int], groups=2)
    wt2 = torch.randn(4, 2, 3, 3, device=device)
    yt2 = F.conv_transpose2d(x2, wt2, groups=2, stride=[2, 2], padding=[1, 1])
    assert tuple(yt2.shape) == (2, 4, 15, 15) and yt2.device.type == device

    # #322 affine_grid with singleton spatial dims (4D & 5D)
    theta2 = torch.eye(2, 3, device=device).unsqueeze(0).repeat(5, 1, 1)
    g4 = F.affine_grid(theta2, [5, 1, 1, 3], align_corners=False)
    assert tuple(g4.shape) == (5, 1, 3, 2)
    theta3 = torch.eye(3, 4, device=device).unsqueeze(0).repeat(2, 1, 1)
    g5 = F.affine_grid(theta3, [2, 1, 1, 3, 3], align_corners=False)
    assert tuple(g5.shape) == (2, 1, 3, 3, 3)

    # #323 ReplicationPad1d (3D + autograd)
    rp1 = nn.ReplicationPad1d((2, 1)).to(device)
    xr = torch.tensor([[[1.0, 2.0, 3.0]]], device=device, requires_grad=True)
    yr = rp1(xr)
    assert np.allclose(yr.detach().cpu().numpy(), [[[1.0, 1.0, 1.0, 2.0, 3.0, 3.0]]])
    yr.sum().backward()
    assert np.allclose(xr.grad.cpu().numpy(), [[[3.0, 1.0, 2.0]]])

    # #328 interpolate(..., antialias=True, mode='lanczos')
    img = torch.randn(1, 3, 8, 8, device=device)
    out_l = F.interpolate(img, size=[4, 4], mode="lanczos", align_corners=False, antialias=True)
    assert tuple(out_l.shape) == (1, 3, 4, 4) and out_l.device.type == device

    # #337 / #338 cross_entropy 3D (N, C, L) + 2D target (N, L)
    logits = torch.randn(3, 5, 2, device=device, requires_grad=True)
    tgt = torch.tensor([[0, 4], [1, 3], [2, 0]], dtype=torch.int64, device=device)
    ce_none = F.cross_entropy(logits, tgt, reduction="none")
    assert tuple(ce_none.shape) == (3, 2)
    ce_mean = F.cross_entropy(logits, tgt, reduction="mean")
    assert abs(float(ce_mean.item()) - float(ce_none.mean().item())) < 1e-5
    ce_mean.backward()
    assert logits.grad is not None

    # #369 F.pdist (p=2, p=1 + autograd)
    pts = torch.tensor([[0.0, 0.0], [3.0, 4.0], [0.0, 4.0]], device=device, requires_grad=True)
    pd2 = F.pdist(pts, p=2.0)
    assert np.allclose(pd2.detach().cpu().numpy(), [5.0, 4.0, 3.0], atol=1e-5)
    assert np.allclose(F.pdist(pts, p=1.0).detach().cpu().numpy(), [7.0, 4.0, 3.0], atol=1e-5)
    pd2.sum().backward()
    assert pts.grad is not None

    # #347 torch.func.jvp (single & multi-input + has_aux)
    x = torch.tensor([2.0, 3.0], device=device)
    v = torch.tensor([1.0, -1.0], device=device)
    y, dy = torch.func.jvp(lambda t: torch.stack([t[0] * t[0] + t[1], t[0] * t[1]]), (x,), (v,))
    assert np.allclose(y.detach().cpu().numpy(), [7.0, 6.0], atol=1e-5)
    assert np.allclose(dy.detach().cpu().numpy(), [3.0, 1.0], atol=1e-5)
    gy, gdy, aux = torch.func.jvp(
        lambda a, b: ((a * b).sum(), a + b),
        (torch.tensor([1.0, 2.0], device=device), torch.tensor([3.0, 4.0], device=device)),
        (torch.tensor([0.5, 1.0], device=device), torch.tensor([2.0, -0.5], device=device)),
        has_aux=True,
    )
    assert aux.tolist() == [4.0, 6.0]
    assert abs(float(gy.item()) - 11.0) < 1e-5 and abs(float(gdy.item()) - 6.5) < 1e-5


def test_batch5bc_surface_data_dist_optim_dynamo_and_jit():
    import torch._dynamo.utils as du
    import torch.distributed as dist
    import torch.distributions.constraints as constraints
    import torch.functional as TF
    import torch.nn.modules.sparse as sparse_mod
    from torch.utils.data import DataLoader, StackDataset, TensorDataset
    from torch.utils.data._utils import (
        collate as du_collate,
        python_exit_status as du_exit,
        signal_handling as du_sig,
    )
    from torch.utils.tensorboard import SummaryWriter

    # #302 CPU bfloat16 linear (normal & zero-row)
    w_bf = torch.randn(3, 4, dtype=torch.bfloat16)
    b_bf = torch.randn(3, dtype=torch.bfloat16)
    assert tuple(F.linear(torch.randn(2, 4, dtype=torch.bfloat16), w_bf, b_bf).shape) == (2, 3)
    assert tuple(F.linear(torch.randn(0, 4, dtype=torch.bfloat16), w_bf, b_bf).shape) == (0, 3)

    # #305 F.grad, #312 nn.modules.sparse, #325 torch.functional.F, #378 LSTM.flatten_parameters
    assert F.grad is nn.grad
    assert TF.F is F
    assert sparse_mod.Embedding is nn.Embedding
    assert nn.LSTM(4, 6).flatten_parameters() is None

    # #311 Optimizer.state setter
    p = nn.Parameter(torch.randn(3, 3))
    opt = torch.optim.Adam([p], lr=1e-2)
    (p * p).sum().backward()
    opt.step()
    assert len(opt.state) == 1
    opt.state = defaultdict(dict)
    assert len(opt.state) == 0

    # #301 StackDataset & #370 DataLoader.multiprocessing_context
    d1 = TensorDataset(torch.arange(4))
    d2 = TensorDataset(torch.arange(10, 14))
    assert int(StackDataset(d1, d2)[1][1][0].item()) == 11
    assert int(StackDataset(a=d1, b=d2)[2]["b"][0].item()) == 12
    assert isinstance(DataLoader.multiprocessing_context, property)
    dl = DataLoader(d1, batch_size=2, num_workers=1, multiprocessing_context="spawn")
    assert dl.multiprocessing_context is multiprocessing.get_context("spawn")
    dl.multiprocessing_context = None
    assert dl.multiprocessing_context is None

    # #308 Constraint.event_dim
    assert constraints.Constraint.event_dim == 0
    assert constraints.simplex.event_dim == 1
    assert constraints.lower_cholesky.event_dim == 2

    # #316 / #317 _dynamo.utils
    class _Obj:
        pass

    o = _Obj()
    du.object_setattr_ignore_descriptor(o, "k", 7)
    assert o.k == 7
    assert du.dict_keys_getitem({"x": 1, "y": 2}, 1) == "y"

    # #326 HashStore & #367 Backend.default_device_backend_map
    hs = dist.HashStore()
    hs.set("key", "val")
    assert hs.get("key") == b"val"
    assert dist.Backend.default_device_backend_map["cuda"] == "nccl"

    # #333 torch.random.default_generator
    assert torch.random.default_generator is torch.default_generator

    # #334 / #335 / #340-#343 DataLoader _utils
    assert torch.Tensor in du_collate.default_collate_fn_map
    assert tuple(du_collate.collate_tensor_fn([torch.tensor([1, 2]), torch.tensor([3, 4])]).shape) == (2, 2)
    assert du_exit.python_exit_status is False
    du_sig._set_SIGCHLD_handler()
    du_sig._set_worker_pids(99, (1, 2))
    du_sig._remove_worker_pids(99)

    # #371 torch.jit.isinstance & #376 SummaryWriter.add_embedding
    assert torch.jit.isinstance([1, 2], List[int]) is True
    assert torch.jit.isinstance([1, "x"], List[int]) is False
    assert torch.jit.isinstance({"a": 1}, Dict[str, int]) is True
    assert torch.jit.isinstance((1, "a"), Tuple[int, str]) is True
    assert torch.jit.isinstance(None, Optional[int]) is True
    assert hasattr(SummaryWriter, "add_embedding")
