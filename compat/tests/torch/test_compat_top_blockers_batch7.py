"""Regression tests for Batch 7 (#501-#843) PyTorch compatibility blockers.

Covers real CPU and CUDA execution for:
- Batch 7A: bool dims in tensor factories, Tensor.absolute/absolute_/relu_/resize_/cov/dim_order,
  torch.selu_/relu_/typename/sym_*/_standard_gamma/special.ndtri,
  torch.linalg.{lu_factor,lu_factor_ex,lu_solve} (batched, left/adjoint/out),
  torch._weight_int8pack_mm, torch.sparse_csr_tensor (2D & batched 3D),
  torch.autograd.functional.hvp, bmm(mat2=, out=), index_select(0-D index, out=),
  maximum/minimum(out=), cat(empty f32 + i64), unique(non-contig 3D, dim<0),
  tuple __getitem__ with 0-D bool tensors, and lgamma(int64).
- Batch 7B: F.max_pool3d (4D unbatched & D<=kernel_size with padding),
  F.max_unpool2d/3d (batched & unbatched), F.adaptive_avg_pool3d,
  torch.{adaptive_avg_pool1d,avg_pool1d}, torch._C._nn.{avg_pool2d,avg_pool3d},
  nn.{Dropout1d,LogSigmoid}, in-place F.{relu_,selu_,hardtanh_,celu_,leaky_relu_,elu_,rrelu_},
  nn.utils.parametrize.{_cache_enabled,cached}, nn.utils.fusion.fuse_linear_bn_weights + Tensor.rsqrt,
  nn.common_types, Distribution.has_enumerate_support, LogNormal.{scale,loc,expand},
  Beta.{concentration0,concentration1,expand}, Gamma/Uniform/Poisson.expand,
  constraints.{__all__,lower_triangular}, utils.clamp_probs,
  transforms.{AbsTransform,CorrCholeskyTransform,LowerCholeskyTransform,__all__},
  and biject_to/transform_to.
- Batch 7C: _worker_loop, torch.utils.checkpoint surface + _disable_dynamo +
  autograd._is_checkpoint_valid, post_localSGD_hook refusal contract,
  serialization.MAP_LOCATION, torch._tensor._rebuild_from_type_v2,
  torch._utils._element_size, ZIP-backed PyTorchFileReader, FX CodeGen/Graph.set_codegen/
  _get_qualified_name, _pytree.{treespec_loads,_broadcast_to_and_flatten},
  _python_dispatch._disable_current_modes, _subclasses.{UnsupportedFakeTensorException,
  FakeTensorMode.from_tensor}, _prims_common.{ELEMENTWISE_TYPE_PROMOTION_KIND,elementwise_dtypes},
  torch._C.{Size,_EnableTorchFunction,_functorch.is_functionaltensor},
  and OpOverload.{namespace,tags,has_kernel_for_dispatch_key}.
- Verified replay regressions: #514 sort(dim<0), #523 std_mean(dim=tuple, keepdim=True),
  #527 linalg.cholesky(out=), #531 Tensor.logdet, #560 F.one_hot(0d), #561 F.pad(0d, ()),
  #584 lgamma(0d), and #594 cdist.
"""

import io
import math
import queue
import threading
import zipfile

import numpy as np
import pytest
import torch
import torch.distributions as dist
import torch.distributions.constraints as constraints
import torch.distributions.transforms as transforms
import torch.distributions.utils as dist_utils
import torch.fx as fx
import torch.fx.graph as fx_graph
import torch.fx.node as fx_node
import torch.nn as nn
import torch.nn.common_types as common_types
import torch.nn.functional as F
import torch.nn.utils.fusion as fusion
import torch.nn.utils.parametrize as parametrize
import torch.serialization as ser
import torch.utils._python_dispatch as py_disp
import torch.utils._pytree as pytree
import torch.utils.checkpoint as ckpt
import torch.utils.data._utils.worker as worker_mod


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_batch7a_factories_tensor_methods_and_indexing(device):
    # #508 bool dims in shape factories while full() keeps bool fill value
    r = torch.rand(3, True, device=device)
    assert tuple(r.shape) == (3, 1) and r.device.type == device
    z = torch.zeros(2, False, device=device)
    assert tuple(z.shape) == (2, 0)
    o = torch.ones((2, True), device=device)
    assert tuple(o.shape) == (2, 1)
    e = torch.empty(True, 3, device=device)
    assert tuple(e.shape) == (1, 3)
    fl = torch.full((2, 3), True, device=device)
    assert fl.dtype == torch.bool and bool(fl.all().item())

    # #511 Tensor.absolute / absolute_, #513/#519 selu_ / relu_
    x = torch.tensor([-2.0, 3.0, -4.5], device=device)
    np.testing.assert_allclose(x.absolute().cpu().numpy(), [2.0, 3.0, 4.5], rtol=1e-6)
    x2 = x.clone()
    assert x2.absolute_() is x2
    np.testing.assert_allclose(x2.cpu().numpy(), [2.0, 3.0, 4.5], rtol=1e-6)

    a = torch.tensor([-1.0, 0.0, 2.0], device=device)
    assert a.relu_() is a
    np.testing.assert_allclose(a.cpu().numpy(), [0.0, 0.0, 2.0], rtol=1e-6)
    s = torch.tensor([-1.0, 0.0, 2.0], device=device)
    s_ref = F.selu(s.clone())
    assert torch.selu_(s) is s
    np.testing.assert_allclose(s.cpu().numpy(), s_ref.cpu().numpy(), atol=1e-5)

    # #530 Tensor.resize_ & #834 Tensor.dim_order & #549 Tensor.cov
    tr = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    assert tr.resize_(2, 2) is tr and tuple(tr.shape) == (2, 2)
    tr.resize_((3, 2))
    assert tuple(tr.shape) == (3, 2) and float(tr[1, 1].item()) == 4.0
    tr.resize_(2)
    assert tuple(tr.shape) == (2,) and float(tr[1].item()) == 2.0

    td = torch.empty(2, 3, 4, device=device)
    assert td.dim_order() == (0, 1, 2)
    assert td.transpose(1, 2).dim_order() == (0, 2, 1)

    xc = torch.tensor([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]], device=device).t()
    np.testing.assert_allclose(xc.cov().cpu().numpy(), torch.cov(xc).cpu().numpy(), atol=1e-5)

    # #562 cat([empty f32, i64]) promotes dtype across empty inputs
    ce = torch.cat(
        [
            torch.empty(0, 2, dtype=torch.float32, device=device),
            torch.ones(2, 2, dtype=torch.int64, device=device),
        ],
        dim=0,
    )
    assert ce.dtype == torch.float32 and tuple(ce.shape) == (2, 2)

    # #595 unique(non-contig 3D, dim<0)
    u3 = torch.tensor([[[1, 2], [1, 2]], [[3, 4], [3, 4]]], device=device)
    uq, _ = torch.unique(u3, dim=-2, return_inverse=True)
    assert tuple(uq.shape) == (2, 1, 2)

    # #596 tuple __getitem__ with 0-D bool tensor
    t1 = torch.tensor([10.0, 20.0, 30.0], device=device)
    bt = torch.tensor(True, device=device)
    bf = torch.tensor(False, device=device)
    g1 = t1[bt, 1]
    assert tuple(g1.shape) == (1,) and float(g1[0].item()) == 20.0
    assert tuple(t1[bf, 1].shape) == (0,)
    g_sl = t1[bt, 1:3]
    assert tuple(g_sl.shape) == (1, 2)
    np.testing.assert_allclose(g_sl[0].cpu().numpy(), [20.0, 30.0])
    assert tuple(t1[bf, 1:3].shape) == (0, 2)


@pytest.mark.parametrize("device", _DEVICES)
def test_batch7a_linalg_sparse_math_and_hvp(device):
    # #515/#516 linalg.lu_factor / lu_factor_ex / lu_solve
    A = torch.tensor([[3.0, 1.0, 2.0], [6.0, 3.0, 4.0], [3.0, 1.0, 5.0]], device=device)
    B = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device=device)
    LU, piv = torch.linalg.lu_factor(A)
    X = torch.linalg.lu_solve(LU, piv, B)
    np.testing.assert_allclose((A @ X).cpu().numpy(), B.cpu().numpy(), atol=1e-4)

    X_adj = torch.linalg.lu_solve(LU, piv, B, adjoint=True)
    np.testing.assert_allclose((A.transpose(-2, -1) @ X_adj).cpu().numpy(), B.cpu().numpy(), atol=1e-4)

    B_right = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device)
    X_right = torch.linalg.lu_solve(LU, piv, B_right, left=False)
    np.testing.assert_allclose((X_right @ A).cpu().numpy(), B_right.cpu().numpy(), atol=1e-4)

    Ab = torch.stack([A, A + torch.eye(3, device=device) * 2.0], dim=0)
    Bb = torch.stack([B, B * 0.5], dim=0)
    LUb, pivb, info = torch.linalg.lu_factor_ex(Ab)
    assert tuple(info.shape) == (2,) and int(info.abs().sum().item()) == 0
    Xb = torch.linalg.lu_solve(LUb, pivb, Bb)
    np.testing.assert_allclose(torch.matmul(Ab, Xb).cpu().numpy(), Bb.cpu().numpy(), atol=1e-4)

    # #522 _weight_int8pack_mm
    A_mm = torch.randn(4, 6, device=device)
    B_i8 = torch.randint(-8, 8, (5, 6), dtype=torch.int8, device=device)
    scales = torch.rand(5, device=device) + 0.1
    got_mm = torch._weight_int8pack_mm(A_mm, B_i8, scales)
    ref_mm = (A_mm @ B_i8.to(A_mm.dtype).t()) * scales
    np.testing.assert_allclose(got_mm.cpu().numpy(), ref_mm.cpu().numpy(), atol=1e-4)

    # #524 sparse_csr_tensor (2D & batched 3D)
    csr = torch.sparse_csr_tensor(
        torch.tensor([0, 2, 4], device=device),
        torch.tensor([0, 1, 0, 1], device=device),
        torch.tensor([1.0, 2.0, 3.0, 4.0], device=device),
        size=(2, 3),
        device=device,
    )
    assert csr.layout == torch.sparse_csr
    np.testing.assert_allclose(csr.to_dense().cpu().numpy(), [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]])

    csr3 = torch.sparse_csr_tensor(
        torch.tensor([[0, 1, 2], [0, 1, 2]], device=device),
        torch.tensor([[0, 2], [1, 0]], device=device),
        torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device),
        size=(2, 2, 3),
        device=device,
    )
    d3 = csr3.to_dense()
    assert tuple(d3.shape) == (2, 2, 3)
    assert float(d3[0, 1, 2].item()) == 6.0 and float(d3[1, 0, 1].item()) == 7.0

    # #525 autograd.functional.hvp
    val_h, hvp_out = torch.autograd.functional.hvp(
        lambda t: (t ** 3).sum(),
        torch.tensor([1.0, 2.0, 3.0], device=device),
        torch.tensor([0.5, -1.0, 2.0], device=device),
    )
    np.testing.assert_allclose(val_h.cpu().numpy(), 36.0, atol=1e-4)
    np.testing.assert_allclose(hvp_out.cpu().numpy(), [3.0, -12.0, 36.0], atol=1e-4)

    # #526 bmm(mat2=, out=), #528 index_select(0-D index, out=), #529 maximum/minimum(out=)
    m1 = torch.randn(2, 3, 4, device=device)
    m2 = torch.randn(2, 4, 5, device=device)
    b_out = torch.empty((1,), device=device)
    assert torch.bmm(input=m1, mat2=m2, out=b_out) is b_out
    np.testing.assert_allclose(b_out.cpu().numpy(), torch.bmm(m1, m2).cpu().numpy(), atol=1e-4)

    t_is = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    idx0 = torch.tensor(1, dtype=torch.int64, device=device)
    out_is = torch.empty((1,), device=device)
    assert torch.index_select(t_is, dim=1, index=idx0, out=out_is) is out_is
    assert tuple(out_is.shape) == (3, 1)
    np.testing.assert_allclose(out_is[:, 0].cpu().numpy(), t_is[:, 1].cpu().numpy())

    u = torch.tensor([1.0, 5.0, -2.0], device=device)
    v = torch.tensor([3.0, 2.0, -4.0], device=device)
    out_m = torch.empty((1,), device=device)
    assert torch.maximum(u, v, out=out_m) is out_m
    np.testing.assert_allclose(out_m.cpu().numpy(), [3.0, 5.0, -2.0])
    out_min = torch.empty((1,), device=device)
    assert torch.minimum(u, v, out=out_min) is out_min
    np.testing.assert_allclose(out_min.cpu().numpy(), [1.0, 2.0, -4.0])

    # #550 ndtri, #585 _standard_gamma, #598 lgamma(int64)
    nd = torch.special.ndtri(torch.tensor([0.1, 0.5, 0.9], device=device))
    np.testing.assert_allclose(nd.cpu().numpy(), [-1.2815516, 0.0, 1.2815516], atol=1e-4)
    sg = torch._standard_gamma(torch.tensor([1.0, 2.5, 5.0], device=device))
    assert tuple(sg.shape) == (3,) and bool((sg > 0).all().item())
    lg = torch.lgamma(torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device))
    assert lg.dtype == torch.float32
    np.testing.assert_allclose(lg.cpu().numpy(), [0.0, 0.0, math.log(2.0), math.log(6.0)], atol=1e-4)

    # Verified replay regressions (#514, #523, #527, #531, #560, #561, #584, #594)
    sv, _ = torch.sort(torch.tensor([[3.0, 1.0], [4.0, 2.0]], device=device), dim=-1)
    np.testing.assert_allclose(sv.cpu().numpy(), [[1.0, 3.0], [2.0, 4.0]])
    s_std, s_mean = torch.std_mean(torch.ones(2, 3, 4, device=device), dim=(1, 2), keepdim=True)
    assert tuple(s_std.shape) == (2, 1, 1) and tuple(s_mean.shape) == (2, 1, 1)
    spd = torch.tensor([[4.0, 1.0], [1.0, 3.0]], device=device)
    chol_out = torch.empty((2, 2), device=device)
    assert torch.linalg.cholesky(spd, out=chol_out) is chol_out
    np.testing.assert_allclose((chol_out @ chol_out.t()).cpu().numpy(), spd.cpu().numpy(), atol=1e-4)
    np.testing.assert_allclose(spd.logdet().cpu().numpy(), math.log(11.0), atol=1e-4)
    oh0 = F.one_hot(torch.tensor(2, dtype=torch.int64, device=device), num_classes=4)
    assert tuple(oh0.shape) == (4,) and int(oh0[2].item()) == 1
    p0 = F.pad(torch.tensor(5.0, device=device), ())
    assert tuple(p0.shape) == () and float(p0.item()) == 5.0
    lg0 = torch.lgamma(torch.tensor(4.0, device=device))
    assert tuple(lg0.shape) == () and abs(float(lg0.item()) - math.log(6.0)) < 1e-4
    cd = torch.cdist(torch.zeros(2, 3, device=device), torch.ones(4, 3, device=device))
    assert tuple(cd.shape) == (2, 4)


@pytest.mark.parametrize("device", _DEVICES)
def test_batch7b_pooling_nn_and_distributions(device):
    # #554/#555 F.max_pool3d 4D unbatched including D=1 < kernel_size=3 with padding=1
    assert tuple(F.max_pool3d(torch.randn(1, 1, 8, 8, device=device), 3, stride=1, padding=1).shape) == (1, 1, 8, 8)
    assert tuple(F.max_pool3d(torch.randn(2, 1, 8, 8, device=device), 3, stride=1, padding=1).shape) == (2, 1, 8, 8)
    p4, idx4 = F.max_pool3d(torch.randn(2, 4, 4, 4, device=device), 2, return_indices=True)
    assert tuple(p4.shape) == (2, 2, 2, 2) and tuple(idx4.shape) == (2, 2, 2, 2)

    # #520 F.max_unpool2d & #517 F.max_unpool3d
    x2d = torch.arange(1, 17, dtype=torch.float32, device=device).reshape(1, 1, 4, 4)
    v2, i2 = F.max_pool2d(x2d, 2, stride=2, return_indices=True)
    u2 = F.max_unpool2d(v2, i2, 2, stride=2)
    assert tuple(u2.shape) == (1, 1, 4, 4) and float(u2[0, 0, 1, 1].item()) == 6.0
    assert tuple(F.max_unpool2d(v2[0], i2[0], 2, stride=2).shape) == (1, 4, 4)

    x3d = torch.arange(1, 65, dtype=torch.float32, device=device).reshape(1, 1, 4, 4, 4)
    v3, i3 = F.max_pool3d(x3d, 2, stride=2, return_indices=True)
    u3 = F.max_unpool3d(v3, i3, 2, stride=2)
    assert tuple(u3.shape) == (1, 1, 4, 4, 4) and float(u3.sum().item()) == float(v3.sum().item())
    assert tuple(F.max_unpool3d(v3[0], i3[0], 2, stride=2).shape) == (1, 4, 4, 4)

    # #832 F.adaptive_avg_pool3d, #825 torch.adaptive_avg_pool1d, #652 torch.avg_pool1d, #676/#767 _C._nn
    a3 = F.adaptive_avg_pool3d(torch.ones(2, 3, 4, 4, 4, device=device) * 2.5, (2, 1, 2))
    assert tuple(a3.shape) == (2, 3, 2, 1, 2)
    assert tuple(F.adaptive_avg_pool3d(torch.ones(3, 4, 4, 4, device=device), (None, 2, 2)).shape) == (3, 4, 2, 2)
    assert tuple(torch.adaptive_avg_pool1d(torch.ones(2, 3, 8, device=device), 4).shape) == (2, 3, 4)
    assert tuple(torch.avg_pool1d(torch.ones(1, 1, 8, device=device), 2).shape) == (1, 1, 4)
    assert tuple(torch._C._nn.avg_pool2d(torch.ones(1, 2, 4, 4, device=device), (2, 2), (2, 2)).shape) == (1, 2, 2, 2)
    assert tuple(torch._C._nn.avg_pool3d(torch.ones(1, 2, 4, 4, 4, device=device), (2, 2, 2), (2, 2, 2)).shape) == (1, 2, 2, 2, 2)

    # #640 nn.LogSigmoid, #829 nn.Dropout1d, in-place F activations, #632 fuse_linear_bn_weights + Tensor.rsqrt
    x_act = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], device=device)
    np.testing.assert_allclose(nn.LogSigmoid()(x_act).cpu().numpy(), F.logsigmoid(x_act).cpu().numpy(), atol=1e-5)
    d1 = nn.Dropout1d(p=0.5)
    d1.eval()
    x_d1 = torch.randn(2, 4, 6, device=device)
    np.testing.assert_allclose(d1(x_d1).cpu().numpy(), x_d1.cpu().numpy())
    d1.train()
    assert tuple(d1(x_d1).shape) == (2, 4, 6)

    for fn, ref_fn in (
        (F.relu_, F.relu),
        (F.selu_, F.selu),
        (F.hardtanh_, F.hardtanh),
        (F.celu_, F.celu),
        (F.leaky_relu_, F.leaky_relu),
        (F.elu_, F.elu),
        (F.rrelu_, F.rrelu),
    ):
        t_in = x_act.clone()
        expected = ref_fn(x_act.clone())
        assert fn(t_in) is t_in
        np.testing.assert_allclose(t_in.cpu().numpy(), expected.cpu().numpy(), atol=1e-5)

    lin = nn.Linear(4, 3).to(device)
    bn = nn.BatchNorm1d(3).to(device)
    lin.eval()
    bn.eval()
    x_f = torch.randn(5, 4, device=device)
    fw, fb = fusion.fuse_linear_bn_weights(
        lin.weight, lin.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias
    )
    np.testing.assert_allclose(F.linear(x_f, fw, fb).cpu().numpy(), bn(lin(x_f)).cpu().numpy(), atol=1e-4)
    np.testing.assert_allclose(torch.tensor([4.0, 16.0], device=device).rsqrt().cpu().numpy(), [0.5, 0.25], atol=1e-5)

    # Distributions: properties, expand, clamp_probs, transforms, biject_to/transform_to
    ln = dist.LogNormal(torch.tensor(0.0, device=device), torch.tensor(1.0, device=device))
    assert float(ln.scale.item()) == 1.0 and ln.expand((2, 3)).batch_shape == (2, 3)
    be = dist.Beta(torch.tensor(2.0, device=device), torch.tensor(3.0, device=device))
    assert float(be.concentration1.item()) == 2.0 and float(be.concentration0.item()) == 3.0
    assert be.expand((2, 4)).batch_shape == (2, 4)
    assert dist.Gamma(torch.tensor(2.0, device=device), torch.tensor(1.5, device=device)).expand((3, 2)).batch_shape == (3, 2)
    assert dist.Uniform(torch.tensor(0.0, device=device), torch.tensor(2.0, device=device)).expand((2, 3)).batch_shape == (2, 3)
    assert dist.Poisson(torch.tensor(3.0, device=device)).expand((2, 5)).batch_shape == (2, 5)

    cp = dist_utils.clamp_probs(torch.tensor([0.0, 0.5, 1.0], device=device))
    assert float(cp[0].item()) > 0.0 and float(cp[2].item()) < 1.0
    np.testing.assert_allclose(
        transforms.AbsTransform()(torch.tensor([-3.0, 2.0], device=device)).cpu().numpy(),
        [3.0, 2.0],
    )
    cc = transforms.CorrCholeskyTransform()
    x_cc = torch.tensor([[0.2, -0.5, 0.7], [-0.3, 0.4, -0.2]], device=device)
    L_cc = cc(x_cc)
    assert tuple(L_cc.shape) == (2, 3, 3)
    assert bool(constraints.lower_triangular.check(L_cc).all().item())
    corr_diag = torch.diagonal(torch.matmul(L_cc, L_cc.transpose(-2, -1)), dim1=-2, dim2=-1)
    np.testing.assert_allclose(corr_diag.cpu().numpy(), np.ones((2, 3)), atol=1e-4)
    np.testing.assert_allclose(cc.inv(L_cc).cpu().numpy(), x_cc.cpu().numpy(), atol=1e-4)
    assert tuple(cc.log_abs_det_jacobian(x_cc, L_cc).shape) == (2,)
    assert isinstance(dist.biject_to(constraints.corr_cholesky), transforms.CorrCholeskyTransform)
    np.testing.assert_allclose(
        dist.transform_to(constraints.greater_than(2.0))(torch.tensor(0.0, device=device)).cpu().numpy(),
        3.0,
        atol=1e-5,
    )


def test_batch7c_checkpoint_serialization_fx_pytree_and_runtime_surfaces():
    # Static surface parity across Batch 7A/7B/7C
    assert torch.typename(torch.zeros(2)) == "torch.FloatTensor"
    assert torch.sym_int(3.9) == 3 and torch.sym_float(2) == 2.0
    assert torch.sym_min(3, 5) == 3 and torch.sym_max(3, 5) == 5
    assert abs(torch.sym_sqrt(9) - 3.0) < 1e-6
    assert torch.sym_not(True) is False and torch.sym_ite(True, 1, 2) == 1

    assert hasattr(common_types, "_size_1_t") and hasattr(common_types, "_ratio_3_t")
    assert parametrize._cache_enabled == 0
    with parametrize.cached():
        assert parametrize._cache_enabled == 1
    assert parametrize._cache_enabled == 0

    assert hasattr(dist.LogNormal, "scale") and hasattr(dist.Beta, "concentration0")
    assert hasattr(dist.Beta, "concentration1")
    assert dist.Distribution.has_enumerate_support is False
    assert dist.Bernoulli.has_enumerate_support is True
    assert "lower_triangular" in constraints.__all__
    assert "CorrCholeskyTransform" in transforms.__all__ and "AbsTransform" in transforms.__all__

    # #505 _worker_loop
    iq, dq = queue.Queue(), queue.Queue()
    done = threading.Event()
    iq.put((0, [0, 2]))
    iq.put(None)
    worker_mod._worker_loop(
        torch.utils.data.dataloader._DatasetKind.Map, [10, 20, 30], iq, dq, done, True, lambda b: sum(b), False,
        0, None, 0, 1, False, None,
    )
    assert dq.get_nowait() == (0, 40)

    # #535-#548 checkpoint, #541 _disable_dynamo, #543 autograd._is_checkpoint_valid
    assert ckpt._DEFAULT_DETERMINISM_MODE == "default"
    assert ckpt.DefaultDeviceType.get_device_type() == "cuda"
    assert ckpt._get_device_module("cpu") is torch.cpu
    g_kw, c_kw = ckpt._get_autocast_kwargs("cuda")
    assert "enabled" in g_kw and "dtype" in c_kw
    x_req = torch.tensor([1.0, 2.0], requires_grad=True)
    det = ckpt.detach_variable((x_req, 7))
    assert det[0].requires_grad is True and det[1] == 7
    np.testing.assert_allclose(
        ckpt.CheckpointFunction.apply(lambda t: t * 3.0, True, x_req).detach().cpu().numpy(),
        [3.0, 6.0],
    )
    assert torch.autograd._is_checkpoint_valid() is True

    @torch._disable_dynamo
    def _f1(v):
        return v + 1

    @torch._disable_dynamo(recursive=False)
    def _f2(v):
        return v + 2

    assert _f1(4) == 5 and _f2(4) == 6

    # #556/#557 post_localSGD_hook honest refusal
    import torch.distributed.algorithms.ddp_comm_hooks.post_localSGD_hook as pl_sgd

    with pytest.raises(NotImplementedError):
        pl_sgd.PostLocalSGDState(None, 0)
    with pytest.raises(NotImplementedError):
        pl_sgd.post_localSGD_hook(None, None)

    # #576, #588-#592 serialization / _tensor / _utils / PyTorchFileReader
    assert hasattr(ser, "MAP_LOCATION")
    assert torch._utils._element_size(torch.float32) == 4
    assert torch._utils._element_size(torch.int64) == 8
    rebuilt = torch._tensor._rebuild_from_type_v2(
        lambda vals: torch.tensor(vals), torch.Tensor, ([1.0, 2.0],), None
    )
    np.testing.assert_allclose(rebuilt.cpu().numpy(), [1.0, 2.0])

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/version", b"3\n")
        zf.writestr("archive/data/0", np.array([1.5, -2.5, 3.0], dtype=np.float32).tobytes())
    buf.seek(0)
    with torch.PyTorchFileReader(buf) as reader:
        assert reader.version() == 3
        assert reader.has_record("data/0")
        assert len(reader.get_record("data/0")) == 12
        assert reader.get_storage_from_record("data/0", 3, torch.float32) is not None

    # #840/#764/#625 FX CodeGen / Graph.set_codegen / _get_qualified_name
    g = fx.Graph()
    cg = fx_graph.CodeGen()
    g.set_codegen(cg)
    assert g._codegen is cg
    assert fx_node._get_qualified_name(len) == "builtins.len"

    # #624/#751 _pytree, #602 _python_dispatch, #651/#836 _subclasses, #807/#813 _prims_common
    sample = {"a": [1, 2], "b": (3,)}
    leaves, spec = pytree.tree_flatten(sample)
    loaded = pytree.treespec_loads(pytree.treespec_dumps(spec))
    assert pytree.tree_unflatten(leaves, loaded) == sample
    assert pytree._broadcast_to_and_flatten({"a": 10, "b": 20}, spec) == [10, 10, 20]
    assert pytree._broadcast_to_and_flatten([1, 2], spec) is None

    with py_disp._disable_current_modes():
        pass

    assert issubclass(torch._subclasses.UnsupportedFakeTensorException, RuntimeError)
    t_ft = torch.zeros(2, 3)
    mode = torch._subclasses.FakeTensorMode()
    assert mode.is_our_fake(mode.from_tensor(t_ft))

    from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND, elementwise_dtypes

    c_dt, r_dt = elementwise_dtypes(
        torch.tensor([1], dtype=torch.int64),
        type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    )
    assert c_dt == torch.float32 and r_dt == torch.float32

    # #639/#685/#827 torch._C & #835/#839/#841 OpOverload
    assert torch._C.Size is torch.Size
    with torch._C.DisableTorchFunctionSubclass():
        with torch._C._EnableTorchFunction():
            pass
    assert torch._C._functorch.is_functionaltensor(t_ft) is False

    OpOverload = torch._ops.OpOverload
    assert hasattr(OpOverload, "namespace") and hasattr(OpOverload, "tags")
    assert hasattr(OpOverload, "has_kernel_for_dispatch_key")
    op_aten = torch.ops.aten.add.Tensor
    assert op_aten.namespace == "aten" and op_aten.tags == ()
    assert op_aten.has_kernel_for_dispatch_key("CPU") is True
