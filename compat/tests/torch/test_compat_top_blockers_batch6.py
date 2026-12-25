"""Regression tests for Batch 6 (#401-#500) PyTorch compatibility blockers.

Covers real CPU and CUDA execution for:
- Batch 6A: torch.reciprocal(out=), torch.var_mean/std_mean (keepdim/unbiased/correction),
  F.interpolate with float tuple/list scale_factor (nearest/bilinear/bicubic),
  torch.distributions.exponential.Exponential, torch.special.erfinv,
  Bernoulli.probs/logits/variance/expand, torch.fmax/fmin,
  Distribution.{mean,variance,mode}, torch.mean(list[int], dtype=),
  0-D Tensor.mean(dim=0/-1), Categorical/OneHotCategorical.expand,
  0-D torch.where, plus verified regressions (#441 sort dim<0, #442 eq out=,
  #452 1D@3D matmul, #486 empty-slice setitem).
- Batch 6B: torch._environment.is_fbcode, FakeTensorMode.is_our_fake,
  F.adaptive_avg_pool1d, nn.PoissonNLLLoss, CheckpointWrapper,
  torch.fx._symbolic_trace.is_fx_symbolic_tracing, torch.fx.graph._Namespace,
  torch.fx.proxy._COPY_META_FIELDS, torch._prims_common.{compute_required_storage_length,
  is_integer_dtype}, torch.utils.{_ordered_set.OrderedSet, weak.WeakIdKeyDictionary,
  _device._device_constructors, _thunk.Thunk}, torch.version.xpu,
  torch._C.{_DisableAutocast, _DisableTorchDispatch}, and
  torch.autograd.profiler._is_profiler_enabled.
"""

import gc
import keyword
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_reciprocal_out_and_int_promotion(device):
    x = torch.tensor([2.0, 4.0, -0.5], dtype=torch.float32, device=device)
    out = torch.empty(1, dtype=torch.float32, device=device)
    res = torch.reciprocal(x, out=out)
    assert res is out
    assert out.device.type == device
    np.testing.assert_allclose(out.cpu().numpy(), [0.5, 0.25, -2.0], rtol=1e-6)

    x64 = torch.tensor([[2.0, 5.0]], dtype=torch.float64, device=device)
    out64 = torch.empty(1, 2, dtype=torch.float64, device=device)
    torch.reciprocal(x64, out=out64)
    np.testing.assert_allclose(out64.cpu().numpy(), [[0.5, 0.2]], rtol=1e-12)

    xi = torch.tensor([2, 4], dtype=torch.int64, device=device)
    ri = torch.reciprocal(xi)
    assert ri.dtype == torch.float32
    np.testing.assert_allclose(ri.cpu().numpy(), [0.5, 0.25], rtol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
def test_var_mean_and_std_mean_semantics(device):
    t = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]],
        dtype=torch.float32,
        device=device,
    )
    v, m = torch.var_mean(t, dim=-1, keepdim=True, unbiased=True)
    assert tuple(v.shape) == (2, 1) and tuple(m.shape) == (2, 1)
    assert v.device.type == device and m.device.type == device
    np.testing.assert_allclose(m.cpu().numpy(), [[2.5], [5.0]], rtol=1e-5)
    np.testing.assert_allclose(v.cpu().numpy(), [[5.0 / 3.0], [20.0 / 3.0]], rtol=1e-5)

    vb, mb = torch.var_mean(t, dim=-1, keepdim=True, unbiased=False)
    np.testing.assert_allclose(vb.cpu().numpy(), [[1.25], [5.0]], rtol=1e-5)
    np.testing.assert_allclose(mb.cpu().numpy(), [[2.5], [5.0]], rtol=1e-5)

    vc, _ = torch.var_mean(t, dim=-1, keepdim=True, correction=2)
    np.testing.assert_allclose(vc.cpu().numpy(), [[2.5], [10.0]], rtol=1e-5)

    s, ms = torch.std_mean(t, dim=-1, keepdim=True, unbiased=True)
    assert tuple(s.shape) == (2, 1) and tuple(ms.shape) == (2, 1)
    np.testing.assert_allclose(s.cpu().numpy(), np.sqrt([[5.0 / 3.0], [20.0 / 3.0]]), rtol=1e-5)

    t1 = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device)
    v1, m1 = torch.var_mean(t1, dim=-1, keepdim=True, unbiased=True)
    assert tuple(v1.shape) == (1,) and tuple(m1.shape) == (1,)

    va, ma = torch.var_mean(t, keepdim=True)
    assert tuple(va.shape) == (1, 1) and tuple(ma.shape) == (1, 1)


@pytest.mark.parametrize("device", _DEVICES)
def test_interpolate_float_tuple_and_list_scale_factor(device):
    img = torch.arange(1, 25, dtype=torch.float32, device=device).reshape(1, 1, 4, 6)
    for mode in ("nearest", "bilinear", "bicubic"):
        for sf in ((1.5, 0.5), [0.75, 1.25], (1.3, 1.7)):
            exp_h, exp_w = math.floor(4 * sf[0]), math.floor(6 * sf[1])
            kw = {"mode": mode, "scale_factor": sf}
            if mode != "nearest":
                kw["align_corners"] = False
            y = F.interpolate(img, **kw)
            assert tuple(y.shape) == (1, 1, exp_h, exp_w)
            assert y.device.type == device
            if mode != "nearest":
                y_ac = F.interpolate(img, mode=mode, scale_factor=sf, align_corners=True)
                assert tuple(y_ac.shape) == (1, 1, exp_h, exp_w)
                y_rsf = F.interpolate(
                    img,
                    mode=mode,
                    scale_factor=sf,
                    align_corners=False,
                    recompute_scale_factor=True,
                )
                assert tuple(y_rsf.shape) == (1, 1, exp_h, exp_w)
    # Fractional scale on nearest-exact still preserves its explicit refusal contract.
    with pytest.raises(NotImplementedError, match="integer scale_factor only"):
        F.interpolate(img, scale_factor=(1.5, 0.5), mode="nearest-exact")


@pytest.mark.parametrize("device", _DEVICES)
def test_fmax_fmin_and_special_erfinv(device):
    a = torch.tensor([1.0, float("nan"), 3.0, float("nan")], dtype=torch.float32, device=device)
    b = torch.tensor([2.0, 5.0, float("nan"), float("nan")], dtype=torch.float32, device=device)
    fm = torch.fmax(a, b)
    assert fm.device.type == device
    assert fm[0].item() == 2.0 and fm[1].item() == 5.0 and fm[2].item() == 3.0
    assert math.isnan(fm[3].item())

    fmn = torch.fmin(a, b)
    assert fmn[0].item() == 1.0 and fmn[1].item() == 5.0 and fmn[2].item() == 3.0
    assert math.isnan(fmn[3].item())

    out = torch.empty(1, dtype=torch.float32, device=device)
    assert torch.fmax(a, b, out=out) is out
    assert out[1].item() == 5.0

    s_out = torch.fmax(
        torch.tensor(float("nan"), dtype=torch.float32, device=device),
        torch.tensor(7.0, dtype=torch.float32, device=device),
    )
    assert s_out.ndim == 0 and s_out.item() == 7.0

    u = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float32, device=device)
    ei = torch.special.erfinv(u)
    assert ei.device.type == device
    np.testing.assert_allclose(torch.erf(ei).cpu().numpy(), u.cpu().numpy(), atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_distributions_exponential_bernoulli_categorical_and_base(device):
    from torch.distributions.exponential import Exponential

    assert Exponential is torch.distributions.Exponential
    ed = Exponential(torch.tensor([2.0, 4.0], dtype=torch.float32, device=device))
    np.testing.assert_allclose(ed.mean.cpu().numpy(), [0.5, 0.25], rtol=1e-5)
    np.testing.assert_allclose(ed.variance.cpu().numpy(), [0.25, 0.0625], rtol=1e-5)
    assert tuple(ed.expand((3, 2)).batch_shape) == (3, 2)

    assert hasattr(torch.distributions.Distribution, "mean")
    assert hasattr(torch.distributions.Distribution, "variance")
    assert hasattr(torch.distributions.Distribution, "mode")

    assert hasattr(torch.distributions.Bernoulli, "probs")
    assert hasattr(torch.distributions.Bernoulli, "logits")
    bd = torch.distributions.Bernoulli(probs=torch.tensor([0.2, 0.8], device=device))
    np.testing.assert_allclose(bd.probs.cpu().numpy(), [0.2, 0.8], rtol=1e-5)
    np.testing.assert_allclose(bd.variance.cpu().numpy(), [0.16, 0.16], rtol=1e-5)
    bde = bd.expand((3, 2))
    assert tuple(bde.batch_shape) == (3, 2) and tuple(bde.probs.shape) == (3, 2)

    assert hasattr(torch.distributions.Categorical, "expand")
    cat = torch.distributions.Categorical(probs=torch.tensor([0.1, 0.3, 0.6], device=device))
    cat_e = cat.expand((2, 4))
    assert tuple(cat_e.batch_shape) == (2, 4) and tuple(cat_e.probs.shape) == (2, 4, 3)
    assert tuple(cat_e.sample().shape) == (2, 4)

    oh = torch.distributions.OneHotCategorical(probs=torch.tensor([0.2, 0.8], device=device))
    oh_e = oh.expand((3,))
    assert tuple(oh_e.batch_shape) == (3,) and tuple(oh_e.probs.shape) == (3, 2)


@pytest.mark.parametrize("device", _DEVICES)
def test_mean_list_dtype_0d_scalar_and_0d_where(device):
    x4 = torch.arange(24, dtype=torch.float32, device=device).reshape(2, 3, 2, 2)
    m4 = torch.mean(x4, [1, 2], dtype=torch.float64)
    assert m4.dtype == torch.float64
    assert tuple(m4.shape) == (2, 2)
    assert m4.device.type == device
    np.testing.assert_allclose(
        m4.cpu().numpy(), x4.cpu().numpy().astype(np.float64).mean(axis=(1, 2))
    )

    s0 = torch.tensor(3.5, dtype=torch.float32, device=device)
    for d in (0, -1):
        sm = s0.mean(dim=d)
        assert sm.ndim == 0 and sm.item() == 3.5 and sm.device.type == device
    assert s0.mean(dim=0, keepdim=True).ndim == 0
    with pytest.raises(IndexError):
        s0.mean(dim=1)

    c0 = torch.tensor(True, device=device)
    a0 = torch.tensor(1.5, dtype=torch.float32, device=device)
    b0 = torch.tensor(2.5, dtype=torch.float32, device=device)
    w1 = torch.where(c0, a0, b0)
    assert w1.ndim == 0 and w1.item() == 1.5 and w1.dtype == torch.float32 and w1.device.type == device
    w2 = torch.where(torch.tensor(False, device=device), a0, float("inf"))
    assert w2.ndim == 0 and math.isinf(w2.item()) and w2.dtype == torch.float32 and w2.device.type == device
    w3 = torch.where(c0, torch.tensor(1.5, dtype=torch.float64, device=device), 2)
    assert w3.ndim == 0 and w3.dtype == torch.float64 and w3.item() == 1.5
    w4 = torch.where(c0, 3, 4)
    assert w4.ndim == 0 and w4.dtype == torch.int64 and w4.item() == 3 and w4.device.type == device


@pytest.mark.parametrize("device", _DEVICES)
def test_verified_core_regressions_sort_eq_matmul_empty_setitem(device):
    # #441 Tensor.sort(dim<0)
    x4 = torch.randn(1, 2, 3, 2, dtype=torch.float32, device=device)
    vals, idx = x4.sort(dim=-1, descending=True)
    assert tuple(vals.shape) == (1, 2, 3, 2) and tuple(idx.shape) == (1, 2, 3, 2)

    # #442 torch.eq(out=)
    xe = torch.tensor([1.0, 2.0, 3.0], device=device)
    out_b = torch.empty(3, dtype=torch.bool, device=device)
    assert torch.eq(xe, 2, out=out_b) is out_b
    np.testing.assert_array_equal(out_b.cpu().numpy(), [False, True, False])

    # #452 1D @ 3D matmul (float64)
    a1 = torch.randn(4, dtype=torch.float64, device=device)
    b3 = torch.randn(2, 4, 5, dtype=torch.float64, device=device)
    prod = a1 @ b3
    assert tuple(prod.shape) == (2, 5) and prod.dtype == torch.float64
    np.testing.assert_allclose(
        prod.cpu().numpy(), np.matmul(a1.cpu().numpy(), b3.cpu().numpy()), rtol=1e-10
    )

    # #486 empty stepped slice assignment
    dst = torch.zeros(3, 1, 2, 1, dtype=torch.float32, device=device)
    dst[..., 1::2] = torch.zeros(3, 1, 2, 0, dtype=torch.float32, device=device)
    assert tuple(dst.shape) == (3, 1, 2, 1)


@pytest.mark.parametrize("device", _DEVICES)
def test_adaptive_avg_pool1d_poisson_nll_loss_and_checkpoint_wrapper(device):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
        checkpoint_wrapper,
    )

    x3 = torch.arange(1, 13, dtype=torch.float32, device=device).reshape(1, 2, 6).requires_grad_(True)
    y3 = F.adaptive_avg_pool1d(x3, 3)
    assert tuple(y3.shape) == (1, 2, 3) and y3.device.type == device
    np.testing.assert_allclose(
        y3.detach().cpu().numpy(), [[[1.5, 3.5, 5.5], [7.5, 9.5, 11.5]]], rtol=1e-5
    )
    y3.sum().backward()
    assert x3.grad is not None and x3.grad.device.type == device

    x2 = torch.arange(1, 7, dtype=torch.float32, device=device).reshape(2, 3)
    y2 = F.adaptive_avg_pool1d(x2, (1,))
    assert tuple(y2.shape) == (2, 1)
    np.testing.assert_allclose(y2.cpu().numpy(), [[2.0], [5.0]], rtol=1e-5)

    loss_fn = nn.PoissonNLLLoss(log_input=True, full=False, reduction="mean")
    assert hasattr(nn.modules.loss, "PoissonNLLLoss")
    inp = torch.tensor([0.5, 1.0, -0.5], dtype=torch.float32, device=device, requires_grad=True)
    tgt = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float32, device=device)
    lv = loss_fn(inp, tgt)
    lv_ref = F.poisson_nll_loss(inp, tgt, log_input=True, full=False, reduction="mean")
    np.testing.assert_allclose(lv.detach().cpu().numpy(), lv_ref.detach().cpu().numpy(), rtol=1e-5)
    lv.backward()
    assert inp.grad is not None and inp.grad.device.type == device

    lin = nn.Linear(4, 3).to(device)
    wrapped = CheckpointWrapper(lin)
    assert isinstance(wrapped, CheckpointWrapper)
    assert isinstance(checkpoint_wrapper(nn.Linear(4, 3).to(device)), CheckpointWrapper)
    xi = torch.randn(2, 4, device=device, requires_grad=True)
    yo = wrapped(xi)
    assert tuple(yo.shape) == (2, 3) and yo.device.type == device
    yo.sum().backward()
    assert xi.grad is not None and lin.weight.grad is not None


def test_runtime_environment_prims_fx_profiler_and_utils():
    from torch._environment import is_fbcode
    from torch._prims_common import compute_required_storage_length, is_integer_dtype
    from torch._subclasses import FakeTensorMode
    from torch.fx._symbolic_trace import is_fx_symbolic_tracing
    from torch.fx.graph import _Namespace
    from torch.utils._device import _device_constructors
    from torch.utils._ordered_set import OrderedSet
    from torch.utils._thunk import Thunk
    from torch.utils.weak import WeakIdKeyDictionary

    assert torch._environment.is_fbcode is is_fbcode
    assert is_fbcode() is False

    mode = FakeTensorMode()
    assert hasattr(FakeTensorMode, "is_our_fake")
    assert mode.is_our_fake(torch.zeros(2)) is False

    assert compute_required_storage_length((2, 3), (3, 1), 0) == 6
    assert compute_required_storage_length((2, 3), (3, 1), 4) == 10
    assert compute_required_storage_length((2, 0, 3), (3, 3, 1), 5) == 0
    assert compute_required_storage_length((), (), 2) == 3
    assert is_integer_dtype(torch.int32) is True
    assert is_integer_dtype(torch.uint8) is True
    assert is_integer_dtype(torch.bool) is False
    assert is_integer_dtype(torch.float32) is False

    oset = OrderedSet([3, 1, 2, 1])
    assert list(oset) == [3, 1, 2]
    oset.add(4)
    oset.discard(1)
    assert list(oset) == [3, 2, 4] and 2 in oset and 1 not in oset
    assert list(oset.union([5, 3])) == [3, 2, 4, 5]
    assert list(oset.intersection([4, 2, 9])) == [2, 4]
    assert list(oset.difference([2])) == [3, 4]

    class _Unhashable:
        __hash__ = None

    o1, o2 = _Unhashable(), _Unhashable()
    wkd = WeakIdKeyDictionary()
    wkd[o1] = "first"
    wkd[o2] = "second"
    assert wkd[o1] == "first" and o2 in wkd and len(wkd) == 2
    del o2
    gc.collect()
    assert len(wkd) == 1 and o1 in wkd

    ns = _Namespace()
    n1 = ns.create_name("foo", None)
    n2 = ns.create_name("foo", None)
    n3 = ns.create_name("class", None)
    assert n1 == "foo" and n2 == "foo_1"
    assert n3.isidentifier() and not keyword.iskeyword(n3)

    assert hasattr(torch.version, "xpu") and torch.version.xpu is None
    ctors = _device_constructors()
    assert torch.zeros in ctors and torch.empty in ctors and torch.tensor in ctors

    calls = []
    th = Thunk(lambda: (calls.append(1), 42)[1])
    assert th.has_computed() is False
    assert th.force() == 42 and th.has_computed() is True
    assert th.force() == 42 and len(calls) == 1

    assert "stack_trace" in torch.fx.proxy._COPY_META_FIELDS
    assert is_fx_symbolic_tracing() is False

    with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
        assert torch.is_autocast_enabled() is True
        with torch._C._DisableAutocast():
            assert torch.is_autocast_enabled() is False
        assert torch.is_autocast_enabled() is True

    with torch._C._DisableTorchDispatch():
        assert torch._C._DisableTorchDispatch is not None

    assert torch.autograd.profiler._is_profiler_enabled() is False
    with torch.autograd.profiler.profile(enabled=True, use_cuda=False):
        assert torch.autograd.profiler._is_profiler_enabled() is True
    assert torch.autograd.profiler._is_profiler_enabled() is False
