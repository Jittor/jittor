"""Targeted CPU + CUDA regression tests for Compatibility Defect Database #201-#300 (Batch 4)."""

import itertools
import math

import numpy as np
import pytest

import jittor as jt
import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F


_DEVICES = ["cpu", "cuda"] if jt.has_cuda else ["cpu"]


@pytest.mark.parametrize("device", _DEVICES)
def test_batch4a_tensor_round_comparison_and_indexing(device):
    # #218 torch.round(decimals=, out=)
    x = torch.tensor([1.2345, 12.345, -3.6789], device=device)
    r2 = torch.round(x, decimals=2)
    assert np.allclose(r2.cpu().numpy(), [1.23, 12.34, -3.68], atol=1e-4)
    out = torch.empty_like(x)
    rm1 = torch.round(x, decimals=-1, out=out)
    assert rm1 is out
    assert np.allclose(out.cpu().numpy(), [0.0, 10.0, 0.0], atol=1e-4)

    # #220 / #255 torch.return_types & torch.return_types.sort
    assert hasattr(torch, "return_types")
    assert hasattr(torch.return_types, "sort")
    s = torch.sort(torch.tensor([3.0, 1.0, 2.0], device=device))
    assert isinstance(s, torch.return_types.sort)
    assert np.allclose(s.values.cpu().numpy(), [1.0, 2.0, 3.0])

    # #230 torch.searchsorted keyword sorted_sequence= and input=
    seq = torch.tensor([1.0, 3.0, 5.0, 7.0], device=device)
    vals = torch.tensor([0.0, 3.0, 4.0, 8.0], device=device)
    idx = torch.searchsorted(sorted_sequence=seq, input=vals)
    assert np.array_equal(idx.cpu().numpy(), [0, 1, 2, 4])

    # #248 torch.dropout
    d_in = torch.ones((4, 8), device=device)
    d_eval = torch.dropout(d_in, 0.5, train=False)
    assert np.allclose(d_eval.cpu().numpy(), np.ones((4, 8)))
    d_zero = torch.dropout(d_in, 1.0, train=True)
    assert np.allclose(d_zero.cpu().numpy(), np.zeros((4, 8)))

    # #257 Tensor.isreal & #258 Tensor.__array_wrap__
    real_t = torch.tensor([1.0, -2.0, 3.0], device=device)
    assert np.array_equal(real_t.isreal().cpu().numpy(), [True, True, True])
    wrapped = real_t.__array_wrap__(np.array([4.0, 5.0, 6.0], dtype=np.float32))
    assert isinstance(wrapped, torch.Tensor)
    assert np.allclose(wrapped.cpu().numpy(), [4.0, 5.0, 6.0])

    # #282 torch.conj_physical & #284 Tensor.lgamma
    cp = torch.conj_physical(real_t)
    assert np.allclose(cp.cpu().numpy(), [1.0, -2.0, 3.0])
    lg_in = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    lg = lg_in.lgamma()
    expected_lg = [math.lgamma(v) for v in (1.0, 2.0, 3.0, 4.0)]
    assert np.allclose(lg.cpu().numpy(), expected_lg, atol=1e-4)

    # #285 torch.{lt,le,gt,ge,eq}(..., out=)
    a = torch.tensor([1.0, 2.0, 3.0], device=device)
    b = torch.tensor([2.0, 2.0, 1.0], device=device)
    out_b = torch.empty(3, dtype=torch.bool, device=device)
    for fn, exp in (
        (torch.lt, [True, False, False]),
        (torch.le, [True, True, False]),
        (torch.gt, [False, False, True]),
        (torch.ge, [False, True, True]),
        (torch.eq, [False, True, False]),
    ):
        res = fn(a, b, out=out_b)
        assert res is out_b
        assert np.array_equal(out_b.cpu().numpy(), exp)

    # #288 Tensor.dot (including autograd)
    u = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)
    v = torch.tensor([4.0, -1.0, 2.0], device=device, requires_grad=True)
    dot_val = u.dot(v)
    assert abs(float(dot_val.item()) - 8.0) < 1e-5
    dot_val.backward()
    assert np.allclose(u.grad.cpu().numpy(), [4.0, -1.0, 2.0])
    assert np.allclose(v.grad.cpu().numpy(), [1.0, 2.0, 3.0])

    # #294 Tensor.select & #299 Tensor.__reversed__
    mat = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    assert np.allclose(mat.select(1, -1).cpu().numpy(), [3.0, 7.0, 11.0])
    assert np.allclose(mat.select(-2, 1).cpu().numpy(), [4.0, 5.0, 6.0, 7.0])
    rev_rows = [row.cpu().numpy() for row in reversed(mat)]
    assert len(rev_rows) == 3
    assert np.allclose(rev_rows[0], [8.0, 9.0, 10.0, 11.0])
    assert np.allclose(rev_rows[-1], [0.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize("device", _DEVICES)
def test_batch4a_linalg_sparse_and_empty_ops(device):
    # #221 torch.dsmm & #297 torch.sparse.FloatTensor
    indices = torch.tensor([[0, 1, 1], [2, 0, 2]], dtype=torch.int64, device=device)
    values = torch.tensor([3.0, 4.0, 5.0], dtype=torch.float32, device=device)
    sp = torch.sparse.FloatTensor(indices, values, (2, 3))
    dense = sp.to_dense()
    assert np.allclose(dense.cpu().numpy(), [[0.0, 0.0, 3.0], [4.0, 0.0, 5.0]])
    rhs = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device=device)
    prod = torch.dsmm(sp, rhs)
    assert np.allclose(prod.cpu().numpy(), dense.cpu().numpy() @ rhs.cpu().numpy(), atol=1e-4)

    # #298 torch.linalg.lstsq
    A = torch.tensor([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]], device=device)
    b = torch.tensor([[1.0], [2.0], [2.0]], device=device)
    res = torch.linalg.lstsq(A, b)
    expected_sol, _, _, _ = np.linalg.lstsq(A.cpu().numpy(), b.cpu().numpy(), rcond=None)
    assert np.allclose(res.solution.cpu().numpy(), expected_sol, atol=1e-4)

    # #295 argsort / sort on empty tensors & negative dim
    empty = torch.empty((0, 3), dtype=torch.float32, device=device)
    assert tuple(torch.argsort(empty, dim=-2).shape) == (0, 3)
    assert tuple(torch.argsort(empty, dim=-1).shape) == (0, 3)
    s_empty = torch.sort(empty, dim=-2)
    assert tuple(s_empty.values.shape) == (0, 3)
    assert tuple(s_empty.indices.shape) == (0, 3)

    # #300 torch.cat with empty tensors
    non_empty = torch.ones((2, 3), dtype=torch.float32, device=device)
    c1 = torch.cat([empty, non_empty], dim=0)
    assert tuple(c1.shape) == (2, 3)
    assert np.allclose(c1.cpu().numpy(), np.ones((2, 3)))
    c2 = torch.cat([empty, empty], dim=0)
    assert tuple(c2.shape) == (0, 3)
    c3 = torch.cat([empty, torch.empty((0, 4), dtype=torch.float32, device=device)], dim=1)
    assert tuple(c3.shape) == (0, 7)


@pytest.mark.parametrize("device", _DEVICES)
def test_batch4b_distributions_and_transforms(device):
    from torch.distributions import (
        kl as dkl,
        multivariate_normal as dmv,
        transforms as dt,
        utils as du,
    )

    # #201 _standard_normal
    z = du._standard_normal((3, 4), dtype=torch.float32, device=device)
    assert tuple(z.shape) == (3, 4)
    assert z.device.type == device

    # #204 lazy_property
    calls = [0]

    class _Holder:
        @du.lazy_property
        def cached(self):
            calls[0] += 1
            return torch.tensor([1.0, 2.0], device=device)

    h = _Holder()
    assert h.cached is h.cached and calls[0] == 1

    # #206 LogNormal.mode
    loc = torch.tensor([0.5, 1.0], device=device)
    scale = torch.tensor([0.2, 0.5], device=device)
    ln = D.LogNormal(loc, scale)
    expected_mode = np.exp(np.array([0.5 - 0.04, 1.0 - 0.25], dtype=np.float32))
    assert np.allclose(ln.mode.detach().cpu().numpy(), expected_mode, atol=1e-5)

    # #207 multivariate_normal.Distribution
    assert dmv.Distribution is D.Distribution

    # #208 kl._KL_REGISTRY + register_kl + dispatch
    assert isinstance(dkl._KL_REGISTRY, dict)

    class _CustomA(D.Distribution):
        def __init__(self):
            pass

    class _CustomB(D.Distribution):
        def __init__(self):
            pass

    @dkl.register_kl(_CustomA, _CustomB)
    def _custom_kl(p, q):
        return torch.tensor(7.5, device=device)

    try:
        assert (_CustomA, _CustomB) in dkl._KL_REGISTRY
        val = dkl.kl_divergence(_CustomA(), _CustomB())
        assert abs(float(val.item()) - 7.5) < 1e-5
    finally:
        dkl._KL_REGISTRY.pop((_CustomA, _CustomB), None)

    # #211 logits_to_probs & #214 probs_to_logits
    logits = torch.tensor([0.0, 1.0, -1.0], device=device)
    p_bin = du.logits_to_probs(logits, is_binary=True)
    l_bin = du.probs_to_logits(p_bin, is_binary=True)
    assert np.allclose(l_bin.detach().cpu().numpy(), logits.detach().cpu().numpy(), atol=1e-4)

    p_cat = du.logits_to_probs(logits, is_binary=False)
    assert abs(float(p_cat.sum().item()) - 1.0) < 1e-5
    l_cat = du.probs_to_logits(p_cat, is_binary=False)
    assert np.allclose(
        du.logits_to_probs(l_cat, is_binary=False).detach().cpu().numpy(),
        p_cat.detach().cpu().numpy(),
        atol=1e-4,
    )

    # #213 TanhTransform
    tt = dt.TanhTransform()
    assert D.TanhTransform is dt.TanhTransform
    x = torch.tensor([-1.5, 0.0, 1.5], device=device)
    y = tt(x)
    assert np.allclose(tt.inv(y).detach().cpu().numpy(), x.detach().cpu().numpy(), atol=1e-4)
    exp_ladj = np.log(1.0 - np.tanh(x.detach().cpu().numpy()) ** 2)
    assert np.allclose(tt.log_abs_det_jacobian(x, y).detach().cpu().numpy(), exp_ladj, atol=1e-4)

    # #228 Independent.expand & #290 Independent.mode
    base = D.Normal(torch.zeros((2, 3), device=device), torch.ones((2, 3), device=device))
    ind = D.Independent(base, 1)
    assert ind.batch_shape == (2,) and ind.event_shape == (3,)
    ind_exp = ind.expand((4, 2))
    assert ind_exp.batch_shape == (4, 2) and ind_exp.event_shape == (3,)
    assert tuple(ind_exp.mode.shape) == (4, 2, 3)

    # #229 Categorical.probs / logits as properties (+ OneHotCategorical)
    assert isinstance(D.Categorical.probs, property)
    assert isinstance(D.Categorical.logits, property)
    cat = D.Categorical(logits=torch.tensor([[0.0, 1.0, 2.0]], device=device))
    assert abs(float(cat.probs.sum().item()) - 1.0) < 1e-5
    ohc = D.OneHotCategorical(logits=torch.tensor([[0.0, 1.0, 2.0]], device=device))
    assert abs(float(ohc.probs.sum().item()) - 1.0) < 1e-5


@pytest.mark.parametrize("device", _DEVICES)
def test_batch4c_nn_modules_and_c_linear(device):
    from torch.nn.utils.stateless import _reparametrize_module

    # #227 stateless._reparametrize_module (including tie_weights & restoration)
    lin = nn.Linear(3, 2).to(device)
    orig_w = lin.weight.detach().clone()
    x = torch.tensor([[1.0, 2.0, 3.0]], device=device)
    new_w = torch.ones((2, 3), device=device) * 2.0
    new_b = torch.tensor([0.5, -0.5], device=device)
    with _reparametrize_module(lin, {"weight": new_w, "bias": new_b}):
        y = lin(x)
        assert np.allclose(y.detach().cpu().numpy(), [[12.5, 11.5]], atol=1e-5)
    assert np.allclose(lin.weight.detach().cpu().numpy(), orig_w.cpu().numpy(), atol=1e-6)

    # #231 Dropout3d & F.dropout3d (channel-wise 3D dropout + autograd + eval)
    d3 = nn.Dropout3d(p=0.5).to(device)
    x5 = torch.ones((2, 4, 2, 3, 3), device=device, requires_grad=True)
    d3.train()
    y5 = d3(x5)
    assert tuple(y5.shape) == (2, 4, 2, 3, 3)
    arr = y5.detach().cpu().numpy()
    for n in range(2):
        for c in range(4):
            uniq = np.unique(np.round(arr[n, c], 4))
            assert len(uniq) == 1 and uniq[0] in (0.0, 2.0)
    y5.sum().backward()
    assert x5.grad is not None
    d3.eval()
    assert np.allclose(d3(x5).detach().cpu().numpy(), np.ones((2, 4, 2, 3, 3)), atol=1e-6)
    y4_zero = F.dropout3d(torch.ones((3, 2, 2, 2), device=device), p=1.0, training=True)
    assert np.allclose(y4_zero.detach().cpu().numpy(), 0.0, atol=1e-6)

    # #233 InstanceNorm1d with track_running_stats=False and True
    in_no = nn.InstanceNorm1d(3, track_running_stats=False, device=device)
    assert in_no.running_mean is None and in_no.running_var is None
    xin = torch.randn((2, 3, 6), device=device)
    assert tuple(in_no(xin).shape) == (2, 3, 6)

    in_yes = nn.InstanceNorm1d(3, affine=True, track_running_stats=True, momentum=0.5, device=device)
    assert in_yes.running_mean is not None and in_yes.running_var is not None
    in_yes.train()
    x_fixed = torch.tensor(
        [[[1.0, 3.0, 5.0, 7.0], [2.0, 2.0, 4.0, 4.0], [0.0, 1.0, 2.0, 3.0]]],
        device=device,
    )
    _ = in_yes(x_fixed)
    assert int(in_yes.num_batches_tracked.item()) == 0
    assert np.allclose(in_yes.running_mean.detach().cpu().numpy(), [2.0, 1.5, 0.75], atol=1e-4)
    in_yes.eval()
    y_eval = in_yes(x_fixed)
    assert tuple(y_eval.shape) == (1, 3, 4)

    # #281 torch._C._nn.linear (forward + autograd)
    lx = torch.tensor([[1.0, 2.0, 3.0]], device=device, requires_grad=True)
    lw = torch.tensor([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]], device=device, requires_grad=True)
    lb = torch.tensor([0.25, -0.25], device=device, requires_grad=True)
    ly = torch._C._nn.linear(lx, lw, lb)
    assert np.allclose(ly.detach().cpu().numpy(), [[-1.75, 2.75]], atol=1e-5)
    ly.sum().backward()
    assert lx.grad is not None and lw.grad is not None and lb.grad is not None


def _mp_test_worker(rank, queue, factor):
    queue.put((rank, rank * factor))


def _mp_failing_worker(rank):
    raise ValueError(f"worker-failed-{rank}")


def test_batch4c_metadata_mp_rpc_data_and_fake_tensor():
    import torch.distributed.rpc.api as rpc_api
    import torch.multiprocessing as mp
    import torch.nn.modules.rnn as rnn_mod
    from torch._subclasses.fake_tensor import maybe_get_fake_mode
    from torch.multiprocessing.spawn import ProcessRaisedException
    from torch.nn.modules.rnn import RNNCellBase
    from torch.nn.parameter import Parameter, _ParameterMeta
    from torch.utils.data import DataLoader, TensorDataset
    from torch.utils.data.dataloader import _InfiniteConstantSampler

    # #209 _ParameterMeta
    assert type(Parameter) is _ParameterMeta
    assert isinstance(Parameter, _ParameterMeta)

    # #210 / #212 nn.modules.rnn & RNNCellBase
    assert rnn_mod.RNNCellBase is RNNCellBase
    assert issubclass(nn.RNNCell, RNNCellBase)
    assert issubclass(nn.LSTMCell, RNNCellBase)
    assert issubclass(nn.GRUCell, RNNCellBase)
    assert isinstance(nn.GRUCell(4, 5), RNNCellBase)

    # #234 torch.multiprocessing.start_processes (success + error propagation)
    q = mp.get_context("fork").Queue()
    mp.start_processes(_mp_test_worker, args=(q, 10), nprocs=2, join=True, start_method="fork")
    assert sorted([q.get(timeout=5), q.get(timeout=5)]) == [(0, 0), (1, 10)]
    with pytest.raises(ProcessRaisedException, match="worker-failed-0"):
        mp.start_processes(_mp_failing_worker, args=(), nprocs=1, join=True, start_method="fork")

    # #238 / #242 distributed.rpc.api._require_initialized
    @rpc_api._require_initialized
    def _guarded():
        return 1

    with pytest.raises(RuntimeError, match="RPC has not been initialized"):
        _guarded()

    # #259 _InfiniteConstantSampler & #283 DataLoader.__class_getitem__
    assert list(itertools.islice(_InfiniteConstantSampler(), 4)) == [None, None, None, None]
    assert DataLoader[int] is DataLoader
    dl = DataLoader[int](TensorDataset(torch.arange(4)), batch_size=2)
    assert len(list(dl)) == 2

    # #274 fake_tensor.maybe_get_fake_mode
    assert maybe_get_fake_mode(torch.zeros(2)) is None

    class _FakeCarrier:
        fake_mode = "sentinel"

    assert maybe_get_fake_mode(_FakeCarrier()) == "sentinel"
