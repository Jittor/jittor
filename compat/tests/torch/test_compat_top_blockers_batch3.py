"""Targeted CPU + CUDA regression tests for Compatibility Defect Database #101-#200 (Batch 3)."""

import math
import re

import numpy as np
import pytest

import jittor as jt
import torch


_DEVICES = ["cpu", "cuda"] if jt.has_cuda else ["cpu"]


@pytest.mark.parametrize("device", _DEVICES)
def test_batch3a_tensor_indexing_and_methods(device):
    # #101 Tensor.median(dim=..., keepdims=True)
    x = torch.tensor(
        [[[3.0, 1.0, 2.0], [6.0, 4.0, 5.0]], [[9.0, 7.0, 8.0], [0.0, 2.0, 1.0]]],
        device=device,
    )
    med = x.median(dim=2, keepdims=True)
    assert med.values.shape == (2, 2, 1)
    assert med.indices.shape == (2, 2, 1)
    assert np.allclose(med.values.cpu().numpy(), [[[2.0], [5.0]], [[8.0], [1.0]]])

    # #104 torch.true_divide
    a = torch.tensor([7, -7, 4], dtype=torch.int32, device=device)
    b = torch.tensor([2, 2, 2], dtype=torch.int32, device=device)
    out = torch.empty(3, dtype=torch.float32, device=device)
    td = torch.true_divide(a, b, out=out)
    assert td is out
    assert np.allclose(td.cpu().numpy(), [3.5, -3.5, 2.0])

    # #118 Tensor.as_subclass preserves type and autograd
    class _SubTensor(torch.Tensor):
        pass

    base = torch.tensor([1.5, -2.0, 3.0], device=device, requires_grad=True)
    sub = base.as_subclass(_SubTensor)
    assert type(sub) is _SubTensor and isinstance(sub, torch.Tensor)
    (sub * 3.0).sum().backward()
    assert np.allclose(base.grad.cpu().numpy(), [3.0, 3.0, 3.0])

    # #123 clamp_min_ / clamp_max_
    c = torch.tensor([-3.0, 0.5, 4.0], device=device)
    assert c.clamp_min_(0.0) is c
    assert np.allclose(c.cpu().numpy(), [0.0, 0.5, 4.0])
    assert c.clamp_max_(2.0) is c
    assert np.allclose(c.cpu().numpy(), [0.0, 0.5, 2.0])

    # #124 torch._as_tensor_fullprec
    assert torch._as_tensor_fullprec(1.25).dtype == torch.float64
    assert torch._as_tensor_fullprec(7).dtype == torch.int64
    assert torch._as_tensor_fullprec(True).dtype == torch.bool
    assert torch._as_tensor_fullprec(c) is c

    # #127 Tensor.index_select with keyword index= and negative dim
    mat = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    idx = torch.tensor([3, 1], dtype=torch.int64, device=device)
    sel = mat.index_select(dim=-1, index=idx)
    assert sel.shape == (3, 2)
    assert np.allclose(sel.cpu().numpy(), [[3, 1], [7, 5], [11, 9]])

    # #150 to_dense, #157 out-of-place bernoulli, #166 torch.selu, #173 is_inference, #176 Tensor.allclose
    assert mat.to_dense().shape == (3, 4)
    assert mat.to_dense(dtype=torch.float64).dtype == torch.float64
    b_in = torch.zeros((4, 4), dtype=torch.bool, device=device)
    b_out = b_in.bernoulli(1.0)
    assert b_out.dtype == torch.bool and b_out.all().item() and not b_in.any().item()
    selu_x = torch.tensor([-1.0, 0.0, 2.0], device=device)
    assert np.allclose(
        torch.selu(selu_x).cpu().numpy(),
        torch.nn.functional.selu(selu_x).cpu().numpy(),
        atol=1e-6,
    )
    assert mat.is_inference() is False
    assert mat.allclose(mat.clone())

    # #177 torch.masked_scatter & #189 torch.ger
    dst = torch.zeros((2, 2), device=device)
    mask = torch.tensor([[True, False], [False, True]], device=device)
    src = torch.tensor([5.0, 9.0], device=device)
    scattered = torch.masked_scatter(dst, mask, src)
    assert np.allclose(scattered.cpu().numpy(), [[5.0, 0.0], [0.0, 9.0]])
    v1 = torch.tensor([1.0, 2.0], device=device)
    v2 = torch.tensor([3.0, 4.0, 5.0], device=device)
    assert np.allclose(torch.ger(v1, v2).cpu().numpy(), [[3, 4, 5], [6, 8, 10]])


@pytest.mark.parametrize("device", _DEVICES)
def test_batch3a_special_linalg_cov_spmm(device):
    # #159 log_ndtr, #160 erfc, #161 erfcx, #164 logsumexp
    xs = np.array([-30.0, -5.0, -0.3, 0.0, 0.4, 2.5, 4.1, 12.0], dtype=np.float64)
    xt = torch.tensor(xs, device=device, requires_grad=True)
    ex = torch.special.erfcx(xt)
    ec = torch.special.erfc(xt)
    ln = torch.special.log_ndtr(xt)
    ref_erfc = np.array([math.erfc(v) for v in xs])
    assert np.allclose(ec.detach().cpu().numpy(), ref_erfc, rtol=1e-12, atol=1e-14)
    # Check erfcx identity against exp(x^2) * erfc(x) on moderate points and asymptotic on tail
    for idx_i in (2, 3, 4, 5):
        v = xs[idx_i]
        expected = math.exp(v * v) * math.erfc(v)
        assert abs(ex.detach().cpu().numpy()[idx_i] - expected) / abs(expected) < 1e-12
    assert abs(ex.detach().cpu().numpy()[-1] - (1.0 / (math.sqrt(math.pi) * 12.0))) < 1e-3
    # Check log_ndtr on positive/moderate and deep negative tail (-30)
    assert abs(ln.detach().cpu().numpy()[3] - math.log(0.5)) < 1e-14
    assert np.isfinite(ln.detach().cpu().numpy()[0]) and ln.detach().cpu().numpy()[0] < -450.0
    ln.sum().backward()
    assert np.all(np.isfinite(xt.grad.cpu().numpy()))

    mat = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], device=device)
    lse = torch.special.logsumexp(mat, dim=1)
    assert np.allclose(
        lse.cpu().numpy(),
        np.log(np.sum(np.exp(mat.cpu().numpy()), axis=1)),
        atol=1e-6,
    )

    # #131 torch.linalg.vecdot
    vx = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device)
    vy = torch.tensor([1.0, 0.0, -1.0], device=device)
    vd = torch.linalg.vecdot(vx, vy)
    assert np.allclose(vd.cpu().numpy(), [-2.0, -2.0], atol=1e-6)

    # #141 torch.cholesky_solve
    dt = torch.float32 if device == "cuda" else torch.float64
    tol = 1e-5 if device == "cuda" else 1e-12
    L = torch.tensor([[2.0, 0.0], [0.5, math.sqrt(2.75)]], dtype=dt, device=device)
    A = L @ L.T
    B = torch.tensor([[1.0], [2.0]], dtype=dt, device=device)
    X = torch.cholesky_solve(B, L)
    assert np.allclose((A @ X).cpu().numpy(), B.cpu().numpy(), atol=tol)
    X_u = torch.cholesky_solve(B, L.T, upper=True)
    assert np.allclose(X_u.cpu().numpy(), X.cpu().numpy(), atol=tol)

    # #149 torch.spmm (dense float & int32 + out=)
    m1 = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=device)
    m2 = torch.tensor([[5, 6], [7, 8]], dtype=torch.int32, device=device)
    out_m = torch.empty((2, 2), dtype=torch.int32, device=device)
    assert torch.spmm(m1, m2, out=out_m) is out_m
    assert np.allclose(out_m.cpu().numpy(), [[19, 22], [43, 50]])

    # #171 torch.cov (unweighted + fweights/aweights)
    Xcov = torch.tensor([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]], dtype=torch.float64, device=device).T
    assert np.allclose(torch.cov(Xcov).cpu().numpy(), np.cov(Xcov.cpu().numpy()), atol=1e-12)
    fw = torch.tensor([1, 2, 1], device=device)
    aw = torch.tensor([0.5, 1.0, 0.5], dtype=torch.float64, device=device)
    Cw = torch.cov(Xcov, fweights=fw, aweights=aw)
    assert np.allclose(
        Cw.cpu().numpy(),
        np.cov(Xcov.cpu().numpy(), fweights=[1, 2, 1], aweights=[0.5, 1.0, 0.5]),
        atol=1e-12,
    )


def test_batch3a_sobol_engine():
    # #162, #163 torch.quasirandom.SobolEngine
    eng = torch.quasirandom.SobolEngine(dimension=50, scramble=False)
    pts = eng.draw(16, dtype=torch.float64)
    assert pts.shape == (16, 50)
    arr = pts.cpu().numpy()
    assert arr.min() >= 0.0 and arr.max() < 1.0
    # First 4 points in dim 0 match canonical Van der Corput [0, 0.5, 0.75, 0.25]
    assert np.allclose(arr[:4, 0], [0.0, 0.5, 0.75, 0.25])

    eng_s = torch.quasirandom.SobolEngine(dimension=6, scramble=True, seed=1234)
    p1 = eng_s.draw_base2(4)
    eng_s.reset()
    p2 = eng_s.draw_base2(4)
    assert np.allclose(p1.cpu().numpy(), p2.cpu().numpy())

    eng_ff = torch.quasirandom.SobolEngine(dimension=4, scramble=False)
    full = eng_ff.draw(8)
    eng_ff.reset().fast_forward(3)
    tail = eng_ff.draw(5)
    assert np.allclose(full[3:].cpu().numpy(), tail.cpu().numpy())


@pytest.mark.parametrize("device", _DEVICES)
def test_batch3b_distributions_scheduler_and_function_ctx(device):
    # #115 CosineAnnealingWarmRestarts
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([p], lr=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=4, T_mult=2, eta_min=0.01)
    lrs = [sched.get_last_lr()[0]]
    for _ in range(12):
        sched.step()
        lrs.append(sched.get_last_lr()[0])
    assert abs(lrs[0] - 0.1) < 1e-9 and abs(lrs[4] - 0.1) < 1e-9 and abs(lrs[12] - 0.1) < 1e-9
    sched.step(1.5)
    assert abs(sched.get_last_lr()[0] - (0.01 + 0.09 * (1.0 + math.cos(math.pi * 1.5 / 4.0)) / 2.0)) < 1e-9

    # #122 Normal.stddev & #178 MultivariateNormal.covariance_matrix
    assert isinstance(torch.distributions.Normal.stddev, property)
    assert isinstance(torch.distributions.MultivariateNormal.covariance_matrix, property)
    n = torch.distributions.Normal(torch.tensor(0.0, device=device), torch.tensor(2.5, device=device))
    assert abs(n.stddev.item() - 2.5) < 1e-6 and abs(n.variance.item() - 6.25) < 1e-6
    cov = torch.tensor([[2.0, 0.5], [0.5, 1.5]], device=device)
    L = torch.linalg.cholesky(cov)
    mvn = torch.distributions.MultivariateNormal(torch.zeros(2, device=device), scale_tril=L)
    assert np.allclose(mvn.covariance_matrix.cpu().numpy(), cov.cpu().numpy(), atol=1e-5)

    # #167, #170, #181, #183, #185, #187 transforms and utils
    t_mod = torch.distributions.transforms
    x = torch.tensor([-1.5, 0.0, 2.0], device=device)
    et = t_mod.ExpTransform()
    assert isinstance(et.inv, t_mod._InverseTransform)
    assert np.allclose(et.inv(et(x)).cpu().numpy(), x.cpu().numpy(), atol=1e-5)
    st = t_mod.SigmoidTransform()
    ys = st(x)
    assert np.allclose(ys.cpu().numpy(), t_mod._clipped_sigmoid(x).cpu().numpy(), atol=1e-6)
    assert np.allclose(st.inv(ys).cpu().numpy(), x.cpu().numpy(), atol=1e-5)
    pt = t_mod.PowerTransform(2.0)
    xp = torch.tensor([1.0, 2.0, 3.0], device=device)
    assert np.allclose(pt.inv(pt(xp)).cpu().numpy(), xp.cpu().numpy(), atol=1e-5)
    sr = torch.distributions.utils._sum_rightmost(torch.ones((2, 3, 4), device=device), 2)
    assert sr.shape == (2,) and np.allclose(sr.cpu().numpy(), [12.0, 12.0])

    # #174, #175 FunctionCtx.mark_non_differentiable & save_for_forward
    assert hasattr(torch.autograd.function.FunctionCtx, "mark_non_differentiable")
    assert hasattr(torch.autograd.function.FunctionCtx, "save_for_forward")

    class _CustomFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a):
            ctx.save_for_backward(a)
            ctx.save_for_forward(a)
            out1 = a * 3.0
            out2 = a.detach() + 1.0
            ctx.mark_non_differentiable(out2)
            return out1, out2

        @staticmethod
        def backward(ctx, g1, g2):
            return g1 * 3.0

    inp = torch.tensor([2.0, 4.0], device=device, requires_grad=True)
    o1, o2 = _CustomFn.apply(inp)
    assert o1.requires_grad and not o2.requires_grad
    o1.sum().backward()
    assert np.allclose(inp.grad.cpu().numpy(), [3.0, 3.0])


@pytest.mark.parametrize("device", _DEVICES)
def test_batch3c_nn_modules_hooks_and_per_sample_grads(device):
    # #113 register_load_state_dict_post_hook
    m = torch.nn.Linear(4, 2).to(device)
    seen = []
    h = m.register_load_state_dict_post_hook(
        lambda mod, incompat: seen.append((mod is m, list(incompat.unexpected_keys)))
    )
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    sd["extra_key"] = torch.zeros(1, device=device)
    res = m.load_state_dict(sd, strict=False)
    assert seen == [(True, ["extra_key"])] and res.unexpected_keys == ["extra_key"]
    h.remove()

    # #126 L1Loss reduction
    a = torch.tensor([1.0, 4.0], device=device)
    b = torch.tensor([2.0, 1.0], device=device)
    assert np.allclose(torch.nn.L1Loss(reduction="none")(a, b).cpu().numpy(), [1.0, 3.0])
    assert abs(torch.nn.L1Loss(reduction="sum")(a, b).item() - 4.0) < 1e-6
    assert abs(torch.nn.L1Loss(reduction="mean")(a, b).item() - 2.0) < 1e-6

    # #128 PairwiseDistance, #129-130 CrossMapLRN2d / LocalResponseNorm, #152/#154/#155 AlphaDropout
    pd = torch.nn.PairwiseDistance(p=2.0, eps=0.0)
    d = pd(
        torch.tensor([[0.0, 0.0], [1.0, 2.0]], device=device),
        torch.tensor([[3.0, 4.0], [1.0, 2.0]], device=device),
    )
    assert np.allclose(d.cpu().numpy(), [5.0, 0.0], atol=1e-5)

    assert torch.nn.modules.LocalResponseNorm is torch.nn.LocalResponseNorm
    assert torch.nn.modules.CrossMapLRN2d is torch.nn.CrossMapLRN2d
    assert torch.nn.modules.SELU is torch.nn.SELU
    assert torch.nn.modules.CELU is torch.nn.CELU
    assert "ReLU" in torch.nn.modules.activation.__all__

    lrn = torch.nn.CrossMapLRN2d(3, alpha=1e-4, beta=0.75, k=1)
    x4 = torch.randn(2, 4, 5, 5, device=device, requires_grad=True)
    y4 = lrn(x4)
    assert y4.shape == x4.shape
    y4.sum().backward()
    assert x4.grad is not None

    ad = torch.nn.AlphaDropout(p=0.5)
    ad.eval()
    xa = torch.randn(4, 8, device=device)
    assert np.allclose(ad(xa).cpu().numpy(), xa.cpu().numpy())
    ad.train()
    assert ad(xa).shape == xa.shape

    # #165 F.one_hot with 0-D Tensor / np.int64 num_classes
    oh0 = torch.nn.functional.one_hot(
        torch.tensor(2, dtype=torch.int64, device=device),
        torch.tensor(5, dtype=torch.int64, device=device),
    )
    assert oh0.shape == (5,) and oh0.cpu().numpy().tolist() == [0, 0, 1, 0, 0]
    oh1 = torch.nn.functional.one_hot(
        torch.tensor([0, 2, 1], dtype=torch.int64, device=device),
        num_classes=np.int64(4),
    )
    assert oh1.shape == (3, 4)

    # #148 call_for_per_sample_grads
    lin = torch.nn.Linear(3, 2).to(device)
    xb = torch.randn(4, 3, device=device)
    out_psg = torch.nn.utils._per_sample_grad.call_for_per_sample_grads(lin, loss_reduction="sum")(xb)
    assert np.allclose(out_psg.cpu().numpy(), lin(xb).cpu().numpy(), atol=1e-5)
    out_psg.sum().backward()
    assert lin.weight.grad_sample.shape == (4, 2, 3)
    assert np.allclose(lin.weight.grad_sample.sum(0).cpu().numpy(), lin.weight.grad.cpu().numpy(), atol=1e-5)


def test_batch3d_fx_dynamo_distributed_datapipes_and_runtime():
    # #106-112, #172 torch._dynamo.{exc, utils}
    import torch._dynamo.exc as dexc
    import torch._dynamo.utils as dutils

    for cls_name in ("BackendCompilerFailed", "TorchRuntimeError", "InternalTorchDynamoError", "Unsupported"):
        assert issubclass(getattr(dexc, cls_name), RuntimeError)
    t0 = dutils.record_pregraph_bytecode_enter()
    assert dutils.record_pregraph_bytecode_exit(t0) >= 0
    t = torch.zeros((2, 3))
    assert dutils.call_size(t) == (2, 3) and dutils.call_size(t, 1) == 3

    # #114, #117 ReduceOp.BAND/BOR & #116 ZeroRedundancyOptimizer & #190 torch.Future
    assert hasattr(torch.distributed.ReduceOp, "BAND")
    assert hasattr(torch.distributed.ReduceOp, "BOR")
    from torch.distributed.optim import ZeroRedundancyOptimizer

    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    zopt = ZeroRedundancyOptimizer([w], optimizer_class=torch.optim.SGD, lr=0.1)
    ((w * w).sum()).backward()
    zopt.step()
    assert w[0].item() < 1.0
    fut = torch.Future()
    fut.set_result(42)
    assert fut.wait() == 42

    # #119 torch.jit.Error, #193/#194/#196 torch.jit._state, #191 onnx._constants, #186/#200 types
    assert issubclass(torch.jit.Error, Exception)
    torch.jit._state.disable()
    assert not bool(torch.jit._state._enabled)
    torch.jit._state.enable()
    assert bool(torch.jit._state._enabled)
    assert torch.onnx._constants.ONNX_DEFAULT_OPSET >= torch.onnx._constants.ONNX_MIN_OPSET
    assert torch.DeviceObjType is torch.device
    assert torch._C.ScriptFunction is torch.jit.ScriptFunction

    # #136-140 torch.fx helpers
    from torch.fx._compatibility import compatibility
    from torch.fx._symbolic_trace import is_fx_tracing
    from torch.fx.graph import PythonCode
    from torch.fx.proxy import Argument, GraphAppendingTracer, ParameterProxy

    assert is_fx_tracing() is False
    assert PythonCode is not None and Argument is not None

    @compatibility(is_backward_compatible=True)
    def _sample_fn(x):
        return x + 1

    assert _sample_fn(2) == 3 and _sample_fn._is_backward_compatible is True
    graph = torch.fx.Graph()
    node = graph.get_attr("w")
    pp = ParameterProxy(GraphAppendingTracer(graph), node, "w", w)
    assert pp.shape == (2,) and pp.numel() == 2

    # #143, #146, #147 distributed.{,_}tensor.experimental.implicit_replication
    import torch.distributed._tensor.experimental as legacy_exp
    import torch.distributed.tensor.experimental as new_exp

    with legacy_exp.implicit_replication():
        assert new_exp.implicit_replication is legacy_exp.implicit_replication

    # #142 _collate_fn_t, #153 np_str_obj_array_pattern, #156/#188 datapipes/ShufflerIterDataPipe
    from torch.utils.data._utils.collate import np_str_obj_array_pattern
    from torch.utils.data.dataloader import _collate_fn_t
    from torch.utils.data.datapipes.iter.combinatorics import ShufflerIterDataPipe

    assert _collate_fn_t is not None
    assert isinstance(np_str_obj_array_pattern, re.Pattern)
    shuf = ShufflerIterDataPipe(list(range(20)), buffer_size=5).set_seed(0)
    out_items = list(shuf)
    assert sorted(out_items) == list(range(20)) and out_items != list(range(20))

    # #158 torch.utils._device & #179/#180 torch.utils.tensorboard.summary.hparams
    from torch.utils._device import DeviceContext
    from torch.utils.tensorboard.summary import hparams

    with DeviceContext("cpu"):
        assert torch.empty(2).device.type == "cpu"
    exp, ssi, sei = hparams({"lr": 0.01}, {"acc": 0.9})
    assert exp is not None and ssi is not None and sei is not None
