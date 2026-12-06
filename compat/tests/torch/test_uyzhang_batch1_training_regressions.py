"""Regression tests for Batch 1 training issues (#18408, #18410, #18411, #18415,
#18417, #18423, #18481, #18482) across CPU and CUDA."""

import copy
from contextlib import nullcontext
import dataclasses
import functools
import math

import numpy as np
import pytest
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _devices():
    return ["cpu", "cuda"] if jt.has_cuda else ["cpu"]


@pytest.fixture(params=_devices())
def device(request):
    dev = request.param
    guard = forbid_backend_fallbacks() if dev == "cuda" else nullcontext()
    with jt.flag_scope(use_cuda=int(dev == "cuda")), guard:
        yield dev
        if dev == "cuda":
            jt.sync_all(True)


def _np(v, device):
    if device == "cuda" and isinstance(v, jt.Var) and v.numel() > 0:
        v.sync()
        assert v.location() == "device", f"expected CUDA device residency, got {v.location()}"
    return v.detach().cpu().numpy().copy()


# ---------------------------------------------------------------------------
# #18408: RMSprop centered, momentum, complex
# ---------------------------------------------------------------------------

def test_18408_rmsprop_centered_momentum_complex(device):
    expected = {
        "default": [1.80198026, 1.65192878],
        "centered": [1.77169612, 1.57212654],
        "momentum": [1.80198026, 1.55291882],
    }
    for name, opts in (
        ("default", {}),
        ("centered", {"centered": True}),
        ("momentum", {"momentum": 0.5}),
    ):
        p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32, device=device))
        opt = torch.optim.RMSprop([p], lr=0.1, alpha=0.75, eps=0.01, **opts)
        vals = []
        for _ in range(2):
            p.grad = torch.tensor([2.0], dtype=torch.float32, device=device)
            opt.step()
            vals.append(float(_np(p, device)[0]))
        np.testing.assert_allclose(vals, expected[name], rtol=1e-5, atol=1e-5)

    # Complex parameter updates real and imaginary components independently.
    pc = torch.nn.Parameter(torch.tensor([1.0 + 2.0j], dtype=torch.complex64, device=device))
    optc = torch.optim.RMSprop([pc], lr=0.1, alpha=0.75, eps=0.01)
    pc.grad = torch.tensor([0.75 - 1.0j], dtype=torch.complex64, device=device)
    optc.step()
    got = complex(_np(pc, device)[0])
    np.testing.assert_allclose([got.real, got.imag], [0.8051948, 2.1960784], rtol=1e-5, atol=1e-5)

    # state_dict round-trip preserves grad_avg and momentum_buffer.
    p2 = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32, device=device))
    opt2 = torch.optim.RMSprop([p2], lr=0.1, alpha=0.75, eps=0.01, centered=True, momentum=0.5)
    p2.grad = torch.tensor([2.0], dtype=torch.float32, device=device)
    opt2.step()
    sd = copy.deepcopy(opt2.state_dict())
    assert "grad_avg" in sd["state"][0] and "momentum_buffer" in sd["state"][0]
    p3 = torch.nn.Parameter(torch.tensor(_np(p2, device).tolist(), dtype=torch.float32, device=device))
    opt3 = torch.optim.RMSprop([p3], lr=0.1, alpha=0.75, eps=0.01, centered=True, momentum=0.5)
    opt3.load_state_dict(sd)
    p2.grad = torch.tensor([1.5], dtype=torch.float32, device=device)
    p3.grad = torch.tensor([1.5], dtype=torch.float32, device=device)
    opt2.step()
    opt3.step()
    np.testing.assert_allclose(_np(p3, device), _np(p2, device), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# #18410: Autograd materialize_grads & seed/kwarg validation
# ---------------------------------------------------------------------------

def test_18410_autograd_materialize_grads_and_validation(device):
    x = torch.tensor([2.0, -3.0], dtype=torch.float64, device=device, requires_grad=True)
    unused = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64, device=device, requires_grad=True)

    gx, gz = torch.autograd.grad(x * x, (x, unused), torch.ones_like(x), materialize_grads=True)
    assert isinstance(gz, torch.Tensor)
    assert gz.is_leaf
    assert not gz.requires_grad
    np.testing.assert_allclose(_np(gx, device), [4.0, -6.0])
    np.testing.assert_allclose(_np(gz, device), [0.0, 0.0, 0.0])

    _, gz_cg = torch.autograd.grad(
        x * x, (x, unused), torch.ones_like(x), create_graph=True, materialize_grads=True
    )
    assert isinstance(gz_cg, torch.Tensor) and gz_cg.is_leaf and gz_cg.requires_grad

    jac, zero = torch.autograd.grad(
        x * x,
        (x, unused),
        torch.eye(2, dtype=x.dtype, device=device),
        is_grads_batched=True,
        materialize_grads=True,
    )
    assert tuple(jac.shape) == (2, 2)
    assert isinstance(zero, torch.Tensor) and zero.is_leaf
    assert tuple(zero.shape) == (3,)
    assert not zero.requires_grad

    no_rg = torch.tensor([1.0, 2.0], dtype=torch.float64, device=device, requires_grad=False)
    for kw in ({"allow_unused": True}, {"materialize_grads": True}):
        with pytest.raises(RuntimeError):
            torch.autograd.grad(x * x, (x, no_rg), torch.ones_like(x), **kw)

    # Seed & kwarg validation
    xv = torch.tensor([2.0, -3.0], dtype=torch.float64, device=device, requires_grad=True)
    with pytest.raises(RuntimeError):
        (xv * xv).backward()
    with pytest.raises(RuntimeError):
        torch.autograd.backward([xv * xv, (3.0 * xv).sum()])

    z = torch.tensor(1.0 + 2.0j, dtype=torch.complex64, device=device, requires_grad=True)
    out = z * (2.0 + 0.5j)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(out, z)
    with pytest.raises(RuntimeError):
        out.backward()
    with pytest.raises(RuntimeError):
        torch.autograd.grad(out, z, torch.tensor(0.5, dtype=torch.float32, device=device))
    with pytest.raises(RuntimeError):
        out.backward(torch.tensor(0.5, dtype=torch.float32, device=device))

    with pytest.raises(TypeError):
        torch.autograd.grad((xv * xv).sum(), xv, create_grap=True)
    with pytest.raises(TypeError):
        torch.autograd.backward((xv * xv).sum(), create_grap=True)
    with pytest.raises(TypeError):
        (xv * xv).sum().backward(create_grap=True)
    with pytest.raises(TypeError):
        torch.autograd.grad((xv * xv).sum(), xv, grad_outputs=[1.0])
    with pytest.raises(TypeError):
        (xv * xv).sum().backward(1.0)


# ---------------------------------------------------------------------------
# #18411: AMP scalar GradScaler and autocast MSE/BCE
# ---------------------------------------------------------------------------

def test_18411_amp_scalar_gradscaler_and_autocast_losses(device):
    loss16 = torch.tensor(2.0, dtype=torch.float16, device=device)
    scaled = torch.amp.GradScaler(device).scale(loss16)
    assert scaled.dtype == torch.float32
    np.testing.assert_allclose(_np(scaled, device), 131072.0, rtol=1e-5)

    scaled_small = torch.amp.GradScaler(device, init_scale=1024.0).scale(loss16)
    assert scaled_small.dtype == torch.float32
    np.testing.assert_allclose(_np(scaled_small, device), 2048.0, rtol=1e-5)

    loss_bf16 = torch.tensor(2.0, dtype=torch.bfloat16, device=device)
    scaled_bf = torch.amp.GradScaler(device).scale(loss_bf16)
    assert scaled_bf.dtype == torch.float32
    np.testing.assert_allclose(_np(scaled_bf, device), 131072.0, rtol=1e-5)

    with torch.autocast(device, dtype=torch.float16):
        pred = torch.tensor([400.0, 0.5, 0.25, 0.0], dtype=torch.float16, device=device)
        mse = F.mse_loss(pred, torch.zeros_like(pred))
        logits = torch.full((512,), 200.0, dtype=torch.float16, device=device)
        bce = F.binary_cross_entropy_with_logits(
            logits, torch.zeros_like(logits), reduction="sum"
        )
    assert mse.dtype == torch.float32
    np.testing.assert_allclose(_np(mse, device), 40000.078125, rtol=1e-5)
    assert bce.dtype == torch.float32
    np.testing.assert_allclose(_np(bce, device), 102400.0, rtol=1e-5)


# ---------------------------------------------------------------------------
# #18415: Optimizer load_state_dict dtype/device & inactive group manual grad
# ---------------------------------------------------------------------------

def test_18415_optimizer_restore_dtype_device_and_inactive_group(device):
    p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32, device="cpu"))
    old = torch.optim.Adam([p], lr=0.1, foreach=False)
    (p * p).sum().backward()
    old.step()

    q = torch.nn.Parameter(
        torch.tensor(p.detach().cpu().tolist(), dtype=torch.float64, device=device)
    )
    new = torch.optim.Adam([q], lr=0.1, foreach=False)
    new.load_state_dict(old.state_dict())
    m0 = new.state_dict()["state"][0]["exp_avg_sq"]
    assert m0.dtype == torch.float64
    assert m0.device.type == device
    if device == "cuda":
        m0.sync()
        assert m0.location() == "device"

    q.grad = torch.tensor([1e30], dtype=torch.float64, device=device)
    new.step()
    m1 = new.state_dict()["state"][0]["exp_avg_sq"]
    assert math.isfinite(float(_np(m1, device)[0]))
    np.testing.assert_allclose(_np(q, device), [1.82558629], rtol=1e-5, atol=1e-5)

    # Inactive parameter group with manual grad assignment
    for opt_cls in (torch.optim.SGD, torch.optim.RMSprop):
        pa = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32, device=device))
        pb = torch.nn.Parameter(torch.tensor([3.0], dtype=torch.float32, device=device))
        opt = opt_cls([{"params": [pa]}, {"params": [pb]}], lr=0.1)
        opt.zero_grad(set_to_none=True)
        pa.grad = torch.tensor([4.0], dtype=torch.float32, device=device)
        opt.step()
        np.testing.assert_allclose(_np(pb, device), [3.0], rtol=0, atol=0)
        if opt_cls is torch.optim.SGD:
            np.testing.assert_allclose(_np(pa, device), [1.6], rtol=1e-5)


# ---------------------------------------------------------------------------
# #18417: ChainedScheduler chaining & state_dict + ReduceLROnPlateau
# ---------------------------------------------------------------------------

def test_18417_chained_scheduler_and_plateau(device):
    lr = torch.optim.lr_scheduler

    def setup(factory, value=1.0):
        p = torch.nn.Parameter(torch.tensor([value], dtype=torch.float64, device=device))
        opt = torch.optim.SGD([p], lr=0.1)
        return p, opt, factory(opt)

    def update(bundle, metric=None):
        p, opt, s = bundle
        p.grad = torch.ones_like(p)
        opt.step()
        s.step() if metric is None else s.step(metric)
        return float(_np(p, device)[0]), float(opt.param_groups[0]["lr"])

    b1 = setup(
        lambda opt: lr.ChainedScheduler([lr.StepLR(opt, 2, 0.5), lr.ExponentialLR(opt, 0.9)])
    )
    t1 = [update(b1) for _ in range(3)]
    assert abs(t1[1][1] - 0.0405) < 1e-8
    assert abs(t1[2][0] - 0.7695) < 1e-8

    # Chaining StepLR with MultiStepLR, PolynomialLR, CosineAnnealingLR
    b_ms = setup(
        lambda opt: lr.ChainedScheduler([lr.StepLR(opt, 2, 0.5), lr.MultiStepLR(opt, [1, 2], 0.5)])
    )
    t_ms = [update(b_ms) for _ in range(2)]
    assert abs(t_ms[0][1] - 0.05) < 1e-8
    assert abs(t_ms[1][1] - 0.0125) < 1e-8

    b_poly = setup(
        lambda opt: lr.ChainedScheduler([lr.StepLR(opt, 2, 0.5), lr.PolynomialLR(opt, total_iters=4, power=1.0)])
    )
    t_poly = [update(b_poly) for _ in range(2)]
    assert abs(t_poly[1][1] - 0.025) < 1e-8

    b_cos = setup(
        lambda opt: lr.ChainedScheduler([lr.StepLR(opt, 2, 0.5), lr.CosineAnnealingLR(opt, T_max=4)])
    )
    t_cos = [update(b_cos) for _ in range(2)]
    assert abs(t_cos[1][1] - 0.025) < 1e-8

    # Resume parity
    def fac2(opt):
        return lr.ChainedScheduler([lr.StepLR(opt, 2, 0.5), lr.StepLR(opt, 3, 0.4)])

    old = setup(fac2)
    update(old)
    update(old)
    ms = float(_np(old[0], device)[0])
    os_ = copy.deepcopy(old[1].state_dict())
    ss_ = copy.deepcopy(old[2].state_dict())
    assert ss_
    cont = [update(old), update(old)]
    new = setup(fac2, ms)
    new[2].load_state_dict(ss_)
    new[1].load_state_dict(os_)
    resumed = [update(new), update(new)]
    assert abs(resumed[0][1] - cont[0][1]) < 1e-8
    assert abs(resumed[1][0] - cont[1][0]) < 1e-8


# ---------------------------------------------------------------------------
# #18423: torch.func grad/functional_call strict/vmap randomness
# ---------------------------------------------------------------------------

def test_18423_torch_func_vmap_randomness_and_strict(device):
    x = torch.tensor(3.0, dtype=torch.float64, device=device)
    np.testing.assert_allclose(_np(torch.func.grad(lambda z: z * z)(x), device), 6.0)
    np.testing.assert_allclose(_np(torch.func.jacrev(lambda z: z * z)(x), device), 6.0)
    np.testing.assert_allclose(
        _np(torch.func.grad(torch.func.grad(lambda z: z * z * z))(x), device), 18.0
    )

    lin = torch.nn.Linear(2, 2, bias=True).to(device=device, dtype=torch.float64)
    inp = torch.ones((1, 2), dtype=torch.float64, device=device)
    with pytest.raises(RuntimeError):
        torch.func.functional_call(lin, {"weight": lin.weight}, (inp,), strict=True)

    a = torch.zeros((4, 3), dtype=torch.float64, device=device)
    torch.manual_seed(144)
    out_same = _np(torch.func.vmap(lambda v: torch.rand_like(v), randomness="same")(a), device)
    for k in range(1, 4):
        np.testing.assert_array_equal(out_same[0], out_same[k])

    torch.manual_seed(144)
    out_diff = _np(torch.func.vmap(lambda v: torch.rand_like(v), randomness="different")(a), device)
    assert not np.allclose(out_diff[0], out_diff[1])

    with pytest.raises(RuntimeError):
        torch.func.vmap(lambda v: torch.rand_like(v))(a)


# ---------------------------------------------------------------------------
# #18481: clip_grad_norm_ complex128, empty norms, max_norm=inf
# ---------------------------------------------------------------------------

def test_18481_clip_grad_norm_complex128_empty_inf(device):
    def mk(grad, dt=torch.float32):
        g = torch.tensor(grad, dtype=dt, device=device)
        p = torch.nn.Parameter(torch.zeros_like(g))
        p.grad = g
        return p

    for strict in (False, True):
        p = mk([3e20 + 4e20j], torch.complex128)
        norm = torch.nn.utils.clip_grad_norm_([p], 2.5e20, error_if_nonfinite=strict)
        assert norm.dtype == torch.float64
        np.testing.assert_allclose(_np(norm, device), 5e20, rtol=1e-6)
        got = complex(_np(p.grad, device)[0])
        np.testing.assert_allclose([got.real, got.imag], [1.5e20, 2.0e20], rtol=1e-5)

    # Homogeneous float16/bfloat16 retains norm dtype
    for dt in (torch.float16, torch.bfloat16):
        p = mk([3.0, 4.0], dt)
        norm = torch.nn.utils.clip_grad_norm_([p], 10.0)
        assert norm.dtype == dt

    # Empty tensor with negative norm raises before mutating nonempty grad
    for nt in (-float("inf"), -2.0):
        pa, pb = mk([]), mk([3.0, 4.0])
        with pytest.raises(RuntimeError):
            torch.nn.utils.clip_grad_norm_([pa, pb], 1.0, norm_type=nt, foreach=False)
        np.testing.assert_allclose(_np(pb.grad, device), [3.0, 4.0])

    # All-empty with norm_type=inf returns 0.0
    p_empty = mk([])
    n_inf = torch.nn.utils.clip_grad_norm_([p_empty], 1.0, norm_type=float("inf"))
    assert float(_np(n_inf, device)) == 0.0

    # max_norm=inf with nonfinite grad propagates NaN into grad entries
    for bad in (float("inf"), float("nan")):
        p = mk([3.0, bad, 4.0])
        torch.nn.utils.clip_grad_norm_([p], float("inf"))
        assert np.all(np.isnan(_np(p.grad, device)))


# ---------------------------------------------------------------------------
# #18482: Activation checkpoint module arg, closures/dataclasses, detach, CUDA RNG
# ---------------------------------------------------------------------------

def test_18482_checkpoint_captures_detach_and_explicit_cuda_rng(device):
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64, device=device)
            )

        def forward(self, v):
            return (v * self.weight).square()

    def block_kw(v, *, layer):
        return layer(v)

    def block_pos(v, layer):
        return layer(v)

    layer = Layer()
    x = torch.tensor([0.5, 1.5, -1.0], dtype=torch.float64, device=device, requires_grad=True)
    y_ref = block_kw(x, layer=layer)
    dx_ref, dw_ref = torch.autograd.grad(y_ref.sum(), (x, layer.weight))

    for call in (
        lambda: checkpoint(block_kw, x, layer=layer, use_reentrant=False),
        lambda: checkpoint(block_pos, x, layer, use_reentrant=False),
    ):
        y_ck = call()
        dx_ck, dw_ck = torch.autograd.grad(y_ck.sum(), (x, layer.weight), allow_unused=True)
        assert dw_ck is not None
        np.testing.assert_allclose(_np(dx_ck, device), _np(dx_ref, device), rtol=1e-6)
        np.testing.assert_allclose(_np(dw_ck, device), _np(dw_ref, device), rtol=1e-6)

    # Callable instance, bound method owner, and dataclass captured in closure/partial
    class CallableObj:
        def __init__(self, w):
            self.w = w

        def __call__(self, v):
            return (v * self.w).square()

        def method(self, v):
            return (v * self.w).square()

    w_obj = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64, device=device, requires_grad=True)
    obj = CallableObj(w_obj)
    for fn in (obj, obj.method):
        y_c = checkpoint(fn, x, use_reentrant=False)
        dx_c, dw_c = torch.autograd.grad(y_c.sum(), (x, w_obj), allow_unused=True)
        assert dw_c is not None
        np.testing.assert_allclose(_np(dw_c, device), _np(dw_ref, device), rtol=1e-6)

    @dataclasses.dataclass
    class Box:
        w: torch.Tensor

    box = Box(w=w_obj)
    y_dc = checkpoint(lambda v: (v * box.w).square(), x, use_reentrant=False)
    _, dw_dc = torch.autograd.grad(y_dc.sum(), (x, w_obj), allow_unused=True)
    assert dw_dc is not None
    np.testing.assert_allclose(_np(dw_dc, device), _np(dw_ref, device), rtol=1e-6)

    y_part = checkpoint(functools.partial(lambda b, v: (v * b.w).square(), box), x, use_reentrant=False)
    _, dw_part = torch.autograd.grad(y_part.sum(), (x, w_obj), allow_unused=True)
    assert dw_part is not None
    np.testing.assert_allclose(_np(dw_part, device), _np(dw_ref, device), rtol=1e-6)

    # Detached float output must not have requires_grad=True
    xd = torch.ones(4, device=device, requires_grad=True)
    yd = checkpoint(lambda a: a.square().detach(), xd, use_reentrant=False)
    assert not yd.requires_grad
    with pytest.raises(RuntimeError, match="does not require grad"):
        torch.autograd.grad(yd.sum(), xd)

    # Explicit CUDA tensor with ambient jt.flags.use_cuda=0 preserves CUDA RNG
    if device == "cuda":
        with jt.flag_scope(use_cuda=0):
            def eval_rng(use_ckpt):
                torch.manual_seed(31917)
                xr = torch.ones(64, dtype=torch.float64, device="cuda", requires_grad=True)
                if use_ckpt:
                    yr = checkpoint(
                        lambda a: a * torch.rand_like(a),
                        xr,
                        use_reentrant=False,
                        preserve_rng_state=True,
                    )
                else:
                    yr = xr * torch.rand_like(xr)
                vals = _np(yr, "cuda").tolist()
                _ = _np(torch.rand(16, dtype=torch.float64, device="cuda"), "cuda")
                gr = _np(torch.autograd.grad(yr.sum(), xr)[0], "cuda").tolist()
                tail = _np(torch.rand(16, dtype=torch.float64, device="cuda"), "cuda").tolist()
                return vals, gr, tail

            reg = eval_rng(False)
            rep = eval_rng(True)
            assert reg[0] == rep[0]
            np.testing.assert_allclose(rep[0], rep[1], rtol=0, atol=1e-12)
            assert reg[2] == rep[2]
