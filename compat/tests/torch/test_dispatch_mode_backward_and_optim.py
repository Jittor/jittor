"""Regression tests for backward, in-place tensor methods, and optimizer events under TorchDispatchMode."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


_NOISE = frozenset((
    "aten.clone.default", "aten.detach.default", "aten.alias.default",
    "aten.slice.Tensor", "aten.select.int", "aten.view.default",
    "aten._unsafe_view.default", "aten.reshape.default",
    "aten._to_copy.default", "aten.empty.memory_format",
    "aten.empty_strided.default", "aten.as_strided.default",
    "aten.expand.default", "aten.t.default", "aten.transpose.int",
    "aten._local_scalar_dense.default", "aten.is_pinned.default",
    "aten._pin_memory.default", "aten.contiguous.default",
))


class _StreamRecorder(TorchDispatchMode):
    def __init__(self, *, filter_copy=True):
        self.events = []
        self.filter_copy = filter_copy

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # Every tensor-like argument delivered to __torch_dispatch__ must be a torch.Tensor.
        def _check(v, where):
            if isinstance(v, (list, tuple)):
                for item in v:
                    _check(item, where)
            elif not isinstance(v, torch.Tensor) and hasattr(v, "shape") and hasattr(v, "dtype"):
                raise AssertionError(f"Non-Tensor var leaked into {func} ({where}): {type(v)}")
        _check(args, "args")
        for k, v in kwargs.items():
            _check(v, f"kwarg {k}")
        name = str(func)
        if name.startswith("torch.ops."):
            name = name[len("torch.ops."):]
        if not name.startswith("profiler.") and name not in _NOISE:
            if not (self.filter_copy and name == "aten.copy_.default"):
                self.events.append((name, args, dict(kwargs)))
        return func(*args, **kwargs)


def test_backward_mul_sum_events_and_grad():
    p_ref = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
    (p_ref * p_ref).sum().backward()

    p = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
    loss = (p * p).sum()
    rec = _StreamRecorder()
    with rec:
        loss.backward()
    names = [ev[0] for ev in rec.events]
    assert names == [
        "aten.ones_like.default",
        "aten.mul.Tensor",
        "aten.mul.Tensor",
        "aten.add.Tensor",
    ]
    assert torch.allclose(p.grad, p_ref.grad)


def test_backward_linear_sum_events_and_grads():
    torch.manual_seed(0)
    lin_ref = nn.Linear(4, 3)
    x_ref = torch.ones(2, 4, requires_grad=True)
    lin_ref(x_ref).sum().backward()

    torch.manual_seed(0)
    lin = nn.Linear(4, 3)
    x = torch.ones(2, 4, requires_grad=True)
    out = lin(x).sum()
    rec = _StreamRecorder()
    with rec:
        out.backward()
    names = [ev[0] for ev in rec.events]
    assert names == [
        "aten.ones_like.default",
        "aten.mm.default",
        "aten.mm.default",
        "aten.sum.dim_IntList",
    ]
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5)
    assert torch.allclose(lin.weight.grad, lin_ref.weight.grad, atol=1e-5)
    assert torch.allclose(lin.bias.grad, lin_ref.bias.grad, atol=1e-5)


def test_backward_layernorm_sum_emits_fused_backward_without_forward_leaks():
    torch.manual_seed(0)
    ln_ref = nn.LayerNorm(4)
    x_ref = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 0.5, -1.0, 3.5]], requires_grad=True)
    ln_ref(x_ref).sum().backward()

    torch.manual_seed(0)
    ln = nn.LayerNorm(4)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 0.5, -1.0, 3.5]], requires_grad=True)
    out = ln(x).sum()
    rec = _StreamRecorder()
    with rec:
        out.backward()
    names = [ev[0] for ev in rec.events]
    assert names == [
        "aten.ones_like.default",
        "aten.native_layer_norm_backward.default",
    ]
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5)
    assert torch.allclose(ln.weight.grad, ln_ref.weight.grad, atol=1e-5)
    assert torch.allclose(ln.bias.grad, ln_ref.bias.grad, atol=1e-5)


def test_backward_mse_loss_and_direct_native_layer_norm_backward():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    loss = F.mse_loss(x, torch.zeros_like(x))
    rec = _StreamRecorder()
    with rec:
        loss.backward()
    assert rec.events and rec.events[0][0] == "aten.ones_like.default"
    assert x.grad is not None

    inp = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
    w = torch.ones(4)
    b = torch.zeros(4)
    mean = inp.mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(((inp - mean) ** 2).mean(dim=-1, keepdim=True) + 1e-5)
    grad_out = torch.ones_like(inp)
    rec2 = _StreamRecorder()
    with rec2:
        dx, dw, db = torch.ops.aten.native_layer_norm_backward.default(
            grad_out, inp, [4], mean, rstd, w, b, [True, True, True]
        )
    assert [ev[0] for ev in rec2.events] == ["aten.native_layer_norm_backward.default"]
    assert tuple(dx.shape) == (2, 4) and tuple(dw.shape) == (4,) and tuple(db.shape) == (4,)


def test_inplace_tensor_methods_emit_inplace_aten_events():
    src = torch.full((2, 3), 7.0)
    other = torch.full((2, 3), 2.0)

    cases = [
        ("zero_", lambda t: t.zero_(), "aten.zero_.default", torch.zeros(2, 3)),
        ("fill_", lambda t: t.fill_(5.0), "aten.fill_.Scalar", torch.full((2, 3), 5.0)),
        ("add_", lambda t: t.add_(other), "aten.add_.Tensor", torch.full((2, 3), 3.0)),
        ("add_alpha", lambda t: t.add_(other, alpha=0.5), "aten.add_.Tensor", torch.full((2, 3), 2.0)),
        ("sub_", lambda t: t.sub_(other), "aten.sub_.Tensor", torch.full((2, 3), -1.0)),
        ("mul_", lambda t: t.mul_(other), "aten.mul_.Tensor", torch.full((2, 3), 2.0)),
        ("div_", lambda t: t.div_(other), "aten.div_.Tensor", torch.full((2, 3), 0.5)),
        ("copy_", lambda t: t.copy_(src), "aten.copy_.default", torch.full((2, 3), 7.0)),
        ("lerp_", lambda t: t.lerp_(src, 0.5), "aten.lerp_.Scalar", torch.full((2, 3), 4.0)),
        ("addcmul_", lambda t: t.addcmul_(other, src, value=0.5), "aten.addcmul_.default", torch.full((2, 3), 8.0)),
        ("addcdiv_", lambda t: t.addcdiv_(src, other, value=2.0), "aten.addcdiv_.default", torch.full((2, 3), 8.0)),
    ]
    for label, fn, expected_op, expected_val in cases:
        t = torch.ones(2, 3)
        rec = _StreamRecorder(filter_copy=False)
        with rec, torch.no_grad():
            ret = fn(t)
        assert ret is t, label
        assert [ev[0] for ev in rec.events] == [expected_op], f"{label}: {[ev[0] for ev in rec.events]}"
        assert torch.allclose(t, expected_val), label


def test_module_and_optimizer_zero_grad_events():
    ml = nn.Linear(2, 2)
    ml.weight.grad = torch.ones(2, 2)
    ml.bias.grad = torch.ones(2)
    w_grad_ref, b_grad_ref = ml.weight.grad, ml.bias.grad

    rec_keep = _StreamRecorder(filter_copy=False)
    with rec_keep, torch.no_grad():
        ml.zero_grad(set_to_none=False)
    assert [ev[0] for ev in rec_keep.events] == ["aten.zero_.default", "aten.zero_.default"]
    assert ml.weight.grad is w_grad_ref and ml.bias.grad is b_grad_ref
    assert torch.allclose(ml.weight.grad, torch.zeros(2, 2))

    rec_none = _StreamRecorder(filter_copy=False)
    with rec_none, torch.no_grad():
        ml.zero_grad(set_to_none=True)
    assert rec_none.events == []
    assert ml.weight.grad is None and ml.bias.grad is None

    p1 = nn.Parameter(torch.ones(2, 2))
    p2 = nn.Parameter(torch.ones(2, 2))
    p1.grad = torch.ones(2, 2)
    p2.grad = torch.ones(2, 2)
    opt = torch.optim.SGD([p1, p2], lr=0.1)
    rec_opt_keep = _StreamRecorder(filter_copy=False)
    with rec_opt_keep, torch.no_grad():
        opt.zero_grad(set_to_none=False)
    assert [ev[0] for ev in rec_opt_keep.events] == ["aten.zero_.default", "aten.zero_.default"]
    assert torch.allclose(p1.grad, torch.zeros(2, 2))

    rec_opt_none = _StreamRecorder(filter_copy=False)
    with rec_opt_none, torch.no_grad():
        opt.zero_grad(set_to_none=True)
    assert rec_opt_none.events == []


def _make_pair():
    p1 = nn.Parameter(torch.ones(2, 2))
    p2 = nn.Parameter(torch.ones(2, 2))
    p1.grad = torch.ones(2, 2)
    p2.grad = torch.ones(2, 2)
    return [p1, p2]


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_sgd_step_emits_inplace_add_and_matches_values(momentum):
    ref_params = _make_pair()
    ref_opt = torch.optim.SGD(ref_params, lr=0.1, momentum=momentum)
    ref_opt.step()

    params = _make_pair()
    opt = torch.optim.SGD(params, lr=0.1, momentum=momentum)
    rec = _StreamRecorder(filter_copy=False)
    with rec, torch.no_grad():
        opt.step()
    assert [ev[0] for ev in rec.events] == ["aten.add_.Tensor", "aten.add_.Tensor"]
    for ev in rec.events:
        assert ev[2].get("alpha") == pytest.approx(-0.1)
    for p, pr in zip(params, ref_params):
        assert torch.allclose(p, pr, atol=1e-6)


@pytest.mark.parametrize("foreach", [False, None])
def test_adam_step_emits_inplace_sequence_with_no_raw_vars_and_matches_values(foreach):
    ref_params = _make_pair()
    ref_opt = torch.optim.Adam(ref_params, lr=0.01, **({} if foreach is None else {"foreach": foreach}))
    ref_opt.step()

    params = _make_pair()
    opt = torch.optim.Adam(params, lr=0.01, **({} if foreach is None else {"foreach": foreach}))
    rec = _StreamRecorder(filter_copy=False)
    with rec, torch.no_grad():
        opt.step()
    names = [ev[0] for ev in rec.events]
    expected_per_param = [
        "aten.add_.Tensor",
        "aten.lerp_.Scalar",
        "aten.mul_.Tensor",
        "aten.addcmul_.default",
        "aten.sqrt.default",
        "aten.div.Tensor",
        "aten.add_.Tensor",
        "aten.addcdiv_.default",
    ]
    assert names == [
        "aten.lift_fresh.default",
        "aten.zeros_like.default",
        "aten.zeros_like.default",
        "aten.lift_fresh.default",
        "aten.zeros_like.default",
        "aten.zeros_like.default",
        *expected_per_param,
        *expected_per_param,
    ]
    for p, pr in zip(params, ref_params):
        assert torch.allclose(p, pr, atol=1e-6)

    # Verify step 2 outside TorchDispatchMode continues seamlessly from the same state.
    for p in ref_params:
        p.grad = torch.full((2, 2), 0.5)
    for p in params:
        p.grad = torch.full((2, 2), 0.5)
    ref_opt.step()
    opt.step()
    for p, pr in zip(params, ref_params):
        assert torch.allclose(p, pr, atol=1e-5)


def test_backward_explicit_gradient_skips_ones_like():
    p_ref = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
    grad_out = torch.full((2, 3), 2.0)
    (p_ref * p_ref).backward(grad_out)

    p = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
    out = p * p
    rec = _StreamRecorder()
    with rec:
        out.backward(grad_out)
    names = [ev[0] for ev in rec.events]
    assert "aten.ones_like.default" not in names
    assert names == ["aten.mul.Tensor", "aten.mul.Tensor", "aten.add.Tensor"]
    assert torch.allclose(p.grad, p_ref.grad)


def test_sgd_momentum_second_step_emits_mul_and_add_inplace():
    ref_params = _make_pair()
    ref_opt = torch.optim.SGD(ref_params, lr=0.1, momentum=0.9)
    ref_opt.step()
    for p in ref_params:
        p.grad = torch.full((2, 2), 0.5)
    ref_opt.step()

    params = _make_pair()
    opt = torch.optim.SGD(params, lr=0.1, momentum=0.9)
    with _StreamRecorder(filter_copy=False), torch.no_grad():
        opt.step()
    for p in params:
        p.grad = torch.full((2, 2), 0.5)
    rec2 = _StreamRecorder(filter_copy=False)
    with rec2, torch.no_grad():
        opt.step()
    assert [ev[0] for ev in rec2.events] == [
        "aten.mul_.Tensor", "aten.add_.Tensor", "aten.add_.Tensor",
        "aten.mul_.Tensor", "aten.add_.Tensor", "aten.add_.Tensor",
    ]
    for p, pr in zip(params, ref_params):
        assert torch.allclose(p, pr, atol=1e-6)


def test_adamw_step_emits_decoupled_weight_decay_and_matches_values():
    ref_params = _make_pair()
    ref_opt = torch.optim.AdamW(ref_params, lr=0.01, weight_decay=0.1, foreach=False)
    ref_opt.step()

    params = _make_pair()
    opt = torch.optim.AdamW(params, lr=0.01, weight_decay=0.1, foreach=False)
    rec = _StreamRecorder(filter_copy=False)
    with rec, torch.no_grad():
        opt.step()
    names = [ev[0] for ev in rec.events]
    assert "aten.mul_.Tensor" in names
    assert "aten.lerp_.Scalar" in names
    assert "aten.addcmul_.default" in names
    assert "aten.addcdiv_.default" in names
    for p, pr in zip(params, ref_params):
        assert torch.allclose(p, pr, atol=1e-6)


def test_backward_partial_reduction_and_transpose_matmul():
    # Partial reduction with keepdim=False: (x.sum(dim=1) * w).sum().backward()
    x1_ref = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_(True)
    w1_ref = torch.tensor([2.0, -3.0], requires_grad=True)
    (x1_ref.sum(dim=1) * w1_ref).sum().backward()

    x1 = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_(True)
    w1 = torch.tensor([2.0, -3.0], requires_grad=True)
    loss1 = (x1.sum(dim=1) * w1).sum()
    rec1 = _StreamRecorder()
    with rec1:
        loss1.backward()
    assert rec1.events and rec1.events[0][0] == "aten.ones_like.default"
    assert "aten.mul.Tensor" in [ev[0] for ev in rec1.events]
    assert torch.allclose(x1.grad, x1_ref.grad, atol=1e-5)
    assert torch.allclose(w1.grad, w1_ref.grad, atol=1e-5)

    # Transpose before matmul: (x.t() @ w).sum().backward()
    x2_ref = torch.arange(6, dtype=torch.float32).reshape(3, 2).requires_grad_(True)
    w2_ref = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_(True)
    (x2_ref.t() @ w2_ref).sum().backward()

    x2 = torch.arange(6, dtype=torch.float32).reshape(3, 2).requires_grad_(True)
    w2 = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_(True)
    loss2 = (x2.t() @ w2).sum()
    rec2 = _StreamRecorder()
    with rec2:
        loss2.backward()
    assert [ev[0] for ev in rec2.events] == [
        "aten.ones_like.default",
        "aten.mm.default",
        "aten.mm.default",
    ]
    assert torch.allclose(x2.grad, x2_ref.grad, atol=1e-5)
    assert torch.allclose(w2.grad, w2_ref.grad, atol=1e-5)


def test_backward_3d_linear_and_division_without_nans():
    torch.manual_seed(0)
    lin_ref = nn.Linear(4, 5)
    x_ref = torch.ones(2, 3, 4, requires_grad=True)
    lin_ref(x_ref).sum().backward()

    torch.manual_seed(0)
    lin = nn.Linear(4, 5)
    x = torch.ones(2, 3, 4, requires_grad=True)
    out = lin(x).sum()
    rec = _StreamRecorder()
    with rec:
        out.backward()
    assert [ev[0] for ev in rec.events] == [
        "aten.ones_like.default",
        "aten.mm.default",
        "aten.mm.default",
        "aten.sum.dim_IntList",
    ]
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5)
    assert torch.allclose(lin.weight.grad, lin_ref.weight.grad, atol=1e-5)
    assert torch.allclose(lin.bias.grad, lin_ref.bias.grad, atol=1e-5)

    # Division backward must not fabricate zero denominators producing inf/nan.
    xd_ref = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    (1.0 / (xd_ref + 2.0)).sum().backward()

    xd = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    ld = (1.0 / (xd + 2.0)).sum()
    non_finite = []

    class _FiniteCheckMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            res = func(*args, **(kwargs or {}))
            if isinstance(res, torch.Tensor) and res.is_floating_point():
                if not bool(torch.isfinite(res).all().item()):
                    non_finite.append(str(func))
            return res

    with _FiniteCheckMode():
        ld.backward()
    assert non_finite == [], f"Non-finite backward outputs: {non_finite}"
    assert torch.allclose(xd.grad, xd_ref.grad, atol=1e-5)


def test_backward_layernorm_nobias_residual_and_inputs_and_released():
    # Residual add ln(x) + x with bias=False and custom eps=1e-3 must keep bias=None.
    torch.manual_seed(0)
    ln_ref = nn.LayerNorm(4, bias=False, eps=1e-3)
    x_ref = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 0.5, -1.0, 3.5]], requires_grad=True)
    (ln_ref(x_ref) + x_ref).sum().backward()

    torch.manual_seed(0)
    ln = nn.LayerNorm(4, bias=False, eps=1e-3)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 0.5, -1.0, 3.5]], requires_grad=True)
    out = (ln(x) + x).sum()
    rec = _StreamRecorder()
    with rec:
        out.backward()
    names = [ev[0] for ev in rec.events]
    assert names == [
        "aten.ones_like.default",
        "aten.native_layer_norm_backward.default",
        "aten.add.Tensor",
    ]
    ln_args = rec.events[1][1]
    assert ln_args[6] is None  # bias is None, NOT residual x
    assert list(ln_args[7]) == [True, True, False]
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5)
    assert torch.allclose(ln.weight.grad, ln_ref.weight.grad, atol=1e-5)

    # inputs=[x] skips weight/bias backward events.
    lin = nn.Linear(4, 3)
    xin = torch.ones(2, 4, requires_grad=True)
    yin = lin(xin).sum()
    rec_in = _StreamRecorder()
    with rec_in:
        yin.backward(inputs=[xin])
    assert [ev[0] for ev in rec_in.events] == ["aten.ones_like.default", "aten.mm.default"]
    assert xin.grad is not None and lin.weight.grad is None and lin.bias.grad is None

    # Second backward on released graph raises RuntimeError cleanly.
    pr = nn.Parameter(torch.ones(2, 3))
    yr = (pr * pr).sum()
    yr.backward()
    rec_rel = _StreamRecorder()
    with pytest.raises(RuntimeError):
        with rec_rel:
            yr.backward()


def test_optimizer_positional_closure_and_sgd_maximize_weight_decay():
    # Positional closure opt.step(closure) on SGD and Adam.
    for opt_cls, kw in ((torch.optim.SGD, {"lr": 0.1}), (torch.optim.Adam, {"lr": 0.01, "foreach": False})):
        p_ref = nn.Parameter(torch.tensor([2.0, -3.0]))
        opt_ref = opt_cls([p_ref], **kw)

        def closure_ref():
            opt_ref.zero_grad()
            loss = (p_ref * p_ref).sum()
            loss.backward()
            return loss

        loss_ref = opt_ref.step(closure_ref)

        p = nn.Parameter(torch.tensor([2.0, -3.0]))
        opt = opt_cls([p], **kw)

        def closure():
            opt.zero_grad()
            loss = (p * p).sum()
            loss.backward()
            return loss

        rec = _StreamRecorder(filter_copy=False)
        with rec:
            loss_got = opt.step(closure)
        assert torch.allclose(loss_got, loss_ref, atol=1e-5)
        assert torch.allclose(p, p_ref, atol=1e-5)
        names = [ev[0] for ev in rec.events]
        expected_step_op = "aten.add_.Tensor" if opt_cls is torch.optim.SGD else "aten.addcdiv_.default"
        assert expected_step_op in names

    # SGD with weight_decay>0 and maximize=True: d_p = -grad + wd * p; p.add_(d_p, alpha=-lr).
    pm_ref = nn.Parameter(torch.tensor([2.0, -3.0]))
    pm_ref.grad = torch.tensor([0.5, -1.0])
    torch.optim.SGD([pm_ref], lr=0.1, weight_decay=0.2, maximize=True).step()

    pm = nn.Parameter(torch.tensor([2.0, -3.0]))
    pm.grad = torch.tensor([0.5, -1.0])
    rec_m = _StreamRecorder(filter_copy=False)
    with rec_m, torch.no_grad():
        torch.optim.SGD([pm], lr=0.1, weight_decay=0.2, maximize=True).step()
    assert [ev[0] for ev in rec_m.events] == [
        "aten.neg.default", "aten.add.Tensor", "aten.add_.Tensor",
    ]
    assert torch.allclose(pm, pm_ref, atol=1e-6)


def test_adam_eager_step1_then_dispatch_step2_and_empty_grad_noop():
    ref_params = _make_pair()
    ref_opt = torch.optim.Adam(ref_params, lr=0.01, foreach=False)
    ref_opt.step()

    params = _make_pair()
    opt = torch.optim.Adam(params, lr=0.01, foreach=False)
    opt.step()  # Eager step 1 outside TorchDispatchMode

    for p in ref_params:
        p.grad = torch.full((2, 2), 0.5)
    for p in params:
        p.grad = torch.full((2, 2), 0.5)
    ref_opt.step()

    rec = _StreamRecorder(filter_copy=False)
    with rec, torch.no_grad():
        opt.step()
    names = [ev[0] for ev in rec.events]
    expected_per_param = [
        "aten.add_.Tensor",
        "aten.lerp_.Scalar",
        "aten.mul_.Tensor",
        "aten.addcmul_.default",
        "aten.sqrt.default",
        "aten.div.Tensor",
        "aten.add_.Tensor",
        "aten.addcdiv_.default",
    ]
    # No spurious lift_fresh or zeros_like on step 2 after eager step 1.
    assert names == expected_per_param + expected_per_param
    for p, pr in zip(params, ref_params):
        assert torch.allclose(p, pr, atol=1e-6)

    # Step 3 eager continues cleanly from wrapped moments/variances written back on step 2.
    for p in ref_params:
        p.grad = torch.full((2, 2), -0.25)
    for p in params:
        p.grad = torch.full((2, 2), -0.25)
    ref_opt.step()
    opt.step()
    for p, pr in zip(params, ref_params):
        assert torch.allclose(p, pr, atol=1e-5)

    # No-grad step is a complete no-op (no events).
    opt.zero_grad(set_to_none=True)
    rec_empty = _StreamRecorder(filter_copy=False)
    with rec_empty, torch.no_grad():
        opt.step()
    assert rec_empty.events == []


def test_backward_batched_3d_matmul_and_layernorm_custom_eps():
    a_ref = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).requires_grad_(True)
    b_ref = torch.arange(40, dtype=torch.float32).reshape(2, 4, 5).requires_grad_(True)
    (a_ref @ b_ref).sum().backward()

    a = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).requires_grad_(True)
    b = torch.arange(40, dtype=torch.float32).reshape(2, 4, 5).requires_grad_(True)
    out = (a @ b).sum()
    rec = _StreamRecorder()
    with rec:
        out.backward()
    assert [ev[0] for ev in rec.events] == [
        "aten.ones_like.default",
        "aten.bmm.default",
        "aten.bmm.default",
    ]
    assert torch.allclose(a.grad, a_ref.grad, atol=1e-5)
    assert torch.allclose(b.grad, b_ref.grad, atol=1e-5)

    # LayerNorm with elementwise_affine=False, 2D normalized_shape, and custom eps=1e-2.
    ln = nn.LayerNorm((2, 4), elementwise_affine=False, eps=1e-2)
    x = torch.zeros(3, 2, 4, requires_grad=True)
    y = (ln(x) + x).sum()
    rec_ln = _StreamRecorder()
    with rec_ln:
        y.backward()
    ln_ev = [ev for ev in rec_ln.events if ev[0] == "aten.native_layer_norm_backward.default"]
    assert len(ln_ev) == 1
    assert list(ln_ev[0][1][2]) == [2, 4]
    # For all-zero x, rstd = 1 / sqrt(0 + 1e-2) = 10.0 (would be ~316.2 if eps=1e-5).
    assert torch.allclose(ln_ev[0][1][4], torch.full((3, 1, 1), 10.0), atol=1e-3)


def test_raw_var_nested_and_inplace_sync_and_released_no_events():
    jt = pytest.importorskip("jittor")

    # Released graph emits 0 events (no spurious ones_like).
    p = nn.Parameter(torch.ones(2, 3))
    y = (p * p).sum()
    y.backward()
    rec_rel = _StreamRecorder()
    with pytest.raises(RuntimeError):
        with rec_rel:
            y.backward()
    assert rec_rel.events == []

    # Empty-grad step does not increment optimizer n_step.
    p_ng = nn.Parameter(torch.ones(2, 2))
    opt_sgd = torch.optim.SGD([p_ng], lr=0.1)
    opt_adam = torch.optim.Adam([p_ng], lr=0.01)
    with _StreamRecorder(filter_copy=False), torch.no_grad():
        opt_sgd.step()
        opt_adam.step()
    assert int(getattr(opt_sgd, "n_step", 0)) == 0
    assert int(getattr(opt_adam, "n_step", 0)) == 0

    # Raw jt.Var in nested list args, kwargs out=, and unmaterialized in-place target.
    raw_a = jt.ones((2,)) + 1.0  # unmaterialized raw jt.Var (value 2)
    raw_b = jt.ones((2,)) * 3.0  # unmaterialized raw jt.Var (value 3)
    raw_out = jt.zeros((4,))
    raw_inplace = jt.ones((2, 2)) + 0.0  # unmaterialized raw jt.Var (value 1)
    assert type(raw_a) is jt.Var and type(raw_inplace) is jt.Var

    rec_raw = _StreamRecorder(filter_copy=False)
    with rec_raw, torch.no_grad():
        torch.ops.aten.cat.out([raw_a, raw_b], 0, out=raw_out)
        torch.ops.aten.add_.Tensor(raw_inplace, 4.0)
    assert raw_out.numpy().tolist() == [2.0, 2.0, 3.0, 3.0]
    assert raw_inplace.numpy().tolist() == [[5.0, 5.0], [5.0, 5.0]]
