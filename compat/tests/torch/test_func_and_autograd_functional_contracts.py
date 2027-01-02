"""Regression tests for ``torch.func`` and ``torch.autograd.functional`` contracts."""

import inspect
import warnings

import numpy as np
import pytest
import torch
import torch.autograd.functional as F
import torch.func as TF


_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _x(device):
    return torch.tensor([1.0, 2.0], device=device, requires_grad=True)


def _y(device):
    return torch.tensor([3.0, 4.0], device=device, requires_grad=True)


def _mk_linear(weight, bias, device):
    model = torch.nn.Linear(len(weight[0]), len(weight)).to(device)
    with torch.no_grad():
        model.weight.copy_(torch.tensor(weight, dtype=torch.float32, device=device))
        model.bias.copy_(torch.tensor(bias, dtype=torch.float32, device=device))
    return model


def test_public_surface_metadata_and_signatures():
    # torch.autograd.functional metadata
    assert F.__all__ == ["vjp", "jvp", "jacobian", "hessian", "hvp", "vhp"]
    assert not hasattr(F, "jt")
    for name in F.__all__:
        assert callable(getattr(F, name))

    # torch.func metadata & vmap identity
    assert hasattr(TF, "__all__")
    for name in TF.__all__:
        assert hasattr(TF, name)
    assert TF.vmap is torch.vmap
    assert TF.vmap.__name__ == "vmap"
    assert inspect.signature(TF.vmap) == inspect.signature(torch.vmap)
    assert TF.jacfwd is not TF.jacrev

    # Signatures & keyword arguments
    assert list(inspect.signature(TF.grad).parameters) == ["func", "argnums", "has_aux"]
    jacrev_sig = inspect.signature(TF.jacrev)
    assert list(jacrev_sig.parameters) == ["func", "argnums", "has_aux", "chunk_size"]
    assert jacrev_sig.parameters["has_aux"].kind == inspect.Parameter.KEYWORD_ONLY
    assert jacrev_sig.parameters["chunk_size"].kind == inspect.Parameter.KEYWORD_ONLY

    jacfwd_sig = inspect.signature(TF.jacfwd)
    assert list(jacfwd_sig.parameters) == ["func", "argnums", "has_aux", "randomness"]
    assert jacfwd_sig.parameters["randomness"].kind == inspect.Parameter.KEYWORD_ONLY

    func_sig = inspect.signature(TF.functionalize)
    assert list(func_sig.parameters) == ["func", "remove"]
    assert func_sig.parameters["remove"].kind == inspect.Parameter.KEYWORD_ONLY

    x = _x("cpu")
    assert TF.grad(func=lambda t: (t * t).sum())(x).detach().cpu().tolist() == [2.0, 4.0]
    assert TF.jacrev(func=lambda t: t * t)(x).detach().cpu().tolist() == [[2.0, 0.0], [0.0, 4.0]]
    assert callable(TF.functionalize(func=lambda t: t * 2))


@pytest.mark.parametrize("device", _DEVICES)
def test_func_grad_validation_and_graph_semantics(device):
    x = _x(device)
    y = _y(device)

    # 1-D single-element tensor is NOT scalar
    with pytest.raises(RuntimeError, match=r"Expected f\(\*args\) to return a scalar Tensor, got tensor with 1 dims"):
        TF.grad(lambda t: (t * t).sum().reshape(1))(x)

    with pytest.raises(RuntimeError, match=r"Expected f\(\*args\) to return a Tensor, got <class 'float'>"):
        TF.grad(lambda t: 3.0)(x)

    # has_aux requires a 2-tuple
    for fn in (TF.grad, TF.grad_and_value):
        with pytest.raises(RuntimeError, match=r"output of function f should be a tuple: \(output, aux\)"):
            fn(lambda t: t * t, has_aux=True)(x)
    with pytest.raises(RuntimeError, match=r"output of function f should be a tuple: \(output, aux\)"):
        TF.grad(lambda t: (t * t).sum(), has_aux=True)(x)

    # argnums validation
    for transform_fn in (TF.grad, TF.grad_and_value, TF.jacrev, TF.jacfwd):
        with pytest.raises(RuntimeError, match=r"^argnums must be non-empty$"):
            transform_fn(lambda t: (t * t).sum(), argnums=())(x)
    with pytest.raises(RuntimeError, match=r"argnums elements must be unique, got \(0, 0\)"):
        TF.grad(lambda a, b: (a * b).sum(), argnums=(0, 0))(x, y)
    with pytest.raises(RuntimeError, match=r"Got argnum=2, but only 1 positional inputs"):
        TF.grad(lambda t: t.sum(), argnums=2)(x)
    with pytest.raises(RuntimeError, match=r"argnums must be int or Tuple\[int, \.\.\.\], got: <class 'str'>"):
        TF.grad(lambda t: t.sum(), argnums="x")(x)
    with pytest.raises(RuntimeError, match=r"Got argnum=True, but only 1 positional inputs"):
        TF.grad(lambda t: t.sum(), argnums=True)(x)

    # Graph / requires_grad / leaf semantics
    g_basic = TF.grad(lambda t: (t * t).sum())(x)
    assert g_basic.requires_grad and not g_basic.is_leaf
    assert g_basic.detach().cpu().tolist() == [2.0, 4.0]

    g_frozen = TF.grad(lambda t: (t * t).sum())(torch.tensor([1.0, 2.0], device=device))
    assert not g_frozen.requires_grad and g_frozen.is_leaf and g_frozen.grad_fn is None
    assert g_frozen.detach().cpu().tolist() == [2.0, 4.0]

    g_const = TF.grad(lambda t: torch.tensor(1.0, device=device))(x)
    assert not g_const.requires_grad and g_const.is_leaf and g_const.grad_fn is None
    assert g_const.detach().cpu().tolist() == [0.0, 0.0]

    g_det = TF.grad(lambda t: (t * 2).detach().sum())(x)
    assert not g_det.requires_grad and g_det.is_leaf and g_det.grad_fn is None
    assert g_det.detach().cpu().tolist() == [0.0, 0.0]

    g_partial = TF.grad(lambda t: t[1] * 2)(x)
    assert not g_partial.requires_grad and g_partial.is_leaf and g_partial.grad_fn is None
    assert g_partial.detach().cpu().tolist() == [0.0, 2.0]

    with torch.no_grad():
        g_ng = TF.grad(lambda t: (t * t).sum())(x)
    assert not g_ng.requires_grad and g_ng.is_leaf and g_ng.grad_fn is None
    assert g_ng.detach().cpu().tolist() == [2.0, 4.0]


@pytest.mark.parametrize("device", _DEVICES)
def test_func_jacrev_jacfwd_vjp_functionalize_and_stack_module_state(device):
    x = _x(device)
    y = _y(device)

    # jacrev negative argnums, has_aux, int output, float chunk_size, const/no_grad
    jr_neg = TF.jacrev(lambda a, b: (a * b).sum(), argnums=-1)(x, y)
    assert jr_neg.requires_grad and not jr_neg.is_leaf
    assert jr_neg.detach().cpu().tolist() == [1.0, 2.0]

    with pytest.raises(RuntimeError, match=r"vjp\(f, \*primals\): output of function f should be a tuple"):
        TF.jacrev(lambda t: t * t, has_aux=True)(x)
    with pytest.raises(RuntimeError, match=r"All outputs of f must be floating-point or complex Tensors"):
        TF.jacrev(lambda t: (t > 0).int())(x)
    with pytest.raises(TypeError):
        TF.jacrev(lambda t: t * t, chunk_size=1.5)(x)

    jr_const = TF.jacrev(lambda t: torch.ones(2, device=device))(x)
    assert not jr_const.requires_grad and jr_const.is_leaf
    with torch.no_grad():
        jr_ng = TF.jacrev(lambda t: t * t)(x)
    assert not jr_ng.requires_grad and jr_ng.is_leaf

    # jacfwd randomness, int output, has_aux
    jf = TF.jacfwd(lambda t: t * t, randomness="error")(x)
    assert jf.requires_grad and not jf.is_leaf
    assert jf.detach().cpu().tolist() == [[2.0, 0.0], [0.0, 4.0]]

    jf_int = TF.jacfwd(lambda t: (t > 0).int())(x)
    assert isinstance(jf_int, torch.Tensor)
    assert jf_int.dtype == torch.int32 and tuple(jf_int.shape) == (2, 2)
    assert not jf_int.requires_grad and jf_int.is_leaf
    assert jf_int.detach().cpu().tolist() == [[0, 0], [0, 0]]

    with pytest.raises(RuntimeError, match=r"jvp\(f, primals, tangents\): output of function f should be a tuple"):
        TF.jacfwd(lambda t: t * t, has_aux=True)(x)

    # vjp zero primals, frozen primals, constant/detached outputs, repeated primals, closure & mixed primals
    out0, pb0 = TF.vjp(lambda: torch.tensor(1.0, device=device))
    assert not out0.requires_grad and out0.is_leaf
    assert pb0(torch.tensor(1.0, device=device)) == ()

    for cg in (None, True):
        out_f, pb_f = TF.vjp(lambda t: t * t, torch.tensor([1.0, 2.0], device=device))
        (g_f,) = pb_f(torch.ones(2, device=device), create_graph=cg) if cg is not None else pb_f(torch.ones(2, device=device))
        assert not out_f.requires_grad and out_f.is_leaf
        assert not g_f.requires_grad and g_f.is_leaf and g_f.grad_fn is None
        assert g_f.detach().cpu().tolist() == [2.0, 4.0]

    # Constant and detached outputs return zero gradients instead of crashing
    out_c, pb_c = TF.vjp(lambda t: torch.tensor(1.0, device=device), x)
    assert not out_c.requires_grad
    (g_c,) = pb_c(torch.tensor(1.0, device=device))
    assert not g_c.requires_grad and g_c.detach().cpu().tolist() == [0.0, 0.0]

    out_d, pb_d = TF.vjp(lambda t: (t * t).detach(), x)
    assert not out_d.requires_grad
    (g_d,) = pb_d(torch.ones(2, device=device))
    assert not g_d.requires_grad and g_d.detach().cpu().tolist() == [0.0, 0.0]

    # Repeated requires_grad=True primals yield partial derivatives, not 2x total derivatives
    xr = torch.tensor([2.0, 3.0], device=device, requires_grad=True)
    _, pb_rep = TF.vjp(lambda a, b: a * b, xr, xr)
    ga_rep, gb_rep = pb_rep(torch.ones(2, device=device))
    assert ga_rep.detach().cpu().tolist() == [2.0, 3.0]
    assert gb_rep.detach().cpu().tolist() == [2.0, 3.0]

    # Frozen primal with closed-over trainable parameter preserves graph to closure param
    w = torch.tensor([5.0, 7.0], device=device, requires_grad=True)
    xf = torch.tensor([2.0, 3.0], device=device)
    out_cl, pb_cl = TF.vjp(lambda t: w * t, xf)
    assert out_cl.requires_grad
    (g_cl,) = pb_cl(torch.ones(2, device=device))
    assert g_cl.requires_grad
    assert torch.autograd.grad(out_cl.sum(), w, retain_graph=True)[0].detach().cpu().tolist() == [2.0, 3.0]
    assert torch.autograd.grad(g_cl.sum(), w)[0].detach().cpu().tolist() == [1.0, 1.0]

    # Mixed trainable and frozen primals do not leak temporary clone graph
    out_mix, pb_mix = TF.vjp(lambda a, b: a * b, xr, xf)
    assert out_mix.requires_grad
    ga_mix, gb_mix = pb_mix(torch.ones(2, device=device))
    assert not ga_mix.requires_grad and ga_mix.is_leaf
    assert gb_mix.requires_grad and not gb_mix.is_leaf
    assert ga_mix.detach().cpu().tolist() == [2.0, 3.0]
    assert gb_mix.detach().cpu().tolist() == [2.0, 3.0]

    # Non-tensor aux preserves "Expected tensors" message
    with pytest.raises(RuntimeError, match="Expected tensors"):
        TF.vjp(lambda a: (a * 2.0, "tag"), xf, has_aux=True)

    # functionalize invalid remove
    with pytest.raises(RuntimeError, match=r"received invalid argument for remove=bogus"):
        TF.functionalize(lambda t: t * 2, remove="bogus")

    # stack_module_state detached leaves, backward target, mixed mode & requires_grad checks
    m1 = _mk_linear([[1.0, 2.0]], [0.5], device)
    m2 = _mk_linear([[3.0, 4.0]], [-0.5], device)
    stacked, _ = TF.stack_module_state([m1, m2])
    assert stacked["weight"].requires_grad and stacked["weight"].is_leaf and stacked["weight"].grad_fn is None
    assert stacked["bias"].requires_grad and stacked["bias"].is_leaf and stacked["bias"].grad_fn is None
    (stacked["weight"].sum() + stacked["bias"].sum()).backward()
    assert stacked["weight"].grad.detach().cpu().tolist() == [[[1.0, 1.0]], [[1.0, 1.0]]]
    assert stacked["bias"].grad.detach().cpu().tolist() == [[1.0], [1.0]]
    assert m1.weight.grad is None and m1.bias.grad is None
    assert m2.weight.grad is None and m2.bias.grad is None

    m2_eval = _mk_linear([[3.0, 4.0]], [-0.5], device)
    m2_eval.eval()
    with pytest.raises(RuntimeError, match=r"Expected all models to have the same training/eval mode"):
        TF.stack_module_state([m1, m2_eval])

    m1_frozen = _mk_linear([[1.0, 2.0]], [0.5], device)
    m1_frozen.weight.requires_grad_(False)
    with pytest.raises(RuntimeError, match=r"Expected weight from each model to have the same \.requires_grad"):
        TF.stack_module_state([m1_frozen, m2])


@pytest.mark.parametrize("device", _DEVICES)
def test_autograd_functional_forward_graph_empty_boundaries_and_dtypes(device):
    x = _x(device)

    # Forward-mode jacobian/hessian preserve backward graph for second derivatives
    jac_fwd = F.jacobian(lambda t: t * t, x, vectorize=True, strategy="forward-mode")
    assert jac_fwd.requires_grad and not jac_fwd.is_leaf
    assert torch.autograd.grad(jac_fwd.sum(), x)[0].detach().cpu().tolist() == [2.0, 2.0]

    jac_plain = F.jacobian(
        lambda t: t * t,
        torch.tensor([1.0, 2.0], device=device),
        vectorize=True,
        strategy="forward-mode",
    )
    assert not jac_plain.requires_grad and jac_plain.is_leaf

    def cubic_fn(t):
        return (t ** 3).sum() - 2 * t[0] * t[1]

    hess_fwd = F.hessian(cubic_fn, x, vectorize=True, outer_jacobian_strategy="forward-mode")
    assert hess_fwd.requires_grad and not hess_fwd.is_leaf
    assert torch.autograd.grad(hess_fwd.sum(), x)[0].detach().cpu().tolist() == [6.0, 6.0]

    hess_plain = F.hessian(
        cubic_fn,
        torch.tensor([1.0, 2.0], device=device),
        vectorize=True,
        outer_jacobian_strategy="forward-mode",
    )
    assert hess_plain.requires_grad and not hess_plain.is_leaf

    # Empty Jacobian boundaries
    with pytest.raises(RuntimeError, match=r"stack expects a non-empty TensorList"):
        F.jacobian(lambda t: t[:0], x)
    with pytest.raises(RuntimeError, match=r"stack expects a non-empty TensorList"):
        F.jacobian(lambda t: t[:0], torch.tensor([], device=device, requires_grad=True))
    with pytest.raises(RuntimeError, match=r"vmap over dims of size 0"):
        F.jacobian(
            lambda t: (t * t).sum(),
            torch.tensor([], device=device, requires_grad=True),
            vectorize=True,
            strategy="forward-mode",
        )
    j_empty_out_fwd = F.jacobian(lambda t: t[:0], x, vectorize=True, strategy="forward-mode")
    assert isinstance(j_empty_out_fwd, torch.Tensor) and tuple(j_empty_out_fwd.shape) == (0, 2)
    j_empty_in_rev = F.jacobian(lambda t: (t * t).sum(), torch.tensor([], device=device, requires_grad=True))
    assert isinstance(j_empty_in_rev, torch.Tensor) and tuple(j_empty_in_rev.shape) == (0,)

    # jvp rejects non-floating/bool outputs
    for fn in (lambda t: (t > 0).int(), lambda t: t > 0, lambda t: (t * t, t.int())):
        with pytest.raises(
            RuntimeError,
            match=r"Only Tensors of floating point and complex dtype can require gradients",
        ):
            F.jvp(fn, x, torch.ones(2, device=device))

    # strategy validation raises AssertionError
    with pytest.raises(AssertionError, match=r'Expected strategy to be either "forward-mode" or "reverse-mode"'):
        F.jacobian(lambda t: t * t, x, strategy="bogus")
    with pytest.raises(AssertionError, match=r'Expected strategy to be either "forward-mode" or "reverse-mode"'):
        F.hessian(lambda t: (t ** 3).sum(), x, outer_jacobian_strategy="bogus")

    # Integer inputs rejected cleanly without warning across all transforms
    i = torch.tensor([1, 2], device=device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for call in (
            lambda: F.vjp(lambda t: t * 2, i),
            lambda: F.vjp(lambda t: (t * 2).sum(), i),
            lambda: F.jacobian(lambda t: t * 2, i),
            lambda: F.jvp(lambda t: t * 2, i, torch.tensor([1, 1], device=device)),
            lambda: F.hessian(lambda t: (t * t).sum(), i),
            lambda: F.jacobian(lambda a, b: a * b, (i, torch.tensor([3.0, 4.0], device=device))),
        ):
            with pytest.raises(
                RuntimeError,
                match=r"^only Tensors of floating point dtype can require gradients$",
            ):
                call()
    assert not any("requires_grad has no effect" in str(w.message) for w in caught)

    # Non-floating outputs of vjp/jacobian return torch.Tensor (never raw jt.Var)
    v_out, v_grad = F.vjp(lambda t: (t > 0).int(), x, v=torch.ones(2, device=device))
    assert isinstance(v_out, torch.Tensor) and isinstance(v_grad, torch.Tensor)
    assert v_grad.dtype == torch.float32 and v_grad.detach().cpu().tolist() == [0.0, 0.0]

    for fn, strategy, expected_dtype in (
        (lambda t: (t > 0).int(), "reverse-mode", torch.float32),
        (lambda t: (t > 0).int(), "forward-mode", torch.int32),
        (lambda t: t > 0, "reverse-mode", torch.float32),
        (lambda t: t > 0, "forward-mode", torch.bool),
    ):
        res = F.jacobian(fn, x, vectorize=(strategy == "forward-mode"), strategy=strategy)
        assert isinstance(res, torch.Tensor)
        assert res.dtype == expected_dtype and tuple(res.shape) == (2, 2)

    j_mix = F.jacobian(lambda t: (t * t, (t > 0).int()), x)
    assert isinstance(j_mix[0], torch.Tensor) and isinstance(j_mix[1], torch.Tensor)
    assert j_mix[1].dtype == torch.float32

    # Empty-tuple inputs/outputs do not crash _grad_postprocess with IndexError
    val_empty_jvp, tan_empty_jvp = F.jvp(lambda: torch.tensor(1.0, device=device), (), ())
    assert val_empty_jvp.detach().cpu().item() == 1.0
    assert tan_empty_jvp.detach().cpu().item() == 0.0
    val_empty_vjp, grad_empty_vjp = F.vjp(lambda: torch.tensor(1.0, device=device), ())
    assert val_empty_vjp.detach().cpu().item() == 1.0
    assert grad_empty_vjp == ()
    assert F.jacobian(lambda t: (), x) == ()

    # vhp basic sanity check
    val_vhp, vhp_grad = F.vhp(lambda t: (t ** 3).sum(), x, torch.ones(2, device=device))
    assert isinstance(val_vhp, torch.Tensor) and isinstance(vhp_grad, torch.Tensor)
    np.testing.assert_allclose(vhp_grad.detach().cpu().numpy(), [6.0, 12.0], atol=1e-5)
