"""Regression tests for NN stateless reparametrization, linear-BN fusion,
parametrize/weight_norm contracts, global registration hooks, backward hooks,
and state_dict/load_state_dict hooks (#19338, #19337, #19336, #19335, #19319,
#19318, #19317).
"""
import warnings

import pytest
import torch
import torch.nn as nn
import torch.nn.utils as U
import torch.nn.utils.parametrizations as P
import torch.nn.utils.parametrize as Q
from torch.nn.modules import module as mod_ns
from torch.nn.utils.stateless import _reparametrize_module


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def test_stateless_reparametrize_strict_and_tie_weights(device):
    # #19338
    m = nn.Linear(2, 2, device=device)
    with torch.no_grad():
        m.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device))
        m.bias.zero_()

    # Missing key under strict=True
    with pytest.raises(RuntimeError) as exc_missing:
        with _reparametrize_module(
            m,
            {"weight": nn.Parameter(torch.tensor([[2.0, 0.0], [0.0, 2.0]], device=device))},
            strict=True,
        ):
            pass
    assert str(exc_missing.value) == (
        "Error(s) in reparametrizing for Linear:\n\tMissing key(s): 'bias'."
    )

    # Unexpected key under strict=True
    with pytest.raises(RuntimeError) as exc_unexp:
        with _reparametrize_module(
            m,
            {
                "weight": nn.Parameter(torch.eye(2, device=device)),
                "bias": nn.Parameter(torch.zeros(2, device=device)),
                "zzz": nn.Parameter(torch.ones(1, device=device)),
            },
            strict=True,
        ):
            pass
    assert str(exc_unexp.value) == (
        "Error(s) in reparametrizing for Linear:\n\tUnexpected key(s): 'zzz'."
    )

    # Both unexpected and missing keys under strict=True (Unexpected listed first)
    with pytest.raises(RuntimeError) as exc_both:
        with _reparametrize_module(
            m,
            {
                "weight": nn.Parameter(torch.eye(2, device=device)),
                "zzz": nn.Parameter(torch.ones(1, device=device)),
            },
            strict=True,
        ):
            pass
    assert str(exc_both.value) == (
        "Error(s) in reparametrizing for Linear:\n"
        "\tUnexpected key(s): 'zzz'.\n"
        "\tMissing key(s): 'bias'."
    )

    # strict=False allows missing bias and restores on exit
    with _reparametrize_module(
        m,
        {"weight": nn.Parameter(torch.tensor([[2.0, 0.0], [0.0, 2.0]], device=device))},
        strict=False,
    ):
        out = m(torch.tensor([[1.0, 2.0]], device=device))
        assert out.cpu().tolist() == [[2.0, 4.0]]
    assert m(torch.tensor([[1.0, 2.0]], device=device)).cpu().tolist() == [[1.0, 2.0]]

    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Parameter(torch.tensor([2.0], device=device))
            self.decoder = self.encoder

        def forward(self, x):
            return (self.encoder + self.decoder) * x

    tied = Tied()
    with pytest.raises(ValueError) as exc_tie:
        with _reparametrize_module(
            tied,
            {
                "encoder": nn.Parameter(torch.tensor([5.0], device=device)),
                "decoder": nn.Parameter(torch.tensor([7.0], device=device)),
            },
            tie_weights=True,
            strict=False,
        ):
            pass
    assert str(exc_tie.value) == (
        "functional_call got multiple values for keys ['decoder', 'encoder'], "
        "which are tied. Consider using tie_weights=False"
    )

    # Distinct tensor objects with equal numeric values still conflict on object identity
    with pytest.raises(ValueError, match="which are tied"):
        with _reparametrize_module(
            tied,
            {
                "encoder": nn.Parameter(torch.tensor([5.0], device=device)),
                "decoder": nn.Parameter(torch.tensor([5.0], device=device)),
            },
            tie_weights=True,
        ):
            pass

    # Identical tensor object for both tied keys is allowed
    shared_p = nn.Parameter(torch.tensor([5.0], device=device))
    with _reparametrize_module(
        tied, {"encoder": shared_p, "decoder": shared_p}, tie_weights=True, strict=True
    ):
        assert tied(torch.tensor([1.0], device=device)).cpu().tolist() == [10.0]

    # Single tied key propagates to alias under tie_weights=True, and tie_weights=False unties
    with _reparametrize_module(tied, {"encoder": shared_p}, tie_weights=True, strict=True):
        assert tied.decoder is shared_p
        assert tied(torch.tensor([1.0], device=device)).cpu().tolist() == [10.0]

    with _reparametrize_module(
        tied,
        {
            "encoder": nn.Parameter(torch.tensor([5.0], device=device)),
            "decoder": nn.Parameter(torch.tensor([7.0], device=device)),
        },
        tie_weights=False,
        strict=True,
    ):
        assert tied(torch.tensor([1.0], device=device)).cpu().tolist() == [12.0]
    assert tied(torch.tensor([1.0], device=device)).cpu().tolist() == [4.0]


def test_fuse_linear_bn_eval_feature_validation(device):
    # #19337
    def make_lin(out_features, weight, bias):
        lin = nn.Linear(4, out_features, device=device).eval()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(weight, dtype=torch.float32, device=device))
            lin.bias.copy_(torch.tensor(bias, dtype=torch.float32, device=device))
        return lin

    def make_bn(n):
        bn = nn.BatchNorm1d(n, device=device).eval()
        with torch.no_grad():
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0)
            bn.weight.fill_(1.5)
            bn.bias.fill_(0.25)
        return bn

    w2 = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    w1 = [[1.0, 2.0, 3.0, 4.0]]

    for out_f, w, b, bn_f in [
        (2, w2, [0.5, -0.5], 4),
        (2, w2, [0.5, -0.5], 3),
        (1, w1, [0.5], 4),
    ]:
        with pytest.raises(AssertionError) as exc:
            U.fuse_linear_bn_eval(make_lin(out_f, w, b), make_bn(bn_f))
        assert str(exc.value) == (
            "To fuse, linear.out_features == bn.num_features or bn.num_features == 1, "
            f"got linear.out_features={out_f} and bn.num_features={bn_f}"
        )

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device=device)
    for bn_f in (1, 2):
        lin = make_lin(2, w2, [0.5, -0.5])
        bn = make_bn(bn_f)
        fused = U.fuse_linear_bn_eval(lin, bn)
        assert tuple(fused.weight.shape) == (2, 4)
        assert tuple(fused.bias.shape) == (2,)
        ref = bn(lin(x).unsqueeze(1)).squeeze(1) if bn_f == 1 else bn(lin(x))
        torch.testing.assert_close(fused(x), ref, rtol=1e-5, atol=1e-5)


def test_weight_norm_on_buffer_and_remove_parametrizations_message(device):
    # #19336
    class BufMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "w", torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
            )

        def forward(self, x):
            return x * self.w

    m = BufMod()
    P.weight_norm(m, "w", dim=0)
    assert type(m).__name__ == "ParametrizedBufMod"
    assert sorted(m.state_dict().keys()) == [
        "parametrizations.w.original0",
        "parametrizations.w.original1",
    ]
    assert dict(m.named_parameters()) == {}
    torch.testing.assert_close(
        m.w, torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
    )

    expected_msg = (
        "Cannot leave unparametrized (`leave_parametrized=False`) a tensor "
        "that is parametrized in terms of a sequence of tensors."
    )
    with pytest.raises(ValueError) as exc_wn:
        Q.remove_parametrizations(m, "w", leave_parametrized=False)
    assert str(exc_wn.value) == expected_msg

    Q.remove_parametrizations(m, "w", leave_parametrized=True)
    assert type(m) is BufMod
    assert list(m.state_dict().keys()) == ["w"]
    assert "w" in dict(m.named_buffers())
    torch.testing.assert_close(
        m.w, torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
    )

    # Generic multi-tensor parametrization reports the same message
    class TwoTupleParam(nn.Module):
        def forward(self, a, b):
            return a + b

        def right_inverse(self, x):
            return x * 0.5, x * 0.5

    lin = nn.Linear(2, 2, device=device)
    Q.register_parametrization(lin, "weight", TwoTupleParam())
    with pytest.raises(ValueError) as exc_two:
        Q.remove_parametrizations(lin, "weight", leave_parametrized=False)
    assert str(exc_two.value) == expected_msg


def test_parametrize_right_inverse_contract(device):
    # #19335
    class Scale(nn.Module):
        def forward(self, x):
            return x * 2.0

        def right_inverse(self, x):
            return x / 2.0

    class NoRI(nn.Module):
        def forward(self, x):
            return x * 3.0

    class BadRI(nn.Module):
        def forward(self, x):
            return x * 3.0

        def right_inverse(self, x):
            raise NotImplementedError("no inverse")

    def make_lin():
        m = nn.Linear(2, 2, device=device)
        with torch.no_grad():
            m.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device))
            m.bias.zero_()
        return m

    for unsafe in (False, True):
        m = make_lin()
        Q.register_parametrization(m, "weight", BadRI(), unsafe=unsafe)
        assert m.weight.cpu().tolist() == [[3.0, 6.0], [9.0, 12.0]]
        with pytest.raises(NotImplementedError, match="no inverse"):
            m.weight = torch.ones((2, 2), device=device)

    m_app = make_lin()
    Q.register_parametrization(m_app, "weight", Scale())
    Q.register_parametrization(m_app, "weight", BadRI())
    assert len(m_app.parametrizations.weight) == 2
    assert m_app.weight.cpu().tolist() == [[3.0, 6.0], [9.0, 12.0]]

    class BufMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "buf", torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
            )

    bm = BufMod()
    Q.register_parametrization(bm, "buf", NoRI())
    assert bm.buf.cpu().tolist() == [[3.0, 6.0], [9.0, 12.0]]
    with pytest.raises(RuntimeError) as exc_assign:
        bm.buf = torch.tensor([[10.0, 20.0], [30.0, 40.0]], device=device)
    assert str(exc_assign.value) == "parametrization NoRI does not implement right_inverse."
    assert bm.buf.cpu().tolist() == [[3.0, 6.0], [9.0, 12.0]]

    m_nori = make_lin()
    Q.register_parametrization(m_nori, "weight", NoRI())
    with pytest.raises(RuntimeError) as exc_pl:
        m_nori.parametrizations.weight.right_inverse(
            torch.tensor([[10.0, 20.0], [30.0, 40.0]], device=device)
        )
    assert str(exc_pl.value) == "parametrization NoRI does not implement right_inverse."


def test_global_module_registration_hooks_containers_and_none(device):
    # #19319
    calls = []
    handle = mod_ns.register_module_module_registration_hook(
        lambda parent, name, child: calls.append(
            [type(parent).__name__, name, "None" if child is None else type(child).__name__]
        ) or child
    )
    try:
        seq = nn.Sequential()
        seq.add_module("lin", nn.Linear(2, 2, device=device))
        seq.add_module("relu", nn.ReLU())
        assert calls == [["Sequential", "lin", "Linear"], ["Sequential", "relu", "ReLU"]]

        calls.clear()
        seq2 = nn.Sequential()
        seq2.append(nn.Linear(2, 2, device=device))
        seq2.extend([nn.ReLU()])
        assert calls == [["Sequential", "0", "Linear"], ["Sequential", "1", "ReLU"]]

        calls.clear()
        seq2.insert(0, nn.ReLU())
        assert calls == []

        calls.clear()
        seq.extra = nn.Linear(2, 2, device=device)
        assert calls == [["Sequential", "extra", "Linear"]]

        calls.clear()
        seq.extra = None
        assert calls == [["Sequential", "extra", "None"]]

        calls.clear()
        ml_ctor = nn.ModuleList([nn.Linear(2, 2, device=device), nn.ReLU()])
        assert type(ml_ctor).__name__ == "ModuleList"
        assert calls == [["ModuleList", "0", "Linear"], ["ModuleList", "1", "ReLU"]]

        calls.clear()
        ml = nn.ModuleList()
        ml.append(nn.Linear(2, 2, device=device))
        ml.extend([nn.ReLU()])
        assert calls == [["ModuleList", "0", "Linear"], ["ModuleList", "1", "ReLU"]]

        calls.clear()
        ml.insert(0, nn.ReLU())
        assert calls == []

        calls.clear()
        nn.ModuleDict({"lin": nn.Linear(2, 2, device=device)})
        assert calls == [["ModuleDict", "lin", "Linear"]]

        class Holder(nn.Module):
            pass

        calls.clear()
        holder = Holder()
        holder.never_module = None
        assert calls == []
        holder.child = nn.Linear(2, 2, device=device)
        assert calls == [["Holder", "child", "Linear"]]

        calls.clear()
        holder.child = None
        assert calls == [["Holder", "child", "None"]]

        calls.clear()
        plain = nn.Module()
        plain.add_module("lin", nn.Linear(2, 2, device=device))
        assert calls == [["Module", "lin", "Linear"]]
    finally:
        handle.remove()

    # Replacement return value and handle removal
    rep = nn.Identity()
    with mod_ns.register_module_module_registration_hook(
        lambda parent, name, child: rep if name == "0" else None
    ):
        ml_rep = nn.ModuleList([nn.ReLU(), nn.ReLU()])
        assert ml_rep[0] is rep
        assert isinstance(ml_rep[1], nn.ReLU)


def test_backward_hooks_legacy_and_full_contracts(device):
    # #19318
    def flat(v):
        return None if v is None else [round(float(x), 4) for x in v.reshape(-1)]

    class Rec(nn.Module):
        def __init__(self, fn):
            super().__init__()
            self.fn = fn

        def forward(self, *a):
            return self.fn(*a)

    # 1) Legacy hook on Linear includes weight grad and emits FutureWarning
    m = nn.Linear(2, 2, bias=False, device=device)
    assert m._is_full_backward_hook is None
    with torch.no_grad():
        m.weight.copy_(torch.eye(2, device=device))
    calls = []
    m.register_backward_hook(
        lambda mod, gi, go: calls.append((len(gi), [flat(g) for g in gi], len(go), [flat(g) for g in go]))
    )
    assert m._is_full_backward_hook is False
    x = torch.tensor([[1.0, 2.0]], device=device, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m(x).sum().backward()
    assert calls == [(2, [[1.0, 1.0], [1.0, 1.0, 2.0, 2.0]], 1, [[1.0, 1.0]])]
    assert flat(x.grad) == [1.0, 1.0]
    fw = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert any("forward contains multiple autograd Nodes" in str(w.message) for w in fw)

    # Legacy replacement updates x.grad and weight.grad
    m_rep = nn.Linear(2, 2, bias=False, device=device)
    with torch.no_grad():
        m_rep.weight.copy_(torch.eye(2, device=device))
    m_rep.register_backward_hook(lambda mod, gi, go: (gi[0] * 5.0, gi[1]))
    x2 = torch.tensor([[1.0, 2.0]], device=device, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        m_rep(x2).sum().backward()
    assert flat(x2.grad) == [5.0, 5.0]

    # 2) Mutual exclusion between regular and full backward hooks
    m1 = nn.Linear(2, 2, device=device)
    m1.register_backward_hook(lambda *a: None)
    with pytest.raises(
        RuntimeError,
        match="Cannot use both regular backward hooks and full backward hooks on a single Module",
    ):
        m1.register_full_backward_hook(lambda *a: None)

    m2 = nn.Linear(2, 2, device=device)
    m2.register_full_backward_hook(lambda *a: None)
    assert m2._is_full_backward_hook is True
    with pytest.raises(
        RuntimeError,
        match="Cannot use both regular backward hooks and full backward hooks on a single Module",
    ):
        m2.register_backward_hook(lambda *a: None)

    # 3) Legacy hook fires even when positional input does not require grad
    m3 = nn.Linear(2, 2, bias=False, device=device)
    with torch.no_grad():
        m3.weight.copy_(torch.eye(2, device=device))
    calls3 = []
    m3.register_backward_hook(
        lambda mod, gi, go: calls3.append((len(gi), [flat(g) for g in gi], len(go), [flat(g) for g in go]))
    )
    x_nograd = torch.tensor([[1.0, 2.0]], device=device, requires_grad=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        m3(x_nograd).sum().backward()
    assert calls3 == [(2, [None, [1.0, 1.0, 2.0, 2.0]], 1, [[1.0, 1.0]])]

    # 4) Legacy hook on tuple outputs from distinct autograd Nodes
    m_tup = Rec(lambda t: (t * 2.0, t * 3.0))
    calls_tup = []
    m_tup.register_backward_hook(
        lambda mod, gi, go: calls_tup.append((len(gi), [flat(g) for g in gi], len(go), [flat(g) for g in go]))
    )
    xt = torch.tensor([1.0], device=device, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught_tup:
        warnings.simplefilter("always")
        a, b = m_tup(xt)
        (a + b).sum().backward()
    assert calls_tup == [(2, [[2.0], None], 1, [[1.0]])]
    assert flat(xt.grad) == [5.0]
    assert any(
        issubclass(w.category, FutureWarning)
        and "outputs are generated by different autograd Nodes" in str(w.message)
        for w in caught_tup
    )

    # 5) Full backward hook error & warning strings
    m_bad = Rec(lambda t: t * 2.0)
    m_bad.register_full_backward_hook(lambda mod, gi, go: (gi[0] * 2.0, gi[0] * 3.0))
    xb = torch.tensor([1.0], device=device, requires_grad=True)
    with pytest.raises(RuntimeError) as exc_len:
        m_bad(xb).sum().backward()
    assert str(exc_len.value) == (
        "Backward hook returned an invalid number of grad_input, got 2, but expected 1"
    )

    m_dict = Rec(lambda t: {"y": t * 2.0})
    m_dict.register_full_backward_hook(lambda mod, gi, go: None)
    xd = torch.tensor([1.0], device=device, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught_dict:
        warnings.simplefilter("always")
        m_dict(xd)["y"].sum().backward()
    assert any(
        str(w.message)
        == "For backward hooks to be called, module output should be a Tensor or a tuple of Tensors but received <class 'dict'>"
        for w in caught_dict
    )

    m_outonly = nn.Linear(2, 2, bias=False, device=device)
    m_outonly.register_full_backward_hook(lambda mod, gi, go: None)
    with warnings.catch_warnings(record=True) as caught_out:
        warnings.simplefilter("always")
        m_outonly(torch.tensor([[1.0, 2.0]], device=device, requires_grad=False)).sum().backward()
    assert any(
        "Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients. See https://docs.pytorch.org/docs/main/generated/torch.nn.Module.html#torch.nn.Module.register_full_backward_hook for more details."
        == str(w.message)
        for w in caught_out
    )


def test_state_dict_and_load_state_dict_hooks_contract(device):
    # #19317
    class Child(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(2, 2, device=device)

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = Child()

    root = Root()
    root.c._register_state_dict_hook(
        lambda mod, state, prefix, meta: {**state, "child_extra": torch.zeros(1, device=device)}
    )
    assert sorted(root.state_dict().keys()) == ["c.l.bias", "c.l.weight"]

    root._register_state_dict_hook(
        lambda mod, state, prefix, meta: {**state, "root_extra": torch.zeros(1, device=device)}
    )
    assert sorted(root.state_dict().keys()) == ["c.l.bias", "c.l.weight", "root_extra"]

    # Discovery order in strict=True error message
    seq = nn.Sequential(nn.Linear(2, 2, device=device), nn.Linear(2, 2, device=device))
    src = {
        "0.weight": torch.zeros(2, 2, device=device),
        "extra_b": torch.zeros(1, device=device),
        "extra_a": torch.zeros(1, device=device),
    }
    with pytest.raises(RuntimeError) as exc_strict:
        seq.load_state_dict(src, strict=True)
    lines = [line.strip() for line in str(exc_strict.value).splitlines()]
    assert lines == [
        "Error(s) in loading state_dict for Sequential:",
        'Missing key(s) in state_dict: "0.bias", "1.weight", "1.bias".',
        'Unexpected key(s) in state_dict: "extra_b", "extra_a".',
    ]

    # Pre-hook error message includes module class name
    lin = nn.Linear(2, 2, device=device)
    lin.register_load_state_dict_pre_hook(
        lambda mod, state, prefix, meta, strict, missing, unexpected, errors: errors.append("pre-hook failed")
    )
    with pytest.raises(RuntimeError) as exc_pre:
        lin.load_state_dict(lin.state_dict())
    assert [l.strip() for l in str(exc_pre.value).splitlines()] == [
        "Error(s) in loading state_dict for Linear:",
        "pre-hook failed",
    ]

    # Subtree state scoping & sibling isolation in load pre-hooks
    seq2 = nn.Sequential(nn.Linear(2, 2, device=device), nn.Linear(2, 2, device=device))
    scopes = []
    for target in (seq2, seq2[0], seq2[1]):
        target.register_load_state_dict_pre_hook(
            lambda mod, state, prefix, meta, strict, missing, unexpected, errors: scopes.append(
                (prefix, len(state), sorted(state.keys()))
            )
        )
    seq2.load_state_dict({k: torch.zeros_like(v) for k, v in seq2.state_dict().items()})
    assert scopes == [
        ("", 4, ["0.bias", "0.weight", "1.bias", "1.weight"]),
        ("0.", 2, ["0.bias", "0.weight"]),
        ("1.", 2, ["1.bias", "1.weight"]),
    ]

    seq3 = nn.Sequential(nn.Linear(2, 2, device=device), nn.Linear(2, 2, device=device))
    orig_b1 = seq3[1].bias.detach().clone()
    seq3[0].register_load_state_dict_pre_hook(
        lambda mod, state, prefix, meta, strict, missing, unexpected, errors: state.__setitem__(
            "1.bias", torch.full((2,), 5.0, device=device)
        )
    )
    seq3[0].register_load_state_dict_pre_hook(
        lambda mod, state, prefix, meta, strict, missing, unexpected, errors: state.__setitem__(
            prefix + "bias", torch.full((2,), 5.0, device=device)
        )
    )
    seq3.load_state_dict(
        {"0.weight": torch.ones(2, 2, device=device), "1.weight": torch.ones(2, 2, device=device)},
        strict=False,
    )
    assert seq3[0].bias.cpu().tolist() == [5.0, 5.0]
    torch.testing.assert_close(seq3[1].bias, orig_b1)

    # Post-order load post-hooks with cumulative incompatible_keys
    seq4 = nn.Sequential(nn.Linear(2, 2, device=device), nn.Linear(2, 2, device=device))
    order, seen = [], []

    def make_post(tag):
        def _hook(mod, inc):
            order.append(tag)
            seen.append((tag, list(inc.missing_keys), list(inc.unexpected_keys)))

        return _hook

    seq4[0].register_load_state_dict_post_hook(make_post("child0"))
    seq4[1].register_load_state_dict_post_hook(make_post("child1"))
    seq4.register_load_state_dict_post_hook(make_post("root"))
    seq4.load_state_dict(
        {"extra_b": torch.zeros(1, device=device), "extra_a": torch.zeros(1, device=device)},
        strict=False,
    )
    assert order == ["child0", "child1", "root"]
    assert seen == [
        ("child0", ["0.weight", "0.bias"], ["extra_b", "extra_a"]),
        ("child1", ["0.weight", "0.bias", "1.weight", "1.bias"], ["extra_b", "extra_a"]),
        ("root", ["0.weight", "0.bias", "1.weight", "1.bias"], ["extra_b", "extra_a"]),
    ]

    # Post-hook in-place clearing of incompatible_keys allows strict=True to succeed
    seq5 = nn.Sequential(nn.Linear(2, 2, device=device))
    seq5.register_load_state_dict_post_hook(
        lambda mod, inc: (inc.missing_keys.clear(), inc.unexpected_keys.clear())
    )
    res5 = seq5.load_state_dict({"extra": torch.zeros(1, device=device)}, strict=True)
    assert res5.missing_keys == [] and res5.unexpected_keys == []
