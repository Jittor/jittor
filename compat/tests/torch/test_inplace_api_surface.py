"""Regression tests for PyTorch 2.11 module-level and Tensor in-place API surface (#19730)."""

import inspect
import math

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]

MODULE_INPLACE_NAMES = (
    "abs_", "acos_", "acosh_", "addmv_", "alpha_dropout_", "arccos_",
    "arccosh_", "arcsin_", "arcsinh_", "arctan_", "arctanh_", "as_strided_",
    "asin_", "asinh_", "atan_", "atanh_", "ceil_", "celu_", "clamp_",
    "clamp_max_", "clamp_min_", "clip_", "conj_physical_", "cos_", "cosh_",
    "deg2rad_", "detach_", "dropout_", "embedding_renorm_", "erf_", "erfc_",
    "exp2_", "exp_", "expm1_", "feature_alpha_dropout_", "feature_dropout_",
    "fill_", "fix_", "floor_", "frac_", "gcd_", "i0_", "index_put_", "lcm_",
    "ldexp_", "log10_", "log1p_", "log2_", "log_", "logit_", "nan_to_num_",
    "neg_", "negative_", "rad2deg_", "reciprocal_", "relu_", "resize_as_",
    "resize_as_sparse_", "round_", "rrelu_", "rsqrt_", "selu_", "sigmoid_",
    "sin_", "sinc_", "sinh_", "sqrt_", "square_", "tan_", "tanh_",
    "threshold_", "trunc_", "xlogy_", "zero_",
)

MODULE_ONLY_INPLACE_NAMES = frozenset((
    "alpha_dropout_", "celu_", "dropout_", "embedding_renorm_",
    "feature_alpha_dropout_", "feature_dropout_", "rrelu_", "selu_",
    "threshold_",
))

TENSOR_INPLACE_NAMES = tuple(
    name for name in MODULE_INPLACE_NAMES if name not in MODULE_ONLY_INPLACE_NAMES
)

CANONICAL_OUT_OF_PLACE_NAMES = tuple(
    name[:-1] for name in (
        "abs_", "acos_", "acosh_", "asin_", "asinh_", "atan_", "atanh_",
        "ceil_", "clamp_", "clamp_max_", "clamp_min_", "clip_", "cos_", "cosh_",
        "deg2rad_", "erf_", "erfc_", "exp_", "exp2_", "expm1_", "fix_", "floor_",
        "frac_", "i0_", "log_", "log10_", "log1p_", "log2_", "logit_", "neg_",
        "negative_", "rad2deg_", "reciprocal_", "relu_", "round_", "rsqrt_",
        "sigmoid_", "sin_", "sinc_", "sinh_", "sqrt_", "square_", "tan_", "tanh_",
        "trunc_", "xlogy_",
    )
)


def test_inplace_surface_completeness_and_module_only_boundary():
    missing_mod = [n for n in MODULE_INPLACE_NAMES if not callable(getattr(torch, n, None))]
    assert missing_mod == [], f"missing torch.<name>_: {missing_mod}"

    missing_tensor = [n for n in TENSOR_INPLACE_NAMES if not callable(getattr(torch.Tensor, n, None))]
    assert missing_tensor == [], f"missing torch.Tensor.<name>_: {missing_tensor}"

    # rrelu_ is a pre-existing native jittor.Var alias (python/jittor/__init__.py);
    # none of the other module-only names may leak onto torch.Tensor.
    leaked_on_tensor = [
        n for n in sorted(MODULE_ONLY_INPLACE_NAMES - {"rrelu_"})
        if hasattr(torch.Tensor, n)
    ]
    assert leaked_on_tensor == [], f"module-only names leaked onto Tensor: {leaked_on_tensor}"

    missing_mod_oo = [n for n in CANONICAL_OUT_OF_PLACE_NAMES if not callable(getattr(torch, n, None))]
    missing_ten_oo = [n for n in CANONICAL_OUT_OF_PLACE_NAMES if not callable(getattr(torch.Tensor, n, None))]
    assert missing_mod_oo == [], f"missing torch.<name>: {missing_mod_oo}"
    assert missing_ten_oo == [], f"missing torch.Tensor.<name>: {missing_ten_oo}"


def test_new_tensor_inplace_and_out_of_place_method_descriptors():
    checked = (
        "acos_", "arccos_", "asin_", "atan_", "cos_", "cosh_", "sin_", "sinh_",
        "tan_", "erfc_", "exp2_", "expm1_", "fix_", "i0_", "log10_", "logit_",
        "nan_to_num_", "negative_", "sinc_", "xlogy_", "addmv_", "as_strided_",
        "gcd_", "lcm_", "ldexp_", "conj_physical_", "resize_as_sparse_",
        "fix", "erfc", "i0", "logit",
    )
    for name in checked:
        desc = getattr(torch.Tensor, name)
        assert type(desc).__name__ == "method_descriptor", f"{name}: {type(desc).__name__}"
        assert inspect.ismethoddescriptor(desc), f"{name}: not a method_descriptor"
        assert desc.__name__ == name
        assert desc.__qualname__ == f"TensorBase.{name}"
        assert desc.__objclass__ is torch._C.TensorBase
        assert not hasattr(desc, "__module__")
        assert repr(desc) == f"<method '{name}' of 'torch._C.TensorBase' objects>"


@pytest.mark.parametrize("device", _DEVICES)
def test_representative_inplace_grad_fn_names_and_values(device):
    expected_cases = (
        ("torch", "relu_", "ReluBackward0", [3.0, 0.0]),
        ("torch", "frac_", "FracBackward0", [0.0, 0.0]),
        ("torch", "trunc_", "TruncBackward0", [3.0, -3.0]),
        ("tensor", "trunc_", "TruncBackward0", [3.0, -3.0]),
        ("torch", "fix_", "TruncBackward0", [3.0, -3.0]),
        ("tensor", "fix_", "TruncBackward0", [3.0, -3.0]),
        ("torch", "abs_", "AbsBackward0", [3.0, 3.0]),
        ("tensor", "acos_", "AcosBackward0", [float("nan"), float("nan")]),
        ("tensor", "arccos_", "AcosBackward0", [float("nan"), float("nan")]),
        ("tensor", "erfc_", "ErfcBackward0", [math.erfc(3.0), math.erfc(-3.0)]),
        ("tensor", "i0_", "I0Backward0", [4.880792585865024, 4.880792585865024]),
    )
    for where, name, expected_gfn, expected_vals in expected_cases:
        x = torch.tensor([1.5, -1.5], dtype=torch.float32, device=device, requires_grad=True)
        y = x * 2.0
        r = getattr(torch, name)(y) if where == "torch" else getattr(y, name)()
        assert r is y
        assert y.requires_grad
        assert not y.is_leaf
        assert type(y.grad_fn).__name__ == expected_gfn, f"{where}.{name}: {type(y.grad_fn).__name__}"
        got = y.detach().cpu().numpy()
        exp = np.asarray(expected_vals, dtype=np.float32)
        np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-5, equal_nan=True)


@pytest.mark.parametrize("device", _DEVICES)
def test_all_unary_inplace_ops_match_out_of_place_values_and_grads(device):
    # Safe domain per unary family for forward + backward verification.
    groups = (
        ([0.25, -0.5], (
            "abs_", "acos_", "arccos_", "asin_", "arcsin_", "atan_", "arctan_",
            "ceil_", "cos_", "cosh_", "deg2rad_", "erf_", "erfc_", "exp_",
            "exp2_", "expm1_", "fix_", "floor_", "frac_", "i0_", "log1p_",
            "neg_", "negative_", "rad2deg_", "relu_", "round_", "sigmoid_",
            "sin_", "sinc_", "sinh_", "square_", "tan_", "tanh_", "trunc_",
            "zero_",
        )),
        ([0.25, 0.75], ("log_", "log2_", "log10_", "logit_", "reciprocal_", "rsqrt_", "sqrt_")),
    )
    for vals, names in groups:
        for name in names:
            for where in ("torch", "tensor"):
                # Reference out-of-place
                xr = torch.tensor(vals, dtype=torch.float32, device=device, requires_grad=True)
                yr = xr * 1.0
                if name == "zero_":
                    zr = torch.zeros_like(yr)
                    ref_val = zr.detach().cpu().numpy()
                    ref_grad = np.zeros(len(vals), dtype=np.float32)
                else:
                    zr = getattr(torch, name[:-1])(yr)
                    zr.sum().backward()
                    ref_val = zr.detach().cpu().numpy()
                    ref_grad = xr.grad.detach().cpu().numpy()

                # In-place
                xi = torch.tensor(vals, dtype=torch.float32, device=device, requires_grad=True)
                yi = xi * 1.0
                ri = getattr(torch, name)(yi) if where == "torch" else getattr(yi, name)()
                assert ri is yi, f"{where}.{name} did not return self"
                assert yi.requires_grad and not yi.is_leaf, f"{where}.{name} lost graph"
                yi.sum().backward()
                np.testing.assert_allclose(
                    yi.detach().cpu().numpy(), ref_val, rtol=1e-4, atol=1e-5,
                    err_msg=f"value mismatch for {where}.{name}",
                )
                np.testing.assert_allclose(
                    xi.grad.detach().cpu().numpy(), ref_grad, rtol=1e-4, atol=1e-5,
                    err_msg=f"grad mismatch for {where}.{name}",
                )

    # Inverse hyperbolic forward parity (PyTorch raises NotImplementedError on backward of inplace acosh_/asinh_/atanh_).
    for name, vals in (
        ("acosh_", [1.5, 2.0]), ("arccosh_", [1.5, 2.0]),
        ("asinh_", [0.5, -0.5]), ("arcsinh_", [0.5, -0.5]),
        ("atanh_", [0.25, -0.25]), ("arctanh_", [0.25, -0.25]),
    ):
        for where in ("torch", "tensor"):
            ref = getattr(torch, name[:-1])(torch.tensor(vals, dtype=torch.float32, device=device))
            t = torch.tensor(vals, dtype=torch.float32, device=device)
            r = getattr(torch, name)(t) if where == "torch" else getattr(t, name)()
            assert r is t
            np.testing.assert_allclose(t.cpu().numpy(), ref.cpu().numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
def test_leaf_requires_grad_rejected_and_no_grad_supported(device):
    for name in ("abs_", "acos_", "erfc_", "i0_", "exp2_", "log10_", "trunc_", "fix_", "sinc_", "logit_"):
        leaf = torch.tensor([0.25, 0.5], dtype=torch.float32, device=device, requires_grad=True)
        with pytest.raises(RuntimeError, match="leaf Variable"):
            getattr(torch, name)(leaf)
        with pytest.raises(RuntimeError, match="leaf Variable"):
            getattr(leaf, name)()

        plain = torch.tensor([0.25, 0.5], dtype=torch.float32, device=device)
        with torch.no_grad():
            r = getattr(torch, name)(plain)
            assert r is plain and not plain.requires_grad

    # detach_ on both torch and Tensor
    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device, requires_grad=True)
    y = x * 2.0
    r = torch.detach_(y)
    assert r is y and not y.requires_grad


@pytest.mark.parametrize("device", _DEVICES)
def test_multiarg_and_special_inplace_ops_and_canonical_out_of_place(device):
    # Canonical out-of-place: torch.fix, Tensor.fix, Tensor.erfc, Tensor.i0, Tensor.logit
    base = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32, device=device)
    np.testing.assert_allclose(torch.fix(base * 5.0).cpu().numpy(), torch.trunc(base * 5.0).cpu().numpy())
    np.testing.assert_allclose((base * 5.0).fix().cpu().numpy(), (base * 5.0).trunc().cpu().numpy())
    np.testing.assert_allclose(base.erfc().cpu().numpy(), torch.erfc(base).cpu().numpy(), rtol=1e-6)
    np.testing.assert_allclose(base.i0().cpu().numpy(), torch.i0(base).cpu().numpy(), rtol=1e-6)
    np.testing.assert_allclose(base.logit().cpu().numpy(), torch.logit(base).cpu().numpy(), rtol=1e-5)
    np.testing.assert_allclose(base.logit(eps=0.1).cpu().numpy(), torch.logit(base, eps=0.1).cpu().numpy(), rtol=1e-5)

    # clamp_min_, clamp_max_, clip_, round_(decimals=), logit_(eps=), nan_to_num_, conj_physical_
    for where in ("torch", "tensor"):
        t = torch.tensor([-1.25, 0.5, 2.75], dtype=torch.float32, device=device)
        r = torch.clamp_min_(t, 0.0) if where == "torch" else t.clamp_min_(0.0)
        assert r is t
        np.testing.assert_allclose(t.cpu().numpy(), [0.0, 0.5, 2.75])

        r = torch.clamp_max_(t, 1.0) if where == "torch" else t.clamp_max_(1.0)
        assert r is t
        np.testing.assert_allclose(t.cpu().numpy(), [0.0, 0.5, 1.0])

        t2 = torch.tensor([-2.0, 0.25, 3.0], dtype=torch.float32, device=device)
        r = torch.clip_(t2, -0.5, 0.5) if where == "torch" else t2.clip_(-0.5, 0.5)
        assert r is t2
        np.testing.assert_allclose(t2.cpu().numpy(), [-0.5, 0.25, 0.5])

        tr = torch.tensor([1.234, -2.567], dtype=torch.float32, device=device)
        r = torch.round_(tr, decimals=1) if where == "torch" else tr.round_(decimals=1)
        assert r is tr
        np.testing.assert_allclose(tr.cpu().numpy(), [1.2, -2.6], rtol=1e-5)

        tl = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32, device=device)
        r = torch.logit_(tl, eps=0.1) if where == "torch" else tl.logit_(eps=0.1)
        assert r is tl
        np.testing.assert_allclose(
            tl.cpu().numpy(),
            torch.logit(torch.tensor([0.0, 0.5, 1.0], device=device), eps=0.1).cpu().numpy(),
            rtol=1e-5,
        )

        tn = torch.tensor([float("nan"), 1.0, float("inf")], dtype=torch.float32, device=device)
        r = torch.nan_to_num_(tn, nan=0.0, posinf=5.0) if where == "torch" else tn.nan_to_num_(nan=0.0, posinf=5.0)
        assert r is tn
        np.testing.assert_allclose(tn.cpu().numpy(), [0.0, 1.0, 5.0])

        tc = torch.tensor([1.0 + 2.0j, -3.0 - 4.0j], dtype=torch.complex64, device=device)
        r = torch.conj_physical_(tc) if where == "torch" else tc.conj_physical_()
        assert r is tc
        np.testing.assert_allclose(tc.cpu().numpy(), np.array([1.0 - 2.0j, -3.0 + 4.0j], dtype=np.complex64))

    # addmv_ (forward + backward)
    for where in ("torch", "tensor"):
        x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device, requires_grad=True)
        y = x * 1.0
        mat = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
        vec = torch.tensor([5.0, 6.0], dtype=torch.float32, device=device)
        r = torch.addmv_(y, mat, vec, beta=2.0, alpha=0.5) if where == "torch" else y.addmv_(mat, vec, beta=2.0, alpha=0.5)
        assert r is y
        np.testing.assert_allclose(y.detach().cpu().numpy(), [10.5, 23.5], rtol=1e-5)
        y.sum().backward()
        np.testing.assert_allclose(x.grad.detach().cpu().numpy(), [2.0, 2.0], rtol=1e-5)

    # as_strided_ (non-leaf forward + backward, leaf rejection)
    for where in ("torch", "tensor"):
        x = torch.arange(12, dtype=torch.float32, device=device, requires_grad=True)
        y = x * 2.0
        r = torch.as_strided_(y, (2, 3), (3, 1), 2) if where == "torch" else y.as_strided_((2, 3), (3, 1), 2)
        assert r is y
        assert tuple(y.shape) == (2, 3) and y.stride() == (3, 1) and y.storage_offset() == 2
        np.testing.assert_allclose(y.detach().cpu().numpy(), [[4.0, 6.0, 8.0], [10.0, 12.0, 14.0]])
        y.sum().backward()
        np.testing.assert_allclose(
            x.grad.detach().cpu().numpy(),
            [0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        )

    xl = torch.arange(6, dtype=torch.float32, device=device, requires_grad=True)
    with pytest.raises(RuntimeError, match="leaf Variable"):
        torch.as_strided_(xl, (2, 3), (3, 1))

    # gcd_ & lcm_ (integer values + float rejection)
    for where in ("torch", "tensor"):
        a = torch.tensor([0, 12, -18], dtype=torch.int64, device=device)
        b = torch.tensor([0, 8, 24], dtype=torch.int64, device=device)
        r = torch.gcd_(a, b) if where == "torch" else a.gcd_(b)
        assert r is a and a.cpu().tolist() == [0, 4, 6]

        a2 = torch.tensor([0, 12, -18], dtype=torch.int64, device=device)
        r2 = torch.lcm_(a2, b) if where == "torch" else a2.lcm_(b)
        assert r2 is a2 and a2.cpu().tolist() == [0, 24, 72]

    with pytest.raises(NotImplementedError):
        torch.gcd_(torch.ones(2, device=device), torch.ones(2, device=device))
    with pytest.raises(NotImplementedError):
        torch.lcm_(torch.ones(2, device=device), torch.ones(2, device=device))

    # ldexp_ (forward + backward + int rejection)
    for where in ("torch", "tensor"):
        x = torch.tensor([1.5, -2.0], dtype=torch.float32, device=device, requires_grad=True)
        y = x * 1.0
        exp_t = torch.tensor([2, 3], dtype=torch.int64, device=device)
        r = torch.ldexp_(y, exp_t) if where == "torch" else y.ldexp_(exp_t)
        assert r is y
        np.testing.assert_allclose(y.detach().cpu().numpy(), [6.0, -16.0], rtol=1e-5)
        y.sum().backward()
        np.testing.assert_allclose(x.grad.detach().cpu().numpy(), [4.0, 8.0], rtol=1e-5)

    with pytest.raises(RuntimeError):
        torch.ldexp_(torch.tensor([1, 2], dtype=torch.int64, device=device), torch.tensor([1, 2], device=device))

    # xlogy_ (tensor & scalar + backward)
    for where in ("torch", "tensor"):
        x = torch.tensor([0.0, 2.0], dtype=torch.float32, device=device, requires_grad=True)
        y = x * 1.0
        other = torch.tensor([0.0, 3.0], dtype=torch.float32, device=device)
        r = torch.xlogy_(y, other) if where == "torch" else y.xlogy_(other)
        assert r is y
        np.testing.assert_allclose(y.detach().cpu().numpy(), [0.0, 2.0 * math.log(3.0)], rtol=1e-5)
        y.sum().backward()
        np.testing.assert_allclose(x.grad.detach().cpu().numpy(), [0.0, math.log(3.0)], rtol=1e-5)

    xs = torch.tensor([0.0, 2.0], dtype=torch.float32, device=device)
    assert torch.xlogy_(xs, 3.0) is xs
    np.testing.assert_allclose(xs.cpu().numpy(), [0.0, 2.0 * math.log(3.0)], rtol=1e-5)

    # resize_as_ & resize_as_sparse_
    src = torch.ones((2, 3), dtype=torch.float32, device=device)
    tmpl = torch.empty((3, 2), dtype=torch.float32, device=device)
    assert torch.resize_as_(src, tmpl) is src and tuple(src.shape) == (3, 2)

    with pytest.raises(NotImplementedError):
        torch.resize_as_sparse_(src, tmpl)
    with pytest.raises(NotImplementedError):
        src.resize_as_sparse_(tmpl)
    if device == "cpu":
        idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
        val = torch.tensor([1.0, 2.0], dtype=torch.float32)
        s1 = torch.sparse_coo_tensor(idx, val, (2, 2))
        s2 = torch.sparse_coo_tensor(idx, val, (4, 5))
        assert torch.resize_as_sparse_(s1, s2) is s1
        assert tuple(s1.shape) == (4, 5)


@pytest.mark.parametrize("device", _DEVICES)
def test_module_only_inplace_ops(device):
    # celu_, rrelu_, selu_, threshold_
    x = torch.tensor([[0.2, 1.0], [-1.0, 2.0]], dtype=torch.float32, device=device, requires_grad=True)
    y = x * 1.0
    assert torch.threshold_(y, 0.5, -1.0) is y
    np.testing.assert_allclose(y.detach().cpu().numpy(), [[-1.0, 1.0], [-1.0, 2.0]])

    y2 = x * 1.0
    assert torch.celu_(y2, 2.0) is y2
    np.testing.assert_allclose(
        y2.detach().cpu().numpy(),
        [[0.2, 1.0], [2.0 * (math.exp(-0.5) - 1.0), 2.0]],
        rtol=1e-5,
    )

    y3 = x * 1.0
    assert torch.rrelu_(y3, 0.1, 0.3, False) is y3
    np.testing.assert_allclose(y3.detach().cpu().numpy(), [[0.2, 1.0], [-0.2, 2.0]], rtol=1e-5)

    # dropout_, alpha_dropout_, feature_dropout_, feature_alpha_dropout_
    for name in ("dropout_", "alpha_dropout_", "feature_dropout_", "feature_alpha_dropout_"):
        fn = getattr(torch, name)
        t_eval = torch.ones((2, 3, 2), dtype=torch.float32, device=device)
        assert fn(t_eval, 0.5, False) is t_eval
        np.testing.assert_allclose(t_eval.cpu().numpy(), np.ones((2, 3, 2), dtype=np.float32))

        t_train = torch.ones((2, 3, 2), dtype=torch.float32, device=device)
        assert fn(t_train, 0.5, True) is t_train
        assert tuple(t_train.shape) == (2, 3, 2)

    for name in ("feature_dropout_", "feature_alpha_dropout_"):
        with pytest.raises(RuntimeError, match="at least 2 dimensions"):
            getattr(torch, name)(torch.ones((4,), device=device), 0.5, True)


@pytest.mark.parametrize("device", _DEVICES)
def test_inplace_torch_function_and_dispatch_mode(device):
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types))
            return super().__torch_function__(func, types, args, kwargs or {})

    for name in ("abs_", "acos_", "erfc_", "i0_", "trunc_", "fix_"):
        base = torch.tensor([0.25, 0.5], dtype=torch.float32, device=device)
        sub = base.clone().as_subclass(Rec)
        events.clear()
        out = getattr(torch, name)(sub)
        assert type(out) is Rec and out is sub
        assert len(events) == 1 and events[0][0] is getattr(torch, name)

        sub2 = base.clone().as_subclass(Rec)
        events.clear()
        out2 = getattr(sub2, name)()
        assert type(out2) is Rec and out2 is sub2
        assert len(events) == 1 and events[0][0] is getattr(torch.Tensor, name)

    aten_events = []

    class RecordDispatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            aten_events.append(str(func))
            return func(*args, **(kwargs or {}))

    for name in ("abs_", "acos_", "erfc_", "i0_", "trunc_"):
        x = torch.tensor([0.25, 0.5], dtype=torch.float32, device=device, requires_grad=True)
        y = x * 1.0
        aten_events.clear()
        with RecordDispatch():
            r = getattr(torch, name)(y)
        assert r is y
        assert any(f"aten.{name}" in ev for ev in aten_events), (name, aten_events)


@pytest.mark.parametrize("device", _DEVICES)
def test_as_strided_inplace_view_nograd_empty_and_meta(device):
    # 1. Rebinding a view must not corrupt the base tensor.
    base = torch.arange(12, dtype=torch.float32, device=device)
    v = base[2:8]
    r = v.as_strided_((2, 2), (2, 1), 1)
    assert r is v
    assert tuple(v.shape) == (2, 2)
    assert v.stride() == (2, 1)
    assert v.storage_offset() == 1
    np.testing.assert_allclose(v.cpu().numpy(), [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(base.cpu().numpy(), np.arange(12, dtype=np.float32))

    # 2. Leaf requires_grad=True mutated under no_grad() keeps requires_grad & is_leaf (incl. non-contiguous).
    leaf = torch.arange(12, dtype=torch.float32, device=device, requires_grad=True)
    with torch.no_grad():
        r2 = leaf.as_strided_((2, 3), (4, 1), 2)
    assert r2 is leaf
    assert leaf.requires_grad and leaf.is_leaf
    assert tuple(leaf.shape) == (2, 3) and leaf.stride() == (4, 1) and leaf.storage_offset() == 2
    np.testing.assert_allclose(leaf.detach().cpu().numpy(), [[2.0, 3.0, 4.0], [6.0, 7.0, 8.0]])

    # 2b. View of trainable leaf rejected outside no_grad().
    leaf2 = torch.arange(12, dtype=torch.float32, device=device, requires_grad=True)
    v2 = leaf2[2:8]
    with pytest.raises(RuntimeError, match="leaf Variable"):
        v2.as_strided_((2, 2), (2, 1), 1)

    # 3. Empty target preserves stride & storage_offset metadata.
    e = torch.arange(6, dtype=torch.float32, device=device)
    r3 = e.as_strided_((0, 3), (3, 1), 2)
    assert r3 is e
    assert tuple(e.shape) == (0, 3) and e.stride() == (3, 1) and e.storage_offset() == 2

    # 4. 0-D target works cleanly.
    s0 = torch.arange(6, dtype=torch.float32, device=device)
    r4 = s0.as_strided_((), (), 3)
    assert r4 is s0
    assert tuple(s0.shape) == () and s0.stride() == () and s0.storage_offset() == 3
    assert s0.item() == 3.0

    # 5. Meta tensor as_strided_.
    if device == "cpu":
        m = torch.empty(12, dtype=torch.float32, device="meta")
        rm = m.as_strided_((2, 3), (3, 1), 2)
        assert rm is m
        assert tuple(m.shape) == (2, 3) and m.stride() == (3, 1) and m.storage_offset() == 2


def test_sparse_coo_and_csr_resize_as_sparse_contracts():
    idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    val = torch.tensor([1.0, 2.0], dtype=torch.float32)

    # COO grow preserves entries, including dense-backed COO created via to_sparse().
    coo = torch.sparse_coo_tensor(idx, val, (3, 3))
    coo_big = torch.sparse_coo_tensor(idx, val, (5, 6))
    assert coo.resize_as_sparse_(coo_big) is coo
    assert tuple(coo.shape) == (5, 6) and coo._nnz() == 2
    assert coo.to_dense().sum().item() == 3.0

    dense_backed = torch.tensor([[0.0, 1.0], [2.0, 0.0]], dtype=torch.float32).to_sparse()
    assert dense_backed.resize_as_sparse_(coo_big) is dense_backed
    assert tuple(dense_backed.shape) == (5, 6)
    assert dense_backed.to_dense().sum().item() == 3.0
    assert dense_backed.to_dense()[0, 1].item() == 1.0 and dense_backed.to_dense()[1, 0].item() == 2.0

    # Non-empty COO rejects shrinking sparse dims, changing sparse_dim, and shrinking dense dims.
    coo_small = torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.int64), torch.empty((0,)), (1, 1)
    )
    with pytest.raises(RuntimeError, match="shrinking"):
        coo.resize_as_sparse_(coo_small)

    coo_3d = torch.sparse_coo_tensor(
        torch.empty((3, 0), dtype=torch.int64), torch.empty((0,)), (2, 2, 2)
    )
    with pytest.raises(RuntimeError, match="sparse dimensions"):
        coo.resize_as_sparse_(coo_3d)

    coo_h = torch.sparse_coo_tensor(idx, torch.ones((2, 4)), (3, 3, 4))
    coo_h_small = torch.sparse_coo_tensor(idx, torch.ones((2, 2)), (5, 6, 2))
    with pytest.raises(RuntimeError, match="shrinking"):
        coo_h.resize_as_sparse_(coo_h_small)

    # Empty COO allows changing sparse_dim & shrinking.
    coo_empty = torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.int64), torch.empty((0,)), (3, 3)
    )
    assert coo_empty.resize_as_sparse_(coo_3d) is coo_empty
    assert tuple(coo_empty.shape) == (2, 2, 2) and coo_empty.sparse_dim() == 3
    assert tuple(coo_empty.to_dense().shape) == (2, 2, 2)

    # Cross-layout (COO <-> CSR) rejected.
    csr = torch.sparse_csr_tensor(
        torch.tensor([0, 1, 2]), torch.tensor([1, 0]), torch.tensor([10.0, 20.0]), size=(2, 2)
    )
    with pytest.raises(RuntimeError):
        coo.resize_as_sparse_(csr)
    with pytest.raises(RuntimeError):
        csr.resize_as_sparse_(coo)

    # CSR grow & shrink update crow/col/values and keep invariants + to_dense() valid.
    csr_big = torch.sparse_csr_tensor(
        torch.tensor([0, 1, 2, 2, 2]), torch.tensor([1, 0]), torch.tensor([1.0, 2.0]), size=(4, 5)
    )
    assert csr.resize_as_sparse_(csr_big) is csr
    assert tuple(csr.shape) == (4, 5)
    assert csr.crow_indices().tolist() == [0, 1, 2, 2, 2]
    assert csr.col_indices().tolist() == [1, 0]
    np.testing.assert_allclose(csr.values().cpu().numpy(), [10.0, 20.0])
    d_big = csr.to_dense()
    assert tuple(d_big.shape) == (4, 5) and d_big[0, 1].item() == 10.0 and d_big[1, 0].item() == 20.0

    csr_empty = torch.sparse_csr_tensor(
        torch.tensor([0, 0]), torch.tensor([], dtype=torch.int64), torch.tensor([]), size=(1, 1)
    )
    assert csr.resize_as_sparse_(csr_empty) is csr
    assert tuple(csr.shape) == (1, 1) and csr.crow_indices().tolist() == [0, 0]
    assert csr.col_indices().tolist() == [] and csr.values().tolist() == []
    assert tuple(csr.to_dense().shape) == (1, 1)


@pytest.mark.parametrize("device", _DEVICES)
def test_ldexp_inplace_numerical_stability_complex_and_arg_contracts(device):
    # 0 * 2^200 and inf * 2^-200 must never produce NaN.
    z = torch.tensor([0.0, -0.0], dtype=torch.float32, device=device)
    z.ldexp_(torch.tensor([200, 200], dtype=torch.int64, device=device))
    assert not torch.isnan(z).any()
    np.testing.assert_allclose(z.cpu().numpy(), [0.0, -0.0])

    inf_t = torch.tensor([float("inf"), float("-inf")], dtype=torch.float32, device=device)
    inf_t.ldexp_(torch.tensor([-200, -200], dtype=torch.int64, device=device))
    assert torch.isinf(inf_t).all() and inf_t[0].item() > 0 and inf_t[1].item() < 0

    # Extreme float32 exponents without intermediate exp2 overflow/underflow.
    small32 = torch.tensor([1e-30], dtype=torch.float32, device=device)
    small32.ldexp_(torch.tensor([150], dtype=torch.int64, device=device))
    np.testing.assert_allclose(small32.cpu().numpy(), [1e-30 * (2.0 ** 150)], rtol=1e-5)

    big32 = torch.tensor([1e30], dtype=torch.float32, device=device)
    big32.ldexp_(torch.tensor([-150], dtype=torch.int64, device=device))
    np.testing.assert_allclose(big32.cpu().numpy(), [1e30 * (2.0 ** -150)], rtol=1e-5)

    # Extreme float64 exponents beyond |exp| > 1023.
    small64 = torch.tensor([1e-300], dtype=torch.float64, device=device)
    small64.ldexp_(torch.tensor([1100], dtype=torch.int64, device=device))
    np.testing.assert_allclose(small64.cpu().numpy(), [math.ldexp(1e-300, 1100)], rtol=1e-12)

    big64 = torch.tensor([1e300], dtype=torch.float64, device=device)
    big64.ldexp_(torch.tensor([-1100], dtype=torch.int64, device=device))
    np.testing.assert_allclose(big64.cpu().numpy(), [math.ldexp(1e300, -1100)], rtol=1e-12)

    # NaN exponent propagates NaN even for 0.0 and inf.
    nan_x = torch.tensor([0.0, 1.0, float("inf")], dtype=torch.float32, device=device)
    nan_x.ldexp_(torch.tensor([float("nan")] * 3, dtype=torch.float32, device=device))
    assert torch.isnan(nan_x).all()

    # Complex self (forward + backward).
    cx = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex64, device=device, requires_grad=True)
    cy = cx * 1.0
    assert cy.ldexp_(torch.tensor([2, 3], dtype=torch.int64, device=device)) is cy
    np.testing.assert_allclose(
        cy.detach().cpu().numpy(), np.array([4.0 + 8.0j, 24.0 - 32.0j], dtype=np.complex64), rtol=1e-5
    )
    cy.real.sum().backward()
    np.testing.assert_allclose(
        cx.grad.detach().cpu().numpy(), np.array([4.0 + 0.0j, 8.0 + 0.0j], dtype=np.complex64), rtol=1e-5
    )

    # Scalar other -> TypeError; bool other -> NotImplementedError (CPU oracle contract).
    with pytest.raises(TypeError):
        torch.tensor([1.0], device=device).ldexp_(2)
    if device == "cpu":
        with pytest.raises(NotImplementedError):
            torch.tensor([1.0], device=device).ldexp_(torch.tensor([True], device=device))

    if device == "cuda":
        with pytest.raises(RuntimeError, match="same device"):
            torch.tensor([1.0], device="cuda").ldexp_(torch.tensor([2], device="cpu"))
    else:
        m = torch.empty(2, dtype=torch.float32, device="meta")
        me = torch.empty(2, dtype=torch.int64, device="meta")
        assert m.ldexp_(me) is m and tuple(m.shape) == (2,)


@pytest.mark.parametrize("device", _DEVICES)
def test_gcd_lcm_arg_device_and_meta_contracts(device):
    for name in ("gcd_", "lcm_"):
        with pytest.raises(TypeError):
            getattr(torch.tensor([12, 18], dtype=torch.int64, device=device), name)(8)
        with pytest.raises(TypeError):
            getattr(torch, name)(torch.tensor([12, 18], dtype=torch.int64, device=device), 8)
        with pytest.raises(RuntimeError, match="broadcast"):
            getattr(torch.tensor([12, 18], dtype=torch.int64, device=device), name)(
                torch.tensor([[8, 6], [4, 2]], dtype=torch.int64, device=device)
            )
        if device == "cuda":
            with pytest.raises(RuntimeError, match="same device"):
                getattr(torch.tensor([12], dtype=torch.int64, device="cuda"), name)(
                    torch.tensor([8], dtype=torch.int64, device="cpu")
                )
        else:
            ma = torch.empty((2, 3), dtype=torch.int64, device="meta")
            mb = torch.empty((3,), dtype=torch.int64, device="meta")
            assert getattr(ma, name)(mb) is ma and tuple(ma.shape) == (2, 3)
            with pytest.raises(RuntimeError):
                getattr(torch.empty((2,), dtype=torch.int64, device="meta"), name)(
                    torch.empty((3,), dtype=torch.int64, device="meta")
                )


@pytest.mark.parametrize("device", _DEVICES)
def test_multiarg_kwarg_input_fix_out_and_xlogy_complex(device):
    # Keyword input= on multi-arg module inplace ops & duplicate rejection.
    t = torch.tensor([float("nan"), 1.0], dtype=torch.float32, device=device)
    assert torch.nan_to_num_(input=t, nan=0.0) is t
    np.testing.assert_allclose(t.cpu().numpy(), [0.0, 1.0])

    with pytest.raises(TypeError, match="multiple values for argument 'input'"):
        torch.nan_to_num_(t, input=t)

    v = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device)
    assert torch.addmv_(
        input=v,
        mat=torch.eye(2, dtype=torch.float32, device=device),
        vec=torch.tensor([3.0, 4.0], dtype=torch.float32, device=device),
    ) is v
    np.testing.assert_allclose(v.cpu().numpy(), [4.0, 6.0])

    # torch.fix(..., out=) with matching and resized buffers.
    src = torch.tensor([1.7, -2.3], dtype=torch.float32, device=device)
    buf = torch.empty(2, dtype=torch.float32, device=device)
    assert torch.fix(src, out=buf) is buf
    np.testing.assert_allclose(buf.cpu().numpy(), [1.0, -2.0])

    buf_empty = torch.empty(0, dtype=torch.float32, device=device)
    assert torch.fix(src, out=buf_empty) is buf_empty
    np.testing.assert_allclose(buf_empty.cpu().numpy(), [1.0, -2.0])

    # xlogy_ rejects complex self (NotImplementedError) and complex other on real self (RuntimeError).
    with pytest.raises(NotImplementedError):
        torch.tensor([1.0 + 2.0j], dtype=torch.complex64, device=device).xlogy_(
            torch.tensor([2.0], device=device)
        )
    with pytest.raises(RuntimeError, match="can't be cast"):
        torch.tensor([1.0], dtype=torch.float32, device=device).xlogy_(
            torch.tensor([1.0 + 2.0j], dtype=torch.complex64, device=device)
        )
    with pytest.raises(RuntimeError, match="can't be cast"):
        torch.tensor([1.0], dtype=torch.float32, device=device).xlogy_(1.0 + 2.0j)
