"""CUDA training dispatch must preserve the fused LayerNorm tape and its VJPs."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor.backends.cuda.kernels.nn import layer_norm_training_cuda as ln


pytestmark = pytest.mark.cuda
H = 256
EPS = 1e-5


@pytest.fixture(autouse=True)
def cuda():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    with jt.flag_scope(use_cuda=1, backend_fallback="error", auto_graph_replay=0):
        device = jt.current_device()
        token = jt.core._set_tensor_placement(1, device)
        previous = jt.core._set_construction_placement(1, device)
        try:
            yield
        finally:
            jt.core._restore_construction_placement(previous)
            jt.core._reset_tensor_placement(token)


def inputs(ad="float32", bd="float32", param="float32", rows=64):
    rng = np.random.default_rng(245)
    return [jt.array(rng.standard_normal(shape).astype("float32")).cast(dt).start_grad()
            for shape, dt in (((rows, H), ad), ((rows, H), bd), ((H,), param), ((H,), param))]


def exact(actual, expected):
    assert len(actual) == len(expected)
    for got, ref in zip(actual, expected):
        if ref is None:
            assert got is None
            continue
        assert got.dtype == ref.dtype
        got.sync()
        assert got.location() == "device"
        np.testing.assert_array_equal(got.float32().numpy(), ref.float32().numpy())


@pytest.mark.parametrize("ad,bd,param", [
    ("float32", "float32", "float32"),
    ("float16", "float16", "float16"),
    ("bfloat16", "bfloat16", "bfloat16"),
    ("float16", "float16", "float32"),
    ("bfloat16", "bfloat16", "float32"),
    ("float32", "float16", "float32"),
])
def test_add_training_tape_matches_standalone(ad, bd, param):
    a, b, w, bias = inputs(ad, bd, param)
    s = a + b
    sd = str(s.dtype)
    entry = ln._layer_norm_cuda if sd == param else ln._add_layer_norm_amp_cuda
    y = entry(s, (H,), w, bias, EPS)
    assert y is not None and str(y.dtype) == param
    assert y._producer_name() == s._producer_name() == "tape"
    dy, ds = inputs(param, sd)[:2]
    grads = jt.grad((y * dy).sum() + (s * ds).sum(), [a, b, w, bias])
    # Exercise the safe standalone entry independently of matching and tape replacement.
    ref = ln._add_layer_norm_training_cls(H, ad, bd, sd, param, param, EPS)()
    ry, rs = ref.execute(a, b, w, bias)
    exact([y, s, *grads], [ry, rs, *ref.grad(dy, ds)])


def test_uniform_dispatch_skips_unrelated_checks():
    a, b, w, bias = inputs()
    x = a + b
    assert x.placement_backend == w.placement_backend == bias.placement_backend == 1
    with patch.object(ln, "_has_retained_or_hook", side_effect=AssertionError), \
            patch.object(ln, "dispatch_context", side_effect=AssertionError), \
            patch.object(ln, "_jittor_dtype_name", wraps=ln._jittor_dtype_name) as name:
        y = ln._try_fused_add_layer_norm_cuda(x, w, bias, EPS)
        assert y is not None
        name.assert_called_once_with(x.dtype)
    y.sync()


@pytest.mark.parametrize("mode", ["both", "y", "s", "neither"])
def test_strided_and_partial_gradients(mode):
    _, b, w, bias = inputs()
    cls = ln._add_layer_norm_training_cls(H, *("float32",) * 5, EPS)
    fn = cls()
    a = jt.randn(H, 64)._storage_permute((1, 0))
    dy = jt.randn(H, 64)._storage_permute((1, 0))
    ds = jt.randn(H, 64)._storage_permute((1, 0))
    assert not any(v._storage_is_contiguous() for v in (a, dy, ds))
    actual = fn.execute(a, b, w, bias)
    ref = cls()
    expected = ref.execute(a.contiguous(), b, w, bias)
    exact(actual, expected)
    gy = dy if mode in ("both", "y") else None
    gs = ds if mode in ("both", "s") else None
    grads = fn.grad(gy, gs)
    if gy is None:
        exact(grads, (gs, gs, None, None))
    else:
        exact(grads, ref.grad(dy.contiguous(), ds.contiguous() if gs is not None else None))


@pytest.mark.parametrize("backend", ["rocm_legacy", "corex_legacy"])
def test_ambiguous_placement_requires_cuda_dispatch(backend):
    a, b, _, bias = inputs()
    x = a + b
    weight = SimpleNamespace(placement_backend=-1, device_id=x.device_id)
    with patch.object(ln, "dispatch_context", return_value=SimpleNamespace(backend=backend)) as query:
        assert ln._try_fused_add_layer_norm_cuda(x, weight, bias, EPS) is None
        query.assert_called_once_with(x, weight, bias)


def test_non_add_and_small_add_fallback():
    a, b, w, bias = inputs(rows=8)
    with patch.object(ln, "dispatch_context", side_effect=AssertionError):
        assert ln._try_fused_add_layer_norm_cuda(a, w, bias, EPS) is None
        assert ln._try_fused_add_layer_norm_cuda(a + b, w, bias, EPS) is None
    y = ln._layer_norm_cuda(a, (H,), w, bias, EPS)
    assert y._producer_name() == "code"
    y.sync()
    with jt.flag_scope(keep_graph=2):
        fused = ln._try_fused_add_layer_norm_cuda(a + b, w, bias, EPS)
        assert fused is not None
        fused.sync()


def dropout(src):
    bits = np.random.default_rng(83).integers(2, size=tuple(src.shape), dtype=np.uint8)
    mask = jt.array(bits).stop_grad()
    return src * (mask.float32() * 2.0).stop_grad(), mask


@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("observe", [True, False])
def test_dropout_branches_and_observed_gradient(left, observe):
    src, residual, w, bias = inputs()
    dropped, mask = dropout(src)
    s = dropped + residual if left else residual + dropped
    with patch.object(ln, "_add_dropout_layer_norm_fwd_sources",
                      wraps=ln._add_dropout_layer_norm_fwd_sources) as fwd:
        y = ln._layer_norm_cuda(s, (H,), w, bias, EPS)
        fwd.assert_called_once()
    dy, ds = inputs()[:2]
    targets = [src, residual, w, bias] + ([dropped] if observe else [])
    grads = jt.grad((y * dy).sum() + (s * ds).sum(), targets)
    cls = ln._add_layer_norm_training_cls(H, *("float32",) * 5, EPS)
    # Compare against the standalone kernel with the same reduction order.
    # An observed output routes the gradient through the original multiply.
    if observe:
        ref = cls()
        ry, rs = ref.execute(dropped, residual, w, bias)
        gd, gr, gw, gb = ref.grad(dy, ds)
        expected = [gd * (mask.float32() * 2.0), gr, gw, gb, gd]
    else:
        ref = cls(2.0)
        ry, rs = ref.execute(src, residual, w, bias, mask)
        expected = ref.grad(dy, ds)[:4]
        exact([grads[0]], [grads[1] * (mask.float32() * 2.0)])
    exact([y, s, *grads], [ry, rs, *expected])


def test_retained_dropout_and_hooks(monkeypatch):
    src, residual, w, bias = inputs()
    dropped, mask = dropout(src)
    for attr in ("_backward_hooks", "_jittor_gradient_hooks", "_retains_grad",
                 "retains_grad", "_torch_retains_grad"):
        with monkeypatch.context() as m:
            m.setattr(dropped, attr, True, raising=False)
            assert ln._match_dropout_mul_f32(dropped, src.shape, src.device_id) is None
    s = dropped + residual
    s._backward_hooks = {1: lambda g: g}
    assert ln._try_fused_add_layer_norm_cuda(s, w, bias, EPS) is None
    # Retention can begin after the forward, and must route the VJP through
    # the original multiply even when it is not an explicit gradient target.
    state = SimpleNamespace(retained={})
    monkeypatch.setitem(sys.modules, "jittor.compat.torch.tensor_state",
                        SimpleNamespace(get_tensor_state=lambda module: state))
    assert ln._match_dropout_mul_f32(dropped, src.shape, src.device_id) is not None
    fn = ln._add_layer_norm_training_cls(H, *("float32",) * 5, EPS)(2.0, dropped.var_ptr)
    fn.execute(src, residual, w, bias, mask, dropped)
    state.retained[1] = dropped
    assert ln._match_dropout_mul_f32(dropped, src.shape, src.device_id) is None
    ds = jt.randn(src.shape)
    exact(fn.grad(None, ds), (None, ds, None, None, None, ds))
    da, db, _, _, _, dd = fn.grad(ds, None)
    assert da is None
    exact([dd], [db])
