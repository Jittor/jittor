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
    assert y._producer_name() == s._producer_name() == "code"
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


@pytest.mark.parametrize("ad,bd,param", [
    ("float32", "float32", "float32"),
    ("bfloat16", "bfloat16", "bfloat16"),
    ("float32", "float16", "float32"),
    ("float32", "bfloat16", "float32"),
])
@pytest.mark.parametrize("mode", ["y_only", "both", "s_only"])
def test_native_codeop_add_ln_all_grad_modes_and_dtypes(ad, bd, param, mode):
    a, b, w, bias = inputs(ad, bd, param)
    s = a + b
    sd = str(s.dtype)
    entry = ln._layer_norm_cuda if sd == param else ln._add_layer_norm_amp_cuda
    y = entry(s, (H,), w, bias, EPS)
    assert y._producer_name() == s._producer_name() == "code"
    dy, ds = inputs(param, sd)[:2]
    ref = ln._add_layer_norm_training_cls(H, ad, bd, sd, param, param, EPS)()
    ry, rs = ref.execute(a, b, w, bias)
    if mode == "y_only":
        grads = jt.grad((y * dy).sum(), [a, b, w, bias])
        ref_grads = ref.grad(dy, None)
    elif mode == "both":
        grads = jt.grad((y * dy).sum() + (s * ds).sum(), [a, b, w, bias])
        ref_grads = ref.grad(dy, ds)
    else:
        # Residual-only backward: w/bias grads must be zero/unused and passthrough must be differentiable.
        grads_ab = jt.grad((s * ds).sum(), [a, b])
        ref_ab = ref.grad(None, ds)[:2]
        exact([y, s, *grads_ab], [ry, rs, *ref_ab])
        # Second-order differentiation through residual-only passthrough must remain valid.
        scale = jt.array(np.full((64, H), 1.5, dtype="float32")).cast(sd).start_grad()
        g_a = jt.grad((s * scale).sum(), a)
        g_scale = jt.grad(g_a.float32().sum(), scale)
        np.testing.assert_allclose(g_scale.float32().numpy(), np.ones((64, H), dtype=np.float32), atol=1e-4)
        return
    exact([y, s, *grads], [ry, rs, *ref_grads])


def test_native_codeop_add_ln_edge_cases():
    # 1. Self-add (a is b): shared grad_ab must accumulate 2x into a.
    a, _, w, bias = inputs("float32", "float32", "float32")
    s = a + a
    y = ln._layer_norm_cuda(s, (H,), w, bias, EPS)
    assert y._producer_name() == s._producer_name() == "code"
    dy, ds = inputs("float32", "float32")[:2]
    ga, gw, gb = jt.grad((y * dy).sum() + (s * ds).sum(), [a, w, bias])
    ref = ln._add_layer_norm_training_cls(H, *("float32",) * 5, EPS)()
    ref.execute(a, a, w, bias)
    ra, rb, rw, rbias = ref.grad(dy, ds)
    np.testing.assert_allclose(ga.numpy(), (ra + rb).numpy(), atol=1e-4, rtol=1e-4)
    exact([gw, gb], [rw, rbias])

    # 2. Single requires_grad input (b stop_grad).
    a2, b2, w2, bias2 = inputs("float32", "float32", "float32")
    b2 = b2.stop_grad()
    s2 = a2 + b2
    y2 = ln._layer_norm_cuda(s2, (H,), w2, bias2, EPS)
    assert y2._producer_name() == "code"
    ga2, gw2, gb2 = jt.grad((y2 * dy).sum(), [a2, w2, bias2])
    ref2 = ln._add_layer_norm_training_cls(H, *("float32",) * 5, EPS)()
    ref2.execute(a2, b2, w2, bias2)
    ra2, _, rw2, rbias2 = ref2.grad(dy, None)
    exact([ga2, gw2, gb2], [ra2, rw2, rbias2])

    # 3. Non-contiguous / broadcast grad_y (y.sum()) and permuted grad_y/grad_s.
    a3, b3, w3, bias3 = inputs("float32", "float32", "float32")
    s3 = a3 + b3
    y3 = ln._layer_norm_cuda(s3, (H,), w3, bias3, EPS)
    assert y3._producer_name() == "code"
    grads3 = jt.grad(y3.sum() + s3.sum(), [a3, b3, w3, bias3])
    ones = jt.ones((64, H), dtype="float32")
    ref3 = ln._add_layer_norm_training_cls(H, *("float32",) * 5, EPS)()
    ref3.execute(a3, b3, w3, bias3)
    exact(grads3, ref3.grad(ones, ones))

    # 4. Alternating y-only and y+s on cached code handle, plus retain_graph=True.
    for has_s in (False, True, False, True):
        aa, bb, ww, bi = inputs("float32", "float32", "float32")
        ss = aa + bb
        yy = ln._layer_norm_cuda(ss, (H,), ww, bi, EPS)
        assert yy._producer_name() == "code"
        loss = (yy * dy).sum() + ((ss * ds).sum() if has_s else 0)
        g1 = jt.grad(loss, [aa, bb, ww, bi], retain_graph=True)
        g2 = jt.grad(loss, [aa, bb, ww, bi])
        exact(g1, g2)

    # 5. Saved-version contract (under EXPLICIT_REQUIRES_GRAD policy, as in Torch compat):
    #    mutating y or unused bias is legal; mutating s or weight raises.
    from jittor.autograd.policy import EXPLICIT_REQUIRES_GRAD, policy_scope
    with policy_scope(EXPLICIT_REQUIRES_GRAD):
        am, bm, wm, bim = inputs("float32", "float32", "float32")
        sm = am + bm
        ym = ln._layer_norm_cuda(sm, (H,), wm, bim, EPS)
        loss_m = (ym * dy).sum()
        jt.sync_all(True)
        with jt.no_grad():
            ym._copy_into(jt.zeros_like(ym))
            bim._copy_into(jt.zeros_like(bim))
        gm = jt.grad(loss_m, [am, bm, wm, bim])
        for g in gm:
            g.sync()

        aw, bw, ww, biw = inputs("float32", "float32", "float32")
        sw = aw + bw
        yw = ln._layer_norm_cuda(sw, (H,), ww, biw, EPS)
        loss_w = (yw * dy).sum()
        jt.sync_all(True)
        with jt.no_grad():
            ww._copy_into(jt.zeros_like(ww))
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            jt.grad(loss_w, [aw, bw, ww, biw])

        as_, bs_, ws_, bis_ = inputs("float32", "float32", "float32")
        ss_ = as_ + bs_
        ys_ = ln._layer_norm_cuda(ss_, (H,), ws_, bis_, EPS)
        loss_s = (ys_ * dy).sum()
        jt.sync_all(True)
        with jt.no_grad():
            ss_._copy_into(jt.zeros_like(ss_))
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            jt.grad(loss_s, [as_, bs_, ws_, bis_])

    # 6. Second-derivative rejection on primary LayerNorm backward.
    a4, b4, w4, bias4 = inputs("float32", "float32", "float32")
    s4 = a4 + b4
    y4 = ln._layer_norm_cuda(s4, (H,), w4, bias4, EPS)
    g_first = jt.grad((y4 * dy).sum(), a4, retain_graph=True)
    with pytest.raises(RuntimeError):
        jt.grad(g_first.sum(), a4)

    # 7. P1.1: pre-initialized clean storage-version token on residual `s = a + b` before
    #    fused LayerNorm replacement must rebase cleanly (unmodified backward succeeds;
    #    genuine mutation on `s` still raises saved-version error).
    with policy_scope(EXPLICIT_REQUIRES_GRAD):
        ap, bp, wp, bip = inputs("float32", "float32", "float32")
        sp = ap + bp
        _ = sp._saved_storage_version()
        yp = ln._layer_norm_cuda(sp, (H,), wp, bip, EPS)
        assert yp._producer_name() == sp._producer_name() == "code"
        gp = jt.grad((yp * dy).sum(), [ap, bp, wp, bip])
        for g in gp:
            g.sync()

        ap2, bp2, wp2, bip2 = inputs("float32", "float32", "float32")
        sp2 = ap2 + bp2
        _ = sp2._saved_storage_version()
        yp2 = ln._layer_norm_cuda(sp2, (H,), wp2, bip2, EPS)
        loss_p2 = (yp2 * dy).sum()
        jt.sync_all(True)
        with jt.no_grad():
            sp2._copy_into(jt.zeros_like(sp2))
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            jt.grad(loss_p2, [ap2, bp2, wp2, bip2])

    # 8. P1.2: compiled multi_grad handle reused across distinct read_inputs_mask values
    #    must not collide in the grad executable slot cache.
    handle = jt.compile_code(
        cuda_src='''
        __global__ static void k_tri_fwd(const float* a, const float* b, const float* c, float* y, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = a[i] * b[i] + b[i] * c[i];
        }
        int n = in0->num;
        k_tri_fwd<<<(n + 255) / 256, 256>>>(in0_p, in1_p, in2_p, out0_p, n);
        ''',
        cuda_grad_src=['''
        __global__ static void k_tri_bwd(const float* p1, const float* dy, float* g0, float* g1, float* g2, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) { g0[i] = dy[i] * p1[i]; g1[i] = dy[i]; g2[i] = dy[i] * 2.0f; }
        }
        int n = dout->num;
        k_tri_bwd<<<(n + 255) / 256, 256>>>(pin1_p, dout_p, out0_p, out1_p, out2_p, n);
        '''],
    )
    x0 = jt.array(np.full((32,), 2.0, dtype="float32")).start_grad()
    x1 = jt.array(np.full((32,), 5.0, dtype="float32")).start_grad()
    x2 = jt.array(np.full((32,), 7.0, dtype="float32")).start_grad()
    y_m1 = handle([x0.shape], ["float32"], [x0, x1, x2],
                  data={"multi_grad": 1, "multi_grad_read_inputs_mask": 0b011, "multi_grad_read_outputs_mask": 0})[0]
    g0_m1 = jt.grad(y_m1.sum(), x0)
    g0_m1.sync()
    y_m2 = handle([x0.shape], ["float32"], [x0, x1, x2],
                  data={"multi_grad": 1, "multi_grad_read_inputs_mask": 0b110, "multi_grad_read_outputs_mask": 0})[0]
    g0_m2 = jt.grad(y_m2.sum(), x0)
    np.testing.assert_allclose(g0_m1.numpy(), np.full((32,), 5.0, dtype="float32"), atol=1e-5)
    np.testing.assert_allclose(g0_m2.numpy(), np.full((32,), 5.0, dtype="float32"), atol=1e-5)


def test_layer_norm_training_reuses_hoisted_function_class_without_build_class():
    """Repeated standalone LayerNorm training calls must not dynamically build a
    new jt.Function subclass per call, and must preserve isolated per-call state."""
    import builtins

    x1, _, w1, b1 = inputs(rows=32)
    x2, _, w2, b2 = inputs(rows=48)
    real_build_class = builtins.__build_class__
    build_calls = []

    def counting_build_class(*args, **kwargs):
        build_calls.append(args[1] if len(args) > 1 else None)
        return real_build_class(*args, **kwargs)

    with patch.object(builtins, "__build_class__", side_effect=counting_build_class):
        y1 = ln._layer_norm_cuda(x1, (H,), w1, b1, EPS)
        y2 = ln._layer_norm_cuda(x2, (H,), w2, b2, EPS)
    assert build_calls == [], f"Unexpected dynamic class creations: {build_calls}"

    # Verify concurrent forward/backward isolation across distinct shapes.
    dy1 = inputs(rows=32)[0]
    dy2 = inputs(rows=48)[0]
    g1 = jt.grad((y1 * dy1).sum(), [x1, w1, b1])
    g2 = jt.grad((y2 * dy2).sum(), [x2, w2, b2])
    for name, x_in, w_in, b_in, dy_in, y_out, grads in (
        ("r32", x1, w1, b1, dy1, y1, g1),
        ("r48", x2, w2, b2, dy2, y2, g2),
    ):
        mean = jt.mean(x_in, dims=[-1], keepdims=True)
        var = jt.mean((x_in - mean) * (x_in - mean), dims=[-1], keepdims=True)
        ref_y = (x_in - mean) * jt.rsqrt(var + EPS) * w_in + b_in
        ref_g = jt.grad((ref_y * dy_in).sum(), [x_in, w_in, b_in])
        np.testing.assert_allclose(y_out.numpy(), ref_y.numpy(), rtol=1e-5, atol=1e-5, err_msg=name)
        for got, ref in zip(grads, ref_g):
            np.testing.assert_allclose(got.numpy(), ref.numpy(), rtol=1e-4, atol=1e-4, err_msg=name)
