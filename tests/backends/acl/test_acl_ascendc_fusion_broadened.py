import ctypes
import math
import numpy as np
import pytest
import jittor as jt


from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers.capability import require_accelerator


@pytest.fixture(autouse=True)
def _require_910b():
    require_accelerator("acl")
    with jt.flag_scope(use_cuda=1):
        from jittor.backends.acl.kernels._soc import soc_name
        if soc_name().startswith("Ascend310"):
            pytest.skip("Requires Ascend 910B/950 ACL backend")
        yield


def _ascendc_lib():
    lib = ctypes.CDLL(jt.core.__file__)
    lib.jt_acl_ascendc_fused_count.restype = ctypes.c_int64
    lib.jt_acl_ascendc_set_enabled.argtypes = [ctypes.c_int]
    lib.jt_acl_ascendc_enabled.restype = ctypes.c_int
    return lib


def _ascendc_fused_count():
    return int(_ascendc_lib().jt_acl_ascendc_fused_count())


class _AscendcScope:
    def __init__(self, enabled):
        self.enabled = int(enabled)
        self.prev = 1

    def __enter__(self):
        lib = _ascendc_lib()
        self.prev = int(lib.jt_acl_ascendc_enabled())
        lib.jt_acl_ascendc_set_enabled(self.enabled)
        return self

    def __exit__(self, *exc):
        _ascendc_lib().jt_acl_ascendc_set_enabled(self.prev)


def _tols(dtype):
    if dtype == "float32":
        return 1e-4, 1e-4
    if dtype == "float16":
        return 1e-2, 1e-2
    return 2.5e-2, 2.5e-2


def _sync_np(v):
    return v.float32().numpy()


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_ascendc_broadened_math_activations(dtype):
    rng = np.random.default_rng(101)
    x_np = rng.uniform(-2.5, 2.5, (128, 256)).astype(np.float32)
    y_np = rng.uniform(0.2, 3.0, (128, 256)).astype(np.float32)
    rtol, atol = _tols(dtype)

    def run_chains(use_fusion):
        with _AscendcScope(use_fusion), jt.no_grad(), forbid_backend_fallbacks():
            x = jt.array(x_np).cast(dtype)
            y = jt.array(y_np).cast(dtype)
            jt.sync([x, y])
            before = _ascendc_fused_count()
            for _ in range(5 if use_fusion else 1):
                # Chain 1: SwiGLU-like x * sigmoid(x) * y
                c1 = x * jt.sigmoid(x) * y
                c1.sync()
                # Chain 2: GELU-tanh formula
                c2 = 0.5 * x * (1.0 + jt.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
                c2.sync()
                # Chain 3: exp + log + sqrt + relu
                c3 = jt.log(1.0 + jt.exp(x)) + jt.sqrt(y + 0.1) + jt.maximum(x, 0.0)
                c3.sync()
            after = _ascendc_fused_count()
            return (_sync_np(c1), _sync_np(c2), _sync_np(c3)), after - before

    ref, _ = run_chains(0)
    got, delta = run_chains(1)
    assert delta >= 3, f"expected >=3 AscendC fused launches, got {delta}"
    for r, g in zip(ref, got):
        np.testing.assert_allclose(g, r, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_ascendc_compare_and_ternary_select(dtype):
    rng = np.random.default_rng(202)
    a_np = rng.normal(0.0, 1.5, (64, 300)).astype(np.float32)
    b_np = rng.normal(0.0, 1.5, (64, 300)).astype(np.float32)
    m_np = rng.integers(0, 2, (64, 300)).astype(np.bool_)
    rtol, atol = _tols(dtype)

    def run_selects(use_fusion):
        with _AscendcScope(use_fusion), jt.no_grad(), forbid_backend_fallbacks():
            a = jt.array(a_np).cast(dtype)
            b = jt.array(b_np).cast(dtype)
            m = jt.array(m_np)
            jt.sync([a, b, m])
            before = _ascendc_fused_count()
            for _ in range(5 if use_fusion else 1):
                # In-group float compare + select (LeakyReLU + nonlinear branch)
                out1 = jt.ternary(a > b, jt.sigmoid(a) + 0.25, jt.tanh(b) - 0.5)
                out1.sync()
                # External bool mask + select
                out2 = jt.ternary(m, a * 2.0 + b, -a + 0.5)
                out2.sync()
            after = _ascendc_fused_count()
            return (_sync_np(out1), _sync_np(out2)), after - before

    ref, _ = run_selects(0)
    got, delta = run_selects(1)
    assert delta >= 2, f"expected >=2 AscendC compare/select launches, got {delta}"
    for r, g in zip(ref, got):
        np.testing.assert_allclose(g, r, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(32, 137), (64, 512), (16, 10000)])
def test_ascendc_trailing_reduce_with_prologue(dtype, shape):
    rng = np.random.default_rng(303 + shape[1])
    x_np = rng.uniform(-2.0, 2.0, shape).astype(np.float32)
    m_np = rng.uniform(-0.5, 0.5, (shape[0], 1)).astype(np.float32)
    rtol, atol = _tols(dtype)

    def run_reduces(use_fusion):
        with _AscendcScope(use_fusion), jt.no_grad(), forbid_backend_fallbacks():
            x = jt.array(x_np).cast(dtype)
            m = jt.array(m_np).cast(dtype)
            jt.sync([x, m])
            before = _ascendc_fused_count()
            for _ in range(5 if use_fusion else 1):
                # 1. RMS-style sum-of-squares mean
                r_mean = (x * x).mean(-1)
                r_mean.sync()
                # 2. Softmax-style row-broadcast (x - m).exp().sum(-1)
                r_exp_sum = jt.exp(x - m).sum(-1)
                r_exp_sum.sync()
                # 3. Variance-style row-broadcast ((x - m) * (x - m)).mean(-1)
                d = x - m
                r_var = (d * d).mean(-1)
                r_var.sync()
                # 4. Max / Min over transformed input
                r_max = (x * 1.5 + 0.25).max(-1)
                r_max.sync()
                r_min = (x * 1.5 - 0.25).min(-1)
                r_min.sync()
            after = _ascendc_fused_count()
            return [_sync_np(v) for v in (r_mean, r_exp_sum, r_var, r_max, r_min)], after - before

    ref, _ = run_reduces(0)
    got, delta = run_reduces(1)
    assert delta >= 10, f"expected >=10 AscendC reduce launches across 5 patterns x 2 hot runs, got {delta}"
    for r, g in zip(ref, got):
        np.testing.assert_allclose(g, r, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_acl_fused_add_rms_norm_training_parity(dtype):
    rng = np.random.default_rng(404)
    shape = (8, 32, 256)
    x_np = rng.normal(0.0, 0.5, shape).astype(np.float32)
    r_np = rng.normal(0.0, 0.5, shape).astype(np.float32)
    w_np = rng.normal(1.0, 0.2, (256,)).astype(np.float32)
    dy_np = rng.normal(0.0, 0.5, shape).astype(np.float32)
    dr_np = rng.normal(0.0, 0.5, shape).astype(np.float32)
    eps = 1e-6
    rtol, atol = _tols(dtype)

    # Reference on CPU in FP32
    s_ref = x_np + r_np
    rstd_ref = 1.0 / np.sqrt(np.mean(s_ref * s_ref, axis=-1, keepdims=True) + eps)
    y_ref = s_ref * rstd_ref * w_np
    dw_ref = np.sum(dy_np * s_ref * rstd_ref, axis=(0, 1))
    ds_norm = (
        dy_np * w_np * rstd_ref
        - s_ref * (rstd_ref ** 3) * np.mean(dy_np * w_np * s_ref, axis=-1, keepdims=True)
    )
    dx_ref = ds_norm + dr_np

    with forbid_backend_fallbacks():
        x = jt.array(x_np).cast(dtype)
        res = jt.array(r_np).cast(dtype)
        w = jt.array(w_np).cast(dtype)
        dy = jt.array(dy_np).cast(dtype)
        dr = jt.array(dr_np).cast(dtype)
        y, x_out = jt.nn.fused_add_rms_norm(x, res, w, eps=eps)
        loss = (y.float32() * dy.float32() + x_out.float32() * dr.float32()).sum()
        dx, dres, dw = jt.grad(loss, [x, res, w])
        jt.sync([y, x_out, dx, dres, dw])

    np.testing.assert_allclose(_sync_np(y), y_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(_sync_np(x_out), s_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(_sync_np(dx), dx_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(_sync_np(dres), dx_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(_sync_np(dw), dw_ref, rtol=rtol * 3, atol=atol * 3)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_acl_fused_add_layer_norm_auto_and_explicit(dtype):
    from jittor.backends.acl.kernels.normalization import fused_add_layer_norm_acl

    rng = np.random.default_rng(505)
    shape = (8, 32, 256)
    a_np = rng.normal(0.0, 0.5, shape).astype(np.float32)
    b_np = rng.normal(0.0, 0.5, shape).astype(np.float32)
    w_np = rng.normal(1.0, 0.2, (256,)).astype(np.float32)
    beta_np = rng.normal(0.0, 0.2, (256,)).astype(np.float32)
    dy_np = rng.normal(0.0, 0.5, shape).astype(np.float32)
    ds_np = rng.normal(0.0, 0.5, shape).astype(np.float32)
    eps = 1e-5
    rtol, atol = _tols(dtype)

    # Exact FP32 reference
    s_ref = a_np + b_np
    mean_ref = np.mean(s_ref, axis=-1, keepdims=True)
    var_ref = np.mean((s_ref - mean_ref) ** 2, axis=-1, keepdims=True)
    rstd_ref = 1.0 / np.sqrt(var_ref + eps)
    xhat = (s_ref - mean_ref) * rstd_ref
    y_ref = xhat * w_np + beta_np
    dw_ref = np.sum(dy_np * xhat, axis=(0, 1))
    db_ref = np.sum(dy_np, axis=(0, 1))
    dxhat = dy_np * w_np
    dx_ln = rstd_ref * (
        dxhat - np.mean(dxhat, axis=-1, keepdims=True)
        - xhat * np.mean(dxhat * xhat, axis=-1, keepdims=True)
    )
    dx_ref = dx_ln + ds_np

    with forbid_backend_fallbacks():
        # 1. Explicit fused_add_layer_norm_acl (training)
        a = jt.array(a_np).cast(dtype)
        b = jt.array(b_np).cast(dtype)
        w = jt.array(w_np).cast(dtype)
        beta = jt.array(beta_np).cast(dtype)
        dy = jt.array(dy_np).cast(dtype)
        ds = jt.array(ds_np).cast(dtype)
        y, s_out = fused_add_layer_norm_acl(a, b, w, beta, eps=eps)
        loss = (y.float32() * dy.float32() + s_out.float32() * ds.float32()).sum()
        da, db_in, dw, dbeta = jt.grad(loss, [a, b, w, beta])
        jt.sync([y, s_out, da, db_in, dw, dbeta])

        # 2. Automatic Add+LayerNorm fusion in no_grad + training parity via jt.nn.layer_norm(a + b, ...)
        with jt.no_grad():
            a_inf = jt.array(a_np).cast(dtype)
            b_inf = jt.array(b_np).cast(dtype)
            w_inf = jt.array(w_np).cast(dtype)
            beta_inf = jt.array(beta_np).cast(dtype)
            s_inf = a_inf + b_inf
            y_inf = jt.nn.layer_norm(s_inf, (256,), w_inf, beta_inf, eps)
            jt.sync([y_inf, s_inf])
        np.testing.assert_allclose(_sync_np(y_inf), y_ref, rtol=rtol, atol=atol)
        np.testing.assert_allclose(_sync_np(s_inf), s_ref, rtol=rtol, atol=atol)

        a2 = jt.array(a_np).cast(dtype)
        b2 = jt.array(b_np).cast(dtype)
        w2 = jt.array(w_np).cast(dtype)
        beta2 = jt.array(beta_np).cast(dtype)
        s2 = a2 + b2
        y2 = jt.nn.layer_norm(s2, (256,), w2, beta2, eps)
        loss2 = (y2.float32() * dy.float32() + s2.float32() * ds.float32()).sum()
        da2, db2, dw2, dbeta2 = jt.grad(loss2, [a2, b2, w2, beta2])
        jt.sync([y2, s2, da2, db2, dw2, dbeta2])

    for got_y, got_s, got_da, got_db, got_dw, got_dbeta in [
        (y, s_out, da, db_in, dw, dbeta),
        (y2, s2, da2, db2, dw2, dbeta2),
    ]:
        np.testing.assert_allclose(_sync_np(got_y), y_ref, rtol=rtol, atol=atol)
        np.testing.assert_allclose(_sync_np(got_s), s_ref, rtol=rtol, atol=atol)
        np.testing.assert_allclose(_sync_np(got_da), dx_ref, rtol=rtol * 2, atol=atol * 2)
        np.testing.assert_allclose(_sync_np(got_db), dx_ref, rtol=rtol * 2, atol=atol * 2)
        np.testing.assert_allclose(_sync_np(got_dw), dw_ref, rtol=rtol * 4, atol=atol * 4)
        np.testing.assert_allclose(_sync_np(got_dbeta), db_ref, rtol=rtol * 4, atol=atol * 4)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_acl_scaled_masked_softmax_parity(dtype):
    from jittor.backends.acl.kernels.neural import scaled_masked_softmax_acl

    rng = np.random.default_rng(606)
    shape = (2, 4, 32, 32)
    x_np = rng.normal(0.0, 1.0, shape).astype(np.float32)
    mask_np = np.triu(np.ones((1, 1, 32, 32), dtype=np.bool_), k=1)
    mask_full = np.broadcast_to(mask_np, shape).copy()
    dy_np = rng.normal(0.0, 0.5, shape).astype(np.float32)
    scale = 1.0 / math.sqrt(64.0)
    rtol, atol = _tols(dtype)

    scaled = x_np * scale
    masked = np.where(mask_full, -1e9, scaled)
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    e = np.exp(shifted)
    y_ref = e / np.sum(e, axis=-1, keepdims=True)
    dot = np.sum(dy_np * y_ref, axis=-1, keepdims=True)
    dx_ref = y_ref * (dy_np - dot) * scale

    with forbid_backend_fallbacks():
        x = jt.array(x_np).cast(dtype)
        m = jt.array(mask_full)
        dy = jt.array(dy_np).cast(dtype)
        y = scaled_masked_softmax_acl(x, m, scale=scale, fixed_triu_mask=False)
        loss = (y.float32() * dy.float32()).sum()
        dx = jt.grad(loss, x)
        jt.sync([y, dx])

    np.testing.assert_allclose(_sync_np(y), y_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(_sync_np(dx), dx_ref, rtol=rtol * 2, atol=atol * 2)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_ascendc_const_inf_nan_ne_and_relu(dtype):
    rng = np.random.default_rng(707)
    a_np = rng.normal(0.0, 1.5, (64, 256)).astype(np.float32)
    b_np = rng.normal(0.0, 1.5, (64, 256)).astype(np.float32)
    # Inject equal entries and NaNs to verify IEEE != semantics in Compare+Select.
    a_np[0, :16] = b_np[0, :16]
    a_np[1, :8] = np.nan
    b_np[2, :8] = np.nan
    a_np[3, :8] = np.nan
    b_np[3, :8] = np.nan
    rtol, atol = _tols(dtype)

    def run_all(use_fusion):
        with _AscendcScope(use_fusion), jt.no_grad(), forbid_backend_fallbacks():
            a = jt.array(a_np).cast(dtype)
            b = jt.array(b_np).cast(dtype)
            jt.sync([a, b])
            before = _ascendc_fused_count()
            for _ in range(5 if use_fusion else 1):
                # 1. kConst(-inf / +inf) -> kCopy(broadcast_to) -> kTernary
                o_ninf = jt.ternary(a > 0.0, a + 1.0, float("-inf"))
                o_ninf.sync()
                o_pinf = jt.ternary(b > 0.0, float("inf"), b * 2.0)
                o_pinf.sync()
                # 2. kConst(nan) -> kCopy -> kTernary
                o_nan = jt.ternary(a > 0.5, a, float("nan"))
                o_nan.sync()
                # 3. ns_not_equal with NaN inputs (IEEE: NaN != x and NaN != NaN are True)
                o_ne = jt.ternary(a != b, jt.nn.relu(a) + 1.0, b - 2.0)
                o_ne.sync()
                # 4. Direct ns_relu fusion chain
                o_relu = jt.nn.relu(a * 1.5 - b) + jt.sigmoid(b)
                o_relu.sync()
            after = _ascendc_fused_count()
            return (
                _sync_np(o_ninf),
                _sync_np(o_pinf),
                _sync_np(o_nan),
                _sync_np(o_ne),
                _sync_np(o_relu),
            ), after - before

    ref, _ = run_all(0)
    got, delta = run_all(1)
    assert delta >= 5, f"expected >=5 AscendC fused launches, got {delta}"
    for r, g in zip(ref, got):
        np.testing.assert_array_equal(np.isnan(g), np.isnan(r))
        np.testing.assert_array_equal(np.isposinf(g), np.isposinf(r))
        np.testing.assert_array_equal(np.isneginf(g), np.isneginf(r))
        fin = np.isfinite(r)
        np.testing.assert_allclose(g[fin], r[fin], rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_ascendc_large_trailing_broadcast_rope_and_reduce(dtype):
    rng = np.random.default_rng(808)
    # 1. RoPE-style trailing broadcast with period = 256*128 = 32768 (> kMaxTile=8192)
    q_np = rng.normal(0.0, 1.0, (4, 4, 256, 128)).astype(np.float32)
    qr_np = rng.normal(0.0, 1.0, (4, 4, 256, 128)).astype(np.float32)
    cos_np = rng.uniform(-1.0, 1.0, (1, 1, 256, 128)).astype(np.float32)
    sin_np = rng.uniform(-1.0, 1.0, (1, 1, 256, 128)).astype(np.float32)
    # 2. Non-tile-multiple period = 150*128 = 19200 to stress wrap-around streaming
    w_np = rng.normal(0.0, 1.0, (2, 3, 150, 128)).astype(np.float32)
    scale_np = rng.uniform(0.5, 1.5, (1, 1, 150, 128)).astype(np.float32)
    # 3. Trailing reduction with large trailing broadcast (period = 4096)
    r_np = rng.normal(0.0, 0.5, (16, 4096)).astype(np.float32)
    rb_np = rng.uniform(-0.5, 0.5, (1, 4096)).astype(np.float32)
    rtol, atol = _tols(dtype)

    def run_all(use_fusion):
        with _AscendcScope(use_fusion), jt.no_grad(), forbid_backend_fallbacks():
            q = jt.array(q_np).cast(dtype)
            qr = jt.array(qr_np).cast(dtype)
            cos = jt.array(cos_np).cast(dtype)
            sin = jt.array(sin_np).cast(dtype)
            w = jt.array(w_np).cast(dtype)
            sc = jt.array(scale_np).cast(dtype)
            r = jt.array(r_np).cast(dtype)
            rb = jt.array(rb_np).cast(dtype)
            jt.sync([q, qr, cos, sin, w, sc, r, rb])
            before = _ascendc_fused_count()
            for _ in range(5 if use_fusion else 1):
                o1 = q * cos + qr * sin
                o1.sync()
                o2 = w * sc + jt.nn.relu(w)
                o2.sync()
                o3 = (r * rb + r).sum(-1)
                o3.sync()
            after = _ascendc_fused_count()
            return (_sync_np(o1), _sync_np(o2), _sync_np(o3)), after - before

    ref, _ = run_all(0)
    got, delta = run_all(1)
    assert delta >= 3, f"expected >=3 AscendC fused launches, got {delta}"
    for i, (r, g) in enumerate(zip(ref, got)):
        scale_tol = 4.0 if i == 2 else 1.0
        np.testing.assert_allclose(g, r, rtol=rtol * scale_tol, atol=atol * scale_tol)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_acl_rope_out_of_place_qk_parity(dtype):
    from jittor.backends.acl.kernels.ops.rope_op import RotaryPositionEmbeddingACL
    from jittor.backends.acl.kernels.ops._code import acl_code

    rng = np.random.default_rng(909)
    q_np = rng.normal(0.0, 1.0, (2, 16, 4, 64)).astype(np.float32)
    k_np = rng.normal(0.0, 1.0, (2, 16, 2, 64)).astype(np.float32)
    cos_np = rng.uniform(-1.0, 1.0, (2, 16, 1, 64)).astype(np.float32)
    sin_np = rng.uniform(-1.0, 1.0, (2, 16, 1, 64)).astype(np.float32)
    rtol, atol = _tols(dtype)

    with jt.no_grad(), forbid_backend_fallbacks():
        q = jt.array(q_np).cast(dtype)
        k = jt.array(k_np).cast(dtype)
        cos = jt.array(cos_np).cast(dtype)
        sin = jt.array(sin_np).cast(dtype)
        q_ref = RotaryPositionEmbeddingACL()(q, cos, sin)
        k_ref = RotaryPositionEmbeddingACL()(k, cos, sin)
        out_q = jt.empty(q.shape, q.dtype)
        out_k = jt.empty(k.shape, k.dtype)
        res = acl_code(
            "RotaryPositionEmbedding",
            [q, k, cos, sin],
            outputs=[out_q, out_k],
            attr_code='op.jt_name = "rotary_position_embedding";',
        )
        jt.sync([q_ref, k_ref, res[0], res[1]])
        # Inputs must remain unmodified (out-of-place).
        np.testing.assert_allclose(_sync_np(q), q_np, rtol=rtol, atol=atol)
        np.testing.assert_allclose(_sync_np(k), k_np, rtol=rtol, atol=atol)
        np.testing.assert_allclose(_sync_np(res[0]), _sync_np(q_ref), rtol=rtol, atol=atol)
        np.testing.assert_allclose(_sync_np(res[1]), _sync_np(k_ref), rtol=rtol, atol=atol)
