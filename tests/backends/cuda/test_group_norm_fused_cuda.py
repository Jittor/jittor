import numpy as np
import pytest
import jittor as jt
from jittor import nn
from jittor.backends.cuda.kernels.nn import group_norm_cuda as gn


def _skip_if_no_cuda():
    if not jt.has_cuda:
        pytest.skip("CUDA not available")


def _np_group_norm(x_f32, num_groups, w_f32=None, b_f32=None, eps=1e-5, act=""):
    x64 = x_f32.astype(np.float64)
    N, C = x64.shape[:2]
    rest = x64.shape[2:]
    g = x64.reshape(N, num_groups, -1)
    mean = g.mean(axis=-1, keepdims=True)
    var = ((g - mean) ** 2).mean(axis=-1, keepdims=True)
    y = ((g - mean) / np.sqrt(var + eps)).reshape(N, C, *rest)
    if w_f32 is not None:
        w = np.asarray(w_f32, dtype=np.float64)
        y = y * (w.reshape(1, C, *([1] * len(rest))) if w.ndim == 1 else w)
    if b_f32 is not None:
        b = np.asarray(b_f32, dtype=np.float64)
        y = y + (b.reshape(1, C, *([1] * len(rest))) if b.ndim == 1 else b)
    if act == "silu":
        y = y / (1.0 + np.exp(-y))
    return y.astype(np.float32)


def test_nchw_single_pass_plan_selection_and_p0_64bit_row_counter():
    # Register-cached 512-thread schedule (op_groupnorm_fp16 [16,256,64,64] G=32)
    plan, _, _ = gn._nchw_single_pass_plan(16 * 32, 8 * 4096, 8)
    assert plan is not None
    fused_threads, vec_items, vec_per_thread, use_reg_cache, _, _ = plan
    assert fused_threads == 512 and vec_per_thread == 8 and use_reg_cache is True

    # Two-pass L1/L2 schedule (SD UNet [2,320,64,64] G=32, vec_per_thread=10 > 8)
    plan_l2, _, _ = gn._nchw_single_pass_plan(2 * 32, 10 * 4096, 8)
    assert plan_l2 is not None and plan_l2[0] == 512 and plan_l2[3] is False

    # Multi-segment fallback (few rows, giant group)
    plan_ms, segs, _ = gn._nchw_single_pass_plan(2, 128 * 128, 4)
    assert plan_ms is None and segs > 1

    # P0-1 / P2-1 regression: rows > INT_MAX with 64 threads must emit 64-bit loop,
    # unconditional inter-iteration __syncthreads() predicate, and 64-bit modulo c_base.
    rows_gt = 65537 * 32768
    assert rows_gt > (1 << 31) - 1
    plan_gt, _, _ = gn._nchw_single_pass_plan(rows_gt, 34, 1)
    assert plan_gt is not None and plan_gt[0] == 64
    _, src_gt = gn._build_nchw_fused_fwd(
        65537, 32768, 34, 32768, 1e-5, 1, "", "float16", None, None, False, plan_gt,
    )
    assert "for (long long row = (long long)blockIdx.x;" in src_gt
    assert f"row < {rows_gt}LL" in src_gt
    assert f"if (row + (long long)gridDim.x < {rows_gt}LL) __syncthreads();" in src_gt
    assert "const int c_base = (int)(row % 32768LL) * 1;" in src_gt


@pytest.mark.parametrize(
    "shape,groups,dtype,affine,silu",
    [
        ((2, 16, 4, 4), 4, "float32", "both", False),      # 32-thread reg-cache
        ((2, 16, 4, 8), 4, "float16", "both", True),       # 32-thread fp16 + silu
        ((4, 32, 8, 8), 8, "bfloat16", "both", False),     # 64-thread bf16
        ((8, 64, 32, 32), 8, "float32", "both", False),    # 512-thread fp32 reg-cache
        ((8, 64, 32, 32), 8, "bfloat16", "both", True),    # 512-thread bf16 reg-cache + silu
        ((16, 256, 64, 64), 32, "float16", "both", False), # op_groupnorm_fp16 exact shape
        ((2, 320, 64, 64), 32, "float16", "both", True),   # L1/L2 two-pass + silu
        ((4, 16, 7, 7), 4, "float32", "both", False),      # scalar (vector=1)
        ((4, 16, 7, 7), 4, "float16", "none", False),      # optional affine=None
        ((4, 16, 8, 8), 4, "bfloat16", "w_only", False),   # weight only
        ((4, 16, 8, 8), 4, "float16", "b_only", True),     # bias only + silu
        ((2, 1, 128, 128), 1, "float32", "both", False),   # multi-segment fallback
    ],
)
def test_group_norm_fused_infer_parity(shape, groups, dtype, affine, silu):
    _skip_if_no_cuda()
    rng = np.random.default_rng(17 + shape[1] + groups)
    x_np = rng.standard_normal(shape).astype(np.float32)
    C = shape[1]
    w_np = rng.uniform(0.5, 1.5, size=(C,)).astype(np.float32)
    b_np = rng.uniform(-0.5, 0.5, size=(C,)).astype(np.float32)

    with jt.flag_scope(use_cuda=1), jt.no_grad():
        x = jt.array(x_np).cast(dtype)
        w = jt.array(w_np).cast(dtype) if affine in ("both", "w_only") else None
        b = jt.array(b_np).cast(dtype) if affine in ("both", "b_only") else None
        x_ref = np.asarray(x.float32().numpy())
        w_ref = np.asarray(w.float32().numpy()) if w is not None else None
        b_ref = np.asarray(b.float32().numpy()) if b is not None else None

        y = nn.group_norm(x, groups, w, b, 1e-5)
        if silu:
            y = nn.silu(y)
        ref = _np_group_norm(x_ref, groups, w_ref, b_ref, 1e-5, act="silu" if silu else "")
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)
        np.testing.assert_allclose(np.asarray(y.float32().numpy()), ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "shape,groups,dtype,expect_kind,silu",
    [
        # P1-3: explicitly exercise 512-thread reg-cache, 512-thread two-pass, and multi-segment training + bwd
        ((16, 1, 64, 64), 1, "float32", "reg512", True),
        ((16, 1, 128, 128), 1, "float32", "twopass512", True),
        ((2, 1, 128, 128), 1, "float32", "multiseg", True),
        ((4, 32, 16, 16), 8, "bfloat16", "reg256", True),
        ((4, 16, 7, 7), 4, "float32", "scalar", False),
    ],
)
def test_group_norm_fused_training_all_schedules_and_grads(shape, groups, dtype, expect_kind, silu):
    _skip_if_no_cuda()
    N, C = shape[:2]
    spatial = int(np.prod(shape[2:]))
    vec = 8 if (dtype in ("float16", "bfloat16") and spatial % 8 == 0) else (4 if (dtype == "float32" and spatial % 4 == 0) else 1)
    plan, _, _ = gn._nchw_single_pass_plan(N * groups, (C // groups) * spatial, vec)
    if expect_kind == "reg512":
        assert plan is not None and plan[0] == 512 and plan[3] is True
    elif expect_kind == "twopass512":
        assert plan is not None and plan[0] == 512 and plan[3] is False
    elif expect_kind == "multiseg":
        assert plan is None
    elif expect_kind == "reg256":
        assert plan is not None and plan[0] in (128, 256) and plan[3] is True
    elif expect_kind == "scalar":
        assert plan is not None and vec == 1

    rng = np.random.default_rng(101 + spatial)
    x_np = rng.standard_normal(shape).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, size=(C,)).astype(np.float32)
    b_np = rng.uniform(-0.5, 0.5, size=(C,)).astype(np.float32)
    dy_np = rng.standard_normal(shape).astype(np.float32)

    with jt.flag_scope(use_cuda=1):
        x = jt.array(x_np).cast(dtype).start_grad()
        w = jt.array(w_np).cast(dtype).start_grad()
        b = jt.array(b_np).cast(dtype).start_grad()
        dy = jt.array(dy_np).cast(dtype)

        y = nn.group_norm(x, groups, w, b, 1e-5)
        if silu:
            y = nn.silu(y)
        loss = (y.float32() * dy.float32()).sum()
        gx, gw, gb = jt.grad(loss, [x, w, b])

        # Reference via pure FP32 generic math
        x_r = jt.array(np.asarray(x.float32().numpy())).start_grad()
        w_r = jt.array(np.asarray(w.float32().numpy())).start_grad()
        b_r = jt.array(np.asarray(b.float32().numpy())).start_grad()
        dy_r = jt.array(np.asarray(dy.float32().numpy()))
        xr_g = x_r.reshape(N, groups, -1)
        mr = xr_g.mean(dim=-1, keepdims=True)
        vr = ((xr_g - mr) ** 2).mean(dim=-1, keepdims=True)
        yr = ((xr_g - mr) * jt.rsqrt(vr + 1e-5)).reshape(shape)
        yr = yr * w_r.reshape(1, C, 1, 1) + b_r.reshape(1, C, 1, 1)
        if silu:
            yr = yr * jt.sigmoid(yr)
        gx_r, gw_r, gb_r = jt.grad((yr * dy_r).sum(), [x_r, w_r, b_r])

        rtol, atol = (2e-4, 2e-4) if dtype == "float32" else (3e-2, 5e-2)
        np.testing.assert_allclose(np.asarray(y.float32().numpy()), np.asarray(yr.numpy()), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(gx.float32().numpy()), np.asarray(gx_r.numpy()), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(gw.float32().numpy()), np.asarray(gw_r.numpy()), rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(gb.float32().numpy()), np.asarray(gb_r.numpy()), rtol=rtol, atol=atol)


def test_p1_large_constant_offset_plus_small_ulp_variance_and_bias_and_p2_large_weight():
    """P1-1 + P2-2: exact variance near 100000.0 +- 1 ULP, no bias cancellation, no r*w overflow."""
    _skip_if_no_cuda()
    a = np.float32(100000.0)
    u = np.float32(2.0 ** -7)
    row = np.array([a] * 2048 + [a + u] * 1024 + [a - u] * 1024, dtype=np.float32)
    x_np = np.tile(row, (32, 1)).reshape(32, 1, 64, 64)
    w_np = np.array([1.0], dtype=np.float32)
    b_np = np.array([0.01], dtype=np.float32)
    ref = _np_group_norm(x_np, 1, w_np, b_np, eps=1e-5)

    with jt.flag_scope(use_cuda=1):
        # Inference parity
        with jt.no_grad():
            y_inf = nn.group_norm(jt.array(x_np), 1, jt.array(w_np), jt.array(b_np), 1e-5)
            np.testing.assert_allclose(np.asarray(y_inf.numpy()), ref, rtol=1e-4, atol=1e-4)

        # Training + grad parity
        x = jt.array(x_np).start_grad()
        w = jt.array(w_np).start_grad()
        b = jt.array(b_np).start_grad()
        y_tr = nn.group_norm(x, 1, w, b, 1e-5)
        np.testing.assert_allclose(np.asarray(y_tr.numpy()), ref, rtol=1e-4, atol=1e-4)
        dy = jt.array(np.linspace(-1.0, 1.0, x_np.size, dtype=np.float32).reshape(x_np.shape))
        gx, gw, gb = jt.grad((y_tr * dy).sum(), [x, w, b])
        assert np.all(np.isfinite(gx.numpy()))
        assert np.all(np.isfinite(gw.numpy()))
        assert np.all(np.isfinite(gb.numpy()))

        # Constant input + huge finite weight w=2e36 (P2-2: must yield finite bias, not 0*inf=NaN)
        with jt.no_grad():
            xc = jt.full((4, 8, 8, 8), 100000.0, dtype="float32")
            wc = jt.full((8,), 2e36, dtype="float32")
            bc = jt.full((8,), 0.01, dtype="float32")
            yc = nn.group_norm(xc, 4, wc, bc, 1e-5)
            np.testing.assert_allclose(np.asarray(yc.numpy()), np.full((4, 8, 8, 8), 0.01, dtype=np.float32), rtol=1e-6, atol=1e-6)


def test_p1_2_deferred_silu_fusion_rejects_rebound_operands():
    """P1-2: mutating weight via assign() before lazy silu(y) must not corrupt y or crash."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        x = jt.array(np.linspace(-1.0, 1.0, 2 * 16 * 8 * 8, dtype=np.float32).reshape(2, 16, 8, 8))
        w = jt.array(np.ones(16, dtype=np.float32))
        b = jt.array(np.zeros(16, dtype=np.float32))
        ref_y = nn.group_norm(x, 4, w, b, 1e-5).sync()
        ref_z = nn.silu(ref_y).sync()

        # Now test lazy y followed by in-place mutation of w before silu(y)
        w2 = jt.array(np.ones(16, dtype=np.float32))
        b2 = jt.array(np.zeros(16, dtype=np.float32))
        y = nn.group_norm(x, 4, w2, b2, 1e-5)
        w2.assign(jt.full((16,), 5.0, dtype="float32"))
        z = nn.silu(y)
        np.testing.assert_allclose(np.asarray(z.numpy()), np.asarray(ref_z.numpy()), rtol=1e-4, atol=1e-4)


def test_p2_1_64thread_grid_stride_scalar_affine_and_misaligned_pointer():
    """P2-1: 64-thread reduction + rows > 65535 grid-stride sync + scalar affine + misaligned ptr."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        # (65537, 2, 17) G=1 -> group_size=34, vec=1 -> 64 threads, rows=65537 > 65535
        plan64, _, _ = gn._nchw_single_pass_plan(65537, 34, 1)
        assert plan64 is not None and plan64[0] == 64
        rng = np.random.default_rng(777)
        x_np = rng.standard_normal((65537, 2, 17)).astype(np.float32)
        w_np = np.array([1.25, -0.75], dtype=np.float32)
        b_np = np.array([0.1, -0.2], dtype=np.float32)
        y = nn.group_norm(jt.array(x_np), 1, jt.array(w_np), jt.array(b_np), 1e-5)
        ref = _np_group_norm(x_np, 1, w_np, b_np, 1e-5)
        np.testing.assert_allclose(np.asarray(y.numpy()), ref, rtol=1e-4, atol=1e-4)

        # Non-default scalar weight/bias via _group_norm_cuda directly
        xs_np = rng.standard_normal((4, 8, 8, 8)).astype(np.float32)
        ys = gn._group_norm_cuda(jt.array(xs_np), 4, 1.25, -0.125, 1e-5)
        refs = _np_group_norm(xs_np, 4, 1.25, -0.125, 1e-5)
        np.testing.assert_allclose(np.asarray(ys.numpy()), refs, rtol=1e-4, atol=1e-4)

        # Verified 16B-misaligned contiguous view (offset by 1 float32 = 4 bytes)
        xm_np = rng.standard_normal((4, 16, 8, 8)).astype(np.float32)
        base = jt.array(np.pad(xm_np.ravel(), (1, 0))).sync()
        xm = base._strided_view(xm_np.shape, (16 * 64, 64, 8, 1), 1).sync()
        assert xm._storage_address % 16 == 4
        ym = nn.group_norm(xm, 4, None, None, 1e-5)
        np.testing.assert_allclose(np.asarray(ym.numpy()), _np_group_norm(xm_np, 4, None, None, 1e-5), rtol=1e-4, atol=1e-4)


def _np_group_norm_bwd(x_f32, dy_f32, num_groups, w_f32, b_f32, eps=1e-5, act=""):
    x64 = x_f32.astype(np.float64)
    dy64 = dy_f32.astype(np.float64)
    N, C = x64.shape[:2]
    rest = x64.shape[2:]
    S = int(np.prod(rest)) if rest else 1
    cpg = C // num_groups
    G = num_groups
    M = cpg * S
    xg = x64.reshape(N, G, M)
    ref = xg[:, :, :1]
    sh = xg - ref
    m_off = sh.mean(axis=-1, keepdims=True)
    dx0 = sh - m_off
    var = (dx0 ** 2).mean(axis=-1, keepdims=True)
    r = 1.0 / np.sqrt(var + eps)
    xhat = (dx0 * r).reshape(N, C, S)
    w = np.asarray(w_f32, dtype=np.float64).reshape(1, C, 1)
    b = np.asarray(b_f32, dtype=np.float64).reshape(1, C, 1)
    z = xhat * w + b
    dy_c = dy64.reshape(N, C, S)
    if act == "silu":
        sig = 1.0 / (1.0 + np.exp(-z))
        dpre = dy_c * sig * (1.0 + z * (1.0 - sig))
    else:
        dpre = dy_c
    gw = (dpre * xhat).sum(axis=(0, 2))
    gb = dpre.sum(axis=(0, 2))
    dxhat = (dpre * w).reshape(N, G, M)
    xhat_g = xhat.reshape(N, G, M)
    c1 = dxhat.mean(axis=-1, keepdims=True)
    c2 = (dxhat * xhat_g).mean(axis=-1, keepdims=True)
    gx = (r * (dxhat - c1 - xhat_g * c2)).reshape(x_f32.shape)
    return gx.astype(np.float32), gw.astype(np.float32), gb.astype(np.float32)


@pytest.mark.parametrize("shape,act", [
    ((1, 1, 1, 4), ""),
    ((1, 1, 1, 4), "silu"),
    ((1, 1, 1, 2), ""),
    ((4, 2, 1, 4), ""),
])
def test_p1_1_asymmetric_half_ulp_backward_parity(shape, act):
    """P1-1: saved m_off + backward row ref preserves sub-ULP mean precision in gradients."""
    _skip_if_no_cuda()
    a = np.float32(100000.0)
    u = np.float32(2.0 ** -7)
    n = int(np.prod(shape))
    vals = np.array([a if i % 2 == 0 else (a + u) for i in range(n)], dtype=np.float32)
    x_np = vals.reshape(shape)
    C = shape[1]
    w_np = np.ones((C,), dtype=np.float32)
    b_np = np.zeros((C,), dtype=np.float32)

    with jt.flag_scope(use_cuda=1):
        # Case A: uniform dy = 1 (loss = y.sum()) -> exact gw = 0 and gx = 0 when act == ""
        dy_ones = np.ones_like(x_np)
        gx_r1, gw_r1, gb_r1 = _np_group_norm_bwd(x_np, dy_ones, 1, w_np, b_np, 1e-5, act=act)
        x = jt.array(x_np).start_grad()
        w = jt.array(w_np).start_grad()
        b = jt.array(b_np).start_grad()
        y = nn.group_norm(x, 1, w, b, 1e-5)
        if act == "silu":
            y = nn.silu(y)
        gx, gw, gb = jt.grad(y.sum(), [x, w, b])
        np.testing.assert_allclose(np.asarray(gx.numpy()), gx_r1, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(gw.numpy()), gw_r1, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(gb.numpy()), gb_r1, rtol=1e-4, atol=1e-4)

        # Case B: asymmetric non-uniform dy
        dy_np = np.linspace(-0.75, 1.25, n, dtype=np.float32).reshape(shape)
        gx_r2, gw_r2, gb_r2 = _np_group_norm_bwd(x_np, dy_np, 1, w_np, b_np, 1e-5, act=act)
        x2 = jt.array(x_np).start_grad()
        w2 = jt.array(w_np).start_grad()
        b2 = jt.array(b_np).start_grad()
        y2 = nn.group_norm(x2, 1, w2, b2, 1e-5)
        if act == "silu":
            y2 = nn.silu(y2)
        gx2, gw2, gb2 = jt.grad((y2 * jt.array(dy_np)).sum(), [x2, w2, b2])
        np.testing.assert_allclose(np.asarray(gx2.numpy()), gx_r2, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(gw2.numpy()), gw_r2, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(gb2.numpy()), gb_r2, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape,dtype", [
    ((32, 1, 256, 256), "float32"),   # 512-thread FP32 two-pass (exact Astra counterexample)
    ((8, 1, 16, 16), "float32"),      # FP32 reg-cache
    ((4, 8, 8, 8), "float16"),        # FP16 reg-cache
    ((4, 8, 8, 8), "bfloat16"),       # BF16 reg-cache
    ((4, 1, 7, 7), "float32"),        # Scalar reg-cache
])
def test_p1_2_first_element_outlier_welford_stability(shape, dtype):
    """P1-2: first-element outlier must not cause variance cancellation or permutation drift."""
    _skip_if_no_cuda()
    x0_np = np.zeros(shape, dtype=np.float32)
    x0_np.reshape(shape[0], -1)[:, 0] = 4.7
    x4_np = np.zeros(shape, dtype=np.float32)
    x4_np.reshape(shape[0], -1)[:, 4] = 4.7
    C = shape[1]
    w_np = np.ones((C,), dtype=np.float32)
    b_np = np.zeros((C,), dtype=np.float32)

    with jt.flag_scope(use_cuda=1), jt.no_grad():
        x0 = jt.array(x0_np).cast(dtype)
        x4 = jt.array(x4_np).cast(dtype)
        w = jt.array(w_np).cast(dtype)
        b = jt.array(b_np).cast(dtype)
        y0 = np.asarray(nn.group_norm(x0, 1, w, b, 1e-5).float32().numpy())
        y4 = np.asarray(nn.group_norm(x4, 1, w, b, 1e-5).float32().numpy())
        ref0 = _np_group_norm(np.asarray(x0.float32().numpy()), 1, w_np, b_np, 1e-5)
        ref4 = _np_group_norm(np.asarray(x4.float32().numpy()), 1, w_np, b_np, 1e-5)
        rtol = 1e-4 if dtype == "float32" else (1e-2 if dtype == "float16" else 3e-2)
        atol = 1e-4 if dtype == "float32" else (1e-2 if dtype == "float16" else 3e-2)
        np.testing.assert_allclose(y0, ref0, rtol=rtol, atol=atol)
        np.testing.assert_allclose(y4, ref4, rtol=rtol, atol=atol)
        # Permutation invariance on the outlier peak value
        np.testing.assert_allclose(y0.max(), y4.max(), rtol=rtol, atol=atol)

    # Training + backward gradient parity for outlier at index 0, index 4, and midpoint
    if dtype == "float32":
        with jt.flag_scope(use_cuda=1):
            dy_ones = np.ones(shape, dtype=np.float32)
            for pos in (0, 4, int(np.prod(shape[1:])) // 2):
                xp_np = np.zeros(shape, dtype=np.float32)
                xp_np.reshape(shape[0], -1)[:, pos] = 4.7
                gx_ref, gw_ref, gb_ref = _np_group_norm_bwd(xp_np, dy_ones, 1, w_np, b_np, 1e-5)
                xt = jt.array(xp_np).start_grad()
                wt = jt.array(w_np).start_grad()
                bt = jt.array(b_np).start_grad()
                yt = nn.group_norm(xt, 1, wt, bt, 1e-5)
                gx, gw, gb = jt.grad(yt.sum(), [xt, wt, bt])
                np.testing.assert_allclose(np.asarray(gx.numpy()), gx_ref, rtol=1e-3, atol=1e-3)
                np.testing.assert_allclose(np.asarray(gw.numpy()), gw_ref, rtol=2e-2, atol=2e-2)
                np.testing.assert_allclose(np.asarray(gb.numpy()), gb_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("shape,dtype", [
    ((32, 16384), "float32"),         # spatial=1 scalar two-pass flat apply (plan[5] is False)
    ((32, 4096, 16), "float16"),      # plane_v=2 < 512 vec8 two-pass flat apply (plan[3] is False)
    ((32, 2048, 8), "float32"),       # plane_v=2 < 512 vec4 two-pass flat apply (plan[3] is False)
])
def test_p2_2_narrow_spatial_plane_two_pass(shape, dtype):
    """P2-2: narrow spatial planes in two-pass schedule use flattened full-block apply."""
    _skip_if_no_cuda()
    spatial = int(np.prod(shape[2:])) if len(shape) > 2 else 1
    vec = 8 if (dtype in ("float16", "bfloat16") and spatial % 8 == 0) else (4 if (dtype == "float32" and spatial % 4 == 0) else 1)
    plan, _, _ = gn._nchw_single_pass_plan(shape[0], shape[1] * spatial, vec)
    assert plan is not None
    if vec == 1:
        assert plan[5] is False, f"Expected scalar two-pass for {shape}, got {plan}"
    else:
        assert plan[3] is False, f"Expected vec two-pass for {shape}, got {plan}"
    rng = np.random.default_rng(2026)
    x_np = rng.standard_normal(shape).astype(np.float32)
    C = shape[1]
    w_np = rng.uniform(0.5, 1.5, size=(C,)).astype(np.float32)
    b_np = rng.uniform(-0.5, 0.5, size=(C,)).astype(np.float32)

    with jt.flag_scope(use_cuda=1):
        x = jt.array(x_np).cast(dtype)
        w = jt.array(w_np).cast(dtype)
        b = jt.array(b_np).cast(dtype)
        x_ref = np.asarray(x.float32().numpy())
        w_ref = np.asarray(w.float32().numpy())
        b_ref = np.asarray(b.float32().numpy())
        ref = _np_group_norm(x_ref, 1, w_ref, b_ref, 1e-5)

        with jt.no_grad():
            y_inf = nn.group_norm(x, 1, w, b, 1e-5)
            rtol = 1e-4 if dtype == "float32" else 1e-2
            atol = 1e-4 if dtype == "float32" else 1e-2
            np.testing.assert_allclose(np.asarray(y_inf.float32().numpy()), ref, rtol=rtol, atol=atol)

        xt = x.detach().start_grad()
        wt = w.detach().start_grad()
        bt = b.detach().start_grad()
        yt = nn.group_norm(xt, 1, wt, bt, 1e-5)
        dy_np = rng.standard_normal(shape).astype(np.float32)
        dy = jt.array(dy_np).cast(dtype)
        gx, gw, gb = jt.grad((yt * dy).sum(), [xt, wt, bt])
        gx_r, gw_r, gb_r = _np_group_norm_bwd(x_ref, np.asarray(dy.float32().numpy()), 1, w_ref, b_ref, 1e-5)
        rtol_g = 2e-4 if dtype == "float32" else 3e-2
        atol_g = 2e-4 if dtype == "float32" else 3e-2
        np.testing.assert_allclose(np.asarray(gx.float32().numpy()), gx_r, rtol=rtol_g, atol=atol_g)
        np.testing.assert_allclose(np.asarray(gw.float32().numpy()), gw_r, rtol=rtol_g, atol=atol_g)
        np.testing.assert_allclose(np.asarray(gb.float32().numpy()), gb_r, rtol=rtol_g, atol=atol_g)


@pytest.mark.parametrize("shape,val", [
    ((32, 2, 128, 256), 1.001953125),  # Exact Astra repeated-sparse-channel two-pass reproducer
    ((32, 2, 128, 256), 4.7),          # Repeated sparse channels with 4.7
    ((8, 2, 16, 16), 1.001953125),     # Repeated sparse channels in reg-cache path
    ((4, 2, 7, 7), 1.001953125),       # Repeated sparse channels in scalar path
])
def test_p1_1_repeated_sparse_channels_recentering_parity(shape, val):
    """P1-1: conditional recentering recovers exact fwd+bwd even when median3 samples hit outliers."""
    _skip_if_no_cuda()
    C = shape[1]
    w_np = np.ones((C,), dtype=np.float32)
    b_np = np.zeros((C,), dtype=np.float32)
    dy_ones = np.ones(shape, dtype=np.float32)

    with jt.flag_scope(use_cuda=1):
        for spatial_pos in (0, 4):
            x_np = np.zeros(shape, dtype=np.float32)
            x_np.reshape(shape[0], C, -1)[:, :, spatial_pos] = val
            y_ref = _np_group_norm(x_np, 1, w_np, b_np, 1e-5)
            gx_ref, gw_ref, gb_ref = _np_group_norm_bwd(x_np, dy_ones, 1, w_np, b_np, 1e-5)

            xt = jt.array(x_np).start_grad()
            wt = jt.array(w_np).start_grad()
            bt = jt.array(b_np).start_grad()
            yt = nn.group_norm(xt, 1, wt, bt, 1e-5)
            np.testing.assert_allclose(np.asarray(yt.numpy()), y_ref, rtol=1e-4, atol=1e-4)
            gx, gw, gb = jt.grad(yt.sum(), [xt, wt, bt])
            np.testing.assert_allclose(np.asarray(gx.numpy()), gx_ref, rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(np.asarray(gw.numpy()), gw_ref, rtol=2e-2, atol=2e-2)
            np.testing.assert_allclose(np.asarray(gb.numpy()), gb_ref, rtol=1e-3, atol=1e-3)
