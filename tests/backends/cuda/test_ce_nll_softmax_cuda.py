import textwrap
import numpy as np
import pytest
import jittor as jt
from jittor import nn
from _helpers.child_process import run_child_script


def _skip_if_no_cuda():
    if not jt.has_cuda:
        pytest.skip("CUDA not available")


def _assert_fast_ce(loss):
    producer = loss
    if producer._producer_name() == "reshape":
        producer = producer._input(0)
    assert producer._producer_name() == "fast_cross_entropy", producer._producer_name()


def _assert_fast_nll(loss):
    producer = loss
    if producer._producer_name() == "reshape":
        producer = producer._input(0)
    assert producer._producer_name() == "fast_nll_loss", producer._producer_name()


def _np_ce_ref(x_f32, t_i64, w_f32=None, ignore_index=None, reduction="mean"):
    x64 = x_f32.astype(np.float64)
    N, C = x64.shape
    losses = np.zeros(N, dtype=np.float64)
    weights = np.zeros(N, dtype=np.float64)
    for r in range(N):
        ti = int(t_i64[r])
        if ignore_index is not None and ti == ignore_index:
            continue
        w = float(w_f32[ti]) if w_f32 is not None else 1.0
        weights[r] = w
        if w == 0.0:
            losses[r] = 0.0
            continue
        row = x64[r]
        if np.any(np.isnan(row)) or np.any(row == np.inf) or np.all(row == -np.inf):
            losses[r] = np.nan
            continue
        m = np.max(row)
        lse = m + np.log(np.sum(np.exp(row - m)))
        losses[r] = (lse - row[ti]) * w
    if reduction == "none":
        return losses.astype(np.float32)
    if reduction == "sum":
        return np.float32(np.sum(losses))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.float32(np.divide(np.sum(losses), np.sum(weights)))


def _np_ce_grad_ref(x_f32, t_i64, w_f32=None, ignore_index=None, reduction="mean", dy_none=None):
    x64 = x_f32.astype(np.float64)
    N, C = x64.shape
    mx = np.max(x64, axis=-1, keepdims=True)
    ex = np.exp(x64 - mx)
    probs = ex / np.sum(ex, axis=-1, keepdims=True)
    row_w = np.zeros(N, dtype=np.float64)
    for r in range(N):
        ti = int(t_i64[r])
        if ignore_index is not None and ti == ignore_index:
            continue
        row_w[r] = float(w_f32[ti]) if w_f32 is not None else 1.0
    if reduction == "none":
        scale = dy_none.astype(np.float64) * row_w
    elif reduction == "sum":
        scale = row_w
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.divide(row_w, np.sum(row_w))
    gref = np.zeros_like(probs)
    for r in range(N):
        ti = int(t_i64[r])
        if ignore_index is not None and ti == ignore_index:
            continue
        if row_w[r] == 0.0:
            continue
        row_g = probs[r].copy()
        row_g[ti] -= 1.0
        gref[r] = row_g * scale[r]
    return gref.astype(np.float32)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize(
    "shape",
    [
        (3, 64), (4, 512), (4, 516), (16, 1000), (16, 1024), (16, 1032),
        (8, 4096), (8, 4100), (8, 8192), (8, 8200), (8, 12000), (16, 515),
    ],
)
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_fwd_bwd_reg_and_streaming(dtype, shape, reduction):
    _skip_if_no_cuda()
    N, C = shape
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(1000 + C + N)
        x_np = rng.uniform(-3.0, 3.0, size=(N, C)).astype(np.float32)
        t_np = rng.integers(0, C, size=(N,), dtype=np.int64)
        t_np[0] = -100
        x = jt.array(x_np).cast(dtype)
        x.requires_grad = True
        t = jt.array(t_np, dtype="int64")
        assert t.dtype == "int64"
        x_ref = np.asarray(x.float32().numpy())

        loss = nn.cross_entropy_loss(x, t, ignore_index=-100, reduction=reduction)
        _assert_fast_ce(loss)
        ref = _np_ce_ref(x_ref, t_np, ignore_index=-100, reduction=reduction)
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)
        np.testing.assert_allclose(np.asarray(loss.float32().numpy()), ref, rtol=rtol, atol=atol)

        if reduction == "none":
            dy_np = rng.uniform(0.2, 1.8, size=(N,)).astype(np.float32)
            dy = jt.array(dy_np).cast(dtype)
            dy_ref = np.asarray(dy.float32().numpy())
            gx = jt.grad((loss * dy).sum(), x)
            gref = _np_ce_grad_ref(x_ref, t_np, ignore_index=-100, reduction="none", dy_none=dy_ref)
        else:
            gx = jt.grad(loss, x)
            gref = _np_ce_grad_ref(x_ref, t_np, ignore_index=-100, reduction=reduction)
        g_rtol, g_atol = (1e-4, 1e-5) if dtype == "float32" else (2e-2, 2e-3)
        np.testing.assert_allclose(np.asarray(gx.float32().numpy()), gref, rtol=g_rtol, atol=g_atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("t_dtype", ["int32", "int64"])
def test_cross_entropy_weighted_and_misaligned(dtype, reduction, t_dtype):
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(7070)
        N, C = 16, 1024
        x_np = rng.uniform(-2.5, 2.5, size=(N, C)).astype(np.float32)
        t_np = rng.integers(0, C, size=(N,), dtype=np.int64)
        t_np[0] = -100
        w_np = rng.uniform(0.2, 2.0, size=(C,)).astype(np.float32)
        w_np[t_np[1]] = 0.0

        base = jt.array(np.pad(x_np.ravel(), (1, 0))).cast(dtype).sync()
        x = base._strided_view((N, C), (C, 1), 1).detach().start_grad()
        t = jt.array(t_np, dtype=t_dtype)
        w = jt.array(w_np).cast(dtype).stop_grad()
        assert not w.requires_grad
        x_ref = np.asarray(x.float32().numpy())
        w_ref = np.asarray(w.float32().numpy())

        loss = nn.cross_entropy_loss(x, t, weight=w, ignore_index=-100, reduction=reduction)
        _assert_fast_ce(loss)
        ref = _np_ce_ref(x_ref, t_np, w_f32=w_ref, ignore_index=-100, reduction=reduction)
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)
        np.testing.assert_allclose(np.asarray(loss.float32().numpy()), ref, rtol=rtol, atol=atol)

        if reduction != "none":
            gx = jt.grad(loss, x)
            gref = _np_ce_grad_ref(x_ref, t_np, w_f32=w_ref, ignore_index=-100, reduction=reduction)
            g_rtol, g_atol = (1e-4, 1e-5) if dtype == "float32" else (2e-2, 2e-3)
            np.testing.assert_allclose(np.asarray(gx.float32().numpy()), gref, rtol=g_rtol, atol=g_atol)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_cross_entropy_nan_inf_and_exceptional_rows(dtype):
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1):
        for C in (128, 4096):
            x_np = np.zeros((6, C), dtype=np.float32)
            x_np[1, C // 2] = np.nan
            x_np[2, 7] = np.inf
            x_np[3, :] = -np.inf
            x_np[4, :] = -np.inf
            x_np[4, 4] = 1.5
            x_np[5, 0] = np.nan
            t_np = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
            w_np = np.ones(C, dtype=np.float32)
            w_np[5] = 0.0
            x = jt.array(x_np).cast(dtype)
            t = jt.array(t_np, dtype="int64")
            w = jt.array(w_np).cast(dtype).stop_grad()
            y = nn.cross_entropy_loss(x, t, weight=w, reduction="none")
            _assert_fast_ce(y)
            got = np.asarray(y.float32().numpy())
            np.testing.assert_allclose(got[0], np.log(float(C)), rtol=2e-2, atol=2e-2)
            assert np.isnan(got[1]), f"NaN row must yield NaN for {dtype} C={C}"
            assert np.isnan(got[2]), f"+inf row must yield NaN for {dtype} C={C}"
            assert np.isnan(got[3]), f"all -inf row must yield NaN for {dtype} C={C}"
            np.testing.assert_allclose(got[4], 0.0, atol=2e-2)
            np.testing.assert_allclose(got[5], 0.0, atol=1e-6)

            t_ign = jt.full((4,), -100, dtype="int64")
            x_sm = jt.zeros((4, C), dtype=dtype)
            y_sum = nn.cross_entropy_loss(x_sm, t_ign, ignore_index=-100, reduction="sum")
            y_mean = nn.cross_entropy_loss(x_sm, t_ign, ignore_index=-100, reduction="mean")
            assert float(y_sum.float32().numpy()) == 0.0
            assert np.isnan(float(y_mean.float32().numpy()))


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("use_weight", [False, True])
@pytest.mark.parametrize("N", [256, 257, 1024])
def test_nll_loss_single_block_weighted_and_grad(dtype, reduction, use_weight, N):
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(2026 + N)
        C = 512
        x_np = rng.uniform(-4.0, 0.0, size=(N, C)).astype(np.float32)
        t_np = rng.integers(0, C, size=(N,), dtype=np.int64)
        t_np[0] = -100
        t_np[17] = -100
        x = jt.array(x_np).cast(dtype).start_grad()
        t = jt.array(t_np, dtype="int64")
        if use_weight:
            w_np = rng.uniform(-1.0, 2.0, size=(C,)).astype(np.float32)
            w_np[0] = 0.0
            w = jt.array(w_np).cast(dtype).stop_grad()
            assert not w.requires_grad
        else:
            w = None
        x_ref = np.asarray(x.float32().numpy())
        w_ref = np.asarray(w.float32().numpy()) if use_weight else None

        y = nn.nll_loss(x, t, weight=w, ignore_index=-100, reduction=reduction)
        _assert_fast_nll(y)
        losses = np.zeros(N, dtype=np.float64)
        weights = np.zeros(N, dtype=np.float64)
        for r in range(N):
            ti = int(t_np[r])
            if ti == -100:
                continue
            wr = float(w_ref[ti]) if use_weight else 1.0
            weights[r] = wr
            losses[r] = -float(x_ref[r, ti]) * wr
        if reduction == "none":
            ref = losses.astype(np.float32)
        elif reduction == "sum":
            ref = np.float32(np.sum(losses))
        else:
            ref = np.float32(np.sum(losses) / np.sum(weights))
        rtol, atol = (1e-4, 1e-4) if dtype == "float32" else (2e-2, 2e-2)
        np.testing.assert_allclose(np.asarray(y.float32().numpy()), ref, rtol=rtol, atol=atol)

        if reduction in ("mean", "sum"):
            gx = jt.grad(y, x)
            gref = np.zeros((N, C), dtype=np.float64)
            ws = np.sum(weights)
            for r in range(N):
                ti = int(t_np[r])
                if ti == -100:
                    continue
                wr = float(w_ref[ti]) if use_weight else 1.0
                gref[r, ti] = -wr / ws if reduction == "mean" else -wr
            g_rtol, g_atol = (1e-4, 1e-5) if dtype == "float32" else (2e-2, 2e-3)
            np.testing.assert_allclose(np.asarray(gx.float32().numpy()), gref.astype(np.float32), rtol=g_rtol, atol=g_atol)


@pytest.mark.parametrize("N", [257, 1023, 1024, 1025, 4096, 65536])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_p1_1_nll_signed_weight_cancellation_and_threshold(N, dtype):
    """P1-1: exact cancellation of signed-weight NLL across the N=1024 single-block threshold."""
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1):
        x_np = np.full((N, 2), -1.1, dtype=np.float32)
        t_np = np.full((N,), -100, dtype=np.int64)
        t_np[0] = 0
        t_np[256] = 1
        w_np = np.array([1.1, -1.1], dtype=np.float32)
        x = jt.array(x_np).cast(dtype)
        t = jt.array(t_np, dtype="int64")
        w = jt.array(w_np).cast(dtype).stop_grad()
        assert not w.requires_grad

        y_sum = nn.nll_loss(x, t, weight=w, ignore_index=-100, reduction="sum")
        _assert_fast_nll(y_sum)
        y_mean = nn.nll_loss(x, t, weight=w, ignore_index=-100, reduction="mean")
        _assert_fast_nll(y_mean)

        assert float(y_sum.float32().numpy()) == 0.0
        assert np.isnan(float(y_mean.float32().numpy()))

        t_all_ign = jt.full((N,), -100, dtype="int64")
        assert float(nn.nll_loss(x, t_all_ign, ignore_index=-100, reduction="sum").float32().numpy()) == 0.0
        assert np.isnan(float(nn.nll_loss(x, t_all_ign, ignore_index=-100, reduction="mean").float32().numpy()))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_softmax_warp_vec8_nan_and_accuracy(dtype):
    _skip_if_no_cuda()
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(3030)
        x_np = rng.uniform(-3.0, 3.0, size=(16, 512)).astype(np.float32)
        x_np[0, 123] = np.nan
        x = jt.array(x_np).cast(dtype)
        x_ref = np.asarray(x.float32().numpy())
        for fn, is_log in [(nn.softmax, False), (nn.log_softmax, True)]:
            y = fn(x, dim=-1)
            got = np.asarray(y.float32().numpy())
            assert np.all(np.isnan(got[0]))
            x64 = x_ref[1:].astype(np.float64)
            mx = np.max(x64, axis=-1, keepdims=True)
            ex = np.exp(x64 - mx)
            ref = (x64 - mx - np.log(np.sum(ex, axis=-1, keepdims=True))) if is_log else (ex / np.sum(ex, axis=-1, keepdims=True))
            if is_log:
                np.testing.assert_allclose(got[1:], ref.astype(np.float32), rtol=2e-2, atol=2e-2)
            else:
                np.testing.assert_allclose(got[1:].sum(axis=-1), 1.0, rtol=0.0, atol=5e-3)
                np.testing.assert_allclose(got[1:], ref.astype(np.float32), rtol=2e-2, atol=5e-4)


@pytest.mark.parametrize("op_kind,bad_target", [
    ("ce", -1),
    ("ce", 64),
    ("ce", 4294967297),
    ("nll", -1),
    ("nll", 64),
    ("nll", 4294967297),
])
@pytest.mark.parametrize("dtype,reduction", [("float32", "mean"), ("float16", "none")])
def test_p2_2_oob_target_raises_in_subprocess(op_kind, bad_target, dtype, reduction):
    _skip_if_no_cuda()
    script = textwrap.dedent(f"""
        import numpy as np
        import jittor as jt
        from jittor import nn
        jt.flags.use_cuda = 1
        jt.flags.backend_fallback = "error"
        x = jt.zeros((4, 64), dtype="{dtype}")
        t = jt.array(np.array([0, {bad_target}, 1, 2], dtype=np.int64), dtype="int64")
        x.sync()
        assert x.location() == "device", x.location()
        before = jt.core.backend_fallback_count()
        try:
            if "{op_kind}" == "ce":
                y = nn.cross_entropy_loss(x, t, ignore_index=-100, reduction="{reduction}")
            else:
                y = nn.nll_loss(x, t, ignore_index=-100, reduction="{reduction}")
            y.numpy()
        except IndexError as exc:
            msg = str(exc)
            assert "{bad_target}" in msg and "64" in msg, msg
            assert "dimension 1" in msg, msg
            assert jt.core.backend_fallback_count() == before
            print("OOB-TARGET-CAUGHT", flush=True)
        else:
            raise AssertionError("invalid target was silently accepted")
    """)
    result = run_child_script(
        script,
        text=True,
        crash_isolated=True,
        name=f"oob_{op_kind}_{bad_target}_{dtype}_{reduction}",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OOB-TARGET-CAUGHT" in result.stdout, result.stdout + result.stderr
