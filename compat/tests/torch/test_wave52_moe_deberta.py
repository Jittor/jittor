"""Wave 52B regression tests for MoE routing/indexing, eager SGEMM/SwiGLU, and DeBERTa-v3 fusions."""

import math

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


def _assert_close(actual, expected, atol=1e-4, rtol=1e-4):
    a = actual.detach().float().cpu().numpy() if isinstance(actual, jt.Var) else np.asarray(actual, dtype=np.float32)
    b = expected.detach().float().cpu().numpy() if isinstance(expected, jt.Var) else np.asarray(expected, dtype=np.float32)
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


def _check_step_capture_and_mutation(fn, x, x_alt, *, atol=1e-4, rtol=1e-4, expect_replay=True):
    """Run fn under torch.compile(), verify replay + in-place x.copy_(x_alt) mutation sensitivity."""
    with torch.no_grad():
        x_orig = x.clone()
        ref1 = fn(x_orig).clone()
        ref2 = fn(x_alt).clone()
        ref_diff = float((ref1.float() - ref2.float()).abs().max().item())
        assert ref_diff > 1e-4, f"Test inputs must produce distinct outputs (diff={ref_diff})"

        compiled = torch.compile(fn, mode="reduce-overhead")
        x.copy_(x_orig)
        for _ in range(5):
            out1 = compiled(x)
            jt.sync_all(True)
        _assert_close(out1, ref1, atol=atol, rtol=rtol)

        # In-place mutation of the live input tensor must propagate on replay.
        x.copy_(x_alt)
        out2 = compiled(x)
        jt.sync_all(True)
        _assert_close(out2, ref2, atol=atol, rtol=rtol)
        obs_diff = float((out1.float() - out2.float()).abs().max().item())
        assert obs_diff > 1e-4, f"In-place mutation did not propagate (diff={obs_diff})"

        stats = compiled.stats
        if expect_replay:
            assert stats.get("replayed", 0) >= 1, f"Expected StepCapture replay, got {stats}"


def test_cuda_gather_dense_and_broadcast_index():
    _require_cuda()
    torch.manual_seed(0)
    B, H, L, S = 2, 4, 32, 64
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn((B * H, L, S), device="cuda", dtype=dtype)
        x_alt = torch.randn((B * H, L, S), device="cuda", dtype=dtype)
        idx_1 = torch.randint(-S, S, (1, L, L), device="cuda", dtype=torch.int64)
        idx_bcast = idx_1.expand(B * H, L, L)
        idx_dense = torch.randint(0, S, (B * H, L, L), device="cuda", dtype=torch.int32)

        def _ref_gather(t, idx):
            t_np = t.detach().float().cpu().numpy()
            i_np = idx.detach().cpu().numpy()
            i_np = np.where(i_np < 0, i_np + S, i_np)
            return np.take_along_axis(t_np, i_np, axis=-1)

        with torch.no_grad():
            out_b = torch.gather(x, dim=-1, index=idx_bcast)
            out_d = torch.gather(x, dim=-1, index=idx_dense)
            tol = 1e-4 if dtype == torch.float32 else 2e-2
            _assert_close(out_b, _ref_gather(x, idx_bcast), atol=tol, rtol=tol)
            _assert_close(out_d, _ref_gather(x, idx_dense), atol=tol, rtol=tol)

        _check_step_capture_and_mutation(
            lambda t, _idx=idx_bcast: torch.gather(t, dim=-1, index=_idx),
            x.clone(), x_alt, atol=tol, rtol=tol,
        )


def test_cuda_index_add_functional_and_inplace_scaled():
    _require_cuda()
    torch.manual_seed(1)
    N, E, C = 32, 48, 128
    idx = torch.randint(-N, N, (E,), device="cuda", dtype=torch.int64)
    idx32 = idx.to(torch.int32)

    def _ref_index_add(base_t, idx_t, src_t, alpha=1.0):
        out = base_t.detach().float().cpu().numpy().copy()
        i_np = idx_t.detach().cpu().numpy()
        i_np = np.where(i_np < 0, i_np + N, i_np)
        s_np = src_t.detach().float().cpu().numpy()
        for e in range(len(i_np)):
            out[i_np[e]] += s_np[e] * alpha
        return out

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        tol = 2e-4 if dtype == torch.float32 else 5e-2
        base = torch.randn((N, C), device="cuda", dtype=dtype)
        val = torch.randn((E, C), device="cuda", dtype=dtype)
        scale = torch.randn((E, 1), device="cuda", dtype=dtype)

        with torch.no_grad():
            # Functional index_add with duplicate + negative indices + alpha
            out_fn = base.index_add(0, idx, val, alpha=0.5)
            _assert_close(out_fn, _ref_index_add(base, idx, val, alpha=0.5), atol=tol, rtol=tol)

            # In-place fused row-scaled index_add_ on pending torch.zeros and repeated calls
            acc = torch.zeros((N, C), device="cuda", dtype=dtype)
            acc.index_add_(0, idx, val * scale)
            acc.index_add_(0, idx32, val * scale, alpha=0.25)
            ref = _ref_index_add(torch.zeros_like(base), idx, val * scale, alpha=1.0)
            ref = _ref_index_add(torch.tensor(ref), idx32, val * scale, alpha=0.25)
            _assert_close(acc, ref, atol=tol, rtol=tol)

            # Empty index must be a no-op
            empty_idx = torch.empty((0,), device="cuda", dtype=torch.int64)
            empty_src = torch.empty((0, C), device="cuda", dtype=dtype)
            snap = acc.clone()
            acc.index_add_(0, empty_idx, empty_src)
            _assert_close(acc, snap, atol=0.0, rtol=0.0)

            # Concurrent lazy reader + independent clone + live view coherence
            x_live = base.clone()
            x_clone = x_live.clone()
            z_lazy = x_live + 1.0
            v_view = x_live.view(-1)
            x_live.index_add_(0, idx, val)
            _assert_close(z_lazy, base + 1.0, atol=tol, rtol=tol)
            _assert_close(x_clone, base, atol=0.0, rtol=0.0)
            _assert_close(v_view.view(N, C), x_live, atol=0.0, rtol=0.0)

    # Autograd fallback check
    base_g = torch.zeros((N, C), device="cuda", dtype=torch.float32)
    src_g = torch.randn((E, C), device="cuda", dtype=torch.float32, requires_grad=True)
    out_g = base_g.index_add(0, idx, src_g)
    out_g.sum().backward()
    assert src_g.grad is not None
    _assert_close(src_g.grad, torch.ones_like(src_g), atol=1e-5, rtol=1e-5)

    # StepCapture replay + mutation check
    val_a = torch.randn((E, C), device="cuda", dtype=torch.float32)
    val_b = torch.randn((E, C), device="cuda", dtype=torch.float32)
    scale_f = torch.randn((E, 1), device="cuda", dtype=torch.float32)

    def _step_fn(v):
        z = torch.zeros((N, C), device="cuda", dtype=torch.float32)
        return z.index_add(0, idx, v * scale_f)

    _check_step_capture_and_mutation(_step_fn, val_a, val_b, atol=2e-4, rtol=2e-4)


def test_cuda_fast_advanced_2d_getitem():
    _require_cuda()
    torch.manual_seed(2)
    N, C, K, E = 64, 128, 8, 36
    # Use a non-zero offset slice index to verify storage_offset handling
    raw_idx = torch.randint(-N, N, (E + 10,), device="cuda", dtype=torch.int64)
    idx = raw_idx[5:5 + E]
    idx_col = torch.randint(-K, K, (E,), device="cuda", dtype=torch.int32)

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        tol = 1e-5 if dtype == torch.float32 else 1e-3
        x = torch.randn((N, C), device="cuda", dtype=dtype)
        w = torch.randn((N, K), device="cuda", dtype=dtype)
        x_np = x.float().cpu().numpy()
        w_np = w.float().cpu().numpy()
        i_np = idx.cpu().numpy()
        i_np = np.where(i_np < 0, i_np + N, i_np)
        ic_np = idx_col.cpu().numpy()
        ic_np = np.where(ic_np < 0, ic_np + K, ic_np)

        with torch.no_grad():
            # Row gathers (including leading None and pending view base)
            _assert_close(x[idx], x_np[i_np], atol=tol, rtol=tol)
            _assert_close(x[None, idx], x_np[None, i_np], atol=tol, rtol=tol)
            _assert_close(x[idx, :], x_np[i_np, :], atol=tol, rtol=tol)
            x3d = x.unsqueeze(0).view(-1, C)
            _assert_close(x3d[None, idx].reshape(-1, C), x_np[i_np], atol=tol, rtol=tol)
            # Pair gathers
            _assert_close(w[idx, idx_col], w_np[i_np, ic_np], atol=tol, rtol=tol)
            _assert_close(w[idx, idx_col, None], w_np[i_np, ic_np, None], atol=tol, rtol=tol)

    x_a = torch.randn((N, C), device="cuda", dtype=torch.float32)
    x_b = torch.randn((N, C), device="cuda", dtype=torch.float32)
    _check_step_capture_and_mutation(lambda t: t[None, idx].reshape(-1, C), x_a, x_b)


def test_cuda_fused_2gather_masked_softmax_and_tiled():
    _require_cuda()
    torch.manual_seed(3)
    for L in (64, 512):
        B, H, S = 1, 4, 2 * L
        q = torch.randn((B * H, L, 64), device="cuda", dtype=torch.float32)
        q_alt = torch.randn((B * H, L, 64), device="cuda", dtype=torch.float32)
        k = torch.randn((B * H, L, 64), device="cuda", dtype=torch.float32)
        c2p_raw = torch.randn((B * H, L, S), device="cuda", dtype=torch.float32)
        p2c_raw = torch.randn((B * H, L, S), device="cuda", dtype=torch.float32)
        c2p_pos = torch.randint(0, S, (1, L, L), device="cuda", dtype=torch.int64)
        p2c_pos = torch.randint(0, S, (1, L, L), device="cuda", dtype=torch.int64)
        mask = torch.ones((B, 1, 1, L), device="cuda", dtype=torch.int64)
        mask[..., -5:] = 0

        def _deberta_attn(q_in):
            scale = torch.sqrt(torch.tensor(64.0 * 3.0, dtype=torch.float32, device="cuda"))
            scores = torch.bmm(q_in, k.transpose(-1, -2) / scale)
            c2p = torch.gather(c2p_raw, dim=-1, index=c2p_pos.expand(B * H, L, L))
            p2c = torch.gather(p2c_raw, dim=-1, index=p2c_pos.expand(B * H, L, L)).transpose(-1, -2)
            scores = scores + (c2p / scale + p2c / scale)
            scores = scores.view(B, H, L, L)
            scores = scores.masked_fill(~mask.bool(), torch.finfo(torch.float32).min)
            return F.softmax(scores, dim=-1)

        with torch.no_grad():
            # Unfused CPU reference
            scale_f = math.sqrt(64.0 * 3.0)
            q_np = q.cpu().numpy()
            k_np = k.cpu().numpy()
            sc = np.matmul(q_np, np.swapaxes(k_np, -1, -2)) / scale_f
            c2p_np = np.take_along_axis(c2p_raw.cpu().numpy(), np.broadcast_to(c2p_pos.cpu().numpy(), (B * H, L, L)), axis=-1)
            p2c_np = np.take_along_axis(p2c_raw.cpu().numpy(), np.broadcast_to(p2c_pos.cpu().numpy(), (B * H, L, L)), axis=-1)
            p2c_np = np.swapaxes(p2c_np, -1, -2)
            tot = (sc + c2p_np / scale_f + p2c_np / scale_f).reshape(B, H, L, L)
            m_np = mask.cpu().numpy().astype(bool)
            tot = np.where(~m_np, np.finfo(np.float32).min, tot)
            tot = tot - tot.max(axis=-1, keepdims=True)
            ref = np.exp(tot)
            ref = ref / ref.sum(axis=-1, keepdims=True)

            out = _deberta_attn(q)
            _assert_close(out, ref, atol=1e-4, rtol=1e-4)

        _check_step_capture_and_mutation(_deberta_attn, q.clone(), q_alt, atol=1e-4, rtol=1e-4)


def test_cuda_scaled_bmm_device_and_host_alpha():
    _require_cuda()
    torch.manual_seed(4)
    a = torch.randn((6, 64, 32), device="cuda", dtype=torch.float32)
    a_alt = torch.randn((6, 64, 32), device="cuda", dtype=torch.float32)
    b = torch.randn((6, 64, 32), device="cuda", dtype=torch.float32)

    def _fn_host(x):
        return torch.bmm(x, b.transpose(-1, -2) / 8.0)

    def _fn_dev(x):
        sc = torch.sqrt(torch.tensor(64.0, dtype=torch.float32, device="cuda"))
        return torch.bmm(x, b.transpose(-1, -2) / sc)

    with torch.no_grad():
        ref = np.matmul(a.cpu().numpy(), np.swapaxes(b.cpu().numpy(), -1, -2)) / 8.0
        _assert_close(_fn_host(a), ref, atol=1e-4, rtol=1e-4)
        _assert_close(_fn_dev(a), ref, atol=1e-4, rtol=1e-4)

    _check_step_capture_and_mutation(_fn_host, a.clone(), a_alt, atol=1e-4, rtol=1e-4)
    _check_step_capture_and_mutation(_fn_dev, a.clone(), a_alt, atol=1e-4, rtol=1e-4)


def test_host_cache_iter_binary_where_3d_and_nonzero():
    _require_cuda()
    torch.manual_seed(5)
    with torch.no_grad():
        # 1. Host scalar iter + eq + add + slice indexing
        counts = torch.tensor([0, 3, 0, 5, 2], device="cuda", dtype=torch.int64)
        buf = torch.arange(10, device="cuda", dtype=torch.float32)
        start = 0
        chunks = []
        for cnt in counts:
            if cnt == 0:
                continue
            end = start + cnt
            chunks.append(buf[start:end].cpu().numpy())
            start = end
        assert [len(c) for c in chunks] == [3, 5, 2]
        np.testing.assert_array_equal(np.concatenate(chunks), np.arange(10, dtype=np.float32))

        # 2. 3D permuted one-hot mask try_host_where + tiny 1D bool nonzero
        sel = torch.randint(0, 8, (64, 2), device="cuda", dtype=torch.int64)
        one_hot = F.one_hot(sel, num_classes=8)
        mask_210 = one_hot.permute(2, 1, 0)
        hitted = torch.greater(mask_210.sum(dim=(-1, -2)), 0).nonzero()
        ref_oh = one_hot.cpu().numpy()
        ref_hitted = np.flatnonzero(ref_oh.sum(axis=(0, 1)) > 0).reshape(-1, 1)
        np.testing.assert_array_equal(hitted.cpu().numpy(), ref_hitted)

        for eidx in hitted:
            idx, top_x = torch.where(mask_210[eidx].squeeze(0))
            k = int(eidx.item())
            r0, r1 = np.nonzero(ref_oh[:, :, k].T)
            np.testing.assert_array_equal(idx.cpu().numpy(), r0)
            np.testing.assert_array_equal(top_x.cpu().numpy(), r1)

        # In-place mutation of base must invalidate 3D where cache
        one_hot.zero_()
        one_hot[0, 0, 3] = 1
        idx_m, top_m = torch.where(mask_210[3:4].squeeze(0))
        np.testing.assert_array_equal(idx_m.cpu().numpy(), np.array([0]))
        np.testing.assert_array_equal(top_m.cpu().numpy(), np.array([0]))

        # Tiny 1D bool nonzero edge cases: all False and all True
        assert torch.zeros((8,), device="cuda", dtype=torch.bool).nonzero().shape == (0, 1)
        np.testing.assert_array_equal(
            torch.ones((5,), device="cuda", dtype=torch.bool).nonzero().cpu().numpy(),
            np.arange(5, dtype=np.int64).reshape(-1, 1),
        )

        # StepCapture must refuse dynamic host-cache control flow rather than replaying stale paths
        def _dynamic_route(s_in):
            oh = F.one_hot(s_in, num_classes=4).permute(2, 1, 0)
            hit = torch.greater(oh.sum(dim=(-1, -2)), 0).nonzero()
            total = torch.zeros((1,), device="cuda", dtype=torch.float32)
            for ei in hit:
                i0, i1 = torch.where(oh[ei].squeeze(0))
                total = total + float(i0.shape[0])
            return total

        s1 = torch.zeros((16, 2), device="cuda", dtype=torch.int64)
        s2 = torch.ones((16, 2), device="cuda", dtype=torch.int64)
        compiled = torch.compile(_dynamic_route, mode="reduce-overhead")
        for _ in range(4):
            _ = compiled(s1)
        s1.copy_(s2)
        out_dyn = compiled(s1)
        _assert_close(out_dyn, torch.tensor([32.0], device="cuda"), atol=1e-5, rtol=1e-5)
        assert compiled.stats.get("replayed", 0) == 0


def test_cuda_eager_sgemm_and_swiglu_parity():
    _require_cuda()
    torch.manual_seed(6)

    class _SwiGLUMLP(nn.Module):
        def __init__(self, hidden=256, inter=512):
            super().__init__()
            self.w1 = nn.Linear(hidden, inter, bias=False)
            self.w3 = nn.Linear(hidden, inter, bias=False)
            self.w2 = nn.Linear(inter, hidden, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.w2(self.act_fn(self.w1(x)) * self.w3(x))

    mlp = _SwiGLUMLP().cuda().eval()
    for M in (1, 16, 64):
        x = torch.randn((M, 256), device="cuda", dtype=torch.float32)
        x_alt = torch.randn((M, 256), device="cuda", dtype=torch.float32)
        with torch.no_grad():
            x_np = x.cpu().numpy()
            w1 = mlp.w1.weight.cpu().numpy()
            w3 = mlp.w3.weight.cpu().numpy()
            w2 = mlp.w2.weight.cpu().numpy()
            g = x_np @ w1.T
            u = x_np @ w3.T
            mid = (g / (1.0 + np.exp(-g))) * u
            ref = mid @ w2.T
            # Test both direct tensor and reshaped view input
            out = mlp(x.unsqueeze(0).view(-1, 256))
            _assert_close(out, ref, atol=2e-4, rtol=2e-4)

        _check_step_capture_and_mutation(lambda t: mlp(t), x.clone(), x_alt, atol=2e-4, rtol=2e-4)


def test_eager_packed_lt_gated_mlp_bf16_mutation_safety():
    _require_cuda()
    torch.manual_seed(7)
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import lt_gated_mlp_cuda

    with torch.no_grad():
        x = (torch.randn((32, 128), device="cuda", dtype=torch.float32) * 0.25).to(torch.bfloat16)
        wg = (torch.randn((256, 128), device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
        wu = (torch.randn((256, 128), device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
        wd = (torch.randn((128, 256), device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)

        def _ref(xv, wgv, wuv, wdv):
            return F.linear(F.silu(F.linear(xv, wgv)) * F.linear(xv, wuv), wdv)

        out1 = lt_gated_mlp_cuda(x, wg, wu, wd, "silu")
        assert out1 is not None
        _assert_close(out1, _ref(x, wg, wu, wd), atol=5e-2, rtol=5e-2)

        # In-place weight mutation must invalidate packed [w_gate; w_up] cache
        wg_alt = (torch.randn((256, 128), device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
        wg.copy_(wg_alt)
        out2 = lt_gated_mlp_cuda(x, wg, wu, wd, "silu")
        assert out2 is not None
        _assert_close(out2, _ref(x, wg, wu, wd), atol=5e-2, rtol=5e-2)
        assert float((out1.float() - out2.float()).abs().max().item()) > 1e-2


def test_cub_where_small_masks():
    _require_cuda()
    torch.manual_seed(8)
    with torch.no_grad():
        for shape in ((128,), (16, 32), (4, 8, 16)):
            m_np = (np.random.RandomState(0).rand(*shape) > 0.7)
            m = torch.tensor(m_np, device="cuda", dtype=torch.bool)
            out = torch.nonzero(m, as_tuple=False).cpu().numpy()
            ref = np.argwhere(m_np)
            np.testing.assert_array_equal(out, ref)

        empty = torch.zeros((64, 64), device="cuda", dtype=torch.bool)
        assert torch.nonzero(empty, as_tuple=False).shape == (0, 2)
        full = torch.ones((16, 16), device="cuda", dtype=torch.bool)
        np.testing.assert_array_equal(
            torch.nonzero(full, as_tuple=False).cpu().numpy(),
            np.argwhere(np.ones((16, 16), dtype=bool)),
        )


def test_cuda_fast_copy_respects_control_dependencies():
    _require_cuda()
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0):
        base = torch.ones((4, 4), dtype=torch.float32, device="cuda")
        dst = torch.zeros((4, 4), dtype=torch.float32, device="cuda")
        marker = jt.zeros((1,), dtype="float32")
        jt.sync_all(True)

        # Pending clone with a control dependency must decline fast copy.
        dep = jt.code(
            [marker], [marker],
            cuda_src="float v = 42.0f; cudaMemcpyAsync(out0_p, &v, 4, cudaMemcpyHostToDevice, 0);",
        )[0]
        src_clone = jt.clone(base)
        src_clone._add_dependency([dep])
        assert jt.core._cuda_fast_copy(dst, src_clone) is False
        dst.copy_(src_clone)
        jt.sync_all(True)
        assert float(marker.numpy()[0]) == 42.0

        # Pending view (and chained view over it) with a control dependency must decline fast copy.
        marker2 = jt.zeros((1,), dtype="float32")
        dst2 = torch.zeros((2, 4), dtype=torch.float32, device="cuda")
        jt.sync_all(True)
        dep2 = jt.code(
            [marker2], [marker2],
            cuda_src="float v = 99.0f; cudaMemcpyAsync(out0_p, &v, 4, cudaMemcpyHostToDevice, 0);",
        )[0]
        v1 = base[:2]
        v1._add_dependency([dep2])
        v2 = v1.reshape(2, 4)
        assert jt.core._cuda_fast_copy(dst2, v1) is False
        assert jt.core._cuda_fast_copy(dst2, v2) is False
        dst2.copy_(v2)
        jt.sync_all(True)
        assert float(marker2.numpy()[0]) == 99.0


def test_cuda_index_add_does_not_misapply_column_scale_as_row_scale():
    _require_cuda()
    with torch.no_grad():
        # Square (E == C) eager in-place index_add_ with column broadcast scale.
        dst = torch.zeros((2, 2), dtype=torch.float32, device="cuda")
        indices = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
        values = torch.ones((2, 2), dtype=torch.float32, device="cuda")
        scale = torch.tensor([2.0, 3.0], dtype=torch.float32, device="cuda")
        jt.sync_all(True)
        src = values * scale.broadcast([2, 2], [0])
        assert jt.core._cuda_eager_index_add_inplace(dst, 0, indices, src, 1.0) is None
        dst.index_add_(0, indices, src)
        _assert_close(dst, [[2.0, 3.0], [2.0, 3.0]], atol=0.0, rtol=0.0)

        # Sibling out-of-place index_add_cuda path (E == C >= 32) with column broadcast scale.
        dst32 = torch.zeros((32, 32), dtype=torch.float32, device="cuda")
        idx32 = torch.arange(32, dtype=torch.int64, device="cuda")
        val32 = torch.ones((32, 32), dtype=torch.float32, device="cuda")
        sc32 = torch.arange(32, dtype=torch.float32, device="cuda")
        jt.sync_all(True)
        out32 = dst32.index_add(0, idx32, val32 * sc32.broadcast([32, 32], [0]))
        expected = np.broadcast_to(np.arange(32, dtype=np.float32)[None, :], (32, 32))
        _assert_close(out32, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("case", [
    "eager_gather_rows",
    "eager_gather_pairs",
    "eager_index_add",
    "code_index_add",
])
def test_cuda_fast_gather_and_index_add_oob_raises_index_error(case):
    _require_cuda()
    from _helpers.child_process import run_child_script

    snippets = {
        "eager_gather_rows": """
import torch, jittor as jt
jt.flags.use_cuda = 1
with torch.no_grad():
    x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, device="cuda")
    rows = torch.tensor([0, 2], dtype=torch.int64, device="cuda")
    jt.sync_all(True)
    g = jt.core._cuda_eager_gather_rows_2d(x, rows, False)
    try:
        g.cpu().numpy()
    except IndexError as e:
        assert "index 2 is out of bounds for dimension 0 with size 2" in str(e), str(e)
        print("OOB_PASS", flush=True)
    else:
        raise AssertionError("expected IndexError")
""",
        "eager_gather_pairs": """
import torch, jittor as jt
jt.flags.use_cuda = 1
with torch.no_grad():
    x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, device="cuda")
    rows = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    cols = torch.tensor([0, 3], dtype=torch.int64, device="cuda")
    jt.sync_all(True)
    g = jt.core._cuda_eager_gather_pairs_2d(x, rows, cols, False)
    try:
        g.cpu().numpy()
    except IndexError as e:
        assert "index 3 is out of bounds for dimension 1 with size 2" in str(e), str(e)
        print("OOB_PASS", flush=True)
    else:
        raise AssertionError("expected IndexError")
""",
        "eager_index_add": """
import torch, jittor as jt
jt.flags.use_cuda = 1
with torch.no_grad():
    dst = torch.zeros((2, 2), dtype=torch.float32, device="cuda")
    indices = torch.tensor([0, 2], dtype=torch.int64, device="cuda")
    src = torch.ones((2, 2), dtype=torch.float32, device="cuda")
    jt.sync_all(True)
    jt.core._cuda_eager_index_add_inplace(dst, 0, indices, src, 1.0)
    try:
        dst.cpu().numpy()
    except IndexError as e:
        assert "index 2 is out of bounds for dimension 0 with size 2" in str(e), str(e)
        print("OOB_PASS", flush=True)
    else:
        raise AssertionError("expected IndexError")
""",
        "code_index_add": """
import torch, jittor as jt
jt.flags.use_cuda = 1
with torch.no_grad():
    dst = torch.zeros((2, 32), dtype=torch.float32, device="cuda")
    indices = torch.tensor([0, -3], dtype=torch.int64, device="cuda")
    src = torch.ones((2, 32), dtype=torch.float32, device="cuda")
    jt.sync_all(True)
    out = dst.index_add(0, indices, src)
    try:
        out.cpu().numpy()
    except IndexError as e:
        assert "index -3 is out of bounds for dimension 0 with size 2" in str(e), str(e)
        print("OOB_PASS", flush=True)
    else:
        raise AssertionError("expected IndexError")
""",
    }
    proc = run_child_script(
        snippets[case],
        env={"JITTOR_TORCH_SHIM": "1", "JT_USE_CUDA": "1"},
        text=True,
        timeout=120,
        crash_isolated=True,
        name=f"cuda_oob_{case}",
    )
    assert proc.returncode == 0 and "OOB_PASS" in proc.stdout, proc.stdout + proc.stderr
