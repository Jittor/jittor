"""Regression tests for Wave 47E Vision & Audio inference optimizations."""

import jittor as jt
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.nn.functional._layout import (
    peel_attention_qkv_views,
    peel_pending_contiguous_slice_view,
    peel_query_scalar_scale,
)


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("ready", (False, True))
@pytest.mark.parametrize("amp", (jt.amp_flags.disabled, jt.amp_flags.keep_reduce))
def test_packed_projection_storage_and_precision_are_independent(device, ready, amp):
    values = np.arange(2 * 5 * 24, dtype=np.float32).reshape(2, 5, 24)
    with torch.no_grad(), jt.flag_scope(amp_reg=amp, auto_flush_ops=0):
        base = torch.tensor(values, device=device)
        if ready:
            base.sync()
        parts = [base[..., i:i+8].contiguous().reshape(2, 5, 2, 4).transpose(1, 2)
                 for i in range(0, 24, 8)]
        peeled = peel_attention_qkv_views(*parts, None)[:3]
        for i, (result, original) in enumerate(zip(peeled, parts)):
            assert result is not original
            assert tuple(result._storage_strides()) == (120, 4, 24, 1)
            assert result._storage_offset() == 8 * i
            assert result.device_id == base.device_id
            assert result._saved_storage_version()[1:] == base._saved_storage_version()[1:]
            assert not original.is_finished
        if ready:
            assert "_jt_packed_4d_views" not in vars(base)
        for result, original in zip(peeled, parts):
            np.testing.assert_array_equal(result.cpu().numpy(), original.cpu().numpy())


@pytest.mark.parametrize("device", _devices())
def test_materialized_projection_declines_after_owner_release(device):
    import gc

    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0):
        data = np.arange(2 * 5 * 24, dtype=np.float32).reshape(2, 5, 24)
        base = torch.tensor(data, device=device)
        # Reading a graph input may temporarily own the Var's holder pointer.
        temp = base * 2
        temp._inputs()
        del temp
        base.sync()
        packed = base[..., 8:16].contiguous()
        source = packed._input(0)
        assert source._materialized_storage_base() is base
        projection = packed.reshape(2, 5, 2, 4).transpose(1, 2)
        del base
        gc.collect()
        assert source._materialized_storage_base() is None
        assert peel_pending_contiguous_slice_view(projection) is projection
        np.testing.assert_array_equal(
            projection.cpu().numpy(), data[..., 8:16].reshape(2, 5, 2, 4).transpose(0, 2, 1, 3))


@pytest.mark.parametrize("device", _devices())
def test_peel_pending_contiguous_slice_view_qkv_and_kv_subslice(device):
    rng = np.random.default_rng(101)
    with torch.no_grad():
        base = torch.tensor(rng.standard_normal((2, 16, 384)), dtype=torch.float32, device=device)
        # Standard QKV slice: (B, L, D) -> contiguous -> reshape(B, L, H, Dh) -> transpose(1, 2)
        q_c = base[..., 0:128].contiguous()
        k_c = base[..., 128:256].contiguous()
        v_c = base[..., 256:384].contiguous()
        q = q_c.reshape(2, 16, 4, 32).transpose(1, 2)
        k_qkv = k_c.reshape(2, 16, 4, 32).transpose(1, 2)
        v_qkv = v_c.reshape(2, 16, 4, 32).transpose(1, 2)
        def _dense_root_ptr(t):
            cur = t
            while not cur._storage_is_contiguous():
                cur = cur._view_base_object()
                assert cur is not None
            return cur.var_ptr

        pq, pk_qkv, pv_qkv, _ = peel_attention_qkv_views(q, k_qkv, v_qkv, None)
        assert tuple(pq.shape) == (2, 4, 16, 32)
        assert pq._view_base_object() is not None
        assert _dense_root_ptr(pq) == _dense_root_ptr(pk_qkv) == _dense_root_ptr(pv_qkv)
        np.testing.assert_allclose(pq.cpu().numpy(), q.cpu().numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(pk_qkv.cpu().numpy(), k_qkv.cpu().numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(pv_qkv.cpu().numpy(), v_qkv.cpu().numpy(), rtol=0, atol=0)
        # Also verify peeling inside torch.matmul contraction scope (amp_reg has keep_reduce set)
        q_kr = base[..., 0:128].contiguous().reshape(2, 16, 4, 32).transpose(1, 2)
        with jt.flag_scope(amp_reg=jt.amp_flags.keep_reduce):
            pq_kr = peel_pending_contiguous_slice_view(q_kr)
            assert pq_kr is not q_kr
            assert pq_kr._view_base_object() is not None
            assert _dense_root_ptr(pq_kr) > 0
            assert tuple(pq_kr._storage_strides()) == tuple(pq._storage_strides())
            np.testing.assert_allclose(pq_kr.cpu().numpy(), q_kr.cpu().numpy(), rtol=0, atol=0)

        # Packed KV subslice: (B, L, 2*H*Dh) -> contiguous -> reshape(B, L, 2, H, Dh)[:, :, 1] -> transpose(1, 2)
        kv_c = base[..., 128:384].contiguous()
        kv = kv_c.reshape(2, 16, 2, 4, 32)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        pk = peel_pending_contiguous_slice_view(k)
        pv = peel_pending_contiguous_slice_view(v)
        assert tuple(pk.shape) == (2, 4, 16, 32)
        assert tuple(pv.shape) == (2, 4, 16, 32)
        np.testing.assert_allclose(pk.cpu().numpy(), k.cpu().numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(pv.cpu().numpy(), v.cpu().numpy(), rtol=0, atol=0)

        # Sequence-first (L, B, D) -> reshape(L, B, H, Dh) -> permute(1, 2, 0, 3)
        seq_base = torch.tensor(rng.standard_normal((16, 2, 384)), dtype=torch.float32, device=device)
        sq = seq_base[..., 128:256].contiguous().reshape(16, 2, 4, 32).permute(1, 2, 0, 3)
        psq = peel_pending_contiguous_slice_view(sq)
        assert tuple(psq.shape) == (2, 4, 16, 32)
        np.testing.assert_allclose(psq.cpu().numpy(), sq.cpu().numpy(), rtol=0, atol=0)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_materialized_qkv_slices_reuse_one_packed_allocation(device, dtype):
    data = np.arange(2 * 16 * 384, dtype=np.float32).reshape(2, 16, 384) % 251
    with torch.no_grad(), forbid_backend_fallbacks():
        base = torch.tensor(data, dtype=dtype, device=device)
        base.sync()
        copies = [base[..., i:i + 128].contiguous().reshape(2, 16, 4, 32).transpose(1, 2)
                  for i in (0, 128, 256)]
        q, k, v, _ = peel_attention_qkv_views(*copies, None)
        roots = set()
        for i, (view, original) in enumerate(zip((q, k, v), copies)):
            assert view is not original
            assert tuple(view._storage_strides()) == (6144, 32, 384, 1)
            root = view._view_base_object()
            assert root is not None and root._storage_is_contiguous()
            roots.add(root.var_ptr)
            # Sync this view only. Materializing the held original as well
            # would hide a dependency on the contiguous copy.
            view.sync(False, False)
            assert not original.is_finished
            assert view.device == base.device
            assert view.location() == ("device" if device == "cuda" else "cpu")
            assert view._mem_ptr_now == base._mem_ptr_now + i * 128 * base.element_size()
        assert len(roots) == 1
        for i, view in enumerate((q, k, v)):
            expected = data[..., i * 128:(i + 1) * 128].reshape(2, 16, 4, 32)
            np.testing.assert_array_equal(view.float().cpu().numpy(), expected.transpose(0, 2, 1, 3))


@pytest.mark.parametrize("device", _devices())
def test_materialized_qkv_keeps_independent_projections_separate(device):
    with torch.no_grad(), forbid_backend_fallbacks():
        sources = [torch.full((2, 16, 384), float(i), device=device) for i in (1, 2, 3)]
        for source in sources:
            source.sync()
        copies = [source[..., :128].contiguous().reshape(2, 16, 4, 32).transpose(1, 2)
                  for source in sources]
        q, k, v, _ = peel_attention_qkv_views(*copies, None)
        for source, view in zip(sources, (q, k, v)):
            view.sync(False, False)
            assert view._mem_ptr_now == source._mem_ptr_now


@pytest.mark.parametrize("device", _devices())
def test_materialized_slice_peeling_declines_incompatible_layouts(device):
    with torch.no_grad(), forbid_backend_fallbacks():
        base = torch.arange(2 * 16 * 384, dtype=torch.float32, device=device).reshape(2, 16, 384)
        base.sync()
        for source in (base[..., :256:2], base[..., 1:129], base[:, :8, :128], base[:1, :, :128]):
            copied = source.contiguous().reshape(*source.shape[:2], 4, 32).transpose(1, 2)
            assert peel_pending_contiguous_slice_view(copied) is copied
        # A head-axis slice with gaps is not a packed key/value selection.
        packed = base[..., :256].contiguous().reshape(2, 16, 2, 2, 64)
        gapped = packed[:, :, :, 0, :].transpose(1, 2)
        assert peel_pending_contiguous_slice_view(gapped) is gapped
        ready = base[..., :128].contiguous().reshape(2, 16, 4, 32).transpose(1, 2)
        ready.sync()
        assert peel_pending_contiguous_slice_view(ready) is ready


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_parallel_linear_mixed_bias_and_multi_layer_shared_context():
    rng = np.random.default_rng(102)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        # Mixed bias (q, v have bias; k has bias=None) + half-precision > 2 MiB output
        q_proj = torch.nn.Linear(256, 256, bias=True).to(device="cuda", dtype=torch.float16)
        k_proj = torch.nn.Linear(256, 256, bias=False).to(device="cuda", dtype=torch.float16)
        v_proj = torch.nn.Linear(256, 256, bias=True).to(device="cuda", dtype=torch.float16)

        def attn_block(x):
            b, s, _ = x.shape
            q = q_proj(x).reshape(b, s, 4, 64).transpose(1, 2)
            k = k_proj(x).reshape(b, s, 4, 64).transpose(1, 2)
            v = v_proj(x).reshape(b, s, 4, 64).transpose(1, 2)
            return F.scaled_dot_product_attention(q, k, v)

        x = torch.tensor(rng.standard_normal((1, 512, 256)) * 0.1, dtype=torch.float16, device="cuda")
        expected = attn_block(x)
        run = torch.compile(attn_block, mode="reduce-overhead")
        for _ in range(6):
            actual = run(x)
        assert run.stats["graph"] > 0
        leaves = {holder.var_ptr for holder, _, _ in (run._capture.folded_leaves or ())}
        assert {q_proj.weight.var_ptr, k_proj.weight.var_ptr, v_proj.weight.var_ptr} <= leaves
        np.testing.assert_allclose(actual.float().cpu().numpy(), expected.float().cpu().numpy(),
                                   rtol=5e-3, atol=2e-3)

        # Mutating bias-free weight still invalidates cleanly
        k_proj.weight.mul_(0.5)
        expected2 = attn_block(x)
        actual2 = run(x)
        assert run.last_invalidated == "a folded constant leaf was replaced or mutated"
        np.testing.assert_allclose(actual2.float().cpu().numpy(), expected2.float().cpu().numpy(),
                                   rtol=5e-3, atol=2e-3)

        # 6-way shared-context cross-attention projections (like 6-layer decoder kv_c(ctx))
        kv_projs = torch.nn.ModuleList(
            [torch.nn.Linear(256, 512, bias=True).to(device="cuda", dtype=torch.bfloat16) for _ in range(6)]
        )

        def shared_ctx(ctx):
            b, s, _ = ctx.shape
            acc = 0
            for proj in kv_projs:
                kv = proj(ctx).reshape(b, s, 2, 4, 64)
                acc = acc + kv[:, :, 0].transpose(1, 2) + kv[:, :, 1].transpose(1, 2)
            return acc

        ctx = torch.tensor(rng.standard_normal((2, 64, 256)) * 0.1, dtype=torch.bfloat16, device="cuda")
        exp_ctx = shared_ctx(ctx)
        run_ctx = torch.compile(shared_ctx, mode="reduce-overhead")
        for _ in range(6):
            act_ctx = run_ctx(ctx)
        assert run_ctx.stats["graph"] > 0
        leaves_ctx = {holder.var_ptr for holder, _, _ in (run_ctx._capture.folded_leaves or ())}
        assert all(p.weight.var_ptr in leaves_ctx for p in kv_projs)
        np.testing.assert_allclose(act_ctx.float().cpu().numpy(), exp_ctx.float().cpu().numpy(),
                                   rtol=2e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("has_bias", [False, True])
def test_grouped_conv1d_large_kernel_parity_and_grad(batch, has_bias):
    rng = np.random.default_rng(103)
    # 16 groups x 32 cpg x 32 kw triggers Split-K (splits=4, batches>=64) for both batch=1 and batch=2.
    groups, cpg, kw = 16, 32, 32
    channels = groups * cpg
    x_np = rng.standard_normal((batch, channels, 33)).astype(np.float32) * 0.1
    w_np = rng.standard_normal((channels, cpg, kw)).astype(np.float32) * 0.1
    b_np = rng.standard_normal((channels,)).astype(np.float32) * 0.1 if has_bias else None

    x = torch.tensor(x_np, device="cuda", requires_grad=True)
    w = torch.tensor(w_np, device="cuda", requires_grad=True)
    b = torch.tensor(b_np, device="cuda", requires_grad=True) if has_bias else None

    with forbid_backend_fallbacks():
        y = F.conv1d(x, w, b, stride=1, padding=kw // 2, groups=groups)
        loss = (y * y).sum()
        loss.backward()

    # Exact IEEE FP32 CPU per-group reference (independent of TF32 cuDNN/cuBLAS rounding)
    x_ref = torch.tensor(x_np, device="cpu", requires_grad=True)
    w_ref = torch.tensor(w_np, device="cpu", requires_grad=True)
    b_ref = torch.tensor(b_np, device="cpu", requires_grad=True) if has_bias else None
    parts = []
    for g in range(groups):
        bg = b_ref[g * cpg : (g + 1) * cpg] if has_bias else None
        parts.append(
            F.conv1d(
                x_ref[:, g * cpg : (g + 1) * cpg, :],
                w_ref[g * cpg : (g + 1) * cpg],
                bg,
                stride=1,
                padding=kw // 2,
            )
        )
    y_ref = torch.cat(parts, dim=1)
    (y_ref * y_ref).sum().backward()

    np.testing.assert_allclose(y.detach().cpu().numpy(), y_ref.detach().numpy(), rtol=2e-3, atol=1e-3)
    np.testing.assert_allclose(x.grad.cpu().numpy(), x_ref.grad.numpy(), rtol=2e-3, atol=1e-3)
    np.testing.assert_allclose(w.grad.cpu().numpy(), w_ref.grad.numpy(), rtol=2e-3, atol=1e-3)
    if has_bias:
        np.testing.assert_allclose(b.grad.cpu().numpy(), b_ref.grad.numpy(), rtol=2e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("has_bias", [False, True])
def test_pointwise_fp32_conv2d_gemm_parity(has_bias):
    rng = np.random.default_rng(104)
    x_np = rng.standard_normal((1, 128, 20, 20)).astype(np.float32) * 0.1
    w_np = rng.standard_normal((96, 128, 1, 1)).astype(np.float32) * 0.1
    b_np = rng.standard_normal((96,)).astype(np.float32) * 0.1 if has_bias else None

    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor(x_np, device="cuda")
        w = torch.tensor(w_np, device="cuda")
        b = torch.tensor(b_np, device="cuda") if has_bias else None
        y = F.conv2d(x, w, b, stride=1, padding=0)
        ref = torch.matmul(w.reshape(96, 128), x.reshape(128, 400)).reshape(1, 96, 20, 20)
        if has_bias:
            ref = ref + b.reshape(1, 96, 1, 1)
        np.testing.assert_allclose(y.cpu().numpy(), ref.cpu().numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_conv_transpose2d_nonoverlapping_nhwc_peel_parity(dtype):
    rng = np.random.default_rng(105)
    x_nhwc = torch.tensor(rng.standard_normal((6, 16, 16, 128)) * 0.1, dtype=dtype, device="cuda")
    w = torch.tensor(rng.standard_normal((128, 64, 2, 2)) * 0.1, dtype=dtype, device="cuda")
    b = torch.tensor(rng.standard_normal((64,)) * 0.1, dtype=dtype, device="cuda")

    with torch.no_grad(), forbid_backend_fallbacks():
        # Pending NHWC->NCHW permute contiguous triggers GEMM path
        x_pending = x_nhwc.permute(0, 3, 1, 2).contiguous()
        y_fast = F.conv_transpose2d(x_pending, w, b, stride=2, padding=0)
        # Materialized NCHW takes cuDNN path
        x_mat = x_nhwc.permute(0, 3, 1, 2).contiguous()
        x_mat.sync()
        y_cudnn = F.conv_transpose2d(x_mat, w, b, stride=2, padding=0)
        tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
        np.testing.assert_allclose(y_fast.float().cpu().numpy(), y_cudnn.float().cpu().numpy(),
                                   rtol=tol, atol=tol)

        # Also verify under torch.compile capture via nn.ConvTranspose2d module
        ct_mod = torch.nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2).to(device="cuda", dtype=dtype).eval()
        ct_mod.weight.data.copy_(w)
        ct_mod.bias.data.copy_(b)

        def captured_upsample(inp):
            p = inp.reshape(6, 16, 16, 128).permute(0, 3, 1, 2).contiguous()
            return ct_mod(p)

        run = torch.compile(captured_upsample, mode="reduce-overhead")
        for _ in range(5):
            y_cap = run(x_nhwc)
        assert run.stats["graph"] > 0
        np.testing.assert_allclose(y_cap.float().cpu().numpy(), y_cudnn.float().cpu().numpy(),
                                   rtol=tol, atol=tol)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("need_weights", [False, True])
@pytest.mark.parametrize("mode", ["self", "cross"])
def test_multi_head_attention_packed_projections_parity(device, need_weights, mode):
    rng = np.random.default_rng(106)
    with torch.no_grad():
        q = torch.tensor(rng.standard_normal((24, 2, 64)) * 0.1, dtype=torch.float32, device=device)
        kv = q if mode == "self" else torch.tensor(
            rng.standard_normal((32, 2, 64)) * 0.1, dtype=torch.float32, device=device
        )
        mha = torch.nn.MultiheadAttention(64, 4, dropout=0.0).to(device).eval()

        out_packed, w_packed = mha(q, kv, kv, need_weights=need_weights)
        # Reference using separate projection weights (forces unpacked branch)
        e = 64
        w_in = mha.in_proj_weight
        out_sep, w_sep = F.multi_head_attention_forward(
            q, kv, kv, e, 4,
            None, mha.in_proj_bias, None, None, False, 0.0,
            mha.out_proj.weight, mha.out_proj.bias,
            training=False, need_weights=need_weights,
            use_separate_proj_weight=True,
            q_proj_weight=w_in[:e],
            k_proj_weight=w_in[e : 2 * e],
            v_proj_weight=w_in[2 * e :],
        )
        np.testing.assert_allclose(out_packed.cpu().numpy(), out_sep.cpu().numpy(), rtol=1e-4, atol=2e-5)
        if need_weights:
            np.testing.assert_allclose(w_packed.cpu().numpy(), w_sep.cpu().numpy(), rtol=1e-4, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_noncontiguous_rank3_bf16_linear_with_bias_parity():
    rng = np.random.default_rng(107)
    with torch.no_grad(), forbid_backend_fallbacks():
        src = torch.tensor(rng.standard_normal((2, 3, 64, 1024)) * 0.1, dtype=torch.bfloat16, device="cuda")
        w = torch.tensor(rng.standard_normal((128, 192)) * 0.1, dtype=torch.bfloat16, device="cuda")
        b = torch.tensor(rng.standard_normal((128,)) * 0.1, dtype=torch.bfloat16, device="cuda")
        x = src.permute(0, 3, 1, 2).reshape(2, 1024, 192)
        y = F.linear(x, w, b)
        x_dense = x.contiguous()
        x_dense.sync()
        y_ref = F.linear(x_dense, w, b)
        np.testing.assert_allclose(y.float().cpu().numpy(), y_ref.float().cpu().numpy(), rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_sdpa_query_scalar_scale_folding_parity(dtype):
    rng = np.random.default_rng(108)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        q_proj = torch.nn.Linear(256, 256, bias=True).to(device="cuda", dtype=dtype)
        k_proj = torch.nn.Linear(256, 256, bias=False).to(device="cuda", dtype=dtype)
        v_proj = torch.nn.Linear(256, 256, bias=True).to(device="cuda", dtype=dtype)
        scaling = 64 ** -0.5

        def whisper_like(x):
            b, s, _ = x.shape
            q = (q_proj(x) * scaling).view(b, s, 4, 64).transpose(1, 2).contiguous()
            k = k_proj(x).view(b, s, 4, 64).transpose(1, 2).contiguous()
            v = v_proj(x).view(b, s, 4, 64).transpose(1, 2).contiguous()
            return F.scaled_dot_product_attention(q, k, v, scale=1.0)

        def ref_fn(x):
            b, s, _ = x.shape
            q = q_proj(x).view(b, s, 4, 64).transpose(1, 2)
            k = k_proj(x).view(b, s, 4, 64).transpose(1, 2)
            v = v_proj(x).view(b, s, 4, 64).transpose(1, 2)
            return F.scaled_dot_product_attention(q, k, v, scale=scaling)

        x = torch.tensor(rng.standard_normal((1, 256, 256)) * 0.1, dtype=dtype, device="cuda")
        # Direct unit check that peel_query_scalar_scale folds broadcast scalar through outer .contiguous()
        q_scaled = (q_proj(x) * scaling).view(1, 256, 4, 64).transpose(1, 2).contiguous()
        pq, pscale = peel_query_scalar_scale(q_scaled, 1.0)
        assert pq is not q_scaled
        assert pscale == pytest.approx(scaling)

        expected = ref_fn(x)
        run = torch.compile(whisper_like, mode="reduce-overhead")
        for _ in range(6):
            actual = run(x)
        assert run.stats["graph"] > 0
        tol = 3e-3 if dtype == torch.float16 else 1e-4
        np.testing.assert_allclose(actual.float().cpu().numpy(), expected.float().cpu().numpy(),
                                   rtol=tol, atol=tol)

