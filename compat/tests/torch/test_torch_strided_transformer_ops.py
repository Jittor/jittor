# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Torch compat regression tests for native strided Transformer hot ops."""

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F

from _helpers import capability


def _skip_unless_cuda_compat():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA is unavailable in this build")


def _torch_graph_ops():
    return [
        line.split(",", 1)[1].split("->", 1)[0].strip()
        for line in jt.dump_all_graphs().nodes_info
        if line.startswith("Op(") and "->" in line
    ]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_short_rms_rows_use_single_round_view_kernel(dtype):
    _skip_unless_cuda_compat()
    rng = np.random.default_rng(33)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0):
        source = torch.tensor(rng.standard_normal((3, 5, 288)), dtype=dtype, device="cuda")
        weight = torch.tensor(rng.uniform(0.5, 1.5, size=256), dtype=dtype, device="cuda")
        rows = source[:, :, 7:263].transpose(0, 1)
        actual = F.rms_norm(rows, (256,), weight, 1e-5)
        assert actual._producer_name() == "code"
        expected = F.rms_norm(rows.contiguous(), (256,), weight, 1e-5)
        np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_torch_rms_and_layer_norm_on_pitched_transposed_views(dtype):
    _skip_unless_cuda_compat()
    rng = np.random.default_rng(1101)
    tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0):
        raw = np.full((2, 13, 3, 4, 128), np.nan, dtype=np.float32)
        raw[:, :, 0] = rng.standard_normal((2, 13, 4, 128)).astype(np.float32) * 0.4
        base = torch.tensor(raw, device="cuda", dtype=dtype)
        w = torch.tensor(rng.standard_normal((128,)).astype(np.float32) * 0.2 + 1.0, device="cuda", dtype=dtype)
        b = torch.tensor(rng.standard_normal((128,)).astype(np.float32) * 0.1, device="cuda", dtype=dtype)
        base.sync(); w.sync(); b.sync()

        q_view = base[:, :, 0].transpose(1, 2)
        q_dense = q_view.contiguous()
        q_view.sync(); q_dense.sync()
        assert not q_view.is_contiguous()

        # F.layer_norm via fast_layer_norm (zero-copy)
        jt.clean()
        ln_v = F.layer_norm(q_view, (128,), w, b, 1e-5)
        ln_ops = _torch_graph_ops()
        assert "fast_layer_norm" in ln_ops and "contiguous" not in ln_ops, ln_ops
        ln_v.sync()
        ln_d = F.layer_norm(q_dense, (128,), w, b, 1e-5)
        ln_d.sync()
        np.testing.assert_allclose(ln_v.float().cpu().numpy(), ln_d.float().cpu().numpy(), rtol=tol, atol=tol)

        # F.rms_norm (single-round parity + zero-copy)
        jt.clean()
        rms_v = F.rms_norm(q_view, (128,), w, 1e-6)
        rms_ops = _torch_graph_ops()
        assert "contiguous" not in rms_ops, rms_ops
        rms_v.sync()
        rms_d = F.rms_norm(q_dense, (128,), w, 1e-6)
        rms_d.sync()
        np.testing.assert_allclose(rms_v.float().cpu().numpy(), rms_d.float().cpu().numpy(), rtol=tol, atol=tol)

        # F.rms_norm on 3D pitched view (H=512 hits FOP_RMS_NORM -> fast_rms_norm directly)
        buf3 = np.full((2, 9, 528), np.nan, dtype=np.float32)
        buf3[:, :, :512] = rng.standard_normal((2, 9, 512)).astype(np.float32) * 0.3
        x3_base = torch.tensor(buf3, device="cuda", dtype=dtype)
        w512 = torch.tensor(rng.standard_normal((512,)).astype(np.float32) * 0.2 + 1.0, device="cuda", dtype=dtype)
        x3_base.sync(); w512.sync()
        x3_v = x3_base[:, :, :512]
        x3_v.sync()
        jt.clean()
        r3_v = F.rms_norm(x3_v, (512,), w512, 1e-6)
        r3_ops = _torch_graph_ops()
        assert "fast_rms_norm" in r3_ops and "contiguous" not in r3_ops, r3_ops
        r3_v.sync()
        r3_d = F.rms_norm(x3_v.contiguous(), (512,), w512, 1e-6)
        r3_d.sync()
        np.testing.assert_allclose(r3_v.float().cpu().numpy(), r3_d.float().cpu().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_torch_softmax_and_sdpa_strided_autograd_zero_copy(dtype, monkeypatch):
    _skip_unless_cuda_compat()
    from jittor.backends.cuda.kernels.nn import fused_attention_f32_cuda as f32_mod

    rng = np.random.default_rng(2202)
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-4
    B, S, H, D = 2, 64, 4, 128
    C = H * D
    vjp_hits = []
    vjp_bwd_hits = []
    orig_fwd = f32_mod._native_forward
    orig_vjp = f32_mod._native_vjp_programs

    def _spy_native_fwd(query, key, value, call):
        vjp_hits.append(tuple(query.shape))
        return orig_fwd(query, key, value, call)

    def _spy_native_vjp(*args, **kwargs):
        vjp_bwd_hits.append(len(args))
        return orig_vjp(*args, **kwargs)

    monkeypatch.setattr(f32_mod, "_native_forward", _spy_native_fwd)
    monkeypatch.setattr(f32_mod, "_native_vjp_programs", _spy_native_vjp)

    with jt.flag_scope(auto_flush_ops=0):
        # Softmax on transposed tensor + autograd
        x_np = (rng.standard_normal((2, 32, 19)) * 0.4).astype(np.float32)
        g_np = (rng.standard_normal((2, 19, 32)) * 0.2).astype(np.float32)
        x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        g = torch.tensor(g_np, device="cuda", dtype=dtype)
        x.sync(); g.sync()
        jt.clean()
        y = F.softmax(x.transpose(1, 2), dim=-1)
        sm_ops = _torch_graph_ops()
        assert "fast_softmax" in sm_ops and "contiguous" not in sm_ops, sm_ops
        loss = (y * g).sum()
        gx = torch.autograd.grad(loss, x)[0]
        gx.sync()

        xr = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        yr = F.softmax(xr.transpose(1, 2).contiguous(), dim=-1)
        gxr = torch.autograd.grad((yr * g).sum(), xr)[0]
        gxr.sync()
        np.testing.assert_allclose(y.float().cpu().numpy(), yr.float().cpu().numpy(), rtol=tol, atol=tol)
        np.testing.assert_allclose(gx.float().cpu().numpy(), gxr.float().cpu().numpy(), rtol=tol, atol=tol)

        # SDPA fwd+bwd on QKV chunk + transpose + transposed dout
        qkv_np = (rng.standard_normal((B, S, 3 * C)) * 0.2).astype(np.float32)
        go_np = (rng.standard_normal((B, S, H, D)) * 0.2).astype(np.float32)
        qkv = torch.tensor(qkv_np, device="cuda", dtype=dtype, requires_grad=True)
        go = torch.tensor(go_np, device="cuda", dtype=dtype)
        qkv.sync(); go.sync()
        q, k, v = [t.view(B, S, H, D).transpose(1, 2) for t in qkv.chunk(3, dim=-1)]
        jt.clean()
        vjp_hits.clear()
        vjp_bwd_hits.clear()
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        dq, dk, dv = torch.autograd.grad((o.transpose(1, 2) * go).sum(), (q, k, v), retain_graph=True)
        if dtype == torch.float32:
            code_nodes = [n for n in jt.dump_all_graphs().nodes_info if n.startswith("Op(") and ",code->" in n]
            sdpa_ops = _torch_graph_ops()
            dq.sync(); dk.sync(); dv.sync()
            assert len(vjp_hits) == 1, "expected native FusedAttentionF32VjpOp fwd in Torch compat"
            assert len(vjp_bwd_hits) == 1, "expected native FusedAttentionF32VjpOp bwd in Torch compat"
            assert any(":i3:o2:" in n for n in code_nodes), code_nodes
            assert any(":i6:o1:" in n for n in code_nodes), code_nodes
            assert any(":i6:o3:" in n for n in code_nodes), code_nodes
            assert "contiguous" not in sdpa_ops, sdpa_ops
        else:
            dq.sync(); dk.sync(); dv.sync()
        dqkv = torch.autograd.grad((o.transpose(1, 2) * go).sum(), qkv)[0]
        dqkv.sync()

        qkv_r = torch.tensor(qkv_np, device="cuda", dtype=dtype, requires_grad=True)
        qr, kr, vr = [t.view(B, S, H, D).transpose(1, 2).contiguous() for t in qkv_r.chunk(3, dim=-1)]
        o_r = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True)
        dqkv_r = torch.autograd.grad((o_r.transpose(1, 2).contiguous() * go).sum(), qkv_r)[0]
        dqkv_r.sync()
        np.testing.assert_allclose(o.float().cpu().numpy(), o_r.float().cpu().numpy(), rtol=tol, atol=tol)
        np.testing.assert_allclose(dqkv.float().cpu().numpy(), dqkv_r.float().cpu().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize("mode", ["rms", "layer"])
def test_torch_norm_training_routing_and_shared_storage_mutation(mode):
    _skip_unless_cuda_compat()
    rng = np.random.default_rng(3303 + (0 if mode == "rms" else 1))
    B, S, H = 2, 6, 128
    qkv_np = (rng.standard_normal((B, S, 3, H)) * 0.4).astype(np.float32)
    w_np = (rng.standard_normal((H,)) * 0.2 + 1.0).astype(np.float32)
    b_np = (rng.standard_normal((H,)) * 0.1).astype(np.float32)
    g_np = (rng.standard_normal((B, H, S)) * 0.2).astype(np.float32)
    forbidden_fast = "fast_rms_norm" if mode == "rms" else "fast_layer_norm"

    with jt.flag_scope(auto_flush_ops=0):
        for req_x, req_p in ((True, False), (False, True), (True, True)):
            qkv = torch.tensor(qkv_np, device="cuda", dtype=torch.float32, requires_grad=req_x)
            w = torch.tensor(w_np, device="cuda", dtype=torch.float32, requires_grad=req_p)
            b = torch.tensor(b_np, device="cuda", dtype=torch.float32, requires_grad=req_p)
            g = torch.tensor(g_np, device="cuda", dtype=torch.float32)
            qkv.sync(); w.sync(); b.sync(); g.sync()
            xv = qkv[:, :, 0, :]
            gt = g.transpose(1, 2)

            jt.clean()
            y = F.rms_norm(xv, (H,), w, 1e-6) if mode == "rms" else F.layer_norm(xv, (H,), w, b, 1e-5)
            ops = _torch_graph_ops()
            assert forbidden_fast not in ops, (req_x, req_p, ops)
            targets = ([qkv] if req_x else []) + ([w] if req_p else []) + ([b] if (req_p and mode == "layer") else [])
            grads = torch.autograd.grad((y * gt).sum(), targets)
            for t in (y, *grads):
                t.sync()

            xr = torch.tensor(qkv_np[:, :, 0, :].copy(), device="cuda", dtype=torch.float32, requires_grad=req_x)
            wr = torch.tensor(w_np, device="cuda", dtype=torch.float32, requires_grad=req_p)
            br = torch.tensor(b_np, device="cuda", dtype=torch.float32, requires_grad=req_p)
            yr = F.rms_norm(xr, (H,), wr, 1e-6) if mode == "rms" else F.layer_norm(xr, (H,), wr, br, 1e-5)
            r_targets = ([xr] if req_x else []) + ([wr] if req_p else []) + ([br] if (req_p and mode == "layer") else [])
            r_grads = torch.autograd.grad((yr * gt.contiguous()).sum(), r_targets)
            for t in (yr, *r_grads):
                t.sync()

            np.testing.assert_allclose(y.cpu().numpy(), yr.cpu().numpy(), rtol=1e-4, atol=1e-4)
            gi = 0
            if req_x:
                np.testing.assert_allclose(grads[0].cpu().numpy()[:, :, 0, :], r_grads[0].cpu().numpy(), rtol=1e-4, atol=1e-4)
                gi = 1
            while gi < len(grads):
                np.testing.assert_allclose(grads[gi].cpu().numpy(), r_grads[gi].cpu().numpy(), rtol=1e-4, atol=1e-4)
                gi += 1

        # Shared storage in-place mutation isolation
        with torch.no_grad():
            qkv_m = torch.tensor(qkv_np, device="cuda", dtype=torch.float32)
            w_m = torch.tensor(w_np, device="cuda", dtype=torch.float32)
            b_m = torch.tensor(b_np, device="cuda", dtype=torch.float32)
            qkv_m.sync(); w_m.sync(); b_m.sync()
            y0 = (F.rms_norm(qkv_m[:, :, 0, :], (H,), w_m, 1e-6) if mode == "rms"
                  else F.layer_norm(qkv_m[:, :, 0, :], (H,), w_m, b_m, 1e-5))
            y0_np = y0.cpu().numpy().copy()
            qkv_m[:, :, 2, :].fill_(777.0)
            y1 = (F.rms_norm(qkv_m[:, :, 0, :], (H,), w_m, 1e-6) if mode == "rms"
                  else F.layer_norm(qkv_m[:, :, 0, :], (H,), w_m, b_m, 1e-5))
            np.testing.assert_allclose(y1.cpu().numpy(), y0_np, rtol=1e-5, atol=1e-5)


def test_torch_cudnn_frontend_d64_e2e_if_available(monkeypatch):
    _skip_unless_cuda_compat()
    from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca

    if ca._library() is None:
        pytest.skip("cudnn frontend headers are unavailable in this environment")
    cudnn_hits = []
    orig_exec = ca._CudnnAttention.execute

    def _spy_cudnn_exec(self, *args, **kwargs):
        cudnn_hits.append(len(args))
        return orig_exec(self, *args, **kwargs)

    monkeypatch.setattr(ca._CudnnAttention, "execute", _spy_cudnn_exec)
    rng = np.random.default_rng(4404)
    B, S, H, D = 2, 64, 4, 64
    qkv_np = (rng.standard_normal((B, S, 3, H, D)) * 0.2).astype(np.float32)
    g_np = (rng.standard_normal((B, S, H, D)) * 0.2).astype(np.float32)
    qkv = torch.tensor(qkv_np, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.tensor(g_np, device="cuda", dtype=torch.bfloat16)
    q = qkv[:, :, 0].transpose(1, 2)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    dqkv = torch.autograd.grad((out.transpose(1, 2) * g).sum(), qkv)[0]
    dqkv.sync()
    assert len(cudnn_hits) >= 1, "expected _CudnnAttention dispatch"
    assert np.isfinite(dqkv.float().cpu().numpy()).all()
