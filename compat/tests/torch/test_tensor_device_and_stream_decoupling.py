"""Regression tests for Track 2B per-tensor device & CUDA stream decoupling (Part B).

Covers:
- Explicit CUDA tensor execution & autograd parity when global jt.flags.use_cuda == 0
- Explicit CPU tensor execution & zero CUDA allocation when global jt.flags.use_cuda == 1
- Device-mismatch fail-closed errors across fast-path ops (no silent migration)
- Native unplaced jt.Var backward compatibility with jt.flags.use_cuda
- Non-default torch.cuda.Stream execution across fast_ops, cuBLAS, cuDNN, NVRTC, and
  legacy bare-<<<>>> ops (scoped PTDS relay)
- Cross-stream Event/wait_stream ordering, tensor.record_stream SFRLAllocator safety,
  short-lived stream create/destroy stress, and cuBLAS + CUDA graph capture interop
"""

import ctypes
import gc
import os
import subprocess
import sys
import threading

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt
import jittor_utils
import jittor._core.var as _var_mod
from _helpers.capability import require_accelerator
from jittor._core.var import device_scope_like, placement_scope_like
from jittor._runtime.fallback import forbid_backend_fallbacks


# ---------------------------------------------------------------------------
# 1. Explicit CUDA tensors under global jt.flags.use_cuda == 0
# ---------------------------------------------------------------------------

def test_cuda_tensors_execute_on_cuda_when_global_use_cuda_is_zero():
    require_accelerator("cuda")
    torch.manual_seed(301)

    x_cpu = torch.randn(2, 8, 32, dtype=torch.float32)
    w_lin_cpu = torch.randn(24, 32, dtype=torch.float32)
    b_lin_cpu = torch.randn(24, dtype=torch.float32)
    w_norm_cpu = torch.randn(32, dtype=torch.float32)
    b_norm_cpu = torch.randn(32, dtype=torch.float32)
    emb_w_cpu = torch.randn(16, 32, dtype=torch.float32)
    emb_idx_cpu = torch.tensor([[1, 4, 2, 7], [0, 3, 5, 1]], dtype=torch.int64)
    conv_x_cpu = torch.randn(2, 4, 8, 8, dtype=torch.float32)
    conv_w_cpu = torch.randn(6, 4, 3, 3, dtype=torch.float32)
    a_bmm_cpu = torch.randn(3, 5, 7, dtype=torch.float32)
    b_bmm_cpu = torch.randn(3, 7, 4, dtype=torch.float32)

    # Create CUDA copies first, then force global use_cuda=0 + forbid_backend_fallbacks.
    x = x_cpu.cuda().requires_grad_(True)
    w_lin = w_lin_cpu.cuda().requires_grad_(True)
    b_lin = b_lin_cpu.cuda().requires_grad_(True)
    lin_mod = nn.Linear(32, 24).cuda()
    with torch.no_grad():
        lin_mod.weight.copy_(w_lin_cpu.cuda())
        lin_mod.bias.copy_(b_lin_cpu.cuda())
    w_norm = w_norm_cpu.cuda().requires_grad_(True)
    b_norm = b_norm_cpu.cuda().requires_grad_(True)
    emb_w = emb_w_cpu.cuda().requires_grad_(True)
    emb_idx = emb_idx_cpu.cuda()
    conv_x = conv_x_cpu.cuda().requires_grad_(True)
    conv_w = conv_w_cpu.cuda().requires_grad_(True)
    a_bmm = a_bmm_cpu.cuda().requires_grad_(True)
    b_bmm = b_bmm_cpu.cuda().requires_grad_(True)

    with jt.flag_scope(use_cuda=0), forbid_backend_fallbacks():
        y_flin = F.linear(x, w_lin, b_lin)
        y_mod = lin_mod(x)
        y_mm = torch.matmul(x, w_lin.transpose(0, 1))
        y_bmm = torch.bmm(a_bmm, b_bmm)
        y_rms = F.rms_norm(x, (32,), w_norm, 1e-6)
        y_ln = F.layer_norm(x, (32,), w_norm, b_norm, 1e-5)
        y_silu = F.silu(x)
        y_gelu = F.gelu(x)
        y_sm = F.softmax(x, dim=-1)
        y_emb = F.embedding(emb_idx, emb_w)
        y_conv = F.conv2d(conv_x, conv_w, padding=1)
        y_cat = torch.cat([y_silu, y_gelu], dim=-1)
        y_stk = torch.stack([y_rms, y_ln], dim=0)
        y_wh = torch.where(x > 0, y_silu, y_gelu)
        y_arith = (y_rms + y_ln) * 0.5
        y_gumbel = F.gumbel_softmax(y_flin, tau=1.0, hard=True)

        outputs = (
            y_flin, y_mod, y_mm, y_bmm, y_rms, y_ln, y_silu, y_gelu,
            y_sm, y_emb, y_conv, y_cat, y_stk, y_wh, y_arith, y_gumbel,
        )
        jt.sync(list(outputs))
        for out in outputs:
            assert out.device.type == "cuda"
            assert out.location() == "device"

        # Verify numerical parity vs CPU reference on key ops.
        np.testing.assert_allclose(
            y_flin.detach().cpu().numpy(),
            F.linear(x_cpu, w_lin_cpu, b_lin_cpu).numpy(),
            atol=1e-4, rtol=1e-4,
        )
        np.testing.assert_allclose(
            y_mod.detach().cpu().numpy(), y_flin.detach().cpu().numpy(), atol=1e-5
        )
        np.testing.assert_allclose(
            y_bmm.detach().cpu().numpy(),
            torch.bmm(a_bmm_cpu, b_bmm_cpu).numpy(),
            atol=1e-4, rtol=1e-4,
        )
        np.testing.assert_allclose(
            y_conv.detach().cpu().numpy(),
            F.conv2d(conv_x_cpu, conv_w_cpu, padding=1).numpy(),
            atol=1e-4, rtol=1e-4,
        )
        np.testing.assert_allclose(
            y_gumbel.detach().cpu().numpy().sum(axis=-1),
            np.ones((2, 8), dtype=np.float32),
            atol=1e-5,
        )

        # Basic-slice KV write on CUDA while global use_cuda=0 (both eager finished & lazy).
        with torch.no_grad():
            kv = torch.zeros(1, 2, 8, 16, device="cuda", dtype=torch.float32)
            kv.sync()
            upd = torch.ones(1, 2, 1, 16, device="cuda", dtype=torch.float32) * 5.0
            kv[:, :, 3:4, :] = upd
            assert kv.is_cuda and kv.is_finished and kv.location() == "device"
            assert float(kv[:, :, 3, :].sum().item()) == 5.0 * 32

        # Full autograd backward stays on CUDA while global use_cuda=0.
        loss = (
            y_flin.sum() + y_mod.sum() + y_mm.sum() + y_bmm.sum()
            + y_rms.sum() + y_ln.sum() + y_silu.sum() + y_gelu.sum()
            + y_sm.sum() + y_emb.sum() + y_conv.sum() + y_cat.sum()
            + y_stk.sum() + y_wh.sum() + y_arith.sum() + y_gumbel.sum()
        )
        loss.backward()
        for param in (x, w_lin, b_lin, w_norm, b_norm, emb_w, conv_x, conv_w, a_bmm, b_bmm):
            assert param.grad is not None
            assert param.grad.device.type == "cuda"
            assert torch.isfinite(param.grad).all().item()


# ---------------------------------------------------------------------------
# 2. Explicit CPU tensors stay on CPU under global jt.flags.use_cuda == 1
# ---------------------------------------------------------------------------

def test_cpu_tensors_stay_on_cpu_when_global_use_cuda_is_one():
    torch.manual_seed(302)
    has_cuda = bool(jt.compiler.has_cuda)
    flag_ctx = jt.flag_scope(use_cuda=1) if has_cuda else jt.flag_scope(use_cuda=0)

    with flag_ctx, forbid_backend_fallbacks():
        if has_cuda:
            torch.cuda.synchronize()
            mem_before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()

        x = torch.randn(2, 6, 16, device="cpu", dtype=torch.float32, requires_grad=True)
        w = torch.randn(12, 16, device="cpu", dtype=torch.float32, requires_grad=True)
        b = torch.randn(12, device="cpu", dtype=torch.float32, requires_grad=True)
        wn = torch.randn(16, device="cpu", dtype=torch.float32, requires_grad=True)
        bn = torch.randn(16, device="cpu", dtype=torch.float32, requires_grad=True)
        lin = nn.Linear(16, 12)

        y = (
            F.linear(x, w, b).sum()
            + lin(x).sum()
            + F.softmax(x, dim=-1).sum()
            + F.rms_norm(x, (16,), wn, 1e-6).sum()
            + F.layer_norm(x, (16,), wn, bn, 1e-5).sum()
            + F.silu(x).sum()
            + F.gumbel_softmax(F.linear(x, w, b), tau=1.0, hard=True).sum()
        )
        y.sync()
        assert y.device.type == "cpu" and y.location() == "cpu"
        y.backward()
        for t in (x, w, b, wn, bn, lin.weight):
            assert t.grad is not None
            t.grad.sync()
            assert t.grad.device.type == "cpu" and t.grad.location() == "cpu"

        # Fast-path device_scope_like / placement_scope_like context managers work cleanly.
        with device_scope_like(x), placement_scope_like(x):
            z = (x.detach() + 1.0) * 2.0
            z.sync()
            assert z.device.type == "cpu" and z.location() == "cpu"

        if has_cuda:
            torch.cuda.synchronize()
            assert torch.cuda.max_memory_allocated() == mem_before


# ---------------------------------------------------------------------------
# 3. Device mismatch errors fail closed & native unplaced jt.Var compatibility
# ---------------------------------------------------------------------------

def test_device_mismatch_raises_and_native_unplaced_var_follows_use_cuda():
    require_accelerator("cuda")
    x_cpu = torch.randn(2, 16, device="cpu")
    x_cuda = torch.randn(2, 16, device="cuda")
    w_cpu = torch.randn(8, 16, device="cpu")
    w_cuda = torch.randn(8, 16, device="cuda")
    wn_cpu = torch.ones(16, device="cpu")
    bn_cuda = torch.zeros(16, device="cuda")
    conv_x_cuda = torch.randn(1, 4, 6, 6, device="cuda")
    conv_w_cpu = torch.randn(4, 4, 3, 3, device="cpu")
    a_bmm_cuda = torch.randn(2, 4, 8, device="cuda")
    b_bmm_cpu = torch.randn(2, 8, 4, device="cpu")

    for use_cuda in (0, 1):
        with jt.flag_scope(use_cuda=use_cuda):
            with pytest.raises(RuntimeError):
                _ = F.linear(x_cuda, w_cpu)
            with pytest.raises(RuntimeError):
                _ = F.layer_norm(x_cuda, (16,), wn_cpu, bn_cuda)
            with pytest.raises(RuntimeError):
                _ = F.rms_norm(x_cuda, (16,), wn_cpu)
            with pytest.raises(RuntimeError):
                _ = F.conv2d(conv_x_cuda, conv_w_cpu)
            with pytest.raises(RuntimeError):
                _ = torch.bmm(a_bmm_cuda, b_bmm_cpu)
            with pytest.raises(RuntimeError):
                _ = torch.matmul(x_cuda, w_cpu.transpose(0, 1))
            with pytest.raises(RuntimeError):
                _ = x_cuda + x_cpu

    # Backward compatibility: native unplaced jt.Var still follows jt.flags.use_cuda.
    with jt.flag_scope(use_cuda=0):
        v_cpu = jt.array([1.0, 2.0, 3.0]) + 1.0
        v_cpu.sync()
        assert v_cpu.location() == "cpu"
        np.testing.assert_array_equal(v_cpu.numpy(), [2.0, 3.0, 4.0])

    with jt.flag_scope(use_cuda=1):
        v_cuda = jt.array([1.0, 2.0, 3.0]) + 1.0
        v_cuda.sync()
        assert v_cuda.location() == "device"
        np.testing.assert_array_equal(v_cuda.numpy(), [2.0, 3.0, 4.0])


# ---------------------------------------------------------------------------
# 4. Non-default CUDA streams: multi-op correctness, legacy PTDS relay & events
# ---------------------------------------------------------------------------

def test_non_default_stream_ops_legacy_ptds_relay_and_events():
    require_accelerator("cuda")
    torch.manual_seed(304)
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    default_s = torch.cuda.default_stream()

    x = torch.randn(4, 32, 64, device="cuda", dtype=torch.float32)
    w = torch.randn(64, 64, device="cuda", dtype=torch.float32)
    wn = torch.randn(64, device="cuda", dtype=torch.float32)
    conv_x = torch.randn(2, 4, 8, 8, device="cuda", dtype=torch.float32)
    conv_w = torch.randn(6, 4, 3, 3, device="cuda", dtype=torch.float32)
    kv = torch.zeros(1, 2, 8, 16, device="cuda", dtype=torch.float32)
    kv_in = torch.randn(1, 2, 1, 16, device="cuda", dtype=torch.float32)
    default_s.synchronize()

    # Reference outputs on default stream.
    with torch.no_grad():
        ref_mm = torch.matmul(x, w)
        ref_rms = F.rms_norm(ref_mm, (64,), wn, 1e-6)
        ref_silu = F.silu(ref_rms)
        ref_sm = F.softmax(ref_silu, dim=-1)
        ref_conv = F.conv2d(conv_x, conv_w, padding=1)
        ref_cumsum = torch.cumsum(ref_silu, dim=-1) + 1.0
        ref_rep = kv_in.unsqueeze(2).expand(1, 2, 3, 1, 16).reshape(1, 6, 1, 16)
    default_s.synchronize()

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_mid = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    try:
        with torch.no_grad():
            with torch.cuda.stream(s1):
                ev_start.record(s1)
                mm1 = torch.matmul(x, w)
                rms1 = F.rms_norm(mm1, (64,), wn, 1e-6)
                silu1 = F.silu(rms1)
                sm1 = F.softmax(silu1, dim=-1)
                conv1 = F.conv2d(conv_x, conv_w, padding=1)
                # Legacy bare-<<<>>> / non-whitelisted op inside user stream (scoped PTDS relay)
                # chained back into stream-native add on s1.
                cs1 = torch.cumsum(silu1, dim=-1) + 1.0
                # Basic-slice KV write & strided GQA reshape on user stream.
                kv[:, :, 2:3, :] = kv_in
                rep1 = kv[:, :, 2:3, :].unsqueeze(2).expand(1, 2, 3, 1, 16).reshape(1, 6, 1, 16)
                ev_mid.record(s1)

            # Chain s2 -> wait_event(ev_mid) -> modify on s2 -> ev_end -> wait on default stream.
            s2.wait_event(ev_mid)
            with torch.cuda.stream(s2):
                out2 = sm1 * 2.0 + 0.5
                ev_end.record(s2)

            default_s.wait_event(ev_end)
            s1.synchronize()
            s2.synchronize()

        assert ev_start.elapsed_time(ev_end) >= 0.0
        np.testing.assert_allclose(mm1.cpu().numpy(), ref_mm.cpu().numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(rms1.cpu().numpy(), ref_rms.cpu().numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(silu1.cpu().numpy(), ref_silu.cpu().numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(sm1.cpu().numpy(), ref_sm.cpu().numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(conv1.cpu().numpy(), ref_conv.cpu().numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(cs1.cpu().numpy(), ref_cumsum.cpu().numpy(), atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(rep1.cpu().numpy(), ref_rep.cpu().numpy(), atol=1e-5)
        np.testing.assert_allclose(
            out2.cpu().numpy(), (ref_sm * 2.0 + 0.5).cpu().numpy(), atol=1e-4, rtol=1e-4
        )
    finally:
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 5. SFRLAllocator record_stream safety, stream destroy stress & CUDA graph interop
# ---------------------------------------------------------------------------

def test_record_stream_allocator_safety_and_stream_lifecycle_stress():
    require_accelerator("cuda")
    default_s = torch.cuda.default_stream()
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()

    try:
        with torch.no_grad():
            # Cross-stream recycling stress: produce buffer on s1, consume on s2 with
            # record_stream(s2), free on s1 immediately and allocate same-sized buffers on s1
            # and default stream -> s2 must never read clobbered memory!
            n = 1024 * 1024
            for step in range(8):
                val = float(step + 1)
                with torch.cuda.stream(s1):
                    buf = torch.full((n,), val, device="cuda", dtype=torch.float32)
                    ev = s1.record_event()
                s2.wait_event(ev)
                with torch.cuda.stream(s2):
                    # Chain several ops so s2 holds buf across host free + reallocation.
                    acc = buf
                    for _ in range(4):
                        acc = F.silu(acc) + 0.25
                buf.record_stream(s2)
                del buf
                with torch.cuda.stream(s1):
                    clobber1 = torch.full((n,), -999.0, device="cuda", dtype=torch.float32)
                clobber0 = torch.full((n,), -777.0, device="cuda", dtype=torch.float32)
                s2.synchronize()
                s1.synchronize()
                expected_scalar = val
                for _ in range(4):
                    expected_scalar = (expected_scalar / (1.0 + np.exp(-expected_scalar))) + 0.25
                got = acc.cpu().numpy()
                np.testing.assert_allclose(got[0], expected_scalar, atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(got[-1], expected_scalar, atol=1e-4, rtol=1e-4)
                assert float(clobber1[0].item()) == -999.0
                assert float(clobber0[0].item()) == -777.0

            # Stream create / use / destroy stress (per-stream cuBLAS handles + cuDNN plan teardown).
            a = torch.randn(32, 64, device="cuda", dtype=torch.float32)
            b = torch.randn(64, 32, device="cuda", dtype=torch.float32)
            cx = torch.randn(1, 4, 8, 8, device="cuda", dtype=torch.float32)
            cw = torch.randn(4, 4, 3, 3, device="cuda", dtype=torch.float32)
            ref_ab = torch.matmul(a, b).cpu().numpy()
            ref_c = F.conv2d(cx, cw, padding=1).cpu().numpy()
            default_s.synchronize()

            for _ in range(20):
                tmp_s = torch.cuda.Stream()
                with torch.cuda.stream(tmp_s):
                    r_ab = torch.matmul(a, b)
                    r_c = F.conv2d(cx, cw, padding=1)
                    r_act = F.silu(r_ab)
                tmp_s.synchronize()
                np.testing.assert_allclose(r_ab.cpu().numpy(), ref_ab, atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(r_c.cpu().numpy(), ref_c, atol=1e-4, rtol=1e-4)
                assert r_act.shape == (32, 32)
                del tmp_s
            gc.collect()
    finally:
        torch.cuda.set_stream(default_s)


def test_cublas_user_streams_and_cuda_graph_capture_interop():
    require_accelerator("cuda")
    torch.manual_seed(305)
    default_s = torch.cuda.default_stream()
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()

    a = torch.randn(16, 64, device="cuda", dtype=torch.float32)
    b = torch.randn(64, 32, device="cuda", dtype=torch.float32)
    ref = (a.cpu().numpy() @ b.cpu().numpy())

    def graph_fn(x, y):
        return F.silu(torch.matmul(x, y))

    try:
        with torch.no_grad(), jt.flag_scope(backend_fallback="error", auto_graph_replay=0):
            # 1. Run cuBLAS on user stream s1 before CUDA graph capture.
            with torch.cuda.stream(s1):
                pre = torch.matmul(a, b)
            s1.synchronize()
            np.testing.assert_allclose(pre.cpu().numpy(), ref, atol=1e-4, rtol=1e-4)

            # 2. Capture & replay a CUDA graph executing cuBLAS on graph capture stream.
            compiled = torch.compile(graph_fn, mode="reduce-overhead", dynamic=False)
            jt.sync([a, b], device_sync=True)
            for _ in range(6):
                g_out = compiled(a, b)
                g_out.sync()
            assert compiled.stats["graph"] > 0
            ref_silu = ref / (1.0 + np.exp(-ref))
            np.testing.assert_allclose(g_out.cpu().numpy(), ref_silu, atol=1e-4, rtol=1e-4)

            # 3. Run cuBLAS on user stream s2 after CUDA graph capture/replay.
            with torch.cuda.stream(s2):
                post = torch.matmul(a, b)
            s2.synchronize()
            np.testing.assert_allclose(post.cpu().numpy(), ref, atol=1e-4, rtol=1e-4)
    finally:
        torch.cuda.set_stream(default_s)


def test_strided_views_var_storage_and_strided_cublas_on_user_streams():
    require_accelerator("cuda")
    torch.manual_seed(306)
    default_s = torch.cuda.default_stream()
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()

    # Non-zero offset slices, transposed views, and zero-copy unsqueeze/expand views
    # keep VarStorage alive after deleting the owner and run strided GEMM/BMM cleanly
    # on non-default user streams and under global use_cuda=0.
    base_a = torch.randn(4, 32, 48, device="cuda", dtype=torch.float32)
    base_b = torch.randn(4, 64, 48, device="cuda", dtype=torch.float32)
    ref_a = base_a[:, 8:24, 16:48].cpu().numpy()
    ref_b = base_b[:, 16:48, 16:48].transpose(1, 2).cpu().numpy()
    ref_bmm = np.matmul(ref_a, ref_b)
    ref_gemm = np.matmul(ref_a[0], ref_b[0])

    a_view = base_a[:, 8:24, 16:48]
    b_view = base_b[:, 16:48, 16:48].transpose(1, 2)
    # Zero-copy unsqueeze -> expand over strided slice must retain VarStorage after base deletion.
    gqa_view = a_view.unsqueeze(1).expand(4, 2, 16, 32)
    a_ptr = a_view.data_ptr()
    assert gqa_view.data_ptr() == a_ptr
    del base_a, base_b
    gc.collect()
    default_s.synchronize()

    try:
        with torch.no_grad(), jt.flag_scope(use_cuda=0), forbid_backend_fallbacks():
            with torch.cuda.stream(s1):
                out_gemm = torch.matmul(a_view[0], b_view[0])
                out_bmm = torch.bmm(a_view, b_view)
            with torch.cuda.stream(s2):
                out_gqa = gqa_view.reshape(8, 16, 32)
            s1.synchronize()
            s2.synchronize()

        assert out_gemm.is_cuda and out_bmm.is_cuda and out_gqa.is_cuda
        np.testing.assert_allclose(out_gemm.cpu().numpy(), ref_gemm, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(out_bmm.cpu().numpy(), ref_bmm, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(
            out_gqa.cpu().numpy(), np.repeat(ref_a, 2, axis=0), atol=1e-5
        )
    finally:
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 6. P0-1: CUDA graph replay (fast, ordinary, host-prefix/step) inside user stream
# ---------------------------------------------------------------------------

def test_cuda_graph_replay_inside_user_stream_ordering():
    require_accelerator("cuda")
    torch.manual_seed(307)
    default_s = torch.cuda.default_stream()
    s1 = torch.cuda.Stream()

    w1 = torch.randn(64, 64, device="cuda", dtype=torch.float32)
    w2 = torch.randn(64, 64, device="cuda", dtype=torch.float32)
    w1_np = w1.cpu().numpy()
    w2_np = w2.cpu().numpy()

    class _ReplayBlock(nn.Module):
        def __init__(self, weight_a, weight_b):
            super().__init__()
            self.register_buffer("wa", weight_a)
            self.register_buffer("wb", weight_b)

        def forward(self, x):
            return F.silu(torch.matmul(x, self.wa)) + torch.matmul(x, self.wb)

    class _StatefulReplayBlock(nn.Module):
        def __init__(self, weight_a):
            super().__init__()
            self.register_buffer("wa", weight_a)
            self.register_buffer("acc", torch.zeros(16, 64, device="cuda", dtype=torch.float32))

        def forward(self, x):
            y = F.silu(torch.matmul(x, self.wa)) + self.acc
            self.acc.copy_(y * 0.125)
            return y

    def _np_silu(arr):
        return arr / (1.0 + np.exp(-arr))

    block = _ReplayBlock(w1, w2)
    x_init = torch.randn(16, 64, device="cuda", dtype=torch.float32)
    default_s.synchronize()

    try:
        with torch.no_grad(), jt.flag_scope(backend_fallback="error", auto_graph_replay=0):
            # 1. torch.compile(reduce-overhead) fast + ordinary replay captured on default stream,
            #    then replayed INSIDE active user stream s1 with changing async inputs.
            def _compiled_fn(x):
                return block(x)

            compiled = torch.compile(_compiled_fn, mode="reduce-overhead", dynamic=False)
            jt.sync([x_init, w1, w2], device_sync=True)
            for _ in range(5):
                _ = compiled(x_init)
            assert compiled.stats["graph"] > 0
            default_s.synchronize()

            # 2. Explicit jt.graph_replay replayed inside active user stream s1.
            explicit_rep = jt.graph_replay(block, x_init)
            for _ in range(4):
                _ = explicit_rep(x_init)
            assert explicit_rep.stats["graph"] > 0
            default_s.synchronize()

            # 3. Stateful / step replay (with in-place buffer update) replayed inside s1.
            stateful = _StatefulReplayBlock(w1)

            def _step_fn(x):
                return stateful(x)

            step_compiled = torch.compile(_step_fn, mode="reduce-overhead", dynamic=False)
            for _ in range(5):
                _ = step_compiled(x_init)
            default_s.synchronize()
            acc_ref = stateful.acc.cpu().numpy().copy()

            # Replay ALL THREE inside user stream s1 with changing inputs produced async on s1,
            # followed by downstream consumer on s1; sync ONLY s1 (never default_s!).
            compiled_graphs_before = int(compiled.stats["graph"])
            explicit_graphs_before = int(explicit_rep.stats["graph"])
            step_graphs_before = int(step_compiled.stats["graph"])
            assert step_graphs_before > 0
            for step_i in range(6):
                base_val = float(step_i + 1) * 0.25
                base_np = np.full((16, 64), base_val, dtype=np.float32)
                in_np = base_np * 1.5 + 0.1
                expected = (_np_silu(in_np @ w1_np) + (in_np @ w2_np)) * 2.0 + 0.5
                with torch.cuda.stream(s1):
                    src = torch.full((16, 64), base_val, device="cuda", dtype=torch.float32)
                    dyn_in = src * 1.5 + 0.1
                    dyn_in.sync(False, False)
                    out_fast = compiled(dyn_in) * 2.0 + 0.5
                    out_explicit = explicit_rep(dyn_in) * 2.0 + 0.5
                    out_step = step_compiled(dyn_in) + 1.0
                s1.synchronize()
                np.testing.assert_allclose(out_fast.cpu().numpy(), expected, atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(out_explicit.cpu().numpy(), expected, atol=1e-4, rtol=1e-4)
                step_y_ref = _np_silu(in_np @ w1_np) + acc_ref
                acc_ref = step_y_ref * 0.125
                np.testing.assert_allclose(
                    out_step.cpu().numpy(), step_y_ref + 1.0, atol=1e-4, rtol=1e-4
                )
            # Positively verify all three replay paths actually executed CUDA graphs
            # inside the user stream (rather than falling back to eager).
            assert int(compiled.stats["graph"]) > compiled_graphs_before
            assert int(explicit_rep.stats["graph"]) > explicit_graphs_before
            assert int(step_compiled.stats["graph"]) > step_graphs_before
    finally:
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 7. P0-2 + P1-2: record_stream(default_stream), pending tensor, and event retirement
# ---------------------------------------------------------------------------

def test_record_stream_default_stream_protection_and_event_retirement():
    require_accelerator("cuda")
    default_s = torch.cuda.default_stream()
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()

    try:
        with torch.no_grad():
            # A. Exact P0-2 scenario: allocate x on user stream s1, delay heavy read on
            #    default stream D, call x.record_stream(D), free x, immediately allocate
            #    identical-size clobber on s1 -> must NOT reuse x's block while D is busy,
            #    and D's read must stay completely uncorrupted!
            n = 1024 * 1024  # 4 MiB
            heavy_a = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
            heavy_b = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
            # Warm up GEMM, silu, fill_, and allocator pools so cold JIT/cuBLAS init
            # cannot implicitly synchronize D before x.record_stream(default_s) runs.
            _warm_mm = torch.matmul(heavy_a, heavy_b)
            _warm_act = F.silu(torch.full((n,), 1.0, device="cuda", dtype=torch.float32)) + 0.125
            with torch.cuda.stream(s1):
                _w1 = torch.empty((n,), device="cuda", dtype=torch.float32)
                _w2 = torch.empty((n,), device="cuda", dtype=torch.float32)
                _w1.fill_(1.0)
                _w2.fill_(2.0)
                jt.sync([_w1, _w2], False, False)
            del _warm_mm, _warm_act, _w1, _w2
            torch.cuda.synchronize()

            for step in range(4):
                val = float(step + 2) * 0.5
                with torch.cuda.stream(s1):
                    x = torch.empty((n,), device="cuda", dtype=torch.float32)
                    x.fill_(val)
                    x.sync(False, False)
                    x_ptr = x.data_ptr()
                    ev = s1.record_event()
                default_s.wait_event(ev)
                # Launch 32 real 4096x4096 GEMMs asynchronously on D (reusing cached
                # output buffers) before reading x; explicit `assert not default_s.query()`
                # below verifies D is still in-flight when s1 frees x and allocates clobber.
                for _ in range(32):
                    busy_out = torch.matmul(heavy_a, heavy_b)
                    busy_out.sync(False, False)
                acc = x
                for _ in range(8):
                    acc = F.silu(acc) + 0.125
                acc.sync(False, False)
                assert not default_s.query()
                x.record_stream(default_s)
                del x
                with torch.cuda.stream(s1):
                    clobber = torch.empty((n,), device="cuda", dtype=torch.float32)
                    clobber.fill_(-999.0)
                    clobber.sync(False, False)
                    assert not default_s.query()
                    clobber_ptr = clobber.data_ptr()
                assert clobber_ptr != x_ptr
                default_s.synchronize()
                s1.synchronize()
                expected = val
                for _ in range(8):
                    expected = (expected / (1.0 + np.exp(-expected))) + 0.125
                got = acc.cpu().numpy()
                np.testing.assert_allclose(got[0], expected, atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(got[-1], expected, atol=1e-4, rtol=1e-4)
                assert float(clobber[0].item()) == -999.0
                del busy_out, acc, clobber

            # B. P1-2: Event-fenced retirement without device-wide sync (S1 -> S2).
            with torch.cuda.stream(s1):
                blk = torch.full((n,), 1.5, device="cuda", dtype=torch.float32)
                blk_ptr = blk.data_ptr()
                ev_s1 = s1.record_event()
            s2.wait_event(ev_s1)
            with torch.cuda.stream(s2):
                out_s2 = blk * 2.0 + 1.0
            blk.record_stream(s2)
            del blk
            # Wait ONLY on s1 and s2 (NO torch.cuda.synchronize() device-wide sync!).
            s2.synchronize()
            s1.synchronize()
            assert float(out_s2[0].item()) == 4.0
            del out_s2
            # Retired block must now be reusable on s1 without leaking until device sync.
            reused = False
            held_probes = []
            with torch.cuda.stream(s1):
                for _ in range(4):
                    probe = torch.empty((n,), device="cuda", dtype=torch.float32)
                    if probe.data_ptr() == blk_ptr:
                        reused = True
                        break
                    held_probes.append(probe)
            s1.synchronize()
            assert reused
            del held_probes

            # C. P1-2: record_stream() on a pending (unfinished) CUDA tensor materializes cleanly.
            with jt.flag_scope(auto_flush_ops=0, async_flush_ops=0):
                with torch.cuda.stream(s1):
                    base_p = torch.full((4096,), 3.0, device="cuda", dtype=torch.float32)
                    pending = base_p + 2.0
                    assert not pending.is_finished
                    pending.record_stream(default_s)
                    assert pending.is_finished
                    ev_p = s1.record_event()
                default_s.wait_event(ev_p)
                res_p = pending * 4.0
                del pending
                default_s.synchronize()
                s1.synchronize()
                np.testing.assert_allclose(res_p.cpu().numpy(), 20.0, atol=1e-5)
    finally:
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 8. P0-5: Shared CUDA scratch cross-stream safety (nonzero, unique, linalg, SDPA)
# ---------------------------------------------------------------------------

def test_shared_cuda_scratch_cross_stream_nonzero_linalg_and_sdpa():
    require_accelerator("cuda")
    torch.manual_seed(308)
    default_s = torch.cuda.default_stream()
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()

    # Prepare inputs for 3D nonzero (async k_unravel_coords over scratch), unique,
    # masked_select, large 128x128 det/slogdet (N > 108 scratch threshold), and FlashDecoding SDPA.
    nz_a = (torch.rand(8, 16, 32, device="cuda") > 0.7).to(torch.float32)
    nz_b = (torch.rand(8, 16, 32, device="cuda") > 0.6).to(torch.float32)
    u_a = torch.randint(0, 64, (4096,), device="cuda", dtype=torch.int64)
    u_b = torch.randint(0, 64, (4096,), device="cuda", dtype=torch.int64)
    ms_x = torch.randn(4096, device="cuda", dtype=torch.float32)
    ms_m = ms_x > 0.25

    eye = torch.eye(128, device="cuda", dtype=torch.float32)
    mat_d = eye * 2.5 + torch.randn(128, 128, device="cuda", dtype=torch.float32) * 0.02
    mat_s1 = eye * 1.8 + torch.randn(128, 128, device="cuda", dtype=torch.float32) * 0.02
    mat_s2 = eye * 3.1 + torch.randn(128, 128, device="cuda", dtype=torch.float32) * 0.02
    rhs_s1 = torch.randn(128, 4, device="cuda", dtype=torch.float32)

    q1 = torch.randn(1, 4, 1, 128, device="cuda", dtype=torch.float16)
    k1 = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.float16)
    v1 = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.float16)
    q2 = torch.randn(1, 4, 1, 128, device="cuda", dtype=torch.float16)
    k2 = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.float16)
    v2 = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.float16)
    default_s.synchronize()

    # Serial reference results on default stream.
    with torch.no_grad():
        ref_nz_a = torch.nonzero(nz_a).cpu().numpy()
        ref_nz_b = torch.nonzero(nz_b).cpu().numpy()
        ref_u_a = torch.unique(u_a).cpu().numpy()
        ref_u_b = torch.unique(u_b).cpu().numpy()
        ref_ms = torch.masked_select(ms_x, ms_m).cpu().numpy()
        ref_sign_d, ref_ld_d = torch.linalg.slogdet(mat_d)
        ref_sign_d, ref_ld_d = float(ref_sign_d.item()), float(ref_ld_d.item())
        ref_sign_1, ref_ld_1 = torch.linalg.slogdet(mat_s1)
        ref_sign_1, ref_ld_1 = float(ref_sign_1.item()), float(ref_ld_1.item())
        ref_sign_2, ref_ld_2 = torch.linalg.slogdet(mat_s2)
        ref_sign_2, ref_ld_2 = float(ref_sign_2.item()), float(ref_ld_2.item())
        ref_solve = torch.linalg.solve(mat_s1, rhs_s1).cpu().numpy()
        ref_sdpa1 = F.scaled_dot_product_attention(q1, k1, v1).cpu().float().numpy()
        ref_sdpa2 = F.scaled_dot_product_attention(q2, k2, v2).cpu().float().numpy()
    default_s.synchronize()

    try:
        with torch.no_grad():
            for _ in range(6):
                # Interleave PTDS large slogdet + user-stream nonzero/unique/linalg/SDPA
                # with NO intervening host syncs to stress shared scratch event handoff.
                sign_d, ld_d = torch.linalg.slogdet(mat_d)
                with torch.cuda.stream(s1):
                    out_nz_a = torch.nonzero(nz_a)
                    out_u_a = torch.unique(u_a)
                    sign_1, ld_1 = torch.linalg.slogdet(mat_s1)
                    out_solve = torch.linalg.solve(mat_s1, rhs_s1)
                    out_sdpa1 = F.scaled_dot_product_attention(q1, k1, v1)
                with torch.cuda.stream(s2):
                    out_nz_b = torch.nonzero(nz_b)
                    out_u_b = torch.unique(u_b)
                    out_ms = torch.masked_select(ms_x, ms_m)
                    sign_2, ld_2 = torch.linalg.slogdet(mat_s2)
                    out_sdpa2 = F.scaled_dot_product_attention(q2, k2, v2)
                default_s.synchronize()
                s1.synchronize()
                s2.synchronize()

                np.testing.assert_array_equal(out_nz_a.cpu().numpy(), ref_nz_a)
                np.testing.assert_array_equal(out_nz_b.cpu().numpy(), ref_nz_b)
                np.testing.assert_array_equal(out_u_a.cpu().numpy(), ref_u_a)
                np.testing.assert_array_equal(out_u_b.cpu().numpy(), ref_u_b)
                np.testing.assert_allclose(out_ms.cpu().numpy(), ref_ms, atol=1e-6)
                np.testing.assert_allclose(float(sign_d.item()), ref_sign_d, atol=1e-5)
                np.testing.assert_allclose(float(ld_d.item()), ref_ld_d, atol=1e-3, rtol=1e-3)
                np.testing.assert_allclose(float(sign_1.item()), ref_sign_1, atol=1e-5)
                np.testing.assert_allclose(float(ld_1.item()), ref_ld_1, atol=1e-3, rtol=1e-3)
                np.testing.assert_allclose(float(sign_2.item()), ref_sign_2, atol=1e-5)
                np.testing.assert_allclose(float(ld_2.item()), ref_ld_2, atol=1e-3, rtol=1e-3)
                np.testing.assert_allclose(out_solve.cpu().numpy(), ref_solve, atol=1e-3, rtol=1e-3)
                np.testing.assert_allclose(out_sdpa1.cpu().float().numpy(), ref_sdpa1, atol=2e-2, rtol=2e-2)
                np.testing.assert_allclose(out_sdpa2.cpu().float().numpy(), ref_sdpa2, atol=2e-2, rtol=2e-2)
    finally:
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 9. P0-6: Eager scalar materialization & binary ops on active user stream
# ---------------------------------------------------------------------------

def test_eager_scalar_arithmetic_on_user_stream_ordering():
    require_accelerator("cuda")
    default_s = torch.cuda.default_stream()
    s1 = torch.cuda.Stream()
    busy_a = torch.randn(512, 512, device="cuda", dtype=torch.float32)
    busy_b = torch.randn(512, 512, device="cuda", dtype=torch.float32)
    default_s.synchronize()

    try:
        with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, async_flush_ops=0):
            for i in range(1, 10):
                # Keep default stream busy so a mis-routed PTDS fill_scalar would race with s1.
                _ = torch.matmul(busy_a, busy_b)
                with torch.cuda.stream(s1):
                    fin_scalar = torch.full((1,), float(i) * 0.5, device="cuda", dtype=torch.float32)
                    fin_scalar.sync(False, False)
                    assert fin_scalar.is_finished
                    # Pending host-constant broadcast on CUDA: hits extract_pending_host_f32
                    # + cuda_tier0_fill_scalar + cuda_fast_binary_f32 on s1.
                    pending_const = torch.full((1,), float(i) * 2.0, device="cuda", dtype=torch.float32)
                    assert not pending_const.is_finished
                    sum_sc = fin_scalar + pending_const
                    assert sum_sc.is_finished
                    # Scalar arithmetic chain on s1.
                    vec = torch.full((128,), float(i), device="cuda", dtype=torch.float32)
                    vec.sync(False, False)
                    out_v = (vec + sum_sc) * 0.5
                s1.synchronize()
                expected_sc = float(i) * 0.5 + float(i) * 2.0
                np.testing.assert_allclose(sum_sc.cpu().numpy(), [expected_sc], atol=1e-5)
                np.testing.assert_allclose(
                    out_v.cpu().numpy(),
                    np.full((128,), (float(i) + expected_sc) * 0.5, dtype=np.float32),
                    atol=1e-5,
                )
        default_s.synchronize()
    finally:
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 10. P1-5: ExternalStream cuBLAS lifecycle & multi-GPU placement/teardown
# ---------------------------------------------------------------------------

def test_external_stream_cublas_lifecycle_and_multigpu_placement():
    require_accelerator("cuda")
    torch.manual_seed(310)
    default_s = torch.cuda.default_stream()
    driver = ctypes.CDLL("libcuda.so.1")

    a = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    b = torch.randn(64, 32, device="cuda", dtype=torch.float32)
    w = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    ref_mm = torch.matmul(a, b).cpu().numpy()
    ref_lin = F.linear(a, w).cpu().numpy()
    default_s.synchronize()

    # 1. Repeated create/use/destroy of non-owning ExternalStreams running cuBLAS & eager linear:
    #    must reuse bounded per-device handle cleanly without leaking or crashing on address reuse.
    try:
        with torch.no_grad():
            for _ in range(50):
                raw_ptr = ctypes.c_void_p()
                assert driver.cuStreamCreate(ctypes.byref(raw_ptr), 1) == 0
                try:
                    ext_s = torch.cuda.ExternalStream(raw_ptr.value)
                    with torch.cuda.stream(ext_s):
                        mm_out = torch.matmul(a, b)
                        lin_out = F.linear(a, w)
                        act_out = F.silu(mm_out)
                    ext_s.synchronize()
                    np.testing.assert_allclose(mm_out.cpu().numpy(), ref_mm, atol=1e-4, rtol=1e-4)
                    np.testing.assert_allclose(lin_out.cpu().numpy(), ref_lin, atol=1e-4, rtol=1e-4)
                    assert act_out.shape == (32, 32)
                    del ext_s
                finally:
                    assert driver.cuStreamDestroy_v2(raw_ptr) == 0
    finally:
        torch.cuda.set_stream(default_s)

    # 2. Multi-GPU placement, cross-device mismatch errors, per-device user/external
    #    stream cuBLAS, and clean multi-device process teardown (runs when >= 2 GPUs exist).
    if torch.cuda.device_count() >= 2:
        x0 = torch.randn(16, 32, device="cuda:0", dtype=torch.float32)
        w0 = torch.randn(24, 32, device="cuda:0", dtype=torch.float32)
        x1 = torch.randn(16, 32, device="cuda:1", dtype=torch.float32)
        w1 = torch.randn(24, 32, device="cuda:1", dtype=torch.float32)
        ref0 = F.linear(x0.cpu(), w0.cpu()).numpy()
        ref1 = F.linear(x1.cpu(), w1.cpu()).numpy()

        with torch.no_grad(), jt.flag_scope(use_cuda=0), forbid_backend_fallbacks():
            y0 = F.linear(x0, w0)
            y1 = F.linear(x1, w1)
            assert y0.device == torch.device("cuda:0")
            assert y1.device == torch.device("cuda:1")
            np.testing.assert_allclose(y0.cpu().numpy(), ref0, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(y1.cpu().numpy(), ref1, atol=1e-4, rtol=1e-4)
            with pytest.raises(RuntimeError):
                _ = F.linear(x0, w1)
            with pytest.raises(RuntimeError):
                _ = x0 + x1

        s_dev0 = torch.cuda.Stream(device=0)
        s_dev1 = torch.cuda.Stream(device=1)
        try:
            with torch.no_grad():
                with torch.cuda.device(0), torch.cuda.stream(s_dev0):
                    r0 = F.linear(x0, w0)
                with torch.cuda.device(1), torch.cuda.stream(s_dev1):
                    r1 = F.linear(x1, w1)
                s_dev0.synchronize()
                s_dev1.synchronize()
                np.testing.assert_allclose(r0.cpu().numpy(), ref0, atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(r1.cpu().numpy(), ref1, atol=1e-4, rtol=1e-4)
        finally:
            torch.cuda.set_device(0)
            torch.cuda.set_stream(default_s)

        # Clean multi-device cuBLAS + user-stream teardown in an isolated child process.
        child_code = (
            "import torch, torch.nn.functional as F\n"
            "for dev in (0, 1):\n"
            "    s = torch.cuda.Stream(device=dev)\n"
            "    x = torch.randn(16, 32, device=f'cuda:{dev}')\n"
            "    w = torch.randn(24, 32, device=f'cuda:{dev}')\n"
            "    with torch.cuda.device(dev), torch.cuda.stream(s):\n"
            "        y = F.linear(x, w)\n"
            "        z = torch.matmul(x, w.t())\n"
            "    s.synchronize()\n"
            "    assert y.device.index == dev and z.device.index == dev\n"
            "print('MULTIGPU_TEARDOWN_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert "MULTIGPU_TEARDOWN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 11. P1-8: Transactional placement_scope_like & device_scope_like on __enter__ error
# ---------------------------------------------------------------------------

def test_placement_and_device_scope_transactional_on_enter_error(monkeypatch):
    cur_p, set_p, reset_p, set_c, restore_c, cur_dev_fn, flags_obj = (
        _var_mod._get_scope_core_funcs()
    )
    ref_tensor = torch.zeros(4, device="cpu")
    prev_ambient = cur_p()
    prev_dev = int(cur_dev_fn())

    # 1. placement_scope_like: fail during set_c after set_p succeeded -> reset_p must run.
    reset_calls = []

    def _tracked_reset(tok):
        reset_calls.append(tok)
        return reset_p(tok)

    def _boom_set_c(_backend, _dev):
        raise RuntimeError("injected set_c failure")

    monkeypatch.setattr(
        _var_mod,
        "_SCOPE_CORE_FUNCS",
        (cur_p, set_p, _tracked_reset, _boom_set_c, restore_c, cur_dev_fn, flags_obj),
    )
    with pytest.raises(RuntimeError, match="injected set_c failure"):
        with placement_scope_like(ref_tensor, prefer_reference=True):
            pass
    assert len(reset_calls) == 1
    assert cur_p() == prev_ambient

    # 2. device_scope_like: fail during device_id setter after set_p & set_c succeeded ->
    #    both restore_c and reset_p must run and ambient placement/device must stay clean.
    #    Simulate an active accelerator device (0 -> 1) so the rollback path executes on
    #    both CUDA and CPU-only builds (on CPU-only, real cur_dev_fn() returns -1).
    restore_calls = []
    reset_calls.clear()

    def _tracked_restore_c(prev):
        restore_calls.append(prev)
        return restore_c(prev)

    fake_prev_dev = 0

    class _BoomFlags:
        def __init__(self):
            self._dev = fake_prev_dev

        @property
        def device_id(self):
            return self._dev

        @device_id.setter
        def device_id(self, val):
            if val != fake_prev_dev:
                # Simulate a partial mutation occurring before raising (R2-P2-1).
                self._dev = val
                raise RuntimeError("injected device_id setter failure")
            self._dev = val

    class _FakeOtherDevVar:
        placement_backend = int(ref_tensor.placement_backend)
        device_id = fake_prev_dev + 1

    boom_flags = _BoomFlags()
    monkeypatch.setattr(
        _var_mod,
        "_SCOPE_CORE_FUNCS",
        (cur_p, set_p, _tracked_reset, set_c, _tracked_restore_c, lambda: fake_prev_dev, boom_flags),
    )
    with pytest.raises(RuntimeError, match="injected device_id setter failure"):
        with device_scope_like(_FakeOtherDevVar(), prefer_reference=True):
            pass
    assert len(restore_calls) == 1
    assert len(reset_calls) == 1
    assert cur_p() == prev_ambient
    assert int(cur_dev_fn()) == prev_dev
    assert boom_flags.device_id == fake_prev_dev


# ---------------------------------------------------------------------------
# 12. R2-P0-1: Per-host-thread PTDS isolation (sync & cross-thread free)
# ---------------------------------------------------------------------------

def test_two_host_thread_ptds_isolation_sync_and_cross_thread_free():
    require_accelerator("cuda")
    torch.manual_seed(312)
    n = 1024 * 1024  # 4 MiB
    heavy_a = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
    heavy_b = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
    s_user = torch.cuda.Stream()

    # Warm up cuBLAS, eager F.silu, fill_, and MULTIPLE 4 MiB pool blocks so
    # neither Thread A's acc chain nor Thread B's clobber allocation triggers
    # cold JIT compilation or `cudaMalloc` implicit synchronization.
    with torch.no_grad():
        jt.sync([heavy_a, heavy_b], False, False)
        for _ in range(4):
            _wm = torch.matmul(heavy_a, heavy_b)
            _wm.sync(False, False)
        _warm_act = torch.full((n,), 1.0, device="cuda", dtype=torch.float32)
        _warm_act.sync(False, False)
        for _ in range(6):
            _warm_act = F.silu(_warm_act)
        with torch.cuda.stream(s_user):
            _w_blocks = [torch.empty((n,), device="cuda", dtype=torch.float32) for _ in range(6)]
            for _wb in _w_blocks:
                _wb.fill_(1.0)
            jt.sync(_w_blocks, False, False)
    del _wm, _warm_act, _w_blocks
    torch.cuda.synchronize()

    # Case A: Thread A holds PTDS-A busy reading `x` then frees `x`. Thread B
    # calls `default_stream().synchronize()` (PTDS-B only!) and immediately
    # allocates a same-size clobber on `s_user` while PTDS-A is still in flight.
    # Thread B's PTDS sync MUST NOT retire Thread A's PTDS-A block!
    a_ready = threading.Event()
    b_done = threading.Event()
    state_a = {}
    errors = []

    def _thread_a_sync_isolation():
        try:
            with torch.no_grad():
                x = torch.empty((n,), device="cuda", dtype=torch.float32)
                x.fill_(2.25)
                x.sync(False, False)
                state_a["x_ptr"] = x.data_ptr()
                for _ in range(32):
                    busy_out = torch.matmul(heavy_a, heavy_b)
                    busy_out.sync(False, False)
                acc = x
                for _ in range(6):
                    acc = F.silu(acc)
                assert acc.is_finished
                ev_a = torch.cuda.default_stream().record_event()
                state_a["ev_a"] = ev_a
                del x
                a_ready.set()
                b_done.wait(timeout=30.0)
                torch.cuda.default_stream().synchronize()
                state_a["out"] = acc.cpu().numpy()
                del busy_out, acc
        except BaseException as exc:
            errors.append(("A_sync", exc))
            a_ready.set()

    def _thread_b_sync_isolation():
        try:
            assert a_ready.wait(timeout=30.0)
            with torch.no_grad():
                # Synchronizing Thread B's PTDS must NOT retire Thread A's PTDS-A blocks.
                torch.cuda.default_stream().synchronize()
                with torch.cuda.stream(s_user):
                    clobber = torch.empty((n,), device="cuda", dtype=torch.float32)
                    clobber.fill_(-777.0)
                    clobber.sync(False, False)
                    still_busy = not state_a["ev_a"].query()
                    state_a["still_busy"] = still_busy
                    state_a["clobber_ptr"] = clobber.data_ptr()
                s_user.synchronize()
                del clobber
        except BaseException as exc:
            errors.append(("B_sync", exc))
        finally:
            b_done.set()

    ta = threading.Thread(target=_thread_a_sync_isolation)
    tb = threading.Thread(target=_thread_b_sync_isolation)
    ta.start()
    tb.start()
    ta.join(timeout=60.0)
    tb.join(timeout=60.0)
    assert not errors, f"Case A thread errors: {errors}"
    assert state_a.get("still_busy"), "PTDS-A finished before clobber check"
    assert state_a["clobber_ptr"] != state_a["x_ptr"]
    exp_a = 2.25
    for _ in range(6):
        exp_a = exp_a / (1.0 + np.exp(-exp_a))
    np.testing.assert_allclose(state_a["out"][0], exp_a, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(state_a["out"][-1], exp_a, atol=1e-4, rtol=1e-4)
    torch.cuda.synchronize()

    # Case B: `x` allocated on `s_user`, consumed on PTDS-A with `x.record_stream(default_s)`
    # on Thread A, then final reference dropped on Thread B while PTDS-A is still busy.
    # Thread B must NOT record the completion event on PTDS-B (falls back to kStreamMulti).
    handoff_ready = threading.Event()
    b_released = threading.Event()
    box = {}
    state_b = {}
    errors.clear()

    def _thread_a_cross_free():
        try:
            with torch.no_grad():
                with torch.cuda.stream(s_user):
                    x = torch.empty((n,), device="cuda", dtype=torch.float32)
                    x.fill_(1.75)
                    x.sync(False, False)
                    state_b["x_ptr"] = x.data_ptr()
                    ev_s = s_user.record_event()
                def_a = torch.cuda.default_stream()
                def_a.wait_event(ev_s)
                for _ in range(32):
                    busy_out = torch.matmul(heavy_a, heavy_b)
                    busy_out.sync(False, False)
                acc = x
                for _ in range(6):
                    acc = F.silu(acc)
                assert acc.is_finished
                ev_a = def_a.record_event()
                state_b["ev_a"] = ev_a
                x.record_stream(def_a)
                box["x"] = x
                del x
                handoff_ready.set()
                b_released.wait(timeout=30.0)
                def_a.synchronize()
                state_b["out"] = acc.cpu().numpy()
                del busy_out, acc
        except BaseException as exc:
            errors.append(("A_free", exc))
            handoff_ready.set()

    def _thread_b_cross_free():
        try:
            assert handoff_ready.wait(timeout=30.0)
            with torch.no_grad():
                x_from_a = box.pop("x")
                del x_from_a
                with torch.cuda.stream(s_user):
                    clobber = torch.empty((n,), device="cuda", dtype=torch.float32)
                    clobber.fill_(-888.0)
                    clobber.sync(False, False)
                    state_b["still_busy"] = not state_b["ev_a"].query()
                    state_b["clobber_ptr"] = clobber.data_ptr()
                s_user.synchronize()
                del clobber
        except BaseException as exc:
            errors.append(("B_free", exc))
        finally:
            b_released.set()

    ta2 = threading.Thread(target=_thread_a_cross_free)
    tb2 = threading.Thread(target=_thread_b_cross_free)
    ta2.start()
    tb2.start()
    ta2.join(timeout=60.0)
    tb2.join(timeout=60.0)
    assert not errors, f"Case B thread errors: {errors}"
    assert state_b.get("still_busy"), "PTDS-A finished before cross-thread clobber check"
    assert state_b["clobber_ptr"] != state_b["x_ptr"]
    exp_b = 1.75
    for _ in range(6):
        exp_b = exp_b / (1.0 + np.exp(-exp_b))
    np.testing.assert_allclose(state_b["out"][0], exp_b, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(state_b["out"][-1], exp_b, atol=1e-4, rtol=1e-4)
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 13. R2-P1-3: Tensors with record_stream outliving owned & external streams
# ---------------------------------------------------------------------------

def test_record_stream_survives_owned_and_external_stream_destruction():
    require_accelerator("cuda")
    default_s = torch.cuda.default_stream()
    driver = ctypes.CDLL("libcuda.so.1")
    proc_syms = ctypes.CDLL(None)
    cuda_get_last_error = getattr(proc_syms, "cudaGetLastError", None)

    kept_owned_tensors = []
    kept_ext_tensors = []
    try:
        with torch.no_grad():
            # 1. Owned short-lived streams: record_stream(s) then destroy s while tensor
            #    remains alive, repeating 32x to encourage stream pointer address reuse.
            for idx in range(32):
                s_short = torch.cuda.Stream()
                x = torch.full((65536,), float(idx + 1), device="cuda", dtype=torch.float32)
                x.sync(False, False)
                ev = default_s.record_event()
                s_short.wait_event(ev)
                with torch.cuda.stream(s_short):
                    y = x * 2.0 + 1.0
                x.record_stream(s_short)
                y.record_stream(default_s)
                s_short.synchronize()
                del s_short
                gc.collect()
                # Create and drop a fresh stream to stress handle address reuse.
                s_reuse = torch.cuda.Stream()
                with torch.cuda.stream(s_reuse):
                    _ = y + 0.5
                s_reuse.synchronize()
                del s_reuse
                kept_owned_tensors.append((x, y, float(idx + 1)))

            # 2. External non-owning streams: record_stream(ext_s) then destroy raw
            #    CUstream while tensor remains alive; releasing tensor must NEVER call
            #    cudaEventRecord on the destroyed external handle.
            for idx in range(32):
                raw_ptr = ctypes.c_void_p()
                assert driver.cuStreamCreate(ctypes.byref(raw_ptr), 1) == 0
                try:
                    ext_s = torch.cuda.ExternalStream(raw_ptr.value)
                    z = torch.full((65536,), float(idx + 10), device="cuda", dtype=torch.float32)
                    z.sync(False, False)
                    ev = default_s.record_event()
                    ext_s.wait_event(ev)
                    with torch.cuda.stream(ext_s):
                        w = z * 3.0
                    z.record_stream(ext_s)
                    ext_s.synchronize()
                    del ext_s
                finally:
                    assert driver.cuStreamDestroy_v2(raw_ptr) == 0
                kept_ext_tensors.append((z, w, float(idx + 10)))

            # Verify all outputs and then drop ALL tensors AFTER their recorded streams died.
            for x, y, v in kept_owned_tensors:
                assert float(y[0].item()) == v * 2.0 + 1.0
            for z, w, v in kept_ext_tensors:
                assert float(w[0].item()) == v * 3.0
            kept_owned_tensors.clear()
            kept_ext_tensors.clear()
            gc.collect()
            torch.cuda.synchronize()
            jt.gc()
            if cuda_get_last_error is not None:
                assert cuda_get_last_error() == 0
    finally:
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 14. R2-P1-2: Shared scratch fail-closed fallback & two-thread PTDS safety
# ---------------------------------------------------------------------------

def test_shared_scratch_fail_closed_fallback_and_two_thread_ptds():
    require_accelerator("cuda")
    probe = jittor_utils.compile_module(r'''
#include "bindings/pyjt/py_converter.h"
#include "runtime/cuda_fast_ops.h"
namespace jittor {
// @pyjt(set_fail_scratch_event_record)
void set_fail_scratch_event_record(int mode) {
    cuda_fast_ops_test_set_fail_scratch_event_record(mode);
}
// @pyjt(scratch_fallback_count)
int scratch_fallback_count() {
    return cuda_fast_ops_test_scratch_fallback_count();
}
}
''', jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

    torch.manual_seed(314)
    default_s = torch.cuda.default_stream()
    s1 = torch.cuda.Stream()
    nz_a = (torch.rand(8, 16, 32, device="cuda") > 0.65).to(torch.float32)
    nz_b = (torch.rand(8, 16, 32, device="cuda") > 0.55).to(torch.float32)
    eye = torch.eye(128, device="cuda", dtype=torch.float32)
    mat_a = eye * 2.2 + torch.randn(128, 128, device="cuda", dtype=torch.float32) * 0.02
    mat_b = eye * 1.9 + torch.randn(128, 128, device="cuda", dtype=torch.float32) * 0.02
    default_s.synchronize()

    with torch.no_grad():
        ref_nz_a = torch.nonzero(nz_a).cpu().numpy()
        ref_nz_b = torch.nonzero(nz_b).cpu().numpy()
        ref_sign_a, ref_ld_a = torch.linalg.slogdet(mat_a)
        ref_sign_b, ref_ld_b = torch.linalg.slogdet(mat_b)
        ref_sign_a, ref_ld_a = float(ref_sign_a.item()), float(ref_ld_a.item())
        ref_sign_b, ref_ld_b = float(ref_sign_b.item()), float(ref_ld_b.item())

    # 1. Inject event_record failure in both fail-closed modes (1 = stream sync,
    #    2 = forced needs_device_sync on next borrower) and verify exact parity.
    try:
        for mode in (1, 2):
            before_cnt = int(probe.scratch_fallback_count())
            probe.set_fail_scratch_event_record(mode)
            try:
                with torch.no_grad():
                    out_a = torch.nonzero(nz_a)
                    with torch.cuda.stream(s1):
                        out_b = torch.nonzero(nz_b)
                        sa, la = torch.linalg.slogdet(mat_a)
                    sb, lb = torch.linalg.slogdet(mat_b)
                    s1.synchronize()
                    default_s.synchronize()
            finally:
                probe.set_fail_scratch_event_record(0)
            after_cnt = int(probe.scratch_fallback_count())
            assert after_cnt > before_cnt
            np.testing.assert_array_equal(out_a.cpu().numpy(), ref_nz_a)
            np.testing.assert_array_equal(out_b.cpu().numpy(), ref_nz_b)
            np.testing.assert_allclose(float(sa.item()), ref_sign_a, atol=1e-5)
            np.testing.assert_allclose(float(la.item()), ref_ld_a, atol=1e-3, rtol=1e-3)
            np.testing.assert_allclose(float(sb.item()), ref_sign_b, atol=1e-5)
            np.testing.assert_allclose(float(lb.item()), ref_ld_b, atol=1e-3, rtol=1e-3)

        # 2. Two host threads using shared scratch concurrently on distinct PTDS streams.
        thr_errors = []

        def _ptds_worker(nz_in, nz_ref, mat_in, sign_ref, ld_ref):
            try:
                with torch.no_grad():
                    for _ in range(6):
                        got_nz = torch.nonzero(nz_in)
                        got_s, got_ld = torch.linalg.slogdet(mat_in)
                        torch.cuda.default_stream().synchronize()
                        np.testing.assert_array_equal(got_nz.cpu().numpy(), nz_ref)
                        np.testing.assert_allclose(float(got_s.item()), sign_ref, atol=1e-5)
                        np.testing.assert_allclose(float(got_ld.item()), ld_ref, atol=1e-3, rtol=1e-3)
            except BaseException as exc:
                thr_errors.append(exc)

        t1 = threading.Thread(target=_ptds_worker, args=(nz_a, ref_nz_a, mat_a, ref_sign_a, ref_ld_a))
        t2 = threading.Thread(target=_ptds_worker, args=(nz_b, ref_nz_b, mat_b, ref_sign_b, ref_ld_b))
        t1.start()
        t2.start()
        t1.join(timeout=60.0)
        t2.join(timeout=60.0)
        assert not t1.is_alive() and not t2.is_alive(), "Two-thread PTDS scratch worker timed out"
        assert not thr_errors, f"Two-thread PTDS scratch errors: {thr_errors}"
    finally:
        probe.set_fail_scratch_event_record(0)
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 15. R4-P0-2 / R5-P0-1 / R5-P1-2: Fail-closed primary-CUDA-context-only contract
# ---------------------------------------------------------------------------

def test_primary_context_only_contract_fail_closed_preserves_pools_and_work():
    require_accelerator("cuda")
    # Isolated subprocess verifies:
    #  - secondary-context-first rejection (no primary cuBLAS/SFRL pollution);
    #  - allocation-free direct eager CUDA mutations (contiguous & vec16 slice
    #    setitem, copy_, zero_, div_, add_, mul_) fail closed in Q BEFORE
    #    bumping storage_version/_version or launching kernels;
    #  - primary-owned stream + cuBLAS handle destruction while Q is current
    #    tears down safely via PrimaryCtxCleanupScope and leaves Q untouched;
    #  - live primary SFRL pool, quarantined external block, and explicitly
    #    verified in-flight primary work remain pristine without jt.gc().
    child_code = r'''
import ctypes
import gc
import numpy as np
import torch
import jittor as jt
from jittor._runtime.backend_libraries import get_library

driver = ctypes.CDLL("libcuda.so.1")
assert driver.cuInit(0) == 0
cublas_ops = get_library("cublas", load=True)

def expect_primary_ctx_error(fn, label):
    try:
        fn()
    except RuntimeError as exc:
        msg = str(exc)
        assert "primary CUDA context" in msg, f"{label}: unexpected RuntimeError: {msg}"
        return
    raise AssertionError(f"{label}: expected RuntimeError mentioning primary CUDA context")

a_np = np.arange(1, 2 * 16 * 32 + 1, dtype=np.float32).reshape(2, 16, 32) * 0.01
b_np = np.arange(1, 2 * 32 * 16 + 1, dtype=np.float32).reshape(2, 32, 16) * 0.01
w_np = np.arange(1, 16 * 32 + 1, dtype=np.float32).reshape(16, 32) * 0.01
ref_bmm = a_np @ b_np
ref_lin = a_np[0] @ w_np.T

# Part A: Secondary-context-first BEFORE any primary cuBLAS initialization!
assert int(cublas_ops.cublas_cached_handle_count()) == 0
assert int(jt.core._fast_cublas_eager_cached_handle_count()) == 0
dev0 = ctypes.c_int(0)
sec0 = ctypes.c_void_p()
assert driver.cuCtxCreate_v2(ctypes.byref(sec0), 0, dev0) == 0
assert sec0.value
q_stream0 = ctypes.c_void_p()
assert driver.cuStreamCreate(ctypes.byref(q_stream0), 1) == 0
try:
    expect_primary_ctx_error(lambda: torch.empty((64,), device="cuda"), "sec0 alloc")
    expect_primary_ctx_error(lambda: jt.sync_all(True), "sec0 sync_all")
    expect_primary_ctx_error(lambda: torch.cuda.synchronize(), "sec0 cuda.synchronize")
    expect_primary_ctx_error(lambda: torch.cuda.ExternalStream(q_stream0.value), "sec0 ExternalStream")
    # Caller's secondary context must NEVER be silently clobbered.
    cur0 = ctypes.c_void_p()
    assert driver.cuCtxGetCurrent(ctypes.byref(cur0)) == 0
    assert cur0.value == sec0.value
    assert int(cublas_ops.cublas_cached_handle_count()) == 0
    assert int(jt.core._fast_cublas_eager_cached_handle_count()) == 0
finally:
    assert driver.cuStreamDestroy_v2(q_stream0) == 0
    assert driver.cuCtxSetCurrent(ctypes.c_void_p(0)) == 0
    assert driver.cuCtxDestroy_v2(sec0) == 0

# Part B: Establish primary context P with cached SFRL blocks, quarantined
# external-stream blocks, cuBLAS + FastCublasEager caches, pre-materialized
# direct-mutation targets, a primary stream to drop while Q is current, and
# verified in-flight primary work.
with torch.no_grad():
    a_p = torch.tensor(a_np, device="cuda")
    b_p = torch.tensor(b_np, device="cuda")
    x_p = torch.tensor(a_np[0], device="cuda")
    lin_p = torch.nn.Linear(32, 16, bias=False).to("cuda").eval()
    lin_p.weight.copy_(torch.tensor(w_np, device="cuda"))
    x_p.sync(False, False)
    lin_p.weight.sync(False, False)
    out_bmm = torch.bmm(a_p, b_p)
    _ = lin_p(x_p)
    out_lin = lin_p(x_p)
    assert out_lin.is_finished
    torch.cuda.synchronize()
    np.testing.assert_allclose(out_bmm.cpu().numpy(), ref_bmm, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(out_lin.cpu().numpy(), ref_lin, atol=1e-4, rtol=1e-4)

    def _prim_fn(x, y):
        return torch.bmm(x, y)

    compiled = torch.compile(_prim_fn, mode="reduce-overhead", dynamic=False)
    for _ in range(5):
        g_out = compiled(a_p, b_p)
        g_out.sync()
    assert int(compiled.stats["graph"]) > 0
    np.testing.assert_allclose(g_out.cpu().numpy(), ref_bmm, atol=1e-4, rtol=1e-4)

    assert int(cublas_ops.cublas_cached_handle_count()) >= 1
    assert int(jt.core._fast_cublas_eager_cached_handle_count()) >= 1

    prim_ctx = ctypes.c_void_p()
    assert driver.cuCtxGetCurrent(ctypes.byref(prim_ctx)) == 0
    assert prim_ctx.value

    # Materialize direct-mutation targets under P (R5-P0-1).
    dst_mut_np = (np.arange(8 * 16, dtype=np.float32).reshape(8, 16) + 1.0)
    src_slice_np = np.full((8, 4), -99.0, dtype=np.float32)
    src_full_np = np.full((8, 16), -42.0, dtype=np.float32)
    dst_mut = torch.tensor(dst_mut_np, device="cuda")
    src_slice = torch.tensor(src_slice_np, device="cuda")
    src_full = torch.tensor(src_full_np, device="cuda")
    jt.sync([dst_mut, src_slice, src_full], False, False)
    torch.cuda.synchronize()
    assert dst_mut.is_finished and src_slice.is_finished and src_full.is_finished
    dst_ver_before = int(dst_mut._version)
    dst_storage_ver_before = tuple(dst_mut._saved_storage_version())

    # Part B-2: Create a dedicated primary stream with BOTH cublas_wrapper and
    # FastCublasEager per-stream handles, BEFORE setting up the un-synced blocks
    # and in-flight work, then drop its final Python reference WHILE secondary
    # context Q is current (R5-P1-2).
    lin_drop = torch.nn.Linear(32, 16, bias=False).to("cuda").eval()
    lin_drop.weight.copy_(lin_p.weight)
    lin_drop.weight.sync(False, False)
    torch.cuda.synchronize()
    wrapper_before_drop = int(cublas_ops.cublas_cached_handle_count())
    eager_before_drop = int(jt.core._fast_cublas_eager_cached_handle_count())
    s_drop = torch.cuda.Stream()
    ev_ab = torch.cuda.default_stream().record_event()
    s_drop.wait_event(ev_ab)
    with torch.cuda.stream(s_drop):
        _drop_warm = lin_drop(x_p)
        _drop_warm.sync(False, False)
        _drop_lin = lin_drop(x_p)
        assert _drop_lin.is_finished
    s_drop.synchronize()
    assert int(cublas_ops.cublas_cached_handle_count()) == wrapper_before_drop + 1
    assert int(jt.core._fast_cublas_eager_cached_handle_count()) == eager_before_drop + 1

    # Producer-side tensors + pre-warm s_p cuBLAS handle & kernel cache before
    # setting up the un-synced blocks and in-flight work.
    busy_a = torch.ones((2048, 2048), device="cuda", dtype=torch.float32) * 0.01
    busy_b = torch.ones((2048, 2048), device="cuda", dtype=torch.float32) * 0.01
    heavy_a = torch.ones((256, 256), device="cuda", dtype=torch.float32) * 0.05
    heavy_b = torch.ones((256, 256), device="cuda", dtype=torch.float32) * 0.05
    jt.sync([busy_a, busy_b, heavy_a, heavy_b], False, False)
    s_p = torch.cuda.Stream()
    ev_warm = torch.cuda.default_stream().record_event()
    s_p.wait_event(ev_warm)
    with torch.cuda.stream(s_p):
        _w1 = torch.matmul(busy_a, busy_b)
        _w2 = torch.matmul(heavy_a, heavy_b)
        jt.sync([_w1, _w2], False, False)
    del _w1, _w2
    torch.cuda.synchronize()

    # Leave cached owned-stream block, quarantined external-stream block, and
    # in-flight primary work active (explicitly NO jt.gc() and NO sync!).
    n = 1024 * 1024
    with torch.cuda.stream(s_p):
        blk_own = torch.empty((n,), device="cuda", dtype=torch.float32)
        blk_own.fill_(7.0)
        blk_own.sync(False, False)
        p_own_ptr = blk_own.data_ptr()
    del blk_own

    raw_p_ext = ctypes.c_void_p()
    assert driver.cuStreamCreate(ctypes.byref(raw_p_ext), 1) == 0
    try:
        ext_p = torch.cuda.ExternalStream(raw_p_ext.value)
        with torch.cuda.stream(ext_p):
            blk_ext = torch.empty((n,), device="cuda", dtype=torch.float32)
            blk_ext.fill_(11.0)
            blk_ext.sync(False, False)
            p_ext_ptr = blk_ext.data_ptr()
        del blk_ext, ext_p
    finally:
        assert driver.cuStreamDestroy_v2(raw_p_ext) == 0

    ev_inputs_ready = torch.cuda.default_stream().record_event()
    s_p.wait_event(ev_inputs_ready)
    with torch.cuda.stream(s_p):
        _busy = busy_a
        for _ in range(64):
            _busy = torch.matmul(_busy, busy_b)
        y_inflight = torch.matmul(heavy_a, heavy_b)
        for _ in range(4):
            y_inflight = torch.matmul(y_inflight, heavy_b)
        jt.sync([_busy, y_inflight], False, False)
    assert not s_p.query(), "Expected s_p to have verified in-flight GPU work before entering Q"

    wrapper_with_drop = int(cublas_ops.cublas_cached_handle_count())
    eager_with_drop = int(jt.core._fast_cublas_eager_cached_handle_count())
    prim_wrapper_before = wrapper_with_drop - 1
    prim_eager_before = eager_with_drop - 1

    # Repeated secondary-context cycles with NO jt.gc() at boundaries.
    for cycle in range(4):
        q_ctx = ctypes.c_void_p()
        assert driver.cuCtxCreate_v2(ctypes.byref(q_ctx), 0, dev0) == 0
        assert q_ctx.value and q_ctx.value != prim_ctx.value
        q_stream = ctypes.c_void_p()
        assert driver.cuStreamCreate(ctypes.byref(q_stream), 1) == 0
        try:
            expect_primary_ctx_error(lambda: torch.empty((n,), device="cuda"), "Q alloc")
            expect_primary_ctx_error(lambda: jt.sync_all(True), "Q sync_all")
            expect_primary_ctx_error(lambda: torch.cuda.synchronize(), "Q cuda.synchronize")
            expect_primary_ctx_error(lambda: s_p.synchronize(), "Q owned stream sync")
            expect_primary_ctx_error(lambda: torch.cuda.default_stream().synchronize(), "Q default stream sync")
            expect_primary_ctx_error(lambda: torch.bmm(a_p, b_p).sync(False, False), "Q bmm")
            expect_primary_ctx_error(lambda: lin_p(x_p).sync(False, False), "Q nn.Linear")
            expect_primary_ctx_error(lambda: torch.cuda.ExternalStream(q_stream.value), "Q ExternalStream")
            # R5-P0-1: Allocation-free direct eager CUDA mutations MUST fail closed
            # BEFORE advancing storage_version/_version or launching any kernel!
            expect_primary_ctx_error(lambda: dst_mut.__setitem__((slice(None), slice(4, 8)), src_slice), "Q vec16 slice setitem")
            expect_primary_ctx_error(lambda: dst_mut.__setitem__((slice(None), slice(3, 7)), src_slice), "Q unaligned slice setitem")
            expect_primary_ctx_error(lambda: dst_mut.copy_(src_full), "Q direct copy_")
            expect_primary_ctx_error(lambda: dst_mut.div_(2.0), "Q direct div_")
            expect_primary_ctx_error(lambda: dst_mut.add_(1.0), "Q direct add_")
            expect_primary_ctx_error(lambda: dst_mut.mul_(3.0), "Q direct mul_")
            expect_primary_ctx_error(lambda: dst_mut.zero_(), "Q direct zero_")
            # R5-P1-2: Destroy primary-owned stream + per-stream cuBLAS handles while Q is current.
            if cycle == 0:
                del s_drop
                gc.collect()
            cur_q = ctypes.c_void_p()
            assert driver.cuCtxGetCurrent(ctypes.byref(cur_q)) == 0
            assert cur_q.value == q_ctx.value
        finally:
            assert driver.cuCtxSetCurrent(prim_ctx) == 0
        # Even from primary context P, wrapping a stream belonging to Q must fail closed!
        try:
            expect_primary_ctx_error(
                lambda: torch.cuda.ExternalStream(q_stream.value),
                "P wrapping Q ExternalStream",
            )
        finally:
            assert driver.cuCtxSetCurrent(q_ctx) == 0
            assert driver.cuStreamDestroy_v2(q_stream) == 0
            assert driver.cuCtxSetCurrent(prim_ctx) == 0
            assert driver.cuCtxDestroy_v2(q_ctx) == 0

    # R6-P1-2: IMMEDIATELY after restoring P (BEFORE any host readback, primary
    # mutation, or torch.cuda.synchronize!), directly verify that rejected syncs
    # in Q did NOT retire P's owned-stream or quarantined external-stream blocks!
    expected_s_p_tag = int(jt.core._cuda_user_stream_owned_tag(0, int(s_p.cuda_stream)))
    assert expected_s_p_tag > 0 and (expected_s_p_tag & 1) == 0
    k_stream_multi = (1 << 64) - 1
    assert jt.core._sfrl_cached_block_owner_tag(0, p_own_ptr) == expected_s_p_tag
    assert jt.core._sfrl_cached_block_owner_tag(0, p_ext_ptr) == k_stream_multi
    probe_p = torch.empty((n,), device="cuda", dtype=torch.float32)
    probe_p.fill_(1.0)
    probe_p.sync(False, False)
    assert probe_p.data_ptr() != p_own_ptr
    assert probe_p.data_ptr() != p_ext_ptr

    # R5-P0-1: Verify rejected mutations in Q left dst_mut bytes AND both version counters untouched!
    assert int(dst_mut._version) == dst_ver_before
    assert tuple(dst_mut._saved_storage_version()) == dst_storage_ver_before
    np.testing.assert_array_equal(dst_mut.cpu().numpy(), dst_mut_np)
    # Subsequent direct writes under P must succeed and advance versions normally.
    dst_mut[:, 4:8] = src_slice
    dst_mut.div_(2.0)

    # Legitimate primary synchronization now retires BOTH s_p's owned-stream block
    # and the quarantined external-stream block cleanly to kStreamAny (0).
    s_p.synchronize()
    torch.cuda.synchronize()
    assert jt.core._sfrl_cached_block_owner_tag(0, p_own_ptr) == 0
    assert jt.core._sfrl_cached_block_owner_tag(0, p_ext_ptr) == 0

    expected_after = dst_mut_np.copy()
    expected_after[:, 4:8] = src_slice_np
    expected_after /= 2.0
    assert int(dst_mut._version) > dst_ver_before
    assert tuple(dst_mut._saved_storage_version()) != dst_storage_ver_before
    np.testing.assert_allclose(dst_mut.cpu().numpy(), expected_after, atol=1e-5, rtol=1e-5)

    # Verify in-flight primary work, primary cuBLAS, and handle counts remain pristine
    # (and s_drop's handles were torn down cleanly while Q was current!).
    expected_val = (0.05 ** 6) * (256.0 ** 5)
    np.testing.assert_allclose(
        y_inflight.cpu().numpy(),
        np.full((256, 256), expected_val, dtype=np.float32),
        rtol=1e-3,
        atol=1e-4,
    )
    assert int(cublas_ops.cublas_cached_handle_count()) == prim_wrapper_before
    assert int(jt.core._fast_cublas_eager_cached_handle_count()) == prim_eager_before
    out_final = torch.bmm(a_p, b_p)
    torch.cuda.synchronize()
    np.testing.assert_allclose(out_final.cpu().numpy(), ref_bmm, atol=1e-4, rtol=1e-4)
print("PRIMARY_CTX_CONTRACT_OK")
'''
    env = os.environ.copy()
    env["JITTOR_TORCH_SHIM"] = "1"
    env["REAL_TORCH_SITE"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "PRIMARY_CTX_CONTRACT_OK" in proc.stdout


def test_primary_context_driver_query_failures_fail_closed():
    require_accelerator("cuda")
    driver = ctypes.CDLL("libcuda.so.1")
    set_fail = jt.core._cuda_test_set_primary_ctx_fail_mode
    is_cached = jt.core._cuda_test_primary_ctx_is_cached

    with torch.no_grad():
        x = torch.arange(16, device="cuda", dtype=torch.float32) + 1.0
        x.sync(False, False)
        torch.cuda.synchronize()
        x_snap = x.cpu().numpy().copy()
        ver_before = int(x._version)
        sver_before = tuple(x._saved_storage_version())

        prim_ctx = ctypes.c_void_p()
        assert driver.cuCtxGetCurrent(ctypes.byref(prim_ctx)) == 0
        assert prim_ctx.value

        raw_s = ctypes.c_void_p()
        assert driver.cuStreamCreate(ctypes.byref(raw_s), 1) == 0
        try:
            # Mode 1: failed cuCtxGetCurrent; Mode 2: failed cuDevicePrimaryCtxRetain;
            # Mode 4: failed cuDevicePrimaryCtxRelease during validation (must NOT cache!).
            for mode in (1, 2, 4):
                set_fail(mode)
                try:
                    with pytest.raises(RuntimeError, match="primary CUDA context"):
                        torch.empty((16,), device="cuda")
                    with pytest.raises(RuntimeError, match="primary CUDA context"):
                        torch.cuda.synchronize()
                    with pytest.raises(RuntimeError, match="primary CUDA context"):
                        x.div_(2.0)
                    with pytest.raises(RuntimeError, match="primary CUDA context"):
                        torch.cuda.ExternalStream(raw_s.value)
                    if mode == 4:
                        assert not is_cached(0), (
                            "Failed cuDevicePrimaryCtxRelease must NOT cache primary_ctxs[0]"
                        )
                finally:
                    set_fail(0)

            # Mode 3: failed cuStreamGetCtx on ExternalStream binding.
            set_fail(3)
            try:
                with pytest.raises(RuntimeError, match="cuStreamGetCtx"):
                    torch.cuda.ExternalStream(raw_s.value)
            finally:
                set_fail(0)

            # Mode 5: failed context restoration on PrimaryCtxCleanupScope exit.
            # Must remain noexcept (no crash/termination on stream destruction),
            # and must poison subsequent primary-context validation on this thread
            # until explicitly cleared.
            s_tmp = torch.cuda.Stream()
            q_ctx = ctypes.c_void_p()
            assert driver.cuCtxCreate_v2(ctypes.byref(q_ctx), 0, ctypes.c_int(0)) == 0
            try:
                set_fail(5)
                del s_tmp
                gc.collect()
            finally:
                assert driver.cuCtxSetCurrent(prim_ctx) == 0
                assert driver.cuCtxDestroy_v2(q_ctx) == 0
            try:
                # Even back under P (with fail_mode still 5, which does NOT fail
                # cuCtxGetCurrent/Retain directly), sticky restore-failure state
                # MUST force subsequent CUDA ops on this thread to fail closed!
                with pytest.raises(RuntimeError, match="primary CUDA context"):
                    torch.empty((16,), device="cuda")
                with pytest.raises(RuntimeError, match="primary CUDA context"):
                    x.div_(2.0)
                with pytest.raises(RuntimeError, match="primary CUDA context"):
                    torch.cuda.synchronize()
            finally:
                set_fail(0)

            assert int(x._version) == ver_before
            assert tuple(x._saved_storage_version()) == sver_before
            np.testing.assert_array_equal(x.cpu().numpy(), x_snap)

            # Normal primary-context operations recover immediately after clearing mode.
            ext = torch.cuda.ExternalStream(raw_s.value)
            assert ext.cuda_stream == raw_s.value
            x.div_(2.0)
            torch.cuda.synchronize()
            assert is_cached(0)
            np.testing.assert_allclose(x.cpu().numpy(), x_snap / 2.0, atol=1e-5, rtol=1e-5)
            del ext
        finally:
            set_fail(0)
            assert driver.cuStreamDestroy_v2(raw_s) == 0


# ---------------------------------------------------------------------------
# 16. R3-P0-1: External-stream origin allocation quarantined without host sync
# ---------------------------------------------------------------------------

def test_external_stream_origin_allocation_quarantined_without_sync():
    require_accelerator("cuda")
    driver = ctypes.CDLL("libcuda.so.1")
    libcudart = ctypes.CDLL(None)
    cuda_get_last_error = getattr(libcudart, "cudaGetLastError", None)
    if cuda_get_last_error is not None:
        cuda_get_last_error.restype = ctypes.c_int

    default_s = torch.cuda.default_stream()
    owned_s = torch.cuda.Stream()
    n = 1024 * 1024  # 4 MiB
    try:
        with torch.no_grad():
            # Pre-warm pool blocks so external/owned/PTDS allocations stay in SFRL.
            warm = [torch.empty((n,), device="cuda", dtype=torch.float32) for _ in range(4)]
            for w in warm:
                w.fill_(1.0)
                w.sync(False, False)
            del warm
            torch.cuda.synchronize()

            freed_ext_ptrs = set()
            for step in range(4):
                raw_s1 = ctypes.c_void_p()
                assert driver.cuStreamCreate(ctypes.byref(raw_s1), 1) == 0
                ext1 = torch.cuda.ExternalStream(raw_s1.value)
                with torch.cuda.stream(ext1):
                    x = torch.empty((n,), device="cuda", dtype=torch.float32)
                    x.fill_(float(step + 1))
                    x.sync(False, False)
                    x_ptr = x.data_ptr()
                # Destroy external stream WITHOUT host sync, then drop x.
                del ext1
                assert driver.cuStreamDestroy_v2(raw_s1) == 0
                del x
                freed_ext_ptrs.add(x_ptr)

                # Immediately create another external stream (may reuse raw_s1's
                # CUstream pointer!) and allocate same-size tensors on external,
                # owned, and default streams — NONE may reuse any quarantined
                # external-origin block before a verified device-wide sync.
                raw_s2 = ctypes.c_void_p()
                assert driver.cuStreamCreate(ctypes.byref(raw_s2), 1) == 0
                try:
                    ext2 = torch.cuda.ExternalStream(raw_s2.value)
                    with torch.cuda.stream(ext2):
                        c_ext = torch.empty((n,), device="cuda", dtype=torch.float32)
                        c_ext.fill_(-1.0)
                        c_ext.sync(False, False)
                    with torch.cuda.stream(owned_s):
                        c_own = torch.empty((n,), device="cuda", dtype=torch.float32)
                        c_own.fill_(-2.0)
                        c_own.sync(False, False)
                    c_def = torch.empty((n,), device="cuda", dtype=torch.float32)
                    c_def.fill_(-3.0)
                    c_def.sync(False, False)
                    assert c_ext.data_ptr() not in freed_ext_ptrs
                    assert c_own.data_ptr() not in freed_ext_ptrs
                    assert c_def.data_ptr() not in freed_ext_ptrs
                    del c_ext, c_own, c_def, ext2
                finally:
                    assert driver.cuStreamDestroy_v2(raw_s2) == 0

            # Verified device-wide sync retires all quarantined blocks cleanly.
            torch.cuda.synchronize()
            jt.gc()
            if cuda_get_last_error is not None:
                assert cuda_get_last_error() == 0
    finally:
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 17. R4-P0-1 / R4-P1-1: lt_linear_cuda.py training paths compile & parity
# ---------------------------------------------------------------------------

def test_lt_linear_training_paths_compile_and_parity():
    require_accelerator("cuda")
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import (
        lt_linear_gemm_cuda,
        lt_linear_wgrad_cuda,
    )

    rng = np.random.default_rng(4242)
    rows, cin, cout = 64, 128, 96
    x_np = rng.standard_normal((rows, cin)).astype(np.float32) * 0.25
    w_np = rng.standard_normal((cout, cin)).astype(np.float32) * 0.25
    g_np = rng.standard_normal((rows, cout)).astype(np.float32) * 0.25
    b_np = rng.standard_normal((cout,)).astype(np.float32) * 0.1

    ref_fwd = x_np @ w_np.T
    ref_fwd_b = ref_fwd + b_np
    ref_dx = g_np @ w_np
    ref_dw = g_np.T @ x_np
    ref_db = g_np.sum(axis=0)

    with jt.flag_scope(use_cuda=1):
        for dtype_str, atol, rtol in (("float32", 1e-4, 1e-4), ("bfloat16", 2e-2, 2e-2)):
            x = jt.array(x_np).cast(dtype_str)
            w = jt.array(w_np).cast(dtype_str)
            g = jt.array(g_np).cast(dtype_str)
            b = jt.array(b_np).cast(dtype_str)

            y_fwd = lt_linear_gemm_cuda("fwd", x, w, rows, cin, cout)
            y_fwd_b = lt_linear_gemm_cuda("fwd", x, w, rows, cin, cout, bias=b)
            dx = lt_linear_gemm_cuda("dx", g, w, rows, cin, cout)
            dw_only = lt_linear_gemm_cuda("dw", x, g, rows, cin, cout)
            dw_fold, db_fold = lt_linear_wgrad_cuda(x, g, fold_bias=True)
            jt.sync_all(True)

            np.testing.assert_allclose(y_fwd.cast("float32").numpy(), ref_fwd, atol=atol, rtol=rtol)
            np.testing.assert_allclose(y_fwd_b.cast("float32").numpy(), ref_fwd_b, atol=atol, rtol=rtol)
            np.testing.assert_allclose(dx.cast("float32").numpy(), ref_dx, atol=atol, rtol=rtol)
            np.testing.assert_allclose(dw_only.cast("float32").numpy(), ref_dw, atol=atol, rtol=rtol)
            np.testing.assert_allclose(dw_fold.cast("float32").numpy(), ref_dw, atol=atol, rtol=rtol)
            np.testing.assert_allclose(db_fold.cast("float32").numpy(), ref_db, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# 18. R4-P1-2: Unified stream tokens in FastOpsScratch & SdpaSplitScratch
# ---------------------------------------------------------------------------

def test_fast_ops_scratch_external_stream_always_waits_event():
    require_accelerator("cuda")
    driver = ctypes.CDLL("libcuda.so.1")
    wait_count = jt.core._cuda_fast_ops_test_scratch_wait_event_count
    default_s = torch.cuda.default_stream()
    owned_s = torch.cuda.Stream()
    try:
        with torch.no_grad():
            # 1. Consecutive FastOpsScratch (`nonzero`) calls on the SAME owned stream
            #    must NOT issue a redundant cross-stream `cudaStreamWaitEvent`.
            m1 = torch.tensor(
                (np.arange(1024, dtype=np.int32) % 3 == 0).reshape(32, 32),
                device="cuda",
            )
            m2 = torch.tensor(
                (np.arange(1024, dtype=np.int32) % 5 == 0).reshape(32, 32),
                device="cuda",
            )
            m1.sync(False, False)
            m2.sync(False, False)
            with torch.cuda.stream(owned_s):
                r_own1 = torch.nonzero(m1)
                r_own1.sync(False, False)
                before_same_own = int(wait_count())
                r_own2 = torch.nonzero(m2)
                r_own2.sync(False, False)
                after_same_own = int(wait_count())
            assert after_same_own == before_same_own

            # 2. Consecutive FastOpsScratch calls on non-owning ExternalStreams MUST
            #    ALWAYS issue `cudaStreamWaitEvent`, both on the same ExternalStream
            #    and across destroyed/recreated handles that may reuse the raw pointer.
            q_base = torch.randn((1, 4, 1, 128), device="cuda", dtype=torch.float16)
            k_base = torch.randn((1, 4, 512, 128), device="cuda", dtype=torch.float16)
            v_base = torch.randn((1, 4, 512, 128), device="cuda", dtype=torch.float16)
            q_base.sync(False, False)
            k_base.sync(False, False)
            v_base.sync(False, False)
            ref_sdpa = F.scaled_dot_product_attention(q_base, k_base, v_base).cpu().numpy()
            ref_nz1 = np.argwhere(m1.cpu().numpy())
            ref_nz2 = np.argwhere(m2.cpu().numpy())

            for _ in range(4):
                raw_ext = ctypes.c_void_p()
                assert driver.cuStreamCreate(ctypes.byref(raw_ext), 1) == 0
                try:
                    ext = torch.cuda.ExternalStream(raw_ext.value)
                    with torch.cuda.stream(ext):
                        w0 = int(wait_count())
                        nz_a = torch.nonzero(m1)
                        nz_a.sync(False, False)
                        w1 = int(wait_count())
                        nz_b = torch.nonzero(m2)
                        nz_b.sync(False, False)
                        w2 = int(wait_count())
                        sdpa_out = F.scaled_dot_product_attention(q_base, k_base, v_base)
                        sdpa_out.sync(False, False)
                    ext.synchronize()
                    assert w1 > w0, "ExternalStream borrow #1 must wait on prior scratch event"
                    assert w2 > w1, "Consecutive ExternalStream borrow #2 must also wait on event"
                    np.testing.assert_array_equal(nz_a.cpu().numpy(), ref_nz1)
                    np.testing.assert_array_equal(nz_b.cpu().numpy(), ref_nz2)
                    np.testing.assert_allclose(sdpa_out.cpu().numpy(), ref_sdpa, atol=2e-3, rtol=2e-3)
                    del nz_a, nz_b, sdpa_out, ext
                finally:
                    assert driver.cuStreamDestroy_v2(raw_ext) == 0
            owned_s.synchronize()
            torch.cuda.synchronize()
    finally:
        torch.cuda.set_stream(default_s)


# ---------------------------------------------------------------------------
# 19. Strided Transformer hot ops (`#18628` + `#18629`) on non-default stream
# ---------------------------------------------------------------------------

def test_strided_transformer_ops_execute_ordered_on_user_stream():
    require_accelerator("cuda")
    rng = np.random.default_rng(20261223)
    default_s = torch.cuda.default_stream()
    user_s = torch.cuda.Stream()
    prev_use_cuda = int(jt.flags.use_cuda)
    try:
        # Exercise per-tensor CUDA placement even when global use_cuda == 0.
        jt.flags.use_cuda = 0
        for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
            base_np = rng.standard_normal((4, 16, 128)).astype(np.float32)
            w_np = (1.0 + 0.1 * rng.standard_normal((128,))).astype(np.float32)
            b_np = (0.05 * rng.standard_normal((128,))).astype(np.float32)

            with torch.no_grad():
                base = torch.tensor(base_np, device="cuda", dtype=dt)
                w = torch.tensor(w_np, device="cuda", dtype=dt)
                b = torch.tensor(b_np, device="cuda", dtype=dt)
                base.sync(False, False)
                w.sync(False, False)
                b.sync(False, False)
                torch.cuda.synchronize()

                # Compute contiguous references on default stream first.
                ref_x = base.transpose(0, 1).contiguous()
                ref_rms = F.rms_norm(ref_x, (128,), w, 1e-5).cpu().float().numpy()
                ref_ln = F.layer_norm(ref_x, (128,), w, b, 1e-5).cpu().float().numpy()
                ref_sm = F.softmax(ref_x, dim=-1).cpu().float().numpy()
                torch.cuda.synchronize()

                # Execute producer + strided views + strided fast ops entirely on user_s.
                with torch.cuda.stream(user_s):
                    prod = base * 1.0
                    prod.sync(False, False)
                    x_strided = prod.transpose(0, 1)
                    assert not x_strided.is_contiguous()
                    out_rms = F.rms_norm(x_strided, (128,), w, 1e-5)
                    out_ln = F.layer_norm(x_strided, (128,), w, b, 1e-5)
                    out_sm = F.softmax(x_strided, dim=-1)
                    out_rms.sync(False, False)
                    out_ln.sync(False, False)
                    out_sm.sync(False, False)
                user_s.synchronize()

                np.testing.assert_allclose(out_rms.cpu().float().numpy(), ref_rms, atol=tol, rtol=tol)
                np.testing.assert_allclose(out_ln.cpu().float().numpy(), ref_ln, atol=tol, rtol=tol)
                np.testing.assert_allclose(out_sm.cpu().float().numpy(), ref_sm, atol=tol, rtol=tol)

        # Strided softmax forward + backward (`fast_softmax_bwd`) on user_s.
        x_bwd_np = rng.standard_normal((8, 6, 64)).astype(np.float32)
        dy_bwd_np = rng.standard_normal((6, 8, 64)).astype(np.float32)
        x_ref = torch.tensor(x_bwd_np, device="cuda", dtype=torch.float32, requires_grad=True)
        y_ref = F.softmax(x_ref.transpose(0, 1).contiguous(), dim=-1)
        (y_ref * torch.tensor(dy_bwd_np, device="cuda", dtype=torch.float32)).sum().backward()
        ref_grad = x_ref.grad.cpu().numpy()
        torch.cuda.synchronize()

        with torch.cuda.stream(user_s):
            x_u = torch.tensor(x_bwd_np, device="cuda", dtype=torch.float32, requires_grad=True)
            dy_u = torch.tensor(dy_bwd_np, device="cuda", dtype=torch.float32)
            x_t = x_u.transpose(0, 1)
            assert not x_t.is_contiguous()
            y_u = F.softmax(x_t, dim=-1)
            (y_u * dy_u).sum().backward()
            x_u.grad.sync(False, False)
        user_s.synchronize()
        np.testing.assert_allclose(x_u.grad.cpu().numpy(), ref_grad, atol=1e-4, rtol=1e-4)

        # Strided SDPA decode (`B=2`, `S=128`, `D=128`, split-K + flattened (B, Hq) grid) on user_s.
        with torch.no_grad():
            q_np = rng.standard_normal((2, 4, 1, 128)).astype(np.float32)
            k_bshd_np = rng.standard_normal((2, 128, 4, 128)).astype(np.float32)
            v_bshd_np = rng.standard_normal((2, 128, 4, 128)).astype(np.float32)
            q_c = torch.tensor(q_np, device="cuda", dtype=torch.float16)
            k_c = torch.tensor(k_bshd_np, device="cuda", dtype=torch.float16)
            v_c = torch.tensor(v_bshd_np, device="cuda", dtype=torch.float16)
            q_c.sync(False, False)
            k_c.sync(False, False)
            v_c.sync(False, False)
            torch.cuda.synchronize()

            ref_sdpa = F.scaled_dot_product_attention(
                q_c, k_c.transpose(1, 2).contiguous(), v_c.transpose(1, 2).contiguous()
            ).cpu().float().numpy()
            torch.cuda.synchronize()

            with torch.cuda.stream(user_s):
                k_strided = k_c.transpose(1, 2)
                v_strided = v_c.transpose(1, 2)
                assert not k_strided.is_contiguous() and not v_strided.is_contiguous()
                out_sdpa = F.scaled_dot_product_attention(q_c, k_strided, v_strided)
                out_sdpa.sync(False, False)
            user_s.synchronize()
            np.testing.assert_allclose(out_sdpa.cpu().float().numpy(), ref_sdpa, atol=3e-3, rtol=3e-3)
    finally:
        jt.flags.use_cuda = prev_use_cuda
        torch.cuda.set_stream(default_s)


def test_primary_ctx_verified_scope_and_hint_cache_stay_fail_closed():
    """Verify PrimaryCtxVerifiedScope and tl_last_primary_dev hint remain strictly
    fail-closed when a secondary CUcontext is pushed immediately after primary work."""
    require_accelerator("cuda")
    from _helpers.child_process import run_python_child

    child_code = r"""
import ctypes
import jittor as jt
import torch

driver = ctypes.CDLL("libcuda.so.1")
assert driver.cuInit(0) == 0
dev0 = ctypes.c_int()
assert driver.cuDeviceGet(ctypes.byref(dev0), 0) == 0

# Warm primary context, tl_last_primary_dev hint (via hint_device=-1 in sync_all),
# FastEagerCudaScope (add_), and try_run_single_cuda_op_fast (relu + sync).
x = torch.randn((128,), device="cuda", dtype=torch.float32)
x.add_(1.0)
y = torch.relu(x)
jt.sync([y], True)
jt.sync_all(True)

prim_ctx = ctypes.c_void_p()
assert driver.cuCtxGetCurrent(ctypes.byref(prim_ctx)) == 0
assert prim_ctx.value != 0

q_ctx = ctypes.c_void_p()
assert driver.cuCtxCreate_v2(ctypes.byref(q_ctx), 0, dev0) == 0
assert q_ctx.value and q_ctx.value != prim_ctx.value

def expect_fail(fn, label):
    try:
        fn()
    except RuntimeError as exc:
        assert "primary CUDA context" in str(exc), f"{label}: unexpected {exc}"
        return
    raise AssertionError(f"{label}: expected primary CUDA context RuntimeError")

try:
    expect_fail(lambda: jt.sync_all(True), "hint=-1 sync_all under Q")
    expect_fail(lambda: torch.empty((64,), device="cuda"), "SFRL alloc under Q")
    expect_fail(lambda: x.add_(2.0), "FastEagerCudaScope add_ under Q")
    expect_fail(lambda: jt.sync([torch.relu(x)], True), "single-op fast path under Q")
    cur = ctypes.c_void_p()
    assert driver.cuCtxGetCurrent(ctypes.byref(cur)) == 0
    assert cur.value == q_ctx.value
finally:
    assert driver.cuCtxSetCurrent(prim_ctx) == 0
    assert driver.cuCtxDestroy_v2(q_ctx) == 0

# Primary operations continue cleanly after restoring P.
x.add_(3.0)
z = torch.relu(x)
jt.sync([z], True)
jt.sync_all(True)
assert z.numel() == 128
print("VERIFIED_SCOPE_HINT_FAIL_CLOSED_OK")
"""
    proc = run_python_child(
        ["-c", child_code],
        env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": ""},
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "VERIFIED_SCOPE_HINT_FAIL_CLOSED_OK" in proc.stdout
