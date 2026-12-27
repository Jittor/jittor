"""Regression tests for Track 2B host dispatch fast paths (Part A).

Covers:
- Basic-slice Tensor.__setitem__ (4D KV-cache writes, strided slices, self-overlap
  safety, pending sources, storage version bumps, async-inflight preservation, errors)
- Strided storage views & GQA repeat chain (unsqueeze -> expand -> reshape/view ->
  contiguous, zero-copy verification, autograd expand backward)
- F.softmax / F.log_softmax dtype= argument & kernel-override epoch invalidation
- F.embedding C++ fast path (eager no_grad, training/pending autograd, fallbacks, device errors)
- NeoX RoPE C++ fast path & kernel-override epoch invalidation
- auto_replay_for dynamic-arg skip and subsequent static-arg stabilization
"""

import gc

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt
import jittor_utils
from _helpers.capability import require_accelerator
from jittor._runtime.dispatch import override_kernel


def _assert_close_f32(actual, expected, atol=1e-4, rtol=1e-4):
    np.testing.assert_allclose(
        actual.detach().cpu().float().numpy(),
        expected.detach().cpu().float().numpy(),
        atol=atol,
        rtol=rtol,
    )


# ---------------------------------------------------------------------------
# 1. Basic-slice __setitem__ fast path & edge cases
# ---------------------------------------------------------------------------

def test_basic_slice_setitem_kv_cache_and_strided_writes():
    require_accelerator("cuda")
    torch.manual_seed(201)
    for dt in (torch.float32, torch.bfloat16):
        tol = 1e-6 if dt == torch.float32 else 1e-2
        with torch.no_grad(), jt.flag_scope(use_cuda=1, async_flush_ops=1):
            cache = torch.zeros(2, 4, 16, 64, device="cuda", dtype=dt)
            ref = np.zeros((2, 4, 16, 64), dtype=np.float32)
            for pos in range(6):
                # Alternating finished and pending sources to stress async_exec_wait.
                src_raw = torch.randn(2, 4, 1, 64, device="cuda", dtype=dt)
                src = (src_raw + 0.5) if (pos % 2 == 1) else src_raw
                cache[:, :, pos:pos + 1, :] = src
                ref[:, :, pos:pos + 1, :] = src.cpu().float().numpy()
                # Cache must stay a finished buffer (never demoted to a lazy SetitemOp chain).
                assert cache.is_finished
            # Integer index along axis 2 (drops dim) and negative index.
            slot = torch.randn(2, 4, 64, device="cuda", dtype=dt)
            cache[:, :, -1, :] = slot
            ref[:, :, -1, :] = slot.cpu().float().numpy()
            # Ellipsis + strided step write.
            strided_src = torch.randn(2, 4, 4, 64, device="cuda", dtype=dt)
            cache[..., 8:16:2, :] = strided_src
            ref[..., 8:16:2, :] = strided_src.cpu().float().numpy()
            np.testing.assert_allclose(cache.cpu().float().numpy(), ref, atol=tol, rtol=tol)


def test_basic_slice_setitem_self_overlap_noncontig_and_errors():
    require_accelerator("cuda")
    with torch.no_grad():
        # Self-overlapping shifts must never alias-corrupt in place.
        arr = np.arange(20, dtype=np.float32)
        x = torch.tensor(arr, device="cuda")
        x[1:] = x[:-1]
        expected = arr.copy()
        expected[1:] = expected[:-1]
        np.testing.assert_array_equal(x.cpu().numpy(), expected)

        y = torch.tensor(arr, device="cuda")
        y[:-1] = y[1:]
        expected2 = arr.copy()
        expected2[:-1] = expected2[1:]
        np.testing.assert_array_equal(y.cpu().numpy(), expected2)

        # Non-contiguous source falls back cleanly and writes exact transposed data.
        dst = torch.zeros(4, 6, device="cuda", dtype=torch.float32)
        src_base = torch.arange(24, device="cuda", dtype=torch.float32).reshape(6, 4)
        src_t = src_base.transpose(0, 1)
        dst[:, :] = src_t
        np.testing.assert_array_equal(dst.cpu().numpy(), src_base.cpu().numpy().T)

        # Out-of-bounds and shape mismatch must fail cleanly.
        with pytest.raises((IndexError, RuntimeError, ValueError)):
            dst[10, :] = torch.zeros(6, device="cuda")
        with pytest.raises((RuntimeError, ValueError)):
            dst[0:2, :] = torch.zeros(3, 6, device="cuda")


def test_basic_slice_setitem_version_counter_and_autograd():
    require_accelerator("cuda")
    # In-place slice write on a tensor must bump its storage version and
    # preserve correct autograd behavior for non-leaf slices.
    buf = torch.zeros(4, 8, device="cuda", dtype=torch.float32)
    ver_before = buf._version
    with torch.no_grad():
        buf[1:3, :] = torch.ones(2, 8, device="cuda", dtype=torch.float32)
    assert buf._version > ver_before

    # Writing into a non-leaf tensor that requires_grad routes through autograd-safe path.
    base = torch.zeros(4, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    src = torch.ones(2, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    out = base + 0.0
    out[1:3, :] = src * 3.0
    out.sum().backward()
    assert src.grad is not None
    np.testing.assert_allclose(src.grad.cpu().numpy(), np.full((2, 8), 3.0, dtype=np.float32))
    expected_base_grad = np.ones((4, 8), dtype=np.float32)
    expected_base_grad[1:3, :] = 0.0
    np.testing.assert_allclose(base.grad.cpu().numpy(), expected_base_grad)


# ---------------------------------------------------------------------------
# 2. Strided views & GQA repeat chain (unsqueeze -> expand -> reshape/contiguous)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.int64])
def test_cuda_transpose_materializes_independent_dense_storage(dtype):
    require_accelerator("cuda")
    data = np.arange(21, dtype=dtype).reshape(3, 7)
    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        source = torch.tensor(data, device="cuda").sync()
        view = source.t()
        assert not view.is_contiguous()
        assert view.data_ptr() == source.data_ptr()
        dense = view.contiguous()
        assert dense.is_contiguous()
        assert dense.location() == "device"
        assert dense.data_ptr() != source.data_ptr()
        assert dense.dtype == source.dtype
        np.testing.assert_array_equal(dense.cpu().numpy(), data.T)


def test_strided_gqa_repeat_chain_zero_copy_and_materialize():
    require_accelerator("cuda")
    torch.manual_seed(202)
    for dt in (torch.float32, torch.bfloat16):
        tol = 1e-6 if dt == torch.float32 else 1e-2
        with torch.no_grad():
            cache = torch.randn(1, 4, 32, 64, device="cuda", dtype=dt)
            kv = cache[:, :, :11, :]
            kv_ptr = kv.data_ptr()
            # Zero-copy strided unsqueeze & expand over a non-contiguous slice.
            unsq = kv.unsqueeze(2)
            assert unsq.shape == (1, 4, 1, 11, 64)
            assert unsq.data_ptr() == kv_ptr
            exp = unsq.expand(1, 4, 3, 11, 64)
            assert exp.shape == (1, 4, 3, 11, 64)
            assert exp.data_ptr() == kv_ptr
            # Reshape materializes through cuda_fast_strided_to_dense.
            rep = exp.reshape(1, 12, 11, 64)
            assert rep.is_contiguous()
            # Contiguous on stride-0 expanded view matches as well.
            exp_contig = exp.contiguous()
            assert exp_contig.is_contiguous()

            ref = np.repeat(cache.cpu().float().numpy()[:, :, :11, :], 3, axis=1)
            np.testing.assert_allclose(rep.cpu().float().numpy(), ref, atol=tol, rtol=tol)
            np.testing.assert_allclose(
                exp_contig.cpu().float().numpy().reshape(1, 12, 11, 64), ref, atol=tol, rtol=tol
            )

            # Incompatible .view() on non-contiguous expanded tensor must raise RuntimeError.
            with pytest.raises(RuntimeError):
                _ = exp.view(1, 12, 11, 64)


def test_expand_and_reshape_pending_and_autograd_parity():
    devs = [torch.device("cpu")]
    if jt.compiler.has_cuda:
        devs.append(torch.device("cuda"))
    for dev in devs:
        # Pending input (non-finished) + prepended dim + -1 dim + autograd sum reduction.
        x = torch.randn(4, 1, 8, device=dev, dtype=torch.float32, requires_grad=True)
        pending = x * 2.0
        exp = pending.expand(3, -1, 5, -1)
        assert exp.shape == (3, 4, 5, 8)
        y = exp.reshape(12, 40)
        y.sum().backward()
        assert x.grad is not None
        # Each element was multiplied by 2 and broadcast 3 * 5 = 15 times -> grad = 30.
        np.testing.assert_allclose(
            x.grad.cpu().numpy(), np.full((4, 1, 8), 30.0, dtype=np.float32), atol=1e-4
        )


# ---------------------------------------------------------------------------
# 3. F.softmax / F.log_softmax dtype= & kernel override invalidation
# ---------------------------------------------------------------------------

def test_softmax_dtype_kwarg_and_autograd_parity():
    devs = [torch.device("cpu")]
    if jt.compiler.has_cuda:
        devs.append(torch.device("cuda"))
    torch.manual_seed(203)
    for dev in devs:
        dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        x = torch.randn(2, 4, 17, device=dev, dtype=dt)
        with torch.no_grad():
            for dim in (-1, 1):
                sm32 = F.softmax(x, dim=dim, dtype=torch.float32)
                lsm32 = F.log_softmax(x, dim=dim, dtype=torch.float32)
                assert sm32.dtype == torch.float32 and lsm32.dtype == torch.float32
                ref_sm = F.softmax(x.float(), dim=dim)
                ref_lsm = F.log_softmax(x.float(), dim=dim)
                _assert_close_f32(sm32, ref_sm, atol=1e-5, rtol=1e-5)
                _assert_close_f32(lsm32, ref_lsm, atol=1e-5, rtol=1e-5)
            if dev.type == "cuda":
                sm16 = F.softmax(x, dim=-1, dtype=torch.float16)
                assert sm16.dtype == torch.float16
                _assert_close_f32(sm16, F.softmax(x.float(), dim=-1), atol=2e-2, rtol=2e-2)

        # Autograd backward with dtype=torch.float32.
        xg1 = x.detach().float().clone().requires_grad_(True)
        xg2 = x.detach().float().clone().requires_grad_(True)
        w = torch.randn_like(xg1)
        (F.softmax(xg1, dim=-1, dtype=torch.float32) * w).sum().backward()
        (F.softmax(xg2, dim=-1) * w).sum().backward()
        _assert_close_f32(xg1.grad, xg2.grad, atol=1e-5, rtol=1e-5)


def test_functional_epoch_cache_invalidates_on_override_kernel():
    require_accelerator("cuda")
    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.float32)
    w = torch.ones(64, device="cuda", dtype=torch.float32)
    # Warm up C++ epoch caches first.
    with torch.no_grad():
        base_sm = F.softmax(x, dim=-1)
        base_silu = F.silu(x)
        base_rms = F.rms_norm(x, (64,), w, 1e-6)

    seen = {"sm": 0, "silu": 0, "rms": 0}

    def custom_sm(inp, log=False, dim=-1):
        seen["sm"] += 1
        return torch.full_like(inp, 0.125)

    def custom_silu(inp, inplace=False):
        seen["silu"] += 1
        return inp + 7.0

    def custom_rms(inp, weight=None, eps=1e-6):
        seen["rms"] += 1
        return inp + 3.0

    with torch.no_grad():
        with override_kernel("nn.softmax", "cuda", custom_sm):
            out_sm = F.softmax(x, dim=-1)
            assert seen["sm"] == 1
            np.testing.assert_allclose(out_sm.cpu().numpy(), 0.125)
        with override_kernel("nn.silu", "cuda", custom_silu):
            out_silu = F.silu(x)
            assert seen["silu"] == 1
            _assert_close_f32(out_silu, x + 7.0)
        with override_kernel("nn.rms_norm.single_round.inference", "cuda", custom_rms):
            out_rms = F.rms_norm(x, (64,), w, 1e-6)
            assert seen["rms"] == 1
            _assert_close_f32(out_rms, x + 3.0)

        # Also verify F.embedding epoch cache invalidates on nn.embedding override.
        emb_w = torch.randn(8, 16, device="cuda", dtype=torch.float32)
        emb_i = torch.tensor([1, 3], device="cuda", dtype=torch.int64)
        base_emb = F.embedding(emb_i, emb_w)
        emb_hits = [0]

        def custom_emb(inp, wt, *a, **kw):
            emb_hits[0] += 1
            return torch.full((2, 16), 9.0, device="cuda", dtype=torch.float32)

        with override_kernel("nn.embedding", "cuda", custom_emb):
            out_emb = F.embedding(emb_i, emb_w)
            assert emb_hits[0] == 1
            np.testing.assert_allclose(out_emb.cpu().numpy(), 9.0)
        _assert_close_f32(F.embedding(emb_i, emb_w), base_emb, atol=1e-6)
        assert emb_hits[0] == 1

        # After exiting overrides, epoch cache re-enables fast paths cleanly.
        _assert_close_f32(F.softmax(x, dim=-1), base_sm, atol=1e-6)
        _assert_close_f32(F.silu(x), base_silu, atol=1e-6)
        _assert_close_f32(F.rms_norm(x, (64,), w, 1e-6), base_rms, atol=1e-6)
        assert seen == {"sm": 1, "silu": 1, "rms": 1}


# ---------------------------------------------------------------------------
# 4. F.embedding C++ fast path
# ---------------------------------------------------------------------------

def test_embedding_fast_path_eager_autograd_and_fallbacks():
    devs = [torch.device("cpu")]
    if jt.compiler.has_cuda:
        devs.append(torch.device("cuda"))
    torch.manual_seed(204)
    for dev in devs:
        dtypes = (torch.float32, torch.bfloat16) if dev.type == "cuda" else (torch.float32,)
        for dt in dtypes:
            tol = 1e-5 if dt == torch.float32 else 2e-2
            weight = torch.randn(32, 48, device=dev, dtype=dt)
            for idx_dt in (torch.int64, torch.int32):
                idx = torch.tensor([[0, 5, 5, 31], [3, 12, 0, 7]], device=dev, dtype=idx_dt)
                with torch.no_grad():
                    out = F.embedding(idx, weight)
                    ref = weight.cpu().float().numpy()[idx.cpu().numpy()]
                    np.testing.assert_allclose(out.cpu().float().numpy(), ref, atol=tol, rtol=tol)
                    assert out.device == weight.device and out.dtype == dt

        # Autograd backward with duplicate indices and pending weight.
        w_grad = torch.randn(16, 12, device=dev, dtype=torch.float32, requires_grad=True)
        idx_dup = torch.tensor([1, 3, 1, 1], device=dev, dtype=torch.int64)
        out_g = F.embedding(idx_dup, w_grad + 0.0)
        g_out = torch.arange(48, device=dev, dtype=torch.float32).reshape(4, 12)
        (out_g * g_out).sum().backward()
        assert w_grad.grad is not None
        expected_g = np.zeros((16, 12), dtype=np.float32)
        g_np = g_out.cpu().numpy()
        for row_i, tok in enumerate((1, 3, 1, 1)):
            expected_g[tok] += g_np[row_i]
        np.testing.assert_allclose(w_grad.grad.cpu().numpy(), expected_g, atol=1e-5)

        # padding_idx fallback must zero out gradient for padded index.
        w_pad = torch.randn(8, 6, device=dev, dtype=torch.float32, requires_grad=True)
        F.embedding(torch.tensor([0, 2, 0], device=dev), w_pad, padding_idx=0).sum().backward()
        np.testing.assert_allclose(w_pad.grad[0].cpu().numpy(), np.zeros(6, dtype=np.float32))
        np.testing.assert_allclose(w_pad.grad[2].cpu().numpy(), np.ones(6, dtype=np.float32))


# ---------------------------------------------------------------------------
# 5. NeoX RoPE C++ fast path & override invalidation
# ---------------------------------------------------------------------------

def test_neox_rope_fast_path_and_override_invalidation():
    require_accelerator("cuda")
    torch.manual_seed(205)
    for dt in (torch.float32, torch.bfloat16):
        tol = 1e-5 if dt == torch.float32 else 2e-2
        for head_dim in (64, 128):
            q = torch.randn(1, 8, 1, head_dim, device="cuda", dtype=dt)
            cos = torch.randn(1, 1, 1, head_dim, device="cuda", dtype=dt)
            sin = torch.randn(1, 1, 1, head_dim, device="cuda", dtype=dt)
            half = head_dim // 2
            q_np = q.cpu().float().numpy()
            cos_np = cos.cpu().float().numpy()
            sin_np = sin.cpu().float().numpy()
            rot_np = np.concatenate((-q_np[..., half:], q_np[..., :half]), axis=-1)
            ref = q_np * cos_np + rot_np * sin_np

            for use_cuda in (1, 0):
                with torch.no_grad(), jt.flag_scope(use_cuda=use_cuda):
                    out = q * cos + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin
                    assert out.is_cuda and out.dtype == dt
                    np.testing.assert_allclose(out.cpu().float().numpy(), ref, atol=tol, rtol=tol)

    # Kernel override must invalidate C++ NeoX RoPE cache immediately.
    q = torch.randn(1, 4, 1, 64, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
    hits = [0]

    def custom_rope(x, c, s):
        hits[0] += 1
        return torch.zeros_like(x)

    with torch.no_grad():
        _ = q * cos + torch.cat((-q[..., 32:], q[..., :32]), dim=-1) * sin
        with override_kernel("nn.neox_rope.inference", "cuda", custom_rope):
            overridden = q * cos + torch.cat((-q[..., 32:], q[..., :32]), dim=-1) * sin
            assert hits[0] == 1
            np.testing.assert_array_equal(overridden.cpu().float().numpy(), np.zeros((1, 4, 1, 64)))
        restored = q * cos + torch.cat((-q[..., 32:], q[..., :32]), dim=-1) * sin
        assert hits[0] == 1
        assert float(restored.float().abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# 6. auto_replay_for dynamic-arg bypass + stabilization
# ---------------------------------------------------------------------------

def test_auto_replay_dynamic_pos_bypass_and_restabilization():
    require_accelerator("cuda")

    class _StepMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 16, bias=False)

        def forward(self, x, pos):
            return self.proj(x) + float(pos)

    mod = _StepMod().cuda()
    x = torch.randn(1, 16, device="cuda", dtype=torch.float32)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=1):
        # Dynamic advancing pos should skip parameter-tree scans cleanly and produce exact outputs.
        for pos in range(6):
            y = mod(x, pos)
            ref = F.linear(x, mod.proj.weight) + float(pos)
            _assert_close_f32(y, ref, atol=1e-5, rtol=1e-5)

        # Re-stabilizing pos must remain accurate across repeated calls.
        for _ in range(4):
            y_static = mod(x, 7)
            ref_static = F.linear(x, mod.proj.weight) + 7.0
            _assert_close_f32(y_static, ref_static, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 7. P1-6: Vectorized slice write alignment matrix on unaligned destination views
# ---------------------------------------------------------------------------

def test_basic_slice_setitem_unaligned_dst_vec16_matrix():
    require_accelerator("cuda")
    torch.manual_seed(207)
    # Cover dst views whose base pointer is NOT 16B-aligned while (dst + base_offset * elem_bytes)
    # IS 16B-aligned (e.g. fp32 base[1:25].view(3, 8)[:, 3:7] = src) so vec16 must advance the
    # destination pointer instead of integer-dividing base_offset by scale.
    cases = [
        (torch.float32, 32, (3, 8), (0, 1, 2, 3, 5), (0, 1, 2, 3, 4), 4),
        (torch.float16, 64, (3, 16), (0, 1, 2, 3, 5, 7), (0, 1, 3, 5, 7, 8), 8),
        (torch.bfloat16, 64, (3, 16), (0, 1, 2, 3, 5, 7), (0, 1, 3, 5, 7, 8), 8),
    ]
    vec16_before = int(jt.core._cuda_fast_slice_write_vec16_count())
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, async_flush_ops=0):
        for dt, total_len, view_shape, view_offs, col_starts, width in cases:
            rows, cols = view_shape
            numel = rows * cols
            tol = 1e-6 if dt == torch.float32 else 1e-2
            for view_off in view_offs:
                for col_start in col_starts:
                    base = torch.arange(total_len, device="cuda", dtype=dt)
                    src = (torch.arange(rows * width, device="cuda", dtype=dt).view(rows, width) + 100.0)
                    base.sync()
                    src.sync()
                    ref = base.cpu().float().numpy().copy()
                    dst = base[view_off:view_off + numel].view(rows, cols)
                    exec_before = int(jt.flags.exec_called)
                    case_vec16_before = int(jt.core._cuda_fast_slice_write_vec16_count())
                    dst[:, col_start:col_start + width] = src
                    # Positively verify the C++ eager basic-slice fast path ran
                    # directly on finished storage (no lazy SetitemOp / executor fallback).
                    assert base.is_finished
                    assert int(jt.flags.exec_called) == exec_before
                    # Verify the 16B-vectorized uint4 path fires on unaligned-base /
                    # aligned-target cases (e.g. fp32 base[1:] + col_start=3 => 16B aligned).
                    if dt == torch.float32 and view_off == 1 and col_start == 3:
                        assert int(jt.core._cuda_fast_slice_write_vec16_count()) > case_vec16_before
                    ref_view = ref[view_off:view_off + numel].reshape(rows, cols)
                    ref_view[:, col_start:col_start + width] = src.cpu().float().numpy()
                    np.testing.assert_allclose(base.cpu().float().numpy(), ref, atol=tol, rtol=tol)
    assert int(jt.core._cuda_fast_slice_write_vec16_count()) > vec16_before


# ---------------------------------------------------------------------------
# 8. P1-7: eager_setitem_call catches saved async_exec_wait worker exceptions
# ---------------------------------------------------------------------------

def test_eager_setitem_surfaces_saved_async_worker_exception():
    require_accelerator("cuda")
    probe = jittor_utils.compile_module(r'''
#include "bindings/pyjt/py_converter.h"
#include "runtime/async_exec.h"
#include <stdexcept>
namespace jittor {
// @pyjt(submit_failing_async_job)
bool submit_failing_async_job() {
    async_exec_wait();
    if (!async_exec_placed()) return false;
    async_exec_submit([] {
        throw std::runtime_error("setitem-async-worker-probe");
    });
    return true;
}
}
''', jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

    with torch.no_grad():
        dst = torch.zeros(4, 8, device="cuda", dtype=torch.float32)
        src = torch.ones(1, 8, device="cuda", dtype=torch.float32) * 3.0
        dst.sync()
        src.sync()
        if not probe.submit_failing_async_job():
            pytest.skip("environment: async worker thread unavailable under current CPU affinity")
        with pytest.raises(RuntimeError, match="setitem-async-worker-probe"):
            dst[0:1, :] = src
        # Subsequent eager slice write must recover and succeed cleanly.
        dst[0:1, :] = src
        np.testing.assert_allclose(dst[0].cpu().numpy(), np.full(8, 3.0, dtype=np.float32))


# ---------------------------------------------------------------------------
# 9. P2-3: expand() leading singleton dims preserve contiguous strides
# ---------------------------------------------------------------------------

def test_expand_leading_singleton_dim_stride_parity():
    devs = [torch.device("cpu")]
    if jt.compiler.has_cuda:
        devs.append(torch.device("cuda"))
    for dev in devs:
        with torch.no_grad():
            x = torch.arange(6, device=dev, dtype=torch.float32).reshape(2, 3)
            x.sync()
            e1 = x.expand(1, 2, 3)
            assert e1.stride() == (6, 3, 1)
            assert e1.data_ptr() == x.data_ptr()

            e2 = x.expand(1, 1, 2, 3)
            assert e2.stride() == (6, 6, 3, 1)
            assert e2.data_ptr() == x.data_ptr()

            e3 = x.expand(4, 1, 2, 3)
            assert e3.stride() == (0, 6, 3, 1)
            assert e3.data_ptr() == x.data_ptr()

            y = torch.arange(3, device=dev, dtype=torch.float32).reshape(1, 3)
            y.sync()
            e4 = y.expand(1, 4, 3)
            assert e4.stride() == (0, 0, 1)

            xt = torch.arange(12, device=dev, dtype=torch.float32).reshape(4, 3).transpose(0, 1)
            xt.sync()
            assert xt.stride() == (1, 3)
            et = xt.expand(1, 3, 4)
            assert et.stride() == (3, 1, 3)
            np.testing.assert_array_equal(
                et.contiguous().cpu().numpy(),
                np.arange(12, dtype=np.float32).reshape(4, 3).T[None, :, :],
            )


# ---------------------------------------------------------------------------
# 10. P2-5: Positive fast-path contracts (VarStorage, auto_replay_for, RoPE fusion)
# ---------------------------------------------------------------------------

def test_fast_path_contracts_var_storage_auto_replay_and_rope_selection(monkeypatch):
    require_accelerator("cuda")

    # A. VarStorage owner-deletion survival + saved-tensor in-place version invalidation.
    with torch.no_grad():
        owner = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6)
        view = owner[1:3, 2:6]
        expected_view = np.arange(24, dtype=np.float32).reshape(4, 6)[1:3, 2:6]
        view_ptr = view.data_ptr()
        del owner
        gc.collect()
        assert view.data_ptr() == view_ptr
        np.testing.assert_array_equal(view.cpu().numpy(), expected_view)

    # In-place basic slice write on a tensor saved for backward must bump storage version
    # and raise a RuntimeError during backward.
    a = torch.randn(4, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    saved = a.sin()
    out = (saved * saved).sum()
    with torch.no_grad():
        saved[0:2, :] = torch.zeros(2, 8, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError):
        out.backward()

    # B. auto_replay_for state transitions: dynamic arg_misses >= 2 bypasses _module_vars,
    #    restabilization resets arg_misses -> creates replay, and repeated recaptures set give_up.
    import jittor._runtime.graph_replay as gr_mod

    class _TrackMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False)

        def forward(self, x, pos):
            return self.lin(x) + float(pos)

    mod = _TrackMod().cuda()
    x = torch.randn(1, 16, device="cuda", dtype=torch.float32)
    walk_calls = [0]
    orig_module_vars = gr_mod._module_vars

    def _counting_module_vars(m):
        walk_calls[0] += 1
        return orig_module_vars(m)

    monkeypatch.setattr(gr_mod, "_module_vars", _counting_module_vars)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=1):
        _ = mod(x, 0)
        _ = mod(x, 1)
        _ = mod(x, 2)
        walks_at_2 = walk_calls[0]
        _ = mod(x, 3)
        _ = mod(x, 4)
        state = mod.__dict__["_auto_graph_replay"]
        assert state.arg_misses >= 2
        # Bypass skipped full parameter-tree walks while pos kept advancing.
        assert walk_calls[0] == walks_at_2

        # Restabilize on static pos=5 -> arg_misses resets to 0 and replay activates.
        for _ in range(4):
            _ = mod(x, 5)
        assert state.arg_misses == 0
        assert state.replay is not None

        # Repeatedly rebind parameter after replay capture -> triggers give_up.
        for step_k in range(gr_mod._GIVE_UP_AFTER + 2):
            mod.lin.weight = nn.Parameter(
                torch.randn(16, 16, device="cuda", dtype=torch.float32), requires_grad=False
            )
            for _ in range(3):
                _ = mod(x, 5)
        assert state.give_up

    # C. RoPE C++ fused fast-path positive assertion: fused expression produces a single
    #    3-input fused op (`q`, `cos`, `sin`) rather than unfused binary `add`.
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0, async_flush_ops=0):
        q = torch.randn(1, 4, 1, 64, device="cuda", dtype=torch.bfloat16)
        cos = torch.randn(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
        sin = torch.randn(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
        rope_out = q * cos + torch.cat((-q[..., 32:], q[..., :32]), dim=-1) * sin
        assert rope_out._producer_name() == "code"
        assert len(rope_out._inputs()) == 3
