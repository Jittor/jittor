"""Regression tests for Batch 2 NN/vision/pooling/RNN/ConvTranspose issues.

Covers:
- #18405: BCE backward edge cases, LayerNorm/GroupNorm Hessians, weight=None norms
- #18406: Pooling boundaries, Torch max_pool2d/3d positional flags, adaptive_max_pool2d,
          CUDA float64 grid_sample & second derivatives for avg_pool2d/interpolate
- #18409: SDPA backward with broadcasted batch and head dimensions
- #18412: Unbatched 2D & PackedSequence RNN/GRU/LSTM inputs and PackedSequence transfers
- #18413: Grouped CPU ConvTranspose1d/2d, unbatched inputs, and output_size
- #18414: Embedding negative padding_idx, max_norm inf/0 norms, EmbeddingBag empty/max
"""

from contextlib import nullcontext
import math
import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, PackedSequence


def _devices():
    devs = ["cpu"]
    if jt.has_cuda:
        devs.append("cuda")
    return devs


def _ctx(device):
    if device == "cuda":
        return jt.flag_scope(use_cuda=1)
    return jt.flag_scope(use_cuda=0)


def _no_fallback(device):
    return forbid_backend_fallbacks() if device == "cuda" else nullcontext()


def _check_loc(t, device):
    t.sync()
    expected = "device" if device == "cuda" else "cpu"
    assert t.location() == expected, f"Expected {expected}, got {t.location()}"
    return t.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# #18405: BCE edge cases, LayerNorm/GroupNorm Hessians, weight=None norms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_18405_bce_with_logits_zero_and_large_logits(device, dtype):
    with _ctx(device), _no_fallback(device):
        target = torch.tensor([1.0, 0.0], dtype=dtype, device=device)
        weight = torch.tensor([1.0, 1.0], dtype=dtype, device=device)

        # Weighted zero logits
        x = torch.tensor([0.0, 0.0], dtype=dtype, device=device, requires_grad=True)
        loss = F.binary_cross_entropy_with_logits(x, target, weight=weight, reduction="sum")
        (gx,) = torch.autograd.grad(loss, x)
        np.testing.assert_allclose(_check_loc(loss, device), 2.0 * math.log(2.0), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_check_loc(gx, device), [-0.5, 0.5], rtol=1e-5, atol=1e-6)

        # Unweighted zero logits
        x2 = torch.tensor([0.0, 0.0], dtype=dtype, device=device, requires_grad=True)
        loss2 = F.binary_cross_entropy_with_logits(x2, target, reduction="sum")
        (gx2,) = torch.autograd.grad(loss2, x2)
        np.testing.assert_allclose(_check_loc(gx2, device), [-0.5, 0.5], rtol=1e-5, atol=1e-6)

        # pos_weight zero logits
        pw = torch.tensor([3.0, 3.0], dtype=dtype, device=device)
        x3 = torch.tensor([0.0, 0.0], dtype=dtype, device=device, requires_grad=True)
        loss3 = F.binary_cross_entropy_with_logits(x3, target, pos_weight=pw, reduction="sum")
        (gx3,) = torch.autograd.grad(loss3, x3)
        # d/dx [(1-t)*x + ((pw-1)*t+1)*softplus(-x)] at x=0: (1-t) - 0.5*((pw-1)*t+1)
        # t=1 -> 0 - 0.5*3 = -1.5; t=0 -> 1 - 0.5*1 = 0.5
        np.testing.assert_allclose(_check_loc(gx3, device), [-1.5, 0.5], rtol=1e-5, atol=1e-6)

        # Large finite logits retain accurate loss and non-zero wrong-sign grad
        x4 = torch.tensor([-60.0, 60.0], dtype=dtype, device=device, requires_grad=True)
        loss4 = F.binary_cross_entropy_with_logits(x4, target, weight=weight, reduction="sum")
        (gx4,) = torch.autograd.grad(loss4, x4)
        np.testing.assert_allclose(_check_loc(loss4, device), 120.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(_check_loc(gx4, device), [-1.0, 1.0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_18405_bce_probability_endpoints_and_clamp(device, dtype):
    with _ctx(device), _no_fallback(device):
        target = torch.tensor([1.0, 0.0], dtype=dtype, device=device)
        weight = torch.tensor([1.0, 1.0], dtype=dtype, device=device)
        for use_weight in (True, False):
            p = torch.tensor([0.0, 1.0], dtype=dtype, device=device, requires_grad=True)
            loss = F.binary_cross_entropy(
                p, target, weight=weight if use_weight else None, reduction="sum"
            )
            (gp,) = torch.autograd.grad(loss, p)
            np.testing.assert_allclose(_check_loc(loss, device), 200.0, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(_check_loc(gp, device), [-1e12, 1e12], rtol=1e-5)

        if dtype == torch.float64:
            p_tiny = torch.tensor([1e-15], dtype=torch.float64, device=device, requires_grad=True)
            t1 = torch.tensor([1.0], dtype=torch.float64, device=device)
            w_half = torch.tensor([0.5], dtype=torch.float64, device=device)
            loss_tiny = F.binary_cross_entropy(p_tiny, t1, weight=w_half, reduction="sum")
            (g_tiny,) = torch.autograd.grad(loss_tiny, p_tiny)
            np.testing.assert_allclose(_check_loc(g_tiny, device), [-5e11], rtol=1e-6)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_18405_layernorm_and_groupnorm_hessians(device, dtype):
    with _ctx(device), _no_fallback(device):
        for data, norm in (
            ([[1.0, 3.0]], lambda x: F.layer_norm(x, (2,), eps=0.25)),
            ([[[1.0, 3.0]]], lambda x: F.group_norm(x, 1, eps=0.25)),
        ):
            x = torch.tensor(data, dtype=dtype, device=device, requires_grad=True)
            y = norm(x)
            (g,) = torch.autograd.grad((y * y).sum(), x, create_graph=True)
            (h,) = torch.autograd.grad(g.reshape(-1)[0], x)
            np.testing.assert_allclose(_check_loc(g.reshape(-1), device), [-0.32, 0.32], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(_check_loc(h.reshape(-1), device), [-0.352, 0.352], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_18405_group_norm_and_batch_norm_none_affine(device):
    with _ctx(device), _no_fallback(device):
        x = torch.tensor(
            [[[1.0, 3.0], [2.0, 7.0], [4.0, 6.0], [5.0, 8.0]]],
            dtype=torch.float64,
            device=device,
        )
        rm = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64, device=device)
        rv = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64, device=device)

        gn_none = F.group_norm(x, 2, weight=None, bias=None)
        gn_unit = F.group_norm(x, 2)
        np.testing.assert_allclose(_check_loc(gn_none, device), _check_loc(gn_unit, device), rtol=1e-6, atol=1e-6)

        bn_eval_none = F.batch_norm(x, rm, rv, weight=None, bias=None, training=False)
        bn_eval_unit = F.batch_norm(x, rm, rv, training=False)
        np.testing.assert_allclose(_check_loc(bn_eval_none, device), _check_loc(bn_eval_unit, device), rtol=1e-6, atol=1e-6)

        bn_train_none = F.batch_norm(x, None, None, weight=None, bias=None, training=True)
        bn_train_unit = F.batch_norm(x, None, None, training=True)
        np.testing.assert_allclose(_check_loc(bn_train_none, device), _check_loc(bn_train_unit, device), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# #18409: SDPA broadcast backward
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_18409_sdpa_broadcast_backward(device, dtype):
    with _ctx(device), _no_fallback(device):
        # Exact analytical case from #18409
        q = torch.ones((2, 1, 2, 1), dtype=dtype, device=device, requires_grad=True)
        k = torch.zeros((1, 1, 2, 1), dtype=dtype, device=device, requires_grad=True)
        v = torch.tensor([[[[2.0], [6.0]]]], dtype=dtype, device=device, requires_grad=True)
        out = F.scaled_dot_product_attention(q, k, v)
        dq, dk, dv = torch.autograd.grad(out.sum(), (q, k, v))
        np.testing.assert_allclose(_check_loc(out, device), np.full((2, 1, 2, 1), 4.0), rtol=1e-5, atol=1e-6)
        assert tuple(dq.shape) == (2, 1, 2, 1)
        assert tuple(dk.shape) == (1, 1, 2, 1)
        assert tuple(dv.shape) == (1, 1, 2, 1)
        np.testing.assert_allclose(_check_loc(dq, device), np.zeros((2, 1, 2, 1)), atol=1e-5)
        np.testing.assert_allclose(_check_loc(dk, device), [[[[-4.0], [4.0]]]], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(_check_loc(dv, device), [[[[2.0], [2.0]]]], rtol=1e-5, atol=1e-5)

        # All implicit broadcast combinations vs explicit expand reference
        rng = np.random.default_rng(18409)
        variants = [
            ((1, 2, 3, 4), (2, 2, 3, 4), (2, 2, 3, 4)),  # broadcast Q batch
            ((2, 2, 3, 4), (1, 2, 3, 4), (2, 2, 3, 4)),  # broadcast K batch
            ((2, 2, 3, 4), (2, 2, 3, 4), (1, 2, 3, 4)),  # broadcast V batch
            ((2, 2, 3, 4), (2, 1, 3, 4), (2, 1, 3, 4)),  # singleton head enable_gqa=False
            ((1, 2, 3, 4), (2, 1, 3, 4), (2, 1, 3, 4)),  # both batch and head
        ]
        for qs, ks, vs in variants:
            qa = rng.standard_normal(qs)
            ka = rng.standard_normal(ks)
            va = rng.standard_normal(vs)

            q1 = torch.tensor(qa, dtype=dtype, device=device, requires_grad=True)
            k1 = torch.tensor(ka, dtype=dtype, device=device, requires_grad=True)
            v1 = torch.tensor(va, dtype=dtype, device=device, requires_grad=True)
            y1 = F.scaled_dot_product_attention(q1, k1, v1)
            dq1, dk1, dv1 = torch.autograd.grad((y1 * y1).sum(), (q1, k1, v1))

            q2 = torch.tensor(qa, dtype=dtype, device=device, requires_grad=True)
            k2 = torch.tensor(ka, dtype=dtype, device=device, requires_grad=True)
            v2 = torch.tensor(va, dtype=dtype, device=device, requires_grad=True)
            target_bh = (max(qs[0], ks[0], vs[0]), max(qs[1], ks[1], vs[1]))
            y2 = F.scaled_dot_product_attention(
                q2.expand(target_bh + qs[2:]),
                k2.expand(target_bh + ks[2:]),
                v2.expand(target_bh + vs[2:]),
            )
            dq2, dk2, dv2 = torch.autograd.grad((y2 * y2).sum(), (q2, k2, v2))

            assert tuple(dq1.shape) == qs
            assert tuple(dk1.shape) == ks
            assert tuple(dv1.shape) == vs
            np.testing.assert_allclose(_check_loc(y1, device), _check_loc(y2, device), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(_check_loc(dq1, device), _check_loc(dq2, device), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(_check_loc(dk1, device), _check_loc(dk2, device), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(_check_loc(dv1, device), _check_loc(dv2, device), rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# #18414: Embedding negative padding_idx, max_norm inf/0, EmbeddingBag
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_18414_embedding_negative_padding_and_max_norm(device):
    with _ctx(device), _no_fallback(device):
        idx = torch.tensor([0, 1, 1], dtype=torch.int64, device=device)
        for scale_freq, max_n in ((True, None), (False, None), (False, 1.0)):
            w_neg = torch.tensor([[3.0, 4.0], [6.0, 8.0]], dtype=torch.float64, device=device, requires_grad=True)
            out_neg = F.embedding(idx, w_neg, padding_idx=-1, max_norm=max_n, scale_grad_by_freq=scale_freq)
            (g_neg,) = torch.autograd.grad(out_neg.sum(), w_neg)

            w_pos = torch.tensor([[3.0, 4.0], [6.0, 8.0]], dtype=torch.float64, device=device, requires_grad=True)
            out_pos = F.embedding(idx, w_pos, padding_idx=1, max_norm=max_n, scale_grad_by_freq=scale_freq)
            (g_pos,) = torch.autograd.grad(out_pos.sum(), w_pos)

            g_neg_np = _check_loc(g_neg, device)
            g_pos_np = _check_loc(g_pos, device)
            np.testing.assert_allclose(g_neg_np[1], [0.0, 0.0], atol=1e-7)
            np.testing.assert_allclose(g_neg_np, g_pos_np, rtol=1e-6, atol=1e-7)

        # norm_type=inf: [3, 4] has inf-norm 4 -> scaled to [0.75, 1.0]
        w_inf = torch.tensor([[3.0, 4.0], [6.0, 8.0]], dtype=torch.float64, device=device)
        out_inf = F.embedding(torch.tensor([0], dtype=torch.int64, device=device), w_inf, max_norm=1.0, norm_type=float("inf"))
        np.testing.assert_allclose(_check_loc(out_inf, device), [[0.75, 1.0]], rtol=1e-6, atol=1e-6)

        # norm_type=0: [3, 4] has 0-norm 2 -> scaled by 1/2 to [1.5, 2.0] without ZeroDivisionError
        w_zero = torch.tensor([[3.0, 4.0], [6.0, 8.0]], dtype=torch.float64, device=device)
        out_zero = F.embedding(torch.tensor([0], dtype=torch.int64, device=device), w_zero, max_norm=1.0, norm_type=0.0)
        np.testing.assert_allclose(_check_loc(out_zero, device), [[1.5, 2.0]], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_18414_embedding_bag_empty_mean_and_max(device):
    with _ctx(device), _no_fallback(device):
        w = torch.tensor([[3.0, 4.0], [6.0, 8.0]], dtype=torch.float64, device=device)
        idx = torch.tensor([0, 1], dtype=torch.int64, device=device)
        offsets = torch.tensor([0, 1, 1], dtype=torch.int64, device=device)

        out_mean = F.embedding_bag(idx, w, offsets, mode="mean")
        np.testing.assert_allclose(
            _check_loc(out_mean, device),
            [[3.0, 4.0], [0.0, 0.0], [6.0, 8.0]],
            rtol=1e-6,
            atol=1e-6,
        )

        out_max_2d = F.embedding_bag(idx.reshape(1, 2), w, mode="max")
        assert isinstance(out_max_2d, jt.Var)
        np.testing.assert_allclose(_check_loc(out_max_2d, device), [[6.0, 8.0]], rtol=1e-6, atol=1e-6)

        out_max_1d = F.embedding_bag(idx, w, offsets[:1], mode="max")
        assert isinstance(out_max_1d, jt.Var)
        np.testing.assert_allclose(_check_loc(out_max_1d, device), [[6.0, 8.0]], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# #18412: Unbatched 2D & PackedSequence RNN/GRU/LSTM + PackedSequence transfers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_18412_rnn_unbatched_2d_inputs(device):
    with _ctx(device), _no_fallback(device):
        rng = np.random.default_rng(18412)
        x_np = rng.standard_normal((4, 3)).astype(np.float32)

        for mod_name, mod in (
            ("lstm", nn.LSTM(3, 4, batch_first=True).to(device)),
            ("lstm_proj", nn.LSTM(3, 4, batch_first=True, proj_size=2).to(device)),
            ("gru", nn.GRU(3, 4, batch_first=True).to(device)),
            ("rnn", nn.RNN(3, 4, batch_first=True, bidirectional=True).to(device)),
        ):
            x2d = torch.tensor(x_np, device=device, requires_grad=True)
            x3d = torch.tensor(x_np[None, :, :], device=device, requires_grad=True)
            if mod_name.startswith("lstm"):
                h_dim = mod.proj_size if mod.proj_size > 0 else mod.hidden_size
                h0 = torch.zeros((1, h_dim), device=device)
                c0 = torch.zeros((1, mod.hidden_size), device=device)
                y2, (hn2, cn2) = mod(x2d, (h0, c0))
                y3, (hn3, cn3) = mod(x3d, (h0.unsqueeze(1), c0.unsqueeze(1)))
                assert tuple(y2.shape) == (4, h_dim)
                assert tuple(hn2.shape) == (1, h_dim)
                assert tuple(cn2.shape) == (1, mod.hidden_size)
                np.testing.assert_allclose(_check_loc(y2, device), _check_loc(y3.squeeze(0), device), rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(_check_loc(hn2, device), _check_loc(hn3.squeeze(1), device), rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(_check_loc(cn2, device), _check_loc(cn3.squeeze(1), device), rtol=1e-5, atol=1e-5)
                # Also verify hx=None
                y2_none, (hn2_none, cn2_none) = mod(x2d)
                assert tuple(y2_none.shape) == (4, h_dim)
                assert tuple(hn2_none.shape) == (1, h_dim)
            else:
                dirs = 2 if mod.bidirectional else 1
                h0 = torch.zeros((dirs, mod.hidden_size), device=device)
                y2, hn2 = mod(x2d, h0)
                y3, hn3 = mod(x3d, h0.unsqueeze(1))
                assert tuple(y2.shape) == (4, dirs * mod.hidden_size)
                assert tuple(hn2.shape) == (dirs, mod.hidden_size)
                np.testing.assert_allclose(_check_loc(y2, device), _check_loc(y3.squeeze(0), device), rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(_check_loc(hn2, device), _check_loc(hn3.squeeze(1), device), rtol=1e-5, atol=1e-5)

            (g2,) = torch.autograd.grad(y2.sum(), x2d)
            (g3,) = torch.autograd.grad(y3.sum(), x3d)
            np.testing.assert_allclose(_check_loc(g2, device), _check_loc(g3.squeeze(0), device), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _devices())
def test_18412_rnn_packed_sequence_forward_and_backward(device):
    with _ctx(device), _no_fallback(device):
        rng = np.random.default_rng(184120)
        # Unsorted lengths [2, 4] with nonzero sentinel values in padded positions of seq 0
        seq_np = rng.standard_normal((2, 4, 3)).astype(np.float32)
        seq_np[0, 2:, :] = 999.0  # must be completely ignored by packed LSTM/GRU

        for mod in (
            nn.LSTM(3, 4, num_layers=2, batch_first=True, bidirectional=True).to(device),
            nn.GRU(3, 4, batch_first=True).to(device),
            nn.LSTM(3, 4, batch_first=True, proj_size=2).to(device),
        ):
            batch = torch.tensor(seq_np, device=device, requires_grad=True)
            packed = pack_padded_sequence(batch, [2, 4], batch_first=True, enforce_sorted=False)
            assert packed.batch_sizes.device.type == "cpu"

            out_packed, hidden = mod(packed)
            assert isinstance(out_packed, PackedSequence)
            unpacked, lengths = pad_packed_sequence(out_packed, batch_first=True)
            assert lengths.device.type == "cpu"
            assert lengths.tolist() == [2, 4]

            # Reference: run each sequence independently at its true unpadded length
            s0 = torch.tensor(seq_np[0:1, :2, :], device=device)
            s1 = torch.tensor(seq_np[1:2, :4, :], device=device)
            ref0, h_ref0 = mod(s0)
            ref1, h_ref1 = mod(s1)

            unpacked_np = _check_loc(unpacked, device)
            # On CUDA, batched non-packed LSTM uses cuDNN RNN which may use TF32 (~1e-4),
            # whereas CPU compares exact FP32 paths.
            tol = (1e-3, 5e-4) if device == "cuda" else (1e-5, 1e-5)
            np.testing.assert_allclose(unpacked_np[0, :2], _check_loc(ref0, device)[0], rtol=tol[0], atol=tol[1])
            np.testing.assert_allclose(unpacked_np[1, :4], _check_loc(ref1, device)[0], rtol=tol[0], atol=tol[1])

            if isinstance(hidden, tuple):
                hn, cn = hidden
                np.testing.assert_allclose(_check_loc(hn, device)[:, 0:1, :], _check_loc(h_ref0[0], device), rtol=tol[0], atol=tol[1])
                np.testing.assert_allclose(_check_loc(hn, device)[:, 1:2, :], _check_loc(h_ref1[0], device), rtol=tol[0], atol=tol[1])
                np.testing.assert_allclose(_check_loc(cn, device)[:, 0:1, :], _check_loc(h_ref0[1], device), rtol=tol[0], atol=tol[1])
                np.testing.assert_allclose(_check_loc(cn, device)[:, 1:2, :], _check_loc(h_ref1[1], device), rtol=tol[0], atol=tol[1])
            else:
                np.testing.assert_allclose(_check_loc(hidden, device)[:, 0:1, :], _check_loc(h_ref0, device), rtol=tol[0], atol=tol[1])
                np.testing.assert_allclose(_check_loc(hidden, device)[:, 1:2, :], _check_loc(h_ref1, device), rtol=tol[0], atol=tol[1])

            # Backward flows cleanly to unpadded positions and gives zero on padded positions
            (g_batch,) = torch.autograd.grad(out_packed.data.sum(), batch)
            g_np = _check_loc(g_batch, device)
            np.testing.assert_allclose(g_np[0, 2:, :], 0.0, atol=1e-7)
            assert np.abs(g_np[0, :2, :]).sum() > 0


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_18412_packed_sequence_cuda_metadata_and_transfers():
    with _ctx("cuda"), _no_fallback("cuda"):
        batch = torch.zeros((2, 4, 3), device="cuda")
        p = pack_padded_sequence(batch, [2, 4], batch_first=True, enforce_sorted=False)
        assert p.data.device.type == "cuda"
        assert p.batch_sizes.device.type == "cpu"
        assert p.sorted_indices.device.type == "cuda"
        assert p.unsorted_indices.device.type == "cuda"

        unpacked, lengths = pad_packed_sequence(p, batch_first=True)
        assert unpacked.device.type == "cuda"
        assert lengths.device.type == "cpu"

        for moved in (p.cpu(), p.to("cpu")):
            for val in (moved.data, moved.batch_sizes, moved.sorted_indices, moved.unsorted_indices):
                val.sync()
                assert val.device.type == "cpu"
                assert val.location() == "cpu"

        # Dtype-only .to() preserves index dtypes and keeps batch_sizes on CPU
        p_fp16 = p.to(dtype=torch.float16)
        assert p_fp16.data.dtype == torch.float16
        assert p_fp16.sorted_indices.dtype == torch.int64
        assert p_fp16.unsorted_indices.dtype == torch.int64
        assert p_fp16.batch_sizes.device.type == "cpu"


# ---------------------------------------------------------------------------
# #18413: Grouped ConvTranspose1d/2d, unbatched inputs, output_size
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_18413_grouped_conv_transpose_1d_and_2d(device, dtype):
    with _ctx(device), _no_fallback(device):
        # Case 1: unequal in/out channels per group, groups=2
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=device).reshape(1, 4, 1, 1).requires_grad_(True)
        w = torch.ones((4, 1, 1, 1), dtype=dtype, device=device, requires_grad=True)
        y = F.conv_transpose2d(x, w, groups=2)
        dx, dw = torch.autograd.grad(y.sum(), (x, w))
        np.testing.assert_allclose(_check_loc(y, device).reshape(-1), [3.0, 7.0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_check_loc(dx, device).reshape(-1), [1.0, 1.0, 1.0, 1.0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_check_loc(dw, device).reshape(-1), [1.0, 2.0, 3.0, 4.0], rtol=1e-5, atol=1e-6)

        # Analogous 1D grouped conv_transpose1d
        x1 = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=device).reshape(1, 4, 1).requires_grad_(True)
        w1 = torch.ones((4, 1, 1), dtype=dtype, device=device, requires_grad=True)
        y1 = F.conv_transpose1d(x1, w1, groups=2)
        dx1, dw1 = torch.autograd.grad(y1.sum(), (x1, w1))
        np.testing.assert_allclose(_check_loc(y1, device).reshape(-1), [3.0, 7.0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_check_loc(dx1, device).reshape(-1), [1.0, 1.0, 1.0, 1.0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_check_loc(dw1, device).reshape(-1), [1.0, 2.0, 3.0, 4.0], rtol=1e-5, atol=1e-6)

        # Case 2: cropped output (padding=1) with groups=2 (functional + module)
        x2 = torch.arange(1.0, 19.0, dtype=dtype, device=device).reshape(1, 2, 3, 3).requires_grad_(True)
        w2 = torch.tensor([2.0, 3.0], dtype=dtype, device=device).reshape(2, 1, 1, 1).requires_grad_(True)
        y2 = F.conv_transpose2d(x2, w2, groups=2, padding=1)
        dx2, dw2 = torch.autograd.grad(y2.sum(), (x2, w2))
        np.testing.assert_allclose(_check_loc(y2, device).reshape(-1), [10.0, 42.0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_check_loc(dw2, device).reshape(-1), [5.0, 14.0], rtol=1e-5, atol=1e-6)
        dx2_np = _check_loc(dx2, device)
        np.testing.assert_allclose([dx2_np[0, 0, 1, 1], dx2_np[0, 1, 1, 1]], [2.0, 3.0], rtol=1e-5, atol=1e-6)

        m = nn.ConvTranspose2d(2, 2, 1, groups=2, padding=1, bias=False).to(device=device, dtype=dtype)
        with torch.no_grad():
            m.weight.copy_(w2.detach())
        xm = torch.arange(1.0, 19.0, dtype=dtype, device=device).reshape(1, 2, 3, 3).requires_grad_(True)
        ym = m(xm)
        dxm, dwm = torch.autograd.grad(ym.sum(), (xm, m.weight))
        np.testing.assert_allclose(_check_loc(ym, device).reshape(-1), [10.0, 42.0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_check_loc(dwm, device).reshape(-1), [5.0, 14.0], rtol=1e-5, atol=1e-6)
        dxm_np = _check_loc(dxm, device)
        np.testing.assert_allclose([dxm_np[0, 0, 1, 1], dxm_np[0, 1, 1, 1]], [2.0, 3.0], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_18413_conv_transpose_unbatched_and_output_size(device):
    with _ctx(device), _no_fallback(device):
        # Unbatched 2D functional & module
        x2d = torch.randn((3, 4, 4), device=device)
        w2d = torch.randn((3, 5, 2, 2), device=device)
        y_f = F.conv_transpose2d(x2d, w2d, stride=2)
        y_f_ref = F.conv_transpose2d(x2d.unsqueeze(0), w2d, stride=2).squeeze(0)
        assert tuple(y_f.shape) == (5, 8, 8)
        np.testing.assert_allclose(_check_loc(y_f, device), _check_loc(y_f_ref, device), rtol=1e-5, atol=1e-5)

        m2 = nn.ConvTranspose2d(3, 5, 2, stride=2).to(device)
        ym_unb = m2(x2d)
        ym_bat = m2(x2d.unsqueeze(0)).squeeze(0)
        assert tuple(ym_unb.shape) == (5, 8, 8)
        np.testing.assert_allclose(_check_loc(ym_unb, device), _check_loc(ym_bat, device), rtol=1e-5, atol=1e-5)

        # output_size for 1D, 2D, 3D modules
        m1 = nn.ConvTranspose1d(2, 3, 2, stride=2).to(device)
        x1 = torch.randn((1, 2, 3), device=device)
        y1_os = m1(x1, output_size=[7])
        assert tuple(y1_os.shape) == (1, 3, 7)
        m1_fixed = nn.ConvTranspose1d(2, 3, 2, stride=2, output_padding=1).to(device)
        with torch.no_grad():
            m1_fixed.weight.copy_(m1.weight)
            m1_fixed.bias.copy_(m1.bias)
        np.testing.assert_allclose(_check_loc(y1_os, device), _check_loc(m1_fixed(x1), device), rtol=1e-5, atol=1e-5)

        m2_os = nn.ConvTranspose2d(2, 3, 2, stride=2).to(device)
        x2 = torch.randn((1, 2, 3, 3), device=device)
        y2_os = m2_os(x2, output_size=[7, 7])
        assert tuple(y2_os.shape) == (1, 3, 7, 7)
        # Also test 4D output_size=[1, 3, 7, 7]
        y2_os4 = m2_os(x2, output_size=[1, 3, 7, 7])
        np.testing.assert_allclose(_check_loc(y2_os, device), _check_loc(y2_os4, device), rtol=1e-5, atol=1e-5)

        m3_os = nn.ConvTranspose3d(2, 3, 2, stride=2).to(device)
        x3 = torch.randn((1, 2, 3, 3, 3), device=device)
        y3_os = m3_os(x3, output_size=[7, 7, 7])
        assert tuple(y3_os.shape) == (1, 3, 7, 7, 7)

        # Out-of-range output_size raises ValueError
        with pytest.raises(ValueError):
            m2_os(x2, output_size=[9, 9])


# ---------------------------------------------------------------------------
# #18406: Pooling boundaries, positional max_pool flags, adaptive_max_pool2d,
#         CUDA float64 grid_sample & second derivatives
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_18406_avg_pool1d_tail_divisor_and_max_pool3d_single_window(device, dtype):
    with _ctx(device), _no_fallback(device):
        x = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], dtype=dtype, device=device, requires_grad=True)
        y = nn.AvgPool1d(3, stride=2, padding=1, ceil_mode=True, count_include_pad=True)(x)
        (gx,) = torch.autograd.grad(y.reshape(-1)[-1], x)
        y_np = _check_loc(y, device).reshape(-1)
        gx_np = _check_loc(gx, device).reshape(-1)
        np.testing.assert_allclose(y_np[-1], 2.0, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(gx_np, [0.0, 0.0, 0.0, 0.5], rtol=1e-5, atol=1e-6)

        # Single-window MaxPool3d
        x3 = torch.arange(8, dtype=dtype, device=device).reshape(1, 1, 2, 2, 2)
        y3 = F.max_pool3d(x3, 2, stride=2)
        np.testing.assert_allclose(_check_loc(y3, device).reshape(-1), [7.0], rtol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_18406_positional_max_pool_flags_and_adaptive_max_pool2d(device):
    with _ctx(device), _no_fallback(device):
        # Positional (ceil_mode=True, return_indices=False)
        x = torch.arange(20, dtype=torch.float32, device=device).reshape(1, 1, 4, 5)
        y2 = F.max_pool2d(x, 3, 2, 0, 1, True, False)
        assert isinstance(y2, jt.Var)
        assert tuple(y2.shape) == (1, 1, 2, 2)
        _check_loc(y2, device)

        x3 = torch.arange(100, dtype=torch.float32, device=device).reshape(1, 1, 4, 5, 5)
        y3 = F.max_pool3d(x3, 3, 2, 0, 1, True, False)
        assert isinstance(y3, jt.Var)
        assert tuple(y3.shape) == (1, 1, 2, 2, 2)
        _check_loc(y3, device)

        # Uneven adaptive_max_pool2d (float32)
        uneven = torch.arange(15, dtype=torch.float32, device=device).reshape(1, 1, 3, 5)
        y_uneven = F.adaptive_max_pool2d(uneven, (2, 3))
        assert tuple(y_uneven.shape) == (1, 1, 2, 3)
        np.testing.assert_allclose(_check_loc(y_uneven, device), [[[[6.0, 8.0, 9.0], [11.0, 13.0, 14.0]]]])

        # Divisible functional adaptive_max_pool2d with return_indices=True
        divisible = torch.arange(24, dtype=torch.float32, device=device).reshape(1, 1, 4, 6)
        y_div, idx_div = F.adaptive_max_pool2d(divisible, (2, 3), return_indices=True)
        np.testing.assert_allclose(_check_loc(idx_div, device), [[[[7, 9, 11], [19, 21, 23]]]])
        np.testing.assert_allclose(_check_loc(y_div, device), [[[[7.0, 9.0, 11.0], [19.0, 21.0, 23.0]]]])

        # Training (requires_grad=True) for N=1 and N=2, global + divisible + uneven
        for batch_n in (1, 2):
            base = np.array([[[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]], dtype=np.float32)
            arr = np.stack([base * (b + 1) for b in range(batch_n)], axis=0)
            for out_sz in (1, (1, 2), (2, 3)):
                t = torch.tensor(arr, dtype=torch.float32, device=device, requires_grad=True)
                out_f = F.adaptive_max_pool2d(t, out_sz)
                (gt,) = torch.autograd.grad(out_f.sum(), t)
                _check_loc(out_f, device)
                g_np = _check_loc(gt, device)
                assert g_np.shape == arr.shape
                assert np.isclose(g_np.sum(), float(out_f.numel()))

                t2 = torch.tensor(arr, dtype=torch.float32, device=device, requires_grad=True)
                out_m = nn.AdaptiveMaxPool2d(out_sz)(t2)
                (gt2,) = torch.autograd.grad(out_m.sum(), t2)
                np.testing.assert_allclose(_check_loc(out_m, device), _check_loc(out_f, device), rtol=1e-6)
                np.testing.assert_allclose(_check_loc(gt2, device), g_np, rtol=1e-6)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_18406_cuda_float64_grid_sample_and_second_derivatives():
    # Compare CUDA float64 grid_sample forward & backward against CPU float64
    with _ctx("cpu"):
        x_cpu = torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]], dtype=torch.float64, requires_grad=True)
        g_cpu = torch.tensor([[[[0.2, -0.2]]]], dtype=torch.float64, requires_grad=True)
        y_cpu = F.grid_sample(x_cpu, g_cpu, mode="bilinear", padding_mode="zeros", align_corners=False)
        dx_cpu, dg_cpu = torch.autograd.grad(y_cpu.sum(), (x_cpu, g_cpu))
        y_ref = y_cpu.detach().numpy()
        dx_ref = dx_cpu.detach().numpy()
        dg_ref = dg_cpu.detach().numpy()

    with _ctx("cuda"), _no_fallback("cuda"):
        x_cu = torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]], dtype=torch.float64, device="cuda", requires_grad=True)
        g_cu = torch.tensor([[[[0.2, -0.2]]]], dtype=torch.float64, device="cuda", requires_grad=True)
        y_cu = F.grid_sample(x_cu, g_cu, mode="bilinear", padding_mode="zeros", align_corners=False)
        dx_cu, dg_cu = torch.autograd.grad(y_cu.sum(), (x_cu, g_cu))
        np.testing.assert_allclose(_check_loc(y_cu, "cuda"), y_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_check_loc(dx_cu, "cuda"), dx_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_check_loc(dg_cu, "cuda"), dg_ref, rtol=1e-12, atol=1e-12)

        # Second derivatives for avg_pool2d and bilinear interpolate on CUDA float64
        for expected_val, fn in (
            (0.5, lambda v: F.avg_pool2d(v, 2)),
            (8.0, lambda v: F.interpolate(v, (4, 4), mode="bilinear", align_corners=False)),
        ):
            x = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float64, device="cuda", requires_grad=True)
            y = fn(x)
            (first,) = torch.autograd.grad((y * y).sum(), x, create_graph=True)
            (second,) = torch.autograd.grad(first.sum(), x, allow_unused=True)
            assert second is not None
            np.testing.assert_allclose(
                _check_loc(second, "cuda"),
                np.full((1, 1, 2, 2), expected_val, dtype=np.float64),
                rtol=1e-12,
                atol=1e-12,
            )
