"""Regression tests for Torch DDP/FSDP2, DistributedSampler, serialization, NN, optim, FFT, SVD, and complex autograd."""

import io
import math
import types
import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F


DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)


@pytest.mark.parametrize("device", DEVICES)
def test_weighted_bce_with_logits_large_wrong_logit_keeps_loss_and_grad(device):
    x = torch.tensor([80.0], dtype=torch.float32, device=device, requires_grad=True)
    loss = F.binary_cross_entropy_with_logits(
        x, torch.zeros_like(x), weight=torch.ones_like(x), reduction="sum"
    )
    assert float(loss.item()) == pytest.approx(80.0, rel=1e-4)
    loss.backward()
    np.testing.assert_allclose(x.grad.detach().cpu().numpy(), [1.0], rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_gaussian_nll_loss_preserves_variance_grad_below_eps(device):
    v = torch.tensor([0.5], dtype=torch.float32, device=device, requires_grad=True)
    loss = F.gaussian_nll_loss(
        torch.zeros((1,), dtype=torch.float32, device=device),
        torch.zeros((1,), dtype=torch.float32, device=device),
        v,
        eps=1.0,
    )
    loss.backward()
    np.testing.assert_allclose(v.grad.detach().cpu().numpy(), [0.5], rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_embedding_scale_grad_by_freq_scales_repeated_indices(device):
    w = torch.zeros((4, 3), dtype=torch.float32, device=device, requires_grad=True)
    idx = torch.tensor([1, 1, 2], dtype=torch.int64, device=device)
    out = F.embedding(idx, w, scale_grad_by_freq=True)
    out.sum().backward()
    g = w.grad.detach().cpu().numpy()
    # Index 1 appears twice -> each occurrence contributes 1/2 -> total grad 1.0
    np.testing.assert_allclose(g[1], [1.0, 1.0, 1.0], rtol=1e-5)
    np.testing.assert_allclose(g[2], [1.0, 1.0, 1.0], rtol=1e-5)
    np.testing.assert_allclose(g[0], [0.0, 0.0, 0.0], atol=1e-6)


def test_rmsprop_default_lr_and_positional_alpha_eps_order():
    p_def = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    opt_def = torch.optim.RMSprop([p_def])
    assert opt_def.param_groups[0]["lr"] == pytest.approx(1e-2)

    p_pos = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    opt_pos = torch.optim.RMSprop([p_pos], 0.01, 0.9, 1e-6)
    assert opt_pos.param_groups[0]["alpha"] == pytest.approx(0.9)
    assert opt_pos.param_groups[0]["eps"] == pytest.approx(1e-6)


def test_reduce_lr_on_plateau_scales_param_groups_independently():
    p1 = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    p2 = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32))
    opt = torch.optim.SGD([{"params": [p1], "lr": 0.1}, {"params": [p2], "lr": 0.01}])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=0)
    sched.step(1.0)
    sched.step(1.0)
    lrs = [pg["lr"] for pg in opt.param_groups]
    np.testing.assert_allclose(lrs, [0.01, 0.001], rtol=1e-6)
    np.testing.assert_allclose(sched.get_last_lr(), [0.01, 0.001], rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_fftn_and_ifftn_transform_all_axes_by_default(device):
    x = torch.ones((2, 2, 2), dtype=torch.float32, device=device)
    y = torch.fft.fftn(x)
    np.testing.assert_allclose(y[:, 0, 0].detach().cpu().numpy(), [8.0 + 0.0j, 0.0 + 0.0j], rtol=1e-4, atol=1e-4)
    inv = torch.fft.ifftn(y)
    np.testing.assert_allclose(inv.real.detach().cpu().numpy(), np.ones((2, 2, 2)), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_svd_returns_legacy_right_singular_vectors_v(device):
    a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32, device=device)
    u, s, v = torch.svd(a)
    assert tuple(u.shape) == (2, 2)
    assert tuple(s.shape) == (2,)
    assert tuple(v.shape) == (3, 2)
    recon = (u * s.unsqueeze(0)) @ v.transpose(-2, -1)
    np.testing.assert_allclose(recon.detach().cpu().numpy(), a.detach().cpu().numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_layer_norm_respects_explicit_device_kwarg():
    ln = torch.nn.LayerNorm(8, device="cuda:0")
    assert ln.weight.device.type == "cuda"
    assert ln.bias.device.type == "cuda"


def test_transformer_encoder_and_decoder_layers_apply_ffn_and_residual_dropout():
    enc = torch.nn.TransformerEncoderLayer(4, 2, dim_feedforward=8, dropout=1.0, norm_first=True)
    enc.train()
    x = torch.ones((2, 1, 4), dtype=torch.float32)
    enc(x).sum().backward()
    assert enc.linear2.bias.grad is not None
    np.testing.assert_allclose(enc.linear2.bias.grad.detach().cpu().numpy(), np.zeros(4), atol=1e-6)

    dec = torch.nn.TransformerDecoderLayer(4, 2, dim_feedforward=8, dropout=1.0, norm_first=True)
    dec.train()
    mem = torch.ones((2, 1, 4), dtype=torch.float32)
    dec(x, mem).sum().backward()
    assert dec.linear2.bias.grad is not None
    np.testing.assert_allclose(dec.linear2.bias.grad.detach().cpu().numpy(), np.zeros(4), atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_unbatched_1d_cross_entropy_without_label_smoothing(device):
    logits = torch.zeros((3,), dtype=torch.float32, device=device, requires_grad=True)
    target = torch.tensor(1, dtype=torch.int64, device=device)
    loss_mean = F.cross_entropy(logits, target)
    assert float(loss_mean.item()) == pytest.approx(math.log(3.0), rel=1e-5)
    loss_none = F.cross_entropy(logits, target, reduction="none")
    assert loss_none.ndim == 0
    assert float(loss_none.item()) == pytest.approx(math.log(3.0), rel=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_trunc_normal_uses_absolute_bounds(device):
    t = torch.empty((128,), dtype=torch.float32, device=device)
    torch.nn.init.trunc_normal_(t, mean=1.0, std=1.0, a=0.0, b=0.5)
    arr = t.detach().cpu().numpy()
    assert np.all(arr >= 0.0) and np.all(arr <= 0.5)


@pytest.mark.parametrize("device", DEVICES)
def test_complex_vjp_explicit_seed_grad_and_backward(device):
    z = torch.tensor(1.0 + 2.0j, dtype=torch.complex64, device=device, requires_grad=True)
    (g1,) = torch.autograd.grad(2.0 * z, z, grad_outputs=torch.tensor(1j, dtype=torch.complex64, device=device))
    np.testing.assert_allclose(g1.detach().cpu().numpy(), 2.0j, rtol=1e-5)

    (g2,) = torch.autograd.grad(z * z, z, grad_outputs=torch.tensor(1.0 + 3.0j, dtype=torch.complex64, device=device))
    np.testing.assert_allclose(g2.detach().cpu().numpy(), 14.0 + 2.0j, rtol=1e-5)

    z3 = torch.tensor(1.0 + 2.0j, dtype=torch.complex64, device=device, requires_grad=True)
    (2.0 * z3).backward(gradient=torch.tensor(1j, dtype=torch.complex64, device=device))
    np.testing.assert_allclose(z3.grad.detach().cpu().numpy(), 2.0j, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_save_load_preserves_view_storage_sharing(device):
    x = torch.arange(4, dtype=torch.float32, device=device)
    v = x[1:]
    buf = io.BytesIO()
    torch.save((x, v), buf)
    buf.seek(0)
    a, b = torch.load(buf, map_location=device)
    b.fill_(9.0)
    np.testing.assert_allclose(a.detach().cpu().numpy(), [0.0, 9.0, 9.0, 9.0])


def test_sync_batch_norm_and_distributed_sampler_and_fsdp2_divisor_and_repeated_forward(monkeypatch):
    # 1. SyncBatchNorm retains process_group
    sentinel_pg = object()
    sbn = torch.nn.SyncBatchNorm(4, process_group=sentinel_pg)
    assert sbn.process_group is sentinel_pg
    bn = torch.nn.BatchNorm2d(4)
    converted = torch.nn.SyncBatchNorm.convert_sync_batchnorm(bn, process_group=sentinel_pg)
    assert converted is not bn and converted.process_group is sentinel_pg
    assert not hasattr(bn, "process_group")

    # 2. DistributedSampler reads default world_size and rank from jittor.distributed
    import jittor.distributed as _dist

    monkeypatch.setattr(_dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(_dist, "get_rank", lambda group=None: 1)
    sampler = torch.utils.data.DistributedSampler(range(4), shuffle=False)
    assert sampler.num_replicas == 2
    assert sampler.rank == 1
    assert list(sampler) == [1, 3]

    # 3. FSDP2 effective gradient divisor honors custom divide factors
    from jittor.distributed.fsdp.gradients import _effective_gradient_divisor

    st = types.SimpleNamespace(true_fsdp_world_size=4)
    assert _effective_gradient_divisor(st, True) == 4
    st.gradient_divide_factor = 1
    assert _effective_gradient_divisor(st, True) is None
    st.gradient_divide_factor = 2.0
    assert _effective_gradient_divisor(st, True) == 2.0
    st.reduce_scatter_divide_factor = 8.0
    assert _effective_gradient_divisor(st, True) == 8.0

    # 4. FSDP2 repeated forward sums all pending_full_params gradients
    from jittor.compat.fsdp2.grad_sync import collect_fsdp_full_params_for_backward
    from jittor.compat.fsdp2.shard import _mark_fsdp_param_var

    w1 = torch.ones((2, 2), dtype=torch.float32, requires_grad=True)
    w2 = torch.ones((2, 2), dtype=torch.float32, requires_grad=True)
    entry = types.SimpleNamespace(
        requires_grad=True,
        full_param=w2,
        pending_full_params=[w1, w2],
        shard=w2,
        shape=(2, 2),
        dtype="float32",
    )
    fsdp_state = types.SimpleNamespace(true_fsdp_initialized=True, true_fsdp_params=[entry])
    _mark_fsdp_param_var(w2, fsdp_state, entry, "shard")
    fake_opt = types.SimpleNamespace(param_groups=[{"params": [w2]}])
    targets = collect_fsdp_full_params_for_backward([fake_opt])
    assert [id(t) for t in targets] == [id(w1), id(w2)]
