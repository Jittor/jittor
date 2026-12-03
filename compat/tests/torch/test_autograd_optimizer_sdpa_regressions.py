"""Regression tests for Torch autograd, Adam/optimizer, masked_scatter, and SDPA semantics."""

import math
import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F


def _both_devices():
    devices = ["cpu"]
    if jt.has_cuda:
        devices.append("cuda")
    return devices


@pytest.mark.parametrize("device", _both_devices())
def test_autograd_grad_does_not_differentiate_seed_tensor(device):
    x = torch.tensor([3.0], dtype=torch.float32, device=device, requires_grad=True)
    y = x * x
    # First-order: d(x^2)/dx * x = 2*x*x = 18 (NOT 3*x^2 = 27)
    (g1,) = torch.autograd.grad(y, x, grad_outputs=x, retain_graph=True)
    np.testing.assert_allclose(g1.detach().cpu().numpy(), [18.0], rtol=1e-5)
    assert not g1.requires_grad

    # Second-order with create_graph=True: g2 = 2*x*x -> dg2/dx = 4*x = 12
    (g2,) = torch.autograd.grad(y, x, grad_outputs=x, create_graph=True)
    np.testing.assert_allclose(g2.detach().cpu().numpy(), [18.0], rtol=1e-5)
    assert g2.requires_grad
    (h,) = torch.autograd.grad(g2, x)
    np.testing.assert_allclose(h.detach().cpu().numpy(), [12.0], rtol=1e-5)

    # Separate seed v stays differentiable w.r.t. v under create_graph=True.
    v = torch.tensor([5.0], dtype=torch.float32, device=device, requires_grad=True)
    (gv,) = torch.autograd.grad(x * x, x, grad_outputs=v, create_graph=True)
    np.testing.assert_allclose(gv.detach().cpu().numpy(), [30.0], rtol=1e-5)
    (dgv_dv,) = torch.autograd.grad(gv, v)
    np.testing.assert_allclose(dgv_dv.detach().cpu().numpy(), [6.0], rtol=1e-5)


@pytest.mark.parametrize("device", _both_devices())
def test_autograd_grad_succeeds_inside_no_grad_scope(device):
    x = torch.tensor([2.0, -3.0], dtype=torch.float32, device=device, requires_grad=True)
    y = (x * x * x).sum()
    with torch.no_grad():
        (g,) = torch.autograd.grad(y, x)
    np.testing.assert_allclose(g.detach().cpu().numpy(), [12.0, 27.0], rtol=1e-5)
    assert not g.requires_grad


@pytest.mark.parametrize("device", _both_devices())
def test_autograd_grad_none_entry_and_is_grads_batched(device):
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=device, requires_grad=True)
    y1 = (x * x).sum()
    y2 = x * 3.0
    w2 = torch.tensor([1.0, 0.0, -1.0], dtype=torch.float32, device=device)
    (g,) = torch.autograd.grad((y1, y2), x, grad_outputs=(None, w2))
    # d(y1)/dx + w2 * 3 = [2, 4, 6] + [3, 0, -3] = [5, 4, 3]
    np.testing.assert_allclose(g.detach().cpu().numpy(), [5.0, 4.0, 3.0], rtol=1e-5)

    # Batched grad_outputs computes full Jacobian of f(x) = [x0^2, x1^2, x2^2].
    eye = torch.eye(3, dtype=torch.float32, device=device)
    (jac,) = torch.autograd.grad(x * x, x, grad_outputs=eye, is_grads_batched=True)
    np.testing.assert_allclose(jac.detach().cpu().numpy(), np.diag([2.0, 4.0, 6.0]), rtol=1e-5)


@pytest.mark.parametrize("device", _both_devices())
def test_autograd_backward_single_traversal_hooks_and_inputs_filter(device):
    x = torch.tensor([2.0], dtype=torch.float32, device=device, requires_grad=True)
    z = torch.tensor([5.0], dtype=torch.float32, device=device, requires_grad=True)
    seen = []
    handle = x.register_post_accumulate_grad_hook(lambda t: seen.append(float(t.grad.item())))
    try:
        y1 = (2.0 * x + z).sum()
        y2 = (3.0 * x + 4.0 * z).sum()
        torch.autograd.backward((y1, y2), inputs=(x,))
    finally:
        handle.remove()
    assert len(seen) == 1
    np.testing.assert_allclose(seen, [5.0], rtol=1e-5)
    np.testing.assert_allclose(x.grad.detach().cpu().numpy(), [5.0], rtol=1e-5)
    assert z.grad is None


@pytest.mark.parametrize("device", _both_devices())
def test_backward_create_graph_with_optimizer_and_existing_grad(device):
    p = torch.nn.Parameter(torch.tensor([3.0], dtype=torch.float32, device=device))
    opt = torch.optim.SGD([p], lr=0.1)
    loss = (p * p * p).sum()
    loss.backward(create_graph=True)
    assert p.grad is not None and p.grad.requires_grad
    np.testing.assert_allclose(p.grad.detach().cpu().numpy(), [27.0], rtol=1e-5)
    # Accumulate a second create_graph backward onto an existing trainable .grad.
    (p * p).sum().backward(create_graph=True)
    assert p.grad.requires_grad
    np.testing.assert_allclose(p.grad.detach().cpu().numpy(), [33.0], rtol=1e-5)
    (second,) = torch.autograd.grad(p.grad.sum(), p)
    # d(3p^2 + 2p)/dp = 6p + 2 = 20
    np.testing.assert_allclose(second.detach().cpu().numpy(), [20.0], rtol=1e-5)
    del opt

    # Standalone leaf with existing grad + create_graph=True.
    leaf = torch.tensor([4.0], dtype=torch.float32, device=device, requires_grad=True)
    (leaf * leaf).sum().backward(create_graph=True)
    (leaf * leaf).sum().backward(create_graph=True)
    assert leaf.grad.requires_grad
    np.testing.assert_allclose(leaf.grad.detach().cpu().numpy(), [16.0], rtol=1e-5)
    (second_leaf,) = torch.autograd.grad(leaf.grad.sum(), leaf)
    np.testing.assert_allclose(second_leaf.detach().cpu().numpy(), [4.0], rtol=1e-5)


@pytest.mark.parametrize("device", _both_devices())
def test_zero_grad_set_to_none_false_preserves_manual_grad_edit(device):
    p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32, device=device))
    opt = torch.optim.Adam([p], lr=0.01)
    (p * p).sum().backward()
    opt.zero_grad(set_to_none=False)
    p.grad.fill_(5.0)
    (3.0 * p).sum().backward()
    np.testing.assert_allclose(p.grad.detach().cpu().numpy(), [8.0], rtol=1e-5)


@pytest.mark.parametrize("device", _both_devices())
def test_adam_positional_signature_and_per_group_decoupled_weight_decay(device):
    p1 = torch.nn.Parameter(torch.tensor([1.5, -2.0], dtype=torch.float32, device=device))
    p2 = torch.nn.Parameter(torch.tensor([1.5, -2.0], dtype=torch.float32, device=device))
    # Torch positional order: (params, lr, betas, eps, weight_decay)
    opt_decoupled = torch.optim.Adam(
        [{"params": [p1], "decoupled_weight_decay": True}],
        0.1, (0.9, 0.99), 1e-6, 0.2,
    )
    opt_adamw = torch.optim.AdamW([p2], 0.1, (0.9, 0.99), 1e-6, 0.2)
    assert opt_decoupled.betas == (0.9, 0.99)
    assert opt_decoupled.eps == 1e-6
    assert opt_adamw.betas == (0.9, 0.99)
    assert opt_adamw.eps == 1e-6
    g = torch.tensor([0.3, -0.4], dtype=torch.float32, device=device)
    p1.grad = g.clone()
    p2.grad = g.clone()
    opt_decoupled.step()
    opt_adamw.step()
    np.testing.assert_allclose(p1.detach().cpu().numpy(), p2.detach().cpu().numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _both_devices())
@pytest.mark.parametrize("opt_cls", [torch.optim.Adam, torch.optim.SGD])
def test_optimizer_closure_enables_grad_inside_no_grad(device, opt_cls):
    p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32, device=device))
    opt = opt_cls([p], lr=0.1)

    def closure():
        opt.zero_grad()
        loss = (p * p).sum()
        loss.backward()
        return loss

    with torch.no_grad():
        loss = opt.step(closure)
    assert float(loss.item()) == pytest.approx(4.0, rel=1e-5)
    assert float(p.detach().cpu().item()) < 2.0


@pytest.mark.parametrize("device", _both_devices())
def test_complex_adam_uses_componentwise_second_moment(device):
    p = torch.nn.Parameter(torch.tensor([1.0 + 0.0j], dtype=torch.complex64, device=device))
    opt = torch.optim.Adam([p], lr=0.1, betas=(0.9, 0.999), eps=1e-8)
    p.grad = torch.tensor([1.0 + 2.0j], dtype=torch.complex64, device=device)
    opt.step()
    # PyTorch updates real and imaginary components independently via view_as_real:
    # step=1 -> m_hat = (1, 2), sqrt(v_hat) = (1, 2), step = 0.1 * (1/(1+eps), 2/(2+eps)).
    expected = (1.0 - 0.1 * 1.0 / (1.0 + 1e-8)) + 1j * (0.0 - 0.1 * 2.0 / (2.0 + 1e-8))
    actual = p.detach().cpu().numpy()[0]
    np.testing.assert_allclose(actual.real, expected.real, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual.imag, expected.imag, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _both_devices())
def test_masked_scatter_validation_empty_mask_and_inplace_autograd_guard(device):
    dst = torch.zeros((2, 2), dtype=torch.float32, device=device)
    mask = torch.tensor([[True, True], [True, False]], device=device)
    short_src = torch.tensor([7.0, 8.0], dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        dst.masked_scatter(mask, short_src)

    # All-False mask with empty source must succeed cleanly.
    empty_mask = torch.zeros((2, 2), dtype=torch.bool, device=device)
    empty_src = torch.zeros((0,), dtype=torch.float32, device=device)
    out = dst.masked_scatter(empty_mask, empty_src)
    np.testing.assert_allclose(out.detach().cpu().numpy(), np.zeros((2, 2)))

    # In-place masked_scatter_ on a trainable leaf must enforce autograd guard.
    leaf = torch.zeros((2, 2), dtype=torch.float32, device=device, requires_grad=True)
    full_src = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        leaf.masked_scatter_(mask, full_src)


@pytest.mark.parametrize("device", _both_devices())
def test_sdpa_neg_inf_mask_validation_unknown_kwarg_and_bottom_right_lq_gt_lk(device):
    # Unknown kwarg rejected.
    q = torch.ones((1, 1, 2, 4), dtype=torch.float32, device=device)
    with pytest.raises(TypeError):
        F.scaled_dot_product_attention(q, q, q, dropout=0.5)

    # is_causal=True combined with explicit attn_mask rejected.
    mask = torch.ones((2, 2), dtype=torch.bool, device=device)
    with pytest.raises(RuntimeError):
        F.scaled_dot_product_attention(q, q, q, attn_mask=mask, is_causal=True)

    # Valid scores of -2e30 must still beat masked positions (-inf, not -1e30)
    # and produce finite gradients.
    q_big = torch.tensor([[[[1e15, 0.0], [1e15, 0.0]]]], dtype=torch.float32, device=device, requires_grad=True)
    k_big = torch.tensor([[[[-2e15, 0.0], [0.0, 0.0]]]], dtype=torch.float32, device=device)
    v_big = torch.tensor([[[[10.0, 20.0], [99.0, 99.0]]]], dtype=torch.float32, device=device)
    bool_mask = torch.tensor([[True, False], [True, False]], device=device)
    out = F.scaled_dot_product_attention(q_big, k_big, v_big, attn_mask=bool_mask, scale=1.0)
    np.testing.assert_allclose(out.detach().cpu().numpy(), [[[[10.0, 20.0], [10.0, 20.0]]]], rtol=1e-4)
    (gq,) = torch.autograd.grad(out.sum(), q_big)
    assert np.all(np.isfinite(gq.detach().cpu().numpy()))

    # Bottom-right causal alignment when Lq > Lk:
    # offset = Lk - Lq = 2 - 4 = -2; query i attends to keys j <= i - 2.
    # Rows 0,1 attend to no keys -> 0; row 2 attends to key 0; row 3 attends to keys 0,1.
    q_rect = torch.ones((1, 1, 4, 2), dtype=torch.float32, device=device)
    k_rect = torch.ones((1, 1, 2, 2), dtype=torch.float32, device=device)
    v_rect = torch.tensor([[[[1.0, 2.0], [5.0, 6.0]]]], dtype=torch.float32, device=device)
    out_rect = F.scaled_dot_product_attention(
        q_rect, k_rect, v_rect, is_causal=True, _causal_alignment="bottom_right"
    )
    expected_rect = np.array([[[[0.0, 0.0], [0.0, 0.0], [1.0, 2.0], [3.0, 4.0]]]], dtype=np.float32)
    np.testing.assert_allclose(out_rect.detach().cpu().numpy(), expected_rect, rtol=1e-4, atol=1e-5)


def test_sdpa_cpu_bfloat16_autocast():
    q = torch.randn((1, 2, 4, 8), dtype=torch.float32, device="cpu")
    k = torch.randn((1, 2, 4, 8), dtype=torch.float32, device="cpu")
    v = torch.randn((1, 2, 4, 8), dtype=torch.float32, device="cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = F.scaled_dot_product_attention(q, k, v)
    assert out.dtype == torch.bfloat16


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_sdpa_fp16_negative_scale_stays_finite():
    q = torch.zeros((1, 2, 64, 64), dtype=torch.float16, device="cuda")
    k = torch.zeros((1, 2, 64, 64), dtype=torch.float16, device="cuda")
    v = torch.ones((1, 2, 64, 64), dtype=torch.float16, device="cuda")
    q[:, :, :, 0] = 1.0
    k[:, :, 0::2, 0] = 32.0
    k[:, :, 1::2, 0] = -32.0
    with torch.no_grad():
        out = F.scaled_dot_product_attention(q, k, v, scale=-2.0)
    arr = out.detach().cpu().numpy()
    assert np.all(np.isfinite(arr))
    np.testing.assert_allclose(arr, np.ones_like(arr), rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_cached_host_bool_indexing_and_bool_addition_preserve_torch_semantics():
    with torch.no_grad():
        mask_2d = torch.tensor([[False]], dtype=torch.bool, device="cuda")
        x = torch.arange(4, dtype=torch.float32, device="cuda").reshape(1, 4)
        for row in mask_2d:
            selected = x[row]
            assert tuple(selected.shape) == (0, 4)

        flags = torch.tensor([True, True], dtype=torch.bool, device="cuda")
        elems = list(flags)
        _ = bool(elems[0].item())
        total = elems[0] + elems[1]
        assert total.dtype == torch.bool
        assert bool(total.item()) is True


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_swiglu_fusion_preserves_retain_grad_on_silu_intermediate():
    g = torch.randn((256, 256), dtype=torch.float32, device="cuda", requires_grad=True)
    u = torch.full((256, 256), 2.0, dtype=torch.float32, device="cuda", requires_grad=True)
    a = F.silu(g)
    a.retain_grad()
    loss = (a * u).sum() + a.sum()
    loss.backward()
    assert a.grad is not None
    np.testing.assert_allclose(a.grad.detach().cpu().numpy(), np.full((256, 256), 3.0, dtype=np.float32), rtol=1e-4)


@pytest.mark.parametrize("device", _both_devices())
def test_sdpa_causal_mask_cache_invalidates_after_inplace_fill(device):
    with torch.no_grad():
        q = torch.zeros((1, 1, 2, 4), dtype=torch.float32, device=device)
        k = torch.zeros((1, 1, 2, 4), dtype=torch.float32, device=device)
        v = torch.tensor([[[[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]]]], dtype=torch.float32, device=device)
        mask = torch.tensor([[[[True, False], [True, True]]]], dtype=torch.bool, device=device)
        out1 = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        np.testing.assert_allclose(out1[0, 0, 0].detach().cpu().numpy(), np.zeros(4), atol=1e-5)
        mask.fill_(True)
        out2 = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        np.testing.assert_allclose(out2[0, 0, 0].detach().cpu().numpy(), np.ones(4), atol=1e-5)


def test_no_grad_decorator_wraps_generator_functions():
    @torch.no_grad()
    def gen(x):
        yield x * 2.0
        yield x * 3.0

    x = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
    it = gen(x)
    y1 = next(it)
    y2 = next(it)
    assert not y1.requires_grad
    assert not y2.requires_grad
    np.testing.assert_allclose(y1.detach().cpu().numpy(), [2.0, 4.0])
    np.testing.assert_allclose(y2.detach().cpu().numpy(), [3.0, 6.0])


def test_pixel_shuffle_3d_gumbel_tie_rms_norm_and_cross_entropy_edges():
    # 3D unbatched pixel_shuffle / pixel_unshuffle
    x3 = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1)
    sh = F.pixel_shuffle(x3, 2)
    assert tuple(sh.shape) == (1, 2, 2)
    un = F.pixel_unshuffle(sh, 2)
    assert tuple(un.shape) == (4, 1, 1)
    np.testing.assert_allclose(un.detach().cpu().numpy(), x3.detach().cpu().numpy())

    # Gumbel-softmax hard=True selects a single winner on ties
    tied = torch.tensor([1e20, 1e20], dtype=torch.float32)
    hard = F.gumbel_softmax(tied, tau=1.0, hard=True)
    assert float(hard.sum().item()) == pytest.approx(1.0)

    # RMSNorm shape validation & FP64 eps
    with pytest.raises(RuntimeError):
        F.rms_norm(torch.ones((2, 3), dtype=torch.float32), (4,))
    x64 = torch.tensor([2.0 ** -26], dtype=torch.float64)
    r64 = F.rms_norm(x64, (1,))
    np.testing.assert_allclose(r64.detach().cpu().numpy(), [1.0 / math.sqrt(2.0)], rtol=1e-5)

    # Cross-entropy soft target shape check + 1D unbatched label_smoothing
    with pytest.raises(RuntimeError):
        F.cross_entropy(torch.zeros((2, 3)), torch.ones((2, 1)))
    loss_1d = F.cross_entropy(
        torch.tensor([0.0, 0.0], dtype=torch.float32),
        torch.tensor(1, dtype=torch.int64),
        label_smoothing=0.1,
        reduction="none",
    )
    assert loss_1d.ndim == 0
    np.testing.assert_allclose(float(loss_1d.item()), math.log(2.0), rtol=1e-5)


def test_grad_scaler_supports_custom_optimizer_wrapper():
    p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float32))
    stepped = []

    class _WrapperOpt:
        def __init__(self, params):
            self.param_groups = [{"params": list(params)}]

        def step(self):
            stepped.append(float(p.grad.item()))

    opt = _WrapperOpt([p])
    scaler = torch.amp.GradScaler("cpu", init_scale=8.0, enabled=True)
    _ = scaler.scale(p)
    p.grad = torch.tensor([8.0], dtype=torch.float32)
    scaler.step(opt)
    scaler.update()
    assert len(stepped) == 1
    assert stepped[0] == pytest.approx(1.0, rel=1e-5)
