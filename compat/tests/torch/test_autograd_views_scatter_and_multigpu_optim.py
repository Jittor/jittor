"""Regression tests for autograd views, scatter_, split views, wrapper metadata, and multi-GPU optim."""
from collections import OrderedDict
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import jittor as jt


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_scatter_and_scatter_add_inplace_autograd_leaf_guard_and_data_owner(dev):
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    idx = torch.tensor([[0, 1, 2], [2, 3, 0]], dtype=torch.int64, device=dev)

    for method in ("scatter_", "scatter_add_"):
        out = torch.zeros((4, 3), dtype=torch.float32, device=dev)
        src = torch.ones((2, 3), dtype=torch.float32, device=dev, requires_grad=True)
        res = getattr(out, method)(0, idx, src)
        assert res is out
        assert out.requires_grad is True
        (out * 2.0).sum().backward()
        assert src.grad is not None, f"{method} dropped src.grad"
        np.testing.assert_allclose(src.grad.cpu().numpy(), np.full((2, 3), 2.0, dtype=np.float32), rtol=1e-6)

    # Trainable leaf in-place scatter_ must raise outside no_grad.
    leaf = torch.ones((4, 3), dtype=torch.float32, device=dev, requires_grad=True)
    src2 = torch.ones((2, 3), dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError):
        leaf.scatter_(0, idx, src2)

    # p.data.scatter_ must propagate writeback to p.
    p = torch.nn.Parameter(torch.zeros((4, 3), dtype=torch.float32, device=dev))
    p.data.scatter_(0, idx, torch.full((2, 3), 7.0, dtype=torch.float32, device=dev))
    got = p.detach().cpu().numpy()
    assert got[0, 0] == 7.0 and got[1, 1] == 7.0 and got[2, 2] == 7.0


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_non_trainable_view_does_not_enable_grad_on_custom_function_or_linalg(dev):
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    class _ScaleFunc(jt.Function):
        def execute(self, x):
            return x * 2.0

        def grad(self, dy):
            return dy * 2.0

    base = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).repeat(2, 1, 1)
    assert base.requires_grad is False
    v = base[1]
    assert v.requires_grad is False

    u, s, vh = torch.linalg.svd(v)
    inv_v = torch.linalg.inv(v)
    sol_v = torch.linalg.solve(v, v)
    fn_v = _ScaleFunc.apply(v)

    assert u.requires_grad is False and s.requires_grad is False and vh.requires_grad is False
    assert inv_v.requires_grad is False
    assert sol_v.requires_grad is False
    assert fn_v.requires_grad is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_toggled_view_requires_grad_preserves_rms_norm_and_layer_norm_grad():
    base = torch.randn((4, 8), dtype=torch.float32, device="cuda", requires_grad=False)
    v = base[1:3]
    base.requires_grad_(True)
    assert v.requires_grad is True

    w = torch.ones((8,), dtype=torch.float32, device="cuda")
    b = torch.zeros((8,), dtype=torch.float32, device="cuda")

    # Must not take the no-grad fast path or abort on stale _requires_grad_disabled.
    y_rms = F.rms_norm(v, (8,), w)
    assert y_rms.requires_grad is True
    y_ln = F.layer_norm(v, (8,), w, b)
    assert y_ln.requires_grad is True

    # Differentiable view of a trainable tensor must populate base.grad accurately.
    base_rg = torch.randn((4, 8), dtype=torch.float32, device="cuda", requires_grad=True)
    v_rg = base_rg[1:3]
    y_rms2 = F.rms_norm(v_rg, (8,), w)
    y_rms2.sum().backward()
    assert base_rg.grad is not None and float(base_rg.grad.abs().sum().cpu().item()) > 0.0

    base_rg.grad = None
    y_ln2 = F.layer_norm(v_rg, (8,), w, b)
    # With uniform affine weights the sum of a normalized row is constant.
    # Select one component so the gradient check doesn't rely on roundoff.
    y_ln2[:, 0].sum().backward()
    assert base_rg.grad is not None and float(base_rg.grad.abs().sum().cpu().item()) > 0.0


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_split_returns_views_supporting_inplace_mutation_and_version_tracking(dev):
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    x = torch.zeros((3, 4), dtype=torch.float32, device=dev)
    a, b = x.split(2, dim=1)
    assert a._is_view() and a._base is x
    assert b._is_view() and b._base is x
    a.add_(5.0)
    expected = np.zeros((3, 4), dtype=np.float32)
    expected[:, :2] = 5.0
    np.testing.assert_allclose(x.cpu().numpy(), expected, rtol=1e-6)

    x0 = torch.zeros((4, 3), dtype=torch.float32, device=dev)
    ver_before = x0._version
    c, d = x0.split(2, dim=0)
    assert c._is_view() and c._base is x0
    c.add_(3.0)
    assert x0._version > ver_before
    expected0 = np.zeros((4, 3), dtype=np.float32)
    expected0[:2, :] = 3.0
    np.testing.assert_allclose(x0.cpu().numpy(), expected0, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_clone_preserves_zero_dim_and_channels_last_3d_metadata_and_cross_device_restores_device():
    s = torch.tensor(3.5, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    c = s.clone()
    assert c.dim() == 0
    assert float(c.cpu().item()) == 3.5

    x5 = torch.randn((2, 3, 4, 5, 6), dtype=torch.float32, device="cuda").to(
        memory_format=torch.channels_last_3d
    )
    torch.cuda.synchronize()
    c5 = x5.clone()
    assert c5.is_contiguous(memory_format=torch.channels_last_3d)

    if torch.cuda.device_count() >= 2:
        torch.cuda.set_device(0)
        m1 = torch.eye(4, dtype=torch.float32, device="cuda:1")
        torch.cuda.synchronize(1)
        _ = torch.linalg.inv(m1)
        assert torch.cuda.current_device() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_adamw_post_selection_callback_and_fp64_clip_and_multigpu_optim():
    from jittor._runtime import dispatch

    # (a) Post-selection callback mutation of requires_grad and step counter must be honored.
    p0 = torch.nn.Parameter(torch.full((4,), 1.0, dtype=torch.float32, device="cuda"))
    p1 = torch.nn.Parameter(torch.full((4,), 1.0, dtype=torch.float32, device="cuda"))
    opt = torch.optim.AdamW([p0, p1], lr=0.1, betas=(0.9, 0.999), weight_decay=0.0, fused=True)
    p0.grad = torch.full((4,), 0.5, dtype=torch.float32, device="cuda")
    p1.grad = torch.full((4,), 0.5, dtype=torch.float32, device="cuda")
    opt.step()

    p0_before = p0.detach().cpu().numpy().copy()
    p1_before = p1.detach().cpu().numpy().copy()
    group = opt.param_groups[0]
    orig_select = dispatch.select_kernel

    def mutated_select(name, entries, *args, **kwargs):
        impl = orig_select(name, entries, *args, **kwargs)
        if name == "optim.adamw_fused":
            p0.requires_grad_(False)
            group["_torch_steps"][1].value = 7
        return impl

    dispatch.select_kernel = mutated_select
    try:
        opt.step()
    finally:
        dispatch.select_kernel = orig_select

    np.testing.assert_allclose(p0.detach().cpu().numpy(), p0_before, rtol=0, atol=0)
    # p1 must have advanced using step 8 (7 + 1), not stale step 2.
    assert opt.state[p1]["step"].item() == 8
    assert not np.allclose(p1.detach().cpu().numpy(), p1_before)

    # (b) jt.optim.Optimizer.clip_grad_norm on float64 grad exceeding float32 max.
    has_native_f64 = bool(
        (torch.tensor([1e-20], dtype=torch.float64, device="cuda")
         * torch.tensor([1e40], dtype=torch.float64, device="cuda")).isfinite().all().item()
    )
    with jt.flag_scope(use_cuda=int(jt.flags.use_cuda) if has_native_f64 else 0):
        p64 = jt.array(np.array([1.0, 2.0], dtype=np.float64), dtype="float64")
        jt_opt = jt.optim.SGD([p64], lr=0.1)
        scale64 = jt.array(np.array([1e100, 0.0], dtype=np.float64), dtype="float64")
        jt_opt.backward((p64 * scale64).sum())
        jt_opt.clip_grad_norm(1.0, 2)
        clipped64 = jt_opt.param_groups[0]["grads"][0].numpy()
    assert clipped64.dtype == np.float64
    assert np.isfinite(clipped64).all()
    np.testing.assert_allclose(clipped64, np.array([1.0, 0.0], dtype=np.float64), rtol=1e-5)

    # (c) Multi-GPU AdamW + clip_grad_norm_ across cuda:0 and cuda:1.
    if torch.cuda.device_count() >= 2:
        torch.cuda.set_device(0)
        w0 = torch.nn.Parameter(torch.full((4, 4), 1.0, dtype=torch.float32, device="cuda:0"))
        w1 = torch.nn.Parameter(torch.full((4, 4), 2.0, dtype=torch.float32, device="cuda:1"))
        w0.grad = torch.full((4, 4), 3.0, dtype=torch.float32, device="cuda:0")
        w1.grad = torch.full((4, 4), 4.0, dtype=torch.float32, device="cuda:1")

        w0_ref = torch.nn.Parameter(torch.full((4, 4), 1.0, dtype=torch.float32, device="cuda:0"))
        w1_ref = torch.nn.Parameter(torch.full((4, 4), 2.0, dtype=torch.float32, device="cuda:0"))
        w0_ref.grad = torch.full((4, 4), 3.0, dtype=torch.float32, device="cuda:0")
        w1_ref.grad = torch.full((4, 4), 4.0, dtype=torch.float32, device="cuda:0")

        norm_mg = torch.nn.utils.clip_grad_norm_([w0, w1], max_norm=0.5)
        norm_ref = torch.nn.utils.clip_grad_norm_([w0_ref, w1_ref], max_norm=0.5)
        np.testing.assert_allclose(float(norm_mg.cpu().item()), float(norm_ref.cpu().item()), rtol=1e-5)
        np.testing.assert_allclose(w0.grad.cpu().numpy(), w0_ref.grad.cpu().numpy(), rtol=1e-5)
        np.testing.assert_allclose(w1.grad.cpu().numpy(), w1_ref.grad.cpu().numpy(), rtol=1e-5)

        opt_mg = torch.optim.AdamW([w0, w1], lr=1e-2)
        opt_ref = torch.optim.AdamW([w0_ref, w1_ref], lr=1e-2)
        opt_mg.step()
        opt_ref.step()
        np.testing.assert_allclose(w0.detach().cpu().numpy(), w0_ref.detach().cpu().numpy(), rtol=1e-5)
        np.testing.assert_allclose(w1.detach().cpu().numpy(), w1_ref.detach().cpu().numpy(), rtol=1e-5)


def test_param_list_iterator_cursor_and_module_parameters_mapping_override():
    m = torch.nn.Linear(4, 3)

    # Iterator protocol: next(it) consumes first element, list(it) yields only remainder.
    it = m.parameters()
    first = next(it)
    rest = list(it)
    assert len(rest) == 1
    assert first is not rest[0]
    assert list(it) == []

    # Single-pass generator semantics: exhausting parameters() leaves it empty.
    params = m.parameters()
    assert len(list(params)) == 2
    assert len(list(params)) == 0
    assert len(list(m.parameters())) == 2

    # Module._parameters mapping override must govern parameters() and named_parameters().
    p_custom = torch.nn.Parameter(torch.ones((2, 2), dtype=torch.float32))
    m._parameters = OrderedDict([("custom_weight", p_custom)])
    assert list(m.parameters()) == [p_custom]
    assert dict(m.named_parameters()) == {"custom_weight": p_custom}
