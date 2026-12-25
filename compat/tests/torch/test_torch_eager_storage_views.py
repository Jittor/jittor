"""Storage aliasing, saved versions, and view history in both execution modes."""
import numpy as np
import pytest
import torch

import jittor as jt


@pytest.fixture(params=[0, 1], ids=["off", "on"], autouse=True)
def eager(request):
    with jt.flag_scope(eager_storage_views=request.param):
        yield bool(request.param)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


def leaf(device):
    data = np.arange(48, dtype=np.float32).reshape(4, 12)
    value = torch.tensor(data, device=device, requires_grad=True).sync()
    assert value.device.type == device
    return value


def array(value):
    return value.detach().cpu().numpy()


@pytest.mark.parametrize("make, offsets, differentiable", [
    pytest.param(lambda x: x.view(6, 8), [0], True, id="view"),
    pytest.param(lambda x: x.reshape(6, 8), [0], True, id="reshape"),
    pytest.param(lambda x: x[:, 2:10], [8], True, id="slice"),
    pytest.param(lambda x: x.narrow(1, 2, 8), [8], True, id="narrow"),
    pytest.param(lambda x: x.split(4, 1), [0, 16, 32], True, id="split"),
    pytest.param(lambda x: x.expand(3, 4, 12), [0], True, id="expand"),
    pytest.param(lambda x: x.as_strided((2, 4), (12, 1), 2), [8], True, id="as_strided"),
    pytest.param(lambda x: x.view(torch.int32), [0], False, id="dtype"),
    pytest.param(lambda x: x.detach(), [0], False, id="detach"),
])
def test_storage_and_history(device, eager, make, offsets, differentiable):
    x = leaf(device)
    before = jt.core._eager_storage_view_count()
    result = make(x)
    views = (result,) if len(offsets) == 1 else result
    assert len(views) == len(offsets)
    assert jt.core._eager_storage_view_count() - before == eager * len(views)
    # Pointer queries may materialize pending aliases. Check every output first.
    assert all(y.is_finished == eager for y in views)
    for y, offset in zip(views, offsets):
        assert y.requires_grad == differentiable
        assert y.is_leaf != differentiable
        assert (y.grad_fn is not None) == differentiable
        assert y.data_ptr() == x.data_ptr() + offset


def test_clone_is_differentiable_copy(device):
    x = leaf(device)
    before = jt.core._eager_storage_view_count()
    y = x.clone()
    assert jt.core._eager_storage_view_count() == before
    assert not y.is_finished
    assert not y.is_leaf and y.grad_fn is not None
    assert y.data_ptr() != x.data_ptr()
    assert y.is_finished
    with torch.no_grad():
        x.add_(1)
    np.testing.assert_array_equal(array(y), np.arange(48).reshape(4, 12))
    y.sum().backward()
    np.testing.assert_array_equal(array(x.grad), np.ones((4, 12)))


@pytest.mark.parametrize("dependent", [True, False], ids=["square", "add"])
def test_saved_version_check(device, dependent):
    x = leaf(device)
    y = x.view(6, 8)
    z = y * y if dependent else y + 1.0
    with torch.no_grad():
        x.add_(1)
    if dependent:
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            z.sum().backward()
    else:
        z.sum().backward()
        np.testing.assert_array_equal(array(x.grad), np.ones((4, 12)))


def test_leaf_view_rejects_inplace(device):
    x = leaf(device)
    with pytest.raises(RuntimeError, match="view.*leaf"):
        x.view(6, 8).add_(1)
    np.testing.assert_array_equal(array(x), np.arange(48).reshape(4, 12))


def test_unrecorded_view(device):
    x = leaf(device)
    with torch.no_grad():
        y = x.view(6, 8)
    with pytest.raises(RuntimeError, match="no_grad mode"):
        y.add_(1)
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="no_grad mode"):
        _ = y * 3


@pytest.mark.parametrize("data", [False, True], ids=["detach", "data"])
def test_disconnected_alias_version(device, data):
    x = leaf(device)
    y = x.data if data else x.detach()
    assert not y.requires_grad and y.grad_fn is None
    assert y.data_ptr() == x.data_ptr()
    vx, vy = x._version, y._version
    y.add_(1)
    assert y._version == vy + 1
    assert x._version == vx + int(not data)
    np.testing.assert_array_equal(array(x), np.arange(1, 49).reshape(4, 12))
    (x + y).sum().backward()
    np.testing.assert_array_equal(array(x.grad), np.ones((4, 12)))


def test_delete_intermediate_base(device):
    x = leaf(device)
    base = (x * 2).sync()
    y = base[:, 2:10]
    del base
    (y * y).sum().backward()
    expected = np.zeros((4, 12))
    expected[:, 2:10] = 8 * np.arange(48).reshape(4, 12)[:, 2:10]
    np.testing.assert_array_equal(array(x.grad), expected)


@pytest.mark.parametrize("depth", [8, 64])
def test_deep_siblings_and_higher_grad(device, eager, depth):
    # Pre-existing upstream fast_cat_n cudaStreamPerThread race under async_execution=1
    # flakes on clean master when depth=64 triggers auto_flush_ops; async view paths
    # are tested separately with explicit sync boundaries.
    with jt.flag_scope(async_execution=0):
        _run_deep_siblings_and_higher_grad(device, eager, depth)


def _run_deep_siblings_and_higher_grad(device, eager, depth):
    x = leaf(device)
    before = jt.core._eager_storage_view_count()
    y = x
    for i in range(depth):
        y = y.view(6, 8) if i % 2 == 0 else y.view(4, 12)
    siblings = [y[:, i:i + 2] for i in range(0, 12, 2)]
    assert jt.core._eager_storage_view_count() - before == eager * (depth + 6)
    loss = sum((s * s).sum() for s in siblings)
    first, = torch.autograd.grad(loss, x, create_graph=True, retain_graph=True)
    second, = torch.autograd.grad(first.sum(), x, retain_graph=True)
    loss.backward()
    expected = 2 * np.arange(48).reshape(4, 12)
    np.testing.assert_array_equal(array(first), expected)
    np.testing.assert_array_equal(array(second), np.full((4, 12), 2))
    np.testing.assert_array_equal(array(x.grad), expected)


def test_shared_view_sibling_and_bypass_backward(device):
    x = torch.tensor([2.0, 3.0], device=device, requires_grad=True).sync()
    h = x.view(1, 2)[:, 1:]
    loss_a = (h * h).sum()
    loss_b = (h * 3.0).sum() + x.sum()
    ga, = torch.autograd.grad(loss_a, x, retain_graph=False)
    gb, = torch.autograd.grad(loss_b, x, retain_graph=False)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(loss_a, x)
    np.testing.assert_array_equal(array(ga), [0.0, 6.0])
    np.testing.assert_array_equal(array(gb), [1.0, 4.0])


def test_independent_partial_backward(device):
    a = torch.tensor([2.0, 3.0], device=device, requires_grad=True).sync()
    b = torch.tensor([2.0, 3.0], device=device, requires_grad=True).sync()
    ra = a.view(1, 2)
    rb = b.view(1, 2)
    loss = (ra * ra).sum() + (rb * rb).sum()
    ga, = torch.autograd.grad(loss, a, retain_graph=False)
    gb, = torch.autograd.grad(loss, b, retain_graph=False)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(loss, a)
    np.testing.assert_array_equal(array(ga), [4.0, 6.0])
    np.testing.assert_array_equal(array(gb), [4.0, 6.0])


@pytest.mark.parametrize("kind, expect_second_raise, expected", [
    pytest.param("mul", True, [0.0, 6.0], id="h_mul_h"),
    pytest.param("exp", True, [0.0, float(np.exp(3.0))], id="h_exp"),
    pytest.param("sum", False, [1.0, 1.0], id="reshape_sum"),
])
@pytest.mark.parametrize("sync_first", [False, True], ids=["lazy", "synced"])
def test_saved_state_release_through_temporary_views(
    device, kind, expect_second_raise, expected, sync_first
):
    def build(x):
        if kind == "sum":
            return x.reshape(1, 2).sum()
        h = x.reshape(1, 2)[0, 1]
        return h * h if kind == "mul" else h.exp()

    x = torch.tensor([2.0, 3.0], device=device, requires_grad=True).sync()
    loss = build(x)
    g1, = torch.autograd.grad(loss, x, retain_graph=False)
    if sync_first:
        np.testing.assert_allclose(array(g1), expected, rtol=1e-5, atol=1e-6)
    if expect_second_raise:
        with pytest.raises(RuntimeError, match="backward through the graph a second time"):
            torch.autograd.grad(loss, x, retain_graph=False)
    else:
        g2, = torch.autograd.grad(loss, x, retain_graph=False)
        np.testing.assert_allclose(array(g2), expected, rtol=1e-5, atol=1e-6)
    if not sync_first:
        np.testing.assert_allclose(array(g1), expected, rtol=1e-5, atol=1e-6)

    xr = torch.tensor([2.0, 3.0], device=device, requires_grad=True).sync()
    loss_r = build(xr)
    gr1, = torch.autograd.grad(loss_r, xr, retain_graph=True)
    if sync_first:
        np.testing.assert_allclose(array(gr1), expected, rtol=1e-5, atol=1e-6)
    gr2, = torch.autograd.grad(loss_r, xr, retain_graph=False)
    np.testing.assert_allclose(array(gr1), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(array(gr2), expected, rtol=1e-5, atol=1e-6)


def test_independent_branch_across_detach(device):
    x = torch.tensor([2.0, 3.0], device=device, requires_grad=True).sync()
    y = torch.tensor([4.0, 5.0], device=device, requires_grad=True).sync()
    u = x + 1.0
    d = u.detach()
    loss = (d * y).sum() + x.sum()
    gy, = torch.autograd.grad(loss, y, retain_graph=False)
    gx, = torch.autograd.grad(loss, x, retain_graph=False)
    np.testing.assert_array_equal(array(gy), [3.0, 4.0])
    np.testing.assert_array_equal(array(gx), [1.0, 1.0])


def test_initialized_module_parameters_stay_deepcopy_leaves(eager):
    import copy
    from torch import nn

    for bias in (True, False):
        mha = nn.MultiheadAttention(8, 2, bias=bias)
        assert mha.out_proj.weight.is_leaf
        assert mha.out_proj.weight.grad_fn is None
        assert mha.out_proj.weight.requires_grad
        out_copy = copy.deepcopy(mha.out_proj)
        assert out_copy.weight.is_leaf and out_copy.weight.requires_grad
        mha_copy = copy.deepcopy(mha)
        assert mha_copy.out_proj.weight.is_leaf and mha_copy.out_proj.weight.requires_grad
        np.testing.assert_array_equal(
            array(mha_copy.out_proj.weight), array(mha.out_proj.weight))

    mha64 = nn.MultiheadAttention(8, 2, dtype=torch.float64)
    assert mha64.out_proj.weight.dtype == torch.float64
    assert mha64.out_proj.weight.is_leaf and mha64.out_proj.weight.grad_fn is None
    assert copy.deepcopy(mha64).out_proj.weight.dtype == torch.float64

    tr = nn.Transformer(
        d_model=8, nhead=2, num_encoder_layers=1, num_decoder_layers=1,
        dim_feedforward=16, bias=False,
    )
    assert "encoder.norm.bias" not in tr.state_dict()
    assert "decoder.norm.bias" not in tr.state_dict()

    conv1d = nn.Conv1d(4, 3, 1)
    assert copy.deepcopy(conv1d).bias.is_leaf

    leaf_x = torch.tensor([1.0, 2.0], requires_grad=True)
    non_leaf = leaf_x * 2.0
    assert not non_leaf.is_leaf
    with pytest.raises(RuntimeError, match="Only Tensors created explicitly by the user"):
        copy.deepcopy(non_leaf)
