"""Public storage alias writes preserve eager values and saved-tensor safety."""
import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def values(tensor):
    return tensor.detach().double().cpu().numpy()


@pytest.mark.parametrize("kind", ["detach", "parameter"])
@pytest.mark.parametrize("materialized", [False, True])
def test_bidirectional_alias_write_before_and_after_materialization(device, kind, materialized):
    source = torch.tensor([4., 5.], dtype=torch.float64, device=device)
    target = (source.detach() if kind == "detach" else
              torch.nn.Parameter(source, requires_grad=True))
    if materialized:
        np.testing.assert_array_equal(values(target), [4., 5.])
        np.testing.assert_array_equal(values(source), [4., 5.])
    with torch.no_grad():
        source.add_(2.)
    np.testing.assert_array_equal(values(target), [6., 7.])
    with torch.no_grad():
        target.add_(3.)
    np.testing.assert_array_equal(values(source), [9., 10.])
    assert not source.requires_grad
    assert target.requires_grad == (kind == "parameter")


@pytest.mark.parametrize("materialized", [False, True])
@pytest.mark.parametrize("tensor_rhs", [False, True])
def test_indexed_alias_write_preserves_sibling_readers(device, materialized, tensor_rhs):
    original = torch.tensor([2., -4.], device=device)
    shared = original.detach()
    if materialized:
        shared.sync()
    snapshot = original.detach().clone()
    earlier = original * 2
    unrelated = torch.arange(7, dtype=torch.float32, device=device).square()
    assert not unrelated.is_finished
    if tensor_rhs:
        shared[:1] = torch.tensor([8.], device=device)
    else:
        shared[0] = 8.
    assert not unrelated.is_finished
    np.testing.assert_array_equal(values(original), [8., -4.])
    np.testing.assert_array_equal(values(shared), [8., -4.])
    np.testing.assert_array_equal(values(snapshot), [2., -4.])
    np.testing.assert_array_equal(values(earlier), [4., -8.])


@pytest.mark.parametrize("kind", ["self", "detach", "parameter"])
@pytest.mark.parametrize("materialized", [False, True])
def test_native_saved_input_alias_write_rejects_backward(device, kind, materialized):
    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    loss = (source * source).sum()
    if materialized:
        assert loss.item() == 13.
    target = (source if kind == "self" else source.detach() if kind == "detach" else
              torch.nn.Parameter(source, requires_grad=True))
    with torch.no_grad():
        target.add_(1.)
    np.testing.assert_array_equal(values(source), [3., 4.])
    with pytest.raises(RuntimeError, match="inplace operation"):
        torch.autograd.grad(loss, source)


@pytest.mark.parametrize("materialized", [False, True])
def test_pending_forward_survives_write_and_constant_derivative_still_works(device, materialized):
    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    old_forward = source + 1.
    if materialized:
        np.testing.assert_array_equal(values(old_forward), [3., 4.])
    alias = source.detach()
    with torch.no_grad():
        alias.add_(10.)
    np.testing.assert_array_equal(values(old_forward), [3., 4.])
    grad, = torch.autograd.grad(old_forward.sum(), source)
    np.testing.assert_array_equal(values(grad), [1., 1.])


def test_custom_function_saved_caller_alias_is_version_checked(device):
    class Square(torch.autograd.Function):
        @staticmethod
        def forward(ctx, source):
            ctx.save_for_backward(source)
            return source * source

        @staticmethod
        def backward(ctx, grad):
            source, = ctx.saved_tensors
            return 2. * source * grad

    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    loss = Square.apply(source).sum()
    with torch.no_grad():
        torch.nn.Parameter(source).add_(1.)
    with pytest.raises(RuntimeError, match="inplace operation"):
        torch.autograd.grad(loss, source)


def test_mutating_exp_input_does_not_reject_saved_output_backward(device):
    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    output = source.exp()
    with torch.no_grad():
        source.detach().add_(1.)
    grad, = torch.autograd.grad(output.sum(), source)
    np.testing.assert_allclose(values(output), np.exp([2., 3.]), rtol=1e-12)
    np.testing.assert_allclose(values(grad), np.exp([2., 3.]), rtol=1e-12)


@pytest.mark.parametrize("keep_exp_holder", [False, True])
def test_materialized_loss_preserves_saved_exp_before_input_write(device, keep_exp_holder):
    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    if keep_exp_holder:
        output = source.exp()
        loss = output.sum()
    else:
        loss = source.exp().sum()
    old_loss = loss.item()
    with torch.no_grad():
        source.add_(1.)
    assert loss.item() == old_loss
    grad, = torch.autograd.grad(loss, source)
    # Read the gradient first: source/exp readback must not materialize an
    # otherwise unheld saved intermediate before backward execution.
    np.testing.assert_allclose(values(grad), np.exp([2., 3.]), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(values(source), [3., 4.])
    np.testing.assert_allclose(old_loss, np.exp([2., 3.]).sum(), rtol=1e-12, atol=1e-12)


def test_mutating_sum_input_leaves_shape_only_backward_valid(device):
    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    loss = source.sum()
    with torch.no_grad():
        source.detach().add_(1.)
    assert loss.item() == 5.
    grad, = torch.autograd.grad(loss, source)
    np.testing.assert_array_equal(values(grad), [1., 1.])


def test_mutating_exp_output_rejects_saved_output_backward(device):
    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    output = source.exp()
    with torch.no_grad():
        output.detach().add_(1.)
    with pytest.raises(RuntimeError, match="inplace operation"):
        torch.autograd.grad(output.sum(), source)


def test_grad_enabled_nonleaf_inplace_retains_original_gradient(device):
    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    output = source * 2.
    output.add_(1.)
    grad, = torch.autograd.grad(output.sum(), source)
    np.testing.assert_array_equal(values(output), [5., 7.])
    np.testing.assert_array_equal(values(grad), [2., 2.])


@pytest.mark.parametrize("materialized", [False, True])
def test_contiguous_view_alias_preserves_holder_and_old_forward(device, materialized):
    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    view = source.view(1, 2)
    old_forward = view + 1.
    if materialized:
        np.testing.assert_array_equal(values(old_forward), [[3., 4.]])
    with torch.no_grad():
        view.add_(10.)
    np.testing.assert_array_equal(values(source), [12., 13.])
    np.testing.assert_array_equal(values(old_forward), [[3., 4.]])
    grad, = torch.autograd.grad(old_forward.sum(), source)
    np.testing.assert_array_equal(values(grad), [1., 1.])


def test_independent_clone_write_does_not_invalidate_saved_source(device):
    source = torch.tensor([2., 3.], dtype=torch.float64, device=device, requires_grad=True)
    loss = (source * source).sum()
    independent = source.detach().clone()
    with torch.no_grad():
        independent.add_(10.)
    np.testing.assert_array_equal(values(source), [2., 3.])
    grad, = torch.autograd.grad(loss, source)
    np.testing.assert_array_equal(values(grad), [4., 6.])


@pytest.mark.parametrize("materialized", [False, True])
def test_data_alias_keeps_an_independent_version_counter(device, materialized):
    source = torch.tensor([2., 3.], device=device, requires_grad=True)
    loss = (source * source).sum()
    if materialized:
        assert loss.item() == 13.
    source.data.add_(1.)
    gradient, = torch.autograd.grad(loss, source)
    np.testing.assert_array_equal(values(source), [3., 4.])
    np.testing.assert_array_equal(values(gradient), [6., 8.])


@pytest.mark.parametrize("augmented_assignment", [False, True])
def test_differentiable_data_alias_update_keeps_parameter_a_leaf(device, augmented_assignment):
    parameter = torch.nn.Parameter(torch.tensor([6., 10.], device=device))
    update = torch.tensor([1., 2.], device=device, requires_grad=True)
    version = parameter._version
    pointer = parameter.data_ptr()
    alias = parameter.data
    with torch.no_grad():
        earlier = parameter + 1
    if augmented_assignment:
        parameter.data -= 2 * update
    else:
        alias.sub_(update, alpha=2)
        assert alias.requires_grad and not alias.is_leaf
        gradient, = torch.autograd.grad(alias.sum(), update)
        np.testing.assert_array_equal(values(gradient), [-2., -2.])

    assert parameter.is_leaf and parameter.requires_grad
    assert parameter._version == version
    assert alias.data_ptr() == parameter.data_ptr() == pointer
    np.testing.assert_array_equal(values(parameter), [4., 6.])
    np.testing.assert_array_equal(values(alias), [4., 6.])
    np.testing.assert_array_equal(values(earlier), [7., 11.])
    parameter.requires_grad_(False)
    parameter.requires_grad_(True)
    parameter.sum().backward()
    np.testing.assert_array_equal(values(parameter.grad), [1., 1.])
    assert update.grad is None


def test_data_replacement_preserves_saved_version(device):
    source = torch.tensor([2., 3.], device=device, requires_grad=True)
    loss = (source * source).sum()
    source.data = torch.tensor([4., 5.], device=device)
    gradient, = torch.autograd.grad(loss, source)
    np.testing.assert_array_equal(values(gradient), [8., 10.])


def test_lazy_setitem_storage_adoption_does_not_reject_saved_backward(device):
    """The setitem graph optimization adopts its input's storage during execution.

    That adoption is part of producing the value, not a user write. It must not
    invalidate a version snapshot taken when the graph was built, while a write
    after the value materializes must still be caught (next test).
    """
    mask = torch.zeros(2, 3, dtype=torch.bool, device=device)
    mask[0, 0] = True
    mask[1, 2] = True
    source = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    source.requires_grad_(True)
    value = source + 1.0
    value[mask] = 0.5
    (value * value).sum().backward()
    np.testing.assert_allclose(values(source.grad), [[0., 4., 6.], [8., 10., 0.]], rtol=1e-6)


def test_lazy_setitem_then_materialized_write_still_rejects(device):
    mask = torch.zeros(2, 3, dtype=torch.bool, device=device)
    mask[0, 0] = True
    source = torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=torch.float32,
                          device=device, requires_grad=True)
    value = source + 1.0
    value[mask] = 0.5
    loss = (value * value).sum()
    loss.item()
    with torch.no_grad():
        value.add_(1.0)
    with pytest.raises(RuntimeError, match="inplace operation"):
        torch.autograd.grad(loss, source)


def test_pending_setitem_detach_saved_in_autograd_function(device):
    class _UseSaved(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, saved_alias):
            ctx.save_for_backward(saved_alias)
            return x * saved_alias

        @staticmethod
        def backward(ctx, grad_out):
            (saved_alias,) = ctx.saved_tensors
            return grad_out * saved_alias, None

    for chained in (False, True):
        a = torch.ones((4, 4), dtype=torch.float32, device=device)
        b = torch.ones((4, 4), dtype=torch.float32, device=device)
        w = torch.ones((2, 4, 4), dtype=torch.float32, device=device, requires_grad=True)
        y = torch.zeros((2, 4, 4), dtype=torch.float32, device=device)
        y = y.setitem(0, a @ b)
        if chained:
            y = y.setitem(1, a @ b)
        alias = y.detach()
        # Unmutated backward through ctx.saved_tensors must succeed.
        out_ok = _UseSaved.apply(w, alias).sum()
        g_ok, = torch.autograd.grad(out_ok, w)
        expected = np.zeros((2, 4, 4), dtype=np.float32)
        expected[0] = 4.0
        if chained:
            expected[1] = 4.0
        np.testing.assert_allclose(values(g_ok), expected, rtol=1e-5)

        # Genuine subsequent mutation through `y` must still raise.
        w2 = torch.ones((2, 4, 4), dtype=torch.float32, device=device, requires_grad=True)
        y2 = torch.zeros((2, 4, 4), dtype=torch.float32, device=device)
        y2 = y2.setitem(0, a @ b)
        if chained:
            y2 = y2.setitem(1, a @ b)
        alias2 = y2.detach()
        out_mut = _UseSaved.apply(w2, alias2).sum()
        out_mut.item()
        with torch.no_grad():
            y2.add_(1.0)
        with pytest.raises(RuntimeError, match="inplace operation"):
            torch.autograd.grad(out_mut, w2)
