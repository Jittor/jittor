"""Scalar integer GET indices are basic views; vector indices remain copies."""
from contextlib import ExitStack

import numpy as np
import pytest
import torch


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    with ExitStack() as stack:
        if hasattr(torch, "_torch_compat_install_context"):
            import jittor as jt
            from jittor._runtime.fallback import forbid_backend_fallbacks
            stack.enter_context(jt.runtime.scope(backend_fallback="error"))
            stack.enter_context(forbid_backend_fallbacks())
            before = jt.core.backend_fallback_count()
        yield request.param
        if hasattr(torch, "_torch_compat_install_context"):
            assert jt.core.backend_fallback_count() == before


def values(tensor):
    return tensor.detach().cpu().numpy().copy()


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
@pytest.mark.parametrize("layout", ["contiguous", "transposed"])
def test_scalar_index_unsqueeze_copy_preserves_storage_and_old_readers(device, dtype, layout):
    base = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 2, 3).clone()
    if layout == "transposed":
        base = base.transpose(1, 2)
    index = torch.tensor(-1, dtype=dtype, device=device)
    alias = base.detach()
    old_reader = base + 1
    original = values(base)
    selected = base[index].unsqueeze(0)
    assert selected.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    pointer = selected.data_ptr()
    version = base._version
    source = torch.full(tuple(selected.shape), 37., device=device)
    selected.copy_(source)
    expected = original.copy()
    expected[-1] = 37.
    np.testing.assert_array_equal(values(base), expected)
    np.testing.assert_array_equal(values(alias), expected)
    np.testing.assert_array_equal(values(old_reader), original + 1)
    assert selected.data_ptr() == pointer
    assert selected._version == base._version == alias._version == version + 1
    assert selected.device.type == base.device.type == device
    # Selecting a row fixes the view now; later index writes do not retarget it.
    index.fill_(0)
    selected.fill_(19.)
    expected[-1] = 19.
    np.testing.assert_array_equal(values(base), expected)


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
def test_scalar_index_view_copy_preserves_autograd(device, dtype):
    leaf = torch.arange(24, dtype=torch.float32, device=device, requires_grad=True)
    base = leaf.reshape(4, 2, 3).clone()
    selected = base[torch.tensor(1, dtype=dtype, device=device)].unsqueeze(0)
    source = torch.full(tuple(selected.shape), 3., device=device, requires_grad=True)
    old = base.square().sum()
    selected.copy_(source)
    base.sum().backward()
    expected = np.ones(24, dtype=np.float32)
    expected[6:12] = 0
    np.testing.assert_array_equal(values(leaf.grad), expected)
    np.testing.assert_array_equal(values(source.grad), np.ones(tuple(source.shape)))
    np.testing.assert_array_equal(values(old), np.square(np.arange(24, dtype=np.float32)).sum())


@pytest.mark.parametrize("index", [-5, 4])
def test_scalar_index_bounds_fail_before_mutation(device, index):
    base = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 2, 3)
    alias = base.detach()
    original = values(base)
    pointer, version = base.data_ptr(), base._version
    with pytest.raises(IndexError):
        base[torch.tensor(index, dtype=torch.int64, device=device)].fill_(13.)
    np.testing.assert_array_equal(values(base), original)
    np.testing.assert_array_equal(values(alias), original)
    assert base.data_ptr() == pointer and base._version == version


def test_scalar_tuple_and_failed_copy_are_storage_atomic(device):
    base = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 2, 3).clone()
    index = torch.tensor(1, dtype=torch.int32, device=device)
    original = values(base)
    pointer, version = base.data_ptr(), base._version
    target = base[None, index, :, 1:]
    assert target.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    with pytest.raises(RuntimeError):
        target.copy_(torch.ones((2, 4), device=device))
    np.testing.assert_array_equal(values(base), original)
    assert base.data_ptr() == pointer and base._version == version
    target.fill_(17.)
    original[1, :, 1:] = 17.
    np.testing.assert_array_equal(values(base), original)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_vector_integer_indices_remain_independent_copies(device, dtype):
    base = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 2, 3).clone()
    original = values(base)
    selected = base[torch.tensor([1], dtype=dtype, device=device)]
    assert selected.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
    selected.fill_(37.)
    np.testing.assert_array_equal(values(base), original)


@pytest.mark.parametrize("truth", [False, True])
def test_boolean_scalar_indices_remain_advanced_copies(device, truth):
    base = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3).clone()
    original = values(base)
    selected = base[torch.tensor(truth, device=device)]
    assert tuple(selected.shape) == ((1, 2, 3) if truth else (0, 2, 3))
    selected.fill_(37.)
    np.testing.assert_array_equal(values(base), original)


@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64])
def test_unsigned_scalar_index_views(device, dtype):
    base = torch.arange(12, dtype=torch.float32, device=device).reshape(4, 3).clone()
    selected = base[torch.tensor(1, dtype=dtype, device=device)]
    assert selected.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    selected.fill_(7.)
    np.testing.assert_array_equal(values(base), [[0., 1., 2.], [7., 7., 7.],
                                              [6., 7., 8.], [9., 10., 11.]])


def test_uint64_index_overflow_fails_before_write(device):
    base = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3).clone()
    original = values(base)
    pointer, version = base.data_ptr(), base._version
    for value in (1 << 63, (1 << 64) - 1):
        with pytest.raises(RuntimeError, match="int64_t.*overflow"):
            base[torch.tensor(value, dtype=torch.uint64, device=device)].fill_(9.)
        np.testing.assert_array_equal(values(base), original)
        assert base.data_ptr() == pointer and base._version == version


def test_mixed_scalar_basic_and_vector_advanced_index_is_a_copy(device):
    base = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 2, 3).clone()
    original = values(base)
    selected = base[:, torch.tensor(1, dtype=torch.int16, device=device),
                    torch.tensor([1, 0], dtype=torch.int64, device=device)]
    np.testing.assert_array_equal(values(selected), [[4., 3.], [10., 9.], [16., 15.], [22., 21.]])
    assert selected.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
    selected.fill_(0.)
    np.testing.assert_array_equal(values(base), original)


def test_scalar_index_leaf_write_rejects_before_mutation(device):
    base = torch.arange(12, dtype=torch.float32, device=device).reshape(4, 3).clone().requires_grad_()
    original = values(base)
    pointer, version = base.data_ptr(), base._version
    with pytest.raises(RuntimeError, match="leaf"):
        base[torch.tensor(1, dtype=torch.int64, device=device)].fill_(0.)
    np.testing.assert_array_equal(values(base), original)
    assert base.data_ptr() == pointer and base._version == version


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("route", ["direct", "iter"])
@pytest.mark.parametrize("no_grad", [False, True])
def test_vector_indices_are_advanced_copies_after_public_iteration(device, dtype, route, no_grad):
    with torch.no_grad() if no_grad else torch.enable_grad():
        base = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 2, 3).clone()
        indices = torch.tensor([[1], [0]], dtype=dtype, device=device)
        index = torch.tensor([1], dtype=dtype, device=device) if route == "direct" else next(iter(indices))
        selected = base[index]
        assert tuple(selected.shape) == (1, 2, 3)
        expected = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
        np.testing.assert_array_equal(selected.detach().cpu().numpy(), expected[[1]])
        selected.fill_(37.)
        np.testing.assert_array_equal(base.detach().cpu().numpy(), expected)
        assert selected.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
