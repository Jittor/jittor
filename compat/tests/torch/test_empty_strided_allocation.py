"""Actual storage contracts for the original RMS new_empty_strided consumer."""
import pytest
import torch


@pytest.mark.parametrize("sizes,strides", [((3, 5), (10, 1)), ((3, 5), (1, 3)),
                                           ((2, 3), (10, 2)), ((), ())])
@pytest.mark.parametrize("method", [False, True])
def test_exact_layout_independent_storage_and_dtype(sizes, strides, method):
    source = torch.ones((4,), dtype=torch.float64, device="cpu", requires_grad=True)
    result = (source.new_empty_strided(sizes, strides) if method else
              torch.empty_strided(sizes, strides, dtype=torch.float64, device="cpu"))
    assert type(result) is torch.Tensor
    assert tuple(result.shape) == sizes and tuple(result.stride()) == strides
    assert result.storage_offset() == 0 and result.dtype == torch.float64
    assert str(result.device) == "cpu" and not result.requires_grad
    assert result.is_leaf and result.data_ptr() != source.data_ptr()
    result.fill_(3)
    assert torch.equal(result, torch.full(sizes, 3., dtype=torch.float64))
    assert source.tolist() == [1., 1., 1., 1.]


def test_new_empty_strided_inherits_self_device_inside_meta_allocation_context():
    source = torch.ones(2, dtype=torch.float64, device="cpu")
    # Exercise the implemented real device context, not the independently
    # unsupported global set_default_device("meta") API.
    with torch.device("meta"):
        assert torch.empty(1).is_meta
        result = source.new_empty_strided((3, 5), (10, 1), dtype=torch.float32,
                                          requires_grad=True)
    assert str(result.device) == "cpu" and result.dtype == torch.float32
    assert result.requires_grad and result.is_leaf and result.grad_fn is None
    assert tuple(result.stride()) == (10, 1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_original_rms_padded_residual_has_real_writable_aliases(dtype):
    x = torch.ones((83, 1538), dtype=dtype, device="cpu")[:, :769]
    residual = x.new_empty_strided(x.size(), x.stride())
    assert tuple(residual.stride()) == (1538, 1)
    assert residual.storage_offset() == 0 and residual.data_ptr() != x.data_ptr()
    pointer = residual.data_ptr()
    alias = residual[:, 1:3]
    residual.fill_(2)
    assert alias.tolist() == [[2., 2.]] * 83
    alias.fill_(7)
    assert residual[:, 1:3].tolist() == [[7., 7.]] * 83
    assert residual[:, 0].tolist() == [2.] * 83
    assert residual.data_ptr() == pointer and tuple(residual.stride()) == (1538, 1)
    assert torch.equal(x, torch.ones_like(x))


@pytest.mark.parametrize("sizes,strides", [((2, 3), (6, 1)), ((2, 3), (0, 1)),
                                           ((0, 3), (6, 1)), ((), ())])
def test_meta_layout_uses_genuine_native_metadata(sizes, strides):
    source = torch.ones(2, device="cpu", dtype=torch.float64)
    result = source.new_empty_strided(sizes, strides, device="meta")
    assert result._is_meta and result.location() == "meta" and result.data_ptr() == 0
    assert tuple(result.shape) == sizes and tuple(result.stride()) == strides
    assert result.dtype == torch.float64 and not result.requires_grad


@pytest.mark.parametrize("sizes,strides,error", [((2, 3), (3,), RuntimeError),
    ((-1, 3), (3, 1), RuntimeError), ((2, 3), (-3, 1), RuntimeError),
    ((2., 3), (3, 1), TypeError), ((2, 3), (3., 1), TypeError),
    ((True, 3), (3, 1), TypeError), ((2, 3), (True, 1), TypeError)])
def test_invalid_dimension_metadata_is_refused(sizes, strides, error):
    with pytest.raises(error):
        torch.ones(1).new_empty_strided(sizes, strides)


@pytest.mark.parametrize("sizes,strides", [((2, 3), (0, 1)), ((3, 5), (1, 1)),
                                           ((2, 3), (7, 2))])
def test_real_layouts_outside_basic_view_allocator_are_explicitly_unsupported(sizes, strides):
    # Native accepts these layouts; the bounded real allocator does not claim them.
    with pytest.raises(NotImplementedError):
        torch.empty_strided(sizes, strides, device="cpu")


@pytest.mark.parametrize("kwargs", [{"layout": "sparse_coo"}, {"pin_memory": True}])
def test_unsupported_allocation_options_are_not_ignored(kwargs):
    with pytest.raises(NotImplementedError):
        torch.ones(1).new_empty_strided((2, 3), (6, 1), **kwargs)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_fake_receiver_keeps_mode_outside_active_scope(device):
    from torch._subclasses.fake_tensor import FakeTensorMode, FakeTensor
    from jittor.compat.torch.tensor_placement import _native_state
    mode = FakeTensorMode()
    source = mode.empty_strided((2, 3), (3, 1), device=device, dtype=torch.float64)
    result = source.new_empty_strided((3, 5), (10, 1))
    assert isinstance(result, FakeTensor) and result.fake_mode is mode
    assert str(result.device) == device and result.dtype == torch.float64
    assert tuple(result.stride()) == (10, 1) and not result.requires_grad
    assert _native_state(result)[0] and _native_state(result)[3] == "meta"
    assert result.data_ptr() == 0


def test_fake_receiver_does_not_ignore_unsupported_options():
    from torch._subclasses.fake_tensor import FakeTensorMode, UnsupportedFakeTensorException
    source = FakeTensorMode().empty_strided((2, 3), (3, 1), device="cpu")
    with pytest.raises(TypeError):
        source.new_empty_strided((3, 5), (10, 1), unsupported_option=True)
    with pytest.raises(UnsupportedFakeTensorException):
        source.new_empty_strided((3, 5), (10, 1), pin_memory=True)
