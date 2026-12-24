"""Sequence construction must preserve dtype resolution, placement and fresh leaves."""

import numpy as np
import pytest

import jittor as jt
import torch
from _helpers.device_types import instantiate_device_type_tests
from jittor._runtime.fallback import forbid_backend_fallbacks


class TestTensorInt64Sequence:
    def test_integer_sequences(self, device):
        with forbid_backend_fallbacks():
            for data in ([1], (0, -1, 2**40), [[1, 2], (3, 4)],
                         (([1, 2], [3, 4]),), [-(2**63), 2**63 - 1]):
                for dtype in (None, torch.long):
                    value = torch.tensor(data, dtype=dtype, device=device)
                    assert type(value) is torch.Tensor and value.dtype == torch.int64
                    assert value.is_leaf and not value.requires_grad and value.grad_fn is None
                    assert value.device.type == device
                    value.sync()
                    assert value.location() == ("device" if device == "cuda" else "cpu")
                    np.testing.assert_array_equal(value.cpu().numpy(), data)

    def test_fresh_storage_and_narrowing_flag(self, device):
        for narrow in (0, 1):
            with jt.flag_scope(auto_convert_64_to_32=narrow):
                row = [2**42, 2]
                first = torch.tensor(row, device=device)
                second = torch.tensor(row, device=device, dtype=torch.long)
                assert jt.flags.auto_convert_64_to_32 == narrow
                row[0] = 0
                assert first.data_ptr() != second.data_ptr()
                first.fill_(7)
                assert second.tolist() == [2**42, 2]

    def test_promotion(self, device):
        class IntSubclass(int):
            pass

        for data, dtype in (([True, False], torch.bool), ([True, 1], torch.long),
                            ([IntSubclass(1), 2], torch.long),
                            ([np.int32(1), np.int32(2)], torch.int32),
                            ([np.int64(2**40), 2], torch.long)):
            value = torch.tensor(data, device=device)
            assert value.dtype == dtype
            np.testing.assert_array_equal(value.cpu().numpy(), data)
        previous = torch.get_default_dtype()
        try:
            for real, complex_dtype in ((torch.float32, torch.complex64),
                                        (torch.float64, torch.complex128)):
                torch.set_default_dtype(real)
                for data, dtype in (([1, 2.5], real), ([[1], [2j]], complex_dtype),
                                    ([], real), ((), real), ([[]], real)):
                    value = torch.tensor(data, device=device)
                    assert value.dtype == dtype and tuple(value.shape) == np.shape(data)
                    np.testing.assert_array_equal(value.cpu().numpy(), data)
        finally:
            torch.set_default_dtype(previous)

    def test_explicit_dtypes(self, device):
        for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.int32,
                      torch.int64, torch.uint8, torch.bool, torch.complex64):
            value = torch.tensor([[0, 1], [2, 3]], dtype=dtype, device=device)
            assert value.dtype == dtype and value.device.type == device
            expected = [[0, 1], [1, 1]] if dtype == torch.bool else [[0, 1], [2, 3]]
            if dtype == torch.bfloat16:
                value = value.float()
            np.testing.assert_array_equal(value.cpu().numpy(), expected)
        assert torch.tensor([-1, 256], dtype=torch.uint8, device=device).tolist() == [255, 0]

    def test_errors_and_limits(self, device):
        for dtype in (None, torch.long):
            with pytest.raises(ValueError):
                torch.tensor([[1, 2], (3,)], device=device, dtype=dtype)
        for number in (2**63, -2**63 - 1, 2**64):
            with pytest.raises(OverflowError):
                torch.tensor([[number]], device=device, dtype=torch.long)
        wide = torch.tensor([2**63], device=device)
        assert wide.dtype == torch.uint64 and wide.tolist() == [2**63]
        for number in (-2**63 - 1, 2**64):
            with pytest.raises(RuntimeError):
                torch.tensor([number], device=device)
        with pytest.raises(TypeError, match="unexpected"):
            torch.tensor([1, 2], device=device, unexpected=True)
        with pytest.raises(RuntimeError):
            torch.tensor([1, 2], device=device, requires_grad=True)

    def test_placement(self, device):
        assert torch.tensor([1, 2], device=None).device.type == torch.get_default_device().type
        spellings = [device, torch.device(device)]
        if device == "cuda":
            spellings += ["cuda:0", torch.device("cuda:0")]
        for spelling in spellings:
            with torch.device("meta"):
                value = torch.tensor([1, 2], device=spelling)
            assert value.device.type == device and value.tolist() == [1, 2]
            if device == "cuda":
                assert value.device.index == 0
        with torch.device(device):
            assert torch.tensor([1, 2], device=None).device.type == device
            meta = torch.tensor([[1, 2]], device="meta")
            assert meta.is_meta and tuple(meta.shape) == (1, 2) and meta.dtype == torch.long
        with torch.device("meta"):
            meta = torch.tensor([[1, 2]], dtype=torch.long)
            assert meta.is_meta and tuple(meta.shape) == (1, 2)
            with pytest.raises(RuntimeError, match="pinned"):
                torch.tensor([1, 2], pin_memory=True)

    def test_empty_leaf_can_enable_grad_later(self, device):
        value = torch.tensor([], dtype=torch.float32, device=device)
        assert value.is_leaf and not value.requires_grad
        value.requires_grad_()
        value.sum().backward()
        assert value.grad is not None and tuple(value.grad.shape) == (0,)
        assert value.grad.device.type == device

    def test_grad_and_pin(self, device):
        leaf = torch.tensor([1, 2], dtype=torch.float32, requires_grad=True, device=device)
        assert leaf.is_leaf and leaf.requires_grad
        leaf.square().sum().backward()
        assert leaf.grad.tolist() == [2., 4.]
        pinned = torch.tensor([1, 2], device=device, pin_memory=True)
        assert pinned.device.type == device and pinned.tolist() == [1, 2]
        assert pinned.is_pinned() == (device == "cpu")

    def test_non_sequence_and_tensor_elements(self, device):
        class SubTensor(torch.Tensor):
            pass

        array = np.array([1, 2], dtype=np.int64)
        copied = torch.tensor(array, device=device)
        array[0] = 3
        assert copied.tolist() == [1, 2]
        wrapped = torch.Tensor._make_subclass(SubTensor, copied, False)
        for source in (jt.array([1, 2]), copied, wrapped):
            value = torch.tensor(source, device=device)
            assert value.is_leaf and value.tolist() == [1, 2]
            assert value.device.type == device
            value.fill_(9)
            np.testing.assert_array_equal(source.numpy(), [1, 2])
        scalar = torch.tensor(3., device=device, requires_grad=True)
        nested = torch.tensor([[1, scalar]], device=device)
        assert not nested.requires_grad and nested.tolist() == [[1., 3.]]
        assert torch.tensor([scalar, scalar], device=device).tolist() == [3., 3.]


instantiate_device_type_tests(TestTensorInt64Sequence, globals(), only_for=("cpu", "cuda"))
