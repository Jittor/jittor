"""Regression coverage for sparse layout and NumPy/DLPack batch 35 issues."""

import numpy as np
import warnings
import pytest
import torch


def _coo():
    return torch.sparse_coo_tensor(
        torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        torch.tensor([2.0, -3.0]),
        (2, 2),
    ).coalesce()


def _csr():
    return _coo().to_sparse_csr()


def test_sparse_constructors_reject_malformed_structure_at_construction():
    cases = [
        lambda: torch.sparse_coo_tensor(
            torch.tensor([[0, 1], [1, 0]]), torch.ones(3), (2, 2)
        ),
        lambda: torch.sparse_coo_tensor(
            torch.tensor([[[0], [1]], [[1], [0]]]), torch.ones(2), (2, 2)
        ),
        lambda: torch.sparse_coo_tensor(
            torch.tensor([[0, 1], [1, 0]]), torch.ones(2), (2, 2, 3)
        ),
        lambda: torch.sparse_coo_tensor(
            torch.tensor([[0, 1], [1, 0]]), torch.ones(2), (-2, 2)
        ),
        lambda: torch.sparse_csr_tensor(
            torch.tensor([0, 1, 2]), torch.tensor([1, 0]), torch.ones(2), (-1, 2)
        ),
    ]
    for build in cases:
        with pytest.raises(RuntimeError):
            build()


def test_sparse_constructor_control_and_invariant_switch():
    x = torch.sparse_coo_tensor(
        torch.tensor([[0, 1], [1, 0]]), torch.tensor([2.0, -3.0]), (2, 2)
    )
    assert x.to_dense().tolist() == [[0.0, 2.0], [-3.0, 0.0]]
    with torch.sparse.check_sparse_tensor_invariants(True):
        y = torch.sparse_coo_tensor(
            torch.tensor([[0, 1], [1, 0]]), torch.tensor([2.0, -3.0]), (2, 2)
        )
        assert y.to_dense().tolist() == [[0.0, 2.0], [-3.0, 0.0]]


def test_sparse_iadd_dense_and_scalar_raise_and_zero_entries_survive_sparse_ops():
    for other in (torch.ones(2, 2), 5):
        with pytest.raises(RuntimeError, match=r"add\(sparse, dense\)"):
            _coo().__iadd__(other)
    explicit = torch.sparse_coo_tensor(
        torch.tensor([[0, 0, 1], [0, 1, 1]]), torch.tensor([1.0, 0.0, 2.0]), (2, 2)
    ).coalesce()
    assert explicit.indices().tolist() == [[0, 0, 1], [0, 1, 1]]
    assert explicit.values().tolist() == [1.0, 0.0, 2.0]
    other = torch.sparse_coo_tensor(
        torch.tensor([[0], [1]]), torch.tensor([3.0]), (2, 2)
    ).coalesce()
    result = (explicit + other).coalesce()
    assert result.indices().tolist() == [[0, 0, 1], [0, 1, 1]]
    assert result.values().tolist() == [1.0, 3.0, 2.0]


def test_sparse_mm_layouts_and_validation():
    dense = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    expected = [[-6.0, 2.0], [-12.0, 6.0]]
    assert torch.sparse.mm(dense, _coo()).tolist() == expected
    assert torch.sparse.mm(dense, _csr()).tolist() == expected
    assert torch.sparse.mm(_coo(), dense).tolist() == [[6.0, 8.0], [-3.0, -6.0]]
    assert torch.sparse.mm(_csr(), dense).tolist() == [[6.0, 8.0], [-3.0, -6.0]]
    with pytest.raises(IndexError):
        torch.sparse.mm(_coo(), torch.ones(2))
    with pytest.raises(RuntimeError):
        torch.sparse.mm(_coo(), torch.ones(2, 2, 2))
    with pytest.raises(RuntimeError):
        torch.sparse.mm(_coo(), torch.ones(3, 2))
    with pytest.raises(RuntimeError):
        torch.sparse.mm(_coo(), _csr())


def test_sparse_sum_rejects_non_coo_layouts():
    dense = torch.ones(2, 2)
    for value in (dense, _csr()):
        with pytest.raises(RuntimeError):
            torch.sparse.sum(value)
        with pytest.raises(NotImplementedError):
            torch.sparse.sum(value, dim=0)
    assert torch.sparse.sum(_coo()).item() == -1.0


def test_numpy_exports_follow_grad_mode():
    value = torch.tensor([1.0, 2.0], requires_grad=True)
    for fn in (value.numpy, lambda: np.asarray(value), lambda: np.array(value), value.__array__):
        with pytest.raises(RuntimeError):
            fn()
    with torch.no_grad():
        for fn in (value.numpy, lambda: np.asarray(value), lambda: np.array(value), value.__array__):
            assert fn().tolist() == [1.0, 2.0]
    with torch.inference_mode():
        assert value.numpy().tolist() == [1.0, 2.0]


def test_dlpack_rejects_requires_grad_in_all_modes():
    value = torch.tensor([1.0, 2.0], requires_grad=True)
    for fn in (value.__dlpack__, lambda: torch.from_dlpack(value)):
        with pytest.raises(BufferError, match="require gradient"):
            fn()
    with torch.no_grad():
        with pytest.raises(BufferError):
            value.__dlpack__()
        with pytest.raises(BufferError):
            torch.from_dlpack(value)


def test_frombuffer_bfloat16_and_complex_are_zero_copy():
    for dtype, size in ((torch.bfloat16, 8), (torch.complex64, 2), (torch.complex128, 1)):
        raw = bytearray(16)
        value = torch.frombuffer(raw, dtype=dtype)
        assert str(value.dtype) == str(dtype)
        assert tuple(value.shape) == (size,)
        value[0] = 1.5 if dtype == torch.bfloat16 else (1.0 + 2.0j)
        assert raw != bytearray(16)
    raw = bytearray(8)
    value = torch.frombuffer(raw, dtype=torch.bfloat16)
    value[0] = 1.5
    assert raw.hex() == "c03f000000000000"


def test_frombuffer_readonly_warning_matches_buffer_kind():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.frombuffer(bytes(8), dtype=torch.bfloat16)
    assert any(item.category is UserWarning for item in caught)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.frombuffer(memoryview(bytes(8)), dtype=torch.bfloat16)
    assert not any(item.category is UserWarning for item in caught)

@pytest.mark.parametrize("check_invariants", [None, False, True])
def test_csr_malformed_structure_obeys_invariant_switch(check_invariants):
    build = lambda: torch.sparse_csr_tensor(
        torch.tensor([0, 1]), torch.tensor([0]), torch.tensor([1.0]), (2, 2),
        check_invariants=check_invariants,
    )
    if check_invariants:
        with pytest.raises(RuntimeError):
            build()
    else:
        assert tuple(build().shape) == (2, 2)
    with pytest.raises(RuntimeError):
        torch.sparse_csr_tensor(
            torch.tensor([0, 1, 2]), torch.tensor([1, 0]), torch.ones(2),
            (-1, 2), check_invariants=check_invariants,
        )
    if check_invariants is None:
        with torch.sparse.check_sparse_tensor_invariants(True):
            with pytest.raises(RuntimeError):
                torch.sparse_csr_tensor(
                    torch.tensor([0, 1]), torch.tensor([0]), torch.tensor([1.0]), (2, 2)
                )


def test_csr_sparse_mm_one_dim_dense_is_runtime_error():
    with pytest.raises(RuntimeError, match="mat2 must be a matrix"):
        torch.sparse.mm(_csr(), torch.ones(2))
    with pytest.raises(IndexError):
        torch.sparse.mm(_coo(), torch.ones(2))


def test_dense_csr_mm_backward_matches_cpu_unsupported_layout():
    for dense_grad, value_grad in ((True, True), (False, True)):
        values = torch.tensor([2.0, -3.0], requires_grad=value_grad)
        csr = torch.sparse_csr_tensor(
            torch.tensor([0, 1, 2]), torch.tensor([1, 0]), values, (2, 2)
        )
        dense = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=dense_grad)
        out = torch.sparse.mm(dense, csr)
        assert out.tolist() == [[-6.0, 2.0], [-12.0, 6.0]]
        with pytest.raises(RuntimeError, match="unsupported combination of layouts"):
            out.sum().backward()
    values = torch.tensor([2.0, -3.0])
    csr = torch.sparse_csr_tensor(torch.tensor([0, 1, 2]), torch.tensor([1, 0]), values, (2, 2))
    dense = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    torch.sparse.mm(dense, csr).sum().backward()
    assert dense.grad.tolist() == [[2.0, -3.0], [2.0, -3.0]]


def test_sparse_sum_coo_dim_and_dtype():
    summed = torch.sparse.sum(_coo(), dim=0)
    assert summed.to_dense().tolist() == [-3.0, 2.0]
    assert summed.dtype == torch.float32
    typed = torch.sparse.sum(_coo(), dim=1, dtype=torch.float64)
    assert typed.to_dense().tolist() == [2.0, -3.0]
    assert typed.dtype == torch.float64


def test_frombuffer_reverse_sharing_count_offset_and_lifetime():
    raw = bytearray(16)
    view = torch.frombuffer(raw, dtype=torch.float32, count=2, offset=4)
    assert tuple(view.shape) == (2,)
    raw[4:8] = np.float32(1.5).tobytes()
    assert view[0].item() == pytest.approx(1.5)
    view[1] = 2.5
    assert bytes(raw[8:12]) == np.float32(2.5).tobytes()
    with pytest.raises(ValueError):
        torch.frombuffer(bytearray(3), dtype=torch.float32)
    retained = torch.frombuffer(bytearray(np.float32(3.0).tobytes()), dtype=torch.float32)
    del raw, view
    import gc
    gc.collect()
    assert retained.item() == pytest.approx(3.0)


def test_numpy_exports_in_inference_mode_include_array_protocols():
    value = torch.tensor([1.0, 2.0], requires_grad=True)
    with torch.inference_mode():
        assert np.asarray(value).tolist() == [1.0, 2.0]
        assert np.array(value).tolist() == [1.0, 2.0]
        assert value.__array__().tolist() == [1.0, 2.0]
