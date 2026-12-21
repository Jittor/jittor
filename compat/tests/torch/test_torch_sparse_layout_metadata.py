"""Sparse metadata is distinct from allocating a sparse tensor."""
import pickle

import numpy as np
import pytest
import torch
import jittor as jt


_LAYOUT_NAMES = ("sparse_coo", "sparse_csr", "sparse_csc", "sparse_bsr", "sparse_bsc")


def test_sparse_layout_tokens_are_distinct_and_stable():
    tokens = [getattr(torch, name) for name in _LAYOUT_NAMES]
    assert len(set(tokens)) == len(tokens)
    for name, token in zip(_LAYOUT_NAMES, tokens):
        assert isinstance(token, torch.layout)
        assert token is getattr(torch, name)
        assert str(token) == repr(token) == "torch." + name
        assert token != torch.strided
        assert pickle.loads(pickle.dumps(token)) == token


@pytest.mark.parametrize("name", _LAYOUT_NAMES)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sparse_token_does_not_silently_allocate_dense(name, device):
    if device == "cuda" and not jt.compiler.has_rocm:
        pytest.skip("real ROCm device required")
    token = getattr(torch, name)
    with jt.flag_scope(use_cuda=int(device == "cuda"), backend_fallback="error"):
        reference = torch.zeros((2, 3), device=device, layout=torch.strided)
        with pytest.raises(NotImplementedError, match="does not allocate tensors with layout"):
            torch.empty((2, 3), device=device, layout=token)
        with pytest.raises(NotImplementedError, match="does not allocate tensors with layout"):
            torch.zeros((2, 3), device=device, layout=token)
        with pytest.raises(NotImplementedError, match="does not allocate tensors with layout"):
            torch.empty_like(reference, layout=token)
        assert reference.layout == torch.strided and not reference.is_sparse
        assert str(reference.device).split(":")[0] == device
        if device == "cuda":
            assert jt.core.dispatch_context([reference])[0] == "rocm"


def test_existing_coo_constructor_still_supports_scalar_matrices():
    with jt.flag_scope(use_cuda=0, backend_fallback="error"):
        indices = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64, device="cpu")
        values = torch.tensor([2., -3.], device="cpu")
        sparse = torch.sparse_coo_tensor(indices, values, (2, 2)).coalesce()
        assert sparse._nnz() == 2
        np.testing.assert_array_equal(sparse.to_dense().numpy(), [[0., 2.], [-3., 0.]])
        np.testing.assert_array_equal(sparse.values().numpy(), [2., -3.])
