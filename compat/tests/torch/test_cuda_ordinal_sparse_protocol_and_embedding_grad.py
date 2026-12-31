"""Regression tests for CUDA device ordinal validation, sparse COO/CSR protocol, and Embedding(sparse=True) grad."""
import pytest
import torch
import torch.nn.functional as F

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_invalid_device_ordinal_validation():
    cnt = torch.cuda.device_count()
    oob = cnt + 98

    assert isinstance(torch.cuda.get_device_name(0), str) and len(torch.cuda.get_device_name(0)) > 0
    assert len(torch.cuda.get_device_capability(0)) == 2
    props0 = torch.cuda.get_device_properties(0)
    assert props0.name == torch.cuda.get_device_name(0)
    assert props0.max_threads_per_multi_processor > 0

    for bad in (oob, -1, True, f"cuda:{oob}", torch.device("cuda", oob)):
        with pytest.raises(AssertionError, match="Invalid device id"):
            torch.cuda.get_device_name(bad)
        with pytest.raises(AssertionError, match="Invalid device id"):
            torch.cuda.get_device_capability(bad)
        with pytest.raises(AssertionError, match="Invalid device id"):
            torch.cuda.get_device_properties(bad)

    for cpu_arg in ("cpu", torch.device("cpu")):
        with pytest.raises(ValueError, match="Expected a cuda device"):
            torch.cuda.get_device_name(cpu_arg)
        with pytest.raises(ValueError, match="Expected a cuda device"):
            torch.cuda.get_device_capability(cpu_arg)
        with pytest.raises(ValueError, match="Expected a cuda device"):
            torch.cuda.get_device_properties(cpu_arg)

    assert torch.cuda.synchronize(-1) is None
    for bad_sync in (oob, f"cuda:{oob}", torch.device("cuda", oob)):
        with pytest.raises(RuntimeError, match="invalid device ordinal"):
            torch.cuda.synchronize(bad_sync)
    with pytest.raises(ValueError, match="Expected a cuda device"):
        torch.cuda.synchronize("cpu")

    s_neg = torch.cuda.Stream(device=-1)
    assert s_neg.device == torch.device("cuda", torch.cuda.current_device())
    for bad_stream in (oob, f"cuda:{oob}", torch.device("cuda", oob)):
        with pytest.raises(RuntimeError, match="invalid device ordinal"):
            torch.cuda.Stream(device=bad_stream)
    with pytest.raises(ValueError, match="Expected a cuda device"):
        torch.cuda.Stream(device="cpu")


@pytest.mark.parametrize("device", _DEVICES)
def test_sparse_coo_csr_tensor_protocol_ops_and_explicit_zero_sum(device):
    i = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64, device=device)
    v = torch.tensor([2.0, -3.0], dtype=torch.float32, device=device)
    sp = torch.sparse_coo_tensor(i, v, (2, 2)).coalesce()
    dense = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
    csr = torch.sparse_csr_tensor(
        torch.tensor([0, 1, 2], dtype=torch.int64, device=device),
        torch.tensor([1, 0], dtype=torch.int64, device=device),
        torch.tensor([2.0, -3.0], dtype=torch.float32, device=device),
        (2, 2),
    )

    assert sp.layout == torch.sparse_coo
    assert (sp.sparse_dim(), sp.dense_dim(), sp.numel(), len(sp)) == (2, 0, 4, 2)
    assert sp.is_sparse is True and sp.is_sparse_csr is False
    assert sp.T.layout == torch.sparse_coo
    assert sp.T.to_dense().cpu().tolist() == [[0.0, -3.0], [2.0, 0.0]]
    assert sp.clone().layout == torch.sparse_coo
    assert sp.detach().layout == torch.sparse_coo
    assert sp.to(torch.float64).dtype == torch.float64 and sp.to(torch.float64).layout == torch.sparse_coo

    assert sp[0, 1].ndim == 0 and sp[0, 1].item() == 2.0
    assert sp[0, 0].ndim == 0 and sp[0, 0].item() == 0.0
    row0 = sp[0]
    assert row0.layout == torch.sparse_coo and tuple(row0.shape) == (2,)
    assert row0.indices().cpu().tolist() == [[1]] and row0.values().cpu().tolist() == [2.0]

    d_sp = dense.to_sparse()
    assert d_sp.layout == torch.sparse_coo and d_sp.is_coalesced()
    assert d_sp.to_dense().cpu().tolist() == [[1.0, 2.0], [3.0, 4.0]]
    d_csr = dense.to_sparse_csr()
    assert d_csr.layout == torch.sparse_csr
    assert d_csr.to_dense().cpu().tolist() == [[1.0, 2.0], [3.0, 4.0]]

    assert sp.to_sparse_coo().layout == torch.sparse_coo
    sp_csr = sp.to_sparse_csr()
    assert sp_csr.layout == torch.sparse_csr
    assert sp_csr.crow_indices().cpu().tolist() == [0, 1, 2]
    assert sp_csr.col_indices().cpu().tolist() == [1, 0]
    assert csr.to_sparse_coo().layout == torch.sparse_coo
    assert csr.to_sparse_coo().indices().cpu().tolist() == [[0, 1], [1, 0]]

    sm = torch.sparse.softmax(sp, dim=1)
    assert sm.layout == torch.sparse_coo and sm.is_coalesced()
    assert sm.to_dense().cpu().tolist() == [[0.0, 1.0], [1.0, 0.0]]

    amm = torch.sparse.addmm(dense, sp, dense, beta=0.5, alpha=2.0)
    assert amm.layout == torch.strided
    assert amm.cpu().tolist() == [[12.5, 17.0], [-4.5, -10.0]]

    samm = torch.sparse.sampled_addmm(csr, dense, dense, beta=0.5, alpha=2.0)
    assert samm.layout == torch.sparse_csr
    assert samm.values().cpu().tolist() == [21.0, 28.5]
    with pytest.raises(NotImplementedError):
        torch.sparse.sampled_addmm(sp, dense, dense)

    mm_coo = torch.sparse.mm(sp, sp)
    assert mm_coo.layout == torch.sparse_coo and mm_coo.is_coalesced()
    assert mm_coo.indices().cpu().tolist() == [[0, 1], [0, 1]]
    assert mm_coo.values().cpu().tolist() == [-6.0, -6.0]

    mm_csr = torch.sparse.mm(csr, csr)
    assert mm_csr.layout == torch.sparse_csr
    assert mm_csr.to_dense().cpu().tolist() == [[-6.0, 0.0], [0.0, -6.0]]

    with pytest.raises(RuntimeError, match=r"add\(sparse, dense\) is not supported"):
        _ = sp + dense
    assert (dense + sp).cpu().tolist() == [[1.0, 4.0], [0.0, 4.0]]
    with pytest.raises(NotImplementedError):
        torch.equal(sp, sp)

    mul2 = sp * 2
    div2 = sp / 2
    assert mul2.layout == torch.sparse_coo and mul2.to_dense().cpu().tolist() == [[0.0, 4.0], [-6.0, 0.0]]
    assert div2.layout == torch.sparse_coo and div2.to_dense().cpu().tolist() == [[0.0, 1.0], [-1.5, 0.0]]

    with pytest.raises(TypeError):
        torch.sparse_coo_tensor(i, v, (2, 2), layout=torch.sparse_csr)

    i2 = torch.tensor([[0, 0, 1], [0, 0, 1]], dtype=torch.int64, device=device)
    v2 = torch.tensor([1.0, -1.0, 2.0], dtype=torch.float32, device=device)
    sp2 = torch.sparse_coo_tensor(i2, v2, (3, 2))
    r = torch.sparse.sum(sp2, dim=0)
    assert r.layout == torch.sparse_coo
    assert r.is_coalesced() is True
    assert r.indices().cpu().tolist() == [[0, 1]]
    assert r.coalesce().indices().cpu().tolist() == [[0, 1]]
    assert r.coalesce().values().cpu().tolist() == [0.0, 2.0]


@pytest.mark.parametrize("device", _DEVICES)
def test_embedding_and_embedding_bag_sparse_true_coo_grad(device):
    W = torch.arange(15, dtype=torch.float32, device=device).reshape(5, 3)
    inp = torch.tensor([[1, 1, 2], [0, 2, 2]], dtype=torch.int64, device=device)

    emb = torch.nn.Embedding.from_pretrained(W.clone(), freeze=False, sparse=True)
    emb(inp).sum().backward()
    g1 = emb.weight.grad
    assert g1.layout == torch.sparse_coo and g1.is_sparse is True
    assert g1.is_coalesced() is False
    g1c = g1.coalesce()
    assert g1c.indices().cpu().tolist() == [[0, 1, 2]]
    assert g1c.values().cpu().tolist() == [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
    assert g1.to_dense().cpu().tolist() == [
        [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
    ]

    # Accumulate a second backward without zero_grad
    emb(torch.tensor([1, 4], dtype=torch.int64, device=device)).sum().backward()
    g1_acc = emb.weight.grad.coalesce()
    assert g1_acc.indices().cpu().tolist() == [[0, 1, 2, 4]]
    assert g1_acc.values().cpu().tolist() == [
        [1.0, 1.0, 1.0], [3.0, 3.0, 3.0], [3.0, 3.0, 3.0], [1.0, 1.0, 1.0],
    ]

    emb_pad = torch.nn.Embedding.from_pretrained(W.clone(), freeze=False, sparse=True, padding_idx=0)
    inp_pad = torch.tensor([[0, 1, 2], [1, 0, 1]], dtype=torch.int64, device=device)
    emb_pad(inp_pad).sum().backward()
    gp = emb_pad.weight.grad
    assert gp.layout == torch.sparse_coo and gp.is_sparse is True and gp.is_coalesced() is False
    gpc = gp.coalesce()
    assert gpc.indices().cpu().tolist() == [[1, 2]]
    assert gpc.values().cpu().tolist() == [[3.0, 3.0, 3.0], [1.0, 1.0, 1.0]]

    W3 = W.clone().requires_grad_(True)
    F.embedding(inp, W3, sparse=True).sum().backward()
    assert W3.grad.layout == torch.sparse_coo and W3.grad.is_sparse and not W3.grad.is_coalesced()
    assert W3.grad.coalesce().indices().cpu().tolist() == [[0, 1, 2]]
    assert W3.grad.coalesce().values().cpu().tolist() == [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]

    W4 = W.clone().requires_grad_(True)
    inp4 = torch.tensor([1, 1, 2, 0, 2, 2], dtype=torch.int64, device=device)
    offs = torch.tensor([0, 2, 4], dtype=torch.int64, device=device)
    F.embedding_bag(inp4, W4, offs, mode="sum", sparse=True).sum().backward()
    assert W4.grad.layout == torch.sparse_coo and W4.grad.is_sparse and not W4.grad.is_coalesced()
    assert W4.grad.coalesce().indices().cpu().tolist() == [[0, 1, 2]]
    assert W4.grad.coalesce().values().cpu().tolist() == [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]

    W5 = W.clone().requires_grad_(True)
    F.embedding_bag(inp4, W5, offs, mode="mean", sparse=True).sum().backward()
    assert W5.grad.layout == torch.sparse_coo
    assert W5.grad.coalesce().values().cpu().tolist() == [[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [1.5, 1.5, 1.5]]

    # Control: sparse=False remains dense strided
    emb_dense = torch.nn.Embedding.from_pretrained(W.clone(), freeze=False, sparse=False)
    emb_dense(inp).sum().backward()
    assert emb_dense.weight.grad.layout == torch.strided and not emb_dense.weight.grad.is_sparse
