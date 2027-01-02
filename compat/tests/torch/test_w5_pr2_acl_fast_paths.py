"""Wave 5 PR 2 ACL embedding, linear, ordering, and reduction contracts."""

import pytest
import torch


def _has_npu():
    npu = getattr(torch, "npu", None)
    return npu is not None and bool(npu.is_available())


def _require_npu():
    if not _has_npu():
        pytest.skip("ACL device is unavailable")


def test_acl_embedding_bf16_forward_backward_padding_duplicates_and_view():
    _require_npu()
    weight = torch.randn((32, 8), device="npu", dtype=torch.bfloat16, requires_grad=True)
    source = torch.tensor([[0, 3, 3, 7, 0, 9, 9, 11], [5, 5, 13, 17, 17, 19, 23, 29]],
                          device="npu", dtype=torch.int64)
    ids = source[:, ::2]
    output = torch.nn.functional.embedding(ids, weight, padding_idx=0)
    assert output.shape == (2, 4, 8)
    loss = output.float().square().mean()
    loss.backward()
    assert weight.grad is not None
    assert torch.equal(weight.grad[0], torch.zeros_like(weight.grad[0]))
    assert torch.isfinite(weight.grad.float()).all()
    assert torch.equal(output[0, 1], weight.detach()[3])


def test_acl_embedding_dispatch_mode_observes_canonical_embedding():
    _require_npu()
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(getattr(func, "__name__", str(func)))
            return func(*args, **(kwargs or {}))

    weight = torch.randn((16, 4), device="npu", dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[1, 1, 4]], device="npu", dtype=torch.int64)
    with Recorder():
        result = torch.nn.functional.embedding(ids, weight, padding_idx=0)
        result.float().sum().backward()
    assert any("embedding" in name.lower() for name in seen)
    assert weight.grad is not None


@pytest.mark.parametrize("shape", [(4, 16), (2, 3, 16)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_acl_linear_bf16_forward_backward_shapes(shape, with_bias):
    _require_npu()
    x = torch.randn(shape, device="npu", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn((12, 16), device="npu", dtype=torch.bfloat16, requires_grad=True)
    bias = (torch.randn((12,), device="npu", dtype=torch.bfloat16, requires_grad=True)
            if with_bias else None)
    result = torch.nn.functional.linear(x, weight, bias)
    assert result.shape == shape[:-1] + (12,)
    result.float().square().mean().backward()
    assert x.grad is not None and weight.grad is not None
    assert bias is None or bias.grad is not None
    assert torch.isfinite(x.grad.float()).all()


def test_acl_linear_dispatch_mode_observes_2d_and_3d_linear():
    _require_npu()
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(getattr(func, "__name__", str(func)))
            return func(*args, **(kwargs or {}))

    x = torch.randn((2, 3, 8), device="npu", dtype=torch.bfloat16)
    weight = torch.randn((5, 8), device="npu", dtype=torch.bfloat16)
    bias = torch.randn((5,), device="npu", dtype=torch.bfloat16)
    with Recorder():
        result = torch.nn.functional.linear(x, weight, bias)
    assert result.shape == (2, 3, 5)
    assert any("linear" in name.lower() or "matmul" in name.lower() for name in seen)


def test_acl_transfer_default_stream_round_trip():
    _require_npu()
    host = torch.arange(4096, dtype=torch.float32)
    device = host.to("npu")
    torch.npu.synchronize()
    back = device.to("cpu")
    assert torch.equal(back, host)


def test_acl_d2h_orders_after_queued_compute_without_explicit_sync():
    _require_npu()
    # Exact power-of-two scale (4096 * 2^-12 == 1.0) keeps y identically 1.0 at
    # every matmul depth without overflow or `* 0` masking.
    a = torch.ones((4096, 4096), device="npu", dtype=torch.bfloat16)
    b = torch.full((4096, 4096), 1.0 / 4096.0, device="npu", dtype=torch.bfloat16)
    torch.npu.synchronize()

    # Exercise .item(), contiguous .cpu(), and strided view .cpu() on separate
    # unsynchronized queued-matmul iterations so an earlier readback cannot
    # drain compute_stream before the next D2H entrypoint runs.
    for step in range(1, 4):
        poison = torch.full((1,), 0x12345678, dtype=torch.int64, device="npu")
        assert poison.item() == 0x12345678
        del poison
        y = a @ b
        for _ in range(12):
            y = y @ b
        res = (y[0, 0].to(torch.int64) + (step - 1)).reshape(1)
        assert res.item() == step

    for step in range(1, 4):
        poison = torch.full((4,), 0x12345678, dtype=torch.int64, device="npu")
        assert poison.cpu().tolist() == [0x12345678] * 4
        del poison
        y = a @ b
        for _ in range(12):
            y = y @ b
        res = y[0, :4].to(torch.int64) + (step - 1)
        assert res.cpu().tolist() == [step] * 4

    for step in range(1, 4):
        poison = torch.full((8,), 0x12345678, dtype=torch.int64, device="npu")
        assert poison.cpu().tolist() == [0x12345678] * 8
        del poison
        y = a @ b
        for _ in range(12):
            y = y @ b
        res = (y[0, :8].to(torch.int64) + (step - 1))[::2]
        assert res.cpu().tolist() == [step] * 4


def test_acl_transfer_explicit_stream_round_trip():
    _require_npu()
    stream_type = getattr(torch.npu, "Stream", None)
    stream_context = getattr(torch.npu, "stream", None)
    if not callable(stream_type) or not callable(stream_context):
        pytest.skip("ACL stream API is unavailable")
    stream = stream_type()
    host = torch.arange(4096, dtype=torch.float32)
    with stream_context(stream):
        device = host.to("npu")
        device = device + 1
        back = device.to("cpu")
    torch.npu.synchronize()
    assert torch.equal(back, host + 1)


def test_acl_sort_topk_and_reduce_contracts():
    _require_npu()
    x = torch.arange(64, device="npu", dtype=torch.float32).reshape(4, 16).flip(-1)
    top_values, top_indices = torch.topk(x, 4, dim=-1)
    sorted_values, sorted_indices = torch.sort(x, dim=-1)
    reduced = x.sum(dim=-1) + x.mean(dim=0)[:4] + x.argmax(dim=-1).to(x.dtype) * 1e-4
    assert top_values.shape == top_indices.shape == (4, 4)
    assert sorted_values.shape == sorted_indices.shape == x.shape
    assert torch.equal(top_values[:, 0], torch.tensor([15.0, 31.0, 47.0, 63.0], device="npu"))
    assert torch.equal(sorted_values[:, 0], torch.tensor([0.0, 16.0, 32.0, 48.0], device="npu"))
    assert torch.isfinite(reduced).all()


def test_module_zero_grad_no_optimizer_fast_path_and_subclass_fallback():
    import weakref

    # Standard no-optimizer fast path clears grads cleanly across steps.
    mod = torch.nn.Linear(8, 4)
    x = torch.randn(2, 8)
    for _ in range(3):
        mod.zero_grad(set_to_none=True)
        assert mod.weight.grad is None and mod.bias.grad is None
        mod(x).square().mean().backward()
        assert mod.weight.grad is not None and mod.bias.grad is not None
    mod.zero_grad(set_to_none=True)
    assert mod.weight.grad is None and mod.bias.grad is None

    # Weakref finalizer on grad falls back cleanly without partial mutation.
    mod(x).square().mean().backward()
    finalized = []
    weakref.finalize(mod.bias.grad, finalized.append, True)
    mod.zero_grad(set_to_none=True)
    assert mod.weight.grad is None and mod.bias.grad is None

    # Active optimizer still clears both module and optimizer grad views.
    opt = torch.optim.Adam(mod.parameters(), lr=1e-3)
    mod(x).square().mean().backward()
    mod.zero_grad(set_to_none=True)
    assert mod.weight.grad is None and mod.bias.grad is None
    opt.step()


def test_pytree_treespec_dataclass_immutable_and_hashable():
    from dataclasses import FrozenInstanceError
    from torch.utils import _pytree

    spec1 = _pytree.tree_flatten({"a": [1, 2], "b": 3})[1]
    spec2 = _pytree.tree_flatten({"a": [4, 5], "b": 6})[1]
    assert spec1 == spec2
    assert hash(spec1) == hash(spec2)
    with pytest.raises(FrozenInstanceError):
        spec1.type = list
