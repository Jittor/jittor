"""Rank-local BatchNorm and DDP's in-place buffer broadcasts."""
import pytest
import numpy as np
import torch
import jittor as jt
from jittor.compat import collectives


def test_non_hccl_bucket_pack_preserves_values_and_shapes():
    # Exercise the no-grad path used by DDP during initial parameter sync.
    buffers = []

    def loopback(packed):
        buffers.extend(packed)
        return packed

    with torch.no_grad():
        values = [torch.tensor([[1., 2.], [3., 4.]]), torch.tensor([5., 6.])]
        result = collectives._coalesced_broadcast(values, loopback, is_hccl=False)
        assert len(buffers) == 1
        assert buffers[0].tolist() == [1., 2., 3., 4., 5., 6.]
        assert len(result) == len(values)
        for actual, expected in zip(result, values):
            assert tuple(actual.shape) == tuple(expected.shape)
            assert actual.dtype == expected.dtype
            assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize("is_hccl", [False, True])
def test_eager_rank0_chunks_publish_before_repacking(is_hccl):
    # Two tensors exactly fill the first chunk, then one oversized tensor
    # and a short tail. Use the real pack, unpack and storage-copy paths.
    if is_hccl and not getattr(jt.compiler, "has_acl", False):
        pytest.skip("HCCL packing uses the ACL mapped_concat kernel")
    device = "npu" if is_hccl else "cpu"
    values = [torch.full((n,), float(i), device=device, dtype=torch.float32)
              for i, n in enumerate((1, 2, 5, 1))]
    aliases = [value.detach() for value in values]
    ptrs = [value.var_ptr for value in values]
    sizes = []

    def deliver(packed):
        if sizes:
            previous = 1 if len(sizes) == 1 else 2
            assert aliases[previous].tolist() == [previous + 10.] * values[previous].numel()
        sizes.append(sum(t.numel() for t in packed))
        return [t + 10. for t in packed]

    with torch.no_grad():
        collectives._broadcast_eager_chunks(values, deliver, is_hccl, max_bytes=12)

    assert sizes == [3, 5, 1]
    assert [value.var_ptr for value in values] == ptrs
    for i, alias in enumerate(aliases):
        assert alias.tolist() == [i + 10.] * alias.numel()


def test_mapped_concat_requires_hccl_and_no_grad():
    from types import SimpleNamespace

    ops = SimpleNamespace(mapped_concat=object())
    mod = SimpleNamespace(core=SimpleNamespace(ops=ops), flags=SimpleNamespace(no_grad=1))
    assert collectives._raw_collective_ops(mod)[6] is None
    assert collectives._raw_collective_ops(mod, is_hccl=False)[6] is None
    assert collectives._raw_collective_ops(mod, is_hccl=True)[6] is ops.mapped_concat
    grad_mod = SimpleNamespace(core=mod.core, flags=SimpleNamespace(no_grad=0))
    assert collectives._raw_collective_ops(grad_mod, is_hccl=True)[6] is None


class BufferedModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones((1,)))
        self.register_buffer('offset', torch.zeros((1,)))
        self.register_buffer('temporary', torch.zeros((1,)), persistent=False)

    def forward(self, value):
        return value * self.weight + self.offset


@pytest.mark.parametrize('broadcast_buffers', (True, False))
def test_ddp_broadcasts_buffers_before_forward_and_honors_the_option(monkeypatch, broadcast_buffers):
    module = BufferedModule()
    # Other suites deliberately reload the public modules. Patch the owners
    # used by this exported class, rather than a possibly replaced alias.
    namespace = torch.nn.parallel.DistributedDataParallel._jittor_ddp_broadcast_parameters.__globals__
    monkeypatch.setitem(namespace, '_ddp_world_size', lambda: 2)
    calls = []

    def broadcast(values):
        for value in values:
            calls.append(value)
            with torch.no_grad():
                value.fill_(7.)
        return values

    monkeypatch.setattr(namespace['_collectives'], '_broadcast_from_rank0_many', broadcast)
    ddp = torch.nn.parallel.DistributedDataParallel(module, broadcast_buffers=broadcast_buffers)
    buffer_count = len(list(module.buffers()))
    assert len(calls) == len(list(module.parameters())) + (buffer_count if broadcast_buffers else 0)
    calls.clear()
    with torch.no_grad():
        module.offset.zero_()
        module.temporary.zero_()
    ddp(torch.ones((1,)))
    assert len(calls) == (buffer_count if broadcast_buffers else 0)
    np.testing.assert_array_equal(module.offset.numpy(), [7. if broadcast_buffers else 0.])


def test_rank0_broadcast_preserves_existing_storage_aliases(monkeypatch):
    value = torch.tensor([1., 2.])
    alias = value.detach()
    before = value.var_ptr
    monkeypatch.setattr(collectives, '_world_size', lambda: 2)
    monkeypatch.setattr(jt.Var, 'mpi_broadcast', lambda self: self + 3., raising=False)
    collectives._broadcast_from_rank0(value)
    assert value.var_ptr == before
    np.testing.assert_array_equal(alias.numpy(), [4., 5.])


def test_standard_batchnorm_is_local_and_explicit_sync_remains_available():
    for name in ('BatchNorm1d', 'BatchNorm2d', 'BatchNorm3d'):
        assert not hasattr(getattr(torch.nn, name)(3), 'sync')
    assert jt.nn.BatchNorm(3).sync
    assert torch.nn.SyncBatchNorm(3)._sync
    model = torch.nn.Sequential(torch.nn.BatchNorm2d(3))
    converted = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    assert isinstance(converted[0], torch.nn.SyncBatchNorm) and converted[0]._sync
