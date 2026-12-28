"""Functional single-rank exchange never aliases the input or fakes communication."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch.distributed import _functional_collectives as funcol


@pytest.mark.parametrize("shape", [(3, 4), (0, 4), (1, 3, 5), (5, 0)])
@pytest.mark.parametrize("explicit", [False, True])
def test_single_rank_exchange(shape, explicit):
    x = torch.ones(shape, dtype=torch.float32)
    sizes = [shape[0]] if explicit else None
    result = funcol.wait_tensor(funcol.all_to_all_single(x, sizes, sizes, [0]))
    assert result is not x
    assert result.dtype == x.dtype and result.device == x.device and result.is_contiguous()
    assert tuple(result.shape) == shape and torch.equal(result, x)
    if x.numel():
        result.zero_()
        assert x.sum().item() == x.numel()


def test_named_group_and_raw_dispatch_agree_on_strided_inputs():
    x = torch.arange(15).reshape(3, 5).t()
    y = funcol.all_to_all_single(x, [5], [5], "world")
    raw = torch.ops._c10d_functional.all_to_all_single.default(x, [5], [5], "0")
    for result in (raw, y):
        assert result.is_contiguous() and torch.equal(x, result)
        assert result.data_ptr() != x.data_ptr()


@pytest.mark.parametrize("out,inp", [
    (None, [3]), ([3], None), ([1, 2], [3]), ([3], [2]), ([-1], [3]), ([3], [2.0]),
])
def test_invalid_splits_never_change_sender(out, inp):
    x = torch.arange(3)
    with pytest.raises((TypeError, ValueError)):
        funcol.all_to_all_single(x, out, inp, [0])
    assert x.tolist() == [0, 1, 2]


def test_exchange_refuses_unknown_membership_and_multirank(monkeypatch):
    from jittor.compat import functional_collectives as owner
    from jittor.distributed import process_group

    x = torch.arange(4)
    singleton = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    assert torch.equal(x, funcol.all_to_all_single(x, None, None, singleton))
    for group in ([1], [0, 1], "unknown", SimpleNamespace(size=lambda: 1, rank=lambda: -1),
                  SimpleNamespace(size=lambda: 2, rank=lambda: 0)):
        with pytest.raises(NotImplementedError):
            funcol.all_to_all_single(x, None, None, group)
    with pytest.raises(NotImplementedError):
        funcol.all_to_all_single(x, None, None, [0], tag="unresolved")
    with pytest.raises(ValueError):
        funcol.all_to_all_single(torch.tensor(1), None, None, [0])
    with monkeypatch.context() as m:
        m.setattr(owner, "_world_size", lambda: 2)
        with pytest.raises(NotImplementedError):
            funcol.all_to_all_single(x, None, None, singleton)
    monkeypatch.setattr(process_group, "get_world_size", lambda: 2)
    with pytest.raises(NotImplementedError):
        funcol.all_to_all_single(x, None, None, "world")


def test_only_resolved_singleton_meshes_are_admitted():
    x = torch.arange(3)
    group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    mesh = SimpleNamespace(get_group=lambda dim=0: group if dim == 0 else None)
    for choice in ([[0]], mesh, (mesh, 0)):
        assert torch.equal(funcol.all_to_all_single(x, None, None, choice), x)
    for choice in ([False], [0.], [torch.tensor(0)], (mesh, 1), [[0, 1]]):
        with pytest.raises(NotImplementedError):
            funcol.all_to_all_single(x, None, None, choice)


@pytest.mark.usefixtures("single_rank_world")
@pytest.mark.parametrize("async_op", [False, True])
@pytest.mark.parametrize("rows", [0, 3])
def test_count_exchange_writes_supplied_storage(rows, async_op):
    x = torch.arange(rows * 2).reshape(rows, 2)
    out = torch.full_like(x, -1)
    alias = out.detach()
    from jittor.compat.torch.installers import distributed

    with mock.patch.object(distributed, "_sync_collective") as sync:
        work = torch.distributed.all_to_all_single(out, x, group=None, async_op=async_op)
    sync.assert_not_called()
    if async_op:
        work.wait()
        assert work.is_completed()
    else:
        assert work is None
    assert torch.equal(out, x) and torch.equal(alias, x)
    out.zero_()
    assert torch.equal(torch.arange(rows * 2).reshape(rows, 2), x)


@pytest.mark.usefixtures("single_rank_world")
def test_out_variant_validates_before_writing(monkeypatch):
    from jittor.distributed import process_group

    x = torch.arange(3)
    exchange = torch.distributed.all_to_all_single
    for out, splits in [(torch.ones(3), None), (torch.ones_like(x)[:2], None),
                        (torch.ones_like(x), [1, 2]), (torch.ones_like(x), [2])]:
        with pytest.raises(ValueError):
            exchange(out, x, splits, [3])
        assert out.tolist() == [1] * out.numel()
    out = torch.ones_like(x)
    monkeypatch.setattr(process_group, "get_world_size", lambda: 2)
    with pytest.raises(NotImplementedError):
        exchange(out, x, async_op=True)
    assert out.tolist() == [1, 1, 1]
