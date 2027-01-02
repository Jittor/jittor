"""Regression tests for F.embedding, nn.Embedding, F.embedding_bag, and nn.EmbeddingBag __torch_function__ dispatch."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def _devices():
    return ["cpu", "cuda"]


def _maybe_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device(device)


@pytest.mark.parametrize("device", _devices())
def test_embedding_and_embedding_bag_custom_torch_function_precedes_metadata_reads(device):
    dev = _maybe_device(device)
    events = []

    class Custom(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types, args, dict(kwargs or {})))
            if getattr(func, "__name__", None) == "__get__":
                raise AssertionError("metadata __get__ fired before public __torch_function__")
            return "custom:" + getattr(func, "__name__", "?")

    w = torch.arange(20, dtype=torch.float32, device=dev).reshape(5, 4)
    ids = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
    ids4 = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev)
    offs = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    psw = torch.ones(4, dtype=torch.float32, device=dev)

    emb_defaults = dict(
        padding_idx=None,
        max_norm=None,
        norm_type=2.0,
        scale_grad_by_freq=False,
        sparse=False,
    )
    bag_defaults = dict(
        offsets=offs,
        max_norm=None,
        norm_type=2,
        scale_grad_by_freq=False,
        mode="mean",
        sparse=False,
        per_sample_weights=None,
        include_last_offset=False,
        padding_idx=None,
    )

    events.clear()
    ids_c = ids.as_subclass(Custom)
    assert F.embedding(ids_c, w) == "custom:embedding"
    assert len(events) == 1
    assert events[0][0] is F.embedding
    assert events[0][1] == (Custom, torch.Tensor)
    assert events[0][2] == (ids_c, w)
    assert events[0][3] == emb_defaults

    events.clear()
    w_c = w.as_subclass(Custom)
    assert F.embedding(ids, w_c) == "custom:embedding"
    assert len(events) == 1
    assert events[0][0] is F.embedding
    assert events[0][1] == (Custom, torch.Tensor)
    assert events[0][2] == (ids, w_c)

    events.clear()
    emb_mod = nn.Embedding(5, 4).to(dev)
    assert emb_mod(ids_c) == "custom:embedding"
    assert len(events) == 1
    assert events[0][0] is F.embedding
    assert events[0][1] == (Custom,)
    assert events[0][2] == (ids_c, emb_mod.weight)
    assert events[0][3] == emb_defaults

    # Invalid dtype on custom subclass must still dispatch before validation.
    events.clear()
    bad_ids_c = torch.zeros(3, dtype=torch.float32, device=dev).as_subclass(Custom)
    assert F.embedding(bad_ids_c, w) == "custom:embedding"
    assert len(events) == 1 and events[0][0] is F.embedding

    events.clear()
    ids4_c = ids4.as_subclass(Custom)
    assert F.embedding_bag(ids4_c, w, offsets=offs) == "custom:embedding_bag"
    assert len(events) == 1
    assert events[0][0] is F.embedding_bag
    assert events[0][1] == (Custom, torch.Tensor)
    assert events[0][2] == (ids4_c, w)
    assert events[0][3] == bag_defaults
    assert type(events[0][3]["norm_type"]) is int

    events.clear()
    assert F.embedding_bag(ids4, w_c, offsets=offs) == "custom:embedding_bag"
    assert len(events) == 1 and events[0][0] is F.embedding_bag

    events.clear()
    offs_c = offs.as_subclass(Custom)
    assert F.embedding_bag(ids4, w, offsets=offs_c) == "custom:embedding_bag"
    assert len(events) == 1 and events[0][0] is F.embedding_bag
    assert events[0][3]["offsets"] is offs_c

    events.clear()
    psw_c = psw.as_subclass(Custom)
    assert F.embedding_bag(ids4, w, offsets=offs, mode="sum", per_sample_weights=psw_c) == "custom:embedding_bag"
    assert len(events) == 1 and events[0][0] is F.embedding_bag
    assert events[0][3]["per_sample_weights"] is psw_c

    # 1-D input with offsets=None on custom subclass must dispatch before validation.
    events.clear()
    assert F.embedding_bag(ids_c, w) == "custom:embedding_bag"
    assert len(events) == 1 and events[0][0] is F.embedding_bag

    events.clear()
    bag_mod = nn.EmbeddingBag(5, 4).to(dev)
    assert bag_mod(ids4_c, offs) == "custom:embedding_bag"
    assert len(events) == 1
    assert events[0][0] is F.embedding_bag
    assert events[0][1] == (Custom, torch.Tensor)


@pytest.mark.parametrize("device", _devices())
def test_embedding_and_embedding_bag_delegating_subclass_single_event_and_preservation(device):
    dev = _maybe_device(device)
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types, args, dict(kwargs or {})))
            return super().__torch_function__(func, types, args, kwargs)

    w = torch.arange(20, dtype=torch.float32, device=dev).reshape(5, 4)
    ids = torch.tensor([0, 1, 2], dtype=torch.int64, device=dev)
    ids4 = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev)
    offs = torch.tensor([0, 2], dtype=torch.int64, device=dev)
    psw = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=dev)

    expected_emb = F.embedding(ids, w)
    expected_bag = F.embedding_bag(ids4, w, offsets=offs)
    expected_bag_psw = F.embedding_bag(ids4, w, offsets=offs, mode="sum", per_sample_weights=psw)
    expected_bag_2d = F.embedding_bag(ids4.reshape(2, 2), w)

    # F.embedding with subclass ids / weight and nn.Embedding
    for call_fn, expect_types in [
        (lambda: F.embedding(ids.as_subclass(Rec), w), (Rec, torch.Tensor)),
        (lambda: F.embedding(ids, w.as_subclass(Rec)), (Rec, torch.Tensor)),
    ]:
        events.clear()
        out = call_fn()
        call_events = list(events)
        assert type(out) is Rec
        assert len(call_events) == 1
        assert call_events[0][0] is F.embedding
        assert call_events[0][1] == expect_types
        assert tuple(out.shape) == (3, 4)
        torch.testing.assert_close(out.as_subclass(torch.Tensor), expected_emb)

    events.clear()
    emb_mod = nn.Embedding(5, 4).to(dev)
    out_mod = emb_mod(ids.as_subclass(Rec))
    call_events = list(events)
    assert type(out_mod) is Rec
    assert len(call_events) == 1
    assert call_events[0][0] is F.embedding
    assert call_events[0][1] == (Rec,)
    assert tuple(out_mod.shape) == (3, 4)

    # F.embedding_bag with subclass ids / weight / offsets / per_sample_weights / 2D
    for call_fn, expect_val in [
        (lambda: F.embedding_bag(ids4.as_subclass(Rec), w, offsets=offs), expected_bag),
        (lambda: F.embedding_bag(ids4, w.as_subclass(Rec), offsets=offs), expected_bag),
        (lambda: F.embedding_bag(ids4, w, offsets=offs.as_subclass(Rec)), expected_bag),
        (lambda: F.embedding_bag(ids4, w, offsets=offs, mode="sum", per_sample_weights=psw.as_subclass(Rec)), expected_bag_psw),
        (lambda: F.embedding_bag(ids4.reshape(2, 2).as_subclass(Rec), w), expected_bag_2d),
    ]:
        events.clear()
        out = call_fn()
        call_events = list(events)
        assert type(out) is Rec
        assert any(ev[0] is F.embedding_bag for ev in call_events)
        pub_ev = [ev for ev in call_events if ev[0] is F.embedding_bag]
        assert len(pub_ev) == 1
        assert pub_ev[0][1] == (Rec, torch.Tensor)
        assert type(pub_ev[0][3]["norm_type"]) is int
        assert tuple(out.shape) == (2, 4)
        torch.testing.assert_close(out.as_subclass(torch.Tensor), expect_val)

    # Non-per_sample_weights cases must have strictly 1 event (no leading __get__)
    for call_fn in [
        lambda: F.embedding_bag(ids4.as_subclass(Rec), w, offsets=offs),
        lambda: F.embedding_bag(ids4, w.as_subclass(Rec), offsets=offs),
        lambda: F.embedding_bag(ids4, w, offsets=offs.as_subclass(Rec)),
        lambda: F.embedding_bag(ids4.reshape(2, 2).as_subclass(Rec), w),
    ]:
        events.clear()
        out = call_fn()
        call_events = list(events)
        assert len(call_events) == 1 and call_events[0][0] is F.embedding_bag

    events.clear()
    bag_mod = nn.EmbeddingBag(5, 4).to(dev)
    out_bag_mod = bag_mod(ids4.as_subclass(Rec), offs)
    call_events = list(events)
    assert type(out_bag_mod) is Rec
    assert len(call_events) == 1
    assert call_events[0][0] is F.embedding_bag
    assert call_events[0][1] == (Rec, torch.Tensor)
    assert tuple(out_bag_mod.shape) == (2, 4)


def test_embedding_bag_validation_errors_fire_after_torch_function():
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types, args, dict(kwargs or {})))
            return super().__torch_function__(func, types, args, kwargs)

    w = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    ids = torch.tensor([0, 1, 2], dtype=torch.int64)
    ids4 = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    offs = torch.tensor([0, 2], dtype=torch.int64)

    events.clear()
    with pytest.raises(ValueError, match="offsets has to be a 1D Tensor but got None"):
        F.embedding_bag(ids.as_subclass(Rec), w)
    assert len(events) == 1
    assert events[0][0] is F.embedding_bag

    events.clear()
    with pytest.raises(ValueError, match="offsets has to be a 1D Tensor"):
        F.embedding_bag(ids.as_subclass(Rec), w, offsets=offs.reshape(1, 2))
    assert len(events) == 1
    assert events[0][0] is F.embedding_bag

    events.clear()
    with pytest.raises(ValueError, match="if input is 2D, then offsets has to be None"):
        F.embedding_bag(ids4.reshape(2, 2).as_subclass(Rec), w, offsets=offs)
    assert len(events) == 1
    assert events[0][0] is F.embedding_bag

    events.clear()
    with pytest.raises(RuntimeError, match="Long, Int"):
        F.embedding(torch.zeros(3, dtype=torch.float32).as_subclass(Rec), w)
    assert len(events) == 1
    assert events[0][0] is F.embedding

    assert F.embedding_bag.__name__ == "embedding_bag"
    assert F.embedding_bag.__qualname__ == "embedding_bag"
    assert F.embedding_bag.__module__ == "torch.nn.functional"
