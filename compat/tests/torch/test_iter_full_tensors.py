from types import SimpleNamespace

import numpy as np
import pytest

from jittor.compat.fsdp2 import shard
from jittor.compat.torch import iter_full_tensors


class _Parameter:
    _dtensor_placements = ()
    def to(self, device, *, non_blocking):
        assert device == 0 and non_blocking
        return self


class _Method:
    def __init__(self, state, entry, fn):
        self.state = lambda: state
        self.entry = lambda: entry
        self.function = fn
        self.role = "shard"

    def __call__(self):
        return "original"


def _fixture(monkeypatch):
    calls = []

    def gather(buf, group):
        calls.append((id(buf), group))
        return buf.copy()

    def param(state, offset):
        p = _Parameter()
        p.device = SimpleNamespace(type="cuda")
        entry = SimpleNamespace(shard=p, flat_offset=offset, numel=4, shape=(2, 2))
        p.full_tensor = _Method(state, entry, shard._fsdp_var_full_tensor)
        return p

    monkeypatch.setattr(shard, "_ShardTensorMethod", _Method)
    monkeypatch.setattr(shard.common, "_all_gather_shards", gather)
    monkeypatch.setattr(shard.common, "_slice_flat", lambda x, i, n: x[i:i+n])
    state = SimpleNamespace(true_fsdp_initialized=True, true_fsdp_unsharded=False, true_fsdp_flat=True,
                            true_fsdp_world_size=2, true_fsdp_flat_shard=np.arange(10), shard_group=object())
    params = {"a": param(state, 0), "b": param(state, 5)}
    return calls, state, params


def test_flat_export_keeps_order_offsets_and_releases_snapshot(monkeypatch):
    calls, state, params = _fixture(monkeypatch)
    first = dict(iter_full_tensors(params, 0))
    assert list(first) == ["a", "b"] and len(calls) == 1
    np.testing.assert_array_equal(first["a"], [[0, 1], [2, 3]])
    np.testing.assert_array_equal(first["b"], [[5, 6], [7, 8]])
    state.true_fsdp_flat_shard += 10
    second = dict(iter_full_tensors(params, 0))
    assert len(calls) == 2 and second["a"][0, 0] == 10 and first["a"][0, 0] == 0


@pytest.mark.parametrize("change", ["buffer", "group", "ordinary", "interleaved"])
def test_flat_export_never_reuses_across_boundaries(change, monkeypatch):
    calls, state, params = _fixture(monkeypatch)
    if change == "ordinary":
        params = {"a": params["a"], "ordinary": "text", "b": params["b"]}
    iterator = iter_full_tensors(params, 0)
    assert next(iterator)[0] == "a"
    if change == "buffer":
        state.true_fsdp_flat_shard = state.true_fsdp_flat_shard.copy()
    elif change == "group":
        state.shard_group = object()
    elif change == "ordinary":
        assert next(iterator) == ("ordinary", "text")
    else:
        assert list(dict(iter_full_tensors(params, 0))) == ["a", "b"]
    assert list(dict(iterator)) == ["b"] and len(calls) == 2


@pytest.mark.parametrize("reason", ["cpu", "grad", "full", "unsharded", "not_flat",
                                    "world", "uninitialized", "different_method", "rebound"])
def test_ineligible_exports_call_original_full_tensor(reason, monkeypatch):
    calls, state, params = _fixture(monkeypatch)
    a = params["a"]
    if reason == "cpu":
        a.device.type = "cpu"
    elif reason in ("grad", "full"):
        a.full_tensor.role = "grad_shard" if reason == "grad" else "full"
    elif reason == "unsharded":
        state.true_fsdp_unsharded = True
    elif reason == "not_flat":
        state.true_fsdp_flat = False
    elif reason == "world":
        state.true_fsdp_world_size = 1
    elif reason == "uninitialized":
        state.true_fsdp_initialized = False
    elif reason == "different_method":
        a.full_tensor.function = object()
    elif reason == "rebound":
        a.full_tensor.entry().shard = object()
    assert dict(iter_full_tensors({"a": a}, 0)) == {"a": "original"}
    assert not calls


def test_plain_parameters_keep_identity():
    values = {"first": object(), "last": object()}
    assert list(iter_full_tensors(values, 0)) == list(values.items())


def test_generator_close_releases_iteration_cache(monkeypatch):
    calls, _, params = _fixture(monkeypatch)
    it = iter_full_tensors(params, 0)
    next(it)
    it.close()
    assert len(dict(iter_full_tensors(params, 0))) == 2
    assert len(calls) == 2
