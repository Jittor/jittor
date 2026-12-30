"""Native ACL RNG replay through the NPU facade and checkpoint byte contract.

CPU ByteTensors below are opaque checkpoint metadata. Every random draw is
performed on the selected real NPU; no host random computation is required.
"""
import os
import random

import numpy as np
import pytest
import torch
import jittor as jt

from jittor._runtime.fallback import forbid_backend_fallbacks


pytestmark = pytest.mark.skipif(
    os.environ.get("JITTOR_TEST_DEVICES") != "npu",
    reason="requires a selected real ACL device")


@pytest.fixture(autouse=True)
def acl_rng_scope():
    assert jt.compiler.has_acl and jt.flags.use_cuda
    assert torch.npu.is_available()
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_acl=1, use_cuda=1), forbid_backend_fallbacks():
        original = torch.npu.get_rng_state_all()
        try:
            yield
        finally:
            torch.npu.set_rng_state_all(original)
    assert jt.core.backend_fallback_count() == before


def state_bytes(state):
    assert state.device.type == "cpu"
    assert state.dtype == torch.uint8
    assert state.ndim == 1
    raw = state.numpy().tobytes()
    assert raw
    return raw


def draw():
    value = torch.rand((16,), dtype=torch.float32, device="npu")
    torch.npu.synchronize()
    assert value.device.type == "npu" and value.location() == "device"
    return value.detach().cpu().numpy().copy()


def test_npu_random_module_replays_parent_state():
    from torch.npu import random as rng

    rng.manual_seed(1729)
    saved = torch.npu.get_rng_state()
    expected = draw()
    rng.set_rng_state(saved)
    np.testing.assert_array_equal(draw(), expected)
    states = rng.get_rng_state_all()
    rng.manual_seed_all(8719)
    torch.npu.set_rng_state_all(states)
    assert state_bytes(rng.get_rng_state()) == state_bytes(states[torch.npu.current_device()])


def test_current_device_snapshot_replays_and_shares_native_owner():
    torch.npu.manual_seed(20261125)
    saved = torch.npu.get_rng_state()
    raw = state_bytes(saved)
    np.testing.assert_array_equal(saved.numpy(), np.frombuffer(raw, dtype=np.uint8))
    expected = draw()
    assert state_bytes(torch.npu.get_rng_state()) != raw
    torch.npu.set_rng_state(saved)
    np.testing.assert_array_equal(draw(), expected)
    index = torch.npu.current_device()
    assert state_bytes(torch.cuda.get_rng_state(index)) == state_bytes(torch.npu.get_rng_state())
    assert state_bytes(torch.npu.get_rng_state()) == jt.core.rng_state("acl", index).encode("ascii")


def test_device_arguments_select_the_same_snapshot_and_replay():
    index = torch.npu.current_device()
    saved = torch.npu.get_rng_state(index)
    for argument in (None, index, "npu", "npu:%d" % index,
                     torch.device("npu"), torch.device("npu", index)):
        assert state_bytes(torch.npu.get_rng_state(argument)) == state_bytes(saved)
    expected = draw()
    torch.npu.set_rng_state(saved, "npu:%d" % index)
    np.testing.assert_array_equal(draw(), expected)
    assert torch.npu.current_device() == index


def test_all_device_snapshots_replay_current_device():
    torch.npu.manual_seed_all(1729)
    saved = torch.npu.get_rng_state_all()
    assert len(saved) == torch.npu.device_count()
    raw = [state_bytes(state) for state in saved]
    assert raw == [payload.encode("ascii") for payload in jt.core.rng_states("acl")]
    expected = draw()
    torch.npu.set_rng_state_all(saved)
    np.testing.assert_array_equal(draw(), expected)


def test_all_device_restore_rejects_invalid_payload_atomically():
    torch.npu.manual_seed_all(23)
    proposed = torch.npu.get_rng_state_all()
    torch.npu.manual_seed_all(47)
    before = [state_bytes(state) for state in torch.npu.get_rng_state_all()]
    # A valid ASCII native CPU snapshot reaches the native parser and is
    # rejected for backend identity, after all preceding payloads were parsed.
    proposed[-1] = torch.get_rng_state()
    with pytest.raises((ValueError, RuntimeError)):
        torch.npu.set_rng_state_all(proposed)
    assert [state_bytes(state) for state in torch.npu.get_rng_state_all()] == before
    with pytest.raises((ValueError, RuntimeError)):
        torch.npu.set_rng_state_all([])
    assert [state_bytes(state) for state in torch.npu.get_rng_state_all()] == before


def test_single_device_restore_rejects_foreign_state_without_mutation():
    saved = state_bytes(torch.npu.get_rng_state())
    with pytest.raises((ValueError, RuntimeError)):
        torch.npu.set_rng_state(torch.get_rng_state())
    assert state_bytes(torch.npu.get_rng_state()) == saved
    with pytest.raises(TypeError, match="ByteTensor"):
        torch.npu.set_rng_state(torch.tensor([1], dtype=torch.int64, device="cpu"))
    assert state_bytes(torch.npu.get_rng_state()) == saved


@pytest.mark.parametrize("invalid", [True, -1, "cpu", "cuda:0"])
def test_device_guard_rejects_wrong_device_before_mutation(invalid):
    state = torch.npu.get_rng_state()
    before = state_bytes(state)
    with pytest.raises((TypeError, ValueError)):
        torch.npu.get_rng_state(invalid)
    with pytest.raises((TypeError, ValueError)):
        torch.npu.set_rng_state(state, invalid)
    assert state_bytes(torch.npu.get_rng_state()) == before


def test_checkpoint_metadata_roundtrip_restores_rng_bytes(tmp_path):
    # Mirrors the original BaseCheckpointManager metadata contract without
    # adding a verl dependency to the core test suite. Original-manager calls
    # are covered by the downstream real-NPU acceptance probe.
    host_before = torch.get_rng_state()
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    checkpoint = {"cpu": host_before, "npu": torch.npu.get_rng_state(),
                  "random": python_before, "numpy": numpy_before}
    path = tmp_path / "rng-state.pt"
    torch.save(checkpoint, path)
    restored = torch.load(path, weights_only=False)
    assert state_bytes(restored["cpu"]) == state_bytes(host_before)
    assert state_bytes(restored["npu"]) == state_bytes(checkpoint["npu"])
    expected = draw()
    try:
        # Seed changes alter control metadata without CPU random draws.
        jt.core.rng_manual_seed("cpu", 999, 0)
        random.seed(999)
        np.random.seed(999)
        torch.npu.manual_seed(999)
        torch.set_rng_state(restored["cpu"])
        random.setstate(restored["random"])
        np.random.set_state(restored["numpy"])
        torch.npu.set_rng_state(restored["npu"])
        assert state_bytes(torch.get_rng_state()) == state_bytes(host_before)
        assert random.getstate() == python_before
        after = np.random.get_state()
        assert after[0] == numpy_before[0] and after[2:] == numpy_before[2:]
        np.testing.assert_array_equal(after[1], numpy_before[1])
        np.testing.assert_array_equal(draw(), expected)
    finally:
        torch.set_rng_state(host_before)
        random.setstate(python_before)
        np.random.set_state(numpy_before)
