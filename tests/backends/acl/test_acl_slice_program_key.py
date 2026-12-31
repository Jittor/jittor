"""An ACL slice program can be reused only for the active backward kernel."""
from collections import OrderedDict

import jittor as jt
import numpy as np
import pytest

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops import getitem_op as index


@pytest.mark.parametrize("first_pad", [True, False])
def test_slice_program_follows_capability_in_both_directions(monkeypatch, first_pad):
    # Test program construction without submitting an ACL kernel on the host.
    calls = []

    def record(program, inputs, dtypes, shapes):
        calls.append((program, len(inputs), shapes))
        return [program]

    monkeypatch.setattr(index, "_SLICE_PROGRAMS", {})
    monkeypatch.setattr(index, "_slice_zero_cache", OrderedDict())
    monkeypatch.setattr(index, "acl_emit", record)
    enabled = set()
    monkeypatch.setattr(index, "kernel_available", enabled.__contains__)
    x = jt.zeros((2, 3, 8), dtype="float32").start_grad()
    for pad in (first_pad, not first_pad, first_pad):
        enabled.clear()
        if pad:
            enabled.add("ConstantPadNd")
        index.basic_slice_acl(x, (..., slice(2, 6)))
        assert calls[-1][1] == (1 if pad else 3)
        assert list(calls[-1][2][0]) == [2, 3, 4]
    assert calls[0][0] is calls[2][0]
    assert calls[0][0] is not calls[1][0]
    assert len(index._SLICE_PROGRAMS) == 2


def test_generated_slice_fills_follow_the_explicit_input(monkeypatch):
    from _helpers import capability as devices
    from _helpers.devices import explicit_tensor_placement
    if not devices.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")

    cache = OrderedDict()
    monkeypatch.setattr(index, "_slice_zero_cache", cache)
    monkeypatch.setattr(index, "kernel_available", lambda name: False)
    # Check the operands before CodeOp can retarget pending constants.
    monkeypatch.setattr(index, "acl_emit", lambda program, inputs, *rest: [inputs])
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        with explicit_tensor_placement(2, jt.current_device()):  # ACL
            x = jt.zeros((2, 3, 7), "float32").start_grad()
            x.sync()
        with explicit_tensor_placement(0):  # CPU-default frontend
            operands = index.basic_slice_acl(x, (..., slice(1, 4)))
        assert len(operands) == 3
        for fill in operands[1:]:
            fill.sync()
            assert fill.location() == "device" and fill.device_id == x.device_id
            assert fill.placement_backend == x.placement_backend
        assert len(cache) == 2


def test_cached_general_slice_cannot_grant_unavailable_kernel(monkeypatch):
    enabled = {"StridedSliceAssignV2"}
    monkeypatch.setattr(index, "_SLICE_PROGRAMS", {})
    monkeypatch.setattr(index, "kernel_available", enabled.__contains__)
    monkeypatch.setattr(index, "acl_emit", lambda program, *args: [program])
    x = jt.zeros((2, 3, 8), dtype="float32").start_grad()
    slices = (slice(None), slice(1, 3), slice(2, 6))
    general = index.basic_slice_acl(x, slices)
    assert general is not None
    enabled.clear()
    assert index.basic_slice_acl(x, slices) is None
    enabled.add("ConstantPadNd")
    padded = index.basic_slice_acl(x, slices)
    assert padded is not None and padded is not general


@pytest.mark.parametrize("force_concat", [False, True], ids=["default", "force_concat"])
def test_acl_generated_slice_gradients(monkeypatch, force_concat):
    capability.require_accelerator("acl")
    from jittor.backends.acl.kernels._soc import supports_bfloat16

    # Exercise generated programs independently of writable public views.
    available = index.kernel_available
    if force_concat:
        monkeypatch.setattr(index, "kernel_available",
                            lambda name: name != "ConstantPadNd" and available(name))
    monkeypatch.setattr(index, "_SLICE_PROGRAMS", {})
    monkeypatch.setattr(index, "_slice_zero_cache", OrderedDict())
    # Derive the expectation independently of the patched selector. A cold
    # default run may use ConstantPadNd and never instantiate Concat.
    kernel = "ConstantPadNd" if not force_concat and available("ConstantPadNd") else "Concat"
    shape = (2, 3, 8)
    slices = (slice(0, 3), slice(2, 6), slice(5, 8), slice(0, 3))
    dtypes = ("float16", "bfloat16", "float32") if supports_bfloat16() else ("float16", "float32")
    keys = set()
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        for dtype in dtypes:
            for offset, part in enumerate(slices):
                x = jt.zeros(shape, dtype=dtype).start_grad()
                selected = index.basic_slice_acl(x, (..., part))
                width = part.stop - part.start
                weights = np.arange(6 * width, dtype=np.float32).reshape(2, 3, width) + offset + 1
                w = jt.array(weights)
                if dtype != "float32":
                    w = w.cast(dtype)
                gradient = jt.grad((selected * w).sum(), x)
                gradient.sync()
                assert gradient.location() == "device"
                expected = np.zeros(shape, dtype=np.float32)
                expected[..., part] = weights
                np.testing.assert_array_equal(gradient.float().numpy(), expected)
                keys.add((dtype, shape, (0, 0, part.start), (2, 3, part.stop), kernel))

    assert set(index._SLICE_PROGRAMS) == keys
    if kernel == "Concat":
        cached = {(key[1], key[2]) for key in index._slice_zero_cache}
        for dtype in dtypes:
            assert ((2, 3, 2), dtype) in cached
            assert ((2, 3, 5), dtype) in cached
