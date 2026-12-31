"""Eager CUDA and ACL AdamW must admit a whole batch before any write."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


_ARGS = (0.03125, 0.5, 0.75, 0.125, 1e-6)


def _values(length):
    x = np.arange(length, dtype=np.float32)
    return (x / 16 - 1, x / 64, (x + 2) / 512, (x % 7 - 3) / 8)


def _entry(length, step):
    values = tuple(jt.array(value).stop_grad() for value in _values(length))
    for value in values:
        value.sync(device_sync=True, weak_sync=False)
    return (*values, step)


def _versions(rows):
    return [tuple(t._saved_storage_version()) for row in rows for t in row[:4]]


def _device_entry():
    for name in ("cuda", "acl"):
        if capability.check_accelerator(name, backend=jt).enabled:
            return getattr(jt.core, "_try_" + name + "_eager_fused_adamw")
    pytest.skip("requires CUDA or ACL")


def test_device_entry_points_decline_cpu_storage():
    with jt.runtime.scope(use_cuda=0), jt.no_grad(), forbid_backend_fallbacks():
        rows = [_entry(8, 0)]
        before = _versions(rows)
        for op in (jt.core._try_cuda_eager_fused_adamw, jt.core._try_acl_eager_fused_adamw):
            assert not op(rows, *_ARGS)
            assert _versions(rows) == before


def test_bad_late_entries_cannot_publish_a_partial_update():
    step = _device_entry()
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        first, second = _entry(17, 0), _entry(17, 3)
        before = _versions([first, second])
        for bad in (True, -1, 2**63 - 1, 2**100, 0.0):
            assert not step([first, (*second[:4], bad)], *_ARGS)
        assert not step([first, second[:-1]], *_ARGS)
        assert not step([first, (first[0], *second[1:])], *_ARGS)
        # The earlier row reads a buffer that the later row would overwrite.
        assert not step([(*first[:3], second[1], 0), second], *_ARGS)
        assert _versions([first, second]) == before
        for row in (first, second):
            for value, initial in zip(row[:4], _values(17)):
                np.testing.assert_array_equal(value.numpy(), initial)


def test_step_buckets_match_bias_correction_and_publish_one_write():
    step = _device_entry()
    lr, beta1, beta2, decay, eps = _ARGS
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        cases = [(17, 0), (64, 4), (9, 0), (0, 3)]
        rows = [_entry(size, counter) for size, counter in cases]
        before = _versions(rows)
        assert step(rows, *_ARGS)
        for i, (old, new) in enumerate(zip(before, _versions(rows))):
            assert old[:2] == new[:2]
            assert new[2] == old[2] + int(i % 4 != 3)
        for row, (size, counter) in zip(rows, cases):
            p, m, v, g = _values(size)
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g**2
            denom = np.sqrt(v / (1 - beta2**(counter + 1))) + eps
            p = p * (1 - lr * decay) - lr * m / (1 - beta1**(counter + 1)) / denom
            for value, expected in zip(row[:4], (p, m, v, g)):
                value.sync(device_sync=True, weak_sync=False)
                if size:
                    assert value.location() == "device"
                np.testing.assert_allclose(value.numpy(), expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_cuda_host_step_admission_and_pending_gradient(dtype):
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")
    step = jt.core._try_cuda_eager_fused_adamw
    with jt.runtime.scope(use_cuda=0), jt.no_grad():
        counter = jt.array(3., dtype=dtype).stop_grad()
        counter.sync(device_sync=True, weak_sync=False)
        assert str(counter.dtype) == dtype
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        first, second = _entry(17, 0), _entry(17, 3)
        a = (*first[:4], (0, counter))
        b = (*second[:4], (3, counter))
        before = _versions([first, second])
        previous = tuple(counter._saved_storage_version())
        assert not step([a, b], *_ARGS, True, True)
        assert not step([first, (*second[:4], (True, counter))], *_ARGS, True, True)
        assert _versions([first, second]) == before
        assert tuple(counter._saved_storage_version()) == previous
        # A pending gradient in a late row must be submitted before storage
        # checks, without publishing the first parameter or host counter twice.
        pending = second[3] * 2.
        assert step([first, (*second[:3], pending, (3, counter))], *_ARGS, True, True)
        assert counter._saved_storage_version()[2] == previous[2] + 1
        assert counter.item() == 4.
        for i, (old, new) in enumerate(zip(before, _versions([first, second]))):
            assert new[2] == old[2] + int(i % 4 != 3)
        p, m, v, g = _values(17)
        lr, beta1, beta2, decay, eps = _ARGS
        g *= 2.
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        denom = np.sqrt(v / (1 - beta2**4)) + eps
        p = p * (1 - lr * decay) - lr * m / (1 - beta1**4) / denom
        for value, expected in zip(second[:3], (p, m, v)):
            np.testing.assert_allclose(value.numpy(), expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("slot", [0, 1, 2, "counter"])
def test_eager_adamw_rejects_inference_before_launch(slot):
    step = _device_entry()
    if slot == "counter" and not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("only CUDA accepts host step counters")
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        first, last = _entry(17, 0), list(_entry(17, 3))
        previous = jt.core._is_inference_mode_enabled()
        try:
            jt.core._set_inference_mode_enabled(True)
            if slot == "counter":
                with jt.runtime.scope(use_cuda=0):
                    target = jt.array(3., dtype="float32").stop_grad().sync()
                last[4] = (3, target)
            else:
                target = last[slot] = _entry(17, 3)[slot]
        finally:
            jt.core._set_inference_mode_enabled(previous)
        assert target._is_inference()
        rows = [first, tuple(last)]
        before = _versions(rows)
        version = tuple(target._saved_storage_version())
        with pytest.raises(RuntimeError, match="Inplace update to inference tensor"):
            step(rows, *_ARGS)
        assert _versions(rows) == before
        assert tuple(target._saved_storage_version()) == version
        if slot == "counter":
            assert target.item() == 3.
        for row in rows:
            for value, initial in zip(row[:4], _values(17)):
                np.testing.assert_array_equal(value.numpy(), initial)
