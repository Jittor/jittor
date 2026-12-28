"""Admission and ordering for direct optimizer kernels with independent DLPack imports."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


def test_tensor_access_intervals():
    import jittor_utils

    probe = jittor_utils.compile_module(r"""
#pragma once
#include "runtime/tensor_access.h"

namespace jittor {
// @pyjt(check_write_ranges)
bool check_write_ranges() {
    unsigned char buf[64] = {};
    TensorAccess read(buf, 8, 4, false);
    TensorAccess nested(buf + 1, 1, 1, false);
    TensorAccess late(buf + 31, 1, 1, true);
    TensorAccess empty(buf + 1, 0, 4, true);
    TensorAccess adjacent(buf + 32, 4, 4, true);
    TensorAccess safe[] = {adjacent, nested, read, empty, read};
    TensorAccess hazard[] = {late, nested, read};
    TensorAccess repeated[] = {late, late};
    TensorAccess overflow[] = {{buf, std::numeric_limits<size_t>::max() / 2 + 1, 2, true}};
    return !has_overlapping_writes(nullptr, 0)
        && !has_overlapping_writes(safe, 5)
        && has_overlapping_writes(hazard, 3)
        && has_overlapping_writes(repeated, 2)
        && has_overlapping_writes(overflow, 1);
}
}
""", jt.compiler.cc_flags)
    assert probe.check_write_ranges()


@pytest.fixture
def device():
    for name in ("cuda", "acl"):
        if capability.check_accelerator(name, backend=jt).enabled:
            with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
                yield name
            return
    pytest.skip("requires CUDA or ACL")


def _ones(size):
    value = jt.array(np.ones(size, dtype=np.float32)).stop_grad()
    value.sync(device_sync=True, weak_sync=False)
    assert value.location() == "device"
    return value


def _import(owner, start, size):
    view = owner[start:start + size].sync()
    value = jt.from_dlpack(jt.to_dlpack(view), copy=False).stop_grad().sync()
    assert value._storage_address == owner._storage_address + start * 4
    return value


@pytest.mark.parametrize("offsets", [(0, 4), (4, 0), (0, 0), (0, 2048)])
def test_clip_reads_the_whole_batch_before_scaling_aliases(device, offsets):
    clip = getattr(jt.core, "_try_" + device + "_eager_clip_grad_norm")
    owner = _ones(4096)
    grads = [_import(owner, start, 2048) for start in offsets]
    result = clip(grads, 32., 1e-6, jt.Var)
    assert result is not None
    norm, kind = result
    assert kind == 0 and norm.item() == pytest.approx(64.)
    expected = np.ones(4096, dtype=np.float32)
    for start in offsets:
        expected[start:start + 2048] *= 32. / (64. + 1e-6)
    np.testing.assert_allclose(owner.numpy(), expected, rtol=2e-6)


@pytest.mark.parametrize("first_slot, second_slot, offset, accepted", [
    (0, 1, 4, False),  # writes to a parameter and a later moment
    (3, 0, 4, False),  # a gradient and a later write
    (1, 3, 4, False),  # a write and a later gradient
    (3, 3, 4, True),   # reads alone never conflict
    (0, 1, 32, True),  # adjacent writes
])
def test_adamw_checks_ranges_across_step_buckets(device, first_slot, second_slot, offset, accepted):
    step = getattr(jt.core, "_try_" + device + "_eager_fused_adamw")
    owner = _ones(64)
    rows = [[_ones(32) for _ in range(4)] + [count] for count in (0, 1, 2)]
    rows[1][first_slot] = _import(owner, 0, 32)
    rows[2][second_slot] = _import(owner, offset, 32)
    rows = [tuple(row) for row in rows]
    values = [value for row in rows for value in row[:4]]
    versions = [value._saved_storage_version() for value in values]
    assert bool(step(rows, .125, .5, .75, 0., 1e-6)) is accepted
    for i, (value, before) in enumerate(zip(values, versions)):
        assert value._saved_storage_version()[2] == before[2] + int(accepted and i % 4 != 3)
        expected = 1.
        if accepted and i % 4 == 0:
            t = i // 4 + 1
            expected -= .125 / (1 - .5**t) / (1 / np.sqrt(1 - .75**t) + 1e-6)
        np.testing.assert_allclose(value.numpy(), expected, rtol=2e-6)


def _graph_step(params, gradients):
    moments = [_ones(p.numel()) for p in params]
    variances = [_ones(p.numel()) for p in params]
    step = jt.array(1., dtype="float32").stop_grad()
    outputs = jt.fused_adamw(params, moments, variances, gradients, step, .5, 0., 0., 0., 1.)
    for output in outputs:
        output.sync(device_sync=True, weak_sync=False)
    assert [v._storage_address for v in outputs] == [
        v._storage_address for v in params + moments + variances
    ]
    return outputs


@pytest.mark.parametrize("offsets", [(0, 0), (0, 8), (8, 0), (0, 2048)])
def test_graph_adamw_orders_overlapping_parameters(device, offsets):
    owner = _ones(4096)
    params = [_import(owner, start, 2048) for start in offsets]
    grad = _ones(2048)
    outputs = _graph_step(params, [grad, grad])
    expected = np.ones(4096, dtype=np.float32)
    for start in offsets:
        expected[start:start + 2048] -= .25
    for start, result in zip(offsets, outputs[:2]):
        np.testing.assert_array_equal(result.numpy(), expected[start:start + 2048])
    np.testing.assert_array_equal(grad.numpy(), np.ones(2048, dtype=np.float32))


def test_graph_adamw_reads_the_preceding_parameter_update(device):
    owner = _ones(2056)
    params = [_import(owner, 0, 2048), _ones(2048)]
    gradients = [_ones(2048), _import(owner, 8, 2048)]
    first, second, _, moment, _, variance = _graph_step(params, gradients)
    expected = np.ones(2048, dtype=np.float32)
    expected[:-8] = .75
    np.testing.assert_array_equal(first.numpy(), np.full(2048, .75, dtype=np.float32))
    np.testing.assert_array_equal(moment.numpy(), expected)
    np.testing.assert_array_equal(variance.numpy(), expected**2)
    np.testing.assert_allclose(second.numpy(), 1 - .5 * expected / (expected + 1), rtol=2e-6)


def test_cuda_clip_keeps_the_duplicate_storage_guard():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")
    clip = jt.core._try_cuda_eager_clip_grad_norm
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        owner = _ones(32)
        for grad in (owner, _import(owner, 0, 16)):
            before = tuple(grad._saved_storage_version())
            assert clip([grad, grad], 1., 1e-6, jt.Var) is None
            assert tuple(grad._saved_storage_version()) == before
        np.testing.assert_array_equal(owner.numpy(), np.ones(32, dtype=np.float32))
