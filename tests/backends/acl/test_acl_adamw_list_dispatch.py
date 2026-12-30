"""The AscendC and ACLNN AdamW list paths must consume the same live metadata."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops.adamw_op import fused_adamw_acl


@pytest.mark.parametrize("offset", [0, 1], ids=["aligned", "misaligned"])
@pytest.mark.parametrize("skip", [False, True], ids=["update", "skip"])
def test_live_adamw_list_after_dispatch(offset, skip):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL")
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        def filled(size, value):
            return jt.array(np.full(size, value, dtype=np.float32)).stop_grad().sync()

        # A single misaligned buffer disqualifies the entire AscendC batch.
        # DLPack supplies a contiguous zero-offset import in either case.
        owner = filled(66, 1.)
        view = owner[offset:offset + 64].sync()
        imported = jt.from_dlpack(jt.to_dlpack(view), copy=False).stop_grad().sync()
        assert imported._storage_address == owner._storage_address + 4 * offset
        assert imported._storage_address % 32 == 4 * offset
        parameters = [filled(64, 1.), imported]
        moments = [filled(64, 0.) for _ in parameters]
        variances = [filled(64, 0.) for _ in parameters]
        gradients = [filled(64, x) for x in (.25, -.5)]
        header = jt.array([1., .125, float(skip), .5, .75, .25, 1e-6], dtype="float32")
        # Deliberately different defaults. All five values come from the header.
        result = fused_adamw_acl(parameters, moments, variances, gradients, header,
                                 0., .9, .999, 0., 1e-8)
        jt.sync_all(True)
        assert all(len(group) == 2 for group in result)
        for (p, m, v), g in zip(zip(*result), (.25, -.5)):
            expected = 1. if skip else 1. - .125 * (.25 + g / (abs(g) + 1e-6))
            for value, ref in ((p, expected), (m, 0. if skip else .5 * g),
                               (v, 0. if skip else .25 * g * g)):
                assert value.location() == "device"
                np.testing.assert_allclose(value.numpy(), ref, rtol=1e-5, atol=1e-6)
        assert owner.numpy()[-1] == 1.


@pytest.mark.parametrize("offset", [0, 1], ids=["aligned", "misaligned"])
@pytest.mark.parametrize("slot", ["moment", "variance", "gradient", "step"])
def test_intra_row_overlap_rejected_before_any_graph_write(offset, slot):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL")
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        def ones():
            return jt.array(np.ones(64, dtype=np.float32)).stop_grad().sync()

        owner = jt.array(np.ones(80, dtype=np.float32)).stop_grad().sync()

        def imported(start, size):
            view = owner[start:start + size].sync()
            tensor = jt.from_dlpack(jt.to_dlpack(view), copy=False).stop_grad().sync()
            assert tensor._storage_address == owner._storage_address + 4 * start
            return tensor

        params = [ones(), imported(offset, 64)]
        assert params[1]._storage_address % 32 == 4 * offset
        states = {key: [ones(), ones()] for key in ("moment", "variance", "gradient")}
        if slot == "step":
            header = imported(8, 2)
        else:
            states[slot][1] = imported(8, 64)
            header = jt.array([1., .125], dtype="float32").stop_grad().sync()

        with pytest.raises((RuntimeError, ValueError), match="overlapping storage within fused_adamw update"):
            result = fused_adamw_acl(params, states["moment"], states["variance"],
                                     states["gradient"], header, .125, .5, .75, .25, 1e-6)
            result[0][0].sync(device_sync=True, weak_sync=False)
        for tensor in [owner, *params, *states["moment"], *states["variance"]]:
            np.testing.assert_array_equal(tensor.numpy(), np.ones(tensor.numel()))


@pytest.mark.parametrize("offset", [0, 1], ids=["aligned", "misaligned"])
def test_invalid_live_step_preserves_graph_buffers(offset):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL")
    with jt.runtime.scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        for step in [np.nan, np.inf, -np.inf, 2.**31, -2.**32]:
            owner = jt.array(np.ones(65, dtype=np.float32)).stop_grad().sync()
            view = owner[offset:offset + 64].sync()
            p = jt.from_dlpack(jt.to_dlpack(view), copy=False).stop_grad().sync()
            m, v, g = [jt.array(np.full(64, x, dtype=np.float32)).stop_grad().sync()
                       for x in (.25, .125, -.5)]
            header = jt.array([step, .125], dtype="float32").stop_grad().sync()
            result = fused_adamw_acl([p], [m], [v], [g], header, .125, .5, .75, .25, 1e-6)
            for group, expected in zip(result, (1., .25, .125)):
                np.testing.assert_array_equal(group[0].numpy(), np.full(64, expected))
            np.testing.assert_array_equal(owner.numpy(), np.ones(65))
