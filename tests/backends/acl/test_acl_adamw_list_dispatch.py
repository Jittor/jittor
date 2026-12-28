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
