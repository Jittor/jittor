"""A masked read must scatter each upstream derivative back to its source."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops.getitem_op import GetItemACL


def test_empty_mask_backward_skips_the_scatter():
    op = GetItemACL()
    op.type_ = "mask"
    op.mask = jt.zeros((3, 4), dtype="bool")
    dx, dm = op.grad(jt.empty((0,), dtype="float16"))
    assert dm is None
    assert str(dx.dtype) == "float16"
    np.testing.assert_array_equal(dx.numpy(), np.zeros((3, 4), dtype="float16"))


@pytest.mark.parametrize("mode", ["sparse", "full", "empty"])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_mask_gradient_preserves_nonuniform_weights(mode, dtype):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL hardware")
    data = np.arange(12, dtype=dtype).reshape(3, 4)
    mask = {"full": data >= 0, "empty": data < 0, "sparse": data % 3 != 1}[mode]
    weights = np.arange(1, 1 + mask.sum(), dtype=dtype)
    expected = np.zeros_like(data)
    expected[mask] = weights
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(data).start_grad()
        selected = x[jt.array(mask)]
        loss = (selected * jt.array(weights)).sum() if weights.size else selected.sum()
        dx = jt.grad(loss, x)
        jt.sync([selected, dx, x], device_sync=True, weak_sync=False)
        for var, wanted in zip((selected, dx, x), (data[mask], expected, data)):
            if var.numel():
                assert var.location() == "device"
            assert var.dtype == x.dtype
            np.testing.assert_array_equal(var.numpy(), wanted)
