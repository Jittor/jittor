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


@pytest.mark.parametrize("replacement", [[0, 2, 5], [1, 4]])
@pytest.mark.parametrize("device", ["cpu", "acl"])
def test_mask_backward_uses_forward_coordinates(monkeypatch, replacement, device):
    if device == "acl":
        capability.require_accelerator("acl")
    else:
        from jittor.backends.acl.kernels.ops import getitem_op, setitem_op

        def select(name, inputs, **kwargs):
            assert name == "MaskedSelect"
            return [jt.array(inputs[0].numpy()[inputs[1].numpy()])]

        def scatter(name, inputs, **kwargs):
            assert name == "InplaceMaskedScatter"
            base, mask, source = inputs
            result = base.numpy().copy()
            result[mask.numpy()] = source.numpy()
            return [jt.array(result)]

        monkeypatch.setattr(getitem_op, "getitem_cmd", select)
        monkeypatch.setattr(setitem_op, "setitem_cmd", scatter)
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    bits = np.isin(data, [1, 3, 4])
    weights = np.array([-3., .5, 8.], dtype=np.float32)
    expected = np.zeros_like(data)
    expected[bits] = weights
    with jt.flag_scope(use_cuda=int(device == "acl")), forbid_backend_fallbacks():
        x = jt.array(data.copy()).start_grad()
        mask = jt.array(bits.copy())
        selected = GetItemACL()(x, mask)
        selected.sync()
        mask.assign(jt.array(np.isin(data, replacement)))
        dx = jt.grad((selected * jt.array(weights)).sum(), x)
        jt.sync([selected, dx], device_sync=True, weak_sync=False)
        if device == "acl":
            assert selected.location() == dx.location() == "device"
        np.testing.assert_array_equal(selected.numpy(), data[bits])
        np.testing.assert_array_equal(dx.numpy(), expected)
