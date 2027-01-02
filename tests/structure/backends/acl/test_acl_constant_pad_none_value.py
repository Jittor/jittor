"""Verify ACL constant padding defaults value=None to 0.0 (PyTorch F.pad semantics)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

import jittor as jt
from jittor.nn.functional import padding as pad_mod


ROOT = Path(__file__).resolve().parents[4]


def _import_acl_tensor(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import backends.acl.kernels.tensor as acl_tensor
    return acl_tensor


def test_constant_pad_acl_defaults_none_to_zero_on_native_and_concat_paths(monkeypatch):
    acl_tensor = _import_acl_tensor(monkeypatch)
    recorded = []
    monkeypatch.setattr(acl_tensor, "kernel_available", lambda name: name == "ConstantPadNd")
    monkeypatch.setattr(
        acl_tensor,
        "ConstantPadNdACL",
        lambda: (lambda x, amounts, fill: recorded.append((list(amounts), fill)) or "native_pad_result"),
    )

    x = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    out = acl_tensor.constant_pad_acl(x, [1, 2], None)
    assert out == "native_pad_result"
    assert recorded == [([1, 2], 0.0)]
    assert isinstance(recorded[0][1], float)

    # Fallback concat path (when ConstantPadNd is unavailable) also fills with 0.0.
    monkeypatch.setattr(acl_tensor, "kernel_available", lambda name: False)
    monkeypatch.setattr(acl_tensor, "concat", lambda parts, axis=0: jt.concat(parts, dim=axis))
    out_fb = acl_tensor.constant_pad_acl(x, [1, 2], None)
    np.testing.assert_allclose(
        out_fb.numpy(),
        np.array([0.0, 1.0, 2.0, 3.0, 0.0, 0.0], dtype=np.float32),
    )


def test_functional_pad_and_concat_pad_accept_value_none_with_acl_hook(monkeypatch):
    acl_tensor = _import_acl_tensor(monkeypatch)
    recorded = []
    monkeypatch.setattr(acl_tensor, "kernel_available", lambda name: name == "ConstantPadNd")
    monkeypatch.setattr(
        acl_tensor,
        "ConstantPadNdACL",
        lambda: (lambda x, amounts, fill: recorded.append((list(amounts), fill)) or "native_pad_result"),
    )
    monkeypatch.setattr(pad_mod, "_backend_hooks", SimpleNamespace(acl_constant_pad=acl_tensor.constant_pad_acl))

    x = jt.array(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    out = pad_mod.pad(x, (1, 1), mode="constant", value=None)
    assert out == "native_pad_result"
    assert recorded == [([1, 1], 0.0)]

    # Negative + positive padding bypasses constant_pad_acl and hits _concat_pad on ACL.
    out_crop_pad = pad_mod._concat_pad(x, [0, -1], [0, 2], "constant", None)
    np.testing.assert_allclose(
        out_crop_pad.numpy(),
        np.array([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float32),
    )
