"""Explicit checkpoint placement must not enable a global accelerator mode."""
import io
import warnings

import numpy as np
import pytest
import torch
import jittor as jt

from _helpers import capability
from jittor.compat.torch.serialization import portable
from jittor._runtime.fallback import forbid_backend_fallbacks


class _Wrapper(torch.Tensor):
    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        return NotImplemented


def _checkpoint():
    base = torch.tensor(np.arange(8, dtype=np.float32), device="cpu")
    param = torch.nn.Parameter(base[1:5])
    stream = io.BytesIO()
    torch.save({"base": base, "alias": base, "tail": base[2:], "weight": param}, stream)
    stream.seek(0)
    return stream


@pytest.mark.parametrize("destination", ["cuda", "gpu", "npu", {"cpu": "cuda:0"}])
def test_unavailable_target_rejects_before_enabling_accelerator(destination, monkeypatch):
    from jittor.compat.torch import frontend

    monkeypatch.setattr(frontend, "_backend_accel_info", lambda core: (frozenset(), "cuda", {}))
    with jt.runtime.scope(use_cuda=0), warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        stream = _checkpoint()
        wrapped = torch.Tensor._make_wrapper_subclass(
            _Wrapper, (2,), dtype=torch.float32, device="cpu", requires_grad=False)
        for load in (lambda: torch.load(stream, map_location=destination),
                     lambda: portable._apply_map_location(wrapped, destination)):
            with pytest.raises(RuntimeError, match="map_location") as error:
                load()
            assert "available" in str(error.value.__cause__)
            assert not jt.runtime.use_cuda


def test_invalid_ordinal_names_requested_location_without_changing_mode(monkeypatch):
    from jittor.compat.torch import frontend

    monkeypatch.setattr(frontend, "_backend_accel_info",
                        lambda core: (frozenset(["cuda"]), "cuda", {"cuda": 2}))
    with jt.runtime.scope(use_cuda=0):
        with pytest.raises(RuntimeError, match="map_location=.*cuda:2.*visible device count is 2"):
            torch.load(_checkpoint(), map_location="cuda:2")
        assert not jt.runtime.use_cuda


@pytest.mark.parametrize("destination", ["cuda", "gpu", {"cpu": "cuda:0"}])
def test_explicit_accelerator_placement_preserves_mode_and_views(destination):
    if not capability.any_accelerator_enabled(backend=jt):
        pytest.skip("a real accelerator must be enabled for this test")
    with jt.runtime.scope(use_cuda=0), forbid_backend_fallbacks():
        bundle = torch.load(_checkpoint(), map_location=destination)
        assert not jt.runtime.use_cuda
        assert isinstance(bundle["weight"], torch.nn.Parameter)
        assert bundle["weight"].requires_grad
        for tensor in bundle.values():
            tensor.sync(device_sync=True, weak_sync=False)
            assert tensor.location() == "device"
        base = bundle["base"]
        assert base.data_ptr() == bundle["alias"].data_ptr()
        assert bundle["tail"].data_ptr() == base.data_ptr() + 8
        assert bundle["tail"].storage_offset() == 2
        np.testing.assert_array_equal(bundle["tail"].detach().cpu().numpy(), np.arange(2, 8))
        np.testing.assert_array_equal(bundle["weight"].detach().cpu().numpy(), np.arange(1, 5))
        assert not jt.runtime.use_cuda
