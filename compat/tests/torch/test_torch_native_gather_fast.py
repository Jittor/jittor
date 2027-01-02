"""The Torch gather delegate's native shortcut respects its frontend owner."""
import numpy as np
import pytest
import torch
import jittor as jt
from jittor.compat.torch import native_api
from jittor._runtime.dispatch import override_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize('device', ['cpu', 'cuda'] if jt.compiler.has_rocm and torch.cuda.is_available() else ['cpu'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16, torch.int64])
def test_public_gather_preserves_values_and_frontend(device, dtype):
    data = np.arange(30, dtype=np.float32).reshape(5,6) / 2
    if dtype == torch.int64:
        data = (np.arange(30, dtype=np.int64) + (1 << 52)).reshape(5,6)
    raw = np.array([[2, 1, 2], [0, 5, 1], [3, 2, 4], [1, 4, 0], [2, 0, 5]], dtype=np.int64)
    with forbid_backend_fallbacks():
        x = torch.tensor(data, dtype=dtype, device=device)
        ids = torch.tensor(raw, device=device)
        if device == 'cuda' and jt.compiler.has_rocm:
            # The native shortcut yields to registered providers, even when
            # their shape predicate declines this small gather.
            assert jt.core._jt_gather(x, -1, ids, torch.Tensor) is NotImplemented
            with override_kernel('tensor.gather', 'rocm', None):
                direct = jt.core._jt_gather(x, -1, ids, torch.Tensor)
        else:
            direct = jt.core._jt_gather(x, -1, ids, torch.Tensor)
        assert direct is not NotImplemented and type(direct) is torch.Tensor
        expected = np.take_along_axis(data, raw, axis=1)
        for result in (direct, torch.gather(x, -1, ids), torch.gather(x, dim=1, index=ids), x.gather(1, ids)):
            assert result.dtype == dtype and result.device.type == device
            if device == 'cuda':
                result.sync(True); assert result.location() == 'device'
            actual = result.float().cpu().numpy() if dtype == torch.bfloat16 else result.cpu().numpy()
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('device', ['cpu', 'cuda'] if jt.compiler.has_rocm and torch.cuda.is_available() else ['cpu'])
def test_public_gather_gradient_and_strided_index(device):
    data = np.arange(24, dtype=np.float32).reshape(6,4).T
    raw = np.array([[1, 1, 2], [2, 0, 4], [0, 4, 4], [5, 3, 1]], dtype=np.int64)
    with forbid_backend_fallbacks():
        base = torch.tensor(np.ascontiguousarray(data.T), device=device, requires_grad=True)
        x = base.transpose(0,1)
        ids = torch.tensor(np.repeat(raw, 2, axis=1), device=device)[:, ::2]
        y = torch.gather(x, 1, ids)
        np.testing.assert_array_equal(y.detach().cpu().numpy(), np.take_along_axis(data, raw, axis=1))
        y.sum().backward()
        ref = np.zeros_like(data)
        np.add.at(ref, (np.arange(4)[:, None], raw), 1)
        np.testing.assert_array_equal(base.grad.cpu().numpy(), ref.T)


def test_torch_gather_context_and_subclass(monkeypatch):
    x = torch.tensor([[1., 2.], [3., 4.]])
    ids = torch.tensor([[1, 0], [0, 1]])
    expected = np.array([[2., 1.], [3., 4.]])
    with torch.device('cpu'):
        assert not native_api._ordinary_gather_context()
        np.testing.assert_array_equal(torch.gather(x, 1, ids).numpy(), expected)
    observed = []
    original = native_api.tensor_frontend
    def scope(*args, **kwargs):
        observed.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(native_api, 'tensor_frontend', scope)
    assert not native_api._ordinary_gather_context()
    np.testing.assert_array_equal(torch.gather(x, 1, ids).numpy(), expected)
    assert observed
    class Wrapped(torch.Tensor):
        pass
    wrapped = torch.Tensor._make_subclass(Wrapped, x, False)
    assert jt.core._jt_gather(wrapped, 1, ids, torch.Tensor) is NotImplemented
    np.testing.assert_array_equal(torch.gather(wrapped, 1, ids).numpy(), expected)


def test_torch_public_gather_custom_provider():
    x = torch.tensor([[1., 2.], [3., 4.]])
    ids = torch.tensor([[0], [1]])
    sentinel = x + 9
    seen = []
    def provider(data, dim, index):
        seen.append((data is x, dim, index is ids))
        return sentinel
    with override_kernel('tensor.gather', 'cpu', provider):
        assert jt.core._jt_gather(x, 1, ids, torch.Tensor) is NotImplemented
        assert torch.gather(x, -1, ids) is sentinel
        assert seen == [(True,1,True)]


@pytest.mark.parametrize('device', ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu'])
def test_parameter_gather_and_dispatch_guards(device, monkeypatch):
    import jittor._runtime.dispatch as disp_mod
    param = torch.nn.Parameter(torch.tensor([[10., 20., 30.], [40., 50., 60.]], device=device))
    ids = torch.tensor([[2, 0], [1, 2]], device=device)
    param.sync()
    ids.sync()
    expected = np.array([[30., 10.], [50., 60.]], dtype=np.float32)

    if not (device == 'cuda' and (jt.compiler.has_rocm or getattr(jt.compiler, 'has_acl', False))):
        direct = jt.core._jt_gather(param, 1, ids, torch.Tensor)
        assert direct is not NotImplemented and type(direct) is torch.Tensor
        assert direct.requires_grad
        np.testing.assert_array_equal(direct.detach().cpu().numpy(), expected)
        direct.sum().backward()
        np.testing.assert_array_equal(param.grad.cpu().numpy(), np.array([[1., 0., 1.], [0., 1., 1.]], dtype=np.float32))
        param.grad = None

    y = param.gather(1, ids)
    assert type(y) is torch.Tensor and y.requires_grad
    np.testing.assert_array_equal(y.detach().cpu().numpy(), expected)

    if device == 'cuda' and not (jt.compiler.has_rocm or getattr(jt.compiler, 'has_acl', False)):
        orig_cands = disp_mod._candidates
        monkeypatch.setattr(disp_mod, '_candidates', lambda op, backend: orig_cands(op, backend))
        assert jt.core._jt_gather(param, 1, ids, torch.Tensor) is NotImplemented
        np.testing.assert_array_equal(torch.gather(param, 1, ids).detach().cpu().numpy(), expected)
