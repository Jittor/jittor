"""FP32 pooling and last-dimension statistics on real CUDA tensors."""
import numpy as np
import pytest

import jittor as jt

if __name__ != "__main__":
    from _helpers import capability
    from _helpers.child_process import run_python_child

    pytestmark = pytest.mark.skipif(
        not capability.check_accelerator("cuda", backend=jt).enabled,
        reason="requires CUDA",
    )


# Cover both reduction layouts, the serial cutoff and an offset for which
# the plane stride alone would incorrectly suggest a float4 load.
_GLOBAL = [
    (1, 1, 1, 1), (2, 8, 3, 5), (1, 64, 7, 7), (8, 64, 13, 15),
    (8, 64, 14, 14), (1, 16, 28, 28), (32, 64, 56, 56),
    (1, 16, 112, 112), (32, 256, 7, 7), (1, 128, 4, 8),
]


def _pool_cases():
    for shape in _GLOBAL:
        yield shape, False, None
    yield (8, 64, 14, 14), True, None
    yield (1, 16, 28, 28), True, None
    for h, w, offset in [(8, 10, False), (8, 10, True), (7, 9, False),
                         (7, 10, False), (8, 9, False)]:
        for ceil in (False, True):
            for count_pad in (False, True):
                yield (2, 3, h, w), offset, (ceil, count_pad)


def _pool_reference(a, options):
    h, w = a.shape[-2:]
    if options is None:
        return a.mean((-2, -1), dtype=np.float64, keepdims=True), 1.0 / (h * w)
    ceil, _ = options
    shape = a.shape[:2] + ((h + ceil) // 2, (w + ceil) // 2)
    out = np.empty(shape, dtype=np.float32)
    grad = np.zeros_like(a)
    for i, j in np.ndindex(shape[-2:]):
        region = (..., slice(i * 2, i * 2 + 2), slice(j * 2, j * 2 + 2))
        window = a[region]
        size = np.prod(window.shape[-2:])
        # Match the generic kernel's sequential FP32 rounding before division.
        total = np.zeros(a.shape[:2], np.float32)
        for u, v in np.ndindex(window.shape[-2:]):
            total += window[..., u, v]
        out[..., i, j] = total / np.float32(size)
        grad[region] = 1.0 / size
        np.testing.assert_allclose(out[..., i, j], window.mean((-2, -1), dtype=np.float64),
                                   atol=1e-6, rtol=0)
    return out, grad


def _pool(api, x, options):
    if options is None:
        return api.adaptive_avg_pool2d(x, (1, 1))
    ceil, count_pad = options
    return api.avg_pool2d(x, 2, stride=2, ceil_mode=ceil, count_include_pad=count_pad)


def _check_pool(y, ref, options):
    if options is None:
        np.testing.assert_allclose(y, ref, atol=1e-6, rtol=0)
    else:
        np.testing.assert_array_equal(y.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("shape,offset,options", list(_pool_cases()))
def test_native_pool(shape, offset, options):
    a = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)
    ref, grad = _pool_reference(a, options)
    with jt.flag_scope(use_cuda=1):
        x = jt.array(np.r_[np.float32(0), a.ravel()])[1:].reshape(shape) if offset else jt.array(a)
        x.start_grad()
        y = _pool(jt.nn, x, options)
        actual = y.numpy()
        _check_pool(actual, ref, options)
        np.testing.assert_allclose(jt.grad(y.sum(), x).numpy(), grad, atol=1e-6, rtol=0)
        with jt.no_grad():
            np.testing.assert_array_equal(_pool(jt.nn, x, options).numpy(), actual)


def _cuda_tensor(torch, a, offset):
    if not offset:
        return torch.tensor(a, device="cuda")
    base = torch.tensor(np.r_[np.float32(0), a.ravel()], device="cuda")
    x = base[1:].reshape(a.shape)
    assert x.data_ptr() % 16 == 4
    return x


def _torch_pool(torch, functional):
    for shape, offset, options in _pool_cases():
        a = np.random.default_rng(42).standard_normal(shape, dtype=np.float32)
        ref, grad = _pool_reference(a, options)
        x = _cuda_tensor(torch, a, offset).detach().requires_grad_(True)
        y = _pool(functional, x, options)
        assert y.is_cuda and y.requires_grad
        actual = y.detach().cpu().numpy()
        _check_pool(actual, ref, options)
        y.sum().backward()
        np.testing.assert_allclose(x.grad.cpu().numpy(), grad, atol=1e-6, rtol=0)
        with torch.no_grad():
            for api in (functional, jt.nn):
                z = _pool(api, x, options)
                assert z.is_cuda and not z.requires_grad
                np.testing.assert_array_equal(z.cpu().numpy(), actual)


def _torch_statistics(torch):
    rng = np.random.default_rng(33)
    for rows, width, offset in [
        (1, 1024, False), (8, 1024, False), (64, 2048, False),
        (8, 2049, False), (64, 4095, False), (4096, 4096, False),
        (8, 4096, True), (8, 4097, False), (64, 8192, False),
        (8, 8192, True), (1, 16384, False), (8, 3076, False),
    ]:
        a = rng.standard_normal((rows, width), dtype=np.float32)
        if rows > 1:
            a[0] = 3.25
        x = _cuda_tensor(torch, a, offset)
        for correction in (0, 1):
            variance = a.var(axis=-1, ddof=correction, dtype=np.float64)
            for op, ref in ((torch.var, variance), (torch.std, np.sqrt(variance))):
                for keepdim in (False, True):
                    y = op(x, dim=-1, keepdim=keepdim, correction=correction)
                    assert y.is_cuda
                    actual = y.cpu().numpy()
                    np.testing.assert_allclose(actual, ref[:, None] if keepdim else ref,
                                               atol=1e-6, rtol=0)
                    if rows > 1:
                        assert actual.flat[0] == 0.0
                    legacy = op(x, dim=-1, keepdim=keepdim, unbiased=bool(correction))
                    np.testing.assert_array_equal(legacy.cpu().numpy(), actual)


@pytest.mark.parametrize("case", ["pool", "statistics"])
def test_torch_cuda(case):
    # This directory runs in native mode. Keep the Torch shim process-local.
    result = run_python_child([__file__, case], merge_stderr=True,
                              env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": ""})
    assert result.returncode == 0, result.stdout


if __name__ == "__main__":
    import sys
    import torch
    import torch.nn.functional as F

    assert torch.cuda.is_available()
    if sys.argv[1] == "pool":
        _torch_pool(torch, F)
    else:
        _torch_statistics(torch)
