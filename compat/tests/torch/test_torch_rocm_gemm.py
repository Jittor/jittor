"""ROCm GEMM and biased linear precision, storage, and replay contracts."""

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm
from jittor._runtime.backend_libraries import get_library_ops

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


def _check(tensor, expected, dtype):
    assert_torch_rocm_tensor(tensor)
    assert tensor.dtype == dtype
    rounded = torch.tensor(expected, dtype=dtype, device='cpu').float().numpy()
    np.testing.assert_array_equal(tensor.detach().float().cpu().numpy(), rounded)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('rows', [1, 65])
def test_linear_preserves_fp32_bias_and_all_gradients_on_views(dtype, rows):
    rng = np.random.default_rng(71)
    inner, cols = 1025, 257
    a, w, b, g = (rng.integers(-3, 4, shape).astype('float32') / 64 for shape in
                  [(rows, inner), (cols, inner), (cols,), (rows, cols)])
    with torch.enable_grad(), jt.flag_scope(auto_graph_replay=0, amp_reg=0):
        def gpu(raw):
            return torch.tensor(raw, device='cuda', dtype=dtype)

        x = gpu(np.repeat(a, 2, axis=1))[:, ::2].requires_grad_()
        weight = gpu(np.concatenate(([0], w.ravel())))[1:].reshape(w.shape).requires_grad_()
        bias = gpu(np.concatenate(([0], b)))[1:].requires_grad_()
        y = torch.nn.functional.linear(x, weight, bias)
        dx, dw, db = torch.autograd.grad(y, (x, weight, bias), gpu(g))
        _check(y, a @ w.T + b, dtype)
        _check(dx, g @ w, dtype)
        _check(dw, g.T @ a, dtype)
        _check(db, g.sum(0), dtype)


def test_fp32_linear_bias_vjp_uses_live_cotangent_in_hip_graph():
    rng = np.random.default_rng(89)
    batch, rows, inner, cols = 3, 701, 17, 577
    a, w, b = (rng.integers(-3, 4, shape).astype('float32') / 64 for shape in
               [(batch, rows, inner), (cols, inner), (cols,)])

    def gpu(raw, grad=False):
        return torch.tensor(raw, device='cuda', requires_grad=grad)

    x = gpu(np.swapaxes(a, 0, 1).copy()).transpose(0, 1).requires_grad_()
    weight, bias = gpu(w, True), gpu(b, True)
    shape = (batch, rows, cols)

    def forward_and_vjp(seed):
        y = torch.nn.functional.linear(x, weight, bias)
        return y, *torch.autograd.grad(y, (x, weight, bias), seed)

    with jt.flag_scope(auto_graph_replay=0, amp_reg=0, float32_matmul_precision='highest'):
        runner = jt.capture_step(forward_and_vjp, record=True)
        try:
            for _ in range(6):
                g = rng.integers(-3, 4, shape).astype('float32') / 64
                y, dx, dw, db = runner(gpu(g))
                _check(y, a @ w.T + b, torch.float32)
                _check(dx, g @ w, torch.float32)
                _check(dw, g.reshape(-1, cols).T @ a.reshape(-1, inner), torch.float32)
                _check(db, g.sum((0, 1)), torch.float32)
            assert runner.refused is None
            assert runner.stats['graph'] > 0, runner._graph_refused
        finally:
            runner.invalidate()


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_mixed_matmul_and_torch_linear_hip_graph_replay(dtype):
    rng = np.random.default_rng(73)
    a, w, b = (rng.integers(-3, 4, shape).astype('float32') / 64 for shape in
               [(67, 1025), (257, 1025), (257,)])

    def gpu(raw):
        return torch.tensor(raw, device='cuda', dtype=dtype)

    # The shim does not publish Torch's explicit CUDAGraph API or a mixed
    # output matmul signature. Exercise the native accumulator and public
    # Torch linear together through Jittor's HIP graph recording.
    def forward(x, weight, bias):
        wide = get_library_ops('hipblas').hipblas_matmul(x, weight, False, True, True)
        return wide, torch.nn.functional.linear(x, weight, bias)

    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, amp_reg=0):
        weight = gpu(w)
        step = jt.capture_step(forward, record=True)
        try:
            for i in range(6):
                data, offset = a - i / 64, b + i / 64
                wide, biased = step(gpu(data), weight, gpu(offset))
                ref = data @ w.T
                _check(wide, ref, torch.float32)
                _check(biased, ref + offset, dtype)
            assert step.refused is None
            assert step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('cols,inner', [(513, 2048), (2049, 1536), (769, 1025)])
def test_decode_linear_live_projection(dtype, cols, inner):
    rng = np.random.default_rng(74)
    a = rng.integers(-4, 5, (1, 1, inner)).astype('float32') / 32
    w = rng.integers(-4, 5, (cols, inner)).astype('float32') / 32
    def gpu(raw):
        return torch.tensor(raw, device='cuda', dtype=dtype)

    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, amp_reg=0, backend_fallback='error'):
        x, weight = gpu(a), gpu(w)
        # Compare ordinary and offset operands, and update the same weight
        # allocation between invocations. No plan may retain stale values.
        _check(torch.nn.functional.linear(x, weight), a @ w.T, dtype)
        weight.copy_(gpu(-w))
        _check(torch.nn.functional.linear(x, weight), -a @ w.T, dtype)
        offset = gpu(np.pad(a, ((0, 0), (0, 0), (1, 0))))[..., 1:]
        _check(torch.nn.functional.linear(offset, weight), -a @ w.T, dtype)
        _check(x, a, dtype)
        _check(weight, -w, dtype)
