"""Matrix dispatch boundaries, view gradients and replay on the Torch frontend."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

import jittor as jt
from _helpers.capability import require_accelerator
from _helpers.common import device_flags_for, get_all_device_types
from jittor.nn.functional import matrix


@pytest.fixture(params=get_all_device_types())
def device(request):
    with jt.flag_scope(**device_flags_for(request.param), backend_fallback="error"):
        yield request.param


def _check(result, expected, device):
    result.sync()
    assert result.device.type == device
    assert result.location() == ("cpu" if device == "cpu" else "device")
    np.testing.assert_array_equal(result.detach().cpu().numpy(), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16,
                                  torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("batched", [False, True])
def test_matrix_products(device, dtype, batched):
    batch = (2,) if batched else ()
    a = np.arange(24 if batched else 12).reshape(batch + (4, 3)) % 5 - 2
    b = np.arange(30 if batched else 15).reshape(batch + (3, 5)) % 7 - 3
    if dtype in (torch.complex64, torch.complex128):
        a, b = a + 1j, b - 2j
    x = torch.tensor(a, dtype=dtype, device=device)
    y = torch.tensor(b, dtype=dtype, device=device)
    yt = torch.tensor(b.swapaxes(-2, -1).copy(), dtype=dtype, device=device)
    products = [matrix.matmul(x, y), matrix.matmul_transpose(x, yt)]
    if batched:
        products.extend([matrix.bmm(x, y), matrix.bmm_transpose(x, yt)])
    for result in products:
        assert result.dtype == dtype
        _check(result, a @ b, device)


@pytest.mark.parametrize("rows,inner,cols", [(0, 3, 5), (3, 0, 5), (3, 5, 0)])
def test_empty_product(device, rows, inner, cols):
    a = torch.ones(rows, inner, device=device)
    b = torch.ones(inner, cols, device=device)
    _check(matrix.matmul(a, b), np.zeros((rows, cols)), device)


def test_strided_broadcast_and_view_gradients(device):
    a = np.arange(48, dtype=np.float32).reshape(2, 1, 4, 6) % 5
    b = np.arange(45, dtype=np.float32).reshape(1, 3, 5, 3) % 3
    x = torch.tensor(a, device=device)[..., ::2]
    base = torch.tensor(b, device=device, requires_grad=True)
    view = base.transpose(-2, -1)
    assert not x.is_contiguous()
    out = matrix.matmul(x, view)
    with jt.flag_scope(missing_grad_error=1):
        db, dv = jt.grad(out.sum(), [base, view])
    expected = a[..., ::2] @ b.swapaxes(-2, -1)
    grad = (a[..., ::2].swapaxes(-2, -1) @ np.ones_like(expected)).sum(0, keepdims=True)
    _check(out, expected, device)
    _check(dv, grad, device)
    _check(db, grad.swapaxes(-2, -1), device)


def test_mixed_autocast(device):
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    a = torch.ones(2, 3, 4, device=device)
    b = torch.ones(2, 5, 4, dtype=dtype, device=device)
    with torch.autocast(device_type=device, dtype=dtype):
        products = (matrix.bmm_transpose(a, b), matrix.matmul(a, b.transpose(-2, -1)),
                    matrix.matmul_transpose(a[0], b[0]))
    for out in products:
        assert out.dtype == dtype
        _check(out, np.full(tuple(out.shape), 4), device)
    assert a.dtype == torch.float32 and b.dtype == dtype


@pytest.mark.cuda
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("rows,inner,cols,eligible", [
    (1024, 8, 8, True), (1024, 1, 1, True), (1023, 8, 8, False),
    (1024, 9, 8, False), (1024, 8, 9, False), (16384, 3, 3, True),
])
def test_tiny_2d_boundary(rows, inner, cols, eligible, trans_b):
    require_accelerator("cuda")
    from jittor.backends.cuda.kernels.nn import batched_matmul_cuda as kernels

    a = torch.ones(rows, inner, device="cuda")
    b = torch.ones((cols, inner) if trans_b else (inner, cols), device="cuda")
    with torch.no_grad(), patch.object(kernels, "tiny_2d_matmul", wraps=kernels.tiny_2d_matmul) as tiny:
        out = matrix.matmul_transpose(a, b) if trans_b else matrix.matmul(a, b)
        assert tiny.call_count == int(eligible)
        assert (out._producer_name() == "code") == eligible
        _check(out, np.full((rows, cols), inner), "cuda")


@pytest.mark.cuda
def test_live_cublas_and_slice_dispatch(monkeypatch):
    require_accelerator("cuda")
    x = torch.ones(64, 128, device="cuda")
    w = torch.ones(128, 128, device="cuda")
    weights = torch.stack((w, w * 2))
    weights.sync()
    expected = np.full((64, 128), 128)
    monkeypatch.setattr(matrix, "_SLICE_MM_OBS", {})
    monkeypatch.setattr(matrix, "_SLICE_MM_SHARED_A", set())
    monkeypatch.setattr(matrix, "_SLICE_MM_CACHE", {})
    with torch.no_grad(), patch.object(matrix, "_try_batched_slice_matmul",
                                       wraps=matrix._try_batched_slice_matmul) as group:
        _check(matrix.matmul(x, w), expected, "cuda")
        group.assert_not_called()
        tagged = matrix.unbind_axis0_batched(weights)
        # A no-grad indexing view need not keep its getitem producer.
        # Use the tagged operands directly to warm and then consume the group.
        with patch.object(matrix, "shared_a_batched_slice_matmul",
                          wraps=matrix.shared_a_batched_slice_matmul) as shared:
            for _ in range(2):
                for scale, rhs in enumerate(tagged, 1):
                    _check(matrix.matmul(x, rhs), expected * scale, "cuda")
            assert group.call_count == 4
            assert shared.call_count == 1
            assert not matrix._SLICE_MM_CACHE
        # A pending native getitem is eligible without a Python tag. A
        # materialized no-grad slice can already have lost its producer.
        with torch.enable_grad():
            parent = torch.ones(2, 128, 128, device="cuda", requires_grad=True)
            rhs = parent[0]
            assert rhs._producer_op() == "getitem"
            _check(matrix.matmul(x, rhs), expected, "cuda")
        assert group.call_count == 5
    # Replacing the provider after warming the CUDA path must take effect.
    with patch.object(matrix, "get_library_ops") as lookup:
        ops = lookup.return_value
        assert matrix._cublas_matmul(x, w) is ops.cublas_matmul.return_value
        lookup.assert_called_once_with("cublas")


@pytest.mark.cuda
def test_graph_replays_with_new_matrix_inputs():
    require_accelerator("cuda")
    from jittor._runtime.step_capture import tracing

    captures = []

    def product(a, b):
        if tracing():
            captures.append(jt.flags.keep_graph)
        return matrix.bmm(a, b)

    with torch.no_grad(), jt.flag_scope(backend_fallback="error", auto_graph_replay=0):
        step = torch.compile(product, mode="reduce-overhead", dynamic=False)
        b = torch.ones(3, 65, 19, device="cuda")
        for scale in (1, 2):
            a = torch.full((3, 17, 65), float(scale), device="cuda")
            jt.sync([a, b], device_sync=True)
            for _ in range(6):
                result = step(a, b)
                result.sync()
            _check(result, np.full((3, 17, 19), 65 * scale), "cuda")
        assert captures and set(captures) == {2}
        assert step.stats["graph"] > 0


@pytest.mark.cuda
def test_fused_attention_during_capture(monkeypatch):
    require_accelerator("cuda")
    from jittor.backends.cuda.kernels.nn import short_attention_cuda

    hits = []
    original = short_attention_cuda.try_fused_attention_matmul

    def observe(a, b):
        result = original(a, b)
        if result is not None:
            hits.append(jt.flags.keep_graph)
        return result

    def attention(q, k, v):
        scores = matrix.matmul(q, k.transpose(-1, -2))
        return matrix.matmul(scores.softmax(-1), v)

    monkeypatch.setattr(short_attention_cuda, "try_fused_attention_matmul", observe)
    with torch.no_grad(), jt.flag_scope(backend_fallback="error", auto_graph_replay=0):
        step = torch.compile(attention, mode="reduce-overhead", dynamic=False)
        shape = (2, 4, 128, 64)
        q, k = (torch.ones(shape, device="cuda") for _ in range(2))
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) % 7
        v = torch.tensor(values, device="cuda")
        jt.sync([q, k, v], device_sync=True)
        for _ in range(6):
            out = step(q, k, v)
            out.sync()
        assert hits and set(hits) == {2}
        assert step.stats["graph"] > 0
        _check(out, np.broadcast_to(values.mean(-2, keepdims=True), shape), "cuda")
