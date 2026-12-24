"""Exercise the precompiled dense CUDA paths as well as their public callers."""

import numpy as np
import pytest

import jittor as jt
from jittor.nn import functional as F
from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers import capability


pytestmark = pytest.mark.cuda
DTYPES = ("float32", "float16", "bfloat16")
LN_WIDTHS = (1, 7, 32, 64, 72, 128, 136, 256, 384, 512, 768, 1024,
             1536, 2048, 3072, 4096, 5120, 8192, 8200)
RMS_WIDTHS = (7, 64, 72, 128, 136, 256, 384, 512, 1024, 2048, 4096)


@pytest.fixture(autouse=True)
def cuda_inference():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    with jt.flag_scope(use_cuda=1, amp_reg=0, auto_convert_64_to_32=0,
                       auto_graph_replay=0), jt.no_grad(), forbid_backend_fallbacks():
        yield


def _round(x, dtype):
    x = np.asarray(x, dtype=np.float32)
    if dtype == "bfloat16":
        bits = x.view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)
    return x.astype(dtype).astype(np.float32)


def _input(data, dtype, offset=False):
    raw = np.asarray(data, dtype=np.float32)
    if offset:
        base = jt.array(np.pad(raw.ravel(), (1, 0))).cast(dtype).sync()
        return base[1:].reshape(raw.shape).sync()
    return jt.array(raw).cast(dtype).sync()


def _check(y, ref, dtype):
    # A declined eager call returns None. Never replace it with a JIT expression.
    assert y is not None and str(y.dtype) == dtype
    y.sync()
    assert y.location() == "device"
    tol = {"float32": 2e-5, "float16": 0.0015, "bfloat16": 0.012}[dtype]
    np.testing.assert_allclose(y.float32().numpy(), ref, rtol=tol, atol=tol, equal_nan=True)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [3, 257])
def test_layer_norm(dtype, rows):
    rng = np.random.default_rng(41)
    for width in LN_WIDTHS:
        raw = _round(rng.normal(size=(rows, width)), dtype)
        x = _input(raw, dtype)
        v = raw.astype(np.float64)
        norm = (v - v.mean(-1, keepdims=True)) / np.sqrt(v.var(-1, keepdims=True) + 1e-5)
        scale = _round(rng.uniform(.5, 1.5, width), dtype)
        shift = _round(rng.normal(size=width), dtype)
        w, b = _input(scale, dtype), _input(shift, dtype)
        for weight, bias in ((w, b), (None, None), (w, None), (None, b)):
            ref = norm * (scale if weight is not None else 1) + (shift if bias is not None else 0)
            _check(jt.core._cuda_eager_layer_norm(x, weight, bias, 1e-5), ref, dtype)
            _check(F.layer_norm(x, (width,), weight, bias, 1e-5), ref, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_layer_norm_nonfinite_rows(dtype):
    for width in (64, 384, 3072, 8192):
        raw = _round(np.random.default_rng(42).normal(size=(7, width)), dtype)
        if dtype != "float16":
            # Overflow of the sum and of just the squared deviations, respectively.
            raw[0] = _round(np.linspace(1e37, 2e37, width), dtype)
            raw[2] = _round(np.linspace(-1e21, 1e21, width), dtype)
        raw[3, 0], raw[5, 1] = np.nan, np.inf
        x = _input(raw, dtype)
        v = raw.astype(np.float64)
        with np.errstate(invalid="ignore"):
            ref = (v - v.mean(-1, keepdims=True)) / np.sqrt(v.var(-1, keepdims=True) + 1e-5)
        _check(jt.core._cuda_eager_layer_norm(x, None, None, 1e-5), ref, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("round_first", [False, True])
def test_rms_norm(dtype, add, round_first):
    rng = np.random.default_rng(43)
    for width in RMS_WIDTHS:
        for rows in (3, 131):
            a, b = _round(rng.normal(size=(2, rows, width)), dtype)
            scale = _round(rng.uniform(.25, 1.75, width), dtype)
            x, residual, weight = (_input(t, dtype) for t in (a, b, scale))
            value = _round(a + b, dtype) if add else a
            norm = value / np.sqrt(np.mean(value * value, axis=-1, keepdims=True) + 1e-6)
            if round_first:
                norm = _round(norm, dtype)
            for w in (None, weight):
                # The eager binding fuses an unfinished binary add with two ready inputs.
                src = jt.core.ops.binary(x, residual, "add") if add else x
                if add:
                    assert not src.is_finished
                y = jt.core._cuda_eager_rms_norm(src, w, 1e-6, round_first)
                if add:
                    # Check before numpy() can flush unrelated pending expressions.
                    assert not src.is_finished
                del src
                ref = _round(norm if w is None else norm * scale, dtype)
                _check(y, ref, dtype)
                if w is not None and not add and rows == 3:
                    _check(jt.nn.rms_norm(x, w, 1e-6, round_before_weight=round_first), ref, dtype)


@pytest.mark.parametrize("dtype", DTYPES[1:])
def test_rms_rounding_boundary(dtype):
    # Binary fractions make the FP32 sum exact for every reduction order.
    a = np.tile(np.array([1., 2.], np.float32), (37, 64))
    scale = _round(np.linspace(.5, 1.5, 128), dtype)
    norm = a / np.sqrt(np.float32(2.5 + 1e-6))
    x, w = _input(a, dtype), _input(scale, dtype)
    left, right = _input(a * .75, dtype), _input(a * .25, dtype)
    before = _round(_round(norm, dtype) * scale, dtype)
    after = _round(norm * scale, dtype)
    assert np.any(before != after)
    for flag, ref in ((True, before), (False, after)):
        for add in (False, True):
            src = jt.core.ops.binary(left, right, "add") if add else x
            if add:
                assert not src.is_finished
            y = jt.core._cuda_eager_rms_norm(src, w, 1e-6, flag)
            assert y is not None and y.location() == "device"
            np.testing.assert_array_equal(y.float32().numpy(), ref)


@pytest.mark.parametrize("dtype", DTYPES)
def test_offset_norm_inputs(dtype):
    width = 128
    raw = _round(np.random.default_rng(44).normal(size=(129, width)), dtype)
    x = _input(raw, dtype, offset=True)
    w = _input(np.ones(width), dtype, offset=True)
    center = raw - raw.mean(-1, keepdims=True)
    _check(F.layer_norm(x, (width,), w, None, 1e-5),
           center / np.sqrt(raw.var(-1, keepdims=True) + 1e-5), dtype)
    _check(jt.nn.rms_norm(x, w, 1e-6), raw / np.sqrt((raw * raw).mean(-1, keepdims=True) + 1e-6), dtype)


@pytest.mark.parametrize("dtype", DTYPES[1:])
def test_silu(dtype):
    for n, offset in ((8192, False), (8194, False), (8193, False), (8192, True)):
        raw = _round(np.linspace(-10, 10, n), dtype)
        x = _input(raw, dtype, offset)
        ref = _round(raw / (1 + np.exp(-raw)), dtype)
        if not offset:
            _check(jt.core._cuda_eager_silu(x), ref, dtype)
        _check(F.silu(x), ref, dtype)


@pytest.mark.parametrize("dtype", ["bool", "int8", "float16", "bfloat16", "float32", "int64"])
def test_where_bits(dtype):
    rng = np.random.default_rng(45)
    storage = {"float16": "int16", "bfloat16": "int16", "float32": "int32"}.get(dtype, dtype)
    for n, offset in ((8192, 0), (8193, 0), (8192, 1)):
        mask = rng.integers(0, 2, n + offset).astype(bool)
        raw = rng.bytes(2 * (n + offset) * np.dtype(storage).itemsize)
        a, b = np.frombuffer(raw, dtype=storage).reshape(2, -1).copy()
        if dtype == "bool":
            a, b = mask.copy(), ~mask
        elif dtype != storage:
            a[::5] = 0x7fc1 if storage == "int16" else 0x7fc01234
            b[::3] = 0x7fcd if storage == "int16" else 0x7fc05678

        def operand(bits):
            value = jt.array(bits, dtype=storage).sync()
            if dtype != storage:
                value = jt.reinterpret_view(value, value.shape, dtype).sync()
            return value[offset:].sync() if offset else value

        x, y = operand(a), operand(b)
        cond = jt.array(mask).sync()
        if offset:
            cond = cond[offset:].sync()
        outputs = [jt.where(cond, x, y)]
        if not offset:
            outputs.append(jt.core._cuda_eager_where(cond, x, y))
        for out in outputs:
            assert out is not None and str(out.dtype) == dtype
            out.sync()
            assert out.location() == "device"
            if dtype != storage:
                out = jt.reinterpret_view(out, out.shape, storage)
            np.testing.assert_array_equal(out.numpy(), np.where(mask, a, b)[offset:])
