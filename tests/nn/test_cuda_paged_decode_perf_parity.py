"""CUDA paged decode through the serving API, including JIT shape reuse."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.cuda.kernels.nn import kv_cache_cuda


def _decode(query, cache, lengths, table, scale):
    starts = jt.array(np.arange(len(lengths) + 1, dtype="int32"))
    kernel = kv_cache_cuda._paged_attention_decode_cuda
    calls = []

    def traced(*args):
        result = kernel(*args)
        calls.append(result)
        return result

    with patch.object(kv_cache_cuda, "_paged_attention_decode_cuda", traced), \
            forbid_backend_fallbacks():
        out = jt.nn.paged_attention(query, cache, starts, lengths, table, scale=scale)
        assert len(calls) == 1 and calls[0] is out and out is not None
        out.sync()
        assert out.location() == "device"
        assert out.dtype == query.dtype
        return out.float32().numpy()


def _reference(query, cache, lengths, table, scale):
    """Gather logical positions independently, using the actual rounded inputs."""
    q, kv = (x.float32().numpy().astype(np.float64) for x in (query, cache))
    result = np.zeros_like(q)
    page_size, heads, dim = kv.shape[2:]
    for b, length in enumerate(lengths):
        if length <= 0:
            continue
        pages = kv[table[b, :(length + page_size - 1) // page_size]]
        keys, values = (pages[:, i].reshape(-1, heads, dim)[:length] for i in (0, 1))
        grouped = q[b].reshape(heads, -1, dim)
        logits = np.einsum("hgd,thd->hgt", grouped, keys) * scale
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        result[b] = np.einsum("hgt,thd->hgd", weights, values).reshape(-1, dim)
    return result


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("dim,heads,kv_heads,page_size,index", [
    (1, 8, 1, 1, "int32"),
    (17, 28, 4, 4, "int64"),
    (32, 32, 8, 16, "int32"),
    (33, 8, 8, 32, "int64"),
    (48, 8, 8, 1, "int32"),
    (64, 32, 8, 16, "int32"),
    (80, 28, 4, 32, "int64"),
    (96, 8, 1, 4, "int32"),
    (128, 32, 8, 16, "int32"),
    (192, 8, 8, 32, "int64"),
    (256, 32, 8, 16, "int32"),
])
def test_ragged_decode(dtype, dim, heads, kv_heads, page_size, index):
    require_accelerator("cuda")
    rng = np.random.default_rng(101 + dim)
    lengths = [1, 2, 7, 8, 9, 15, 16, 17, 513]
    counts = [(n + page_size - 1) // page_size for n in lengths]
    ids = np.arange(sum(counts))
    ids = ids[::-1] if index == "int64" else rng.permutation(ids)
    table = np.full((len(lengths), max(counts)), -1, dtype=index)
    for row, n in zip(table, counts):
        row[:n], ids = ids[:n], ids[n:]
    scale = dim ** -0.5
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        query = jt.array(rng.standard_normal((len(lengths), heads, dim), dtype=np.float32)).cast(dtype)
        data = rng.standard_normal((sum(counts), 2, page_size, kv_heads, dim), dtype=np.float32)
        data[:, 1] *= 0.5
        cache = jt.array(data).cast(dtype)
        got = _decode(query, cache, jt.array(lengths, dtype=index),
                      jt.array(table, dtype=index), scale)
        ref = _reference(query, cache, lengths, table, scale)
    assert np.isfinite(got).all()
    atol = {"float32": 1e-6, "float16": 1e-3, "bfloat16": 8e-3}[dtype]
    np.testing.assert_allclose(got, ref, atol=atol, rtol=0)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_extreme_logits_and_empty_rows(dtype):
    require_accelerator("cuda")
    lengths = [-1, 0, 2, 9, 17]
    table = np.array([[-1, -1], [-1, -1], [0, -1], [1, -1], [2, 3]], "int64")
    data = np.zeros((4, 2, 16, 1, 32), "float32")
    magnitude = 1e4 if dtype == "float16" else 1e32
    data[:, 0, :, :, 0] = -magnitude
    data[2, 0, 5, :, 0] = magnitude
    data[:, 1, :, :, :] = np.arange(16)[None, :, None, None]
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        query = jt.ones((len(lengths), 8, 32)).cast(dtype)
        cache = jt.array(data).cast(dtype)
        got = _decode(query, cache, jt.array(lengths, dtype="int32"),
                      jt.array(table, dtype="int64"), 1.0)
        ref = _reference(query, cache, lengths, table, 1.0)
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_unaligned_decode(dtype):
    require_accelerator("cuda")
    rng = np.random.default_rng(939)

    def offset_view(*shape):
        data = rng.standard_normal(np.prod(shape) + 1, dtype=np.float32) * 0.5
        storage = jt.array(data).cast(dtype).sync()
        view = storage[1:].reshape(*shape).sync()
        assert view.device_raw_ptr % 8
        return view

    with jt.flag_scope(use_cuda=1), jt.no_grad():
        query = offset_view(1, 32, 128)
        cache = offset_view(1, 2, 16, 8, 128)
        table = np.array([[0]], "int32")
        got = _decode(query, cache, jt.array([13]), jt.array(table), 128 ** -0.5)
        ref = _reference(query, cache, [13], table, 128 ** -0.5)
    atol = {"float32": 1e-6, "float16": 1e-3, "bfloat16": 8e-3}[dtype]
    np.testing.assert_allclose(got, ref, atol=atol, rtol=0)


def test_dynamic_batch_and_table_reuse():
    require_accelerator("cuda")
    jit = Path(jt.compiler.cache_path) / "jit"
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        cache = jt.ones((8, 2, 16, 8, 128))
        for batch, width in [(1, 1), (4, 1), (4, 8), (2, 3)]:
            query = jt.ones((batch, 32, 128))
            lengths = jt.array([width * 16 - i for i in range(batch)], dtype="int64")
            table = jt.array(np.tile(np.arange(width, dtype="int32"), (batch, 1)))
            got = _decode(query, cache, lengths, table, 128 ** -0.5)
            np.testing.assert_array_equal(got, 1.0)
            if batch == 1:
                warm = set(jit.glob("code__*.so"))
                assert warm
            else:
                assert not set(jit.glob("code__*.so")) - warm
