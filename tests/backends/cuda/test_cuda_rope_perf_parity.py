"""Strict device parity and shape reuse for packed CUDA rotary embeddings."""
import textwrap
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from jittor.nn import rope_cuda
from _helpers.capability import require_accelerator
from _helpers.child_process import run_child_script

pytestmark = pytest.mark.cuda


def _packed(positions, q, k, table, width):
    result = rope_cuda._rotary_embedding_cuda(
        positions, q, k, table, head_size=width, rotary_dim=table.shape[1],
        is_neox_style=True,
    )
    assert result is not None
    jt.sync(result)
    assert all(value.location() == "device" for value in result if value.numel() > 0)
    return result


def _reference(raw, width, factors, dtype):
    result = raw.copy().reshape(len(raw), -1, width)
    span = result[..., :factors.shape[1]]
    x, y = np.split(span.copy(), 2, axis=-1)
    c, s = np.split(factors[:, None, :], 2, axis=-1)
    if dtype == "float32":
        # Each FMA rounds only after adding the separately rounded product.
        x = x.astype(np.float64)
        lo, hi = x * c - y * s, x * s + y * c
    else:
        lo, hi = x * c - y * s, y * c + x * s
    span[...] = np.concatenate((lo, hi), axis=-1)
    if dtype != "float32":
        result = jt.array(result).cast(dtype).float32().numpy()
    return result.reshape(raw.shape)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("tokens,width,rotary,index_dtype", [
    (1, 128, 128, "int64"),
    (7, 2, 2, "int64"),       # minimum legal head width
    (7, 65, 30, "int32"),     # odd tail and scalar packs
    (7, 68, 32, "int64"),     # odd number of four-element packs
    (256, 256, 128, "int32"),
    (1024, 128, 128, "int64"),
    (4096, 64, 64, "int32"),
])
def test_packed_strict_parity(dtype, tokens, width, rotary, index_dtype):
    require_accelerator("cuda")
    rng = np.random.default_rng(144)
    rows = tokens + 13
    indices = rng.integers(-rows, rows, size=tokens, dtype=index_dtype)
    indices[0] = -1
    if tokens > 1:
        indices[1] = -rows
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict"), jt.no_grad():
        def tensor(shape):
            return jt.array(rng.standard_normal(shape, dtype=np.float32)).cast(dtype)

        q, k = (tensor((tokens, heads * width)) for heads in (32, 8))
        table = tensor((rows, rotary))
        positions = jt.array(indices).cast(index_dtype)
        outputs = _packed(positions, q, k, table, width)
        factors = table.float32().numpy()[indices]
        for actual, source in zip(outputs, (q, k)):
            assert actual.dtype == source.dtype
            expected = _reference(source.float32().numpy(), width, factors, dtype)
            np.testing.assert_array_equal(actual.float32().numpy(), expected)


def test_offset_input_and_token_grid_stride():
    require_accelerator("cuda")
    # Cross grid.y's limit with more key than query heads. The offset view
    # has a vectorizable shape but its first FP32 pack is misaligned.
    tokens = 65537
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict"), jt.no_grad():
        raw = np.arange(tokens * 8 + 1, dtype=np.float32)
        base = jt.array(raw)
        base.sync()
        q = base[1:].reshape(tokens, 8)
        assert q._storage_offset() == 1
        k = jt.ones((tokens, 16))
        table = jt.array([[0., 0., 0., 0., 1., 1., 1., 1.]])
        out_q, out_k = _packed(jt.zeros((tokens,), dtype="int32"), q, k, table, 8)
        x, y = np.split(raw[1:].reshape(tokens, 8), 2, axis=-1)
        np.testing.assert_array_equal(out_q.numpy(), np.concatenate((-y, x), axis=1))
        expected = np.tile([-1.] * 4 + [1.] * 4, (tokens, 2))
        np.testing.assert_array_equal(out_k.numpy(), expected)


def test_packed_token_and_cache_lengths_reuse_code():
    require_accelerator("cuda")
    rng = np.random.default_rng(2026)
    orig_cached_source = rope_cuda.cached_source
    recorded = []

    def _spy(template, params):
        generated = orig_cached_source(template, params)
        recorded.append((tuple(sorted(params.items())), generated))
        return generated

    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict"), jt.no_grad(), \
            patch.object(rope_cuda, "cached_source", side_effect=_spy):
        for tokens, rows in ((7, 19), (16, 19), (16, 61), (257, 300), (1024, 1500)):
            q_np = rng.standard_normal((tokens, 4 * 64)).astype(np.float32)
            k_np = rng.standard_normal((tokens, 64)).astype(np.float32)
            table_np = rng.standard_normal((rows, 64)).astype(np.float32)
            pos_np = rng.integers(0, rows, size=tokens, dtype=np.int32)
            pos_np[0] = -1
            pos_np[-1] = rows - 1
            q, k, table = jt.array(q_np), jt.array(k_np), jt.array(table_np)
            positions = jt.array(pos_np)
            out_q, out_k = _packed(positions, q, k, table, 64)
            factors = table_np[pos_np]
            np.testing.assert_array_equal(out_q.numpy(), _reference(q_np, 64, factors, "float32"))
            np.testing.assert_array_equal(out_k.numpy(), _reference(k_np, 64, factors, "float32"))

    assert len(recorded) == 5
    assert len(set(recorded)) == 1, "expected identical specialization params and generated source"


def test_packed_contract_declines_32bit_work_overflow():
    # P1-1: decline head geometries whose (q_heads + k_heads) * pairs or (width + 1) / 2
    # would overflow signed 32-bit int arithmetic in launch/kernel indexing.
    with jt.no_grad():
        pos = jt.core.meta_empty((1,), "int32")
        table = jt.core.meta_empty((4, 2), "float32")
        ok_q = jt.core.meta_empty((1, 3), "float32")
        ok_k = jt.core.meta_empty((1, 3), "float32")
        assert rope_cuda._rotary_embedding_contract(
            pos, ok_q, ok_k, table, head_size=3, rotary_dim=2, is_neox_style=True
        ) is not None

        # (q_heads + k_heads) * max_pairs = (536870912 + 536870912) * 2 = 2^31 > INT32_MAX - 127
        big_q = jt.core.meta_empty((1, 536870912 * 3), "float32")
        big_k = jt.core.meta_empty((1, 536870912 * 3), "float32")
        assert rope_cuda._rotary_embedding_contract(
            pos, big_q, big_k, table, head_size=3, rotary_dim=2, is_neox_style=True
        ) is None

        # head_size == INT32_MAX overflows `(width + 1) / 2` in signed 32-bit int
        max_w = jt.core.meta_empty((1, 0x7FFFFFFF), "float32")
        zero_k = jt.core.meta_empty((1, 0), "float32")
        assert rope_cuda._rotary_embedding_contract(
            pos, max_w, zero_k, table, head_size=0x7FFFFFFF, rotary_dim=2, is_neox_style=True
        ) is None


@pytest.mark.parametrize("tokens,q_heads,k_heads", [
    (0, 4, 2),
    (5, 0, 4),
    (5, 4, 0),
    (5, 0, 0),
])
def test_packed_empty_tensors(tokens, q_heads, k_heads):
    require_accelerator("cuda")
    rng = np.random.default_rng(99)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict"), jt.no_grad():
        width, rotary = 64, 64
        rows = max(tokens, 1) + 4
        pos_np = rng.integers(0, rows, size=tokens, dtype=np.int32)
        q_np = rng.standard_normal((tokens, q_heads * width)).astype(np.float32)
        k_np = rng.standard_normal((tokens, k_heads * width)).astype(np.float32)
        t_np = rng.standard_normal((rows, rotary)).astype(np.float32)
        pos, q, k, table = jt.array(pos_np), jt.array(q_np), jt.array(k_np), jt.array(t_np)
        out_q, out_k = _packed(pos, q, k, table, width)
        assert tuple(out_q.shape) == (tokens, q_heads * width)
        assert tuple(out_k.shape) == (tokens, k_heads * width)
        assert out_q.numel() == tokens * q_heads * width
        assert out_k.numel() == tokens * k_heads * width
        if tokens > 0:
            factors = t_np[pos_np]
            if q_heads > 0:
                np.testing.assert_array_equal(out_q.numpy(), _reference(q_np, width, factors, "float32"))
            if k_heads > 0:
                np.testing.assert_array_equal(out_k.numpy(), _reference(k_np, width, factors, "float32"))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_packed_half_span_scalar_and_offset_k_cache(dtype):
    require_accelerator("cuda")
    rng = np.random.default_rng(77)
    tokens, width, rotary = 9, 64, 30
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict"), jt.no_grad():
        # Case 1: head_size=64 (divisible by 4), rotary_dim=30 (half_dim=15 not divisible by 4) -> scalar fallback
        q_np = rng.standard_normal((tokens, 4 * width)).astype(np.float32)
        k_np = rng.standard_normal((tokens, 2 * width)).astype(np.float32)
        t_np = rng.standard_normal((16, rotary)).astype(np.float32)
        pos_np = rng.integers(0, 16, size=tokens, dtype=np.int32)
        q = jt.array(q_np).cast(dtype)
        k = jt.array(k_np).cast(dtype)
        table = jt.array(t_np).cast(dtype)
        pos = jt.array(pos_np)
        out_q, out_k = _packed(pos, q, k, table, width)
        factors = table.float32().numpy()[pos_np]
        np.testing.assert_array_equal(out_q.float32().numpy(), _reference(q.float32().numpy(), width, factors, dtype))
        np.testing.assert_array_equal(out_k.float32().numpy(), _reference(k.float32().numpy(), width, factors, dtype))

        # Case 2: Independently test K-only misalignment and cache-only misalignment on vectorizable shape.
        w2 = 16
        q2 = jt.array(rng.standard_normal((tokens, 2 * w2)).astype(np.float32)).cast(dtype)
        k_aligned = jt.array(rng.standard_normal((tokens, 2 * w2)).astype(np.float32)).cast(dtype)
        c_aligned = jt.array(rng.standard_normal((16, w2)).astype(np.float32)).cast(dtype)
        k_raw = jt.array(rng.standard_normal(tokens * 2 * w2 + 1).astype(np.float32)).cast(dtype)
        c_raw = jt.array(rng.standard_normal(16 * w2 + 1).astype(np.float32)).cast(dtype)
        jt.sync([q2, k_aligned, c_aligned, k_raw, c_raw])
        k_mis = k_raw[1:].reshape(tokens, 2 * w2)
        c_mis = c_raw[1:].reshape(16, w2)
        assert k_mis._storage_offset() == 1 and c_mis._storage_offset() == 1

        for k_in, c_in in ((k_mis, c_aligned), (k_aligned, c_mis)):
            oq, ok = _packed(pos, q2, k_in, c_in, w2)
            f2 = c_in.float32().numpy()[pos_np]
            np.testing.assert_array_equal(oq.float32().numpy(), _reference(q2.float32().numpy(), w2, f2, dtype))
            np.testing.assert_array_equal(ok.float32().numpy(), _reference(k_in.float32().numpy(), w2, f2, dtype))


@pytest.mark.parametrize("index,dtype", [(-6, "int32"), (2**33 + 1, "int64")])
def test_packed_position_fault(index, dtype):
    require_accelerator("cuda")
    # A CUDA trap poisons the context. Verify both bounds in fresh children.
    result = run_child_script(textwrap.dedent(f"""
        import jittor as jt
        from jittor.nn import rope_cuda
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0), jt.no_grad():
            pos = jt.array([1, {index}], dtype="{dtype}")
            q, k = jt.ones((2, 8)), jt.ones((2, 8))
            out = rope_cuda._rotary_embedding_cuda(
                pos, q, k, jt.ones((5, 8)), head_size=8, rotary_dim=8,
                is_neox_style=True)
            assert out is not None
            try:
                out[0].numpy()
            except RuntimeError as error:
                assert "index {index} is out of bounds for dimension 0 with size 5" in str(error), error
                print("ROPE-FAULT-PASS", flush=True)
            else:
                raise AssertionError("invalid position did not raise")
    """), env={"JT_SYNC": "0"}, text=True, crash_isolated=True, name="rope_" + dtype)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ROPE-FAULT-PASS" in result.stdout
