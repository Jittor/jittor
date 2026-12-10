"""ROCm fused logical-coordinate decoding (including shape-agnostic JIT reuse)."""
from pathlib import Path
import re

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


def check(actual, expected, dtype='float32', atol=0):
    actual.sync()
    assert actual.location() == 'device'
    if dtype == 'bfloat16':
        actual = actual.float32()
    np.testing.assert_allclose(actual.numpy(), expected, rtol=0, atol=atol)


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16', 'int32', 'int64'])
@pytest.mark.parametrize('shape', [(31,), (17, 31), (3, 11, 17), (2, 3, 5, 7)])
def test_broadcast_reduce(dtype, shape):
    rng = np.random.default_rng(109)
    for shape in (shape, tuple(n + 2 for n in shape)):
        # Different extents with the same graph/rank must reuse correct code.
        a = rng.integers(-2, 3, size=shape).astype(np.int32)
        b = rng.integers(-2, 3, size=(shape[-1],)).astype(np.int32)
        x = jt.array(a).cast(dtype).sync()
        bias = jt.array(b).cast(dtype).sync().broadcast(shape)
        with jt.no_grad():
            for axis in {0, len(shape)-1}:
                for kind in ('sum', 'max', 'min', 'mean'):
                    if kind == 'mean' and dtype.startswith('int'):
                        continue
                    y = -(x + bias)
                    # The baseline HIP half min/max helper uses non-atomic
                    # updates. Keep FP16 elementwise fusion, but reduce the
                    # exactly representable values in FP32 for these two ops.
                    if dtype == 'float16' and kind in ('min', 'max'):
                        y = y.float32()
                    out = getattr(y, kind)(axis)
                    expected = getattr(np, kind)(-(a + b), axis=axis)
                    atol = 0.01 if kind == 'mean' and dtype == 'bfloat16' else (
                        0.002 if kind == 'mean' and dtype == 'float16' else 1e-6)
                    check(out, expected.reshape(tuple(out.shape)), dtype, atol)


@pytest.mark.parametrize('vectorize', [0, 1])
def test_permute_reshape_and_broadcast(vectorize):
    # The two broadcast widths differ even though the logical element count
    # is unchanged. An extent observed at compilation is not a shape proof.
    for rows, width in [(7, 11), (11, 7), (5, 13)]:
        a = np.arange(rows * width, dtype=np.float32).reshape(width, rows) % 9
        x = jt.array(a).sync().transpose(1, 0)
        b = np.arange(width, dtype=np.float32) % 3
        c = np.arange(rows, dtype=np.float32) % 5
        bias = jt.array(b).sync().broadcast((rows, width))
        other = jt.array(c).sync().broadcast((width, rows))
        with jt.no_grad(), jt.flag_scope(vectorize_flat_loops=vectorize):
            y = (x + bias).reshape(width, rows)
            z = jt.ternary(other > 2, -y, y + other)
            ref = (a.T + b).reshape(width, rows)
            ref = np.where(c > 2, -ref, ref + c)
            check(z.sum(0), ref.sum(0))
            check(z.max(1), ref.max(1))


def generated_source_paths(report):
    # Profile reports give the source actually executed, including cache hits.
    return {Path(row[1]) for row in report[1:]
            if len(row) > 1 and str(row[1]).endswith('.cc') and Path(row[1]).is_file()}


def generated_sources(report):
    return [p.read_text(encoding='utf-8') for p in generated_source_paths(report)]


@pytest.mark.parametrize('nested', [False, True])
def test_heavy_grid_uses_live_extent_and_divisor(nested):
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    values = np.array([lo, lo + 1, -513, -512, -511, -1, 0, 1, 511, 512, 513, hi],
                      dtype=np.int64)
    # Populate the cache from a fallback shape and divisor, then cross the
    # launch thresholds in both directions without changing the graph.
    cases = [(4095, 1, 7), (4096, 1, 512), (4353, 1, 1 << 62),
             (4097, 1, 7), (4096, 1, lo), (4096, 1, 1)]
    if nested:
        cases = [(r, 4, d) for r, _, d in cases]
        cases += [(4097, 8, 512), (4097, 3, 512), (4097, 16, 512)]
    else:
        cases += [(1 << 20, 1, 512), ((1 << 20) + 1, 1, 512)]

    sources = set()
    for rows, cols, divisor in cases:
        shape = (rows, cols) if nested else (rows,)
        a = np.resize(values, shape)
        x = jt.array(a, dtype='int64').sync()
        with jt.no_grad(), jt.profile_scope(
                enable_tuner=0, use_nvrtc=0, compile_options={'merge_loop_var': 0}) as report:
            out = x % jt.array(divisor, dtype='int64')
            # Independent scalar arguments make this a register-heavy fusion
            # while leaving the signed dividend intact for the modulo.
            for i in range(1, 33):
                out = out + jt.array(i, dtype='int64')
            out.sync()
            assert out.location() == 'device'
            np.testing.assert_array_equal(out.numpy(), a % divisor + sum(range(1, 33)))
        matches = [p for p in generated_source_paths(report)
                   if '_floor_mod(int64(' in p.read_text(encoding='utf-8')]
        assert len(matches) == 1, 'expected one fused int64 modulo kernel'
        sources.update(matches)

    assert len(sources) == 1, 'expected JIT reuse across all extents and divisors'
    source = sources.pop().read_text(encoding='utf-8')
    direct = re.search(r'__global__ void (\w+)_direct\([^\n]*\) \{\n(.*?)\n\}', source, re.S)
    assert direct, 'expected a direct-launch variant'
    name, body = direct.groups()
    assert 'for (' not in body
    assert '_floor_mod(' not in body
    assert len(re.findall(r'\breturn\s*;', body)) == 1
    assert re.search(r'\breturn\s*;\s*$', body)
    mask = re.search(r'& \(uint64\((\w+_outputv)\) - 1\)', body)
    assert mask, 'expected unsigned masking of the signed dividend'

    d = mask[1]
    guard = 'range0 >= 4096 && range0 <= (1 << 20)'
    if nested:
        guard += ' && range1 > 0 && range1 <= 8 && !(range1 & (range1 - 1))'
    guard += f' && {d} > 0 && !(uint64({d}) & (uint64({d}) - 1))'
    assert f'if ({guard})' in source
    assert f'{name}_direct<<<jt_blocks,' in source
    assert f'{name}<<<p1,p2>>>' in source


def test_scalar_flat_loop_lowers_live_divisor():
    # A genuinely flat loop has no column induction variable to substitute.
    # Keep the vectorized path and in-process HIPRTC off to inspect the hipcc codegen pass.
    with jt.no_grad(), jt.profile_scope(enable_tuner=0, vectorize_flat_loops=0, use_nvrtc=0) as report:
        for width in (17, 29):
            a = np.arange(11 * width, dtype=np.float32).reshape(11, width)
            b = np.arange(width, dtype=np.float32) ** 2
            x, bias = jt.array(a).sync(), jt.array(b).sync()
            check(x + bias.broadcast(a.shape), a + b)
    sources = [s for s in generated_sources(report) if '_jt_flat_n' in s and '_ystride' in s]
    assert sources, 'expected a strided flat elementwise kernel'
    for source in sources:
        assert re.search(r'_jt_flat_n\d+\s*=\s*jt_flat_div\(', source)
        assert not re.search(r'_jt_flat_n\d+\s*=\s*[^;]*?/', source)


@pytest.mark.parametrize('block', [32, 256])
def test_fused_suffix_sum_wave_direct_shape_reuse(block):
    # Force the generated reduction rather than the standalone row provider.
    # Odd rows exercise the partial final grid iteration; widths on both
    # sides of the direct-wave guards must work with the same JIT source.
    rng = np.random.default_rng(135)
    sources = set()
    for rows, width in [(257, 63), (257, 64), (513, 129), (255, 257),
                        (1025, 1024), (257, 4097), (257, 17), (257, 64)]:
        a = rng.integers(-4, 5, (rows, width)).astype(np.float32) / 8
        b = rng.integers(-4, 5, (rows, width)).astype(np.float32) / 8
        x, y = jt.array(a).sync(), jt.array(b).sync()
        with jt.no_grad(), jt.profile_scope(enable_tuner=0, use_nvrtc=0,
                compile_options={'cuda_thread_num': block, 'use_shared_reduce': 0}) as report:
            out = (x * y + x).sum(-1)
            check(out, (a * b + a).sum(-1))
        sources.update(p for p in generated_source_paths(report)
                       if '_wr_s = 64' in p.read_text(encoding='utf-8'))
    assert len(sources) == 1, 'expected shape-polymorphic fused reduction'
    source = sources.pop().read_text(encoding='utf-8')
    assert ('else if (tnum1==64)' in source) == (block >= 64)
    if block >= 64:
        assert '(_wr_tid & 63) == 0' in source
        assert ' ? 6 : 5)' in source


def test_column_backward_and_codegen():
    rng = np.random.default_rng(23)
    a = rng.normal(size=(257, 67)).astype(np.float32) * 0.1
    b = rng.normal(size=(67,)).astype(np.float32) * 0.1
    x, bias = jt.array(a).sync(), jt.array(b).sync()
    with jt.profile_scope(enable_tuner=0) as report:
        y = (x + bias.broadcast(x.shape)).sin()
        out = y.sum(0)
        check(out, np.sin(a + b).sum(0), atol=2e-4)
    fused = [s for s in generated_sources(report)
             if 'atomicAdd' in s and '_ystride' in s and '_jt_flat_' in s]
    assert fused, 'expected a fused strided elementwise + column reduction'
    for source in fused:
        assert re.search(r'_jt_flat_c1\s*=\s*id1;', source)
        assert '_jt_flat_n' not in source
        assert '_zstorage_shape1' not in source
    dx, db = jt.grad(out.sum(), [x, bias])
    expected = np.cos(a + b)
    check(dx, expected, atol=2e-6)
    check(db, expected.sum(0), atol=3e-4)
