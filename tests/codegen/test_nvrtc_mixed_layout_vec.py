"""CUDA NVRTC vector packs with independent input layouts."""

import re

import numpy as np
import pytest

import jittor as jt
from _helpers import capability


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def _strict_nvrtc():
    capability.require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, use_nvrtc=1, jit_tier="1", cuda_kernel_math="strict",
                       backend_fallback="error", reuse_dying_inputs=2), jt.no_grad():
        yield


def _values(shape, seed=1):
    # Integral inputs keep both intermediates exact even for BF16.
    return np.random.default_rng(seed).integers(-5, 6, size=shape).astype(np.float32)


def _check(build, expected, width=None, gather=None, alias=False, tiled=False):
    jt.sync_all(True)
    before = jt.core._nvrtc_stats()
    with jt.log_capture_scope(log_v=0, log_vprefix="nvrtc_compiler=1000") as logs:
        result = build().sync(True)
    after = jt.core._nvrtc_stats()
    assert result.location() == "device" and after[3] > before[3]
    assert after[4] == before[4]
    if width:
        packs = [tuple(map(int, m.groups())) for line in logs
                 if (m := re.search(r"NVRTC pack (\d+) gather (\d+) alias (\d+) tiled (\d+)", line["msg"]))]
        assert any(w == width and (gather is None or bool(mask) == gather)
                   and (not alias or reused) and (not tiled or tile)
                   for w, mask, reused, tile in packs), packs
    np.testing.assert_array_equal(result.float32().numpy(), expected)


@pytest.mark.parametrize("dtype,width", [("float32", 4), ("float16", 8), ("bfloat16", 8)])
def test_alignment_changes_on_cached_launch(dtype, width):
    x, y = _values((128, 64)), _values((128, 72), 2)
    a, b = jt.array(x).cast(dtype), jt.array(y).cast(dtype)
    for offset in (0, 1, 8, 3):
        view = b[:, offset:offset + 64]
        _check(lambda: (a + view) * a, (x + y[:, offset:offset + 64]) * x,
               width, offset % width != 0)


@pytest.mark.parametrize("shape", [(32, 64), (3, 32, 64), (2, 7, 32, 64)])
def test_transposed_input(shape):
    x = _values(shape)
    y = _values(shape[:-2] + (64, 32), 2)
    axes = list(range(len(shape)))
    axes[-2:] = axes[-2:][::-1]
    a, b = jt.array(x), jt.array(y).transpose(*axes)
    _check(lambda: (a + b) * a, (x + y.transpose(axes)) * x, 4, True, tiled=True)


@pytest.mark.parametrize("shape,bias", [
    ((12, 64), (64,)), ((12, 64), (12, 1)),
    ((2, 17, 64), (2, 1, 64)), ((4, 16, 14, 14), (1, 16, 1, 1)),
    ((4, 16, 14, 14), (14, 14)), ((2, 17, 63), (1, 17, 1)),
])
def test_explicit_and_implicit_broadcast(shape, bias):
    x, y = _values(shape), _values(bias, 2)
    a, b = jt.array(x), jt.array(y)
    expanded = jt.broadcast(b, shape)
    for v in (b, expanded):
        _check(lambda: (a + v) * a, (x + y) * x)


def test_bfloat16_broadcast_uses_four_lane_span():
    x, y = _values((2, 8, 14, 14)), _values((1, 8, 1, 1), 2)
    a, b = jt.array(x).bfloat16(), jt.array(y).bfloat16()
    _check(lambda: (a + b) * a, (x + y) * x, 4, False)


def test_noncontiguous_broadcast_and_cast():
    x, y = _values((3, 8, 64)), _values((8, 128), 2)
    a = jt.array(x).bfloat16()
    b = jt.broadcast(jt.array(y).float16()[:, ::2], x.shape)
    _check(lambda: jt.maximum(a.float32() * b.float32() + a.float32(), 0.0).bfloat16(),
           np.maximum(x * y[:, ::2] + x, 0), 8, True)


def test_reversed_input_with_inserted_broadcast_axis():
    x, y = _values((8, 5, 14)), _values((8, 14), 2)
    a = jt.array(x)
    b = jt.broadcast(jt.array(y)[:, ::-1], x.shape, dims=[-2])
    _check(lambda: (a + b) * a, (x + y[:, None, ::-1]) * x)


def test_dying_input_reused_after_all_lane_reads():
    x, y, z = _values((512, 256)), _values((512, 257), 2), _values((512, 256), 3)
    a, b, c = jt.array(x), jt.array(y)[:, 1:], jt.array(z)

    def chain():
        tmp = (a + c).stop_fuse()
        tmp = tmp + b
        return tmp * c

    _check(chain, (x + z + y[:, 1:]) * z, 4, True, alias=True)


def test_tail_nonfinite_and_empty():
    x, y = _values((103,)), _values((104,), 2)
    y[[1, 8, -1]] = [np.nan, np.inf, -np.inf]
    a, b = jt.array(x), jt.array(y)[1:]
    _check(lambda: (a + b) * 2, (x + y[1:]) * 2, 4, True)
    empty = jt.array(np.empty((0, 14), dtype=np.float32))
    out = empty + jt.broadcast(jt.array(_values((14,))), (0, 14))
    assert tuple(out.sync(True).shape) == (0, 14)


def test_crossing_pack_with_offset_and_row_broadcast():
    x, y, z = _values((32, 14)), _values((32, 15), 2), _values((32, 1), 3)
    a, b, c = jt.array(x), jt.array(y)[:, 1:], jt.array(z)
    _check(lambda: (a + b) * c, (x + y[:, 1:]) * z, 4, True)
