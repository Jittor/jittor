"""Exercise the nvcc path, including live metadata changes under one JIT key."""
from pathlib import Path

import numpy as np
import pytest

import jittor as jt
from _helpers.capability import require_accelerator

pytestmark = pytest.mark.cuda
DTYPES = ("float16", "bfloat16", "float32", "float64", "int32", "int64")


@pytest.fixture(autouse=True)
def cuda():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, use_nvrtc=0, jit_tier="1", no_fuse=0,
                       auto_convert_64_to_32=0, transpose_storage_view=1,
                       backend_fallback="error", auto_graph_replay=0):
        yield


def sources(report):
    return "\n".join(Path(row[1]).read_text() for row in report[1:]
                     if row[1].endswith(".cc") and Path(row[1]).is_file())


@pytest.mark.parametrize("dtype", DTYPES)
def test_transpose_bits(dtype):
    width = 2 if dtype == "bfloat16" else np.dtype(dtype).itemsize
    rng = np.random.default_rng(447)
    for shape, offset in [((128, 256), 0), ((72, 104), 0), ((67, 131), 0),
                          ((64, 128), 1), ((3, 64, 96), 0), ((2, 3, 64, 96), 0),
                          ((2, 2, 3, 40, 56), 0), ((2, 3, 37, 71), 1)]:
        count = int(np.prod(shape))
        raw = rng.integers(256, size=(count + offset, width), dtype=np.uint8)
        base = jt.reinterpret_view(jt.array(raw.ravel()).cuda(), (count + offset,), dtype)
        strides = tuple(s // width for s in raw[offset:].reshape(*shape, width).strides[:-1])
        x = base._strided_view(shape, strides, offset).sync()
        axes = (*range(len(shape)-2), len(shape)-1, len(shape)-2)
        v = x.transpose(axes).sync()
        assert not v._storage_is_contiguous()
        y = v.contiguous().sync()
        assert y.location() == "device" and y._storage_is_contiguous()
        bits = jt.reinterpret_view(y, (*y.shape, width), "uint8").numpy()
        np.testing.assert_array_equal(bits, raw[offset:].reshape(*shape, width).swapaxes(-3, -2))


@pytest.mark.parametrize("dtype", DTYPES)
def test_packs_tails_and_offset(dtype):
    for n, offset in [(32768, 0), (32771, 0), (32771, 1), (3, 0)]:
        data = (np.arange(n + offset, dtype=np.int32) % 11).astype("float32")
        x = jt.array(data).cast(dtype).sync()._strided_view((n,), (1,), offset).sync()
        with jt.profile_scope() as report:
            out = (x * x + x).sync()
        assert out.location() == "device"
        if n == 32768:
            src = sources(report)
            assert "uint4" in src and "jt_tail_start" in src
        expected = data[offset:] * data[offset:] + data[offset:]
        np.testing.assert_array_equal(out.float32().numpy(), expected)
        np.testing.assert_array_equal(x.float32().numpy(), data[offset:])


def test_empty_and_singleton():
    for shape in [(0, 37), (3, 0, 17), (3, 1, 37)]:
        x = jt.array(np.empty(shape, dtype="float32"))
        y = x.transpose((*range(len(shape)-2), len(shape)-1, len(shape)-2)).contiguous()
        assert tuple(y.sync().shape) == (*shape[:-2], shape[-1], shape[-2])


def test_fast_divmod_device():
    # Exhaust the Cartesian product of small values and all power-of-two
    # neighbours. Add the last quotient transitions for each divisor.
    limits = np.array([2**i+j for i in range(33) for j in (-1, 0, 1)
                       if 0 <= 2**i+j < 2**32], dtype=np.int64)
    d = np.unique(np.r_[np.arange(1, 1025), limits[(limits > 0) & (limits < 2**31)]])
    n = np.unique(np.r_[np.arange(1024), limits, 2**32-1-np.arange(1024)])
    edge = ((2**32-1)//d*d)[:, None] + np.arange(-1, 2)
    nums = np.c_[np.broadcast_to(n, (len(d), len(n))), edge % 2**32].ravel()
    ds = np.repeat(d, nums.size // d.size)
    magic = (2**32-1)//ds
    inputs = [jt.array(v.astype(np.int32)) for v in (nums, ds, magic)]
    result = jt.code((4, nums.size), "int32", inputs,
                     cuda_header='#include "codegen/opt/pass/cuda_fast_divmod.h"',
                     cuda_src=r"""
        __global__ void check_divmod(@ARGS_DEF) {
            @PRECALC
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= in0_shape0) return;
            int n = @in0(i), d = @in1(i);
            unsigned m = @in2(i);
            @out(0,i) = jt_cuda_div(unsigned(n), unsigned(d), m);
            @out(1,i) = jt_cuda_mod(unsigned(n), unsigned(d), m);
            @out(2,i) = jt_cuda_div(n, d, m);
            @out(3,i) = jt_cuda_mod(n, d, m);
        }
        check_divmod<<<(in0_shape0+255)/256,256>>>(@ARGS);
    """).sync()
    assert result.location() == "device"
    got = result.numpy()
    signed = nums.astype(np.int32).astype(np.int64)
    quot = np.sign(signed) * (np.abs(signed) // ds)
    for row, expected in zip(got, (nums//ds, nums % ds, quot, signed - quot*ds)):
        np.testing.assert_array_equal(row, expected.astype(np.int32))


def test_strided_decode():
    for shape in [(5, 17, 37), (3, 1, 41), (7, 23, 59)]:
        a = np.arange(np.prod(shape)*2, dtype=np.float32).reshape(*shape[:-1], -1)
        view = jt.array(a).sync()[..., ::2].sync()
        assert not view._storage_is_contiguous()
        with jt.profile_scope() as report:
            y = (view.contiguous() * 2 + 3).sync()
        np.testing.assert_array_equal(y.numpy(), a[..., ::2]*2+3)
        if shape[1] > 1:
            src = sources(report)
            assert "jt_cuda_div(" in src and "jt_cuda_mod(" in src


def test_broadcast_reindex_reduce_backward():
    a = np.arange(67*131, dtype=np.float32).reshape(67, 131) % 17
    b = np.arange(67, dtype=np.float32)[:, None] % 7
    x, bias = jt.array(a).start_grad(), jt.array(b).start_grad()
    jt.sync([x, bias])
    z = (x + bias).transpose(1, 0).contiguous()
    result = (z*z).sum(1)
    np.testing.assert_array_equal(result.numpy(), ((a+b)**2).sum(0))
    dx, db = jt.grad(result.sum(), [x, bias])
    np.testing.assert_array_equal(dx.numpy(), 2*(a+b))
    np.testing.assert_array_equal(db.numpy(), 2*(a+b).sum(1, keepdims=True))
    for shift in (0, 1):
        v = x.reindex((131, 67), ["i1", "i0" if not shift else "i0-1"], overflow_value=-3)
        ref = np.pad(a.T, ((shift, 0), (0, 0)), constant_values=-3)[:131]
        np.testing.assert_array_equal((v*3+1).numpy(), ref*3+1)


def test_vectorized_reindex_and_scalar_broadcast():
    a = np.arange(128*256, dtype=np.float32).reshape(128, 256) % 19
    x = jt.array(a).sync()
    with jt.profile_scope() as report:
        out = (x.reindex((256, 128), ["i1", "i0"])*3+1).sync()
    np.testing.assert_array_equal(out.numpy(), a.T*3+1)
    assert "jt_tile" in sources(report)
    # Same formula with an oversized output must retain the overflow check.
    overflow = x.reindex((257, 128), ["i1", "i0"])*3+1
    np.testing.assert_array_equal(overflow.numpy(), np.pad(a.T, ((0, 1), (0, 0)))*3+1)
    scalar = jt.array(np.array([7], dtype=np.float32)).sync()
    with jt.profile_scope() as report:
        z = (x + scalar.broadcast(x.shape)).sync()
    np.testing.assert_array_equal(z.numpy(), a+7)
    assert "jt_scalar_" in sources(report)


def test_warp_bank_permutations():
    for tile, width in ((32, 1), (32, 2), (32, 4), (32, 8), (64, 4), (64, 8)):
        for first in range(0, tile*tile//width, 32):
            for k in range(width):
                banks = set()
                for lane in range(first, first+32):
                    r, col = divmod(lane, tile//width)
                    xor = r ^ (col*width+k)
                    banks.add((xor ^ ((xor >> 5)*(width//2))) % 32)
                assert len(banks) == 32


def test_row_gap_reuse_and_fused_packed_copy():
    # Change only the live row stride and offset. The key must support
    # linear, padded and overlapping rows, including a negative row gap.
    storage = np.arange(4096, dtype=np.float32)
    x = jt.array(storage).sync()
    for stride in (74, 83, 17):
        view = x._strided_view((31, 37), (stride, 2), 1).sync()
        y = (view.contiguous() * 2 + 1).sync()
        indexes = 1 + np.arange(31)[:, None]*stride + 2*np.arange(37)
        np.testing.assert_array_equal(y.numpy(), storage[indexes]*2+1)
    data = storage.reshape(2, 4, 8, 64)
    view = x.reshape(data.shape).transpose(0, 2, 1, 3).sync()
    out = (view.contiguous() * 3 + 1).sync()
    np.testing.assert_array_equal(out.numpy(), data.swapaxes(1, 2)*3+1)
