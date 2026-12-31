"""Native ACL complex64 Add/Sub, including cotangent accumulation."""

import ctypes
import operator

import jittor as jt
import numpy as np
import pytest

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def _acl():
    require_accelerator("acl")
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1), forbid_backend_fallbacks():
        yield


def _values(shape, seed):
    rng = np.random.default_rng(seed)
    return np.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=np.complex64)


def _check(result, expected):
    assert str(result.dtype) == "complex64"
    got = result.numpy()
    # Compare lanes separately so a NaN in one cannot hide a broken other lane.
    np.testing.assert_array_equal(got.real, expected.real)
    np.testing.assert_array_equal(got.imag, expected.imag)


@pytest.mark.parametrize("op", [operator.add, operator.sub])
@pytest.mark.parametrize("left,right", [
    ((257,), (257,)),
    ((2, 3, 4, 5), (2, 3, 4, 5)),
    ((2,) * 8, (2,) * 8),
    ((4, 1), (1, 5)),
    ((), (4, 5)),
    ((2, 1, 2, 1, 3, 1, 4), (1, 3, 1, 2, 1, 2, 1)),
    ((0, 4), (0, 4)),
])
def test_complex_binary(op, left, right):
    a, b = _values(left, 1), _values(right, 2)
    with jt.no_grad():
        x, y = jt.array(a), jt.array(b)
        jt.sync([x, y])
        _check(op(x, y), op(a, b))


@pytest.mark.parametrize("op", [operator.add, operator.sub])
def test_complex_views(op):
    a, b = _values((5, 4), 3), _values((4, 10), 4)
    with jt.no_grad():
        u, v = jt.array(a), jt.array(b)
        jt.sync([u, v])
        x, y = u.transpose(0, 1), v[:, 1::2]
        jt.sync([x, y])
        assert not x._storage_is_contiguous()
        assert not y._storage_is_contiguous()
        assert y._storage_offset() == 1
        _check(op(x, y), op(a.T, b[:, 1::2]))
        _check(op(y, x), op(b[:, 1::2], a.T))
        # Dense, same shape, distinct nonzero offsets on the flat path.
        p, q = v[1:3], v[2:4]
        jt.sync([p, q])
        assert p._storage_is_contiguous() and q._storage_is_contiguous()
        assert (p._storage_offset(), q._storage_offset()) == (10, 20)
        _check(op(p, q), op(b[1:3], b[2:4]))


@pytest.mark.parametrize("op", [operator.add, operator.sub])
def test_nonfinite_lanes(op):
    a = np.array([complex(np.nan, 2), complex(3, np.inf), complex(-np.inf, 7)], np.complex64)
    b = np.array([1 - 4j, 2 + 5j, -6j], np.complex64)
    _check(op(jt.array(a), jt.array(b)), op(a, b))


@pytest.mark.parametrize("op", [operator.add, operator.sub])
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_real_operand(op, reverse):
    x = jt.array(_values((7, 13), 5))
    y = jt.array(np.arange(91, dtype=np.float32).reshape(7, 13))
    with pytest.raises(RuntimeError, match="matching complex64"):
        lhs, rhs = (y, x) if reverse else (x, y)
        op(lhs, rhs).sync()


@pytest.mark.parametrize("code,op", [(2, operator.add), (3, operator.sub)])
def test_direct_eager_binary(code, op):
    a, b = _values((3, 1), 7), _values((3, 5), 8)
    with jt.no_grad(), jt.flag_scope(lazy_execution=0):
        x, y = jt.array(a), jt.array(b)
        jt.sync([x, y])
        _check(jt.core._cuda_eager_binary(x, y, code), op(a, b))


def test_neg_and_unfused_linear_chain():
    a, b = _values((3, 9), 9), _values((3, 9), 10)
    lib = ctypes.CDLL(jt.core.__file__)
    previous = lib.jt_acl_ascendc_enabled()
    try:
        lib.jt_acl_ascendc_set_enabled(0)
        with jt.no_grad(), jt.flag_scope(lazy_execution=0):
            x = jt.array(a).sync()
            _check(jt.core._cuda_eager_unary(x, 10), -a)
        with jt.flag_scope(lazy_execution=1):
            x, y = jt.array(a), jt.array(b)
            _check(-x[:, 1::2], -a[:, 1::2])
            _check(-(x + y) - y, -(a + b) - b)
    finally:
        lib.jt_acl_ascendc_set_enabled(previous)


def test_large_float_pair_sum_avoids_padded_aiv_rows():
    lib = ctypes.CDLL(jt.core.__file__)
    launches = lib.jt_acl_ascendc_fused_count
    launches.restype = ctypes.c_int64
    a = np.arange(2 << 20, dtype=np.float32).reshape(-1, 2)
    with jt.no_grad(), jt.flag_scope(lazy_execution=1, auto_graph_replay=0):
        x = jt.array(a).sync()
        for _ in range(5):
            (x + x).sum(1).sync()
        before = launches()
        np.testing.assert_array_equal((x + x).sum(1).numpy(), (a + a).sum(1))
        assert launches() == before


def test_complex_fanout_grad():
    shape = (17, 31)
    with jt.enable_grad():
        x = jt.array(_values(shape, 6))
        x.start_grad()
        # Four distinct consumers each return a complex cotangent through Add.
        # Integral weights keep every accumulation order exactly representable.
        losses = [((x + jt.array(_values(shape, i))).real * w).sum()
                  for i, w in enumerate((1., 2., 4., 8.))]
        grad = jt.grad((losses[0] + losses[1]) + (losses[2] + losses[3]), x)
        _check(grad, np.full(shape, 15, dtype=np.complex64))


def test_linear_chain_one_ascendc_launch():
    from jittor.backends.acl.kernels._soc import soc_name

    if soc_name().startswith("Ascend310"):
        pytest.skip("AscendC fusion requires 910B/950")
    lib = ctypes.CDLL(jt.core.__file__)
    launches = lib.jt_acl_ascendc_fused_count
    nodes = lib.jt_acl_ascendc_fused_node_count
    launches.restype = nodes.restype = ctypes.c_int64
    if not lib.jt_acl_ascendc_enabled():
        pytest.skip("AscendC fusion disabled")
    inputs = [_values((128, 257), i) for i in range(5)]
    a, b, c, d, e = inputs
    expected = (a + b) - (c + d) + (-e)
    with jt.no_grad(), jt.flag_scope(lazy_execution=1, auto_graph_replay=0):
        a, b, c, d, e = map(jt.array, inputs)
        jt.sync([a, b, c, d, e])
        # The default JIT threshold is four hits. Measure only the warmed call.
        for _ in range(4):
            ((a + b) - (c + d) + (-e)).sync()
        before = launches(), nodes()
        _check((a + b) - (c + d) + (-e), expected)
        assert (launches() - before[0], nodes() - before[1]) == (1, 5)
