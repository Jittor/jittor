"""Numerical and capture contracts for folded ACL pointwise operands."""
import operator

import numpy as np
import pytest

import jittor as jt
from _helpers import capability


@pytest.fixture(autouse=True)
def acl_device():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires an Ascend device")
    from jittor.backends.acl.kernels._soc import soc_name
    if not soc_name().startswith("Ascend910B"):
        pytest.skip("requires the Ascend 910B scalar kernels")
    with jt.flag_scope(use_cuda=1):
        before = jt.core.backend_fallback_count()
        yield
        jt.sync_all(True)
        assert jt.core.backend_fallback_count() == before


def check(result, ref, tol=0):
    result.sync()
    if result.numel():
        assert result.location() == "device"
    if str(result.dtype) == "bfloat16":
        result = result.float32()
    actual = result.numpy()
    assert actual.shape == np.shape(ref)
    np.testing.assert_allclose(actual, ref, atol=tol, rtol=tol)


OPS = (operator.add, operator.sub, operator.mul, operator.truediv, operator.lt,
       operator.le, operator.gt, operator.ge, operator.eq, operator.ne)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "int32", "int64", "bool"])
def test_scalar_operand_order(op, dtype):
    if dtype == "int64" and op is operator.truediv:
        # Jittor promotes this pair to float64. The 910B Div accepts the
        # descriptor but computes with narrower precision. Exercise the
        # existing explicit rejection in a child, including both orders.
        from _helpers.child_process import run_child_script
        result = run_child_script("""
import jittor as jt
with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
    x = jt.array([2**41 + 977, 7], dtype="int64").sync()
    for left in (True, False):
        scalar = jt.array(8, dtype="int64")
        y = scalar / x if left else x / scalar
        assert str(y.dtype) == "float64"
        try:
            y.sync()
        except RuntimeError as error:
            assert "RealDiv does not support output dtype float64" in str(error), error
        else:
            raise AssertionError("expected unsupported float64 division")
        del y, scalar
""", text=True, crash_isolated=True, without_torch_mode=True, name="acl_int64_div")
        assert result.returncode == 0, result.stdout + result.stderr
        return
    vals = np.array([1, 2, 4, 8, 16], np.int32)
    if dtype == "bool":
        vals = np.array([True, False, False, True, True])
    x = jt.array(vals, dtype=dtype)
    x.sync()
    number = 1 if dtype == "bool" else 4
    for left in (False, True):
        # Construct the constant inside the expression so its lifetime does
        # not force an output allocation at the fused boundary.
        scalar = jt.array(number, dtype=dtype)
        result = op(scalar, x) if left else op(x, scalar)
        del scalar
        with np.errstate(divide="ignore", invalid="ignore"):
            ref = op(number, vals.astype("int64")) if left else op(vals.astype("int64"), number)
        if dtype == "bool" and op in (operator.add, operator.sub, operator.mul):
            ref = ref.astype(bool)
        check(result, ref, 1e-6)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("op", OPS[:4])
def test_scalar_gradients(dtype, left, op):
    ref = np.array([1, 2, 4, 8], dtype=np.float32)
    x = jt.array(ref, dtype=dtype).start_grad()
    scalar = jt.array(4, dtype=dtype)
    y = op(scalar, x) if left else op(x, scalar)
    weight = np.array([2, -1, 4, -2], np.float32)
    grad = jt.grad((y * jt.array(weight, dtype=dtype)).sum(), x)
    if op is operator.add:
        derivative = np.ones_like(ref)
    elif op is operator.sub:
        derivative = -1 if left else 1
    elif op is operator.mul:
        derivative = 4
    else:
        derivative = -4 / ref**2 if left else 0.25
    check(grad, derivative * weight)


def test_division_ieee_values():
    x = np.array([0., -0., 1., -2., np.inf, -np.inf, np.nan,
                  np.finfo("float32").max], np.float32)
    for value in (8., 3., -8.):
        got = (jt.array(x) / value).numpy()
        ref = x / value
        np.testing.assert_array_equal(got, ref)
        np.testing.assert_array_equal(np.signbit(got[:2]), np.signbit(ref[:2]))


@pytest.mark.parametrize("shape,other", [
    ((2, 4, 8, 8), (1, 1, 8, 8)), ((3, 4, 5, 6), (1, 4, 1, 1)),
    ((7, 9), (9,)), ((2, 3, 4, 5), (2, 1, 4, 1))])
def test_broadcast_descriptors(shape, other):
    a = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) % 7 + 1
    b = np.arange(np.prod(other), dtype=np.float32).reshape(other) % 3 + 1
    x, y = jt.array(a), jt.array(b)
    for fn, ref in ((operator.add, a+b), (operator.sub, a-b), (operator.mul, a*b),
                    (operator.truediv, a/b), (operator.pow, a**b), (operator.floordiv, a//b),
                    (jt.maximum, np.maximum(a, b)), (jt.minimum, np.minimum(a, b)),
                    (operator.lt, a<b), (operator.ge, a>=b)):
        check(fn(x, y), ref, 1e-6)
    check(jt.where(y > 1, x, y), np.where(b > 1, a, b))
    check(jt.ternary(y > 1, x, y), np.where(b > 1, a, b))
    for op in (operator.and_, operator.or_, operator.xor):
        for dtype in ("int32", "int64", "bool"):
            check(op(x.cast(dtype), y.cast(dtype)), op(a.astype(dtype), b.astype(dtype)))


def test_explicit_axes_strides_and_shared_result():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    x = jt.array(a).transpose(1, 0)
    v = x.broadcast((4, 2, 3), dims=[1])
    ref = np.broadcast_to(a.T[:, None, :], (4, 2, 3))
    check(v * 2 + v, ref * 3)
    check(v, ref)
    check(v.sum(1), ref.sum(1))


def test_broadcast_of_strided_slice():
    data = np.arange(48, dtype=np.float32).reshape(4, 12)
    base = jt.array(data).sync()
    with jt.no_grad():
        sliced = base[:, 1::3].sync()
        assert list(sliced._storage_strides()) == [12, 3]
        expanded = sliced.broadcast((4, 3, 4), dims=[1])
        offset = np.arange(48, dtype=np.float32).reshape(4, 3, 4)
        ref = np.broadcast_to(data[:, None, 1::3], offset.shape)
        check(expanded + jt.array(offset), ref + offset)
        check(expanded.sum(1), ref.sum(1))
        check(expanded, ref)


def test_shared_scalar_and_broadcast_consumers():
    x = jt.array(np.arange(24, dtype=np.float32).reshape(4, 6))
    a = jt.array(4.)
    b = a.broadcast(x.shape)
    out = (b + x) * (x - b) + a
    check(out, (np.arange(24, dtype=np.float32).reshape(4, 6)**2 - 12))
    check(b, np.full((4, 6), 4.))
    check(b.sum(), np.array(96.).reshape(tuple(b.sum().shape)))
    check(b.broadcast((2, 4, 6)), np.full((2, 4, 6), 4.))
    # Neither compact input alone spans the target.
    check(jt.array(2.).broadcast((4, 6)) + jt.array(3.).broadcast((4, 6)), np.full((4, 6), 5.))


def test_high_rank_and_empty():
    shape = (2, 1, 2, 1, 2, 1, 2, 1, 2)
    x = np.arange(32, dtype=np.float32).reshape(shape)
    check(jt.array(x) / 8., x / 8.)
    check(jt.where(jt.array(x > 12), jt.array(x), jt.array(-x)), np.where(x > 12, x, -x))
    check(jt.empty((2, 0, 3)) + jt.array(1.), np.empty((2, 0, 3)))


@pytest.mark.parametrize("training", [False, True])
def test_scalar_device_graph(training):
    class Scale(jt.nn.Module):
        def execute(self, x):
            return (x / 8. + 2.) * 3.
    module = Scale()
    def step(x):
        y = module(x)
        return y, jt.grad((y * y).sum(), x)
    run = jt.capture_step(step) if training else jt.graph_replay(module)
    try:
        for i in range(10):
            host = np.arange(24, dtype=np.float32).reshape(3, 8) + i
            x = jt.array(host)
            expected = (host / 8. + 2.) * 3.
            if training:
                y, grad = run(x.start_grad())
                check(y, expected)
                check(grad, expected * .75)
            else:
                with jt.no_grad():
                    check(run(x), expected)
        assert run.stats["graph"] > 0
    finally:
        run.invalidate()


def test_shared_internal_scalar_launches():
    data = np.arange(32, dtype=np.float32).reshape(4, 8)
    x = jt.array(data).sync()
    def expression():
        constant = jt.array(4.)
        expanded = constant.broadcast(x.shape)
        return (x - expanded) * (x + expanded)
    with jt.no_grad(), jt.log_capture_scope(log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
        result = expression().sync()
    check(result, data**2 - 16)
    launches = [entry["msg"] for entry in logs if "ACL sequence launch" in entry["msg"]]
    assert sum("binary scalar" in message for message in launches) == 2, launches
    assert not any("array" in message or "broadcast_to" in message for message in launches), launches


def test_int64_scalar_comparisons_preserve_low_bits():
    limit = (1 << 52) + 13
    host = np.array([limit-1, limit, limit+1], dtype=np.int64)
    x = jt.array(host, dtype="int64").sync()
    for func in OPS[4:]:
        check(func(x, jt.array(limit, dtype="int64")), func(host, limit))
        check(func(jt.array(limit, dtype="int64"), x), func(limit, host))


def test_unit_numerator_preserves_device_division():
    bits = np.array([0, 0x80000000, 1, 0x007fffff, 0x00800000, 0x00ffffff,
                     0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000,
                     0x40400000, 0xc0800000], np.uint32)
    x = jt.array(bits.view(np.float32)).sync()
    full = jt.array(np.ones(bits.size, np.float32)).sync()
    expected = (full / x).numpy()
    with jt.log_capture_scope(log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
        actual = (1. / x).numpy()
    np.testing.assert_array_equal(actual, expected)
    finite = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[finite].view(np.uint32), expected[finite].view(np.uint32))
    assert any("ACL sequence launch binary scalar" in entry["msg"] for entry in logs)


def test_one_broadcast_with_pointwise_and_reduce_consumers():
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    def expression(tensor):
        expanded = jt.array(2.).broadcast((3, 4))
        return tensor * expanded + expanded.sum(0)
    check(expression(jt.array(x)), 2*x + 6)


def test_complex_broadcast_keeps_storage_layout():
    x = np.arange(12, dtype=np.float32).reshape(3, 4).astype(np.complex64) + 2.j
    y = np.array([[1.j, 2, 3-2.j, -1+4.j]], np.complex64)
    check(jt.array(x) * jt.array(y), x*y)
