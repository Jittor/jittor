"""Exercise standalone executor dispatch, not just the HIP launcher ABI."""
import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason="ROCm required")


@pytest.fixture(scope="module", autouse=True)
def load_precompiled():
    from jittor.backends.rocm.precompiled import install
    install()


def run(fn, expected, *, fast=True, tolerance=1e-5):
    before = jt.core._rocm_precompiled_launch_count()
    out = fn().sync()
    assert out.location() == "device"
    actual = out.float32().numpy() if str(out.dtype) == "bfloat16" else out.numpy()
    if np.asarray(expected).dtype.kind in "biu":
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance, equal_nan=True)
    if fast:
        assert jt.core._rocm_precompiled_launch_count() > before
    else:
        assert jt.core._rocm_precompiled_launch_count() == before
    return out


@jt.flag_scope(amp_reg=jt.amp_flags.keep_white)
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("size", [256, 259])
def test_float_elementwise(dtype, size):
    raw = np.linspace(.25, 2, size, dtype=np.float32)
    x = jt.array(raw).cast(dtype).sync()
    y = jt.array(raw[::-1].copy()).cast(dtype).sync()
    a = x.float32().numpy()
    b = y.float32().numpy()
    tolerance = {"float32": 1e-5, "float16": 2e-3, "bfloat16": 1e-2}[dtype]
    for op, oracle in [("exp", np.exp), ("log", np.log), ("sqrt", np.sqrt),
                       ("negative", np.negative), ("sin", np.sin), ("round", np.rint)]:
        run(lambda: jt.ops.unary(x, op), oracle(a), tolerance=tolerance)
    for op, oracle in [("add", np.add), ("subtract", np.subtract), ("multiply", np.multiply),
                       ("divide", np.divide), ("maximum", np.maximum), ("pow", np.power)]:
        run(lambda: jt.ops.binary(x, y, op), oracle(a, b), tolerance=tolerance)
    run(lambda: jt.ops.binary(x, y, "less"), a < b)
    run(lambda: jt.ops.unary(x, "isfinite"), np.isfinite(a))


@pytest.mark.parametrize("dtype", ["int32", "int64", "uint8", "bool"])
def test_integer_and_where(dtype):
    a = np.arange(259).astype(dtype)
    b = a[::-1].copy()
    if dtype == "int64":
        a += 2**40
        b += 2**40
    x, y = jt.array(a, dtype=dtype).sync(), jt.array(b, dtype=dtype).sync()
    c = (np.arange(a.size) % 3 == 0)
    cond = jt.array(c).sync()
    run(lambda: jt.ops.binary(x, y, "bitwise_xor"), a ^ b)
    run(lambda: jt.ops.unary(x, "bitwise_not"), ~a)
    run(lambda: jt.ops.binary(x, y, "greater"), a > b)
    run(lambda: jt.ops.binary(x, y, "logical_and"), np.logical_and(a, b))
    run(lambda: jt.ops.ternary(cond, x, y), np.where(c, a, b), tolerance=0)


def test_nonfinite_scalar_broadcast_and_offset():
    a = np.tile(np.array([np.nan, np.inf, -np.inf, -0., 0., 1., -2.], np.float32), 37)
    x = jt.array(a).sync()
    s = jt.array([2.]).sync()
    expanded = s.broadcast(x.shape).sync()
    run(lambda: jt.ops.binary(x, expanded, "maximum"), np.maximum(a, 2))
    run(lambda: jt.ops.unary(x, "isnan"), np.isnan(a))
    run(lambda: jt.ops.unary(x, "isinf"), np.isinf(a))
    view = x[1:].sync()
    run(lambda: jt.ops.unary(view, "negative"), -a[1:])
    # Mixed broadcast strides must be handled by the existing JIT.
    row = jt.array(np.arange(7, dtype=np.float32)).sync()
    matrix = x.reshape(37, 7).sync()
    run(lambda: matrix + row, a.reshape(37, 7) + np.arange(7), fast=False)


@pytest.mark.parametrize("axis", [1, 2])
def test_reduction(axis):
    a = np.linspace(.99, 1.01, 17*65*9, dtype=np.float32).reshape(17, 65, 9)
    x = jt.array(a).sync()
    for op, oracle in [("add", np.sum), ("maximum", np.max), ("minimum", np.min)]:
        run(lambda: jt.ops.reduce(x, op, [axis], False), oracle(a, axis=axis))
    if axis == 2:
        run(lambda: jt.ops.reduce(x, "multiply", [axis], False), np.prod(a, axis=axis))
    a[0, 0, 0] = np.nan
    x = jt.array(a).sync()
    run(lambda: jt.ops.reduce(x, "maximum", [axis], False), np.max(a, axis=axis))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int32", "int64"])
def test_narrow_and_integer_reduction(dtype):
    raw = (np.arange(17*65).reshape(17, 65) % 5 - 2).astype(np.float32)
    x = jt.array(raw, dtype=dtype).sync()
    a = raw.astype(dtype) if dtype.startswith("int") else raw
    run(lambda: jt.ops.reduce(x, "maximum", [1], False), np.max(a, axis=1))
    run(lambda: jt.ops.reduce(x, "minimum", [1], False), np.min(a, axis=1))
    if dtype.startswith("int"):
        run(lambda: jt.ops.reduce(x, "add", [1], False), np.sum(a, axis=1))
    else:
        with jt.flag_scope(amp_reg=jt.amp_flags.keep_reduce | 32):
            run(lambda: jt.ops.reduce(x, "add", [1], False), np.sum(a, axis=1))


def test_backward_and_capture():
    a = np.linspace(-1, 1, 259, dtype=np.float32)
    x = jt.array(a).sync()
    y = run(lambda: jt.ops.unary(x, "exp"), np.exp(a))
    dx = jt.grad(y.sum(), x).sync()
    np.testing.assert_allclose(dx.numpy(), np.exp(a), rtol=1e-5)
    assert dx.location() == "device"
    with jt.no_grad():
        assert jt.core.graph_capture_supported()
        jt.sync_all(True)
        assert jt.core.graph_capture_begin()
        try:
            before = jt.core._rocm_precompiled_launch_count()
            result = jt.ops.unary(x, "negative").sync()
            assert jt.core._rocm_precompiled_launch_count() > before
        finally:
            graph = jt.core.graph_capture_end()
        assert graph, jt.core.graph_capture_refusal()
        try:
            for values in (a, a + 3):
                x._copy_into(jt.array(values).sync())
                jt.core.graph_launch(graph)
                jt.sync_all(True)
                np.testing.assert_array_equal(result.numpy(), -values)
        finally:
            jt.core.graph_release(graph)


@jt.flag_scope(amp_reg=jt.amp_flags.keep_white)
def test_fp16_exp_log_sqrt_zero_ulp_parity_with_jit():
    import subprocess
    from jittor.backends.rocm import precompiled

    assert precompiled._module is not None
    readelf = subprocess.run(
        ["readelf", "-d", precompiled._module.__file__],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "libamdhip64.so" in readelf or "libgalaxyhip.so" in readelf

    bits = np.arange(0, 65536, dtype=np.uint16)
    vals = bits.view(np.float16)
    finite_pos = vals[np.isfinite(vals) & (vals > 0)]
    x_pos = jt.array(finite_pos).sync()
    x_all = jt.array(vals[np.isfinite(vals)]).sync()
    for op, inp in [("exp", x_all), ("log", x_pos), ("sqrt", x_pos)]:
        before = jt.core._rocm_precompiled_launch_count()
        pre_out = jt.ops.unary(inp, op).sync()
        assert jt.core._rocm_precompiled_launch_count() > before
        # Fuse with +0 to force the ROCm hipcc/HIPRTC JIT kernel for 0-ULP comparison.
        jit_out = jt.ops.unary(inp + jt.float16(0), op).sync()
        pre_u16 = pre_out.numpy().view(np.uint16)
        jit_u16 = jit_out.numpy().view(np.uint16)
        pre_nan = np.isnan(pre_out.numpy())
        jit_nan = np.isnan(jit_out.numpy())
        np.testing.assert_array_equal(pre_nan, jit_nan)
        np.testing.assert_array_equal(pre_u16[~pre_nan], jit_u16[~jit_nan])
