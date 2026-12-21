"""Exercise the fused HIPRTC path in fresh processes (not an in-memory JIT hit)."""

import json

import pytest

import jittor as jt
from _helpers.child_process import run_child_script

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason="ROCm required")


SCRIPT = r'''
import json
import numpy as np
import jittor as jt

jt.flags.use_cuda = 1
jt.flags.backend_fallback = "error"
jt.flags.cuda_kernel_math = "strict"
jt.flags.jit_tier = "1"
assert jt.core._nvrtc_stats()[0] == 1

with jt.no_grad():
    before = jt.core._nvrtc_stats()
    results = []
    for dtype in ("float32", "float16", "bfloat16", "int32", "int64", "bool"):
        a = np.resize(np.arange(-13, 14), (31, 67))
        b = np.resize(np.arange(1, 8), a.shape)
        x = jt.array(a).cast(dtype)
        y = jt.array(b).cast(dtype)
        jt.sync([x, y], True)
        prior = jt.core._nvrtc_stats()[3]
        if dtype == "bool":
            out = jt.ternary(x, y, x) * y
            expected = a.astype(bool) & b.astype(bool)
        else:
            out = jt.ternary(x > y, x + y, x - y)
            expected = np.where(a > b, a + b, a - b)
        out.sync()
        assert out.location() == "device"
        if jt.flags.use_nvrtc:
            assert jt.core._nvrtc_stats()[3] > prior, dtype
        if dtype == "bfloat16":
            out = out.float32()
        np.testing.assert_array_equal(out.numpy(), expected)
        results.append(dtype)

    # Edge cases and scalar broadcast, including the packed and tail paths.
    a = np.resize(np.array([0., -0., 1., -2., np.inf, -np.inf, np.nan,
                            np.nextafter(np.float32(0), np.float32(1)),
                            np.finfo(np.float32).tiny], dtype=np.float32), (1027,))
    x = jt.array(a)
    x.sync()
    out = (x * 2.).abs()
    out.sync()
    assert out.location() == "device"
    np.testing.assert_array_equal(out.numpy(), np.abs(a * np.float32(2)))

    # Packed output stores with broadcast, nonunit inner stride and odd rows.
    # Run different layouts through the same launch ABI, including a scalar tail.
    for columns in (64, 67):
        a = np.arange(31 * columns, dtype=np.float32).reshape(31, columns) / 16
        b = np.arange(columns, dtype=np.float32).reshape(1, columns)
        row = jt.array(b).expand(31, columns)
        x = jt.array(a.T.copy()).transpose(0, 1)
        jt.sync([x, row], True)
        prior = jt.core._nvrtc_stats()[3]
        out = (x + row + 0.5).abs()
        out.sync()
        if jt.flags.use_nvrtc:
            assert jt.core._nvrtc_stats()[3] > prior
        assert out.location() == "device"
        np.testing.assert_array_equal(out.numpy(), np.abs(a + b + 0.5))

    # Compare expanded eligibility against the exact hipcc result in the
    # disabled process, including IEEE special values and signed-zero ties.
    signatures = {}

    def check_dispatch(name, create, *, expect_hiprtc=True):
        prior = jt.core._nvrtc_stats()
        outputs = create()
        jt.sync(outputs, True)
        after = jt.core._nvrtc_stats()
        if jt.flags.use_nvrtc:
            if expect_hiprtc:
                assert after[3] > prior[3], name
            else:
                assert after[3] == prior[3], name
            assert after[4] == prior[4], name
        signatures[name] = []
        for out in outputs:
            assert out.location() == "device", name
            a = (out.float32() if str(out.dtype) == "bfloat16" else out).numpy().copy()
            if a.dtype in (np.dtype('float32'), np.dtype('float16')):
                # NaN payloads are immaterial; preserve all other bits.
                a[np.isnan(a)] = a.dtype.type(np.nan)
            signatures[name].append(a.tobytes().hex())

    fp = np.resize(np.array([np.nan, np.inf, -np.inf, -0., 0., -0.5, 0.5, -3., 2.,
                             np.finfo(np.float32).tiny, 1e20], dtype=np.float32), (7, 20))
    x = jt.array(fp)
    y = jt.array(np.resize(np.array([0., 3., 2., -3., -0., 0.5, -2.], dtype=np.float32), fp.shape))
    jt.sync([x, y], True)
    check_dispatch("trigonometry", lambda: [(x * 0.5).sin() - (x * 0.5).cos()])
    check_dispatch("fp32_math", lambda: [(x.abs().sqrt().tanh() + x.sigmoid()).log1p().erf()])
    check_dispatch("max_nan_and_signed_zero", lambda: [x.maximum(y)])
    check_dispatch("min_nan_and_signed_zero", lambda: [x.minimum(y)])
    check_dispatch("strict_pow", lambda: [x ** y])
    check_dispatch("mixed_where", lambda: [jt.ternary(jt.isnan(x) | jt.isinf(x), 7, x)])
    for dtype in ("float16", "bfloat16"):
        half = x.cast(dtype)
        half.sync()
        check_dispatch("classify_" + dtype, lambda: [
            jt.isnan(half), jt.isinf(half), jt.isfinite(half),
            jt.ternary(jt.isfinite(half), half.float32(), 0.),
        ])

    # Native half intrinsics and FP32 opmath must each match the hipcc
    # table, including vector tails. Widen the results only after sync so
    # the narrow operation itself is exercised as a HIPRTC kernel.
    for dtype in ("float16", "bfloat16"):
        a = np.resize(np.array([0., -0., 1., -1., .125, -.75, 3., -8.,
                                0.00006103515625, np.inf, -np.inf, np.nan],
                               dtype=np.float32), (7, 19))
        h = jt.array(a).cast(dtype).sync()
        with jt.flag_scope(amp_reg=jt.amp_flags.keep_white):
            for name in ("exp", "log", "sqrt", "log1p", "sin", "asin", "sinh", "asinh",
                         "cos", "acos", "cosh", "acosh", "tan", "atan", "tanh", "atanh",
                         "erf", "erfinv", "round", "floor", "ceil"):
                def narrow_math():
                    out = getattr(h, name)()
                    assert str(out.dtype) == dtype
                    return [out]
                check_dispatch(dtype + "_" + name, narrow_math)
        check_dispatch(dtype + "_cross_half", lambda: [
            h.cast("bfloat16" if dtype == "float16" else "float16")])

    for dtype in ("int32", "int64"):
        a = np.resize(np.array([0, 1, 3, 8, 127, 255], dtype=dtype), (7, 20))
        b = np.resize(np.array([0, 1, 4, 2, 3], dtype=dtype), a.shape)
        lhs, rhs = jt.array(a), jt.array(b)
        jt.sync([lhs, rhs], True)
        check_dispatch("shifts_" + dtype, lambda: [(lhs << rhs) ^ (lhs >> rhs)])

    v = np.resize(np.array([0, -1, 256, 2**40 + 19, -(2**50), 2**63 - 1, -2**63], dtype=np.int64), (7, 19))
    ints = jt.array(v, dtype="int64")
    ints.sync()
    check_dispatch("mixed_ints", lambda: [
        jt.ternary((ints < 256) & ints.bool(), ints.maximum(-100), ints.minimum(1)) % 256,
    ])
    narrow = jt.array(np.resize(np.array([0, 254, 255], dtype=np.uint8), v.shape))
    narrow.sync()
    check_dispatch("narrow_cast", lambda: [narrow.int32()])
    # hipcc can carry the promoted int temporary through the fusion instead
    # of narrowing it to uint8 before the cast. Keep that case on hipcc.
    check_dispatch("narrow_arithmetic_fallback", lambda: [(narrow + 3).int32()], expect_hiprtc=False)
    # The generated coordinates must use the current shape on a cache hit.
    # Include both vectorized rows and odd-width rows, with two outputs.
    for shape in ((7, 20), (9, 19), (2, 4)):
        def indices():
            i, j = jt.index(shape, dtype="int32")
            return [i.int64() * 1000 + j, j + 100]
        check_dispatch("index" + str(shape), indices)

    # Step capture requests compile_shapes for high-rank strided operands.
    # Reuse the same op topology with different extents and a zero-stride axis.
    with jt.flag_scope(auto_compile_shapes_rank=4):
        for shape in ((2, 7, 3, 12), (2, 11, 4, 8)):
            a = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) * 0.25
            bias = jt.array(np.arange(shape[1], dtype=np.float32).reshape(1, -1, 1, 1)).expand(shape)
            src = jt.array(a)
            jt.sync([src, bias], True)
            check_dispatch("shape_specialized" + str(shape), lambda: [src + bias])

    # Distinct shape-specialized graph keys can generate exactly the same
    # shape-independent device program. Reuse the image, but keep each launch
    # plan and runtime scalar arguments independent.
    for n in (113, 137):
        a = np.arange(n, dtype=np.float32) / 16
        x = jt.array(a)
        x.sync()
        prior = jt.core._nvrtc_stats()
        out = ((x + float(n)) * x).ceil()
        out.compile_options = {"compile_shapes": 1}
        out.sync()
        after = jt.core._nvrtc_stats()
        assert out.location() == "device"
        np.testing.assert_array_equal(out.numpy(), np.ceil((a + n) * a))
        if jt.flags.use_nvrtc:
            assert after[3] > prior[3]
            if n == 137:
                assert after[1] == prior[1], "identical HIPRTC source recompiled"
                assert after[2] > prior[2], "identical HIPRTC image not reused"

    # Submit distinct fused graphs together to exercise compile-worker concurrency.
    x = jt.array(np.arange(1027, dtype=np.float32) / 1024)
    x.sync()
    outputs = []
    for n in range(1, 9):
        y = x
        for _ in range(n):
            y = y * x + x
        outputs.append(y.abs())
    jt.sync(outputs, True)
    a = np.arange(1027, dtype=np.float32) / 1024
    expected = a
    for y in outputs:
        expected = expected * a + a
        assert y.location() == "device"
        np.testing.assert_array_equal(y.numpy(), np.abs(expected))

    # A fused reduction cannot use HIPRTC, but its JIT_rocm source marker
    # must not cause a miss of the dual host/device HIP precompiled header.
    from pathlib import Path
    src = jt.array(np.arange(17 * 29, dtype=np.float32).reshape(17, 29))
    src.sync()
    out = (src * src).sum(dim=1)
    out.compile_options = {"cuda_thread_num": 128}
    out.sync()
    assert out.location() == "device"
    np.testing.assert_array_equal(out.numpy(), (np.arange(17 * 29, dtype=np.float32)
                                               .reshape(17, 29) ** 2).sum(axis=1))
    if jt.flags.use_jit_pch:
        jit_dir = Path(jt.compiler.cache_path) / "jit"
        reductions = []
        for source in jit_dir.glob("*.cc"):
            text = source.read_text()
            if "#define JIT_rocm 1" in text and "_reduce " in text:
                key = source.with_suffix(".so.key")
                if key.is_file():
                    reductions.append(key.read_text().splitlines()[0])
        assert reductions, "no ROCm fused reduction compilation found"
        assert any("-Xarch_device --include=" in cmd and
                   "-Xarch_host --include=" in cmd for cmd in reductions), reductions

    # Unsupported reduction/reindex and CodeOp must still execute on ROCm.
    x = jt.array(np.arange(257, dtype=np.float32))
    x.sync()
    np.testing.assert_array_equal(x.reindex([129], ["i0*2"]).numpy(), np.arange(0, 257, 2))
    assert x.sum().item() == 32896
    code_before = jt.core._nvrtc_code_stats()
    out = jt.code(x.shape, x.dtype, [x], cuda_src="""
        __global__ __launch_bounds__(256) void copy_it(@ARGS_DEF) {
            @PRECALC
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < in0_shape0) @out(i) = @in0(i);
            return;
        }
        copy_it<<<2, 256>>>(@ARGS);
    """)
    out.sync()
    assert out.location() == "device"
    np.testing.assert_array_equal(out.numpy(), np.arange(257, dtype=np.float32))
    assert jt.core._nvrtc_code_stats() == code_before
    after = jt.core._nvrtc_stats()
    print("HIPRTC_RESULT:" + json.dumps({"before": before, "after": after, "dtypes": results,
                                        "signatures": signatures}))
'''


def _run(tmp_path, enabled):
    result = run_child_script(
        SCRIPT,
        env={"JT_USE_NVRTC": str(int(enabled)), "JT_USE_PARALLEL_OP_COMPILER": "8",
             "JT_BUILD_CACHE_NAME": "hiprtc_test_" + tmp_path.parent.name + "_" + tmp_path.name,
             "JITTOR_HOME": str(tmp_path / "cache")},
        directory=tmp_path, without_torch_mode=True, timeout=1800, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    record = next(line for line in result.stdout.splitlines() if line.startswith("HIPRTC_RESULT:"))
    return json.loads(record.split(":", 1)[1])


def test_hiprtc_cold_warm_and_disabled(tmp_path):
    cold = _run(tmp_path, True)
    warm = _run(tmp_path, True)
    disabled = _run(tmp_path, False)
    assert cold["after"][1] > cold["before"][1]
    assert warm["after"][2] > warm["before"][2]
    assert warm["after"][1] == warm["before"][1]
    assert cold["after"][3] > cold["before"][3]
    assert disabled["after"][1:4] == disabled["before"][1:4]
    for name, values in cold["signatures"].items():
        assert values == warm["signatures"][name], f"HIPRTC disk cache mismatch: {name}"
        assert values == disabled["signatures"][name], f"hipcc parity mismatch: {name}"


def test_hiprtc_graph_replay():
    with jt.no_grad(), jt.flag_scope(use_cuda=1, use_nvrtc=1, jit_tier="1",
                                     cuda_kernel_math="strict", backend_fallback="error"):
        cap = jt.capture_step(lambda x: ((x * 0.01).sin() + 2.).abs(), record=True)
        try:
            before = jt.core._nvrtc_stats()[3]
            import numpy as np
            results = []
            for i in range(6):
                a = np.arange(1027, dtype=np.float32) - i
                x = jt.array(a)
                x.sync()
                y = cap(x)
                y.sync()
                assert y.location() == "device"
                results.append((y, np.abs(np.sin(a * np.float32(0.01)) + 2.)))
            assert jt.core._nvrtc_stats()[3] > before
            assert cap.refused is None
            assert cap.stats['graph'] > 0, cap.graph_refused
            for y, expected in results:
                np.testing.assert_allclose(y.numpy(), expected, rtol=1e-6, atol=1e-7)
        finally:
            cap.invalidate()
