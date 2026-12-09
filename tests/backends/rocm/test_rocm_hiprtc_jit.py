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
    print("HIPRTC_RESULT:" + json.dumps({"before": before, "after": after, "dtypes": results}))
'''


def _run(tmp_path, enabled):
    result = run_child_script(
        SCRIPT,
        env={"JT_USE_NVRTC": str(int(enabled)), "JT_USE_PARALLEL_OP_COMPILER": "8",
             "JT_BUILD_CACHE_NAME": "hiprtc_test_" + tmp_path.parent.name + "_" + tmp_path.name},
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
    assert disabled["after"][3] == disabled["before"][3]


def test_hiprtc_graph_replay():
    with jt.no_grad(), jt.flag_scope(use_cuda=1, use_nvrtc=1, jit_tier="1",
                                     cuda_kernel_math="strict", backend_fallback="error"):
        cap = jt.capture_step(lambda x: (x * x + x).abs(), record=True)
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
                results.append((y, np.abs(a * a + a)))
            assert jt.core._nvrtc_stats()[3] > before
            assert cap.refused is None
            assert cap.stats['graph'] > 0, cap.graph_refused
            for y, expected in results:
                np.testing.assert_array_equal(y.numpy(), expected)
        finally:
            cap.invalidate()
