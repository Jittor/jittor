"""Parallel op compilation must keep waking up after `jit_key_mapper` saturates."""

import re
import pytest

from _helpers.capability import check_accelerator
from _helpers.child_process import run_child_script


GENERATION_PROBE_PROGRAM = r"""
import jittor as jt
import jittor_utils

probe = jittor_utils.compile_module(r'''
#include "bindings/pyjt/py_converter.h"
#include "core/op.h"
namespace jittor {
// @pyjt(verify_saturated_generation)
void verify_saturated_generation() {
    const int saved_limit = jit_cache_size;
    struct RestoreCacheLimit {
        int saved;
        ~RestoreCacheLimit() { jit_cache_size = saved; }
    } guard{saved_limit};
    jit_cache_size = 4;

    uint64_t prev_gen = jit_key_mapper_publish_generation();
    for (int i = 0; i < 12; ++i) {
        const string key = "__jit_test_pc_gen_sat_" + S(i);
        publish_jit_key_mapping(key, key);
        const uint64_t next_gen = jit_key_mapper_publish_generation();
        CHECKop(next_gen,==,prev_gen + 1);
        CHECKop(jit_key_mapper.size(),<=,(size_t)4);
        prev_gen = next_gen;
    }
    CHECKop(jit_key_mapper.size(),==,(size_t)4);
}
}
''', jt.compiler.cc_flags + " " + jt.compiler.opt_flags)

with jt.flag_scope(jit_tier="1", use_nvrtc=0):
    probe.verify_saturated_generation()
print("SATURATED_GEN_OK", flush=True)
"""


WAKEUP_PROGRAM = r"""
import json
import numpy as np
import jittor as jt

USE_CUDA = {use_cuda}

with jt.flag_scope(
    use_cuda=USE_CUDA,
    backend_fallback="error",
    jit_cache_size=4,
    use_parallel_op_compiler=16,
    use_nvrtc=0,
    jit_tier="1",
    auto_flush_ops=0,
    async_flush_ops=0,
):
    x_np = np.arange(16, dtype=np.float32)
    x = jt.array(x_np)
    x.sync(True)

    # 1. Saturate `jit_key_mapper` at capacity 4.
    for i in range(6):
        with jt.flag_scope(compile_options={{"FLAGS: -DPC_SAT_FILL_%d=1 " % i: 1}}):
            y = (x + float(i)).sin() * 2.0
            y.sync(True)

    # 2. Push `not_compile_window` strictly past `quiet_window` (10000 segments)
    #    using cached segments while `jit_key_mapper.size()` stays pinned at 4.
    with jt.flag_scope(compile_options={{"FLAGS: -DPC_SAT_FILL_5=1 ": 1}}):
        for _ in range(110):
            outs = [(x + 5.0).sin() * 2.0 for _ in range(100)]
            jt.sync(outs, True)

    # 3. Compile one new fused op while quiet. With LOGvv enabled synchronously
    #    on parallel_compiler.cc and fused_op.cc, verify the quiet window skipped
    #    parallel scanning and execution fell back to FusedOp::execute_fused_prepared (which
    #    advances the publication generation even though size() stays 4).
    print("=== WAKEUP_OP_BEGIN ===", flush=True)
    with jt.flag_scope(
        log_v=0,
        log_vprefix="parallel_compiler.cc=10,fused_op.cc=10",
        log_sync=1,
        log_silent=0,
    ):
        with jt.flag_scope(compile_options={{"FLAGS: -DPC_SAT_WAKE=1 ": 1}}):
            w = (x + 1.0).cos() * 3.0
            w.sync(True)
    print("=== WAKEUP_OP_END ===", flush=True)
    np.testing.assert_allclose(w.numpy(), np.cos(x_np + 1.0) * 3.0, rtol=1e-5, atol=1e-5)

    # 4. The immediately following batch must observe the bumped generation,
    #    wake up `parallel_compile_all_ops`, and compile all 12 distinct fused
    #    ops in parallel.
    print("=== PARALLEL_BATCH_BEGIN ===", flush=True)
    with jt.flag_scope(
        log_v=0,
        log_vprefix="parallel_compiler.cc=10,fused_op.cc=10",
        log_sync=1,
        log_silent=0,
    ):
        outs = []
        for i in range(12):
            with jt.flag_scope(compile_options={{"FLAGS: -DPC_SAT_BATCH_%d=1 " % i: 1}}):
                outs.append((x + float(i)).sin() + (x * 2.0).cos())
        jt.sync(outs, True)
    print("=== PARALLEL_BATCH_END ===", flush=True)

    for i, out in enumerate(outs):
        expected = np.sin(x_np + float(i)) + np.cos(x_np * 2.0)
        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5, atol=1e-5)
    assert jt.core.backend_fallback_count() == 0

    print("RESULT_JSON:" + json.dumps({{"ok": True, "count": len(outs)}}), flush=True)
"""


def _slice_section(output: str, begin: str, end: str) -> str:
    assert begin in output, f"Missing marker {begin!r} in output:\n{output[-2000:]}"
    assert end in output, f"Missing marker {end!r} in output:\n{output[-2000:]}"
    after_begin = output.split(begin, 1)[1]
    assert end in after_begin, f"Marker {end!r} did not follow {begin!r}"
    return after_begin.split(end, 1)[0]


def test_publish_generation_monotonic_when_jit_cache_saturated():
    proc = run_child_script(
        GENERATION_PROBE_PROGRAM,
        without_torch_mode=True,
        timeout=180,
        merge_stderr=True,
    )
    output = proc.stdout.decode("utf-8", "replace")
    assert proc.returncode == 0, output[-3000:]
    assert "SATURATED_GEN_OK" in output, output[-3000:]


@pytest.mark.parametrize("use_cuda", [0, 1])
def test_parallel_compiler_wakes_up_when_jit_cache_is_saturated(use_cuda):
    if use_cuda and not check_accelerator("cuda").enabled:
        pytest.skip("requires CUDA")
    proc = run_child_script(
        WAKEUP_PROGRAM.format(use_cuda=use_cuda),
        without_torch_mode=True,
        timeout=240,
        merge_stderr=True,
    )
    output = proc.stdout.decode("utf-8", "replace")
    assert proc.returncode == 0, output[-3000:]
    assert "RESULT_JSON:" in output, output[-3000:]

    wakeup = _slice_section(output, "=== WAKEUP_OP_BEGIN ===", "=== WAKEUP_OP_END ===")
    assert "Jit op key not found:" in wakeup, (
        "Expected execution-path cache miss during quiet window:\n" + wakeup[-2000:]
    )
    assert "Total number of op needs compile" not in wakeup, (
        "Quiet window was not active before wakeup op:\n" + wakeup[-2000:]
    )
    if use_cuda:
        assert "JIT_cuda:1" in wakeup, (
            "Expected CUDA kernel key during CUDA wakeup run:\n" + wakeup[-2000:]
        )

    batch = _slice_section(output, "=== PARALLEL_BATCH_BEGIN ===", "=== PARALLEL_BATCH_END ===")
    match = re.search(r"Total number of op needs compile\s+(\d+)\b", batch)
    assert match is not None and int(match.group(1)) == 12, (
        "parallel_compile_all_ops stayed stalled after jit_key_mapper saturation:\n"
        + batch[-2000:]
    )
