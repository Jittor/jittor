"""Regression tests for PreparedCodeEntryCache (global + unified TLS + clear_gen
invalidation + CodeEntrySlot disjointness + NVRTC/NVCC eligibility), hoisted
resident storage-view fast path (with eager_storage_views=0), and streamlined
try_run_single_cuda_op_fast (VarPtrBatch + OptionalExecScopes + BF16/FP32
precompiled paths + <=0 B CUDA peak VRAM delta)."""

import gc
import numpy as np
import pytest


_CODE_OP_PROBE = r"""
#pragma once
#include "core/var.h"
#include "core/var_holder.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
namespace jittor {
// @pyjt(intern_code_op)
bool intern_code_op(VarHolder* out) {
    Op* op = out->var->input();
    if (!op) return false;
    auto* cop = dynamic_cast<CodeOp*>(op);
    if (!cop) return false;
    if (!cop->cuda_src.empty()) {
        cop->prepared_cuda_source = &code_source_token(cop->cuda_header, cop->cuda_src);
    }
    if (!cop->cpu_src.empty()) {
        cop->prepared_cpu_source = &code_source_token(cop->cpu_header, cop->cpu_src);
    }
    return cop->entry_cache_slot == nullptr && cop->cached_jit_entry == nullptr;
}
// @pyjt(mark_output_non_contiguous)
bool mark_output_non_contiguous(VarHolder* out) {
    Var* v = out->var;
    if (v->shape.size() < 2) return false;
    vector<int64> bad_strides(v->shape.size(), 1);
    bad_strides[0] = v->shape[1] * 2;
    v->set_storage_strides(bad_strides);
    return !v->is_contiguous();
}
}
"""


def _probe(jt):
    import jittor_utils
    return jittor_utils.compile_module(_CODE_OP_PROBE, jt.compiler.cc_flags)


def _code_skips():
    import jittor as jt
    return int(jt.core._exec_plan_cache_stats()[10])


def _make_interned_nvrtc_code(jt, probe, x):
    """Canonical @ARGS_DEF / @ARGS interned CodeOp (NVRTC-eligible on CUDA)."""
    cpu_src = """
        int64 n = in0->num;
        for (int64 i = 0; i < n; ++i) {
            out0_p[i] = (out0_type)((float)in0_p[i] * 2.0f + 1.0f);
        }
    """
    cuda_src = """
        __global__ void _r2_nvrtc_scale_add(@ARGS_DEF) {
            @PRECALC
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            int n = @if(in0_dim == 1, in0_shape0, in0_shape0 * in0_shape1);
            if (i < n) out0_p[i] = (out0_type)((float)in0_p[i] * 2.0f + 1.0f);
        }
        int _nb = (in0->num + 63) / 64;
        _r2_nvrtc_scale_add<<<_nb, 64>>>(@ARGS);
    """
    y = jt.code(
        x.shape, x.dtype, [x],
        cpu_src=cpu_src,
        cuda_src=cuda_src,
    )
    assert probe.intern_code_op(y)
    return y


def _make_interned_nvcc_code(jt, probe, x):
    """Header-lifted interned CodeOp using qualified int64_t (NVCC path)."""
    cpu_src = """
        int64 n = in0->num;
        for (int64 i = 0; i < n; ++i) {
            out0_p[i] = (out0_type)((float)in0_p[i] * 3.0f - 0.5f);
        }
    """
    cuda_header = """
        #include <cstdint>
        template <typename T>
        __global__ void _r2_nvcc_scale_sub(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
            int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = (T)((float)x[i] * 3.0f - 0.5f);
        }
    """
    cuda_src = """
        int64_t n = in0->num;
        int blocks = (int)((n + 63) / 64);
        _r2_nvcc_scale_sub<<<blocks, 64>>>(in0_p, out0_p, n);
    """
    y = jt.code(
        x.shape, x.dtype, [x],
        cpu_src=cpu_src,
        cuda_header=cuda_header,
        cuda_src=cuda_src,
    )
    assert probe.intern_code_op(y)
    return y


def test_prepared_code_entry_cache_lifecycle_isolation_and_clear():
    """Directly verify interned CodeOps (no entry_cache_slot):
      1. Cold miss -> warm hit increments code_fast_skips in BOTH multi-op
         run_exec_plan and single-op try_run_single_cuda_op_fast, across BOTH
         NVRTC-eligible (@ARGS_DEF/@ARGS) and NVCC header-lifted kernels.
      2. _exec_plan_cache_clear() resets stats AND invalidates global + TLS
         entries so the next run is a cold miss, followed by a warm hit.
      3. _exec_plan_cache_set_config(0) disables skips completely.
      4. Distinct dtype (fp32/fp16), rank (1D/2D), and cuda_kernel_math
         policy (strict/fast) isolate keys cleanly.
      5. Non-contiguous output rejects fast skip and preserves contiguous error."""
    import jittor as jt

    probe = _probe(jt)
    use_cuda = 1 if jt.has_cuda else 0

    jt.core._exec_plan_cache_set_config(1, 512, 2048)
    jt.core._exec_plan_cache_clear()
    try:
        with jt.flag_scope(use_cuda=use_cuda, lazy_execution=1):
            x2d = jt.array(np.arange(1, 17, dtype=np.float32).reshape(4, 4)).sync()
            x1d = jt.array(np.arange(1, 17, dtype=np.float32)).sync()
            x16 = jt.array(np.arange(1, 17, dtype=np.float16).reshape(4, 4)).sync()
            exp2d = np.arange(1, 17, dtype=np.float32).reshape(4, 4) * 2.0 + 1.0
            exp1d = np.arange(1, 17, dtype=np.float32) * 2.0 + 1.0
            exp16 = (np.arange(1, 17, dtype=np.float16).reshape(4, 4).astype(np.float32) * 2.0 + 1.0).astype(np.float16)
            exp_nvcc = np.arange(1, 17, dtype=np.float32).reshape(4, 4) * 3.0 - 0.5

            # 1a. Multi-op run_exec_plan (NVRTC-eligible): cold miss -> warm hit
            jt.core._exec_plan_cache_clear()
            assert _code_skips() == 0
            y0 = _make_interned_nvrtc_code(jt, probe, x2d)
            out0 = (y0 + 0.0).numpy()
            np.testing.assert_allclose(out0, exp2d, rtol=1e-5, atol=1e-5)
            assert _code_skips() == 0  # cold miss

            y1 = _make_interned_nvrtc_code(jt, probe, x2d)
            out1 = (y1 + 0.0).numpy()
            np.testing.assert_allclose(out1, exp2d, rtol=1e-5, atol=1e-5)
            assert _code_skips() == 1  # warm hit in run_exec_plan!

            # 1b. Single-op try_run_single_cuda_op_fast: warm hit on same signature
            y_single = _make_interned_nvrtc_code(jt, probe, x2d)
            y_single.sync()
            np.testing.assert_allclose(y_single.numpy(), exp2d, rtol=1e-5, atol=1e-5)
            assert _code_skips() == 2

            # 1c. Header-lifted NVCC CodeOp: cold miss -> warm hit
            yn0 = _make_interned_nvcc_code(jt, probe, x2d)
            np.testing.assert_allclose((yn0 + 0.0).numpy(), exp_nvcc, rtol=1e-5, atol=1e-5)
            assert _code_skips() == 2  # cold miss for distinct prepared token
            yn1 = _make_interned_nvcc_code(jt, probe, x2d)
            np.testing.assert_allclose((yn1 + 0.0).numpy(), exp_nvcc, rtol=1e-5, atol=1e-5)
            assert _code_skips() == 3  # warm hit for NVCC kernel!

            # 2. _exec_plan_cache_clear() MUST invalidate global + TLS slots
            jt.core._exec_plan_cache_clear()
            assert _code_skips() == 0
            y2 = _make_interned_nvrtc_code(jt, probe, x2d)
            y2.sync()
            np.testing.assert_allclose(y2.numpy(), exp2d, rtol=1e-5, atol=1e-5)
            assert _code_skips() == 0  # cold miss after clear!

            y3 = _make_interned_nvrtc_code(jt, probe, x2d)
            y3.sync()
            np.testing.assert_allclose(y3.numpy(), exp2d, rtol=1e-5, atol=1e-5)
            assert _code_skips() == 1  # warm hit again!

            # 3. _exec_plan_cache_set_config(0) disables skips
            jt.core._exec_plan_cache_set_config(0, 512, 2048)
            skips_dis = _code_skips()
            for _ in range(2):
                yd = _make_interned_nvrtc_code(jt, probe, x2d)
                np.testing.assert_allclose((yd + 0.0).numpy(), exp2d, rtol=1e-5, atol=1e-5)
            assert _code_skips() == skips_dis

            # 4. Dtype, rank, and cuda_kernel_math policy key isolation
            jt.core._exec_plan_cache_set_config(1, 512, 2048)
            jt.core._exec_plan_cache_clear()
            with jt.flag_scope(cuda_kernel_math="strict"):
                assert _code_skips() == 0
                np.testing.assert_allclose(_make_interned_nvrtc_code(jt, probe, x2d).numpy(), exp2d)
                assert _code_skips() == 0
                np.testing.assert_allclose(_make_interned_nvrtc_code(jt, probe, x2d).numpy(), exp2d)
                assert _code_skips() == 1

                # Distinct rank (1D) -> must miss once, then hit
                np.testing.assert_allclose(_make_interned_nvrtc_code(jt, probe, x1d).numpy(), exp1d)
                assert _code_skips() == 1
                np.testing.assert_allclose(_make_interned_nvrtc_code(jt, probe, x1d).numpy(), exp1d)
                assert _code_skips() == 2

                # Distinct dtype (fp16) -> must miss once, then hit
                np.testing.assert_allclose(
                    _make_interned_nvrtc_code(jt, probe, x16).numpy(), exp16, rtol=1e-3, atol=1e-3
                )
                assert _code_skips() == 2
                np.testing.assert_allclose(
                    _make_interned_nvrtc_code(jt, probe, x16).numpy(), exp16, rtol=1e-3, atol=1e-3
                )
                assert _code_skips() == 3

            if use_cuda:
                # Distinct cuda_kernel_math policy ("fast" vs "strict") -> must miss once, then hit
                with jt.flag_scope(cuda_kernel_math="fast"):
                    np.testing.assert_allclose(
                        _make_interned_nvrtc_code(jt, probe, x2d).numpy(), exp2d, rtol=1e-5, atol=1e-5
                    )
                    assert _code_skips() == 3
                    np.testing.assert_allclose(
                        _make_interned_nvrtc_code(jt, probe, x2d).numpy(), exp2d, rtol=1e-5, atol=1e-5
                    )
                    assert _code_skips() == 4

            # 5. Non-contiguous output MUST reject fast skip and raise contiguous check error
            y_nc = _make_interned_nvrtc_code(jt, probe, x2d)
            assert probe.mark_output_non_contiguous(y_nc)
            skips_nc = _code_skips()
            with pytest.raises(RuntimeError, match="contiguous"):
                y_nc.sync()
            assert _code_skips() == skips_nc
    finally:
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()


def test_single_op_fast_path_bf16_fp32_views_and_zero_vram_delta():
    """Verify single-op CUDA fast path (VarPtrBatch + OptionalExecScopes) on
    both FP32 and BF16, hoisted resident storage-view fast path inside
    run_exec_plan (with eager_storage_views=0), zero Var/Op retention, and
    strictly <= 0 B CUDA peak VRAM delta."""
    import jittor as jt

    if not jt.has_cuda:
        pytest.skip("CUDA unavailable")

    probe = _probe(jt)
    try:
        with jt.flag_scope(use_cuda=1, lazy_execution=1):
            # FP32 & BF16 single-op precompiled CUDA fast path + autograd
            for dtype in ("float32", "bfloat16"):
                a = jt.array(np.arange(1, 33, dtype=np.float32).reshape(4, 8)).cast(dtype).sync()
                b = jt.array(np.arange(33, 65, dtype=np.float32).reshape(4, 8)).cast(dtype).sync()
                c = a + b
                jt.sync([c])
                np.testing.assert_allclose(
                    c.float32().numpy(),
                    a.float32().numpy() + b.float32().numpy(),
                    rtol=1e-2, atol=1e-2,
                )

            x = jt.array(np.linspace(0.5, 2.0, 16, dtype=np.float32).reshape(4, 4)).sync()
            y = jt.array(np.linspace(1.0, 3.0, 16, dtype=np.float32).reshape(4, 4)).sync()
            z = x * y
            jt.sync([z])
            gx, gy = jt.grad(z.sum(), [x, y])
            np.testing.assert_allclose(gx.numpy(), y.numpy())
            np.testing.assert_allclose(gy.numpy(), x.numpy())

            # Resident view chain executed inside run_exec_plan (disable eager_storage_views!)
            with jt.flag_scope(eager_storage_views=0):
                base_v = (x + 1.0)
                v0 = base_v.reshape(2, 8).transpose(1, 0)
                v1 = (v0 * 2.0 + 1.0)
                np.testing.assert_allclose(
                    v1.numpy(), (x.numpy() + 1.0).reshape(2, 8).T * 2.0 + 1.0
                )

        # Zero Var/Op retention & <= 0 B CUDA peak VRAM delta
        def run_vram(enable, steps=15):
            jt.core._exec_plan_cache_set_config(enable, 512, 2048)
            jt.core._exec_plan_cache_clear()
            jt.sync_all(True)
            gc.collect()
            jt.gc()
            with jt.flag_scope(use_cuda=1, lazy_execution=1, eager_storage_views=0):
                jt.core.reset_device_memory_peak(0)
                t = jt.ones((64, 64), dtype="float32").sync()
                for _ in range(steps):
                    u = _make_interned_nvrtc_code(jt, probe, t)
                    v = (u.transpose(1, 0).reshape(64, 64) * 0.5 + 0.25)
                    v.sync()
                    del u, v
                del t
            jt.sync_all(True)
            gc.collect()
            jt.gc()
            return (
                jt.number_of_lived_vars(),
                jt.number_of_lived_ops(),
                jt.core.device_memory_used(0),
                jt.core.device_memory_peak(0),
                jt.core.device_memory_reserved_peak(0),
            )

        run_vram(0, steps=1)
        base_v = jt.number_of_lived_vars()
        base_o = jt.number_of_lived_ops()
        base_u = jt.core.device_memory_used(0)
        v_off, o_off, u_off, pa_off, pr_off = run_vram(0)
        v_on, o_on, u_on, pa_on, pr_on = run_vram(1)
        assert _code_skips() >= 10
        assert v_on == base_v == v_off
        assert o_on == base_o == o_off
        assert u_on == base_u == u_off
        assert pa_on <= pa_off
        assert pr_on <= pr_off
    finally:
        jt.core._exec_plan_cache_set_config(1, 512, 2048)
        jt.core._exec_plan_cache_clear()


def test_precompiled_dispatch_respects_cuda_kernel_math_policy():
    """Verify cuda_kernel_math='fast' bypasses all precompiled CUDA fast paths
    (direct eager, single-op in-plan, and cast+reduce in-plan) so subnormal
    flushing reaches math functions just like generated kernels."""
    import jittor as jt

    if not jt.has_cuda or getattr(jt.compiler, "has_acl", False) or getattr(jt.compiler, "has_rocm", False):
        pytest.skip("NVIDIA CUDA unavailable")

    subnormal = np.array([1.4e-45], dtype=np.float32)
    with jt.flag_scope(use_cuda=1, lazy_execution=1, cuda_kernel_math="fast"):
        x = jt.array(subnormal).sync()

        # 1. Direct eager dispatch under no_grad must decline under fast math
        d0 = jt.core._precompiled_direct_dispatch_count()
        with jt.no_grad():
            y_direct = jt.log(x)
            val_direct = float(y_direct.numpy()[0])
        assert jt.core._precompiled_direct_dispatch_count() == d0
        assert val_direct == float("-inf"), f"expected -inf under fast math, got {val_direct}"

        # 2. Single-op deferred graph execution must also decline precompiled
        p0 = jt.core._precompiled_in_plan_dispatch_count()
        y_plan = jt.log(x)
        jt.sync([y_plan])
        val_plan = float(y_plan.numpy()[0])
        assert jt.core._precompiled_in_plan_dispatch_count() == p0
        assert val_plan == float("-inf"), f"expected -inf under fast math, got {val_plan}"

        # 3. Cast+reduce in-plan must also decline under fast math
        a = jt.array(np.ones((4, 16), dtype=np.float16)).sync()
        p1 = jt.core._precompiled_in_plan_dispatch_count()
        s = a.float32().sum()
        jt.sync([s])
        assert jt.core._precompiled_in_plan_dispatch_count() == p1
        np.testing.assert_allclose(s.numpy(), np.array([64.0], dtype=np.float32))


def test_finish_single_op_fast_duplicate_inputs_liveness_and_vram():
    """Verify finish_single_op_fast handles duplicate input edges (add(x, x),
    where(c, x, x), where(b, b, b)) without corrupting pending liveness,
    leaking temporary VRAM, or breaking autograd."""
    import jittor as jt

    if not jt.has_cuda:
        pytest.skip("CUDA unavailable")

    jt.sync_all(True)
    gc.collect()
    jt.gc()

    with jt.flag_scope(use_cuda=1, lazy_execution=1):
        # Warm up once to settle static allocator state
        _w = jt.ones((64, 64), dtype="float32").sync()
        _w2 = (_w + _w).sync()
        del _w, _w2
    jt.sync_all(True)
    gc.collect()
    jt.gc()

    base_vars = jt.number_of_lived_vars()
    base_ops = jt.number_of_lived_ops()
    base_mem = jt.core.device_memory_used(0)

    with jt.flag_scope(use_cuda=1, lazy_execution=1):
        # 1. Held inputs with autograd (exercises O(1) finish_single_op_fast)
        x = jt.array(np.linspace(-2.0, 2.0, 256, dtype=np.float32).reshape(16, 16)).sync()
        c = jt.array((np.arange(256).reshape(16, 16) % 2 == 0)).sync()
        y_add = x + x
        jt.sync([y_add])
        np.testing.assert_allclose(y_add.numpy(), x.numpy() * 2.0)
        gx_add = jt.grad(y_add.sum(), x)
        np.testing.assert_allclose(gx_add.numpy(), np.full((16, 16), 2.0, dtype=np.float32))

        y_wh = jt.where(c, x, x)
        jt.sync([y_wh])
        np.testing.assert_allclose(y_wh.numpy(), x.numpy())
        gx_wh = jt.grad(y_wh.sum(), x)
        np.testing.assert_allclose(gx_wh.numpy(), np.ones((16, 16), dtype=np.float32))

        # 2. Unheld/deleted temporary inputs with duplicate edges (must free VRAM!)
        for _ in range(8):
            a = jt.ones((256, 256), dtype="float32").sync()
            tmp = (a + 1.0)
            jt.sync([tmp])
            del a
            z = tmp + tmp
            del tmp
            jt.sync([z])
            np.testing.assert_allclose(float(z.sum().item()), 4.0 * 256 * 256)
            del z

            b0 = jt.ones((256, 256), dtype="bool").sync()
            tmp_b = jt.logical_and(b0, b0)
            jt.sync([tmp_b])
            del b0
            wb = jt.where(tmp_b, tmp_b, tmp_b)
            del tmp_b
            jt.sync([wb])
            assert int(wb.int32().sum().item()) == 256 * 256
            del wb

        del x, c, y_add, gx_add, y_wh, gx_wh

    jt.sync_all(True)
    gc.collect()
    jt.gc()
    assert jt.number_of_lived_vars() == base_vars
    assert jt.number_of_lived_ops() == base_ops
    assert jt.core.device_memory_used(0) == base_mem


def test_direct_dispatch_respects_use_cuda_zero_and_compile_options():
    """Verify FollowRuntime CUDA tensors respect use_cuda=0 (must run on CPU
    and decline direct CUDA dispatch), and custom compile_options also decline
    direct CUDA dispatch."""
    import jittor as jt

    if not jt.has_cuda:
        pytest.skip("CUDA unavailable")

    arr = np.array([-2.0, -0.5, 0.0, 1.5, 3.0], dtype=np.float32)
    with jt.flag_scope(use_cuda=1):
        x = jt.array(arr).sync()

    with jt.flag_scope(use_cuda=0), jt.no_grad():
        d0 = jt.core._precompiled_direct_dispatch_count()
        y_relu = jt.nn.relu(x)
        y_add = x + x
        y_clone = x.clone()
        jt.sync([y_relu, y_add, y_clone])
        assert jt.core._precompiled_direct_dispatch_count() == d0
        assert y_relu.location() == "cpu"
        assert y_add.location() == "cpu"
        assert y_clone.location() == "cpu"
        np.testing.assert_allclose(y_relu.numpy(), np.maximum(arr, 0.0))
        np.testing.assert_allclose(y_add.numpy(), arr * 2.0)
        np.testing.assert_allclose(y_clone.numpy(), arr)

    with jt.flag_scope(use_cuda=1, compile_options={"max_parallel_depth": 2}), jt.no_grad():
        d1 = jt.core._precompiled_direct_dispatch_count()
        y_opt = jt.nn.relu(x)
        jt.sync([y_opt])
        assert jt.core._precompiled_direct_dispatch_count() == d1
        np.testing.assert_allclose(y_opt.numpy(), np.maximum(arr, 0.0))


def test_precompiled_in_plan_preserves_reuse_dying_inputs_vram():
    """Verify large 1-op elementwise segments (e.g. exp(matmul)) still take the
    FusedOp reuse_dying_inputs path instead of allocating a fresh output buffer."""
    import jittor as jt

    if not jt.has_cuda or getattr(jt.compiler, "has_acl", False) or getattr(jt.compiler, "has_rocm", False):
        pytest.skip("NVIDIA CUDA unavailable")

    n = 1024
    expected_bytes = n * n * 4  # 4 MiB

    def measure_peak(reuse_flag):
        jt.sync_all(True)
        gc.collect()
        jt.gc()
        with jt.flag_scope(use_cuda=1, lazy_execution=1, reuse_dying_inputs=reuse_flag):
            a = jt.ones((n, n), dtype="float32") * 0.001
            b = jt.ones((n, n), dtype="float32") * 0.001
            jt.sync([a, b])
            # Warm up once so cuBLAS workspace / JIT kernels are settled
            w = jt.exp(jt.matmul(a, b))
            jt.sync([w])
            del w
            jt.sync_all(True)
            gc.collect()
            jt.gc()
            jt.core.reset_device_memory_peak(0)
            y = jt.exp(jt.matmul(a, b))
            jt.sync([y])
            peak = jt.core.device_memory_peak(0)
            val = float(y[0, 0].numpy().item())
            del y, a, b
        jt.sync_all(True)
        gc.collect()
        jt.gc()
        return peak, val

    peak_off, val_off = measure_peak(0)
    peak_on, val_on = measure_peak(1)
    np.testing.assert_allclose(val_on, val_off, rtol=1e-5, atol=1e-5)
    assert peak_off - peak_on >= expected_bytes, (
        f"expected >= {expected_bytes} B saved by reuse_dying_inputs=1 on 1-op exp(matmul), "
        f"got peak_off={peak_off}, peak_on={peak_on}, saved={peak_off - peak_on}"
    )

    # reuse_dying_inputs=2 must also run cleanly and verify dying reuse
    peak_v2, val_v2 = measure_peak(2)
    np.testing.assert_allclose(val_v2, val_off, rtol=1e-5, atol=1e-5)
    assert peak_off - peak_v2 >= expected_bytes


def test_precompiled_in_plan_fallbacks_noncontiguous_arrayop_and_profiler():
    """Verify non-contiguous outputs, unmigrated ArrayOp inputs, and
    profiler_enable cleanly fall back without corrupting execution."""
    import jittor as jt

    if not jt.has_cuda:
        pytest.skip("CUDA unavailable")

    probe = _probe(jt)
    arr = np.linspace(-1.0, 1.5, 64, dtype=np.float32).reshape(8, 8)
    expected = np.exp(arr)

    with jt.flag_scope(use_cuda=1, lazy_execution=1):
        # 1. Unsynced ArrayOp feeding 1-op elementwise op
        y_arr = jt.exp(jt.array(arr))
        jt.sync([y_arr])
        np.testing.assert_allclose(y_arr.numpy(), expected, rtol=1e-5, atol=1e-5)

        # 2. profiler_enable=1 must decline precompiled dispatch and match values
        x = jt.array(arr).sync()
        with jt.flag_scope(profiler_enable=1):
            p0 = jt.core._precompiled_in_plan_dispatch_count()
            y_prof = jt.exp(x)
            jt.sync([y_prof])
            assert jt.core._precompiled_in_plan_dispatch_count() == p0
            np.testing.assert_allclose(y_prof.numpy(), expected, rtol=1e-5, atol=1e-5)

        # 3. Non-contiguous output on 1-op elementwise op must decline precompiled
        y_nc = jt.exp(x)
        assert probe.mark_output_non_contiguous(y_nc)
        p1 = jt.core._precompiled_in_plan_dispatch_count()
        jt.sync([y_nc])
        assert jt.core._precompiled_in_plan_dispatch_count() == p1
        # mark_output_non_contiguous injects a synthetic non-contiguous stride
        # (row 0 stays contiguous and matches expected[0]).
        np.testing.assert_allclose(y_nc.numpy()[0], expected[0], rtol=1e-5, atol=1e-5)
