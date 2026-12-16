"""Regression tests for Track B CUDA codegen, Tier-0 vectorization, and multi-tensor AdamW.

Covers:
  - G1: Broadcast-aware 16-byte vectorization in ParallelPass (NVCC) and NVRTC
        (inner-contiguous broadcasts, inner-broadcast hoisting, trailing
        broadcast-invariant & 2D contiguous spans, v4 fallback on 14x14 half,
        mixed bf16/fp16 + bool vec8, float64 vec2, non-divisible/unaligned/
        zero-size/NaN/Inf fallbacks, subprocess NVCC vs NVRTC launch counter
        verification, vectorize_inner_loop on non-collapsed multi-dim nests,
        and autograd parity).
  - G2: Precompiled Tier-0 CUDA vectorized unary, binary (contiguous, scalar,
        inner-broadcast, inner-contiguous broadcast in both operand orders),
        broadcast, ternary, fill, broadcast elision, multi-consumer / stop_fuse
        boundaries, non-zero slice offsets, large-count int64 tail safety, and
        BF16 double-accumulated strict-math reductions under amp_reg=32.
  - G4: Multi-tensor single-launch fused AdamW (native jt.optim.AdamW eager +
        graph dispatch instrumentation, CPU->CUDA migration grad realignment,
        single-pass iterator/generator provider support, dynamic-N 1->256->300->1
        all-tensor parity & JIT key reuse, and _realign_state_buffers C++ fast
        path + zero peak VRAM growth).
"""

import glob
import json
import os
import textwrap

import numpy as np
import pytest

import jittor as jt
from _helpers import capability as _test_capability
from _helpers import child_process as _child_process
from jittor._runtime.dispatch import override_kernel


pytestmark = pytest.mark.skipif(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    reason="CUDA is required",
)


def _to_f32_np(v):
    return v.float32().numpy() if str(v.dtype) in ("float16", "bfloat16") else v.numpy()


def _assert_exact_or_close(got, ref, dtype, *, rtol=0.0, atol=0.0, msg=""):
    if dtype in ("float16", "bfloat16"):
        np.testing.assert_allclose(
            _to_f32_np(got), _to_f32_np(ref), rtol=rtol, atol=atol,
            equal_nan=True, err_msg=msg,
        )
    elif dtype in ("bool", "int8", "uint8", "int32", "int64"):
        np.testing.assert_array_equal(got.numpy(), ref.numpy(), err_msg=msg)
    else:
        np.testing.assert_allclose(
            got.numpy(), ref.numpy(), rtol=rtol, atol=atol,
            equal_nan=True, err_msg=msg,
        )


def _run_g1_patterns_subprocess(tmp_path, dtype, use_nvrtc, name):
    out_npz = str(tmp_path / f"{name}_{dtype}.npz")
    script = textwrap.dedent(f"""
        import json
        import numpy as np
        import jittor as jt

        dtype = {dtype!r}
        use_nvrtc = {int(use_nvrtc)}
        out_npz = {out_npz!r}

        rng = np.random.RandomState(2025)
        x3_np = rng.randn(4, 16, 64).astype(np.float32)
        b3_np = rng.randn(1, 1, 64).astype(np.float32)
        sc_np = rng.randn(4, 1, 64).astype(np.float32)
        sh_np = rng.randn(4, 1, 64).astype(np.float32)
        x4_np = rng.randn(2, 16, 28, 28).astype(np.float32)
        b4_np = rng.randn(1, 16, 1, 1).astype(np.float32)
        x4_14_np = rng.randn(2, 16, 14, 14).astype(np.float32)
        x4_2d_np = rng.randn(2, 4, 14, 14).astype(np.float32)
        b4_2d_np = rng.randn(1, 1, 14, 14).astype(np.float32)
        y3_np = rng.randn(4, 16, 64).astype(np.float32)
        b3b_np = rng.randn(1, 1, 64).astype(np.float32)
        mask_np = rng.randn(4, 16, 64) > 0
        mask_b_np = rng.randn(4, 1, 64) > 0

        with jt.flag_scope(use_cuda=1, jit_tier="1", use_nvrtc=use_nvrtc, cuda_kernel_math="strict"), jt.no_grad():
            x3 = jt.array(x3_np).cast(dtype)
            b3 = jt.array(b3_np).cast(dtype)
            sc = jt.array(sc_np).cast(dtype)
            sh = jt.array(sh_np).cast(dtype)
            x4 = jt.array(x4_np).cast(dtype)
            b4 = jt.array(b4_np).cast(dtype)
            x4_14 = jt.array(x4_14_np).cast(dtype)
            x4_2d = jt.array(x4_2d_np).cast(dtype)
            b4_2d = jt.array(b4_2d_np).cast(dtype)
            y3 = jt.array(y3_np).cast(dtype)
            b3b = jt.array(b3b_np).cast(dtype)
            m = jt.array(mask_np)
            mb = jt.array(mask_b_np)
            jt.sync_all(True)

            s0 = list(jt.core._nvrtc_stats())
            outs = {{
                "res_bias": x3 + b3,
                "adaln": x3 * (jt.cast(1.0, dtype) + sc) + sh,
                "nchw_28": x4 + b4,
                "nchw_14": x4_14 + b4,
                "nchw_relu": jt.nn.relu(x4 + b4),
                "2d_contig_bcast": x4_2d + b4_2d,
                "swiglu_bias": jt.nn.silu(x3 + b3) * (y3 + b3b),
                "where_bool": jt.where(m, x3, jt.cast(0.0, dtype)),
                "where_bcast_bool": jt.where(mb, x3, y3),
            }}
            jt.sync(list(outs.values()), True)
            s1 = list(jt.core._nvrtc_stats())

            arrays = {{
                k: (v.float32().numpy() if dtype in ("float16", "bfloat16") else v.numpy())
                for k, v in outs.items()
            }}
            np.savez(out_npz, **arrays)
            print("STATS:" + json.dumps({{"launch_delta": s1[3] - s0[3], "s0": s0, "s1": s1}}))
    """)
    res = _child_process.run_child_script(
        script, directory=tmp_path, name=f"{name}_{dtype}", text=True, check=True,
    )
    stats_line = [ln for ln in res.stdout.splitlines() if ln.startswith("STATS:")][-1]
    stats = json.loads(stats_line[len("STATS:"):])
    data = dict(np.load(out_npz))
    return data, stats


# ---------------------------------------------------------------------------
# G1: Fused broadcast & inner-contiguous vectorization (ParallelPass + NVRTC)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
def test_g1_fused_broadcast_patterns_parity_nvrtc_nvcc_cpu(tmp_path, dtype):
    # P2-1: Run NVRTC and NVCC in separate subprocesses and assert launch counters directly!
    nvrtc_res, nvrtc_stats = _run_g1_patterns_subprocess(tmp_path, dtype, 1, "nvrtc")
    nvcc_res, nvcc_stats = _run_g1_patterns_subprocess(tmp_path, dtype, 0, "nvcc")

    assert nvrtc_stats["launch_delta"] > 0, f"Expected NVRTC launches in NVRTC child, got {nvrtc_stats}"
    assert nvcc_stats["launch_delta"] == 0, f"Expected 0 NVRTC launches in NVCC child, got {nvcc_stats}"

    # CPU reference in-process
    rng = np.random.RandomState(2025)
    x3_np = rng.randn(4, 16, 64).astype(np.float32)
    b3_np = rng.randn(1, 1, 64).astype(np.float32)
    sc_np = rng.randn(4, 1, 64).astype(np.float32)
    sh_np = rng.randn(4, 1, 64).astype(np.float32)
    x4_np = rng.randn(2, 16, 28, 28).astype(np.float32)
    b4_np = rng.randn(1, 16, 1, 1).astype(np.float32)
    x4_14_np = rng.randn(2, 16, 14, 14).astype(np.float32)
    x4_2d_np = rng.randn(2, 4, 14, 14).astype(np.float32)
    b4_2d_np = rng.randn(1, 1, 14, 14).astype(np.float32)
    y3_np = rng.randn(4, 16, 64).astype(np.float32)
    b3b_np = rng.randn(1, 1, 64).astype(np.float32)
    mask_np = rng.randn(4, 16, 64) > 0
    mask_b_np = rng.randn(4, 1, 64) > 0

    with jt.flag_scope(use_cuda=0, jit_tier="1", use_nvrtc=0), jt.no_grad():
        x3 = jt.array(x3_np).cast(dtype)
        b3 = jt.array(b3_np).cast(dtype)
        sc = jt.array(sc_np).cast(dtype)
        sh = jt.array(sh_np).cast(dtype)
        x4 = jt.array(x4_np).cast(dtype)
        b4 = jt.array(b4_np).cast(dtype)
        x4_14 = jt.array(x4_14_np).cast(dtype)
        x4_2d = jt.array(x4_2d_np).cast(dtype)
        b4_2d = jt.array(b4_2d_np).cast(dtype)
        y3 = jt.array(y3_np).cast(dtype)
        b3b = jt.array(b3b_np).cast(dtype)
        m = jt.array(mask_np)
        mb = jt.array(mask_b_np)
        cpu_outs = {
            "res_bias": x3 + b3,
            "adaln": x3 * (jt.cast(1.0, dtype) + sc) + sh,
            "nchw_28": x4 + b4,
            "nchw_14": x4_14 + b4,
            "nchw_relu": jt.nn.relu(x4 + b4),
            "2d_contig_bcast": x4_2d + b4_2d,
            "swiglu_bias": jt.nn.silu(x3 + b3) * (y3 + b3b),
            "where_bool": jt.where(m, x3, jt.cast(0.0, dtype)),
            "where_bcast_bool": jt.where(mb, x3, y3),
        }
        jt.sync(list(cpu_outs.values()), True)
        cpu_res = {k: _to_f32_np(v).copy() for k, v in cpu_outs.items()}
        del x3, b3, sc, sh, x4, b4, x4_14, x4_2d, b4_2d, y3, b3b, m, mb, cpu_outs
        jt.gc()

    tol = 1e-2 if dtype in ("float16", "bfloat16") else 1e-5
    for k in cpu_res:
        # NVRTC vs NVCC under strict CUDA math should be bit-exact (except tiny exp/silu rounding)
        gpu_tol = 1e-5 if k == "swiglu_bias" and dtype == "float32" else (1e-2 if dtype in ("float16", "bfloat16") and k == "swiglu_bias" else 0.0)
        np.testing.assert_allclose(
            nvrtc_res[k], nvcc_res[k], rtol=gpu_tol, atol=gpu_tol, equal_nan=True,
            err_msg=f"NVRTC vs NVCC mismatch on {k} ({dtype})",
        )
        np.testing.assert_allclose(
            nvrtc_res[k], cpu_res[k], rtol=tol, atol=tol, equal_nan=True,
            err_msg=f"NVRTC vs CPU mismatch on {k} ({dtype})",
        )


def test_g1_edge_cases_unaligned_odd_zero_nan_inf(tmp_path):
    """P2-1: Run edge-case parity in isolated NVRTC and NVCC subprocesses."""
    def run_edge_child(use_nvrtc, tag):
        out_npz = str(tmp_path / f"edge_{tag}.npz")
        script = textwrap.dedent(f"""
            import json
            import numpy as np
            import jittor as jt

            use_nvrtc = {int(use_nvrtc)}
            out_npz = {out_npz!r}
            rng = np.random.RandomState(7)
            results = {{}}

            with jt.flag_scope(use_cuda=1, jit_tier="1", use_nvrtc=use_nvrtc, cuda_kernel_math="strict"), jt.no_grad():
                s0 = list(jt.core._nvrtc_stats())
                for dtype in ("float32", "float16", "bfloat16"):
                    for shape, bshape in [
                        ((3, 5, 13), (1, 1, 13)),
                        ((2, 7, 17, 19), (1, 7, 1, 1)),
                        ((2, 8, 14, 14), (1, 8, 1, 1)),
                        ((0, 4, 16), (1, 1, 16)),
                    ]:
                        x = jt.array(rng.randn(*shape).astype(np.float32)).cast(dtype)
                        b = jt.array(rng.randn(*bshape).astype(np.float32)).cast(dtype)
                        jt.sync([x, b], True)
                        y = x + b
                        jt.sync([y], True)
                        key = f"shape_{{dtype}}_{{shape}}"
                        results[key] = y.float32().numpy() if dtype in ("float16", "bfloat16") else y.numpy()

                    arr = np.array([0.0, -0.0, np.nan, np.inf, -np.inf, 1.5, -2.25, 3.5] * 4, dtype=np.float32).reshape(2, 2, 8)
                    b_arr = np.array([1.0, -1.0, 2.0, 0.0, np.inf, -np.inf, np.nan, 0.5], dtype=np.float32).reshape(1, 1, 8)
                    x = jt.array(arr).cast(dtype)
                    b = jt.array(b_arr).cast(dtype)
                    jt.sync([x, b], True)
                    y = x + b
                    jt.sync([y], True)
                    results[f"naninf_{{dtype}}"] = y.float32().numpy() if dtype in ("float16", "bfloat16") else y.numpy()

                    big = jt.array(rng.randn(2, 4, 70).astype(np.float32)).cast(dtype)
                    bias_big = jt.array(rng.randn(1, 1, 140).astype(np.float32)).cast(dtype)
                    jt.sync([big, bias_big], True)
                    xs = big[:, :, 1:65]
                    bs_off = bias_big[:, :, 3:67]
                    bs_step2 = bias_big[:, :, 0:128:2]
                    r_unaligned = xs + bs_off
                    r_step2 = big[:, :, :64] + bs_step2
                    jt.sync([r_unaligned, r_step2], True)
                    results[f"unaligned_{{dtype}}"] = r_unaligned.float32().numpy() if dtype in ("float16", "bfloat16") else r_unaligned.numpy()
                    results[f"step2_{{dtype}}"] = r_step2.float32().numpy() if dtype in ("float16", "bfloat16") else r_step2.numpy()

                s1 = list(jt.core._nvrtc_stats())
                np.savez(out_npz, **results)
                print("STATS:" + json.dumps({{"launch_delta": s1[3] - s0[3]}}))
        """)
        res = _child_process.run_child_script(
            script, directory=tmp_path, name=f"edge_{tag}", text=True, check=True,
        )
        stats_line = [ln for ln in res.stdout.splitlines() if ln.startswith("STATS:")][-1]
        return dict(np.load(out_npz)), json.loads(stats_line[len("STATS:"):])

    r_nvrtc, st_nvrtc = run_edge_child(1, "nvrtc")
    r_nvcc, st_nvcc = run_edge_child(0, "nvcc")
    assert st_nvrtc["launch_delta"] > 0, f"Expected NVRTC launches in edge child, got {st_nvrtc}"
    assert st_nvcc["launch_delta"] == 0, f"Expected 0 NVRTC launches in NVCC edge child, got {st_nvcc}"
    for k in r_nvrtc:
        np.testing.assert_allclose(r_nvrtc[k], r_nvcc[k], rtol=0.0, atol=0.0, equal_nan=True, err_msg=f"Edge mismatch {k}")


def test_g1_parallel_pass_emits_vectorized_broadcast_and_hoisted_loads():
    with jt.flag_scope(use_cuda=1, jit_tier="1", use_nvrtc=0), jt.no_grad():
        x3 = jt.randn(4, 16, 64).bfloat16()
        b3 = jt.randn(1, 1, 64).bfloat16()
        x4 = jt.randn(2, 16, 28, 28).bfloat16()
        b4 = jt.randn(1, 16, 1, 1).bfloat16()
        jt.sync_all(True)

        with jt.profile_scope() as rep3:
            y3 = x3 + b3
            y3.sync(True)
        cc3 = [row[1] for row in rep3[1:] if isinstance(row[1], str) and row[1].endswith(".cc") and os.path.isfile(row[1])]
        assert cc3 and any("jt_raw_" in open(p).read() and "jt_off_" in open(p).read() for p in cc3), (
            f"Expected inner-contiguous broadcast vector load in ParallelPass, checked {cc3}"
        )

        with jt.profile_scope() as rep4:
            y4 = x4 + b4
            y4.sync(True)
        cc4 = [row[1] for row in rep4[1:] if isinstance(row[1], str) and row[1].endswith(".cc") and os.path.isfile(row[1])]
        assert cc4 and any("jt_bcast_" in open(p).read() and "range2" in open(p).read() for p in cc4), (
            f"Expected hoisted inner-broadcast load with trailing span guard in ParallelPass, checked {cc4}"
        )
        del x3, b3, x4, b4, y3, y4
        jt.gc()


def test_g1_vectorize_inner_loop_emits_packed_and_tail_on_multidim_nests():
    """P1-4: Verify vectorize_inner_loop structural affine matcher emits jt_base_,
    packed vector loads/stores, and scalar remainder loop on (7,16), (9,17), (3,5,20),
    while never hoisting guarded ReindexOp loads out of overflow checks."""
    cdir = jt.compiler.cache_path + "/jit"
    with jt.flag_scope(use_cuda=1, jit_tier="1", use_nvrtc=0, no_fuse=0), jt.no_grad():
        for shape in [(7, 16), (9, 17), (3, 5, 20)]:
            rng = np.random.RandomState(400 + len(shape) * 31 + shape[-1])
            x_np = rng.randn(*shape).astype(np.float32)
            b_np = rng.randn(*shape[:-1], 1).astype(np.float32)
            x = jt.array(x_np)
            b = jt.array(b_np)
            jt.sync([x, b], True)

            # 1. Non-collapsed index + binary nest: vectorizes BOTH input load and output store!
            with jt.profile_scope() as rep_idx:
                y_idx = x + jt.index(shape, len(shape) - 1).float32()
                y_idx.sync(True)
            idx_ref = x_np + np.broadcast_to(np.arange(shape[-1], dtype=np.float32), shape)
            np.testing.assert_allclose(y_idx.numpy(), idx_ref, rtol=1e-5, atol=1e-5)
            cc_idx = [row[1] for row in rep_idx[1:] if isinstance(row[1], str) and row[1].endswith(".cc") and os.path.isfile(row[1])]
            if not cc_idx:
                cc_idx = sorted(glob.glob(cdir + "/*index*.cc"), key=os.path.getmtime, reverse=True)[:5]
            assert any(
                "jt_base_" in open(f).read() and "jt_raw_" in open(f).read() and "jt_vecs * " in open(f).read()
                for f in cc_idx
            ), f"Expected vectorize_inner_loop codegen (jt_base_ + jt_raw_ + tail) for index_add {shape}, checked {cc_idx}"

            # 2. Non-collapsed ReindexOp nest (including out-of-bounds overflow rows)
            if len(shape) == 2:
                y_r = x.reindex(shape, ["i0", "i1"]) + b.reindex(shape, ["i0", "0"])
                y_oob = x.reindex(shape, ["i0-2", "i1"]) + b.reindex(shape, ["i0-2", "0"])
                jt.sync([y_r, y_oob], True)
                np.testing.assert_allclose(y_r.numpy(), x_np + b_np, rtol=1e-5, atol=1e-5)
                ref_oob = np.zeros_like(x_np)
                ref_oob[2:] = x_np[:-2] + b_np[:-2]
                np.testing.assert_allclose(y_oob.numpy(), ref_oob, rtol=1e-5, atol=1e-5)
                del y_r, y_oob
            else:
                y_r = x.reindex(shape, ["i0", "i1", "i2"]) + b.reindex(shape, ["i0", "i1", "0"])
                jt.sync([y_r], True)
                np.testing.assert_allclose(y_r.numpy(), x_np + b_np, rtol=1e-5, atol=1e-5)
                del y_r
            del x, b, y_idx
            jt.gc()


def test_g1_broadcast_autograd_parity():
    rng = np.random.RandomState(99)
    x_np = rng.randn(4, 16, 64).astype(np.float32)
    sc_np = rng.randn(4, 1, 64).astype(np.float32)
    sh_np = rng.randn(4, 1, 64).astype(np.float32)

    def run_bwd(use_cuda, use_nvrtc):
        with jt.flag_scope(use_cuda=use_cuda, jit_tier="1", use_nvrtc=use_nvrtc, cuda_kernel_math="strict"):
            x = jt.array(x_np)
            sc = jt.array(sc_np)
            sh = jt.array(sh_np)
            y = jt.nn.relu(x * (1.0 + sc) + sh)
            loss = (y * y).sum()
            gx, gsc, gsh = jt.grad(loss, [x, sc, sh])
            jt.sync([gx, gsc, gsh], True)
            out = (gx.numpy().copy(), gsc.numpy().copy(), gsh.numpy().copy())
            del x, sc, sh, y, loss, gx, gsc, gsh
            jt.gc()
            return out

    g_nvrtc = run_bwd(1, 1)
    g_nvcc = run_bwd(1, 0)
    g_cpu = run_bwd(0, 0)
    for a, b, c in zip(g_nvrtc, g_nvcc, g_cpu):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(a, c, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# P0-1: Large-count signed int32 tail overflow safety (Tier-0 + NVRTC)
# ---------------------------------------------------------------------------

def test_p0_large_count_no_int32_tail_overflow_tier0_and_nvrtc():
    """Verify n near INT32_MAX (e.g. (1<<31) - 65535*256 + 256) never wraps
    signed int32 in vectorized tail loops or block-count ceiling arithmetic."""
    n_big = (1 << 31) - 65535 * 256 + 256  # 2130706944 (~2.0 GiB as uint8)
    jt.gc()
    with jt.flag_scope(use_cuda=1, jit_tier="0", use_nvrtc=0, no_fuse=1), jt.no_grad():
        guard_pre = jt.full((4096,), 0xA5, dtype="uint8")
        src = jt.array(np.array([42], dtype=np.uint8))
        jt.sync([guard_pre, src], True)
        n_odd = n_big + 5
        out_bcast = jt.broadcast(src, [n_odd])
        guard_post = jt.full((4096,), 0x5A, dtype="uint8")
        jt.sync([out_bcast, guard_post], True)
        assert np.all(guard_pre.numpy() == 0xA5), "Prefix guard corrupted!"
        assert np.all(guard_post.numpy() == 0x5A), "Suffix guard corrupted!"
        assert np.all(out_bcast[:32].numpy() == 42)
        assert np.all(out_bcast[n_odd - 32:].numpy() == 42)
        del out_bcast
        jt.gc()

        # Also exercise k_fill_scalar_vec16 with large odd count
        out_fill = jt.full((n_big + 7,), 77, dtype="uint8")
        jt.sync([out_fill], True)
        assert np.all(guard_pre.numpy() == 0xA5), "Prefix guard corrupted by fill!"
        assert np.all(guard_post.numpy() == 0x5A), "Suffix guard corrupted by fill!"
        assert np.all(out_fill[:32].numpy() == 77)
        assert np.all(out_fill[n_big + 7 - 32:].numpy() == 77)
        del out_fill, guard_pre, guard_post, src
        jt.gc()

    # Exercise NVRTC generated vectorized tail with large odd count
    with jt.flag_scope(use_cuda=1, jit_tier="1", use_nvrtc=1, no_fuse=0), jt.no_grad():
        x = jt.full((n_big + 3,), 10, dtype="uint8")
        jt.sync([x], True)
        s0 = jt.core._nvrtc_stats()
        y = x + jt.cast(5, "uint8")
        jt.sync([y], True)
        s1 = jt.core._nvrtc_stats()
        assert s1[3] > s0[3], f"Expected NVRTC launch on large uint8 add, got {s0} -> {s1}"
        assert np.all(y[:32].numpy() == 15)
        assert np.all(y[n_big + 3 - 32:].numpy() == 15)
        del x, y
        jt.gc()


# ---------------------------------------------------------------------------
# G2: Precompiled Tier-0 CUDA vectorized fast paths & broadcast elision
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_g2_tier0_cuda_vectorized_unary_binary_bcast_ternary_reduce(dtype):
    rng = np.random.RandomState(1234)
    x_np = rng.randn(4, 16, 64).astype(np.float32)
    y_np = (np.abs(rng.randn(4, 16, 64)) + 0.5).astype(np.float32)
    b_inner_np = (np.abs(rng.randn(1, 1, 64)) + 0.5).astype(np.float32)
    b_row_np = (np.abs(rng.randn(4, 16, 1)) + 0.5).astype(np.float32)
    x4_np = rng.randn(2, 16, 28, 28).astype(np.float32)
    b4_np = (np.abs(rng.randn(1, 16, 1, 1)) + 0.5).astype(np.float32)
    m_np = rng.randn(4, 16, 64) > 0
    m_b_np = rng.randn(4, 1, 64) > 0
    m_r_np = rng.randn(4, 16, 1) > 0

    def run_tier(tier):
        with jt.flag_scope(use_cuda=1, jit_tier=tier, use_nvrtc=0, cuda_kernel_math="strict"), jt.no_grad():
            x = jt.array(x_np).cast(dtype)
            y = jt.array(y_np).cast(dtype)
            bi = jt.array(b_inner_np).cast(dtype)
            br = jt.array(b_row_np).cast(dtype)
            x4 = jt.array(x4_np).cast(dtype)
            b4 = jt.array(b4_np).cast(dtype)
            m = jt.array(m_np)
            mb = jt.array(m_b_np)
            mr = jt.array(m_r_np)
            z0 = jt.zeros((1,), dtype=dtype)
            jt.sync_all(True)

            out = {}
            with jt.flag_scope(no_fuse=1):
                out["u_relu"] = jt.nn.relu(x)
                out["u_sigmoid"] = jt.sigmoid(x)
                out["u_exp"] = jt.exp(x * jt.cast(0.25, dtype))
                out["b_add_contig"] = x + y
                out["b_sub_contig"] = x - y
                out["b_mul_contig"] = x * y
                out["b_div_contig"] = x / y
                out["b_max_contig"] = jt.maximum(x, y)
                out["b_add_scalar_r"] = x + jt.cast(1.25, dtype)
                out["b_sub_scalar_l"] = jt.cast(1.25, dtype) - x
                out["b_add_inner_r"] = x + bi
                out["b_sub_inner_l"] = bi - x
                out["b_mul_row_r"] = x * br
                out["b_div_row_l"] = br / y
                out["b_nchw_28"] = x4 + b4
                out["bcast_row"] = jt.broadcast(br, x.shape)
                out["bcast_inner"] = jt.broadcast(bi, x.shape)
                out["bcast_scalar"] = jt.broadcast(z0 + jt.cast(3.5, dtype), x.shape)
                out["where_contig"] = jt.where(m, x, y)
                out["where_bcast_m"] = jt.where(mb, x, y)
                out["where_bcast_row"] = jt.where(mr, x, br)
                out["where_scalar_y"] = jt.where(m, x, jt.cast(0.0, dtype))
                out["red_sum"] = x.sum(dim=-1)
                out["red_mean"] = x.mean(dim=-1)
                out["red_max"] = x.max(dim=-1)
                out["red_min"] = x.min(dim=-1)
                out["red_prod"] = (x * jt.cast(0.1, dtype) + jt.cast(1.0, dtype)).prod(dim=-1)
                jt.sync(list(out.values()), True)
            res = {k: _to_f32_np(v).copy() for k, v in out.items()}
            del x, y, bi, br, x4, b4, m, mb, mr, z0, out
            jt.gc()
            return res

    s0 = jt.core._jit_tier_stats()
    got = run_tier("0")
    s1 = jt.core._jit_tier_stats()
    assert (s1[1] + s1[2]) - (s0[1] + s0[2]) >= 20, f"Expected Tier-0 op executions, stats: {s0} -> {s1}"
    ref = run_tier("1")

    for k in ref:
        if k in ("red_sum", "red_mean") and dtype in ("float16", "bfloat16"):
            tol = 2e-2
        elif dtype in ("float16", "bfloat16"):
            tol = 1e-2
        else:
            tol = 1e-5
        np.testing.assert_allclose(
            got[k], ref[k], rtol=tol, atol=tol, equal_nan=True,
            err_msg=f"Tier-0 vs Tier-1 mismatch on {k} ({dtype})",
        )


def test_g2_tier0_half_reduce_nan_and_empty():
    for dtype in ("float16", "bfloat16"):
        arr = np.ones((4, 64), dtype=np.float32)
        arr[2, 17] = np.nan
        with jt.flag_scope(use_cuda=1, jit_tier="0", use_nvrtc=0, no_fuse=1, amp_reg=32), jt.no_grad():
            x = jt.array(arr).cast(dtype)
            empty = jt.zeros((4, 0), dtype=dtype)
            jt.sync([x, empty], True)
            mx = _to_f32_np(x.max(dim=-1))
            mn = _to_f32_np(x.min(dim=-1))
            sm_empty = _to_f32_np(empty.sum(dim=-1))
            assert np.isnan(mx[2]) and np.isnan(mn[2])
            assert mx[0] == 1.0 and mn[0] == 1.0
            np.testing.assert_array_equal(sm_empty, np.zeros(4, dtype=np.float32))
            del x, empty
            jt.gc()


def test_g2_tier0_bf16_large_magnitude_cancellation_strict_math():
    """P1-3 & P2-2: Verify BF16 Add/Mean warp-shuffle reduction accumulates in
    double under strict math + amp_reg=32 so finite opposing 2^127 sums cancel
    cleanly to 0.0 instead of overflowing FP32 to (+inf)+(-inf)=NaN."""
    big = np.float32(2.0 ** 127)
    arr = np.tile(np.array([big, big, -big, -big], dtype=np.float32), (4, 16))  # (4, 64)
    with jt.flag_scope(use_cuda=1, jit_tier="0", use_nvrtc=0, cuda_kernel_math="strict", amp_reg=32), jt.no_grad():
        x = jt.array(arr).cast("bfloat16")
        b = jt.zeros((4, 1), dtype="bfloat16")
        jt.sync([x, b], True)
        # Standalone 1D sum/mean can use eager CUB; fused unary/broadcast and
        # multi-axis reductions execute directly through Tier-0 k_reduce_block_half<true, double>.
        cases = [
            ("unary_sum", lambda: jt.negative(x).sum(dim=-1)),
            ("unary_mean", lambda: jt.negative(x).mean(dim=-1)),
            ("bcast_sum", lambda: (x + b).sum(dim=-1)),
            ("bcast_mean", lambda: (x + b).mean(dim=-1)),
            ("multi_noncontig_sum", lambda: x.reshape(2, 2, 64).sum(dims=(0, 2))),
            ("multi_fused_sum", lambda: jt.negative(x).reshape(2, 2, 64).sum(dims=(1, 2))),
        ]
        for name, fn in cases:
            s0 = jt.core._jit_tier_stats()
            v = fn()
            jt.sync([v], True)
            s1 = jt.core._jit_tier_stats()
            assert (s1[1] + s1[2]) > (s0[1] + s0[2]), (
                f"Expected Tier-0 execution for BF16 {name}, got {s0} -> {s1}"
            )
            got = _to_f32_np(v)
            assert np.all(np.isfinite(got)), f"BF16 {name} produced non-finite values: {got}"
            np.testing.assert_array_equal(got, np.zeros_like(got), err_msg=f"BF16 {name} cancellation mismatch")
            del v
        del x, b
        jt.gc()


def test_g2_tier0_broadcast_elision_multiconsumer_stop_fuse_and_slice_offsets():
    """P2-2: Directly exercise fused broadcast elision, multi-consumer broadcasts,
    stop_fuse() boundaries, and non-zero source/destination slice offsets in Tier-0."""
    rng = np.random.RandomState(555)
    x_np = rng.randn(4, 16, 40).astype(np.float32)
    y_np = rng.randn(4, 16, 40).astype(np.float32)
    b_np = rng.randn(1, 16, 1).astype(np.float32)
    sc_np = rng.randn(4, 1, 32).astype(np.float32)
    sh_np = rng.randn(4, 1, 32).astype(np.float32)
    m_np = rng.randn(4, 16, 40) > 0

    def run_all(tier):
        with jt.flag_scope(use_cuda=1, jit_tier=tier, use_nvrtc=0, no_fuse=0, cuda_kernel_math="strict"), jt.no_grad():
            x = jt.array(x_np).bfloat16()
            y = jt.array(y_np).bfloat16()
            b = jt.array(b_np).bfloat16()
            sc = jt.array(sc_np).bfloat16()
            sh = jt.array(sh_np).bfloat16()
            m = jt.array(m_np)
            jt.sync_all(True)

            # 1. Elided scalar & broadcast inside FusedOp (AdaLN + scalar scale)
            elided_scalar = x * jt.cast(0.5, "bfloat16")
            elided_adaln = x[:, :, :32] * (jt.cast(1.0, "bfloat16") + sc) + sh
            # 2. Multi-consumer broadcast intermediate inside one FusedOp
            b_exp = b.broadcast(x.shape)
            multi_cons = (x + b_exp) * (x - b_exp)
            # 3. stop_fuse boundary forces materialization between producer and consumer
            b_mat = b.broadcast(x.shape).stop_fuse()
            after_stop_fuse = (x + b_mat) + y
            # 4. Non-zero source slice offsets (unaligned + aligned)
            xs = x[1:, :, 3:35]
            ys = y[1:, :, 5:37]
            ms = m[1:, :, 3:35]
            bs = b[:, :, :]
            slice_bcast = xs + bs
            slice_where = jt.where(ms, xs, ys)
            jt.sync([elided_scalar, elided_adaln, multi_cons, after_stop_fuse, slice_bcast, slice_where], True)
            out = {
                "elided_scalar": _to_f32_np(elided_scalar).copy(),
                "elided_adaln": _to_f32_np(elided_adaln).copy(),
                "multi_cons": _to_f32_np(multi_cons).copy(),
                "after_stop_fuse": _to_f32_np(after_stop_fuse).copy(),
                "slice_bcast": _to_f32_np(slice_bcast).copy(),
                "slice_where": _to_f32_np(slice_where).copy(),
            }
            del x, y, b, sc, sh, m, elided_scalar, elided_adaln, b_exp, multi_cons
            del b_mat, after_stop_fuse, xs, ys, ms, bs, slice_bcast, slice_where
            jt.gc()
            return out

    s0 = jt.core._jit_tier_stats()
    got = run_all("0")
    s1 = jt.core._jit_tier_stats()
    assert s1[2] - s0[2] >= 4, f"Expected Tier-0 fused executions, stats: {s0} -> {s1}"
    ref = run_all("1")
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-2, atol=1e-2, err_msg=f"Tier-0 fused mismatch on {k}")

    # Verify broadcast elision saves full-size temp allocation on x * 0.5 (16 MB tensor -> < 4 MB peak delta)
    with jt.flag_scope(use_cuda=1, jit_tier="0", use_nvrtc=0, no_fuse=0), jt.no_grad():
        big = jt.ones((4096, 1024), dtype="float32")  # 16 MiB
        jt.sync([big], True)
        jt.gc()
        base_used = jt.core.device_memory_used(0)
        jt.core.reset_device_memory_peak(0)
        out = big * 0.5
        jt.sync([out], True)
        peak_alloc = jt.core.device_memory_peak(0)
        # Expect only output (16 MiB) + tiny 4B scalar temp, NOT +32 MiB from materialized broadcast!
        extra_bytes = peak_alloc - base_used
        assert extra_bytes < (20 << 20), f"Broadcast temp was not elided! extra_bytes={extra_bytes}"
        del big, out
        jt.gc()


# ---------------------------------------------------------------------------
# G4: Multi-tensor single-launch Fused AdamW + host fast paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_g4_native_adamw_eager_and_graph_200_params_parity(dtype, monkeypatch):
    """P2-3: Directly instrument eager vs graph dispatch and verify full 200-param parity."""
    from jittor._runtime import dispatch as jt_dispatch

    rng = np.random.RandomState(2026)
    shapes = [(64, 64), (64,), (12,), (17,), (0, 8)] * 40  # 200 parameters
    init_p = [rng.randn(*s).astype(np.float32) for s in shapes]
    init_g = [rng.randn(*s).astype(np.float32) * 0.1 for s in shapes]

    orig_eager = jt.core._try_cuda_eager_fused_adamw
    orig_select = jt_dispatch.select_kernel

    def run_native(fused_flag, eager_ready):
        eager_hits = [0]
        graph_hits = [0]

        def spy_eager(*args, **kwargs):
            ok = orig_eager(*args, **kwargs)
            if ok:
                eager_hits[0] += 1
            return ok

        def spy_select(op_name, ctx=None):
            fn = orig_select(op_name, ctx) if ctx is not None else orig_select(op_name)
            if op_name == "optim.adamw_fused" and fn is not None:
                def wrapped(*a, **kw):
                    graph_hits[0] += 1
                    return fn(*a, **kw)
                wrapped._is_builtin_cuda_fused_adamw = getattr(fn, "_is_builtin_cuda_fused_adamw", False)
                return wrapped
            return fn

        with monkeypatch.context() as mp:
            mp.setattr(jt.core, "_try_cuda_eager_fused_adamw", spy_eager)
            mp.setattr("jittor.optim.algorithms.adam.select_kernel", spy_select)
            with jt.flag_scope(use_cuda=1):
                params = [jt.array(a).cast(dtype) for a in init_p]
                grads = [jt.array(a).cast(dtype).stop_grad() for a in init_g]
                jt.sync_all(True)
                eps_val = 1e-4 if dtype in ("float16", "bfloat16") else 1e-8
                opt = jt.optim.AdamW(
                    params, lr=1e-3, betas=(0.9, 0.999), eps=eps_val,
                    weight_decay=0.01, fused=fused_flag,
                )
                if eager_ready:
                    # Materialize initial zero moment buffers so step 1 also runs eager
                    jt.sync_all(True)
                for _ in range(3):
                    for pg in opt.param_groups:
                        pg["grads"] = grads if eager_ready else [g * 1.0 for g in grads]
                    opt.step()
                    jt.sync_all(True)
                assert all(s == 3 for s in opt.param_groups[0]["param_steps"])
                out_p = [_to_f32_np(p).copy() for p in params]
                del params, grads, opt
                jt.gc()
                return out_p, eager_hits[0], graph_hits[0]

    got_eager, eh1, gh1 = run_native(True, True)
    got_graph, eh2, gh2 = run_native(True, False)
    ref_unfused, eh3, gh3 = run_native(False, True)

    assert eh1 == 3 and gh1 == 0, f"Expected eager path (3/0), got eager={eh1}, graph={gh1}"
    assert eh2 == 0 and gh2 == 3, f"Expected graph FusedAdamwOp path (0/3), got eager={eh2}, graph={gh2}"
    assert eh3 == 0 and gh3 == 0

    tol = 1e-2 if dtype in ("float16", "bfloat16") else 1e-5
    eager_vs_graph_tol = 1e-2 if dtype == "bfloat16" else (1e-3 if dtype == "float16" else 1e-6)
    for i, (ge, gg, ru) in enumerate(zip(got_eager, got_graph, ref_unfused)):
        np.testing.assert_allclose(
            ge, gg, rtol=eager_vs_graph_tol, atol=eager_vs_graph_tol,
            err_msg=f"eager vs FusedAdamwOp mismatch at param {i} ({dtype})",
        )
        np.testing.assert_allclose(
            ge, ru, rtol=tol, atol=tol,
            err_msg=f"fused vs unfused mismatch at param {i} ({dtype})",
        )


@pytest.mark.parametrize("fused_flag", [True, False])
def test_g4_native_adamw_grad_realigned_after_cpu_to_cuda_migration(fused_flag):
    """P1-1: Migrating a parameter CPU->CUDA between opt.backward() and opt.step()
    must realign pg['grads'] and apply the optimizer update instead of discarding it."""
    p_init = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float32)
    with jt.flag_scope(use_cuda=0):
        p = jt.array(p_init)
        p.start_grad()
        opt = jt.optim.AdamW([p], lr=0.1, betas=(0.9, 0.999), eps=1e-8,
                             weight_decay=0.01, fused=fused_flag)
        loss = (p * p).sum()
        opt.backward(loss)
        jt.sync_all(True)

    # Migrate parameter in-place from CPU to CUDA after backward(), before step()
    p.update(p.cuda())
    jt.sync([p], True)

    with jt.flag_scope(use_cuda=1):
        opt.step()
        jt.sync_all(True)

    assert list(opt.param_groups[0]["param_steps"]) == [1], (
        f"param_steps did not advance after CPU->CUDA migration (fused={fused_flag})"
    )
    # Exact analytical step-1 AdamW reference for loss = sum(p^2) => g = 2*p
    g_ref = 2.0 * p_init
    p_ref = p_init * (1.0 - 0.1 * 0.01)
    m_ref = 0.1 * g_ref
    v_ref = 0.001 * g_ref * g_ref
    step_size = 0.1 / (1.0 - 0.9)
    corr = np.sqrt(1.0 - 0.999)
    p_ref = p_ref - m_ref * step_size / (np.sqrt(v_ref) / corr + 1e-8)
    np.testing.assert_allclose(p.numpy(), p_ref, rtol=1e-5, atol=1e-5)
    del p, opt, loss
    jt.gc()


def test_g4_native_adamw_iterator_provider_not_double_consumed():
    """P1-2: Native AdamW must consume single-pass iterator/generator providers
    exactly once and advance param_steps cleanly across steps."""
    with jt.flag_scope(use_cuda=1):
        p = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        g = jt.array(np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)).stop_grad()
        jt.sync([p, g], True)
        opt = jt.optim.AdamW([p], lr=0.1, weight_decay=0.0, fused=True)
        calls = [0]

        def gen_provider(active, lr, b0, b1, wd, eps):
            calls[0] += 1
            for (pi, mi, vi, gi, _step) in active:
                yield (pi - lr * gi, mi + gi, vi + gi * gi)

        try:
            with override_kernel("optim.adamw_fused", "cuda", gen_provider):
                for _ in range(2):
                    opt.param_groups[0]["grads"] = [g]
                    opt.step()
                    jt.sync_all(True)
            assert calls[0] == 2
            assert list(opt.param_groups[0]["param_steps"]) == [2]
            np.testing.assert_allclose(p.numpy(), np.array([0.9, 1.9, 2.9, 3.9], dtype=np.float32), atol=1e-6)
            np.testing.assert_allclose(opt.param_groups[0]["m"][0].numpy(), np.full(4, 1.0, dtype=np.float32), atol=1e-6)
            np.testing.assert_allclose(opt.param_groups[0]["values"][0].numpy(), np.full(4, 0.5, dtype=np.float32), atol=1e-6)
        finally:
            del p, g, opt
            jt.gc()


def test_g4_fused_adamw_over_256_tensors_and_dynamic_n_reuse():
    """P2-3: Exercise N = 1 -> 256 -> 300 -> 1 in one process, verify EVERY
    param, moment, and variance against NumPy, and verify zero recompilations
    across changing N."""
    rng = np.random.RandomState(77)
    cdir = jt.compiler.cache_path + "/jit"

    def np_adamw_step1(p, g):
        p_new = p * (1.0 - 1e-3 * 0.01)
        m_new = 0.1 * g
        v_new = 0.001 * g * g
        step_size = 1e-3 / (1.0 - 0.9)
        corr = np.sqrt(1.0 - 0.999)
        p_new = p_new - m_new * step_size / (np.sqrt(v_new) / corr + 1e-8)
        return p_new, m_new, v_new

    so_after_first = None
    with jt.flag_scope(use_cuda=1):
        for n_tensors in (1, 256, 300, 1):
            shapes = [(32,) if i % 3 else (17,) for i in range(n_tensors)]
            p_np = [rng.randn(*s).astype(np.float32) for s in shapes]
            g_np = [rng.randn(*s).astype(np.float32) * 0.05 for s in shapes]
            params = [jt.array(a) for a in p_np]
            moments = [jt.zeros(s, dtype="float32") for s in shapes]
            variances = [jt.zeros(s, dtype="float32") for s in shapes]
            grads = [jt.array(a).stop_grad() for a in g_np]
            step = jt.array(1.0, dtype="float64").stop_grad()
            jt.sync_all(True)

            out = jt.fused_adamw(params, moments, variances, grads, step, 1e-3, 0.9, 0.999, 0.01, 1e-8)
            jt.sync(list(out), True)

            cur_so = set(glob.glob(cdir + "/*fused_adamw*.so"))
            if so_after_first is None:
                so_after_first = cur_so
            else:
                new_so = cur_so - so_after_first
                assert not new_so, f"Dynamic-N JIT key should reuse compiled FusedAdamwOp across N={n_tensors}, got new {new_so}"

            for idx in range(n_tensors):
                rp, rm, rv = np_adamw_step1(p_np[idx], g_np[idx])
                np.testing.assert_allclose(out[idx].numpy(), rp, rtol=1e-5, atol=1e-6, err_msg=f"N={n_tensors} param[{idx}]")
                np.testing.assert_allclose(out[n_tensors + idx].numpy(), rm, rtol=1e-5, atol=1e-6, err_msg=f"N={n_tensors} m[{idx}]")
                np.testing.assert_allclose(out[2 * n_tensors + idx].numpy(), rv, rtol=1e-5, atol=1e-6, err_msg=f"N={n_tensors} v[{idx}]")
            del params, moments, variances, grads, step, out
            jt.gc()


def test_g4_realign_state_buffers_fast_path_and_zero_vram_growth():
    from jittor.optim import base as optim_base
    with jt.flag_scope(use_cuda=1):
        params = [jt.randn(64, 64) for _ in range(32)]
        grads = [jt.randn(64, 64).stop_grad() for _ in range(32)]
        jt.sync_all(True)
        opt = jt.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
        pg = opt.param_groups[0]
        state_lists = None
        try:
            pg["grads"] = grads
            # param_steps is excluded; grads is included when non-None and also aligned -> C++ fast path True!
            state_lists = [
                v for k, v in pg.items()
                if k not in optim_base._NON_STATE_KEYS and type(v) is list and len(v) == len(params)
            ]
            assert len(state_lists) == 3  # m, values, grads
            if optim_base._OPTIM_STATE_BUFFERS_ALIGNED is not None:
                assert optim_base._OPTIM_STATE_BUFFERS_ALIGNED(params, state_lists, jt.core.Var)

            # Warm up and verify zero peak GPU VRAM growth across repeated steps
            for _ in range(3):
                pg["grads"] = grads
                opt.step()
                jt.sync_all(True)
            state_lists = None
            jt.gc()
            mem_before = jt.get_mem_info().total_cuda_used
            jt.core.reset_device_memory_peak(0)
            peak_alloc_1 = None
            peak_res_1 = None
            for step_idx in range(20):
                pg["grads"] = grads
                opt.step()
                jt.sync_all(True)
                if step_idx == 0:
                    peak_alloc_1 = jt.core.device_memory_peak(0)
                    peak_res_1 = jt.core.device_memory_reserved_peak(0)
            peak_alloc_20 = jt.core.device_memory_peak(0)
            peak_res_20 = jt.core.device_memory_reserved_peak(0)
            jt.gc()
            mem_after = jt.get_mem_info().total_cuda_used
            assert mem_after <= mem_before + 4096, f"Unexpected GPU VRAM growth: {mem_before} -> {mem_after}"
            assert peak_alloc_20 <= peak_alloc_1 + 4096, f"Peak alloc grew across steps: {peak_alloc_1} -> {peak_alloc_20}"
            assert peak_res_20 <= peak_res_1 + 4096, f"Peak reserved grew across steps: {peak_res_1} -> {peak_res_20}"
        finally:
            state_lists = None
            pg = None
            opt = None
            grads = None
            params = None
            jt.gc()
