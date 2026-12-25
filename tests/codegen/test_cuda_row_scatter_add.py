import os
import unittest
import numpy as np
import jittor as jt
from _helpers.child_process import run_child_script


def _has_cuda():
    return bool(jt.has_cuda and jt.compiler.is_cuda)


def _generated_sources(rep):
    parts = []
    for row in rep[1:]:
        fname = row[1]
        if fname and os.path.exists(fname):
            with open(fname, "r", errors="ignore") as f:
                parts.append(f.read())
    return "\n".join(parts)


class TestCudaRowScatterAdd(unittest.TestCase):
    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_wide_and_high_collision_scatter_add_dtypes(self):
        rng = np.random.default_rng(2026)
        cases = [
            (16, (512,), (128,), "bfloat16", 3e-2),       # high-collision pair bf16
            (16, (512,), (128,), "float16", 2e-2),        # high-collision pair fp16
            (16, (512,), (129,), "bfloat16", 3e-2),       # high-collision odd scalar bf16
            (16, (512,), (129,), "float16", 2e-2),        # high-collision odd scalar fp16
            (16, (512,), (128,), "float32", 1e-4),        # float32 D>4 generic parity
            (256, (1024,), (512,), "bfloat16", 3e-2),     # source-centric WPR=1 bf16
            (256, (200,), (1024,), "float16", 2e-2),      # source-centric WPR=4 fp16
            (512, (1024,), (512,), "float32", 1e-4),      # float32 wide fallback parity
            (256, (4, 64), (128,), "bfloat16", 3e-2),     # 2D index (embedding backward)
            (256, (4, 64), (128,), "float32", 1e-4),      # 2D index float32
            (128, (64,), (8, 16), "bfloat16", 3e-2),      # 3D target (merged IV2=-2)
            (128, (4, 32), (8, 16), "bfloat16", 3e-2),    # 2D index + 3D target (merged IV2=-2)
            (128, (4, 32), (8, 16), "float32", 1e-4),     # 2D index + 3D target f32
            (128, (257,), (1,), "float32", 1e-4),         # singleton D=1 wave43 f32
            (128, (257,), (3,), "bfloat16", 3e-2),        # narrow odd D bf16
            (128, (257,), (4,), "float32", 1e-4),         # D<=4 wave43 f32 path
        ]
        for N, idx_shape, trail, dtype, tol in cases:
            for idx_dtype in ("int64", "int32"):
                base_f32 = (rng.standard_normal((N,) + trail) * 0.25).astype(np.float32)
                src_f32 = (rng.standard_normal(idx_shape + trail) * 0.1).astype(np.float32)
                idx_np = rng.integers(-N, N - 1, size=idx_shape, dtype=idx_dtype)
                idx_np = np.where(idx_np == -1, 0, idx_np).astype(idx_dtype)
                with jt.flag_scope(auto_convert_64_to_32=0):
                    idx_jt = jt.array(idx_np)
                self.assertEqual(str(idx_jt.dtype), idx_dtype)
                base_jt = jt.array(base_f32).cast(dtype)
                src_jt = jt.array(src_f32).cast(dtype)
                jt.sync([base_jt, src_jt, idx_jt])

                ref = base_jt.numpy().astype(np.float64).copy()
                src_ref = src_jt.numpy().astype(np.float64)
                flat_idx = idx_np.reshape(-1) % N
                flat_src = src_ref.reshape(-1, *trail)
                np.add.at(ref, flat_idx, flat_src)

                out = jt.ops.setitem(base_jt, (idx_jt,) + (slice(None),) * len(trail), src_jt, "add")
                got = out.numpy().astype(np.float64)
                np.testing.assert_allclose(
                    got, ref, rtol=tol, atol=tol,
                    err_msg=f"Mismatch for N={N} idx={idx_shape} trail={trail} dtype={dtype} idx_dtype={idx_dtype}",
                )
                np.testing.assert_array_equal(out.numpy()[-1], base_jt.numpy()[-1])

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_bf16_high_collision_destination_first_no_overflow(self):
        big = np.float32(2.0 ** 127)
        for D in (64, 65):
            base_np = np.full((1, D), -big, dtype=np.float32)
            src_np = np.zeros((16, D), dtype=np.float32)
            src_np[0, :] = big
            src_np[1, :] = big
            with jt.flag_scope(auto_convert_64_to_32=0):
                idx = jt.zeros((16,), dtype="int64")
            self.assertEqual(str(idx.dtype), "int64")
            base = jt.array(base_np).cast("bfloat16")
            src = jt.array(src_np).cast("bfloat16")
            jt.sync([base, src, idx])

            out = jt.ops.setitem(base, (idx, slice(None)), src, "add")
            got = out.numpy().astype(np.float32)
            self.assertTrue(np.all(np.isfinite(got)), f"D={D} BF16 high-collision overflowed: {got[0, :4]}")
            np.testing.assert_array_equal(got, np.full((1, D), big, dtype=np.float32))

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_higher_rank_and_int64_fast_path_dispatch_codegen(self):
        rng = np.random.default_rng(55)
        with jt.flag_scope(auto_convert_64_to_32=0):
            idx1 = jt.array(rng.integers(0, 128, size=(64,), dtype=np.int64))
            idx2 = jt.array(rng.integers(0, 128, size=(4, 32), dtype=np.int64))
        self.assertEqual(str(idx1.dtype), "int64")
        self.assertEqual(str(idx2.dtype), "int64")

        base3 = jt.zeros((128, 8, 16), dtype="bfloat16")
        src3_1 = jt.ones((64, 8, 16), dtype="bfloat16")
        src3_2 = jt.ones((4, 32, 8, 16), dtype="bfloat16")
        base1 = jt.zeros((128, 1), dtype="float32")
        src1 = jt.ones((64, 1), dtype="float32")
        jt.sync([idx1, idx2, base3, src3_1, src3_2, base1, src1])

        with jt.profile_scope(compile_options={"test_r2_sa_hr1": 1}) as rep1:
            y1 = jt.ops.setitem(base3, (idx1, slice(None), slice(None)), src3_1, "add")
            y1.sync()
        src_hr1 = _generated_sources(rep1)
        self.assertIn("try_fast_row_scatter_add<", src_hr1)
        self.assertIn("VST0 int64", src_hr1)

        with jt.profile_scope(compile_options={"test_r2_sa_hr2": 1}) as rep2:
            y2 = jt.ops.setitem(base3, (idx2, slice(None), slice(None)), src3_2, "add")
            y2.sync()
        src_hr2 = _generated_sources(rep2)
        self.assertIn("try_fast_row_scatter_add<", src_hr2)
        self.assertIn("VST0 int64", src_hr2)

        with jt.profile_scope(compile_options={"test_r2_sa_d1": 1}) as rep3:
            y3 = jt.ops.setitem(base1, (idx1, slice(None)), src1, "add")
            y3.sync()
        src_d1 = _generated_sources(rep3)
        self.assertIn("try_fast_row_scatter_add<", src_d1)
        self.assertIn("VST0 int64", src_d1)

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_nan_signed_zero_and_untouched_row_bitwise_preservation(self):
        for N, M, D in [(16, 512, 64), (16, 512, 65), (64, 128, 64)]:
            for dtype in ("float16", "bfloat16"):
                base_f32 = np.zeros((N, D), dtype=np.float32)
                base_f32[-1, : D // 2] = np.float32(-0.0)
                base_f32[-1, D // 2 :] = np.float32(np.nan)
                base_f32[0, 0] = np.float32(np.nan)
                src_f32 = np.full((M, D), 0.125, dtype=np.float32)
                src_f32[0, 1] = np.float32(np.nan)
                idx_np = np.arange(M, dtype=np.int64) % (N - 1)
                with jt.flag_scope(auto_convert_64_to_32=0):
                    idx = jt.array(idx_np)
                base = jt.array(base_f32).cast(dtype)
                src = jt.array(src_f32).cast(dtype)
                jt.sync([base, src, idx])
                untouched_bits = base.numpy()[-1].view(np.uint16).copy()

                out = jt.ops.setitem(base, (idx, slice(None)), src, "add")
                out_np = out.numpy()
                np.testing.assert_array_equal(out_np[-1].view(np.uint16), untouched_bits)
                self.assertTrue(np.isnan(out_np[0, 0].astype(np.float32)))
                self.assertTrue(np.isnan(out_np[0, 1].astype(np.float32)))

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_sliced_index_unaligned_source_and_aliasing_fallback(self):
        rng = np.random.default_rng(77)
        N, M, D = 16, 256, 64
        with jt.flag_scope(auto_convert_64_to_32=0):
            full_idx = jt.array(rng.integers(0, N, size=(400,), dtype=np.int64))
        self.assertEqual(str(full_idx.dtype), "int64")
        idx_slice = full_idx[37 : 37 + M]

        for N_u, M_u in [(16, 300), (64, 128)]:
            with jt.flag_scope(auto_convert_64_to_32=0):
                idx_u = jt.array(rng.integers(0, N_u, size=(M_u,), dtype=np.int64))
            for dtype, tol in [("bfloat16", 3e-2), ("float16", 2e-2)]:
                src_buf = jt.array((rng.standard_normal((1 + M_u * D,)) * 0.1).astype(np.float32)).cast(dtype)
                base_u = jt.array((rng.standard_normal((N_u, D)) * 0.2).astype(np.float32)).cast(dtype)
                jt.sync([src_buf, base_u, idx_u])
                src_unaligned = src_buf[1:].reshape(M_u, D)
                ref_u = base_u.numpy().astype(np.float64).copy()
                np.add.at(ref_u, idx_u.numpy(), src_unaligned.numpy().astype(np.float64))
                out_u = jt.ops.setitem(base_u, (idx_u, slice(None)), src_unaligned, "add")
                np.testing.assert_allclose(out_u.numpy().astype(np.float64), ref_u, rtol=tol, atol=tol)

        shared = jt.array((rng.standard_normal((N + 8, D)) * 0.2).astype(np.float32)).cast("bfloat16")
        with jt.flag_scope(auto_convert_64_to_32=0):
            idx_ov = jt.array(rng.integers(0, N, size=(12,), dtype=np.int64))
        jt.sync([shared, idx_ov])
        dst_view = shared[:N]
        src_view = shared[4:16]
        ref_ov = dst_view.numpy().astype(np.float64).copy()
        np.add.at(ref_ov, idx_ov.numpy(), src_view.numpy().astype(np.float64))
        out_ov = jt.ops.setitem(dst_view, (idx_ov, slice(None)), src_view, "add")
        np.testing.assert_allclose(out_ov.numpy().astype(np.float64), ref_ov, rtol=3e-2, atol=3e-2)

        for dtype, tol in [("bfloat16", 3e-2), ("float16", 2e-2), ("float32", 1e-4)]:
            base = jt.array((rng.standard_normal((N, D)) * 0.2).astype(np.float32)).cast(dtype)
            src = jt.array((rng.standard_normal((M, D)) * 0.1).astype(np.float32)).cast(dtype)
            jt.sync([base, src, idx_slice])
            ref = base.numpy().astype(np.float64).copy()
            idx_np = idx_slice.numpy()
            src_ref = src.numpy().astype(np.float64)
            for m in range(M):
                ref[idx_np[m], ::-1] += src_ref[m]
            out = jt.ops.setitem(base, (idx_slice, slice(None, None, -1)), src, "add")
            np.testing.assert_allclose(out.numpy().astype(np.float64), ref, rtol=tol, atol=tol)

        base = jt.array((rng.standard_normal((N, D)) * 0.2).astype(np.float32)).cast("bfloat16")
        src_part = jt.array((rng.standard_normal((M, 32)) * 0.1).astype(np.float32)).cast("bfloat16")
        jt.sync([base, src_part])
        idx_np = idx_slice.numpy()
        ref_p = base.numpy().astype(np.float64).copy()
        ref_s = base.numpy().astype(np.float64).copy()
        sp_np = src_part.numpy().astype(np.float64)
        for m in range(M):
            ref_p[idx_np[m], 8:40] += sp_np[m]
            ref_s[idx_np[m], ::2] += sp_np[m]
        np.testing.assert_allclose(
            jt.ops.setitem(base, (idx_slice, slice(8, 40)), src_part, "add").numpy().astype(np.float64),
            ref_p, rtol=3e-2, atol=3e-2,
        )
        np.testing.assert_allclose(
            jt.ops.setitem(base, (idx_slice, slice(None, None, 2)), src_part, "add").numpy().astype(np.float64),
            ref_s, rtol=3e-2, atol=3e-2,
        )

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    @jt.flag_scope(use_cuda=1)
    def test_embedding_backward_parity(self):
        rng = np.random.default_rng(88)
        for dtype, tol in [("bfloat16", 3e-2), ("float32", 1e-4)]:
            V, D = 512, 256
            w_np = (rng.standard_normal((V, D)) * 0.1).astype(np.float32)
            idx_np = rng.integers(0, V, size=(8, 64), dtype=np.int64)
            go_np = (rng.standard_normal((8, 64, D)) * 0.1).astype(np.float32)
            with jt.flag_scope(auto_convert_64_to_32=0):
                idx = jt.array(idx_np)
            self.assertEqual(str(idx.dtype), "int64")
            w = jt.array(w_np).cast(dtype)
            go = jt.array(go_np).cast(dtype)
            jt.sync([w, idx, go])

            y = w[idx]
            gw = jt.grad((y * go).sum(), w)
            ref = np.zeros((V, D), dtype=np.float64)
            np.add.at(ref, idx_np.reshape(-1), go.numpy().astype(np.float64).reshape(-1, D))
            np.testing.assert_allclose(gw.numpy().astype(np.float64), ref, rtol=tol, atol=tol)

    @unittest.skipIf(not _has_cuda(), "Cuda not found")
    def test_oob_int64_and_high_collision_traps_in_subprocess(self):
        # A CUDA device trap ends the child context, so run each OOB case in an
        # isolated child process and validate that failure came specifically
        # from the bounds diagnostic or CUDA device trap (rejecting silent
        # returns, unrelated Python exceptions, and unrelated compile errors).
        cases = [
            (16, 300, 64, 16),          # high-collision packed pair, idx == N
            (16, 300, 65, -17),         # high-collision odd scalar, idx == -N-1
            (64, 128, 64, 1 << 32),     # source-centric packed pair, 64-bit 2**32 OOB
        ]
        for N, M, D, bad_val in cases:
            expected_tokens = (
                f"index {bad_val} is out of bounds for dimension 0 with size {N}",
                "out of bounds",
                "illegal instruction",
                "cudaerrorillegalinstruction",
                "device-side assert",
                "cudaerrorassert",
            )
            script = f"""
import numpy as np, jittor as jt
jt.flags.use_cuda = 1
jt.flags.auto_convert_64_to_32 = 0
N, M, D, bad_val = {N}, {M}, {D}, {bad_val}
idx_np = np.zeros((M,), dtype=np.int64)
idx_np[M // 2] = bad_val
idx = jt.array(idx_np)
assert str(idx.dtype) == "int64", str(idx.dtype)
base = jt.zeros((N, D), dtype="bfloat16")
src = jt.ones((M, D), dtype="bfloat16")
jt.sync([idx, base, src])
print("SCATTER_READY", flush=True)
try:
    out = jt.ops.setitem(base, (idx, slice(None)), src, "add")
    val = out.numpy()
except RuntimeError as e:
    msg = str(e)
    print("CAUGHT_OOB_RUNTIME_ERROR:", msg, flush=True)
    low = msg.lower()
    expected = {expected_tokens!r}
    if any(tok in low for tok in expected):
        raise SystemExit(0)
    raise SystemExit(4)
print("RETURNED", val.shape, flush=True)
raise SystemExit(3)
"""
            res = run_child_script(
                script, text=True, timeout=180, crash_isolated=True,
                name=f"scatter_oob_{N}_{D}",
            )
            out_txt = (res.stdout or "") + (res.stderr or "")
            self.assertIn(
                "SCATTER_READY", out_txt,
                f"OOB child did not reach kernel launch (N={N}, M={M}, D={D}, bad={bad_val}): {out_txt}",
            )
            self.assertNotIn("RETURNED", out_txt)
            low = out_txt.lower()
            has_expected_diag = any(tok in low for tok in expected_tokens)
            if res.returncode == 0:
                self.assertIn(
                    "CAUGHT_OOB_RUNTIME_ERROR:", out_txt,
                    f"OOB child exited 0 without verified RuntimeError (N={N}, M={M}, D={D}, bad={bad_val}): {out_txt}",
                )
                self.assertTrue(
                    has_expected_diag,
                    f"OOB child caught unrelated RuntimeError (N={N}, M={M}, D={D}, bad={bad_val}): {out_txt}",
                )
            else:
                self.assertLess(
                    res.returncode, 0,
                    f"OOB child failed with unexpected exit code {res.returncode} (N={N}, M={M}, D={D}, bad={bad_val}): {out_txt}",
                )


if __name__ == "__main__":
    unittest.main()
