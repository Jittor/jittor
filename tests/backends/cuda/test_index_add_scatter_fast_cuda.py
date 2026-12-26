import textwrap
import numpy as np
import pytest
import jittor as jt
from _helpers.capability import require_accelerator
from _helpers.child_process import run_child_script


def _to_f32(v):
    return v.cast("float32").numpy() if str(v.dtype) in ("float16", "bfloat16") else v.numpy()


def _controlled_dup_indices(rng, n, vocab, dup_frac):
    n_uniq = max(1, min(vocab, int(round(n * (1.0 - dup_frac)))))
    uniq = rng.choice(vocab, size=n_uniq, replace=False).astype(np.int64)
    if n <= n_uniq:
        idx = uniq[:n].copy()
    else:
        extra = rng.choice(uniq, size=n - n_uniq, replace=True).astype(np.int64)
        idx = np.concatenate([uniq, extra])
    rng.shuffle(idx)
    return idx


class TestIndexAddScatterFastCuda:
    @pytest.fixture(autouse=True)
    def _cuda_scope(self):
        require_accelerator("cuda")
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            yield

    def test_index_add_overflow_and_cancellation_regressions(self):
        # P0-1: Duplicate aggregation MUST NOT regress finite results to +inf or cancel precision.
        # 1. FP16 vec2 & scalar overflow: base=-40000, idx=[0,0], src=[40000,40000] -> +40000 (not +inf).
        for inner in (16, 17, 64, 65):
            base = jt.array(np.full((2, inner), -40000.0, dtype=np.float32)).cast("float16")
            src = jt.array(np.full((16, inner), 0.0, dtype=np.float32))
            src_np = np.zeros((16, inner), dtype=np.float32)
            src_np[0, :] = 40000.0
            src_np[1, :] = 40000.0
            src = jt.array(src_np).cast("float16")
            idx = jt.array(np.array([0, 0] + [1] * 14, dtype=np.int64), dtype="int64")
            out = _to_f32(base.index_add(0, idx, src, alpha=1.0))
            assert np.all(np.isfinite(out)), out
            np.testing.assert_allclose(out[0], 40000.0, rtol=1e-2, atol=1e-2)

            # Same with alpha=2.0 and src=20000.
            src_np2 = np.zeros((16, inner), dtype=np.float32)
            src_np2[0, :] = 20000.0
            src_np2[1, :] = 20000.0
            out2 = _to_f32(base.index_add(0, idx, jt.array(src_np2).cast("float16"), alpha=2.0))
            assert np.all(np.isfinite(out2)), out2
            np.testing.assert_allclose(out2[0], 40000.0, rtol=1e-2, atol=1e-2)

        # 2. BF16 extreme FP32 subtotal overflow fallback: base=-3e38, src=[3e38, 3e38] -> +3e38 (not +inf).
        for inner in (16, 17, 64, 65):
            base_bf = jt.array(np.full((2, inner), -3e38, dtype=np.float32)).cast("bfloat16")
            src_np = np.zeros((16, inner), dtype=np.float32)
            src_np[0, :] = 3e38
            src_np[1, :] = 3e38
            idx = jt.array(np.array([0, 0] + [1] * 14, dtype=np.int64), dtype="int64")
            out_bf = _to_f32(base_bf.index_add(0, idx, jt.array(src_np).cast("bfloat16"), alpha=1.0))
            assert np.all(np.isfinite(out_bf[0])), out_bf[0]
            np.testing.assert_allclose(out_bf[0], _to_f32(jt.array(np.array([3e38], dtype=np.float32)).cast("bfloat16"))[0], rtol=2e-2)

        # 3. Cancellation precision: FP16 (-2048 + 2048 + 1 == 1), BF16 (-256 + 256 + 1 == 1), FP32 (-16777216 + 16777216 + 1 == 1).
        for dt, mag in [("float16", 2048.0), ("bfloat16", 256.0), ("float32", 16777216.0)]:
            for inner in (16, 17, 64, 65):
                base = jt.array(np.full((2, inner), -mag, dtype=np.float32)).cast(dt)
                src_np = np.zeros((16, inner), dtype=np.float32)
                src_np[0, :] = mag
                src_np[1, :] = 1.0
                idx = jt.array(np.array([0, 0] + [1] * 14, dtype=np.int64), dtype="int64")
                out = _to_f32(base.index_add(0, idx, jt.array(src_np).cast(dt)))
                np.testing.assert_allclose(out[0], 1.0, rtol=0.0, atol=0.0)

        # 4. scatter_add pack overflow & cancellation (including non-adjacent duplicate pack [3, 5, 3, 7]).
        for dt, bval, s0, s1, expected in [
            ("float16", -40000.0, 40000.0, 40000.0, 40000.0),
            ("float16", -2048.0, 2048.0, 1.0, 1.0),
            ("bfloat16", -256.0, 256.0, 1.0, 1.0),
            ("float32", -16777216.0, 16777216.0, 1.0, 1.0),
        ]:
            base = jt.array(np.full((2, 16), bval, dtype=np.float32)).cast(dt)
            idx_np = np.tile(np.array([3, 5, 3, 7] + list(range(8, 16)) * 16, dtype=np.int64)[:128], (2, 1))
            src_np = np.zeros((2, 128), dtype=np.float32)
            src_np[:, 0] = s0
            src_np[:, 2] = s1
            out = _to_f32(base.scatter(1, jt.array(idx_np, dtype="int64"), jt.array(src_np).cast(dt), reduce="add"))
            assert np.all(np.isfinite(out[:, 3])), out[:, 3]
            np.testing.assert_allclose(out[:, 3], expected, rtol=1e-2, atol=1e-2)

    def test_index_add_dup_patterns_and_all_chunk_regimes(self):
        rng = np.random.default_rng(123)
        # Shapes covering:
        # - vocab >= idx_len (for true zero_dup & controlled dup rates!)
        # - r_chunk = 16, 32, 64, 128
        # - partial final chunk (idx_len=65, inner=17)
        # - odd & even inner (scalar vs vec2)
        # - outer > 1 and Grid-Y reuse
        cases = [
            (1, 256, 32, 16),     # inner<64 fast path
            (1, 256, 32, 64),     # chunk_agg r_chunk=16, exact vec2, zero_dup possible
            (1, 512, 65, 65),     # chunk_agg partial final chunk, odd inner (scalar + edge)
            (1, 1024, 256, 256),  # chunk_agg r_chunk=16 (gx=2), multi-chunk, vec2
            (32, 128, 256, 64),   # chunk_agg r_chunk=32 (32*4*1=128<256)
            (64, 128, 256, 64),   # chunk_agg r_chunk=64 (64*4*1=256)
            (128, 128, 256, 64),  # chunk_agg r_chunk=128 (128*2*1=256)
            (1, 2048, 1024, 127), # odd inner, multi-chunk
        ]
        for dt, rtol, atol in [("float32", 1e-4, 1e-4), ("float16", 3e-2, 3e-2), ("bfloat16", 5e-2, 5e-2)]:
            for idx_dt in ("int32", "int64"):
                for outer, vocab, idx_len, inner in cases:
                    for pat_name, dup_frac in [
                        ("zero_dup", 0.0),
                        ("dup_12pct", 0.125),
                        ("dup_50pct", 0.5),
                        ("dup_100pct", 1.0),
                        ("neg_bounds", -1.0),
                    ]:
                        if pat_name == "zero_dup" and idx_len > vocab:
                            continue
                        if pat_name == "neg_bounds":
                            idx_np = rng.integers(-vocab, vocab, size=idx_len, dtype=np.int64)
                            idx_np[0] = -vocab
                            idx_np[-1] = -1
                        else:
                            idx_np = _controlled_dup_indices(rng, idx_len, vocab, dup_frac)
                        pos_idx = np.where(idx_np < 0, idx_np + vocab, idx_np)
                        assert np.all((pos_idx >= 0) & (pos_idx < vocab))

                        shape_b = (vocab, inner) if outer == 1 else (outer, vocab, inner)
                        shape_s = (idx_len, inner) if outer == 1 else (outer, idx_len, inner)
                        dim = 0 if outer == 1 else 1
                        alpha = -0.5 if pat_name == "dup_50pct" else 1.0
                        # Use small exact integer-representable values for exact routing verification!
                        base_np = rng.integers(-4, 5, size=shape_b).astype(np.float32) * 0.25
                        src_np = rng.integers(-4, 5, size=shape_s).astype(np.float32) * 0.25

                        base_jt = jt.array(base_np).cast(dt)
                        src_jt = jt.array(src_np).cast(dt)
                        idx_jt = jt.array(idx_np, dtype=idx_dt)

                        ref = _to_f32(base_jt).astype(np.float64).copy()
                        src_q = _to_f32(src_jt).astype(np.float64)
                        if outer == 1:
                            np.add.at(ref, pos_idx, src_q * alpha)
                        else:
                            for o in range(outer):
                                np.add.at(ref[o], pos_idx, src_q[o] * alpha)

                        out = base_jt.index_add(dim, idx_jt, src_jt, alpha=alpha)
                        np.testing.assert_allclose(
                            _to_f32(out), ref.astype(np.float32),
                            rtol=rtol, atol=atol,
                            err_msg=f"dt={dt} idx={idx_dt} pat={pat_name} case={(outer, vocab, idx_len, inner)}",
                        )

    def test_index_add_edge_cases_grid_y_empty_misaligned_and_int32(self):
        # 1. Grid-Y reuse (outer > 65535 with idx_len=16 -> total_work=65536 > 65535!), both inner<64 and chunk_agg inner=64.
        outer = 65536
        for gy_inner in (16, 64):
            base = jt.zeros((outer, 4, gy_inner), dtype="bfloat16")
            src = jt.ones((outer, 16, gy_inner), dtype="bfloat16")
            idx = jt.array(np.array([0, 1, 0, 2] * 4, dtype=np.int64), dtype="int64")
            out = _to_f32(base.index_add(1, idx, src))
            assert out.shape == (outer, 4, gy_inner)
            np.testing.assert_allclose(out[0, 0], 8.0)
            np.testing.assert_allclose(out[65535, 0], 8.0)
            np.testing.assert_allclose(out[65535, 1], 4.0)
            np.testing.assert_allclose(out[65535, 2], 4.0)
            np.testing.assert_allclose(out[65535, 3], 0.0)

        # 2. Empty tensors: idx_len=0, outer=0, inner=0.
        b = jt.ones((8, 16), dtype="float16")
        out_e0 = _to_f32(b.index_add(0, jt.zeros((0,), dtype="int64"), jt.zeros((0, 16), dtype="float16")))
        np.testing.assert_allclose(out_e0, np.ones((8, 16), dtype=np.float32))
        out_e1 = jt.zeros((0, 8, 16), dtype="float16").index_add(
            1, jt.zeros((16,), dtype="int64"), jt.zeros((0, 16, 16), dtype="float16")
        )
        assert tuple(out_e1.shape) == (0, 8, 16)
        out_e2 = jt.zeros((8, 0), dtype="float16").index_add(
            0, jt.zeros((16,), dtype="int64"), jt.zeros((16, 0), dtype="float16")
        )
        assert tuple(out_e2.shape) == (8, 0)

        # 3. Misaligned FP16 storage (1-element storage offset -> odd byte address % 4 == 2, forces VEC2=false!), inner=16 & inner=64.
        for mis_w in (16, 64):
            raw_b = jt.zeros((1 + 8 * mis_w,), dtype="float16")
            raw_s = jt.ones((1 + 32 * mis_w,), dtype="float16")
            view_b = raw_b[1:].reshape((8, mis_w))
            view_s = raw_s[1:].reshape((32, mis_w))
            idx_m = jt.array(np.array([0, 3, 0, 7] * 8, dtype=np.int64), dtype="int64")
            out_m = _to_f32(view_b.index_add(0, idx_m, view_s))
            np.testing.assert_allclose(out_m[0], 16.0)
            np.testing.assert_allclose(out_m[3], 8.0)
            np.testing.assert_allclose(out_m[7], 8.0)
            np.testing.assert_allclose(out_m[1], 0.0)

        # 4. int32 index_add (hits k_index_add_fast_t).
        rng = np.random.default_rng(77)
        idx_np = rng.integers(0, 16, size=100, dtype=np.int64)
        base_i = rng.integers(-10, 10, size=(16, 32), dtype=np.int32)
        src_i = rng.integers(-5, 5, size=(100, 32), dtype=np.int32)
        ref_i = base_i.copy()
        np.add.at(ref_i, idx_np, src_i * 3)
        out_i = jt.array(base_i, dtype="int32").index_add(
            0, jt.array(idx_np, dtype="int64"), jt.array(src_i, dtype="int32"), alpha=3
        )
        np.testing.assert_array_equal(out_i.numpy(), ref_i)

    def test_embedding_backward_dup_ids_parity(self):
        rng = np.random.default_rng(9)
        vocab, seq, dim = 512, 1024, 256
        ids = np.where(np.arange(seq) % 8 == 0, 0, rng.integers(1, 200, size=seq)).astype(np.int64)
        w_np = rng.normal(scale=0.1, size=(vocab, dim)).astype(np.float32)
        g_np = rng.normal(scale=0.1, size=(seq, dim)).astype(np.float32)
        for dt, rtol, atol in [("float32", 1e-4, 1e-4), ("float16", 3e-2, 3e-2), ("bfloat16", 5e-2, 5e-2)]:
            w = jt.array(w_np).cast(dt).start_grad()
            idx = jt.array(ids, dtype="int64")
            out = jt.nn.embedding(idx, w)
            g = jt.array(g_np).cast(dt)
            gw = jt.grad((out * g).sum(), w)
            ref = np.zeros((vocab, dim), dtype=np.float64)
            np.add.at(ref, ids, _to_f32(g).astype(np.float64))
            np.testing.assert_allclose(_to_f32(gw), ref.astype(np.float32), rtol=rtol, atol=atol)

    def test_scatter_and_scatter_add_lastdim_and_nonlastdim(self):
        rng = np.random.default_rng(55)
        for outer, x_dim, idx_dim in [(64, 256, 128), (32, 128, 33), (128, 1024, 256)]:
            for idx_dt in ("int32", "int64"):
                idx_uniq = np.stack([rng.permutation(x_dim)[:idx_dim] for _ in range(outer)], axis=0).astype(np.int64)
                for dt in ("float32", "float16", "bfloat16", "int32", "int64"):
                    if dt in ("int32", "int64"):
                        base_np = rng.integers(-20, 20, size=(outer, x_dim), dtype=np.int64 if dt == "int64" else np.int32)
                        src_np = rng.integers(-20, 20, size=(outer, idx_dim), dtype=base_np.dtype)
                    else:
                        base_np = rng.integers(-16, 17, size=(outer, x_dim)).astype(np.float32) * 0.5
                        src_np = rng.integers(-16, 17, size=(outer, idx_dim)).astype(np.float32) * 0.5
                    base_jt = jt.array(base_np, dtype=dt) if dt in ("int32", "int64") else jt.array(base_np).cast(dt)
                    src_jt = jt.array(src_np, dtype=dt) if dt in ("int32", "int64") else jt.array(src_np).cast(dt)
                    idx_jt = jt.array(idx_uniq, dtype=idx_dt)
                    out = base_jt.scatter(1, idx_jt, src_jt)
                    ref = _to_f32(base_jt).copy()
                    np.put_along_axis(ref, idx_uniq, _to_f32(src_jt), axis=1)
                    np.testing.assert_allclose(_to_f32(out), ref, rtol=1e-5, atol=1e-5)

                idx_dup = rng.integers(0, 8, size=(outer, idx_dim), dtype=np.int64)
                for dt, rtol, atol in [("float32", 1e-4, 1e-4), ("float16", 3e-2, 3e-2), ("bfloat16", 5e-2, 5e-2), ("int32", 0, 0)]:
                    if dt == "int32":
                        base_np = rng.integers(-10, 10, size=(outer, x_dim), dtype=np.int32)
                        src_np = rng.integers(-5, 5, size=(outer, idx_dim), dtype=np.int32)
                        base_jt = jt.array(base_np, dtype="int32")
                        src_jt = jt.array(src_np, dtype="int32")
                    else:
                        base_np = rng.normal(scale=0.1, size=(outer, x_dim)).astype(np.float32)
                        src_np = rng.normal(scale=0.1, size=(outer, idx_dim)).astype(np.float32)
                        base_jt = jt.array(base_np).cast(dt)
                        src_jt = jt.array(src_np).cast(dt)
                    idx_jt = jt.array(idx_dup, dtype=idx_dt)
                    out = base_jt.scatter(1, idx_jt, src_jt, reduce="add")
                    ref = _to_f32(base_jt).astype(np.float64).copy()
                    sq = _to_f32(src_jt).astype(np.float64)
                    for o in range(outer):
                        np.add.at(ref[o], idx_dup[o], sq[o])
                    if dt == "int32":
                        np.testing.assert_array_equal(out.numpy(), ref.astype(np.int32))
                    else:
                        np.testing.assert_allclose(_to_f32(out), ref.astype(np.float32), rtol=rtol, atol=atol)

        # Non-last-dim scatter assign (unique indices, inner=7) & scatter_add (inner=32).
        outer, x_dim, idx_dim, inner = 8, 16, 12, 7
        idx_u3d = np.stack([
            np.stack([rng.permutation(x_dim)[:idx_dim] for _ in range(inner)], axis=1)
            for _ in range(outer)
        ], axis=0).astype(np.int64)
        base_u3d = jt.array(rng.integers(-10, 10, size=(outer, x_dim, inner)).astype(np.float32))
        src_u3d = jt.array(rng.integers(-10, 10, size=(outer, idx_dim, inner)).astype(np.float32))
        out_u3d = base_u3d.scatter(1, jt.array(idx_u3d, dtype="int64"), src_u3d)
        ref_u3d = base_u3d.numpy().copy()
        np.put_along_axis(ref_u3d, idx_u3d, src_u3d.numpy(), axis=1)
        np.testing.assert_array_equal(out_u3d.numpy(), ref_u3d)

        inner2 = 32
        idx_3d = rng.integers(0, 6, size=(outer, idx_dim, inner2), dtype=np.int64)
        base_3d = jt.array(rng.normal(scale=0.1, size=(outer, x_dim, inner2)).astype(np.float32))
        src_3d = jt.array(rng.normal(scale=0.1, size=(outer, idx_dim, inner2)).astype(np.float32))
        out_3d = base_3d.scatter(1, jt.array(idx_3d, dtype="int64"), src_3d, reduce="add")
        ref_3d = base_3d.numpy().astype(np.float64).copy()
        s_3d = src_3d.numpy().astype(np.float64)
        for o in range(outer):
            for k in range(idx_dim):
                for j in range(inner2):
                    ref_3d[o, idx_3d[o, k, j], j] += s_3d[o, k, j]
        np.testing.assert_allclose(out_3d.numpy(), ref_3d.astype(np.float32), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "op_kind,idx_dt,bad",
        [
            ("index_add_bf16", "int64", 16),
            ("index_add_bf16", "int64", -17),
            ("index_add_bf16", "int64", -2**63),
            ("index_add_bf16", "int64", 2**63 - 1),
            ("index_add_bf16", "int64", 2**32 + 1),
            ("index_add_fp32", "int32", -17),
            ("scatter_assign", "int64", 16),
            ("scatter_add", "int64", 2**32 + 1),
        ],
    )
    def test_oob_index_fault_isolated(self, op_kind, idx_dt, bad):
        # Each device trap invalidates its CUDA context; isolate in a fresh child process.
        source = textwrap.dedent(f"""
            import numpy as np
            import jittor as jt
            with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
                op_kind = {op_kind!r}
                if op_kind == "index_add_bf16":
                    base = jt.zeros((16, 64), dtype="bfloat16")
                    src = jt.ones((32, 64), dtype="bfloat16")
                    arr = np.zeros(32, dtype=np.{idx_dt})
                    arr[-1] = {bad}
                    idx = jt.array(arr, dtype={idx_dt!r})
                    dim, size = 0, 16
                    fn = lambda: base.index_add(0, idx, src).cast("float32").numpy()
                elif op_kind == "index_add_fp32":
                    base = jt.zeros((16, 64), dtype="float32")
                    src = jt.ones((32, 64), dtype="float32")
                    arr = np.zeros(32, dtype=np.{idx_dt})
                    arr[-1] = {bad}
                    idx = jt.array(arr, dtype={idx_dt!r})
                    dim, size = 0, 16
                    fn = lambda: base.index_add(0, idx, src).numpy()
                elif op_kind == "scatter_assign":
                    base = jt.zeros((8, 16), dtype="float32")
                    src = jt.ones((8, 128), dtype="float32")
                    arr = np.zeros((8, 128), dtype=np.{idx_dt})
                    arr[0, -1] = {bad}
                    idx = jt.array(arr, dtype={idx_dt!r})
                    dim, size = 1, 16
                    fn = lambda: base.scatter(1, idx, src).numpy()
                else:
                    base = jt.zeros((8, 16), dtype="bfloat16")
                    src = jt.ones((8, 128), dtype="bfloat16")
                    arr = np.zeros((8, 128), dtype=np.{idx_dt})
                    arr[0, -1] = {bad}
                    idx = jt.array(arr, dtype={idx_dt!r})
                    dim, size = 1, 16
                    fn = lambda: base.scatter(1, idx, src, reduce="add").cast("float32").numpy()
                try:
                    fn()
                except RuntimeError as error:
                    msg = str(error)
                    assert f"index {bad} is out of bounds for dimension {{dim}} with size {{size}}" in msg, msg
                    print("FAULT_RECORDED", flush=True)
                else:
                    raise AssertionError("expected RuntimeError")
        """)
        result = run_child_script(source, text=True, timeout=180, crash_isolated=True, name=f"oob_{op_kind}")
        assert result.returncode == 0 and "FAULT_RECORDED" in result.stdout, result.stdout + result.stderr

    def test_index_add_odd_final_element_and_128row_and_ultrahot(self):
        # 1. Odd total-element 16-bit tensor (1, 17): boundary-safe interior+edge path
        #    ensures final lane index 16 never performs an OOB 32-bit atomicCAS even under sm_52 PTX.
        for dt in ("float16", "bfloat16"):
            # Odd total-element (1, 17) exercises k_index_add_16f_interior_t + k_index_add_16f_edge_t.
            base = jt.zeros((1, 17), dtype=dt)
            src = jt.ones((16, 17), dtype=dt)
            idx = jt.array(np.zeros(16, dtype=np.int64), dtype="int64")
            out = base.index_add(0, idx, src)
            np.testing.assert_allclose(out.cast("float32").numpy(), np.full((1, 17), 16.0, dtype=np.float32), atol=1e-2)

            # Odd total-element (1, 17) scatter_add exercises k_scatter_add_16f_interior_t + edge.
            base_s = jt.zeros((1, 17), dtype=dt)
            idx_s = jt.array(np.full((1, 128), 16, dtype=np.int64), dtype="int64")
            src_s = jt.ones((1, 128), dtype=dt)
            out_s = base_s.scatter(1, idx_s, src_s, reduce="add")
            got_s = out_s.cast("float32").numpy()
            assert got_s[0, 16] == 128.0 and np.all(got_s[0, :16] == 0.0)

        # 2. Full 128-row bitonic chunk network + multi-outer (outer=128, vocab=512, idx_len=256, inner=64)
        rng = np.random.default_rng(77)
        idx_np = rng.integers(0, 512, size=256, dtype=np.int64)
        idx_np[:40] = 7   # hot duplicate triggers sort+agg path (>= 5 hits)
        idx_np[40:80] = 311
        for dt in ("float16", "bfloat16"):
            base_np = rng.normal(scale=0.1, size=(128, 512, 64)).astype(np.float32)
            src_np = rng.normal(scale=0.1, size=(128, 256, 64)).astype(np.float32)
            base = jt.array(base_np).cast(dt)
            src = jt.array(src_np).cast(dt)
            out = base.index_add(1, jt.array(idx_np, dtype="int64"), src)
            ref = base.cast("float32").numpy().astype(np.float64)
            np.add.at(ref, (slice(None), idx_np, slice(None)), src.cast("float32").numpy().astype(np.float64))
            tol = 5e-2 if dt == "bfloat16" else 1e-2
            np.testing.assert_allclose(out.cast("float32").numpy(), ref.astype(np.float32), rtol=tol, atol=tol)

        # 3. Ultra-hot 1..3 unique-target SMEM 4-way reduction path + FP32-CAS overflow/cancellation (inner=64)
        for dt in ("float16", "bfloat16"):
            # 1 unique target (n_runs == 1): 64 rows hitting row 0 with +/-40000 in FP16
            base_u = jt.full((4, 64), -40000.0 if dt == "float16" else -2048.0, dtype=dt)
            vals = np.full((64, 64), 1.0, dtype=np.float32)
            if dt == "float16":
                vals[:2, :] = 40000.0
                vals[2:, :] = 0.0
                expected_row0 = 40000.0
            else:
                vals[0, :] = 2048.0
                vals[1:, :] = 1.0
                expected_row0 = 63.0
            src_u = jt.array(vals).cast(dt)
            idx_u = jt.zeros((64,), dtype="int64")
            out_u = base_u.index_add(0, idx_u, src_u).cast("float32").numpy()
            assert np.all(np.isfinite(out_u)), f"non-finite output for {dt}"
            np.testing.assert_allclose(out_u[0], np.full(64, expected_row0, dtype=np.float32), rtol=1e-2, atol=1.0)

            # 2 unique targets (n_runs == 2) + odd inner=65 (VEC2=False ultra-hot reduction)
            base_odd = jt.zeros((4, 65), dtype=dt)
            src_odd = jt.ones((64, 65), dtype=dt)
            idx_odd = jt.array(np.array([0, 2] * 32, dtype=np.int64), dtype="int64")
            out_odd = base_odd.index_add(0, idx_odd, src_odd).cast("float32").numpy()
            np.testing.assert_allclose(out_odd[0], 32.0, atol=1e-2)
            np.testing.assert_allclose(out_odd[2], 32.0, atol=1e-2)
            np.testing.assert_allclose(out_odd[1], 0.0, atol=1e-2)

    def test_scatter_assign_lastdim_aligned_and_misaligned(self):
        rng = np.random.default_rng(101)
        outer, x_dim, idx_dim = 8, 1024, 512
        for dt in ("float32", "float16", "bfloat16", "int32", "int64"):
            # Build unique targets per row so scatter assign is deterministic.
            idx_full = np.stack([rng.permutation(x_dim)[:idx_dim + 1] for _ in range(outer)]).astype(np.int64)
            src_full = rng.integers(-50, 50, size=(outer, idx_dim + 1)).astype(np.float32 if "float" in dt else np.int64)
            # Aligned slice [:, :512] -> hits k_scatter_assign_lastdim_vec_t<N=wide>
            base_a = jt.zeros((outer, x_dim), dtype=dt)
            idx_a = jt.array(idx_full[:, :idx_dim], dtype="int64")
            src_a = jt.array(src_full[:, :idx_dim]).cast(dt)
            out_a = base_a.scatter(1, idx_a, src_a)
            ref_a = np.zeros((outer, x_dim), dtype=src_a.numpy().dtype)
            np.put_along_axis(ref_a, idx_full[:, :idx_dim], src_a.numpy(), axis=1)
            np.testing.assert_array_equal(out_a.numpy(), ref_a)

            # Contiguous but misaligned storage offset view (1 element past base pointer):
            # hits try_scatter_assign_fast scalar/N=1 fallback rather than strided scatter.
            idx_flat = np.concatenate([np.zeros(1, dtype=np.int64), idx_full[:, :idx_dim].reshape(-1)])
            src_flat = np.concatenate([np.zeros(1, dtype=src_full.dtype), src_full[:, :idx_dim].reshape(-1)])
            raw_i = jt.array(idx_flat, dtype="int64")
            raw_s = jt.array(src_flat).cast(dt)
            raw_i.sync()
            raw_s.sync()
            idx_m = raw_i[1:].reshape((outer, idx_dim))
            src_m = raw_s[1:].reshape((outer, idx_dim))
            assert idx_m._storage_is_contiguous() and int(idx_m._storage_offset()) == 1
            assert src_m._storage_is_contiguous() and int(src_m._storage_offset()) == 1
            base_m = jt.zeros((outer, x_dim), dtype=dt)
            out_m = base_m.scatter(1, idx_m, src_m)
            np.testing.assert_array_equal(out_m.numpy(), ref_a)

    def test_16f_boundary_safety_odd_and_unaligned_edges(self):
        """Verify odd-length, single-element, strided, untouched-edge, and 2-byte-offset 16-bit safety."""
        import ctypes

        rng = np.random.default_rng(999)
        for dt, rtol, atol in [("float16", 3e-2, 3e-2), ("bfloat16", 5e-2, 5e-2)]:
            for idx_dt in ("int32", "int64"):
                # (a) 4-byte-aligned single-element (1, 1): tail-only unaligned (skip_lo == -1, skip_hi == 0)
                idx1 = jt.array(np.zeros(32, dtype=np.int64), dtype=idx_dt)
                src1 = jt.array(np.full((32, 1), 0.25, dtype=np.float32)).cast(dt)
                base1 = jt.array(np.full((1, 1), 1.0, dtype=np.float32)).cast(dt)
                y1 = base1.index_add(0, idx1, src1, alpha=0.5)
                np.testing.assert_allclose(y1.cast("float32").numpy(), [[5.0]], rtol=rtol, atol=atol)

                # (b) Odd-total (1, 17) index_add (chunk_agg CHECK_BOUNDARY + edge) & (2, 17) (chunk_agg VEC2=False)
                for x_dim in (1, 2):
                    idx_np = rng.integers(0, x_dim, size=64, dtype=np.int64)
                    idx = jt.array(idx_np, dtype=idx_dt)
                    src_np = rng.integers(-2, 3, size=(64, 17)).astype(np.float32) * 0.25
                    base_np = rng.integers(-2, 3, size=(x_dim, 17)).astype(np.float32) * 0.25
                    y = jt.array(base_np).cast(dt).index_add(0, idx, jt.array(src_np).cast(dt), alpha=-0.5)
                    ref = base_np.copy()
                    np.add.at(ref, idx_np, src_np * -0.5)
                    np.testing.assert_allclose(y.cast("float32").numpy(), ref, rtol=rtol, atol=atol)

                # (c) High-duplicate index_add (4,096 and 65,536 duplicates) across both narrow
                # flattened widths (inner < 64) and chunk-aggregated widths (inner >= 64).
                # Because interior and edge kernels share identical local accumulation semantics
                # (chunk boundaries, hash probe, reduction order), these uniform-contribution and
                # single-chunk cases produce bit-identical results across all interior & edge cols
                # (arbitrary multi-chunk floating-point inputs may still exhibit normal atomic order variation).
                idx_4k = jt.array(np.zeros(4096, dtype=np.int64), dtype=idx_dt)
                for cols_dup in (64, 65):
                    src_4k = jt.ones((4096, cols_dup), dtype=dt)
                    y_4k = jt.zeros((1, cols_dup), dtype=dt).index_add(0, idx_4k, src_4k)
                    got_4k = y_4k.cast("float32").numpy()
                    # Chunk-local FP32 accumulation (r_chunk>=16) sums 4096 ones exactly in both FP16 & BF16.
                    np.testing.assert_allclose(got_4k, np.full((1, cols_dup), 4096.0), rtol=0, atol=0)

                if idx_dt == "int64":
                    idx_64k = jt.array(np.zeros(65536, dtype=np.int64), dtype=idx_dt)
                    val_64k = 0.5 if dt == "float16" else 1.0
                    for cols_dup in (1, 7, 15, 16, 17, 64, 65):
                        src_64k = jt.full((65536, cols_dup), val_64k, dtype=dt)
                        y_64k = jt.zeros((1, cols_dup), dtype=dt).index_add(0, idx_64k, src_64k)
                        got_64k = y_64k.cast("float32").numpy()
                        assert np.all(got_64k == got_64k[:, :1]), (dt, cols_dup, got_64k[0, 0], got_64k[0, -1])
                        if cols_dup >= 64:
                            # r_chunk=128: FP16 64*512=32768 exact; BF16 128*512 saturates uniformly at 32768
                            np.testing.assert_allclose(got_64k, np.full((1, cols_dup), 32768.0), rtol=0, atol=0)
                        else:
                            # inner<64 per-element narrow add: FP16 saturates at 1024.0, BF16 at 256.0
                            exp_narrow = 1024.0 if dt == "float16" else 256.0
                            np.testing.assert_allclose(got_64k, np.full((1, cols_dup), exp_narrow), rtol=0, atol=0)

                    # Multi-row single-target, multi-target ([0,1,2,tgt], [0,1,tgt,tgt]), 64-equal targets,
                    # periodic 131*256 aliasing, and nonzero-base saturation across odd & even widths.
                    if dt == "bfloat16":
                        for x_dim_t in (33, 65, 100):
                            tgt = x_dim_t - 1
                            idx_t = jt.array(np.full(65536, tgt, dtype=np.int64), dtype="int32")
                            for w in (15, 17, 64, 65):
                                got_t = jt.zeros((x_dim_t, w), dtype=dt).index_add(
                                    0, idx_t, jt.ones((65536, w), dtype=dt)
                                ).cast("float32").numpy()
                                assert np.all(got_t[tgt] == got_t[tgt, 0]), (x_dim_t, w, got_t[tgt, 0], got_t[tgt, -1])
                                assert np.all(got_t[:tgt] == 0.0)
                        for pat_name, x_dim_t, idx_pat in [
                            ("multi4_33", 33, np.tile(np.array([0, 1, 2, 32], dtype=np.int32), 16384)),
                            ("multi4_100", 100, np.tile(np.array([0, 1, 2, 99], dtype=np.int32), 16384)),
                            ("multi3_100", 100, np.tile(np.array([0, 1, 99, 99], dtype=np.int32), 16384)),
                            ("eq64_65", 65, np.tile(np.arange(64, dtype=np.int32), 1024)),
                            ("eq65_65", 65, (np.arange(65536, dtype=np.int32) % 65).astype(np.int32)),
                            ("alias131_65", 65, np.tile(np.array([0] + [64] * 130, dtype=np.int32), 256)),
                        ]:
                            idx_m = jt.array(idx_pat, dtype="int32")
                            n_rows_m = len(idx_pat)
                            for w in (15, 16, 17, 64, 65):
                                got_m = jt.zeros((x_dim_t, w), dtype=dt).index_add(
                                    0, idx_m, jt.ones((n_rows_m, w), dtype=dt)
                                ).cast("float32").numpy()
                                assert np.all(got_m == got_m[:, :1]), (
                                    pat_name, w, got_m[:, 0][:4], got_m[:, -1][:4], got_m[-1, 0], got_m[-1, -1]
                                )
                        # Nonzero base saturation (base=256.0 BF16, src=1/4096 x 65536 -> uniform 256.0 across all cols)
                        idx_nz64 = jt.array(np.full(65536, 64, dtype=np.int32), dtype="int32")
                        for w in (15, 16, 17, 64, 65):
                            base_nz = jt.full((65, w), 256.0, dtype="bfloat16")
                            src_nz = jt.full((65536, w), 1.0 / 4096.0, dtype="bfloat16")
                            got_nz = base_nz.index_add(0, idx_nz64, src_nz).cast("float32").numpy()
                            assert np.all(got_nz[64] == got_nz[64, 0]), (w, got_nz[64, 0], got_nz[64, -1])
                            np.testing.assert_allclose(got_nz[64], np.full((w,), 256.0), rtol=0, atol=0)
                        # Odd (1, 17) contiguous scatter_add & strided index_add BF16 column consistency (256.0 on all 17 cols)
                        y_sc17 = jt.zeros((1, 17), dtype="bfloat16").scatter(
                            0, jt.zeros((65536, 17), dtype="int32"), jt.ones((65536, 17), dtype="bfloat16"), reduce="add"
                        ).cast("float32").numpy()
                        np.testing.assert_allclose(y_sc17, np.full((1, 17), 256.0), rtol=0, atol=0)
                        src_st17 = jt.ones((17, 65536), dtype="bfloat16").transpose(1, 0)
                        y_iast17 = jt.zeros((1, 17), dtype="bfloat16").index_add(
                            0, jt.zeros((65536,), dtype="int32"), src_st17
                        ).cast("float32").numpy()
                        np.testing.assert_allclose(y_iast17, np.full((1, 17), 256.0), rtol=0, atol=0)
                    else:
                        # Nonzero base saturation FP16 (base=2048.0, src=1/4096 x 65536 -> uniform 2048.0 across all cols)
                        idx_nz64 = jt.array(np.full(65536, 64, dtype=np.int32), dtype="int32")
                        for w in (15, 16, 17, 64, 65):
                            base_nz = jt.full((65, w), 2048.0, dtype="float16")
                            src_nz = jt.full((65536, w), 1.0 / 4096.0, dtype="float16")
                            got_nz = base_nz.index_add(0, idx_nz64, src_nz).cast("float32").numpy()
                            assert np.all(got_nz[64] == got_nz[64, 0]), (w, got_nz[64, 0], got_nz[64, -1])
                            np.testing.assert_allclose(got_nz[64], np.full((w,), 2048.0), rtol=0, atol=0)

                # (d) Misaligned-input slice view + odd (1, 17) output (packed scatter_add CHECK_BOUNDARY + edge)
                for n_cols in (16, 17):
                    raw_np = np.full((n_cols + 2,), 3.5, dtype=np.float32)
                    raw = jt.array(raw_np).cast(dt)
                    raw.sync()
                    sub = raw[1:1 + n_cols].reshape(1, n_cols)
                    idx_np = rng.integers(0, n_cols, size=128, dtype=np.int64)
                    idx_s = jt.array(idx_np.reshape(1, 128), dtype=idx_dt)
                    src_s_np = rng.integers(-2, 3, size=(1, 128)).astype(np.float32) * 0.25
                    y_s = sub.scatter(1, idx_s, jt.array(src_s_np).cast(dt), reduce="add")
                    ref_s = raw_np[1:1 + n_cols].reshape(1, n_cols).copy()
                    for c in range(128):
                        ref_s[0, int(idx_np[c])] += src_s_np[0, c]
                    np.testing.assert_allclose(y_s.cast("float32").numpy(), ref_s, rtol=rtol, atol=atol)
                    raw_after = raw.cast("float32").numpy()
                    assert raw_after[0] == 3.5 and raw_after[-1] == 3.5

                # (e) Strided odd (1, 17) index_add & scatter_add (non-contiguous transposed src/idx)
                src_t_np = rng.integers(-2, 3, size=(17, 64)).astype(np.float32) * 0.25
                src_t = jt.array(src_t_np).cast(dt)
                src_t.sync()
                src_nc = src_t.transpose(1, 0)
                assert not src_nc._storage_is_contiguous()
                idx_st_np = np.zeros(64, dtype=np.int64)
                y_ia_st = jt.zeros((1, 17), dtype=dt).index_add(0, jt.array(idx_st_np, dtype=idx_dt), src_nc, alpha=0.5)
                ref_ia_st = (src_t_np.T * 0.5).sum(axis=0, keepdims=True)
                np.testing.assert_allclose(y_ia_st.cast("float32").numpy(), ref_ia_st, rtol=rtol, atol=atol)

                # Genuinely non-contiguous 2D (128, 3).transpose(1, 0) -> (3, 128) into odd (3, 17)
                idx_sc_t_np = rng.integers(0, 17, size=(128, 3), dtype=np.int64)
                src_sc_t_np = rng.integers(-2, 3, size=(128, 3)).astype(np.float32) * 0.25
                idx_sc_t = jt.array(idx_sc_t_np, dtype=idx_dt)
                src_sc_t = jt.array(src_sc_t_np).cast(dt)
                idx_sc_t.sync()
                src_sc_t.sync()
                idx_sc_nc = idx_sc_t.transpose(1, 0)
                src_sc_nc = src_sc_t.transpose(1, 0)
                assert not idx_sc_nc._storage_is_contiguous() and not src_sc_nc._storage_is_contiguous()
                y_sc_st = jt.zeros((3, 17), dtype=dt).scatter(1, idx_sc_nc, src_sc_nc, reduce="add")
                ref_sc_st = np.zeros((3, 17), dtype=np.float32)
                for row_i in range(3):
                    for c in range(128):
                        ref_sc_st[row_i, int(idx_sc_t_np[c, row_i])] += src_sc_t_np[c, row_i]
                np.testing.assert_allclose(y_sc_st.cast("float32").numpy(), ref_sc_st, rtol=rtol, atol=atol)

                # (f) Non-finite edge replay & untouched -0.0 signbit preservation on odd (3, 17)
                base_nf = jt.zeros((1, 17), dtype=dt)
                src_nf = np.ones((8, 17), dtype=np.float32)
                src_nf[0, 16] = np.inf
                src_nf[1, 16] = -np.inf
                idx_nf = jt.array(np.zeros(8, dtype=np.int64), dtype=idx_dt)
                y_nf = base_nf.index_add(0, idx_nf, jt.array(src_nf).cast(dt))
                got_nf = y_nf.cast("float32").numpy()
                assert np.isnan(got_nf[0, 16]) and np.all(got_nf[0, :16] == 8.0)

                base_nz_np = np.zeros((3, 17), dtype=np.float32)
                base_nz_np[2, 16] = -0.0
                idx_nz = jt.array(np.zeros(16, dtype=np.int64), dtype=idx_dt)
                src_nz = jt.ones((16, 17), dtype=dt)
                y_nz = jt.array(base_nz_np).cast(dt).index_add(0, idx_nz, src_nz)
                got_nz = y_nz.cast("float32").numpy()
                assert got_nz[2, 16] == 0.0 and bool(np.signbit(got_nz[2, 16]))

        # (g) Direct ctypes GPU test with an actual 2-byte-offset destination pointer ((dst_ptr & 3) == 2)
        # flanked by guard sentinels raw[0] and raw[-1], covering contiguous AND strided launchers.
        lib = ctypes.CDLL(jt.core.__file__)
        fn_ia = lib._ZN6jittor19cuda_fast_index_addEPKvS1_S1_PvlllllidiiPNS_10IndexFaultE
        fn_ia.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        fn_sc = lib._ZN6jittor17cuda_fast_scatterEPKvS1_S1_PvllllliiiiPNS_10IndexFaultE
        fn_sc.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        fn_ia_st = lib._ZN6jittor27cuda_fast_index_add_stridedEPKvPKNS_17FastStridedLayoutEiS1_S1_PvliiPKlS7_lS7_lidiiPNS_10IndexFaultE
        fn_ia_st.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p,
        ]
        fn_sc_st = lib._ZN6jittor25cuda_fast_scatter_stridedEPKvPKNS_17FastStridedLayoutEiS1_S1_PvliiPKlS7_S7_S7_liiiiPNS_10IndexFaultE
        fn_sc_st.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_void_p,
        ]

        # Device-resident IndexFault buffer: {int64 index=0, int64 size=0, int dim=-1, int claimed=0}
        fault_buf = jt.array(np.array([0, 0, 0, 0, -1, 0], dtype=np.int32), dtype="int32")
        fault_buf.sync()
        fault_ptr = fault_buf.device_raw_ptr

        for dt, dtype_id in [("float16", 1), ("bfloat16", 2)]:
            # Even n=16 at +2B offset -> skip_lo=0 & skip_hi=15 (both edges unaligned);
            # Odd n=17 at +2B offset -> skip_lo=0 & skip_hi=-1 (head-only unaligned);
            # Single n=1 at +2B offset -> skip_lo=0 & skip_hi=-1.
            for n_cols in (1, 16, 17, 64, 65):
                # 1) cuda_fast_index_add on 2-byte-offset GPU dst (chunk_agg for n>=16, interior+edge for n=1)
                raw_np = np.full((n_cols + 2,), 1.5, dtype=np.float32)
                raw_np[0] = 7.25
                raw_np[-1] = -9.5
                raw = jt.array(raw_np).cast(dt)
                raw.sync()
                dst_ptr = raw.device_raw_ptr + 2
                assert (dst_ptr & 3) == 2

                idx_ia = jt.array(np.zeros(32, dtype=np.int32), dtype="int32")
                src_ia = jt.array(np.full((32, n_cols), 0.25, dtype=np.float32)).cast(dt)
                idx_ia.sync()
                src_ia.sync()
                fn_ia(
                    dst_ptr, idx_ia.device_raw_ptr, src_ia.device_raw_ptr, dst_ptr,
                    n_cols * 2, 1, 1, 32, n_cols, 0, 1.0, dtype_id, 0, fault_ptr,
                )
                jt.sync_all(True)
                got = raw.cast("float32").numpy()
                assert got[0] == 7.25 and got[-1] == -9.5, f"sentinel clobbered: {got[0]}, {got[-1]}"
                np.testing.assert_allclose(got[1:-1], np.full((n_cols,), 9.5), rtol=0, atol=0)

                # 2) cuda_fast_scatter (reduce='add') on 2-byte-offset GPU dst
                raw2 = jt.array(raw_np).cast(dt)
                raw2.sync()
                dst_ptr2 = raw2.device_raw_ptr + 2
                assert (dst_ptr2 & 3) == 2
                idx_sc_np = np.arange(128, dtype=np.int64) % n_cols
                idx_sc = jt.array(idx_sc_np, dtype="int64")
                src_sc = jt.array(np.full((128,), 0.5, dtype=np.float32)).cast(dt)
                idx_sc.sync()
                src_sc.sync()
                fn_sc(
                    dst_ptr2, idx_sc.device_raw_ptr, src_sc.device_raw_ptr, dst_ptr2,
                    n_cols * 2, 1, n_cols, 128, 1, 1, 1, dtype_id, 1, fault_ptr,
                )
                jt.sync_all(True)
                got2 = raw2.cast("float32").numpy()
                ref2 = np.full((n_cols,), 1.5, dtype=np.float32)
                for c in idx_sc_np:
                    ref2[int(c)] += 0.5
                assert got2[0] == 7.25 and got2[-1] == -9.5
                np.testing.assert_allclose(got2[1:-1], ref2, rtol=0, atol=0)

                # 3) cuda_fast_index_add_strided & cuda_fast_scatter_strided on 2-byte-offset GPU dst
                raw3 = jt.array(raw_np).cast(dt)
                raw3.sync()
                dst_ptr3 = raw3.device_raw_ptr + 2
                assert (dst_ptr3 & 3) == 2
                shape2 = (ctypes.c_int64 * 2)(32, n_cols)
                out_st2 = (ctypes.c_int64 * 2)(n_cols, 1)
                src_st2 = (ctypes.c_int64 * 2)(n_cols, 1)
                fn_ia_st(
                    dst_ptr3, 0, 1, idx_ia.device_raw_ptr, src_ia.device_raw_ptr, dst_ptr3,
                    n_cols * 2, 2, 0, shape2, out_st2, 1, src_st2, 1, 0, 1.0, dtype_id, 0, fault_ptr,
                )
                jt.sync_all(True)
                got3 = raw3.cast("float32").numpy()
                assert got3[0] == 7.25 and got3[-1] == -9.5
                np.testing.assert_allclose(got3[1:-1], np.full((n_cols,), 9.5), rtol=0, atol=0)

                # Genuinely non-contiguous stride=2 along scatter dim on 2-byte-offset GPU dst
                raw4 = jt.array(raw_np).cast(dt)
                raw4.sync()
                dst_ptr4 = raw4.device_raw_ptr + 2
                assert (dst_ptr4 & 3) == 2
                idx_sc2_np = np.empty(256, dtype=np.int64)
                idx_sc2_np[0::2] = idx_sc_np
                idx_sc2_np[1::2] = 0
                src_sc2_np = np.empty(256, dtype=np.float32)
                src_sc2_np[0::2] = 0.5
                src_sc2_np[1::2] = 99.0  # skipped by stride=2
                idx_sc2 = jt.array(idx_sc2_np, dtype="int64")
                src_sc2 = jt.array(src_sc2_np).cast(dt)
                idx_sc2.sync()
                src_sc2.sync()
                shape_sc = (ctypes.c_int64 * 2)(1, 128)
                out_st_sc = (ctypes.c_int64 * 2)(n_cols, 1)
                idx_st_sc = (ctypes.c_int64 * 2)(256, 2)
                src_st_sc = (ctypes.c_int64 * 2)(256, 2)
                fn_sc_st(
                    dst_ptr4, 0, 1, idx_sc2.device_raw_ptr, src_sc2.device_raw_ptr, dst_ptr4,
                    n_cols * 2, 2, 1, shape_sc, out_st_sc, idx_st_sc, src_st_sc,
                    n_cols, 1, 1, dtype_id, 1, fault_ptr,
                )
                jt.sync_all(True)
                got4 = raw4.cast("float32").numpy()
                assert got4[0] == 7.25 and got4[-1] == -9.5
                np.testing.assert_allclose(got4[1:-1], ref2, rtol=0, atol=0)

            assert int(fault_buf.numpy()[4]) == -1

    def test_vec2_independent_lane_replay_and_fp16_large_alpha_and_odd_large_scatter(self):
        """Verify independent VEC2 finite lane replay (at inner=64 chunk_agg), FP16/BF16 alpha exactness, and odd (4097,4097) scatter."""
        # 1. BF16 VEC2 (inner=64) where lane 0 overflows FP32 subtotal (2 * 3e38) while lane 1 is finite
        # (256 + 16*1 = 272). Exercises both ultra-hot (n_runs < 4) and ordinary (n_runs >= 4) chunk_agg paths.
        for n_targets in (1, 4):
            base_np = np.zeros((n_targets, 64), dtype=np.float32)
            base_np[:, 0] = -3e38
            base_np[:, 1] = 256.0
            n_rows = n_targets * 16
            idx_np = np.repeat(np.arange(n_targets, dtype=np.int64), 16)
            src_np = np.zeros((n_rows, 64), dtype=np.float32)
            for t in range(n_targets):
                src_np[t * 16 : t * 16 + 2, 0] = 3e38
                src_np[t * 16 : t * 16 + 16, 1] = 1.0
            y = jt.array(base_np).cast("bfloat16").index_add(
                0, jt.array(idx_np, dtype="int64"), jt.array(src_np).cast("bfloat16")
            )
            got = y.cast("float32").numpy()
            np.testing.assert_allclose(got[:, 1], np.full((n_targets,), 272.0), rtol=0, atol=0)
            assert np.all(np.isfinite(got[:, 0])) and np.all(got[:, 0] > 2e38)

        # 2. Single 16-row chunk at inner=64 with 4 distinct targets [8, 3, 3, 2] genuinely exercises
        # the ordinary (n_runs >= 4) VEC2 independent-lane replay branch inside k_index_add_chunk_agg_t.
        idx_4r = np.repeat(np.arange(4, dtype=np.int64), [8, 3, 3, 2])
        base_4r = np.zeros((4, 64), dtype=np.float32)
        base_4r[:, 0] = -3e38
        base_4r[:, 1] = 256.0
        src_4r = np.zeros((16, 64), dtype=np.float32)
        src_4r[0:2, 0] = 3e38
        src_4r[0:8, 1] = 1.0
        src_4r[8:16, 1] = 2.0
        y_4r = jt.array(base_4r).cast("bfloat16").index_add(
            0, jt.array(idx_4r, dtype="int64"), jt.array(src_4r).cast("bfloat16")
        )
        got_4r = y_4r.cast("float32").numpy()
        np.testing.assert_allclose(got_4r[0, 1], 264.0, rtol=0, atol=0)
        assert np.isfinite(got_4r[0, 0]) and got_4r[0, 0] > 2e38
        np.testing.assert_allclose(got_4r[1, 1], 262.0, rtol=0, atol=0)
        np.testing.assert_allclose(got_4r[2, 1], 262.0, rtol=0, atol=0)
        np.testing.assert_allclose(got_4r[3, 1], 260.0, rtol=0, atol=0)

        # 3. Non-unit alpha overflow and exact-representability consistency across
        # narrow (16, 17) and wide chunk_agg (64, 65) FP16:
        # -40000 + 40000 * 2 = 40000 and 32752 + 21840 * 1.5 = 65512 -> 65504 (not +Inf!).
        for cols in (16, 17, 64, 65):
            for n_rows in (1, 16):
                for bval, sval, alpha, exp in [
                    (-40000.0, 40000.0, 2.0, 40000.0),
                    (32752.0, 21840.0, 1.5, 65504.0),
                ]:
                    base_h = jt.array(np.full((2, cols), bval, dtype=np.float32)).cast("float16")
                    src_np = np.zeros((n_rows, cols), dtype=np.float32)
                    src_np[0, :] = sval
                    idx_h = jt.array(np.array([0] + [1] * (n_rows - 1), dtype=np.int64), dtype="int64")
                    y_h = base_h.index_add(0, idx_h, jt.array(src_np).cast("float16"), alpha=alpha)
                    np.testing.assert_allclose(y_h.cast("float32").numpy()[0], np.full((cols,), exp), rtol=0, atol=0)

        # 4. VEC2 neighbor-lane independence (inner=64): lane 0 result must NOT depend on neighbor lane 1.
        for n_rows in (1, 16):
            lane0_results = []
            for neigh_src in (0.0, 21840.0, 40000.0):
                base_np = np.zeros((2, 64), dtype=np.float32)
                base_np[0, 0] = 32752.0
                base_np[0, 1] = -40000.0 if neigh_src == 40000.0 else 0.0
                src_np = np.zeros((n_rows, 64), dtype=np.float32)
                src_np[0, 0] = 21840.0
                src_np[0, 1] = neigh_src
                idx_np = np.array([0] + [1] * (n_rows - 1), dtype=np.int64)
                y_ind = jt.array(base_np).cast("float16").index_add(
                    0, jt.array(idx_np, dtype="int64"), jt.array(src_np).cast("float16"), alpha=1.5
                ).cast("float32").numpy()
                lane0_results.append(float(y_ind[0, 0]))
            assert lane0_results == [65504.0, 65504.0, 65504.0], lane0_results

        # 5. BF16 inexact scaled delta: 0.2509765625 (= 0.25 + 2^-10) preserves FP32 precision
        # across all widths (16, 17, 64, 65), both n_rows=1 and n_rows=16, and all archs.
        for cols in (16, 17, 64, 65):
            for n_rows in (1, 16):
                base_b = jt.array(np.full((2, cols), 127.0, dtype=np.float32)).cast("bfloat16")
                src_np = np.zeros((n_rows, cols), dtype=np.float32)
                src_np[0, :] = 1.0
                idx_b = jt.array(np.array([0] + [1] * (n_rows - 1), dtype=np.int64), dtype="int64")
                y_b = base_b.index_add(0, idx_b, jt.array(src_np).cast("bfloat16"), alpha=0.2509765625)
                np.testing.assert_allclose(y_b.cast("float32").numpy()[0], np.full((cols,), 127.5), rtol=0, atol=0)

        # 6. Large odd (4097, 4097) FP16 scatter_add with O(idx_dim) edge scan
        rows, cols = 4097, 4097
        idx_big = jt.array(np.full((rows, 16), cols - 1, dtype=np.int32), dtype="int32")
        src_big = jt.ones((rows, 16), dtype="float16")
        y_big = jt.zeros((rows, cols), dtype="float16").scatter(1, idx_big, src_big, reduce="add")
        got_last_col = y_big[:, cols - 1].cast("float32").numpy()
        np.testing.assert_allclose(got_last_col, np.full((rows,), 16.0), rtol=0, atol=0)
        assert float(y_big[0, 0].cast("float32").numpy()) == 0.0
    def test_boundary_split_local_reduction_equivalence_scatter_and_index_add(self):
        """Verify interior-vs-edge local reduction equivalence on boundary-split odd shapes:
        1) Packed last-dim scatter_add on odd (1, 17) (P1.1: no pack-merge mismatch vs edge).
        2) Single-chunk mixed-magnitude cancellation & overflow index_add on odd (1, 65) (P1.2:
           identical ascending-row FP32 reduction & finite-subtotal decision on interior vs edge).
        """
        # P1.1: Packed last-dim scatter_add on odd (1, 17) with idx_dim=128 (N=4 vector load path).
        idx_sc = jt.array(
            np.array([0] * 4 + [16] * 4 + [1] * 120, dtype=np.int32).reshape(1, 128),
            dtype="int32",
        )
        for dt, bval, pack_vals, exp_val in [
            ("float16", 0.0, [40000.0, 40000.0, -40000.0, 0.0], float("inf")),
            ("float16", 2048.0, [1.0, 1.0, 1.0, 1.0], 2048.0),
            ("bfloat16", 256.0, [1.0, 1.0, 1.0, 1.0], 256.0),
        ]:
            src_np = np.array(pack_vals * 2 + [0.0] * 120, dtype=np.float32).reshape(1, 128)
            base_sc = jt.full((1, 17), bval, dtype=dt)
            got_sc = base_sc.scatter(1, idx_sc, jt.array(src_np).cast(dt), reduce="add").cast("float32").numpy()
            if np.isinf(exp_val):
                assert np.isposinf(got_sc[0, 0]) and np.isposinf(got_sc[0, 16]), (dt, got_sc[0, 0], got_sc[0, 16])
            else:
                assert got_sc[0, 0] == got_sc[0, 16] == exp_val, (dt, bval, got_sc[0, 0], got_sc[0, 16])

        # P1.2: Single-chunk mixed-magnitude cancellation & overflow on odd (1, 65) (CHECK_BOUNDARY + edge).
        idx_16 = jt.zeros((16,), dtype="int32")
        for dt, row_vals, exp_val in [
            ("bfloat16", [float(2**25), float(-(2**25)), 1.0], 1.0),
            ("float16", [32768.0, -32768.0, float(2**-10)], float(2**-10)),
            ("bfloat16", [float(2**127), float(2**127), float(-(2**127)), float(-(2**127))], float("inf")),
        ]:
            src_np = np.zeros((16, 65), dtype=np.float32)
            for ri, rv in enumerate(row_vals):
                src_np[ri, :] = rv
            got = jt.zeros((1, 65), dtype=dt).index_add(0, idx_16, jt.array(src_np).cast(dt)).cast("float32").numpy()
            if np.isinf(exp_val):
                assert np.all(np.isposinf(got[0])), (dt, got[0, 0], got[0, -1])
            else:
                np.testing.assert_allclose(got[0], np.full((65,), exp_val, dtype=np.float32), rtol=0, atol=0)
                assert np.all(got[0] == got[0, 0]), (dt, got[0, 0], got[0, -1])
    # Non-unit alpha=1.1 mixed-magnitude cancellation on odd (1, 65) and even (1, 64)
        # ensures __fmul_rn prevents FMA contraction divergence vs edge kernel & PyTorch CUDA.
        for cols_a in (64, 65):
            for dt, row_vals, alpha_v, exp_val in [
                ("float16", [49152.0, -49152.0], 1.1, 0.0),
                ("bfloat16", [float(3 * (2**30)), float(-3 * (2**30)), 1.0], 1.1, 1.1015625),
                ("float16", [3.0, -3.0], 1.1, 0.0),
                ("bfloat16", [3.0, -3.0], 1.1, 0.0),
                ("float16", [3.0, -3.0], 1.5, 0.0),
            ]:
                src_np = np.zeros((16, cols_a), dtype=np.float32)
                for ri, rv in enumerate(row_vals):
                    src_np[ri, :] = rv
                got_a = jt.zeros((1, cols_a), dtype=dt).index_add(
                    0, idx_16, jt.array(src_np).cast(dt), alpha=alpha_v
                ).cast("float32").numpy()
                np.testing.assert_allclose(got_a[0], np.full((cols_a,), exp_val, dtype=np.float32), rtol=0, atol=0)
                assert np.all(got_a[0] == got_a[0, 0]), (cols_a, dt, alpha_v, got_a[0, 0], got_a[0, -1])
