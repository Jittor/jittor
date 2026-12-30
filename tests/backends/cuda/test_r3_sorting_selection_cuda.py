import gc
import numpy as np
import pytest
import jittor as jt
from jittor._runtime.dispatch import backend_op


class TestR3SortingSelectionCuda:
    @pytest.fixture(autouse=True)
    def _cuda_scope(self):
        if not jt.has_cuda:
            pytest.skip("CUDA required")
        with jt.flag_scope(use_cuda=1):
            yield
        gc.collect()
        jt.sync_all(True)
        gc.collect()

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
    @pytest.mark.parametrize("width", [1, 7, 32, 64, 255, 256, 300, 512, 1024, 1500, 2048])
    def test_kthvalue_median_topk_sort_argsort_parity(self, dtype, width):
        rng = np.random.default_rng(1000 + width)
        rows = 19
        raw = rng.standard_normal((rows, width)).astype(np.float32)
        # Inject exact ties, -0.0 / +0.0, +/-inf
        if width >= 8:
            raw[0, :4] = 1.5
            raw[1, :width] = 2.0  # all identical
            raw[2, 0] = -0.0
            raw[2, 1] = +0.0
            raw[2, 2] = -np.inf
            raw[2, 3] = np.inf
            raw[3, 0] = np.inf
            raw[3, 1] = -np.inf
        x = jt.array(raw).cast(dtype)
        x_np = x.float32().numpy()

        # 1. sort / argsort (ascending & descending)
        for desc in (False, True):
            sv, si = jt.sort(x, dim=-1, descending=desc)
            sv_np, si_np = sv.float32().numpy(), si.numpy()
            for r in range(rows):
                order = np.argsort(-x_np[r] if desc else x_np[r], kind="mergesort")
                np.testing.assert_array_equal(sv_np[r], x_np[r][order])
                np.testing.assert_array_equal(si_np[r], order)
            ai, av = jt.argsort(x, dim=-1, descending=desc)
            np.testing.assert_array_equal(av.float32().numpy(), sv_np)
            np.testing.assert_array_equal(ai.numpy(), si_np)

        # 2. kthvalue (boundary k=1, middle, k=width)
        ks = sorted({1, max(1, width // 2), width})
        for k in ks:
            kv, ki = jt.kthvalue(x, k, dim=-1)
            kv_np, ki_np = kv.float32().numpy(), ki.numpy()
            for r in range(rows):
                order = np.argsort(x_np[r], kind="mergesort")
                assert kv_np[r] == x_np[r][order[k - 1]]
                assert ki_np[r] == order[k - 1]

        # 3. median (no-NaN rows)
        mv = jt.median(x, dim=-1)
        mv_np = mv.float32().numpy()
        for r in range(rows):
            order = np.argsort(x_np[r], kind="mergesort")
            assert mv_np[r] == x_np[r][order[(width - 1) // 2]]

        # 4. topk (small k <= 32 radix-select path AND large k > 32 CUB path)
        topk_ks = sorted({1, min(4, width), min(32, width), min(33, width), min(64, width), width})
        for k in topk_ks:
            for largest in (True, False):
                tv, ti = jt.topk(x, k, dim=-1, largest=largest)
                tv_np, ti_np = tv.float32().numpy(), ti.numpy()
                for r in range(rows):
                    order = np.argsort(-x_np[r] if largest else x_np[r], kind="mergesort")[:k]
                    np.testing.assert_array_equal(tv_np[r], x_np[r][order])
                    np.testing.assert_array_equal(ti_np[r], order)

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
    def test_nan_semantics_order_ops(self, dtype):
        # Verify NaN placement matches PyTorch/CUB conventions for median, kthvalue, topk, sort
        raw = np.array([
            [1.0, np.nan, 2.0, np.nan, -3.0, 0.0, 4.0, 5.0],
            [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            [3.0, -1.0, 2.0, 0.0, -5.0, 7.0, 1.0, 4.0],
        ], dtype=np.float32)
        x = jt.array(raw).cast(dtype)

        # median: any NaN -> NaN at first NaN index
        res_m = jt.core.ops.fast_order(x, 0, False, 2, False)
        mv, mi = res_m[0].float32().numpy(), res_m[1].numpy()
        assert np.isnan(mv[0]) and mi[0] == 1
        assert np.isnan(mv[1]) and mi[1] == 0
        assert mv[2] == 1.0 and mi[2] == 6

        # topk largest=True: NaNs come first with ascending original indices
        tv, ti = jt.topk(x, 3, dim=-1, largest=True)
        tv_np, ti_np = tv.float32().numpy(), ti.numpy()
        assert np.isnan(tv_np[0, 0]) and ti_np[0, 0] == 1
        assert np.isnan(tv_np[0, 1]) and ti_np[0, 1] == 3
        assert tv_np[0, 2] == 5.0 and ti_np[0, 2] == 7
        assert np.all(np.isnan(tv_np[1])) and list(ti_np[1]) == [0, 1, 2]

        # kthvalue: NaNs sort to the end with ascending original indices
        kv, ki = jt.kthvalue(x, 7, dim=-1)
        assert np.isnan(kv.float32().numpy()[0]) and ki.numpy()[0] == 1
        kv8, ki8 = jt.kthvalue(x, 8, dim=-1)
        assert np.isnan(kv8.float32().numpy()[0]) and ki8.numpy()[0] == 3

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "int32", "int64"])
    @pytest.mark.parametrize("right", [False, True])
    @pytest.mark.parametrize("out_int32", [False, True])
    def test_searchsorted_branchless_1d_and_batched(self, dtype, right, out_int32):
        rng = np.random.default_rng(777)
        for slen in (1, 2, 3, 7, 16, 1024):
            if dtype in ("int32", "int64"):
                base = np.sort(rng.integers(-50, 50, size=(slen,))).astype(dtype)
                vals = rng.integers(-60, 60, size=(12, 33)).astype(dtype)
            else:
                base = np.sort(rng.standard_normal(slen).astype(np.float32))
                vals = rng.standard_normal((12, 33)).astype(np.float32)
                vals[0, 0] = np.nan
            s_jt = jt.array(base).cast(dtype)
            v_jt = jt.array(vals).cast(dtype)
            out = jt.searchsorted(s_jt, v_jt, right=right, out_int32=out_int32)
            assert str(out.dtype) == ("int32" if out_int32 else "int64")
            s_ref = s_jt.float32().numpy() if dtype in ("float16", "bfloat16") else s_jt.numpy()
            v_ref = v_jt.float32().numpy() if dtype in ("float16", "bfloat16") else v_jt.numpy()
            exp = np.searchsorted(s_ref, v_ref, side="right" if right else "left")
            np.testing.assert_array_equal(out.numpy(), exp)

        # Batched 2D searchsorted
        B, S, V = 8, 129, 65
        if dtype in ("int32", "int64"):
            b_arr = np.sort(rng.integers(-50, 50, size=(B, S)), axis=-1).astype(dtype)
            q_arr = rng.integers(-60, 60, size=(B, V)).astype(dtype)
        else:
            b_arr = np.sort(rng.standard_normal((B, S)).astype(np.float32), axis=-1)
            q_arr = rng.standard_normal((B, V)).astype(np.float32)
            q_arr[0, 0] = np.nan
        bs_jt = jt.array(b_arr).cast(dtype)
        bq_jt = jt.array(q_arr).cast(dtype)
        bout = jt.searchsorted(bs_jt, bq_jt, right=right, out_int32=out_int32)
        bs_ref = bs_jt.float32().numpy() if dtype in ("float16", "bfloat16") else bs_jt.numpy()
        bq_ref = bq_jt.float32().numpy() if dtype in ("float16", "bfloat16") else bq_jt.numpy()
        for bi in range(B):
            exp_b = np.searchsorted(bs_ref[bi], bq_ref[bi], side="right" if right else "left")
            np.testing.assert_array_equal(bout.numpy()[bi], exp_b)

    def test_autograd_parity_order_ops(self):
        rng = np.random.default_rng(42)
        x_np = rng.standard_normal((6, 128)).astype(np.float32)
        # Ensure unique entries for unambiguous gradient routing
        x_np = np.arange(6 * 128, dtype=np.float32).reshape(6, 128)
        rng.shuffle(x_np, axis=-1)
        w_np = rng.standard_normal((6, 16)).astype(np.float32)
        x = jt.array(x_np).start_grad()
        tv, ti = jt.topk(x, 16, dim=-1, largest=True)
        g = jt.grad((tv * jt.array(w_np)).sum(), x).numpy()
        exp = np.zeros_like(x_np)
        ti_np = ti.numpy()
        for r in range(6):
            for j in range(16):
                exp[r, ti_np[r, j]] += w_np[r, j]
        np.testing.assert_allclose(g, exp, rtol=1e-5, atol=1e-5)

        x2 = jt.array(x_np).start_grad()
        kv, ki = jt.kthvalue(x2, 64, dim=-1)
        g2 = jt.grad(kv.sum(), x2).numpy()
        exp2 = np.zeros_like(x_np)
        for r in range(6):
            exp2[r, ki.numpy()[r]] = 1.0
        np.testing.assert_allclose(g2, exp2, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
    @pytest.mark.parametrize("descending", [False, True])
    def test_sort_stable_ties_signed_zero_nan(self, dtype, descending):
        row = np.array(
            [1.0, -0.0, np.nan, 2.0, 0.0, 1.0, -0.0, np.nan, -1.0, 2.0, 0.0, 1.0, -1.0],
            dtype=np.float32,
        )
        arr = np.stack([row, row[::-1]], axis=0)
        x = jt.array(arr).cast(dtype)
        x.sync()
        with jt.no_grad():
            vals, idxs = backend_op("order")(x, 0, descending, 3, False)
        v_np = vals.float32().numpy()
        i_np = idxs.numpy()
        src = x.float32().numpy()
        for r in range(arr.shape[0]):
            # Build exact stable reference ordering (NaN largest; -0.0 == +0.0)
            def _key(j):
                val = float(src[r, j])
                if np.isnan(val):
                    return (0 if descending else 2, 0.0, j)
                v_canon = 0.0 if val == 0.0 else val
                return (1, -v_canon if descending else v_canon, j)

            exp_idx = np.array(sorted(range(src.shape[1]), key=_key), dtype=np.int64)
            np.testing.assert_array_equal(i_np[r], exp_idx)
            exp_val = src[r, exp_idx]
            nan_mask = np.isnan(exp_val)
            assert np.array_equal(np.isnan(v_np[r]), nan_mask)
            np.testing.assert_array_equal(v_np[r][~nan_mask], exp_val[~nan_mask])

    def test_direct_exec_materialized_and_graph_parity(self):
        rng = np.random.default_rng(2026)
        x_np = rng.standard_normal((16, 128)).astype(np.float32)
        x = jt.array(x_np)
        s = jt.array(np.sort(rng.standard_normal(128).astype(np.float32)))
        q = jt.array(rng.standard_normal((16, 64)).astype(np.float32))
        m = jt.array((x_np > 0.25))
        u = jt.array(rng.integers(-20, 20, size=(512,), dtype=np.int32))
        nz_in = jt.array((x_np > 0.5).astype(np.float32))
        jt.sync([x, s, q, m, u, nz_in])

        with jt.no_grad():
            tv_d, ti_d = jt.topk(x, 16, dim=-1)
            kv_d, ki_d = jt.kthvalue(x, 37, dim=-1)
            mv_d = jt.median(x, dim=-1)
            sv_d, si_d = jt.sort(x, dim=-1, descending=True)
            ss_d = jt.searchsorted(s, q, right=True)
            ms_d = backend_op("masked_select")(x, m)
            nz_d = jt.nonzero(nz_in)
            uq_d = jt.unique(u)
            for t in (tv_d, ti_d, kv_d, ki_d, mv_d, sv_d, si_d, ss_d, ms_d, nz_d, uq_d):
                assert t.is_finished, f"expected materialized direct-exec output, got pending"

        with jt.flag_scope(keep_graph=1), jt.no_grad():
            tv_g, ti_g = jt.topk(x, 16, dim=-1)
            kv_g, ki_g = jt.kthvalue(x, 37, dim=-1)
            mv_g = jt.median(x, dim=-1)
            sv_g, si_g = jt.sort(x, dim=-1, descending=True)
            ss_g = jt.searchsorted(s, q, right=True)
            ms_g = backend_op("masked_select")(x, m)
            nz_g = jt.nonzero(nz_in)
            uq_g = jt.unique(u)

        for d, g in (
            (tv_d, tv_g), (ti_d, ti_g),
            (kv_d, kv_g), (ki_d, ki_g),
            (mv_d, mv_g),
            (sv_d, sv_g), (si_d, si_g),
            (ss_d, ss_g), (ms_d, ms_g),
            (nz_d, nz_g), (uq_d, uq_g),
        ):
            np.testing.assert_array_equal(d.numpy(), g.numpy())
            assert d.is_stop_grad() == g.is_stop_grad()

        # Unique on float32 must preserve stop_grad even outside no_grad.
        uf = jt.array(rng.standard_normal(128).astype(np.float32)).stop_grad()
        uf.sync()
        uf_d = jt.unique(uf)
        assert uf_d.is_stop_grad()

    def test_direct_exec_empty_and_zero_nnz_edges(self):
        with jt.no_grad():
            x = jt.array(np.arange(24, dtype=np.float32).reshape(4, 6))
            m_false = jt.zeros((4, 6), dtype="bool")
            z = jt.zeros((4, 6), dtype="float32")
            empty_1d = jt.empty((0,), dtype="float32")
            empty_2d = jt.empty((0, 8), dtype="float32")
            q = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
            jt.sync([x, m_false, z, empty_1d, empty_2d, q])

            ms0 = backend_op("masked_select")(x, m_false)
            assert tuple(ms0.shape) == (0,)
            ms_e = backend_op("masked_select")(empty_1d, jt.empty((0,), dtype="bool"))
            assert tuple(ms_e.shape) == (0,)

            nz0 = jt.nonzero(z)
            assert tuple(nz0.shape) == (0, 2)
            nz_e = jt.nonzero(empty_2d)
            assert tuple(nz_e.shape) == (0, 2)

            uq_e = jt.unique(empty_1d)
            assert tuple(uq_e.shape) == (0,)

            ss_e = jt.searchsorted(empty_1d, q)
            np.testing.assert_array_equal(ss_e.numpy(), np.zeros((3,), dtype=np.int64))

            tv0, ti0 = jt.topk(x, 0, dim=-1)
            assert tuple(tv0.shape) == (4, 0) and tuple(ti0.shape) == (4, 0)
            tv_e, ti_e = jt.topk(empty_2d, 2, dim=-1)
            assert tuple(tv_e.shape) == (0, 2) and tuple(ti_e.shape) == (0, 2)


    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
    @pytest.mark.parametrize("right", [False, True])
    def test_searchsorted_nan_in_boundaries_matches_pytorch(self, dtype, right):
        # P1-1 regression: [1.0, 2.0, 3.0, 4.0, nan] queried with 3.5 must return 5
        bounds = jt.array(np.array([1.0, 2.0, 3.0, 4.0, np.nan], dtype=np.float32)).cast(dtype)
        query = jt.array(np.array([0.5, 2.0, 3.5, 4.0, np.nan], dtype=np.float32)).cast(dtype)
        jt.sync([bounds, query])
        with jt.no_grad():
            out = jt.searchsorted(bounds, query, right=right)
            assert out.is_finished
        exp_left = np.array([0, 1, 5, 5, 5], dtype=np.int64)
        exp_right = np.array([0, 2, 5, 5, 5], dtype=np.int64)
        np.testing.assert_array_equal(out.numpy(), exp_right if right else exp_left)

        # Batched 2D NaN-in-boundaries (materialized CUDA leaves)
        with jt.no_grad():
            b2 = bounds.unsqueeze(0).repeat(4, 1).stop_grad()
            q2 = query.unsqueeze(0).repeat(4, 1).stop_grad()
            jt.sync([b2, q2])
        with jt.no_grad():
            out2 = jt.searchsorted(b2, q2, right=right)
            assert out2.is_finished
        exp2 = np.tile(exp_right if right else exp_left, (4, 1))
        np.testing.assert_array_equal(out2.numpy(), exp2)

    def test_raw_bits_subnormals_signed_zero_nan_payloads_and_large_grid(self):
        # P2-2: raw bit preservation on FP32 & FP16 (signed zero, subnormals, distinct NaN payloads)
        f32_bits = np.array(
            [0x80000000, 0x00000000, 0x00000001, 0x80000001, 0x7fc00001, 0xffc00007, 0x3f800000, 0xbf800000],
            dtype=np.uint32,
        )
        f32_arr = f32_bits.view(np.float32)
        x32 = jt.array(f32_arr)
        x32.sync()
        with jt.no_grad():
            v32, i32 = backend_op("order")(x32, 0, False, 3, False)
            assert v32.is_finished and i32.is_finished
        np.testing.assert_array_equal(v32.numpy().view(np.uint32), f32_bits[i32.numpy()])

        f16_bits = np.array(
            [0x8000, 0x0000, 0x0001, 0x8001, 0x7e01, 0xfe03, 0x3c00, 0xbc00],
            dtype=np.uint16,
        )
        f16_arr = f16_bits.view(np.float16)
        x16 = jt.array(f16_arr)
        x16.sync()
        with jt.no_grad():
            v16, i16 = backend_op("order")(x16, 0, False, 3, False)
            assert v16.is_finished and i16.is_finished
        np.testing.assert_array_equal(v16.numpy().view(np.uint16), f16_bits[i16.numpy()])

        # k=31/32/33 transition with ties spanning multiple warps (width=512)
        rng = np.random.default_rng(999)
        tied = rng.integers(-3, 4, size=(8, 512)).astype(np.float32)
        xt = jt.array(tied)
        xt.sync()
        for k in (31, 32, 33):
            with jt.no_grad():
                vk, ik = jt.topk(xt, k, dim=-1, largest=True)
                assert vk.is_finished and ik.is_finished
            expected_idx = np.argsort(-tied, axis=-1, kind="stable")[:, :k]
            np.testing.assert_array_equal(ik.numpy(), expected_idx)
            ref_v = np.take_along_axis(tied, expected_idx, axis=-1)
            np.testing.assert_array_equal(vk.numpy(), ref_v)

        # Grid-stride shared memory reuse (rows > 65535) directly on BackendOpSlot::Order
        big = rng.standard_normal((66000, 8)).astype(np.float32)
        xb = jt.array(big)
        xb.sync()
        with jt.no_grad():
            vb, ib = backend_op("order")(xb, 3, True, 0, False)
            assert vb.is_finished and ib.is_finished
        check_rows = [0, 1, 65534, 65535, 65536, 65999]
        vb_np = vb.numpy()
        for r in check_rows:
            exp_r = np.sort(big[r])[::-1][:3]
            np.testing.assert_array_equal(vb_np[r], exp_r)

    def test_direct_backend_slot_edges_and_validation(self):
        # P2-1 / P2-2: direct backend_op("order") mode=4, empty order, empty searchsorted
        # P1-2 / P1-4 / P1-6: malformed batched searchsorted decline, native stable sort int32 dtype, invalid fast_order k
        x = jt.array(np.array([[3.0, 1.0, 2.0, 1.0]], dtype=np.float32))
        empty_rows = jt.empty((0, 16), dtype="float32")
        empty_s = jt.empty((0,), dtype="float32")
        q = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        jt.sync([x, empty_rows, empty_s, q])

        order_op = backend_op("order")
        ss_op = backend_op("searchsorted")
        with jt.no_grad():
            v4, i4 = order_op(x, 0, False, 4, False)
            assert i4.is_finished and tuple(v4.shape) == (0,)
            np.testing.assert_array_equal(i4.numpy(), np.array([[1, 3, 2, 0]], dtype=np.int64))

            ve0, ie0 = order_op(x, 0, True, 0, False)
            assert ve0.is_finished and tuple(ve0.shape) == (1, 0) and tuple(ie0.shape) == (1, 0)
            ve_r, ie_r = order_op(empty_rows, 4, True, 0, False)
            assert ve_r.is_finished and tuple(ve_r.shape) == (0, 4)

            ss_e = ss_op(empty_s, q, False, False)
            assert ss_e.is_finished
            np.testing.assert_array_equal(ss_e.numpy(), np.zeros((3,), dtype=np.int64))

        # P1-2: malformed batched searchsorted declines cleanly (returns None, no div-by-zero)
        bad_s = jt.empty((0, 5), dtype="float32")
        bad_q = jt.ones((1, 3), dtype="float32")
        jt.sync([bad_s, bad_q])
        assert ss_op(bad_s, bad_q, False, False) is None
        bad_s2 = jt.ones((2, 5), dtype="float32")
        bad_q2 = jt.ones((3, 3), dtype="float32")
        jt.sync([bad_s2, bad_q2])
        assert ss_op(bad_s2, bad_q2, False, False) is None

        # P1-6: invalid mode=1 k raises in FastOrderOp and declines in dispatcher
        assert order_op(x, 0, False, 1, False) is None
        assert order_op(x, 5, False, 1, False) is None
        with pytest.raises(RuntimeError):
            jt.core.ops.fast_order(x, 0, False, 1, False)
        with pytest.raises(RuntimeError):
            jt.core.ops.fast_order(x, 5, False, 1, False)

        # P1-4: native jt.sort(..., stable=True) preserves int32 index dtype across widths 2048, 2049, 8192, 8193
        for w in (16, 2048, 2049, 8192, 8193):
            xs = jt.array(np.arange(w, dtype=np.float32))
            _, idx_st = jt.sort(xs, dim=-1, stable=True)
            assert str(idx_st.dtype) == "int32", f"expected int32 at width={w}, got {idx_st.dtype}"


@pytest.mark.cuda
def test_fast_order_width_up_to_8192_and_k64_select():
    if not jt.has_cuda:
        pytest.skip("CUDA required")
    from jittor._runtime.dispatch import backend_op
    order_op = backend_op("order")
    rng = np.random.default_rng(2026)

    with jt.flag_scope(use_cuda=1):
        for dt_name in ("float32", "float16", "bfloat16"):
            for w in (2049, 4096, 4097, 8192):
                arr = rng.standard_normal((5, w)).astype(np.float32)
                arr[1, :64] = 0.0
                arr[1, 1:64:2] = -0.0
                arr[2, :] = np.round(arr[2, :] * 3.0) / 3.0
                arr[3, 0] = np.inf
                arr[3, -1] = -np.inf
                arr[4, 0] = np.nan
                arr[4, w // 2] = np.nan
                x = jt.array(arr).cast(dt_name)
                jt.sync([x])
                ref_f = x.float32().numpy()

                with jt.no_grad():
                    # sort & argsort (direct exec)
                    for desc in (False, True):
                        sv, si = order_op(x, 0, desc, 3, False)
                        assert sv.is_finished and si.is_finished
                        _, ai = order_op(x, 0, desc, 4, False)
                        assert ai.is_finished
                        sv_np = sv.float32().numpy()
                        si_np = si.numpy()
                        ai_np = ai.numpy()
                        np.testing.assert_array_equal(si_np, ai_np)
                        for r in range(4):
                            np.testing.assert_array_equal(sv_np[r], ref_f[r, si_np[r]])
                            np.testing.assert_array_equal(np.sort(si_np[r]), np.arange(w))
                            if desc:
                                assert np.all(sv_np[r, :-1] >= sv_np[r, 1:])
                            else:
                                assert np.all(sv_np[r, :-1] <= sv_np[r, 1:])
                        if desc:
                            assert np.isnan(sv_np[4, 0]) and np.isnan(sv_np[4, 1]) and not np.isnan(sv_np[4, 2])
                        else:
                            assert np.isnan(sv_np[4, -1]) and np.isnan(sv_np[4, -2]) and not np.isnan(sv_np[4, -3])

                    # topk across k <= 32, 33..64 (fast histogram select), and > 64 (CUB BlockRadixSort)
                    for k in (1, 32, 33, 49, 64, 65, 128):
                        for largest in (True, False):
                            tv, ti = order_op(x, k, largest, 0, False)
                            assert tv.is_finished and ti.is_finished
                            tv_np = tv.float32().numpy()
                            ti_np = ti.numpy()
                            for r in range(4):
                                np.testing.assert_array_equal(tv_np[r], ref_f[r, ti_np[r]])
                                assert len(np.unique(ti_np[r])) == k
                                exp = np.sort(ref_f[r])[::-1][:k] if largest else np.sort(ref_f[r])[:k]
                                np.testing.assert_array_equal(tv_np[r], exp)
                                for j in range(k - 1):
                                    if tv_np[r, j] == tv_np[r, j + 1]:
                                        assert ti_np[r, j] < ti_np[r, j + 1]
                            if largest:
                                assert np.isnan(tv_np[4, 0]) and (k == 1 or np.isnan(tv_np[4, 1]))
                                if k >= 2:
                                    np.testing.assert_array_equal(ti_np[4, :2], np.array([0, w // 2], dtype=np.int64))
                            else:
                                assert not np.any(np.isnan(tv_np[4]))

                    # Signed-zero & cutoff-tie exact index stability at k=64
                    tie_row = np.full((1, w), -1.0, dtype=np.float32)
                    tie_row[0, 10:110] = 0.0
                    tie_row[0, 11:110:2] = -0.0
                    tie_x = jt.array(tie_row).cast(dt_name)
                    jt.sync([tie_x])
                    _, tie_i = order_op(tie_x, 64, True, 0, False)
                    np.testing.assert_array_equal(tie_i.numpy()[0], np.arange(10, 74, dtype=np.int64))

                    # kthvalue & median
                    for kv in (1, w // 2, w):
                        v, i = order_op(x[:4], kv, False, 1, False)
                        v_np = v.float32().numpy()
                        i_np = i.numpy()
                        for r in range(4):
                            exp = np.sort(ref_f[r])[kv - 1]
                            assert v_np[r] == exp and ref_f[r, i_np[r]] == exp
                    mv, _ = order_op(x, 0, False, 2, False)
                    assert np.isnan(mv.float32().numpy()[4])

        # Autograd backward for width=8192 verified against exact scatter reference
        xg_np = rng.standard_normal((2, 8192)).astype(np.float32)
        xg = jt.array(xg_np)
        sv, si = jt.sort(xg, dim=-1)
        tv, ti = jt.topk(xg, 64, dim=-1)
        w_s = rng.standard_normal((2, 64)).astype(np.float32)
        w_t = rng.standard_normal((2, 64)).astype(np.float32)
        loss = (sv[:, :64] * jt.array(w_s)).sum() + (tv * jt.array(w_t)).sum()
        gx = jt.grad(loss, xg).numpy()
        ref_gx = np.zeros_like(xg_np)
        si_np = si.numpy()
        ti_np = ti.numpy()
        for r in range(2):
            np.add.at(ref_gx[r], si_np[r, :64], w_s[r])
            np.add.at(ref_gx[r], ti_np[r], w_t[r])
        np.testing.assert_allclose(gx, ref_gx, rtol=1e-5, atol=1e-5)

        # Native jt.sort boundary dtype check at 8192 (fast_order -> int64) vs 8193 (argsort -> int32)
        _, i8192 = jt.sort(jt.array(np.arange(8192, dtype=np.float32)), dim=-1)
        _, i8193 = jt.sort(jt.array(np.arange(8193, dtype=np.float32)), dim=-1)
        assert str(i8192.dtype) == "int64"
        assert str(i8193.dtype) == "int32"
