import gc
import numpy as np
import pytest
import jittor as jt
from jittor._runtime.dispatch import backend_op


class TestR3ShapeViewsCuda:
    @pytest.fixture(autouse=True)
    def _cuda_scope(self):
        if not jt.has_cuda:
            pytest.skip("CUDA required")
        with jt.flag_scope(use_cuda=1):
            yield
        gc.collect()
        jt.sync_all(True)
        gc.collect()

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "int32", "int64", "uint8"])
    @pytest.mark.parametrize("shape,axis", [
        ((8, 128, 256), -1),
        ((7, 13, 300), -1),
        ((5, 19, 17), 1),
        ((4, 8, 16), 0),
        ((3, 5, 32), 1),
    ])
    def test_flip_and_roll_parity(self, dtype, shape, axis):
        rng = np.random.default_rng(2026)
        if dtype in ("int32", "int64", "uint8"):
            raw = rng.integers(0, 100, size=shape).astype(dtype)
        else:
            raw = rng.standard_normal(shape).astype(np.float32)
        x = jt.array(raw).cast(dtype)
        x_np = x.float32().numpy() if dtype in ("float16", "bfloat16") else x.numpy()

        f = jt.flip(x, dims=(axis,))
        f_np = f.float32().numpy() if dtype in ("float16", "bfloat16") else f.numpy()
        np.testing.assert_array_equal(f_np, np.flip(x_np, axis=axis))

        for sh in (0, 1, 7, -7, 300):
            r = jt.roll(x, shifts=sh, dims=(axis,))
            r_np = r.float32().numpy() if dtype in ("float16", "bfloat16") else r.numpy()
            np.testing.assert_array_equal(r_np, np.roll(x_np, shift=sh, axis=axis))

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
    @pytest.mark.parametrize("shape", [(8, 256, 256), (3, 17, 29), (2, 32, 48)])
    @pytest.mark.parametrize("diag", [-5, -1, 0, 1, 5, 300])
    def test_tril_triu_parity(self, dtype, shape, diag):
        rng = np.random.default_rng(303)
        raw = rng.standard_normal(shape).astype(np.float32)
        x = jt.array(raw).cast(dtype)
        x_np = x.float32().numpy()

        lo = jt.tril(x, diagonal=diag).float32().numpy()
        hi = jt.triu(x, diagonal=diag).float32().numpy()
        np.testing.assert_array_equal(lo, np.tril(x_np, k=diag))
        np.testing.assert_array_equal(hi, np.triu(x_np, k=diag))

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
    @pytest.mark.parametrize("shape,dim", [
        ((1024, 3), -1),
        ((777, 3), -1),
        ((32, 3, 19), 1),
        ((3, 64), 0),
    ])
    def test_cross_coalesced_and_strided_parity(self, dtype, shape, dim):
        rng = np.random.default_rng(909)
        a_raw = rng.standard_normal(shape).astype(np.float32)
        b_raw = rng.standard_normal(shape).astype(np.float32)
        a = jt.array(a_raw).cast(dtype)
        b = jt.array(b_raw).cast(dtype)
        a_np = a.float32().numpy()
        b_np = b.float32().numpy()
        out = jt.cross(a, b, dim=dim).float32().numpy()
        exp = np.cross(a_np, b_np, axis=dim)
        tol = 1e-4 if dtype == "float32" else (1e-2 if dtype == "float16" else 3e-2)
        np.testing.assert_allclose(out, exp, rtol=tol, atol=tol)

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
    def test_cat_n_uniform_and_ragged_and_flatten(self, dtype):
        rng = np.random.default_rng(404)
        # Uniform 4-way cat (OpInfo shape)
        xs_np = [rng.standard_normal((8, 128, 256)).astype(np.float32) for _ in range(4)]
        xs = [jt.array(a).cast(dtype) for a in xs_np]
        out = jt.concat(xs, dim=1).float32().numpy()
        exp = np.concatenate([t.float32().numpy() for t in xs], axis=1)
        np.testing.assert_array_equal(out, exp)

        # Ragged 5-way cat
        rs_np = [rng.standard_normal((4, w, 17)).astype(np.float32) for w in (3, 7, 1, 11, 5)]
        rs = [jt.array(a).cast(dtype) for a in rs_np]
        rout = jt.concat(rs, dim=1).float32().numpy()
        rexp = np.concatenate([t.float32().numpy() for t in rs], axis=1)
        np.testing.assert_array_equal(rout, rexp)

        # Flatten zero-copy view parity & bounds checks
        f0 = jt.flatten(xs[0], 1)
        assert tuple(f0.shape) == (8, 128 * 256)
        np.testing.assert_array_equal(f0.float32().numpy(), xs[0].float32().numpy().reshape(8, -1))
        assert tuple(jt.flatten(xs[0], 0, 1).shape) == (8 * 128, 256)
        assert tuple(jt.flatten(xs[0], 1, 1).shape) == (8, 128, 256)
        assert tuple(jt.flatten(jt.array(3.0).cast(dtype).reshape(())).shape) == (1,)

    def test_autograd_parity_flip_roll_tril_cross(self):
        rng = np.random.default_rng(55)
        x_np = rng.standard_normal((4, 16, 16)).astype(np.float32)
        w_np = rng.standard_normal((4, 16, 16)).astype(np.float32)
        x = jt.array(x_np).start_grad()
        w = jt.array(w_np)
        gf = jt.grad((jt.flip(x, dims=(-1,)) * w).sum(), x).numpy()
        np.testing.assert_allclose(gf, np.flip(w_np, axis=-1), rtol=1e-5, atol=1e-5)

        x2 = jt.array(x_np).start_grad()
        gr = jt.grad((jt.roll(x2, shifts=5, dims=(-1,)) * w).sum(), x2).numpy()
        np.testing.assert_allclose(gr, np.roll(w_np, shift=-5, axis=-1), rtol=1e-5, atol=1e-5)

        x3 = jt.array(x_np).start_grad()
        gt = jt.grad((jt.tril(x3, diagonal=-1) * w).sum(), x3).numpy()
        np.testing.assert_allclose(gt, np.tril(w_np, k=-1), rtol=1e-5, atol=1e-5)


    def test_direct_exec_shape_repeat_cat_and_meshgrid_parity(self):
        rng = np.random.default_rng(12345)
        x_np = rng.standard_normal((4, 32, 64)).astype(np.float32)
        m_np = rng.standard_normal((32, 32)).astype(np.float32)
        v_np = rng.standard_normal((16,)).astype(np.float32)
        x = jt.array(x_np)
        with jt.no_grad():
            x_bf = x.bfloat16().stop_grad()
        m = jt.array(m_np)
        v = jt.array(v_np)
        a = jt.array(rng.standard_normal((8, 16)).astype(np.float32))
        b = jt.array(rng.standard_normal((8, 24)).astype(np.float32))
        c = jt.array(rng.standard_normal((8, 12)).astype(np.float32))
        d = jt.array(rng.standard_normal((8, 20)).astype(np.float32))
        jt.sync([x, x_bf, m, v, a, b, c, d])

        with jt.no_grad():
            fl_d = jt.flip(x, dim=-1)
            ro_d = jt.roll(x, shifts=7, dims=-1)
            tu_d = jt.triu(x, diagonal=3)
            tl_d = jt.tril(x, diagonal=-2)
            tu_bf_d = jt.triu(x_bf, diagonal=3)
            tr_d = backend_op("shape")(m, 0, 0, 4)
            dg_d = jt.diag(v, diagonal=2)
            rp_d = a.repeat(2, 3)
            c2_d = jt.concat([a, b], dim=1)
            c4_d = jt.concat([a, b, c, d], dim=1)
            for t in (fl_d, ro_d, tu_d, tl_d, tu_bf_d, tr_d, dg_d, rp_d, c2_d, c4_d):
                assert t.is_finished, "expected materialized direct-exec output"

        with jt.flag_scope(keep_graph=1), jt.no_grad():
            fl_g = jt.flip(x, dim=-1)
            ro_g = jt.roll(x, shifts=7, dims=-1)
            tu_g = jt.triu(x, diagonal=3)
            tl_g = jt.tril(x, diagonal=-2)
            tu_bf_g = jt.triu(x_bf, diagonal=3)
            tr_g = backend_op("shape")(m, 0, 0, 4)
            dg_g = jt.diag(v, diagonal=2)
            rp_g = a.repeat(2, 3)
            c2_g = jt.concat([a, b], dim=1)
            c4_g = jt.concat([a, b, c, d], dim=1)

        for out_d, out_g in (
            (fl_d, fl_g), (ro_d, ro_g), (tu_d, tu_g), (tl_d, tl_g),
            (tu_bf_d.float32(), tu_bf_g.float32()), (tr_d, tr_g),
            (dg_d, dg_g), (rp_d, rp_g), (c2_d, c2_g), (c4_d, c4_g),
        ):
            np.testing.assert_allclose(out_d.numpy(), out_g.numpy(), rtol=1e-5, atol=1e-5)

        # Verify zero-transpose meshgrid xy and tuple input parity against NumPy
        gx = jt.array(np.arange(5, dtype=np.float32))
        gy = jt.array(np.arange(7, dtype=np.float32) * 2.0)
        gz = jt.array(np.arange(3, dtype=np.float32) + 10.0)
        for indexing in ("ij", "xy"):
            o_var = jt.meshgrid(gx, gy, gz, indexing=indexing)
            o_tup = jt.meshgrid((gx, gy, gz), indexing=indexing)
            exp = np.meshgrid(gx.numpy(), gy.numpy(), gz.numpy(), indexing=indexing)
            for a_v, a_t, e in zip(o_var, o_tup, exp):
                np.testing.assert_array_equal(a_v.numpy(), e)
                np.testing.assert_array_equal(a_t.numpy(), e)

    def test_extreme_diagonals_int64_min_roll_and_cat_validation(self):
        i64_max = (1 << 63) - 1
        i64_min = -(1 << 63)
        for dt in ("float32", "float16", "bfloat16"):
            with jt.no_grad():
                m = jt.array(np.arange(1, 33, dtype=np.float32).reshape(4, 8)).cast(dt).stop_grad()
                jt.sync([m])
                for diag in (i64_max, i64_min, 10**18, -10**18):
                    tu = jt.triu(m, diagonal=diag)
                    tl = jt.tril(m, diagonal=diag)
                    assert tu.is_finished and tl.is_finished
                    if diag > 0:
                        np.testing.assert_array_equal(tu.float32().numpy(), np.zeros((4, 8), dtype=np.float32))
                        np.testing.assert_array_equal(tl.float32().numpy(), m.float32().numpy())
                    else:
                        np.testing.assert_array_equal(tu.float32().numpy(), m.float32().numpy())
                        np.testing.assert_array_equal(tl.float32().numpy(), np.zeros((4, 8), dtype=np.float32))

        m2 = jt.arange(12, dtype="float32").reshape(3, 4)
        m2.sync()
        with jt.no_grad():
            for off in (i64_max, i64_min, 100, -100):
                d_out = backend_op("shape")(m2, 0, off, 6)
                assert d_out.is_finished and tuple(d_out.shape) == (0,)

        v1 = jt.arange(4, dtype="float32")
        v1.sync()
        with pytest.raises(RuntimeError):
            jt.core.ops.fast_shape(v1, 0, i64_min, 5).sync()

        with pytest.raises(RuntimeError):
            jt.core.ops.fast_cat2(m2, 0, -1, 0, False).sync()

        xr = jt.array(np.arange(20, dtype="float32").reshape(4, 5)).start_grad()
        wr = jt.array(np.arange(1, 21, dtype="float32").reshape(4, 5))
        gr = jt.grad((jt.roll(xr, shifts=i64_min, dims=-1) * wr).sum(), xr).numpy()
        exp_shift = -(i64_min % 5)
        np.testing.assert_allclose(gr, np.roll(wr.numpy(), shift=exp_shift, axis=-1), rtol=1e-5, atol=1e-5)

    def test_flatten_edge_semantics_and_custom_provider_precedence(self, monkeypatch):
        from jittor._runtime.dispatch import override_kernel, register_kernel, unregister_kernel
        from jittor._core import var as var_mod

        x = jt.arange(24, dtype="float32").reshape(2, 3, 4)
        x.sync()
        nc = x.transpose(0, 2)
        assert jt.flatten(nc, 1, 1) is nc
        fl_view = jt.flatten(x, 1)
        fl_view.sync()
        assert fl_view._storage_address == x._storage_address

        with pytest.raises(IndexError, match="-99"):
            jt.flatten(x, -99, -1)
        with pytest.raises(IndexError, match="99"):
            jt.flatten(x, 0, 99)

        seen_fl = []
        orig_td = var_mod._try_dispatch
        def custom_td(op, *a, **kw):
            seen_fl.append(op)
            return orig_td(op, *a, **kw)
        monkeypatch.setattr(var_mod, "_try_dispatch", custom_td)
        out_custom = jt.flatten(x, 1)
        assert seen_fl == ["flatten"]
        assert tuple(out_custom.shape) == (2, 12)
        monkeypatch.setattr(var_mod, "_try_dispatch", orig_td)

        sentinel = jt.zeros((1,), dtype="float32")
        with override_kernel("flatten", "cuda", lambda *a, **kw: sentinel):
            assert jt.flatten(x, 1) is sentinel
        with override_kernel("tensor.flip", "cuda", lambda *a, **kw: sentinel):
            assert jt.flip(x, dim=-1) is sentinel

        acl_fn = lambda *a, **kw: sentinel
        i32_fn = lambda *a, **kw: sentinel
        no_fn = lambda *a, **kw: sentinel
        register_kernel("tensor.triu", "acl", acl_fn)
        try:
            register_kernel("tensor.tril", "cuda", i32_fn, dtypes={"int32"})
            try:
                register_kernel("tensor.roll", "cuda", no_fn, supports=lambda *a, **kw: False)
                try:
                    with jt.no_grad():
                        m = jt.arange(16, dtype="float32").reshape(4, 4).stop_grad()
                        jt.sync([m])
                        tu = jt.triu(m, diagonal=1)
                        tl = jt.tril(m, diagonal=-1)
                        ro = jt.roll(m, shifts=2, dims=-1)
                        assert tu.is_finished and tl.is_finished and ro.is_finished
                        np.testing.assert_array_equal(tu.numpy(), np.triu(m.numpy(), k=1))
                        np.testing.assert_array_equal(tl.numpy(), np.tril(m.numpy(), k=-1))
                        np.testing.assert_array_equal(ro.numpy(), np.roll(m.numpy(), shift=2, axis=-1))
                finally:
                    unregister_kernel("tensor.roll", "cuda", no_fn)
            finally:
                unregister_kernel("tensor.tril", "cuda", i32_fn)
        finally:
            unregister_kernel("tensor.triu", "acl", acl_fn)

        with jt.no_grad():
            fl_it = jt.flip(x, dims=iter([2]))
            assert fl_it.is_finished
            np.testing.assert_array_equal(fl_it.numpy(), np.flip(x.numpy(), axis=2))

    def test_overflow_guards_diagonal_grad_cross_grad_repeat_cat_grad(self):
        i64_max = (1 << 63) - 1
        i64_min = -(1 << 63)
        v1 = jt.ones((1,), dtype="float32")
        v1.sync()
        with pytest.raises(RuntimeError):
            jt.core.ops.fast_shape(v1, 0, (1 << 31) - 1, 5).sync()
        with pytest.raises(RuntimeError):
            jt.core.ops.fast_repeat(v1, [(1 << 62)]).sync()

        for off in (i64_min, i64_max, 10, -10):
            m = jt.arange(12, dtype="float32").reshape(3, 4).start_grad()
            d_empty = jt.core.ops.fast_shape(m, 0, off, 6)
            assert tuple(d_empty.shape) == (0,)
            gm = jt.grad(d_empty.sum(), m).numpy()
            np.testing.assert_array_equal(gm, np.zeros((3, 4), dtype=np.float32))

        with jt.no_grad():
            m3 = jt.arange(24, dtype="float32").reshape(2, 3, 4).stop_grad()
            jt.sync([m3])
            d6_d = backend_op("shape")(m3, 0, 1, 6)
            c2c_d = backend_op("cat2")(m3, 2, 3, 0, False)
            assert d6_d.is_finished and c2c_d.is_finished
        with jt.flag_scope(keep_graph=1), jt.no_grad():
            d6_g = backend_op("shape")(m3, 0, 1, 6)
            c2c_g = backend_op("cat2")(m3, 2, 3, 0, False)
        np.testing.assert_array_equal(d6_d.numpy(), d6_g.numpy())
        np.testing.assert_array_equal(c2c_d.numpy(), c2c_g.numpy())

        rng = np.random.default_rng(99)
        a_np = rng.standard_normal((4, 3)).astype(np.float32)
        b_np = rng.standard_normal((4, 3)).astype(np.float32)
        w_np = rng.standard_normal((4, 3)).astype(np.float32)
        a = jt.array(a_np).start_grad()
        b = jt.array(b_np).start_grad()
        w = jt.array(w_np)
        ga, gb = jt.grad((jt.cross(a, b, dim=-1) * w).sum(), [a, b])
        np.testing.assert_allclose(ga.numpy(), np.cross(b_np, w_np, axis=-1), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(gb.numpy(), np.cross(w_np, a_np, axis=-1), rtol=1e-4, atol=1e-4)

        xr = jt.array(a_np).start_grad()
        wr = jt.array(rng.standard_normal((8, 6)).astype(np.float32))
        gr = jt.grad((xr.repeat(2, 2) * wr).sum(), xr).numpy()
        np.testing.assert_allclose(gr, wr.numpy().reshape(2, 4, 2, 3).sum(axis=(0, 2)), rtol=1e-4, atol=1e-4)

        xc = jt.array(a_np).start_grad()
        yd = jt.array(b_np).start_grad()
        wc = jt.array(rng.standard_normal((4, 9)).astype(np.float32))
        gxc, gyd = jt.grad((jt.concat([xc, yd, xc], dim=1) * wc).sum(), [xc, yd])
        np.testing.assert_allclose(gxc.numpy(), wc.numpy()[:, :3] + wc.numpy()[:, 6:], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(gyd.numpy(), wc.numpy()[:, 3:6], rtol=1e-4, atol=1e-4)
