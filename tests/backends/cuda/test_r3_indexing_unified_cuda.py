import functools
import gc
import numpy as np
from _helpers.child_process import run_child_script
import pytest
import jittor as jt
from jittor._runtime import dispatch as _dispatch
from jittor._runtime.dispatch import backend_op, override_kernel
from jittor.ops import advanced_indexing


pytestmark = pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")


def _run_subprocess(code, env_extra=None):
    return run_child_script(code, env=env_extra, text=True, crash_isolated=True, timeout=120)


class TestR3IndexingUnifiedCuda:
    @pytest.fixture(autouse=True)
    def _cuda_scope(self):
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            yield
        gc.collect()
        jt.sync_all(True)
        gc.collect()

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "int32", "int64", "uint8", "int8", "float64"])
    @pytest.mark.parametrize("i0_dt,i1_dt", [("int32", "int32"), ("int32", "int64"), ("int64", "int32"), ("int64", "int64")])
    @pytest.mark.parametrize("inner_shape", [(), (3,), (16,)])
    def test_fancy2d_native_getitem_direct_and_graph_all_widths(self, dtype, i0_dt, i1_dt, inner_shape):
        rng = np.random.default_rng(1000 + len(inner_shape))
        shape = (12, 10) + inner_shape
        if dtype in ("float32", "float16", "bfloat16", "float64"):
            x_np = rng.standard_normal(shape).astype(np.float64 if dtype == "float64" else np.float32)
        elif dtype == "uint8":
            x_np = rng.integers(0, 200, size=shape, dtype=np.uint8)
        elif dtype == "int8":
            x_np = rng.integers(-100, 100, size=shape, dtype=np.int8)
        else:
            x_np = rng.integers(-1000, 1000, size=shape, dtype=np.int32 if dtype == "int32" else np.int64)

        i0_np = rng.integers(-12, 12, size=(64,), dtype=np.int32 if i0_dt == "int32" else np.int64)
        i1_np = rng.integers(-10, 10, size=(64,), dtype=np.int32 if i1_dt == "int32" else np.int64)

        with jt.no_grad():
            x = jt.array(x_np).cast(dtype).stop_grad()
            i0 = jt.array(i0_np, dtype=i0_dt)
            i1 = jt.array(i1_np, dtype=i1_dt)
            jt.sync([x, i0, i1])
            assert str(x.dtype) == dtype
            assert str(i0.dtype) == i0_dt
            assert str(i1.dtype) == i1_dt

            out_d = x[i0, i1]
            assert out_d.is_finished, "native x[i0, i1] should execute directly on CUDA"
            out_1d = x[i0]
            assert out_1d.is_finished, "native x[i0] should execute directly on CUDA"
            out_trail = x[i0, i1, None]
            assert out_trail.is_finished
            assert tuple(out_trail.shape) == (64, 1) + inner_shape

        with jt.flag_scope(keep_graph=1), jt.no_grad():
            out_g = x[i0, i1]
            out_1d_g = x[i0]
            assert out_g._producer_name() == "fast_gather", f"got producer {out_g._producer_name()}"
            assert out_1d_g._producer_name() == "fast_gather", f"got producer {out_1d_g._producer_name()}"

        ref = x.float64().numpy()[i0_np, i1_np] if dtype == "float64" else x.float32().numpy()[i0_np, i1_np]
        ref_1d = x.float64().numpy()[i0_np] if dtype == "float64" else x.float32().numpy()[i0_np]
        got_d = out_d.float64().numpy() if dtype == "float64" else out_d.float32().numpy()
        got_g = out_g.float64().numpy() if dtype == "float64" else out_g.float32().numpy()
        got_tr = out_trail.float64().numpy() if dtype == "float64" else out_trail.float32().numpy()
        got_1d = out_1d.float64().numpy() if dtype == "float64" else out_1d.float32().numpy()
        np.testing.assert_array_equal(got_d, ref)
        np.testing.assert_array_equal(got_g, ref)
        np.testing.assert_array_equal(got_tr, np.expand_dims(ref, axis=1))
        np.testing.assert_array_equal(got_1d, ref_1d)
        np.testing.assert_array_equal(
            out_1d_g.float64().numpy() if dtype == "float64" else out_1d_g.float32().numpy(),
            ref_1d,
        )

    @pytest.mark.parametrize("i0_dt,i1_dt", [("int32", "int32"), ("int64", "int32"), ("int32", "int64"), ("int64", "int64")])
    def test_fancy2d_public_autograd_duplicates_and_fp64_grad(self, i0_dt, i1_dt):
        rng = np.random.default_rng(77)
        x_np = rng.standard_normal((8, 6, 4)).astype(np.float32)
        w_np = rng.standard_normal((10, 4)).astype(np.float32)
        i0_np = np.array([0, -1, 0, 3, -8, 7, 3, 2, 0, -1], dtype=np.int32 if i0_dt == "int32" else np.int64)
        i1_np = np.array([1, -1, 1, 2, 0, -6, 2, 5, 1, -1], dtype=np.int32 if i1_dt == "int32" else np.int64)
        exp32 = np.zeros_like(x_np)
        np.add.at(exp32, (i0_np, i1_np), w_np)
        exp64 = np.zeros(x_np.shape, dtype=np.float64)
        np.add.at(exp64, (i0_np, i1_np), w_np.astype(np.float64))

        x = jt.array(x_np).start_grad()
        i0 = jt.array(i0_np, dtype=i0_dt)
        i1 = jt.array(i1_np, dtype=i1_dt)
        w = jt.array(w_np)
        y = x[i0, i1]
        assert y._producer_name() == "fast_gather"
        gx = jt.grad((y * w).sum(), x).numpy()
        np.testing.assert_allclose(gx, exp32, rtol=1e-5, atol=1e-5)

        x64 = jt.array(x_np.astype(np.float64), dtype="float64").start_grad()
        w64 = jt.array(w_np.astype(np.float64), dtype="float64")
        y64_op = jt.core.ops.fast_gather(x64, i0, i1)
        gx64_op = jt.grad((y64_op * w64).sum(), x64).numpy()
        np.testing.assert_allclose(gx64_op, exp64, rtol=1e-10, atol=1e-10)
        y64_pub = x64[i0, i1]
        assert y64_pub._producer_name() == "fast_gather"
        gx64_pub = jt.grad((y64_pub * w64).sum(), x64).numpy()
        np.testing.assert_allclose(gx64_pub, exp64, rtol=1e-10, atol=1e-10)

    def test_fancy2d_noncontiguous_upstream_grad_rank4(self):
        rng = np.random.default_rng(1234)
        x_np = rng.standard_normal((4, 5, 3, 7)).astype(np.float32)
        w_bcast_np = rng.standard_normal((3, 3)).astype(np.float32)
        w_trans_np = rng.standard_normal((3, 7, 3)).astype(np.float32)
        i0_np = np.array([0, 2, 0], dtype=np.int64)
        i1_np = np.array([1, 3, 1], dtype=np.int64)

        # Case 1: Partially broadcast (stride-0) upstream gradient from y.sum(-1) * w.
        x = jt.array(x_np).start_grad()
        i0 = jt.array(i0_np, dtype="int64")
        i1 = jt.array(i1_np, dtype="int64")
        w_b = jt.array(w_bcast_np)
        y = x[i0, i1]
        assert y._producer_name() == "fast_gather"
        gx_b = jt.grad((y.sum(-1) * w_b).sum(), x).numpy()
        exp_b = np.zeros_like(x_np)
        np.add.at(exp_b, (i0_np, i1_np), np.broadcast_to(w_bcast_np[:, :, None], (3, 3, 7)))
        np.testing.assert_allclose(gx_b, exp_b, rtol=1e-5, atol=1e-5)

        # Case 2: Transposed non-contiguous upstream gradient.
        x2 = jt.array(x_np).start_grad()
        w_t = jt.array(w_trans_np)
        y2 = x2[i0, i1]
        gx_t = jt.grad((y2.transpose(0, 2, 1) * w_t).sum(), x2).numpy()
        exp_t = np.zeros_like(x_np)
        np.add.at(exp_t, (i0_np, i1_np), w_trans_np.transpose(0, 2, 1))
        np.testing.assert_allclose(gx_t, exp_t, rtol=1e-5, atol=1e-5)

    def test_fancy2d_saved_tensor_mutation_policy_torch_mode(self):
        code = (
            "import os\n"
            "os.environ['JITTOR_TORCH_SHIM'] = '1'\n"
            "import numpy as np\n"
            "import torch\n"
            "import jittor as jt\n"
            "jt.flags.use_cuda = 1\n"
            "jt.flags.auto_convert_64_to_32 = 0\n"
            "x = torch.randn((4, 5, 3), device='cuda', requires_grad=True)\n"
            "i0 = torch.tensor([0, 2, 0], dtype=torch.int64, device='cuda')\n"
            "i1 = torch.tensor([1, 3, 1], dtype=torch.int64, device='cuda')\n"
            "y = x[i0, i1]\n"
            "jt.sync([y])\n"
            "# Mutating x after forward must NOT fail because gather derivative does not depend on x's values.\n"
            "with torch.no_grad():\n"
            "    x.add_(5.0)\n"
            "y.sum().backward()\n"
            "exp = np.zeros((4, 5, 3), dtype=np.float32)\n"
            "np.add.at(exp, ([0, 2, 0], [1, 3, 1]), np.ones((3, 3), dtype=np.float32))\n"
            "np.testing.assert_allclose(x.grad.detach().cpu().numpy(), exp, rtol=1e-5, atol=1e-5)\n"
            "# Empty index case: mutating x after forward must also succeed.\n"
            "xe = torch.randn((4, 5, 3), device='cuda', requires_grad=True)\n"
            "ie0 = torch.empty((0,), dtype=torch.int64, device='cuda')\n"
            "ie1 = torch.empty((0,), dtype=torch.int64, device='cuda')\n"
            "ye = xe[ie0, ie1]\n"
            "jt.sync([ye])\n"
            "with torch.no_grad():\n"
            "    xe.add_(2.0)\n"
            "ye.sum().backward()\n"
            "np.testing.assert_array_equal(xe.grad.detach().cpu().numpy(), np.zeros((4, 5, 3), dtype=np.float32))\n"
            "# Mutating a saved index tensor after forward MUST raise a saved-tensor version error.\n"
            "x2 = torch.randn((4, 5, 3), device='cuda', requires_grad=True)\n"
            "j0 = torch.tensor([0, 2], dtype=torch.int64, device='cuda')\n"
            "j1 = torch.tensor([1, 3], dtype=torch.int64, device='cuda')\n"
            "y2 = x2[j0, j1]\n"
            "assert y2._producer_name() == 'fast_gather', f'got {y2._producer_name()}'\n"
            "jt.sync([y2])\n"
            "with torch.no_grad():\n"
            "    j0.zero_()\n"
            "err_msg = ''\n"
            "try:\n"
            "    y2.sum().backward()\n"
            "except RuntimeError as exc:\n"
            "    err_msg = str(exc)\n"
            "assert 'modified by an inplace operation' in err_msg, f'unexpected error: {err_msg!r}'\n"
            "print('TORCH_SAVED_VERSION_OK')\n"
        )
        proc = _run_subprocess(code, env_extra={"JITTOR_TORCH_SHIM": "1"})
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "TORCH_SAVED_VERSION_OK" in proc.stdout

    def test_fancy2d_empty_forward_and_backward_and_noncontig(self):
        for shape in ((0, 4, 8), (4, 0, 8), (0, 0), (4, 5, 0)):
            for dt in ("float32", "float64"):
                x = jt.empty(shape, dtype=dt).start_grad()
                i0 = jt.empty((0,), dtype="int64")
                i1 = jt.empty((0,), dtype="int32")
                jt.sync([x, i0, i1])
                y = jt.core.ops.fast_gather(x, i0, i1)
                assert tuple(y.shape) == (0,) + shape[2:]
                gx = jt.grad(y.sum(), x)
                assert tuple(gx.shape) == shape
                np.testing.assert_array_equal(gx.numpy(), np.zeros(shape, dtype=np.float64 if dt == "float64" else np.float32))

        x_base = jt.arange(2 * 6 * 5 * 4, dtype="float32").reshape(6, 5, 8).start_grad()
        x_nc = x_base.transpose(1, 0, 2)
        i0_nc = jt.array(np.array([0, 99, 2, 99, -1, 99], dtype=np.int64), dtype="int64")[::2]
        i1_nc = jt.array(np.array([1, 99, -2, 99, 5, 99], dtype=np.int32), dtype="int32")[::2]
        y_nc = x_nc[i0_nc, i1_nc]
        ref_nc = x_nc.numpy()[[0, 2, -1], [1, -2, 5]]
        np.testing.assert_array_equal(y_nc.numpy(), ref_nc)
        g_nc = jt.grad(y_nc.sum(), x_base).numpy()
        assert g_nc.sum() == pytest.approx(3.0 * 8.0)

        with jt.no_grad():
            full = jt.arange(30, dtype="float32").stop_grad()
            full.sync()
            x_mis = full[1:25].reshape(4, 6)
            i0 = jt.array([0, 3, -1], dtype="int64")
            i1 = jt.array([1, 5, 0], dtype="int32")
            jt.sync([i0, i1])
            out_mis = x_mis[i0, i1]
            np.testing.assert_array_equal(out_mis.numpy(), x_mis.numpy()[[0, 3, -1], [1, 5, 0]])

    def test_fancy2d_gradient_only_per_dimension_oob_traps(self):
        cases = [
            ("(2, 3)", "[0]", "[3]", "1", "3"),
            ("(2, 3)", "[1]", "[-4]", "1", "-4"),
            ("(4, 5, 0)", "[99]", "[0]", "0", "99"),
        ]
        for shp, i0_s, i1_s, exp_dim, exp_idx in cases:
            code = (
                "import jittor as jt\n"
                "jt.flags.use_cuda = 1\n"
                "jt.flags.auto_convert_64_to_32 = 0\n"
                f"x = jt.ones({shp}, dtype='float32').start_grad()\n"
                f"i0 = jt.array({i0_s}, dtype='int64')\n"
                f"i1 = jt.array({i1_s}, dtype='int64')\n"
                "jt.sync([x, i0, i1])\n"
                "y = jt.core.ops.fast_gather(x, i0, i1)\n"
                "loss = y.sum()\n"
                "gx = jt.grad(loss, x)\n"
                "del y, loss\n"
                "jt.sync([gx], True, False)\n"
            )
            proc = _run_subprocess(code)
            assert proc.returncode != 0, f"expected OOB trap for shape={shp} i0={i0_s} i1={i1_s}"
            combined = proc.stdout + proc.stderr
            assert f"index {exp_idx} is out of bounds for dimension {exp_dim}" in combined, combined

    def test_gather_take_scatter_masked_fill_direct_graph_and_empty_dim_parity(self):
        rng = np.random.default_rng(2026)
        x_np = rng.standard_normal((32, 64)).astype(np.float32)
        g_idx_np = rng.integers(0, 64, size=(32, 16), dtype=np.int64)
        is_idx_np = rng.integers(0, 32, size=(12,), dtype=np.int64)
        tk_idx_np = rng.integers(-32 * 64, 32 * 64, size=(5, 7), dtype=np.int64)
        sc_idx_np = np.stack([rng.choice(64, size=16, replace=False) for _ in range(32)], axis=0).astype(np.int64)
        sc_dup_np = rng.integers(0, 64, size=(32, 16), dtype=np.int64)
        sc_src_np = rng.standard_normal((32, 16)).astype(np.float32)
        ia_idx_np = rng.integers(0, 32, size=(12,), dtype=np.int64)
        ia_src_np = rng.standard_normal((12, 64)).astype(np.float32)
        mask_np = (x_np > 0.3)

        with jt.no_grad():
            x = jt.array(x_np).stop_grad()
            g_idx = jt.array(g_idx_np, dtype="int64")
            is_idx = jt.array(is_idx_np, dtype="int64")
            tk_idx = jt.array(tk_idx_np, dtype="int64")
            sc_idx = jt.array(sc_idx_np, dtype="int64")
            sc_dup = jt.array(sc_dup_np, dtype="int64")
            sc_src = jt.array(sc_src_np).stop_grad()
            ia_idx = jt.array(ia_idx_np, dtype="int64")
            ia_src = jt.array(ia_src_np).stop_grad()
            mask = jt.array(mask_np)
            jt.sync([x, g_idx, is_idx, tk_idx, sc_idx, sc_dup, sc_src, ia_idx, ia_src, mask])

            # shape_mode=1 (leading None) must decline nonzero dimensions to keep direct/graph shapes identical.
            assert backend_op("gather")(x, is_idx, 1, 1, 1) is None
            # shape_mode=3 (gather fast-path) must decline non-zero modes, empty index, non-contig last-dim, and 3D fp32 last-dim.
            assert backend_op("gather")(x, is_idx, 0, 1, 3) is None
            assert backend_op("gather")(x, jt.empty((32, 0), dtype="int64"), 1, 0, 3) is None
            g_nc = g_idx[:, ::2]
            assert not g_nc._storage_is_contiguous()
            assert backend_op("gather")(x, g_nc, 1, 0, 3) is None
            x3 = jt.ones((2, 4, 8), dtype="float32").stop_grad()
            i3 = jt.zeros((2, 4, 3), dtype="int64")
            jt.sync([x3, i3])
            assert backend_op("gather")(x3, i3, 2, 0, 3) is None

            g_d = jt.gather(x, 1, g_idx)
            is_d = jt.index_select(x, 0, is_idx)
            tk_d = backend_op("gather")(x, tk_idx, 0, 2)
            sc_d = jt.scatter(x, 1, sc_idx, sc_src)
            sa_d = jt.scatter(x, 1, sc_dup, sc_src, reduce="add")
            sz_d = backend_op("scatter")(x, sc_dup, sc_src, 1, 1.0, 1, True)
            ia_d = jt.index_add(x, 0, ia_idx, ia_src, alpha=0.5)
            mf_d = x.masked_fill(mask, -9.0)
            for t in (g_d, is_d, tk_d, sc_d, sa_d, sz_d, ia_d, mf_d):
                assert t.is_finished, "expected materialized direct-exec output"

        with jt.flag_scope(keep_graph=1), jt.no_grad():
            g_g = jt.gather(x, 1, g_idx)
            is_g = jt.index_select(x, 0, is_idx)
            tk_g = backend_op("gather")(x, tk_idx, 0, 2)
            sc_g = jt.scatter(x, 1, sc_idx, sc_src)
            sa_g = jt.scatter(x, 1, sc_dup, sc_src, reduce="add")
            sz_g = backend_op("scatter")(x, sc_dup, sc_src, 1, 1.0, 1, True)
            ia_g = jt.index_add(x, 0, ia_idx, ia_src, alpha=0.5)
            mf_g = x.masked_fill(mask, -9.0)

        for d_out, g_out in (
            (g_d, g_g), (is_d, is_g), (tk_d, tk_g), (sc_d, sc_g),
            (sa_d, sa_g), (sz_d, sz_g), (ia_d, ia_g), (mf_d, mf_g),
        ):
            np.testing.assert_allclose(d_out.numpy(), g_out.numpy(), rtol=1e-4, atol=1e-4)

        with jt.no_grad():
            xe = jt.empty((0, 0), dtype="float32").stop_grad()
            ie = jt.array([0], dtype="int64")
            se = jt.empty((1, 0), dtype="float32").stop_grad()
            jt.sync([xe, ie, se])
            with pytest.raises(RuntimeError):
                backend_op("scatter")(xe, ie, se, 0, 1.0, 2, False).sync()
        with jt.flag_scope(keep_graph=1), jt.no_grad():
            with pytest.raises(RuntimeError):
                backend_op("scatter")(xe, ie, se, 0, 1.0, 2, False).sync()

    def test_cuda_provider_observability_var_getitem_and_wrapper_rejection(self, monkeypatch):
        x = jt.ones((4, 6), dtype="float32")
        g_idx = jt.zeros((4, 3), dtype="int64")
        ia_idx = jt.array([0, 2], dtype="int64")
        ia_src = jt.ones((2, 6), dtype="float32")
        jt.sync([x, g_idx, ia_idx, ia_src])
        marker = x + 7.0

        # Canonical built-in provider identity check must be True for the real registrations.
        advanced_indexing._ensure_cuda_indexing()
        assert advanced_indexing._only_builtin_cuda_provider(
            "tensor.gather",
            advanced_indexing._CANONICAL_GATHER_CUDA,
            advanced_indexing._CANONICAL_GATHER_SUPPORTS,
        )
        assert advanced_indexing._only_builtin_cuda_provider(
            "tensor.index_add",
            advanced_indexing._CANONICAL_INDEX_ADD_CUDA,
            advanced_indexing._CANONICAL_INDEX_ADD_SUPPORTS,
        )

        # Replacing supports predicate (or adding dtypes restriction) on the SAME canonical impl must NOT bypass dispatch.
        pred_calls = []
        def custom_supports(*a, **kw):
            pred_calls.append("custom_supports")
            raise ValueError("predicate_invoked")
        with override_kernel(
            "tensor.index_add", "cuda",
            advanced_indexing._CANONICAL_INDEX_ADD_CUDA,
            supports=custom_supports,
        ):
            assert not advanced_indexing._only_builtin_cuda_provider(
                "tensor.index_add",
                advanced_indexing._CANONICAL_INDEX_ADD_CUDA,
                advanced_indexing._CANONICAL_INDEX_ADD_SUPPORTS,
            )
            with pytest.raises(ValueError, match="predicate_invoked"):
                jt.index_add(x, 0, ia_idx, ia_src)
            assert pred_calls == ["custom_supports"]

        pred_calls.clear()
        with override_kernel(
            "tensor.gather", "cuda",
            advanced_indexing._CANONICAL_GATHER_CUDA,
            supports=custom_supports,
        ):
            assert not advanced_indexing._only_builtin_cuda_provider(
                "tensor.gather",
                advanced_indexing._CANONICAL_GATHER_CUDA,
                advanced_indexing._CANONICAL_GATHER_SUPPORTS,
            )
            with pytest.raises(ValueError, match="predicate_invoked"):
                jt.gather(x, 1, g_idx)
            assert pred_calls == ["custom_supports"]

        with override_kernel(
            "tensor.index_add", "cuda",
            advanced_indexing._CANONICAL_INDEX_ADD_CUDA,
            supports=advanced_indexing._CANONICAL_INDEX_ADD_SUPPORTS,
            dtypes=("float16",),
        ):
            assert not advanced_indexing._only_builtin_cuda_provider(
                "tensor.index_add",
                advanced_indexing._CANONICAL_INDEX_ADD_CUDA,
                advanced_indexing._CANONICAL_INDEX_ADD_SUPPORTS,
            )

        seen = []
        # Same-name override (and functools.wraps) MUST NOT bypass dispatch!
        def _gather_last_dim_cuda(a, d, i):
            seen.append("same_name_gather")
            return marker
        with override_kernel("tensor.gather", "cuda", _gather_last_dim_cuda):
            assert jt.gather(x, 1, g_idx) is marker
            assert seen == ["same_name_gather"]

        seen.clear()
        orig_ia_impl = advanced_indexing._CANONICAL_INDEX_ADD_CUDA
        @functools.wraps(orig_ia_impl)
        def wrapped_ia(a, d, i, s, al=1):
            seen.append("wrapped_ia")
            return marker
        with override_kernel("tensor.index_add", "cuda", wrapped_ia):
            assert jt.index_add(x, 0, ia_idx, ia_src) is marker
            assert seen == ["wrapped_ia"]

        seen.clear()
        pending_src = ia_src + 1.0
        with override_kernel("tensor.index_add", "cuda", lambda a, d, i, s, al: (seen.append("decl"), None)[1]):
            _ = jt.index_add(x, 0, ia_idx, pending_src)
            assert seen == ["decl"]

        seen.clear()
        with override_kernel("tensor.getitem", "cuda", lambda a, k, rx=None: (seen.append("gi"), marker)[1]):
            assert x[ia_idx] is marker
            assert x[ia_idx, ia_idx] is marker
            assert seen == ["gi", "gi"]

        # Rebinding dispatch.select_kernel must remain observable.
        sel_calls = []
        orig_sel = _dispatch.select_kernel
        def observe_sel(op, *a, **kw):
            sel_calls.append(op)
            return orig_sel(op, *a, **kw)
        monkeypatch.setattr(_dispatch, "select_kernel", observe_sel)
        _ = jt.gather(x, 1, g_idx)
        _ = jt.index_add(x, 0, ia_idx, ia_src)
        assert "tensor.gather" in sel_calls and "tensor.index_add" in sel_calls
        monkeypatch.setattr(_dispatch, "select_kernel", orig_sel)

        # Rebinding advanced_indexing.try_dispatch must remain observable.
        calls = []
        orig_td = advanced_indexing.try_dispatch
        def observe(op, *a, **kw):
            calls.append(op)
            return orig_td(op, *a, **kw)
        monkeypatch.setattr(advanced_indexing, "try_dispatch", observe)
        _ = jt.gather(x, 1, g_idx)
        _ = jt.index_add(x, 0, ia_idx, ia_src)
        assert "tensor.gather" in calls and "tensor.index_add" in calls
        monkeypatch.setattr(advanced_indexing, "try_dispatch", orig_td)

        # Warm the gather fast-path cache, then verify replacing _indexing_dim / _indexing_index / _jittor_dtype_name stays observable.
        with jt.no_grad():
            _ = jt.gather(x, 1, g_idx)
        for attr in ("_indexing_dim", "_indexing_index", "_jittor_dtype_name"):
            orig_fn = getattr(advanced_indexing, attr)
            hook_hits = []
            def make_hook(orig, hits):
                def _hook(*a, **kw):
                    hits.append(True)
                    return orig(*a, **kw)
                return _hook
            monkeypatch.setattr(advanced_indexing, attr, make_hook(orig_fn, hook_hits))
            with jt.no_grad():
                _ = jt.gather(x, 1, g_idx)
            assert hook_hits, f"warm gather shortcut bypassed rebound {attr}"
            monkeypatch.setattr(advanced_indexing, attr, orig_fn)

        # Monkeypatched Var.getitem sentinel MUST be invoked for both x[idx] and x[idx0, idx1].
        vg_calls = []
        def custom_var_getitem(self, slices):
            vg_calls.append(type(slices).__name__)
            return marker
        monkeypatch.setattr(jt.Var, "getitem", custom_var_getitem)
        with jt.no_grad():
            assert x[ia_idx] is marker
            assert x[ia_idx, ia_idx] is marker
        assert len(vg_calls) == 2

        # Callback-free wrapper inspection must reject foreign _torch_object_state without invoking properties.
        callback_fired = []
        class _EvilState:
            @property
            def data_owner(self):
                callback_fired.append("data_owner")
                return None
            @property
            def force_cpu(self):
                callback_fired.append("force_cpu")
                return False
            @property
            def scalar_marker(self):
                callback_fired.append("scalar_marker")
                return False

        x_adv = jt.arange(12, dtype="float32").reshape(3, 4)
        i_adv = jt.array([0, 2], dtype="int64")
        jt.sync([x_adv, i_adv])
        x_adv.__dict__["_torch_object_state"] = _EvilState()
        with jt.no_grad():
            res = jt.core._fast_getitem(x_adv, i_adv)
            assert res is NotImplemented
            assert callback_fired == []
            res2 = jt.core._fast_getitem(x_adv, (i_adv, i_adv))
            assert res2 is NotImplemented
            assert callback_fired == []
