import gc
import importlib
import numpy as np
import pytest
import jittor as jt
from _helpers.child_process import run_child_script

emb_mod = importlib.import_module("jittor.nn.functional.embedding")

pytestmark = pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")


def _ref_renorm_np(w_np, idx_np, max_norm, norm_type):
    w = w_np.astype(np.float32).copy()
    uniq = np.unique(idx_np.reshape(-1))
    p = float(norm_type)
    for r in uniq:
        row = w[int(r)]
        if p == float("inf"):
            norm = float(np.max(np.abs(row))) if row.size else 0.0
        elif p == float("-inf"):
            norm = float(np.min(np.abs(row))) if row.size else 0.0
        elif p == 0.0:
            norm = float(np.sum(row != 0.0))
        else:
            norm = float(np.sum(np.abs(row) ** p) ** (1.0 / p))
        if norm > max_norm:
            scale = float(max_norm) / max(norm, 1e-7)
            w[int(r)] = row * scale
    return w


def _run_cuda_oob_subprocess(code):
    return run_child_script(code, text=True, crash_isolated=True, timeout=60)


class TestR3EmbeddingMaxNormCuda:
    @pytest.fixture(autouse=True)
    def _cuda_scope(self):
        with jt.flag_scope(use_cuda=1):
            yield
        gc.collect()
        jt.sync_all(True)
        gc.collect()

    @pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
    @pytest.mark.parametrize("norm_type", [2.0, 1.0, 0.0, float("inf"), float("-inf"), 3.0, 1.5, -1.0])
    @pytest.mark.parametrize("D", [1, 16, 64, 512, 600])
    def test_max_norm_direct_exec_all_norms_and_dtypes(self, dtype, norm_type, D, monkeypatch):
        rng = np.random.default_rng(100 + D)
        V = 128
        w_np = (rng.standard_normal((V, D)) * 2.5).astype(np.float32)
        if norm_type < 0:
            w_np = np.where(np.abs(w_np) < 0.25, 0.5, w_np).astype(np.float32)
        idx_np = rng.integers(0, V, size=(16, 32), dtype=np.int64)
        idx_np[:, 0] = 7
        idx_np[:, 1] = 7

        def _forbid(*a, **kw):
            raise AssertionError("Python _renorm_rows fallback should not be invoked on materialized CUDA leaves")
        monkeypatch.setattr(emb_mod, "_renorm_rows", _forbid)

        for idx_dt in ("int32", "int64"):
            w = jt.array(w_np).cast(dtype)
            idx = jt.array(idx_np.astype(np.int32 if idx_dt == "int32" else np.int64), dtype=idx_dt)
            jt.sync([w, idx])
            assert str(idx.dtype) == idx_dt
            w_init = w.float32().numpy()
            before_ver = w.inplace_version
            with jt.no_grad():
                out = jt.nn.embedding(idx, w, max_norm=1.5, norm_type=norm_type)
                assert out.is_finished, "expected materialized direct-exec embedding output under no_grad"
            assert w.inplace_version == before_ver + 1
            ref_w = _ref_renorm_np(w_init, idx_np, 1.5, norm_type)
            ref_out = ref_w[idx_np]
            tol = 1e-4 if dtype == "float32" else (2e-2 if dtype == "float16" else 4e-2)
            np.testing.assert_allclose(w.float32().numpy(), ref_w, rtol=tol, atol=tol)
            np.testing.assert_allclose(out.float32().numpy(), ref_out, rtol=tol, atol=tol)

    def test_trainable_leaf_padding_idx_and_grad(self, monkeypatch):
        rng = np.random.default_rng(2026)
        w_np = (rng.standard_normal((32, 32)) * 3.0).astype(np.float32)
        idx_np = np.array([[0, 5, 5, 31], [12, 31, 0, 7]], dtype=np.int64)

        def _forbid(*a, **kw):
            raise AssertionError("Python _renorm_rows fallback should not be invoked on materialized trainable leaf")
        monkeypatch.setattr(emb_mod, "_renorm_rows", _forbid)

        for pad_idx in (5, -1):
            w = jt.array(w_np).start_grad()
            idx = jt.array(idx_np, dtype="int64")
            jt.sync([w, idx])
            before_ver = w.inplace_version
            out = jt.nn.embedding(idx, w, padding_idx=pad_idx, max_norm=1.0, norm_type=2.0)
            assert w.inplace_version == before_ver + 1
            ref_w = _ref_renorm_np(w_np, idx_np, 1.0, 2.0)
            np.testing.assert_allclose(w.numpy(), ref_w, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(out.numpy(), ref_w[idx_np], rtol=1e-4, atol=1e-4)
            norm_pad = pad_idx if pad_idx >= 0 else pad_idx + 32
            gw = jt.grad(out.sum(), w).numpy()
            exp_g = np.zeros_like(w_np)
            for r in idx_np.reshape(-1):
                if int(r) != norm_pad:
                    exp_g[int(r)] += 1.0
            np.testing.assert_allclose(gw, exp_g, rtol=1e-4, atol=1e-4)

    def test_edge_cases_zero_rows_maxnorm_zero_nan_and_zero_width(self):
        w_np = np.array(
            [[0.0, 0.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [np.nan, 1.0, 2.0, 3.0], [0.1, 0.2, 0.0, 0.0]],
            dtype=np.float32,
        )
        idx_np = np.array([0, 1, 2, 3], dtype=np.int64)
        w = jt.array(w_np)
        idx = jt.array(idx_np, dtype="int64")
        jt.sync([w, idx])
        with jt.no_grad():
            out = jt.nn.embedding(idx, w, max_norm=0.0, norm_type=2.0)
            assert out.is_finished
        w_res = w.numpy()
        np.testing.assert_array_equal(w_res[0], np.zeros(4, dtype=np.float32))
        np.testing.assert_allclose(w_res[1], np.zeros(4, dtype=np.float32), atol=1e-6)
        assert np.isnan(w_res[2, 0])
        np.testing.assert_allclose(w_res[3], np.zeros(4, dtype=np.float32), atol=1e-6)

        w_d0 = jt.empty((8, 0), dtype="float32")
        idx_v = jt.array(np.array([0, 7], dtype=np.int64), dtype="int64")
        jt.sync([w_d0, idx_v])
        with jt.no_grad():
            out_d0 = jt.nn.embedding(idx_v, w_d0, max_norm=1.0)
            assert out_d0.is_finished
            assert tuple(out_d0.shape) == (2, 0)
            out_d0_plain = jt.nn.embedding(idx_v, w_d0)
            assert out_d0_plain.is_finished
            assert tuple(out_d0_plain.shape) == (2, 0)

    def test_zero_width_and_fallback_reject_oob_and_negative_indices(self):
        with jt.flag_scope(use_cuda=0):
            for D in (0, 4):
                w_cpu = jt.ones((8, D), dtype="float32") if D > 0 else jt.empty((8, 0), dtype="float32")
                for bad in (-1, 8):
                    idx_bad = jt.array(np.array([bad], dtype=np.int64), dtype="int64")
                    for mn in (None, 1.0):
                        with pytest.raises(RuntimeError, match="out of bounds"):
                            out = jt.nn.embedding(idx_bad, w_cpu, max_norm=mn)
                            out.sync()

        for bad in (-1, 8):
            for mn_expr in ("None", "1.0"):
                code = (
                    "import numpy as np, jittor as jt\n"
                    "jt.flags.use_cuda = 1\n"
                    "w = jt.empty((8, 0), dtype=\"float32\")\n"
                    f"idx = jt.array(np.array([{bad}], dtype=np.int64), dtype=\"int64\")\n"
                    "jt.sync([w, idx])\n"
                    "with jt.no_grad():\n"
                    f"    out = jt.nn.embedding(idx, w, max_norm={mn_expr})\n"
                    "jt.sync_all(True)\n"
                )
                proc = _run_cuda_oob_subprocess(code)
                assert proc.returncode != 0, f"expected CUDA OOB trap for D=0 bad={bad} max_norm={mn_expr}"
                combined = proc.stdout + proc.stderr
                assert "out of bounds" in combined.lower() or "illegal" in combined.lower() or "trap" in combined.lower() or "assert" in combined.lower(), combined

        code_alias_neg = (
            "import numpy as np, jittor as jt\n"
            "jt.flags.use_cuda = 1\n"
            "base = jt.ones((8, 4), dtype=\"float32\") * 3.0\n"
            "base.sync()\n"
            "alias_v = base._storage_data_alias()\n"
            "idx = jt.array(np.array([-1], dtype=np.int64), dtype=\"int64\")\n"
            "jt.sync([alias_v, idx])\n"
            "out = jt.nn.embedding(idx, alias_v, max_norm=1.0)\n"
            "out.sync()\n"
            "jt.sync_all(True)\n"
        )
        proc = _run_cuda_oob_subprocess(code_alias_neg)
        assert proc.returncode != 0, "expected CUDA fallback alias path to reject negative index -1"
        combined_alias = proc.stdout + proc.stderr
        assert "out of bounds" in combined_alias.lower() or "illegal" in combined_alias.lower() or "trap" in combined_alias.lower() or "assert" in combined_alias.lower(), combined_alias

    def test_shared_storage_alias_and_pending_consumer_decline_eager_mutation(self, monkeypatch):
        w = jt.array(np.array([[3.0, 4.0], [0.5, 0.0]], dtype=np.float32))
        idx = jt.array(np.array([0], dtype=np.int64), dtype="int64")
        jt.sync([w, idx])
        pending_read = w + 1.0
        _ = jt.nn.embedding(idx, w, max_norm=1.0)
        np.testing.assert_allclose(pending_read.numpy(), [[4.0, 5.0], [1.5, 1.0]], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(w.numpy()[0]), 1.0, rtol=1e-4, atol=1e-4)

        orig_renorm = emb_mod._renorm_rows
        fallback_calls = []
        def _spy_renorm(*a, **kw):
            fallback_calls.append(True)
            return orig_renorm(*a, **kw)
        monkeypatch.setattr(emb_mod, "_renorm_rows", _spy_renorm)

        base = jt.array(np.array([[3.0, 4.0], [6.0, 8.0]], dtype=np.float32))
        base.sync()
        alias_v = base._storage_data_alias()
        alias_v.sync()
        with jt.no_grad():
            out = jt.nn.embedding(idx, alias_v, max_norm=1.0)
            assert not out.is_finished, "established storage alias must decline eager direct dispatch"
        assert len(fallback_calls) == 1, "expected _renorm_rows fallback to run for established storage alias"
        np.testing.assert_allclose(out.numpy(), [[0.6, 0.8]], rtol=1e-4, atol=1e-4)

    def test_repeated_max_norm_no_persistent_vram_growth(self):
        w = jt.randn(4096, 256, dtype="float32")
        idx = jt.array(np.random.default_rng(7).integers(0, 4096, size=(16, 64), dtype=np.int64), dtype="int64")
        jt.sync([w, idx])
        dev = w.device_id
        with jt.no_grad():
            out = None
            for _ in range(10):
                out = jt.nn.embedding(idx, w, max_norm=1.0)
            out = None
            gc.collect()
            jt.sync_all(True)
            gc.collect()
            mem0 = int(jt.core.device_memory_used(dev))
            for _ in range(100):
                out = jt.nn.embedding(idx, w, max_norm=1.0)
            out = None
            gc.collect()
            jt.sync_all(True)
            gc.collect()
            mem1 = int(jt.core.device_memory_used(dev))
        assert mem1 == mem0, f"unexpected persistent VRAM growth: {mem0} -> {mem1}"
