"""Real Ascend 910B tests for AscendC var/std, horizontal sibling reductions, and zero-copy split views."""
import ctypes
import numpy as np
import pytest
import jittor as jt
from jittor._runtime.dispatch import override_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers.capability import require_accelerator


_TOLS = {"float32": (1e-4, 1e-4), "float16": (1e-2, 1e-2), "bfloat16": (2.5e-2, 2.5e-2)}


@pytest.fixture(autouse=True)
def _require_acl_910b_reduce():
    require_accelerator("acl")
    with jt.flag_scope(use_cuda=1):
        from jittor.backends.acl.kernels._soc import soc_name
        soc = soc_name()
        if soc.startswith("Ascend310"):
            pytest.skip(f"Requires Ascend 910B/950 ACL backend (got {soc})")
        yield


def _fused_count():
    lib = ctypes.CDLL(jt.core.__file__)
    lib.jt_acl_ascendc_fused_count.restype = ctypes.c_int64
    return int(lib.jt_acl_ascendc_fused_count())


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape,dim,keepdim", [
    ((32, 128, 64), -1, False),      # batched-row burst DMA (width=64)
    ((16, 256), -1, True),           # batched-row burst DMA (width=256)
    ((12, 300), -1, False),          # unaligned width <= 4096
    ((8, 1024), -1, False),          # medium width <= 4096
    ((4, 8192), -1, False),          # wide 2-pass tiled (> 4096)
    ((16, 32), None, False),         # reduce-all (rows=1, width=512)
    ((16, 32), None, True),          # reduce-all keepdim
    ((12, 1), -1, False),            # width=1 edge case
])
@pytest.mark.parametrize("correction", [0, 1])
@pytest.mark.parametrize("is_std", [False, True])
def test_acl_ascendc_var_std_parity(dtype, shape, dim, keepdim, correction, is_std):
    rng = np.random.default_rng(1201)
    # Include a large mean shift (1000.0) in float32 to verify shifted-FP32 stability.
    shift = 1000.0 if dtype == "float32" else 0.0
    x_np = (rng.normal(0.0, 1.5, shape) + shift).astype(np.float32)
    rtol, atol = _TOLS[dtype]

    with jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array(x_np).cast(dtype)
        x.sync()
        x_q = x.float32().numpy()
        axis = None if dim is None else dim
        width = x_q.size if axis is None else x_q.shape[axis]
        if width - correction <= 0:
            ref = np.full(
                np.var(x_q, axis=axis, keepdims=keepdim).shape,
                np.nan,
                dtype=np.float32,
            )
        else:
            ref_var = np.var(x_q, axis=axis, ddof=correction, keepdims=keepdim).astype(np.float32)
            ref = np.sqrt(ref_var) if is_std else ref_var

        # Exercise the unified C++ fast var/std path (torch compat eager hook)
        fast_fn = getattr(jt.core, "_cuda_eager_var_std_fast", None)
        assert fast_fn is not None
        got_fast = fast_fn(x, dim, float(correction), bool(keepdim), bool(is_std))
        assert got_fast is not None
        got_fast.sync()
        got_np = got_fast.float32().numpy()
        assert got_np.shape == ref.shape
        np.testing.assert_array_equal(np.isnan(got_np), np.isnan(ref))
        fin = np.isfinite(ref)
        np.testing.assert_allclose(got_np[fin], ref[fin], rtol=rtol, atol=atol)

        # Exercise StdOpRunner / VarCorrectionOpRunner (VarStdACL path)
        from jittor.backends.acl.kernels.tensor import var_std_acl
        got_op = var_std_acl(x, dim, correction, keepdim, is_std)
        assert got_op is not None
        got_op.sync()
        got_op_np = got_op.float32().numpy()
        assert got_op_np.shape == ref.shape
        np.testing.assert_array_equal(np.isnan(got_op_np), np.isnan(ref))
        np.testing.assert_allclose(got_op_np[fin], ref[fin], rtol=rtol, atol=atol)


def test_acl_ascendc_var_std_autograd_and_nan():
    rng = np.random.default_rng(1202)
    x_np = rng.normal(0.0, 1.5, (8, 64)).astype(np.float32)
    with forbid_backend_fallbacks():
        from jittor.backends.acl.kernels.tensor import var_std_acl
        x = jt.array(x_np)
        y = var_std_acl(x, -1, 1, False, True)
        g = jt.grad(y.sum(), x)
        jt.sync([y, g])
        # Analytic gradient of std(dim=-1, ddof=1)
        mean = x_np.mean(axis=-1, keepdims=True)
        diff = x_np - mean
        std_ref = np.sqrt(np.sum(diff ** 2, axis=-1, keepdims=True) / 63.0)
        g_ref = diff / (63.0 * std_ref)
        np.testing.assert_allclose(g.numpy(), g_ref, rtol=1e-4, atol=1e-4)

    # NaN / Inf propagation
    bad_np = np.array([[1.0, np.nan, 2.0, 3.0], [1.0, np.inf, 2.0, 3.0]], dtype=np.float32)
    with jt.no_grad(), forbid_backend_fallbacks():
        bx = jt.array(bad_np).sync()
        out = jt.core._cuda_eager_var_std_fast(bx, -1, 1.0, False, True)
        assert out is not None
        assert np.all(np.isnan(out.numpy()))


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_acl_horizontal_sibling_reduction_fusion(dtype):
    rng = np.random.default_rng(1203)
    x_np = rng.normal(0.0, 1.0, (64, 512)).astype(np.float32)
    rtol, atol = _TOLS[dtype]

    with jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array(x_np).cast(dtype)
        x.sync()
        x_ref = x.float32().numpy()
        before = _fused_count()
        for _ in range(6):
            s = x.sum(-1)
            m = x.mean(-1)
            mx = x.max(-1)
            mn = x.min(-1)
            jt.sync([s, m, mx, mn])
        after = _fused_count()
        assert after - before >= 1, f"expected sibling reductions to fuse in AscendC, delta={after - before}"
        np.testing.assert_allclose(s.float32().numpy(), x_ref.sum(-1), rtol=rtol * 4, atol=atol * 4)
        np.testing.assert_allclose(m.float32().numpy(), x_ref.mean(-1), rtol=rtol * 2, atol=atol * 2)
        np.testing.assert_allclose(mx.float32().numpy(), x_ref.max(-1), rtol=rtol, atol=atol)
        np.testing.assert_allclose(mn.float32().numpy(), x_ref.min(-1), rtol=rtol, atol=atol)

        # Also verify prologue-fused sibling moments: sum(x) and sum(x*x)
        before2 = _fused_count()
        for _ in range(6):
            s1 = x.sum(-1)
            s2 = (x * x).sum(-1)
            jt.sync([s1, s2])
        after2 = _fused_count()
        assert after2 - before2 >= 1, f"expected moment sibling reductions to fuse, delta={after2 - before2}"
        np.testing.assert_allclose(s1.float32().numpy(), x_ref.sum(-1), rtol=rtol * 4, atol=atol * 4)
        np.testing.assert_allclose(s2.float32().numpy(), (x_ref * x_ref).sum(-1), rtol=rtol * 6, atol=atol * 6)


def test_acl_fast_zero_copy_unbind_chunk_split_and_override():
    rng = np.random.default_rng(1204)
    x_np = rng.normal(0.0, 1.0, (8, 16, 64)).astype(np.float32)

    with jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array(x_np).sync()
        fast_unbind = jt.core._make_fast_unbind(
            lambda a, dim=0: tuple(p.squeeze(dim) for p in jt.split(a, 1, dim)),
            type(x),
            jt.split,
        )
        fast_chunk = jt.core._make_fast_chunk(
            lambda a, chunks, dim=0: tuple(jt.chunk(a, chunks, dim)),
            type(x),
            None,
        )
        fast_split = jt.core._make_fast_split(
            lambda a, sz, dim=0: tuple(jt.split(a, sz, dim)),
            type(x),
            None,
        )

        ub = fast_unbind(x, 0)
        assert len(ub) == 8
        for i, p in enumerate(ub):
            np.testing.assert_allclose(p.numpy(), x_np[i])

        ch = fast_chunk(x, 4, -1)
        assert len(ch) == 4
        for i, p in enumerate(ch):
            np.testing.assert_allclose(p.numpy(), x_np[:, :, i * 16:(i + 1) * 16])

        sp = fast_split(x, [10, 22, 32], -1)
        assert len(sp) == 3
        np.testing.assert_allclose(sp[0].numpy(), x_np[:, :, :10])
        np.testing.assert_allclose(sp[1].numpy(), x_np[:, :, 10:32])
        np.testing.assert_allclose(sp[2].numpy(), x_np[:, :, 32:])

        # Verify override_kernel("tensor.getitem", "acl", ...) is still respected
        seen = []
        def custom_gi(a, sl, rx=None):
            seen.append(True)
            return None

        with override_kernel("tensor.getitem", "acl", custom_gi):
            ch_ov = fast_chunk(x, 4, 0)
            assert len(ch_ov) == 4
            assert len(seen) > 0, "override_kernel('tensor.getitem', 'acl', ...) must bypass fast view"
