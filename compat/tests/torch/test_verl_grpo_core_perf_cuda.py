"""Regression and semantic-parity tests for generic CUDA fast paths used by verl GRPO."""
from __future__ import annotations

import gc
import math
from collections import defaultdict

import numpy as np
import pytest
import jittor as jt
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for verl GRPO core perf tests"
)


def _cuda_f32(arr, *, requires_grad: bool = False):
    x = torch.tensor(np.asarray(arr, dtype=np.float32), device="cuda", dtype=torch.float32)
    return x.requires_grad_(True) if requires_grad else x


class TestScalarZeroDimViews:
    """Zero-op 0-D shared-storage views from fast_getitem."""

    def test_0d_view_metadata_offset_and_aliasing(self):
        with torch.no_grad():
            x = _cuda_f32([10.0, 20.0, 30.0, 40.0])
            jt.sync_all(True)
            v0 = x[0]
            v2 = x[2]
            vm1 = x[-1]
            assert v0.is_finished and v2.is_finished and vm1.is_finished
            assert tuple(v0.shape) == () and v0.ndim == 0 and v0.numel() == 1
            assert tuple(v2.stride()) == () and v2.is_contiguous()
            assert v0.storage_offset() == 0
            assert v2.storage_offset() == 2
            assert vm1.storage_offset() == 3
            assert v2.data_ptr() == x.data_ptr() + 2 * 4
            assert v0._base is x and v2._base is x
            assert math.isclose(v2.item(), 30.0, rel_tol=0, abs_tol=1e-6)
            assert math.isclose(vm1.item(), 40.0, rel_tol=0, abs_tol=1e-6)

            # Mutating base propagates to live 0-D view.
            x[2] = 99.5
            assert math.isclose(v2.item(), 99.5, rel_tol=0, abs_tol=1e-6)

            # Mutating 0-D view propagates back to base.
            v0.fill_(77.25)
            assert math.isclose(x[0].item(), 77.25, rel_tol=0, abs_tol=1e-6)
            v2.copy_(_cuda_f32(12.5))
            assert math.isclose(x[2].item(), 12.5, rel_tol=0, abs_tol=1e-6)

    def test_0d_view_outlives_base_tensor_no_uaf(self):
        with torch.no_grad():
            x = _cuda_f32([1.25, 2.5, 3.75, 5.0])
            jt.sync_all(True)
            v = x[2]
            del x
            gc.collect()
            assert math.isclose(v.item(), 3.75, rel_tol=0, abs_tol=1e-6)

    def test_0d_view_multidim_strided_and_oob(self):
        rng = np.random.default_rng(7)
        arr = rng.standard_normal((3, 4, 5)).astype(np.float32)
        with torch.no_grad():
            m = _cuda_f32(arr)
            jt.sync_all(True)
            v = m[1, 2, 3]
            assert tuple(v.shape) == () and v.storage_offset() == 1 * 20 + 2 * 5 + 3
            assert math.isclose(v.item(), float(arr[1, 2, 3]), abs_tol=1e-6)

            sub = m[:, ::2, 1:]
            vs = sub[2, 1, 2]
            assert tuple(vs.shape) == ()
            assert math.isclose(vs.item(), float(arr[2, 2, 3]), abs_tol=1e-6)

            with pytest.raises(IndexError):
                _ = m[3, 0, 0]
            with pytest.raises(IndexError):
                _ = m[-4, 0, 0]

    def test_0d_view_pending_reader_not_clobbered_by_setitem(self):
        with torch.no_grad():
            x = _cuda_f32([1.0, 2.0, 3.0, 4.0])
            jt.sync_all(True)
            v = x[1]
            # Create a lazy consumer of v before mutating x[1].
            z = torch.sin(v)
            x[1] = 99.0
            assert math.isclose(z.item(), math.sin(2.0), rel_tol=1e-5, abs_tol=1e-6)
            assert math.isclose(v.item(), 99.0, abs_tol=1e-6)

    def test_0d_view_autograd_preserved(self):
        x = _cuda_f32([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        v = x[2]
        y = v * 5.0
        g = torch.autograd.grad(y, (x,))[0]
        np.testing.assert_allclose(g.cpu().numpy(), [0.0, 0.0, 5.0, 0.0], atol=1e-6)

    def test_0d_view_scalar_dtype_promotion(self):
        with torch.no_grad():
            x32 = _cuda_f32([1.0, 2.0])
            x16 = torch.tensor([3.0, 4.0], device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            out = x32[0] + x16
            assert out.dtype == torch.float16
            np.testing.assert_allclose(out.float().cpu().numpy(), [4.0, 5.0], atol=1e-3)


class TestEagerStackOffsetViews:
    """Eager CUDA stack over physical offset views (2..32 inputs)."""

    @pytest.mark.parametrize("n", [2, 4, 8, 16, 32])
    def test_stack_0d_offset_views(self, n):
        rng = np.random.default_rng(11 + n)
        arr = rng.standard_normal(n).astype(np.float32)
        with torch.no_grad():
            x = _cuda_f32(arr)
            jt.sync_all(True)
            # Reversed / scrambled order exercises arbitrary storage_offset_bytes.
            perm = list(reversed(range(n)))
            views = [x[i] for i in perm]
            stacked = torch.stack(views)
            assert stacked.is_finished
            assert tuple(stacked.shape) == (n,)
            np.testing.assert_allclose(stacked.cpu().numpy(), arr[perm], atol=0.0)

    def test_stack_1d_offset_views_dims_and_aliasing(self):
        rng = np.random.default_rng(19)
        arr = rng.standard_normal((6, 5)).astype(np.float32)
        with torch.no_grad():
            x = _cuda_f32(arr)
            jt.sync_all(True)
            # Duplicate views and arbitrary dim=0/1/-1.
            vs = [x[5], x[2], x[2], x[0]]
            for dim in (0, 1, -1, -2):
                out = torch.stack(vs, dim=dim)
                assert out.is_finished
                ref = np.stack([arr[5], arr[2], arr[2], arr[0]], axis=dim)
                np.testing.assert_allclose(out.cpu().numpy(), ref, atol=0.0)

    def test_stack_autograd_and_errors(self):
        x = _cuda_f32([1.0, 2.0, 3.0], requires_grad=True)
        out = torch.stack([x[2], x[0]])
        g = torch.autograd.grad((out * _cuda_f32([7.0, 11.0])).sum(), (x,))[0]
        np.testing.assert_allclose(g.cpu().numpy(), [11.0, 0.0, 7.0], atol=1e-6)

        with torch.no_grad():
            a = _cuda_f32([1.0, 2.0])
            with pytest.raises(IndexError):
                torch.stack([a[0], a[1]], dim=2)


class TestEagerSumVarStdMean:
    """Eager CUDA FP32 last-dim sum, 1D/ND var/std, and torch.mean."""

    @pytest.mark.parametrize(
        "shape,keepdim",
        [
            ((32, 512), False),
            ((32, 512), True),
            ((1, 4), False),
            ((4,), False),
            ((4,), True),
            ((7, 13), False),
            ((3, 5, 4097), False),
            ((2, 8192), True),
        ],
    )
    def test_sum_lastdim_shapes_and_unaligned_offset_views(self, shape, keepdim):
        rng = np.random.default_rng(101 + len(shape) * 17 + shape[-1])
        arr = rng.standard_normal(shape).astype(np.float32)
        x = _cuda_f32(arr)
        jt.sync_all(True)
        out = x.sum(dim=-1, keepdim=keepdim)
        assert out.is_finished
        ref = arr.sum(axis=-1, keepdims=keepdim)
        assert tuple(out.shape) == ref.shape
        np.testing.assert_allclose(out.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)

        # Unaligned offset view along last dim (storage_offset_bytes = 4).
        if shape[-1] > 2:
            with torch.no_grad():
                v = x[..., 1:]
                out_v = v.sum(dim=-1, keepdim=keepdim)
                ref_v = arr[..., 1:].sum(axis=-1, keepdims=keepdim)
                np.testing.assert_allclose(out_v.cpu().numpy(), ref_v, rtol=1e-5, atol=1e-5)

    def test_sum_edges_nan_inf_dtypes_autograd(self):
        # NaN / Inf propagation.
        with torch.no_grad():
            x = _cuda_f32([[1.0, float("nan"), 2.0], [1.0, float("inf"), -1.0], [float("inf"), float("-inf"), 0.0]])
            jt.sync_all(True)
            s = x.sum(dim=-1).cpu().numpy()
            assert np.isnan(s[0]) and np.isposinf(s[1]) and np.isnan(s[2])

            # Integer sum promotes to int64.
            xi = torch.tensor([[1, 2, 3]], device="cuda", dtype=torch.int32)
            si = xi.sum(dim=-1)
            assert si.dtype == torch.int64 and si.item() == 6

            # Explicit dtype kwarg bypasses FP32 fast path.
            xd = _cuda_f32([[1.0, 2.0]]).sum(dim=-1, dtype=torch.float64)
            assert xd.dtype == torch.float64

            # Invalid dim raises IndexError.
            with pytest.raises(IndexError):
                _cuda_f32([1.0, 2.0]).sum(dim=3)

        # Autograd outside no_grad.
        xg = _cuda_f32([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        y = (xg.sum(dim=-1) * _cuda_f32([2.0, 3.0])).sum()
        g = torch.autograd.grad(y, (xg,))[0]
        np.testing.assert_allclose(g.cpu().numpy(), [[2, 2, 2], [3, 3, 3]], atol=1e-6)

    @pytest.mark.parametrize("shape", [(4,), (17,), (8, 32), (3, 5, 19)])
    @pytest.mark.parametrize("dim", [None, -1])
    @pytest.mark.parametrize("keepdim", [False, True])
    @pytest.mark.parametrize("correction", [0, 1, 2])
    def test_var_std_fast_parity(self, shape, dim, keepdim, correction):
        rng = np.random.default_rng(203)
        arr = (rng.standard_normal(shape) + 100.0).astype(np.float32)
        with torch.no_grad():
            x = _cuda_f32(arr)
            jt.sync_all(True)
            v = torch.var(x, dim=dim, keepdim=keepdim, correction=correction)
            s = torch.std(x, dim=dim, keepdim=keepdim, correction=correction)
            assert v.is_finished and s.is_finished
            axis = None if dim is None else -1
            ref_v = np.var(arr.astype(np.float64), axis=axis, ddof=correction, keepdims=keepdim).astype(np.float32)
            ref_s = np.sqrt(ref_v)
            assert tuple(v.shape) == ref_v.shape
            assert tuple(s.shape) == ref_s.shape
            np.testing.assert_allclose(v.cpu().numpy(), ref_v, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(s.cpu().numpy(), ref_s, rtol=1e-4, atol=1e-4)

    def test_var_std_and_mean_edge_cases(self):
        with torch.no_grad():
            # Unaligned offset view std/var/mean.
            arr = np.arange(1, 10, dtype=np.float32)
            x = _cuda_f32(arr)
            jt.sync_all(True)
            xv = x[1:6]  # offset=1 (4 bytes)
            assert math.isclose(torch.std(xv).item(), float(np.std(arr[1:6], ddof=1)), rel_tol=1e-5)
            assert math.isclose(torch.var(xv).item(), float(np.var(arr[1:6], ddof=1)), rel_tol=1e-5)

            # torch.mean hits eager path on fresh contiguous tensor.
            st = torch.stack([x[0], x[1], x[2], x[3]])
            m = torch.mean(st)
            assert m.is_finished
            assert math.isclose(m.item(), 2.5, abs_tol=1e-6)

            # width == 1, correction=1 -> NaN; correction=0 -> 0.0
            one = _cuda_f32([5.0])
            assert math.isnan(torch.std(one, correction=1).item())
            assert torch.std(one, correction=0).item() == 0.0

            # NaN / Inf inputs -> NaN
            nan_t = _cuda_f32([1.0, float("nan"), 3.0, 4.0])
            inf_t = _cuda_f32([1.0, float("inf"), 3.0, 4.0])
            assert math.isnan(torch.std(nan_t).item())
            assert math.isnan(torch.std(inf_t).item())

            # Specifying both unbiased and correction raises RuntimeError.
            with pytest.raises(RuntimeError):
                torch.std(x, unbiased=True, correction=1)

            # Non-contiguous strided view falls back cleanly.
            s2 = x[::2]
            assert math.isclose(torch.std(s2).item(), float(np.std(arr[::2], ddof=1)), rel_tol=1e-5)

        # Autograd on std/var/mean.
        xg = _cuda_f32([1.0, 2.0, 4.0, 9.0], requires_grad=True)
        for fn in (torch.mean, torch.var, torch.std):
            y = fn(xg)
            g = torch.autograd.grad(y, (xg,))[0]
            assert g.shape == xg.shape and torch.isfinite(g).all().item()


class TestEagerScalarBinaryAndTruediv:
    """Eager CUDA FP32 scalar binary ops and __truediv__/__rtruediv__."""

    def test_reflected_float_reciprocal_overflow(self):
        with torch.no_grad(), jt.flag_scope(use_cuda=1, cuda_kernel_math="strict",
                                             async_execution=0, lazy_execution=1):
            x = _cuda_f32([1e-40])
            x.sync()
            eager = 1e-40 / x
            assert eager.is_finished
            pending = _cuda_f32([1e-40, 0.0]).sum().reshape(1)
            assert not pending.is_finished
            lazy = 1e-40 / pending
            assert np.isposinf(eager.item())
            assert lazy.item() == eager.item()

    def test_scalar_binary_and_truediv_parity(self):
        rng = np.random.default_rng(307)
        a_np = rng.standard_normal((17,)).astype(np.float32)
        b_np = (rng.standard_normal((17,)) + 3.5).astype(np.float32)
        with torch.no_grad():
            a = _cuda_f32(a_np)
            b = _cuda_f32(b_np)
            jt.sync_all(True)

            # Tensor / Tensor
            q = a / b
            assert q.is_finished
            np.testing.assert_allclose(q.cpu().numpy(), a_np / b_np, rtol=1e-6, atol=1e-6)

            # 0-D / 0-D and 0-D scalar ops
            a0 = a[3]
            b0 = b[5]
            for got, ref in [
                (a0 + 1e-6, a_np[3] + np.float32(1e-6)),
                (1e-6 + a0, np.float32(1e-6) + a_np[3]),
                (a0 - 2.5, a_np[3] - np.float32(2.5)),
                (2.5 - a0, np.float32(2.5) - a_np[3]),
                (a0 * 3.25, a_np[3] * np.float32(3.25)),
                (3.25 * a0, np.float32(3.25) * a_np[3]),
                (a0 / 2.5, a_np[3] / np.float32(2.5)),
                (2.5 / b0, np.float32(2.5) / b_np[5]),
                ((a0 - b0) / (b0 + 1e-6), (a_np[3] - b_np[5]) / (b_np[5] + np.float32(1e-6))),
            ]:
                assert got.is_finished
                assert math.isclose(got.item(), float(ref), rel_tol=1e-6, abs_tol=1e-6)

            # Multi-element tensor*scalar keeps lazy fusibility (e.g. scaled masked softmax) while matching numerically;
            # 1-element (0-D and (1,)) tensors execute eagerly.
            v1 = _cuda_f32([7.0])
            v16 = _cuda_f32(np.arange(1, 17, dtype=np.float32))
            jt.sync_all(True)
            assert (v1 + 0.5).is_finished and (v1 / 3.0).is_finished and (3.0 / v1).is_finished
            assert not (v16 * 0.125).is_finished
            np.testing.assert_allclose((v16 / 3.0).cpu().numpy(), np.arange(1, 17, dtype=np.float32) / np.float32(3.0), rtol=1e-6)
            np.testing.assert_allclose((3.0 / v16).cpu().numpy(), np.float32(3.0) / np.arange(1, 17, dtype=np.float32), rtol=1e-6)

    def test_div_by_zero_nan_inf_and_dtype_promotion_guards(self):
        with torch.no_grad():
            z = _cuda_f32([1.0, -1.0, 0.0])
            zeros = _cuda_f32([0.0, 0.0, 0.0])
            jt.sync_all(True)

            # IEEE div-by-zero: Tensor / Tensor and Tensor / scalar and scalar / Tensor
            for got in (z / zeros, z / 0.0, z / 0):
                arr = got.cpu().numpy()
                assert np.isposinf(arr[0]) and np.isneginf(arr[1]) and np.isnan(arr[2])

            rdiv0 = (1.0 / _cuda_f32([0.0, -0.0, 2.0])).cpu().numpy()
            assert np.isposinf(rdiv0[0]) and np.isneginf(rdiv0[1]) and math.isclose(rdiv0[2], 0.5)

            # int / int must still promote to float32 (never hit FP32 eager path).
            ai = torch.tensor([3, 5], device="cuda", dtype=torch.int32)
            bi = torch.tensor([2, 2], device="cuda", dtype=torch.int32)
            qi = ai / bi
            assert qi.dtype == torch.float32
            np.testing.assert_allclose(qi.cpu().numpy(), [1.5, 2.5], atol=1e-6)

            # float64 stays float64.
            a64 = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float64)
            b64 = torch.tensor([3.0, 4.0], device="cuda", dtype=torch.float64)
            q64 = a64 / b64
            assert q64.dtype == torch.float64

            # float32 / float64 promotes to float64.
            q_mix = _cuda_f32([1.0, 2.0]) / b64
            assert q_mix.dtype == torch.float64

            # Non-finite scalar falls back safely.
            inf_add = (_cuda_f32([1.0, -1.0]) + float("inf")).cpu().numpy()
            assert np.isposinf(inf_add[0]) and np.isposinf(inf_add[1])

        # Autograd preserved outside no_grad.
        xa = _cuda_f32([2.0, 4.0], requires_grad=True)
        xb = _cuda_f32([1.0, 2.0], requires_grad=True)
        loss = (xa / xb + 3.0 / xa).sum()
        ga, gb = torch.autograd.grad(loss, (xa, xb))
        np.testing.assert_allclose(ga.cpu().numpy(), [1.0 - 3.0 / 4.0, 0.5 - 3.0 / 16.0], rtol=1e-5)
        np.testing.assert_allclose(gb.cpu().numpy(), [-2.0, -1.0], rtol=1e-5)


class TestEndToEndVerlGrpoPattern:
    """Exact verl compute_grpo_outcome_advantage algorithm & CUDA Graph safety."""

    @staticmethod
    def _grpo(token_level_rewards, response_mask, index, epsilon=1e-6):
        scores = token_level_rewards.sum(dim=-1)
        id2score = defaultdict(list)
        id2mean = {}
        id2std = {}
        with torch.no_grad():
            bsz = scores.shape[0]
            for i in range(bsz):
                id2score[index[i]].append(scores[i])
            for idx in id2score:
                if len(id2score[idx]) == 1:
                    id2mean[idx] = torch.tensor(0.0)
                    id2std[idx] = torch.tensor(1.0)
                else:
                    scores_tensor = torch.stack(id2score[idx])
                    id2mean[idx] = torch.mean(scores_tensor)
                    id2std[idx] = torch.std(scores_tensor)
            for i in range(bsz):
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            scores = scores.unsqueeze(-1) * response_mask
        return scores

    def test_grpo_numerical_parity_and_zero_fallback(self):
        rng = np.random.default_rng(41)
        r_np = rng.standard_normal((32, 512)).astype(np.float32)
        m_np = (rng.random((32, 512)) > 0.1).astype(np.float32)
        groups = np.arange(32) // 4

        # FP64 NumPy reference
        sc_ref = r_np.astype(np.float64).sum(axis=-1)
        out_sc = np.empty_like(sc_ref)
        for g in range(8):
            sl = sc_ref[g * 4 : (g + 1) * 4]
            out_sc[g * 4 : (g + 1) * 4] = (sl - sl.mean()) / (sl.std(ddof=1) + 1e-6)
        ref = (out_sc[:, None] * m_np.astype(np.float64)).astype(np.float32)

        fb0 = jt.core.backend_fallback_count()
        r = _cuda_f32(r_np)
        m = _cuda_f32(m_np)
        out = self._grpo(r, m, groups)
        jt.sync_all(True)
        assert jt.core.backend_fallback_count() == fb0
        max_err = float(np.max(np.abs(out.cpu().numpy() - ref)))
        assert max_err < 1e-5, f"GRPO max_err too high: {max_err}"

    def test_step_capture_safety(self):
        rng = np.random.default_rng(55)
        x = _cuda_f32(rng.standard_normal((8, 64)))
        y = _cuda_f32(rng.standard_normal((8, 64)) + 3.0)

        def fn(a, b):
            s = a.sum(dim=-1)
            st = torch.stack([s[0], s[1], s[2], s[3]])
            return (st - torch.mean(st)) / (torch.std(st) + 1e-6) + (b.sum(dim=-1)[:4] / 2.0)

        with torch.no_grad():
            captured = jt.capture_step(fn)
            try:
                for step_i in range(7):
                    if step_i >= 4:
                        x.copy_(_cuda_f32(rng.standard_normal((8, 64)) + float(step_i)))
                        y.copy_(_cuda_f32(rng.standard_normal((8, 64)) - float(step_i)))
                        jt.sync_all(True)
                    got = captured(x, y)
                    jt.sync_all(True)
                    ref = fn(x, y).cpu().numpy()
                    np.testing.assert_allclose(got.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)
                assert captured.stats.get("graph", 0) > 0, f"expected CUDA Graph replay, stats={captured.stats}"
            finally:
                captured.invalidate()

    def test_torch_mean_ignores_instance_shadowed_mean_attr(self):
        with torch.no_grad():
            x = torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float32)
            x.mean = lambda: "SHADOWED"
            got = torch.mean(x)
            assert isinstance(got, torch.Tensor), f"expected Tensor, got {got!r}"
            np.testing.assert_allclose(got.cpu().numpy(), np.float32(2.0), rtol=1e-6, atol=1e-6)

            xc = torch.tensor([2.0, 4.0, 6.0], device="cpu", dtype=torch.float32)
            xc.mean = lambda: "SHADOWED_CPU"
            got_c = torch.mean(xc)
            assert isinstance(got_c, torch.Tensor), f"expected Tensor, got {got_c!r}"
            np.testing.assert_allclose(got_c.cpu().numpy(), np.float32(4.0), rtol=1e-6, atol=1e-6)

    def test_eager_cuda_readable_var_guards_meta_and_implicit_cpu(self):
        with torch.no_grad():
            # Sanity: explicit CUDA tensor succeeds on all eager CUDA helpers
            ok = _cuda_f32(np.arange(12, dtype=np.float32).reshape(3, 4))
            ok_1d = _cuda_f32(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
            jt.sync_all(True)
            st_ok = torch.stack([ok_1d[0], ok_1d[1]])
            assert st_ok.is_cuda and st_ok.is_finished
            assert jt.core._cuda_eager_var_std_fast(ok_1d, None, 1.0, False, True) is not None
            assert jt.core._cuda_eager_sum_lastdim(ok, -1, False) is not None

            # Meta tensor must be rejected by all three eager CUDA helpers
            m = torch.empty((4, 8), device="meta", dtype=torch.float32)
            assert jt.core._cuda_eager_var_std_fast(m, None, 1.0, False, True) is None
            assert jt.core._cuda_eager_sum_lastdim(m, -1, False) is None
            st_m = torch.stack([m, m])
            assert st_m.device.type == "meta" and tuple(st_m.shape) == (2, 4, 8)

            # Implicit-placement Var materialized on CUDA must be rejected when use_cuda=0
            with jt.flag_scope(use_cuda=1):
                imp = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4)) + 1.0
                imp.sync(True)
                imp_1d = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)) + 1.0
                imp_1d.sync(True)
            with jt.flag_scope(use_cuda=0):
                assert jt.core._cuda_eager_var_std_fast(imp_1d, None, 1.0, False, True) is None
                assert jt.core._cuda_eager_sum_lastdim(imp, -1, False) is None
                st_cpu = torch.stack([imp_1d[0], imp_1d[1]])
                assert not st_cpu.is_finished, "implicit Var under use_cuda=0 must not hit eager CUDA stack_views"
                np.testing.assert_allclose(st_cpu.numpy(), np.array([2.0, 3.0], dtype=np.float32))

    def test_welford_var_std_constant_and_near_constant_and_correction_edges(self):
        """Astra #170 P1-1 & P1-3: constant/1e38 Welford exactness + fractional/NaN correction parity."""
        with torch.no_grad():
            # Constant non-pow2 and huge 1e38 inputs -> exact 0.0 (no FP32 drift or Inf overflow)
            for n, val in ((4097, 100000.1), (65535, 100000.1), (4, 1e38)):
                c = torch.full((n,), val, device="cuda", dtype=torch.float32)
                jt.sync_all(True)
                v = torch.var(c)
                s = torch.std(c)
                assert v.is_finished and s.is_finished
                assert v.item() == 0.0, f"const ({n}, {val}) var={v.item()}"
                assert s.item() == 0.0, f"const ({n}, {val}) std={s.item()}"

            # Near-constant large-offset non-pow2 tensor (cancels catastrophically in naive FP32 sum)
            arr = np.full((4097,), 100000.0, dtype=np.float32)
            arr[::2] = 100001.0
            nc = _cuda_f32(arr)
            jt.sync_all(True)
            v_nc = torch.var(nc)
            s_nc = torch.std(nc)
            assert v_nc.is_finished and s_nc.is_finished
            ref_v = float(np.var(arr.astype(np.float64), ddof=1))
            ref_s = float(np.sqrt(ref_v))
            assert math.isclose(v_nc.item(), ref_v, rel_tol=1e-5)
            assert math.isclose(s_nc.item(), ref_s, rel_tol=1e-5)

            # Unified PyTorch 2.11 CUDA FP32 denominator policy across eager, pending, and grad-enabled
            # for both dim=None and dim=-1 across FP32 / FP16 / BF16.
            x2 = _cuda_f32([1.0, 3.0])
            xc = _cuda_f32([1.0, 1.0])
            x1 = _cuda_f32([5.0])
            jt.sync_all(True)
            for dim in (None, -1):
                v_e = torch.var(x2, dim=dim, correction=1.9999999)
                s_e = torch.std(x2, dim=dim, correction=1.9999999)
                assert v_e.is_finished and s_e.is_finished
                assert v_e.shape == () and s_e.shape == ()
                assert v_e.item() == 16777216.0
                assert s_e.item() == 4096.0
                assert torch.var(xc, dim=dim, correction=1.9999999).item() == 0.0
                for edge_corr in (1.99999999, 2.0, 2.5, float("nan"), float("inf")):
                    v_edge = torch.var(x2, dim=dim, correction=edge_corr)
                    s_edge = torch.std(x2, dim=dim, correction=edge_corr)
                    vc_edge = torch.var(xc, dim=dim, correction=edge_corr)
                    v1_edge = torch.var(x1, dim=dim, correction=edge_corr)
                    assert v_edge.is_finished and s_edge.is_finished and vc_edge.is_finished and v1_edge.is_finished
                    assert math.isinf(v_edge.item()) and math.isinf(s_edge.item())
                    assert math.isnan(vc_edge.item()) and math.isnan(v1_edge.item())
                assert torch.var(x2, dim=dim, correction=float("-inf")).item() == 0.0
                assert torch.std(x2, dim=dim, correction=float("-inf")).item() == 0.0
                assert torch.var(x1, dim=dim, correction=0.0).item() == 0.0
                assert math.isnan(torch.var(x1, dim=dim, correction=1.0).item())
                assert torch.var(x1, dim=dim, correction=float("-inf")).item() == 0.0

                # Pending (unfinished) inputs must agree bit-for-bit with eager
                x2_p = x2 + 0.0
                xc_p = xc + 0.0
                assert torch.var(x2_p, dim=dim, correction=1.9999999).item() == 16777216.0
                assert torch.std(x2_p, dim=dim, correction=1.9999999).item() == 4096.0
                for edge_corr in (1.99999999, 2.0, 2.5, float("nan"), float("inf")):
                    assert math.isinf(torch.var(x2_p, dim=dim, correction=edge_corr).item())
                    assert math.isinf(torch.std(x2_p, dim=dim, correction=edge_corr).item())
                    assert math.isnan(torch.var(xc_p, dim=dim, correction=edge_corr).item())
                assert torch.var(x2_p, dim=dim, correction=float("-inf")).item() == 0.0

        # Autograd constant, explicit dim=-1 pending/grad parity, and correction parity
        for w in (4097, 65535):
            with torch.no_grad():
                c_fin = torch.full((1, w), 100000.1, device="cuda", dtype=torch.float32)
                jt.sync_all(True)
                v_fin = torch.var(c_fin, dim=-1)
                s_fin = torch.std(c_fin, dim=-1)
                assert v_fin.is_finished and s_fin.is_finished
                assert v_fin.item() == 0.0 and s_fin.item() == 0.0
                c_pend = c_fin + 0.0
                assert torch.var(c_pend, dim=-1).item() == 0.0
                assert torch.std(c_pend, dim=-1).item() == 0.0

            c_g = torch.full((1, w), 100000.1, device="cuda", dtype=torch.float32, requires_grad=True)
            for dim in (None, -1):
                v_g = torch.var(c_g, dim=dim)
                s_g = torch.std(c_g, dim=dim)
                assert v_g.item() == 0.0 and s_g.item() == 0.0
                gv = torch.autograd.grad(v_g.sum(), (c_g,))[0]
                gs = torch.autograd.grad(s_g.sum(), (c_g,))[0]
                assert torch.isfinite(gv).all().item() and gv.abs().max().item() == 0.0
                assert torch.isfinite(gs).all().item() and gs.abs().max().item() == 0.0

        c_big = torch.full((4,), 1e38, device="cuda", dtype=torch.float32, requires_grad=True)
        assert torch.var(c_big).item() == 0.0

        for dim in (None, -1):
            x2_g = _cuda_f32([1.0, 3.0], requires_grad=True)
            xc_g = _cuda_f32([1.0, 1.0], requires_grad=True)
            # Astra #199 P1: exact PT 2.11 CUDA forward + autograd.grad parity for fractional/near-width corrections
            v_g1 = torch.var(x2_g, dim=dim, correction=1.9999999)
            s_g1 = torch.std(x2_g, dim=dim, correction=1.9999999)
            assert v_g1.shape == () and s_g1.shape == ()
            assert v_g1.item() == 16777216.0 and s_g1.item() == 4096.0
            gv1 = torch.autograd.grad(v_g1, (x2_g,))[0].cpu().numpy()
            gs1 = torch.autograd.grad(s_g1, (x2_g,))[0].cpu().numpy()
            np.testing.assert_allclose(gv1, np.array([-20000000.0, 20000000.0], dtype=np.float32), rtol=1e-6)
            np.testing.assert_allclose(gs1, np.array([-2441.40625, 2441.40625], dtype=np.float32), rtol=1e-6)

            v_g2 = torch.var(x2_g, dim=dim, correction=1.99999999)
            s_g2 = torch.std(x2_g, dim=dim, correction=1.99999999)
            assert math.isinf(v_g2.item()) and math.isinf(s_g2.item())
            gv2 = torch.autograd.grad(v_g2, (x2_g,))[0].cpu().numpy()
            gs2 = torch.autograd.grad(s_g2, (x2_g,))[0].cpu().numpy()
            np.testing.assert_allclose(gv2, np.array([-200000000.0, 200000000.0], dtype=np.float32), rtol=1e-6)
            np.testing.assert_array_equal(gs2, np.array([0.0, 0.0], dtype=np.float32))

            vc_g2 = torch.var(xc_g, dim=dim, correction=1.99999999)
            sc_g2 = torch.std(xc_g, dim=dim, correction=1.99999999)
            assert math.isnan(vc_g2.item()) and math.isnan(sc_g2.item())
            gvc2 = torch.autograd.grad(vc_g2, (xc_g,))[0].cpu().numpy()
            gsc2 = torch.autograd.grad(sc_g2, (xc_g,))[0].cpu().numpy()
            np.testing.assert_array_equal(gvc2, np.array([0.0, 0.0], dtype=np.float32))
            assert np.isnan(gsc2).all()

            for edge_corr in (2.0, 2.5, float("nan"), float("inf")):
                assert math.isinf(torch.var(x2_g, dim=dim, correction=edge_corr).item())
                assert math.isinf(torch.std(x2_g, dim=dim, correction=edge_corr).item())
                assert math.isnan(torch.var(xc_g, dim=dim, correction=edge_corr).item())
            # corr=2.0 / 2.5 / +inf / NaN / -inf autograd parity (PT 2.11 dim=None vs dim=-1)
            gv_20 = torch.autograd.grad(torch.var(x2_g, dim=dim, correction=2.0), (x2_g,))[0].cpu().numpy()
            gv_25 = torch.autograd.grad(torch.var(x2_g, dim=dim, correction=2.5), (x2_g,))[0].cpu().numpy()
            gv_inf = torch.autograd.grad(torch.var(x2_g, dim=dim, correction=float("inf")), (x2_g,))[0].cpu().numpy()
            gs_20 = torch.autograd.grad(torch.std(x2_g, dim=dim, correction=2.0), (x2_g,))[0].cpu().numpy()
            gs_25 = torch.autograd.grad(torch.std(x2_g, dim=dim, correction=2.5), (x2_g,))[0].cpu().numpy()
            gs_inf = torch.autograd.grad(torch.std(x2_g, dim=dim, correction=float("inf")), (x2_g,))[0].cpu().numpy()
            assert np.isnan(gs_20).all()
            if dim is None:
                assert np.isposinf(gv_20).all()
                assert np.isposinf(gv_25).all()
                assert np.isposinf(gv_inf).all()
                assert np.isnan(gs_25).all()
                assert np.isnan(gs_inf).all()
                # Also verify non-unit dout for dim=None corr >= n
                gv_20_neg = torch.autograd.grad(
                    torch.var(x2_g, dim=None, correction=2.5), (x2_g,),
                    grad_outputs=torch.tensor(-2.0, device="cuda"),
                )[0].cpu().numpy()
                assert np.isneginf(gv_20_neg).all()
                gv_20_z = torch.autograd.grad(
                    torch.var(x2_g, dim=None, correction=2.5), (x2_g,),
                    grad_outputs=torch.tensor(0.0, device="cuda"),
                )[0].cpu().numpy()
                assert np.isnan(gv_20_z).all()
                # Astra #206 P1-1: dim=None corr >= n var backward preserves NaN at x == mean
                for vals_m, corr_m in (([1.0, 2.0, 3.0], 3.0), ([1.0, 2.0, 3.0], 3.5), ([1.0, 2.0, 2.0, 3.0], 4.0)):
                    xm_n = _cuda_f32(vals_m, requires_grad=True)
                    g_pos = torch.autograd.grad(torch.var(xm_n, dim=None, correction=corr_m), (xm_n,))[0].cpu().numpy()
                    assert np.isposinf(g_pos[0]) and np.isposinf(g_pos[-1]) and np.isnan(g_pos[1:-1]).all()
                    g_neg = torch.autograd.grad(
                        torch.var(xm_n, dim=None, correction=corr_m), (xm_n,),
                        grad_outputs=torch.tensor(-2.0, device="cuda"),
                    )[0].cpu().numpy()
                    assert np.isneginf(g_neg[0]) and np.isneginf(g_neg[-1]) and np.isnan(g_neg[1:-1]).all()
                    g_zero = torch.autograd.grad(
                        torch.var(xm_n, dim=None, correction=corr_m), (xm_n,),
                        grad_outputs=torch.tensor(0.0, device="cuda"),
                    )[0].cpu().numpy()
                    assert np.isnan(g_zero).all()
            else:
                assert np.isneginf(gv_20[0]) and np.isposinf(gv_20[1])
                np.testing.assert_allclose(gv_25, np.array([4.0, -4.0], dtype=np.float32), rtol=1e-6)
                np.testing.assert_array_equal(gv_inf, np.array([0.0, 0.0], dtype=np.float32))
                np.testing.assert_array_equal(gs_25, np.array([0.0, 0.0], dtype=np.float32))
                np.testing.assert_array_equal(gs_inf, np.array([0.0, 0.0], dtype=np.float32))
            gv_nan = torch.autograd.grad(torch.var(x2_g, dim=dim, correction=float("nan")), (x2_g,))[0].cpu().numpy()
            gs_nan = torch.autograd.grad(torch.std(x2_g, dim=dim, correction=float("nan")), (x2_g,))[0].cpu().numpy()
            assert np.isnan(gv_nan).all() and np.isnan(gs_nan).all()
            v_ninf = torch.var(x2_g, dim=dim, correction=float("-inf"))
            s_ninf = torch.std(x2_g, dim=dim, correction=float("-inf"))
            assert v_ninf.item() == 0.0 and s_ninf.item() == 0.0
            np.testing.assert_array_equal(
                torch.autograd.grad(v_ninf, (x2_g,))[0].cpu().numpy(), np.array([0.0, 0.0], dtype=np.float32)
            )
            np.testing.assert_array_equal(
                torch.autograd.grad(s_ninf, (x2_g,))[0].cpu().numpy(), np.array([0.0, 0.0], dtype=np.float32)
            )

        # 2D multi-row + non-unit grad_outputs + FP16/BF16 fractional correction + create_graph=True
        x2d = torch.tensor([[1.0, 3.0], [2.0, 2.0], [1.0, 5.0]], device="cuda", dtype=torch.float32, requires_grad=True)
        go = torch.tensor([2.0, 3.0, 0.0], device="cuda", dtype=torch.float32)
        gv2d = torch.autograd.grad(torch.var(x2d, dim=-1, correction=1.9999999), (x2d,), grad_outputs=go)[0].cpu().numpy()
        np.testing.assert_allclose(gv2d, np.array([[-4e7, 4e7], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32), rtol=1e-6)
        gs2d = torch.autograd.grad(torch.std(x2d, dim=-1, correction=1.9999999), (x2d,), grad_outputs=go)[0].cpu().numpy()
        np.testing.assert_allclose(gs2d, np.array([[-4882.8125, 4882.8125], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32), rtol=1e-6)
        gs2d_inf = torch.autograd.grad(torch.std(x2d, dim=-1, correction=1.99999999), (x2d,), grad_outputs=go)[0].cpu().numpy()
        np.testing.assert_array_equal(gs2d_inf[0], np.array([0.0, 0.0], dtype=np.float32))
        assert np.isnan(gs2d_inf[1]).all()
        np.testing.assert_array_equal(gs2d_inf[2], np.array([0.0, 0.0], dtype=np.float32))

        for dt, exp_std_g in ((torch.float16, 2442.0), (torch.bfloat16, 2448.0)):
            xh = torch.tensor([1.0, 3.0], device="cuda", dtype=dt, requires_grad=True)
            sh = torch.std(xh, dim=-1, correction=1.9999999)
            assert sh.item() == 4096.0
            gh = torch.autograd.grad(sh, (xh,))[0].float().cpu().numpy()
            np.testing.assert_allclose(gh, np.array([-exp_std_g, exp_std_g], dtype=np.float32), rtol=1e-4)

        # Higher-order create_graph=True on both var and std
        xh2 = _cuda_f32([1.0, 3.0, 7.0], requires_grad=True)
        w3 = _cuda_f32([1.0, 2.0, 3.0])
        g1_v = torch.autograd.grad(torch.var(xh2, dim=-1), (xh2,), create_graph=True)[0]
        g2_v = torch.autograd.grad((g1_v * w3).sum(), (xh2,))[0].cpu().numpy()
        np.testing.assert_allclose(g2_v, np.array([-1.0, 0.0, 1.0], dtype=np.float32), rtol=1e-5, atol=1e-5)
        g1_s = torch.autograd.grad(torch.std(xh2, dim=-1), (xh2,), create_graph=True)[0]
        g2_s = torch.autograd.grad((g1_s * w3).sum(), (xh2,))[0].cpu().numpy()
        np.testing.assert_allclose(
            g2_s,
            np.array([-0.023380488, 0.035070732, -0.011690244], dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )

        # Astra #202 P1-1: constant & mixed constant/nonconstant rows 2nd derivative under create_graph=True -> exact 0 (no NaN)
        for dim in (None, -1):
            for kd in (False, True):
                xc3 = _cuda_f32([2.0, 2.0, 2.0], requires_grad=True)
                gc3 = torch.autograd.grad(torch.std(xc3, dim=dim, keepdim=kd).sum(), (xc3,), create_graph=True)[0]
                hc3 = torch.autograd.grad((gc3 * w3).sum(), (xc3,))[0].cpu().numpy()
                np.testing.assert_array_equal(gc3.detach().cpu().numpy(), np.zeros(3, dtype=np.float32))
                np.testing.assert_array_equal(hc3, np.zeros(3, dtype=np.float32))
        for kd in (False, True):
            xm = torch.tensor([[2.0, 2.0, 2.0], [1.0, 3.0, 7.0]], device="cuda", dtype=torch.float32, requires_grad=True)
            wm = torch.arange(1, 7, device="cuda", dtype=torch.float32).reshape(2, 3)
            gm = torch.autograd.grad(torch.std(xm, dim=-1, keepdim=kd).sum(), (xm,), create_graph=True)[0]
            hm = torch.autograd.grad((gm * wm).sum(), (xm,))[0].cpu().numpy()
            np.testing.assert_array_equal(gm.detach().cpu().numpy()[0], np.zeros(3, dtype=np.float32))
            np.testing.assert_array_equal(hm[0], np.zeros(3, dtype=np.float32))
            np.testing.assert_allclose(
                hm[1],
                np.array([-0.023380488, 0.035070732, -0.011690244], dtype=np.float32),
                rtol=1e-5,
                atol=1e-5,
            )

        # Astra #206 P1-2: near-width fractional std create_graph=True HVP parity + zero hold_vars leak
        w2 = _cuda_f32([1.0, 2.0])
        for dim in (None, -1):
            xf1 = _cuda_f32([1.0, 3.0], requires_grad=True)
            gf1 = torch.autograd.grad(torch.std(xf1, dim=dim, correction=1.9999999), (xf1,), create_graph=True)[0]
            hf1 = torch.autograd.grad((gf1 * w2).sum(), (xf1,))[0].cpu().numpy()
            np.testing.assert_allclose(hf1, np.array([234.4884033203125, -234.4884033203125], dtype=np.float32), rtol=1e-5)

            xf2 = _cuda_f32([1.0, 3.0], requires_grad=True)
            gf2 = torch.autograd.grad(torch.std(xf2, dim=dim, correction=1.99999999), (xf2,), create_graph=True)[0]
            hf2 = torch.autograd.grad((gf2 * w2).sum(), (xf2,))[0].cpu().numpy()
            np.testing.assert_array_equal(gf2.detach().cpu().numpy(), np.array([0.0, 0.0], dtype=np.float32))
            np.testing.assert_array_equal(hf2, np.array([0.0, 0.0], dtype=np.float32))

        # Verify no reference cycle / hold_vars leak across repeated create_graph=True HVP calls
        jt.gc()
        jt.sync_all(True)
        base_hold = jt.core.number_of_hold_vars()
        for _ in range(16):
            xl = _cuda_f32([1.0, 3.0], requires_grad=True)
            gl = torch.autograd.grad(torch.std(xl, dim=-1, correction=1.9999999), (xl,), create_graph=True)[0]
            hl = torch.autograd.grad((gl * w2).sum(), (xl,))[0]
            _ = hl.item() if hl.numel() == 1 else hl.sum().item()
            del xl, gl, hl
        jt.gc()
        jt.sync_all(True)
        assert jt.core.number_of_hold_vars() <= base_hold, (
            f"hold_vars leaked: base={base_hold} after={jt.core.number_of_hold_vars()}"
        )

        # Astra #202 P1-3: FP16/BF16/FP32 std output overflow -> grad == [-0., 0.] (both create_graph=False/True)
        for dt, ov_vals in (
            (torch.float16, [-60000.0, 60000.0]),
            (torch.float32, [-3e38, 3e38]),
            (torch.bfloat16, [-3e38, 3e38]),
        ):
            for dim in (None, -1):
                for cg in (False, True):
                    xo = torch.tensor(ov_vals, device="cuda", dtype=dt, requires_grad=True)
                    so = torch.std(xo, dim=dim)
                    assert math.isinf(so.item())
                    go_ov = torch.autograd.grad(so, (xo,), create_graph=cg)[0].detach().float().cpu().numpy()
                    np.testing.assert_array_equal(go_ov, np.array([0.0, 0.0], dtype=np.float32))

    def test_typed_shifted_var_std_multi_width_and_extreme_fallback(self):
        """FP32/FP16/BF16 shifted 2-pass register/warp/block kernels + FP64 overflow fallback."""
        rng = np.random.default_rng(2026)
        with torch.no_grad():
            for dt, rtol, atol in (
                (torch.float32, 1e-5, 1e-5),
                (torch.float16, 2e-3, 2e-3),
                (torch.bfloat16, 2e-2, 2e-2),
            ):
                for shape in ((1, 1), (4, 2), (16, 17), (16, 64), (16, 128),
                              (32, 128, 256), (16, 512), (16, 1024), (16, 2048), (4, 4097)):
                    arr = rng.standard_normal(shape).astype(np.float32)
                    x = torch.tensor(arr, device="cuda", dtype=dt)
                    x.sync(True)
                    assert x.is_finished
                    x_q = x.float().cpu().numpy().astype(np.float64)
                    for corr in (0.0, 1.0, 0.5):
                        for take_sqrt, fn in ((False, torch.var), (True, torch.std)):
                            ye = fn(x, dim=-1, correction=corr)
                            assert ye.is_finished
                            ye_np = ye.float().cpu().numpy()
                            xp = torch.tensor(arr, device="cuda", dtype=dt) + 0.0
                            assert not xp.is_finished
                            yp = fn(xp, dim=-1, correction=corr)
                            assert not yp.is_finished
                            yp_np = yp.float().cpu().numpy()
                            if shape[-1] - corr > 0:
                                ref_e = np.var(x_q, axis=-1, ddof=corr)
                                if take_sqrt:
                                    ref_e = np.sqrt(ref_e)
                                np.testing.assert_allclose(ye_np, ref_e, rtol=rtol, atol=atol)
                                np.testing.assert_allclose(yp_np, ref_e, rtol=rtol, atol=atol)
                            else:
                                assert np.all(np.isnan(ye.float().cpu().numpy())) or np.all(np.isinf(ye.float().cpu().numpy()))

            # Extreme +-1e38 overflow, constant 1e38, near-constant 1e5, NaN/Inf across all 3 launch tiers
            for w in (4, 256, 1024, 4097):
                arr = np.full((16, w), 1e38, dtype=np.float32)
                arr[:, 1::2] = -1e38
                x = torch.tensor(arr, device="cuda", dtype=torch.float32)
                jt.sync_all(True)
                s = torch.std(x, dim=-1, correction=0)
                assert s.is_finished
                ref_s = float(np.std(arr[0].astype(np.float64), ddof=0))
                np.testing.assert_allclose(s.cpu().numpy(), np.full((16,), ref_s), rtol=1e-5, atol=0)

                xc = torch.full((16, w), 1e38, device="cuda", dtype=torch.float32)
                jt.sync_all(True)
                assert torch.var(xc, dim=-1).max().item() == 0.0
                assert torch.std(xc, dim=-1).max().item() == 0.0

                arr_nc = np.full((16, w), 100000.0, dtype=np.float32)
                arr_nc[:, ::2] = 100001.0
                xnc = torch.tensor(arr_nc, device="cuda", dtype=torch.float32)
                jt.sync_all(True)
                ref_v = float(np.var(arr_nc[0].astype(np.float64), ddof=1))
                np.testing.assert_allclose(torch.var(xnc, dim=-1).cpu().numpy(), np.full((16,), ref_v), rtol=1e-5)

                arr_sp = np.ones((16, w), dtype=np.float32)
                arr_sp[0, w // 2] = np.nan
                arr_sp[1, w // 2] = np.inf
                arr_sp[2, w // 2] = -np.inf
                xsp = torch.tensor(arr_sp, device="cuda", dtype=torch.float32)
                jt.sync_all(True)
                vsp = torch.var(xsp, dim=-1).cpu().numpy()
                assert np.all(np.isnan(vsp[:3])) and np.all(vsp[3:] == 0.0)

    def test_fp16_bf16_std_no_pre_sqrt_overflow_underflow(self):
        """Astra #189 P1-1: apply _std_sqrt in FP64 before casting to FP16/BF16."""
        # FP16 [-500, 500] has var=500000 (overflows FP16 65504) but std=707.0 (fits FP16).
        # FP16 [0, 0.0001] has var=5e-9 (underflows FP16 subnormal) but std=7.075e-5 (fits FP16).
        for dim in (None, -1):
            for keepdim in (False, True):
                x_hi = torch.tensor([-500.0, 500.0], device="cuda", dtype=torch.float16, requires_grad=True)
                s_hi = torch.std(x_hi, dim=dim, keepdim=keepdim)
                assert s_hi.dtype == torch.float16
                assert s_hi.shape == ((1,) if keepdim else ())
                assert math.isclose(s_hi.item(), 707.0, rel_tol=1e-3)
                g_hi = torch.autograd.grad(s_hi.sum(), (x_hi,))[0].float().cpu().numpy()
                np.testing.assert_allclose(g_hi, np.array([-0.70703125, 0.70703125], dtype=np.float32), rtol=1e-3, atol=1e-3)

                x_lo = torch.tensor([0.0, 0.0001], device="cuda", dtype=torch.float16, requires_grad=True)
                s_lo = torch.std(x_lo, dim=dim, keepdim=keepdim)
                assert s_lo.dtype == torch.float16
                assert math.isclose(s_lo.item(), 7.075071334838867e-5, rel_tol=1e-2)
                g_lo = torch.autograd.grad(s_lo.sum(), (x_lo,))[0].float().cpu().numpy()
                np.testing.assert_allclose(g_lo, np.array([-0.70703125, 0.70703125], dtype=np.float32), rtol=1e-3, atol=1e-3)

                x_eq = torch.tensor([3.5, 3.5], device="cuda", dtype=torch.float16, requires_grad=True)
                s_eq = torch.std(x_eq, dim=dim, keepdim=keepdim)
                assert s_eq.item() == 0.0
                g_eq = torch.autograd.grad(s_eq.sum(), (x_eq,))[0].float().cpu().numpy()
                np.testing.assert_array_equal(g_eq, np.array([0.0, 0.0], dtype=np.float32))

                # FP16 correction=1.9999999: var overflows to inf, std stays 4096.0 (matches PT 2.11 CUDA)
                x2_h = torch.tensor([1.0, 3.0], device="cuda", dtype=torch.float16)
                assert math.isinf(torch.var(x2_h, dim=dim, keepdim=keepdim, correction=1.9999999).item())
                assert torch.std(x2_h, dim=dim, keepdim=keepdim, correction=1.9999999).item() == 4096.0
                x2_b = torch.tensor([1.0, 3.0], device="cuda", dtype=torch.bfloat16)
                assert torch.var(x2_b, dim=dim, keepdim=keepdim, correction=1.9999999).item() == 16777216.0
                assert torch.std(x2_b, dim=dim, keepdim=keepdim, correction=1.9999999).item() == 4096.0

    def test_wide_row_sum_rows_ge_8_bounded_accuracy(self):
        """Astra #170 P1-2: rows >= 8 with width > 65536 must NOT hit unbounded single-block FP32 sum."""
        with torch.no_grad():
            for width in (4194304, 4194305):
                x = torch.full((8, width), 0.1, device="cuda", dtype=torch.float32)
                jt.sync_all(True)
                assert jt.core._cuda_eager_sum_lastdim(x, -1, False) is None
                got = x.sum(dim=-1).cpu().numpy()
                ref = np.full((8,), float(np.float32(0.1)) * width, dtype=np.float64)
                rel_err = np.max(np.abs(got.astype(np.float64) - ref) / ref)
                assert rel_err < 1e-5, f"width={width} rel_err={rel_err} got={got[0]} ref={ref[0]}"

    def test_1elem_scalar_eager_ieee_edge_cases(self):
        """Astra #170 P2-3: 0-D / 1-element FP32 scalar eager kernel IEEE edge cases."""
        with torch.no_grad():
            p0 = _cuda_f32([0.0])
            n0 = _cuda_f32([-0.0])
            p1 = _cuda_f32([1.0])
            n1 = _cuda_f32([-1.0])
            sub = _cuda_f32([1e-40])
            jt.sync_all(True)

            # Assert 1-element eager path actually fired (.is_finished == True)
            q_pos_inf = p1 / 0.0
            q_neg_inf = n1 / 0.0
            q_nan = p0 / 0.0
            r_pos_inf = 1.0 / p0
            r_neg_inf = 1.0 / n0
            r_neg_inf2 = -1.0 / p0
            r_pos_inf2 = -1.0 / n0
            neg_zero_add = n0 + (-0.0)
            sub_mul = sub * 2.0
            sub_div = sub / 2.0
            for t in (q_pos_inf, q_neg_inf, q_nan, r_pos_inf, r_neg_inf,
                      r_neg_inf2, r_pos_inf2, neg_zero_add, sub_mul, sub_div):
                assert t.is_finished, f"expected 1-elem eager execution for {t}"

            assert np.isposinf(q_pos_inf.item())
            assert np.isneginf(q_neg_inf.item())
            assert np.isnan(q_nan.item())
            assert np.isposinf(r_pos_inf.item())
            assert np.isneginf(r_neg_inf.item())
            assert np.isneginf(r_neg_inf2.item())
            assert np.isposinf(r_pos_inf2.item())
            assert np.signbit(neg_zero_add.cpu().numpy()[0])
            assert math.isclose(sub_mul.item(), float(np.float32(1e-40) * np.float32(2.0)), rel_tol=1e-5)
            assert math.isclose(sub_div.item(), float(np.float32(1e-40) / np.float32(2.0)), rel_tol=1e-5)

            # Also verify 0-D views from a 1D tensor hit eager 1-element kernel
            v = _cuda_f32([0.0, -0.0, 1.0, -1.0])
            jt.sync_all(True)
            d0 = 1.0 / v[1]
            d1 = v[3] / 0.0
            assert d0.is_finished and d1.is_finished
            assert np.isneginf(d0.item()) and np.isneginf(d1.item())
