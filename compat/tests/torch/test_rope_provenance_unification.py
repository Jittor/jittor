"""Unified C++ NeoX RoPE provenance validation & stamping CI guard tests.

Verifies the single C++ source of truth shared across CUDA, ROCm, ACL, and
Python compatibility/native concat paths:
1. All rotate_half producers (CUDA eager_rotate_half, ACL fast_cat_acl, Python
   torch.cat, native jt.concat) emit the 4-field `_jt_rotate_half_stamp`.
2. Direct C++ bindings `_try_tag_rotate_half`, `_try_tag_rope_sin_mul`, and
   `_try_neox_rope_operands` validate live graph provenance, reject mismatched or
   unrelated tensors, and preserve exact reference counts.
3. NeoX RoPE fused execution hits cleanly for `head_dim=64` and `head_dim=128`,
   both operand orders `(x*cos)+(rot*sin)` and `(rot*sin)+(x*cos)` and
   `(sin*rot)+(cos*x)`, with tight numerical parity against PyTorch formulas.
4. Mutation and mismatch rejection: corrupting any field of the 4-field or 8-field
   stamp (including rotation version index 7), attaching synthetic `_jt_rotate_half_src` or
   unstamped `_jt_rope_sin`, wrong-stride same-ptr sin alias, and custom
   `tensor.concat` kernel overrides are all rejected cleanly.
5. Gradient preservation: `requires_grad=True` training preserves exact
   analytical gradients, and a `no_grad`-created `rotate_half` refuses to fuse
   under `enable_grad`.
6. Interleaved RoPE (`len(_jt_rope_sin) > 2`) is untouched by NeoX operand
   recovery.
"""

import gc
import sys
import unittest

import numpy as np
import jittor as jt
import torch
from jittor._runtime.dispatch import override_kernel
from jittor.compat.torch.installers.tensor import method_api


def _is_cuda_backend():
    return (
        torch.cuda.is_available()
        and not getattr(jt.compiler, "has_acl", False)
        and not getattr(jt.compiler, "has_rocm", False)
    )


def _is_acl_backend():
    return bool(getattr(jt.compiler, "has_acl", False)) and bool(jt.flags.use_cuda)


def _is_rocm_backend():
    return bool(getattr(jt.compiler, "has_rocm", False)) and bool(jt.flags.use_cuda)


def _is_accel_backend():
    return _is_cuda_backend() or _is_acl_backend() or _is_rocm_backend()


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _numpy_neox_rope(x_np, cos_np, sin_np):
    half = x_np.shape[-1] // 2
    rh = np.concatenate((-x_np[..., half:], x_np[..., :half]), axis=-1)
    return x_np * cos_np + rh * sin_np


class TestRoPEProvenanceUnification(unittest.TestCase):
    def tearDown(self):
        gc.collect()
        jt.gc()

    def test_rotate_half_emits_4field_stamp_and_native_concat_parity(self):
        dev = "cuda" if _is_accel_backend() else "cpu"
        with torch.no_grad():
            x = torch.randn(2, 4, 16, 64, device=dev, dtype=torch.float32) * 0.25
            jt.sync_all(True)

            rh = _rotate_half(x)
            self.assertIsNotNone(getattr(rh, "_jt_rotate_half_src", None))
            stamp = getattr(rh, "_jt_rotate_half_stamp", None)
            self.assertIsInstance(stamp, tuple)
            self.assertEqual(len(stamp), 4)
            self.assertEqual(stamp[0], rh.var_ptr)
            self.assertEqual(stamp[1], rh._autograd_version())
            self.assertEqual(stamp[2], rh._jt_rotate_half_src.var_ptr)
            self.assertEqual(stamp[3], rh._jt_rotate_half_src._autograd_version())

            # Native jt.concat also emits the exact 4-field stamp
            half = x.shape[-1] // 2
            rh_native = jt.concat((-x[..., half:], x[..., :half]), dim=-1)
            self.assertIsNotNone(getattr(rh_native, "_jt_rotate_half_src", None))
            nstamp = getattr(rh_native, "_jt_rotate_half_stamp", None)
            self.assertIsInstance(nstamp, tuple)
            self.assertEqual(len(nstamp), 4)
            self.assertEqual(nstamp[0], rh_native.var_ptr)
            self.assertEqual(nstamp[2], rh_native._jt_rotate_half_src.var_ptr)

    def test_direct_cpp_bindings_validate_and_reject_mismatched_or_unrelated_inputs(self):
        dev = "cuda" if _is_accel_backend() else "cpu"
        with torch.no_grad():
            x = torch.randn(2, 4, 8, 64, device=dev, dtype=torch.float32) * 0.25
            other = torch.randn(2, 4, 8, 64, device=dev, dtype=torch.float32) * 0.25
            cos = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32) * 0.25
            sin = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32) * 0.25
            jt.sync_all(True)

            # 1) _try_tag_rotate_half rejects non-Vars, wrong dim, unrelated concat, and arbitrary jt.code
            self.assertFalse(jt.core._try_tag_rotate_half("bad", x, other, -1))
            half = x.shape[-1] // 2
            neg_half, pos_half = -x[..., half:], x[..., :half]
            unrelated_cat = torch.cat((other[..., half:], other[..., :half]), dim=-1)
            self.assertFalse(jt.core._try_tag_rotate_half(unrelated_cat, neg_half, pos_half, -1))
            self.assertFalse(hasattr(unrelated_cat, "_jt_rotate_half_stamp"))

            unrelated_add = x + other
            self.assertFalse(jt.core._try_tag_rotate_half(unrelated_add, neg_half, pos_half, -1))
            self.assertFalse(jt.core._try_tag_rotate_half(unrelated_cat, neg_half, pos_half, 1))

            # 2) _try_tag_rope_sin_mul rejects unrelated multiply result even if operands are tagged
            rh = _rotate_half(x)
            unrelated_mul = other * sin
            self.assertFalse(jt.core._try_tag_rope_sin_mul(rh, sin, unrelated_mul))
            self.assertFalse(hasattr(unrelated_mul, "_jt_rope_sin"))

            # 3) _try_neox_rope_operands recovers (src, cos, sin) for genuine pending terms
            sin_term = rh * sin
            cos_term = x * cos
            self.assertIsInstance(getattr(sin_term, "_jt_rope_sin_stamp", None), tuple)
            self.assertEqual(len(sin_term._jt_rope_sin_stamp), 8)
            ops = jt.core._try_neox_rope_operands(cos_term, sin_term)
            self.assertIsNotNone(ops)
            self.assertEqual(len(ops), 3)
            self.assertEqual(ops[0].var_ptr, x.var_ptr)
            self.assertEqual(ops[2].var_ptr, sin.var_ptr)

            # 4) Rejects unstamped _jt_rope_sin
            unstamped_mul = rh * sin
            if hasattr(unstamped_mul, "_jt_rope_sin_stamp"):
                delattr(unstamped_mul, "_jt_rope_sin_stamp")
            self.assertIsNone(jt.core._try_neox_rope_operands(cos_term, unstamped_mul))

            # 5) Rejects corruption of EVERY single index 0..7 of _jt_rope_sin_stamp
            orig_st = sin_term._jt_rope_sin_stamp
            for idx in range(8):
                bad_st = orig_st[:idx] + (orig_st[idx] + 1,) + orig_st[idx + 1:]
                sin_term._jt_rope_sin_stamp = bad_st
                self.assertIsNone(
                    jt.core._try_neox_rope_operands(cos_term, sin_term),
                    f"Corrupted _jt_rope_sin_stamp[{idx}] was not rejected",
                )
            sin_term._jt_rope_sin_stamp = orig_st
            self.assertIsNotNone(jt.core._try_neox_rope_operands(cos_term, sin_term))

            # 6) Leaves interleaved RoPE (>2-tuple tag) untouched (returns None)
            sin_term._jt_rope_sin = (x, sin, cos)
            self.assertIsNone(jt.core._try_neox_rope_operands(cos_term, sin_term))

            # 7) Rejects corrupted 4-field _jt_rotate_half_stamp during mul tagging
            rh2 = _rotate_half(x)
            st4 = rh2._jt_rotate_half_stamp
            rh2._jt_rotate_half_stamp = st4[:3] + (st4[3] + 1,)
            mul_bad_rh = rh2 * sin
            self.assertFalse(hasattr(mul_bad_rh, "_jt_rope_sin"))

            # 8) Rejects wrong-stride same-pointer sin alias
            sin_full = torch.randn(2, 4, 8, 64, device=dev, dtype=torch.float32) * 0.25
            jt.sync_all(True)
            rh3 = _rotate_half(x)
            s_bad_stride = sin_full.as_strided((2, 4, 8, 64), (4 * 8 * 64, 8 * 64, 1, 8))
            bad_alias_mul = rh3 * s_bad_stride
            self.assertIsNone(
                method_api._try_fused_neox_rope_add(x * cos, x, sin_full, sin_term=bad_alias_mul)
            )

    def test_neox_rope_fused_hit_parity_hd64_hd128_and_reversed_orders(self):
        if not _is_accel_backend():
            self.skipTest("fused NeoX RoPE kernel hit test requires CUDA, ROCm, or ACL backend")

        dtypes = (torch.float16, torch.bfloat16, torch.float32)
        for head_dim in (64, 128):
            for dt in dtypes:
                tol = 3e-2 if dt in (torch.float16, torch.bfloat16) else 1e-4
                with torch.no_grad():
                    x = torch.randn(2, 4, 16, head_dim, device="cuda", dtype=dt) * 0.25
                    cos = torch.randn(1, 1, 16, head_dim, device="cuda", dtype=dt) * 0.25
                    sin = torch.randn(1, 1, 16, head_dim, device="cuda", dtype=dt) * 0.25
                    jt.sync_all(True)
                    ref = _numpy_neox_rope(
                        x.float().cpu().numpy(),
                        cos.float().cpu().numpy(),
                        sin.float().cpu().numpy(),
                    )

                    # Normal order, reversed add order, and reversed mul orders
                    variants = (
                        (x * cos) + (_rotate_half(x) * sin),
                        (_rotate_half(x) * sin) + (x * cos),
                        (cos * x) + (sin * _rotate_half(x)),
                        (sin * _rotate_half(x)) + (cos * x),
                    )
                    for idx, out in enumerate(variants):
                        if _is_acl_backend():
                            # ACL eager RoPE materializes directly in C++
                            self.assertTrue(
                                out.is_finished,
                                f"ACL eager RoPE missed for hd={head_dim}, dt={dt}, variant={idx}",
                            )
                        else:
                            # CUDA fused NeoX RoPE either executes via direct eager CUDA RoPE
                            # (is_finished == True) or lowers to a single fused CodeOp.
                            self.assertTrue(
                                out.is_finished or out._producer_name() == "code",
                                f"CUDA fused RoPE missed for hd={head_dim}, dt={dt}, variant={idx} "
                                f"(finished={out.is_finished}, producer={out._producer_name()!r})",
                            )
                        jt.sync_all(True)
                        diff = float(np.max(np.abs(out.float().cpu().numpy() - ref)))
                        self.assertLessEqual(
                            diff,
                            tol,
                            f"RoPE numeric mismatch hd={head_dim}, dt={dt}, variant={idx}: diff={diff}",
                        )

    def test_custom_concat_override_blocks_tagging_and_fusion(self):
        dev = "cuda" if _is_accel_backend() else "cpu"
        backend = ("acl" if _is_acl_backend() else ("rocm" if _is_rocm_backend() else ("cuda" if _is_cuda_backend() else "cpu")))
        with torch.no_grad():
            x = torch.randn(1, 2, 8, 64, device=dev, dtype=torch.float32) * 0.25
            cos = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32) * 0.25
            sin = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32) * 0.25
            jt.sync_all(True)

            def _offset_concat(xs, dim=0):
                if _is_acl_backend():
                    base = jt.core.ops.mapped_concat(list(xs), dim)
                else:
                    from jittor.ops.concatenation import _concat_bounded
                    base = _concat_bounded(list(xs), dim, xs[0].dtype)
                return base + 1.5

            with override_kernel("tensor.concat", backend, _offset_concat):
                rh = _rotate_half(x)
                self.assertFalse(hasattr(rh, "_jt_rotate_half_src"))
                self.assertFalse(hasattr(rh, "_jt_rotate_half_stamp"))
                y = (x * cos) + (rh * sin)
                jt.sync_all(True)
                x_np = x.cpu().numpy()
                c_np = cos.cpu().numpy()
                s_np = sin.cpu().numpy()
                half = x_np.shape[-1] // 2
                rh_ref = np.concatenate((-x_np[..., half:], x_np[..., :half]), axis=-1) + 1.5
                ref = x_np * c_np + rh_ref * s_np
                diff = float(np.max(np.abs(y.cpu().numpy() - ref)))
                self.assertLessEqual(diff, 1e-4)

    def test_gradient_preservation_and_no_grad_rotate_half_isolation(self):
        dev = "cuda" if _is_accel_backend() else "cpu"
        # 1) Standard training mode: exact analytical gradients wrt x, cos, sin
        x = torch.randn(2, 4, 8, 64, device=dev, dtype=torch.float32, requires_grad=True)
        cos = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32, requires_grad=True)
        sin = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32, requires_grad=True)
        w = torch.randn(2, 4, 8, 64, device=dev, dtype=torch.float32)
        jt.sync_all(True)

        y = (x * cos) + (_rotate_half(x) * sin)
        loss = (y * w).sum()
        gx, gcos, gsin = torch.autograd.grad(loss, (x, cos, sin))
        jt.sync_all(True)

        w_np = w.cpu().numpy()
        x_np = x.detach().cpu().numpy()
        c_np = cos.detach().cpu().numpy()
        s_np = sin.detach().cpu().numpy()
        half = x_np.shape[-1] // 2
        rh_x = np.concatenate((-x_np[..., half:], x_np[..., :half]), axis=-1)
        # Adjoint of rotate_half(x) = (-x2, x1) is (g2, -g1)
        ws = w_np * s_np
        adj_rh_ws = np.concatenate((ws[..., half:], -ws[..., :half]), axis=-1)
        ref_gx = w_np * c_np + adj_rh_ws
        ref_gcos = (w_np * x_np).sum(axis=(0, 1), keepdims=True)
        ref_gsin = (w_np * rh_x).sum(axis=(0, 1), keepdims=True)

        self.assertLessEqual(float(np.max(np.abs(gx.cpu().numpy() - ref_gx))), 1e-3)
        self.assertLessEqual(float(np.max(np.abs(gcos.cpu().numpy() - ref_gcos))), 1e-3)
        self.assertLessEqual(float(np.max(np.abs(gsin.cpu().numpy() - ref_gsin))), 1e-3)

        # 2) rotate_half built inside torch.no_grad() MUST NOT fuse under enable_grad
        x2 = torch.randn(2, 4, 8, 64, device=dev, dtype=torch.float32, requires_grad=True)
        cos2 = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32)
        sin2 = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32)
        jt.sync_all(True)
        with torch.no_grad():
            rh_ng = _rotate_half(x2)
        sin_term_ng = rh_ng * sin2
        self.assertFalse(hasattr(sin_term_ng, "_jt_rope_sin"))
        y2 = (x2 * cos2) + sin_term_ng
        gx2 = torch.autograd.grad((y2 * w).sum(), (x2,))[0]
        jt.sync_all(True)
        # Only the x2 * cos2 branch contributes to gx2 because rh_ng had no grad
        ref_gx2 = w.cpu().numpy() * cos2.cpu().numpy()
        self.assertLessEqual(float(np.max(np.abs(gx2.cpu().numpy() - ref_gx2))), 1e-4)

    def test_refcount_stability_across_repeated_provenance_checks(self):
        dev = "cuda" if _is_accel_backend() else "cpu"
        with torch.no_grad():
            x = torch.randn(1, 2, 8, 64, device=dev, dtype=torch.float32) * 0.25
            cos = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32) * 0.25
            sin = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32) * 0.25
            jt.sync_all(True)
            rh = _rotate_half(x)
            sin_term = rh * sin
            cos_term = x * cos

            # Warm once, then verify zero net refcount drift over 200 iterations
            res0 = jt.core._try_neox_rope_operands(cos_term, sin_term)
            self.assertIsNotNone(res0)
            del res0
            gc.collect()
            rc_before = (
                sys.getrefcount(x),
                sys.getrefcount(cos_term),
                sys.getrefcount(sin_term),
                sys.getrefcount(sin),
            )
            for _ in range(200):
                res = jt.core._try_neox_rope_operands(cos_term, sin_term)
                self.assertIsNotNone(res)
                del res
            gc.collect()
            rc_after = (
                sys.getrefcount(x),
                sys.getrefcount(cos_term),
                sys.getrefcount(sin_term),
                sys.getrefcount(sin),
            )
            self.assertEqual(rc_after, rc_before)

    def test_neox_rope_kernel_override_honored_with_strided_concat_inputs(self):
        if not _is_accel_backend():
            self.skipTest("nn.neox_rope.inference override test requires CUDA, ROCm, or ACL backend")
        backend = "acl" if _is_acl_backend() else ("rocm" if _is_rocm_backend() else "cuda")
        with torch.no_grad():
            x = torch.randn(2, 4, 8, 64, device="cuda", dtype=torch.float32) * 0.25
            cos = torch.randn(1, 1, 8, 64, device="cuda", dtype=torch.float32) * 0.25
            sin = torch.randn(1, 1, 8, 64, device="cuda", dtype=torch.float32) * 0.25
            jt.sync_all(True)

            called = {"count": 0}

            def _custom_rope(src, c, s):
                called["count"] += 1
                return src * 0.0 + 3.25

            with override_kernel("nn.neox_rope.inference", backend, _custom_rope):
                rh = _rotate_half(x)
                self.assertIsNotNone(getattr(rh, "_jt_rotate_half_src", None))
                stamp = getattr(rh, "_jt_rotate_half_stamp", None)
                self.assertIsInstance(stamp, tuple)
                self.assertEqual(len(stamp), 4)
                out = (x * cos) + (rh * sin)
                jt.sync_all(True)
                self.assertEqual(called["count"], 1)
                np.testing.assert_allclose(
                    out.cpu().numpy(),
                    np.full(tuple(x.shape), 3.25, dtype=np.float32),
                    atol=1e-5,
                )


    def test_rejects_reversed_overlapping_setitem_and_arbitrary_ternary_mask(self):
        with torch.no_grad(), jt.flag_scope(use_cuda=0):
            x = torch.randn(1, 2, 4, 16, device="cpu", dtype=torch.float32) * 0.25
            half = x.shape[-1] // 2
            strided_base = torch.tensor([0, half, 99, 100], dtype=torch.int32, device="cpu")
            jt.sync_all(True)
            b0_strided = strided_base[::2]
            self.assertTrue(b0_strided.is_finished)
            self.assertFalse(b0_strided.is_contiguous())
            upper = x[..., half:]
            neg_half = -upper
            pos_half = x[..., :half]

            # 1) Reversed setitem slices: neg into [half:] and pos into [:half]
            rev = jt.empty(x.shape, dtype=x.dtype).stop_grad()
            rev = rev.setitem((slice(None), slice(None), slice(None), slice(half, 2 * half)), neg_half)
            rev = rev.setitem((slice(None), slice(None), slice(None), slice(0, half)), pos_half)
            self.assertFalse(jt.core._try_tag_rotate_half(rev, neg_half, pos_half, -1))

            # 2) Overlapping setitem slices: both write into [0, half)
            ov = jt.empty(x.shape, dtype=x.dtype).stop_grad()
            ov = ov.setitem((slice(None), slice(None), slice(None), slice(0, half)), neg_half)
            ov = ov.setitem((slice(None), slice(None), slice(None), slice(0, half)), pos_half)
            self.assertFalse(jt.core._try_tag_rotate_half(ov, neg_half, pos_half, -1))

            # 3) Ternary with an arbitrary boolean mask rather than `index(shape, 3) < half`
            b0 = jt.array(np.array([0, half], dtype=np.int32))
            b1 = jt.array(np.array([half, 2 * half], dtype=np.int32))
            idx_expr = ["i0", "i1", "i2", "i3-@e0(0)"]
            ovf = ["i3<@e0(0)", "i3>=@e0(1)"]
            p0 = jt.unary(upper.reindex(list(x.shape), idx_expr, overflow_conditions=ovf, extras=[b0]), "negative")
            p1 = pos_half.reindex(list(x.shape), idx_expr, overflow_conditions=ovf, extras=[b1])
            arb_mask = jt.ones(x.shape, dtype="bool")
            bad_tern = jt.ternary(arb_mask, p0, p1)
            self.assertFalse(jt.core._try_tag_rotate_half(bad_tern, neg_half, pos_half, -1))

            # 4) Stride-2 non-contiguous bounds view in ternary is rejected
            p0_bad_bounds = jt.unary(
                upper.reindex(list(x.shape), idx_expr, overflow_conditions=ovf, extras=[b0_strided]),
                "negative",
            )
            pos_idx = jt.index(list(x.shape), 3)
            bad_strided_tern = jt.ternary(pos_idx < half, p0_bad_bounds, p1)
            self.assertFalse(jt.core._try_tag_rotate_half(bad_strided_tern, neg_half, pos_half, -1))

            # 5) Valid _concat_fused ternary (`index(shape, 3) < half` in int32) IS accepted
            good_tern = jt.ternary(pos_idx < half, p0, p1)
            self.assertTrue(jt.core._try_tag_rotate_half(good_tern, neg_half, pos_half, -1))
            self.assertIsNotNone(getattr(good_tern, "_jt_rotate_half_stamp", None))

            # 6) Narrow int8 position index wrapping at width 256 is rejected
            x_wide = torch.randn(1, 1, 2, 256, device="cpu", dtype=torch.float32) * 0.25
            jt.sync_all(True)
            hw = 128
            uw = x_wide[..., hw:]
            nw = -uw
            pw = x_wide[..., :hw]
            bw0 = jt.array(np.array([0, hw], dtype=np.int32))
            bw1 = jt.array(np.array([hw, 2 * hw], dtype=np.int32))
            pw0 = jt.unary(uw.reindex(list(x_wide.shape), idx_expr, overflow_conditions=ovf, extras=[bw0]), "negative")
            pw1 = pw.reindex(list(x_wide.shape), idx_expr, overflow_conditions=ovf, extras=[bw1])
            narrow_idx = jt.index(list(x_wide.shape), 3, dtype="int8")
            bad_i8_tern = jt.ternary(narrow_idx < hw, pw0, pw1)
            self.assertFalse(jt.core._try_tag_rotate_half(bad_i8_tern, nw, pw, -1))

        # 7) Partially detached setitem intermediate in training mode is rejected
        with jt.flag_scope(use_cuda=0):
            xt = torch.randn(1, 2, 4, 16, device="cpu", dtype=torch.float32, requires_grad=True)
            jt.sync_all(True)
            half = xt.shape[-1] // 2
            neg_t = -xt[..., half:]
            pos_t = xt[..., :half]
            part = jt.empty(xt.shape, dtype=xt.dtype).stop_grad()
            part = part.setitem((slice(None), slice(None), slice(None), slice(0, half)), neg_t).stop_grad()
            part = part.setitem((slice(None), slice(None), slice(None), slice(half, 2 * half)), pos_t)
            self.assertFalse(jt.core._try_tag_rotate_half(part, neg_t, pos_t, -1))

    def test_callback_reentry_mutation_rejected_cleanly(self):
        with torch.no_grad(), jt.flag_scope(use_cuda=0):
            x = torch.randn(1, 2, 4, 16, device="cpu", dtype=torch.float32) * 0.25
            cos = torch.randn(1, 1, 4, 16, device="cpu", dtype=torch.float32) * 0.25
            sin = torch.randn(1, 1, 4, 16, device="cpu", dtype=torch.float32) * 0.25
            other = torch.randn(1, 2, 4, 8, device="cpu", dtype=torch.float32) * 0.25
            other_cos = torch.randn(1, 1, 4, 8, device="cpu", dtype=torch.float32) * 0.25
            jt.sync_all(True)

            rh = _rotate_half(x)
            sin_term = rh * sin
            cos_term = x * cos

            # Callback swaps cos_term to a different-shaped product during _try_neox_rope_operands
            def _swap_cos_cb(_pair):
                cos_term.assign(other * other_cos)
                return True

            self.assertIsNone(jt.core._try_neox_rope_operands(cos_term, sin_term, _swap_cos_cb))

            # Callback swaps mul result during _try_tag_rope_sin_mul
            rh2 = _rotate_half(x)
            mul_res = rh2 * sin
            if hasattr(mul_res, "_jt_rope_sin"):
                delattr(mul_res, "_jt_rope_sin")
            if hasattr(mul_res, "_jt_rope_sin_stamp"):
                delattr(mul_res, "_jt_rope_sin_stamp")

            def _swap_res_cb(_pair):
                mul_res.assign(other * other_cos)
                return True

            self.assertFalse(jt.core._try_tag_rope_sin_mul(rh2, sin, mul_res, _swap_res_cb))
            self.assertFalse(hasattr(mul_res, "_jt_rope_sin"))

    def test_rejects_singleton_sine_alias_and_reentrant_bool_stamp_removal(self):
        dev = "cuda" if _is_accel_backend() else "cpu"
        with torch.no_grad():
            x = torch.randn(2, 4, 8, 64, device=dev, dtype=torch.float32) * 0.25
            sin_full = torch.randn(1, 1, 8, 64, device=dev, dtype=torch.float32) * 0.25
            jt.sync_all(True)

            # 1) Singleton view [1, 1, 1, 64] sharing base address with [1, 1, 8, 64]
            # must NOT match sin_full as a valid sine operand.
            sin_row0 = sin_full[:, :, :1, :]
            rh = _rotate_half(x)
            mul_row0 = rh * sin_row0
            if hasattr(mul_row0, "_jt_rope_sin"):
                delattr(mul_row0, "_jt_rope_sin")
            if hasattr(mul_row0, "_jt_rope_sin_stamp"):
                delattr(mul_row0, "_jt_rope_sin_stamp")
            self.assertFalse(jt.core._try_tag_rope_sin_mul(rh, sin_full, mul_row0, None))
            self.assertFalse(hasattr(mul_row0, "_jt_rope_sin"))

        # 2) Custom __bool__ on _jt_rotate_half_no_grad deleting a required stamp
        # must be rejected rather than silently allowed.
        with torch.enable_grad(), jt.flag_scope(use_cuda=0):
            x_leaf = torch.randn(1, 2, 4, 16, device="cpu", dtype=torch.float32, requires_grad=True)
            sin_g = torch.randn(1, 1, 4, 16, device="cpu", dtype=torch.float32) * 0.25
            jt.sync_all(True)
            x_g = x_leaf * 1.0
            rh_g = _rotate_half(x_g)
            self.assertTrue(hasattr(rh_g, "_jt_rotate_half_stamp"))
            mul_g = rh_g * sin_g
            if hasattr(mul_g, "_jt_rope_sin"):
                delattr(mul_g, "_jt_rope_sin")
            if hasattr(mul_g, "_jt_rope_sin_stamp"):
                delattr(mul_g, "_jt_rope_sin_stamp")

            class _DropStampBool:
                def __bool__(self):
                    if hasattr(rh_g, "_jt_rotate_half_stamp"):
                        delattr(rh_g, "_jt_rotate_half_stamp")
                    return False

            rh_g._jt_rotate_half_no_grad = _DropStampBool()
            self.assertFalse(jt.core._try_tag_rope_sin_mul(rh_g, sin_g, mul_g, None))
            self.assertFalse(hasattr(mul_g, "_jt_rope_sin"))

            # 3) Custom __bool__ deleting _jt_rotate_half_src is also rejected.
            rh_g2 = _rotate_half(x_g)
            mul_g2 = rh_g2 * sin_g
            if hasattr(mul_g2, "_jt_rope_sin"):
                delattr(mul_g2, "_jt_rope_sin")
            if hasattr(mul_g2, "_jt_rope_sin_stamp"):
                delattr(mul_g2, "_jt_rope_sin_stamp")

            class _DropSrcBool:
                def __bool__(self):
                    if hasattr(rh_g2, "_jt_rotate_half_src"):
                        delattr(rh_g2, "_jt_rotate_half_src")
                    return False

            rh_g2._jt_rotate_half_no_grad = _DropSrcBool()
            self.assertFalse(jt.core._try_tag_rope_sin_mul(rh_g2, sin_g, mul_g2, None))
            self.assertFalse(hasattr(mul_g2, "_jt_rope_sin"))

    def test_eager_rope_add_survives_reentrant_tag_removal(self):
        if not _is_cuda_backend():
            self.skipTest("CUDA eager_rope_add reentry guard test requires CUDA backend")
        import jittor.backends.cuda.kernels.nn.rms_norm_cuda as rms_mod

        orig_companion = rms_mod._neox_rope_rms_or_tag_cuda
        orig_wrapped = getattr(orig_companion, "__wrapped__", orig_companion)

        def _bump_registry_epoch():
            with override_kernel("_jt_test_noop_epoch_bump", "cuda", lambda *a, **kw: None):
                pass

        with torch.no_grad():
            x = torch.randn(2, 4, 8, 64, device="cuda", dtype=torch.bfloat16) * 0.25
            cos = torch.randn(1, 1, 8, 64, device="cuda", dtype=torch.bfloat16) * 0.25
            sin = torch.randn(1, 1, 8, 64, device="cuda", dtype=torch.bfloat16) * 0.25
            other_sin = torch.randn(1, 1, 8, 64, device="cuda", dtype=torch.bfloat16) * 0.25 + 5.0
            jt.sync_all(True)
            expected = _numpy_neox_rope(
                x.float().cpu().numpy(),
                cos.float().cpu().numpy(),
                sin.float().cpu().numpy(),
            )

            # Case 1: Reentrant deletion of _jt_rope_sin inside probe_rope_companion()
            # (__wrapped__ attribute lookup) while eager_rope_add holds the tag tuple.
            triggered = {"drop": 0, "swap": 0}
            rh1 = _rotate_half(x)
            sin_term1 = rh1 * sin
            cos_term1 = x * cos

            class _DropTagProxy:
                @property
                def __wrapped__(self):
                    triggered["drop"] += 1
                    if hasattr(sin_term1, "_jt_rope_sin"):
                        delattr(sin_term1, "_jt_rope_sin")
                    gc.collect()
                    return orig_wrapped

            try:
                rms_mod._neox_rope_rms_or_tag_cuda = _DropTagProxy()
                _bump_registry_epoch()
                out1 = cos_term1 + sin_term1
                jt.sync_all(True)
            finally:
                rms_mod._neox_rope_rms_or_tag_cuda = orig_companion
                _bump_registry_epoch()

            self.assertEqual(triggered["drop"], 1)
            np.testing.assert_allclose(out1.float().cpu().numpy(), expected, rtol=3e-2, atol=3e-2)

            # Case 2: Reentrant same-shape reassignment (`sin.assign(other_sin)`) inside
            # probe_rope_companion() must decline eager fusion so output matches original sin.
            sin_mut = sin.clone()
            jt.sync_all(True)
            rh2 = _rotate_half(x)
            sin_term2 = rh2 * sin_mut
            cos_term2 = x * cos

            class _SwapOperandProxy:
                @property
                def __wrapped__(self):
                    triggered["swap"] += 1
                    sin_mut.assign(other_sin)
                    return orig_wrapped

            try:
                rms_mod._neox_rope_rms_or_tag_cuda = _SwapOperandProxy()
                _bump_registry_epoch()
                out2 = cos_term2 + sin_term2
                jt.sync_all(True)
            finally:
                rms_mod._neox_rope_rms_or_tag_cuda = orig_companion
                _bump_registry_epoch()

            self.assertEqual(triggered["swap"], 1)
            np.testing.assert_allclose(out2.float().cpu().numpy(), expected, rtol=3e-2, atol=3e-2)

            # Case 3: Combined product reassignment (`cos_term.assign(other_prod)`) AND
            # tag deletion (`del sin_term._jt_rope_sin`) inside probe_rope_companion()
            # must fall back cleanly to Python without reusing stale pre-probe Var*.
            triggered["combo"] = 0
            other_prod = torch.randn(2, 4, 8, 64, device="cuda", dtype=torch.bfloat16) * 0.25 + 3.0
            jt.sync_all(True)
            rh3 = _rotate_half(x)
            sin_term3 = rh3 * sin
            cos_term3 = x * cos
            expected_combo = other_prod.float().cpu().numpy() + (
                np.concatenate(
                    (-x.float().cpu().numpy()[..., 32:], x.float().cpu().numpy()[..., :32]),
                    axis=-1,
                )
                * sin.float().cpu().numpy()
            )

            class _ComboProxy:
                @property
                def __wrapped__(self):
                    triggered["combo"] += 1
                    cos_term3.assign(other_prod)
                    if hasattr(sin_term3, "_jt_rope_sin"):
                        delattr(sin_term3, "_jt_rope_sin")
                    gc.collect()
                    return orig_wrapped

            try:
                rms_mod._neox_rope_rms_or_tag_cuda = _ComboProxy()
                _bump_registry_epoch()
                out3 = cos_term3 + sin_term3
                jt.sync_all(True)
            finally:
                rms_mod._neox_rope_rms_or_tag_cuda = orig_companion
                _bump_registry_epoch()

            self.assertEqual(triggered["combo"], 1)
            np.testing.assert_allclose(out3.float().cpu().numpy(), expected_combo, rtol=3e-2, atol=3e-2)


if __name__ == "__main__":
    unittest.main()
