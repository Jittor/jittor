# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for cublas_acc_matmul stride/offset GEMM bounds."""

import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability
from _helpers.assertions import expect_error
from _helpers.runtime_policy import preserve_policy as _test_preserve_policy


_DYNAMIC_ACC_PROBE = None


def _get_dynamic_acc_probe():
    global _DYNAMIC_ACC_PROBE
    if _DYNAMIC_ACC_PROBE is None:
        import jittor_utils
        _DYNAMIC_ACC_PROBE = jittor_utils.compile_module(r"""
#include "core/var_holder.h"
#include "ops/op_register.h"
namespace jittor {
DECLARE_FLAG(int, exec_called);
// @pyjt(construct_dynamic_acc_matmul)
VarHolder* construct_dynamic_acc_matmul(VarHolder* x, VarHolder* mask, VarHolder* b, int stride_a, int stride_b) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
    auto make_acc = op_constructor<VarPtr, Var*, Var*, bool, bool, int, int, int, int>("cublas_acc_matmul");
    int before = exec_called;
    auto indices = make_where(mask->var, ns_int32);
    CHECK(indices.at(0)->num < 0) << "where output must remain unresolved before getitem";
    VarSlices vs(2);
    vs.slices[0].set_var(indices.at(0).ptr);
    vs.slices[1].slice = Slice{0, 0, 1, 7};
    auto a_dyn = make_getitem(x->var, move(vs));
    CHECK(a_dyn->shape.size() == 2 && a_dyn->shape[0] < 0 && a_dyn->shape[1] == x->var->shape[1]);
    auto out = make_acc(a_dyn.ptr, b->var, false, false, stride_a, stride_b, 0, 0);
    CHECK(exec_called == before) << "cublas_acc_matmul construction must not eagerly execute where";
    return new VarHolder(out.ptr);
}
}
""", jt.compiler.cc_flags)
    return _DYNAMIC_ACC_PROBE


@_test_preserve_policy(jt, "cuda_allow_tf32", "float32_matmul_precision")
@unittest.skipIf(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    "CUDA is required",
)
class TestCublasAccMatmulBounds(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _stack = _TestPolicyStack()
        self.addCleanup(_stack.close)
        if hasattr(jt.introspection.policy.runtime, "cuda_allow_tf32"):
            _stack.enter_context(jt.runtime.scope(cuda_allow_tf32=0))

    def _op(self):
        return jt.compile_extern.cublas_ops.cublas_acc_matmul

    def test_stride_a_does_not_overwrite_adjacent_gpu_heap(self):
        """stride_a != -1 must bound GEMM rows to c->shape[0], not a->shape[0]."""
        with jt.flag_scope(use_cuda=1):
            a = jt.ones((1024, 256), dtype="float32")
            b = jt.ones((256, 512), dtype="float32")
            canaries = [jt.full((128, 512), 7.5, dtype="float32") for _ in range(12)]
            jt.sync([a, b] + canaries, True, False)
            del canaries[4], canaries[4]
            c = self._op()(a, b, False, False, 128, -1, 0, 0)
            c.sync(True, False)
            self.assertEqual(tuple(c.shape), (128, 512))
            np.testing.assert_allclose(c.numpy(), np.full((128, 512), 256.0, dtype=np.float32))
            for idx, canary in enumerate(canaries):
                np.testing.assert_array_equal(
                    canary.numpy(),
                    np.full((128, 512), 7.5, dtype=np.float32),
                    err_msg=f"canary {idx} corrupted by cublas_acc_matmul OOB write",
                )

    def test_stride_and_offset_submatrix_all_transpose_combinations(self):
        rng = np.random.default_rng(20261224)
        n_full, m, k_full = 20, 12, 18
        n_sub, k_sub = 7, 5
        row_off_a, col_off_a = 4, 3
        row_off_b, col_off_b = 5, 6
        with jt.flag_scope(use_cuda=1):
            for trans_a in (False, True):
                for trans_b in (False, True):
                    a_np = rng.normal(
                        size=(m, n_full) if trans_a else (n_full, m)
                    ).astype(np.float32)
                    b_np = rng.normal(
                        size=(k_full, m) if trans_b else (m, k_full)
                    ).astype(np.float32)
                    offset_a = col_off_a if trans_a else row_off_a * m
                    offset_b = row_off_b * m if trans_b else col_off_b
                    a = jt.array(a_np)
                    b = jt.array(b_np)
                    c = self._op()(a, b, trans_a, trans_b, n_sub, k_sub, offset_a, offset_b)
                    got = c.numpy()
                    op_a = (
                        a_np[:, col_off_a : col_off_a + n_sub].T
                        if trans_a
                        else a_np[row_off_a : row_off_a + n_sub, :]
                    )
                    op_b = (
                        b_np[row_off_b : row_off_b + k_sub, :].T
                        if trans_b
                        else b_np[:, col_off_b : col_off_b + k_sub]
                    )
                    expected = op_a @ op_b
                    self.assertEqual(got.shape, (n_sub, k_sub))
                    np.testing.assert_allclose(
                        got, expected, atol=2e-5, rtol=2e-5,
                        err_msg=f"trans_a={trans_a}, trans_b={trans_b}",
                    )

    def test_zero_extents_and_output_size_overflow_guard(self):
        with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=0):
            a = jt.ones((8, 4), dtype="float32")
            b = jt.ones((4, 6), dtype="float32")
            c0 = self._op()(a, b, False, False, 0, -1, 0, 0)
            self.assertEqual(tuple(c0.shape), (0, 6))
            self.assertEqual(c0.numpy().shape, (0, 6))

            c1 = self._op()(a, b, False, False, -1, 0, 0, 0)
            self.assertEqual(tuple(c1.shape), (8, 0))
            self.assertEqual(c1.numpy().shape, (8, 0))

            a_empty = jt.zeros((8, 0), dtype="float32")
            b_empty = jt.zeros((0, 6), dtype="float32")
            c2 = self._op()(a_empty, b_empty, False, False, 4, 3, 0, 0)
            np.testing.assert_array_equal(c2.numpy(), np.zeros((4, 3), dtype=np.float32))

            # Concrete zero-inner-dim float64 product whose output bytes = 2^63 overflows int64.
            a_huge = jt.zeros((1 << 30, 0), dtype="float64")
            b_huge = jt.zeros((0, 1 << 30), dtype="float64")
            expect_error(
                lambda: self._op()(a_huge, b_huge, False, False, -1, -1, 0, 0),
                exc_type=RuntimeError,
                match="output size overflows int64",
            )

    def test_dynamic_shape_with_explicit_stride_defers_upper_bound_until_resolution(self):
        with jt.flag_scope(use_cuda=1):
            # Ensure cublas_acc_matmul op is registered before invoking C++ probe.
            _ = self._op()
            probe = _get_dynamic_acc_probe()
            rng = np.random.default_rng(20261226)
            x_np = rng.normal(size=(16, 8)).astype(np.float32)
            b_np = rng.normal(size=(8, 10)).astype(np.float32)
            mask_np = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0], dtype=np.bool_)
            self.assertEqual(int(mask_np.sum()), 8)
            x = jt.array(x_np).sync()
            b = jt.array(b_np).sync()
            mask = jt.array(mask_np).sync()

            # Valid resolved extent (stride_a=4 <= 8): must construct lazily and match NumPy.
            out = probe.construct_dynamic_acc_matmul(x, mask, b, 4, 6)
            got = out.numpy()
            expected = x_np[mask_np][:4, :] @ b_np[:, :6]
            np.testing.assert_allclose(got, expected, atol=2e-5, rtol=2e-5)

            # Invalid resolved extent (stride_a=10 > 8): rejected once concrete extent is known.
            bad = probe.construct_dynamic_acc_matmul(x, mask, b, 10, -1)
            expect_error(lambda: bad.sync(), exc_type=RuntimeError, match="stride_a out of range")

    def test_tf32_alignment_fallback_on_misaligned_offset(self):
        """Misaligned effective pointer/ld under TF32 tiers must fall back to CUBLAS_COMPUTE_32F."""
        rng = np.random.default_rng(20261227)
        a_np = rng.normal(size=(16, 16)).astype(np.float32)
        b_np = rng.normal(size=(16, 16)).astype(np.float32)
        for tier in ("high", "medium"):
            with jt.flag_scope(use_cuda=1), jt.runtime.scope(float32_matmul_precision=tier):
                a = jt.array(a_np)
                b = jt.array(b_np)
                a.sync(); b.sync()
                with jt.log_capture_scope(log_silent=1, log_v=0, log_vprefix="cublas_acc_matmul=100") as logs:
                    # offset_b=1 shifts b->ptr<float>() + 1 by 4 bytes (unaligned to 16B).
                    c_mis = self._op()(a, b, False, False, 16, 8, 0, 1)
                    got = c_mis.numpy()
                expected = a_np @ b_np[:, 1:9]
                np.testing.assert_allclose(got, expected, atol=2e-5, rtol=2e-5)
                joined = "\n".join(str(x) for x in logs)
                self.assertIn("computeType=CUBLAS_COMPUTE_32F algo=CUBLAS_GEMM_DEFAULT", joined)

    def test_invalid_stride_and_offset_bounds_are_rejected(self):
        with jt.flag_scope(use_cuda=1):
            a = jt.ones((16, 8), dtype="float32")
            b = jt.ones((8, 12), dtype="float32")
            a_t = jt.ones((8, 16), dtype="float32")
            b_t = jt.ones((12, 8), dtype="float32")
            cases = [
                (lambda: self._op()(a, b, False, False, -2, -1, 0, 0), "stride_a out of range"),
                (lambda: self._op()(a, b, False, False, 17, -1, 0, 0), "stride_a out of range"),
                (lambda: self._op()(a, b, False, False, -1, -2, 0, 0), "stride_b out of range"),
                (lambda: self._op()(a, b, False, False, -1, 13, 0, 0), "stride_b out of range"),
                (lambda: self._op()(a, b, False, False, 8, -1, -1, 0), "offset_a out of bounds"),
                (lambda: self._op()(a, b, False, False, 8, -1, 9 * 8, 0), "offset_a out of bounds"),
                (lambda: self._op()(a_t, b, True, False, 8, -1, 9, 0), "offset_a out of bounds"),
                (lambda: self._op()(a, b, False, False, -1, 6, 0, -1), "offset_b out of bounds"),
                (lambda: self._op()(a, b, False, False, -1, 6, 0, 7), "offset_b out of bounds"),
                (lambda: self._op()(a, b_t, False, True, -1, 6, 0, 7 * 8), "offset_b out of bounds"),
            ]
            for fn, pattern in cases:
                expect_error(lambda f=fn: f().sync(), exc_type=RuntimeError, match=pattern)
            ok = self._op()(a, b, False, False, 4, 3, 0, 0)
            np.testing.assert_allclose(ok.numpy(), np.full((4, 3), 8.0, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
