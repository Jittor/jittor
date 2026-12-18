"""Regression tests for CPU zero-JIT ContiguousOp fast path and CUDA parity."""

import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability


class TestContiguousCpuFastPath(unittest.TestCase):
    def setUp(self):
        self._use_cuda = jt.flags.use_cuda
        jt.flags.use_cuda = 0

    def tearDown(self):
        jt.flags.use_cuda = self._use_cuda

    def _check_view(self, arr, view_fn, np_fn, msg="", expect_non_contiguous=True):
        with jt.flag_scope(transpose_storage_view=1):
            x = jt.array(arr)
            x.sync()
            v = view_fn(x)
            if expect_non_contiguous and arr.size > 1:
                self.assertFalse(v._storage_is_contiguous(), f"{msg}: expected strided view")
            y = v.contiguous()
            y.sync()
        expected = np.ascontiguousarray(np_fn(arr))
        self.assertTrue(y._storage_is_contiguous(), msg)
        np.testing.assert_array_equal(y.numpy(), expected, err_msg=msg)

    def test_attention_and_higher_rank_unit_inner_stride_layouts(self):
        rng = np.random.default_rng(101)
        # 5D KV-head expand + transpose layouts seen in GQA attention
        a5 = rng.standard_normal((4, 2, 2, 32, 16)).astype(np.float32)
        self._check_view(
            a5,
            lambda x: x.transpose(0, 3, 1, 2, 4),
            lambda x: x.transpose(0, 3, 1, 2, 4),
            "5D unit inner stride",
        )
        # 4D attention head transpose
        a4 = rng.standard_normal((4, 32, 4, 16)).astype(np.float32)
        self._check_view(
            a4,
            lambda x: x.transpose(0, 2, 1, 3),
            lambda x: x.transpose(0, 2, 1, 3),
            "4D attention transpose",
        )
        # 6D odometer path (ndims >= 4 after collapsing inner dim)
        a6 = rng.standard_normal((2, 3, 2, 4, 3, 5)).astype(np.float32)
        self._check_view(
            a6,
            lambda x: x.transpose(4, 1, 3, 0, 2, 5),
            lambda x: x.transpose(4, 1, 3, 0, 2, 5),
            "6D odometer unit inner stride",
        )

    def test_non_unit_inner_stride_transposes_and_odometer(self):
        rng = np.random.default_rng(102)
        # 2D small and tiled (>= 16x16) and OpenMP (>= 65536 elements)
        for shape in ((7, 11), (33, 49), (260, 260)):
            arr = rng.standard_normal(shape).astype(np.float32)
            self._check_view(arr, lambda x: x.transpose(1, 0), lambda x: x.T, f"2D {shape}")
        # 3D non-unit inner stride
        a3 = rng.standard_normal((5, 19, 23)).astype(np.float32)
        self._check_view(a3, lambda x: x.transpose(0, 2, 1), lambda x: x.transpose(0, 2, 1), "3D transpose")
        # 5D non-unit inner stride (odometer path)
        a5 = rng.standard_normal((2, 3, 4, 5, 3)).astype(np.float32)
        self._check_view(
            a5,
            lambda x: x.transpose(3, 0, 4, 1, 2),
            lambda x: x.transpose(3, 0, 4, 1, 2),
            "5D odometer strided",
        )

    def test_broadcast_zero_stride_and_negative_stride_and_slices(self):
        rng = np.random.default_rng(103)
        # Scalar broadcast (all-zero strides)
        s = np.array([3.25], dtype=np.float32)
        self._check_view(
            s,
            lambda x: x.reshape((1, 1)).expand(4, 7),
            lambda x: np.broadcast_to(x.reshape(1, 1), (4, 7)),
            "all-zero stride broadcast",
        )
        # Inner broadcast (last_stride == 0)
        v = rng.standard_normal((5, 1)).astype(np.float32)
        self._check_view(
            v,
            lambda x: x.expand(5, 9),
            lambda x: np.broadcast_to(x, (5, 9)),
            "inner zero stride",
        )
        # Outer broadcast with contiguous inner dims
        v2 = rng.standard_normal((1, 3, 4)).astype(np.float32)
        self._check_view(
            v2,
            lambda x: x.expand(6, 3, 4),
            lambda x: np.broadcast_to(x, (6, 3, 4)),
            "outer zero stride",
        )
        # Strided slices with non-zero offset
        a = rng.standard_normal((8, 12, 10)).astype(np.float32)
        self._check_view(
            a,
            lambda x: x[1::2, 2:10:2, 1::3],
            lambda x: x[1::2, 2:10:2, 1::3],
            "strided slice",
        )
        # Negative-step slice
        self._check_view(
            a,
            lambda x: x[::-1, :, ::-2],
            lambda x: x[::-1, :, ::-2],
            "negative strides",
            expect_non_contiguous=False,
        )

    def test_dtypes_empty_scalar_and_grad(self):
        dtypes = (
            np.bool_, np.int8, np.uint8, np.int16, np.int32, np.int64,
            np.float16, np.float32, np.float64, np.complex64, np.complex128,
        )
        for dt in dtypes:
            base = np.arange(24).reshape(2, 3, 4).astype(dt)
            self._check_view(
                base,
                lambda x: x.transpose(2, 0, 1),
                lambda x: x.transpose(2, 0, 1),
                f"dtype {dt} strided",
            )
            self._check_view(
                base,
                lambda x: x.transpose(1, 0, 2),
                lambda x: x.transpose(1, 0, 2),
                f"dtype {dt} inner-unit",
            )
        # Empty tensor
        empty = np.zeros((2, 0, 4), dtype=np.float32)
        self._check_view(empty, lambda x: x.transpose(2, 1, 0), lambda x: x.transpose(2, 1, 0), "empty")
        # Gradient through contiguous + fused consumer
        x = jt.array(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
        y = (x.transpose(2, 0, 1).contiguous() * 2.0 + 1.0).sum()
        dx = jt.grad(y, x)
        np.testing.assert_allclose(dx.numpy(), np.full((2, 3, 4), 2.0, dtype=np.float32))

    def test_standalone_cpu_contiguous_uses_zero_jit_compile(self):
        with jt.flag_scope(transpose_storage_view=1):
            x = jt.array(np.arange(4 * 32 * 4 * 16, dtype=np.float32).reshape(4, 32, 4, 16))
            x.sync()
            with jt.profile(device=False, memory=False, python=False, shapes=False, sync=True, nvml=False) as prof:
                v = x.transpose(0, 2, 1, 3)
                self.assertFalse(v._storage_is_contiguous())
                y = v.contiguous()
                y.sync()
        self.assertEqual(sum(r["compile_ns"] for r in prof.op_records), 0)
        names = [r.name for r in prof.op_stats()]
        self.assertIn("contiguous", names)
        self.assertNotIn("fused(contiguous)", names)

    def test_fused_cpu_contiguous_with_elementwise_consumers(self):
        # Fusing a strided CPU view's ContiguousOp with a downstream elementwise
        # op (such as expanded.contiguous().log()) must generate ContiguousOp's
        # JIT body rather than falling back to the #ifndef JIT host section.
        with jt.flag_scope(transpose_storage_view=1):
            base = jt.array(np.arange(1, 17, dtype=np.float32))
            base.sync()
            with jt.profile(device=False, memory=False, python=False, shapes=False, sync=True, nvml=False) as prof:
                expanded = base.reshape((1, 16)).expand(1536, 16)
                self.assertFalse(expanded._storage_is_contiguous())
                out_log = jt.log(expanded.contiguous())
                out_log.sync()
        names = [r.name for r in prof.op_stats()]
        self.assertTrue(
            any("fused" in name and "contiguous" in name for name in names),
            f"expected fused contiguous op in profile, got {names}",
        )
        expected_log = np.broadcast_to(np.log(np.arange(1, 17, dtype=np.float32)), (1536, 16))
        np.testing.assert_allclose(out_log.numpy(), expected_log, rtol=1e-6, atol=1e-6)

        rng = np.random.default_rng(105)
        arr3 = rng.uniform(0.5, 2.5, size=(4, 7, 9)).astype(np.float32)
        with jt.flag_scope(transpose_storage_view=1):
            x3 = jt.array(arr3)
            x3.sync()
            y3 = jt.exp(x3.transpose(2, 0, 1).contiguous()) + 1.0
            jt.sync_all()
        np.testing.assert_allclose(y3.numpy(), np.exp(arr3.transpose(2, 0, 1)) + 1.0, rtol=1e-6, atol=1e-6)

        # Scalar broadcast (all-zero stride mask) fused with elementwise op
        with jt.flag_scope(transpose_storage_view=1):
            s = jt.array(np.array([2.0], dtype=np.float32))
            s.sync()
            ys = jt.log(s.reshape((1, 1)).expand(5, 6).contiguous())
            jt.sync_all()
        np.testing.assert_allclose(ys.numpy(), np.full((5, 6), np.log(2.0), dtype=np.float32), rtol=1e-6, atol=1e-6)

    @unittest.skipIf(
        not _test_capability.check_accelerator("cuda", backend=jt).enabled,
        "no usable CUDA in this build",
    )
    def test_cpu_and_cuda_contiguous_parity(self):
        rng = np.random.default_rng(104)
        arr = rng.standard_normal((4, 32, 4, 16)).astype(np.float32)
        with jt.flag_scope(transpose_storage_view=1):
            jt.flags.use_cuda = 0
            cpu_out = jt.array(arr).transpose(0, 2, 1, 3).contiguous().numpy()
            jt.flags.use_cuda = 1
            cuda_out = jt.array(arr).transpose(0, 2, 1, 3).contiguous().numpy()
        np.testing.assert_array_equal(cpu_out, cuda_out)


if __name__ == "__main__":
    unittest.main()
