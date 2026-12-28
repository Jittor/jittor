"""Tests for Ascend 910B INT8 FRACTAL_NZ linear primitives and MoE W8A8 hardening."""

import unittest

import numpy as np
import pytest

import jittor as jt


def _require_acl_910b_quant():
    if not getattr(jt.compiler, "has_acl", False):
        pytest.skip("ACL backend not built")
    from jittor.kernels import has_acl_w8a8_linear, has_acl_w8a16_linear
    if not (has_acl_w8a8_linear() and has_acl_w8a16_linear()):
        pytest.skip("Ascend 910B CANN INT8 linear symbols unavailable")


class TestAclInt8Linear(unittest.TestCase):
    def test_capability_and_validation_errors(self):
        from jittor.kernels import (
            acl_dynamic_quant,
            acl_int8_linear_nz,
            acl_pack_linear_int8_nz,
            acl_pack_moe_weights_nz,
            has_acl_moe,
            has_acl_moe_w8a8,
            has_acl_w8a16_linear,
            has_acl_w8a8_linear,
        )

        self.assertIsInstance(has_acl_w8a8_linear(), bool)
        self.assertIsInstance(has_acl_w8a16_linear(), bool)
        self.assertIsInstance(has_acl_moe(), bool)
        self.assertIsInstance(has_acl_moe_w8a8(), bool)

        w_bad_align = jt.zeros((48, 32), dtype="bfloat16")
        with self.assertRaises(NotImplementedError):
            acl_pack_linear_int8_nz(w_bad_align)
        with self.assertRaises(ValueError):
            acl_pack_linear_int8_nz(jt.zeros((64, 32), dtype="bfloat16"), scale_dtype="fp16")
        with self.assertRaises(ValueError):
            acl_pack_linear_int8_nz(jt.zeros((64, 32), dtype="bfloat16"), chunk_rows=True)
        with self.assertRaises(TypeError):
            acl_pack_linear_int8_nz(jt.zeros((64, 32), dtype="float32"))
        with self.assertRaises(ValueError):
            acl_pack_moe_weights_nz(jt.zeros((2, 64, 32), dtype="bfloat16"), mode="w8a8_nz", scale_dtype="invalid")
        with self.assertRaises(TypeError):
            acl_dynamic_quant(jt.zeros((4, 32), dtype="float32"))
        with self.assertRaises(ValueError):
            acl_dynamic_quant(jt.zeros((32,), dtype="bfloat16"))

        wnz = jt.zeros((2, 2, 16, 32), dtype="int8")
        wsc_f32 = jt.ones((64,), dtype="float32")
        x = jt.zeros((4, 32), dtype="bfloat16")
        with self.assertRaises(ValueError):
            acl_int8_linear_nz(x, wnz, wsc_f32, 32, 64, mode="w8a16_nz")
        with self.assertRaises(ValueError):
            acl_int8_linear_nz(x, wnz, wsc_f32, 32, 64, mode="unknown")
        with self.assertRaises(ValueError):
            acl_int8_linear_nz(x, wnz, wsc_f32, 32, 64, w8a16_max_m=True)

    def test_dynamic_quant_and_hybrid_linear_parity(self):
        _require_acl_910b_quant()
        from jittor.kernels import (
            acl_dynamic_quant,
            acl_int8_linear_nz,
            acl_pack_linear_int8_nz,
        )

        rng = np.random.default_rng(7)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # Dynamic quant on 3D non-contiguous, zero row, outlier row, empty batch
            x3_np = rng.standard_normal((2, 5, 128)).astype(np.float32) * 0.5
            x3_np[0, 0, :] = 0.0
            x3_np[1, 3, 7] = 12.0
            x3 = jt.array(x3_np).bfloat16().transpose(0, 1)  # non-contiguous [5, 2, 128]
            q3, sc3 = acl_dynamic_quant(x3)
            jt.sync([q3, sc3])
            self.assertEqual(tuple(q3.shape), (5, 2, 128))
            self.assertEqual(tuple(sc3.shape), (5, 2))
            deq = q3.float32().numpy() * sc3.numpy()[..., None]
            ref3 = x3.float32().numpy()
            self.assertTrue(np.isfinite(deq).all())
            self.assertLess(np.max(np.abs(deq - ref3)), 0.15)

            q_empty, sc_empty = acl_dynamic_quant(jt.empty((0, 3, 64), dtype="bfloat16"))
            self.assertEqual(tuple(q_empty.shape), (0, 3, 64))
            self.assertEqual(tuple(sc_empty.shape), (0, 3))

            # Pack with multi-chunk rows (chunk_rows=64 on N=256)
            w_np = rng.standard_normal((256, 128)).astype(np.float32) * 0.05
            b_np = rng.standard_normal((256,)).astype(np.float32) * 0.1
            w = jt.array(w_np).bfloat16()
            b = jt.array(b_np).bfloat16()
            wnz, wsc_bf = acl_pack_linear_int8_nz(w, scale_dtype="bfloat16", chunk_rows=64)
            wnz_f, wsc_f32 = acl_pack_linear_int8_nz(w, scale_dtype="float32", chunk_rows=64)
            self.assertEqual(tuple(wnz.shape), (8, 8, 16, 32))
            self.assertTrue(np.array_equal(wnz.numpy(), wnz_f.numpy()))

            # Decode M=16 (W8A16 via mode="auto") and prefill M=96 (W8A8 via mode="auto")
            for m, expect_min_cos in ((16, 0.999), (96, 0.998)):
                x_np = rng.standard_normal((m, 128)).astype(np.float32) * 0.5
                x_jt = jt.array(x_np).bfloat16()
                ref = x_np @ w_np.T + b_np
                for kw in (
                    {"mode": "auto", "w8a16_max_m": 64},
                    {"mode": "w8a16_nz"},
                    {"mode": "w8a8_nz"},
                ):
                    y = acl_int8_linear_nz(x_jt, wnz, wsc_bf, 128, 256, bias=b, **kw)
                    jt.sync([y])
                    yn = y.float32().numpy()
                    cos = float(np.sum(yn * ref) / (np.linalg.norm(yn) * np.linalg.norm(ref)))
                    self.assertGreater(cos, expect_min_cos)

            # Float32 scale auto-routes cleanly to W8A8 even at small M
            x_small_np = rng.standard_normal((4, 128)).astype(np.float32) * 0.5
            x_small = jt.array(x_small_np).bfloat16()
            y_f32sc = acl_int8_linear_nz(x_small, wnz_f, wsc_f32, 128, 256, mode="auto")
            jt.sync([y_f32sc])
            yf_np = y_f32sc.float32().numpy()
            ref_small = x_small_np @ w_np.T
            self.assertEqual(tuple(yf_np.shape), (4, 256))
            self.assertTrue(np.isfinite(yf_np).all())
            self.assertGreater(float(np.sum(yf_np * ref_small) / (np.linalg.norm(yf_np) * np.linalg.norm(ref_small))), 0.998)
            self.assertLess(float(np.linalg.norm(yf_np - ref_small) / np.linalg.norm(ref_small)), 0.05)

            # 1D, 3D non-contiguous + empty batch with full numerical parity
            x1_np = rng.standard_normal((128,)).astype(np.float32) * 0.5
            x1_lin = jt.array(x1_np).bfloat16()
            y1 = acl_int8_linear_nz(x1_lin, wnz, wsc_bf, 128, 256, bias=b)
            jt.sync([y1])
            y1_np = y1.float32().numpy()
            ref1 = x1_np @ w_np.T + b_np
            self.assertEqual(tuple(y1_np.shape), (256,))
            self.assertTrue(np.isfinite(y1_np).all())
            self.assertGreater(float(np.sum(y1_np * ref1) / (np.linalg.norm(y1_np) * np.linalg.norm(ref1))), 0.999)
            self.assertLess(float(np.linalg.norm(y1_np - ref1) / np.linalg.norm(ref1)), 0.04)

            x3_raw = rng.standard_normal((2, 4, 128)).astype(np.float32) * 0.5
            x3_lin = jt.array(x3_raw).bfloat16().transpose(0, 1)  # non-contiguous [4, 2, 128]
            y3 = acl_int8_linear_nz(x3_lin, wnz, wsc_bf, 128, 256)
            jt.sync([y3])
            y3_np = y3.float32().numpy()
            ref3 = x3_raw.transpose(1, 0, 2) @ w_np.T
            self.assertEqual(tuple(y3_np.shape), (4, 2, 256))
            self.assertTrue(np.isfinite(y3_np).all())
            self.assertGreater(float(np.sum(y3_np * ref3) / (np.linalg.norm(y3_np) * np.linalg.norm(ref3))), 0.999)
            self.assertLess(float(np.linalg.norm(y3_np - ref3) / np.linalg.norm(ref3)), 0.04)

            y_empty = acl_int8_linear_nz(jt.empty((0, 128), dtype="bfloat16"), wnz, wsc_bf, 128, 256, bias=b)
            self.assertEqual(tuple(y_empty.shape), (0, 256))

    def test_capture_step_replay(self):
        _require_acl_910b_quant()
        from jittor._runtime.step_capture import capture_step
        from jittor.kernels import acl_int8_linear_nz, acl_pack_linear_int8_nz

        rng = np.random.default_rng(13)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            w_np = rng.standard_normal((128, 128)).astype(np.float32) * 0.05
            wnz, wsc = acl_pack_linear_int8_nz(jt.array(w_np).bfloat16())
            for mode in ("w8a16_nz", "w8a8_nz"):
                x_np = rng.standard_normal((8, 128)).astype(np.float32) * 0.5
                x_buf = jt.array(x_np).bfloat16()
                jt.sync([x_buf])
                fn = capture_step(
                    lambda inp, _m=mode: acl_int8_linear_nz(inp, wnz, wsc, 128, 128, mode=_m),
                    record_delay=0,
                )
                y0 = fn(x_buf)
                jt.sync([y0])
                y0_np = y0.float32().numpy().copy()
                y1 = fn(x_buf)
                jt.sync([y1])
                y2 = fn(x_buf)
                jt.sync([y2])
                y2_np = y2.float32().numpy().copy()
                self.assertEqual(fn.stats["captured"], 1)
                self.assertGreaterEqual(fn.stats["graph"], 1)
                graph_before = fn.stats["graph"]
                self.assertEqual(float(np.max(np.abs(y2_np - y0_np))), 0.0)

                # Independent random input proves graph replay reads updated x_buf (not stale output)
                x_new_np = rng.standard_normal((8, 128)).astype(np.float32) * 0.5
                x_buf.assign(jt.array(x_new_np).bfloat16())
                jt.sync([x_buf])
                y3 = fn(x_buf)
                jt.sync([y3])
                self.assertEqual(fn.stats["graph"], graph_before + 1)
                ref3 = x_new_np @ w_np.T
                y3n = y3.float32().numpy()
                self.assertTrue(np.isfinite(y3n).all())
                cos3 = float(np.sum(y3n * ref3) / (np.linalg.norm(y3n) * np.linalg.norm(ref3)))
                rel3 = float(np.linalg.norm(y3n - ref3) / np.linalg.norm(ref3))
                self.assertGreater(cos3, 0.998)
                self.assertLess(rel3, 0.05)
                self.assertGreater(float(np.linalg.norm(y3n - y0_np) / np.linalg.norm(y0_np)), 0.5)


if __name__ == "__main__":
    unittest.main()
