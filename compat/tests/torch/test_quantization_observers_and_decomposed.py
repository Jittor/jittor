"""Tests for NonDynamicallyQuantizableLinear, AO observers, and quantized_decomposed ops."""
import math
import pickle
import unittest

import numpy as np
import jittor as jt
import torch
from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver
from torch.ao.quantization.fx import _decomposed
from torch.ao.quantization.fx._decomposed import quantized_decomposed_lib
from torch.nn.modules.linear import NonDynamicallyQuantizableLinear

from jittor._runtime.fallback import forbid_backend_fallbacks


class TestQuantizationCompat(unittest.TestCase):
    def test_qschemes_and_non_dynamically_quantizable_linear(self):
        for name in (
            "per_tensor_affine",
            "per_tensor_symmetric",
            "per_channel_affine",
            "per_channel_symmetric",
            "per_channel_affine_float_qparams",
        ):
            qs = getattr(torch, name)
            self.assertIsInstance(qs, torch.qscheme)
            self.assertIs(pickle.loads(pickle.dumps(qs)), qs)
            self.assertEqual(repr(qs), "torch." + name)

        self.assertTrue(issubclass(NonDynamicallyQuantizableLinear, torch.nn.Linear))
        layer = NonDynamicallyQuantizableLinear(4, 3)
        out = layer(torch.randn(2, 4))
        self.assertEqual(tuple(out.shape), (2, 3))
        self.assertIsNotNone(quantized_decomposed_lib)

    def test_torchao_import_surfaces(self):
        from torch._subclasses.fake_tensor import is_fake
        from torch.distributed.tensor.experimental import local_map, register_sharding

        self.assertEqual(int(torch.nn.functional.SwizzleType.NO_SWIZZLE), 0)
        self.assertEqual(int(torch.nn.functional.SwizzleType.SWIZZLE_32_4_4), 1)
        self.assertEqual(int(torch.nn.functional.SwizzleType.SWIZZLE_128B), 2)
        self.assertFalse(is_fake(torch.zeros(2)))
        fn = lambda x: x + 1
        self.assertIs(torch._dynamo.nonstrict_trace(fn), fn)
        self.assertIs(torch._dynamo.nonstrict_trace()(fn), fn)
        self.assertIs(register_sharding("op")(fn), fn)
        self.assertIs(local_map(fn), fn)
        self.assertIs(local_map(out_placements=None)(fn), fn)

    def test_observer_construction_validation_contract(self):
        # #19343: construction-time validation matrix matching PyTorch 2.11
        with self.assertRaisesRegex(AssertionError, "Used-specified quantization range must include 0"):
            MinMaxObserver(quant_min=10, quant_max=100)
        with self.assertRaisesRegex(AssertionError, "qmin must be strictly less than qmax"):
            MinMaxObserver(quant_min=0, quant_max=0)

        oob = MinMaxObserver(quant_min=-1, quant_max=300)
        self.assertEqual((oob.quant_min, oob.quant_max), (-1, 300))

        with self.assertRaisesRegex(NotImplementedError, "MinMaxObserver's qscheme only support"):
            MinMaxObserver(qscheme=123)
        with self.assertRaisesRegex(NotImplementedError, "MinMaxObserver's qscheme only support"):
            MinMaxObserver(qscheme=torch.per_channel_affine)
        with self.assertRaisesRegex(NotImplementedError, "PerChannelMinMaxObserver's qscheme only support"):
            PerChannelMinMaxObserver(qscheme=torch.per_tensor_affine)
        with self.assertRaisesRegex(NotImplementedError, "doesn't support dynamic quantization"):
            PerChannelMinMaxObserver(is_dynamic=True)
        with self.assertRaisesRegex(NotImplementedError, "Cannot reduce range for symmetric quantization for quint8"):
            MinMaxObserver(qscheme=torch.per_tensor_symmetric, dtype=torch.quint8, reduce_range=True)
        with self.assertRaisesRegex(NotImplementedError, "Cannot reduce range for symmetric quantization for quint8"):
            PerChannelMinMaxObserver(qscheme=torch.per_channel_symmetric, dtype=torch.quint8, reduce_range=True)

        u16_obs = MinMaxObserver(qscheme=torch.per_tensor_symmetric, dtype=torch.uint16)
        self.assertEqual(u16_obs.dtype, torch.uint16)
        self.assertEqual((u16_obs.quant_min, u16_obs.quant_max), (0, 65535))

        for bad_dt in (torch.float32, None):
            with self.assertRaisesRegex(AssertionError, "Default Observer only works for"):
                MinMaxObserver(qscheme=torch.per_tensor_affine, dtype=bad_dt)

    def _verify_observers_and_ops(self, device):
        qd = torch.ops.quantized_decomposed
        eps = float(torch.finfo(torch.float32).eps)

        # #19343: buffer registration, initial state, affine int32 zero_point, reset, NaN
        init_obs = MinMaxObserver(qscheme=torch.per_tensor_affine, dtype=torch.quint8).to(device)
        self.assertEqual(dict(init_obs.named_parameters()), {})
        self.assertEqual(set(dict(init_obs.named_buffers()).keys()), {"eps", "min_val", "max_val"})
        self.assertEqual(tuple(init_obs.min_val.shape), ())
        self.assertEqual(tuple(init_obs.max_val.shape), ())
        self.assertEqual(float(init_obs.min_val.item()), float("inf"))
        self.assertEqual(float(init_obs.max_val.item()), float("-inf"))
        s_init, zp_init = init_obs.calculate_qparams()
        self.assertEqual((s_init.dtype, tuple(s_init.shape), s_init.cpu().tolist()), (torch.float32, (1,), [1.0]))
        self.assertEqual((zp_init.dtype, tuple(zp_init.shape), zp_init.cpu().tolist()), (torch.int64, (1,), [0]))

        init_f16 = MinMaxObserver(factory_kwargs={"dtype": torch.float16, "device": device})
        s_f16_init, zp_f16_init = init_f16.calculate_qparams()
        self.assertEqual(s_f16_init.dtype, torch.float32)
        self.assertEqual(zp_f16_init.dtype, torch.int64)

        x_obs = torch.tensor([-1.5, 0.0, 2.5], dtype=torch.float32, device=device)
        ret_x = init_obs(x_obs)
        self.assertIs(ret_x, x_obs)
        s_aff, zp_aff = init_obs.calculate_qparams()
        self.assertEqual(s_aff.dtype, torch.float32)
        self.assertEqual(zp_aff.dtype, torch.int32)
        self.assertAlmostEqual(float(s_aff.item()), 4.0 / 255.0, places=7)
        self.assertEqual(zp_aff.cpu().tolist(), [96])
        init_obs(torch.tensor([-3.0, 1.0], dtype=torch.float32, device=device))
        self.assertEqual(float(init_obs.min_val.item()), -3.0)
        self.assertEqual(float(init_obs.max_val.item()), 2.5)
        init_obs.reset_min_max_vals()
        self.assertEqual(tuple(init_obs.min_val.shape), ())
        self.assertEqual(float(init_obs.min_val.item()), float("inf"))
        self.assertEqual(float(init_obs.max_val.item()), float("-inf"))

        pc_aff = PerChannelMinMaxObserver(ch_axis=0).to(device)
        pc_aff(torch.tensor([[-1.0, -2.0], [2.0, 3.0]], dtype=torch.float32, device=device))
        s_pca, zp_pca = pc_aff.calculate_qparams()
        self.assertEqual(s_pca.dtype, torch.float32)
        self.assertEqual(zp_pca.dtype, torch.int32)
        self.assertEqual(zp_pca.cpu().tolist(), [255, 0])
        np.testing.assert_allclose(s_pca.cpu().numpy(), np.array([2.0 / 255.0, 3.0 / 255.0], dtype=np.float32), rtol=1e-6)
        pc_aff.reset_min_max_vals()
        self.assertEqual((tuple(pc_aff.min_val.shape), tuple(pc_aff.max_val.shape)), ((0,), (0,)))

        u16_sym_obs = MinMaxObserver(qscheme=torch.per_tensor_symmetric, dtype=torch.uint16).to(device)
        u16_sym_obs(x_obs)
        s_u16o, zp_u16o = u16_sym_obs.calculate_qparams()
        self.assertEqual((zp_u16o.dtype, zp_u16o.cpu().tolist()), (torch.int64, [32768]))

        nan_obs = MinMaxObserver().to(device)
        nan_obs(torch.tensor([float("nan"), 1.0], dtype=torch.float32, device=device))
        s_nan_o, zp_nan_o = nan_obs.calculate_qparams()
        self.assertTrue(math.isnan(float(s_nan_o.item())))
        self.assertEqual((zp_nan_o.dtype, zp_nan_o.cpu().tolist()), (torch.int32, [0]))

        # Existing observer + decomposed flow
        torch.manual_seed(42)
        w16 = torch.randn(8, 16, device=device).to(torch.float16)
        obs = PerChannelMinMaxObserver(
            ch_axis=0,
            qscheme=torch.per_channel_symmetric,
            quant_min=-8,
            quant_max=7,
            factory_kwargs={"dtype": torch.float16, "device": device},
        )
        obs(w16)
        scale_obs, zp_obs = obs.calculate_qparams()
        self.assertEqual(scale_obs.dtype, torch.float16)
        self.assertEqual(scale_obs.device.type, device)
        self.assertEqual(tuple(scale_obs.shape), (8,))
        self.assertEqual(zp_obs.dtype, torch.int64)

        mm_obs = MinMaxObserver(qscheme=torch.per_tensor_affine, dtype=torch.quint8).to(device)
        x = torch.randn(6, 8, dtype=torch.float32, device=device)
        mm_obs(x)
        s_mm, zp_mm = mm_obs.calculate_qparams()
        self.assertEqual(tuple(s_mm.shape), (1,))
        self.assertEqual(s_mm.device.type, device)
        self.assertEqual(zp_mm.dtype, torch.int32)

        # #19370: choose_qparams / choose_qparams_symmetric numeric parity
        s_u16, zp_u16 = qd.choose_qparams_symmetric(x_obs, 0, 65535, eps, torch.uint16)
        self.assertEqual(zp_u16.cpu().tolist(), [0])
        self.assertAlmostEqual(float(s_u16.item()), 7.629510946571827e-05, places=12)

        s_bf16, zp_bf16 = qd.choose_qparams(x_obs.bfloat16(), 0, 255, eps, torch.uint8)
        self.assertEqual(s_bf16.cpu().tolist(), [0.0157470703125])
        self.assertEqual(zp_bf16.cpu().tolist(), [95])

        s_fp16, zp_fp16 = qd.choose_qparams(
            torch.tensor([-7.0, 0.0, 3.0], device=device).half(), 0, 255, eps, torch.uint8
        )
        self.assertEqual(s_fp16.cpu().tolist(), [0.039215087890625])
        self.assertEqual(zp_fp16.cpu().tolist(), [179])

        s_nan_a, zp_nan_a = qd.choose_qparams(
            torch.tensor([float("nan"), 1.0], device=device), 0, 255, eps, torch.uint8
        )
        self.assertTrue(math.isnan(float(s_nan_a.item())))
        self.assertEqual(zp_nan_a.cpu().tolist(), [0])

        s_nan_s, zp_nan_s = qd.choose_qparams_symmetric(
            torch.tensor([float("nan"), 1.0], device=device), -128, 127, eps, torch.int8
        )
        self.assertTrue(math.isnan(float(s_nan_s.item())))
        self.assertEqual(zp_nan_s.cpu().tolist(), [0])

        # #19369: choose_qparams / choose_qparams_symmetric validation matrix
        with self.assertRaisesRegex(AssertionError, "Used-specified quantization range must include 0"):
            qd.choose_qparams(x_obs, 1, 255, eps, torch.uint8)
        with self.assertRaisesRegex(AssertionError, "Used-specified quantization range must include 0"):
            qd.choose_qparams(x_obs, 5, 5, eps, torch.uint8)
        with self.assertRaisesRegex(AssertionError, "qmin must be strictly less than qmax"):
            qd.choose_qparams(x_obs, 0, 0, eps, torch.uint8)

        s_neg, zp_neg = qd.choose_qparams(x_obs, -10, 100, eps, torch.uint8)
        self.assertAlmostEqual(float(s_neg.item()), 0.036363635212183, places=12)
        self.assertEqual(zp_neg.cpu().tolist(), [31])

        s_hi, zp_hi = qd.choose_qparams(x_obs, 0, 300, eps, torch.uint8)
        self.assertAlmostEqual(float(s_hi.item()), 0.013333333656191826, places=12)
        self.assertEqual(zp_hi.cpu().tolist(), [112])

        for bad_qdt in (torch.qint8, torch.quint8, torch.qint32):
            with self.assertRaisesRegex(AssertionError, "Expecting target dtype to be one of"):
                qd.choose_qparams(x_obs, -128, 127, eps, bad_qdt)
            with self.assertRaisesRegex(AssertionError, "Expecting target dtype to be one of"):
                qd.choose_qparams_symmetric(x_obs, -128, 127, eps, bad_qdt)

        s_f8, zp_f8 = qd.choose_qparams(x_obs, -448, 448, eps, torch.float8_e4m3fn)
        self.assertAlmostEqual(float(s_f8.item()), 0.004464285913854837, places=12)
        self.assertEqual(zp_f8.cpu().tolist(), [-112])
        s_f8_sym, zp_f8_sym = qd.choose_qparams_symmetric(x_obs, -57344, 57344, eps, torch.float8_e5m2)
        self.assertEqual(zp_f8_sym.cpu().tolist(), [0])
        self.assertGreater(float(s_f8_sym.item()), 0.0)

        scale_a, zp_a = qd.choose_qparams(x, -128, 127, eps, torch.int8)
        self.assertEqual((scale_a.dtype, zp_a.dtype, scale_a.device.type), (torch.float64, torch.int64, device))
        scale_s, zp_s = qd.choose_qparams_symmetric(x, -128, 127, eps, torch.int8)
        self.assertEqual((int(zp_s.item()), scale_s.device.type), (0, device))
        scale_tok, zp_tok = qd.choose_qparams_per_token_asymmetric(x, torch.int8)
        self.assertEqual((tuple(scale_tok.shape), tuple(zp_tok.shape)), ((6, 1), (6, 1)))
        self.assertEqual((scale_tok.dtype, zp_tok.dtype), (torch.float64, torch.int64))

        # #19371: .default, .tensor single-element assertion, .tensor2, and per_channel_group required args
        q_t = qd.quantize_per_tensor.default(x, float(scale_a.item()), int(zp_a.item()), -128, 127, torch.int8)
        dq_t = qd.dequantize_per_tensor.default(
            q_t, float(scale_a.item()), int(zp_a.item()), -128, 127, torch.int8, out_dtype=torch.float32
        )
        self.assertEqual((q_t.dtype, dq_t.dtype, q_t.device.type), (torch.int8, torch.float32, device))
        self.assertLess(float((x - dq_t).abs().max().item()), float(scale_a.item()) + 1e-4)

        q_t2 = qd.quantize_per_tensor.tensor(x, scale_a, zp_a, -128, 127, torch.int8)
        np.testing.assert_array_equal(q_t.cpu().numpy(), q_t2.cpu().numpy())

        x_pt = torch.tensor([-1.0, 0.0, 2.0], device=device)
        q8_pt = torch.tensor([10, 20, 30], dtype=torch.uint8, device=device)
        with self.assertRaisesRegex(AssertionError, "Expecting scale tensor to be one element, but received : 3"):
            qd.quantize_per_tensor.tensor(
                x_pt, torch.tensor([0.1, 0.2, 0.3], device=device), torch.tensor(0, device=device), 0, 255, torch.uint8
            )
        with self.assertRaisesRegex(AssertionError, "Expecting zero_point tensor to be one element, but received : 3"):
            qd.dequantize_per_tensor.tensor(
                q8_pt, torch.tensor(0.1, device=device), torch.tensor([0, 1, 2], device=device), 0, 255, torch.uint8
            )
        with self.assertRaisesRegex(AssertionError, "Expecting zero_point tensor to be one element, but received : 2"):
            qd.quantize_per_tensor.tensor2(
                x_pt,
                torch.tensor([0.1, 0.2], device=device),
                torch.tensor([0, 1], device=device),
                torch.tensor(0, device=device),
                torch.tensor(255, device=device),
                torch.uint8,
            )

        qt2_out = qd.quantize_per_tensor.tensor2(
            x_pt,
            torch.tensor(0.02, device=device),
            torch.tensor(128, device=device),
            torch.tensor(0, device=device),
            torch.tensor(255, device=device),
            torch.uint8,
        )
        self.assertEqual((qt2_out.dtype, qt2_out.cpu().tolist()), (torch.uint8, [78, 128, 228]))
        dqt2_out = qd.dequantize_per_tensor.tensor2(
            q8_pt,
            torch.tensor(0.1, device=device),
            torch.tensor(0, device=device),
            torch.tensor(0, device=device),
            torch.tensor(255, device=device),
            torch.uint8,
        )
        self.assertEqual((dqt2_out.dtype, dqt2_out.cpu().tolist()), (torch.float32, [1.0, 2.0, 3.0]))
        self.assertTrue(hasattr(_decomposed, "quantize_per_tensor_tensor2"))
        self.assertTrue(hasattr(_decomposed, "dequantize_per_tensor_tensor2"))

        # #19368: quantize_per_channel / dequantize_per_channel float64 precision, out_dtype promotion, len-1 broadcast
        x64 = torch.tensor([[0.15, 0.35, 0.55, 0.75, -0.15, 0.25]], dtype=torch.float32, device=device)
        q64 = qd.quantize_per_channel(
            x64,
            torch.tensor([0.1], dtype=torch.float64, device=device),
            torch.tensor([128], device=device),
            0,
            0,
            255,
            torch.uint8,
        )
        self.assertEqual(q64.cpu().tolist(), [[130, 131, 134, 136, 126, 130]])

        dq_f32_to_f64 = qd.dequantize_per_channel(
            torch.tensor([[200, 10], [20, 30]], dtype=torch.uint8, device=device),
            torch.tensor([0.1, 0.3], dtype=torch.float32, device=device),
            torch.tensor([0, 48], device=device),
            0,
            0,
            255,
            torch.uint8,
            out_dtype=torch.float64,
        )
        self.assertEqual(dq_f32_to_f64.dtype, torch.float64)
        self.assertEqual(dq_f32_to_f64.cpu().tolist(), [[20.0, 1.0], [-8.40000057220459, -5.400000095367432]])

        dq_f64_to_f32 = qd.dequantize_per_channel(
            torch.tensor([[165, 0], [117, 77]], dtype=torch.uint8, device=device),
            torch.tensor([0.3, 0.3], dtype=torch.float64, device=device),
            torch.tensor([48, 0], device=device),
            0,
            0,
            255,
            torch.uint8,
            out_dtype=torch.float32,
        )
        self.assertEqual(dq_f64_to_f32.dtype, torch.float32)
        self.assertEqual(
            dq_f64_to_f32.cpu().tolist(),
            [[35.099998474121094, -14.399999618530273], [35.099998474121094, 23.100000381469727]],
        )

        x3 = torch.tensor([[-1.0, 0.5, 2.0], [3.0, -2.0, 0.0]], device=device)
        q_bcast = qd.quantize_per_channel(
            x3, torch.tensor([0.1], device=device), torch.tensor([0], device=device), 1, 0, 255, torch.uint8
        )
        self.assertEqual(q_bcast.cpu().tolist(), [[0, 5, 20], [30, 0, 0]])
        dq_bcast = qd.dequantize_per_channel(
            torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.uint8, device=device),
            torch.tensor([0.1], device=device),
            torch.tensor([0], device=device),
            1,
            0,
            255,
            torch.uint8,
        )
        self.assertEqual(dq_bcast.cpu().tolist(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        with self.assertRaisesRegex(RuntimeError, "must match the size of tensor b"):
            qd.quantize_per_channel(
                x3, torch.tensor([0.1, 0.2], device=device), torch.tensor([0, 0], device=device), 1, 0, 255, torch.uint8
            )

        scales_c = torch.full((8,), 0.05, dtype=torch.float32, device=device)
        zps_c = torch.zeros((8,), dtype=torch.int64, device=device)
        q_c = qd.quantize_per_channel(x, scales_c, zps_c, 1, -128, 127, torch.int8)
        dq_c = qd.dequantize_per_channel(
            q_c, scales_c, zps_c, 1, -128, 127, torch.int8, out_dtype=torch.float32
        )
        self.assertEqual((tuple(dq_c.shape), dq_c.device.type), ((6, 8), device))
        self.assertLess(float((x - dq_c).abs().max().item()), 0.03)

        x4 = torch.randn(2, 2, 4, 6, dtype=torch.float32, device=device)
        s4 = torch.full((4,), 0.05, dtype=torch.float32, device=device)
        z4 = torch.zeros((4,), dtype=torch.int64, device=device)
        q4 = qd.quantize_per_channel(x4, s4, z4, 2, -128, 127, torch.int8)
        dq4 = qd.dequantize_per_channel(q4, s4, z4, 2, -128, 127, torch.int8, out_dtype=torch.float32)
        self.assertEqual(tuple(dq4.shape), (2, 2, 4, 6))

        # quantize / dequantize per channel group + required operator argument schema (#19371)
        with self.assertRaisesRegex(RuntimeError, "is missing value for argument 'group_size'"):
            qd.quantize_per_channel_group(
                torch.ones(1, 4, device=device),
                torch.tensor([0.1], device=device),
                torch.tensor([0], device=device),
                0,
                255,
                torch.uint8,
            )
        with self.assertRaisesRegex(RuntimeError, "is missing value for argument 'output_dtype'"):
            qd.dequantize_per_channel_group(
                torch.tensor([[10, 20, 30, 40]], dtype=torch.uint8, device=device),
                torch.tensor([0.1], device=device),
                torch.tensor([0], device=device),
                0,
                255,
                torch.uint8,
                4,
            )

        scales_g = torch.full((6, 2), 0.05, dtype=torch.float32, device=device)
        zps_g = torch.zeros((6, 2), dtype=torch.int32, device=device)
        q_g = qd.quantize_per_channel_group(x, scales_g, zps_g, -128, 127, torch.int8, 4)
        dq_g = qd.dequantize_per_channel_group(
            q_g, scales_g, zps_g, -128, 127, torch.int8, 4, output_dtype=torch.float32
        )
        self.assertEqual((q_g.dtype, tuple(dq_g.shape), dq_g.device.type), (torch.int8, (6, 8), device))
        self.assertLess(float((x - dq_g).abs().max().item()), 0.03)

        # unique along non-leading dim on 3D tensor (non-contiguous after transpose)
        u_in = torch.tensor([[[1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0]]], device=device)
        u_out = u_in.unique(dim=-1)
        self.assertEqual((tuple(u_out.shape), u_out.device.type), ((1, 2, 2), device))

    def test_observers_and_decomposed_ops_cpu(self):
        self._verify_observers_and_ops("cpu")

    @unittest.skipUnless(jt.has_cuda, "requires a real CUDA device")
    def test_observers_and_decomposed_ops_cuda(self):
        before = jt.core.backend_fallback_count()
        with jt.runtime.scope(use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
            self._verify_observers_and_ops("cuda")
        self.assertEqual(jt.core.backend_fallback_count() - before, 0)


if __name__ == "__main__":
    unittest.main()
