"""Tests for NonDynamicallyQuantizableLinear, AO observers, and quantized_decomposed ops."""
import pickle
import unittest

import numpy as np
import jittor as jt
import torch
from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver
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

    def _verify_observers_and_ops(self, device):
        torch.manual_seed(42)
        w16 = torch.randn(8, 16, device=device).to(torch.float16)
        obs = PerChannelMinMaxObserver(
            ch_axis=0,
            qscheme=torch.per_channel_symmetric,
            quant_min=-8,
            quant_max=7,
            factory_kwargs={"dtype": torch.float16},
        )
        obs(w16)
        scale_obs, zp_obs = obs.calculate_qparams()
        self.assertEqual(scale_obs.dtype, torch.float16)
        self.assertEqual(scale_obs.device.type, device)
        self.assertEqual(tuple(scale_obs.shape), (8,))
        self.assertEqual(zp_obs.dtype, torch.int64)

        mm_obs = MinMaxObserver(qscheme=torch.per_tensor_affine, dtype=torch.quint8)
        x = torch.randn(6, 8, dtype=torch.float32, device=device)
        mm_obs(x)
        s_mm, zp_mm = mm_obs.calculate_qparams()
        self.assertEqual(tuple(s_mm.shape), (1,))
        self.assertEqual(s_mm.device.type, device)

        # choose_qparams (asymmetric & symmetric)
        eps = float(torch.finfo(torch.float32).eps)
        scale_a, zp_a = torch.ops.quantized_decomposed.choose_qparams(x, -128, 127, eps, torch.int8)
        self.assertEqual(scale_a.dtype, torch.float64)
        self.assertEqual(zp_a.dtype, torch.int64)
        self.assertEqual(scale_a.device.type, device)

        scale_s, zp_s = torch.ops.quantized_decomposed.choose_qparams_symmetric(
            x, -128, 127, eps, torch.int8
        )
        self.assertEqual(int(zp_s.item()), 0)
        self.assertEqual(scale_s.device.type, device)

        scale_tok, zp_tok = torch.ops.quantized_decomposed.choose_qparams_per_token_asymmetric(
            x, torch.int8
        )
        self.assertEqual(tuple(scale_tok.shape), (6, 1))
        self.assertEqual(tuple(zp_tok.shape), (6, 1))
        self.assertEqual(scale_tok.dtype, torch.float64)
        self.assertEqual(zp_tok.dtype, torch.int64)

        # quantize / dequantize per tensor (.default & .tensor)
        q_t = torch.ops.quantized_decomposed.quantize_per_tensor.default(
            x, float(scale_a.item()), int(zp_a.item()), -128, 127, torch.int8
        )
        dq_t = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
            q_t, float(scale_a.item()), int(zp_a.item()), -128, 127, torch.int8, out_dtype=torch.float32
        )
        self.assertEqual(q_t.dtype, torch.int8)
        self.assertEqual(dq_t.dtype, torch.float32)
        self.assertEqual(q_t.device.type, device)
        self.assertLess(float((x - dq_t).abs().max().item()), float(scale_a.item()) + 1e-4)

        q_t2 = torch.ops.quantized_decomposed.quantize_per_tensor.tensor(
            x, scale_a, zp_a, -128, 127, torch.int8
        )
        np.testing.assert_array_equal(q_t.cpu().numpy(), q_t2.cpu().numpy())

        # quantize / dequantize per channel (axis=1 on 2D and axis=2 on 4D)
        scales_c = torch.full((8,), 0.05, dtype=torch.float32, device=device)
        zps_c = torch.zeros((8,), dtype=torch.int64, device=device)
        q_c = torch.ops.quantized_decomposed.quantize_per_channel(
            x, scales_c, zps_c, 1, -128, 127, torch.int8
        )
        dq_c = torch.ops.quantized_decomposed.dequantize_per_channel(
            q_c, scales_c, zps_c, 1, -128, 127, torch.int8, out_dtype=torch.float32
        )
        self.assertEqual(tuple(dq_c.shape), (6, 8))
        self.assertEqual(dq_c.device.type, device)
        self.assertLess(float((x - dq_c).abs().max().item()), 0.03)

        x4 = torch.randn(2, 2, 4, 6, dtype=torch.float32, device=device)
        s4 = torch.full((4,), 0.05, dtype=torch.float32, device=device)
        z4 = torch.zeros((4,), dtype=torch.int64, device=device)
        q4 = torch.ops.quantized_decomposed.quantize_per_channel(x4, s4, z4, 2, -128, 127, torch.int8)
        dq4 = torch.ops.quantized_decomposed.dequantize_per_channel(
            q4, s4, z4, 2, -128, 127, torch.int8, out_dtype=torch.float32
        )
        self.assertEqual(tuple(dq4.shape), (2, 2, 4, 6))

        # quantize / dequantize per channel group
        scales_g = torch.full((6, 2), 0.05, dtype=torch.float32, device=device)
        zps_g = torch.zeros((6, 2), dtype=torch.int32, device=device)
        q_g = torch.ops.quantized_decomposed.quantize_per_channel_group(
            x, scales_g, zps_g, -128, 127, torch.int8, 4
        )
        dq_g = torch.ops.quantized_decomposed.dequantize_per_channel_group(
            q_g, scales_g, zps_g, -128, 127, torch.int8, 4, output_dtype=torch.float32
        )
        self.assertEqual(q_g.dtype, torch.int8)
        self.assertEqual(tuple(dq_g.shape), (6, 8))
        self.assertEqual(dq_g.device.type, device)
        self.assertLess(float((x - dq_g).abs().max().item()), 0.03)

        # unique along non-leading dim on 3D tensor (non-contiguous after transpose)
        u_in = torch.tensor([[[1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0]]], device=device)
        u_out = u_in.unique(dim=-1)
        self.assertEqual(tuple(u_out.shape), (1, 2, 2))
        self.assertEqual(u_out.device.type, device)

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
