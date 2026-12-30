"""Regression tests for #19176, #19167, #19132, #19140, and #19131."""
import unittest

import jittor as jt
import numpy as np
import torch

from _helpers import capability as _test_capability

_DEVICES = ["cpu"] + (["cuda"] if _test_capability.check_accelerator("cuda", backend=jt).enabled else [])


class TestTensorOpsAndFftContracts(unittest.TestCase):
    def test_mixed_dtype_matmul_family_raises_and_autocast_contracts(self):
        # Regression for #19176
        for dev in _DEVICES:
            with self.subTest(device=dev):
                a16 = torch.ones(2, 2, dtype=torch.float16, device=dev)
                b32 = torch.ones(2, 2, dtype=torch.float32, device=dev)
                ai32 = torch.ones(2, 2, dtype=torch.int32, device=dev)
                b16_3d = torch.ones(2, 2, 2, dtype=torch.float16, device=dev)
                b32_3d = torch.ones(2, 2, 2, dtype=torch.float32, device=dev)

                for fn in (
                    lambda: a16 @ b32,
                    lambda: torch.matmul(a16, b32),
                    lambda: a16.matmul(b32),
                    lambda: torch.matmul(ai32, b32),
                    lambda: torch.matmul(torch.ones(2, dtype=torch.float16, device=dev),
                                         torch.ones(2, dtype=torch.float32, device=dev)),
                    lambda: torch.bmm(b16_3d, b32_3d),
                    lambda: b16_3d.bmm(b32_3d),
                    lambda: torch.mm(a16, b32),
                    lambda: a16.mm(b32),
                    lambda: torch.addmm(b32, a16, b32),
                    lambda: torch.addmm(a16, b32, b32),
                    lambda: b32.addmm(a16, b32),
                    lambda: torch.baddbmm(b32_3d, b16_3d, b32_3d),
                    lambda: b32_3d.baddbmm(b16_3d, b32_3d),
                ):
                    with self.assertRaises(RuntimeError):
                        fn()

                if dev == "cuda":
                    out16 = torch.empty(2, 2, dtype=torch.float16, device=dev)
                    out32 = torch.empty(2, 2, dtype=torch.float32, device=dev)
                    out3d16 = torch.empty(2, 2, 2, dtype=torch.float16, device=dev)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        self.assertEqual((a16 @ b32).dtype, torch.float16)
                        self.assertEqual(torch.addmm(b32, a16, b32).dtype, torch.float16)
                        self.assertEqual(torch.addmm(b32, a16, b32, beta=0).dtype, torch.float16)
                        self.assertEqual(b32.addmm(a16, b32).dtype, torch.float16)
                        self.assertEqual(b32.addmm(a16, b32, beta=0).dtype, torch.float16)
                        self.assertEqual(torch.baddbmm(b32_3d, b16_3d, b32_3d).dtype, torch.float16)
                        self.assertEqual(torch.baddbmm(b32_3d, b16_3d, b32_3d, beta=0).dtype, torch.float16)
                        self.assertEqual(torch.matmul(b32, b32, out=out32).dtype, torch.float32)
                        with self.assertRaises(RuntimeError):
                            torch.matmul(a16, b32, out=out16)
                        with self.assertRaises(RuntimeError):
                            torch.matmul(a16, a16, out=out32)
                        with self.assertRaises(RuntimeError):
                            torch.mm(a16, b32, out=out16)
                        with self.assertRaises(RuntimeError):
                            torch.bmm(b16_3d, b32_3d, out=out3d16)
                        cpu_bias = torch.ones(2, 2, 2, dtype=torch.float32, device="cpu")
                        with self.assertRaises(RuntimeError):
                            torch.baddbmm(cpu_bias, b16_3d, b32_3d, beta=0)
                        with self.assertRaises(RuntimeError):
                            _ = ai32 @ b32
                        with self.assertRaises(RuntimeError):
                            _ = torch.ones(2, 2, dtype=torch.float16) @ torch.ones(2, 2, dtype=torch.float32)

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            ca = torch.ones(2, 2, dtype=torch.bfloat16)
            cb = torch.ones(2, 2, dtype=torch.float32)
            self.assertEqual((ca @ cb).dtype, torch.bfloat16)
            self.assertEqual(torch.addmm(cb, ca, cb).dtype, torch.bfloat16)

    def test_ordering_ops_dim0_contiguous_and_scalar_kthvalue(self):
        # Regression for #19167
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([[3.0, 1.0, 2.0], [1.0, 5.0, 0.0]], device=dev)
                for name, fn, flat_n in (
                    ("topk", lambda: x.topk(2, dim=0), 6),
                    ("kthvalue", lambda: x.kthvalue(1, dim=0), 3),
                    ("median", lambda: x.median(dim=0), 3),
                    ("mode", lambda: x.mode(dim=0), 3),
                ):
                    vals, idx = fn()
                    self.assertTrue(vals.is_contiguous(), f"{name} values not contiguous on {dev}")
                    self.assertTrue(idx.is_contiguous(), f"{name} indices not contiguous on {dev}")
                    self.assertEqual(tuple(vals.view(-1).shape), (flat_n,))
                    self.assertEqual(tuple(idx.view(-1).shape), (flat_n,))

                s = torch.tensor(3.5, device=dev)
                kv, ki = torch.kthvalue(s, 1)
                self.assertEqual(float(kv.item()), 3.5)
                self.assertEqual(int(ki.item()), 0)
                self.assertEqual(kv.device.type, dev)
                self.assertEqual(ki.device.type, dev)
                with self.assertRaises(RuntimeError):
                    torch.kthvalue(s, 2)
                with self.assertRaises(TypeError):
                    torch.kthvalue(s, 1.5)

    def test_indexing_narrow_and_squeeze_error_contracts(self):
        # Regression for #19132
        for dev in _DEVICES:
            with self.subTest(device=dev):
                a = torch.arange(4.0, device=dev)
                m = torch.arange(6.0, device=dev).reshape(2, 3)

                for bad_idx in (
                    1.0,
                    1.0 + 0.0j,
                    torch.tensor(1.0, device=dev),
                    torch.tensor([1.0], device=dev),
                    np.array([1.0], dtype=np.float32),
                    [1.0],
                    [(1.0,)],
                    [torch.tensor(1.0, device=dev)],
                    [np.array([1.0], dtype=np.float32)],
                ):
                    with self.assertRaises(IndexError):
                        _ = a[bad_idx]
                with self.assertRaises(IndexError):
                    _ = m[0, 1.0]
                with self.assertRaises(IndexError):
                    b = a.clone()
                    b[1.0] = 9.0

                with self.assertRaises(RuntimeError):
                    m.narrow(0, 2, 5)
                with self.assertRaises(RuntimeError):
                    m.narrow(0, 0, -1)
                with self.assertRaises(RuntimeError):
                    torch.narrow(m, 0, 2, 5)
                with self.assertRaises(IndexError):
                    m.narrow(0, -3, 1)
                with self.assertRaises(IndexError):
                    m.narrow(5, 0, 1)
                with self.assertRaises(RuntimeError):
                    torch.tensor(1.0, device=dev).narrow(0, 0, 1)
                with self.assertRaises(TypeError):
                    m.narrow(torch.tensor(0.0, device=dev), 0, 1)
                with self.assertRaises(TypeError):
                    m.narrow(True, 0, 1)
                with self.assertRaises(TypeError):
                    m.narrow(0, True, 1)
                with self.assertRaises(TypeError):
                    m.narrow(0, 0, torch.tensor(1.0, device=dev))
                with self.assertRaises(TypeError):
                    m.narrow(0, 0, True)
                with self.assertRaises(RuntimeError):
                    m.narrow(0, torch.tensor(1.0, device=dev), 1)
                with self.assertRaises(RuntimeError):
                    m.narrow(0, torch.tensor(True, device=dev), 1)
                with self.assertRaises(RuntimeError):
                    m.narrow(0, torch.tensor([0], device=dev), 1)
                empty_n = m.narrow(0, 2, 0)
                self.assertEqual(tuple(empty_n.shape), (0, 3))

                m3 = m.reshape(1, 2, 3)
                with self.assertRaises(IndexError):
                    m3.squeeze(5)
                with self.assertRaises(IndexError):
                    m3.squeeze(-4)
                with self.assertRaises(IndexError):
                    torch.squeeze(m3, 5)
                with self.assertRaises(RuntimeError):
                    m3.squeeze((0, -3))
                with self.assertRaises(TypeError):
                    torch.squeeze(m3, foo=1)
                with self.assertRaises(TypeError):
                    torch.squeeze(m3, 0, dim=0)
                with torch.no_grad(), self.assertRaises(TypeError):
                    m3.squeeze(0.0)
                with self.assertRaises(IndexError):
                    torch.tensor(1.0, device=dev).squeeze(1)
                self.assertEqual(tuple(torch.tensor(1.0, device=dev).squeeze(0).shape), ())

    def test_rfft_rejects_complex_and_fftfreq_defaults_to_cpu(self):
        # Regressions for #19140 and #19131
        for dev in _DEVICES:
            with self.subTest(device=dev):
                z = torch.complex(torch.ones(8, device=dev), torch.ones(8, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.fft.rfft(z)
                with self.assertRaises(RuntimeError):
                    torch.fft.rfft2(z.reshape(2, 4))
                with self.assertRaises(RuntimeError):
                    torch.fft.rfftn(z.reshape(2, 4))

        self.assertEqual(torch.fft.fftfreq(8).device.type, "cpu")
        self.assertEqual(torch.fft.rfftfreq(8).device.type, "cpu")
        self.assertEqual(torch.fft.fftfreq(8, device="cpu").device.type, "cpu")
        self.assertEqual(torch.fft.rfftfreq(8, device="cpu").device.type, "cpu")
        if "cuda" in _DEVICES:
            self.assertEqual(torch.fft.fftfreq(8, device="cuda").device.type, "cuda")
            self.assertEqual(torch.fft.rfftfreq(8, device="cuda").device.type, "cuda")


if __name__ == "__main__":
    unittest.main()
