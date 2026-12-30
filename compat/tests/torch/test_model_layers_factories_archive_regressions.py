"""Regression tests for LeakyReLU positional inplace, Conv3d device/dtype kwargs,
NestedTensor.to_padded_tensor autograd, Transformer bias=False LayerNorms,
circular negative F.pad, torch.full scalar dtype inference, multinomial small-weight
without-replacement sampling, PyTorch ZIP shared storage, and OptimizedModule setattr.
"""

import io
import pickle
import unittest
import zipfile

import numpy as np

import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


def _devices():
    return ("cpu", "cuda") if jt.has_cuda else ("cpu",)


def _build_synthetic_torch_zip_shared_views(numel=6):
    """Create a minimal PyTorch ZIP checkpoint containing (base, base[:, 1]) sharing storage."""
    arr = np.arange(6, dtype=np.float32)

    class _FakeStorage:
        pass

    class _FakeRebuild:
        def __init__(self, key, offset, size, stride):
            self.key = key
            self.offset = offset
            self.size = size
            self.stride = stride

    class _Pickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, _FakeStorage):
                # Emit ('storage', torch.FloatStorage, '0', 'cpu', 6)
                return ("storage", _FloatStorageRef(), "0", "cpu", 6)
            return None

    # Build pickle bytes manually using torch._utils._rebuild_tensor_v2 protocol
    import types
    fake_utils = types.ModuleType("torch._utils")

    def _rebuild_tensor_v2(*args):
        raise RuntimeError("placeholder")

    _rebuild_tensor_v2.__module__ = "torch._utils"
    fake_utils._rebuild_tensor_v2 = _rebuild_tensor_v2

    class _FloatStorageRef:
        def __reduce__(self):
            return (getattr, (torch, "FloatStorage"))

    # Use a tiny custom pickler that writes standard PyTorch ZIP persistent storage refs.
    class _TorchZipPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, _FakeStorage):
                return ("storage", _StorageGlobal(), "0", "cpu", 6)
            return None

        def reducer_override(self, obj):
            if isinstance(obj, _FakeRebuild):
                return (_RebuildGlobal(), (obj.key, obj.offset, obj.size, obj.stride, False, None))
            return NotImplemented

    # Simpler: hand-craft pickle opcodes with pickletools/standard globals via custom FindClass?
    # Even simpler: emit with GLOBAL opcodes directly!
    # Protocol 2 bytes for: (_rebuild_tensor_v2(storage, 0, (2,3), (3,1), False, None),
    #                        _rebuild_tensor_v2(storage, 1, (2,), (3,), False, None))
    p = bytearray()
    p += b"\x80\x02"  # PROTO 2
    # First tensor: _rebuild_tensor_v2(storage, 0, (2, 3), (3, 1), False, None)
    p += b"ctorch._utils\n_rebuild_tensor_v2\n"
    p += b"q\x00"  # BINPUT 0 (rebuild fn)
    p += b"("      # MARK args tuple for first call
    # Build storage persistent_id tuple: ('storage', torch.FloatStorage, '0', 'cpu', 6)
    p += b"(X\x07\x00\x00\x00storage"
    p += b"ctorch\nFloatStorage\n"
    p += b"X\x01\x00\x00\x000"
    p += b"X\x03\x00\x00\x00cpu"
    p += pickle.dumps(numel, protocol=2)[2:-1] + b"tQ"  # TUPLE, BINPERSID -> storage object
    p += b"q\x01"    # BINPUT 1 (shared storage)
    # offset=0, size=(2,3), stride=(3,1), requires_grad=False, hooks=None
    p += b"K\x00(K\x02K\x03t(K\x03K\x01t\x89NtR"
    # Second tensor: _rebuild_tensor_v2(storage, 1, (2,), (3,), False, None)
    p += b"h\x00(h\x01"
    p += b"K\x01(K\x02t(K\x03t\x89NtR"
    # 2-tuple of both tensors + STOP
    p += b"\x86."

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", bytes(p))
        zf.writestr("archive/data/0", arr.tobytes())
    buf.seek(0)
    return buf


class TestModelLayersFactoriesArchiveRegressions(unittest.TestCase):
    def test_leaky_relu_positional_inplace_preserves_slope(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                x = torch.tensor([-2.0, 3.0], dtype=torch.float32, device=dev)
                out_mod = nn.LeakyReLU(0.2, True)(x)
                np.testing.assert_allclose(out_mod.cpu().numpy(), [-0.4, 3.0], atol=1e-6)

                out_fn = F.leaky_relu(x, 0.2, True)
                np.testing.assert_allclose(out_fn.cpu().numpy(), [-0.4, 3.0], atol=1e-6)

                out_kw = nn.LeakyReLU(negative_slope=0.2, inplace=True)(x)
                np.testing.assert_allclose(out_kw.cpu().numpy(), [-0.4, 3.0], atol=1e-6)

    def test_conv3d_accepts_device_and_dtype_kwargs(self):
        conv_cpu = nn.Conv3d(3, 8, (1, 2, 2), device="cpu", dtype=torch.bfloat16)
        self.assertEqual(conv_cpu.weight.dtype, torch.bfloat16)
        self.assertEqual(str(conv_cpu.weight.device), "cpu")

        if jt.has_cuda:
            with jt.flag_scope(use_cuda=1):
                conv_cuda = nn.Conv3d(3, 4, (1, 2, 2), device="cuda", dtype=torch.float16)
                self.assertEqual(conv_cuda.weight.dtype, torch.float16)
                self.assertTrue(str(conv_cuda.weight.device).startswith("cuda"))

    def test_nested_to_padded_tensor_preserves_gradients(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                values = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32, device=dev, requires_grad=True)
                offsets = torch.tensor([0, 1, 3], dtype=torch.int64, device=dev)
                nested = torch.nested.nested_tensor_from_jagged(values, offsets)
                padded = nested.to_padded_tensor(0.0)
                np.testing.assert_allclose(
                    padded.detach().cpu().numpy(),
                    [[[1.0], [0.0]], [[2.0], [3.0]]],
                    atol=1e-6,
                )
                (g,) = torch.autograd.grad(padded.sum() + values.sum(), values)
                np.testing.assert_allclose(g.cpu().numpy(), [[2.0], [2.0], [2.0]], atol=1e-6)

    def test_transformer_bias_false_omits_layernorm_biases(self):
        enc = nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, bias=False)
        enc_keys = set(enc.state_dict().keys())
        self.assertNotIn("norm1.bias", enc_keys)
        self.assertNotIn("norm2.bias", enc_keys)

        dec = nn.TransformerDecoderLayer(8, 2, dim_feedforward=16, bias=False)
        dec_keys = set(dec.state_dict().keys())
        self.assertNotIn("norm1.bias", dec_keys)
        self.assertNotIn("norm2.bias", dec_keys)
        self.assertNotIn("norm3.bias", dec_keys)

        tr = nn.Transformer(d_model=8, nhead=2, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=16, bias=False)
        tr_keys = set(tr.state_dict().keys())
        self.assertNotIn("encoder.norm.bias", tr_keys)
        self.assertNotIn("decoder.norm.bias", tr_keys)

    def test_circular_pad_negative_padding_wraps_surviving_span(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                x = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], dtype=torch.float32, device=dev)
                out_lr = F.pad(x, (-1, 1), mode="circular")
                np.testing.assert_allclose(out_lr.cpu().numpy(), [[[2.0, 3.0, 4.0, 2.0]]], atol=1e-6)

                out_rl = F.pad(x, (1, -1), mode="circular")
                np.testing.assert_allclose(out_rl.cpu().numpy(), [[[3.0, 1.0, 2.0, 3.0]]], atol=1e-6)

    def test_torch_full_infers_scalar_dtype(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                t_int = torch.full((2,), 16_777_217, device=dev)
                self.assertEqual(t_int.dtype, torch.int64)
                np.testing.assert_array_equal(t_int.cpu().numpy(), np.array([16_777_217, 16_777_217], dtype=np.int64))

                t_bool = torch.full((3,), True, device=dev)
                self.assertEqual(t_bool.dtype, torch.bool)
                np.testing.assert_array_equal(t_bool.cpu().numpy(), np.array([True, True, True], dtype=bool))

                t_float = torch.full((2,), 1.5, device=dev)
                self.assertEqual(t_float.dtype, torch.float32)

    def test_multinomial_without_replacement_small_positive_weights(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                w = torch.tensor([[1.0, 1e-12, 2e-12]] * 600, dtype=torch.float32, device=dev)
                gen = torch.Generator(device=dev).manual_seed(1234)
                idx = torch.multinomial(w, 2, replacement=False, generator=gen).cpu().numpy()
                # First draw should almost always be 0; second draw should favor index 2 over 1 (~2:1).
                self.assertTrue(np.all(idx[:, 0] == 0))
                second = idx[:, 1]
                count_2 = int(np.sum(second == 2))
                count_1 = int(np.sum(second == 1))
                self.assertGreater(count_2, count_1)
                self.assertGreater(count_2, 320)

    def test_pytorch_zip_checkpoint_rejects_fractional_storage_size(self):
        buf = _build_synthetic_torch_zip_shared_views(numel=6.5)
        with self.assertRaisesRegex(pickle.UnpicklingError, "storage size"):
            torch.load(buf, map_location="cpu", weights_only=True)

    def test_pytorch_zip_checkpoint_preserves_shared_storage(self):
        for map_loc in ("cpu", "cuda") if jt.has_cuda else ("cpu",):
            buf = _build_synthetic_torch_zip_shared_views()
            a, col = torch.load(buf, map_location=map_loc, weights_only=True)
            np.testing.assert_allclose(a.cpu().numpy(), [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], atol=1e-6)
            np.testing.assert_allclose(col.cpu().numpy(), [1.0, 4.0], atol=1e-6)
            col.fill_(99.0)
            np.testing.assert_allclose(a.cpu().numpy(), [[0.0, 99.0, 2.0], [3.0, 99.0, 5.0]], atol=1e-6)

    def test_torch_compile_forwards_parameter_attribute_assignments(self):
        lin = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            lin.weight.fill_(1.0)
        compiled = torch.compile(lin, mode="reduce-overhead")
        x = torch.ones((1, 1), dtype=torch.float32)
        self.assertAlmostEqual(float(compiled(x).item()), 1.0, places=5)

        compiled.weight = nn.Parameter(torch.tensor([[3.0]], dtype=torch.float32))
        self.assertAlmostEqual(float(compiled(x).item()), 3.0, places=5)
        with torch.no_grad():
            self.assertAlmostEqual(float(compiled(x).item()), 3.0, places=5)


if __name__ == "__main__":
    unittest.main()
