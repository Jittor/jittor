"""Targeted CPU + CUDA tests for Tensor._make_wrapper_subclass and __torch_dispatch__."""
import copy
import pickle
import unittest

import jittor as jt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._higher_order_ops.out_dtype import out_dtype


_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


class _ScaledInt8Weight(torch.Tensor):
    """Minimal wrapper subclass mirroring TorchAO's two-layer dispatch contract."""

    def __new__(cls, qdata, scale, dtype):
        return torch.Tensor._make_wrapper_subclass(
            cls, qdata.shape, dtype=dtype, device=qdata.device, requires_grad=False
        )

    def __init__(self, qdata, scale, dtype):
        self.qdata = qdata
        self.scale = scale

    def __tensor_flatten__(self):
        return ["qdata", "scale"], {"dtype": self.dtype}

    @classmethod
    def __tensor_unflatten__(cls, tensor_data_dict, metadata, outer_size, outer_stride):
        return cls(tensor_data_dict["qdata"], tensor_data_dict["scale"], metadata["dtype"])

    def dequantize(self):
        return self.qdata.to(self.dtype) * self.scale.to(self.dtype)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is torch.Tensor.contiguous:
            self_t = args[0]
            return cls(self_t.qdata.contiguous(), self_t.scale.contiguous(), self_t.dtype)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs):
        aten = torch.ops.aten
        if func is aten.linear.default:
            x, w = args[0], args[1]
            bias = args[2] if len(args) > 2 else None
            return F.linear(x, w.dequantize(), bias)
        if func is aten.embedding.default:
            w, indices = args[0], args[1]
            return aten.embedding.default(w.dequantize(), indices, *args[2:], **kwargs)
        if func in (aten.detach.default, aten.clone.default, aten.alias.default):
            self_t = args[0]
            return cls(func(self_t.qdata), func(self_t.scale), self_t.dtype)
        if func is aten.copy_.default:
            dst, src = args[0], args[1]
            dst.qdata.copy_(src.qdata)
            dst.scale.copy_(src.scale)
            return dst
        if func is aten._to_copy.default:
            self_t = args[0]
            dev, dt, nb, _ = torch._C._nn._parse_to(*args[1:], **kwargs)
            target_dev = self_t.device if dev is None else dev
            target_dt = self_t.dtype if dt is None else dt
            return cls(
                self_t.qdata.to(device=target_dev, non_blocking=nb),
                self_t.scale.to(device=target_dev, non_blocking=nb),
                target_dt,
            )
        if func is aten.slice.Tensor:
            self_t, dim, start, end, step = args
            sq = aten.slice.Tensor(self_t.qdata, dim, start, end, step)
            ss = aten.slice.Tensor(self_t.scale, dim, start, end, step) if dim == 0 else self_t.scale
            return cls(sq, ss, self_t.dtype)
        if func is aten.select.int:
            self_t, dim, index = args
            sq = aten.select.int(self_t.qdata, dim, index)
            ss = aten.select.int(self_t.scale, dim, index) if dim == 0 else self_t.scale
            return cls(sq, ss, self_t.dtype)
        raise NotImplementedError("Unhandled op %r" % (func,))


def _positional_only_fixture(function):
    """Keep native positional-only binding without Python 3.8 source syntax."""
    code = function.__code__
    if hasattr(code, "co_posonlyargcount"):
        function.__code__ = code.replace(co_posonlyargcount=code.co_argcount)
        return function

    def positional(*args):
        return function(*args)

    return positional


class _PositionalUnflattenWrapper(torch.Tensor):
    """Wrapper subclass implementing positional-only __tensor_unflatten__."""

    def __new__(cls, inner):
        return torch.Tensor._make_wrapper_subclass(
            cls, inner.shape, dtype=inner.dtype, device=inner.device, requires_grad=False
        )

    def __init__(self, inner):
        self.inner = inner

    def __tensor_flatten__(self):
        return ["inner"], None

    @staticmethod
    @_positional_only_fixture
    def __tensor_unflatten__(inner, ctx, size, stride):
        return _PositionalUnflattenWrapper(inner["inner"])

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs):
        if func is torch.ops.aten.detach.default:
            return cls(args[0].inner.detach())
        raise NotImplementedError("Unhandled op %r" % (func,))


class TestWrapperSubclassAndDispatch(unittest.TestCase):
    def test_aten_overload_caching_and_identity(self):
        aten = torch.ops.aten
        self.assertIs(aten.linear.default, aten.linear.default)
        self.assertIs(aten.slice.Tensor, aten.slice.Tensor)
        self.assertIsNot(aten.slice.Tensor, aten.slice.default)
        table = {aten.linear.default: "lin", aten.slice.Tensor: "slice"}
        self.assertEqual(table[torch.ops.aten.linear.default], "lin")
        self.assertEqual(table[torch.ops.aten.slice.Tensor], "slice")

    def test_wrapper_subclass_lifecycle_linear_embedding_cpu_cuda(self):
        for dev in _DEVICES:
            qdata = torch.randint(-120, 120, (16, 32), dtype=torch.int8, device=dev)
            scale = torch.full((16, 1), 0.01, dtype=torch.float32, device=dev)
            w = _ScaledInt8Weight(qdata, scale, torch.float32)

            self.assertIsInstance(w, _ScaledInt8Weight)
            self.assertIsInstance(w, torch.Tensor)
            self.assertIsInstance(w, jt.Var)
            self.assertEqual(tuple(w.shape), (16, 32))
            self.assertEqual(w.ndim, 2)
            self.assertEqual(w.numel(), 16 * 32)
            self.assertEqual(w.dtype, torch.float32)
            self.assertEqual(w.device.type, dev)
            self.assertEqual(w.is_cuda, dev == "cuda")
            self.assertEqual(w.is_cpu, dev == "cpu")
            self.assertFalse(w.requires_grad)

            # nn.Parameter preserves subclass type while matching isinstance(..., nn.Parameter)
            p = nn.Parameter(w, requires_grad=False)
            self.assertIs(type(p), _ScaledInt8Weight)
            self.assertIsInstance(p, nn.Parameter)

            # nn.Linear with wrapper weight + bias
            lin = nn.Linear(32, 16).to(dev)
            lin.weight = p
            self.assertIn("weight", dict(lin.named_parameters()))
            x = torch.randn(4, 32, device=dev)
            out = lin(x)
            ref = F.linear(x, w.dequantize(), lin.bias)
            self.assertEqual(out.device.type, dev)
            np.testing.assert_allclose(out.detach().cpu().numpy(), ref.detach().cpu().numpy(), atol=1e-4)

            # Slice, select, clone, contiguous, copy_, deepcopy, pickle
            sliced = p[:6]
            self.assertIs(type(sliced), _ScaledInt8Weight)
            self.assertEqual(tuple(sliced.shape), (6, 32))
            row0 = p[0]
            self.assertIs(type(row0), _ScaledInt8Weight)
            self.assertEqual(tuple(row0.shape), (32,))

            cloned = p.clone()
            self.assertIs(type(cloned), _ScaledInt8Weight)
            cloned.copy_(p)
            contig = p.contiguous()
            self.assertIs(type(contig), _ScaledInt8Weight)

            copied = copy.deepcopy(lin)
            np.testing.assert_allclose(
                copied(x).detach().cpu().numpy(), out.detach().cpu().numpy(), atol=0.0
            )
            sd_rt = pickle.loads(pickle.dumps(lin.state_dict()))
            self.assertIs(type(sd_rt["weight"]), _ScaledInt8Weight)
            self.assertEqual(tuple(sd_rt["weight"].shape), (16, 32))

            # nn.Embedding with wrapper weight
            emb = nn.Embedding(16, 32).to(dev)
            emb.weight = nn.Parameter(w, requires_grad=False)
            idx = torch.tensor([0, 3, 7], dtype=torch.long, device=dev)
            e_out = emb(idx)
            e_ref = F.embedding(idx, w.dequantize())
            np.testing.assert_allclose(e_out.detach().cpu().numpy(), e_ref.detach().cpu().numpy(), atol=1e-6)

    def test_wrapper_cross_device_module_to(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        qdata = torch.randint(-100, 100, (16, 32), dtype=torch.int8, device="cpu")
        scale = torch.full((16, 1), 0.02, dtype=torch.float32, device="cpu")
        lin = nn.Linear(32, 16)
        lin.weight = nn.Parameter(_ScaledInt8Weight(qdata, scale, torch.float32), requires_grad=False)
        lin = lin.to("cuda")
        self.assertIs(type(lin.weight), _ScaledInt8Weight)
        self.assertIsInstance(lin.weight, nn.Parameter)
        self.assertEqual(lin.weight.device.type, "cuda")
        self.assertEqual(lin.weight.qdata.device.type, "cuda")
        y = lin(torch.randn(2, 32, device="cuda"))
        self.assertEqual(y.device.type, "cuda")
        lin = lin.cpu()
        self.assertEqual(lin.weight.device.type, "cpu")
        self.assertEqual(lin.weight.qdata.device.type, "cpu")

    def test_int_mm_and_out_dtype_exact_cpu_cuda(self):
        for dev in _DEVICES:
            # K=2048 tests exact int32 accumulation beyond float32's 24-bit mantissa.
            rng = np.random.RandomState(42)
            a_np = rng.randint(-128, 128, size=(8, 2048), dtype=np.int8)
            b_np = rng.randint(-128, 128, size=(2048, 16), dtype=np.int8)
            expected = a_np.astype(np.int64) @ b_np.astype(np.int64)

            a = torch.tensor(a_np, dtype=torch.int8, device=dev)
            b = torch.tensor(b_np, dtype=torch.int8, device=dev)
            res_int_mm = torch._int_mm(a, b)
            self.assertEqual(res_int_mm.dtype, torch.int32)
            self.assertEqual(res_int_mm.device.type, dev)
            np.testing.assert_array_equal(res_int_mm.cpu().numpy(), expected.astype(np.int32))

            res_od = out_dtype(torch.ops.aten.mm.default, torch.int32, a, b)
            self.assertEqual(res_od.dtype, torch.int32)
            self.assertEqual(res_od.device.type, dev)
            np.testing.assert_array_equal(res_od.cpu().numpy(), expected.astype(np.int32))

    def test_utils_set_obj_state_and_cpu_caps(self):
        class _Holder:
            pass

        h = _Holder()
        torch._utils._set_obj_state(h, {"alpha": 3})
        self.assertEqual(h.alpha, 3)
        self.assertIsInstance(torch._C._cpu._is_amx_tile_supported(), bool)
        self.assertIsInstance(torch._C._cpu._is_vnni_supported(), bool)

    def test_assign_load_state_dict_preserves_target_requires_grad(self):
        # D-3: assign=True must preserve destination parameter's requires_grad
        # for both wrapper and plain parameters, regardless of checkpoint flag.
        m_train = nn.Module()
        m_train.weight = nn.Parameter(_PositionalUnflattenWrapper(torch.ones(2)), requires_grad=True)
        saved_frozen = nn.Parameter(_PositionalUnflattenWrapper(torch.zeros(2)), requires_grad=False)
        m_train.load_state_dict({"weight": saved_frozen}, assign=True)
        self.assertIsInstance(m_train.weight, _PositionalUnflattenWrapper)
        self.assertIsInstance(m_train.weight, nn.Parameter)
        self.assertTrue(m_train.weight.requires_grad)

        m_frozen = nn.Module()
        m_frozen.weight = nn.Parameter(_PositionalUnflattenWrapper(torch.ones(2)), requires_grad=False)
        saved_train = nn.Parameter(_PositionalUnflattenWrapper(torch.zeros(2)), requires_grad=True)
        m_frozen.load_state_dict({"weight": saved_train}, assign=True)
        self.assertFalse(m_frozen.weight.requires_grad)

        # Plain wrapper Tensor assigned into a trainable wrapper Parameter.
        m_plain_val = nn.Module()
        m_plain_val.weight = nn.Parameter(_PositionalUnflattenWrapper(torch.ones(2)), requires_grad=True)
        m_plain_val.load_state_dict({"weight": _PositionalUnflattenWrapper(torch.zeros(2))}, assign=True)
        self.assertIsInstance(m_plain_val.weight, nn.Parameter)
        self.assertTrue(m_plain_val.weight.requires_grad)

        # Non-wrapper Parameter sibling cases.
        m_std_t = nn.Module()
        m_std_t.weight = nn.Parameter(torch.ones(2), requires_grad=True)
        m_std_t.load_state_dict({"weight": nn.Parameter(torch.zeros(2), requires_grad=False)}, assign=True)
        self.assertTrue(m_std_t.weight.requires_grad)

        m_std_f = nn.Module()
        m_std_f.weight = nn.Parameter(torch.ones(2), requires_grad=False)
        m_std_f.load_state_dict({"weight": nn.Parameter(torch.zeros(2), requires_grad=True)}, assign=True)
        self.assertFalse(m_std_f.weight.requires_grad)

    def test_portable_load_supports_positional_only_tensor_unflatten(self):
        # D-9: torch.save/torch.load must invoke __tensor_unflatten__ positionally.
        import io
        import inspect

        unflatten = _PositionalUnflattenWrapper.__tensor_unflatten__
        with self.assertRaises(TypeError):
            unflatten(inner={}, ctx=None, size=(), stride=())
        if hasattr(unflatten.__code__, "co_posonlyargcount"):
            self.assertEqual(unflatten.__code__.co_posonlyargcount, 4)
            self.assertTrue(all(
                parameter.kind == inspect.Parameter.POSITIONAL_ONLY
                for parameter in inspect.signature(unflatten).parameters.values()
            ))

        buf = io.BytesIO()
        original = _PositionalUnflattenWrapper(torch.tensor([3.0, 5.0]))
        torch.save(original, buf)
        buf.seek(0)
        loaded = torch.load(buf, weights_only=False)
        self.assertIsInstance(loaded, _PositionalUnflattenWrapper)
        np.testing.assert_allclose(loaded.inner.numpy(), np.array([3.0, 5.0], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
