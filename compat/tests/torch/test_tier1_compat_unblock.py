"""CPU + CUDA regression tests for wrapper serialization, int4pack ops, module views, and distributions."""
import copy
import io
import math
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_RUN_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


class _ToyPackedWeight(torch.Tensor):
    """Minimal wrapper subclass for testing torch.save/load and load_state_dict."""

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
    def __tensor_unflatten__(cls, tensor_data_dict, tensor_attributes, outer_size=None, outer_stride=None):
        del outer_size, outer_stride
        return cls(tensor_data_dict["qdata"], tensor_data_dict["scale"], tensor_attributes["dtype"])

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is torch.ops.aten.linear.default:
            x, w = args[0], args[1]
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            return F.linear(x, w.qdata.to(w.dtype) * w.scale, bias)
        if func is torch.ops.aten.detach.default:
            t = args[0]
            return cls(t.qdata.detach(), t.scale.detach(), t.dtype)
        if func in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype_layout):
            t = args[0]
            dev = kwargs.get("device", t.device)
            return cls(t.qdata.to(device=dev), t.scale.to(device=dev), t.dtype)
        if func is torch.ops.aten.copy_.default:
            dst, src = args[0], args[1]
            dst.qdata.copy_(src.qdata)
            dst.scale.copy_(src.scale)
            return dst
        if func is torch.ops.aten.clone.default:
            t = args[0]
            return cls(t.qdata.clone(), t.scale.clone(), t.dtype)
        raise NotImplementedError("Unexpected op: %r" % (func,))


torch.serialization.add_safe_globals([_ToyPackedWeight])


class TestWrapperCheckpointAndInt4Pack(unittest.TestCase):
    def test_save_load_and_load_state_dict_preserve_wrapper(self):
        for dev in _RUN_DEVICES:
            torch.manual_seed(7)
            m = nn.Linear(16, 8, bias=True).to(dev)
            w_fp = m.weight.detach()
            scale = w_fp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
            qdata = torch.round(w_fp / scale).clamp(-128, 127).to(torch.int8)
            m.weight = nn.Parameter(_ToyPackedWeight(qdata, scale, torch.float32), requires_grad=False)
            x = torch.randn(3, 16, device=dev)
            y_ref = m(x)

            buf = io.BytesIO()
            torch.save(m.state_dict(), buf)
            buf.seek(0)
            sd = torch.load(buf)
            self.assertIsInstance(sd["weight"], _ToyPackedWeight)
            self.assertIsInstance(sd["weight"], nn.Parameter)
            self.assertEqual(tuple(sd["weight"].shape), (8, 16))
            self.assertEqual(sd["weight"].device.type, dev)

            buf.seek(0)
            sd_cpu = torch.load(buf, map_location="cpu")
            self.assertIsInstance(sd_cpu["weight"], _ToyPackedWeight)
            self.assertEqual(sd_cpu["weight"].device.type, "cpu")
            self.assertEqual(sd_cpu["weight"].qdata.device.type, "cpu")

            m_assign = nn.Linear(16, 8, bias=True).to(dev)
            res = m_assign.load_state_dict(sd, assign=True)
            self.assertEqual(res.missing_keys, [])
            self.assertEqual(res.unexpected_keys, [])
            self.assertIsInstance(m_assign.weight, _ToyPackedWeight)
            self.assertIsInstance(m_assign.weight, nn.Parameter)
            np.testing.assert_allclose(m_assign(x).cpu().numpy(), y_ref.cpu().numpy(), atol=0.0)

            m_copy = nn.Linear(16, 8, bias=True).to(dev)
            m_copy.weight = nn.Parameter(
                _ToyPackedWeight(torch.zeros_like(qdata), torch.ones_like(scale), torch.float32),
                requires_grad=False,
            )
            m_copy.load_state_dict(sd, assign=False)
            self.assertIsInstance(m_copy.weight, _ToyPackedWeight)
            np.testing.assert_allclose(m_copy(x).cpu().numpy(), y_ref.cpu().numpy(), atol=0.0)

    def test_int4pack_and_mm_cpu_and_cuda(self):
        for dev in _RUN_DEVICES:
            torch.manual_seed(11)
            n, k, groupsize, ikt = 16, 128, 32, 8
            w_int = torch.randint(0, 16, (n, k), dtype=torch.int32, device=dev)
            w_u8 = ((w_int[:, ::2] << 4) | w_int[:, 1::2]).to(torch.uint8).contiguous()
            packed = torch.ops.aten._convert_weight_to_int4pack(w_u8, ikt)
            self.assertEqual(tuple(packed.shape), (n // 8, k // (ikt * 16), 32, ikt // 2))
            self.assertEqual(packed.dtype, torch.int32)
            self.assertEqual(packed.device.type, dev)

            x = torch.randn(4, k, dtype=torch.float32, device=dev)
            scales = torch.rand(n, k // groupsize, dtype=torch.float32, device=dev) * 0.1 + 0.01
            zeros = torch.randn(n, k // groupsize, dtype=torch.float32, device=dev) * 0.05
            sz = torch.cat([scales.unsqueeze(-1), zeros.unsqueeze(-1)], dim=-1).transpose(-3, -2).contiguous()

            y = torch.ops.aten._weight_int4pack_mm(x, packed, groupsize, sz)
            w_deq = ((w_int.float().reshape(n, k // groupsize, groupsize) - 8.0) * scales.unsqueeze(-1)
                     + zeros.unsqueeze(-1)).reshape(n, k)
            y_ref = torch.matmul(x, w_deq.t())
            np.testing.assert_allclose(y.cpu().numpy(), y_ref.cpu().numpy(), atol=1e-4, rtol=1e-4)

            y_sz = torch.ops.aten._weight_int4pack_mm_with_scales_and_zeros(
                x, packed, groupsize, scales, zeros,
            )
            np.testing.assert_allclose(y_sz.cpu().numpy(), y_ref.cpu().numpy(), atol=1e-4, rtol=1e-4)

        # CPU pack/mm helper
        w_cpu = torch.randint(0, 16, (16, 64), dtype=torch.int32)
        p_cpu = torch.ops.aten._convert_weight_to_int4pack_for_cpu(w_cpu, 8)
        self.assertEqual(tuple(p_cpu.shape), (16, 32))
        self.assertEqual(p_cpu.dtype, torch.uint8)
        x_cpu = torch.randn(3, 64)
        s_cpu = torch.rand(16, 2) * 0.1 + 0.01
        z_cpu = torch.randn(16, 2) * 0.05
        sz_cpu = torch.cat([s_cpu.unsqueeze(-1), z_cpu.unsqueeze(-1)], dim=-1).transpose(-3, -2).contiguous()
        y_cpu = torch.ops.aten._weight_int4pack_mm_for_cpu(x_cpu, p_cpu, 32, sz_cpu)
        w_ref = ((w_cpu.float().reshape(16, 2, 32) - 8.0) * s_cpu.unsqueeze(-1) + z_cpu.unsqueeze(-1)).reshape(16, 64)
        np.testing.assert_allclose(y_cpu.numpy(), torch.matmul(x_cpu, w_ref.t()).numpy(), atol=1e-4, rtol=1e-4)


class TestModuleViewsHooksOptimAndDistributions(unittest.TestCase):
    def test_dynamo_utils_optimizer_defaults_and_accelerator(self):
        with torch._dynamo.utils.disable_cache_limit():
            pass
        self.assertEqual(
            torch.accelerator.is_available(),
            bool(torch.cuda.is_available() or (hasattr(torch, "npu") and torch.npu.is_available())),
        )

        class _TensorLrOpt(torch.optim.Optimizer):
            def __init__(self, params, lr=1e-2):
                super().__init__(params, {"lr": lr})

            def add_param_group(self, param_group):
                super().add_param_group(param_group)
                group = self.param_groups[-1]
                if not isinstance(group["lr"], torch.Tensor):
                    group["lr"] = torch.tensor(group["lr"], dtype=torch.float32)

        lin = nn.Linear(4, 2)
        opt = _TensorLrOpt(lin.parameters(), lr=0.05)
        self.assertIsInstance(opt.param_groups[0]["lr"], torch.Tensor)
        np.testing.assert_allclose(opt.param_groups[0]["lr"].item(), 0.05, atol=1e-6)

    def test_module_dict_views_hooks_sequential_and_reset_parameters(self):
        lin = nn.Linear(4, 3)
        self.assertIn("_parameters", lin.__dict__)
        self.assertIn("_buffers", lin.__dict__)
        self.assertIn("_modules", lin.__dict__)
        self.assertIn("weight", lin.__dict__["_parameters"])
        popped = lin.__dict__["_parameters"].pop("weight")
        self.assertNotIn("weight", lin.__dict__["_parameters"])
        lin.__dict__["_parameters"]["weight"] = popped
        self.assertIn("weight", lin.__dict__["_parameters"])

        seen = []

        def _hook(mod, args, kwargs, out):
            seen.append((args[0].shape, kwargs.get("tag")))
            return out + 1.0

        h = lin.register_forward_hook(_hook, with_kwargs=True)
        self.assertIn(_hook, list(lin._forward_hooks.values()))
        h.remove()
        self.assertEqual(len(lin._forward_hooks), 0)

        seq = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
        seq[1] = nn.Tanh()
        self.assertIsInstance(seq[1], nn.Tanh)
        del seq[1]
        self.assertEqual(len(seq), 1)

        # In-place reset_parameters preserves shared storage through detach()
        for layer in (nn.Linear(3, 3), nn.Conv2d(1, 2, 1)):
            w_orig = layer.weight.clone()
            alias = layer.weight.detach()
            layer.reset_parameters()
            self.assertTrue(bool((alias != w_orig).any().item()))

        # MultiheadAttention deepcopy restores live _parameters view
        mha = nn.MultiheadAttention(8, 2)
        mha_copy = copy.deepcopy(mha)
        self.assertIsNotNone(mha_copy.__dict__["_parameters"])
        self.assertIn("in_proj_weight", mha_copy.__dict__["_parameters"])

    def test_distributions_parity_cpu_and_cuda(self):
        D = torch.distributions
        for dev in _RUN_DEVICES:
            u = D.Uniform(torch.zeros(3, device=dev), torch.ones(3, device=dev))
            np.testing.assert_allclose(u.mean.cpu().numpy(), np.full(3, 0.5), atol=1e-6)
            self.assertEqual(tuple(u.mode.shape), (3,))
            self.assertTrue(np.all(np.isnan(u.mode.cpu().numpy())))
            np.testing.assert_allclose(u.variance.cpu().numpy(), np.full(3, 1.0 / 12.0), atol=1e-6)

            n = D.Normal(torch.zeros(3, device=dev), torch.ones(3, device=dev))
            p = torch.tensor([0.25, 0.5, 0.75], device=dev)
            np.testing.assert_allclose(n.cdf(n.icdf(p)).cpu().numpy(), p.cpu().numpy(), atol=1e-5)

            c = D.Categorical(logits=torch.zeros(3, 4, device=dev))
            self.assertEqual(c.batch_shape, (3,))
            self.assertEqual(c.event_shape, ())

            o = D.OneHotCategorical(logits=torch.zeros(3, 4, device=dev))
            self.assertEqual(o.batch_shape, (3,))
            self.assertEqual(o.event_shape, (4,))
            np.testing.assert_allclose(o.mode.sum(-1).cpu().numpy(), np.ones(3), atol=1e-6)

            g = D.Geometric(probs=torch.full((3,), 0.4, device=dev))
            self.assertEqual(g.batch_shape, (3,))
            np.testing.assert_allclose(g.mode.cpu().numpy(), np.zeros(3), atol=1e-6)

            for dist in (
                D.Gumbel(torch.zeros(2, device=dev), torch.ones(2, device=dev)),
                D.StudentT(torch.tensor(3.0, device=dev), torch.zeros(2, device=dev), torch.ones(2, device=dev)),
                D.NegativeBinomial(torch.tensor(5.0, device=dev), probs=torch.full((2,), 0.4, device=dev)),
                D.RelaxedBernoulli(torch.tensor(0.5, device=dev), probs=torch.full((2,), 0.5, device=dev)),
                D.RelaxedOneHotCategorical(torch.tensor(0.5, device=dev), probs=torch.full((2, 3), 1.0 / 3.0, device=dev)),
            ):
                self.assertIsInstance(dist, D.Distribution)

            # Custom Distribution subclass setting _batch_shape directly
            class _CustomBatchDist(D.Distribution):
                def __init__(self, shape):
                    self._batch_shape = tuple(shape)

            cd = _CustomBatchDist((3, 2))
            self.assertEqual(cd.batch_shape, (3, 2))
            with self.assertRaises(NotImplementedError):
                _ = cd.support
            self.assertAlmostEqual(math.pi, 3.1415926535, places=6)


if __name__ == "__main__":
    unittest.main()



def test_dynamo_compile_capability_is_importable_for_downstream_libraries():
    from torch._dynamo.utils import is_compile_supported
    from torch._dynamo.eval_frame import is_dynamo_supported

    assert is_compile_supported is torch._dynamo.utils.is_compile_supported
    assert is_dynamo_supported() is False
    for device_type in ("cpu", "cuda", "xpu", "npu"):
        assert is_compile_supported(device_type) is False
