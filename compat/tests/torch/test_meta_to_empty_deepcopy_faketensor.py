"""Storage-free Torch contracts, also executable against PyTorch 2.11."""
import copy
import inspect
import unittest
from concurrent.futures import ThreadPoolExecutor

import torch
import torch._guards as guards
from torch import nn
from torch.nn import functional as F
from torch._subclasses import FakeTensor, FakeTensorMode
from torch._subclasses.fake_tensor import (
    DataDependentOutputException, DynamicOutputShapeException, is_fake,
    maybe_get_fake_mode, unset_fake_temporarily,
)
from torch.utils import _mode_utils
from torch.utils._python_dispatch import TorchDispatchMode


def meta(*shape, **options):
    return torch.empty(shape, device="meta", **options)


class TestModuleToEmpty(unittest.TestCase):
    def test_keyword_only_device(self):
        layer = nn.Linear(3, 4, device="meta")
        for args, reason in [
            (("cpu",), "takes 1 positional argument but 2 were given"),
            ((), "missing 1 required keyword-only argument: 'device'"),
        ]:
            with self.assertRaises(TypeError) as error:
                layer.to_empty(*args)
            self.assertEqual(str(error.exception), "Module.to_empty() " + reason)

    def test_none_preserves_each_device_and_tied_parameters(self):
        layer = nn.Linear(3, 4, device="meta")
        layer.tied = layer.weight
        layer.register_buffer("real", torch.ones(2))
        layer.child = nn.Linear(4, 2)
        real, weight = layer.real, layer.child.weight
        old_ptr = weight.data_ptr()
        self.assertIs(layer.to_empty(device=None), layer)
        self.assertIs(layer.tied, layer.weight)
        self.assertTrue(layer.weight.is_meta and layer.bias.is_meta)
        self.assertEqual(layer.real.device.type, "cpu")
        self.assertNotEqual(real.data_ptr(), layer.real.data_ptr())
        self.assertIs(layer.child.weight, weight)
        self.assertNotEqual(old_ptr, weight.data_ptr())
        self.assertEqual(weight.device.type, "cpu")
        self.assertTrue(weight.is_leaf and weight.requires_grad)

    def test_only_parent_is_reallocated(self):
        layer = nn.Linear(3, 4)
        layer.child = nn.Linear(4, 2, device="meta")
        with torch.no_grad():
            layer.weight.fill_(7)
        layer.register_buffer("running", torch.ones(4))
        layer.weight.grad = torch.ones_like(layer.weight)
        ptrs = [v.data_ptr() for v in (layer.weight, layer.weight.grad, layer.running)]
        self.assertIs(layer.to_empty(device="cpu", recurse=False), layer)
        for before, after in zip(ptrs, (layer.weight, layer.weight.grad, layer.running)):
            self.assertNotEqual(before, after.data_ptr())
        self.assertTrue(layer.child.weight.is_meta)
        self.assertIs(layer.child.to_empty(device="meta"), layer.child)
        self.assertIs(layer.child.to_empty(device="cpu"), layer.child)
        self.assertFalse(layer.child.weight.is_meta)


class TestMetaForward(unittest.TestCase):
    def check_meta(self, result, shape):
        self.assertTrue(result.is_meta)
        self.assertEqual(result.device.type, "meta")
        self.assertEqual(tuple(result.shape), shape)
        self.assertEqual(result.data_ptr(), 0)

    def test_losses_and_factories(self):
        x, t, m = meta(2, 4), meta(2, dtype=torch.int64), meta(2, 3)
        self.check_meta(torch.full_like(m, 0.), (2, 3))
        self.check_meta(torch.zeros_like(m), (2, 3))
        self.check_meta(m.mean(), ())
        self.check_meta(m.mean(dim=1), (2,))
        for loss in (F.cross_entropy, F.nll_loss):
            self.check_meta(loss(x, t), ())
            self.check_meta(loss(x, t, weight=meta(4), ignore_index=-1, reduction="none"), (2,))
        self.check_meta(F.cross_entropy(x, t, label_smoothing=0.2), ())
        self.check_meta(F.cross_entropy(x, meta(2, 4)), ())
        self.check_meta(nn.CrossEntropyLoss()(x, t), ())
        self.check_meta(F.kl_div(m, m), ())
        self.check_meta(F.margin_ranking_loss(meta(2), meta(2), meta(2)), ())
        self.assertEqual(torch.zeros(2).device.type, "cpu")

    def test_attention(self):
        for grad in (False, True):
            q = meta(2, 3, 8, requires_grad=grad)
            k, v = meta(2, 5, 8), meta(2, 5, 8)
            for options in ({}, {"attn_mask": meta(2, 3, 5, dtype=torch.bool)}, {"is_causal": True}):
                self.check_meta(F.scaled_dot_product_attention(q, k, v, **options), (2, 3, 8))

    def test_multihead_attention(self):
        q, k, v = meta(2, 1, 4), meta(2, 1, 4), meta(2, 1, 4)
        mask, padding = meta(2, 2, dtype=torch.bool), meta(1, 2, dtype=torch.bool)
        for need_weights in (False, True):
            for bias, attn, pad in ((False, None, None), (False, mask, None), (True, mask, padding)):
                with self.subTest(need_weights=need_weights, bias=bias, masked=attn is not None):
                    module = nn.MultiheadAttention(4, 2, add_bias_kv=bias, device="meta")
                    out, weights = module(q, k, v, attn_mask=attn, key_padding_mask=pad,
                                          need_weights=need_weights)
                    self.check_meta(out, (2, 1, 4))
                    if need_weights:
                        self.check_meta(weights, (1, 2, 2 + bias))
                    else:
                        self.assertIsNone(weights)
        self.check_meta(module(q, q, q, attn_mask=mask, need_weights=False)[0], (2, 1, 4))

    def test_dropout(self):
        layer = nn.Dropout(0.1)
        for grad in (False, True):
            m = meta(2, 3, requires_grad=grad)
            self.check_meta(layer.train()(m), (2, 3))
            self.check_meta(F.dropout(m, training=True), (2, 3))
            self.assertIs(layer.eval()(m), m)


class TestMetaDeepcopy(unittest.TestCase):
    def test_leaf_layout_and_autograd(self):
        for x in (meta(2, 3), meta(3, 2, dtype=torch.float64).t().requires_grad_(),
                  meta(3, 6)[:, ::2], nn.Linear(3, 4, device="meta").weight):
            y = copy.deepcopy(x)
            self.assertIsNot(x, y)
            self.assertIs(type(y), type(x))
            self.assertTrue(y.is_meta and y.is_leaf)
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.stride(), torch.empty_like(x).stride())
            self.assertEqual(y.dtype, x.dtype)
            self.assertEqual(y.requires_grad, x.requires_grad)
            self.assertIsNone(y.grad_fn)
        with self.assertRaisesRegex(RuntimeError, "graph leaves"):
            copy.deepcopy(meta(2, requires_grad=True) * 2)

    def test_ties_and_mixed_buffers(self):
        layer = nn.Linear(3, 4, device="meta")
        layer.tied = layer.weight
        layer.register_buffer("real", torch.ones(2, 3))
        layer.register_buffer("buf", meta(4))
        copied = copy.deepcopy(layer)
        for name in ("weight", "bias", "buf"):
            self.assertIsNot(getattr(copied, name), getattr(layer, name))
            self.assertTrue(getattr(copied, name).is_meta)
        self.assertIsInstance(copied.weight, nn.Parameter)
        self.assertIs(copied.weight, copied.tied)
        self.assertNotEqual(copied.real.data_ptr(), layer.real.data_ptr())
        self.assertTrue(torch.equal(copied.real, layer.real))


class TestFakeTensor(unittest.TestCase):
    def test_type_and_conversion(self):
        self.assertTrue(issubclass(FakeTensor, torch.Tensor))
        self.assertTrue(issubclass(FakeTensorMode, TorchDispatchMode))
        params = inspect.signature(FakeTensorMode).parameters
        self.assertEqual(list(params), ["allow_fallback_kernels", "allow_non_fake_inputs",
                                        "shape_env", "static_shapes", "export"])
        self.assertTrue(all(p.kind == p.KEYWORD_ONLY for p in params.values()))
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'bogus'"):
            FakeTensorMode(bogus=1)
        mode = FakeTensorMode()
        self.assertTrue(mode.allow_fallback_kernels and mode.static_shapes)
        self.assertFalse(mode.allow_non_fake_inputs or mode.in_kernel_invocation)
        self.assertIsNone(mode.shape_env)
        self.assertFalse(hasattr(mode, "export"))
        self.assertIsNotNone(mode.fake_tensor_converter)
        real = torch.ones(3, 2).t()
        x = mode.from_tensor(real)
        self.assertTrue(mode.is_our_fake(x))
        self.assertIs(mode.from_tensor(real), x)
        self.assertEqual(x.stride(), real.stride())
        self.assertIs(guards.detect_fake_mode([x]), mode)
        self.assertIsNone(guards.detect_fake_mode([real]))
        self.assertIsInstance(FakeTensor(mode, real.to("meta"), torch.device("cpu")), FakeTensor)
        self.assertIs(maybe_get_fake_mode(x.sum()), mode)

    def test_fake_dispatch(self):
        with FakeTensorMode() as mode:
            x, y = torch.ones((2, 3)), torch.zeros((2, 3))
            self.assertIs(guards.active_fake_mode(), mode)
            self.assertIs(guards.detect_fake_mode([x]), mode)
            for t, shape in ((x, (2, 3)), (x + y, (2, 3)), (x @ y.t(), (2, 2)),
                             (x.sum(), ()), (x.view(3, 2), (3, 2)), (x[0], (3,)),
                             (torch.ones_like(y), (2, 3)), (torch.arange(4), (4,)),
                             (torch.rand(2), (2,)), (torch.tensor([1, 2]), (2,))):
                self.assertIsInstance(t, FakeTensor)
                self.assertTrue(is_fake(t) and mode.is_our_fake(t))
                self.assertIs(maybe_get_fake_mode(t), mode)
                self.assertEqual(str(t.device), "cpu")
                self.assertEqual(tuple(t.shape), shape)
                self.assertFalse(t.is_meta)
                if hasattr(t, "_is_meta"):
                    self.assertTrue(t._is_meta)
            self.assertTrue(is_fake(torch.eye(3)))
            z = torch.tensor([1, 2], device="cuda:1")
            self.assertEqual(str(z.device), "cuda:1")
            self.assertTrue(is_fake(z))
        self.assertIsNone(guards.active_fake_mode())
        self.assertFalse(is_fake(torch.ones(1)))

    def test_data_dependent_ops(self):
        with FakeTensorMode():
            x = torch.ones(2, 3)
            for op in (lambda: x.sum().item(), x.tolist, lambda: bool(x.sum()), lambda: float(x.sum())):
                with self.assertRaisesRegex(DataDependentOutputException, r"aten\._local_scalar_dense\.default"):
                    op()
            with self.assertRaisesRegex(DataDependentOutputException, r"aten\.equal\.default"):
                torch.equal(x, x)
            with self.assertRaisesRegex(DataDependentOutputException, r"aten\.allclose\.default"):
                torch.allclose(x, x)
            for op, name in ((torch.nonzero, "nonzero"), (torch.unique, "_unique2"),
                             (lambda t: torch.where(t > 0), "nonzero"),
                             (lambda t: t[t > 0], "nonzero"),
                             (lambda t: torch.masked_select(t, t > 0), "masked_select")):
                with self.assertRaisesRegex(DynamicOutputShapeException, rf"aten\.{name}\.default"):
                    op(x)

    def test_tracing_mode_is_distinct_from_active_dispatch(self):
        mode = FakeTensorMode()
        with guards.tracing(guards.TracingContext(mode)) as context:
            self.assertIs(guards.TracingContext.get(), context)
            self.assertIs(guards.detect_fake_mode(), mode)
            self.assertIsNone(guards.active_fake_mode())
        self.assertIsNone(guards.TracingContext.try_get())
        self.assertIsNone(guards.detect_fake_mode())

    def test_scopes(self):
        real = torch.ones(2)
        with FakeTensorMode(allow_non_fake_inputs=True) as mode:
            self.assertTrue(_mode_utils.all_same_mode([mode, mode]))
            self.assertTrue(is_fake(torch.add(real, real)))
            with unset_fake_temporarily():
                self.assertIsNone(guards.active_fake_mode())
                self.assertFalse(is_fake(torch.ones(2)))
            with _mode_utils.no_dispatch():
                self.assertFalse(is_fake(torch.ones(2)))
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertIsNone(pool.submit(guards.active_fake_mode).result())
            self.assertIs(guards.active_fake_mode(), mode)


if __name__ == "__main__":
    unittest.main()
