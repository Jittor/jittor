"""Torch-grade op-semantics regression tests for the ``import torch`` layer.

Part of the torch-grade test-suite rewrite. Unlike the legacy ``test_torch_compat.py``
(a flat ``ok()`` script), this is a structured ``unittest`` module: every check compares
jittor-as-torch against an INDEPENDENT numpy reference, and runs on BOTH CPU and CUDA
(when available), so it locks torch-API *semantics* rather than jittor self-consistency.

Run:  python -m pytest compat/tests/torch/test_torch_compat_ops.py
      python -m pytest compat/tests/torch/test_torch_compat_ops.py
"""

from _helpers import capability as _test_capability
import unittest
import numpy as np
import torch
import jittor as jt

# The legacy cuda sweep label also exercises the registered ACL/ROCm backend.
_DEVICES = [("cpu", 0)] + ([("cuda", 1)] if _test_capability.any_accelerator_enabled(backend=jt) else [])


def both_devices(fn):
    """Run ``fn(device_name)`` once per available device under the right flag scope."""
    for name, use_cuda in _DEVICES:
        with jt.flag_scope(use_cuda=use_cuda):
            fn(name)


class Base(unittest.TestCase):
    def ac(self, got, ref, atol=1e-5, rtol=1e-5, msg=""):
        g = np.asarray(got)
        r = np.asarray(ref)
        self.assertEqual(tuple(g.shape), tuple(r.shape), f"shape {g.shape}!={r.shape}; {msg}")
        np.testing.assert_allclose(g, r, atol=atol, rtol=rtol, err_msg=msg)

    def ae(self, got, ref, msg=""):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref), err_msg=msg)


class TestJitCompatibility(Base):
    def test_final_supports_class_annotations(self):
        class Attention:
            fused_attn: torch.jit.Final[bool]

        self.assertIn("fused_attn", Attention.__annotations__)


class TestRandomCompatibility(Base):
    def test_seed_supports_native_jittor_and_torch_forms(self):
        jt.seed(731)
        first = jt.random((8,)).numpy()
        jt.seed(731)
        second = jt.random((8,)).numpy()
        self.ae(first, second, msg="legacy jt.seed(value) reproducibility")

        generated = torch.seed()
        self.assertIsInstance(generated, int)
        self.assertGreaterEqual(generated, 0)
        self.assertEqual(torch.initial_seed(), generated)

        random_generated = torch.random.seed()
        self.assertIsInstance(random_generated, int)
        self.assertEqual(torch.random.initial_seed(), random_generated)

        torch.manual_seed(911)
        first = torch.rand((8,)).numpy()
        torch.manual_seed(911)
        second = torch.rand((8,)).numpy()
        self.ae(first, second, msg="torch.manual_seed reproducibility")


class TestReductions(Base):
    def setUp(self):
        self.x = np.random.RandomState(0).randn(3, 4, 5).astype("float32")

    def test_plain_sum_skips_dimension_normalization(self):
        from unittest.mock import patch
        from jittor.compat.torch.installers.tensor import shape_api

        def body(dev):
            x = torch.tensor([[1., 2.], [3., 4.]], device=dev, requires_grad=True)
            with patch.object(shape_api, "_norm_reduce_kw", wraps=shape_api._norm_reduce_kw) as normalize:
                method, function = x.sum(), torch.sum(x)
            normalize.assert_not_called()
            total = method + function
            self.assertEqual(total.item(), 20.)
            self.ae(torch.autograd.grad(total, x)[0].cpu().numpy(), np.full((2, 2), 2.))
            self.ae(x.sum(axis=1, keepdims=True).detach().cpu().numpy(), [[3.], [7.]])

        both_devices(body)

    def test_sum_dim_keepdim(self):
        x = self.x
        for dim in [0, 1, 2, -1]:
            for keep in [False, True]:
                def body(dev, dim=dim, keep=keep):
                    g = torch.sum(torch.tensor(x), dim=dim, keepdim=keep).numpy()
                    self.ac(g, x.sum(axis=dim, keepdims=keep), atol=1e-4,
                            msg=f"sum dim={dim} keep={keep} {dev}")
                both_devices(body)

    def test_sum_dtype_and_out(self):
        x = np.array([[1, 1, 0], [1, 1, 1]], dtype="int64")

        def body(dev):
            t = torch.tensor(x)
            self.ae(t.sum(dim=-1, dtype=torch.int32).numpy(), x.sum(axis=-1).astype("int32"), msg=f"sum dtype {dev}")
            out = torch.empty(2, dtype=torch.int32)
            ret = torch.sum(t, dim=-1, dtype=torch.int32, out=out)
            self.assertIs(ret, out)
            self.ae(out.numpy(), x.sum(axis=-1).astype("int32"), msg=f"sum out {dev}")

        both_devices(body)

    def test_mean_dim(self):
        x = self.x
        for dim in [0, -1]:
            def body(dev, dim=dim):
                g = torch.mean(torch.tensor(x), dim=dim).numpy()
                self.ac(g, x.mean(axis=dim), atol=1e-5, msg=f"mean dim={dim} {dev}")
            both_devices(body)

    def test_max_min_dim_namedtuple(self):
        x = self.x
        def body(dev):
            mx = torch.max(torch.tensor(x), dim=1)
            self.ac(mx.values.numpy(), x.max(axis=1), msg=f"max.values {dev}")
            self.ae(mx.indices.numpy(), x.argmax(axis=1), msg=f"max.indices {dev}")
            mn = torch.min(torch.tensor(x), dim=2)
            self.ac(mn.values.numpy(), x.min(axis=2), msg=f"min.values {dev}")
        both_devices(body)

    def test_argmax_argmin(self):
        x = self.x
        def body(dev):
            self.ae(torch.argmax(torch.tensor(x), dim=-1).numpy(), x.argmax(axis=-1),
                    msg=f"argmax {dev}")
            self.ae(torch.argmin(torch.tensor(x), dim=0).numpy(), x.argmin(axis=0),
                    msg=f"argmin {dev}")
        both_devices(body)

    def test_argmax_argmin_all_dims(self):
        # regression: argmax/argmin with negative dims other than -1 used to crash
        # in arg_reduce's internal transpose (cutt_transpose "axes != xdim").
        x = self.x
        def body(dev):
            for d in [0, 1, 2, -1, -2, -3]:
                self.ae(torch.argmax(torch.tensor(x), dim=d).numpy(), x.argmax(axis=d),
                        msg=f"argmax dim={d} {dev}")
                self.ae(torch.argmin(torch.tensor(x), dim=d).numpy(), x.argmin(axis=d),
                        msg=f"argmin dim={d} {dev}")
        both_devices(body)

    def test_argmax_out_of_range_raises(self):
        x = self.x
        with self.assertRaises(IndexError):
            torch.argmax(torch.tensor(x), dim=7)

    def test_prod_dim(self):
        x = np.random.RandomState(1).rand(2, 3, 4).astype("float32") + 0.5
        def body(dev):
            self.ac(torch.prod(torch.tensor(x), dim=1).numpy(), x.prod(axis=1),
                    rtol=1e-4, msg=f"prod dim {dev}")
        both_devices(body)


class TestShapeOps(Base):
    def setUp(self):
        self.x = np.random.RandomState(2).randn(2, 3, 4).astype("float32")

    def test_permute_transpose(self):
        x = self.x
        def body(dev):
            self.ac(torch.permute(torch.tensor(x), (2, 0, 1)).numpy(),
                    np.transpose(x, (2, 0, 1)), msg=f"permute {dev}")
            np_axes = list(np.array([2, 0, 1], dtype=np.int64))
            self.ac(torch.tensor(x).permute(np_axes).numpy(),
                    np.transpose(x, (2, 0, 1)), msg=f"permute numpy axes {dev}")
            self.ac(torch.transpose(torch.tensor(x), 0, 2).numpy(),
                    np.swapaxes(x, 0, 2), msg=f"transpose {dev}")
        both_devices(body)

    def test_reshape_flatten(self):
        x = self.x
        def body(dev):
            self.ac(torch.reshape(torch.tensor(x), (6, 4)).numpy(), x.reshape(6, 4),
                    msg=f"reshape {dev}")
            self.ac(torch.flatten(torch.tensor(x)).numpy(), x.reshape(-1),
                    msg=f"flatten {dev}")
            self.ac(torch.flatten(torch.tensor(x), 1).numpy(), x.reshape(2, -1),
                    msg=f"flatten start_dim {dev}")
        both_devices(body)

    def test_squeeze_scalar_numpy_export(self):
        def body(dev):
            scalar = torch.ones((1, 1)).squeeze()
            exported = scalar.detach().cpu().numpy()
            self.assertEqual(exported.shape, (), f"squeezed scalar numpy shape {dev}")
            self.assertEqual(exported.tolist(), 1.0, f"squeezed scalar value {dev}")
            self.assertEqual(scalar.tolist(), 1.0, f"squeezed Tensor.tolist {dev}")
        both_devices(body)

    def test_squeeze_unsqueeze(self):
        x = np.random.RandomState(3).randn(2, 1, 3).astype("float32")
        def body(dev):
            self.ac(torch.squeeze(torch.tensor(x)).numpy(), x.squeeze(),
                    msg=f"squeeze {dev}")
            self.ac(torch.unsqueeze(torch.tensor(x), 0).numpy(), x[None],
                    msg=f"unsqueeze {dev}")
        both_devices(body)

    def test_cat_out_writes_through_view(self):
        def body(dev):
            flat = torch.zeros(8, dtype=torch.float32)
            out = flat.narrow(0, 2, 4)
            left = torch.tensor([1.0, 2.0], dtype=torch.float32)
            right = torch.tensor([3.0, 4.0], dtype=torch.float32)
            returned = torch.cat([left, right], out=out)
            self.assertIs(returned, out)
            self.ae(out.numpy(), np.array([1, 2, 3, 4], dtype=np.float32),
                    msg=f"cat out view {dev}")
            self.ae(flat.numpy(), np.array([0, 0, 1, 2, 3, 4, 0, 0], dtype=np.float32),
                    msg=f"cat out base {dev}")

        both_devices(body)

    def test_cat_stack(self):
        a = np.random.RandomState(4).randn(2, 3).astype("float32")
        b = np.random.RandomState(5).randn(2, 3).astype("float32")
        def body(dev):
            ta, tb = torch.tensor(a), torch.tensor(b)
            self.ac(torch.cat([ta, tb], dim=0).numpy(), np.concatenate([a, b], 0),
                    msg=f"cat0 {dev}")
            self.ac(torch.cat([ta, tb], dim=1).numpy(), np.concatenate([a, b], 1),
                    msg=f"cat1 {dev}")
            self.ac(torch.stack([ta, tb], dim=0).numpy(), np.stack([a, b], 0),
                    msg=f"stack0 {dev}")
            self.ac(torch.stack([ta, tb], dim=-1).numpy(), np.stack([a, b], -1),
                    msg=f"stack-1 {dev}")
        both_devices(body)


class TestComparisonWhere(Base):
    def test_where_frozen_result_grad_flags(self):
        def body(dev):
            condition = torch.tensor([[True, False]], device=dev)
            frozen = torch.tensor(0.0, device=dev)
            trainable = torch.ones((1, 2), device=dev, requires_grad=True)
            self.assertFalse(torch.where(condition, frozen, -3.0).requires_grad)
            self.assertTrue(torch.where(condition, trainable, frozen).requires_grad)
            with torch.no_grad():
                self.assertFalse(torch.where(condition, trainable, frozen).requires_grad)
            self.assertFalse(frozen.requires_grad)
            self.assertTrue(trainable.requires_grad)

        both_devices(body)

    def test_clamp_boundary_gradient_matches_torch(self):
        values = np.array(
            [-1.10, -1.00, -0.50, 0.50, 1.00, 1.10], dtype="float32"
        )
        expected = np.array([0, 1, 1, 1, 1, 0], dtype="float32")

        def body(dev):
            x = torch.tensor(values, requires_grad=True)
            (gradient,) = torch.autograd.grad(
                torch.clamp(x, min=-1.0, max=1.0).sum(), x
            )
            self.ae(gradient.numpy(), expected, msg=f"clamp boundary grad {dev}")

        both_devices(body)

    def test_clamp_tensor_bound_gradients_match_torch(self):
        values = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype="float32")
        lower = np.array([-1.0, -0.4, -0.2, 0.5, 1.1], dtype="float32")
        upper = np.array([-0.9, -0.3, 0.2, 0.5, 1.0], dtype="float32")
        expected = (
            np.array([1, 0, 1, 1, 0], dtype="float32"),
            np.array([0, 1, 0, 0, 0], dtype="float32"),
            np.array([0, 0, 0, 0, 1], dtype="float32"),
        )

        def body(dev):
            x = torch.tensor(values, requires_grad=True)
            min_value = torch.tensor(lower, requires_grad=True)
            max_value = torch.tensor(upper, requires_grad=True)
            gradients = torch.autograd.grad(
                torch.clamp(x, min=min_value, max=max_value).sum(),
                (x, min_value, max_value),
            )
            for name, gradient, reference in zip(
                ("input", "min", "max"), gradients, expected
            ):
                self.ae(
                    gradient.numpy(),
                    reference,
                    msg=f"clamp tensor {name} grad {dev}",
                )

        both_devices(body)

    def test_where(self):
        a = np.random.RandomState(6).randn(4, 5).astype("float32")
        b = np.random.RandomState(7).randn(4, 5).astype("float32")
        def body(dev):
            ta, tb = torch.tensor(a), torch.tensor(b)
            self.ac(torch.where(ta > tb, ta, tb).numpy(), np.where(a > b, a, b),
                    msg=f"where {dev}")
        both_devices(body)

    def test_comparisons(self):
        a = np.random.RandomState(8).randn(3, 3).astype("float32")
        b = np.random.RandomState(9).randn(3, 3).astype("float32")
        def body(dev):
            ta, tb = torch.tensor(a), torch.tensor(b)
            self.ae((ta > tb).numpy(), a > b, msg=f"gt {dev}")
            self.ae((ta != tb).numpy(), a != b, msg=f"ne {dev}")
            self.ae((ta <= tb).numpy(), a <= b, msg=f"le {dev}")
            self.ac(torch.maximum(ta, tb).numpy(), np.maximum(a, b), msg=f"maximum {dev}")
            self.ac(torch.minimum(ta, tb).numpy(), np.minimum(a, b), msg=f"minimum {dev}")
        both_devices(body)

    def test_ne_after_detach_shared_graph(self):
        # Regression for verl CISPO metrics: when a clamped tensor is also used
        # through detach() in a loss graph, torch-facing != must still compare
        # the original values, not the stop-grad alias.
        old = np.array([[-1.0, -1.0, -1.0, -1.0]], dtype="float32")
        new = old + np.array([[0.0, 0.01, 0.30, -0.40]], dtype="float32")
        ref_ratio = np.exp(new - old)
        ref_clipped = np.clip(ref_ratio, 0.82, 1.25)
        ref_ne = ref_ratio != ref_clipped

        def body(dev):
            old_t = torch.tensor(old)
            new_t = torch.tensor(new)
            new_t.requires_grad_(True)
            ratio = torch.exp(torch.clamp(new_t - old_t, min=-20.0, max=20.0))
            clipped = torch.clamp(ratio, 0.82, 1.25)
            loss = (clipped.detach() * new_t).sum()
            got = (ratio != clipped).numpy()
            self.ae(got, ref_ne, msg=f"ne shared detach {dev}")
            loss.backward()

        both_devices(body)


class TestCumulative(Base):
    def test_cumsum(self):
        x = np.random.RandomState(10).randn(3, 4).astype("float32")
        def body(dev):
            self.ac(torch.cumsum(torch.tensor(x), dim=1).numpy(), np.cumsum(x, axis=1),
                    rtol=1e-5, atol=1e-5, msg=f"cumsum {dev}")
        both_devices(body)

    def test_cumsum_out_slice(self):
        def body(dev):
            lengths = torch.tensor([2, 5], dtype=torch.long)
            offsets = torch.zeros(3, dtype=torch.long)
            ret = torch.cumsum(lengths, dim=0, out=offsets[1:])
            self.ae(ret.numpy(), np.array([2, 7]), msg=f"cumsum ret {dev}")
            self.ae(offsets.numpy(), np.array([0, 2, 7]), msg=f"cumsum slice out {dev}")

        both_devices(body)

    def test_cumsum_out_advanced_index_does_not_write_parent(self):
        def body(dev):
            lengths = torch.tensor([2, 5], dtype=torch.long)
            offsets = torch.zeros(3, dtype=torch.long)
            out = offsets[torch.tensor([1, 2], dtype=torch.long)]
            ret = torch.cumsum(lengths, dim=0, out=out)
            self.ae(ret.numpy(), np.array([2, 7]), msg=f"cumsum advanced ret {dev}")
            self.ae(offsets.numpy(), np.array([0, 0, 0]), msg=f"cumsum advanced parent {dev}")
            self.assertIsNone(getattr(out, "_torch_index_parent", None))

        both_devices(body)

    def test_cumprod(self):
        x = np.random.RandomState(11).rand(3, 4).astype("float32") + 0.5
        def body(dev):
            self.ac(torch.cumprod(torch.tensor(x), dim=1).numpy(), np.cumprod(x, axis=1),
                    rtol=1e-4, msg=f"cumprod {dev}")
        both_devices(body)


class TestGather(Base):
    def test_gather(self):
        x = np.random.RandomState(12).randn(3, 4).astype("float32")
        idx = np.array([[0, 1, 2, 3], [3, 2, 1, 0], [1, 1, 1, 1]], dtype="int64")
        def body(dev):
            g = torch.gather(torch.tensor(x), 1, torch.tensor(idx)).numpy()
            self.ac(g, np.take_along_axis(x, idx, axis=1), msg=f"gather {dev}")
        both_devices(body)

    def test_index_select(self):
        x = np.random.RandomState(13).randn(5, 4).astype("float32")
        idx = np.array([0, 2, 4], dtype="int64")
        def body(dev):
            g = torch.index_select(torch.tensor(x), 0, torch.tensor(idx)).numpy()
            self.ac(g, x[idx], msg=f"index_select {dev}")
        both_devices(body)


class TestNestedTensor(Base):
    def test_nested_tensor_identity(self):
        class OtherTensor(torch.Tensor):
            pass

        class Pretender:
            is_nested = True

        def body(dev):
            items = [
                torch.tensor([1, 2, 3], device=dev),
                torch.tensor([1], device=dev),
                torch.tensor([1, 2], device=dev),
            ]
            with jt.flag_scope(backend_fallback="error"):
                nested = torch.nested.nested_tensor(items)
                self.assertIsInstance(nested, torch.Tensor)
                self.assertTrue(torch.is_tensor(nested))
                self.assertTrue(nested.is_nested)
                self.assertNotIsInstance(nested, jt.Var)
                self.assertNotIsInstance(nested, OtherTensor)
                self.assertNotIsInstance(nested, torch.nn.Parameter)
                self.assertFalse(issubclass(type(nested), OtherTensor))
                self.assertFalse(issubclass(type(nested), torch.nn.Parameter))
                dense = torch.ones(2, device=dev)
                parameter = torch.nn.Parameter(dense)
                for tensor in (dense, parameter, dense.as_subclass(OtherTensor)):
                    self.assertIsInstance(tensor, torch.Tensor)
                    self.assertTrue(torch.is_tensor(tensor))
                self.assertIsInstance(parameter, torch.nn.Parameter)
                for obj in (Pretender(), items, jt.array([1])):
                    self.assertNotIsInstance(obj, torch.Tensor)
                    self.assertFalse(torch.is_tensor(obj))

        both_devices(body)

    def test_nested_jagged_basic(self):
        def body(dev):
            items = [torch.arange(2), torch.arange(3) + 10, torch.arange(4) + 20]
            nested = torch.nested.as_nested_tensor(items, layout=torch.jagged)

            self.assertIsInstance(nested, torch.Tensor)
            self.assertTrue(torch.is_tensor(nested))
            self.assertTrue(issubclass(type(nested), torch.Tensor))
            self.assertTrue(hasattr(nested, "values") and hasattr(nested, "offsets"))
            self.assertTrue(nested.is_nested)
            self.assertEqual(nested.layout, torch.jagged)
            self.assertEqual(len(nested.shape), 2)
            self.assertEqual(nested.shape[0], 3)
            self.assertRegex(repr(nested.shape[1]), r"^j\d+$")
            self.ae(nested.values().numpy(), np.array([0, 1, 10, 11, 12, 20, 21, 22, 23]), msg=f"values {dev}")
            self.ae(nested.offsets().numpy(), np.array([0, 2, 5, 9]), msg=f"offsets {dev}")
            self.ae(nested[1].numpy(), np.array([10, 11, 12]), msg=f"scalar index {dev}")

            selected = nested[torch.tensor([2, 0])]
            self.ae(selected.values().numpy(), np.array([20, 21, 22, 23, 0, 1]), msg=f"selected values {dev}")
            self.ae(selected.offsets().numpy(), np.array([0, 4, 6]), msg=f"selected offsets {dev}")
            self.ae(nested.to_padded_tensor(-1, output_size=(3, 5)).numpy(),
                    np.array([[0, 1, -1, -1, -1], [10, 11, 12, -1, -1], [20, 21, 22, 23, -1]]),
                    msg=f"padded output_size {dev}")

            rebuilt = torch.nested.nested_tensor_from_jagged(nested.values(), nested.offsets())
            self.assertIsInstance(rebuilt, torch.Tensor)
            self.assertTrue(torch.is_tensor(rebuilt))
            self.assertTrue(torch.equal(nested, rebuilt))
            via_nested_tensor = torch.nested.nested_tensor(items, layout=torch.jagged)
            self.assertTrue(torch.equal(nested, via_nested_tensor))
            from torch.nested._internal.nested_tensor import NestedTensor
            self.assertIs(NestedTensor, type(nested))

        both_devices(body)

    def test_nested_tensor_row_dtype_and_device(self):
        def body(dev):
            rows = [[1, 2, 3], [1], [1, 2]]
            with jt.flag_scope(backend_fallback="error"):
                nested = torch.nested.nested_tensor(rows, device=dev)
                self.assertEqual(nested.device.type, dev)
                self.assertEqual(nested.dtype, torch.int64)
                self.assertEqual([row.tolist() for row in nested.unbind()], rows)
                for row in nested.unbind():
                    self.assertIsInstance(row, torch.Tensor)
                    self.assertEqual(row.device.type, dev)
                    self.assertEqual(row.dtype, torch.int64)
                converted = torch.nested.nested_tensor(rows, dtype=torch.float32, device=dev)
                self.assertEqual(converted.dtype, torch.float32)
                self.assertEqual(converted.device.type, dev)

        both_devices(body)

    def test_as_nested_tensor_positional_options_preserve_gradients(self):
        def body(dev):
            rows = [torch.tensor(row, device="cpu", requires_grad=True)
                    for row in ([1., 2.], [3.])]
            with jt.flag_scope(backend_fallback="error"):
                nested = torch.nested.as_nested_tensor(rows, torch.float64, dev, torch.jagged)
                self.assertEqual(nested.dtype, torch.float64)
                self.assertEqual(nested.device.type, dev)
                self.assertEqual(nested.layout, torch.jagged)
                values = nested.values()
                (values * values).sum().backward()
                for row, expected in zip(rows, ([2., 4.], [6.])):
                    self.assertEqual(row.grad.dtype, row.dtype)
                    self.assertEqual(row.grad.device, row.device)
                    self.ae(row.grad.cpu().numpy(), expected)

        both_devices(body)

    def test_nested_tensor_requires_keyword_options(self):
        with self.assertRaises(TypeError):
            torch.nested.nested_tensor([[1], [2, 3]], torch.float64)


class TestTypeAndDeviceSemantics(Base):
    def test_type_as_inherits_dtype_and_device(self):
        def body(dev):
            source = torch.tensor([1, 2], dtype=torch.int32)
            target = torch.tensor([0, 0], dtype=torch.float32, device=dev)
            converted = source.type_as(target)
            self.assertEqual(converted.dtype, target.dtype)
            self.assertEqual(converted.is_cuda, target.is_cuda)
            self.ae(converted.detach().cpu().numpy(),
                    np.array([1, 2], dtype=np.float32),
                    msg=f"type_as values {dev}")

        both_devices(body)

    def test_reflected_scalar_pow_keeps_tensor_device(self):
        def body(dev):
            exponent = torch.arange(0, 8, 2, dtype=torch.float32, device=dev) / 8
            result = 2.0 ** exponent
            self.assertEqual(result.is_cuda, dev == "cuda")
            self.ac(
                result.detach().cpu().numpy(),
                np.power(2.0, exponent.detach().cpu().numpy()),
                msg=f"reflected pow device {dev}",
            )

        both_devices(body)


class TestShapeMetadata(Base):
    def test_expand_accepts_scalar_tensor_dimensions(self):
        """Scalar tensor dimensions are valid metadata in ``Tensor.expand``."""
        def body(dev):
            source = torch.tensor([[1, 2, 3]], dtype=torch.int64, device=dev)
            width = torch.tensor([3], dtype=torch.int64, device=dev)[0]
            expanded = source.expand(-1, width)
            self.assertEqual(tuple(expanded.shape), (1, 3))
            self.ae(expanded.numpy(),
                    np.array([[1, 2, 3]], dtype=np.int64), msg=f"expand {dev}")
            grid = torch.arange(width)
            self.assertEqual(grid.device.type, dev, f"arange scalar placement {dev}")
            self.ae(grid.numpy(), np.arange(3, dtype=np.int64), msg=f"arange scalar {dev}")
            rounded = torch.tensor([-1.2, 0.1, 2.9], device=dev)
            self.assertIs(rounded.floor_(), rounded)
            self.ac(rounded.numpy(), np.floor([-1.2, 0.1, 2.9]), msg=f"floor_ {dev}")

        both_devices(body)

    def test_expand_accepts_size_like_shape_argument(self):
        """``Tensor.shape`` itself is a valid single ``expand`` argument."""
        def body(dev):
            source = torch.zeros(6, 3, 4, device=dev)
            mask = torch.zeros(2, 3, dtype=torch.bool, device=dev)
            view = mask.flatten()[:, None, None]
            expanded = view.expand(source.shape)
            self.assertEqual(tuple(expanded.shape), (6, 3, 4))
            self.ae(expanded.numpy(), np.zeros((6, 3, 4), dtype=bool),
                    msg=f"size-like expand {dev}")
            self.assertEqual(tuple(view.expand(tuple(source.shape)).shape), (6, 3, 4))
            self.assertEqual(tuple(view.expand(6, 3, 4).shape), (6, 3, 4))

        both_devices(body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
