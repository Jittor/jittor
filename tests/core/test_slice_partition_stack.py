"""A full integer-slice adjoint is a stack, including strided gradients."""
import numpy as np

import jittor as jt
from _helpers.common import JittorTestCase
from _helpers.device_types import instantiate_device_type_tests


class _Planes(jt.Function):
    """Exercise the layout produced by a packed projection backward."""

    def execute(self, q, k, v):
        return q + k + v

    def grad(self, dy):
        data = np.arange(2 * 9 * 3 * 2 * 8, dtype=np.float32)
        packed = jt.array(data.reshape(2, 9, 3, 2, 8)).stop_grad()
        planes = packed._storage_permute((2, 0, 3, 1, 4))
        return planes[0], planes[1], planes[2]


class TestSlicePartitionStack(JittorTestCase):
    def test_packed_gradient_keeps_each_logical_edge(self, device):
        with jt.flag_scope(transpose_storage_view=1):
            shape = (2, 9, 3, 2, 8)
            source = jt.ones(shape).start_grad()
            pieces = [source[:, :, i] for i in range(3)]
            views = [part.transpose(0, 2, 1, 3) for part in pieces]
            output = _Planes.apply(*views)
            grads = jt.grad(output.sum(), [source, *pieces, *views])
            if device == "cuda":
                self.assertEqual(grads[0]._producer_name(), "fast_cat_n")
                inputs = grads[0]._inputs()
                self.assertEqual(len(inputs), 3)
                for value in inputs:
                    self.assertEqual(tuple(value.shape), (2, 9, 2, 8))
                    self.assertFalse(value._storage_is_contiguous())
            jt.sync(grads, True, False)
            expected = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            np.testing.assert_array_equal(grads[0].numpy(), expected)
            for i in range(3):
                part = expected[:, :, i]
                np.testing.assert_array_equal(grads[1 + i].numpy(), part)
                np.testing.assert_array_equal(grads[4 + i].numpy(), part.transpose(0, 2, 1, 3))

    def test_axis_order_and_higher_derivative(self, device):
        for axis in (0, 1, 2):
            with self.subTest(axis=axis):
                data = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
                x = jt.array(data).start_grad()
                weights = np.empty_like(data)
                terms = []
                for i, weight in [(-1, 3.), (0, 5.), (1, -2.)]:
                    index = (slice(None),) * axis + (i,)
                    piece = x.reshape(3, 3, 3)[index]
                    weights[index] = weight
                    terms.append((piece * piece).sum() * weight)
                grad = jt.grad(sum(terms), x, retain_graph=True)
                second = jt.grad(grad.sum(), x)
                np.testing.assert_array_equal(grad.numpy(), 2 * data * weights)
                np.testing.assert_array_equal(second.numpy(), 2 * weights)

    def test_mixed_rank_and_incomplete_partitions(self, device):
        x = jt.ones((2, 5, 3)).start_grad()
        first = x[:, 0].sum()
        middle = x[:, 1:4].sum()
        last = x[:, -1].sum()
        for loss, values in [(first + 2 * middle - last, [1, 2, 2, 2, -1]),
                             (first + 2 * last, [1, 0, 0, 0, 2]),
                             (middle + x[:, 2].sum(), [0, 1, 2, 1, 0])]:
            expected = np.broadcast_to(np.array(values)[None, :, None], (2, 5, 3))
            np.testing.assert_array_equal(jt.grad(loss, x, retain_graph=True).numpy(), expected)


instantiate_device_type_tests(TestSlicePartitionStack, globals(), only_for=("cpu", "cuda"))
