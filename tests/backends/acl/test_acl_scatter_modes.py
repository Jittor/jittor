"""Native scatter must include the destination when reducing duplicates."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("mode", ["max", "min", "multiply", "add"])
@pytest.mark.parametrize("inplace", [True, False])
def test_scatter_scalar_reduces_duplicates_on_last_axis(mode, inplace):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    base = np.array([[5., 2., -3.], [-1., 0., 8.]], dtype=np.float32)
    idx = np.array([[0, 0, 2], [2, 1, 2]], dtype=np.int32)
    ref = base.copy()
    op = {"max": np.maximum, "min": np.minimum, "multiply": np.multiply, "add": np.add}[mode]
    op.at(ref, (np.arange(2)[:, None], idx), 3.)
    with jt.flag_scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array(base.copy())
        call = x.scatter_ if inplace else x.scatter
        out = call(-1, jt.array(idx), jt.array(3.), reduce=mode)
        jt.sync([x, out])
        assert out.location() == "device"
        np.testing.assert_array_equal(out.numpy(), ref)
        np.testing.assert_array_equal(x.numpy(), ref if inplace else base)


def test_scatter_normalizes_multiply_and_tensor_scalar(monkeypatch):
    from jittor.backends.acl.kernels import tensor

    def record(x, dim, index, src, mode):
        assert dim == 0 and mode == "mul"
        return src

    monkeypatch.setattr(tensor, "ScatterACL", lambda: record)
    with jt.flag_scope(use_cuda=0):
        src = jt.array(2.)
        indices = jt.array([[1], [0]])
        out = tensor.scatter_acl(jt.ones((2, 3)), 0, indices, src, "multiply")
        np.testing.assert_array_equal(out.numpy(), [[2.], [2.]])
        assert src.ndim == 0


def _multiply_reference(base, index, source, weights):
    expanded = np.broadcast_to(source, index.shape)
    result, dx = base.copy(), weights.copy()
    ds = np.empty(index.shape, dtype=base.dtype)
    for row, col in np.ndindex(index.shape):
        dst = index[row, col]
        result[row, dst] *= expanded[row, col]
        dx[row, dst] *= expanded[row, col]
        # Independent product excluding this occurrence, including duplicates.
        derivative = weights[row, dst] * base[row, dst]
        for other in range(index.shape[1]):
            if other != col and index[row, other] == dst:
                derivative *= expanded[row, other]
        ds[row, col] = derivative
    return result, dx, ds.sum().reshape(()) if not source.ndim else ds


@pytest.mark.parametrize("mode", ["mul", "multiply"])
@pytest.mark.parametrize("source_case", ["matrix", "padded", 0., 3.])
@pytest.mark.parametrize("device", ["cpu", "acl"])
def test_scatter_product_weighted_gradients(monkeypatch, device, source_case, mode):
    if device == "acl":
        capability.require_accelerator("acl")
        scatter = jt.scatter
    else:
        # Exercise the ACL Function's tape and gradient formula on the host.
        # Replace only the CANN primitive with the equivalent native operation.
        from jittor.backends.acl.kernels import tensor
        from jittor.backends.acl.kernels.ops import gather_scatter_op

        def primitive(name, inputs, *, attributes, **kwargs):
            if name == "Gather":
                return [jt.gather(inputs[0], attributes["dim"], inputs[1])]
            assert name == "Scatter" and attributes["reduction"] == 2
            return [jt.scatter(inputs[0], attributes["axis"], inputs[1], inputs[2],
                               reduce="multiply")]

        monkeypatch.setattr(gather_scatter_op, "acl_code", primitive)
        scatter = tensor.scatter_acl

    base = np.array([[2., 0., -4., 7.], [3., -2., 0., 1.]], dtype=np.float32)
    indices = np.array([[0, 0, 1, 2, 2], [0, 1, 1, 2, 2]], dtype=np.int32)
    source = np.array([[3., -2., 5., 0., 7.], [0., 0., 0., 1., -3.]]
                      if source_case in ("matrix", "padded") else source_case, dtype=np.float32)
    weights = np.array([[.5, -2., 4., 7.], [3., -1., .25, 2.]], dtype=np.float32)
    reference = _multiply_reference(base, indices, source, weights)
    if source_case == "padded":
        padding = ((0, 1), (0, 1))
        source = np.pad(source, padding, constant_values=19.)
        reference = (*reference[:2], np.pad(reference[2], padding))
    with jt.flag_scope(use_cuda=int(device == "acl")), forbid_backend_fallbacks():
        x, src = jt.array(base.copy()).start_grad(), jt.array(source.copy()).start_grad()
        result = scatter(x, 1, jt.array(indices.copy()), src, reduce=mode)
        dx, ds = jt.grad((result * jt.array(weights)).sum(), [x, src])
        jt.sync([result, dx, ds], device_sync=True, weak_sync=False)
        for actual, expected in zip((result, dx, ds), reference):
            if device == "acl":
                assert actual.location() == "device"
            assert tuple(actual.shape) == expected.shape
            np.testing.assert_array_equal(actual.numpy(), expected)
