"""Portable Topk keeps dimensions/options and the shared selection seam."""
import numpy as np
import pytest
import jittor as jt


@pytest.mark.parametrize("dim,k", [(0, 2), (1, 3), (-1, 3), (None, 3)])
@pytest.mark.parametrize("largest", [False, True])
@pytest.mark.parametrize("sorted", [False, True])
def test_cpu_topk_options_keep_portable_values_and_indices(dim, k, largest, sorted):
    source = np.array([[8., -1., 3., 11., 0.], [4., 13., 9., -2., 6.],
                       [7., 2., 14., 5., 12.]], dtype=np.float32)
    axis = -1 if dim is None else dim
    order = np.argsort(-source if largest else source, axis=axis)
    ids = np.take(order, np.arange(k), axis=axis)
    with jt.runtime.scope(use_cuda=0), jt.no_grad():
        values, indices = jt.topk(jt.array(source), k, dim, largest, sorted)
        np.testing.assert_array_equal(values.numpy(), np.take_along_axis(source, ids, axis))
        np.testing.assert_array_equal(indices.numpy(), ids)
        assert str(indices.dtype) == "int64"


def test_native_topk_passes_normalized_arguments_once_to_shared_selector(monkeypatch):
    from jittor.ops import sorting
    selected, calls = [], []
    result = (object(), object())
    def kernel(*args):
        calls.append(args)
        return result
    def select(name, *args):
        selected.append((name, args))
        return kernel
    monkeypatch.setattr(sorting, "select_kernel", select)
    with jt.runtime.scope(use_cuda=0):
        x = jt.ones((2, 17))
        assert sorting.topk(x, 3, -1, True, True) is result
    arguments = (x, 3, 1, True, True)
    assert selected == [("tensor.topk", arguments)] and calls == [arguments]


@pytest.mark.parametrize("use_cuda", [0, 1])
def test_native_topk_empty_scalar_and_bounds(use_cuda):
    if use_cuda and not jt.has_cuda:
        pytest.skip("CUDA unavailable")
    with jt.runtime.scope(use_cuda=use_cuda), jt.no_grad():
        x2 = jt.zeros((0, 4), dtype="float32")
        v2, i2 = jt.topk(x2, 2, dim=-1)
        assert tuple(v2.shape) == (0, 2) and tuple(i2.shape) == (0, 2)
        assert str(i2.dtype) == "int64"
        assert v2.placement_backend == x2.placement_backend
        assert i2.placement_backend == x2.placement_backend

        v3, i3 = jt.topk(jt.zeros((2, 0, 4), dtype="float32"), 2, dim=2)
        assert tuple(v3.shape) == (2, 0, 2) and tuple(i3.shape) == (2, 0, 2)

        v0, i0 = jt.topk(jt.ones((3, 4), dtype="float32"), 0, dim=-1)
        assert tuple(v0.shape) == (3, 0) and tuple(i0.shape) == (3, 0)
        assert str(i0.dtype) == "int64"

        scalar = jt.array(5.0, dtype="float32")
        for k in (0, 1):
            vs, is_ = jt.topk(scalar, k)
            assert tuple(vs.shape) == () and tuple(is_.shape) == ()
            assert float(vs.item()) == 5.0 and int(is_.item()) == 0
            assert str(is_.dtype) == "int64"
            assert vs.placement_backend == scalar.placement_backend
            assert is_.placement_backend == scalar.placement_backend

        if use_cuda:
            cpu_empty = jt.zeros((0, 4), dtype="float32").cpu()
            vc, ic = jt.topk(cpu_empty, 2, dim=-1)
            assert tuple(vc.shape) == (0, 2) and vc.placement_backend == 0 and ic.placement_backend == 0
            gpu_empty = jt.zeros((0, 4), dtype="float32").cuda()
            with jt.runtime.scope(use_cuda=0):
                vg, ig = jt.topk(gpu_empty, 2, dim=-1)
            assert tuple(vg.shape) == (0, 2) and vg.placement_backend == 1 and ig.placement_backend == 1

        with pytest.raises(RuntimeError, match="selected index k out of range"):
            jt.topk(jt.zeros((0, 4), dtype="float32"), -1, dim=-1)
        with pytest.raises(RuntimeError, match="selected index k out of range"):
            jt.topk(jt.zeros((0, 4), dtype="float32"), 5, dim=-1)
        with pytest.raises(RuntimeError, match="selected index k out of range"):
            jt.topk(jt.zeros((2, 0), dtype="float32"), 100, dim=1)
        with pytest.raises(RuntimeError, match="selected index k out of range"):
            jt.topk(jt.zeros((0,), dtype="float32"), 5)
        with pytest.raises(RuntimeError, match="selected index k out of range"):
            jt.topk(jt.ones((3, 4), dtype="float32"), 5, dim=-1)
        with pytest.raises(RuntimeError, match="selected index k out of range"):
            jt.topk(scalar, 2)
        with pytest.raises(IndexError, match="Dimension out of range"):
            jt.topk(jt.zeros((0, 4), dtype="float32"), 2, dim=5)
        with pytest.raises(IndexError, match="Dimension out of range"):
            jt.topk(scalar, 1, dim=1)
        for bad_k in (True, 1.9, -0.5, "1"):
            with pytest.raises(TypeError):
                jt.topk(jt.ones((3, 4), dtype="float32"), bad_k)

    # Empty topk outputs keep the autograd chain to input (zero gradient of input shape).
    with jt.runtime.scope(use_cuda=use_cuda):
        x_nonempty = jt.ones((3, 4), dtype="float32")
        v_zero_k, _ = jt.topk(x_nonempty, 0, dim=-1)
        gx_zero_k = jt.grad(v_zero_k.sum(), x_nonempty)
        assert tuple(gx_zero_k.shape) == (3, 4)
        np.testing.assert_array_equal(gx_zero_k.numpy(), np.zeros((3, 4), dtype=np.float32))

        x_empty = jt.zeros((0, 4), dtype="float32")
        v_empty, _ = jt.topk(x_empty, 2, dim=-1)
        gx_empty = jt.grad(v_empty.sum(), x_empty)
        assert tuple(gx_empty.shape) == (0, 4)

    if use_cuda:
        from jittor._core.var import device_scope_like
        with jt.runtime.scope(use_cuda=1), jt.no_grad():
            cpu_ref = jt.zeros((1,), dtype="float32").cpu()
            gpu_empty = jt.zeros((0, 4), dtype="float32").cuda()
            with device_scope_like(cpu_ref):
                vg_p, ig_p = jt.topk(gpu_empty, 2, dim=-1)
            assert vg_p.placement_backend == 1 and ig_p.placement_backend == 1


@pytest.mark.parametrize("use_cuda", [0, 1])
def test_native_softmax_and_reduce_zero_dim(use_cuda):
    if use_cuda and not jt.has_cuda:
        pytest.skip("CUDA unavailable")
    with jt.runtime.scope(use_cuda=use_cuda):
        x = jt.array(2.0, dtype="float32")
        for dim in (None, 0, -1):
            s = jt.nn.softmax(x, dim=dim)
            ls = jt.nn.log_softmax(x, dim=dim)
            assert tuple(s.shape) == () and float(s.item()) == pytest.approx(1.0)
            assert tuple(ls.shape) == () and float(ls.item()) == pytest.approx(0.0)
            gs = jt.grad(s, x)
            gls = jt.grad(ls, x)
            assert float(gs.item()) == pytest.approx(0.0)
            assert float(gls.item()) == pytest.approx(0.0)

        for special in (float("nan"), float("inf"), float("-inf")):
            xs = jt.array(special, dtype="float32")
            s_bad = jt.nn.softmax(xs, dim=0)
            ls_bad = jt.nn.log_softmax(xs, dim=0)
            assert np.isnan(float(s_bad.item()))
            assert np.isnan(float(ls_bad.item()))
            assert np.isnan(float(jt.grad(s_bad, xs).item()))
            assert np.isnan(float(jt.grad(ls_bad, xs).item()))

        with pytest.raises(IndexError):
            jt.nn.softmax(x, dim=1)
        with pytest.raises(IndexError):
            jt.nn.softmax(x, dim=np.int64(3))
        for bad_dim in (0.5, False):
            with pytest.raises(TypeError):
                jt.nn.softmax(x, dim=bad_dim)
        with pytest.raises(jt.JittorIndexError, match="no dimensions to reduce"):
            jt.sum(x, dim=0)
