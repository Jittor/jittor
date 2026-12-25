"""Behavioral regressions shared with the PyTorch 2.14 reference runtime."""

from contextlib import contextmanager

import numpy as np
import pytest
import torch
import torch.utils.checkpoint as checkpoint


_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]


def _assert_placement(device, *tensors):
    for tensor in tensors:
        assert tensor.device.type == device
        if hasattr(tensor, "location") and tensor.numel():
            tensor.sync()
            assert tensor.location() == ("device" if device == "cuda" else "cpu")


@pytest.mark.parametrize("device", _DEVICES)
def test_lu_factor_solve_device_and_gradients(device, monkeypatch):
    matrix = [[1., 3.], [4., 2.]]
    a = torch.tensor(matrix, device=device, requires_grad=True)
    b = torch.tensor([[2.], [3.]], device=device, requires_grad=True)
    with monkeypatch.context() as patch:
        def forbid_numpy(*args, **kwargs):
            pytest.fail("LU copied its input to NumPy")
        patch.setattr(torch.Tensor, "numpy", forbid_numpy)
        lu, piv = torch.linalg.lu_factor(a)
        x = torch.linalg.lu_solve(lu, piv, b)
        da, db = torch.autograd.grad(x.sum(), (a, b))
    _assert_placement(device, x, da, db, lu, piv)
    np.testing.assert_array_equal(piv.cpu().tolist(), [2, 2])
    solution = np.linalg.solve(matrix, [[2.], [3.]])
    adjoint = np.linalg.solve(np.transpose(matrix), np.ones((2, 1)))
    np.testing.assert_allclose(x.detach().cpu().tolist(), solution, atol=1e-5)
    np.testing.assert_allclose(db.cpu().tolist(), adjoint, atol=1e-5)
    np.testing.assert_allclose(da.cpu().tolist(), -adjoint @ solution.T, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_csr_grad_and_exact_integer_scan(device, monkeypatch):
    values = torch.tensor([3., 4., 5.], device=device, requires_grad=True)
    sparse = torch.sparse_csr_tensor([0, 2, 2, 3], [0, 2, 1], values,
                                     size=(3, 3), device=device)
    weights = torch.arange(9, device=device).reshape(3, 3)
    data = torch.tensor([[2**40 + 1, 3, -2], [-1, 0, 4]], device=device)
    with monkeypatch.context() as patch:
        def forbid_numpy(*args, **kwargs):
            pytest.fail("CSR or cumprod copied its input to NumPy")
        patch.setattr(torch.Tensor, "numpy", forbid_numpy)
        dense = sparse.to_dense()
        grad, = torch.autograd.grad((dense * weights).sum(), (values,))
        scanned = torch.cumprod(data, dim=-1)
    _assert_placement(device, dense, grad, scanned)
    assert grad.cpu().tolist() == [0., 2., 7.]
    assert dense.detach().cpu().tolist() == [[3., 0., 4.], [0., 0., 0.], [0., 5., 0.]]
    assert scanned.cpu().tolist() == [[2**40 + 1, 3 * (2**40 + 1), -6 * (2**40 + 1)], [-1, 0, 0]]


@pytest.mark.parametrize("device", _DEVICES)
def test_ndtri_tail_and_domain(device):
    p = torch.tensor([1e-30, 1e-10, 0.5, 0., 1., -0.1, 1.1], device=device)
    result = torch.special.ndtri(p)
    _assert_placement(device, result)
    np.testing.assert_allclose(result.cpu().tolist(),
                               [-11.464025, -6.361341, 0., -np.inf, np.inf, np.nan, np.nan],
                               rtol=2e-6, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize("device", _DEVICES)
def test_lstsq_driver_outputs(device):
    a = torch.tensor([[1., 0.], [0., 2.], [0., 0.]], device=device)
    b = torch.ones(3, 1, device=device)
    for driver in (["gels"] if device == "cuda" else ["gels", "gelsy", "gelsd", "gelss"]):
        result = torch.linalg.lstsq(a, b, driver=driver)
        _assert_placement(device, *result)
        np.testing.assert_allclose(result.solution.cpu().tolist(), [[1.], [0.5]], atol=1e-6)
        if driver == "gelsy":
            assert result.residuals.numel() == 0
        else:
            np.testing.assert_allclose(result.residuals.cpu().tolist(), [1.], atol=1e-5)
        if driver == "gels":
            assert tuple(result.rank.shape) == (0,)
        else:
            assert tuple(result.rank.shape) == () and result.rank.item() == 2
        assert tuple(result.singular_values.shape) == ((2,) if driver in ("gelsd", "gelss") else (0,))
    diagonal = torch.tensor([[1., 0.], [0., 0.001]], device=device)
    solution = torch.linalg.lstsq(diagonal, b[:2], driver="gels", rcond=0.1).solution
    np.testing.assert_allclose(solution.cpu().tolist(), [[1.], [1000.]], rtol=1e-5)


def test_from_file_private_mapping_bounds(tmp_path):
    path = str(tmp_path / "weights")
    for contents in (None, bytes([7])):
        if contents is not None:
            (tmp_path / "weights").write_bytes(contents)
        with pytest.raises(RuntimeError):
            torch.from_file(path, shared=False, size=2, dtype=torch.uint8)
    assert torch.from_file(path, dtype=torch.uint8).numel() == 0
    assert torch.from_file(path, size=1, dtype=torch.uint8).tolist() == [7]
    (tmp_path / "weights").write_bytes(bytes([7, 0]))
    mapped = torch.from_file(path, shared=True, size=2, dtype=torch.uint8)
    mapped[1] = 16
    assert mapped.tolist() == [7, 16]
    assert (tmp_path / "weights").read_bytes() == bytes([7, 16])


def test_collect_all_waits_for_last_child():
    first, second = torch.futures.Future(), torch.futures.Future()
    combined = torch.futures.collect_all([first, second, first])
    callback = combined.then(lambda fut: [child.wait() for child in fut.wait()])
    second.set_result(22)
    assert not combined.done() and not callback.done()
    first.set_result(11)
    assert callback.wait() == [11, 22, 11]
    assert torch.futures.collect_all([]).wait() == []

    def broken_callback(future):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        first.then(broken_callback).wait()

    failed, pending = torch.futures.Future(), torch.futures.Future()
    aggregate = torch.futures.collect_all([failed, pending])
    failed.set_exception(ValueError("child failed"))
    assert not aggregate.done()
    pending.set_result(1)
    with pytest.raises(ValueError, match="child failed"):
        aggregate.wait()


def test_collect_all_defers_explicit_errors_in_input_order():
    first, second, last = (torch.futures.Future() for _ in range(3))
    pair = torch.futures.collect_all([first, second])
    combined = torch.futures.collect_all([pair, last])
    second.set_exception(TypeError("second"))
    assert not pair.done()
    first.set_exception(ValueError("first"))
    assert pair.done() and not combined.done()
    with pytest.raises(ValueError, match="first"):
        pair.value()
    last.set_result(0)
    with pytest.raises(ValueError, match="first"):
        combined.wait()


def test_collect_all_callback_error_takes_priority_over_deferred_error():
    first, source, last = (torch.futures.Future() for _ in range(3))

    def fail(_):
        raise RuntimeError("callback failed")

    group = torch.futures.collect_all([first, source.then(fail), last])
    first.set_exception(ValueError("deferred"))
    assert not group.done()
    source.set_result(1)
    assert group.done()
    with pytest.raises(RuntimeError, match="callback failed"):
        group.wait()
    last.set_result(2)


def test_checkpoint_generator_scopes_one_forward():
    calls = []

    @contextmanager
    def scope():
        calls.append("enter")
        try:
            yield
        finally:
            calls.append("exit")

    def forward(x):
        calls.append("forward")
        return x.square()

    x = torch.tensor([2.], requires_grad=True)
    gen = checkpoint._checkpoint_without_reentrant_generator(
        forward, True, lambda: (scope(), scope()), "default", False, True, x)
    next(gen)
    result = forward(x)
    with pytest.raises(StopIteration):
        next(gen)
    assert calls == ["enter", "forward", "exit"]
    grad, = torch.autograd.grad(result.sum(), (x,))
    assert grad.item() == 4.


def test_sobol_balance_and_reset():
    engine = torch.quasirandom.SobolEngine(3, scramble=True)
    initial = engine.draw_base2(2)
    with pytest.raises(ValueError):
        engine.draw_base2(1)
    assert torch.equal(initial, engine.reset().draw(4))
    assert engine.draw_base2(2).shape == (4, 3)


@pytest.mark.parametrize("device", _DEVICES)
def test_unbatched_instance_norm_spatial_axes(device):
    x = torch.arange(8, dtype=torch.float32, device=device).reshape(2, 2, 2)
    for track in (False, True):
        norm = torch.nn.InstanceNorm2d(2, track_running_stats=track, momentum=0.5, device=device)
        y = norm(x)
        _assert_placement(device, y)
        expected = (np.arange(4) - 1.5) / np.sqrt(1.25 + 1.e-5)
        np.testing.assert_allclose(y.cpu().tolist(), np.tile(expected, 2).reshape(2, 2, 2), atol=1e-5)
        if track:
            np.testing.assert_allclose(norm.running_mean.cpu().tolist(), [0.75, 2.75])
            np.testing.assert_allclose(norm.running_var.cpu().tolist(), [4 / 3, 4 / 3], rtol=1e-6)
            assert norm.num_batches_tracked.item() == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_empty_bfloat16_linear_gradients(device):
    x = torch.empty((2, 0), device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.empty((3, 0), device=device, dtype=torch.bfloat16, requires_grad=True)
    b = torch.tensor([1., 2., 3.], device=device, dtype=torch.bfloat16, requires_grad=True)
    y = torch.nn.functional.linear(x, w, b)
    dx, dw, db = torch.autograd.grad(y.float().sum(), (x, w, b))
    _assert_placement(device, y, dx, dw, db)
    assert dx.shape == x.shape and dw.shape == w.shape
    assert y.float().cpu().tolist() == [[1., 2., 3.], [1., 2., 3.]]
    assert db.float().cpu().tolist() == [2., 2., 2.]
