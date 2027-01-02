"""Cumulative operations validate dtype before modifying the supplied output."""
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
@pytest.mark.parametrize("invalid", ["float64", "torch.float64", np.float64, np.dtype("float64"), object()])
def test_scan_rejects_non_torch_dtype_without_changing_out(op, invalid):
    x = torch.tensor([2, 3], dtype=torch.int32)
    out = torch.tensor([13., 17.], dtype=torch.float64)
    with pytest.raises(TypeError):
        getattr(torch, op)(x, 0, dtype=invalid, out=out)
    assert out.tolist() == [13., 17.]
    with pytest.raises(TypeError):
        getattr(x, op)(0, dtype=invalid)


@pytest.mark.parametrize("op,expected", [("cumsum", [2., 5.]), ("cumprod", [2., 6.])])
def test_scan_normalizes_scalar_types_before_out_validation(op, expected):
    x = torch.tensor([2, 3], dtype=torch.int32)
    out = torch.tensor([13., 17.], dtype=torch.float64)
    call = getattr(torch, op)
    with pytest.raises(RuntimeError):
        call(x, 0, dtype=torch.float32, out=out)
    assert out.tolist() == [13., 17.]
    assert call(x, 0, dtype=float, out=out) is out
    assert out.tolist() == expected
    assert call(x, 0).dtype == torch.int64
    assert getattr(x, op)(0, dtype=float).dtype == torch.float64
    assert getattr(x, op)(0, dtype=int).dtype == torch.int64


@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
@pytest.mark.parametrize("dtype", [bool, torch.bool])
def test_cpu_scan_rejects_explicit_boolean_accumulation(op, dtype):
    x = torch.tensor([1, 0], device="cpu")
    out = torch.zeros(2, dtype=torch.bool, device="cpu")
    call = getattr(torch, op)
    with pytest.raises(NotImplementedError):
        call(x, 0, dtype=dtype)
    with pytest.raises(NotImplementedError):
        getattr(x, op)(0, dtype=dtype)
    with pytest.raises(NotImplementedError):
        call(x, 0, out=out)
    assert out.tolist() == [False, False]
    with pytest.raises(RuntimeError):
        call(x, 0, dtype=torch.float32, out=out)


@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
@pytest.mark.parametrize("shape", [(), (0,), (2, 0)])
def test_cpu_scan_accepts_boolean_scalar_and_empty_outputs(op, shape):
    x = torch.ones(shape, device="cpu")
    out = torch.zeros(shape, device="cpu", dtype=torch.bool)
    call = getattr(torch, op)
    result = call(x, 0, dtype=torch.bool)
    assert call(x, 0, out=out) is out
    for value in (result, out):
        assert value.dtype == torch.bool
        assert tuple(value.shape) == shape
        assert value.tolist() == x.bool().tolist()


@pytest.mark.npu
def test_npu_scan_boolean_policy_and_std_zero_variance_grad():
    import jittor as jt
    from _helpers.capability import require_accelerator
    from jittor._runtime.fallback import forbid_backend_fallbacks

    require_accelerator("acl")
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        # Default bool cumsum promotes to int64 safely on NPU.
        b = torch.tensor([True, False, True], device="npu")
        cs = torch.cumsum(b, 0)
        assert cs.dtype == torch.int64 and cs.tolist() == [1, 1, 2]

        # Explicit bool / out=bool on nonempty NPU tensors must raise instead of reaching aclnnCumsum.
        out_b = torch.zeros(3, dtype=torch.bool, device="npu")
        for op in ("cumsum", "cumprod"):
            call = getattr(torch, op)
            with pytest.raises(NotImplementedError):
                call(b, 0, dtype=torch.bool)
            with pytest.raises(NotImplementedError):
                call(b, 0, out=out_b)
            assert out_b.tolist() == [False, False, False]

        # Scalar and empty bool scans succeed on NPU without calling aclnnCumsum.
        for shape in ((), (0,), (2, 0)):
            empty_x = torch.ones(shape, device="npu")
            for op in ("cumsum", "cumprod"):
                res = getattr(torch, op)(empty_x, 0, dtype=torch.bool)
                assert res.dtype == torch.bool and tuple(res.shape) == shape

        # Constant-row std backward must produce 0 (not NaN) while preserving NaN propagation.
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            for keepdim in (False, True):
                x = torch.ones((2, 4), device="npu", dtype=dt, requires_grad=True)
                torch.std(x, dim=1, correction=0, keepdim=keepdim).sum().backward()
                assert x.grad is not None and x.grad.dtype == dt
                assert torch.all(x.grad == 0).item(), (dt, keepdim, x.grad)

            x_nan = torch.tensor([[1.0, float("nan"), 1.0, 1.0]], device="npu", dtype=dt, requires_grad=True)
            torch.std(x_nan, dim=1, correction=0).sum().backward()
            assert torch.all(torch.isnan(x_nan.grad)).item(), (dt, x_nan.grad)

            for inf_val in (float("inf"), float("-inf")):
                x_inf = torch.tensor([[1.0, inf_val]], device="npu", dtype=dt, requires_grad=True)
                torch.std(x_inf, dim=1, correction=0).sum().backward()
                assert torch.all(torch.isnan(x_inf.grad)).item(), (dt, inf_val, x_inf.grad)

        from jittor.backends.acl.kernels.ops.cumsum_op import CumsumACL
        with pytest.raises(NotImplementedError):
            CumsumACL()(b, 0)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_torch_cumprod_cold_scan_bindings(device, monkeypatch):
    import numpy as np
    import jittor as jt
    import jittor.ops.scan as scan_mod

    # Simulate a fresh process where native jittor.ops.scan lazy globals have
    # not yet been populated by jt.cumsum / jt.cumprod.
    monkeypatch.setattr(scan_mod, "_JT_SCAN", None)
    monkeypatch.setattr(scan_mod, "_BACKEND_SCAN", None)
    monkeypatch.setattr(scan_mod, "_BACKEND_CUMMINMAX", None)
    monkeypatch.setattr(scan_mod, "_SCAN_BOUND", False)

    base = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 2.0, -1.0, 3.0]], device=device)
    # Pending (unfinished) input exercises scans.py -> _record_unified_cumprod(res, ...)
    pending = base + 1.0
    out = torch.cumprod(pending, dim=1)
    expected = np.cumprod(base.cpu().numpy() + 1.0, axis=1)
    np.testing.assert_allclose(out.cpu().numpy(), expected, rtol=1e-5, atol=1e-5)

    # Also verify exclusive-cumprod cat pattern and direct _cummax_min from cold state.
    monkeypatch.setattr(scan_mod, "_JT_SCAN", None)
    monkeypatch.setattr(scan_mod, "_BACKEND_SCAN", None)
    monkeypatch.setattr(scan_mod, "_BACKEND_CUMMINMAX", None)
    monkeypatch.setattr(scan_mod, "_SCAN_BOUND", False)
    excl = torch.cat([torch.ones_like(pending[:, :1]), torch.cumprod(pending, dim=1)[:, :-1]], dim=1)
    exp_excl = np.concatenate([np.ones((2, 1), dtype=np.float32), expected[:, :-1]], axis=1)
    np.testing.assert_allclose(excl.cpu().numpy(), exp_excl, rtol=1e-5, atol=1e-5)

    monkeypatch.setattr(scan_mod, "_JT_SCAN", None)
    monkeypatch.setattr(scan_mod, "_BACKEND_SCAN", None)
    monkeypatch.setattr(scan_mod, "_BACKEND_CUMMINMAX", None)
    monkeypatch.setattr(scan_mod, "_SCAN_BOUND", False)
    vals, idxs = scan_mod._cummax_min(pending, 1, True)
    np.testing.assert_allclose(vals.cpu().numpy(), np.maximum.accumulate(base.cpu().numpy() + 1.0, axis=1))
    assert idxs.shape == pending.shape
    del base, pending, out, excl, vals, idxs
    jt.gc()
