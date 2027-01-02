"""CPU + CUDA contract regression tests for F.multilabel_margin_loss and nn.MultiLabelMarginLoss."""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

_NON_FLOAT_DTYPES = (
    (torch.int64, "Long"),
    (torch.int32, "Int"),
    (torch.int16, "Short"),
    (torch.int8, "Char"),
    (torch.uint8, "Byte"),
    (torch.bool, "Bool"),
    (torch.complex64, "ComplexFloat"),
    (torch.complex128, "ComplexDouble"),
)

_HALF_DTYPES = (
    (torch.float16, "Half"),
    (torch.bfloat16, "BFloat16"),
)

_BAD_TARGET_DTYPES = (
    (torch.float32, "Float"),
    (torch.float16, "Half"),
    (torch.int32, "Int"),
    (torch.int16, "Short"),
    (torch.int8, "Char"),
    (torch.uint8, "Byte"),
    (torch.bool, "Bool"),
)


def _sample_inputs(device, dtype=torch.float32):
    x = torch.tensor(
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        dtype=dtype,
        device=device,
    )
    t = torch.tensor([[2, 0, 1], [1, -1, 0]], dtype=torch.int64, device=device)
    return x, t


@pytest.mark.parametrize("device", DEVICES)
def test_supported_float_forward_backward_and_reductions(device):
    x32, t = _sample_inputs(device, torch.float32)

    out_mean = F.multilabel_margin_loss(x32, t)
    assert out_mean.shape == () and out_mean.dtype == torch.float32 and out_mean.device.type == device
    assert float(out_mean.item()) == pytest.approx(1.0 / 3.0, abs=1e-6)

    out_none = F.multilabel_margin_loss(x32, t, reduction="none")
    assert out_none.shape == (2,) and out_none.dtype == torch.float32
    np.testing.assert_allclose(out_none.detach().cpu().numpy(), [0.0, 2.0 / 3.0], atol=1e-6)

    out_sum = F.multilabel_margin_loss(x32, t, reduction="sum")
    assert out_sum.shape == () and float(out_sum.item()) == pytest.approx(2.0 / 3.0, abs=1e-6)

    out_unbatched = F.multilabel_margin_loss(x32[0], t[0])
    assert out_unbatched.shape == () and float(out_unbatched.item()) == pytest.approx(0.0, abs=1e-6)

    out_unbatched_none = F.multilabel_margin_loss(x32[0], t[0], reduction="none")
    assert out_unbatched_none.shape == () and float(out_unbatched_none.item()) == pytest.approx(0.0, abs=1e-6)

    # Legacy size_average / reduce overrides
    out_sa_false = F.multilabel_margin_loss(x32, t, size_average=False, reduction="mean")
    assert float(out_sa_false.item()) == pytest.approx(2.0 / 3.0, abs=1e-6)
    out_red_false = F.multilabel_margin_loss(x32, t, reduce=False)
    np.testing.assert_allclose(out_red_false.detach().cpu().numpy(), [0.0, 2.0 / 3.0], atol=1e-6)
    assert float(nn.MultiLabelMarginLoss(size_average=False)(x32, t).item()) == pytest.approx(2.0 / 3.0, abs=1e-6)
    np.testing.assert_allclose(
        nn.MultiLabelMarginLoss(reduce=False)(x32, t).detach().cpu().numpy(),
        [0.0, 2.0 / 3.0],
        atol=1e-6,
    )

    # float32 & float64 backward gradients
    expected_grad = np.array(
        [[0.0, 0.0, 0.0], [1.0 / 6.0, -1.0 / 3.0, 1.0 / 6.0]],
        dtype=np.float64,
    )
    for dt, atol in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
        xg, tg = _sample_inputs(device, dt)
        xg.requires_grad_(True)
        loss = nn.MultiLabelMarginLoss()(xg, tg)
        assert loss.dtype == dt and loss.device.type == device
        assert float(loss.item()) == pytest.approx(1.0 / 3.0, abs=atol)
        loss.backward()
        assert xg.grad is not None and xg.grad.dtype == dt
        np.testing.assert_allclose(xg.grad.detach().cpu().numpy(), expected_grad, atol=atol)

    # 0D scalar input/target parity
    x0 = torch.tensor(0.5, dtype=torch.float32, device=device, requires_grad=True)
    t0 = torch.tensor(0, dtype=torch.int64, device=device)
    l0 = F.multilabel_margin_loss(x0, t0)
    assert l0.shape == () and float(l0.item()) == 0.0
    l0.backward()
    assert x0.grad is not None and x0.grad.shape == () and float(x0.grad.item()) == 0.0


@pytest.mark.parametrize("dtype,label", _HALF_DTYPES + _NON_FLOAT_DTYPES)
def test_cpu_unsupported_input_dtypes_raise_not_implemented(dtype, label):
    x, t = _sample_inputs("cpu", torch.float32)
    x_bad = x.to(dtype)
    expected = rf'^"multilabel_margin_loss_forward_out_frame" not implemented for \'{label}\'$'

    with pytest.raises(NotImplementedError, match=expected):
        F.multilabel_margin_loss(x_bad, t)
    with pytest.raises(NotImplementedError, match=expected):
        nn.MultiLabelMarginLoss()(x_bad, t)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype,expected_val,atol", (
    (torch.float16, 0.333251953125, 1e-3),
    (torch.bfloat16, 0.333984375, 2e-3),
))
def test_cuda_half_and_bfloat16_forward_and_backward_supported(dtype, expected_val, atol):
    x, t = _sample_inputs("cuda", dtype)
    x.requires_grad_(True)
    out = F.multilabel_margin_loss(x, t)
    assert out.shape == () and out.dtype == dtype and out.device.type == "cuda"
    assert float(out.item()) == pytest.approx(expected_val, abs=atol)
    out.backward()
    assert x.grad is not None and x.grad.dtype == dtype and x.grad.device.type == "cuda"
    np.testing.assert_allclose(
        x.grad.detach().float().cpu().numpy(),
        [[0.0, 0.0, 0.0], [1.0 / 6.0, -1.0 / 3.0, 1.0 / 6.0]],
        atol=atol,
    )

    out_mod = nn.MultiLabelMarginLoss()(x.detach(), t)
    assert out_mod.dtype == dtype and float(out_mod.item()) == pytest.approx(expected_val, abs=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype,label", _NON_FLOAT_DTYPES)
def test_cuda_non_float_input_dtypes_raise_not_implemented(dtype, label):
    x, t = _sample_inputs("cuda", torch.float32)
    x_bad = x.to(dtype)
    expected = rf'^"multilabel_margin_loss_forward_kernel" not implemented for \'{label}\'$'

    with pytest.raises(NotImplementedError, match=expected):
        F.multilabel_margin_loss(x_bad, t)
    with pytest.raises(NotImplementedError, match=expected):
        nn.MultiLabelMarginLoss()(x_bad, t)


@pytest.mark.parametrize("device", DEVICES)
def test_non_tensor_argument_type_errors_and_binding_order(device):
    x, t = _sample_inputs(device, torch.float32)

    for bad_in, type_name in (([0.1, 0.2], "list"), (1, "int"), (None, "NoneType")):
        msg = rf"^multilabel_margin_loss\(\): argument 'input' \(position 1\) must be Tensor, not {type_name}$"
        with pytest.raises(TypeError, match=msg):
            F.multilabel_margin_loss(bad_in, t)
        with pytest.raises(TypeError, match=msg):
            nn.MultiLabelMarginLoss()(bad_in, t)

    for bad_tgt, type_name in (([[2, 0, 1], [1, -1, 0]], "list"), (None, "NoneType")):
        msg = rf"^multilabel_margin_loss\(\): argument 'target' \(position 2\) must be Tensor, not {type_name}$"
        with pytest.raises(TypeError, match=msg):
            F.multilabel_margin_loss(x, bad_tgt)
        with pytest.raises(TypeError, match=msg):
            nn.MultiLabelMarginLoss()(x, bad_tgt)

    # When both are non-Tensor, position 1 ('input') is reported first.
    with pytest.raises(
        TypeError,
        match=r"^multilabel_margin_loss\(\): argument 'input' \(position 1\) must be Tensor, not list$",
    ):
        F.multilabel_margin_loss([0.1, 0.2], [0, -1])

    with pytest.raises(
        TypeError,
        match=r"multilabel_margin_loss\(\) got an unexpected keyword argument 'foo'",
    ):
        F.multilabel_margin_loss(x, t, foo=1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tgt_dtype,label", _BAD_TARGET_DTYPES)
def test_target_dtype_validation(device, tgt_dtype, label):
    x = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32, device=device)
    t = torch.tensor([[0, 1, 2]], dtype=torch.int64, device=device).to(tgt_dtype)
    with pytest.raises(
        RuntimeError,
        match=rf"^expected scalar type Long but found {label}$",
    ):
        F.multilabel_margin_loss(x, t)


@pytest.mark.parametrize("device", DEVICES)
def test_validation_precedence_reduction_shape_and_dtypes(device):
    x, t = _sample_inputs(device, torch.float32)

    # 1) Invalid reduction raises ValueError before non-Tensor, shape, and dtype checks.
    for bad_red in ("bogus", 0):
        msg = rf"^{bad_red} is not a valid value for reduction$"
        with pytest.raises(ValueError, match=msg):
            F.multilabel_margin_loss([0.1, 0.2], t, reduction=bad_red)
        with pytest.raises(ValueError, match=msg):
            F.multilabel_margin_loss(x.half(), t, reduction=bad_red)
        with pytest.raises(ValueError, match=msg):
            nn.MultiLabelMarginLoss(reduction=bad_red)(x.half(), t)

    # 2) Shape checks run before input/target dtype checks.
    with pytest.raises(RuntimeError, match=r"Expected non-empty vector or matrix"):
        F.multilabel_margin_loss(
            torch.ones((2, 3, 4), dtype=torch.float16, device=device),
            torch.zeros((2, 3, 4), dtype=torch.int64, device=device),
        )
    with pytest.raises(RuntimeError, match=r"inconsistent target size"):
        F.multilabel_margin_loss(x.half(), t[:, :2])
    with pytest.raises(RuntimeError, match=r"Expected non-empty vector or matrix"):
        F.multilabel_margin_loss(
            torch.empty((2, 0), dtype=torch.float32, device=device),
            torch.empty((2, 0), dtype=torch.int64, device=device),
        )
    with pytest.raises(RuntimeError, match=r"Expected non-empty vector or matrix"):
        F.multilabel_margin_loss(
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
        )

    # 3) Input dtype dispatch runs before target dtype check.
    kernel = (
        "multilabel_margin_loss_forward_kernel"
        if device == "cuda"
        else "multilabel_margin_loss_forward_out_frame"
    )
    with pytest.raises(NotImplementedError, match=rf'^"{kernel}" not implemented for \'Int\'$'):
        F.multilabel_margin_loss(x.int(), t.int())
    if device == "cpu":
        with pytest.raises(NotImplementedError, match=rf'^"{kernel}" not implemented for \'Half\'$'):
            F.multilabel_margin_loss(x.half(), t.float())
    else:
        with pytest.raises(RuntimeError, match=r"^expected scalar type Long but found Float$"):
            F.multilabel_margin_loss(x.half(), t.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cross_device_mismatch_raises_before_shape_and_dtype():
    x_cpu, t_cpu = _sample_inputs("cpu", torch.float32)
    x_cuda, t_cuda = _sample_inputs("cuda", torch.float32)

    with pytest.raises(RuntimeError, match="Expected all tensors to be on the same device"):
        F.multilabel_margin_loss(x_cpu, t_cuda)
    with pytest.raises(RuntimeError, match="Expected all tensors to be on the same device"):
        F.multilabel_margin_loss(x_cuda, t_cpu)
    with pytest.raises(RuntimeError, match="Expected all tensors to be on the same device"):
        F.multilabel_margin_loss(x_cpu.half(), t_cuda)


def test_torch_function_dispatch_intercepts_custom_tensor():
    class _CustomTensor:
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return ("TF", func.__name__, len(args), sorted((kwargs or {}).keys()))

    res_in = F.multilabel_margin_loss(_CustomTensor(), torch.tensor([0], dtype=torch.int64))
    res_tgt = F.multilabel_margin_loss(torch.tensor([0.1]), _CustomTensor(), reduction="sum")
    assert res_in == ("TF", "multilabel_margin_loss", 2, ["reduce", "reduction", "size_average"])
    assert res_tgt == ("TF", "multilabel_margin_loss", 2, ["reduce", "reduction", "size_average"])
