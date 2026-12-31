"""The common dtype is chosen before applying the add/sub scale."""
import os

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", "cuda", "npu"])
@pytest.mark.parametrize("op,sign", [("add", 1), ("sub", -1)])
@pytest.mark.parametrize("integral", [False, True])
def test_mixed_tensor_alpha_does_not_wrap_narrow_operand(op, sign, integral, device):
    if device != "cpu":
        backend = getattr(torch, device, None)
        if backend is None or not backend.is_available():
            pytest.skip(f"requires {device}")
        if hasattr(torch, "accelerator") and torch.accelerator.current_accelerator().type != device:
            pytest.skip(f"requires active {device}")
    dtype = torch.int32 if integral else torch.float32
    start = 3 if integral else 1.25
    left = torch.tensor([[start], [start + 1]], dtype=dtype, device=device)
    right = torch.tensor([120, -120], dtype=torch.int8, device=device)
    want = [[v + sign * 240, v - sign * 240] for v in (start, start + 1)]
    out = torch.zeros((2, 2), dtype=dtype, device=device)
    for result in (getattr(torch, op)(left, right, alpha=2),
                   getattr(left, op)(right, alpha=2),
                   getattr(torch, op)(left, right, alpha=2, out=out)):
        assert result.device == left.device and result.dtype == dtype
        assert result.tolist() == want
    assert out.tolist() == want
    assert left.tolist() == [[start], [start + 1]]
    assert right.tolist() == [120, -120]


@pytest.fixture
def active_device():
    return os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]


@pytest.mark.parametrize("op,sign", [("add", 1), ("sub", -1)])
def test_scalar_first_scales_after_promotion(op, sign, active_device):
    source = torch.tensor([120, -120], dtype=torch.int8, device=active_device)
    result = getattr(torch, op)(1.25, source, alpha=2)
    assert result.device == source.device and result.dtype == torch.get_default_dtype()
    assert result.tolist() == [1.25 + sign * 240, 1.25 - sign * 240]
    assert source.tolist() == [120, -120]


@pytest.mark.parametrize("op,sign", [("add", 1), ("sub", -1)])
@pytest.mark.parametrize("alpha", [2, 2j])
def test_scalar_first_complex_promotion(op, sign, alpha):
    source = torch.tensor([120, -120], dtype=torch.int8, device="cpu")
    value = 1.25 + 2j
    result = getattr(torch, op)(value, source, alpha=alpha)
    assert result.dtype == torch.complex64
    np.testing.assert_array_equal(result.numpy(), [value + sign * alpha * x for x in (120, -120)])


@pytest.mark.parametrize("op", ["add", "sub"])
def test_scalar_first_cpu_half_checks_alpha_before_scaling(op):
    source = torch.tensor([0.], dtype=torch.float16, device="cpu")
    with pytest.raises(RuntimeError, match="overflow"):
        getattr(torch, op)(1., source, alpha=65505)


@pytest.mark.cuda
@pytest.mark.parametrize("op,sign", [("add", 1), ("sub", -1)])
@pytest.mark.parametrize("dtype,value,alpha,expected", [
    (torch.float16, 40000., 2, 40000.),
    (torch.bfloat16, 256., 1 + 2**-9, .5),
])
def test_cuda_scaled_add_sub_narrows_once(op, sign, dtype, value, alpha, expected):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if hasattr(torch, "accelerator") and torch.accelerator.current_accelerator().type != "cuda":
        pytest.skip("requires physical CUDA")
    rhs = torch.tensor([value], dtype=dtype, device="cuda")
    left = -sign * value
    target = torch.tensor([left], dtype=dtype, device="cuda")
    for result in (getattr(torch, op)(left, rhs, alpha=alpha),
                   getattr(target, op)(rhs, alpha=alpha),
                   getattr(target, op + "_")(rhs, alpha=alpha)):
        assert result.device == rhs.device and result.dtype == dtype
        assert result.item() == sign * expected


@pytest.mark.parametrize("op", ["add", "sub", "add_", "sub_"])
@pytest.mark.parametrize("alpha", [1., np.float32(1), True, 1 + 0j])
def test_all_add_sub_forms_validate_alpha_before_shortcuts(op, alpha, active_device):
    x = torch.tensor([7], dtype=torch.int32, device=active_device)
    version = x._version
    with pytest.raises(RuntimeError, match="alpha"):
        getattr(x, op)(x, alpha=alpha)
    assert x.item() == 7 and x._version == version


@pytest.mark.parametrize("op", ["sub", "sub_"])
@pytest.mark.parametrize("side", ["left", "right", "scalar"])
def test_boolean_subtraction_rejected_before_scaling(op, side, active_device):
    number = torch.tensor([3], dtype=torch.int32, device=active_device)
    boolean = torch.tensor([True], device=active_device)
    x, y = ((boolean, number) if side == "left" else
            (number, True if side == "scalar" else boolean))
    with pytest.raises(RuntimeError, match="bool"):
        getattr(x, op)(y, alpha=2)
    assert number.item() == 3 and boolean.item()


@pytest.mark.parametrize("alpha", [0, False])
def test_boolean_zero_alpha_still_validates_broadcast(alpha, active_device):
    target = torch.tensor([True], device=active_device)
    source = torch.tensor([True, False], device=active_device)
    with pytest.raises(RuntimeError, match="shape"):
        target.add_(source, alpha=alpha)
    assert target.tolist() == [True]
    base = torch.tensor([False, True], device=active_device)
    assert base.add_(source, alpha=alpha) is base
    assert base.tolist() == [False, True]


def test_boolean_zero_alpha_still_validates_device(active_device):
    if active_device == "cpu":
        pytest.skip("requires a physical accelerator and CPU")
    target = torch.tensor([True], device=active_device)
    with pytest.raises(RuntimeError, match="device"):
        target.add_(torch.ones(1, dtype=torch.bool, device="cpu"), alpha=0)
    assert target.item()


@pytest.mark.parametrize("op", ["add", "sub"])
def test_add_sub_out_rejects_unsafe_cast(op, active_device):
    x = torch.tensor([1.5], device=active_device)
    integer = torch.tensor([7], dtype=torch.int32, device=active_device)
    with pytest.raises(RuntimeError, match="cast"):
        getattr(torch, op)(x, .5, out=integer)
    assert integer.item() == 7


@pytest.mark.parametrize("op,sign", [("add", 1), ("sub", -1)])
def test_add_sub_out_preserves_storage_and_validates_inputs(op, sign, active_device):
    fn = getattr(torch, op)
    x = torch.tensor([1.5], device=active_device)
    base = torch.tensor([9., -4., 7., -8.], device=active_device)
    out = base[::2]
    pointer, version = out.data_ptr(), base._version
    rhs = torch.tensor([1., 2.], device=active_device, requires_grad=True)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        fn(x, rhs, alpha=2, out=out)
    assert base.tolist() == [9., -4., 7., -8.] and base._version == version
    with torch.no_grad():
        assert fn(x, rhs, alpha=2, out=out) is out
    assert out.data_ptr() == pointer and base._version == version + 1
    assert base.tolist() == [1.5 + sign * 2, -4., 1.5 + sign * 4, -8.]


@pytest.mark.parametrize("op", ["add", "sub"])
def test_add_sub_out_rejects_mismatched_device(op):
    source = torch.tensor([2.], device="cpu")
    destination = torch.empty(1, device="meta")
    with pytest.raises(RuntimeError, match="device"):
        getattr(torch, op)(source, 1., out=destination)
