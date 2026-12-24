"""Computed CUDA outputs must not inherit module registration from their inputs."""

import pytest
import torch
import jittor as jt

from _helpers.capability import require_accelerator, require_library


_OPS = ("inv", "solve", "det", "slogdet", "cholesky", "qr", "svd", "fft")


@pytest.fixture(autouse=True)
def cuda_scope():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1):
        yield


def _eye():
    matrix = torch.eye(4, device="cuda")
    matrix.sync()
    return matrix


def _check_outputs(result, source):
    outputs = result if isinstance(result, tuple) else (result,)
    for value in outputs:
        assert type(value) is torch.Tensor
        assert value.device == source.device
        assert not value.requires_grad


@pytest.mark.parametrize("wrapper", [torch.nn.Parameter, torch.nn.Buffer])
@pytest.mark.parametrize("op", _OPS)
def test_cuda_module_state_outputs(wrapper, op):
    eye = _eye()
    if op == "fft":
        require_library("cufft")
    source = wrapper(eye)
    source.sync()
    with torch.no_grad():
        if op == "fft":
            result = torch.fft.fft(source)
        elif op == "solve":
            result = torch.linalg.solve(source, source)
        else:
            result = getattr(torch.linalg, op)(source)
    _check_outputs(result, eye)
    assert type(source) is wrapper
    assert source.requires_grad == (wrapper is torch.nn.Parameter)


def test_computed_attributes_do_not_register():
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(_eye())
    module.weight.sync()
    with torch.no_grad():
        module.inverse = torch.linalg.inv(module.weight)
        module.factor = torch.linalg.cholesky(module.weight)
    assert list(dict(module.named_parameters())) == ["weight"]
    assert not list(module.named_buffers())


@pytest.mark.parametrize("wrapper", [torch.nn.Parameter, torch.nn.Buffer])
@pytest.mark.parametrize("name", _OPS)
def test_cuda_eager_result_types(wrapper, name):
    # Some public operations detach or reshape results. Exercise the native
    # wrappers directly, including subtypes admitted by the fast-path check.
    class State(wrapper):
        _frontend_backend = jt

    eye = _eye()
    with torch.no_grad():
        source = eye.as_subclass(State)
        source.sync()
        if name == "fft":
            from jittor._runtime.backend_libraries import get_library
            require_library("cufft")
            result = get_library("cufft", load=True).cufft_eager_fft_real_1d(source, False, 1.0)
        else:
            op = getattr(jt.core, f"_cuda_eager_{name}_f32")
            result = op(eye, source) if name == "solve" else op(source)
        _check_outputs(result, eye)


def test_cuda_eager_frontend_selection():
    class Selected(torch.Tensor):
        pass

    eye = _eye()
    param = torch.nn.Parameter(eye)
    param.sync()
    assert jt.core._cuda_eager_inv_f32(param) is None
    assert torch.linalg.inv(param).requires_grad
    with torch.no_grad():
        _check_outputs(jt.core._cuda_eager_inv_f32(eye), eye)
        _check_outputs(jt.core._cuda_eager_inv_f32(param), eye)
        token = jt.core._set_tensor_frontend_type(Selected)
        try:
            assert type(jt.core._cuda_eager_inv_f32(param)) is Selected
        finally:
            jt.core._reset_tensor_frontend_type(token)
