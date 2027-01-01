"""Regression coverage for issue batch 33 PyTorch compatibility contracts."""

import copy
import inspect
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn


def _warning_names(caught):
    return [type(item.message).__name__ for item in caught]


def test_amp_cuda_disabled_state_and_legacy_warnings_without_cuda():
    if torch.cuda.is_available():
        pytest.skip("no-CUDA warning contract requires a hidden CUDA device")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.amp.autocast("cuda"):
            assert not torch.is_autocast_enabled("cuda")
    assert _warning_names(caught) == ["UserWarning"]
    assert "Disabling autocast" in str(caught[0].message)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.cuda.amp.autocast():
            assert not torch.is_autocast_enabled("cuda")
    assert _warning_names(caught) == ["FutureWarning", "UserWarning"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scaler = torch.amp.GradScaler("cuda")
    assert not scaler.is_enabled()
    assert scaler.get_scale() == 1.0
    assert _warning_names(caught) == ["UserWarning"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scaler = torch.cuda.amp.GradScaler()
    assert not scaler.is_enabled()
    assert scaler.get_scale() == 1.0
    assert _warning_names(caught) == ["FutureWarning", "UserWarning"]


def test_tensor_scalar_protocol_and_close_errors():
    assert int(torch.tensor(1 + 0j)) == 1
    assert int(torch.tensor(2.9 + 0j)) == 2
    assert float(torch.tensor(1 + 0j)) == 1.0
    assert np.isnan(float(torch.tensor(float("nan") + 0j)))
    with pytest.raises(RuntimeError, match="int64_t without overflow"):
        int(torch.tensor(1 + 2j))
    with pytest.raises(RuntimeError, match="double without overflow"):
        float(torch.tensor(1 + 2j))
    with pytest.raises(RuntimeError, match="int64_t without overflow"):
        int(torch.tensor(2 ** 63 + 5, dtype=torch.uint64))
    assert int(torch.tensor(2 ** 63 - 1, dtype=torch.uint64)) == 2 ** 63 - 1
    assert float(torch.tensor(2 ** 64 - 1, dtype=torch.uint64)) == float(2 ** 64 - 1)

    a = torch.tensor([1.0, 2.0])
    with pytest.raises(TypeError, match=r"isclose\(\) got an unexpected keyword argument 'foo'"):
        torch.isclose(a, a, foo=1)
    with pytest.raises(TypeError, match=r"allclose\(\) got an unexpected keyword argument 'foo'"):
        torch.allclose(a, a, foo=1)
    with pytest.raises(TypeError, match=r"allclose\(\): argument 'input'.*not list"):
        torch.allclose([1.0, 2.0], a)
    with pytest.raises(TypeError, match=r"allclose\(\): argument 'input'.*numpy.ndarray"):
        torch.allclose(np.array([1.0, 2.0], dtype=np.float32), a)


def test_tensor_shallow_copy_preserves_leaf_storage_and_parameter_type():
    leaf = torch.tensor([1.0, 2.0], requires_grad=True)
    nonleaf = leaf * 2
    parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
    for source, expected_type in ((leaf, "Tensor"), (nonleaf, "Tensor"),
                                  (parameter, "Parameter")):
        clone = copy.copy(source)
        assert type(clone).__name__ == expected_type
        assert clone.requires_grad is True
        assert clone.is_leaf
        assert clone.grad_fn is None
        assert clone.data_ptr() == source.data_ptr()


def test_cuda_memory_queries_validate_ordinal_when_cuda_is_available():
    if not torch.cuda.is_available():
        assert torch.cuda.memory_allocated(1) == 0
        assert torch.cuda.memory_reserved("cuda:1") == 0
        return
    count = torch.cuda.device_count()
    assert count > 0
    functions = (
        torch.cuda.memory_allocated,
        torch.cuda.memory_reserved,
        torch.cuda.max_memory_allocated,
        torch.cuda.max_memory_reserved,
        torch.cuda.memory_stats,
        torch.cuda.memory_summary,
        torch.cuda.reset_peak_memory_stats,
        torch.cuda.reset_accumulated_memory_stats,
    )
    for function in functions:
        for device in (count, count + 4, "cuda:%d" % count):
            with pytest.raises(RuntimeError):
                function(device)


def test_cuda_backend_flags_contexts_and_blas_contracts():
    cuda = torch.backends.cuda
    cudnn = torch.backends.cudnn
    matmul = cuda.matmul
    before = cuda.flash_sdp_enabled()
    for value in ("x", None):
        with pytest.raises(RuntimeError):
            cuda.enable_flash_sdp(value)
        assert cuda.flash_sdp_enabled() == before
    with pytest.raises(TypeError, match=r"enable_flash_sdp\(\) missing"):
        cuda.enable_flash_sdp()

    for owner, name, value in (
        (cudnn, "enabled", "x"),
        (cudnn, "enabled", 1),
        (cudnn, "benchmark", "x"),
        (cudnn, "deterministic", "x"),
        (cudnn, "allow_tf32", 1),
        (matmul, "allow_tf32", "x"),
        (matmul, "allow_fp16_reduced_precision_reduction", "x"),
    ):
        old = getattr(owner, name)
        with pytest.raises((RuntimeError, TypeError)):
            setattr(owner, name, value)
        assert getattr(owner, name) == old

    assert str(inspect.signature(cudnn.flags)) == (
        "(enabled=False, benchmark=False, benchmark_limit=10, deterministic=False, "
        "allow_tf32=True, fp32_precision='none')"
    )
    assert cudnn.benchmark_limit == 10
    with cudnn.flags(benchmark_limit=7, fp32_precision="ieee") as entered:
        assert entered is None
        assert cudnn.benchmark_limit == 7
        assert cudnn.fp32_precision == "ieee"
    assert cudnn.benchmark_limit == 10

    initial = cuda.preferred_blas_library()
    assert type(initial).__name__ == "_BlasBackend"
    cuda.preferred_blas_library("cublaslt")
    assert repr(cuda.preferred_blas_library()) == "<_BlasBackend.Cublaslt: 2>"
    with pytest.raises(RuntimeError):
        cuda.preferred_blas_library("bogus")
    with pytest.raises(RuntimeError):
        cuda.preferred_blas_library(1)
    cuda.preferred_blas_library("default")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with cuda.sdp_kernel(enable_flash=False, enable_math=True,
                             enable_mem_efficient=False,
                             enable_cudnn=False) as entered:
            assert isinstance(entered, dict)
            assert not cuda.flash_sdp_enabled()
            assert cuda.math_sdp_enabled()
    assert _warning_names(caught) == ["FutureWarning"]
    assert cuda.flash_sdp_enabled()


def test_tensor_repr_edge_cases_and_parameter_prefix():
    assert repr(torch.tensor(2.0)) == "tensor(2.)"
    torch.set_printoptions(precision=0)
    assert repr(torch.tensor([2.0, 3.0])) == "tensor([2., 3.])"
    assert repr(torch.tensor([2 + 3j])) == "tensor([2.+3.j])"
    assert repr(torch.tensor(2.0)) == "tensor(2.)"
    torch.set_printoptions(profile="default")

    assert repr(torch.tensor([float("nan"), 2.0])) == "tensor([nan, 2.])"
    assert repr(torch.tensor([float("inf"), 2.0])) == "tensor([inf, 2.])"
    assert repr(torch.tensor([-float("inf"), 2.0])) == "tensor([-inf, 2.])"
    assert repr(torch.tensor([complex(float("nan"), 2), complex(1, float("inf"))])) == (
        "tensor([nan+2.j, 1.+infj])"
    )

    assert repr(torch.empty(0, dtype=torch.int64)) == "tensor([], dtype=torch.int64)"
    assert repr(torch.empty(0, dtype=torch.bool)) == "tensor([], dtype=torch.bool)"
    assert repr(torch.empty(0, dtype=torch.complex64)) == "tensor([], dtype=torch.complex64)"
    assert repr(torch.empty(2, device="meta", dtype=torch.int64)) == (
        "tensor(..., device='meta', size=(2,), dtype=torch.int64)"
    )

    torch.set_printoptions(edgeitems=0)
    assert repr(torch.ones(2, 3)).endswith("size=(2, 3))")
    assert repr(torch.ones(3)).endswith("size=(3,))")
    assert repr(torch.arange(5)).endswith("size=(5,))")
    assert repr(torch.empty(0)) == "tensor([])"
    assert repr(torch.tensor(1)).endswith("size=())")
    torch.set_printoptions(profile="default")

    torch.set_printoptions(linewidth=20)
    assert repr(torch.tensor([1.0, 2.0], dtype=torch.float64)) == (
        "tensor([1., 2.],\n       dtype=torch.float64)"
    )
    torch.set_printoptions(profile="default")

    assert repr(nn.Parameter(torch.tensor([1.0, 2.0]))) == (
        "Parameter containing:\ntensor([1., 2.], requires_grad=True)"
    )
    assert repr(nn.Parameter(torch.tensor(1.0))) == (
        "Parameter containing:\ntensor(1., requires_grad=True)"
    )
    assert repr(nn.Parameter(torch.tensor([1.0, 2.0]), requires_grad=False)) == (
        "Parameter containing:\ntensor([1., 2.])"
    )


def test_int_float_preserves_native_float_exceptions_and_large_values():
    with pytest.raises(ValueError):
        int(torch.tensor(float("nan")))
    with pytest.raises(OverflowError):
        int(torch.tensor(float("inf")))
    assert int(torch.tensor(float(2**63), dtype=torch.float64)) == 2**63
    assert int(torch.tensor(-float(2**63), dtype=torch.float64)) == -(2**63)
    assert int(torch.tensor(1e30, dtype=torch.float64)) == int(1e30)
    with pytest.raises(RuntimeError, match="int64_t"):
        int(torch.tensor(2**63, dtype=torch.uint64))
    assert int(torch.tensor(2**63 - 1, dtype=torch.uint64)) == 2**63 - 1


def test_cuda_matmul_reduced_precision_rejects_len_gt_2():
    for bad in ((False, True, True), [False, True, True]):
        with pytest.raises(TypeError, match="at most two boolean arguments"):
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = bad
        with pytest.raises(TypeError, match="at most two boolean arguments"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = bad


def test_batch33_r2_p2_complex_linewidth_and_reduced_precision_msgs():
    torch.set_printoptions(profile="default")
    try:
        t = torch.tensor([1 + 1e-5j, 1 + 1j])
        torch.set_printoptions(linewidth=36)
        assert "\n" in repr(t)
        torch.set_printoptions(linewidth=37)
        assert "\n" not in repr(t)
        torch.set_printoptions(linewidth=38)
        assert "\n" not in repr(t)
    finally:
        torch.set_printoptions(profile="default")

    with pytest.raises(TypeError, match=r"but got <class 'int'>"):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = 1
    with pytest.raises(TypeError, match=r"but got <class 'str'>"):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = "bad"
    with pytest.raises(TypeError, match=r"allow_splitk, but got <class 'int'>"):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (True, 1)
