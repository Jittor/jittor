"""Regression tests for torch.testing._comparison and ecosystem import surfaces (#18193)."""

import pytest
import jittor as jt
import torch
import torch.testing._comparison as comparison


def _devices():
    return ["cpu", "cuda"] if jt.has_cuda else ["cpu"]


@pytest.mark.parametrize("device", _devices())
def test_18193_torch_testing_comparison_pairs_and_metas(device):
    a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=device)
    b = torch.tensor([1.0, 2.0 + 1e-7, 3.0], dtype=torch.float32, device=device)
    c = torch.tensor([1.0, 2.5, 3.0], dtype=torch.float32, device=device)

    assert comparison.not_close_error_metas(a, b, rtol=1e-5, atol=1e-5) == []
    metas = comparison.not_close_error_metas(a, c, rtol=1e-5, atol=1e-5)
    assert len(metas) == 1
    assert isinstance(metas[0], comparison.ErrorMeta)
    assert isinstance(metas[0].to_error(), AssertionError)

    # Sequence and mapping traversal
    assert comparison.not_close_error_metas({"x": [a, 1.0]}, {"x": [b, 1.0]}, rtol=1e-5, atol=1e-5) == []
    assert len(comparison.not_close_error_metas({"x": [a]}, {"x": [c]}, rtol=1e-5, atol=1e-5)) == 1

    # Pair classes directly
    comparison.TensorLikePair(a, b, rtol=1e-5, atol=1e-5).compare()
    comparison.NumberPair(1.0, 1.0 + 1e-7, rtol=1e-5, atol=1e-5).compare()
    comparison.BooleanPair(True, True).compare()
    comparison.NonePair(None, None).compare()
    comparison.ObjectPair("abc", "abc").compare()

    with pytest.raises(AssertionError):
        comparison.TensorLikePair(a, c, rtol=1e-5, atol=1e-5).compare()

    torch.testing.assert_equal(a, a.clone())


def test_18193_all_ecosystem_import_surfaces():
    with pytest.raises(ImportError):
        torch.ops.load_library("/nonexistent_jittor_probe.so")
    assert hasattr(torch.sparse, "_triton_ops_meta")
    assert hasattr(torch.onnx, "TrainingMode")
    assert hasattr(torch.onnx, "symbolic_helper")
    assert hasattr(torch.onnx, "symbolic_opset11")
    from torch.optim.optimizer import required
    assert required is not None
    from torch.distributed._functional_collectives import wait_tensor
    assert callable(wait_tensor)
    assert torch.utils.data.Sampler[int] is not None
    assert torch.utils.data.Dataset[int] is not None
    from torch.distributions.wishart import Wishart
    assert Wishart is not None
    def _probe_inc(x: torch.Tensor) -> torch.Tensor:
        return x + 1
    op = torch.library.custom_op("jittor_probe_18193::id", mutates_args=())(_probe_inc)
    assert hasattr(op, "register_fake") and hasattr(op, "register_autograd")
    assert hasattr(torch.ops.aten, "detach")
    assert hasattr(torch._C, "DispatchKeySet")
    from torch._custom_ops import get_ctx
    assert callable(get_ctx)
    assert hasattr(torch.jit, "_script_if_tracing")
    assert hasattr(torch.jit, "_overload")
    from torch.nn.modules.instancenorm import InstanceNorm1d, InstanceNorm2d, InstanceNorm3d
    assert InstanceNorm1d is torch.nn.InstanceNorm1d
    assert InstanceNorm2d is torch.nn.InstanceNorm2d
    assert InstanceNorm3d is torch.nn.InstanceNorm3d
    from torch.types import _device
    assert _device is not None
    assert hasattr(torch, "_has_compatible_shallow_copy_type")
    from torch._higher_order_ops.out_dtype import out_dtype
    assert callable(out_dtype)
    assert hasattr(torch.library, "wrap_triton")
