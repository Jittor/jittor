"""Regression tests for forward activation/pooling/pad/interpolate ATen events under TorchDispatchMode."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


_NOISE = frozenset((
    "aten.clone.default", "aten.detach.default", "aten.alias.default",
    "aten.slice.Tensor", "aten.select.int", "aten.view.default",
    "aten._unsafe_view.default", "aten.reshape.default",
    "aten._to_copy.default", "aten.empty.memory_format",
    "aten.empty_strided.default", "aten.as_strided.default",
    "aten.expand.default", "aten.t.default", "aten.transpose.int",
    "aten._local_scalar_dense.default", "aten.is_pinned.default",
    "aten._pin_memory.default", "aten.contiguous.default",
    "aten.copy_.default",
))


class _OpRecorder(TorchDispatchMode):
    def __init__(self):
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if name.startswith("torch.ops."):
            name = name[len("torch.ops."):]
        if not name.startswith("profiler.") and name not in _NOISE:
            self.ops.append(name)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize(
    "label,factory,expected_op",
    [
        ("module.GELU", lambda x23, x4: nn.GELU()(x23), "aten.gelu.default"),
        ("module.Tanh", lambda x23, x4: nn.Tanh()(x23), "aten.tanh.default"),
        ("module.Sigmoid", lambda x23, x4: nn.Sigmoid()(x23), "aten.sigmoid.default"),
        ("module.Hardtanh", lambda x23, x4: nn.Hardtanh()(x23), "aten.hardtanh.default"),
        ("module.MaxPool2d", lambda x23, x4: nn.MaxPool2d(2)(x4), "aten.max_pool2d_with_indices.default"),
        ("module.AvgPool2d", lambda x23, x4: nn.AvgPool2d(2)(x4), "aten.avg_pool2d.default"),
        ("module.AdaptiveAvgPool2d_1x1", lambda x23, x4: nn.AdaptiveAvgPool2d((1, 1))(x4), "aten.mean.dim"),
        ("module.AdaptiveAvgPool2d_2x2", lambda x23, x4: nn.AdaptiveAvgPool2d((2, 2))(x4), "aten._adaptive_avg_pool2d.default"),
        ("module.LeakyReLU", lambda x23, x4: nn.LeakyReLU()(x23), "aten.leaky_relu.default"),
        ("module.ELU", lambda x23, x4: nn.ELU()(x23), "aten.elu.default"),
        ("module.SELU", lambda x23, x4: nn.SELU()(x23), "aten.elu.default"),
        ("module.CELU", lambda x23, x4: nn.CELU()(x23), "aten.celu.default"),
        ("module.Mish", lambda x23, x4: nn.Mish()(x23), "aten.mish.default"),
        ("module.Hardswish", lambda x23, x4: nn.Hardswish()(x23), "aten.hardswish.default"),
        ("module.Hardsigmoid", lambda x23, x4: nn.Hardsigmoid()(x23), "aten.hardsigmoid.default"),
        ("F.gelu", lambda x23, x4: F.gelu(x23), "aten.gelu.default"),
        ("F.gelu_tanh", lambda x23, x4: F.gelu(x23, approximate="tanh"), "aten.gelu.default"),
        ("F.tanh", lambda x23, x4: F.tanh(x23), "aten.tanh.default"),
        ("F.sigmoid", lambda x23, x4: F.sigmoid(x23), "aten.sigmoid.default"),
        ("F.hardtanh", lambda x23, x4: F.hardtanh(x23), "aten.hardtanh.default"),
        ("F.relu6", lambda x23, x4: F.relu6(x23), "aten.hardtanh.default"),
        ("F.max_pool2d", lambda x23, x4: F.max_pool2d(x4, 2), "aten.max_pool2d_with_indices.default"),
        ("F.avg_pool2d", lambda x23, x4: F.avg_pool2d(x4, 2), "aten.avg_pool2d.default"),
        ("F.adaptive_avg_pool2d_1x1", lambda x23, x4: F.adaptive_avg_pool2d(x4, (1, 1)), "aten.mean.dim"),
        ("F.adaptive_avg_pool2d_2x2", lambda x23, x4: F.adaptive_avg_pool2d(x4, (2, 2)), "aten._adaptive_avg_pool2d.default"),
        ("F.pad.constant", lambda x23, x4: F.pad(x23, (1, 1, 1, 1)), "aten.constant_pad_nd.default"),
        ("F.pad.reflect", lambda x23, x4: F.pad(x4, (1, 1, 1, 1), mode="reflect"), "aten.reflection_pad2d.default"),
        ("F.pad.replicate", lambda x23, x4: F.pad(x4, (1, 1, 1, 1), mode="replicate"), "aten.replication_pad2d.default"),
        ("F.interpolate.nearest", lambda x23, x4: F.interpolate(x4, scale_factor=2, mode="nearest"), "aten.upsample_nearest2d.default"),
        ("F.interpolate.nearest_size", lambda x23, x4: F.interpolate(x4, size=(8, 8), mode="nearest"), "aten.upsample_nearest2d.default"),
        ("F.interpolate.bilinear", lambda x23, x4: F.interpolate(x4, scale_factor=2, mode="bilinear", align_corners=False), "aten.upsample_bilinear2d.default"),
        ("F.leaky_relu", lambda x23, x4: F.leaky_relu(x23), "aten.leaky_relu.default"),
        ("F.elu", lambda x23, x4: F.elu(x23), "aten.elu.default"),
        ("F.selu", lambda x23, x4: F.selu(x23), "aten.elu.default"),
        ("F.celu", lambda x23, x4: F.celu(x23), "aten.celu.default"),
        ("F.mish", lambda x23, x4: F.mish(x23), "aten.mish.default"),
        ("F.hardswish", lambda x23, x4: F.hardswish(x23), "aten.hardswish.default"),
        ("F.hardsigmoid", lambda x23, x4: F.hardsigmoid(x23), "aten.hardsigmoid.default"),
    ],
)
def test_forward_ops_emit_single_fused_aten_event(label, factory, expected_op):
    x23 = torch.tensor([[-1.5, 0.25, 2.0], [0.5, -0.5, 7.0]])
    x4 = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)

    with torch.no_grad():
        baseline = factory(x23, x4)
    rec = _OpRecorder()
    with rec, torch.no_grad():
        out = factory(x23, x4)
    assert rec.ops == [expected_op], f"{label}: got {rec.ops}, expected {[expected_op]}"
    assert tuple(out.shape) == tuple(baseline.shape)
    assert torch.allclose(out, baseline, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "label,call,expected_op",
    [
        ("F.hardtanh_", lambda x: F.hardtanh(x, -1.0, 1.0, inplace=True), "aten.hardtanh_.default"),
        ("F.leaky_relu_", lambda x: F.leaky_relu(x, 0.2, inplace=True), "aten.leaky_relu_.default"),
        ("F.elu_", lambda x: F.elu(x, 0.5, inplace=True), "aten.elu_.default"),
        ("F.selu_", lambda x: F.selu(x, inplace=True), "aten.elu_.default"),
        ("F.celu_", lambda x: F.celu(x, 0.5, inplace=True), "aten.celu_.default"),
        ("F.mish_", lambda x: F.mish(x, inplace=True), "aten.mish_.default"),
        ("F.hardswish_", lambda x: F.hardswish(x, inplace=True), "aten.hardswish_.default"),
        ("F.hardsigmoid_", lambda x: F.hardsigmoid(x, inplace=True), "aten.hardsigmoid_.default"),
    ],
)
def test_inplace_activations_emit_inplace_aten_event(label, call, expected_op):
    base = torch.tensor([[-1.5, 0.25, 2.0], [0.5, -0.5, 7.0]])
    ref = base.clone()
    with torch.no_grad():
        call(ref)
    target = base.clone()
    rec = _OpRecorder()
    with rec, torch.no_grad():
        ret = call(target)
    assert ret is target
    assert rec.ops == [expected_op], f"{label}: got {rec.ops}"
    assert torch.allclose(target, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "label,call",
    [
        ("aten.gelu", lambda x23, x4: torch.ops.aten.gelu.default(x23)),
        ("aten.tanh", lambda x23, x4: torch.ops.aten.tanh.default(x23)),
        ("aten.sigmoid", lambda x23, x4: torch.ops.aten.sigmoid.default(x23)),
        ("aten.hardtanh", lambda x23, x4: torch.ops.aten.hardtanh.default(x23)),
        ("aten.leaky_relu", lambda x23, x4: torch.ops.aten.leaky_relu.default(x23, 0.01)),
        ("aten.elu", lambda x23, x4: torch.ops.aten.elu.default(x23)),
        ("aten.celu", lambda x23, x4: torch.ops.aten.celu.default(x23)),
        ("aten.mish", lambda x23, x4: torch.ops.aten.mish.default(x23)),
        ("aten.hardswish", lambda x23, x4: torch.ops.aten.hardswish.default(x23)),
        ("aten.hardsigmoid", lambda x23, x4: torch.ops.aten.hardsigmoid.default(x23)),
        ("aten.max_pool2d_with_indices", lambda x23, x4: torch.ops.aten.max_pool2d_with_indices.default(x4, [2, 2], [2, 2])),
        ("aten.avg_pool2d", lambda x23, x4: torch.ops.aten.avg_pool2d.default(x4, [2, 2], [2, 2])),
        ("aten.adaptive_avg_pool2d", lambda x23, x4: torch.ops.aten.adaptive_avg_pool2d.default(x4, [1, 1])),
        ("aten.constant_pad_nd", lambda x23, x4: torch.ops.aten.constant_pad_nd.default(x23, [1, 1, 1, 1], 0.0)),
        ("aten.reflection_pad2d", lambda x23, x4: torch.ops.aten.reflection_pad2d.default(x4, [1, 1, 1, 1])),
        ("aten.replication_pad2d", lambda x23, x4: torch.ops.aten.replication_pad2d.default(x4, [1, 1, 1, 1])),
        ("aten.upsample_nearest2d", lambda x23, x4: torch.ops.aten.upsample_nearest2d.default(x4, [8, 8], 2.0, 2.0)),
        ("aten.upsample_bilinear2d", lambda x23, x4: torch.ops.aten.upsample_bilinear2d.default(x4, [8, 8], False, 2.0, 2.0)),
    ],
)
def test_direct_aten_kernels_execute_and_emit_events(label, call):
    x23 = torch.tensor([[-1.5, 0.25, 2.0], [0.5, -0.5, 7.0]])
    x4 = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)

    with torch.no_grad():
        baseline = call(x23, x4)
    rec = _OpRecorder()
    with rec, torch.no_grad():
        out = call(x23, x4)
    assert len(rec.ops) == 1, f"{label}: expected 1 event, got {rec.ops}"
    if isinstance(baseline, tuple):
        assert isinstance(out, tuple) and len(out) == len(baseline)
        for a, b in zip(out, baseline):
            assert torch.allclose(a.float(), b.float(), atol=1e-5, rtol=1e-5)
    else:
        assert torch.allclose(out, baseline, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
@pytest.mark.parametrize("recompute_scale_factor", [False, True])
def test_interpolate_non_exact_scale_factor_parity_and_args(mode, recompute_scale_factor):
    x = torch.arange(9, dtype=torch.float32).reshape(1, 1, 3, 3)
    kw = {"mode": mode, "scale_factor": 1.5, "recompute_scale_factor": recompute_scale_factor}
    if mode == "bilinear":
        kw["align_corners"] = False

    with torch.no_grad():
        eager_out = F.interpolate(x, **kw)

    recorded = []

    class _ArgRecorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            if name.startswith("torch.ops."):
                name = name[len("torch.ops."):]
            if name.startswith("aten.upsample_"):
                recorded.append((name, args, dict(kwargs or {})))
            return func(*args, **(kwargs or {}))

    with _ArgRecorder(), torch.no_grad():
        dispatch_out = F.interpolate(x, **kw)

    expected_op = f"aten.upsample_{mode}2d.default"
    assert [r[0] for r in recorded] == [expected_op]
    event_args = recorded[0][1]
    expected_len = (2 if mode == "nearest" else 3) if recompute_scale_factor else (4 if mode == "nearest" else 5)
    assert len(event_args) == expected_len
    if not recompute_scale_factor:
        assert event_args[-2:] == (1.5, 1.5)
    assert torch.allclose(dispatch_out, eager_out, atol=1e-5, rtol=1e-5)
    if mode == "bilinear":
        expected_v = 0.625 if recompute_scale_factor else 0.5
        assert abs(float(dispatch_out[0, 0, 0, 1].item()) - expected_v) < 1e-5


def test_interpolate_invalid_scale_factor_raises_under_dispatch_mode():
    x = torch.arange(9, dtype=torch.float32).reshape(1, 1, 3, 3)
    with _OpRecorder(), torch.no_grad():
        with pytest.raises(ValueError):
            F.interpolate(x, scale_factor=(1.5,), mode="bilinear", align_corners=False)
        with pytest.raises((ValueError, RuntimeError)):
            F.interpolate(x, scale_factor=float("nan"), mode="bilinear", align_corners=False)
        with pytest.raises((ValueError, RuntimeError)):
            F.interpolate(x, scale_factor=-1.0, mode="nearest")
