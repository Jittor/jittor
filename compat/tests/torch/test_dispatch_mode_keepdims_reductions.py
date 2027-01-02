"""Regression tests for keepdims/dims/axis reduction aliases under TorchDispatchMode."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


class _EventRecorder(TorchDispatchMode):
    def __init__(self):
        self.events = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        assert "keepdims" not in kwargs, f"keepdims leaked into {func}: {kwargs}"
        assert "dims" not in kwargs, f"dims leaked into {func}: {kwargs}"
        assert "axis" not in kwargs, f"axis leaked into {func}: {kwargs}"
        name = str(func)
        if name.startswith("torch.ops."):
            name = name[len("torch.ops."):]
        self.events.append((name, args, dict(kwargs)))
        return func(*args, **kwargs)


def test_sum_and_mean_keepdims_aliases_match_keepdim_schema():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    for fn, expected_op, expected_keep in (
        (lambda: x.sum(dim=1, keepdims=True), "aten.sum.dim_IntList", True),
        (lambda: x.sum(1, keepdims=True), "aten.sum.dim_IntList", True),
        (lambda: x.sum(dim=1, keepdim=True), "aten.sum.dim_IntList", True),
        (lambda: torch.sum(x, dim=1, keepdims=True), "aten.sum.dim_IntList", True),
        (lambda: x.sum(dim=1, keepdims=False), "aten.sum.dim_IntList", False),
        (lambda: x.mean(dim=1, keepdims=True), "aten.mean.dim", True),
        (lambda: x.mean(1, keepdims=True), "aten.mean.dim", True),
        (lambda: x.mean((0, 1), keepdims=True), "aten.mean.dim", True),
        (lambda: torch.mean(x, dim=1, keepdims=True), "aten.mean.dim", True),
        (lambda: x.mean(dim=1, keepdims=False), "aten.mean.dim", False),
    ):
        with torch.no_grad():
            baseline = fn()
        rec = _EventRecorder()
        with rec, torch.no_grad():
            out = fn()
        assert tuple(out.shape) == tuple(baseline.shape)
        assert torch.allclose(out, baseline)
        assert len(rec.events) == 1
        op_name, args, kwargs = rec.events[0]
        assert op_name == expected_op
        if expected_keep:
            assert len(args) == 3 and args[2] is True
        else:
            assert len(args) == 2 or (len(args) == 3 and args[2] is False)
        assert kwargs == {}


def test_internal_dims_axis_and_prod_keepdims_aliases():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3) + 1.0

    rec_prod = _EventRecorder()
    with rec_prod, torch.no_grad():
        prod_out = torch.prod(x, dim=1, keepdims=True)
    assert tuple(prod_out.shape) == (2, 1)
    assert any(ev[0] == "aten.prod.dim_int" for ev in rec_prod.events)

    # Jittor-internal reductions also spell dim as dims=/axis= and keepdims=1.
    for fn, expected_op in (
        (lambda: x.sum(dims=(1,), keepdims=1), "aten.sum.dim_IntList"),
        (lambda: x.sum(axis=1, keepdims=True), "aten.sum.dim_IntList"),
        (lambda: x.mean(dims=(1,), keepdims=1), "aten.mean.dim"),
    ):
        rec = _EventRecorder()
        with rec, torch.no_grad():
            out = fn()
        assert tuple(out.shape) == (2, 1)
        assert rec.events[0][0] == expected_op
        assert rec.events[0][1][1] == [1]
        assert rec.events[0][1][2] is True


@pytest.mark.parametrize(
    "label",
    [
        "F.softmax",
        "F.log_softmax",
        "F.cross_entropy",
        "F.rms_norm",
        "F.normalize",
        "F.scaled_dot_product_attention",
        "module.RMSNorm",
        "module.CrossEntropyLoss",
        "module.MHA",
        "module.TransformerEncoderLayer",
    ],
)
def test_high_level_ops_and_modules_succeed_under_dispatch_mode(label):
    torch.manual_seed(0)
    x23 = torch.ones(2, 3)
    x4 = torch.ones(2, 4)
    tel_x = torch.ones(2, 3, 4)
    logits = torch.zeros(2, 5)
    targets = torch.tensor([1, 4], dtype=torch.long)
    q = torch.ones(2, 3, 4)
    rms = nn.RMSNorm(4)
    ce = nn.CrossEntropyLoss()
    mha = nn.MultiheadAttention(4, 2, batch_first=True).eval()
    tel = nn.TransformerEncoderLayer(
        d_model=4, nhead=2, dim_feedforward=8, dropout=0.0, batch_first=True
    ).eval()

    cases = {
        "F.softmax": lambda: F.softmax(x23, dim=-1),
        "F.log_softmax": lambda: F.log_softmax(x23, dim=-1),
        "F.cross_entropy": lambda: F.cross_entropy(logits, targets),
        "F.rms_norm": lambda: F.rms_norm(x4, (4,), rms.weight),
        "F.normalize": lambda: F.normalize(x23, p=2.0, dim=1),
        "F.scaled_dot_product_attention": lambda: F.scaled_dot_product_attention(q, q, q),
        "module.RMSNorm": lambda: rms(x4),
        "module.CrossEntropyLoss": lambda: ce(logits, targets),
        "module.MHA": lambda: mha(q, q, q, need_weights=False)[0],
        "module.TransformerEncoderLayer": lambda: tel(tel_x),
    }
    fn = cases[label]
    with torch.no_grad():
        baseline = fn()
    rec = _EventRecorder()
    with rec, torch.no_grad():
        out = fn()
    assert rec.events, f"{label} emitted no ATen events under TorchDispatchMode"
    assert tuple(out.shape) == tuple(baseline.shape)
    assert torch.allclose(out, baseline, atol=1e-5, rtol=1e-5)
