"""Regression tests for Batch B contracts: FX (#19332, #19329), Export (#19331),
ONNX (#19330), and Nested tensors (#19345, #19344)."""

import io
import operator
import re
import threading

import numpy as np
import pytest
import torch
import torch.fx as fx
from torch.nested._internal.nested_tensor import NestedTensor

from _helpers.capability import require_accelerator


def _require_device(device: str) -> None:
    if device == "cuda":
        require_accelerator("cuda")


# ---------------------------------------------------------------------------
# #19332: FX Proxy sequence unpacking, abs(), and len()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_fx_proxy_unpack_and_abs_len_contracts(device):
    _require_device(device)

    class ShapeUnpack(torch.nn.Module):
        def forward(self, x):
            b, c, h, w = x.shape
            return x + b + c + h + w

    class TupleUnpack(torch.nn.Module):
        def forward(self, inputs):
            a, b = inputs
            return a + b

    def abs_fn(x):
        return abs(x) + x

    def len_fn(x):
        return len(x)

    def loop_fn(x):
        return [v for v in x]

    traced_shape = fx.symbolic_trace(ShapeUnpack())
    shape_targets = [
        node.target for node in traced_shape.graph.nodes if node.op == "call_function"
    ]
    assert shape_targets == [
        getattr,
        operator.getitem,
        operator.getitem,
        operator.getitem,
        operator.getitem,
        operator.add,
        operator.add,
        operator.add,
        operator.add,
    ]
    x4 = torch.zeros(2, 3, 4, 5, device=device)
    out_shape = traced_shape(x4)
    assert tuple(out_shape.shape) == (2, 3, 4, 5)
    np.testing.assert_allclose(out_shape.detach().cpu().numpy(), np.full((2, 3, 4, 5), 14.0))

    traced_tuple = fx.symbolic_trace(TupleUnpack())
    tuple_targets = [
        node.target for node in traced_tuple.graph.nodes if node.op == "call_function"
    ]
    assert tuple_targets == [operator.getitem, operator.getitem, operator.add]
    pair = (torch.ones(2, device=device), torch.full((2,), 2.0, device=device))
    out_tuple = traced_tuple(pair)
    np.testing.assert_allclose(out_tuple.detach().cpu().numpy(), [3.0, 3.0])

    traced_abs = fx.symbolic_trace(abs_fn)
    abs_targets = [
        node.target for node in traced_abs.graph.nodes if node.op == "call_function"
    ]
    assert abs_targets == [operator.abs, operator.add]
    inp = torch.tensor([-2.0, 3.0, -5.0], device=device)
    np.testing.assert_allclose(traced_abs(inp).detach().cpu().numpy(), [0.0, 6.0, 0.0])

    with pytest.raises(RuntimeError, match=r"torch\.fx\.wrap\('len'\)"):
        fx.symbolic_trace(len_fn)

    with pytest.raises(fx.TraceError):
        fx.symbolic_trace(loop_fn)


# ---------------------------------------------------------------------------
# #19329: FX default arguments on Graph.placeholder, Tracer, Node, and codegen
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_fx_placeholder_defaults_and_codegen(device):
    _require_device(device)

    graph = fx.Graph()
    p_req = graph.placeholder("x")
    p_int = graph.placeholder("y", default_value=3)
    p_none = graph.placeholder("z", default_value=None)
    graph.output(p_req)

    assert p_req.args == ()
    assert p_req.format_node() == "%x : [num_users=1] = placeholder[target=x]"
    assert p_int.args == (3,)
    assert p_int.format_node() == "%y : [num_users=0] = placeholder[target=y](default=3)"
    assert p_none.args == (None,)
    assert p_none.format_node() == "%z : [num_users=0] = placeholder[target=z](default=None)"

    def add_default(x, y=2, scale=1.5, bias=None):
        out = x * scale + y
        return out

    traced = fx.symbolic_trace(add_default)
    ph_args = [n.args for n in traced.graph.nodes if n.op == "placeholder"]
    assert ph_args == [(), (2,), (1.5,), (None,)]
    sig_line = traced.code.strip().splitlines()[0]
    assert sig_line == "def forward(self, x, y = 2, scale = 1.5, bias = None):"

    sample = torch.ones(2, device=device)
    np.testing.assert_allclose(traced(sample).detach().cpu().numpy(), [3.5, 3.5])
    np.testing.assert_allclose(traced(sample, 10).detach().cpu().numpy(), [11.5, 11.5])
    interp_out = fx.Interpreter(traced).run(sample)
    np.testing.assert_allclose(interp_out.detach().cpu().numpy(), [3.5, 3.5])


# ---------------------------------------------------------------------------
# #19331: torch.export.export isolates example validation side effects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_export_does_not_mutate_live_module_counters_or_batchnorm(device):
    _require_device(device)

    class Probe(torch.nn.Module):
        def __init__(self, with_lock=False):
            super().__init__()
            self.calls = 0
            self.bn = torch.nn.BatchNorm1d(2)
            if with_lock:
                self._lock = threading.Lock()

        def forward(self, x):
            self.calls += 1
            return self.bn(x)

    for with_lock in (False, True):
        model = Probe(with_lock=with_lock).to(device).train()
        rm_before = model.bn.running_mean.detach().cpu().numpy().copy()
        rv_before = model.bn.running_var.detach().cpu().numpy().copy()
        nbt_before = int(model.bn.num_batches_tracked.item())

        x = torch.ones(4, 2, device=device) * 5.0
        program = torch.export.export(model, (x,))
        assert program.module() is model
        assert model.calls == 0
        np.testing.assert_array_equal(model.bn.running_mean.detach().cpu().numpy(), rm_before)
        np.testing.assert_array_equal(model.bn.running_var.detach().cpu().numpy(), rv_before)
        assert int(model.bn.num_batches_tracked.item()) == nbt_before


# ---------------------------------------------------------------------------
# #19330: torch.onnx.export scalar constant binary arithmetic lowering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("opset", (17, 18))
def test_onnx_export_scalar_binary_arithmetic(device, opset):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    _require_device(device)

    class ScalarMul(torch.nn.Module):
        def forward(self, x):
            return x * 2

    class ScalarAffine(torch.nn.Module):
        def forward(self, x):
            return x * 2 + 1

    class ScalarLeftRightDiv(torch.nn.Module):
        def forward(self, x):
            return (2.0 - x) / 2.0

    sample = torch.tensor([[1.0, -2.0, 4.0], [0.5, 3.0, -1.0]], device=device)
    cases = (
        (ScalarMul(), ["Constant", "Mul"]),
        (ScalarAffine(), ["Constant", "Mul", "Constant", "Add"]),
        (ScalarLeftRightDiv(), ["Constant", "Sub", "Constant", "Div"]),
    )
    for model, expected_ops in cases:
        model.eval()
        buf = io.BytesIO()
        torch.onnx.export(
            model,
            (sample,),
            buf,
            input_names=["x"],
            output_names=["y"],
            dynamo=False,
            opset_version=opset,
        )
        proto = onnx.load_from_string(buf.getvalue())
        onnx.checker.check_model(proto, full_check=True)
        assert [n.op_type for n in proto.graph.node] == expected_ops

        sess = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
        got, = sess.run(["y"], {"x": sample.detach().cpu().numpy()})
        with torch.no_grad():
            expected = model(sample).detach().cpu().numpy()
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# #19345: torch.nested layout contract & symbolic ragged dimension size
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_nested_layout_contract_and_symbolic_ragged_dim(device):
    _require_device(device)

    pairs = [
        torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device),
        torch.tensor([[7.0, 8.0, 9.0]], device=device),
        torch.tensor(
            [[10.0, 11.0, 12.0], [13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
            device=device,
        ),
    ]

    for ctor in (
        lambda: torch.nested.nested_tensor(pairs),
        lambda: torch.nested.as_nested_tensor(pairs),
        lambda: torch.nested.nested_tensor(pairs, layout=torch.strided),
        lambda: torch.nested.as_nested_tensor(pairs, layout=torch.strided),
    ):
        nt_s = ctor()
        assert type(nt_s).__name__ == "Tensor"
        assert not isinstance(nt_s, NestedTensor)
        assert isinstance(nt_s, torch.Tensor)
        assert torch.is_tensor(nt_s)
        assert nt_s.is_nested
        assert nt_s.layout == torch.strided
        assert nt_s.layout is torch.strided
        assert isinstance(nt_s.layout, torch.layout)
        assert nt_s.size(0) == 3
        assert nt_s.size(2) == 3
        with pytest.raises(RuntimeError, match="irregular"):
            nt_s.size(1)
        assert tuple(nt_s.to_padded_tensor(0.0).shape) == (3, 3, 3)

    nt_j = torch.nested.nested_tensor(pairs, layout=torch.jagged)
    assert type(nt_j).__name__ == "NestedTensor"
    assert isinstance(nt_j, NestedTensor)
    assert isinstance(nt_j, torch.Tensor)
    assert torch.is_tensor(nt_j)
    assert nt_j.layout == torch.jagged
    assert nt_j.layout is torch.jagged
    assert isinstance(nt_j.layout, torch.layout)
    assert len(nt_j.shape) == 3
    assert nt_j.shape[0] == 3 and nt_j.shape[2] == 3
    assert nt_j.size(2) == 3
    assert nt_j.size(1) == nt_j.shape[1]
    assert nt_j.size(1) != -1
    assert re.match(r"^j\d+$", repr(nt_j.size(1)))

    with pytest.raises(
        RuntimeError,
        match=r"Specified layout is unsupported for nested tensors: torch\.sparse_coo",
    ):
        torch.nested.nested_tensor(pairs, layout=torch.sparse_coo)

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        torch.nested.nested_tensor(pairs, unknown_kw=1)

    with pytest.raises(RuntimeError, match="empty tensor list"):
        torch.nested.nested_tensor([], layout=torch.jagged)

    with pytest.raises(RuntimeError, match="zero-dim"):
        torch.nested.nested_tensor([torch.tensor(1.0, device=device)], layout=torch.jagged)

    with pytest.raises(RuntimeError, match="Converting between nested tensor layouts"):
        torch.nested.as_nested_tensor(nt_j, layout=torch.strided)


# ---------------------------------------------------------------------------
# #19344: torch.nested.nested_tensor_from_jagged parameter contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_nested_tensor_from_jagged_contracts(device):
    _require_device(device)

    vals = torch.arange(18.0, device=device).reshape(6, 3)
    offs = torch.tensor([0, 2, 3], device=device)
    lens = torch.tensor([2, 1], device=device)

    with pytest.raises(
        RuntimeError,
        match="At least one of offsets or lengths is required",
    ):
        torch.nested.nested_tensor_from_jagged(vals)

    # 1. lengths-only construction derives offsets via cumsum and has no holes.
    nt_len = torch.nested.nested_tensor_from_jagged(vals, lengths=lens)
    assert nt_len.offsets().detach().cpu().tolist() == [0, 2, 3]
    assert nt_len.lengths() is None
    assert nt_len.shape[0] == 2 and nt_len.shape[2] == 3
    assert re.match(r"^j\d+$", repr(nt_len.shape[1]))
    assert tuple(nt_len.to_padded_tensor(0.0).shape) == (2, 2, 3)

    # 2. Positional lengths alongside offsets records holes and refuses to_padded_tensor.
    nt_holes = torch.nested.nested_tensor_from_jagged(vals, offs, lens)
    assert nt_holes.lengths().detach().cpu().tolist() == [2, 1]
    with pytest.raises(
        RuntimeError,
        match=r"to_padded_tensor\(\): not supported for nested tensors with holes",
    ):
        nt_holes.to_padded_tensor(0.0)

    # 3. Explicit jagged_dim=2 on 3-D values packs values dim 1 instead of guessing.
    v3 = torch.arange(18.0, device=device).reshape(3, 3, 2)
    nt_j2 = torch.nested.nested_tensor_from_jagged(v3, offs, jagged_dim=2)
    assert nt_j2.shape[0] == 2 and nt_j2.shape[1] == 3 and nt_j2.shape[3] == 2
    assert re.match(r"^j\d+$", repr(nt_j2.shape[2]))
    assert [tuple(r.shape) for r in nt_j2.unbind(0)] == [(3, 2, 2), (3, 1, 2)]

    # 4. max_seqlen controls default padded length along ragged dimension.
    nt_max = torch.nested.nested_tensor_from_jagged(
        vals, offs, min_seqlen=1, max_seqlen=3
    )
    assert tuple(nt_max.to_padded_tensor(0.0).shape) == (2, 3, 3)

    # 5. Invalid jagged_dim and unknown kwargs rejected matching PyTorch 2.11.
    with pytest.raises(ValueError, match="Expected jagged_dim >=1"):
        torch.nested.nested_tensor_from_jagged(vals, offs, jagged_dim=0)
    with pytest.raises(IndexError):
        torch.nested.nested_tensor_from_jagged(vals, offs, jagged_dim=3)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        torch.nested.nested_tensor_from_jagged(vals, offs, unknown_kw=1)
