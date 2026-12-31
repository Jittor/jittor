"""Legacy ONNX export and named dimension contracts from PyTorch 2.11."""

import io

import numpy as np
import pytest
import torch


def test_dim_instances_and_hints():
    from torch.export import Dim, dims

    batch = Dim("batch", min=1, max=8)
    assert type(batch) is Dim
    assert repr(batch) == "Dim('batch', min=1, max=8)"
    assert repr(Dim("seq")) == "Dim('seq', min=0)"
    assert repr(Dim("width", min=2)) == "Dim('width')"
    assert repr(Dim.AUTO) == "DimHint(AUTO)"
    assert repr(Dim.DYNAMIC) == "DimHint(DYNAMIC)"
    assert repr(Dim.STATIC) == "DimHint(STATIC)"
    pair = dims("left", "right", min=1, max=4)
    assert all(isinstance(d, Dim) for d in pair)
    assert repr(pair) == "(Dim('left', min=1, max=4), Dim('right', min=1, max=4))"
    with pytest.raises(AssertionError, match="valid identifier"):
        Dim("invalid name")
    with pytest.raises(AssertionError, match="inconsistent"):
        Dim("empty", min=2, max=2)


def test_derived_dims_keep_root_and_transform_bounds():
    from torch.export import Dim

    d = Dim("batch", min=1, max=8)
    for expr, name, low, high in (
        (d + 1, "batch + 1", 2, 9),
        (d - 1, "batch - 1", 0, 7),
        (2 * d, "2*batch", 2, 16),
        ((3 + d) * 2 - 1, "2*batch + 5", 7, 21),
    ):
        assert isinstance(expr, Dim)
        assert expr.root is d
        assert expr.__name__ == repr(expr) == name
        assert (expr.min, expr.max) == (low, high)
        assert expr.fn(d.max) == high
    assert repr((2 * Dim("seq") + 1).max) == "int_oo"
    with pytest.raises(AssertionError, match="derived min"):
        _ = (d - 2).min
    with pytest.raises(AssertionError, match="derived max"):
        _ = (Dim("large", max=2**62) * 2).max
    for invalid in (lambda: d * 0, lambda: -1 * d, lambda: 1 - d,
                    lambda: d + d, lambda: d - 1.5):
        with pytest.raises(NotImplementedError):
            invalid()


def _export(model, args=(), **options):
    onnx = pytest.importorskip("onnx")
    stream = io.BytesIO()
    torch.onnx.export(model.eval(), args, stream, dynamo=False, **options)
    proto = onnx.load_from_string(stream.getvalue())
    onnx.checker.check_model(proto, full_check=True)
    return proto


def _session(proto):
    ort = pytest.importorskip("onnxruntime")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(proto.SerializeToString(), options, providers=["CPUExecutionProvider"])


def _dims(info):
    return [d.dim_param or d.dim_value for d in info.type.tensor_type.shape.dim]


class Difference(torch.nn.Module):
    def forward(self, x, y):
        return x - y


@pytest.mark.parametrize("form", ["positional", "kwargs", "mixed", "dict", "tuple_dict", "trailing"])
def test_onnx_binds_examples_in_forward_order(form):
    x = torch.ones(2, 3)
    y = torch.ones(3) * 3
    by_name = {"y": y, "x": x}
    args, kwargs = {
        "positional": ((x, y), None),
        "kwargs": ((), by_name),
        "mixed": ((x,), {"y": y}),
        "dict": (by_name, None),
        "tuple_dict": ((by_name,), None),
        "trailing": ((x, {"y": y}), None),
    }[form]
    proto = _export(Difference(), args, kwargs=kwargs, input_names=["lhs", "rhs"],
                    dynamic_axes={"lhs": {0: "batch"}}, opset_version=17)
    assert [_dims(i) for i in proto.graph.input] == [["batch", 3], [3]]
    assert _dims(proto.graph.output[0]) == ["batch", 3]
    got, = _session(proto).run(None, {"lhs": x.numpy(), "rhs": y.numpy()})
    np.testing.assert_array_equal(got, (x - y).numpy())


def test_onnx_kwargs_can_skip_a_default_argument():
    class Offset(torch.nn.Module):
        def forward(self, x, offset=1, y=None):
            return x + y + offset

    x = torch.ones(2, 3)
    proto = _export(Offset(), (x, {"y": x}), input_names=["left", "right"])
    got, = _session(proto).run(None, {"left": x.numpy(), "right": x.numpy()})
    np.testing.assert_array_equal(got, x.numpy() * 3)


def test_onnx_kwargs_defaults_and_binding_errors():
    onnx = pytest.importorskip("onnx")
    x = torch.ones(2, 3)
    buf = io.BytesIO()
    torch.onnx.export(Difference(), f=buf, kwargs={"x": x, "y": x}, dynamo=False)
    assert onnx.load_from_string(buf.getvalue()).opset_import[0].version == 20
    for kwargs in ({"x": x, "y": x}, {"z": x}, {"y": 3}, [x]):
        with pytest.raises(TypeError):
            torch.onnx.export(Difference(), (x,), buf, kwargs=kwargs, dynamo=False)


class LinearNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)

    def forward(self, x):
        return self.linear(x)


@pytest.mark.parametrize("opset,ir", [(1, 3), (5, 3), (6, 3), (7, 3), (8, 3), (9, 4),
                                      (10, 5), (11, 6), (15, 8), (20, 9), (23, 11)])
def test_onnx_legacy_versions(opset, ir):
    onnx = pytest.importorskip("onnx")
    if opset > onnx.defs.onnx_opset_version():
        pytest.skip("opset unavailable in installed ONNX")
    model = LinearNet().eval()
    x = torch.linspace(-1., 1., 6).reshape(2, 3)
    proto = _export(model, x, opset_version=opset, input_names=["x"])
    assert [(o.domain, o.version) for o in proto.opset_import] == [("", opset)]
    assert proto.ir_version == ir
    assert len(proto.graph.input) == (3 if ir == 3 else 1)
    if 7 <= opset <= 15:
        got, = _session(proto).run(None, {"x": x.numpy()})
        np.testing.assert_allclose(got, model(x).detach().numpy(), atol=1e-6)


@pytest.mark.parametrize("opset", [0, 2, 3, 4, 24, 28])
def test_onnx_unsupported_versions(opset):
    with pytest.raises(RuntimeError, match="Unsupported onnx_opset_version"):
        _export(LinearNet(), torch.ones(2, 3), opset_version=opset)


def test_onnx_pooling_attributes_respect_opset():
    x = torch.ones(1, 2, 4, 4)
    model = torch.nn.Sequential(torch.nn.MaxPool2d(2), torch.nn.AvgPool2d(2))
    proto = _export(model, x, opset_version=7)
    for node in proto.graph.node:
        assert not {"ceil_mode", "dilations"} & {a.name for a in node.attribute}
    ceil = torch.nn.Sequential(torch.nn.MaxPool2d(2, ceil_mode=True))
    with pytest.raises(NotImplementedError, match="ceil_mode"):
        _export(ceil, x, opset_version=9)
    _export(ceil, x, opset_version=10)


def test_onnx_dynamic_batch_through_conv_flatten_linear():
    model = torch.nn.Sequential(torch.nn.Conv2d(2, 2, 1), torch.nn.ReLU(),
                                torch.nn.Flatten(), torch.nn.Linear(32, 2)).eval()
    proto = _export(model, torch.ones(1, 2, 4, 4), opset_version=17,
                    input_names=["images"], output_names=["logits"],
                    dynamic_axes={"images": {0: "batch"}})
    assert _dims(proto.graph.output[0]) == ["batch", 2]
    session = _session(proto)
    assert session.get_outputs()[0].shape == ["batch", 2]
    x = torch.randn(3, 2, 4, 4)
    got, = session.run(None, {"images": x.numpy()})
    np.testing.assert_allclose(got, model(x).detach().numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("opset", [12, 17, 18])
def test_onnx_dynamic_axes_follow_permutations_and_reductions(opset):
    class Axes(torch.nn.Module):
        def forward(self, x):
            return (x.transpose(0, 1), x.permute(2, 0, 1), x.sum(dim=1),
                    x.mean(dim=2), x.mean(dim=0), x.mean(dim=1, keepdim=True))

    x = torch.ones(2, 2, 4)
    proto = _export(Axes(), x, input_names=["x"], opset_version=opset,
                    output_names=["t", "p", "s", "m", "reduced", "override"],
                    dynamic_axes={"x": {0: "batch"}, "override": {0: "explicit"}})
    assert [_dims(o) for o in proto.graph.output] == [
        [2, "batch", 4], [4, "batch", 2], ["batch", 4],
        ["batch", 2], [2, 4], ["explicit", 1, 4],
    ]


@pytest.mark.parametrize("keep", [False, True])
def test_onnx_bfloat16_linear_preserves_weight_words_and_loads(keep):
    onnx = pytest.importorskip("onnx")
    model = LinearNet().to(torch.bfloat16).eval()
    x = torch.ones(2, 3).to(torch.bfloat16)
    proto = _export(model, x, opset_version=17, keep_initializers_as_inputs=keep)
    assert len(proto.graph.input) == (3 if keep else 1)
    for info in [*proto.graph.input, *proto.graph.output]:
        assert info.type.tensor_type.elem_type == onnx.TensorProto.BFLOAT16
    weight, bias = proto.graph.initializer
    for init, expected in ((weight, model.linear.weight.detach().float().numpy().T),
                           (bias, model.linear.bias.detach().float().numpy())):
        assert init.data_type == onnx.TensorProto.BFLOAT16
        assert list(init.dims) == list(expected.shape)
        words = np.frombuffer(init.raw_data, dtype="<u2").reshape(expected.shape)
        np.testing.assert_array_equal(words, expected.view(np.uint32) >> 16)
    _session(proto)


def test_onnx_bfloat16_linear_runs_with_bfloat16_io():
    onnx = pytest.importorskip("onnx")
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3).to(torch.bfloat16).eval()
    x = torch.linspace(-1., 1., 8).reshape(2, 4).to(torch.bfloat16)
    proto = _export(model, kwargs={"input": x}, opset_version=17,
                    input_names=["x"], output_names=["y"])
    session = _session(proto)
    # Bind raw BF16 buffers because the standard NumPy feed accepts no BF16.
    words = x.view(torch.int16).numpy()
    result = np.empty((2, 3), dtype=np.uint16)
    binding = session.io_binding()
    dtype = onnx.TensorProto.BFLOAT16
    binding.bind_input("x", "cpu", 0, dtype, words.shape, words.ctypes.data)
    binding.bind_output("y", "cpu", 0, dtype, result.shape, result.ctypes.data)
    session.run_with_iobinding(binding)
    actual = (result.astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_allclose(actual, model(x).detach().float().numpy(), atol=1e-2, rtol=1e-2)


def test_onnx_bfloat16_conv_and_non_affine_batch_norm():
    onnx = pytest.importorskip("onnx")
    model = torch.nn.Sequential(torch.nn.Conv2d(2, 2, 1),
                                torch.nn.BatchNorm2d(2, affine=False)).to(torch.bfloat16)
    proto = _export(model, torch.ones(2, 2, 4, 4).to(torch.bfloat16), opset_version=17)
    initializers = proto.graph.initializer
    assert len(initializers) == 6
    assert all(t.data_type == onnx.TensorProto.BFLOAT16 for t in initializers)
    for init, word in zip(initializers[2:4], (0x3f80, 0)):
        np.testing.assert_array_equal(np.frombuffer(init.raw_data, dtype="<u2"), [word, word])
    _session(proto)
