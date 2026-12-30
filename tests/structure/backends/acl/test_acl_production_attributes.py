"""Exercise the actual Python owners and CodeOp payload without claiming NPU execution."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from _helpers.acl_recording_pipeline import build_pipeline


ROOT = Path(__file__).resolve().parents[4]
OPS = ROOT / "backends/acl/kernels/ops"


@pytest.fixture
def pipeline(monkeypatch):
    return build_pipeline(monkeypatch)


def test_dimensions_are_runtime_data_and_backward_keeps_its_own_values(pipeline):
    load, Tensor, calls = pipeline
    module = load("softmax_op")
    x = Tensor((2, 3), "float16")
    first, second = module.SoftmaxACL(), module.SoftmaxACL()
    first.execute(x, 0)
    second.execute(x, 1)
    assert calls[0]["cuda_src"] == calls[1]["cuda_src"]
    assert calls[0]["data"] != calls[1]["data"]
    assert calls[0]["outputs"][0].dtype == "float16"
    first.grad(Tensor((2, 3)))
    second.grad(Tensor((2, 3)))
    data = load("_attributes").attribute_data
    assert calls[2]["data"] == data("SoftmaxBackward", {"dim": 0})
    assert calls[3]["data"] == data("SoftmaxBackward", {"dim": 1})
    assert all(call["backend"] == "acl" for call in calls)
    assert all("attr->dim" not in call["cuda_src"] for call in calls)


def test_scalar_vector_and_composite_backward_owners_use_the_channel(pipeline):
    load, Tensor, calls = pipeline
    data = load("_attributes").attribute_data
    x = Tensor((2, 3))
    load("triu_op").TriuACL().execute(x, -(1 << 63))
    assert calls[-1]["data"] == data("Triu", {"diagonal": -(1 << 63)})
    flip = load("flip_op").FlipACL()
    flip.execute(x, (1, 0))
    flip.grad(x)
    assert calls[-1]["data"] == calls[-2]["data"] == data("Flip", {"axes": [1, 0]})
    cumulative = load("cumsum_op").CumsumACL()
    cumulative.execute(x, -1)
    cumulative.grad(x)
    assert [call["data"] for call in calls[-3:]] == [
        data("Flip", {"axes": [-1]}),
        data("Cumsum", {"dim": -1}),
        data("Flip", {"axes": [-1]}),
    ]
    assert calls[-2]["inputs"][0] is not x
    gather = load("gather_scatter_op").GatherACL()
    index = Tensor((2, 3), "int64")
    gather.execute(x, 1, index)
    gather.grad(x)
    assert calls[-1]["data"] == data("Scatter", {"axis": 1, "reduction": 1})
    scatter = load("gather_scatter_op").ScatterACL()
    scatter.execute(x, 0, index, x, "mul")
    assert calls[-1]["data"] == data("Scatter", {"axis": 0, "reduction": 2})
    scatter.grad(x)
    assert calls[-1]["data"] == data("Gather", {"dim": 0})


def test_swiglu_dimension_uses_typed_data_channel(pipeline, monkeypatch):
    load, Tensor, calls = pipeline
    attrs = load("_attributes")
    data = attrs.attribute_data
    mod = load("silu_op")
    monkeypatch.setattr(mod.jt.flags, "no_grad", 1)
    mod.SwiGluACL().execute(Tensor((2, 8), "float16"), -1)
    assert calls[-1]["data"] == data("SwiGlu", {"dim": 1})
    assert "op.dim =" not in calls[-1].get("cuda_src", "")
    monkeypatch.setattr(mod.jt.flags, "no_grad", 0)
    mod.SwiGluACL().execute(Tensor((2, 8), "float16"), -1)
    expected_train = dict(data("SwiGlu", {"dim": 1}))
    expected_train.update(data("SwiGluBackward", {"dim": 1}, prefix="acl_grad_attr."))
    expected_train.update({"multi_grad_read_inputs_mask": 1, "multi_grad_read_outputs_mask": 0, "multi_grad": 1})
    for k, v in expected_train.items():
        assert calls[-1]["data"][k] == v, (k, calls[-1]["data"].get(k), v)
    assert "op.dim =" not in calls[-1].get("cuda_src", "")


def test_prompt_attention_uses_typed_attributes_and_explicit_mask(pipeline, monkeypatch):
    load, Tensor, calls = pipeline
    module = load("flashattention_op")
    monkeypatch.setattr(module.jt.flags, "no_grad", 1)
    query, key, value = [Tensor((1, 4, 128, 64), "float16") for _ in range(3)]
    mask = Tensor((128, 128), "bool")
    output = module.PromptFlashAttentionACL(4, 0.125)(query, key, value, mask)
    assert output.shape == query.shape and output.dtype == query.dtype
    assert calls[-1]["inputs"] == [query, key, value, mask]
    assert calls[-1]["data"] == load("_attributes").attribute_data(
        "PromptFlashAttention", {"headNum": 4, "scale": 0.125})
    assert calls[-1]["backend"] == "acl"
    assert "attr->" not in calls[-1]["cuda_src"]
    monkeypatch.setattr(module.jt.flags, "no_grad", 0)
    with pytest.raises(RuntimeError, match="no_grad"):
        module.PromptFlashAttentionACL(4, 0.125)(query, key, value, mask)


def test_prompt_attention_selection_keeps_other_soc_and_semantics_on_original_path(pipeline, monkeypatch):
    load, _, _ = pipeline
    module = load("flashattention_op")
    monkeypatch.setattr(module, "soc_name", lambda: "Ascend310P3")
    monkeypatch.setattr(module, "kernel_available", lambda name: True)
    query, key = (1, 4, 502, 128), (1, 2, 502, 128)
    supported = module._supports_prompt_prefill
    assert supported(query, key, "float16", False, True, None)
    assert not supported(query, key, "float16", True, True, None)
    assert not supported(query, key, "float32", False, True, None)
    assert not supported(query, key, "float16", False, False, None)
    assert not supported(query, key, "float16", False, True, object())
    assert not supported(query, (1, 2, 503, 128), "float16", False, True, None)
    assert not supported((1, 4, 1, 128), (1, 2, 1, 128), "float16", False, True, None)
    assert not supported((1, 4, 65535, 128), (1, 2, 65535, 128), "float16", False, True, None)
    assert not supported((1, 4, 502, 8), (1, 2, 502, 8), "float16", False, True, None)
    monkeypatch.setattr(module, "soc_name", lambda: "Ascend910B3")
    assert not supported(query, key, "float16", False, True, None)
    monkeypatch.setattr(module, "soc_name", lambda: "Ascend310P3")
    monkeypatch.setattr(module, "kernel_available", lambda name: False)
    assert not supported(query, key, "float16", False, True, None)


def test_910b_prompt_admission_preserves_other_attention_paths(pipeline, monkeypatch):
    load, _, _ = pipeline
    module = load("flashattention_op")
    monkeypatch.setattr(module, "soc_name", lambda: "Ascend910B3")
    monkeypatch.setattr(module, "kernel_available", lambda name: True)
    supported = module._supports_prompt_full_910b
    q = (1, 4, 129, 64)
    assert supported(q, q, "float16", False, False, None)
    for dtype, training, causal, mask in [
        ("float32", False, False, None), ("bfloat16", False, False, None),
        ("float16", True, False, None), ("float16", False, True, None),
        ("float16", False, False, object()),
    ]:
        assert not supported(q, q, dtype, training, causal, mask)
    for k in [(1, 2, 129, 64), (1, 4, 128, 64)]:
        assert not supported(q, k, "float16", False, False, None)
    for shape in [(1, 4, 1, 64), (1, 4, 65535, 64), (129, 4, 128, 64),
                  (1, 257, 128, 64), (1, 4, 128, 8)]:
        assert not supported(shape, shape, "float16", False, False, None)
    for soc in ["Ascend310P3", "Ascend910", "Ascend910_9391"]:
        monkeypatch.setattr(module, "soc_name", lambda: soc)
        assert not supported(q, q, "float16", False, False, None)
    monkeypatch.setattr(module, "soc_name", lambda: "Ascend910B3")
    monkeypatch.setattr(module, "kernel_available", lambda name: False)
    assert not supported(q, q, "float16", False, False, None)


def test_index_copy_emits_independent_output_and_typed_dimension(pipeline):
    load, Tensor, calls = pipeline
    data = load("_attributes").attribute_data
    index_copy = load("gather_scatter_op").IndexCopyACL()
    base, index = Tensor((2, 3, 4), "float16"), Tensor((1,), "int64")
    source = Tensor((2, 1, 4), "float16")
    first = index_copy(base, 1, index, source)
    second_base = Tensor((2, 3, 4), "float16")
    second = index_copy(second_base, 1, index, source)
    index_copy(base, 2, index, Tensor((2, 3, 1), "float16"))

    assert first is not base and second is not second_base
    assert first.shape == second.shape == base.shape
    assert first.dtype == second.dtype == base.dtype
    assert calls[0]["inputs"] == [base, index, source]
    assert calls[1]["inputs"] == [second_base, index, source]
    assert calls[0]["data"] == calls[1]["data"] == data("IndexCopy", {"dim": 1})
    assert calls[2]["data"] == data("IndexCopy", {"dim": 2})
    assert calls[0]["cuda_src"] == calls[1]["cuda_src"] == calls[2]["cuda_src"]
    assert all(call["backend"] == "acl" for call in calls)
    assert all("outputs" not in call for call in calls)
    assert all("attr->dim" not in call["cuda_src"] for call in calls)


def test_concat_forward_uses_typed_data_channel(pipeline):
    load, Tensor, calls = pipeline
    data = load("_attributes").attribute_data
    load("concat_op").ConcatACL().execute([Tensor((2, 3)), Tensor((2, 5))], 1)
    expected = data("Concat", {"tensorNum": 2, "dim": 1})
    assert all(calls[-1]["data"].get(key) == value for key, value in expected.items())
    assert "op.jt_name = \"concat\"" not in calls[-1]["cuda_src"]


def test_grouped_add_rms_norm_uses_named_attribute_set(pipeline):
    load, Tensor, calls = pipeline
    load("norms_op").GroupedAddRmsNormACL()(Tensor((2, 4, 8)), Tensor((2, 4, 8)), Tensor((8,)), 0.125)
    payload = calls[-1]["data"]
    assert payload["acl_payload.norm.field.0.value"] == 0.125
    assert "acl_payload.norm." in calls[-1]["cuda_src"]


def test_flashattention_forward_backward_use_shared_typed_attributes():
    source = (OPS / "flashattention_op.py").read_text(encoding="utf-8")
    assert "attributes=attributes" in source
    assert "multi_grad_attributes=attributes" in source
    assert 'attribute_program("FlashAttention"' not in source
    assert 'attribute_program("FlashAttentionBackward"' not in source


def test_generated_and_runtime_attribute_sources_cannot_be_mixed(pipeline):
    load, Tensor, calls = pipeline
    code = load("_code").acl_code
    kwargs = dict(output_shapes=[(2, 3)], output_dtypes=["float32"], attributes={"dim": 1})
    with pytest.raises(ValueError, match="mutually exclusive"):
        code("Softmax", [Tensor((2, 3))], attr_code="op.run();", **kwargs)
    with pytest.raises(ValueError, match="reserved"):
        code("Softmax", [Tensor((2, 3))], extra_data={"acl_attr.version": 1}, **kwargs)
    assert not calls


def test_encoded_values_reach_real_cpp_attribute_types(pipeline, tmp_path):
    import re

    load, Tensor, calls = pipeline
    encode = load("_attributes").attribute_data
    spec = importlib.util.spec_from_file_location(
        "attribute_sdk_stub", ROOT / "tools/build/acl/make_cann_stub.py"
    )
    stubber = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stubber)
    stub = tmp_path / "sdk"
    stubber.build(ROOT / "backends/acl", stub)
    cases = [
        ("AdaptiveAvgPool2d", {"outputSize": [3, 4]},
         "dynamic_cast<AdaptiveAvgPool2dAttr*>(runner.op_attr.get())->outputSize == std::vector<int64_t>({3, 4})"),
        ("AdaptiveAvgPool2dBackward", {}, 'runner.jt_name == "adaptive_avg_pool2d_backward"'),
        ("Softmax", {"dim": -1}, "dynamic_cast<SoftmaxAttr*>(runner.op_attr.get())->dim == -1"),
        (
            "SoftmaxBackward",
            {"dim": 2},
            "dynamic_cast<SoftmaxAttr*>(runner.op_attr.get())->dim == 2",
        ),
        (
            "Triu",
            {"diagonal": -(1 << 63)},
            "dynamic_cast<TriuAttr*>(runner.op_attr.get())->diagonal == std::numeric_limits<int64_t>::min()",
        ),
        (
            "Flip",
            {"axes": [2, 0]},
            "dynamic_cast<ReduceAttr*>(runner.op_attr.get())->axes == std::vector<int64_t>({2, 0})",
        ),
        ("Cumsum", {"dim": -2}, "dynamic_cast<GatherAttr*>(runner.op_attr.get())->dim == -2"),
        ("Gather", {"dim": 1}, "dynamic_cast<GatherAttr*>(runner.op_attr.get())->dim == 1"),
        ("GatherV2", {"dim": 2}, 'dynamic_cast<GatherAttr*>(runner.op_attr.get())->dim == 2 && runner.jt_name == "gather_v2"'),
        ("IndexCopy", {"dim": 2},
         'dynamic_cast<GatherAttr*>(runner.op_attr.get())->dim == 2 && runner.jt_name == "indexcopy"'),
        ("PromptFlashAttention", {"headNum": 16, "scale": 0.125},
         'dynamic_cast<PromptFlashAttentionAttr*>(runner.op_attr.get())->headNum == 16 && '
         'dynamic_cast<PromptFlashAttentionAttr*>(runner.op_attr.get())->scale == 0.125 && '
         'runner.jt_name == "promptflashattention"'),
        (
            "Scatter",
            {"axis": -1, "reduction": 2},
            "dynamic_cast<ScatterAttr*>(runner.op_attr.get())->axis == -1 && "
            "dynamic_cast<ScatterAttr*>(runner.op_attr.get())->reduction == 2",
        ),
    ]
    cases.extend(
        [
            (
                "Conv2d",
                {
                    "convStrides": [2, 1], "convPads": [1, 0],
                    "convDilations": [1, 2], "group": 1,
                    "convOutPads": [0, 0], "cube_math_type": 1,
                },
                "!dynamic_cast<ConvAttr*>(runner.op_attr.get())->is_transposed",
            ),
            (
                "Conv2d",
                {
                    "convStrides": [2, 1], "convPads": [1, 0],
                    "convDilations": [1, 2], "group": 1,
                    "convOutPads": [1, 0], "cube_math_type": 1,
                    "is_transposed": True,
                },
                "dynamic_cast<ConvAttr*>(runner.op_attr.get())->is_transposed && "
                "dynamic_cast<ConvAttr*>(runner.op_attr.get())->convOutPads[0] == 1",
            ),
            (
                "Conv2dBackward",
                {
                    "convStrides": [2, 1],
                    "convPads": [1, 0],
                    "convDilations": [1, 2],
                    "group": 3,
                    "convOutPads": [0, 0],
                    "cube_math_type": 1,
                },
                "dynamic_cast<ConvAttr*>(runner.op_attr.get())->group == 3 && dynamic_cast<ConvAttr*>(runner.op_attr.get())->convStrides[0] == 2 && runner.cube_math_type == 1",
            ),
            (
                "LayerNormBackward",
                {"eps": 0.125, "normalizedShape": [3, 4]},
                "dynamic_cast<LayerNormAttr*>(runner.op_attr.get())->size == 2 && dynamic_cast<LayerNormAttr*>(runner.op_attr.get())->eps == 0.125",
            ),
            (
                "GroupNormBackward",
                {"batch": 2, "channels": 6, "spatialSize": 12, "groups": 3, "eps": 0.25},
                "dynamic_cast<GroupNormAttr*>(runner.op_attr.get())->spatialSize == 12",
            ),
            (
                "AvgpoolBackward",
                {
                    "kernel_size": [3, 2],
                    "poolStrides": [2, 1],
                    "poolPads": [1, 0],
                    "poolDilations": [1, 1],
                    "poolCeil": True,
                    "countIncludePad": False,
                },
                "dynamic_cast<PoolAttr*>(runner.op_attr.get())->poolCeil && !dynamic_cast<PoolAttr*>(runner.op_attr.get())->countIncludePad",
            ),
            (
                "UpsampleNearest2dBackward",
                {"outputSize": [4, 6], "inputSize": [1, 2, 2, 3]},
                "dynamic_cast<UpsampleNearest2dAttr*>(runner.op_attr.get())->inputSize[3] == 3",
            ),
            (
                "UpsampleBilinear2d",
                {"outputSize": [7, 9], "inputSize": [1, 2, 3, 4], "alignCorners": True},
                "dynamic_cast<UpsampleBilinear2dAttr*>(runner.op_attr.get())->alignCorners && "
                "dynamic_cast<UpsampleBilinear2dAttr*>(runner.op_attr.get())->outputSize[0] == 7",
            ),
            (
                "StridedSliceAssignV2",
                {"begins": [-(1 << 63)], "ends": [(1 << 63) - 1], "steps": [2], "axes": [0]},
                "dynamic_cast<StrideAttr*>(runner.op_attr.get())->ends[0] == std::numeric_limits<int64_t>::max()",
            ),
            (
                "Range",
                {"start": -(1 << 63), "end": (1 << 63) - 1, "step": 3},
                "dynamic_cast<RangeAttr*>(runner.op_attr.get())->start == std::numeric_limits<int64_t>::min()",
            ),
            (
                "Dropout",
                {"p": 0.25, "train": True, "seed": (1 << 63) - 1, "offset": 2},
                "dynamic_cast<DropoutAttr*>(runner.op_attr.get())->p == 0.25 && dynamic_cast<DropoutAttr*>(runner.op_attr.get())->seed == std::numeric_limits<int64_t>::max()",
            ),
            (
                "MatMul",
                {"mode": 2, "cube_math_type": 1},
                'runner.cube_math_type == 1 && runner.jt_name == "matmul_trans_0"',
            ),
            (
                "Roll",
                {"shifts": [-3, 2], "dims": [0, 1]},
                "runner.shifts[0] == -3 && runner.dims[1] == 1",
            ),
            (
                "IncreFlashAttention",
                {
                    "scale": 0.5,
                    "headNum": 8,
                    "keyValueHeadNum": 2,
                    "inputLayout": "BNSD",
                    "innerPrecise": 0,
                    "blockSize": 16,
                    "hasBlockTable": True,
                    "actualSeqLengths": [10, 12],
                },
                'dynamic_cast<IncreFlashAttentionAttr*>(runner.op_attr.get())->inputLayout == "BNSD" && dynamic_cast<IncreFlashAttentionAttr*>(runner.op_attr.get())->actualSeqLengths[1] == 12',
            ),
        ]
    )
    body = []
    for name, attributes, condition in cases:
        wire = encode(name, attributes)
        entries = ",".join(
            "{" + json.dumps(key) + "," + repr(value) + "}" for key, value in wire.items()
        )
        body.append(
            "{ Runner runner{" + json.dumps(name) + "}; Map data{" + entries + "}; "
            "apply_acl_code_attributes(runner, data); assert(" + condition + "); "
            "assert(!runner.jt_name.empty()); }"
        )
        if name == "StridedSliceAssignV2":
            body.append(
                '{ Runner runner{"StridedSliceAssignV2", "stridedsliceassignv2_grad"}; Map data{'
                + entries + '}; apply_acl_code_attributes(runner, data); '
                'assert(runner.jt_name == "stridedsliceassignv2_grad"); }'
            )
        if name == "Range":
            body.append(
                '{ Runner runner{"Softmax"}; Map data{' + entries + '}; bool rejected=false; '
                'try { apply_acl_code_attributes(runner,data,"acl_attr.","Range"); } '
                'catch (const InternalInvariantError&) { rejected=true; } assert(rejected); }'
            )
    # Exercise one real CodeOp data map carrying forward and backward owners.
    # Distinct values catch field overwrites as well as the extra-op-marker bug.
    code = load("_code").acl_code
    code("Softmax", [Tensor((2, 3))], output_shapes=[(2, 3)],
         output_dtypes=["float32"], attributes={"dim": 0},
         multi_grad_src="SoftmaxBackwardOpRunner op; op.run();",
         multi_grad_attributes={"dim": 1})
    combined = calls[-1]
    entries = ",".join(
        "{" + json.dumps(key) + "," + repr(value) + "}"
        for key, value in combined["data"].items()
    )
    for name, source, expected_dim in (
        ("Softmax", combined["cuda_src"], 0),
        ("SoftmaxBackward", combined["cuda_grad_src"][0], 1),
    ):
        application = re.search(r'apply_acl_code_attributes\(op, data, "([^"]+)", "[^"]+"\);', source)
        assert application is not None
        prefix = application.group(1)
        body.append(
            "{ Runner op{" + json.dumps(name) + "}; Map data{" + entries + "}; "
            + application.group() +
            " assert(dynamic_cast<SoftmaxAttr*>(op.op_attr.get())->dim == "
            + str(expected_dim) + "); "
            "data[" + json.dumps(prefix + "surprise") + "] = 1; bool rejected=false; "
            "try { " + application.group() + " } "
            "catch (const UserError&) { rejected=true; } assert(rejected); }"
        )
    # Feed the real SwiGlu producer into the production decoder and assignment.
    # A separate carrier without dim also instantiates the same template: adding
    # SwiGlu must not require every other runner to have a dimension member.
    for dim in (0, -1):
        load("silu_op").SwiGluACL().execute(Tensor((2, 8), "float16"), dim)
        swiglu = calls[-1]
        entries = ",".join(
            "{" + json.dumps(key) + "," + repr(value) + "}"
            for key, value in swiglu["data"].items()
        )
        application = re.search(
            r'apply_acl_code_attributes\(op, data, "([^"]+)", "SwiGlu"\);',
            swiglu["cuda_src"],
        )
        assert application is not None
        prefix = application.group(1)
        body.append(
            '{ SwiGluRunner op; Map data{' + entries + '}; '
            + application.group()
            + ' assert(op.dim == ' + str(dim % 2) + ' && op.jt_name == "swiglu"); '
            'auto good = data; data[' + json.dumps(prefix + 'surprise') + '] = 1; '
            'bool rejected=false; try { ' + application.group() + ' } '
            'catch (const UserError&) { rejected=true; } assert(rejected); '
            'Runner missing{"SwiGlu"}; rejected=false; '
            'try { apply_acl_code_attributes(missing, good, ' + json.dumps(prefix) + '); } '
            'catch (const InternalInvariantError&) { rejected=true; } assert(rejected); }'
        )
    # Run the *whole* generated BatchNorm backward program, not just an
    # extracted apply statement: attributes must exist when the runner launches.
    load("norms_op").BatchNormACL(eps=0.125, momentum=0.25, is_train=False)(
        Tensor((2, 3, 4, 4)), Tensor((3,)), Tensor((3,)), Tensor((3,)), Tensor((3,)))
    batch_norm = calls[-1]
    entries = ",".join(
        "{" + json.dumps(key) + "," + repr(value) + "}"
        for key, value in batch_norm["data"].items()
    )
    body.append(
        "{ Map data{" + entries + "}; "
        "int dout=0,in0=0,in1=0,in3=0,in4=0,pout1=0,pout2=0,out0=0,out1=0,out2=0; "
        + batch_norm["cuda_grad_src"][0] + " assert(op.executed); }"
    )
    unit = tmp_path / "attributes.cc"
    unit.write_text(
        """
#include "aclops/acl_code_attributes.h"
#include <cassert>
#include <limits>
#include <unordered_map>
using namespace jittor;
// Only the carrier is a stand-in. The decoder, schemas, attribute classes and
// field assignment code above are the exact production definitions.
struct Runner {
    string name, jt_name;
    std::unique_ptr<AclOpAttr> op_attr;
    int cube_math_type = 0;
    vector<int64_t> shifts, dims;
};
using Map = std::unordered_map<string, double>;
struct SwiGluRunner : Runner {
    int64_t dim = -1;
    SwiGluRunner() { name = "SwiGlu"; }
};
struct BatchNormBackwardOpRunner : Runner {
    bool executed = false;
    BatchNormBackwardOpRunner() { name = "BatchNormBackward"; }
    void add(int, bool) {}
    void run() {
        assert(op_attr && "attributes must be installed before executeOp");
        auto* attributes = dynamic_cast<BatchNormAttr*>(op_attr.get());
        assert(attributes && !attributes->is_train);
        assert(attributes->eps == 0.125 && attributes->momentum == 0.25);
        executed = true;
    }
};
int main() {
"""
        + "\n".join(body)
        + "\n}\n"
    )
    executable = tmp_path / "attributes"
    result = subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++14",
            "-pthread",
            "-I" + str(stub),
            "-I" + str(stub / "acl"),
            "-I" + str(ROOT / "src"),
            "-I" + str(ROOT / "backends/acl/include"),
            str(unit),
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_normalization_preserves_numpy_scalars_without_truncating_axes(pipeline):
    import numpy as np

    load, _, _ = pipeline
    encode = load("_attributes").attribute_data
    assert encode("Softmax", {"dim": np.int64(-1)}) == encode("Softmax", {"dim": -1})
    assert encode("Flip", {"axes": np.array([1, 0], dtype=np.int32)}) == encode(
        "Flip", {"axes": [1, 0]}
    )
    assert encode("RmsNorm", {"eps": np.float32(0.5)}) == encode("RmsNorm", {"eps": 0.5})
    with pytest.raises(load("acl_data").AclDataUserError, match="int64"):
        encode("Softmax", {"dim": np.float64(1.5)})
    with pytest.raises(load("acl_data").AclDataUserError, match="int64"):
        encode("Softmax", {"dim": True})


def test_complete_forward_backward_payloads_are_disjoint(pipeline):
    load, Tensor, calls = pipeline
    norms = load("norms_op")
    x, weight, bias = Tensor((2, 6, 4)), Tensor((6,)), Tensor((6,))
    norms.GroupNormACL(3, 0.125)(x, weight, bias)
    first = calls[-1]
    assert "acl_attr.op" in " ".join(first["data"])
    assert "apply_acl_code_attributes(op, data, \"acl_grad_attr.\", \"GroupNormBackward\")" in first["cuda_grad_src"][0]
    # Disjoint means disjoint: the two records share one CodeOp data map, so a
    # shared prefix would have the gradient encode overwrite the forward
    # record's version/fields/field.N lanes and leave a stray op marker behind.
    forward = {key[len("acl_attr."):] for key in first["data"]
               if key.startswith("acl_attr.")}
    gradient = {key[len("acl_grad_attr."):] for key in first["data"]
                if key.startswith("acl_grad_attr.")}
    assert forward and gradient
    # The overlap is the point: version, fields and field.N.* carry the same
    # names in both records, so one shared prefix would let the gradient
    # encode overwrite the forward lanes and leave a second op marker that the
    # forward decoder then rejects as an unknown key.
    assert forward & gradient
    assert len([key for key in first["data"] if ".op." in key]) == 2
    assert first["data"]["multi_grad"] == 1
    assert len(first["cuda_grad_src"]) == 1
    norms.LayerNormACL((6, 4), eps=0.125)(x, weight, bias)
    assert "apply_acl_code_attributes(op, data, \"acl_grad_attr.\", \"LayerNormBackward\")" in calls[-1]["cuda_grad_src"][0]
    # A product used to be the two-gradient CodeOp here, with its
    # `matmul_grad_x1` / `matmul_grad_x2` payload slots, and a transpose used
    # to follow it for the single-gradient shape. Both are core ops now --
    # `mapped_matmul` and the `transpose` row of `acl_ops` -- and assemble no
    # CodeOp payload at all, so the single-gradient case is carried by the
    # upsample below.
    load("upsample_op").UpsampleNearest2dACL()(Tensor((1, 2, 3, 4)), (6, 8))
    assert "UpsampleNearest2dBackward_op" in " ".join(calls[-1]["data"])
    dropout = load("dropout_op").DropoutACL()
    dropout(x, 0.25, True)
    dropout(x, 0.5, False)
    # Same runner source either way; p/train (and the backward scale) differ.
    assert calls[-1]["cuda_src"] == calls[-2]["cuda_src"]
    assert calls[-1]["data"] != calls[-2]["data"]
    assert calls[-1]["data"]["multi_grad"] == 1
    assert 'apply_acl_code_attributes(op, data, "acl_grad_attr.", "DropoutBackward")' in (
        calls[-1]["cuda_grad_src"][0])


def test_flash_attention_backward_attributes_precede_single_launch(pipeline):
    """Assemble the real attention CodeOp, including its multi-output gradient."""
    load, Tensor, calls = pipeline
    attention = load("flashattention_op").FlashAttentionACL(
        headnum=2, scale=0.25, layout="BNSD")
    q = Tensor((1, 2, 3, 8), "float16")
    output = attention(q, q, q)
    assert output.shape == q.shape
    call = calls[-1]
    assert call["data"]["multi_grad"] == 1
    assert len(call["cuda_grad_src"]) == 1
    backward = call["cuda_grad_src"][0]
    application = 'apply_acl_code_attributes(op, data, "acl_grad_attr.", "FlashAttentionBackward");'
    assert application in backward
    assert backward.count("op.run();") == 1
    assert backward.index(application) < backward.index("op.run();")
    assert all("op.add(out{}, false);".format(i) in backward for i in range(3))
    attribute_data = load("_attributes").attribute_data
    expected = attribute_data("FlashAttentionBackward", {
        "scale": 0.25, "keepProb": 1.0, "preToken": 2147483647,
        "nextToken": 2147483647, "headNum": 2, "inputLayout": "BNSD",
        "innerPrecise": 0, "sparseMode": 0, "psetype": 1,
        "prefix": [0], "qStartIdx": [0], "kvStartIdx": [0],
        "hasRealshift": False, "hasDropmask": False,
        "hasPaddingmask": False, "hasAttentmask": False,
    }, prefix="acl_grad_attr.")
    assert all(call["data"][key] == value for key, value in expected.items())


def test_packed_attention_keeps_query_and_kv_boundaries_in_both_programs(pipeline):
    load, Tensor, calls = pipeline
    kernel = load("flashattention_op").FlashAttentionACL
    q, kv = Tensor((7, 2, 64), "float16"), Tensor((9, 2, 64), "float16")
    encode = load("_attributes").attribute_data
    for q_ends, kv_ends in [((3, 7), (4, 9)), ((2, 7), (4, 9)), ((2, 7), (5, 9))]:
        attention = kernel(2, "TND", scale=0.25, actual_seq_qlen=q_ends, actual_seq_kvlen=kv_ends)
        result, maximum, denominator = attention(q, kv, kv, return_statistics=True)
        assert result.shape == q.shape
        assert maximum.shape == denominator.shape == (7, 2, 8)
        data = calls[-1]["data"]
        assert data["multi_grad_normalize_douts"] == 1
        attrs = {
            "scale": 0.25, "keepProb": 1.0, "preToken": 2147483647,
            "nextToken": 2147483647, "headNum": 2, "inputLayout": "TND",
            "innerPrecise": 0, "sparseMode": 0, "psetype": 1,
            "prefix": [], "qStartIdx": [], "kvStartIdx": [],
            "actualSeqQLen": q_ends, "actualSeqKvLen": kv_ends,
            "hasRealshift": False, "hasDropmask": False,
            "hasPaddingmask": False, "hasAttentmask": False,
        }
        for op, prefix in [("FlashAttention", "acl_attr."), ("FlashAttentionBackward", "acl_grad_attr.")]:
            expected = encode(op, attrs, prefix=prefix)
            assert all(data[key] == value for key, value in expected.items())


def test_incremental_attention_programs_keep_optional_mask_input_separate(pipeline, monkeypatch):
    load, Tensor, calls = pipeline
    jt = sys.modules["jittor"]

    def reshape(tensor, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if -1 in shape:
            known = 1
            for size in shape:
                if size != -1:
                    known *= size
            shape = tuple(tensor.numel() // known if size == -1 else size for size in shape)
        return Tensor(shape, tensor.dtype)

    monkeypatch.setattr(Tensor, "reshape", reshape, raising=False)
    monkeypatch.setattr(Tensor, "cast", lambda tensor, dtype: Tensor(tensor.shape, dtype), raising=False)
    monkeypatch.setattr(Tensor, "__mul__", lambda tensor, other: Tensor(tensor.shape, tensor.dtype), raising=False)
    monkeypatch.setattr(jt, "Var", Tensor, raising=False)
    monkeypatch.setattr(jt, "logical_not", lambda tensor: Tensor(tensor.shape, "bool"), raising=False)
    monkeypatch.setattr(jt, "logical_and", lambda left, right: Tensor(left.shape, "bool"), raising=False)
    monkeypatch.setattr(jt, "any", lambda tensor, dim, keepdims: Tensor(tensor.shape[:-1] + (1,), "bool"), raising=False)
    attention = load("flashattention_op").IncreFlashAttentionACL(16, 8, 128 ** -0.5)
    q, k, v = Tensor((1, 16, 1, 128), "float16"), Tensor((1, 8, 64, 128), "float16"), Tensor((1, 8, 64, 128), "float16")
    attention.execute(q, k, v)
    attention.execute(q, k, v, Tensor((1, 1, 1, 64), "bool"))
    attention.execute(q, k, v)
    k_long, v_long = Tensor((1, 8, 502, 128), "float16"), Tensor((1, 8, 502, 128), "float16")
    attention.execute(q, k_long, v_long, Tensor((1, 502), "bool"))

    assert [len(call["inputs"]) for call in calls] == [3, 4, 3, 4]
    for call, masked in zip(calls, (False, True, False, True)):
        assert ('op.add(in3, true);' in call["cuda_src"]) == masked
        assert call["cuda_grad_src"] == []
        if masked:
            assert call["inputs"][3].dtype == "bool"
    assert calls[0]["data"] is calls[2]["data"]
    assert calls[1]["data"] is calls[3]["data"]
    assert calls[1]["inputs"][3].shape == (1, 1, 1, 64)
    assert calls[3]["inputs"][3].shape == (1, 502)


def test_paged_fused_infer_attention_and_sparse_ops_use_typed_channel(pipeline):
    load, Tensor, calls = pipeline
    mod = load("flashattention_op")
    attrs = load("_attributes").attribute_data

    # 1. Paged FusedInferAttentionACL: unified 5D kv_cache and separate 4D key/value
    q = Tensor((8192, 12, 256), "bfloat16")
    kv5 = Tensor((2, 512, 128, 2, 256), "bfloat16")
    k4 = Tensor((512, 128, 2, 256), "bfloat16")
    v4 = Tensor((512, 128, 2, 256), "bfloat16")
    mask = Tensor((2048, 2048), "bool")
    bt = Tensor((1, 512), "int32")

    out5 = mod.FusedInferAttentionACL(
        12, 2, 256 ** -0.5, layout="TND", sparse_mode=3, inner_precise=0,
        next_tokens=0, actual_seq_lengths=[8192], actual_seq_lengths_kv=[65536],
        block_size=128,
    )(q, kv5, atten_mask=mask, block_table=bt)
    assert out5.shape == q.shape and out5.dtype == "bfloat16"
    assert calls[-1]["inputs"] == [q, kv5, mask, bt]
    assert calls[-1]["data"] == attrs("FusedInferAttention", {
        "headNum": 12, "keyValueHeadNum": 2, "scale": 256 ** -0.5,
        "sparseMode": 3, "innerPrecise": 0, "preToken": 2147483647, "nextToken": 0,
        "inputLayout": "TND", "hasPse": False, "hasAttenMask": True,
        "blockSize": 128, "hasBlockTable": True,
        "actualSeqLengths": [8192], "actualSeqLengthsKv": [65536],
    })
    src5 = calls[-1]["cuda_src"]

    # Varying seq lengths must preserve identical cuda_src (zero recompile)
    mod.FusedInferAttentionACL(
        12, 2, 256 ** -0.5, layout="TND", sparse_mode=3, inner_precise=0,
        next_tokens=0, actual_seq_lengths=[8192], actual_seq_lengths_kv=[32768],
        block_size=128,
    )(q, kv5, atten_mask=mask, block_table=bt)
    assert calls[-1]["cuda_src"] == src5
    assert calls[-1]["data"] != calls[-2]["data"]

    out4 = mod.FusedInferAttentionACL(
        12, 2, 256 ** -0.5, layout="TND", sparse_mode=3, inner_precise=0,
        next_tokens=0, actual_seq_lengths=[8192], actual_seq_lengths_kv=[65536],
    )(q, k4, v4, atten_mask=mask, block_table=bt)
    assert out4.shape == q.shape
    assert calls[-1]["inputs"] == [q, k4, v4, mask, bt]

    # 2. LightningIndexerACL: decode & prefill reuse identical cuda_src
    qi = Tensor((8192, 4, 128), "bfloat16")
    ki = Tensor((200, 128, 1, 128), "bfloat16")
    wi = Tensor((8192, 4), "bfloat16")
    aq = Tensor((4,), "int32")
    ak = Tensor((4,), "int32")
    bti = Tensor((4, 128), "int32")
    dep = Tensor((1,), "int8")
    li = mod.LightningIndexerACL(sparse_count=512, sparse_mode=3)
    idx_out = li(qi, ki, wi, aq, ak, block_table=bti)
    assert idx_out.shape == (8192, 1, 512) and idx_out.dtype == "int32"
    assert calls[-1]["inputs"] == [qi, ki, wi, aq, ak, bti]
    li_src = calls[-1]["cuda_src"]
    assert "attr->" not in li_src
    idx_dep = li(qi, ki, wi, aq, ak, block_table=bti, dep_token=dep)
    assert idx_dep.shape == (8192, 1, 512)
    assert calls[-1]["inputs"] == [qi, ki, wi, aq, ak, bti, dep]

    # 3. SparseFlashAttentionACL: PA_BSND paged & TND dense
    qs = Tensor((8192, 4, 512), "bfloat16")
    kv512 = Tensor((560, 128, 1, 512), "bfloat16")
    sidx = Tensor((8192, 1, 513), "int32")
    qr = Tensor((8192, 4, 64), "bfloat16")
    kr = Tensor((560, 128, 1, 64), "bfloat16")
    sfa = mod.SparseFlashAttentionACL(256 ** -0.5, sparse_block_size=4, layout_kv="PA_BSND")
    sout = sfa(qs, kv512, kv512, sidx, aq, ak, block_table=bti, query_rope=qr, key_rope=kr, dep_token=dep)
    assert sout.shape == qs.shape and sout.dtype == "bfloat16"
    assert calls[-1]["inputs"] == [qs, kv512, kv512, sidx, aq, ak, bti, qr, kr, dep]
    assert "attr->" not in calls[-1]["cuda_src"]
