"""Record real ACL graph builders without loading Jittor, compiling, or using CANN."""

from contextlib import nullcontext
import struct
import sys
from types import SimpleNamespace

import pytest

from _helpers.acl_recording_pipeline import build_pipeline


@pytest.fixture
def pipeline(monkeypatch):
    return build_pipeline(monkeypatch)


@pytest.fixture
def inference_pipeline(pipeline, monkeypatch):
    load, Tensor, calls = pipeline
    jt = sys.modules["jittor"]
    function_calls, empty_calls = [], []
    mapped_calls = []

    def mapped_concat(inputs, dim):
        output = object()
        mapped_calls.append((inputs, dim, output))
        return output

    class Function:
        def __call__(self, *args):
            function_calls.append(args)
            return self.execute(*args)

    def empty(shape, dtype):
        output = Tensor(shape, dtype)
        empty_calls.append(output)
        return output

    record_code = jt.code

    def code(*args, **kwargs):
        outputs = record_code(*args, **kwargs)
        calls[-1]["result_shapes"] = [tensor.shape for tensor in outputs]
        calls[-1]["result_dtypes"] = [tensor.dtype for tensor in outputs]
        calls[-1]["results"] = outputs
        return outputs

    monkeypatch.setattr(jt, "Function", Function)
    monkeypatch.setattr(jt, "empty", empty)
    monkeypatch.setattr(jt, "code", code)
    monkeypatch.setattr(jt, "core", SimpleNamespace(
        ops=SimpleNamespace(mapped_concat=mapped_concat)), raising=False)
    monkeypatch.setattr(jt.flags, "no_grad", 1)
    return SimpleNamespace(load=load, Tensor=Tensor, calls=calls, jt=jt,
                           function_calls=function_calls, empty_calls=empty_calls,
                           mapped_calls=mapped_calls)


@pytest.mark.parametrize("dtype,weight_dtype", [
    ("float16", "float16"), ("float32", "float32"),
    ("bfloat16", "bfloat16"), ("float16", "float32"),
])
def test_rmsnorm_function_keeps_original_context_and_output_buffers(inference_pipeline, dtype, weight_dtype):
    p = inference_pipeline
    norm_class = p.load("norms_op").RmsNormACL
    assert "__call__" not in norm_class.__dict__
    assert not hasattr(p.load("norms_op"), "_rmsnorm_inference_program")
    norm = norm_class()
    x, weight = p.Tensor((2, 3, 128), dtype), p.Tensor((128,), weight_dtype)
    output = norm(x, weight, 1e-6)
    assert p.function_calls == [(x, weight, 1e-6)]
    assert len(p.empty_calls) == 2
    assert len(p.calls) == 1
    assert p.calls[0]["inputs"][0] is x and p.calls[0]["inputs"][1] is weight
    assert p.calls[0]["result_shapes"] == [(2, 3, 128), (2, 3, 1)]
    assert p.calls[0]["result_dtypes"] == [dtype, "float32"]
    assert output is p.calls[0]["outputs"][0]
    assert norm.rstd is p.calls[0]["outputs"][1]
    data = p.load("_attributes").attribute_data
    assert p.calls[0]["data"] == data("RmsNorm", {"eps": 1e-6})


def test_rmsnorm_legacy_attributes_retain_signed_zero(inference_pipeline):
    p = inference_pipeline
    norm = p.load("norms_op").RmsNormACL()
    for eps in (0.0, -0.0):
        norm(p.Tensor((2, 8)), p.Tensor((8,)), eps)
        actual = p.calls[-1]["data"]["acl_attr.field.0.value"]
        assert struct.pack("d", actual) == struct.pack("d", eps)


def test_rmsnorm_training_still_uses_function_and_saved_rstd(inference_pipeline, monkeypatch):
    p = inference_pipeline
    module = p.load("norms_op")
    monkeypatch.setattr(module, "soc_name", lambda: "Ascend910B")
    norm = module.RmsNormACL()
    x, weight, grad_output = p.Tensor((2, 3, 8)), p.Tensor((8,)), p.Tensor((2, 3, 8))
    monkeypatch.setattr(p.jt.flags, "no_grad", 0)
    result = norm(x, weight, 1e-6)
    assert p.function_calls == [(x, weight, 1e-6)]
    assert len(p.empty_calls) == 2
    assert result is p.calls[-1]["outputs"][0]
    saved_rstd = p.calls[-1]["outputs"][1]
    norm.grad(grad_output)
    assert p.calls[-1]["inputs"] == [grad_output, x, saved_rstd, weight]
    assert p.calls[-1]["result_shapes"] == [(2, 3, 8), (8,)]
    assert "RmsNormGradOpRunner" in p.calls[-1]["cuda_src"]


def test_310p_training_retains_vendor_aux_but_passes_device_statistics_to_backward(inference_pipeline, monkeypatch):
    p = inference_pipeline
    module = p.load("norms_op")
    monkeypatch.setattr(module, "soc_name", lambda: "Ascend310P3")
    monkeypatch.setattr(p.jt.flags, "no_grad", 0)
    monkeypatch.setattr(p.jt, "no_grad", nullcontext, raising=False)
    monkeypatch.setattr(p.jt, "flag_scope", lambda **kwargs: nullcontext(), raising=False)
    monkeypatch.setattr(p.Tensor, "float32", lambda x: p.Tensor(x.shape, "float32"), raising=False)
    monkeypatch.setattr(p.Tensor, "__mul__", lambda x, y: p.Tensor(x.shape, "float32"), raising=False)
    monkeypatch.setattr(p.Tensor, "mean", lambda x, dim, keepdims: p.Tensor(x.shape[:-1] + (1,), "float32"), raising=False)
    monkeypatch.setattr(p.Tensor, "__add__", lambda x, eps: p.Tensor(x.shape, "float32"), raising=False)
    statistics = p.Tensor((2, 3, 1), "float32")
    monkeypatch.setattr(p.jt, "rsqrt", lambda x: statistics, raising=False)
    x, weight, grad_output = p.Tensor((2, 3, 8)), p.Tensor((8,)), p.Tensor((2, 3, 8))
    norm = module.RmsNormACL()
    norm(x, weight, 1e-6)
    vendor = p.calls[-1]["outputs"][1]
    assert norm._vendor_rstd is vendor
    assert norm.rstd is statistics and norm.rstd is not vendor
    norm.grad(grad_output)
    assert p.calls[-1]["inputs"] == [grad_output, x, statistics, weight]


def test_concat_inference_passes_current_inputs_and_axis_to_native_once(inference_pipeline):
    p = inference_pipeline
    concat = p.load("concat_op").ConcatACL()
    cases = [
        ([p.Tensor((2, 3), "float16"), p.Tensor((2, 5), "float16")], -1),
        ([p.Tensor((2, 7), "float32"), p.Tensor((2, 8), "float32")], 1),
        ([p.Tensor((2, 4)), p.Tensor((3, 4))], 0),
        ([p.Tensor((2, 4)) for _ in range(3)], 1),
    ]
    for count, (inputs, dim) in enumerate(cases, 1):
        result = concat(inputs, dim)
        assert len(p.mapped_calls) == count
        native_inputs, native_dim, native_result = p.mapped_calls[-1]
        assert native_inputs is inputs and native_dim == dim
        assert result is native_result
    assert p.calls == p.empty_calls == []
    assert not hasattr(concat, "input")


def test_concat_training_still_encodes_current_split_sizes(inference_pipeline, monkeypatch):
    p = inference_pipeline
    concat = p.load("concat_op").ConcatACL()
    concat([p.Tensor((2, 3)), p.Tensor((2, 5))], 1)
    monkeypatch.setattr(p.jt.flags, "no_grad", 0)
    for left, right in ((3, 5), (7, 8)):
        concat([p.Tensor((2, left)), p.Tensor((2, right))], 1)
        call = p.calls[-1]
        assert call["data"]["multi_grad"] == 1
        assert "SplitWithSizeOpRunner" in call["cuda_grad_src"][0]
        expected = p.load("_attributes").attribute_program(
            "SplitWithSize", {"splitSize": [left, right], "dim": 1}, variable="op",
        ).data
        assert all(call["data"].get(key) == value for key, value in expected.items())
        assert call["result_shapes"] == [(2, left + right)]


def test_concat_inference_does_not_read_python_tensor_metadata(inference_pipeline):
    p = inference_pipeline
    class NativeTensor:
        def __getattr__(self, name):
            raise AssertionError("Python read tensor metadata: " + name)

    inputs = (NativeTensor(), NativeTensor())
    result = p.load("concat_op").ConcatACL()(inputs, -1)
    assert p.mapped_calls == [(inputs, -1, result)]
    assert p.calls == []


def test_concat_inference_retains_validation_errors_and_backend_failures(inference_pipeline, monkeypatch):
    p = inference_pipeline
    concat = p.load("concat_op").ConcatACL()
    error = RuntimeError("native concat construction failed")

    def fail(*args):
        raise error

    monkeypatch.setattr(p.jt.core.ops, "mapped_concat", fail)
    with pytest.raises(ValueError, match="at least one"):
        concat([], 0)
    with pytest.raises(ValueError, match="dim out of range"):
        concat([p.Tensor((2, 3))], 2)
    with pytest.raises(ValueError, match="same dtype"):
        concat([p.Tensor((2, 3), "float16"), p.Tensor((2, 3), "float32")], 0)
    with pytest.raises(ValueError, match="same shape"):
        concat([p.Tensor((2, 3)), p.Tensor((2, 4))], 0)
    with pytest.raises(RuntimeError) as caught:
        concat([p.Tensor((2, 3)), p.Tensor((2, 3))], 0)
    assert caught.value is error


def test_fused_infer_attention_kv_axis_attribute_and_validation(inference_pipeline):
    p = inference_pipeline
    fa_cls = p.load("flashattention_op").FusedInferAttentionACL
    attr_data = p.load("_attributes").attribute_data

    for bad in (2, -1, True, False, 0.9, -0.9, 1.9, "0", "1"):
        with pytest.raises(ValueError, match="kv_axis"):
            fa_cls(8, 2, 0.125, kv_axis=bad)

    q = p.Tensor((1, 8, 1, 128), "bfloat16")
    kv_5d = p.Tensor((2, 2, 128, 2, 128), "bfloat16")
    bt = p.Tensor((1, 2), "int32")

    fa_axis0 = fa_cls(8, 2, 0.125, layout="BNSD", block_size=128, kv_axis=0)
    fa_axis0(q, kv_5d, block_table=bt)
    expected0 = attr_data("FusedInferAttention", {
        "headNum": 8, "keyValueHeadNum": 2, "scale": 0.125, "sparseMode": 0,
        "innerPrecise": 0, "preToken": 2147483647, "nextToken": 2147483647,
        "inputLayout": "BNSD", "hasPse": False, "hasAttenMask": False,
        "blockSize": 128, "hasBlockTable": True, "kvAxis": 0,
    })
    assert p.calls[-1]["data"] == expected0

    import numpy as np
    # 1-block [1, 2, BS, Hkv, D] kv_axis=1 stays zero-copy 5D with kvAxis=1.
    kv_5d_1b = p.Tensor((1, 2, 128, 2, 128), "bfloat16")
    fa_axis1 = fa_cls(8, 2, 0.125, layout="BNSD", block_size=128, kv_axis=np.int64(1))
    fa_axis1(q, kv_5d_1b, block_table=bt)
    expected1 = attr_data("FusedInferAttention", {
        "headNum": 8, "keyValueHeadNum": 2, "scale": 0.125, "sparseMode": 0,
        "innerPrecise": 0, "preToken": 2147483647, "nextToken": 2147483647,
        "inputLayout": "BNSD", "hasPse": False, "hasAttenMask": False,
        "blockSize": 128, "hasBlockTable": True, "kvAxis": 1,
    })
    assert p.calls[-1]["data"] == expected1

    # Multi-block [NB=2, 2, BS, Hkv, D] kv_axis=1 unpacks to contiguous 4D (k, v)
    # because CANN FusedInferAttentionScore requires contiguous paged K/V tensors.
    class SliceableTensor(p.Tensor):
        def __getitem__(self, item):
            return SliceableTensor((self.shape[0], self.shape[2], self.shape[3], self.shape[4]), self.dtype)
        def contiguous(self):
            return SliceableTensor(self.shape, self.dtype)

    kv_5d_sliceable = SliceableTensor((2, 2, 128, 2, 128), "bfloat16")
    fa_axis1(q, kv_5d_sliceable, block_table=bt)
    assert len(p.calls[-1]["inputs"]) == 4  # q, k_4d, v_4d, bt
    assert p.calls[-1]["inputs"][1].shape == (2, 128, 2, 128)
    assert p.calls[-1]["inputs"][2].shape == (2, 128, 2, 128)

    ifa_cls = p.load("flashattention_op").PagedIncreFlashAttentionACL
    for bad in (2, -1, True, False, 0.9, -0.9, 1.9, "0", "1"):
        with pytest.raises(ValueError, match="kv_axis"):
            ifa_cls(8, 2, 128, 0.125, [128], kv_axis=bad)

    ifa_axis0 = ifa_cls(8, 2, 128, 0.125, [128], layout="BNSD", kv_axis=0)
    ifa_axis0.execute(q, kv_5d, bt)
    expected_ifa0 = attr_data("IncreFlashAttention", {
        "scale": 0.125, "headNum": 8, "keyValueHeadNum": 2,
        "inputLayout": "BNSD", "innerPrecise": 0, "blockSize": 128,
        "hasBlockTable": True, "kvAxis": 0, "actualSeqLengths": [128],
    })
    assert p.calls[-1]["data"] == expected_ifa0

    ifa_axis1 = ifa_cls(8, 2, 128, 0.125, [128], layout="BNSD", kv_axis=1)
    ifa_axis1.execute(q, kv_5d, bt)
    expected_ifa1 = attr_data("IncreFlashAttention", {
        "scale": 0.125, "headNum": 8, "keyValueHeadNum": 2,
        "inputLayout": "BNSD", "innerPrecise": 0, "blockSize": 128,
        "hasBlockTable": True, "kvAxis": 1, "actualSeqLengths": [128],
    })
    assert p.calls[-1]["data"] == expected_ifa1

    # Verify native IncreFlashAttentionOpRunner forwards attr->kvAxis (not hardcoded 1)
    # and kv_cache.py passes kv_axis=1 for its [NB, 2, BS, Hkv, D] layout.
    from pathlib import Path
    root = Path(__file__).resolve().parents[4]
    native_src = (root / "backends" / "acl" / "kernels" / "native" / "flashattention_op_acl.cc").read_text()
    incr_block = native_src.split("void IncreFlashAttentionOpRunner::executeOp")[1].split("blockTable = inputTensors")[0]
    assert "attr->blockSize, attr->kvAxis," in incr_block
    kv_src = (root / "backends" / "acl" / "kernels" / "kv_cache.py").read_text()
    assert "kv_axis=1" in kv_src


def test_fp8_e4m3fn_lut_decodes_nan_encodings(monkeypatch):
    import importlib.util
    from pathlib import Path
    import numpy as np

    src = Path(__file__).resolve().parents[4] / "backends" / "acl" / "inference.py"
    fake_jt = SimpleNamespace(
        flags=SimpleNamespace(),
        Module=object,
        core=SimpleNamespace(Var=type("Var", (), {"dtype": property(lambda self: None)})),
        nn=SimpleNamespace(Module=object, Linear=object),
    )
    monkeypatch.setitem(sys.modules, "jittor", fake_jt)
    spec = importlib.util.spec_from_file_location("_acl_inference_lut_check", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lut = mod._build_fp8_e4m3fn_lut()
    assert np.isnan(lut[0x7F]) and np.isnan(lut[0xFF])
    assert lut[0x00] == 0.0 and lut[0x80] == 0.0
    assert lut[0x38] == 1.0 and lut[0x7E] == 448.0 and lut[0xFE] == -448.0
