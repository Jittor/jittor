"""Packed ACL attention keeps independent query and key segment endpoints."""
import numpy as np
import pytest
import torch
import jittor as jt

from jittor._runtime.fallback import forbid_backend_fallbacks


def _reference(q, k, v, dout, qends, kends, scale, causal=False):
    out, dq, dk, dv = (np.empty_like(x) for x in (q, q, k, v))
    qs = ks = 0
    for qe, ke in zip(qends, kends):
        query, key, value, grad = [x.swapaxes(0, 1) for x in
                                   (q[qs:qe], k[ks:ke], v[ks:ke], dout[qs:qe])]
        logits = (query @ key.swapaxes(-1, -2)) * scale
        if causal:
            blocked = np.triu(np.ones(logits.shape[-2:], dtype=bool), k=1)
            logits = np.where(blocked, -np.inf, logits)
        weights = np.exp(logits - logits.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        out[qs:qe] = (weights @ value).swapaxes(0, 1)
        dw = grad @ value.swapaxes(-1, -2)
        ds = weights * (dw - (weights * dw).sum(-1, keepdims=True)) * scale
        dq[qs:qe] = (ds @ key).swapaxes(0, 1)
        dk[ks:ke] = (ds.swapaxes(-1, -2) @ query).swapaxes(0, 1)
        dv[ks:ke] = (weights.swapaxes(-1, -2) @ grad).swapaxes(0, 1)
        qs, ks = qe, ke
    return out, dq, dk, dv


def test_packed_endpoint_validation():
    from jittor.compat.torch.installers.npu import _packed_sequence_ends
    assert _packed_sequence_ends([np.int64(3), 7], 7) == (3, 7)
    for ends in ([], [0, 7], [3, 3, 7], [5, 3, 7], [3, 6], [-1, 7]):
        with pytest.raises(ValueError):
            _packed_sequence_ends(ends, 7)
    with pytest.raises(TypeError):
        _packed_sequence_ends([1.5, 7], 7)


@pytest.fixture
def acl_attention():
    if not getattr(jt.compiler, "has_acl", False) or not jt.flags.use_cuda:
        pytest.skip("requires a selected ACL device")
    with forbid_backend_fallbacks():
        yield


def test_packed_q_and_kv_endpoints_reach_both_native_operations(acl_attention):
    import torch_npu

    rng = np.random.default_rng(73)
    qends, kends, scale = (3, 7), (4, 9), 0.125
    raw = [rng.normal(0, 0.4, (length, 2, 64)).astype(np.float16) for length in (7, 9, 9, 7)]
    arrays = [torch.tensor(data, device="npu", requires_grad=True) for data in raw[:3]]
    grad = torch.tensor(raw[3], device="npu")
    for qs, ks in ((None, kends), (qends, None), ((7,), kends), (qends, (4, 8))):
        with pytest.raises(ValueError):
            torch_npu.npu_fusion_attention(*arrays, 2, "TND", actual_seq_qlen=qs, actual_seq_kvlen=ks)
    result, maximum, denominator, *_ = torch_npu.npu_fusion_attention(
        *arrays, 2, "TND", scale=scale, actual_seq_qlen=qends, actual_seq_kvlen=kends)
    assert maximum.shape == denominator.shape == (7, 2, 8)
    assert result.requires_grad and not maximum.requires_grad and not denominator.requires_grad
    actual = (result, *torch.autograd.grad(result, arrays, grad_outputs=grad))
    expected = _reference(*(data.astype(np.float64) for data in raw), qends, kends, scale)
    for tensor, reference in zip(actual, expected):
        assert tensor.device == arrays[0].device
        assert tensor.dtype == torch.float16
        np.testing.assert_allclose(tensor.detach().float().cpu().numpy(), reference, rtol=3e-3, atol=1e-3)


@pytest.mark.parametrize("layout,dtype,causal", [
    ("TND", torch.bfloat16, True), ("BSND", torch.float16, False),
])
def test_grouped_query_attention_strided_backward(acl_attention, layout, dtype, causal):
    import torch_npu

    # Binary fractions give both BF16 and FP16 the same exact input values.
    rng = np.random.default_rng(901)
    ends = (7, 12) if layout == "TND" else (6, 12)
    batch = (12,) if layout == "TND" else (2, 6)
    raw = [rng.integers(-32, 33, batch + (heads, 64)).astype(np.float32) / 64
           for heads in (4, 2, 2, 4)]
    inputs = [torch.tensor(x, device="npu", dtype=dtype, requires_grad=True) for x in raw[:3]]
    transposed = np.ascontiguousarray(raw[3].swapaxes(-1, -2))
    dout = torch.tensor(transposed, device="npu", dtype=dtype).transpose(-1, -2)
    assert not dout.is_contiguous()
    options = {}
    if layout == "TND":
        options.update(actual_seq_qlen=ends, actual_seq_kvlen=ends)
    if causal:
        blocked = np.triu(np.ones((2048, 2048), dtype=bool), k=1)
        options.update(sparse_mode=2, atten_mask=torch.tensor(blocked, device="npu"))
    result, maximum, denominator, *_ = torch_npu.npu_fusion_attention(
        *inputs, 4, layout, scale=0.125, **options)
    stats_shape = (12, 4, 8) if layout == "TND" else (2, 4, 6, 8)
    assert result.requires_grad
    for stat in (maximum, denominator):
        assert tuple(stat.shape) == stats_shape and stat.device == result.device
        assert stat.dtype == torch.float32 and not stat.requires_grad
    actual = (result, *torch.autograd.grad(result, inputs, grad_outputs=dout))

    # Each pair of query heads uses one KV head. Sum their gradients back
    # into that shared head after the independent dense reference.
    q, k, v, dy = (x.astype(np.float64).reshape(12, -1, 64) for x in raw)
    out, dq, dk, dv = _reference(q, k.repeat(2, axis=1), v.repeat(2, axis=1),
                                 dy, ends, ends, 0.125, causal=causal)
    expected = (out, dq, *(x.reshape(12, 2, 2, 64).sum(axis=2) for x in (dk, dv)))
    rtol, atol = (2e-2, 5e-3) if dtype == torch.bfloat16 else (3e-3, 1e-3)
    for tensor, ref, source in zip(actual, expected, (raw[0], *raw[:3])):
        assert tensor.device == inputs[0].device and tensor.dtype == dtype
        np.testing.assert_allclose(tensor.detach().float().cpu().numpy(), ref.reshape(source.shape),
                                   rtol=rtol, atol=atol)
