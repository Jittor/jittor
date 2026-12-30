"""Packed ACL attention keeps independent query and key segment endpoints."""
import numpy as np
import pytest
import torch
import jittor as jt


def _reference(q, k, v, dout, qends, kends, scale):
    out, dq, dk, dv = (np.empty_like(x) for x in (q, q, k, v))
    qs = ks = 0
    for qe, ke in zip(qends, kends):
        query, key, value, grad = [x.swapaxes(0, 1) for x in
                                   (q[qs:qe], k[ks:ke], v[ks:ke], dout[qs:qe])]
        logits = (query @ key.swapaxes(-1, -2)) * scale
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


@pytest.mark.skipif(not getattr(jt.compiler, "has_acl", False) or not jt.flags.use_cuda,
                    reason="requires a selected ACL device")
def test_packed_q_and_kv_endpoints_reach_both_native_operations():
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
    actual = (result, *torch.autograd.grad(result, arrays, grad_outputs=grad))
    expected = _reference(*(data.astype(np.float64) for data in raw), qends, kends, scale)
    for tensor, reference in zip(actual, expected):
        assert tensor.device == arrays[0].device
        assert tensor.dtype == torch.float16
        np.testing.assert_allclose(tensor.detach().float().cpu().numpy(), reference, rtol=3e-3, atol=1e-3)
