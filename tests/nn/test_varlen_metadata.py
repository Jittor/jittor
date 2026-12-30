"""Packed metadata validation runs on the host before any attention kernel."""
import pytest

import jittor as jt
from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as cudnn


def _ints(values):
    return jt.array(values, dtype="int32").stop_grad()


@pytest.mark.parametrize("heads,kv_heads,width", [(0, 1, 8), (2, 0, 8), (2, 1, 0)])
def test_zero_head_geometry_fails_before_scale_or_ragged_offset_math(heads, kv_heads, width):
    q = jt.zeros((4, heads, width))
    k = jt.zeros((4, kv_heads, width))
    with pytest.raises(ValueError, match="head"):
        jt.nn.varlen_scaled_dot_product_attention(
            q, k, k, seq_lens_q=_ints([1, 2]), max_seqlen_q=2,
        )


@pytest.mark.parametrize("axis", ["query", "kv"])
@pytest.mark.parametrize("lengths,bounds,error", [
    ([1, 2], [-1, 2, 4], "non-negative"),
    ([-1, 2], [0, 2, 4], "exceeds"),
    ([1, 3], [0, 2, 4], "exceeds"),
    ([1, 0], [0, 2, 1], "out of bounds"),
    ([1, 2], [0, 2, 5], "out of bounds"),
    ([1, 2], [0, 1.5, 4], "align"),
    ([1, 2], [0, 3, 4], "overflows segment"),
])
def test_public_and_direct_ragged_metadata_reject_the_same_segment(axis, lengths, bounds, error):
    q, k = jt.zeros((4, 2, 8)), jt.zeros((4, 1, 8))

    def metadata(name, stride):
        lens, edges = (lengths, bounds) if axis == name else ([1, 2], [0, 2, 4])
        return _ints(lens), _ints([int(x * stride) for x in edges])

    sq, rq = metadata("query", 16)
    sk, rk = metadata("kv", 8)
    with pytest.raises(ValueError, match=error) as public:
        jt.nn.varlen_scaled_dot_product_attention(
            q, k, k, seq_lens_q=sq, seq_lens_kv=sk, ragged_q=rq, ragged_kv=rk,
            max_seqlen_q=2, max_seqlen_kv=2,
        )
    with pytest.raises(ValueError, match=error) as direct:
        cudnn._check_varlen_metadata_values_now(
            sq, sk, rq, rk, 2, 2, 2, 4, 4, 2, 1, 8, use_cache=False,
        )
    assert axis in str(public.value)
    assert str(public.value) == str(direct.value)


def test_native_metadata_accepts_aligned_padding_and_empty_segments():
    lengths = _ints([0, 1, 2])
    cudnn._check_varlen_metadata_values_now(
        lengths, lengths, _ints([0, 0, 32, 64]), _ints([0, 8, 16, 32]),
        3, 2, 2, 4, 4, 2, 1, 8, use_cache=False,
    )
