import torch

from flash_attn import flash_attn_varlen_func
from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input


def test_index_first_axis_preserves_layout_and_gradient():
    tokens = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3).requires_grad_(True)
    ids = torch.tensor([3, 1], dtype=torch.long, device=tokens.device)
    result = index_first_axis(tokens, ids)
    assert result.device == tokens.device and result.dtype == tokens.dtype
    assert tuple(result.shape) == (2, 2, 3)
    torch.testing.assert_close(result, torch.stack([tokens[3], tokens[1]]))
    result.sum().backward()
    mask = torch.tensor([0., 1., 0., 1.], device=tokens.device).reshape(4, 1, 1)
    torch.testing.assert_close(tokens.grad, mask.expand(4, 2, 3))


def test_index_first_axis_empty_selection():
    tokens = torch.ones(4, 3)
    ids = torch.empty(0, dtype=torch.long, device=tokens.device)
    assert tuple(index_first_axis(tokens, ids).shape) == (0, 3)


def test_index_first_axis_accumulates_repeated_rows():
    tokens = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], requires_grad=True)
    ids = torch.tensor([1, 0, 1], dtype=torch.long, device=tokens.device)
    selected = index_first_axis(tokens, ids)
    weights = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device=tokens.device)
    (selected * weights).sum().backward()
    assert tokens.grad.tolist() == [[3., 4.], [6., 8.], [0., 0.]]


def test_flash_attn_padding_round_trip():
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    mask = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 1]], dtype=torch.int32)

    packed, indices, cu_seqlens, max_seqlen, used = unpad_input(hidden, mask)
    restored = pad_input(packed, indices, batch=2, seqlen=4)

    expected = hidden * mask.unsqueeze(-1)
    assert max_seqlen == 3
    assert used.tolist() == [2, 3]
    assert cu_seqlens.tolist() == [0, 2, 5]
    torch.testing.assert_close(restored, expected)


def test_flash_attn_varlen_gqa_expands_kv_heads():
    q = torch.randn(4, 4, 8, requires_grad=True)
    k = torch.randn(4, 2, 8, requires_grad=True)
    v = torch.randn(4, 2, 8, requires_grad=True)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)

    result = flash_attn_varlen_func(q, k, v, cu, cu, 2, 2, causal=True)
    expected = []
    for start in (0, 2):
        q_part = q[start:start + 2].permute(1, 0, 2).unsqueeze(0)
        k_part = k[start:start + 2].repeat_interleave(2, dim=1).permute(1, 0, 2).unsqueeze(0)
        v_part = v[start:start + 2].repeat_interleave(2, dim=1).permute(1, 0, 2).unsqueeze(0)
        expected.append(torch.nn.functional.scaled_dot_product_attention(q_part, k_part, v_part, is_causal=True)
                        .squeeze(0).permute(1, 0, 2))
    torch.testing.assert_close(result, torch.cat(expected, dim=0))
    result.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
