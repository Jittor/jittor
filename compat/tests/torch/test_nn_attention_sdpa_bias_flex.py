"""Regression tests for torch.nn.attention: SDPBackend/sdpa_kernel, bias, and flex_attention."""

import enum
import importlib
import math
import operator
import pickle
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import (
    SDPBackend,
    SDPAParams,
    WARN_FOR_UNFUSED_KERNELS,
    can_use_efficient_attention,
    can_use_flash_attention,
    sdpa_kernel,
)
import torch.nn.attention.bias as attn_bias
from torch.nn.attention.bias import (
    CausalBias,
    CausalVariant,
    causal_lower_right,
    causal_upper_left,
)
import torch.nn.attention.flex_attention as flex_mod
from torch.nn.attention.flex_attention import (
    AuxOutput,
    AuxRequest,
    BlockMask,
    FlexKernelOptions,
    and_masks,
    create_block_mask,
    create_mask,
    flex_attention,
    noop_mask,
    or_masks,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _sdp_flags():
    c = torch.backends.cuda
    return (
        bool(c.flash_sdp_enabled()),
        bool(c.mem_efficient_sdp_enabled()),
        bool(c.math_sdp_enabled()),
        bool(c.cudnn_sdp_enabled()),
    )


def test_sdp_backend_pybind_contract():
    assert type(SDPBackend).__name__ == "pybind11_type"
    assert SDPBackend.__module__ == "torch.nn.attention"
    assert SDPBackend.__name__ == "SDPBackend"
    assert not issubclass(SDPBackend, enum.Enum)
    assert not isinstance(SDPBackend.MATH, enum.Enum)
    assert isinstance(SDPBackend.MATH, SDPBackend)
    assert torch._C._SDPBackend is SDPBackend
    assert torch.backends.cuda.SDPBackend is SDPBackend

    with pytest.raises(TypeError, match="not iterable"):
        list(SDPBackend)

    expected = [
        ("ERROR", -1),
        ("MATH", 0),
        ("FLASH_ATTENTION", 1),
        ("EFFICIENT_ATTENTION", 2),
        ("CUDNN_ATTENTION", 3),
        ("OVERRIDEABLE", 4),
    ]
    for name, val in expected:
        member = getattr(SDPBackend, name)
        assert member.name == name
        assert member.value == val
        assert int(member) == val
        assert operator.index(member) == val
        assert str(member) == f"SDPBackend.{name}"
        assert repr(member) == f"<SDPBackend.{name}: {val}>"
        assert SDPBackend(val) is member
        assert SDPBackend(member) is member
        assert pickle.loads(pickle.dumps(member)) is member
        assert (member == val) is False
        assert (val == member) is False
        assert (member != val) is True

    with pytest.raises(ValueError):
        SDPBackend(99)
    with pytest.raises(TypeError):
        SDPBackend("math")


def test_sdpa_kernel_validation_yield_and_priority():
    assert _sdp_flags() == (True, True, True, True)

    for bad in ((), (SDPBackend.MATH,), "math", None, 0, object(), {SDPBackend.MATH}):
        with pytest.raises(
            AssertionError,
            match=f"Backend must be an instance of SDPBackend or a list of SDPBackend instances, got {type(bad).__name__}",
        ):
            with sdpa_kernel(bad):
                pass
    assert _sdp_flags() == (True, True, True, True)

    with sdpa_kernel(SDPBackend.MATH) as entered:
        assert entered == {}
        assert isinstance(entered, dict)
        assert _sdp_flags() == (False, False, True, False)
    assert _sdp_flags() == (True, True, True, True)

    for non_matching in ([], [0], ["math"]):
        with sdpa_kernel(non_matching) as entered:
            assert entered == {}
            assert _sdp_flags() == (False, False, False, False)
        assert _sdp_flags() == (True, True, True, True)

    with sdpa_kernel([SDPBackend.MATH, 0]) as entered:
        assert entered == {}
        assert _sdp_flags() == (False, False, True, False)
    assert _sdp_flags() == (True, True, True, True)

    assert list(torch._C._get_sdp_priority_order()) == [1, 2, 0, 3, 4]
    with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION], set_priority=True):
        assert _sdp_flags() == (True, False, True, False)
        assert list(torch._C._get_sdp_priority_order()) == [0, 1, 2, 3, 4]
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH], set_priority=True):
            assert _sdp_flags() == (False, False, True, True)
            assert list(torch._C._get_sdp_priority_order()) == [3, 0, 1, 2, 4]
        assert _sdp_flags() == (True, False, True, False)
        assert list(torch._C._get_sdp_priority_order()) == [0, 1, 2, 3, 4]
    assert _sdp_flags() == (True, True, True, True)
    assert list(torch._C._get_sdp_priority_order()) == [1, 2, 0, 3, 4]

    with pytest.raises(ZeroDivisionError):
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH], set_priority=True):
            assert list(torch._C._get_sdp_priority_order()) == [3, 0, 1, 2, 4]
            _ = 1 / 0
    assert _sdp_flags() == (True, True, True, True)
    assert list(torch._C._get_sdp_priority_order()) == [1, 2, 0, 3, 4]


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_kernel_priority_execution(device):
    q = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float32)
    k = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float32)
    v = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float32)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION], set_priority=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_attention_package_and_bias_surface():
    import jittor.nn.attention as native_attn

    mod = importlib.import_module("torch.nn.attention.bias")
    assert mod is torch.nn.attention.bias
    assert mod is attn_bias
    assert not hasattr(native_attn, "bias")
    assert hasattr(torch.nn.attention, "__path__")
    assert WARN_FOR_UNFUSED_KERNELS is False
    assert mod.__all__ == ["causal_upper_left", "causal_lower_right", "CausalVariant", "CausalBias"]
    assert type(SDPAParams).__name__ == "pybind11_type"
    assert mod.SDPAParams is SDPAParams
    assert mod.can_use_flash_attention is can_use_flash_attention
    assert mod.can_use_efficient_attention is can_use_efficient_attention
    assert isinstance(mod.is_flash_attention_available(), bool)

    q_cpu = torch.randn(1, 2, 8, 16)
    p_cpu = SDPAParams(q_cpu, q_cpu, q_cpu, None, 0.0, False, False)
    assert can_use_flash_attention(p_cpu) is False
    assert can_use_efficient_attention(p_cpu) is False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert can_use_flash_attention(p_cpu, debug=True) is False
        assert can_use_efficient_attention(p_cpu, debug=True) is False
        assert len(caught) >= 2

    if torch.cuda.is_available():
        q_fp16 = torch.randn(1, 2, 8, 16, device="cuda", dtype=torch.float16)
        p_fp16 = SDPAParams(q_fp16, q_fp16, q_fp16, None, 0.0, True, False)
        assert can_use_flash_attention(p_fp16) is True
        assert can_use_efficient_attention(p_fp16) is True

        q_fp32 = torch.randn(1, 2, 8, 16, device="cuda", dtype=torch.float32)
        p_fp32 = SDPAParams(q_fp32, q_fp32, q_fp32, None, 0.0, True, False)
        assert can_use_flash_attention(p_fp32) is False
        assert can_use_efficient_attention(p_fp32) is True


def test_causal_bias_construction_and_validation():
    assert [(m.name, int(m)) for m in CausalVariant] == [("UPPER_LEFT", 1), ("LOWER_RIGHT", 2)]

    ul = causal_upper_left(3, 4)
    assert isinstance(ul, CausalBias)
    assert isinstance(ul, torch.Tensor)
    assert tuple(ul.shape) == (1, 3, 4)
    assert ul.variant == CausalVariant.UPPER_LEFT
    assert (ul.seq_len_q, ul.seq_len_kv) == (3, 4)
    assert ul._materialize().tolist() == [
        [True, False, False, False],
        [True, True, False, False],
        [True, True, True, False],
    ]
    assert repr(ul) == repr(ul._materialize())

    lr = causal_lower_right(3, 4)
    assert isinstance(lr, CausalBias)
    assert isinstance(lr, torch.Tensor)
    assert tuple(lr.shape) == (2, 3, 4)
    assert lr.variant == CausalVariant.LOWER_RIGHT
    assert lr._materialize().tolist() == [
        [True, True, False, False],
        [True, True, True, False],
        [True, True, True, True],
    ]
    assert repr(lr) == repr(lr._materialize())

    for bad_args in ((3,), (2, 3, 4), ()):
        with pytest.raises(AssertionError, match="causal_upper_left only supports 2D tensors"):
            causal_upper_left(*bad_args)
        with pytest.raises(AssertionError, match="causal_lower_right only supports 2D tensors"):
            causal_lower_right(*bad_args)

    with pytest.raises(AssertionError, match="variant must be a CausalVariant, got int"):
        CausalBias(1, 2, 2)

    with pytest.warns(UserWarning, match="Lower right causal bias will produce NaNs"):
        _ = causal_lower_right(5, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_causal_bias_sdpa_parity_and_gradients(device):
    q = torch.randn(2, 4, 6, 16, device=device, dtype=torch.float32, requires_grad=True)
    k = torch.randn(2, 2, 10, 16, device=device, dtype=torch.float32, requires_grad=True)
    v = torch.randn(2, 2, 10, 16, device=device, dtype=torch.float32, requires_grad=True)

    with pytest.raises(ValueError, match="CausalBias should not be used with causal=True"):
        F.scaled_dot_product_attention(q, k, v, attn_mask=causal_upper_left(6, 10), is_causal=True, enable_gqa=True)

    for variant_fn, diag in ((causal_upper_left, 0), (causal_lower_right, 10 - 6)):
        q1 = q.detach().clone().requires_grad_(True)
        k1 = k.detach().clone().requires_grad_(True)
        v1 = v.detach().clone().requires_grad_(True)
        out = F.scaled_dot_product_attention(q1, k1, v1, attn_mask=variant_fn(6, 10), enable_gqa=True)

        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        v2 = v.detach().clone().requires_grad_(True)
        mask = torch.tril(torch.ones(6, 10, device=device, dtype=torch.bool), diagonal=diag)
        ref = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=mask, enable_gqa=True)

        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
        grad_o = torch.randn_like(out)
        (out * grad_o).sum().backward()
        (ref * grad_o).sum().backward()
        assert torch.allclose(q1.grad, q2.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(k1.grad, k2.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(v1.grad, v2.grad, atol=1e-5, rtol=1e-5)

    # Square lower-right == square upper-left
    qs = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float32)
    ks = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float32)
    vs = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float32)
    out_ul = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=causal_upper_left(8, 8))
    out_lr = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=causal_lower_right(8, 8))
    ref_sq = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
    assert torch.allclose(out_ul, ref_sq, atol=1e-5)
    assert torch.allclose(out_lr, ref_sq, atol=1e-5)


def test_flex_attention_surface_and_mask_combinators():
    assert flex_mod.__all__ == [
        "BlockMask",
        "flex_attention",
        "AuxOutput",
        "AuxRequest",
        "FlexKernelOptions",
        "create_block_mask",
        "create_mask",
        "or_masks",
        "and_masks",
        "noop_mask",
    ]
    assert flex_mod._DEFAULT_SPARSE_BLOCK_SIZE == 128
    assert type(flex_mod.flex_attention_hop).__name__ == "FlexAttentionHOP"
    assert hasattr(flex_mod, "GetAttrKey")
    assert hasattr(flex_mod, "setup_compilation_env")
    opts: FlexKernelOptions = {"BLOCK_M": 64, "PRESCALE_QK": False}
    assert opts["BLOCK_M"] == 64

    req = AuxRequest(lse=True)
    assert isinstance(req, tuple)
    assert req.lse is True and req.max_scores is False
    aux = AuxOutput(lse=None, max_scores=None)
    assert isinstance(aux, tuple)

    with pytest.raises(RuntimeError, match="All inputs should be callable mask_mods"):
        and_masks(1)
    with pytest.raises(RuntimeError, match="All inputs should be callable mask_mods"):
        or_masks("bad")
    with pytest.raises(TypeError):
        BlockMask()

    def causal(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    def window(b, h, q_idx, kv_idx):
        return (q_idx - kv_idx) <= 2

    comb_and = and_masks(causal, window)
    comb_or = or_masks(causal, window)
    m_and = create_mask(comb_and, 1, 1, 6, 6, device="cpu")
    m_or = create_mask(comb_or, 1, 1, 6, 6, device="cpu")
    q_i = torch.arange(6).unsqueeze(1)
    kv_i = torch.arange(6).unsqueeze(0)
    assert torch.equal(m_and[0, 0], (q_i >= kv_i) & ((q_i - kv_i) <= 2))
    assert torch.equal(m_or[0, 0], (q_i >= kv_i) | ((q_i - kv_i) <= 2))

    def score_causal(score, b, h, q_idx, kv_idx):
        return torch.where(q_idx >= kv_idx, score, float("-inf"))

    m_score = create_mask(score_causal, None, None, 5, 5, device="cpu")
    assert tuple(m_score.shape) == (1, 1, 5, 5)
    assert torch.equal(m_score[0, 0], torch.tril(torch.ones(5, 5, dtype=torch.bool)))

    with pytest.raises(AssertionError, match="create-block_mask requires a mask_mod function"):
        create_block_mask(score_causal, 1, 1, 8, 8, device="cpu", BLOCK_SIZE=4)


@pytest.mark.parametrize("device", DEVICES)
def test_block_mask_operations_and_device_transfer(device):
    def causal(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    bm = create_block_mask(causal, 2, 3, 10, 14, device=device, BLOCK_SIZE=(4, 4))
    assert isinstance(bm, BlockMask)
    assert bm.shape == (2, 3, 10, 14)
    assert bm.numel() == 2 * 3 * 10 * 14
    assert len(bm.as_tuple(flatten=True)) == 13
    assert len(bm.as_tuple(flatten=False)) == 11
    dense = bm.to_dense()
    assert tuple(dense.shape) == (2, 3, 3, 4)
    # For 10x14 causal with 4x4 blocks: row0 -> [1,0,0,0], row1 -> [1,1,0,0], row2 -> [1,1,1,0]
    assert dense[0, 0].tolist() == [
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
    ]
    assert "BlockMask(" in repr(bm)
    assert "BlockMask(" in str(bm)
    assert len(bm.to_string()) > 0

    cropped = bm._adjust(8, 8)
    assert cropped.shape == (2, 3, 8, 8)
    assert cropped.to_dense()[0, 0].tolist() == [[1, 0], [1, 1]]

    sliced = bm[0, 1]
    assert tuple(sliced.kv_num_blocks.shape) == (1, 1, 3)
    q = torch.randn(1, 1, 10, 16, device=device)
    with pytest.raises(RuntimeError, match="Cannot use mask_mod from a sliced BlockMask"):
        flex_attention(q, q[:, :, :14] if q.shape[2] >= 14 else torch.randn(1, 1, 14, 16, device=device),
                       torch.randn(1, 1, 14, 16, device=device), block_mask=sliced)

    leaves, spec = torch.utils._pytree.tree_flatten(bm)
    rebuilt = torch.utils._pytree.tree_unflatten(leaves, spec)
    assert isinstance(rebuilt, BlockMask)
    assert rebuilt.shape == bm.shape
    assert torch.equal(rebuilt.to_dense(), bm.to_dense())

    if torch.cuda.is_available():
        other = "cpu" if device == "cuda" else "cuda"
        moved = bm.to(other)
        assert moved.kv_num_blocks.device.type == other
        assert moved.to_dense().cpu().tolist() == dense.cpu().tolist()


@pytest.mark.parametrize("device", DEVICES)
def test_flex_attention_parity_gqa_score_mod_and_aux(device):
    B, Hq, Hkv, L, S, E, Ev = 2, 4, 2, 12, 16, 16, 24
    q = torch.randn(B, Hq, L, E, device=device, dtype=torch.float32)
    k = torch.randn(B, Hkv, S, E, device=device, dtype=torch.float32)
    v = torch.randn(B, Hkv, S, Ev, device=device, dtype=torch.float32)

    # 1) Unmasked + GQA parity with SDPA
    out = flex_attention(q, k, v, enable_gqa=True)
    ref = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # 2) Causal + sliding window block_mask + ALiBi score_mod + AuxRequest(lse=True)
    slopes = torch.tensor([0.1, 0.2, 0.3, 0.4], device=device, dtype=torch.float32)

    def window_causal(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & ((q_idx - kv_idx) <= 5)

    def alibi_mod(score, b, h, q_idx, kv_idx):
        return score + slopes[h] * (kv_idx - q_idx).to(score.dtype)

    bm = create_block_mask(window_causal, B, Hq, L, S, device=device, BLOCK_SIZE=4)
    want_max = device == "cuda"
    out_fa, aux = flex_attention(
        q,
        k,
        v,
        score_mod=alibi_mod,
        block_mask=bm,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True, max_scores=want_max),
    )

    k_rep = torch.repeat_interleave(k, Hq // Hkv, dim=1)
    v_rep = torch.repeat_interleave(v, Hq // Hkv, dim=1)
    scores = (q @ k_rep.transpose(-2, -1)) / math.sqrt(E)
    q_idx = torch.arange(L, device=device).reshape(1, 1, L, 1)
    kv_idx = torch.arange(S, device=device).reshape(1, 1, 1, S)
    bias = slopes.reshape(1, Hq, 1, 1) * (kv_idx - q_idx).to(torch.float32)
    mask = (q_idx >= kv_idx) & ((q_idx - kv_idx) <= 5)
    masked_scores = torch.where(mask, scores + bias, torch.tensor(-float("inf"), device=device))
    ref_lse = masked_scores.logsumexp(dim=-1)
    ref_max = masked_scores.max(dim=-1)[0]
    ref_out = torch.softmax(masked_scores, dim=-1) @ v_rep

    assert torch.allclose(out_fa, ref_out, atol=1e-5, rtol=1e-5)
    assert torch.allclose(aux.lse, ref_lse, atol=1e-5, rtol=1e-5)
    if want_max:
        assert torch.allclose(aux.max_scores, ref_max, atol=1e-5, rtol=1e-5)
    else:
        assert aux.max_scores is None
        with pytest.raises(NotImplementedError, match="Returning max scores is not supported on CPU"):
            flex_attention(q, k, v, enable_gqa=True, return_aux=AuxRequest(max_scores=True))

    # 3) Conflict check: return_lse + return_aux
    with pytest.raises(ValueError, match="Cannot specify both return_lse and return_aux"):
        flex_attention(q, k, v, enable_gqa=True, return_lse=True, return_aux=AuxRequest(lse=True))

    # 4) All-masked row produces 0.0 output and -inf lse without NaNs
    def mask_skip_row0(b, h, qi, kvi):
        return qi > 0

    bm_skip = create_block_mask(mask_skip_row0, B, Hq, L, S, device=device, BLOCK_SIZE=4)
    out_skip, aux_skip = flex_attention(
        q, k, v, block_mask=bm_skip, enable_gqa=True, return_aux=AuxRequest(lse=True)
    )
    assert not torch.isnan(out_skip).any()
    assert torch.all(out_skip[:, :, 0, :] == 0)
    assert torch.all(torch.isneginf(aux_skip.lse[:, :, 0]))


def test_flex_attention_backward_cpu_vs_cuda():
    q_cpu = torch.randn(1, 2, 8, 16, requires_grad=True)
    k_cpu = torch.randn(1, 2, 8, 16, requires_grad=True)
    v_cpu = torch.randn(1, 2, 8, 16, requires_grad=True)
    with pytest.raises(NotImplementedError, match="FlexAttention does not support backward on CPU"):
        flex_attention(q_cpu, k_cpu, v_cpu)

    if torch.cuda.is_available():
        q = torch.randn(2, 4, 8, 16, device="cuda", dtype=torch.float32, requires_grad=True)
        k = torch.randn(2, 2, 8, 16, device="cuda", dtype=torch.float32, requires_grad=True)
        v = torch.randn(2, 2, 8, 16, device="cuda", dtype=torch.float32, requires_grad=True)
        bias_head = torch.tensor([0.1, -0.2, 0.3, -0.1], device="cuda", dtype=torch.float32, requires_grad=True)

        def causal(b, h, qi, kvi):
            return qi >= kvi

        def head_bias_mod(score, b, h, qi, kvi):
            return score + bias_head[h] * (qi - kvi).to(score.dtype)

        bm = create_block_mask(causal, 2, 4, 8, 8, device="cuda", BLOCK_SIZE=4)
        out = flex_attention(q, k, v, score_mod=head_bias_mod, block_mask=bm, enable_gqa=True)

        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        v2 = v.detach().clone().requires_grad_(True)
        b2 = bias_head.detach().clone().requires_grad_(True)
        k_rep = torch.repeat_interleave(k2, 2, dim=1)
        v_rep = torch.repeat_interleave(v2, 2, dim=1)
        qi = torch.arange(8, device="cuda").reshape(1, 1, 8, 1)
        kvi = torch.arange(8, device="cuda").reshape(1, 1, 1, 8)
        sc = (q2 @ k_rep.transpose(-2, -1)) / 4.0 + b2.reshape(1, 4, 1, 1) * (qi - kvi).to(torch.float32)
        sc = torch.where(qi >= kvi, sc, torch.tensor(-float("inf"), device="cuda"))
        ref = torch.softmax(sc, dim=-1) @ v_rep

        go = torch.randn_like(out)
        (out * go).sum().backward()
        (ref * go).sum().backward()
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(q.grad, q2.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(k.grad, k2.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(v.grad, v2.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(bias_head.grad, b2.grad, atol=1e-5, rtol=1e-5)
