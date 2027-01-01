"""CPU contract regressions for the PyTorch 2.11 attention APIs."""

import pytest
import torch
import torch.nn.attention.flex_attention as flex
from torch.nn.attention import SDPBackend as B, SDPAParams, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right, causal_upper_left
from torch.nn.functional import scaled_dot_product_attention as sdpa


cuda = torch.backends.cuda
NO_BACKEND = (
    "No viable backend for scaled_dot_product_attention was found. This is likely "
    "due to turning off both the math kernel and the fused kernels."
)


@pytest.fixture
def q():
    return torch.arange(48, device="cpu", dtype=torch.float32).reshape(1, 2, 3, 8) / 48


@pytest.mark.parametrize("factory", [causal_upper_left, causal_lower_right])
@pytest.mark.parametrize("size,pos", [((4.0, 4), 2), ((3.7, 4), 2), ((3, 4.0), 3),
                                      (("3", 4), 2), ((3, None), 3)])
def test_bias_rejects_non_integer_sizes_before_dispatch(factory, size, pos, q):
    for consume in (lambda m: m, lambda m: m._materialize(), lambda m: sdpa(q, q, q, attn_mask=m)):
        with pytest.raises(TypeError) as exc:
            consume(factory(*size))
        assert str(exc.value) == (
            f"new(): argument 'size' failed to unpack the object at pos {pos} "
            f'with error "type must be tuple of ints,but got {type(size[pos - 2]).__name__}"'
        )


@pytest.mark.parametrize("factory,variant", [(causal_upper_left, 1), (causal_lower_right, 2)])
def test_bias_integer_sizes_and_bool_overload(factory, variant, q):
    bias = factory(3, 3)
    assert tuple(bias.shape) == (variant, 3, 3)
    assert tuple(bias._materialize().shape) == (3, 3)
    assert torch.allclose(sdpa(q, q, q, attn_mask=bias), sdpa(q, q, q, is_causal=True))
    one = factory(True, 4)
    assert tuple(one.shape) == (variant, 1, 4)
    with pytest.raises(TypeError, match="ones.*invalid combination"):
        one._materialize()
    with pytest.raises(RuntimeError, match="negative dimension -1"):
        factory(-1, 4)


def _flags():
    return (cuda.flash_sdp_enabled(), cuda.mem_efficient_sdp_enabled(),
            cuda.math_sdp_enabled(), cuda.cudnn_sdp_enabled(),
            torch._C._get_overrideable_sdp_enabled())


@pytest.fixture
def policy():
    old = torch._C._get_sdp_priority_order()
    with sdpa_kernel([B.FLASH_ATTENTION, B.EFFICIENT_ATTENTION, B.MATH,
                      B.CUDNN_ATTENTION, B.OVERRIDEABLE]):
        torch._C._set_sdp_priority_order([1, 2, 0, 3, 4])
        try:
            yield torch._C._get_sdp_priority_order
        finally:
            torch._C._set_sdp_priority_order(old)


def test_priority_restores_enabled_prefix_and_preserves_inner_tail(policy):
    with sdpa_kernel([B.MATH, B.FLASH_ATTENTION], set_priority=True):
        assert policy() == [0, 1, 2, 3, 4]
        with pytest.raises(ValueError, match="unwind"):
            with sdpa_kernel([B.CUDNN_ATTENTION, B.MATH], set_priority=True):
                assert policy() == [3, 0, 1, 2, 4]
                raise ValueError("unwind")
        assert policy() == [0, 1, 3, 2, 4]
        with sdpa_kernel([B.CUDNN_ATTENTION, B.EFFICIENT_ATTENTION]):
            assert _flags() == (False, True, False, True, False)
            assert [x for x in policy() if x in (2, 3)] == [3, 2]
    assert policy() == [1, 2, 0, 3, 4]
    assert all(_flags())


def test_previously_disabled_flash_stays_at_end_on_reenable(policy):
    cuda.enable_flash_sdp(False)
    with sdpa_kernel([B.MATH, B.FLASH_ATTENTION], set_priority=True):
        assert policy() == [0, 1, 2, 3, 4]
    assert policy() == [2, 0, 3, 4, 1]
    assert not cuda.flash_sdp_enabled()
    cuda.enable_flash_sdp(True)
    assert policy() == [2, 0, 3, 4, 1]


def test_cuda_exports_and_reduction_switch(q):
    assert len(cuda.__all__) == len(set(cuda.__all__)) == 26
    assert all(hasattr(cuda, name) for name in cuda.__all__)
    assert {"SDPAParams", "can_use_cudnn_attention", "allow_fp16_bf16_reduction_math_sdp",
            "fp16_bf16_reduction_math_sdp_allowed"}.issubset(cuda.__all__)
    assert not hasattr(cuda, "enable_overrideable_sdp")
    assert not hasattr(cuda, "overrideable_sdp_enabled")
    assert cuda.SDPAParams is SDPAParams is torch._C._SDPAParams
    assert SDPAParams.__module__ == "torch.backends.cuda"
    params = SDPAParams(q, q, q, None, 0.0, False, False)
    assert cuda.can_use_cudnn_attention(params) is False
    old = cuda.fp16_bf16_reduction_math_sdp_allowed()
    try:
        cuda.allow_fp16_bf16_reduction_math_sdp(False)
        assert torch._C._get_math_sdp_allow_fp16_bf16_reduction() is False
        torch._C._set_math_sdp_allow_fp16_bf16_reduction(True)
        assert cuda.fp16_bf16_reduction_math_sdp_allowed() is True
        with pytest.raises(RuntimeError, match="expects a bool"):
            cuda.allow_fp16_bf16_reduction_math_sdp(1)
    finally:
        cuda.allow_fp16_bf16_reduction_math_sdp(old)


def test_params_require_seven_positional_arguments(q):
    args = (q, q, q, None, 0.0, False, False)
    for bad in (args[:-1], args + (False,), (None,) * 3 + args[3:]):
        with pytest.raises(TypeError, match="incompatible constructor arguments"):
            SDPAParams(*bad)
    with pytest.raises(TypeError, match="incompatible constructor arguments"):
        SDPAParams(query=q, key=q, value=q, attn_mask=None, dropout=0., is_causal=False, enable_gqa=False)
    for i, invalid in enumerate((3, None, 1, 3, "0", "false", [])):
        with pytest.raises(TypeError, match="incompatible constructor arguments"):
            SDPAParams(*args[:i], invalid, *args[i+1:])


def test_params_preserve_identity_and_are_read_only(q):
    k, v, mask = q.clone(), q.clone(), torch.zeros(3, 3, device="cpu")
    params = SDPAParams(q, k, v, mask, 0, 1, 0)
    assert params.query is q and params.key is k and params.value is v and params.attn_mask is mask
    assert type(params.dropout) is float and params.dropout == 0.
    assert params.is_causal is True and params.enable_gqa is False
    for name in ("query", "key", "value", "attn_mask", "dropout", "is_causal", "enable_gqa"):
        with pytest.raises(AttributeError, match="no setter"):
            setattr(params, name, None)
    with pytest.raises(AttributeError):
        params.isolated = 1
    with pytest.raises(TypeError):
        vars(params)
    assert not hasattr(params, "__dict__")


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.float32])
def test_create_mask_preserves_tensor_dtype_and_block_mask_requires_bool(dtype):
    def mask(b, h, i, j):
        return (i >= j).to(dtype=dtype)

    actual = flex.create_mask(mask, 1, 1, 4, 4, device="cpu")
    assert actual.dtype == dtype
    empty = flex.create_mask(mask, 1, 1, 0, 4, device="cpu")
    assert tuple(empty.shape) == (1, 1, 0, 4) and empty.dtype == dtype
    assert actual[0, 0].tolist() == [[int(i >= j) for j in range(4)] for i in range(4)]
    if dtype == torch.bool:
        blocks = flex.create_block_mask(mask, 1, 1, 4, 4, device="cpu", BLOCK_SIZE=2)
        assert blocks.to_dense().tolist() == [[[[1, 0], [1, 1]]]]
        assert blocks.sparsity() == 25.
    else:
        with pytest.raises(AssertionError, match=f"mask.dtype must be torch.bool, got {dtype}"):
            flex.create_block_mask(mask, 1, 1, 4, 4, device="cpu", BLOCK_SIZE=2)


def test_mods_must_return_tensors(q, monkeypatch):
    def mask_true(b, h, i, j):
        return True

    def score_const(score, b, h, i, j):
        return 0.0

    monkeypatch.setattr(flex, "_FLEX_ATTENTION_DISABLE_COMPILE_DEBUG", True)
    for create in (flex.create_mask, flex.create_block_mask):
        with pytest.raises(ValueError, match="mask_true.*must only return Tensors.*bool"):
            create(mask_true, 1, 1, 4, 4, device="cpu")
    with pytest.raises(ValueError, match="score_const.*must only return Tensors.*float"):
        flex.create_mask(score_const, 1, 1, 4, 4, device="cpu")
    with pytest.raises(ValueError, match="score_const.*must only return Tensors.*float"):
        flex.flex_attention(q, q, q, score_mod=score_const)
    with pytest.raises(ValueError, match="score_const.*must only return Tensors"):
        flex.create_mask(score_const, 1, 1, 0, 4, device="cpu")
    assert torch.allclose(flex.flex_attention(q, q, q), sdpa(q, q, q), atol=1e-6)
    blocks = flex.create_block_mask(lambda b, h, i, j: i >= j, 1, 2, 3, 3, device="cpu", BLOCK_SIZE=2)
    blocks.mask_mod = mask_true
    with pytest.raises(ValueError, match="mask_true.*must only return Tensors"):
        flex.flex_attention(q, q, q, block_mask=blocks)
    blocks.mask_mod = lambda b, h, i, j: (i >= j).float()
    with pytest.raises(RuntimeError, match="where expected condition.*dtype Float"):
        flex.flex_attention(q, q, q, block_mask=blocks)


def test_cpu_global_flags(q, policy):
    expected = sdpa(q, q, q)
    cuda.enable_math_sdp(False)
    assert torch.allclose(sdpa(q, q, q), expected, atol=1e-6)
    cuda.enable_mem_efficient_sdp(False)
    cuda.enable_cudnn_sdp(False)
    assert torch.allclose(sdpa(q, q, q), expected, atol=1e-6)
    mask = torch.zeros(3, 3, device="cpu").T
    assert torch.allclose(sdpa(q, q, q, attn_mask=mask), expected, atol=1e-6)
    cuda.enable_flash_sdp(False)
    with pytest.raises(RuntimeError) as exc:
        sdpa(q, q, q)
    assert str(exc.value) == NO_BACKEND


@pytest.mark.parametrize("priority", [False, True])
def test_explicit_cpu_policies(q, policy, priority):
    expected = sdpa(q, q, q)
    for selected in ([B.FLASH_ATTENTION], [B.MATH], [B.MATH, B.EFFICIENT_ATTENTION]):
        with sdpa_kernel(selected, set_priority=priority):
            assert torch.allclose(sdpa(q, q, q), expected, atol=1e-6)
    for selected in ([], [B.EFFICIENT_ATTENTION], [B.CUDNN_ATTENTION]):
        with sdpa_kernel(selected, set_priority=priority), pytest.raises(RuntimeError) as exc:
            sdpa(q, q, q)
        assert str(exc.value) == NO_BACKEND
    with sdpa_kernel(B.FLASH_ATTENTION), pytest.raises(RuntimeError, match="No available kernel"):
        sdpa(q, q, q, dropout_p=0.25)


def test_legacy_sdp_kernel_warns_and_yields_empty_dict(policy):
    with pytest.warns(FutureWarning, match="sdp_kernel.*deprecated.*sdpa_kernel"):
        scope = cuda.sdp_kernel(enable_flash=False, enable_math=True,
                                enable_mem_efficient=False, enable_cudnn=False)
    with scope as entered:
        assert type(entered) is dict and entered == {}
        assert _flags() == (False, False, True, False, False)
    assert all(_flags())
