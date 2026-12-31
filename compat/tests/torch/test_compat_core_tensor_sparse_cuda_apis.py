"""Tests for general Torch compatibility APIs internalized into compat/torch.

Covers:
- ``Tensor.baddbmm_`` (values, views/aliases, beta=0 NaN overwrite & zero-grad
  preservation, FP16 accumulation precision, k=0 with alpha=inf, scalar bounds,
  autograd, bool refusal, internal overlap rejection)
- ``Tensor.bitwise_and_`` / ``bitwise_or_`` / ``bitwise_xor_`` (scalars,
  [2^63, 2^64) uint64 range, tensors, wide-unsigned refusal, lazy-reader
  preservation, storage/view aliasing, partial/internal overlap rejection,
  0-D vs (1,) shape rejection, meta tensors)
- ``torch.square(input, *, out=None)`` (input= & x= keywords, out=, in-place
  alias, partial/internal overlap rejection, bool promotion, resize_, autograd)
- ``torch.sparse.check_sparse_tensor_invariants`` (context manager, decorator,
  non-reentrant instance guard, COO bounds & coalesced ordering & scalar values
  & sparse_dim=0 & N-D deferred to_dense, CSR dtype/monotonic/strict-col/hybrid/
  0-batch/meta validation)
- ``torch.cuda.get_device_properties(...).shared_memory_per_block_optin``
  (driver attribute 97, no failure caching, ordinal bounds & cuDeviceGet errors)
- ``nn.Module.modules()`` lazy iterator semantics & child ``named_modules``
  override delegation
"""
import ctypes
from types import SimpleNamespace

import jittor as jt
import numpy as np
import pytest
import torch
import torch.nn as nn

from jittor.compat.torch.installers.cuda import api as cuda_api


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


# ---------------------------------------------------------------------------
# Tensor.baddbmm_
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_baddbmm_inplace_values_views_and_storage(device):
    base = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
    ptr_before = base.data_ptr()
    view = base.unsqueeze(-1)
    b1 = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
        dtype=torch.float32,
        device=device,
    )
    b2 = torch.tensor([[[0.5], [-1.0]], [[2.0], [0.25]]], dtype=torch.float32, device=device)

    out = view.baddbmm_(b1, b2, beta=1.5, alpha=0.5)
    assert out is view
    assert base.data_ptr() == ptr_before
    expected = 1.5 * np.array([[[1.0], [2.0]], [[3.0], [4.0]]], dtype=np.float32) + 0.5 * (
        b1.cpu().numpy() @ b2.cpu().numpy()
    )
    np.testing.assert_allclose(view.cpu().numpy(), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(base.cpu().numpy(), expected.squeeze(-1), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_baddbmm_inplace_beta_zero_overwrites_nan_and_fp16_accum(device):
    dst = torch.full((2, 2, 2), float("nan"), dtype=torch.float32, device=device)
    b1 = torch.ones((2, 2, 3), dtype=torch.float32, device=device)
    b2 = torch.full((2, 3, 2), 2.0, dtype=torch.float32, device=device)
    out = dst.baddbmm_(b1, b2, beta=0, alpha=0.5)
    assert out is dst
    np.testing.assert_allclose(dst.cpu().numpy(), np.full((2, 2, 2), 3.0, dtype=np.float32))

    # FP16 product 300 * 300 = 90000 overflows FP16 before alpha=0.5 unless
    # accumulated in FP32 (PyTorch returns 44992.0, not inf).
    h_dst = torch.zeros((1, 1, 1), dtype=torch.float16, device=device)
    h_b1 = torch.full((1, 1, 1), 300.0, dtype=torch.float16, device=device)
    h_b2 = torch.full((1, 1, 1), 300.0, dtype=torch.float16, device=device)
    h_dst.baddbmm_(h_b1, h_b2, beta=0.0, alpha=0.5)
    assert np.isfinite(h_dst.float().cpu().item())
    np.testing.assert_allclose(h_dst.float().cpu().numpy(), [[[44992.0]]], rtol=1e-3)

    # FP16 alpha=1e5 fits FP32 accumulator (0.5 * 0.5 * 1e5 = 25000 -> 24992)
    h2_dst = torch.zeros((1, 1, 1), dtype=torch.float16, device=device)
    h2_dst.baddbmm_(
        torch.full((1, 1, 1), 0.5, dtype=torch.float16, device=device),
        torch.full((1, 1, 1), 0.5, dtype=torch.float16, device=device),
        beta=0.0,
        alpha=1e5,
    )
    np.testing.assert_allclose(h2_dst.float().cpu().numpy(), [[[24992.0]]], rtol=1e-3)


@pytest.mark.parametrize("device", _devices())
def test_baddbmm_inplace_empty_zero_k_and_scalar_semantics(device):
    # k=0 with alpha=inf must NOT multiply 0 * inf -> nan.
    dst = torch.zeros((1, 2, 2), dtype=torch.float32, device=device)
    b1 = torch.empty((1, 2, 0), dtype=torch.float32, device=device)
    b2 = torch.empty((1, 0, 2), dtype=torch.float32, device=device)
    dst.baddbmm_(b1, b2, beta=1.0, alpha=float("inf"))
    np.testing.assert_array_equal(dst.cpu().numpy(), np.zeros((1, 2, 2), dtype=np.float32))

    # Real complex scalar (imag == 0) accepted on float32
    f_dst = torch.zeros((1, 1, 1), dtype=torch.float32, device=device)
    f_dst.baddbmm_(
        torch.full((1, 1, 1), 3.0, device=device),
        torch.full((1, 1, 1), 3.0, device=device),
        beta=0,
        alpha=2 + 0j,
    )
    np.testing.assert_allclose(f_dst.cpu().numpy(), [[[18.0]]])

    # Integral scalar truncation matches PyTorch (alpha=1.5 -> 1 on int32)
    i32 = torch.zeros((1, 1, 1), dtype=torch.int32, device=device)
    i32.baddbmm_(
        torch.full((1, 1, 1), 2, dtype=torch.int32, device=device),
        torch.full((1, 1, 1), 2, dtype=torch.int32, device=device),
        beta=0,
        alpha=1.5,
    )
    np.testing.assert_array_equal(i32.cpu().numpy(), [[[4]]])

    # Unsigned scalar negative int wraps, negative float rejected
    u8 = torch.zeros((1, 1, 1), dtype=torch.uint8, device=device)
    u8.baddbmm_(
        torch.ones((1, 1, 1), dtype=torch.uint8, device=device),
        torch.ones((1, 1, 1), dtype=torch.uint8, device=device),
        beta=0,
        alpha=-1,
    )
    np.testing.assert_array_equal(u8.cpu().numpy(), [[[255]]])
    with pytest.raises(RuntimeError, match="overflow"):
        u8.baddbmm_(
            torch.ones((1, 1, 1), dtype=torch.uint8, device=device),
            torch.ones((1, 1, 1), dtype=torch.uint8, device=device),
            beta=0,
            alpha=-1.0,
        )

    # 0-D tensor scalar accepted for alpha/beta, differentiable 0-D rejected
    t_dst = torch.zeros((1, 1, 1), dtype=torch.float32, device=device)
    t_dst.baddbmm_(
        torch.full((1, 1, 1), 2.0, device=device),
        torch.full((1, 1, 1), 3.0, device=device),
        beta=torch.tensor(0.0),
        alpha=torch.tensor(2.0),
    )
    np.testing.assert_allclose(t_dst.cpu().numpy(), [[[12.0]]])
    with pytest.raises(TypeError):
        t_dst.baddbmm_(
            torch.ones((1, 1, 1), device=device),
            torch.ones((1, 1, 1), device=device),
            alpha=torch.tensor(2.0, requires_grad=True),
        )

    # Finite float32 scalar overflow rejected
    with pytest.raises(RuntimeError, match="overflow"):
        torch.zeros((1, 1, 1), dtype=torch.float32, device=device).baddbmm_(
            torch.ones((1, 1, 1), device=device),
            torch.ones((1, 1, 1), device=device),
            alpha=1e40,
        )

    empty_dst = torch.empty((0, 3, 4), dtype=torch.float32, device=device)
    empty_b1 = torch.empty((0, 3, 2), dtype=torch.float32, device=device)
    empty_b2 = torch.empty((0, 2, 4), dtype=torch.float32, device=device)
    assert empty_dst.baddbmm_(empty_b1, empty_b2) is empty_dst
    assert tuple(empty_dst.shape) == (0, 3, 4)


def test_baddbmm_inplace_autograd_beta_zero_and_validation():
    leaf = torch.ones((1, 2, 2), requires_grad=True)
    b1 = torch.ones((1, 2, 2))
    b2 = torch.ones((1, 2, 2))
    with pytest.raises(RuntimeError, match="leaf"):
        leaf.baddbmm_(b1, b2)

    # beta=0 must preserve zero-gradient edge to prior destination graph
    a0 = torch.ones((1, 1, 1), requires_grad=True)
    dst0 = a0 * 2.0
    dst0.baddbmm_(torch.ones((1, 1, 1)), torch.ones((1, 1, 1)), beta=0)
    dst0.sum().backward()
    assert a0.grad is not None
    np.testing.assert_array_equal(a0.grad.numpy(), [[[0.0]]])

    # Self-aliased operand saved for RHS backward must fail on backward (including empty dims)
    for shp in ((1, 2, 2), (0, 2, 2), (1, 0, 0)):
        a_alias = torch.ones(shp, requires_grad=True)
        rhs_alias = torch.ones(shp, requires_grad=True)
        dst_alias = a_alias * 1.0
        dst_alias.baddbmm_(dst_alias, rhs_alias)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            dst_alias.sum().backward()

    # General backward parity
    a = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], requires_grad=True)
    x = torch.tensor([[[2.0, -1.0], [0.5, 3.0]]], requires_grad=True)
    y = torch.tensor([[[1.0, 0.5], [-2.0, 1.0]]], requires_grad=True)
    non_leaf = a * 1.0
    non_leaf.baddbmm_(x, y, beta=2.0, alpha=0.5)
    non_leaf.sum().backward()

    a_ref = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], requires_grad=True)
    x_ref = torch.tensor([[[2.0, -1.0], [0.5, 3.0]]], requires_grad=True)
    y_ref = torch.tensor([[[1.0, 0.5], [-2.0, 1.0]]], requires_grad=True)
    torch.baddbmm(a_ref * 1.0, x_ref, y_ref, beta=2.0, alpha=0.5).sum().backward()
    np.testing.assert_allclose(a.grad.numpy(), a_ref.grad.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x.grad.numpy(), x_ref.grad.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(y.grad.numpy(), y_ref.grad.numpy(), rtol=1e-5, atol=1e-6)

    # Validation refusals
    with pytest.raises(NotImplementedError):
        torch.ones((1, 1, 1), dtype=torch.bool).baddbmm_(
            torch.ones((1, 1, 1), dtype=torch.bool),
            torch.ones((1, 1, 1), dtype=torch.bool),
        )
    with pytest.raises(RuntimeError):
        torch.zeros((1, 1, 1), dtype=torch.int8).baddbmm_(
            torch.ones((1, 1, 1), dtype=torch.int8),
            torch.ones((1, 1, 1), dtype=torch.int8),
            alpha=256,
        )
    with pytest.raises(RuntimeError):
        torch.zeros((1, 1, 1), dtype=torch.float32).baddbmm_(
            torch.ones((1, 1, 1)), torch.ones((1, 1, 1)), alpha=1 + 2j
        )
    with pytest.raises(RuntimeError):
        torch.ones((2,)).baddbmm_(b1, b2)
    with pytest.raises(RuntimeError):
        torch.ones((1, 2, 2)).baddbmm_(torch.ones((2, 2)), b2)
    with pytest.raises(RuntimeError):
        torch.ones((1, 2, 2), dtype=torch.float16).baddbmm_(b1, b2)
    with pytest.raises(TypeError):
        torch.ones((1, 2, 2)).baddbmm_(1, b2)
    # Internal overlap on expanded target rejected
    with pytest.raises(RuntimeError):
        torch.ones((1, 1, 2)).expand(1, 2, 2).baddbmm_(b1, b2)


# ---------------------------------------------------------------------------
# Tensor.bitwise_and_ / bitwise_or_ / bitwise_xor_
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_bitwise_and_inplace_bert_decode_preserves_readers_and_storage(device, dtype):
    mask = 1 << 30
    raw = np.array([101, mask | 202, 303, mask | 404], dtype=np.int64)
    input_ids = torch.tensor(raw, dtype=dtype, device=device)
    alias = input_ids[:]
    ptr_before = input_ids.data_ptr()

    token_type_ids = (input_ids & mask) >> 30
    ret = input_ids.bitwise_and_(~mask)

    assert ret is input_ids
    assert input_ids.data_ptr() == ptr_before
    np.testing.assert_array_equal(token_type_ids.cpu().numpy(), [0, 1, 0, 1])
    np.testing.assert_array_equal(input_ids.cpu().numpy(), [101, 202, 303, 404])
    np.testing.assert_array_equal(alias.cpu().numpy(), [101, 202, 303, 404])


@pytest.mark.parametrize("device", _devices())
def test_bitwise_inplace_all_ops_dtypes_and_promotion(device):
    x8 = torch.tensor([7, -1], dtype=torch.int8, device=device)
    x8.bitwise_and_(1000)
    np.testing.assert_array_equal(x8.cpu().numpy(), np.array([7 & -24, -1 & -24], dtype=np.int8))

    # Scalar in [2^63, 2^64) accepted on non-uint64 targets (low bits preserved)
    x64 = torch.tensor([-1], dtype=torch.int64, device=device)
    x64.bitwise_and_((1 << 63) + 5)
    assert x64.cpu().item() == -(1 << 63) + 5

    o8 = torch.tensor([1], dtype=torch.int8, device=device)
    o8.bitwise_or_(torch.tensor([128], dtype=torch.uint8, device=device))
    np.testing.assert_array_equal(o8.cpu().numpy(), np.array([-127], dtype=np.int8))

    x32 = torch.tensor([0b1100, 0b1010], dtype=torch.int32, device=device)
    x32.bitwise_xor_(torch.tensor([0b1010], dtype=torch.int64, device=device))
    np.testing.assert_array_equal(x32.cpu().numpy(), np.array([0b0110, 0b0000], dtype=np.int32))

    b = torch.tensor([True, False, True], dtype=torch.bool, device=device)
    b.bitwise_and_(torch.tensor([True, True, False], dtype=torch.bool, device=device))
    np.testing.assert_array_equal(b.cpu().numpy(), [True, False, False])
    b.bitwise_or_(True)
    np.testing.assert_array_equal(b.cpu().numpy(), [True, True, True])
    b.bitwise_xor_(True)
    np.testing.assert_array_equal(b.cpu().numpy(), [False, False, False])

    s = torch.tensor(0b1111, dtype=torch.int32, device=device)
    s.bitwise_and_(0b0101)
    assert tuple(s.shape) == ()
    assert s.item() == 0b0101


def test_bitwise_inplace_error_and_overlap_cases():
    # Partial overlap must be rejected without mutating buffer
    for op_name in ("bitwise_and_", "bitwise_or_", "bitwise_xor_"):
        buf = torch.arange(5, dtype=torch.int32)
        before = buf.numpy().copy()
        with pytest.raises(RuntimeError, match="single memory location"):
            getattr(buf[1:], op_name)(buf[:-1])
        np.testing.assert_array_equal(buf.numpy(), before)

    # Non-view filled tensors and advanced-indexed copies must NOT be rejected as overlapping
    filled = torch.ones(4, dtype=torch.int32)
    filled.bitwise_or_(2)
    np.testing.assert_array_equal(filled.numpy(), np.array([3, 3, 3, 3], dtype=np.int32))
    adv_copy = torch.tensor([3], dtype=torch.int32).expand(4)[torch.tensor([0, 2])]
    adv_copy.bitwise_and_(1)
    np.testing.assert_array_equal(adv_copy.numpy(), np.array([1, 1], dtype=np.int32))

    # Internal overlap rejected (1-element expand, synced slice, reinterpret view)
    with pytest.raises(RuntimeError, match="single memory location"):
        torch.tensor([3], dtype=torch.int32).expand(4).bitwise_and_(1)
    src_slice = torch.arange(10, dtype=torch.int32)
    synced_slice = src_slice[:1].expand(4)[:2]
    jt.sync([synced_slice])
    with pytest.raises(RuntimeError, match="single memory location"):
        synced_slice.bitwise_and_(1)
    with pytest.raises(RuntimeError, match="single memory location"):
        src_slice[:1].expand(4, 1).view(torch.uint8).bitwise_and_(1)
    # Leading size-1 expanded dims inherit next_size * next_stride (PyTorch inferExpandGeometry)
    exp_411 = torch.empty((1,), dtype=torch.int32).expand(4, 1, 1)
    assert exp_411.stride() == (0, 1, 1)
    exp_u8 = exp_411.transpose(1, 2).view(torch.uint8)
    assert tuple(exp_u8.shape) == (4, 1, 4)
    assert exp_u8.stride() == (0, 4, 1)
    with pytest.raises(RuntimeError, match="single memory location"):
        exp_u8.bitwise_and_(1)
    # Meta tensors preserve PyTorch expanded strides, _base, no_grad requires_grad, and checkpoint offsets
    meta_411 = torch.empty((1,), dtype=torch.int32, device="meta").expand(4, 1, 1)
    assert meta_411.stride() == (0, 1, 1)
    meta_u8 = meta_411.transpose(1, 2).view(torch.uint8)
    assert meta_u8.is_meta
    assert tuple(meta_u8.shape) == (4, 1, 4)
    assert meta_u8.stride() == (0, 4, 1)
    meta_grad_src = torch.empty((1,), dtype=torch.float32, device="meta", requires_grad=True)
    meta_grad_exp = meta_grad_src.expand(4, 1, 1)
    assert meta_grad_exp.is_meta and meta_grad_exp.requires_grad and not meta_grad_exp.is_leaf
    assert meta_grad_exp.grad_fn is not None and meta_grad_exp._base is meta_grad_src
    assert meta_grad_exp.stride() == (0, 1, 1)
    assert meta_grad_exp.transpose(1, 2).view(torch.uint8).stride() == (0, 4, 1)
    meta_grad_exp.sum().backward()
    assert meta_grad_src.grad is not None and meta_grad_src.grad.is_meta
    assert tuple(meta_grad_src.grad.shape) == (1,)
    with torch.no_grad():
        meta_ng_exp = meta_grad_src.expand(4, 1, 1)
    assert meta_ng_exp.is_meta and meta_ng_exp.requires_grad and meta_ng_exp.is_leaf
    assert meta_ng_exp.grad_fn is None and meta_ng_exp._base is meta_grad_src
    assert meta_ng_exp.stride() == (0, 1, 1)
    # Late requires_grad_ on base propagates to unrecorded meta view
    meta_late_src = torch.empty((1,), dtype=torch.float32, device="meta")
    meta_late_exp = meta_late_src.expand(4, 1, 1)
    assert not meta_late_exp.requires_grad and meta_late_exp._base is meta_late_src
    meta_late_src.requires_grad_(True)
    assert meta_late_exp.requires_grad
    # Checkpoint-loaded meta tensor with non-zero storage_offset preserves offset across chained views
    import io as _io
    _buf = _io.BytesIO()
    torch.save(torch.arange(4, dtype=torch.float32)[1:2], _buf)
    _buf.seek(0)
    meta_ckpt = torch.load(_buf, map_location="meta", weights_only=True)
    assert meta_ckpt.is_meta and meta_ckpt.storage_offset() == 1
    meta_ckpt_exp = meta_ckpt.expand(4, 1, 1)
    assert meta_ckpt_exp.storage_offset() == 1 and meta_ckpt_exp.stride() == (0, 1, 1)
    meta_ckpt_u8 = meta_ckpt_exp.transpose(1, 2).view(torch.uint8)
    assert meta_ckpt_u8.storage_offset() == 4 and meta_ckpt_u8.stride() == (0, 4, 1)
    meta_ckpt.requires_grad_(True)
    meta_ckpt_diff = meta_ckpt.expand(4, 1, 1)
    assert meta_ckpt_diff.requires_grad and meta_ckpt_diff.grad_fn is not None
    assert meta_ckpt_diff.storage_offset() == 1 and meta_ckpt_diff._base is meta_ckpt
    assert meta_ckpt_diff.transpose(1, 2).view(torch.uint8).storage_offset() == 4
    meta_ckpt_diff.sum().backward()
    assert meta_ckpt.grad is not None and meta_ckpt.grad.is_meta and tuple(meta_ckpt.grad.shape) == (1,)
    meta_exp = torch.empty((1,), dtype=torch.int32, device="meta").expand(4)
    assert meta_exp.bitwise_and_(1) is meta_exp
    meta_sq_out = torch.empty((1,), dtype=torch.float32, device="meta").expand(4)
    assert torch.square(torch.ones(4, dtype=torch.float32, device="meta"), out=meta_sq_out) is meta_sq_out
    # expand_as must reject all non-tensor arguments with TypeError
    import types as _types
    for bad_other in (
        _types.SimpleNamespace(shape=(4,)),
        np.zeros((4,), dtype=np.int32),
        [1, 2, 3, 4],
        (4,),
        4,
        1.5,
        None,
    ):
        with pytest.raises(TypeError):
            torch.empty((1,), dtype=torch.int32).expand_as(bad_other)
    # 1-element slice of a 1-element expand writes back to base (matching PyTorch)
    one_base = torch.tensor([3], dtype=torch.int32)
    one_base.expand(4)[:1].bitwise_and_(1)
    np.testing.assert_array_equal(one_base.numpy(), np.array([1], dtype=np.int32))
    # 1-element expand autograd still sums gradients properly
    grad_base = torch.tensor([3.0], dtype=torch.float32, requires_grad=True)
    grad_base.expand(4).sum().backward()
    np.testing.assert_allclose(grad_base.grad.numpy(), [4.0])
    # Non-overlapping slice of a multi-element expand is allowed
    valid_exp = torch.tensor([[3], [5]], dtype=torch.int32).expand(2, 4)[:, 0]
    valid_exp.bitwise_and_(1)
    np.testing.assert_array_equal(valid_exp.numpy(), np.array([1, 1], dtype=np.int32))

    # 0-D target must reject (1,) RHS
    with pytest.raises(RuntimeError, match="broadcast"):
        torch.tensor(7, dtype=torch.int32).bitwise_and_(torch.tensor([3], dtype=torch.int32))

    # Wide unsigned mixed same-tier promotion rejected, 0-D scalar RHS accepted
    if hasattr(torch, "uint32"):
        with pytest.raises(RuntimeError, match="uint16, uint32, uint64"):
            torch.tensor([3], dtype=torch.uint32).bitwise_and_(torch.tensor([1], dtype=torch.int32))
        u32 = torch.tensor([3], dtype=torch.uint32)
        u32.bitwise_and_(torch.tensor(1, dtype=torch.int32))
        assert u32.item() == 1

    with pytest.raises(RuntimeError):
        torch.tensor([True]).bitwise_and_(1)
    with pytest.raises(RuntimeError):
        torch.tensor([True]).bitwise_or_(torch.tensor([1], dtype=torch.int32))
    with pytest.raises(RuntimeError):
        torch.tensor([1], dtype=torch.int32).bitwise_and_(torch.tensor([1, 2], dtype=torch.int32))
    with pytest.raises(NotImplementedError):
        torch.tensor([1.0]).bitwise_and_(1)
    with pytest.raises(RuntimeError):
        torch.tensor([1], dtype=torch.int32).bitwise_and_(1.5)
    with pytest.raises(OverflowError):
        torch.tensor([1], dtype=torch.int64).bitwise_and_(1 << 80)


# ---------------------------------------------------------------------------
# torch.square(input, *, out=None)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_square_out_relu2_aliasing_overlap_and_resize(device):
    inp = torch.tensor([[-2.0, 0.5, 3.0], [-0.25, 0.0, 1.5]], dtype=torch.float32, device=device)
    out = torch.empty_like(inp)
    ptr_before = out.data_ptr()
    inp.relu_()
    ret = torch.square(inp, out=out)
    assert ret is out
    assert out.data_ptr() == ptr_before
    np.testing.assert_allclose(
        out.cpu().numpy(),
        np.array([[0.0, 0.25, 9.0], [0.0, 0.0, 2.25]], dtype=np.float32),
        rtol=1e-6,
    )

    # Exact alias (out is input) is allowed
    same = torch.tensor([-3.0, 2.0, -0.5], dtype=torch.float32, device=device)
    same_ptr = same.data_ptr()
    assert torch.square(same, out=same) is same
    assert same.data_ptr() == same_ptr
    np.testing.assert_allclose(same.cpu().numpy(), [9.0, 4.0, 0.25], rtol=1e-6)

    # Disjoint slices and interleaved disjoint strides of the same buffer are allowed
    disjoint = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device)
    torch.square(disjoint[:2], out=disjoint[2:])
    np.testing.assert_allclose(disjoint.cpu().numpy(), [1.0, 2.0, 1.0, 4.0], rtol=1e-6)

    interleaved = torch.tensor([2.0, 0.0, 3.0, 0.0, 4.0, 0.0], dtype=torch.float32, device=device)
    torch.square(interleaved[::2], out=interleaved[1::2])
    np.testing.assert_allclose(interleaved.cpu().numpy(), [2.0, 4.0, 3.0, 9.0, 4.0, 16.0], rtol=1e-6)

    # Non-overlapping 2D strided destination (shape=(3,2), stride=(2,3)) and
    # column-sliced views x[:, :2] -> x[:, 2:] on contiguous (2, 4) allowed
    strided_buf = torch.zeros((8,), dtype=torch.float32, device=device)
    strided_out = strided_buf.as_strided((3, 2), (2, 3))
    torch.square(torch.arange(6, dtype=torch.float32, device=device).reshape(3, 2), out=strided_out)
    np.testing.assert_allclose(strided_out.cpu().numpy(), [[0.0, 1.0], [4.0, 9.0], [16.0, 25.0]])

    mat24 = torch.tensor([[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    torch.square(mat24[:, :2], out=mat24[:, 2:])
    np.testing.assert_allclose(mat24.cpu().numpy(), [[1.0, 2.0, 1.0, 4.0], [3.0, 4.0, 9.0, 16.0]])

    # Partial storage overlap must be rejected without modifying the buffer
    buf = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32, device=device)
    before = buf.cpu().numpy().copy()
    with pytest.raises(RuntimeError, match="single memory location"):
        torch.square(buf[:-1], out=buf[1:])
    np.testing.assert_array_equal(buf.cpu().numpy(), before)

    # Internal overlap on out rejected (including 3-D strided (2,2,2)/(1,2,3))
    from jittor.compat.torch.installers.core import _has_internal_overlap

    assert _has_internal_overlap((2, 2, 2), (1, 2, 3)) is True
    assert _has_internal_overlap((3, 2, 1000), (2, 3, 8)) is False
    assert _has_internal_overlap((2, 2, 1025), (2, 3, 4)) is False
    assert _has_internal_overlap((2, 17, 16, 16), (4353, 256, 16, 1)) is False
    assert _has_internal_overlap((2049, 2, 2), (2, 4097, 4098)) is False
    assert _has_internal_overlap((16, 16, 17, 17), (2, 31, 500, 8470)) is False
    assert _has_internal_overlap((16, 16, 17, 17), (2, 31, 500, 8469)) is True
    assert _has_internal_overlap((16, 16, 65, 65), (2, 31, 500, 32470)) is False
    assert _has_internal_overlap((65, 65, 65), (1, 131, 8318)) is False
    assert _has_internal_overlap((2, 2, 100002, 100002), (3, 4, 500015, 500020)) is False
    assert _has_internal_overlap(
        (34, 34, 34, 34, 34), (1336336, 1336337, 1336370, 1337492, 1375640)
    ) is False
    assert _has_internal_overlap(
        (5,) * 9,
        (390625, 390627, 390635, 390675, 390875, 391875, 396875, 421875, 546875),
    ) is False
    assert _has_internal_overlap(
        (5,) * 9,
        (390624, 390625, 390629, 390649, 390749, 391249, 393749, 406249, 468749),
    ) is False
    assert _has_internal_overlap(
        (5,) * 9,
        (389750, 389751, 389755, 389775, 389875, 390375, 392875, 405375, 467875),
    ) is False
    assert _has_internal_overlap(
        (5,) * 9,
        (389751, 389752, 389756, 389776, 389876, 390376, 392876, 405376, 467876),
    ) is True
    assert _has_internal_overlap(
        (5,) * 9,
        (311625, 374125, 386625, 389125, 389625, 389725, 389745, 389749, 389750),
    ) is False
    assert _has_internal_overlap(
        (5,) * 9,
        (311875, 374375, 386875, 389375, 389875, 389975, 389995, 389999, 390000),
    ) is False
    assert _has_internal_overlap(
        (5,) * 9,
        (311876, 374376, 386876, 389376, 389876, 389976, 389996, 390000, 390001),
    ) is True
    assert _has_internal_overlap(
        (2, 3000001, 1000001),
        (4000002, 4000003, 4000005),
    ) is False
    from jittor.compat.torch.installers.core import _exact_active_overlap_status
    assert _exact_active_overlap_status(
        [(4000002, 2), (4000003, 3000001), (4000005, 1000001)], node_budget=3
    ) is False
    assert _has_internal_overlap(
        (5,) * 8,
        (667476, 1337795, 1877619, 2117097, 2611357, 3584448, 3596268, 3933460),
    ) is False
    assert _has_internal_overlap(
        (5,) * 7 + (9, 9),
        (4277328, 6588893, 7087167, 7891489, 8247111, 9587779, 10108666, 11753936, 12422353),
    ) is False
    assert _has_internal_overlap(
        (8,) * 8,
        (197182999, 506768189, 541233255, 625092141, 637581155, 655715463, 762909935, 796233052),
    ) is False
    assert _has_internal_overlap((89988, 2, 2), (4, 5, 6)) is False
    assert _has_internal_overlap((64, 64, 2), (2, 128, 4097)) is False
    assert _has_internal_overlap(
        (7, 10, 4, 18, 7, 9, 13, 15),
        (16422538, 21934824, 22939580, 25045703, 28356147, 32366745, 35590466, 35770203),
    ) is False
    with pytest.raises(RuntimeError, match="single memory location"):
        torch.square(torch.ones((4,), device=device), out=torch.ones((1,), device=device).expand(4))
    overlap_3d = torch.arange(8, dtype=torch.float32, device=device).as_strided((2, 2, 2), (1, 2, 3))
    with pytest.raises(RuntimeError, match="single memory location"):
        torch.square(torch.ones((2, 2, 2), dtype=torch.float32, device=device), out=overlap_3d)
    overlap_3d_int = torch.arange(8, dtype=torch.int32, device=device).as_strided((2, 2, 2), (1, 2, 3))
    with pytest.raises(RuntimeError, match="single memory location"):
        overlap_3d_int.bitwise_and_(1)

    # Automatic resize_ on empty out buffer
    empty_out = torch.empty((0,), dtype=torch.float32, device=device)
    ret_resized = torch.square(inp, out=empty_out)
    assert ret_resized is empty_out
    assert tuple(empty_out.shape) == (2, 3)
    np.testing.assert_allclose(empty_out.cpu().numpy(), out.cpu().numpy(), rtol=1e-6)


def test_square_keywords_bool_and_out_validation():
    t = torch.tensor([2.0, -3.0])
    np.testing.assert_allclose(torch.square(input=t).numpy(), [4.0, 9.0])
    np.testing.assert_allclose(torch.square(x=t).numpy(), [4.0, 9.0])
    out_kw = torch.empty((2,))
    assert torch.square(x=t, out=out_kw) is out_kw
    np.testing.assert_allclose(out_kw.numpy(), [4.0, 9.0])
    with pytest.raises(TypeError):
        torch.square(t, x=t)
    with pytest.raises(TypeError):
        torch.square(t, bogus=1)

    bool_sq = torch.square(torch.tensor([True, False]))
    assert bool_sq.dtype == torch.int64
    np.testing.assert_array_equal(bool_sq.numpy(), [1, 0])

    out_i32 = torch.empty((2,), dtype=torch.int32)
    torch.square(torch.tensor([True, False]), out=out_i32)
    assert out_i32.dtype == torch.int32
    np.testing.assert_array_equal(out_i32.numpy(), [1, 0])

    with pytest.raises(RuntimeError):
        torch.square(torch.tensor([2.0]), out=torch.empty((1,), dtype=torch.int32))
    with pytest.raises(RuntimeError):
        x = torch.tensor([2.0], requires_grad=True)
        torch.square(x, out=torch.empty((1,)))
    with pytest.raises(TypeError):
        torch.square(torch.tensor([2.0]), out=[0.0])


# ---------------------------------------------------------------------------
# torch.sparse.check_sparse_tensor_invariants
# ---------------------------------------------------------------------------

def test_check_sparse_tensor_invariants_context_decorator_and_coo():
    inv = torch.sparse.check_sparse_tensor_invariants
    assert inv.is_enabled() is False

    # Nested toggling and exception restoration
    with inv(True):
        assert inv.is_enabled() is True
        with pytest.raises(ValueError):
            with inv(False):
                assert inv.is_enabled() is False
                raise ValueError("inner")
        assert inv.is_enabled() is True
    assert inv.is_enabled() is False

    # Non-reentrant single instance
    cm = inv(True)
    with cm:
        with pytest.raises(RuntimeError, match="reentrant"):
            with cm:
                pass
    assert inv.is_enabled() is False

    # Decorator mode
    @inv(True)
    def inside():
        return inv.is_enabled()

    assert inside() is True
    assert inv.is_enabled() is False

    # Valid COO passes under validation
    with inv():
        t = torch.sparse_coo_tensor(
            torch.tensor([[0, 1], [0, 1]], dtype=torch.int64),
            torch.tensor([1.0, 2.0]),
            (2, 2),
            is_coalesced=True,
        )
        np.testing.assert_allclose(t.to_dense().numpy(), [[1.0, 0.0], [0.0, 2.0]])

    # Duplicate and unsorted coordinates rejected when is_coalesced=True
    with pytest.raises(RuntimeError, match="duplicate"):
        torch.sparse_coo_tensor(
            torch.tensor([[0, 0], [0, 0]], dtype=torch.int64),
            torch.tensor([1.0, 2.0]),
            (2, 2),
            is_coalesced=True,
            check_invariants=True,
        )
    with pytest.raises(RuntimeError, match="sorted"):
        torch.sparse_coo_tensor(
            torch.tensor([[1, 0], [0, 1]], dtype=torch.int64),
            torch.tensor([1.0, 2.0]),
            (2, 2),
            is_coalesced=True,
            check_invariants=True,
        )

    # 0-D scalar values with nnz=1, sparse_dim=0, and N-D coalesced metadata
    with inv():
        s_coo = torch.sparse_coo_tensor(
            torch.tensor([[0], [1]], dtype=torch.int64),
            torch.tensor(5.0),
            (2, 2),
        )
        np.testing.assert_allclose(s_coo.to_dense().numpy(), [[0.0, 5.0], [0.0, 0.0]])
        z_coo = torch.sparse_coo_tensor(
            torch.empty((0, 0), dtype=torch.int64),
            torch.empty((0, 2)),
            (2,),
        )
        assert tuple(z_coo.shape) == (2,)
        nd_coo = torch.sparse_coo_tensor(
            torch.tensor([[0], [1], [0]], dtype=torch.int64),
            torch.tensor([0.0]),
            (2, 2, 2),
        )
        assert nd_coo.is_coalesced() is True
        assert nd_coo._nnz() == 1
        assert nd_coo.indices() is not None and nd_coo.values() is not None

        # __iadd__ on N-D COO merges & coalesces pairs, preserving explicit zeros and dense tails
        nd_a = torch.sparse_coo_tensor(
            torch.tensor([[0], [0], [0]], dtype=torch.int64),
            torch.tensor([1.0]),
            (2, 2, 2),
        )
        nd_b = torch.sparse_coo_tensor(
            torch.tensor([[1], [1], [1]], dtype=torch.int64),
            torch.tensor([2.0]),
            (2, 2, 2),
        )
        nd_a += nd_b
        assert nd_a._nnz() == 2
        assert nd_a.is_coalesced() is True

        # Explicit zero at distinct coordinate is preserved
        nd_z1 = torch.sparse_coo_tensor(
            torch.tensor([[0], [0], [0]], dtype=torch.int64),
            torch.tensor([1.0]),
            (2, 2, 2),
        )
        nd_z2 = torch.sparse_coo_tensor(
            torch.tensor([[1], [1], [1]], dtype=torch.int64),
            torch.tensor([0.0]),
            (2, 2, 2),
        )
        nd_z1 += nd_z2
        assert nd_z1._nnz() == 2
        assert nd_z1.is_coalesced() is True

        # Canceling sum at same coordinate keeps one explicit-zero entry
        nd_c1 = torch.sparse_coo_tensor(
            torch.tensor([[0], [0], [0]], dtype=torch.int64),
            torch.tensor([1.0]),
            (2, 2, 2),
        )
        nd_c2 = torch.sparse_coo_tensor(
            torch.tensor([[0], [0], [0]], dtype=torch.int64),
            torch.tensor([-1.0]),
            (2, 2, 2),
        )
        nd_c1 += nd_c2
        assert nd_c1._nnz() == 1
        assert nd_c1.is_coalesced() is True
        np.testing.assert_allclose(nd_c1.values().numpy(), [0.0])

        # Hybrid N-D COO preserves dense tail block structure across += and coalesce()
        hyb_a = torch.sparse_coo_tensor(
            torch.tensor([[0], [0]], dtype=torch.int64),
            torch.tensor([[1.0, 2.0]]),
            (2, 2, 2),
        )
        hyb_b = torch.sparse_coo_tensor(
            torch.tensor([[1], [1]], dtype=torch.int64),
            torch.tensor([[3.0, 4.0]]),
            (2, 2, 2),
        )
        hyb_a += hyb_b
        assert hyb_a._nnz() == 2
        assert tuple(hyb_a.values().shape) == (2, 2)
        np.testing.assert_allclose(hyb_a.values().numpy(), [[1.0, 2.0], [3.0, 4.0]])

        uncoal_hyb = torch.sparse_coo_tensor(
            torch.tensor([[1, 0, 1], [1, 0, 1]], dtype=torch.int64),
            torch.tensor([[1.0, 2.0], [0.0, 0.0], [-1.0, -2.0]]),
            (2, 2, 2),
        ).coalesce()
        assert uncoal_hyb._nnz() == 2
        np.testing.assert_allclose(uncoal_hyb.values().numpy(), [[0.0, 0.0], [0.0, 0.0]])

        # Adding an empty COO preserves uncoalesced state and duplicate nnz
        uncoal = torch.sparse_coo_tensor(
            torch.tensor([[0, 0]], dtype=torch.int64),
            torch.tensor([1.0, 2.0]),
            (1,),
        )
        empty_1d = torch.sparse_coo_tensor(
            torch.empty((1, 0), dtype=torch.int64),
            torch.empty((0,)),
            (1,),
        )
        uncoal += empty_1d
        assert uncoal._nnz() == 2
        assert uncoal.is_coalesced() is False
        np.testing.assert_allclose(uncoal.to_dense().numpy(), [3.0])

        # Uncoalesced two-pointer merge matches PyTorch non-associative and dtype rules
        big_a = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([1e20], dtype=torch.float32),
            (1,),
        )
        big_b = torch.sparse_coo_tensor(
            torch.tensor([[0, 0]], dtype=torch.int64),
            torch.tensor([-1e20, 1.0], dtype=torch.float32),
            (1,),
        )
        big_a += big_b
        assert big_a._nnz() == 2
        assert big_a.is_coalesced() is False
        with pytest.raises(RuntimeError, match="uncoalesced"):
            big_a.values()
        np.testing.assert_array_equal(big_a.to_dense().numpy(), [1.0])

        big_c = torch.sparse_coo_tensor(
            torch.tensor([[0, 0]], dtype=torch.int64),
            torch.tensor([1e20, -1e20], dtype=torch.float32),
            (1,),
        )
        big_d = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([1.0], dtype=torch.float32),
            (1,),
        )
        big_c += big_d
        assert big_c._nnz() == 2
        assert big_c.is_coalesced() is False
        np.testing.assert_array_equal(big_c.to_dense().numpy(), [0.0])

        # In-place dtype preservation and widening/narrowing rejection
        i32_a = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
            (1,),
        )
        i8_b = torch.sparse_coo_tensor(
            torch.tensor([[0, 0]], dtype=torch.int64),
            torch.tensor([100, 100], dtype=torch.int8),
            (1,),
        )
        i32_a += i8_b
        assert i32_a.dtype == torch.int32
        np.testing.assert_array_equal(i32_a.to_dense().numpy(), [201])

        f32_a = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([1e10], dtype=torch.float32),
            (1,),
        )
        f64_b = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([-9999999999.0], dtype=torch.float64),
            (1,),
        )
        f32_a += f64_b
        assert f32_a.dtype == torch.float32
        np.testing.assert_allclose(f32_a.to_dense().numpy(), [1.0])

        f16_a = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([2048.0], dtype=torch.float16),
            (1,),
        )
        f32_b = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([-2047.5], dtype=torch.float32),
            (1,),
        )
        f16_a += f32_b
        assert f16_a.dtype == torch.float16
        np.testing.assert_allclose(f16_a.to_dense().numpy(), [0.5])

        with pytest.raises(RuntimeError, match="Can't convert result type Float to output Int in add operation"):
            i32_a += f32_a

        # Shared core promotion handles complex64 + float64 -> complex128
        from jittor.compat.torch.installers.core import _promote_pair
        from jittor.compat.torch.installers.numerical.sparse import _check_sparse_inplace_dtype

        assert _promote_pair("complex64", "float64") == "complex128"
        assert _promote_pair("float64", "complex64") == "complex128"
        _check_sparse_inplace_dtype("complex64", "float64")
        with pytest.raises(RuntimeError, match="Can't convert result type ComplexDouble to output Double in add operation"):
            _check_sparse_inplace_dtype("float64", "complex64")

        # Empty LHS += non-empty RHS clones indices/values AND keeps to_dense() live
        src_b = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([5.0], dtype=torch.float32),
            (2,),
        ).coalesce()
        dst_empty = torch.sparse_coo_tensor(
            torch.empty((1, 0), dtype=torch.int64),
            torch.empty((0,), dtype=torch.float32),
            (2,),
        ).coalesce()
        dst_empty += src_b
        src_b.indices().fill_(1)
        src_b.values().fill_(99.0)
        assert int(dst_empty.indices()[0, 0].item()) == 0
        np.testing.assert_allclose(dst_empty.values().numpy(), [5.0])
        np.testing.assert_allclose(dst_empty.to_dense().numpy(), [5.0, 0.0])
        dst_empty.values().fill_(7.0)
        np.testing.assert_allclose(dst_empty.to_dense().numpy(), [7.0, 0.0])
        dst_empty.indices().fill_(1)
        np.testing.assert_allclose(dst_empty.to_dense().numpy(), [0.0, 7.0])

        # coalesce() on an uncoalesced tensor clones storage even when already sorted/unique
        sorted_uncoal = torch.sparse_coo_tensor(
            torch.tensor([[0, 1]], dtype=torch.int64),
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            (3,),
        )
        assert sorted_uncoal.is_coalesced() is False
        coal_copy = sorted_uncoal.coalesce()
        coal_copy.values().fill_(7.0)
        coal_copy.indices().copy_(torch.tensor([[1, 2]], dtype=torch.int64))
        np.testing.assert_allclose(sorted_uncoal.to_dense().numpy(), [1.0, 2.0, 0.0])
        np.testing.assert_allclose(coal_copy.to_dense().numpy(), [0.0, 7.0, 7.0])
        # Corrupting coalesced indices to duplicates must fail invariant revalidation when enabled
        coal_copy.indices().fill_(2)
        with pytest.raises(RuntimeError, match="duplicate coordinates"):
            coal_copy.to_dense()
        with inv(False):
            np.testing.assert_allclose(coal_copy.to_dense().numpy(), [0.0, 0.0, 14.0])

        single_uncoal = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([3.0], dtype=torch.float32),
            (2,),
            is_coalesced=False,
        )
        single_coal = single_uncoal.coalesce()
        single_coal.values().fill_(9.0)
        np.testing.assert_allclose(single_uncoal.to_dense().numpy(), [3.0, 0.0])
        np.testing.assert_allclose(single_coal.to_dense().numpy(), [9.0, 0.0])

        # PyTorch CPU rejects non-empty COO += when promoted dtype is bool or float16
        b_a = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([True], dtype=torch.bool),
            (1,),
        )
        b_b = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([True], dtype=torch.bool),
            (1,),
        )
        with pytest.raises(NotImplementedError, match='"cadd_sparse" not implemented for \'Bool\''):
            b_a += b_b
        empty_b = torch.sparse_coo_tensor(
            torch.empty((1, 0), dtype=torch.int64),
            torch.empty((0,), dtype=torch.bool),
            (1,),
        )
        with pytest.raises(RuntimeError, match="result type Long can't be cast to the desired output type Bool"):
            empty_b += b_b
        h_a = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([1.0], dtype=torch.float16),
            (1,),
        )
        h_b = torch.sparse_coo_tensor(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([2.0], dtype=torch.float16),
            (1,),
        )
        with pytest.raises(NotImplementedError, match='"cadd_sparse" not implemented for \'Half\''):
            h_a += h_b

    # Out-of-bounds and negative indices rejected
    with pytest.raises(RuntimeError, match="index|bound"):
        with inv():
            torch.sparse_coo_tensor(
                torch.tensor([[5], [5]], dtype=torch.int64),
                torch.tensor([1.0]),
                (2, 2),
            )
    with pytest.raises(RuntimeError, match="index|bound"):
        with inv():
            torch.sparse_coo_tensor(
                torch.tensor([[-1], [0]], dtype=torch.int64),
                torch.tensor([1.0]),
                (2, 2),
            )

    # Constructed outside context -> allowed, then caught at to_dense() under context
    invalid = torch.sparse_coo_tensor(
        torch.tensor([[10], [10]], dtype=torch.int64),
        torch.tensor([1.0]),
        (2, 2),
    )
    assert invalid.is_sparse
    with pytest.raises(RuntimeError, match="index|bound"):
        with inv():
            invalid.to_dense()


def test_check_sparse_tensor_invariants_csr_strict_ordering_and_hybrid():
    inv = torch.sparse.check_sparse_tensor_invariants
    with inv():
        # Valid 2-D CSR with shared column across different rows
        csr = torch.sparse_csr_tensor(
            torch.tensor([0, 1, 2], dtype=torch.int64),
            torch.tensor([1, 1], dtype=torch.int64),
            torch.tensor([3.0, 4.0]),
            size=(2, 2),
        )
        np.testing.assert_allclose(csr.to_dense().numpy(), [[0.0, 3.0], [0.0, 4.0]])

        # Valid hybrid CSR (dense tail D=2) and _nnz()
        hybrid = torch.sparse_csr_tensor(
            torch.tensor([0, 1, 2], dtype=torch.int64),
            torch.tensor([0, 1], dtype=torch.int64),
            torch.tensor([[1.0, 2.0, 5.0], [3.0, 4.0, 6.0]]),
            size=(2, 2, 3),
        )
        assert tuple(hybrid.shape) == (2, 2, 3)
        assert hybrid._nnz() == 2
        np.testing.assert_allclose(
            hybrid.to_dense().numpy(),
            [[[1.0, 2.0, 5.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [3.0, 4.0, 6.0]]],
        )

        # Valid empty CSR (nnz=0)
        empty_csr = torch.sparse_csr_tensor(
            torch.tensor([0, 0], dtype=torch.int64),
            torch.empty((0,), dtype=torch.int64),
            torch.empty((0,)),
            size=(1, 2),
        )
        assert empty_csr._nnz() == 0
        np.testing.assert_allclose(empty_csr.to_dense().numpy(), [[0.0, 0.0]])

        # Valid 0-batch CSR
        empty_batch = torch.sparse_csr_tensor(
            torch.empty((0, 3), dtype=torch.int64),
            torch.empty((0, 1), dtype=torch.int64),
            torch.empty((0, 1)),
            size=(0, 2, 2),
        )
        assert tuple(empty_batch.shape) == (0, 2, 2)

    # Float CSR indices must be rejected (not silently cast to int64)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        with inv():
            torch.sparse_csr_tensor(
                torch.tensor([0.0, 1.0]),
                torch.tensor([0.0]),
                torch.ones((1,)),
                size=(1, 2),
            )

    # Unsorted columns within a row rejected
    with pytest.raises(RuntimeError, match="strictly increasing"):
        with inv():
            torch.sparse_csr_tensor(
                torch.tensor([0, 2], dtype=torch.int64),
                torch.tensor([1, 0], dtype=torch.int64),
                torch.tensor([1.0, 2.0]),
                size=(1, 2),
            )
    # Duplicate columns within a row rejected
    with pytest.raises(RuntimeError, match="strictly increasing"):
        with inv():
            torch.sparse_csr_tensor(
                torch.tensor([0, 2], dtype=torch.int64),
                torch.tensor([0, 0], dtype=torch.int64),
                torch.tensor([1.0, 2.0]),
                size=(1, 2),
            )
    # Mismatched crow/col index dtypes rejected
    with pytest.raises(RuntimeError, match="same dtype"):
        with inv():
            torch.sparse_csr_tensor(
                torch.tensor([0, 1], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([1.0]),
                size=(1, 2),
            )
    # Wrong hybrid dense tail rejected
    with pytest.raises(RuntimeError, match="values shape"):
        with inv():
            torch.sparse_csr_tensor(
                torch.tensor([0, 1], dtype=torch.int64),
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([[1.0, 2.0, 3.0]]),
                size=(1, 2, 2),
            )
    # Non-monotonic crow_indices rejected
    with pytest.raises(RuntimeError, match="crow_indices"):
        with inv():
            torch.sparse_csr_tensor(
                torch.tensor([0, 2, 1], dtype=torch.int64),
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([1.0]),
                size=(2, 2),
            )
    # Out-of-bounds col_indices rejected
    with pytest.raises(RuntimeError, match="col_indices"):
        with inv():
            torch.sparse_csr_tensor(
                torch.tensor([0, 1, 1], dtype=torch.int64),
                torch.tensor([5], dtype=torch.int64),
                torch.tensor([1.0]),
                size=(2, 2),
            )


# ---------------------------------------------------------------------------
# _DeviceProps.shared_memory_per_block_optin
# ---------------------------------------------------------------------------

def test_device_props_shared_memory_per_block_optin_queries_driver(monkeypatch):
    calls = []
    available = [False]

    def fake_get_dev(ptr, ordinal):
        calls.append(("dev", ordinal))
        if ordinal == 99:
            return 101
        ptr._obj.value = ordinal + 100
        return 0

    def fake_get_attr(ptr, attr, dev):
        calls.append(("attr", attr, dev.value))
        values = {8: 49152, 81: 102400, 97: 101376}
        if attr in values:
            ptr._obj.value = values[attr]
            return 0
        return 1

    driver = SimpleNamespace(cuDeviceGet=fake_get_dev, cuDeviceGetAttribute=fake_get_attr)
    monkeypatch.setattr(
        cuda_api,
        "_cuda_driver",
        lambda: (driver, ctypes) if available[0] else (None, None),
    )
    monkeypatch.setattr(cuda_api, "_cuda_props_cache", {})

    # Driver temporarily absent -> returns fallback WITHOUT poisoning cache
    assert cuda_api._cuda_max_shared_memory_per_block_optin(2) == 49152
    available[0] = True
    assert cuda_api._cuda_max_shared_memory_per_block_optin(2) == 101376
    assert ("attr", 97, 102) in calls

    # Invalid ordinal rejected at public get_device_properties entry too
    with pytest.raises(RuntimeError, match="cuDeviceGet"):
        cuda_api._cuda_max_shared_memory_per_block_optin(99)
    for bad in (-1, True, 1 << 32):
        with pytest.raises(ValueError, match="Invalid CUDA device ordinal"):
            cuda_api._cuda_max_shared_memory_per_block_optin(bad)
        with pytest.raises(AssertionError, match="Invalid device id"):
            torch.cuda.get_device_properties(bad)


def test_cuda_driver_checks_cuinit_return_code(monkeypatch):
    calls = []

    def fake_cdll(name):
        if name == "libcuda.so.1":
            return SimpleNamespace(cuInit=lambda flags: calls.append((name, flags)) or 100)
        return SimpleNamespace(cuInit=lambda flags: calls.append((name, flags)) or 0)

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    lib, ct = cuda_api._cuda_driver()
    assert lib is not None and ct is ctypes
    assert calls == [("libcuda.so.1", 0), ("libcuda.so", 0)]


@pytest.mark.cuda
def test_cuda_device_props_optin_shared_memory_positive():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    props = torch.cuda.get_device_properties(0)
    assert isinstance(props.shared_memory_per_block_optin, int)
    assert props.shared_memory_per_block_optin >= props.shared_memory_per_block >= 49152


# ---------------------------------------------------------------------------
# nn.Module.modules() lazy iterator & custom named_modules delegation
# ---------------------------------------------------------------------------

def test_module_modules_returns_fresh_iterator_and_delegates_custom_named_modules():
    shared = nn.ReLU()
    inner = nn.Sequential(nn.Linear(2, 2), shared)
    root = nn.Sequential(inner, shared)

    it = root.modules()
    assert iter(it) is it
    assert next(it) is root
    assert next(it) is inner
    rest = list(it)
    assert rest == [inner[0], shared]
    with pytest.raises(StopIteration):
        next(it)

    assert list(root.modules()) == [root, inner, inner[0], shared]
    assert list(root.modules()) == [mod for _, mod in root.named_modules()]

    # Submodule overriding named_modules() must be respected by root.modules()
    extra = nn.ReLU()

    class CustomSub(nn.Module):
        def named_modules(self, memo=None, prefix="", remove_duplicate=True):
            if memo is None:
                memo = set()
            if not remove_duplicate or self not in memo:
                if remove_duplicate:
                    memo.add(self)
                yield prefix, self
            if not remove_duplicate or extra not in memo:
                if remove_duplicate:
                    memo.add(extra)
                yield (prefix + ".extra" if prefix else "extra"), extra

    parent = nn.Module()
    parent.sub = CustomSub()
    assert list(parent.modules()) == [parent, parent.sub, extra]
    assert [n for n, _ in parent.named_modules()] == ["", "sub", "sub.extra"]

    # Exceptions raised inside a custom named_modules generator must propagate
    # without retrying the generator.
    failing_calls = 0

    class FailingSub(nn.Module):
        def named_modules(self, memo=None, prefix="", remove_duplicate=True):
            nonlocal failing_calls
            failing_calls += 1
            yield prefix, self
            raise ValueError("custom generator boom")

    failing_parent = nn.Module()
    failing_parent.bad = FailingSub()
    with pytest.raises(ValueError, match="custom generator boom"):
        list(failing_parent.modules())
    assert failing_calls == 1


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_baddbmm_inplace_detects_post_forward_operand_mutation(device, dtype):
    # P1-1: Independent operands saved for backward must retain version checks
    # against direct mutations and mutations through detached aliases.
    for mutate_batch1 in (False, True):
        for via_detach in (False, True):
            a = torch.ones((1, 2, 2), dtype=dtype, device=device, requires_grad=not mutate_batch1)
            b = torch.ones((1, 2, 2), dtype=dtype, device=device, requires_grad=mutate_batch1)
            dst = torch.zeros((1, 2, 2), dtype=dtype, device=device)
            a.sync()
            b.sync()
            mut_target = a if mutate_batch1 else b
            alias = mut_target.detach() if via_detach else mut_target
            dst.baddbmm_(a, b)
            alias.add_(1.0)
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                dst.sum().backward()


@pytest.mark.parametrize("device", _devices())
def test_disjoint_strided_views_allowed_by_square_out_and_bitwise_inplace(device):
    # P1-2: Exact disjointness check accepts disjoint strided views such as
    # buf[3:10:3] ({3, 6, 9}) vs buf[0:6:2] ({0, 2, 4}), while still rejecting overlap.
    buf = torch.arange(10, dtype=torch.float32, device=device)
    torch.square(buf[3:10:3], out=buf[0:6:2])
    expected = np.array([9.0, 1.0, 36.0, 3.0, 81.0, 5.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float32)
    np.testing.assert_allclose(buf.cpu().numpy(), expected, atol=0)

    ibuf = torch.arange(10, dtype=torch.int32, device=device)
    ibuf[0:6:2].bitwise_or_(ibuf[3:10:3])
    np.testing.assert_array_equal(
        ibuf.cpu().numpy(),
        np.array([0 | 3, 1, 2 | 6, 3, 4 | 9, 5, 6, 7, 8, 9], dtype=np.int32),
    )

    # Truly overlapping strided views ({2, 4, 6} vs {3, 6, 9}, sharing index 6) still rejected.
    obuf = torch.arange(10, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="single memory location"):
        torch.square(obuf[3:10:3], out=obuf[2:8:2])


@pytest.mark.parametrize("device", _devices())
def test_bitwise_shift_inplace_ops_signed_unsigned_broadcast_and_bounds(device):
    # P1-3: bitwise_left_shift_ and bitwise_right_shift_ across signed/unsigned,
    # scalars, broadcast tensors, shift counts >= bitwidth, and error guards.
    x = torch.tensor([1, -2, 7, -8], dtype=torch.int32, device=device)
    ptr = x.data_ptr()
    ret = x.bitwise_left_shift_(2)
    assert ret is x and x.data_ptr() == ptr
    np.testing.assert_array_equal(x.cpu().numpy(), np.array([4, -8, 28, -32], dtype=np.int32))

    x.bitwise_right_shift_(1)
    assert x.data_ptr() == ptr
    np.testing.assert_array_equal(x.cpu().numpy(), np.array([2, -4, 14, -16], dtype=np.int32))

    # Signed vs unsigned right shift and >= bitwidth handling
    s8 = torch.tensor([-128, -1, 64, 127], dtype=torch.int8, device=device)
    s8.bitwise_right_shift_(torch.tensor([1, 8, 2, 10], dtype=torch.int8, device=device))
    np.testing.assert_array_equal(s8.cpu().numpy(), np.array([-64, -1, 16, 0], dtype=np.int8))

    u8 = torch.tensor([0x80, 0xFF, 0x01, 0x40], dtype=torch.uint8, device=device)
    u8.bitwise_right_shift_(torch.tensor([1, 8, 0, 2], dtype=torch.uint8, device=device))
    np.testing.assert_array_equal(u8.cpu().numpy(), np.array([0x40, 0x00, 0x01, 0x10], dtype=np.uint8))

    u8_l = torch.tensor([1, 0x80, 3], dtype=torch.uint8, device=device)
    u8_l.bitwise_left_shift_(torch.tensor([1, 1, 8], dtype=torch.uint8, device=device))
    np.testing.assert_array_equal(u8_l.cpu().numpy(), np.array([2, 0, 0], dtype=np.uint8))

    # Broadcast shift counts and 2D target
    mat = torch.tensor([[1, 2], [4, 8]], dtype=torch.int64, device=device)
    mat.bitwise_left_shift_(torch.tensor([1, 2], dtype=torch.int32, device=device))
    np.testing.assert_array_equal(mat.cpu().numpy(), np.array([[2, 8], [8, 32]], dtype=np.int64))

    # Bool rejected for shift ops
    with pytest.raises(NotImplementedError):
        torch.tensor([True, False], device=device).bitwise_left_shift_(1)
    with pytest.raises(NotImplementedError):
        torch.tensor([True, False], device=device).bitwise_right_shift_(1)

    # Overlapping views ({2, 4, 6} vs {3, 6, 9}, sharing index 6) rejected
    sbuf = torch.arange(10, dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="single memory location"):
        sbuf[2:8:2].bitwise_left_shift_(sbuf[3:10:3])


@pytest.mark.parametrize("device", _devices())
def test_scalar_expand_strides_consistent_before_and_after_sync(device):
    # P1-4: 0-D scalar expand strides match between lazy (Python) and materialized (C++) paths.
    for target_shape, expected_stride in (
        ((4, 1), (0, 1)),
        ((4, 1, 1), (0, 1, 1)),
        ((1, 4, 1), (0, 0, 1)),
    ):
        s_lazy = torch.tensor(5.0, dtype=torch.float32, device=device) + 0.0
        e_lazy = s_lazy.expand(*target_shape)
        assert e_lazy.stride() == expected_stride
        v_lazy = e_lazy.view(torch.int32)
        assert v_lazy.shape == target_shape

        s_mat = torch.tensor(5.0, dtype=torch.float32, device=device) + 0.0
        s_mat.sync()
        e_mat = s_mat.expand(*target_shape)
        assert e_mat.stride() == expected_stride
        v_mat = e_mat.view(torch.int32)
        assert v_mat.shape == target_shape
        np.testing.assert_array_equal(v_lazy.cpu().numpy(), v_mat.cpu().numpy())


def test_cuda_device_string_syntax_validation():
    # P2-6: Malformed CUDA device strings must raise ValueError instead of resolving to current_device().
    for bad in ("cuda:bogus", "cuda:", "cuda:-1", "cuda:0:1", "bogus", "meta"):
        with pytest.raises(ValueError):
            cuda_api._cuda_device_index(bad)
        with pytest.raises(ValueError):
            torch.cuda.get_device_properties(bad)
    for bad in (-1, True):
        with pytest.raises(ValueError):
            cuda_api._cuda_device_index(bad)
        with pytest.raises(AssertionError, match="Invalid device id"):
            torch.cuda.get_device_properties(bad)
    assert cuda_api._cuda_device_index("cuda:0") == 0
    assert cuda_api._cuda_device_index("cuda") == torch.cuda.current_device()


@pytest.mark.parametrize("device", _devices())
def test_mixed_width_overlap_guard_both_directions(device):
    # P1-1 regression: _1d_linear_disjoint must use d_elem vs s_elem in the right direction.
    from jittor.compat.torch.installers.core import (
        _1d_linear_disjoint,
        _strided_spans_proven_disjoint,
        _strided_spans_proven_disjoint_exact,
    )

    # Direct solver unit checks in both directions (wide dst vs narrow src, and narrow dst vs wide src).
    # dst bytes {0,1,2,3, 8,9,10,11}, src bytes {1, 9} -> overlapping!
    assert _1d_linear_disjoint(0, 8, 2, 4, 1, 8, 2, 1) is False
    # dst bytes {1, 9}, src bytes {0,1,2,3, 8,9,10,11} -> overlapping!
    assert _1d_linear_disjoint(1, 8, 2, 1, 0, 8, 2, 4) is False
    # dst bytes {0,1,2,3, 8,9,10,11}, src bytes {5, 13} -> disjoint!
    assert _1d_linear_disjoint(0, 8, 2, 4, 5, 8, 2, 1) is True
    # dst bytes {5, 13}, src bytes {0,1,2,3, 8,9,10,11} -> disjoint!
    assert _1d_linear_disjoint(5, 8, 2, 1, 0, 8, 2, 4) is True

    # Real tensor reinterpretation via view(torch.uint8) in both directions.
    raw = torch.arange(16, dtype=torch.uint8, device=device)
    wide = raw.view(torch.int32)[::2]          # bytes {0..3, 8..11}
    narrow_hit = raw[1::8]                     # bytes {1, 9}
    narrow_miss = raw[5::8]                    # bytes {5, 13}

    # Wide dst vs narrow overlapping src must be rejected.
    with pytest.raises(RuntimeError, match="single memory location"):
        wide.bitwise_or_(narrow_hit)
    # Narrow dst vs wide overlapping src must be rejected.
    with pytest.raises(RuntimeError, match="single memory location"):
        torch.square(wide, out=narrow_hit)
    # Disjoint mixed-width views must be allowed in both directions.
    wide.bitwise_or_(narrow_miss)
    assert _strided_spans_proven_disjoint_exact(
        0, (2,), (2,), 4, 5, (2,), (8,), 1, 0, 12, 5, 14
    ) is True
    torch.square(narrow_miss, out=wide)


def test_sparse_coo_inplace_add_large_shape_lazy_without_dense():
    # P1-2 regression: sparse COO += and coalesce() must stay lazy without materializing dense.
    huge_shape = (100_000, 100_000, 4)  # 40B elements (~160 GB if dense!)
    a = torch.sparse_coo_tensor(
        torch.tensor([[0, 99_999], [1, 99_998]], dtype=torch.int64),
        torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32),
        huge_shape,
    ).coalesce()
    b = torch.sparse_coo_tensor(
        torch.tensor([[99_999, 50_000], [99_998, 50_000]], dtype=torch.int64),
        torch.tensor([[1.5, 0.5, -1.0, 2.0], [9.0, 8.0, 7.0, 6.0]], dtype=torch.float32),
        huge_shape,
    ).coalesce()
    assert a._dense is None and b._dense is None
    a += b
    assert a._dense is None
    assert tuple(a.shape) == huge_shape
    assert a.is_coalesced() is True
    assert a._nnz() == 3
    np.testing.assert_array_equal(a.indices().numpy(), [[0, 50_000, 99_999], [1, 50_000, 99_998]])
    np.testing.assert_allclose(
        a.values().numpy(),
        [[1.0, 2.0, 3.0, 4.0], [9.0, 8.0, 7.0, 6.0], [6.5, 6.5, 6.0, 10.0]],
    )
    # Also test 2-D huge sparse_array path + empty LHS += huge RHS
    empty_huge = torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.int64),
        torch.empty((0, 4), dtype=torch.float32),
        huge_shape,
    ).coalesce()
    empty_huge += b
    assert empty_huge._dense is None
    assert empty_huge._nnz() == 2


@pytest.mark.parametrize("device", _devices())
def test_sparse_coo_and_csr_execution_on_cpu_and_cuda(device):
    # P2-4 regression: exercise COO/CSR ops on both CPU and CUDA and assert device residency.
    inv = torch.sparse.check_sparse_tensor_invariants
    dev_type = "cuda" if device == "cuda" else "cpu"
    with inv():
        # Hybrid CSR on target device
        csr = torch.sparse_csr_tensor(
            torch.tensor([0, 1, 2], dtype=torch.int64, device=device),
            torch.tensor([0, 1], dtype=torch.int64, device=device),
            torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device),
            size=(2, 2, 2),
        )
        csr_dense = csr.to_dense()
        assert csr_dense.device.type == dev_type
        np.testing.assert_allclose(
            csr_dense.cpu().numpy(),
            [[[1.0, 2.0], [0.0, 0.0]], [[0.0, 0.0], [3.0, 4.0]]],
        )

        # Duplicate COO reduction & coalesce on target device
        dup = torch.sparse_coo_tensor(
            torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.int64, device=device),
            torch.tensor([2.5, 1.0, 3.5], dtype=torch.float32, device=device),
            (2, 2),
        )
        coal = dup.coalesce()
        assert coal.device.type == dev_type
        assert coal.values().device.type == dev_type
        assert coal.indices().device.type == dev_type
        np.testing.assert_allclose(coal.to_dense().cpu().numpy(), [[0.0, 1.0], [6.0, 0.0]])

        # Empty COO on target device
        empty_coo = torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            (2, 3),
        )
        empty_dense = empty_coo.to_dense()
        assert empty_dense.device.type == dev_type
        np.testing.assert_allclose(empty_dense.cpu().numpy(), np.zeros((2, 3), dtype=np.float32))

        # Mixed-dtype COO += on target device (float32 += int32, keeping float32 on device)
        lhs = torch.sparse_coo_tensor(
            torch.tensor([[0, 1]], dtype=torch.int64, device=device),
            torch.tensor([1.5, 2.5], dtype=torch.float32, device=device),
            (3,),
        ).coalesce()
        rhs = torch.sparse_coo_tensor(
            torch.tensor([[1, 2]], dtype=torch.int64, device=device),
            torch.tensor([4, 5], dtype=torch.int32, device=device),
            (3,),
        ).coalesce()
        lhs += rhs
        assert lhs._dense is None
        assert lhs.device.type == dev_type
        assert lhs.dtype == torch.float32
        out_dense = lhs.to_dense()
        assert out_dense.device.type == dev_type
        np.testing.assert_allclose(out_dense.cpu().numpy(), [1.5, 6.5, 5.0])

def test_sparse_coo_iadd_rejects_device_mismatch_without_mutating_destination():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for cross-device sparse += check")

    # Empty CPU destination += non-empty CUDA RHS must raise and keep CPU destination intact
    lhs_empty_cpu = torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.int64, device="cpu"),
        torch.empty((0,), dtype=torch.float32, device="cpu"),
        size=(3, 4),
    )
    rhs_cuda = torch.sparse_coo_tensor(
        torch.tensor([[0, 2], [1, 3]], dtype=torch.int64, device="cuda"),
        torch.tensor([1.5, -2.0], dtype=torch.float32, device="cuda"),
        size=(3, 4),
    )
    with pytest.raises(RuntimeError, match="same device"):
        lhs_empty_cpu += rhs_cuda
    assert lhs_empty_cpu.device.type == "cpu"
    assert lhs_empty_cpu._nnz() == 0
    np.testing.assert_array_equal(lhs_empty_cpu.to_dense().numpy(), np.zeros((3, 4), dtype=np.float32))

    # Empty CUDA destination += non-empty CPU RHS
    lhs_empty_cuda = torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.int64, device="cuda"),
        torch.empty((0,), dtype=torch.float32, device="cuda"),
        size=(3, 4),
    )
    rhs_cpu = torch.sparse_coo_tensor(
        torch.tensor([[1], [2]], dtype=torch.int64, device="cpu"),
        torch.tensor([4.0], dtype=torch.float32, device="cpu"),
        size=(3, 4),
    )
    with pytest.raises(RuntimeError, match="same device"):
        lhs_empty_cuda += rhs_cpu
    assert lhs_empty_cuda.device.type == "cuda"
    assert lhs_empty_cuda._nnz() == 0

    # Non-empty CPU destination += empty CUDA RHS must also reject
    lhs_cpu = torch.sparse_coo_tensor(
        torch.tensor([[0], [1]], dtype=torch.int64, device="cpu"),
        torch.tensor([7.0], dtype=torch.float32, device="cpu"),
        size=(3, 4),
    )
    with pytest.raises(RuntimeError, match="same device"):
        lhs_cpu += lhs_empty_cuda
    assert lhs_cpu.device.type == "cpu"
    assert lhs_cpu._nnz() == 1
    assert float(lhs_cpu.to_dense()[0, 1].item()) == 7.0


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_sparse_coo_2d_scalar_iadd_stays_lazy_and_works_with_sparse_mm(device):
    # Large 2-D scalar COO (100_000 x 100_000 = 40 GB if dense!) must stay lazy through +=
    big_a = torch.sparse_coo_tensor(
        torch.tensor([[0, 99999], [1, 99998]], dtype=torch.int64, device=device),
        torch.tensor([1.5, 2.5], dtype=torch.float32, device=device),
        size=(100000, 100000),
    )
    big_b = torch.sparse_coo_tensor(
        torch.tensor([[0, 50000], [1, 50000]], dtype=torch.int64, device=device),
        torch.tensor([0.5, -3.0], dtype=torch.float32, device=device),
        size=(100000, 100000),
    )
    big_a += big_b
    assert big_a._dense is None
    c = big_a.coalesce()
    assert c._dense is None
    assert c.device.type == device
    assert c._nnz() == 3

    # 2-D scalar COO += COO must seamlessly feed torch.sparse.mm() (both non-empty and empty-lhs)
    rhs_dense = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
        dtype=torch.float32,
        device=device,
    )
    a = torch.sparse_coo_tensor(
        torch.tensor([[0, 1], [1, 3]], dtype=torch.int64, device=device),
        torch.tensor([2.0, -1.0], dtype=torch.float32, device=device),
        size=(3, 4),
    )
    b = torch.sparse_coo_tensor(
        torch.tensor([[0, 2], [1, 0]], dtype=torch.int64, device=device),
        torch.tensor([0.5, 3.0], dtype=torch.float32, device=device),
        size=(3, 4),
    )
    a += b
    got = torch.sparse.mm(a, rhs_dense)
    expected = torch.matmul(a.to_dense(), rhs_dense)
    assert got.device.type == device
    np.testing.assert_allclose(got.cpu().numpy(), expected.cpu().numpy(), rtol=1e-5, atol=1e-5)

    # Also after empty LHS += non-empty RHS
    e = torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.int64, device=device),
        torch.empty((0,), dtype=torch.float32, device=device),
        size=(3, 4),
    )
    e += b
    got_e = torch.sparse.mm(e, rhs_dense)
    expected_e = torch.matmul(b.to_dense(), rhs_dense)
    assert got_e.device.type == device
    np.testing.assert_allclose(got_e.cpu().numpy(), expected_e.cpu().numpy(), rtol=1e-5, atol=1e-5)
