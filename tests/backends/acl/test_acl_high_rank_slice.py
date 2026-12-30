"""Ascend NPU regression tests for high-rank (>8-D) and 8-D stepped-tail basic slicing."""

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from tests._helpers import capability as _test_capability


def _require_acl():
    if not _test_capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")


def _acl_supports_bfloat16():
    from jittor.backends.acl.kernels._soc import supports_bfloat16

    return bool(supports_bfloat16())


def _check_slice_fwd_bwd(arr, slices, *, atol=1e-5, check_grad=True):
    expected = arr[slices]
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(arr)
        y = x[slices]
        np.testing.assert_allclose(y.numpy(), expected, atol=atol)
        assert tuple(int(s) for s in y.shape) == expected.shape

        if check_grad and expected.size > 0:
            weights = np.linspace(0.25, 1.75, expected.size, dtype=np.float32).reshape(expected.shape)
            weights_cast = weights.astype(arr.dtype)
            # Flatten before elementwise multiply/sum to avoid CANN >8-D ReduceSum limits
            # unrelated to SliceV2.
            loss = (y.reshape(-1) * jt.array(weights_cast).reshape(-1)).sum()
            grad_x = jt.grad(loss, x)
            ref_grad = np.zeros_like(arr)
            ref_grad[slices] = weights_cast
            np.testing.assert_allclose(grad_x.numpy(), ref_grad, atol=atol)
            assert tuple(int(s) for s in grad_x.shape) == arr.shape


def test_issue_18164_reproducer():
    _require_acl()
    arr = np.arange(512, dtype=np.float32).reshape((2,) * 9)
    cases = [
        (slice(0, 1),),
        (slice(None), slice(0, 1)),
        (slice(0, 2, 2),),
    ]
    for slices in cases:
        with jt.flag_scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
            y = jt.array(arr)[slices]
            np.testing.assert_allclose(y.numpy(), arr[slices], atol=1e-5)
        _check_slice_fwd_bwd(arr, slices)


@pytest.mark.parametrize(
    "shape,slices",
    [
        ((2,) * 9, (slice(0, 1),)),
        ((2,) * 9, (slice(None), slice(None), slice(1, 2))),
        ((2,) * 9, (slice(0, 2, 2),)),
        ((2,) * 8, (Ellipsis, slice(0, 2, 2))),
        ((2,) * 8, (Ellipsis, 1)),
        ((2,) * 9, (slice(None),) * 4 + (1,)),
        ((2,) * 9, (slice(None),)),
        ((2,) * 8, (slice(0, 2, 2),) * 8),
        ((2,) * 9, (slice(0, 1),) * 9),
        ((2,) * 9, (slice(0, 2, 2),) * 9),
        ((2,) * 12, (slice(0, 1), slice(None), slice(1, 2), slice(None), slice(0, 2, 2),
                     slice(None), slice(None), slice(1, 2), slice(None), slice(0, 1),
                     slice(None), slice(0, 2, 2))),
        ((2,) * 9, (slice(0, 1), slice(None), slice(1, 2), slice(None), slice(0, 1),
                    slice(None), slice(1, 2), slice(None), slice(0, 2, 2))),
        ((2,) * 9, (1, slice(0, 1), Ellipsis, slice(0, 2, 2), 0)),
        ((2,) * 9, (0, 1, 0, 1, 0, 1, 0, 1, 0)),
        ((2,) * 9, (np.int64(1), slice(0, 1), None, Ellipsis, np.int32(0))),
        ((2,) * 9, (None, slice(0, 1), Ellipsis, None)),
        ((2, 1, 1, 1, 1, 1, 1, 1, 1), (slice(None), 0, 0, 0, 0, 0, 0, 0, 0)),
        ((2,) * 9, (slice(None, None, -1), slice(None), slice(1, None, -1), Ellipsis, slice(None, None, -2))),
    ],
    ids=[
        "9d_lead",
        "9d_nonlead",
        "9d_step2",
        "8d_last_step2",
        "8d_last_int",
        "9d_middle_int",
        "9d_full",
        "8d_all_active_step2",
        "9d_all_active",
        "9d_all_active_step2",
        "12d_multiwindow",
        "9d_alternating",
        "9d_mixed",
        "9d_all_int_0d",
        "9d_np_int_none",
        "9d_none_both",
        "9d_squeeze_identity",
        "9d_neg_step",
    ],
)
def test_high_rank_basic_slice_forward_and_grad(shape, slices):
    _require_acl()
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    _check_slice_fwd_bwd(arr, slices)


def test_high_rank_noncontiguous_and_broadcast_slices():
    _require_acl()
    arr = np.arange(512, dtype=np.float32).reshape((2,) * 9)
    perm = (1, 0, 2, 3, 4, 5, 6, 7, 8)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        # Transposed 9-D input: both active slice and full identity slice
        x = jt.array(arr)
        xt = x.transpose(perm)
        y = xt[0:1, ..., 0:2:2]
        exp = arr.transpose(perm)[0:1, ..., 0:2:2]
        np.testing.assert_allclose(y.numpy(), exp, atol=1e-5)
        w = np.linspace(0.5, 2.0, exp.size, dtype=np.float32).reshape(exp.shape)
        gx = jt.grad((y.reshape(-1) * jt.array(w).reshape(-1)).sum(), x)
        ref_t = np.zeros_like(arr.transpose(perm))
        ref_t[0:1, ..., 0:2:2] = w
        np.testing.assert_allclose(gx.numpy(), ref_t.transpose(perm), atol=1e-5)

        y_id = xt[:]
        np.testing.assert_allclose(y_id.numpy(), arr.transpose(perm), atol=1e-5)

        # Storage-offset 9-D input
        x_off = jt.array(arr)
        sub = x_off[1:]
        y_off = sub[:, 0:1, ..., 1]
        exp_off = arr[1:][:, 0:1, ..., 1]
        np.testing.assert_allclose(y_off.numpy(), exp_off, atol=1e-5)
        w_off = np.linspace(0.5, 2.0, exp_off.size, dtype=np.float32).reshape(exp_off.shape)
        g_off = jt.grad((y_off.reshape(-1) * jt.array(w_off).reshape(-1)).sum(), x_off)
        ref_off = np.zeros_like(arr)
        ref_off[1:][:, 0:1, ..., 1] = w_off
        np.testing.assert_allclose(g_off.numpy(), ref_off, atol=1e-5)

        # Broadcast 9-D input (forward)
        base_np = np.arange(2, dtype=np.float32).reshape((2,) + (1,) * 8)
        exp_bc = np.broadcast_to(base_np, (2,) * 9)
        bc = jt.array(base_np).expand((2,) * 9)
        np.testing.assert_allclose(bc[0:1, ..., 0:2:2].numpy(), exp_bc[0:1, ..., 0:2:2], atol=1e-5)
        np.testing.assert_allclose(bc[:].numpy(), exp_bc, atol=1e-5)


def test_high_rank_half_dtypes_forward_and_grad():
    _require_acl()
    arr32 = (np.arange(512, dtype=np.float32).reshape((2,) * 9) / 64.0)
    slices = (slice(0, 1), slice(None), slice(1, 2), Ellipsis, slice(0, 2, 2))
    dtypes = ["float16"]
    if _acl_supports_bfloat16():
        dtypes.append("bfloat16")

    exp = arr32[slices]
    w32 = np.linspace(0.25, 1.25, exp.size, dtype=np.float32).reshape(exp.shape)
    ref_grad = np.zeros_like(arr32)
    ref_grad[slices] = w32

    for dtype in dtypes:
        tol = 2e-2 if dtype == "bfloat16" else 5e-3
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            x = jt.array(arr32).cast(dtype)
            y = x[slices]
            np.testing.assert_allclose(y.float().numpy(), exp, atol=tol, rtol=tol)
            loss = (y.reshape(-1) * jt.array(w32).cast(dtype).reshape(-1)).sum()
            gx = jt.grad(loss, x)
            np.testing.assert_allclose(gx.float().numpy(), ref_grad, atol=tol, rtol=tol)


def test_low_rank_negative_step_dtypes():
    _require_acl()
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        for dt in (np.float32, np.int32, np.int64, np.bool_):
            arr = (np.arange(12) % 2).astype(dt) if dt is np.bool_ else np.arange(12, dtype=dt)
            arr = arr.reshape(3, 4)
            x = jt.array(arr)
            np.testing.assert_array_equal(x[::-1, ::-2].numpy(), arr[::-1, ::-2])
            if dt is np.float32:
                w = np.linspace(1.0, 6.0, 6, dtype=np.float32).reshape(3, 2)
                gx = jt.grad((x[::-1, ::-2] * jt.array(w)).sum(), x)
                expected = np.zeros_like(arr)
                expected[::-1, ::-2] = w
                np.testing.assert_allclose(gx.numpy(), expected, atol=1e-5)


def test_empty_high_rank_slice_grad():
    """Verify EmptyBasicSliceACL forward and backward for zero-sized high-rank slices."""
    _require_acl()
    arr = np.arange(512, dtype=np.float32).reshape((2,) * 9)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        for slices in ((slice(0, 0),), (slice(2, 1),), (slice(None), slice(1, 1, -1))):
            x = jt.array(arr)
            y = x[slices]
            expected = arr[slices]
            assert tuple(int(s) for s in y.shape) == expected.shape
            grad_x = jt.grad(y.reshape(-1).sum(), x)
            assert tuple(int(s) for s in grad_x.shape) == arr.shape
            np.testing.assert_array_equal(grad_x.numpy(), np.zeros_like(arr))

        # Zero-sized 9-D input tensor
        z_arr = np.zeros((2, 0, 2, 2, 2, 2, 2, 2, 2), dtype=np.float32)
        zx = jt.array(z_arr)
        zy = zx[0:1]
        assert tuple(int(s) for s in zy.shape) == (1, 0, 2, 2, 2, 2, 2, 2, 2)
        zg = jt.grad(zy.reshape(-1).sum(), zx)
        assert tuple(int(s) for s in zg.shape) == z_arr.shape


def test_high_rank_invalid_slice_errors():
    _require_acl()
    arr = np.zeros((2,) * 9, dtype=np.float32)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(arr)
        with pytest.raises(ValueError):
            _ = x[::0]
        with pytest.raises(IndexError):
            _ = x[2]
        with pytest.raises(IndexError):
            _ = x[-3]
        with pytest.raises(IndexError):
            _ = x[Ellipsis, Ellipsis]
        with pytest.raises(IndexError):
            _ = x[(slice(None),) * 10]


@pytest.mark.parametrize(
    "shape,slices",
    [
        ((2,) * 9, (np.uint64(1), None, Ellipsis)),
        ((2,) * 9, (Ellipsis, None, np.uint8(1))),
        ((2,) * 8, (np.int64(1), None, Ellipsis)),
        ((2,) * 8, (np.uint64(1), None, Ellipsis)),
        ((2,) * 8, (Ellipsis, None, np.uint16(0))),
    ],
    ids=[
        "9d_uint64_none_before_ellipsis",
        "9d_uint8_none_after_ellipsis",
        "8d_int64_none_before_ellipsis",
        "8d_uint64_none_before_ellipsis",
        "8d_uint16_none_after_ellipsis",
    ],
)
def test_numpy_integer_indices_with_none_grad_and_nograd(shape, slices):
    """Cover signed/unsigned NumPy integer canonicalization across 8-D and 9-D."""
    _require_acl()
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    _check_slice_fwd_bwd(arr, slices)
    with jt.flag_scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        y = jt.array(arr)[slices]
        np.testing.assert_allclose(y.numpy(), arr[slices], atol=1e-5)
        assert tuple(int(s) for s in y.shape) == arr[slices].shape


def test_staged_inference_reaches_planner_under_no_grad():
    """Verify high_rank_slice_acl works under jt.no_grad() when bypassing view fast-path."""
    _require_acl()
    shape = (2,) * 7 + (3, 7)
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    cases = [
        (slice(None, None, -1), Ellipsis, slice(6, 0, -2)),
        (np.uint64(1), slice(0, 1), Ellipsis, slice(5, 0, -2)),
    ]
    with jt.flag_scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array(arr)
        for slices in cases:
            y = x[slices]
            np.testing.assert_allclose(y.numpy(), arr[slices], atol=1e-5)
            assert tuple(int(s) for s in y.shape) == arr[slices].shape


def test_nondegenerate_high_rank_negative_stride_and_transposed_grad():
    """Exercise multi-element negative strides and ordering in both forward and backward."""
    _require_acl()
    shape = (2,) * 7 + (3, 7)
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    slices = (slice(None, None, -1), Ellipsis, slice(6, 0, -2))
    _check_slice_fwd_bwd(arr, slices)

    # Same slice on a transposed 9-D input (swap last two non-trivial axes)
    perm = (0, 1, 2, 3, 4, 5, 6, 8, 7)
    arr_t = arr.transpose(perm)
    slices_t = (slice(None, None, -1), Ellipsis, slice(6, 0, -2), slice(2, None, -1))
    exp = arr_t[slices_t]
    w = np.linspace(0.5, 2.5, exp.size, dtype=np.float32).reshape(exp.shape)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(arr)
        y = x.transpose(perm)[slices_t]
        np.testing.assert_allclose(y.numpy(), exp, atol=1e-5)
        gx = jt.grad((y.reshape(-1) * jt.array(w).reshape(-1)).sum(), x)
        ref_t = np.zeros_like(arr_t)
        ref_t[slices_t] = w
        np.testing.assert_allclose(gx.numpy(), ref_t.transpose(perm), atol=1e-5)

    # Broadcast 8-D input with stepped tail (verifies grad reduction over broadcast axis)
    base_np = np.arange(2 * 2 * 2 * 2 * 2 * 3, dtype=np.float32).reshape((1, 2, 2, 2, 2, 2, 3, 1))
    exp_shape = (2, 2, 2, 2, 2, 2, 3, 7)
    bc_slices = (slice(None, None, -1), Ellipsis, slice(6, 0, -2))
    exp_bc = np.broadcast_to(base_np, exp_shape)[bc_slices]
    w_bc = np.linspace(0.25, 1.75, exp_bc.size, dtype=np.float32).reshape(exp_bc.shape)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        base = jt.array(base_np)
        y_bc = base.expand(exp_shape)[bc_slices]
        np.testing.assert_allclose(y_bc.numpy(), exp_bc, atol=1e-5)
        g_base = jt.grad((y_bc.reshape(-1) * jt.array(w_bc).reshape(-1)).sum(), base)
        ref_full = np.zeros(exp_shape, dtype=np.float32)
        ref_full[bc_slices] = w_bc
        ref_base = ref_full.sum(axis=(0, 7), keepdims=True)
        np.testing.assert_allclose(g_base.numpy(), ref_base, atol=1e-4)


def test_scalar_bool_with_none_not_intercepted_by_high_rank_planner():
    """Scalar booleans are rejected by the integer planner and keep legacy ACL behavior."""
    _require_acl()
    from jittor.backends.acl.kernels.ops.acl_data import AclDataUserError
    from jittor.backends.acl.kernels.ops.getitem_op import high_rank_slice_acl
    from jittor.backends.acl.kernels.tensor import _get_insert_positions

    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(arr)
        # Insertion accounting for Python bool stays unchanged vs legacy GetItemACL.
        assert _get_insert_positions(x, (True, None, slice(None))) == [0]
        assert _get_insert_positions(x, (False, None, slice(None))) == [0]
        assert high_rank_slice_acl(x, (True, slice(None))) is None
        assert high_rank_slice_acl(x, (np.bool_(True), slice(None))) is None
        # Legacy ACL SliceV2 schema rejects Python bool in int64 attributes rather than
        # silently producing a mismatched shape.
        with pytest.raises(AclDataUserError):
            _ = x[True, None, :]
        with pytest.raises(AclDataUserError):
            _ = x[False, None, :]
        with pytest.raises(AttributeError):
            _ = x[np.bool_(True), None, :]


def test_high_rank_slice_multidevice_placement():
    """Verify both non-empty and empty high-rank slices stay on the input's device."""
    _require_acl()
    if jt.get_device_count() < 2:
        pytest.skip("requires at least 2 ACL devices")
    arr = np.arange(512, dtype=np.float32).reshape((2,) * 9)
    slices = (slice(0, 1), slice(None), slice(1, 2), Ellipsis, slice(0, 2, 2))
    exp = arr[slices]
    w = np.linspace(0.25, 1.75, exp.size, dtype=np.float32).reshape(exp.shape)
    ref_grad = np.zeros_like(arr)
    ref_grad[slices] = w
    with jt.flag_scope(use_cuda=1, device_id=0), forbid_backend_fallbacks():
        # Non-empty 9-D slice on device 1 while ambient device is 0
        x = jt.array(arr).to_device(1)
        x.sync()
        y = x[slices]
        y.sync()
        assert y.device_id == 1
        np.testing.assert_allclose(y.numpy(), exp, atol=1e-5)
        loss = (y.reshape(-1) * jt.array(w).to_device(1).reshape(-1)).sum()
        gx = jt.grad(loss, x)
        gx.sync()
        assert gx.device_id == 1
        np.testing.assert_allclose(gx.numpy(), ref_grad, atol=1e-5)

        # Empty 9-D slice on device 1 while ambient device is 0
        y0 = x[0:0]
        y0.sync()
        assert y0.device_id == 1
        assert tuple(int(s) for s in y0.shape) == (0,) + (2,) * 8
        gx0 = jt.grad(y0.reshape(-1).sum(), x)
        gx0.sync()
        assert gx0.device_id == 1
        assert tuple(int(s) for s in gx0.shape) == arr.shape
        np.testing.assert_array_equal(gx0.numpy(), np.zeros_like(arr))
