# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers: Jittor Group
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
# Gradients with respect to a transposed intermediate.
#
# `matmul` hands a GEMM the untransposed base of a transposed operand and a
# transpose flag, and `transpose` of a transpose is built from the source;
# both skip the transposed Var itself. The product then did not depend on it,
# so `jt.grad(loss, base.T)` came back zero with a missing-gradient warning
# while the base's gradient was right -- every dtype, either side, CPU and
# CUDA. The gradient must reach both, at first and second order.
import numpy as np
import pytest
import jittor as jt
from jittor.nn.functional import matrix

from _helpers import capability


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA is unavailable in this build")
    with jt.flag_scope(use_cuda=int(request.param == "cuda")):
        yield request.param


_TOL = {"float32": 3e-5, "float64": 1e-10, "complex64": 3e-5, "complex128": 1e-10}


def _operands(dtype, batch=()):
    a = np.arange(np.prod(batch, dtype=int) * 6).reshape(batch + (2, 3)) * 0.07 - 0.23
    b = np.arange(np.prod(batch, dtype=int) * 12).reshape(batch + (3, 4)) * 0.07 - 0.12
    if dtype.startswith("complex"):
        a = a + 0.3j * a[..., ::-1, :]
        b = b - 0.2j * b[..., :, ::-1]
    return a.astype(dtype), b.astype(dtype)


def _swap(x):
    axes = list(range(x.ndim))
    axes[-1], axes[-2] = axes[-2], axes[-1]
    return axes


def _operand(value, transposed, dtype):
    """``value`` as a leaf, or as the transpose of a leaf base."""
    if not transposed:
        leaf = jt.array(value, dtype=dtype)
        return leaf, leaf
    base = jt.array(np.ascontiguousarray(np.swapaxes(value, -1, -2)), dtype=dtype)
    return base.transpose(_swap(base)), base


def _loss(c):
    return (c * c.conj()).real.sum() if "complex" in str(c.dtype) else (c * c).sum()


@pytest.mark.parametrize("materialized", [False, True], ids=["lazy", "materialized"])
@pytest.mark.parametrize("storage_view", [0, 1])
@pytest.mark.parametrize("side", ["left", "right", "both"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("batch", [(), (3,)], ids=["2d", "batched"])
def test_gradient_reaches_the_transposed_operand_and_its_base(
    device, batch, dtype, side, storage_view, materialized
):
    a_np, b_np = _operands(dtype, batch)
    with jt.flag_scope(transpose_storage_view=storage_view):
        a, a_base = _operand(a_np, side in ("left", "both"), dtype)
        b, b_base = _operand(b_np, side in ("right", "both"), dtype)
        if materialized:
            jt.sync([a, b])
        c = jt.matmul(a, b)
        bases = [v for v, w in ((a_base, a), (b_base, b)) if v is not w]
        with jt.flag_scope(missing_grad_error=1):
            grads = jt.grad(_loss(c), [a, b] + bases)
    cc = a_np @ b_np
    expected_a = 2 * cc @ np.conj(np.swapaxes(b_np, -1, -2))
    expected_b = 2 * np.conj(np.swapaxes(a_np, -1, -2)) @ cc
    expected_bases = [
        np.swapaxes(e, -1, -2)
        for e, v, w in ((expected_a, a_base, a), (expected_b, b_base, b))
        if v is not w
    ]
    tol = _TOL[dtype]
    np.testing.assert_allclose(c.numpy(), cc, rtol=tol, atol=tol)
    for got, expected in zip(grads, [expected_a, expected_b] + expected_bases):
        np.testing.assert_allclose(got.numpy(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_second_derivative_through_the_transposed_operand(device, dtype):
    # L = sum |A B|^2 with A = base^T, so dL/dA = 2 A M with M = B B^H.
    # The gradient of Re sum(dL/dA * V) for a fixed V is 2 conj(V) M, at A,
    # and its transpose at the base.
    a_np, b_np = _operands(dtype)
    v_np = np.linspace(-1, 1, a_np.size).reshape(a_np.shape)
    if dtype.startswith("complex"):
        v_np = v_np + 0.5j * v_np[::-1]
    v_np = v_np.astype(dtype)
    a, base = _operand(a_np, True, dtype)
    b = jt.array(b_np, dtype=dtype)
    ga = jt.grad(_loss(jt.matmul(a, b)), a)
    inner = (
        (ga * jt.array(v_np, dtype=dtype)).real.sum()
        if dtype.startswith("complex")
        else (ga * jt.array(v_np, dtype=dtype)).sum()
    )
    with jt.flag_scope(missing_grad_error=1):
        ha, hbase = jt.grad(inner, [a, base])
    expected = 2 * np.conj(v_np) @ b_np @ np.conj(b_np.T)
    np.testing.assert_allclose(ha.numpy(), expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hbase.numpy(), expected.T, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_adjoint_reuses_transpose_base_and_keeps_mixed_derivative(device, dtype):
    a_np, b_np = _operands(dtype, batch=(3,))
    a, _ = _operand(a_np, False, dtype)
    b, base = _operand(b_np, True, dtype)
    if dtype == "float32":
        assert matrix._conj_last2(a)._is_last2_transpose_view()
    out = jt.matmul(a, b)
    loss = out.real.sum() if dtype == "complex64" else out.sum()
    da = jt.grad(loss, a)
    with jt.profile_scope(warmup=0, rerun=0) as report:
        da.sync(weak_sync=False)
    names = [str(row[0]) for row in report[1:]]
    assert not any("transpose" in name for name in names), names
    expected = np.ones(out.shape, dtype=dtype) @ np.swapaxes(b_np.conj(), -1, -2)
    np.testing.assert_allclose(da.numpy(), expected, rtol=_TOL[dtype], atol=_TOL[dtype])

    inner = da.real.sum() if dtype == "complex64" else da.sum()
    with jt.flag_scope(missing_grad_error=1):
        db, dbase = jt.grad(inner, [b, base])
    np.testing.assert_array_equal(db.numpy(), np.full(b.shape, a.shape[-2]))
    np.testing.assert_array_equal(dbase.numpy(), np.full(base.shape, a.shape[-2]))


def test_forward_still_skips_the_transpose_copy(device):
    # The base and a transpose flag are what make the product cheap; keeping
    # the transposed Var in the graph must not run its copy.
    base = jt.array(np.random.rand(64, 32).astype("float32"))
    b = jt.array(np.random.rand(64, 16).astype("float32"))
    jt.sync_all()
    with jt.profile_scope(warmup=0, rerun=0) as report:
        jt.matmul(base.transpose((1, 0)), b).sync()
    names = [str(row[0]) for row in report[1:]]
    assert not any("transpose" in name for name in names), names


@pytest.mark.parametrize("case", ["cancel", "compose"])
def test_transpose_of_a_transpose_keeps_the_intermediate(device, case):
    if case == "cancel":
        base = jt.array(np.arange(6, dtype="float32").reshape(2, 3))
        x = base.transpose((1, 0))
        y = x.transpose((1, 0))
    else:
        base = jt.array(np.arange(24, dtype="float32").reshape(2, 3, 4))
        x = base.transpose((1, 0, 2))
        y = x.transpose((0, 2, 1))
    w_np = np.random.default_rng(0).normal(size=y.shape).astype("float32")
    with jt.flag_scope(missing_grad_error=1):
        gx, gbase = jt.grad((y * jt.array(w_np)).sum(), [x, base])
    perm = (1, 0) if case == "cancel" else (0, 2, 1)
    expected_x = np.transpose(w_np, np.argsort(perm))
    expected_base = np.transpose(expected_x, (1, 0) if case == "cancel" else (1, 0, 2))
    np.testing.assert_allclose(gx.numpy(), expected_x)
    np.testing.assert_allclose(gbase.numpy(), expected_base)
    np.testing.assert_allclose(
        y.numpy(),
        np.transpose(np.transpose(base.numpy(), (1, 0) if case == "cancel" else (1, 0, 2)), perm),
    )


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("rebind", ["operand", "base"])
def test_saved_transpose_operand_survives_caller_rebind(device, dtype, rebind):
    # The upstream assign-isolation case covers a base rebind in 2-D float32.
    # Exercise the transposed caller itself and a batched complex base as well.
    a_np, b_np = _operands(dtype, batch=(3,))
    a = jt.array(a_np, dtype=dtype)
    b, base = _operand(b_np, True, dtype)
    out = jt.matmul(a, b)
    target = b if rebind == "operand" else base
    target.assign(jt.zeros(target.shape, dtype=dtype))
    loss = out.real.sum() if dtype == "complex64" else out.sum()
    with jt.flag_scope(missing_grad_error=1):
        da = jt.grad(loss, a)
    expected = np.ones(out.shape, dtype=dtype) @ np.swapaxes(b_np.conj(), -1, -2)
    np.testing.assert_allclose(out.numpy(), a_np @ b_np, rtol=_TOL[dtype], atol=_TOL[dtype])
    np.testing.assert_allclose(da.numpy(), expected, rtol=_TOL[dtype], atol=_TOL[dtype])


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("release", [False, True], ids=["delete", "release_then_delete"])
def test_saved_transpose_operand_outlives_caller_holders(device, dtype, release):
    import gc

    a_np, b_np = _operands(dtype, batch=(3,))
    a = jt.array(a_np, dtype=dtype)
    b, base = _operand(b_np, True, dtype)
    target = a._alias()
    out = jt.matmul(a, b)
    loss = out.real.sum() if dtype == "complex64" else out.sum()
    if release:
        a.release_from_holders()
        b.release_from_holders()
        base.release_from_holders()
    del a, b, base
    gc.collect()
    with jt.flag_scope(missing_grad_error=1):
        da = jt.grad(loss, target)
    expected = np.ones(out.shape, dtype=dtype) @ np.swapaxes(b_np.conj(), -1, -2)
    np.testing.assert_allclose(out.numpy(), a_np @ b_np, rtol=_TOL[dtype], atol=_TOL[dtype])
    np.testing.assert_allclose(da.numpy(), expected, rtol=_TOL[dtype], atol=_TOL[dtype])
    del da, loss, out, target
    gc.collect()
    jt.graph_check()


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("mode", ["no_grad", "stopped_right"])
def test_saved_transpose_operand_gradient_modes(device, dtype, mode):
    a_np, b_np = _operands(dtype, batch=(3,))
    a, _ = _operand(a_np, True, dtype)
    b, _ = _operand(b_np, True, dtype)
    if mode == "no_grad":
        with jt.no_grad():
            out = jt.matmul(a, b)
        assert out.is_stop_grad()
    else:
        b.stop_grad()
        out = jt.matmul(a, b)
        assert not out.is_stop_grad()
        loss = out.real.sum() if dtype == "complex64" else out.sum()
        with jt.flag_scope(missing_grad_error=1):
            da = jt.grad(loss, a)
        expected = np.ones(out.shape, dtype=dtype) @ np.swapaxes(b_np.conj(), -1, -2)
        np.testing.assert_allclose(da.numpy(), expected, rtol=_TOL[dtype], atol=_TOL[dtype])
        assert b.is_stop_grad()
    np.testing.assert_allclose(out.numpy(), a_np @ b_np, rtol=_TOL[dtype], atol=_TOL[dtype])


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_saved_transpose_operand_survives_reversible_leaf_freeze(device, dtype):
    a_np, b_np = _operands(dtype, batch=(3,))
    a = jt.array(a_np, dtype=dtype)
    b, base = _operand(b_np, True, dtype)
    out = jt.matmul(a, b)
    ids = (a.id, base.id)
    a.requires_grad = False
    base.requires_grad = False
    assert not a.requires_grad and not base.requires_grad
    a.requires_grad = True
    base.requires_grad = True
    assert (a.id, base.id) == ids
    loss = out.real.sum() if dtype == "complex64" else out.sum()
    with jt.flag_scope(missing_grad_error=1):
        da, dbase = jt.grad(loss, [a, base])
    ones = np.ones(out.shape, dtype=dtype)
    expected_a = ones @ np.swapaxes(b_np.conj(), -1, -2)
    expected_base = np.swapaxes(np.swapaxes(a_np.conj(), -1, -2) @ ones, -1, -2)
    np.testing.assert_allclose(da.numpy(), expected_a, rtol=_TOL[dtype], atol=_TOL[dtype])
    np.testing.assert_allclose(dbase.numpy(), expected_base, rtol=_TOL[dtype], atol=_TOL[dtype])


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_saved_transpose_operand_survives_physical_base_write(device, dtype):
    a_np, b_np = _operands(dtype)
    a = jt.array(a_np, dtype=dtype)
    b, base = _operand(b_np, True, dtype)
    out = jt.matmul(a, b)
    out.sync(weak_sync=False)
    pointer = base._storage_address
    version = tuple(base._saved_storage_version())
    with jt.no_grad():
        base._copy_into(jt.zeros(base.shape, dtype=dtype))
    loss = out.real.sum() if dtype == "complex64" else out.sum()
    with jt.flag_scope(missing_grad_error=1):
        da = jt.grad(loss, a)
    da.sync(weak_sync=False)
    expected = np.ones(out.shape, dtype=dtype) @ np.swapaxes(b_np.conj(), -1, -2)
    np.testing.assert_allclose(da.numpy(), expected, rtol=_TOL[dtype], atol=_TOL[dtype])
    np.testing.assert_allclose(out.numpy(), a_np @ b_np, rtol=_TOL[dtype], atol=_TOL[dtype])
    np.testing.assert_array_equal(b.numpy(), b_np)
    np.testing.assert_array_equal(base.numpy(), np.zeros(base.shape, dtype=dtype))
    assert base._storage_address == pointer
    changed = tuple(base._saved_storage_version())
    assert changed[:2] == version[:2]
    assert changed[2] > version[2]


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("write", ["a", "b_lazy", "b_materialized"])
def test_saved_transpose_operand_preserves_physical_operand_write_semantics(device, dtype, write):
    # Native's existing contract observes a direct operand's physical write.
    # This differs from writing its transpose base, which preserves the copy.
    a_np, b_np = _operands(dtype)
    a = jt.array(a_np, dtype=dtype)
    b, base = _operand(b_np, True, dtype)
    out = jt.matmul(a, b)
    out.sync(weak_sync=False)
    if write == "b_materialized":
        b.sync(weak_sync=False)
    target = a if write == "a" else b
    version = tuple(target._saved_storage_version())
    pointer = target._storage_address if write != "b_lazy" else None
    with jt.no_grad():
        target._copy_into(jt.zeros(target.shape, dtype=dtype))
    loss = out.real.sum() if dtype == "complex64" else out.sum()
    with jt.flag_scope(missing_grad_error=1):
        da, db = jt.grad(loss, [a, b])
    da.sync(weak_sync=False)
    db.sync(weak_sync=False)
    effective_a = np.zeros_like(a_np) if write == "a" else a_np
    effective_b = b_np if write == "a" else np.zeros_like(b_np)
    ones = np.ones(out.shape, dtype=dtype)
    expected_a = ones @ np.swapaxes(effective_b.conj(), -1, -2)
    expected_b = np.swapaxes(effective_a.conj(), -1, -2) @ ones
    np.testing.assert_allclose(da.numpy(), expected_a, rtol=_TOL[dtype], atol=_TOL[dtype])
    np.testing.assert_allclose(db.numpy(), expected_b, rtol=_TOL[dtype], atol=_TOL[dtype])
    np.testing.assert_allclose(out.numpy(), a_np @ b_np, rtol=_TOL[dtype], atol=_TOL[dtype])
    np.testing.assert_array_equal(a.numpy(), effective_a)
    np.testing.assert_array_equal(b.numpy(), effective_b)
    np.testing.assert_array_equal(base.numpy(), np.swapaxes(b_np, -1, -2))
    changed = tuple(target._saved_storage_version())
    assert changed[:2] == version[:2]
    assert changed[2] > version[2]
    if pointer is not None:
        assert target._storage_address == pointer


@pytest.mark.parametrize(
    "explicit_forward", [False, True], ids=["native_forward", "explicit_forward"]
)
def test_saved_transpose_operand_keeps_forward_autograd_policy(device, explicit_forward):
    policy = jt.autograd
    forward_policy = policy.EXPLICIT_REQUIRES_GRAD if explicit_forward else policy.NATIVE
    backward_policy = policy.NATIVE if explicit_forward else policy.EXPLICIT_REQUIRES_GRAD
    # A physical transpose shares the version just like the public Torch view.
    # Keep layout fixed while changing only the ambient autograd policy.
    with jt.flag_scope(transpose_storage_view=1):
        with policy.policy_scope(forward_policy):
            a = jt.array(np.arange(1, 7, dtype="float32").reshape(2, 3)).start_grad()
            base = jt.array(np.arange(1, 13, dtype="float32").reshape(4, 3)).start_grad()
            b = base.transpose(1, 0)
            out = jt.matmul(a, b)
            loss = out.sum()
            out.sync(weak_sync=False)
            with jt.no_grad():
                base._copy_into(jt.zeros(base.shape, dtype=base.dtype))
        with policy.policy_scope(backward_policy):
            if explicit_forward:
                with pytest.raises(RuntimeError, match="inplace operation"):
                    jt.grad(loss, a)
            else:
                da = jt.grad(loss, a)
                np.testing.assert_array_equal(da.numpy(), np.zeros((2, 3), dtype="float32"))


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("release", [False, True], ids=["delete", "release_then_delete"])
def test_explicit_policy_saved_transpose_outlives_caller_holders(device, dtype, release):
    import gc

    # Existing Native holder tests cover Native assignment and deletion. This
    # adds the new explicit-policy version snapshots to the same lifetime edge.
    with jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
        with jt.flag_scope(transpose_storage_view=1):
            a_np, b_np = _operands(dtype)
            a = jt.array(a_np, dtype=dtype).start_grad()
            base = jt.array(np.ascontiguousarray(b_np.T), dtype=dtype).start_grad()
            b = base.transpose(1, 0)
            target = a._alias()
            out = jt.matmul(a, b)
            loss = out.real.sum() if dtype == "complex64" else out.sum()
            if release:
                a.release_from_holders()
                b.release_from_holders()
                base.release_from_holders()
            del a, b, base
            gc.collect()
            da = jt.grad(loss, target)
            expected = np.ones(out.shape, dtype=dtype) @ b_np.conj().T
            np.testing.assert_allclose(da.numpy(), expected, rtol=_TOL[dtype], atol=_TOL[dtype])
            np.testing.assert_allclose(out.numpy(), a_np @ b_np, rtol=_TOL[dtype], atol=_TOL[dtype])
            del da, loss, out, target
            gc.collect()
            jt.graph_check()


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_explicit_saved_transpose_keeps_mixed_derivative(device, dtype):
    with jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
        test_adjoint_reuses_transpose_base_and_keeps_mixed_derivative(device, dtype)


def test_explicit_frozen_transpose_keeps_second_derivative(device):
    with jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
        with jt.flag_scope(transpose_storage_view=1):
            a_np = np.arange(6, dtype="float32").reshape(2, 3) % 3 - 1
            base_np = np.arange(12, dtype="float32").reshape(4, 3) % 3 - 1
            a = jt.array(a_np).start_grad()
            base = jt.array(base_np).stop_grad()
            out = jt.matmul(a, base.transpose(1, 0))
            da = jt.grad((out * out).sum(), a)
            dda = jt.grad(da.sum(), a)
            expected = a_np @ base_np.T
            np.testing.assert_array_equal(out.numpy(), expected)
            np.testing.assert_array_equal(da.numpy(), 2 * expected @ base_np)
            np.testing.assert_array_equal(dda.numpy(), 2 * np.ones_like(a_np) @ base_np.T @ base_np)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("storage_view", [0, 1])
def test_explicit_generic_saved_value_tracks_actual_transpose_storage(device, dtype, storage_view):
    with jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
        with jt.flag_scope(transpose_storage_view=storage_view):
            a = jt.array([[1, 2, 3], [4, 5, 6]], dtype=dtype).start_grad()
            base = jt.array(
                [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=dtype
            ).stop_grad()
            b = base.transpose(1, 0)
            b.sync(weak_sync=False)
            out = jt.matmul(a, b)
            out.sync(weak_sync=False)
            pointers = base._storage_address, b._storage_address
            assert (pointers[0] == pointers[1]) == bool(storage_view)
            with jt.no_grad():
                base._copy_into(jt.zeros(base.shape, dtype=dtype))
            if storage_view:
                with pytest.raises(RuntimeError, match="inplace operation"):
                    jt.grad(out.sum(), a)
            else:
                da = jt.grad(out.sum(), a)
                np.testing.assert_array_equal(da.float32().numpy(), [[22, 26, 30], [22, 26, 30]])
            assert (base._storage_address, b._storage_address) == pointers


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_explicit_generic_saved_values_keep_policy_and_holder_lifetime(device, dtype):
    import gc

    policy = jt.autograd
    with jt.flag_scope(transpose_storage_view=1):
        with policy.policy_scope(policy.EXPLICIT_REQUIRES_GRAD):
            a_np = np.arange(6, dtype="float32").reshape(2, 3) % 3 - 1
            base_np = np.arange(12, dtype="float32").reshape(4, 3) % 3 - 1
            a = jt.array(a_np, dtype=dtype).start_grad()
            base = jt.array(base_np, dtype=dtype).stop_grad()
            b = base.transpose(1, 0)
            out = jt.matmul(a, b)
            target = a._alias()
            b.release_from_holders()
            base.release_from_holders()
            del a, b, base
            gc.collect()
        with policy.policy_scope(policy.NATIVE):
            da = jt.grad((out * out).sum(), target)
            dda = jt.grad(da.sum(), target)
            expected = a_np @ base_np.T
            np.testing.assert_array_equal(da.float32().numpy(), 2 * expected @ base_np)
            np.testing.assert_array_equal(
                dda.float32().numpy(), 2 * np.ones_like(a_np) @ base_np.T @ base_np
            )
        with policy.policy_scope(policy.EXPLICIT_REQUIRES_GRAD):
            a = jt.array(a_np, dtype=dtype).start_grad()
            base = jt.array(base_np, dtype=dtype).start_grad()
            out = jt.matmul(a, base.transpose(1, 0))
            loss = out.sum()
            out.sync(weak_sync=False)
            with jt.no_grad():
                a._copy_into(jt.zeros(a.shape, dtype=dtype))
        with policy.policy_scope(policy.NATIVE):
            with pytest.raises(RuntimeError, match="inplace operation"):
                jt.grad(loss, a)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("transposed_side", ["left", "right"])
@pytest.mark.parametrize("materialized", [False, True])
@pytest.mark.parametrize("write_target", ["base", "operand"])
def test_explicit_accelerated_saved_values_distinguish_pending_and_materialized(
    device, dtype, transposed_side, materialized, write_target
):
    with jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
        with jt.flag_scope(transpose_storage_view=0):
            if transposed_side == "right":
                a_np = np.arange(1, 7, dtype="float32").reshape(2, 3)
                base_np = np.arange(1, 13, dtype="float32").reshape(4, 3)
                a = jt.array(a_np, dtype=dtype).start_grad()
                base = jt.array(base_np, dtype=dtype).stop_grad()
                operand = base.transpose(1, 0)
                b = operand
                target = a
                expected_grad = np.ones((2, 4), dtype="float32") @ base_np
                expected_out = a_np @ base_np.T
            else:
                base_np = np.arange(1, 7, dtype="float32").reshape(3, 2)
                b_np = np.arange(1, 13, dtype="float32").reshape(3, 4)
                base = jt.array(base_np, dtype=dtype).stop_grad()
                operand = base.transpose(1, 0)
                a = operand
                b = jt.array(b_np, dtype=dtype).start_grad()
                target = b
                expected_grad = base_np @ np.ones((2, 4), dtype="float32")
                expected_out = base_np.T @ b_np
            if materialized:
                operand.sync(weak_sync=False)
            out = jt.matmul(a, b)
            out.sync(weak_sync=False)
            finished = bool(operand.is_finished)
            base_pointer = base._storage_address
            operand_pointer = operand._storage_address if finished else None
            if finished:
                assert base_pointer != operand_pointer
            own_version = tuple(operand._saved_storage_version())
            written = base if write_target == "base" else operand
            with jt.no_grad():
                written._copy_into(jt.zeros(written.shape, dtype=dtype))
            if write_target == "operand" or not finished:
                with pytest.raises(RuntimeError, match="inplace operation"):
                    jt.grad(out.sum(), target)
            else:
                assert tuple(operand._saved_storage_version()) == own_version
                gradient = jt.grad(out.sum(), target)
                np.testing.assert_array_equal(gradient.float32().numpy(), expected_grad)
            np.testing.assert_array_equal(out.float32().numpy(), expected_out)
            assert base._storage_address == base_pointer
            if operand_pointer is not None:
                assert operand._storage_address == operand_pointer


@pytest.mark.parametrize("ready_gradient", [False, True], ids=["pending", "ready"])
@pytest.mark.parametrize("transposed_side", ["left", "right"])
def test_explicit_materialized_transpose_preserves_existing_gradient_readers(
    device, transposed_side, ready_gradient
):
    # A gradient built before a base-only write must keep using the independent
    # forward value. Checking versions only while building the first derivative
    # is insufficient: reusing the base would add it to the second-order graph.
    with jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
        with jt.flag_scope(transpose_storage_view=0):
            if transposed_side == "right":
                target_np = np.arange(6, dtype="float32").reshape(2, 3) % 3 - 1
                base_np = np.arange(12, dtype="float32").reshape(4, 3) % 3 - 1
                target = jt.array(target_np).start_grad()
                base = jt.array(base_np).stop_grad()
                operand = base.transpose(1, 0)
                a, b = target, operand
                expected_out = target_np @ base_np.T
                expected_first = 2 * expected_out @ base_np
                expected_second = 2 * np.ones_like(target_np) @ base_np.T @ base_np
            else:
                base_np = np.arange(6, dtype="float32").reshape(3, 2) % 3 - 1
                target_np = np.arange(12, dtype="float32").reshape(3, 4) % 3 - 1
                base = jt.array(base_np).stop_grad()
                operand = base.transpose(1, 0)
                target = jt.array(target_np).start_grad()
                a, b = operand, target
                expected_out = base_np.T @ target_np
                expected_first = 2 * base_np @ expected_out
                expected_second = 2 * base_np @ base_np.T @ np.ones_like(target_np)
            operand.sync(weak_sync=False)
            pointer, version = operand._storage_address, tuple(operand._saved_storage_version())
            base_pointer = base._storage_address
            assert pointer != base_pointer
            out = jt.matmul(a, b)
            first = jt.grad((out * out).sum(), target)
            if ready_gradient:
                first.sync(weak_sync=False)
            with jt.no_grad():
                base._copy_into(jt.zeros(base.shape, dtype="float32"))
            assert tuple(operand._saved_storage_version()) == version
            second = jt.grad(first.sum(), target)
            np.testing.assert_array_equal(out.numpy(), expected_out)
            np.testing.assert_array_equal(first.numpy(), expected_first)
            np.testing.assert_array_equal(second.numpy(), expected_second)
            np.testing.assert_array_equal(operand.numpy(), base_np.T)
            assert operand._storage_address == pointer
            assert base._storage_address == base_pointer
