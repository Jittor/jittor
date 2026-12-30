"""Lazy assignments through a native detached alias keep storage and history separate."""

import gc
import weakref

import numpy as np
import pytest

import jittor as jt


@pytest.mark.parametrize("ready", [False, True])
@pytest.mark.parametrize("view", ["base", "slice", "transpose", "reshape"])
def test_detached_alias_sees_writes_without_replaying_old_readers(ready, view):
    values = np.arange(6, dtype=np.float32).reshape(3, 2)
    source = jt.array(values.copy())
    alias = source.detach()
    held = alias + 11.
    writer = {
        "base": lambda t: t,
        "slice": lambda t: t[1:],
        "transpose": lambda t: t.transpose(0, 1),
        "reshape": lambda t: t.reshape(2, 3),
    }[view](source)
    if ready:
        alias.sync()
    source.sync()
    writer.sync()
    writer[1, 0] = -9.
    expected = values.copy()
    expected.flat[{"base": 2, "slice": 4, "transpose": 1, "reshape": 3}[view]] = -9.
    np.testing.assert_array_equal((alias + 1.).numpy(), expected + 1.)
    np.testing.assert_array_equal(source.numpy(), expected)
    np.testing.assert_array_equal(held.numpy(), values + 11.)


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("writer", ["direct", "slice", "nested"])
def test_writing_through_detach_preserves_original_edge(stop, writer):
    parent = jt.array(np.arange(6, dtype=np.float32).reshape(3, 2))
    source = parent * 2.
    alias = source.detach()
    if stop:
        alias.stop_grad()
    old = source + 5.
    other = jt.array(-9.)
    if writer == "direct":
        alias[1, 1] = other
    elif writer == "slice":
        alias[1:][0, 1] = other
    else:
        alias.detach().transpose(0, 1)[1, 1] = other
    expected = [[0., 2.], [4., -9.], [8., 10.]]
    np.testing.assert_array_equal(source.numpy(), expected)
    np.testing.assert_array_equal(alias.numpy(), expected)
    np.testing.assert_array_equal(old.numpy(), [[5., 7.], [9., 11.], [13., 15.]])
    assert source.requires_grad and alias.requires_grad == (not stop)
    # The mutation is unrecorded. Neither the replacement nor reads through
    # the detached result may become a new gradient path to parent.
    loss = source.sum() + other.sum() * 3.
    if not stop:
        loss = loss + alias.sum()
    grad, replacement_grad = jt.grad(loss, [parent, other])
    np.testing.assert_array_equal(grad.numpy(), np.full((3, 2), 2.))
    np.testing.assert_array_equal(replacement_grad.numpy(), 3.)


@pytest.mark.parametrize("replace_source", [False, True])
def test_rebinding_an_incompatible_shape_separates_the_holders(replace_source):
    x = jt.array([1., 2., 3.])
    d = x.detach()
    target, untouched = (x, d) if replace_source else (d, x)
    target.assign(jt.array([[5., 6., 7.]]))
    np.testing.assert_array_equal(target.numpy(), [[5., 6., 7.]])
    np.testing.assert_array_equal(untouched.numpy(), [1., 2., 3.])


def test_unrecorded_writes_keep_the_detached_leaf_and_shared_version():
    parent = jt.array([1., 2.])
    source = parent * 2.
    alias = source.detach()
    version = source._autograd_version()
    with jt.no_grad():
        alias[0] = -1.
        alias[1] = 10.
    assert source.requires_grad and alias.requires_grad
    assert source._autograd_version() == alias._autograd_version() == version + 2
    np.testing.assert_array_equal(source.numpy(), [-1., 10.])
    dx, dd = jt.grad(source.sum() + alias.sum(), [parent, alias])
    np.testing.assert_array_equal(dx.numpy(), [2., 2.])
    np.testing.assert_array_equal(dd.numpy(), [1., 1.])


def test_repeated_detach_preserves_live_aliases_and_one_gradient_boundary():
    leaf = jt.array([2., 3., 5.])
    source = leaf * 2.
    first = source[1:].detach()
    previous = first + 1.
    last = first
    for _ in range(128):
        last = last.detach()
    last[0] = -7.
    np.testing.assert_array_equal(previous.numpy(), [7., 11.])
    np.testing.assert_array_equal(source.numpy(), [4., -7., 10.])
    np.testing.assert_array_equal(first.numpy(), [-7., 10.])
    gradient = jt.grad(source.sum() + last.sum(), leaf)
    np.testing.assert_array_equal(gradient.numpy(), [2., 2., 2.])


def test_detached_copy_becomes_an_independent_trainable_leaf():
    source = jt.array([2., 3.])
    parameter = source.clone().detach().start_grad()
    assert parameter.is_backward_leaf
    assert not parameter._is_view()
    parameter[0] = -1.
    np.testing.assert_array_equal(source.numpy(), [2., 3.])
    np.testing.assert_array_equal(parameter.numpy(), [-1., 3.])
    gradient = jt.grad((parameter * parameter).sum(), parameter)
    np.testing.assert_array_equal(gradient.numpy(), [-2., 6.])


def test_expiring_source_preserves_real_view_provenance():
    source = jt.array([1., 3., 5.])
    detached = source[1:].detach()
    del source
    gc.collect()
    assert detached._is_view()
    np.testing.assert_array_equal(detached.numpy(), [3., 5.])


def test_detach_does_not_retain_a_python_owner():
    x = jt.array([1., 2.])
    ref = weakref.ref(x)
    d = x.detach()
    del x
    gc.collect()
    assert ref() is None
    assert not d._is_view()
    d[0] = 4.
    np.testing.assert_array_equal(d.numpy(), [4., 2.])


@pytest.mark.parametrize("kind", ["slice", "transpose", "reshape", "nested"])
def test_no_grad_write_after_pre_detach_view_keeps_the_root_edge(kind):
    parent = jt.array(np.arange(1., 7., dtype=np.float32))
    source = parent * 2.
    old = source + 5.
    if kind == "slice":
        alias = source[1:].detach()
        key = 0
    elif kind == "transpose":
        alias = source.reshape(2, 3).transpose(0, 1).detach()
        key = (1, 0)
    elif kind == "reshape":
        alias = source.reshape(3, 2).detach()
        key = (0, 1)
    else:
        alias = source[1:].detach()[0:3].detach()
        key = 0
    replacement = jt.array(-7.)
    version = source._autograd_version()
    with jt.no_grad():
        alias[key] = replacement
    assert source.requires_grad and alias.requires_grad
    assert source._autograd_version() == alias._autograd_version() == version + 1
    np.testing.assert_array_equal(source.numpy(), [2., -7., 6., 8., 10., 12.])
    np.testing.assert_array_equal(old.numpy(), [7., 9., 11., 13., 15., 17.])
    dx, dr = jt.grad(source.sum() + alias.sum() + 3. * replacement.sum(), [parent, replacement])
    np.testing.assert_array_equal(dx.numpy(), np.full(6, 2.))
    np.testing.assert_array_equal(dr.numpy(), 3.)


@pytest.mark.parametrize("ready", [False, True], ids=["lazy", "materialized"])
@pytest.mark.parametrize("partial", [False, True], ids=["whole", "overlapping_slices"])
def test_detached_siblings_still_write_through_after_root_collection(ready, partial):
    source = jt.array([1., 2., 3., 4.])
    if partial:
        a, b = source[1:].detach(), source[:3].detach()
    else:
        a, b = source.detach(), source.detach()
    if ready:
        jt.sync([source, a, b], True, False)
    ref = weakref.ref(source)
    del source
    gc.collect()
    assert ref() is None

    old = b + 10.
    a[0] = 9.
    np.testing.assert_array_equal(b.numpy(), [1., 9., 3.] if partial else [9., 2., 3., 4.])
    np.testing.assert_array_equal(old.numpy(), [11., 12., 13.] if partial else [11., 12., 13., 14.])

    # Reuse a view taken after the root died, then drop its original writer.
    c = a[:2].detach()
    del a
    gc.collect()
    b[1] = -4.
    np.testing.assert_array_equal(c.numpy(), [-4., 3.] if partial else [9., -4.])
    c[1] = 8.
    np.testing.assert_array_equal(b.numpy(), [1., -4., 8.] if partial else [9., 8., 3., 4.])


def test_storage_replacement_leaves_detached_siblings_on_the_old_allocation():
    source = jt.array([1., 2., 3., 4.])
    a, b = source[1:].detach(), source[:3].detach()
    jt.sync([source, a, b], True, False)
    source._update(jt.array([40., 50., 60., 70.]), logical_write=False)
    a[0] = -3.
    np.testing.assert_array_equal(b.numpy(), [1., -3., 3.])
    np.testing.assert_array_equal(source.numpy(), [40., 50., 60., 70.])


def test_copy_to_an_orphaned_logical_view_pins_its_native_root():
    with jt.flag_scope(transpose_storage_view=0):
        source = jt.array(np.arange(6, dtype=np.float32).reshape(2, 3)).stop_grad()
        writer = source.transpose(0, 1).detach().stop_grad()
        sibling = source.detach().stop_grad()
        jt.sync([source, writer, sibling], True, False)
        del source
        gc.collect()
        data = np.arange(11, 17, dtype=np.float32).reshape(3, 2)
        with jt.no_grad():
            assert writer._copy_view_into(jt.array(data).stop_grad())
        np.testing.assert_array_equal(writer.numpy(), data)
        np.testing.assert_array_equal(sibling.numpy(), data.T)
