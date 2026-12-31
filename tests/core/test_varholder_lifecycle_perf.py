import gc
import weakref

import numpy as np
import pytest

import jittor as jt


class _TrackedVar(jt.Var):
    # Var already provides the weak-reference slot. Redeclaring it
    # prevents Python from constructing this subclass during collection.
    __slots__ = ()


class _Box:
    def __init__(self, item):
        self.item = item


def test_collectable_grad_hook_gc_cycle_and_shared_holder():
    """O(1) collectable_grad_hook breaks self-cycles only when this holder is the sole owner."""
    # 1. Self-referential grad hook cycle is broken and collected by gc.collect().
    x = _TrackedVar(np.ones((8,), dtype=np.float32)).start_grad()
    box = _Box(x)
    x.register_hook(lambda g, b=box: g + b.item * 0.0)
    w_x = weakref.ref(x)
    w_box = weakref.ref(box)
    del x, box
    gc.collect()
    assert w_x() is None
    assert w_box() is None

    # 2. Shared Var across two VarHolders (`_alias()`): hook MUST survive GC while
    #    the second holder lives, and be collected once the second holder drops.
    a = _TrackedVar(np.ones((8,), dtype=np.float32)).start_grad()
    alias = a._alias()
    sentinel = _Box(a)
    hits = []
    a.register_hook(lambda g, s=sentinel: (hits.append(1), g * 2.0)[1])
    w_a = weakref.ref(a)
    w_sentinel = weakref.ref(sentinel)
    del a, sentinel
    gc.collect()
    # While `alias` still holds the same Var, GC must NOT clear the grad_hook cycle.
    assert w_a() is not None
    assert w_sentinel() is not None
    # Verify the surviving hook still executes during backward through `alias`.
    (ga,) = jt.grad((alias * 3.0).sum(), [alias])
    np.testing.assert_allclose(ga.numpy(), np.full((8,), 6.0, dtype=np.float32))
    assert hits == [1]
    del ga, alias
    gc.collect()
    assert w_a() is None
    assert w_sentinel() is None

    # 3. Many live tensors + hooked tensors still collect cleanly and preserve live hooks.
    bg = [jt.zeros((4,), dtype="float32") for _ in range(1500)]
    hooked = []
    seen = []
    for i in range(150):
        t = jt.ones((4,), dtype="float32").start_grad()
        t.register_hook(lambda g, idx=i: (seen.append(idx), g * 3.0)[1])
        hooked.append(t)
    gc.collect()
    loss = hooked[0].sum() + hooked[-1].sum()
    g0, gn = jt.grad(loss, [hooked[0], hooked[-1]])
    np.testing.assert_allclose(g0.numpy(), np.full((4,), 3.0, dtype=np.float32))
    np.testing.assert_allclose(gn.numpy(), np.full((4,), 3.0, dtype=np.float32))
    assert 0 in seen and 149 in seen
    del bg, hooked, loss, g0, gn
    gc.collect()


def test_single_var_sync_fast_path():
    """Zero-alloc single-Var VarHolder::sync handles ready and pending tensors across modes."""
    v = jt.ones((16,), dtype="float32") + 2.0
    v.sync(False, False)
    v.sync(False, True)
    v.sync(True, False)
    np.testing.assert_allclose(v.numpy(), np.full((16,), 3.0, dtype=np.float32))


def test_copy_into_preserves_saved_storage_readers_and_shared_aliases():
    """Guarded saved_storage_readers preserves both direct and storage-shared pending readers."""
    # 1. Unshared fast path (no outputs, no share ring).
    dst = jt.zeros((16,), dtype="float32")
    src = jt.arange(16).float32()
    dst.sync(False, False)
    src.sync(False, False)
    dst._copy_into(src)
    np.testing.assert_allclose(dst.numpy(), np.arange(16, dtype=np.float32))

    # 2. Direct pending reader on destination must see pre-write bytes.
    buf = jt.full((16,), 3.0, dtype="float32")
    buf.sync(False, False)
    z = jt.full((16,), 5.0, dtype="float32")
    z.sync(False, False)
    direct_reader = buf + 1.0
    buf._copy_into(z)
    np.testing.assert_allclose(direct_reader.numpy(), np.full((16,), 4.0, dtype=np.float32))
    np.testing.assert_allclose(buf.numpy(), np.full((16,), 5.0, dtype=np.float32))

    # 3. Distinct physical-storage alias (`share_next` / `share_src`): leave a pending
    #    reader on a shared view, then overwrite the base via `_copy_into`.
    base = jt.full((16,), 7.0, dtype="float32")
    base.sync(False, False)
    shared_view = base.reshape((4, 4))
    shared_view.sync(False, False)
    assert shared_view._storage_address == base._storage_address
    alias_reader = shared_view * 2.0  # pending reader attached to shared_view, not base
    assert not alias_reader.is_finished
    base._copy_into(z)
    np.testing.assert_allclose(alias_reader.numpy(), np.full((4, 4), 14.0, dtype=np.float32))
    np.testing.assert_allclose(base.numpy(), np.full((16,), 5.0, dtype=np.float32))


def test_var_init_flags_and_meta_numel():
    """Var constructors preserve stop_grad/stop_fuse/placement flags and meta Var::numel() overflow checks."""
    with jt.no_grad():
        ng = jt.ones((3, 4), dtype="float32")
        assert ng.is_stop_grad()
    g = jt.ones((3, 4), dtype="float32")
    assert not g.is_stop_grad()
    i = jt.ones((3, 4), dtype="int32")
    assert i.is_stop_grad()
    with jt.flag_scope(no_fuse=1):
        sf = jt.ones((3, 4), dtype="float32")
        assert sf.is_stop_fuse()
    assert g.numel() == 12

    # Inferred-shape broadcast on an existing meta tensor exercises Var::numel() directly.
    big_1d = jt.core.meta_empty((2**32,), "float32")
    with pytest.raises(RuntimeError):
        big_1d.broadcast((2**32, 2**32))
