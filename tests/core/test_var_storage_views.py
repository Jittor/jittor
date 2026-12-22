"""Native ownership, migration and replay contracts for pooled VarStorage."""
import gc

import jittor as jt
import jittor_utils
import numpy as np
import pytest

from _helpers import capability


SWAP_BUILD = bool(jittor_utils.save_mem_build_flags())
regular = pytest.mark.skipif(SWAP_BUILD, reason="swap builds disallow moving pinned groups")


def _require_cuda():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA compiler and device required")


@pytest.fixture(params=["cpu", "device"], ids=["cpu", "cuda"])
def location(request):
    cuda = request.param == "device"
    if cuda:
        _require_cuda()
    with jt.flag_scope(use_cuda=int(cuda), auto_graph_replay=0, backend_fallback="error",
                       async_execution=0, reuse_dying_inputs=0, eager_storage_views=1):
        yield request.param


@pytest.fixture
def cuda():
    _require_cuda()
    with jt.flag_scope(use_cuda=1, use_cuda_managed_allocator=0, auto_graph_replay=0,
                       backend_fallback="error", async_execution=0, eager_storage_views=1):
        yield


def _stats():
    return tuple(jt.core._var_storage_stats())


def _collect():
    jt.sync_all(True)
    gc.collect()
    jt.sync_all(True)


def _source(size=1024):
    # Run a real operator to allocate from the selected tensor allocator.
    return (jt.array(np.arange(size, dtype=np.float32)) + 1).stop_grad().sync()


def test_singleton_stats(location):
    _collect()
    before = _stats()
    x = jt.empty((1024,), dtype="float32").stop_grad().sync()
    assert x.location() == location
    assert _stats() == before
    del x
    _collect()
    assert _stats() == before


@regular
@pytest.mark.parametrize("count", [64, 256])
def test_view_fanout_lifetime(location, count):
    _collect()
    live = _stats()[1]
    x = _source()
    assert x.location() == location
    promotions, active, releases = _stats()
    views = [(x[i:i + 8] if i % 2 == 0 else x._strided_view((8,), (2,), i)).sync()
             for i in range(count)]
    assert _stats() == (promotions + 1, active + 1, releases)
    base = x._storage_address
    assert all(v.location() == location and v._storage_address == base + 4 * i
               for i, v in enumerate(views))
    # Write the contiguous first slice. Both kinds of overlapping peer see it.
    views[0]._copy_into(jt.array(np.full(8, -3, dtype=np.float32)).stop_grad().sync())
    expected = np.arange(1024, dtype=np.float32) + 1
    expected[:8] = -3
    del x
    for i, v in enumerate(views):
        step = 1 + i % 2
        np.testing.assert_array_equal(v.numpy(), expected[i:i + 8 * step:step])
    del v, views
    _collect()
    assert _stats()[1] == live


@regular
def test_data_capsule_survives_roundtrip(cuda):
    x = _source()
    assert x.location() == "device"
    exported = x.data
    assert x.location() == "cpu"
    x.migrate_to_gpu()
    assert x.location() == "device"
    x._copy_into(jt.array(np.full(1024, -5, dtype=np.float32)).stop_grad().sync())
    x.migrate_to_cpu()
    assert x.location() == "cpu"
    np.testing.assert_array_equal(x.numpy(), np.full(1024, -5))
    del x
    _collect()
    np.testing.assert_array_equal(exported, np.arange(1024) + 1)


@regular
@pytest.mark.parametrize("policy", [{}, {"use_sfrl_allocator": 0}, {"use_nfef_allocator": 1}],
                         ids=["default", "uncached", "nfef"])
def test_dlpack_export_survives_migration(cuda, policy):
    with jt.flag_scope(**policy):
        x = _source()
        v = x[8:520].sync()
        assert v.location() == "device"
        address = v._storage_address
        capsule = jt.to_dlpack(v)
        x.migrate_to_cpu()
        assert v.location() == x.location() == "cpu"
        x.data[:] = -99
        del x, v
        _collect()
        poison = [_source() * -1 for _ in range(4)]
        jt.sync(poison)
        imported = jt.from_dlpack(capsule, copy=False)
        assert imported.location() == "device" and imported._storage_address == address
        np.testing.assert_array_equal(imported.numpy(), np.arange(9, 521))


@regular
@pytest.mark.parametrize("sfrl", [1, 0])
def test_async_copy_wait_via_sibling(cuda, sfrl):
    with jt.flag_scope(use_sfrl_allocator=sfrl):
        src = _source(65536)
        dst = jt.array(np.zeros(65536, dtype=np.float32)).stop_grad().sync()
        a, b = src[16:-16].sync(), dst[8:-24].sync()
        sibling = dst.detach().sync()
        assert a.location() == b.location() == sibling.location() == "device"
        assert a._storage_address == src._storage_address + 64
        assert b._storage_address == dst._storage_address + 32
        jt.core._copy_into_async(b, a)
        del src, dst, a, b
        gc.collect()
        jt.core._copy_wait(sibling)
        expected = np.zeros(65536, dtype=np.float32)
        expected[8:-24] = np.arange(17, 65536 - 15)
        np.testing.assert_array_equal(sibling.numpy(), expected)


@regular
@pytest.mark.parametrize("sfrl", [1, 0])
def test_fetch_keeps_offset_views_alive(cuda, sfrl):
    with jt.flag_scope(use_sfrl_allocator=sfrl):
        src = _source(65536)
        a, b = src[5:32773].sync(), src[32768:].sync()
        assert a.location() == b.location() == "device"
        assert a._storage_address == src._storage_address + 20
        got = []
        jt.fetch(a, b, lambda *arrays: got.extend(x.copy() for x in arrays))
        del a, b, src
        jt.sync_all()
        pressure = [(_source(65536) * -1).sync() for _ in range(3)]
        jt.sync_all(True)
        for _ in range(3):
            if got:
                break
            # A subsequent fetch drains completed host callbacks.
            jt.fetch(pressure[0][:1], lambda *_: None)
            jt.sync_all(True)
        assert len(got) == 2
        np.testing.assert_array_equal(got[0], np.arange(6, 32774))
        np.testing.assert_array_equal(got[1], np.arange(32769, 65537))


@regular
@pytest.mark.parametrize("policy", [{"use_stat_allocator": 1}, {"use_stat_allocator": 2},
                                    {"use_nfef_allocator": 1}], ids=["inner", "outer", "nfef"])
@pytest.mark.parametrize("promote", [False, True])
def test_where_shrink_keeps_requested_capacity(location, policy, promote):
    with jt.flag_scope(**policy):
        mask = np.zeros(1024, dtype=bool)
        mask[[3, 27, 52, 1001]] = True
        indices = jt.where(jt.array(mask))[0].sync()
        assert indices.location() == location
        assert tuple(indices.shape) == (4,)
        assert indices._physical_storage_nbytes() == 1024 * np.dtype(str(indices.dtype)).itemsize
        before = _stats()[0]
        if promote:
            tail = indices[1:].sync()
            assert _stats()[0] == before + 1
            assert tail._physical_storage_nbytes() == indices._physical_storage_nbytes()
            del indices
            np.testing.assert_array_equal(tail.numpy(), [27, 52, 1001])
            del tail
        else:
            np.testing.assert_array_equal(indices.numpy(), [3, 27, 52, 1001])
            del indices
        _collect()


@regular
@pytest.mark.parametrize("promote", [False, True])
def test_where_emptied_output_migrates_across_devices(cuda, promote):
    with jt.no_grad():
        mask = jt.zeros((1024,), dtype="bool").sync()
        indices = jt.where(mask)[0].sync()
        assert indices.location() == "device"
        assert tuple(indices.shape) == (0,)
        assert indices._physical_storage_nbytes() == 1024 * np.dtype(str(indices.dtype)).itemsize
        alias = indices[:].sync() if promote else None
        # Migrate GPU -> CPU -> GPU (triggers migrate_sole_owner when !promote,
        # migrate_storage_group when promote).
        with jt.flag_scope(use_cuda=0):
            (indices + 1).sync()
            assert indices.location() == "cpu"
            if alias is not None:
                assert alias.location() == "cpu"
                assert alias._storage_address == indices._storage_address
        with jt.flag_scope(use_cuda=1):
            (indices + 1).sync()
            assert indices.location() == "device"
            if alias is not None:
                assert alias.location() == "device"
                assert alias._storage_address == indices._storage_address
        assert tuple(indices.numpy().shape) == (0,)
        del alias, indices, mask
        _collect()


def _version_id(x):
    return x._saved_storage_version()[1]


@regular
def test_capture_cow_preserves_version_classes(cuda):
    runner = jt.capture_step(lambda x: x * 2 + 1)
    mark = jt.core._step_cudagraph_mark_step_begin

    def feed(n):
        return jt.array(np.full((32, 64), n, dtype=np.float32)).stop_grad().sync()

    try:
        with jt.no_grad():
            for n in range(6):
                mark()
                runner(feed(n))
            assert runner.stats["graph"] > 0, runner.graph_refused
            mark()
            a = runner(feed(3))
            b, c = a.detach().sync(), a._storage_data_alias().sync()
            original = a._storage_address
            assert original == b._storage_address == c._storage_address
            assert _version_id(a) == _version_id(b) != _version_id(c)
            graphs = runner.stats["graph"]
            # Same epoch forces the preceding direct result out of graph storage.
            next_result = runner(feed(7))
            assert runner.stats["graph"] > graphs
            assert a._storage_address != original
            assert a._storage_address == b._storage_address == c._storage_address
            assert _version_id(a) == _version_id(b) != _version_id(c)
            for snapshot in (a, b, c):
                np.testing.assert_array_equal(snapshot.numpy(), np.full((32, 64), 7))
            np.testing.assert_array_equal(next_result.numpy(), np.full((32, 64), 15))
    finally:
        runner.invalidate()


@regular
@pytest.mark.parametrize("reuse", [0, 1, 2])
@pytest.mark.parametrize("worker", [0, 1])
def test_reuse_respects_exported_input(location, reuse, worker):
    with jt.flag_scope(reuse_dying_inputs=reuse, async_execution=worker,
                       auto_flush_ops=8, async_min_caller_us=0), jt.no_grad():
        x = _source(65536)
        assert x.location() == location
        view = x[16:-16].sync()
        exported = view.data
        expected = np.arange(17, 65536 - 15, dtype=np.float32)
        # Release the exporting view's graph name before the last consumer runs.
        del view
        result = x * 2 + 1
        del x
        for _ in range(12):
            result = (result + 2) * 0.5
        result.sync()
        assert result.location() == location
        ref = (np.arange(65536, dtype=np.float32) + 1) * 2 + 1
        for _ in range(12):
            ref = (ref + 2) * 0.5
        np.testing.assert_allclose(result.numpy(), ref, rtol=1e-6)
        np.testing.assert_array_equal(exported, expected)


@pytest.mark.skipif(not SWAP_BUILD, reason="manual: requires a separate JT_SAVE_MEM=1 build")
def test_swap_skips_shared_and_pinned_storage(location):
    with jt.no_grad():
        shared, pinned, unique = (_source(65536) for _ in range(3))
        alias = shared.reshape((256, 256)).sync()
        assert alias._storage_address == shared._storage_address
        export = jt.to_dlpack(pinned)
        before = _stats()[0]
        temporary = jt.to_dlpack(unique)
        assert _stats()[0] == before + 1
        del temporary
        gc.collect()
        assert shared.location() == pinned.location() == unique.location() == location
        limit = {"cpu_mem_limit": 1} if location == "cpu" else {"device_mem_limit": 1}
        with jt.flag_scope(**limit):
            pressure = jt.empty((65536,), dtype="float32").sync()
            assert pressure.location() == location
            assert shared.location() == alias.location() == pinned.location() == location
            assert unique.location() == ("disk" if location == "cpu" else "cpu")
        del export, alias
        expected = np.arange(65536, dtype=np.float32) + 1
        for x in (unique, pinned, shared):
            np.testing.assert_array_equal((x + 1).numpy(), expected + 1)
