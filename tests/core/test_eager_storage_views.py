"""Eager storage aliases must preserve the native lazy graph and its gradients."""
import numpy as np
import pytest

import jittor as jt
import jittor_utils
from _helpers import capability


@pytest.fixture(params=[0, 1], ids=["off", "on"], autouse=True)
def eager(request):
    with jt.flag_scope(eager_storage_views=request.param):
        # Swapping is a separate build. It disables eager aliases in both modes.
        yield bool(request.param) and not jittor_utils.save_mem_build_flags()


def require_cuda():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA compiler and device required")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        require_cuda()
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield "device" if request.param == "cuda" else "cpu"


def source():
    return jt.array(np.arange(24, dtype=np.float32)).sync()


@pytest.mark.parametrize("make, offset", [
    pytest.param(lambda x: x.reshape(6, 4), 0, id="reshape"),
    pytest.param(lambda x: x[1:3], 24, id="row"),
    pytest.param(lambda x: x[:, 1:4], 4, id="columns"),
    pytest.param(lambda x: x._strided_view((2, 3), (6, 2), 1), 4, id="strided"),
    pytest.param(lambda x: x.expand(3, 4, 6), 0, id="broadcast"),
    pytest.param(lambda x: x.transpose(1, 0), 0, id="transpose"),
    pytest.param(lambda x: jt.reinterpret_view(x, (4, 6), "int32"), 0, id="reinterpret"),
    pytest.param(lambda x: jt.ops.clone(x), 0, id="clone"),
    pytest.param(lambda x: x.detach(), 0, id="detach"),
])
def test_materialized_alias(device, eager, make, offset):
    with jt.flag_scope(transpose_storage_view=1):
        x = jt.array(np.arange(24, dtype=np.float32).reshape(4, 6)).sync()
        assert x.location() == device
        before = jt.core._eager_storage_view_count()
        y = make(x)
        assert jt.core._eager_storage_view_count() - before == int(eager)
        assert y.is_finished == eager
        assert y.sync().location() == device
        assert y._storage_address == x._storage_address + offset


def test_lazy_expression(device):
    w = source()
    before = jt.core._eager_storage_view_count()
    y = (w * 2 + 1).reshape(4, 6)
    assert not y.is_finished
    assert jt.core._eager_storage_view_count() == before
    np.testing.assert_array_equal((y * 3).numpy(), (np.arange(24).reshape(4, 6) * 2 + 1) * 3)


def test_slice_backward(device):
    x = source()
    loss = x.reshape(4, 6)[:, 1:4].sum()
    expected = np.zeros((4, 6))
    expected[:, 1:4] = 1
    np.testing.assert_array_equal(jt.grad(loss, x).numpy(), expected.ravel())


def test_retained_higher_order(device):
    x = source()
    y = x.reshape(4, 6)[1:3]
    loss = (y * y).sum()
    first = jt.grad(loss, x, retain_graph=True)
    second = jt.grad(first.sum(), x, retain_graph=True)
    repeated = jt.grad(loss, x, retain_graph=False)
    mask = np.zeros(24)
    mask[6:18] = 2
    for g in (first, repeated):
        np.testing.assert_array_equal(g.numpy(), mask * np.arange(24))
    np.testing.assert_array_equal(second.numpy(), mask)


def test_released_graph(device):
    x = jt.ones(6).sync()
    # Leave the intermediate reshape without a Python holder.
    y = x.reshape(2, 3)[:1]
    loss = (y * y).sum()
    first = jt.grad(loss, x, retain_graph=False)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        jt.grad(loss, x)
    np.testing.assert_array_equal(first.numpy(), [2, 2, 2, 0, 0, 0])


def test_shared_view_sibling_losses(device):
    x = jt.array(np.array([2.0, 3.0], dtype=np.float32)).sync()
    # Intermediate reshape has no Python holder; h is shared by two losses.
    h = x.reshape(1, 2)[:, 1:]
    loss_a = (h * h).sum()
    loss_b = (h * 3.0).sum()
    ga = jt.grad(loss_a, x, retain_graph=False)
    gb = jt.grad(loss_b, x, retain_graph=False)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        jt.grad(loss_a, x)
    np.testing.assert_array_equal(ga.numpy(), [0.0, 6.0])
    np.testing.assert_array_equal(gb.numpy(), [0.0, 3.0])


def test_shared_view_bypass_loss_not_silently_dropped(device):
    with jt.flag_scope(missing_grad_error=1):
        x = jt.array(np.array([2.0, 3.0], dtype=np.float32)).sync()
        h = x.reshape(1, 2)[:, 1:]
        loss_a = (h * h).sum()
        loss_b = (h * 3.0).sum() + x.sum()
        ga = jt.grad(loss_a, x, retain_graph=False)
        gb = jt.grad(loss_b, x, retain_graph=False)
        np.testing.assert_array_equal(ga.numpy(), [0.0, 6.0])
        np.testing.assert_array_equal(gb.numpy(), [1.0, 4.0])


def test_independent_partial_backward(device):
    a = jt.array(np.array([2.0, 3.0], dtype=np.float32)).sync()
    b = jt.array(np.array([2.0, 3.0], dtype=np.float32)).sync()
    ra = a.reshape(1, 2)
    rb = b.reshape(1, 2)
    loss = (ra * ra).sum() + (rb * rb).sum()
    ga = jt.grad(loss, a, retain_graph=False)
    gb = jt.grad(loss, b, retain_graph=False)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        jt.grad(loss, a)
    np.testing.assert_array_equal(ga.numpy(), [4.0, 6.0])
    np.testing.assert_array_equal(gb.numpy(), [4.0, 6.0])


@pytest.mark.parametrize("kind, expect_second_raise, expected", [
    pytest.param("mul", True, [0.0, 6.0], id="h_mul_h"),
    pytest.param("exp", True, [0.0, float(np.exp(3.0))], id="h_exp"),
    pytest.param("sum", False, [1.0, 1.0], id="reshape_sum"),
])
@pytest.mark.parametrize("sync_first", [False, True], ids=["lazy", "synced"])
def test_saved_state_release_through_temporary_views(
    device, kind, expect_second_raise, expected, sync_first
):
    def build(x):
        if kind == "sum":
            return x.reshape(1, 2).sum()
        h = x.reshape(1, 2)[0, 1]
        return h * h if kind == "mul" else h.exp()

    # Non-retained backward: ops consuming saved forward state must reject a
    # second backward even when `loss` is held and upstream ops are pure views;
    # metadata-only derivatives (`reshape.sum()`) remain repeatable like PyTorch.
    x = jt.array(np.array([2.0, 3.0], dtype=np.float32)).sync()
    loss = build(x)
    g1 = jt.grad(loss, x, retain_graph=False)
    if sync_first:
        np.testing.assert_allclose(g1.numpy(), expected, rtol=1e-5, atol=1e-6)
    if expect_second_raise:
        with pytest.raises(RuntimeError, match="backward through the graph a second time"):
            jt.grad(loss, x, retain_graph=False)
    else:
        g2 = jt.grad(loss, x, retain_graph=False)
        np.testing.assert_allclose(g2.numpy(), expected, rtol=1e-5, atol=1e-6)
    if not sync_first:
        np.testing.assert_allclose(g1.numpy(), expected, rtol=1e-5, atol=1e-6)

    # Control: retain_graph=True allows repeated backward for all three expressions.
    xr = jt.array(np.array([2.0, 3.0], dtype=np.float32)).sync()
    loss_r = build(xr)
    gr1 = jt.grad(loss_r, xr, retain_graph=True)
    if sync_first:
        np.testing.assert_allclose(gr1.numpy(), expected, rtol=1e-5, atol=1e-6)
    gr2 = jt.grad(loss_r, xr, retain_graph=False)
    np.testing.assert_allclose(gr1.numpy(), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gr2.numpy(), expected, rtol=1e-5, atol=1e-6)


def test_independent_branch_across_detach_and_stop_grad(device):
    for cut in ("detach", "stop_grad"):
        x = jt.array(np.array([2.0, 3.0], dtype=np.float32)).sync()
        y = jt.array(np.array([4.0, 5.0], dtype=np.float32)).sync()
        u = x + 1.0
        d = u.detach() if cut == "detach" else u.stop_grad()
        loss = (d * y).sum() + x.sum()
        gy = jt.grad(loss, y, retain_graph=False)
        gx = jt.grad(loss, x, retain_graph=False)
        np.testing.assert_array_equal(gy.numpy(), [3.0, 4.0])
        np.testing.assert_array_equal(gx.numpy(), [1.0, 1.0])


def test_independent_branch_across_control_dependency(device):
    x = jt.array(np.array([2.0, 3.0], dtype=np.float32)).sync()
    p = x * x
    q = x + 1.0
    q._add_dependency([p])
    gp = jt.grad(p, x, retain_graph=False)
    gq = jt.grad(q, x, retain_graph=False)
    np.testing.assert_array_equal(gp.numpy(), [4.0, 6.0])
    np.testing.assert_array_equal(gq.numpy(), [1.0, 1.0])


def test_deleted_base(device):
    x = source()
    base = (x * 2).sync()
    y = base.reshape(4, 6)
    del base
    np.testing.assert_array_equal(jt.grad((y * y).sum(), x).numpy(), 8 * np.arange(24))


def test_batch_slice_grads(device):
    with jt.flag_scope(batch_slice_grads=4):
        x = source()
        loss = sum(x[i] * (i + 1) for i in range(8)) + x[2:6].sum()
        expected = np.zeros(24)
        expected[:8] = np.arange(1, 9)
        expected[2:6] += 1
        np.testing.assert_array_equal(jt.grad(loss.sum(), x).numpy(), expected)


def test_stride_zero_backward(device):
    x = source()
    y = x.expand(5, 24)
    assert y._storage_strides()[0] == 0
    np.testing.assert_array_equal(jt.grad((y * y).sum(), x).numpy(), 10 * np.arange(24))


@pytest.mark.parametrize("flag", ["check_graph", "keep_graph", "async_execution"])
def test_guard_transition(device, eager, flag):
    # save_mem is constexpr (JT_SAVE_MEM), so it cannot change mid-graph.
    x = source()
    old = x.reshape(4, 6)
    assert old.is_finished == eager
    with jt.flag_scope(**{flag: 1}):
        before = jt.core._eager_storage_view_count()
        new = x.reshape(4, 6)
        if flag != "async_execution":  # Async only guards an in-flight worker.
            assert not new.is_finished
            assert jt.core._eager_storage_view_count() == before
        np.testing.assert_array_equal(jt.grad((new * old).sum(), x).numpy(), 2 * np.arange(24))


def test_empty_view(device):
    x = source()
    before = jt.core._eager_storage_view_count()
    y = x[:0].reshape(0, 3)
    assert jt.core._eager_storage_view_count() == before
    assert y.numpy().shape == (0, 3)


def test_cpu_storage_under_cuda():
    require_cuda()
    with jt.flag_scope(use_cuda=0):
        x = source()
        assert x.location() == "cpu"
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        before = jt.core._eager_storage_view_count()
        y = x.reshape(4, 6)
        assert not y.is_finished
        assert jt.core._eager_storage_view_count() == before
        out = (y + 1).sync()
        assert out.location() == "device"
        np.testing.assert_array_equal(out.numpy(), np.arange(24).reshape(4, 6) + 1)


def test_explicit_host_copy_under_cuda():
    require_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x = source()._copy_to_cpu().sync()
        y = x.reshape(4, 6)
        assert y.sync().location() == "cpu"
        assert x.location() == "cpu"
        assert y._storage_address == x._storage_address
        np.testing.assert_array_equal(y.numpy(), np.arange(24).reshape(4, 6))


def test_async_submission_with_views():
    require_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error", async_execution=1,
                       auto_graph_replay=0, auto_flush_ops=1, async_flush_ops=1,
                       async_min_caller_us=0), jt.no_grad():
        x = jt.ones((128, 128)).sync()
        before = jt.core.async_exec_batches()
        products = [jt.matmul(x, x) for _ in range(4)]
        view = x.reshape(256, 64)
        result = (view + products[-1].reshape(256, 64)).sync()
        assert jt.core.async_exec_batches() > before
        assert result.location() == "device"
        np.testing.assert_array_equal(result.numpy(), np.full((256, 64), 129))


def test_async_host_source_migration_with_views():
    require_cuda()
    with jt.flag_scope(use_cuda=1, backend_fallback="error", async_execution=1,
                       auto_graph_replay=0, auto_flush_ops=1, async_flush_ops=1,
                       async_min_caller_us=0), jt.no_grad():
        before = jt.core.async_exec_batches()
        for step in range(8):
            with jt.flag_scope(use_cuda=0):
                base = np.full((128, 128), float(step + 1), dtype=np.float32)
                x = jt.array(base).sync()
                assert x.location() == "cpu"
            # Trigger async CUDA migration of CPU-resident `x`, then immediately
            # build storage views of `x` on the main thread while in-flight.
            products = [jt.matmul(x, x) for _ in range(3)]
            view = x.reshape(256, 64)
            sliced = view[:, :32]
            result = (sliced + products[-1].reshape(256, 64)[:, :32]).sync()
            assert result.location() == "device"
            expected = (step + 1) + 128.0 * ((step + 1) ** 2)
            np.testing.assert_array_equal(
                result.numpy(), np.full((256, 32), expected, dtype=np.float32)
            )
        assert jt.core.async_exec_batches() > before
