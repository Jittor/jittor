"""Regression contracts for ACL native fast paths, NZ weight cache, and AscendC kernels."""

import gc

import numpy as np
import pytest
import jittor as jt
from jittor import nn

from _helpers import capability as _test_capability
from jittor._runtime.graph_replay import GraphReplay


@pytest.fixture(autouse=True)
def _require_acl_device():
    if not _test_capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required for ACL perf contracts")
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        yield
    gc.collect()
    assert jt.core.backend_fallback_count() == before


def test_nz_cache_graph_replay_dynamic_rhs_input():
    """Dynamic GraphReplay inputs passed as RHS matmul operands must not freeze in NZ cache."""
    rng = np.random.RandomState(5101)
    # M=512, K=512, N=1024 satisfies fp32_nz_roofline_admit for both FP32 (M>=K, N>K) and HF32 (M<=K).
    lhs_np = rng.randn(512, 512).astype(np.float32) * 0.05
    lhs = jt.array(lhs_np).stop_grad()
    lhs.sync(True, False)

    class DynamicRhs(jt.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("lhs", lhs)

        def execute(self, w_dyn):
            return nn.linear(self.lhs, w_dyn)

    replay = GraphReplay(DynamicRhs())
    try:
        with jt.no_grad():
            for step in range(8):
                w_np = rng.randn(1024, 512).astype(np.float32) * (0.05 + 0.02 * step)
                w = jt.array(w_np).stop_grad()
                out = replay(w)
                out.sync(True, False)
                expected = lhs_np @ w_np.T
                np.testing.assert_allclose(out.numpy(), expected, rtol=1e-3, atol=2e-3)
        assert replay.stats["replayed"] >= 4
    finally:
        replay.invalidate()


def test_nz_cache_step_capture_dynamic_rhs_input():
    """Dynamic capture_step inputs passed as RHS matmul operands must not freeze in NZ cache."""
    rng = np.random.RandomState(5102)
    lhs_np = rng.randn(512, 512).astype(np.float32) * 0.05
    lhs = jt.array(lhs_np).stop_grad()
    lhs.sync(True, False)

    @jt.capture_step
    def step_fn(w_dyn):
        return nn.linear(lhs, w_dyn)

    try:
        with jt.no_grad():
            for step in range(8):
                w_np = rng.randn(1024, 512).astype(np.float32) * (0.04 + 0.015 * step)
                w = jt.array(w_np).stop_grad()
                out = step_fn(w)
                out.sync(True, False)
                expected = lhs_np @ w_np.T
                np.testing.assert_allclose(out.numpy(), expected, rtol=1e-3, atol=2e-3)
        assert step_fn.stats["replayed"] >= 4
    finally:
        step_fn.invalidate()


def test_nz_cache_coherency_data_swap_slice_mutation_and_gc():
    """NZ cache must invalidate on .data swap, non-zero-offset slice write, free, and gc."""
    rng = np.random.RandomState(5103)
    x_np = rng.randn(512, 512).astype(np.float32) * 0.05
    w1_np = rng.randn(1024, 512).astype(np.float32) * 0.05
    w2_np = rng.randn(1024, 512).astype(np.float32) * 0.08
    patch_np = rng.randn(100, 512).astype(np.float32) * 0.2

    x = jt.array(x_np).stop_grad()
    w = jt.array(w1_np).stop_grad()
    jt.sync([x, w], True, False)

    with jt.no_grad():
        # Warm NZ cache entry.
        y1 = nn.linear(x, w)
        y1.sync(True, False)
        np.testing.assert_allclose(y1.numpy(), x_np @ w1_np.T, rtol=1e-3, atol=2e-3)

        # (a) Non-zero-offset slice mutation must invalidate cached NZ layout.
        w[100:200] = jt.array(patch_np)
        w.sync(True, False)
        w_mut_np = w1_np.copy()
        w_mut_np[100:200] = patch_np
        y_mut = nn.linear(x, w)
        y_mut.sync(True, False)
        np.testing.assert_allclose(y_mut.numpy(), x_np @ w_mut_np.T, rtol=1e-3, atol=2e-3)

        # (b) .data swap must bump storage version / invalidate even if allocator reuses memory.
        w.data = jt.array(w2_np).stop_grad()
        w.sync(True, False)
        y2 = nn.linear(x, w)
        y2.sync(True, False)
        np.testing.assert_allclose(y2.numpy(), x_np @ w2_np.T, rtol=1e-3, atol=2e-3)

        # (c) Captured graph using an NZ weight must drop the stale device graph via
        # graph_external_cache_invalidation_gen and re-record when the weight's HBM
        # buffer is mutated in place at the same address (without moving mem_ptr).
        ext_weight = [w]

        class ClosureLinear(jt.Module):
            def execute(self, inp):
                return nn.linear(inp, ext_weight[0])

        mod = ClosureLinear()
        replay = GraphReplay(mod)
        try:
            for _ in range(5):
                yr = replay(x)
                yr.sync(True, False)
                np.testing.assert_allclose(yr.numpy(), x_np @ w2_np.T, rtol=1e-3, atol=2e-3)
            assert replay.stats["replayed"] >= 3
            assert replay.stats["graph"] >= 1
            graph_before = replay.stats["graph"]
            w2_mut_np = w2_np.copy()
            w2_mut_np[200:300] = patch_np
            w_ptr_before = w.var_ptr
            w._copy_into(jt.array(w2_mut_np).stop_grad(), True)
            assert w.var_ptr == w_ptr_before
            yr2 = replay(x)
            yr2.sync(True, False)
            np.testing.assert_allclose(yr2.numpy(), x_np @ w2_mut_np.T, rtol=1e-3, atol=2e-3)
            # Stale device graph must be dropped rather than replayed with stale NZ weights.
            assert replay.stats["graph"] == graph_before
            assert not replay._cuda_graph
            # Subsequent calls must re-record a fresh device graph with the updated weight.
            for _ in range(4):
                yr3 = replay(x)
                yr3.sync(True, False)
                np.testing.assert_allclose(yr3.numpy(), x_np @ w2_mut_np.T, rtol=1e-3, atol=2e-3)
            assert replay.stats["graph"] > graph_before
        finally:
            replay.invalidate()

        # Also verify registered module parameter slice mutation invalidates GraphReplay.
        class ParamLinear(jt.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight

            def execute(self, inp):
                return nn.linear(inp, self.weight)

        pmod = ParamLinear(w)
        preplay = GraphReplay(pmod)
        try:
            for _ in range(5):
                yp = preplay(x)
                yp.sync(True, False)
                np.testing.assert_allclose(yp.numpy(), x_np @ w2_mut_np.T, rtol=1e-3, atol=2e-3)
            assert preplay.stats["replayed"] >= 3
            assert preplay.stats["graph"] >= 1
            p_graph_before = preplay.stats["graph"]
            w[300:400] = jt.array(patch_np)
            w.sync(True, False)
            w2_mut2_np = w2_mut_np.copy()
            w2_mut2_np[300:400] = patch_np
            yp2 = preplay(x)
            yp2.sync(True, False)
            np.testing.assert_allclose(yp2.numpy(), x_np @ w2_mut2_np.T, rtol=1e-3, atol=2e-3)
            assert preplay.stats["graph"] == p_graph_before
        finally:
            preplay.invalidate()

        # (d) Freeing weight + jt.gc() must reclaim NZ cache safely and keep later ops exact.
        ext_weight.clear()
        del mod, pmod, w
        gc.collect()
        jt.gc()
        w3_np = rng.randn(1024, 512).astype(np.float32) * 0.06
        w3 = jt.array(w3_np).stop_grad()
        y3 = nn.linear(x, w3)
        y3.sync(True, False)
        np.testing.assert_allclose(y3.numpy(), x_np @ w3_np.T, rtol=1e-3, atol=2e-3)


def test_nz_cache_unaligned_slice_and_async_execution():
    """Unaligned slices decline NZ packing safely; async_execution=1 keeps exact inference."""
    rng = np.random.RandomState(5104)
    x_np = rng.randn(512, 512).astype(np.float32) * 0.05
    big_np = rng.randn(1030, 512).astype(np.float32) * 0.05
    # Slice offset by 1 float on flat storage (4 B unaligned).
    flat_np = rng.randn(1024 * 512 + 3).astype(np.float32) * 0.05

    with jt.no_grad():
        x = jt.array(x_np).stop_grad()
        flat = jt.array(flat_np).stop_grad()
        w_unaligned = flat[1 : 1 + 1024 * 512].reshape(1024, 512)
        jt.sync([x, w_unaligned], True, False)
        y_u = nn.linear(x, w_unaligned)
        y_u.sync(True, False)
        expected_u = x_np @ flat_np[1 : 1 + 1024 * 512].reshape(1024, 512).T
        np.testing.assert_allclose(y_u.numpy(), expected_u, rtol=1e-3, atol=2e-3)

        # Exercise NZ weight cache under async_execution=1 with jt.no_grad().
        w = jt.array(big_np[:1024]).stop_grad()
        w.sync(True, False)
        with jt.flag_scope(async_execution=1):
            for _ in range(4):
                ya = nn.linear(x, w)
                ya.sync(True, False)
                np.testing.assert_allclose(ya.numpy(), x_np @ big_np[:1024].T, rtol=1e-3, atol=2e-3)


def test_mapped_matmul_grad_check_graph_and_version_checks():
    """Wrapped matmul operand grads must satisfy check_graph=1 and detect in-place mutation."""
    rng = np.random.RandomState(5105)
    a_np = rng.randn(16, 32).astype(np.float32) * 0.1
    b_np = rng.randn(24, 32).astype(np.float32) * 0.1

    with jt.flag_scope(check_graph=1):
        a = jt.array(a_np)
        b = jt.array(b_np)
        y = jt.matmul(a, b.transpose(1, 0))
        jt.graph_check()
        loss = y.sum()
        da, db = jt.grad(loss, [a, b])
        jt.sync([da, db], True, False)
        jt.graph_check()
        np.testing.assert_allclose(
            da.numpy(), np.ones((16, 24), dtype=np.float32) @ b_np, rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            db.numpy(), np.ones((24, 16), dtype=np.float32) @ a_np, rtol=1e-4, atol=1e-4
        )

    # In-place mutation of the non-transposed operand `a` in `a @ b.T` must raise.
    a2 = jt.array(a_np)
    b2 = jt.array(b_np)
    jt.sync([a2, b2], True, False)
    y2 = jt.matmul(a2, b2.transpose(1, 0))
    loss2 = y2.sum()
    a2[0:1] = jt.zeros((1, 32), dtype="float32")
    a2.sync(True, False)
    with pytest.raises(RuntimeError):
        db2 = jt.grad(loss2, b2)
        db2.sync(True, False)


@pytest.mark.parametrize("bg_val", [-5.0, 0.0, 5.0, float("-inf"), float("inf")])
def test_ascendc_maxpool2x2_nan_propagation_and_return_indices(bg_val):
    """2x2 MaxPool2d must propagate NaN in all 4 window slots (train & no_grad) and return int64 indices."""
    # Shape [16, 64, 8, 8] has NC=1024 >= 1024, HW=64 <= 512, W%8==0, H%2==0 so BOTH
    # no_grad (write_idx==0) and training (write_idx==1) execute jt_maxpool2x2_fwd_kernel.
    base = np.full((16, 64, 8, 8), bg_val, dtype=np.float32)
    # Place NaN in tl (c=0), tr (c=1), bl (c=2), br (c=3) of output window (0, 0).
    base[0, 0, 0, 0] = np.nan
    base[0, 1, 0, 1] = np.nan
    base[0, 2, 1, 0] = np.nan
    base[0, 3, 1, 1] = np.nan

    pool = nn.MaxPool2d(2, stride=2)

    # Inference (no_grad, write_idx == 0)
    with jt.no_grad():
        x_inf = jt.array(base).stop_grad()
        y_inf = pool(x_inf)
        y_inf.sync(True, False)
        y_np = y_inf.numpy()
        for c in range(4):
            assert np.isnan(y_np[0, c, 0, 0]), f"no_grad slot {c} dropped NaN vs {bg_val}"
        assert y_np[0, 4, 0, 0] == bg_val

    # Training (write_idx == 1)
    x_tr = jt.array(base)
    y_tr = pool(x_tr)
    y_tr.sync(True, False)
    y_tr_np = y_tr.numpy()
    for c in range(4):
        assert np.isnan(y_tr_np[0, c, 0, 0]), f"train slot {c} dropped NaN vs {bg_val}"
    assert y_tr_np[0, 4, 0, 0] == bg_val

    # return_indices=True must return int64 indices matching PyTorch/Jittor contract.
    if np.isfinite(bg_val):
        rng = np.random.RandomState(5106)
        v_np = rng.randn(1, 2, 8, 8).astype(np.float32)
        pool_idx = nn.MaxPool2d(2, stride=2, return_indices=True)
        out_val, out_idx = pool_idx(jt.array(v_np))
        jt.sync([out_val, out_idx], True, False)
        assert str(out_idx.dtype) == "int64"
        assert tuple(out_val.shape) == (1, 2, 4, 4)
        assert tuple(out_idx.shape) == (1, 2, 4, 4)


def test_acl_fast_paths_hooks_dispatch_alias_and_edge_cases():
    """ACL C++ fast paths must honor grad_hook, _jt_op_dispatch, autograd_alias, BF16 tanh, and bounds."""
    rng = np.random.RandomState(5107)

    # 1. Native C++ register_hook on pending Add feeding LayerNorm must still fire.
    hook_fired = []
    ln = nn.LayerNorm(16)
    a = jt.array(rng.randn(4, 16).astype(np.float32))
    b = jt.array(rng.randn(4, 16).astype(np.float32))
    s = a + b
    s.register_hook(lambda g: (hook_fired.append(True), g)[1])
    y = ln(s)
    da = jt.grad(y.sum(), a)
    da.sync(True, False)
    assert len(hook_fired) == 1

    # 2. Custom _jt_op_dispatch on weight/bias must NOT be bypassed by acl_fast_linear.
    dispatched = []
    x = jt.array(rng.randn(4, 8).astype(np.float32))
    w = jt.array(rng.randn(6, 8).astype(np.float32))
    bias = jt.array(rng.randn(6).astype(np.float32))
    bias._jt_op_dispatch = lambda op_name, *args, **kwargs: jt.zeros((4, 6), dtype="float32")
    assert jt.core._acl_fast_linear(x, w, bias) is None
    w._jt_op_dispatch = lambda op_name, *args, **kwargs: (
        dispatched.append(op_name),
        jt.zeros((4, 6), dtype="float32"),
    )[1]
    out_d = nn.linear(x, w, bias)
    out_d.sync(True, False)
    assert dispatched == ["linear"]

    # 3. Autograd view alias history must not be bypassed by ACL C++ fast paths.
    with jt.autograd.policy_scope(jt.autograd.EXPLICIT_REQUIRES_GRAD):
        base = jt.array(rng.randn(4, 8).astype(np.float32))
        base.requires_grad_(True)
        view = base.reshape(4, 8)
        # Populated autograd_alias forces the C++ fast path to decline so VarHolder::grad_input() runs.
        assert jt.core._acl_fast_relu(view) is None
        act = nn.relu(view)
        loss_v = act.sum()
        g_base = jt.grad(loss_v, base)
        g_base.sync(True, False)
        np.testing.assert_allclose(
            g_base.numpy(), (base.numpy() > 0).astype(np.float32), rtol=1e-5, atol=1e-5
        )

        # Stale view created in no_grad whose base is mutated inplace must raise on use.
        z = base * 2.0
        with jt.no_grad():
            stale_view = z.reshape(4, 8)
        z[0:1] = jt.ones((1, 8), dtype="float32")
        assert jt.core._acl_fast_relu(stale_view) is None
        with pytest.raises(RuntimeError):
            nn.relu(stale_view)

    # 4. BF16 GELU with approximate='tanh' must match reference (not crash/skip).
    if jt.backends.acl.kernels._soc.supports_bfloat16():
        xb_np = rng.randn(4, 16).astype(np.float32)
        xb = jt.array(xb_np).cast("bfloat16")
        yb = nn.gelu(xb, approximate="tanh")
        yb.sync(True, False)
        assert str(yb.dtype) == "bfloat16"
        ref = 0.5 * xb_np * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (xb_np + 0.044715 * (xb_np**3))))
        np.testing.assert_allclose(yb.cast("float32").numpy(), ref, rtol=2e-2, atol=2e-2)

    # 5. Conv2d negative-numerator (size=2, k=3, stride=2, pad=0 => num=-1) must decline & raise.
    x_small = jt.zeros((1, 3, 2, 2), dtype="float32")
    w_small = jt.zeros((4, 3, 3, 3), dtype="float32")
    assert jt.core._acl_fast_conv2d(x_small, w_small, None, 2, 0, 1, 1) is None
    with pytest.raises((RuntimeError, ValueError, jt.JittorShapeError)):
        bad_conv = jt.core.ops.mapped_conv2d(x_small, w_small, [], [2, 2], [0, 0], [1, 1], 1, False)
        bad_conv.sync(True, False)

    # 6. Zero-spatial MaxPool2d with padding=1 must decline & raise cleanly (no null-pointer launch).
    x_empty = jt.zeros((1, 3, 0, 4), dtype="float32")
    assert jt.core._acl_fast_max_pool2d(x_empty, 2, 2, 1, False, False) is None
    with pytest.raises((RuntimeError, ValueError, jt.JittorShapeError)):
        bad_pool = jt.core.ops.mapped_max_pool2d(
            x_empty, [2, 2], [2, 2], [1, 1], [1, 1], False, False
        )[0]
        bad_pool.sync(True, False)


def test_optim_fused_sgd_cpu_fallback_and_standalone_backward():
    """SGD must fall back cleanly for explicit CPU params and sync standalone backward()."""
    rng = np.random.RandomState(5108)

    # 1. Explicit CPU parameter with SGD while use_cuda=1 must fall back cleanly.
    w_cpu_np = rng.randn(8, 8).astype(np.float32)
    x_cpu_np = rng.randn(4, 8).astype(np.float32)
    w_cpu = jt.array(w_cpu_np).cpu()
    x_cpu = jt.array(x_cpu_np).cpu()
    opt_cpu = jt.optim.SGD([w_cpu], lr=0.1, momentum=0.9)
    loss_cpu = (x_cpu @ w_cpu).sum()
    opt_cpu.step(loss_cpu)
    w_cpu.sync(True, False)
    grad_ref = x_cpu_np.T @ np.ones((4, 8), dtype=np.float32)
    np.testing.assert_allclose(w_cpu.numpy(), w_cpu_np - 0.1 * grad_ref, rtol=1e-4, atol=1e-4)

    # 2. Standalone optimizer.backward(loss) must materialize grads across micro-batches.
    w_np = rng.randn(8, 8).astype(np.float32)
    x1_np = rng.randn(4, 8).astype(np.float32)
    x2_np = rng.randn(4, 8).astype(np.float32)
    w = jt.array(w_np)
    opt = jt.optim.SGD([w], lr=0.1)
    opt.zero_grad()
    opt.backward((jt.array(x1_np) @ w).sum())
    g_slot = opt.param_groups[0]["grads"][0]
    assert g_slot.is_finished
    opt.backward((jt.array(x2_np) @ w).sum())
    assert opt.param_groups[0]["grads"][0].is_finished
    opt.step()
    w.sync(True, False)
    expected_g = (x1_np + x2_np).T @ np.ones((4, 8), dtype=np.float32)
    np.testing.assert_allclose(w.numpy(), w_np - 0.1 * expected_g, rtol=1e-4, atol=1e-4)


def test_transpose_of_gemm_fold_grad_and_precision_semantics():
    """Transpose-of-GEMM fold must honor requires_grad_ toggling and float32_precision."""
    rng = np.random.RandomState(5109)
    a_np = rng.randn(16, 32).astype(np.float32) * 0.1
    b_np = rng.randn(24, 32).astype(np.float32) * 0.1

    a = jt.array(a_np)
    b = jt.array(b_np)
    a.requires_grad_(False)
    y = jt.matmul(a, b.transpose(1, 0)).transpose(1, 0)
    db = jt.grad(y.sum(), b)
    db.sync(True, False)
    np.testing.assert_allclose(
        db.numpy(), np.ones((24, 16), dtype=np.float32) @ a_np, rtol=1e-4, atol=1e-4
    )

    # Toggle requires_grad back on and verify both gradients match.
    a.requires_grad_(True)
    y2 = jt.matmul(a, b.transpose(1, 0)).transpose(1, 0)
    da2, db2 = jt.grad(y2.sum(), [a, b])
    jt.sync([da2, db2], True, False)
    np.testing.assert_allclose(
        da2.numpy(), np.ones((16, 24), dtype=np.float32) @ b_np, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        db2.numpy(), np.ones((24, 16), dtype=np.float32) @ a_np, rtol=1e-4, atol=1e-4
    )


def test_acl_codeop_mutable_data_map():
    """Custom jt.code(..., backend='acl') using mutable data['k'] must still compile and run."""
    x = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    out = jt.code(
        x.shape,
        x.dtype,
        [x],
        cuda_header='#include "acl_jittor.h"\n',
        cuda_src="""
        data["touched"] = 1;
        auto ret = aclrtMemcpyAsync(
            out0_p, out0->size, in0_p, in0->size,
            ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
        CHECK(ret == ACL_SUCCESS);
        """,
        data={"touched": 0},
        backend="acl",
    )
    out.sync(True, False)
    np.testing.assert_array_equal(out.numpy(), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
