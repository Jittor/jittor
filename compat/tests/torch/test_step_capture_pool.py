"""Shape captures share scratch, while returned values and state stay valid."""
import gc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
import jittor as jt


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs are required')
def test_shape_captures_share_scratch_and_preserve_previous_results():
    def trajectory(compiled, shared=True):
        parameter = torch.nn.Parameter(torch.full((512,), .2, device='cuda'))
        optimizer = torch.optim.AdamW([parameter], lr=.01)

        def step(x):
            loss = (x * parameter).tanh().sin().exp().mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            return loss.detach(), parameter[:2].detach().clone()

        functions = [step, step] if shared else [lambda x: step(x), lambda x: step(x)]
        runners = [torch.compile(fn, mode='reduce-overhead') for fn in functions] if compiled else functions
        outputs, history = [], []
        for index in range(14):
            x = torch.full((1024 + 256 * (index % 2), 512), 1. + .03 * index, device='cuda')
            result = runners[index % 2](x)
            torch.cuda.synchronize()
            outputs.append(result)
            history.append((result[0].item(), parameter.detach().cpu().numpy().copy()))
        # The copied return of an earlier call must survive both recordings
        # writing their shared scratch on later calls.
        for result, (loss, values) in zip(outputs, history):
            np.testing.assert_allclose(result[0].cpu().numpy(), loss)
            np.testing.assert_allclose(result[1].cpu().numpy(), values[:2])
        reserved = 0
        if compiled:
            assert all(r.stats['graph'] >= 3 and r.refused is None for r in runners)
            pools = [r._pool for r in runners]
            assert (pools[0] is pools[1]) == shared
            reserved = sum(jt.core._graph_pool_stats(p.handle)[1] for p in set(pools))
            runners[0].invalidate()
            # Releasing one executable cannot invalidate the other's arena.
            runners[1](torch.full((1280, 512), 1.5, device='cuda'))
            torch.cuda.synchronize()
            assert runners[1].stats['graph'] >= 4
            runners[1].invalidate()
            del pools
        return history, reserved

    expected, _ = trajectory(False)
    shared, shared_bytes = trajectory(True)
    separate, separate_bytes = trajectory(True, shared=False)
    for actual in (shared, separate):
        for (loss, values), (want_loss, want_values) in zip(actual, expected):
            np.testing.assert_allclose(loss, want_loss, rtol=2e-6, atol=1e-7)
            np.testing.assert_allclose(values, want_values, rtol=2e-6, atol=1e-7)
    assert shared_bytes < separate_bytes
    gc.collect()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph arenas are required')
def test_live_tensor_outlives_a_released_pool_handle():
    pool = jt.core._graph_pool_create()
    token = jt.core._graph_pool_scope_begin(pool, True)
    try:
        value = torch.full((128,), 3., device='cuda')
        torch.cuda.synchronize()
    finally:
        jt.core._graph_pool_scope_end(token)
    jt.core._graph_pool_release(pool)
    jt.gc()
    assert value.device.type == 'cuda'
    np.testing.assert_array_equal(value.cpu().numpy(), np.full(128, 3.))
    with pytest.raises(RuntimeError, match='invalid or released graph pool'):
        jt.core._graph_pool_release(pool)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph arenas are required')
@torch.no_grad()
def test_shared_scratch_orders_graphs_launched_from_different_threads():
    def step(x):
        return x.tanh().sin().exp().sum().detach()

    runners = [torch.compile(step, mode='reduce-overhead') for _ in range(2)]
    shapes = [(1024, 512), (1280, 512)]
    for _ in range(7):
        for runner, shape in zip(runners, shapes):
            runner(torch.full(shape, .5, device='cuda'))
    torch.cuda.synchronize()
    assert runners[0]._pool is runners[1]._pool
    assert all(r.stats['graph'] >= 2 for r in runners), [
        (r.stats, r.refused, r._graph_refused) for r in runners]

    # Grad mode is thread-local. Replay with the same mode as capture.
    @torch.no_grad()
    def replay(runner, x):
        return runner(x)

    outputs = []
    # Each worker has its own CUDA per-thread stream. Keep returned values
    # until both workers have repeatedly reused the same scratch addresses.
    with ThreadPoolExecutor(max_workers=1) as first, ThreadPoolExecutor(max_workers=1) as second:
        for index in range(12):
            value = .1 + index * .03
            futures = [worker.submit(replay, runner, torch.full(shape, value, device='cuda'))
                       for worker, runner, shape in zip((first, second), runners, shapes)]
            outputs.extend((future.result(timeout=30), shape, value)
                           for future, shape in zip(futures, shapes))
    torch.cuda.synchronize()
    for output, shape, value in outputs:
        expected = np.exp(np.sin(np.tanh(np.float32(value)))) * np.prod(shape)
        np.testing.assert_allclose(output.cpu().numpy(), expected, rtol=2e-6)
    for runner in runners:
        runner.invalidate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph arenas are required')
def test_pool_scope_errors_restore_the_original_allocation_scope():
    first, second = jt.core._graph_pool_create(), jt.core._graph_pool_create()
    token = jt.core._graph_pool_scope_begin(first, True)
    try:
        with pytest.raises(RuntimeError, match='different graph pools cannot nest'):
            jt.core._graph_pool_scope_begin(second, True)
        with pytest.raises(RuntimeError, match='close in order'):
            jt.core._graph_pool_scope_end(token + 1)
        value = torch.full((128,), 4., device='cuda')
        torch.cuda.synchronize()
    finally:
        jt.core._graph_pool_scope_end(token)
    jt.core._graph_pool_release(first)
    jt.core._graph_pool_release(second)
    np.testing.assert_array_equal(value.cpu().numpy(), np.full(128, 4.))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs are required")
@pytest.mark.parametrize("change", ["replace", "mutate", "export"])
def test_folded_linear_input_is_revalidated_before_cuda_replay(change):
    from jittor._runtime.fallback import forbid_backend_fallbacks

    with torch.no_grad(), forbid_backend_fallbacks():
        dtype = torch.bfloat16
        weight = torch.ones((128, 64), device="cuda", dtype=dtype)
        bias = torch.full((128,), 0.5, device="cuda", dtype=dtype)
        context = torch.ones((64, 64), device="cuda", dtype=dtype)
        torch.cuda.synchronize()

        def forward(query, context):
            return query + torch.nn.functional.linear(context, weight, bias)

        run = torch.compile(forward, mode="reduce-overhead")

        def step(index, tokens, expected):
            query = torch.full((64, 128), float(index), device="cuda", dtype=dtype)
            output = run(query, tokens)
            assert output.device.type == "cuda" and output.dtype == dtype
            np.testing.assert_array_equal(output.float().cpu().numpy(),
                                          np.full((64, 128), expected))

        for index in range(6):
            step(index, context, 64.5 + index)
        assert run.stats["graph"] > 0
        assert [index for index, _ in run._capture.constant_inputs] == [1]
        if change == "mutate":
            context[:, :].fill_(0)
        elif change == "export":
            assert context.data_ptr()
        else:
            context = torch.zeros_like(context)
        value = 64.5 if change == "export" else 0.5
        for index in range(6):
            step(index, context, value + index)
        assert run.last_invalidated == "a folded input was replaced or mutated"
        assert run.refused is None and run._capture.constant_inputs == ()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocator is required")
def test_cuda_sfrl_large_segments_not_pinned_by_small_or_mid_tensors():
    jt.gc()
    torch.cuda.synchronize()
    # Allocate oversized (>20 MB) activations with a <1 MB rounding tail and a
    # 40 MB dedicated segment, then free them and allocate persistent small
    # (<=1 MB) and mid-sized (<=10 MB) tensors. Neither should pin the >20 MB
    # segments after jt.gc().
    tail_act = torch.empty((31 * 1024 * 1024 + 768 * 1024) // 4, dtype=torch.float32, device="cuda")
    big_act = torch.empty((40 * 1024 * 1024) // 4, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    small_keep = [torch.empty(4096, dtype=torch.float32, device="cuda") for _ in range(16)]
    del tail_act
    del big_act
    torch.cuda.synchronize()
    mid_keep = [torch.empty((2 * 1024 * 1024) // 4, dtype=torch.float32, device="cuda") for _ in range(4)]
    torch.cuda.synchronize()
    jt.gc()
    stats = torch.cuda.memory_stats()
    inactive_split = stats["inactive_split_bytes.all.current"]
    # The 32 MB and 40 MB segments must be released rather than pinned.
    assert inactive_split < 20 * 1024 * 1024, (
        f"Oversized segments pinned by small/mid tensors: inactive_split={inactive_split / 1048576:.1f} MiB"
    )
    del small_keep, mid_keep
    jt.gc()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs are required")
def test_graph_pool_pre_capture_trim_and_post_capture_retention():
    # Before any CUDA graph is recorded on a pool, larger warmup allocations
    # (>20 MiB dedicated segments) should trim stale smaller segments after
    # kTrimIdle allocations instead of pinning both side by side.
    pool = jt.core._graph_pool_create()
    token = jt.core._graph_pool_scope_begin(pool, True)
    try:
        stale_seg = torch.empty((24 * 1024 * 1024) // 4, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        del stale_seg
        # Advance alloc_count past kTrimIdle (16) and flush fast_bin.
        for _ in range(20):
            tmp = torch.empty(1024, dtype=torch.float32, device="cuda")
            tmp.sync()
            del tmp
        large_seg = torch.empty((36 * 1024 * 1024) // 4, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        reserved_bytes = jt.core._graph_pool_stats(pool)[1]
        assert reserved_bytes < 48 * 1024 * 1024, (
            f"Pre-capture graph pool failed to trim stale segment: reserved={reserved_bytes / 1048576:.1f} MiB"
        )
        del large_seg
    finally:
        jt.core._graph_pool_scope_end(token)
        jt.core._graph_pool_release(pool)
    gc.collect()
    jt.gc()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs are required")
def test_cudagraph_mark_step_begin_direct_output_and_default_snapshot_isolation():
    # Part A: With torch.compiler.cudagraph_mark_step_begin(), replay may return
    # the live CUDA graph output buffer directly (reusing its address across
    # steps) and returned tensors still outlive runner.invalidate().
    def fn(x):
        return (x * 2.0 + 1.0).relu()

    runner = torch.compile(fn, mode="reduce-overhead")
    with torch.no_grad():
        for i in range(6):
            torch.compiler.cudagraph_mark_step_begin()
            out = runner(torch.full((64, 128), float(i), device="cuda"))
        assert runner.stats["graph"] > 0 and runner.refused is None

        torch.compiler.cudagraph_mark_step_begin()
        y1 = runner(torch.full((64, 128), 3.0, device="cuda"))
        np.testing.assert_allclose(y1.cpu().numpy(), np.full((64, 128), 7.0), rtol=1e-6)
        ptr1 = y1.data_ptr()

        torch.compiler.cudagraph_mark_step_begin()
        y2 = runner(torch.full((64, 128), 5.0, device="cuda"))
        np.testing.assert_allclose(y2.cpu().numpy(), np.full((64, 128), 11.0), rtol=1e-6)
        ptr2 = y2.data_ptr()
        assert ptr1 == ptr2

        # Same-pointer Copy #1 skip: reusing the exact input buffer works cleanly.
        reused_x = torch.full((64, 128), 4.0, device="cuda")
        torch.compiler.cudagraph_mark_step_begin()
        y3 = runner(reused_x)
        np.testing.assert_allclose(y3.cpu().numpy(), np.full((64, 128), 9.0), rtol=1e-6)

        runner.invalidate()
        jt.gc()
        np.testing.assert_allclose(y3.cpu().numpy(), np.full((64, 128), 9.0), rtol=1e-6)

    # Part B: A new capture on the same thread that never calls
    # cudagraph_mark_step_begin() must NOT inherit the earlier epoch and must
    # preserve snapshot isolation across every returned tensor.
    def fn2(x):
        return (x * 3.0 - 2.0).relu()

    runner2 = torch.compile(fn2, mode="reduce-overhead")
    kept = []
    with torch.no_grad():
        for i in range(8):
            val = float(i + 1)
            out = runner2(torch.full((64, 128), val, device="cuda"))
            kept.append((out, val * 3.0 - 2.0))
        assert runner2.stats["graph"] > 0 and runner2.refused is None
        assert kept[-1][0].data_ptr() != kept[-2][0].data_ptr()
        for out, expected in kept:
            np.testing.assert_allclose(out.cpu().numpy(), np.full((64, 128), expected), rtol=1e-6)
    runner2.invalidate()

    # Part C: Training step returning both scalar loss and ready-storage-alias
    # gradient under cudagraph_mark_step_begin() matches eager numerically.
    x_param = torch.nn.Parameter(torch.linspace(-0.5, 0.5, 16 * 32, device="cuda").reshape(16, 32))

    def train_step(scale, target):
        x_param.grad = None
        loss = torch.nn.functional.cross_entropy(x_param * scale, target)
        loss.backward()
        return loss.detach(), x_param.grad

    compiled_step = torch.compile(train_step, mode="reduce-overhead")
    for i in range(8):
        scale = torch.full((16, 32), 1.0 + 0.05 * i, device="cuda")
        target = torch.arange(16, device="cuda", dtype=torch.int64) % 32
        e_loss, e_grad = train_step(scale, target)
        e_loss_np = e_loss.cpu().numpy().copy()
        e_grad_np = e_grad.cpu().numpy().copy()
        torch.compiler.cudagraph_mark_step_begin()
        c_loss, c_grad = compiled_step(scale, target)
        np.testing.assert_allclose(c_loss.cpu().numpy(), e_loss_np, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(c_grad.cpu().numpy(), e_grad_np, rtol=1e-5, atol=1e-6)
    assert compiled_step.stats["graph"] > 0 and compiled_step.refused is None
    compiled_step.invalidate()
    del runner, runner2, compiled_step, x_param, kept, y1, y2, y3, reused_x, c_loss, c_grad, e_loss, e_grad
    gc.collect()
    jt.gc()


def test_step_capture_guarded_predicate_concat_scan_and_sdpa_mask():
    """P4-1: concat + cumsum (fast_scan) causal mask guards & cuDNN _mask_terms capture cleanly."""
    if not jt.has_cuda or not jt.core.graph_capture_supported():
        pytest.skip("CUDA graph capture unavailable")
    from jittor._runtime import step_capture as _step_capture

    with jt.flag_scope(use_cuda=1):
        def fn(q, k, v, pos_ids):
            # Mirrors transformers 5.x masking_utils packed-sequence check (diff->concat + cumsum->fast_scan)
            diffs = torch.cat([torch.ones_like(pos_ids[:, :1]), pos_ids[:, 1:] - pos_ids[:, :-1]], dim=-1)
            is_packed = bool(_step_capture.guarded_predicate(((diffs <= 0).cumsum(-1) > 0).any()))
            seq = q.shape[2]
            idx = torch.arange(seq, device="cuda")
            causal_mask = idx.unsqueeze(0) <= idx.unsqueeze(1)
            attn_mask = causal_mask.unsqueeze(0).unsqueeze(0)
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            return out + (1.0 if is_packed else 0.0)

        q = torch.randn(1, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(32, device="cuda", dtype=torch.int64).unsqueeze(0)
        jt.sync_all(True)

        with torch.no_grad():
            ref = fn(q, k, v, pos).float().cpu().numpy()
            runner = torch.compile(fn, mode="reduce-overhead")
            for _ in range(6):
                torch.compiler.cudagraph_mark_step_begin()
                got = runner(q, k, v, pos)
            assert runner.stats["graph"] > 0 and runner.refused is None, f"stats={runner.stats}, refused={runner.refused}"
            np.testing.assert_allclose(got.float().cpu().numpy(), ref, rtol=2e-2, atol=2e-2)
            # Also verify _mask_terms stays on the cuDNN path when tracing() is active without _ACTIVE
            # (auto_graph_replay / none mode), instead of returning (None, None).
            from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as _cudnn_attn
            idx = torch.arange(32, device="cuda")
            causal_mask = (idx.unsqueeze(0) <= idx.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
            _step_capture._TRACING[0] += 1
            try:
                bias, live = _cudnn_attn._mask_terms(
                    causal_mask, tuple(q.shape), tuple(k.shape), q.dtype,
                    causal=False, check_absorbed=True, replace_infinity=True,
                )
            finally:
                _step_capture._TRACING[0] -= 1
            assert bias is not None and live is not None
            runner.invalidate()
        del runner, q, k, v, pos, got
    gc.collect()
    jt.gc()


def test_step_capture_orthogonal_reductions_and_precompiled_reduce():
    """P4-4: orthogonal sibling reductions do not fuse into atomicAdd and run precompiled under StepCapture."""
    if not jt.has_cuda or not jt.core.graph_capture_supported():
        pytest.skip("CUDA graph capture unavailable")

    with jt.flag_scope(use_cuda=1):
        def fn(x):
            s = x.sum(dim=-1)
            m = x.mean(dim=1)
            idx = x.argmax(dim=-1)
            return s + m + idx.to(x.dtype) * 1e-4

        pool = [torch.randn(4, 64, 64, device="cuda", dtype=torch.float32) for _ in range(3)]
        jt.sync_all(True)
        with torch.no_grad():
            refs = [fn(x).cpu().numpy() for x in pool]
            runner = torch.compile(fn, mode="reduce-overhead")
            for i in range(6):
                torch.compiler.cudagraph_mark_step_begin()
                got = runner(pool[i % 3])
                np.testing.assert_allclose(got.cpu().numpy(), refs[i % 3], rtol=1e-4, atol=1e-4)
            assert runner.stats["graph"] > 0 and runner.refused is None, f"stats={runner.stats}, refused={runner.refused}"
            runner.invalidate()
        del runner, pool, got
    gc.collect()
    jt.gc()
