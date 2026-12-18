"""The functional kernel API must preserve the Torch frontend and its gradients."""
import numpy as np
import pytest
import jittor as jt
import torch

from jittor.kernels import TensorSpec, triton_call, tilelang_call, _Buffer
from _helpers import capability


def test_executor_buffers_bypass_the_eager_triton_bridge():
    from jittor.compat.triton import _args_have_jittor_var
    buffer = _Buffer((0, (4,), (1,), "float32", None), ("cuda", 0), 2)
    assert not _args_have_jittor_var((buffer,), {"output": buffer})
    assert _args_have_jittor_var((torch.zeros((4,), device="cpu"),), {})


def require_cuda():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA required")


def check_double(forward):
    class Double(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return forward(x)
        @staticmethod
        def backward(ctx, dy):
            return dy * 2
    x = torch.arange(32, device="cuda", dtype=torch.float32).requires_grad_()
    y = Double.apply(x)
    assert isinstance(y, torch.Tensor)
    np.testing.assert_array_equal(y.detach().cpu().numpy(), np.arange(32) * 2)
    y.sum().backward()
    np.testing.assert_array_equal(x.grad.cpu().numpy(), np.full(32, 2))


def test_native_kernel_public_exports():
    import jittor.kernels as kernels

    expected = {
        "prepare_triton_call", "storage_window", "InitializedOutput", "cublas_linear",
        "prepare_bf16_linear", "prepared_bf16_linear_bytes", "copy_prefix_async",
        "has_acl_fused_infer_attention", "acl_fused_infer_attention",
        "acl_paged_incre_flash_attention", "acl_incre_flash_attention",
        "acl_rotary_position_embedding", "acl_fused_qk_norm_rope",
        "acl_adaln_ops", "acl_kv_cache_scatter_5d", "acl_kv_cache_scatter_4d",
    }
    assert expected <= set(kernels.__all__)
    assert all(callable(getattr(kernels, name)) for name in kernels.__all__)


@pytest.mark.cuda
def test_triton_initialized_output_storage():
    require_cuda()
    from jittor.kernels import InitializedOutput, prepare_triton_call
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def replace_first(out):
        tl.store(out, -1.)

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        matrix = torch.arange(24, dtype=torch.float32, device="cuda").reshape(4, 6)
        expanded = jt.from_dlpack(matrix[:1].expand(16, 6), copy=False)
        assert tuple(expanded._storage_strides()) == (0, 1)
        with pytest.raises(TypeError, match="Jittor Var"):
            triton_call(replace_first, InitializedOutput(object()), grid=(1,))
        for view in (matrix.T, matrix[:, :4], expanded):
            assert not view._storage_is_contiguous()
            with pytest.raises(ValueError, match="contiguous"):
                triton_call(replace_first, InitializedOutput(view), grid=(1,))
        with pytest.raises(ValueError, match="initialized outputs"):
            prepare_triton_call(replace_first, InitializedOutput(matrix), grid=(1,))

        # A contiguous view ending exactly at the allocation boundary is valid.
        result = triton_call(replace_first, InitializedOutput(matrix[1:]), grid=(1,))
        expected = np.arange(6, 24).reshape(3, 6)
        expected[0, 0] = -1
        np.testing.assert_array_equal(result.cpu().numpy(), expected)
        np.testing.assert_array_equal(matrix.cpu().numpy(), np.arange(24).reshape(4, 6))


@pytest.mark.cuda
def test_cuda_launch_rejects_invalid_copy_metadata():
    require_cuda()
    with torch.inference_mode(), jt.flag_scope(use_cuda=1):
        matrix = torch.ones((4, 6), device="cuda")
        # Zero grid means copy only. Bypass the Python output descriptor.
        config = (1, 0, 0, 0, 1, 1, 32, 1, 1, 0, 0, 0, 0, 0, jt.current_device())
        for src, shape, dtype, message in (
            (matrix.T, (6, 4), "float32", "contiguous"),
            (matrix, (6, 4), "float32", "shape and dtype"),
            (matrix, (4, 6), "int32", "shape and dtype"),
        ):
            with pytest.raises(RuntimeError, match=message):
                jt.ops.cuda_launch([shape], [dtype], [src], config, [], [], [0, 1, 0, 0])


@pytest.mark.cuda
def test_explicit_kernels_reject_cuda_compatibility_provider(monkeypatch):
    require_cuda()
    from jittor.kernels import cublas_linear, prepare_bf16_linear, prepare_triton_call
    triton = pytest.importorskip("triton")

    @triton.jit
    def noop(x):
        pass

    with torch.inference_mode(), jt.flag_scope(use_cuda=1):
        w = torch.ones((8, 128), dtype=torch.bfloat16, device="cuda")
        assert jt.has_cuda
        monkeypatch.setattr(jt.compiler, "is_cuda", False)
        with pytest.raises(ValueError, match="NVIDIA CUDA"):
            prepare_bf16_linear(w)
        with pytest.raises(ValueError, match="NVIDIA CUDA"):
            cublas_linear(w, w)
        for call in (triton_call, prepare_triton_call):
            with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
                call(noop, w, grid=(1,))


@pytest.mark.cuda
def test_prepared_bf16_alignment_and_capture():
    require_cuda()
    from jittor.kernels import prepare_bf16_linear

    if not jt.flags.cuda_archs or min(jt.flags.cuda_archs) < 80:
        pytest.skip("BF16 tensor cores require SM80 or newer")
    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        w = torch.ones((2048, 128), device="cuda", dtype=torch.bfloat16)
        prepared = prepare_bf16_linear(w)
        for rows, call in ((2048, prepare_bf16_linear), (2, prepared)):
            base = torch.ones(rows * 128 + 1, device="cuda", dtype=w.dtype)
            view = base[1:].reshape(rows, 128)
            view.sync(True, False)
            alias = jt.from_dlpack(view, copy=False)
            assert view._storage_offset() == 1 and alias._storage_offset() == 0
            assert alias._mem_ptr_now == view._mem_ptr_now
            assert alias._mem_ptr_now % 4 == 2
            for value in (view, alias):
                with pytest.raises(ValueError, match="pair-aligned"):
                    call(value)

        assert jt.core.graph_capture_begin()
        try:
            with pytest.raises(RuntimeError, match="outside CUDA Graph"):
                prepare_bf16_linear(w)
        finally:
            graph = jt.core.graph_capture_end()
            if graph:
                jt.core.graph_release(graph)


@pytest.mark.cuda
def test_prepared_bf16_special_tiles_and_external_write():
    require_cuda()
    from jittor.kernels import prepare_bf16_linear

    if not jt.flags.cuda_archs or min(jt.flags.cuda_archs) < 80:
        pytest.skip("BF16 tensor cores require SM80 or newer")
    # Each exceptional value alone forces a raw tile, independently of
    # tensor-core NaN payload, signed zero and subnormal arithmetic.
    bits = np.array([0x7fc1, 0x7f80, 0xff80, 0, 0x8000, 1, 0x807f], dtype=np.uint32)
    weights = np.full((2048, 128), 1 / 32, dtype=np.float32)
    weights[:8*len(bits):8, 0] = (bits << 16).view(np.float32)
    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        owner = torch.tensor(weights, device="cuda", dtype=torch.bfloat16)
        w = jt.from_dlpack(owner, copy=False)
        prepared = prepare_bf16_linear(w)
        headers = prepared._layout.numpy()[-256:]
        np.testing.assert_array_equal(headers[:len(bits)], -1)
        np.testing.assert_array_equal(headers[len(bits):], 0)
        # Writes through an independent DLPack producer bypass the consumer
        # version counter. Rebuilding must observe the changed storage.
        before = w._saved_storage_version()
        owner._copy_into(torch.full_like(owner, 1 / 64))
        jt.sync_all(True)
        assert owner._mem_ptr_now == w._mem_ptr_now
        assert w._saved_storage_version() == before
        x = torch.ones((2, 128), device="cuda", dtype=owner.dtype)
        fresh = prepare_bf16_linear(w)
        np.testing.assert_array_equal(fresh(x).float().cpu().numpy(), 2.)
        w._copy_into(torch.zeros_like(owner))
        with pytest.raises(RuntimeError, match="weight changed"):
            fresh(x)


def test_triton_native_kernel_with_torch_frontend():
    require_cuda()
    from jittor.compat.triton import backend
    triton = backend.real_triton()
    if triton is None:
        pytest.skip("Triton compiler is not installed")
    import triton.language as tl
    @triton.jit
    def double(X, Y):
        i = tl.arange(0, 32)
        tl.store(Y + i, tl.load(X + i) * 2)
    check_double(lambda x: triton_call(double, x, TensorSpec(x.shape, x.dtype), grid=(1,)))


def test_tilelang_native_kernel_with_torch_frontend():
    require_cuda()
    tilelang = pytest.importorskip("tilelang")
    import tilelang.language as T
    @T.prim_func
    def double(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32")):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(32):
                Y[i] = X[i] * 2
    kernel = tilelang.compile(double, out_idx=[], target="cuda", execution_backend="tvm_ffi")
    check_double(lambda x: tilelang_call(kernel, x, TensorSpec(x.shape, x.dtype)))


def test_prepared_triton_uses_current_scalars_and_grid():
    require_cuda()
    pytest.importorskip("triton")
    import triton
    import triton.language as tl
    from jittor.kernels.triton import _prepared_call

    @triton.jit
    def affine(x, output, scale, OFFSET: tl.constexpr):
        index = tl.program_id(0) * 4 + tl.arange(0, 4)
        tl.store(output + index, tl.load(x + index) * scale + OFFSET)

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        reference = np.arange(16, dtype=np.float32)
        source = torch.tensor(reference, device="cuda")
        graph_count = jt.core.graph_launch_count()
        for scale, offset, blocks in ((0.5, 1, 2), (2.0, 1, 4), (0.5, 3, 4), (1.5, 1, 3)):
            count = blocks * 4
            result = _prepared_call(
                affine, source, TensorSpec((count,)), scale, OFFSET=offset, grid=(blocks,),
            )
            result.sync(False, False)
            assert result.location() == "device"
            np.testing.assert_array_equal(result.cpu().numpy(), reference[:count] * scale + offset)
        assert jt.core.graph_launch_count() == graph_count


def test_reusable_triton_launch_uses_new_storage_and_fresh_outputs():
    require_cuda()
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from jittor.kernels.triton import _prepare_triton_launch

    @triton.jit
    def biased_add(left, right, output, amount):
        idx = tl.arange(0, 16)
        tl.store(output + idx, tl.load(left + idx) + tl.load(right + idx) + amount)

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        source = torch.arange(16, device="cuda", dtype=torch.float32)
        other = torch.full((16,), 4.0, device="cuda")
        graphs = jt.core.graph_launch_count()
        plan = _prepare_triton_launch(biased_add, source, other, TensorSpec((16,)), 1.5, grid=(1,))
        assert plan.input_names == ("left", "right")
        first = plan(source, other)
        second = plan(source + 3.0, other + 5.0)
        jt.sync([first, second], False, False)
        assert first.location() == second.location() == "device"
        np.testing.assert_array_equal(first.cpu().numpy(), np.arange(16) + 5.5)
        np.testing.assert_array_equal(second.cpu().numpy(), np.arange(16) + 13.5)
        with pytest.raises(ValueError, match="shape and dtype"):
            plan(source[:8], other)
        assert jt.core.graph_launch_count() == graphs


@pytest.mark.parametrize("bind_output", [False, True])
def test_reusable_triton_launch_orders_each_bound_state(bind_output):
    require_cuda()
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from jittor.kernels import BoundOutput
    from jittor.kernels.triton import _prepare_triton_launch

    @triton.jit
    def advance(source, delta, state, output):
        i = tl.arange(0, 16)
        value = tl.load(source + i) + tl.load(delta + i)
        tl.store(state + i, value)
        tl.store(output + i, value)

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        states = [torch.full((16,), float(value), device="cuda") for value in (10, 20, 30)]
        delta = torch.arange(16, device="cuda", dtype=torch.float32)
        outputs = [torch.empty_like(states[0]) for _ in states] if bind_output else []
        jt.sync(states + outputs, False, False)
        exemplar, *destinations = states
        graphs = jt.core.graph_launch_count()
        output = BoundOutput(outputs[0]) if bind_output else TensorSpec((16,))
        plan = _prepare_triton_launch(
            advance, exemplar, delta, BoundOutput(exemplar), output,
            grid=(1,), align_16=True,
        )
        expected_names = ("source", "delta", "state", "output") if bind_output else ("source", "delta", "state")
        assert plan.input_names == expected_names
        previous = []
        for index, state in enumerate(destinations, 1):
            alias = jt.core._ready_step_gradient(state)
            previous.append(alias.copy())
            buffers = (state, delta, state, outputs[index]) if bind_output else (state, delta, state)
            bound, result = plan(*buffers)
            jt.sync([bound, result], False, False)
            assert bound.location() == result.location() == "device"
            if bind_output:
                assert result._mem_ptr_now == outputs[index]._mem_ptr_now
            np.testing.assert_array_equal(result.numpy(), state.numpy())
        for value, state, prior in zip((20, 30), destinations, previous, strict=True):
            np.testing.assert_array_equal(prior.numpy(), np.full(16, value))
            np.testing.assert_array_equal(state.numpy(), np.arange(16) + value)
        np.testing.assert_array_equal(exemplar.numpy(), np.full(16, 10))
        assert jt.core.graph_launch_count() == graphs


@pytest.mark.parametrize("reusable", [False, True])
def test_prepared_triton_orders_pending_dense_outputs(reusable):
    require_cuda()
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from jittor.kernels import BoundOutput
    from jittor.kernels.triton import _prepare_triton_launch, _prepared_call

    @triton.jit
    def advance(target, scratch):
        offsets = tl.arange(0, 256)
        previous = tl.load(target + offsets)
        tl.store(target + offsets, previous + 5)
        tl.store(scratch + offsets, previous)

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        source = torch.arange(256, device="cuda", dtype=torch.float32)
        jt.sync([source], False, False)
        graphs = jt.core.graph_launch_count()
        target, scratch = source + 2, source - 2
        old_target, old_scratch = target + 3, scratch + 3
        if reusable:
            submit = _prepare_triton_launch(
                advance, BoundOutput(target), BoundOutput(scratch), grid=(1,), align_16=True,
            )
        else:
            def submit(values, workspace):
                return _prepared_call(advance, BoundOutput(values), BoundOutput(workspace), grid=(1,))

        assert not target.is_finished and not scratch.is_finished
        with pytest.raises(ValueError, match="outputs overlap"):
            submit(target, target)
        with pytest.raises(ValueError, match="ready storage for views"):
            submit((torch.arange(258, device="cuda", dtype=torch.float32) + 2)[1:257], scratch)
        bound, copied = submit(target, scratch)
        assert not bound.is_finished and not copied.is_finished
        new_target, new_scratch = target + 4, scratch + 4
        jt.sync([new_target, new_scratch, old_target, old_scratch], False, False)
        expected = np.arange(256, dtype=np.float32)
        for tensor, offset in ((old_target, 5), (old_scratch, 1), (new_target, 11), (new_scratch, 6)):
            assert tensor.location() == "device"
            np.testing.assert_array_equal(tensor.cpu().numpy(), expected + offset)
        assert bound._mem_ptr_now == target._mem_ptr_now
        assert copied._mem_ptr_now == scratch._mem_ptr_now
        assert jt.core.graph_launch_count() == graphs


def test_prepared_triton_replays_indexed_state_updates():
    require_cuda()
    from jittor.compat.triton import backend
    from jittor.kernels.triton import _prepared_call

    triton = backend.real_triton()
    if triton is None:
        pytest.skip("Triton compiler is not installed")
    import triton.language as tl

    @triton.jit
    def indexed_increment(state, index, update, output, scale, bias, OFFSET: tl.constexpr):
        row = tl.load(index)
        value = tl.load(state + row) + tl.load(update) * scale + (bias - OFFSET)
        tl.store(output, value)

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        state = torch.zeros(4, device="cuda")
        numbers = [
            (torch.tensor([i % 4], device="cuda", dtype=torch.int32),
             torch.tensor([i + 1.0], device="cuda", dtype=torch.float32))
            for i in range(12)
        ]
        jt.sync([state, *(value for pair in numbers for value in pair)], True, False)

        def step(index, update):
            row = _prepared_call(
                indexed_increment, state, index, update, TensorSpec((1,)),
                -0.5, 2**33 + 1, OFFSET=2**33, grid=(1,), num_warps=1,
            )
            state[index] = row
            return row

        reference = np.zeros(4, dtype=np.float32)
        captured = jt.capture_step(step)
        before = jt.core.graph_launch_count()
        storage = None
        snapshots = []
        try:
            for i, (index, update) in enumerate(numbers):
                value = captured(index, update)
                reference[i % 4] += 1 - (i + 1) * 0.5
                snapshots.append((value, reference[i % 4]))
                if i == 1:
                    storage = state._mem_ptr_now
                elif i > 1:
                    assert state._mem_ptr_now == storage
            torch.cuda.synchronize()
            assert jt.core.graph_launch_count() > before
        finally:
            captured.invalidate()
        assert state.location() == "device"
        np.testing.assert_array_equal(state.cpu().numpy(), reference)
        for actual, expected in snapshots:
            np.testing.assert_array_equal(actual.cpu().numpy(), [expected])


def test_prepared_triton_initializes_its_own_writable_output():
    require_cuda()
    from jittor.compat.triton import backend
    from jittor.kernels.triton import _InitializedOutput, _prepared_call

    triton = backend.real_triton()
    if triton is None:
        pytest.skip("Triton compiler is not installed")
    import triton.language as tl

    @triton.jit
    def increment(values, amount):
        i = tl.arange(0, 32)
        tl.store(values + i, tl.load(values + i) + tl.load(amount))

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        source = torch.arange(32, device="cuda", dtype=torch.float32)
        amounts = [torch.tensor([i], device="cuda", dtype=torch.float32) for i in range(8)]
        jt.sync([source, *amounts], True, False)

        def step(amount):
            return _prepared_call(increment, _InitializedOutput(source), amount,
                                  grid=(1,), num_warps=1)

        captured = jt.capture_step(step)
        before = jt.core.graph_launch_count()
        try:
            outputs = [captured(amount) for amount in amounts]
            torch.cuda.synchronize()
            assert jt.core.graph_launch_count() > before
        finally:
            captured.invalidate()
        assert source.location() == "device"
        np.testing.assert_array_equal(source.cpu().numpy(), np.arange(32))
        for offset, value in enumerate(outputs):
            np.testing.assert_array_equal(value.cpu().numpy(), np.arange(32) + offset)


def test_step_replay_preserves_strided_indexed_state_storage():
    require_cuda()
    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        backing = torch.zeros((6, 3, 4), device="cuda", dtype=torch.float32)
        view = backing[:, :2, :]
        jt.sync([view], True, False)
        state = jt.core._ready_step_gradient(view)
        assert state.stride() == (12, 4, 1)
        address = state._mem_ptr_now
        arguments = [
            (torch.tensor([i % 6], device="cuda", dtype=torch.int32),
             torch.full((1, 2, 4), i, device="cuda", dtype=torch.float32))
            for i in range(12)
        ]
        jt.sync([value for pair in arguments for value in pair], True, False)
        axes = jt.NanoVector([0])

        def step(index, row):
            if jt.core._state_capture_active():
                row = row.contiguous()
                jt.sync([index, row], False, False)
                assert state._try_indexed_storage_write(row, [index], axes)
            return state[index].contiguous()

        replay = jt.capture_step(step)
        before = jt.core.graph_launch_count()
        outputs = []
        try:
            for index, row in arguments:
                outputs.append(replay(index, row))
            torch.cuda.synchronize()
            assert jt.core.graph_launch_count() > before
            assert len(replay._capture.state) == 1
            assert replay._capture.state[0][3], "indexed writes should remain in place"
            assert state._mem_ptr_now == address
        finally:
            replay.invalidate()
        assert state.location() == "device"
        for i, output in enumerate(outputs):
            np.testing.assert_array_equal(output.cpu().numpy(), np.full((1, 2, 4), i))
        expected = np.zeros((6, 3, 4), dtype=np.float32)
        for i in range(6):
            expected[i, :2] = i + 6
        np.testing.assert_array_equal(backing.cpu().numpy(), expected)


def test_prepared_kernel_can_read_strided_physical_storage_without_copy():
    require_cuda()
    with torch.inference_mode(), jt.flag_scope(use_cuda=1):
        backing = torch.arange(72, device="cuda", dtype=torch.float32).reshape(6, 3, 4)
        view = backing[:, :2, :]
        jt.sync([view], True, False)
        window = view._physical_storage_window()
        assert window.device == view.device
        assert window._mem_ptr_now == view._mem_ptr_now
        assert window.shape == (68,)
        assert window.is_contiguous()
        np.testing.assert_array_equal(window.cpu().numpy(), np.arange(68))


@pytest.mark.parametrize("physical_window", [False, True])
def test_prepared_triton_writes_bound_storage_after_pending_readers(physical_window):
    require_cuda()
    from jittor.compat.triton import backend
    from jittor.kernels import BoundOutput, triton_call

    triton = backend.real_triton()
    if triton is None:
        pytest.skip("Triton compiler is not installed")
    import triton.language as tl

    @triton.jit
    def advance(source, delta, updated, output):
        i = tl.arange(0, 8)
        value = tl.load(source + i) + tl.load(delta + i)
        tl.store(updated + i, value)
        tl.store(output + i, value)

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        backing = torch.full((16 if physical_window else 8,), 17.0, device="cuda")
        state = backing[:8] if physical_window else backing
        deltas = [torch.full((8,), float(i % 3 + 1), device="cuda") for i in range(12)]
        jt.sync([state, *deltas], True, False)
        if physical_window:
            state = state._physical_storage_window()
        alias = jt.core._ready_step_gradient(state)
        address = state._mem_ptr_now

        def step(delta):
            _, output = triton_call(
                advance, state, delta, BoundOutput(state), TensorSpec((8,), "float32"),
                grid=(1,), num_warps=1,
            )
            return output

        captured = jt.capture_step(step)
        launch_count = jt.core.graph_launch_count()
        snapshots = []
        expected = 17.0
        try:
            for i, delta in enumerate(deltas):
                prior = alias.copy()
                assert not prior.is_finished
                value = captured(delta)
                value.sync(False, False)
                snapshots.append((prior, expected, value, expected + i % 3 + 1))
                expected += i % 3 + 1
                assert state._mem_ptr_now == address
            assert jt.core.graph_launch_count() > launch_count
        finally:
            captured.invalidate()

        for prior, old, value, new in snapshots:
            np.testing.assert_array_equal(prior.numpy(), np.full(8, old))
            np.testing.assert_array_equal(value.numpy(), np.full(8, new))
        tail = np.full(8, 17.0) if physical_window else np.empty(0)
        np.testing.assert_array_equal(backing.numpy(), np.concatenate((np.full(8, expected), tail)))


@pytest.mark.parametrize("dtype_name,torch_dtype", [
    ("float32", torch.float32),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
])
def test_tilelang_torch_frontend_dtypes_and_graph_replay(dtype_name, torch_dtype):
    require_cuda()
    tilelang = pytest.importorskip("tilelang")
    import tilelang.language as T
    from jittor.kernels import BoundOutput

    @T.prim_func
    def add_typed(
        A: T.Tensor((256,), dtype_name),
        B: T.Tensor((256,), dtype_name),
        C: T.Tensor((256,), dtype_name),
    ):
        with T.Kernel(2, threads=128) as block:
            for i in T.Parallel(128):
                idx = block * 128 + i
                C[idx] = A[idx] + B[idx]

    kernel = tilelang.compile(add_typed, out_idx=[], target="cuda", execution_backend="tvm_ffi")

    class Model(jt.nn.Module):
        def execute(self, x):
            return tilelang_call(kernel, x, x, TensorSpec((256,), dtype_name))

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        model = Model()
        replay = jt.graph_replay(model)
        before = jt.core.graph_launch_count()
        for value in (1.0, 2.0, 3.0, 4.0):
            x = torch.full((256,), value, device="cuda", dtype=torch_dtype)
            out = replay(x)
            np.testing.assert_allclose(out.float().cpu().numpy(), np.full(256, 2.0 * value), atol=0.05, rtol=0.02)
        assert jt.core.graph_launch_count() > before

        dst = torch.zeros((256,), device="cuda", dtype=torch_dtype)
        src = torch.full((256,), 3.0, device="cuda", dtype=torch_dtype)
        jt.sync([dst, src], True, False)
        ptr = dst._mem_ptr_now
        out = tilelang_call(kernel, src, src, BoundOutput(dst))
        out.sync(True, False)
        assert dst._mem_ptr_now == ptr
        np.testing.assert_allclose(dst.float().cpu().numpy(), np.full(256, 6.0), atol=0.05, rtol=0.02)


@pytest.mark.cuda
def test_prepared_launch_accepts_same_dtype_across_frontends():
    require_cuda()
    from jittor.kernels import prepare_triton_call, storage_window
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def increment(source, output):
        i = tl.arange(0, 16)
        tl.store(output + i, tl.load(source + i) + 1)

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        original = torch.arange(16, dtype=torch.float32, device="cuda")
        original.sync()
        native = jt.from_dlpack(original, copy=False)
        plan = prepare_triton_call(increment, native, TensorSpec((16,)), grid=(1,))
        assert plan.input_names == ("source",)
        result = plan(original)
        assert isinstance(result, torch.Tensor)
        np.testing.assert_array_equal(result.cpu().numpy(), np.arange(16) + 1)
        with pytest.raises(ValueError, match="shape and dtype"):
            plan(original.half())

        matrix = torch.arange(24, dtype=torch.float32, device="cuda").reshape(4, 6)
        view = matrix[:, :4]
        jt.sync([view], True, False)
        window = storage_window(view)
        assert window._mem_ptr_now == view._mem_ptr_now
        assert tuple(window.shape) == (22,)


@pytest.mark.cuda
def test_cublas_linear_explicit_projection():
    require_cuda()
    from jittor.kernels import cublas_linear

    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        weight = torch.arange(96, device="cuda", dtype=torch.bfloat16).reshape(6, 16)
        for rows in (1, 4, 128):
            x = torch.ones((rows, 16), device="cuda", dtype=torch.bfloat16)
            y = cublas_linear(x, weight)
            assert y.is_cuda and y.dtype == torch.bfloat16
            expected = np.arange(96).reshape(6, 16).sum(axis=1)
            np.testing.assert_array_equal(y.float().cpu().numpy(), np.tile(expected, (rows, 1)))
        with pytest.raises(TypeError, match="bfloat16"):
            cublas_linear(x.float(), weight)
        with pytest.raises(ValueError, match="compatible"):
            cublas_linear(x, weight.T)
        with pytest.raises(ValueError, match="contiguous"):
            cublas_linear(x, torch.ones((16, 6), device="cuda", dtype=x.dtype).T)


@pytest.mark.cuda
@pytest.mark.parametrize("width", [128, 2560, 3968, 4096, 9216, 12416])
def test_prepared_bf16_projection_retains_all_weight_bits(width):
    require_cuda()
    from jittor.kernels import prepare_bf16_linear

    if not jt.flags.cuda_archs or min(jt.flags.cuda_archs) < 80:
        pytest.skip("BF16 tensor cores require SM80 or newer")
    # Exercise ordinary tiles, one to three exceptional positions and
    # two independent dense cases (a fourth exception or an outlier).
    rng = np.random.default_rng(188)
    bits = rng.integers(0, 2048, size=(48, width), dtype=np.uint32) + (108 << 7)
    bits[8, 0::128] = 96 << 7
    bits[16, 1::128] = 107 << 7
    bits[23, 127::128] = (127 << 7) | 127
    bits[24, 0::128] = 124 << 7
    bits[24, 1::128] = 104 << 7
    bits[31, 127::128] = (127 << 7) | 127
    bits[32:36, 55::128] = 100 << 7
    bits[40, -1] = 0
    bits[43, 1] = 82 << 7
    bits[45, 55] = 134 << 7
    bits |= rng.integers(0, 2, size=bits.shape, dtype=np.uint32) << 15
    # Repeat the mixed groups to a width eligible for the packed kernel.
    weights = np.resize((bits << 16).view(np.float32), (2048, width))
    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        w = torch.tensor(weights, dtype=torch.bfloat16, device="cuda")
        prepared = prepare_bf16_linear(w)
        assert prepared.extra_bytes == w.numel() // 1024 * 385 * 4
        # Select individual columns, including both ends of tiles, signs,
        # the 128-element tail and every packing lane in the first tile.
        groups = [list(range(start, start + 8)) for start in range(0, 128, 8)]
        groups += [[0, 1, width - 1], [width - 1], [0, 55], [55, 127, width - 1, 3]]
        for columns in groups:
            x = np.zeros((len(columns), width), dtype=np.float32)
            x[np.arange(len(columns)), columns] = 1
            y = prepared(torch.tensor(x, dtype=torch.bfloat16, device="cuda"))
            assert y.is_cuda and y.dtype == torch.bfloat16
            np.testing.assert_array_equal(y.float().cpu().numpy(), weights[:, columns].T)
        np.testing.assert_array_equal(w.float().cpu().numpy(), weights)


def test_prepared_projection_storage_size_without_device():
    from jittor.kernels import prepared_bf16_linear_bytes as size
    assert size(2048, 128) == 256 * 385 * 4
    assert size(256, 2560) == size(8192, 8192) == 0
    for args in [(8, 0), (2048, True), (2048, 128.), (7, 256), (2048, 129), (2**24, 128)]:
        with pytest.raises(ValueError):
            size(*args)


@pytest.mark.cuda
def test_prepared_bf16_projection_small_exact_reduction():
    require_cuda()
    from jittor.kernels import cublas_linear, prepare_bf16_linear

    if not jt.flags.cuda_archs or min(jt.flags.cuda_archs) < 80:
        pytest.skip("BF16 tensor cores require SM80 or newer")
    # For small output widths cuBLAS can split the reduction and round
    # partial results in BF16. Bound all partial sums by 32*3 units so that
    # every reduction order has the same, independently known exact result.
    rng = np.random.default_rng(104)
    w = rng.choice([-1, 1], size=(256, 2560)).astype(np.float32) / 64
    x = np.zeros((4, 2560), dtype=np.float32)
    for row in x:
        row[rng.choice(2560, 32, replace=False)] = rng.integers(-3, 4, 32)
    expected = x @ w.T
    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        weight = torch.tensor(w, device="cuda", dtype=torch.bfloat16)
        values = torch.tensor(x, device="cuda", dtype=torch.bfloat16)
        for output in (prepare_bf16_linear(weight)(values), cublas_linear(values, weight)):
            np.testing.assert_array_equal(output.float().cpu().numpy(), expected)


@pytest.mark.cuda
@pytest.mark.parametrize("outputs", [256, 2560])
def test_prepared_bf16_projection_input_contract_and_replay(outputs):
    require_cuda()
    from jittor.kernels import prepare_bf16_linear

    if not jt.flags.cuda_archs or min(jt.flags.cuda_archs) < 80:
        pytest.skip("BF16 tensor cores require SM80 or newer")
    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        # Exactly representable BF16 operands and a fixed independent reference.
        rng = np.random.default_rng(18559)
        weights = rng.integers(-127, 128, (outputs, 2560)).astype(np.float32) / 2048
        values = rng.integers(-127, 128, (17, 2560)).astype(np.float32) / 64
        w = torch.tensor(weights, device="cuda", dtype=torch.bfloat16)
        x = torch.tensor(values[:4], device="cuda", dtype=torch.bfloat16)
        with pytest.raises(TypeError, match="BF16"):
            prepare_bf16_linear(w.float())
        with pytest.raises(ValueError, match="divisible"):
            prepare_bf16_linear(w[:7])
        with pytest.raises(ValueError, match="contiguous"):
            prepare_bf16_linear(w.T)
        prepared = prepare_bf16_linear(w)
        with pytest.raises(ValueError, match="Incompatible"):
            prepared(torch.ones((4, 128), device="cuda", dtype=x.dtype))
        assert (prepared.extra_bytes > 0) == (outputs == 2560)
        for rows in (1, 2, 3, 4, 8, 9, 17):
            data = torch.tensor(values[:rows], device="cuda", dtype=x.dtype)
            expected = values[:rows] @ weights.T
            # BF16 roundoff is at most 1/256 relative. Allow cancellation
            # from rounded cuBLAS split-K partials only on fallback shapes.
            atol = 1e-5 if prepared.extra_bytes and 2 <= rows <= 8 else 0.02
            np.testing.assert_allclose(prepared(data).float().cpu().numpy(), expected,
                                       rtol=1/256, atol=atol)
        replay = jt.capture_step(lambda inp: prepared(inp))
        for i in range(6):
            value = x + i
            expected = prepared(value).float().cpu().numpy()
            np.testing.assert_array_equal(replay(value).float().cpu().numpy(), expected)
        assert replay.stats["graph"] > 0
        w.copy_(torch.zeros_like(w))
        with pytest.raises(RuntimeError, match="weight changed"):
            prepared(x)
        with pytest.raises(RuntimeError, match="weight changed"):
            replay(x)
        replay.invalidate()


@pytest.mark.cuda
@pytest.mark.parametrize("lanes,width", [(16, 2560), (32, 9216)])
def test_prepared_bf16_single_row_fp32_tree(lanes, width):
    require_cuda()
    from jittor.kernels import prepare_bf16_linear

    if not jt.flags.cuda_archs or min(jt.flags.cuda_archs) < 80:
        pytest.skip("BF16 tensor cores require SM80 or newer")
    rng = np.random.default_rng(1417)
    # A BF16 product is exact in FP32 over these exponent ranges. Add
    # sequentially within each lane, then reduce by descending stride.
    def bf16_values(size):
        bits = rng.integers(108 << 7, 124 << 7, size=size, dtype=np.uint16)
        bits |= rng.integers(0, 2, size=size, dtype=np.uint16) << 15
        return (bits.astype(np.uint32) << 16).view(np.float32)

    matrix = bf16_values((2048, width))
    matrix[8::24, 90] = 1.0
    matrix[16::24, 34] = 0.0
    with torch.inference_mode(), jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback="error"):
        weight = torch.tensor(matrix, dtype=torch.bfloat16, device="cuda")
        for bad in (True, 8, 32.0, 64):
            with pytest.raises(ValueError, match="vector_lanes"):
                prepare_bf16_linear(weight, vector_lanes=bad)
        op = prepare_bf16_linear(weight, vector_lanes=lanes)
        assert op.extra_bytes > 0
        replay = jt.capture_step(lambda inp: op(inp))
        for _ in range(6):
            row = bf16_values((1, width))
            sums = np.zeros((matrix.shape[0], lanes), dtype=np.float32)
            for i in range(0, width, lanes):
                sums += matrix[:, i:i+lanes] * row[:, i:i+lanes]
            while sums.shape[1] > 1:
                left, right = np.split(sums, 2, axis=1)
                sums = left + right
            # Round FP32 to nearest BF16, ties to even, independently.
            bits = sums.T.copy().view(np.uint32)
            expected = ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
            values = torch.tensor(row, dtype=weight.dtype, device="cuda")
            output = replay(values)
            assert output.is_cuda and output.dtype == weight.dtype
            np.testing.assert_array_equal(output.float().cpu().numpy(), expected)
        assert replay.stats["graph"] > 0
        replay.invalidate()
