"""Focused CPU/CUDA regressions for physical views, storage updates, streams, and compat dispatch."""

import numpy as np
import pytest
import torch
import jittor as jt


def _np(t):
    return t.detach().float().cpu().numpy()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nanovector_view_reshape_and_view_as(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    ref = torch.zeros((2, 3), dtype=torch.float32, device=device)
    x = torch.arange(6, dtype=torch.float32, device=device)
    x.sync()
    assert isinstance(ref.shape, torch.Size)
    nv_shape = jt.Var.shape.__get__(ref)
    assert type(nv_shape) is jt.NanoVector
    assert jt.core._fast_view(x, (nv_shape,)) is not None

    fast = jt.core._fast_view(x, (ref.shape,))
    assert fast is not None
    assert tuple(fast.shape) == (2, 3)

    v1 = x.view(ref.shape)
    v2 = x.reshape(ref.shape)
    v3 = x.view_as(ref)
    for v in (v1, v2, v3):
        assert tuple(v.shape) == (2, 3)
        np.testing.assert_array_equal(_np(v), np.arange(6, dtype=np.float32).reshape(2, 3))
        if device == "cuda":
            assert v.is_finished, "materialized NanoVector view should stay physical"

    # Mutating through the view updates the base storage.
    v1.add_(1.0)
    np.testing.assert_array_equal(_np(x), np.arange(6, dtype=np.float32) + 1.0)

    # Autograd and shape error checks remain intact.
    p = torch.arange(6, dtype=torch.float32, device=device, requires_grad=True)
    y = p.view_as(ref)
    (y * y).sum().backward()
    np.testing.assert_array_equal(_np(p.grad), 2.0 * np.arange(6, dtype=np.float32))
    bad_ref = torch.zeros((2, 4), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        p.view(bad_ref.shape)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_split_physical_views_and_large_section_count(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    flat = torch.arange(12, dtype=torch.float32, device=device)
    flat.sync()

    # Method call and functional torch.split on requires_grad=False tensor.
    for parts in (flat.split([3, 4, 5], dim=0), torch.split(flat, [3, 4, 5], dim=0)):
        assert len(parts) == 3
        np.testing.assert_array_equal(_np(parts[0]), [0, 1, 2])
        np.testing.assert_array_equal(_np(parts[1]), [3, 4, 5, 6])
        np.testing.assert_array_equal(_np(parts[2]), [7, 8, 9, 10, 11])
        if device == "cuda":
            for p in parts:
                assert p.is_finished, "CUDA split of materialized tensor should stay physical"

    if device == "cuda":
        # Physical split views must not block fast in-place copy on the flat buffer.
        buf = torch.zeros(12, dtype=torch.float32, device="cuda")
        src = torch.arange(12, dtype=torch.float32, device="cuda")
        buf.sync()
        src.sync()
        views = buf.split([4, 8], dim=0)
        assert jt.core._cuda_fast_copy(buf, src) is True
        np.testing.assert_array_equal(_np(views[0]), [0, 1, 2, 3])
        np.testing.assert_array_equal(_np(views[1]), [4, 5, 6, 7, 8, 9, 10, 11])

    # Zero-length section fallback still works.
    zparts = flat.split([4, 0, 8], dim=0)
    assert [tuple(p.shape) for p in zparts] == [(4,), (0,), (8,)]

    # >64 sections path in fast_split_impl.
    big = torch.arange(100, dtype=torch.float32, device=device)
    big.sync()
    many = torch.split(big, [1] * 100, dim=0)
    assert len(many) == 100
    assert float(many[73].item()) == 73.0
    if device == "cuda":
        assert many[0].is_finished and many[-1].is_finished

    # Differentiable split retains gradients.
    req = torch.arange(6, dtype=torch.float32, device=device, requires_grad=True)
    a, b = torch.split(req, [2, 4], dim=0)
    (a.sum() * 2.0 + b.sum() * 3.0).backward()
    np.testing.assert_array_equal(_np(req.grad), [2, 2, 3, 3, 3, 3])


def test_cuda_physical_data_alias_and_narrow_fast_paths():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    p = torch.nn.Parameter(torch.arange(6, dtype=torch.float32, device="cuda"))
    q = torch.nn.Parameter(torch.arange(6, 12, dtype=torch.float32, device="cuda"))
    p.sync()
    q.sync()
    v_before = p._version

    # .data.copy_(.data) hits CUDA fast copy without bumping p._version.
    assert jt.core._cuda_fast_copy(p.data, q.data) is True
    assert p._version == v_before
    assert p.requires_grad is True
    np.testing.assert_array_equal(_np(p), np.arange(6, 12, dtype=np.float32))

    # .data.view(NanoVector) creates physical view sharing p's storage.
    ref = torch.zeros((2, 3), dtype=torch.float32, device="cuda")
    pv = p.data.view(ref.shape)
    assert pv.is_finished
    assert pv.data_ptr() == p.data_ptr()
    src2d = torch.full((2, 3), 5.0, dtype=torch.float32, device="cuda")
    src2d.sync()
    assert jt.core._cuda_fast_copy(pv, src2d) is True
    assert p._version == v_before
    np.testing.assert_array_equal(_np(p), np.full(6, 5.0, dtype=np.float32))

    # x.add_(p.data) hits fast path.
    acc = torch.ones(6, dtype=torch.float32, device="cuda")
    acc.sync()
    assert jt.core._cuda_fast_inplace_add(acc, p.data, 2.0) is True
    np.testing.assert_array_equal(_np(acc), np.full(6, 11.0, dtype=np.float32))

    # cuda_fast_narrow on requires_grad=False tensor outside no_grad, and frozen Parameter -> Tensor.
    plain = torch.arange(8, dtype=torch.float32, device="cuda")
    plain.sync()
    n = jt.core._cuda_fast_narrow(plain, 0, 2, 4)
    assert n is not None and n.is_finished and not n.requires_grad
    np.testing.assert_array_equal(_np(n), [2, 3, 4, 5])
    # Flipping base requires_grad_(True) propagates through inherit_requires_grad.
    plain.requires_grad_(True)
    assert n.requires_grad is True
    # Now narrow must decline fast path because plain requires grad.
    assert jt.core._cuda_fast_narrow(plain, 0, 2, 4) is None

    frozen_param = torch.nn.Parameter(torch.arange(4, dtype=torch.float32, device="cuda"), requires_grad=False)
    frozen_param.sync()
    fn = jt.core._cuda_fast_narrow(frozen_param, 0, 1, 2)
    assert fn is not None and type(fn) is torch.Tensor


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_var_holder_data_rebind_fast_path_and_pending_reader_safety(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # 1. Materialized RHS + no pending readers does not drain unrelated pending ops.
    p = torch.nn.Parameter(torch.ones(4, dtype=torch.float32, device=device))
    rhs = torch.full((4,), 7.0, dtype=torch.float32, device=device)
    empty_rhs = torch.empty(0, dtype=torch.float32, device=device)
    p.sync()
    rhs.sync()
    empty_rhs.sync()

    unrelated = torch.arange(4, dtype=torch.float32, device=device) + 3.0
    assert not unrelated.is_finished
    p.data = rhs
    assert not unrelated.is_finished, "fast data rebind should not flush unrelated pending ops"
    np.testing.assert_array_equal(_np(p), [7, 7, 7, 7])

    # 2. Zero-element materialized RHS also avoids flushing unrelated pending ops.
    unrelated2 = torch.arange(4, dtype=torch.float32, device=device) + 3.0
    assert not unrelated2.is_finished
    p.data = empty_rhs
    assert not unrelated2.is_finished, "empty data rebind should not flush unrelated pending ops"
    assert tuple(p.shape) == (0,)
    # Restore non-empty data and verify unrelated2 still produces correct values.
    p.data = rhs
    assert not unrelated2.is_finished
    np.testing.assert_array_equal(_np(p), [7, 7, 7, 7])
    np.testing.assert_array_equal(_np(unrelated2), [3, 4, 5, 6])

    # 3. Pending reader on p MUST see p's OLD storage even when p.data is replaced with empty(0).
    w = torch.nn.Parameter(torch.full((4,), 2.0, dtype=torch.float32, device=device))
    w.sync()
    x = torch.arange(1, 5, dtype=torch.float32, device=device)
    y = x * w  # unfinished reader of w
    w.data = torch.empty(0, dtype=torch.float32, device=device)
    np.testing.assert_array_equal(_np(y), [2, 4, 6, 8])

    # 4. Existing view retains old allocation and self-assignment stays safe.
    base = torch.arange(4, dtype=torch.float32, device=device)
    base.sync()
    view = base.view(2, 2)
    base.data = torch.full((4,), 9.0, dtype=torch.float32, device=device)
    np.testing.assert_array_equal(_np(view), [[0, 1], [2, 3]])
    np.testing.assert_array_equal(_np(base), [9, 9, 9, 9])
    base.data = base.data
    np.testing.assert_array_equal(_np(base), [9, 9, 9, 9])


def test_cuda_stream_wait_stream_record_stream_and_pending_graph():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    jt.sync_all(True)
    assert jt.core._has_pending_graph() is False

    x = torch.ones(4, dtype=torch.float32, device="cuda")
    x.sync()
    default_stream = torch.cuda.current_stream()
    user_stream = torch.cuda.Stream()
    assert default_stream.cuda_stream == 0
    assert user_stream.cuda_stream != 0

    # record_stream on default stream, user stream, and CPU tensor.
    x.record_stream(default_stream)
    x.record_stream(user_stream)
    torch.ones(4, device="cpu").record_stream(user_stream)
    with pytest.raises(TypeError):
        x.record_stream("not-a-stream")

    # wait_stream orders work across streams using the pooled relay path.
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    buf = torch.zeros(1024, dtype=torch.float32, device="cuda")
    buf.sync()
    with torch.cuda.stream(s1):
        buf.fill_(4.0)
    s2.wait_stream(s1)
    with torch.cuda.stream(s2):
        buf.add_(3.0)
    default_stream.wait_stream(s2)
    default_stream.synchronize()
    np.testing.assert_allclose(_np(buf), np.full(1024, 7.0, dtype=np.float32))


def test_device_singletons_reentrant_context_and_cache_invalidation():
    from jittor.compat.torch.tensor_state import _clear_resolution_caches

    t = torch.ones(2, device="cpu")
    d1 = t.device
    d2 = t.device
    assert d1 is d2 and d1.type == "cpu"

    # Re-entering the same device object as context manager stays safe.
    with d1:
        with d1:
            assert t.device == d1

    _clear_resolution_caches()
    d3 = t.device
    assert d3 == d1
    # Distributed & CUDA runtime caches survive clear/repopulate cleanly.
    assert isinstance(torch.distributed.is_initialized(), bool)
    if torch.cuda.is_available():
        c = torch.ones(2, device="cuda")
        assert c.device.type == "cuda"
        assert torch.cuda.current_stream() is not None


def test_lean_no_grad_enable_grad_and_set_grad_enabled_restore():
    assert torch.is_grad_enabled() is True

    with torch.no_grad():
        assert torch.is_grad_enabled() is False
        with torch.no_grad():
            torch.set_grad_enabled(True)
            assert torch.is_grad_enabled() is True
        # Exiting inner no_grad must restore outer no_grad (False).
        assert torch.is_grad_enabled() is False
    assert torch.is_grad_enabled() is True

    # Recursive @torch.no_grad() and method descriptor @torch.no_grad.
    @torch.no_grad()
    def rec(n):
        assert not torch.is_grad_enabled()
        return 0 if n <= 0 else 1 + rec(n - 1)

    assert rec(3) == 3
    assert torch.is_grad_enabled() is True

    class Helper:
        @torch.no_grad
        def run(self, v):
            assert not torch.is_grad_enabled()
            return v + 1

    assert Helper().run(4) == 5
    assert torch.is_grad_enabled() is True

    @torch.no_grad()
    def gen():
        yield torch.is_grad_enabled()
        yield torch.is_grad_enabled()

    assert list(gen()) == [False, False]
    assert torch.is_grad_enabled() is True


def test_module_var_roles_fast_path_live_mutations():
    class SimpleMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2))

    m = SimpleMod()
    assert [n for n, _ in m.named_parameters()] == ["w"]

    # Replacing existing Var attribute is visible immediately.
    new_w = torch.nn.Parameter(torch.full((2,), 5.0))
    m.w = new_w
    params = dict(m.named_parameters())
    assert params["w"] is new_w

    m.register_buffer("buf", torch.zeros(2))
    assert "buf" in dict(m.named_buffers())

    # Direct per-Var is_buffer/persistent mutation on native jt.Module is respected immediately.
    jm = jt.Module()
    jm.extra = jt.array([1.0, 2.0])
    assert "extra" in dict(jm.named_parameters())
    jm.extra.is_buffer = True
    assert "extra" not in dict(jm.named_parameters())
    assert "extra" in dict(jm.named_buffers())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_reflected_scalar_division_parity_and_autograd(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    vals = np.array([0.5, 2.0, -4.0, 3.0], dtype=np.float32)
    x = torch.tensor(vals, dtype=dtype, device=device, requires_grad=True)
    y1 = 1.0 / x
    y2 = 2.5 / x
    assert y1.dtype == dtype and y2.dtype == dtype
    rtol = 2e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 1e-6)
    np.testing.assert_allclose(_np(y1), 1.0 / vals, rtol=rtol, atol=1e-6)
    np.testing.assert_allclose(_np(y2), 2.5 / vals, rtol=rtol, atol=1e-6)

    y2.float().sum().backward()
    assert x.grad is not None and x.grad.dtype == dtype
    np.testing.assert_allclose(_np(x.grad), -2.5 / (vals * vals), rtol=rtol, atol=1e-5)

    # 0-d scalar tensor (e.g. clip_coef = max_norm / (total_norm + eps))
    s = torch.tensor(4.0, dtype=dtype, device=device)
    r = 1.0 / (s + 1e-6)
    assert r.dtype == dtype and r.ndim == 0
    np.testing.assert_allclose(float(r.float().item()), 1.0 / (4.0 + 1e-6), rtol=rtol)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_autograd_function_rebind_saved_inputs_and_second_derivative(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")

    class CubeFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            ctx.extra = {"nested": [x]}
            return x * x * x

        @staticmethod
        def backward(ctx, g):
            (x,) = ctx.saved_tensors
            return g * 3.0 * x * x

    x = torch.tensor([2.0, 3.0], dtype=torch.float32, device=device, requires_grad=True)
    y = CubeFn.apply(x)
    (dx,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    np.testing.assert_allclose(_np(dx), [12.0, 27.0], rtol=1e-5)
    (d2x,) = torch.autograd.grad(dx.sum(), x)
    np.testing.assert_allclose(_np(d2x), [12.0, 18.0], rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_scalar_division_preserves_rebased_view_autograd_history(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rtol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-5)

    # Reflected division on a view created before an in-place write + requires_grad_(True).
    a = torch.tensor([1.0, 2.0, 3.0], dtype=dtype, device=device)
    a.sync()
    v = a.view(3)
    a.add_(1.0)
    a.requires_grad_(True)
    (2.5 / v).float().sum().backward()
    assert a.grad is not None and a.grad.dtype == dtype
    expected_reflected = -2.5 / np.array([4.0, 9.0, 16.0], dtype=np.float32)
    np.testing.assert_allclose(_np(a.grad), expected_reflected, rtol=rtol, atol=1e-4)

    # Forward division on the same rebased-view history.
    b = torch.tensor([1.0, 2.0, 3.0], dtype=dtype, device=device)
    b.sync()
    bv = b.view(3)
    b.add_(1.0)
    b.requires_grad_(True)
    (bv / 2.5).float().sum().backward()
    assert b.grad is not None and b.grad.dtype == dtype
    expected_forward = np.full(3, 1.0 / 2.5, dtype=np.float32)
    np.testing.assert_allclose(_np(b.grad), expected_forward, rtol=rtol, atol=1e-4)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_data_alias_unsqueeze_does_not_raise_system_error(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x = torch.nn.Parameter(torch.arange(6, dtype=torch.float32, device=device))
    x.sync()
    u1 = x.data.unsqueeze(0)
    u2 = torch.unsqueeze(x.data, 0)
    u3 = x.data.unsqueeze(-1)
    assert tuple(u1.shape) == (1, 6)
    assert tuple(u2.shape) == (1, 6)
    assert tuple(u3.shape) == (6, 1)
    np.testing.assert_array_equal(_np(u1), np.arange(6, dtype=np.float32).reshape(1, 6))
    np.testing.assert_array_equal(_np(u2), np.arange(6, dtype=np.float32).reshape(1, 6))
    np.testing.assert_array_equal(_np(u3), np.arange(6, dtype=np.float32).reshape(6, 1))
    if device == "cuda":
        assert u1.data_ptr() == x.data_ptr()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("sync_rhs", [False, True])
def test_empty_data_rebind_preserves_storage_offset_and_backing_storage(device, sync_rhs):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    base = torch.arange(8, dtype=torch.float32, device=device)
    base.sync()
    rhs = base[3:3]
    if sync_rhs:
        rhs.sync()
    p = torch.ones(3, dtype=torch.float32, device=device)
    p.sync()
    p.data = rhs
    assert tuple(p.shape) == (0,)
    assert p.storage_offset() == 3

    # Detached sliced empty tensor (v->view == None, nonzero offset) also retains offset.
    rhs_det = base[4:4].detach()
    if sync_rhs:
        rhs_det.sync()
    p2 = torch.ones(2, dtype=torch.float32, device=device)
    p2.sync()
    p2.data = rhs_det
    assert tuple(p2.shape) == (0,)
    assert p2.storage_offset() == 4

    # Non-empty as_strided view with nonzero offset retains offset and values.
    rhs_strided = base.as_strided((2,), (1,), 5)
    if sync_rhs:
        rhs_strided.sync()
    p3 = torch.ones(2, dtype=torch.float32, device=device)
    p3.sync()
    p3.data = rhs_strided
    assert tuple(p3.shape) == (2,)
    assert p3.storage_offset() == 5
    np.testing.assert_array_equal(_np(p3), [5.0, 6.0])


def test_cached_device_objects_are_immutable_and_isolated():
    import copy, pickle
    a = torch.ones(2, device="cpu")
    b = torch.zeros(2, device="cpu")
    assert a.device is b.device
    with pytest.raises(AttributeError):
        a.device.type = "meta"
    with pytest.raises(AttributeError):
        a.device.index = 0
    with pytest.raises(AttributeError):
        a.device.custom_attr = 123
    with pytest.raises(AttributeError):
        del a.device.type
    assert b.device.type == "cpu" and b.device.index is None
    # copy/pickle still work on immutable device objects.
    assert copy.copy(a.device) == a.device
    assert copy.deepcopy(a.device) == a.device
    assert pickle.loads(pickle.dumps(a.device)) == a.device


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_split_respects_custom_getitem_and_numpy_sections_and_large_split_size(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x = torch.arange(8, dtype=torch.float32, device=device)
    x.sync()

    # Instance-level getitem hook must not be bypassed by _cuda_fast_narrow.
    calls = []
    orig_getitem = jt.Var.getitem

    def custom_getitem(*args):
        calls.append(args)
        return orig_getitem(x, *args)

    x.getitem = custom_getitem
    parts = jt.split(x, [4, 4])
    assert len(calls) > 0, "custom instance getitem hook was bypassed by split()"
    assert [tuple(p.shape) for p in parts] == [(4,), (4,)]
    del x.getitem

    # NumPy array section sizes must not raise ambiguous truth-value error.
    np_parts = jt.split(x, np.array([3, 5]))
    assert [tuple(p.shape) for p in np_parts] == [(3,), (5,)]
    np.testing.assert_array_equal(_np(np_parts[0]), [0, 1, 2])
    np.testing.assert_array_equal(_np(np_parts[1]), [3, 4, 5, 6, 7])

    # Large split_size near INT64_MAX must not signed-overflow.
    huge_parts = torch.split(x, (1 << 62), dim=0)
    assert len(huge_parts) == 1 and tuple(huge_parts[0].shape) == (8,)
    np.testing.assert_array_equal(_np(huge_parts[0]), np.arange(8, dtype=np.float32))


def test_install_context_runtime_caches_hit_and_invalidate():
    from jittor.compat.torch.installers.cuda import api as cuda_api
    from jittor.compat.torch.installers import distributed as dist_api
    from jittor.compat.torch.tensor_state import _clear_resolution_caches

    _clear_resolution_caches()
    assert cuda_api._CUDA_RT_CACHE == (None, None, None)
    assert dist_api._DIST_STATE_CACHE == (None, None, None)

    rt1 = cuda_api._cuda_runtime()
    target_c, ctx_c, cached_rt = cuda_api._CUDA_RT_CACHE
    assert target_c is not None and ctx_c is not None and cached_rt is rt1
    assert cuda_api._cuda_runtime() is rt1

    init1 = dist_api._api_dist_is_initialized()
    target_d, ctx_d, cached_state = dist_api._DIST_STATE_CACHE
    assert target_d is not None and ctx_d is not None and isinstance(cached_state, dict)
    assert dist_api._api_dist_is_initialized() == init1

    # Clearing resolution caches drops both caches cleanly.
    _clear_resolution_caches()
    assert cuda_api._CUDA_RT_CACHE == (None, None, None)
    assert dist_api._DIST_STATE_CACHE == (None, None, None)
    assert cuda_api._cuda_runtime() is rt1
    assert cuda_api._CUDA_RT_CACHE[2] is rt1
