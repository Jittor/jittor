"""Stop-grad unaliased in-place writes stay lazy and ordered during training."""
import numpy as np
import pytest
import jittor as jt
import torch

from _helpers.common import device_flags_for, get_all_device_types


@pytest.fixture(params=get_all_device_types())
def device(request):
    with jt.flag_scope(**device_flags_for(request.param), auto_flush_ops=0):
        yield request.param


def _count_global_sync(monkeypatch):
    original = jt.sync_all
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(jt, "sync_all", counted)
    return calls


def test_grad_enabled_new_empty_bernoulli_div_chain_stays_lazy_without_sync(device, monkeypatch):
    orig_ordered = jt.core._try_ordered_unaliased_inplace
    orig_defer = jt.core._try_defer_unaliased_inplace
    ordered_hits = []
    defer_hits = []

    def observe_ordered(target, source):
        res = orig_ordered(target, source)
        ordered_hits.append(bool(res))
        return res

    def observe_defer(target, source, fresh_result=False, fresh_basic_result=False):
        res = orig_defer(target, source, fresh_result, fresh_basic_result)
        defer_hits.append(bool(res))
        return res

    with torch.enable_grad():
        x = torch.randn((8, 4, 4, 6), device=device, requires_grad=True)
        monkeypatch.setattr(jt.core, "_try_ordered_unaliased_inplace", observe_ordered)
        monkeypatch.setattr(jt.core, "_try_defer_unaliased_inplace", observe_defer)
        calls = _count_global_sync(monkeypatch)

        mask = x.new_empty((8, 1, 1, 1)).bernoulli_(0.75)
        if device == "cuda":
            assert ordered_hits == [True]
            assert not mask._mem_ptr_now

        mask.div_(0.75)
        if device == "cuda":
            assert defer_hits == [True]
            assert not mask._mem_ptr_now

        out = x * mask
        out.sum().backward()
        assert not calls

        mask_np = mask.detach().cpu().numpy()
        assert np.all(np.isclose(mask_np, 0.0) | np.isclose(mask_np, 1.0 / 0.75))
        np.testing.assert_allclose(
            x.grad.detach().cpu().numpy(),
            np.broadcast_to(mask_np, x.shape),
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.parametrize("storage_dtype", [torch.float32, torch.int32, torch.int64])
def test_grad_enabled_stop_grad_buffer_update_preserves_readers_and_ptr(device, storage_dtype, monkeypatch):
    orig_ordered = jt.core._try_ordered_unaliased_inplace
    outcomes = []

    def observe(target, source):
        res = orig_ordered(target, source)
        outcomes.append(bool(res))
        return res

    host_dtype = {torch.int32: np.int32, torch.int64: np.int64}.get(storage_dtype, np.float32)
    expected = np.arange(12, dtype=host_dtype).reshape(3, 4)
    with torch.enable_grad():
        value = torch.tensor(expected, device=device, dtype=storage_dtype)
        value.sync()
        pointer = int(value._mem_ptr_now)
        token, version = value._saved_storage_version()[1:]
        prior_reader = value * 2
        increment = 1 if storage_dtype in (torch.int32, torch.int64) else 0.5
        rhs = value + increment

        monkeypatch.setattr(jt.core, "_try_ordered_unaliased_inplace", observe)
        calls = _count_global_sync(monkeypatch)
        assert value.copy_(rhs) is value
        assert not calls
        if device == "cuda":
            assert outcomes == [True]
        assert value._saved_storage_version()[1:] == [token, version + 1]
        np.testing.assert_array_equal(value.cpu().numpy(), expected + increment)
        np.testing.assert_array_equal(prior_reader.cpu().numpy(), expected * 2)
        assert value.data_ptr() == pointer


def test_grad_enabled_requires_grad_alias_and_exported_ptr_decline_fastpath(device):
    with torch.enable_grad():
        base = torch.ones((4, 4), device=device, requires_grad=True)
        non_leaf = base * 2
        assert not jt.core._try_ordered_unaliased_inplace(non_leaf, torch.zeros_like(non_leaf))
        assert not jt.core._try_defer_unaliased_inplace(non_leaf, torch.zeros_like(non_leaf), True)

        dst = torch.empty((4, 4), device=device)
        src_grad = base * 3
        assert not jt.core._try_ordered_unaliased_inplace(dst, src_grad)

        aliased = torch.empty((4, 4), device=device)
        view = aliased.view(-1)
        assert view.numel() == aliased.numel()
        with torch.no_grad():
            lazy_rhs = torch.rand((4, 4), device=device)
        assert not jt.core._try_ordered_unaliased_inplace(aliased, lazy_rhs)

        # Exporting data_ptr() must preserve physical storage address on bernoulli_.
        exported = torch.empty((4, 4), device=device)
        ptr = exported.data_ptr()
        exported.bernoulli_(1.0)
        assert exported.data_ptr() == ptr
        np.testing.assert_array_equal(exported.cpu().numpy(), np.ones((4, 4), dtype=np.float32))


def test_grad_enabled_mutating_non_grad_buffer_after_trainable_read_raises(device):
    """Mutating a non-grad tensor (lazy or materialized) after a trainable op
    saves it for backward must still trigger PyTorch's inplace version error."""
    with torch.enable_grad():
        # 1. Lazy non-grad mask mutated via div_ after trainable multiply.
        x1 = torch.randn((4, 4), device=device, requires_grad=True)
        mask = x1.new_empty((4, 4)).bernoulli_(0.5)
        y1 = x1 * mask
        mask.div_(0.5)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y1.sum().backward()

        # 2. Materialized non-grad buffer mutated via add_ after trainable multiply.
        x2 = torch.randn((4, 4), device=device, requires_grad=True)
        buf = torch.ones((4, 4), device=device)
        buf.sync()
        y2 = x2 * buf
        buf.add_(1.0)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y2.sum().backward()


def test_grad_enabled_lazy_new_empty_bernoulli_div_defers_without_sync(device, monkeypatch):
    """When new_empty takes the lazy EmptyOp fallback (e.g. while async CUDA work
    is in flight), it must construct EmptyOp under no_grad without a detach clone
    so bernoulli_() and div_() both stay deferred with zero Var.sync() calls."""
    import jittor.compat.torch.installers.tensor.method_api as ma

    orig_defer = jt.core._try_defer_unaliased_inplace
    defer_hits = []

    def observe_defer(target, source, fresh_result=False, fresh_basic_result=False):
        res = orig_defer(target, source, fresh_result, fresh_basic_result)
        defer_hits.append(bool(res))
        return res

    with torch.enable_grad():
        x = torch.randn((8, 4, 4, 6), device=device, requires_grad=True)
        # Force the lazy EmptyOp path (simulating async_exec_inflight != 0).
        monkeypatch.setattr(ma, "_CUDA_FAST_EMPTY", None)
        monkeypatch.setattr(jt.core, "_try_defer_unaliased_inplace", observe_defer)
        calls = _count_global_sync(monkeypatch)

        raw = x.new_empty((8, 1, 1, 1))
        assert raw._producer_name() == "empty"
        assert not raw.requires_grad

        mask = raw.bernoulli_(0.75)
        if device == "cuda":
            assert defer_hits == [True]
            assert not mask._mem_ptr_now

        mask.div_(0.75)
        if device == "cuda":
            assert defer_hits == [True, True]
            assert not mask._mem_ptr_now

        out = x * mask
        out.sum().backward()
        assert not calls

        mask_np = mask.detach().cpu().numpy()
        assert np.all(np.isclose(mask_np, 0.0) | np.isclose(mask_np, 1.0 / 0.75))
        np.testing.assert_allclose(
            x.grad.detach().cpu().numpy(),
            np.broadcast_to(mask_np, x.shape),
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bernoulli_inplace_cross_device_inside_module_preserves_target_device():
    """bernoulli_() on a tensor whose device differs from the enclosing
    nn.Module's active placement scope must stay on the tensor's own device."""
    with jt.flag_scope(use_cuda=1):
        class _CpuModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(2, device="cpu"))

            def forward(self, t):
                return t.bernoulli_(0.5)

        class _CudaModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(2, device="cuda"))

            def forward(self, t):
                return t.bernoulli_(0.5)

        cpu_mod = _CpuModule()
        cuda_mod = _CudaModule()

        # 1. CUDA tensor inside a CPU module must remain on CUDA and use CUDA RNG.
        torch.cuda.manual_seed(12345)
        ref_cuda = torch.empty((16, 16), device="cuda").bernoulli_(0.5)
        ref_cuda.sync()

        torch.cuda.manual_seed(12345)
        t_cuda = torch.empty((16, 16), device="cuda")
        out_cuda = cpu_mod(t_cuda)
        out_cuda.sync()
        assert out_cuda.device.type == "cuda"
        assert out_cuda.location() == "device"
        np.testing.assert_array_equal(out_cuda.cpu().numpy(), ref_cuda.cpu().numpy())

        # 2. CPU tensor inside a CUDA module must remain on CPU and use CPU RNG.
        torch.manual_seed(54321)
        ref_cpu = torch.empty((16, 16), device="cpu").bernoulli_(0.5)
        ref_cpu.sync()

        torch.manual_seed(54321)
        t_cpu = torch.empty((16, 16), device="cpu")
        out_cpu = cuda_mod(t_cpu)
        out_cpu.sync()
        assert out_cpu.device.type == "cpu"
        assert out_cpu.location() == "cpu"
        np.testing.assert_array_equal(out_cpu.numpy(), ref_cpu.numpy())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_new_empty_and_new_zeros_honor_force_cpu_on_unmaterialized_ambient_tensor():
    """An unmaterialized ambient (placement_backend < 0) tensor tagged
    _jittor_torch_force_cpu=True must not allocate new_empty/new_zeros on CUDA
    when jt.flags.use_cuda == 1, and _bernoulli_values must sample on CPU."""
    import jittor.compat.torch.installers.tensor.method_api as ma

    with jt.flag_scope(use_cuda=1):
        ambient_lazy = (jt.zeros((4,), "float32") + 1.0).stop_grad()
        ambient_lazy.__class__ = torch.Tensor
        ambient_lazy._jittor_torch_force_cpu = True
        assert ambient_lazy.placement_backend < 0
        assert ambient_lazy.location() == "none"
        assert ma._resolve_new_cuda_dev_id(ambient_lazy, None) is None

        e = ambient_lazy.new_empty((4,))
        z = ambient_lazy.new_zeros((4,))
        e.sync()
        z.sync()
        assert e.device.type == "cpu" and e.location() == "cpu"
        assert z.device.type == "cpu" and z.location() == "cpu"
        np.testing.assert_array_equal(z.numpy(), np.zeros(4, dtype=np.float32))

        sampled = ma._bernoulli_values(ambient_lazy, 0.5, _raw_ok=True)
        sampled.sync()
        assert sampled.device.type == "cpu" and sampled.location() == "cpu"
