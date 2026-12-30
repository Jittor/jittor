"""Size factory dispatch, including options that must keep their general path."""
import contextlib
import functools

import numpy as np
import pytest

import jittor as jt
import torch
from jittor.compat.torch.installers import factories
from jittor.compat.torch.fidelity import fidelity_of


_NAMES = ("ones", "zeros", "empty", "full")


@pytest.fixture(params=("cpu", "cuda", "meta"))
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


@pytest.fixture(params=_NAMES)
def factory(request):
    return getattr(torch, request.param)


def _make(factory, *args, **kwargs):
    if factory is torch.full:
        kwargs["fill_value"] = 2.5
    return factory(*args, **kwargs)


def _check(x, shape, device, dtype):
    assert tuple(x.shape) == shape
    assert x.dtype is dtype and x.device.type == device
    assert x.is_leaf and x.grad_fn is None and not x.requires_grad
    if device == "meta":
        assert x.is_meta
    else:
        x.sync()
        assert x.location() == ("device" if device == "cuda" else "cpu")
        assert x._jittor_torch_ext_mutable


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32,
                                   torch.int64, torch.bool, torch.complex64])
def test_fresh_typed_result(factory, device, dtype):
    x = _make(factory, (2, 3), device=device, dtype=dtype)
    y = _make(factory, (2, 3), device=torch.device(device), dtype=dtype,
              requires_grad=False)
    _check(x, (2, 3), device, dtype)
    _check(y, (2, 3), device, dtype)
    if device != "meta":
        assert x.data_ptr() != y.data_ptr()
        if factory is not torch.empty:
            expected = {"ones": 1, "zeros": 0, "full": 2.5}[factory.__name__]
            if dtype is torch.int64:
                expected = int(expected)
            if dtype is torch.bool:
                expected = bool(expected)
            if dtype is torch.bfloat16:
                x = x.float()
            np.testing.assert_array_equal(x.cpu().numpy(), np.full((2, 3), expected))
        y.fill_(0)


def test_shapes(factory, device):
    dim = torch.tensor(3, device="cuda" if device == "cuda" else "cpu")
    for size in ((2, 3), [2, 3], torch.Size([2, 3]), jt.NanoVector((2, 3)),
                 (np.int64(2), dim)):
        for value in (_make(factory, size, device=device),
                      _make(factory, size=size, device=device)):
            _check(value, (2, 3), device, torch.float32)
    for size in ((), (0, 3)):
        _check(_make(factory, size, device=device), size, device, torch.float32)
    if factory is not torch.full:
        for size in ((), (2, 3), (0, 3)):
            _check(factory(*size, device=device), size, device, torch.float32)
    with pytest.raises(TypeError):
        _make(factory, (2, 3), size=(2, 3), device=device)
    with pytest.raises((RuntimeError, ValueError)):
        _make(factory, (-1, 2), device=device)
    if device == "meta":
        with pytest.raises(TypeError):
            _make(factory, (True, 2), device=device)
    elif factory is not torch.full:
        _check(_make(factory, (True, 2), device=device), (1, 2), device, torch.float32)
        _check(_make(factory, size=(True, False), device=device), (1, 0), device, torch.float32)


def test_live_defaults_and_nested_placement(factory, device):
    previous = torch.get_default_dtype()
    try:
        with torch.device(device):
            for dtype in (torch.float32, torch.float64, torch.float32):
                torch.set_default_dtype(dtype)
                _check(_make(factory, (2, 3)), (2, 3), device, dtype)
                _check(_make(factory, (2, 3), device=None, dtype=None), (2, 3), device, dtype)
                with torch.device("meta"):
                    assert factories.in_meta_device_context()
                    assert _make(factory, (2, 3)).is_meta
                    _check(_make(factory, (2, 3), device="cpu"), (2, 3), "cpu", dtype)
                assert _make(factory, (2, 3)).device.type == device
    finally:
        torch.set_default_dtype(previous)


def test_layout_and_grad(factory, device):
    with torch.no_grad():
        x = _make(factory, (2, 3), device=device, layout=torch.strided, requires_grad=True)
    assert x.requires_grad and x.is_leaf
    with pytest.raises(RuntimeError):
        _make(factory, (2, 3), device=device, dtype=torch.int64, requires_grad=True)
    with pytest.raises(NotImplementedError):
        _make(factory, (2, 3), device=device, layout=torch.sparse_coo)
    if device == "meta":
        with pytest.raises(RuntimeError):
            _make(factory, (2, 3), device=device, pin_memory=True)
    elif device == "cpu":
        pinned = _make(factory, (2, 3), device=device, pin_memory=True)
        assert pinned.is_pinned()


def test_out_validation_and_identity(factory, device):
    out = torch.full((2, 3), 7., device=device, dtype=torch.float64)
    for options in (dict(dtype=torch.float32), dict(device="cpu" if device != "cpu" else "meta")):
        with pytest.raises(RuntimeError):
            _make(factory, (2, 3), out=out, **options)
    with pytest.raises(NotImplementedError):
        _make(factory, (3, 2), out=out)
    if device != "meta":
        np.testing.assert_array_equal(out.cpu().numpy(), np.full((2, 3), 7.))
    result = _make(factory, (2, 3), out=out)
    assert result is out and result.dtype is torch.float64
    if device != "meta" and factory is not torch.empty:
        np.testing.assert_array_equal(out.cpu().numpy(), np.full(
            (2, 3), {"ones": 1., "zeros": 0., "full": 2.5}[factory.__name__]))


def test_full_inference_and_bounds(device):
    for scalar, dtype in ((True, torch.bool), (3, torch.int64), (1j, torch.complex64)):
        assert torch.full((2,), scalar, device=device).dtype is dtype
    for scalar, dtype in ((128, torch.int8), (65536., torch.float16)):
        with pytest.raises(RuntimeError, match="overflow"):
            torch.full((2,), scalar, dtype=dtype, device=device)


def test_channels_last_3d(device):
    shape = (2, 3, 4, 5, 6)
    x = torch.empty(shape, device=device, memory_format=torch.channels_last_3d)
    y = torch.empty_like(x, memory_format=torch.channels_last_3d)
    for value in (x, y):
        assert value.device.type == device
        assert tuple(value.stride()) == (360, 1, 90, 18, 3)


def test_live_delegate_and_public_identity(factory, device, monkeypatch):
    name = factory.__name__
    assert factory is factories.FACTORY_APIS[name]
    assert fidelity_of("torch." + name).implementation is factory
    state = factories.get_install_context(jt).state
    table = state["factory_implementations"]
    original = table[name]
    calls = []

    def observed(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setitem(state, "factory_implementations", {**table, name: observed})
    _make(factory, (2, 3), device=device, dtype=torch.float32)
    assert len(calls) == (0 if device == "meta" else 1)


def test_modified_partial(factory, monkeypatch):
    name = factory.__name__
    state = factories.get_install_context(jt).state
    table = state["factory_implementations"]
    impl = table[name]
    modified = functools.partial(impl, requires_grad=True)
    monkeypatch.setitem(state, "factory_implementations", {**table, name: modified})
    assert not factories._is_stock_constructor_partial(name, modified)
    if name != "full":
        assert factory((2, 3), device="cpu").requires_grad


def test_like_and_size_out_override():
    class Tracked(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return func.__name__

    x = torch.ones((2, 3)).as_subclass(Tracked)
    for name in _NAMES:
        fn = getattr(torch, name + "_like")
        assert (fn(x, 1.) if name == "full" else fn(x)) == name + "_like"
    out = torch.zeros((2, 3)).as_subclass(Tracked)
    for name in _NAMES:
        fn = getattr(torch, name)
        assert (fn((2, 3), 2.5, out=out) if name == "full" else fn((2, 3), out=out)) == name
        np.testing.assert_array_equal(out.as_subclass(torch.Tensor).cpu().numpy(), np.zeros((2, 3)))


def test_rocm_routing_is_preserved(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(jt.compiler, "has_rocm", True)
    monkeypatch.setattr(factories, "_try_rocm_factory", lambda *args, **kw: sentinel)
    for name in ("empty", "zeros"):
        assert getattr(torch, name)((2, 3), device="cpu") is sentinel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_ordinals_and_empty_hook(factory, monkeypatch):
    observed = []
    fresh = factories._fresh_cuda_empty

    def observe(*args):
        observed.append(args[1])
        return fresh(*args)

    monkeypatch.setattr(factories, "_fresh_cuda_empty", observe)
    with jt.flag_scope(use_cuda=1):
        for index in range(torch.cuda.device_count()):
            x = _make(factory, (2, 3), device=f"cuda:{index}")
            x.sync()
            assert x.device.index == index and x.location() == "device"
        with pytest.raises(RuntimeError):
            _make(factory, (2, 3), device=f"cuda:{torch.cuda.device_count()}")
    if factory is torch.empty:
        assert "empty" in observed


def test_plain_sizes_skip_general_shape_conversion(factory, monkeypatch):
    calls = []
    convert = factories._shape_arg

    def observe(value):
        calls.append(value)
        return convert(value)

    monkeypatch.setattr(factories, "_shape_arg", observe)
    _make(factory, (2, 3), device="cpu", dtype=torch.float32)
    if not jt.compiler.has_rocm:
        assert not calls
    before_nonplain = len(calls)
    _make(factory, (2, np.int64(3)), device="cpu", dtype=torch.float32)
    assert len(calls) == before_nonplain + 1


def test_rocm_fallback_produces_correct_cpu_result(factory, monkeypatch):
    monkeypatch.setattr(jt.compiler, "has_rocm", True)
    monkeypatch.setattr(factories, "_try_rocm_factory", lambda *args, **kw: None)
    x = _make(factory, (2, 3), device="cpu", dtype=torch.float32)
    _check(x, (2, 3), "cpu", torch.float32)
    if factory is not torch.empty:
        expected = {"ones": 1.0, "zeros": 0.0, "full": 2.5}[factory.__name__]
        np.testing.assert_array_equal(x.cpu().numpy(), np.full((2, 3), expected, dtype=np.float32))


def test_persistent_device_and_context_priority(factory):
    from jittor.compat.torch import frontend

    previous = frontend.default_device()
    with jt.flag_scope(use_cuda=jt.flags.use_cuda):
        try:
            for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
                torch.set_default_device(dev)
                assert _make(factory, (2, 3)).device.type == dev
                with torch.device("meta"):
                    assert _make(factory, (2, 3), device=None).is_meta
                    assert _make(factory, (2, 3), device=dev).device.type == dev
        finally:
            torch.set_default_device(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pinned_cpu_with_cuda_enabled(factory):
    with jt.flag_scope(use_cuda=1):
        value = _make(factory, (2, 3), device="cpu", pin_memory=True)
        assert value.is_pinned() and value.device.type == "cpu"


def test_wrong_dtype_out_does_not_change_holder(factory):
    out = torch.zeros((3, 2), dtype=torch.int64, device="cpu").t()
    pointer = out.data_ptr()
    with pytest.raises(RuntimeError):
        _make(factory, (2, 3), out=out, dtype=torch.float32)
    assert out.data_ptr() == pointer and out.stride() == (1, 2)
    assert _make(factory, (2, 3), out=out) is out
    assert out.data_ptr() == pointer and out.stride() == (1, 2)


def test_invalid_out_options_do_not_mutate_out(factory):
    out = torch.full((2, 3), 7.0, dtype=torch.float32, device="cpu")
    ptr = out.data_ptr()
    for bad_kwargs, exc_type in (
        ({"requires_grad": "invalid"}, TypeError),
        ({"requires_grad": 1}, TypeError),
        ({"pin_memory": "bad"}, TypeError),
        ({"layout": torch.sparse_coo}, NotImplementedError),
    ):
        with pytest.raises(exc_type):
            _make(factory, (2, 3), out=out, **bad_kwargs)
        assert out.data_ptr() == ptr
        assert not out.requires_grad
        np.testing.assert_array_equal(out.cpu().numpy(), np.full((2, 3), 7.0, dtype=np.float32))


def test_empty_out_does_not_allocate_temporary_buffer(device, monkeypatch):
    out = torch.empty((2, 3), dtype=torch.float32, device=device)
    out5_contig = torch.empty((2, 3, 4, 5, 6), dtype=torch.float32, device=device)
    out5_cl3d = torch.empty((2, 3, 4, 5, 6), dtype=torch.float32, device=device,
                            memory_format=torch.channels_last_3d)
    ptr = None if device == "meta" else out.data_ptr()
    orig_strides = out.stride()
    orig5_strides = out5_contig.stride()

    def _forbid(*args, **kwargs):
        raise AssertionError("empty(out=...) must not allocate temporary storage")

    monkeypatch.setattr(factories._native_creation, "empty", _forbid)
    monkeypatch.setattr(factories, "_fresh_cuda_empty", _forbid)
    res = torch.empty((2, 3), out=out, memory_format=torch.contiguous_format)
    assert res is out and res.stride() == orig_strides
    if ptr is not None:
        assert res.data_ptr() == ptr
    res2 = torch.empty(size=(2, 3), out=out)
    assert res2 is out
    res5 = torch.empty((2, 3, 4, 5, 6), out=out5_cl3d, memory_format=torch.channels_last_3d)
    assert res5 is out5_cl3d
    with pytest.raises(NotImplementedError):
        torch.empty((3, 2), out=out)
    # Invalid rank for channels_last_3d / channels_last must raise before mutating grad state.
    with pytest.raises(RuntimeError):
        torch.empty((2, 3), out=out, memory_format=torch.channels_last_3d, requires_grad=True)
    assert not out.requires_grad and out.stride() == orig_strides
    with pytest.raises(RuntimeError):
        torch.empty((2, 3), out=out, memory_format=torch.channels_last, requires_grad=True)
    assert not out.requires_grad
    # Incompatible strides for channels_last_3d must raise before mutating grad state.
    with pytest.raises(NotImplementedError):
        torch.empty((2, 3, 4, 5, 6), out=out5_contig,
                    memory_format=torch.channels_last_3d, requires_grad=True)
    assert not out5_contig.requires_grad and out5_contig.stride() == orig5_strides
    if device != "meta":
        assert out.data_ptr() == ptr


@pytest.mark.parametrize("in_no_grad", [False, True])
def test_fast_path_leaf_reactivation_accumulates_grad(factory, device, in_no_grad):
    if device == "meta":
        pytest.skip("harness-limited: meta tensors have no gradient values to compare with NumPy")
    ctx = torch.no_grad() if in_no_grad else contextlib.nullcontext()
    with ctx:
        x = _make(factory, (2, 3), device=device, dtype=torch.float32)
    if factory is torch.empty:
        with torch.no_grad():
            x.fill_(1.0)
    x.requires_grad_(True)
    (x * 2.0).sum().backward()
    (x * 3.0).sum().backward()
    assert x.is_leaf and x.grad_fn is None
    np.testing.assert_allclose(x.grad.cpu().numpy(), np.full((2, 3), 5.0, dtype=np.float32))
