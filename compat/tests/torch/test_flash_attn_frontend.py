"""The public FlashAttention facade preserves the caller's tensor frontend."""
import importlib.util
from pathlib import Path

import pytest
import torch
import jittor as jt


@pytest.fixture
def facade(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "shim/resources/stubs/flash_attn/__init__.py"
    spec = importlib.util.spec_from_file_location("flash_frontend_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Simulate an extension allocating its result through the native factory.
    # The actual fused CUDA forward/backward has separate device acceptance.
    monkeypatch.setattr(module, "_native_function", lambda name: (
        lambda q, *args, **kwargs: jt.zeros(q.shape, dtype=q.dtype)))
    return module


def test_native_result_preserves_torch_tensor_interface(facade):
    query = torch.ones((1, 2, 1, 4), device="cpu")
    result = facade.flash_attn_func(query, query, query)
    assert type(result) is torch.Tensor
    assert result.device == query.device
    assert callable(result.square)
    # The frontend scope must not change subsequent native construction.
    assert type(jt.zeros((1,))) is jt.Var


def test_native_callers_keep_native_results(facade):
    query = jt.ones((1, 2, 1, 4))
    result = facade.flash_attn_func(query, query, query)
    assert type(result) is jt.Var


def test_native_failure_restores_frontend_scope(facade, monkeypatch):
    def fail(query, *args, **kwargs):
        assert type(jt.zeros(query.shape)) is torch.Tensor
        raise RuntimeError("extension failed")

    monkeypatch.setattr(facade, "_native_function", lambda name: fail)
    query = torch.ones((1, 2, 1, 4), device="cpu")
    with pytest.raises(RuntimeError, match="extension failed"):
        facade.flash_attn_func(query, query, query)
    assert type(jt.zeros((1,))) is jt.Var


@pytest.mark.parametrize('varlen', [False, True])
def test_official_custom_backward_connects_frozen_extension_outputs(monkeypatch, tmp_path, varlen):
    from types import SimpleNamespace
    from jittor.compat.shim.backends import flash_attention

    def forward(q, k, v, *args):
        # Extension factories publish values without a native autograd graph.
        output = (q + 2*k + 3*v).detach()
        assert not output.requires_grad
        return output, None, None, None

    def backward(gradient, *args):
        return gradient, 2*gradient, 3*gradient

    low = SimpleNamespace(fwd=forward, varlen_fwd=forward,
                          bwd=backward, varlen_bwd=backward)
    monkeypatch.setattr(flash_attention, '_native_supported_dtype', lambda value: True)
    backend = flash_attention._make_official_backend(low, tmp_path)
    values = [torch.tensor([[[[1., 2.]]]], requires_grad=True) for _ in range(3)]

    def call():
        if varlen:
            lengths = torch.tensor([0, 1], dtype=torch.int32)
            return backend.flash_attn_varlen_func(
                *(value.reshape(1, 1, 2) for value in values), lengths, lengths, 1, 1)
        return backend.flash_attn_func(*values)

    output = call()
    assert output.requires_grad
    output.sum().backward()
    for factor, value in zip((1., 2., 3.), values):
        torch.testing.assert_close(value.grad, torch.full_like(value, factor))
    with torch.no_grad():
        assert not call().requires_grad


def test_opaque_extension_replay_is_refused(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from jittor.compat.shim.backends import flash_attention

    def forward(q, k, v, *args):
        return (q + k + v).detach(), None, None, None

    low = SimpleNamespace(fwd=forward, varlen_fwd=forward,
                          bwd=lambda *args: (), varlen_bwd=lambda *args: ())
    monkeypatch.setattr(flash_attention, '_native_supported_dtype', lambda value: True)
    backend = flash_attention._make_official_backend(low, tmp_path)
    runner = jt.capture_step(lambda value: backend.flash_attn_func(value, value, value))
    try:
        for index in range(4):
            value = torch.full((1, 2, 1, 4), float(index), device='cpu')
            torch.testing.assert_close(runner(value), 3*value)
        assert 'Python extension boundary' in runner.refused
    finally:
        runner.invalidate()


def test_official_build_dir_ignores_checkout_move_and_dim_order(monkeypatch, tmp_path):
    from jittor.compat.shim.backends import flash_attention

    roots = []
    for name in ("tree_a", "tree_b"):
        root = tmp_path / name
        src_dir = root / "csrc" / "flash_attn" / "src"
        cutlass_dir = root / "csrc" / "cutlass" / "include" / "cutlass"
        src_dir.mkdir(parents=True)
        cutlass_dir.mkdir(parents=True)
        (root / "csrc" / "flash_attn" / "flash_api.cpp").write_text("// api\n")
        (src_dir / "flash.h").write_text("// header\n")
        (cutlass_dir / "cutlass.h").write_text("// cutlass\n")
        for dim in ("64", "128"):
            (src_dir / f"flash_fwd_hdim{dim}_fp16_sm80.cu").write_text("// cu\n")
        roots.append(root)

    monkeypatch.setenv("JITTOR_TORCH_EXTENSIONS_DIR", str(tmp_path / "ext"))
    monkeypatch.setenv("JITTOR_FLASH_ATTN_HEAD_DIMS", "64,128")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_DTYPES", "bf16,fp16")
    dir_a = flash_attention._official_build_dir(roots[0])
    obj_a = flash_attention._official_object_cache_dir(roots[0])
    packed_a = flash_attention._official_packed_build_dir(roots[0])

    monkeypatch.setenv("JITTOR_FLASH_ATTN_HEAD_DIMS", "128,64")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_DTYPES", "fp16,bf16")
    dir_b = flash_attention._official_build_dir(roots[1])
    obj_b = flash_attention._official_object_cache_dir(roots[1])
    packed_b = flash_attention._official_packed_build_dir(roots[1])

    assert dir_a == dir_b
    assert obj_a == obj_b
    assert packed_a == packed_b
    assert flash_attention._official_head_dim_bucket(48) == "64"
    assert flash_attention._official_head_dim_bucket(80) == "96"
    assert flash_attention._official_head_dim_bucket(128) == "128"


def test_direct_flash_attn_call_uses_load_backend_for_capability(monkeypatch):
    from types import SimpleNamespace

    path = Path(__file__).resolve().parents[2] / "shim/resources/stubs/flash_attn/__init__.py"
    spec = importlib.util.spec_from_file_location("flash_lazy_capability_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    seen = []
    backend = SimpleNamespace(
        flash_attn_func=lambda q, k, v, *args, **kwargs: jt.zeros(q.shape, dtype=q.dtype)
    )
    loader = SimpleNamespace(
        load_backend_for=lambda head_dim, dtype: (seen.append((head_dim, dtype)) or (backend, None)),
        load_backend=lambda: (_ for _ in ()).throw(AssertionError("should use load_backend_for")),
        backend_name=lambda: "official",
        required=lambda: False,
        last_error=lambda: None,
        _float32_cast_target=lambda: None,
    )
    monkeypatch.setattr(module, "_flashattn_jittor", loader)

    q = torch.ones((1, 4, 2, 64), dtype=torch.bfloat16, device="cpu")
    out = module.flash_attn_func(q, q, q)
    assert tuple(out.shape) == (1, 4, 2, 64)
    assert seen == [(64, "bfloat16")]


def test_short_env_aliases_for_flash_attention(monkeypatch, tmp_path):
    from jittor.compat.shim.backends import flash_attention

    src_dir = tmp_path / "csrc" / "flash_attn" / "src"
    src_dir.mkdir(parents=True)
    (tmp_path / "csrc" / "flash_attn" / "flash_api.cpp").write_text("// api\n")
    (src_dir / "flash.h").write_text("// header\n")

    monkeypatch.delenv("JITTOR_FLASH_ATTN_JITTOR_REQUIRED", raising=False)
    monkeypatch.delenv("JITTOR_FLASHATTN_JITTOR_REQUIRED", raising=False)
    monkeypatch.setenv("JITTOR_FLASH_ATTN_REQUIRED", "1")
    assert flash_attention.required() is True

    monkeypatch.delenv("JITTOR_FLASH_ATTN_JITTOR_SRC", raising=False)
    monkeypatch.setenv("JITTOR_FLASH_ATTN_SRC", str(tmp_path))
    assert str(tmp_path) in flash_attention.explicit_source_roots()


def test_official_backend_accepts_native_jittor_vars(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from jittor.compat.shim.backends import flash_attention

    def forward(q, k, v, *args):
        return (q + k + v).detach(), None, None, None

    low = SimpleNamespace(
        fwd=forward,
        varlen_fwd=forward,
        bwd=lambda g, *args: (g, g, g),
        varlen_bwd=lambda g, *args: (g, g, g),
    )
    monkeypatch.setattr(flash_attention, "_native_supported_dtype", lambda value: True)
    backend = flash_attention._make_official_backend(low, tmp_path)
    q = jt.ones((1, 2, 1, 4))
    out = backend.flash_attn_func(q, q, q)
    assert tuple(out.shape) == (1, 2, 1, 4)
