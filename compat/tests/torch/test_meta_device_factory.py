"""A ``device="meta"`` factory argument is observable on the result.

Transformers' meta-state-dict path asks for metadata-only tensors through the
factory argument as well as through ``with torch.device("meta")``. Jittor has
no meta backend, so the result is really allocated on the host and reports
``meta`` through the same mark the context uses; it must not silently claim a
CPU identity.
"""

import pytest
import torch


def test_factory_meta_argument_reports_meta():
    value = torch.empty((2, 3), device="meta")
    assert value.device.type == "meta"
    assert value.is_meta
    assert tuple(value.shape) == (2, 3)


def test_meta_factory_result_does_not_leak_into_later_factories():
    assert torch.zeros(4, device="meta").device.type == "meta"
    assert torch.zeros(4).device.type == "cpu"


def test_tensor_meta_context_is_factory_local():
    # Transformers' init_weights probes exactly this empty-data constructor.
    existing = torch.tensor([1], device="cpu")
    with torch.device("meta"):
        probe = torch.tensor([])
        value = torch.tensor([2.5])
        assert probe.is_meta and probe.device == torch.device("meta")
        assert value.is_meta
        assert tuple(probe.shape) == (0,)
        assert existing.device.type == "cpu"
        assert torch.tensor([], device="cpu").device.type == "cpu"
        with torch.device("cpu"):
            assert torch.tensor([]).device.type == "cpu"
        assert torch.tensor([]).device.type == "meta"
    assert probe.is_meta and value.is_meta
    assert torch.tensor([]).device.type == "cpu"
    assert torch.tensor([], device="meta").is_meta
    assert torch.tensor([1], device="meta").is_meta
    with pytest.raises(NotImplementedError, match="Cannot copy out of meta tensor; no data!"):
        value.to("cpu")
    assert value.is_meta
    assert value.to("meta").is_meta
    assert value.to(torch.float64).is_meta


def test_compat_review_regressions_signatures_int_mm_and_mm_out():
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Public input= keyword on F.gelu and F.layer_norm
    x = torch.ones((2, 8), dtype=torch.float32, device=dev)
    g_out = torch.nn.functional.gelu(input=x, approximate="tanh")
    ln_out = torch.nn.functional.layer_norm(input=x, normalized_shape=(8,))
    assert tuple(g_out.shape) == (2, 8) and tuple(ln_out.shape) == (2, 8)

    # 2. torch.mm(out=empty(0)) resizing & bypassing autocast
    a = torch.full((2, 4), 256.0, dtype=torch.float32, device=dev)
    b = torch.full((4, 3), 256.0, dtype=torch.float32, device=dev)
    out = torch.empty(0, dtype=torch.float32, device=dev)
    if dev == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            res = torch.mm(a, b, out=out)
    else:
        res = torch.mm(a, b, out=out)
    assert res is out
    assert tuple(out.shape) == (2, 3)
    assert torch.isfinite(out).all()
    assert float(out[0, 0].cpu().item()) == 262144.0

    # 3. uint8 torch._int_mm exact int32 contraction without FP64 dependency
    u_a = torch.full((16, 32), 200, dtype=torch.uint8, device=dev)
    u_b = torch.full((32, 16), 150, dtype=torch.uint8, device=dev)
    u_mm = torch._int_mm(u_a, u_b)
    assert u_mm.dtype == torch.int32
    assert int(u_mm[0, 0].cpu().item()) == 200 * 150 * 32

    # 4. copy_ invalid non_blocking raises TypeError rather than silently succeeding
    dst = torch.zeros((4,), dtype=torch.float32, device=dev)
    src = torch.ones((4,), dtype=torch.float32, device=dev)
    with pytest.raises(TypeError):
        dst.copy_(src, "invalid_non_blocking")
