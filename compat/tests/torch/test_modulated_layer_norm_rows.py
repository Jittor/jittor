"""Modulated LayerNorm keeps the low-precision rounding and wide statistics."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("device,amplitude", [("cpu", 4.0), ("cuda", 4.0), ("cuda", 1e20)])
def test_modulation_after_layer_norm_with_many_rows(device, amplitude):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    width = 1176
    signs = np.tile(np.array([-1, 1], dtype=np.float32), width // 2)
    values = np.broadcast_to(signs * amplitude, (2, 257, width)).copy()
    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor(values, dtype=torch.bfloat16, device=device)
        scale = torch.full((2, 1, width), 0.5, dtype=x.dtype, device=device)
        shift = torch.full((2, 1, width), 0.25, dtype=x.dtype, device=device)
        y = F.layer_norm(x, (width,), eps=1e-5) * (1 + scale) + shift
        assert y.device.type == device
        assert y.dtype == x.dtype
        if device == "cuda":
            assert y._producer_name() == "code"
        expected = np.broadcast_to(signs * 1.5 + 0.25, values.shape)
        np.testing.assert_array_equal(y.float().cpu().numpy(), expected)


@pytest.mark.parametrize("dtype,width", [(torch.bfloat16, 768), (torch.float16, 123)])
def test_modulated_layer_norm_fuses_widening_and_narrowing(dtype, width):
    import jittor as jt

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(34)
    shape = (2, 13, width)
    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor(rng.normal(size=shape), dtype=dtype, device="cuda")
        packed = torch.tensor(rng.normal(size=(2, 13, 4, width)),
                              dtype=torch.float32, device="cuda")
        x.sync()
        packed.sync()
        scale, shift = packed[:, :, 1, :], packed[:, :, 3, :]

        def modulate(x, scale, shift):
            return (F.layer_norm(x.float(), (width,)) * (1 + scale) + shift).type_as(x)

        run = torch.compile(modulate, mode="reduce-overhead")
        for _ in range(5):
            out = run(x, scale, shift)
            out.sync()
        with jt.profile(device=True, memory=False) as profile:
            out = run(x, scale, shift)
            out.sync()
        assert run.stats["graph"] > 0
        assert out.dtype == dtype and out.location() == "device"
        kernels = [row["name"] for row in profile.result.kernel_records]
        assert sum("mln_" in name for name in kernels) == 1
        assert all("jittor_nvrtc_kernel" not in name for name in kernels)
        x_np = x.float().cpu().numpy()
        scale_np, shift_np = (v.cpu().numpy() for v in (scale, shift))
        ref = (x_np - x_np.mean(-1, keepdims=True)) / np.sqrt(x_np.var(-1, keepdims=True) + 1e-5)
        ref = torch.tensor(ref * (1 + scale_np) + shift_np, dtype=dtype).float().numpy()
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, atol=1e-3, rtol=1e-3)


def test_modulated_layer_norm_cast_preserves_mutation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.ones((2, 5, 128), dtype=torch.bfloat16, device="cuda")
        scale = torch.ones(128, dtype=torch.float32, device="cuda")
        shift = torch.ones_like(scale)
        wide = F.layer_norm(x.float(), (128,)) * (1 + scale) + shift
        wide.add_(2)
        np.testing.assert_array_equal(wide.type_as(x).float().cpu().numpy(),
                                      np.full((2, 5, 128), 3, dtype=np.float32))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_float_layer_norm_respects_narrow_modulation_rounding(device):
    from jittor._runtime.dispatch import override_kernel

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor([[1, -1] * 64] * 7, dtype=torch.bfloat16, device=device)
        scale = torch.full((128,), 1 / 256, dtype=x.dtype, device=device)
        shift = torch.full((128,), 1 / 256, dtype=x.dtype, device=device)
        with override_kernel("nn.layer_norm.modulated.mixed", "cuda", None):
            expected = (F.layer_norm(x.float(), (128,)) * (1 + scale) + shift).type_as(x)
        actual = (F.layer_norm(x.float(), (128,)) * (1 + scale) + shift).type_as(x)
        if device == "cuda":
            assert actual._producer_name() == "code"
        assert actual.device.type == device and actual.dtype == x.dtype
        np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())


@pytest.mark.parametrize("width", [123, 768])
def test_modulated_layer_norm_reads_broadcast_add_slices(width):
    import jittor as jt

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(72)
    with torch.no_grad(), forbid_backend_fallbacks():
        def tensor(shape):
            return torch.tensor(rng.normal(size=shape), dtype=torch.bfloat16, device="cuda")

        x = tensor((2, 19, width))
        offsets = tensor((2, 1, 3, width))
        modulation = tensor((2, 19, 3, width))
        jt.sync_all(True)

        def apply(terms):
            scale, shift, gate = terms.unbind(2)
            norm = (F.layer_norm(x.float(), (width,)) * (1 + scale) + shift).type_as(x)
            return (norm * gate).type_as(x)

        def forward():
            return apply(offsets + modulation.float())

        terms = offsets + modulation.float()
        terms.sync()
        reference = apply(terms)
        reference.sync()
        actual = forward()
        actual.sync()
        with jt.profile(device=True, memory=False) as trace:
            actual = forward()
            actual.sync()
        kernels = [row["name"] for row in trace.result.kernel_records]
        assert actual.location() == "device"
        assert sum("mln_" in name for name in kernels) == 1
        assert all(row["out_bytes"] < terms.nbytes for row in trace.result.op_records)
        np.testing.assert_array_equal(actual.float().cpu().numpy(), reference.float().cpu().numpy())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pending_modulation_views_survive_auto_flush(device):
    import jittor as jt

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    shape = (1, 16, 4, 128)
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) % 5
    offsets = np.arange(4, dtype=np.float32).reshape(1, 1, 4, 1)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(
        auto_flush_ops=0, auto_flush_bytes=0, async_execution=0
    ):
        source = torch.tensor(values, dtype=torch.bfloat16, device=device)
        table = torch.tensor(offsets, device=device)
        x = torch.ones((1, 16, 128), dtype=source.dtype, device=device)
        jt.sync([source, table, x], True, False)
        jt.flags.auto_flush_ops = 1
        combined = source.float() + table
        gates = [part.squeeze(2) for part in combined.chunk(4, dim=2)]
        results = [(x * gate).type_as(x) for gate in gates]
        assert not combined.is_finished
        jt.sync(results, True, False)
        if device == "cuda":
            assert not combined.is_finished
        for i, result in enumerate(results):
            assert result.device.type == device
            np.testing.assert_array_equal(result.float().cpu().numpy(), (values + offsets)[:, :, i])
        # Other consumers can still request the full value.
        np.testing.assert_array_equal(combined.cpu().numpy(), values + offsets)


def test_modulated_layer_norm_fuses_residual_and_gated_residual():
    import jittor as jt

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    rng = np.random.default_rng(109)
    width = 256
    shape = (2, 17, width)

    with torch.no_grad(), forbid_backend_fallbacks():
        def make_t(s, dtype=torch.bfloat16):
            t = torch.tensor(rng.normal(scale=0.5, size=s), dtype=dtype, device="cuda")
            t.sync()
            return t

        a = make_t(shape)
        b1 = make_t(shape)
        b2 = make_t(shape)
        g1 = make_t((2, 1, width))
        g2 = make_t((2, 1, width))
        scale = make_t((2, 1, width))
        shift = make_t((2, 1, width))

        # 1. Single gated residual: h = a + g1 * b1; y = LN(h) * (1 + scale) + shift
        h_ref = a + g1 * b1
        h_ref.sync()
        y_ref = F.layer_norm(h_ref, (width,), eps=1e-6) * (1 + scale) + shift
        y_ref.sync()

        h = a + g1 * b1
        y = F.layer_norm(h, (width,), eps=1e-6) * (1 + scale) + shift
        assert y._producer_name() == "code"
        assert h._producer_name() == "code"
        jt.sync([y, h], True, False)
        np.testing.assert_array_equal(h.float().cpu().numpy(), h_ref.float().cpu().numpy())
        np.testing.assert_array_equal(y.float().cpu().numpy(), y_ref.float().cpu().numpy())

        # 2. Dual gated residual: h = (a + g1 * b1) + g2 * b2; y = LN(h) * (1 + scale) + shift
        hd_ref = (a + g1 * b1) + g2 * b2
        hd_ref.sync()
        yd_ref = F.layer_norm(hd_ref, (width,), eps=1e-6) * (1 + scale) + shift
        yd_ref.sync()

        hd = (a + g1 * b1) + g2 * b2
        yd = F.layer_norm(hd, (width,), eps=1e-6) * (1 + scale) + shift
        assert yd._producer_name() == "code"
        assert hd._producer_name() == "code"
        jt.sync([yd, hd], True, False)
        np.testing.assert_array_equal(hd.float().cpu().numpy(), hd_ref.float().cpu().numpy())
        np.testing.assert_array_equal(yd.float().cpu().numpy(), yd_ref.float().cpu().numpy())

        # 3. Plain residual: h = a + b1; y = LN(h) * (1 + scale) + shift
        hp_ref = a + b1
        hp_ref.sync()
        yp_ref = F.layer_norm(hp_ref, (width,), eps=1e-6) * (1 + scale) + shift
        yp_ref.sync()

        hp = a + b1
        yp = F.layer_norm(hp, (width,), eps=1e-6) * (1 + scale) + shift
        assert yp._producer_name() == "code"
        assert hp._producer_name() == "code"
        jt.sync([yp, hp], True, False)
        np.testing.assert_array_equal(hp.float().cpu().numpy(), hp_ref.float().cpu().numpy())
        np.testing.assert_array_equal(yp.float().cpu().numpy(), yp_ref.float().cpu().numpy())

        # 4. Wan mixed FP32 gated residual:
        #    h = (a.float() + b1.float() * g_fp32).type_as(a)
        #    y = (LN(h.float()) * (1 + s_fp32) + sh_fp32).type_as(h)
        packed = make_t((2, 1, 3, width), dtype=torch.float32)
        s_f, sh_f, g_f = packed[:, :, 0, :], packed[:, :, 1, :], packed[:, :, 2, :]
        hw_ref = (a.float() + b1.float() * g_f).type_as(a)
        hw_ref.sync()
        yw_ref = (F.layer_norm(hw_ref.float(), (width,), eps=1e-6) * (1 + s_f) + sh_f).type_as(hw_ref)
        yw_ref.sync()

        hw = (a.float() + b1.float() * g_f).type_as(a)
        yw = (F.layer_norm(hw.float(), (width,), eps=1e-6) * (1 + s_f) + sh_f).type_as(hw)
        assert yw._producer_name() == "code"
        assert hw._producer_name() == "code"
        jt.sync([yw, hw], True, False)
        np.testing.assert_array_equal(hw.float().cpu().numpy(), hw_ref.float().cpu().numpy())
        np.testing.assert_array_equal(yw.float().cpu().numpy(), yw_ref.float().cpu().numpy())

        # 5. Extra live reader on pending residual must preserve original graph.
        hx = a + g1 * b1
        other_reader = hx * 2.0
        yx = F.layer_norm(hx, (width,), eps=1e-6) * (1 + scale) + shift
        assert hx._producer_name() == "binary"
        jt.sync([yx, other_reader, hx], True, False)
        np.testing.assert_array_equal(hx.float().cpu().numpy(), h_ref.float().cpu().numpy())
        np.testing.assert_array_equal(yx.float().cpu().numpy(), y_ref.float().cpu().numpy())
