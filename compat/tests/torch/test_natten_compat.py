"""Jittor-backed natten compatibility stub (1D/2D/3D, dilation, causal, autograd, CUDA parity)."""

import numpy as np
import pytest
import torch
import jittor as jt

from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


def test_natten_na2d_parity_dilation_and_different_dv(device):
    import natten
    from natten.functional import _na_reference

    assert natten.__version__ == "0.21.0"
    torch.manual_seed(0)
    q = torch.randn(1, 12, 12, 2, 16, device=device)
    k = torch.randn(1, 12, 12, 2, 16, device=device)
    v = torch.randn(1, 12, 12, 2, 32, device=device)
    with torch.no_grad():
        actual, lse = natten.na2d(
            q, k, v,
            kernel_size=(5, 5),
            dilation=(2, 2),
            stride=1,
            return_lse=True,
        )
        expected, ref_lse = _na_reference(
            q, k, v, 2, (5, 5), (1, 1), (2, 2), (False, False), 16 ** -0.5, return_lse=True
        )
    assert actual.shape == (1, 12, 12, 2, 32)
    assert lse.shape == (1, 12, 12, 2)
    np.testing.assert_allclose(actual.cpu().numpy(), expected.cpu().numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(lse.cpu().numpy(), ref_lse.cpu().numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("height,width", [(10, 15), (11, 16)])
def test_cuda_dilated_attention_preserves_head_and_residue_order(height, width):
    import natten
    from natten.functional import _na_reference

    require_accelerator("cuda")
    rng = np.random.default_rng(932)
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        q, k, v = [
            torch.tensor(rng.standard_normal((2, height, width, 3, channels)).astype("float32"),
                         device="cuda")
            for channels in (64, 64, 256)
        ]
        result = natten.na2d(q, k, v, kernel_size=(3, 3), dilation=(2, 3), return_lse=True)
        expected = _na_reference(q, k, v, 2, (3, 3), (1, 1), (2, 3), (False, False),
                                 64 ** -0.5, return_lse=True)
        for actual, reference in zip(result, expected):
            np.testing.assert_allclose(actual.cpu().numpy(), reference.cpu().numpy(),
                                       rtol=1e-4, atol=1e-5)


def test_natten_na1d_na3d_causal_and_modules(device):
    import natten
    from natten.functional import _na_reference

    torch.manual_seed(1)
    q1 = torch.randn(1, 10, 2, 8, device=device)
    k1 = torch.randn(1, 10, 2, 8, device=device)
    v1 = torch.randn(1, 10, 2, 12, device=device)
    with torch.no_grad():
        o1 = natten.na1d(q1, k1, v1, kernel_size=3, is_causal=True)
        r1 = _na_reference(q1, k1, v1, 1, (3,), (1,), (1,), (True,), 8 ** -0.5)
    np.testing.assert_allclose(o1.cpu().numpy(), r1.cpu().numpy(), rtol=1e-4, atol=1e-4)

    q3 = torch.randn(1, 4, 4, 4, 2, 8, device=device)
    k3 = torch.randn(1, 4, 4, 4, 2, 8, device=device)
    v3 = torch.randn(1, 4, 4, 4, 2, 8, device=device)
    with torch.no_grad():
        o3 = natten.na3d(q3, k3, v3, kernel_size=3)
        r3 = _na_reference(q3, k3, v3, 3, (3, 3, 3), (1, 1, 1), (1, 1, 1), (False, False, False), 8 ** -0.5)
    np.testing.assert_allclose(o3.cpu().numpy(), r3.cpu().numpy(), rtol=1e-4, atol=1e-4)

    mod = natten.NeighborhoodAttention2D(embed_dim=16, num_heads=2, kernel_size=3).to(device)
    x = torch.randn(1, 6, 6, 16, device=device)
    y = mod(x)
    assert y.shape == x.shape


def test_natten_na2d_autograd(device):
    import natten

    torch.manual_seed(2)
    q = torch.randn(1, 6, 6, 2, 8, device=device, requires_grad=True)
    k = torch.randn(1, 6, 6, 2, 8, device=device, requires_grad=True)
    v = torch.randn(1, 6, 6, 2, 12, device=device, requires_grad=True)
    out = natten.na2d(q, k, v, kernel_size=3, dilation=2)
    out.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert np.isfinite(q.grad.cpu().numpy()).all()
    assert np.isfinite(k.grad.cpu().numpy()).all()
    assert np.isfinite(v.grad.cpu().numpy()).all()


def _numpy(x):
    return x.detach().cpu().numpy()


def _dense(inputs, kernels, strides, dilations, causal):
    """Independent dense mask and analytic VJP of sum(out) + 0.25 sum(lse)."""
    spatial = inputs[0].shape[1:-2]
    count = int(np.prod(spatial))
    coords = np.indices(spatial).reshape(len(spatial), count)
    mask = np.ones((count, count), dtype=bool)
    for x, length, width, step, gap, past in zip(coords, spatial, kernels, strides, dilations, causal):
        for i, center in enumerate(x):
            group = np.arange(center % gap, length, gap)
            anchor = (center // gap // step) * step + (step - 1 if past else step // 2)
            left = np.clip(anchor - (width - 1 if past else width // 2), 0, len(group) - width)
            mask[i] &= np.isin(x, group[left:left + width])
            if past:
                mask[i] &= x <= center
    q, k, v, *extra = [a.astype(np.float64).reshape(a.shape[0], -1, *a.shape[-2:]).transpose(0, 2, 1, 3)
                       for a in inputs]
    if extra:
        k = np.concatenate([k, extra[0]], axis=2)
        v = np.concatenate([v, extra[1]], axis=2)
        mask = np.pad(mask, ((0, 0), (0, extra[0].shape[2])), constant_values=True)
    scale = q.shape[-1] ** -0.5
    logits = np.where(mask, q @ k.swapaxes(-1, -2) * scale, -np.inf)
    lse = np.logaddexp.reduce(logits, axis=-1)
    probs = np.exp(logits - lse[..., None])
    out = probs @ v
    g = probs * (v.sum(-1)[:, :, None, :] - out.sum(-1)[..., None] + .25)
    dq = g @ k * scale
    dk = g.swapaxes(-1, -2) @ q * scale
    dv = probs.swapaxes(-1, -2) @ np.ones_like(out)
    grads = [dq, dk[:, :, :count], dv[:, :, :count], dk[:, :, count:], dv[:, :, count:]]
    return (out.transpose(0, 2, 1, 3).reshape(inputs[2].shape),
            lse.transpose(0, 2, 1).reshape(inputs[0].shape[:-1]),
            [g.transpose(0, 2, 1, 3).reshape(a.shape) for g, a in zip(grads, inputs)])


@pytest.mark.parametrize("dq,dv,dtype,tol", [
    (33, 7, torch.float16, .002), (64, 9, torch.bfloat16, .015),
    (127, 257, torch.float32, 2e-5), (128, 17, torch.float64, 1e-11),
    (256, 32, torch.float32, 2e-5), (257, 259, torch.float32, 2e-5),
])
def test_dense_oracle(device, dq, dv, dtype, tol, monkeypatch):
    import natten
    from natten import functional

    rng = np.random.default_rng(3)
    tensors = [torch.tensor(rng.normal(size=(1, 2, 11, d)), dtype=dtype, device=device).transpose(1, 2)
               for d in (dq, dq, dv)]
    assert not tensors[0].is_contiguous()
    if device == "cuda":
        def unexpected(*args, **kwargs):
            pytest.fail("CUDA inference missed fused kernel")
        monkeypatch.setattr(functional, "_na_reference", unexpected)
    with torch.no_grad():
        out, lse = natten.na1d(*tensors, 4, 3, 2, return_lse=True)
    expected, logs, _ = _dense([_numpy(x) for x in tensors], (4,), (3,), (2,), (False,))
    assert out.dtype == dtype and out.device.type == device
    np.testing.assert_allclose(_numpy(out), expected, atol=tol, rtol=tol)
    np.testing.assert_allclose(_numpy(lse), logs, atol=tol, rtol=tol)


@pytest.mark.parametrize("shape", [(5,), (3, 5), (2, 3, 3)])
def test_chunked_five_gradients(device, shape, monkeypatch):
    import natten
    from natten import functional

    n = len(shape)
    dims = (2,) * n
    causal = (True,) + (False,) * (n - 1)
    rng = np.random.default_rng(11)
    arrays = [rng.normal(size=(1, *s, 2, d)).astype("float32") for s, d in
              [(shape, 3), (shape, 3), (shape, 4), ((3,), 3), ((3,), 4)]]
    args = [torch.tensor(a, device=device, requires_grad=True) for a in arrays]
    # Force more than one checkpoint, including a short final chunk.
    monkeypatch.setattr(functional, "_GATHER_BYTES", 4 * 2 * (7 * 2**n + 3) * 4)
    out, lse = getattr(natten, f"na{n}d")(*args[:3], dims, None, None, causal, None, *args[3:], {},
                                          return_lse=True)
    expected, logs, grads = _dense(arrays, dims, (1,) * n, (1,) * n, causal)
    (out.sum() + lse.sum() * .25).backward()
    for actual, target in zip([out, lse] + [x.grad for x in args], [expected, logs] + grads):
        np.testing.assert_allclose(_numpy(actual), target, atol=2e-5, rtol=2e-5)


def test_nonfinite_and_precision(device):
    import natten

    q = torch.ones(1, 2, 1, 1, device=device)
    for x, expected in [(-1e31, 1.), (-np.inf, 0.), (np.nan, np.nan)]:
        out, lse = natten.na1d(q, q*x, q, 2, is_causal=True, return_lse=True)
        np.testing.assert_allclose(_numpy(out), expected)
        np.testing.assert_allclose(_numpy(lse), x)
    v = torch.tensor(np.full((1, 2, 1, 1), 1 + 2**-30), dtype=torch.float64, device=device)
    for func, args in [(natten.na1d, (2,)), (natten.attention, ())]:
        out, lse = func(v, v, v, *args, return_lse=True)
        assert lse.dtype == torch.float64
        np.testing.assert_allclose(_numpy(out), 1 + 2**-30, rtol=1e-13)
        np.testing.assert_allclose(_numpy(lse), (1 + 2**-30)**2 + np.log(2), rtol=1e-13)


def test_attention_positions_and_rectangular_mask(device):
    import natten

    q = torch.ones(1, 2, 1, 1, device=device)
    v = torch.tensor([1., 3.], device=device).reshape(q.shape)
    np.testing.assert_allclose(_numpy(natten.attention(q, q, v, .5)), 2)
    for length in (1, 3):
        query = torch.ones(1, length, 1, 1, device=device)
        out, lse = natten.attention(query, q, v, .5, is_causal=True, return_lse=True)
        assert out.shape == query.shape
        np.testing.assert_allclose(_numpy(out).flatten(), [1, 2, 2][:length])
        np.testing.assert_allclose(_numpy(lse).flatten(), .5 + np.log([1, 2, 2][:length]))
    result = natten.na1d(q, q, v, 2, None, None, False, .5, None, None, {})
    assert result.shape == v.shape
    empty = torch.empty((0, 2, 1, 1), device=device)
    out, lse = natten.na1d(empty, empty, empty, 2, return_lse=True)
    assert out.shape == empty.shape and lse.shape == empty.shape[:-1]


def test_naf_dispatch_and_unit_windows(device):
    import natten

    with torch.no_grad():
        q = torch.randn(1, 18, 18, 4, 8, device=device)
        v = torch.randn(1, 18, 18, 4, 16, device=device)
        out = natten.na2d(q, q, v, kernel_size=(9, 9), dilation=(2, 2),
                          stride=1, backend="cutlass-fna")
        expected = natten.na2d(q, q, v, kernel_size=9, dilation=2, stride=None)
        np.testing.assert_array_equal(_numpy(out), _numpy(expected))
        unit = natten.na2d(q, q, v, kernel_size=1, stride=None, is_causal=True)
        np.testing.assert_array_equal(_numpy(unit), _numpy(v))
        mod = natten.NeighborhoodAttention2D(8, 2, (1, 3), stride=None).to(device)
        assert mod(q[..., 0, :]).shape == q.shape[:3] + (8,)


def test_invalid_arguments(device):
    import natten

    q = torch.ones(1, 4, 2, 3, device=device)
    for key, value in [(q, None), (None, q), (q, q[:, :2]), (q.double(), q),
                       (q[:, :, :1], q[:, :, :1]), (q[..., :2], q), (q, q[..., :2]),
                       (q[0], q[0]), (q.expand(2, 4, 2, 3), q.expand(2, 4, 2, 3))]:
        with pytest.raises(ValueError):
            natten.na1d(q, q, q, 2, additional_keys=key, additional_values=value)
    with pytest.raises(ValueError, match="dtype"):
        natten.na1d(q, q.double(), q, 2)
    if device == "cuda":
        with pytest.raises(ValueError, match="device"):
            natten.na1d(q, q.cpu(), q, 2)
        with pytest.raises(ValueError, match="device"):
            natten.na1d(q, q, q, 2, additional_keys=q.cpu(), additional_values=q)
    for args in [(0,), (2.5,), (2, 1.5), (2, None, 1.5)]:
        with pytest.raises(ValueError):
            natten.na1d(q, q, q, *args)
    for opts in ({"backend": "unknown"}, {"q_tile_shape": 3}, {"attention_kwargs": {"foo": 1}}):
        with pytest.raises(NotImplementedError):
            natten.na1d(q, q, q, 2, **opts)
    mod = natten.NeighborhoodAttention1D(6, 2, 2, stride=None, dilation=None)
    assert (mod.na_dim, mod.expected_input_tensor_rank) == (1, 3)
    with pytest.raises(ValueError, match="rank"):
        mod(q)
    with pytest.raises(ValueError, match="embedding"):
        mod(q[:, :, 0])


def test_cuda_grid_stride_and_graph_replay():
    import natten

    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        # Cross both the capped launch size and the old 32-bit thread boundary.
        n = (1 << 27) + 8
        x = torch.ones((1, n, 1, 1), device="cuda")
        out, lse = natten.na1d(x, x, x, 2, return_lse=True)
        np.testing.assert_allclose(_numpy(out[:, -8:]), 1.)
        np.testing.assert_allclose(_numpy(lse[:, -8:]), 1 + np.log(2))
        for scale in (.25, .75):
            step = jt.capture_step(lambda t: natten.na1d(t, t, t, 2, scale=scale, return_lse=True))
            try:
                for i in range(1, 8):
                    value, logs = step(torch.full((1, 4, 1, 1), float(i), device="cuda"))
                    np.testing.assert_allclose(_numpy(value), i)
                    np.testing.assert_allclose(_numpy(logs), i*i*scale + np.log(2), rtol=2e-6)
                assert step.stats["graph"] >= 2, step._graph_refused
            finally:
                step.invalidate()


def test_cuda_chunked_training_peak():
    import natten

    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        shape = (1, 8, 32, 32, 2, 32)
        args = [torch.ones(s, device="cuda", requires_grad=True)
                for s in [shape] * 3 + [(1, 3, 2, 32)] * 2]
        jt.sync_all(True)
        device = jt.core.current_device()
        baseline = jt.core.device_memory_used(device)
        jt.core.reset_device_memory_peak(device)
        out, lse = natten.na3d(*args[:3], 5, additional_keys=args[3],
                               additional_values=args[4], return_lse=True)
        (out.sum() + lse.sum()).backward()
        jt.sync_all(True)
        peak = jt.core.device_memory_peak(device) - baseline
        # A full pair of expanded K/V tensors alone would take 500 MiB.
        assert 0 < peak < 2 * np.prod(shape) * 5**3 * 4, peak
        assert all(x.grad is not None for x in args)
