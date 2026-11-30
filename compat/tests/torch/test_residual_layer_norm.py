import jittor as jt
import numpy as np
import pytest
import torch

from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("clipped", [False, True])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("device, dtype", [
    ("cpu", torch.float32),
    ("cuda", torch.float32),
    ("cuda", torch.float16),
    ("cuda", torch.bfloat16),
])
def test_layer_norm_preserves_the_residual(clipped, bias, device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(618)
    shape = (2, 65, 384)
    left, right = (torch.tensor(rng.normal(size=shape), device=device, dtype=dtype)
                   for _ in range(2))
    norm = torch.nn.LayerNorm(shape[-1], bias=bias).to(device=device, dtype=dtype).eval()

    def residual(a, b):
        value = a + b
        return value.clamp(-1.25, 0.875) if clipped else value

    def forward(a, b):
        value = residual(a, b)
        normalized = norm(value)
        if device == "cuda" and jt.flags.keep_graph == 2:
            assert value._producer_op() == "code"
        return normalized, value

    with torch.no_grad(), forbid_backend_fallbacks():
        original = residual(left, right)
        exact = original.float().cpu().numpy()
        expected = norm(original).float().cpu().numpy()
        with jt.flag_scope(auto_graph_replay=0):
            run = torch.compile(forward, mode="reduce-overhead")
            for _ in range(6):
                normalized, value = run(left, right)
                jt.sync([normalized, value])
            if device == "cuda":
                assert run.stats["graph"] > 0
            np.testing.assert_array_equal(value.float().cpu().numpy(), exact)
            np.testing.assert_allclose(normalized.float().cpu().numpy(), expected,
                                       atol=0.015 if dtype == torch.bfloat16 else 0.002,
                                       rtol=0.005)

        # A pre-existing view must continue sharing the original residual.
        with jt.flag_scope(keep_graph=2, auto_graph_replay=0):
            value = residual(left, right)
            view = value.view(-1, shape[-1])
            normalized = norm(value)
            value.add_(0.5)
            np.testing.assert_array_equal(view.float().cpu().numpy().reshape(shape),
                                          value.float().cpu().numpy())
            np.testing.assert_allclose(normalized.float().cpu().numpy(), expected,
                                       atol=0.015 if dtype == torch.bfloat16 else 0.002,
                                       rtol=0.005)


def test_residual_layer_norm_vectorizes_dense_affine_parameters():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rows, hidden = 1088, 1152
    rng = np.random.default_rng(619)
    x, y = (torch.tensor(rng.normal(size=(rows, hidden)), device="cuda", dtype=torch.float16)
            for _ in range(2))
    norm = torch.nn.LayerNorm(hidden).to(device="cuda", dtype=torch.float16).eval()

    def forward(left, right):
        value = left + right
        actual = norm(value)
        if jt.flags.keep_graph == 2:
            assert value._producer_op() == "code"
        return actual

    with torch.no_grad(), forbid_backend_fallbacks():
        norm.weight.copy_(torch.tensor(rng.uniform(0.5, 1.5, hidden), device="cuda"))
        # A dense bias view can have a different alignment from the weight.
        bias = torch.tensor(rng.uniform(-0.2, 0.2, hidden + 1),
                            device="cuda", dtype=torch.float16)
        norm.bias = torch.nn.Parameter(bias[1:])
        assert norm.bias._storage_offset() == 1
        expected = forward(x, y).float().cpu().numpy()
        with jt.flag_scope(auto_graph_replay=0):
            run = torch.compile(forward, mode="reduce-overhead")
            for _ in range(6):
                actual = run(x, y)
                jt.sync([actual])
            assert run.stats["graph"] > 0
            np.testing.assert_allclose(actual.float().cpu().numpy(), expected, atol=0.002, rtol=0.005)
