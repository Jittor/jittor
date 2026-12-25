"""Regression for a CUDA FP16 AdamW step followed by zero gradients."""

import numpy as np
import pytest


@pytest.mark.cuda
def test_adamw_half_keeps_scaled_quotient_and_momentum():
    import torch
    from jittor.optim.algorithms.adam import adam_update

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def half(values):
        return torch.tensor(values, dtype=torch.float16, device="cuda")

    param = half([0., 0.])
    mean = half([0., 0.])
    variance = half([0., 0.])
    # Six initial zero-gradient updates leave both moments at zero.
    # The weighted numerator is below half's subnormal range, but the
    # quotient is representable. Compare with the CUDA addcdiv result.
    with torch.no_grad():
        for step, expected in ((7, [-3, -32]), (8, [-6, -59])):
            grad = half([1e-4, 1e-3] if step == 7 else [0., 0.])
            param = adam_update(
                param, grad, variance, mean, lr=1e-6, eps=1e-4,
                weight_decay=0., betas=(0.9, 0.999), step=step,
                decoupled_weight_decay=True, torch_math=True)
            assert param.is_cuda and param.dtype == torch.float16
            np.testing.assert_array_equal(
                param.cpu().numpy(), np.asarray(expected, np.float16) * np.float16(2.**-24))


@pytest.mark.cuda
@pytest.mark.parametrize("fused", [False, True])
def test_coupled_adam_half_keeps_scaled_quotient_bit_exact(fused):
    from unittest.mock import patch
    import torch
    from jittor.optim.algorithms import adam
    from jittor._runtime import dispatch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def half(values):
        return torch.tensor(values, dtype=torch.float16, device="cuda")

    p = torch.nn.Parameter(half([0., 0.]))
    opt = torch.optim.Adam(
        [p], lr=1e-6, eps=1e-4, weight_decay=1e-2, betas=(0.9, 0.999),
        fused=fused, foreach=False,
    )
    with patch.object(adam, "_cuda_adam_updates", wraps=adam._cuda_adam_updates) as provider:
        with dispatch.override_kernel("optim.adam_fused", "cuda", provider,
                                      supports=adam._supports_cuda_adam):
            for step in range(1, 9):
                p.grad = half([1e-4, 1e-3] if step == 7 else [0., 0.])
                opt.step()
                if step == 7:
                    np.testing.assert_array_equal(
                        p.detach().cpu().numpy(),
                        np.asarray([-3, -32], np.float16) * np.float16(2.**-24),
                    )
                elif step == 8:
                    np.testing.assert_array_equal(
                        p.detach().cpu().numpy(),
                        np.asarray([-6, -59], np.float16) * np.float16(2.**-24),
                    )
        if fused:
            assert provider.call_count == 8
        else:
            assert provider.call_count == 0
