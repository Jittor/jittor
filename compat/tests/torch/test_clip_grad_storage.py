"""Clipping must write through gradient aliases retained by the caller."""
import math
import os

import numpy as np
import pytest
import torch


@pytest.fixture
def device():
    return os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]


@pytest.mark.parametrize("order", [1., 2., math.inf, 3.5])
@pytest.mark.parametrize("precomputed", [False, True])
def test_norm_clipping_preserves_overlapping_imports(device, order, precomputed):
    # DLPack imports can overlap even with unrelated storage/version tokens.
    owner = torch.ones(12, device=device)
    grads = [torch.from_dlpack(owner[i:i + 8]) for i in (0, 4)]
    params = [torch.nn.Parameter(torch.zeros_like(grad)) for grad in grads]
    for param, grad in zip(params, grads):
        param.grad = grad
    ptrs = [owner.data_ptr(), owner.data_ptr() + 4 * owner.element_size()]
    assert [g.data_ptr() for g in grads] == ptrs
    old = [g + 1 for g in grads]
    expected = np.linalg.norm(np.ones(16), ord=order)
    limit = float(expected / 2)
    utils = torch.nn.utils
    if precomputed:
        total = utils.get_total_norm(grads, norm_type=order, foreach=False)
        utils.clip_grads_with_norm_(params, limit, total, foreach=False)
    else:
        total = utils.clip_grad_norm_(params, limit, norm_type=order, foreach=False)
    assert total.item() == pytest.approx(expected)
    assert all(p.grad is g for p, g in zip(params, grads))
    assert [p.grad.data_ptr() for p in params] == ptrs
    for saved in old:
        np.testing.assert_array_equal(saved.cpu().numpy(), np.full(8, 2.))
    reference = np.ones(12, dtype=np.float32)
    for start in (0, 4):
        reference[start:start + 8] *= limit / (expected + 1e-6)
    np.testing.assert_allclose(owner.cpu().numpy(), reference, rtol=1e-6)


@pytest.mark.parametrize("mode", ["norm", "precomputed", "value"])
def test_inference_gradient_rejected_before_any_write(device, mode):
    params = [torch.nn.Parameter(torch.zeros(1, device=device)) for _ in range(2)]
    params[0].grad = torch.tensor([3.], device=device)
    with torch.inference_mode():
        params[1].grad = torch.tensor([4.], device=device)
    grads = [p.grad for p in params]
    assert grads[1].is_inference() and not grads[0].is_inference()
    utils = torch.nn.utils
    total = utils.get_total_norm(grads)
    assert total.item() == 5.
    before = [g._version for g in grads]
    with pytest.raises(RuntimeError, match="Inplace update to inference tensor"):
        if mode == "precomputed":
            utils.clip_grads_with_norm_(params, 2., total)
        elif mode == "value":
            utils.clip_grad_value_(params, 2.)
        else:
            utils.clip_grad_norm_(params, 2.)
    assert [g.item() for g in grads] == [3., 4.]
    assert [g._version for g in grads] == before

    if mode == "norm":
        with torch.inference_mode():
            assert utils.clip_grad_norm_(params, 2.).item() == 5.
        np.testing.assert_allclose([g.item() for g in grads], [1.2, 1.6], rtol=1e-6)


def test_value_clipping_writes_to_an_external_gradient(device):
    owner = torch.tensor([2., -3., 0., 4.], device=device)
    grad = torch.from_dlpack(owner)
    param = torch.nn.Parameter(torch.zeros_like(grad))
    param.grad = grad
    old = grad + 1
    version = grad._version
    torch.nn.utils.clip_grad_value_((param,), 1., foreach=False)
    assert param.grad is grad and grad.data_ptr() == owner.data_ptr()
    assert grad._version > version
    np.testing.assert_array_equal(old.cpu().numpy(), [3., -2., 1., 5.])
    np.testing.assert_array_equal(owner.cpu().numpy(), [1., -1., 0., 1.])


def test_value_clipping_keeps_overlapping_reads(device):
    owner = torch.full((12,), 3., device=device)
    params = [torch.nn.Parameter(torch.zeros(8, device=device)) for _ in range(2)]
    for p, start in zip(params, (0, 4)):
        p.grad = torch.from_dlpack(owner[start:start + 8])
    pending = params[1].grad + 1
    torch.nn.utils.clip_grad_value_(params, 2., foreach=False)
    np.testing.assert_array_equal(pending.cpu().numpy(), np.full(8, 4.))
    np.testing.assert_array_equal(owner.cpu().numpy(), np.full(12, 2.))
