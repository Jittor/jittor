"""Loss contracts and numerical references from PyTorch 2.11 (#19419–#19422)."""

import inspect

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


def _check(value, expected, device, tol=2e-6):
    assert value.device.type == device
    assert tuple(value.shape) == np.shape(expected)
    np.testing.assert_allclose(value.detach().cpu().numpy(), expected, rtol=tol, atol=tol)


def _log_probs(device, steps=8, batch=2):
    logits = [((t + 1) * 0.37 + n * 0.53 + c * 0.71) % 3.0 - 1.0
              for t in range(steps) for n in range(batch) for c in range(4)]
    return torch.tensor(logits, device=device).reshape(steps, batch, 4).log_softmax(-1)


@pytest.fixture(params=["module", "functional"])
def ctc(request):
    if request.param == "functional":
        return F.ctc_loss

    def loss(*args, **kwargs):
        return nn.CTCLoss(**kwargs)(*args)

    return loss


def test_ctc_module():
    assert nn.modules.loss.CTCLoss is nn.CTCLoss
    criterion = nn.CTCLoss(1, "none", True)
    assert (criterion.blank, criterion.reduction, criterion.zero_infinity) == (1, "none", True)
    assert not criterion.state_dict()


def test_ctc_reductions_and_layouts(device, ctc):
    lp = _log_probs(device)
    y = torch.tensor([[1, 2, 0], [3, 1, 2]], device=device)
    args = (y, torch.tensor([8, 8]), torch.tensor([2, 3]))
    _check(ctc(lp, *args, reduction="none"), [6.6540489, 6.8662157], device)
    _check(ctc(lp, *args, reduction="sum"), 13.520265, device)
    _check(ctc(lp, *args), 2.8078814, device)
    _check(ctc(lp, y, [8, 8], [2, 3], zero_infinity=True), 2.8078814, device)
    flat = torch.tensor([1, 2, 3, 1, 2], device=device)
    _check(ctc(lp, flat, [8, 8], [2, 3]), 2.8078814, device)
    lp2 = _log_probs(device, 6, 1).squeeze(1)
    _check(ctc(lp2, flat[:3], [6], [3]), 1.9394776, device)
    _check(ctc(lp2, flat[:3], [6], [3], reduction="none"), 5.8184328, device)
    empty = torch.tensor([], dtype=torch.long, device=device)
    _check(ctc(lp2, empty, [4], [0], blank=1), -lp2[:4, 1].sum().item(), device)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ctc_leaf_backward(device, ctc, dtype):
    logits = [[0.3, -0.2, 1.1], [-0.5, 0.8, 0.1], [0.9, -1.3, 0.2], [0.7, 0.4, -0.9]]
    lp = torch.tensor(np.array(logits), dtype=dtype, device=device).reshape(4, 1, 3)
    lp = lp.log_softmax(-1).detach().requires_grad_()
    y = torch.tensor([[1, 2]], device=device)
    loss = ctc(lp, y, [4], [2], reduction="none")
    assert loss.dtype == dtype
    tol = 2e-6 if dtype == torch.float32 else 1e-10
    _check(loss, [2.390808816569993], device, tol)
    loss.sum().backward()
    _check(lp.grad.reshape(4, 3), [
        [-0.165830206126, -0.414936848264, 0.580767054390],
        [0.082784694925, -0.115337165035, 0.032552470110],
        [0.282167028595, 0.047245768769, -0.329412797364],
        [-0.171773625541, 0.381331446112, -0.209557820571],
    ], device, tol)


@pytest.mark.parametrize("zero_infinity", [False, True])
def test_ctc_infeasible(device, ctc, zero_infinity):
    lp = _log_probs(device, 2, 1).detach().requires_grad_()
    target = torch.tensor([[1, 2, 3]], device=device)
    loss = ctc(lp, target, [2], [3], reduction="none", zero_infinity=zero_infinity)
    _check(loss, [0 if zero_infinity else np.inf], device)
    loss.sum().backward()
    _check(lp.grad, np.full((2, 1, 4), 0 if zero_infinity else np.nan), device)


def test_ctc_mixed_batch_mean_backward(device, ctc):
    # The first sample is all blank. The second must take the path 1-0-1.
    # The third cannot separate its two identical labels within two frames.
    lp = torch.zeros((3, 3, 3), dtype=torch.float64, device=device).log_softmax(-1)
    lp = lp.detach().requires_grad_()
    y = torch.tensor([[1, 1], [1, 1], [1, 1]], device=device)
    loss = ctc(lp, y, [2, 3, 2], [0, 2, 2], zero_infinity=True)
    assert loss.dtype == torch.float64
    _check(loss, (2 + 3 / 2) * np.log(3) / 3, device, 1e-10)
    loss.backward()
    expected = np.zeros((3, 3, 3))
    expected[:2, 0] = np.array([-2, 1, 1]) / 9
    expected[:, 1] = np.array([[1, -2, 1], [-2, 1, 1], [1, -2, 1]]) / 18
    _check(lp.grad, expected, device, 1e-10)


def test_ctc_validation(device, ctc):
    lp = _log_probs(device)
    y = torch.tensor([[1, 2, 0], [3, 1, 2]], device=device)
    il, tl = [8, 8], [2, 3]
    for reduction in ("foo", None):
        with pytest.raises(ValueError):
            ctc(lp, y, il, tl, reduction=reduction)
    for inputs, targets in (([-1, 8], tl), (il, [-1, 3]), ([9, 8], tl), (il, [4, 3]),
                            ([8], tl), (il, [2, 3, 2]), ([8, 8, 8], tl), (il, [2])):
        with pytest.raises(RuntimeError):
            ctc(lp, y, torch.tensor(inputs), torch.tensor(targets), reduction="none")
    for bad_y in (y[:1], y.reshape(-1), y[0]):
        with pytest.raises(RuntimeError):
            ctc(lp, bad_y, il, tl)
    for blank in (-1, 4):
        with pytest.raises(RuntimeError):
            ctc(lp, y, il, tl, blank=blank)
    with pytest.raises(RuntimeError):
        ctc(lp, y, torch.tensor([8., 8.]), torch.tensor(tl))
    with pytest.raises(TypeError):
        ctc(lp, y, torch.tensor(il), tl)
    with pytest.raises(NotImplementedError):
        ctc(lp.half(), y, il, tl)


def test_functional_signatures():
    for fn, names in (
        (F.binary_cross_entropy_with_logits, "weight size_average reduce reduction pos_weight"),
        (F.nll_loss, "weight size_average ignore_index reduce reduction"),
        (F.huber_loss, "reduction delta weight"),
        (F.mse_loss, "size_average reduce reduction weight"),
        (F.l1_loss, "size_average reduce reduction weight"),
        (F.kl_div, "size_average reduce reduction log_target"),
    ):
        assert list(inspect.signature(fn).parameters) == ["input", "target", *names.split()]


def test_bce_and_nll_legacy(device):
    x = torch.tensor([[0.8, -0.4, 1.3], [-1.1, 0.2, 0.6]], device=device)
    y = torch.tensor([[1., 0., 1.], [0., 1., 0.]], device=device)
    bce = F.binary_cross_entropy_with_logits
    values = np.logaddexp(0, np.array([[-0.8, -0.4, -1.3], [-1.1, -0.2, 0.6]]))
    _check(bce(x, y, None, False), values.sum(), device)
    _check(bce(x, y, None, None, False), values, device)
    _check(bce(x, y, reduce=False), values, device)
    _check(bce(input=x, target=y, size_average=None), values.mean(), device)
    _check(bce(x, y, size_average=False, reduction="none"), values.sum(), device)
    _check(bce(x, y, size_average=True, reduction="sum"), values.mean(), device)
    pw = torch.tensor([2., 3., 4.], device=device)
    _check(bce(x, y, None, None, None, "none", pw), values * [[2, 1, 4], [1, 3, 1]], device)
    with pytest.raises(TypeError):
        F.cross_entropy(x, torch.tensor([0, 2], device=device), ignore_index=None)

    x = torch.tensor([[-0.5, -1.2, -0.3], [-2., -0.4, -0.1], [-0.7, -0.9, -1.1]], device=device)
    t = torch.tensor([1, 0, 2], device=device)
    _check(F.nll_loss(input=x, target=t, size_average=False), 4.3, device)
    _check(F.nll_loss(x, t, None, False), 4.3, device)
    _check(F.nll_loss(x, t, None, None, 1), 1.55, device)
    _check(F.nll_loss(x, t, None, None, -100, False), [1.2, 2., 1.1], device)
    _check(F.nll_loss(x, t, reduce=False), [1.2, 2., 1.1], device)
    _check(nn.NLLLoss(size_average=False)(x, t), 4.3, device)
    _check(nn.NLLLoss(reduce=False)(x, t), [1.2, 2., 1.1], device)


def test_weighted_losses(device):
    a = torch.tensor([[0.2, -0.7], [1.1, 0.9], [-0.3, 0.4]], device=device)
    b = torch.tensor([[0., 1.], [1., 1.], [0., 0.]], device=device)
    w = torch.tensor([[1., 2.], [0.5, 0.], [1.5, 3.]], device=device)
    d = np.array([[0.2, 1.7], [0.1, 0.1], [0.3, 0.4]])
    _check(F.mse_loss(a, b, size_average=False), 3.2, device)
    _check(F.l1_loss(a, b, reduce=False), d, device)
    _check(F.huber_loss(a, b, "sum", 0.5, w), 1.78, device)
    for fn, raw, mean in (
        (F.mse_loss, d**2, 0.805),
        (F.l1_loss, d, 0.6625),
        (F.huber_loss, np.where(d < 1, 0.5 * d**2, d - 0.5), 0.455),
    ):
        weighted = raw * w.cpu().numpy()
        _check(fn(a, b, weight=w), mean, device)
        _check(fn(a, b, reduction="none", weight=w), weighted, device)
        _check(fn(a, b, reduction="sum", weight=w), weighted.sum(), device)
        if fn is not F.huber_loss:
            _check(fn(a, b, False, True, "none", w), weighted.sum(), device)
        with pytest.raises(ValueError):
            fn(a, b, weight=w[:1])


def test_kl_legacy_batchmean(device):
    x = torch.tensor([[-1., -2., -0.5], [-0.3, -1.2, -0.7]], device=device)
    t = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.4, 0.5]], device=device)
    _check(F.kl_div(x, t, False, None, "batchmean"), -0.0315007, device)
    _check(F.kl_div(x, t, True, None, "batchmean"), -0.0315007 / 6, device)
    vals = t.cpu().numpy()
    _check(F.kl_div(x, t, None, False, "batchmean"), vals * (np.log(vals) - x.cpu().numpy()) / 2, device)


def test_loss_validation(device):
    x = torch.tensor([[0.2, -0.7, 1.1], [0.9, -0.3, 0.4]], device=device)
    y = torch.tensor([[0., 1., 1.], [1., 0., 0.]], device=device)
    with pytest.raises(ValueError):
        F.triplet_margin_loss(x, y, x, reduction="foo")
    with pytest.raises(ValueError):
        F.poisson_nll_loss(x, y, reduction="foo")
    with pytest.raises(ValueError):
        nn.PoissonNLLLoss(reduction="foo")(x, y)
    for fn in (F.margin_ranking_loss, nn.MarginRankingLoss()):
        with pytest.raises(RuntimeError):
            fn(x[0], y[0], torch.tensor(1., device=device))
        with pytest.raises(RuntimeError):
            fn(x.reshape(3, 2), y[:, 0], y.reshape(3, 2)[:, :1])
    for fn in (F.gaussian_nll_loss, nn.GaussianNLLLoss()):
        for shape in ((3,), (1,), (1, 1), (2, 2)):
            with pytest.raises(ValueError):
                fn(x, y, torch.ones(shape, device=device))
        for shape in ((2,), (2, 1), (1, 3)):
            _check(fn(x, y, torch.ones(shape, device=device)), 3.2 / 12, device)
        var = torch.tensor([[0.5, 2., 0.1], [1.2, 0., 3.]], device=device)
        _check(fn(x, y, var), 7498.90, device)


@pytest.mark.parametrize("p", [0., float("inf")])
def test_triplet_extreme_norms(device, p):
    a, b, c = [torch.tensor(data, device=device, requires_grad=True) for data in (
        [[0.2, -0.7], [1.1, 0.9], [-0.3, 0.4]],
        [[0., 1.], [1., 1.], [0., 0.]],
        [[0.6, 0.2], [-0.5, 0.3], [1.2, -0.4]],
    )]
    loss = F.triplet_margin_loss(a, b, c, p=p)
    assert loss.requires_grad
    _check(loss, 1. if p == 0 else 0.6, device)
    loss.backward()
    if p == 0:
        assert a.grad is b.grad is c.grad is None
    else:
        _check(a.grad, np.zeros((3, 2)), device)
        _check(b.grad, [[0., 1 / 3], [0., 0.], [0., 0.]], device)
        _check(c.grad, [[0., -1 / 3], [0., 0.], [0., 0.]], device)


@pytest.mark.parametrize("p", [0., float("inf")])
def test_triplet_ties_and_swap(device, p):
    a, b, c = [torch.tensor(data, device=device, requires_grad=True) for data in (
        [[0., 0.], [0., 0.]], [[1., -1.], [0., 0.]], [[0., 1.], [1., 0.]],
    )]
    loss = F.triplet_margin_loss(a, b, c, p=p, eps=0., swap=True, reduction="none")
    _check(loss, [2. if p == 0 else 1., 0.], device)
    loss.sum().backward()
    if p == 0:
        assert a.grad is b.grad is c.grad is None
    else:
        _check(a.grad, [[-0.5, 1.5], [0.5, 0.]], device)
        _check(b.grad, [[0.5, -0.5], [0.5, 0.]], device)
        _check(c.grad, [[0., -1.], [-1., 0.]], device)
