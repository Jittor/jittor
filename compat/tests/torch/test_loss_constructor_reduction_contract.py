"""Regression tests for nn.*Loss legacy args, buffer validation, and error contracts."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


def test_loss_legacy_positional_and_keyword_reduction():
    x = torch.tensor([1.0, -2.0, 3.0])
    y = torch.zeros(3)
    kl_in = torch.tensor([[0.2, 0.5, 0.3], [0.1, 0.6, 0.3]])
    kl_t = torch.tensor([[0.3, 0.4, 0.3], [0.2, 0.5, 0.3]])

    for m in (
        nn.MSELoss(None, None, "sum"),
        nn.MSELoss(size_average=False, reduce=True),
        nn.MSELoss(size_average=False),
        nn.MSELoss(0),
    ):
        assert m.reduction == "sum"
        assert float(m(x, y).item()) == pytest.approx(14.0)

    for m in (
        nn.L1Loss(0),
        nn.L1Loss(size_average=False),
        nn.L1Loss(None, None, "sum"),
    ):
        assert m.reduction == "sum"
        assert float(m(x, y).item()) == pytest.approx(6.0)

    for m in (
        nn.KLDivLoss(None, None, "sum"),
        nn.KLDivLoss(size_average=False, reduce=True),
        nn.KLDivLoss(0),
    ):
        assert m.reduction == "sum"
        assert float(m(kl_in, kl_t).item()) == pytest.approx(-2.87855, abs=1e-4)

    assert nn.MSELoss(reduce=0).reduction == "none"
    assert nn.L1Loss(reduce=0).reduction == "none"
    assert nn.KLDivLoss(reduce=0).reduction == "none"


@pytest.mark.parametrize(
    "cls",
    (nn.BCELoss, nn.BCEWithLogitsLoss, nn.CrossEntropyLoss, nn.NLLLoss),
)
def test_weighted_loss_rejects_non_tensor_weight_buffer(cls):
    with pytest.raises(
        TypeError,
        match=r"cannot assign 'int' object to buffer 'weight' \(torch Tensor or None required\)",
    ):
        cls(0)


def test_bce_with_logits_rejects_non_tensor_pos_weight_buffer():
    with pytest.raises(
        TypeError,
        match=r"cannot assign 'int' object to buffer 'pos_weight' \(torch Tensor or None required\)",
    ):
        nn.BCEWithLogitsLoss(pos_weight=0)


def test_loss_error_messages_and_class_prefixes():
    x = torch.tensor([1.0, -2.0, 3.0])
    y = torch.zeros(3)
    kl_in = torch.tensor([[0.2, 0.5, 0.3], [0.1, 0.6, 0.3]])
    kl_t = torch.tensor([[0.3, 0.4, 0.3], [0.2, 0.5, 0.3]])
    logits = torch.tensor([[0.1, 0.2, 0.7], [0.6, 0.2, 0.2]])
    tg = torch.tensor([0, 2])

    with pytest.raises(TypeError, match=r"_Loss\.__init__\(\) got an unexpected keyword argument 'foo'"):
        nn.MSELoss(foo=1)
    with pytest.raises(TypeError, match=r"_Loss\.__init__\(\) got an unexpected keyword argument 'foo'"):
        nn.L1Loss(foo=1)
    with pytest.raises(TypeError, match=r"_WeightedLoss\.__init__\(\) got an unexpected keyword argument 'foo'"):
        nn.BCELoss(foo=1)
    with pytest.raises(TypeError, match=r"KLDivLoss\.__init__\(\) got an unexpected keyword argument 'foo'"):
        nn.KLDivLoss(foo=1)

    with pytest.raises(ValueError, match=r"^0 is not a valid value for reduction$"):
        nn.MSELoss(reduction=0)(x, y)
    with pytest.raises(ValueError, match=r"^bad is not a valid value for reduction$"):
        nn.MSELoss(reduction="bad")(x, y)
    with pytest.raises(ValueError, match=r"^bad is not a valid value for reduction$"):
        nn.KLDivLoss(reduction="bad")(kl_in, kl_t)
    with pytest.raises(ValueError, match=r"^bad is not a valid value for reduction$"):
        nn.CrossEntropyLoss(reduction="bad")(logits, tg)
    with pytest.raises(ValueError, match=r"^bad is not a valid value for reduction$"):
        F.mse_loss(x, y, reduction="bad")
    with pytest.raises(ValueError, match=r"^bad is not a valid value for reduction$"):
        F.l1_loss(x, y, reduction="bad")
    with pytest.raises(ValueError, match=r"^bad is not a valid value for reduction$"):
        F.kl_div(kl_in, kl_t, reduction="bad")
    with pytest.raises(ValueError, match=r"^bad is not a valid value for reduction$"):
        F.cross_entropy(logits, tg, reduction="bad")
    with pytest.raises(ValueError, match=r"^bad is not valid$"):
        nn.GaussianNLLLoss(reduction="bad")(torch.ones(2), torch.ones(2), torch.ones(2))

    with pytest.raises(
        RuntimeError,
        match=r"weight tensor should be defined either for all 3 classes or no classes but got weight tensor of shape: \[2\]",
    ):
        nn.CrossEntropyLoss(weight=torch.ones(2))(logits, tg)
