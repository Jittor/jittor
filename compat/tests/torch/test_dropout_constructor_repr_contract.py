"""Regression tests for nn.Dropout family constructor, attribute type, and repr contracts."""
import inspect
import pytest
import torch
import torch.nn as nn


DROPOUT_CLASSES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)


@pytest.mark.parametrize("cls", DROPOUT_CLASSES)
def test_dropout_preserves_p_and_inplace_types_and_extra_repr(cls):
    for p, expected_type, p_str in (
        (True, bool, "True"),
        (False, bool, "False"),
        (0, int, "0"),
        (1, int, "1"),
        (0.3, float, "0.3"),
    ):
        m = cls(p)
        assert m.p is p if isinstance(p, bool) else (m.p == p and type(m.p) is expected_type)
        assert type(m.p) is expected_type
        assert m.inplace is False
        assert m.extra_repr() == f"p={p_str}, inplace=False"
        assert repr(m) == f"{cls.__name__}(p={p_str}, inplace=False)"

    m_pos = cls(0.3, True)
    assert m_pos.inplace is True
    assert type(m_pos.inplace) is bool
    assert m_pos.extra_repr() == "p=0.3, inplace=True"

    m_int = cls(0.3, inplace=1)
    assert m_int.inplace == 1
    assert type(m_int.inplace) is int
    assert m_int.extra_repr() == "p=0.3, inplace=1"


@pytest.mark.parametrize("cls", DROPOUT_CLASSES)
def test_dropout_signature_and_rejects_is_train_and_extra_pos(cls):
    sig = inspect.signature(cls)
    assert list(sig.parameters) == ["p", "inplace"]
    assert sig.parameters["p"].default == 0.5
    assert sig.parameters["inplace"].default is False

    with pytest.raises(TypeError, match=r"_DropoutNd\.__init__\(\) got an unexpected keyword argument 'is_train'"):
        cls(0.5, is_train=True)

    with pytest.raises(TypeError, match=r"_DropoutNd\.__init__\(\) takes from 1 to 3 positional arguments but 4 were given"):
        cls(0.5, False, True)


def test_dropout_forward_works_with_bool_and_int_p_and_int_inplace():
    x = torch.ones((2, 3, 4, 4), dtype=torch.float32)
    m_zero = nn.Dropout(False, inplace=1)
    assert torch.equal(m_zero(x.clone()), x)
    m_one = nn.Dropout(True)
    assert torch.equal(m_one(x.clone()), torch.zeros_like(x))
    m2d_one = nn.Dropout2d(1)
    assert torch.equal(m2d_one(x.clone()), torch.zeros_like(x))
    m_alpha = nn.AlphaDropout(False)
    assert torch.equal(m_alpha(x.clone()), x)
