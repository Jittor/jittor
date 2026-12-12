"""Public dtype.is_signed metadata matches Native Torch without allocation."""

import pytest
import torch


@pytest.mark.parametrize(
    "names, expected",
    [
        (("int8", "int16", "int32", "int64"), True),
        (("uint8", "uint16", "uint32", "uint64"), False),
        (("bool",), False),
        (("float16", "bfloat16", "float32", "float64"), True),
        (("complex32", "complex64", "complex128"), True),
        (("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2",
          "float8_e5m2fnuz", "float4_e2m1fn_x2", "int1", "int7"), True),
        (("float8_e8m0fnu", "uint1", "uint7"), False),
    ],
    ids=["signed-integers", "unsigned-integers", "boolean", "floating",
         "complex", "signed-shell-metadata", "unsigned-shell-metadata"],
)
def test_is_signed_public_metadata(names, expected):
    for name in names:
        selected = getattr(torch, name)
        assert selected.is_signed is expected
        assert type(selected.is_signed) is bool
        assert not callable(selected.is_signed)


def test_is_signed_dtype_aliases():
    for alias, canonical in (
        ("short", "int16"), ("int", "int32"), ("long", "int64"),
        ("half", "float16"), ("float", "float32"), ("double", "float64"),
        ("cfloat", "complex64"), ("cdouble", "complex128"),
    ):
        assert getattr(torch, alias) is getattr(torch, canonical)
        assert getattr(torch, alias).is_signed is True


def test_is_signed_quantized_metadata_is_rejected():
    for name in ("qint8", "qint32", "quint8", "quint4x2", "quint2x4"):
        with pytest.raises(
            RuntimeError, match="^isSignedType not supported for quantized types$"
        ):
            getattr(torch, name).is_signed


def test_is_signed_is_readonly_and_preserves_dtype_identity():
    selected = torch.int64
    assert selected.is_signed is True
    original_hash = hash(selected)
    original_repr = repr(selected)
    with pytest.raises(AttributeError):
        selected.is_signed = False
    with pytest.raises(AttributeError):
        del selected.is_signed
    assert selected is torch.int64 is torch.long
    assert hash(selected) == original_hash
    assert repr(selected) == original_repr
    assert selected.is_signed is True
