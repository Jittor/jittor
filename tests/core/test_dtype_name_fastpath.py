"""Canonical dtype metadata at native and frontend boundaries."""

import random

import numpy as np
import pytest

import jittor as jt
from jittor._core import dtypes
from jittor._core.dtypes import dtype_name
from _helpers.child_process import run_python_child


@pytest.mark.parametrize("name", [
    "float32", "float16", "bfloat16", "float64", "int64", "int32", "int16",
    "int8", "uint8", "uint16", "uint32", "uint64", "bool", "complex64", "complex128",
])
def test_canonical_spellings_and_native_tokens(name):
    assert dtype_name(name) == name
    assert dtype_name("torch." + name) == name
    assert dtype_name(jt.NanoString(name)) == name


@pytest.mark.parametrize("alias, expected", [
    ("float", "float32"), ("half", "float16"), ("double", "float64"),
    ("long", "int64"), ("short", "int16"), ("int", "int32"),
    ("cfloat", "complex64"), ("cdouble", "complex128"),
])
def test_aliases(alias, expected):
    assert dtype_name(alias) == expected
    assert dtype_name("torch." + alias) == expected


def test_native_and_numpy_names():
    assert dtype_name(None) is None
    assert dtype_name(jt.float32) == "float32"
    assert dtype_name(jt.NanoString("half")) == "float16"
    assert dtype_name(jt.NanoString("sum")) == "add"
    assert dtype_name(np.dtype("float32")) == "float32"
    assert dtype_name(np.float32) == "float32"
    assert dtype_name(np.int64) == "int64"


def test_mutable_names_are_read_each_time():
    class dtype:
        __hash__ = None

    value = dtype()
    for obj in (value, dtype):
        obj.name = "long"
        assert dtype_name(obj) == "int64"
        obj.name = "torch.half"
        assert dtype_name(obj) == "float16"
    dtype.name = None
    dtype.__name__ = "cfloat"
    assert dtype_name(dtype) == "complex64"
    dtype.__name__ = "short"
    assert dtype_name(dtype) == "int16"


def test_fallbacks_for_unhashable_values():
    class Token:
        __hash__ = None
        name = []
        __name__ = "torch.double"

        def __str__(self):
            return "torch.long"

    token = Token()
    assert dtype_name(token) == "float64"
    token.__name__ = None
    assert dtype_name(token) == "int64"


def test_unknown_spellings_stay_bounded(monkeypatch):
    names = dtypes._CANONICAL_NAMES.copy()
    monkeypatch.setattr(dtypes, "_CANONICAL_NAMES", names)
    rng = random.Random(17)
    for i in range(1000):
        name = f"unknown_{i}_{rng.getrandbits(64)}"
        assert dtype_name(name) == name
        assert dtype_name("torch." + name) == name
    assert len(names) <= dtypes._CANONICAL_NAMES_LIMIT
    assert dtype_name("torch.torch.half") == "torch.half"
    assert dtype_name("torch.half") == "float16"


def test_registered_frontend_dtypes():
    # Installing the shim and registering additional types are process-global.
    result = run_python_child(["-c", """
import jittor as jt
import torch
from jittor._core import dtypes

assert torch.dtype is dtypes._FAST_FRONTEND_DTYPE_TYPE
for name in ("bfloat16", "float32", "float8_e4m3fn", "qint8"):
    assert dtypes.dtype_name(getattr(torch, name)) == name
assert dtypes.dtype_name(torch.ones(1, dtype=torch.float32).dtype) == "float32"

class dtype:
    __slots__ = ("name",)
    __hash__ = None

dtypes.register_dtype_type(dtype)
assert torch.dtype is dtypes._FAST_FRONTEND_DTYPE_TYPE
value = dtype()
value.name = "long"
assert dtypes.dtype_name(value) == "int64"
value.name = "half"
assert dtypes.dtype_name(value) == "float16"

# A custom setter can still allow writes. A missing or non-string slot
# should use the same fallback as an ordinary object.
class Slotted:
    __slots__ = ("name",)
    __name__ = "short"

    def __setattr__(self, key, value):
        object.__setattr__(self, key, value)

dtypes.register_dtype_type(Slotted)
token = Slotted()
assert dtypes.dtype_name(token) == "int16"
token.name = "torch.double"
assert dtypes.dtype_name(token) == "float64"
token.name = []
assert dtypes.dtype_name(token) == "int16"
"""], env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": ""}, merge_stderr=True)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("owner", ["runtime", "acl"])
def test_dispatch_observes_each_dtype_once(owner):
    if owner == "runtime":
        from jittor._runtime.dispatch import canonical_dtype_name
    else:
        from jittor.backends.acl.kernels.ops._code import canonical_dtype_name

    class ChangingName:
        def __init__(self):
            self.names = iter(("dispatch_private_name", "torch.half"))

        @property
        def name(self):
            return next(self.names)

    # Fetching the key and the result separately can poison the next lookup
    # for an unrelated object whose name happens to match the first read.
    value = ChangingName()
    assert canonical_dtype_name(value) == "dispatch_private_name"
    assert canonical_dtype_name(value) == "float16"
    assert canonical_dtype_name("dispatch_private_name") == "dispatch_private_name"
    assert canonical_dtype_name("None") == "None"
    assert canonical_dtype_name(None) is None


def test_dispatch_reads_native_dtypes_without_materializing_tensors():
    from jittor._runtime.dispatch import dispatch_context

    with jt.flag_scope(use_cuda=0, lazy_execution=1, auto_flush_ops=0):
        values = [jt.ones((3,), name) for name in ("float32", "int32", "bool")]
        before = [v.location() for v in values]
        assert dispatch_context(*values).dtypes == ("float32", "int32", "bool")
        assert [v.location() for v in values] == before
