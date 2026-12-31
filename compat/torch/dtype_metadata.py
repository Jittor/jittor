"""Pure metadata getters shared by Torch dtype descriptors."""


#: What torch reads a Python scalar type as where it takes a dtype
#: (``torch.zeros(3, dtype=int)``, ``x.to(float)``): the 64-bit types, not
#: jittor's default ``int``/``float``, which are 32-bit.
_PYTHON_SCALAR_DTYPES = {bool: "bool", int: "int64", float: "float64"}


_TORCH_SCALAR_TYPE_NAMES = {
    "bool": "Bool",
    "uint8": "Byte",
    "uint16": "UInt16",
    "uint32": "UInt32",
    "uint64": "UInt64",
    "int8": "Char",
    "int16": "Short",
    "int32": "Int",
    "int64": "Long",
    "float16": "Half",
    "bfloat16": "BFloat16",
    "float32": "Float",
    "float64": "Double",
    "complex64": "ComplexFloat",
    "complex128": "ComplexDouble",
}


def _torch_scalar_type_name(dt):
    return _TORCH_SCALAR_TYPE_NAMES.get(dt, dt)


def _dtype_is_signed(self):
    if self.name.startswith(("qint", "quint")):
        raise RuntimeError("isSignedType not supported for quantized types")
    # E8M0 has no sign bit, unlike the other published float8 formats.
    return (self.name != "bool" and not self.name.startswith("uint")
            and self.name != "float8_e8m0fnu")
