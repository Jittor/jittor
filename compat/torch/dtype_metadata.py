"""Pure metadata getters shared by Torch dtype descriptors."""


#: What torch reads a Python scalar type as where it takes a dtype
#: (``torch.zeros(3, dtype=int)``, ``x.to(float)``): the 64-bit types, not
#: jittor's default ``int``/``float``, which are 32-bit.
_PYTHON_SCALAR_DTYPES = {bool: "bool", int: "int64", float: "float64"}

def _dtype_is_signed(self):
    if self.name.startswith(("qint", "quint")):
        raise RuntimeError("isSignedType not supported for quantized types")
    # E8M0 has no sign bit, unlike the other published float8 formats.
    return (self.name != "bool" and not self.name.startswith("uint")
            and self.name != "float8_e8m0fnu")

