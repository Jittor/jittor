"""Shared validators for Issue Batch 43 numerical contracts."""


def _dtype_name(value):
    from jittor._core.dtypes import dtype_name
    return dtype_name(value.dtype) if hasattr(value, "dtype") else dtype_name(value)


def validate_bool_operation(operation_key, args):
    """Raise Torch-compatible errors for unsupported bool arithmetic."""
    if not args or not hasattr(args[0], "dtype"):
        return
    first = _dtype_name(args[0])
    second = _dtype_name(args[1]) if len(args) > 1 and hasattr(args[1], "dtype") else None
    if operation_key in ("negative", "neg") and first == "bool":
        raise RuntimeError("Negation, the `-` operator, on a bool tensor is not supported")
    if operation_key in ("sub", "subtract", "__sub__", "__rsub__") and (first == "bool" or second == "bool"):
        raise RuntimeError("Subtraction, the `-` operator, with a bool tensor is not supported")
    if first == "bool" and second == "bool":
        if operation_key in ("floor_divide", "remainder", "fmod", "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__"):
            raise NotImplementedError(f"{operation_key} is not implemented for Bool")
        if operation_key in ("pow", "__pow__", "__rpow__"):
            raise NotImplementedError("pow is not implemented for Bool")


def validate_pow_bool_operands(input, exponent):
    if _dtype_name(input) == "bool" and hasattr(exponent, "dtype") and _dtype_name(exponent) == "bool":
        raise NotImplementedError("pow is not implemented for Bool")


def cast_softmax_input(input, dtype, op_name="softmax"):
    if dtype is not None:
        from ...types import _dtype_to_str
        input = input.cast(_dtype_to_str(dtype))
    name = _dtype_name(input)
    if not (name.startswith("float") or name == "bfloat16"):
        raise NotImplementedError(f"{op_name} is not implemented for {input.dtype}")
    return input


def cast_norm_input(input, dtype):
    name = _dtype_name(input)
    if not (name.startswith("float") or name.startswith("complex") or name == "bfloat16"):
        pretty = {"bool": "Bool"}.get(name, "Int" if name.startswith(("int", "uint")) else name)
        raise RuntimeError("linalg.vector_norm: Expected a floating point or complex tensor as input. Got " + pretty)
    if dtype is None:
        return input
    target = _dtype_name(dtype)
    if target.startswith("complex") != name.startswith("complex"):
        category = "complex" if name.startswith("complex") else "real"
        shown = str(dtype).replace("torch.", "")
        raise RuntimeError(f"linalg.vector_norm: dtype should be {category} for {category} inputs, but got {shown}")
    widths = {"float16": 16, "bfloat16": 16, "float32": 32, "float64": 64,
              "complex64": 32, "complex128": 64}
    if target not in widths or name not in widths or widths[target] < widths[name] or (widths[target] == widths[name] and target != name):
        raise RuntimeError(f"linalg.vector_norm: the dtype of the input ({name}) should be convertible without narrowing to the specified dtype ({target})")
    from ...types import _dtype_to_str
    return input.cast(_dtype_to_str(dtype))


def validate_bool_abs(value, native_abs):
    if _dtype_name(value) == "bool" and getattr(value.device, "type", "cpu") == "cpu":
        raise NotImplementedError("abs_cpu is not implemented for Bool")
    return native_abs(value)


def validate_promoting_binary(self, other, opname):
    validate_bool_operation(opname, (self, other))
    if opname in ("__pow__", "__rpow__"):
        validate_pow_bool_operands(self, other)


def install_bool_operator_guards(var_type):
    for name in ("__sub__", "__rsub__", "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__", "__pow__", "__rpow__"):
        original = getattr(var_type, name)
        def guarded(self, other, _original=original, _name=name):
            validate_bool_operation(_name, (self, other))
            if _name in ("__pow__", "__rpow__"):
                validate_pow_bool_operands(self, other)
            return _original(self, other)
        setattr(var_type, name, guarded)
    original_neg = var_type.__neg__
    def guarded_neg(self):
        validate_bool_operation("neg", (self,))
        return original_neg(self)
    var_type.__neg__ = guarded_neg
