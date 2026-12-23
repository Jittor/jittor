"""Torch promotion for the five native bitwise binary operators."""

import numpy as np

from jittor._core.dtypes import dtype_name
from ...context import get_install_context
from ...fidelity import Fidelity, register_api_bindings
from ...frontend import tensor_frontend
from ...types import _device_is_cpu, _dtype_to_str


_OPERATIONS = (
    ("bitwise_and", "bitwise_and", "and"),
    ("bitwise_or", "bitwise_or", "or"),
    ("bitwise_xor", "bitwise_xor", "xor"),
    ("bitwise_left_shift", "left_shift", "lshift"),
    ("bitwise_right_shift", "right_shift", "rshift"),
)


def _promotion_operand(value, native_var):
    return (isinstance(value, (native_var, int))
            or isinstance(value, np.generic) and value.dtype.kind in "biu")


def _bind(native_name, public_name):
    def apply(input, other):
        import jittor
        context = get_install_context(jittor)
        backend = context.native_backend
        var = context.state["Var"]
        binary = getattr(backend, native_name)
        tensors = [value for value in (input, other) if isinstance(value, backend.Var)]
        has_promotion_operands = all(_promotion_operand(value, backend.Var)
                                     for value in (input, other))
        if not tensors or not has_promotion_operands:
            if native_name in ("bitwise_and", "bitwise_or", "bitwise_xor"):
                # The pre-existing public delegates accept native-convertible
                # operands such as NumPy arrays and lists.
                with tensor_frontend(var):
                    return binary(input, other)
            raise TypeError(f"{public_name} requires a Tensor and integral operands")
        # Use the dimensional operand for placement when the other operand is
        # an eligible CPU scalar. A Python integer remains a wrapped number
        # until result_type has selected the dtype of the whole operation.
        # Native Vars expose device strings and frontend tensors expose
        # device objects. Mixed expressions occur inside linalg decompositions.
        template = max(tensors, key=lambda value: (value.ndim, not _device_is_cpu(value.device)))
        operands = tuple(value.item() if isinstance(value, np.generic) else value
                         for value in (input, other))
        for value in tensors:
            name = dtype_name(value.dtype)
            if name != "bool" and not name.startswith(("int", "uint")):
                # The native dtype guard supplies the existing tensor error.
                return binary(input, other)
        common = _dtype_to_str(context.target_namespace.result_type(*operands))
        if common == "bool" and native_name in ("left_shift", "right_shift"):
            raise TypeError(f"{public_name} does not support boolean shifts")

        def convert(value):
            if not isinstance(value, backend.Var):
                value = backend.array(value, dtype="bool" if isinstance(value, bool) else "int64").stop_grad()
            elif (value.ndim == 0 and _device_is_cpu(value.device)
                  and not _device_is_cpu(template.device)):
                value = value.to(template.device)
            return value if dtype_name(value.dtype) == common else value.cast(common)

        with tensor_frontend(var, like=template):
            result = binary(*map(convert, operands))
            return result if dtype_name(result.dtype) == common else result.cast(common)

    apply.__name__ = apply.__qualname__ = public_name
    return apply


def _shift_function(method):
    # Only the functional overload takes out=. Use the same promotion as
    # the bound method before checking and writing the destination.
    def shift(input, other, *, out=None):
        result = method(input, other)
        if out is None:
            return result
        from ..core import _write_tensor_out
        return _write_tensor_out(out, result, method.__name__, inputs=(input, other))

    shift.__name__ = shift.__qualname__ = method.__name__
    return shift


def _operator(apply, name, native_var):
    native = getattr(native_var, name)

    def forward(self, other):
        if not _promotion_operand(other, native_var):
            # Keep native conversions and its NotImplemented result, so
            # Python can call the right operand's reflected method.
            return native(self, other)
        return apply(self, other)

    forward.__name__ = name
    return forward


def _reflected(apply, name, native_var):
    native = getattr(native_var, name, None)

    def reverse(self, other):
        if _promotion_operand(other, native_var):
            return apply(other, self)
        if native is not None:
            return native(self, other)
        return NotImplemented

    reverse.__name__ = name
    return reverse


_METHODS = {public_name: _bind(native_name, public_name)
            for public_name, native_name, _dunder in _OPERATIONS}
_PUBLIC = {name: _shift_function(method) if name in ("bitwise_left_shift", "bitwise_right_shift")
           else method for name, method in _METHODS.items()}
globals().update(_PUBLIC)


def install(context, var):
    target = context.target_namespace
    message = "Native bitwise arithmetic with Torch wrapped-scalar and tensor dtype promotion."
    public = []
    methods = []
    for public_name, _native_name, dunder in _OPERATIONS:
        apply = _METHODS[public_name]
        normal, reflected = f"__{dunder}__", f"__r{dunder}__"
        setattr(target, public_name, _PUBLIC[public_name])
        setattr(var, public_name, apply)
        setattr(var, normal, _operator(apply, normal, context.native_backend.Var))
        setattr(var, reflected, _reflected(apply, reflected, context.native_backend.Var))
        public.append(public_name)
        methods.extend((public_name, normal, reflected))
    register_api_bindings(target, "torch", public, Fidelity.APPROXIMATE, message)
    register_api_bindings(var, "torch.Tensor", methods, Fidelity.APPROXIMATE, message)
