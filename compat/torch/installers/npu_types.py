"""Legacy typed constructors with genuine explicit ACL placement."""
import jittor as jt

from ..tensor_state import compatibility_owner
from jittor._core.dtypes import dtype_name
from . import npu_lifecycle


def _double_constant(shape, value):
    """Broadcast the exact binary64 payload through the supported int64 path."""
    import numpy as np
    bits = np.asarray(value, dtype=np.float64).view(np.int64)
    expanded = jt.array(bits, dtype="int64").broadcast(shape)
    return jt.reinterpret_view(expanded, shape, "float64")


class _NPUTypedTensorMeta(type):
    def __instancecheck__(cls, value):
        return (isinstance(value, compatibility_owner(jt).Var)
                and value.device.type == "npu" and dtype_name(value.dtype) == cls._jdtype)

    def __call__(cls, *args, **kwargs):
        from .tensor import _typed_tensor_construct
        if kwargs:
            raise TypeError("legacy NPU typed constructors do not accept keyword arguments")
        npu_lifecycle._lazy_init()
        device = "npu:%d" % int(jt.core.current_device())
        if cls._jdtype == "float64" and (not args or len(args) > 1 or isinstance(args[0], int)):
            from ..frontend import tensor_frontend
            shape = tuple(int(dim) for dim in args) if args else (0,)
            if any(dim < 0 for dim in shape):
                raise RuntimeError(f"Trying to create tensor with negative dimension: {shape}")
            with tensor_frontend(compatibility_owner(jt).Var, device=device):
                return _double_constant(shape, 0).stop_grad()
        return _typed_tensor_construct(cls, args, device=device)


class BFloat16Tensor(metaclass=_NPUTypedTensorMeta):
    _jdtype = "bfloat16"


class ByteTensor(metaclass=_NPUTypedTensorMeta):
    _jdtype = "uint8"


class DoubleTensor(metaclass=_NPUTypedTensorMeta):
    _jdtype = "float64"


class FloatTensor(metaclass=_NPUTypedTensorMeta):
    _jdtype = "float32"


class HalfTensor(metaclass=_NPUTypedTensorMeta):
    _jdtype = "float16"


class IntTensor(metaclass=_NPUTypedTensorMeta):
    _jdtype = "int32"


class LongTensor(metaclass=_NPUTypedTensorMeta):
    _jdtype = "int64"


PUBLIC = ("BFloat16Tensor", "ByteTensor", "DoubleTensor", "FloatTensor",
          "HalfTensor", "IntTensor", "LongTensor")
