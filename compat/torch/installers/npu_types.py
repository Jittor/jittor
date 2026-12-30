"""Legacy typed constructors with genuine explicit ACL placement."""
import jittor as jt

from ..tensor_state import compatibility_owner
from jittor._core.dtypes import dtype_name
from . import npu_lifecycle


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
