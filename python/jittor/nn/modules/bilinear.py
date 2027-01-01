"""Bilinear transformation module."""

import math

import jittor as jt
from jittor import Module
from jittor._core.dtypes import dtype_name as _jittor_dtype_name


class Bilinear(Module):
    """bilinear transformation $out = in1^T W in2 + bias$, Example::

    m = nn.Bilinear(20, 30, 40)
    input1 = jt.randn(128, 20)
    input2 = jt.randn(128, 30)
    output = m(input1, input2)
    print(output.shape)
    # [128, 40]

    """

    def __init__(self, in1_features, in2_features, out_features, bias=True,
                 device=None, dtype=None):
        if dtype is None and device is not None:
            dev_name = str(device).replace("torch.", "")
            if callable(device) or dev_name in {"bfloat16", "float16", "float32", "float64", "float", "double", "half"}:
                dtype, device = device, None
        init_dtype = _jittor_dtype_name(dtype) if dtype is not None else "float32"
        self.in1_features = in1_features
        self.in2_features = in2_features
        self.out_features = out_features
        bound = 1 / math.sqrt(in1_features)
        self.weight = jt.init.uniform(
            [out_features, in1_features, in2_features], init_dtype, -bound, bound
        )
        self.bias = None
        if bias:
            self.bias = jt.init.uniform([out_features], init_dtype, -bound, bound)

    def execute(self, in1, in2):
        return jt.nn.bilinear(in1, in2, self.weight, self.bias)


__all__ = ["Bilinear"]
