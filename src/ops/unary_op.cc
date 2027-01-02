// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include "type/cpu_math.h"
#include "type/fp16_compute.h"
#include "core/var.h"
#include "core/grad.h"
#include "ops/unary_op.h"
#include "ops/layout_propagation.h"
#include "ops/op_register.h"
#include "ops/composite/array_op.h"
#include "runtime/dispatch_context.h"

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

// Kernel template: unary_op.jit.cc
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
static auto make_number = op_constructor<VarPtr, float, Var*>("number");
static auto make_gradient_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");

static VarPtr special_gradient_coefficient(double value, Var* like) {
    if (like->dtype() != ns_float64) return make_number(value, like);
    // The number op's scalar is float. A double VJP needs the original
    // constant, on the input's device even under a different ambient backend.
    VarPtr result = make_gradient_array(&value, {}, ns_float64);
    result->device_id = like->device_id;
    if (like->placement.explicit_backend) result->placement = like->placement;
    return result;
}

struct ScopedUnaryDisableAmp {
    int prev;
    explicit ScopedUnaryDisableAmp(bool active) : prev(amp_reg) {
        if (active) amp_reg = 0;
    }
    ~ScopedUnaryDisableAmp() { amp_reg = prev; }
};

static unordered_set<string> unary_ops = {
    /**
    Returns a copy of the input var, casted to boolean.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.arange(3) 
        >>> x
        jt.Var([0 1 2], dtype=int32)
        >>> x.bool()    
        jt.Var([False  True  True], dtype=bool)
        >>> jt.bool(x)
        jt.Var([False  True  True], dtype=bool)
     */
    "bool",

    /**
    Returns a copy of the input var, casted to int8.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.int8()
        jt.Var([4 2 8], dtype=int8)
        >>> jt.int8(x)
        jt.Var([4 2 8], dtype=int8)
     */
    "int8",

    /**
    Returns a copy of the input var, casted to int16.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.int16()
        jt.Var([4 2 8], dtype=int16)
        >>> jt.int16(x)
        jt.Var([4 2 8], dtype=int16)
     */
    "int16",

    /**
    Returns a copy of the input var, casted to int32.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.int()
        jt.Var([4 2 8], dtype=int32)
        >>> jt.int(x)
        jt.Var([4 2 8], dtype=int32)
        >>> x.int32()
        jt.Var([4 2 8], dtype=int32)
        >>> jt.int32(x)
        jt.Var([4 2 8], dtype=int32)
        >>> x.long()
        jt.Var([4 2 8], dtype=int32)
        >>> jt.long(x)
        jt.Var([4 2 8], dtype=int32)
     */
    "int32",

    /**
    Returns a copy of the input var, casted to int64.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.int64()
        jt.Var([4 2 8], dtype=int64)
        >>> jt.int64(x)
        jt.Var([4 2 8], dtype=int64)
     */
    "int64",

    /**
    Returns a copy of the input var, casted to unsigned int8.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.uint8()
        jt.Var([4 2 8], dtype=uint8)
        >>> jt.uint8(x)
        jt.Var([4 2 8], dtype=uint8)
     */
    "uint8",

    /**
    Returns a copy of the input var, casted to unsigned int16.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.uint16()
        jt.Var([4 2 8], dtype=uint16)
        >>> jt.uint16(x)
        jt.Var([4 2 8], dtype=uint16)
     */
    "uint16",

    /**
    Returns a copy of the input var, casted to unsigned int32.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.uint32()
        jt.Var([4 2 8], dtype=uint32)
        >>> jt.uint32(x)
        jt.Var([4 2 8], dtype=uint32)
     */
    "uint32",

    /**
    Returns a copy of the input var, casted to unsigned int64.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.uint64()
        jt.Var([4 2 8], dtype=uint64)
        >>> jt.uint64(x)
        jt.Var([4 2 8], dtype=uint64)
     */
    "uint64",

    /**
    Returns a copy of the input var, casted to float16 (half-precision float).

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.half()
        jt.Var([4.094 2.008 8.48 ], dtype=float16)
        >>> jt.half(x)
        jt.Var([4.094 2.008 8.48 ], dtype=float16)
        >>> x.float16()
        jt.Var([4.094 2.008 8.48 ], dtype=float16)
        >>> jt.float16(x)
        jt.Var([4.094 2.008 8.48 ], dtype=float16)
     */
    "float16",

    /**
    Returns a copy of the input var, casted to bfloat16 (brain half-precision float).

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.rand(3) * 10 
        >>> x
        jt.Var([4.093273  2.0086648 8.474352 ], dtype=float32)
        >>> x.bfloat16()
        jt.Var([4.094 2.008 8.48 ], dtype=bfloat16)
        >>> jt.bfloat16(x)
        jt.Var([4.094 2.008 8.48 ], dtype=bfloat16)
     */
    "bfloat16",

    /**
    Returns a copy of the input var, casted to float32.

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.arange(3)
        >>> x
        jt.Var([0 1 2], dtype=int32)
        >>> x.float()
        jt.Var([0. 1. 2.], dtype=float32)
        >>> jt.float(x) 
        jt.Var([0. 1. 2.], dtype=float32)
        >>> x.float32()
        jt.Var([0. 1. 2.], dtype=float32)
        >>> jt.float32(x) 
        jt.Var([0. 1. 2.], dtype=float32)
     */
    "float32",

    /**
    Returns a copy of the input var, casted to float64 (double-precision float).

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> x = jt.arange(3)
        >>> x
        jt.Var([0 1 2], dtype=int32)
        >>> x.double()
        jt.Var([0. 1. 2.], dtype=float64)
        >>> jt.double(x) 
        jt.Var([0. 1. 2.], dtype=float64)
        >>> x.float64()
        jt.Var([0. 1. 2.], dtype=float64)
        >>> jt.float64(x) 
        jt.Var([0. 1. 2.], dtype=float64)
     */
    "float64",
    // please keep float64 the last type

    /**
    Returns the absolute value of the input ``x``. 

    ----------------

    * [in] x:   the input jt.Var

    ----------------
    
    Example-1::
        >>> jt.abs(jt.float32([-1, 0, 1]))
        jt.Var([1. 0. 1.], dtype=float32)
     */
    // @pybind(abs, __abs__)
    "abs",

    /**
    Returns the negative value of the input ``x``. 

    This operator is equavilant to ``-x``.

    ----------------

    * [in] x:   the input jt.Var.

    ----------------
    
    Example-1::
        >>> jt.negative(jt.float32([-1, 0, 1]))
        jt.Var([ 1. -0. -1.], dtype=float32)
     */
    // @pybind(negative, __neg__)
    "negative",

    /**
    Returns the logical NOT of the input ``x``. 
     
    ----------------

    * [in] x: the input jt.Var, integal or boolean.

    ----------------

    Example-1::
        >>> jt.logical_not(jt.int32([-1, 0, 1]))
        jt.Var([False  True False], dtype=bool)
     */
    "logical_not",

    /**
    Returns the bitwise NOT of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var, integal or boolean.

    ----------------

    Example-1::
        >>> jt.bitwise_not(jt.int32([1, 2, -3]))
        jt.Var([-2 -3  2], dtype=int32)
     */
    "bitwise_not",

    /**
    Returns the natural logarithm of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.rand(4) * 2
        >>> x
        jt.Var([0.02863695 1.30122    1.6048753  1.140261  ], dtype=float32)
        >>> jt.log(x)
        jt.Var([-3.5530574   0.26330233  0.47304606  0.13125724], dtype=float32)
        >>> x.log()
        jt.Var([-3.5530574   0.26330233  0.47304606  0.13125724], dtype=float32)
     */
    "log",

    /** Computes log(1+x) with native log1p accuracy for real inputs. */
    "log1p",

    /** Computes base-2 logarithm log2(x) elementwise. */
    "log2",

    /**
     Returns the exponential of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.rand(4) * 2
        >>> x
        jt.Var([1.9841381 1.4103996 0.5855549 1.4212812], dtype=float32)
        >>> jt.exp(x)
        jt.Var([7.2727766 4.0975924 1.7959872 4.1424246], dtype=float32)
        >>> x.exp()
        jt.Var([7.2727766 4.0975924 1.7959872 4.1424246], dtype=float32)
     */
    "exp",

    /** Computes exp(x) - 1 with native expm1 accuracy near zero. */
    "expm1",

    /** Computes base-2 exponential 2^x elementwise. */
    "exp2",

    /**
    Returns the square root of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.rand(4) * 2
        >>> x
        jt.Var([0.81957287 0.5609612  0.07435933 1.7571875 ], dtype=float32)
        >>> jt.sqrt(x)
        jt.Var([0.90530264 0.7489734  0.27268907 1.3255895 ], dtype=float32)
        >>> x.sqrt()
        jt.Var([0.90530264 0.7489734  0.27268907 1.3255895 ], dtype=float32)
     */
    "sqrt",

    /** Computes reciprocal square root 1 / sqrt(x) elementwise. */
    "rsqrt",

    /**
    Returns the closest integer of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 2.101595    0.33055413 -0.44147047 -0.7720668 ], dtype=float32)
        >>> jt.round(x)
        jt.Var([ 2.0  0.0  0.0 -1.0], dtype=float32)
        >>> x.round()
        jt.Var([ 2.0  0.0  0.0 -1.0], dtype=float32)
     */
    "round",

    /**
     Returns the largest integer less than or equal to the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------
    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([-1.0339162 -0.7259972 -0.9220003 -0.8449701], dtype=float32)
        >>> jt.floor(x)
        jt.Var([-2.0 -1.0 -1.0 -1.0], dtype=float32)
        >>> x.floor
        jt.Var([-2.0 -1.0 -1.0 -1.0], dtype=float32)
     */
    "floor",

    /**
    Returns the smallest integer greater than or equal to the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([-1.0339162 -0.7259972 -0.9220003 -0.8449701], dtype=float32)
        >>> jt.ceil(x)
        jt.Var([-1.0  0.0  0.0  0.0], dtype=float32)
        >>> x.ceil()
        jt.Var([-1.0  0.0  0.0  0.0], dtype=float32)
     */
    "ceil",

    /** Truncates each element toward zero (identity for integers). */
    "trunc",

    /** Returns elementwise sign (-1/0/+1, NaN-propagating for floats). */
    "sign",

    /**
    Returns the closest integer of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 2.101595    0.33055413 -0.44147047 -0.7720668 ], dtype=float32)
        >>> jt.round_int(x)
        jt.Var([ 2  0  0 -1], dtype=int32)
        >>> x.round_int
        jt.Var([ 2  0  0 -1], dtype=int32)
     */
    "round_int",

    /**
     Returns the largest integer less than or equal to the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------
    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([-1.0339162 -0.7259972 -0.9220003 -0.8449701], dtype=float32)
        >>> jt.floor_int(x)
        jt.Var([-2 -1 -1 -1], dtype=int32)
        >>> x.floor_int
        jt.Var([-2 -1 -1 -1], dtype=int32)
     */
    "floor_int",

    /**
    Returns the smallest integer greater than or equal to the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([-1.0339162 -0.7259972 -0.9220003 -0.8449701], dtype=float32)
        >>> jt.ceil_int(x)
        jt.Var([-1  0  0  0], dtype=int32)
        >>> x.ceil_int()
        jt.Var([-1  0  0  0], dtype=int32)
     */
    "ceil_int",

    /**
    Returns the sine of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 0.32893723 -0.7112559  -0.872391    1.8001337 ], dtype=float32)
        >>> jt.sin(x)
        jt.Var([ 0.32303742 -0.6527857  -0.76586854  0.9738172 ], dtype=float32)
        >>> x.sin()
        jt.Var([ 0.32303742 -0.6527857  -0.76586854  0.9738172 ], dtype=float32)
     */
    "sin",

    /**
    Returns the arcsine of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 0.09342023 -0.42522037  0.9264933  -0.785264  ], dtype=float32)
        >>> jt.asin(x)
        jt.Var([ 0.09355665 -0.43920535  1.1849847  -0.9031224 ], dtype=float32)
        >>> x.asin()
        jt.Var([ 0.09355665 -0.43920535  1.1849847  -0.9031224 ], dtype=float32)
     */
    // @pybind(asin, arcsin)
    "asin",

    /**
    Returns the hyperbolic sine of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 0.32893723 -0.7112559  -0.872391    1.8001337 ], dtype=float32)
        >>> jt.sinh(x)
        jt.Var([ 0.3349012  -0.77276015 -0.9873369   2.9425898 ], dtype=float32)
        >>> x.sinh
        jt.Var([ 0.3349012  -0.77276015 -0.9873369   2.9425898 ], dtype=float32)
     */
    "sinh",

    /**
    Returns the inverse hyperbolic sine of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([-1.9749726  -0.52341473  0.8906148   1.0338128 ], dtype=float32)
        >>> jt.asinh(x)
        jt.Var([-1.4323865  -0.5020559   0.8018747   0.90508187], dtype=float32)
        >>> x.asinh()
        jt.Var([-1.4323865  -0.5020559   0.8018747   0.90508187], dtype=float32)
     */
    // @pybind(asinh, arcsinh)
    "asinh",

    /**
    Returns the tangent of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 0.32893723 -0.7112559  -0.872391    1.8001337 ], dtype=float32)
        >>> jt.tan(x)
        jt.Var([ 0.34133783 -0.8617148  -1.1910915  -4.283673  ], dtype=float32)
        >>> x.tan()
        jt.Var([ 0.34133783 -0.8617148  -1.1910915  -4.283673  ], dtype=float32)
     */
    "tan",

    /**
    Returns the inverse tangent of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([-0.85885596  1.187804    0.47249675  0.95933187], dtype=float32)
        >>> jt.atan(x)
        jt.Var([-0.70961297  0.87102956  0.44140393  0.76464504], dtype=float32)
        >>> x.atan()
        jt.Var([-0.70961297  0.87102956  0.44140393  0.76464504], dtype=float32)
     */
    // @pybind(atan, arctan)
    "atan",

    /**
    Returns the hyperbolic tangent of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------
    
    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([-0.85885596  1.187804    0.47249675  0.95933187], dtype=float32)
        >>> jt.tanh(x)
        jt.Var([-0.6956678   0.82989657  0.4402144   0.7439787 ], dtype=float32)
        >>> x.tanh()
        jt.Var([-0.6956678   0.82989657  0.4402144   0.7439787 ], dtype=float32)
     */
    "tanh",

    /**
    Returns the inverse hyperbolic tangent of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.rand(4) * 2 - 1
        >>> x
        jt.Var([ 0.9062414  -0.799802   -0.27219176 -0.7274077 ], dtype=float32)
        >>> jt.atanh(x)
        jt.Var([ 1.5060828  -1.0980625  -0.27922946 -0.9231999 ], dtype=float32)
        >>> x.atanh()
        jt.Var([ 1.5060828  -1.0980625  -0.27922946 -0.9231999 ], dtype=float32)
     */
    // @pybind(atanh, arctanh)
    "atanh",

    /**
    Returns the cosine of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 0.32893723 -0.7112559  -0.872391    1.8001337 ], dtype=float32)
        >>> jt.cos(x)
        jt.Var([ 0.9463862  0.7575426  0.6429972 -0.2273323], dtype=float32)
        >>> x.cos()
        jt.Var([ 0.9463862  0.7575426  0.6429972 -0.2273323], dtype=float32)
     */
    "cos",

    /**
    Returns the inverse cosine of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.rand(4) * 2 - 1
        >>> x
        jt.Var([ 0.5876564  0.740723  -0.667666   0.5371753], dtype=float32)
        >>> jt.acos(x)
        jt.Var([0.9426371 0.7366504 2.3018656 1.0037117], dtype=float32)
        >>> x.acos()
        jt.Var([0.9426371 0.7366504 2.3018656 1.0037117], dtype=float32)
     */
    // @pybind(acos, arccos)
    "acos",

    /**
    Returns the hyperbolic cosine of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 0.32893723 -0.7112559  -0.872391    1.8001337 ], dtype=float32)
        >>> jt.cosh(x)
        jt.Var([1.0545894 1.2637873 1.405288  3.1078668], dtype=float32)
        >>> x.cosh()
        jt.Var([1.0545894 1.2637873 1.405288  3.1078668], dtype=float32)
     */
    "cosh",

    /**
    Returns the inverse hyperbolic cosine of the input ``x``. 

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.rand(4) + 1
        >>> x
        jt.Var([1.3609099 1.8137748 1.1146184 1.3911307], dtype=float32)
        >>> jt.acosh(x)
        jt.Var([0.8259237  1.2020639  0.47432774 0.8579033 ], dtype=float32)
        >>> x.acosh()
        jt.Var([0.8259237  1.2020639  0.47432774 0.8579033 ], dtype=float32)
     */
    // @pybind(acosh, arccosh)
    "acosh",

    /**
    Returns the sigmoid of the input ``x``. 
    
    .. math::
       out_i = \frac{1}{1 + e^{x_i}}

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 0.49443012  0.4305426  -1.0364404  -1.2628382 ], dtype=float32)
        >>> jt.sigmoid(x)
        jt.Var([0.62114954 0.6060032  0.2618374  0.2204857 ], dtype=float32)
        >>> x.sigmoid()
        jt.Var([0.62114954 0.6060032  0.2618374  0.2204857 ], dtype=float32)
     */
    "sigmoid",

    /**
    Computes the error function of each element. The error function is defined as follows:

    .. math::
        erf(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2} dt

    ----------------

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.randn(4)
        >>> x
        jt.Var([ 0.49443012  0.4305426  -1.0364404  -1.2628382 ], dtype=float32)
        >>> jt.erf(x)
        jt.Var([ 0.51559156  0.45739546 -0.85728306 -0.9258883 ], dtype=float32)
        >>> x.erf()
        jt.Var([ 0.51559156  0.45739546 -0.85728306 -0.9258883 ], dtype=float32)
     */
    "erf",

    /**
    Computes the inverse error function of each element. 

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.rand(4) * 2 - 1 
        >>> x
        jt.Var([ 0.00277209 -0.26642472  0.7869792   0.5415418 ], dtype=float32)
        >>> jt.erfinv(x)
        jt.Var([ 0.00245671 -0.24068035  0.8805613   0.5242405 ], dtype=float32)
        >>> x.erfinv()
        jt.Var([ 0.00245671 -0.24068035  0.8805613   0.5242405 ], dtype=float32)
     */
    "erfinv",

    /**
    Returns the complex conjugate of each element. For complex64 inputs this
    negates the imaginary part (a+bi -> a-bi); for real inputs it is a no-op
    (identity), matching torch.conj / Tensor.conj semantics.

    * [in] x: the input jt.Var.

    ----------------

    Example-1::
        >>> x = jt.array(np.array([1+2j, 3-4j], dtype="complex64"))
        >>> x.conj()
        jt.Var([1.-2.j 3.+4.j], dtype=complex64)
     */
    "conj",
};

namespace {
static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");

// A scalar of an integer or bool dtype, read exactly.
bool read_integral(NanoString dtype, const void* p, long double& v) {
    #define JT_READ(T, ns) if (dtype == ns) { v = (long double)*(const T*)p; return true; }
    JT_READ(bool, ns_bool) JT_READ(int8, ns_int8) JT_READ(int16, ns_int16)
    JT_READ(int32, ns_int32) JT_READ(int64, ns_int64) JT_READ(uint8, ns_uint8)
    JT_READ(uint16, ns_uint16) JT_READ(uint32, ns_uint32) JT_READ(uint64, ns_uint64)
    #undef JT_READ
    return false;
}

// `v` as `dtype`, the value a cast kernel would produce, when that value is
// `v` itself -- or is its truth value, for bool. False otherwise: nothing is
// folded that the kernel could have rounded or wrapped.
bool write_exact(NanoString dtype, long double v, void* out) {
    if (dtype == ns_bool) { *(bool*)out = v != 0; return true; }
    #define JT_WRITE(T, ns) if (dtype == ns) { \
        T t = (T)v; if ((long double)t != v) return false; *(T*)out = t; return true; }
    JT_WRITE(int8, ns_int8) JT_WRITE(int16, ns_int16) JT_WRITE(int32, ns_int32)
    JT_WRITE(uint8, ns_uint8) JT_WRITE(uint16, ns_uint16) JT_WRITE(uint32, ns_uint32)
    JT_WRITE(float32, ns_float32) JT_WRITE(float64, ns_float64)
    #undef JT_WRITE
    if (dtype == ns_float16) {
        float32 f = (float32)v;
        if (!std::isfinite(f)) return false;
        float16 h(f);
        if ((long double)(float32)h != v) return false;
        std::memcpy(out, &h, sizeof(h));
        return true;
    }
    if (dtype == ns_bfloat16) {
        float32 f = (float32)v;
        if (!std::isfinite(f)) return false;
        bfloat16 b(f);
        if ((long double)(float32)b != v) return false;
        std::memcpy(out, &b, sizeof(b));
        return true;
    }
    if (dtype == ns_int64) {
        if (v < -9223372036854775808.0L || v >= 9223372036854775808.0L) return false;
        *(int64*)out = (int64)v; return true;
    }
    if (dtype == ns_uint64) {
        if (v < 0 || v >= 18446744073709551616.0L) return false;
        *(uint64*)out = (uint64)v; return true;
    }
    return false;
}

// `cast(x)` of a Python number not yet run: the same constant, built in the
// target dtype. A cast of a one-element array is a kernel of its own -- its
// output, unlike an array's, may not fuse into the broadcast that reads it
// (`count_fuse`) -- and so is the array behind it: an integer `clamp`
// converts each bound to the tensor's dtype this way, and paid for four
// launches a call that its maximum/minimum kernel now folds in as constants.
// Exact conversions of integer/bool values and IEEE round-to-nearest-even
// float32 -> float16/bfloat16 conversions of finite Python numbers (matching
// CUDA device rounding bit-for-bit) are folded on the host.
VarPtr fold_number_cast(Var* x, NanoString dtype) {
    if (x->num != 1 || !x->flag(VarFlags::_python_number) || x->is_finished()) return VarPtr();
    Op* producer = x->input();
    if (!producer || !producer->is_op(op_ids::array())) return VarPtr();
    auto* array = static_cast<ArrayOp*>(producer);
    if (!array->host_value_known()) return VarPtr();
    if (x->dtype() == ns_float32 && (dtype == ns_float16 || dtype == ns_bfloat16)) {
        float32 f = *array->ptr<float32>();
        if (!std::isfinite(f)) return VarPtr();
        alignas(8) char converted[8];
        if (dtype == ns_float16) {
            float16 h(f);
            std::memcpy(converted, &h, sizeof(h));
        } else {
            bfloat16 b(f);
            std::memcpy(converted, &b, sizeof(b));
        }
        VarPtr out = make_array(converted, x->shape, dtype);
        out->set_flag(VarFlags::_python_number);
        out->set_stop_grad();
        return out;
    }
    long double value;
    if (!read_integral(x->dtype(), array->ptr<char>(), value)) return VarPtr();
    alignas(8) char converted[8];
    if (!write_exact(dtype, value, converted)) return VarPtr();
    VarPtr out = make_array(converted, x->shape, dtype);
    out->set_flag(VarFlags::_python_number);
    out->set_stop_grad();
    return out;
}
} // namespace

VarPtr UnaryOp::forward_before_construct(Var* x, NanoString op) {
    if (op.is_dtype() && op != x->dtype()) return fold_number_cast(x, op);
    if (op != x->dtype() && !(op == ns_conj && !x->dtype().is_complex())) return VarPtr();
    // Counted as the op the constructor would build and discard: automatic
    // flushes and module-boundary cuts are placed by this count, and they have
    // to fall where they fell. Without it every identity cast moved the later
    // cuts by one -- a DDPM UNet training step batched differently and ran
    // 3.6% slower at 32 MiB more peak memory.
    Op::number_of_created_ops++;
    return VarPtr(x);
}

UnaryOp::UnaryOp(Var* x, NanoString op) : x(x) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_type(OpType::element);
    ns = op;
    USER_CHECK(ns.is_unary() | ns.is_dtype());
    if (ns == ns_log1p) {
        // Complex log and ACL already support this same-device graph. Keep
        // that existing behavior where a precise log1p kernel is unavailable;
        // CPU/CUDA real inputs retain the dedicated, cancellation-safe kernel.
        const auto backend = query_dispatch_context({x}).backend;
        if (x->dtype().is_complex() || backend == "acl" || backend == "acl_legacy") {
            forward(make_unary(make_binary(make_number(1, x), x, ns_add), ns_log));
            return;
        }
    }
    // `bitwise_not` has no meaning for a float, and without this the mistake is
    // only noticed by g++: the generated kernel reaches a raw `~x` and answers
    // "wrong type argument to bit-complement", quoting a line of the template
    // (`index_t xi = i;`) that has nothing to do with it, inside a 994-character
    // compiler dump that never says "dtype". BinaryOp already guards the bitwise
    // binaries this way; the unary one was missed.
    if (ns == ns_bitwise_not)
        USER_CHECK(x->dtype().is_int() || x->dtype().is_bool())
            << "Unary op 'bitwise_not' requires an integer or boolean dtype, but got x:"
            >> x->dtype().to_cstring()
            << "(bitwise operations are not defined for floating-point or complex types).";
    if (ns == ns_imag)
        USER_CHECK(x->dtype().is_complex())
            << "Unary op 'imag' takes a complex Var, but got x:" >> x->dtype().to_cstring();
    if (ns == ns_as_imag)
        USER_CHECK(x->dtype() == ns_float32 || x->dtype() == ns_float64)
            << "Unary op 'as_imag' takes a float32 or float64 Var, but got x:"
            >> x->dtype().to_cstring();
    NanoString dtype;
    if (ns == x->dtype() || (ns == ns_conj && !x->dtype().is_complex())) {
        forward(x);
        return;
    }
    if (ns.is_dtype()) {
        dtype = ns;
        ns = ns_cast;
    } else 
        dtype = unary_dtype_infer(ns, x->ns);
    {
        NanoVector axes;
        vector<VarPtr> sources;
        if (storage_layout_operands({x}, axes, sources)) {
            StorageLayoutRewriteScope rewrite_scope;
            if (!storage_layout_records_grad({x})) {
                auto result = make_unary(sources[0], ns == ns_cast ? dtype : ns);
                forward(storage_view_transpose(result, axes));
                return;
            }
            StorageLayoutForwardScope scope;
            layout_value = storage_view_transpose(
                make_unary(sources[0], ns == ns_cast ? dtype : ns), axes);
            set_type(OpType::other);
        }
    }
    y = create_output(nullptr, dtype);
    if (!layout_value && ns == ns_cast && x->dtype() == ns_bfloat16 && dtype == ns_float32
            && x->shape.size() > 0 && x->num >= 262144 && x->is_contiguous()
            && query_dispatch_context({x}).backend == "cpu") {
        fast_cpu_bf16_to_fp32 = true;
        set_type(OpType::other);
        set_flag(OpFlags::_cuda, 0);
    }
    y->set_flag(VarFlags::_is_scalar, x->flag(VarFlags::_is_scalar));
    y->set_flag(VarFlags::_is_constant, x->flag(VarFlags::_is_constant));
    if (x->flag(VarFlags::_placement_published))
        y->set_flag(VarFlags::_placement_published);
    bool bin = ns.get(NanoString::_no_need_back_in);
    bool bout = ns.get(NanoString::_no_need_back_out);
    if (bin || bout) {
        set_flag(OpFlags::_manual_set_vnbb);
        if (!runtime_flag_no_grad() && !y->is_stop_grad() && !x->is_stop_grad()) {
            if (!bin) {
                x->set_flag(VarFlags::_needed_by_backward);
            }
            if (!bout) {
                y->set_flag(VarFlags::_needed_by_backward);
            }
        }
    }
}

VarPtr UnaryOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (layout_value && v_index >= 1) return nullptr;
    if (x->dtype().is_complex()) {
        // Complex autograd (verified vs real torch 2.12): only the linear / conjugate
        // unaries are implemented. Others return nullptr (loud no-grad, never silent-wrong).
        if (ns == ns_cast && y->dtype().is_float())
            return make_unary(dout, x->dtype());  // d(real-cast z) -> real dout + 0j
        if (ns == ns_cast && y->dtype().is_complex())
            // complex64<->complex128 precision cast: linear (a coordinate-wise
            // real/imag width change), so the adjoint is just casting the
            // incoming cotangent back to x's own width -- same shape as the
            // real float32<->float64 cast backward below (ns_cast, !is_complex
            // branch), generalized to complex.
            return make_unary(dout, x->dtype());
        if (ns == ns_negative) return make_unary(dout, ns_negative);  // d(-z) -> -dout
        if (ns == ns_conj) return make_unary(dout, ns_conj);          // d(conj z) -> conj(dout)
        if (ns == ns_imag) return make_unary(dout, ns_as_imag);       // d(Im z) -> 0 + dout*i
        if (ns == ns_abs) {
            // |z| backward (torch): grad_z = dout * z/|z|  (out == |z|, dout is real),
            // and 0 at z == 0, where z/|z| would be 0/0 = NaN: divide by 1 there.
            auto at_zero = make_binary(out, make_number(0, out), ns_equal);
            auto denom = make_ternary(at_zero, make_number(1, out), out);
            auto zoverabs = make_binary(x, denom, ns_divide);  // complex z / float |z|
            return make_binary(dout, zoverabs, ns_multiply);  // float dout * complex -> complex
        }
        // holomorphic unaries: grad = dout * conj(f'(z))  (verified vs real torch 2.12)
        if (ns == ns_exp)   // f' = exp(z) = out
            return make_binary(dout, make_unary(out, ns_conj), ns_multiply);
        if (ns == ns_log)   // f' = 1/z  ->  dout / conj(z)
            return make_binary(dout, make_unary(x, ns_conj), ns_divide);
        if (ns == ns_sqrt) {  // f' = 1/(2 sqrt z)  ->  dout / (2 conj(out))
            auto c = make_unary(out, ns_conj);
            auto two = make_number(2, dout);
            return make_binary(dout, make_binary(c, two, ns_multiply), ns_divide);
        }
        if (ns == ns_sin) {  // f' = cos z
            auto cs = make_unary(x, ns_cos);
            return make_binary(dout, make_unary(cs, ns_conj), ns_multiply);
        }
        if (ns == ns_cos) {  // f' = -sin z
            auto sn = make_unary(x, ns_sin);
            auto m = make_binary(dout, make_unary(sn, ns_conj), ns_multiply);
            return make_unary(m, ns_negative);
        }
        return nullptr;
    }
    if (!x->is_float()) return nullptr;
    // x -> x*i: the real part of conj(i)*dout, i.e. Im dout.
    if (ns == ns_as_imag) return make_unary(dout, ns_imag);
    if (ns == ns_cast) return make_unary(dout, x->dtype());
    if (ns == ns_negative) return make_unary(dout, ns);
    // conj is self-adjoint: d/dx conj(x) carries dout back through conj. For real
    // x (is_float, reaches here) conj is identity so this is just dout; complex x
    // is filtered out above by the !is_float guard (complex grad deferred).
    if (ns == ns_conj) return make_unary(dout, ns_conj);
    if (ns == ns_abs) {
        // Three ways, not two. `x >= 0 ? dout : -dout` puts zero in the
        // positive branch and hands it a gradient of 1, where torch and the
        // minimum-norm subgradient both give 0. It is not only a convention:
        // an L1 penalty exists to hold weights at exactly zero, and a gradient
        // of 1 there pushes them off it, which is the property L1 was chosen
        // for. `-0.0 >= 0` is also true, so the old form gave +1 for negative
        // zero as well.
        auto zeros = make_number(0, x);
        auto neg = make_unary(dout, ns_negative);
        auto no_grad = make_number(0, dout);
        auto below = make_binary(x, zeros, ns_less);
        auto above = make_binary(x, zeros, ns_greater);
        auto negative_side = make_ternary(below, neg, no_grad);
        auto result = make_ternary(above, dout, negative_side);
        if (autograd_policy.preserve_requires_grad_on_assignment && current_grad_create_graph()) {
            auto never = make_binary(x, x, ns_less);
            result = make_ternary(never, x, result);
        }
        return result;
    }
    if (ns == ns_log)
        return make_binary(dout, x, ns_divide);
    if (ns == ns_log1p) {
        auto one = make_number(1, x);
        auto denominator = make_binary(x, one, ns_add);
        return make_binary(dout, denominator, ns_divide);
    }
    if (ns == ns_log2) {
        auto ln2 = special_gradient_coefficient(0.693147180559945309417232121458176568, x);
        auto r = make_binary(dout, make_binary(x, ln2, ns_multiply), ns_divide);
        return (r->dtype() != x->dtype()) ? make_unary(r, x->dtype()) : r;
    }
    if (ns == ns_exp)
        return make_binary(dout, y, ns_multiply);
    if (ns == ns_expm1) {
        // `exp` is in white_ops and widens float16/bfloat16 to float32 unless
        // amp_keep_white is set; cast the gradient back to x->dtype().
        auto r = make_binary(dout, make_unary(x, ns_exp), ns_multiply);
        return (r->dtype() != x->dtype()) ? make_unary(r, x->dtype()) : r;
    }
    if (ns == ns_exp2) {
        auto ln2 = special_gradient_coefficient(0.693147180559945309417232121458176568, x);
        auto r = make_binary(make_binary(dout, y, ns_multiply), ln2, ns_multiply);
        return (r->dtype() != x->dtype()) ? make_unary(r, x->dtype()) : r;
    }
    if (ns == ns_sqrt){
        auto two = make_number(2, x);
        auto twoy = make_binary(two, y, ns_multiply);
        return make_binary(dout, twoy, ns_divide);
    }
    if (ns == ns_rsqrt) {
        // d/dx rsqrt(x) = -0.5 * out^3. Compute half-precision backward in
        // float32 so small inputs (e.g. fp16 x=1e-6 -> out=1000) do not
        // overflow out^3 before scaling by dout.
        bool low_precision = x->dtype() == ns_float16 || x->dtype() == ns_bfloat16;
        VarPtr r;
        {
            ScopedUnaryDisableAmp amp_guard(low_precision);
            VarPtr val = low_precision ? make_unary(y, ns_float32) : VarPtr(y);
            VarPtr inc = low_precision ? make_unary(dout, ns_float32) : VarPtr(dout);
            auto neg_half = make_number(-0.5, val);
            r = make_binary(neg_half, inc, ns_multiply);
            r = make_binary(r, val, ns_multiply);
            r = make_binary(r, val, ns_multiply);
            r = make_binary(r, val, ns_multiply);
        }
        return low_precision ? make_unary(r, x->dtype()) : r;
    }
    // dsin(x) = cos(x)
    if (ns == ns_sin)
        return make_binary(dout, make_unary(x, ns_cos), ns_multiply);
    // dcos(x) = -sin(x)
    if (ns == ns_cos)
        return make_binary(dout, make_unary(make_unary(x, ns_sin), ns_negative), ns_multiply);
    // dtan(x) = 1/cos^2(x)
    if (ns == ns_tan) {
        auto one = make_number(1, x);
        auto cosx = make_unary(x, ns_cos);
        auto cos2x = make_binary(cosx, cosx, ns_multiply);
        return make_binary(dout, cos2x, ns_divide);
    }
    // dasin(x) = 1/sqrt(1-x^2)
    if (ns == ns_asin) {
        auto one = make_number(1, x);
        auto x2 = make_binary(x, x, ns_multiply);
        x2 = make_binary(one, x2, ns_subtract);
        x2 = make_unary(x2, ns_sqrt);
        return make_binary(dout, x2, ns_divide);
    }
    // dacos(x) = -1/sqrt(1-x^2)
    if (ns == ns_acos) {
        auto one = make_number(1, x);
        auto x2 = make_binary(x, x, ns_multiply);
        x2 = make_binary(one, x2, ns_subtract);
        x2 = make_unary(x2, ns_sqrt);
        return make_unary(make_binary(dout, x2, ns_divide), ns_negative);
    }
    // datan(x) = 1/(x^2+1)
    if (ns == ns_atan) {
        auto one = make_number(1, x);
        auto x2 = make_binary(x, x, ns_multiply);
        x2 = make_binary(one, x2, ns_add);
        return make_binary(dout, x2, ns_divide);
    }

    // dsinh(x) = cosh(x)
    if (ns == ns_sinh)
        return make_binary(dout, make_unary(x, ns_cosh), ns_multiply);
    // dcosh(x) = sinh(x)
    if (ns == ns_cosh)
        return make_binary(dout, make_unary(x, ns_sinh), ns_multiply);
    // Differentiate the saved, rounded output. Recomputing cosh(x) both
    // changes the low-precision derivative and overflows for saturated FP16
    // inputs. CPU low-precision kernels use FP32 opmath; CUDA follows the
    // low-precision scalar arithmetic at each operation. The ordinary graph
    // through out preserves higher-order derivatives on both backends.
    if (ns == ns_tanh) {
        bool low_precision = x->dtype() == ns_float16 || x->dtype() == ns_bfloat16;
        bool promote = low_precision && execution_backend() == BackendId::Cpu;
        VarPtr value = promote ? make_unary(out, ns_float32) : VarPtr(out);
        VarPtr incoming = promote ? make_unary(dout, ns_float32) : VarPtr(dout);
        auto square = make_binary(value, value, ns_multiply);
        auto factor = make_binary(make_number(1, value), square, ns_subtract);
        auto result = make_binary(incoming, factor, ns_multiply);
        return promote ? make_unary(result, x->dtype()) : result;
    }

    // dasinh(x) = 1/sqrt(x^2+1); scale by max(|x|, 1) to avoid x^2 overflow.
    if (ns == ns_asinh) {
        auto one = make_number(1, x);
        if (!x->dtype().is_complex()) {
            auto ax = make_unary(x, ns_abs);
            auto m = make_binary(ax, one, ns_maximum);
            auto rx = make_binary(ax, m, ns_divide);
            auto r1 = make_binary(one, m, ns_divide);
            auto s = make_binary(
                make_binary(rx, rx, ns_multiply),
                make_binary(r1, r1, ns_multiply),
                ns_add);
            auto denom = make_binary(m, make_unary(s, ns_sqrt), ns_multiply);
            return make_binary(dout, denom, ns_divide);
        }
        auto x2 = make_binary(x, x, ns_multiply);
        x2 = make_binary(x2, one, ns_add);
        x2 = make_unary(x2, ns_sqrt);
        return make_binary(dout, x2, ns_divide);
    }
    // dacosh(x) = 1/sqrt(x^2-1)
    if (ns == ns_acosh) {
        auto one = make_number(1, x);
        auto x2 = make_binary(x, x, ns_multiply);
        x2 = make_binary(x2, one, ns_subtract);
        x2 = make_unary(x2, ns_sqrt);
        return make_binary(dout, x2, ns_divide);
    }
    // datanh(x) = 1/(1-x^2)
    if (ns == ns_atanh) {
        auto one = make_number(1, x);
        auto x2 = make_binary(x, x, ns_multiply);
        x2 = make_binary(one, x2, ns_subtract);
        return make_binary(dout, x2, ns_divide);
    }
    // drelu(x) = (relu(x) > 0), read from the output: `y > 0` exactly when
    // `x > 0`, and the output is what the next layer keeps anyway, so the
    // input is not held for this (see `no_need_back_in`).
    if (ns == ns_relu) {
        auto zero = make_number(0, y);
        auto le_zero = make_binary(y, zero, ns_less_equal);
        auto masked = make_number(0, dout);
        if (autograd_policy.preserve_requires_grad_on_assignment && current_grad_create_graph()) {
            // A comparison has no VJP. Keep a zero edge to the saved output
            // for double backward, without multiplying NaN or infinity by 0.
            auto never = make_binary(y, y, ns_less);
            masked = make_ternary(never, y, masked);
        }
        return make_ternary(le_zero, masked, dout);
    }
    // dsigmoid(x) = sigmoid(x) - sigmoid(x)^2
    if (ns == ns_sigmoid) {
        if (x->dtype() == ns_float32 || x->dtype() == ns_float64) {
            // Preserve the rounded-output ATen order in strict kernels:
            // dout * (1 - out) * out. Subtracting a rounded out*out from
            // out loses relative precision near positive saturation.
            auto one = make_number(1, out);
            auto r = make_binary(one, out, ns_subtract);
            r = make_binary(dout, r, ns_multiply);
            return make_binary(r, out, ns_multiply);
        }
        // Lower-precision paths are left unchanged by this FP32/FP64 fix.
        auto r = make_binary(out, out, ns_multiply);
        r = make_binary(out, r, ns_subtract);
        return make_binary(dout, r, ns_multiply);
    }
    // derf(x) = e^(-x^2)*2/sqrt(pi)
    if (ns == ns_erf) {
        auto two_div_sqrt_pi = special_gradient_coefficient(2/1.7724538509055159, x);
        auto two = make_number(2, x);
        auto x2 = make_binary(x, x, ns_multiply);
        x2 = make_unary(x2, ns_negative);
        auto r = make_unary(x2, ns_exp);
        r = make_binary(r, two_div_sqrt_pi, ns_multiply);
        return make_binary(dout, r, ns_multiply);
    }
    // derfinv(x) = sqrt(pi) / 2 * exp(erfinv(x)^2)
    if (ns == ns_erfinv) {
        auto sqrt_pi_div_two = special_gradient_coefficient(1.7724538509055159/2, x);
        auto y2 = make_binary(y, y, ns_multiply);
        auto r = make_unary(y2, ns_exp);
        r = make_binary(r, sqrt_pi_div_two, ns_multiply);
        return make_binary(dout, r, ns_multiply);
    }
    return nullptr;
}

void UnaryOp::infer_shape() {
    if (layout_value) {
        if (_inputs.size() == 1) add_inputs(vector<Var*>{layout_value.ptr});
        y->set_shape(layout_value->shape);
        y->storage_strides = layout_value->storage_strides;
        ASSERT(y->dtype() == layout_value->dtype())
            << "Layout propagation changed unary output dtype";
        y->share_with(layout_value);
        return;
    }
    y->set_shape(x->shape);
}

void UnaryOp::run() {
    if (fast_cpu_bf16_to_fp32) {
        ASSERT(x->is_contiguous() && y->is_contiguous());
        const int64 n = x->num;
        if (n <= 0) return;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(x->mem_ptr);
        uint32_t* dst = reinterpret_cast<uint32_t*>(y->mem_ptr);
        const int nthreads = n >= 262144 ? std::min<int>(16, std::max<int>(1, int(n / 131072))) : 1;
        if (nthreads <= 1) {
            for (int64 i = 0; i < n; ++i) dst[i] = uint32_t(src[i]) << 16;
        } else {
            struct ThreadJoinGuard {
                vector<std::thread>& threads;
                ~ThreadJoinGuard() {
                    for (auto& w : threads)
                        if (w.joinable()) w.join();
                }
            };
            vector<std::thread> workers;
            workers.reserve(nthreads - 1);
            ThreadJoinGuard guard{workers};
            const int64 chunk = (n + nthreads - 1) / nthreads;
            for (int t = 1; t < nthreads; ++t) {
                const int64 start = t * chunk;
                const int64 end = std::min(n, start + chunk);
                if (start < end) {
                    workers.emplace_back([src, dst, start, end]() {
                        for (int64 i = start; i < end; ++i) dst[i] = uint32_t(src[i]) << 16;
                    });
                }
            }
            const int64 end0 = std::min(n, chunk);
            for (int64 i = 0; i < end0; ++i) dst[i] = uint32_t(src[i]) << 16;
        }
        return;
    }
    ASSERT(layout_value && y->mem_ptr == layout_value->mem_ptr);
}

void UnaryOp::jit_prepare(JK& jk) {
    if (layout_value || fast_cpu_bf16_to_fp32) return;
    bool strided = !x->is_contiguous();
    jk << "«Tx:" << x->dtype()
        << "«Ty:" << y->dtype()
        << "«OP:" << ns
        << "«DIM=" << JK::hex(x->shape.size())
        << "«XSTRIDED=" << JK::hex(strided);
    // Only when it is read, so a contiguous operand keeps the key it had.
    if (strided) jk << "«XSMASK=" << JK::hex(x->stride_pattern());
}

JT_DEFINE_NODE_POOL(UnaryOp)

} // jittor
