// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <cstring>
#include <limits>
#include "core/var.h"
#include "ops/binary_op.h"
#include "ops/layout_propagation.h"
#include "ops/broadcast_to_op.h"
#include "ops/unary_op.h"
#include "ops/op_register.h"
#include "ops/composite/array_op.h"
#include "ops/rocm_rotary_fusion.h"
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "mem/allocator.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/tensor_placement.h"
#endif

namespace jittor {

bool current_grad_create_graph();
Op* backward_grad_fn(Var*);
static inline bool direct_backward_leaf(Var* v) {
    return !backward_grad_fn(v)
        && !(v->flag(VarFlags::_had_backward_producer) && !v->is_stop_grad()
             && !v->flag(VarFlags::_requires_grad_disabled));
}
static inline bool grad_seed_requires_grad(Var* v) {
    if (!v || v->is_stop_grad() || v->flag(VarFlags::_requires_grad_disabled)) return false;
    if (v->autograd_alias && v->autograd_alias->requires_grad()) return true;
    if (!v->input() && !v->flag(VarFlags::_explicit_requires_grad)) return false;
    if (!v->input()) return false;
    for (auto& edge : v->input()->_inputs) {
        if (edge.reverse().index >= 0 && grad_seed_requires_grad(edge.node->var())) return true;
    }
    return false;
}

DECLARE_RUNTIME_FLAG(bool, no_grad);

// Kernel template: binary_op.jit.cc
static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
static auto make_broadcast_to = op_constructor<VarPtr, Var*, Var*, NanoVector>("broadcast_to");
static auto make_broadcast_to_shape = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
static auto make_number = op_constructor<VarPtr, float, Var*>("number");

unordered_set<string> binary_ops = {
    /**
    Computes ``x^y``, element-wise. 

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(pow, __pow__)
    "pow",

    /**
    Returns the element-wise maximum of ``x`` and ``y``. 

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    "maximum",

    /**
    Returns the element-wise minimum of ``x`` and ``y``. 

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    "minimum",

    /**
    Element-wise adds ``x`` and ``y`` and returns a new Var. 
    
    This operation is equivalent to ``x + y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(add, __add__)
    "add",

    /**
    Element-wise subtract ``y`` from ``x`` and returns a new Var.

    This operation is equivalent to ``x - y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(subtract, __sub__, sub)
    "subtract",

    /**
    Element-wise muliplies ``x`` with ``y`` and returns a new Var.

    This operation is equivalent to ``x * y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(multiply, __mul__, mul)
    "multiply",

    /**
    Element-wise divide ``x`` by ``y`` and returns a new Var.

    This operation is equivalent to ``x / y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

    ----------------

    Example-1::
        >>> a = jt.empty((3,), dtype=jt.int32)
        >>> a
        jt.Var([707406378 707406378 707406378], dtype=int32)
        >>> b = jt.empty((3,), dtype=jt.int32)
        >>> b
        jt.Var([674510453 171649398 538976288], dtype=int32)
        >>> jt.divide(a, b)
        jt.Var([1.0487701 4.1212287 1.3125001], dtype=float32)
        >>> a / b
        jt.Var([1.0487701 4.1212287 1.3125001], dtype=float32)

    .. note ::
    returns float value even if the dtype of input Vars are both integers.
    @see jt.ops.floor_divide() for floor division.
     */
    // @pybind(divide, __truediv__, div)
    "divide",

    /**
    Element-wise divide ``x`` by ``y`` and returns the floor of the result.

    This operation is equivalent to ``x // y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

    ----------------

    Example-1::
        >>> a = jt.randint(1, 10, (3,), dtype=jt.int32)
        >>> a
        jt.Var([9 2 7], dtype=int32)
        >>> b = jt.randint(1, 10, (3,), dtype=jt.int32)
        >>> b
        jt.Var([6 4 6], dtype=int32)
        >>> jt.floor_divide(a, b)
        jt.Var([1 0 1], dtype=int32)
        >>> a // b
        jt.Var([1 0 1], dtype=int32)
     */
    // @pybind(floor_divide, __floordiv__)
    "floor_divide",

    /**
    Returns the element-wise remainder of division.

    This operation is equivalent to ``x % y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

    ----------------

    Example-1::
        >>> a = jt.rand(3)
        >>> a
        jt.Var([0.3989529  0.20159635 0.22973768], dtype=float32)
        >>> b = jt.rand(3)
        >>> b
        jt.Var([0.20121202 0.7704864  0.5654395 ], dtype=float32)
        >>> jt.mod(a, b)
        jt.Var([0.19774088 0.20159635 0.22973768], dtype=float32)
        >>> a % b
        jt.Var([0.19774088 0.20159635 0.22973768], dtype=float32)
     */
    // @pybind(mod, __mod__)
    "mod",

    /**
    Returns the element-wise truncated remainder of division (C ``fmod``).

    The result has the sign of ``x`` and magnitude below ``|y|``: it is
    ``x - trunc(x / y) * y`` computed exactly, where :func:`mod` (``%``) uses
    the floored quotient and takes the sign of ``y``. A finite ``x`` over an
    infinite ``y`` is ``x``; ``y == 0`` gives NaN for floats.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

    ----------------

    Example-1::
        >>> jt.fmod(jt.array([-3.0, 3.0]), 2.0)
        jt.Var([-1.  1.], dtype=float32)
        >>> jt.array([-3.0, 3.0]) % 2.0
        jt.Var([1. 1.], dtype=float32)
     */
    // @pybind(fmod)
    "fmod",

    /**
    Returns ``x < y`` element-wise.

    This operation is equivalent to ``x < y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(less, __lt__)
    "less",

    /**
    Returns ``x <= y`` element-wise.

    This operation is equivalent to ``x <= y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(less_equal, __le__)
    "less_equal",

    /**
    Returns ``x > y`` element-wise.

    This operation is equivalent to ``x > y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(greater, __gt__)
    "greater",

    /**
    Returns ``x >= y`` element-wise.
    
    This operation is equivalent to ``x >= y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(greater_equal, __ge__)
    "greater_equal",

    /**
    Returns ``x == y`` element-wise.

    This operation is equivalent to ``x == y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(equal, __eq__)
    "equal",

    /**
    Returns ``x != y`` element-wise.

    This operation is equivalent to ``x != y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var.

    * [in] y: the second input, a python number or jt.Var.

     */
    // @pybind(not_equal, __ne__)
    "not_equal",

    /**
    Shifts the bits of ``x`` to the left by ``y``. 

    Bits are shifted to the left by appending ``y`` 0s at the right of ``x``.
    This operation is equivalent to ``x << y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var (int32 or int64).

    * [in] y: the second input, a python number or jt.Var (int32 or int64).

    ----------------

    Example-1::
        >>> a = jt.randint(0, 10, shape=(3,))
        >>> a
        jt.Var([7 6 7], dtype=int32)
        >>> b = jt.randint(0, 10, shape=(3,))
        >>> b
        jt.Var([3 9 8], dtype=int32)
        >>> jt.left_shift(a, b)
        jt.Var([  56 3072 1792], dtype=int32)
        >>> a << b
        jt.Var([  56 3072 1792], dtype=int32)
     */
    // @pybind(left_shift, __lshift__)
    "left_shift",

    /**
    Shifts the bits of ``x`` to the right by ``y``. 

    This operation is equivalent to ``x >> y``.

    ----------------

    * [in] x: the first input,  a python number or jt.Var (int32 or int64).

    * [in] y: the second input, a python number or jt.Var (int32 or int64).

    ----------------

    Example-1::
        >>> a = jt.randint(0, 1024, shape=(3,))
        >>> a
        jt.Var([439 113  92], dtype=int32)
        >>> b = jt.randint(0, 10, shape=(3,))
        >>> b
        jt.Var([6 8 4], dtype=int32)
        >>> jt.right_shift(a, b)
        jt.Var([6 0 5], dtype=int32)
     */
    // @pybind(right_shift, __rshift__)
    "right_shift",

    /**
    Returns the element-wise logical AND of the inputs. 

    ----------------

    * [in] x: the first input, jt.Var.

    * [in] y: the second input, jt.Var.

     */
    "logical_and",

    /**
    Returns the element-wise logical OR of the inputs. 

    ----------------

    * [in] x: the first input, jt.Var.

    * [in] y: the second input, jt.Var.

     */
    "logical_or",

    /**
    Returns the element-wise logical XOR of the inputs. 

    ----------------

    * [in] x: the first input, jt.Var.

    * [in] y: the second input, jt.Var.

     */
    "logical_xor",

    /**
    Computes the bitwise AND of x and y.

    ----------------

    * [in] x: the first input, jt.Var (integal or boolean).

    * [in] y: the second input, jt.Var (integal or boolean).

     */
    // @pybind(bitwise_and, __and__)
    "bitwise_and",

    /**
    Computes the bitwise OR of x and y.

    ----------------

    * [in] x: the first input, jt.Var (integal or boolean).

    * [in] y: the second input, jt.Var (integal or boolean).

     */
    // @pybind(bitwise_or, __or__)
    "bitwise_or",

    /**
    Computes the bitwise XOR of x and y.

    ----------------

    * [in] x: the first input, jt.Var (integal or boolean).

    * [in] y: the second input, jt.Var (integal or boolean).

     */
    // @pybind(bitwise_xor, __xor__)
    "bitwise_xor",

    /** Computes elementwise two-argument arctangent atan2(x, y). */
    "atan2",

    /** Computes elementwise Euclidean hypotenuse sqrt(x^2 + y^2) without overflow. */
    "hypot",

    /** Copies the sign of y onto the magnitude of x elementwise. */
    "copysign",

    /** Computes log(exp(x) + exp(y)) stably elementwise. */
    "logaddexp",

    /** Computes x * log(y) with 0 when x == 0 and y is not NaN. */
    "xlogy",
};

// Only the side that is actually short of the result shape gets a
// BroadcastToOp. `BroadcastToOp(x, y, {})` answers `need_broadcast` itself and
// forwards its input when the answer is no -- and when the other operand's
// shape is known, a dynamic one still needing the op. So building it for an
// operand that already has the result shape constructs an op purely to throw
// it away, and one operand is always in that position for the commonest
// broadcasts there are: `x * 0.5`, `x + bias`, `x * mask`.
static Var* unwrap_scalar_broadcast(Var* s) {
    if (!s) return nullptr;
    if (s->num == 1) return s;
    Op* p = s->input();
    if (p && p->type() == OpType::broadcast && p->_inputs.size() == 1
            && p->input(0) && p->input(0)->num == 1) {
        return p->input(0);
    }
    return nullptr;
}

static bool is_material_or_view(Var* u) {
    if (!u) return false;
    if (u->is_finished()) return true;
    Op* p = u->input();
    return p && p->is_storage_view();
}

// Push a small-factor broadcast (2x..4x) through a pending cheap elementwise
// producer whose inputs are already materialized/views or scalar constants
// (e.g. `(1.0 - wx) * feat` where `wx` is `(N, 1)` and `feat` is `(N, 2)`).
// Without this, `BroadcastToOp` turns `(N, 1) -> (N, 2)` into a storage view
// (`OpType::other`), which forces `1.0 - wx` to launch its own kernel instead
// of fusing into the consumer kernel.
static VarPtr push_small_broadcast(Var* v, Var* target) {
    if (v->is_meta != target->is_meta) return VarPtr();
    if (!v || !target || v->num <= 1 || target->num <= v->num) return VarPtr();
    if (target->num > v->num * 4) return VarPtr();
    if (v->is_finished() || v->flag(VarFlags::_stop_fuse) || v->autograd_alias)
        return VarPtr();
    if (!v->dtype().is_float()) return VarPtr();
    if (v->shape.size() != target->shape.size()) return VarPtr();
    for (size_t i = 0; i < v->shape.size(); ++i) {
        if (v->shape[i] != target->shape[i] && v->shape[i] != 1) return VarPtr();
    }
    Op* prod = v->input();
    if (!prod || prod->outputs().size() != 1) return VarPtr();
    if (prod->is_op(op_ids::binary()) && prod->_inputs.size() == 2
            && (prod->ns == ns_add || prod->ns == ns_subtract || prod->ns == ns_multiply)) {
        Var* a = prod->input(0);
        Var* b = prod->input(1);
        if (!a || !b || a->num < 0 || b->num < 0) return VarPtr();
        if (a->dtype() != v->dtype() || b->dtype() != v->dtype()) return VarPtr();
        Var* sc_a = unwrap_scalar_broadcast(a);
        Var* sc_b = unwrap_scalar_broadcast(b);
        if (sc_a && is_material_or_view(b)) {
            return make_binary(
                make_broadcast_to(sc_a, target, {}),
                make_broadcast_to(b, target, {}),
                prod->ns);
        }
        if (sc_b && is_material_or_view(a)) {
            return make_binary(
                make_broadcast_to(a, target, {}),
                make_broadcast_to(sc_b, target, {}),
                prod->ns);
        }
    } else if (prod->is_op(op_ids::unary()) && prod->_inputs.size() == 1
            && (prod->ns == ns_negative || prod->ns == ns_abs)) {
        Var* u = prod->input(0);
        if (u && u->num > 0 && u->dtype() == v->dtype() && is_material_or_view(u)) {
            return make_unary(make_broadcast_to(u, target, {}), prod->ns);
        }
    }
    return VarPtr();
}

static bool static_broadcast_shape(const Var* x, const Var* y, NanoVector& out_shape) {
    if (x->num < 0 || y->num < 0 || x->is_meta != y->is_meta) return false;
    size_t rx = x->shape.size(), ry = y->shape.size();
    size_t r = std::max(rx, ry);
    if (r == 0) return false;
    out_shape.clear();
    for (size_t i = 0; i < r; ++i) {
        int64 dx = (i + rx >= r) ? x->shape[i + rx - r] : 1;
        int64 dy = (i + ry >= r) ? y->shape[i + ry - r] : 1;
        if (dx <= 0 || dy <= 0 || (dx != dy && dx != 1 && dy != 1)) return false;
        out_shape.push_back(std::max(dx, dy));
    }
    return true;
}

namespace {
thread_local bool in_binary_dynamic_broadcast = false;
struct BinaryDynamicBroadcastScope {
    bool prev;
    BinaryDynamicBroadcastScope() : prev(in_binary_dynamic_broadcast) {
        in_binary_dynamic_broadcast = true;
    }
    ~BinaryDynamicBroadcastScope() {
        in_binary_dynamic_broadcast = prev;
    }
};

inline bool binary_var_is_dynamic(const Var* v) noexcept {
    return v && v->has_dynamic_shape();
}
} // namespace

static VarPtr broadcast_binary(Var* x, Var* y, NanoString op) {
    VarPtr xh, yh;
    Var* xp = x;
    Var* yp = y;
    NanoVector bshape;
    bool have_bshape = false;
    const bool x_dyn = binary_var_is_dynamic(x);
    const bool y_dyn = binary_var_is_dynamic(y);
    if (y_dyn || BroadcastToOp::need_broadcast(x, y->shape)) {
        xh = push_small_broadcast(x, y);
        if (!xh) {
            have_bshape = static_broadcast_shape(x, y, bshape);
            xh = have_bshape ? make_broadcast_to_shape(x, bshape, {}) : make_broadcast_to(x, y, {});
        }
        xp = xh;
    }
    if (x_dyn || BroadcastToOp::need_broadcast(y, x->shape)) {
        yh = push_small_broadcast(y, x);
        if (!yh) {
            if (!have_bshape) have_bshape = static_broadcast_shape(x, y, bshape);
            yh = have_bshape ? make_broadcast_to_shape(y, bshape, {}) : make_broadcast_to(y, x, {});
        }
        yp = yh;
    }
    if (x_dyn || y_dyn) {
        BinaryDynamicBroadcastScope scope;
        return make_binary(xp, yp, op);
    }
    return make_binary(xp, yp, op);
}

// `ArrayOp(PyObject*)` stages a Python float as float32, and a Python complex
// as complex64, which is what `jt.array(0.5)` and every single-precision
// operand should see. In torch a Python number is a weak double, though: the
// result dtype is already right (a scalar does not take part in promotion), so
// the defect is only in the value -- against a float64 or complex128 operand it
// carries 24 mantissa bits where 53 are available (`z ** 1.2345678901234567`
// was off by 2e-8 on a complex128 `z`). Rebuild the constant from the exact
// double(s) when promotion asks for double precision; `make_binary` re-enters
// with the wide scalar and the rest of the constructor runs unchanged.
static VarPtr widen_python_float_operand(Var* value, Var* other, NanoString op) {
    if (!value->flag(VarFlags::_python_number) || value->shape.size() != 0
            || (value->dtype() != ns_float32 && value->dtype() != ns_complex64))
        return nullptr;
    Op* producer = value->input();
    if (!producer || !producer->is_op(op_ids::array())) return nullptr;
    auto* array = static_cast<ArrayOp*>(producer);
    if (!array->has_python_float && !array->has_python_complex) return nullptr;
    bool xs = value->flag(VarFlags::_is_scalar);
    bool ys = other->flag(VarFlags::_is_scalar);
    // A comparison answers bool; ask add for the type its operands are
    // compared at, the same way the complex path above does.
    NanoString target = binary_dtype_infer(op, value->ns, other->ns, xs, ys);
    if (target == ns_bool)
        target = binary_dtype_infer(ns_add, value->ns, other->ns, xs, ys);
    VarPtr rebuilt;
    if (array->has_python_complex) {
        if (target != ns_complex128) return nullptr;
        double exact[2] = {array->python_float, array->python_imag};
        rebuilt = make_array(exact, {}, ns_complex128);
    } else {
        // A float64 constant goes exactly into a complex128 operation too.
        if (target != ns_float64 && target != ns_complex128) return nullptr;
        double exact = array->python_float;
        rebuilt = make_array(&exact, {}, ns_float64);
    }
    rebuilt->set_flag(VarFlags::_python_number);
    rebuilt->set_stop_grad();
    return rebuilt;
}

#if defined(IS_CUDA) && !defined(IS_COREX)
DECLARE_FLAG(int, amp_reg);

namespace {
inline int cmp_op_id(NanoString op) {
    if (op == ns_equal) return 0;
    if (op == ns_not_equal) return 1;
    if (op == ns_less) return 2;
    if (op == ns_less_equal) return 3;
    if (op == ns_greater) return 4;
    if (op == ns_greater_equal) return 5;
    return -1;
}

inline int cmp_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    return -1;
}

inline VarPtr alloc_eager_bool_var(const NanoVector& shape, int dev_id, bool is_scalar) {
    Var* v = new Var(shape, ns_bool);
    v->liveness.forward.own();
    v->liveness.backward.own();
    v->liveness.pending.own();
    VarPtr vp;
    vp.ptr = v;
    if (is_scalar) vp->set_flag(VarFlags::_is_scalar, 1);
    Device dev{BackendId::Cuda, dev_id};
    Allocator* alloc = get_allocator(dev, false);
    Allocation buf(alloc, vp->size);
    adopt_var_allocation(vp.ptr, buf);
    vp->placement = TensorPlacement(dev);
    vp->device_id = dev_id;
    vp->set_flag(VarFlags::_stop_fuse, 1);
    vp->set_flag(VarFlags::_placement_published);
    vp->set_stop_grad();
    vp->flags.set(NodeFlags::_finished);
    return vp;
}

inline bool extract_host_array_scalar(Var* v, double& out_val, bool& is_int) {
    if (v->is_finished() || v->num != 1 || v->shape.size() != 0) return false;
    Op* in_op = v->input();
    if (!in_op || !in_op->is_op(op_ids::array())) return false;
    auto* arr = static_cast<ArrayOp*>(in_op);
    if (!arr->host_value_known()) return false;
    NanoString dt = v->dtype();
    is_int = dt.is_int() || dt.is_bool();
    if (dt == ns_float32) out_val = static_cast<double>(*arr->ptr<float32>());
    else if (dt == ns_float64) out_val = static_cast<double>(*arr->ptr<float64>());
    else if (dt == ns_int32) out_val = static_cast<double>(*arr->ptr<int32>());
    else if (dt == ns_int64) {
        int64 iv = *arr->ptr<int64>();
        if (iv < -9007199254740992LL || iv > 9007199254740992LL) return false;
        out_val = static_cast<double>(iv);
    } else if (dt == ns_bool) out_val = *arr->ptr<bool>() ? 1.0 : 0.0;
    else return false;
    return std::isfinite(out_val);
}

inline VarPtr try_eager_cuda_compare(Var* x, Var* y, NanoString op) {
    int op_id = cmp_op_id(op);
    if (op_id < 0) return VarPtr();
    if (graph_capture_active() || state_capture_active() || amp_reg != 0
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda)
        return VarPtr();
    if (!x->mem_ptr || !x->is_finished() || !x->allocator || !x->allocator->is_cuda()
            || !x->is_contiguous() || x->flag(VarFlags::_kept)
            || x->storage_offset_bytes != 0 || x->device_id < 0 || x->num <= 0)
        return VarPtr();
    int dt_id = cmp_dtype_id(x->dtype());
    if (dt_id < 0) return VarPtr();
    int dev_id = x->device_id;

    // Fast path 1: tensor <op> host scalar (e.g. `x > 0`, `x != 0`)
    double sval = 0.0;
    bool s_is_int = false;
    if (extract_host_array_scalar(y, sval, s_is_int)) {
        if (dt_id >= 3 && !s_is_int) return VarPtr();
        ExecutorEntryScope entry;
        if (dev_id != current_device()) set_current_device(dev_id);
        backend_compute_stream_acquire();
        VarPtr out = alloc_eager_bool_var(x->shape, dev_id, x->shape.size() == 0);
        cuda_fast_compare_scalar(x->mem_ptr, sval, static_cast<uint8_t*>(out->mem_ptr),
                                 x->num, op_id, dt_id);
        if (dev_id < 64) backend_compute_stream_release(1ull << dev_id);
        return out;
    }

    // Fast path 2: same-shape same-dtype contiguous CUDA tensor <op> tensor
    if (y->mem_ptr && y->is_finished() && y->allocator && y->allocator->is_cuda()
            && y->is_contiguous() && !y->flag(VarFlags::_kept)
            && y->storage_offset_bytes == 0 && y->device_id == dev_id
            && y->dtype() == x->dtype() && y->shape == x->shape) {
        ExecutorEntryScope entry;
        if (dev_id != current_device()) set_current_device(dev_id);
        backend_compute_stream_acquire();
        VarPtr out = alloc_eager_bool_var(x->shape, dev_id, x->shape.size() == 0);
        cuda_fast_compare(x->mem_ptr, y->mem_ptr, static_cast<uint8_t*>(out->mem_ptr),
                          x->num, op_id, dt_id);
        if (dev_id < 64) backend_compute_stream_release(1ull << dev_id);
        return out;
    }
    return VarPtr();
}
} // namespace
#endif

VarPtr BinaryOp::forward_before_construct(Var* x, Var* y, NanoString op) {
    if (op == ns_add) {
        if (auto fused = try_rocm_rotary_mix(x, y)) return fused;
    }
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (VarPtr eager = try_eager_cuda_compare(x, y, op))
        return eager;
#endif
    if (VarPtr wide = widen_python_float_operand(x, y, op))
        return make_binary(wide, y, op);
    if (VarPtr wide = widen_python_float_operand(y, x, op))
        return make_binary(x, wide, op);
    // The constructor's shape walk, deciding only whether it broadcasts. A
    // mismatch is the constructor's to report, with its message.
    const bool any_dyn = binary_var_is_dynamic(x) || binary_var_is_dynamic(y);
    if (any_dyn) {
        if (!in_binary_dynamic_broadcast && x != y)
            return broadcast_binary(x, y, op);
        return VarPtr();
    }
    auto xdim = x->shape.size();
    auto ydim = y->shape.size();
    bool need_broadcast = xdim != ydim;
    for (size_t i=0; i<xdim && i<ydim; i++) {
        auto xshape = x->shape[xdim-i-1];
        auto yshape = y->shape[ydim-i-1];
        if ((xshape == 1 || yshape == 1) && (xshape != yshape)) {
            need_broadcast = true;
            continue;
        }
        if (xshape != yshape) return VarPtr();
    }
    if (!need_broadcast) return VarPtr();
    return broadcast_binary(x, y, op);
}

BinaryOp::BinaryOp(Var* x, Var* y, NanoString op) : x(x), y(y) {
    const bool any_dyn = binary_var_is_dynamic(x) || binary_var_is_dynamic(y);
    if (any_dyn) {
        if (!in_binary_dynamic_broadcast && x != y) {
            forward(broadcast_binary(x, y, op));
            return;
        }
    } else {
        auto xdim = x->shape.size();
        auto ydim = y->shape.size();
        bool need_broadcast = xdim != ydim;
        for (size_t i=0; i<xdim && i<ydim; i++) {
            auto xshape = x->shape[xdim-i-1];
            auto yshape = y->shape[ydim-i-1];
            if ((xshape == 1 || yshape == 1) && (xshape != yshape)) {
                need_broadcast = true;
                continue;
            }
            auto out_dim = std::max(xdim, ydim) - i - 1;
            USER_SHAPE_CHECKop(xshape,==,yshape) << "Shape not match for binary op '" >> op.to_cstring()
                >> "' at dim " >> out_dim >> " (from right: -" >> (i + 1) >> "): x:" >> x->to_string()
                >> ", y:" >> y->to_string() << "(conflicting sizes " >> xshape >> " vs " >> yshape
                >> "; broadcasting requires matching dims or one of them to be 1).";
        }
        if (need_broadcast) {
            // Reached only when the op is constructed directly: the op maker asks
            // `forward_before_construct` first, which takes this branch without
            // building the op at all.
            forward(broadcast_binary(x, y, op));
            return;
        }
    }
    if (!any_dyn) {
        NanoVector axes;
        vector<VarPtr> sources;
        if (storage_layout_operands({x, y}, axes, sources)) {
            StorageLayoutRewriteScope rewrite_scope;
            if (!storage_layout_records_grad({x, y})) {
                forward(storage_view_transpose(make_binary(sources[0], sources[1], op), axes));
                return;
            }
            // Keep the real logical input identities for grad(). Internal
            // transpose aliases are forward implementation details: .data
            // may replace x/y's allocation after forward has finished.
            StorageLayoutForwardScope scope;
            layout_value = storage_view_transpose(
                make_binary(sources[0], sources[1], op), axes);
        }
    }

    // Complex C++ operators are width-specific. Promoting only the output
    // leaves c64*f64 computing in c64 (and c64+c128 cannot compile at all).
    // Cast operands through the differentiable unary path before arithmetic.
    // Use add's promotion for comparisons too: their output dtype is bool,
    // but their operands must still be compared at the common complex width.
    if (x->dtype() != y->dtype() &&
        (x->dtype().is_complex() || y->dtype().is_complex())) {
        auto dtype = binary_dtype_infer(ns_add, x->ns, y->ns,
            x->flag(VarFlags::_is_scalar), y->flag(VarFlags::_is_scalar));
        auto xp = make_unary(x, dtype);
        auto yp = make_unary(y, dtype);
        auto zp = make_binary(xp, yp, op);
        forward(zp);
        return;
    }

    #ifdef IS_ACL
    if (x->dtype() != y->dtype()) {
        auto dtype = binary_dtype_infer(ns_add, x->ns, y->ns, 0, 0);
        auto xp = make_unary(x, dtype);
        auto yp = make_unary(y, dtype);
        auto zp = make_binary(xp, yp, op);
        forward(zp);
        return;
    }
    #endif

    if (!op.is_float() && x->dtype().is_int() && y->dtype().is_int()) {
        if ((op == ns_less || op == ns_less_equal || op == ns_greater
                || op == ns_greater_equal || op == ns_equal || op == ns_not_equal)
                && (x->dtype().is_unsigned() != y->dtype().is_unsigned())) {
            // Exact mixed signed/unsigned integer comparison without C++
            // usual-arithmetic conversion wrapping negative signed values.
            if (x->dtype().dsize() < 8 && y->dtype().dsize() < 8) {
                auto xp = make_unary(x, ns_int64);
                auto yp = make_unary(y, ns_int64);
                forward(make_binary(xp, yp, op));
                return;
            }
            bool x_signed = !x->dtype().is_unsigned();
            VarPtr s = x_signed ? (x->dtype() == ns_int64 ? VarPtr(x) : make_unary(x, ns_int64))
                                : (y->dtype() == ns_int64 ? VarPtr(y) : make_unary(y, ns_int64));
            VarPtr u = x_signed ? (y->dtype() == ns_uint64 ? VarPtr(y) : make_unary(y, ns_uint64))
                                : (x->dtype() == ns_uint64 ? VarPtr(x) : make_unary(x, ns_uint64));
            NanoString eff_op = op;
            if (!x_signed) {
                if (op == ns_less) eff_op = ns_greater;
                else if (op == ns_less_equal) eff_op = ns_greater_equal;
                else if (op == ns_greater) eff_op = ns_less;
                else if (op == ns_greater_equal) eff_op = ns_less_equal;
            }
            VarPtr s_neg = make_binary(s, make_number(0, s), ns_less);
            VarPtr u_cmp = make_binary(make_unary(s, ns_uint64), u, eff_op);
            VarPtr res;
            if (eff_op == ns_less || eff_op == ns_less_equal || eff_op == ns_not_equal) {
                res = make_binary(s_neg, u_cmp, ns_logical_or);
            } else {
                res = make_binary(make_unary(s_neg, ns_logical_not), u_cmp, ns_logical_and);
            }
            forward(res);
            return;
        }
        auto ztype = binary_dtype_infer(op, x->ns, y->ns,
            x->flag(VarFlags::_is_scalar), y->flag(VarFlags::_is_scalar));
        if (ztype.is_float()) {
            // The only way an integer pair promotes out of the integer types
            // is the uint64-with-signed fallback (see int_dtype_promote), and
            // then the kernel has to actually compute in float64. `add` and
            // friends expand to a bare C++ `x + y` on the *operands'* types,
            // so uint64 arithmetic would wrap first and only the wrapped
            // result would be converted -- `uint64(1) + int64(-2)` would read
            // 1.8e19 instead of -1. Cast the inputs, rather than teaching
            // every expansion in type/common_op_type.cc to cast, which would
            // rewrite the generated source of every binary op in the tree.
            auto xp = make_unary(x, ztype);
            auto yp = make_unary(y, ztype);
            auto zp = make_binary(xp, yp, op);
            forward(zp);
            return;
        }
    }

    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_type(layout_value ? OpType::other : OpType::element);
    ns = op;
    USER_CHECK(ns.is_binary()) << "binary requires a binary operation, got" << ns;
    // Bitwise/shift ops are only defined for integer/boolean dtypes. On a float input the
    // generated kernel hits a raw C++ "invalid operands ... to binary operator&" g++ wall
    // (the user never sees the word "dtype"). Guard early with a clear message instead.
    if (ns==ns_bitwise_and || ns==ns_bitwise_or || ns==ns_bitwise_xor ||
        ns==ns_left_shift || ns==ns_right_shift) {
        bool x_ok = x->dtype().is_int() || x->dtype().is_bool();
        bool y_ok = y->dtype().is_int() || y->dtype().is_bool();
        USER_CHECK(x_ok && y_ok) << "Binary op '" >> op.to_cstring() >>
            "' requires integer or boolean dtypes, but got x:" >> x->dtype().to_cstring() <<
            "y:" >> y->dtype().to_cstring() <<
            "(bitwise/shift ops are not defined for floating-point or complex types).";
    }
    // Complex numbers have no order, so there is no kernel to generate: the
    // build used to fail inside the compiler. torch.maximum/minimum reject
    // complex inputs the same way.
    if (ns==ns_maximum || ns==ns_minimum) {
        USER_CHECK(!x->dtype().is_complex() && !y->dtype().is_complex())
            << "Binary op '" >> op.to_cstring() >> "' is not defined for complex dtypes, but got x:"
            >> x->dtype().to_cstring() << "y:" >> y->dtype().to_cstring()
            << "(complex numbers have no order; compare abs() or the real part instead).";
    }
    z = create_output(x->shape, binary_dtype_infer(op, x->ns, y->ns, x->flag(VarFlags::_is_scalar), y->flag(VarFlags::_is_scalar)));
    bool is_comparison = ns==ns_less || ns==ns_less_equal ||
        ns==ns_greater || ns==ns_greater_equal ||
        ns==ns_equal || ns==ns_not_equal;
    bool is_scalar_float32_add =
        (ns==ns_add || ns==ns_subtract) &&
        x->dtype() == ns_float32 && y->dtype() == ns_float32 &&
        (x->flag(VarFlags::_is_scalar) || y->flag(VarFlags::_is_scalar));
    if (is_comparison &&
        (x->dtype().is_float() || x->dtype().is_complex() ||
         y->dtype().is_float() || y->dtype().is_complex())) {
        // Comparisons must keep IEEE semantics whatever level the kernel is
        // built at. CPU kernel flags used to end in -Ofast, whose
        // -ffinite-math-only permits folding x==x to true even when x is NaN;
        // now they end in -O3, so on a default build this
        // option no longer changes the command. It stays because the flags are
        // decided elsewhere -- a cc_flags or kernel_flags carrying -Ofast
        // reaches here -- and an ordinary level appended last was measured to
        // restore IEEE comparisons while keeping the optimizations
        // comparison-heavy kernels expect. The cost is that it is part of the
        // JIT key, so comparison graphs compile as their own kernels.
        loop_options_t options = z->loop_options;
        options["FLAGS: -O3 "] = 1;
        z->loop_options = move(options);
    }
    if (is_scalar_float32_add) {
        // Scalar float32 arithmetic must not be reassociated or contracted across
        // an add/subtract chain: Torch and NumPy observe each float32 step.
        loop_options_t options = z->loop_options;
        options["FLAGS: -O3 "] = 1;
        z->loop_options = move(options);
    }
    bool bin = ns.get(NanoString::_no_need_back_in);
    bool bout = ns.get(NanoString::_no_need_back_out);
    const bool need_bwd = !runtime_flag_no_grad() && !z->is_stop_grad()
        && (!x->is_stop_grad() || !y->is_stop_grad());
    if (op == ns_divide) {
        set_flag(OpFlags::_manual_set_vnbb);
        if (need_bwd) {
            // dx = dout / y (or dout / conj(y));
            // dy = -dout * z / y (or -dout * conj(z) / conj(y)).
            // Neither branch reads x; dy reads both z and y.
            y->set_flag(VarFlags::_needed_by_backward);
            if (!y->is_stop_grad())
                z->set_flag(VarFlags::_needed_by_backward);
        }
    } else if (op == ns_copysign) {
        set_flag(OpFlags::_manual_set_vnbb);
        if (need_bwd && !x->is_stop_grad()) {
            // dx = where(x == 0, 0, dout * z / x); dy = 0.
            x->set_flag(VarFlags::_needed_by_backward);
            z->set_flag(VarFlags::_needed_by_backward);
        }
    } else if (bin || bout) {
        set_flag(OpFlags::_manual_set_vnbb);
        if (need_bwd) {
            if (!bin) {
                if (!(y->is_stop_grad() && op==ns_multiply))
                    x->set_flag(VarFlags::_needed_by_backward);
                if (!(x->is_stop_grad() && op==ns_multiply))
                    y->set_flag(VarFlags::_needed_by_backward);
            }
            if (!bout) {
                z->set_flag(VarFlags::_needed_by_backward);
            }
        }
    }
}

VarPtr dirty_clone_broadcast(Var* v) {
    Op* op = v->input();
    // dirty fix conv duplicated
    if (op && !v->is_finished() && v->shape.size() > 4 && op->type() == OpType::broadcast) {
        // A duplicate bypasses the node where higher-order gradients must
        // accumulate before its hook runs.
        if (v->grad_hook) return v;
        auto vp = op->duplicate();
        if (vp) {
            // TODO: loop options should be set to op, rather than var
            if (v->loop_options)
                vp->loop_options = v->loop_options;
            return vp;
        }
    }
    return v;
}

bool BinaryOp::saves_input_for_backward(int input_idx) const {
    if (input_idx < 0 || input_idx > 1) return false;
    auto needs_grad = [](const Var* v) {
        return v && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
    };
    const bool x_rg = needs_grad(x);
    const bool y_rg = needs_grad(y);
    if (!x_rg && !y_rg) return false;
    if (ns == ns_multiply)
        return input_idx == 0 ? y_rg : x_rg;
    if (ns == ns_divide)
        return input_idx == 0 ? y_rg : (x_rg || y_rg);
    if (ns == ns_mod || ns == ns_fmod)
        return y_rg;
    if (ns == ns_pow || ns == ns_maximum || ns == ns_minimum
            || ns == ns_atan2 || ns == ns_logaddexp || ns == ns_xlogy)
        return true;
    if (ns == ns_hypot)
        return input_idx == 0 ? x_rg : y_rg;
    if (ns == ns_copysign)
        return input_idx == 0 ? x_rg : false;
    return false;
}

namespace {
struct ScopedBinaryDisableAmp {
    int prev;
    explicit ScopedBinaryDisableAmp(bool active) : prev(amp_reg) {
        if (active) amp_reg = 0;
    }
    ~ScopedBinaryDisableAmp() { amp_reg = prev; }
};
} // namespace

VarPtr BinaryOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (layout_value && v_index >= 2) return nullptr;
    if (ns == ns_add) return dout;
    if (ns == ns_subtract) {
        if (v_index == 0) 
            return dout;
        else
            return make_unary(dout, ns_negative);
    }
    if (ns == ns_multiply) {
        Var* other = (v_index == 0) ? y : x;
        if (!z->dtype().is_complex()) {
            auto grad = make_binary(
                dirty_clone_broadcast(other), dirty_clone_broadcast(dout), ns_multiply);
            if (grad->dtype() != v->dtype())
                grad = make_unary(grad, v->dtype());
            return grad;
        }
        // complex (verified vs real torch 2.12): grad_a = dout*conj(b), grad_b = dout*conj(a)
        auto co = make_unary(dirty_clone_broadcast(other), ns_conj);
        return make_binary(co, dirty_clone_broadcast(dout), ns_multiply);
    }
    if (ns == ns_divide) {
        if (!z->dtype().is_complex()) {
            if (v_index == 0)
                return make_binary(dout, y, ns_divide);
            else {
                // dy = -dz * (x / y) / y = -dz * z / y, avoiding y^2 overflow.
                auto ndz = make_unary(dout, ns_negative);
                auto ndzz = make_binary(ndz, z, ns_multiply);
                return make_binary(ndzz, y, ns_divide);
            }
        }
        // complex (verified vs real torch 2.12): grad_a = dout/conj(y),
        //   grad_b = -dout*conj(z)/conj(y)
        auto cy = make_unary(y, ns_conj);
        if (v_index == 0)
            return make_binary(dout, cy, ns_divide);
        else {
            auto ndz = make_unary(dout, ns_negative);
            auto cz = make_unary(z, ns_conj);
            auto ndzz = make_binary(ndz, cz, ns_multiply);
            return make_binary(ndzz, cy, ns_divide);
        }
    }
    if (ns == ns_mod) {
        // x - floor_divide(x, y) * y: the quotient is the same corrected one
        // the forward uses, not floor(x / y) of the rounded quotient.
        if (v_index == 0)
            return dout;
        else {
            auto a = make_binary(x, y, ns_floor_divide);
            return make_binary(dout, make_unary(a, ns_negative), ns_multiply);
        }
    }
    if (ns == ns_fmod) {
        // x - trunc(x / y) * y, with the exact truncated quotient
        // (x - fmod(x, y)) / y.
        if (v_index == 0)
            return dout;
        else {
            auto q = make_binary(make_binary(x, z, ns_subtract), y, ns_divide);
            return make_binary(dout, make_unary(q, ns_negative), ns_multiply);
        }
    }
    if (ns == ns_maximum || ns == ns_minimum) {
        auto zeros = make_number(0, dout);
        auto cond = make_binary(y, z, ns_equal);
        VarPtr result = v_index==1
            ? make_ternary(cond, dout, zeros)
            : make_ternary(cond, zeros, dout);
        if (current_grad_create_graph() && !grad_seed_requires_grad(dout))
            result->set_stop_grad();
        return result;
    }
    if (ns == ns_pow && z->dtype().is_complex()) {
        // z = x^y is holomorphic in both (principal branch), so each gradient
        // is dout * conj(f'), as for multiply/exp/log above. Where f' is a
        // 0 * inf the derivative is 0, as torch defines it: d/dx at y == 0
        // (x^-1 at a zero base), and d/dy at a zero base with y real and
        // >= 0 (0 * log 0).
        auto zeros = make_number(0, dout);
        if (v_index == 0) {
            int number = 1;
            auto ones = make_array(&number, {}, ns_int32);
            auto x_y_1 = make_binary(x, make_binary(y, ones, ns_subtract), ns_pow);
            auto d = make_binary(dout,
                make_unary(make_binary(y, x_y_1, ns_multiply), ns_conj), ns_multiply);
            auto y_is_0 = make_binary(y, make_number(0, y), ns_equal);
            return make_ternary(y_is_0, zeros, d);
        } else {
            auto d = make_binary(dout,
                make_unary(make_binary(z, make_unary(x, ns_log), ns_multiply), ns_conj),
                ns_multiply);
            NanoString real = y->dtype() == ns_complex64 ? ns_float32 : ns_float64;
            auto y_real = make_unary(y, real);
            auto y_imag = make_unary(y, ns_imag);
            auto x_is_0 = make_binary(x, make_number(0, x), ns_equal);
            auto y_real_nonneg = make_binary(
                make_binary(y_imag, make_number(0, y_imag), ns_equal),
                make_binary(y_real, make_number(0, y_real), ns_greater_equal),
                ns_bitwise_and);
            return make_ternary(make_binary(x_is_0, y_real_nonneg, ns_bitwise_and), zeros, d);
        }
    }
    if (ns == ns_pow) {
        if (v_index == 0) {
            struct ExtractedPyScalar {
                bool is_int = false;
                int64 ival = 0;
                double fval = 0.0;
            };
            auto try_extract_python_scalar = [](Var* var, ExtractedPyScalar& out_s) -> bool {
                Var* cur = var;
                NanoString cast_dt = ns_void;
                int cast_hops = 0;
                for (int depth = 0; depth < 6 && cur; ++depth) {
                    if (cur->flag(VarFlags::_python_number)) break;
                    if (cur->is_finished()) return false;
                    Op* prod = cur->input();
                    if (!prod) return false;
                    if (prod->is_op(op_ids::broadcast_to())) {
                        auto* bc = static_cast<BroadcastToOp*>(prod);
                        if (bc->inputs().size() != 1) return false;
                        cur = bc->x;
                        continue;
                    }
                    if (cast_hops < 1 && prod->is_op(op_ids::unary())) {
                        auto* uop = static_cast<UnaryOp*>(prod);
                        if (uop->ns != ns_cast) return false;
                        cast_dt = cur->dtype();
                        ++cast_hops;
                        cur = uop->x;
                        continue;
                    }
                    return false;
                }
                if (!cur || !cur->flag(VarFlags::_python_number)
                        || cur->num != 1 || cur->is_meta)
                    return false;
                Op* prod = cur->input();
                if (!prod || !prod->is_op(op_ids::array())) return false;
                auto* aop = static_cast<ArrayOp*>(prod);
                if (!aop->host_value_known()) return false;
                const NanoString dt = cur->dtype();
                ExtractedPyScalar raw{};
                if (dt == ns_int32) {
                    int64 v = static_cast<int64>(*aop->ptr<int32>());
                    raw = {true, v, static_cast<double>(v)};
                } else if (dt == ns_int64) {
                    int64 v = *aop->ptr<int64>();
                    raw = {true, v, static_cast<double>(v)};
                } else if (dt == ns_int16) {
                    int64 v = static_cast<int64>(*aop->ptr<int16>());
                    raw = {true, v, static_cast<double>(v)};
                } else if (dt == ns_int8) {
                    int64 v = static_cast<int64>(*aop->ptr<int8>());
                    raw = {true, v, static_cast<double>(v)};
                } else if (dt == ns_uint8) {
                    int64 v = static_cast<int64>(*aop->ptr<uint8>());
                    raw = {true, v, static_cast<double>(v)};
                } else if (dt == ns_float32) {
                    double fv = static_cast<double>(*aop->ptr<float32>());
                    if (!std::isfinite(fv)) return false;
                    raw = {false, 0, fv};
                } else if (dt == ns_float64) {
                    double fv = *aop->ptr<float64>();
                    if (!std::isfinite(fv)) return false;
                    raw = {false, 0, fv};
                } else {
                    return false;
                }
                if (cast_hops == 0 || cast_dt == dt) {
                    out_s = raw;
                    return true;
                }
                // Only accept demonstrably lossless casts (e.g. ACL's dtype-normalization
                // Cast(int32(2) -> float32)) so narrowed values never misclassify.
                if (cast_dt == ns_float32) {
                    if (raw.is_int) {
                        if (raw.ival < -(1LL << 24) || raw.ival > (1LL << 24)) return false;
                        out_s = {false, 0, static_cast<double>(static_cast<float32>(raw.ival))};
                        return true;
                    }
                    float32 fv = static_cast<float32>(raw.fval);
                    if (!std::isfinite(fv) || static_cast<double>(fv) != raw.fval) return false;
                    out_s = {false, 0, static_cast<double>(fv)};
                    return true;
                }
                if (cast_dt == ns_float64) {
                    if (raw.is_int && (raw.ival < -(1LL << 53) || raw.ival > (1LL << 53)))
                        return false;
                    out_s = {false, 0, raw.fval};
                    return true;
                }
                if (cast_dt == ns_int64 && raw.is_int) {
                    out_s = raw;
                    return true;
                }
                if (cast_dt == ns_float16 && raw.is_int && raw.ival >= -2048 && raw.ival <= 2048) {
                    out_s = {false, 0, static_cast<double>(raw.ival)};
                    return true;
                }
                if (cast_dt == ns_bfloat16 && raw.is_int && raw.ival >= -128 && raw.ival <= 128) {
                    out_s = {false, 0, static_cast<double>(raw.ival)};
                    return true;
                }
                return false;
            };
            auto make_safe_pow_y_minus_1 = [&](Var* base_x, Var* exp_y) -> VarPtr {
                const NanoString ydt = exp_y->dtype();
                if (ydt == ns_int8 || ydt == ns_int16 || ydt == ns_int32
                        || ydt == ns_uint8 || ydt == ns_uint16 || ydt == ns_uint32) {
                    // Explicitly widen exp_y to int64 before subtracting weak scalar 1,
                    // because int_binary_dtype preserves the non-scalar operand's dtype.
                    auto wide_y = make_unary(exp_y, ns_int64);
                    int64 one64 = 1;
                    auto ones = make_array(&one64, {}, ns_int64);
                    auto y_1 = make_binary(wide_y, ones, ns_subtract);
                    return make_binary(base_x, y_1, ns_pow);
                }
                if (ydt == ns_int64) {
                    // Guard INT64_MIN - 1 without signed overflow using a single pow
                    // node so no inactive INT64_MIN pow branch can emit 0*inf NaNs
                    // during higher-order differentiation. At exp == INT64_MIN,
                    // exp_y - 0 == -2^63 matches PyTorch 2.11's float64 contract.
                    int64 min64 = std::numeric_limits<int64>::min();
                    int64 zero64 = 0;
                    int64 one64 = 1;
                    auto y_is_min = make_binary(exp_y, make_array(&min64, {}, ns_int64), ns_equal);
                    auto step = make_ternary(
                        y_is_min,
                        make_array(&zero64, {}, ns_int64),
                        make_array(&one64, {}, ns_int64));
                    auto y_1 = make_binary(exp_y, step, ns_subtract);
                    return make_binary(base_x, y_1, ns_pow);
                }
                int number = 1;
                auto ones = make_array(&number, {}, ns_int32);
                auto y_1 = make_binary(exp_y, ones, ns_subtract);
                return make_binary(base_x, y_1, ns_pow);
            };
            ExtractedPyScalar exp_s;
            const bool y_non_diff = y->is_stop_grad() || y->flag(VarFlags::_requires_grad_disabled);
            if (y_non_diff && try_extract_python_scalar(y, exp_s)) {
                const bool is_zero = exp_s.is_int ? (exp_s.ival == 0) : (exp_s.fval == 0.0);
                const bool is_two = exp_s.is_int ? (exp_s.ival == 2) : (exp_s.fval == 2.0);
                const bool is_three = exp_s.is_int ? (exp_s.ival == 3) : (exp_s.fval == 3.0);
                if (is_zero)
                    return make_number(0, dout);
                if (is_two) {
                    auto d = make_binary(dout, y, ns_multiply);
                    return make_binary(d, x, ns_multiply);
                }
                if (is_three) {
                    auto d = make_binary(dout, y, ns_multiply);
                    // Preserve the original pow's wider compute dtype (e.g. native fp16->fp32)
                    // so x * x cannot overflow half precision before multiplying by small dout.
                    VarPtr x_sq_in = x;
                    if (z->dtype().is_float() && x->dtype().is_float()
                            && z->dtype().dsize() > x->dtype().dsize()) {
                        x_sq_in = make_unary(x, z->dtype());
                    }
                    auto x2 = make_binary(x_sq_in, x_sq_in, ns_multiply);
                    return make_binary(d, x2, ns_multiply);
                }
                // Note: exp == 1 intentionally falls through here (`d * x^0`) so
                // create_graph=True retains x in the graph (matching PyTorch 2.11).
                auto d = make_binary(dout, y, ns_multiply);
                VarPtr x_y_1;
                if (exp_s.is_int) {
                    if (exp_s.ival == std::numeric_limits<int64>::min()) {
                        // Matches PyTorch 2.11's float64 pow backward contract (-2^63 - 1 -> -2^63).
                        double ym1_f64 = -9223372036854775808.0;
                        auto ym1 = make_array(&ym1_f64, {}, ns_float64);
                        x_y_1 = make_binary(x, ym1, ns_pow);
                    } else {
                        int64 ym1_i64 = exp_s.ival - 1;
                        auto ym1 = make_array(&ym1_i64, {}, ns_int64);
                        x_y_1 = make_binary(x, ym1, ns_pow);
                    }
                } else {
                    x_y_1 = make_safe_pow_y_minus_1(x, y);
                }
                return make_binary(d, x_y_1, ns_multiply);
            }
            // dout * y * x^(y-1), with derivative 0 at y == 0 (avoiding 0 * 0^-1 = NaN).
            auto d = make_binary(dout, y, ns_multiply);
            auto y_is_0 = make_binary(y, make_number(0, y), ns_equal);
            auto safe_x = make_ternary(y_is_0, make_number(1, x), x);
            auto x_y_1 = make_safe_pow_y_minus_1(safe_x, y);
            auto grad_x = make_binary(d, x_y_1, ns_multiply);
            return make_ternary(y_is_0, make_number(0, grad_x), grad_x);
        } else {
            // dout * x^y * log(x), with derivative 0 at x == 0, y >= 0 (avoiding 0 * -inf = NaN).
            auto zeros = make_number(0, dout);
            auto x_is_0 = make_binary(x, make_number(0, x), ns_equal);
            auto y_nonneg = make_binary(y, make_number(0, y), ns_greater_equal);
            auto zero_case = make_binary(x_is_0, y_nonneg, ns_logical_and);
            auto safe_x = make_ternary(zero_case, make_number(1, x), x);
            auto log_x = make_unary(safe_x, ns_log);
            auto x_y_log_x = make_binary(z, log_x, ns_multiply);
            return make_ternary(zero_case, zeros, make_binary(dout, x_y_log_x, ns_multiply));
        }
    }
    if (ns == ns_atan2) {
        if (!v->is_float()) return nullptr;
        bool low_precision = z->dtype() == ns_float16 || z->dtype() == ns_bfloat16;
        NanoString work_dt = low_precision ? ns_float32 : z->dtype();
        VarPtr res;
        {
            ScopedBinaryDisableAmp amp_guard(low_precision);
            VarPtr xf = (x->dtype() != work_dt) ? make_unary(x, work_dt) : VarPtr(x);
            VarPtr yf = (y->dtype() != work_dt) ? make_unary(y, work_dt) : VarPtr(y);
            VarPtr df = (dout->dtype() != work_dt) ? make_unary(dout, work_dt) : VarPtr(dout);
            auto x2 = make_binary(xf, xf, ns_multiply);
            auto y2 = make_binary(yf, yf, ns_multiply);
            auto denom = make_binary(x2, y2, ns_add);
            auto zero = make_number(0, denom);
            auto denom_zero = make_binary(denom, zero, ns_equal);
            auto safe_denom = make_ternary(denom_zero, make_number(1, denom), denom);
            VarPtr num = (v_index == 0)
                ? make_binary(df, yf, ns_multiply)
                : make_binary(make_unary(df, ns_negative), xf, ns_multiply);
            res = make_ternary(denom_zero, zero, make_binary(num, safe_denom, ns_divide));
        }
        return (res->dtype() != v->dtype()) ? make_unary(res, v->dtype()) : res;
    }
    if (ns == ns_hypot) {
        if (!v->is_float()) return nullptr;
        bool low_precision = z->dtype() == ns_float16 || z->dtype() == ns_bfloat16;
        NanoString work_dt = low_precision ? ns_float32 : z->dtype();
        VarPtr res;
        {
            ScopedBinaryDisableAmp amp_guard(low_precision);
            VarPtr self_in = (v->dtype() != work_dt) ? make_unary(v, work_dt) : VarPtr(v);
            VarPtr out_f = (out->dtype() != work_dt) ? make_unary(out, work_dt) : VarPtr(out);
            VarPtr df = (dout->dtype() != work_dt) ? make_unary(dout, work_dt) : VarPtr(dout);
            auto zero = make_number(0, out_f);
            auto is_zero = make_binary(out_f, zero, ns_equal);
            auto safe_out = make_ternary(is_zero, make_number(1, out_f), out_f);
            auto ratio = make_binary(self_in, safe_out, ns_divide);
            res = make_ternary(is_zero, zero, make_binary(df, ratio, ns_multiply));
        }
        return (res->dtype() != v->dtype()) ? make_unary(res, v->dtype()) : res;
    }
    if (ns == ns_copysign) {
        if (v_index != 0 || !v->is_float()) return nullptr;
        bool low_precision = z->dtype() == ns_float16 || z->dtype() == ns_bfloat16;
        NanoString work_dt = low_precision ? ns_float32 : z->dtype();
        VarPtr res;
        {
            ScopedBinaryDisableAmp amp_guard(low_precision);
            VarPtr xf = (x->dtype() != work_dt) ? make_unary(x, work_dt) : VarPtr(x);
            VarPtr out_f = (out->dtype() != work_dt) ? make_unary(out, work_dt) : VarPtr(out);
            VarPtr df = (dout->dtype() != work_dt) ? make_unary(dout, work_dt) : VarPtr(dout);
            auto zero = make_number(0, xf);
            auto x_is_zero = make_binary(xf, zero, ns_equal);
            auto safe_x = make_ternary(x_is_zero, make_number(1, xf), xf);
            auto ratio = make_binary(out_f, safe_x, ns_divide);
            res = make_ternary(x_is_zero, zero, make_binary(df, ratio, ns_multiply));
        }
        return (res->dtype() != v->dtype()) ? make_unary(res, v->dtype()) : res;
    }
    if (ns == ns_logaddexp) {
        if (!v->is_float()) return nullptr;
        bool low_precision = z->dtype() == ns_float16 || z->dtype() == ns_bfloat16;
        NanoString work_dt = low_precision ? ns_float32 : z->dtype();
        VarPtr res;
        {
            ScopedBinaryDisableAmp amp_guard(low_precision);
            VarPtr xf = (x->dtype() != work_dt) ? make_unary(x, work_dt) : VarPtr(x);
            VarPtr yf = (y->dtype() != work_dt) ? make_unary(y, work_dt) : VarPtr(y);
            VarPtr df = (dout->dtype() != work_dt) ? make_unary(dout, work_dt) : VarPtr(dout);
            auto diff = (v_index == 0)
                ? make_binary(xf, yf, ns_subtract)
                : make_binary(yf, xf, ns_subtract);
            auto sig = make_unary(diff, ns_sigmoid);
            res = make_binary(df, sig, ns_multiply);
        }
        return (res->dtype() != v->dtype()) ? make_unary(res, v->dtype()) : res;
    }
    if (ns == ns_xlogy) {
        if (!v->is_float()) return nullptr;
        bool low_precision = z->dtype() == ns_float16 || z->dtype() == ns_bfloat16;
        NanoString work_dt = low_precision ? ns_float32 : z->dtype();
        VarPtr res;
        {
            ScopedBinaryDisableAmp amp_guard(low_precision);
            VarPtr xf = (x->dtype() != work_dt) ? make_unary(x, work_dt) : VarPtr(x);
            VarPtr yf = (y->dtype() != work_dt) ? make_unary(y, work_dt) : VarPtr(y);
            VarPtr df = (dout->dtype() != work_dt) ? make_unary(dout, work_dt) : VarPtr(dout);
            if (v_index == 0) {
                auto zero = make_number(0, xf);
                auto x_zero = make_binary(xf, zero, ns_equal);
                auto y_le_zero = make_binary(yf, zero, ns_less_equal);
                auto zero_case = make_binary(x_zero, y_le_zero, ns_logical_and);
                auto safe_y = make_ternary(zero_case, make_number(1, yf), yf);
                res = make_ternary(zero_case, zero, make_binary(df, safe_y, ns_xlogy));
            } else {
                res = make_binary(df, make_binary(xf, yf, ns_divide), ns_multiply);
            }
        }
        return (res->dtype() != v->dtype()) ? make_unary(res, v->dtype()) : res;
    }
    return nullptr;
}

void BinaryOp::infer_shape() {
    if (layout_value) {
        ASSERT(z->dtype() == layout_value->dtype())
            << "Layout propagation changed binary output dtype";
        if (_inputs.size() == 2) add_inputs(vector<Var*>{layout_value.ptr});
        z->set_shape(layout_value->shape);
        z->storage_strides = layout_value->storage_strides;
        z->share_with(layout_value);
        return;
    }
    // Construction inserts explicit broadcasts. Their data-dependent extent
    // may become concrete later, before this elementwise node is executed.
    z->set_shape(x->shape);
}

void BinaryOp::run() {
    // The native entry is only the alias boundary. The forward dependency
    // executed the real elementwise layout kernel on its declared device.
    ASSERT(layout_value && z->mem_ptr == layout_value->mem_ptr);
}

void BinaryOp::jit_prepare(JK& jk) {
    if (layout_value) return; // Forward math ran in the existing layout graph.
    bool xs = !x->is_contiguous(), ys = !y->is_contiguous();
    jk << "«Tx:" << x->dtype()
        << "«Ty:" << y->dtype()
        << "«Tz:" << z->dtype()
        << "«OP:" << ns
        << "«DIM=" << JK::hex(z->shape.size())
        << "«XSTRIDED=" << JK::hex(xs)
        << "«YSTRIDED=" << JK::hex(ys);
    // Only when read, so a contiguous operand keeps the key it had.
    if (xs) jk << "«XSMASK=" << JK::hex(x->stride_pattern());
    if (ys) jk << "«YSMASK=" << JK::hex(y->stride_pattern());
}

JT_DEFINE_NODE_POOL(BinaryOp)

} // jittor
