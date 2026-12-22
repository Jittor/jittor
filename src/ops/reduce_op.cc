// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <cmath>
#include <limits>
#include "core/var.h"
#include "ops/reduce_op.h"
#include "ops/unary_op.h"
#include "ops/op_register.h"
#include "core/executor.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#ifdef IS_ACL
#include "acl_runtime.h"
#endif

namespace jittor {

// Kernel template: reduce_op.jit.cc
static auto make_broadcast_to = op_constructor<VarPtr, Var*, Var*, uint, uint>("broadcast_to");
static auto make_broadcast_to_var = op_constructor<VarPtr, Var*, Var*, NanoVector>("broadcast_to");
static auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
static auto make_reduce2 = op_constructor<VarPtr, Var*, NanoString, uint, uint>("reduce");
static auto make_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
static auto make_number = op_constructor<VarPtr, float, Var*>("number");
static auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");

unordered_set<string> reduce_ops = {
    /**
    Returns the maximum elements in the input.

    ----------------

    * [in] x:       the input jt.Var.

    * [in] dim or dims:     int or tuples of ints (optional). If specified, reduce along the given the dimension(s).

    * [in] keepdims: bool (optional). Whether the output has ``dim`` retained or not. Defaults to be False.

    ----------------

    Example-1::
        >>> x = jt.randint(10, shape=(2, 3))
        >>> x
        jt.Var([[4 1 2]
         [0 2 4]], dtype=int32)
        >>> jt.max(x)
        jt.Var([4], dtype=int32)
        >>> x.max()
        jt.Var([4], dtype=int32)
        >>> x.max(dim=1)
        jt.Var([4 4], dtype=int32)
        >>> x.max(dim=1, keepdims=True)
        jt.Var([[4]
         [4]], dtype=int32)
     */
    // @pybind(max, reduce_maximum)
    "maximum", 

    /**
    Returns the minimum elements in the input.

    ----------------

    * [in] x:       the input jt.Var.

    * [in] dim or dims:     int or tuples of ints (optional). If specified, reduce along the given the dimension(s).

    * [in] keepdims: bool (optional). Whether the output has ``dim`` retained or not. Defaults to be False.

    ----------------

    Example-1::
        >>> x = jt.randint(10, shape=(2, 3))
        >>> x
        jt.Var([[4 1 2]
         [0 2 4]], dtype=int32)
        >>> jt.min(x)
        jt.Var([0], dtype=int32)
        >>> x.min()
        jt.Var([0], dtype=int32)
        >>> x.min(dim=1)
        jt.Var([1 0], dtype=int32)
        >>> x.min(dim=1, keepdims=True)
        jt.Var([[1]
         [0]], dtype=int32)
     */
    // @pybind(min, reduce_minimum)
    "minimum", 

    /**
    Returns the sum of the input.

    ----------------

    * [in] x:       the input jt.Var.

    * [in] dim or dims:     int or tuples of ints (optional). If specified, reduce along the given the dimension(s).

    * [in] keepdims: bool (optional). Whether the output has ``dim`` retained or not. Defaults to be False.

    ----------------

    Example-1::
        >>> x = jt.randint(10, shape=(2, 3))
        >>> x
        jt.Var([[4 1 2]
         [0 2 4]], dtype=int32)
        >>> jt.sum(x)
        jt.Var([13], dtype=int32)
        >>> x.sum()
        jt.Var([13], dtype=int32)
        >>> x.sum(dim=1)
        jt.Var([7 6], dtype=int32)
        >>> x.sum(dim=1, keepdims=True)
        jt.Var([[7]
         [6]], dtype=int32)
     */
    // @pybind(sum, reduce_add)
    "add",

    /**
    Returns the product of all the elements in the input.

    ----------------

    * [in] x:       the input jt.Var.

    * [in] dim or dims:     int or tuples of ints (optional). If specified, reduce along the given the dimension(s).

    * [in] keepdims: bool (optional). Whether the output has ``dim`` retained or not. Defaults to be False.

    ----------------

    Example-1::
        >>> x = jt.randint(10, shape=(2, 3))
        >>> x
        jt.Var([[7 5 5]
         [5 7 5]], dtype=int32)
        >>> jt.prod(x)
        jt.Var([30625], dtype=int32)
        >>> x.prod()
        jt.Var([30625], dtype=int32)
        >>> x.prod(dim=1)
        jt.Var([175 175], dtype=int32)
        >>> x.prod(dim=1, keepdims=True)
        jt.Var([[175]
         [175]], dtype=int32)
     */
    // @pybind(prod, product, reduce_multiply)
    "multiply", 

    /**
    Tests if all elements in input evaluate to True.

    ----------------

    * [in] x:       the input jt.Var.

    * [in] dim or dims:     int or tuples of ints (optional). If specified, reduce along the given the dimension(s).

    * [in] keepdims: bool (optional). Whether the output has ``dim`` retained or not. Defaults to be False.

    ----------------

    Example-1::
        >>> x = jt.randint(2, shape=(2, 3))
        >>> x
        jt.Var([[1 1 1]
         [0 1 0]], dtype=int32)
        >>> jt.all_(x)
        jt.Var([False], dtype=int32)
        >>> x.all_()
        jt.Var([False], dtype=int32)
        >>> x.all_(dim=1)
        jt.Var([True False], dtype=int32)
        >>> x.all_(dim=1, keepdims=True)
        jt.Var([[True]
         [False]], dtype=int32)
     */
    // @pybind(reduce_logical_and, all_)
    "logical_and", 

    /**
    Tests if any elements in input evaluate to True.

    ----------------

    * [in] x:       the input jt.Var.

    * [in] dim or dims:     int or tuples of ints (optional). If specified, reduce along the given the dimension(s).

    * [in] keepdims: bool (optional). Whether the output has ``dim`` retained or not. Defaults to be False.

    ----------------

    Example-1::
        >>> x = jt.randint(2, shape=(2, 3))
        >>> x
        jt.Var([[1 0 1]
         [0 0 0]], dtype=int32)
        >>> jt.any_(x)
        jt.Var([True], dtype=int32)
        >>> x.any_()
        jt.Var([True], dtype=int32)
        >>> x.any_(dim=1)
        jt.Var([True False], dtype=int32)
        >>> x.any_(dim=1, keepdims=True)
        jt.Var([[True]
         [False]], dtype=int32)
     */
    // @pybind(reduce_logical_or, any_)
    "logical_or", 
    "logical_xor", 
    "bitwise_and", 
    "bitwise_or", 
    "bitwise_xor",

    /**
    Returns the mean value of the input.

    ----------------

    * [in] x:       the input jt.Var.

    * [in] dim or dims:     int or tuples of ints (optional). If specified, reduce along the given the dimension(s).

    * [in] keepdims: bool (optional). Whether the output has ``dim`` retained or not. Defaults to be False.

    ----------------

    Example-1::
        >>> x = jt.randint(10, shape=(2, 3))
        >>> x
        jt.Var([[9 4 4]
         [1 9 6]], dtype=int32)
        >>> jt.mean(x)
        jt.Var([5.5000005], dtype=float32)
        >>> x.mean()
        jt.Var([5.5000005], dtype=float32)
        >>> x.mean(dim=1)
        jt.Var([5.666667  5.3333335], dtype=float32)
        >>> x.mean(dim=1, keepdims=True)
        jt.Var([[5.666667 ]
         [5.3333335]], dtype=float32)
     */
    // @pybind(mean)
    "mean",
};

EXTERN_LIB int amp_reg;

// Matches the precompiled CUDA ReduceLastdim / ReduceStrided `ns_mean` kernels
// in exec_runner.cc so eligible contiguous CUDA fp32/fp16/bf16 means run as a
// single overflow-safe kernel instead of lowering to `sum(x) / count`.
static bool can_use_cuda_fast_mean(
    Var* x,
    uint reduce_mask,
    NanoString y_dtype
) {
    const BackendId target_backend = construction_target_backend(x);
    if (target_backend == BackendId::Acl) {
        // ACL ReduceOpRunner executes ns_mean natively via aclnnMean in a
        // single kernel instead of lowering to sum + array(N) + broadcast + div.
        if (x->num <= 0 || reduce_mask == 0) return false;
        const NanoString x_dt = x->dtype();
        if (y_dtype != x_dt) return false;
        if (x_dt != ns_float32 && x_dt != ns_float16 && x_dt != ns_bfloat16) return false;
#ifdef IS_ACL
        if (x_dt == ns_bfloat16 && !acl_soc_supports_bfloat16()) return false;
#endif
        const int rank = (int)x->shape.size();
        if (rank <= 0 || rank > 8) return false;
        for (int i = 0; i < rank; ++i) {
            if (x->shape[i] <= 0) return false;
        }
        return true;
    }
    if (target_backend != BackendId::Cuda) return false;
    if (!x->is_contiguous() || x->num <= 0 || reduce_mask == 0) return false;
    const NanoString x_dt = x->dtype();
    if (y_dtype != x_dt) return false;
    if (x_dt != ns_float32 && x_dt != ns_float16 && x_dt != ns_bfloat16) return false;
    const int rank = (int)x->shape.size();
    if (rank <= 0 || rank > 30) return false;
    for (int i = 0; i < rank; ++i) {
        if (x->shape[i] <= 0) return false;
    }
    auto is_standalone_src = [](Var* v) -> bool {
        return v && (v->is_finished() || (v->input() && v->input()->type_id() == op_ids::array()));
    };
    bool is_16f_src = (x_dt == ns_float16 || x_dt == ns_bfloat16);
    bool src_ready = is_standalone_src(x);
    if (!src_ready && x_dt == ns_float32 && x->input() && x->input()->type_id() == op_ids::unary()) {
        auto* uop = static_cast<UnaryOp*>(x->input());
        if (uop->ns == ns_cast && uop->x
                && (uop->x->dtype() == ns_float16 || uop->x->dtype() == ns_bfloat16)
                && uop->x->is_contiguous() && is_standalone_src(uop->x)) {
            src_ready = true;
        }
    }
    if (!src_ready) return false;
    int first_red = -1, last_red = -1;
    for (int i = 0; i < rank; ++i) {
        if (((reduce_mask >> i) & 1u) && x->shape[i] != 1) {
            if (first_red < 0) first_red = i;
            last_red = i;
        }
    }
    if (first_red >= 0) {
        bool contiguous_block = true;
        for (int i = first_red; i <= last_red; ++i) {
            if (!((reduce_mask >> i) & 1u) && x->shape[i] != 1) {
                contiguous_block = false;
                break;
            }
        }
        if (!contiguous_block) return false;
        int64_t outer = 1, dim_size = 1, inner = 1;
        for (int i = 0; i < first_red; ++i) outer *= x->shape[i];
        for (int i = first_red; i <= last_red; ++i) dim_size *= x->shape[i];
        for (int i = last_red + 1; i < rank; ++i) inner *= x->shape[i];
        if (inner > 1) {
            const int64_t col_tiles = outer * ((inner + 31) >> 5);
            return (col_tiles >= 16 || dim_size <= 8192)
                || (is_16f_src && col_tiles >= 4 && dim_size <= 32768);
        }
    }
    int64_t width = 1;
    int dim = rank - 1;
    while (dim >= 0 && ((reduce_mask >> dim) & 1u)) {
        width *= x->shape[dim];
        --dim;
    }
    if (width <= 0) return false;
    for (int i = 0; i <= dim; ++i) {
        if (((reduce_mask >> i) & 1u) && x->shape[i] != 1) return false;
    }
    const int64_t rows = x->num / width;
    return rows > 0 && rows * width == x->num && (rows >= 16 || width <= 65536);
}

static VarPtr make_mean_via_sum(
    Var* x,
    uint reduce_mask,
    uint keepdims_mask,
    bool preserve_reduction_dtype
) {
    auto xdim = x->shape.size();
    int64 red_num = 1;
    for (uint i = 0; i < xdim; ++i) {
        if (x->shape[i] < 0) return nullptr;
        if (reduce_mask >> i & 1) red_num *= x->shape[i];
    }
    NanoString y_dtype = reduce_dtype_infer(ns_mean, x->ns, preserve_reduction_dtype);
    VarPtr src_holder;
    Var* src = x;
    if (x->dtype() != y_dtype) {
        src_holder = make_unary(x, y_dtype);
        src = src_holder.ptr;
    }
    VarPtr sum = make_reduce2(src, ns_add, reduce_mask, keepdims_mask);
    VarPtr n;
    if (y_dtype == ns_float64 || y_dtype == ns_complex128) {
        double count = double(red_num);
        n = make_array(&count, {}, ns_float64);
        n->device_id = sum->device_id;
        if (sum->placement.explicit_backend) n->placement = sum->placement;
    } else if (y_dtype == ns_float32 || y_dtype == ns_complex64) {
        float count = float(red_num);
        n = make_array(&count, {}, ns_float32);
        n->device_id = sum->device_id;
        if (sum->placement.explicit_backend) n->placement = sum->placement;
    } else {
        n = make_number(float(red_num), sum);
    }
    // The divisor is shape metadata. A trainable scalar here makes a mean
    // over frozen data retain the entire downstream backward graph.
    n->set_stop_grad();
    return make_binary(sum, n, ns_divide);
}

ReduceOp::ReduceOp(Var* x, NanoString op, NanoVector dims, bool keepdims)
    : x(x) {
    const auto& policy = backend_ops(construction_target_backend(x)).execution;
    // improve float16 mean precision
    if (!policy.native_low_precision_reduction && !(amp_reg & 32) && (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16) && (op == ns_mean || op == ns_add)) {
        auto x_float32 = make_unary(x, ns_float32);
        auto mean = make_reduce(x_float32, op, dims, keepdims);
        mean = make_unary(mean, x->dtype());
        forward(mean);
        return;
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_type(OpType::reduce);
    if (op.get(NanoString::_no_need_back_in))
        set_flag(OpFlags::_manual_set_vnbb);
    ns = op;
    USER_CHECK(ns.is_binary()) << "reduce requires a binary reduction operation, got" << ns;
    // The same integral-only rule BinaryOp applies elementwise. Reducing with a
    // bitwise operation over a float reaches a raw `float & float` in the
    // generated kernel, and g++ answers with "invalid operands of types 'float'
    // and 'float'" pointed at `Ty rcount = y->num*1.0 / x->num;` -- a line that
    // has nothing to do with the mistake, because the generated kernel's line
    // numbers do not map back to the template. `ns_is_integral_only` is the
    // predicate BinaryOp uses, so the two paths cannot drift apart.
    if (ns_is_integral_only(ns))
        USER_CHECK(x->dtype().is_int() || x->dtype().is_bool())
            << "Reduce op '" >> ns.to_cstring() >>
            "' requires an integer or boolean dtype, but got x:" >>
            x->dtype().to_cstring() <<
            "(bitwise and shift reductions are not defined for floating-point or complex types).";
    auto xdim = x->shape.size();
    keepdims_mask = keepdims ? (int)-1 : (int)0;
    if (!dims.size()) {
        reduce_mask = xdim >= 32 ? ~0u : (1u<<xdim)-1;
    } else {
        reduce_mask = 0;
        for (auto dim : dims) {
            if (dim<0) dim += xdim;
            USER_INDEX_CHECK(dim>=0 && dim<xdim) << "Reduce dim out of range: requested dims" << dims
                << (xdim == 0
                    ? string("for a 0-D var (no dimensions to reduce).")
                    : ("for a " + std::to_string((int)xdim) + "-D var; valid dims are "
                       + std::to_string(-(int)xdim) + " to " + std::to_string((int)xdim - 1) + "."));
            reduce_mask |= 1u<<dim;
        }
    }
    if (op == ns_mean) {
        if (x->dtype() == ns_bool) {
            auto x_f32 = make_unary(x, ns_float32);
            forward(make_reduce2(x_f32, ns_mean, reduce_mask, keepdims_mask));
            return;
        }
        NanoString y_dt = reduce_dtype_infer(ns_mean, x->ns, policy.preserve_reduction_dtype);
        if (!can_use_cuda_fast_mean(x, reduce_mask, y_dt)) {
            if (VarPtr mean = make_mean_via_sum(x, reduce_mask, keepdims_mask, policy.preserve_reduction_dtype)) {
                forward(mean);
                return;
            }
        }
    }
    // if (x->dtype() == ns_bool && ns == ns_add)
    if (x->dtype() == ns_bool)
        y = create_output(nullptr, ns_int32);
    else
        y = create_output(nullptr, reduce_dtype_infer(ns, x->ns, policy.preserve_reduction_dtype));
}

ReduceOp::ReduceOp(Var* x, NanoString op, uint dims_mask, uint keepdims_mask)
    : x(x) {
    const auto& policy = backend_ops(construction_target_backend(x)).execution;
    // improve float16 mean precision
    if (!policy.native_low_precision_reduction && !(amp_reg & 32) && (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16) && (op == ns_mean || op == ns_add)) {
        auto x_float32 = make_unary(x, ns_float32);
        auto mean = make_reduce2(x_float32, op, dims_mask, keepdims_mask);
        mean = make_unary(mean, x->dtype());
        forward(mean);
        return;
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_type(OpType::reduce);
    if (op.get(NanoString::_no_need_back_in))
        set_flag(OpFlags::_manual_set_vnbb);
    ns = op;
    // This constructor is `@pybind(None)`: the generic `reduce(x, op, ...)`
    // overload is not generated for it, and the per-op aliases that are
    // (`reduce_add(x, dims_mask, keepdims_mask)` and friends) bind `op` to a
    // compile-time constant. `op` is therefore never caller data here -- unlike
    // the `reduce(x, op, dims, keepdims)` constructor above, where it is.
    ASSERT(ns.is_binary()) << "reduce requires a binary reduction operation, got" << ns;
    // The same integral-only rule BinaryOp applies elementwise. Reducing with a
    // bitwise operation over a float reaches a raw `float & float` in the
    // generated kernel, and g++ answers with "invalid operands of types 'float'
    // and 'float'" pointed at `Ty rcount = y->num*1.0 / x->num;` -- a line that
    // has nothing to do with the mistake, because the generated kernel's line
    // numbers do not map back to the template. `ns_is_integral_only` is the
    // predicate BinaryOp uses, so the two paths cannot drift apart.
    if (ns_is_integral_only(ns))
        USER_CHECK(x->dtype().is_int() || x->dtype().is_bool())
            << "Reduce op '" >> ns.to_cstring() >>
            "' requires an integer or boolean dtype, but got x:" >>
            x->dtype().to_cstring() <<
            "(bitwise and shift reductions are not defined for floating-point or complex types).";
    reduce_mask = dims_mask;
    this->keepdims_mask = keepdims_mask;
    if (op == ns_mean) {
        if (x->dtype() == ns_bool) {
            auto x_f32 = make_unary(x, ns_float32);
            forward(make_reduce2(x_f32, ns_mean, reduce_mask, keepdims_mask));
            return;
        }
        NanoString y_dt = reduce_dtype_infer(ns_mean, x->ns, policy.preserve_reduction_dtype);
        if (!can_use_cuda_fast_mean(x, reduce_mask, y_dt)) {
            if (VarPtr mean = make_mean_via_sum(x, reduce_mask, keepdims_mask, policy.preserve_reduction_dtype)) {
                forward(mean);
                return;
            }
        }
    }
    y = create_output(nullptr, reduce_dtype_infer(ns, x->ns, policy.preserve_reduction_dtype));
}

ReduceOp::ReduceOp(Var* x, NanoString op, int dim, bool keepdims)
    : ReduceOp(x, op, NanoVector(dim), keepdims) {}

void ReduceOp::infer_shape() {
    auto xdim = x->shape.size();
    // A max or min over zero elements has no answer. add and multiply have
    // identities (0 and 1) and mean of nothing is nan, so those reductions of
    // an empty var are well defined and stay legal; maximum and minimum have
    // no answer to give, and the kernel's seed was being returned as if it were
    // data, so `jt.zeros((0,3)).max(0)` answered [-3.4e38, -3.4e38, -3.4e38].
    // That seed is now +-inf for the float dtypes and the dtype's
    // lowest/highest for the integers, which changes the value but not the
    // decision: a fold's identity is where the fold starts, never an element of
    // an empty input, and numpy raises ValueError for this reduction while
    // torch raises RuntimeError. USER_CHECK makes it the same kind of catchable
    // caller error here.
    if (ns == ns_maximum || ns == ns_minimum)
        for (uint i=0; i<xdim; i++)
            USER_CHECK(!((reduce_mask>>i&1) && x->shape[i]==0))
                << "Reduce" << ns >> ": dim" << i << "of x" << x->shape
                << "is empty, and" << ns
                << "has no identity to return over zero elements.";
    NanoVector yshape; 
    yshape.clear();
    for (int i=0; i<xdim; i++) {
        if (reduce_mask>>i&1) {
            if (keepdims_mask>>i&1)
                yshape.push_back(1);
        } else
            yshape.push_back(x->shape[i]);
    }
    y->set_shape(yshape);
    if (yshape.size() == 0)
        y->set_flag(VarFlags::_is_scalar);
}

VarPtr ReduceOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    if (ns == ns_add) {
        auto ret = make_broadcast_to(dout, v, reduce_mask, keepdims_mask);
        return ret;
    }
    if (ns == ns_multiply) {
        VarPtr zero = make_number(0, v);
        VarPtr one = make_number(1, v);
        VarPtr is_zero = make_binary(v, zero, ns_equal);
        VarPtr is_zero_i = make_unary(is_zero, ns_int32);
        VarPtr zero_count = make_reduce2(is_zero_i, ns_add, reduce_mask, keepdims_mask);
        VarPtr zc_b = make_broadcast_to(zero_count, v, reduce_mask, keepdims_mask);
        VarPtr v_nonzero = make_ternary(is_zero, one, v);
        VarPtr prod_nonzero = make_reduce2(v_nonzero, ns_multiply, reduce_mask, keepdims_mask);
        VarPtr pnz_b = make_broadcast_to(prod_nonzero, v, reduce_mask, keepdims_mask);
        VarPtr dout_b = make_broadcast_to(dout, v, reduce_mask, keepdims_mask);
        VarPtr out_b = make_broadcast_to(out, v, reduce_mask, keepdims_mask);
        VarPtr one_i = make_number(1, zc_b);
        VarPtr two_i = make_number(2, zc_b);
        VarPtr single_zero = make_binary(zc_b, one_i, ns_equal);
        VarPtr two_zeros = make_binary(zc_b, two_i, ns_equal);
        // For non-zero entries, out / v_nonzero stays 0 when any other entry is 0
        // while preserving dependence on the zero entry for 2nd derivatives.
        // For zero entries: 1 zero -> prod(nonzeros); 2 zeros -> (other_zero) * prod(nonzeros)
        // via (sum_of_zeros - v) * prod_nonzero so cross-terms survive 2nd differentiation.
        VarPtr v_only_zeros = make_ternary(is_zero, v, zero);
        VarPtr zero_sum = make_reduce2(v_only_zeros, ns_add, reduce_mask, keepdims_mask);
        VarPtr zs_b = make_broadcast_to(zero_sum, v, reduce_mask, keepdims_mask);
        VarPtr other = make_binary(out_b, v_nonzero, ns_divide);
        VarPtr other_at_zero = pnz_b;
        VarPtr other_at_two_zeros = make_binary(
            make_binary(zs_b, v, ns_subtract), pnz_b, ns_multiply);
        if (v->dtype().is_complex()) {
            other = make_unary(other, ns_conj);
            other_at_zero = make_unary(other_at_zero, ns_conj);
            other_at_two_zeros = make_unary(other_at_two_zeros, ns_conj);
        }
        VarPtr normal = make_binary(dout_b, other, ns_multiply);
        VarPtr at_zero = make_binary(dout_b, other_at_zero, ns_multiply);
        VarPtr at_two_zeros = make_binary(dout_b, other_at_two_zeros, ns_multiply);
        VarPtr zero_branch = make_ternary(
            single_zero, at_zero, make_ternary(two_zeros, at_two_zeros, zero));
        return make_ternary(is_zero, zero_branch, normal);
    }
    if (ns == ns_mean) {
        VarPtr a = make_broadcast_to(dout, v, reduce_mask, keepdims_mask);
        if (v->has_dynamic_shape() || out->has_dynamic_shape()) {
            // Compute the reduced element count lazily inside the graph so
            // deferred dynamic mean reductions (FP32/FP64/half/complex, full
            // and partial-axis) never embed negative placeholder counts or
            // trigger premature host syncs during backward construction.
            const bool wide = (a->dtype() == ns_float64 || a->dtype() == ns_complex128);
            VarPtr one;
            if (wide) {
                double one_val = 1.0;
                one = make_array(&one_val, {}, ns_float64);
            } else {
                float one_val = 1.0f;
                one = make_array(&one_val, {}, ns_float32);
            }
            one->device_id = a->device_id;
            if (a->placement.explicit_backend) one->placement = a->placement;
            one->set_stop_grad();
            VarPtr ones = make_broadcast_to_var(one, v, NanoVector());
            ones->set_stop_grad();
            VarPtr count = make_reduce2(ones, ns_add, reduce_mask, keepdims_mask);
            count->set_stop_grad();
            VarPtr count_b = make_broadcast_to(count, v, reduce_mask, keepdims_mask);
            count_b->set_stop_grad();
            if (a->dtype() == ns_float16 || a->dtype() == ns_bfloat16) {
                VarPtr af = make_unary(a, ns_float32);
                return make_unary(make_binary(af, count_b, ns_divide), a->dtype());
            }
            return make_binary(a, count_b, ns_divide);
        }
        if (a->dtype() == ns_float64 || a->dtype() == ns_complex128) {
            // A float reciprocal cannot supply a double-precision VJP.
            // Keep the scalar's exact ratio and the gradient's placement.
            double scale = double(out->num) / double(v->num);
            VarPtr n = make_array(&scale, {}, ns_float64);
            n->device_id = a->device_id;
            if (a->placement.explicit_backend) n->placement = a->placement;
            return make_binary(a, n, ns_multiply);
        }
        if (a->dtype() == ns_float32 && out->num > 0) {
            float count = float(v->num / out->num);
            VarPtr n = make_array(&count, {}, ns_float32);
            n->device_id = a->device_id;
            if (a->placement.explicit_backend) n->placement = a->placement;
            return make_binary(a, n, ns_divide);
        }
        VarPtr n = make_number(1.0f*out->num / v->num, a);
        return make_binary(a, n, ns_multiply);
    }
    if (ns == ns_maximum || ns == ns_minimum) {
        // Every element equal to the extremum is on the mask, so handing each
        // of them the whole cotangent multiplies the gradient by the number of
        // ties: max([1,3,3]) produced [0,1,1], which sums to 2. A subgradient
        // of a 1-homogeneous selection has to sum to 1 whichever tie-breaking
        // rule is chosen, so this splits it evenly -- the rule torch's `amax`
        // uses, and the one that matches this op's shape (it returns values,
        // not the (values, indices) pair `torch.max(dim)` returns).
        //
        // The extra reduction counts the ties. With no ties it divides by one,
        // which is the common case and the reason the cost is acceptable here:
        // this is the backward, which already broadcasts twice.
        VarPtr zeros = make_number(0, v);
        VarPtr a = make_broadcast_to(out, v, reduce_mask, keepdims_mask);
        VarPtr cond = make_binary(v, a, ns_equal);
        VarPtr dv = make_broadcast_to(dout, v, reduce_mask, keepdims_mask);
        VarPtr share;
        if (v->dtype() == ns_float16 || v->dtype() == ns_bfloat16) {
            // Avoid fp16 tie-count overflow at >= 65536 equal elements.
            VarPtr hits = make_unary(cond, ns_float32);
            VarPtr n = make_reduce2(hits, ns_add, reduce_mask, keepdims_mask);
            VarPtr nb = make_broadcast_to(n, v, reduce_mask, keepdims_mask);
            VarPtr dv32 = make_unary(dv, ns_float32);
            share = make_unary(make_binary(dv32, nb, ns_divide), v->dtype());
        } else {
            VarPtr ones = make_number(1, v);
            VarPtr hits = make_ternary(cond, ones, zeros);
            VarPtr n = make_reduce2(hits, ns_add, reduce_mask, keepdims_mask);
            VarPtr nb = make_broadcast_to(n, v, reduce_mask, keepdims_mask);
            share = make_binary(dv, nb, ns_divide);
        }
        return make_ternary(cond, share, zeros);
    }
    return nullptr;
}

void ReduceOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype()
        << "«Ty:" << y->dtype()
        << "«Tz:" << y->dtype()
        << "«OP:" << ns
        << "«DIM=" << JK::hex(x->shape.size())
        << "«REDUCE=" << JK::hex(reduce_mask)
        << "«EMPTY_MEAN=" << JK::hex(x->num == 0 && ns == ns_mean)
        // Which of the two xstride forms jit_run emits, so a strided input and
        // a contiguous one of the same rank never share a compiled kernel.
        // Always in the key, even for 0: the two forms are different code, and
        // the key is the only thing that decides which one runs.
        << "«XSTRIDED=" << JK::hex(!x->is_contiguous());
}



} // jittor
