// Copyright (c) 2026 Jittor. All Rights Reserved.
// See LICENSE.txt for license information.
#include "ops/scan_op.h"
#include "core/executor.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "type/fp16_compute.h"
#include <cmath>
#include <limits>

namespace jittor {
namespace {

auto scan = op_constructor<VarPtr, Var*, int, int, bool, bool>("scan");
auto affine = op_constructor<VarPtr, Var*, Var*, int, bool>("scan");
auto binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&,
                              float64, vector<string>&&, vector<Var*>&&>("reindex");

VarPtr previous(Var* x, int dim, bool reverse, double fill=0) {
    vector<string> indices;
    for (size_t i = 0; i < x->shape.size(); ++i)
        indices.push_back("i" + std::to_string(i));
    indices[dim] += reverse ? "+1" : "-1";
    return reindex(x, x->shape, move(indices), fill, {}, {});
}

int scan_dtype(NanoString dtype) {
    if (dtype == ns_float32) return 0;
    if (dtype == ns_float16) return 1;
    if (dtype == ns_bfloat16) return 2;
    if (dtype == ns_int32) return 3;
    if (dtype == ns_int64) return 4;
    if (dtype == ns_float64) return 5;
    return -1;
}

template<class T>
T combine(T left, T right, int kind) {
    // Unsigned arithmetic gives defined modular overflow for integer scans.
    using U = typename std::conditional<sizeof(T) == 4, uint32_t, uint64_t>::type;
    if (kind == ScanOp::Add)
        return std::is_integral<T>::value ? T(U(left) + U(right)) : T(left + right);
    if (kind == ScanOp::Mul)
        return std::is_integral<T>::value ? T(U(left) * U(right)) : T(left * right);
    if (std::isnan(right)) return right;
    return (kind == ScanOp::Max ? right >= left : right <= left) ? right : left;
}

template<class Storage, class T=Storage>
void scan_cpu(ScanOp& op, int64 outer, int64 length, int64 inner) {
    const auto* x = op.x->ptr<Storage>();
    const auto* b = op.b ? op.b->ptr<Storage>() : nullptr;
    auto* y = op.y->ptr<Storage>();
    using Limits = std::numeric_limits<T>;
    T init = 0;
    if (op.kind == ScanOp::Mul) init = 1;
    if (op.kind == ScanOp::Max) init = Limits::has_infinity ? -Limits::infinity() : Limits::lowest();
    if (op.kind == ScanOp::Min) init = Limits::has_infinity ? Limits::infinity() : Limits::max();
    for (int64 row = 0; row < outer; ++row) {
        for (int64 d = 0; d < inner; ++d) {
            T acc = init;
            for (int64 k = 0; k < length; ++k) {
                const int64 t = op.reverse ? length - 1 - k : k;
                const int64 i = (row * length + t) * inner + d;
                T before = acc;
                if (b) {
                    T a = op.reverse ? (k ? T(x[i + inner]) : T(0)) : T(x[i]);
                    acc = a * acc + T(b[i]);
                } else {
                    acc = (!op.exclusive && k == 0) ? T(x[i]) : combine(acc, T(x[i]), op.kind);
                }
                y[i] = Storage(op.exclusive ? before : acc);
            }
        }
    }
}

void init_scan(ScanOp& op) {
    USER_CHECK(scan_dtype(op.x->dtype()) >= 0) << "Unsupported scan dtype" << op.x->dtype();
    int rank = op.x->shape.size();
    if (op.dim < 0) op.dim += rank;
    USER_CHECK(op.dim >= 0 && op.dim < rank) << "Scan axis out of range";
    op.set_flag(OpFlags::_cpu);
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
    op.set_flag(OpFlags::_cuda);
#endif
    op.y = op.create_output(nullptr, op.x->dtype());
}

} // namespace

ScanOp::ScanOp(Var* x, int dim, int kind, bool reverse, bool exclusive)
    : x(x), b(nullptr), dim(dim), kind(kind), reverse(reverse), exclusive(exclusive) {
    USER_CHECK(kind >= Add && kind <= Min) << "Invalid unary scan kind";
    init_scan(*this);
}

ScanOp::ScanOp(Var* a, Var* b, int dim, bool reverse)
    : x(a), b(b), dim(dim), kind(Affine), reverse(reverse), exclusive(false) {
    USER_CHECK(a->dtype().is_float() && a->dtype() == b->dtype())
        << "Affine scan requires matching floating point inputs";
    init_scan(*this);
    set_flag(OpFlags::_grads); // share the same reverse scan for da and db
}

void ScanOp::infer_shape() {
    USER_SHAPE_CHECK(!b || nano_vector_content_eq(x->shape, b->shape))
        << "Affine scan inputs must have identical shapes";
    y->set_shape(x->shape);
}

void ScanOp::run() {
    if (!y->num) return;
    int64 inner = 1, length = x->shape[dim];
    for (size_t i = dim + 1; i < x->shape.size(); ++i) inner *= x->shape[i];
    const int64 outer = x->num / length / inner;
    const int dt = scan_dtype(x->dtype());
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (execution_backend() == BackendId::Cuda) {
        size_t bytes = cuda_scan_workspace(outer, length, inner, dt, kind);
        auto tmp = bytes ? runtime_executor().alloc_temp(bytes) : Allocation();
        cuda_associative_scan(x->mem_ptr, b ? b->mem_ptr : nullptr, y->mem_ptr,
                              tmp.ptr, outer, length, inner, dt, kind, reverse, exclusive);
        return;
    }
#endif
    USER_CHECK(execution_backend() == BackendId::Cpu) << "Unsupported scan backend";
    switch (dt) {
        case 0: return scan_cpu<float>(*this, outer, length, inner);
        case 1: return scan_cpu<float16, float>(*this, outer, length, inner);
        case 2: return scan_cpu<bfloat16, float>(*this, outer, length, inner);
        case 3: return scan_cpu<int32_t>(*this, outer, length, inner);
        case 4: return scan_cpu<int64_t>(*this, outer, length, inner);
        case 5: return scan_cpu<double>(*this, outer, length, inner);
    }
}

void ScanOp::grads(Var** douts, VarPtr* dins) {
    if (!douts[0]) return;
    // Reverse mode reads a[t+1], so the transpose of either recurrence
    // needs just the opposite direction. In both cases a[t] joins t-1 to t.
    auto dh = affine(x, douts[0], dim, !reverse);
    dins[0] = reverse ? binary(y, previous(dh, dim, false), ns_multiply)
                      : binary(dh, previous(y, dim, false), ns_multiply);
    dins[1] = move(dh);
}

VarPtr ScanOp::grad(Var*, Var* dout, Var*, int) {
    if (kind == Add) return scan(dout, dim, Add, !reverse, exclusive);
    VarPtr dy = exclusive ? previous(dout, dim, !reverse) : VarPtr(dout);
    if (kind == Mul) {
        // Differentiate h[t] = x[t]*h[t-1] without division, even at zeros.
        auto prefix = exclusive ? VarPtr(y) : previous(y, dim, reverse, 1);
        auto dh = reverse ? affine(previous(x, dim, false), dy, dim, false)
                          : affine(x, dy, dim, true);
        return binary(prefix, dh, ns_multiply);
    }
    // The latest equal value (including a new NaN) owns the prefix.
    // Sum adjoints back to each winner, stopping at the next winner.
    auto inclusive = exclusive ? scan(x, dim, kind, reverse, false) : VarPtr(y);
    auto wins = binary(binary(x, inclusive, ns_equal), binary(x, x, ns_not_equal), ns_logical_or);
    auto propagate = unary(unary(wins, ns_logical_not), x->dtype());
    auto dh = reverse ? affine(previous(propagate, dim, false), dy, dim, false)
                      : affine(propagate, dy, dim, true);
    return binary(dh, unary(wins, x->dtype()), ns_multiply);
}

} // namespace jittor
