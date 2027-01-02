// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/tuple_reduce_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops/tuple_reduce.h"
#include "type/fp16_compute.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {

int tuple_dtype_code(NanoString t) {
    if (t == ns_float32) return 0;
    if (t == ns_float16) return 1;
    if (t == ns_bfloat16) return 2;
    if (t == ns_float64) return 3;
    if (t == ns_int8) return 4;
    if (t == ns_uint8) return 5;
    if (t == ns_int16) return 6;
    if (t == ns_uint16) return 7;
    if (t == ns_int32) return 8;
    if (t == ns_uint32) return 9;
    if (t == ns_int64) return 10;
    if (t == ns_uint64) return 11;
    if (t == ns_bool) return 12;
    return -1;
}

inline bool is_nan_host(float v) { return std::isnan(v); }
inline bool is_nan_host(double v) { return std::isnan(v); }
template <class T>
inline bool is_nan_host(T) { return false; }

template <class T, class A>
void cpu_welford_fwd(const T* x, T* out_mean, T* out_var,
                     int64 outer, int64 dim_size, int64 inner, bool unbiased) {
    const int64 slices = outer * inner;
    const A nan_val = std::numeric_limits<A>::quiet_NaN();
    const int64 correction = unbiased ? 1 : 0;
    #pragma omp parallel for if(slices >= 64 && slices * dim_size >= 65536)
    for (int64 s = 0; s < slices; ++s) {
        const int64 o = s / inner;
        const int64 c = s % inner;
        const int64 base = o * dim_size * inner + c;
        if (dim_size == 0) {
            out_mean[s] = T(nan_val);
            out_var[s] = T(nan_val);
            continue;
        }
        int64 count = 0;
        A mean = A(0);
        A m2 = A(0);
        for (int64 r = 0; r < dim_size; ++r) {
            const A v = A(x[base + r * inner]);
            if (count == 0) {
                count = 1;
                mean = v;
                m2 = A(0);
            } else {
                ++count;
                if (std::isfinite(mean) && std::isfinite(v)) {
                    A delta = v - mean;
                    mean += delta / A(count);
                    A delta2 = v - mean;
                    m2 += delta * delta2;
                } else if (mean == v) {
                    m2 = nan_val;
                } else {
                    mean = mean + v;
                    m2 = nan_val;
                }
            }
        }
        out_mean[s] = T(mean);
        const int64 denom = dim_size - correction;
        out_var[s] = denom <= 0 ? T(nan_val) : T(m2 / A(denom));
    }
}

template <class T, class A>
void cpu_lse_fwd(const T* x, T* out_max, T* out_lse,
                 int64 outer, int64 dim_size, int64 inner) {
    const int64 slices = outer * inner;
    const A neg_inf = -std::numeric_limits<A>::infinity();
    const A nan_val = std::numeric_limits<A>::quiet_NaN();
    #pragma omp parallel for if(slices >= 64 && slices * dim_size >= 65536)
    for (int64 s = 0; s < slices; ++s) {
        const int64 o = s / inner;
        const int64 c = s % inner;
        const int64 base = o * dim_size * inner + c;
        if (dim_size == 0) {
            out_max[s] = T(neg_inf);
            out_lse[s] = T(neg_inf);
            continue;
        }
        A m = neg_inf;
        A sum = A(0);
        for (int64 r = 0; r < dim_size; ++r) {
            const A v = A(x[base + r * inner]);
            if (std::isnan(v) || std::isnan(m)) {
                m = nan_val;
                sum = nan_val;
            } else if (std::isinf(v) && v < A(0)) {
                // -inf contributes 0 weight; keeps m = -inf if all -inf
            } else if (sum == A(0) && std::isinf(m) && m < A(0)) {
                m = v;
                sum = A(1);
            } else if (v == m) {
                sum += A(1);
            } else if (v > m) {
                if (std::isinf(v)) {
                    m = v;
                    sum = A(1);
                } else {
                    sum = A(1) + sum * std::exp(m - v);
                    m = v;
                }
            } else {
                if (!std::isinf(m)) {
                    sum += std::exp(v - m);
                }
            }
        }
        out_max[s] = T(m);
        if (std::isnan(m) || std::isnan(sum)) {
            out_lse[s] = T(nan_val);
        } else if (sum == A(0) && std::isinf(m) && m < A(0)) {
            out_lse[s] = T(neg_inf);
        } else if (std::isinf(m) && m > A(0)) {
            out_lse[s] = T(m);
        } else {
            out_lse[s] = T(m + std::log(sum));
        }
    }
}

template <class T, class A, bool IsMin>
void cpu_arg_fwd(const T* x, T* out_val, int64* out_idx,
                 int64 outer, int64 dim_size, int64 inner) {
    const int64 slices = outer * inner;
    #pragma omp parallel for if(slices >= 64 && slices * dim_size >= 65536)
    for (int64 s = 0; s < slices; ++s) {
        const int64 o = s / inner;
        const int64 c = s % inner;
        const int64 base = o * dim_size * inner + c;
        A best_v = A(x[base]);
        int64 best_i = 0;
        for (int64 r = 1; r < dim_size; ++r) {
            const A v = A(x[base + r * inner]);
            const bool cur_nan = is_nan_host(best_v);
            const bool new_nan = is_nan_host(v);
            if (cur_nan) continue; // first NaN already wins
            if (new_nan || (IsMin ? (v < best_v) : (v > best_v))) {
                best_v = v;
                best_i = r;
            }
        }
        out_val[s] = T(best_v);
        out_idx[s] = best_i;
    }
}

template <class T, class A>
void cpu_float_bwd(TupleReduceOp& op, int64 outer, int64 dim_size, int64 inner) {
    const int64 total = outer * dim_size * inner;
    const int64 slices = outer * inner;
    if (total == 0) return;
    const T* dout = op.input->ptr<T>();
    T* dx = op.out0->ptr<T>();
    if (op.mode == TupleWelford) {
        if (op.out_slot == 0) {
            const A inv_n = A(1) / A(dim_size);
            #pragma omp parallel for if(slices >= 64 && total >= 65536)
            for (int64 s = 0; s < slices; ++s) {
                const int64 o = s / inner;
                const int64 c = s % inner;
                const int64 base = o * dim_size * inner + c;
                const T g = T(A(dout[s]) * inv_n);
                for (int64 r = 0; r < dim_size; ++r)
                    dx[base + r * inner] = g;
            }
        } else {
            const T* x = op.saved[0]->ptr<T>();
            const T* mean = op.saved[1]->ptr<T>();
            const int64 denom = dim_size - (op.unbiased ? 1 : 0);
            const A scale = denom > 0 ? (A(2) / A(denom)) : std::numeric_limits<A>::quiet_NaN();
            #pragma omp parallel for if(slices >= 64 && total >= 65536)
            for (int64 s = 0; s < slices; ++s) {
                const int64 o = s / inner;
                const int64 c = s % inner;
                const int64 base = o * dim_size * inner + c;
                const A dm = A(dout[s]) * scale;
                const A mu = A(mean[s]);
                for (int64 r = 0; r < dim_size; ++r) {
                    const int64 idx = base + r * inner;
                    dx[idx] = denom > 0 ? T(dm * (A(x[idx]) - mu))
                                        : T(std::numeric_limits<A>::quiet_NaN());
                }
            }
        }
        return;
    }
    if (op.mode == TupleLogSumExp) {
        const T* x = op.saved[0]->ptr<T>();
        const T* stat = op.saved[1]->ptr<T>();
        if (op.out_slot == 1) {
            #pragma omp parallel for if(slices >= 64 && total >= 65536)
            for (int64 s = 0; s < slices; ++s) {
                const int64 o = s / inner;
                const int64 c = s % inner;
                const int64 base = o * dim_size * inner + c;
                const A dlse = A(dout[s]);
                const A lse = A(stat[s]);
                for (int64 r = 0; r < dim_size; ++r) {
                    const int64 idx = base + r * inner;
                    dx[idx] = T(std::exp(A(x[idx]) - lse) * dlse);
                }
            }
        } else {
            #pragma omp parallel for if(slices >= 64 && total >= 65536)
            for (int64 s = 0; s < slices; ++s) {
                const int64 o = s / inner;
                const int64 c = s % inner;
                const int64 base = o * dim_size * inner + c;
                const A best = A(stat[s]);
                auto wins = [best](A v) {
                    return v == best || (std::isnan(v) && std::isnan(best));
                };
                int64 count = 0;
                for (int64 r = 0; r < dim_size; ++r)
                    count += wins(A(x[base + r * inner])) ? 1 : 0;
                const A g = count > 0 ? (A(dout[s]) / A(count)) : A(0);
                for (int64 r = 0; r < dim_size; ++r) {
                    const int64 idx = base + r * inner;
                    dx[idx] = wins(A(x[idx])) ? T(g) : T(A(0));
                }
            }
        }
        return;
    }
    // TupleArgMax / TupleArgMin backward: scatter dvalues into winning int64 index.
    std::fill(dx, dx + total, T(A(0)));
    const int64* indices = op.saved[0]->ptr<int64>();
    #pragma omp parallel for if(slices >= 256)
    for (int64 s = 0; s < slices; ++s) {
        const int64 o = s / inner;
        const int64 c = s % inner;
        const int64 win = indices[s];
        if (win >= 0 && win < dim_size)
            dx[(o * dim_size + win) * inner + c] = dout[s];
    }
}

void cpu_tuple_reduce(TupleReduceOp& op, int64 outer, int64 dim_size, int64 inner) {
    const int64 slices = outer * inner;
    const auto type = op.input->dtype();
    if (op.backward) {
        if (type == ns_float32) return cpu_float_bwd<float, float>(op, outer, dim_size, inner);
        if (type == ns_float64) return cpu_float_bwd<double, double>(op, outer, dim_size, inner);
        if (type == ns_float16) return cpu_float_bwd<float16, float>(op, outer, dim_size, inner);
        if (type == ns_bfloat16) return cpu_float_bwd<bfloat16, float>(op, outer, dim_size, inner);
        USER_ERROR << "tuple_reduce backward requires floating-point dtype";
    }
    if (slices == 0) return;
    if (op.mode == TupleWelford) {
        if (type == ns_float32) return cpu_welford_fwd<float, float>(op.input->ptr<float>(), op.out0->ptr<float>(), op.out1->ptr<float>(), outer, dim_size, inner, op.unbiased);
        if (type == ns_float64) return cpu_welford_fwd<double, double>(op.input->ptr<double>(), op.out0->ptr<double>(), op.out1->ptr<double>(), outer, dim_size, inner, op.unbiased);
        if (type == ns_float16) return cpu_welford_fwd<float16, float>(op.input->ptr<float16>(), op.out0->ptr<float16>(), op.out1->ptr<float16>(), outer, dim_size, inner, op.unbiased);
        return cpu_welford_fwd<bfloat16, float>(op.input->ptr<bfloat16>(), op.out0->ptr<bfloat16>(), op.out1->ptr<bfloat16>(), outer, dim_size, inner, op.unbiased);
    }
    if (op.mode == TupleLogSumExp) {
        if (type == ns_float32) return cpu_lse_fwd<float, float>(op.input->ptr<float>(), op.out0->ptr<float>(), op.out1->ptr<float>(), outer, dim_size, inner);
        if (type == ns_float64) return cpu_lse_fwd<double, double>(op.input->ptr<double>(), op.out0->ptr<double>(), op.out1->ptr<double>(), outer, dim_size, inner);
        if (type == ns_float16) return cpu_lse_fwd<float16, float>(op.input->ptr<float16>(), op.out0->ptr<float16>(), op.out1->ptr<float16>(), outer, dim_size, inner);
        return cpu_lse_fwd<bfloat16, float>(op.input->ptr<bfloat16>(), op.out0->ptr<bfloat16>(), op.out1->ptr<bfloat16>(), outer, dim_size, inner);
    }
    auto run_arg = [&](auto tag) {
        constexpr bool is_min = decltype(tag)::value;
        int64* idx = op.out1->ptr<int64>();
        if (type == ns_float32) return cpu_arg_fwd<float, float, is_min>(op.input->ptr<float>(), op.out0->ptr<float>(), idx, outer, dim_size, inner);
        if (type == ns_float64) return cpu_arg_fwd<double, double, is_min>(op.input->ptr<double>(), op.out0->ptr<double>(), idx, outer, dim_size, inner);
        if (type == ns_float16) return cpu_arg_fwd<float16, float, is_min>(op.input->ptr<float16>(), op.out0->ptr<float16>(), idx, outer, dim_size, inner);
        if (type == ns_bfloat16) return cpu_arg_fwd<bfloat16, float, is_min>(op.input->ptr<bfloat16>(), op.out0->ptr<bfloat16>(), idx, outer, dim_size, inner);
        if (type == ns_int8) return cpu_arg_fwd<int8, int8, is_min>(op.input->ptr<int8>(), op.out0->ptr<int8>(), idx, outer, dim_size, inner);
        if (type == ns_uint8) return cpu_arg_fwd<uint8, uint8, is_min>(op.input->ptr<uint8>(), op.out0->ptr<uint8>(), idx, outer, dim_size, inner);
        if (type == ns_int16) return cpu_arg_fwd<int16, int16, is_min>(op.input->ptr<int16>(), op.out0->ptr<int16>(), idx, outer, dim_size, inner);
        if (type == ns_uint16) return cpu_arg_fwd<uint16, uint16, is_min>(op.input->ptr<uint16>(), op.out0->ptr<uint16>(), idx, outer, dim_size, inner);
        if (type == ns_int32) return cpu_arg_fwd<int32, int32, is_min>(op.input->ptr<int32>(), op.out0->ptr<int32>(), idx, outer, dim_size, inner);
        if (type == ns_uint32) return cpu_arg_fwd<uint32, uint32, is_min>(op.input->ptr<uint32>(), op.out0->ptr<uint32>(), idx, outer, dim_size, inner);
        if (type == ns_int64) return cpu_arg_fwd<int64, int64, is_min>(op.input->ptr<int64>(), op.out0->ptr<int64>(), idx, outer, dim_size, inner);
        if (type == ns_uint64) return cpu_arg_fwd<uint64, uint64, is_min>(op.input->ptr<uint64>(), op.out0->ptr<uint64>(), idx, outer, dim_size, inner);
        return cpu_arg_fwd<bool, bool, is_min>(op.input->ptr<bool>(), op.out0->ptr<bool>(), idx, outer, dim_size, inner);
    };
    if (op.mode == TupleArgMin) run_arg(std::true_type{});
    else run_arg(std::false_type{});
}

} // namespace

TupleReduceOp::TupleReduceOp(Var* x, int mode, int dim, bool keepdims, bool unbiased)
    : input(x), out0(nullptr), out1(nullptr), mode(mode), dim(dim),
      keepdims(keepdims), unbiased(unbiased) {
    USER_CHECK(mode >= TupleWelford && mode <= TupleArgMin)
        << "invalid tuple_reduce mode: " << mode;
    const auto type = x->dtype();
    const int dt_code = tuple_dtype_code(type);
    if (mode == TupleWelford || mode == TupleLogSumExp) {
        USER_CHECK(dt_code >= 0 && dt_code <= 3)
            << "tuple_reduce Welford/LogSumExp requires float32, float64, float16, or bfloat16, got "
            << type.to_cstring();
    } else {
        USER_CHECK(dt_code >= 0)
            << "tuple_reduce ArgMax/ArgMin unsupported dtype: " << type.to_cstring();
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    out0 = create_output(nullptr, type);
    out1 = create_output(nullptr, (mode == TupleArgMax || mode == TupleArgMin) ? ns_int64 : type);
    if (mode == TupleArgMax || mode == TupleArgMin) {
        out1->set_stop_grad();
        if (!type.is_float()) out0->set_stop_grad();
    }
    if (!runtime_flag_no_grad() && !x->is_stop_grad() && type.is_float()) {
        if (mode == TupleWelford) {
            x->set_flag(VarFlags::_needed_by_backward);
            out0->set_flag(VarFlags::_needed_by_backward);
        } else if (mode == TupleLogSumExp) {
            x->set_flag(VarFlags::_needed_by_backward);
            out0->set_flag(VarFlags::_needed_by_backward);
            out1->set_flag(VarFlags::_needed_by_backward);
        } else {
            out1->set_flag(VarFlags::_needed_by_backward);
        }
    }
}

TupleReduceOp::TupleReduceOp(Var* dout, int mode, int out_slot, int dim, bool keepdims,
                             bool unbiased, NanoVector in_shape, vector<Var*>&& saved)
    : input(dout), out0(nullptr), out1(nullptr), mode(mode), dim(dim),
      keepdims(keepdims), unbiased(unbiased), backward(true), out_slot(out_slot),
      in_shape(in_shape), saved(saved) {
    // Keep `saved` intact by copy so the generated maker still attaches edges.
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    out0 = create_output(nullptr, dout->dtype());
}

void TupleReduceOp::infer_shape() {
    if (!backward) in_shape = input->shape;
    const int ndim = (int)in_shape.size();
    USER_CHECK(ndim > 0) << "tuple_reduce requires a tensor with rank >= 1";
    int d = dim;
    if (d < 0) d += ndim;
    USER_INDEX_CHECK(d >= 0 && d < ndim)
        << "tuple_reduce dim out of range: got " << dim << " for rank " << ndim;
    dim = d;
    if (mode == TupleArgMax || mode == TupleArgMin) {
        USER_CHECK(in_shape[dim] > 0)
            << "tuple_reduce argmax/argmin requires non-empty reduction dimension";
    }
    NanoVector out_shape;
    for (int i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdims) out_shape.push_back(1);
        } else {
            out_shape.push_back(in_shape[i]);
        }
    }
    if (backward) {
        USER_CHECK(input->shape == out_shape)
            << "tuple_reduce gradient shape mismatch: expected " << out_shape
            << ", got " << input->shape;
        out0->set_shape(in_shape);
    } else {
        out0->set_shape(out_shape);
        out1->set_shape(out_shape);
        if (out_shape.size() == 0) {
            out0->set_flag(VarFlags::_is_scalar);
            out1->set_flag(VarFlags::_is_scalar);
        }
    }
}

VarPtr TupleReduceOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    USER_CHECK(!backward) << "tuple_reduce does not support second-order gradients";
    if (v_index != 0) return nullptr;
    if (!input->dtype().is_float()) return nullptr;
    int slot = (out == out0) ? 0 : (out == out1) ? 1 : -1;
    if (slot < 0) return nullptr;
    if ((mode == TupleArgMax || mode == TupleArgMin) && slot != 0) return nullptr;

    static auto adjoint = op_constructor<VarPtr, Var*, int, int, int, bool, bool,
                                         NanoVector, vector<Var*>&&>("tuple_reduce");
    static auto cast = op_constructor<VarPtr, Var*, NanoString>("unary");
    VarPtr converted;
    if (dout->dtype() != input->dtype()) {
        converted = cast(dout, input->dtype());
        dout = converted.ptr;
    }
    vector<Var*> cache;
    if (mode == TupleWelford) {
        if (slot == 1) cache = {input, out0};
    } else if (mode == TupleLogSumExp) {
        cache = (slot == 0) ? vector<Var*>{input, out0} : vector<Var*>{input, out1};
    } else {
        cache = {out1};
    }
    return adjoint(dout, mode, slot, dim, keepdims, unbiased, in_shape, move(cache));
}

void TupleReduceOp::run() {
    const int ndim = (int)in_shape.size();
    int64 outer = 1, inner = 1;
    for (int i = 0; i < dim; ++i) outer *= in_shape[i];
    const int64 dim_size = in_shape[dim];
    for (int i = dim + 1; i < ndim; ++i) inner *= in_shape[i];
    if (execution_backend() == BackendId::Cpu) {
        return cpu_tuple_reduce(*this, outer, dim_size, inner);
    }
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(IS_ROCM)
    if (execution_backend() == BackendId::Cuda) {
        const int dt = tuple_dtype_code(input->dtype());
        auto data = [](Var* v) -> void* { return (v && v->num) ? v->ptr<void>() : nullptr; };
        if (backward) {
            return cuda_fast_tuple_reduce_bwd(
                data(input),
                saved.size() >= 1 ? data(saved[0]) : nullptr,
                saved.size() >= 2 ? data(saved[1]) : nullptr,
                data(out0),
                outer, dim_size, inner, dt, mode, out_slot, unbiased);
        }
        return cuda_fast_tuple_reduce_fwd(
            data(input), data(out0), data(out1),
            outer, dim_size, inner, dt, mode, unbiased);
    }
#endif
    USER_ERROR << "tuple_reduce requires CPU or CUDA";
}

} // namespace jittor
