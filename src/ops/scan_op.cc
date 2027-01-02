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
auto scan_ext = op_constructor<VarPtr, vector<Var*>&&, int, int, bool, bool, bool, bool>("scan");
auto binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
auto reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
auto reindex = op_constructor<VarPtr, Var*, NanoVector, vector<string>&&,
                              float64, vector<string>&&, vector<Var*>&&>("reindex");

VarPtr scan_unary_with_opts(Var* x, int dim, int kind, bool reverse, bool exclusive,
                            Var* init_state, Var* reset_mask) {
    if (!init_state && !reset_mask)
        return scan(x, dim, kind, reverse, exclusive);
    vector<Var*> ts{x};
    if (init_state) ts.push_back(init_state);
    if (reset_mask) ts.push_back(reset_mask);
    return scan_ext(move(ts), dim, kind, reverse, exclusive,
                    init_state != nullptr, reset_mask != nullptr);
}

VarPtr scan_affine_with_opts(Var* a, Var* b, int dim, bool reverse,
                             Var* init_state, Var* reset_mask) {
    if (!init_state && !reset_mask)
        return affine(a, b, dim, reverse);
    vector<Var*> ts{a, b};
    if (init_state) ts.push_back(init_state);
    if (reset_mask) ts.push_back(reset_mask);
    return scan_ext(move(ts), dim, ScanOp::Affine, reverse, false,
                    init_state != nullptr, reset_mask != nullptr);
}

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
    const auto* h0 = op.init_state ? op.init_state->ptr<Storage>() : nullptr;
    const auto* rst_ptr = op.reset_mask ? op.reset_mask->ptr<uint8>() : nullptr;
    auto* y = op.y->ptr<Storage>();
    using Limits = std::numeric_limits<T>;
    T init = 0;
    if (op.kind == ScanOp::Mul) init = 1;
    if (op.kind == ScanOp::Max) init = Limits::has_infinity ? -Limits::infinity() : Limits::lowest();
    if (op.kind == ScanOp::Min) init = Limits::has_infinity ? Limits::infinity() : Limits::max();
    for (int64 row = 0; row < outer; ++row) {
        for (int64 d = 0; d < inner; ++d) {
            T acc = h0 ? T(h0[row * inner + d]) : init;
            for (int64 k = 0; k < length; ++k) {
                const int64 t = op.reverse ? length - 1 - k : k;
                const int64 i = (row * length + t) * inner + d;
                const bool rst = rst_ptr ? (rst_ptr[i] != 0) : false;
                if (rst) acc = init;
                T before = acc;
                if (b) {
                    if (rst || (k == 0 && !h0)) {
                        acc = T(b[i]);
                    } else if (k == 0 && op.reverse) {
                        acc = acc + T(b[i]);
                    } else {
                        T a = op.reverse ? T(x[i + inner]) : T(x[i]);
                        acc = a * acc + T(b[i]);
                    }
                } else {
                    if (rst || (k == 0 && !h0)) {
                        acc = T(x[i]);
                    } else {
                        acc = combine(acc, T(x[i]), op.kind);
                    }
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
    : x(x), b(nullptr), init_state(nullptr), reset_mask(nullptr), y(nullptr),
      dim(dim), kind(kind), reverse(reverse), exclusive(exclusive) {
    USER_CHECK(kind >= Add && kind <= Min) << "Invalid unary scan kind";
    init_scan(*this);
}

ScanOp::ScanOp(Var* a, Var* b, int dim, bool reverse)
    : x(a), b(b), init_state(nullptr), reset_mask(nullptr), y(nullptr),
      dim(dim), kind(Affine), reverse(reverse), exclusive(false) {
    USER_CHECK(a->dtype().is_float() && a->dtype() == b->dtype())
        << "Affine scan requires matching floating point inputs";
    init_scan(*this);
    set_flag(OpFlags::_grads); // share the same reverse scan for da and db
}

ScanOp::ScanOp(vector<Var*>&& tensors, int dim, int kind, bool reverse,
               bool exclusive, bool has_init, bool has_reset)
    : x(nullptr), b(nullptr), init_state(nullptr), reset_mask(nullptr), y(nullptr),
      dim(dim), kind(kind), reverse(reverse), exclusive(exclusive) {
    USER_CHECK(kind >= Add && kind <= Affine) << "Invalid scan kind";
    USER_CHECK(!(kind == Affine && exclusive)) << "Affine scan does not support exclusive=True";
    const size_t expected = size_t((kind == Affine ? 2 : 1) + (has_init ? 1 : 0) + (has_reset ? 1 : 0));
    USER_CHECK(tensors.size() == expected) << "Invalid scan operands";
    size_t idx = 0;
    x = tensors[idx++];
    if (kind == Affine) b = tensors[idx++];
    if (has_init) init_state = tensors[idx++];
    if (has_reset) reset_mask = tensors[idx++];
    if (kind == Affine) {
        USER_CHECK(x->dtype().is_float() && x->dtype() == b->dtype())
            << "Affine scan requires matching floating point inputs";
    }
    if (init_state) {
        USER_CHECK(init_state->dtype() == x->dtype())
            << "Scan init_state dtype must match input dtype";
    }
    if (reset_mask) {
        USER_CHECK(reset_mask->dtype() == ns_bool)
            << "Scan reset_mask must have bool dtype";
    }
    init_scan(*this);
    if (kind == Affine || init_state || reset_mask)
        set_flag(OpFlags::_grads);
}

void ScanOp::infer_shape() {
    USER_SHAPE_CHECK(!b || nano_vector_content_eq(x->shape, b->shape))
        << "Affine scan inputs must have identical shapes";
    USER_SHAPE_CHECK(!reset_mask || nano_vector_content_eq(x->shape, reset_mask->shape))
        << "Scan reset_mask must have identical shape to input";
    if (init_state) {
        const auto& xs = x->shape;
        const auto& hs = init_state->shape;
        bool ok = false;
        if (hs.size() == xs.size()) {
            ok = true;
            for (size_t i = 0; i < xs.size(); ++i) {
                if (int(i) == dim ? (hs[i] != 1) : (hs[i] != xs[i])) {
                    ok = false;
                    break;
                }
            }
        } else if (hs.size() + 1 == xs.size()) {
            ok = true;
            for (size_t i = 0, j = 0; i < xs.size(); ++i) {
                if (int(i) == dim) continue;
                if (hs[j++] != xs[i]) {
                    ok = false;
                    break;
                }
            }
        }
        USER_SHAPE_CHECK(ok)
            << "Scan init_state shape must match input shape without dim or with size 1 along dim";
    }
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
        cuda_associative_scan(x->mem_ptr, b ? b->mem_ptr : nullptr,
                              init_state ? init_state->mem_ptr : nullptr,
                              reset_mask ? reset_mask->mem_ptr : nullptr,
                              y->mem_ptr, tmp.ptr, outer, length, inner,
                              dt, kind, reverse, exclusive);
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

static VarPtr scan_slice_axis(Var* v, int dim, int64 start, int64 stop) {
    NanoVector sh;
    for (size_t i = 0; i < v->shape.size(); ++i)
        sh.push_back(static_cast<int>(i) == dim ? (stop - start) : v->shape[i]);
    vector<string> indices;
    indices.reserve(sh.size());
    for (size_t i = 0; i < sh.size(); ++i)
        indices.push_back("i" + std::to_string(i));
    if (start != 0) indices[dim] += "+" + std::to_string(start);
    return reindex(v, sh, move(indices), 0.0, {}, {});
}

static VarPtr scan_pad_axis(Var* v, int dim, int64 left_pad, int64 out_len) {
    NanoVector sh;
    for (size_t i = 0; i < v->shape.size(); ++i)
        sh.push_back(static_cast<int>(i) == dim ? out_len : v->shape[i]);
    vector<string> indices;
    indices.reserve(sh.size());
    for (size_t i = 0; i < sh.size(); ++i)
        indices.push_back("i" + std::to_string(i));
    if (left_pad != 0) indices[dim] += "-" + std::to_string(left_pad);
    return reindex(v, sh, move(indices), 0.0, {}, {});
}

static VarPtr scan_zero_like(Var* v) {
    if (v->shape.size() == 0) {
        VarPtr v1 = reshape(v, NanoVector{1});
        VarPtr z1 = scan_zero_like(v1.ptr);
        return reshape(z1.ptr, NanoVector{});
    }
    vector<string> indices;
    indices.reserve(v->shape.size());
    for (size_t i = 0; i < v->shape.size(); ++i)
        indices.push_back("i" + std::to_string(i));
    vector<string> ofd = {"1"};
    return reindex(v, v->shape, move(indices), 0.0, move(ofd), {});
}

static VarPtr scan_reshape_to(VarPtr v, const NanoVector& target) {
    if (nano_vector_content_eq(v->shape, target)) return v;
    return reshape(v.ptr, target);
}

static VarPtr scan_expand_init(Var* h0, const NanoVector& x_shape, int dim) {
    NanoVector sh1;
    for (size_t i = 0; i < x_shape.size(); ++i)
        sh1.push_back(static_cast<int>(i) == dim ? 1 : x_shape[i]);
    if (nano_vector_content_eq(h0->shape, sh1)) return VarPtr(h0);
    return reshape(h0, sh1);
}

static VarPtr scan_first_pos_mask(Var* ref, int dim) {
    bool one = true;
    VarPtr t1 = make_array(&one, NanoVector{1}, ns_bool);
    t1->device_id = ref->device_id;
    if (ref->placement.explicit_backend) t1->placement = ref->placement;
    t1->set_stop_grad();
    VarPtr mask = reindex(t1.ptr, ref->shape, vector<string>{"i" + std::to_string(dim)}, 0.0, {}, {});
    mask->set_stop_grad();
    return mask;
}

static VarPtr scan_mask_out_reset(VarPtr v, Var* reset_mask) {
    if (!reset_mask) return v;
    VarPtr z = scan_zero_like(v.ptr);
    return ternary(reset_mask, z.ptr, v.ptr);
}

void ScanOp::grads(Var** douts, VarPtr* dins) {
    if (!douts[0]) return;
    Var* dout = douts[0];
    const int64 L = x->shape[dim];
    const int init_idx = (kind == Affine) ? 2 : 1;
    if (L == 0) {
        dins[0] = scan_zero_like(x);
        if (kind == Affine) dins[1] = scan_zero_like(b);
        if (init_state) dins[init_idx] = scan_zero_like(init_state);
        return;
    }

    const int64 bpos = reverse ? (L - 1) : 0;
    VarPtr r_bwd;
    if (reset_mask) {
        r_bwd = previous(reset_mask, dim, !reverse, 0.0);
        r_bwd->set_stop_grad();
    }

    if (kind == Affine) {
        auto dh = scan_affine_with_opts(x, dout, dim, !reverse, nullptr, r_bwd.ptr);
        if (L <= 1) {
            if (!reverse && init_state) {
                auto h0_1 = scan_expand_init(init_state, x->shape, dim);
                auto da0 = binary(dh.ptr, h0_1.ptr, ns_multiply);
                dins[0] = scan_mask_out_reset(move(da0), reset_mask);
            } else {
                dins[0] = scan_zero_like(x);
            }
        } else {
            auto lhs = scan_slice_axis(reverse ? y : dh.ptr, dim, 1, L);
            auto rhs = scan_slice_axis(reverse ? dh.ptr : y, dim, 0, L - 1);
            auto prod = binary(lhs.ptr, rhs.ptr, ns_multiply);
            if (reset_mask) {
                auto r_tail = reverse ? scan_slice_axis(reset_mask, dim, 0, L - 1)
                                      : scan_slice_axis(reset_mask, dim, 1, L);
                prod = scan_mask_out_reset(move(prod), r_tail.ptr);
            }
            if (!reverse && init_state) {
                auto dh0 = scan_slice_axis(dh.ptr, dim, 0, 1);
                auto h0_1 = scan_expand_init(init_state, x->shape, dim);
                auto da0 = binary(dh0.ptr, h0_1.ptr, ns_multiply);
                if (reset_mask) {
                    auto r0 = scan_slice_axis(reset_mask, dim, 0, 1);
                    da0 = scan_mask_out_reset(move(da0), r0.ptr);
                }
                auto da0_pad = scan_pad_axis(da0.ptr, dim, 0, L);
                auto prod_pad = scan_pad_axis(prod.ptr, dim, 1, L);
                auto is_first = scan_first_pos_mask(x, dim);
                dins[0] = ternary(is_first.ptr, da0_pad.ptr, prod_pad.ptr);
            } else {
                dins[0] = scan_pad_axis(prod.ptr, dim, 1, L);
            }
        }
        if (init_state) {
            auto dhb = scan_slice_axis(dh.ptr, dim, bpos, bpos + 1);
            VarPtr di;
            if (!reverse) {
                auto a0 = scan_slice_axis(x, dim, 0, 1);
                di = binary(a0.ptr, dhb.ptr, ns_multiply);
            } else {
                di = move(dhb);
            }
            if (reset_mask) {
                auto rb = scan_slice_axis(reset_mask, dim, bpos, bpos + 1);
                di = scan_mask_out_reset(move(di), rb.ptr);
            }
            dins[2] = scan_reshape_to(move(di), init_state->shape);
        }
        dins[1] = move(dh);
        return;
    }

    if (kind == Add) {
        VarPtr dout_eff = (exclusive && reset_mask)
            ? scan_mask_out_reset(VarPtr(dout), reset_mask)
            : VarPtr(dout);
        VarPtr dx = scan_unary_with_opts(dout_eff.ptr, dim, Add, !reverse, exclusive,
                                         nullptr, r_bwd.ptr);
        if (init_state) {
            VarPtr di = scan_slice_axis(dx.ptr, dim, bpos, bpos + 1);
            if (exclusive) {
                auto db = scan_slice_axis(dout_eff.ptr, dim, bpos, bpos + 1);
                di = binary(db.ptr, di.ptr, ns_add);
            }
            if (reset_mask) {
                auto rb = scan_slice_axis(reset_mask, dim, bpos, bpos + 1);
                di = scan_mask_out_reset(move(di), rb.ptr);
            }
            dins[1] = scan_reshape_to(move(di), init_state->shape);
        }
        dins[0] = move(dx);
        return;
    }

    if (kind == Mul) {
        if (exclusive) {
            VarPtr dout_eff = reset_mask
                ? scan_mask_out_reset(VarPtr(dout), reset_mask)
                : VarPtr(dout);
            if (L <= 1) {
                dins[0] = scan_zero_like(x);
                if (init_state) {
                    auto db = scan_slice_axis(dout_eff.ptr, dim, bpos, bpos + 1);
                    if (reset_mask) {
                        auto rb = scan_slice_axis(reset_mask, dim, bpos, bpos + 1);
                        db = scan_mask_out_reset(move(db), rb.ptr);
                    }
                    dins[1] = scan_reshape_to(move(db), init_state->shape);
                }
                return;
            }
            if (!reverse) {
                auto x_head = scan_slice_axis(x, dim, 0, L - 1);
                auto dy_tail = scan_slice_axis(dout_eff.ptr, dim, 1, L);
                VarPtr r_bwd_head = reset_mask ? scan_slice_axis(reset_mask, dim, 1, L) : VarPtr();
                auto dh_head = scan_affine_with_opts(x_head.ptr, dy_tail.ptr, dim, true,
                                                     nullptr, r_bwd_head.ptr);
                auto p_head = scan_slice_axis(y, dim, 0, L - 1);
                auto dx_head = binary(p_head.ptr, dh_head.ptr, ns_multiply);
                dins[0] = scan_pad_axis(dx_head.ptr, dim, 0, L);
                if (init_state) {
                    auto d0 = scan_slice_axis(dout_eff.ptr, dim, 0, 1);
                    auto x0 = scan_slice_axis(x, dim, 0, 1);
                    auto dh0 = scan_slice_axis(dh_head.ptr, dim, 0, 1);
                    auto di = binary(d0.ptr, binary(x0.ptr, dh0.ptr, ns_multiply).ptr, ns_add);
                    if (reset_mask) {
                        auto r0 = scan_slice_axis(reset_mask, dim, 0, 1);
                        di = scan_mask_out_reset(move(di), r0.ptr);
                    }
                    dins[1] = scan_reshape_to(move(di), init_state->shape);
                }
                return;
            }
            auto x_prev_tail = scan_slice_axis(x, dim, 0, L - 1);
            auto dy_head = scan_slice_axis(dout_eff.ptr, dim, 0, L - 1);
            VarPtr r_bwd_tail = reset_mask ? scan_slice_axis(reset_mask, dim, 0, L - 1) : VarPtr();
            auto dh_tail = scan_affine_with_opts(x_prev_tail.ptr, dy_head.ptr, dim, false,
                                                 nullptr, r_bwd_tail.ptr);
            auto p_tail = scan_slice_axis(y, dim, 1, L);
            auto dx_tail = binary(p_tail.ptr, dh_tail.ptr, ns_multiply);
            dins[0] = scan_pad_axis(dx_tail.ptr, dim, 1, L);
            if (init_state) {
                auto dl = scan_slice_axis(dout_eff.ptr, dim, L - 1, L);
                auto xl = scan_slice_axis(x, dim, L - 1, L);
                auto dhl = scan_slice_axis(dh_tail.ptr, dim, L - 2, L - 1);
                auto di = binary(dl.ptr, binary(xl.ptr, dhl.ptr, ns_multiply).ptr, ns_add);
                if (reset_mask) {
                    auto rl = scan_slice_axis(reset_mask, dim, L - 1, L);
                    di = scan_mask_out_reset(move(di), rl.ptr);
                }
                dins[1] = scan_reshape_to(move(di), init_state->shape);
            }
            return;
        }
        auto prefix = scan_unary_with_opts(x, dim, Mul, reverse, true, init_state, reset_mask);
        VarPtr dh;
        if (!reverse) {
            dh = scan_affine_with_opts(x, dout, dim, true, nullptr, r_bwd.ptr);
        } else {
            auto x_prev = previous(x, dim, false);
            dh = scan_affine_with_opts(x_prev.ptr, dout, dim, false, nullptr, r_bwd.ptr);
        }
        dins[0] = binary(prefix.ptr, dh.ptr, ns_multiply);
        if (init_state) {
            auto xb = scan_slice_axis(x, dim, bpos, bpos + 1);
            auto dhb = scan_slice_axis(dh.ptr, dim, bpos, bpos + 1);
            auto di = binary(xb.ptr, dhb.ptr, ns_multiply);
            if (reset_mask) {
                auto rb = scan_slice_axis(reset_mask, dim, bpos, bpos + 1);
                di = scan_mask_out_reset(move(di), rb.ptr);
            }
            dins[1] = scan_reshape_to(move(di), init_state->shape);
        }
        return;
    }

    // Max / Min: the latest equal value (including a new NaN) owns the prefix.
    // Sum adjoints back to each winner, stopping at the next winner or reset.
    VarPtr dout_eff = (exclusive && reset_mask)
        ? scan_mask_out_reset(VarPtr(dout), reset_mask)
        : VarPtr(dout);
    VarPtr dy = exclusive ? previous(dout_eff.ptr, dim, !reverse) : VarPtr(dout);
    auto inclusive = exclusive
        ? scan_unary_with_opts(x, dim, kind, reverse, false, init_state, reset_mask)
        : VarPtr(y);
    auto wins = binary(binary(x, inclusive.ptr, ns_equal).ptr,
                       binary(x, x, ns_not_equal).ptr, ns_logical_or);
    auto propagate = unary(unary(wins.ptr, ns_logical_not).ptr, x->dtype());
    VarPtr dh = reverse
        ? scan_affine_with_opts(previous(propagate.ptr, dim, false).ptr, dy.ptr, dim, false,
                                nullptr, r_bwd.ptr)
        : scan_affine_with_opts(propagate.ptr, dy.ptr, dim, true, nullptr, r_bwd.ptr);
    dins[0] = ternary(wins.ptr, dh.ptr, scan_zero_like(dh.ptr).ptr);
    if (init_state) {
        auto wb = scan_slice_axis(wins.ptr, dim, bpos, bpos + 1);
        auto dhb = scan_slice_axis(dh.ptr, dim, bpos, bpos + 1);
        VarPtr carry_grad = ternary(wb.ptr, scan_zero_like(dhb.ptr).ptr, dhb.ptr);
        VarPtr di = exclusive
            ? binary(scan_slice_axis(dout_eff.ptr, dim, bpos, bpos + 1).ptr,
                     carry_grad.ptr, ns_add)
            : move(carry_grad);
        if (reset_mask) {
            auto rb = scan_slice_axis(reset_mask, dim, bpos, bpos + 1);
            di = scan_mask_out_reset(move(di), rb.ptr);
        }
        dins[1] = scan_reshape_to(move(di), init_state->shape);
    }
}

VarPtr ScanOp::grad(Var*, Var* dout, Var*, int v_index) {
    if (v_index == 0 && !init_state && !reset_mask && kind == Add)
        return scan(dout, dim, Add, !reverse, exclusive);
    VarPtr edges[4];
    grads(&dout, edges);
    return (v_index >= 0 && v_index < 4) ? move(edges[v_index]) : VarPtr();
}

} // namespace jittor
