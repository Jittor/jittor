// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#if defined(IS_CUDA) && !defined(IS_COREX)
#include "ops/cuda_decode_common.h"
#include "ops/binary_op.h"
#include "ops/reduce_op.h"
#include "ops/ternary_op.h"
#include "ops/unary_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/clone_op.h"
#include <algorithm>
#include <unordered_map>

namespace jittor {
using namespace compat_fast_detail;

namespace cuda_decode_ops {
bool try_cuda_eager_materialize_flat_cat(
    VarHolder* dh, VarHolder* owner_to_sync
) {
    if (!dh || !dh->var || keep_graph || graph_capture_active()
            || state_capture_active() || save_mem || profiler_enable
            || step_trace_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    VarHolder* oh = owner_to_sync ? owner_to_sync : dh;
    if (!owner_to_sync && dh->var && !dh->var->is_finished()) {
        if (auto* dcop = dynamic_cast<CloneOp*>(dh->var->input())) {
            if (!dcop->_inputs.empty() && !op_has_control_deps(dcop)) {
                Var* cand = dcop->inputs().front();
                if (cand && !cand->is_finished() && cand->holder) {
                    oh = cand->holder;
                }
            }
        }
    }
    Var* ov = oh->var;
    if (!ov || ov->is_finished() || ov->shape.size() != 1 || ov->num <= 0
            || !ov->is_stop_grad()
            || ov->share_src || ov->share_next || ov->capture_owners
            || oh->view || oh->views
            || ov->flag(VarFlags::_kept) || ov->flag(VarFlags::_execution_failed))
        return false;
    static const bool has_fcatn = has_op("fast_cat_n");
    if (!has_fcatn) return false;
    static const OpId fcatn_id = get_op_id("fast_cat_n");
    Op* prod = ov->input();
    if (!prod || !prod->is_op(fcatn_id) || op_has_control_deps(prod)
            || !prod->saved_storage_versions.empty())
        return false;
    const int n_in = static_cast<int>(prod->_inputs.size());
    if (n_in < 2 || n_in > 64) return false;

    const NanoString dt = ov->dtype();
    const size_t elem_bytes = ov->dsize();
    if (elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8) return false;

    const void* ptrs[64];
    int64_t dim_bytes[64];
    int dev_id = -1;
    int64_t total = 0;
    int i = 0;
    for (Var* iv : prod->inputs()) {
        if (!iv || !iv->is_finished() || !iv->mem_ptr || !iv->allocator
                || !iv->allocator->is_cuda() || !iv->is_contiguous()
                || iv->dtype() != dt || iv->shape.size() != 1 || iv->num <= 0
                || iv->flag(VarFlags::_kept) || iv->flag(VarFlags::_execution_failed))
            return false;
        const int d = iv->device_id < 0
            ? allocation_device(iv->allocator).index : iv->device_id;
        if (d < 0 || d >= 64) return false;
        if (dev_id < 0) dev_id = d;
        else if (dev_id != d) return false;
        ptrs[i] = iv->mem_ptr;
        dim_bytes[i] = static_cast<int64_t>(iv->num) * static_cast<int64_t>(elem_bytes);
        total += iv->num;
        ++i;
    }
    if (dev_id < 0 || total != ov->num) return false;

    // Every consumer of `ov` must be a zero-copy CloneOp whose holder can be rebound.
    struct SibClone {
        VarHolder* holder;
        bool is_data_alias;
    };
    vector<SibClone> sibs;
    for (Op* out_op : ov->_outputs) {
        auto* cop = dynamic_cast<CloneOp*>(out_op);
        if (!cop || cop->_outputs.empty() || op_has_control_deps(cop)
                || !cop->saved_storage_versions.empty())
            return false;
        Var* cv = cop->outputs().front();
        if (!cv || cv->is_finished() || !cv->holder || !cv->_outputs.empty()
                || cv->capture_owners || cv->flag(VarFlags::_kept)
                || cv->flag(VarFlags::_execution_failed)
                || cv->holder->view || cv->holder->views
                || !cv->is_stop_grad()
                || cv->shape != ov->shape || cv->dtype() != dt)
            return false;
        sibs.push_back({cv->holder, cop->preserve_storage_version || cv->holder == dh});
    }
    if (oh == dh && !sibs.empty()) return false;

    auto saved_ver = ov->storage_version_token();
    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        out = alloc_cuda_var(ov->shape, dt, dev_id);
        cuda_fast_cat_n_contig(ptrs, dim_bytes, n_in, out->mem_ptr, 1);
    }
    if (saved_ver) {
        out->set_storage_version(saved_ver);
    }
    VarHolder tmp_owner(std::move(out));
    oh->assign(&tmp_owner);
    for (const auto& sib : sibs) {
        if (sib.is_data_alias) {
            std::unique_ptr<VarHolder> alias(oh->storage_data_alias());
            sib.holder->assign(alias.get());
        } else {
            VarPtr vp(oh->var->shape, oh->var->dtype());
            vp->storage_strides = oh->var->storage_strides;
            if (!materialize_shared_storage_alias(
                    vp.ptr, oh->var, 0,
                    /*share_version=*/true, /*inherit_placement=*/true)) {
                return false;
            }
            vp->set_flag(VarFlags::_stop_fuse, 1);
            vp->set_stop_grad();
            vp->finish_pending_liveness();
            VarHolder tmp_sib(std::move(vp));
            sib.holder->assign(&tmp_sib);
        }
    }
    return true;
}
} // namespace cuda_decode_ops

bool try_cuda_eager_eval_scalar_dag_to_var(Var* root, VarPtr& out_var) {
    if (!root || root->is_finished()) return false;
    if (keep_graph || graph_capture_active() || state_capture_active()
            || save_mem || profiler_enable || step_trace_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    if (root->num != 1 || root->dtype() != ns_float32
            || root->is_meta || root->flag(VarFlags::_kept)
            || root->flag(VarFlags::_execution_failed))
        return false;
    if (root->placement.explicit_backend
            && root->placement.device.backend != BackendId::Cuda)
        return false;

    static const bool has_reshape = has_op("reshape");
    static const bool has_broadcast = has_op("broadcast_to");
    static const bool has_clone = has_op("clone");
    static const bool has_fcatn = has_op("fast_cat_n");
    static const bool has_concat = has_op("concat");
    static const OpId reshape_id = has_reshape ? get_op_id("reshape") : OpId{};
    static const OpId broadcast_id = has_broadcast ? get_op_id("broadcast_to") : OpId{};
    static const OpId clone_id = has_clone ? get_op_id("clone") : OpId{};
    static const OpId fcatn_id = has_fcatn ? get_op_id("fast_cat_n") : OpId{};
    static const OpId concat_id = has_concat ? get_op_id("concat") : OpId{};

    enum class SNodeKind : int {
        FinishedF32 = 0,
        ConstF32 = 1,
        BinaryF32 = 2,
        UnaryF32 = 3,
        L2NormToF32 = 4, // sum of squares (or sqrt thereof) of <=32 finished f32/f64 leaves
        TernaryF32 = 5,  // where(cond_bool, a_f32, b_f32)
        PredF32 = 6,     // isnan / isinf / isfinite on f32 -> bool (uint8)
        BoolBinary = 7,  // logical_and / logical_or / logical_xor on bool -> bool
        BoolUnary = 8,   // logical_not on bool -> bool
        FinishedBool = 9,
    };
    struct SNode {
        SNodeKind kind;
        const void* leaf_ptr;
        float cval;
        int op_code; // FastBinaryOp, FastUnaryOp, take_sqrt, pred_op, or bitwise_op
        int lhs;
        int rhs;
        int third;      // cond idx for TernaryF32
        int norm_count;
        int norm_start; // index into norm_ptrs / norm_dtypes
    };

    constexpr int kMaxNodes = 64;
    constexpr int kMaxNormLeaves = 64;
    struct Builder {
        SNode nodes[kMaxNodes];
        int node_count = 0;
        const void* norm_ptrs[kMaxNormLeaves];
        uint8_t norm_dtypes[kMaxNormLeaves];
        int norm_ptrs_count = 0;
        int dev_id = -1;
        std::unordered_map<const Var*, int> memo;

        int push(const SNode& nd) {
            if (node_count >= kMaxNodes) return -1;
            int idx = node_count++;
            nodes[idx] = nd;
            return idx;
        }

        bool check_finished_leaf(Var* v, uint8_t& out_dt_code) {
            if (!v || !v->is_finished() || !v->mem_ptr || !v->allocator
                    || !v->allocator->is_cuda() || v->num != 1
                    || v->flag(VarFlags::_execution_failed))
                return false;
            if (v->dtype() == ns_float32) out_dt_code = 0;
            else if (v->dtype() == ns_float64) out_dt_code = 3;
            else if (v->dtype() == ns_bool) out_dt_code = 5;
            else return false;
            const int d = v->device_id < 0
                ? allocation_device(v->allocator).index : v->device_id;
            if (d < 0 || d >= 64) return false;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) return false;
            return true;
        }

        Var* unwrap(Var* v) {
            for (int hops = 0; hops < 8 && v && !v->is_finished(); ++hops) {
                Op* op = v->input();
                if (!op || op_has_control_deps(op)) return nullptr;
                if (op->_inputs.empty()) break;
                if ((has_reshape && op->is_op(reshape_id))
                        || (has_broadcast && op->is_op(broadcast_id))
                        || (has_clone && op->is_op(clone_id))) {
                    Var* prev = op->inputs().front();
                    if (!prev || prev->num != 1 || prev->dtype() != v->dtype()) break;
                    v = prev;
                    continue;
                }
                break;
            }
            return v;
        }

        // Match ReduceOp(add) over BinaryOp(mul x==y or pow 2.0) over FastCatN/Concat
        // of finished f32 or f64 1-element CUDA leaves.
        // Output is always f32 (computed with f64 accumulation inside cuda_fast_multi_tensor_norm).
        int try_match_l2_sum_sq(Var* v, NanoString expect_dt, bool take_sqrt) {
            v = unwrap(v);
            if (!v || v->is_finished() || v->dtype() != expect_dt || v->num != 1) return -1;
            if (expect_dt != ns_float32 && expect_dt != ns_float64) return -1;
            auto* rop = dynamic_cast<ReduceOp*>(v->input());
            if (!rop || rop->ns != ns_add || op_has_control_deps(rop) || !rop->x)
                return -1;
            Var* rx = rop->x;
            if (rx->is_finished() || rx->dtype() != expect_dt || rx->num <= 0) return -1;
            auto* pop = dynamic_cast<BinaryOp*>(rx->input());
            if (!pop || op_has_control_deps(pop) || pop->layout_value || !pop->x || !pop->y)
                return -1;
            bool is_square = (pop->ns == ns_multiply && pop->x == pop->y);
            if (!is_square) {
                if (pop->ns != ns_pow) return -1;
                Var* exp_v = pop->y;
                for (int h = 0; h < 6 && exp_v && !exp_v->is_finished(); ++h) {
                    Op* eop = exp_v->input();
                    if (!eop || op_has_control_deps(eop) || eop->_inputs.empty()) break;
                    if ((has_broadcast && eop->is_op(broadcast_id))
                            || (has_reshape && eop->is_op(reshape_id))
                            || (has_clone && eop->is_op(clone_id))) {
                        exp_v = eop->inputs().front();
                        continue;
                    }
                    break;
                }
                if (!exp_v || exp_v->is_finished() || exp_v->num != 1) return -1;
                auto* exp_aop = dynamic_cast<ArrayOp*>(exp_v->input());
                double exp_val = 0.0;
                if (!exp_aop || !cuda_decode_ops::extract_scalar_array_op_double(exp_aop, exp_val)
                        || exp_val != 2.0)
                    return -1;
            }
            Var* cat_v = pop->x;
            if (cat_v->is_finished() || cat_v->dtype() != expect_dt) return -1;
            Op* cat_op = cat_v->input();
            if (!cat_op || op_has_control_deps(cat_op)) return -1;
            if (!((has_fcatn && cat_op->is_op(fcatn_id))
                    || (has_concat && cat_op->is_op(concat_id))))
                return -1;
            const int cnt = static_cast<int>(cat_op->_inputs.size());
            if (cnt <= 0 || cnt > 32 || norm_ptrs_count + cnt > kMaxNormLeaves) return -1;
            if (cat_v->num != cnt) return -1;
            const uint8_t want_code = (expect_dt == ns_float64) ? 3 : 0;
            const int start = norm_ptrs_count;
            for (Var* raw_in : cat_op->inputs()) {
                Var* lv = unwrap(raw_in);
                uint8_t dt_code = 255;
                if (!check_finished_leaf(lv, dt_code) || dt_code != want_code) {
                    norm_ptrs_count = start;
                    return -1;
                }
                norm_ptrs[norm_ptrs_count] = lv->mem_ptr;
                norm_dtypes[norm_ptrs_count] = dt_code;
                ++norm_ptrs_count;
            }
            return push(SNode{SNodeKind::L2NormToF32, nullptr, 0.0f,
                              take_sqrt ? 1 : 0, -1, -1, -1, cnt, start});
        }

        int build_bool(Var* v, int depth) {
            if (depth > 16 || node_count >= kMaxNodes || !v || v->num != 1) return -1;
            v = unwrap(v);
            if (!v || v->dtype() != ns_bool) return -1;
            auto it = memo.find(v);
            if (it != memo.end()) return it->second;
            int idx = -1;
            if (v->is_finished()) {
                uint8_t dt_code = 255;
                if (!check_finished_leaf(v, dt_code) || dt_code != 5) return -1;
                idx = push(SNode{SNodeKind::FinishedBool, v->mem_ptr, 0.0f, -1, -1, -1, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            Op* op = v->input();
            if (!op || op_has_control_deps(op)) return -1;
            if (auto* uop = dynamic_cast<UnaryOp*>(op)) {
                if (uop->layout_value || !uop->x || uop->x->num != 1) return -1;
                if (uop->ns == ns_isnan || uop->ns == ns_isinf || uop->ns == ns_isfinite) {
                    int xi = build_f32(uop->x, depth + 1);
                    if (xi < 0) return -1;
                    int pop = (uop->ns == ns_isnan) ? 0 : (uop->ns == ns_isinf ? 1 : 2);
                    idx = push(SNode{SNodeKind::PredF32, nullptr, 0.0f, pop, xi, -1, -1, 0, 0});
                    if (idx >= 0) memo.emplace(v, idx);
                    return idx;
                }
                if (uop->ns == ns_logical_not) {
                    int xi = build_bool(uop->x, depth + 1);
                    if (xi < 0) return -1;
                    idx = push(SNode{SNodeKind::BoolUnary, nullptr, 0.0f, 9, xi, -1, -1, 0, 0});
                    if (idx >= 0) memo.emplace(v, idx);
                    return idx;
                }
                return -1;
            }
            if (auto* bop = dynamic_cast<BinaryOp*>(op)) {
                if (bop->layout_value || !bop->x || !bop->y
                        || bop->x->num != 1 || bop->y->num != 1)
                    return -1;
                int bw_op = -1;
                if (bop->ns == ns_logical_and) bw_op = 6;
                else if (bop->ns == ns_logical_or) bw_op = 7;
                else if (bop->ns == ns_logical_xor) bw_op = 8;
                else return -1;
                int li = build_bool(bop->x, depth + 1);
                if (li < 0) return -1;
                int ri = build_bool(bop->y, depth + 1);
                if (ri < 0) return -1;
                idx = push(SNode{SNodeKind::BoolBinary, nullptr, 0.0f, bw_op, li, ri, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            return -1;
        }

        int build_f32(Var* v, int depth) {
            if (depth > 16 || node_count >= kMaxNodes || !v || v->num != 1) return -1;
            v = unwrap(v);
            if (!v || v->dtype() != ns_float32) return -1;
            auto it = memo.find(v);
            if (it != memo.end()) return it->second;
            int idx = -1;
            if (v->is_finished()) {
                uint8_t dt_code = 255;
                if (!check_finished_leaf(v, dt_code) || dt_code != 0) return -1;
                idx = push(SNode{SNodeKind::FinishedF32, v->mem_ptr, 0.0f, -1, -1, -1, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            Op* op = v->input();
            if (!op || op_has_control_deps(op)) return -1;
            if (auto* aop = dynamic_cast<ArrayOp*>(op)) {
                double val = 0.0;
                if (!cuda_decode_ops::extract_scalar_array_op_double(aop, val))
                    return -1;
                // v->dtype() is already ns_float32, so ArrayOp lowers the host constant
                // to static_cast<float>(val) (e.g. eps=1e-6).
                idx = push(SNode{SNodeKind::ConstF32, nullptr, static_cast<float>(val),
                                 -1, -1, -1, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            if (auto* top = dynamic_cast<TernaryOp*>(op)) {
                if (!top->cond || !top->x || !top->y
                        || top->cond->num != 1 || top->x->num != 1 || top->y->num != 1)
                    return -1;
                int ci = build_bool(top->cond, depth + 1);
                if (ci < 0) return -1;
                int ai = build_f32(top->x, depth + 1);
                if (ai < 0) return -1;
                int bi = build_f32(top->y, depth + 1);
                if (bi < 0) return -1;
                idx = push(SNode{SNodeKind::TernaryF32, nullptr, 0.0f, -1, ai, bi, ci, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            if (auto* bop = dynamic_cast<BinaryOp*>(op)) {
                if (bop->layout_value || !bop->x || !bop->y
                        || bop->x->num != 1 || bop->y->num != 1)
                    return -1;
                // Fused pow(sum_sq_f32, 0.5) -> L2NormToF32(take_sqrt=1)
                if (bop->ns == ns_pow) {
                    Var* ev = unwrap(bop->y);
                    if (ev && !ev->is_finished() && ev->num == 1) {
                        if (auto* eaop = dynamic_cast<ArrayOp*>(ev->input())) {
                            double eval = 0.0;
                            if (cuda_decode_ops::extract_scalar_array_op_double(eaop, eval) && eval == 0.5) {
                                int fused = try_match_l2_sum_sq(bop->x, ns_float32, true);
                                if (fused >= 0) {
                                    memo.emplace(v, fused);
                                    return fused;
                                }
                            }
                        }
                    }
                }
                FastBinaryOp fop;
                if (bop->ns == ns_add) fop = FastBinaryOp::Add;
                else if (bop->ns == ns_subtract) fop = FastBinaryOp::Sub;
                else if (bop->ns == ns_multiply) fop = FastBinaryOp::Mul;
                else if (bop->ns == ns_divide) fop = FastBinaryOp::Div;
                else if (bop->ns == ns_pow) fop = FastBinaryOp::Pow;
                else if (bop->ns == ns_minimum) fop = FastBinaryOp::Minimum;
                else if (bop->ns == ns_maximum) fop = FastBinaryOp::Maximum;
                else return -1;
                int li = build_f32(bop->x, depth + 1);
                if (li < 0) return -1;
                int ri = build_f32(bop->y, depth + 1);
                if (ri < 0) return -1;
                idx = push(SNode{SNodeKind::BinaryF32, nullptr, 0.0f,
                                 static_cast<int>(fop), li, ri, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            if (auto* uop = dynamic_cast<UnaryOp*>(op)) {
                if (uop->layout_value || !uop->x || uop->x->num != 1) return -1;
                // Cast from f64 L2 sum-of-squares reduction to f32:
                // e.g. stack(f64_norms).pow(2.0).sum().float()
                if ((uop->ns == ns_cast || uop->ns == ns_float32) && uop->x->dtype() == ns_float64) {
                    int fused = try_match_l2_sum_sq(uop->x, ns_float64, false);
                    if (fused >= 0) {
                        memo.emplace(v, fused);
                        return fused;
                    }
                    return -1;
                }
                if (uop->ns == ns_sqrt) {
                    int fused = try_match_l2_sum_sq(uop->x, ns_float32, true);
                    if (fused >= 0) {
                        memo.emplace(v, fused);
                        return fused;
                    }
                }
                FastUnaryOp fop;
                if (uop->ns == ns_sqrt) fop = FastUnaryOp::Sqrt;
                else if (uop->ns == ns_abs) fop = FastUnaryOp::Abs;
                else if (uop->ns == ns_negative) fop = FastUnaryOp::Neg;
                else return -1;
                int xi = build_f32(uop->x, depth + 1);
                if (xi < 0) return -1;
                idx = push(SNode{SNodeKind::UnaryF32, nullptr, 0.0f,
                                 static_cast<int>(fop), xi, -1, -1, 0, 0});
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            if (dynamic_cast<ReduceOp*>(op)) {
                idx = try_match_l2_sum_sq(v, ns_float32, false);
                if (idx >= 0) memo.emplace(v, idx);
                return idx;
            }
            return -1;
        }
    };

    Builder b;
    const int root_idx = b.build_f32(root, 0);
    if (root_idx < 0 || b.dev_id < 0) return false;

    Device dev{BackendId::Cuda, b.dev_id};
    VarPtr out;
    {
        FastEagerCudaScope scope(b.dev_id, true);
        out = alloc_cuda_var(root->shape, ns_float32, b.dev_id, root->shape.size() == 0);
        // Scratch layout: first 64 * 16 = 1024 bytes for intermediate scalar slots,
        // remaining 512 * sizeof(double) = 4096 bytes for multi_tensor_norm partials.
        Allocation scratch(get_allocator(dev, true), 1024 + 512 * sizeof(double));
        if (!scratch.ptr) return false;
        char* slot_base = static_cast<char*>(scratch.ptr);
        void* norm_scratch = slot_base + 1024;
        int next_slot = 0;
        const void* eval_cache[kMaxNodes];
        for (int i = 0; i < b.node_count; ++i) eval_cache[i] = nullptr;

        auto alloc_slot = [&]() -> void* {
            if (next_slot >= 64) return nullptr;
            return slot_base + static_cast<size_t>(next_slot++) * 16;
        };

        auto eval_node = [&](auto&& self, int idx, void* target) -> const void* {
            if (!target && eval_cache[idx]) return eval_cache[idx];
            const SNode& nd = b.nodes[idx];
            const void* res = nullptr;
            if (nd.kind == SNodeKind::FinishedF32) {
                if (target) {
                    BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                    backend_copy_async(target, dev, nd.leaf_ptr, dev, sizeof(float), stream);
                    res = target;
                } else {
                    res = nd.leaf_ptr;
                }
            } else if (nd.kind == SNodeKind::FinishedBool) {
                if (target) {
                    BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                    backend_copy_async(target, dev, nd.leaf_ptr, dev, sizeof(uint8_t), stream);
                    res = target;
                } else {
                    res = nd.leaf_ptr;
                }
            } else if (nd.kind == SNodeKind::ConstF32) {
                float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                int64_t stride0 = 1, start0 = 0, len0 = 1, step0 = 1;
                cuda_fast_slice_fill(dst_p, &stride0, &start0, &len0, &step0, 1,
                                     static_cast<double>(nd.cval), 0);
                res = dst_p;
            } else if (nd.kind == SNodeKind::L2NormToF32) {
                float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                int64_t numels[32];
                for (int i = 0; i < nd.norm_count; ++i) numels[i] = 1;
                cuda_fast_multi_tensor_norm(
                    b.norm_ptrs + nd.norm_start, numels, b.norm_dtypes + nd.norm_start,
                    nd.norm_count, dst_p, norm_scratch, 0, nd.op_code, 2.0);
                res = dst_p;
            } else if (nd.kind == SNodeKind::UnaryF32) {
                const float* xp = static_cast<const float*>(self(self, nd.lhs, nullptr));
                if (!xp) return nullptr;
                float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_unary_f32(
                    static_cast<FastUnaryOp>(nd.op_code), xp, dst_p, 1, 0.0f, 0.0f, 0);
                res = dst_p;
            } else if (nd.kind == SNodeKind::PredF32) {
                const float* xp = static_cast<const float*>(self(self, nd.lhs, nullptr));
                if (!xp) return nullptr;
                uint8_t* dst_p = static_cast<uint8_t*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_predicate(xp, dst_p, 1, nd.op_code, 0);
                res = dst_p;
            } else if (nd.kind == SNodeKind::BoolUnary) {
                const uint8_t* xp = static_cast<const uint8_t*>(self(self, nd.lhs, nullptr));
                if (!xp) return nullptr;
                uint8_t* dst_p = static_cast<uint8_t*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_bitwise(xp, xp, dst_p, 1, nd.op_code, 5);
                res = dst_p;
            } else if (nd.kind == SNodeKind::BoolBinary) {
                const uint8_t* lp = static_cast<const uint8_t*>(self(self, nd.lhs, nullptr));
                const uint8_t* rp = static_cast<const uint8_t*>(self(self, nd.rhs, nullptr));
                if (!lp || !rp) return nullptr;
                uint8_t* dst_p = static_cast<uint8_t*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_bitwise(lp, rp, dst_p, 1, nd.op_code, 5);
                res = dst_p;
            } else if (nd.kind == SNodeKind::TernaryF32) {
                const uint8_t* cp = static_cast<const uint8_t*>(self(self, nd.third, nullptr));
                const float* ap = static_cast<const float*>(self(self, nd.lhs, nullptr));
                const float* bp = static_cast<const float*>(self(self, nd.rhs, nullptr));
                if (!cp || !ap || !bp) return nullptr;
                float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                if (!dst_p) return nullptr;
                cuda_fast_where(cp, ap, bp, dst_p, 1, sizeof(float));
                res = dst_p;
            } else {
                // BinaryF32
                const SNode& lnd = b.nodes[nd.lhs];
                const SNode& rnd = b.nodes[nd.rhs];
                const auto fop = static_cast<FastBinaryOp>(nd.op_code);
                if (rnd.kind == SNodeKind::ConstF32 && (fop == FastBinaryOp::Add
                        || fop == FastBinaryOp::Sub || fop == FastBinaryOp::Mul
                        || fop == FastBinaryOp::Div)) {
                    const float* lp = static_cast<const float*>(self(self, nd.lhs, nullptr));
                    if (!lp) return nullptr;
                    if ((fop == FastBinaryOp::Mul || fop == FastBinaryOp::Div) && rnd.cval == 1.0f) {
                        if (target) {
                            if (target != lp) {
                                BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                                backend_copy_async(target, dev, lp, dev, sizeof(float), stream);
                            }
                            res = target;
                        } else {
                            res = lp;
                        }
                    } else {
                        float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                        if (!dst_p) return nullptr;
                        if (dst_p != lp) {
                            BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                            backend_copy_async(dst_p, dev, lp, dev, sizeof(float), stream);
                        }
                        FastInplaceOp ip = (fop == FastBinaryOp::Add) ? FastInplaceOp::Add
                            : (fop == FastBinaryOp::Sub) ? FastInplaceOp::Sub
                            : (fop == FastBinaryOp::Mul) ? FastInplaceOp::Mul
                            : FastInplaceOp::Div;
                        cuda_fast_inplace_scalar(ip, dst_p, static_cast<double>(rnd.cval), 0, 1, 0);
                        res = dst_p;
                    }
                } else if (lnd.kind == SNodeKind::ConstF32 && (fop == FastBinaryOp::Add
                        || fop == FastBinaryOp::Mul)) {
                    const float* rp = static_cast<const float*>(self(self, nd.rhs, nullptr));
                    if (!rp) return nullptr;
                    float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                    if (!dst_p) return nullptr;
                    if (dst_p != rp) {
                        BackendStream stream = backend_stream(dev, BackendStreamKind::Compute);
                        backend_copy_async(dst_p, dev, rp, dev, sizeof(float), stream);
                    }
                    FastInplaceOp ip = (fop == FastBinaryOp::Add)
                        ? FastInplaceOp::Add : FastInplaceOp::Mul;
                    cuda_fast_inplace_scalar(ip, dst_p, static_cast<double>(lnd.cval), 0, 1, 0);
                    res = dst_p;
                } else {
                    const float* lp = static_cast<const float*>(self(self, nd.lhs, nullptr));
                    const float* rp = static_cast<const float*>(self(self, nd.rhs, nullptr));
                    if (!lp || !rp) return nullptr;
                    float* dst_p = static_cast<float*>(target ? target : alloc_slot());
                    if (!dst_p) return nullptr;
                    cuda_fast_binary_f32(fop, lp, rp, dst_p, 1);
                    res = dst_p;
                }
            }
            if (!target && res) eval_cache[idx] = res;
            return res;
        };

        if (!eval_node(eval_node, root_idx, out->mem_ptr))
            return false;
    }
    out_var = std::move(out);
    return true;
}

namespace cuda_decode_ops {
bool try_cuda_eager_eval_scalar_dag(VarHolder* sh) {
    if (!sh || !sh->var || sh->var->is_finished()) return false;
    Var* root = sh->var;
    if (!root->_outputs.empty() || root->share_src || root->share_next
            || root->capture_owners || sh->view || sh->views
            || !compat_fast_detail::var_holder_is_detached_or_no_grad(sh))
        return false;
    VarPtr out;
    if (!try_cuda_eager_eval_scalar_dag_to_var(root, out)) return false;
    auto saved_ver = root->storage_version_token();
    if (saved_ver) {
        out->set_storage_version(saved_ver);
    }
    VarHolder tmp_out(std::move(out));
    sh->assign(&tmp_out);
    return true;
}
} // namespace cuda_decode_ops

} // namespace jittor
#endif // defined(IS_CUDA) && !defined(IS_COREX)
