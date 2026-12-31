// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "core/common.h"
#include "core/op.h"
#include "core/executor.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_sequence_planner.h"
#include "runtime/graph_capture.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/reduce_op.h"
#include "ops/unary_op.h"
#include "ops/ternary_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/transpose_op.h"
#include "ops/op_register.h"
#include "mem/allocator.h"
#include "aclnn/aclnn.h"
#include "aclops/aclops.h"
#include "aclops/reindex_op_acl.h"

namespace jittor
{
    namespace
    {
        template<class Runner, bool UsesRegistry = true>
        class AclExecutionRunner : public Runner
        {
        public:
            using Runner::Runner;

            void run()
            {
                auto entry = acl_op_registry().end();
                if (UsesRegistry)
                {
                    entry = acl_op_registry().find(this->name);
                    INTERNAL_ASSERT(entry != acl_op_registry().end())
                        << "ACL launcher disappeared after preflight:" << this->name;
                }
                try
                {
                    this->setupInputDesc();
                    this->setupOutputDesc();
                    this->executeOp(entry);
                    this->cleanupDesc();
                }
                catch (...)
                {
                    aclrtSynchronizeStream(aclstream);
                    for (auto *tensor : this->inputTensors)
                        if (tensor) aclDestroyTensor(tensor);
                    for (auto *tensor : this->outputTensors)
                        if (tensor) aclDestroyTensor(tensor);
                    throw;
                }
            }
        };
    } // namespace

    struct SmallOpQueue
    {
        SmallVector<Op *, 32> buf;
        size_t head = 0;
        bool empty() const { return head >= buf.size(); }
        Op *front() const { return buf[head]; }
        void pop() { ++head; }
        void push(Op *op) { buf.push_back(op); }
    };

    void exec_acl_sequence(Op *op, const vector<Op *> &ops)
    {
        const int len = static_cast<int>(ops.size());
        SmallVector<int, 32> op_indeg;
        SmallVector<SmallVector<int, 4>, 32> out_edges;
        op_indeg.reserve(len);
        out_edges.reserve(len);
        for (int i = 0; i < len; ++i) {
            op_indeg.push_back(0);
            out_edges.emplace_back();
        }
        SmallVector<Var *, 32> internal_vars;
        SmallVector<int, 32> var_outdeg;
        SmallVector<int, 32> var_producer;
        SmallVector<uint8_t, 32> var_alloced;
        SmallOpQueue queue;

        auto find_op_idx = [&](Op *target) -> int {
            for (int i = 0; i < len; ++i)
                if (ops[i] == target) return i;
            return -1;
        };
        auto find_internal_var = [&](Var *v) -> int {
            for (size_t i = 0; i < internal_vars.size(); ++i)
                if (internal_vars[i] == v) return static_cast<int>(i);
            return -1;
        };

        for (int u = 0; u < len; ++u)
        {
            for (auto *out : ops[u]->outputs())
            {
                int vid = -1;
                for (int v = 0; v < len; ++v)
                {
                    for (auto *in : ops[v]->inputs())
                    {
                        if (in == out)
                        {
                            if (vid < 0)
                            {
                                vid = find_internal_var(out);
                                if (vid < 0)
                                {
                                    vid = static_cast<int>(internal_vars.size());
                                    internal_vars.push_back(out);
                                    var_outdeg.push_back(0);
                                    var_producer.push_back(u);
                                    var_alloced.push_back(0);
                                }
                            }
                            ++op_indeg[v];
                            ++var_outdeg[vid];
                            out_edges[u].push_back(v);
                        }
                    }
                }
            }
        }

        // Fold (1) ArrayOp(host scalar) -> [BroadcastToOp] -> BinaryOp into a
        // direct CANN scalar binary launch (aclnnAdds/Subs/Muls/Divs/*Scalar),
        // and (2) internal BroadcastToOp(1-elem) -> BinaryOp into direct 1-elem
        // broadcasting, avoiding H2D scalar copies and HBM aclnnExpand passes.
        struct ScalarBinaryFold
        {
            bool active = false;
            bool reverse_scalar = false;
            bool is_identity = false;
            bool is_square = false;
            int tensor_port = 0;
            int cast_op = -1;
            int bcast_op = -1;
            int array_op = -1;
            NanoString eff_ns = ns_add;
            NanoString scalar_dtype = ns_float32;
            alignas(8) char scalar_bytes[8] = {};
        };
        struct BcastBinaryFold
        {
            bool active = false;
            int folded_port = -1;
            int bcast_op = -1;
            Var *scalar_src = nullptr;
        };
        SmallVector<ScalarBinaryFold, 32> scalar_folds;
        SmallVector<BcastBinaryFold, 32> bcast_folds;
        SmallVector<uint8_t, 32> skip_op;
        SmallVector<uint8_t, 32> bcast_used_by_fold2;
        SmallVector<Var *, 32> silu_folds;
        scalar_folds.reserve(len);
        bcast_folds.reserve(len);
        skip_op.reserve(len);
        bcast_used_by_fold2.reserve(len);
        silu_folds.reserve(len);
        for (int i = 0; i < len; ++i)
        {
            scalar_folds.push_back(ScalarBinaryFold{});
            bcast_folds.push_back(BcastBinaryFold{});
            skip_op.push_back(0);
            bcast_used_by_fold2.push_back(0);
            silu_folds.push_back(nullptr);
        }

        auto scalar_binary_eff_ns = [](NanoString ns, int scalar_port, NanoString dtype,
                                       NanoString out_dtype, NanoString &eff,
                                       bool &reverse_scalar) -> bool {
            reverse_scalar = false;
            const bool is_float_dt =
                dtype == ns_float32 || dtype == ns_float16 || dtype == ns_bfloat16;
            if (!is_float_dt && dtype != ns_int32 && dtype != ns_int64)
                return false;
            if (ns == ns_add || ns == ns_multiply)
            {
                if (out_dtype != dtype) return false;
                eff = ns;
                return true;
            }
            if (ns == ns_subtract)
            {
                if (out_dtype != dtype) return false;
                eff = ns_subtract;
                reverse_scalar = (scalar_port == 0);
                return true;
            }
            if (ns == ns_divide)
            {
                if (scalar_port != 1 || !is_float_dt || out_dtype != dtype) return false;
                eff = ns_divide;
                return true;
            }
            if (ns == ns_mod)
            {
                if (scalar_port != 1 || out_dtype != dtype || dtype == ns_bfloat16) return false;
                eff = ns_mod;
                return true;
            }
            if (ns == ns_pow)
            {
                if (scalar_port != 1 || !is_float_dt || out_dtype != dtype) return false;
                eff = ns_pow;
                return true;
            }
            if (out_dtype != ns_bool) return false;
            if (ns == ns_equal || ns == ns_not_equal) { eff = ns; return true; }
            if (ns == ns_less) { eff = scalar_port == 1 ? ns_less : ns_greater; return true; }
            if (ns == ns_less_equal) { eff = scalar_port == 1 ? ns_less_equal : ns_greater_equal; return true; }
            if (ns == ns_greater) { eff = scalar_port == 1 ? ns_greater : ns_less; return true; }
            if (ns == ns_greater_equal) { eff = scalar_port == 1 ? ns_greater_equal : ns_less_equal; return true; }
            return false;
        };

        auto float32_to_fp16_bits = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
            int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = u & 0x007FFFFFu;
            if ((u & 0x7F800000u) == 0x7F800000u)
                return static_cast<uint16_t>(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
            if (exp <= 0) {
                if (exp < -10) return sign;
                mant |= 0x00800000u;
                int shift = 14 - exp;
                uint32_t half_m = mant >> shift;
                uint32_t rem = mant & ((1u << shift) - 1u);
                uint32_t halfway = 1u << (shift - 1);
                if (rem > halfway || (rem == halfway && (half_m & 1u))) half_m++;
                return static_cast<uint16_t>(sign | half_m);
            }
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            uint32_t round_bit = (mant >> 12) & 1u;
            uint32_t sticky = mant & 0x0FFFu;
            uint32_t half_m = mant >> 13;
            if (round_bit && (sticky || (half_m & 1u))) {
                half_m++;
                if (half_m == 0x0400u) {
                    half_m = 0;
                    exp++;
                    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                }
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
        };

        auto convert_host_scalar_ptr = [&](const void *ptr, NanoString src_dt, int src_dsize,
                                           NanoString dst_dt, char out_bytes[8]) -> bool {
            if (!ptr) return false;
            if (src_dt == dst_dt)
            {
                std::memcpy(out_bytes, ptr, src_dsize);
                return true;
            }
            double fval = 0.0;
            int64_t ival = 0;
            bool is_int_src = false;
            if (src_dt == ns_int32)
            {
                int32_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                ival = v;
                fval = static_cast<double>(v);
                is_int_src = true;
            }
            else if (src_dt == ns_int64)
            {
                std::memcpy(&ival, ptr, sizeof(ival));
                fval = static_cast<double>(ival);
                is_int_src = true;
            }
            else if (src_dt == ns_bool)
            {
                uint8_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                ival = v ? 1 : 0;
                fval = v ? 1.0 : 0.0;
                is_int_src = true;
            }
            else if (src_dt == ns_float32)
            {
                float v = 0.0f;
                std::memcpy(&v, ptr, sizeof(v));
                fval = static_cast<double>(v);
            }
            else if (src_dt == ns_float64)
            {
                std::memcpy(&fval, ptr, sizeof(fval));
            }
            else
            {
                return false;
            }
            if (dst_dt == ns_int64)
            {
                int64_t dst = 0;
                if (is_int_src)
                {
                    dst = ival;
                }
                else
                {
                    if (!std::isfinite(fval)
                        || fval < -9223372036854775808.0
                        || fval >= 9223372036854775808.0)
                        return false;
                    dst = static_cast<int64_t>(fval);
                }
                std::memcpy(out_bytes, &dst, sizeof(dst));
                return true;
            }
            if (dst_dt == ns_int32)
            {
                int32_t dst = 0;
                if (is_int_src)
                {
                    if (ival < std::numeric_limits<int32_t>::min()
                        || ival > std::numeric_limits<int32_t>::max())
                        return false;
                    dst = static_cast<int32_t>(ival);
                }
                else
                {
                    if (!std::isfinite(fval)
                        || fval < -2147483648.0
                        || fval > 2147483647.0)
                        return false;
                    dst = static_cast<int32_t>(fval);
                }
                std::memcpy(out_bytes, &dst, sizeof(dst));
                return true;
            }
            if (dst_dt == ns_float32)
            {
                float dst = static_cast<float>(fval);
                std::memcpy(out_bytes, &dst, sizeof(dst));
                return true;
            }
            if (dst_dt == ns_float16)
            {
                uint16_t h = float32_to_fp16_bits(static_cast<float>(fval));
                std::memcpy(out_bytes, &h, sizeof(h));
                return true;
            }
            if (dst_dt == ns_bfloat16)
            {
                float f = static_cast<float>(fval);
                uint32_t u = 0;
                std::memcpy(&u, &f, sizeof(u));
                uint16_t bf = 0;
                if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0)
                    bf = static_cast<uint16_t>((u >> 16) | 0x0040u);
                else
                    bf = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                std::memcpy(out_bytes, &bf, sizeof(bf));
                return true;
            }
            return false;
        };

        auto convert_host_scalar = [&](ArrayOp *aop, NanoString dst_dt, char out_bytes[8]) -> bool {
            if (!aop || aop->output->num != 1 || !aop->host_value_known())
                return false;
            return convert_host_scalar_ptr(
                aop->ptr<void>(), aop->output->dtype(), aop->output->dsize(), dst_dt, out_bytes);
        };

        auto is_identity_scalar = [&](NanoString eff_ns, bool rev_scalar, NanoString dt,
                                      const char bytes[8]) -> bool {
            if (eff_ns == ns_multiply || (eff_ns == ns_divide && !rev_scalar))
            {
                if (dt == ns_float32) {
                    uint32_t u = 0; std::memcpy(&u, bytes, 4);
                    return u == 0x3F800000u;
                }
                if (dt == ns_float16) {
                    uint16_t h = 0; std::memcpy(&h, bytes, 2);
                    return h == 0x3C00u;
                }
                if (dt == ns_bfloat16) {
                    uint16_t bf = 0; std::memcpy(&bf, bytes, 2);
                    return bf == 0x3F80u;
                }
                if (dt == ns_int32) {
                    int32_t v = 0; std::memcpy(&v, bytes, 4);
                    return v == 1;
                }
                if (dt == ns_int64) {
                    int64_t v = 0; std::memcpy(&v, bytes, 8);
                    return v == 1;
                }
                return false;
            }
            // Integer +/- 0 is exact; do NOT elide floating +/- 0.0 (-0.0 + 0.0 == +0.0).
            if (eff_ns == ns_add || (eff_ns == ns_subtract && !rev_scalar))
            {
                if (dt == ns_int32) {
                    int32_t v = 0; std::memcpy(&v, bytes, 4);
                    return v == 0;
                }
                if (dt == ns_int64) {
                    int64_t v = 0; std::memcpy(&v, bytes, 8);
                    return v == 0;
                }
            }
            return false;
        };


        auto is_exact_two_ptr = [](const void *ptr, NanoString src_dt) -> bool {
            if (!ptr) return false;
            if (src_dt == ns_int32) {
                int32_t v = 0; std::memcpy(&v, ptr, 4); return v == 2;
            }
            if (src_dt == ns_int64) {
                int64_t v = 0; std::memcpy(&v, ptr, 8); return v == 2;
            }
            if (src_dt == ns_float32) {
                float v = 0.0f; std::memcpy(&v, ptr, 4); return v == 2.0f;
            }
            if (src_dt == ns_float64) {
                double v = 0.0; std::memcpy(&v, ptr, 8); return v == 2.0;
            }
            if (src_dt == ns_float16 || src_dt == ns_bfloat16) {
                uint16_t bits = 0; std::memcpy(&bits, ptr, 2); return bits == 0x4000u;
            }
            return false;
        };
        auto is_exact_two_array = [&](ArrayOp *aop) -> bool {
            if (!aop || !aop->output || aop->output->num != 1 || !aop->host_value_known())
                return false;
            if (aop->has_python_float && aop->output->dtype() == ns_float64)
                return aop->python_float == 2.0;
            return is_exact_two_ptr(aop->ptr<void>(), aop->output->dtype());
        };

        auto is_fused_output = [&](Var *v) -> bool {
            for (auto *o : op->outputs())
                if (o == v) return true;
            return false;
        };

        for (int u = 0; u < len; ++u)
        {
            if (!ops[u]->is_op(op_ids::binary())) continue;
            auto *bop = static_cast<BinaryOp *>(ops[u]);
            if (bop->z->shape.size() == 0) continue;
            // Fold 1: host-known scalar ArrayOp (-> optional Cast / BroadcastToOp) -> BinaryOp
            for (int sp = 1; sp >= 0; --sp)
            {
                Var *sv = sp == 1 ? bop->y : bop->x;
                Var *tv = sp == 1 ? bop->x : bop->y;
                const bool allow_mixed_pow_scalar = (bop->ns == ns_pow && sp == 1);
                if (tv == sv || tv->shape != bop->z->shape
                    || (!allow_mixed_pow_scalar && tv->dtype() != sv->dtype()))
                    continue;
                NanoString eff = ns_add;
                bool rev_scalar = false;
                if (!scalar_binary_eff_ns(bop->ns, sp, tv->dtype(), bop->z->dtype(), eff, rev_scalar))
                    continue;
                Var *cur = sv;
                int cast_idx = -1;
                int bc_idx = -1;
                int arr_idx = -1;
                ArrayOp *ext_aop = nullptr;
                Var *ext_host_var = nullptr;
                bool crossed_boundary = false;
                int cast_hops = 0;
                for (int depth = 0; depth < 4 && cur; ++depth)
                {
                    const int vid = find_internal_var(cur);
                    if (vid >= 0 && !crossed_boundary)
                    {
                        const int prod = var_producer[vid];
                        if (ops[prod]->is_op(op_ids::array()))
                        {
                            arr_idx = prod;
                            break;
                        }
                        if (bc_idx < 0 && ops[prod]->is_op(op_ids::broadcast_to()))
                        {
                            auto *bc = static_cast<BroadcastToOp *>(ops[prod]);
                            if (bc->inputs().size() != 1 || bc->x->num != 1 || bc->x->dtype() != cur->dtype())
                                break;
                            bc_idx = prod;
                            cur = bc->x;
                            continue;
                        }
                        if (cast_idx < 0 && cast_hops < 1 && ops[prod]->is_op(op_ids::unary()))
                        {
                            auto *uop = static_cast<UnaryOp *>(ops[prod]);
                            if (uop->ns != ns_cast)
                                break;
                            cast_idx = prod;
                            ++cast_hops;
                            cur = uop->x;
                            continue;
                        }
                        break;
                    }
                    // Cross-boundary peek: read host-known scalar from external pending
                    // ArrayOp/BroadcastTo/Cast or finished 1-element host Var without
                    // ever marking external ops in skip_op.
                    crossed_boundary = true;
                    if (cur->is_finished())
                    {
                        if (!(acl_live_graphs() > 0 || graph_capture_active())
                            && cur->num == 1 && cur->mem_ptr && cur->allocator && !cur->allocator->is_cuda())
                            ext_host_var = cur;
                        break;
                    }
                    Op *ext_op = cur->input();
                    if (!ext_op) break;
                    if (ext_op->is_op(op_ids::array()))
                    {
                        ext_aop = static_cast<ArrayOp *>(ext_op);
                        break;
                    }
                    if (ext_op->is_op(op_ids::broadcast_to()))
                    {
                        auto *bc = static_cast<BroadcastToOp *>(ext_op);
                        if (bc->inputs().size() != 1 || bc->x->num != 1 || bc->x->dtype() != cur->dtype())
                            break;
                        cur = bc->x;
                        continue;
                    }
                    if (cast_hops < 1 && ext_op->is_op(op_ids::unary()))
                    {
                        auto *uop = static_cast<UnaryOp *>(ext_op);
                        if (uop->ns != ns_cast)
                            break;
                        ++cast_hops;
                        cur = uop->x;
                        continue;
                    }
                    break;
                }
                ScalarBinaryFold fold;
                bool converted = false;
                if (eff == ns_pow)
                {
                    // Check exact source scalar == 2 BEFORE any cast/half rounding:
                    // integer/float 2 converts losslessly through ACL's dtype-normalization
                    // Cast(int32->float32), while near-two floats like 2.005f fail here
                    // and never collapse to Mul(x, x).
                    bool exact_two = false;
                    if (arr_idx >= 0)
                        exact_two = is_exact_two_array(static_cast<ArrayOp *>(ops[arr_idx]));
                    else if (ext_aop)
                        exact_two = is_exact_two_array(ext_aop);
                    else if (ext_host_var)
                        exact_two = is_exact_two_ptr(ext_host_var->mem_ptr, ext_host_var->dtype());
                    if (!exact_two) continue;
                    converted = true;
                }
                else if (arr_idx >= 0)
                    converted = convert_host_scalar(static_cast<ArrayOp *>(ops[arr_idx]), tv->dtype(), fold.scalar_bytes);
                else if (ext_aop)
                    converted = convert_host_scalar(ext_aop, tv->dtype(), fold.scalar_bytes);
                else if (ext_host_var)
                    converted = convert_host_scalar_ptr(
                        ext_host_var->mem_ptr, ext_host_var->dtype(), ext_host_var->dsize(),
                        tv->dtype(), fold.scalar_bytes);
                if (converted)
                {
                    if (eff == ns_pow)
                    {
                        fold.is_square = true;
                    }
                    else
                    {
                        fold.is_identity = is_identity_scalar(eff, rev_scalar, tv->dtype(), fold.scalar_bytes);
                    }
                    fold.active = true;
                    fold.reverse_scalar = rev_scalar;
                    fold.tensor_port = 1 - sp;
                    fold.cast_op = cast_idx;
                    fold.bcast_op = bc_idx;
                    fold.array_op = arr_idx;
                    fold.eff_ns = eff;
                    fold.scalar_dtype = tv->dtype();
                    scalar_folds[u] = fold;
                    break;
                }
            }
            if (scalar_folds[u].active) continue;
            // Fold 2: internal 1-element BroadcastToOp -> BinaryOp
            for (int fp = 1; fp >= 0; --fp)
            {
                Var *bv = fp == 1 ? bop->y : bop->x;
                Var *tv = fp == 1 ? bop->x : bop->y;
                if (tv == bv || tv->shape != bop->z->shape) continue;
                const int vid = find_internal_var(bv);
                if (vid < 0) continue;
                const int prod = var_producer[vid];
                if (!ops[prod]->is_op(op_ids::broadcast_to())) continue;
                auto *bc = static_cast<BroadcastToOp *>(ops[prod]);
                if (bc->inputs().size() == 1 && !bc->z->mem_ptr && !is_fused_output(bc->z)
                    && bc->x->num == 1 && bc->x->is_contiguous()
                    && bc->x->dtype() == bc->z->dtype())
                {
                    bcast_folds[u] = BcastBinaryFold{true, fp, prod, bc->x};
                    break;
                }
            }
        }

        auto reads_as_tensor_operand = [&](int c, Var *prod_out) -> bool {
            if (!ops[c]->is_op(op_ids::binary()))
                return false;
            auto *cbop = static_cast<BinaryOp *>(ops[c]);
            if (scalar_folds[c].active)
            {
                Var *tv = scalar_folds[c].tensor_port == 0 ? cbop->x : cbop->y;
                return tv == prod_out;
            }
            if (bcast_folds[c].active)
            {
                Var *tv = bcast_folds[c].folded_port == 0 ? cbop->y : cbop->x;
                return tv == prod_out;
            }
            return false;
        };

        // Pass 1: elide internal Cast ops directly consumed by scalar_folds (Array->Bcast->Cast->Binary).
        for (int ci = 0; ci < len; ++ci)
        {
            if (!ops[ci]->is_op(op_ids::unary()) || out_edges[ci].empty()) continue;
            auto *uop = static_cast<UnaryOp *>(ops[ci]);
            if (uop->ns != ns_cast || uop->y->mem_ptr || is_fused_output(uop->y)) continue;
            bool all_fold1 = true;
            for (int c : out_edges[ci])
            {
                if (reads_as_tensor_operand(c, uop->y)
                    || !(scalar_folds[c].active && scalar_folds[c].cast_op == ci))
                {
                    all_fold1 = false;
                    break;
                }
            }
            if (all_fold1)
                skip_op[ci] = 1;
        }

        // Pass 2: elide internal BroadcastToOps when all consumers fold them uniformly.
        for (int bi = 0; bi < len; ++bi)
        {
            if (!ops[bi]->is_op(op_ids::broadcast_to()) || out_edges[bi].empty()) continue;
            auto *bc = static_cast<BroadcastToOp *>(ops[bi]);
            if (bc->inputs().size() != 1 || bc->z->mem_ptr || is_fused_output(bc->z))
            {
                for (int c : out_edges[bi])
                    if (bcast_folds[c].active && bcast_folds[c].bcast_op == bi)
                        bcast_folds[c].active = false;
                continue;
            }
            bool all_fold1 = true;
            bool all_fold2 = true;
            for (int c : out_edges[bi])
            {
                if (reads_as_tensor_operand(c, bc->z))
                {
                    all_fold1 = false;
                    all_fold2 = false;
                    continue;
                }
                const bool via_cast = skip_op[c] && !bcast_used_by_fold2[c];
                if (!via_cast && !(scalar_folds[c].active && scalar_folds[c].bcast_op == bi))
                    all_fold1 = false;
                if (!(bcast_folds[c].active && bcast_folds[c].bcast_op == bi))
                    all_fold2 = false;
            }
            if (all_fold1)
            {
                skip_op[bi] = 1;
            }
            else if (all_fold2)
            {
                skip_op[bi] = 1;
                bcast_used_by_fold2[bi] = 1;
                const int xvid = find_internal_var(bc->x);
                if (xvid >= 0)
                    var_outdeg[xvid] += static_cast<int>(out_edges[bi].size()) - 1;
            }
            else
            {
                // Partially folded BroadcastToOp still runs; keep its Fold-2
                // consumers reading bc->z so lifetime accounting stays simple.
                for (int c : out_edges[bi])
                    if (bcast_folds[c].active && bcast_folds[c].bcast_op == bi)
                        bcast_folds[c].active = false;
            }
        }

        // Pass 3: elide internal Cast ops feeding skipped BroadcastToOps (Array->Cast->Bcast->Binary).
        for (int ci = 0; ci < len; ++ci)
        {
            if (skip_op[ci] || !ops[ci]->is_op(op_ids::unary()) || out_edges[ci].empty()) continue;
            auto *uop = static_cast<UnaryOp *>(ops[ci]);
            if (uop->ns != ns_cast || uop->y->mem_ptr || is_fused_output(uop->y)) continue;
            bool all_skipped = true;
            for (int c : out_edges[ci])
            {
                if (reads_as_tensor_operand(c, uop->y))
                {
                    all_skipped = false;
                    break;
                }
                const bool via_bcast = skip_op[c] && !bcast_used_by_fold2[c];
                const bool direct = scalar_folds[c].active && scalar_folds[c].cast_op == ci;
                if (!via_bcast && !direct)
                {
                    all_skipped = false;
                    break;
                }
            }
            if (all_skipped)
                skip_op[ci] = 1;
        }

        // Pass 4: elide internal ArrayOps when all consumers fold their host scalar.
        for (int ai = 0; ai < len; ++ai)
        {
            if (!ops[ai]->is_op(op_ids::array()) || out_edges[ai].empty()) continue;
            auto *aop = static_cast<ArrayOp *>(ops[ai]);
            if (aop->output->mem_ptr || is_fused_output(aop->output)) continue;
            bool all_folded = true;
            for (int c : out_edges[ai])
            {
                if (reads_as_tensor_operand(c, aop->output))
                {
                    all_folded = false;
                    break;
                }
                const bool via_skipped = skip_op[c] && !bcast_used_by_fold2[c];
                const bool direct = scalar_folds[c].active
                    && scalar_folds[c].array_op == ai
                    && scalar_folds[c].bcast_op == -1
                    && scalar_folds[c].cast_op == -1;
                if (!via_skipped && !direct)
                {
                    all_folded = false;
                    break;
                }
            }
            if (all_folded)
                skip_op[ai] = 1;
        }

        std::vector<Var *> cast_override_in(len, nullptr);
        // Pass 5: fold intra-FusedOp SiLU (x * sigmoid(x)) when sigmoid output is
        // solely consumed by that multiply and not a fused output.
        for (int u = 0; u < len; ++u)
        {
            if (skip_op[u] || scalar_folds[u].active || bcast_folds[u].active
                || !ops[u]->is_op(op_ids::binary()))
                continue;
            auto *bop = static_cast<BinaryOp *>(ops[u]);
            if (bop->ns != ns_multiply || bop->z->num == 0 || bop->z->shape.size() > 8)
                continue;
            const NanoString dt = bop->z->dtype();
            if (dt != ns_float16 && dt != ns_bfloat16 && dt != ns_float32)
                continue;
            for (int side = 0; side < 2; ++side)
            {
                Var *x_cand = side == 0 ? bop->x : bop->y;
                Var *sig_v = side == 0 ? bop->y : bop->x;
                if (!x_cand || !sig_v || x_cand == sig_v
                    || x_cand->dtype() != dt || x_cand->shape != bop->z->shape)
                    continue;
                const int svid = find_internal_var(sig_v);
                if (svid < 0 || sig_v->mem_ptr || is_fused_output(sig_v))
                    continue;
                const int sprod = var_producer[svid];
                if (skip_op[sprod] || !ops[sprod]->is_op(op_ids::unary())
                    || out_edges[sprod].size() != 1 || out_edges[sprod][0] != u)
                    continue;
                auto *uop = static_cast<UnaryOp *>(ops[sprod]);
                if (uop->ns == ns_sigmoid && uop->x == x_cand)
                {
                    skip_op[sprod] = 1;
                    silu_folds[u] = x_cand;
                    // sprod is skipped (and will call release_consumed_var(x_cand)
                    // once), while u also calls release_consumed_var for its inputs
                    // (x_cand and sig_v), matching var_outdeg[x_cand] == 2 exactly.
                    break;
                }
            }
        }

        // Pass 6: collapse lossless int32 -> int64 -> float* cast chains
        // (e.g. argmax -> int64 -> float32) inside a FusedOp when the intermediate
        // int64 tensor is single-consumer and not a fused output.
        for (int u = 0; u < len; ++u)
        {
            if (skip_op[u] || !ops[u]->is_op(op_ids::unary()))
                continue;
            auto *uop = static_cast<UnaryOp *>(ops[u]);
            if (uop->ns != ns_cast || !uop->y || uop->y->num == 0)
                continue;
            Var *mid = uop->x;
            const NanoString out_dt = uop->y->dtype();
            if (!mid || mid->dtype() != ns_int64)
                continue;
            if (out_dt != ns_float32 && out_dt != ns_float16 && out_dt != ns_bfloat16)
                continue;
            const int mvid = find_internal_var(mid);
            if (mvid < 0 || mid->mem_ptr || is_fused_output(mid))
                continue;
            const int mprod = var_producer[mvid];
            if (mprod < 0 || skip_op[mprod] || !ops[mprod]->is_op(op_ids::unary())
                || out_edges[mprod].size() != 1 || out_edges[mprod][0] != u)
                continue;
            auto *puop = static_cast<UnaryOp *>(ops[mprod]);
            if (puop->ns != ns_cast || !puop->x || puop->x->dtype() != ns_int32)
                continue;
            skip_op[mprod] = 1;
            bcast_used_by_fold2[mprod] = 1;
            cast_override_in[u] = puop->x;
        }

        for (int i = 0; i < len; ++i)
        {
            if (op_indeg[i] == 0)
                queue.push(ops[i]);
        }

        auto release_consumed_var = [&](Var *v) {
            const int vid = find_internal_var(v);
            if (vid >= 0 && --var_outdeg[vid] == 0 && var_alloced[vid])
            {
                var_alloced[vid] = 0;
                free_var_mem(v);
            }
        };
        auto alloc_outputs = [&](Op *target) {
            for (auto out : target->outputs())
            {
                if (out->mem_ptr)
                    continue;
                int vid = find_internal_var(out);
                if (vid < 0)
                {
                    vid = static_cast<int>(internal_vars.size());
                    internal_vars.push_back(out);
                    var_outdeg.push_back(0);
                    var_producer.push_back(-1);
                    var_alloced.push_back(1);
                }
                else
                {
                    var_alloced[vid] = 1;
                }
                INTERNAL_ASSERT(out->alloc(runtime_executor().allocator))
                    << "ACL fused output allocation returned no storage";
            }
        };

        int total = 0;
        dispatch_acl_sequence_checked(op, ops, [&]
        {
            while (!queue.empty())
            {
                total++;
                auto *current_op = queue.front();
                queue.pop();
                const int cur_idx = find_op_idx(current_op);
                for (int next_idx : out_edges[cur_idx])
                {
                    if (--op_indeg[next_idx] == 0)
                        queue.push(ops[next_idx]);
                }
                if (skip_op[cur_idx])
                {
                    if (!bcast_used_by_fold2[cur_idx])
                    {
                        for (auto *in : current_op->inputs())
                            release_consumed_var(in);
                    }
                    continue;
                }
                if (cast_override_in[cur_idx] != nullptr)
                {
                    Var *cx = cast_override_in[cur_idx];
                    auto *uop = static_cast<UnaryOp *>(current_op);
                    ASSERT(cx->mem_ptr)
                        << "current collapsed cast input is not allocated:"
                        << current_op->name() << cx;
                    alloc_outputs(current_op);
                    AclExecutionRunner<UnaryOpRunner> runner;
                    runner.name = "Cast";
                    runner.jt_name = uop->name();
                    runner.add(cx, true);
                    runner.add(uop->y, false);
                    runner.run();
                    release_consumed_var(cx);
                    continue;
                }
                if (silu_folds[cur_idx] != nullptr)
                {
                    Var *sx = silu_folds[cur_idx];
                    auto *bop = static_cast<BinaryOp *>(current_op);
                    ASSERT(sx->mem_ptr)
                        << "current fused SiLU input is not allocated:"
                        << current_op->name() << sx;
                    alloc_outputs(current_op);
                    AclExecutionRunner<UnaryOpRunner> runner;
                    runner.name = "SiLU";
                    runner.jt_name = "silu";
                    runner.add(sx, true);
                    runner.add(bop->z, false);
                    runner.run();
                    for (auto *in : current_op->inputs())
                        release_consumed_var(in);
                    continue;
                }
                if (scalar_folds[cur_idx].active)
                {
                    const auto &sf = scalar_folds[cur_idx];
                    auto *bop = static_cast<BinaryOp *>(current_op);
                    Var *tv = sf.tensor_port == 0 ? bop->x : bop->y;
                    ASSERT(tv->mem_ptr)
                        << "current fused scalar-binary input is not allocated:"
                        << current_op->name() << tv;
                    alloc_outputs(current_op);
                    if (sf.is_square)
                    {
                        LOGvv << "ACL ScalarBinaryFold pow(x,2)->Mul dtype=" << tv->dtype();
                        AclExecutionRunner<BinaryOpRunner> runner;
                        runner.add(tv, true);
                        runner.add(tv, true);
                        runner.add(bop->z, false);
                        runner.name = "Mul";
                        runner.jt_name = "multiply";
                        runner.run();
                        for (auto *in : current_op->inputs())
                            release_consumed_var(in);
                        continue;
                    }
                    if (sf.is_identity && tv->dtype() == bop->z->dtype()
                        && tv->shape == bop->z->shape
                        && tv->is_contiguous() && bop->z->is_contiguous()
                        && tv->size == bop->z->size
                        && tv->allocator && tv->allocator->is_cuda())
                    {
                        if (tv->size > 0 && bop->z->mem_ptr != tv->mem_ptr)
                        {
                            auto cpy_ret = aclrtMemcpyAsync(
                                bop->z->mem_ptr, bop->z->size,
                                tv->mem_ptr, tv->size,
                                ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                            if (cpy_ret != ACL_SUCCESS)
                                LOGf << "ACL identity scalar D2D copy failed, return code " << cpy_ret
                                     << " " << acl_error_to_string(cpy_ret);
                            if (runtime_device_state().sync_run)
                            {
                                auto sret = aclrtSynchronizeStream(aclstream);
                                if (sret != ACL_SUCCESS)
                                    LOGf << "ACL identity scalar D2D sync failed, return code " << sret
                                         << " " << acl_error_to_string(sret);
                            }
                        }
                        for (auto *in : current_op->inputs())
                            release_consumed_var(in);
                        continue;
                    }
                    AclExecutionRunner<BinaryScalarOpRunner, false> runner;
                    runner.op_ns = sf.eff_ns;
                    runner.reverse_scalar = sf.reverse_scalar;
                    if (sf.eff_ns == ns_add) runner.name = "Adds";
                    else if (sf.eff_ns == ns_subtract) runner.name = sf.reverse_scalar ? "Rsubs" : "Subs";
                    else if (sf.eff_ns == ns_multiply) runner.name = "Muls";
                    else if (sf.eff_ns == ns_divide) runner.name = "Divs";
                    else if (sf.eff_ns == ns_mod) runner.name = "RemainderTensorScalar";
                    else if (sf.eff_ns == ns_less) runner.name = "LtScalar";
                    else if (sf.eff_ns == ns_less_equal) runner.name = "LeScalar";
                    else if (sf.eff_ns == ns_greater) runner.name = "GtScalar";
                    else if (sf.eff_ns == ns_greater_equal) runner.name = "GeScalar";
                    else if (sf.eff_ns == ns_equal) runner.name = "EqScalar";
                    else if (sf.eff_ns == ns_not_equal) runner.name = "NeScalar";
                    runner.scalar_dtype = sf.scalar_dtype;
                    std::memcpy(runner.scalar_bytes, sf.scalar_bytes, sizeof(runner.scalar_bytes));
                    runner.jt_name = bop->name();
                    runner.add(tv, true);
                    runner.add(bop->z, false);
                    runner.run();
                    for (auto *in : current_op->inputs())
                        release_consumed_var(in);
                    continue;
                }
                if (bcast_folds[cur_idx].active)
                {
                    const auto &bf = bcast_folds[cur_idx];
                    auto *bop = static_cast<BinaryOp *>(current_op);
                    Var *in0 = bf.folded_port == 0 ? bf.scalar_src : bop->x;
                    Var *in1 = bf.folded_port == 1 ? bf.scalar_src : bop->y;
                    ASSERT(in0->mem_ptr && in1->mem_ptr)
                        << "current fused broadcast-binary input is not allocated:"
                        << current_op->name();
                    alloc_outputs(current_op);
                    AclExecutionRunner<BinaryOpRunner> runner;
                    runner.add(in0, true);
                    runner.add(in1, true);
                    runner.add(bop->z, false);
                    runner.name = fused_acl_name(current_op);
                    runner.jt_name = bop->name();
                    runner.run();
                    release_consumed_var(in0);
                    release_consumed_var(in1);
                    continue;
                }
                for (auto in : current_op->inputs())
                {
                    ASSERT(in->mem_ptr)
                        << "current fused operator input is not allocated:"
                        << current_op->name() << in;
                }
                alloc_outputs(current_op);
                if (current_op->is_op(op_ids::contiguous()))
                {
                    AclExecutionRunner<UnaryOpRunner> runner;
                    runner.add(current_op->inputs().front(), true);
                    runner.add(current_op->outputs().front(), false);
                    runner.name = "Cast";
                    runner.jt_name = current_op->name();
                    runner.run();
                }
                else if (current_op->is_op(op_ids::unary()))
                {
                    auto uop = (UnaryOp *)current_op;
                    AclExecutionRunner<UnaryOpRunner> op;
                    op.add(uop->x, true);
                    op.add(uop->y, false);
                    op.name = fused_acl_name(current_op);
                    op.jt_name = uop->name();
                    op.run();
                }
                else if (current_op->is_op(op_ids::binary()))
                {
                    auto bop = (BinaryOp *)current_op;
                    AclExecutionRunner<BinaryOpRunner> op;
                    op.add(bop->x, true);
                    op.add(bop->y, true);
                    op.add(bop->z, false);
                    op.name = fused_acl_name(current_op);
                    op.jt_name = bop->name();
                    op.run();
                }
                else if (acl_matches_ternary(current_op))
                {
                    auto top = (TernaryOp *)current_op;
                    AclExecutionRunner<TernaryOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    op.add(top->cond, true);
                    op.add(top->x, true);
                    op.add(top->y, true);
                    op.add(top->z, false);
                    op.run();
                }
                else if (current_op->is_op(op_ids::array()))
                {
                    auto aop = (ArrayOp *)current_op;
                    // The fused allocator can reuse a consumed constant's
                    // buffer before earlier ACL kernels finish. Queue the H2D
                    // copy on aclstream so reuse stays ordered with consumers.
                    const void *source = aop->ptr<void>();
                    // ArrayOp force-fuses every one-element tensor, including
                    // rank-1 integer indices such as chunk's [i]. Their host
                    // allocation can be recycled before this queued copy runs.
                    if (aop->output->num == 1)
                        source = persistent_acl_scalar_data(
                            source, aop->output->size);
                    auto ret = aclrtMemcpyAsync(
                        aop->output->mem_ptr, aop->output->size,
                        source, aop->output->size,
                        ACL_MEMCPY_HOST_TO_DEVICE, aclstream);
                    if (ret != ACL_SUCCESS)
                        throw std::runtime_error(
                            "aclrtMemcpyAsync failed: " +
                            acl_error_to_string(ret));
                }
                else if (current_op->is_op(op_ids::reduce()))
                {
                    auto rop = (ReduceOp *)current_op;
                    AclExecutionRunner<ReduceOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    if (rop->ns == ns_add)
                        op.op_idx = 9;
                    else if (rop->ns == ns_multiply)
                        op.op_idx = 13;
                    else if (rop->ns == ns_maximum)
                        op.op_idx = 11;
                    else if (rop->ns == ns_minimum)
                        op.op_idx = 12;
                    else if (rop->ns == ns_mean)
                        op.op_idx = 10;
                    else
                        LOGf << "op " << rop->ns << " not supported";
                    op.add(rop->x, true);

                    ReduceAttr *attr = new ReduceAttr();
                    for (int i = 0; i < rop->x->shape.size(); i++)
                        if (rop->reduce_mask & (1 << i))
                            attr->axes.push_back(i);
                    if (rop->x->shape.size() == rop->y->shape.size())
                        attr->keepdims = true;
                    else
                        attr->keepdims = false;

                    op.op_attr.reset(attr);
                    op.add(rop->y, false);
                    op.run();
                    // sync removed: aclstream is in-order and the shared
                    // workspace is guarded in mallocWorkSpace(). Draining here
                    // stalled the pipeline on every reduce (LayerNorm/softmax
                    // backward/Adam), which dominated NPU step time.
                }
                else if (current_op->is_op(op_ids::broadcast_to()))
                {
                    auto bop = (BroadcastToOp *)current_op;
                    AclExecutionRunner<ExpandOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    op.jt_name = "expand";
                    NanoVector xshape;
                    NanoVector zshape = bop->z->shape;
                    for (int i = 0; i < zshape.size(); i++)
                    {
                        if (bop->bcast_mask & (1 << i))
                        {
                            xshape.push_back(1);
                        }
                        else
                        {
                            xshape.push_back(zshape[i]);
                        }
                    }
                    op.setInputShapeOverride(xshape, bop->bcast_mask, bop->keepdims_mask);
                    op.add(bop->x, true);
                    op.add(bop->z, false);
                    op.run();
                }
                else if (acl_matches_fuse_transpose(current_op))
                {
                    // replace fuse_transpose with transpose
                    auto top = (TransposeOp *)current_op;
                    AclExecutionRunner<TransposeOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    op.add(top->x, true);
                    op.add(top->y, false);
                    op.jt_name = "transpose";

                    ReduceAttr *attr = new ReduceAttr();
                    for (int i = 0; i < top->axes.size(); i++)
                        attr->axes.push_back(top->axes[i]);
                    op.op_attr.reset(attr);

                    op.run();
                }
                else if (acl_matches_reindex(current_op))
                {
                    exec_acl_reindex(current_op);
                }
                else if (acl_matches_reindex_reduce(current_op))
                {
                    exec_acl_reindex_reduce(current_op);
                }
                else
                {
                    LOGf << "op " << current_op->name() << " not supported";
                }

                for (auto in : current_op->inputs())
                {
                    const int vid = find_internal_var(in);
                    if (vid >= 0 && --var_outdeg[vid] == 0 && var_alloced[vid])
                    {
                        var_alloced[vid] = 0;
                        free_var_mem(in);
                    }
                }
            }
            INTERNAL_ASSERT(total == len) << "ACL fused graph has unresolved dependencies";
            for (size_t vid = 0; vid < internal_vars.size(); ++vid)
            {
                if (var_alloced[vid])
                {
                    var_alloced[vid] = 0;
                    free_var_mem(internal_vars[vid]);
                }
            }
        }, [&]
        {
            // Only an abandoned execution is drained. No SDK/kernel exception
            // is interpreted as permission to run a different backend.
            auto status = aclrtSynchronizeStream(aclstream);
            if (status != ACL_SUCCESS)
                std::fprintf(stderr, "ACL failure cleanup drain returned %d\n", int(status));
            for (size_t vid = 0; vid < internal_vars.size(); ++vid)
            {
                if (!var_alloced[vid]) continue;
                try { if (internal_vars[vid]->allocator) free_var_mem(internal_vars[vid]); }
                catch (...) { std::fprintf(stderr, "ACL temporary cleanup failed\n"); }
            }
        });
    }

}
