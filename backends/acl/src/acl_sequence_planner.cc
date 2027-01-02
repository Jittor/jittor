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

        auto fp16_bits_to_float = [](uint16_t bits) -> float {
            uint32_t s = (bits >> 15) & 1u, e = (bits >> 10) & 0x1fu, m = bits & 0x3ffu;
            uint32_t wide = 0;
            if (e == 0) {
                if (m == 0) wide = s << 31;
                else {
                    e = 1;
                    while ((m & 0x400u) == 0) { m <<= 1; e--; }
                    m &= 0x3ffu;
                    wide = (s << 31) | ((e + 127 - 15) << 23) | (m << 13);
                }
            } else if (e == 31) {
                wide = (s << 31) | 0x7f800000u | (m << 13);
            } else {
                wide = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
            }
            float f = 0.0f;
            std::memcpy(&f, &wide, sizeof(f));
            return f;
        };
        auto bf16_bits_to_float = [](uint16_t bits) -> float {
            uint32_t wide = static_cast<uint32_t>(bits) << 16;
            float f = 0.0f;
            std::memcpy(&f, &wide, sizeof(f));
            return f;
        };
        auto float32_to_bf16_bits = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0)
                return static_cast<uint16_t>((u >> 16) | 0x0040u);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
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
            uint64_t uval = 0;
            bool is_int_src = false;
            bool is_uint_src = false;
            if (src_dt == ns_int8)
            {
                int8_t v = 0; std::memcpy(&v, ptr, sizeof(v));
                ival = v; fval = static_cast<double>(v); is_int_src = true;
            }
            else if (src_dt == ns_int16)
            {
                int16_t v = 0; std::memcpy(&v, ptr, sizeof(v));
                ival = v; fval = static_cast<double>(v); is_int_src = true;
            }
            else if (src_dt == ns_int32)
            {
                int32_t v = 0; std::memcpy(&v, ptr, sizeof(v));
                ival = v; fval = static_cast<double>(v); is_int_src = true;
            }
            else if (src_dt == ns_int64)
            {
                std::memcpy(&ival, ptr, sizeof(ival));
                fval = static_cast<double>(ival); is_int_src = true;
            }
            else if (src_dt == ns_uint8)
            {
                uint8_t v = 0; std::memcpy(&v, ptr, sizeof(v));
                uval = v; fval = static_cast<double>(v); is_uint_src = true;
            }
            else if (src_dt == ns_uint16)
            {
                uint16_t v = 0; std::memcpy(&v, ptr, sizeof(v));
                uval = v; fval = static_cast<double>(v); is_uint_src = true;
            }
            else if (src_dt == ns_uint32)
            {
                uint32_t v = 0; std::memcpy(&v, ptr, sizeof(v));
                uval = v; fval = static_cast<double>(v); is_uint_src = true;
            }
            else if (src_dt == ns_uint64)
            {
                std::memcpy(&uval, ptr, sizeof(uval));
                fval = static_cast<double>(uval); is_uint_src = true;
            }
            else if (src_dt == ns_bool)
            {
                uint8_t v = 0; std::memcpy(&v, ptr, sizeof(v));
                ival = v ? 1 : 0; fval = v ? 1.0 : 0.0; is_int_src = true;
            }
            else if (src_dt == ns_float16)
            {
                uint16_t bits = 0; std::memcpy(&bits, ptr, sizeof(bits));
                fval = static_cast<double>(fp16_bits_to_float(bits));
            }
            else if (src_dt == ns_bfloat16)
            {
                uint16_t bits = 0; std::memcpy(&bits, ptr, sizeof(bits));
                fval = static_cast<double>(bf16_bits_to_float(bits));
            }
            else if (src_dt == ns_float32)
            {
                float v = 0.0f; std::memcpy(&v, ptr, sizeof(v));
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
            if (is_uint_src)
            {
                if (dst_dt == ns_int64)
                {
                    if (uval > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
                    int64_t dst = static_cast<int64_t>(uval);
                    std::memcpy(out_bytes, &dst, sizeof(dst));
                    return true;
                }
                if (dst_dt == ns_int32)
                {
                    if (uval > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
                    int32_t dst = static_cast<int32_t>(uval);
                    std::memcpy(out_bytes, &dst, sizeof(dst));
                    return true;
                }
                if (dst_dt == ns_float32)
                {
                    float dst = static_cast<float>(uval);
                    std::memcpy(out_bytes, &dst, sizeof(dst));
                    return true;
                }
                if (dst_dt == ns_float16)
                {
                    if (uval > 65504ull) return false;
                    uint16_t h = float32_to_fp16_bits(static_cast<float>(uval));
                    std::memcpy(out_bytes, &h, sizeof(h));
                    return true;
                }
                if (dst_dt == ns_bfloat16)
                {
                    if (uval > (1ULL << 24)) return false;
                    uint16_t bf = float32_to_bf16_bits(static_cast<float>(uval));
                    std::memcpy(out_bytes, &bf, sizeof(bf));
                    return true;
                }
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
                float dst = is_int_src ? static_cast<float>(ival) : static_cast<float>(fval);
                std::memcpy(out_bytes, &dst, sizeof(dst));
                return true;
            }
            if (dst_dt == ns_float16)
            {
                if (is_int_src && (ival < -65504 || ival > 65504))
                    return false;
                if (src_dt == ns_float64
                    && (!std::isfinite(fval) || static_cast<double>(static_cast<float>(fval)) != fval))
                    return false;
                uint16_t h = float32_to_fp16_bits(is_int_src ? static_cast<float>(ival) : static_cast<float>(fval));
                std::memcpy(out_bytes, &h, sizeof(h));
                return true;
            }
            if (dst_dt == ns_bfloat16)
            {
                if (is_int_src && (ival < -(1LL << 24) || ival > (1LL << 24)))
                    return false;
                if (src_dt == ns_float64
                    && (!std::isfinite(fval) || static_cast<double>(static_cast<float>(fval)) != fval))
                    return false;
                uint16_t bf = float32_to_bf16_bits(is_int_src ? static_cast<float>(ival) : static_cast<float>(fval));
                std::memcpy(out_bytes, &bf, sizeof(bf));
                return true;
            }
            return false;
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

        // Compute topological order over the sequence for forward scalar constant
        // propagation and reverse dead-constant elimination.
        SmallVector<int, 32> topo_order;
        topo_order.reserve(len);
        {
            SmallVector<int, 32> tmp_indeg;
            tmp_indeg.reserve(len);
            SmallVector<int, 32> tq;
            tq.reserve(len);
            for (int i = 0; i < len; ++i)
            {
                tmp_indeg.push_back(op_indeg[i]);
                if (op_indeg[i] == 0) tq.push_back(i);
            }
            for (size_t head = 0; head < tq.size(); ++head)
            {
                int u = tq[head];
                topo_order.push_back(u);
                for (int v : out_edges[u])
                    if (--tmp_indeg[v] == 0) tq.push_back(v);
            }
        }

        // Host-known scalar constant propagation through ArrayOp, BroadcastToOp,
        // UnaryOp(cast/negative), and constant-only BinaryOp(add/sub/mul/div).
        struct PropScalarConst
        {
            bool valid = false;
            bool is_exact_two = false;
            NanoString dtype = ns_float32;
            int dsize = 4;
            alignas(8) char bytes[8] = {};
        };
        SmallVector<PropScalarConst, 32> prop_const;
        prop_const.reserve(len);
        for (int i = 0; i < len; ++i) prop_const.push_back(PropScalarConst{});

        auto is_supported_prop_dtype = [](NanoString dt) -> bool {
            return dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16
                || dt == ns_float64 || dt == ns_int8 || dt == ns_int16
                || dt == ns_int32 || dt == ns_int64 || dt == ns_uint8
                || dt == ns_uint16 || dt == ns_uint32 || dt == ns_uint64
                || dt == ns_bool;
        };
        auto is_exact_two_ext_ptr = [&](const void *ptr, NanoString dt) -> bool {
            if (is_exact_two_ptr(ptr, dt)) return true;
            if (!ptr) return false;
            if (dt == ns_int8) { int8_t v = 0; std::memcpy(&v, ptr, 1); return v == 2; }
            if (dt == ns_int16) { int16_t v = 0; std::memcpy(&v, ptr, 2); return v == 2; }
            if (dt == ns_uint8) { uint8_t v = 0; std::memcpy(&v, ptr, 1); return v == 2u; }
            if (dt == ns_uint16) { uint16_t v = 0; std::memcpy(&v, ptr, 2); return v == 2u; }
            if (dt == ns_uint32) { uint32_t v = 0; std::memcpy(&v, ptr, 4); return v == 2u; }
            if (dt == ns_uint64) { uint64_t v = 0; std::memcpy(&v, ptr, 8); return v == 2ull; }
            return false;
        };
        auto make_prop_from_array = [&](ArrayOp *aop) -> PropScalarConst {
            PropScalarConst pc;
            if (!aop || !aop->output || aop->output->num != 1 || !aop->host_value_known())
                return pc;
            const NanoString dt = aop->output->dtype();
            const int ds = aop->output->dsize();
            if (!is_supported_prop_dtype(dt) || ds <= 0 || ds > 8 || !aop->ptr<void>())
                return pc;
            pc.valid = true;
            pc.dtype = dt;
            pc.dsize = ds;
            if (dt == ns_float64 && aop->has_python_float)
                std::memcpy(pc.bytes, &aop->python_float, 8);
            else
                std::memcpy(pc.bytes, aop->ptr<void>(), ds);
            pc.is_exact_two = is_exact_two_array(aop) || is_exact_two_ext_ptr(pc.bytes, dt);
            return pc;
        };
        auto cast_prop_const = [&](const PropScalarConst &in_c, NanoString dst_dt, int dst_ds) -> PropScalarConst {
            PropScalarConst out_c;
            if (!in_c.valid || dst_ds <= 0 || dst_ds > 8) return out_c;
            if (convert_host_scalar_ptr(in_c.bytes, in_c.dtype, in_c.dsize, dst_dt, out_c.bytes))
            {
                out_c.valid = true;
                out_c.dtype = dst_dt;
                out_c.dsize = dst_ds;
                out_c.is_exact_two = in_c.is_exact_two && (dst_dt != ns_bool);
            }
            return out_c;
        };
        auto resolve_var_const = [&](Var *v) -> PropScalarConst {
            const int vid = find_internal_var(v);
            if (vid >= 0) return prop_const[var_producer[vid]];
            // Cross-boundary peek: read host-known scalar from external pending
            // ArrayOp/BroadcastTo/Cast or finished 1-element host Var without
            // ever marking external ops in skip_op.
            Var *cur = v;
            SmallVector<std::pair<NanoString, int>, 4> cast_chain;
            int cast_hops = 0;
            PropScalarConst base;
            for (int depth = 0; depth < 4 && cur; ++depth)
            {
                if (cur->is_finished())
                {
                    if (!(acl_live_graphs() > 0 || graph_capture_active())
                        && cur->num == 1 && cur->mem_ptr && cur->allocator && !cur->allocator->is_cuda()
                        && is_supported_prop_dtype(cur->dtype())
                        && cur->dsize() > 0 && cur->dsize() <= 8)
                    {
                        base.valid = true;
                        base.dtype = cur->dtype();
                        base.dsize = cur->dsize();
                        std::memcpy(base.bytes, cur->mem_ptr, cur->dsize());
                        base.is_exact_two = is_exact_two_ext_ptr(cur->mem_ptr, cur->dtype());
                    }
                    break;
                }
                Op *ext_op = cur->input();
                if (!ext_op) break;
                if (ext_op->is_op(op_ids::array()))
                {
                    base = make_prop_from_array(static_cast<ArrayOp *>(ext_op));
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
                    if (uop->ns != ns_cast) break;
                    cast_chain.push_back({cur->dtype(), cur->dsize()});
                    ++cast_hops;
                    cur = uop->x;
                    continue;
                }
                break;
            }
            if (!base.valid) return base;
            for (int ci = static_cast<int>(cast_chain.size()) - 1; ci >= 0; --ci)
            {
                base = cast_prop_const(base, cast_chain[ci].first, cast_chain[ci].second);
                if (!base.valid) return base;
            }
            return base;
        };

        auto decode_float_prop = [&](const PropScalarConst &pc, float &out_f) -> bool {
            if (!pc.valid) return false;
            if (pc.dtype == ns_float32) { std::memcpy(&out_f, pc.bytes, 4); return true; }
            if (pc.dtype == ns_float16) { uint16_t b = 0; std::memcpy(&b, pc.bytes, 2); out_f = fp16_bits_to_float(b); return true; }
            if (pc.dtype == ns_bfloat16) { uint16_t b = 0; std::memcpy(&b, pc.bytes, 2); out_f = bf16_bits_to_float(b); return true; }
            return false;
        };
        auto encode_float_prop = [&](float f, NanoString dt, PropScalarConst &out_c) -> bool {
            if (!std::isfinite(f)) return false;
            if (dt == ns_float32)
            {
                out_c.valid = true; out_c.dtype = dt; out_c.dsize = 4;
                std::memcpy(out_c.bytes, &f, 4);
                return true;
            }
            if (dt == ns_float16)
            {
                uint16_t h = float32_to_fp16_bits(f);
                if (!std::isfinite(fp16_bits_to_float(h))) return false;
                out_c.valid = true; out_c.dtype = dt; out_c.dsize = 2;
                std::memcpy(out_c.bytes, &h, 2);
                return true;
            }
            if (dt == ns_bfloat16)
            {
                uint16_t bf = float32_to_bf16_bits(f);
                if (!std::isfinite(bf16_bits_to_float(bf))) return false;
                out_c.valid = true; out_c.dtype = dt; out_c.dsize = 2;
                std::memcpy(out_c.bytes, &bf, 2);
                return true;
            }
            return false;
        };

        if (static_cast<int>(topo_order.size()) == len)
        {
            for (int u : topo_order)
            {
                if (ops[u]->is_op(op_ids::array()))
                {
                    prop_const[u] = make_prop_from_array(static_cast<ArrayOp *>(ops[u]));
                    continue;
                }
                if (ops[u]->outputs().size() != 1) continue;
                Var *out = ops[u]->output(0);
                if (ops[u]->is_op(op_ids::broadcast_to()))
                {
                    auto *bc = static_cast<BroadcastToOp *>(ops[u]);
                    if (bc->inputs().size() == 1 && bc->x->dtype() == bc->z->dtype())
                    {
                        PropScalarConst xc = resolve_var_const(bc->x);
                        if (xc.valid) prop_const[u] = xc;
                    }
                    continue;
                }
                if (ops[u]->is_op(op_ids::unary()))
                {
                    auto *uop = static_cast<UnaryOp *>(ops[u]);
                    PropScalarConst xc = resolve_var_const(uop->x);
                    if (!xc.valid) continue;
                    if (uop->ns == ns_cast)
                    {
                        prop_const[u] = cast_prop_const(xc, uop->y->dtype(), uop->y->dsize());
                    }
                    else if (uop->ns == ns_negative && uop->y->dtype() == xc.dtype)
                    {
                        PropScalarConst neg_c;
                        float fv = 0.0f;
                        if (decode_float_prop(xc, fv) && std::isfinite(fv))
                        {
                            if (encode_float_prop(-fv, xc.dtype, neg_c))
                                prop_const[u] = neg_c;
                        }
                        else if (xc.dtype == ns_int32)
                        {
                            int32_t iv = 0; std::memcpy(&iv, xc.bytes, 4);
                            if (iv != std::numeric_limits<int32_t>::min())
                            {
                                int32_t r = -iv;
                                neg_c.valid = true; neg_c.dtype = ns_int32; neg_c.dsize = 4;
                                std::memcpy(neg_c.bytes, &r, 4);
                                prop_const[u] = neg_c;
                            }
                        }
                        else if (xc.dtype == ns_int64)
                        {
                            int64_t iv = 0; std::memcpy(&iv, xc.bytes, 8);
                            if (iv != std::numeric_limits<int64_t>::min())
                            {
                                int64_t r = -iv;
                                neg_c.valid = true; neg_c.dtype = ns_int64; neg_c.dsize = 8;
                                std::memcpy(neg_c.bytes, &r, 8);
                                prop_const[u] = neg_c;
                            }
                        }
                    }
                    continue;
                }
                if (ops[u]->is_op(op_ids::binary()))
                {
                    auto *bop = static_cast<BinaryOp *>(ops[u]);
                    if (bop->x->dtype() != bop->y->dtype() || bop->z->dtype() != bop->x->dtype())
                        continue;
                    PropScalarConst xc = resolve_var_const(bop->x);
                    if (!xc.valid) continue;
                    PropScalarConst yc = resolve_var_const(bop->y);
                    if (!yc.valid) continue;
                    float fa = 0.0f, fb = 0.0f;
                    if (decode_float_prop(xc, fa) && decode_float_prop(yc, fb))
                    {
                        if (!std::isfinite(fa) || !std::isfinite(fb)) continue;
                        float r = 0.0f;
                        bool ok = true;
                        if (bop->ns == ns_add) r = fa + fb;
                        else if (bop->ns == ns_subtract) r = fa - fb;
                        else if (bop->ns == ns_multiply) r = fa * fb;
                        else if (bop->ns == ns_divide) { if (fb == 0.0f) ok = false; else r = fa / fb; }
                        else ok = false;
                        if (ok)
                        {
                            PropScalarConst rc;
                            if (encode_float_prop(r, bop->z->dtype(), rc))
                                prop_const[u] = rc;
                        }
                    }
                    else if (bop->z->dtype() == ns_int32)
                    {
                        int32_t ia = 0, ib = 0;
                        std::memcpy(&ia, xc.bytes, 4);
                        std::memcpy(&ib, yc.bytes, 4);
                        int64_t r64 = 0;
                        bool ok = true;
                        if (bop->ns == ns_add) r64 = static_cast<int64_t>(ia) + static_cast<int64_t>(ib);
                        else if (bop->ns == ns_subtract) r64 = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
                        else if (bop->ns == ns_multiply) r64 = static_cast<int64_t>(ia) * static_cast<int64_t>(ib);
                        else ok = false;
                        if (ok && r64 >= std::numeric_limits<int32_t>::min()
                            && r64 <= std::numeric_limits<int32_t>::max())
                        {
                            int32_t r32 = static_cast<int32_t>(r64);
                            PropScalarConst rc;
                            rc.valid = true; rc.dtype = ns_int32; rc.dsize = 4;
                            std::memcpy(rc.bytes, &r32, 4);
                            prop_const[u] = rc;
                        }
                    }
                    else if (bop->z->dtype() == ns_int64)
                    {
                        int64_t ia = 0, ib = 0;
                        std::memcpy(&ia, xc.bytes, 8);
                        std::memcpy(&ib, yc.bytes, 8);
                        __int128 r128 = 0;
                        bool ok = true;
                        if (bop->ns == ns_add) r128 = static_cast<__int128>(ia) + static_cast<__int128>(ib);
                        else if (bop->ns == ns_subtract) r128 = static_cast<__int128>(ia) - static_cast<__int128>(ib);
                        else if (bop->ns == ns_multiply) r128 = static_cast<__int128>(ia) * static_cast<__int128>(ib);
                        else ok = false;
                        if (ok && r128 >= static_cast<__int128>(std::numeric_limits<int64_t>::min())
                            && r128 <= static_cast<__int128>(std::numeric_limits<int64_t>::max()))
                        {
                            int64_t r64 = static_cast<int64_t>(r128);
                            PropScalarConst rc;
                            rc.valid = true; rc.dtype = ns_int64; rc.dsize = 8;
                            std::memcpy(rc.bytes, &r64, 8);
                            prop_const[u] = rc;
                        }
                    }
                    (void)out;
                }
            }
        }

        for (int u = 0; u < len; ++u)
        {
            if (!ops[u]->is_op(op_ids::binary())) continue;
            auto *bop = static_cast<BinaryOp *>(ops[u]);
            if (bop->z->shape.size() == 0) continue;
            // Pure constant-only binary intermediates stay eligible for folding into
            // downstream consumers and dead-constant elimination rather than launching
            // a standalone scalar binary kernel on constant broadcasts.
            if (prop_const[u].valid && !bop->z->mem_ptr && !is_fused_output(bop->z))
                continue;
            // Fold 1: host-known scalar constant expression -> BinaryOp
            for (int sp = 1; sp >= 0; --sp)
            {
                Var *sv = sp == 1 ? bop->y : bop->x;
                Var *tv = sp == 1 ? bop->x : bop->y;
                const bool scale = tv->dtype() == ns_complex64 && sv->dtype() == ns_float32
                    && bop->z->dtype() == ns_complex64
                    && (bop->ns == ns_multiply || (sp == 1 && bop->ns == ns_divide));
                const bool allow_mixed_pow_scalar = (bop->ns == ns_pow && sp == 1);
                if (tv == sv || tv->shape != bop->z->shape
                    || (!scale && !allow_mixed_pow_scalar && tv->dtype() != sv->dtype()))
                    continue;
                NanoString eff = bop->ns;
                const auto scalar_dtype = scale ? sv->dtype() : tv->dtype();
                bool rev_scalar = false;
                if (!scale && !scalar_binary_eff_ns(bop->ns, sp, tv->dtype(), bop->z->dtype(), eff, rev_scalar))
                    continue;
                PropScalarConst svc = resolve_var_const(sv);
                if (!svc.valid) continue;
                ScalarBinaryFold fold;
                bool converted = false;
                if (eff == ns_pow)
                {
                    if (!svc.is_exact_two) continue;
                    converted = true;
                }
                else
                {
                    converted = convert_host_scalar_ptr(
                        svc.bytes, svc.dtype, svc.dsize, scalar_dtype, fold.scalar_bytes);
                }
                if (converted)
                {
                    if (eff == ns_pow)
                        fold.is_square = true;
                    else
                        fold.is_identity = is_identity_scalar(eff, rev_scalar, scalar_dtype, fold.scalar_bytes);
                    fold.active = true;
                    fold.reverse_scalar = rev_scalar;
                    fold.tensor_port = 1 - sp;
                    fold.eff_ns = eff;
                    fold.scalar_dtype = scalar_dtype;
                    scalar_folds[u] = fold;
                    break;
                }
            }
            if (scalar_folds[u].active) continue;
            // Keep both complex inputs intact. Only a real host scalar
            // eligible for Muls/Divs above may bypass its tensor producer.
            if (bop->z->dtype() == ns_complex64) continue;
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

        auto consumer_ignores_input = [&](int c, Var *prod_out) -> bool {
            if (skip_op[c] && !bcast_used_by_fold2[c])
                return true;
            if (scalar_folds[c].active && ops[c]->is_op(op_ids::binary()))
            {
                auto *cbop = static_cast<BinaryOp *>(ops[c]);
                Var *tv = scalar_folds[c].tensor_port == 0 ? cbop->x : cbop->y;
                return prod_out != tv;
            }
            return false;
        };

        // Unified reverse-topological dead-constant and Fold-2 broadcast elimination:
        // any internal propagated scalar constant (ArrayOp, BroadcastToOp, Cast/Neg,
        // or constant-only BinaryOp) whose consumers all skip or scalar-fold it is
        // elided cleanly without allocating or launching intermediate HBM kernels.
        int skipped_const_ops = 0;
        if (static_cast<int>(topo_order.size()) == len)
        {
            for (int ti = len - 1; ti >= 0; --ti)
            {
                const int u = topo_order[ti];
                if (out_edges[u].empty() || ops[u]->outputs().size() != 1) continue;
                Var *out = ops[u]->output(0);
                if (prop_const[u].valid && !out->mem_ptr && !is_fused_output(out))
                {
                    bool all_ignored = true;
                    for (int c : out_edges[u])
                    {
                        if (!consumer_ignores_input(c, out))
                        {
                            all_ignored = false;
                            break;
                        }
                    }
                    if (all_ignored)
                    {
                        skip_op[u] = 1;
                        ++skipped_const_ops;
                        continue;
                    }
                }
                if (ops[u]->is_op(op_ids::broadcast_to()))
                {
                    auto *bc = static_cast<BroadcastToOp *>(ops[u]);
                    if (bc->inputs().size() != 1 || bc->z->mem_ptr || is_fused_output(bc->z))
                    {
                        for (int c : out_edges[u])
                            if (bcast_folds[c].active && bcast_folds[c].bcast_op == u)
                                bcast_folds[c].active = false;
                        continue;
                    }
                    bool all_fold2 = true;
                    for (int c : out_edges[u])
                    {
                        if (!ops[c]->is_op(op_ids::binary()))
                        {
                            all_fold2 = false;
                            break;
                        }
                        auto *cbop = static_cast<BinaryOp *>(ops[c]);
                        if (bcast_folds[c].active && bcast_folds[c].bcast_op == u)
                        {
                            Var *tv = bcast_folds[c].folded_port == 0 ? cbop->y : cbop->x;
                            if (tv == bc->z)
                            {
                                all_fold2 = false;
                                break;
                            }
                        }
                        else
                        {
                            all_fold2 = false;
                            break;
                        }
                    }
                    if (all_fold2)
                    {
                        skip_op[u] = 1;
                        bcast_used_by_fold2[u] = 1;
                        const int xvid = find_internal_var(bc->x);
                        if (xvid >= 0)
                            var_outdeg[xvid] += static_cast<int>(out_edges[u].size()) - 1;
                    }
                    else
                    {
                        for (int c : out_edges[u])
                            if (bcast_folds[c].active && bcast_folds[c].bcast_op == u)
                                bcast_folds[c].active = false;
                    }
                }
            }
        }
        if (skipped_const_ops > 0)
            LOGvvv << "ACL ScalarConstProp elided_const_ops=" << skipped_const_ops;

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

        string unsupported_reason;
        for (int i = 0; i < len && unsupported_reason.empty(); ++i)
        {
            if (skip_op[i]) continue;
            if (cast_override_in[i] != nullptr)
            {
                auto *uop = static_cast<UnaryOp *>(ops[i]);
                unsupported_reason = acl_named_launcher_unsupported(
                    "Cast", AclOpFunctions::QueryKind::Cast, cast_override_in[i]->dtype(), uop->y->dtype());
                continue;
            }
            if (silu_folds[i] != nullptr)
            {
                auto *bop = static_cast<BinaryOp *>(ops[i]);
                unsupported_reason = acl_named_launcher_unsupported(
                    "SiLU", AclOpFunctions::QueryKind::Unary, silu_folds[i]->dtype(), bop->z->dtype());
                continue;
            }
            if (scalar_folds[i].active)
            {
                const auto &sf = scalar_folds[i];
                auto *bop = static_cast<BinaryOp *>(ops[i]);
                Var *tv = sf.tensor_port == 0 ? bop->x : bop->y;
                if (sf.is_square)
                {
                    unsupported_reason = acl_named_launcher_unsupported(
                        "Mul", AclOpFunctions::QueryKind::Binary, tv->dtype(), bop->z->dtype());
                }
                else
                {
                    if (!acl_dtype_supported(tv->dtype()))
                        unsupported_reason = string("ScalarBinaryFold does not support input dtype ")
                            + string(tv->dtype().to_cstring());
                    else if (!acl_dtype_supported(bop->z->dtype()))
                        unsupported_reason = string("ScalarBinaryFold does not support output dtype ")
                            + string(bop->z->dtype().to_cstring());
                }
                continue;
            }
            unsupported_reason = acl_single_op_unsupported(ops[i]);
        }

        int total = 0;
        dispatch_acl_sequence_checked(op, unsupported_reason, [&]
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
