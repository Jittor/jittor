// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// One generated AscendC kernel per eligible floating-point elementwise or
// trailing-axis reduction fused group.
//
// The generic ACL path (exec_acl_sequence) issues one aclnn launch per node of
// a fused group: a five-node activation or prologue+reduction costs five
// launches, each carrying a tensor-descriptor build, a workspace query, a
// kernel launch, and a full HBM round-trip. This file is the ACL analogue of
// what the CUDA backend does with nvcc: it turns the whole group into a single
// device kernel, compiles it with ccec, and launches it once.
//
// A group is eligible only when every fact needed for an accurate result is
// checked, never assumed:
//   * vars use supported float32/float16/bfloat16 (plus bool for compare/where)
//     combinations, device storage, and checked dense or broadcast layouts;
//   * alternatively, dense same-shape complex64 Add/Sub/Neg groups run
//     componentwise over twice as many float32 lanes;
//   * every node is an elementwise unary/binary/compare/ternary/copy or a
//     terminal trailing-axis reduce (sum/mean/max/min) with verified AscendC
//     vector lowering;
//   * a node output is written to global memory exactly when the executor
//     allocated it, and lives only in unified buffer otherwise.
// Anything else returns false and the caller runs its normal per-node path.
// Nothing here ever selects a different backend.
#include <acl/acl.h>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <unordered_set>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern char **environ;

#include "core/common.h"
#include "core/op.h"
#include "core/var.h"
#include "core/fused_op.h"
#include "ops/unary_op.h"
#include "ops/composite/array_op.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/ternary_op.h"
#include "ops/reduce_op.h"
#include "mem/allocator.h"
#include "runtime/device_state.h"
#include "utils/cache_compile.h"
#include "acl_jittor.h"
#include "acl_fused_ascendc.h"
#include "aclops/utils.h"

namespace jittor
{
    DECLARE_FLAG(string, cache_path);

    DEFINE_FLAG(int, use_acl_ascendc_fusion, 1,
        "Run eligible floating-point elementwise/reduction fused groups as one generated AscendC kernel");
    DEFINE_FLAG(int, acl_ascendc_min_nodes, 2,
        "Smallest fused group the AscendC path takes over (1 also replaces single-node groups)");
    DEFINE_FLAG(int, acl_ascendc_min_hits, 4,
        "Minimum invocations of an uncached fused group before synchronous AscendC compilation (0 compiles on first hit)");

    namespace
    {
        constexpr int kMaxNodes = 32;
        constexpr int kMaxArgs = 12;      // pointer parameters of one kernel
        constexpr int kUbBudget = 160 * 1024;
        constexpr int kMaxTile = 8192;
        constexpr int kMaxPreloadPeriod = 1024;
        constexpr int kMinTile = 256;
        constexpr int kElemsPerBlock = 2048;
        constexpr int kReduceOutChunk = 64;
        constexpr int kMaxReduces = 4;

        typedef void (*LaunchFn)(void **, uint32_t, uint32_t, void *);
        typedef void (*LaunchRedFn)(void **, uint32_t, uint32_t, uint32_t, void *);

        int64 fused_count = 0;
        int64 fused_node_count = 0;

        // Why a group was not taken, counted per reason. Only used for
        // coverage reports; costs one pointer compare on the reject path.
        std::mutex reject_mutex;
        std::unordered_map<string, int64> reject_counts;
        bool reject_trace = getenv("acl_ascendc_report") != nullptr;

        bool reject(const char *why)
        {
            if (reject_trace)
            {
                std::lock_guard<std::mutex> lock(reject_mutex);
                int64 &n = reject_counts[why];
                n++;
                if (n <= 3)
                    std::fprintf(stderr, "ACL_ASCENDC_REJECT %s\n", why);
            }
            return false;
        }

        // ---- node model -------------------------------------------------
        enum NodeKind
        {
            kCopy = 0,
            kUnary = 1,
            kBinary = 2,
            kConst = 3,
            kCompare = 4,
            kTernary = 5,
            kReduce = 6
        };

        // Input layout mode inside a fused group:
        //   0: dense [N] (or [M, R] for reduce groups)
        //   1: scalar (1 element broadcast across entire domain)
        //   2: trailing broadcast with small period P > 1 preloaded into UB
        //   3: row broadcast [M, 1] inside a trailing-axis reduce group (row r reads base[r])
        //   4: trailing broadcast with large period P > kMaxPreloadPeriod streamed per tile
        enum InputMode
        {
            kInDense = 0,
            kInScalar = 1,
            kInTrailingBcast = 2,
            kInRowBcast = 3,
            kInLargeTrailingBcast = 4
        };

        struct Node
        {
            NodeKind kind;
            NanoString ns;      // the operation this node performs
            int op_idx;         // index into FusedOp::ops
            int nin;
            int src[3];         // >=0 value index, <0 -(group input index + 1)
            int out_mat;        // materialized output index, or -1
            NanoString dtype;   // dtype of this node's output in the graph
            double cval = 0.0;  // float value of a folded constant node
            uint64_t const_raw_bits = 0; // exact raw bit pattern for kConst validation
            bool is_const_folded = false;   // compile-time host constant node
            bool is_nonfloat_const = false; // unmaterialized non-float scalar/bcast constant
            bool is_scalar_one = false;     // unmaterialized 1-element constant intermediate
            bool is_exact_two = false;      // exact mathematical 2 prior to lossy rounding
            bool round;         // the graph rounds here: re-round through the
                                // 2-byte scratch after the float computation
        };

        // Where a var lives inside the group, so the plan can find it again in
        // a later execution without re-running the analysis.
        struct VarSlot
        {
            int node;           // index into Plan::nodes
            int port;           // input port, or -1 for the node output
        };

        struct Plan
        {
            bool ok = false;
            vector<Node> nodes;
            vector<VarSlot> inputs;
            // 0: dense (or row-broadcast when input_mode[i] == kInRowBcast).
            // P>0: broadcast operand whose value at flat index i is base[i % P].
            vector<int> input_period;
            vector<int> input_mode;
            vector<VarSlot> outputs;
            // Kernel argument types. Node::dtype retains the logical graph type.
            bool complex_linear = false;
            vector<NanoString> input_dtype;
            vector<NanoString> output_dtype;
            int align = 8;
            bool widen = false;            // compute in float32 for half/bfloat16
            NanoString wide_dtype = ns_float32;  // 2-byte type used for rounding
            bool scratch = false;          // at least one node rounds
            bool has_reduce = false;
            NanoString reduce_ns = ns_add;
            int reduce_node = -1;
            int reduce_out_idx = -1;
            int reduce_trailing_dims = 0;  // count of trailing reduced axes
            vector<int> reduce_nodes;      // 1..kMaxReduces terminal reduce nodes
            vector<int> reduce_out_idxs;   // corresponding materialized output indices
            vector<NanoString> reduce_ns_list;
            LaunchFn launch = nullptr;
            LaunchRedFn launch_red = nullptr;
        };

        Var *locate(FusedOp *fop, const vector<Node> &nodes, const VarSlot &s)
        {
            Op *op = fop->ops[nodes[s.node].op_idx];
            return s.port < 0 ? op->output(0) : op->input(s.port);
        }

        // ---- supported AscendC vector intrinsics -------------------------
        const char *binary_intrinsic(NanoString ns)
        {
            if (ns == ns_add) return "Add";
            if (ns == ns_subtract) return "Sub";
            if (ns == ns_multiply) return "Mul";
            if (ns == ns_divide) return "Div";
            if (ns == ns_maximum) return "Max";
            if (ns == ns_minimum) return "Min";
            return nullptr;
        }

        const char *compare_cmpmode(NanoString ns)
        {
            if (ns == ns_less) return "CMPMODE::LT";
            if (ns == ns_less_equal) return "CMPMODE::LE";
            if (ns == ns_greater) return "CMPMODE::GT";
            if (ns == ns_greater_equal) return "CMPMODE::GE";
            if (ns == ns_equal) return "CMPMODE::EQ";
            // dav-c220 CMPMODE::NE returns 0 on NaN; lower != via CMPMODE::EQ
            // and swap Select branches at kTernary consumers for exact IEEE NaN semantics.
            if (ns == ns_not_equal) return "CMPMODE::EQ";
            return nullptr;
        }

        bool unary_supported(NanoString ns)
        {
            return ns == ns_abs || ns == ns_negative || ns == ns_cast
                || ns == ns_exp || ns == ns_log || ns == ns_sqrt
                || ns == ns_sigmoid || ns == ns_tanh || ns == ns_relu;
        }

        string format_ascendc_float(double v)
        {
            if (std::isnan(v)) return "__builtin_nanf(\"\")";
            if (std::isinf(v)) return std::signbit(v) ? "-__builtin_inff()" : "__builtin_inff()";
            if (v == 0.0 && std::signbit(v)) return "-0.0f";
            char cbuf[48];
            std::snprintf(cbuf, sizeof(cbuf), "%.17g", v);
            return string(cbuf);
        }

        bool reduce_supported(NanoString ns)
        {
            return ns == ns_add || ns == ns_mean
                || ns == ns_maximum || ns == ns_minimum;
        }

        bool supported_dtype(NanoString ns, int &esize, string &ctype)
        {
            if (ns == ns_float32) { esize = 4; ctype = "float"; return true; }
            if (ns == ns_float16) { esize = 2; ctype = "half"; return true; }
            if (ns == ns_bfloat16) { esize = 2; ctype = "bfloat16_t"; return true; }
            return false;
        }

        // Elements in one 32-byte vector lane.
        int vec_lane(NanoString ns)
        {
            if (ns == ns_float32) return 8;
            if (ns == ns_bool) return 32;
            return 16;
        }

        bool is_2byte(NanoString ns) { return ns == ns_float16 || ns == ns_bfloat16; }
        int dtype_size(NanoString ns)
        {
            if (ns == ns_float32) return 4;
            if (ns == ns_bool) return 1;
            return 2;
        }
        const char *ctype_of(NanoString ns)
        {
            if (ns == ns_float32) return "float";
            if (ns == ns_float16) return "half";
            if (ns == ns_bool) return "uint8_t";
            return "bfloat16_t";
        }

        bool var_is_plain(Var *v, NanoString dtype)
        {
            return v && v->dtype() == dtype && v->is_contiguous()
                && v->storage_offset_bytes == 0;
        }

        // A pure broadcast view: some leading axes repeat (stride 0) and the
        // trailing axes are densely packed. Returns the period P, so the value
        // at flat index i is base[i % P]; 0 when the view is anything else.
        int broadcast_period(Var *v, int vec = 8)
        {
            const int nd = (int)v->shape.size();
            if (nd == 0 || (int)v->storage_strides.size() != nd) return 0;
            int64 e = 1;
            int d = nd - 1;
            for (; d >= 0; d--)
            {
                if (v->shape[d] == 1) { continue; }
                if (v->storage_strides[d] != e) break;
                e *= v->shape[d];
            }
            for (int k = d; k >= 0; k--)
                if (v->shape[k] != 1 && v->storage_strides[k] != 0) return 0;
            if (e <= 0 || e > (int64)0x40000000) return 0;
            if (v->storage_span_bytes() != e * v->dtype().dsize()) return 0;
            if (e == v->num) return 0;               // dense, not a broadcast
            if (e != 1 && (e % vec) != 0) return 0;  // 32-byte copies only
            return (int)e;
        }

        // Pure leading-axis broadcast represented by an explicit BroadcastToOp:
        // `v` is contiguous, and all non-broadcast axes of `out` form a trailing
        // suffix of product P = v->num with P < out->num and (P == 1 || P % vec == 0).
        int broadcast_op_trailing_period(Op *op, Var *v, int vec = 8)
        {
            if (!op || std::strcmp(op->name(), "broadcast_to") != 0) return 0;
            if (!v || !var_is_plain(v, v->dtype())) return 0;
            Var *out = op->output(0);
            if (!out || v->num <= 0 || out->num <= v->num) return 0;
            auto *bop = static_cast<BroadcastToOp *>(op);
            const int zdim = (int)out->shape.size();
            if (zdim <= 0) return 0;
            bool in_bcast_prefix = false;
            int64 e = 1;
            for (int d = zdim - 1; d >= 0; d--)
            {
                int64 s = out->shape[d];
                if (s == 1) continue;
                bool is_bcast = ((bop->bcast_mask >> d) & 1u) != 0;
                if (is_bcast)
                {
                    in_bcast_prefix = true;
                }
                else
                {
                    if (in_bcast_prefix) return 0;
                    e *= s;
                }
            }
            if (e != v->num || e >= out->num) return 0;
            if (e > (int64)0x40000000) return 0;
            if (e != 1 && (e % vec) != 0) return 0;
            return (int)e;
        }

        // Row broadcast view for a trailing-axis reduce group with `k` outer
        // axes (product M) and `nd - k` trailing reduced axes (product R):
        // trailing axes all have stride 0 (or size 1), while outer axes form a
        // contiguous M-element buffer (storage_span_bytes == M * dsize).
        bool is_row_broadcast_view(Var *v, int outer_dims, int64 rows)
        {
            if (!v || v->storage_offset_bytes != 0 || outer_dims <= 0 || rows <= 1)
                return false;
            const int nd = (int)v->shape.size();
            if (nd <= outer_dims || (int)v->storage_strides.size() != nd) return false;
            for (int d = outer_dims; d < nd; d++)
                if (v->shape[d] != 1 && v->storage_strides[d] != 0) return false;
            int64 stride = 1;
            for (int d = outer_dims - 1; d >= 0; d--)
            {
                if (v->shape[d] == 1) continue;
                if (v->storage_strides[d] != stride) return false;
                stride *= v->shape[d];
            }
            if (stride != rows) return false;
            return v->storage_span_bytes() == rows * v->dtype().dsize();
        }

        bool var_on_device(Var *v)
        {
            return v->mem_ptr && v->allocator && v->allocator->is_cuda()
                && (reinterpret_cast<uintptr_t>(v->mem_ptr) % 32) == 0;
        }

        float fp16_bits_to_float(uint16_t bits)
        {
            uint32_t s = (bits >> 15) & 1u, e = (bits >> 10) & 0x1fu, m = bits & 0x3ffu;
            uint32_t wide = 0;
            if (e == 0)
            {
                if (m == 0) wide = s << 31;
                else
                {
                    e = 1;
                    while ((m & 0x400u) == 0) { m <<= 1; e--; }
                    m &= 0x3ffu;
                    wide = (s << 31) | ((e + 127 - 15) << 23) | (m << 13);
                }
            }
            else if (e == 31) wide = (s << 31) | 0x7f800000u | (m << 13);
            else wide = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
            float f = 0.0f;
            std::memcpy(&f, &wide, sizeof(f));
            return f;
        }

        uint16_t float32_to_fp16_bits(float f)
        {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
            int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = u & 0x007FFFFFu;
            if ((u & 0x7F800000u) == 0x7F800000u)
                return static_cast<uint16_t>(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
            if (exp <= 0)
            {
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
            if (round_bit && (sticky || (half_m & 1u)))
            {
                half_m++;
                if (half_m == 0x0400u)
                {
                    half_m = 0;
                    exp++;
                    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                }
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
        }

        float bf16_bits_to_float(uint16_t bits)
        {
            uint32_t wide = static_cast<uint32_t>(bits) << 16;
            float f = 0.0f;
            std::memcpy(&f, &wide, sizeof(f));
            return f;
        }

        uint16_t float32_to_bf16_bits(float f)
        {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0)
                return static_cast<uint16_t>((u >> 16) | 0x0040u);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }

        float round_to_float_dtype(float f, NanoString dt)
        {
            if (dt == ns_float16) return fp16_bits_to_float(float32_to_fp16_bits(f));
            if (dt == ns_bfloat16) return bf16_bits_to_float(float32_to_bf16_bits(f));
            return f;
        }

        struct HostScalarVal
        {
            bool valid = false;
            bool is_int = false;
            bool is_unsigned = false;
            bool is_exact_two = false;
            int64_t ival = 0;
            uint64_t uval = 0;
            double fval = 0.0;
            NanoString dtype = ns_float32;
            uint64_t raw_bits = 0;
        };

        // Extract exact scalar value and bit pattern from a host-known 1-element ArrayOp.
        HostScalarVal extract_host_scalar(ArrayOp *aop)
        {
            HostScalarVal hs;
            if (!aop || !aop->output || aop->output->num != 1 || !aop->host_value_known())
                return hs;
            const void *ptr = aop->ptr<void>();
            if (!ptr) return hs;
            NanoString dt = aop->output->dtype();
            hs.dtype = dt;
            if (dt == ns_float32)
            {
                float v = 0.0f;
                uint32_t u = 0;
                std::memcpy(&v, ptr, 4);
                std::memcpy(&u, ptr, 4);
                hs.valid = true;
                hs.fval = static_cast<double>(v);
                hs.raw_bits = u;
                hs.is_exact_two = (v == 2.0f);
                return hs;
            }
            if (dt == ns_float16)
            {
                uint16_t bits = 0;
                std::memcpy(&bits, ptr, 2);
                hs.valid = true;
                hs.fval = static_cast<double>(fp16_bits_to_float(bits));
                hs.raw_bits = bits;
                hs.is_exact_two = (bits == 0x4000u);
                return hs;
            }
            if (dt == ns_bfloat16)
            {
                uint16_t bits = 0;
                std::memcpy(&bits, ptr, 2);
                hs.valid = true;
                hs.fval = static_cast<double>(bf16_bits_to_float(bits));
                hs.raw_bits = bits;
                hs.is_exact_two = (bits == 0x4000u);
                return hs;
            }
            if (dt == ns_float64)
            {
                double v = 0.0;
                if (aop->has_python_float) v = aop->python_float;
                else std::memcpy(&v, ptr, 8);
                uint64_t u = 0;
                std::memcpy(&u, &v, 8);
                hs.valid = true;
                hs.fval = v;
                hs.raw_bits = u;
                hs.is_exact_two = (v == 2.0);
                return hs;
            }
            if (dt == ns_int8)
            {
                int8_t v = 0;
                std::memcpy(&v, ptr, 1);
                hs.valid = true; hs.is_int = true; hs.ival = v;
                hs.fval = static_cast<double>(v);
                hs.raw_bits = static_cast<uint8_t>(v);
                hs.is_exact_two = (v == 2);
                return hs;
            }
            if (dt == ns_int16)
            {
                int16_t v = 0;
                std::memcpy(&v, ptr, 2);
                hs.valid = true; hs.is_int = true; hs.ival = v;
                hs.fval = static_cast<double>(v);
                hs.raw_bits = static_cast<uint16_t>(v);
                hs.is_exact_two = (v == 2);
                return hs;
            }
            if (dt == ns_int32)
            {
                int32_t v = 0;
                std::memcpy(&v, ptr, 4);
                hs.valid = true; hs.is_int = true; hs.ival = v;
                hs.fval = static_cast<double>(v);
                hs.raw_bits = static_cast<uint32_t>(v);
                hs.is_exact_two = (v == 2);
                return hs;
            }
            if (dt == ns_int64)
            {
                int64_t v = 0;
                std::memcpy(&v, ptr, 8);
                hs.valid = true; hs.is_int = true; hs.ival = v;
                hs.fval = static_cast<double>(v);
                hs.raw_bits = static_cast<uint64_t>(v);
                hs.is_exact_two = (v == 2);
                return hs;
            }
            if (dt == ns_uint8)
            {
                uint8_t v = 0;
                std::memcpy(&v, ptr, 1);
                hs.valid = true; hs.is_unsigned = true; hs.uval = v;
                hs.fval = static_cast<double>(v);
                hs.raw_bits = v;
                hs.is_exact_two = (v == 2u);
                return hs;
            }
            if (dt == ns_uint16)
            {
                uint16_t v = 0;
                std::memcpy(&v, ptr, 2);
                hs.valid = true; hs.is_unsigned = true; hs.uval = v;
                hs.fval = static_cast<double>(v);
                hs.raw_bits = v;
                hs.is_exact_two = (v == 2u);
                return hs;
            }
            if (dt == ns_uint32)
            {
                uint32_t v = 0;
                std::memcpy(&v, ptr, 4);
                hs.valid = true; hs.is_unsigned = true; hs.uval = v;
                hs.fval = static_cast<double>(v);
                hs.raw_bits = v;
                hs.is_exact_two = (v == 2u);
                return hs;
            }
            if (dt == ns_uint64)
            {
                uint64_t v = 0;
                std::memcpy(&v, ptr, 8);
                hs.valid = true; hs.is_unsigned = true; hs.uval = v;
                hs.fval = static_cast<double>(v);
                hs.raw_bits = v;
                hs.is_exact_two = (v == 2ull);
                return hs;
            }
            if (dt == ns_bool)
            {
                uint8_t v = 0;
                std::memcpy(&v, ptr, 1);
                hs.valid = true; hs.is_int = true; hs.ival = v ? 1 : 0;
                hs.fval = v ? 1.0 : 0.0;
                hs.raw_bits = static_cast<uint64_t>(hs.ival);
                hs.is_exact_two = false;
                return hs;
            }
            return hs;
        }

        // Convert a host scalar to a supported float dtype (fp32/fp16/bf16)
        // with zero double-rounding risk.
        bool cast_host_scalar_to_float_dtype(const HostScalarVal &s, NanoString dst_dt, double &out_val)
        {
            if (!s.valid) return false;
            if (dst_dt == ns_float32)
            {
                if (s.is_int) out_val = static_cast<double>(static_cast<float>(s.ival));
                else if (s.is_unsigned) out_val = static_cast<double>(static_cast<float>(s.uval));
                else out_val = static_cast<double>(static_cast<float>(s.fval));
                return true;
            }
            if (dst_dt == ns_float16)
            {
                if (s.is_int)
                {
                    if (s.ival < -65504 || s.ival > 65504) return false;
                    out_val = static_cast<double>(round_to_float_dtype(static_cast<float>(s.ival), ns_float16));
                    return true;
                }
                if (s.is_unsigned)
                {
                    if (s.uval > 65504ull) return false;
                    out_val = static_cast<double>(round_to_float_dtype(static_cast<float>(s.uval), ns_float16));
                    return true;
                }
                if (!std::isfinite(s.fval)) return false;
                if (s.dtype == ns_float64 && static_cast<double>(static_cast<float>(s.fval)) != s.fval)
                    return false;
                float r = round_to_float_dtype(static_cast<float>(s.fval), ns_float16);
                if (!std::isfinite(r)) return false;
                out_val = static_cast<double>(r);
                return true;
            }
            if (dst_dt == ns_bfloat16)
            {
                if (s.is_int)
                {
                    if (s.ival < -(1LL << 24) || s.ival > (1LL << 24)) return false;
                    out_val = static_cast<double>(round_to_float_dtype(static_cast<float>(s.ival), ns_bfloat16));
                    return true;
                }
                if (s.is_unsigned)
                {
                    if (s.uval > (1ULL << 24)) return false;
                    out_val = static_cast<double>(round_to_float_dtype(static_cast<float>(s.uval), ns_bfloat16));
                    return true;
                }
                if (!std::isfinite(s.fval)) return false;
                if (s.dtype == ns_float64 && static_cast<double>(static_cast<float>(s.fval)) != s.fval)
                    return false;
                float r = round_to_float_dtype(static_cast<float>(s.fval), ns_bfloat16);
                if (!std::isfinite(r)) return false;
                out_val = static_cast<double>(r);
                return true;
            }
            return false;
        }

        NodeKind classify(Op *op)
        {
            const char *n = op->name();
            if (std::strcmp(n, "binary") == 0)
                return compare_cmpmode(op->ns) ? kCompare : kBinary;
            if (std::strcmp(n, "unary") == 0) return kUnary;
            if (std::strcmp(n, "ternary") == 0) return kTernary;
            if (std::strcmp(n, "reduce") == 0) return kReduce;
            if (std::strcmp(n, "array") == 0) return kConst;
            return kCopy;   // "contiguous" or "broadcast_to"
        }

        // Check before cache lookup: the structural key omits extents and
        // output layouts. A complex scalar cannot use kInScalar, which would
        // broadcast only its real lane.
        bool dense_complex_linear(FusedOp *fop)
        {
            Var *ref = fop->ops.front()->output(0);
            if (ref->num <= 0 || ref->num > 0x7fffffff / 2) return false;
            auto matches = [&](Var *v) {
                return var_is_plain(v, ns_complex64) && v->num == ref->num
                    && v->shape == ref->shape && !v->has_unresolved_storage_layout()
                    && (!v->mem_ptr || acl_complex_layout(v));
            };
            for (Op *op : fop->ops)
            {
                const auto kind = classify(op);
                if (!((kind == kBinary && (op->ns == ns_add || op->ns == ns_subtract))
                      || (kind == kUnary && op->ns == ns_negative)))
                    return false;
                if (op->inputs().size() != (kind == kBinary ? 2 : 1)) return false;
                if (op->outputs().size() != 1 || !matches(op->output(0))) return false;
                for (Var *v : op->inputs())
                    if (!matches(v)) return false;
            }
            return true;
        }

        // ---- source generation -------------------------------------------
        int64 gcd64(int64 a, int64 b) { while (b) { int64 t = a % b; a = b; b = t; } return a; }

        bool can_inline_const_binary(const vector<Node> &nodes, const Node &nd, int const_port)
        {
            if (nd.kind != kBinary) return false;
            if (nd.ns == ns_pow)
            {
                if (const_port != 1 || nd.src[1] < 0) return false;
                return nodes[nd.src[1]].is_exact_two;
            }
            if (nd.src[const_port] >= 0 && nodes[nd.src[const_port]].is_nonfloat_const)
                return false;
            if (nd.ns == ns_add || nd.ns == ns_multiply
                || nd.ns == ns_maximum || nd.ns == ns_minimum)
                return true;
            if (nd.ns == ns_subtract && const_port == 1)
                return true;
            return false;
        }

        string generate_source(const Plan &plan, int &tile_out)
        {
            const vector<Node> &nodes = plan.nodes;
            const vector<int> &period = plan.input_period;
            const vector<NanoString> &idtype = plan.input_dtype;
            const vector<NanoString> &odtype = plan.output_dtype;
            const bool widen = plan.widen;
            const bool has_reduce = plan.has_reduce;
            vector<int> red_nodes = plan.reduce_nodes;
            vector<int> red_outs = plan.reduce_out_idxs;
            vector<NanoString> red_nss = plan.reduce_ns_list;
            if (has_reduce && red_nodes.empty() && plan.reduce_node >= 0)
            {
                red_nodes.push_back(plan.reduce_node);
                red_outs.push_back(plan.reduce_out_idx);
                red_nss.push_back(plan.reduce_ns);
            }
            const int n_red = has_reduce ? (int)red_nodes.size() : 0;
            auto is_red_out = [&](int oi) -> bool
            {
                for (int ri = 0; ri < n_red; ri++)
                    if (red_outs[ri] == oi) return true;
                return false;
            };
            const int nn = (int)nodes.size();
            const int n_in = (int)period.size();
            const int n_out = (int)odtype.size();
            int n_streamed_in = 0;
            for (int i = 0; i < n_in; ++i) {
                int mode = i < (int)plan.input_mode.size() ? plan.input_mode[i]
                    : (period[i] == 0 ? kInDense : (period[i] == 1 ? kInScalar : kInTrailingBcast));
                if (mode == kInDense || mode == kInLargeTrailingBcast) ++n_streamed_in;
            }
            // dav-c220 exposes only eight VECIN/VECOUT event IDs. Three or
            // more streamed operands/outputs therefore share one VECCALC
            // buffer and one event pair instead of allocating 2 queues each.
            const bool shared_streamed_in = n_streamed_in >= 3;
            const bool shared_streamed_out = n_out >= 3;

            auto imode = [&](int i) -> int {
                if (i < (int)plan.input_mode.size()) return plan.input_mode[i];
                if (period[i] == 0) return kInDense;
                return period[i] == 1 ? kInScalar : kInTrailingBcast;
            };

            // Determine whether a compile-time constant node (kConst, broadcast/copy,
            // cast/negation, or constant-only binary expression) can be folded directly
            // into scalar vector ops (Adds/Muls/Maxs/Mins or pow(x,2)->Mul) instead of
            // materializing a full JT_TILE temp buffer via Duplicate.
            vector<bool> const_inlined(nn, false);
            vector<double> const_val_of(nn, 0.0);
            vector<bool> is_const_like(nn, false);
            for (int i = 0; i < nn; i++)
            {
                if (nodes[i].is_const_folded)
                {
                    is_const_like[i] = true;
                    const_val_of[i] = nodes[i].cval;
                }
            }
            for (int i = nn - 1; i >= 0; i--)
            {
                if (!is_const_like[i] || nodes[i].out_mat >= 0) continue;
                bool all_foldable = true;
                bool has_user = false;
                for (int u = 0; u < nn; u++)
                {
                    for (int j = 0; j < nodes[u].nin; j++)
                    {
                        if (nodes[u].src[j] != i) continue;
                        has_user = true;
                        if (const_inlined[u] || is_const_like[u]) continue;
                        if (!can_inline_const_binary(nodes, nodes[u], j))
                            all_foldable = false;
                        // If both operands of a non-folded binary op are constants, keep one materialized.
                        if (nodes[u].kind == kBinary
                            && nodes[u].src[1 - j] >= 0
                            && is_const_like[nodes[u].src[1 - j]])
                            all_foldable = false;
                    }
                }
                if (has_user && all_foldable)
                    const_inlined[i] = true;
            }
            for (int i = 0; i < nn; i++)
            {
                // Non-float scalar/broadcast constants must be completely folded away.
                if (nodes[i].is_nonfloat_const && !const_inlined[i])
                    return string();
                if (nodes[i].kind == kBinary && nodes[i].ns == ns_pow
                    && !(nodes[i].src[1] >= 0 && const_inlined[nodes[i].src[1]]
                         && nodes[nodes[i].src[1]].is_exact_two))
                    return string();
            }

            // Temporary-slot allocation: float values live in bt<slot>,
            // compare bitmasks live in bm<slot>.
            vector<int> last_use(nn, -1);
            vector<int> use_count(nn, 0);
            for (int i = 0; i < nn; i++)
            {
                if (const_inlined[i] || is_const_like[i]) continue;
                for (int j = 0; j < nodes[i].nin; j++)
                    if (nodes[i].src[j] >= 0 && !const_inlined[nodes[i].src[j]])
                    {
                        last_use[nodes[i].src[j]] = i;
                        use_count[nodes[i].src[j]]++;
                    }
            }
            // Avoid redundant double-round on terminal outputs (store already casts
            // with CAST_RINT) and skip intermediate round on single-use sigmoid inside
            // x * sigmoid(x) (matching CANN aclnnSiLU's internal FP32 multiplication).
            vector<bool> node_round(nn, false);
            for (int i = 0; i < nn; i++)
            {
                bool r = nodes[i].round && plan.scratch;
                if (r && nodes[i].out_mat >= 0 && use_count[i] == 0)
                    r = false;
                if (r && nodes[i].kind == kUnary && nodes[i].ns == ns_sigmoid
                    && nodes[i].out_mat < 0 && use_count[i] == 1)
                {
                    int u = last_use[i];
                    if (u >= 0 && nodes[u].kind == kBinary && nodes[u].ns == ns_multiply)
                    {
                        int x_src = nodes[i].src[0];
                        if (nodes[u].src[0] == x_src || nodes[u].src[1] == x_src)
                            r = false;
                    }
                }
                node_round[i] = r;
            }

            vector<int> slot_of(nn, -1);
            vector<int> mask_slot_of(nn, -1);
            int n_temp = 0;
            int n_mask = 0;
            bool any_bool_input = false;
            bool any_cmp_or_sel = false;
            bool need_one = false;
            bool any_round = false;
            for (int i = 0; i < n_in; i++)
                if (idtype[i] == ns_bool) any_bool_input = true;
            for (int i = 0; i < nn; i++)
            {
                if (node_round[i]) any_round = true;
                if (nodes[i].kind == kUnary && (nodes[i].ns == ns_sigmoid || nodes[i].ns == ns_tanh))
                    need_one = true;
            }
            {
                vector<int> pool;
                vector<int> mpool;
                for (int i = 0; i < nn; i++)
                {
                    if (nodes[i].kind == kCompare || nodes[i].kind == kTernary)
                        any_cmp_or_sel = true;
                    if (const_inlined[i] || nodes[i].kind == kReduce) continue;
                    if (nodes[i].kind == kCompare)
                    {
                        if (mpool.empty()) { mask_slot_of[i] = n_mask++; }
                        else { mask_slot_of[i] = mpool.back(); mpool.pop_back(); }
                    }
                    else if (nodes[i].out_mat < 0)
                    {
                        if (pool.empty()) { slot_of[i] = n_temp++; }
                        else { slot_of[i] = pool.back(); pool.pop_back(); }
                    }
                    for (int j = 0; j < nodes[i].nin; j++)
                    {
                        int v = nodes[i].src[j];
                        if (v < 0 || last_use[v] != i) continue;
                        bool seen = false;
                        for (int k = 0; k < j; k++)
                        {
                            if (nodes[i].src[k] == v) { seen = true; break; }
                        }
                        if (seen) continue;
                        if (slot_of[v] >= 0) pool.push_back(slot_of[v]);
                        if (mask_slot_of[v] >= 0) mpool.push_back(mask_slot_of[v]);
                    }
                }
            }

            // Defensive verification: every non-inlined operand must have a valid slot.
            for (int i = 0; i < nn; i++)
            {
                if (const_inlined[i] || is_const_like[i]) continue;
                for (int j = 0; j < nodes[i].nin; j++)
                {
                    int v = nodes[i].src[j];
                    if (v < 0) continue;
                    if (const_inlined[v])
                    {
                        if (nodes[i].kind == kBinary && can_inline_const_binary(nodes, nodes[i], j))
                            continue;
                        return string();
                    }
                    if (nodes[v].kind == kCompare)
                    {
                        if (mask_slot_of[v] < 0) return string();
                    }
                    else if (nodes[v].out_mat < 0 && slot_of[v] < 0)
                    {
                        return string();
                    }
                }
            }

            auto is_streamed = [&](int i) -> bool
            {
                int m = imode(i);
                return m == kInDense || m == kInLargeTrailingBcast;
            };

            // Unified buffer accounting in bytes per element.
            int64 bytes = 0;
            int64 fixed_bytes = 0;
            for (int i = 0; i < n_in; i++)
            {
                int m = imode(i);
                int d = dtype_size(idtype[i]);
                if (is_streamed(i))
                {
                    bytes += (shared_streamed_in ? 1 : 2) * d;
                    if (idtype[i] == ns_bool)
                        bytes += 2 + 4 + 1;   // half cast + float cast + uint8 bitmask (upper bound 1B/elem)
                    else if (widen && d < 4)
                        bytes += 4;
                }
                else
                {
                    // Broadcast / scalar / row-broadcast owns bp (and bx if widened).
                    bytes += d + ((widen && d < 4 && idtype[i] != ns_bool) ? 4 : 0);
                    if (idtype[i] == ns_bool) bytes += 2 + 4 + 1;
                    if (m == kInScalar || m == kInRowBcast) fixed_bytes += 32;
                }
            }
            for (int i = 0; i < n_out; i++)
            {
                if (has_reduce && is_red_out(i))
                {
                    // Batched reduced output queue (kReduceOutChunk elements) + float staging.
                    int d = dtype_size(odtype[i]);
                    fixed_bytes += 2 * kReduceOutChunk * d + kReduceOutChunk * 4;
                    continue;
                }
                int d = dtype_size(odtype[i]);
                bytes += (shared_streamed_out ? 1 : 2) * d + ((d < 4) ? 4 : 0);
            }
            bytes += (int64)n_temp * 4;
            if (n_mask > 0) bytes += (int64)n_mask * 1;  // exact is 1/8 B/elem; conservative 1B/elem
            if (any_round) bytes += 2;      // 2-byte round-trip buffer
            if (need_one) bytes += 4;       // exact 1.0f buffer for Div in sigmoid/tanh
            if (has_reduce)
            {
                // bacc<i> (n_red * JT_TILE * 4) + shared bwork (JT_TILE * 1) + bred (n_red * 32B)
                bytes += (int64)n_red * 4 + 1;
                fixed_bytes += (int64)n_red * 32;
            }
            if (bytes <= 0) return string();
            int tile_gran = (any_cmp_or_sel || any_bool_input) ? 256 : 64;
            int eff_align = plan.align;
            if (any_cmp_or_sel || any_bool_input)
                eff_align = (int)(eff_align / gcd64(eff_align, 256) * 256);
            int tile = (int)((kUbBudget - fixed_bytes) / bytes);
            tile = tile / tile_gran * tile_gran;
            if (tile > kMaxTile) tile = kMaxTile;
            tile = tile / eff_align * eff_align;
            if (tile < eff_align || tile < kMinTile) return string();
            tile_out = tile;

            auto value_name = [&](int v) -> string
            {
                if (nodes[v].kind == kCompare) return "m" + S(mask_slot_of[v]);
                if (nodes[v].out_mat >= 0) return "y" + S(nodes[v].out_mat);
                return "t" + S(slot_of[v]);
            };
            auto operand = [&](const Node &nd, int j) -> string
            {
                if (nd.src[j] >= 0) return value_name(nd.src[j]);
                int g = -nd.src[j] - 1;
                if (idtype[g] == ns_bool) return "mi_msk" + S(g);
                if (is_streamed(g)) return "x" + S(g);
                return (widen ? "pf" : "p") + S(g);
            };

            const char *WT = ctype_of(plan.wide_dtype);
            std::ostringstream s;
            s << "// generated by jittor backends/acl/src/acl_fused_ascendc.cc\n"
              << "#include \"kernel_operator.h\"\n#include <acl/acl.h>\nusing namespace AscendC;\n\n"
              << "constexpr int32_t JT_TILE = " << tile << ";\n"
              << "constexpr uint32_t JT_ALIGN = " << eff_align << ";\n\n";

            auto emit_round = [&](const string &dst, const char *indent)
            {
                s << indent << "Cast(scr, " << dst << ", RoundMode::CAST_RINT, cur);\n"
                  << indent << "Cast(" << dst << ", scr, RoundMode::CAST_NONE, cur);\n";
            };

            auto emit_node_body = [&](const char *indent)
            {
                if (any_cmp_or_sel)
                    s << indent << "uint32_t cur64 = (cur + 63u) & ~63u;\n";
                for (int i = 0; i < nn; i++)
                {
                    const Node &nd = nodes[i];
                    if (const_inlined[i] || nd.kind == kReduce) continue;
                    string dst = value_name(i);
                    if (is_const_like[i])
                    {
                        s << indent << "Duplicate(" << dst << ", (float)("
                          << format_ascendc_float(const_val_of[i]) << "), cur);\n";
                        continue;
                    }
                    if (nd.kind == kCompare)
                    {
                        s << indent << "Compare(" << dst << ", " << operand(nd, 0) << ", "
                          << operand(nd, 1) << ", " << compare_cmpmode(nd.ns) << ", cur64);\n"
                          << indent << "PipeBarrier<PIPE_V>();\n";
                        continue;
                    }
                    if (nd.kind == kTernary)
                    {
                        bool inv_ne = (nd.src[0] >= 0
                            && nodes[nd.src[0]].kind == kCompare
                            && nodes[nd.src[0]].ns == ns_not_equal);
                        string t_op = operand(nd, inv_ne ? 2 : 1);
                        string f_op = operand(nd, inv_ne ? 1 : 2);
                        s << indent << "Select(" << dst << ", " << operand(nd, 0) << ", "
                          << t_op << ", " << f_op
                          << ", SELMODE::VSEL_TENSOR_TENSOR_MODE, cur64);\n"
                          << indent << "PipeBarrier<PIPE_V>();\n";
                        if (node_round[i]) emit_round(dst, indent);
                        continue;
                    }
                    if (nd.kind == kBinary)
                    {
                        int cport = -1;
                        if (nd.src[0] >= 0 && const_inlined[nd.src[0]]) cport = 0;
                        else if (nd.src[1] >= 0 && const_inlined[nd.src[1]]) cport = 1;
                        if (cport >= 0 && can_inline_const_binary(nodes, nd, cport))
                        {
                            double cv = const_val_of[nd.src[cport]];
                            string other = operand(nd, 1 - cport);
                            if (nd.ns == ns_pow)
                            {
                                s << indent << "Mul(" << dst << ", " << other << ", " << other << ", cur);\n";
                            }
                            else if (nd.ns == ns_maximum && cv == 0.0 && !std::signbit(cv))
                            {
                                s << indent << "Relu(" << dst << ", " << other << ", cur);\n";
                            }
                            else
                            {
                                double eff_c = (nd.ns == ns_subtract) ? -cv : cv;
                                const char *sop = (nd.ns == ns_add || nd.ns == ns_subtract) ? "Adds"
                                    : (nd.ns == ns_multiply) ? "Muls"
                                    : (nd.ns == ns_maximum) ? "Maxs" : "Mins";
                                s << indent << sop << "(" << dst << ", " << other
                                  << ", (float)(" << format_ascendc_float(eff_c) << "), cur);\n";
                            }
                        }
                        else
                        {
                            s << indent << binary_intrinsic(nd.ns) << "(" << dst << ", "
                              << operand(nd, 0) << ", " << operand(nd, 1) << ", cur);\n";
                        }
                    }
                    else if (nd.kind == kUnary && nd.ns == ns_abs)
                    {
                        s << indent << "Abs(" << dst << ", " << operand(nd, 0) << ", cur);\n";
                    }
                    else if (nd.kind == kUnary && nd.ns == ns_negative)
                    {
                        s << indent << "Muls(" << dst << ", " << operand(nd, 0) << ", -1.0f, cur);\n";
                    }
                    else if (nd.kind == kUnary && nd.ns == ns_exp)
                    {
                        s << indent << "Exp(" << dst << ", " << operand(nd, 0) << ", cur);\n";
                    }
                    else if (nd.kind == kUnary && nd.ns == ns_log)
                    {
                        s << indent << "Ln(" << dst << ", " << operand(nd, 0) << ", cur);\n";
                    }
                    else if (nd.kind == kUnary && nd.ns == ns_sqrt)
                    {
                        s << indent << "Sqrt(" << dst << ", " << operand(nd, 0) << ", cur);\n";
                    }
                    else if (nd.kind == kUnary && nd.ns == ns_relu)
                    {
                        s << indent << "Relu(" << dst << ", " << operand(nd, 0) << ", cur);\n";
                    }
                    else if (nd.kind == kUnary && nd.ns == ns_sigmoid)
                    {
                        string src0 = operand(nd, 0);
                        s << indent << "Muls(" << dst << ", " << src0 << ", -1.0f, cur);\n"
                          << indent << "Maxs(" << dst << ", " << dst << ", -88.0f, cur);\n"
                          << indent << "Mins(" << dst << ", " << dst << ", 88.0f, cur);\n"
                          << indent << "Exp(" << dst << ", " << dst << ", cur);\n"
                          << indent << "Adds(" << dst << ", " << dst << ", 1.0f, cur);\n"
                          << indent << "Div(" << dst << ", one_v, " << dst << ", cur);\n";
                    }
                    else if (nd.kind == kUnary && nd.ns == ns_tanh)
                    {
                        string src0 = operand(nd, 0);
                        s << indent << "Muls(" << dst << ", " << src0 << ", -2.0f, cur);\n"
                          << indent << "Maxs(" << dst << ", " << dst << ", -88.0f, cur);\n"
                          << indent << "Mins(" << dst << ", " << dst << ", 88.0f, cur);\n"
                          << indent << "Exp(" << dst << ", " << dst << ", cur);\n"
                          << indent << "Adds(" << dst << ", " << dst << ", 1.0f, cur);\n"
                          << indent << "Div(" << dst << ", one_v, " << dst << ", cur);\n"
                          << indent << "Muls(" << dst << ", " << dst << ", 2.0f, cur);\n"
                          << indent << "Adds(" << dst << ", " << dst << ", -1.0f, cur);\n";
                    }
                    else if (is_const_like[i])
                    {
                        s << indent << "Duplicate(" << dst << ", (float)("
                          << format_ascendc_float(const_val_of[i]) << "), cur);\n";
                    }
                    else
                    {
                        // Copy / same-space cast.
                        s << indent << "Muls(" << dst << ", " << operand(nd, 0) << ", 1.0f, cur);\n";
                    }
                    if (node_round[i]) emit_round(dst, indent);
                }
            };

            auto emit_bool_mask_convert = [&](int i, const string &src_u8, const char *indent)
            {
                s << indent << "uint32_t cur128_" << i << " = (cur + 127u) & ~127u;\n"
                  << indent << "LocalTensor<half> bh_t" << i << " = bh" << i << ".Get<half>();\n"
                  << indent << "LocalTensor<float> bf_t" << i << " = bx" << i << ".Get<float>();\n"
                  << indent << "LocalTensor<uint8_t> mi_msk" << i << " = bm_in" << i << ".Get<uint8_t>();\n"
                  << indent << "Cast(bh_t" << i << ", " << src_u8 << ", RoundMode::CAST_NONE, cur128_" << i << ");\n"
                  << indent << "Cast(bf_t" << i << ", bh_t" << i << ", RoundMode::CAST_NONE, cur128_" << i << ");\n"
                  << indent << "CompareScalar(mi_msk" << i << ", bf_t" << i << ", 0.0f, CMPMODE::NE, cur128_" << i << ");\n"
                  << indent << "PipeBarrier<PIPE_V>();\n";
            };

            auto emit_buffers = [&](bool red_mode)
            {
                s << "    TPipe pipe;\n";
                for (int i = 0; i < n_in; i++)
                    if (is_streamed(i)) {
                        if (shared_streamed_in)
                            s << "    TBuf<QuePosition::VECCALC> bqi" << i << ";\n";
                        else
                            s << "    TQue<QuePosition::VECIN, 2> qi" << i << ";\n";
                    }
                for (int i = 0; i < n_out; i++) {
                    if (shared_streamed_out)
                        s << "    TBuf<QuePosition::VECCALC> bqo" << i << ";\n";
                    else
                        s << "    TQue<QuePosition::VECOUT, 2> qo" << i << ";\n";
                }
                for (int i = 0; i < n_in; i++)
                    if (!is_streamed(i)) s << "    TBuf<QuePosition::VECCALC> bp" << i << ";\n";
                for (int i = 0; i < n_in; i++)
                    if (imode(i) == kInScalar || imode(i) == kInRowBcast)
                        s << "    TBuf<QuePosition::VECCALC> bs" << i << ";\n";
                for (int i = 0; i < n_temp; i++)
                    s << "    TBuf<QuePosition::VECCALC> bt" << i << ";\n";
                for (int i = 0; i < n_mask; i++)
                    s << "    TBuf<QuePosition::VECCALC> bm" << i << ";\n";
                for (int i = 0; i < n_in; i++)
                {
                    if (idtype[i] == ns_bool)
                    {
                        s << "    TBuf<QuePosition::VECCALC> bh" << i << ";\n";
                        s << "    TBuf<QuePosition::VECCALC> bx" << i << ";\n";
                        s << "    TBuf<QuePosition::VECCALC> bm_in" << i << ";\n";
                    }
                    else if (widen && dtype_size(idtype[i]) < 4)
                    {
                        s << "    TBuf<QuePosition::VECCALC> bx" << i << ";\n";
                    }
                }
                for (int i = 0; i < n_out; i++)
                {
                    if (red_mode && is_red_out(i))
                    {
                        s << "    TBuf<QuePosition::VECCALC> by" << i << ";\n";
                        continue;
                    }
                    if (dtype_size(odtype[i]) < 4) s << "    TBuf<QuePosition::VECCALC> by" << i << ";\n";
                }
                if (any_round) s << "    TBuf<QuePosition::VECCALC> bsc;\n";
                if (need_one) s << "    TBuf<QuePosition::VECCALC> bone;\n";
                if (red_mode)
                {
                    for (int ri = 0; ri < n_red; ri++)
                        s << "    TBuf<QuePosition::VECCALC> bacc" << ri << ";\n";
                    s << "    TBuf<QuePosition::VECCALC> bwork;\n"
                      << "    TBuf<QuePosition::VECCALC> bred;\n";
                }

                // InitBuffer calls (kept in explicit integer/JT_TILE product form).
                for (int i = 0; i < n_in; i++)
                    if (is_streamed(i)) {
                        if (shared_streamed_in)
                            s << "    pipe.InitBuffer(bqi" << i << ", JT_TILE * " << dtype_size(idtype[i]) << ");\n";
                        else
                            s << "    pipe.InitBuffer(qi" << i << ", 2, JT_TILE * " << dtype_size(idtype[i]) << ");\n";
                    }
                for (int i = 0; i < n_out; i++)
                {
                    if (red_mode && is_red_out(i)) {
                        if (shared_streamed_out)
                            s << "    pipe.InitBuffer(bqo" << i << ", " << kReduceOutChunk << " * " << dtype_size(odtype[i]) << ");\n";
                        else
                            s << "    pipe.InitBuffer(qo" << i << ", 2, " << kReduceOutChunk << " * " << dtype_size(odtype[i]) << ");\n";
                    } else if (shared_streamed_out) {
                        s << "    pipe.InitBuffer(bqo" << i << ", JT_TILE * " << dtype_size(odtype[i]) << ");\n";
                    } else {
                        s << "    pipe.InitBuffer(qo" << i << ", 2, JT_TILE * " << dtype_size(odtype[i]) << ");\n";
                    }
                }
                for (int i = 0; i < n_in; i++)
                    if (!is_streamed(i))
                        s << "    pipe.InitBuffer(bp" << i << ", JT_TILE * " << dtype_size(idtype[i]) << ");\n";
                for (int i = 0; i < n_in; i++)
                    if (imode(i) == kInScalar || imode(i) == kInRowBcast)
                        s << "    pipe.InitBuffer(bs" << i << ", 32);\n";
                for (int i = 0; i < n_temp; i++)
                    s << "    pipe.InitBuffer(bt" << i << ", JT_TILE * 4);\n";
                for (int i = 0; i < n_mask; i++)
                    s << "    pipe.InitBuffer(bm" << i << ", JT_TILE * 1);\n";
                for (int i = 0; i < n_in; i++)
                {
                    if (idtype[i] == ns_bool)
                    {
                        s << "    pipe.InitBuffer(bh" << i << ", JT_TILE * 2);\n";
                        s << "    pipe.InitBuffer(bx" << i << ", JT_TILE * 4);\n";
                        s << "    pipe.InitBuffer(bm_in" << i << ", JT_TILE * 1);\n";
                    }
                    else if (widen && dtype_size(idtype[i]) < 4)
                    {
                        s << "    pipe.InitBuffer(bx" << i << ", JT_TILE * 4);\n";
                    }
                }
                for (int i = 0; i < n_out; i++)
                {
                    if (red_mode && is_red_out(i))
                        s << "    pipe.InitBuffer(by" << i << ", " << kReduceOutChunk << " * 4);\n";
                    else if (dtype_size(odtype[i]) < 4)
                        s << "    pipe.InitBuffer(by" << i << ", JT_TILE * 4);\n";
                }
                if (any_round) s << "    pipe.InitBuffer(bsc, JT_TILE * 2);\n";
                if (need_one) s << "    pipe.InitBuffer(bone, JT_TILE * 4);\n";
                if (red_mode)
                {
                    for (int ri = 0; ri < n_red; ri++)
                        s << "    pipe.InitBuffer(bacc" << ri << ", JT_TILE * 4);\n";
                    s << "    pipe.InitBuffer(bwork, JT_TILE * 1);\n"
                      << "    pipe.InitBuffer(bred, " << (n_red * 32) << ");\n";
                }
            };

            if (!has_reduce)
            {
                s << "extern \"C\" __global__ __aicore__ void jt_asc_kernel(\n    ";
                for (int i = 0; i < n_in; i++) s << "GM_ADDR gi" << i << ", ";
                for (int i = 0; i < n_out; i++) s << "GM_ADDR go" << i << ", ";
                s << "uint32_t n)\n{\n"
                  << "    uint32_t blocks = GetBlockNum();\n"
                  << "    uint32_t bid = GetBlockIdx();\n"
                  << "    uint32_t chunk = ((n + blocks - 1) / blocks + JT_ALIGN - 1) / JT_ALIGN * JT_ALIGN;\n"
                  << "    uint32_t start = bid * chunk;\n"
                  << "    if (start >= n) return;\n"
                  << "    uint32_t len = (n - start) < chunk ? (n - start) : chunk;\n\n";
                emit_buffers(false);
                s << "\n";
                for (int i = 0; i < n_in; i++)
                {
                    s << "    GlobalTensor<" << ctype_of(idtype[i]) << "> mi" << i << ";\n";
                    if (period[i])
                        s << "    mi" << i << ".SetGlobalBuffer((__gm__ " << ctype_of(idtype[i])
                          << "*)gi" << i << ", " << period[i] << ");\n";
                    else
                        s << "    mi" << i << ".SetGlobalBuffer((__gm__ " << ctype_of(idtype[i])
                          << "*)gi" << i << " + start, len);\n";
                }
                for (int i = 0; i < n_out; i++)
                    s << "    GlobalTensor<" << ctype_of(odtype[i]) << "> mo" << i << ";\n"
                      << "    mo" << i << ".SetGlobalBuffer((__gm__ " << ctype_of(odtype[i])
                      << "*)go" << i << " + start, len);\n";

                bool any_bcast = false;
                for (int i = 0; i < n_in; i++) if (!is_streamed(i)) any_bcast = true;
                if (any_bcast) s << "\n";
                for (int i = 0; i < n_in; i++)
                {
                    if (is_streamed(i)) continue;
                    const char *CT = ctype_of(idtype[i]);
                    if (period[i] == 1)
                    {
                        s << "    LocalTensor<" << CT << "> p" << i << " = bp" << i << ".Get<" << CT << ">();\n"
                          << "    {\n"
                          << "        LocalTensor<" << CT << "> sv = bs" << i << ".Get<" << CT << ">();\n"
                          << "        DataCopyExtParams sep{1, (uint32_t)" << dtype_size(idtype[i]) << ", 0, 0, 0};\n"
                          << "        DataCopyPadExtParams<" << CT << "> spp{false, 0, 0, 0};\n"
                          << "        DataCopyPad(sv, mi" << i << ", sep, spp);\n"
                          << "        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));\n"
                          << "        SetFlag<HardEvent::MTE2_S>(ev);\n"
                          << "        WaitFlag<HardEvent::MTE2_S>(ev);\n"
                          << "        Duplicate(p" << i << ", sv.GetValue(0), JT_TILE);\n"
                          << "    }\n";
                    }
                    else
                    {
                        s << "    LocalTensor<" << CT << "> p" << i << " = bp" << i << ".Get<" << CT << ">();\n"
                          << "    for (int32_t r = 0; r < JT_TILE / " << period[i] << "; r++)\n"
                          << "        DataCopy(p" << i << "[r * " << period[i] << "], mi" << i
                          << ", " << period[i] << ");\n"
                          << "    {\n"
                          << "        event_t evb" << i << " = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));\n"
                          << "        SetFlag<HardEvent::MTE2_V>(evb" << i << ");\n"
                          << "        WaitFlag<HardEvent::MTE2_V>(evb" << i << ");\n"
                          << "    }\n";
                    }
                    if (idtype[i] == ns_bool)
                    {
                        s << "    {\n        uint32_t cur = JT_TILE;\n";
                        emit_bool_mask_convert(i, "p" + S(i), "        ");
                        s << "    }\n"
                          << "    LocalTensor<uint8_t> mi_msk" << i << " = bm_in" << i << ".Get<uint8_t>();\n";
                    }
                    else if (widen && dtype_size(idtype[i]) < 4)
                        s << "    LocalTensor<float> pf" << i << " = bx" << i << ".Get<float>();\n"
                          << "    Cast(pf" << i << ", p" << i << ", RoundMode::CAST_NONE, JT_TILE);\n";
                    else if (widen)
                        s << "    LocalTensor<float> pf" << i << " = p" << i << ";\n";
                }

                if (need_one)
                    s << "    LocalTensor<float> one_v = bone.Get<float>();\n"
                      << "    Duplicate(one_v, 1.0f, JT_TILE);\n";
                if (shared_streamed_in)
                    s << "    TEventID ev_mte2_v_id = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();\n"
                      << "    TEventID ev_v_mte2_id = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();\n"
                      << "    event_t ev_mte2_v = static_cast<event_t>(ev_mte2_v_id);\n"
                      << "    event_t ev_v_mte2 = static_cast<event_t>(ev_v_mte2_id);\n"
                      << "    bool v_mte2_pending = false;\n";
                if (shared_streamed_out)
                    s << "    TEventID ev_mte3_v_id = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();\n"
                      << "    TEventID ev_v_mte3_id = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();\n"
                      << "    event_t ev_mte3_v = static_cast<event_t>(ev_mte3_v_id);\n"
                      << "    event_t ev_v_mte3 = static_cast<event_t>(ev_v_mte3_id);\n"
                      << "    bool mte3_v_pending = false;\n";
                s << "\n    for (uint32_t off = 0; off < len; off += JT_TILE) {\n"
                  << "        uint32_t cur = (len - off) < (uint32_t)JT_TILE ? (len - off) : (uint32_t)JT_TILE;\n";
                if (shared_streamed_in)
                    s << "        if (v_mte2_pending) WaitFlag<HardEvent::V_MTE2>(ev_v_mte2);\n";
                if (shared_streamed_out)
                    s << "        if (mte3_v_pending) WaitFlag<HardEvent::MTE3_V>(ev_mte3_v);\n";
                for (int i = 0; i < n_in; i++)
                {
                    if (!is_streamed(i)) continue;
                    const char *CT = ctype_of(idtype[i]);
                    int d = dtype_size(idtype[i]);
                    int lane = vec_lane(idtype[i]);
                    if (shared_streamed_in)
                        s << "        LocalTensor<" << CT << "> xr" << i << " = bqi" << i << ".Get<" << CT << ">();\n";
                    else
                        s << "        LocalTensor<" << CT << "> xr" << i << " = qi" << i << ".AllocTensor<" << CT << ">();\n";
                    if (imode(i) == kInDense)
                    {
                        s << "        if (cur % " << lane << " == 0) DataCopy(xr" << i << ", mi" << i << "[off], cur);\n"
                          << "        else {\n"
                          << "            DataCopyExtParams ep{1, cur * " << d << ", 0, 0, 0};\n"
                          << "            DataCopyPadExtParams<" << CT << "> pp{false, 0, 0, 0};\n"
                          << "            DataCopyPad(xr" << i << ", mi" << i << "[off], ep, pp);\n"
                          << "        }\n";
                    }
                    else
                    {
                        s << "        {\n"
                          << "            uint32_t p_off = (start + off) % " << period[i] << "u;\n"
                          << "            uint32_t copied = 0;\n"
                          << "            while (copied < cur) {\n"
                          << "                uint32_t rem = cur - copied;\n"
                          << "                uint32_t seg = " << period[i] << "u - p_off;\n"
                          << "                uint32_t take = rem < seg ? rem : seg;\n"
                          << "                if (p_off % " << lane << " == 0 && copied % " << lane << " == 0 && take % " << lane << " == 0)\n"
                          << "                    DataCopy(xr" << i << "[copied], mi" << i << "[p_off], take);\n"
                          << "                else {\n"
                          << "                    DataCopyExtParams ep{1, take * " << d << ", 0, 0, 0};\n"
                          << "                    DataCopyPadExtParams<" << CT << "> pp{false, 0, 0, 0};\n"
                          << "                    DataCopyPad(xr" << i << "[copied], mi" << i << "[p_off], ep, pp);\n"
                          << "                }\n"
                          << "                copied += take;\n"
                          << "                p_off = 0;\n"
                          << "            }\n"
                          << "        }\n";
                    }
                    if (!shared_streamed_in)
                        s << "        qi" << i << ".EnQue(xr" << i << ");\n";
                }
                if (shared_streamed_in)
                    s << "        SetFlag<HardEvent::MTE2_V>(ev_mte2_v);\n"
                      << "        WaitFlag<HardEvent::MTE2_V>(ev_mte2_v);\n";
                for (int i = 0; i < n_in; i++)
                    if (is_streamed(i) && !shared_streamed_in)
                        s << "        xr" << i << " = qi" << i << ".DeQue<" << ctype_of(idtype[i]) << ">();\n";
                for (int i = 0; i < n_in; i++)
                {
                    if (!is_streamed(i)) continue;
                    if (idtype[i] == ns_bool)
                        emit_bool_mask_convert(i, "xr" + S(i), "        ");
                    else if (widen && dtype_size(idtype[i]) < 4)
                        s << "        LocalTensor<float> x" << i << " = bx" << i << ".Get<float>();\n"
                          << "        Cast(x" << i << ", xr" << i << ", RoundMode::CAST_NONE, cur);\n";
                    else
                        s << "        LocalTensor<float> x" << i << " = xr" << i << ";\n";
                }
                for (int i = 0; i < n_out; i++)
                {
                    const char *CT = ctype_of(odtype[i]);
                    if (shared_streamed_out)
                        s << "        LocalTensor<" << CT << "> yr" << i << " = bqo" << i << ".Get<" << CT << ">();\n";
                    else
                        s << "        LocalTensor<" << CT << "> yr" << i << " = qo" << i << ".AllocTensor<" << CT << ">();\n";
                    if (dtype_size(odtype[i]) < 4)
                        s << "        LocalTensor<float> y" << i << " = by" << i << ".Get<float>();\n";
                    else
                        s << "        LocalTensor<float> y" << i << " = yr" << i << ";\n";
                }
                for (int i = 0; i < n_temp; i++)
                    s << "        LocalTensor<float> t" << i << " = bt" << i << ".Get<float>();\n";
                for (int i = 0; i < n_mask; i++)
                    s << "        LocalTensor<uint8_t> m" << i << " = bm" << i << ".Get<uint8_t>();\n";
                if (any_round)
                    s << "        LocalTensor<" << WT << "> scr = bsc.Get<" << WT << ">();\n";

                emit_node_body("        ");

                if (shared_streamed_out)
                    s << "        SetFlag<HardEvent::V_MTE3>(ev_v_mte3);\n"
                      << "        WaitFlag<HardEvent::V_MTE3>(ev_v_mte3);\n";
                if (shared_streamed_in)
                    s << "        SetFlag<HardEvent::V_MTE2>(ev_v_mte2);\n"
                      << "        v_mte2_pending = true;\n";
                else
                    for (int i = 0; i < n_in; i++)
                        if (is_streamed(i)) s << "        qi" << i << ".FreeTensor(xr" << i << ");\n";
                for (int i = 0; i < n_out; i++)
                {
                    const char *CT = ctype_of(odtype[i]);
                    int lane = vec_lane(odtype[i]);
                    int d = dtype_size(odtype[i]);
                    if (d < 4)
                        s << "        Cast(yr" << i << ", y" << i << ", RoundMode::CAST_RINT, cur);\n";
                    if (!shared_streamed_out)
                        s << "        qo" << i << ".EnQue(yr" << i << ");\n"
                          << "        yr" << i << " = qo" << i << ".DeQue<" << CT << ">();\n";
                    s << "        if (cur % " << lane << " == 0) DataCopy(mo" << i << "[off], yr" << i << ", cur);\n"
                      << "        else {\n"
                      << "            DataCopyExtParams ep{1, cur * " << d << ", 0, 0, 0};\n"
                      << "            DataCopyPad(mo" << i << "[off], yr" << i << ", ep);\n"
                      << "        }\n"
                      << (shared_streamed_out ? "" : "        qo" + S(i) + ".FreeTensor(yr" + S(i) + ");\n");
                }
                if (shared_streamed_out)
                    s << "        SetFlag<HardEvent::MTE3_V>(ev_mte3_v);\n"
                      << "        mte3_v_pending = true;\n";
                s << "    }\n";
                if (shared_streamed_in)
                    s << "    if (v_mte2_pending) WaitFlag<HardEvent::V_MTE2>(ev_v_mte2);\n"
                      << "    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(ev_mte2_v_id);\n"
                      << "    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(ev_v_mte2_id);\n";
                if (shared_streamed_out)
                    s << "    if (mte3_v_pending) WaitFlag<HardEvent::MTE3_V>(ev_mte3_v);\n"
                      << "    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(ev_mte3_v_id);\n"
                      << "    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(ev_v_mte3_id);\n";
                s << "}\n\n";

                s << "extern \"C\" void jt_asc_launch(void** p, uint32_t n, uint32_t bd, void* stream)\n{\n"
                  << "    jt_asc_kernel<<<bd, nullptr, (aclrtStream)stream>>>(\n        ";
                for (int i = 0; i < n_in + n_out; i++) s << "(GM_ADDR)p[" << i << "], ";
                s << "n);\n}\n";
                return s.str();
            }

            // ---- Trailing-axis fused elementwise + reduction kernel (1..kMaxReduces) ----
            if (n_red <= 0) return string();
            auto red_fn_of = [](NanoString rns) -> const char * {
                return (rns == ns_maximum) ? "ReduceMax"
                    : (rns == ns_minimum) ? "ReduceMin" : "ReduceSum";
            };
            auto comb_vec_of = [](NanoString rns) -> const char * {
                return (rns == ns_maximum) ? "Max"
                    : (rns == ns_minimum) ? "Min" : "Add";
            };

            s << "extern \"C\" __global__ __aicore__ void jt_asc_red_kernel(\n    ";
            for (int i = 0; i < n_in; i++) s << "GM_ADDR gi" << i << ", ";
            for (int i = 0; i < n_out; i++) s << "GM_ADDR go" << i << ", ";
            s << "uint32_t rows, uint32_t width)\n{\n"
              << "    uint32_t blocks = GetBlockNum();\n"
              << "    uint32_t bid = GetBlockIdx();\n"
              << "    uint32_t rows_per_blk = (rows + blocks - 1) / blocks;\n"
              << "    uint32_t r_start = bid * rows_per_blk;\n"
              << "    if (r_start >= rows) return;\n"
              << "    uint32_t r_end = r_start + rows_per_blk;\n"
              << "    if (r_end > rows) r_end = rows;\n"
              << "    uint64_t width64 = (uint64_t)width;\n\n";
            emit_buffers(true);
            s << "\n";

            for (int i = 0; i < n_in; i++)
            {
                int m = imode(i);
                const char *CT = ctype_of(idtype[i]);
                s << "    GlobalTensor<" << CT << "> mi" << i << ";\n";
                if (m == kInDense)
                    s << "    mi" << i << ".SetGlobalBuffer((__gm__ " << CT << "*)gi" << i
                      << ", (uint64_t)rows * width64);\n";
                else if (m == kInRowBcast)
                    s << "    mi" << i << ".SetGlobalBuffer((__gm__ " << CT << "*)gi" << i
                      << ", (uint64_t)rows);\n";
                else
                    s << "    mi" << i << ".SetGlobalBuffer((__gm__ " << CT << "*)gi" << i
                      << ", " << period[i] << ");\n";
            }
            for (int i = 0; i < n_out; i++)
            {
                const char *CT = ctype_of(odtype[i]);
                s << "    GlobalTensor<" << CT << "> mo" << i << ";\n";
                if (is_red_out(i))
                    s << "    mo" << i << ".SetGlobalBuffer((__gm__ " << CT << "*)go" << i
                      << ", (uint64_t)rows);\n";
                else
                    s << "    mo" << i << ".SetGlobalBuffer((__gm__ " << CT << "*)go" << i
                      << ", (uint64_t)rows * width64);\n";
            }

            // Preload scalar and trailing-broadcast operands once per core.
            for (int i = 0; i < n_in; i++)
            {
                int m = imode(i);
                if (m != kInScalar && m != kInTrailingBcast) continue;
                const char *CT = ctype_of(idtype[i]);
                if (m == kInScalar)
                {
                    s << "    LocalTensor<" << CT << "> p" << i << " = bp" << i << ".Get<" << CT << ">();\n"
                      << "    {\n"
                      << "        LocalTensor<" << CT << "> sv = bs" << i << ".Get<" << CT << ">();\n"
                      << "        DataCopyExtParams sep{1, (uint32_t)" << dtype_size(idtype[i]) << ", 0, 0, 0};\n"
                      << "        DataCopyPadExtParams<" << CT << "> spp{false, 0, 0, 0};\n"
                      << "        DataCopyPad(sv, mi" << i << ", sep, spp);\n"
                      << "        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));\n"
                      << "        SetFlag<HardEvent::MTE2_S>(ev);\n"
                      << "        WaitFlag<HardEvent::MTE2_S>(ev);\n"
                      << "        Duplicate(p" << i << ", sv.GetValue(0), JT_TILE);\n"
                      << "    }\n";
                }
                else
                {
                    s << "    LocalTensor<" << CT << "> p" << i << " = bp" << i << ".Get<" << CT << ">();\n"
                      << "    for (int32_t rep = 0; rep < JT_TILE / " << period[i] << "; rep++)\n"
                      << "        DataCopy(p" << i << "[rep * " << period[i] << "], mi" << i
                      << ", " << period[i] << ");\n"
                      << "    {\n"
                      << "        event_t evb = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));\n"
                      << "        SetFlag<HardEvent::MTE2_V>(evb);\n"
                      << "        WaitFlag<HardEvent::MTE2_V>(evb);\n"
                      << "    }\n";
                }
                if (idtype[i] == ns_bool)
                {
                    s << "    {\n        uint32_t cur = JT_TILE;\n";
                    emit_bool_mask_convert(i, "p" + S(i), "        ");
                    s << "    }\n"
                      << "    LocalTensor<uint8_t> mi_msk" << i << " = bm_in" << i << ".Get<uint8_t>();\n";
                }
                else if (widen && dtype_size(idtype[i]) < 4)
                    s << "    LocalTensor<float> pf" << i << " = bx" << i << ".Get<float>();\n"
                      << "    Cast(pf" << i << ", p" << i << ", RoundMode::CAST_NONE, JT_TILE);\n";
                else if (widen)
                    s << "    LocalTensor<float> pf" << i << " = p" << i << ";\n";
            }

            s << "\n";
            for (int ri = 0; ri < n_red; ri++)
                s << "    LocalTensor<float> acc_v" << ri << " = bacc" << ri << ".Get<float>();\n"
                  << "    LocalTensor<float> out_f" << ri << " = by" << red_outs[ri] << ".Get<float>();\n";
            s << "    LocalTensor<float> work_v = bwork.Get<float>();\n"
              << "    LocalTensor<float> red_v = bred.Get<float>();\n";
            for (int i = 0; i < n_temp; i++)
                s << "    LocalTensor<float> t" << i << " = bt" << i << ".Get<float>();\n";
            for (int i = 0; i < n_mask; i++)
                s << "    LocalTensor<uint8_t> m" << i << " = bm" << i << ".Get<uint8_t>();\n";
            if (any_round)
                s << "    LocalTensor<" << WT << "> scr = bsc.Get<" << WT << ">();\n";
            if (need_one)
                s << "    LocalTensor<float> one_v = bone.Get<float>();\n"
                  << "    Duplicate(one_v, 1.0f, JT_TILE);\n";
            for (int i = 0; i < n_in; i++)
            {
                if (imode(i) != kInRowBcast) continue;
                const char *CT = ctype_of(idtype[i]);
                s << "    LocalTensor<" << CT << "> p" << i << " = bp" << i << ".Get<" << CT << ">();\n";
                if (widen && dtype_size(idtype[i]) < 4)
                    s << "    LocalTensor<float> pf" << i << " = bx" << i << ".Get<float>();\n";
                else if (widen)
                    s << "    LocalTensor<float> pf" << i << " = p" << i << ";\n";
            }

            if (shared_streamed_in)
                s << "    TEventID ev_mte2_v_id = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();\n"
                  << "    TEventID ev_v_mte2_id = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();\n"
                  << "    event_t ev_mte2_v = static_cast<event_t>(ev_mte2_v_id);\n"
                  << "    event_t ev_v_mte2 = static_cast<event_t>(ev_v_mte2_id);\n"
                  << "    bool v_mte2_pending = false;\n";
            if (shared_streamed_out)
                s << "    TEventID ev_mte3_v_id = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();\n"
                  << "    TEventID ev_v_mte3_id = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();\n"
                  << "    event_t ev_mte3_v = static_cast<event_t>(ev_mte3_v_id);\n"
                  << "    event_t ev_v_mte3 = static_cast<event_t>(ev_v_mte3_id);\n"
                  << "    bool mte3_v_pending = false;\n";
            s << "\n    for (uint32_t rb = r_start; rb < r_end; rb += " << kReduceOutChunk << ") {\n"
              << "        uint32_t bcnt = (r_end - rb) < (uint32_t)" << kReduceOutChunk
              << " ? (r_end - rb) : (uint32_t)" << kReduceOutChunk << ";\n"
              << "        for (uint32_t bi = 0; bi < bcnt; bi++) {\n"
              << "            uint32_t r = rb + bi;\n"
              << "            uint64_t row_base = (uint64_t)r * width64;\n";

            // Per-row scalar load for row-broadcast inputs [M, 1].
            for (int i = 0; i < n_in; i++)
            {
                if (imode(i) != kInRowBcast) continue;
                const char *CT = ctype_of(idtype[i]);
                s << "            {\n"
                  << "                LocalTensor<" << CT << "> sv = bs" << i << ".Get<" << CT << ">();\n"
                  << "                DataCopyExtParams sep{1, (uint32_t)" << dtype_size(idtype[i]) << ", 0, 0, 0};\n"
                  << "                DataCopyPadExtParams<" << CT << "> spp{false, 0, 0, 0};\n"
                  << "                DataCopyPad(sv, mi" << i << "[r], sep, spp);\n"
                  << "                event_t evm = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));\n"
                  << "                SetFlag<HardEvent::MTE2_S>(evm);\n"
                  << "                WaitFlag<HardEvent::MTE2_S>(evm);\n"
                  << "                " << CT << " rval = sv.GetValue(0);\n"
                  << "                event_t evs = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));\n"
                  << "                SetFlag<HardEvent::S_MTE2>(evs);\n"
                  << "                WaitFlag<HardEvent::S_MTE2>(evs);\n"
                  << "                Duplicate(p" << i << ", rval, JT_TILE);\n";
                if (widen && dtype_size(idtype[i]) < 4)
                    s << "                Cast(pf" << i << ", p" << i << ", RoundMode::CAST_NONE, JT_TILE);\n";
                s << "            }\n";
            }

            for (int ri = 0; ri < n_red; ri++)
                s << "            bool has_full" << ri << " = false;\n"
                  << "            bool has_tail" << ri << " = false;\n"
                  << "            float tail_val" << ri << " = 0.0f;\n";
            s << "            for (uint32_t off = 0; off < width; off += JT_TILE) {\n"
              << "                uint32_t cur = (width - off) < (uint32_t)JT_TILE ? (width - off) : (uint32_t)JT_TILE;\n";
            if (shared_streamed_in)
                s << "                if (v_mte2_pending) WaitFlag<HardEvent::V_MTE2>(ev_v_mte2);\n";
            if (shared_streamed_out)
                s << "                if (mte3_v_pending) WaitFlag<HardEvent::MTE3_V>(ev_mte3_v);\n";

            for (int i = 0; i < n_in; i++)
            {
                if (!is_streamed(i)) continue;
                const char *CT = ctype_of(idtype[i]);
                int d = dtype_size(idtype[i]);
                int lane = vec_lane(idtype[i]);
                if (shared_streamed_in)
                    s << "                LocalTensor<" << CT << "> xr" << i << " = bqi" << i << ".Get<" << CT << ">();\n";
                else
                    s << "                LocalTensor<" << CT << "> xr" << i << " = qi" << i << ".AllocTensor<" << CT << ">();\n";
                if (imode(i) == kInDense)
                {
                    s << "                if ((row_base + off) % " << lane << " == 0 && cur % " << lane << " == 0)\n"
                      << "                    DataCopy(xr" << i << ", mi" << i << "[row_base + off], cur);\n"
                      << "                else {\n"
                      << "                    DataCopyExtParams ep{1, cur * " << d << ", 0, 0, 0};\n"
                      << "                    DataCopyPadExtParams<" << CT << "> pp{false, 0, 0, 0};\n"
                      << "                    DataCopyPad(xr" << i << ", mi" << i << "[row_base + off], ep, pp);\n"
                      << "                }\n";
                }
                else
                {
                    s << "                {\n"
                      << "                    uint32_t p_off = off % " << period[i] << "u;\n"
                      << "                    uint32_t copied = 0;\n"
                      << "                    while (copied < cur) {\n"
                      << "                        uint32_t rem = cur - copied;\n"
                      << "                        uint32_t seg = " << period[i] << "u - p_off;\n"
                      << "                        uint32_t take = rem < seg ? rem : seg;\n"
                      << "                        if (p_off % " << lane << " == 0 && copied % " << lane << " == 0 && take % " << lane << " == 0)\n"
                      << "                            DataCopy(xr" << i << "[copied], mi" << i << "[p_off], take);\n"
                      << "                        else {\n"
                      << "                            DataCopyExtParams ep{1, take * " << d << ", 0, 0, 0};\n"
                      << "                            DataCopyPadExtParams<" << CT << "> pp{false, 0, 0, 0};\n"
                      << "                            DataCopyPad(xr" << i << "[copied], mi" << i << "[p_off], ep, pp);\n"
                      << "                        }\n"
                      << "                        copied += take;\n"
                      << "                        p_off = 0;\n"
                      << "                    }\n"
                      << "                }\n";
                }
                if (!shared_streamed_in)
                    s << "                qi" << i << ".EnQue(xr" << i << ");\n";
            }
            if (shared_streamed_in)
                s << "                SetFlag<HardEvent::MTE2_V>(ev_mte2_v);\n"
                  << "                WaitFlag<HardEvent::MTE2_V>(ev_mte2_v);\n";
            for (int i = 0; i < n_in; i++)
                if (is_streamed(i) && !shared_streamed_in)
                    s << "                xr" << i << " = qi" << i << ".DeQue<" << ctype_of(idtype[i]) << ">();\n";
            for (int i = 0; i < n_in; i++)
            {
                if (!is_streamed(i)) continue;
                if (idtype[i] == ns_bool)
                    emit_bool_mask_convert(i, "xr" + S(i), "                ");
                else if (widen && dtype_size(idtype[i]) < 4)
                    s << "                LocalTensor<float> x" << i << " = bx" << i << ".Get<float>();\n"
                      << "                Cast(x" << i << ", xr" << i << ", RoundMode::CAST_NONE, cur);\n";
                else
                    s << "                LocalTensor<float> x" << i << " = xr" << i << ";\n";
            }
            for (int i = 0; i < n_out; i++)
            {
                if (is_red_out(i)) continue;
                const char *CT = ctype_of(odtype[i]);
                if (shared_streamed_out)
                    s << "                LocalTensor<" << CT << "> yr" << i << " = bqo" << i << ".Get<" << CT << ">();\n";
                else
                    s << "                LocalTensor<" << CT << "> yr" << i << " = qo" << i << ".AllocTensor<" << CT << ">();\n";
                if (dtype_size(odtype[i]) < 4)
                    s << "                LocalTensor<float> y" << i << " = by" << i << ".Get<float>();\n";
                else
                    s << "                LocalTensor<float> y" << i << " = yr" << i << ";\n";
            }

            emit_node_body("                ");

            if (shared_streamed_out)
                s << "                SetFlag<HardEvent::V_MTE3>(ev_v_mte3);\n"
                  << "                WaitFlag<HardEvent::V_MTE3>(ev_v_mte3);\n";

            // Deduplicate identical-source ReduceSum/ReduceMax/ReduceMin reductions
            // (e.g. sibling sum(x) and mean(x) share one ReduceSum pass).
            vector<string> red_srcs(n_red);
            vector<int> red_alias(n_red, -1);
            for (int ri = 0; ri < n_red; ri++)
            {
                red_srcs[ri] = operand(nodes[red_nodes[ri]], 0);
                auto same_red_kind = [](NanoString a, NanoString b) {
                    if (a == b) return true;
                    return (a == ns_add || a == ns_mean) && (b == ns_add || b == ns_mean);
                };
                for (int rj = 0; rj < ri; rj++)
                {
                    if (red_alias[rj] < 0 && red_srcs[rj] == red_srcs[ri]
                        && same_red_kind(red_nss[rj], red_nss[ri]))
                    {
                        red_alias[ri] = rj;
                        break;
                    }
                }
            }

            // Accumulate tile into all unique row reductions with ONE batched V_S/S_V sync.
            s << "                if (width <= (uint32_t)JT_TILE || cur != (uint32_t)JT_TILE) {\n";
            bool emitted_any = false;
            for (int ri = 0; ri < n_red; ri++)
            {
                if (red_alias[ri] >= 0) continue;
                if (emitted_any) s << "                    PipeBarrier<PIPE_V>();\n";
                s << "                    " << red_fn_of(red_nss[ri])
                  << "(red_v[" << (ri * 8) << "], " << red_srcs[ri] << ", work_v, (int32_t)cur);\n";
                emitted_any = true;
            }
            s << "                    event_t evr = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));\n"
              << "                    SetFlag<HardEvent::V_S>(evr);\n"
              << "                    WaitFlag<HardEvent::V_S>(evr);\n";
            for (int ri = 0; ri < n_red; ri++)
            {
                if (red_alias[ri] >= 0) continue;
                s << "                    tail_val" << ri << " = red_v.GetValue(" << (ri * 8) << ");\n"
                  << "                    has_tail" << ri << " = true;\n";
            }
            s << "                    event_t evr2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));\n"
              << "                    SetFlag<HardEvent::S_V>(evr2);\n"
              << "                    WaitFlag<HardEvent::S_V>(evr2);\n"
              << "                } else {\n";
            for (int ri = 0; ri < n_red; ri++)
            {
                if (red_alias[ri] >= 0) continue;
                s << "                    if (!has_full" << ri << ") {\n"
                  << "                        Muls(acc_v" << ri << ", " << red_srcs[ri] << ", 1.0f, JT_TILE);\n"
                  << "                        has_full" << ri << " = true;\n"
                  << "                    } else {\n"
                  << "                        " << comb_vec_of(red_nss[ri]) << "(acc_v" << ri
                  << ", acc_v" << ri << ", " << red_srcs[ri] << ", JT_TILE);\n"
                  << "                    }\n";
            }
            s << "                }\n";

            if (shared_streamed_in)
                s << "                SetFlag<HardEvent::V_MTE2>(ev_v_mte2);\n"
                  << "                v_mte2_pending = true;\n";
            else
                for (int i = 0; i < n_in; i++)
                    if (is_streamed(i)) s << "                qi" << i << ".FreeTensor(xr" << i << ");\n";
            for (int i = 0; i < n_out; i++)
            {
                if (is_red_out(i)) continue;
                const char *CT = ctype_of(odtype[i]);
                int lane = vec_lane(odtype[i]);
                int d = dtype_size(odtype[i]);
                if (d < 4)
                    s << "                Cast(yr" << i << ", y" << i << ", RoundMode::CAST_RINT, cur);\n";
                if (!shared_streamed_out)
                    s << "                qo" << i << ".EnQue(yr" << i << ");\n"
                      << "                yr" << i << " = qo" << i << ".DeQue<" << CT << ">();\n";
                s << "                if ((row_base + off) % " << lane << " == 0 && cur % " << lane << " == 0)\n"
                  << "                    DataCopy(mo" << i << "[row_base + off], yr" << i << ", cur);\n"
                  << "                else {\n"
                  << "                    DataCopyExtParams ep{1, cur * " << d << ", 0, 0, 0};\n"
                  << "                    DataCopyPad(mo" << i << "[row_base + off], yr" << i << ", ep);\n"
                  << "                }\n"
                  << (shared_streamed_out ? "" : "                qo" + S(i) + ".FreeTensor(yr" + S(i) + ");\n");
            }

            if (shared_streamed_out)
                s << "                SetFlag<HardEvent::MTE3_V>(ev_mte3_v);\n"
                  << "                mte3_v_pending = true;\n";

            s << "            }\n";
            // Finalize full-tile accumulators with ONE batched V_S/S_V sync.
            s << "            if (has_full0) {\n";
            bool emitted_fin = false;
            for (int ri = 0; ri < n_red; ri++)
            {
                if (red_alias[ri] >= 0) continue;
                if (emitted_fin) s << "                PipeBarrier<PIPE_V>();\n";
                s << "                " << red_fn_of(red_nss[ri])
                  << "(red_v[" << (ri * 8) << "], acc_v" << ri << ", work_v, JT_TILE);\n";
                emitted_fin = true;
            }
            s << "                event_t evf = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));\n"
              << "                SetFlag<HardEvent::V_S>(evf);\n"
              << "                WaitFlag<HardEvent::V_S>(evf);\n";
            for (int ri = 0; ri < n_red; ri++)
            {
                if (red_alias[ri] >= 0) continue;
                s << "                {\n"
                  << "                    float fval = red_v.GetValue(" << (ri * 8) << ");\n";
                if (red_nss[ri] == ns_maximum)
                    s << "                    tail_val" << ri << " = has_tail" << ri << " ? ((tail_val" << ri << " != tail_val" << ri << " || fval != fval) ? (tail_val" << ri << " + fval) : (tail_val" << ri << " > fval ? tail_val" << ri << " : fval)) : fval;\n";
                else if (red_nss[ri] == ns_minimum)
                    s << "                    tail_val" << ri << " = has_tail" << ri << " ? ((tail_val" << ri << " != tail_val" << ri << " || fval != fval) ? (tail_val" << ri << " + fval) : (tail_val" << ri << " < fval ? tail_val" << ri << " : fval)) : fval;\n";
                else
                    s << "                    tail_val" << ri << " = has_tail" << ri << " ? (fval + tail_val" << ri << ") : fval;\n";
                s << "                }\n";
            }
            s << "                event_t evf2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));\n"
              << "                SetFlag<HardEvent::S_V>(evf2);\n"
              << "                WaitFlag<HardEvent::S_V>(evf2);\n"
              << "            }\n";
            for (int ri = 0; ri < n_red; ri++)
            {
                int src_ri = (red_alias[ri] >= 0) ? red_alias[ri] : ri;
                if (red_nss[ri] == ns_mean)
                    s << "            out_f" << ri << ".SetValue(bi, tail_val" << src_ri << " / (float)(int32_t)width);\n";
                else
                    s << "            out_f" << ri << ".SetValue(bi, tail_val" << src_ri << ");\n";
            }
            s << "        }\n"
              << "        event_t evout = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));\n"
              << "        SetFlag<HardEvent::S_V>(evout);\n"
              << "        WaitFlag<HardEvent::S_V>(evout);\n";
            if (shared_streamed_out)
                s << "        WaitFlag<HardEvent::MTE3_V>(ev_mte3_v);\n";
            for (int ri = 0; ri < n_red; ri++)
            {
                const int ro = red_outs[ri];
                const char *red_out_ct = ctype_of(odtype[ro]);
                const int red_out_d = dtype_size(odtype[ro]);
                s << "        {\n";
                if (shared_streamed_out)
                    s << "            LocalTensor<" << red_out_ct << "> yr" << ro << " = bqo" << ro << ".Get<" << red_out_ct << ">();\n";
                else
                    s << "            LocalTensor<" << red_out_ct << "> yr" << ro << " = qo" << ro << ".AllocTensor<" << red_out_ct << ">();\n";
                if (red_out_d < 4)
                    s << "            Cast(yr" << ro << ", out_f" << ri << ", RoundMode::CAST_RINT, " << kReduceOutChunk << ");\n";
                else
                    s << "            Muls(yr" << ro << ", out_f" << ri << ", 1.0f, " << kReduceOutChunk << ");\n";
                if (!shared_streamed_out)
                    s << "            qo" << ro << ".EnQue(yr" << ro << ");\n"
                      << "            yr" << ro << " = qo" << ro << ".DeQue<" << red_out_ct << ">();\n";
                s << "            DataCopyExtParams ep{1, bcnt * " << red_out_d << ", 0, 0, 0};\n"
                  << "            DataCopyPad(mo" << ro << "[rb], yr" << ro << ", ep);\n"
                  << (shared_streamed_out ? "" : "            qo" + S(ro) + ".FreeTensor(yr" + S(ro) + ");\n")
                  << "        }\n";
            }
            if (shared_streamed_out)
                s << "        SetFlag<HardEvent::MTE3_V>(ev_mte3_v);\n";
            s << "        event_t evvs = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));\n"
              << "        SetFlag<HardEvent::V_S>(evvs);\n"
              << "        WaitFlag<HardEvent::V_S>(evvs);\n"
              << "    }\n";
            if (shared_streamed_in)
                s << "    if (v_mte2_pending) WaitFlag<HardEvent::V_MTE2>(ev_v_mte2);\n"
                  << "    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(ev_mte2_v_id);\n"
                  << "    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(ev_v_mte2_id);\n";
            if (shared_streamed_out)
                s << "    if (mte3_v_pending) WaitFlag<HardEvent::MTE3_V>(ev_mte3_v);\n"
                  << "    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(ev_mte3_v_id);\n"
                  << "    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(ev_v_mte3_id);\n";
            s << "}\n\n";

            s << "extern \"C\" void jt_asc_launch_red(void** p, uint32_t rows, uint32_t width, uint32_t bd, void* stream)\n{\n"
              << "    jt_asc_red_kernel<<<bd, nullptr, (aclrtStream)stream>>>(\n        ";
            for (int i = 0; i < n_in + n_out; i++) s << "(GM_ADDR)p[" << i << "], ";
            s << "rows, width);\n}\n";
            return s.str();
        }

        // ---- ccec toolchain ----------------------------------------------
        struct Toolchain
        {
            bool ready = false;
            bool probed = false;
            string ccec;
            string flags;
            string link;
        };

        bool dir_exists(const string &p)
        {
            return access(p.c_str(), X_OK) == 0;
        }

        string ascend_home()
        {
            const char *e = getenv("ASCEND_TOOLKIT_HOME");
            if (e && *e && dir_exists(e)) return e;
            e = getenv("ASCEND_HOME_PATH");
            if (e && *e && dir_exists(e)) return e;
            return string();
        }

        string host_cxx_includes()
        {
#if defined(__aarch64__) || defined(_M_ARM64)
            static const char *triples[] = {
                "aarch64-linux-gnu", "aarch64-redhat-linux", nullptr};
#else
            static const char *triples[] = {
                "x86_64-linux-gnu", "x86_64-redhat-linux", nullptr};
#endif
            auto parse_version = [](const char *s) -> std::vector<int> {
                std::vector<int> parts;
                const char *p = s;
                while (*p) {
                    if (*p < '0' || *p > '9') return {};
                    int v = 0;
                    while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
                    parts.push_back(v);
                    if (*p == '.') { ++p; if (!*p) return {}; }
                    else if (*p) return {};
                }
                return parts;
            };
            auto find_target_inc = [&](const string &best, const string &ver) -> string {
                for (int i = 0; triples[i]; i++)
                {
                    string t_deb = "/usr/include/" + string(triples[i]) + "/c++/" + ver;
                    if (access((t_deb + "/bits/c++config.h").c_str(), R_OK) == 0) return t_deb;
                    string t_rpm = best + "/" + string(triples[i]);
                    if (access((t_rpm + "/bits/c++config.h").c_str(), R_OK) == 0) return t_rpm;
                }
                return string();
            };
            const string root = "/usr/include/c++";
            string chosen;
            string chosen_target;
            std::vector<int> chosen_ver;
            bool chosen_has_target = false;
            DIR *dp = opendir(root.c_str());
            if (!dp) return string();
            while (struct dirent *ent = readdir(dp))
            {
                const char *n = ent->d_name;
                auto ver = parse_version(n);
                if (ver.empty()) continue;
                string full = root + "/" + n;
                if (access((full + "/cstdint").c_str(), R_OK) != 0) continue;
                string target = find_target_inc(full, n);
                bool has_target = !target.empty();
                if (chosen.empty()
                        || (has_target != chosen_has_target ? has_target : ver > chosen_ver))
                {
                    chosen = n;
                    chosen_target = target;
                    chosen_ver = std::move(ver);
                    chosen_has_target = has_target;
                }
            }
            closedir(dp);
            if (chosen.empty()) return string();
            string best = root + "/" + chosen;
            string out = " -I\"" + best + "\" -I\"" + best + "/backward\"";
            if (!chosen_target.empty()) out += " -I\"" + chosen_target + "\"";
            return out;
        }
        string ccec_arch(const string &home, const string &devkit)
        {
            const char *soc = aclrtGetSocName();
            if (!soc || !*soc) return string();
            string ini = devkit + "/data/platform_config/" + soc + ".ini";
            string text;
            try { text = jit_compiler::read_all(ini); }
            catch (...) { return string(); }
            const string key = "CCEC_AIV_version=";
            auto pos = text.find(key);
            if (pos == string::npos)
            {
                const string key2 = "CCEC_VECTOR_version=";
                pos = text.find(key2);
                if (pos == string::npos) return string();
                pos += key2.size();
            }
            else pos += key.size();
            auto end = text.find_first_of("\r\n", pos);
            return text.substr(pos, end == string::npos ? end : end - pos);
        }

        string find_devkit(const string &home)
        {
#if defined(__aarch64__) || defined(_M_ARM64)
            static const char *arch_dirs[] = {"/aarch64-linux", "/x86_64-linux", nullptr};
#else
            static const char *arch_dirs[] = {"/x86_64-linux", "/aarch64-linux", nullptr};
#endif
            for (int i = 0; arch_dirs[i]; i++)
            {
                string cand = home + arch_dirs[i];
                if (dir_exists(cand + "/data/platform_config")) return cand;
            }
            if (dir_exists(home + "/data/platform_config")) return home;
            return string();
        }

        int vector_cores()
        {
            static const int cached = []() -> int {
                int cores = 48;
                string home = ascend_home();
                const char *soc = aclrtGetSocName();
                if (!home.empty() && soc && *soc)
                {
                    string devkit = find_devkit(home);
                    if (devkit.empty()) return cores;
                    string text;
                    try { text = jit_compiler::read_all(devkit + "/data/platform_config/" + soc + ".ini"); }
                    catch (...) { text.clear(); }
                    auto pos = text.find("vector_core_cnt=");
                    if (pos != string::npos)
                    {
                        int v = atoi(text.c_str() + pos + 16);
                        if (v >= 1 && v <= 256) cores = v;
                    }
                }
                return cores;
            }();
            return cached;
        }
        const Toolchain &toolchain()
        {
            static const Toolchain tc = []() -> Toolchain {
                Toolchain out;
                out.probed = true;
                string home = ascend_home();
                if (home.empty())
                {
                    LOGw << "AscendC fusion disabled: no ASCEND_TOOLKIT_HOME/ASCEND_HOME_PATH";
                    return out;
                }
                string devkit = find_devkit(home);
                if (devkit.empty())
                {
                    LOGw << "AscendC fusion disabled: no <toolkit>/<arch>-linux devkit under" << home;
                    return out;
                }
                string ccec = home + "/bin/ccec";
                if (access(ccec.c_str(), X_OK) != 0) ccec = devkit + "/bin/ccec";
                if (access(ccec.c_str(), X_OK) != 0)
                {
                    LOGw << "AscendC fusion disabled: no ccec at" << ccec;
                    return out;
                }
                string arch = ccec_arch(home, devkit);
                if (arch.empty())
                {
                    LOGw << "AscendC fusion disabled: no CCEC vector arch for" << aclrtGetSocName();
                    return out;
                }
                string cxx = host_cxx_includes();
                if (cxx.empty())
                {
                    LOGw << "AscendC fusion disabled: no libstdc++ headers for ccec";
                    return out;
                }
                string inc;
                const char *dirs[] = {
                    "/asc/impl/adv_api", "/asc/impl/basic_api", "/asc/impl/c_api",
                    "/asc/impl/basic_api/reg_compute", "/asc/impl/simt_api", "/asc/impl/utils",
                    "/asc", "/asc/include", "/asc/include/adv_api", "/asc/include/basic_api",
                    "/asc/include/aicpu_api", "/asc/include/c_api",
                    "/asc/include/basic_api/reg_compute", "/asc/include/simt_api",
                    "/asc/include/utils", "/tikcpp/tikcfw", "/tikcpp/tikcfw/interface",
                    "/tikcpp/tikcfw/impl", nullptr};
                for (int i = 0; dirs[i]; i++) inc += " -I\"" + devkit + dirs[i] + "\"";
                inc += " -I\"" + home + "/include\"";

                string arch_define;
                if (arch.compare(0, 8, "dav-c310") == 0) arch_define = " -D__DAV_C310__";

                out.ccec = ccec;
                out.flags = " -O2 -std=c++17 --cce-aicore-lang" + arch_define
                    + " --cce-aicore-arch=" + arch
                    + " --cce-auto-sync --cce-mask-opt -w -DTILING_KEY_VAR=0 -fPIC -shared"
                    + cxx + inc;
                out.link = " -L\"" + home + "/lib64\" -lascendcl -lruntime";
                out.ready = true;
                LOGv << "AscendC fusion toolchain:" << ccec << "arch" << arch;
                return out;
            }();
            return tc;
        }

        const Toolchain &mix_toolchain()
        {
            static const Toolchain tc = []() -> Toolchain {
                Toolchain out;
                out.probed = true;
                string home = ascend_home();
                if (home.empty()) return out;
                string devkit = find_devkit(home);
                if (devkit.empty()) return out;
                string bisheng = home + "/bin/bisheng";
                if (access(bisheng.c_str(), X_OK) != 0) bisheng = devkit + "/bin/bisheng";
                if (access(bisheng.c_str(), X_OK) != 0) return out;
                string arch = ccec_arch(home, devkit);
                if (arch.empty()) return out;
                // MIX Cube+Vector compilation uses the base SoC arch (e.g. dav-c220-vec -> dav-c220).
                for (const char *suffix : {"-vec", "-cube"})
                {
                    size_t slen = std::strlen(suffix);
                    if (arch.size() > slen && arch.compare(arch.size() - slen, slen, suffix) == 0)
                    {
                        arch.erase(arch.size() - slen);
                        break;
                    }
                }
                string cxx = host_cxx_includes();
                if (cxx.empty()) return out;
                string inc;
                const char *dirs[] = {
                    "/tikcpp/tikcfw", "/tikcpp/tikcfw/interface", "/tikcpp/tikcfw/impl",
                    "/asc", "/asc/include", nullptr};
                for (int i = 0; dirs[i]; i++) inc += " -I\"" + devkit + dirs[i] + "\"";
                inc += " -I\"" + home + "/include\"";
                out.ccec = bisheng;
                out.flags = " -xcce -O2 -std=c++17 --cce-aicore-arch=" + arch
                    + " -fPIC -shared -w" + cxx + inc;
                out.link = " -L\"" + home + "/lib64\" -lascendcl -lruntime";
                out.ready = true;
                LOGv << "AscendC MIX toolchain:" << bisheng << "arch" << arch;
                return out;
            }();
            return tc;
        }

        // ---- compiled kernel cache ---------------------------------------
        struct KernelLib
        {
            void *handle = nullptr;
            void *symbol = nullptr;
        };

        std::mutex lib_mutex;
        std::unordered_map<string, KernelLib> lib_cache;

        uint64 fnv1a(const string &s)
        {
            uint64 h = 1469598103934665603ull;
            for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
            return h;
        }

        string hex64(uint64 v)
        {
            char buf[20];
            std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)v);
            return buf;
        }

        int spawn_shell_to_log(const string &cmd, const string &log_path)
        {
            posix_spawn_file_actions_t actions;
            if (posix_spawn_file_actions_init(&actions) != 0)
                return -1;
            int rc = -1;
            if (posix_spawn_file_actions_addopen(
                    &actions, STDOUT_FILENO, log_path.c_str(),
                    O_WRONLY | O_CREAT | O_TRUNC, 0644) == 0
                && posix_spawn_file_actions_adddup2(
                    &actions, STDOUT_FILENO, STDERR_FILENO) == 0)
            {
                char sh_arg[] = "/bin/sh";
                char c_arg[] = "-c";
                std::vector<char> cmd_buf(cmd.begin(), cmd.end());
                cmd_buf.push_back('\0');
                char *argv[] = {sh_arg, c_arg, cmd_buf.data(), nullptr};
                pid_t pid = -1;
                if (posix_spawn(&pid, "/bin/sh", &actions, nullptr, argv, environ) == 0)
                {
                    int wstatus = 0;
                    while (waitpid(pid, &wstatus, 0) < 0)
                    {
                        if (errno != EINTR) { wstatus = -1; break; }
                    }
                    if (WIFEXITED(wstatus))
                        rc = WEXITSTATUS(wstatus);
                    else
                        rc = -1;
                }
            }
            posix_spawn_file_actions_destroy(&actions);
            return rc;
        }

        void *compile_or_get_symbol_with_tc(const string &tag_prefix, const string &src,
                                            const char *symbol_name, const Toolchain &tc,
                                            const char *mode_tag)
        {
            string cache_key;
            cache_key.reserve(tag_prefix.size() + std::strlen(mode_tag) + std::strlen(symbol_name) + src.size() + 3);
            cache_key += mode_tag;
            cache_key.push_back('\0');
            cache_key += tag_prefix;
            cache_key.push_back('\0');
            cache_key += symbol_name;
            cache_key.push_back('\0');
            cache_key += src;

            std::lock_guard<std::mutex> lock(lib_mutex);
            auto found = lib_cache.find(cache_key);
            if (found != lib_cache.end()) return found->second.symbol;

            if (!tc.ready) { lib_cache[cache_key] = KernelLib(); return nullptr; }

            string disk_payload = "// jittor_ascendc_tc: ccec=" + tc.ccec
                + " flags=" + tc.flags + " link=" + tc.link + "\n" + src;
            string tag = hex64(fnv1a(disk_payload));
            string base = cache_path + "/jit/" + tag_prefix + "_" + tag;
            string cc = base + ".cc";
            string so = base + ".so";

            bool reusable = false;
            if (jit_compiler::file_exist(so) && jit_compiler::file_exist(cc))
            {
                try { reusable = jit_compiler::read_all(cc) == disk_payload; }
                catch (...) { reusable = false; }
            }
            if (!reusable)
            {
                const unsigned long long tid_hash =
                    static_cast<unsigned long long>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
                string uniq = S((int)getpid()) + "_" + hex64(tid_hash);
                string cc_tmp = cc + ".tmp" + uniq;
                string so_tmp = so + ".tmp" + uniq;
                string log = base + ".log." + uniq;
                jit_compiler::write(cc_tmp, disk_payload);
                string cmd = "\"" + tc.ccec + "\"" + tc.flags + " \"" + cc_tmp
                    + "\" -o \"" + so_tmp + "\"" + tc.link;
                LOGvvv << "AscendC compile:" << cmd;
                int status = spawn_shell_to_log(cmd, log);
                if (status != 0 || !jit_compiler::file_exist(so_tmp))
                {
                    LOGw << "AscendC compile: ccec failed (" << status
                         << "), keeping fallback path; see"
                         << log << "and" << cc_tmp;
                    std::remove(so_tmp.c_str());
                    lib_cache[cache_key] = KernelLib();
                    return nullptr;
                }
                std::rename(cc_tmp.c_str(), cc.c_str());
                std::rename(so_tmp.c_str(), so.c_str());
                std::remove(log.c_str());
            }

            void *handle = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!handle)
            {
                LOGw << "AscendC compile: dlopen failed:" << dlerror();
                lib_cache[cache_key] = KernelLib();
                return nullptr;
            }
            void *sym = dlsym(handle, symbol_name);
            if (!sym)
            {
                LOGw << "AscendC compile:" << symbol_name << "missing in" << so;
                dlclose(handle);
                lib_cache[cache_key] = KernelLib();
                return nullptr;
            }
            KernelLib lib{handle, sym};
            lib_cache[cache_key] = lib;
            return sym;
        }

        void *compile_or_get_symbol(const string &tag_prefix, const string &src,
                                    const char *symbol_name)
        {
            return compile_or_get_symbol_with_tc(tag_prefix, src, symbol_name, toolchain(), "vec");
        }

        std::mutex hit_mutex;
        std::unordered_map<string, int> hit_counts;

        void *build_or_get_symbol(const string &tag_prefix, const string &src,
                                  const char *symbol_name, bool &pending_out)
        {
            pending_out = false;
            const string tag = tag_prefix + "_" + hex64(fnv1a(src));
            const string cache_key = tag + ":" + symbol_name;
            {
                std::lock_guard<std::mutex> lock(lib_mutex);
                string full_key;
                full_key.reserve(tag_prefix.size() + std::strlen(symbol_name) + src.size() + 2);
                full_key += tag_prefix;
                full_key.push_back('\0');
                full_key += symbol_name;
                full_key.push_back('\0');
                full_key += src;
                auto it = lib_cache.find(full_key);
                if (it != lib_cache.end())
                    return it->second.symbol;
            }
            if (acl_ascendc_min_hits > 1)
            {
                const Toolchain &tc = toolchain();
                if (!tc.ready) return nullptr;
                string disk_payload = "// jittor_ascendc_tc: ccec=" + tc.ccec
                    + " flags=" + tc.flags + " link=" + tc.link + "\n" + src;
                const string so = cache_path + "/jit/" + tag_prefix + "_"
                    + hex64(fnv1a(disk_payload)) + ".so";
                if (access(so.c_str(), R_OK) != 0)
                {
                    if (capture_held_frees != nullptr)
                    {
                        pending_out = true;
                        return nullptr;
                    }
                    int hits = 0;
                    {
                        std::lock_guard<std::mutex> lk(hit_mutex);
                        hits = ++hit_counts[cache_key];
                    }
                    if (hits < acl_ascendc_min_hits)
                    {
                        pending_out = true;
                        return nullptr;
                    }
                }
            }
            return compile_or_get_symbol(tag_prefix, src, symbol_name);
        }

        // Check whether a ReduceOp reduces strictly trailing contiguous axes.
        bool check_trailing_reduce(ReduceOp *rop, int &trailing_dims, int64 &rows, int64 &width)
        {
            if (!rop || !reduce_supported(rop->ns)) return false;
            Var *x = rop->x;
            Var *y = rop->y;
            if (!x || !y) return false;
            const int rank = (int)x->shape.size();
            if (rank <= 0 || rank > 30) return false;
            const uint32 mask = rop->reduce_mask;
            if (mask == 0) return false;
            int k = rank;
            while (k > 0 && (mask & (1u << (k - 1)))) k--;
            if (k == rank) return false;
            // Ensure no earlier bit below k is set.
            if (k > 0 && (mask & ((1u << k) - 1u)) != 0) return false;
            int64 m = 1, r = 1;
            for (int d = 0; d < k; d++) m *= x->shape[d];
            for (int d = k; d < rank; d++) r *= x->shape[d];
            if (m <= 0 || r < 2 || m > (int64)0x7fffffff || r > (int64)0x7fffffff)
                return false;
            if (y->num != m) return false;
            // Avoid regressing huge single-row reductions where CANN's multi-core
            // tree reduce beats a single-block loop.
            if (m < 8 && r > 65536) return false;
            // Padded per-row DMA costs more than the native reduction for long runs of pairs.
            if (x->dtype() == ns_float32 && r == 2 && m >= (1LL << 20) && rop->ns == ns_add)
                return false;
            trailing_dims = rank - k;
            rows = m;
            width = r;
            return true;
        }

        // ---- analysis -----------------------------------------------------
        bool analyze(FusedOp *fop, Plan &plan, bool &compile_pending)
        {
            const auto &ops = fop->ops;
            const int nn = (int)ops.size();
            if (nn == 0 || nn > kMaxNodes) return reject("group too large");
            if (nn < acl_ascendc_min_nodes) return reject("group below acl_ascendc_min_nodes");

            // Collect 1..kMaxReduces terminal trailing-axis ReduceOps sharing one geometry.
            vector<int> reduce_op_idxs;
            vector<char> is_reduce_op(nn, 0);
            int trailing_dims = 0;
            int64 red_rows = 0, red_width = 0;
            for (int i = 0; i < nn; i++)
            {
                if (std::strcmp(ops[i]->name(), "reduce") == 0)
                {
                    if ((int)reduce_op_idxs.size() >= kMaxReduces)
                        return reject("too many reduce nodes");
                    auto *rop = static_cast<ReduceOp *>(ops[i]);
                    int td = 0; int64 rr = 0, rw = 0;
                    if (!check_trailing_reduce(rop, td, rr, rw))
                        return reject("unsupported reduce axes/size");
                    if (reduce_op_idxs.empty())
                    {
                        trailing_dims = td;
                        red_rows = rr;
                        red_width = rw;
                    }
                    else if (td != trailing_dims || rr != red_rows || rw != red_width)
                    {
                        return reject("mismatched sibling reduce geometry");
                    }
                    reduce_op_idxs.push_back(i);
                    is_reduce_op[i] = 1;
                }
            }
            const int reduce_op_idx = reduce_op_idxs.empty() ? -1 : reduce_op_idxs[0];
            if (reduce_op_idx >= 0 && nn < 2)
                return reject("standalone reduce without prologue");

            for (Op *op : ops)
                if (op->outputs().size() != 1) return reject("multi-output node");

            // Topological order over the group (computed early so scalar constant
            // propagation can recognize non-float scalar constants feeding float casts
            // or exact pow(x, 2) and collapse constant-only binary trees).
            std::unordered_map<Var *, int> producer;
            for (int i = 0; i < nn; i++) producer[ops[i]->output(0)] = i;

            vector<int> indeg(nn, 0);
            vector<vector<int>> succ(nn);
            for (int i = 0; i < nn; i++)
                for (Var *v : ops[i]->inputs())
                {
                    auto f = producer.find(v);
                    if (f == producer.end()) continue;
                    succ[f->second].push_back(i);
                    indeg[i]++;
                }
            // Every reduce node must be terminal (no in-group consumer).
            for (int ri : reduce_op_idxs)
                if (!succ[ri].empty())
                    return reject("non-terminal reduce node");

            vector<int> order;
            order.reserve(nn);
            std::queue<int> q;
            for (int i = 0; i < nn; i++) if (indeg[i] == 0) q.push(i);
            while (!q.empty())
            {
                int i = q.front(); q.pop();
                order.push_back(i);
                for (int j : succ[i]) if (--indeg[j] == 0) q.push(j);
            }
            if ((int)order.size() != nn) return reject("cyclic group");

            vector<int> pos(nn, -1);
            for (int k = 0; k < nn; k++) pos[order[k]] = k;

            auto is_supported_float = [](NanoString d) -> bool
            {
                int es = 0; string ct;
                return supported_dtype(d, es, ct);
            };

            // Propagate host-known scalar constants in topological order.
            vector<HostScalarVal> const_info(nn);
            vector<bool> is_nonfloat_const(nn, false);
            vector<bool> is_scalar_one(nn, false);
            for (int k = 0; k < nn; k++)
            {
                int i = order[k];
                Op *op = ops[i];
                const char *name = op->name();
                Var *out = op->output(0);
                if (std::strcmp(name, "array") == 0)
                {
                    ArrayOp *aop = static_cast<ArrayOp *>(op);
                    if (out->num != 1) return reject("non-scalar constant");
                    if (!aop->host_value_known()) return reject("constant not on host");
                    if (out->mem_ptr) return reject("materialized constant");
                    HostScalarVal hs = extract_host_scalar(aop);
                    if (!hs.valid)
                        return reject((string("constant dtype ") + out->dtype().to_cstring()).c_str());
                    const_info[i] = hs;
                    is_nonfloat_const[i] = !is_supported_float(out->dtype());
                    is_scalar_one[i] = true;
                    continue;
                }
                if (out->mem_ptr) continue;
                if ((std::strcmp(name, "broadcast_to") == 0 || std::strcmp(name, "contiguous") == 0)
                    && op->inputs().size() == 1)
                {
                    auto f = producer.find(op->input(0));
                    if (f != producer.end() && const_info[f->second].valid
                        && op->input(0)->dtype() == out->dtype())
                    {
                        const_info[i] = const_info[f->second];
                        is_nonfloat_const[i] = is_nonfloat_const[f->second];
                        is_scalar_one[i] = (out->num == 1);
                    }
                    continue;
                }
                if (std::strcmp(name, "unary") == 0 && op->inputs().size() == 1)
                {
                    auto f = producer.find(op->input(0));
                    if (f == producer.end() || !const_info[f->second].valid)
                        continue;
                    int p = f->second;
                    if (op->ns == ns_cast && is_supported_float(out->dtype()))
                    {
                        double fval = 0.0;
                        if (cast_host_scalar_to_float_dtype(const_info[p], out->dtype(), fval))
                        {
                            HostScalarVal hs;
                            hs.valid = true;
                            hs.fval = fval;
                            hs.dtype = out->dtype();
                            hs.is_exact_two = const_info[p].is_exact_two;
                            const_info[i] = hs;
                            is_nonfloat_const[i] = false;
                            is_scalar_one[i] = (out->num == 1);
                        }
                    }
                    else if (op->ns == ns_negative && !is_nonfloat_const[p]
                             && is_supported_float(out->dtype())
                             && op->input(0)->dtype() == out->dtype())
                    {
                        float r = round_to_float_dtype(-static_cast<float>(const_info[p].fval), out->dtype());
                        if (std::isfinite(r))
                        {
                            HostScalarVal hs;
                            hs.valid = true;
                            hs.fval = static_cast<double>(r);
                            hs.dtype = out->dtype();
                            hs.is_exact_two = false;
                            const_info[i] = hs;
                            is_nonfloat_const[i] = false;
                            is_scalar_one[i] = (out->num == 1);
                        }
                    }
                    continue;
                }
                if (std::strcmp(name, "binary") == 0 && op->inputs().size() == 2
                    && is_supported_float(out->dtype())
                    && op->input(0)->dtype() == out->dtype()
                    && op->input(1)->dtype() == out->dtype())
                {
                    auto f0 = producer.find(op->input(0));
                    auto f1 = producer.find(op->input(1));
                    if (f0 == producer.end() || f1 == producer.end()) continue;
                    int p0 = f0->second, p1 = f1->second;
                    if (!const_info[p0].valid || !const_info[p1].valid
                        || is_nonfloat_const[p0] || is_nonfloat_const[p1])
                        continue;
                    float a = static_cast<float>(const_info[p0].fval);
                    float b = static_cast<float>(const_info[p1].fval);
                    if (!std::isfinite(a) || !std::isfinite(b)) continue;
                    float r = 0.0f;
                    bool ok = true;
                    if (op->ns == ns_add) r = a + b;
                    else if (op->ns == ns_subtract) r = a - b;
                    else if (op->ns == ns_multiply) r = a * b;
                    else if (op->ns == ns_divide) { if (b == 0.0f) ok = false; else r = a / b; }
                    else if (op->ns == ns_maximum) r = std::fmax(a, b);
                    else if (op->ns == ns_minimum) r = std::fmin(a, b);
                    else ok = false;
                    if (ok)
                    {
                        r = round_to_float_dtype(r, out->dtype());
                        if (std::isfinite(r))
                        {
                            HostScalarVal hs;
                            hs.valid = true;
                            hs.fval = static_cast<double>(r);
                            hs.dtype = out->dtype();
                            hs.is_exact_two = false;
                            const_info[i] = hs;
                            is_nonfloat_const[i] = false;
                            is_scalar_one[i] = (out->num == 1);
                        }
                    }
                }
            }

            // Validate that every non-float constant node only feeds another
            // non-float constant (broadcast/copy), a folded float cast, or pow(x, 2).
            for (int i = 0; i < nn; i++)
            {
                if (!is_nonfloat_const[i]) continue;
                Var *out = ops[i]->output(0);
                if (out->mem_ptr) return reject("materialized nonfloat constant");
                if (succ[i].empty()) return reject("dead nonfloat constant");
                for (int c : succ[i])
                {
                    if (is_nonfloat_const[c]) continue;
                    Op *cop = ops[c];
                    const char *cname = cop->name();
                    if (std::strcmp(cname, "unary") == 0 && cop->ns == ns_cast
                        && const_info[c].valid && !is_nonfloat_const[c])
                        continue;
                    if (std::strcmp(cname, "binary") == 0 && cop->ns == ns_pow
                        && cop->inputs().size() == 2
                        && cop->input(1) == out && cop->input(0) != out
                        && const_info[i].is_exact_two)
                        continue;
                    return reject((string("constant dtype ") + out->dtype().to_cstring()).c_str());
                }
            }

            bool any_f16 = false, any_bf16 = false;
            auto note_float_dtype = [&](NanoString d) -> bool
            {
                if (plan.complex_linear) return d == ns_complex64;
                int es; string ct;
                if (!supported_dtype(d, es, ct)) return false;
                if (d == ns_float16) any_f16 = true;
                if (d == ns_bfloat16) any_bf16 = true;
                return true;
            };
            for (int i = 0; i < nn; i++)
            {
                Op *op = ops[i];
                const char *name = op->name();
                if (is_nonfloat_const[i]) continue;
                if (std::strcmp(name, "array") == 0) continue;
                const bool is_cmp = std::strcmp(name, "binary") == 0 && compare_cmpmode(op->ns) != nullptr;
                const bool is_tern = std::strcmp(name, "ternary") == 0;
                for (size_t j = 0; j < op->inputs().size(); j++)
                {
                    Var *v = op->input(j);
                    auto pf = producer.find(v);
                    if (pf != producer.end() && is_nonfloat_const[pf->second])
                        continue;
                    if (is_tern && j == 0)
                    {
                        if (v->dtype() != ns_bool) return reject("ternary cond not bool");
                        continue;
                    }
                    if (!note_float_dtype(v->dtype()))
                        return reject((string("input dtype ") + v->dtype().to_cstring()).c_str());
                }
                Var *ov = op->output(0);
                if (is_cmp)
                {
                    if (ov->dtype() != ns_bool) return reject("compare output not bool");
                    if (ov->mem_ptr) return reject("materialized bool compare");
                }
                else if (!note_float_dtype(ov->dtype()))
                    return reject((string("output dtype ") + ov->dtype().to_cstring()).c_str());
                if (std::strcmp(name, "unary") == 0 && op->ns == ns_cast)
                {
                    if (is_2byte(op->input(0)->dtype()) && is_2byte(ov->dtype())
                            && op->input(0)->dtype() != ov->dtype())
                        return reject("cast between half and bfloat16");
                }
            }
            if (any_f16 && any_bf16) return reject("mixed half and bfloat16 in one group");
            plan.widen = any_f16 || any_bf16;
            plan.wide_dtype = any_bf16 ? ns_bfloat16 : (any_f16 ? ns_float16 : ns_float32);

            // Check op kinds and layouts.
            int outer_dims = 0;
            if (reduce_op_idx >= 0)
            {
                Var *rx = ops[reduce_op_idx]->input(0);
                outer_dims = (int)rx->shape.size() - trailing_dims;
            }
            for (int i = 0; i < nn; i++)
            {
                Op *op = ops[i];
                const char *name = op->name();
                if (std::strcmp(name, "binary") == 0)
                {
                    if (op->ns == ns_pow)
                    {
                        if (op->inputs().size() != 2 || op->input(0) == op->input(1)
                            || op->input(0)->dtype() != op->output(0)->dtype()
                            || !is_supported_float(op->output(0)->dtype()))
                            return reject("binary pow");
                        auto pf1 = producer.find(op->input(1));
                        if (pf1 == producer.end() || !const_info[pf1->second].valid
                            || !const_info[pf1->second].is_exact_two)
                            return reject("binary pow");
                    }
                    else if (!binary_intrinsic(op->ns) && !compare_cmpmode(op->ns))
                        return reject((string("binary ") + op->ns.to_cstring()).c_str());
                }
                else if (std::strcmp(name, "unary") == 0)
                {
                    if (!unary_supported(op->ns))
                        return reject((string("unary ") + op->ns.to_cstring()).c_str());
                }
                else if (std::strcmp(name, "ternary") == 0)
                {
                    if (op->inputs().size() != 3) return reject("ternary arity");
                }
                else if (std::strcmp(name, "reduce") == 0)
                {
                    // already checked above
                }
                else if (std::strcmp(name, "contiguous") != 0
                        && std::strcmp(name, "array") != 0
                        && std::strcmp(name, "broadcast_to") != 0)
                {
                    return reject((string("node ") + name).c_str());
                }
                if (std::strcmp(name, "array") == 0) continue;
                for (Var *v : op->inputs())
                {
                    if (var_is_plain(v, v->dtype())) continue;
                    if (broadcast_period(v, vec_lane(v->dtype())) > 0) continue;
                    if (reduce_op_idx >= 0 && v->dtype() != ns_bool
                        && is_row_broadcast_view(v, outer_dims, red_rows))
                        continue;
                    std::ostringstream d;
                    d << "input is a strided view shape=" << v->shape
                      << " strides=" << v->storage_strides
                      << " off=" << (long long)v->storage_offset_bytes;
                    return reject(d.str().c_str());
                }
                for (Var *v : op->outputs())
                    if (!var_is_plain(v, v->dtype()))
                        return reject("output is a strided view");
            }

            int64 numel = (reduce_op_idx >= 0) ? (red_rows * red_width) : -1;
            for (int i = 0; i < nn; i++)
            {
                Op *op = ops[i];
                if (std::strcmp(op->name(), "array") == 0 || is_scalar_one[i]) continue;
                if (is_reduce_op[i])
                {
                    Var *rx = op->input(0);
                    if (rx->num != numel) return reject("reduce input numel mismatch");
                    if (!op->output(0)->mem_ptr) return reject("unmaterialized reduce output");
                    continue;
                }
                for (Var *v : op->outputs())
                {
                    if (numel < 0) numel = v->num;
                    if (v->num != numel) return reject("mixed element counts (broadcast)");
                }
                for (Var *v : op->inputs())
                {
                    if (producer.count(v)) continue;
                    if (v->num != numel && !(v->num == 1 &&
                            std::strcmp(op->name(), "broadcast_to") == 0))
                    {
                        if (broadcast_op_trailing_period(op, v, vec_lane(v->dtype())) > 0)
                            continue;
                        if (!(reduce_op_idx >= 0 && v->num == red_rows
                              && std::strcmp(op->name(), "broadcast_to") == 0
                              && var_is_plain(v, v->dtype())))
                            return reject("mixed element counts (broadcast)");
                    }
                }
            }
            if (numel <= 0 || numel > (int64)0x7fffffff) return reject("element count out of range");

            plan.nodes.assign(nn, Node());
            plan.inputs.clear();
            plan.input_period.clear();
            plan.input_mode.clear();
            plan.input_dtype.clear();
            plan.outputs.clear();
            plan.output_dtype.clear();
            plan.has_reduce = !reduce_op_idxs.empty();
            plan.reduce_node = -1;
            plan.reduce_out_idx = -1;
            plan.reduce_trailing_dims = trailing_dims;
            plan.reduce_nodes.clear();
            plan.reduce_out_idxs.clear();
            plan.reduce_ns_list.clear();
            if (reduce_op_idx >= 0) plan.reduce_ns = ops[reduce_op_idx]->ns;

            int64 align = plan.widen ? 16 : 8;
            std::unordered_map<Var *, int> input_index;
            int n_out = 0;
            for (int k = 0; k < nn; k++)
            {
                const int orig_i = order[k];
                Op *op = ops[orig_i];
                Node &nd = plan.nodes[k];
                nd.kind = classify(op);
                nd.ns = op->ns;
                nd.op_idx = orig_i;
                nd.nin = (int)op->inputs().size();
                nd.src[0] = nd.src[1] = nd.src[2] = 0;
                nd.is_const_folded = const_info[orig_i].valid;
                nd.is_nonfloat_const = is_nonfloat_const[orig_i];
                nd.is_scalar_one = is_scalar_one[orig_i];
                nd.is_exact_two = const_info[orig_i].is_exact_two;
                nd.cval = const_info[orig_i].fval;
                nd.const_raw_bits = const_info[orig_i].raw_bits;
                Var *out = op->output(0);
                if (nd.kind == kConst)
                {
                    if (nd.nin != 0) return reject("constant arity");
                    if (out->mem_ptr) return reject("materialized constant");
                    nd.dtype = out->dtype();
                    nd.round = false;
                    nd.out_mat = -1;
                    continue;
                }
                if ((nd.kind == kBinary || nd.kind == kCompare) && nd.nin != 2) return reject("binary arity");
                if (nd.kind == kTernary && nd.nin != 3) return reject("ternary arity");
                if ((nd.kind == kUnary || nd.kind == kCopy || nd.kind == kReduce) && nd.nin != 1)
                    return reject("unary arity");
                if (std::strcmp(op->name(), "broadcast_to") == 0)
                {
                    auto f = producer.find(op->input(0));
                    if (f != producer.end()) {
                        if (!plan.nodes[pos[f->second]].is_const_folded)
                            return reject("broadcast of a non-constant");
                    } else if (op->input(0)->num != 1) {
                        if (broadcast_op_trailing_period(
                                op, op->input(0), vec_lane(op->input(0)->dtype())) <= 0
                            && !(plan.has_reduce && op->input(0)->num == red_rows
                                 && op->input(0)->dtype() != ns_bool))
                            return reject("computed broadcast of a non-scalar input");
                    }
                }
                nd.dtype = out->dtype();
                nd.round = !nd.is_const_folded && plan.widen && is_2byte(nd.dtype)
                    && nd.kind != kCopy && nd.kind != kCompare && nd.kind != kReduce;
                if (std::strcmp(op->name(), "unary") == 0 && op->ns == ns_cast
                        && op->input(0)->dtype() == out->dtype())
                    nd.round = false;
                if (nd.round) plan.scratch = true;

                for (int j = 0; j < nd.nin; j++)
                {
                    Var *v = op->input(j);
                    auto f = producer.find(v);
                    if (f != producer.end())
                    {
                        nd.src[j] = pos[f->second];
                        continue;
                    }
                    if (!var_on_device(v)) return reject("group input not device-resident/aligned");
                    int per = 0;
                    int mode = kInDense;
                    const NanoString lane_dtype = plan.complex_linear ? ns_float32 : v->dtype();
                    int lane = vec_lane(lane_dtype);
                    int op_tper = broadcast_op_trailing_period(op, v, lane);
                    if (v->num == 1 && numel > 1)
                    {
                        per = 1;
                        mode = kInScalar;
                    }
                    else if (op_tper > 0)
                    {
                        per = op_tper;
                        if (plan.has_reduce && per > 1 && (red_width % per) != 0)
                            return reject("trailing broadcast period does not divide reduce width");
                        mode = (per == 1) ? kInScalar : kInTrailingBcast;
                    }
                    else if (plan.has_reduce && v->num == red_rows
                             && std::strcmp(op->name(), "broadcast_to") == 0
                             && var_is_plain(v, v->dtype()))
                    {
                        per = 0;
                        mode = kInRowBcast;
                    }
                    else if (var_is_plain(v, v->dtype()))
                    {
                        per = 0;
                        mode = kInDense;
                    }
                    else if (plan.has_reduce && is_row_broadcast_view(v, outer_dims, red_rows))
                    {
                        per = 0;
                        mode = kInRowBcast;
                    }
                    else
                    {
                        per = broadcast_period(v, lane);
                        if (per <= 0) return reject("unsupported broadcast view");
                        if (plan.has_reduce && per > 1 && (red_width % per) != 0)
                            return reject("trailing broadcast period does not divide reduce width");
                        mode = (per == 1) ? kInScalar : kInTrailingBcast;
                    }
                    auto g = input_index.find(v);
                    if (g == input_index.end())
                    {
                        int idx = (int)plan.inputs.size();
                        align = align / gcd64(align, lane) * lane;
                        if (mode == kInTrailingBcast && per > 1)
                        {
                            int64 cand = align / gcd64(align, per) * per;
                            if (per <= kMaxPreloadPeriod && cand <= kMaxPreloadPeriod)
                                align = cand;
                            else
                                mode = kInLargeTrailingBcast;
                        }
                        input_index[v] = idx;
                        plan.inputs.push_back(VarSlot{k, j});
                        plan.input_period.push_back(per);
                        plan.input_mode.push_back(mode);
                        plan.input_dtype.push_back(lane_dtype);
                        nd.src[j] = -idx - 1;
                    }
                    else
                    {
                        int gi = g->second;
                        int em = plan.input_mode[gi];
                        bool same_trailing = (mode == kInTrailingBcast
                            && (em == kInTrailingBcast || em == kInLargeTrailingBcast));
                        if ((!same_trailing && em != mode) || plan.input_period[gi] != per)
                            return reject("conflicting broadcast modes on shared input");
                        nd.src[j] = -gi - 1;
                    }
                }
                if (out->mem_ptr)
                {
                    if (!var_on_device(out)) return reject("output not device-resident/aligned");
                    nd.out_mat = n_out++;
                    plan.outputs.push_back(VarSlot{k, -1});
                    plan.output_dtype.push_back(plan.complex_linear ? ns_float32 : out->dtype());
                    if (nd.kind == kReduce)
                    {
                        if (plan.reduce_node < 0)
                        {
                            plan.reduce_node = k;
                            plan.reduce_out_idx = nd.out_mat;
                            plan.reduce_ns = nd.ns;
                        }
                        plan.reduce_nodes.push_back(k);
                        plan.reduce_out_idxs.push_back(nd.out_mat);
                        plan.reduce_ns_list.push_back(nd.ns);
                    }
                }
                else
                {
                    nd.out_mat = -1;
                    if (out->allocator) return reject("half-allocated intermediate");
                }
            }
            if (plan.outputs.empty()) return reject("no materialized output");
            if (plan.has_reduce
                && (plan.reduce_nodes.empty()
                    || plan.reduce_nodes.size() != reduce_op_idxs.size()))
                return reject("invalid reduce output");
            if ((int)plan.inputs.size() + n_out > kMaxArgs) return reject("too many kernel arguments");

            vector<char> consumed(nn, 0);
            for (int k = 0; k < nn; k++)
                for (int j = 0; j < plan.nodes[k].nin; j++)
                    if (plan.nodes[k].src[j] >= 0) consumed[plan.nodes[k].src[j]] = 1;
            for (int k = 0; k < nn; k++)
                if (plan.nodes[k].out_mat < 0 && !consumed[k]) return reject("dead intermediate");

            plan.align = (int)align;
            int tile = 0;
            string src = generate_source(plan, tile);
            if (src.empty()) return reject("unified buffer budget exceeded");
            if (!plan.has_reduce)
            {
                LaunchFn fn = reinterpret_cast<LaunchFn>(
                    build_or_get_symbol("acl_asc", src, "jt_asc_launch", compile_pending));
                if (!fn) return compile_pending ? false : reject("ccec compile/load failed");
                plan.launch = fn;
            }
            else
            {
                LaunchRedFn fn = reinterpret_cast<LaunchRedFn>(
                    build_or_get_symbol("acl_ascr", src, "jt_asc_launch_red", compile_pending));
                if (!fn) return compile_pending ? false : reject("ccec compile/load failed");
                plan.launch_red = fn;
            }
            plan.ok = true;
            return true;
        }

        // Re-checks, against the vars of this execution, every fact the plan
        // was built on.
        bool validate(FusedOp *fop, const Plan &plan, int64 &numel_out,
                      int64 &rows_out, int64 &width_out)
        {
            const auto &ops = fop->ops;
            if (ops.size() != plan.nodes.size()) return false;
            const int nn = (int)plan.nodes.size();
            int64 numel = -1;
            int64 rows = 0, width = 0;
            int outer_dims = 0;
            auto plan_is_red_out = [&](int oi) -> bool
            {
                for (int ro : plan.reduce_out_idxs)
                    if (ro == oi) return true;
                return false;
            };
            if (plan.has_reduce)
            {
                if (plan.reduce_nodes.empty()) return false;
                for (size_t ri = 0; ri < plan.reduce_nodes.size(); ri++)
                {
                    int rn = plan.reduce_nodes[ri];
                    if (rn < 0 || rn >= nn) return false;
                    Op *rop_base = ops[plan.nodes[rn].op_idx];
                    if (std::strcmp(rop_base->name(), "reduce") != 0) return false;
                    auto *rop = static_cast<ReduceOp *>(rop_base);
                    int tdims = 0;
                    int64 rr = 0, rw = 0;
                    if (!check_trailing_reduce(rop, tdims, rr, rw)) return false;
                    if (tdims != plan.reduce_trailing_dims || rop->ns != plan.reduce_ns_list[ri])
                        return false;
                    if (ri == 0)
                    {
                        rows = rr;
                        width = rw;
                        numel = rows * width;
                        outer_dims = (int)rop->x->shape.size() - tdims;
                    }
                    else if (rr != rows || rw != width)
                    {
                        return false;
                    }
                }
            }
            for (int k = 0; k < nn; k++)
            {
                const Node &nd = plan.nodes[k];
                if (nd.op_idx >= (int)ops.size()) return false;
                Op *op = ops[nd.op_idx];
                if (classify(op) != nd.kind || op->ns.data != nd.ns.data) return false;
                if ((int)op->inputs().size() != nd.nin) return false;
                if (op->outputs().size() != 1) return false;
                Var *out = op->output(0);
                if (nd.kind == kConst)
                {
                    ArrayOp *aop = static_cast<ArrayOp *>(op);
                    if (out->num != 1 || out->dtype() != nd.dtype || out->mem_ptr || out->allocator)
                        return false;
                    HostScalarVal hs = extract_host_scalar(aop);
                    if (!hs.valid || hs.raw_bits != nd.const_raw_bits) return false;
                    continue;
                }
                if (out->dtype() != nd.dtype) return false;
                if (nd.is_scalar_one)
                {
                    if (out->num != 1 || out->mem_ptr || out->allocator) return false;
                }
                else if (nd.kind != kReduce)
                {
                    if (out->num != numel && numel >= 0) return false;
                    if (numel < 0) numel = out->num;
                }
                else if (out->num != rows) return false;

                for (int j = 0; j < nd.nin; j++)
                {
                    Var *v = op->input(j);
                    if (nd.src[j] >= 0)
                    {
                        if (!var_is_plain(v, v->dtype())) return false;
                        if (nd.src[j] >= nn) return false;
                        if (v != ops[plan.nodes[nd.src[j]].op_idx]->output(0)) return false;
                    }
                    else
                    {
                        int g = -nd.src[j] - 1;
                        if (g >= (int)plan.inputs.size()) return false;
                        if (v != locate(fop, plan.nodes, plan.inputs[g])) return false;
                        if (!var_on_device(v)) return false;
                        if (v->dtype() != (plan.complex_linear ? ns_complex64 : plan.input_dtype[g])) return false;
                        int expected_mode = plan.input_mode[g];
                        int actual_per = 0;
                        int actual_mode = kInDense;
                        int lane = vec_lane(plan.input_dtype[g]);
                        int op_tper = broadcast_op_trailing_period(op, v, lane);
                        if (v->num == 1 && numel > 1)
                        {
                            actual_per = 1;
                            actual_mode = kInScalar;
                        }
                        else if (op_tper > 0)
                        {
                            actual_per = op_tper;
                            actual_mode = (actual_per == 1) ? kInScalar : kInTrailingBcast;
                        }
                        else if (plan.has_reduce && v->num == rows
                                 && std::strcmp(op->name(), "broadcast_to") == 0
                                 && var_is_plain(v, v->dtype()))
                        {
                            actual_per = 0;
                            actual_mode = kInRowBcast;
                        }
                        else if (var_is_plain(v, v->dtype()))
                        {
                            if (v->num != numel) return false;
                            actual_per = 0;
                            actual_mode = kInDense;
                        }
                        else if (plan.has_reduce && is_row_broadcast_view(v, outer_dims, rows))
                        {
                            actual_per = 0;
                            actual_mode = kInRowBcast;
                        }
                        else
                        {
                            if (v->num != numel) return false;
                            actual_per = broadcast_period(v, lane);
                            actual_mode = (actual_per == 1) ? kInScalar : kInTrailingBcast;
                        }
                        bool mode_ok = (actual_mode == expected_mode)
                            || (actual_mode == kInTrailingBcast && expected_mode == kInLargeTrailingBcast);
                        if (!mode_ok || actual_per != plan.input_period[g])
                            return false;
                        if (plan.has_reduce && actual_mode == kInTrailingBcast
                            && actual_per > 1 && (width % actual_per) != 0)
                            return false;
                    }
                }
                if (!var_is_plain(out, out->dtype())) return false;
                if (nd.out_mat >= 0)
                {
                    if (nd.out_mat >= (int)plan.outputs.size()) return false;
                    if (out != locate(fop, plan.nodes, plan.outputs[nd.out_mat])) return false;
                    if (!var_on_device(out)) return false;
                }
                else if (out->mem_ptr || out->allocator) return false;
            }
            if (numel <= 0 || numel > (int64)0x7fffffff) return false;

            // From here on counts and buffer sizes are in kernel lanes.
            if (plan.complex_linear) numel *= 2;

            // Alias check: elementwise in-place is safe only when input and output
            // are the exact same dense buffer; reduced output cannot alias any input.
            for (int oi = 0; oi < (int)plan.outputs.size(); oi++)
            {
                Var *ov = locate(fop, plan.nodes, plan.outputs[oi]);
                char *ob = (char *)ov->mem_ptr;
                const bool is_red_out = plan.has_reduce && plan_is_red_out(oi);
                const int64 out_elems = is_red_out ? rows : numel;
                const int64 out_bytes = out_elems * dtype_size(plan.output_dtype[oi]);
                for (int ii = 0; ii < (int)plan.inputs.size(); ii++)
                {
                    Var *iv = locate(fop, plan.nodes, plan.inputs[ii]);
                    char *ib = (char *)iv->mem_ptr;
                    int64 in_elems = numel;
                    if (plan.input_mode[ii] == kInScalar) in_elems = 1;
                    else if (plan.input_mode[ii] == kInTrailingBcast
                             || plan.input_mode[ii] == kInLargeTrailingBcast)
                        in_elems = plan.input_period[ii];
                    else if (plan.input_mode[ii] == kInRowBcast) in_elems = rows;
                    int64 in_bytes = in_elems * dtype_size(plan.input_dtype[ii]);
                    if (!is_red_out && !plan.has_reduce && ib == ob && in_bytes == out_bytes)
                        continue;
                    if (ib < ob + out_bytes && ob < ib + in_bytes) return false;
                }
                for (int oj = oi + 1; oj < (int)plan.outputs.size(); oj++)
                {
                    Var *o2v = locate(fop, plan.nodes, plan.outputs[oj]);
                    char *o2 = (char *)o2v->mem_ptr;
                    const bool is_red2 = plan.has_reduce && plan_is_red_out(oj);
                    const int64 o2_bytes = (is_red2 ? rows : numel) * dtype_size(plan.output_dtype[oj]);
                    if (o2 < ob + out_bytes && ob < o2 + o2_bytes) return false;
                }
            }
            numel_out = numel;
            rows_out = rows;
            width_out = width;
            return true;
        }

        uint64 fop_struct_key(FusedOp *fop)
        {
            const auto &ops = fop->ops;
            uint64 h = 1469598103934665603ull;
            auto mix = [&](uint64 v) {
                h ^= v;
                h *= 1099511628211ull;
            };
            mix((uint64)ops.size());
            mix((uint64)reinterpret_cast<uintptr_t>(fop->context));
            for (Op *op : ops)
            {
                mix((uint64)reinterpret_cast<uintptr_t>(op->name()));
                mix((uint64)op->ns.index());
                mix((uint64)op->inputs().size());
                for (Var *iv : op->inputs())
                {
                    mix((uint64)iv->dtype().index());
                    mix((uint64)(iv->mem_ptr ? 1u : 0u));
                    mix((uint64)(iv->num == 1 ? 1u : 0u));
                    mix((uint64)(var_is_plain(iv, iv->dtype()) ? 1u : 0u));
                    int per = var_is_plain(iv, iv->dtype())
                        ? broadcast_op_trailing_period(op, iv, vec_lane(iv->dtype()))
                        : broadcast_period(iv, vec_lane(iv->dtype()));
                    mix((uint64)per);
                }
                Var *ov = op->output(0);
                mix((uint64)ov->dtype().index());
                mix((uint64)(ov->mem_ptr ? 1u : 0u));
                mix((uint64)(ov->num == 1 ? 1u : 0u));
                if (std::strcmp(op->name(), "reduce") == 0)
                {
                    auto *rop = static_cast<ReduceOp *>(op);
                    mix((uint64)rop->reduce_mask);
                    mix((uint64)rop->x->shape.size());
                }
                if (std::strcmp(op->name(), "array") == 0)
                {
                    auto *aop = static_cast<ArrayOp *>(op);
                    HostScalarVal hs = extract_host_scalar(aop);
                    if (hs.valid)
                        mix(hs.raw_bits);
                }
            }
            return h;
        }

        std::mutex plan_mutex;
        std::unordered_map<uint64, std::shared_ptr<const Plan>> plan_cache;

    } // namespace

    void exec_acl_private_uniform(Var *output, uint64 seed, int64 offset, int64 span)
    {
        USER_CHECK(output && output->dtype() == ns_float32 && output->is_contiguous()
                   && output->storage_offset_bytes == 0 && output->num == span
                   && offset >= 0 && span >= 0)
            << "Private ACL uniform requires a dense float32 output and a valid raw32 span";
        if (!span) return;
        USER_CHECK(var_on_device(output)) << "Private ACL uniform requires ACL device storage";

        // This is our stream definition, not CANN's unspecified distribution
        // offset convention: counter=(position/4,0,0), lane=position%4;
        // key=(seed.low32,seed.high32). Each float uses the high 24 bits of
        // exactly one Philox4x32-10 word, scaled by 2^-24 into [0,1).
        // The source is independent of the draw's seed/offset/size, so all
        // owners and reservations reuse one compiled kernel per toolchain.
        static const string src = R"ACL_PHILOX(
#include "kernel_operator.h"
#include <acl/acl.h>
using namespace AscendC;

__aicore__ inline uint32_t jt_private_philox_word(uint64_t seed, uint64_t position)
{
    uint64_t block = position >> 2;
    uint32_t c0 = (uint32_t)block;
    uint32_t c1 = (uint32_t)(block >> 32);
    uint32_t c2 = 0, c3 = 0;
    uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
    for (uint32_t round = 0; round < 10; ++round) {
        uint64_t p0 = (uint64_t)0xD2511F53u * c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c0 = n0;
        c1 = (uint32_t)p1;
        c2 = n2;
        c3 = (uint32_t)p0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    uint32_t lane = (uint32_t)(position & 3);
    return lane == 0 ? c0 : lane == 1 ? c1 : lane == 2 ? c2 : c3;
}

extern "C" __global__ __aicore__ void jt_private_philox_kernel(
    GM_ADDR out, uint64_t seed, uint64_t base, uint64_t n)
{
    constexpr uint32_t tile = 256;
    TPipe pipe;
    TQue<QuePosition::VECOUT, 1> queue;
    pipe.InitBuffer(queue, 1, tile * sizeof(float));
    GlobalTensor<float> dst;
    dst.SetGlobalBuffer((__gm__ float*)out, n);
    uint64_t tiles = n / tile + (n % tile != 0);
    for (uint64_t t = GetBlockIdx(); t < tiles; t += GetBlockNum()) {
        uint64_t start = t * tile;
        uint32_t count = (uint32_t)((n - start) < tile ? n - start : tile);
        LocalTensor<float> values = queue.AllocTensor<float>();
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t word = jt_private_philox_word(seed, base + start + i);
            // AICore supports signed scalar-to-float conversion. The upper
            // 24 bits fit exactly in both int32 and float32.
            values.SetValue(i, (float)(int32_t)(word >> 8) * (1.0f / 16777216.0f));
        }
        // Scalar stores populate UB. Never use cached scalar GM stores:
        // each block owns whole 1024-byte tiles, with only the final tile
        // partial, and the MTE3 transfer writes exactly the valid tail.
        PipeBarrier<PIPE_ALL>();
        queue.EnQue(values);
        values = queue.DeQue<float>();
        event_t scalarToCopy = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(scalarToCopy);
        WaitFlag<HardEvent::S_MTE3>(scalarToCopy);
        if (count % 8 == 0) DataCopy(dst[start], values, count);
        else {
            DataCopyExtParams ep{1, count * (uint32_t)sizeof(float), 0, 0, 0};
            DataCopyPad(dst[start], values, ep);
        }
        // Queue reuse synchronizes V with MTE3; our producer is scalar S.
        // Finish this DMA before any scalar store can overwrite the tile.
        event_t copyToScalar = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(copyToScalar);
        WaitFlag<HardEvent::MTE3_S>(copyToScalar);
        queue.FreeTensor(values);
    }
    PipeBarrier<PIPE_ALL>();
}

extern "C" void jt_asc_launch(void** p, uint32_t, uint32_t blocks, void* stream)
{
    // These are host scalar kernel arguments, copied by the launch stub.
    // Only the output pointer addresses device memory; no random values
    // are generated on or uploaded from the host.
    jt_private_philox_kernel<<<blocks, nullptr, (aclrtStream)stream>>>(
        (GM_ADDR)p[0], *(const uint64_t*)p[1], *(const uint64_t*)p[2],
        *(const uint64_t*)p[3]);
}
)ACL_PHILOX";
        using PrivatePhiloxLaunchFn = void (*)(void **, uint32_t, uint32_t, void *);
        auto launch = reinterpret_cast<PrivatePhiloxLaunchFn>(
            compile_or_get_symbol("acl_private_philox", src, "jt_asc_launch"));
        USER_CHECK(launch) << "Private ACL uniform: AscendC kernel compilation/loading failed; no fallback is allowed";
        uint64 base = (uint64)offset, n = (uint64)span;
        void *args[] = {output->mem_ptr, &seed, &base, &n};
        // One legal virtual block is sufficient to visit every tile. Do not
        // inherit fusion's guessed core-count fallback for a mandatory RNG
        // path. This first implementation makes no throughput guarantee.
        const uint32_t blocks = 1;
        launch(args, 0, blocks, aclstream);
        const auto error = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
        USER_CHECK(error == ACL_SUCCESS)
            << "Private ACL uniform: AscendC kernel launch failed, error" << error;
        acl_ascendc_maybe_sync();
    }

    int64 acl_ascendc_fused_count() { return fused_count; }
    int64 acl_ascendc_fused_node_count() { return fused_node_count; }

    void *acl_compile_ascendc_kernel(const string &tag_prefix, const string &src,
                                     const char *symbol_name)
    {
        return compile_or_get_symbol(tag_prefix, src, symbol_name);
    }

    void *acl_compile_ascendc_mix_kernel(const string &tag_prefix, const string &src,
                                         const char *symbol_name)
    {
        return compile_or_get_symbol_with_tc(tag_prefix, src, symbol_name, mix_toolchain(), "mix");
    }

    int acl_ascendc_vector_cores()
    {
        return vector_cores();
    }

    void acl_ascendc_maybe_sync()
    {
        if (!runtime_device_state().sync_run)
            return;
        auto status = aclrtSynchronizeStream(aclstream);
        if (status != ACL_SUCCESS)
            LOGf << "AscendC kernel: aclrtSynchronizeStream failed, return code"
                 << status << acl_error_to_string(status);
    }

    string acl_ascendc_reject_report()
    {
        std::lock_guard<std::mutex> lock(reject_mutex);
        std::ostringstream s;
        for (const auto &kv : reject_counts) s << kv.second << "\t" << kv.first << "\n";
        return s.str();
    }

    bool exec_fused_ascendc(FusedOp *fop)
    {
        if (!use_acl_ascendc_fusion)
        {
            static bool said = false;
            if (!said && reject_trace)
            {
                said = true;
                std::fprintf(stderr, "ACL_ASCENDC_OFF use_acl_ascendc_fusion=%d\n",
                             (int)use_acl_ascendc_fusion);
            }
            return false;
        }
        static const bool soc_supported = (std::strncmp(aclrtGetSocName() ? aclrtGetSocName() : "", "Ascend310", 9) != 0);
        if (!soc_supported) return false;

        const int nn = (int)fop->ops.size();
        if (nn == 0 || nn < acl_ascendc_min_nodes || nn > kMaxNodes)
            return false;

        const bool complex_linear = fop->ops.front()->output(0)->dtype() == ns_complex64;
        if (complex_linear && !dense_complex_linear(fop)) return false;

        const uint64 key = fop_struct_key(fop);
        std::shared_ptr<const Plan> plan;
        {
            std::lock_guard<std::mutex> lock(plan_mutex);
            auto found = plan_cache.find(key);
            if (found != plan_cache.end())
            {
                if (!found->second) return false;
                plan = found->second;
            }
        }

        int64 numel = 0, rows = 0, width = 0;
        if (!plan || plan->complex_linear != complex_linear || !validate(fop, *plan, numel, rows, width))
        {
            auto fresh = std::make_shared<Plan>();
            fresh->complex_linear = complex_linear;
            bool compile_pending = false;
            if (!analyze(fop, *fresh, compile_pending)
                || !validate(fop, *fresh, numel, rows, width))
            {
                if (!compile_pending)
                {
                    std::lock_guard<std::mutex> lock(plan_mutex);
                    if (plan_cache.size() < 4096)
                        plan_cache[key] = nullptr;
                }
                return false;
            }
            plan = fresh;
            {
                std::lock_guard<std::mutex> lock(plan_mutex);
                if (plan_cache.size() < 4096)
                    plan_cache[key] = fresh;
            }
        }

        void *args[kMaxArgs];
        int na = 0;
        for (const auto &slot : plan->inputs)
            args[na++] = locate(fop, plan->nodes, slot)->mem_ptr;
        for (const auto &slot : plan->outputs)
            args[na++] = locate(fop, plan->nodes, slot)->mem_ptr;

        const uint32_t cores = (uint32_t)vector_cores();
        if (!plan->has_reduce)
        {
            uint32_t n = (uint32_t)numel;
            uint32_t bd = (uint32_t)((numel + kElemsPerBlock - 1) / kElemsPerBlock);
            if (bd < 1) bd = 1;
            if (bd > cores) bd = cores;
            plan->launch(args, n, bd, aclstream);
        }
        else
        {
            uint32_t r = (uint32_t)rows;
            uint32_t w = (uint32_t)width;
            uint32_t bd = r < cores ? r : cores;
            if (bd < 1) bd = 1;
            plan->launch_red(args, r, w, bd, aclstream);
        }
        acl_ascendc_maybe_sync();
        fused_count++;
        fused_node_count += (int64)plan->nodes.size();
        if (reject_trace)
        {
            static int64 said = 0;
            if (said++ < 20)
                std::fprintf(stderr, "ACL_ASCENDC_TAKE wide=%s red=%d nodes=%d numel=%lld\n",
                             plan->wide_dtype.to_cstring(), (int)plan->has_reduce,
                             (int)plan->nodes.size(), (long long)numel);
        }
        return true;
    }

} // jittor

extern "C" void jt_acl_ascendc_set_enabled(int on)
{
    jittor::use_acl_ascendc_fusion = on;
}

extern "C" int jt_acl_ascendc_enabled()
{
    return jittor::use_acl_ascendc_fusion;
}

extern "C" int64_t jt_acl_ascendc_fused_count()
{
    return (int64_t)jittor::acl_ascendc_fused_count();
}

extern "C" int64_t jt_acl_ascendc_fused_node_count()
{
    return (int64_t)jittor::acl_ascendc_fused_node_count();
}

extern "C" const char *jt_acl_ascendc_reject_report()
{
    static std::string buffer;
    buffer = jittor::acl_ascendc_reject_report();
    return buffer.c_str();
}
