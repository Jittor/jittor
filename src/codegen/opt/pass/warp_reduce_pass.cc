// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "codegen/opt/expr.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/warp_reduce_pass.h"
#include "utils/str_utils.h"
#include "runtime/backend.h"

namespace jittor {

// This is the default CUDA path below para_opt_level 4, and the fallback when
// SharedReducePass cannot rewrite a kernel or use_shared_reduce=0 asks for it.
// A reduction then ends with every thread combining its private partial
// straight into the output element:
//
//     float tmp0 = 0;
//     for (id3 = tid1; id3 < range23; id3 += tnum1) tmp0 += xp[...];
//     atomicAdd(&(yp[yid]), tmp0);
//
// The threads cooperating on one output are consecutive, so a whole warp
// usually shares `yid` and issues 32 atomics to the same address. Reducing
// inside the warp first leaves one atomic per warp (and for top-level 1D full
// reductions, one atomic per block via a 32-slot shared-memory warp fold).
//
// Whether a warp really shares the address depends on the thread decomposition
// the parallel pass chose, so the emitted code checks it at run time instead of
// assuming it: the fast path is taken only when the warp is whole and every
// lane agrees on the index. Both are warp-uniform conditions, so the branch
// never splits the warp, and the fallback is the original statement.
//
// The rewrite changes the accumulation order, which for floating point changes
// the last bits. Atomics have no defined order to begin with, so this replaces
// one unspecified order with another -- it does not make a defined result differ.
static bool is_identifier(const string& s) {
    if (s.empty()) return false;
    if (!(isalpha((unsigned char)s[0]) || s[0] == '_')) return false;
    for (char c : s)
        if (!(isalnum((unsigned char)c) || c == '_')) return false;
    return true;
}

// Types __shfl_down_sync has an overload for (float16/bfloat16 shuffle in float).
static bool shuffleable(NanoString dtype) {
    return dtype == ns_float32 || dtype == ns_float64
        || dtype == ns_float16 || dtype == ns_bfloat16
        || dtype == ns_int32 || dtype == ns_int64
        || dtype == ns_uint32 || dtype == ns_uint64;
}

static bool int_shuffleable(NanoString dtype) {
    return dtype == ns_int32 || dtype == ns_int64
        || dtype == ns_uint32 || dtype == ns_uint64;
}

static bool is_known_scalar_cast_type(const string& t) {
    return t == "float32" || t == "float64" || t == "float16" || t == "bfloat16"
        || t == "int32" || t == "int64" || t == "uint32" || t == "uint64"
        || t == "int16" || t == "uint16" || t == "int8" || t == "uint8"
        || t == "bool" || t == "float" || t == "double" || t == "int";
}

enum class WarpReduceOp { None, Add, Mul, Max, Min, And, Or, Xor };

static WarpReduceOp detect_atomic_op(const string& code, string& fn_name) {
    if (startswith(code, "atomicAdd(")) { fn_name = "atomicAdd"; return WarpReduceOp::Add; }
    if (startswith(code, "cuda_atomic_mul(")) { fn_name = "cuda_atomic_mul"; return WarpReduceOp::Mul; }
    // Exact prefix with "(" so cuda_atomic_max_rmw / cuda_atomic_min_rmw are excluded.
    if (startswith(code, "cuda_atomic_max(")) { fn_name = "cuda_atomic_max"; return WarpReduceOp::Max; }
    if (startswith(code, "cuda_atomic_min(")) { fn_name = "cuda_atomic_min"; return WarpReduceOp::Min; }
    if (startswith(code, "atomicAnd(")) { fn_name = "atomicAnd"; return WarpReduceOp::And; }
    if (startswith(code, "atomicOr(")) { fn_name = "atomicOr"; return WarpReduceOp::Or; }
    if (startswith(code, "atomicXor(")) { fn_name = "atomicXor"; return WarpReduceOp::Xor; }
    return WarpReduceOp::None;
}

static bool op_supports_dtype(WarpReduceOp op_kind, NanoString dtype) {
    switch (op_kind) {
        case WarpReduceOp::Add:
            return shuffleable(dtype) || dtype == ns_complex64 || dtype == ns_complex128;
        case WarpReduceOp::Mul:
        case WarpReduceOp::Max:
        case WarpReduceOp::Min:
            return shuffleable(dtype);
        case WarpReduceOp::And:
        case WarpReduceOp::Or:
        case WarpReduceOp::Xor:
            return int_shuffleable(dtype);
        default:
            return false;
    }
}

static string combine_scalar(WarpReduceOp op_kind, bool is_float, const string& lhs, const string& rhs) {
    switch (op_kind) {
        case WarpReduceOp::Add: return lhs + " += " + rhs + ";";
        case WarpReduceOp::Mul: return lhs + " *= " + rhs + ";";
        case WarpReduceOp::Max:
            if (is_float)
                return lhs + " = (" + lhs + " != " + lhs + " ? " + lhs
                    + " : (" + rhs + " != " + rhs + " ? " + rhs
                    + " : (" + lhs + " > " + rhs + " ? " + lhs + " : " + rhs + ")));";
            return lhs + " = (" + lhs + " > " + rhs + " ? " + lhs + " : " + rhs + ");";
        case WarpReduceOp::Min:
            if (is_float)
                return lhs + " = (" + lhs + " != " + lhs + " ? " + lhs
                    + " : (" + rhs + " != " + rhs + " ? " + rhs
                    + " : (" + lhs + " < " + rhs + " ? " + lhs + " : " + rhs + ")));";
            return lhs + " = (" + lhs + " < " + rhs + " ? " + lhs + " : " + rhs + ");";
        case WarpReduceOp::And: return lhs + " &= " + rhs + ";";
        case WarpReduceOp::Or: return lhs + " |= " + rhs + ";";
        case WarpReduceOp::Xor: return lhs + " ^= " + rhs + ";";
        default: return "";
    }
}

void WarpReducePass::run() {
    if (!op->executes_on_accelerator()) return;
    const auto& policy = backend_ops(op->execution_backend()).execution;
    const bool wave64 = op->execution_backend() == BackendId::Rocm && policy.warp_shuffle_width == 64;
    if (!policy.supports_generated_device_kernels || (!wave64 && policy.warp_shuffle_width != 32)) return;
    bool no_warp_reduce = op->get_loop_option("no_warp_reduce");
    ir->dfs([&](unique_ptr<KernelIR>& i) {
        if (!i->has_attr(kir::code)) return;
        bool has_direct = i->has_attr(kir::direct_store_tnum);
        bool has_warp_direct = !no_warp_reduce && i->has_attr(kir::warp_direct_tnum);
        bool has_block_1d = !no_warp_reduce && !wave64 && i->has_attr(kir::block_reduce_1d);
        if (no_warp_reduce && !has_direct) return;
        auto& code = i->attrs[kir::code];
        string atomic_fn;
        WarpReduceOp op_kind = detect_atomic_op(code, atomic_fn);
        if (op_kind == WarpReduceOp::None) return;
        // Someone upstream already decided which thread writes. SharedReducePass
        // folds the reduction across the block and leaves
        // "if (threadIdx.x == 0) atomicAdd(...)"; that atomic runs with a single
        // active lane, so __activemask() never equals the full mask and the
        // shuffle path below can never be taken -- every instruction it adds is
        // dead. Measured on an RTX 4090 with para_opt_level=4, emitting it anyway
        // costs 1.3-1.9us per reduce kernel on the shapes in
        // tests/backends/cuda/test_shared_reduce.py.
        if (i->father && i->father->type == KernelIRType::branch) return;
        // Parse `fn(&(ptr[idx]), arg);` or `fn(&ptr[idx], arg);` where `arg`
        // is either a plain identifier `z` or a scalar cast `T(z)` (emitted by
        // AtomicTunerPass for cuda_atomic_max/min).
        string pointer, index, value, cast_type;
        auto parse_atomic_stmt = [&]() -> bool {
            string s = strip(code);
            if (!s.empty() && s.back() == ';') s.pop_back();
            s = strip(s);
            const string prefix = atomic_fn + "(";
            if (!startswith(s, prefix) || s.empty() || s.back() != ')') return false;
            string inner = strip(s.substr(prefix.size(), s.size() - prefix.size() - 1));
            int depth = 0;
            size_t comma = string::npos;
            for (size_t k = 0; k < inner.size(); ++k) {
                char ch = inner[k];
                if (ch == '(' || ch == '[') ++depth;
                else if (ch == ')' || ch == ']') --depth;
                else if (ch == ',' && depth == 0) {
                    if (comma != string::npos) return false;
                    comma = k;
                }
            }
            if (comma == string::npos) return false;
            string addr = strip(inner.substr(0, comma));
            string arg = strip(inner.substr(comma + 1));
            if (addr.empty() || addr[0] != '&') return false;
            addr = strip(addr.substr(1));
            while (addr.size() >= 2 && addr.front() == '(' && addr.back() == ')') {
                int d = 0;
                bool wrapped = true;
                for (size_t k = 0; k + 1 < addr.size(); ++k) {
                    if (addr[k] == '(') ++d;
                    else if (addr[k] == ')' && --d == 0) { wrapped = false; break; }
                }
                if (!wrapped) break;
                addr = strip(addr.substr(1, addr.size() - 2));
            }
            auto lb = addr.find('[');
            if (lb == string::npos || addr.back() != ']') return false;
            pointer = strip(addr.substr(0, lb));
            index = strip(addr.substr(lb + 1, addr.size() - lb - 2));
            if (!is_identifier(pointer) || pointer.back() != 'p' || !is_identifier(index))
                return false;
            while (arg.size() >= 2 && arg.front() == '(' && arg.back() == ')') {
                int d = 0;
                bool wrapped = true;
                for (size_t k = 0; k + 1 < arg.size(); ++k) {
                    if (arg[k] == '(') ++d;
                    else if (arg[k] == ')' && --d == 0) { wrapped = false; break; }
                }
                if (!wrapped) break;
                arg = strip(arg.substr(1, arg.size() - 2));
            }
            if (is_identifier(arg)) {
                cast_type.clear();
                value = arg;
                return true;
            }
            auto lp = arg.find('(');
            if (lp != string::npos && arg.back() == ')') {
                string t = strip(arg.substr(0, lp));
                string z = strip(arg.substr(lp + 1, arg.size() - lp - 2));
                if (is_known_scalar_cast_type(t) && is_identifier(z)) {
                    cast_type = t;
                    value = z;
                    return true;
                }
            }
            return false;
        };
        if (!parse_atomic_stmt()) {
            // If AtomicTunerPass tagged direct/warp_direct, it may have skipped
            // the output init kernel assuming WarpReducePass emits the direct store.
            ASSERT(!has_direct && !has_warp_direct)
                << "WarpReducePass failed to parse direct-store atomic:" << code;
            return;
        }
        // Resolve the output var to check its type. A failure here only means
        // this statement is left alone; unlike a correctness pass, declining to
        // optimize is a valid outcome.
        uint op_id, opvar_id;
        Op* vop;
        Var* var;
        try {
            pm->oc->get_op_var_by_name(pointer.substr(0, pointer.size()-1),
                                       op_id, opvar_id, vop, var);
        } catch (const std::exception&) {
            ASSERT(!has_direct && !has_warp_direct)
                << "WarpReducePass failed to resolve direct-store output var:" << pointer;
            return;
        }
        bool complex = var->dtype() == ns_complex64 || var->dtype() == ns_complex128;
        bool half_float = var->dtype() == ns_float16 || var->dtype() == ns_bfloat16;
        bool is_float_val = var->dtype().is_float();
        auto wrap_arg = [&](const string& expr) -> string {
            return cast_type.empty() ? expr : (cast_type + "(" + expr + ")");
        };
        string fallback = atomic_fn + "(&(" + pointer + "[" + index + "]), " + wrap_arg(value) + ");";
        string init_wr = half_float ? ("float _wr_value = float(" + value + ");") : ("auto _wr_value = " + value + ";");
        string cast_wr = half_float
            ? (cast_type.empty() ? ("decltype(" + value + ")(_wr_value)") : (cast_type + "(_wr_value)"))
            : wrap_arg("_wr_value");
        string store_wr = cast_type.empty()
            ? (half_float ? ("decltype(" + value + ")(_wr_value)") : "_wr_value")
            : (cast_type + "(_wr_value)");
        string atomic_wr = atomic_fn + "(&(" + pointer + "[" + index + "]), " + cast_wr + ");";
        bool supported = op_supports_dtype(op_kind, var->dtype());
        ASSERT(!has_warp_direct || supported)
            << "WarpReducePass cannot emit warp_direct for unsupported op/dtype:" << code;
        string body;
        string warp_direct_body;
        if (wave64 && !no_warp_reduce && supported) {
            // HIP ballots report the whole 64-bit EXEC mask. Partial waves
            // retain their original atomics; never read an inactive lane.
            // A strided group can also reduce when every lane at a fixed
            // residue modulo s targets the same address. Different residues
            // need not target different addresses: each leader uses an atomic.
            string shuffle = complex
                ? " { _wr_value.real += __shfl_down(_wr_value.real, _wr_off, 64);"
                  " _wr_value.imag += __shfl_down(_wr_value.imag, _wr_off, 64); }"
                : (" { auto _wr_other = __shfl_down(_wr_value, _wr_off, 64); "
                   + combine_scalar(op_kind, is_float_val, "_wr_value", "_wr_other") + " }");
            if (has_warp_direct) {
                warp_direct_body =
                    "{ unsigned _wr_tid = threadIdx.x + blockDim.x *"
                    " (threadIdx.y + blockDim.y * threadIdx.z);"
                    " " + init_wr +
                    " for (int _wr_off = 32; _wr_off > 0; _wr_off >>= 1)"
                    + shuffle +
                    " if ((_wr_tid & 63) == 0)"
                    " " + pointer + "[" + index + "] = " + store_wr + "; }";
            }
            body = "{ unsigned _wr_lane = (threadIdx.x + blockDim.x *"
                " (threadIdx.y + blockDim.y * threadIdx.z)) & 63u;"
                " if (__ballot(1) == 0xffffffffffffffffULL) {"
                " int _wr_s = 64;"
                " for (int _wr_step = 32; _wr_step > 0; _wr_step >>= 1) {"
                " if (!__all(" + index + " == __shfl_xor(" + index + ", _wr_step, 64))) break;"
                " _wr_s = _wr_step; }"
                " " + init_wr +
                " for (int _wr_off = 32; _wr_off >= _wr_s; _wr_off >>= 1)" + shuffle +
                " if (_wr_lane < (unsigned)_wr_s) " + atomic_wr +
                " } else " + fallback + " }";
        } else if (!no_warp_reduce && supported && has_block_1d && !complex) {
            // Top-level 1D full reduction: every thread in the power-of-two
            // CUDA block reaches this flush unconditionally with the same
            // output index. Fold across all warps in the block via a 32-entry
            // shared-memory buffer so only one global atomic is issued per block.
            string full_step = " { auto _wr_other = __shfl_down_sync(0xffffffffu, _wr_value, _wr_off); "
                + combine_scalar(op_kind, is_float_val, "_wr_value", "_wr_other") + " }";
            string block_step = " { auto _wr_other = __shfl_down_sync(0xffffffffu, _wr_value, _wr_off);"
                " if (_wr_lane + (unsigned)_wr_off < _wr_nwarps) { "
                + combine_scalar(op_kind, is_float_val, "_wr_value", "_wr_other") + " } }";
            body =
                "{ if (blockDim.x >= 32u && (blockDim.x & 31u) == 0u"
                " && blockDim.y == 1u && blockDim.z == 1u && (blockDim.x >> 5) <= 32u) {"
                " " + init_wr +
                " __shared__ decltype(_wr_value) _wr_smem[32];"
                " unsigned _wr_lane = threadIdx.x & 31u;"
                " unsigned _wr_warp = threadIdx.x >> 5;"
                " for (int _wr_off = 16; _wr_off > 0; _wr_off >>= 1)" + full_step +
                " unsigned _wr_nwarps = blockDim.x >> 5;"
                " if (_wr_nwarps == 1u) {"
                " if (_wr_lane == 0u) " + atomic_wr +
                " } else {"
                " if (_wr_lane == 0u) _wr_smem[_wr_warp] = _wr_value;"
                " __syncthreads();"
                " if (_wr_warp == 0u) {"
                " if (_wr_lane < _wr_nwarps) _wr_value = _wr_smem[_wr_lane];"
                " for (int _wr_off = 16; _wr_off > 0; _wr_off >>= 1)" + block_step +
                " if (_wr_lane == 0u) " + atomic_wr +
                " }"
                " __syncthreads();"
                " } } else { " + fallback + " } }";
        } else if (!no_warp_reduce && supported) {
            string shuffle = complex
                ? " { _wr_value.real += __shfl_down_sync(_wr_mask, _wr_value.real, _wr_off);"
                  " _wr_value.imag += __shfl_down_sync(_wr_mask, _wr_value.imag, _wr_off); }"
                : (" { auto _wr_other = __shfl_down_sync(_wr_mask, _wr_value, _wr_off); "
                   + combine_scalar(op_kind, is_float_val, "_wr_value", "_wr_other") + " }");
            string full_shuffle = complex
                ? " { _wr_value.real += __shfl_down_sync(0xffffffffu, _wr_value.real, _wr_off);"
                  " _wr_value.imag += __shfl_down_sync(0xffffffffu, _wr_value.imag, _wr_off); }"
                : (" { auto _wr_other = __shfl_down_sync(0xffffffffu, _wr_value, _wr_off); "
                   + combine_scalar(op_kind, is_float_val, "_wr_value", "_wr_other") + " }");
            string strided_shuffle = complex
                ? " { auto _wr_pr = __shfl_down_sync(_wr_mask, _wr_value.real, _wr_off);"
                  " auto _wr_pi = __shfl_down_sync(_wr_mask, _wr_value.imag, _wr_off);"
                  " if (_wr_strided && _wr_off >= _wr_s) { _wr_value.real += _wr_pr; _wr_value.imag += _wr_pi; } }"
                : (" { auto _wr_pv = __shfl_down_sync(_wr_mask, _wr_value, _wr_off);"
                   " if (_wr_strided && _wr_off >= _wr_s) { "
                   + combine_scalar(op_kind, is_float_val, "_wr_value", "_wr_pv") + " } }");
            if (has_warp_direct) {
                warp_direct_body =
                    "{ unsigned _wr_tid = threadIdx.x + blockDim.x *"
                    " (threadIdx.y + blockDim.y * threadIdx.z);"
                    " " + init_wr +
                    " for (int _wr_off = 16; _wr_off > 0; _wr_off >>= 1)"
                    + full_shuffle +
                    " if ((_wr_tid & 31) == 0)"
                    " " + pointer + "[" + index + "] = " + store_wr + "; }";
            }
            body =
                "{ auto _wr_mask = __activemask();"
                // A lane is its linear thread index modulo 32; blockDim.x alone
                // only says so for a one-dimensional block. The parallel pass
                // emits one today, but the leader test should not depend on that.
                " unsigned _wr_tid = threadIdx.x + blockDim.x *"
                " (threadIdx.y + blockDim.y * threadIdx.z);"
                " " + init_wr +
                " if (_wr_mask == 0xffffffffu && __all_sync(_wr_mask,"
                " " + index + " == __shfl_sync(_wr_mask, " + index + ", 0))) {"
                " for (int _wr_off = 16; _wr_off > 0; _wr_off >>= 1)"
                + shuffle +
                " if ((_wr_tid & 31) == 0)"
                " " + atomic_wr +
                " }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700\n"
                " else {"
                " unsigned _wr_peers = __match_any_sync(_wr_mask, (unsigned long long)(" + index + "));"
                " unsigned _wr_lane = _wr_tid & 31u;"
                " unsigned _wr_leader = (unsigned)(__ffs(_wr_peers) - 1);"
                " unsigned _wr_rest = _wr_peers ^ (1u << _wr_leader);"
                " int _wr_s = _wr_rest ? (__ffs(_wr_rest) - 1 - (int)_wr_leader) : 0;"
                " unsigned _wr_expect = _wr_s == 1 ? 0xffffffffu"
                " : _wr_s == 2 ? 0x55555555u"
                " : _wr_s == 4 ? 0x11111111u"
                " : _wr_s == 8 ? 0x01010101u"
                " : _wr_s == 16 ? 0x00010001u : 0u;"
                " bool _wr_strided = (_wr_expect != 0u) && (_wr_leader < (unsigned)_wr_s)"
                " && (_wr_peers == (_wr_expect << _wr_leader));"
                " if (__any_sync(_wr_mask, _wr_strided)) {"
                " for (int _wr_off = 16; _wr_off > 0; _wr_off >>= 1)"
                + strided_shuffle +
                " }"
                " if (_wr_strided) {"
                " if (_wr_lane == _wr_leader)"
                " " + atomic_wr +
                " } else " + fallback +
                " }\n#else\n"
                " else " + fallback +
                "\n#endif\n }";
        } else if (has_direct) {
            body = "{ " + fallback + " }";
        } else {
            return;
        }
        if (has_direct && !warp_direct_body.empty()) {
            string tnum_var = i->attrs[kir::direct_store_tnum];
            string wtnum_var = i->attrs[kir::warp_direct_tnum];
            code = "if (" + tnum_var + "==1) { " + pointer + "[" + index + "]=" + wrap_arg(value)
                + "; } else if (" + wtnum_var + "==" + S(policy.warp_shuffle_width) + ") " + warp_direct_body + " else " + body;
        } else if (has_direct) {
            string tnum_var = i->attrs[kir::direct_store_tnum];
            code = "if (" + tnum_var + "==1) { " + pointer + "[" + index + "]=" + wrap_arg(value) + "; } else " + body;
        } else {
            code = body;
        }
        LOGvvvv << "warp reduce" << pointer << index;
    });
}

} // jittor
