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
// A reduction then ends with every thread adding its private partial sum
// straight into the output element:
//
//     float tmp0 = 0;
//     for (id3 = tid1; id3 < range23; id3 += tnum1) tmp0 += xp[...];
//     atomicAdd(&(yp[yid]), tmp0);
//
// The threads cooperating on one output are consecutive, so a whole warp
// usually shares `yid` and issues 32 atomics to the same address. Reducing
// inside the warp first leaves one atomic per warp. Measured on an RTX 4090
// with the shapes a diffusers UNet backward produces, that is 2.0x to 6.5x on
// the reduction itself ([8,384,32,32] over the spatial dims: 21.1us -> 8.8us;
// [8,128,64,64]: 49.4us -> 7.6us).
//
// Whether a warp really shares the address depends on the thread decomposition
// the parallel pass chose, so the emitted code checks it at run time instead of
// assuming it: the fast path is taken only when the warp is whole and every
// lane agrees on the index. Both are warp-uniform conditions, so the branch
// never splits the warp, and the fallback is the original statement.
//
// The rewrite changes the summation order, which for floating point changes the
// last bits. Atomics have no defined order to begin with, so this replaces one
// unspecified order with another -- it does not make a defined result differ.
static bool is_identifier(const string& s) {
    if (s.empty()) return false;
    if (!(isalpha(s[0]) || s[0] == '_')) return false;
    for (char c : s)
        if (!(isalnum(c) || c == '_')) return false;
    return true;
}

// Types __shfl_down_sync has an overload for (float16/bfloat16 shuffle in float).
static bool shuffleable(NanoString dtype) {
    return dtype == ns_float32 || dtype == ns_float64
        || dtype == ns_float16 || dtype == ns_bfloat16
        || dtype == ns_int32 || dtype == ns_int64
        || dtype == ns_uint32 || dtype == ns_uint64;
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
        if (no_warp_reduce && !has_direct) return;
        auto& code = i->attrs[kir::code];
        if (!startswith(code, "atomicAdd")) return;
        // Someone upstream already decided which thread writes. SharedReducePass
        // folds the reduction across the block and leaves
        // "if (threadIdx.x == 0) atomicAdd(...)"; that atomic runs with a single
        // active lane, so __activemask() never equals the full mask and the
        // shuffle path below can never be taken -- every instruction it adds is
        // dead. Measured on an RTX 4090 with para_opt_level=4, emitting it anyway
        // costs 1.3-1.9us per reduce kernel on the shapes in
        // tests/backends/cuda/test_shared_reduce.py.
        if (i->father && i->father->type == KernelIRType::branch) return;
        auto src = expr::make(code);
        vector<unique_ptr<expr::Expr>> results;
        // The reduction emits &(yp[yid]); accept the unparenthesised form too.
        auto target = expr::make("atomicAdd(&(x[y]), z)");
        if (!expr::match(src.get(), target.get(), {"x", "y", "z"}, {}, results)) {
            results.clear();
            target = expr::make("atomicAdd(&x[y], z)");
            if (!expr::match(src.get(), target.get(), {"x", "y", "z"}, {}, results))
                return;
        }
        string pointer = results.at(0)->to_string(true);
        string index = results.at(1)->to_string(true);
        string value = results.at(2)->to_string(true);
        // Both are read twice by the emitted code, so they must be plain
        // locals: re-evaluating an expression could repeat a side effect.
        if (!is_identifier(index) || !is_identifier(value)) return;
        if (!is_identifier(pointer) || pointer.back() != 'p') return;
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
            return;
        }
        // A complex sum shuffles its two float parts: without the warp tree
        // every lane's partial went to the output by two float atomics, and a
        // complex64 sum of 2^20 terms was 200x less accurate than the float
        // sum of the same magnitudes (9e-6 against 4e-8).
        bool complex = var->dtype() == ns_complex64 || var->dtype() == ns_complex128;
        bool half_float = var->dtype() == ns_float16 || var->dtype() == ns_bfloat16;
        string fallback = "atomicAdd(&(" + pointer + "[" + index + "]), " + value + ");";
        string init_wr = half_float ? ("float _wr_value = float(" + value + ");") : ("auto _wr_value = " + value + ";");
        string cast_wr = half_float ? ("decltype(" + value + ")(_wr_value)") : "_wr_value";
        string body;
        string warp_direct_body;
        if (wave64 && !no_warp_reduce && (shuffleable(var->dtype()) || complex)) {
            // HIP ballots report the whole 64-bit EXEC mask. Partial waves
            // retain their original atomics; never read an inactive lane.
            // A strided group can also reduce when every lane at a fixed
            // residue modulo s targets the same address. Different residues
            // need not target different addresses: each leader uses an atomic.
            string shuffle = complex
                ? " { _wr_value.real += __shfl_down(_wr_value.real, _wr_off, 64);"
                  " _wr_value.imag += __shfl_down(_wr_value.imag, _wr_off, 64); }"
                : " _wr_value += __shfl_down(_wr_value, _wr_off, 64);";
            if (has_warp_direct) {
                warp_direct_body =
                    "{ unsigned _wr_tid = threadIdx.x + blockDim.x *"
                    " (threadIdx.y + blockDim.y * threadIdx.z);"
                    " " + init_wr +
                    " for (int _wr_off = 32; _wr_off > 0; _wr_off >>= 1)"
                    + shuffle +
                    " if ((_wr_tid & 63) == 0)"
                    " " + pointer + "[" + index + "] = " + cast_wr + "; }";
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
                " if (_wr_lane < (unsigned)_wr_s) atomicAdd(&(" + pointer + "[" + index + "]), " + cast_wr + ");"
                " } else " + fallback + " }";
        } else if (!no_warp_reduce && (shuffleable(var->dtype()) || complex)) {
            string shuffle = complex
                ? " { _wr_value.real += __shfl_down_sync(_wr_mask, _wr_value.real, _wr_off);"
                  " _wr_value.imag += __shfl_down_sync(_wr_mask, _wr_value.imag, _wr_off); }"
                : " _wr_value += __shfl_down_sync(_wr_mask, _wr_value, _wr_off);";
            string full_shuffle = complex
                ? " { _wr_value.real += __shfl_down_sync(0xffffffffu, _wr_value.real, _wr_off);"
                  " _wr_value.imag += __shfl_down_sync(0xffffffffu, _wr_value.imag, _wr_off); }"
                : " _wr_value += __shfl_down_sync(0xffffffffu, _wr_value, _wr_off);";
            string strided_shuffle = complex
                ? " { auto _wr_pr = __shfl_down_sync(_wr_mask, _wr_value.real, _wr_off);"
                  " auto _wr_pi = __shfl_down_sync(_wr_mask, _wr_value.imag, _wr_off);"
                  " if (_wr_strided && _wr_off >= _wr_s) { _wr_value.real += _wr_pr; _wr_value.imag += _wr_pi; } }"
                : " { auto _wr_pv = __shfl_down_sync(_wr_mask, _wr_value, _wr_off);"
                  " if (_wr_strided && _wr_off >= _wr_s) _wr_value += _wr_pv; }";
            if (has_warp_direct) {
                warp_direct_body =
                    "{ unsigned _wr_tid = threadIdx.x + blockDim.x *"
                    " (threadIdx.y + blockDim.y * threadIdx.z);"
                    " " + init_wr +
                    " for (int _wr_off = 16; _wr_off > 0; _wr_off >>= 1)"
                    + full_shuffle +
                    " if ((_wr_tid & 31) == 0)"
                    " " + pointer + "[" + index + "] = " + cast_wr + "; }";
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
                " atomicAdd(&(" + pointer + "[" + index + "]), " + cast_wr + ");"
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
                " atomicAdd(&(" + pointer + "[" + index + "]), " + cast_wr + ");"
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
            code = "if (" + tnum_var + "==1) { " + pointer + "[" + index + "]=" + value
                + "; } else if (" + wtnum_var + "==" + S(policy.warp_shuffle_width) + ") " + warp_direct_body + " else " + body;
        } else if (has_direct) {
            string tnum_var = i->attrs[kir::direct_store_tnum];
            code = "if (" + tnum_var + "==1) { " + pointer + "[" + index + "]=" + value + "; } else " + body;
        } else {
            code = body;
        }
        LOGvvvv << "warp reduce" << pointer << index;
    });
}

} // jittor
