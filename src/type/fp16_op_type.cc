// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/common.h"
#include "runtime/device_state.h"
#include "utils/str_utils.h"
#include "ops/op_register.h"
#include "codegen/op_compiler.h"

namespace jittor {


extern unordered_map<string,string> common_op_type_cuda_map;

struct FP16OpType : OpByType {
    FP16OpType() {
        types = {
            "float16",
            "bfloat16",
        };
    }

    string expand_op(const vector<string>& args, bool is_cuda) {
        bool found_fp16 = 0;
        bool found_bf16 = 0;
        for (int i=1; i<args.size(); i+=2) {
            if (types.count(args[i]))
                found_fp16 = 1;
            if (args[i] == "bfloat16")
                found_bf16 = 1;
        }
        if (!found_fp16) return "";
        if (args.size() >= 4 && args[0] == "cast" && args[1] == "uint8" &&
                (args[3] == "float16" || args[3] == "bfloat16")) {
            return format("((uint8)(int64)(float32($2)))", args);
        }
#ifdef IS_ROCM
        const bool rocm_bf16 = is_cuda && found_bf16;
#else
        const bool rocm_bf16 = false;
#endif
        static unordered_map<string,string> cuda_map = {
            {"logical_not", "(!($2))"},
            {"bitwise_not", "(~($2))"},
            {"negative", "(-($2))"},
            {"abs", "::__habs($2)"},
            {"conj", "($2)"},   // conj(real) is identity (torch parity)
            {"log", "::hlog(($1)($2))"},
            {"log1p", "(($1)::log1pf(float32($2)))"},
            {"log2", "(($1)::log2f(float32($2)))"},
            {"exp", "::hexp(($1)($2))"},
            {"expm1", "(($1)::expm1f(float32($2)))"},
            {"exp2", "(($1)::exp2f(float32($2)))"},
            {"sqrt", "::hsqrt(($1)($2))"},
            {"rsqrt", "(($1)::rsqrtf(float32($2)))"},
            // half-to-even, matching numpy/torch and the float32/float64
            // tables. float16 and bfloat16 both widen losslessly to float,
            // so the float spelling is the right one here.
            {"round", "(($1) ::rintf(($2)))"},
            {"floor", "(($1) ::floorf(($2)))"},
            {"ceil", "(($1) ::ceilf(($2)))"},
            {"trunc", "(($1) ::truncf(float32($2)))"},
            {"sign", "(($1) jittor::_sign(float32($2)))"},
            {"round_int", "(($1) ::roundf(($2)))"},
            {"floor_int", "(($1) ::floorf(($2)))"},
            {"ceil_int", "(($1) ::ceilf(($2)))"},
            {"sin", "(($1) ::sinf(($2)))"},
            {"asin", "(($1) ::asinf(($2)))"},
            {"sinh", "(($1) ::sinhf(($2)))"},
            {"asinh", "(($1) ::asinhf(($2)))"},
            {"cos", "(($1) ::cosf(($2)))"},
            {"acos", "(($1) ::acosf(($2)))"},
            {"cosh", "(($1) ::coshf(($2)))"},
            {"acosh", "(($1) ::acoshf(($2)))"},
            {"tan", "(($1) ::tanf(($2)))"},
            {"atan", "(($1) ::atanf(($2)))"},
            {"tanh", "(($1) ::tanhf(($2)))"},
            {"atanh", "(($1) ::atanhf(($2)))"},
            {"sigmoid", "(($1) (1.0f/(1.0f+::expf(-(float)($2)))))"},
            {"relu", "((($1)($2)<($1)(0.0f))?($1)(0.0f):($1)($2))"},
            {"erf", "(($1) ::erff(($2)))"},
            {"erfinv", "(($1) ::erfinvf(($1)($2)))"},
            {"cast", "(($1)($2))"},
            // pow dispatches to the jittor::pow(float16/bfloat16) helper in
            // type/fp16_compute.h, which is sign-aware for negative bases.
            {"pow", "::pow(($2),($4))"},
            {"maximum", "::max($1($2), $1($4))"},
            {"minimum", "::min($1($2), $1($4))"},
            // Half operands go through the float32 divmod
            // (type/floor_divide_compute.h), then round once to half.
            {"mod", "$1(jittor::_floor_mod_float((float)($2), (float)($4)))"},
            {"fmod", "$1(jittor::_fmod_ieee((float)($2), (float)($4)))"},
            {"floor_divide", "$1(jittor::_floor_divide_float((float)($2), (float)($4)))"},
            {"atan2", "(($1)::atan2f(float32($2),float32($4)))"},
            {"hypot", "(($1)jittor::_hypot(float32($2),float32($4)))"},
            {"copysign", "(($1)::copysignf(float32($2),float32($4)))"},
            {"logaddexp", "(($1)jittor::_logaddexp(float32($2),float32($4)))"},
            {"xlogy", "(($1)jittor::_xlogy(float32($2),float32($4)))"},
            {"init_maximum", "::numeric_min<float>()"},
            {"init_minimum", "::numeric_max<float>()"},
            {"equal", "(($2)==($4))"},
        };

        static unordered_map<string,string> cpu_map = {
            {"logical_not", "(!($2))"},
            {"bitwise_not", "(~($2))"},
            {"negative", "(-($2))"},
            {"abs", "std::abs($2)"},
            {"conj", "($2)"},   // conj(real) is identity (torch parity)
            {"log", "std::log(($1)($2))"},
            {"log1p", "(($1)std::log1p(float32($2)))"},
            {"log2", "(($1)std::log2(float32($2)))"},
            {"exp", "std::exp(($1)($2))"},
            {"expm1", "(($1)std::expm1(float32($2)))"},
            {"exp2", "(($1)std::exp2(float32($2)))"},
            {"sqrt", "std::sqrt(($1)($2))"},
            {"rsqrt", "(($1)(1.0f/std::sqrt(float32($2))))"},
            {"round", "(($1)std::nearbyint(($2)))"},
            {"floor", "(($1)std::floor(($2)))"},
            {"ceil", "(($1)std::ceil(($2)))"},
            {"trunc", "(($1)std::trunc(float32($2)))"},
            {"sign", "(($1)jittor::_sign(float32($2)))"},
            {"round_int", "(($1)std::round(($2)))"},
            {"floor_int", "(($1)std::floor(($2)))"},
            {"ceil_int", "(($1)std::ceil(($2)))"},
            {"sin", "(($1) std::sin(($2)))"},
            {"asin", "(($1) std::asin(($2)))"},
            {"sinh", "(($1) std::sinh(($2)))"},
            {"asinh", "(($1) std::asinh(($2)))"},
            {"cos", "(($1) std::cos(($2)))"},
            {"acos", "(($1) std::acos(($2)))"},
            {"cosh", "(($1) std::cosh(($2)))"},
            {"acosh", "(($1) std::acosh(($2)))"},
            {"tan", "(($1) std::tan(($2)))"},
            {"atan", "(($1) std::atan(($2)))"},
            {"tanh", "(($1) std::tanh(($2)))"},
            {"atanh", "(($1) std::atanh(($2)))"},
            {"sigmoid", "(($1) (1.0f/(1.0f+std::exp(-float32($2)))))"},
            {"relu", "((($1)($2)<($1)(0.0f))?($1)(0.0f):($1)($2))"},
            {"erf", "(($1) std::erf(($2)))"},
            {"erfinv", "(jittor::_erfinv($2))"},
            {"cast", "(($1)($2))"},
            {"pow", "jittor::_cpu_pow_as<$1>(($2),($4))"},
            // `jittor::_max`/`_min`, not `std::max`/`std::min`: the same
            // NumPy/torch NaN rule the float32 table uses. `std::max(a, b)` is
            // `a < b ? b : a`, so every comparison against a NaN is false and
            // it returns whichever operand was written first -- `maximum(nan,
            // 5)` was NaN and `maximum(5, nan)` was 5, where torch 2.13
            // answers NaN both ways at every dtype, and a half `x.max()` over
            // a Var containing a NaN dropped it entirely because the
            // accumulator is always the first operand. See the note on
            // `jittor::max(float16, float16)` in `type/fp16_compute.h`.
            {"maximum", "jittor::_max<float32>(float32($2), float32($4))"},
            {"minimum", "jittor::_min<float32>(float32($2), float32($4))"},
            {"mod", "$1(jittor::_floor_mod_float((float)($2), (float)($4)))"},
            {"fmod", "$1(jittor::_fmod_ieee((float)($2), (float)($4)))"},
            {"floor_divide", "$1(jittor::_floor_divide_float((float)($2), (float)($4)))"},
            {"atan2", "@if(@strcmp($1,float64)==0,std::atan2((double)($2),(double)($4)),(($1)std::atan2(float32($2),float32($4))))"},
            {"hypot", "@if(@strcmp($1,float64)==0,jittor::_hypot((double)($2),(double)($4)),(($1)jittor::_hypot(float32($2),float32($4))))"},
            {"copysign", "@if(@strcmp($1,float64)==0,std::copysign((double)($2),(double)($4)),(($1)std::copysign(float32($2),float32($4))))"},
            {"logaddexp", "@if(@strcmp($1,float64)==0,jittor::_logaddexp((double)($2),(double)($4)),(($1)jittor::_logaddexp(float32($2),float32($4))))"},
            {"xlogy", "@if(@strcmp($1,float64)==0,jittor::_xlogy((double)($2),(double)($4)),(($1)jittor::_xlogy(float32($2),float32($4))))"},
            // An infinity, not a finite literal. `-32768.0f` is
            // *above* float16's lowest finite value (-65504), so `max` of a
            // tensor that is entirely -65504 -- an ordinary number, the edge of
            // the format -- answered -32768, a value that was not in its input.
            // `min` mirrored it. The rest of this table already widens to
            // float32 (see `maximum`/`minimum` above), so the float32 infinity
            // is the identity this path computes with.
            {"init_maximum", "-std::numeric_limits<float>::infinity()"},
            {"init_minimum", "std::numeric_limits<float>::infinity()"},
            {"equal", "(float($2)==float($4))"},
        };

        static unordered_map<string,string> both_map {
            {"void", "($4)"},
            {"add", "(($2)+($4))"},
            {"subtract", "(($2)-($4))"},
            {"multiply", "(($2)*($4))"},
            {"divide", "($1(($1($2))/($1($4))))"},
            // Compare through float, matching the CPU table's `equal`. jittor's
            // host half types have both a converting constructor and a
            // conversion to float, so a *mixed* comparison such as
            // `bfloat16 > int32` has two viable candidates (half-vs-half via
            // int->float->half, and the built-in float comparison via
            // half->float) and is rejected as ambiguous. Converting explicitly
            // is lossless for both half formats.
            {"less", "(float($2)<float($4))"},
            {"less_equal", "(float($2)<=float($4))"},
            {"greater", "(float($2)>float($4))"},
            {"greater_equal", "(float($2)>=float($4))"},
            {"not_equal", "(float($2)!=float($4))"},
            {"left_shift", "(($2)<<($4))"},
            {"right_shift", "(($2)>>($4))"},
            {"logical_and", "(($2)&&($4))"},
            {"logical_or", "(($2)||($4))"},
            {"logical_xor", "((bool($2))!=(bool($4)))"},
            {"bitwise_and", "(($2)&($4))"},
            {"bitwise_or", "(($2)|($4))"},
            {"bitwise_xor", "(($2)^($4))"},
            {"mean", "(($2)+($4)*($1(rcount)))"},
            {"init_void", "$1(0)"},
            {"init_add", "$1(0)"},
            {"init_multiply", "$1(1)"},
            {"init_logical_and", "true"},
            {"init_logical_or", "false"},
            {"init_logical_xor", "false"},
            {"init_bitwise_and", "$1(-1)"},
            {"init_bitwise_or", "$1(0)"},
            {"init_bitwise_xor", "$1(0)"},
            {"init_mean", "$1(0)"},
            // Widened to float inside the helper; see type/fp_class_compute.h.
            {"isnan", "jittor::_fp_isnan($2)"},
            {"isinf", "jittor::_fp_isinf($2)"},
            {"isfinite", "jittor::_fp_isfinite($2)"},
        };

        // `at`/`find`, never `operator[]` -- see the note in common_op_type.cc.
        // These tables are shared by every compile worker, and `operator[]`
        // writes to them on a miss.
        auto lookup = [](const unordered_map<string, string>& table,
                         const string& key) -> string {
            auto iter = table.find(key);
            return iter == table.end() ? string() : iter->second;
        };
        string ret;
        if (both_map.count(args.at(0)))
            ret = both_map.at(args.at(0));
        else if (is_cuda)
            ret = lookup(cuda_map, args.at(0));
        else
            ret = lookup(cpu_map, args.at(0));
        if (is_cuda) {
            const bool f64_math_binary = (args[1] == "float64") && (
                args[0] == "pow" || args[0] == "atan2" || args[0] == "hypot" ||
                args[0] == "copysign" || args[0] == "logaddexp" || args[0] == "xlogy");
            if ((args[1] == "float32" || f64_math_binary)
                    && !both_map.count(args.at(0))) {
                ret = lookup(common_op_type_cuda_map, args.at(0));
            }
            if (rocm_bf16) {
                // HIP's hlog/hexp/hsqrt/__habs are __half intrinsics, not
                // hip_bfloat16 overloads. Keep BF16 opmath in FP32.
                if (args[0] == "log") ret = "(($1)::logf(float32($2)))";
                else if (args[0] == "exp") ret = "(($1)::expf(float32($2)))";
                else if (args[0] == "sqrt") ret = "(($1)::sqrtf(float32($2)))";
                else if (args[0] == "abs") ret = "(($1)::fabsf(float32($2)))";
            }
            auto cast_arg = [&](const string& target, int i) {
                string arg = "$"+S(i-1);
                // HIP half and bfloat16 have distinct converting constructors.
                // A cross-half cast must explicitly pass through float32.
                if (rocm_bf16 && ((target == "float16" && args[i] == "bfloat16")
                        || (target == "bfloat16" && args[i] == "float16")))
                    return target+"(float32("+arg+"))";
                if (target == "float64" && (args[i] == "float16" || args[i] == "bfloat16"))
                    return target+"(float32("+arg+"))";
                return target+"("+arg+")";
            };
            // A logical operation is defined on its operands' truth value, so
            // neither the half conversion below nor a cast of the accumulator
            // is needed: `&&`/`||`/`!=` already convert both sides to bool.
            // Skipping this matters for a *bool* result (a floating-point
            // logical reduction): the loop below compares each
            // argument dtype with the result dtype and, because bool is not a
            // half type, would rewrite the bool accumulator as
            // `float16(yp)` -- which then no longer matches the reduction
            // pattern in the parallel pass.
            const bool logical_result =
                args[1] == "bool" && (args.at(0) == "logical_and" ||
                                      args.at(0) == "logical_or" ||
                                      args.at(0) == "logical_xor");
            auto is_integral_dtype = [](const string& dt) {
                return dt == "int8" || dt == "int16" || dt == "int32" || dt == "int64"
                    || dt == "uint8" || dt == "uint16" || dt == "uint32" || dt == "uint64";
            };
            const bool pow_preserve_int_exp =
                args[0] == "pow" && args.size() >= 6 && is_integral_dtype(args[5])
                && (args[1] == "float16" || args[1] == "bfloat16"
                    || args[1] == "float32" || args[1] == "float64");
            if (!logical_result) {
                if (args[1] == "float16" ||
                    args[1] == "bfloat16" ||
                    args[1] == "float32" ||
                    f64_math_binary)
                {
                    for (int i=3; i<args.size(); i+=2) {
                        if (pow_preserve_int_exp && i == 5) continue;
                        if (args[i] != args[1]) {
                            ret = replace(ret, "$"+S(i-1),
                                cast_arg(args[1], i));
                        }
                    }
                } else {
                    string target = found_bf16 ? "bfloat16" : "float16";
                    for (int i=3; i<args.size(); i+=2) {
                        if (args[i] != target) {
                            ret = replace(ret, "$"+S(i-1),
                                cast_arg(target, i));
                        }
                    }
                }
            }
        }
        auto result = format(ret, args);
        return result;
    }

    void post_pass(OpCompiler* oc) {
        string& src = oc->src;
        if (src.find("float16") == string::npos)
            return;
        int i = src.rfind("#include");
        if (i<0) i=0;
        i = src.find('\n', i) + 1;
        // `type/minmax_compute.h` goes in unconditionally beside it, because
        // `jittor::_max`/`_min` can still arrive *after* this pass has run.
        // `CommonOpType::post_pass` adds that header when it finds the name in
        // the source, which works for float32 because its own `maximum` entry
        // is spelled `jittor::_max`. This table's is `::max($1($2), $1($4))`,
        // so the name is not there yet -- and then `AtomicTunerPass`, which
        // runs later on the kernel IR, hoists the per-thread accumulator and
        // emits `tmp=jittor::_max(...)` into a translation unit that has no
        // declaration for it. Every float16/bfloat16 `max`/`min` *reduction*
        // on CUDA failed to compile with `namespace "jittor" has no member
        // "_max"`, which is why `x.max(-1)` on a half Var answered float32:
        // `reduce_dtype_infer` widened it to float32 before the kernel was
        // ever built, and the half kernel that would have been built instead
        // did not exist. The header is `#pragma once` and declares two
        // function templates.
        // Half mod/fmod/floor_divide compute in float32 through
        // type/floor_divide_compute.h (see this table's entries).
        string divmod = src.find("jittor::_f") != string::npos
            ? "#include \"type/floor_divide_compute.h\"\n" : "";
        string elem_math = ((src.find("jittor::_sign(") != string::npos ||
                             src.find("jittor::_hypot(") != string::npos ||
                             src.find("jittor::_logaddexp(") != string::npos ||
                             src.find("jittor::_xlogy(") != string::npos) &&
                            src.find("type/elem_math_compute.h") == string::npos)
            ? "#include \"type/elem_math_compute.h\"\n" : "";
        src = src.substr(0, i) + "#include \"type/fp16_compute.h\"\n"
            "#include \"type/minmax_compute.h\"\n" + divmod + elem_math +
            src.substr(i);
        return;
    }
};


static int _ = registe_op_type(new FP16OpType());

}
