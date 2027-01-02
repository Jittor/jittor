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


unordered_map<string,string> common_op_type_cuda_map = {
    {"logical_not", "(!($2))"},
    {"bitwise_not", "(~($2))"},
    {"negative", "(-($2))"},
    // `::abs` in device code resolves to the *integer* overload: the CUDA
    // headers expose `abs(int)`/`abs(long)` from <cstdlib> and nothing takes a
    // float, so a float32 argument is converted to int first and the absolute
    // value is taken of the truncated value. abs(1.7) came back as 1, abs(0.5)
    // as 0, and every weight smaller than 1 as 0 -- which is how a loaded
    // parameter's `.abs()` reported 0.0 while `.sum()` and `.numpy()` were
    // right. The log/exp/sqrt entries above already spell their float variants
    // out for the same reason; abs has to as well.
    {"abs", "@if(@strcmp($1,float32)==0,::fabsf(($2)),@if(@strcmp($1,float64)==0,::fabs(($2)),::abs(($2))))"},
    {"conj", "($2)"},   // conj(real) is identity (torch parity)
    {"log", "@if(@strcmp($1,float32)==0,::logf(($1)($2)),::log(($1)($2)))"},
    {"log1p", "@if(@strcmp($1,float32)==0,(($1)::log1pf(($1)($2))),(($1)::log1p(($1)($2))))"},
    {"log2", "@if(@strcmp($1,float32)==0,(($1)::log2f(($1)($2))),(($1)::log2(($1)($2))))"},
    {"exp", "@if(@strcmp($1,float32)==0,::expf(($1)($2)),::exp(($1)($2)))"},
    {"expm1", "@if(@strcmp($1,float32)==0,(($1)::expm1f(($1)($2))),(($1)::expm1(($1)($2))))"},
    {"exp2", "@if(@strcmp($1,float32)==0,(($1)::exp2f(($1)($2))),(($1)::exp2(($1)($2))))"},
    {"sqrt", "@if(@strcmp($1,float32)==0,::sqrtf(($1)($2)),::sqrt(($1)($2)))"},
    {"rsqrt", "@if(@strcmp($1,float32)==0,(($1)::rsqrtf(($1)($2))),(($1)::rsqrt(($1)($2))))"},
    // numpy and torch round halves to even (round(0.5)==0, round(2.5)==2);
    // ::roundf rounds halves away from zero. ::rint follows the current
    // rounding mode, which is to-nearest-even and is never changed here.
    // The width is dispatched too: the old entry was the *float* spelling,
    // so a float64 input was narrowed to float before rounding and every
    // bit past the 24th was lost (round(12345678901234.5) came back as
    // 12345679020032). Anything wider than float32 goes through ::rint.
    // Integral types are already exact integers: keep identity so int64/uint64
    // values beyond 2^53 never lose low bits via a double round-trip.
    {"round", "@if(@strcmp($1,float32)==0,(($1) ::rintf(($1)($2))),@if(@strcmp($1,float64)==0,(($1) ::rint((double)($2))),($1)($2)))"},
    {"floor", "@if(@strcmp($1,float32)==0,(($1) ::floorf(($2))),@if(@strcmp($1,float64)==0,(($1) ::floor((double)($2))),($1)($2)))"},
    {"ceil", "@if(@strcmp($1,float32)==0,(($1) ::ceilf(($2))),@if(@strcmp($1,float64)==0,(($1) ::ceil((double)($2))),($1)($2)))"},
    {"trunc", "@if(@strcmp($1,float32)==0,(($1) ::truncf(($2))),@if(@strcmp($1,float64)==0,(($1) ::trunc((double)($2))),($1)($2)))"},
    {"sign", "jittor::_sign(($1)($2))"},
    {"round_int", "(($1) ::roundf(($2)))"},
    {"floor_int", "(($1) ::floorf(($2)))"},
    {"ceil_int", "(($1) ::ceilf(($2)))"},
    {"sin", "@if(@strcmp($1,float32)==0,(($1) ::sinf(($2))),(($1) ::sin(($2))))"},
    {"asin", "@if(@strcmp($1,float32)==0,(($1) ::asinf(($2))),(($1) ::asin(($2))))"},
    {"sinh", "@if(@strcmp($1,float32)==0,(($1) ::sinhf(($2))),(($1) ::sinh(($2))))"},
    {"asinh", "@if(@strcmp($1,float32)==0,(($1) ::asinhf(($2))),(($1) ::asinh(($2))))"},
    {"cos", "@if(@strcmp($1,float32)==0,(($1) ::cosf(($2))),(($1) ::cos(($2))))"},
    {"acos", "@if(@strcmp($1,float32)==0,(($1) ::acosf(($2))),(($1) ::acos(($2))))"},
    {"cosh", "@if(@strcmp($1,float32)==0,(($1) ::coshf(($2))),(($1) ::cosh(($2))))"},
    {"acosh", "@if(@strcmp($1,float32)==0,(($1) ::acoshf(($2))),(($1) ::acosh(($2))))"},
    {"tan", "@if(@strcmp($1,float32)==0,(($1) ::tanf(($2))),(($1) ::tan(($2))))"},
    {"atan", "@if(@strcmp($1,float32)==0,(($1) ::atanf(($2))),(($1) ::atan(($2))))"},
    {"tanh", "@if(@strcmp($1,float32)==0,(($1) ::tanhf(($2))),(($1) ::tanh(($2))))"},
    {"atanh", "@if(@strcmp($1,float32)==0,(($1) ::atanhf(($2))),(($1) ::atanh(($2))))"},
    // Double inputs must reach double exp; expf silently narrows their
    // forward values and every derivative that reuses the sigmoid output.
    // Do not clamp the negative tail: valid small results must stay small.
    {"sigmoid", "(($1) (1.0f/(1.0f+@if(@strcmp($1,float64)==0,::exp,::expf)(-($1)($2)))))"},
    {"relu", "@if(@strcmp($1,float32)==0,((($1)($2)<($1)(0.0f))?($1)(0.0f):($1)($2)),@if(@strcmp($1,float64)==0,((($1)($2)<($1)(0.0))?($1)(0.0):($1)($2)),@if(@strcmp($1,float16)==0,((($1)($2)<($1)(0.0f))?($1)(0.0f):($1)($2)),@if(@strcmp($1,bfloat16)==0,((($1)($2)<($1)(0.0f))?($1)(0.0f):($1)($2)),((($1)($2)>($1)(0))?($1)($2):($1)(0))))))"},
    {"erf", "@if(@strcmp($1,float32)==0,(($1) ::erff(($2))),(($1) ::erf(($2))))"},
    {"erfinv", "@if(@strcmp($1,float32)==0,(($1) ::erfinvf(($1)($2))),(($1) ::erfinv(($1)($2))))"},
    {"cast", "(($1)($2))"},
    // sign-aware pow (see type/pow_compute.h): CUDA ::pow returns NaN for a
    // negative base even with an integer exponent (transformers' tanh-GELU
    // does pow(x, 3.0)); route through jittor::_signed_pow to match std::pow.
    {"pow", "jittor::_signed_pow_as<$1>(($2),($4))"},
    {"maximum", "jittor::_max($1($2), $1($4))"},
    {"minimum", "jittor::_min($1($2), $1($4))"},
    // See the CPU table.
    {"mod", "@if(@strcmp($1,float32)==0,jittor::_floor_mod_float($1($2), $1($4)),@if(@strcmp($1,float64)==0,jittor::_floor_mod_float($1($2), $1($4)),jittor::_floor_mod($1($2), $1($4))))"},
    {"fmod", "@if(@strcmp($1,float32)==0,jittor::_fmod_ieee($1($2), $1($4)),@if(@strcmp($1,float64)==0,jittor::_fmod_ieee($1($2), $1($4)),jittor::_fmod_int($1($2), $1($4))))"},
    {"floor_divide", "@if(@strcmp($1,float32)==0,jittor::_floor_divide_float($1($2), $1($4)),@if(@strcmp($1,float64)==0,jittor::_floor_divide_float($1($2), $1($4)),jittor::_floor_divide($1($2), $1($4))))"},
    {"atan2", "@if(@strcmp($1,float32)==0,(($1)::atan2f(($1)($2),($1)($4))),(($1)::atan2(($1)($2),($1)($4))))"},
    {"hypot", "jittor::_hypot(($1)($2),($1)($4))"},
    {"copysign", "@if(@strcmp($1,float32)==0,(($1)::copysignf(($1)($2),($1)($4))),(($1)::copysign(($1)($2),($1)($4))))"},
    {"logaddexp", "jittor::_logaddexp(($1)($2),($1)($4))"},
    {"xlogy", "jittor::_xlogy(($1)($2),($1)($4))"},
    {"init_maximum", "::numeric_min<$1>()"},
    {"init_minimum", "::numeric_max<$1>()"},
};

struct CommonOpType : OpByType {
    CommonOpType() {
        types = {
            "bool",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "float32",
            "float64",
        };
    }

    string expand_op(const vector<string>& args, bool is_cuda) {
        for (int i=1; i<args.size(); i+=2) {
            if (!types.count(args[i]))
                return "";
        }
        if (args.size() >= 4 && args[0] == "cast" && args[1] == "uint8" &&
                (args[3] == "float32" || args[3] == "float64")) {
            return format("((uint8)(int64)($2))", args);
        }
        auto& cuda_map = common_op_type_cuda_map;

        static unordered_map<string,string> cpu_map = {
            {"logical_not", "(!($2))"},
            {"bitwise_not", "(~($2))"},
            {"negative", "(-($2))"},
            {"abs", "std::abs($2)"},
            {"conj", "($2)"},   // conj(real) is identity (torch parity)
            {"log", "std::log(($1)($2))"},
            {"log1p", "(($1)std::log1p(($1)($2)))"},
            {"log2", "(($1)std::log2(($1)($2)))"},
            {"exp", "std::exp(($1)($2))"},
            {"expm1", "(($1)std::expm1(($1)($2)))"},
            {"exp2", "(($1)std::exp2(($1)($2)))"},
            {"sqrt", "std::sqrt(($1)($2))"},
            {"rsqrt", "(($1)(($1)(1)/std::sqrt(($1)($2))))"},
            // half-to-even for floats; identity for integers so int64/uint64
            // values above 2^53 never round through double.
            {"round", "@if(@strcmp($1,float32)==0,(($1)std::nearbyint((float)($2))),@if(@strcmp($1,float64)==0,(($1)std::nearbyint((double)($2))),($1)($2)))"},
            {"floor", "@if(@strcmp($1,float32)==0,(($1)std::floor((float)($2))),@if(@strcmp($1,float64)==0,(($1)std::floor((double)($2))),($1)($2)))"},
            {"ceil", "@if(@strcmp($1,float32)==0,(($1)std::ceil((float)($2))),@if(@strcmp($1,float64)==0,(($1)std::ceil((double)($2))),($1)($2)))"},
            {"trunc", "@if(@strcmp($1,float32)==0,(($1)std::trunc((float)($2))),@if(@strcmp($1,float64)==0,(($1)std::trunc((double)($2))),($1)($2)))"},
            {"sign", "jittor::_sign(($1)($2))"},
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
            {"sigmoid", "(($1)(($1)(1)/(($1)(1)+std::exp(-($1)($2)))))"},
            {"relu", "@if(@strcmp($1,float32)==0,((($1)($2)<($1)(0.0f))?($1)(0.0f):($1)($2)),@if(@strcmp($1,float64)==0,((($1)($2)<($1)(0.0))?($1)(0.0):($1)($2)),@if(@strcmp($1,float16)==0,((($1)($2)<($1)(0.0f))?($1)(0.0f):($1)($2)),@if(@strcmp($1,bfloat16)==0,((($1)($2)<($1)(0.0f))?($1)(0.0f):($1)($2)),((($1)($2)>($1)(0))?($1)($2):($1)(0))))))"},
            {"erf", "@if(@strcmp($1,float32)==0,jittor::_fast_erff((float)($2)),(($1) std::erf(($2))))"},
            {"erfinv", "(jittor::_erfinv($2))"},
            {"cast", "(($1)($2))"},
            {"pow", "jittor::_cpu_pow_as<$1>(($2),($4))"},
            {"maximum", "jittor::_max($1($2), $1($4))"},
            {"minimum", "jittor::_min($1($2), $1($4))"},
            // Floats go through NumPy's divmod (type/floor_divide_compute.h):
            // the quotient is corrected by the exact fmod remainder and signed
            // zeros and infinite divisors follow IEEE; integers keep the
            // truncate-and-correct helper. The operands are converted to the
            // output type, never truncated to an integer first: KI-OPS-003.
            {"mod", "@if(@strcmp($1,float32)==0,jittor::_floor_mod_float($1($2), $1($4)),@if(@strcmp($1,float64)==0,jittor::_floor_mod_float($1($2), $1($4)),jittor::_floor_mod($1($2), $1($4))))"},
            {"fmod", "@if(@strcmp($1,float32)==0,jittor::_fmod_ieee($1($2), $1($4)),@if(@strcmp($1,float64)==0,jittor::_fmod_ieee($1($2), $1($4)),jittor::_fmod_int($1($2), $1($4))))"},
            {"floor_divide", "@if(@strcmp($1,float32)==0,jittor::_floor_divide_float($1($2), $1($4)),@if(@strcmp($1,float64)==0,jittor::_floor_divide_float($1($2), $1($4)),jittor::_floor_divide($1($2), $1($4))))"},
            {"atan2", "(($1)std::atan2(($1)($2),($1)($4)))"},
            {"hypot", "jittor::_hypot(($1)($2),($1)($4))"},
            {"copysign", "(($1)std::copysign(($1)($2),($1)($4)))"},
            {"logaddexp", "jittor::_logaddexp(($1)($2),($1)($4))"},
            {"xlogy", "jittor::_xlogy(($1)($2),($1)($4))"},
            // The identity a float reduction folds *from* has to be
            // an infinity, not the lowest finite value. `max(lowest(), -inf)`
            // keeps `lowest()`, so a float32 tensor whose maximum really is
            // -inf reported -3.4e38 here while CUDA reported -inf -- reachable
            // without writing an infinity by hand, because a fully masked
            // attention row is all -inf and `logits.max(-1)` is this reduction.
            // Integers keep `lowest()`/`max()`: that *is* their identity and
            // they have no infinity to lose, so this dispatches rather than
            // replacing the row. `has_infinity` picks the branch per $1 and is
            // a compile-time constant, so the unused arm is still well-formed
            // for integers (their `infinity()` is valid and yields 0).
            {"init_maximum", "(std::numeric_limits<$1>::has_infinity ? -std::numeric_limits<$1>::infinity() : std::numeric_limits<$1>::lowest())"},
            {"init_minimum", "(std::numeric_limits<$1>::has_infinity ? std::numeric_limits<$1>::infinity() : std::numeric_limits<$1>::max())"},
        };

        static unordered_map<string,string> both_map {
            {"void", "($4)"},
            {"add", "(($2)+($4))"},
            {"subtract", "(($2)-($4))"},
            {"multiply", "(($2)*($4))"},
            {"divide", "($1(($1($2))/($1($4))))"},
            {"less", "(($2)<($4))"},
            {"less_equal", "(($2)<=($4))"},
            {"greater", "(($2)>($4))"},
            {"greater_equal", "(($2)>=($4))"},
            {"equal", "(($2)==($4))"},
            {"not_equal", "(($2)!=($4))"},
            {"left_shift", "(($2)<<($4))"},
            {"right_shift", "(($2)>>($4))"},
            {"logical_and", "(($2)&&($4))"},
            {"logical_or", "(($2)||($4))"},
            {"logical_xor", "((bool($2))!=(bool($4)))"},
            {"bitwise_and", "(($2)&($4))"},
            {"bitwise_or", "(($2)|($4))"},
            {"bitwise_xor", "(($2)^($4))"},
            {"mean", "(($2)+$1($4)*($1(rcount)))"},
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
            // Bit tests, not float comparisons: see type/fp_class_compute.h.
            {"isnan", "jittor::_fp_isnan($2)"},
            {"isinf", "jittor::_fp_isinf($2)"},
            {"isfinite", "jittor::_fp_isfinite($2)"},
        };

        // `find`, not `operator[]`: these are static lookup tables and a miss
        // has to stay a miss. `operator[]` inserts on miss, so a key the table
        // does not carry -- a mixed float16/float32 `equal`, for instance --
        // *writes* to `common_op_type_cuda_map` from whichever compile worker
        // reaches it first, and two workers doing that at once rehash the same
        // bucket array. That is the textbook shape of the heap corruption the
        // parallel compiler was producing, and it needs no lock to avoid: the
        // tables are read-only once their static initialisers have run.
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
        // `~` on a C++ bool promotes to int first, so ~true is -2 and
        // ~false is -1 -- both non-zero, and the cast below turns either
        // back into true. NumPy and Torch define bitwise_not on bool as
        // logical negation, so the bool case needs `!`, not `~`.
        if (args.at(1) == "bool" && args.at(0) == "bitwise_not")
            ret = "(!($2))";
        if (args.at(1) == "bool") ret = "((bool)"+ret+")";
        return format(ret, args);
    }

    void post_pass(OpCompiler* oc) {
        string& src = oc->src;
        string includes;
        if ((src.find("_floor_divide") != string::npos ||
             src.find("_floor_mod") != string::npos ||
             src.find("jittor::_fmod_") != string::npos) &&
            src.find("type/floor_divide_compute.h") == string::npos)
            includes += "#include \"type/floor_divide_compute.h\"\n";
        if ((src.find("_signed_pow") != string::npos ||
             src.find("_cpu_pow_as") != string::npos) &&
            src.find("type/pow_compute.h") == string::npos)
            includes += "#include \"type/pow_compute.h\"\n";
        if ((src.find("jittor::_max") != string::npos ||
             src.find("jittor::_min") != string::npos) &&
            src.find("type/minmax_compute.h") == string::npos)
            includes += "#include \"type/minmax_compute.h\"\n";
        if (src.find("jittor::_fp_is") != string::npos &&
            src.find("type/fp_class_compute.h") == string::npos)
            includes += "#include \"type/fp_class_compute.h\"\n";
        if ((src.find("jittor::_sign(") != string::npos ||
             src.find("jittor::_hypot(") != string::npos ||
             src.find("jittor::_logaddexp(") != string::npos ||
             src.find("jittor::_xlogy(") != string::npos) &&
            src.find("type/elem_math_compute.h") == string::npos)
            includes += "#include \"type/elem_math_compute.h\"\n";
        if (src.find("jittor::_fast_erff") != string::npos &&
            src.find("type/cpu_math.h") == string::npos)
            includes += "#include \"type/cpu_math.h\"\n";
        if (includes.empty()) return;
        int i = src.rfind("#include");
        if (i<0) i=0;
        i = src.find('\n', i) + 1;
        src = src.substr(0, i) + includes + src.substr(i);
        return;
    }
};


static int _ = registe_op_type(new CommonOpType());

}
