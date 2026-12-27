#pragma once
#include "codegen/opt/pass/pass.h"

namespace jittor {

struct CudaFastDivmodPass : Pass {
    CudaFastDivmodPass() : Pass("cuda_fast_divmod") {
        reads = {kir::loop_func, kir::lvalue, kir::rvalue, kir::dtype, kir::code};
        writes = {kir::code, kir::rvalue, kir::dtype, kir::lvalue};
    }
    void run() override;
};

} // jittor
