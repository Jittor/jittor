#pragma once
#include "codegen/opt/pass/pass.h"

namespace jittor {

struct CudaVectorizePass : Pass {
    CudaVectorizePass() : Pass("cuda_vectorize") {
        reads = {kir::lvalue, kir::rvalue, kir::code, kir::dtype, kir::loop_id};
        writes = {kir::lvalue, kir::rvalue, kir::code, kir::raw, kir::dtype};
    }
    void run() override;
};

} // jittor
