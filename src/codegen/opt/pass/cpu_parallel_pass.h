// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "codegen/opt/pass/pass.h"

namespace jittor {

struct CpuParallelPass : Pass {
    CpuParallelPass() : Pass("cpu_parallel") {
        reads = {kir::code, kir::lvalue, kir::rvalue, kir::rvalue2, kir::loop_carried_acc};
        writes = {kir::code};
    };
    void run() override;
};

} // jittor
