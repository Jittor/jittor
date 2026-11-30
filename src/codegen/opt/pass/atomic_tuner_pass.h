// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guowei Yang <471184555@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "codegen/opt/pass/pass.h"

namespace jittor {

struct AtomicTunerPass : Pass {
    AtomicTunerPass() : Pass("atomic") {
        reads = {kir::rvalue, kir::code, kir::rely, kir::lvalue, kir::loop_func, kir::dtype, kir::has_bc};
        writes = {kir::code, kir::rvalue, kir::direct_store_tnum, kir::warp_direct_tnum};
    };
    void run() override;
};

} // jittor
