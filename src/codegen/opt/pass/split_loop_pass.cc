// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <sstream>
#include "core/var.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/split_loop_pass.h"
#include "codegen/opt/pass/loop_var_analyze_pass.h"

namespace jittor {

void SplitLoopPass::run() {
    auto* lva_pass = pm->get_pass<LoopVarAnalyzePass>();
    ASSERT(lva_pass);
    if (op->execution_backend() == BackendId::Cpu)
        ir->push_back("using namespace std;", &ir->before);
    number_of_ranges_after_split = lva_pass->number_of_ranges;
    split_origin.resize(number_of_ranges_after_split);
    for (int i = 0; i < number_of_ranges_after_split; ++i)
        split_origin[i] = i;
    for (int i=0; i<number_of_ranges_after_split; i++) {
        auto choice = op->get_loop_option("split"+S(i));
        if (choice > 1) {
            int j = number_of_ranges_after_split++;
            split_origin.push_back(split_origin[i]);
            int split_size = std::max(1, choice);
            auto loops = ir->find_loops(S(i));
            ASSERT(loops.size());
            ir->push_back(loops[0]->attrs[kir::dtype]+" stride"+S(i)+" = "+S(split_size)+";");
            ir->split_loop(i, j);
        }
    }
    ir->move_loop_back();
}

} // jittor