// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <sstream>
#include "core/var.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/reorder_loop_pass.h"
#include "codegen/opt/pass/loop_var_analyze_pass.h"
#include "codegen/opt/pass/split_loop_pass.h"

namespace jittor {

vector<int> ReorderLoopPass::search_parse_loop_order() {
    vector<int> order;
    auto* sl_pass = pm->get_pass<SplitLoopPass>();
    ASSERT(sl_pass);
    auto number_of_ranges_after_split = sl_pass->number_of_ranges_after_split;
    if (!number_of_ranges_after_split) return order;
    for (int i=0; i<number_of_ranges_after_split; i++) {
        auto choice = op->get_loop_option("order"+S(i));
        ASSERT(choice<=i);
        order.insert(order.end()-choice, i);
    }
    ASSERT(order.size() == (uint)number_of_ranges_after_split);
    return order;
}

void ReorderLoopPass::run() {
    vector<int> order = search_parse_loop_order();
    auto* lva = pm->get_pass<LoopVarAnalyzePass>();
    auto* sl_pass = pm->get_pass<SplitLoopPass>();
    if (lva && lva->has_reduce_epilogue && sl_pass
            && (int)order.size() == sl_pass->number_of_ranges_after_split
            && (int)sl_pass->split_origin.size() == sl_pass->number_of_ranges_after_split) {
        // Soundness invariant: all unreduced axes (including any split tiles
        // derived from unreduced axes) must surround all reduced axes so every
        // reduction finishes in a per-output register before the epilogue runs.
        vector<int> partitioned;
        partitioned.reserve(order.size());
        for (int d : order) {
            int orig = sl_pass->split_origin[d];
            if (!((lva->reduce_epilogue_mask >> orig) & 1u))
                partitioned.push_back(d);
        }
        for (int d : order) {
            int orig = sl_pass->split_origin[d];
            if ((lva->reduce_epilogue_mask >> orig) & 1u)
                partitioned.push_back(d);
        }
        order = std::move(partitioned);
    }
    vector<KernelIR*> loops;
    for (uint i=0; i<ir->children.size(); i++) {
        KernelIR* loop = ir->children[i].get();
        if (loop->type != KernelIRType::loop)
            continue;
        loops.clear();
        loops.push_back(loop);
        while (1) {
            loop = loops.back();
            KernelIR* loop2 = nullptr;
            for (auto& c : loop->children) {
                if (c->type != KernelIRType::loop)
                    continue;
                ASSERT(loop2 == nullptr);
                loop2 = c.get();
            }
            if (loop2 == nullptr) break;
            ASSERT(loop->children.size()==1);
            loops.push_back(loop2);
        }
        // sort loop with order
        int count=0;
        for (auto j : order) {
            uint k;
            for (k=count; k<loops.size(); k++)
                if (loops[k]->check_attr(kir::loop_id, S(j)))
                    break;
            if (k<loops.size())
                loops[k]->swap(*loops[count++]);
        }
    }
}

} // jittor