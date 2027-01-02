// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <sstream>
#include "core/var.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/merge_loop_pass.h"
#include "codegen/opt/pass/loop_var_analyze_pass.h"

namespace jittor {


void MergeLoopPass::run() {
    auto choice = op->get_loop_option("merge", 1);
    if (!choice) return;
    auto* lva = pm->get_pass<LoopVarAnalyzePass>();
    if (lva && lva->has_reduce_epilogue) {
        // Partition top-level loops into Phase 1 (pre-reduce, reduce init/accum,
        // non-post side operands) followed by Phase 2 (all post-reduce epilogue
        // ops) before calling ir->merge_loop(). Otherwise, when two sibling
        // reductions are interleaved with an epilogue op in topological order,
        // KernelIR::merge_loop() merges all inner reduced loops to the last
        // reduction's position, moving the first reduction's accumulation past
        // its epilogue consumer.
        vector<string> post_ptrs;
        for (uint oi = 0; oi < op->ops.size() && oi < lva->reduce_epilogue_post_ops.size(); ++oi) {
            if (!lva->reduce_epilogue_post_ops[oi]) continue;
            Op* o = op->ops[oi];
            if (!pm->oc->op_exist(o)) continue;
            for (uint out_i = 0; out_i < o->outputs().size(); ++out_i) {
                string name = pm->oc->get_name_by_op_output(o, out_i);
                if (!name.empty()) post_ptrs.push_back(name + "p[");
            }
        }
        if (!post_ptrs.empty()) {
            auto is_post_loop = [&](KernelIR* root) -> bool {
                bool found = false;
                root->dfs([&](unique_ptr<KernelIR>& node) {
                    if (found || node->type != KernelIRType::none || !node->has_attr(kir::code))
                        return;
                    const string& code = node->attrs[kir::code];
                    for (const auto& p : post_ptrs) {
                        if (startswith(code, p)) {
                            found = true;
                            return;
                        }
                    }
                });
                return found;
            };
            vector<unique_ptr<KernelIR>> non_loops;
            vector<unique_ptr<KernelIR>> phase1_loops;
            vector<unique_ptr<KernelIR>> phase2_loops;
            non_loops.reserve(ir->children.size());
            for (auto& c : ir->children) {
                if (c->type != KernelIRType::loop) {
                    non_loops.push_back(std::move(c));
                } else if (is_post_loop(c.get())) {
                    phase2_loops.push_back(std::move(c));
                } else {
                    phase1_loops.push_back(std::move(c));
                }
            }
            ir->children.clear();
            for (auto& c : non_loops) ir->children.push_back(std::move(c));
            for (auto& c : phase1_loops) ir->children.push_back(std::move(c));
            for (auto& c : phase2_loops) ir->children.push_back(std::move(c));
        }
        ir->merge_loop();
        return;
    }
    bool is_cuda = op->executes_on_accelerator();
    if (is_cuda) {
        vector<KernelIR*> loops;
        vector<string> loop_keys;
        for (auto& c : ir->children) {
            if (c->type != KernelIRType::loop)
                continue;
            if (!c->has_attr(kir::loop_id))
                continue;
            if (c->has_attr(kir::raw))
                continue;
            auto* cc = c.get();
            // the nest's identity, as the sequence of loop ids down the
            // chain.  Separated, so that the nest (1,2) and a lone loop over
            // range 12 cannot produce the same key and be merged as if they
            // were the same nest.
            string key = cc->get_attr(kir::loop_id);
            while (cc->children.size()==1 && cc->children[0]->has_attr(kir::loop_id)) {
                cc = cc->children[0].get();
                key += "_" + cc->get_attr(kir::loop_id);
            }
            loops.push_back(c.get());
            loop_keys.push_back(key);
        }
        LOGvvvv << "loop keys" << loop_keys;
        for (int i=(int)loops.size()-1; i>=0; i--) {
            if (!loops[i]) continue;
            for (int j=i-1; j>=0; j--) {
                if (!loops[j]) continue;
                int cpx=0; // commen prefix
                auto& ki = loop_keys[i];
                auto& kj = loop_keys[j];
                while (cpx < ki.size() && cpx<kj.size() && ki[cpx] == kj[cpx]) cpx++;
                int mismatch = std::max(ki.size(), kj.size()) - cpx;
                LOGvvvv << "loop key " << ki << kj << "mismatch" << mismatch;
                if (mismatch>=1 || cpx==0)
                    continue;
                loops[i]->insert(0, loops[j]->children);
                loops[i]->merge_loop();
                loops[j]->erase();
                loops[j] = nullptr;
            }
        }
    } else {
        ir->merge_loop();
    }
}

} // jittor