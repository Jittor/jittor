// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "codegen/op_compiler.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/reduce_accumulator_pass.h"
#include "ops/op_register.h"
#include "ops/reduce_op.h"

namespace jittor {

// A reduction writes its result straight back into the output element:
//
//     for (id3 ...) {
//         auto yid = <does not depend on id3>;
//         yp[yid] = op(yp[yid], <value>);
//     }
//
// That read-modify-write through memory is something the C++ compiler will not
// look through, and it stops the whole loop body from vectorising -- g++ reports
// "complicated access pattern" and leaves any transcendental in the body as a
// scalar call. Accumulating in a local and storing once after the loop restores
// it: on the fused softmax backward of a diffusion UNet the same source goes
// from "vectorized 0 loops" to one loop vectorised with 32-byte vectors.
//
// This runs on CPU only. The CUDA reduction template already accumulates in a
// register, and the pass sits after every loop-restructuring pass so that it
// only ever sees the final nest.

static bool mentions(const string& text, const string& name) {
    // Whole-identifier search: "id3" must not match "id30" or "xid3".
    for (size_t i = text.find(name); i != string::npos;
         i = text.find(name, i + 1)) {
        bool left = i > 0 && (isalnum(text[i-1]) || text[i-1] == '_');
        size_t end = i + name.size();
        bool right = end < text.size() && (isalnum(text[end]) || text[end] == '_');
        if (!left && !right) return true;
    }
    return false;
}

// "op3_yp" -> ops[3], the op whose variables the compiler prefixed with it.
// Returns null when the name is not one of those, which is the safe answer:
// every caller falls back to the accumulator it would have emitted anyway.
static Op* owner_of(FusedOp* fused, const string& pointer) {
    if (!startswith(pointer, "op")) return nullptr;
    uint i = 2;
    if (i >= pointer.size() || !isdigit(pointer[i])) return nullptr;
    int id = 0;
    while (i < pointer.size() && isdigit(pointer[i]))
        id = id * 10 + (pointer[i++] - '0');
    if (i >= pointer.size() || pointer[i] != '_') return nullptr;
    if (id < 0 || id >= (int)fused->ops.size()) return nullptr;
    return fused->ops[id];
}

// Which combining operation this reduction may be blocked with, or "" for
// none. Blocking splits a reduction into several partial results and folds them
// pairwise, so it is only valid when the operation is associative *and* a
// partial may start at the identity the accumulator already holds.
//
// `+` is associative up to rounding, which is the whole point of blocking a
// float sum (a single running total is 15% wrong on sixteen million equal
// elements -- see BlockedReductionPass). `maximum`/`minimum` are exactly
// associative, their identity is what ReduceOp's `init_@OP` loop already wrote
// into the accumulator, and they need the shape as much as `sum` does:
// KI-OPS-006 measures the unblocked form at 1.6-7.2 GB/s where the same-shaped
// sum reaches 25 GB/s. `multiply` would reassociate a product's rounding,
// `and`/`or`/`xor` would each need their own identity, and an integer sum is
// exact whatever the order, so none of those is offered a combiner.
static string block_combiner_for_owner(Op* owner) {
    if (!owner || !owner->is_op(op_ids::reduce())) return "";
    auto* reduce = dynamic_cast<ReduceOp*>(owner);
    if (!reduce) return "";
    auto dtype = reduce->y->dtype();
    // No ordering to reassociate for a complex or boolean output.
    if (dtype.is_complex() || dtype.is_bool()) return "";
    if (reduce->ns == ns_add || reduce->ns == ns_mean)
        return dtype.is_float() ? "+" : "";
    if (reduce->ns == ns_maximum) return "max";
    if (reduce->ns == ns_minimum) return "min";
    return "";
}

static string block_combiner(FusedOp* fused, const string& target) {
    auto open = target.find('[');
    if (open == string::npos) return "";
    return block_combiner_for_owner(owner_of(fused, target.substr(0, open)));
}

// Split "yp[yid] = rest" into its target and the rest, or return false.
static bool split_assignment(const string& src, string& target, string& rest) {
    auto eq = src.find('=');
    if (eq == string::npos || eq + 1 >= src.size()) return false;
    // Reject ==, +=, and friends: only a plain assignment is handled.
    if (src[eq+1] == '=') return false;
    if (eq && (src[eq-1] == '=' || src[eq-1] == '!' || src[eq-1] == '<'
               || src[eq-1] == '>' || src[eq-1] == '+' || src[eq-1] == '-'
               || src[eq-1] == '*' || src[eq-1] == '/'))
        return false;
    target = src.substr(0, eq);
    rest = src.substr(eq + 1);
    while (target.size() && (target.back() == ' ' || target.back() == '\t'))
        target.pop_back();
    size_t b = target.find_first_not_of(" \t");
    if (b == string::npos) return false;
    target = target.substr(b);
    return true;
}

void ReduceAccumulatorPass::run() {
    if (op->executes_on_accelerator()) return;
    // CheckCachePass has already run and paired every array access with a
    // memory_checker call. Introducing accesses now would leave them
    // uninstrumented and quietly skew the cache figures that mode exists to
    // produce, so leave the kernel alone while it is being measured.
    if (op->get_loop_option("check_cache")) return;

    vector<KernelIR*> queue({ir});
    for (uint i=0; i<queue.size(); i++) {
        KernelIR* node = queue[i];
        bool inner_most = true;
        for (auto& c : node->children) {
            if (c->type == KernelIRType::loop) inner_most = false;
            queue.push_back(c.get());
        }
        if (node->type != KernelIRType::loop || !inner_most) continue;
        if (!node->has_attr(kir::lvalue)) continue;
        string index = node->get_attr(kir::lvalue);
        if (index.size() == 0) continue;

        // Collect the accumulating statements. There can be several -- a
        // GroupNorm's mean and mean-of-squares are two reductions fused into
        // one loop -- and each gets its own accumulator. Also detect scalar
        // local accumulators promoted from a fused reduce+epilogue (`opN_yd`)
        // so BlockedReductionPass still applies pairwise summation on CPU.
        vector<KernelIR*> stores;
        vector<string> targets, rests;
        vector<KernelIR*> scalar_stores;
        vector<string> scalar_targets, scalar_rests;
        bool usable = true;
        for (auto& c : node->children) {
            if (c->type == KernelIRType::define) continue;
            string t, r;
            if (c->type != KernelIRType::none
                    || !split_assignment(c->get_attr(kir::code), t, r)) {
                // Anything that is not a plain assignment (a branch, a call,
                // a nested block) makes the body too unfamiliar to touch.
                if (c->type != KernelIRType::none) { usable = false; break; }
                continue;
            }
            if (t.find('[') == string::npos) {
                if (endswith(t, "_yd") && mentions(r, t)
                        && owner_of(op, t) && owner_of(op, t)->is_op(op_ids::reduce())) {
                    scalar_stores.push_back(c.get());
                    scalar_targets.push_back(t);
                    scalar_rests.push_back(r);
                }
                continue;
            }
            if (!mentions(r, t.substr(0, t.find('[')))) continue;
            stores.push_back(c.get()); targets.push_back(t); rests.push_back(r);
        }
        if (!usable) continue;
        if (stores.empty()) {
            if (scalar_stores.empty()) continue;
            bool sok = true;
            for (uint s = 0; s < scalar_stores.size() && sok; s++) {
                const string& target = scalar_targets[s];
                auto* def = node->find_define(target);
                if (!def || def->father == node) { sok = false; break; }
                for (auto& c : node->children) {
                    if (c.get() == scalar_stores[s]) continue;
                    const string& code = c->type == KernelIRType::define
                        ? c->get_attr(kir::rvalue) : c->get_attr(kir::code);
                    if (mentions(code, target)) { sok = false; break; }
                }
                for (uint o = 0; o < s; o++)
                    if (scalar_targets[o] == target) sok = false;
            }
            if (!sok) continue;
            node->attrs[kir::loop_carried_acc] = "1";
            string entries;
            for (uint s = 0; s < scalar_targets.size(); s++) {
                string combiner = block_combiner_for_owner(owner_of(op, scalar_targets[s]));
                if (combiner.empty()) { entries.clear(); break; }
                if (s) entries += ",";
                entries += scalar_targets[s] + ":" + combiner;
            }
            if (entries.size())
                node->attrs[kir::reduce_acc] = entries;
            continue;
        }

        bool ok = true;
        for (uint s=0; s<stores.size() && ok; s++) {
            const string& target = targets[s];
            // The whole target, brackets included, has to reappear in the value.
            if (rests[s].find(target) == string::npos) { ok = false; break; }
            // The address must be fixed for the duration of the loop.
            if (mentions(target, index)) { ok = false; break; }
            string pointer = target.substr(0, target.find('['));
            // Nothing else in the loop may touch that array, or hoisting the
            // location into a local would hide the other access.
            for (auto& c : node->children) {
                if (c.get() == stores[s]) continue;
                const string& code = c->type == KernelIRType::define
                    ? c->get_attr(kir::rvalue) : c->get_attr(kir::code);
                if (mentions(code, pointer)) { ok = false; break; }
            }
            // Two accumulators for the same location would each miss the
            // other's updates.
            for (uint o=0; o<s; o++)
                if (targets[o] == target) ok = false;
        }
        if (!ok) continue;

        vector<string> index_names(stores.size());
        vector<KernelIR*> index_defines(stores.size(), nullptr);
        for (uint s=0; s<stores.size() && ok; s++) {
            auto open = targets[s].find('[');
            index_names[s] = targets[s].substr(
                open + 1, targets[s].rfind(']') - open - 1);
            for (auto& c : node->children)
                if (c->type == KernelIRType::define
                        && c->get_attr(kir::lvalue) == index_names[s])
                    index_defines[s] = c.get();
            if (index_defines[s]
                    && mentions(index_defines[s]->get_attr(kir::rvalue), index))
                ok = false;
        }
        if (!ok) continue;

        vector<string> accumulators;
        for (uint s=0; s<stores.size(); s++) {
            const string& target = targets[s];
            string acc = "jt_reduce_acc_" + index_names[s];
            // The index is computed inside the loop, so its definition has to
            // come along; it is loop invariant, which is what was just checked.
            if (index_defines[s]) {
                node->push_back(index_defines[s]->get_attr(kir::dtype) + " "
                                + index_names[s] + " = "
                                + index_defines[s]->get_attr(kir::rvalue) + ";",
                                &node->before);
            }
            node->push_back("auto " + acc + " = " + target + ";",
                            &node->before);
            string value = rests[s];
            for (size_t at = value.find(target); at != string::npos;
                 at = value.find(target, at + acc.size()))
                value = value.substr(0, at) + acc
                      + value.substr(at + target.size());
            stores[s]->get_attr(kir::code) = acc + " =" + value;
            node->push_back(target + " = " + acc + ";", &node->after);
            accumulators.push_back(acc);
        }
        node->attrs[kir::loop_carried_acc] = "1";

        // One accumulator makes the loop vectorisable; it does not make it
        // accurate, and for max/min it does not make it fast either -- the
        // single running value is still one dependency chain. Record the
        // accumulators here, each with the operation that may fold it, and let
        // BlockedReductionPass, which runs once the loop nest is final, give
        // them the blocked shape. Only when *every* store in the loop
        // qualifies: they share the iteration space, so they are blocked
        // together or not at all.
        //
        // "<accumulator>:<combiner>" -- the combiner is what the blocked pass
        // folds partial results with, and it is also what tells it whether a
        // partial starts at a literal zero (`+`) or at the identity the
        // accumulator already holds (max/min). Leaving one out of the list, as
        // this used to do for everything but a float sum, is what KI-OPS-006
        // measures: the same `max` that reaches 7.2 GB/s unblocked reaches
        // 13.7 GB/s in this shape.
        string entries;
        for (uint s=0; s<accumulators.size(); s++) {
            string combiner = block_combiner(op, targets[s]);
            if (combiner.size() == 0) { entries.clear(); break; }
            if (s) entries += ",";
            entries += accumulators[s] + ":" + combiner;
        }
        if (entries.size())
            node->attrs[kir::reduce_acc] = entries;
    }
}

} // jittor
