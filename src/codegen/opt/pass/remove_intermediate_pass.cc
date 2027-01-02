// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <sstream>
#include "core/var.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/remove_intermediate_pass.h"
#include "codegen/opt/pass/loop_var_analyze_pass.h"

namespace jittor {

static bool remove_empty_loop(KernelIR* i) {
    for (int j=0; j<i->children.size(); j++) {
        if (remove_empty_loop(i->children[j].get()))
            j--;
    }
    if (i->type == KernelIRType::loop && i->children.size() == 0) {
        i->erase();
        return true;
    }
    return false;
}

// A kernel that reads back an output it stores declares no pointer
// `__restrict__`. With them, nvcc folds `c ? zp[i] : xp[i]` into one load
// from the selected address, issues it read-only and ahead of the store to
// `zp[i]` -- the read returns what the memory held before the kernel. Dropping
// the qualifier from `zp` alone is not enough; the select still carries `xp`'s.
static void unrestrict(KernelIR* ir) {
    ir->dfs([&](unique_ptr<KernelIR>& c) {
        if (c->type != KernelIRType::define) return;
        auto& dtype = c->get_attr(kir::dtype);
        auto at = dtype.find("__restrict__");
        if (at != string::npos) dtype.erase(at, sizeof("__restrict__")-1);
    });
}

static bool is_name_char(char c) {
    return c == '_' || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

// Occurrences of `pat` not preceded by a name character; `amp` counts those
// taken by address (`&pat`), which write through the pointer.
static int count_mentions(const string& text, const string& pat, int* amp=nullptr) {
    int n = 0;
    for (size_t at = text.find(pat); at != string::npos; at = text.find(pat, at + 1)) {
        if (at && is_name_char(text[at-1])) continue;
        n++;
        if (amp) {
            size_t b = at;
            while (b && text[b-1] == ' ') b--;
            if (b && text[b-1] == '&') (*amp)++;
        }
    }
    return n;
}

static void replace_ptr_subscripts(KernelIR* node, const string& ptr_prefix,
                                   const string& scalar_name) {
    for (const char* attr : {kir::code, kir::rvalue}) {
        if (!node->has_attr(attr)) continue;
        string& text = node->attrs[attr];
        string out;
        out.reserve(text.size());
        size_t pos = 0;
        while (pos < text.size()) {
            size_t at = text.find(ptr_prefix, pos);
            if (at == string::npos) {
                out.append(text, pos, text.size() - pos);
                break;
            }
            if (at > 0 && is_name_char(text[at - 1])) {
                out.append(text, pos, at - pos + 1);
                pos = at + 1;
                continue;
            }
            size_t close = at + ptr_prefix.size();
            int depth = 1;
            while (close < text.size() && depth > 0) {
                if (text[close] == '[') depth++;
                else if (text[close] == ']') depth--;
                close++;
            }
            if (depth != 0) {
                out.append(text, pos, text.size() - pos);
                break;
            }
            out.append(text, pos, at - pos);
            out.append(scalar_name);
            pos = close;
        }
        text = move(out);
    }
    for (auto& c : node->children)
        replace_ptr_subscripts(c.get(), ptr_prefix, scalar_name);
}

// Promote a fused ReduceOp output inside an outer unreduced loop into a scalar
// register accumulator (`T opN_yd = <init>; for (inner) { opN_yd = ...; } ...`)
// before general intermediate elimination runs. Unlike elementwise intermediates,
// a reduction writes its output in two places (init + inner accumulate), so
// `KernelIR::remove_intermediate` would redeclare `auto opN_yd` inside the inner
// loop. When the reduction output is also materialized (vi.type == 2), we store
// `opN_yp[yid] = opN_yd;` right after the inner reduction loop so downstream
// epilogue ops read the register without reading back from memory.
static void promote_reduce_epilogue_outputs(FusedOp* fused, PassManager* pm,
                                            KernelIR* ir,
                                            unordered_set<string>& promoted_names) {
    auto* lva = pm->get_pass<LoopVarAnalyzePass>();
    if (!lva || !lva->has_reduce_epilogue) return;
    for (int rop_id : lva->reduce_epilogue_op_ids) {
        if (rop_id < 0 || rop_id >= (int)fused->ops.size()) continue;
        Op* rop = fused->ops[rop_id];
        if (!pm->oc->op_exist(rop) || rop->outputs().size() == 0) continue;
        Var* rvar = rop->output(0);
        int vi_type = -1;
        for (auto& vi : fused->vars) {
            if (vi.var == rvar) { vi_type = vi.type; break; }
        }
        if (vi_type != 1 && vi_type != 2) continue;
        string name = pm->oc->get_name_by_op_output(rop, 0);
        if (name.empty()) continue;
        string ptr = name + "p[";
        KernelIR* init_stmt = nullptr;
        KernelIR* outer_loop = nullptr;
        uint pos_init = 0;
        uint pos_last_red_loop = 0;
        bool found_red_loop = false;
        ir->dfs([&](unique_ptr<KernelIR>& c) {
            if (init_stmt) return;
            if (c->type != KernelIRType::none || !c->has_attr(kir::code)) return;
            if (!startswith(c->attrs[kir::code], ptr)) return;
            if (!c->father || c->father->type != KernelIRType::loop
                    || c->flist != &c->father->children)
                return;
            KernelIR* loop = c->father;
            auto& sibs = loop->children;
            uint p = 0;
            while (p < sibs.size() && sibs[p].get() != c.get()) p++;
            if (p >= sibs.size()) return;
            bool has_red = false;
            uint last_red = p;
            for (uint k = p + 1; k < sibs.size(); ++k) {
                if (sibs[k]->type == KernelIRType::loop
                        && count_mentions(sibs[k]->to_string(), ptr) > 0) {
                    has_red = true;
                    last_red = k;
                }
            }
            if (!has_red) return;
            init_stmt = c.get();
            outer_loop = loop;
            pos_init = p;
            pos_last_red_loop = last_red;
            found_red_loop = true;
        });
        if (!init_stmt || !outer_loop || !found_red_loop) continue;
        const int total_mentions = count_mentions(ir->to_string(), ptr);
        const int outer_mentions = count_mentions(outer_loop->to_string(), ptr);
        if (total_mentions != outer_mentions || total_mentions < 3) continue;

        const string code = init_stmt->attrs[kir::code];
        size_t close = ptr.size();
        int depth = 1;
        while (close < code.size() && depth > 0) {
            if (code[close] == '[') depth++;
            else if (code[close] == ']') depth--;
            close++;
        }
        size_t eq = close;
        while (eq < code.size() && code[eq] == ' ') eq++;
        if (depth != 0 || eq + 1 >= code.size() || code[eq] != '=' || code[eq + 1] == '=')
            continue;
        size_t semi = code.find_last_of(';');
        if (semi == string::npos || semi <= eq + 1) continue;
        string yid_expr = code.substr(ptr.size(), close - 1 - ptr.size());
        string init_rhs = code.substr(eq + 1, semi - (eq + 1));

        string scalar_name = name + "d";
        string dtype = rvar->dtype().to_cstring();
        string def_code = dtype + " " + scalar_name + " = " + init_rhs + ";";
        init_stmt->try_parse_define(def_code);

        auto& sibs = outer_loop->children;
        for (uint k = pos_init + 1; k < sibs.size(); ++k)
            replace_ptr_subscripts(sibs[k].get(), ptr, scalar_name);

        if (vi_type == 2) {
            outer_loop->insert(pos_last_red_loop + 1,
                name + "p[" + yid_expr + "] = " + scalar_name + ";");
        } else {
            // Erase pointer declaration for intermediate reduce output.
            string ptr_name = name + "p";
            vector<KernelIR*> ptr_defs;
            ir->dfs([&](unique_ptr<KernelIR>& c) {
                if (c->type == KernelIRType::define && c->check_attr(kir::lvalue, ptr_name))
                    ptr_defs.push_back(c.get());
            });
            for (auto* d : ptr_defs) d->erase();
            promoted_names.insert(name);
        }
    }
}

// An output the kernel stores and then reads back later in the same loop
// body -- a bias gradient summing the GELU backward it also writes out for the
// weight gradient -- goes back to memory for a value it just computed, and the
// load of every iteration waits behind that iteration's store. Keep the value
// in a register instead: `T zd = v; zp[i] = zd;`, and the reads use `zd`.
// It is the assumption remove_intermediate makes for a value never stored: a
// consumer fused into the loop reads the element of the iteration it runs in.
// Only a single plain store with every read after it in the same body is
// rewritten; anything else keeps the memory round trip. Returns whether any
// output is still read back.
static bool forward_stored_outputs(FusedOp* fused, PassManager* pm, KernelIR* ir) {
    unordered_set<Var*> read;
    for (Op* op : fused->ops)
        for (auto& edge : op->_inputs)
            if (!edge.is_control())
                read.insert(edge.node->var());
    int reads_back = 0;
    for (auto& vi : fused->vars) {
        if (vi.type != 2 || !read.count(vi.var)) continue;
        reads_back++;
        Op* op = vi.var->input();
        if (!pm->oc->op_exist(op)) continue;
        string name;
        for (uint i=0; i<op->outputs().size(); i++)
            if (op->output(i)==vi.var)
                name = pm->oc->get_name_by_op_output(op, i);
        if (name.empty()) continue;
        string ptr = name + "p[";
        KernelIR* store = nullptr;
        int stores = 0;
        ir->dfs([&](unique_ptr<KernelIR>& c) {
            if (c->type == KernelIRType::none && c->has_attr(kir::code)
                    && startswith(c->attrs[kir::code], ptr)) {
                store = c.get();
                stores++;
            }
        });
        if (stores != 1 || !store->father || store->flist != &store->father->children)
            continue;
        string& code = store->attrs[kir::code];
        size_t close = ptr.size(), depth = 1;
        while (close < code.size() && depth) {
            if (code[close] == '[') depth++;
            if (code[close] == ']') depth--;
            close++;
        }
        size_t eq = close;
        while (eq < code.size() && code[eq] == ' ') eq++;
        if (depth || eq + 1 >= code.size() || code[eq] != '=' || code[eq+1] == '=') continue;
        size_t end = code.find_last_of(';');
        if (end == string::npos || end <= eq + 1) continue;
        auto& siblings = store->father->children;
        uint pos = 0;
        while (siblings[pos].get() != store) pos++;
        int later = 0, amp = 0;
        for (uint k = pos + 1; k < siblings.size(); k++)
            later += count_mentions(siblings[k]->to_string(), ptr, &amp);
        int all = count_mentions(ir->to_string(), ptr);
        if (!later || amp || later + 1 != all) continue;
        string value = code.substr(eq + 1, end - eq - 1);
        code = code.substr(0, close) + " = " + name + "d;";
        // Kept at the stored type: a reader of the tensor sees the rounded
        // value, and a bfloat16 bias gradient summed from the float it was
        // rounded from is not the gradient torch computes. Spelled from the
        // var's dtype, not from the op's type macros: those are named after
        // the op's own template parameters, and `broadcast_to` stores its `z`
        // as `Tx` -- there is no `opN_Tz` to name.
        string type = vi.var->dtype().to_cstring();
        store->father->insert(pos, type + " " + name + "d = " + value + ";");
        unordered_set<string> names = {name};
        for (uint k = pos + 2; k < siblings.size(); k++)
            siblings[k]->remove_intermediate(names);
        if (count_mentions(ir->to_string(), ptr) == 1) reads_back--;
    }
    return reads_back > 0;
}

void RemoveIntermediatePass::run() {
    unordered_set<string> promoted_names;
    promote_reduce_epilogue_outputs(op, pm, ir, promoted_names);
    if (forward_stored_outputs(op, pm, ir))
        unrestrict(ir);
    unordered_set<string> names;
    unordered_map<string, string> stored_types;
    for (auto& vi : op->vars) {
        // intermediate
        if (vi.type != 1) continue;
        Op* op = vi.var->input();
        if (!pm->oc->op_exist(op)) continue;
        for (uint i=0; i<op->outputs().size(); i++) {
            if (op->output(i)!=vi.var) continue;
            string name = pm->oc->get_name_by_op_output(op, i);
            if (promoted_names.count(name)) continue;
            names.insert(name);
            // Half floats and sub-int integer/bool types must preserve their
            // declared dtype when kept in a register instead of a materialized
            // buffer: half results must round, and C++ integer promotion widens
            // operations on bool/int8/uint8/int16/uint16 (e.g. `~uint8(0)` or
            // `uint8 + uint8`) to `int`, which `auto` would leak downstream.
            auto dtype = vi.var->dtype();
            if (dtype == ns_float16 || dtype == ns_bfloat16 ||
                dtype == ns_bool ||
                dtype == ns_int8 || dtype == ns_uint8 ||
                dtype == ns_int16 || dtype == ns_uint16)
                stored_types.emplace(name, dtype.to_cstring());
        }
    }
    LOGvvvv << "Remove intermediate:" << names;
    ir->remove_intermediate(names, stored_types);
    ir->remove_all_unused();
    ir->solve_conflict_define();

    // remove empty loop
    remove_empty_loop(ir);

    ir->remove_all_unused();

}

} // jittor
