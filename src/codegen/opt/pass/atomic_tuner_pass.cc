// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers:
//     Guowei Yang <471184555@qq.com>
//     Dun Liang <randonlang@gmail.com>.
//
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <algorithm>
#include <cstring>
#include <sstream>
#include <unordered_set>
#include <omp.h>
#include "core/var.h"
#include "ops/op_register.h"
#include "ops/reduce_op.h"
#include "codegen/opt/expr.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/atomic_tuner_pass.h"
#include "codegen/opt/pass/loop_var_analyze_pass.h"
#include "codegen/opt/pass/parallel_pass.h"
#include "runtime/backend.h"
#include "utils/str_utils.h"

namespace jittor {

extern int para_opt_level;

// Move `def` -- and, transitively, every definition in `scope` that `def`'s
// rvalue reads -- to the front of dst->before. Used to hoist the address
// computation of an atomic out of the loop that the accumulation was lifted
// past, so that the address is still in scope where the flush is emitted.
static void move_definition_chain(KernelIR* scope, KernelIR* dst, KernelIR* def) {
    vector<KernelIR*> pending{def};
    map<KernelIR*, int> moved;
    moved[def] = 1;
    dst->push_front(def->move_out(), &dst->before);
    // `pending` grows inside the loop, so index rather than iterate
    for (uint i = 0; i < pending.size(); i++) {
        auto rvalue = expr::make(pending[i]->attrs[kir::rvalue]);
        LOGvvvv << "move_rely" << rvalue->to_string();
        rvalue->dfs([&](expr::Expr* sym) {
            if (!sym->is_sym()) return;
            auto ir = scope->find_define(sym->str);
            if (ir == nullptr) return;
            if (!ir->father) return;
            // only definitions owned directly by `scope` move; anything
            // defined further out is already visible at the destination
            if (ir->father != scope) return;
            if (!moved.count(ir)) {
                dst->push_front(ir->move_out(), &dst->before);
                pending.push_back(ir);
                moved[ir] = 1;
            }
        });
    }
}

// Source of the identity element for `op`'s reduction, in `var`'s dtype, e.g.
// "0" for add or "-inf" for max. `op->name_ex()` looks like "reduce.add".
string get_reduce_init_code(Op* op, Var* var, bool is_cuda) {
    auto name_parts = split(op->name_ex(), ".");
    ASSERT(name_parts.size() == 2) << name_parts;
    auto code = OpCompiler::precompile(
        {
            {"OP", name_parts.back()},
            {"T", var->dtype().to_cstring()},
            {is_cuda ? "JIT_cuda" : "JIT_cpu", "1"},
        },
        "@expand_op(init_@OP, @T)");
    return code;
}

// Lift atomics out of the innermost loops of one kernel function.
//
// The input is a perfectly nested loop whose body contains one or more
// `atomicAdd(&op0_xp[i], v)`-style statements, one per output. Each such
// statement carries a "rely" attribute listing the loop variables its
// destination address depends on. Loops the address does *not* depend on can
// be moved inward, and the atomic can then be replaced by
//
//     T tmp0 = <identity>;        // before the innermost dependent loop
//     ... tmp0 = tmp0 + v; ...    // plain accumulation inside it
//     atomicAdd(&op0_xp[i], tmp0) // after it
//
// which turns one atomic per iteration into one atomic per output address.
//
// Outputs, consumed by AtomicTunerPass::run to reorder the matching thread
// range declarations at the call site:
//   loop_orders     -- for each rewritten kernel, the new loop order
//   loop_func_names -- the name of the kernel function it belongs to
struct DirectReduceFlush {
    KernelIR* ir;
    string dst;
    string store_val;
    bool warp_reducible;
};

struct DirectReduceInfo {
    bool eligible = false;
    bool has_float_mul = false;
    bool rocm_wide_mean = false;
    bool rocm_column_sum = false;
    bool rocm_dense_prefix_sum = false;
    vector<DirectReduceFlush> flushes;
    std::unordered_set<string> output_ptrs;
};

static bool guarded_in_nest(KernelIR* stmt, KernelIR* root) {
    for (auto* parent = stmt->father; parent && parent != root; parent = parent->father)
        if (parent->type == KernelIRType::branch) return true;
    return false;
}

static ReduceOp* fp32_atomic_reducer(Pass* pass, KernelIR* stmt) {
    auto& code = stmt->attrs[kir::code];
    if (code.empty() || code.back() != ';') return nullptr;
    vector<unique_ptr<expr::Expr>> args, address;
    auto call = expr::make(code.substr(0, code.size() - 1));
    if (!expr::match(call.get(), expr::make("atomicAdd(&a,b)").get(),
                     {"a", "b"}, {}, args)) return nullptr;
    if (!expr::match(args[0].get(), expr::make("(c[d])").get(),
                     {"c", "d"}, {}, address)) return nullptr;
    auto ptr = address[0]->to_string();
    if (ptr.empty() || ptr.back() != 'p') return nullptr;
    uint op_id, var_id;
    Op* owner;
    Var* out;
    if (!pass->pm->oc->try_get_op_var_by_name(ptr.substr(0, ptr.size() - 1),
                op_id, var_id, owner, out)
            || out->dtype() != ns_float32) return nullptr;
    auto* reduction = dynamic_cast<ReduceOp*>(owner);
    return reduction && out == reduction->y ? reduction : nullptr;
}

static bool is_fp32_column_sum(Pass* pass, KernelIR* stmt) {
    auto* sum = fp32_atomic_reducer(pass, stmt);
    return sum && sum->name_ex() == "reduce.add"
        && sum->x->shape.size() == 2 && sum->reduce_mask == 1;
}

static bool is_fp32_dense_prefix_sum(Pass* pass, KernelIR* stmt) {
    auto* sum = fp32_atomic_reducer(pass, stmt);
    if (!sum || sum->name_ex() != "reduce.add" || sum->x->dtype() != ns_float32
            || !sum->x->is_contiguous()) return false;
    const auto rank = sum->x->shape.size();
    return rank >= 2 && rank <= 32 && sum->reduce_mask == (uint32(1) << (rank - 1)) - 1;
}

static bool is_fp32_dense_suffix_mean(Pass* pass, KernelIR* stmt) {
    auto* mean = fp32_atomic_reducer(pass, stmt);
    if (!mean || (mean->name_ex() != "reduce.mean" && mean->name_ex() != "reduce.add")
            || mean->x->dtype() != ns_float32
            || !mean->x->is_contiguous()) return false;
    const auto rank = mean->x->shape.size();
    if (rank < 2 || rank > 32) return false;
    const uint32 unreduced = ((uint64(1) << rank) - 1) & ~mean->reduce_mask;
    return mean->reduce_mask && unreduced && !(unreduced & (unreduced + 1));
}

static bool reduce_ident_char(char c) { return isalnum((unsigned char)c) || c == '_'; }

static bool is_plain_ident(const string& s) {
    if (s.empty() || !(isalpha((unsigned char)s[0]) || s[0] == '_')) return false;
    for (char c : s)
        if (!reduce_ident_char(c)) return false;
    return true;
}

static bool is_warp_shuffleable_scalar_dtype(NanoString dtype) {
    return dtype == ns_float32 || dtype == ns_float64
        || dtype == ns_float16 || dtype == ns_bfloat16
        || dtype == ns_int32 || dtype == ns_int64
        || dtype == ns_uint32 || dtype == ns_uint64;
}

static bool is_warp_shuffleable_int_dtype(NanoString dtype) {
    return dtype == ns_int32 || dtype == ns_int64
        || dtype == ns_uint32 || dtype == ns_uint64;
}

static bool is_warp_reducible_atomic(const string& cuda_pat, NanoString dtype) {
    if (startswith(cuda_pat, "atomicAdd("))
        return is_warp_shuffleable_scalar_dtype(dtype)
            || dtype == ns_complex64 || dtype == ns_complex128;
    if (startswith(cuda_pat, "cuda_atomic_mul(")
            || startswith(cuda_pat, "cuda_atomic_max(")
            || startswith(cuda_pat, "cuda_atomic_min("))
        return is_warp_shuffleable_scalar_dtype(dtype);
    if (startswith(cuda_pat, "atomicAnd(")
            || startswith(cuda_pat, "atomicOr(")
            || startswith(cuda_pat, "atomicXor("))
        return is_warp_shuffleable_int_dtype(dtype);
    return false;
}

static string reduce_substitute(const string& s, const unordered_map<string, string>& defs, int depth = 0) {
    if (depth > 16) return s;
    string out;
    for (size_t i = 0; i < s.size();) {
        if (reduce_ident_char(s[i]) && !isdigit((unsigned char)s[i])) {
            size_t j = i;
            while (j < s.size() && reduce_ident_char(s[j])) j++;
            string id = s.substr(i, j - i);
            auto it = defs.find(id);
            if (it == defs.end()) {
                out += id;
            } else {
                string sub = strip(reduce_substitute(it->second, defs, depth + 1));
                if (!sub.empty() && sub[0] == '+') sub = "0 " + sub;
                out += "(" + sub + ")";
            }
            i = j;
        } else {
            out += s[i++];
        }
    }
    return out;
}

static string replace_ident_exact(const string& s, const string& from, const string& to) {
    string out;
    for (size_t i = 0; i < s.size();) {
        if (reduce_ident_char(s[i]) && !isdigit((unsigned char)s[i])) {
            size_t j = i;
            while (j < s.size() && reduce_ident_char(s[j])) j++;
            string id = s.substr(i, j - i);
            out += (id == from) ? to : id;
            i = j;
        } else {
            out += s[i++];
        }
    }
    return out;
}

struct ReduceVecAccess { size_t begin, close; string name; };
static vector<ReduceVecAccess> reduce_vec_accesses(const string& code,
                                                   const unordered_map<string, string>& pointers) {
    vector<ReduceVecAccess> found;
    for (size_t i = 0; i < code.size(); i++) {
        if (!reduce_ident_char(code[i]) || (i && reduce_ident_char(code[i - 1]))) continue;
        size_t j = i;
        while (j < code.size() && reduce_ident_char(code[j])) j++;
        if (j < code.size() && code[j] == '[' && pointers.count(code.substr(i, j - i))) {
            int depth = 0;
            size_t k = j;
            for (; k < code.size(); k++) {
                if (code[k] == '[') depth++;
                if (code[k] == ']' && --depth == 0) break;
            }
            if (k >= code.size()) return {};
            found.push_back({i, k, code.substr(i, j - i)});
        }
        i = j - 1;
    }
    return found;
}

// Vectorize unit-stride contiguous input loads inside the hoisted inner
// reduction loop of a CUDA kernel (e.g. 128-bit uint4 for 8x bf16/fp16 or
// 4x fp32). Inserts a vectorized main loop right before the inner loop and
// adjusts the original inner loop to handle only the tail (or the full range
// when a row start is not aligned).
static void vectorize_reduce_loop(Pass* pass, KernelIR* func, const vector<KernelIR*>& loops,
                                  const DirectReduceInfo& dinfo) {
    if (pass->op->execution_backend() != BackendId::Cuda) return;
    if (loops.empty()) return;
    KernelIR* inner_loop = loops.back();
    if (inner_loop->type != KernelIRType::loop || !inner_loop->has_attr(kir::lvalue)
            || !inner_loop->has_attr(kir::rvalue) || inner_loop->inner.size() != 3)
        return;
    const string lv = inner_loop->attrs[kir::lvalue];
    const string range_expr = inner_loop->attrs[kir::rvalue];
    if (inner_loop->inner[0]->type != KernelIRType::define
            || !inner_loop->inner[0]->has_attr(kir::rvalue)
            || !inner_loop->inner[0]->has_attr(kir::dtype))
        return;
    const string tid_var = strip(inner_loop->inner[0]->attrs[kir::rvalue]);
    const string index_t = strip(inner_loop->inner[0]->attrs[kir::dtype]);
    if (!is_plain_ident(tid_var)) return;
    const string step_code = strip(inner_loop->inner[2]->attrs[kir::code]);
    const string step_prefix = lv + "+=";
    if (!startswith(step_code, step_prefix) || !endswith(step_code, ";")) return;
    const string tnum_var = strip(step_code.substr(step_prefix.size(),
                                                   step_code.size() - step_prefix.size() - 1));
    if (!is_plain_ident(tnum_var)) return;

    // Require straight-line inner loop body without nested control flow or atomics.
    for (auto& c : inner_loop->children) {
        if (c->type == KernelIRType::loop || c->type == KernelIRType::branch
                || c->type == KernelIRType::func || c->has_attr(kir::has_bc))
            return;
        if (c->has_attr(kir::code) && c->attrs[kir::code].find("atomic") != string::npos)
            return;
    }

    unordered_map<string, string> pointers;
    for (auto& a : func->inner) {
        if (a->type != KernelIRType::define) continue;
        string dtype = a->get_attr(kir::dtype), name = a->get_attr(kir::lvalue);
        if (name.size() < 2 || name.back() != 'p' || dtype.find('*') == string::npos) continue;
        dtype = strip(dtype.substr(0, dtype.find('*')));
        pointers[name] = dtype;
    }
    if (pointers.empty()) return;

    unordered_map<string, string> defs;
    std::unordered_set<string> inner_defs;
    for (auto& c : func->children) {
        if (c.get() == loops[0]) break;
        if (c->type == KernelIRType::define && c->has_attr(kir::rvalue))
            defs[c->attrs[kir::lvalue]] = c->attrs[kir::rvalue];
    }
    for (size_t li = 0; li + 1 < loops.size(); li++) {
        for (auto& c : loops[li]->before)
            if (c->type == KernelIRType::define && c->has_attr(kir::rvalue))
                defs[c->attrs[kir::lvalue]] = c->attrs[kir::rvalue];
        for (auto& c : loops[li]->children) {
            if (c.get() == loops[li + 1]) break;
            if (c->type == KernelIRType::define && c->has_attr(kir::rvalue))
                defs[c->attrs[kir::lvalue]] = c->attrs[kir::rvalue];
        }
    }
    for (auto& c : inner_loop->children) {
        if (c->type == KernelIRType::define && c->has_attr(kir::rvalue)) {
            defs[c->attrs[kir::lvalue]] = c->attrs[kir::rvalue];
            inner_defs.insert(c->attrs[kir::lvalue]);
        }
    }
    for (auto& c : inner_loop->children) {
        if (c->type != KernelIRType::none || !c->has_attr(kir::code)) continue;
        auto& code = c->attrs[kir::code];
        size_t j = 0;
        while (j < code.size() && reduce_ident_char(code[j])) j++;
        size_t k = j;
        while (k < code.size() && code[k] == ' ') k++;
        if (j && k < code.size() && (code[k] == '=' || (k + 1 < code.size() && code[k + 1] == '=' && strchr("+-*/%&|^", code[k]))))
            defs.erase(code.substr(0, j));
    }

    unordered_map<string, string> ptr_base0;
    std::unordered_set<string> rejected;
    for (auto& c : inner_loop->children) {
        for (const char* attr : {kir::code, kir::rvalue}) {
            if (!c->has_attr(attr)) continue;
            auto& code = c->attrs[attr];
            for (auto& a : reduce_vec_accesses(code, pointers)) {
                if (dinfo.output_ptrs.count(a.name)) {
                    rejected.insert(a.name);
                    continue;
                }
                if (attr == kir::code && a.begin == 0) {
                    rejected.insert(a.name);
                    continue;
                }
                size_t before = a.begin;
                while (before && (code[before - 1] == ' ' || code[before - 1] == '(')) before--;
                if (before && code[before - 1] == '&') {
                    rejected.insert(a.name);
                    continue;
                }
                string index = code.substr(a.begin + a.name.size() + 1, a.close - a.begin - a.name.size() - 1);
                string resolved = strip(reduce_substitute(index, defs));
                if (!resolved.empty() && resolved[0] == '+') resolved = "0 " + resolved;
                if (resolved.find_first_not_of(" +-*()_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") != string::npos) {
                    rejected.insert(a.name);
                    continue;
                }
                string base0_raw = replace_ident_exact(resolved, lv, "0");
                auto base0_e = expr::make(base0_raw)->expand()->simplify();
                string base0 = base0_e->to_string();
                if (!expr::match(expr::make(resolved).get(),
                                 expr::make("(" + base0 + ")+(" + lv + ")").get())) {
                    rejected.insert(a.name);
                    continue;
                }
                bool base_ok = true;
                base0_e->dfs([&](expr::Expr* sym) {
                    if (sym->is_sym() && (sym->str == lv || inner_defs.count(sym->str)))
                        base_ok = false;
                });
                if (!base_ok) {
                    rejected.insert(a.name);
                    continue;
                }
                auto it = ptr_base0.find(a.name);
                if (it == ptr_base0.end()) {
                    ptr_base0[a.name] = base0;
                } else if (it->second != base0) {
                    rejected.insert(a.name);
                }
            }
        }
    }

    int widest = 0;
    vector<string> vec_ptrs;
    unordered_map<string, int> ptr_dsize;
    for (auto& kv : ptr_base0) {
        if (rejected.count(kv.first)) continue;
        uint op_id, opvar_id; Op* vop; Var* var;
        string name = kv.first.substr(0, kv.first.size() - 1);
        if (!pass->pm->oc->try_get_op_var_by_name(name, op_id, opvar_id, vop, var)) continue;
        int ds = (int)var->dsize();
        if (ds != 1 && ds != 2 && ds != 4) continue;
        ptr_dsize[kv.first] = ds;
        widest = std::max(widest, ds);
        vec_ptrs.push_back(kv.first);
    }
    if (vec_ptrs.empty() || widest == 0 || widest > 4) return;
    int lanes = 16 / widest;
    if (lanes < 2) return;
    std::sort(vec_ptrs.begin(), vec_ptrs.end());
    const string V = S(lanes);

    string body;
    for (auto& c : inner_loop->children) {
        string text = c->to_string();
        auto acc = reduce_vec_accesses(text, pointers);
        for (int i = (int)acc.size() - 1; i >= 0; i--) {
            auto& a = acc[i];
            if (std::find(vec_ptrs.begin(), vec_ptrs.end(), a.name) == vec_ptrs.end()) continue;
            text = text.substr(0, a.begin) + "reinterpret_cast<const " + pointers[a.name]
                + "*>(&_vr_raw_" + a.name + ")[_vr_k]" + text.substr(a.close + 1);
        }
        body += text + "\n";
    }

    string base_defs, aligned = "true", loads;
    for (auto& p : vec_ptrs) {
        int bytes = lanes * ptr_dsize[p];
        if (bytes != 16 && bytes != 8 && bytes != 4 && bytes != 2) return;
        string vtype = bytes == 16 ? "uint4" : bytes == 8 ? "uint2" : bytes == 4 ? "unsigned int" : "unsigned short";
        base_defs += index_t + " _vr_base_" + p + " = " + ptr_base0[p] + ";\n";
        aligned += " && ((size_t)(" + p + " + _vr_base_" + p + ") & " + S(bytes - 1) + "u) == 0";
        loads += vtype + " _vr_raw_" + p + " = *reinterpret_cast<const " + vtype + "*>("
            + p + " + (_vr_base_" + p + " + _vr_iv * " + V + "));\n";
    }
    string vec_code = base_defs
        + index_t + " _vr_vecs = (" + aligned + ") ? (" + range_expr + ") / " + V + " : 0;\n"
        + "for (" + index_t + " _vr_iv = " + tid_var + "; _vr_iv < _vr_vecs; _vr_iv += " + tnum_var + ") {\n"
        + loads
        + "#pragma unroll\nfor (int _vr_k = 0; _vr_k < " + V + "; _vr_k++) {\n"
        + index_t + " " + lv + " = _vr_iv * " + V + " + _vr_k;\n"
        + body + "}\n}\n";
    inner_loop->push_back(vec_code, &inner_loop->before, true);
    inner_loop->inner[0]->attrs[kir::rvalue] = "_vr_vecs * " + V + " + " + tid_var;
}

static void tune_atomic(Pass* pass, KernelIR* func, bool is_cuda,
                        vector<vector<int>>& loop_orders, vector<string>& loop_func_names,
                        vector<DirectReduceInfo>& direct_infos) {
    LOGvvvv << "tune_atomic" << func->children;
    int top_level_loops = 0;
    for (auto& c : func->children)
        if (c->type == KernelIRType::loop) top_level_loops++;
    // loop_lvalues[i]: induction variable of the i-th loop of the nest,
    // counted from the outside in, in the *original* order
    vector<string> loop_lvalues;
    vector<KernelIR*> atomic_stmts;
    vector<KernelIR*> loops;
    // order[p] is the original loop index that should end up at nesting
    // position p; order_owner[p] records which atomic statement demanded it
    vector<int> order;
    vector<int> order_owner;
    int tmp_id = 0;
    for (uint i = 0; i < func->children.size(); i++) {
        auto& child = func->children[i];
        if (child->type != KernelIRType::loop) continue;
        loop_lvalues.clear();
        atomic_stmts.clear();
        loops.clear();
        order.clear();
        order_owner.clear();
        child->dfs([&](unique_ptr<KernelIR>& c) {
            auto& code = c->attrs[kir::code];
            if (code.find("atomic") != string::npos && c->has_attr(kir::rely)) {
                atomic_stmts.push_back(c.get());
            }
        });
        if (atomic_stmts.size() == 0) continue;

        // collect the loop nest; give up unless it is perfectly nested
        KernelIR* loop = child.get();
        loops.push_back(loop);
        loop_lvalues.push_back(loop->attrs[kir::lvalue]);
        order.push_back(loops.size() - 1);
        order_owner.push_back(-1);
        bool is_perfect_nest = true;
        while (1) {
            loop = loops.back();
            KernelIR* inner = nullptr;
            for (auto& c : loop->children) {
                if (c->type != KernelIRType::loop) continue;
                if (inner != nullptr) is_perfect_nest = false;
                inner = c.get();
            }
            if (inner == nullptr) break;
            if (loop->children.size() != 1) is_perfect_nest = false;
            if (!is_perfect_nest) break;
            ASSERT(loop->children.size() == 1);
            loops.push_back(inner);
            loop_lvalues.push_back(inner->attrs[kir::lvalue]);
            order.push_back(loops.size() - 1);
            order_owner.push_back(-1);
        }
        if (!is_perfect_nest) continue;

        // Every loop an atomic's address depends on has to sit outside the
        // loops it does not depend on, so pull them to the front of `order`.
        // The last "rely" entry is the trailing empty string of the list.
        for (uint ai = 0; ai < atomic_stmts.size(); ai++) {
            KernelIR* stmt = atomic_stmts[ai];
            auto rely = split(stmt->get_attr(kir::rely), ",");
            for (int ri = (int)rely.size() - 2; ri >= 0; ri--) {
                if (!rely[ri].size()) continue;
                int loop_idx = -1;
                int order_pos = -1;
                for (uint k = 0; k < loop_lvalues.size(); k++)
                    if (loop_lvalues[k] == rely[ri]) loop_idx = k;
                ASSERT(loop_idx != -1);
                for (uint k = 0; k < order.size(); k++)
                    if (order[k] == loop_idx) order_pos = k;
                ASSERT(order_pos != -1);
                for (int k = order_pos; k; k--) {
                    order[k] = order[k - 1];
                    order_owner[k] = order_owner[k - 1];
                }
                order[0] = loop_idx;
                order_owner[0] = ai;
            }
        }
        LOGvvvv << "atomic tuner order" << order;

        // The loops claimed by the first atomic statement stay outermost but
        // are reversed; everything after them is reversed too. `split_pos` is
        // at least 1 because order_owner[0] equals itself.
        vector<int> new_order;
        uint split_pos;
        for (split_pos = 0; split_pos < order.size(); split_pos++)
            if (order_owner[split_pos] != order_owner[0]) break;
        for (int j = (int)split_pos - 1; j >= 0; j--) new_order.push_back(order[j]);
        for (int j = (int)order.size() - 1; j >= (int)split_pos; j--) new_order.push_back(order[j]);
        loop_orders.push_back(new_order);
        loop_func_names.push_back(func->attrs[kir::lvalue]);
        direct_infos.emplace_back();
        auto& dinfo = direct_infos.back();
        dinfo.eligible = is_cuda && top_level_loops == 1 && loops.size() >= 2;
        bool vec_1d_eligible = is_cuda && top_level_loops == 1 && loops.size() == 1;
        bool block_1d_eligible = pass->op->execution_backend() == BackendId::Cuda
            && top_level_loops == 1 && loops.size() == 1
            && !pass->op->get_loop_option("no_warp_reduce")
            && pass->op->get_loop_option("use_shared_reduce", 1) != 0
            && !pass->op->get_loop_option("fix_thread_num", 0)
            && !pass->op->loop_options->count("cuda_block_num")
            && cuda_block_width(pass->op) >= 32
            && cuda_block_width(pass->op) <= 1024
            && (cuda_block_width(pass->op) & (cuda_block_width(pass->op) - 1)) == 0;
        vector<KernelIR*> block_1d_flushes;
        const bool is_rocm = is_cuda && pass->pm->oc->op->execution_backend() == BackendId::Rocm;
        if (is_rocm && loops.size() == 2 && new_order == vector<int>{0, 1}) {
            const auto& row = loop_lvalues.front();
            dinfo.rocm_wide_mean = std::all_of(atomic_stmts.begin(), atomic_stmts.end(), [&](KernelIR* stmt) {
                const auto relies = split(stmt->get_attr(kir::rely), ",");
                return std::find(relies.begin(), relies.end(), row) != relies.end()
                    && std::find(relies.begin(), relies.end(), loop_lvalues.back()) == relies.end()
                    && !guarded_in_nest(stmt, child.get())
                    && is_fp32_dense_suffix_mean(pass, stmt);
            });
        }
        dinfo.rocm_column_sum = is_rocm && loops.size() == 2 && new_order == vector<int>{1, 0}
            && atomic_stmts.size() == 1 && is_fp32_column_sum(pass, atomic_stmts.front());
        // After collapsing the contiguous prefix there must be just two
        // loops: columns outside, the combined row axis inside. Leave
        // producer/consumer fusions and their thread budgets unchanged.
        dinfo.rocm_dense_prefix_sum = is_rocm && dinfo.eligible
            && pass->op->ops.size() == 1 && new_order == vector<int>{1, 0}
            && atomic_stmts.size() == 1 && is_fp32_dense_prefix_sum(pass, atomic_stmts.front());

        // Interchange the loop headers so that nesting position p holds the
        // loop named loop_lvalues[order[p]].
        int count = 0;
        for (auto j : order) {
            uint k;
            for (k = count; k < loops.size(); k++)
                if (loops[k]->check_attr(kir::lvalue, loop_lvalues[j])) break;
            if (k < loops.size()) {
                loops[k]->swap(*loops[count++]);
            }
        }

        for (uint ai = 0; ai < atomic_stmts.size(); ai++) {
            KernelIR* stmt = atomic_stmts[ai];
            for (KernelIR* p = stmt->father; p && p != func; p = p->father) {
                if (p->type == KernelIRType::branch) {
                    dinfo.eligible = false;
                    vec_1d_eligible = false;
                    block_1d_eligible = false;
                    break;
                }
            }
            auto rely = split(stmt->get_attr(kir::rely), ",");
            // innermost nesting position this atomic's address depends on
            int last_rely_pos = -1;
            for (int ri = (int)rely.size() - 2; ri >= 0; ri--)
                for (uint k = 0; k < order.size(); k++)
                    if (loop_lvalues[order[k]] == rely[ri] && (int)k > last_rely_pos) last_rely_pos = k;
            vector<unique_ptr<expr::Expr>> matches;
            string tmp_name = "tmp" + std::to_string(tmp_id++);
            auto& code = stmt->attrs[kir::code];
            LOGvvvv << "atomic code" << code;
            auto e = expr::make(code.substr(0, code.size() - 1));

            // Try to recognise the atomic as one particular reduction:
            //   acc_code   what the statement becomes (accumulate into tmp)
            //   syms       symbols solved by the match, "a" is the destination
            //   cpu_pat / cuda_pat    the shape of the original statement
            //   cpu_flush / cuda_flush   the single atomic emitted afterwards
            auto try_atomic = [&](const string& acc_code, const vector<string>& syms,
                                  const string& cpu_pat, const string& cuda_pat,
                                  const string& cpu_flush, const string& cuda_flush,
                                  const string& direct_val_tmpl = "") -> bool {
                auto pattern = is_cuda ? expr::make(cuda_pat) : expr::make(cpu_pat);
                if (!expr::match(e.get(), pattern.get(), syms, {}, matches)) return false;
                unordered_map<string, string> smap;
                for (uint si = 0; si < syms.size(); si++) smap[syms[si]] = matches[si]->to_string();
                string dst = smap["a"];
                // the destination must be a plain "pointer[index]"
                if (!expr::match(expr::make(dst).get(), expr::make("(c[d])").get(), {"c", "d"}, {}, matches))
                    return false;
                string ptr = matches[0]->to_string();
                string index = matches[1]->to_string();
                auto index_def = stmt->father->find_define(index);
                ASSERT(index_def != nullptr);
                // the address already changes in the innermost dependent loop,
                // so there is nothing to hoist
                if (last_rely_pos >= 0 && index_def->father == loops[last_rely_pos]) {
                    dinfo.eligible = false;
                    vec_1d_eligible = false;
                    block_1d_eligible = false;
                    return true;
                }
                auto& target = loops.at(last_rely_pos + 1);
                auto flush_code = OpCompiler::precompile(smap, is_cuda ? cuda_flush : cpu_flush) + ";";
                if (guarded_in_nest(stmt, child.get())) {
                    string has_value = tmp_name + "_has_value";
                    target->push_back("bool " + has_value + "=false;", &target->before);
                    auto* parent = stmt->father;
                    uint pos = 0;
                    for (; pos < parent->children.size(); pos++)
                        if (parent->children[pos].get() == stmt) break;
                    ASSERT(pos < parent->children.size());
                    parent->insert(pos, has_value + "=true;");
                    flush_code = "if (" + has_value + " != false) { " + flush_code + " }";
                }
                target->push_back(flush_code, &target->after);
                uint op_id, opvar_id;
                Op* op;
                Var* var;
                // ptr is "op{i}_{name}p"; drop the trailing 'p' to get the var
                pass->pm->oc->get_op_var_by_name(ptr.substr(0, ptr.length() - 1), op_id, opvar_id, op, var);
                // Ordered-int float atomicMax/atomicMin relies on FloatAtomicFixPass
                // (which runs after AtomicTunerPass) matching a bare cuda_atomic_max/min
                // statement, encoding the init kernel, and appending fix_float().
                // Wrapping it in `if (tnum==1) ... else cuda_atomic_min(...)` hides it
                // from FloatAtomicFixPass and leaves negative floats in ordered-int form.
                dinfo.output_ptrs.insert(ptr);
                const bool needs_ordered_float_atomic =
                    is_cuda
                    && backend_ops(pass->op->execution_backend()).execution.ordered_float_atomics
                    && (var->dtype() == ns_float32 || var->dtype() == ns_float64)
                    && (startswith(cuda_pat, "cuda_atomic_max(")
                        || startswith(cuda_pat, "cuda_atomic_min("));
                if (is_cuda && startswith(cuda_pat, "cuda_atomic_mul(")
                        && var->dtype().is_float()) {
                    dinfo.has_float_mul = true;
                }
                const bool warp_reducible = is_cuda && is_warp_reducible_atomic(cuda_pat, var->dtype());
                const bool block_reducible = warp_reducible && !var->dtype().is_complex();
                if (!is_cuda || !op->is_op(op_ids::reduce())
                        || last_rely_pos != (int)loops.size() - 2) {
                    vec_1d_eligible = false;
                    block_1d_eligible = false;
                } else if (block_1d_eligible && block_reducible && !guarded_in_nest(stmt, child.get())) {
                    block_1d_flushes.push_back(target->after.back().get());
                } else {
                    block_1d_eligible = false;
                }
                if (!is_cuda || !op->is_op(op_ids::reduce())
                        || last_rely_pos != (int)loops.size() - 2
                        || direct_val_tmpl.empty()
                        || needs_ordered_float_atomic) {
                    dinfo.eligible = false;
                } else {
                    dinfo.flushes.push_back({
                        target->after.back().get(),
                        dst,
                        OpCompiler::precompile(smap, direct_val_tmpl),
                        warp_reducible,
                    });
                }
                auto init_code = get_reduce_init_code(op, var, is_cuda);
                if (var->dtype() != op->input(0)->dtype()) {
                    // accumulate in the output dtype, not the input one
                    code = OpCompiler::precompile(
                        smap, replace(acc_code, "@b", var->dtype().to_cstring() + string("(@b)"))) + ";";
                } else
                    code = OpCompiler::precompile(smap, acc_code) + ";";
                target->push_back(string(var->dtype().to_cstring()) + " " + tmp_name + "=" + init_code + ";",
                                  &target->before);
                string pat = is_cuda ? cuda_pat : cpu_pat;
                LOGvvv << "atomictuner: move " + pat.substr(0, pat.find("(")) + " to loop " +
                              std::to_string(last_rely_pos);
                move_definition_chain(index_def->father, target, index_def);
                return true;
            };

            // The accumulator this pass hoists out of the loop folds the
            // same way the loop body did, so it goes through jittor::_max /
            // jittor::_min (type/minmax_compute.h) as well. Leaving std::max
            // here would drop a NaN in the per-thread accumulator and the
            // atomic below would never see one.
            if (try_atomic(tmp_name + "=" + tmp_name + "+@b", {"a", "b"},
                    "cpu_atomic_add(&a,b)", "atomicAdd(&a,b)",
                    "cpu_atomic_add(&@a," + tmp_name + ")", "atomicAdd(&@a," + tmp_name + ")",
                    tmp_name) ||
                try_atomic(tmp_name + "=" + tmp_name + "-@b", {"a", "b"},
                    "cpu_atomic_sub(&a,b)", "atomicSub(&a,b)",
                    "cpu_atomic_sub(&@a," + tmp_name + ")", "atomicSub(&@a," + tmp_name + ")") ||
                try_atomic(tmp_name + "=" + tmp_name + "*@b", {"a", "b"},
                    "cpu_atomic_mul(&a,b)", "cuda_atomic_mul(&a,b)",
                    "cpu_atomic_mul(&@a," + tmp_name + ")", "cuda_atomic_mul(&@a," + tmp_name + ")",
                    tmp_name) ||
                try_atomic(tmp_name + "=jittor::_max(@T@@(" + tmp_name + "),@T@@(@b))", {"a", "b", "T"},
                    "cpu_atomic_max(&a,T(b))", "cuda_atomic_max(&a,T(b))",
                    "cpu_atomic_max(&@a,@T@@(" + tmp_name + "))", "cuda_atomic_max(&@a,@T@@(" + tmp_name + "))",
                    "@T@@(" + tmp_name + ")") ||
                try_atomic(tmp_name + "=jittor::_min(@T@@(" + tmp_name + "),@T@@(@b))", {"a", "b", "T"},
                    "cpu_atomic_min(&a,T(b))", "cuda_atomic_min(&a,T(b))",
                    "cpu_atomic_min(&@a,@T@@(" + tmp_name + "))", "cuda_atomic_min(&@a,@T@@(" + tmp_name + "))",
                    "@T@@(" + tmp_name + ")") ||
                try_atomic(tmp_name + "=" + tmp_name + "&@b", {"a", "b"},
                    "cpu_atomic_and(&a,b)", "atomicAnd(&a,b)",
                    "cpu_atomic_and(&@a," + tmp_name + ")", "atomicAnd(&@a," + tmp_name + ")",
                    tmp_name) ||
                try_atomic(tmp_name + "=" + tmp_name + "|@b", {"a", "b"},
                    "cpu_atomic_or(&a,b)", "atomicOr(&a,b)",
                    "cpu_atomic_or(&@a," + tmp_name + ")", "atomicOr(&@a," + tmp_name + ")",
                    tmp_name) ||
                try_atomic(tmp_name + "=" + tmp_name + "^@b", {"a", "b"},
                    "cpu_atomic_xor(&a,b)", "atomicXor(&a,b)",
                    "cpu_atomic_xor(&@a," + tmp_name + ")", "atomicXor(&@a," + tmp_name + ")",
                    tmp_name) ||
                try_atomic(tmp_name + "=" + tmp_name + "&&@b", {"a", "b"},
                    "cpu_atomic_and(&a,bool(b))", "atomicAnd(&a,bool(b))",
                    "cpu_atomic_and(&@a,bool(" + tmp_name + "))", "atomicAnd(&@a,bool(" + tmp_name + "))",
                    "bool(" + tmp_name + ")") ||
                try_atomic(tmp_name + "=" + tmp_name + "||@b", {"a", "b"},
                    "cpu_atomic_or(&a,bool(b))", "atomicOr(&a,bool(b))",
                    "cpu_atomic_or(&@a,bool(" + tmp_name + "))", "atomicOr(&@a,bool(" + tmp_name + "))",
                    "bool(" + tmp_name + ")") ||
                try_atomic(tmp_name + "=((bool(" + tmp_name + "))!=(bool(@b)))", {"a", "b"},
                    "cpu_atomic_xor(&@a,bool(@b))", "atomicXor(&@a,bool(@b))",
                    "cpu_atomic_xor(&@a,bool(@b))", "atomicXor(&@a,bool(@b))"))
                continue;
            LOGf << "Atomic not match" << e;
        }
        if (block_1d_eligible && !block_1d_flushes.empty()) {
            for (auto* fl_ir : block_1d_flushes)
                fl_ir->attrs[kir::block_reduce_1d] = "1";
        }
        if (is_cuda && (dinfo.eligible || vec_1d_eligible)) {
            vectorize_reduce_loop(pass, func, loops, dinfo);
        }
    }
}

static bool is_pure_reduce_init_kernel(KernelIR* init_func,
                                       const std::unordered_set<string>& output_ptrs) {
    bool ok = true;
    int writes = 0;
    init_func->dfs([&](unique_ptr<KernelIR>& node) {
        if (!ok) return;
        if (node->type == KernelIRType::branch) {
            ok = false;
            return;
        }
        if (!node->has_attr(kir::code)) return;
        const auto& code = node->attrs[kir::code];
        if (code.find("atomic") != string::npos) {
            ok = false;
            return;
        }
        auto eq = code.find('=');
        auto br = code.find('[');
        if (br == string::npos || eq == string::npos || br > eq) return;
        string lhs = strip(code.substr(0, br));
        string rhs = code.substr(eq + 1);
        if (rhs.find('[') != string::npos || !output_ptrs.count(lhs)) {
            ok = false;
            return;
        }
        writes++;
    });
    return ok && writes >= (int)output_ptrs.size();
}

void AtomicTunerPass::run() {
    auto parallel = op->get_loop_option("parallel");
    bool is_cuda = op->executes_on_accelerator();
    bool is_strict_cuda = op->execution_backend() == BackendId::Cuda;
    if (is_cuda) parallel = 1;
    if (!parallel) return;
    vector<vector<int>> loop_orders;
    vector<string> loop_func_names;
    vector<DirectReduceInfo> direct_infos;
    for (uint i = 0; i < ir->before.size(); i++) {
        auto& kernel = ir->before[i];
        if (kernel->get_attr(kir::dtype).find("__global__ void") == string::npos) continue;
        tune_atomic(this, kernel.get(), is_cuda, loop_orders, loop_func_names, direct_infos);
    }
    // tune_atomic reordered the loops inside each kernel; the thread range
    // declarations at the call site (tn0, tn1, ...) have to follow, because
    // tn{i} is consumed positionally by the kernel.
    for (uint fi = 0; fi < loop_func_names.size(); fi++)
        for (uint i = 0; i < ir->children.size(); i++) {
            auto& call = ir->children[i];
            int found = 0;
            for (uint k = 0; k < call->children.size(); k++) {
                auto& stmt = call->children[k];
                if (stmt->has_attr(kir::loop_func) && stmt->attrs[kir::loop_func] == loop_func_names[fi]) {
                    found = 1;
                    break;
                }
            }
            if (!found) continue;
            // first tn declaration; the reordered ones are swapped into place
            // starting here
            uint pos;
            for (pos = 0; pos < call->children.size(); pos++) {
                auto& stmt = call->children[pos];
                if (stmt->has_attr(kir::lvalue) && stmt->attrs[kir::lvalue].find("tn") == 0) break;
            }
            for (uint k = 0; k < loop_orders[fi].size(); k++) {
                for (uint ci = 0; ci < call->children.size(); ci++) {
                    auto& stmt = call->children[ci];
                    if (stmt->has_attr(kir::lvalue) &&
                        stmt->attrs[kir::lvalue].find("tn" + S(loop_orders[fi][k])) == 0) {
                        call->children[ci]->swap(*call->children[pos++]);
                        break;
                    }
                }
            }
            call->rebuild_scope();
            const auto& dinfo = direct_infos[fi];
            if (dinfo.rocm_wide_mean && para_opt_level <= 3
                    && !op->loop_options->count("cuda_block_num")) {
                auto* budget = call->find_define("thread_num");
                auto* outer = call->find_define("tn0");
                auto* inner = call->find_define("tn1");
                if (budget && outer && inner && budget->father == call.get()
                        && budget->attrs[kir::rvalue] == "std::max((65536)/4, 32)") {
                    auto range_argument = [](KernelIR* threads) {
                        auto args = split(threads->attrs[kir::rvalue], ",");
                        return args.size() == 2 ? split(args[1], ")").at(0) : string();
                    };
                    const auto rows = range_argument(outer);
                    const auto width = range_argument(inner);
                    if (!rows.empty() && !width.empty()) {
                        budget->attrs[kir::rvalue] = "((" + rows + ")>=512 && (" + rows +
                            ")<=1024 && (" + width + ")>=16384 && (" + width +
                            ")<=32768 && !( (" + width + ") & 255) ? 32768 : 16384)";
                    }
                }
            }
            if (dinfo.rocm_column_sum && para_opt_level <= 3
                    && call->find_define("range0") && call->find_define("range1")) {
                auto* budget = call->find_define("thread_num");
                if (budget && budget->father == call.get() && budget->attrs[kir::rvalue] == "65536") {
                    budget->attrs[kir::rvalue] =
                        "(range0 >= 32768 && range1 >= 64 && range1 <= 512 && !(range1 & 63)"
                        " ? 131072 : 65536)";
                }
            }
            if (para_opt_level <= 3) {
                // The innermost loop after reordering is the one carrying the
                // atomic. For eligible single-axis reductions (`dinfo.eligible`),
                // `loop_orders[fi].back()` is always the reduced axis (even when
                // reducing a non-last dimension like dim=1 of a 3D tensor).
                int target_tn = 0;
                int target_pos = 0;
                bool apply_tune = false;
                if (dinfo.eligible && loop_orders[fi].size() >= 2) {
                    target_pos = (int)loop_orders[fi].size() - 1;
                    target_tn = loop_orders[fi][target_pos];
                    apply_tune = true;
                } else {
                    for (uint j = 0; j < loop_orders[fi].size(); j++)
                        if (loop_orders[fi][j] > target_tn) {
                            target_tn = loop_orders[fi][j];
                            target_pos = j;
                        }
                    apply_tune = target_pos > 0 && loop_orders[fi][target_pos - 1] < target_tn;
                }
                // Fused kernels can decline the ordinary atomic tuner because
                // their elementwise nest is larger than the reduction heuristic.
                // Still schedule a pure outer-axis column reduction through the
                // same capped thread budget.
                if (!apply_tune && is_strict_cuda && loop_orders[fi].size() >= 2) {
                    bool outer_axis_reduce = false;
                    bool mixed_axis = false;
                    for (auto fused_op : op->ops) {
                        auto* fused_reduce = dynamic_cast<ReduceOp*>(fused_op);
                        if (!fused_reduce) continue;
                        outer_axis_reduce = true;
                        if (fused_reduce->reduce_mask != 1) mixed_axis = true;
                    }
                    if (outer_axis_reduce && !mixed_axis) {
                        target_pos = (int)loop_orders[fi].size() - 1;
                        target_tn = loop_orders[fi][target_pos];
                        apply_tune = true;
                    }
                }
                if (apply_tune) {
                    vector<string> prev_tns;
                    string inner_range;
                    string target_tn_name = "tn" + S(target_tn);
                    for (uint ci = 0; ci < call->children.size(); ci++) {
                        auto& stmt = call->children[ci];
                        if (stmt->has_attr(kir::lvalue) && stmt->attrs[kir::lvalue] == target_tn_name) {
                            auto& rvalue = stmt->attrs[kir::rvalue];
                            ASSERT(startswith(rvalue, "get_thread_range_log"));
                            LOGvvvv << "change rvalue from" << rvalue;
                            auto range = split(rvalue, ",").at(1);
                            range = split(range, ")").at(0);
                            inner_range = range;
                            string range_product;
                            for (auto& prev : prev_tns) {
                                auto* def = call->find_define(prev);
                                ASSERT(def);
                                auto& prv = def->attrs[kir::rvalue];
                                auto pr = split(prv, ",").at(1);
                                pr = split(pr, ")").at(0);
                                if (range_product.size()) range_product += '*';
                                range_product += '(';
                                range_product += pr;
                                range_product += ')';
                            }
                            KernelIR* target_func = nullptr;
                            for (auto& kf : ir->before) {
                                if (kf->get_attr(kir::lvalue) == loop_func_names[fi]) {
                                    target_func = kf.get();
                                    break;
                                }
                            }
                            string tnum_inner = "tnum" + S(target_tn);
                            const auto& policy = backend_ops(op->execution_backend()).execution;
                            const int blk_w = cuda_block_width(op);
                            const int raw_blk_n = op->get_loop_option("cuda_block_num", 256);
                            int blk_n = raw_blk_n > 0 ? 1 : 0;
                            while (blk_n > 0 && blk_n <= (raw_blk_n >> 1)) blk_n <<= 1;
                            const bool launch_budget_ge_warp =
                                blk_w > 0 && blk_n > 0 && (int64)blk_w * blk_n >= 32;
                            // Ordered float32/float64 max/min reductions are excluded
                            // from dinfo.eligible in tune_atomic so FloatAtomicFixPass
                            // sees bare top-level atomics. Require para_opt_level > 0,
                            // !fix_thread_num, and launch_budget_ge_warp: ParallelPass
                            // clamps tn0 >= 5 (32 threads) and overwrites tn0 at level 0,
                            // either of which could leave tnum_inner > 1 while init was
                            // skipped if the total thread budget is below 32.
                            bool can_direct = is_cuda && dinfo.eligible && !dinfo.flushes.empty()
                                && para_opt_level > 0
                                && !op->get_loop_option("fix_thread_num", 0)
                                && launch_budget_ge_warp
                                && !range_product.empty()
                                && op->get_loop_option("use_shared_reduce", 1) != 2
                                && target_func && target_func->find_define(tnum_inner) != nullptr;
                            const bool warp_pass_excluded =
                                exclude_pass == "*"
                                || exclude_pass == "warp_reduce"
                                || startswith(exclude_pass, "after:");
                            const bool warp_pass_runs = !warp_pass_excluded
                                && policy.supports_generated_device_kernels
                                && (policy.warp_shuffle_width == 32
                                    || (policy.warp_shuffle_width == 64
                                        && op->execution_backend() == BackendId::Rocm));
                            bool all_warp_reducible = !dinfo.flushes.empty();
                            for (const auto& fl : dinfo.flushes) {
                                if (!fl.warp_reducible) {
                                    all_warp_reducible = false;
                                    break;
                                }
                            }
                            const bool block_fits_warp = policy.warp_shuffle_width > 0
                                && blk_w >= policy.warp_shuffle_width
                                && (blk_w % policy.warp_shuffle_width) == 0;
                            // The wave64 direct store requires an unsplit suffix
                            // reduction with exactly one output axis in the loop
                            // nest. In that geometry an entire wave executes the
                            // same outer iteration, even for odd row counts and
                            // reduction tails. Do not apply this to column sums.
                            const bool wave64_direct = dinfo.rocm_wide_mean
                                && policy.warp_shuffle_width == 64
                                && blk_w >= 64
                                && !op->loop_options->count("cuda_block_num");
                            bool can_warp_direct = can_direct
                                && warp_pass_runs
                                && block_fits_warp
                                && all_warp_reducible
                                && target_tn == (int)loop_orders[fi].size() - 1
                                && para_opt_level >= 2
                                && !op->get_loop_option("no_warp_reduce")
                                && (policy.warp_shuffle_width == 32 || wave64_direct);
                            string small_cond;
                            string warp_direct_cond;
                            const string normal_tn = "((" + range + ")<=0 ? 0 : "
                                "get_thread_range_log(thread_num_left, std::min<int64>(" + range +
                                ", std::max<int64>(" + range + "/4,32))))";
                            if (can_direct) {
                                // For small/medium reductions with ample outer
                                // parallelism, keep 1 thread per output
                                // (tn_inner = 0, tnum_inner = 1): overwrite the output
                                // directly without atomics and skip the init kernel.
                                // On CUDA non-last-axis reductions, warp lanes already
                                // coalesce along the trailing unreduced axis, so larger
                                // outer parallelism can safely avoid the init kernel and
                                // 32-way global atomic contention. Exclude floating-point
                                // multiplication so serializing longer reductions cannot
                                // introduce intermediate FP16/BF16/FP32/FP64 overflow.
                                if (op->execution_backend() == BackendId::Cuda
                                        && target_tn != (int)loop_orders[fi].size() - 1
                                        && !dinfo.has_float_mul) {
                                    small_cond = "((" + range + ")>0 && ("
                                        "((" + range + ")<32 && (" + range_product + ")>=256)"
                                        " || ((" + range + ")<=256 && (" + range_product + ")>=8192)"
                                        " || ((" + range + ")<=2048 && (" + range_product + ")>=32768)"
                                        " || ((" + range_product + ")>=65536)))";
                                } else {
                                    small_cond = "((" + range + ")>0 && ("
                                        "((" + range + ")<32 && (" + range_product + ")>=256)"
                                        " || ((" + range + ")<=128 && (" + range_product + ")>=65536)))";
                                }
                                // Direct-store reductions have no atomic contention. In
                                // particular, a short non-last-axis reduction with many
                                // output columns needs enough independent threads to fill
                                // the device, not the reduced atomic thread budget.
                                if (op->execution_backend() == BackendId::Rocm
                                        && target_tn != (int)loop_orders[fi].size() - 1) {
                                    auto* budget = call->find_define("thread_num");
                                    if (budget && !op->get_loop_option("fix_thread_num", 0)
                                            && !op->loop_options->count("cuda_block_num")) {
                                        auto& expr = budget->attrs[kir::rvalue];
                                        expr = "(" + small_cond + " ? std::max(131072, " + expr + ") : " + expr + ")";
                                    }
                                }
                                // Each wave already covers adjacent columns. Large dense
                                // prefix sums with hundreds of columns can have too few
                                // workgroups to hide the strided row loads. Split the rows
                                // further, but retain the small and very wide schedules.
                                if (dinfo.rocm_dense_prefix_sum && !op->get_loop_option("fix_thread_num", 0)
                                        && !op->loop_options->count("cuda_block_num")) {
                                    auto* budget = call->find_define("thread_num");
                                    if (budget && budget->father == call.get()) {
                                        auto& expr = budget->attrs[kir::rvalue];
                                        expr = "((" + range + ")>=1024 && (" + range_product +
                                            ")>=512 && (" + range_product + ")<=4096 && int64(" +
                                            range + ")*(" + range_product + ")>=(1<<20)"
                                            " ? std::max(131072, " + expr + ") : " + expr + ")";
                                    }
                                }
                                if (can_warp_direct) {
                                    // For medium last-axis warp-reducible reductions with ample
                                    // outer parallelism, give each output one complete
                                    // warp/wave. The lane-0 leader stores directly,
                                    // skipping both atomics and the init kernel.
                                    const string width = S(policy.warp_shuffle_width);
                                    warp_direct_cond = "((" + range + ")>=" + width + " && (" + range + ")<=4096 && (" + range_product + ")>=256)";
                                    rvalue = small_cond + " ? 0 : (" + warp_direct_cond
                                        + " ? get_thread_range_log(thread_num_left, " + width + ")"
                                        + " : " + normal_tn + ")";
                                } else {
                                    rvalue = small_cond + " ? 0 : " + normal_tn;
                                }
                                // The warp pass consumes the direct-store attribute on
                                // CUDA and ROCm when enabled; otherwise emit an inline guard.
                                for (const auto& fl : dinfo.flushes) {
                                    if (fl.warp_reducible && warp_pass_runs) {
                                        fl.ir->attrs[kir::direct_store_tnum] = tnum_inner;
                                        if (can_warp_direct) {
                                            fl.ir->attrs[kir::warp_direct_tnum] = tnum_inner;
                                        }
                                    } else {
                                        fl.ir->attrs[kir::code] = "if (" + tnum_inner + "==1) { "
                                            + fl.dst + "=" + fl.store_val + "; } else { "
                                            + fl.ir->attrs[kir::code] + " }";
                                    }
                                }
                                if (i > 0) {
                                    auto& prev_block = ir->children[i - 1];
                                    KernelIR* init_call = nullptr;
                                    for (auto& ps : prev_block->children) {
                                        if (ps->has_attr(kir::loop_func)) {
                                            init_call = ps.get();
                                            break;
                                        }
                                    }
                                    KernelIR* init_func = nullptr;
                                    if (init_call) {
                                        for (auto& kf : ir->before) {
                                            if (kf->get_attr(kir::lvalue) == init_call->attrs[kir::loop_func]) {
                                                init_func = kf.get();
                                                break;
                                            }
                                        }
                                    }
                                    if (init_call && init_func && is_pure_reduce_init_kernel(init_func, dinfo.output_ptrs)) {
                                        string skip_init_cond = can_warp_direct
                                            ? ("(" + small_cond + " || " + warp_direct_cond + ")")
                                            : small_cond;
                                        auto cond_expr = expr::make(skip_init_cond);
                                        bool syms_ok = true;
                                        cond_expr->dfs([&](expr::Expr* sym) {
                                            if (!sym->is_sym()) return;
                                            bool found_def = false;
                                            for (uint di = 0; di < i - 1; ++di) {
                                                if (ir->children[di]->type == KernelIRType::define &&
                                                    ir->children[di]->attrs[kir::lvalue] == sym->str) {
                                                    found_def = true;
                                                    break;
                                                }
                                            }
                                            if (!found_def) syms_ok = false;
                                        });
                                        if (syms_ok) {
                                            init_call->attrs[kir::code] = "if (!" + skip_init_cond + ") " + init_call->attrs[kir::code];
                                        }
                                    }
                                }
                            } else {
                                rvalue = normal_tn;
                            }
                            LOGvvvv << "change rvalue to" << rvalue;
                            if (para_opt_level >= 2) {
                                // keep at least 32 threads (5 bits) on the
                                // atomic dimension when its range can fill a
                                // warp and direct-store was not selected.
                                string direct_guard = can_direct ? ("!(" + small_cond + ") && ") : "";
                                // The outer axis may consume the thread budget before
                                // the inner axis is allocated. Borrow the missing bits
                                // to guarantee a full wave whenever we skip init.
                                const string min_bits = can_warp_direct && wave64_direct
                                    ? "(" + warp_direct_cond + " ? 6 : 5)" : "5";
                                for (auto& prev : prev_tns) {
                                    call->insert(ci + 1, "if (" + direct_guard + "(" + range + ")>=32 && " + target_tn_name + "<" + min_bits + ") {int _ = std::min(" + min_bits + "-" +
                                                 target_tn_name + "," + prev + "); " + target_tn_name + "+=_; " + prev + "-=_;}");
                                }
                            }
                            break;
                        }
                        if (stmt->has_attr(kir::lvalue) && startswith(stmt->attrs[kir::lvalue], "tn")) {
                            prev_tns.push_back(stmt->attrs[kir::lvalue]);
                        }
                    }
                    if (para_opt_level >= 3) {
                        // What it does, read off the emitted expression: when
                        // the ranges of every thread dimension declared before
                        // the atomic one multiply out to 256 or less, and the
                        // kernel is reduction-dominated (reduce ops are at
                        // least a third of the fused op), the thread budget
                        // becomes max(thread_num/2, 65536) instead of
                        // thread_num -- a halving with a floor, so it only
                        // bites above 128k threads.
                        //
                        // NOTE: behaviour checked line by line against the
                        // original; the intent is not fully understood. Halving
                        // when there is little outer parallelism presumably
                        // trades threads for less atomic contention, but why
                        // the cutoffs are 256, 65536 and n_reduce*3 is not
                        // recoverable from the code. It also sits under the
                        // same "max_pos > 0" guard as the block above, which
                        // borrows threads *for* the atomic dimension; the two
                        // pull in opposite directions and nothing here says how
                        // they are meant to combine.
                        string range_product;
                        for (auto& prev : prev_tns) {
                            auto* def = call->find_define(prev);
                            ASSERT(def);
                            auto& rvalue = def->attrs[kir::rvalue];
                            auto range = split(rvalue, ",").at(1);
                            range = split(range, ")").at(0);
                            if (range_product.size()) range_product += '*';
                            range_product += '(';
                            range_product += range;
                            range_product += ')';
                        }
                        if (range_product.size()) {
                            auto* def = call->find_define("thread_num");
                            ASSERT(def);
                            auto& rvalue = def->attrs[kir::rvalue];
                            int n_reduce = 0;
                            for (auto o : op->ops)
                                if (o->type() == OpType::reduce) n_reduce++;
                            // Long CUDA column reductions need the cap even when
                            // fused elementwise work makes the kernel larger than
                            // the reduction-dominated heuristic below.  In particular,
                            // SIREN's eight-op cos/mul/reduce kernel otherwise keeps
                            // 2,048 reduction writers per column.
                            bool column_reduce = is_strict_cuda && !range_product.empty() && !inner_range.empty();
                            bool saw_reduce = false;
                            for (auto fused_op : op->ops) {
                                auto* fused_reduce = dynamic_cast<ReduceOp*>(fused_op);
                                if (!fused_reduce) continue;
                                saw_reduce = true;
                                if (fused_reduce->reduce_mask != 1)
                                    column_reduce = false;
                            }
                            column_reduce = column_reduce && saw_reduce;
                            if (column_reduce) {
                                rvalue = "((" + range_product + ")<=256 && (" + inner_range +
                                    ")>=8192)?std::min(" + rvalue + ",65536):" + rvalue;
                            } else if ((int)op->ops.size() <= n_reduce * 3) {
                                rvalue = "((" + range_product + ")<=256)?std::max(" + rvalue + "/2,65536):" + rvalue;
                            }
                        }
                    }
                }
            }
        }
    ir->remove_all_unused();
}

} // jittor
