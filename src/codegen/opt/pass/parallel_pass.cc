// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <sstream>
#include <functional>
#include <algorithm>
#include <cstring>
#include <unordered_set>
#include <omp.h>
#include "core/var.h"
#include "codegen/opt/expr.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/opt/pass/parallel_pass.h"
#include "ops/op_register.h"
#include "codegen/opt/pass/loop_var_analyze_pass.h"

namespace jittor {

EXTERN_LIB vector<int> cuda_archs;

// Host mirror of the device helper emitted below. Kept next to the emitted
// source so the two stay in sync; the compiler only sees it through the
// (void) reference in ParallelPass::run.
inline static int get_thread_range_log(int& thread_num, int64 range) {
    int nbits = NanoVector::get_nbits(std::min((int64)thread_num, range)) - 2;
    thread_num >>= nbits;
    return nbits;
}

// Splits the thread budget over the loop nest: takes the largest power of two
// that is no larger than both the remaining budget and this loop's range,
// returns its log2 and subtracts it from the budget.
const char* get_thread_range_log_src =
    "inline static int get_thread_range_log(int& thread_num, int64 range) {"
    "int nbits = NanoVector::get_nbits(std::min((int64)thread_num, range)) - 2;"
    "thread_num >>= nbits;"
    "return nbits;}";

extern int para_opt_level;

// ---------------------------------------------------------------------------
// A flat elementwise CUDA kernel reads and writes its tensors one element a
// thread. For a tensor that is still in L2 -- the output of the kernel that
// ran before, a 25 MB half-precision activation -- the loads, not the memory,
// are then the limit: a batch-norm + relu over one took 41.6 us where PyTorch's
// takes 14.7 with 16-byte loads (33 us scalar, 15 us vectorised measured in
// isolation). So such a kernel gets a second version in which a thread takes
// `V` consecutive elements: every tensor it reads or writes at the loop index
// moves as one 16-byte load or store, and everything else -- a per-channel
// scale read through a broadcast, a scalar -- is read per element as before.
// The host launches it when every such pointer is aligned for it, and the
// original otherwise. What a thread does per element is the original body,
// unchanged, in an unrolled loop over the `V` lanes.

static bool vec_ident_char(char c) { return isalnum((unsigned char)c) || c == '_'; }

// `s` with every identifier `defs` knows replaced by its definition, in turn.
static string vec_substitute(const string& s, const unordered_map<string, string>& defs, int depth=0) {
    if (depth > 16) return s;
    string out;
    for (size_t i = 0; i < s.size();) {
        if (vec_ident_char(s[i]) && !isdigit((unsigned char)s[i])) {
            size_t j = i;
            while (j < s.size() && vec_ident_char(s[j])) j++;
            string id = s.substr(i, j - i);
            auto it = defs.find(id);
            out += it == defs.end() ? id : "(" + vec_substitute(it->second, defs, depth + 1) + ")";
            i = j;
        } else {
            out += s[i++];
        }
    }
    return out;
}

// Every `name[index]` in `code` whose `name` is in `pointers`, as the offset
// of `name`, the offset of `]`, and the name.
struct VecAccess { size_t begin, close; string name; };
static vector<VecAccess> vec_accesses(const string& code, const unordered_map<string, string>& pointers) {
    vector<VecAccess> found;
    for (size_t i = 0; i < code.size(); i++) {
        if (!vec_ident_char(code[i]) || (i && vec_ident_char(code[i-1]))) continue;
        size_t j = i;
        while (j < code.size() && vec_ident_char(code[j])) j++;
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

DEFINE_FLAG(int, vectorize_flat_loops, 1, "Give a flat elementwise CUDA kernel a second version that moves every tensor it reads or writes at the loop index in 16-byte vectors, launched when the pointers are aligned for it.");

static string vec_trim(const string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) b--;
    return s.substr(a, b - a);
}

static bool vec_is_ident(const string& s) {
    if (s.empty() || isdigit((unsigned char)s[0])) return false;
    for (char c : s) if (!vec_ident_char(c)) return false;
    return true;
}

static bool vec_contains_ident(const string& s, const string& id) {
    for (size_t i = 0; i < s.size();) {
        if (vec_ident_char(s[i]) && !isdigit((unsigned char)s[i])) {
            size_t j = i;
            while (j < s.size() && vec_ident_char(s[j])) j++;
            if (s.substr(i, j - i) == id) return true;
            i = j;
        } else {
            i++;
        }
    }
    return false;
}

static string vec_type_for_bytes(int bytes) {
    if (bytes == 16) return "uint4";
    if (bytes == 8) return "uint2";
    if (bytes == 4) return "unsigned int";
    return "unsigned short";
}

// Parse `op<K>_<role>i` (role in {'x','y','c'}) produced by binary/unary/ternary
// strided templates. Returns false for any other identifier.
static bool parse_strided_idx_name(const string& idx_var, uint& op_id, char& role) {
    if (idx_var.size() < 6 || idx_var.compare(0, 2, "op") != 0 || idx_var.back() != 'i')
        return false;
    size_t us = idx_var.find('_', 2);
    if (us == string::npos || us == 2 || us + 3 != idx_var.size()) return false;
    char r = idx_var[us + 1];
    if (r != 'x' && r != 'y' && r != 'c') return false;
    uint id = 0;
    for (size_t k = 2; k < us; k++) {
        if (!isdigit((unsigned char)idx_var[k])) return false;
        id = id * 10 + (uint)(idx_var[k] - '0');
    }
    op_id = id;
    role = r;
    return true;
}

// Extract the loop statements computing `idx_var` up to `first_use` in
// `loop->children`, verifying none of them touch pointers or external side effects.
static bool collect_index_stmts(KernelIR* loop, size_t first_use, const string& idx_var,
                                const string& lv,
                                const unordered_map<string, string>& pointers,
                                vector<string>& out_stmts) {
    std::unordered_set<string> local_defs;
    for (size_t i = 0; i < first_use; i++) {
        auto& c = loop->children[i];
        if (c->type == KernelIRType::define && c->has_attr(kir::lvalue))
            local_defs.insert(c->attrs[kir::lvalue]);
    }
    if (!local_defs.count(idx_var)) return false;
    // Reject if idx_var is modified at or after first_use.
    for (size_t i = first_use; i < loop->children.size(); i++) {
        auto& c = loop->children[i];
        if (c->type == KernelIRType::none && c->has_attr(kir::code)) {
            const string& code = c->attrs[kir::code];
            size_t j = 0;
            while (j < code.size() && vec_ident_char(code[j])) j++;
            if (j > 0 && code.substr(0, j) == idx_var) return false;
        }
    }
    std::unordered_set<string> needed{idx_var};
    vector<size_t> picked;
    auto scan_rhs_locals = [&](const string& rhs) -> bool {
        if (!vec_accesses(rhs, pointers).empty()) return false;
        for (size_t i = 0; i < rhs.size();) {
            if (vec_ident_char(rhs[i]) && !isdigit((unsigned char)rhs[i])) {
                size_t j = i;
                while (j < rhs.size() && vec_ident_char(rhs[j])) j++;
                string id = rhs.substr(i, j - i);
                if (pointers.count(id)) return false;
                if (local_defs.count(id)) needed.insert(id);
                i = j;
            } else {
                i++;
            }
        }
        return true;
    };
    for (int i = (int)first_use - 1; i >= 0; i--) {
        auto& c = loop->children[i];
        if (c->type == KernelIRType::define && c->has_attr(kir::lvalue) && c->has_attr(kir::rvalue)) {
            const string& lhs = c->attrs[kir::lvalue];
            if (!needed.count(lhs)) continue;
            if (!scan_rhs_locals(c->attrs[kir::rvalue])) return false;
            picked.push_back((size_t)i);
        } else if (c->type == KernelIRType::none && c->has_attr(kir::code)) {
            const string& code = c->attrs[kir::code];
            size_t j = 0;
            while (j < code.size() && vec_ident_char(code[j])) j++;
            size_t k = j;
            while (k < code.size() && code[k] == ' ') k++;
            if (!j || k + 1 >= code.size() || code[k + 1] != '=' || !strchr("+-*/%&|^", code[k]))
                continue;
            string lhs = code.substr(0, j);
            if (!needed.count(lhs)) continue;
            if (!scan_rhs_locals(code.substr(k + 2))) return false;
            picked.push_back((size_t)i);
        }
    }
    if (picked.empty()) return false;
    std::reverse(picked.begin(), picked.end());
    // Every picked local must be defined before use (lv is provided by the hoisted wrapper).
    std::unordered_set<string> defined{lv};
    out_stmts.clear();
    for (size_t idx : picked) {
        auto& c = loop->children[idx];
        if (c->type == KernelIRType::define) {
            const string& rhs = c->attrs[kir::rvalue];
            for (size_t i = 0; i < rhs.size();) {
                if (vec_ident_char(rhs[i]) && !isdigit((unsigned char)rhs[i])) {
                    size_t j = i;
                    while (j < rhs.size() && vec_ident_char(rhs[j])) j++;
                    string id = rhs.substr(i, j - i);
                    if (local_defs.count(id) && !defined.count(id)) return false;
                    i = j;
                } else {
                    i++;
                }
            }
            defined.insert(c->attrs[kir::lvalue]);
        } else {
            const string& code = c->attrs[kir::code];
            size_t j = 0;
            while (j < code.size() && vec_ident_char(code[j])) j++;
            string lhs = code.substr(0, j);
            if (!defined.count(lhs)) return false;
            size_t eq = code.find('=');
            const string rhs = code.substr(eq + 1);
            for (size_t i = 0; i < rhs.size();) {
                if (vec_ident_char(rhs[i]) && !isdigit((unsigned char)rhs[i])) {
                    size_t m = i;
                    while (m < rhs.size() && vec_ident_char(rhs[m])) m++;
                    string id = rhs.substr(i, m - i);
                    if (local_defs.count(id) && !defined.count(id)) return false;
                    i = m;
                } else {
                    i++;
                }
            }
        }
        out_stmts.push_back(c->to_string());
    }
    return defined.count(idx_var) != 0;
}

// Extract per-axis dimension expressions `dim_expr[1..rank-1]` from the
// kernel's pre-loop `zstride` (or `ystride` for UnaryOp) chain so every
// runtime guard references only identifiers provably in scope inside `func`.
static bool extract_op_dim_exprs(KernelIR* func, const unordered_map<string, string>& defs,
                                 const string& stride_prefix, int rank,
                                 vector<string>& dim_expr) {
    dim_expr.assign(rank, "");
    if (rank <= 0) return false;
    auto it_last = defs.find(stride_prefix + S(rank - 1));
    if (it_last == defs.end() || vec_trim(it_last->second) != "1") return false;
    if (func->find_define("range0")) dim_expr[0] = "range0";
    for (int d = rank - 1; d >= 1; d--) {
        auto it = defs.find(stride_prefix + S(d - 1));
        if (it == defs.end()) return false;
        string rhs = vec_trim(it->second);
        string expected_lhs = stride_prefix + S(d);
        size_t star = rhs.find('*');
        if (star == string::npos) return false;
        string lhs = vec_trim(rhs.substr(0, star));
        string factor = vec_trim(rhs.substr(star + 1));
        if (lhs != expected_lhs) return false;
        bool is_num = !factor.empty() && std::all_of(factor.begin(), factor.end(),
            [](char c) { return isdigit((unsigned char)c); });
        if (!is_num && (!vec_is_ident(factor) || !func->find_define(factor))) return false;
        dim_expr[d] = factor;
    }
    return true;
}

static void vectorize_flat_loop(KernelIR* ir, KernelIR* func, KernelIR* call, const string& range,
                                FusedOp* fop, PassManager* pm) {
    if (!func->children.size()) return;
    KernelIR* loop = func->children.back().get();
    if (loop->type != KernelIRType::loop || !loop->has_attr(kir::lvalue) || !loop->has_attr(kir::rvalue)) return;
    if (loop->inner.size() < 3 || loop->inner[0]->type != KernelIRType::define
            || loop->inner[1]->type != KernelIRType::none
            || loop->inner[2]->type != KernelIRType::none) return;
    const string lv = loop->attrs[kir::lvalue];
    // The kernel's pointer arguments, by name, and their element types.
    unordered_map<string, string> pointers;
    for (auto& a : func->inner) {
        if (a->type != KernelIRType::define) continue;
        string dtype = a->get_attr(kir::dtype), name = a->get_attr(kir::lvalue);
        if (name.size() < 2 || name.back() != 'p' || dtype.find('*') == string::npos) continue;
        dtype = dtype.substr(0, dtype.find('*'));
        while (dtype.size() && dtype.back() == ' ') dtype.pop_back();
        pointers[name] = dtype;
    }
    // What the index expressions are made of: the function's constants
    // before the loop, and the body's own definitions.
    unordered_map<string, string> defs;
    for (auto& c : func->children)
        if (c.get() != loop && c->type == KernelIRType::define && c->has_attr(kir::rvalue))
            defs[c->attrs[kir::lvalue]] = c->attrs[kir::rvalue];
    for (auto& c : loop->children) {
        if (c->type == KernelIRType::loop || c->type == KernelIRType::func || c->type == KernelIRType::branch) return;
        if (c->type == KernelIRType::define && c->has_attr(kir::rvalue))
            defs[c->attrs[kir::lvalue]] = c->attrs[kir::rvalue];
    }
    // A variable a statement assigns to is not a constant expression.
    for (auto& c : loop->children) {
        if (c->type != KernelIRType::none) continue;
        auto& code = c->get_attr(kir::code);
        size_t j = 0;
        while (j < code.size() && vec_ident_char(code[j])) j++;
        size_t k = j;
        while (k < code.size() && code[k] == ' ') k++;
        if (j && k + 1 < code.size() && code[k+1] == '=' && strchr("+-*/%&|^", code[k]))
            defs.erase(code.substr(0, j));
    }
    // Classify the accesses: at the loop index, or anywhere else.
    struct StridedSite {
        string ptr;
        string idx_var;
        size_t first_use = 0;
        bool inner_contig = false;
        int dsize = 0;
        uint32_t smask = 0;
        int rank = 0;
        string stride_prefix;
        vector<string> dim_expr;
        vector<string> stmts;
        string tag;
    };
    unordered_map<string, int> direct, other, stored;
    unordered_map<string, size_t> strided_first_use;
    for (size_t ci = 0; ci < loop->children.size(); ci++) {
        auto& c = loop->children[ci];
        for (const char* attr : {kir::code, kir::rvalue}) {
            if (!c->has_attr(attr)) continue;
            auto& code = c->attrs[attr];
            for (auto& a : vec_accesses(code, pointers)) {
                string index = vec_trim(code.substr(a.begin + a.name.size() + 1, a.close - a.begin - a.name.size() - 1));
                string resolved = vec_substitute(index, defs);
                bool at_index = false;
                if (resolved.find_first_not_of(" +*()_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") == string::npos) {
                    auto e = expr::make(resolved);
                    at_index = e->simplify()->to_string() == lv;
                }
                (at_index ? direct : other)[a.name]++;
                if (attr == kir::code && a.begin == 0) stored[a.name]++;
                if (!at_index && vec_is_ident(index)) {
                    string key = a.name + "@" + index;
                    if (!strided_first_use.count(key)) strided_first_use[key] = ci;
                }
            }
        }
    }
    // Vector lanes come from the widest element among the vectorised tensors.
    int widest = 0;
    vector<string> vec_ptrs;
    for (auto& kv : direct) {
        if (other.count(kv.first)) continue;
        // read back after its own store: leave the kernel alone
        if (stored.count(kv.first) && stored[kv.first] != kv.second) return;
        uint op_id, opvar_id; Op* op; Var* var;
        string name = kv.first.substr(0, kv.first.size() - 1);
        if (!pm->oc->try_get_op_var_by_name(name, op_id, opvar_id, op, var)) return;
        widest = std::max(widest, (int)var->dsize());
        vec_ptrs.push_back(kv.first);
    }
    if (vec_ptrs.empty() || widest == 0 || widest > 8) return;
    // Not a reduction's target: the kernel that initialises one is left as
    // it is. A float min/max reduction keeps its target as ordered ints for
    // its atomics, and FloatAtomicFixPass -- after this one -- rewrites the
    // initialising stores into that encoding by their `name[index] = ...`
    // spelling, which a vector store does not have. Vectorised, the init
    // kernel wrote plain floats under an integer atomicMax: a max-pooling
    // written `x.reshape(...).max(dims)` came out wrong by whole units.
    for (auto& p : vec_ptrs) {
        if (!stored.count(p)) continue;
        uint op_id, opvar_id; Op* op; Var* var;
        if (pm->oc->try_get_op_var_by_name(p.substr(0, p.size() - 1), op_id, opvar_id, op, var)
                && op->type() == OpType::reduce)
            return;
    }

    // Analyze read-only strided/broadcast accesses (`opK_xi`, `opK_yi`, `opK_ci`)
    // from BinaryOp/UnaryOp/TernaryOp: hoist inner-broadcast loads to one scalar
    // load per vector pack, and promote inner-contiguous broadcast loads to
    // 16-byte vector loads (guarded at runtime with clean scalar fallback).
    static const OpId id_unary = get_op_id("unary");
    static const OpId id_binary = get_op_id("binary");
    static const OpId id_ternary = get_op_id("ternary");
    vector<StridedSite> strided_sites;
    for (auto& kv : strided_first_use) {
        size_t at = kv.first.find('@');
        string pname = kv.first.substr(0, at);
        string idx_var = kv.first.substr(at + 1);
        if (stored.count(pname) || direct.count(pname)) continue;
        uint op_id = 0;
        char role = 0;
        if (!parse_strided_idx_name(idx_var, op_id, role)) continue;
        if (op_id >= fop->ops.size()) continue;
        Op* vop = fop->ops[op_id];
        OpId oid = vop->type_id();
        Var* ivar = nullptr;
        string out_stride_prefix;
        if (oid == id_unary && role == 'x') {
            ivar = vop->input(0);
            out_stride_prefix = "op" + S(op_id) + "_ystride";
        } else if (oid == id_binary && (role == 'x' || role == 'y')) {
            ivar = (role == 'x') ? vop->input(0) : vop->input(1);
            out_stride_prefix = "op" + S(op_id) + "_zstride";
        } else if (oid == id_ternary && (role == 'c' || role == 'x' || role == 'y')) {
            ivar = (role == 'c') ? vop->input(0) : (role == 'x' ? vop->input(1) : vop->input(2));
            out_stride_prefix = "op" + S(op_id) + "_zstride";
        } else {
            continue;
        }
        uint p_op_id, p_opvar_id; Op* p_op; Var* p_var;
        if (!pm->oc->try_get_op_var_by_name(pname.substr(0, pname.size() - 1), p_op_id, p_opvar_id, p_op, p_var))
            continue;
        if (!ivar || ivar != p_var || ivar->is_contiguous()) continue;
        Var* ref_out = vop->output(0);
        if (!ref_out || !ref_out->is_contiguous()) continue;
        int rank = (int)ref_out->shape.size();
        if (rank <= 0 || rank > 32) continue;

        // Confirm `opK_i` simplifies to `lv` and dim expressions are in scope.
        string op_i_name = "op" + S(op_id) + "_i";
        auto it_opi = defs.find(op_i_name);
        if (it_opi == defs.end()) continue;
        string opi_res = vec_substitute(it_opi->second, defs);
        if (opi_res.find_first_not_of(" +*()_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") != string::npos)
            continue;
        if (expr::make(opi_res)->simplify()->to_string() != lv) continue;

        vector<string> dim_expr;
        if (!extract_op_dim_exprs(func, defs, out_stride_prefix, rank, dim_expr)) continue;

        uint32_t smask = ivar->stride_pattern();
        int inner_dim = rank - 1;
        bool inner_contig = (smask & (1u << inner_dim)) != 0;
        int ds = (int)ivar->dsize();
        if (ds != 1 && ds != 2 && ds != 4 && ds != 8) continue;

        string sprefix = "op" + S(op_id) + "_" + string(1, role) + "stride";
        if (inner_contig) {
            if (ds > 8) continue;
            if (rank == 1 && dim_expr[0].empty()) dim_expr[0] = loop->attrs[kir::rvalue];
            if (dim_expr[inner_dim].empty()) continue;
            if (!func->find_define(sprefix + S(inner_dim))) continue;
            bool ok_strides = true;
            for (int d = 0; d < inner_dim; d++) {
                if ((smask & (1u << d)) && !func->find_define(sprefix + S(d))) {
                    ok_strides = false;
                    break;
                }
            }
            if (!ok_strides) continue;
        } else if (smask != 0) {
            int d_last = -1;
            for (int d = inner_dim - 1; d >= 0; d--) {
                if (smask & (1u << d)) { d_last = d; break; }
            }
            bool ok_dims = true;
            for (int d = d_last + 1; d <= inner_dim; d++) {
                if (dim_expr[d].empty()) { ok_dims = false; break; }
            }
            if (!ok_dims) continue;
        }

        vector<string> stmts;
        if (!collect_index_stmts(loop, kv.second, idx_var, lv, pointers, stmts)) continue;

        StridedSite site;
        site.ptr = pname;
        site.idx_var = idx_var;
        site.first_use = kv.second;
        site.inner_contig = inner_contig;
        site.dsize = ds;
        site.smask = smask;
        site.rank = rank;
        site.stride_prefix = sprefix;
        site.dim_expr = std::move(dim_expr);
        site.stmts = std::move(stmts);
        site.tag = pname + "_" + idx_var;
        strided_sites.push_back(std::move(site));
    }
    std::sort(strided_sites.begin(), strided_sites.end(),
              [](const StridedSite& a, const StridedSite& b) { return a.tag < b.tag; });
    for (auto& s : strided_sites) {
        if (s.inner_contig && s.dsize > widest && 16 / s.dsize >= 2)
            widest = s.dsize;
    }
    int lanes = 16 / widest;
    if (lanes < 2) return;
    // Drop any inner-contiguous strided site whose element size cannot fit 16B at `lanes`.
    strided_sites.erase(
        std::remove_if(strided_sites.begin(), strided_sites.end(),
                       [lanes](const StridedSite& s) { return s.inner_contig && lanes * s.dsize > 16; }),
        strided_sites.end());
    std::sort(vec_ptrs.begin(), vec_ptrs.end());
    string V = S(lanes);
    string index_t = loop->inner.size() && loop->inner[0]->type == KernelIRType::define
        ? loop->inner[0]->get_attr(kir::dtype) : "int";

    unordered_map<string, const StridedSite*> site_by_key;
    for (const auto& s : strided_sites) site_by_key[s.ptr + "@" + s.idx_var] = &s;

    // The kernel is rewritten in place: a thread takes `V` consecutive
    // elements while whole vectors last, and the scalar loop does the rest.
    // Where a pointer or broadcast span is not aligned for its vector, the
    // vector part does nothing and the scalar loop does everything -- with a
    // grid sized for vectors, so slower, but the host needs no second kernel.
    string body, body_direct_only;
    for (auto& c : loop->children) {
        string text = c->to_string();
        string text_direct = text;
        auto acc = vec_accesses(text, pointers);
        for (int i = (int)acc.size() - 1; i >= 0; i--) {
            auto& a = acc[i];
            if (std::find(vec_ptrs.begin(), vec_ptrs.end(), a.name) != vec_ptrs.end()) {
                string repl = "reinterpret_cast<" + pointers[a.name] + "*>(&jt_raw_"
                    + a.name + ")[jt_k]";
                text = text.substr(0, a.begin) + repl + text.substr(a.close + 1);
                text_direct = text_direct.substr(0, a.begin) + repl + text_direct.substr(a.close + 1);
                continue;
            }
            string idx = vec_trim(text.substr(a.begin + a.name.size() + 1, a.close - a.begin - a.name.size() - 1));
            auto sit = site_by_key.find(a.name + "@" + idx);
            if (sit != site_by_key.end()) {
                const StridedSite* s = sit->second;
                string repl = s->inner_contig
                    ? ("reinterpret_cast<const " + pointers[a.name] + "*>(&jt_raw_" + s->tag + ")[jt_k]")
                    : ("jt_bcast_" + s->tag);
                text = text.substr(0, a.begin) + repl + text.substr(a.close + 1);
            }
        }
        body += text + "\n";
        if (!strided_sites.empty()) body_direct_only += text_direct + "\n";
    }
    // Each tensor's lanes travel as one CUDA vector type of their size; the
    // body reads and writes them as an array of its element type.
    // Keep contiguous pointer alignment (`aligned`) separate from strided/broadcast
    // hoisting eligibility (`hoist_aligned`) so non-divisible broadcast spans
    // (e.g. 14x14 fp16) still vectorize the contiguous inputs/outputs cleanly.
    string aligned = "true", hoist_aligned = "true";
    string direct_loads, strided_loads, stores;
    for (auto& p : vec_ptrs) {
        uint op_id, opvar_id; Op* op; Var* var;
        pm->oc->try_get_op_var_by_name(p.substr(0, p.size() - 1), op_id, opvar_id, op, var);
        int bytes = lanes * (int)var->dsize();
        string vtype = vec_type_for_bytes(bytes);
        aligned += " && (size_t)" + p + " % " + S(bytes) + " == 0";
        direct_loads += vtype + " jt_raw_" + p;
        if (!stored.count(p))
            direct_loads += " = *reinterpret_cast<const " + vtype + "*>(" + p + " + jt_iv * " + V + ")";
        direct_loads += ";\n";
        if (stored.count(p))
            stores += "*reinterpret_cast<" + vtype + "*>(" + p + " + jt_iv * " + V + ") = jt_raw_" + p + ";\n";
    }
    for (const auto& s : strided_sites) {
        int inner_dim = s.rank - 1;
        if (s.inner_contig) {
            int bytes = lanes * s.dsize;
            string vtype = vec_type_for_bytes(bytes);
            hoist_aligned += " && (size_t)" + s.ptr + " % " + S(bytes) + " == 0";
            hoist_aligned += " && (" + s.stride_prefix + S(inner_dim) + " == 1)";
            // Check either inner_dim % V == 0 with outer active strides % V == 0,
            // or (when inner_dim-1 is active & contiguous with inner_dim) the 2D
            // trailing span (dim[inner-1] * dim[inner]) % V == 0 with earlier strides % V == 0.
            string outer_all = "true";
            for (int d = 0; d < inner_dim; d++) {
                if (s.smask & (1u << d))
                    outer_all += " && ((int64)(" + s.stride_prefix + S(d) + ") % " + V + " == 0)";
            }
            string span_guard = "(((int64)(" + s.dim_expr[inner_dim] + ") % " + V + " == 0) && (" + outer_all + "))";
            if (inner_dim >= 1 && (s.smask & (1u << (inner_dim - 1))) && !s.dim_expr[inner_dim - 1].empty()) {
                string outer_prev = "true";
                for (int d = 0; d < inner_dim - 1; d++) {
                    if (s.smask & (1u << d))
                        outer_prev += " && ((int64)(" + s.stride_prefix + S(d) + ") % " + V + " == 0)";
                }
                span_guard = "(" + span_guard + " || ((" + s.stride_prefix + S(inner_dim - 1)
                    + " == " + s.dim_expr[inner_dim] + ") && (((int64)(" + s.dim_expr[inner_dim - 1]
                    + ") * (int64)(" + s.dim_expr[inner_dim] + ")) % " + V + " == 0) && (" + outer_prev + ")))";
            }
            hoist_aligned += " && " + span_guard;
            strided_loads += index_t + " jt_off_" + s.tag + ";\n{\n" + index_t + " " + lv + " = (" + index_t + ")(jt_iv * " + V + ");\n";
            for (const auto& st : s.stmts) strided_loads += st + "\n";
            strided_loads += "jt_off_" + s.tag + " = " + s.idx_var + ";\n}\n";
            strided_loads += vtype + " jt_raw_" + s.tag + " = *reinterpret_cast<const " + vtype + "*>(" + s.ptr + " + jt_off_" + s.tag + ");\n";
        } else {
            if (s.smask != 0) {
                int d_last = -1;
                for (int d = inner_dim - 1; d >= 0; d--) {
                    if (s.smask & (1u << d)) { d_last = d; break; }
                }
                string span = "(int64)(" + s.dim_expr[d_last + 1] + ")";
                for (int d = d_last + 2; d <= inner_dim; d++)
                    span += " * (int64)(" + s.dim_expr[d] + ")";
                hoist_aligned += " && ((" + span + ") % " + V + " == 0)";
            }
            strided_loads += index_t + " jt_off_" + s.tag + ";\n{\n" + index_t + " " + lv + " = (" + index_t + ")(jt_iv * " + V + ");\n";
            for (const auto& st : s.stmts) strided_loads += st + "\n";
            strided_loads += "jt_off_" + s.tag + " = " + s.idx_var + ";\n}\n";
            strided_loads += pointers[s.ptr] + " jt_bcast_" + s.tag + " = " + s.ptr + "[jt_off_" + s.tag + "];\n";
        }
    }
    const string range_expr = loop->attrs[kir::rvalue];
    string vec_code = "const int64 jt_vecs = (" + aligned + ") ? (int64)(" + range_expr + ") / " + V + " : 0;\n";
    if (strided_sites.empty()) {
        vec_code += "for (int64 jt_iv = (int64)tid0; jt_iv < jt_vecs; jt_iv += (int64)tnum0) {\n" + direct_loads +
            "#pragma unroll\nfor (int jt_k = 0; jt_k < " + V + "; jt_k++) {\n" +
            index_t + " " + lv + " = (" + index_t + ")(jt_iv * " + V + " + jt_k);\n" + body + "}\n" + stores + "}\n";
    } else {
        vec_code += "if (" + hoist_aligned + ") {\n"
            "for (int64 jt_iv = (int64)tid0; jt_iv < jt_vecs; jt_iv += (int64)tnum0) {\n" + direct_loads + strided_loads +
            "#pragma unroll\nfor (int jt_k = 0; jt_k < " + V + "; jt_k++) {\n" +
            index_t + " " + lv + " = (" + index_t + ")(jt_iv * " + V + " + jt_k);\n" + body + "}\n" + stores + "}\n"
            "} else {\n"
            "for (int64 jt_iv = (int64)tid0; jt_iv < jt_vecs; jt_iv += (int64)tnum0) {\n" + direct_loads +
            "#pragma unroll\nfor (int jt_k = 0; jt_k < " + V + "; jt_k++) {\n" +
            index_t + " " + lv + " = (" + index_t + ")(jt_iv * " + V + " + jt_k);\n" + body_direct_only + "}\n" + stores + "}\n"
            "}\n";
    }
    vec_code += "const int64 jt_tail_start = jt_vecs * " + V + ";\n"
        "const int64 jt_remaining = (int64)(" + range_expr + ") - jt_tail_start;\n";
    // The scalar remainder/fallback loop strides in 64-bit arithmetic so
    // `jt_tail_start + tid0` and `jt_t + stride` never wrap signed 32-bit
    // index_t when `range` is near INT32_MAX, while keeping `lv` as `index_t`.
    const string tail_var = "jt_t_" + lv;
    loop->attrs[kir::lvalue] = tail_var;
    loop->inner[0]->try_parse_define("int64 " + tail_var + " = (int64)tid0;");
    loop->inner[1]->attrs[kir::code] = tail_var + " < jt_remaining;";
    loop->inner[2]->attrs[kir::code] = tail_var + "+=(int64)gridDim.x*blockDim.x;";
    loop->push_front(index_t + " " + lv + " = (" + index_t + ")(jt_tail_start + " + tail_var + ");");
    func->insert(func->children.size() - 1, vec_code, true);

    // A grid for the vectors.
    string r = "((int64)(" + range + ") / " + V + ")";
    auto tn0 = call->find_define("tn0");
    auto p1 = call->find_define("p1");
    if (!tn0 || !p1) return;
    tn0->attrs[kir::rvalue] = "std::min(NanoVector::get_nbits(" + r + "-1)-1, 30)";
    p1->attrs[kir::rvalue] = "(int)std::max(std::min((" + r + "+255)/256, (int64)std::max(thread_num/256, 1)), (int64)1)";
}

// Vectorize the contiguous innermost loop of a multi-dimensional CUDA loop nest
// (e.g. non-collapsed BroadcastToOp + elementwise nests where MergeLoopVarPass
// keeps >= 2 loops). Each thread processes `V` consecutive inner elements with
// 16-byte loads/stores for unit-stride operands and a single hoisted scalar load
// for inner-broadcast operands; unaligned rows and tails fall back to the scalar loop.
static bool expr_mentions_sym(const expr::Expr* e, const string& sym) {
    if (!e) return false;
    if (e->is_sym()) return e->str == sym;
    for (const auto& ch : e->children) {
        if (expr_mentions_sym(ch.get(), sym)) return true;
    }
    return false;
}

static bool expr_is_zero_lit(const expr::Expr* e) {
    return e && e->is(expr::_int) && e->as_int() == 0;
}

static bool expr_has_call(const expr::Expr* e) {
    if (!e) return false;
    if (e->is(expr::_call)) return true;
    for (const auto& ch : e->children) {
        if (expr_has_call(ch.get())) return true;
    }
    return false;
}

// Structural affine matcher proving `e == base_out + coeff_out * lv` where
// `base_out` has zero occurrences of `lv`. Handles collapsed n-ary `+`/`*`,
// binary `-`, unary `+/-`, and constant integer multipliers on `lv` without
// relying on symbolic cancellation in `Expr::simplify()`.
static bool match_affine_in_lv(const expr::Expr* e, const string& lv,
                               int64_t& coeff_out, unique_ptr<expr::Expr>& base_out) {
    if (!e || expr_has_call(e)) return false;
    if (!expr_mentions_sym(e, lv)) {
        coeff_out = 0;
        base_out = const_cast<expr::Expr*>(e)->clone();
        return true;
    }
    if (e->is_sym()) {
        if (e->str != lv) return false;
        coeff_out = 1;
        base_out = expr::make("0");
        return true;
    }
    if (e->is(expr::_unary_op) && e->children.size() == 1) {
        if (e->str == "+") {
            return match_affine_in_lv(e->children[0].get(), lv, coeff_out, base_out);
        }
        if (e->str == "-") {
            if (!match_affine_in_lv(e->children[0].get(), lv, coeff_out, base_out))
                return false;
            coeff_out = -coeff_out;
            if (!expr_is_zero_lit(base_out.get())) {
                base_out = expr::make_op("-", expr::make("0"), std::move(base_out));
            }
            return true;
        }
        return false;
    }
    if (e->is(expr::_binary_op)) {
        if (e->str == "+" && e->children.size() >= 2) {
            int64_t total_c = 0;
            unique_ptr<expr::Expr> total_b;
            for (const auto& ch : e->children) {
                int64_t c = 0;
                unique_ptr<expr::Expr> b;
                if (!match_affine_in_lv(ch.get(), lv, c, b)) return false;
                total_c += c;
                if (!expr_is_zero_lit(b.get())) {
                    if (!total_b) total_b = std::move(b);
                    else total_b = expr::make_op("+", std::move(total_b), std::move(b));
                }
            }
            coeff_out = total_c;
            base_out = total_b ? std::move(total_b) : expr::make("0");
            return true;
        }
        if (e->str == "-" && e->children.size() == 2) {
            int64_t c0 = 0, c1 = 0;
            unique_ptr<expr::Expr> b0, b1;
            if (!match_affine_in_lv(e->children[0].get(), lv, c0, b0)) return false;
            if (!match_affine_in_lv(e->children[1].get(), lv, c1, b1)) return false;
            coeff_out = c0 - c1;
            if (expr_is_zero_lit(b1.get())) {
                base_out = std::move(b0);
            } else if (expr_is_zero_lit(b0.get())) {
                base_out = expr::make_op("-", expr::make("0"), std::move(b1));
            } else {
                base_out = expr::make_op("-", std::move(b0), std::move(b1));
            }
            return true;
        }
        if (e->str == "*" && e->children.size() >= 2) {
            int lv_idx = -1;
            int64_t factor = 1;
            for (size_t i = 0; i < e->children.size(); ++i) {
                if (expr_mentions_sym(e->children[i].get(), lv)) {
                    if (lv_idx >= 0) return false; // non-linear in lv
                    lv_idx = (int)i;
                } else {
                    if (!e->children[i]->is(expr::_int)) return false;
                    factor *= (int64_t)e->children[i]->as_int();
                }
            }
            if (lv_idx < 0) return false;
            int64_t c = 0;
            unique_ptr<expr::Expr> b;
            if (!match_affine_in_lv(e->children[lv_idx].get(), lv, c, b)) return false;
            coeff_out = factor * c;
            if (factor == 0 || expr_is_zero_lit(b.get())) {
                base_out = expr::make("0");
            } else if (factor == 1) {
                base_out = std::move(b);
            } else {
                base_out = expr::make_op("*", expr::make(S(factor)), std::move(b));
            }
            return true;
        }
    }
    return false;
}

static void vectorize_inner_loop(KernelIR* func, KernelIR* call,
                                 const vector<KernelIR*>& new_loops,
                                 const vector<string>& ranges,
                                 PassManager* pm) {
    if (new_loops.size() < 2) return;
    const uint d_in = (uint)new_loops.size() - 1;
    KernelIR* parent = new_loops[d_in - 1];
    KernelIR* inner = new_loops[d_in];
    if (inner->type != KernelIRType::loop || !inner->has_attr(kir::lvalue) || !inner->has_attr(kir::rvalue))
        return;
    if (parent->children.empty() || parent->children.back().get() != inner) return;
    if (inner->inner.size() < 3 || inner->inner[0]->type != KernelIRType::define
            || inner->inner[1]->type != KernelIRType::none
            || inner->inner[2]->type != KernelIRType::none) return;
    const string lv = inner->attrs[kir::lvalue];
    const string inner_range = inner->attrs[kir::rvalue];

    unordered_map<string, string> pointers;
    for (auto& a : func->inner) {
        if (a->type != KernelIRType::define) continue;
        string dtype = a->get_attr(kir::dtype), name = a->get_attr(kir::lvalue);
        if (name.size() < 2 || name.back() != 'p' || dtype.find('*') == string::npos) continue;
        dtype = dtype.substr(0, dtype.find('*'));
        while (dtype.size() && dtype.back() == ' ') dtype.pop_back();
        pointers[name] = dtype;
    }
    if (pointers.empty()) return;

    unordered_map<string, string> defs;
    for (auto& c : func->children)
        if (c.get() != new_loops[0] && c->type == KernelIRType::define && c->has_attr(kir::rvalue))
            defs[c->attrs[kir::lvalue]] = c->attrs[kir::rvalue];
    for (uint d = 0; d < d_in; d++) {
        for (auto& c : new_loops[d]->children) {
            if (c.get() == new_loops[d + 1]) break;
            if (c->type == KernelIRType::define && c->has_attr(kir::rvalue))
                defs[c->attrs[kir::lvalue]] = c->attrs[kir::rvalue];
        }
    }
    for (auto& c : inner->children) {
        if (c->type == KernelIRType::loop || c->type == KernelIRType::func || c->type == KernelIRType::branch)
            return;
        if (c->type == KernelIRType::define && c->has_attr(kir::rvalue))
            defs[c->attrs[kir::lvalue]] = c->attrs[kir::rvalue];
    }
    for (auto& c : inner->children) {
        if (c->type != KernelIRType::none) continue;
        auto& code = c->get_attr(kir::code);
        size_t j = 0;
        while (j < code.size() && vec_ident_char(code[j])) j++;
        size_t k = j;
        while (k < code.size() && code[k] == ' ') k++;
        if (j && k + 1 < code.size() && code[k + 1] == '=' && strchr("+-*/%&|^", code[k]))
            defs.erase(code.substr(0, j));
    }

    std::unordered_set<string> inner_locals;
    for (auto& c : inner->children)
        if (c->type == KernelIRType::define && c->has_attr(kir::lvalue))
            inner_locals.insert(c->attrs[kir::lvalue]);
    auto mentions_inner_local = [&](const string& expr_s) -> bool {
        for (const auto& loc : inner_locals)
            if (vec_contains_ident(expr_s, loc)) return true;
        return false;
    };

    unordered_map<string, string> unit_base;
    unordered_map<string, string> bcast_idx;
    unordered_map<string, int> access_cnt, stored;
    std::unordered_set<string> rejected;
    for (auto& c : inner->children) {
        for (const char* attr : {kir::code, kir::rvalue}) {
            if (!c->has_attr(attr)) continue;
            auto& code = c->attrs[attr];
            // Never hoist loads/stores out of conditional expressions (?:, &&, ||),
            // e.g. ReindexOp bounds guards `check_overflow ? 0 : xp[xid]`.
            const bool is_guarded_expr =
                (code.find('?') != string::npos) ||
                (code.find("&&") != string::npos) ||
                (code.find("||") != string::npos);
            for (auto& a : vec_accesses(code, pointers)) {
                bool is_store = (attr == kir::code && a.begin == 0);
                access_cnt[a.name]++;
                if (is_store) stored[a.name]++;
                if (is_guarded_expr) {
                    rejected.insert(a.name);
                    continue;
                }
                string index = vec_trim(code.substr(a.begin + a.name.size() + 1, a.close - a.begin - a.name.size() - 1));
                string resolved = vec_substitute(index, defs);
                if (resolved.find_first_not_of(" +*-()_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") != string::npos) {
                    rejected.insert(a.name);
                    continue;
                }
                auto e = expr::make(resolved)->simplify();
                int64_t coeff = 0;
                unique_ptr<expr::Expr> base_expr;
                if (!match_affine_in_lv(e.get(), lv, coeff, base_expr)) {
                    rejected.insert(a.name);
                    continue;
                }
                auto e0 = base_expr->simplify();
                string e0s = e0->to_string(true);
                if (coeff == 0) {
                    if (is_store) return; // loop-invariant store cannot be vectorized safely
                    if (vec_contains_ident(e0s, lv) || mentions_inner_local(e0s)
                            || unit_base.count(a.name)
                            || (bcast_idx.count(a.name) && bcast_idx[a.name] != e0s)) {
                        rejected.insert(a.name);
                    } else {
                        bcast_idx[a.name] = e0s;
                    }
                    continue;
                }
                if (coeff != 1 || vec_contains_ident(e0s, lv) || mentions_inner_local(e0s)) {
                    rejected.insert(a.name);
                    continue;
                }
                if (bcast_idx.count(a.name) || (unit_base.count(a.name) && unit_base[a.name] != e0s)) {
                    rejected.insert(a.name);
                } else {
                    unit_base[a.name] = e0s;
                }
            }
        }
    }

    int widest = 0;
    vector<string> vec_ptrs, bcast_ptrs;
    for (auto& kv : unit_base) {
        const string& pname = kv.first;
        if (rejected.count(pname)) continue;
        // Read-after-write on same pointer inside body: leave the loop alone.
        if (stored.count(pname) && stored[pname] != access_cnt[pname]) return;
        uint op_id, opvar_id; Op* vop; Var* var;
        if (!pm->oc->try_get_op_var_by_name(pname.substr(0, pname.size() - 1), op_id, opvar_id, vop, var))
            return;
        if (stored.count(pname) && vop->type() == OpType::reduce) return;
        int ds = (int)var->dsize();
        if (ds != 1 && ds != 2 && ds != 4 && ds != 8) continue;
        widest = std::max(widest, ds);
        vec_ptrs.push_back(pname);
    }
    if (vec_ptrs.empty() || widest == 0 || widest > 8) return;
    int lanes = 16 / widest;
    if (lanes < 2) return;
    for (auto& kv : bcast_idx) {
        if (!rejected.count(kv.first) && !stored.count(kv.first))
            bcast_ptrs.push_back(kv.first);
    }
    std::sort(vec_ptrs.begin(), vec_ptrs.end());
    std::sort(bcast_ptrs.begin(), bcast_ptrs.end());

    const string V = S(lanes);
    const string index_t = inner->inner.size() && inner->inner[0]->type == KernelIRType::define
        ? inner->inner[0]->get_attr(kir::dtype) : "int";
    const string tid = "tid" + S(d_in);
    const string tnum = "tnum" + S(d_in);

    string body;
    for (auto& c : inner->children) {
        string text = c->to_string();
        auto acc = vec_accesses(text, pointers);
        for (int i = (int)acc.size() - 1; i >= 0; i--) {
            auto& a = acc[i];
            if (std::find(vec_ptrs.begin(), vec_ptrs.end(), a.name) != vec_ptrs.end()) {
                text = text.substr(0, a.begin) + "reinterpret_cast<" + pointers[a.name] + "*>(&jt_raw_"
                    + a.name + ")[jt_k]" + text.substr(a.close + 1);
            } else if (std::find(bcast_ptrs.begin(), bcast_ptrs.end(), a.name) != bcast_ptrs.end()) {
                text = text.substr(0, a.begin) + "jt_bcast_" + a.name + text.substr(a.close + 1);
            }
        }
        body += text + "\n";
    }

    string base_defs, aligned = "true", loads, stores;
    for (const auto& p : vec_ptrs) {
        uint op_id, opvar_id; Op* vop; Var* var;
        pm->oc->try_get_op_var_by_name(p.substr(0, p.size() - 1), op_id, opvar_id, vop, var);
        int bytes = lanes * (int)var->dsize();
        string vtype = vec_type_for_bytes(bytes);
        base_defs += "const int64 jt_base_" + p + " = (int64)(" + unit_base[p] + ");\n";
        aligned += " && (size_t)(" + p + " + jt_base_" + p + ") % " + S(bytes) + " == 0";
        loads += vtype + " jt_raw_" + p;
        if (!stored.count(p))
            loads += " = *reinterpret_cast<const " + vtype + "*>(" + p + " + jt_base_" + p + " + jt_iv * " + V + ")";
        loads += ";\n";
        if (stored.count(p))
            stores += "*reinterpret_cast<" + vtype + "*>(" + p + " + jt_base_" + p + " + jt_iv * " + V + ") = jt_raw_" + p + ";\n";
    }
    for (const auto& p : bcast_ptrs) {
        loads += pointers[p] + " jt_bcast_" + p + " = " + p + "[" + bcast_idx[p] + "];\n";
    }

    string vec_code = base_defs
        + "const int64 jt_vecs = (" + aligned + ") ? (int64)(" + inner_range + ") / " + V + " : 0;\n"
        + "for (int64 jt_iv = (int64)" + tid + "; jt_iv < jt_vecs; jt_iv += (int64)" + tnum + ") {\n"
        + loads
        + "#pragma unroll\nfor (int jt_k = 0; jt_k < " + V + "; jt_k++) {\n"
        + index_t + " " + lv + " = (" + index_t + ")(jt_iv * " + V + " + jt_k);\n"
        + body + "}\n" + stores + "}\n"
        + "const int64 jt_tail_start = jt_vecs * " + V + ";\n"
        + "const int64 jt_remaining = (int64)(" + inner_range + ") - jt_tail_start;\n";

    const string tail_var = "jt_t_" + lv;
    inner->attrs[kir::lvalue] = tail_var;
    inner->inner[0]->try_parse_define("int64 " + tail_var + " = (int64)" + tid + ";");
    inner->inner[1]->attrs[kir::code] = tail_var + " < jt_remaining;";
    inner->inner[2]->attrs[kir::code] = tail_var + "+=(int64)" + tnum + ";";
    inner->push_front(index_t + " " + lv + " = (" + index_t + ")(jt_tail_start + " + tail_var + ");");
    parent->insert(parent->children.size() - 1, vec_code, true);

    // Rebalance thread budget: innermost loop needs range/V threads, freeing
    // the remaining factor of V threads for the outer loops.
    if (auto tn_in = call->find_define("tn" + S(d_in))) {
        tn_in->attrs[kir::rvalue] = "get_thread_range_log(thread_num_left, std::max((int64)("
            + ranges[d_in] + ") / " + V + ", (int64)1))";
    }
}


// Rewrite `e` -- an index expression of a store -- in terms of the enclosing
// loop variables, replacing every symbol by its definition. A loop induction
// variable becomes "init + loop_cnt*stride", where loop_cnt stands for the
// iteration number, so that the caller can ask whether the address depends on
// a given thread dimension.
//
// Side effect: ir->attrs[kir::rely] is set to a comma separated list of the loop
// variables the expression turned out to depend on. AtomicTunerPass reads it.
unique_ptr<expr::Expr> expand_offset_expr(KernelIR* ir, expr::Expr* e) {
    auto ret = e->clone();
    string rely = ",";
    std::function<void(expr::Expr*)> func = [&](expr::Expr* node) {
        if (!node->is_sym()) return;
        auto def = ir->find_define(node->str);
        if (!def) return;
        ASSERT(def->type == KernelIRType::define);
        if (!def->has_attr(kir::rvalue)) return;
        auto& rvalue = def->attrs[kir::rvalue];
        // defined in the header of an enclosing statement
        if (def->father && def->flist == &def->father->inner) {
            if (def->father->type == KernelIRType::func) return;
            if (def->father->type != KernelIRType::loop) return;
            LOGvvvv << "expand loop expr" << def->father->inner;
            // the loop must look like "for (T i=init; i<range; i+=stride)"
            vector<unique_ptr<expr::Expr>> matches;
            if (!expr::match(expr::make(def->father->inner.at(1)->require_attr(kir::code)).get(),
                             expr::make(node->str + "<range").get(), {"range"}, {}, matches))
                return;
            rely += node->str + ",";
            vector<unique_ptr<expr::Expr>> stride_match;
            if (expr::match(expr::make(def->father->inner.at(2)->require_attr(kir::code)).get(),
                            expr::make(node->str + "++").get())) {
                stride_match.push_back(expr::make("1"));
            } else if (!expr::match(expr::make(def->father->inner.at(2)->require_attr(kir::code)).get(),
                                    expr::make(node->str + "+=stride").get(), {"stride"}, {}, stride_match))
                return;
            auto new_expr = expr::make_op("+", expr::make(rvalue),
                expr::make_op("*", expr::make("loop_cnt"), stride_match.at(0)->clone()));
            node->swap(new_expr.get());
            return;
        }
        node->swap(expr::make(rvalue).get());
        // the substituted rvalue may itself be a bare symbol
        if (!node->children.size()) func(node);
    };
    ret->dfs(func);
    ir->attrs[kir::rely] = rely;
    return ret;
}

// After the loop nest has been strip-mined across threads, a statement of the
// form "a[i] = f(a[i], b)" is only safe if every thread writes a different
// address. Decide that per statement, and turn the unsafe ones into atomics.
//
// force_atomic short-circuits the analysis (reindex_reduce can alias
// arbitrarily, so its stores are always atomic).
static void replace_with_atomic(KernelIR* ir, bool is_cuda, int parallel_depth, bool force_atomic) {
    ir->dfs([&](unique_ptr<KernelIR>& stmt) {
        if (stmt->type != KernelIRType::none) return;
        if (!stmt->has_attr(kir::code)) return;
        auto& code = stmt->attrs[kir::code];
        auto e = expr::make(code.substr(0, code.size() - 1));
        vector<unique_ptr<expr::Expr>> matches;
        auto pattern = expr::make("a=b");
        if (!expr::match(e.get(), pattern.get(), {"a", "b"}, {}, matches)) return;
        // only self-updating statements can race
        bool is_self_update = 0;
        matches[1]->dfs([&](expr::Expr* sub) {
            if (sub->to_string() == matches[0]->to_string()) is_self_update = 1;
        });
        if (!is_self_update) return;
        vector<unique_ptr<expr::Expr>> ptr_and_offset;
        if (!expr::match(matches[0].get(), expr::make("a[b]").get(), {"a", "b"}, {}, ptr_and_offset)) return;
        LOGvvvv << "ptr_and_offset" << ptr_and_offset;
        auto offset = expand_offset_expr(stmt.get(), ptr_and_offset.at(1).get())->simplify();
        LOGvvvv << "rely" << stmt->get_attr(kir::rely);
        LOGvvvv << "full offset expr" << offset->to_string(1);
        bool need_atomic = force_atomic;
        // The offset must look like (tid{d} + tnum{d}*a)*b + c for every
        // thread dimension d, with a and b non-zero: only then does changing
        // tid{d} always change the address.
        for (int d = 0; d < parallel_depth; d++) {
            vector<unique_ptr<expr::Expr>> m;
            if (!expr::match(offset.get(),
                    expr::make("(tid" + S(d) + "+tnum" + S(d) + "*a)*b+c").get(),
                    {"a", "b", "c"}, {"tid" + S(d)}, m)) {
                LOGvvvv << "offset" << offset << "not match, need atomic";
                need_atomic = true;
                break;
            }
            if (m[0]->to_string() == "0" || m[1]->to_string() == "0") {
                LOGvvvv << "offset" << offset << "has zero matched, need atomic";
                need_atomic = true;
                break;
            }
            LOGvvvv << "atomic optimize match:" << d << m;
            // this dimension is proven distinct, drop it and check the next
            offset = offset->assign_symbol({{"tid" + S(d), "0"}})->simplify();
            LOGvvvv << "new offset" << offset;
        }
        if (!need_atomic) return;
        auto try_atomic = [&](const string& pat, const vector<string>& syms,
                              const string& cpu_code, const string& cuda_code) -> bool {
            auto pattern = expr::make(pat);
            if (!expr::match(e.get(), pattern.get(), syms, {}, matches)) return false;
            unordered_map<string, string> smap;
            for (uint i = 0; i < syms.size(); i++) smap[syms[i]] = matches[i]->to_string();
            code = OpCompiler::precompile(smap, is_cuda ? cuda_code : cpu_code) + ";";
            LOGvvvv << "matched" << matches << code;
            return true;
        };
        if (try_atomic("a=a+b", {"a", "b"}, "cpu_atomic_add(&@a,@b)", "atomicAdd(&@a,@b)") ||
            try_atomic("a=a-b", {"a", "b"}, "cpu_atomic_sub(&@a,@b)", "atomicSub(&@a,@b)") ||
            try_atomic("a=a*b", {"a", "b"}, "cpu_atomic_mul(&@a,@b)", "cuda_atomic_mul(&@a,@b)") ||
            // jittor::_max / jittor::_min are what the common expression
            // table emits now (type/minmax_compute.h). The match is literal,
            // so this list has to be kept in step with those rows: a spelling
            // that is not here does not quietly lose the atomic, it reaches
            // the `Expr not match` below, which is fatal. The `std::max` and
            // `::max` forms stay because the float16 table still emits them.
            try_atomic("a=jittor::_max(T(a),T(b))", {"a", "b", "T"},
                "cpu_atomic_max(&@a,@T@@(@b))", "cuda_atomic_max(&@a,@T@@(@b))") ||
            try_atomic("a=jittor::_min(T(a),T(b))", {"a", "b", "T"},
                "cpu_atomic_min(&@a,@T@@(@b))", "cuda_atomic_min(&@a,@T@@(@b))") ||
            try_atomic("a=std::max(T(a),T(b))", {"a", "b", "T"},
                "cpu_atomic_max(&@a,@T@@(@b))", "cuda_atomic_max(&@a,@T@@(@b))") ||
            try_atomic("a=::max(T(a),T(b))", {"a", "b", "T"},
                "cpu_atomic_max(&@a,@T@@(@b))", "cuda_atomic_max(&@a,@T@@(@b))") ||
            try_atomic("a=std::min(T(a),T(b))", {"a", "b", "T"},
                "cpu_atomic_min(&@a,@T@@(@b))", "cuda_atomic_min(&@a,@T@@(@b))") ||
            try_atomic("a=::min(T(a),T(b))", {"a", "b", "T"},
                "cpu_atomic_min(&@a,@T@@(@b))", "cuda_atomic_min(&@a,@T@@(@b))") ||
            try_atomic("a=a&b", {"a", "b"}, "cpu_atomic_and(&@a,@b)", "atomicAnd(&@a,@b)") ||
            try_atomic("a=a|b", {"a", "b"}, "cpu_atomic_or(&@a,@b)", "atomicOr(&@a,@b)") ||
            try_atomic("a=a^b", {"a", "b"}, "cpu_atomic_xor(&@a,@b)", "atomicXor(&@a,@b)") ||
            try_atomic("a=a&&b", {"a", "b"}, "cpu_atomic_and(&@a,bool(@b))", "atomicAnd(&@a,bool(@b))") ||
            try_atomic("a=a||b", {"a", "b"}, "cpu_atomic_or(&@a,bool(@b))", "atomicOr(&@a,bool(@b))") ||
            // A bool result spells the same two reductions with the cast the
            // binary table puts on a bool output.
            try_atomic("a=bool(a&&b)", {"a", "b"}, "cpu_atomic_and(&@a,bool(@b))", "atomicAnd(&@a,bool(@b))") ||
            try_atomic("a=bool(a||b)", {"a", "b"}, "cpu_atomic_or(&@a,bool(@b))", "atomicOr(&@a,bool(@b))") ||
            try_atomic("a=((bool(a))!=(bool(b)))", {"a", "b"},
                "cpu_atomic_xor(&@a,bool(@b))", "atomicXor(&@a,bool(@b))") ||
            // The same XOR when the result dtype is bool: the tables wrap a
            // bool output in a cast, so a float logical-xor reduction (which
            // returns bool) arrives as
            // `a=bool((bool(a))!=(bool(b)))` and the pattern above no longer
            // matches. Without this the whole fused operator failed with
            // "Expr not match" for float32/float64 on CUDA.
            try_atomic("a=bool((bool(a))!=(bool(b)))", {"a", "b"},
                "cpu_atomic_xor(&@a,bool(@b))", "atomicXor(&@a,bool(@b))"))
            return;
        LOGf << "Expr not match" << e;
    });
}

// largest power of two not greater than v
int round_down_pow2(int v) {
    return 1 << (NanoVector::get_nbits(v) - 2);
}

// 256, not the 1024 this used to default to.  `cuda_thread_num` is written into
// the kernel's `__launch_bounds__` as well as its launch shape, so a wide block
// caps registers per thread on top of costing occupancy.  Measured on an H20
// (sm_90) over the thirteen meta-operator shapes in the meta-operator benchmark,
// 256 is the best or within noise of the best in every one of them, and no shape
// regressed: elementwise and broadcast gain 1.5x-4x, the reductions 1.0x-1.2x.
// 512 is a close second; 64 and 128 lose on the axis reductions.
int cuda_block_width(FusedOp* op) {
    return round_down_pow2(op->get_loop_option("cuda_thread_num", 256));
}

void ParallelPass::run() {
    auto parallel = op->get_loop_option("parallel");
    auto fix_thread_num = op->get_loop_option("fix_thread_num", 0);
    bool is_cuda = op->executes_on_accelerator();
    if (is_cuda) parallel = 1;
    if (!parallel) return;
    int default_block_num = 256;
    for (auto arch : cuda_archs) {
        if (arch >= 80) default_block_num = 2048;
    }
    int block_num = round_down_pow2(op->get_loop_option("cuda_block_num", default_block_num));
    int cuda_thread_num = cuda_block_width(op);
    bool has_cpu_thread_num = op->loop_options->count("cpu_thread_num");
    int cpu_thread_num = round_down_pow2(op->get_loop_option("cpu_thread_num", omp_get_max_threads()));
    string cpu_thread_expr = has_cpu_thread_num ? S(cpu_thread_num) : "omp_get_max_threads()";
    int max_parallel_depth;
    if (!is_cuda) {
        ir->push_front("#include \"type/cpu_atomic.h\"", &ir->before);
        ir->push_front("#include <omp.h>", &ir->before);
        max_parallel_depth = op->get_loop_option("max_parallel_depth", 2);
        auto* lva = pm->get_pass<LoopVarAnalyzePass>();
        auto number_of_ranges = lva->number_of_ranges;
        // leave the innermost range serial unless the user asked otherwise
        if (!op->loop_options->count("max_parallel_depth")) {
            if (number_of_ranges <= max_parallel_depth) max_parallel_depth = number_of_ranges - 1;
        }
        if (max_parallel_depth <= 0) return;
    } else {
        ir->push_front("#include \"helper_cuda.h\"", &ir->before);
        ir->push_front("#include \"type/cuda_limits.h\"", &ir->before);
        ir->push_front("#include <jittor_accelerator.h>", &ir->before);
        max_parallel_depth = op->get_loop_option("max_parallel_depth", 4);
        // A nest that MergeLoopVar could not flatten -- a [2]*20 state times
        // broadcasts that each vary along a different axis -- keeps one loop
        // per axis. Four parallel levels of extent 2 are 16 threads, each
        // walking the other 2^16 iterations alone (a 50-op fused kernel took
        // 9.4 ms). Parallelize the whole nest instead, as fuse_transpose does:
        // the thread budget goes to the innermost loops first, so loops with
        // large extents are unaffected.
        if (!op->loop_options->count("max_parallel_depth")) {
            auto* lva = pm->get_pass<LoopVarAnalyzePass>();
            if (lva->number_of_ranges > max_parallel_depth)
                max_parallel_depth = std::min(lva->number_of_ranges, 32);
        }
    }
    ir->push_back("#pragma GCC diagnostic ignored \"-Wunused-function\"", &ir->before, true);
    ir->push_back(get_thread_range_log_src, &ir->before, true);
    for (uint i = 0; i < ir->children.size(); i++) {
        auto& call = ir->children[i];
        if (!call->has_attr(kir::loop_func)) continue;
        auto& func_name = call->attrs[kir::loop_func];
        uint j = 0;
        while (j < ir->before.size() && !ir->before[j]->check_attr(kir::lvalue, func_name)) j++;
        ASSERT(j < ir->before.size()) << "loop func" << func_name << "not found.";
        auto& func = ir->before[j];
        auto loop = func->children.back().get();
        ASSERTop(loop->type, ==, KernelIRType::loop);
        ASSERT(func->children.size() == 1 ||
               func->children[func->children.size() - 2]->type != KernelIRType::loop);

        // Walk down the loop nest, collecting the ranges and strides of the
        // outermost `max_parallel_depth` loops. Stop at the first loop whose
        // header we do not recognise.
        vector<KernelIR*> loops;
        vector<string> ranges, strides;
        for (int d = 0; d < max_parallel_depth; d++) {
            if (!loop->has_attr(kir::rvalue)) break;
            if (!loop->has_attr(kir::lvalue)) break;
            auto& lvalue = loop->attrs[kir::lvalue];
            auto& step_code = loop->inner[2]->attrs[kir::code];
            string range = loop->attrs[kir::rvalue];
            if (loop->has_attr(kir::split_id)) {
                // SplitLoopPass bounds a split-off loop by
                // `::min(range{i}-id{i}, stride{i})`, which is defined inside
                // the outer loop and so is not visible where the grid is
                // sized. `stride{i}` is its upper bound and is visible there;
                // a thread handed an id past the live range fails the
                // unchanged `id < range{j}` condition.
                range = "stride" + loop->attrs[kir::split_id];
            }
            if (step_code == lvalue + "++;") {
                strides.push_back("1");
            } else {
                if (!loop->has_attr(kir::rvalue2)) break;
                auto& stride = loop->attrs[kir::rvalue2];
                if (step_code != lvalue + "+=" + stride + ";") break;
                strides.push_back(stride);
            }
            ranges.push_back(range);
            loops.push_back(loop);
            LOGvvvv << "Parallel loop dep=" >> d << "range=" >> ranges.back()
                    << "stride=" >> strides.back() << "code:" << loop->inner;
            if (loop->children.size() == 1 && loop->children[0]->type == KernelIRType::loop) {
                loop = loop->children[0].get();
            } else {
                break;
            }
        }
        (void)get_thread_range_log;

        // new_block replaces the call site, new_func the kernel function
        KernelIR new_block("{}");
        auto new_call = call->clone();
        auto new_func = func->clone();
        vector<KernelIR*> new_loops;
        loop = new_func->children.back().get();
        for (uint d = 0; d < loops.size(); d++) {
            new_loops.push_back(loop);
            if (loop->children.size() == 0) break;
            loop = loop->children[0].get();
        }
        auto& call_code = new_call->attrs[kir::code];
        string total_thread_num = is_cuda ? S(block_num * cuda_thread_num) : cpu_thread_expr;
        // a range may be a variable; use its definition so the expression is
        // valid at the call site
        for (auto& range : ranges) {
            auto e = expr::make(range);
            if (!e->is(expr::_number)) {
                auto def = func->find_define(range);
                ASSERT(def);
                if (def->has_attr(kir::rvalue)) range = def->attrs[kir::rvalue];
            }
        }
        string total_range = ranges.at(0);
        for (uint k = 1; k < ranges.size(); k++) total_range += "*" + ranges[k];

        // Thread range setup, from the innermost dimension outwards, so the
        // innermost loop gets the low bits of the thread id.
        new_block.push_back("int thread_num=" + total_thread_num + ";");
        new_block.push_back("int thread_num_left=thread_num;");
        for (int d = new_loops.size() - 1; d >= 0; d--) {
            auto& range = ranges[d];
            new_block.push_back("int tn" + S(d) + "=get_thread_range_log(thread_num_left, " + range + ");");
            // append ",tnd" to the kernel call arguments
            call_code = call_code.substr(0, call_code.size() - 2) + ",tn" + S(d) + ");";
            new_func->push_back("int tn" + S(d) + ";", &new_func->inner);
        }
        // The kernel decodes tid{d} from bit tn{d+1} up to bit tn{d}, so the
        // tn's have to be cumulative (suffix sums), while get_thread_range_log
        // returns one dimension's bit count at a time. Accumulate them here,
        // for both backends: the CPU template needs exactly the same boundaries
        // as CUDA, and used to get them from a regex that rewrote these lines
        // in the finished source (OpCompiler::fix_parallel_thread_ranges).
        //
        // The only exception is the CUDA para_opt_level==0 path, which does not
        // derive tn0 from the chain at all but from the thread count directly,
        // so its accumulation stops one dimension earlier.
        int accumulate_down_to = (is_cuda && !para_opt_level) ? 1 : 0;
        for (int d = (int)new_loops.size() - 2; d >= accumulate_down_to; d--) {
            new_block.push_back("tn" + S(d) + "=tn" + S(d) + "+tn" + S(d + 1) + ";");
        }
        if (is_cuda) {
            if (para_opt_level) {
                new_block.push_back("tn0=std::max(tn0, 5);");
                new_block.push_back("thread_num=1<<tn0;");
                new_block.push_back("int p1 = std::max(thread_num/" + S(cuda_thread_num) + ", 1);");
                new_block.push_back("int p2 = std::min(thread_num, " + S(cuda_thread_num) + ");");
            } else {
                new_block.push_back("tn0=NanoVector::get_nbits(thread_num)-2;");
                new_block.push_back("int p1 = std::max(thread_num/" + S(cuda_thread_num) + ", 1);");
                new_block.push_back("int p2 = std::min(thread_num, " + S(cuda_thread_num) + ");");
            }
        } else if (new_loops.size()) {
            // Enter the omp region with the number of threads actually handed
            // out, which is 1<<tn0 now that tn0 is cumulative -- the same value
            // the CUDA branch computes one line above. With no parallel loop at
            // all there is no tn0 and nothing to correct.
            new_block.push_back("thread_num=1<<tn0;");
        }

        KernelIR tid_def("{}");
        if (!is_cuda) {
            tid_def.push_front("int thread_id = omp_get_thread_num();");
            new_call->push_back("#pragma omp parallel num_threads(thread_num)", &new_call->before);
        } else {
            new_func->get_attr(kir::dtype) =
                "__launch_bounds__(" + S(cuda_thread_num) + ") __global__ void";
            tid_def.push_front("int thread_id = blockIdx.x * blockDim.x + threadIdx.x;");
            auto& code = call_code;
            auto pos = code.find("(");
            ASSERT(pos != string::npos);
            code = code.substr(0, pos) + "<<<p1,p2>>>" + code.substr(pos);
        }
        new_block.push_back(move(new_call));
        LOGvvvv << "new block:" << new_block.to_string();

        // Decode this thread's coordinate per dimension and re-stride the
        // loops so that each thread walks its own slice.
        tid_def.push_back("int tn" + S(new_loops.size()) + "=0;");
        bool unit_step = true;
        for (uint d = 0; d < new_loops.size(); d++) {
            tid_def.push_back("int tnum" + S(d) + " = 1<<(tn" + S(d) + "-tn" + S(d + 1) + ");");
            tid_def.push_back("int tid" + S(d) + " = (thread_id>>tn" + S(d + 1) + ") & (tnum" + S(d) + "-1);");
            auto nl = new_loops[d];
            auto& lvalue = nl->attrs[kir::lvalue];
            auto& step_code = nl->inner[2]->attrs[kir::code];
            string new_step, new_init;
            if (step_code == lvalue + "++;") {
                new_step = lvalue + "+=tnum" + S(d) + ";";
                new_init = lvalue + "=tid" + S(d) + ";";
            } else {
                unit_step = false;
                if (!nl->has_attr(kir::rvalue2)) continue;
                auto& stride = nl->attrs[kir::rvalue2];
                if (step_code != lvalue + "+=" + stride + ";") continue;
                new_step = lvalue + "+=" + stride + "*tnum" + S(d) + ";";
                new_init = lvalue + "=" + stride + "*tid" + S(d) + ";";
            }
            LOGvvvv << "Parallel loop" << nl->attrs[kir::loop_id] << "with new stride" << new_step;
            if (nl->inner[0]->type == KernelIRType::define) new_init = nl->inner[0]->attrs[kir::dtype] + " " + new_init;
            step_code = new_step;
            nl->inner[0]->try_parse_define(new_init);
        }
        LOGvvvv << "new_tid_def:" << tid_def.to_string();

        bool force_atomic = false;
        for (auto o : op->ops) {
            if (o->is_op(op_ids::reindex_reduce())) {
                force_atomic = true;
            }
        }
        replace_with_atomic(new_func.get(), is_cuda, new_loops.size(), force_atomic);
        new_func->insert(0, tid_def.children);
        new_func->swap(*func, true);
        new_block.swap(*call, true);

        auto code = func->to_string();
        bool has_atomic = code.find("atomic") != string::npos;
        if (!fix_thread_num) {
            if (para_opt_level) {
                string n_thread = total_thread_num;
                // a reduction-dominated kernel contends on its atomics, so
                // give it fewer threads
                if (has_atomic) {
                    int n_reduce = 0;
                    for (auto o : op->ops)
                        if (o->type() == OpType::reduce) n_reduce++;
                    if ((int)op->ops.size() <= n_reduce * 2)
                        n_thread = "std::max((" + n_thread + ")/4, 32)";
                    else if ((int)op->ops.size() <= n_reduce * 3)
                        n_thread = "std::max((" + n_thread + ")/2, 32)";
                } else if (is_cuda && new_loops.size() == 1 && unit_step) {
                    // One flat loop over the elements: launch a thread per
                    // element, in order, and no more -- the grid is sized to
                    // the range, the stride is the next power of two above it.
                    // A grid-stride walk handing some threads two elements far
                    // apart, or a power-of-two grid of mostly idle blocks,
                    // both cost 8-20% on a 4090: over a 12.6 M-element GELU
                    // backward whose gradient the previous kernel just wrote,
                    // 2^23 threads took 168 us, 2^25 took 189, a thread per
                    // element 153 -- torch's time for the same kernel.
                    string range = "((int64)(" + total_range + "))";
                    string block = S(cuda_thread_num);
                    auto tn0 = call->find_define("tn0");
                    auto p1 = call->find_define("p1");
                    ASSERT(tn0 && p1);
                    tn0->attrs[kir::rvalue] = "std::min(NanoVector::get_nbits(" + range + "-1)-1, 30)";
                    p1->attrs[kir::rvalue] = "(int)std::max(std::min((" + range + "+" + block + "-1)/" + block
                        + ", (int64)std::max(thread_num/" + block + ", 1)), (int64)1)";
                    if (vectorize_flat_loops)
                        vectorize_flat_loop(ir, func.get(), call.get(), total_range, op, pm);
                } else if (is_cuda && new_loops.size() >= 2 && unit_step) {
                    if (vectorize_flat_loops)
                        vectorize_inner_loop(func.get(), call.get(), new_loops, ranges, pm);
                }
                if (!is_cuda) {
                    // The atomic heuristic's minimum must not exceed the CPU
                    // budget, including an explicit cpu_thread_num override.
                    n_thread = "std::min(" + n_thread + ", " + total_thread_num + ")";
                }
                call->find_define("thread_num")->attrs[kir::rvalue] = n_thread;
            } else {
                if (has_atomic) {
                    total_range += "/16";
                }
                call->find_define("thread_num")->attrs[kir::rvalue] =
                    "min(max(1<<(NanoVector::get_nbits(" + total_range + ")-2),32)," +
                    total_thread_num + ")";
            }
        }
    }
    ir->remove_all_unused();
}

} // jittor
