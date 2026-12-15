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
#include <set>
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

#ifdef IS_ROCM
// The numerator is a nonnegative logical index, never a signed storage offset.
// floor(2^32/d) gives an underestimate of at most one over the uint32 range.
// Keep 64-bit indices exact, without truncating either the extent or numerator.
static const char* flat_div_src = R"(
__device__ __forceinline__ int32 jt_flat_div(int32 n, int32 d, unsigned int m) {
    if (d == 1) return n;
    unsigned int q = __umulhi((unsigned int)n, m);
    return q + ((unsigned int)n - q * (unsigned int)d >= (unsigned int)d);
}
__device__ __forceinline__ int64 jt_flat_div(int64 n, int64 d, unsigned int) {
    return n / d;
}
)";

static bool flat_coordinate_name(const string& name) {
    return name.find("_jt_flat_n") != string::npos || name.find("_jt_flat_c") != string::npos;
}

// Shape equality must survive reuse of the shape-agnostic fused JIT key.
// Elementwise members have already made broadcasting explicit: all their
// inputs and outputs have the same logical shape. Do not cross a reshape,
// reindex, broadcast or any other shape-changing operator, nor compare the
// concrete extents of the tensors present during compilation.
struct FlatShapeProof {
    OpCompiler* oc;
    KernelIR* host;
    unordered_map<Var*, Var*> parents;

    Var* root(Var* v) {
        auto it = parents.find(v);
        if (it == parents.end() || it->second == v) return v;
        return it->second = root(it->second);
    }

    FlatShapeProof(OpCompiler* oc, KernelIR* host) : oc(oc), host(host) {
        for (auto* member : oc->op->ops) {
            if (!member->is_op(op_ids::binary()) && !member->is_op(op_ids::unary())
                    && !member->is_op(get_op_id("ternary"))) continue;
            auto* out = member->output(0);
            for (auto& edge : member->_inputs) {
                if (edge.is_control() || !edge.node->is_var()) continue;
                auto* in = edge.node->var();
                if (in->shape.size() == out->shape.size())
                    parents[root(in)] = root(out);
            }
        }
    }

    // Resolve a host shape parameter to the exact graph variable and axis.
    // A range may have been renamed by the metadata-sharing pass.
    Var* shape_source(const string& name, int axis) {
        auto* def = host->find_define(name);
        if (!def || !def->has_attr(kir::rvalue)) return nullptr;
        const auto& rv = def->attrs[kir::rvalue];
        const string suffix = "->shape[" + S(axis) + "]";
        if (!endswith(rv, suffix)) return nullptr;
        uint op_id, var_id; Op* member; Var* var;
        if (!oc->try_get_op_var_by_name(rv.substr(0, rv.size()-suffix.size()),
                    op_id, var_id, member, var)) return nullptr;
        return root(var);
    }
};

static string compact_index(string s) {
    s.erase(std::remove_if(s.begin(), s.end(), [](char c) {
        return isspace((unsigned char)c);
    }), s.end());
    return s;
}

// Prove the numerator is a row-major linearization of complete, unsplit
// enclosing loops. Check each quotient's divisor against the corresponding
// loop bound by graph identity, not a coincidentally equal runtime value.
// Coordinate definitions alone are rewritten: the IR's dead-code pass then
// removes the quotient chain and its unused formal/actual parameters.
static void cancel_flat_decodes(KernelIR* func, FlatShapeProof& proof) {
    vector<KernelIR*> starts;
    func->dfs([&](unique_ptr<KernelIR>& stmt) {
        if (stmt->type != KernelIRType::define || !stmt->has_attr(kir::rvalue)) return;
        const auto& name = stmt->attrs[kir::lvalue];
        if (name.find("_jt_flat_n") != string::npos
                && endswith(strip(stmt->attrs[kir::rvalue]), "_i"))
            starts.push_back(stmt.get());
    });
    for (auto* start : starts) {
        const auto& name = start->attrs[kir::lvalue];
        auto marker = name.find("_jt_flat_n");
        string prefix = name.substr(0, marker);
        string suffix = name.substr(marker + strlen("_jt_flat_n"));
        if (suffix.empty() || suffix.find_first_not_of("0123456789") != string::npos) continue;
        int rank = stoi(suffix) + 1;
        if (rank < 2 || rank > 32) continue;
        auto* index = start->find_define(strip(start->attrs[kir::rvalue]));
        if (!index || index->father != start->father || !index->has_attr(kir::rvalue)) continue;
        vector<string> ranges(rank), strides(rank), ids(rank);
        bool valid = true;
        int count = 0;
        for (auto* loop = start->father; loop && loop != func; loop = loop->father) {
            if (loop->type != KernelIRType::loop) continue;
            ++count;
            if (loop->has_attr(kir::split_id) || loop->inner.size() != 3
                    || !loop->has_attr(kir::rvalue) || !loop->has_attr(kir::lvalue)) { valid = false; break; }
            const auto& id = loop->attrs[kir::lvalue];
            if (!startswith(id, "id") || id.size() <= 2
                    || id.find_first_not_of("0123456789", 2) != string::npos) { valid = false; break; }
            int d = stoi(id.substr(2));
            if (d >= rank || !ids[d].empty() || loop->inner[0]->get_attr(kir::rvalue) != "0"
                    || loop->inner[2]->get_attr(kir::code) != id + "++;") { valid = false; break; }
            ids[d] = id;
            ranges[d] = loop->attrs[kir::rvalue];
        }
        if (!valid || count != rank) continue;
        // The generated index must contain exactly one term for each axis,
        // with a stride defined by the exact suffix product of loop bounds.
        auto terms = split(compact_index(index->attrs[kir::rvalue]), "+");
        for (const auto& term : terms) {
            if (term.empty() || term == "0") continue;
            auto factors = split(term, "*");
            if (factors.size() != 2) { valid = false; break; }
            auto it = std::find(ids.begin(), ids.end(), factors[0]);
            if (it == ids.end()) { valid = false; break; }
            auto& stride = strides[it - ids.begin()];
            if (!stride.empty()) { valid = false; break; }
            stride = factors[1];
        }
        for (int d = rank - 1; valid && d >= 0; --d) {
            auto* def = start->find_define(strides[d]);
            if (!def || def->father != func || !def->has_attr(kir::rvalue)) { valid = false; break; }
            string expected = d == rank - 1 ? "1" : strides[d+1] + "*" + ranges[d+1];
            if (compact_index(def->attrs[kir::rvalue]) != expected) valid = false;
        }
        if (!valid) continue;
        vector<KernelIR*> coords(rank, nullptr);
        for (int d = rank - 1; valid && d >= 0; --d) {
            string n = prefix + "_jt_flat_n" + S(d);
            string c = prefix + "_jt_flat_c" + S(d);
            string expected = n;
            if (d > 0) {
                string prev = prefix + "_jt_flat_n" + S(d-1);
                auto* q = start->find_define(prev);
                if (!q || q->father != start->father || !q->has_attr(kir::rvalue)) { valid = false; break; }
                auto parts = split(compact_index(q->attrs[kir::rvalue]), "/");
                if (parts.size() != 2 || parts[0] != n) { valid = false; break; }
                auto* extent = proof.shape_source(parts[1], d);
                if (parts[1] != ranges[d] && (!extent || extent != proof.shape_source(ranges[d], d))) {
                    valid = false; break;
                }
                expected += "-" + prev + "*" + parts[1];
            }
            auto* coord = start->find_define(c);
            // Unused coordinates may already have been eliminated.
            if (!coord) continue;
            if (coord->father != start->father || !coord->has_attr(kir::rvalue)
                    || compact_index(coord->attrs[kir::rvalue]) != expected) { valid = false; break; }
            coords[d] = coord;
        }
        if (!valid) continue;
        for (int d = 0; d < rank; ++d)
            if (coords[d]) coords[d]->attrs[kir::rvalue] = ids[d];
        // Remove dead numerators now, before reciprocal lowering would add
        // launch arguments for a chain that no longer has consumers.
        auto* scope = start->father;
        for (int d = 0; d < rank; ++d) {
            auto* q = scope->find_define(prefix + "_jt_flat_n" + S(d));
            if (q && q->father == scope && q->find_used().empty()) q->erase();
        }
    }
}

// Lower the explicit quotient chains from the elementwise templates. Only
// divisors passed as live kernel arguments are eligible; all
// other expressions retain ordinary division. The reciprocal travels by value
// in the launch, including graph capture, and is never specialized to a shape.
static bool lower_flat_divisions(KernelIR* func, KernelIR* call) {
    map<string, string> reciprocals;
    auto launch = call->children.back().get();
    if (!launch->has_attr(kir::code)) return false;
    auto& code = launch->attrs[kir::code];
    if (code.size() < 2 || code.substr(code.size()-2) != ");") return false;
    vector<KernelIR*> divisions;
    func->dfs([&](unique_ptr<KernelIR>& stmt) {
        if (stmt->type == KernelIRType::define && stmt->has_attr(kir::rvalue)
                && stmt->get_attr(kir::lvalue).find("_jt_flat_n") != string::npos)
            divisions.push_back(stmt.get());
    });
    for (auto* stmt : divisions) {
        auto& rv = stmt->attrs[kir::rvalue];
        auto slash = rv.find('/');
        if (slash == string::npos) continue;
        auto n = strip(rv.substr(0, slash)), d = strip(rv.substr(slash+1));
        if (n.empty() || d.empty() || n.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != string::npos
                || d.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != string::npos) continue;
        auto def = func->find_define(d);
        if (!def || def->flist != &func->inner) continue;
        auto res = reciprocals.emplace(d, "jt_recip_" + d);
        auto& m = res.first->second;
        if (res.second) {
            // d == 1 is represented by zero and handled separately below.
            func->push_back("unsigned int " + m + ";", &func->inner);
            code.insert(code.size()-2, ",(unsigned int)(" + d + " > 1 ? (4294967296ull / " + d + ") : 0)");
        }
        rv = "jt_flat_div(" + n + ", " + d + ", " + m + ")";
    }
    return !reciprocals.empty();
}

// Build a per-vector version of the coordinate chains. The proof is local to
// each chain: its starting logical index must be exactly the flat loop index,
// and its own (not another fused op's) last extent must be divisible by V.
// All other coordinates are then identical for every lane. Keep arbitrary
// signed strides in the offset arithmetic, including reversed views.
struct FlatCoordinatePack {
    string guard, prefix;
    unordered_set<string> hoisted;
    unordered_map<string, string> lane_coordinates;
    unordered_map<string, string> packed_reads;
};

static FlatCoordinatePack pack_flat_coordinates(KernelIR* loop, const string& lv,
        const string& V, const unordered_map<string, string>& defs) {
    FlatCoordinatePack pack;
    map<string, vector<KernelIR*>> groups;
    for (auto& c : loop->children) {
        if (c->type != KernelIRType::define || !c->has_attr(kir::rvalue)) continue;
        const auto& name = c->attrs[kir::lvalue];
        if (flat_coordinate_name(name)) groups[name.substr(0, name.find("_jt_flat_"))].push_back(c.get());
    }
    for (auto& group : groups) {
        auto& chain = group.second;
        // The first definition is the logical numerator at the last axis.
        auto* start = chain.front();
        string index = vec_substitute(start->attrs[kir::rvalue], defs);
        if (index.find_first_not_of(" +*()_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") != string::npos
                || expr::make(index)->simplify()->to_string() != lv) continue;
        string n = start->attrs[kir::lvalue];
        auto marker = n.find("_jt_flat_n");
        if (marker == string::npos) continue;
        string last = n.substr(marker + strlen("_jt_flat_n"));
        if (last.empty() || last.find_first_not_of("0123456789") != string::npos) continue;
        string inner = group.first + "_jt_flat_c" + last;
        // Rank one has no row boundary. Otherwise obtain the last extent
        // from the remainder expression (after metadata sharing/renaming).
        if (last != "0") {
            if (chain.size() < 2) continue;
            string previous = group.first + "_jt_flat_n" + S(stoi(last)-1);
            string extent;
            // The quotient definition survives even when the innermost
            // coordinate is broadcast by every operand.
            for (auto* c : chain) {
                if (c->attrs[kir::lvalue] != previous) continue;
                auto parts = split(c->attrs[kir::rvalue], "/");
                if (parts.size() == 2 && strip(parts[0]) == n) extent = strip(parts[1]);
                else if (startswith(c->attrs[kir::rvalue], "jt_flat_div(")) {
                    auto args = split(c->attrs[kir::rvalue].substr(strlen("jt_flat_div(")), ",");
                    if (args.size() == 3 && strip(args[0]) == n) extent = strip(args[1]);
                }
            }
            if (extent.empty()) continue;
            auto* def = loop->find_define(extent);
            if (!def || def->father == loop) continue;
            pack.guard += " && (" + extent + " % " + V + " == 0)";
        }
        pack.prefix += start->attrs[kir::dtype] + " " + n + " = jt_iv * " + V + ";\n";
        pack.hoisted.insert(n);
        for (size_t i = 1; i < chain.size(); ++i) {
            auto* c = chain[i];
            auto name = c->attrs[kir::lvalue];
            pack.prefix += c->to_string() + "\n";
            pack.hoisted.insert(name);
            if (name == inner) pack.lane_coordinates[name] = name + "_lane";
        }
    }
    return pack;
}

// Affine offset definitions emitted by the elementwise templates consist
// solely of decoded coordinates times live signed strides. Pack read-only
// operands only, and retain scalar loads for misaligned or non-unit strides.
static string pack_strided_reads(FlatCoordinatePack& pack, KernelIR* loop,
        const unordered_map<string, string>& pointers, const unordered_map<string, int>& other,
        const unordered_map<string, int>& direct, const unordered_map<string, int>& stored,
        PassManager* pm, int lanes) {
    string loads;
    // Do not move a potentially conditional read out of a branch, nor
    // infer read/write behavior from opaque statements.
    for (auto& c : loop->children)
        if (c->type != KernelIRType::define && c->type != KernelIRType::none) return loads;
    for (auto& kv : other) {
        const string& p = kv.first;
        if (kv.second != 1 || direct.count(p) || stored.count(p)) continue;
        KernelIR* offset = nullptr;
        int accesses = 0;
        for (auto& c : loop->children) {
            string text = c->to_string();
            for (auto& a : vec_accesses(text, pointers)) {
                if (a.name != p) continue;
                ++accesses;
                string index = text.substr(a.begin+p.size()+1, a.close-a.begin-p.size()-1);
                offset = loop->find_define(index);
            }
        }
        if (accesses != 1 || !offset || offset->father != loop || !offset->has_attr(kir::rvalue)) continue;
        // Only the elementwise templates' immutable affine indices. Other
        // ops (e.g. contiguous) accumulate into an initially zero offset.
        const string& name = offset->attrs[kir::lvalue];
        if (!endswith(name, "_xi") && !endswith(name, "_yi") && !endswith(name, "_ci")) continue;
        bool mutated = false;
        for (auto& c : loop->children) {
            if (c->type != KernelIRType::none) continue;
            auto text = strip(c->get_attr(kir::code));
            if (startswith(text, name) && text.size() > name.size()
                    && !vec_ident_char(text[name.size()])) mutated = true;
        }
        if (mutated) continue;
        auto terms = split(offset->attrs[kir::rvalue], "+");
        if (terms.empty() || strip(terms[0]) != "0") continue;
        string stride = "0";
        bool valid = true;
        for (size_t i=1; i<terms.size(); ++i) {
            auto factors = split(terms[i], "*");
            if (factors.size() != 2) { valid = false; break; }
            string coord = strip(factors[0]), s = strip(factors[1]);
            auto* def = loop->find_define(s);
            if (coord.find("_jt_flat_c") == string::npos || !pack.hoisted.count(coord)
                    || !def || def->father == loop) { valid = false; break; }
            if (pack.lane_coordinates.count(coord)) {
                if (stride != "0") { valid = false; break; }
                stride = s;
            }
        }
        if (!valid) continue;
        // An all-zero stride operand has no coordinate terms at all.
        uint op_id, opvar_id; Op* op; Var* var;
        if (!pm->oc->try_get_op_var_by_name(p.substr(0,p.size()-1), op_id, opvar_id, op, var)) continue;
        // Pointer names can be shared across fused members. The offset's
        // owner, rather than the pointer's owner, must be elementwise.
        auto pos = name.find('_');
        if (pos == string::npos || !startswith(name, "op")) continue;
        auto owner = name.substr(2, pos-2);
        if (owner.empty() || owner.find_first_not_of("0123456789") != string::npos) continue;
        auto id = (size_t)stoul(owner);
        if (id >= pm->oc->op->ops.size()) continue;
        auto member = pm->oc->op->ops[id];
        if (!member->is_op(op_ids::binary()) && !member->is_op(op_ids::unary())
                && !member->is_op(get_op_id("ternary"))) continue;
        int bytes = lanes * (int)var->dsize();
        if (bytes != 2 && bytes != 4 && bytes != 8 && bytes != 16) continue;
        string base = "jt_base_" + p;
        loads += "const auto* " + base + " = " + p + " + (" + offset->attrs[kir::rvalue] + ");\n";
        string raw = "jt_read_" + p;
        if (stride == "0") {
            loads += "auto " + raw + " = *" + base + ";\n";
            pack.packed_reads[p] = raw;
        } else {
            string type = bytes == 16 ? "uint4" : bytes == 8 ? "uint2" : bytes == 4 ? "unsigned int" : "unsigned short";
            string lane = "reinterpret_cast<" + pointers.at(p) + "*>(&" + raw + ")";
            loads += type + " " + raw + ";\n";
            loads += "if (" + stride + " == 1 && (size_t)" + base + " % " + S(bytes) + " == 0) {\n"
                + raw + " = *reinterpret_cast<const " + type + "*>(" + base + ");\n} else {\n"
                + "#pragma unroll\nfor (int jt_l = 0; jt_l < " + S(lanes) + "; ++jt_l) "
                + lane + "[jt_l] = " + base + "[jt_l * " + stride + "];\n}\n";
            pack.packed_reads[p] = lane + "[jt_k]";
        }
    }
    return loads;
}
#endif

DEFINE_FLAG(int, vectorize_flat_loops, 1, "Give a flat elementwise CUDA kernel a second version that moves every tensor it reads or writes at the loop index in 16-byte vectors, launched when the pointers are aligned for it.");

static void vectorize_flat_loop(KernelIR* ir, KernelIR* func, KernelIR* call, const string& range,
                                PassManager* pm) {
    if (!func->children.size()) return;
    KernelIR* loop = func->children.back().get();
    if (loop->type != KernelIRType::loop || !loop->has_attr(kir::lvalue)) return;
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
        if (c->type == KernelIRType::loop || c->type == KernelIRType::func) return;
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
    unordered_map<string, int> direct, other, stored;
    for (auto& c : loop->children) {
        for (const char* attr : {kir::code, kir::rvalue}) {
            if (!c->has_attr(attr)) continue;
            auto& code = c->attrs[attr];
            for (auto& a : vec_accesses(code, pointers)) {
                string index = code.substr(a.begin + a.name.size() + 1, a.close - a.begin - a.name.size() - 1);
                string resolved = vec_substitute(index, defs);
                bool at_index = false;
                if (resolved.find_first_not_of(" +*()_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") == string::npos) {
                    auto e = expr::make(resolved);
                    at_index = e->simplify()->to_string() == lv;
                }
                (at_index ? direct : other)[a.name]++;
                if (attr == kir::code && a.begin == 0) stored[a.name]++;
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
    int lanes = 16 / widest;
    if (lanes < 2) return;
    std::sort(vec_ptrs.begin(), vec_ptrs.end());
    string V = S(lanes);
    string index_t = loop->inner.size() && loop->inner[0]->type == KernelIRType::define
        ? loop->inner[0]->get_attr(kir::dtype) : "int";

    string coordinate_prefix, coordinate_guard;
#ifdef IS_ROCM
    FlatCoordinatePack pack;
    if (pm->oc->op->execution_backend() == BackendId::Rocm) {
        pack = pack_flat_coordinates(loop, lv, V, defs);
        coordinate_prefix = pack.prefix + pack_strided_reads(pack, loop, pointers, other, direct, stored, pm, lanes);
        coordinate_guard = pack.guard;
    }
#endif
    // The kernel is rewritten in place: a thread takes `V` consecutive
    // elements while whole vectors last, and the scalar loop does the rest.
    // Where a pointer is not aligned for its vector, the vector part does
    // nothing and the scalar loop does everything -- with a grid sized for
    // vectors, so slower, but the host needs no second kernel.
    string body;
    for (auto& c : loop->children) {
        string text = c->to_string();
#ifdef IS_ROCM
        if (c->type == KernelIRType::define && pack.hoisted.count(c->attrs[kir::lvalue])) {
            auto lane = pack.lane_coordinates.find(c->attrs[kir::lvalue]);
            if (lane != pack.lane_coordinates.end())
                body += c->attrs[kir::dtype] + " " + lane->second + " = " + lane->first + " + jt_k;\n";
            continue;
        }
        text = vec_substitute(text, pack.lane_coordinates);
#endif
        auto acc = vec_accesses(text, pointers);
        for (int i = (int)acc.size() - 1; i >= 0; i--) {
            auto& a = acc[i];
#ifdef IS_ROCM
            auto packed = pack.packed_reads.find(a.name);
            if (packed != pack.packed_reads.end()) {
                text = text.substr(0, a.begin) + packed->second + text.substr(a.close + 1);
                continue;
            }
#endif
            if (std::find(vec_ptrs.begin(), vec_ptrs.end(), a.name) == vec_ptrs.end()) continue;
            text = text.substr(0, a.begin) + "reinterpret_cast<" + pointers[a.name] + "*>(&jt_raw_"
                + a.name + ")[jt_k]" + text.substr(a.close + 1);
        }
        body += text + "\n";
    }
    // Each tensor's lanes travel as one CUDA vector type of their size; the
    // body reads and writes them as an array of its element type.
    string aligned = "true", loads, stores;
    for (auto& p : vec_ptrs) {
        uint op_id, opvar_id; Op* op; Var* var;
        pm->oc->try_get_op_var_by_name(p.substr(0, p.size() - 1), op_id, opvar_id, op, var);
        int bytes = lanes * (int)var->dsize();
        string vtype = bytes == 16 ? "uint4" : bytes == 8 ? "uint2" : bytes == 4 ? "unsigned int" : "unsigned short";
        aligned += " && (size_t)" + p + " % " + S(bytes) + " == 0";
        loads += vtype + " jt_raw_" + p;
        if (!stored.count(p))
            loads += " = *reinterpret_cast<const " + vtype + "*>(" + p + " + jt_iv * " + V + ")";
        loads += ";\n";
        if (stored.count(p))
            stores += "*reinterpret_cast<" + vtype + "*>(" + p + " + jt_iv * " + V + ") = jt_raw_" + p + ";\n";
    }
    // A standalone contiguous copy of a blocked view is a special case of
    // the indirect reads above: if the innermost physical stride is one and
    // its width is a multiple of the vector length, all lanes share one
    // contiguous source segment. Reuse the original scalar offset at lane 0
    // rather than evaluating that offset and loading each element separately.
    string blocked_copy;
#ifdef IS_ROCM
    if (pm->oc->op && pm->oc->op->ops.size() == 1
            && pm->oc->op->ops[0]->is_op(op_ids::contiguous())
            && pm->oc->op->execution_backend() == BackendId::Rocm
            && vec_ptrs.size() == 1 && direct.size() == 1 && other.size() == 1) {
        const string& dst = vec_ptrs[0];
        const string& src = other.begin()->first;
        uint op_id, opvar_id; Op* op; Var* v;
        if (stored.count(dst) && stored[dst] == 1 && direct[dst] == 1
                && !stored.count(src) && other[src] == 1
                && pointers[src] == pointers[dst]
                && pm->oc->try_get_op_var_by_name(src.substr(0, src.size()-1), op_id, opvar_id, op, v)) {
            int rank = v->shape.size();
            int64 width = rank > 1 ? v->shape[rank-1] : 0;
            if (width >= 16 && width <= 1024 && !(width & (width-1))
                    && width % lanes == 0 && v->storage_stride(rank-1) == 1) {
                string prefix, offset;
                bool valid = true;
                for (size_t i=0; i<loop->children.size(); ++i) {
                    string text = loop->children[i]->to_string();
                    auto acc = vec_accesses(text, pointers);
                    if (acc.empty()) {
                        prefix += text + "\n";
                    } else if (i+1 == loop->children.size() && acc.size() == 2
                            && acc[0].name == dst && acc[1].name == src) {
                        auto& a = acc[1];
                        offset = text.substr(a.begin + src.size()+1, a.close-a.begin-src.size()-1);
                    } else {
                        valid = false;
                        break;
                    }
                }
                string src_var = src.substr(0, src.size() - 1);
                auto* host_var = ir->find_define(src_var);
                auto* launch = call->children.size() ? call->children.back().get() : nullptr;
                if (valid && !offset.empty() && host_var && host_var->father == ir
                        && launch && launch->has_attr(kir::code)
                        && endswith(launch->attrs[kir::code], ");")) {
                    auto bind_live_meta = [&](const string& rhs, const string& arg_name) -> string {
                        for (auto& param : func->inner) {
                            if (param->type != KernelIRType::define || !param->has_attr(kir::lvalue))
                                continue;
                            const string& pname = param->attrs[kir::lvalue];
                            auto* hdef = ir->find_define(pname);
                            if (hdef && hdef->father == ir && hdef->has_attr(kir::rvalue)
                                    && compact_index(hdef->attrs[kir::rvalue]) == compact_index(rhs)) {
                                param->attrs.erase(kir::used);
                                param->attrs[kir::raw] = "1";
                                return pname;
                            }
                        }
                        func->push_back(index_t + " " + arg_name + ";", &func->inner, true);
                        auto& lcode = launch->attrs[kir::code];
                        lcode.insert(lcode.size() - 2, ",(" + index_t + ")(" + rhs + ")");
                        return arg_name;
                    };
                    string inner_extent = bind_live_meta(
                        src_var + "->shape[" + S(rank - 1) + "]", "jt_bcopy_ext");
                    string inner_stride = bind_live_meta(
                        src_var + "->storage_stride(" + S(rank - 1) + ")", "jt_bcopy_str");
                    blocked_copy = "{\n" + index_t + " " + lv + " = jt_iv * " + V + ";\n"
                        + prefix + "if (" + inner_extent + " >= 16 && (" + inner_extent + " % " + V + ") == 0 && "
                        + inner_stride + " == 1 && (size_t)(" + src + " + " + offset + ") % 16 == 0) {\n"
                        + "*reinterpret_cast<uint4*>(" + dst + " + jt_iv * " + V + ") = "
                        + "*reinterpret_cast<const uint4*>(" + src + " + " + offset + ");\n"
                        + "continue;\n}\n}\n";
                }
            }
        }
    }
#endif
    string vector_stride = "tnum0";
#ifdef IS_ROCM
    if (pm->oc->op->execution_backend() == BackendId::Rocm)
        vector_stride = "(" + index_t + ")gridDim.x*blockDim.x";
#endif
    string vec_code = index_t + " jt_vecs = (" + aligned + coordinate_guard + ") ? (" + loop->attrs[kir::rvalue] + ") / " + V + " : 0;\n"
        "for (" + index_t + " jt_iv = tid0; jt_iv < jt_vecs; jt_iv += " + vector_stride + ") {\n" + blocked_copy + loads + coordinate_prefix +
        "#pragma unroll\nfor (int jt_k = 0; jt_k < " + V + "; jt_k++) {\n" +
        index_t + " " + lv + " = jt_iv * " + V + " + jt_k;\n" + body + "}\n" + stores + "}\n";
    // The scalar loop strides by the threads actually launched: fewer than
    // its range when it does everything, the grid being sized for vectors.
    loop->inner[0]->attrs[kir::rvalue] = "jt_vecs * " + V + " + tid0";
    loop->inner[2]->attrs[kir::code] = lv + "+=(" + index_t + ")gridDim.x*blockDim.x;";
    func->insert(func->children.size() - 1, vec_code, true);

    // A grid for the vectors.
    string r = "((int64)(" + range + ") / " + V + ")";
    auto tn0 = call->find_define("tn0");
    auto p1 = call->find_define("p1");
    if (!tn0 || !p1) return;
    tn0->attrs[kir::rvalue] = "std::min(NanoVector::get_nbits(" + r + "-1)-1, 30)";
    // Use the same block width as the launch and launch_bounds. A literal
    // 256 here skips vectors when a smaller cuda_thread_num is requested.
    string block = S(cuda_block_width(pm->oc->op));
    p1->attrs[kir::rvalue] = "(int)std::max(std::min((" + r + "+" + block + "-1)/" + block
        + ", (int64)std::max(thread_num/" + block + ", 1)), (int64)1)";
#ifdef IS_ROCM
    if (pm->oc->op->execution_backend() == BackendId::Rocm) {
        // A flat grid need not be a power of two. Walk by the actual launch
        // size instead of the rounded logical thread budget.
        auto tid = func->find_define("tid0");
        ASSERT(tid);
        tid->attrs[kir::rvalue] = "thread_id";
    }
#endif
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

#ifdef IS_ROCM
// Large argument lists keep many uniform values live across a grid-stride
// back edge on gfx9. For modest grids, launch a register-light version with
// no back edge. Keep the ordinary scheduler for large or irregular ranges;
// select using live extents, not the shape that populated the JIT cache.
static bool rocm_direct_heavy_grid(KernelIR* ir, KernelIR* func, KernelIR* call,
        FusedOp* op, size_t depth, int block) {
    if (depth < 1 || depth > 2 || func->inner.size() < 32) return false;
    for (auto* m : op->ops) {
        if (!m->is_op(op_ids::array()) && !m->is_op(op_ids::binary())
                && !m->is_op(op_ids::unary()) && !m->is_op(op_ids::reindex())
                && !m->is_op(op_ids::broadcast_to()) && !m->is_op(get_op_id("ternary")))
            return false;
    }
    auto* loop = func->children.back().get();
    vector<string> ranges;
    for (size_t d = 0; d < depth; ++d) {
        if (loop->type != KernelIRType::loop || loop->inner.size() != 3
                || loop->inner[0]->type != KernelIRType::define || loop->has_attr(kir::split_id))
            return false;
        auto range = loop->get_attr(kir::rvalue);
        if (range.empty() || !call->find_define(range)) return false;
        ranges.push_back(range);
        if (d + 1 < depth) {
            if (loop->children.size() != 1) return false;
            loop = loop->children.front().get();
        }
    }
    for (auto& child : loop->children)
        if (child->type == KernelIRType::loop) return false;
    string count = "int64(" + ranges[0] + ")";
    string guard = ranges[0] + " >= 4096 && " + ranges[0] + " <= (1 << 20)";
    if (depth == 2) {
        const string& cols = ranges[1];
        guard += " && " + cols + " > 0 && " + cols + " <= 8 && !(" + cols + " & (" + cols + " - 1))";
        count += " * " + cols;
    }
    auto* launch = call->children.back().get();
    auto code = launch->get_attr(kir::code);
    const string name = func->get_attr(kir::lvalue);
    const string launch_prefix = name + "<<<p1,p2>>>";
    if (!startswith(code, launch_prefix)) return false;
    // The branch avoids duplicating unrelated wide elementwise kernels, for
    // which the vector scheduler is often faster. Use it for checked index
    // gathers and integer remainders with host-visible scalar divisors.
    auto direct = func->clone();
    bool has_gather = false;
    bool has_mask = false;
    std::set<string> divisors;
    direct->dfs([&](unique_ptr<KernelIR>& stmt) {
        const auto& rv = stmt->get_attr(kir::rvalue);
        if (rv.find("jittor::bounded_index(") != string::npos) has_gather = true;
        if (!startswith(rv, "jittor::_floor_mod(int64(")) return;
        auto args = split(compact_index(rv.substr(strlen("jittor::_floor_mod("))), ",");
        if (args.size() != 2 || !endswith(args[0], ")") || args[1].size() <= 8
                || !startswith(args[1], "int64(") || !endswith(args[1], "))")) return;
        string param = args[1].substr(6, args[1].size() - 8);
        // Follow bare aliases to the scalar argument. No math, narrowing or
        // mutable per-lane value is allowed in the divisor proof.
        for (int n = 0; n < 8; ++n) {
            if (param.empty() || param.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != string::npos)
                return;
            auto* def = stmt->find_define(param);
            if (!def) return;
            if (def->flist == &direct->inner) {
                if (!endswith(param, "_outputv") || !call->find_define(param)) return;
                // The host guard must see the same value as the signed
                // int64 cast at the modulo site (in particular, not 2^63).
                const auto& dtype = def->get_attr(kir::dtype);
                if (dtype != "int32" && dtype != "int64") return;
                divisors.insert(param);
                // uint64(x) is x modulo 2^64. Since positive power-of-two
                // d divides 2^64, masking gives x modulo d even at INT64_MIN.
                stmt->attrs[kir::rvalue] = "int64(uint64(" + args[0] + ") & (uint64(" + param + ") - 1))";
                has_mask = true;
                return;
            }
            if (!def->check_attr(kir::dtype, "auto")) return;
            param = strip(def->get_attr(kir::rvalue));
        }
    });
    if (!has_gather && !has_mask) return false;
    for (const auto& d : divisors)
        guard += " && " + d + " > 0 && !(uint64(" + d + ") & (uint64(" + d + ") - 1))";
    direct->attrs[kir::lvalue] = name + "_direct";
    direct->find_define("tid0")->attrs[kir::rvalue] = depth == 1 ? "thread_id" : "thread_id >> tn1";
    loop = direct->children.back().get();
    for (size_t d = 0; d < depth; ++d) {
        auto index = loop->inner[0]->move_out();
        auto cond = loop->inner[0]->move_out();
        loop->inner[0]->erase();
        KernelIR* next = d + 1 < depth ? loop->children.front().get() : nullptr;
        loop->type = KernelIRType::branch;
        loop->attrs.erase(kir::loop_id);
        loop->push_back(std::move(index), &loop->before);
        loop->push_back(std::move(cond), &loop->inner);
        loop = next;
    }
    // The clone ended in a loop; its converted branch still ends the body.
    // The ordinary kernel's ROCm terminator is appended later in run().
    direct->push_back("return;", nullptr, true);
    ir->push_back(std::move(direct), &ir->before);
    auto branch = std::make_unique<KernelIR>("if (" + guard + ") {}");
    branch->push_back("int jt_blocks = int((" + count + " + " + S(block - 1) + ") / " + S(block) + ");");
    branch->push_back(name + "_direct<<<jt_blocks," + S(block) + ">>>" + code.substr(launch_prefix.size()));
    auto else_kw = std::make_unique<KernelIR>();
    else_kw->attrs[kir::code] = "else";
    auto else_block = std::make_unique<KernelIR>("{}");
    else_block->push_back(launch->move_out());
    call->push_back(std::move(branch));
    call->push_back(std::move(else_kw));
    call->push_back(std::move(else_block));
    return true;
}
#endif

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
#ifdef IS_ROCM
    bool needs_flat_div = false;
#endif
    for (uint i = 0; i < ir->children.size(); i++) {
        auto& call = ir->children[i];
        if (!call->has_attr(kir::loop_func)) continue;
        auto& func_name = call->attrs[kir::loop_func];
        uint j = 0;
        while (j < ir->before.size() && !ir->before[j]->check_attr(kir::lvalue, func_name)) j++;
        ASSERT(j < ir->before.size()) << "loop func" << func_name << "not found.";
        auto* func = ir->before[j].get();
        auto loop = func->children.back().get();
        ASSERTop(loop->type, ==, KernelIRType::loop);
        ASSERT(func->children.size() == 1 ||
               func->children[func->children.size() - 2]->type != KernelIRType::loop);

#ifdef IS_ROCM
        if (op->execution_backend() == BackendId::Rocm) {
            FlatShapeProof proof(pm->oc, ir);
            cancel_flat_decodes(func, proof);
        }
#endif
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

#ifdef IS_ROCM
        if (op->execution_backend() == BackendId::Rocm)
            needs_flat_div |= lower_flat_divisions(func, call.get());
#endif
        auto code = func->to_string();
        bool has_atomic = code.find("atomic") != string::npos;
#ifdef IS_ROCM
        if (!has_atomic && unit_step && !fix_thread_num && para_opt_level
                && op->execution_backend() == BackendId::Rocm && i + 1 == ir->children.size()
                && !op->loop_options->count("cuda_thread_num") && !op->loop_options->count("cuda_block_num"))
            rocm_direct_heavy_grid(ir, func, call.get(), op, new_loops.size(), cuda_thread_num);
#endif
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
                        vectorize_flat_loop(ir, func, call.get(), total_range, pm);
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
        if (op->execution_backend() == BackendId::Rocm)
            func->push_back("return;", nullptr, true);
    }
#ifdef IS_ROCM
    if (needs_flat_div) {
        // Emit only for kernels that use reciprocal division, after headers
        // and before the first generated kernel. No change to dense kernels.
        auto helper = std::make_unique<KernelIR>(flat_div_src, true);
        auto pos = std::find_if(ir->before.begin(), ir->before.end(), [](const auto& s) {
            return s->type == KernelIRType::func;
        });
        helper->father = ir;
        helper->flist = &ir->before;
        ir->before.insert(pos, std::move(helper));
    }
#endif
    ir->remove_all_unused();
}

} // jittor
