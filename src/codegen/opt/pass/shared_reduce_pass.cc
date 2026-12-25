// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Zheng-Ning Liu <lzhengning@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "codegen/opt/pass/shared_reduce_pass.h"
#include "codegen/opt/pass/parallel_pass.h"
#include "ops/op_register.h"
#include <set>
#include <fstream>
#include <algorithm>
#include <type_traits>
#include "ops/reduce_op.h"
#include "runtime/backend.h"

namespace jittor {

// Read the decimal number that starts at str[pos].
// Callers first verify that the matched token is followed by a digit.
int parse_int_at(const string& str, int pos) {
    string digits = "";
    for (; pos < (int)str.size() && str[pos] >= '0' && str[pos] <= '9'; pos++) digits += str[pos];
    return stoi(digits);
}

// Find the kernel launched from `call` whose body contains an atomic.
// Returns (kernel function name, index into `funcs`), or ("", -1).
std::pair<string, int> find_atomic_kernel(unique_ptr<KernelIR>& call, vector<unique_ptr<KernelIR>>& funcs) {
    string func_name = "";
    for (uint i = 0; i < call->children.size(); ++i) {
        auto& code = call->children[i]->get_attr(kir::code);
        if (code.substr(0, 5) == "func_" && code.find("<<<") != string::npos &&
            code.find(">>>") != string::npos) {
            func_name = code.substr(0, code.find("<<<"));
            break;
        }
    }
    for (uint i = 0; i < funcs.size(); ++i)
        if (funcs[i]->get_attr(kir::lvalue) == func_name) {
            bool has_atomic = false;
            funcs[i]->dfs([&](unique_ptr<KernelIR>& c) {
                if (c->get_attr(kir::code).find("atomic") != string::npos) has_atomic = true;
            });
            if (has_atomic) return std::make_pair(func_name, i);
        }
    return std::make_pair("", -1);
}

static bool mentions_ident(const string& text, const string& name) {
    if (name.empty()) return false;
    for (size_t i = text.find(name); i != string::npos; i = text.find(name, i + 1)) {
        bool left = i > 0 && (isalnum(text[i - 1]) || text[i - 1] == '_');
        size_t end = i + name.size();
        bool right = end < text.size() && (isalnum(text[end]) || text[end] == '_');
        if (!left && !right) return true;
    }
    return false;
}

// Index into op->ops of the reduce op when every reduce op in `kernel` shares
// the same reduce_mask, or -1 otherwise.
// Operand names inside a fused kernel are "op{i}_{name}".
// If two fused reductions reduce different axes (e.g. a forward row reduction
// fused with a backward column reduction), a single block layout cannot map one
// block to one output for both; declining SharedReducePass lets WarpReducePass
// handle both safely.
int find_reduce_op_id(unique_ptr<KernelIR>& kernel, FusedOp* op) {
    std::set<int> reduce_ids;
    kernel->dfs([&](unique_ptr<KernelIR>& c) {
        auto& code = c->attrs[kir::code];
        size_t search_pos = 0;
        while (true) {
            auto pos = code.find("op", search_pos);
            if (pos == string::npos) break;
            if (pos + 2 >= code.size() || !isdigit(code[pos + 2])) {
                search_pos = pos + 2;
                continue;
            }
            int op_id = parse_int_at(code, pos + 2);
            ASSERT(op_id >= 0 && op_id < (int)op->ops.size());
            if (op->ops[op_id]->is_op(op_ids::reduce())) reduce_ids.insert(op_id);
            search_pos = pos + 1;
        }
    });
    if (reduce_ids.empty())
        return -1;
    int first_id = *reduce_ids.begin();
    auto* first = dynamic_cast<ReduceOp*>(op->ops[first_id]);
    if (!first) return -1;
    for (int id : reduce_ids) {
        auto* r = dynamic_cast<ReduceOp*>(op->ops[id]);
        if (!r || r->reduce_mask != first->reduce_mask)
            return -1;
    }
    return first_id;
}

static bool extract_atomic_info(const string& code, string& op, string& value,
                                size_t& val_start, size_t& val_end) {
    if (code.find("atomic") == 0) {
        auto lp = code.find("(");
        if (lp == string::npos || lp <= 6) return false;
        op = code.substr(6, lp - 6);
        if (op != "Add" && op != "And" && op != "Or" && op != "Xor") return false;
        op[0] = op[0] - 'A' + 'a';
    } else if (code.find("cuda_atomic_") == 0) {
        auto lp = code.find("(");
        if (lp == string::npos || lp <= 12) return false;
        op = code.substr(12, lp - 12);
        if (op != "min" && op != "max" && op != "mul") return false;
    } else {
        return false;
    }
    auto comma = code.rfind("),");
    auto semi = code.rfind(");");
    if (comma == string::npos || semi == string::npos || comma + 2 >= semi) return false;
    val_start = comma + 2;
    val_end = semi;
    string raw = code.substr(val_start, val_end - val_start);
    auto open = raw.find("(");
    auto close = raw.rfind(")");
    if (open != string::npos && close != string::npos && close > open) {
        val_start += open + 1;
        val_end = comma + 2 + close;
        value = raw.substr(open + 1, close - (open + 1));
    } else {
        value = raw;
    }
    while (!value.empty() && isspace((unsigned char)value.front())) {
        value.erase(value.begin());
        val_start++;
    }
    while (!value.empty() && isspace((unsigned char)value.back())) {
        value.pop_back();
        val_end--;
    }
    return !value.empty();
}

// Replace every atomic in the kernel with a block-wide shared-memory reduction
// followed by a single atomic from thread 0:
//
//     atomicAdd(&op0_xp[i], acc);
//         -->
//     T _sr_val_0 = shared_reduce<T, shared_reduce_add>(acc);
//     if (threadIdx.x == 0) atomicAdd(&op0_xp[i], _sr_val_0);
//
// Using a fresh local keeps `acc` intact for any later consumer and avoids
// emitting `shared_reduce<auto, ...>` when `acc` was declared with `auto`.
// Statements already guarded by an `if` are skipped, which is what stops the
// loop from rewriting the guarded atomic it just produced.
void rewrite_atomics_to_shared_reduce(unique_ptr<KernelIR>& kernel) {
    int sr_counter = 0;
    while (true) {
        string op = "";
        string value = "";
        size_t val_start = 0, val_end = 0;
        unique_ptr<KernelIR>* target = nullptr;
        kernel->dfs([&](unique_ptr<KernelIR>& c) {
            if (target != nullptr) return;
            string& code = c->attrs[kir::code];
            if (c->father && c->father->type == KernelIRType::branch) return;
            if (extract_atomic_info(code, op, value, val_start, val_end))
                target = &c;
        });
        if (target == nullptr) break;
        auto& stmt = *target;
        string code = stmt->attrs[kir::code];
        auto father = stmt->father;
        auto* flist = stmt->flist;
        auto* def = father->find_define(value);
        ASSERT(def != nullptr) << "shared_reduce could not find definition for" << value;
        string dtype = def->get_attr(kir::dtype);
        if (dtype.empty() || dtype == "auto")
            dtype = "typename std::remove_reference<decltype(" + value + ")>::type";
        string sr_var = "_sr_val_" + std::to_string(sr_counter++);
        string guarded_code = code.substr(0, val_start) + sr_var + code.substr(val_end);
        uint pos = 0;
        for (; pos < flist->size() && flist->at(pos) != stmt; pos++);
        ASSERT(pos < flist->size());
        stmt->attrs[kir::code] =
            dtype + " " + sr_var + " = shared_reduce<" + dtype + ", shared_reduce_" + op + ">(" + value + ");";
        size_t old_size = flist->size();
        father->push_back("if (threadIdx.x == 0) " + guarded_code, flist, true);
        if (pos + 1 < old_size && flist->size() > old_size) {
            std::rotate(flist->begin() + pos + 1, flist->begin() + old_size, flist->end());
        }
    }
}

// tn index -> the loop dimensions folded into that thread range
typedef map<int, vector<int>> tn_range_map;

// Split the thread ranges of one launch into the ones that iterate a reduced
// dimension and the ones that do not, and order the reduced ones first.
//
// Returns (position of the last reduced range in the new order, the new order,
// the tn -> dims map). The position is -1 when no range is reduced, which the
// caller does not currently handle; SharedReducePass only reaches here for a
// kernel that contains a reduce op, so at least one range is reduced.
std::tuple<int, vector<int>, tn_range_map> plan_reduce_thread_order(unique_ptr<KernelIR>& call, ReduceOp* rop) {
    vector<int> tns;
    tn_range_map tn_ranges;
    for (auto& define : call->children) {
        if (define->type != KernelIRType::define) continue;
        if (define->get_attr(kir::lvalue).substr(0, 2) != "tn") continue;
        int tn = stoi(define->get_attr(kir::lvalue).substr(2));
        // rvalue is "get_thread_range_log(thread_num_left, range3 * range4)";
        // skip past the first argument and collect every rangeN it mentions
        string rvalue = define->get_attr(kir::rvalue);
        rvalue = rvalue.substr(rvalue.find(','));
        vector<int> dims;
        while (true) {
            auto pos = rvalue.find("range");
            if (pos == string::npos) break;
            dims.push_back(parse_int_at(rvalue, pos + 5));
            rvalue = rvalue.substr(pos + 5);
        }
        // Compiled shapes put numbers where the range names were.
        ASSERT(dims.size()) << "shared reduce needs named loop ranges, got" << define->get_attr(kir::rvalue);
        tns.push_back(tn);
        tn_ranges[tn] = dims;
    }
    auto reduce_mask = rop->reduce_mask;
    vector<int> reduce_tns;
    vector<int> other_tns;
    for (uint i = 0; i < tns.size(); ++i) {
        auto is_reduce_dim = [&](int d) -> bool { return (1 << d) & reduce_mask; };
        int tn = tns[i];
        // a thread range may not mix reduced and non-reduced dimensions
        for (uint j = 1; j < tn_ranges[tn].size(); ++j)
            ASSERT(is_reduce_dim(tn_ranges[tn][j]) == is_reduce_dim(tn_ranges[tn][0]));
        if (is_reduce_dim(tn_ranges[tn][0]))
            reduce_tns.push_back(tn);
        else
            other_tns.push_back(tn);
    }
    vector<int> order;
    for (uint i = 0; i < reduce_tns.size(); ++i) order.push_back(reduce_tns[i]);
    for (uint i = 0; i < other_tns.size(); ++i) order.push_back(other_tns[i]);
    return std::make_tuple((int)reduce_tns.size() - 1, order, tn_ranges);
}

// Put reduced dimensions in the low thread-id bits and cap their combined
// width at one CUDA block. ParallelPass may insert balancing branches between
// its tn definitions, so this pass must update named definitions rather than
// assuming those nodes are contiguous.
void apply_reduce_thread_order(unique_ptr<KernelIR>& call, unique_ptr<KernelIR>& kernel, ReduceOp* rop, int block_width) {
    auto plan = plan_reduce_thread_order(call, rop);
    int last_reduce = std::get<0>(plan);
    auto order = std::get<1>(plan);
    ASSERT(last_reduce >= 0);
    int ndim = order.size();
    for (int d = 0; d < ndim; ++d)
        ASSERT(std::find(order.begin(), order.end(), d) != order.end());

    uint thread_num_pos = 0;
    for (; thread_num_pos < call->children.size(); ++thread_num_pos) {
        auto& child = call->children[thread_num_pos];
        if (child->has_attr(kir::code) &&
            startswith(child->attrs[kir::code], "thread_num=1<<tn"))
            break;
    }
    ASSERT(thread_num_pos < call->children.size());

    // Snapshot ParallelPass's cumulative tn boundaries, then retain at most as
    // many reduced bits as the block is wide. Removed bits become serial loop
    // iterations. The width has to be the one ParallelPass put in the kernel's
    // `__launch_bounds__`: a block wider than that does not launch, and the cap
    // used to be the literal 1024 that was the old default width.
    const int block_width_bits = NanoVector::get_nbits(block_width) - 2;
    for (int d = 0; d < ndim; ++d) {
        string next = d + 1 < ndim ? "tn" + std::to_string(d + 1) : "0";
        call->insert(thread_num_pos++, "int _srw" + std::to_string(d) +
            "=tn" + std::to_string(d) + "-" + next + ";");
    }
    call->insert(thread_num_pos++, "int _sr_left=" + S(block_width_bits) + ";");
    for (int i = 0; i <= last_reduce; ++i) {
        string width = "_srw" + std::to_string(order[i]);
        call->insert(thread_num_pos++, width + "=std::min(" + width + ",_sr_left);");
        call->insert(thread_num_pos++, "_sr_left-=" + width + ";");
    }
    for (int d = ndim - 1; d >= 0; --d) {
        string next = d + 1 < ndim ? "+tn" + std::to_string(d + 1) : "";
        call->insert(thread_num_pos++, "tn" + std::to_string(d) +
            "=_srw" + std::to_string(d) + next + ";");
    }

    string offset = "0";
    string reduce_bits = "";
    for (uint i = 0; i < order.size(); ++i) {
        int d = order[i];
        string width = "(tn" + std::to_string(d) + "-" +
            (d + 1 < ndim ? "tn" + std::to_string(d + 1) : "0") + ")";
        string tnum = "tnum" + std::to_string(d);
        auto* tnum_def = kernel->find_define(tnum);
        auto* tid_def = kernel->find_define("tid" + std::to_string(d));
        ASSERT(tnum_def && tid_def);
        tnum_def->attrs[kir::rvalue] = "1<<" + width;
        tid_def->attrs[kir::rvalue] =
            "(thread_id>>(" + offset + ")) & (" + tnum + "-1)";
        offset += "+" + width;
        if ((int)i <= last_reduce)
            reduce_bits += (reduce_bits.empty() ? "" : "+") + width;
    }

    // Low bits now cover all parallel reduction lanes, so each block owns an
    // output and the shared helper emits one global atomic for it.
    call->find_define("p1")->attrs[kir::rvalue] =
        "std::max(thread_num / std::min(1 << (" + reduce_bits + "), " + S(block_width) + "), 1)";
    call->find_define("p2")->attrs[kir::rvalue] =
        "std::min(1 << (" + reduce_bits + "), " + S(block_width) + ")";
}

// Verify before mutating `call` or `kernel` that every unguarded atomic can
// safely use a block-wide `shared_reduce` without diverging inside a reduced
// loop (which would deadlock `__syncthreads()` when `range % tnum != 0`).
static bool can_rewrite_kernel(unique_ptr<KernelIR>& call, unique_ptr<KernelIR>& kernel, ReduceOp* rop) {
    auto plan = plan_reduce_thread_order(call, rop);
    int last_reduce = std::get<0>(plan);
    auto order = std::get<1>(plan);
    if (last_reduce < 0) return false;
    vector<string> reduced_tids, reduced_tnums;
    for (int i = 0; i <= last_reduce; ++i) {
        reduced_tids.push_back("tid" + std::to_string(order[i]));
        reduced_tnums.push_back("tnum" + std::to_string(order[i]));
    }
    bool ok = true;
    bool has_atomic = false;
    kernel->dfs([&](unique_ptr<KernelIR>& c) {
        if (!ok) return;
        const string& code = c->get_attr(kir::code);
        if (c->father && c->father->type == KernelIRType::branch) return;
        if (code.find("atomic") != 0 && code.find("cuda_atomic_") != 0) return;
        has_atomic = true;
        string op_name, val_name;
        size_t vs = 0, ve = 0;
        if (!extract_atomic_info(code, op_name, val_name, vs, ve)) {
            ok = false;
            return;
        }
        if (!c->father || c->father->find_define(val_name) == nullptr) {
            ok = false;
            return;
        }
        for (KernelIR* cur = c.get(); cur && cur->father; cur = cur->father) {
            KernelIR* p = cur->father;
            if (p->type != KernelIRType::loop || cur->flist != &p->children) continue;
            string hdr;
            for (auto& in : p->inner) hdr += " " + in->to_string(0);
            for (size_t k = 0; k < reduced_tids.size(); ++k) {
                if (mentions_ident(hdr, reduced_tids[k]) || mentions_ident(hdr, reduced_tnums[k])) {
                    ok = false;
                    return;
                }
            }
        }
    });
    return ok && has_atomic;
}

extern int para_opt_level;

// The experimental level-4 CUDA path. apply_reduce_thread_order makes one block
// own one output, then shared_reduce performs a two-level fold: warp shuffle,
// one shared value per warp, and a final first-warp shuffle. That leaves one
// global atomic per block without the old 1024-value shared tree and its six
// barriers.
//
// The default remains WarpReducePass: the four-shape A/B recorded in the
// reduction strategy skill found this path 1.64% slower in aggregate and 16.6%
// slower on one representative shape. use_shared_reduce=0 also provides an
// explicit warp-only comparison at level 4. ROCm retains its prior atomics
// because its 64-lane wavefront needs a separate shuffle implementation.
void SharedReducePass::run() {
    if (op->executes_on_accelerator()) {
        const auto& policy = backend_ops(op->execution_backend()).execution;
        if (!policy.supports_generated_device_kernels || policy.warp_shuffle_width != 32) return;
    }
    auto parallel = op->get_loop_option("parallel");
    auto use_shared_reduce = op->get_loop_option("use_shared_reduce", 1);
    if (use_shared_reduce == 0) return;
    bool is_cuda = op->executes_on_accelerator();
    // A consumer may require the one-block-per-output fold to fuse a partial
    // reduction without changing the process-wide optimization policy.
    if (para_opt_level < 4 && !(is_cuda && use_shared_reduce == 2)) return;
    if (is_cuda) parallel = 1;
    if (!parallel) return;
    for (uint i = 0; i < ir->children.size(); ++i) {
        auto& call = ir->children[i];
        if (call->type != KernelIRType::loop) continue;
        auto found = find_atomic_kernel(call, ir->before);
        if (found.second == -1) continue;
        auto& kernel = ir->before[found.second];
        int reduce_op_id = find_reduce_op_id(kernel, op);
        if (reduce_op_id < 0) continue;
        auto* rop = dynamic_cast<ReduceOp*>(op->ops[reduce_op_id]);
        if (!rop || !can_rewrite_kernel(call, kernel, rop)) continue;
        apply_reduce_thread_order(call, kernel, rop, cuda_block_width(op));
        rewrite_atomics_to_shared_reduce(kernel);
    }
}

} // jittor
