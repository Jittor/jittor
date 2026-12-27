// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "codegen/opt/pass_manager.h"
#include "ops/op_register.h"
#include "codegen/opt/pass/replace_for_num_pass.h"
#include "codegen/opt/pass/loop_var_analyze_pass.h"
#include "codegen/opt/pass/remove_loop_pass.h"
#include "codegen/opt/pass/rename_loop_index_pass.h"
#include "codegen/opt/pass/compile_shapes_pass.h"
#include "codegen/opt/pass/split_loop_pass.h"
#include "codegen/opt/pass/reorder_loop_pass.h"
#include "codegen/opt/pass/merge_loop_pass.h"
#include "codegen/opt/pass/merge_loop_var_pass.h"
#include "codegen/opt/pass/const_var_pass.h"
#include "codegen/opt/pass/expand_empty_block_pass.h"
#include "codegen/opt/pass/solve_conflict_define_pass.h"
#include "codegen/opt/pass/remove_intermediate_pass.h"
#include "codegen/opt/pass/restride_pass.h"
#include "codegen/opt/pass/vectorize_pass.h"
#include "codegen/opt/pass/unroll_pass.h"
#include "codegen/opt/pass/loop_to_func_pass.h"
#include "codegen/opt/pass/assume_aligned_pass.h"
#include "codegen/opt/pass/parallel_pass.h"
#include "codegen/opt/pass/cuda_fast_divmod_pass.h"
#include "codegen/opt/pass/cuda_vectorize_pass.h"
#include "codegen/opt/pass/atomic_tuner_pass.h"
#include "codegen/opt/pass/shared_reduce_pass.h"
#include "codegen/opt/pass/warp_reduce_pass.h"
#include "codegen/opt/pass/float_atomic_fix_pass.h"
#include "codegen/opt/pass/reduce_accumulator_pass.h"
#include "codegen/opt/pass/cpu_parallel_pass.h"
#include "codegen/opt/pass/blocked_reduction_pass.h"
#include "codegen/opt/pass/stream_load_pass.h"
#include "codegen/opt/pass/insert_profile_loop_pass.h"
#include "codegen/opt/pass/fake_main_pass.h"
#include "codegen/opt/pass/check_cache_pass.h"
#include "codegen/opt/pass/mark_raw_pass.h"
#include "utils/str_utils.h"
#include "runtime/backend.h"

namespace jittor {

DECLARE_FLAG(string, cc_type);
DEFINE_FLAG(string, exclude_pass, "", "Don't run certain pass.");
DEFINE_FLAG(string, log_op_hash, "", "Output compiler pass result of certain hash of op.");


// The attributes the KernelIR parser sets, so they are there before any pass
// runs (see try_parse_define and the attribute table in kernel_ir.h).
static const char* parsed_attrs[] = {
    kir::lvalue, kir::rvalue, kir::code, kir::dtype,
    kir::loop_id, kir::raw, kir::void_discard, kir::has_bc, kir::used,
};

void PassManager::check_attr_contract(Pass* pass) {
    // reading what you also write is a pass checking its own marker
    // (UnrollPass asks whether a loop is already unrolled), not a dependency
    auto writes_it = [&](const char* a) {
        for (auto w : pass->writes) if (a == w || string(a) == w) return true;
        return false;
    };
    for (auto r : pass->reads)
        ASSERT(produced.count(r) || writes_it(r))
            << "Pass" >> '\'' >> pass->name >> '\''
            << "reads KernelIR attribute" >> '\'' >> r >> '\''
            << "but nothing before it in the pipeline produces it."
            << "\nEither the pass order in PassManager::run_passes is wrong,"
            << "or the producer's Pass::writes does not mention it.";
}

PassManager::PassManager(OpCompiler* oc) : oc(oc), all(oc->get_src()) {
    for (auto a : parsed_attrs) produced.insert(a);
    main_ir = nullptr;
    for (auto& c : all.children)
        if (c->type == KernelIRType::func && c->attrs[kir::lvalue]=="jittor::FusedOp::jit_run") {
            main_ir = c.get();
            break;
        }
    ASSERT(main_ir);
}

bool PassManager::check(Pass* pass) {
    if (exclude_pass=="*") return false;
    if (exclude_pass==pass->name) return false;
    if (startswith(exclude_pass, "after:")) {
        auto n = (uint)stoi(exclude_pass.substr(6));
        if (finished_passes.size()>=n)
            return false;
    }
    return true;
}

// A single Var can appear as an input to several ops in a fusion. Its
// pointer may already have been shared by LoopVarAnalyzePass, but repeated
// stride/shape reads still become separate kernel arguments, opaque to the
// device compiler. Keep only one argument per Var, field and index type.
static void share_rocm_index_metadata(KernelIR& ir, OpCompiler& oc) {
    map<std::tuple<Var*, string, bool>, string> seen;
    vector<pair<string, string>> aliases;
    vector<KernelIR*> duplicate_defs;
    string fault;
    auto alias = [&](KernelIR* stmt, const string& first) {
        aliases.emplace_back(stmt->attrs[kir::lvalue], first);
        duplicate_defs.push_back(stmt);
    };
    for (auto& stmt : ir.children) {
        if (stmt->type != KernelIRType::define || !stmt->has_attr(kir::rvalue)) continue;
        const auto& name = stmt->attrs[kir::lvalue];
        const auto& value = stmt->attrs[kir::rvalue];
        if (value == "jittor::device_index_fault()") {
            if (fault.empty()) fault = name;
            else alias(stmt.get(), fault);
            continue;
        }
        auto start = value.find("->");
        if (start == string::npos) continue;
        auto field = value.substr(start + 2);
        const bool shape = startswith(field, "shape[");
        if (!shape && !startswith(field, "storage_stride(")) continue;
        const auto axis = shape ? sizeof("shape[") - 1 : sizeof("storage_stride(") - 1;
        if (field.size() <= axis + 1 || field.back() != (shape ? ']' : ')')
                || field.find_first_not_of("0123456789", axis) != field.size() - 1)
            continue;
        uint op_id, opvar_id;
        Op* member;
        Var* var;
        if (!oc.try_get_op_var_by_name(value.substr(0, start), op_id, opvar_id, member, var)) continue;
        const auto& dtype = stmt->attrs[kir::dtype];
        if (dtype != "op" + S(op_id) + "_index_t") continue;
        auto res = seen.emplace(std::make_tuple(var, field, member->uses_int64_index()), name);
        if (!res.second) alias(stmt.get(), res.first->second);
    }
    for (auto it = duplicate_defs.rbegin(); it != duplicate_defs.rend(); ++it)
        (*it)->erase();
    if (!aliases.empty()) ir.replace(aliases, true);
}

void PassManager::run_passes() {
    auto& ir = *main_ir;
    const bool accelerator = oc->op->executes_on_accelerator();
    const auto& policy = backend_ops(oc->op->execution_backend()).execution;
    const bool generated_parallel = !accelerator || policy.supports_generated_device_kernels;

    LOGvvvv << "KernelIR:\n" << ir.to_string();
    if (oc->op->ops.size() == 1 && oc->op->ops[0]->is_op(op_ids::array())) {
        ir.remove_all_unused();
        if (accelerator && policy.supports_generated_device_kernels) {
            ir.children.back()->erase();
            string type = oc->op->ops[0]->outputs().front()->dtype().to_cstring();
            ir.push_back("kernel<<<1,1>>>(op0_outputp, op0_outputv);");
            auto jt_type = type == "bool" ? type : "jittor::" + type;
            ir.push_back("__global__ static void kernel("+jt_type+"* xp, "+jt_type+" x) { xp[0] = x; } ", &ir.before, true);
        }
        return;
    }
    run_pass<MarkRawPass>();
    run_pass<ReplaceForNumPass>();
    run_pass<LoopVarAnalyzePass>();
    run_pass<RemoveLoopPass>();
    run_pass<RenameLoopIndexPass>();
    run_pass<CompileShapesPass>();
    
    run_pass<SplitLoopPass>();
    run_pass<ReorderLoopPass>();
    run_pass<MergeLoopPass>();
    run_pass<ExpandEmptyBlockPass>();
    run_pass<SolveConflictDefinePass>();

    run_pass<RemoveIntermediatePass>();
    
    run_pass<SolveConflictDefinePass>();
    run_pass<MergeLoopVarPass>();
    // tmp disable ConstVarPass
    // run_pass<ConstVarPass>();

    run_pass<RestridePass>();
    
    // only icc supports the pragmas these emit; they are still declared, so
    // the attributes they produce (vectorized, unrolled, resplited) count as
    // available to the passes below on every compiler
    bool has_pragma = cc_type == "icc";
    run_pass<VectorizePass>(has_pragma);
    run_pass<UnrollPass>(has_pragma);
    run_pass<UnrollPass>(has_pragma);
    run_pass<CheckCachePass>();
    if (oc->op->execution_backend() == BackendId::Rocm && generated_parallel)
        share_rocm_index_metadata(ir, *oc);
    run_pass<LoopToFuncPass>();
    run_pass<AssumeAlignedPass>();
    const bool cuda = generated_parallel && oc->op->execution_backend() == BackendId::Cuda;
    run_pass<CudaFastDivmodPass>(cuda);
    run_pass<ParallelPass>(generated_parallel);
    run_pass<CudaVectorizePass>(cuda);
    run_pass<AtomicTunerPass>(generated_parallel);
    run_pass<SharedReducePass>(generated_parallel);
    // Run FloatAtomicFixPass before WarpReducePass so ordered-int float
    // cuda_atomic_max/min statements remain bare for buffer matching and
    // init/fix_float injection, while WarpReducePass can still fold warp-local
    // partials before the single per-warp ordered-int atomic.
    run_pass<FloatAtomicFixPass>(generated_parallel && (!accelerator || policy.ordered_float_atomics));
    // After the atomic tuner and float-atomic fix have decided where the atomics go.
    run_pass<WarpReducePass>(generated_parallel);
    // After every pass that restructures loops, so it only sees the final nest.
    run_pass<ReduceAccumulatorPass>();
    // Needs the accumulators above to already be in place: they are what makes
    // a reduction's iterations independent of one another.
    run_pass<CpuParallelPass>();
    
    run_pass<InsertProfileLoopPass>();
    
    run_pass<SolveConflictDefinePass>();
    
    // Last of the transforms: it dissolves a reduction's innermost loop into
    // one opaque block, so everything that reshapes, clones or renames loops
    // has already run against the ordinary single-accumulator form.
    run_pass<BlockedReductionPass>();
    // After everything that reads the kernels' statements by their text.
    run_pass<StreamLoadPass>();

    run_pass<FakeMainPass>();

    // Keep every normal fusion decision intact. For a standalone ROCm
    // materialization, use aligned dense-row copies or tiled transposes
    // when the live strides prove the mapping, otherwise use the generated loop.
    if (oc->op->execution_backend() == BackendId::Rocm && generated_parallel
            && oc->op->ops.size() == 1 && oc->op->ops[0]->is_op(op_ids::contiguous())
            && oc->op_exist(oc->op->ops[0]) && exclude_pass.empty()
            && !oc->op->get_loop_option("jtune") && !oc->op->get_loop_option("insert_profile_loop")) {
        const auto defines = oc->op->ops[0]->get_jit_define();
        for (const auto& item : defines) {
            if (item.first != "XTRANSPOSE_ABI") continue;
            ir.push_front("#include \"ops/composite/contiguous_transpose_rocm.h\"", &ir.before);
            ir.push_front("if (jittor::try_rocm_contiguous_copy<op0_DIM>(static_cast<ContiguousOp*>(ops[0])->x, "
                          "static_cast<ContiguousOp*>(ops[0])->y)) { return; }", nullptr, true);
            break;
        }
    }
}

} // jittor
