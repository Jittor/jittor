// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <exception>
#include <mutex>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "ops/composite/random_op.h"
#include "ops/reduce_op.h"
#include "ops/composite/arg_reduce_op.h"
#include "ops/composite/argsort_op.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/fused_adamw_op.h"
#include "ops/composite/fused_sgd_op.h"
#include "ops/composite/mapped_matmul_op.h"
#include "ops/composite/mapped_concat_op.h"
#include "ops/composite/mapped_packed_matmul_op.h"
#include "ops/composite/mapped_rms_norm_op.h"
#include "ops/composite/write_back_op.h"
#include "core/fused_op.h"
#include "ops/unary_op.h"
#include "ops/ternary_op.h"
#include "core/executor.h"
#include "runtime/device.h"
#include "runtime/rng_state.h"
#include "runtime/backend_fallback.h"
#include "mem/allocator.h"
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "ops/composite/op_capability.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include "aclops/aclops.h"
#include "aclops/native_indexing_op_acl.h"
#include "acl_fused_ascendc.h"
namespace jittor
{
    // FP32 cube ops (matmul/bmm/conv) down-convert through aclnn
    // ALLOW_FP32_DOWN_PRECISION only when explicitly enabled. Inference SoCs
    // (Ascend310P) have no FP32 cube path at all, so there KEEP_DTYPE fails;
    // this flag is the opt-in, mirroring torch.npu.matmul.allow_hf32. The
    // storage lives in src/runtime/init.cc: the flags binding generator only
    // scans the core source tree, and a DEFINE here would leave
    // `jt.flags.acl_allow_hf32` unbound.
    DECLARE_FLAG(int, acl_allow_hf32);
    DECLARE_FLAG(int, enable_tuner);

    void free_var_mem(Var *v);

    class AclScalarHostCache
    {
        static constexpr size_t capacity() { return 1 << 20; }
        std::mutex mutex;
        std::unordered_map<std::string, const void *> values;
        void *storage = nullptr;
        size_t storage_size = 0;
        size_t offset = 0;
        // Storage replaced while a recorded graph lived: its copies read
        // from here. Freed with the last graph (acl_live_graphs).
        std::vector<void *> retired;

        void reset()
        {
            if (storage == nullptr)
                return;
            auto ret = aclrtSynchronizeStream(aclstream);
            if (ret != ACL_SUCCESS)
                throw std::runtime_error(
                    "aclrtSynchronizeStream failed: " +
                    acl_error_to_string(ret));
            ret = aclrtFreeHost(storage);
            if (ret != ACL_SUCCESS)
                throw std::runtime_error(
                    "aclrtFreeHost failed: " + acl_error_to_string(ret));
            storage = nullptr;
            storage_size = 0;
            offset = 0;
            values.clear();
        }

    public:
        ~AclScalarHostCache()
        {
            if (storage != nullptr || !retired.empty())
                aclrtSynchronizeStream(aclstream);
            if (storage != nullptr)
                aclrtFreeHost(storage);
            for (auto *block : retired)
                aclrtFreeHost(block);
        }

        void release_retired()
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (retired.empty())
                return;
            auto ret = aclrtSynchronizeStream(aclstream);
            if (ret != ACL_SUCCESS)
                throw std::runtime_error(
                    "aclrtSynchronizeStream failed: " +
                    acl_error_to_string(ret));
            for (auto *block : retired)
            {
                ret = aclrtFreeHost(block);
                if (ret != ACL_SUCCESS)
                    throw std::runtime_error(
                        "aclrtFreeHost failed: " + acl_error_to_string(ret));
            }
            retired.clear();
        }

        const void *get(const void *data, size_t size)
        {
            std::string key(static_cast<const char *>(data), size);
            std::lock_guard<std::mutex> lock(mutex);
            auto iter = values.find(key);
            if (iter != values.end())
                return iter->second;

            size_t aligned_size = (size + 63) / 64 * 64;
            if (storage == nullptr || offset + aligned_size > storage_size)
            {
                if (storage != nullptr && acl_live_graphs() > 0)
                {
                    // Kept, and nothing waited on: the stream may be the
                    // one recording.
                    retired.push_back(storage);
                    storage = nullptr;
                    storage_size = 0;
                    offset = 0;
                    values.clear();
                }
                reset();
                storage_size = std::max(capacity(), aligned_size);
                auto ret = aclrtMallocHost(&storage, storage_size);
                if (ret != ACL_SUCCESS)
                    throw std::runtime_error(
                        "aclrtMallocHost failed: " +
                        acl_error_to_string(ret));
            }
            void *copy = static_cast<char *>(storage) + offset;
            std::memcpy(copy, data, size);
            offset += aligned_size;
            values.emplace(std::move(key), copy);
            return copy;
        }
    };

    static AclScalarHostCache &scalar_host_cache()
    {
        // Async H2D copies may outlive temporary scalar buffers owned by an op.
        static AclScalarHostCache cache;
        return cache;
    }

    static const void *persistent_acl_scalar_data(const void *data, size_t size)
    {
        return scalar_host_cache().get(data, size);
    }

    void acl_scalar_cache_release_retired()
    {
        scalar_host_cache().release_retired();
    }

    unordered_map<uint32, string> opname_map = {
        // unary op
        {ns_cast, "Cast"},
        {ns_negative, "Neg"},
        {ns_abs, "Abs"},
        {ns_exp, "Exp"},
        {ns_log, "Log"},
        {ns_sqrt, "Sqrt"},
        {ns_ceil, "Ceil"},
        {ns_floor, "Floor"},
        {ns_round, "Round"},
        // m(round_int)
        // m(floor_int)
        // m(ceil_int)
        {ns_sin, "Sin"},
        {ns_cos, "Cos"},
        {ns_tan, "Tan"},
        {ns_asin, "Asin"},
        {ns_acos, "Acos"},
        {ns_atan, "Atan"},
        {ns_sinh, "Sinh"},
        {ns_cosh, "Cosh"},
        {ns_tanh, "Tanh"},
        {ns_asinh, "Asinh"},
        {ns_acosh, "Acosh"},
        {ns_atanh, "Atanh"},
        {ns_sigmoid, "Sigmoid"},
        {ns_erf, "Erf"},
        {ns_erfinv, "Erfinv"},
        {ns_logical_not, "LogicalNot"},
        {ns_bitwise_not, "BitwiseNot"},
        // binary op
        {ns_pow, "Pow"},
        {ns_maximum, "Maximum"},
        {ns_minimum, "Minimum"},
        {ns_add, "Add"},
        {ns_subtract, "Sub"},
        {ns_multiply, "Mul"},
        {ns_divide, "RealDiv"},
        {ns_floor_divide, "FloorDiv"},
        {ns_mod, "Mod"},
        {ns_less, "Less"},
        {ns_less_equal, "LessEqual"},
        {ns_greater, "Greater"},
        {ns_greater_equal, "GreaterEqual"},
        {ns_equal, "Equal"},
        {ns_not_equal, "NotEqual"},
        {ns_left_shift, "LeftShift"},
        {ns_right_shift, "RightShift"},
        {ns_logical_and, "LogicalAnd"},
        {ns_logical_or, "LogicalOr"},
        {ns_logical_xor, "LogicalXor"},
        {ns_bitwise_and, "BitwiseAnd"},
        {ns_bitwise_or, "BitwiseOr"},
        {ns_bitwise_xor, "BitwiseXor"},
    };

    class AclCpuFallbackScope
    {
        ExecutionBackendScope execution_scope{BackendId::Cpu};
        HostExecutionScope host_execution;
        Allocator *prev_allocator = nullptr;
        Allocator *prev_temp_allocator = nullptr;
        FusedOp *fused = nullptr;
        FusedOpContext *context = nullptr;
        loop_options_t tuned;
        loop_options_t *options = nullptr;

    public:
        AclCpuFallbackScope(const AclCpuFallbackScope &) = delete;
        AclCpuFallbackScope &operator=(const AclCpuFallbackScope &) = delete;

        explicit AclCpuFallbackScope(Op *op)
        {
            auto &exec = runtime_executor();
            prev_allocator = exec.allocator;
            prev_temp_allocator = exec.temp_allocator;
            exec.allocator = get_allocator(Device{BackendId::Cpu, 0}, false);
            exec.temp_allocator = get_allocator(Device{BackendId::Cpu, 0}, true);
            if (op->name() == string("fused"))
            {
                fused = static_cast<FusedOp *>(op);
                context = fused->context;
                tuned = fused->loop_options_tuned;
                options = fused->loop_options;
            }
        }

        ~AclCpuFallbackScope()
        {
            auto &exec = runtime_executor();
            exec.allocator = prev_allocator;
            exec.temp_allocator = prev_temp_allocator;
            if (fused)
            {
                fused->context = context;
                fused->loop_options_tuned.swap(tuned);
                fused->loop_options = options;
            }
        }
    };

    template<class Execute, class Fallback, class Cleanup>
    static void dispatch_acl_checked(const string &unsupported,
                                     Execute execute, Fallback fallback, Cleanup cleanup)
    {
        if (!unsupported.empty())
        {
            fallback(unsupported);
            return;
        }
        try
        {
            execute();
        }
        catch (...)
        {
            const auto original = std::current_exception();
            try { cleanup(); }
            catch (...) { std::fprintf(stderr, "ACL cleanup failed; preserving execution error\n"); }
            std::rethrow_exception(original);
        }
    }

    template<class Runner, bool UsesRegistry = true>
    class AclExecutionRunner : public Runner
    {
    public:
        using Runner::Runner;

        void run()
        {
            auto entry = acl_op_registry().end();
            if (UsesRegistry)
            {
                entry = acl_op_registry().find(this->name);
                INTERNAL_ASSERT(entry != acl_op_registry().end())
                    << "ACL launcher disappeared after preflight:" << this->name;
            }
            try
            {
                this->setupInputDesc();
                this->setupOutputDesc();
                this->executeOp(entry);
                this->cleanupDesc();
            }
            catch (...)
            {
                // setup may have constructed only some descriptors; cleanupDesc
                // assumes complete vectors, so use the actual constructed set.
                aclrtSynchronizeStream(aclstream);
                for (auto *tensor : this->inputTensors)
                    if (tensor) aclDestroyTensor(tensor);
                for (auto *tensor : this->outputTensors)
                    if (tensor) aclDestroyTensor(tensor);
                throw;
            }
        }
    };

    void fallback_cpu(Op *op, const string &reason)
    {
        check_backend_fallback(op->name(), accelerator_backend_id(), BackendId::Cpu, reason);
        USER_CHECK(op->definition().implementations.count(BackendId::Cpu))
            << "No CPU implementation for fallback of" << op->name();
        if (op->name() == string("code"))
            USER_CHECK(!static_cast<CodeOp *>(op)->cpu_src.empty())
                << "No CPU source for unsupported ACL code operator";
        AclCpuFallbackScope restore(op);
        Allocator *host_allocator = runtime_executor().allocator;
        for (auto v : op->inputs())
        {
            if (v->mem_ptr && v->allocator->is_cuda())
            {
                migrate_to_cpu(v, host_allocator);
            }
        }
        for (auto v : op->outputs())
        {
            if (v->mem_ptr && v->allocator->is_cuda())
            {
                migrate_to_cpu(v, host_allocator);
            }
        }
        op->do_run();
    }

    static string binary_acl_name(BinaryOp *op)
    {
        auto found = opname_map.find(op->ns);
        if (found == opname_map.end()) return {};
        if (op->x->dtype() == ns_bool && op->y->dtype() == ns_bool)
        {
            if (op->ns == ns_bitwise_or) return "LogicalOr";
            if (op->ns == ns_bitwise_and) return "LogicalAnd";
            if (op->ns == ns_bitwise_xor) return "LogicalXor";
        }
        return found->second;
    }

    static string fused_acl_name(Op *op)
    {
        const string name = op->name();
        if (name == "contiguous") return "Cast";
        if (name == "unary")
        {
            auto found = opname_map.find(op->ns);
            return found == opname_map.end() ? string() : found->second;
        }
        if (name == "binary") return binary_acl_name(static_cast<BinaryOp *>(op));
        if (name == "ternary") return "Select";
        if (name == "broadcast_to") return "Expand";
        if (name == "fuse_transpose") return "Transpose";
        if (name == "reduce")
        {
            if (op->ns == ns_add) return "ReduceSum";
            if (op->ns == ns_mean) return "ReduceMean";
            if (op->ns == ns_maximum) return "ReduceMax";
            if (op->ns == ns_minimum) return "ReduceMin";
            if (op->ns == ns_multiply) return "ReduceProd";
        }
        return {};
    }

    static bool acl_has_dtype(NanoString dtype)
    {
        return dtype == ns_bfloat16 || dtype == ns_float32 || dtype == ns_float16
            || dtype == ns_int64 || dtype == ns_int32 || dtype == ns_int8
            || dtype == ns_int16 || dtype == ns_uint8 || dtype == ns_uint16
            || dtype == ns_uint32 || dtype == ns_bool || dtype == ns_complex64;
    }

    static string fused_acl_unsupported(const vector<Op *> &ops)
    {
        for (auto *op : ops)
        {
            if (op->name() == string("array")) continue;
            const auto name = fused_acl_name(op);
            if (name.empty()) return string("unregistered fused operator variant: ") + op->name() + "/" + string(op->ns.to_cstring());
            auto found = acl_op_registry().find(name);
            if (found == acl_op_registry().end()) return "unregistered ACL launcher: " + name;
            INTERNAL_ASSERT(found->second.launcher()) << "Empty registered ACL launcher:" << name;
            if (op->name() == string("unary") || op->name() == string("contiguous"))
                INTERNAL_ASSERT(found->second.supports(name == "Cast"
                    ? AclOpFunctions::QueryKind::Cast : AclOpFunctions::QueryKind::Unary))
                    << "Wrong registered unary launcher signature:" << name;
            if (op->name() == string("binary"))
                INTERNAL_ASSERT(found->second.supports(name == "Add" || name == "Sub"
                    ? AclOpFunctions::QueryKind::Add : AclOpFunctions::QueryKind::Binary))
                    << "Wrong registered binary launcher signature:" << name;
            for (auto *input : op->inputs())
                if (!acl_has_dtype(input->dtype())) return name + " does not support input dtype " + string(input->dtype().to_cstring());
            for (auto *output : op->outputs())
                if (!acl_has_dtype(output->dtype())) return name + " does not support output dtype " + string(output->dtype().to_cstring());
            if ((name == "Add" || name == "Sub")
                && (op->input(0)->dtype() == ns_complex64
                    || op->input(1)->dtype() == ns_complex64
                    || op->output(0)->dtype() == ns_complex64))
                return name + " has no complex alpha-scalar implementation";
        }
        return {};
    }

    static void exec_acl_sequence(Op *op, const vector<Op *> &ops)
    {
        std::set<Var *> new_alloced;
        map<Op *, int> op_indeg;
        map<Var *, int> var_outdeg;
        std::queue<Op *> queue;

        for (Op *op : ops)
            op_indeg[op] = 0;

        map<Op *, vector<Op *>> out_map;
        map<Var *, vector<Op *>> from;

        int len = 0;
        for (Op *v : ops)
        {
            for (auto in : v->inputs())
                from[in].push_back(v);
            ++len;
        }
        for (Op *u : ops)
        {
            for (auto out : u->outputs())
            {
                if (from.find(out) != from.end())
                {
                    for (auto v : from[out])
                    {
                        ++op_indeg[v];
                        ++var_outdeg[out];
                        out_map[u].push_back(v);
                    }
                }
            }
        }
        for (Op *op : ops)
        {
            if (op_indeg[op] == 0)
                queue.push(op);
        }

        int total = 0;
        dispatch_acl_checked(fused_acl_unsupported(ops), [&]
        {
            while (!queue.empty())
            {
                total++;
                auto *current_op = queue.front();
                queue.pop();
                for (auto in : current_op->inputs())
                {
                    ASSERT(in->mem_ptr)
                        << "current fused operator input is not allocated:"
                        << current_op->name() << in;
                }
                for (auto out : current_op->outputs())
                {
                    if (out->mem_ptr)
                        continue;
                    new_alloced.insert(out);
                    INTERNAL_ASSERT(out->alloc(runtime_executor().allocator))
                        << "ACL fused output allocation returned no storage";
                }
                for (auto out : out_map[current_op])
                {
                    --op_indeg[out];
                    if (op_indeg[out] == 0)
                        queue.push(out);
                }
                if (current_op->name() == string("contiguous"))
                {
                    AclExecutionRunner<UnaryOpRunner> runner;
                    runner.add(current_op->inputs().front(), true);
                    runner.add(current_op->outputs().front(), false);
                    runner.name = "Cast";
                    runner.jt_name = current_op->name();
                    runner.run();
                }
                else if (current_op->name() == string("unary"))
                {
                    auto uop = (UnaryOp *)current_op;
                    AclExecutionRunner<UnaryOpRunner> op;
                    op.add(uop->x, true);
                    op.add(uop->y, false);
                    op.name = fused_acl_name(current_op);
                    op.jt_name = uop->name();
                    op.run();
                }
                else if (current_op->name() == string("binary"))
                {
                    auto bop = (BinaryOp *)current_op;
                    AclExecutionRunner<BinaryOpRunner> op;
                    op.add(bop->x, true);
                    op.add(bop->y, true);
                    op.add(bop->z, false);
                    op.name = fused_acl_name(current_op);
                    op.jt_name = bop->name();
                    op.run();
                }
                else if (current_op->name() == string("ternary"))
                {
                    auto top = (TernaryOp *)current_op;
                    AclExecutionRunner<TernaryOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    op.add(top->cond, true);
                    op.add(top->x, true);
                    op.add(top->y, true);
                    op.add(top->z, false);
                    op.run();
                }
                else if (current_op->name() == string("array"))
                {
                    auto aop = (ArrayOp *)current_op;
                    // The fused allocator can reuse a consumed constant's
                    // buffer before earlier ACL kernels finish. Queue the H2D
                    // copy on aclstream so reuse stays ordered with consumers.
                    const void *source = aop->ptr<void>();
                    // ArrayOp force-fuses every one-element tensor, including
                    // rank-1 integer indices such as chunk's [i]. Their host
                    // allocation can be recycled before this queued copy runs.
                    if (aop->output->num == 1)
                        source = persistent_acl_scalar_data(
                            source, aop->output->size);
                    auto ret = aclrtMemcpyAsync(
                        aop->output->mem_ptr, aop->output->size,
                        source, aop->output->size,
                        ACL_MEMCPY_HOST_TO_DEVICE, aclstream);
                    if (ret != ACL_SUCCESS)
                        throw std::runtime_error(
                            "aclrtMemcpyAsync failed: " +
                            acl_error_to_string(ret));
                }
                else if (current_op->name() == string("reduce"))
                {
                    auto rop = (ReduceOp *)current_op;
                    AclExecutionRunner<ReduceOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    if (rop->ns == ns_add)
                        op.op_idx = 9;
                    else if (rop->ns == ns_multiply)
                        op.op_idx = 13;
                    else if (rop->ns == ns_maximum)
                        op.op_idx = 11;
                    else if (rop->ns == ns_minimum)
                        op.op_idx = 12;
                    else if (rop->ns == ns_mean)
                        op.op_idx = 10;
                    else
                        LOGf << "op " << rop->ns << " not supported";
                    op.add(rop->x, true);

                    ReduceAttr *attr = new ReduceAttr();
                    for (int i = 0; i < rop->x->shape.size(); i++)
                        if (rop->reduce_mask & (1 << i))
                            attr->axes.push_back(i);
                    if (rop->x->shape.size() == rop->y->shape.size())
                        attr->keepdims = true;
                    else
                        attr->keepdims = false;

                    op.op_attr.reset(attr);
                    op.add(rop->y, false);
                    op.run();
                    // sync removed: aclstream is in-order and the shared
                    // workspace is guarded in mallocWorkSpace(). Draining here
                    // stalled the pipeline on every reduce (LayerNorm/softmax
                    // backward/Adam), which dominated NPU step time.
                }
                else if (current_op->name() == string("broadcast_to"))
                {
                    auto bop = (BroadcastToOp *)current_op;
                    AclExecutionRunner<ExpandOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    op.jt_name = "expand";
                    NanoVector xshape;
                    NanoVector zshape = bop->z->shape;
                    for (int i = 0; i < zshape.size(); i++)
                    {
                        if (bop->bcast_mask & (1 << i))
                        {
                            xshape.push_back(1);
                        }
                        else
                        {
                            xshape.push_back(zshape[i]);
                        }
                    }
                    op.setInputShapeOverride(xshape, bop->bcast_mask, bop->keepdims_mask);
                    op.add(bop->x, true);
                    op.add(bop->z, false);
                    op.run();
                }
                else if (current_op->name() == string("fuse_transpose"))
                {
                    // replace fuse_transpose with transpose
                    auto top = (TransposeOp *)current_op;
                    AclExecutionRunner<TransposeOpRunner> op;
                    op.name = fused_acl_name(current_op);
                    op.add(top->x, true);
                    op.add(top->y, false);
                    op.jt_name = "transpose";

                    ReduceAttr *attr = new ReduceAttr();
                    for (int i = 0; i < top->axes.size(); i++)
                        attr->axes.push_back(top->axes[i]);
                    op.op_attr.reset(attr);

                    op.run();
                }
                else
                {
                    LOGf << "op " << current_op->name() << " not supported";
                }

                for (auto in : current_op->inputs())
                {
                    --var_outdeg[in];
                    if (var_outdeg[in] == 0)
                    {
                        if (new_alloced.find(in) != new_alloced.end())
                        {
                            new_alloced.erase(in);
                            free_var_mem(in);
                        }
                    }
                }
            }
            INTERNAL_ASSERT(total == len) << "ACL fused graph has unresolved dependencies";
            while (!new_alloced.empty())
            {
                auto *value = *new_alloced.begin();
                new_alloced.erase(new_alloced.begin());
                free_var_mem(value);
            }
        }, [&](const string &reason)
        {
            fallback_cpu(op, reason);
        }, [&]
        {
            // Only an abandoned execution is drained. No SDK/kernel exception
            // is interpreted as permission to run a different backend.
            auto status = aclrtSynchronizeStream(aclstream);
            if (status != ACL_SUCCESS)
                std::fprintf(stderr, "ACL failure cleanup drain returned %d\n", int(status));
            for (auto *value : new_alloced)
            {
                try { if (value->allocator) free_var_mem(value); }
                catch (...) { std::fprintf(stderr, "ACL temporary cleanup failed\n"); }
            }
        });
    }

    void exec_fused_acl(Op *op)
    {
        auto *fused = static_cast<FusedOp *>(op);
        // One generated AscendC kernel for the whole group when it is a
        // float32 elementwise chain this backend can reproduce exactly;
        // otherwise the per-node launcher sequence below, unchanged.
        if (exec_fused_ascendc(fused)) return;
        exec_acl_sequence(op, fused->ops);
    }

    static void exec_single_acl(Op *op)
    {
        exec_acl_sequence(op, {op});
    }

    static void exec_acl_random(Op *op)
    {
        auto _op = (RandomOp *)op;
        AclExecutionRunner<RandomOpRunner> runner(
            _op->type == ns_uniform ? "RandomUniform" : "RandomNormal");
        auto out = op->output(0);
        const auto rng = reserve_acl_random(out->device_id, out->numel());
        RandomAttr *attr = new RandomAttr();
        attr->seed = rng.seed;
        attr->offset = rng.offset;
        runner.jt_name = "random";
        runner.op_attr.reset(attr);

        runner.add(out, false);
        runner.run();
    }

    static unordered_map<string, std::function<void(Op *)>> acl_ops = {
        {"getitem", exec_native_acl_getitem},
        {"setitem", exec_native_acl_setitem},
        // jittor's own transpose op is one aclnnPermute -- exactly what the ACL
        // CodeOp override used to build, but through jt.code: several us of
        // python plus a 26-entry string->double attribute map per node, against
        // ~1 us here. TransposeOpRunner reads both extra fields of ReduceAttr,
        // so both are set even though a permute uses neither.
        {"transpose", [](Op *op)
         {
             auto *_op = (TransposeOp *)op;
             AclExecutionRunner<TransposeOpRunner> runner;
             ReduceAttr *attr = new ReduceAttr();
             attr->axes.reserve(_op->axes.size());
             for (int i = 0; i < _op->axes.size(); ++i)
                 attr->axes.push_back(_op->axes[i]);
             attr->prod_dim = 0;
             attr->keepdims = false;
             runner.jt_name = "transpose";
             runner.op_attr.reset(attr);
             runner.add(_op->x, true);
             runner.add(_op->y, false);
             runner.run();
         }},
        {"fused_adamw", [](Op *op)
         {
             auto _op = (FusedAdamwOp *)op;
             AclExecutionRunner<AdamWListOpRunner, false> runner;
             AdamWAttr *attr = new AdamWAttr();
             attr->tensorCount = _op->parameters.size();
             attr->lr = _op->lr;
             attr->beta1 = _op->beta1;
             attr->beta2 = _op->beta2;
             attr->weightDecay = _op->weight_decay;
             attr->eps = _op->eps;
             runner.jt_name = "fused_adamw";
             runner.op_attr.reset(attr);
             for (auto value : _op->parameters) runner.add(value, true);
             for (auto value : _op->moments) runner.add(value, true);
             for (auto value : _op->variances) runner.add(value, true);
             for (auto value : _op->gradients) runner.add(value, true);
             runner.add(_op->step, true);
             for (auto value : _op->new_parameters) runner.add(value, false);
             for (auto value : _op->new_moments) runner.add(value, false);
             for (auto value : _op->new_variances) runner.add(value, false);
             runner.run();
         }},
        {"fused_sgd", [](Op *op)
         {
             auto _op = (FusedSgdOp *)op;
             AclExecutionRunner<FusedSgdOpRunner, false> runner;
             FusedSgdAttr *attr = new FusedSgdAttr();
             attr->tensorCount = _op->parameters.size();
             attr->lr = _op->lr;
             attr->momentum = _op->momentum;
             attr->weightDecay = _op->weight_decay;
             attr->dampening = _op->dampening;
             attr->nesterov = _op->nesterov;
             attr->maximize = _op->maximize;
             // jittor-core-gaps.md §3.3: the velocity buffer is zero-
             // initialized at optimizer construction and only holds real
             // running momentum from its SECOND touch onward -- the caller
             // (fused_sgd_acl, from SGD.step()'s per-group step counter)
             // says whether this call is the first, and the kernel below
             // must seed from the raw gradient then, not fold a dampened
             // recurrence into the zero buffer.
             attr->isFirstStep = _op->first_step;
             runner.jt_name = "fused_sgd";
             runner.op_attr.reset(attr);
             for (auto value : _op->parameters) runner.add(value, true);
             for (auto value : _op->velocities) runner.add(value, true);
             for (auto value : _op->gradients) runner.add(value, true);
             for (auto value : _op->new_parameters) runner.add(value, false);
             for (auto value : _op->new_velocities) runner.add(value, false);
             runner.run();
         }},
        {"mapped_matmul", [](Op *op)
         {
             auto *_op = (MappedMatmulOp *)op;
             // aclnn's cubeMathType: 0 = KEEP_DTYPE (true float32), 1 =
             // ALLOW_FP32_DOWN_PRECISION (HF32), the arithmetic torch_npu uses
             // by default and what `jt.acl_allow_hf32` selects.
             const int cube_math_type = _op->allow_reduced_precision ? 1 : 0;
             // aclnnMatmul takes the plain matrices; aclnnBatchMatMul takes a
             // rank-3 stack, and BatchMatMulOpRunner folds any further leading
             // axes into its descriptor, so attention's rank-4 operands arrive
             // here as one node and leave as one launch. Both runners call
             // their aclnn entry point directly and never read the registry
             // iterator, hence UsesRegistry=false.
             if (_op->a->shape.size() == 2)
             {
                 AclExecutionRunner<MatMulOpRunner, false> runner;
                 runner.jt_name = _op->trans_b ? "matmul_trans_1"
                     : _op->trans_a ? "matmul_trans_0" : "matmul";
                 runner.cube_math_type = cube_math_type;
                 runner.add(_op->a, true);
                 runner.add(_op->b, true);
                 runner.add(_op->c, false);
                 runner.run();
             }
             else
             {
                 AclExecutionRunner<BatchMatMulOpRunner, false> runner;
                 runner.jt_name = _op->trans_b ? "bmm_trans_1"
                     : _op->trans_a ? "bmm_trans_0" : "bmm";
                 runner.cube_math_type = cube_math_type;
                 runner.add(_op->a, true);
                 runner.add(_op->b, true);
                 runner.add(_op->c, false);
                 runner.run();
             }
         }},
        {"mapped_rms_norm", [](Op *op)
         {
             auto *_op = static_cast<MappedRmsNormOp *>(op);
             AclExecutionRunner<RmsNormOpRunner, false> runner;
             runner.jt_name = "rmsnorm";
             auto attr = std::unique_ptr<RmsNormAttr>(new RmsNormAttr());
             // Preserve the existing CodeOp bridge's float epsilon rounding.
             attr->eps = _op->eps;
             runner.op_attr = std::move(attr);
             runner.add(_op->x, true);
             runner.add(_op->weight, true);
             runner.add(_op->y, false);
             auto *scratch = _op->rstd_scratch.ptr;
             scratch->device_id = _op->y->device_id;
             scratch->placement = _op->y->placement;
             // The op owns this allocation for its whole lifetime, including
             // device-graph replay. It must not come from a per-launch pool.
             INTERNAL_ASSERT(scratch->alloc(runtime_executor().allocator))
                 << "Unable to allocate RMSNorm auxiliary scratch";
             runner.add(scratch, false);
             runner.run();
         }},
        {"mapped_packed_matmul", [](Op *op)
         {
             auto *_op = static_cast<MappedPackedMatmulOp *>(op);
             // Empty leading dimensions still have a valid ND output shape,
             // but CANN need not construct or launch a zero-row matrix product.
             if (!_op->c->num) return;
             AclExecutionRunner<PackedMatMulOpRunner, false> runner;
             runner.jt_name = "mapped_packed_matmul";
             runner.add(_op->a, true);
             runner.add(_op->b, true);
             runner.add(_op->c, false);
             runner.run();
         }},
        {"mapped_concat", [](Op *op)
         {
             auto *_op = static_cast<MappedConcatOp *>(op);
             if (!_op->y->num) return;
             AclExecutionRunner<ConcatOpRunner, false> runner;
             auto *attr = new ConcatAttr();
             attr->dim = _op->dim;
             attr->tensorNum = 0;
             runner.jt_name = "mapped_concat";
             runner.op_attr.reset(attr);
             // Empty extents contribute no elements. Omitting them also keeps
             // the vendor descriptor list valid when only one input is nonempty.
             for (auto *value : _op->tensors) {
                 if (!value->num) continue;
                 runner.add(value, true);
                 ++attr->tensorNum;
             }
             runner.add(_op->y, false);
             runner.run();
         }},
        {"argsort", [](Op *op)
         {
             // CANN Sort writes (values, indices); ArgsortOp holds the
             // indices in y and the sorted values in y_key.
             auto *_op = static_cast<ArgsortOp *>(op);
             AclExecutionRunner<SortOpRunner, false> runner(false, _op->dim, _op->descending);
             runner.jt_name = "argsort";
             runner.add(_op->x, true);
             runner.add(_op->y_key, false);
             runner.add(_op->y, false);
             runner.run();
         }},
        {"arg_reduce", [](Op *op)
         {
             auto _op = (ArgReduceOp *)op;
             AclExecutionRunner<ArgReduceOpRunner, false> runner(
                 _op->op == ns_maximum, _op->dim, _op->keepdims);
             runner.jt_name = "arg_reduce";
             runner.add(_op->x, true);
             runner.add(_op->y, false);
             runner.add(_op->y_key, false);
             runner.run();
         }},
        {"curand_random", exec_acl_random},
        // `curand_random` is the accelerator capability op the CUDA-family
        // backends publish. ACL has no separate capability op, so the core
        // `random` op reaches the same launcher under its own name.
        {"random", exec_acl_random},
        {"write_back", [](Op *op)
         {
             // Each entry is a plain device-to-device copy: `values[i]` into
             // the storage `written[i]` shares with `targets[i]` (set up in
             // WriteBackOp::infer_shape, backend-agnostic). CUDA batches all
             // entries into one fused kernel; ACL has no such primitive, so
             // each entry is its own aclrtMemcpyAsync on the current ACL
             // stream -- ordered with the rest of a captured step the same
             // way every other op here is. dtype/shape were already
             // USER_CHECKed at construction.
             auto *_op = (WriteBackOp *)op;
             for (uint i = 0; i < _op->targets.size(); ++i)
             {
                 const int64 bytes = _op->targets[i]->size;
                 if (!bytes || _op->written[i]->mem_ptr == _op->values[i]->mem_ptr)
                     continue;
                 auto ret = aclrtMemcpyAsync(
                     _op->written[i]->mem_ptr, bytes,
                     _op->values[i]->mem_ptr, bytes,
                     ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                 if (ret != ACL_SUCCESS)
                     throw std::runtime_error(
                         "aclrtMemcpyAsync failed: " +
                         acl_error_to_string(ret));
             }
         }},
    };

    static bool is_acl_random(const string &name)
    {
        return name == string("random") || name == string("curand_random");
    }

    static string mapped_acl_unsupported(Op *op, bool throw_invalid_variant)
    {
        auto iter = acl_ops.find(op->name());
        string unsupported;
        if (iter == acl_ops.end())
            return string("no registered ACL implementation for ") + op->name();
        INTERNAL_ASSERT(iter->second) << "Empty ACL implementation for" << op->name();
        for (auto *input : op->inputs())
            if (!acl_has_dtype(input->dtype()))
                unsupported = string(op->name()) + " does not support input dtype " + string(input->dtype().to_cstring());
        for (auto *output : op->outputs())
            if (!acl_has_dtype(output->dtype()))
                unsupported = string(op->name()) + " does not support output dtype " + string(output->dtype().to_cstring());
        if (unsupported.empty() && op->name() == string("getitem"))
            unsupported = acl_getitem_unsupported_reason(op, /*check_storage=*/throw_invalid_variant);
        if (unsupported.empty() && op->name() == string("setitem"))
            unsupported = acl_setitem_unsupported_reason(op, /*check_storage=*/throw_invalid_variant);
        if (op->name() == string("argsort"))
        {
            auto *sort = static_cast<ArgsortOp *>(op);
            const auto dtype = sort->x->dtype();
            if (dtype != ns_float16 && dtype != ns_float32 &&
                dtype != ns_int8 && dtype != ns_int16 &&
                dtype != ns_int32 && dtype != ns_int64 && dtype != ns_uint8)
                unsupported = "argsort requires a CANN Sort input dtype";
            if (sort->y->dtype() != ns_int64)
                unsupported = "argsort ACL indices must be int64 before output cast";
        }
        if (op->name() == string("arg_reduce"))
        {
            auto *reduce = static_cast<ArgReduceOp *>(op);
            if (throw_invalid_variant)
                USER_CHECK(reduce->op == ns_maximum || reduce->op == ns_minimum)
                    << "arg_reduce requires min or max";
            else if (reduce->op != ns_maximum && reduce->op != ns_minimum)
                unsupported = "arg_reduce requires min or max";
        }
        if (is_acl_random(op->name()))
        {
            auto *random = static_cast<RandomOp *>(op);
            if (throw_invalid_variant)
                USER_CHECK(random->type == ns_uniform || random->type == ns_normal)
                    << "random requires uniform or normal";
            else if (random->type != ns_uniform && random->type != ns_normal)
                unsupported = "random requires uniform or normal";
            const auto dtype = random->output->dtype();
            if (dtype != ns_float16 && dtype != ns_bfloat16 && dtype != ns_float32)
                unsupported = "random requires float16, bfloat16 or float32 output";
            const string name = random->type == ns_uniform ? "RandomUniform" : "RandomNormal";
            if (!acl_op_registry().count(name)) unsupported = "unregistered ACL launcher: " + name;
        }
        return unsupported;
    }

    static void exec_mapped_acl_ops(Op *op)
    {
        auto iter = acl_ops.find(op->name());
        const string unsupported = mapped_acl_unsupported(op, /*throw_invalid_variant=*/true);
        dispatch_acl_checked(unsupported, [&]
        {
            LOGv << "exec acl op " << op->name() << op;
            iter->second(op);
        }, [&](const string &reason)
        {
            fallback_cpu(op, reason);
        }, [&]
        {
            aclrtSynchronizeStream(aclstream);
        });
    }

    bool acl_op_may_fallback(Op *op)
    {
        if (!op || op->is_storage_view() || op->is_op(op_ids::array()))
            return false;
        if (op->is_op(op_ids::code()))
            return static_cast<const CodeOp *>(op)->backend != "acl";
        const auto &impl = op->implementation_on(BackendId::Acl);
        if (impl.kernel.fallback_only)
            return true;
        if (impl.kernel.native == exec_single_acl)
            return !fused_acl_unsupported({op}).empty();
        if (impl.kernel.native == exec_mapped_acl_ops)
            return !mapped_acl_unsupported(op, /*throw_invalid_variant=*/false).empty();
        return false;
    }

    static bool acl_fused_may_relay(const FusedOp *fop)
    {
        if (!fop || !enable_tuner) return false;
        // Only MatmulTuner and ConvTuner create relay groups, and only when
        // the backend registers the corresponding OpCapability.
        const bool has_matmul = has_op_capability(BackendId::Acl, OpCapability::Matmul);
        const bool has_conv = has_op_capability(BackendId::Acl, OpCapability::Conv2d)
            || has_op_capability(BackendId::Acl, OpCapability::Conv2dBackwardInput)
            || has_op_capability(BackendId::Acl, OpCapability::Conv2dBackwardWeight);
        if (!has_matmul && !has_conv) return false;
        bool has_reduce_add = false;
        bool has_mul = false;
        for (Op *sub : fop->ops)
        {
            if (sub->is_op(op_ids::reduce()) && sub->ns == ns_add) has_reduce_add = true;
            else if (sub->is_op(op_ids::binary()) && sub->ns == ns_multiply) has_mul = true;
        }
        return has_reduce_add && has_mul;
    }

    static jit_op_entry_t compile_acl_fused(Op *op)
    {
        LOGv << "compile" << op;
        auto *fop = static_cast<FusedOp *>(op);
        // Segments executed by exec_fused_acl (including exec_fused_ascendc)
        // never use generated CUDA/CPU C++ source or KernelIR tuning; skip
        // OpCompiler/post_pass/TunerManager unless a relay tuner can apply.
        if (!acl_fused_may_relay(fop))
            return &exec_fused_acl;
        OpCompiler oc(op);
        string *src = &oc.src;
        for (auto op_type : get_op_types())
            op_type->post_pass(&oc);
        string src_after_passes;
        // if is fused op
        if (oc.op)
        {
            TunerManager tm(&oc);
            src_after_passes = tm.tune();
            src = &src_after_passes;
        }
        op->optimize_generated_source(*src);
        // Tuning creates relay groups. Choose the executable only after the
        // registered passes have finished, preserving their source and key.
        if (!fop->context->vrm.relay_groups.empty())
        {
            LOGv << "relay fused op";
            return oc.compile(op->get_jit_key(get_jk()), *src);
        }
        return &exec_fused_acl;
    }

    static void exec_unsupported_acl(Op *op)
    {
        fallback_cpu(op, string("no registered ACL implementation for ") + op->name());
    }

    static jit_op_entry_t compile_acl_unsupported(Op *) { return &exec_unsupported_acl; }
    static jit_op_entry_t compile_acl_mapped(Op *) { return &exec_mapped_acl_ops; }
    static jit_op_entry_t compile_acl_single(Op *) { return &exec_single_acl; }

    static void exec_unmarked_acl_code(Op *op)
    {
        fallback_cpu(op, "accelerator source is not explicitly marked backend=acl");
    }

    static jit_op_entry_t compile_acl_code(Op *op)
    {
        const auto *code = static_cast<CodeOp *>(op);
        if (code->backend != "acl") return &exec_unmarked_acl_code;
        // Diagnostic marker for an ACL CodeOp compile, as before the registered
        // execution refactor. Tests capture acl_op_exec.cc at verbosity 100 and
        // look for it; a source without it makes every such capture silent.
        LOGv << "compile acl op";
        return compile_registered_source(op);
    }

    static OpImplementation compose_acl_implementation(
        const OpDef &definition, const OpImplementation &original)
    {
        // The same launcher sequence handles fused graphs and a standalone
        // primitive. Unsupported implementations stay explicit fallback entries;
        // other backends' OpDefs and constructors are never removed.
        static const set<string> primitives = {
            "unary", "binary", "ternary", "broadcast_to", "fuse_transpose", "reduce", "contiguous"};
        auto implementation = original;
        const auto &name = definition.name;
        // Backend-native extensions such as HCCL declare their own compiler
        // through configure_accelerator_kernel at registration.
        if (implementation.kernel.compile) return implementation;
        if (name == "fused")
            implementation.kernel.compile = compile_acl_fused;
        else if (name == "code")
            implementation.kernel.compile = compile_acl_code;
        else if (acl_ops.count(name))
        {
            implementation.kernel.compile = compile_acl_mapped;
            implementation.kernel.native = exec_mapped_acl_ops;
        }
        else if (primitives.count(name))
        {
            implementation.kernel.compile = compile_acl_single;
            implementation.kernel.native = exec_single_acl;
        }
        else
        {
            implementation.kernel.compile = compile_acl_unsupported;
            implementation.kernel.fallback_only = !implementation.kernel.native;
        }
        return implementation;
    }

    void init_acl_ops()
    {
        register_backend_implementation_composer(
            BackendId::Acl, compose_acl_implementation, "acl-native-v1");
        // Random's CPU OpDef deliberately does not advertise every accelerator;
        // the composer cannot create an entry missing from its backend mask.
        // Keep the generated jit callback: Op::run_jit uses it to enter the
        // provider's compiler even when native execution is also available.
        auto implementation = get_op_definition("random")->implementations.at(BackendId::Cpu);
        implementation.kernel.native = exec_mapped_acl_ops;
        implementation.kernel.compile = compile_acl_mapped;
        implementation.kernel.fallback_only = false;
        register_op_implementation("random", BackendId::Acl, implementation,
            "acl-native-random-v1");
    }

} // jittor
