#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <cstdint>
#include <tuple>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "ops/composite/random_op.h"
#include "ops/reduce_op.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "core/fused_op.h"
#include "ops/unary_op.h"
#include "ops/ternary_op.h"
#include "core/executor.h"
#include "runtime/device.h"
#include "mem/allocator.h"
#include "mem/allocator/sfrl_allocator.h"
#include "runtime/graph_capture.h"
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include "binary_op_acl.h"
#include "base_op.h"

namespace jittor
{
    namespace
    {
        // Scratch blocks are leased, never shared: acquire pops one and the
        // runner's destructor pushes the same one back. A runner built inside
        // another runner's executeOp therefore holds a different block.
        constexpr size_t kMaxPooledScratch = 32;

        void destroy_scratch(AclRunnerScratch *scratch) noexcept
        {
            if (!scratch)
                return;
            if (acl_backend_is_alive())
            {
                for (aclTensor *desc : scratch->descriptors)
                {
                    if (desc)
                        aclDestroyTensor(desc);
                }
            }
            scratch->descriptors.clear();
            delete scratch;
        }

        struct ThreadScratchPool
        {
            std::vector<AclRunnerScratch *> pool;
            ~ThreadScratchPool()
            {
                for (AclRunnerScratch *scratch : pool)
                    destroy_scratch(scratch);
                pool.clear();
            }
        };

        std::vector<AclRunnerScratch *> &scratch_pool()
        {
            static thread_local ThreadScratchPool holder;
            return holder.pool;
        }
    }

    AclRunnerScratch *acl_scratch_acquire()
    {
        auto &pool = scratch_pool();
        if (pool.empty())
            return new AclRunnerScratch();
        auto *scratch = pool.back();
        pool.pop_back();
        return scratch;
    }

    void acl_scratch_release(AclRunnerScratch *scratch) noexcept
    {
        if (!scratch)
            return;
        // reset() keeps the vector buffers and drops their contents, which is
        // the whole point of the lease.
        scratch->reset();
        try
        {
            auto &pool = scratch_pool();
            if (pool.size() >= kMaxPooledScratch)
            {
                destroy_scratch(scratch);
                return;
            }
            pool.push_back(scratch);
        }
        catch (...)
        {
            destroy_scratch(scratch);
        }
    }

    // A var whose whole storage is a single element but whose logical shape is
    // larger. jittor materialises `x <op> scalar` this way: the broadcast node
    // is folded away and the operand becomes a stride-0 view of the four bytes
    // the `array` op wrote.
    static inline bool is_scalar_expansion(Var *v)
    {
        return v && ((v->num > 1 && !v->is_contiguous() && v->storage_span_bytes() == v->dsize())
                     || (v->num == 1 && v->is_contiguous() && v->shape.size() == 0));
    }

    // Common functionality for adding input/output variables
    void BaseOpRunner::add(Var *v, bool is_input)
    {
        if (is_input)
        {
            in_.push_back(v);
        }
        else
        {
            out_.push_back(v);
        }
        return;
    }

    bool BaseOpRunner::flattenDenseElementwise() const
    {
        if (out_.empty() || out_[0]->shape.size() <= 8
            || !allowsFlattenedElementwise()) return false;
        const auto count = out_[0]->num;
        for (auto* value : out_)
            if (!value->is_contiguous() || value->num != count) return false;
        for (auto* value : in_)
            if (!value->is_contiguous() || (value->num != 1 && value->num != count))
                return false;
        return true;
    }

    void BaseOpRunner::checkPayloadTypes(size_t first) const
    {
        const bool complex = out_.at(0)->dtype() == ns_complex64;
        for (size_t i = first; i < in_.size(); ++i)
            USER_CHECK((in_[i]->dtype() == ns_complex64) == complex)
                << name << "requires matching complex64 inputs";
        for (auto* output : out_)
            USER_CHECK((output->dtype() == ns_complex64) == complex)
                << name << "requires matching complex64 outputs";
    }

    void BaseOpRunner::setupInputDesc()
    {
        auto input_num = in_.size();
        const bool flattened = flattenDenseElementwise();
        inputShapes.resize(input_num);
        // CANN infers the result shape from the operands, so collapsing *every*
        // operand to one element would make it infer a one-element result and
        // reject the real output. At least one operand therefore keeps its full
        // shape; when they are all one-element expansions nothing is collapsed
        // and the launch is exactly what it was before.
        bool collapse = false;
        if (collapsesScalarInputs())
        {
            size_t collapsible = 0;
            for (size_t i = 0; i < input_num; i++)
                if (is_scalar_expansion(in_[i])) collapsible++;
            collapse = collapsible && collapsible < input_num;
        }
        for (size_t input_idx = 0; input_idx < input_num; input_idx++)
        {
            // Built in place: the shape used to be assembled in a temporary
            // vector and then copied into inputShapes, two allocations per
            // input per launch.
            auto &shape = inputShapes[input_idx];
            Var *v = in_[input_idx];
            if (collapse && is_scalar_expansion(v))
            {
                // One element behind a stride-0 expansion: hand CANN the real
                // shape and let it broadcast (see collapsesScalarInputs).
                shape.assign(1, 1);
                continue;
            }
            const auto &var_shape = v->shape;
            if (flattened)
            {
                // Dense pointwise work (including scalar Expand in backward)
                // has the same element order after removing logical axes.
                shape.assign(1, v->num);
                continue;
            }
            shape.resize(var_shape.size());
            for (int j = 0; j < var_shape.size(); j++)
            {
                shape[j] = var_shape[j];
            }
        }

        inputTensors.resize(input_num, nullptr);
        for (size_t idx = 0; idx < input_num; idx++)
        {
            inputTensors[idx] = nullptr;
            // A collapsed input is described as a contiguous one-element
            // tensor, so it must not carry the expanded/rank-0 var as its
            // storage -- apply_storage_strides expects matching logical rank.
            const bool collapsed = collapse && is_scalar_expansion(in_[idx]);
            if (payload_copy && in_[idx]->dtype() == ns_complex64) {
                USER_CHECK(inputShapes[idx].size() <= 8) << name << "requires input rank <= 8";
            }
            auto ret = AcquireAclTensor(scratch->descriptors, inputShapes[idx], in_[idx]->mem_ptr, in_[idx]->size, payload_copy ? acl_payload_dtype(in_[idx]) : get_dtype(in_[idx]->dtype()), &inputTensors[idx], use_nchw, (collapsed || flattened) ? nullptr : in_[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << ret;
        }
    }

    void BaseOpRunner::cleanupDesc()
    {
        // Setup may have populated only part of either descriptor vector.
        for (auto* slots : {&inputTensors, &outputTensors}) {
            for (auto*& desc : *slots) {
                if (!desc) continue;
                auto* tensor = desc;
                desc = nullptr;
                try {
                    RecycleAclTensor(scratch->descriptors, tensor);
                } catch (const std::bad_alloc&) {
                    // A failed pool growth must not mask the launch error.
                    aclDestroyTensor(tensor);
                }
            }
        }
    }

    void BaseOpRunner::setupOutputDesc()
    {
        auto output_num = out_.size();
        const bool flattened = flattenDenseElementwise();

        outputShapes.resize(output_num);
        for (size_t output_idx = 0; output_idx < output_num; output_idx++)
        {
            auto &shape = outputShapes[output_idx];
            const auto &var_shape = out_[output_idx]->shape;
            if (flattened)
            {
                shape.assign(1, out_[output_idx]->num);
                continue;
            }
            shape.resize(var_shape.size());
            for (int j = 0; j < var_shape.size(); j++)
            {
                shape[j] = var_shape[j];
            }
        }

        outputTensors.resize(output_num, nullptr);
        for (size_t idx = 0; idx < output_num; idx++)
        {
            outputTensors[idx] = nullptr;
            if (payload_copy && out_[idx]->dtype() == ns_complex64) {
                USER_CHECK(outputShapes[idx].size() <= 8) << name << "requires output rank <= 8";
                USER_CHECK(acl_complex_layout(out_[idx], true))
                    << name << "requires a disjoint complex64 destination";
            }
            auto ret = AcquireAclTensor(scratch->descriptors, outputShapes[idx], out_[idx]->mem_ptr, out_[idx]->size, payload_copy ? acl_payload_dtype(out_[idx]) : get_dtype(out_[idx]->dtype()), &outputTensors[idx], use_nchw, flattened ? nullptr : out_[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": output tensor creation failed. ERROR:" << ret;
        }
    }

    void BaseOpRunner::syncRun()
    {
        if (!runtime_device_state().sync_run)
            return;
        auto sync_ret = aclrtSynchronizeStream(aclstream);
        if (sync_ret != ACL_SUCCESS)
        {
            LOGf << "ACL operator" << name
                 << ": aclrtSynchronizeStream failed, return code"
                 << sync_ret << acl_error_to_string(sync_ret);
        }
    }

    void BaseOpRunner::checkRet(aclnnStatus ret)
    {
        if (ret == ACL_SUCCESS)
            return;
        const char *recent_error = aclGetRecentErrMsg();
        LOGf << "ACL operator" << name
             << ": aclnn workspace-size query failed, return code" << ret
             << acl_error_to_string(ret) << "recent error:"
             << (recent_error == nullptr ? "unavailable" : recent_error);
    }

    void BaseOpRunner::launch(aclnnStatus workspace_ret,
                              AclExecuteLauncher launcher,
                              bool synchronize,
                              aclrtStream independent_stream)
    {
        checkRet(workspace_ret);
        if (!launcher)
            LOGf << "ACL operator has an empty execute launcher:" << name;
        if (workspaceSize > 0)
            mallocWorkSpace(workspaceSize);
        // CANN can load a program on the first launch even when the
        // workspace came from a cache. Check the *remaining* HBM after
        // workspace allocation so a reused workspace is never charged twice.
        // Keep the hot path thread-local and never collect during recording.
        using Binary = std::tuple<int, std::uintptr_t, uint32, uint32>;
        static thread_local std::set<Binary> loaded;
        const int device = acl_runtime_current_device();
        const Binary key{device, reinterpret_cast<std::uintptr_t>(launcher),
                         in_.empty() || !in_[0] ? 0u : in_[0]->dtype().data,
                         out_.empty() || !out_[0] ? 0u : out_[0]->dtype().data};
        const bool cold = device >= 0 && !loaded.count(key)
            && !graph_capture_active() && !acl_graph_capture_active() && !acl_live_graphs();
        if (cold) {
            size_t available = 0, total = 0;
            const auto& ops = backend_ops(BackendId::Acl);
            if (ops.memory_info) {
                ops.memory_info(device, available, total);
                if (total > 0)
                    sfrl_reserve_for_driver({BackendId::Acl, device}, available, total);
            }
        }
        // The shared workspace belongs to the compute stream. Only a
        // workspace-free call can use a stream joined by its caller.
        CHECK(!independent_stream || (!workspaceSize && !synchronize));
        auto launch_ret = independent_stream
            ? launcher(nullptr, 0, executor, independent_stream)
            : launcher(workspaceAddr, workspaceSize, executor, aclstream);
        if (launch_ret != ACL_SUCCESS)
            LOGf << "ACL operator" << name
                 << ": execute launcher failed, return code" << launch_ret
                 << acl_error_to_string(launch_ret);
        if (cold && launch_ret == ACL_SUCCESS)
            loaded.insert(key);
        if (synchronize)
            syncRun();
    }

    void BaseOpRunner::zeroOutput(size_t out_idx)
    {
        CHECK(out_idx < out_.size() && out_idx < outputTensors.size());
        auto *out = out_[out_idx];
        if (out->size == 0)
            return;
        if (out->size >= 4096 && !out->dtype().is_complex())
        {
            ret = aclnnInplaceZeroGetWorkspaceSize(outputTensors[out_idx], &workspaceSize, &executor);
            launch(ret, aclnnInplaceZero, false);
        }
        else
        {
            auto mret = aclrtMemsetAsync(out->mem_ptr, out->size, 0, out->size, aclstream);
            if (mret != ACL_SUCCESS)
                LOGf << name << ": aclrtMemsetAsync failed. ERROR:" << mret;
        }
    }

    // Base run method with common operator lookup logic
    void BaseOpRunner::run()
    {
        auto it = acl_op_registry().find(name);
        if (it == acl_op_registry().end())
            LOGf << "ACL operator has no registered launcher:" << name;
        struct DescriptorGuard {
            BaseOpRunner& runner;
            ~DescriptorGuard() { runner.cleanupDesc(); }
        } guard{*this};
        setupInputDesc();
        setupOutputDesc();
        executeOp(it);
    }

}
