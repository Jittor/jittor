#pragma once
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <aclnnop/aclnn_add_rms_norm.h>
#include <aclnnop/aclnn_add.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <queue>
#include <set>
#include <cmath>
#include <cstring>
#include <mutex>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "runtime/graph_capture.h"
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
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include "aclnnop/aclnn_rms_norm_grad.h"
#include "norms_op_acl.h"
#include "add_layer_norm_op_acl.h"

namespace jittor
{
    static void setupNormTensorDescs(
        const string &name,
        std::vector<aclTensor *> &pool,
        const vector<Var *> &vars,
        vector<vector<int64_t>> &shapes,
        vector<aclTensor *> &tensors,
        int nchwPrefix)
    {
        shapes.resize(vars.size());
        for (size_t idx = 0; idx < vars.size(); idx++)
        {
            auto &shape = shapes[idx];
            const auto &var_shape = vars[idx]->shape;
            shape.resize(var_shape.size());
            for (int j = 0; j < var_shape.size(); j++)
                shape[j] = var_shape[j];
        }
        tensors.resize(vars.size(), nullptr);
        for (size_t idx = 0; idx < vars.size(); idx++)
        {
            tensors[idx] = nullptr;
            auto ret = AcquireAclTensor(
                pool, shapes[idx], vars[idx]->mem_ptr, vars[idx]->size,
                get_dtype(vars[idx]->dtype()), &tensors[idx],
                int(idx) < nchwPrefix, vars[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": normalization input tensor creation failed. ERROR:" << ret;
        }
    }

    BatchNormOpRunner::BatchNormOpRunner() : BaseOpRunner("BatchNorm")
    {
    }

    void BatchNormOpRunner::setupInputDesc()
    {
        setupNormTensorDescs(name, scratch->descriptors, in_, inputShapes, inputTensors, 1);
    }

    void BatchNormOpRunner::setupOutputDesc()
    {
        setupNormTensorDescs(name, scratch->descriptors, out_, outputShapes, outputTensors, 1);
    }

    void BatchNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<BatchNormAttr *>(op_attr.get());
        ret = aclnnBatchNormGetWorkspaceSize(inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3], inputTensors[4], attr->is_train, attr->momentum, attr->eps, outputTensors[0], outputTensors[1], outputTensors[2], &workspaceSize, &executor);

        launch(ret, aclnnBatchNorm, true);

        return;
    }

    BatchNormBackwardOpRunner::BatchNormBackwardOpRunner() : BaseOpRunner("BatchNormBackward")
    {
    }

    void BatchNormBackwardOpRunner::setupInputDesc()
    {
        setupNormTensorDescs(name, scratch->descriptors, in_, inputShapes, inputTensors, 2);
    }

    void BatchNormBackwardOpRunner::setupOutputDesc()
    {
        setupNormTensorDescs(name, scratch->descriptors, out_, outputShapes, outputTensors, 1);
    }

    void BatchNormBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<BatchNormAttr *>(op_attr.get());
        bool outputMask[3] = {true, true, true};
        aclBoolArray *outMask = aclCreateBoolArray(outputMask, 3);
        ret = aclnnBatchNormBackwardGetWorkspaceSize(inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3], inputTensors[4], inputTensors[5], inputTensors[6], attr->is_train, attr->eps, outMask, outputTensors[0], outputTensors[1], outputTensors[2], &workspaceSize, &executor);

        launch(ret, aclnnBatchNormBackward, true);
        aclDestroyBoolArray(outMask);

        return;
    }

    LayerNormOpRunner::LayerNormOpRunner() : BaseOpRunner("LayerNorm")
    {
    }

    void LayerNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<LayerNormAttr *>(op_attr.get());
        if (attr && attr->size == 1 && in_.size() == 3 && (out_.size() == 1 || out_.size() == 3)
            && try_run_ascendc_layer_norm_fwd(
                in_[0], nullptr, in_[1], in_[2],
                out_[0],
                out_.size() == 3 ? out_[1] : nullptr,
                out_.size() == 3 ? out_[2] : nullptr,
                nullptr, attr->eps))
            return;

        ASSERT(out_.size() == 1 || out_.size() == 3)
            << "LayerNormOpRunner expects 1 or 3 outputs, got " << out_.size();

        ScopedDeviceScratch scratch_buf;
        ScopedRecycledTensor mean_guard{&scratch->descriptors, nullptr};
        ScopedRecycledTensor rstd_guard{&scratch->descriptors, nullptr};
        aclTensor *mean_tensor = nullptr;
        aclTensor *rstd_tensor = nullptr;

        if (out_.size() == 3)
        {
            mean_tensor = outputTensors[1];
            rstd_tensor = outputTensors[2];
        }
        else
        {
            Var *x_var = in_[0];
            const int rank = static_cast<int>(x_var->shape.size());
            std::vector<int64_t> reduced_shape(rank, 1);
            size_t reduced_num = 1;
            for (int i = 0; i < rank - attr->size; ++i)
            {
                reduced_shape[i] = x_var->shape[i];
                reduced_num *= static_cast<size_t>(x_var->shape[i]);
            }
            const size_t raw_bytes = std::max<size_t>(1, reduced_num * x_var->dsize());
            const size_t aligned_bytes = (raw_bytes + 31u) & ~size_t(31u);
            const int dev = acl_runtime_current_device();
            Allocator *alloc = runtime_executor().allocator;
            if (!alloc || alloc->device() != dev)
                alloc = get_allocator(dev, false);
            INTERNAL_ASSERT(alloc && alloc->device() == dev)
                << "LayerNorm: device scratch allocator unavailable for device " << dev;
            scratch_buf.init(alloc, aligned_bytes * 2u, "LayerNorm");
            void *mean_ptr = scratch_buf.ptr;
            void *rstd_ptr = static_cast<char *>(scratch_buf.ptr) + aligned_bytes;
            const aclDataType dt = get_dtype(x_var->dtype());
            auto r1 = AcquireAclTensor(
                scratch->descriptors, reduced_shape, mean_ptr,
                static_cast<int64_t>(raw_bytes), dt, &mean_guard.tensor,
                /*use_nchw=*/false, /*storage=*/nullptr);
            if (r1 != ACL_SUCCESS)
                LOGf << name << ": LayerNorm mean scratch tensor creation failed. ERROR:" << r1;
            auto r2 = AcquireAclTensor(
                scratch->descriptors, reduced_shape, rstd_ptr,
                static_cast<int64_t>(raw_bytes), dt, &rstd_guard.tensor,
                /*use_nchw=*/false, /*storage=*/nullptr);
            if (r2 != ACL_SUCCESS)
                LOGf << name << ": LayerNorm rstd scratch tensor creation failed. ERROR:" << r2;
            mean_tensor = mean_guard.tensor;
            rstd_tensor = rstd_guard.tensor;
        }

        aclIntArray *normalizedShape = aclCreateIntArray(attr->normalizedShape.data(), attr->size);
        ScopedIntArrayGuard norm_shape_guard{normalizedShape};
        ret = aclnnLayerNormGetWorkspaceSize(
            inputTensors[0], normalizedShape, inputTensors[1], inputTensors[2], attr->eps,
            outputTensors[0], mean_tensor, rstd_tensor, &workspaceSize, &executor);

        launch(ret, aclnnLayerNorm, true);
        aclDestroyIntArray(normalizedShape);
        normalizedShape = nullptr;
        return;
    }

    LayerNormBackwardOpRunner::LayerNormBackwardOpRunner() : BaseOpRunner("LayerNormBackward")
    {
    }

    void LayerNormBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // inputs : gradOut(0), input(1), mean(2), rstd(3), weight(4), bias(5)
        // outputs: gradInput(0), gradWeight(1), gradBias(2)
        auto attr = dynamic_cast<LayerNormAttr *>(op_attr.get());
        if (attr && attr->size == 1 && in_.size() == 6 && out_.size() == 3
            && try_run_ascendc_layer_norm_bwd(
                in_[0], in_[1], in_[2], in_[3], in_[4], nullptr,
                out_[0], out_[1], out_[2]))
            return;
        aclIntArray *normalizedShape = aclCreateIntArray(attr->normalizedShape.data(), attr->size);
        bool outputMask[3] = {true, true, true};
        aclBoolArray *outMask = aclCreateBoolArray(outputMask, 3);

        ret = aclnnLayerNormBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], normalizedShape, inputTensors[2],
            inputTensors[3], inputTensors[4], inputTensors[5], outMask,
            outputTensors[0], outputTensors[1], outputTensors[2],
            &workspaceSize, &executor);

        launch(ret, aclnnLayerNormBackward, true);
        aclDestroyIntArray(normalizedShape);
        aclDestroyBoolArray(outMask);

        return;
    }

    GroupNormOpRunner::GroupNormOpRunner() : BaseOpRunner("GroupNorm")
    {
    }

    void GroupNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<GroupNormAttr *>(op_attr.get());
        ret = aclnnGroupNormGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2],
            attr->batch, attr->channels, attr->spatialSize, attr->groups,
            attr->eps, outputTensors[0], outputTensors[1], outputTensors[2],
            &workspaceSize, &executor);
        launch(ret, aclnnGroupNorm, true);
    }

    GroupNormBackwardOpRunner::GroupNormBackwardOpRunner()
        : BaseOpRunner("GroupNormBackward")
    {
    }

    void GroupNormBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<GroupNormAttr *>(op_attr.get());
        bool outputMaskValues[3] = {true, true, true};
        std::unique_ptr<aclBoolArray, decltype(&aclDestroyBoolArray)> outputMask(
            aclCreateBoolArray(outputMaskValues, 3), aclDestroyBoolArray);
        if (!outputMask) LOGf << name << ": aclCreateBoolArray failed";
        ret = aclnnGroupNormBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
            inputTensors[4], attr->batch, attr->channels, attr->spatialSize,
            attr->groups, outputMask.get(), outputTensors[0], outputTensors[1],
            outputTensors[2], &workspaceSize, &executor);
        launch(ret, aclnnGroupNormBackward, true);
    }

    RmsNormOpRunner::RmsNormOpRunner() : BaseOpRunner("RmsNorm")
    {
    }

    void RmsNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        const auto *input = in_[0];
        const auto rank = input->shape.size();
        if (input->dtype() == ns_float16 && rank
                && input->shape[rank - 1] > 0 && input->shape[rank - 1] < 16
                && input->num > input->shape[rank - 1]
                && std::strncmp(acl_soc_name(), "Ascend310P", 10) == 0)
            LOGf << "RmsNorm on Ascend310P rejects float16 normalized widths below 16"
                 << "with multiple rows: the vendor kernel can return incorrect rows;"
                 << "use the portable RMSNorm path";
        auto attr = dynamic_cast<RmsNormAttr *>(op_attr.get());
        if (inputTensors.size() == 3 && outputTensors.size() == 3)
        {
            // Fused AddRmsNorm: in0=x, in1=residual, in2=gamma; out0=yOut, out1=xOut(x+res), out2=rstdOut.
            bool try_fused = (std::strncmp(acl_soc_name(), "Ascend310", 9) != 0);
            if (try_fused)
            {
                ret = aclnnAddRmsNormGetWorkspaceSize(
                    inputTensors[0], inputTensors[1], inputTensors[2], attr->eps,
                    outputTensors[0], outputTensors[2], outputTensors[1],
                    &workspaceSize, &executor);
                if (ret == ACL_SUCCESS)
                {
                    launch(ret, aclnnAddRmsNorm, true);
                    return;
                }
            }
            // Portable fallback: out1 = in0 + in1, then RmsNorm(out1, in2) -> (out0, out2)
            float one = 1.0f;
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(
                aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
            CHECK(alpha != nullptr);
            ret = aclnnAddGetWorkspaceSize(
                inputTensors[0], inputTensors[1], alpha.get(), outputTensors[1],
                &workspaceSize, &executor);
            launch(ret, aclnnAdd, false);
            ret = aclnnRmsNormGetWorkspaceSize(
                outputTensors[1], inputTensors[2], attr->eps,
                outputTensors[0], outputTensors[2], &workspaceSize, &executor);
            launch(ret, aclnnRmsNorm, true);
            return;
        }
        ret = aclnnRmsNormGetWorkspaceSize(
            inputTensors[0], inputTensors[1], attr->eps,
            outputTensors[0], outputTensors[1], &workspaceSize, &executor);

        launch(ret, aclnnRmsNorm, true);

        return;
    }

    RmsNormGradOpRunner::RmsNormGradOpRunner() : BaseOpRunner("RmsNormGrad")
    {
    }

    void RmsNormGradOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        if (out_[1]->dtype() == ns_float32)
        {
            ret = aclnnRmsNormGradGetWorkspaceSize(
                inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
                outputTensors[0], outputTensors[1], &workspaceSize, &executor);

            launch(ret, aclnnRmsNormGrad, true);
            return;
        }

        // aclnnRmsNormGrad accumulates dgamma in float32; when out_[1] matches a
        // reduced-precision weight (bf16/fp16), write into tiny 1D FP32 scratch
        // and cast into out_[1] in the same runner (avoiding jt.Function + Cast op).
        Var *dg_var = out_[1];
        const size_t raw_bytes = std::max<size_t>(1, static_cast<size_t>(dg_var->num) * sizeof(float));
        const size_t aligned_bytes = (raw_bytes + 31u) & ~size_t(31u);
        const int dev = acl_runtime_current_device();
        Allocator *alloc = runtime_executor().allocator;
        if (!alloc || alloc->device() != dev)
            alloc = get_allocator(dev, false);
        INTERNAL_ASSERT(alloc && alloc->device() == dev)
            << "RmsNormGrad: device scratch allocator unavailable for device " << dev;
        ScopedDeviceScratch scratch_buf;
        scratch_buf.init(alloc, aligned_bytes, "RmsNormGrad");
        ScopedRecycledTensor dgamma_fp32{&scratch->descriptors, nullptr};
        auto r = AcquireAclTensor(
            scratch->descriptors, outputShapes[1], scratch_buf.ptr,
            static_cast<int64_t>(raw_bytes), ACL_FLOAT, &dgamma_fp32.tensor,
            /*use_nchw=*/false, /*storage=*/nullptr);
        if (r != ACL_SUCCESS)
            LOGf << name << ": RmsNormGrad dgamma scratch tensor creation failed. ERROR:" << r;

        ret = aclnnRmsNormGradGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
            outputTensors[0], dgamma_fp32.tensor, &workspaceSize, &executor);
        launch(ret, aclnnRmsNormGrad, true);

        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnCastGetWorkspaceSize(
            dgamma_fp32.tensor, get_dtype(dg_var->dtype()), outputTensors[1],
            &workspaceSize, &executor);
        launch(ret, aclnnCast, true);

        return;
    }

    namespace
    {
        struct EagerGroupNormDeviceScratch
        {
            void *mean_ptr = nullptr;
            void *rstd_ptr = nullptr;
            size_t cap_bytes = 0;
        };

        struct EagerGroupNormScratchState
        {
            std::mutex mu;
            std::unordered_map<int, EagerGroupNormDeviceScratch> by_device;
        };

        EagerGroupNormScratchState &eager_group_norm_scratch_state()
        {
            static auto *state = new EagerGroupNormScratchState();
            return *state;
        }
    } // namespace

    void acl_eager_group_norm_scratch_clear() noexcept
    {
        auto &st = eager_group_norm_scratch_state();
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.by_device.empty()) return;
        const bool alive = acl_backend_is_alive();
        int32_t prev_dev = -1;
        const bool have_prev = (aclrtGetDevice(&prev_dev) == ACL_SUCCESS);
        int32_t cur_dev = prev_dev;
        for (auto &kv : st.by_device)
        {
            bool dev_ok = (cur_dev == kv.first) || (aclrtSetDevice(kv.first) == ACL_SUCCESS);
            if (dev_ok)
            {
                cur_dev = kv.first;
                bool sync_ok = true;
                if (alive)
                {
                    aclrtStream cs = acl_current_stream();
                    if (cs) sync_ok = (aclrtSynchronizeStream(cs) == ACL_SUCCESS);
                }
                if (sync_ok)
                {
                    if (kv.second.mean_ptr) aclrtFree(kv.second.mean_ptr);
                    if (kv.second.rstd_ptr) aclrtFree(kv.second.rstd_ptr);
                }
            }
            kv.second.mean_ptr = nullptr;
            kv.second.rstd_ptr = nullptr;
            kv.second.cap_bytes = 0;
        }
        st.by_device.clear();
        if (have_prev && cur_dev != prev_dev && prev_dev >= 0)
            aclrtSetDevice(prev_dev);
    }

    bool acl_eager_group_norm(
        Var *x, Var *weight, Var *bias, int64_t num_groups, double eps, Var *out)
    {
        if (!x || !out || !x->mem_ptr || !out->mem_ptr)
            return false;
        if (!x->is_contiguous() || !out->is_contiguous())
            return false;
        const size_t rank = x->shape.size();
        if (rank < 2 || rank > 8 || out->shape != x->shape)
            return false;
        if (x->num <= 0 || out->num != x->num || x->dtype() != out->dtype())
            return false;
        const NanoString dt = x->dtype();
        if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            return false;
        if (dt == ns_bfloat16 && !acl_soc_supports_bfloat16())
            return false;
        if (!std::isfinite(eps) || eps <= 0.0 || num_groups <= 0)
            return false;
        const int64_t N = x->shape[0];
        const int64_t C = x->shape[1];
        if (N <= 0 || C <= 0 || (C % num_groups) != 0)
            return false;
        int64_t HxW = 1;
        for (size_t i = 2; i < rank; ++i)
        {
            if (x->shape[i] <= 0) return false;
            HxW *= x->shape[i];
        }
        // Preserve the 910B3 aclnnGroupNorm 2 <= HxW <= 7 performance-cliff guard.
        if (HxW >= 2 && HxW <= 7)
            return false;
        if (weight)
        {
            if (!weight->mem_ptr || !weight->is_contiguous() || weight->shape.size() != 1
                || weight->shape[0] != C || weight->dtype() != dt)
                return false;
        }
        if (bias)
        {
            if (!bias->mem_ptr || !bias->is_contiguous() || bias->shape.size() != 1
                || bias->shape[0] != C || bias->dtype() != dt)
                return false;
        }

        const int dev = acl_runtime_current_device();
        const size_t stat_bytes = static_cast<size_t>(N * num_groups) * x->dsize();
        const size_t alloc_bytes = std::max<size_t>((stat_bytes + 255u) & ~size_t(255u), 256u);
        auto &st = eager_group_norm_scratch_state();
        std::lock_guard<std::mutex> scratch_lk(st.mu);
        auto &slot = st.by_device[dev];
        if (alloc_bytes > slot.cap_bytes)
        {
            if (acl_live_graphs() > 0 || graph_capture_active())
                return false;
            void *new_mean = nullptr;
            void *new_rstd = nullptr;
            if (aclrtMalloc(&new_mean, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
                return false;
            if (aclrtMalloc(&new_rstd, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
            {
                aclrtFree(new_mean);
                return false;
            }
            if (slot.mean_ptr || slot.rstd_ptr)
            {
                // Drain stream before releasing smaller persistent scratch.
                if (aclrtSynchronizeStream(aclstream) != ACL_SUCCESS)
                {
                    aclrtFree(new_mean);
                    aclrtFree(new_rstd);
                    return false;
                }
                if (slot.mean_ptr) aclrtFree(slot.mean_ptr);
                if (slot.rstd_ptr) aclrtFree(slot.rstd_ptr);
            }
            slot.mean_ptr = new_mean;
            slot.rstd_ptr = new_rstd;
            slot.cap_bytes = alloc_bytes;
        }
        void *mean_ptr = slot.mean_ptr;
        void *rstd_ptr = slot.rstd_ptr;

        struct ScratchGuard {
            AclRunnerScratch *s;
            ~ScratchGuard() { acl_scratch_release(s); }
        } guard{acl_scratch_acquire()};
        auto &pool = guard.s->descriptors;

        std::vector<int64_t> x_sh(rank);
        for (size_t i = 0; i < rank; ++i) x_sh[i] = x->shape[i];
        const std::vector<int64_t> c_sh{C};
        const std::vector<int64_t> stat_sh{N, num_groups};
        const aclDataType acl_dt = get_dtype(dt);

        ScopedRecycledTensor x_t{&pool, nullptr};
        ScopedRecycledTensor w_t{&pool, nullptr};
        ScopedRecycledTensor b_t{&pool, nullptr};
        ScopedRecycledTensor out_t{&pool, nullptr};
        ScopedRecycledTensor mean_t{&pool, nullptr};
        ScopedRecycledTensor rstd_t{&pool, nullptr};

        if (AcquireAclTensor(pool, x_sh, x->mem_ptr, x->size, acl_dt, &x_t.tensor, false, x) != ACL_SUCCESS)
            return false;
        if (weight && AcquireAclTensor(pool, c_sh, weight->mem_ptr, weight->size, acl_dt, &w_t.tensor, false, weight) != ACL_SUCCESS)
            return false;
        if (bias && AcquireAclTensor(pool, c_sh, bias->mem_ptr, bias->size, acl_dt, &b_t.tensor, false, bias) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, x_sh, out->mem_ptr, out->size, acl_dt, &out_t.tensor, false, out) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, stat_sh, mean_ptr, static_cast<int64_t>(stat_bytes), acl_dt, &mean_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;
        if (AcquireAclTensor(pool, stat_sh, rstd_ptr, static_cast<int64_t>(stat_bytes), acl_dt, &rstd_t.tensor, false, nullptr) != ACL_SUCCESS)
            return false;

        uint64_t ws_size = 0;
        aclOpExecutor *executor = nullptr;
        auto ws_ret = aclnnGroupNormGetWorkspaceSize(
            x_t.tensor, w_t.tensor, b_t.tensor,
            N, C, HxW, num_groups, eps,
            out_t.tensor, mean_t.tensor, rstd_t.tensor,
            &ws_size, &executor);
        if (ws_ret != ACL_SUCCESS)
            LOGf << "ACL GroupNorm workspace query failed, return code " << ws_ret
                 << " " << acl_error_to_string(ws_ret);
        if (ws_size > 0)
            mallocWorkSpace(ws_size);
        auto launch_ret = aclnnGroupNorm(ws_size > 0 ? workspaceAddr : nullptr, ws_size, executor, aclstream);
        if (launch_ret != ACL_SUCCESS)
            LOGf << "ACL GroupNorm launch failed, return code " << launch_ret
                 << " " << acl_error_to_string(launch_ret);
        if (runtime_device_state().sync_run)
        {
            auto sret = aclrtSynchronizeStream(aclstream);
            if (sret != ACL_SUCCESS)
                LOGf << "ACL GroupNorm sync failed, return code " << sret
                     << " " << acl_error_to_string(sret);
        }
        return true;
    }

}
