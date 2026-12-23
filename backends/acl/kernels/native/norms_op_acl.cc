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

    GemmaRmsNormOpRunner::GemmaRmsNormOpRunner() : BaseOpRunner("GemmaRmsNorm")
    {
    }

    void GemmaRmsNormOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        if (inputTensors.size() == 3 && outputTensors.size() == 3)
        {
            // Fused Add + GemmaRmsNorm: in0=x, in1=residual, in2=gamma; out0=yOut, out1=xOut(x+res), out2=rstdOut.
            float one = 1.0f;
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(
                aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
            CHECK(alpha != nullptr);
            ret = aclnnAddGetWorkspaceSize(
                inputTensors[0], inputTensors[1], alpha.get(), outputTensors[1],
                &workspaceSize, &executor);
            launch(ret, aclnnAdd, false);
            ret = aclnnGemmaRmsNormGetWorkspaceSize(
                outputTensors[1], inputTensors[2], eps,
                outputTensors[0], outputTensors[2], &workspaceSize, &executor);
            launch(ret, aclnnGemmaRmsNorm, true);
            return;
        }
        ret = aclnnGemmaRmsNormGetWorkspaceSize(
            inputTensors[0], inputTensors[1], eps,
            outputTensors[0], outputTensors[1], &workspaceSize, &executor);
        launch(ret, aclnnGemmaRmsNorm, true);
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

} // namespace jittor
