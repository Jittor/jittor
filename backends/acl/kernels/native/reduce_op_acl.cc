#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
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
#include "aclnnop/aclnn_prod.h"
#include "reduce_op_acl.h"

namespace jittor
{
    ReduceOpRunner::ReduceOpRunner() : BaseOpRunner("reduce")
    {
        use_nchw = false;
    }

    ReduceOpRunner::~ReduceOpRunner()
    {
        if (dim != nullptr)
            aclDestroyIntArray(dim);
    }

    void ReduceOpRunner::setupInputDesc()
    {
        auto input_num = in_.size();
        inputShapes.resize(input_num);
        for (size_t input_idx = 0; input_idx < input_num; input_idx++)
        {
            auto &shape = inputShapes[input_idx];
            const auto &var_shape = in_[input_idx]->shape;
            // ACL reduce kernels (aclnnAmax/Amin/...) reject 1-D inputs with
            // ERROR 161002. Pad a 1-D input to 2-D (1, N); axes are shifted by
            // +1 in setupOutputDesc so the reduction result is unchanged.
            if (input_idx == 0 && var_shape.size() == 1)
            {
                shape.resize(2);
                shape[0] = 1;
                shape[1] = var_shape[0];
                input_padded_1d = true;
            }
            else
            {
                shape.resize(var_shape.size());
                for (int j = 0; j < var_shape.size(); j++)
                    shape[j] = var_shape[j];
            }
        }

        inputTensors.resize(input_num, nullptr);
        for (size_t idx = 0; idx < input_num; idx++)
        {
            inputTensors[idx] = nullptr;
            auto ret = AcquireAclTensor(scratch->descriptors, inputShapes[idx], in_[idx]->mem_ptr, in_[idx]->size, get_dtype(in_[idx]->dtype()), &inputTensors[idx], use_nchw, in_[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << ret;
        }
    }

    void ReduceOpRunner::setupOutputDesc()
    {
        auto output_num = out_.size();
        outputShapes.resize(output_num);
        for (size_t output_idx = 1; output_idx < output_num; output_idx++)
        {
            auto &shape = outputShapes[output_idx];
            const auto &var_shape = out_[output_idx]->shape;
            shape.resize(var_shape.size());
            for (int j = 0; j < var_shape.size(); j++)
                shape[j] = var_shape[j];
        }

        attr = dynamic_cast<ReduceAttr *>(op_attr.get());
        keepdims = attr->keepdims;
        // A 1-D reduce is always a full reduce producing a single element.
        // When the input was padded to (1, N) we reduce over all padded axes
        // and force a scalar output (keepdims off): ACL rejects the (1,)/keepdims
        // combination with ERROR 161002 but accepts a true scalar.
        shifted_axes_.assign(attr->axes.begin(), attr->axes.end());
        if (input_padded_1d)
        {
            shifted_axes_.clear();
            for (int64_t ax = 0; ax < (int64_t)inputShapes[0].size(); ax++)
                shifted_axes_.push_back(ax);
            keepdims = false;
        }
        dim = aclCreateIntArray(shifted_axes_.data(), shifted_axes_.size());

        // Jittor's broadcast backward may keep only some reduced axes. CANN
        // accepts one keepdims boolean, so describe its canonical result over
        // the same flat output storage; retained singleton axes change no data.
        outputShapes[0].clear();
        for (size_t axis = 0; axis < inputShapes[0].size(); ++axis)
        {
            const bool reduced = std::find(shifted_axes_.begin(),
                shifted_axes_.end(), axis) != shifted_axes_.end();
            if (!reduced)
                outputShapes[0].push_back(inputShapes[0][axis]);
            else if (keepdims)
                outputShapes[0].push_back(1);
        }

        if (op_idx <= 13)
        {
            // Sum/mean/extrema require the retained singleton axes when
            // keepdims is true. The full-product API has no keepdims argument
            // and always consumes a scalar descriptor over the same storage.
            if (input_padded_1d ||
                (attr->axes.size() == in_[0]->shape.size() &&
                 (!keepdims || op_idx == 13)))
                outputShapes[0].clear();
        }

        outputTensors.resize(output_num, nullptr);
        for (size_t idx = 0; idx < output_num; idx++)
        {
            outputTensors[idx] = nullptr;
            auto ret = AcquireAclTensor(scratch->descriptors, outputShapes[idx], out_[idx]->mem_ptr, out_[idx]->size, get_dtype(out_[idx]->dtype()), &outputTensors[idx], use_nchw, out_[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": output tensor creation failed. ERROR:" << ret;
        }
    }

    void ReduceOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        switch (op_idx)
        {
        case 9:
        {
            ret = aclnnReduceSumGetWorkspaceSize(inputTensors[0], dim, keepdims, get_dtype(out_[0]->dtype()), outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnReduceSum, true);
            break;
        }
        case 10:
        {
            ret = aclnnMeanGetWorkspaceSize(inputTensors[0], dim, keepdims, get_dtype(out_[0]->dtype()), outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnMean, true);
            break;
        }
        case 11:
        {
            ret = aclnnAmaxGetWorkspaceSize(inputTensors[0], dim, keepdims, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnAmax, true);
            break;
        }
        case 12:
        {
            ret = aclnnAminGetWorkspaceSize(inputTensors[0], dim, keepdims, outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnAmin, true);
            break;
        }
        case 13:
        {
            const bool reduce_all = attr->axes.size() == in_[0]->shape.size();
            if (input_padded_1d || reduce_all)
            {
                ret = aclnnProdGetWorkspaceSize(
                    inputTensors[0], get_dtype(out_[0]->dtype()),
                    outputTensors[0], &workspaceSize, &executor);
                launch(ret, aclnnProd, true);
            }
            else if (shifted_axes_.size() == 1)
            {
                ret = aclnnProdDimGetWorkspaceSize(
                    inputTensors[0], shifted_axes_[0], keepdims,
                    get_dtype(out_[0]->dtype()), outputTensors[0],
                    &workspaceSize, &executor);
                launch(ret, aclnnProdDim, true);
            }
            else
            {
                std::vector<int64_t> axes = shifted_axes_;
                if (!keepdims)
                    std::sort(axes.rbegin(), axes.rend());

                std::vector<int64_t> current_shape = inputShapes[0];
                aclTensor *current_tensor = inputTensors[0];
                std::vector<aclTensor *> intermediate_tensors;
                std::vector<void *> intermediate_buffers;

                for (size_t index = 0; index < axes.size(); index++)
                {
                    const int64_t axis = axes[index];
                    std::vector<int64_t> next_shape = current_shape;
                    if (keepdims)
                        next_shape[axis] = 1;
                    else
                        next_shape.erase(next_shape.begin() + axis);

                    const bool is_last = index + 1 == axes.size();
                    aclTensor *next_tensor = outputTensors[0];
                    if (!is_last)
                    {
                        uint64_t buffer_size = out_[0]->dsize();
                        for (int64_t extent : next_shape)
                            buffer_size *= extent;

                        void *buffer = nullptr;
                        ret = aclrtMalloc(
                            &buffer, buffer_size, ACL_MEM_MALLOC_HUGE_FIRST);
                        if (ret != ACL_SUCCESS) LOGf << name << ": product intermediate allocation failed. ERROR:" << ret;
                        intermediate_buffers.push_back(buffer);

                        next_tensor = nullptr;
                        ret = CreateAclTensor(
                            next_shape, buffer, buffer_size,
                            get_dtype(out_[0]->dtype()), &next_tensor, use_nchw);
                        if (ret != ACL_SUCCESS) LOGf << name << ": product intermediate tensor creation failed. ERROR:" << ret;
                        intermediate_tensors.push_back(next_tensor);
                    }

                    ret = aclnnProdDimGetWorkspaceSize(
                        current_tensor, axis, keepdims,
                        get_dtype(out_[0]->dtype()), next_tensor,
                        &workspaceSize, &executor);
                    launch(ret, aclnnProdDim, false);

                    current_shape = std::move(next_shape);
                    current_tensor = next_tensor;
                }

                ret = aclrtSynchronizeStream(aclstream);
                if (ret != ACL_SUCCESS) LOGf << name << ": product intermediate synchronization failed. ERROR:" << ret;
                for (aclTensor *tensor : intermediate_tensors)
                    aclDestroyTensor(tensor);
                for (void *buffer : intermediate_buffers)
                    aclrtFree(buffer);
                // The staged path already synchronised unconditionally above,
                // before the intermediates were freed. This keeps the extra
                // diagnostic synchronisation the hand-rolled tail also ran here.
                syncRun();
            }
            break;
        }
        default:
        {
            LOGir << "no such reduce!!";
            exit(-1);
        }
        }
        return;
    }

    namespace
    {
        struct ScopedIntArray
        {
            aclIntArray *ptr = nullptr;
            explicit ScopedIntArray(const vector<int64_t> &v)
            {
                ptr = aclCreateIntArray(v.empty() ? nullptr : v.data(), v.size());
            }
            ~ScopedIntArray() { if (ptr) aclDestroyIntArray(ptr); }
            ScopedIntArray(const ScopedIntArray &) = delete;
            ScopedIntArray &operator=(const ScopedIntArray &) = delete;
        };
    }

    LogSumExpOpRunner::LogSumExpOpRunner() : BaseOpRunner("LogSumExp") {}
    void LogSumExpOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<StatReduceAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "LogSumExpOpRunner missing StatReduceAttr";
        ScopedIntArray dims_arr(attr->dims);
        ret = aclnnLogSumExpGetWorkspaceSize(
            inputTensors[0], dims_arr.ptr, attr->keepdim,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnLogSumExp, true);
    }

    StdOpRunner::StdOpRunner() : BaseOpRunner("Std") {}
    void StdOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<StatReduceAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "StdOpRunner missing StatReduceAttr";
        ScopedIntArray dims_arr(attr->dims);
        ret = aclnnStdGetWorkspaceSize(
            inputTensors[0], dims_arr.ptr, attr->correction, attr->keepdim,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnStd, true);
    }

    VarCorrectionOpRunner::VarCorrectionOpRunner() : BaseOpRunner("VarCorrection") {}
    void VarCorrectionOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<StatReduceAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "VarCorrectionOpRunner missing StatReduceAttr";
        ScopedIntArray dims_arr(attr->dims);
        ret = aclnnVarCorrectionGetWorkspaceSize(
            inputTensors[0], dims_arr.ptr, attr->correction, attr->keepdim,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnVarCorrection, true);
    }
}
