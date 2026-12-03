#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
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
        auto *x = in_[0];
        input_padded_1d = x->shape.size() == 1;
        scratch->prepare(inputShapes, scratch->savedInputs, 1);
        auto &shape = inputShapes[0];
        if (input_padded_1d) shape.push_back(1);
        for (auto extent : x->shape) shape.push_back(extent);
        inputTensors.resize(1, nullptr);
        auto status = AcquireAclTensor(scratch->descriptors, shape, x->mem_ptr,
            x->size, get_dtype(x->dtype()), &inputTensors[0], use_nchw, x);
        if (status != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << status;
    }

    void ReduceOpRunner::setupOutputDesc()
    {
        // Pad the 1-D input to (1, N) and reduce both dimensions. CANN
        // extrema reject the unpadded vector, but accept a scalar result.
        if (input_padded_1d)
        {
            shifted_axes_.push_back(0);
            shifted_axes_.push_back(1);
            keepdims = false;
        }
        else if (op_attr)
        {
            // CodeOp callers can still supply the original attribute object.
            auto *attr = dynamic_cast<ReduceAttr *>(op_attr.get());
            INTERNAL_ASSERT(attr);
            keepdims = attr->keepdims;
            for (auto axis : attr->axes)
            {
                if (axis < 0) axis += int64_t(inputShapes[0].size());
                INTERNAL_ASSERT(axis >= 0 && size_t(axis) < inputShapes[0].size());
                shifted_axes_.push_back(axis);
                reduce_mask |= 1u << axis;
            }
        }
        else
        {
            for (size_t axis = 0; axis < inputShapes[0].size(); ++axis)
                if (reduce_mask & (1u << axis)) shifted_axes_.push_back(axis);
        }
        dim = aclCreateIntArray(shifted_axes_.begin(), shifted_axes_.size());

        // Jittor's broadcast backward may keep only some reduced axes. CANN
        // accepts one keepdims boolean, so describe its canonical result over
        // the same flat output storage; retained singleton axes change no data.
        scratch->prepare(outputShapes, scratch->savedOutputs, 1);
        for (size_t axis = 0; axis < inputShapes[0].size(); ++axis)
        {
            const bool reduced = input_padded_1d || (reduce_mask & (1u << axis));
            if (!reduced)
                outputShapes[0].push_back(inputShapes[0][axis]);
            else if (keepdims)
                outputShapes[0].push_back(1);
        }

        // Full product has no keepdims argument and takes a scalar output.
        if (input_padded_1d || (op_idx == 13 && shifted_axes_.size() == inputShapes[0].size()))
            outputShapes[0].clear();

        auto *out = out_[0];
        outputTensors.resize(1, nullptr);
        auto status = AcquireAclTensor(scratch->descriptors, outputShapes[0], out->mem_ptr,
            out->size, get_dtype(out->dtype()), &outputTensors[0], use_nchw, out);
        if (status != ACL_SUCCESS) LOGf << name << ": output tensor creation failed. ERROR:" << status;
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
            const bool reduce_all = shifted_axes_.size() == inputShapes[0].size();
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
                std::vector<int64_t> axes(shifted_axes_.begin(), shifted_axes_.end());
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
                        ret = AcquireAclTensor(scratch->descriptors,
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
                    RecycleAclTensor(scratch->descriptors, tensor);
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
}
