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
#include "conv_op_acl.h"

namespace jittor
{
    namespace {

    void check_conv_attributes(const ConvAttr* attr, size_t rank)
    {
        USER_CHECK(attr && (rank == 4 || rank == 5))
            << "ACL convolution requires a 4-D or 5-D input and convolution attributes";
        const auto spatial_rank = rank - 2;
        USER_CHECK(attr->convStrides.size() == spatial_rank
                   && attr->convPads.size() == spatial_rank
                   && attr->convDilations.size() == spatial_rank
                   && attr->convOutPads.size() == spatial_rank)
            << "ACL convolution spatial attributes must match the input rank";
    }

    } // namespace

    Conv2dOpRunner::Conv2dOpRunner() : BaseOpRunner("Conv2d")
    {
        use_nchw = true;
    }

    void Conv2dOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // for conv
        aclIntArray *strides = nullptr;
        aclIntArray *pads = nullptr;
        aclIntArray *outPads = nullptr;
        aclIntArray *dilations = nullptr;
        auto attr = dynamic_cast<ConvAttr *>(op_attr.get());
        check_conv_attributes(attr, in_[0]->shape.size());
        strides = aclCreateIntArray(attr->convStrides.data(), attr->convStrides.size());
        pads = aclCreateIntArray(attr->convPads.data(), attr->convPads.size());
        outPads = aclCreateIntArray(attr->convOutPads.data(), attr->convOutPads.size());
        dilations = aclCreateIntArray(attr->convDilations.data(), attr->convDilations.size());

        aclTensor *bias = nullptr;

        auto input_num = in_.size();
        if (input_num == 3)
            bias = inputTensors[2];

        acl_check_fp32_cube(cube_math_type, in_[0]->dtype(),
                            in_[0]->shape.size() == 5 ? "Conv3d" : "Conv2d");
        ret = aclnnConvolutionGetWorkspaceSize(inputTensors[0], inputTensors[1], bias, strides, pads, dilations, attr->is_transposed, outPads, attr->group, outputTensors[0], cube_math_type, &workspaceSize, &executor);

        launch(ret, aclnnConvolution, true);

        aclDestroyIntArray(strides);
        aclDestroyIntArray(pads);
        aclDestroyIntArray(outPads);
        aclDestroyIntArray(dilations);
        return;
    }


    Conv2dBackwardOpRunner::Conv2dBackwardOpRunner() : BaseOpRunner("Conv2dBackward")
    {
        use_nchw = true;
    }

    void Conv2dBackwardOpRunner::setupOutputDesc()
    {
        auto output_num = out_.size();
        outputShapes.resize(output_num);
        for (size_t output_idx = 0; output_idx < output_num; output_idx++)
        {
            auto &shape = outputShapes[output_idx];
            const auto &var_shape = out_[output_idx]->shape;
            shape.resize(var_shape.size());
            for (int j = 0; j < var_shape.size(); j++)
                shape[j] = var_shape[j];
        }

        outputTensors.resize(3, nullptr);
        for (int idx = 0; idx < 2; idx++)
        {
            outputTensors[idx] = nullptr;
            auto ret = AcquireAclTensor(scratch->descriptors, outputShapes[idx], out_[idx]->mem_ptr, out_[idx]->size, get_dtype(out_[idx]->dtype()), &outputTensors[idx], use_nchw, out_[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": convolution gradient tensor creation failed. ERROR:" << ret;
        }
        // biasgrad nd format; no-bias joint gradients only request dx and dw.
        outputTensors[2] = nullptr;
        if (output_num == 2)
            return;
        auto ret = AcquireAclTensor(scratch->descriptors, outputShapes[2], out_[2]->mem_ptr, out_[2]->size, get_dtype(out_[2]->dtype()), &outputTensors[2], false);
        if (ret != ACL_SUCCESS) LOGf << name << ": bias gradient tensor creation failed. ERROR:" << ret;
    }

    void Conv2dBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // for conv
        aclIntArray *strides = nullptr;
        aclIntArray *pads = nullptr;
        aclIntArray *outPads = nullptr;
        aclIntArray *dilations = nullptr;
        auto attr = dynamic_cast<ConvAttr *>(op_attr.get());
        check_conv_attributes(attr, in_[1]->shape.size());
        strides = aclCreateIntArray(attr->convStrides.data(), attr->convStrides.size());
        pads = aclCreateIntArray(attr->convPads.data(), attr->convPads.size());
        outPads = aclCreateIntArray(attr->convOutPads.data(), attr->convOutPads.size());
        dilations = aclCreateIntArray(attr->convDilations.data(), attr->convDilations.size());
        // out_[0] is grad_input. A conv backward asked for the weight
        // gradient alone (the common case for a first layer whose input
        // nothing reads, e.g. ViT's patch-embedding conv on the raw image)
        // still ran this merged op in full; is_result_needed() lets it skip
        // the grad_input branch instead of computing and discarding it.
        // grad_weight (out_[1]) is why the op runs at all, so it stays true.
        bool outputMask[3] = {out_[0]->is_result_needed(), true, outputShapes.size() == 3};
        aclBoolArray *outMask = aclCreateBoolArray(outputMask, 3);
        auto &biasShape = outputShapes.size() == 3
            ? outputShapes[2] : inputShapes[2];
        auto biasSizes = aclCreateIntArray(&biasShape[0], 1);
        acl_check_fp32_cube(cube_math_type, in_[0]->dtype(),
                            in_[1]->shape.size() == 5 ? "Conv3dBackward" : "Conv2dBackward");
        ret = aclnnConvolutionBackwardGetWorkspaceSize(inputTensors[0], inputTensors[1], inputTensors[2], biasSizes, strides, pads, dilations, attr->is_transposed, outPads, attr->group, outMask, cube_math_type, outputTensors[0], outputTensors[1], outputTensors[2], &workspaceSize, &executor);

        launch(ret, aclnnConvolutionBackward, true);

        aclDestroyIntArray(strides);
        aclDestroyIntArray(pads);
        aclDestroyIntArray(outPads);
        aclDestroyIntArray(dilations);
        aclDestroyIntArray(biasSizes);
        aclDestroyBoolArray(outMask);
        return;
    }

    ConvTranspose2dBackwardOpRunner::ConvTranspose2dBackwardOpRunner()
        : Conv2dBackwardOpRunner()
    {
        name = "ConvTranspose2dBackward";
    }
}
