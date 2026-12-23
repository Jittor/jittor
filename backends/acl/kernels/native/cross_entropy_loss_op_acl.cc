#pragma once
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <cstring>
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
#include <aclnnop/aclnn_cross_entropy_loss.h>
#include <aclnnop/aclnn_cross_entropy_loss_grad.h>
#include <aclnnop/aclnn_fill_scalar.h>
#include <aclnnop/aclnn_logsoftmax.h>
#include <aclnnop/aclnn_logsoftmax_backward.h>
#include "cross_entropy_loss_op_acl.h"

namespace jittor
{
    // Per-sample (reduction="none") cross entropy in one launch.
    //
    // Jittor's portable definition builds the one-hot target, subtracts the
    // row max, exponentiates, reduces twice and multiplies -- around nineteen
    // elementwise nodes, eight of which walk the whole [N, C] logit tensor,
    // and the ACL fused path issues one aclnn launch per node. CANN computes
    // the same function in a single kernel and hands back the log-probabilities
    // the gradient needs.
    //
    // The reduction and the per-sample weighting stay in Python: jittor gives
    // an out-of-range or ignored label weight zero, whereas this kernel
    // gathers with the raw label and reads out of bounds for anything outside
    // [0, C) -- a probed AI Core fault ("The address for VEC to access UB is
    // out of bounds"), including for a label that equals ignoreIndex.
    CrossEntropyLossOpRunner::CrossEntropyLossOpRunner() : BaseOpRunner("CrossEntropyLoss")
    {
    }

    void CrossEntropyLossOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // The parameter is a non-const char*, hence the local buffer.
        static char reduction[] = "none";
        // zlossOut and lseForZlossOut are rejected as null even with
        // returnZloss=false, so the caller allocates both.
        ret = aclnnCrossEntropyLossGetWorkspaceSize(
            inputTensors[0], inputTensors[1], nullptr, reduction,
            /*ignoreIndex=*/-100, /*labelSmoothing=*/0.0,
            /*lseSquareScaleForZloss=*/0.0, /*returnZloss=*/false,
            outputTensors[0], outputTensors[1], outputTensors[2], outputTensors[3],
            &workspaceSize, &executor);
        launch(ret, aclnnCrossEntropyLoss, true);
        return;
    }

    CrossEntropyLossBackwardOpRunner::CrossEntropyLossBackwardOpRunner()
        : BaseOpRunner("CrossEntropyLossGrad")
    {
    }

    void CrossEntropyLossBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        static char reduction[] = "none";
        ret = aclnnCrossEntropyLossGradGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], nullptr, nullptr, nullptr,
            reduction, /*ignoreIndex=*/-100, /*labelSmoothing=*/0.0,
            /*lseSquareScaleForZloss=*/0.0,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnCrossEntropyLossGrad, true);
        return;
    }

    BinaryCrossEntropyOpRunner::BinaryCrossEntropyOpRunner() : BaseOpRunner("BinaryCrossEntropy") {}
    void BinaryCrossEntropyOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "BinaryCrossEntropyOpRunner missing LossReductionAttr";
        aclTensor *weight = attr->hasWeight ? inputTensors[2] : nullptr;
        ret = aclnnBinaryCrossEntropyGetWorkspaceSize(
            inputTensors[0], inputTensors[1], weight, attr->reduction,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnBinaryCrossEntropy, true);
    }

    BinaryCrossEntropyBackwardOpRunner::BinaryCrossEntropyBackwardOpRunner() : BaseOpRunner("BinaryCrossEntropyBackward") {}
    void BinaryCrossEntropyBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "BinaryCrossEntropyBackwardOpRunner missing LossReductionAttr";
        aclTensor *weight = attr->hasWeight ? inputTensors[3] : nullptr;
        ret = aclnnBinaryCrossEntropyBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], weight, attr->reduction,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnBinaryCrossEntropyBackward, true);
    }

    BinaryCrossEntropyWithLogitsOpRunner::BinaryCrossEntropyWithLogitsOpRunner() : BaseOpRunner("BinaryCrossEntropyWithLogits") {}
    void BinaryCrossEntropyWithLogitsOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "BinaryCrossEntropyWithLogitsOpRunner missing LossReductionAttr";
        size_t idx = 2;
        aclTensor *weight = attr->hasWeight ? inputTensors[idx++] : nullptr;
        aclTensor *pos_weight = attr->hasPosWeight ? inputTensors[idx++] : nullptr;
        ret = aclnnBinaryCrossEntropyWithLogitsGetWorkspaceSize(
            inputTensors[0], inputTensors[1], weight, pos_weight, attr->reduction,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnBinaryCrossEntropyWithLogits, true);
    }

    BinaryCrossEntropyWithLogitsBackwardOpRunner::BinaryCrossEntropyWithLogitsBackwardOpRunner() : BaseOpRunner("BinaryCrossEntropyWithLogitsBackward") {}
    void BinaryCrossEntropyWithLogitsBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "BinaryCrossEntropyWithLogitsBackwardOpRunner missing LossReductionAttr";
        size_t idx = 3;
        aclTensor *weight = attr->hasWeight ? inputTensors[idx++] : nullptr;
        aclTensor *pos_weight = attr->hasPosWeight ? inputTensors[idx++] : nullptr;
        ret = aclnnBinaryCrossEntropyWithLogitsBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], weight, pos_weight, attr->reduction,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnBinaryCrossEntropyWithLogitsBackward, true);
    }

    SmoothL1LossOpRunner::SmoothL1LossOpRunner() : BaseOpRunner("SmoothL1Loss") {}
    void SmoothL1LossOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "SmoothL1LossOpRunner missing LossReductionAttr";
        ret = aclnnSmoothL1LossGetWorkspaceSize(
            inputTensors[0], inputTensors[1], attr->reduction, static_cast<float>(attr->beta),
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnSmoothL1Loss, true);
    }

    SmoothL1LossBackwardOpRunner::SmoothL1LossBackwardOpRunner() : BaseOpRunner("SmoothL1LossBackward") {}
    void SmoothL1LossBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "SmoothL1LossBackwardOpRunner missing LossReductionAttr";
        ret = aclnnSmoothL1LossBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], attr->reduction, static_cast<float>(attr->beta),
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnSmoothL1LossBackward, true);
    }

    namespace {
        static void fill_ones_scratch(
            BaseOpRunner& runner, aclTensor* dst, uint64_t& ws, aclOpExecutor*& exec) {
            float one_f = 1.0f;
            aclScalar* one = aclCreateScalar(&one_f, ACL_FLOAT);
            CHECK(one != nullptr) << "failed to create unit scalar for NLLLoss";
            ws = 0;
            exec = nullptr;
            auto r = aclnnInplaceFillScalarGetWorkspaceSize(dst, one, &ws, &exec);
            runner.launch(r, aclnnInplaceFillScalar, false);
            aclDestroyScalar(one);
        }
    }

    NLLLossOpRunner::NLLLossOpRunner() : BaseOpRunner("NLLLoss") {}
    void NLLLossOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "NLLLossOpRunner missing LossReductionAttr";
        aclTensor *weight = nullptr;
        if (attr->hasWeight) {
            weight = inputTensors[2];
        } else {
            CHECK(outputTensors.size() >= 3) << "NLLLossOpRunner needs ones scratch output";
            fill_ones_scratch(*this, outputTensors[2], workspaceSize, executor);
            weight = outputTensors[2];
        }
        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnNLLLossGetWorkspaceSize(
            inputTensors[0], inputTensors[1], weight, attr->reduction, attr->ignoreIndex,
            outputTensors[0], outputTensors[1], &workspaceSize, &executor);
        launch(ret, aclnnNLLLoss, true);
    }

    NLLLossBackwardOpRunner::NLLLossBackwardOpRunner() : BaseOpRunner("NLLLossBackward") {}
    void NLLLossBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "NLLLossBackwardOpRunner missing LossReductionAttr";
        aclTensor *weight = nullptr;
        if (attr->hasWeight) {
            weight = inputTensors[4];
        } else {
            CHECK(outputTensors.size() >= 2) << "NLLLossBackwardOpRunner needs ones scratch output";
            fill_ones_scratch(*this, outputTensors[1], workspaceSize, executor);
            weight = outputTensors[1];
        }
        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnNLLLossBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], weight,
            attr->reduction, attr->ignoreIndex, inputTensors[3],
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnNLLLossBackward, true);
    }

    CrossEntropyNLLOpRunner::CrossEntropyNLLOpRunner() : BaseOpRunner("CrossEntropyNLL") {}
    void CrossEntropyNLLOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "CrossEntropyNLLOpRunner missing LossReductionAttr";
        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnLogSoftmaxGetWorkspaceSize(
            inputTensors[0], 1, outputTensors[1], &workspaceSize, &executor);
        launch(ret, aclnnLogSoftmax, false);

        aclTensor *weight = nullptr;
        if (attr->hasWeight) {
            weight = inputTensors[2];
        } else {
            CHECK(outputTensors.size() >= 4) << "CrossEntropyNLLOpRunner needs ones scratch output";
            fill_ones_scratch(*this, outputTensors[3], workspaceSize, executor);
            weight = outputTensors[3];
        }
        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnNLLLossGetWorkspaceSize(
            outputTensors[1], inputTensors[1], weight, attr->reduction, attr->ignoreIndex,
            outputTensors[0], outputTensors[2], &workspaceSize, &executor);
        launch(ret, aclnnNLLLoss, true);
    }

    CrossEntropyNLLBackwardOpRunner::CrossEntropyNLLBackwardOpRunner()
        : BaseOpRunner("CrossEntropyNLLBackward") {}
    void CrossEntropyNLLBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<LossReductionAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "CrossEntropyNLLBackwardOpRunner missing LossReductionAttr";
        aclTensor *weight = nullptr;
        if (attr->hasWeight) {
            weight = inputTensors[4];
        } else {
            CHECK(outputTensors.size() >= 3) << "CrossEntropyNLLBackwardOpRunner needs ones scratch output";
            fill_ones_scratch(*this, outputTensors[2], workspaceSize, executor);
            weight = outputTensors[2];
        }
        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnNLLLossBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], weight,
            attr->reduction, attr->ignoreIndex, inputTensors[3],
            outputTensors[1], &workspaceSize, &executor);
        launch(ret, aclnnNLLLossBackward, false);

        workspaceSize = 0;
        executor = nullptr;
        ret = aclnnLogSoftmaxBackwardGetWorkspaceSize(
            outputTensors[1], inputTensors[1], 1, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnLogSoftmaxBackward, true);
    }
}
