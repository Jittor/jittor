#pragma once
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <queue>
#include <set>
#include <dlfcn.h>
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
#include "softmax_op_acl.h"

namespace jittor
{
    SoftmaxOpRunner::SoftmaxOpRunner() : BaseOpRunner("Softmax")
    {
    }

    void SoftmaxOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<SoftmaxAttr *>(op_attr.get());
        ret = aclnnSoftmaxGetWorkspaceSize(inputTensors[0], aclDataType(attr->dim), outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnSoftmax, true);

        return;
    }

    SoftmaxBackwardOpRunner::SoftmaxBackwardOpRunner() : BaseOpRunner("SoftmaxBackward")
    {
    }

    void SoftmaxBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<SoftmaxAttr *>(op_attr.get());
        ret = aclnnSoftmaxBackwardGetWorkspaceSize(inputTensors[0], inputTensors[1], attr->dim, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnSoftmaxBackward, true);

        return;
    }

    LogSoftmaxOpRunner::LogSoftmaxOpRunner() : BaseOpRunner("LogSoftmax")
    {
    }

    void LogSoftmaxOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<SoftmaxAttr *>(op_attr.get());
        ret = aclnnLogSoftmaxGetWorkspaceSize(
            inputTensors[0], attr->dim, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnLogSoftmax, true);
        return;
    }

    LogSoftmaxBackwardOpRunner::LogSoftmaxBackwardOpRunner()
        : BaseOpRunner("LogSoftmaxBackward")
    {
    }

    void LogSoftmaxBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<SoftmaxAttr *>(op_attr.get());
        ret = aclnnLogSoftmaxBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], attr->dim, outputTensors[0],
            &workspaceSize, &executor);

        launch(ret, aclnnLogSoftmaxBackward, true);
        return;
    }


    namespace
    {
        using ScaledMaskedSoftmaxWsFn = aclnnStatus (*)(
            const aclTensor *, const aclTensor *, double, bool,
            aclTensor *, uint64_t *, aclOpExecutor **);
        using ScaledMaskedSoftmaxExecFn = aclnnStatus (*)(
            void *, uint64_t, aclOpExecutor *, aclrtStream);

        struct ScaledMaskedSoftmaxApi
        {
            ScaledMaskedSoftmaxWsFn ws = nullptr;
            ScaledMaskedSoftmaxExecFn exec = nullptr;
        };

        const ScaledMaskedSoftmaxApi &scaled_masked_softmax_api()
        {
            static const ScaledMaskedSoftmaxApi api = []() {
                ScaledMaskedSoftmaxApi a;
                a.ws = reinterpret_cast<ScaledMaskedSoftmaxWsFn>(
                    dlsym(RTLD_DEFAULT, "aclnnScaledMaskedSoftmaxGetWorkspaceSize"));
                a.exec = reinterpret_cast<ScaledMaskedSoftmaxExecFn>(
                    dlsym(RTLD_DEFAULT, "aclnnScaledMaskedSoftmax"));
                return a;
            }();
            return api;
        }
    } // namespace

    ScaledMaskedSoftmaxOpRunner::ScaledMaskedSoftmaxOpRunner() : BaseOpRunner("Softmax")
    {
    }

    void ScaledMaskedSoftmaxOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        ASSERT((inputTensors.size() == 1 || inputTensors.size() == 2) && outputTensors.size() == 1)
            << "ScaledMaskedSoftmaxOpRunner expects 1 or 2 inputs and 1 output";
        aclTensor *mask_t = inputTensors.size() == 2 ? inputTensors[1] : nullptr;
        const auto &api = scaled_masked_softmax_api();
        if (api.ws && api.exec)
        {
            ret = api.ws(
                inputTensors[0], mask_t, scale, fixed_triu_mask,
                outputTensors[0], &workspaceSize, &executor);
            if (ret == ACL_SUCCESS)
            {
                launch(ret, api.exec, true);
                return;
            }
        }
        // Fallback path when aclnnScaledMaskedSoftmax is unavailable or declines shape.
        LOGf << "ScaledMaskedSoftmaxOpRunner: aclnnScaledMaskedSoftmax failed with status " << ret;
    }

}
