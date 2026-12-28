#pragma once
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
#include "triu_op_acl.h"
#include "aclops/scan_op_acl.h"

namespace jittor
{
    TriuOpRunner::TriuOpRunner() : BaseOpRunner("Triu")
    {
    }

    void TriuOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<TriuAttr *>(op_attr.get());
        ret = aclnnTriuGetWorkspaceSize(inputTensors[0], attr->diagonal, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnTriu, true);

        return;
    }

    TrilOpRunner::TrilOpRunner() : BaseOpRunner("Tril") {}

    void TrilOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<TriuAttr *>(op_attr.get());
        ret = aclnnTrilGetWorkspaceSize(inputTensors[0], attr->diagonal, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnTril, true);
    }

    DiagOpRunner::DiagOpRunner() : BaseOpRunner("Diag") {}

    void DiagOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<TriuAttr *>(op_attr.get());
        ret = aclnnDiagGetWorkspaceSize(inputTensors[0], attr->diagonal, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnDiag, true);
    }

    CumminOpRunner::CumminOpRunner() : BaseOpRunner("Cummin") {}

    void CumminOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<GatherAttr *>(op_attr.get());
        if (in_.size() == 1 && out_.size() == 2
                && acl_ascendc_cumminmax_run(in_[0], static_cast<int>(attr->dim), true, out_[0], out_[1])) {
            return;
        }
        ret = aclnnCumminGetWorkspaceSize(
            inputTensors[0], attr->dim, outputTensors[0], outputTensors[1],
            &workspaceSize, &executor);
        launch(ret, aclnnCummin, true);
    }

    CummaxOpRunner::CummaxOpRunner() : BaseOpRunner("Cummax") {}

    void CummaxOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<GatherAttr *>(op_attr.get());
        if (in_.size() == 1 && out_.size() == 2
                && acl_ascendc_cumminmax_run(in_[0], static_cast<int>(attr->dim), false, out_[0], out_[1])) {
            return;
        }
        ret = aclnnCummaxGetWorkspaceSize(
            inputTensors[0], attr->dim, outputTensors[0], outputTensors[1],
            &workspaceSize, &executor);
        launch(ret, aclnnCummax, true);
    }

    HistcOpRunner::HistcOpRunner() : BaseOpRunner("Histc") {}

    void HistcOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto attr = dynamic_cast<HistcAttr *>(op_attr.get());
        USER_CHECK(attr != nullptr) << "Histc requires HistcAttr";
        float min_f = static_cast<float>(attr->minVal);
        float max_f = static_cast<float>(attr->maxVal);
        aclScalar *min_s = aclCreateScalar(&min_f, ACL_FLOAT);
        aclScalar *max_s = aclCreateScalar(&max_f, ACL_FLOAT);
        ret = aclnnHistcGetWorkspaceSize(
            inputTensors[0], attr->bins, min_s, max_s, outputTensors[0],
            &workspaceSize, &executor);
        launch(ret, aclnnHistc, true);
        if (min_s) aclDestroyScalar(min_s);
        if (max_s) aclDestroyScalar(max_s);
    }

    Atan2OpRunner::Atan2OpRunner() : BaseOpRunner("Atan2") {}

    void Atan2OpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        ret = aclnnAtan2GetWorkspaceSize(
            inputTensors[0], inputTensors[1], outputTensors[0],
            &workspaceSize, &executor);
        launch(ret, aclnnAtan2, true);
    }

    LogAddExpOpRunner::LogAddExpOpRunner() : BaseOpRunner("LogAddExp") {}

    void LogAddExpOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        ret = aclnnLogAddExpGetWorkspaceSize(
            inputTensors[0], inputTensors[1], outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnLogAddExp, true);
    }

}
