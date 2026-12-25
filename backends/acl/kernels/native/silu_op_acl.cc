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
#include <aclnnop/aclnn_swish.h>
#include <aclnnop/aclnn_swish_backward.h>
#include <aclnnop/aclnn_swi_glu.h>
#include <aclnnop/aclnn_swi_glu_grad.h>
#include "silu_op_acl.h"

namespace jittor
{
    SiLUOpRunner::SiLUOpRunner() : BaseOpRunner("SiLU")
    {
    }

    void SiLUOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        ret = aclnnSiluGetWorkspaceSize(inputTensors[0], outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnSilu, true);

        return;
    }

    SiLUBackwardOpRunner::SiLUBackwardOpRunner() : BaseOpRunner("SiLUBackward")
    {
    }

    void SiLUBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        ret = aclnnSiluBackwardGetWorkspaceSize(inputTensors[0], inputTensors[1], outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnSiluBackward, true);

        return;
    }

    SwishOpRunner::SwishOpRunner() : BaseOpRunner("Swish")
    {
    }

    void SwishOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        ret = aclnnSwishGetWorkspaceSize(
            inputTensors[0], nullptr, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnSwish, true);

        return;
    }

    SwishBackwardOpRunner::SwishBackwardOpRunner() : BaseOpRunner("SwishBackward")
    {
    }

    void SwishBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        ret = aclnnSwishBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], nullptr, outputTensors[0],
            &workspaceSize, &executor);

        launch(ret, aclnnSwishBackward, true);

        return;
    }

    SwiGluOpRunner::SwiGluOpRunner() : BaseOpRunner("SwiGlu")
    {
    }

    void SwiGluOpRunner::executeOp(
        AclOpRegistry::const_iterator &it)
    {
        ret = aclnnSwiGluGetWorkspaceSize(
            inputTensors[0], dim, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnSwiGlu, true);

        return;
    }

    SwiGluBackwardOpRunner::SwiGluBackwardOpRunner() : BaseOpRunner("SwiGluBackward")
    {
    }

    void SwiGluBackwardOpRunner::executeOp(
        AclOpRegistry::const_iterator &it)
    {
        ret = aclnnSwiGluGradGetWorkspaceSize(
            inputTensors[0], inputTensors[1], dim, outputTensors[0],
            &workspaceSize, &executor);

        launch(ret, aclnnSwiGluGrad, true);

        return;
    }

    namespace
    {
        struct ScopedActScalar
        {
            aclScalar *ptr = nullptr;
            explicit ScopedActScalar(double v)
            {
                float fv = static_cast<float>(v);
                ptr = aclCreateScalar(&fv, aclDataType::ACL_FLOAT);
            }
            ~ScopedActScalar() { if (ptr) aclDestroyScalar(ptr); }
            ScopedActScalar(const ScopedActScalar &) = delete;
            ScopedActScalar &operator=(const ScopedActScalar &) = delete;
        };
    }

#define JT_ACL_DEF_ACT_1I1O(Cls, Name, WsFn, LaunchFn) \
    Cls::Cls() : BaseOpRunner(Name) {} \
    void Cls::executeOp(AclOpRegistry::const_iterator &it) { \
        (void)it; \
        ret = WsFn(inputTensors[0], outputTensors[0], &workspaceSize, &executor); \
        launch(ret, LaunchFn, true); \
    }

#define JT_ACL_DEF_ACT_2I1O(Cls, Name, WsFn, LaunchFn) \
    Cls::Cls() : BaseOpRunner(Name) {} \
    void Cls::executeOp(AclOpRegistry::const_iterator &it) { \
        (void)it; \
        ret = WsFn(inputTensors[0], inputTensors[1], outputTensors[0], &workspaceSize, &executor); \
        launch(ret, LaunchFn, true); \
    }

    JT_ACL_DEF_ACT_1I1O(MishOpRunner, "Mish", aclnnMishGetWorkspaceSize, aclnnMish)
    JT_ACL_DEF_ACT_2I1O(MishBackwardOpRunner, "MishBackward", aclnnMishBackwardGetWorkspaceSize, aclnnMishBackward)
    JT_ACL_DEF_ACT_1I1O(LogSigmoidOpRunner, "LogSigmoid", aclnnLogSigmoidGetWorkspaceSize, aclnnLogSigmoid)

    LogSigmoidForwardOpRunner::LogSigmoidForwardOpRunner() : BaseOpRunner("LogSigmoidForward") {}
    void LogSigmoidForwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        ret = aclnnLogSigmoidForwardGetWorkspaceSize(
            inputTensors[0], outputTensors[0], outputTensors[1], &workspaceSize, &executor);
        launch(ret, aclnnLogSigmoidForward, true);
    }

    LogSigmoidBackwardOpRunner::LogSigmoidBackwardOpRunner() : BaseOpRunner("LogSigmoidBackward") {}
    void LogSigmoidBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        ret = aclnnLogSigmoidBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnLogSigmoidBackward, true);
    }

    SoftplusOpRunner::SoftplusOpRunner() : BaseOpRunner("Softplus") {}
    void SoftplusOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<SoftplusAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "SoftplusOpRunner missing SoftplusAttr";
        ScopedActScalar beta_s(attr->beta);
        ScopedActScalar thresh_s(attr->threshold);
        ret = aclnnSoftplusGetWorkspaceSize(
            inputTensors[0], beta_s.ptr, thresh_s.ptr, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnSoftplus, true);
    }

    SoftplusBackwardOpRunner::SoftplusBackwardOpRunner() : BaseOpRunner("SoftplusBackward") {}
    void SoftplusBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<SoftplusAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "SoftplusBackwardOpRunner missing SoftplusAttr";
        ScopedActScalar beta_s(attr->beta);
        ScopedActScalar thresh_s(attr->threshold);
        ret = aclnnSoftplusBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], beta_s.ptr, thresh_s.ptr,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnSoftplusBackward, true);
    }

    JT_ACL_DEF_ACT_1I1O(SeluOpRunner, "Selu", aclnnSeluGetWorkspaceSize, aclnnSelu)
    JT_ACL_DEF_ACT_2I1O(SeluBackwardOpRunner, "SeluBackward", aclnnSeluBackwardGetWorkspaceSize, aclnnSeluBackward)

    EluOpRunner::EluOpRunner() : BaseOpRunner("Elu") {}
    void EluOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<EluAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "EluOpRunner missing EluAttr";
        ScopedActScalar alpha_s(attr->alpha);
        ScopedActScalar scale_s(attr->scale);
        ScopedActScalar in_scale_s(attr->inputScale);
        ret = aclnnEluGetWorkspaceSize(
            inputTensors[0], alpha_s.ptr, scale_s.ptr, in_scale_s.ptr,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnElu, true);
    }

    EluBackwardOpRunner::EluBackwardOpRunner() : BaseOpRunner("EluBackward") {}
    void EluBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<EluAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "EluBackwardOpRunner missing EluAttr";
        ScopedActScalar alpha_s(attr->alpha);
        ScopedActScalar scale_s(attr->scale);
        ScopedActScalar in_scale_s(attr->inputScale);
        ret = aclnnEluBackwardGetWorkspaceSize(
            inputTensors[0], alpha_s.ptr, scale_s.ptr, in_scale_s.ptr,
            attr->isResult, inputTensors[1], outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnEluBackward, true);
    }

    CeluOpRunner::CeluOpRunner() : BaseOpRunner("Celu") {}
    void CeluOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<CeluAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "CeluOpRunner missing CeluAttr";
        ScopedActScalar alpha_s(attr->alpha);
        ret = aclnnCeluGetWorkspaceSize(
            inputTensors[0], alpha_s.ptr, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnCelu, true);
    }

    JT_ACL_DEF_ACT_1I1O(HardswishOpRunner, "Hardswish", aclnnHardswishGetWorkspaceSize, aclnnHardswish)
    JT_ACL_DEF_ACT_2I1O(HardswishBackwardOpRunner, "HardswishBackward", aclnnHardswishBackwardGetWorkspaceSize, aclnnHardswishBackward)
    JT_ACL_DEF_ACT_1I1O(HardsigmoidOpRunner, "Hardsigmoid", aclnnHardsigmoidGetWorkspaceSize, aclnnHardsigmoid)
    JT_ACL_DEF_ACT_2I1O(HardsigmoidBackwardOpRunner, "HardsigmoidBackward", aclnnHardsigmoidBackwardGetWorkspaceSize, aclnnHardsigmoidBackward)
    JT_ACL_DEF_ACT_2I1O(PreluOpRunner, "Prelu", aclnnPreluGetWorkspaceSize, aclnnPrelu)

    PreluBackwardOpRunner::PreluBackwardOpRunner() : BaseOpRunner("PreluBackward") {}
    void PreluBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        ret = aclnnPreluBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2],
            outputTensors[0], outputTensors[1], &workspaceSize, &executor);
        launch(ret, aclnnPreluBackward, true);
    }

    GluOpRunner::GluOpRunner() : BaseOpRunner("Glu") {}
    void GluOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<GluAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "GluOpRunner missing GluAttr";
        ret = aclnnGluGetWorkspaceSize(
            inputTensors[0], attr->dim, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnGlu, true);
    }

    GluBackwardOpRunner::GluBackwardOpRunner() : BaseOpRunner("GluBackward") {}
    void GluBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<GluAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "GluBackwardOpRunner missing GluAttr";
        ret = aclnnGluBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], attr->dim, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnGluBackward, true);
    }

#undef JT_ACL_DEF_ACT_1I1O
#undef JT_ACL_DEF_ACT_2I1O
}
