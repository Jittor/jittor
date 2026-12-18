#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include "core/var.h"
#include "acl_jittor.h"
#include "aclnn/aclnn.h"
#include "clamp_op_acl.h"

namespace jittor
{
    ClampTensorOpRunner::ClampTensorOpRunner() : BaseOpRunner("ClampTensor")
    {
    }

    void ClampTensorOpRunner::executeOp(
        AclOpRegistry::const_iterator &it)
    {
        (void)it;
        ret = aclnnClampTensorGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2],
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnClampTensor, true);
    }

    namespace
    {
        struct ScopedAclScalar
        {
            aclScalar *ptr = nullptr;
            explicit ScopedAclScalar(aclScalar *p = nullptr) : ptr(p) {}
            ~ScopedAclScalar() { if (ptr) aclDestroyScalar(ptr); }
            ScopedAclScalar(const ScopedAclScalar &) = delete;
            ScopedAclScalar &operator=(const ScopedAclScalar &) = delete;
        };

        aclScalar *make_typed_scalar(double val, NanoString dt)
        {
            if (dt == ns_float64) {
                return aclCreateScalar(&val, aclDataType::ACL_DOUBLE);
            }
            if (dt == ns_int64) {
                int64_t iv = static_cast<int64_t>(val);
                return aclCreateScalar(&iv, aclDataType::ACL_INT64);
            }
            if (dt == ns_int32) {
                int32_t iv = static_cast<int32_t>(val);
                return aclCreateScalar(&iv, aclDataType::ACL_INT32);
            }
            if (dt == ns_int16) {
                int16_t iv = static_cast<int16_t>(val);
                return aclCreateScalar(&iv, aclDataType::ACL_INT16);
            }
            if (dt == ns_int8) {
                int8_t iv = static_cast<int8_t>(val);
                return aclCreateScalar(&iv, aclDataType::ACL_INT8);
            }
            if (dt == ns_uint8) {
                uint8_t iv = static_cast<uint8_t>(val);
                return aclCreateScalar(&iv, aclDataType::ACL_UINT8);
            }
            float fv = static_cast<float>(val);
            return aclCreateScalar(&fv, aclDataType::ACL_FLOAT);
        }
    }

    ClampScalarOpRunner::ClampScalarOpRunner() : BaseOpRunner("ClampScalar") {}

    void ClampScalarOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<ClampScalarAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "ClampScalarOpRunner missing ClampScalarAttr";
        NanoString dt = in_[0]->dtype();
        ScopedAclScalar min_s(attr->hasMin ? make_typed_scalar(attr->minVal, dt) : nullptr);
        ScopedAclScalar max_s(attr->hasMax ? make_typed_scalar(attr->maxVal, dt) : nullptr);
        ret = aclnnClampGetWorkspaceSize(
            inputTensors[0], min_s.ptr, max_s.ptr,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnClamp, true);
    }

    HardtanhOpRunner::HardtanhOpRunner() : BaseOpRunner("Hardtanh") {}

    void HardtanhOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<HardtanhAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "HardtanhOpRunner missing HardtanhAttr";
        NanoString dt = in_[0]->dtype();
        ScopedAclScalar min_s(make_typed_scalar(attr->minVal, dt));
        ScopedAclScalar max_s(make_typed_scalar(attr->maxVal, dt));
        ret = aclnnHardtanhGetWorkspaceSize(
            inputTensors[0], min_s.ptr, max_s.ptr,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnHardtanh, true);
    }

    HardtanhBackwardOpRunner::HardtanhBackwardOpRunner() : BaseOpRunner("HardtanhBackward") {}

    void HardtanhBackwardOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        (void)it;
        auto attr = dynamic_cast<HardtanhAttr *>(op_attr.get());
        CHECK(attr != nullptr) << "HardtanhBackwardOpRunner missing HardtanhAttr";
        NanoString dt = in_[1]->dtype();
        ScopedAclScalar min_s(make_typed_scalar(attr->minVal, dt));
        ScopedAclScalar max_s(make_typed_scalar(attr->maxVal, dt));
        ret = aclnnHardtanhBackwardGetWorkspaceSize(
            inputTensors[0], inputTensors[1], min_s.ptr, max_s.ptr,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnHardtanhBackward, true);
    }
}
