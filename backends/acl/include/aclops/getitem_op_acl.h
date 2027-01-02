#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    // Ownership of each descriptor passes to the list only on success.
    inline AclTensorListPtr take_index_list(std::vector<aclTensor*>& tensors, size_t first)
    {
        USER_CHECK(first < tensors.size()) << "ACL indexing requires at least one index";
        return take_tensor_list(
            aclCreateTensorList(tensors.data() + first, tensors.size() - first), tensors, first);
    }

    class MaskedSelectOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        MaskedSelectOpRunner();
    };

    class IndexOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        IndexOpRunner();
    };

    class GatherV2OpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        GatherV2OpRunner();
    };

    class ConstantPadNdOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        std::vector<int64_t> pads;
        double value = 0.0;
        ConstantPadNdOpRunner();
    };

    class SliceV2OpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        SliceV2OpRunner();
    };

    class IndexPutImplAccumulateOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        bool accumulate = true;
        IndexPutImplAccumulateOpRunner();
    };

    class StridedSliceAssignV2OpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        StridedSliceAssignV2OpRunner();
    };

    class SpatialPadOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        SpatialPadOpRunner();
    };

    class SpatialPadBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        SpatialPadBackwardOpRunner();
    };

}
