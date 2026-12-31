#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class MaskedSelectOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        MaskedSelectOpRunner();
    };

    class IndexOpRunner : public BaseOpRunner
    {
        AclIndexList indices;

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
        AclIndexList indices;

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
