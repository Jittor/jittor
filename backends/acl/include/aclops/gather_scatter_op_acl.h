#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    // Append component lanes to complex payloads or a stride-zero pair to indices.
    bool acquire_index_lanes(std::vector<aclTensor*>& pool, Var* v, aclTensor** tensor,
                             bool write = false);

    class GatherOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        GatherOpRunner();
    };

    class IndexCopyOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        IndexCopyOpRunner();
    };

    class ScatterOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        ScatterOpRunner();
    };

    class IndexSelectOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        IndexSelectOpRunner();
    };

    class IndexSelectBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        IndexSelectBackwardOpRunner();
    };
}
