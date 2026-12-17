#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class ClampTensorOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        ClampTensorOpRunner();
    };

    class ClampScalarOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        ClampScalarOpRunner();
    };

    class HardtanhOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        HardtanhOpRunner();
    };

    class HardtanhBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        HardtanhBackwardOpRunner();
    };
}
