#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class WhereOpRunner : public BaseOpRunner
    {

    protected:
        bool allowsFlattenedElementwise() const override { return true; }
        bool collapsesScalarInputs() const override { return acl_910b_broadcast(); }
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        WhereOpRunner();
    };

    class NonzeroOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        NonzeroOpRunner();
    };
}
