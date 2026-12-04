#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    struct TernaryOpRunner : public BaseOpRunner
    {
        TernaryOpRunner();

    protected:
        bool allowsFlattenedElementwise() const override { return true; }
        bool collapsesScalarInputs() const override { return acl_910b_broadcast(); }
        void executeOp(AclOpRegistry::const_iterator &it) override;
    };
}
