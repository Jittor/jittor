#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class TransposeOpRunner : public BaseOpRunner
    {
        bool deferred_desc_ = false;

    protected:
        void setupInputDesc() override;
        void setupOutputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        TransposeOpRunner();
    };

}
