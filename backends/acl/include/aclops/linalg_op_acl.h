#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class QrOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        QrOpRunner();
    };

    class SvdOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        SvdOpRunner();
    };
}
