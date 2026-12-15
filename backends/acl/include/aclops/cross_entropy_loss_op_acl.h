#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class CrossEntropyLossOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        // Label value to mask out alongside out-of-range labels (< 0 or >= C).
        // -1 means no in-range label is ignored.
        int64_t ignore_index = -1;
        CrossEntropyLossOpRunner();
    };

    class CrossEntropyLossBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        CrossEntropyLossBackwardOpRunner();
    };
}
