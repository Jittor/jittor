#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class SoftmaxOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        SoftmaxOpRunner();
    };

    class SoftmaxBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        SoftmaxBackwardOpRunner();
    };

    class LogSoftmaxOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        LogSoftmaxOpRunner();
    };

    class LogSoftmaxBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        LogSoftmaxBackwardOpRunner();
    };


    // Native CANN aclnnScaledMaskedSoftmax: y = softmax(mask ? -inf : x * scale, dim=-1).
    class ScaledMaskedSoftmaxOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        double scale = 1.0;
        bool fixed_triu_mask = false;
        ScaledMaskedSoftmaxOpRunner();
    };

}
