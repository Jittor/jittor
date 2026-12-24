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
        CrossEntropyLossOpRunner();
    };

    class CrossEntropyLossBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        CrossEntropyLossBackwardOpRunner();
    };

    class BinaryCrossEntropyOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        BinaryCrossEntropyOpRunner();
    };

    class BinaryCrossEntropyBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        BinaryCrossEntropyBackwardOpRunner();
    };

    class BinaryCrossEntropyWithLogitsOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        BinaryCrossEntropyWithLogitsOpRunner();
    };

    class BinaryCrossEntropyWithLogitsBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        BinaryCrossEntropyWithLogitsBackwardOpRunner();
    };

    class SmoothL1LossOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        SmoothL1LossOpRunner();
    };

    class SmoothL1LossBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        SmoothL1LossBackwardOpRunner();
    };

    class NLLLossOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        NLLLossOpRunner();
    };

    class NLLLossBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        NLLLossBackwardOpRunner();
    };

    class CrossEntropyNLLOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        CrossEntropyNLLOpRunner();
    };

    class CrossEntropyNLLBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        CrossEntropyNLLBackwardOpRunner();
    };
}
