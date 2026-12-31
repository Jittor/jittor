#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class BatchNormOpRunner : public BaseOpRunner
    {

    protected:
        void setupInputDesc() override;
        void setupOutputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        bool inference_only = false;
        BatchNormOpRunner();
    };

    class BatchNormBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void setupInputDesc() override;
        void setupOutputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        BatchNormBackwardOpRunner();
    };

    class LayerNormOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        LayerNormOpRunner();
    };

    class LayerNormBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        LayerNormBackwardOpRunner();
    };

    class GroupNormOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        GroupNormOpRunner();
    };

    class GroupNormBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        GroupNormBackwardOpRunner();
    };

    class RmsNormOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        RmsNormOpRunner();
    };

    class RmsNormGradOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        RmsNormGradOpRunner();
    };

    // Native CANN aclnnGemmaRmsNorm: y = rms_norm(x) * (1 + gamma),
    // with optional 3-input fused residual add (x, residual, gamma) -> (y, x+res, rstd).
    class GemmaRmsNormOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        double eps = 1e-6;
        GemmaRmsNormOpRunner();
    };


    // Native CANN aclnnAddLayerNorm: (x1, x2, gamma, beta) -> (y, x_out, mean, rstd).
    class AddLayerNormOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        double eps = 1e-5;
        bool additional_output = true;
        AddLayerNormOpRunner();
    };

    // Native CANN aclnnAddLayerNormGrad: (dy, x1, x2, rstd, mean, gamma [, dsum]) -> (dx, dgamma, dbeta).
    class AddLayerNormGradOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        double eps = 1e-5;
        AddLayerNormGradOpRunner();
    };

}
