#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class AdaptiveAvgPool2dOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        AdaptiveAvgPool2dOpRunner();
    };

    class AdaptiveAvgPool2dBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        AdaptiveAvgPool2dBackwardOpRunner();
    };

    class MaxpoolOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        MaxpoolOpRunner();
    };

    class AvgpoolOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        AvgpoolOpRunner();
    };

    class MaxpoolBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        MaxpoolBackwardOpRunner();
    };

    class AvgpoolBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        AvgpoolBackwardOpRunner();
    };

    class Avgpool3dOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        Avgpool3dOpRunner();
    };

    class Avgpool3dBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        Avgpool3dBackwardOpRunner();
    };

    class Maxpool3dOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        Maxpool3dOpRunner();
    };

    class Maxpool3dBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        Maxpool3dBackwardOpRunner();
    };

    // Pure-vector AscendC fast paths for float32 2x2 stride-2 pad-0 dilation-1
    // max pooling forward and backward. Return true when executed on device,
    // false to fall back to the generic CANN aclnnMaxPool2dWithIndices runners.
    bool try_run_ascendc_max_pool2d_fwd(
        Var *x, Var *y, Var *indices,
        const int64_t kernel_size[2], const int64_t stride[2],
        const int64_t padding[2], const int64_t dilation[2],
        bool ceil_mode);

    bool try_run_ascendc_max_pool2d_bwd(
        Var *dout, Var *x, Var *indices, Var *dx,
        const int64_t kernel_size[2], const int64_t stride[2],
        const int64_t padding[2], const int64_t dilation[2],
        bool ceil_mode);
}
