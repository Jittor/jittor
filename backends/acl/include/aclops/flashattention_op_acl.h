#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class FlashAttentionOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        FlashAttentionOpRunner();
    };

    class FlashAttentionBackwardOpRunner : public BaseOpRunner
    {

    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        FlashAttentionBackwardOpRunner();
    };

    class PromptFlashAttentionOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        PromptFlashAttentionOpRunner();
    };

    class FusedInferAttentionOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        FusedInferAttentionOpRunner();
        void run();
    };

    class LightningIndexerOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        LightningIndexerOpRunner();
        void run();
    };

    class SparseFlashAttentionOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        SparseFlashAttentionOpRunner();
        void run();
    };

    class IncreFlashAttentionOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        IncreFlashAttentionOpRunner();
    };

    class KVCacheMemcpyOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        KVCacheMemcpyOpRunner();
        // This runner issues runtime copies, not a registered aclnn launcher.
        void run();
    };

}
