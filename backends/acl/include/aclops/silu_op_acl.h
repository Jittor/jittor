#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
#define JT_ACL_DECL_ACT_RUNNER(Cls) \
    class Cls : public BaseOpRunner \
    { \
    protected: \
        void executeOp(AclOpRegistry::const_iterator &it) override; \
    public: \
        Cls(); \
    }

    JT_ACL_DECL_ACT_RUNNER(SiLUOpRunner);
    JT_ACL_DECL_ACT_RUNNER(SiLUBackwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(SwishOpRunner);
    JT_ACL_DECL_ACT_RUNNER(SwishBackwardOpRunner);

    class SwiGluOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        int64_t dim = -1;
        SwiGluOpRunner();
    };

    class SwiGluBackwardOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        int64_t dim = -1;
        SwiGluBackwardOpRunner();
    };

    JT_ACL_DECL_ACT_RUNNER(MishOpRunner);
    JT_ACL_DECL_ACT_RUNNER(MishBackwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(LogSigmoidOpRunner);
    JT_ACL_DECL_ACT_RUNNER(LogSigmoidForwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(LogSigmoidBackwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(SoftplusOpRunner);
    JT_ACL_DECL_ACT_RUNNER(SoftplusBackwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(SeluOpRunner);
    JT_ACL_DECL_ACT_RUNNER(SeluBackwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(EluOpRunner);
    JT_ACL_DECL_ACT_RUNNER(EluBackwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(CeluOpRunner);
    JT_ACL_DECL_ACT_RUNNER(HardswishOpRunner);
    JT_ACL_DECL_ACT_RUNNER(HardswishBackwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(HardsigmoidOpRunner);
    JT_ACL_DECL_ACT_RUNNER(HardsigmoidBackwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(PreluOpRunner);
    JT_ACL_DECL_ACT_RUNNER(PreluBackwardOpRunner);
    JT_ACL_DECL_ACT_RUNNER(GluOpRunner);
    JT_ACL_DECL_ACT_RUNNER(GluBackwardOpRunner);

#undef JT_ACL_DECL_ACT_RUNNER
}
