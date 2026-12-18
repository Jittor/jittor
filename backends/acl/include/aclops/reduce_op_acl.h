#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    struct ReduceOpRunner : public BaseOpRunner
    {
        int op_idx; // Specific to reduce operations

        ReduceOpRunner();
        ~ReduceOpRunner() override;

    protected:
        ReduceAttr *attr;
        aclIntArray *dim = nullptr;
        bool keepdims;
        // On Ascend/ACL, aclnnAmax/Amin (and other reduce kernels) reject 1-D
        // inputs and return ERROR 161002, silently producing wrong results.
        // We pad a 1-D input to 2-D (1, N) in setupInputDesc and shift the
        // reduce axes accordingly in setupOutputDesc.
        bool input_padded_1d = false;
        // backing storage for the (possibly shifted) reduce axes; must outlive
        // the aclIntArray *dim created from it.
        std::vector<int64_t> shifted_axes_;
        bool deferred_desc_ = false;

        void setupInputDescImpl();
        void setupOutputDescImpl();
        void setupInputDesc() override;
        void setupOutputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;
    };

    class LogSumExpOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        LogSumExpOpRunner();
    };

    class StdOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        StdOpRunner();
    };

    class VarCorrectionOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        VarCorrectionOpRunner();
    };
}
