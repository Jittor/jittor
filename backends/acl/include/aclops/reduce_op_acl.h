#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    struct ComplexSumSlices {
        int64_t count = 1;
        int64_t index = 0;
    };

    bool acquire_complex_sum(std::vector<aclTensor *> &pool, Var *x, Var *out,
                             const std::vector<int64_t> &dims, bool keep,
                             std::vector<int64_t> &axes, aclTensor **src, aclTensor **dst,
                             ComplexSumSlices *slices = nullptr);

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
        ComplexSumSlices slices_;
        // backing storage for the (possibly shifted) reduce axes; must outlive
        // the aclIntArray *dim created from it.
        std::vector<int64_t> shifted_axes_;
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

    bool acl_launch_var_std_ascendc(
        const void *x_ptr, void *out_ptr, int64 rows, int64 width,
        double correction, bool take_sqrt, NanoString dtype, aclrtStream stream);

    bool acl_try_var_std_ascendc(
        const void *x_ptr, void *out_ptr, int64 rows, int64 width,
        double correction, bool take_sqrt, NanoString dtype);
}
