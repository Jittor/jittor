#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    struct ReduceOpRunner : public BaseOpRunner
    {
        int op_idx; // Specific to reduce operations

        uint32_t reduce_mask = 0;
        bool keepdims = false;

        ReduceOpRunner();
        ~ReduceOpRunner() override;

    protected:
        aclIntArray *dim = nullptr;
        // On Ascend/ACL, aclnnAmax/Amin (and other reduce kernels) reject 1-D
        // inputs and return ERROR 161002, silently producing wrong results.
        // Pad a vector to (1, N) and reduce both axes.
        bool input_padded_1d = false;
        // backing storage for the (possibly shifted) reduce axes; must outlive
        // the aclIntArray *dim created from it.
        SmallVector<int64_t, 16> shifted_axes_;

        void setupInputDesc() override;
        void setupOutputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;
    };
}
