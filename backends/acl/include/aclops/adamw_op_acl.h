#pragma once

#include "base_op.h"
#include "utils.h"
#include <vector>

namespace jittor
{
    class AdamWListOpRunner : public BaseOpRunner
    {
    protected:
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        AdamWListOpRunner();
    };

    EXTERN_LIB bool acl_fast_fused_adamw(
        void* const* p_ptrs,
        void* const* m_ptrs,
        void* const* v_ptrs,
        const void* const* g_ptrs,
        const int64_t* numels,
        int count,
        int dtype_id,
        float step_f32,
        double lr,
        double beta1,
        double beta2,
        double weight_decay,
        double eps,
        std::vector<uint8_t>& attempted);

    EXTERN_LIB int acl_fast_clip_grad_norm(
        void* const* ptrs,
        const int64_t* numels,
        const uint8_t* dtypes,
        int count,
        void* total_norm_out_f32,
        double max_norm,
        double eps);

    bool acl_try_fused_adamw_op(Op* op);

    void acl_eager_adamw_clear() noexcept;
}
