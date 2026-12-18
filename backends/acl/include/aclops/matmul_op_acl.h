#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class MatMulOpRunner : public BaseOpRunner
    {
        bool weight_is_nz_ = false;

    protected:
        void setupInputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        // aclnn cubeMathType: 0 = KEEP_DTYPE (full fp32, matches torch, default),
        // 1 = ALLOW_FP32_DOWN_PRECISION (HF32, faster ~5e-4 off). Set from cuda_src per
        // jt.acl_allow_hf32. Kept in the subclass (NOT BaseOpRunner) to avoid shifting
        // the shared base layout, which ABI-skews other cached ops (e.g. reduce).
        int cube_math_type = 0;
        bool inference_mode = false;
        MatMulOpRunner();
        ~MatMulOpRunner() override;
    };

    // 2-D matrix product with fused 1-D bias epilogue via aclnnAddmm.
    // Describes the 1-D bias [N] as 2-D [1, N] so CANN's FP32 and HF32 cube
    // epilogue kernels both take the fast broadcast schedule.
    class AddmmOpRunner : public BaseOpRunner
    {
        bool weight_is_nz_ = false;

    protected:
        void setupInputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        int cube_math_type = 0;
        bool trans_a = false;
        bool trans_b = false;
        bool inference_mode = false;
        AddmmOpRunner();
        ~AddmmOpRunner() override;
    };

    // Release any retired device NZ weight buffers after all captured graphs drop to 0.
    void acl_weight_nz_cache_release_retired();

    // Invalidate any cached NZ weight entry overlapping [ptr, ptr + bytes) on
    // device_id when an in-place op overwrites or frees device storage.
    EXTERN_LIB void acl_weight_nz_cache_invalidate(int device_id, const void *ptr, size_t bytes = 0);

    // Reclaim cached & retired NZ weight buffers on GC or OOM when no graphs are live.
    bool acl_weight_nz_cache_gc();

    // Drain and free all cached/retired NZ weight buffers during ACL shutdown
    // (called by shutdown_acl_backend() after all device streams are drained).
    void acl_weight_nz_cache_clear() noexcept;

    // The right operand is an explicitly packed FP16 weight snapshot. Its
    // physical NZ dimensions are distinct from the logical transposed matrix.
    class PackedMatMulOpRunner : public BaseOpRunner
    {
    protected:
        void setupInputDesc() override;
        void setupOutputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        PackedMatMulOpRunner();
        ~PackedMatMulOpRunner() override;
    };
}
