#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    class MatMulOpRunner : public BaseOpRunner
    {
    protected:
        void setupInputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        // aclnn cubeMathType: 0 = KEEP_DTYPE (full fp32, matches torch, default),
        // 1 = ALLOW_FP32_DOWN_PRECISION (HF32, faster ~5e-4 off). Set from cuda_src per
        // jt.acl_allow_hf32. Kept in the subclass (NOT BaseOpRunner) to avoid shifting
        // the shared base layout, which ABI-skews other cached ops (e.g. reduce).
        int cube_math_type = 0;
        MatMulOpRunner();
        ~MatMulOpRunner() override = default;
    };

    // 2-D matrix product with fused 1-D bias epilogue via aclnnAddmm.
    // Describes the 1-D bias [N] as 2-D [1, N] so CANN's FP32 and HF32 cube
    // epilogue kernels both take the fast broadcast schedule.
    class AddmmOpRunner : public BaseOpRunner
    {
    protected:
        void setupInputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        int cube_math_type = 0;
        bool trans_a = false;
        bool trans_b = false;
        AddmmOpRunner();
        ~AddmmOpRunner() override = default;
    };

    // The right operand is an explicitly packed FP16/BF16 weight snapshot. Its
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

    // W8A16 per-channel (symmetric or asymmetric) GEMM with FRACTAL_NZ INT8 weight.
    // Inputs: [x, packed_int8_weight, antiquant_scale, (optional) antiquant_offset].
    class WeightQuantMatMulNzOpRunner : public BaseOpRunner
    {
    protected:
        void setupInputDesc() override;
        void setupOutputDesc() override;
        void executeOp(AclOpRegistry::const_iterator &it) override;
    public:
        int antiquant_group_size = 0;
        WeightQuantMatMulNzOpRunner();
        ~WeightQuantMatMulNzOpRunner() override;
    };
}
