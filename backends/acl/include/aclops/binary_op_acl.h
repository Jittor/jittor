#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    struct BinaryOpRunner : public BaseOpRunner
    {
        BinaryOpRunner();

    protected:
        bool allowsFlattenedElementwise() const override { return true; }
        // The GE v1 ABI receives dense, expanded operands. ACLNN binary
        // kernels can consume the compact form of a scalar expansion.
        bool collapsesScalarInputs() const override
        {
            return name != "LeftShift" && name != "RightShift";
        }

        void executeGraphBinary();

        void executeOp(AclOpRegistry::const_iterator &it) override;
    };

    // Binary op with a host-known scalar operand folded directly into CANN's
    // scalar API (aclnnAdds/Subs/Muls/Divs and *Scalar comparisons), skipping
    // the H2D scalar copy and aclnnExpand materialization.
    struct BinaryScalarOpRunner : public BaseOpRunner
    {
        NanoString op_ns = ns_add;
        NanoString scalar_dtype = ns_float32;
        bool reverse_scalar = false;
        alignas(8) char scalar_bytes[8] = {};

        BinaryScalarOpRunner();

    protected:
        bool allowsFlattenedElementwise() const override { return true; }
        void executeOp(AclOpRegistry::const_iterator &it) override;
    };

    void acl_binary_scalar_pool_release_retired();
    void acl_binary_scalar_pool_clear() noexcept;
}
