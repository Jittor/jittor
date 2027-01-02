#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    const char *acl_complex_binary_error(NanoString op, const Var *a, const Var *b, const Var *out);
    bool acquire_complex_binary(std::vector<aclTensor *> &pool, Var *a, Var *b, Var *out,
                                aclTensor **x, aclTensor **y, aclTensor **z);
    bool acquire_complex_unary(std::vector<aclTensor *> &pool, Var *a, Var *out,
                               aclTensor **x, aclTensor **z);
    aclScalar *acl_float_unit();

    struct BinaryOpRunner : public BaseOpRunner
    {
        BinaryOpRunner();
        void setupInputDesc() override;
        void setupOutputDesc() override;

    private:
        bool paired = false;

    protected:
        bool allowsFlattenedElementwise() const override { return true; }
        // Every CANN binary broadcasts its operands, so a one-element operand
        // may be handed over as a one-element tensor.
        bool collapsesScalarInputs() const override { return true; }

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
        void setupInputDesc() override;
        void setupOutputDesc() override;

    protected:
        bool allowsFlattenedElementwise() const override { return true; }
        void executeOp(AclOpRegistry::const_iterator &it) override;
    };

    void acl_binary_scalar_pool_release_retired();
    void acl_binary_scalar_pool_clear() noexcept;
}
