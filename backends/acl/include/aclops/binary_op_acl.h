#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    struct BinaryOpRunner : public BaseOpRunner
    {
        BinaryOpRunner();
        // Set by the fused planner after checking dtype promotion, operand
        // order, shape inference and the lifetime of the host constant.
        aclScalar *scalar = nullptr;
        NanoString scalar_op;
        bool scalar_left = false;

    protected:
        bool allowsFlattenedElementwise() const override { return true; }
        // Every CANN binary broadcasts its operands, so a one-element operand
        // may be handed over as a one-element tensor.
        bool collapsesScalarInputs() const override { return true; }

        void executeOp(AclOpRegistry::const_iterator &it) override;
    };
}
