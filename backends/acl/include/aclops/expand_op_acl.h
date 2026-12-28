#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    struct ExpandOpRunner : public BaseOpRunner
    {
        ExpandOpRunner();

        void setInputShapeOverride(const NanoVector &shape, uint32 bmask, uint32 kdim_mask);
        void setupInputDesc() override;
        void setupOutputDesc() override;

    protected:
        bool has_input_shape_override = false;
        NanoVector input_shape_override;
        uint32 bcast_mask = 0;
        uint32 keepdims_mask = 0;

        bool reinterpretComplex64AsInt64() const;
        bool allowsFlattenedElementwise() const override { return true; }
        void executeOp(AclOpRegistry::const_iterator &it) override;
    };
}
