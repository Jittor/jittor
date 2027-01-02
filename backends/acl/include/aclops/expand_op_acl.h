#pragma once
#include <cstring>
#include "type/nano_vector.h"
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    struct ExpandOpRunner : public BaseOpRunner
    {
        ExpandOpRunner();

        void setInputShapeOverride(const NanoVector &shape, uint32 bmask, uint32 kdim_mask);
        void setupInputDesc() override;
        void setHostPayload(const void* bytes) {
            std::memcpy(&host_payload, bytes, sizeof(host_payload));
            has_host_payload = true;
        }

    protected:
        int64_t host_payload = 0;
        bool has_host_payload = false;
        bool has_input_shape_override = false;
        NanoVector input_shape_override;
        uint32 bcast_mask = 0;
        uint32 keepdims_mask = 0;

        bool allowsFlattenedElementwise() const override { return true; }
        void executeOp(AclOpRegistry::const_iterator &it) override;
    };
}
