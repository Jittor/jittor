#pragma once
#include "base_op.h"

namespace jittor {
    class GridSampler2DOpRunner : public BaseOpRunner {
public:
    GridSampler2DOpRunner();

protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};

#define JITTOR_ACL_HAS_GRID_SAMPLE_ATTR 1

class GridSampler2DBackwardOpRunner : public BaseOpRunner {
public:
    GridSampler2DBackwardOpRunner();

protected:
    void executeOp(AclOpRegistry::const_iterator &it) override;
};
}
