#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    void exec_acl_uniform64(Var *out);

    class RandomOpRunner : public BaseOpRunner
    {

    protected:
        string name; // special to random op
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        RandomOpRunner();
        RandomOpRunner(const string &name);
    };
}
