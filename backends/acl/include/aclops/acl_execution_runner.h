#pragma once

#include "acl_jittor.h"

namespace jittor {

// Shared by immediate execution and the sequence planner. Descriptor setup
// can fail halfway through either list. Keep the original exception and drain
// outstanding work before releasing only the descriptors still owned here.
template<class Runner, bool UsesRegistry = true>
class AclExecutionRunner : public Runner
{
public:
    using Runner::Runner;

    void run()
    {
        auto entry = acl_op_registry().end();
        if (UsesRegistry)
        {
            entry = acl_op_registry().find(this->name);
            INTERNAL_ASSERT(entry != acl_op_registry().end())
                << "ACL launcher disappeared after preflight:" << this->name;
        }
        run_entry(entry);
    }

    // Fused execution can pass the exact launcher selected by preflight.
    void run_entry(AclOpRegistry::const_iterator entry)
    {
        try
        {
            this->setupInputDesc();
            this->setupOutputDesc();
            this->executeOp(entry);
            this->cleanupDesc();
        }
        catch (...)
        {
            // setup may have constructed only some descriptors; cleanupDesc
            // assumes complete vectors, so use the actual constructed set.
            aclrtSynchronizeStream(aclstream);
            for (auto *tensor : this->inputTensors)
                if (tensor) aclDestroyTensor(tensor);
            for (auto *tensor : this->outputTensors)
                if (tensor) aclDestroyTensor(tensor);
            throw;
        }
    }
};

} // namespace jittor
