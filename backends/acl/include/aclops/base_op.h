#pragma once
#include <memory>
#include "utils.h"
#include "acl_jittor.h"
#include "runtime/device_state.h"

namespace jittor
{
    using AclExecuteLauncher = aclnnStatus (*)(
        void *, uint64_t, aclOpExecutor *, aclrtStream);

    // A runner is a fresh stack object for every operator, so its six working
    // vectors used to allocate and release their buffers once per launch. The
    // buffers are leased from a per-thread pool instead. A lease is held for
    // the runner's lifetime and the pool hands out a distinct block per lease,
    // so a runner constructed inside another runner's executeOp gets its own.
    struct AclRunnerScratch
    {
        vector<Var *> in_;
        vector<Var *> out_;
        std::vector<std::vector<int64_t>> inputShapes;
        std::vector<std::vector<int64_t>> outputShapes;
        std::vector<aclTensor *> inputTensors;
        std::vector<aclTensor *> outputTensors;
        // Recycled aclTensor descriptors. Survives reset(): it is a pool, not
        // per-operator state.
        std::vector<aclTensor *> descriptors;

        void reset()
        {
            in_.clear();
            out_.clear();
            inputShapes.clear();
            outputShapes.clear();
            inputTensors.clear();
            outputTensors.clear();
        }
    };

    AclRunnerScratch *acl_scratch_acquire();
    void acl_scratch_release(AclRunnerScratch *scratch) noexcept;

    // CANN assumes ownership of every descriptor in a successful list.
    // Keep the list on the runner so a failed launch drains the stream
    // before the list destroys its children.
    class AclIndexList {
        std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> list{
            nullptr, aclDestroyTensorList};
    public:
        aclTensorList *take(std::vector<aclTensor *>& inputs, size_t first);
    };

    class BaseOpRunner
    {
    protected:
        AclRunnerScratch *scratch;
        vector<Var *> &in_;
        vector<Var *> &out_;

        int ret = -1;
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor;
        bool is_group_op = false;

        std::vector<std::vector<int64_t>> &inputShapes;
        std::vector<std::vector<int64_t>> &outputShapes;

        std::vector<aclTensor *> &inputTensors;
        std::vector<aclTensor *> &outputTensors;

    public:
        string name;
        string jt_name;
        std::unique_ptr<AclOpAttr> op_attr;
        bool use_nchw = false;

        BaseOpRunner(const string &name = "")
            : scratch(acl_scratch_acquire()),
              in_(scratch->in_), out_(scratch->out_),
              inputShapes(scratch->inputShapes), outputShapes(scratch->outputShapes),
              inputTensors(scratch->inputTensors), outputTensors(scratch->outputTensors),
              name(name) {}
        BaseOpRunner(const BaseOpRunner &) = delete;
        BaseOpRunner &operator=(const BaseOpRunner &) = delete;
        virtual ~BaseOpRunner() { acl_scratch_release(scratch); }

        // Common functionality for adding input/output variables
        void add(Var *v, bool is_input);

        virtual void setupInputDesc();

        void cleanupDesc();

        virtual void setupOutputDesc();

        virtual void syncRun();

        void checkRet(aclnnStatus ret);

        // Shared tail for registry-backed runners. The caller still owns the
        // typed workspace query; this method owns allocation, launch errors,
        // and the optional diagnostic synchronization policy.
        void launch(aclnnStatus workspace_ret,
                    AclExecuteLauncher launcher,
                    bool synchronize = true);

        // Zero output tensor `out_idx` asynchronously on `aclstream`. Uses
        // aclnnInplaceZero for large non-complex buffers (>= 4096 B) and
        // aclrtMemsetAsync with strict error checking otherwise.
        void zeroOutput(size_t out_idx = 0);

        // Base run method with common operator lookup logic
        void run();

    protected:
        // Virtual method for specific operator execution
        // A var that is a stride-0 expansion of a one-element buffer reaches
        // CANN as a full-size tensor whose every element aliases the same four
        // bytes, and that view is not free: measured on this machine at
        // 16.8 MB, aclnnMul with a stride-0 other takes 13.12 us against
        // 6.27 us when the same buffer is described by its real shape and CANN
        // broadcasts it (2.1x); at 1 MB it is 8.30 us against 2.56 us (3.2x).
        // Collapsing it is only meaningful where the operator broadcasts its
        // inputs, so each runner opts in; matmul and friends read the expanded
        // shape as part of their contract and must not.
        virtual bool collapsesScalarInputs() const { return false; }
        // Only pointwise runners may erase logical axes. The shared check
        // additionally requires dense full-size or single-element operands.
        virtual bool allowsFlattenedElementwise() const { return false; }
        bool flattenDenseElementwise() const;

        virtual void executeOp(AclOpRegistry::const_iterator &it) = 0;
        void cleanupAttr();
    };

}
