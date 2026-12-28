#pragma once

#include <functional>
#include <string>
#include <vector>
#include "core/op.h"

namespace jittor
{
    void free_var_mem(Var *v);
    const void *persistent_acl_scalar_data(const void *data, size_t size);
    string fused_acl_name(Op *op);
    void exec_acl_index_range(Op *op);
    bool acl_matches_ternary(const Op *op);
    bool acl_matches_fuse_transpose(const Op *op);
    bool acl_matches_reindex(const Op *op);
    bool acl_matches_reindex_reduce(const Op *op);
    void dispatch_acl_sequence_checked(
        Op *op,
        const vector<Op *> &ops,
        const std::function<void()> &execute,
        const std::function<void()> &cleanup);
    void exec_acl_sequence(Op *op, const vector<Op *> &ops);
}
