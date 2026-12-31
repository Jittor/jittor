#pragma once

#include <functional>
#include <string>
#include <vector>
#include "core/op.h"
#include "acl_op_registry.h"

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
    bool acl_dtype_supported(NanoString dtype);
    string acl_single_op_unsupported(Op *op);
    string acl_named_launcher_unsupported(
        const char *cname,
        AclOpFunctions::QueryKind expected_kind,
        NanoString in_dtype,
        NanoString out_dtype);
    void dispatch_acl_sequence_checked(
        Op *op,
        const string &unsupported_reason,
        const std::function<void()> &execute,
        const std::function<void()> &cleanup);
    void exec_acl_sequence(Op *op, const vector<Op *> &ops);
}
