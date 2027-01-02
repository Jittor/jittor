// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <memory>
#include "core/common.h"
#include "core/storage_version.h"
#include "ops/composite/code_op.h"

namespace jittor {

struct LinearEpilogueOffer {
    int64 rows = 0;
    int64 cin = 0;
    int64 cout = 0;
    NanoString dtype{};
    StorageVersionPtr x_ver_token;
    StorageVersionPtr w_ver_token;
    StorageVersionPtr b_ver_token;
    uint64 x_ver = 0;
    uint64 w_ver = 0;
    uint64 b_ver = 0;
    bool capture = false;
    bool active = false;
};

struct LinearEpilogueConsumer {
    const string* fused_cuda_source = nullptr;
    int64 rows = 0;
    int64 cin = 0;
    int64 cout = 0;
    NanoString dtype{};
    bool capture = false;
    bool active = false;
};

struct CodeLinearEpilogueState {
    LinearEpilogueOffer offer{};
    LinearEpilogueConsumer consumer{};
};

inline CodeLinearEpilogueState& ensure_code_linear_epilogue(CodeOp* op) {
    if (!op->linear_epilogue)
        op->linear_epilogue = std::make_unique<CodeLinearEpilogueState>();
    return *op->linear_epilogue;
}

inline const LinearEpilogueOffer* peek_code_linear_epilogue_offer(const CodeOp* op) {
    return (op && op->linear_epilogue && op->linear_epilogue->offer.active)
        ? &op->linear_epilogue->offer : nullptr;
}

inline bool code_has_active_linear_epilogue_consumer(const CodeOp* op) {
    return op && op->linear_epilogue && op->linear_epilogue->consumer.active;
}

bool code_try_fuse_linear_epilogue(CodeOp* consumer_op, bool planning_held);

} // namespace jittor
