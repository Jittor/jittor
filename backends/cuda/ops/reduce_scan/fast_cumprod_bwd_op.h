// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"
#include "core/var.h"

namespace jittor {

struct FastScanSavedWatch {
    StorageVersionPtr token;
    uint64 expected;
    const char* role;
};

inline void collect_fast_scan_saved_watches(
    Var* v, const char* role, vector<FastScanSavedWatch>& watches
) {
    Var* cur = v;
    for (int depth = 0; cur && depth < 64; ++depth) {
        auto tok = cur->storage_version_token();
        uint64 ver = tok->value.load(std::memory_order_relaxed);
        bool dup = false;
        for (const auto& w : watches) {
            if (w.token.get() == tok.get() && w.expected == ver) {
                dup = true;
                break;
            }
        }
        if (!dup) watches.push_back({move(tok), ver, role});
        if (Var* src = atomic_load_acquire_ptr(&cur->share_src)) {
            cur = src;
            continue;
        }
        Op* prod = cur->input();
        if (prod && prod->is_storage_view()) {
            Var* next = nullptr;
            for (Var* in : prod->inputs()) {
                next = in;
                break;
            }
            if (next) {
                cur = next;
                continue;
            }
        }
        break;
    }
}

inline void append_fast_scan_saved_watches(
    const vector<FastScanSavedWatch>& src, vector<FastScanSavedWatch>& dst
) {
    for (const auto& s : src) {
        bool dup = false;
        for (const auto& d : dst) {
            if (d.token.get() == s.token.get() && d.expected == s.expected) {
                dup = true;
                break;
            }
        }
        if (!dup) dst.push_back(s);
    }
}

inline void check_fast_scan_saved_watches(
    const vector<FastScanSavedWatch>& watches
) {
    for (const auto& w : watches) {
        uint64 cur = w.token->value.load(std::memory_order_relaxed);
        USER_CHECK(cur == w.expected)
            << "one of the variables needed for gradient computation has been "
               "modified by an inplace operation: cumprod "
            << w.role << " changed version from " << w.expected << " to " << cur;
    }
}

// Zero-safe O(D) exact CUDA cumprod backward op (FP32/FP16/BF16).
struct FastCumprodBwdOp : Op {
    static constexpr bool accepts_storage_strides = true;
    Var* x;
    Var* dy;
    Var* out;
    int dim;
    vector<FastScanSavedWatch> saved_watches;

    FastCumprodBwdOp(Var* x, Var* dy, int dim=-1);

    const char* name() const override { return "fast_cumprod_bwd"; }
    void infer_shape() override;
    void run() override;
    void grads(Var** douts, VarPtr* dins) override;
};

} // namespace jittor
