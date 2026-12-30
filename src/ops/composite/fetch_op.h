// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <atomic>
#include <functional>
#include <list>
#include "core/op.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "ops/composite/array_op.h"

namespace jittor {

struct FetchResult;

// Devices whose asynchronous fetch callbacks still need a device wait.
uint64 pending_fetch_device_mask();
// Identifier of the most recently created FetchOp on the calling thread.
uint64 latest_fetch_id();
// Submit only the FetchOp matching fetch_id if its inputs are materialized.
bool submit_fetch_by_id(uint64 fetch_id);
// Flush oldest non-failed pending fetches when the global queue exceeds 20 entries.
void flush_overflow_fetches();
// Retire/cancel an unsubmitted or failed FetchOp matching fetch_id from global fetcher.
bool retire_fetch_by_id(uint64 fetch_id);
// Return true if `fetch_root` or any of its unmaterialized producers already failed.
bool fetch_depends_on_failed(Var* fetch_root);
// Claim a completed async FetchResult matching fetch_id without invoking its callback.
list<FetchResult> claim_completed_fetch_by_id(uint64 fetch_id);
// Release a claimed FetchResult after its callback finishes, freeing staging memory
// without blocking if another thread holds executor/graph locks.
void release_completed_fetch(list<FetchResult>&& task);
// Deliver only the completed async FetchResult matching fetch_id without
// flushing unrelated event_queue callbacks.
bool complete_fetch_by_id(uint64 fetch_id);

struct FetchFunc {
    typedef FetchResult R;
    std::function<void(R*)> callback;
    std::function<void()> deleter;
    FetchFunc() = default;
    FetchFunc(FetchFunc&& other) : callback(other.callback), deleter(other.deleter) {
        other.callback = nullptr;
        other.deleter = nullptr;
    };
    FetchFunc(const FetchFunc&) = delete;
    FetchFunc(std::function<void(R*)>&& callback) : callback(move(callback)) {}
    FetchFunc(std::function<void(R*)>&& callback, std::function<void()>&& deleter)
    : callback(move(callback)), deleter(move(deleter)) {};
    ~FetchFunc() {
        if (deleter) {
            deleter();
        }
    }
    void operator =(FetchFunc&& other) { this->~FetchFunc(); new (this) FetchFunc(move(other)); }
};


struct SimpleFunc {
    std::function<void(int64)> callback;
    std::function<void()> deleter;
    SimpleFunc() = default;
    SimpleFunc(SimpleFunc&& other) : callback(other.callback), deleter(other.deleter) {
        other.callback = nullptr;
        other.deleter = nullptr;
    };
    SimpleFunc(const SimpleFunc&) = delete;
    SimpleFunc(std::function<void(int64)>&& callback) : callback(move(callback)) {}
    SimpleFunc(std::function<void(int64)>&& callback, std::function<void()>&& deleter)
    : callback(move(callback)), deleter(move(deleter)) {};
    ~SimpleFunc() {
        if (deleter) {
            deleter();
        }
    }
    void operator =(SimpleFunc&& other) { this->~SimpleFunc(); new (this) SimpleFunc(move(other)); }
};

struct FetchResult {
    FetchFunc func;
    vector<Allocation> allocations;
    vector<ArrayArgs> arrays;
    vector<VarStoragePtr> pinned_storages;
    uint64 fetch_id = 0;
    std::atomic<bool> dma_done{false};

    inline void call() { func.callback(this); }
};

struct FetchOp final : Op {
    vector<Var*> fetch_vars;
    FetchFunc func;
    list<VarPtr>::iterator fetcher_iter;
    uint64 fetch_id = 0;

    FetchOp(vector<Var*>&& inputs, FetchFunc&& func);

    const char* name() const override { return "fetch"; }
    void run() override;
};

} // jittor