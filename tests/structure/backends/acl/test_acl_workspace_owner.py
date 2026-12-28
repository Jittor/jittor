"""Execute the real workspace owner against a host-only CANN/allocator model."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[4]


def test_acl_workspace_is_device_owned_and_retryable(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the ACL workspace host contract")
    headers = {
        "core/common.h": r'''
#pragma once
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#define EXTERN_LIB
struct ThrowingLog {
    std::ostringstream stream;
    template<class T> ThrowingLog& operator<<(const T& value) {
        stream << value; return *this;
    }
    ~ThrowingLog() noexcept(false) { throw std::runtime_error(stream.str()); }
};
#define LOGf ThrowingLog()
#define ASSERT(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
''',
        "acl_runtime.h": r'''
#pragma once
#include "core/common.h"
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0;
int aclrtGetDevice(int32_t*);
int aclrtSetDevice(int);
int aclrtSynchronizeStream(aclrtStream);
namespace jittor {
aclrtStream acl_current_stream();
int acl_runtime_current_device();
int acl_live_graphs();
bool acl_graph_capture_active();
bool acl_backend_is_alive();
}
''',
        "mem/allocator.h": r'''
#pragma once
#include "core/common.h"
namespace jittor {
struct Allocator {
    virtual int device() const = 0;
    virtual const char* name() const = 0;
    virtual void* alloc(size_t, size_t&) = 0;
    virtual void free(void*, size_t, const size_t&) = 0;
    virtual void gc() = 0;
    virtual ~Allocator() = default;
};
Allocator* get_allocator(int, bool);
void register_pinned_gc_hook(void (*hook)());
}
''',
        "runtime/async_exec.h": r'''
#pragma once
#include <atomic>
namespace jittor {
extern std::atomic<int> async_exec_inflight;
bool on_async_worker();
}
''',
        "runtime/executor_entry.h": r'''
#pragma once
namespace jittor {
bool inside_executor();
struct TryExecutorEntryScope {
    bool owns;
    TryExecutorEntryScope();
    ~TryExecutorEntryScope();
    TryExecutorEntryScope(const TryExecutorEntryScope&) = delete;
    TryExecutorEntryScope& operator=(const TryExecutorEntryScope&) = delete;
};
}
''',
        "core/executor.h": r'''
#pragma once
#include "mem/allocator.h"
namespace jittor {
struct Executor { Allocator* temp_allocator = nullptr; };
Executor& runtime_executor();
}
''',
    }
    for name, source in headers.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    probe = tmp_path / "probe.cc"
    probe.write_text(r'''
#include "acl_workspace.h"
#include "acl_runtime.h"
#include "core/executor.h"
#include "runtime/async_exec.h"
#include "runtime/executor_entry.h"
#include <cassert>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

int current = 0, sync_failure = -1, sdk_queries = 0;
std::vector<std::string> events;
int aclrtGetDevice(int32_t* device) { ++sdk_queries; *device = current; return 0; }
int aclrtSetDevice(int device) { current = device; return 0; }
int aclrtSynchronizeStream(aclrtStream stream) {
    assert(stream == reinterpret_cast<void*>(intptr_t(current + 1)));
    events.push_back("sync" + std::to_string(current));
    return current == sync_failure ? 7 : 0;
}
namespace jittor {
struct Pool : Allocator {
    int id;
    bool fail_alloc = false, fail_free = false, fail_gc = false;
    size_t next = 0;
    std::map<void*, std::pair<size_t, size_t>> blocks;
    explicit Pool(int id) : id(id) {}
    int device() const override { return id; }
    const char* name() const override { return "host-fake-acl"; }
    void* alloc(size_t size, size_t& allocation) override {
        assert(current == id);
        if (fail_alloc) throw std::runtime_error("allocation failure");
        auto* ptr = std::malloc(size);
        allocation = ++next;
        blocks[ptr] = {size, allocation};
        return ptr;
    }
    void free(void* ptr, size_t size, const size_t& allocation) override {
        assert(current == id);
        assert(acl_workspace_address() != ptr);
        assert(blocks.at(ptr) == std::make_pair(size, allocation));
        events.push_back("free" + std::to_string(id));
        blocks.erase(ptr);
        std::free(ptr);
        if (fail_free) throw std::runtime_error("free failure");
    }
    void gc() override {
        events.push_back("gc" + std::to_string(id));
        if (fail_gc) throw std::runtime_error("gc failure");
    }
};
Pool first(0), second(1);
Executor& runtime_executor() { static Executor executor; return executor; }
Allocator* get_allocator(int device, bool temporary) {
    assert(temporary);
    return device == 0 ? &first : &second;
}
aclrtStream acl_current_stream() {
    return reinterpret_cast<void*>(intptr_t(current + 1));
}
int acl_runtime_current_device() { return current; }
int live_graphs = 0;
bool graph_capturing = false;
int acl_live_graphs() { return live_graphs; }
bool acl_graph_capture_active() { return graph_capturing; }
bool acl_backend_is_alive() { return true; }
std::atomic<int> async_exec_inflight{0};
bool on_async_worker() { return false; }
bool executor_busy_other_thread = false;
bool inside_exec_flag = false;
int active_try_entries = 0;
bool inside_executor() { return inside_exec_flag; }
TryExecutorEntryScope::TryExecutorEntryScope()
    : owns(!inside_exec_flag && !executor_busy_other_thread) {
    if (owns) {
        inside_exec_flag = true;
        ++active_try_entries;
    }
}
TryExecutorEntryScope::~TryExecutorEntryScope() {
    if (owns) {
        --active_try_entries;
        inside_exec_flag = false;
    }
}
void (*registered_gc_hook)() = nullptr;
void register_pinned_gc_hook(void (*hook)()) { registered_gc_hook = hook; }
}
void expect_error(const std::function<void()>& call, const std::string& message) {
    bool caught = false;
    try { call(); } catch (const std::runtime_error& error) {
        caught = true;
        assert(std::string(error.what()).find(message) != std::string::npos);
    }
    assert(caught);
}
int main() {
    using namespace jittor;
    release_all_acl_workspaces();
    assert(sdk_queries == 0);
    assert(mallocWorkSpace(0) == nullptr);
    runtime_executor().temp_allocator = &first;
    auto* p0 = mallocWorkSpace(17);
    assert(first.blocks.at(p0).first == 32);
    assert(mallocWorkSpace(31) == p0);
    assert(events.empty());
    current = 1;
    auto* p1 = mallocWorkSpace(50);
    assert(second.blocks.at(p1).first == 64);
    assert(p0 != p1 && acl_workspace_address() == p1);
    current = 0;
    assert(acl_workspace_address() == p0);
    sync_failure = 0;
    expect_error([] { mallocWorkSpace(80); }, "synchronization failed");
    assert(acl_workspace_address() == p0 && first.blocks.size() == 1);
    sync_failure = -1;
    first.fail_alloc = true;
    events.clear();
    expect_error([] { mallocWorkSpace(80); }, "allocation failure");
    assert(acl_workspace_address() == nullptr && first.blocks.empty());
    // Growth returns the old block to the shared device pool without flushing
    // unrelated cached tensor segments via gc(); explicit release still calls gc().
    assert((events == std::vector<std::string>{"sync0", "free0"}));
    first.fail_alloc = false;
    mallocWorkSpace(80);
    first.fail_free = true;
    expect_error([] { releaseWorkSpace(); }, "free failure");
    assert(acl_workspace_address() == nullptr && first.blocks.empty());
    first.fail_free = false;
    mallocWorkSpace(80);
    first.fail_gc = true;
    expect_error([] { releaseWorkSpace(); }, "gc failure");
    assert(acl_workspace_address() == nullptr && first.blocks.empty());
    first.fail_gc = false;
    // Eager workspaces vs capture workspaces:
    // 1. Growing an eager workspace while a live graph exists frees the old eager
    //    block immediately without accumulating retired HBM.
    // 2. Growing a capture workspace while capturing with a live graph retires the
    //    old capture block without waiting; releasing the last graph frees both
    //    retired and capture blocks safely without throwing on sync/free/gc failure.
    auto* eager_small = mallocWorkSpace(40);
    graph_capturing = true;
    auto* cap_kept = mallocWorkSpace(48);
    assert(cap_kept != eager_small && acl_workspace_address() == cap_kept);
    graph_capturing = false;
    assert(acl_workspace_address() == eager_small);
    live_graphs = 1;
    events.clear();
    // Eager grow while live_graphs == 1: frees eager_small immediately, zero retired.
    auto* eager_big = mallocWorkSpace(400);
    assert(eager_big != eager_small && !first.blocks.count(eager_small));
    assert(first.blocks.count(eager_big) && first.blocks.count(cap_kept));
    assert((events == std::vector<std::string>{"sync0", "free0"}));
    assert(acl_workspace_stats().retired_count == 0);
    // Capture grow while capturing && live_graphs == 1: retires cap_kept, waits on nothing.
    graph_capturing = true;
    events.clear();
    auto* cap_grown = mallocWorkSpace(512);
    assert(cap_grown != cap_kept && first.blocks.count(cap_kept) && acl_workspace_address() == cap_grown);
    assert(events.empty());
    assert(acl_workspace_stats().retired_count == 1);
    graph_capturing = false;
    // Last graph released: sync failure must not propagate and failed retired block stays retryable.
    live_graphs = 0;
    sync_failure = 0;
    acl_workspace_release_retired();
    assert(first.blocks.count(cap_kept) && first.blocks.count(cap_grown));
    assert(acl_workspace_stats().retired_count == 1);
    sync_failure = -1;
    events.clear();
    acl_workspace_release_retired();
    assert(!first.blocks.count(cap_kept) && !first.blocks.count(cap_grown));
    assert(first.blocks.count(eager_big));
    assert(acl_workspace_stats().retired_count == 0 && acl_workspace_stats().capture_bytes == 0);
    assert((events == std::vector<std::string>{"sync0", "free0", "gc0", "sync0", "free0", "gc0"}));
    releaseWorkSpace();
    expect_error([] { mallocWorkSpace(std::numeric_limits<uint64_t>::max()); }, "overflow");
    mallocWorkSpace(80);
    sync_failure = 0;
    current = 1;
    release_all_acl_workspaces();
    assert(current == 1);
    assert(first.blocks.size() == 1 && second.blocks.empty());
    sync_failure = -1;
    release_all_acl_workspaces();
    assert(current == 1 && first.blocks.empty() && second.blocks.empty());
    release_all_acl_workspaces();
    // Verify GC hook reclaims eager workspaces while preserving capture workspaces during live_graphs > 0.
    assert(registered_gc_hook != nullptr);
    current = 0;
    mallocWorkSpace(80);
    graph_capturing = true;
    auto* cap_live = mallocWorkSpace(96);
    graph_capturing = false;
    assert(first.blocks.size() == 2);
    live_graphs = 1;
    registered_gc_hook();
    // Eager block reclaimed even with live_graphs == 1; capture block stays pinned!
    assert(first.blocks.size() == 1 && first.blocks.count(cap_live));
    assert(acl_workspace_stats().eager_bytes == 0 && acl_workspace_stats().capture_bytes > 0);
    // GC hook skipped while actively capturing a graph.
    mallocWorkSpace(80);
    assert(first.blocks.size() == 2);
    graph_capturing = true;
    registered_gc_hook();
    assert(first.blocks.size() == 2);
    graph_capturing = false;
    live_graphs = 0;
    current = 1;
    sync_failure = 0;
    expect_error([] { registered_gc_hook(); }, "synchronization failed");
    assert(current == 1);
    sync_failure = -1;
    registered_gc_hook();
    assert(current == 1 && first.blocks.empty());
    assert(active_try_entries == 0 && !inside_exec_flag);
    // Verify GC hook excludes races with concurrent executor launches or async batches.
    current = 0;
    mallocWorkSpace(80);
    assert(first.blocks.size() == 1);
    executor_busy_other_thread = true;
    registered_gc_hook();
    assert(first.blocks.size() == 1);
    executor_busy_other_thread = false;
    async_exec_inflight.store(1);
    registered_gc_hook();
    assert(first.blocks.size() == 1);
    async_exec_inflight.store(0);
    // Same-thread executor OOM reclamation still succeeds without self-deadlock.
    inside_exec_flag = true;
    registered_gc_hook();
    assert(first.blocks.empty());
    inside_exec_flag = false;
}
''', encoding="utf-8")
    executable = tmp_path / "probe"
    result = subprocess.run(
        [compiler, "-std=c++14", "-I", str(tmp_path),
         "-I", str(ROOT / "backends/acl/include"),
         str(ROOT / "backends/acl/src/workspace.cc"), str(probe),
         "-o", str(executable)], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
