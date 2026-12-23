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
        "runtime/public_streams.h": '\n#pragma once\n#include <memory>\nnamespace jittor {\nenum class BackendId { Acl };\nstruct Device { BackendId backend; int index; };\nstruct BackendStream { Device device; void* handle; };\ninline std::weak_ptr<void>& observed_workspace_stream_lease() {\n    static std::weak_ptr<void> value; return value;\n}\ninline std::shared_ptr<void> public_stream_resource_lease(BackendStream stream) {\n    // Explicit host resource-owner service, not a native stream or query.\n    // The actual workspace must retain/release this genuine shared owner.\n    auto owner = std::make_shared<int>(stream.device.index);\n    observed_workspace_stream_lease() = owner;\n    return owner;\n}\n}\n',
        "core/common.h": r'''
#pragma once
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace jittor {
using int64 = int64_t;
using std::string;
using std::vector;
}
#define EXTERN_LIB extern
struct ThrowingLog {
    std::ostringstream stream;
    template<class T> ThrowingLog& operator<<(const T& value) {
        stream << value; return *this;
    }
    ~ThrowingLog() noexcept(false) { throw std::runtime_error(stream.str()); }
};
#define LOGf ThrowingLog()
#define USER_CHECK(condition) if (condition) {} else ThrowingLog()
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
}
''',
        "mem/allocator.h": r'''
#pragma once
#include "core/common.h"
namespace jittor {
struct Allocator {
    enum Flag { _cuda = 1 };
    virtual uint64_t flags() const { return 0; }
    bool is_cuda() const { return flags() & _cuda; }
    virtual int device() const = 0;
    virtual const char* name() const = 0;
    virtual void* alloc(size_t, size_t&) = 0;
    virtual void free(void*, size_t, const size_t&) = 0;
    virtual void gc() = 0;
    virtual ~Allocator() = default;
};
Allocator* get_allocator(int, bool);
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
#include "runtime/public_streams.h"
#include <cassert>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

int current = 0, sync_failure = -1, sdk_queries = 0;
intptr_t stream_generation = 0, last_waited_stream = 0;
std::vector<std::string> events;
int aclrtGetDevice(int32_t* device) { ++sdk_queries; *device = current; return 0; }
int aclrtSetDevice(int device) { current = device; return 0; }
int aclrtSynchronizeStream(aclrtStream stream) {
    last_waited_stream = reinterpret_cast<intptr_t>(stream);
    assert(last_waited_stream % 100 == current + 1);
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
    uint64_t flags() const override { return _cuda; }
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
    return reinterpret_cast<void*>(stream_generation * 100 + current + 1);
}
int acl_runtime_current_device() { return current; }
int live_graphs = 0;
int acl_live_graphs() { return live_graphs; }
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
    assert(!observed_workspace_stream_lease().expired());
    assert(first.blocks.at(p0).first == 32);
    assert(mallocWorkSpace(31) == p0);
    assert(events.empty());
    current = 1;
    auto* p1 = mallocWorkSpace(50);
    assert(second.blocks.at(p1).first == 64);
    assert(p0 != p1 && acl_workspace_address() == p1);
    expect_error([] { acl_release_operator_workspace(0); }, "Select the requested ACL logical device");
    assert(first.blocks.count(p0) && second.blocks.count(p1) && events.empty());
    current = 0;
    assert(acl_workspace_address() == p0);
    sync_failure = 0;
    expect_error([] { releaseWorkSpace(); }, "synchronization failed");
    assert(acl_workspace_address() == p0 && first.blocks.size() == 1);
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
    // A recorded graph reads the workspace it saw: growing while one lives
    // keeps the old block and waits on nothing; after the last graph, the
    // kept block is synchronized and freed.
    auto* kept = mallocWorkSpace(40);
    live_graphs = 1;
    events.clear();
    expect_error([] { releaseWorkSpace(); }, "captured graph");
    assert(acl_workspace_address() == kept && first.blocks.count(kept) && events.empty());
    auto* grown = mallocWorkSpace(400);
    assert(grown != kept && first.blocks.count(kept) && acl_workspace_address() == grown);
    assert(events.empty());
    live_graphs = 0;
    acl_workspace_release_retired();
    assert(!first.blocks.count(kept) && first.blocks.count(grown));
    assert((events == std::vector<std::string>{"sync0", "free0", "gc0"}));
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

    current = 0;
    auto* ordinary = mallocWorkSpace(32);
    auto* packed = reserve_acl_graph_binary_inputs(512);
    assert(ordinary != packed && acl_workspace_address() == ordinary);
    events.clear();
    assert(reserve_acl_graph_binary_inputs(128) == packed);
    assert(mallocWorkSpace(32) == ordinary && events.empty());
    sync_failure = 0;
    expect_error([] { reserve_acl_graph_binary_inputs(1024); }, "synchronization failed");
    assert(first.blocks.count(packed) && first.blocks.count(ordinary));
    assert((events == std::vector<std::string>{"sync0"}));

    sync_failure = -1;
    releaseWorkSpace();
    assert(first.blocks.empty());
    packed = reserve_acl_graph_binary_inputs(512);
    assert(acl_workspace_address() == nullptr);
    events.clear();
    sync_failure = 0;
    expect_error([] { releaseWorkSpace(); }, "synchronization failed");
    assert(first.blocks.count(packed));
    assert((events == std::vector<std::string>{"sync0"}));

    sync_failure = -1;
    releaseWorkSpace();
    assert(first.blocks.empty());
    // One device's stream replacement waits on the saved submitting
    // stream, even at the same capacity, and does not touch a second card.
    auto* old_stream_packed = reserve_acl_graph_binary_inputs(512);
    assert(first.blocks.count(old_stream_packed));
    current = 1;
    auto* other_device_packed = reserve_acl_graph_binary_inputs(512);
    assert(second.blocks.count(other_device_packed));
    current = 0;
    stream_generation = 1;
    sync_failure = 0;
    events.clear();
    expect_error([] { reserve_acl_graph_binary_inputs(512); }, "synchronization failed");
    assert(last_waited_stream == 1 && first.blocks.count(old_stream_packed));
    assert(second.blocks.count(other_device_packed));
    assert((events == std::vector<std::string>{"sync0"}));
    sync_failure = -1;
    const auto old_token = first.blocks.at(old_stream_packed).second;
    auto* new_stream_packed = reserve_acl_graph_binary_inputs(512);
    assert(last_waited_stream == 1 && first.blocks.at(new_stream_packed).second != old_token);
    assert(second.blocks.count(other_device_packed));
    events.clear();
    assert(reserve_acl_graph_binary_inputs(512) == new_stream_packed && events.empty());
    releaseWorkSpace();
    assert(last_waited_stream == 101 && first.blocks.empty());
    current = 1;
    release_all_acl_workspaces();
    assert(last_waited_stream == 2 && second.blocks.empty());
    assert(observed_workspace_stream_lease().expired());
}
''', encoding="utf-8")
    executable = tmp_path / "probe"
    result = subprocess.run(
        [compiler, "-std=c++14", "-I", str(tmp_path),
         "-I", str(ROOT / "backends/acl/include"), "-I", str(ROOT / "src"),
         str(ROOT / "backends/acl/src/workspace.cc"), str(probe),
         "-o", str(executable)], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
