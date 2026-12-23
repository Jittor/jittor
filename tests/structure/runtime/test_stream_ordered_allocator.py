"""Host C++ contract of the actual allocation owner; no Jittor import/driver.

This fixture supplies a deferred-release service, not a fake device result.
Real CANN query/stream/numerical coverage belongs to the NPU tests.
"""
import os
from pathlib import Path
import subprocess

import pytest

SRC = Path(__file__).resolve().parents[3] / "src"


@pytest.mark.parametrize("defines", [[], ["-DCUDA=ACL"]])
def test_storage_views_hold_stream_lease_until_last_owner(tmp_path, defines):
    source = tmp_path / "stream_storage_owner.cc"
    source.write_text(r'''
#include "mem/allocator.h"
#include <cassert>
#include <stdexcept>
// Isolate the owner's invariant checks from Jittor's logging implementation.
// The expression is still evaluated; failure throws and is never discarded.
struct HostCheck {
    bool value;
    template<class T> HostCheck& operator<<(const T&) { return *this; }
    ~HostCheck() noexcept(false) { if (!value) throw std::runtime_error("owner invariant"); }
};
#undef CHECK
#define CHECK(expression) HostCheck{bool(expression)}
#include "mem/allocator/stream_ordered_allocator.h"
using namespace jittor;
namespace {
struct Raw final : Allocator {
    char storage[128]; int frees = 0;
    const char* name() const override { return "actual-fixture-owner"; }
    uint64 flags() const override { return _cuda; }
    int device() const override { return 1; }
    void* alloc(size_t size, size_t& token) override {
        assert(size == 128); token = 771; return storage;
    }
    void free(void* pointer, size_t size, const size_t& token) override {
        assert(pointer == storage && size == 128 && token == 771); ++frees;
    }
};
Allocator* deferred_owner = nullptr;
void* deferred_pointer = nullptr;
size_t deferred_size = 0, deferred_token = 0;
vector<StreamUse> deferred_streams;
int fences = 0;
}
namespace jittor {
void public_stream_defer_free(Allocator* owner, void* pointer, size_t size,
        size_t token, const vector<StreamUse>& streams) {
    // The service observes release time and the ORIGINAL tuple. It does not
    // claim an actual native event or completion; this is the host owner test.
    assert(!deferred_owner && fences == 0);
    deferred_owner = owner; deferred_pointer = pointer;
    deferred_size = size; deferred_token = token; deferred_streams = streams;
    ++fences;
}
}
int main() {
    Raw raw;
    StreamOrderedAllocator owner; owner.setup(&raw);
    size_t token = 0; auto* pointer = static_cast<char*>(owner.alloc(128, token));
    assert(owner.can_share() && owner.device() == 1 && owner.is_cuda());
    assert(owner.share_with(32, token, 16));
    assert(!owner.share_with(32, token, 120));
    auto lease = std::make_shared<int>(23);
    std::weak_ptr<int> weak = lease;
    BackendStream native{{BackendId::Acl, 1}, reinterpret_cast<void*>(uintptr_t(31))};
    assert(owner.record_stream(token, StreamUse{native, lease}));
    assert(owner.record_stream(token, StreamUse{native, lease}));
    lease.reset();
    assert(!weak.expired() && !fences && !raw.frees);
    owner.free(pointer, 128, token);
    // A view still owns the storage: no event is recorded at registration or
    // the first free. Additional stream work is allowed before the last free.
    assert(!fences && !raw.frees && !weak.expired());
    owner.free(pointer+16, 32, token);
    assert(fences == 1 && !raw.frees && !weak.expired());
    assert(deferred_streams.size() == 1 && deferred_streams[0].stream.handle == native.handle);
    deferred_owner->free(deferred_pointer, deferred_size, deferred_token);
    deferred_streams.clear(); deferred_owner = nullptr;
    assert(raw.frees == 1 && weak.expired());
    // No record_stream means the normal release tuple is forwarded directly.
    pointer = static_cast<char*>(owner.alloc(128, token));
    owner.free(pointer, 128, token);
    assert(raw.frees == 2 && fences == 1);
}
''', encoding="utf-8")
    executable = tmp_path / "stream_storage_owner"
    result = subprocess.run(
        [os.environ.get("CXX", "g++"), "-std=c++14", *defines, "-I", str(SRC),
         str(source), "-o", str(executable)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    subprocess.run([str(executable)], check=True, timeout=10)
