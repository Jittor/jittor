"""Run Core's stream owner and ForeignAllocator with a controllable host driver."""

import os
from pathlib import Path
import shlex
import subprocess

import pytest


@pytest.fixture(scope="module")
def stream_driver(tmp_path_factory):
    root = Path(__file__).resolve().parents[4]
    work = tmp_path_factory.mktemp("stream_driver")
    (work / "core").mkdir()
    (work / "runtime").mkdir()
    (work / "core/common.h").write_text(r"""
#pragma once
#include <cassert>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using int64 = int64_t;
using uint64 = uint64_t;
using uint32 = uint32_t;
#define EXTERN_LIB extern
#define DECLARE_FLAG(type, name) type name
struct Check { template<class T> Check& operator<<(T) { return *this; } };
#define USER_CHECK(x) ((x) ? Check{} : throw runtime_error(#x))
#define ASSERT(x) USER_CHECK(x)
""")
    (work / "core/var.h").write_text(r"""
#pragma once
namespace jittor {
struct Var { Allocator* allocator; void* mem_ptr; size_t allocation, size; };
struct VarHolder { Var* var; void sync(bool, bool) {} };
void sync_all(bool) {}
}
""")
    (work / "core/var_holder.h").touch()
    (work / "runtime/graph_capture.h").write_text("bool graph_capture_recording = false;")
    (work / "runtime/async_exec.h").write_text(
        "bool async_exec_defer_python_release(std::function<void()>&&) { return false; }")
    source = work / "driver.cc"
    source.write_text(r"""
#include "mem/allocator/foreign_allocator.cc"
#include "runtime/public_streams.cc"

namespace jittor {
ExecutorEntryScope::ExecutorEntryScope() = default;
ExecutorEntryScope::~ExecutorEntryScope() = default;
DeviceWaitScope::DeviceWaitScope() = default;
DeviceWaitScope::~DeviceWaitScope() = default;
BackendOps ops;
BackendId accelerator_backend_id() { return BackendId::Acl; }
const BackendOps& backend_ops(BackendId) { return ops; }
Device allocation_device(const Allocator* a) { return {BackendId::Acl, a->device()}; }
BackendEvent backend_event(Device device, bool) { return {device, new int(0)}; }
}

using namespace jittor;
bool complete = false, fail_record = false, fail_wait = false;
int events = 0, streams = 0, syncs = 0, waits = 0, queries = 0;
const auto driver_thread = this_thread::get_id();

int main(int argc, char** argv) {
    assert(argc == 2);
    use_sfrl_allocator = 1;
    ops.id = BackendId::Acl;
    ops.device_count = [] { return 2; };
    ops.current_device = [] { return 0; };
    ops.set_device = [](int) {};
    ops.stream_create = [](int, bool) -> void* { return new int(0); };
    ops.compute_stream = [](int) -> void* { return &streams; };
    ops.stream_destroy = [](BackendStream s) {
        assert(this_thread::get_id() == driver_thread);
        ++streams;
        delete static_cast<int*>(s.handle);
    };
    ops.event_destroy = [](BackendEvent e) {
        assert(this_thread::get_id() == driver_thread);
        ++events;
        delete static_cast<int*>(e.handle);
    };
    ops.stream_synchronize = [](BackendStream) { ++syncs; };
    ops.event_synchronize = [](BackendEvent) { ++syncs; };
    ops.stream_query = [](BackendStream) { return complete; };
    ops.event_query = [](BackendEvent) { ++queries; return complete; };
    ops.event_record = [](BackendEvent, BackendStream) {
        if (fail_record) throw runtime_error("record");
    };
    ops.stream_wait_event = [](BackendStream, BackendEvent) {
        ++waits;
        if (fail_wait) throw runtime_error("wait");
    };
    register_public_stream_switch([](BackendStream, BackendStream, bool) {});

    auto stream_id = public_stream_create(0);
    public_stream_retain(stream_id);
    string mode = argv[1];
    if (mode == "foreign") {
        const auto initial = public_stream_default(0);
        int buffer = 0, released = 0;
        {
            Allocation a;
            make_foreign_allocation(a, &buffer, sizeof(buffer), [&] { ++released; },
                                    &get_foreign_allocator(0));
            Var var{a.allocator, a.ptr, a.allocation, a.size};
            VarHolder holder{&var};
            public_stream_record_tensor(&holder, initial);
        }
        fail_wait = true;
        try { public_stream_select(stream_id); assert(false); }
        catch (const runtime_error&) {}
        assert(released == 0 && public_stream_current(0) == initial);
        fail_wait = false;
        public_stream_select(stream_id);
        assert(released == 0 && syncs == 0 && waits == 2);
        public_stream_reap_completed();
        assert(released == 0);
        complete = true;
        public_stream_reap_completed();
        assert(released == 1);
    } else {
        auto event_id = public_event_create();
        public_event_retain(event_id);
        if (mode == "retry") {
            fail_record = true;
            try { public_event_record(event_id, stream_id); assert(false); }
            catch (const runtime_error&) {}
            auto info = public_event_info(event_id);
            assert(info[0] == -1 && info[1] == 0 && events == 1);
            assert(public_event_query(event_id));
            public_event_wait(event_id, stream_id);
            public_event_synchronize(event_id);
            assert(syncs == 0 && waits == 0 && queries == 0);
            fail_record = false;
            public_event_record(event_id, public_stream_default(1));
            assert(public_event_info(event_id)[0] == 1);
            public_event_release(event_id);
            assert(events == 2);
        } else {
            assert(mode == "worker");
            public_event_record(event_id, stream_id);
            thread worker([&] {
                try { public_stream_info(stream_id); assert(false); }
                catch (const runtime_error&) {}
                public_stream_release(stream_id);
                public_event_release(event_id);
            });
            worker.join();
            assert(syncs == 0 && events == 0 && streams == 0);
            public_stream_reap_completed();
            assert(events == 1 && streams == 1);
        }
    }
}
""")
    binary = work / "driver"
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++14", "-pthread",
                    "-I" + str(work), "-I" + str(root / "src"), str(source), "-o", str(binary)],
                   check=True, timeout=60)
    return binary


@pytest.mark.parametrize("mode", ["foreign", "worker", "retry"])
def test_public_stream_ownership(stream_driver, mode):
    subprocess.run([str(stream_driver), mode], check=True, timeout=10)
