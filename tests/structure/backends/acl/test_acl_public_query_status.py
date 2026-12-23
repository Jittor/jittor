"""Compile the actual query functions against explicit CANN status services.

The fixture establishes enum/error handling only, never an actual device query.
"""
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[4]


def _function(source, signature):
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 1
    for end in range(opening+1, len(source)):
        depth += (source[end] == "{") - (source[end] == "}")
        if not depth:
            return source[start:end+1]
    raise AssertionError("unterminated query function")


@pytest.mark.parametrize("defines", [[], ["-DCUDA=ACL"]])
def test_actual_cann_query_enums_and_errors_are_not_boolean_shortcuts(tmp_path, defines):
    actual = (ROOT / "backends/acl/src/backend.cc").read_text(encoding="utf-8")
    body = "\n".join(_function(actual, name) for name in (
        "bool query_stream(BackendStream stream)", "bool query_event(BackendEvent event)"))
    source = tmp_path / "query_status_contract.cc"
    source.write_text(r'''
#include <cassert>
#include <stdexcept>
struct Device { int index; };
struct BackendStream { Device device; void* handle; };
struct BackendEvent { Device device; void* handle; };
using aclrtStream = void*;
using aclrtEvent = void*;
// Exact CANN 8.5 declarations: the complete/not-ready encodings are REVERSED.
enum aclrtStreamStatus { ACL_STREAM_STATUS_COMPLETE=0, ACL_STREAM_STATUS_NOT_READY=1 };
enum aclrtEventRecordedStatus { ACL_EVENT_RECORDED_STATUS_NOT_READY=0, ACL_EVENT_RECORDED_STATUS_COMPLETE=1 };
struct Requirement {
    bool value;
    template<class T> Requirement& operator<<(const T&) { return *this; }
    ~Requirement() noexcept(false) { if (!value) throw std::runtime_error("unknown status"); }
};
#define USER_CHECK(value) Requirement{bool(value)}
int status_code=0, returned=0, validations=0;
void validate_stream(BackendStream stream) { assert(stream.handle && stream.device.index==1); ++validations; }
void validate_event(BackendEvent event) { assert(event.handle && event.device.index==1); ++validations; }
template<class F> void on_device(int device, F action) { assert(device==1); action(); }
void check_acl(int error, const char*) { if(error) throw std::runtime_error("real CANN error fixture"); }
int aclrtStreamQuery(aclrtStream stream, aclrtStreamStatus* status) {
    assert(stream); *status=static_cast<aclrtStreamStatus>(returned); return status_code;
}
int aclrtQueryEventStatus(aclrtEvent event, aclrtEventRecordedStatus* status) {
    assert(event); *status=static_cast<aclrtEventRecordedStatus>(returned); return status_code;
}
''' + body + r'''
template<class F> void reject(F action) {
    bool rejected=false;
    try { action(); } catch(const std::runtime_error&) { rejected=true; }
    assert(rejected);
}
int main() {
    BackendStream stream{{1}, reinterpret_cast<void*>(1)};
    BackendEvent event{{1}, reinterpret_cast<void*>(2)};
    returned=0; assert(query_stream(stream)); assert(!query_event(event));
    returned=1; assert(!query_stream(stream)); assert(query_event(event));
    returned=19; reject([&]{query_stream(stream);}); reject([&]{query_event(event);});
    returned=0; status_code=107002;
    reject([&]{query_stream(stream);}); reject([&]{query_event(event);});
    assert(validations==8);
}
''', encoding="utf-8")
    executable = tmp_path / "query_status_contract"
    result = subprocess.run(
        [os.environ.get("CXX", "g++"), "-std=c++14", *defines, str(source), "-o", str(executable)],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout+result.stderr
    subprocess.run([str(executable)], check=True, timeout=10)
