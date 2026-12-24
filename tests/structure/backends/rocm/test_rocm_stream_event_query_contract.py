"""Compile and exercise ROCm driver stream/event query and PTDS normalization in isolation."""

import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
DRIVER = ROOT / "backends/rocm/runtime/driver.cc"


def test_rocm_driver_stream_event_query_and_ptds_normalization(tmp_path):
    hip_dir = tmp_path / "hip"
    hip_dir.mkdir()
    (hip_dir / "hip_runtime.h").write_text(r'''
#pragma once
#include <cstddef>

typedef void* hipStream_t;
typedef void* hipEvent_t;
typedef void* hipGraph_t;
typedef void* hipGraphExec_t;
typedef void (*hipHostFn_t)(void*);

enum hipError_t {
    hipSuccess = 0,
    hipErrorInvalidValue = 1,
    hipErrorMemoryAllocation = 2,
    hipErrorNotReady = 600,
    hipErrorPeerAccessAlreadyEnabled = 704,
    hipErrorStreamCaptureUnsupported = 900,
    hipErrorStreamCaptureInvalidated = 901,
    hipErrorStreamCaptureUnjoined = 904,
    hipErrorStreamCaptureIsolation = 905,
    hipErrorStreamCaptureImplicit = 906,
};

enum hipMemcpyKind {
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3,
};

enum hipStreamCaptureStatus {
    hipStreamCaptureStatusNone = 0,
    hipStreamCaptureStatusActive = 1,
};

enum hipStreamCaptureMode {
    hipStreamCaptureModeRelaxed = 2,
};

enum hipDeviceAttribute_t {
    hipDeviceAttributeWarpSize = 1,
};

struct hipDeviceProp_t {
    char gcnArchName[32];
};

static constexpr unsigned int hipStreamDefault = 0;
static constexpr unsigned int hipStreamNonBlocking = 1;
static constexpr unsigned int hipEventDefault = 0;
static constexpr unsigned int hipEventDisableTiming = 2;
#define hipStreamPerThread (reinterpret_cast<hipStream_t>(0x2))

const char* hipGetErrorString(hipError_t);
hipError_t hipGetDeviceCount(int*);
hipError_t hipGetDevice(int*);
hipError_t hipSetDevice(int);
hipError_t hipDeviceSynchronize();
hipError_t hipDeviceCanAccessPeer(int*, int, int);
hipError_t hipDeviceEnablePeerAccess(int, unsigned int);
hipError_t hipGetLastError();
hipError_t hipPeekAtLastError();
hipError_t hipMalloc(void**, size_t);
hipError_t hipHostMalloc(void**, size_t);
hipError_t hipMallocManaged(void**, size_t);
hipError_t hipFree(void*);
hipError_t hipHostFree(void*);
hipError_t hipMemGetInfo(size_t*, size_t*);
hipError_t hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus*);
hipError_t hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode);
hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t*);
hipError_t hipGraphGetNodes(hipGraph_t, void*, size_t*);
hipError_t hipGraphDestroy(hipGraph_t);
hipError_t hipGraphInstantiate(hipGraphExec_t*, hipGraph_t, void*, char*, size_t);
hipError_t hipGraphLaunch(hipGraphExec_t, hipStream_t);
hipError_t hipGraphExecDestroy(hipGraphExec_t);
hipError_t hipStreamCreateWithFlags(hipStream_t*, unsigned int);
hipError_t hipStreamDestroy(hipStream_t);
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipStreamQuery(hipStream_t);
hipError_t hipEventCreateWithFlags(hipEvent_t*, unsigned int);
hipError_t hipEventDestroy(hipEvent_t);
hipError_t hipEventRecord(hipEvent_t, hipStream_t);
hipError_t hipEventSynchronize(hipEvent_t);
hipError_t hipEventQuery(hipEvent_t);
hipError_t hipEventElapsedTime(float*, hipEvent_t, hipEvent_t);
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned int);
hipError_t hipLaunchHostFunc(hipStream_t, hipHostFn_t, void*);
hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int);
hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemsetAsync(void*, int, size_t, hipStream_t);
hipError_t hipDeviceGetAttribute(int*, hipDeviceAttribute_t, int);
''', encoding="utf-8")

    harness = tmp_path / "rocm_driver_harness.cc"
    harness.write_text(r'''
#include "hip/hip_runtime.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/device_state.h"
#include "runtime/graph_capture.h"
#include "mem/mem_info.h"
#include <cassert>
#include <cstring>
#include <stdexcept>

namespace jittor {
bool no_device_error_when_free = false;
bool g_supports_color = false;
int log_v = 0;
int log_silent = 0;
string log_vprefix;
bool check_vlog(const char*, int) { return false; }
void print_prefix(std::ostream*) {}
void send_log(std::ostringstream&&, char, int) {}
void flush_log() {}
string message_without_log_prefix(const string& message) { return message; }
string user_error_message(const string& line, size_t, const string&, const char*) { return line; }
RuntimeDeviceState::RuntimeDeviceState() = default;
RuntimeDeviceState::~RuntimeDeviceState() = default;
RuntimeDeviceState& runtime_device_state() {
    static RuntimeDeviceState state;
    return state;
}
Allocator* accelerator_allocator_for(int, BackendMemoryKind) { return nullptr; }
void* accelerator_backend_stream(int, BackendStreamKind) { return nullptr; }
BackendStream backend_stream(Device d, BackendStreamKind) { return {d, hipStreamPerThread}; }
void backend_side_stream_wait_default(BackendStreamKind, int, int) {}
void backend_default_stream_wait_side(BackendStreamKind, int, int) {}
bool graph_capture_active() { return false; }
void graph_capture_refuse(const string&, bool) {}
string device_out_of_memory_message(int, int64, int64, int64, int64, const char*, const char*) {
    return "oom";
}
} // namespace jittor

namespace {
int g_cur_dev = 0;
hipStream_t g_last_sync_stream = nullptr;
hipStream_t g_last_query_stream = nullptr;
hipStream_t g_last_record_stream = nullptr;
hipStream_t g_last_wait_stream = nullptr;
hipStream_t g_last_cb_stream = nullptr;
hipStream_t g_last_copy_stream = nullptr;
hipStream_t g_last_destroy_stream = nullptr;
int g_last_stream_query_dev = -1;
int g_last_event_query_dev = -1;
hipError_t g_stream_query_rc = hipSuccess;
hipError_t g_event_query_rc = hipSuccess;
hipError_t g_last_error = hipSuccess;
} // namespace

const char* hipGetErrorString(hipError_t e) {
    switch (e) {
    case hipSuccess: return "hipSuccess";
    case hipErrorNotReady: return "hipErrorNotReady";
    default: return "hipError";
    }
}
hipError_t hipGetDeviceCount(int* c) { *c = 2; return hipSuccess; }
hipError_t hipGetDevice(int* d) { *d = g_cur_dev; return hipSuccess; }
hipError_t hipSetDevice(int d) { g_cur_dev = d; return hipSuccess; }
hipError_t hipDeviceSynchronize() { return hipSuccess; }
hipError_t hipDeviceCanAccessPeer(int* c, int, int) { *c = 0; return hipSuccess; }
hipError_t hipDeviceEnablePeerAccess(int, unsigned int) { return hipSuccess; }
hipError_t hipGetLastError() { hipError_t e = g_last_error; g_last_error = hipSuccess; return e; }
hipError_t hipPeekAtLastError() { return g_last_error; }
hipError_t hipMalloc(void**, size_t) { return hipSuccess; }
hipError_t hipHostMalloc(void**, size_t) { return hipSuccess; }
hipError_t hipMallocManaged(void**, size_t) { return hipSuccess; }
hipError_t hipFree(void*) { return hipSuccess; }
hipError_t hipHostFree(void*) { return hipSuccess; }
hipError_t hipMemGetInfo(size_t* f, size_t* t) { *f = 1; *t = 1; return hipSuccess; }
hipError_t hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus* s) { *s = hipStreamCaptureStatusNone; return hipSuccess; }
hipError_t hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode) { return hipSuccess; }
hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t*) { return hipSuccess; }
hipError_t hipGraphGetNodes(hipGraph_t, void*, size_t* n) { *n = 0; return hipSuccess; }
hipError_t hipGraphDestroy(hipGraph_t) { return hipSuccess; }
hipError_t hipGraphInstantiate(hipGraphExec_t*, hipGraph_t, void*, char*, size_t) { return hipSuccess; }
hipError_t hipGraphLaunch(hipGraphExec_t, hipStream_t) { return hipSuccess; }
hipError_t hipGraphExecDestroy(hipGraphExec_t) { return hipSuccess; }
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned int) { *s = reinterpret_cast<hipStream_t>(0x1234); return hipSuccess; }
hipError_t hipStreamDestroy(hipStream_t s) { g_last_destroy_stream = s; return hipSuccess; }
hipError_t hipStreamSynchronize(hipStream_t s) { g_last_sync_stream = s; return hipSuccess; }
hipError_t hipStreamQuery(hipStream_t s) { g_last_query_stream = s; g_last_stream_query_dev = g_cur_dev; if (g_stream_query_rc != hipSuccess && g_last_error == hipSuccess) g_last_error = g_stream_query_rc; return g_stream_query_rc; }
hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned int) { *e = reinterpret_cast<hipEvent_t>(0x5678); return hipSuccess; }
hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
hipError_t hipEventRecord(hipEvent_t, hipStream_t s) { g_last_record_stream = s; return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
hipError_t hipEventQuery(hipEvent_t) { g_last_event_query_dev = g_cur_dev; if (g_event_query_rc != hipSuccess && g_last_error == hipSuccess) g_last_error = g_event_query_rc; return g_event_query_rc; }
hipError_t hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) { *ms = 0.0f; return hipSuccess; }
hipError_t hipStreamWaitEvent(hipStream_t s, hipEvent_t, unsigned int) { g_last_wait_stream = s; return hipSuccess; }
hipError_t hipLaunchHostFunc(hipStream_t s, hipHostFn_t, void*) { g_last_cb_stream = s; return hipSuccess; }
hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) { std::strcpy(p->gcnArchName, "gfx90a"); return hipSuccess; }
hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t s) { g_last_copy_stream = s; return hipSuccess; }
hipError_t hipMemsetAsync(void*, int, size_t, hipStream_t) { return hipSuccess; }
hipError_t hipDeviceGetAttribute(int* v, hipDeviceAttribute_t, int) { *v = 64; return hipSuccess; }

static void dummy_cb(void*) {}

int main() {
    using namespace jittor;
    BackendOps ops = make_rocm_backend();
    assert(ops.stream_query != nullptr);
    assert(ops.event_query != nullptr);

    Device dev1{BackendId::Rocm, 1};
    BackendStream null_s1{dev1, nullptr};
    BackendStream user_s1{dev1, reinterpret_cast<void*>(0xbeef)};
    BackendEvent ev1{dev1, reinterpret_cast<void*>(0xfeed)};

    ops.set_device(0);
    assert(g_cur_dev == 0);

    // 1. stream_query: ready, not-ready, error propagation, PTDS normalization, device restore
    g_stream_query_rc = hipSuccess;
    assert(ops.stream_query(null_s1) == true);
    assert(g_last_query_stream == hipStreamPerThread);
    assert(g_last_stream_query_dev == 1);
    assert(g_cur_dev == 0);

    g_stream_query_rc = hipErrorNotReady;
    assert(ops.stream_query(user_s1) == false);
    assert(g_last_query_stream == reinterpret_cast<hipStream_t>(0xbeef));
    assert(g_cur_dev == 0);

    g_stream_query_rc = hipErrorInvalidValue;
    bool threw = false;
    try { (void)ops.stream_query(null_s1); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    assert(g_cur_dev == 0);

    // 2. event_query: ready, not-ready, error propagation, device restore
    g_event_query_rc = hipSuccess;
    assert(ops.event_query(ev1) == true);
    assert(g_last_event_query_dev == 1);
    assert(g_cur_dev == 0);

    g_event_query_rc = hipErrorNotReady;
    assert(ops.event_query(ev1) == false);
    assert(g_cur_dev == 0);

    g_event_query_rc = hipErrorInvalidValue;
    threw = false;
    try { (void)ops.event_query(ev1); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    assert(g_cur_dev == 0);

    // 3. Explicit null -> hipStreamPerThread normalization across stream-accepting entry points
    ops.stream_synchronize(null_s1);
    assert(g_last_sync_stream == hipStreamPerThread);
    ops.event_record(ev1, null_s1);
    assert(g_last_record_stream == hipStreamPerThread);
    ops.stream_wait_event(null_s1, ev1);
    assert(g_last_wait_stream == hipStreamPerThread);
    ops.host_callback(null_s1, &dummy_cb, nullptr);
    assert(g_last_cb_stream == hipStreamPerThread);
    int buf = 0;
    ops.copy_async(&buf, dev1, &buf, dev1, sizeof(buf), null_s1);
    assert(g_last_copy_stream == hipStreamPerThread);
    // ROCm 6.x last-error parity: a benign hipErrorNotReady query on the active
    // device must not poison a subsequent ops.check_error() (hipGetLastError),
    // while a pre-existing unrelated sticky error must NOT be cleared.
    BackendStream null_s0{{BackendId::Rocm, 0}, nullptr};
    BackendEvent ev0{{BackendId::Rocm, 0}, reinterpret_cast<void*>(0xcafe)};
    g_last_error = hipSuccess;
    g_stream_query_rc = hipErrorNotReady;
    assert(ops.stream_query(null_s0) == false);
    ops.check_error();
    g_event_query_rc = hipErrorNotReady;
    assert(ops.event_query(ev0) == false);
    ops.check_error();

    g_last_error = hipErrorInvalidValue;
    g_stream_query_rc = hipErrorNotReady;
    assert(ops.stream_query(null_s0) == false);
    threw = false;
    try { ops.check_error(); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    g_last_error = hipSuccess;

    // destroy_stream preserves the raw handle (including nullptr, never hipStreamPerThread)
    ops.stream_destroy(user_s1);
    assert(g_last_destroy_stream == reinterpret_cast<hipStream_t>(0xbeef));
    ops.stream_destroy(null_s1);
    assert(g_last_destroy_stream == nullptr);
    assert(g_cur_dev == 0);
    return 0;
}
''', encoding="utf-8")

    exe = tmp_path / "rocm_driver_contract"
    cmd = [
        os.environ.get("CXX", "g++"),
        "-std=c++14",
        "-Wall",
        "-Wno-unused-function",
        "-Werror",
        "-I",
        str(tmp_path),
        "-I",
        str(SRC),
        str(DRIVER),
        str(harness),
        "-o",
        str(exe),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stdout + res.stderr
    subprocess.run([str(exe)], check=True, timeout=10)
