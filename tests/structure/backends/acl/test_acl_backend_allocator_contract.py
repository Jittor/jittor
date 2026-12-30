"""ACL BackendOps must publish an ACL-owned allocator, not CUDA pools."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "backends/acl/src/backend.cc"


def test_acl_backend_uses_acl_allocator_adapter():
    text = SOURCE.read_text(encoding="utf-8")
    assert "class AclAllocator final : public Allocator" in text
    assert "Allocator* acl_allocator(int device, BackendMemoryKind kind)" in text
    assert "ops.allocator = acl_allocator;" in text
    assert "ops.allocator = accelerator_allocator_for;" not in text
    assert "ACL allocator does not support managed memory" in text


def test_acl_allocator_preserves_device_identity_and_pinned_host_semantics():
    text = SOURCE.read_text(encoding="utf-8")
    start = text.index("class AclAllocator final")
    end = text.index("Allocator* acl_allocator", start)
    body = text[start:end]
    assert "kind_ == BackendMemoryKind::Pinned ? 0 : Allocator::_cuda" in body
    assert "kind_ == BackendMemoryKind::Pinned ? -1 : device_" in body
    assert "return allocate_memory(device_, kind_, size);" in body
    assert "free_memory(device_, kind_, pointer);" in body


def test_acl_adapters_are_alive_when_workspace_shutdown_begins(tmp_path):
    """Exercise actual static destruction order without touching a dead pointer."""
    import os
    import shlex
    import subprocess

    text = SOURCE.read_text(encoding="utf-8")
    state = text[text.index("struct AclState {"):text.index("// One ACL operator resolves")]
    factory = text[text.index("Allocator* acl_allocator("):text.index("void memory_info(")]
    finalizer = next(line for line in text.splitlines() if line.startswith("struct Finalizer "))
    source = tmp_path / "adapter_lifetime.cc"
    source.write_text(r"""
#include <atomic>
#include <cassert>
#include <cstdio>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <vector>
using aclrtStream = void*;
using aclrtEvent = void*;
struct StreamRecord {};
struct EventRecord {};
struct MemoryRecord {};
struct ReportThread {};
enum class BackendMemoryKind { Device, Pinned, Managed };
struct Check { template<class T> Check& operator<<(T) { return *this; } };
#define USER_CHECK(x) (assert(x), Check{})
void validate_device(int device) { assert(device == 0 || device == 1); }
int live = 0;
struct Allocator { virtual ~Allocator() = default; };
struct AclAllocator final : Allocator {
    AclAllocator(int, BackendMemoryKind) { ++live; }
    ~AclAllocator() override { --live; }
};
void shutdown_acl_backend() noexcept { std::printf("live=%d\n", live); }
""" + state + factory + finalizer + r"""
int main() {
    auto* first = acl_allocator(0, BackendMemoryKind::Device);
    assert(first == acl_allocator(0, BackendMemoryKind::Device));
    assert(first != acl_allocator(1, BackendMemoryKind::Device));
    assert(first != acl_allocator(0, BackendMemoryKind::Pinned));
    assert(live == 3);
}
""", encoding="utf-8")
    binary = tmp_path / "adapter_lifetime"
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17",
                    "-pthread", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(binary)],
                   check=True, timeout=60)
    result = subprocess.run([str(binary)], check=True, timeout=10, capture_output=True, text=True)
    assert result.stdout.strip() == "live=3"


def test_p2p_refusal_is_device_local_and_only_retries_allocation_errors(tmp_path):
    """Execute the allocator against injected ACL statuses; no device claim."""
    import os
    import shlex
    import subprocess

    text = SOURCE.read_text()
    begin = text.index('namespace {\n// 207001')
    end = text.index('\nvoid free_memory(', begin)
    implementation = text[begin:end]
    prefix = r'''
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
using aclError = int;
using int64 = int64_t;
using std::string;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_DDR_MEM = 0;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST_P2P = 1;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 2;
struct DeviceOutOfMemoryError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
string device_out_of_memory_message(int, size_t, int64, int64, int64, const char*, const char*) {
    return "oom";
}
int aclrtGetMemInfo(int, size_t* free_bytes, size_t* total_bytes) {
    *free_bytes = 0;
    *total_bytes = 0;
    return ACL_SUCCESS;
}
enum class BackendMemoryKind { Device, Pinned, Managed };
struct MemoryRecord { int device; BackendMemoryKind kind; };
struct State { std::recursive_mutex mutex; std::map<void*, MemoryRecord> memory; };
State& state() { static State s; return s; }
std::atomic<int> ready_device_count{2};
struct Check { template<class T> Check& operator<<(T) { return *this; } };
#define USER_CHECK(x) ((x) ? Check{} : throw std::runtime_error("invalid kind"))
template<class F> void on_device(int, F f) { f(); }
void check_acl(int code, const char*) { if (code) throw code; }
void report_acl(int code, const char* msg) { check_acl(code, msg); }
int aclrtFreeHost(void*) { return 0; }
int aclrtFree(void*) { return 0; }
std::vector<int> policies;
int p2p_error = 0, host_error = 0, hbm_error = 0;
int aclrtMalloc(void** p, size_t, int policy) {
    policies.push_back(policy);
    *p = reinterpret_cast<void*>(static_cast<uintptr_t>(policies.size() * 32));
    return policy == ACL_MEM_MALLOC_HUGE_FIRST_P2P ? p2p_error : hbm_error;
}
int aclrtMallocHost(void** p, size_t) {
    policies.push_back(3); *p = nullptr; return host_error;
}
'''
    suffix = r'''
int main(int argc, char** argv) {
    if (argc == 2) {
        setenv("JT_ACL_DISABLE_P2P", argv[1], 1);
        allocate_memory(0, BackendMemoryKind::Device, 1024);
        int expected = argv[1][0] == '1' ? 2 : 1;
        assert((policies == std::vector<int>{expected}));
        return 0;
    }
    unsetenv("JT_ACL_DISABLE_P2P");
    p2p_error = 207001;
    allocate_memory(0, BackendMemoryKind::Device, 1024);
    assert((policies == std::vector<int>{1, 2}));
    policies.clear();
    allocate_memory(0, BackendMemoryKind::Device, 1024);
    assert((policies == std::vector<int>{2}));
    policies.clear(); p2p_error = 0;
    allocate_memory(1, BackendMemoryKind::Device, 1024);
    assert((policies == std::vector<int>{1}));
    policies.clear(); p2p_error = 507033;
    try { allocate_memory(2, BackendMemoryKind::Device, 1024); assert(false); }
    catch (int error) { assert(error == 507033); }
    assert((policies == std::vector<int>{1}));
    assert(!p2p_refused_on(2));
    policies.clear(); host_error = 207001;
    try { allocate_memory(3, BackendMemoryKind::Pinned, 1024); assert(false); }
    catch (int error) { assert(error == 207001); }
    assert((policies == std::vector<int>{3}));
    assert(!p2p_refused_on(3));
    policies.clear(); p2p_error = 207001; hbm_error = 42;
    try { allocate_memory(4, BackendMemoryKind::Device, 1024); assert(false); }
    catch (int error) { assert(error == 42); }
    assert((policies == std::vector<int>{1, 2}));
    policies.clear();
    assert(allocate_memory(0, BackendMemoryKind::Device, 0) == nullptr);
    assert(policies.empty());
}
'''
    source = tmp_path / 'allocator.cc'
    binary = tmp_path / 'allocator'
    source.write_text(prefix + implementation + suffix)
    subprocess.run([*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++17',
                    str(source), '-o', str(binary)], check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True)
    for value in ('', '0', '1'):
        subprocess.run([str(binary), value], check=True)


def test_allocator_sync_during_workspace_shutdown(tmp_path):
    """Run the provider sync and the shutdown call site with a closed backend."""
    import os
    import shlex
    import subprocess

    text = SOURCE.read_text(encoding="utf-8")
    begin = text.index("thread_local bool releasing_shutdown_workspaces")
    end = text.index("aclrtMemcpyKind copy_kind", begin)
    cleanup = text[text.index("    releasing_shutdown_workspaces = true;"):
                   text.index("    release_all_acl_foreach_coefficients();")]
    source = tmp_path / "shutdown.cc"
    source.write_text(r'''
#include <atomic>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <thread>
using uint64 = uint64_t;
struct Check { template<class T> Check& operator<<(T) { return *this; } };
#define USER_CHECK(x) ((x) ? Check{} : throw std::runtime_error("invalid device"))
std::atomic<bool> backend_ready{false};
bool alive = true;
int device = 3, query_error = 0, sync_error = 0, barriers = 0, checks = 0;
void initialize_locked() {
    if (!alive) throw std::runtime_error("closed");
    backend_ready = true;
}
void check_acl(int code, const char*) { if (code) throw std::runtime_error("ACL"); }
int aclrtGetDevice(int* result) { *result = device; return query_error; }
int aclrtSynchronizeDevice() { ++barriers; return sync_error; }
void check_callback_failure() { ++checks; }
int acl_runtime_current_device() { return device; }
template<class F> void on_device(int d, F f) { assert(d == device); f(); }
''' + text[begin:end] + r'''
void reject(uint64 mask) {
    try { synchronize(mask); } catch (const std::runtime_error&) { return; }
    assert(false);
}
void release_all_acl_workspaces() noexcept {
    // Another thread cannot acquire permission from the shutdown caller.
    std::thread([]{ reject(8); }).join();
    reject(0);
    reject(1);
    reject(9);
    query_error = 1;
    reject(8);
    query_error = 0;
    device = -1;
    reject(8);
    device = 64;
    reject(8);
    device = 3;
    assert(barriers == 2);
    sync_error = 1;
    reject(8);
    sync_error = 0;
    assert(barriers == 3 && checks == 2);
    synchronize(8);
    device = 0;
    synchronize(1);
}
int main() {
    synchronize(0);
    assert(backend_ready);
    alive = false;  // locking again would fail
    synchronize(8);
    assert(barriers == 2 && checks == 2);
    backend_ready = false;
    reject(8);
''' + cleanup + r'''
    assert(barriers == 5 && checks == 4);
    reject(1);
    assert(barriers == 5);
}
''', encoding="utf-8")
    binary = tmp_path / "shutdown"
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17",
                    "-pthread", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(binary)],
                   check=True, timeout=60)
    subprocess.run([str(binary)], check=True, timeout=10)
