"""The FP64 launch path must report an immediate error even without sync_run."""

import os
from pathlib import Path
import shlex
import subprocess


def test_uniform64_checks_launch_before_sync(tmp_path):
    root = Path(__file__).resolve().parents[4]
    body = (root / "backends/acl/kernels/native/random_op_acl.cc").read_text()
    begin = body.index("void exec_acl_uniform64(")
    end = body.index("RandomOpRunner::RandomOpRunner()", begin)
    source = tmp_path / "launch.cc"
    source.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <stdexcept>
using int64 = int64_t;
struct Var {
    void* mem_ptr = this;
    int64 numel() const { return 3; }
    bool is_contiguous() const { return true; }
    int device_id = 0;
};
struct Check { template<class T> Check& operator<<(T) { return *this; } };
#define USER_CHECK(x) ((x) ? Check{} : throw std::runtime_error(#x))
enum { ACL_SUCCESS, ACL_RT_THREAD_LEVEL };
int launches = 0, checks = 0, syncs = 0, status = 7;
void* aclstream = nullptr;
struct Rng { uint64_t seed, offset; };
Rng reserve_acl_random(int, int64) { return {17, 0}; }
int acl_ascendc_vector_cores() { return 1; }
void launch_stub(void*, uint64_t, uint64_t, uint64_t, uint32_t, void*) { ++launches; }
auto acl_compile_ascendc_kernel(const char*, const char*, const char*) { return &launch_stub; }
int aclrtPeekAtLastError(int level) {
    assert(level == ACL_RT_THREAD_LEVEL && checks < launches);
    ++checks;
    return status;
}
void acl_ascendc_maybe_sync() { ++syncs; }
""" + body[begin:end] + r"""
int main() {
    Var out;
    bool failed = false;
    try { exec_acl_uniform64(&out); }
    catch (const std::runtime_error&) { failed = true; }
    assert(failed && launches == 1 && checks == 1 && syncs == 0);
    status = ACL_SUCCESS;
    exec_acl_uniform64(&out);
    assert(launches == 2 && checks == 2 && syncs == 1);
}
""")
    binary = tmp_path / "launch"
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++14",
                    str(source), "-o", str(binary)], check=True, timeout=60)
    subprocess.run([str(binary)], check=True, timeout=10)
