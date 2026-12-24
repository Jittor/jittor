# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for ForeignAllocator atomic refcount, TempAllocator &
SharedAllocator OOM/exception safety, swap_to_disk flush/close verification,
and accelerator stream safety under use_nfef_allocator=1.
"""

import gc
import unittest

import jittor as jt
import jittor_utils
from _helpers import capability as _test_capability
from _helpers.child_process import run_child_script


_TEMP_OOM_CHILD = r'''
import jittor as jt

with jt.flag_scope(use_cuda=0):
    res = jt.code([1], "int32", [], cpu_header=r"""
#include "mem/allocator/shared_allocator.h"
#include "mem/allocator/temp_allocator.h"
#include "mem/allocator.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>

struct OomHookTestAllocator : jittor::Allocator {
    std::atomic<int> alloc_calls{0};
    std::atomic<int> free_calls{0};
    std::atomic<int> fail_on_call{-1};
    const char* name() const override { return "oom_hook_test"; }
    void* alloc(size_t size, size_t& allocation) override {
        int call = alloc_calls.fetch_add(1, std::memory_order_relaxed);
        int fail_idx = fail_on_call.load(std::memory_order_acquire);
        if (fail_idx == -2 || call == fail_idx) {
            throw std::runtime_error("simulated OOM");
        }
        void* p = std::malloc(size ? size : 1);
        CHECK(p != nullptr);
        allocation = reinterpret_cast<size_t>(p);
        return p;
    }
    void free(void* ptr, size_t size, const size_t& allocation) override {
        (void)size;
        (void)allocation;
        free_calls.fetch_add(1, std::memory_order_relaxed);
        std::free(ptr);
    }
};

static std::mutex g_hook_mu;
static jittor::Allocator* g_test_wrapped_alloc = nullptr;
static size_t g_worker_alloc_bytes = 512;
static std::atomic<int> g_worker_entered{0};

static void test_temp_gc_hook() {
    jittor::Allocator* target = nullptr;
    size_t sz = 0;
    {
        std::lock_guard<std::mutex> lk(g_hook_mu);
        target = g_test_wrapped_alloc;
        g_test_wrapped_alloc = nullptr;
        sz = g_worker_alloc_bytes;
    }
    if (!target) return;
    // Simulate a worker thread calling SharedAllocator(TempAllocator)::alloc/free
    // while the main thread is inside gc_all(). Holding either SharedAllocator::mutex
    // or TempAllocator::mutex across gc_all() would deadlock here.
    std::thread worker([target, sz]() {
        size_t id = 0;
        void* p = target->alloc(sz, id);
        CHECK(p != nullptr);
        target->free(p, sz, id);
        g_worker_entered.store(1, std::memory_order_release);
    });
    worker.join();
}

struct HookScope {
    HookScope(jittor::Allocator* a, size_t worker_bytes) {
        std::lock_guard<std::mutex> lk(g_hook_mu);
        g_test_wrapped_alloc = a;
        g_worker_alloc_bytes = worker_bytes;
        g_worker_entered.store(0, std::memory_order_release);
    }
    ~HookScope() {
        std::lock_guard<std::mutex> lk(g_hook_mu);
        g_test_wrapped_alloc = nullptr;
    }
};

struct TempRegistryCleanup {
    jittor::TempAllocator* ta;
    ~TempRegistryCleanup() {
        auto& v = jittor::TempAllocator::temp_allocators;
        auto it = std::find(v.begin(), v.end(), ta);
        if (it != v.end()) v.erase(it);
    }
};
""", cpu_src=r"""
        OomHookTestAllocator raw;
        jittor::TempAllocator ta(&raw, 2);
        TempRegistryCleanup reg_cleanup{&ta};
        jittor::SharedAllocator wrapped;
        wrapped.setup(&ta);
        jittor::register_pinned_gc_hook(&test_temp_gc_hook);

        // 1. OOM through real SharedAllocator -> TempAllocator stack:
        //    worker allocates/frees 512B during gc_all(); retry for 1024B
        //    must not deadlock and succeeds via underlying retry.
        raw.fail_on_call.store(0, std::memory_order_release);
        {
            HookScope hs(&wrapped, 512);
            size_t id = 0;
            void* p = wrapped.alloc(1024, id);
            CHECK(p != nullptr);
            CHECK(g_worker_entered.load(std::memory_order_acquire) == 1);
            wrapped.free(p, 1024, id);
            wrapped.gc();
        }
        CHECK(ta.used_memory == 0 && wrapped.used_memory == 0);
        CHECK(raw.free_calls.load() == raw.alloc_calls.load() - 1);

        // 2. OOM cache-recheck branch (`from_cache = true`):
        //    worker returns a 1024B block during gc_all(); retry for 1024B
        //    must consume that cached block without another underlying alloc!
        const int next_fail = raw.alloc_calls.load();
        raw.fail_on_call.store(next_fail, std::memory_order_release);
        {
            HookScope hs(&wrapped, 1024);
            size_t id = 0;
            void* p = wrapped.alloc(1024, id);
            CHECK(p != nullptr);
            CHECK(g_worker_entered.load(std::memory_order_acquire) == 1);
            // Only 2 underlying calls: the failed call + the worker's 1024B alloc.
            CHECK(raw.alloc_calls.load() == next_fail + 2);
            wrapped.free(p, 1024, id);
            wrapped.gc();
        }
        CHECK(ta.used_memory == 0 && wrapped.used_memory == 0);

        // 3. Throwing second underlying alloc leaves locks unlocked and state intact.
        raw.fail_on_call.store(-2, std::memory_order_release);
        bool retry_threw = false;
        try {
            size_t id = 0;
            wrapped.alloc(1024, id);
        } catch (...) {
            retry_threw = true;
        }
        CHECK(retry_threw);
        CHECK(ta.used_memory == 0 && wrapped.used_memory == 0);

        // 4. ID_LIMIT assertion after underlying->alloc() frees ptr without leaking.
        raw.fail_on_call.store(-1, std::memory_order_release);
        int before_alloc = raw.alloc_calls.load();
        int before_free = raw.free_calls.load();
        ta.block_ids.clear();
        ta.tot_block_id = jittor::TempAllocator::ID_LIMIT - 1;
        bool limit_threw = false;
        try {
            size_t bad_id = 0;
            wrapped.alloc(2048, bad_id);
        } catch (...) {
            limit_threw = true;
        }
        CHECK(limit_threw);
        CHECK(raw.alloc_calls.load() == before_alloc + 1);
        CHECK(raw.free_calls.load() == before_free + 1);
        CHECK(ta.used_memory == 0 && wrapped.used_memory == 0);
        out0_p[0] = 1;
""")
    assert int(res.numpy()[0]) == 1

# Also instantiate the normal global CPU TempAllocator so process teardown
# exercises static destruction order cleanly without UAF.
x = jt.ones((64,), "float32") + 1.0
x.sync()
print("TEMP_OOM_CHILD_OK")
'''


_SWAP_CHILD = r'''
import jittor as jt

with jt.flag_scope(use_cuda=0):
    res = jt.code([1], "int32", [], cpu_header=r"""
#include "core/var.h"
#include "mem/allocator/aligned_allocator.h"
#include "mem/swap.h"
#include <csignal>
#include <dirent.h>
#include <sys/resource.h>
#include <unistd.h>
namespace jittor {
extern string cache_path;
}
""", cpu_src=r"""
        struct SwapLimitGuard {
            int64 saved_limit;
            int64 saved_ts;
            struct rlimit saved_fsize;
            void (*saved_sig)(int);
            bool fsize_changed = false;
            SwapLimitGuard()
                : saved_limit(jittor::cpu_mem_limit),
                  saved_ts(jittor::swap_timestamp),
                  saved_sig(SIG_DFL) {
                CHECK(getrlimit(RLIMIT_FSIZE, &saved_fsize) == 0);
            }
            void set_zero_fsize() {
                saved_sig = std::signal(SIGXFSZ, SIG_IGN);
                struct rlimit zero_lim = saved_fsize;
                zero_lim.rlim_cur = 0;
                CHECK(setrlimit(RLIMIT_FSIZE, &zero_lim) == 0);
                fsize_changed = true;
            }
            void restore_fsize() {
                if (fsize_changed) {
                    setrlimit(RLIMIT_FSIZE, &saved_fsize);
                    std::signal(SIGXFSZ, saved_sig);
                    fsize_changed = false;
                }
            }
            ~SwapLimitGuard() {
                restore_fsize();
                jittor::cpu_mem_limit = saved_limit;
                jittor::swap_timestamp = saved_ts;
            }
        } guard;

        auto count_pid_swap_files = []() -> int {
            std::string dir_path = jittor::cache_path + "/tmp";
            std::string prefix = "swap-" + std::to_string(getpid()) + "-";
            DIR* d = opendir(dir_path.c_str());
            if (!d) return 0;
            int cnt = 0;
            while (auto* ent = readdir(d)) {
                if (std::string(ent->d_name).rfind(prefix, 0) == 0) ++cnt;
            }
            closedir(d);
            return cnt;
        };

        struct LocalCpuAlloc : jittor::Allocator {
            const char* name() const override { return "local_swap_cpu"; }
            void* alloc(size_t size, size_t& allocation) override {
                void* p = jittor::aligned_allocator.alloc(size, allocation);
                used_memory += size;
                return p;
            }
            void free(void* ptr, size_t size, const size_t& allocation) override {
                used_memory -= size;
                jittor::aligned_allocator.free(ptr, size, allocation);
            }
        } alloc;

        jittor::VarPtr v1({16}, "float32");
        jittor::VarPtr v2({16}, "float32");
        jittor::swap_timestamp = 100;
        v1->tflag = 1;
        v2->tflag = 100;

        jittor::cpu_mem_limit = 1024;
        CHECK(jittor::alloc_with_swap(v1.ptr, &alloc, false));
        float* p1 = v1->ptr<float>();
        for (int i = 0; i < 16; ++i) p1[i] = float(i + 1);
        void* orig_ptr = v1->mem_ptr;
        const int64 swap_total_before = jittor::swap_total;

        // 1. Buffered fwrite (64B < 4KiB stdio buffer) succeeds, while fflush/fclose
        //    fails with EFBIG under RLIMIT_FSIZE == 0.
        jittor::cpu_mem_limit = 64;
        guard.set_zero_fsize();
        std::string err_msg;
        try {
            jittor::alloc_with_swap(v2.ptr, &alloc, true);
        } catch (const std::exception& e) {
            err_msg = e.what();
        }
        guard.restore_fsize();
        CHECK(err_msg.find("flush/close") != std::string::npos) << "Unexpected error: " << err_msg;
        CHECK(jittor::swap_total == swap_total_before);
        CHECK(count_pid_swap_files() == 0);
        CHECK(!v1->flag(jittor::VarFlags::_is_swapped));
        CHECK(v1->mem_ptr == orig_ptr);
        for (int i = 0; i < 16; ++i) {
            CHECK(v1->ptr<float>()[i] == float(i + 1));
        }

        // 2. Successful swap-out advances swap_total by 64 and roundtrips cleanly.
        CHECK(jittor::alloc_with_swap(v2.ptr, &alloc, true));
        CHECK(jittor::swap_total == swap_total_before + 64);
        CHECK(count_pid_swap_files() == 1);
        CHECK(v1->flag(jittor::VarFlags::_is_swapped));
        CHECK(v1->mem_ptr == nullptr);
        jittor::cpu_mem_limit = 1024;
        CHECK(jittor::move_with_swap(v1.ptr, &alloc, true));
        CHECK(count_pid_swap_files() == 0);
        CHECK(!v1->flag(jittor::VarFlags::_is_swapped));
        CHECK(v1->mem_ptr != nullptr);
        for (int i = 0; i < 16; ++i) {
            CHECK(v1->ptr<float>()[i] == float(i + 1));
        }
        jittor::free_with_swap(v1.ptr);
        jittor::free_with_swap(v2.ptr);
        out0_p[0] = 1;
""")
    assert int(res.numpy()[0]) == 1
print("SWAP_CHILD_OK")
'''


class TestAllocatorAndSwapSafety(unittest.TestCase):
    def test_foreign_allocation_refcount_is_thread_safe(self):
        with jt.flag_scope(use_cuda=0):
            res = jt.code([1], "int32", [], cpu_header=r"""
#include "mem/allocator/foreign_allocator.h"
#include <atomic>
#include <thread>
#include <vector>
""", cpu_src=r"""
                // 1. High-contention share_with/free cycles while base owner stays live.
                {
                    std::atomic<int> del_calls{0};
                    int dummy = 42;
                    jittor::Allocation a;
                    jittor::make_foreign_allocation(a, &dummy, sizeof(dummy), [&]() {
                        del_calls.fetch_add(1, std::memory_order_relaxed);
                    });
                    const size_t tok = a.allocation;
                    jittor::Allocator* alloc = a.allocator;
                    std::vector<std::thread> threads;
                    for (int t = 0; t < 4; ++t) {
                        threads.emplace_back([&]() {
                            for (int i = 0; i < 50000; ++i) {
                                alloc->share_with(sizeof(dummy), tok, 0);
                                alloc->free(&dummy, sizeof(dummy), tok);
                            }
                        });
                    }
                    for (auto& th : threads) th.join();
                    CHECK(del_calls.load(std::memory_order_acquire) == 0);
                    a.allocator->free(a.ptr, a.size, a.allocation);
                    a.ptr = nullptr;
                    CHECK(del_calls.load(std::memory_order_acquire) == 1);
                }

                // 2. Concurrent final release across 4 threads (racing the 1 -> 0 drop).
                for (int round = 0; round < 200; ++round) {
                    std::atomic<int> del_calls{0};
                    int dummy = round;
                    jittor::Allocation a;
                    jittor::make_foreign_allocation(a, &dummy, sizeof(dummy), [&]() {
                        del_calls.fetch_add(1, std::memory_order_relaxed);
                    });
                    const size_t tok = a.allocation;
                    jittor::Allocator* alloc = a.allocator;
                    // Acquire 3 extra live references -> total 4 live owners.
                    for (int t = 0; t < 3; ++t) {
                        CHECK(alloc->share_with(sizeof(dummy), tok, 0));
                    }
                    a.ptr = nullptr; // transferred to the 4 releasing threads below
                    std::atomic<int> ready{0};
                    std::vector<std::thread> threads;
                    for (int t = 0; t < 4; ++t) {
                        threads.emplace_back([&]() {
                            ready.fetch_add(1, std::memory_order_acq_rel);
                            while (ready.load(std::memory_order_acquire) < 4) {}
                            alloc->free(&dummy, sizeof(dummy), tok);
                        });
                    }
                    for (auto& th : threads) th.join();
                    CHECK(del_calls.load(std::memory_order_acquire) == 1);
                }
                out0_p[0] = 1;
""")
            self.assertEqual(int(res.numpy()[0]), 1)

    def test_temp_and_shared_allocator_oom_and_exception_safety(self):
        result = run_child_script(_TEMP_OOM_CHILD, text=True, name="temp_oom", timeout=60)
        self.assertEqual(result.returncode, 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        self.assertIn("TEMP_OOM_CHILD_OK", result.stdout)

    def test_swap_to_disk_verifies_flush_close_and_roundtrips(self):
        result = run_child_script(_SWAP_CHILD, text=True, name="swap_flush", timeout=60)
        self.assertEqual(result.returncode, 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        self.assertIn("SWAP_CHILD_OK", result.stdout)

    @unittest.skipUnless(_test_capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
    def test_use_nfef_allocator_on_cuda_preserves_record_stream_safety(self):
        # Verify allocator policy selection across flag combinations.
        with jt.flag_scope(use_cuda=1, use_nfef_allocator=1, use_sfrl_allocator=1, use_stat_allocator=0):
            res = jt.code([1], "int32", [], cpu_header=r"""
#include "mem/allocator.h"
#include "mem/allocator/sfrl_allocator.h"
#include "mem/allocator/stat_allocator.h"
""", cpu_src=r"""
                jittor::Allocator* a = jittor::get_allocator(0, false);
                CHECK(a != nullptr && a->is_cuda());
                CHECK(dynamic_cast<jittor::SFRLAllocator*>(a) != nullptr)
                    << "Expected SFRLAllocator on CUDA under use_nfef_allocator=1, got " << a->name();
                // Host allocator still honors use_nfef_allocator=1.
                jittor::Allocator* h = jittor::get_allocator(-1, false);
                CHECK(h != nullptr && !h->is_cuda());
                CHECK(std::string(h->name()).find("nfef") != std::string::npos)
                    << "Expected host allocator to remain nfef, got " << h->name();
                // Explicit pinned host allocator also remains host-eligible.
                jittor::Allocator* ph = jittor::get_pinned_host_allocator();
                if (ph) {
                    CHECK(!ph->is_cuda());
                    CHECK(std::string(ph->name()).find("nfef") != std::string::npos);
                }
                out0_p[0] = 1;
""")
            self.assertEqual(int(res.numpy()[0]), 1)

        # Verify CUDA never gets NFEF under use_stat_allocator=1/2 or use_sfrl_allocator=0.
        for extra in (
            {"use_sfrl_allocator": 1, "use_stat_allocator": 1},
            {"use_sfrl_allocator": 1, "use_stat_allocator": 2},
            {"use_sfrl_allocator": 0, "use_stat_allocator": 0},
        ):
            with jt.flag_scope(use_cuda=1, use_nfef_allocator=1, **extra):
                res = jt.code([1], "int32", [], cpu_header='#include "mem/allocator.h"', cpu_src=r"""
                    jittor::Allocator* a = jittor::get_allocator(0, false);
                    CHECK(a != nullptr && a->is_cuda());
                    CHECK(std::string(a->name()).find("nfef") == std::string::npos)
                        << "CUDA allocator must not use nfef, got " << a->name();
                    out0_p[0] = 1;
""")
                self.assertEqual(int(res.numpy()[0]), 1)

        # Verify deterministic cross-stream record_stream protection under use_nfef_allocator=1
        # using a bounded native host-callback stream gate (no timing assumptions).
        stream_gate = jittor_utils.compile_module(r'''
#include "runtime/backend.h"
#include "core/var_holder.h"
#include <atomic>
#include <chrono>
#include <thread>
namespace jittor {
namespace {
std::atomic<bool> g_entered{false}, g_released{false}, g_expired{false};
void block_user_stream(void*) {
    g_entered.store(true, std::memory_order_release);
    auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!g_released.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() >= limit) {
            g_expired.store(true, std::memory_order_release);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
}
// @pyjt(start_user_stream_gate)
void start_user_stream_gate(int dev, uint64 stream_handle) {
    g_entered.store(false, std::memory_order_release);
    g_released.store(false, std::memory_order_release);
    g_expired.store(false, std::memory_order_release);
    auto& ops = backend_ops(accelerator_backend_id());
    BackendStream st{{ops.id, dev}, reinterpret_cast<void*>(stream_handle)};
    ops.host_callback(st, block_user_stream, nullptr);
    auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!g_entered.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() >= limit) {
            g_released.store(true, std::memory_order_release);
            USER_CHECK(false) << "native user-stream gate did not enter";
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
// @pyjt(release_user_stream_gate)
void release_user_stream_gate() { g_released.store(true, std::memory_order_release); }
// @pyjt(user_stream_gate_expired)
bool user_stream_gate_expired() { return g_expired.load(std::memory_order_acquire); }
// @pyjt(var_mem_ptr_nosync)
uint64 var_mem_ptr_nosync(VarHolder* h) {
    return (h && h->var && h->var->mem_ptr)
        ? reinterpret_cast<uint64>(h->var->mem_ptr) : 0;
}
}''', jt.compiler.cc_flags)

        with jt.flag_scope(use_cuda=1, use_nfef_allocator=1, use_sfrl_allocator=1, use_stat_allocator=0):
            n = 1024 * 1024
            # Pre-warm two n-element blocks in SFRL plus both kernels so allocating `z`
            # while `x` is quarantined in `pending_event_blocks` hits the second cached
            # block directly instead of triggering an empty-pool trim device sync.
            warm_1 = (jt.ones((n,), "float32") + 0.0).sync()
            warm_2 = (jt.ones((n,), "float32") * 99.0).sync()
            dev = int(warm_1.device_id)
            warm_y = (warm_1 + 1.0).sum()
            warm_y.sync()
            del warm_1, warm_2, warm_y
            jt.sync_all(True)

            s_handle = int(jt.core._cuda_user_stream_create(dev))
            try:
                x = (jt.ones((n,), "float32") + 0.0).sync()
                x_addr = x._storage_address
                prev = int(jt.core._cuda_user_stream_get_current(dev))
                self.assertTrue(
                    jt.core._cuda_user_stream_wait_stream(dev, s_handle, dev, prev)
                )
                stream_gate.start_user_stream_gate(dev, s_handle)
                try:
                    jt.core._cuda_user_stream_set_current(dev, s_handle)
                    try:
                        y = (x + 1.0).sum()
                        jt.sync([y], False)
                    finally:
                        jt.core._cuda_user_stream_set_current(dev, prev)
                    jt.core._cuda_record_var_stream(x, s_handle)
                    del x
                    gc.collect()
                    # Gate guarantees consumer stream is still in flight here.
                    self.assertFalse(bool(jt.core._cuda_user_stream_query(dev, s_handle)))
                    z = (jt.ones((n,), "float32") * 99.0).sync(False, False)
                    # Read z's device pointer without triggering device-wide sync
                    # (Var._storage_address calls sync(true, false) -> device sync).
                    z_addr = int(stream_gate.var_mem_ptr_nosync(z))
                    self.assertGreater(z_addr, 0)
                    # While consumer stream s_handle is gated, SFRL MUST NOT recycle x_addr.
                    self.assertNotEqual(z_addr, x_addr)
                    self.assertFalse(bool(jt.core._cuda_user_stream_query(dev, s_handle)))
                    self.assertFalse(bool(stream_gate.user_stream_gate_expired()))
                finally:
                    stream_gate.release_user_stream_gate()
                    jt.core._cuda_user_stream_synchronize(dev, s_handle)
                self.assertFalse(bool(stream_gate.user_stream_gate_expired()))
                self.assertAlmostEqual(float(y.item()), float(2 * n), delta=1.0)
                del z, y
            finally:
                jt.core._cuda_user_stream_destroy(dev, s_handle)


    def test_stat_allocator_concurrent_shared_alloc_free_counts_exact(self):
        """SharedAllocator unlocks around underlying alloc/free; StatAllocator writers and readers must stay synchronized."""
        with jt.flag_scope(use_cuda=0, use_stat_allocator=2, use_sfrl_allocator=1, use_nfef_allocator=0):
            py_ac_before = int(jt.flags.stat_allocator_total_alloc_call)
            py_ab_before = int(jt.flags.stat_allocator_total_alloc_byte)
            py_fc_before = int(jt.flags.stat_allocator_total_free_call)
            py_fb_before = int(jt.flags.stat_allocator_total_free_byte)
            res = jt.code([5], "int64", [], cpu_header=r"""
#include <atomic>
#include <thread>
#include <vector>
#include "mem/allocator.h"
#include "mem/allocator/shared_allocator.h"
#include "mem/allocator/stat_allocator.h"
""", cpu_src=r"""
                jittor::Allocator* alloc = jittor::get_allocator(-1, false);
                CHECK(alloc != nullptr);
                CHECK(dynamic_cast<jittor::SharedAllocator*>(alloc) != nullptr)
                    << "Expected SharedAllocator wrapping StatAllocator under use_stat_allocator=2, got "
                    << alloc->name();
                constexpr int kThreads = 8;
                constexpr int kIters = 10000;
                constexpr size_t kBytes = 64;
                size_t ac0 = 0, ab0 = 0, fc0 = 0, fb0 = 0;
                jittor::get_stat_allocator_stats(ac0, ab0, fc0, fb0);
                std::atomic<int> ready{0};
                std::atomic<bool> go{false};
                std::atomic<bool> done{false};
                std::atomic<int64_t> snapshots{0};
                std::thread reader([&]() {
                    size_t prev_ac = ac0, prev_ab = ab0, prev_fc = fc0, prev_fb = fb0;
                    while (!done.load(std::memory_order_acquire)) {
                        size_t ac = 0, ab = 0, fc = 0, fb = 0;
                        jittor::get_stat_allocator_stats(ac, ab, fc, fb);
                        CHECK(ac >= prev_ac && ab >= prev_ab && fc >= prev_fc && fb >= prev_fb);
                        CHECK(ac - ac0 >= fc - fc0);
                        CHECK(ab - ab0 >= fb - fb0);
                        // Also exercise the single-field getters used by generated Python bindings.
                        CHECK(jittor::get_stat_allocator_total_alloc_call() >= ac);
                        CHECK(jittor::get_stat_allocator_total_alloc_byte() >= ab);
                        CHECK(jittor::get_stat_allocator_total_free_call() >= fc);
                        CHECK(jittor::get_stat_allocator_total_free_byte() >= fb);
                        prev_ac = ac; prev_ab = ab; prev_fc = fc; prev_fb = fb;
                        snapshots.fetch_add(1, std::memory_order_relaxed);
                    }
                });
                std::vector<std::thread> workers;
                workers.reserve(kThreads);
                for (int t = 0; t < kThreads; ++t) {
                    workers.emplace_back([&]() {
                        ready.fetch_add(1, std::memory_order_acq_rel);
                        while (!go.load(std::memory_order_acquire)) {}
                        for (int i = 0; i < kIters; ++i) {
                            size_t tok = 0;
                            void* p = alloc->alloc(kBytes, tok);
                            CHECK(p != nullptr);
                            alloc->free(p, kBytes, tok);
                        }
                    });
                }
                while (ready.load(std::memory_order_acquire) < kThreads) {}
                go.store(true, std::memory_order_release);
                for (auto& w : workers) w.join();
                done.store(true, std::memory_order_release);
                reader.join();
                size_t ac1 = 0, ab1 = 0, fc1 = 0, fb1 = 0;
                jittor::get_stat_allocator_stats(ac1, ab1, fc1, fb1);
                out0_p[0] = (int64_t)(ac1 - ac0);
                out0_p[1] = (int64_t)(ab1 - ab0);
                out0_p[2] = (int64_t)(fc1 - fc0);
                out0_p[3] = (int64_t)(fb1 - fb0);
                out0_p[4] = snapshots.load(std::memory_order_relaxed);
""").numpy()
            expected_calls = 8 * 10000
            expected_bytes = expected_calls * 64
            self.assertEqual(int(res[0]), expected_calls)
            self.assertEqual(int(res[1]), expected_bytes)
            self.assertEqual(int(res[2]), expected_calls)
            self.assertEqual(int(res[3]), expected_bytes)
            self.assertGreater(int(res[4]), 0)
            self.assertGreaterEqual(int(jt.flags.stat_allocator_total_alloc_call) - py_ac_before, expected_calls)
            self.assertGreaterEqual(int(jt.flags.stat_allocator_total_alloc_byte) - py_ab_before, expected_bytes)
            self.assertGreaterEqual(int(jt.flags.stat_allocator_total_free_call) - py_fc_before, expected_calls)
            self.assertGreaterEqual(int(jt.flags.stat_allocator_total_free_byte) - py_fb_before, expected_bytes)

if __name__ == "__main__":
    unittest.main()
