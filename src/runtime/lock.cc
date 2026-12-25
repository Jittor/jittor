// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers:
//     Wenyang Zhou <576825820@qq.com>
//     Dun Liang <randonlang@gmail.com>
//
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/gil.h"
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#include <fileapi.h>
#include <process.h>
#include <io.h>
#define getpid _getpid
#define open _open
#else
#include <unistd.h>
#include <sys/file.h>
#include <pthread.h>
#endif
#include <fcntl.h>
#include <errno.h>
#include <string.h>
#include <stdlib.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <thread>
#include <mutex>

#include "runtime/lock.h"

namespace jittor {

// The descriptor is opened by jittor_utils/lock.py and handed over here, so
// that both languages hold one lock of one kind on one open file description.
//
// This used to be a second open() of the same path plus fcntl(F_SETLKW), a
// POSIX record lock. On Linux a record lock and the flock() the Python side
// takes are independent lock families: neither excludes the other, so both
// sides could be "holding jittor.lock" at once and compile into the same cache
// directory. Record locks also have the rule that closing *any* descriptor for
// the file releases all of the process's record locks on it, which meant a
// Python lock object being garbage-collected quietly released this one.
#ifdef _WIN32
static HANDLE lock_handle = INVALID_HANDLE_VALUE;
#endif
static int lock_fd = -1;
#ifndef _WIN32
static int lock_rebind_required = 0;
// The outermost acquisition and release are serialized by guard_acquiring
// and guard_mutex. Nested guards never update these times.
using LockClock = std::chrono::steady_clock;
static LockClock::time_point lock_acquired, lock_released;
#endif
std::atomic<int> _has_lock{0};

// Fork children need an independent flock open-file description and must not
// inherit a reentrant build-lock scope from the parent process.
static std::mutex guard_mutex;
static std::condition_variable guard_cv;
static int guard_depth = 0;
static bool guard_acquiring = false;

#ifndef _WIN32
static void lock_before_fork() {
    guard_mutex.lock();
}

static void lock_after_fork_parent() {
    guard_mutex.unlock();
}

static void lock_after_fork_child() {
    guard_depth = 0;
    guard_acquiring = false;
    _has_lock.store(0, std::memory_order_release);
    lock_rebind_required = 1;
    guard_mutex.unlock();
}

static bool lock_atfork_registered = false;

static void register_lock_atfork_handlers() {
    if (lock_atfork_registered) return;
    int result = pthread_atfork(
        lock_before_fork, lock_after_fork_parent, lock_after_fork_child);
    ASSERT(result == 0);
    lock_atfork_registered = true;
}
#endif

DEFINE_FLAG(bool, disable_lock, 0, "Disable file lock");

static double env_seconds(const char* name, double _default) {
    const char* v = getenv(name);
    if (!v || !v[0]) return _default;
    char* end = nullptr;
    double parsed = strtod(v, &end);
    if (end == v) {
        LOGw << name << "=" << v << "is not a number, using" << _default;
        return _default;
    }
    return parsed;
}

// Keep these in sync with jittor_utils/lock.py, which documents them.
static double lock_timeout() {
    static double v = env_seconds("JT_LOCK_TIMEOUT", 1800.0);
    return v;
}
static double lock_report_after() {
    static double v = env_seconds("JT_LOCK_REPORT_AFTER", 30.0);
    return v;
}

static string self_cmdline() {
    string cmd;
#ifndef _WIN32
    FILE* f = fopen("/proc/self/cmdline", "rb");
    if (f) {
        char buf[512];
        size_t n = fread(buf, 1, sizeof(buf), f);
        fclose(f);
        for (size_t i=0; i<n; i++)
            cmd += buf[i] ? buf[i] : ' ';
    }
#endif
    return cmd;
}

// Same JSON record shape the Python side writes, so either can read the other's.
static void write_holder() {
#ifndef _WIN32
    if (lock_fd < 0) return;
    auto now = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    string record = string("{\"pid\": ") + std::to_string(getpid())
        + ", \"time\": " + std::to_string((int64)now)
        + ", \"cmd\": \"" + self_cmdline() + "\"}\n";
    if (ftruncate(lock_fd, 0) != 0) return;
    ssize_t written = pwrite(lock_fd, record.c_str(), record.size(), 0);
    (void)written;
#endif
}

static string describe_holder() {
#ifndef _WIN32
    if (lock_fd < 0) return "holder unknown";
    char buf[4096];
    ssize_t n = pread(lock_fd, buf, sizeof(buf)-1, 0);
    if (n <= 0) return "holder unknown (no record was written)";
    buf[n] = 0;
    return string("holder record: ") + buf;
#else
    return "holder unknown";
#endif
}

void set_lock_fd(int64 fd, bool has_lock) {
#ifdef _WIN32
    lock_handle = (HANDLE)fd;
#else
    ASSERT(fd >= 0);
    ASSERT(fcntl((int)fd, F_GETFD) != -1) << "cannot bind an invalid build lock fd";
    register_lock_atfork_handlers();
    lock_fd = (int)fd;
    lock_rebind_required = 0;
    lock_acquired = lock_released = LockClock::now();
#endif
    _has_lock.store(has_lock ? 1 : 0, std::memory_order_release);
    LOGv << "SHARE LOCK fd:" << fd << "has_lock:" << _has_lock.load(std::memory_order_acquire)
         << "Pid:" << getpid();
}

double build_lock_retry_delay(double waited, double timeout) {
    // Match the Python bootstrap lock. A fixed 500 ms sleep can repeatedly
    // miss the short handoffs between builds in a shared cache.
    double delay = (std::min)(0.05, 0.002 + 0.001 * waited);
    if (timeout > 0)
        delay = (std::min)(delay, (std::max)(0.0, timeout - waited));
    return delay;
}

double build_lock_reentry_delay(double held, double idle) {
    // Don't let one process immediately reclaim a busy cache after each
    // build. Leave a window for polling waiters only on rapid re-entry.
    // Short critical sections (e.g. cache hits) don't incur this delay.
    if (held < 0.01) return 0.0;
    return (std::max)(0.0, (std::min)(0.003, held * 0.02) - idle);
}

void lock() {
    if (disable_lock) return;
#ifdef _WIN32
    ASSERT(lock_handle != INVALID_HANDLE_VALUE);
    OVERLAPPED offset = {0, 0, 0, 0, NULL};
    ASSERT(LockFileEx(lock_handle, 2, 0, -0x10000, 0, &offset));
#else
    ASSERT(!lock_rebind_required)
        << "POSIX build lock must be rebound in the fork child before use";
    ASSERT(lock_fd >= 0);
    auto start = LockClock::now();
    double pause = build_lock_reentry_delay(
        std::chrono::duration<double>(lock_released - lock_acquired).count(),
        std::chrono::duration<double>(start - lock_released).count());
    // Sleep outside both locks. Never spend the whole timeout on a handoff.
    if (pause > 0 && (lock_timeout() <= 0 || pause < lock_timeout()))
        std::this_thread::sleep_for(std::chrono::duration<double>(pause));
    bool reported = false;
    while (1) {
        if (flock(lock_fd, LOCK_EX | LOCK_NB) == 0) break;
        if (errno != EWOULDBLOCK && errno != EINTR)
            LOGf << "could not lock the build lock:" << strerror(errno)
                 << ". Set JT_BUILD_DISABLE_LOCK=1 to build without it (unsafe if"
                 << "anything else builds into the same cache).";
        double waited = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        if (!reported && waited >= lock_report_after()) {
            LOGw << "waiting for the build lock," << describe_holder();
            reported = true;
        }
        if (lock_timeout() > 0 && waited >= lock_timeout())
            LOGf << "timed out after" << waited
                 << "s waiting for the build lock," << describe_holder()
                 << ". Raise JT_LOCK_TIMEOUT (0 waits forever) if a cold"
                 << "build really takes this long.";
        std::this_thread::sleep_for(std::chrono::duration<double>(
            build_lock_retry_delay(waited, lock_timeout())));
    }
    lock_acquired = LockClock::now();
    write_holder();
#endif
    _has_lock.store(1, std::memory_order_release);
    LOGvv << "LOCK Pid:" << getpid();
}

void unlock() {
    if (disable_lock) return;
#ifdef _WIN32
    ASSERT(lock_handle != INVALID_HANDLE_VALUE);
    OVERLAPPED offset = {0, 0, 0, 0, NULL};
    ASSERT(UnlockFileEx(lock_handle, 0, -0x10000, 0, &offset));
#else
    ASSERT(lock_fd >= 0);
    ASSERT(flock(lock_fd, LOCK_UN) == 0);
    lock_released = LockClock::now();
#endif
    _has_lock.store(0, std::memory_order_release);
    LOGvv << "UNLOCK Pid:" << getpid();
}

bool build_lock_enter() {
    GILReleaseScope gil_release;
    std::unique_lock<std::mutex> hold(guard_mutex);
    while (guard_acquiring)
        guard_cv.wait(hold);
    // Another guard in this process already took it: join that hold rather
    // than flock() a second time, so that the release is the last one out.
    if (guard_depth) {
        guard_depth++;
        return true;
    }
    // Held by the Python side (import runs inside lock_scope). Not ours to
    // release, so do not count it and do not unlock on the way out.
    if (_has_lock.load(std::memory_order_acquire)) return false;
    // Release guard_mutex while polling flock() so concurrent fork()/popen()
    // calls (whose pthread_atfork prepare handler locks guard_mutex) cannot
    // stall or deadlock behind a cross-process build lock wait.
    guard_acquiring = true;
    hold.unlock();
    try {
        lock();
    } catch (...) {
        hold.lock();
        guard_acquiring = false;
        guard_cv.notify_all();
        throw;
    }
    hold.lock();
    guard_acquiring = false;
    guard_depth = 1;
    guard_cv.notify_all();
    return true;
}

void build_lock_leave() {
    std::lock_guard<std::mutex> hold(guard_mutex);
    if (--guard_depth == 0) unlock();
}

void lock_acquire() {
    GILReleaseScope gil_release;
    std::unique_lock<std::mutex> hold(guard_mutex);
    while (guard_acquiring)
        guard_cv.wait(hold);
    if (_has_lock.load(std::memory_order_acquire)) return;
    guard_acquiring = true;
    hold.unlock();
    try {
        lock();
    } catch (...) {
        hold.lock();
        guard_acquiring = false;
        guard_cv.notify_all();
        throw;
    }
    hold.lock();
    guard_acquiring = false;
    guard_cv.notify_all();
}

void lock_release() {
    GILReleaseScope gil_release;
    std::unique_lock<std::mutex> hold(guard_mutex);
    while (guard_acquiring)
        guard_cv.wait(hold);
    if (!_has_lock.load(std::memory_order_acquire) || guard_depth > 0) return;
    unlock();
}

bool lock_is_held() {
    return _has_lock.load(std::memory_order_acquire) != 0;
}

} // jittor
