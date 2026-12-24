"""The async worker can fork in a vendor callback, while callers still drain it."""

import os
import sys
import unittest

from _helpers.child_process import run_python_child


_PROBE = r"""import sys

import jittor as jt
import jittor_utils

probes = jittor_utils.compile_module(r'''
#include "bindings/pyjt/py_converter.h"
#include "runtime/async_exec.h"

#include <atomic>
#include <cerrno>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

namespace jittor {
namespace {
void expect_fork_child_success(pid_t child) {
    if (child < 0) throw std::runtime_error("fork failed");
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("fork child did not observe the expected worker state");
}
}

// @pyjt(check_worker_fork)
bool check_worker_fork() {
    async_exec_wait();
    if (!async_exec_placed()) return false;
    const auto batches = async_exec_batches();
    async_exec_submit([] {
        if (!on_async_worker()) throw std::runtime_error("expected the async worker");
        pid_t child;
        {
            // Match the graph-lock boundary around an ACL vendor callback.
            GraphLockSuspend suspend;
            child = fork();
            if (child == 0) _exit(on_async_worker() ? 1 : 0);
        }
        expect_fork_child_success(child);
        if (!on_async_worker()) throw std::runtime_error("parent worker state changed");
    });
    async_exec_wait();
    async_exec_submit([] {
        if (!on_async_worker()) throw std::runtime_error("worker failed to resume");
    });
    async_exec_wait();
    if (async_exec_batches() != batches + 2)
        throw std::runtime_error("the original worker did not complete both jobs");
    return true;
}

// @pyjt(check_caller_fork)
bool check_caller_fork() {
    async_exec_wait();
    if (!async_exec_placed()) return false;
    if (!PyGILState_Check() || on_async_worker())
        throw std::runtime_error("expected the calling Python thread with the GIL");
    std::atomic<bool> completed{false};
    async_exec_submit([&] {
        GraphLockSuspend suspend;
        // The caller still owns the GIL. Its prepare handler must let the
        // worker run before fork snapshots the completed flag in the child.
        const auto gil = PyGILState_Ensure();
        completed.store(true, std::memory_order_release);
        PyGILState_Release(gil);
    });
    const pid_t child = fork();
    if (child == 0)
        _exit(!on_async_worker() && completed.load(std::memory_order_acquire) ? 0 : 1);
    async_exec_wait();
    expect_fork_child_success(child);
    return true;
}
}
''', jt.compiler.cc_flags)

if getattr(probes, sys.argv[1])():
    print('ASYNC_FORK_OK')
else:
    print('ASYNC_FORK_PLACEMENT_SKIP')
"""


@unittest.skipUnless(sys.platform.startswith('linux') and hasattr(os, 'sched_setaffinity'),
                     'environment prerequisite: Linux CPU affinity')
class TestAsyncWorkerFork(unittest.TestCase):
    def _run_probe(self, probe):
        result = run_python_child(['-c', _PROBE, probe], without_torch_mode=True,
                                  merge_stderr=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stdout)
        if 'ASYNC_FORK_PLACEMENT_SKIP' in result.stdout.splitlines():
            self.skipTest('environment prerequisite: two allowed CPUs sharing L3')
        self.assertIn('ASYNC_FORK_OK', result.stdout.splitlines())

    def test_worker_can_fork_and_child_is_not_a_worker(self):
        self._run_probe('check_worker_fork')

    def test_caller_fork_drains_a_batch_before_child_starts(self):
        self._run_probe('check_caller_fork')
