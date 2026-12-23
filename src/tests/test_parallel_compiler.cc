// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <limits>
#ifdef __linux__
#include <sched.h>
#endif

#include "core/parallel_compiler.h"
#include "runtime/lock.h"

namespace jittor {

JIT_TEST(parallel_compiler_worker_limits) {
    ASSERTop(parse_parallel_compile_cpu_max("max 100000"),==,
        std::numeric_limits<int>::max());
    ASSERTop(parse_parallel_compile_cpu_max("200000 100000"),==,2);
    ASSERTop(parse_parallel_compile_cpu_max("150000 100000"),==,2);
    ASSERTop(parse_parallel_compile_cpu_max("50000 100000"),==,1);
    ASSERTop(parse_parallel_compile_cpu_max("invalid 100000"),==,
        std::numeric_limits<int>::max());

    int workers = parallel_compile_worker_count(128);
    ASSERTop(workers,>=,1);
    ASSERTop(workers,<=,128);
#ifdef __linux__
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CHECKop(sched_getaffinity(0, sizeof(affinity), &affinity),==,0);
    ASSERTop(workers,<=,CPU_COUNT(&affinity));
#endif
}

JIT_TEST(build_lock_short_handoff) {
    // Simulate one free interval between two builds. A virtual clock keeps
    // host load and timer resolution out of the regression.
    double elapsed = 0;
    while (elapsed < 1.11) {
        double delay = build_lock_retry_delay(elapsed, 2.0);
        ASSERTop(delay,>,0.0);
        elapsed += delay;
    }
    ASSERTop(elapsed,<,1.12);
    ASSERTop(build_lock_retry_delay(1.999, 2.0),==,2.0 - 1.999);
    ASSERTop(build_lock_retry_delay(2.0, 2.0),==,0.0);
    ASSERTop(build_lock_retry_delay(120.0, 0.0),>,0.0);
    ASSERTop(build_lock_retry_delay(120.0, 0.0),<=,0.05);
}

JIT_TEST(build_lock_reentry) {
    // A process that finished a long build must leave a window wider
    // than the first retry. Elapsed idle time counts towards that window.
    double gap = build_lock_reentry_delay(0.2, 0.0);
    ASSERTop(gap,>,build_lock_retry_delay(0.0, 0.0));
    ASSERTop(gap,<=,0.003);
    ASSERTop(build_lock_reentry_delay(0.2, 0.001),==,gap - 0.001);
    ASSERTop(build_lock_reentry_delay(0.2, gap),==,0.0);
    ASSERTop(build_lock_reentry_delay(12.0, 0.1),==,0.0);
    ASSERTop(build_lock_reentry_delay(0.05, 0.0),<=,0.05 * 0.02);
    ASSERTop(build_lock_reentry_delay(0.001, 0.0),==,0.0);
}

} // namespace jittor
