// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "runtime/profiler/cache_info.h"
#include "codegen/op_compiler.h"
#include "utils/cstr.h"
#include "type/nano_vector.h"

namespace jittor {

// @pyjt(profiler)
// @attrs(submodule)
struct Profiler {
    struct Info {
        uint64_t count;
        // time in us
        uint64_t time_max, time_min, time_total;
        // thoughtput in byte
        uint64_t in_total, out_total;
        // compute thoughtput in ops
        uint64_t compute_total;
        // peek time use memcopy
        uint64_t peek_time_total;
        // cache test info
        unique_ptr<CacheInfo> cache_info;
        cstr stack_info;
        unordered_map<NanoVector, pair<uint64, uint64>> shapes;

        void update(int c, uint64_t t, uint64_t in, uint64_t out, uint64_t comp) {
            if (c < 0) c = 0;
            if (c > 30) c = 30;
            count += 1ULL << c;
            time_max = std::max(time_max, t >> c);
            time_min = std::min(time_min, t >> c);
            time_total += t;
            in_total += in << c;
            out_total += out << c;
            compute_total += comp << c;
        }
    };
    // @pyjt(start)
    static void start(int64 warmup=0, int64 rerun=0);
    // @pyjt(stop)
    static void stop();
    /** report a table, first element is header of the table */
    // @pyjt(report)
    static vector<vector<string>> report(const string& sort_key="TotalTime");
    static vector<vector<string>> report_cache(const string& sort_key="TotalTime");
    
    static void record_and_run(
        jit_op_entry_t jit_entry,
        Op* op,
        const char* jit_key
    );
    
    int64_t warmup=0, rerun=0;
    unordered_map<string, Info> records;
    int64 relay_extra_cost;
    FusedOp* relay_fop;

    struct MarkInfo {
        uint64_t count, time_total;
    };
    unordered_map<string, Info> marks;

    ~Profiler();
};

EXTERN_LIB Profiler profiler;

DECLARE_FLAG(int, profiler_enable);

// Opt in only for precompiled kernels that can safely run more than once.
// In particular, never replay arbitrary stateful native callbacks as warmup.
template <class Kernel>
inline void run_profiled_native(Kernel* op) {
    if (!profiler_enable) {
        op->run_kernel();
        return;
    }
    const string key = string("native:") + op->name();
    Profiler::record_and_run([](Op* value) {
        static_cast<Kernel*>(value)->run_kernel();
    }, op, key.c_str());
}

} // jittor