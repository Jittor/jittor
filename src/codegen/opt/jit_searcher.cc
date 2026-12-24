// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <chrono>
#include <cmath>
#include <limits>
#include <algorithm>
#include <functional>
#include "codegen/opt/jit_searcher.h"
#include "codegen/opt/pass_manager.h"
#include "codegen/jit_compiler.h"
#include "core/fused_op.h"
#include "runtime/backend.h"

namespace jittor {

DEFINE_FLAG(int, jit_search_kernel, 0, "Jit search for the fastest kernel.");
DEFINE_FLAG(int, jit_search_warmup, 2,
    "Untimed runs of a candidate kernel before the jit kernel search starts "
    "timing it, so the measurement is not paying for cold caches. Negative values mean no warmup.");
DEFINE_FLAG(int, jit_search_rerun, 10,
    "Timed runs of a candidate kernel per measurement. The search keeps the "
    "minimum, so a higher value costs proportionally more search time and is "
    "less sensitive to other load on the machine. At least one run is timed.");
DEFINE_FLAG(int, jit_search_timeout, 0,
    "Wall-clock budget in seconds for the jit kernel search, 0 means no limit. "
    "The search compiles and times one kernel per combination of the tuner's "
    "candidates, so the cost is the product of the per-key choice counts.");
DEFINE_FLAG(int, jit_search_max_candidates, 1024,
    "Upper bound on the number of candidate combinations a tuner may offer to "
    "the jit kernel search.");

Searcher::Searcher(OpCompiler* oc) : oc(oc) {
    reset();
}

// number of combinations the dfs below would enumerate
static int64_t total_candidates(const loop_option_candidates_t& candidates,
                               const vector<string>& names) {
    int64_t n = 1;
    for (auto& name : names) {
        auto sz = (int64_t)candidates.at(name).size();
        if (!sz) return 0;
        if (n > (int64_t)1e15 / sz) return (int64_t)1e15;
        n *= sz;
    }
    return n;
}

int64_t Searcher::get_time_of_current_choices() {
    JK& jk = get_jk();
    auto* op = oc->op;
    // generate jit_key
    op->update_jit_key();
    string jit_key = jk.to_cstring();
    // generate src
    PassManager pm(oc);
    pm.run_passes();
    string src = pm.all.to_string();
    // compile
    auto jit_entry = oc->compile(jit_key, src);
    const int warmup = std::max(0, jit_search_warmup);
    const int reruns = std::max(1, jit_search_rerun);
    for (int i = 0; i < warmup; ++i) jit_entry(op);

    // Keep the fastest single run in ns so a stall cannot decide the winner.
    int64_t best_ns = std::numeric_limits<int64_t>::max();
    if (op->executes_on_accelerator()) {
        // The executor has selected the target device and entered any stream
        // relay needed by generated kernels. The start event follows warmup.
        const auto& ops = backend_ops(op->execution_backend());
        const Device device{ops.id, ops.current_device()};
        const auto stream = backend_stream(device, BackendStreamKind::Compute);
        struct TimingEvent {
            BackendEvent event;
            explicit TimingEvent(Device device) : event(backend_event(device, true)) {}
            TimingEvent(const TimingEvent&) = delete;
            TimingEvent& operator=(const TimingEvent&) = delete;
            ~TimingEvent() noexcept {
                try {
                    backend_ops(event.device.backend).event_destroy(event);
                } catch (const std::exception& error) {
                    LOGe << "JIT timing event cleanup failed:" << error.what();
                }
            }
        };
        TimingEvent start(device), stop(device);
        for (int i = 0; i < reruns; ++i) {
            ops.event_record(start.event, stream);
            jit_entry(op);
            ops.event_record(stop.event, stream);
            ops.event_synchronize(stop.event);
            double ms = static_cast<double>(ops.event_elapsed(start.event, stop.event));
            if (std::isfinite(ms) && ms >= 0.0) {
                double ns_f = std::min(ms * 1e6, static_cast<double>(std::numeric_limits<int64_t>::max() / 2));
                best_ns = std::min(best_ns, static_cast<int64_t>(ns_f));
            }
        }
    } else {
        for (int i = 0; i < reruns; ++i) {
            auto start = std::chrono::steady_clock::now();
            jit_entry(op);
            auto elapsed = std::chrono::steady_clock::now() - start;
            int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
            best_ns = std::min(best_ns, ns - 25); // function call overhead
        }
    }
    if (best_ns == std::numeric_limits<int64_t>::max()) return 1;
    return std::max<int64_t>(1, best_ns);
}

void Searcher::reset() {
    // Wall-clock budget for one search. The field existed and was set to
    // "never" but nothing read it, so a tuner offering a large candidate space
    // (ReorderTuner's used to be N! combinations) turned the first execution of
    // an op into an unbounded compile loop with no way to stop it.
    timeout = jit_search_timeout > 0
        ? (int64_t)jit_search_timeout * 1000000000ll
        : std::numeric_limits<int64_t>::max();
    best_time = 1ll<<62;
}

bool Searcher::search(const loop_option_candidates_t& candidates) {
    FusedOp* op = oc->op;
    auto& choices = op->get_loop_options_tuned();

    LOGvv << "Available candidates:" << candidates;
    
    // search best choices
    vector<string> names;
    for (auto& kv : candidates) {
        if (op->loop_options_origin->count(kv.first)) continue;
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());
    auto search_start = std::chrono::steady_clock::now();
    int tried = 0, stopped_at = 0;
    std::function<void(int)> dfs = [&](int i) {
        if (stopped_at) return;
        if (i == (int)names.size()) {
            tried++;
            auto time = get_time_of_current_choices();
            if (time < best_time) {
                best_time = time;
                best_choices = choices;
            }
            LOGvvv << "Choices(">> time/1.0e6 >> "ms, best " >> best_time/1.0e6 >> ")" << choices;
            auto elapsed = (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - search_start).count();
            if (elapsed > timeout)
                stopped_at = tried;
            return;
        }
        for (int j : candidates.at(names[i])) {
            choices[names[i]] = j;
            dfs(i+1);
        }
    };
    if (names.size()) {
        LOGvv << "DFS search names:" << names;
        dfs(0);
    }
    
    if (stopped_at)
        LOGw << "Jit kernel search stopped after" << stopped_at
            << "of" << total_candidates(candidates, names)
            << "candidate(s): the" << jit_search_timeout
            << "second budget (flag jit_search_timeout) ran out."
            << "The best candidate found so far is used.";
    if (best_time == (1ll<<62)) return false;
    LOGvv << "Best choices(" >> best_time/1.0e6 >> "ms" >>"):" << best_choices;
    choices = best_choices;
    op->update_jit_key();
    return true;
}

}