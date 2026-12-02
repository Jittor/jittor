// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/memory_profiler.h"
#include "core/graph.h"
#include "core/var_holder.h"
#include "core/var.h"
#include "mem/allocator/sfrl_allocator.h"
#include <iomanip>
#include <algorithm>
#include <sstream>
#include "bindings/pybind/py_var_tracer.h"

namespace jittor {

//TODO reuse from mem_info.cc
struct FloatOutput_ {
    double value;
    string scale;
    int base;
    string suffix;
    int p=4;
};

inline std::ostream& operator<<(std::ostream& os, const FloatOutput_& o) {
    int w = 8;
    os << std::setw(w-2-o.suffix.size());
    os << std::setprecision(o.p);
    uint i=0;
    double k = o.value;
    for (; i+1<o.scale.size(); i++) {
        if (k<o.base) break;
        k /= o.base;
    }
    os << k << o.scale[i];
    return os << o.suffix;
}

MemoryProfiler memory_profiler;
DEFINE_FLAG_WITH_SETTER(int, profile_memory_enable, 0, "Enable memory profiler.");

// Turning the profiler on starts a new record. It used to keep the previous
// session's high-water mark and live-var list, so a second session -- say one
// with `trace_py_var` on, to get call sites -- reported the first session's
// peak with the first session's (stack-less) vars, and never replaced them
// unless it exceeded that peak.
void setter_profile_memory_enable(const int& old_value, const int& value) {
    if (value && !old_value) memory_profiler.clear();
}

MemoryProfiler::MemoryProfiler() { 
    clear(); 
}

void MemoryProfiler::clear() {
    allocations.clear();
    max_live_vars.clear();
    max_memory_size = 0;
    max_used_memory_size = 0;
    max_device_used_memory.clear();
}

std::pair<size_t, size_t> MemoryProfiler::get_memory_info() {
    ASSERT(profile_memory_enable);
    size_t used = 0;
    size_t unused = 0;
    //TODO add mssfrl allocator
    {
        std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
        for (auto& a : SFRLAllocator::sfrl_allocators) {
            std::unique_lock<std::recursive_mutex> lock(a->mutex);
            used += a->used_memory;
            unused += a->unused_memory;
        }
    }
    return std::make_pair(used, unused);
}

void MemoryProfiler::check() {
    ASSERT(profile_memory_enable);
    std::pair<size_t, size_t> mem_info = get_memory_info();
    // Device-only high-water, on every check rather than only when the
    // host+device maximum moves: the two maxima are reached at different
    // moments, so gating this on the other one would miss it. Summed per
    // device because a device has several pools and `device_memory_used`
    // measures their sum.
    {
        std::map<int, int64> device_used;
        {
            std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
            for (auto& a : SFRLAllocator::sfrl_allocators) {
                if (!a->is_cuda()) continue;
                std::unique_lock<std::recursive_mutex> lock(a->mutex);
                device_used[a->device()] += a->used_memory;
            }
        }
        for (auto& entry : device_used) {
            int64& seen = max_device_used_memory[entry.first];
            if (entry.second > seen) seen = entry.second;
        }
    }
    if (mem_info.first > max_used_memory_size) {
        max_used_memory_size = mem_info.first;

        allocations.clear();
        size_t memory_size = 0;
        std::vector<std::pair<std::pair<string, vector<Stack>>, size_t>> live_vars;
        vector<Node*> queue, queue2;

        unordered_set<Node*> seeds;
        for (auto& vh : runtime_holder_state().holders())
            if (seeds.insert(vh->var).second) {
                queue.push_back(vh->var);
            }
        bfs_both(queue, [](Node*){return true;});
        // No hand backup/restore of Node::custom_data around this call any
        // more. check() runs from inside Executor::run_sync's op loop (see the
        // profile_memory_enable branch there), and the sort used to write its
        // in-degrees into the same per-node int the executor keeps its op and
        // var indices in -- so this call site had to save and restore the
        // whole field for the run in progress to survive. The sort keeps its
        // own in-degrees now (graph.h), so there is nothing to protect.
        toplogical_sort_forward(queue, queue2, [](Node*){});
        queue.swap(queue2);
        int64 cpu_sum = 0;
        for (Node* node : queue) {
            if (node->is_var()) {
                Var* var = (Var*)node;
                if (var->mem_ptr != nullptr) {
                    if (profile_memory_enable == 2 && (!var->allocator || !var->allocator->is_cuda())) {
                        cpu_sum += var->size;
                        continue;
                    }
                    vector<Stack> stacks = get_node_trace(var);
                    if (stacks.size() == 0) {
                        stacks.push_back(Stack());
                    }
                    auto alloc = std::make_pair((void*)var->allocator, (void*)var->allocation);
                    if (!allocations.count(alloc)) {
                        std::stringstream stream;
                        stream << var;
                        live_vars.push_back(std::make_pair(std::make_pair(stream.str(), stacks), var->size));
                        allocations[alloc] = 1;
                        memory_size += var->size;
                    }
                }
            }
        }
        max_live_vars = live_vars;
        max_memory_size = memory_size;
    }
}

bool MemoryProfiler::cmp(const std::pair<std::pair<string, vector<Stack>>, size_t>& a, const std::pair<std::pair<string, vector<Stack>>, size_t>& b) {
    return a.second > b.second;
}

void MemoryProfiler::display_max_memory_info() {
    ASSERT(profile_memory_enable);
    Log log("", 'i', 0);
    std::sort(max_live_vars.begin(), max_live_vars.end(), cmp);
    log << "\n=====display_max_memory_info=====\n";
    log << "max used memory" << FloatOutput_{(double)max_used_memory_size, " KMG", 1024, "B"} << "\n";
    log << "max var memory" << FloatOutput_{(double)max_memory_size, " KMG", 1024, "B"} << "\n\n";
    log << "[Size]" << "[Percent]" << "[Var Info]" << "\n";
    for (int i = 0; i < (int)max_live_vars.size(); ++i) {
        double pct = max_memory_size > 0 ? double(max_live_vars[i].second) / max_memory_size * 100 : 0.0;
        log << FloatOutput_{(double)max_live_vars[i].second, " KMG", 1024, "B"}
        << pct << "%"
        << max_live_vars[i].first.first
        << max_live_vars[i].first.second[0].file_path + ":" + std::to_string(max_live_vars[i].first.second[0].lineno)
        << "\n\n";
    }
    log << "=========================\n";
    log.end();
}

void display_max_memory_info() {
    USER_CHECK(profile_memory_enable) << "memory profiling must be enabled before querying its results";
    memory_profiler.display_max_memory_info();
}

string MemoryProfiler::get_max_memory_info() {
    ASSERT(profile_memory_enable);
    std::stringstream out;
    string div1 = "[!@#div1!@#]";
    string div2 = "[!@#div2!@#]";
    string div3 = "[!@#div3!@#]";

    std::sort(max_live_vars.begin(), max_live_vars.end(), cmp);
    out << max_memory_size;
    for (int i = 0; i < max_live_vars.size(); ++i) {
        out << div1;
        out << max_live_vars[i].first.first << div2;
        out << max_live_vars[i].second << div2;
        for (int j = 0; j < max_live_vars[i].first.second.size(); ++j) {
            out << max_live_vars[i].first.second[j].file_path + ":" + std::to_string(max_live_vars[i].first.second[j].lineno) << div3
                << max_live_vars[i].first.second[j].module_name << div3
                << max_live_vars[i].first.second[j].module_type << div2;
        }
    }
    return out.str();
}

int64 get_peak_allocator_used_memory() {
    USER_CHECK(profile_memory_enable) << "memory profiling must be enabled before querying its results";
    return static_cast<int64>(memory_profiler.max_used_memory_size);
}

int64 get_peak_device_used_memory(int device) {
    USER_CHECK(profile_memory_enable) << "memory profiling must be enabled before querying its results";
    auto it = memory_profiler.max_device_used_memory.find(device);
    return it == memory_profiler.max_device_used_memory.end() ? 0 : it->second;
}

string get_max_memory_info() {
    USER_CHECK(profile_memory_enable) << "memory profiling must be enabled before querying its results";
    return memory_profiler.get_max_memory_info();
}

} // jittor
