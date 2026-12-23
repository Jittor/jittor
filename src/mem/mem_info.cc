// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <iomanip>
#include <sstream>
#include <algorithm>
#if defined(__linux__)
#include <sys/sysinfo.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach/host_info.h>
#include <mach/mach_init.h>
#include <mach/mach_host.h>
#elif defined(_WIN32)
#include <windows.h>
#endif
#ifndef _WIN32
#include <unistd.h>
#endif

#include "core/var.h"
#include "core/op.h"
#include "core/var_holder.h"
#include "core/graph.h"
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/graph_pool.h"
#include "mem/allocator/sfrl_allocator.h"
#include "mem/allocator/stat_allocator.h"
#include "mem/allocator/temp_allocator.h"
#include "mem/mem_info.h"
#include "mem/swap.h"
#include "core/executor.h"
#include "bindings/pybind/py_var_tracer.h"
#include "runtime/executor_entry.h"
#ifdef IS_ACL
#include "acl_runtime.h"
#include "acl_workspace.h"
#endif

namespace jittor {

struct FloatOutput {
    double value;
    string scale;
    int base;
    string suffix;
    int p=4;
};

std::ostream& operator<<(std::ostream& os, const FloatOutput& o) {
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

unordered_map<int64, VarPtr>* _grad_backup_ptr = nullptr;

void display_memory_info(const char* fileline, bool dump_var, bool red_color) {
    int p = 3;
    Log log(fileline, red_color?'e':'i', 0);
    size_t gpu_free = 0, _gpu_total = 0;
    (void)gpu_free; (void)_gpu_total;
    #ifdef HAS_ACCELERATOR
    if (get_device_count() > 0)
        backend_ops(accelerator_backend_id()).memory_info(
            current_device(), gpu_free, _gpu_total);
    #endif
    int64 total_device_ram = _gpu_total ? (int64)_gpu_total : mem_info.total_cuda_ram;
    log << "\n=== display_memory_info ===\n";
    log << "total_cpu_ram:" << 
        FloatOutput{(double)mem_info.total_cpu_ram, " KMG", 1024, "B"};
    log << "total_device_ram:" << 
        FloatOutput{(double)total_device_ram, " KMG", 1024, "B"} >> "\n";
    // .load(): streaming a std::atomic<int64> directly is ambiguous under
    // libstdc++ 11 -- atomic<T>'s implicit conversion to T (here, long long)
    // ties between ostream's built-in operator<<(long) and operator<<(unsigned
    // long) overloads (same width, neither a better match), so this needs the
    // conversion to int64 spelled out rather than left to happen implicitly.
    log << "hold_vars:" << runtime_holder_state().holders().size()
        << "lived_vars:" << Var::number_of_lived_vars.load()
        << "lived_ops:" << Op::number_of_lived_ops.load() >> '\n';
    if (_grad_backup_ptr)
        log << "autograd_backup_vars:" << _grad_backup_ptr->size() >> '\n';

    // get the oldest var
    if (trace_py_var) {
        vector<Node*> queue;
        unordered_set<Node*> seeds;
        for (auto& vh : runtime_holder_state().holders())
            if (seeds.insert(vh->var).second) {
                queue.push_back(vh->var);
            }
        bfs_both(queue, [](Node*){return true;});
        static unordered_map<int64, int> cnt;
        auto cnt_bk = cnt;
        map<int,int> stat;
        for (auto* node : queue) {
            auto &x = cnt[node->id];
            x++;
            if (x == 3 && node->is_var()) {
                LOGe << node;
            }
            stat[x]++;
        }
        for (auto x : cnt_bk) {
            if (x.second == cnt[x.first]) {
                cnt.erase(x.first);
            }
        }
        LOGe << "appear time -> node cnt:" << stat;
        if (lived_nodes_id.size()) {
            LOGe << "lived_nodes cnt:" << lived_nodes_id.size();
            Node* not_found=nullptr;
            int not_found_cnt = 0;
            for (auto nid : lived_nodes_id) {
                if (!cnt.count(nid.first)) {
                    not_found_cnt ++;
                    if (!not_found) not_found = nid.second;
                }
            }
            LOGe << "Total not_found:" << not_found_cnt;
            if (not_found)
                LOGe << "not found node:" << not_found;
            if (_grad_backup_ptr) {
                Node* not_found_grad=nullptr;
                int parent_id = 0;
                int not_found_grad_cnt = 0;
                for (auto& gid : *_grad_backup_ptr) {
                    if (!lived_nodes_id.count(gid.first)) {
                        not_found_grad_cnt ++;
                        if (!not_found_grad) {
                            not_found_grad = gid.second.ptr;
                            parent_id = gid.first;
                        }
                    }
                }
                LOGe << "Grad not found cnt:" << not_found_grad_cnt;
                if (not_found_grad) {
                    LOGe << "grad not found node" << not_found_grad;
                    LOGe << "parent id:" << parent_id;
                }
            }
        }
    }

    if (use_stat_allocator) {
        log << "stat:" << use_stat_allocator;
        log << "total alloc:" << FloatOutput{(double)(stat_allocator_total_alloc_byte 
                        - stat_allocator_total_free_byte), " KMG", 1024, "B"};
        log << "total alloc call:" << FloatOutput{(double)(stat_allocator_total_alloc_call 
                        - stat_allocator_total_free_call), " KMG", 1000, ""}
            >> '(' >> stat_allocator_total_alloc_call >> '/' >> 
            stat_allocator_total_free_call >> ")\n";
    }
    int64 all_total = 0, gpu_total = 0, cpu_total = 0;
    {
    std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
    for (auto* a : SFRLAllocator::sfrl_allocators) {
        std::unique_lock<std::recursive_mutex> lock(a->mutex);
            auto total = a->used_memory + a->unused_memory;
            all_total += total;
            a->is_cuda() ? gpu_total += total : cpu_total += total;
            double used_pct = total > 0 ? a->used_memory * 100.0 / total : 0.0;
            double unused_pct = total > 0 ? a->unused_memory * 100.0 / total : 0.0;
            log << "name:" << a->name() << "is_device:" << a->is_cuda()
                << "used:" << FloatOutput{(double)a->used_memory, " KMG", 1024, "B"}
                    >> "(" >> std::setprecision(p) >> used_pct >> "%)"
                << "unused:" << FloatOutput{(double)a->unused_memory, " KMG", 1024, "B"}
                    >> "(" >> std::setprecision(p) >> unused_pct >> "%)";

                if (a->large_blocks.blocks.size()) {
                    size_t largest_block = 0;
                    auto block = a->large_blocks.blocks.rbegin()->second;
                    largest_block = std::get<0>(a->large_blocks.blocks.rbegin()->first);
                    // unused largest block
                    log << "ULB:" << FloatOutput{(double)largest_block, " KMG", 1024, "B"};
                log << "ULBO:" << FloatOutput{(double)block->origin_size, " KMG", 1024, "B"};
                int dump_block_info = 0;
                if (a->is_cuda() && dump_block_info) {
                    unordered_map<void*,int> visited;
                    for (auto& kv : a->large_blocks.blocks) {
                        LOGir << "dump block info" << kv.second->size << kv.second->origin_size << kv.second->id;
                        auto s = kv.second;
                        while (s->prev != nullptr) s = s->prev;
                        if (visited.count((void*)s)) continue;
                        visited[s] = 1;
                        while (s) {
                            LOGir << "    " << s->id << s->size << s->occupied;
                            s = s->next;
                        }
                    }
                }
            };

            log << "total:" << FloatOutput{(double)total, " KMG", 1024, "B"} >> "\n";
    }
    }
    if (use_temp_allocator && runtime_executor().temp_allocator) {
        for (auto& a : TempAllocator::temp_allocators) {
            std::unique_lock<std::recursive_mutex> lock(a->mutex);
            auto total = a->used_memory + a->unused_memory;
            all_total += total;
            a->is_cuda() ? gpu_total += total : cpu_total += total;
            double used_pct = total > 0 ? a->used_memory * 100.0 / total : 0.0;
            double unused_pct = total > 0 ? a->unused_memory * 100.0 / total : 0.0;
            log << "name:" << a->name() << "is_device:" << a->is_cuda()
                << "used:" << FloatOutput{(double)a->used_memory, " KMG", 1024, "B"}
                    >> "(" >> std::setprecision(p) >> used_pct >> "%)"
                << "unused:" << FloatOutput{(double)a->unused_memory, " KMG", 1024, "B"}
                    >> "(" >> std::setprecision(p) >> unused_pct >> "%)"
                << "total:" << FloatOutput{(double)total, " KMG", 1024, "B"} >> "\n";
        }
    }
    log << "cpu&gpu:" << FloatOutput{(double)all_total, " KMG", 1024, "B"}
        << "gpu:" << FloatOutput{(double)gpu_total, " KMG", 1024, "B"}
        << "cpu:" << FloatOutput{(double)cpu_total, " KMG", 1024, "B"} >> '\n';
    
    size_t cpu_free = 0;
#if defined(__linux__)
    cpu_free = get_avphys_pages() * sysconf(_SC_PAGESIZE);
#elif defined(__APPLE__)
    {
        mach_msg_type_number_t count = HOST_VM_INFO_COUNT;
        vm_statistics_data_t vmstat;
        if (KERN_SUCCESS == host_statistics(mach_host_self(), HOST_VM_INFO, (host_info_t)&vmstat, &count)) {
            cpu_free = vmstat.free_count * sysconf(_SC_PAGESIZE);
        }
    }
#endif
    log << "free: cpu(">>FloatOutput{(double)cpu_free, " KMG", 1024, "B"}
        >> ") gpu(">>FloatOutput{(double)gpu_free, " KMG", 1024, "B"} >> ")\n";
    static int64 swap_total_last = 0;
    log << "swap: total(">>FloatOutput{(double)swap_total, " KMG", 1024, "B"}
        >> ") last(">>FloatOutput{(double)(swap_total-swap_total_last), " KMG", 1024, "B"} >> ")\n";
    swap_total_last = swap_total;
    if (dump_var) {
        vector<Node*> queue;
        unordered_set<Node*> visited;
        for (auto& vh : runtime_holder_state().holders())
            if (!visited.count(vh->var)) {
                queue.push_back(vh->var);
                visited.insert(vh->var);
            }
        int64 cum = 0;
        for (int i=0; i<queue.size(); i++) {
            for (auto* n : queue[i]->inputs())
                if (!visited.count(n)) {
                    queue.push_back(n);
                    visited.insert(n);
                }
            for (auto* n : queue[i]->outputs())
                if (!visited.count(n)) {
                    queue.push_back(n);
                    visited.insert(n);
                }
            if (queue[i]->is_var()) {
                auto v = (Var*)queue[i];
                if (v->size>=0 && v->mem_ptr) {
                    cum += v->size;
                    double var_pct = all_total > 0 ? v->size * 100.0 / all_total : 0.0;
                    double cum_pct = all_total > 0 ? cum * 100.0 / all_total : 0.0;
                    log << FloatOutput{(double)v->size, " KMG", 1024, "B"}
                        >> "(" >> std::setprecision(p) >> var_pct >> "%)"
                        << FloatOutput{(double)cum, " KMG", 1024, "B"}
                        >> "(" >> std::setprecision(p) >> cum_pct >> "%)"
                        << v >> "\n";
                    if (v->size == 100*64*112*112*4) {
                        for (auto op : v->outputs())
                            log << "\t" << op << '\n';
                    }
                }
            }
        }
    }
    log >> "===========================\n";

    if (red_color) {
        bool gpu_overflow = total_device_ram > 0 && (double)gpu_total > (double)total_device_ram * 0.95;
        bool cpu_overflow = (double)cpu_total>(double)mem_info.total_cpu_ram*0.95;
        // cpu total too small, not possible
        if (mem_info.total_cpu_ram < 100000)
            cpu_overflow = false;
        if(gpu_overflow || cpu_overflow) {
            double used = gpu_overflow ? (double)gpu_total : (double)cpu_total;
            double total = gpu_overflow ? (double)total_device_ram : (double)mem_info.total_cpu_ram;
            log.end();
            // LOGe, not LOGf: this runs while another error is being reported,
            // and throwing here would replace it.
            LOGe << "\n*******************\n"
                >> (gpu_overflow?"GPU":"CPU") << "memory is overflow, please reduce your batch_size or data size!\nTotal:" << FloatOutput{(double)total, " KMG", 1024, "B"} << "Used:" << FloatOutput{(double)used, " KMG", 1024, "B"};
        }
        return;
    }

    log.end();
}

EXTERN_LIB vector<void(*)()> sigquit_callback;

void meminfo_callback() {
    display_memory_info();
}

MemInfo::MemInfo(bool query_device) {

#if defined(__linux__)
    struct sysinfo info = {0};
    sysinfo(&info);
    total_cpu_ram = info.totalram;
#elif defined(__APPLE__)
    int mib[] = {CTL_HW, HW_MEMSIZE};
    size_t len=sizeof(total_cpu_ram);
    sysctl(mib, 2, &total_cpu_ram, &len, NULL, 0);
#elif defined(_WIN32)
    MEMORYSTATUSEX statex;
    GlobalMemoryStatusEx (&statex);
    total_cpu_ram = statex.ullTotalPhys;
#endif

    total_cuda_ram = 0;
#ifdef HAS_ACCELERATOR
    size_t gpu_free = 0, _gpu_total = 0;
    if (query_device && get_device_count() > 0)
        backend_ops(accelerator_backend_id()).memory_info(
            current_device(), gpu_free, _gpu_total);
    total_cuda_ram = _gpu_total;
#endif
    // sigquit_callback.push_back(&meminfo_callback);
    
    int64 all_total = 0, gpu_total = 0, cpu_total = 0;
    {
        std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
        for (auto* a : SFRLAllocator::sfrl_allocators) {
            std::unique_lock<std::recursive_mutex> lock(a->mutex);
            auto total = a->used_memory + a->unused_memory;
            a->is_cuda() ? gpu_total += total : cpu_total += total;
        }
    }
    total_cpu_used = cpu_total;
    total_cuda_used = gpu_total;
}

vector<int64> device_memory_info(int device) {
    USER_CHECK(device >= 0 && device < get_device_count())
        << "Accelerator device is out of range:" << device;
    size_t free = 0, total = 0;
    backend_ops(accelerator_backend_id()).memory_info(device, free, total);
    return {static_cast<int64>(free), static_cast<int64>(total)};
}

AclWorkspaceInfo acl_workspace_info(int device) {
#ifdef IS_ACL
    USER_CHECK(device >= 0 && device < 64) << "Invalid ACL workspace device";
    ExecutorEntryScope entry;
    return acl_operator_workspace_info(device);
#else
    USER_CHECK(false) << "ACL workspace metadata requires an ACL build";
    return {};
#endif
}

void acl_release_workspace(int device) {
#ifdef IS_ACL
    USER_CHECK(device >= 0 && device < 64) << "Invalid ACL workspace device";
    // Waiting on a stream being captured is invalid. Reject before sync_all
    // can submit or wait; a second check inside the owner closes the window.
    USER_CHECK(acl_live_graphs() == 0)
        << "Cannot release ACL workspace while a captured graph is alive or recording";
    // Drain before taking the executor lock: the async worker needs that lock
    // to finish. sync_all enters the normal executor/async drain path.
    sync_all(true);
    ExecutorEntryScope entry;
    acl_release_operator_workspace(device);
#else
    USER_CHECK(false) << "ACL workspace release requires an ACL build";
#endif
}

// The static snapshot only supplies host capacity. cudaMemGetInfo would
// create a context on device zero before the caller can select a GPU.
MemInfo mem_info(false);

static void device_pool_bytes(int device, int64& used, int64& reserved) {
    used = reserved = 0;
    const bool host = device < 0;
    std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
    for (auto* a : SFRLAllocator::sfrl_allocators) {
        if (a->is_cuda() == host) continue;
        // The host pools answer to device -1 whatever index they report.
        if (!host && a->device() != device) continue;
        std::unique_lock<std::recursive_mutex> lock(a->mutex);
        used += a->used_memory;
        reserved += a->used_memory + a->unused_memory;
    }
}

int64 device_memory_used(int device) {
    int64 used = 0, reserved = 0;
    device_pool_bytes(device, used, reserved);
    return used;
}

int64 device_memory_reserved(int device) {
    int64 used = 0, reserved = 0;
    device_pool_bytes(device, used, reserved);
    return reserved;
}

vector<int64> device_driver_mem_info(int device) {
#ifdef HAS_ACCELERATOR
    int count = get_device_count();
    if (count <= 0) return {};
    if (device < 0) device = current_device();
    if (device < 0 || device >= count) return {};
    size_t free_bytes = 0, total_bytes = 0;
    try {
        backend_ops(accelerator_backend_id()).memory_info(device, free_bytes, total_bytes);
    } catch (const std::exception&) {
        return {};
    }
    if (total_bytes == 0) return {};
    return {(int64)free_bytes, (int64)total_bytes};
#else
    (void)device;
    return {};
#endif
}

int64 device_global_unused_memory(int device) {
    if (device < 0) device = current_device();
    if (device < 0) return 0;
    int64 unused = 0;
    std::lock_guard<std::mutex> list_lk(SFRLAllocator::sfrl_allocators_mu);
    for (auto* a : SFRLAllocator::sfrl_allocators) {
        if (!a->is_cuda() || a->device() != device) continue;
        if (is_graph_pool_allocator(a)
                || a->retain_free_segments.load(std::memory_order_acquire))
            continue;
        std::unique_lock<std::recursive_mutex> lock(a->mutex);
        unused += a->unused_memory;
    }
    return unused;
}

int64 device_memory_peak(int device) {
    return sfrl_device_peak_bytes(device);
}

int64 device_memory_reserved_peak(int device) {
    return sfrl_device_reserved_peak_bytes(device);
}

void reset_device_memory_peak(int device) {
    sfrl_reset_device_peak(device);
}

// c10's format_size, so the numbers read as PyTorch's do.
static string oom_size(int64 size) {
    std::ostringstream os;
    os.precision(2);
    os << std::fixed;
    if (size <= 1024) os << size << " bytes";
    else if (size <= 1048576) os << (size / 1024.0) << " KiB";
    else if (size <= 1073741824LL) os << (size / 1048576.0) << " MiB";
    else os << (size / 1073741824.0) << " GiB";
    return os.str();
}

string device_out_of_memory_message(int device, int64 requested, int64 free_bytes,
                                    int64 total_bytes, int64 process_bytes,
                                    const char* backend_name,
                                    const char* device_kind) {
    const char* fw = "Jittor";
    const char* bname = (backend_name && backend_name[0]) ? backend_name : "CUDA";
    const char* dkind = (device_kind && device_kind[0]) ? device_kind : "GPU";
    std::ostringstream os;
    os << bname << " out of memory. Tried to allocate " << oom_size(requested) << ".";
    if (total_bytes >= 0)
        os << " " << dkind << " " << device << " has a total capacity of " << oom_size(total_bytes)
           << " of which " << oom_size(free_bytes) << " is free.";
    if (process_bytes >= 0)
        os << " Including non-" << fw << " memory, this process has " << oom_size(process_bytes)
           << " memory in use.";
    int64 allocated = sfrl_device_live_bytes(device);
    int64 reserved = sfrl_device_reserved_bytes(device);
    os << " Of the allocated memory " << oom_size(allocated) << " is allocated by " << fw
       << ", and " << oom_size(std::max<int64>(reserved - allocated, 0)) << " is reserved by "
       << fw << " but unallocated.";
    return os.str();
}

vector<int64> device_memory_stats(int device) {
    return sfrl_device_memory_stats(device);
}

void reset_device_memory_accumulated(int device) {
    sfrl_reset_device_accumulated(device);
}

int64 device_memory_window_start(int device) {
    return sfrl_device_window_start(device);
}

int64 device_memory_window_peak(int device) {
    return sfrl_device_window_peak(device);
}

int64 device_memory_allocated_total(int device) {
    return sfrl_device_allocated_bytes(device);
}

} // jittor
