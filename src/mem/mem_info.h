// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "mem/acl_workspace_info.h"

namespace jittor {

// @pyjt(display_memory_info)
void display_memory_info(const char* fileline="", bool dump_var=false, bool red_color=false);

// @pyjt(MemInfo)
struct MemInfo {
    // @pyjt(total_cpu_ram)
    int64 total_cpu_ram;
    // @pyjt(total_cuda_ram)
    int64 total_cuda_ram;
    // @pyjt(total_cpu_used)
    int64 total_cpu_used;
    // @pyjt(total_cuda_used)
    int64 total_cuda_used;

    inline MemInfo(const MemInfo&) = default;

    explicit MemInfo(bool query_device = true);
};

// @pyjt(device_memory_info)
vector<int64> device_memory_info(int device);

EXTERN_LIB MemInfo mem_info;

// @pyjt(get_mem_info)
inline MemInfo get_mem_info() { return MemInfo(); }

/**
 * Live bytes held by Vars on one accelerator device, or on the host for
 * ``device == -1``.
 *
 * ``MemInfo::total_cuda_used`` sums *every* device's pool, so it cannot answer
 * "how much is on device N": with 256 MiB allocated on cuda:1 it reported the
 * same 256 MiB for cuda:0. torch's ``memory_allocated(N)`` is per device, and
 * a number that silently means something else is worse than no number.
 */
// @pyjt(device_memory_used)
int64 device_memory_used(int device);

/**
 * Bytes the pools hold for one device -- live plus cached-but-free. This is
 * what torch calls ``memory_reserved(N)``; :func:`device_memory_used` is its
 * ``memory_allocated(N)``.
 */
// @pyjt(device_memory_reserved)
int64 device_memory_reserved(int device);

/**
 * Driver-reported ``(free_bytes, total_bytes)`` for one accelerator device
 * (defaulting to the active device when ``device < 0``). Returns an empty
 * vector when no accelerator is present or the backend query fails.
 */
// @pyjt(_device_driver_mem_info)
vector<int64> device_driver_mem_info(int device = -1);

/**
 * Cached-but-unused bytes held by globally reusable SFRL allocators on one
 * accelerator device, excluding private ``GraphPool`` allocators and pinned
 * pools whose segments cannot be reclaimed for general allocations.
 */
// @pyjt(_device_global_unused_memory)
int64 device_global_unused_memory(int device = -1);

/**
 * The most bytes held by Vars on one accelerator device at any instant since
 * the process started or :func:`reset_device_memory_peak`, recorded by the
 * pools on every allocation -- torch's ``max_memory_allocated(N)``. Zero when
 * the caching pools are disabled (``use_sfrl_allocator=0``).
 */
// @pyjt(device_memory_peak)
int64 device_memory_peak(int device);

/**
 * The most bytes the pools of one device have held from the driver (live plus
 * cached) since the process started or :func:`reset_device_memory_peak` --
 * torch's ``max_memory_reserved(N)``.
 */
// @pyjt(device_memory_reserved_peak)
int64 device_memory_reserved_peak(int device);

/// Restart both high-water marks (allocated and reserved) at their current
/// values, like torch's ``reset_peak_memory_stats``; the peaks of
/// :func:`device_memory_stats` restart with them.
// @pyjt(reset_device_memory_peak)
void reset_device_memory_peak(int device);

/**
 * The statistics torch's caching allocator keeps, for one device's pools:
 * allocations, segments, active and inactive-split blocks and their bytes,
 * reserved and requested bytes, each for all/small/large pools as current,
 * peak, allocated and freed; then alloc retries, OOMs, segment allocations and
 * segment frees. Flat, in the order of `SfrlStat`/`SfrlCounter`
 * (mem/allocator/sfrl_allocator.h); `torch.cuda.memory_stats` names them.
 */
// @pyjt(device_memory_stats)
vector<int64> device_memory_stats(int device);
/// Restart the allocated/freed totals and the counters, like torch's
/// ``reset_accumulated_memory_stats``.
// @pyjt(reset_device_memory_accumulated)
void reset_device_memory_accumulated(int device);

/**
 * PyTorch's out-of-memory sentences for a refused device allocation: what was
 * asked for, the card's capacity and free memory, what this process holds
 * (``process_bytes``, -1 when NVML cannot say) and how much of the pools is
 * allocated and how much reserved but unallocated.
 */
string device_out_of_memory_message(int device, int64 requested, int64 free_bytes,
                                    int64 total_bytes, int64 process_bytes,
                                    const char* backend_name = "CUDA",
                                    const char* device_kind = "GPU");

/**
 * Every byte the pools have handed out for Vars on one device since the
 * process started; it only grows. Device -1 is the host. The difference
 * across a call is the sum of everything that call allocated -- what it would
 * keep if nothing were ever freed, which is what a kept graph does.
 */
// @pyjt(device_memory_allocated_total)
int64 device_memory_allocated_total(int device);

/**
 * Restart a measurement window at the bytes live on ``device`` now and return
 * them; :func:`_device_memory_window_peak` then reads the most live since.
 * Separate from :func:`device_memory_peak`, which it leaves alone.
 */
// @pyjt(_device_memory_window_start)
int64 device_memory_window_start(int device);
// @pyjt(_device_memory_window_peak)
int64 device_memory_window_peak(int device);

} // jittor