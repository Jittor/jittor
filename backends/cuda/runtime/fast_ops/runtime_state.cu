// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <dlfcn.h>
#include "common.cuh"

namespace jittor {
namespace fast_ops_detail {

namespace {
std::mutex g_scratch_mu;
FastOpsScratch g_scratch[16];

std::mutex g_lib_path_mu;
std::string g_lib_paths[3]; // 0=cublas, 1=cudnn, 2=cusolver
} // namespace

void* FastOpsScratch::ensure_buf(size_t bytes) {
    if (bytes == 0) bytes = 256;
    if (bytes > cap) {
        if (buf) cudaFree(buf);
        buf = nullptr;
        cap = 0;
        size_t alloc_sz = std::max<size_t>(bytes, 64 * 1024);
        if (cudaMalloc(&buf, alloc_sz) != cudaSuccess) return nullptr;
        cap = alloc_sz;
    }
    return buf;
}

bool FastOpsScratch::ensure_counts() {
    if (!d_count) {
        if (cudaMalloc(&d_count, sizeof(int)) != cudaSuccess) return false;
    }
    if (!h_count) {
        if (cudaHostAlloc(&h_count, sizeof(int), cudaHostAllocDefault) != cudaSuccess) return false;
    }
    if (!d_range) {
        if (cudaMalloc(&d_range, 2 * sizeof(unsigned long long)) != cudaSuccess) return false;
    }
    if (!h_range) {
        if (cudaHostAlloc(&h_range, 2 * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess) return false;
    }
    return true;
}

std::mutex& scratch_mutex() { return g_scratch_mu; }
FastOpsScratch& device_scratch(int dev_id) { return g_scratch[dev_id]; }

std::mutex& lib_path_mutex() { return g_lib_path_mu; }
const std::string& registered_lib_path(int kind) {
    static const std::string kEmpty;
    if (kind < 0 || kind >= 3) return kEmpty;
    return g_lib_paths[kind];
}

void* try_open_shared_lib(const std::string& custom, const char* const* names, int count) {
    if (!custom.empty()) {
        void* h = dlopen(custom.c_str(), RTLD_LAZY | RTLD_GLOBAL);
        if (h) return h;
    }
    for (int i = 0; i < count; ++i) {
        void* h = dlopen(names[i], RTLD_LAZY | RTLD_NOLOAD);
        if (h) return h;
    }
    for (int i = 0; i < count; ++i) {
        void* h = dlopen(names[i], RTLD_LAZY | RTLD_GLOBAL);
        if (h) return h;
    }
    return nullptr;
}

} // namespace fast_ops_detail

void cuda_fast_memcpy_d2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0 || dst == src) return;
    checkCudaErrors(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
}

void cuda_fast_set_lib_path(int kind, const char* path) {
    if (!path || !*path || kind < 0 || kind >= 3) return;
    std::lock_guard<std::mutex> lk(fast_ops_detail::lib_path_mutex());
    const_cast<std::string&>(fast_ops_detail::registered_lib_path(kind)) = path;
}

} // namespace jittor
