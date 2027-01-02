// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "codegen/nvrtc_compiler.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#ifndef _WIN32
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

#ifdef IS_ROCM
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <sys/stat.h>
#endif

#include "bindings/pyjt/gil.h"
#include "codegen/op_compiler.h"
#include "core/fused_op.h"
#include "core/op.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include "ops/composite/fuse_transpose_op.h"
#include "ops/composite/index_op.h"
#include "ops/op_register.h"
#include "ops/reduce_op.h"
#include "ops/reindex_op.h"
#include "ops/ternary_op.h"
#include "ops/unary_op.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"
#include "runtime/jit_policy.h"
#include "runtime/launch_diagnostics.h"
#include "utils/deleter.h"
#include "runtime/profiler/profiler.h"
#include "runtime/profiler/step_trace.h"
#include "utils/cache_compile.h"
#include "utils/flags.h"
#include "utils/hash.h"

namespace jittor {

DEFINE_FLAG(int, use_nvrtc, 1,
    "Compile eligible accelerator fused elementwise kernels in-process with NVRTC/HIPRTC "
    "instead of invoking the external compiler (1=enabled, 0=disabled).");

DECLARE_FLAG(string, nvcc_path);
DECLARE_FLAG(string, nvcc_flags);
DECLARE_FLAG(string, cache_path);
DECLARE_FLAG(vector<int>, cuda_archs);
DECLARE_FLAG(int, profiler_enable);
DECLARE_FLAG(int, jit_search_kernel);

namespace {

std::atomic<int64> g_nvrtc_compile_count{0};
std::atomic<int64> g_nvrtc_disk_hit_count{0};
std::atomic<int64> g_nvrtc_launch_count{0};
std::atomic<int64> g_nvrtc_fallback_count{0};
std::atomic<int64> g_nvrtc_code_compile_count{0};
std::atomic<int64> g_nvrtc_code_disk_hit_count{0};
std::atomic<int64> g_nvrtc_code_launch_count{0};
std::atomic<int64> g_nvrtc_code_fallback_count{0};
std::mutex g_nvrtc_code_last_fallback_mu;
std::string g_nvrtc_code_last_fallback;

constexpr uint32_t kNvrtcCacheMagic = 0x4A544E56u;  // "JTNV"
constexpr uint32_t kNvrtcCacheVersion = 1u;

// Parse comma-separated `key:val,` loop choices, matching the fop->loop_options
// check (allow empty, zero-valued entries, CPU-only "FLAGS: -O3 ", and optional
// ROCm HIPRTC `compile_shapes:1`). Rejects empty tokens (e.g. ",", ",,"),
// missing keys (":0"), empty values ("FLAGS: -O3 :,"), and non-integer values.
bool parse_rtc_choices_allowed(const string& choices, bool allow_compile_shapes,
                               bool allow_high_rank_parallel_depth = false) {
    if (choices.empty()) return true;
    size_t end = choices.size();
    if (choices.back() == ',') {
        --end;
        if (end == 0) return false;
    }
    size_t pos = 0;
    while (pos <= end) {
        size_t comma = choices.find(',', pos);
        if (comma == std::string::npos || comma > end) comma = end;
        if (comma == pos) return false;
        size_t colon = choices.rfind(':', comma - 1);
        if (colon == std::string::npos || colon <= pos || colon + 1 >= comma) return false;
        const std::string key = choices.substr(pos, colon - pos);
        const std::string val = choices.substr(colon + 1, comma - colon - 1);
        size_t vi = (val[0] == '-' || val[0] == '+') ? 1 : 0;
        if (vi >= val.size()) return false;
        for (; vi < val.size(); ++vi) {
            if (val[vi] < '0' || val[vi] > '9') return false;
        }
        bool high_rank_pd = false;
        if (allow_high_rank_parallel_depth && key == "max_parallel_depth" && val.size() == 1
                && val[0] >= '5' && val[0] <= '8') {
            high_rank_pd = true;
        }
        if (val != "0" && key != "FLAGS: -O3 " && !high_rank_pd
                && !(allow_compile_shapes && key == "compile_shapes" && val == "1")) {
            return false;
        }
        if (comma == end) break;
        pos = comma + 1;
    }
    return true;
}

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)

thread_local bool g_nvrtc_skip_code_compile = false;

// Minimal NVRTC & CUDA Driver C ABI declarations (zero build-time header/link dep).
using nvrtcResult = int;
using nvrtcProgram = void*;
constexpr nvrtcResult NVRTC_SUCCESS = 0;

using CUresult = int;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUcontext = void*;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
constexpr CUresult CUDA_SUCCESS = 0;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

struct NvrtcApi {
    bool initialized = false;
    bool available = false;
    bool version_ok = false;
    std::string version;
    void* builtins_handle = nullptr;
    void* nvrtc_handle = nullptr;
    void* cuda_handle = nullptr;

    nvrtcResult (*nvrtcVersion)(int*, int*) = nullptr;
    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*,
                                      int, const char* const*, const char* const*) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcGetCUBINSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetCUBIN)(nvrtcProgram, char*) = nullptr;

    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, void*, void**) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream) = nullptr;
    CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
    CUresult (*cuCtxPushCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxPopCurrent)(CUcontext*) = nullptr;
    CUresult (*cuCtxGetDevice)(CUdevice*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;
};

static NvrtcApi& nvrtc_api() {
    static NvrtcApi* api = new NvrtcApi();
    static std::once_flag once;
    std::call_once(once, [&]() {
        api->initialized = true;

        // 1. Load libcuda driver API
        api->cuda_handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!api->cuda_handle) api->cuda_handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!api->cuda_handle) {
            LOGv << "NVRTC disabled: cannot dlopen libcuda.so.1";
            return;
        }
        auto load_cu = [&](auto& fn, const char* sym) -> bool {
            using FnT = typename std::remove_reference<decltype(fn)>::type;
            fn = reinterpret_cast<FnT>(dlsym(api->cuda_handle, sym));
            return fn != nullptr;
        };
        if (!load_cu(api->cuModuleLoadDataEx, "cuModuleLoadDataEx") ||
            !load_cu(api->cuModuleGetFunction, "cuModuleGetFunction") ||
            !load_cu(api->cuLaunchKernel, "cuLaunchKernel") ||
            !load_cu(api->cuCtxGetCurrent, "cuCtxGetCurrent") ||
            !load_cu(api->cuCtxGetDevice, "cuCtxGetDevice") ||
            !load_cu(api->cuDeviceGetAttribute, "cuDeviceGetAttribute")) {
            LOGv << "NVRTC disabled: missing required CUDA driver symbols";
            return;
        }
        load_cu(api->cuModuleUnload, "cuModuleUnload");
        load_cu(api->cuMemsetD32Async, "cuMemsetD32Async");
        if (!load_cu(api->cuCtxPushCurrent, "cuCtxPushCurrent_v2"))
            load_cu(api->cuCtxPushCurrent, "cuCtxPushCurrent");
        if (!load_cu(api->cuCtxPopCurrent, "cuCtxPopCurrent_v2"))
            load_cu(api->cuCtxPopCurrent, "cuCtxPopCurrent");
        load_cu(api->cuDeviceGet, "cuDeviceGet");
        load_cu(api->cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
        load_cu(api->cuGetErrorString, "cuGetErrorString");

        // 2. Collect candidate directories for libnvrtc.so and libnvrtc-builtins.so
        std::vector<std::string> lib_dirs;
        auto add_dir = [&](const std::string& d) {
            if (d.empty()) return;
            if (std::find(lib_dirs.begin(), lib_dirs.end(), d) == lib_dirs.end())
                lib_dirs.push_back(d);
        };
        auto add_cuda_root = [&](const std::string& root) {
            if (root.empty()) return;
            add_dir(root + "/lib64");
            add_dir(root + "/lib");
            add_dir(root + "/targets/x86_64-linux/lib");
            add_dir(root + "/targets/aarch64-linux/lib");
        };
        if (!nvcc_path.empty()) {
            // nvcc_path is typically <cuda_root>/bin/nvcc
            auto slash = nvcc_path.rfind('/');
            if (slash != std::string::npos) {
                std::string bin_dir = nvcc_path.substr(0, slash);
                auto slash2 = bin_dir.rfind('/');
                if (slash2 != std::string::npos) {
                    std::string cuda_root = bin_dir.substr(0, slash2);
                    add_cuda_root(cuda_root);
                    // Pip CUDA 12 wheel layout: .../nvidia/cuda_nvcc/bin/nvcc
                    // has sibling .../nvidia/cuda_nvrtc/lib/libnvrtc.so.12
                    auto slash3 = cuda_root.rfind('/');
                    if (slash3 != std::string::npos) {
                        add_dir(cuda_root.substr(0, slash3) + "/cuda_nvrtc/lib");
                    }
                }
            }
        }
        if (const char* ch = std::getenv("CUDA_HOME")) add_cuda_root(ch);
        if (const char* ch = std::getenv("CUDA_PATH")) add_cuda_root(ch);
        add_cuda_root("/usr/local/cuda");

        auto try_preload_builtins = [&](const std::string& dir) {
            if (api->builtins_handle) return;
            const char* direct[] = {
                "libnvrtc-builtins.so",
                "libnvrtc-builtins.so.13.0",
                "libnvrtc-builtins.so.12.8",
                "libnvrtc-builtins.so.12.6",
                "libnvrtc-builtins.so.12.4",
                "libnvrtc-builtins.so.12.2",
                "libnvrtc-builtins.so.12.1",
                "libnvrtc-builtins.so.12.0",
            };
            for (const char* name : direct) {
                std::string p = dir + "/" + name;
                if (access(p.c_str(), R_OK) == 0) {
                    void* h = dlopen(p.c_str(), RTLD_LAZY | RTLD_GLOBAL);
                    if (h) { api->builtins_handle = h; return; }
                }
            }
            DIR* dp = opendir(dir.c_str());
            if (!dp) return;
            while (struct dirent* ent = readdir(dp)) {
                std::string n = ent->d_name;
                if (n.rfind("libnvrtc-builtins.so", 0) == 0 && n.find(".alt.") == std::string::npos) {
                    std::string p = dir + "/" + n;
                    void* h = dlopen(p.c_str(), RTLD_LAZY | RTLD_GLOBAL);
                    if (h) { api->builtins_handle = h; break; }
                }
            }
            closedir(dp);
        };

        auto try_open_nvrtc_in_dir = [&](const std::string& dir) -> bool {
            const char* names[] = {
                "libnvrtc.so",
                "libnvrtc.so.13",
                "libnvrtc.so.12",
                "libnvrtc.so.11.2",
            };
            for (const char* name : names) {
                std::string p = dir + "/" + name;
                if (access(p.c_str(), R_OK) == 0) {
                    try_preload_builtins(dir);
                    void* h = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
                    if (h) {
                        api->nvrtc_handle = h;
                        LOGv << "Loaded NVRTC from" << p;
                        return true;
                    }
                }
            }
            return false;
        };

        for (const auto& dir : lib_dirs) {
            if (try_open_nvrtc_in_dir(dir)) break;
        }
        if (!api->nvrtc_handle) {
            const char* sys_names[] = {"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2"};
            for (const char* n : sys_names) {
                void* h = dlopen(n, RTLD_LAZY | RTLD_LOCAL);
                if (h) { api->nvrtc_handle = h; break; }
            }
        }
        void* lookup_handle = api->nvrtc_handle ? api->nvrtc_handle : RTLD_DEFAULT;
        if (!api->nvrtc_handle && dlsym(RTLD_DEFAULT, "nvrtcCreateProgram") == nullptr) {
            LOGv << "NVRTC disabled: cannot dlopen libnvrtc.so";
            return;
        }

        auto load_nvrtc = [&](auto& fn, const char* sym) -> bool {
            using FnT = typename std::remove_reference<decltype(fn)>::type;
            fn = reinterpret_cast<FnT>(dlsym(lookup_handle, sym));
            return fn != nullptr;
        };
        if (!load_nvrtc(api->nvrtcVersion, "nvrtcVersion") ||
            !load_nvrtc(api->nvrtcCreateProgram, "nvrtcCreateProgram") ||
            !load_nvrtc(api->nvrtcDestroyProgram, "nvrtcDestroyProgram") ||
            !load_nvrtc(api->nvrtcCompileProgram, "nvrtcCompileProgram") ||
            !load_nvrtc(api->nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize") ||
            !load_nvrtc(api->nvrtcGetProgramLog, "nvrtcGetProgramLog") ||
            !load_nvrtc(api->nvrtcGetPTXSize, "nvrtcGetPTXSize") ||
            !load_nvrtc(api->nvrtcGetPTX, "nvrtcGetPTX")) {
            LOGv << "NVRTC disabled: missing required libnvrtc symbols";
            return;
        }
        // Optional CUBIN API (CUDA 11.1+)
        load_nvrtc(api->nvrtcGetCUBINSize, "nvrtcGetCUBINSize");
        load_nvrtc(api->nvrtcGetCUBIN, "nvrtcGetCUBIN");

        int maj = 0, min = 0;
        if (api->nvrtcVersion(&maj, &min) == NVRTC_SUCCESS) {
            api->version = std::to_string(maj) + "." + std::to_string(min);
            api->version_ok = true;
            LOGv << "NVRTC initialized: version" << maj >> "." >> min;
        } else {
            LOGv << "NVRTC nvrtcVersion failed; persistent NVRTC disk cache disabled";
        }
        api->available = true;
    });
    return *api;
}

#elif defined(IS_ROCM)
struct HiprtcApi {
    void* handle = nullptr;
    bool available = false;
    std::string version;
    decltype(&hiprtcVersion) version_fn = nullptr;
    decltype(&hiprtcCreateProgram) create = nullptr;
    decltype(&hiprtcDestroyProgram) destroy = nullptr;
    decltype(&hiprtcCompileProgram) compile = nullptr;
    decltype(&hiprtcGetProgramLogSize) log_size = nullptr;
    decltype(&hiprtcGetProgramLog) log = nullptr;
    decltype(&hiprtcGetCodeSize) code_size = nullptr;
    decltype(&hiprtcGetCode) code = nullptr;
    std::mutex compile_mu;
};

static HiprtcApi& hiprtc_api() {
    static HiprtcApi api;
    static std::once_flag once;
    std::call_once(once, [] {
        api.handle = dlopen("libhiprtc.so", RTLD_LAZY | RTLD_LOCAL);
        if (!api.handle) api.handle = dlopen("libgalaxyhip.so", RTLD_LAZY | RTLD_LOCAL);
        auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<typename std::remove_reference<decltype(fn)>::type>(
                dlsym(api.handle ? api.handle : RTLD_DEFAULT, name));
            return fn != nullptr;
        };
        if (!load(api.version_fn, "hiprtcVersion") || !load(api.create, "hiprtcCreateProgram") ||
            !load(api.destroy, "hiprtcDestroyProgram") || !load(api.compile, "hiprtcCompileProgram") ||
            !load(api.log_size, "hiprtcGetProgramLogSize") || !load(api.log, "hiprtcGetProgramLog") ||
            !load(api.code_size, "hiprtcGetCodeSize") || !load(api.code, "hiprtcGetCode")) return;
        int major = 0, minor = 0, runtime = 0;
        if (api.version_fn(&major, &minor) != HIPRTC_SUCCESS || hipRuntimeGetVersion(&runtime) != hipSuccess)
            return;
        Dl_info info{};
        struct stat st{};
        if (!dladdr(reinterpret_cast<void*>(api.compile), &info) || !info.dli_fname || stat(info.dli_fname, &st))
            return;
        api.version = std::to_string(major) + "." + std::to_string(minor) + ":" +
            std::to_string(runtime) + ":" + std::to_string(st.st_size) + ":" + std::to_string(st.st_mtime);
        api.available = true;
    });
    return api;
}

// Compilation workers may have a different thread-local default device.
// Require homogeneous visible devices so snapshots always target the same ISA.
static const std::string& detect_hip_arch() {
    static const std::string arch = []() -> std::string {
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return {};
        std::string result;
        for (int d = 0; d < count; ++d) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, d) != hipSuccess || prop.warpSize != 64) return {};
            if (d == 0) result = prop.gcnArchName;
            else if (result != prop.gcnArchName) return {};
        }
        return result;
    }();
    return arch;
}
#endif

#if (defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)) || defined(IS_ROCM)
static NvrtcDType to_nvrtc_dtype(NanoString ns) {
    if (ns == ns_float32) return NvrtcDType::F32;
    if (ns == ns_float64) return NvrtcDType::F64;
    if (ns == ns_float16) return NvrtcDType::F16;
    if (ns == ns_bfloat16) return NvrtcDType::BF16;
    if (ns == ns_int32) return NvrtcDType::I32;
    if (ns == ns_int64) return NvrtcDType::I64;
    if (ns == ns_int8) return NvrtcDType::I8;
    if (ns == ns_uint8) return NvrtcDType::U8;
    if (ns == ns_bool) return NvrtcDType::BOOL;
#ifndef IS_ROCM
    if (ns == ns_int16) return NvrtcDType::I16;
    if (ns == ns_uint16) return NvrtcDType::U16;
    if (ns == ns_uint32) return NvrtcDType::U32;
    if (ns == ns_uint64) return NvrtcDType::U64;
#endif
    return NvrtcDType::INVALID;
}

static int nvrtc_dtype_size(NvrtcDType dt) {
    switch (dt) {
        case NvrtcDType::F32:
        case NvrtcDType::I32:
        case NvrtcDType::U32: return 4;
        case NvrtcDType::F64:
        case NvrtcDType::I64:
        case NvrtcDType::U64: return 8;
        case NvrtcDType::F16:
        case NvrtcDType::BF16:
        case NvrtcDType::I16:
        case NvrtcDType::U16: return 2;
        case NvrtcDType::I8:
        case NvrtcDType::U8:
        case NvrtcDType::BOOL: return 1;
        default: return 0;
    }
}

static bool is_float_dtype(NvrtcDType dt) {
    return dt == NvrtcDType::F32 || dt == NvrtcDType::F64 ||
           dt == NvrtcDType::F16 || dt == NvrtcDType::BF16;
}

static bool is_half_dtype(NvrtcDType dt) {
    return dt == NvrtcDType::F16 || dt == NvrtcDType::BF16;
}

static bool is_ext_int_dtype(NvrtcDType dt) {
    return dt == NvrtcDType::I16 || dt == NvrtcDType::U16
        || dt == NvrtcDType::U32 || dt == NvrtcDType::U64;
}

static bool is_signed_int_dtype(NvrtcDType dt) {
    return dt == NvrtcDType::I8 || dt == NvrtcDType::I16
        || dt == NvrtcDType::I32 || dt == NvrtcDType::I64;
}

static bool is_unsigned_int_dtype(NvrtcDType dt) {
    return dt == NvrtcDType::U8 || dt == NvrtcDType::U16
        || dt == NvrtcDType::U32 || dt == NvrtcDType::U64
        || dt == NvrtcDType::BOOL;
}

static const char* storage_ctype(NvrtcDType dt) {
    switch (dt) {
        case NvrtcDType::F32: return "float";
        case NvrtcDType::F64: return "double";
        case NvrtcDType::F16: return "unsigned short";
        case NvrtcDType::BF16: return "unsigned short";
        case NvrtcDType::I32: return "int";
        case NvrtcDType::U32: return "unsigned int";
        case NvrtcDType::I64: return "long long";
        case NvrtcDType::U64: return "unsigned long long";
        case NvrtcDType::I16: return "short";
        case NvrtcDType::U16: return "unsigned short";
        case NvrtcDType::I8: return "signed char";
        case NvrtcDType::U8: return "unsigned char";
        case NvrtcDType::BOOL: return "unsigned char";
        default: return "void";
    }
}

static const char* vec4_ctype(NvrtcDType dt) {
    switch (dt) {
        case NvrtcDType::F32: return "float4";
        case NvrtcDType::I32: return "int4";
        case NvrtcDType::U32: return "uint4";
        case NvrtcDType::I16: return "short4";
        case NvrtcDType::U16:
        case NvrtcDType::F16:
        case NvrtcDType::BF16: return "ushort4";
        case NvrtcDType::I8: return "char4";
        case NvrtcDType::U8:
        case NvrtcDType::BOOL: return "uchar4";
        default: return nullptr;
    }
}

static const char* nvrtc_raw_pack_ctype(NvrtcDType dt, int vec_width) {
    const int bytes = nvrtc_dtype_size(dt) * vec_width;
    if (bytes == 16) return "uint4";
    if (bytes == 8) return "uint2";
    if (bytes == 4) return "unsigned int";
    if (bytes == 2) return "unsigned short";
    return nullptr;
}

static const char* nvrtc_pack_ctype(NvrtcDType dt, int vec_width) {
    if (vec_width == 4) return vec4_ctype(dt);
    return nvrtc_raw_pack_ctype(dt, vec_width);
}

static bool unary_op_supported(NanoString op, NvrtcDType tx, NvrtcDType ty) {
    if (tx == NvrtcDType::INVALID || ty == NvrtcDType::INVALID) return false;
    if (op == ns_cast || op == ns_conj) {
        if (ty == NvrtcDType::BF16 && (tx == NvrtcDType::U32 || tx == NvrtcDType::U64))
            return false;
        return true;
    }
    if (op == ns_logical_not) return true;
#ifndef IS_ROCM
    if (op == ns_isnan || op == ns_isinf || op == ns_isfinite) return ty == NvrtcDType::BOOL;
#endif
    if (op == ns_bitwise_not) return !is_float_dtype(tx) && !is_float_dtype(ty);
    if (op == ns_abs) return tx == ty || (is_float_dtype(tx) && is_float_dtype(ty));
    if (op == ns_negative) return tx != NvrtcDType::BOOL && ty != NvrtcDType::BOOL;
    if (op == ns_relu) return true;
    if (op == ns_round_int || op == ns_floor_int || op == ns_ceil_int)
        return is_float_dtype(tx) && (ty == NvrtcDType::I32 || ty == NvrtcDType::I64);
    if (op == ns_exp || op == ns_log || op == ns_log1p || op == ns_sqrt ||
        op == ns_round || op == ns_floor || op == ns_ceil ||
        op == ns_sin || op == ns_asin || op == ns_sinh || op == ns_asinh ||
        op == ns_cos || op == ns_acos || op == ns_cosh || op == ns_acosh ||
        op == ns_tan || op == ns_atan || op == ns_tanh || op == ns_atanh ||
        op == ns_sigmoid || op == ns_erf || op == ns_erfinv) {
        return is_float_dtype(ty);
    }
    return false;
}

static bool binary_op_supported(NanoString op, NvrtcDType tx, NvrtcDType ty, NvrtcDType tz) {
    if (tx == NvrtcDType::INVALID || ty == NvrtcDType::INVALID || tz == NvrtcDType::INVALID)
        return false;
    if (op == ns_divide && !is_float_dtype(tz)) return false;
    // Preserve native half operand conversion & BF16 rounding policies for newly
    // added integer dtypes (mixed half/int ops and U32/U64 -> BF16).
    if ((is_half_dtype(tx) || is_half_dtype(ty) || is_half_dtype(tz))
            && (is_ext_int_dtype(tx) || is_ext_int_dtype(ty) || is_ext_int_dtype(tz))) {
        return false;
    }
    // Preserve native C++ left-operand signedness/width on mixed shifts with
    // newly added integer dtypes.
    if ((op == ns_left_shift || op == ns_right_shift)
            && (is_ext_int_dtype(tx) || is_ext_int_dtype(ty) || is_ext_int_dtype(tz))
            && (tx != ty || ty != tz)) {
        return false;
    }
    // Native CUDA applies C++ 32-bit/64-bit unsigned promotion for mixed
    // (U32/U64, signed-int) pairs before widening, whereas NVRTC widens to
    // I64 first. Exclude mixed (U32/U64, signed-int) binary ops for exact parity.
    if (!is_float_dtype(tx) && !is_float_dtype(ty) && tx != ty
            && (((tx == NvrtcDType::U32 || tx == NvrtcDType::U64) && is_signed_int_dtype(ty))
                || ((ty == NvrtcDType::U32 || ty == NvrtcDType::U64) && is_signed_int_dtype(tx)))) {
        return false;
    }
    if (tz == NvrtcDType::BOOL) {
        return op == ns_less || op == ns_less_equal ||
               op == ns_greater || op == ns_greater_equal ||
               op == ns_equal || op == ns_not_equal ||
               op == ns_logical_and || op == ns_logical_or || op == ns_logical_xor ||
               op == ns_bitwise_and || op == ns_bitwise_or || op == ns_bitwise_xor ||
               op == ns_add || op == ns_subtract || op == ns_multiply ||
               op == ns_maximum || op == ns_minimum;
    }
    if ((op == ns_floor_divide || op == ns_mod || op == ns_fmod)
            && !is_float_dtype(tz) && !is_signed_int_dtype(tz)
            && (is_signed_int_dtype(tx) || is_signed_int_dtype(ty))) {
        return false;
    }
    if (op == ns_add || op == ns_subtract || op == ns_multiply || op == ns_divide ||
        op == ns_floor_divide || op == ns_mod || op == ns_fmod || op == ns_pow ||
        op == ns_maximum || op == ns_minimum ||
        op == ns_less || op == ns_less_equal || op == ns_greater || op == ns_greater_equal ||
        op == ns_equal || op == ns_not_equal ||
        op == ns_logical_and || op == ns_logical_or || op == ns_logical_xor)
        return true;
    if (op == ns_bitwise_and || op == ns_bitwise_or || op == ns_bitwise_xor ||
        op == ns_left_shift || op == ns_right_shift) {
        return !is_float_dtype(tx) && !is_float_dtype(ty) && !is_float_dtype(tz);
    }
    return false;
}

#ifdef IS_ROCM
static bool hiprtc_narrow_int(NvrtcDType dtype) {
    return dtype == NvrtcDType::I8 || dtype == NvrtcDType::U8;
}

static bool hiprtc_unary_supported(NanoString op, NvrtcDType tx, NvrtcDType ty) {
    if (op == ns_cast) {
        // Keep direct half/integer conversions with hipcc. The HIP half
        // constructors/conversion operators need not go through float.
        return (!is_half_dtype(tx) && !is_half_dtype(ty)) || tx == ty ||
            tx == NvrtcDType::F32 || ty == NvrtcDType::F32 ||
            (is_half_dtype(tx) && is_half_dtype(ty));
    }
    if (op == ns_logical_not) return ty == NvrtcDType::BOOL;
    if (op == ns_isnan || op == ns_isinf || op == ns_isfinite)
        // fp_class_compute.h widens both HIP half types to float for its
        // integer bit tests. Widening preserves the original FP class.
        return (tx == NvrtcDType::F32 || is_half_dtype(tx)) && ty == NvrtcDType::BOOL;
    // These hipcc expressions can leave an int temporary in a fused loop.
    if (hiprtc_narrow_int(ty) && (op == ns_abs || op == ns_negative || op == ns_bitwise_not))
        return false;
    if (tx == ty && (op == ns_abs || op == ns_relu || op == ns_conj ||
                     (op == ns_negative && tx != NvrtcDType::BOOL) ||
                     (op == ns_bitwise_not && !is_float_dtype(tx)))) return true;
    if (tx != NvrtcDType::F32 && !is_half_dtype(tx)) return false;
    if (op == ns_round_int || op == ns_floor_int || op == ns_ceil_int)
        return tx == NvrtcDType::F32 && (ty == NvrtcDType::I32 || ty == NvrtcDType::I64);
    // FP16OpType computes the same-type transcendental operations in
    // float, except for FP16 log/exp/sqrt which use native half intrinsics.
    // Keep narrow sigmoid (whose clamp uses half min) on the external
    // compiler until its NaN semantics are matched. For a widened FP32
    // result, FP16OpType selects the common FP32 table and casts the input
    // to float before evaluation.
    if (tx == ty && is_half_dtype(tx))
        return op != ns_sigmoid && unary_op_supported(op, tx, ty);
    return ty == NvrtcDType::F32 && unary_op_supported(op, tx, ty);
}

static bool hiprtc_binary_supported(NanoString op, NvrtcDType tx, NvrtcDType ty, NvrtcDType tz) {
    if (op == ns_logical_and || op == ns_logical_or || op == ns_logical_xor) return true;
    if (op == ns_less || op == ns_less_equal || op == ns_greater ||
        op == ns_greater_equal || op == ns_equal || op == ns_not_equal) {
        // The hipcc narrow comparison table can round a mixed operand to
        // half before comparing. Do not use the ordinary C++ promotion there.
        return tx == ty || (!is_half_dtype(tx) && !is_half_dtype(ty));
    }
    // hipcc's fused intermediates use auto. If C++ integral promotion is
    // wider than the declared result, the next op can observe the promoted
    // value (e.g. uint8(255) + 3 followed by an int32 cast gives 258).
    const bool narrows_promoted_int = hiprtc_narrow_int(tz) ||
        (tz == NvrtcDType::I32 && (tx == NvrtcDType::I64 || ty == NvrtcDType::I64));
    if (op == ns_add || op == ns_subtract || op == ns_multiply) {
        if (narrows_promoted_int) return false;
        if (tz == NvrtcDType::BOOL) return tx == ty && op != ns_subtract;
        if (is_half_dtype(tz))
            return hiprtc_unary_supported(ns_cast, tx, tz) &&
                   hiprtc_unary_supported(ns_cast, ty, tz);
        return tz == NvrtcDType::F32 || (!is_float_dtype(tx) && !is_float_dtype(ty));
    }
    if (op == ns_divide) return tz == NvrtcDType::F32;
    if (op == ns_pow) return tx == NvrtcDType::F32 && ty == tx && tz == tx;
    if (op == ns_maximum || op == ns_minimum)
        return !is_half_dtype(tz) || (tx == tz && ty == tz);
    if (op == ns_bitwise_and || op == ns_bitwise_or || op == ns_bitwise_xor)
        return !narrows_promoted_int && (tz != NvrtcDType::BOOL || (tx == tz && ty == tz));
    // Unlike most arithmetic, C++ shifts take their result width from
    // the left operand, not the common promoted type. Only admit shifts
    // for which the shared emitter cannot change either operand's type.
    if (op == ns_left_shift || op == ns_right_shift)
        return tx == ty && ty == tz && (tz == NvrtcDType::I32 || tz == NvrtcDType::I64);
    if (op == ns_mod || op == ns_fmod || op == ns_floor_divide)
        return tz != NvrtcDType::BOOL && !is_half_dtype(tz);
    return false;
}
#endif

// Convert expression of dtype `src` to `dst` in storage C type.
static std::string emit_cast(const std::string& expr, NvrtcDType src, NvrtcDType dst) {
    if (src == dst) return expr;
    // Step 1: decode half/bf16 to float if needed
    std::string fval = expr;
    if (src == NvrtcDType::F16) fval = "_jt_f16_to_f32(" + expr + ")";
    else if (src == NvrtcDType::BF16) fval = "_jt_bf16_to_f32(" + expr + ")";

    // Step 2: encode to dst
    if (dst == NvrtcDType::F16) return "_jt_f32_to_f16((float)(" + fval + "))";
    if (dst == NvrtcDType::BF16) return "_jt_f32_to_bf16((float)(" + fval + "))";
    if (dst == NvrtcDType::BOOL) return "(unsigned char)((" + fval + ") != 0)";
    if (dst == NvrtcDType::U8 &&
            (src == NvrtcDType::F32 || src == NvrtcDType::F64 ||
             src == NvrtcDType::F16 || src == NvrtcDType::BF16)) {
        return "((unsigned char)((long long)(" + fval + ")))";
    }
    return "((" + std::string(storage_ctype(dst)) + ")(" + fval + "))";
}

static std::string emit_as_float(const std::string& expr, NvrtcDType src) {
    if (src == NvrtcDType::F16) return "_jt_f16_to_f32(" + expr + ")";
    if (src == NvrtcDType::BF16) return "_jt_bf16_to_f32(" + expr + ")";
    if (src == NvrtcDType::F32) return expr;
    return "((float)(" + expr + "))";
}

static std::string emit_as_double(const std::string& expr, NvrtcDType src) {
    if (src == NvrtcDType::F16) return "((double)_jt_f16_to_f32(" + expr + "))";
    if (src == NvrtcDType::BF16) return "((double)_jt_bf16_to_f32(" + expr + "))";
    if (src == NvrtcDType::F64) return expr;
    return "((double)(" + expr + "))";
}

static std::string emit_as_bool(const std::string& expr, NvrtcDType src) {
    if (src == NvrtcDType::F16) return "(_jt_f16_to_f32(" + expr + ") != 0.0f)";
    if (src == NvrtcDType::BF16) return "(_jt_bf16_to_f32(" + expr + ") != 0.0f)";
    return "((" + expr + ") != 0)";
}

static std::string emit_from_float(const std::string& expr, NvrtcDType dst) {
    if (dst == NvrtcDType::F32) return expr;
    if (dst == NvrtcDType::F16) return "_jt_f32_to_f16(" + expr + ")";
    if (dst == NvrtcDType::BF16) return "_jt_f32_to_bf16(" + expr + ")";
    if (dst == NvrtcDType::BOOL) return "(unsigned char)((" + expr + ") != 0.0f)";
    if (dst == NvrtcDType::U8) return "((unsigned char)((long long)(" + expr + ")))";
    return "((" + std::string(storage_ctype(dst)) + ")(" + expr + "))";
}

static std::string emit_unary_expr(NanoString op, const std::string& x, NvrtcDType tx, NvrtcDType ty) {
    if (op == ns_cast) return emit_cast(x, tx, ty);
    if (op == ns_conj) return emit_cast(x, tx, ty);
    if (op == ns_logical_not) return "(unsigned char)(!" + emit_as_bool(x, tx) + ")";
#ifdef IS_ROCM
    // Same bit tests as the hipcc fp_class_compute.h helpers, including NaNs
    // with either sign and subnormal finite values.
    if (op == ns_isnan || op == ns_isinf || op == ns_isfinite) {
        const char* cmp = op == ns_isnan ? " > " : op == ns_isinf ? " == " : " < ";
        return "((__float_as_uint(" + emit_as_float(x, tx) + ") & 0x7fffffffu)" + cmp + "0x7f800000u)";
    }
#else
    if (op == ns_isnan || op == ns_isinf || op == ns_isfinite) {
        if (tx == NvrtcDType::F32) {
            if (op == ns_isnan) return "(unsigned char)((__float_as_uint(" + x + ") & 0x7fffffffu) > 0x7f800000u)";
            if (op == ns_isinf) return "(unsigned char)((__float_as_uint(" + x + ") & 0x7fffffffu) == 0x7f800000u)";
            return "(unsigned char)((__float_as_uint(" + x + ") & 0x7f800000u) != 0x7f800000u)";
        }
        if (tx == NvrtcDType::F64) {
            std::string b = "((unsigned long long)__double_as_longlong(" + x + "))";
            if (op == ns_isnan) return "(unsigned char)((" + b + " & 0x7fffffffffffffffull) > 0x7ff0000000000000ull)";
            if (op == ns_isinf) return "(unsigned char)((" + b + " & 0x7fffffffffffffffull) == 0x7ff0000000000000ull)";
            return "(unsigned char)((" + b + " & 0x7ff0000000000000ull) != 0x7ff0000000000000ull)";
        }
        if (tx == NvrtcDType::F16) {
            if (op == ns_isnan) return "(unsigned char)(((unsigned int)(" + x + ") & 0x7fffu) > 0x7c00u)";
            if (op == ns_isinf) return "(unsigned char)(((unsigned int)(" + x + ") & 0x7fffu) == 0x7c00u)";
            return "(unsigned char)(((unsigned int)(" + x + ") & 0x7c00u) != 0x7c00u)";
        }
        if (tx == NvrtcDType::BF16) {
            if (op == ns_isnan) return "(unsigned char)(((unsigned int)(" + x + ") & 0x7fffu) > 0x7f80u)";
            if (op == ns_isinf) return "(unsigned char)(((unsigned int)(" + x + ") & 0x7fffu) == 0x7f80u)";
            return "(unsigned char)(((unsigned int)(" + x + ") & 0x7f80u) != 0x7f80u)";
        }
        return op == ns_isfinite ? "(unsigned char)1" : "(unsigned char)0";
    }
#endif
    if (op == ns_bitwise_not) {
        if (ty == NvrtcDType::BOOL) return "(unsigned char)(!" + emit_as_bool(x, tx) + ")";
        return "((" + std::string(storage_ctype(ty)) + ")(~(" + emit_cast(x, tx, ty) + ")))";
    }
    if (op == ns_negative) {
        if (is_half_dtype(ty)) return emit_from_float("(-" + emit_as_float(x, tx) + ")", ty);
        return "((" + std::string(storage_ctype(ty)) + ")(-" + emit_cast(x, tx, ty) + "))";
    }
    if (op == ns_abs) {
        if (ty == NvrtcDType::F32) return "fabsf(" + emit_as_float(x, tx) + ")";
        if (ty == NvrtcDType::F64) return "fabs(" + emit_as_double(x, tx) + ")";
        if (is_half_dtype(ty)) return emit_from_float("fabsf(" + emit_as_float(x, tx) + ")", ty);
        if (is_signed_int_dtype(ty)) {
            std::string vx = emit_cast(x, tx, ty);
            if (ty == NvrtcDType::I64)
                return "((" + vx + ") < 0 ? (long long)(0ull - (unsigned long long)(" + vx + ")) : (" + vx + "))";
            return "((" + vx + ") < 0 ? (" + std::string(storage_ctype(ty)) + ")(0u - (unsigned int)(" + vx + ")) : (" + vx + "))";
        }
        return emit_cast(x, tx, ty);
    }
    if (op == ns_relu) {
        if (is_half_dtype(ty)) {
            std::string f = emit_as_float(x, tx);
            return emit_from_float("((" + f + ") < 0.0f ? 0.0f : (" + f + "))", ty);
        }
        std::string vx = emit_cast(x, tx, ty);
        if (ty == NvrtcDType::F32 || ty == NvrtcDType::F64) {
            return "((" + vx + ") < 0 ? (" + std::string(storage_ctype(ty)) + ")0 : (" + vx + "))";
        }
        return "((" + vx + ") > 0 ? (" + vx + ") : (" + std::string(storage_ctype(ty)) + ")0)";
    }
    if (op == ns_round_int) return "((" + std::string(storage_ctype(ty)) + ")roundf(" + emit_as_float(x, tx) + "))";
    if (op == ns_floor_int) return "((" + std::string(storage_ctype(ty)) + ")floorf(" + emit_as_float(x, tx) + "))";
    if (op == ns_ceil_int) return "((" + std::string(storage_ctype(ty)) + ")ceilf(" + emit_as_float(x, tx) + "))";

    if (op == ns_sigmoid) {
        if (ty == NvrtcDType::F64) {
            std::string d = emit_as_double(x, tx);
            return "(1.0 / (1.0 + exp(-(" + d + "))))";
        }
        std::string f = emit_as_float(x, tx);
        if (ty == NvrtcDType::F16) {
            return "_jt_f32_to_f16(1.0f / (1.0f + expf(-(" + f + "))))";
        }
        if (ty == NvrtcDType::BF16) {
            return "_jt_f32_to_bf16(1.0f / (1.0f + expf(-(" + f + "))))";
        }
        return "(1.0f / (1.0f + expf(-(" + f + "))))";
    }

    auto math_fn = [&](const char* f32_fn, const char* f64_fn) -> std::string {
        if (ty == NvrtcDType::F64) return std::string(f64_fn) + "(" + emit_as_double(x, tx) + ")";
        std::string res = std::string(f32_fn) + "(" + emit_as_float(x, tx) + ")";
        return emit_from_float(res, ty);
    };

#ifdef IS_ROCM
    if (tx == NvrtcDType::F16 && ty == tx) {
        // Do not substitute float opmath for the HIP half intrinsics: it
        // can change rounding and lower to a different device routine.
        const char* fn = op == ns_exp ? "hexp" : op == ns_log ? "hlog" : op == ns_sqrt ? "hsqrt" : nullptr;
        if (fn) return std::string("__half_as_ushort(") + fn + "(__ushort_as_half(" + x + ")))";
    }
#endif
    if (op == ns_exp) return math_fn("expf", "exp");
    if (op == ns_log) return math_fn("logf", "log");
    if (op == ns_log1p) return math_fn("log1pf", "log1p");
    if (op == ns_sqrt) return math_fn("sqrtf", "sqrt");
    if (op == ns_round) return math_fn("rintf", "rint");
    if (op == ns_floor) return math_fn("floorf", "floor");
    if (op == ns_ceil) return math_fn("ceilf", "ceil");
    if (op == ns_sin) return math_fn("sinf", "sin");
    if (op == ns_asin) return math_fn("asinf", "asin");
    if (op == ns_sinh) return math_fn("sinhf", "sinh");
    if (op == ns_asinh) return math_fn("asinhf", "asinh");
    if (op == ns_cos) return math_fn("cosf", "cos");
    if (op == ns_acos) return math_fn("acosf", "acos");
    if (op == ns_cosh) return math_fn("coshf", "cosh");
    if (op == ns_acosh) return math_fn("acoshf", "acosh");
    if (op == ns_tan) return math_fn("tanf", "tan");
    if (op == ns_atan) return math_fn("atanf", "atan");
    if (op == ns_tanh) return math_fn("tanhf", "tanh");
    if (op == ns_atanh) return math_fn("atanhf", "atanh");
    if (op == ns_erf) return math_fn("erff", "erf");
    if (op == ns_erfinv) return math_fn("erfinvf", "erfinv");
    return emit_cast(x, tx, ty);
}

static std::string emit_binary_expr(
    NanoString op,
    const std::string& x, NvrtcDType tx,
    const std::string& y, NvrtcDType ty,
    NvrtcDType tz
) {
    if (op == ns_logical_and)
        return "(unsigned char)(" + emit_as_bool(x, tx) + " && " + emit_as_bool(y, ty) + ")";
    if (op == ns_logical_or)
        return "(unsigned char)(" + emit_as_bool(x, tx) + " || " + emit_as_bool(y, ty) + ")";
    if (op == ns_logical_xor)
        return "(unsigned char)(" + emit_as_bool(x, tx) + " != " + emit_as_bool(y, ty) + ")";

    // Comparisons
    auto emit_cmp = [&](const char* cmp) -> std::string {
        std::string a, b;
        if (tx == NvrtcDType::F64 || ty == NvrtcDType::F64) {
            a = emit_as_double(x, tx);
            b = emit_as_double(y, ty);
        } else if (is_float_dtype(tx) || is_float_dtype(ty)) {
            a = emit_as_float(x, tx);
            b = emit_as_float(y, ty);
        } else if (tx == ty) {
            a = x;
            b = y;
        } else if (!is_signed_int_dtype(tx) && !is_signed_int_dtype(ty)) {
            a = "((unsigned long long)(" + x + "))";
            b = "((unsigned long long)(" + y + "))";
        } else {
            a = "((long long)(" + x + "))";
            b = "((long long)(" + y + "))";
        }
        return "(unsigned char)((" + a + ") " + cmp + " (" + b + "))";
    };
    if (op == ns_less) return emit_cmp("<");
    if (op == ns_less_equal) return emit_cmp("<=");
    if (op == ns_greater) return emit_cmp(">");
    if (op == ns_greater_equal) return emit_cmp(">=");
    if (op == ns_equal) return emit_cmp("==");
    if (op == ns_not_equal) return emit_cmp("!=");

    // Arithmetic ops (+, -, *, /)
    if (tz == NvrtcDType::BOOL) {
        if (op == ns_add || op == ns_maximum)
            return "(unsigned char)(" + emit_as_bool(x, tx) + " || " + emit_as_bool(y, ty) + ")";
        if (op == ns_multiply || op == ns_minimum)
            return "(unsigned char)(" + emit_as_bool(x, tx) + " && " + emit_as_bool(y, ty) + ")";
        if (op == ns_subtract)
            return "(unsigned char)(" + emit_as_bool(x, tx) + " != " + emit_as_bool(y, ty) + ")";
    }
    auto emit_arith = [&](const char* sym) -> std::string {
        if (is_half_dtype(tz)) {
#ifdef IS_ROCM
            // FP16OpType casts mixed operands to the result's half type
            // before the arithmetic, not just the result afterwards.
            std::string a = emit_as_float(emit_cast(x, tx, tz), tz);
            std::string b = emit_as_float(emit_cast(y, ty, tz), tz);
#else
            std::string a = emit_as_float(x, tx);
            std::string b = emit_as_float(y, ty);
#endif
            return emit_from_float("((" + a + ") " + sym + " (" + b + "))", tz);
        }
        std::string a = emit_cast(x, tx, tz);
        std::string b = emit_cast(y, ty, tz);
#ifdef IS_ROCM
        if (op != ns_divide && !is_half_dtype(tx) && !is_half_dtype(ty)) {
            // The non-half add/sub/mul table uses C++ operand promotions
            // before conversion to the destination, unlike divide.
            a = x;
            b = y;
        }
#endif
        if (tz == NvrtcDType::U16) {
            return "((unsigned short)(((unsigned int)(" + a + ")) " + sym + " ((unsigned int)(" + b + "))))";
        }
        return "((" + std::string(storage_ctype(tz)) + ")((" + a + ") " + sym + " (" + b + ")))";
    };
    if (op == ns_add) return emit_arith("+");
    if (op == ns_subtract) return emit_arith("-");
    if (op == ns_multiply) return emit_arith("*");
    if (op == ns_divide) return emit_arith("/");

    if (op == ns_maximum || op == ns_minimum) {
        const char* fn = (op == ns_maximum) ? "_jt_max" : "_jt_min";
        if (is_half_dtype(tz)) {
            return emit_from_float(
                std::string(fn) + "_f32(" + emit_as_float(x, tx) + ", " + emit_as_float(y, ty) + ")", tz);
        }
        if (tz == NvrtcDType::F32)
            return std::string(fn) + "_f32(" + emit_as_float(x, tx) + ", " + emit_as_float(y, ty) + ")";
        if (tz == NvrtcDType::F64)
            return std::string(fn) + "_f64(" + emit_as_double(x, tx) + ", " + emit_as_double(y, ty) + ")";
        std::string a = emit_cast(x, tx, tz);
        std::string b = emit_cast(y, ty, tz);
        const char* cmp = (op == ns_maximum) ? ">" : "<";
        return "((" + a + ") " + cmp + " (" + b + ") ? (" + a + ") : (" + b + "))";
    }

    if (op == ns_pow) {
        auto emit_pow_f32 = [&]() -> std::string {
            const std::string fx = emit_as_float(x, tx);
            if (is_signed_int_dtype(ty))
                return "_jt_signed_pow_f32_i64(" + fx + ", ((long long)(" + y + ")))";
            if (is_unsigned_int_dtype(ty))
                return "_jt_signed_pow_f32_u64(" + fx + ", ((unsigned long long)(" + y + ")))";
            return "_jt_signed_pow_f32(" + fx + ", " + emit_as_float(y, ty) + ")";
        };
        auto emit_pow_f64 = [&]() -> std::string {
            const std::string dx = emit_as_double(x, tx);
            if (is_signed_int_dtype(ty))
                return "_jt_signed_pow_f64_i64(" + dx + ", ((long long)(" + y + ")))";
            if (is_unsigned_int_dtype(ty))
                return "_jt_signed_pow_f64_u64(" + dx + ", ((unsigned long long)(" + y + ")))";
            return "_jt_signed_pow_f64(" + dx + ", " + emit_as_double(y, ty) + ")";
        };
        if (is_half_dtype(tz)) {
            return emit_from_float(emit_pow_f32(), tz);
        }
        if (tz == NvrtcDType::F32) {
            return emit_pow_f32();
        }
        if (tz == NvrtcDType::F64) return emit_pow_f64();
        if (!is_float_dtype(tz) && !is_float_dtype(tx) && !is_float_dtype(ty)) {
            const std::string b_expr = is_signed_int_dtype(tx)
                ? ("((unsigned long long)(long long)(" + x + "))")
                : ("((unsigned long long)(" + x + "))");
            const std::string e_expr = is_signed_int_dtype(ty)
                ? ("((unsigned long long)(long long)(" + y + "))")
                : ("((unsigned long long)(" + y + "))");
            const std::string base_neg1 = is_signed_int_dtype(tx)
                ? ("(((long long)(" + x + ")) == -1ll)")
                : "false";
            const std::string exp_neg = is_signed_int_dtype(ty)
                ? ("(((long long)(" + y + ")) < 0ll)")
                : "false";
            std::string call = "_jt_pow_int(" + b_expr + ", " + e_expr + ", " + base_neg1 + ", " + exp_neg + ")";
            if (tz == NvrtcDType::BOOL)
                return "((unsigned char)(" + call + " != 0ull))";
            return "((" + std::string(storage_ctype(tz)) + ")(" + call + "))";
        }
        std::string d = emit_pow_f64();
        return "((" + std::string(storage_ctype(tz)) + ")(" + d + "))";
    }

    if (op == ns_floor_divide) {
        if (is_half_dtype(tz))
            return emit_from_float("_jt_floor_div_f32(" + emit_as_float(x, tx) + ", " + emit_as_float(y, ty) + ")", tz);
        if (tz == NvrtcDType::F32)
            return "_jt_floor_div_f32(" + emit_as_float(x, tx) + ", " + emit_as_float(y, ty) + ")";
        if (tz == NvrtcDType::F64)
            return "_jt_floor_div_f64(" + emit_as_double(x, tx) + ", " + emit_as_double(y, ty) + ")";
        std::string a = emit_cast(x, tx, tz);
        std::string b = emit_cast(y, ty, tz);
        if (tz == NvrtcDType::I32) return "_jt_floor_div_i32(" + a + ", " + b + ")";
        if (tz == NvrtcDType::I64) return "_jt_floor_div_i64(" + a + ", " + b + ")";
        if (tz == NvrtcDType::I8) return "(signed char)_jt_floor_div_i32((int)(" + a + "), (int)(" + b + "))";
        if (tz == NvrtcDType::I16) return "(short)_jt_floor_div_i32((int)(" + a + "), (int)(" + b + "))";
        return "((" + b + ") == 0 ? (" + std::string(storage_ctype(tz)) + ")0 : (" + std::string(storage_ctype(tz)) + ")((" + a + ") / (" + b + ")))";
    }

    if (op == ns_mod) {
        if (is_half_dtype(tz))
            return emit_from_float("_jt_floor_mod_f32(" + emit_as_float(x, tx) + ", " + emit_as_float(y, ty) + ")", tz);
        if (tz == NvrtcDType::F32)
            return "_jt_floor_mod_f32(" + emit_as_float(x, tx) + ", " + emit_as_float(y, ty) + ")";
        if (tz == NvrtcDType::F64)
            return "_jt_floor_mod_f64(" + emit_as_double(x, tx) + ", " + emit_as_double(y, ty) + ")";
        std::string a = emit_cast(x, tx, tz);
        std::string b = emit_cast(y, ty, tz);
        if (tz == NvrtcDType::I32) return "_jt_floor_mod_i32(" + a + ", " + b + ")";
        if (tz == NvrtcDType::I64) return "_jt_floor_mod_i64(" + a + ", " + b + ")";
        if (tz == NvrtcDType::I8) return "(signed char)_jt_floor_mod_i32((int)(" + a + "), (int)(" + b + "))";
        if (tz == NvrtcDType::I16) return "(short)_jt_floor_mod_i32((int)(" + a + "), (int)(" + b + "))";
        return "((" + b + ") == 0 ? (" + std::string(storage_ctype(tz)) + ")0 : (" + std::string(storage_ctype(tz)) + ")((" + a + ") % (" + b + ")))";
    }

    if (op == ns_fmod) {
        if (is_half_dtype(tz))
            return emit_from_float("fmodf(" + emit_as_float(x, tx) + ", " + emit_as_float(y, ty) + ")", tz);
        if (tz == NvrtcDType::F32)
            return "fmodf(" + emit_as_float(x, tx) + ", " + emit_as_float(y, ty) + ")";
        if (tz == NvrtcDType::F64)
            return "fmod(" + emit_as_double(x, tx) + ", " + emit_as_double(y, ty) + ")";
        std::string a = emit_cast(x, tx, tz);
        std::string b = emit_cast(y, ty, tz);
        if (tz == NvrtcDType::I32) return "_jt_fmod_i32(" + a + ", " + b + ")";
        if (tz == NvrtcDType::I64) return "_jt_fmod_i64(" + a + ", " + b + ")";
        if (tz == NvrtcDType::I8) return "(signed char)_jt_fmod_i32((int)(" + a + "), (int)(" + b + "))";
        if (tz == NvrtcDType::I16) return "(short)_jt_fmod_i32((int)(" + a + "), (int)(" + b + "))";
        return "((" + b + ") == 0 ? (" + std::string(storage_ctype(tz)) + ")0 : (" + std::string(storage_ctype(tz)) + ")((" + a + ") % (" + b + ")))";
    }

    // Bitwise & shift
    auto emit_bit = [&](const char* sym) -> std::string {
        if (tz == NvrtcDType::BOOL) {
            return "(unsigned char)((" + emit_as_bool(x, tx) + ") " + sym + " (" + emit_as_bool(y, ty) + "))";
        }
        std::string a = emit_cast(x, tx, tz);
        std::string b = emit_cast(y, ty, tz);
        return "((" + std::string(storage_ctype(tz)) + ")((" + a + ") " + sym + " (" + b + ")))";
    };
    if (op == ns_bitwise_and) return emit_bit("&");
    if (op == ns_bitwise_or) return emit_bit("|");
    if (op == ns_bitwise_xor) return emit_bit("^");
    if (op == ns_left_shift) return emit_bit("<<");
    if (op == ns_right_shift) return emit_bit(">>");

    return emit_cast(x, tx, tz);
}

#ifndef IS_ROCM
static std::atomic<int> g_cu_dev_sm_cache[64]{};

static int query_cu_device_sm_arch(CUdevice dev) {
    if (dev >= 0 && dev < 64) {
        int cached = g_cu_dev_sm_cache[dev].load(std::memory_order_relaxed);
        if (cached > 0) return cached;
    }
    auto& api = nvrtc_api();
    int maj = 0, min = 0;
    if (api.cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) == CUDA_SUCCESS &&
        api.cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) == CUDA_SUCCESS &&
        maj > 0) {
        int sm = maj * 10 + min;
        if (dev >= 0 && dev < 64) g_cu_dev_sm_cache[dev].store(sm, std::memory_order_relaxed);
        return sm;
    }
    return 0;
}

static int detect_device_sm_arch(int device_id) {
    auto& api = nvrtc_api();
    if (api.available && api.cuDeviceGet && device_id >= 0) {
        CUdevice dev = 0;
        if (api.cuDeviceGet(&dev, device_id) == CUDA_SUCCESS) {
            int sm = query_cu_device_sm_arch(dev);
            if (sm > 0) return sm;
        }
    }
    if (!cuda_archs.empty()) {
        if (device_id >= 0 && (size_t)device_id < cuda_archs.size() && cuda_archs[device_id] > 0)
            return cuda_archs[device_id];
        if (cuda_archs[0] > 0) return cuda_archs[0];
    }
    return 0;
}

static int detect_sm_arch() {
    auto& api = nvrtc_api();
    if (api.available) {
        CUcontext ctx = nullptr;
        CUdevice dev = 0;
        if (api.cuCtxGetCurrent(&ctx) == CUDA_SUCCESS && ctx &&
            api.cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
            int sm = query_cu_device_sm_arch(dev);
            if (sm > 0) return sm;
        }
    }
    if (!cuda_archs.empty()) {
        int dev = current_device();
        if (dev >= 0 && (size_t)dev < cuda_archs.size() && cuda_archs[dev] > 0)
            return cuda_archs[dev];
        if (cuda_archs[0] > 0) return cuda_archs[0];
    }
    return 0;
}

#endif

static std::string extract_math_policy(const std::string& jit_key) {
    for (const auto& kv : parse_jit_keys(jit_key)) {
        if (kv.first == "JIT_cuda_math") return kv.second;
    }
    return runtime_flag_cuda_kernel_math();
}

#ifdef IS_ROCM
static const char* kRtcConversions = R"HIP(
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
__device__ __forceinline__ float _jt_f16_to_f32(unsigned short h) {
    return __half2float(__ushort_as_half(h));
}
__device__ __forceinline__ unsigned short _jt_f32_to_f16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}
__device__ __forceinline__ float _jt_bf16_to_f32(unsigned short b) {
    hip_bfloat16 h;
    h.data = b;
    return float(h);
}
__device__ __forceinline__ unsigned short _jt_f32_to_bf16(float f) {
    return hip_bfloat16(f).data;
}
)HIP";
#else
static const char* kRtcConversions = R"CUDA(
__device__ __forceinline__ float _jt_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short _jt_f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float _jt_bf16_to_f32(unsigned short b) {
    unsigned int u = ((unsigned int)b) << 16;
    return __uint_as_float(u);
}
__device__ __forceinline__ unsigned short _jt_f32_to_bf16(float f) {
#if __CUDA_ARCH__ >= 800
    unsigned short b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(f));
    return b;
#else
    unsigned int bits = __float_as_uint(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    unsigned int lsb = (bits >> 16) & 1u;
    return (unsigned short)((bits + 0x7fffu + lsb) >> 16);
#endif
}
)CUDA";
#endif
static const char* kNvrtcPrelude = R"CUDA(__device__ __forceinline__ float _jt_max_f32(float a, float b) {
    return ((a > b) | (a != a)) ? a : b;
}
__device__ __forceinline__ float _jt_min_f32(float a, float b) {
    return ((a < b) | (a != a)) ? a : b;
}
__device__ __forceinline__ double _jt_max_f64(double a, double b) {
    return ((a > b) | (a != a)) ? a : b;
}
__device__ __forceinline__ double _jt_min_f64(double a, double b) {
    return ((a < b) | (a != a)) ? a : b;
}
__device__ __forceinline__ unsigned long long _jt_pow_int(
    unsigned long long b, unsigned long long e, bool base_neg1, bool exp_neg
) {
    if (e == 0ull) return 1ull;
    if (b == 1ull) return 1ull;
    if (base_neg1) return (e & 1ull) ? (unsigned long long)(-1ll) : 1ull;
    if (exp_neg) return 0ull;
    if (b == 0ull) return 0ull;
    unsigned long long res = 1ull;
    while (e > 0ull) {
        if (e & 1ull) res *= b;
        e >>= 1;
        if (e > 0ull) b *= b;
    }
    return res;
}
__device__ __forceinline__ float _jt_signed_pow_f32(float x, float y) {
    if (y == 2.0f) return x * x;
    if (y == 1.0f) return x;
    if (y == 0.0f) return 1.0f;
    if (y == 3.0f) return (x * x) * x;
    if (y == -1.0f) return 1.0f / x;
    if (x < 0.0f && floorf(y) == y)
        return powf(-x, y) * (fmodf(y, 2.0f) != 0.0f ? -1.0f : 1.0f);
    return powf(x, y);
}
__device__ __forceinline__ float _jt_signed_pow_f32_i64(float x, long long y) {
    if (y == 2ll) return x * x;
    if (y == 1ll) return x;
    if (y == 0ll) return 1.0f;
    if (y == 3ll) return (x * x) * x;
    if (y == -1ll) return 1.0f / x;
    const bool odd = (y & 1ll) != 0ll;
    if (x == 0.0f) {
        const bool neg = (copysignf(1.0f, x) < 0.0f) && odd;
        if (y < 0ll) return neg ? -__int_as_float(0x7f800000) : __int_as_float(0x7f800000);
        return neg ? -0.0f : 0.0f;
    }
    if (x < 0.0f) {
        float r = powf(-x, (float)y);
        return odd ? -r : r;
    }
    return powf(x, (float)y);
}
__device__ __forceinline__ float _jt_signed_pow_f32_u64(float x, unsigned long long y) {
    if (y == 2ull) return x * x;
    if (y == 1ull) return x;
    if (y == 0ull) return 1.0f;
    if (y == 3ull) return (x * x) * x;
    const bool odd = (y & 1ull) != 0ull;
    if (x == 0.0f)
        return ((copysignf(1.0f, x) < 0.0f) && odd) ? -0.0f : 0.0f;
    if (x < 0.0f) {
        float r = powf(-x, (float)y);
        return odd ? -r : r;
    }
    return powf(x, (float)y);
}
__device__ __forceinline__ double _jt_signed_pow_f64(double x, double y) {
    if (y == 2.0) return x * x;
    if (y == 1.0) return x;
    if (y == 0.0) return 1.0;
    if (y == 3.0) return (x * x) * x;
    if (y == -1.0) return 1.0 / x;
    if (x < 0.0 && floor(y) == y)
        return pow(-x, y) * (fmod(y, 2.0) != 0.0 ? -1.0 : 1.0);
    return pow(x, y);
}
__device__ __forceinline__ double _jt_signed_pow_f64_i64(double x, long long y) {
    if (y == 2ll) return x * x;
    if (y == 1ll) return x;
    if (y == 0ll) return 1.0;
    if (y == 3ll) return (x * x) * x;
    if (y == -1ll) return 1.0 / x;
    const bool odd = (y & 1ll) != 0ll;
    if (x == 0.0) {
        const bool neg = (copysign(1.0, x) < 0.0) && odd;
        const double inf = (double)__int_as_float(0x7f800000);
        if (y < 0ll) return neg ? -inf : inf;
        return neg ? -0.0 : 0.0;
    }
    if (x < 0.0) {
        double r = pow(-x, (double)y);
        return odd ? -r : r;
    }
    return pow(x, (double)y);
}
__device__ __forceinline__ double _jt_signed_pow_f64_u64(double x, unsigned long long y) {
    if (y == 2ull) return x * x;
    if (y == 1ull) return x;
    if (y == 0ull) return 1.0;
    if (y == 3ull) return (x * x) * x;
    const bool odd = (y & 1ull) != 0ull;
    if (x == 0.0)
        return ((copysign(1.0, x) < 0.0) && odd) ? -0.0 : 0.0;
    if (x < 0.0) {
        double r = pow(-x, (double)y);
        return odd ? -r : r;
    }
    return pow(x, (double)y);
}
__device__ __forceinline__ float _jt_floor_div_f32(float x, float y) {
    if (y == 0.0f) return x / y;
    float mod = fmodf(x, y);
    float div = (x - mod) / y;
    if (mod != 0.0f && ((y < 0.0f) != (mod < 0.0f))) div -= 1.0f;
    if (div == 0.0f) return copysignf(0.0f, x / y);
    float fd = floorf(div);
    if (div - fd > 0.5f) fd += 1.0f;
    return fd;
}
__device__ __forceinline__ double _jt_floor_div_f64(double x, double y) {
    if (y == 0.0) return x / y;
    double mod = fmod(x, y);
    double div = (x - mod) / y;
    if (mod != 0.0 && ((y < 0.0) != (mod < 0.0))) div -= 1.0;
    if (div == 0.0) return copysign(0.0, x / y);
    double fd = floor(div);
    if (div - fd > 0.5) fd += 1.0;
    return fd;
}
__device__ __forceinline__ float _jt_floor_mod_f32(float x, float y) {
    float mod = fmodf(x, y);
    if (y == 0.0f) return mod;
    if (mod != 0.0f) {
        if ((y < 0.0f) != (mod < 0.0f)) mod += y;
    } else {
        mod = copysignf(0.0f, y);
    }
    return mod;
}
__device__ __forceinline__ double _jt_floor_mod_f64(double x, double y) {
    double mod = fmod(x, y);
    if (y == 0.0) return mod;
    if (mod != 0.0) {
        if ((y < 0.0) != (mod < 0.0)) mod += y;
    } else {
        mod = copysign(0.0, y);
    }
    return mod;
}
__device__ __forceinline__ int _jt_floor_div_i32(int x, int y) {
    if (y == 0) return 0;
    if (y == -1) return (int)(0u - (unsigned int)x);
    int q = x / y, r = x % y;
    return q - (int)(r != 0 && ((r < 0) != (y < 0)));
}
__device__ __forceinline__ long long _jt_floor_div_i64(long long x, long long y) {
    if (y == 0) return 0;
    if (y == -1) return (long long)(0ull - (unsigned long long)x);
    long long q = x / y, r = x % y;
    return q - (long long)(r != 0 && ((r < 0) != (y < 0)));
}
__device__ __forceinline__ int _jt_floor_mod_i32(int x, int y) {
    if (y == 0 || y == -1) return 0;
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    unsigned int mask = (unsigned int)y - 1;
    if (y > 0 && !(y & mask)) return (int)((unsigned int)x & mask);
#endif
    int r = x % y;
    return r + (int)(r != 0 && ((r < 0) != (y < 0))) * y;
}
__device__ __forceinline__ long long _jt_floor_mod_i64(long long x, long long y) {
    if (y == 0 || y == -1) return 0;
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    unsigned long long mask = (unsigned long long)y - 1;
    if (y > 0 && !(y & mask)) return (long long)((unsigned long long)x & mask);
#endif
    long long r = x % y;
    return r + (long long)(r != 0 && ((r < 0) != (y < 0))) * y;
}
__device__ __forceinline__ int _jt_fmod_i32(int x, int y) {
    if (y == 0 || y == -1) return 0;
    return x % y;
}
__device__ __forceinline__ long long _jt_fmod_i64(long long x, long long y) {
    if (y == 0 || y == -1) return 0;
    return x % y;
}
)CUDA";

// At most 24 input slots. The high bits describe pack-wide indexing.
constexpr uint32_t kGatherInputs = (1u << 24) - 1;
constexpr uint32_t kTransposeTile = 1u << 30;
constexpr uint32_t kCrossRow = 1u << 31;

#ifndef IS_ROCM
// Rebuild expressions exclusively from recognized tokens. Bound both parser
// recursion and the magnitude of every intermediate for any int32 coordinate
// (a cached kernel may see larger extents than the original invocation).
class AffineParser {
    struct Expr {
        string code;
        int64 bound = 0;
        bool variable = false;
        bool predicate = false;
    };
    const string& text;
    int rank;
    size_t pos = 0;

    void spaces() {
        while (pos < text.size() && std::isspace((unsigned char)text[pos])) ++pos;
    }
    bool take(char c) {
        spaces();
        if (pos == text.size() || text[pos] != c) return false;
        ++pos;
        return true;
    }
    bool parse(Expr& lhs, int priority, int depth) {
        if (depth > 32) return false;
        spaces();
        if (pos == text.size()) return false;
        char c = text[pos];
        if (take('(')) {
            if (!parse(lhs, 1, depth+1) || !take(')')) return false;
        } else if (c == '+' || c == '-' || c == '!') {
            ++pos;
            if (!parse(lhs, 8, depth+1) || (c != '!' && lhs.predicate)) return false;
            lhs.code = "(" + string(1, c) + lhs.code + ")";
            lhs.predicate = c == '!';
        } else if (take('i')) {
            if (pos == text.size() || text[pos] < '0' || text[pos] >= '0'+rank) return false;
            lhs.code = "((long long)c" + std::to_string(text[pos++]-'0') + ")";
            lhs.variable = true;
            lhs.bound = std::numeric_limits<int32_t>::max();
        } else {
            size_t start = pos;
            int64 n = 0;
            while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
                n = n*10 + text[pos++]-'0';
                if (n > std::numeric_limits<int32_t>::max()) return false;
            }
            if (pos == start || (pos-start > 1 && c == '0')) return false;
            lhs.code = std::to_string(n) + "LL";
            lhs.bound = n;
        }
        while (true) {
            spaces();
            if (pos == text.size() || text[pos] == ')') return true;
            string op = text.substr(pos, 2);
            int p;
            if (op == "||") p = 1;
            else if (op == "&&") p = 2;
            else if (op == "==" || op == "!=") p = 3;
            else if (op == "<=" || op == ">=") p = 4;
            else {
                op.resize(1);
                if (op == "<" || op == ">") p = 4;
                else if (op == "+" || op == "-") p = 5;
                else if (op == "*") p = 6;
                else return false;
            }
            if (p < priority) return true;
            pos += op.size();
            Expr rhs;
            if (!parse(rhs, p+1, depth+1)) return false;
            if (p > 2 && (lhs.predicate || rhs.predicate)) return false;
            const int64 limit = std::numeric_limits<int64>::max();
            if (p == 6) {
                if ((lhs.variable && rhs.variable) ||
                    (rhs.bound && lhs.bound > limit / rhs.bound)) return false;
                lhs.bound *= rhs.bound;
            } else if (p == 5) {
                if (lhs.bound > limit-rhs.bound) return false;
                lhs.bound += rhs.bound;
            } else {
                lhs.predicate = true;
            }
            lhs.variable |= rhs.variable;
            lhs.code = "(" + lhs.code + op + rhs.code + ")";
        }
    }
public:
    AffineParser(const string& text, int rank) : text(text), rank(rank) {}
    bool read(string& code, bool condition) {
        Expr result;
        if (text.size() > 512 || text.find("++") != string::npos ||
            text.find("--") != string::npos || !parse(result, 1, 0) ||
            pos != text.size() || (!condition && result.predicate)) return false;
        code = std::move(result.code);
        return true;
    }
};

// Domain and Strides are passed by value. Layout, alignment and row width
// can all change on a JIT cache hit. No device metadata allocation is needed.
template<class EmitStage>
static void emit_transform(std::ostringstream& ss, const NvrtcKernelPlan& plan,
                           Var* source, Var* result, int x, int y, Op* op,
                           FusedOp* fop, const std::vector<ReduceOp*>& reductions,
                           const std::vector<string>& indexes,
                           const std::vector<string>& conditions, const string& pairs, EmitStage emit_stage) {
    const auto tx = to_nvrtc_dtype(source->dtype());
    const auto ty = to_nvrtc_dtype(result->dtype());
    const int rank = source->shape.size(), width = plan.vec_width;
    // Native arithmetic matches FP16OpType's conversion of both operands
    // before each operation. Separate rounded instructions preserve strict math.
    ss << R"CUDA(
__device__ __forceinline__ unsigned short bfop(unsigned short a, unsigned short b, bool mul) {
#if __CUDA_ARCH__ >= 800
    unsigned short r;
    unsigned short one = 0x3f80, minus_zero = 0x8000;
    asm("fma.rn.bf16 %0, %1, %2, %3;" : "=h"(r) : "h"(a), "h"(mul ? b : one), "h"(mul ? minus_zero : b));
    return r;
#else
    float x = _jt_bf16_to_f32(a), y = _jt_bf16_to_f32(b);
    return _jt_f32_to_bf16(mul ? x*y : x+y);
#endif
}
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned bfop2(unsigned a, unsigned b, bool mul) {
    unsigned r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) :
        "r"(a), "r"(mul ? b : 0x3f803f80u), "r"(mul ? 0x80008000u : b));
    return r;
}
#endif
struct Domain {
    JtIndexDivisor shape[8], above[8];
    __device__ __forceinline__ int coord(int axis, unsigned i) const {
        return shape[axis].mod(above[axis].div(i));
    }
};
struct Strides { int s[8]; };
extern "C" __global__ __launch_bounds__(256) void jittor_nvrtc_kernel(
    unsigned num, Domain src, Domain dst)CUDA";
    if (plan.reduction) ss << ", unsigned inner, int packed, int small";
    else ss << ", double fill";
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        const auto& ib = plan.inputs[k];
        ss << ", const " << storage_ctype(ib.dtype) << "* in" << k;
        if (ib.is_strided) ss << ", Strides st" << k;
    }
    for (size_t k = 0; k < plan.outputs.size(); ++k)
        ss << ", " << storage_ctype(plan.outputs[k].dtype) << "* out" << k;
    for (size_t k = 0; k < plan.scalar_arrays.size(); ++k)
        ss << ", " << storage_ctype(plan.scalar_arrays[k].dtype) << " sc" << k;
    ss << ") {\n";
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        const auto& ib = plan.inputs[k];
        if (ib.is_scalar) ss << "auto v" << ib.fop_var_idx << " = in" << k << "[0];\n";
    }
    emit_stage(1);
    auto coords = [&](bool before) {
        for (int d = 0; d < (before ? rank : plan.rank); ++d) {
            ss << "const int coord" << d << " = ";
            if (!before && !plan.reduction && plan.rank == 2) ss << "c" << d;
            else if (!before) ss << "dst.coord(" << d << ", row)";
            else if (!plan.reduction) ss << "(int)ix" << d;
            else ss << "src.coord(" << d << ", i)";
            ss << ";\n";
        }
    };
    auto loads = [&](bool before, int lanes) {
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            const auto& ib = plan.inputs[k];
            if (ib.is_scalar || ib.before_transform != before) continue;
            const char* type = storage_ctype(ib.dtype);
            if (lanes > 1) {
                auto* pack = nvrtc_raw_pack_ctype(ib.dtype, lanes);
                ss << "union { " << pack << " raw; " << type << " v[" << lanes << "]; unsigned pair[4]; } p" << k
                   << ";\np" << k << ".raw = *(const " << pack << "*)(in" << k << " + (";
            } else {
                ss << type << " v" << ib.fop_var_idx << " = in" << k << "[";
            }
            if (ib.is_strided) {
                ss << "0";
                for (int d = 0; d < (before ? rank : plan.rank); ++d)
                    ss << " + coord" << d << " * st" << k << ".s[" << d << "]";
            } else {
                ss << (before ? "i" : "row");
            }
            ss << (lanes > 1 ? "));\n" : "];\n");
        }
    };
    auto store = [&]() {
        coords(false);
        loads(false, 1);
        emit_stage(2);
        for (size_t k = 0; k < plan.outputs.size(); ++k)
            ss << "out" << k << "[row] = v" << plan.outputs[k].fop_var_idx << ";\n";
    };
    if (!plan.reduction) {
        // Guard every prologue load, including loads that feed an expression
        // before the reindex. Fill is a launch argument, not source text.
        auto gather = [&]() {
            for (int d = 0; d < rank; ++d)
                ss << "long long ix" << d << " = " << indexes[d] << ";\n";
            ss << storage_ctype(ty) << " v" << y << ";\nif (false";
            for (int d = 0; d < rank; ++d)
                ss << " || (unsigned long long)ix" << d << " >= src.shape[" << d << "].value";
            for (const auto& cond : conditions) ss << " || (" << cond << ")";
            ss << ") { v" << y << " = " << emit_cast("fill", NvrtcDType::F64, ty) << "; } else {\n";
            coords(true);
            loads(true, 1);
            emit_stage(4);
            ss << "v" << y << " = v" << x << ";\n}\n";
        };
        if (plan.tiled_reindex) {
            // A padded shared tile keeps both the gather and the store
            // coalesced. Use output coordinates even on partial/overflow tiles.
            ss << "__shared__ " << storage_ctype(ty) << " tile[32][33];\n";
            ss << R"CUDA(
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned h = dst.shape[0].value, w = dst.shape[1].value;
    for (unsigned top = blockIdx.y*32; top < h; top += gridDim.y*32) {
        #pragma unroll
        for (unsigned j = 0; j < 32; j += 8) {
            const unsigned c0 = top + lane, c1 = blockIdx.x*32 + warp + j;
            if (c0 < h && c1 < w) {
)CUDA";
            gather();
            ss << "tile[warp+j][lane] = v" << y << ";\n";
            ss << R"CUDA(
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned j = 0; j < 32; j += 8) {
            const unsigned c0 = top + warp + j, c1 = blockIdx.x*32 + lane;
            if (c0 < h && c1 < w) {
                unsigned row = c0*w+c1;
)CUDA";
            ss << "auto v" << y << " = tile[lane][warp+j];\n";
            store();
            ss << "}\n}\n__syncthreads();\n}\n}\n";
        } else if (plan.rank == 2 && width > 1) {
            // Decode once per aligned output pack. Bounds checks are per
            // lane: a single pack may contain both padding and source data.
            const auto& ob = plan.outputs.front();
            const char* raw = nvrtc_raw_pack_ctype(ob.dtype, width);
            ss << "constexpr unsigned W = " << width << ";\n"
               << "if (dst.shape[1].value % W == 0 && !((unsigned long long)out0 % sizeof("
               << raw << "))) {\n";
            const auto& axes = static_cast<ReindexOp*>(op)->indexes;
            // A dense stride-two slice consumes two consecutive input
            // packs per output pack. Never widen a load across the allocation
            // boundary: require both the skipped elements and a packed pitch.
            if (rank == 2 && conditions.empty() && axes[0] == "i0" &&
                (axes[1] == "2*i1" || axes[1] == "i1*2") &&
                width * nvrtc_dtype_size(tx) == 16) {
                for (size_t k = 0; k < plan.inputs.size(); ++k) {
                    if (plan.inputs[k].fop_var_idx != x) continue;
                    ss << "if (src.shape[0].value >= dst.shape[0].value && "
                          "src.shape[1].value == 2u*dst.shape[1].value && "
                          "st" << k << ".s[0] == (int)src.shape[1].value && "
                          "st" << k << ".s[1] == 1 && !((unsigned long long)in" << k << " % 16)) {\n"
                          "for (unsigned t = blockIdx.x*blockDim.x+threadIdx.x; t < num/W;"
                          " t += gridDim.x*blockDim.x) {\n"
                          "union { uint4 raw[2]; " << storage_ctype(tx) << " v[W*2]; } srcpack;\n"
                          "srcpack.raw[0] = ((const uint4*)in" << k << ")[2*t];\n"
                          "srcpack.raw[1] = ((const uint4*)in" << k << ")[2*t+1];\n"
                          "union { " << raw << " raw; " << storage_ctype(ob.dtype) << " v[W]; } pack;\n"
                          "#pragma unroll\nfor (int j=0; j<W; ++j) {\n"
                          "unsigned row = t*W+j;\nint c0 = dst.shape[1].div(row);\n"
                          "int c1 = row - c0*dst.shape[1].value;\n"
                          "auto v" << y << " = srcpack.v[j*2];\n";
                    coords(false);
                    loads(false, 1);
                    emit_stage(2);
                    ss << "pack.v[j] = v" << ob.fop_var_idx << ";\n}\n"
                          "((" << raw << "*)out0)[t] = pack.raw;\n}\nreturn;\n}\n";
                }
            }
            ss << "for (unsigned t = blockIdx.x*blockDim.x + threadIdx.x; t < num/W;"
                  " t += gridDim.x*blockDim.x) {\n"
               << "union { " << raw << " raw; " << storage_ctype(ob.dtype) << " v[W]; } pack;\n"
               << "int c0 = dst.shape[1].div(t*W);\n"
               << "#pragma unroll\nfor (unsigned j=0; j<W; ++j) {\n"
               << "unsigned row = t*W+j;\nint c1 = row - c0*dst.shape[1].value;\n";
            gather();
            coords(false);
            loads(false, 1);
            emit_stage(2);
            ss << "pack.v[j] = v" << ob.fop_var_idx << ";\n}\n"
               << "((" << raw << "*)out0)[t] = pack.raw;\n}\nreturn;\n}\n"
               << "for (unsigned row = blockIdx.x*blockDim.x+threadIdx.x; row < num;"
                  " row += gridDim.x*blockDim.x) {\n"
               << "int c0 = dst.shape[1].div(row);\nint c1 = row - c0*dst.shape[1].value;\n";
            gather();
            store();
            ss << "}\n}\n";
        } else {
            ss << "for (unsigned row = blockIdx.x*blockDim.x+threadIdx.x; row < num;"
                  " row += gridDim.x*blockDim.x) {\n";
            for (int d = 0; d < plan.rank; ++d)
                ss << "int c" << d << " = dst.coord(" << d << ", row);\n";
            gather();
            store();
            ss << "}\n}\n";
        }
        return;
    }

    if (plan.column_write_through) {
        // Lanes cover consecutive columns. A warp owns every eighth row
        // and writes the full-resolution value directly from the register
        // used for the partial sum. Uses direct write when gridDim.y==1,
        // or stream-ordered zeroing + bounded atomicAdd for 2D split-K.
        ss << R"CUDA(
    __shared__ float partial[8][32];
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (unsigned col = blockIdx.x*32; col < num; col += gridDim.x*32) {
        unsigned row = col + lane;
        float sum = 0.f;
        if (row < num) {
            unsigned j_start = blockIdx.y * 8 + warp;
            unsigned j_step = gridDim.y * 8;
            for (unsigned j = j_start; j < inner; j += j_step) {
                unsigned i = j*num + row;
)CUDA";
        coords(true);
        loads(true, 1);
        emit_stage(4);
        ss << "out1[i] = v" << x << ";\nsum += v" << x << ";\n";
        ss << R"CUDA(
            }
        }
        partial[warp][lane] = sum;
        __syncthreads();
        if (!warp && row < num) {
            #pragma unroll
            for (int w = 1; w < 8; ++w) sum += partial[w][lane];
            if (gridDim.y == 1) out0[row] = sum;
            else atomicAdd(&out0[row], sum);
        }
        __syncthreads();
    }
}
)CUDA";
        return;
    }

    // One aggregate per lane keeps the load, prologue and both barriers
    // shared. Constant field indices let ptxas scalarize every accumulator.
    const bool multi = reductions.size() > 1;
    const bool fp = is_float_dtype(tx);
    const auto acc = fp ? NvrtcDType::F32 : ty;
    ss << "constexpr unsigned W = " << width << ";\n";
    if (multi) ss << "struct Acc { float v[" << reductions.size() << "]; };\n";
    else ss << "using Acc = " << storage_ctype(acc) << ";\n";
    auto field = [&](size_t k) {
        return multi ? ".v[" + std::to_string(k) + "]" : string();
    };
    auto aggregate = [&](const string& start, auto expr) {
        ss << start;
        if (multi) ss << "Acc{{";
        for (size_t k = 0; k < reductions.size(); ++k) {
            if (k) ss << ", ";
            expr(k);
        }
        if (multi) ss << "}}";
    };
    aggregate("const Acc seed = ", [&](size_t k) {
        NanoString kind = reductions[k]->ns;
        const bool maximum = kind == ns_maximum;
        if (!maximum && kind != ns_minimum) ss << (kind == ns_multiply ? "1" : "0");
        else if (fp) ss << (maximum ? "-__int_as_float(0x7f800000)" : "__int_as_float(0x7f800000)");
        else if (acc == NvrtcDType::I64)
            ss << (maximum ? "(-9223372036854775807LL-1)" : "9223372036854775807LL");
        else ss << (maximum ? "(-2147483647-1)" : "2147483647");
    });
    aggregate(";\nauto combine = [](Acc a, Acc b) -> Acc { return ", [&](size_t k) {
        NanoString kind = reductions[k]->ns;
        const bool maximum = kind == ns_maximum;
        const bool extremum = maximum || kind == ns_minimum;
        if (extremum && fp)
            ss << (maximum ? "_jt_max_f32(a" : "_jt_min_f32(a") << field(k) << ",b" << field(k) << ")";
        else if (extremum) ss << (maximum ? "a > b ? a : b" : "a < b ? a : b");
        else {
            if (!fp) ss << (acc == NvrtcDType::I64 ? "(unsigned long long)" : "(unsigned)");
            ss << "a" << field(k) << (kind == ns_multiply ? " * b" : " + b") << field(k);
        }
    });
    aggregate(";\n};\nauto shuffle = [](Acc a, int n) -> Acc { return ", [&](size_t k) {
        ss << "__shfl_down_sync(0xffffffffu, a" << field(k) << ", n)";
    });
    auto value = [&](size_t k) {
        Var* v = reductions[k]->x;
        ss << emit_cast("v"+std::to_string(fop->var_index.get(v)), to_nvrtc_dtype(v->dtype()), acc);
    };
    ss << R"CUDA(; };
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned step = small ? 32 : blockDim.x;
    const unsigned tid = small ? lane : threadIdx.x;
    const unsigned rows = small ? blockDim.x/32 : 1;
    __shared__ Acc partial[8];
    for (unsigned row = blockIdx.x*rows + (small ? warp : 0); row < num;
         row += gridDim.x*rows) {
        Acc a = seed;
        const unsigned base = row * inner;
        unsigned tail = 0;
)CUDA";
    if (width > 1) {
        ss << R"CUDA(
        if (packed && !(base % W)) {
            tail = inner - inner % W;
            // Split the dependency chain within each pack.
            Acc b = seed;
            for (unsigned j = tid*W; j < tail; j += step*W) {
                const unsigned i = base+j;
)CUDA";
        coords(true);
        loads(true, width);
        if (!pairs.empty()) {
            ss << pairs;
        } else {
            ss << "\n#pragma unroll\nfor (unsigned l = 0; l < W; ++l) {\n";
            for (size_t k = 0; k < plan.inputs.size(); ++k)
                if (plan.inputs[k].before_transform)
                    ss << "auto v" << plan.inputs[k].fop_var_idx << " = p" << k << ".v[l];\n";
            ss << "const int coord" << rank-1 << " = src.coord(" << rank-1 << ", i) + l;\n";
            emit_stage(4);
            aggregate("Acc value = ", value);
            ss << ";\n"
                  "if (l & 1) b = combine(b, value); else a = combine(a, value);\n"
                  "}\n";
        }
        ss << "}\na = combine(a, b);\n}\n";
    }
    ss << "for (unsigned j = tail+tid; j < inner; j += step) {\nunsigned i = base+j;\n";
    coords(true);
    loads(true, 1);
    emit_stage(4);
    aggregate("a = combine(a, ", value);
    ss << ");\n}\n";
    ss << R"CUDA(
        #pragma unroll
        for (int n = 16; n; n >>= 1)
            a = combine(a, shuffle(a, n));
        if (!small) {
            if (!lane) partial[warp] = a;
            __syncthreads();
            if (!warp) {
                a = lane < blockDim.x/32 ? partial[lane] : seed;
                #pragma unroll
                for (int n = 4; n; n >>= 1)
                    a = combine(a, shuffle(a, n));
            }
            if (row + gridDim.x < num) __syncthreads();
        }
        if (!tid) {
)CUDA";
    for (size_t k = 0; k < reductions.size(); ++k) {
        Var* v = reductions[k]->y;
        const auto dt = to_nvrtc_dtype(v->dtype());
        if (reductions[k]->ns == ns_mean) ss << "a" << field(k) << " /= (float)inner;\n";
        ss << storage_ctype(dt) << " v" << fop->var_index.get(v) << " = "
           << emit_cast("a"+field(k), acc, dt) << ";\n";
    }
    store();
    ss << "}\n}\n}\n";
}
#endif

// Validate eligibility and optionally build the complete snapshot.
static bool analyze_and_build(FusedOp* fop, const std::string* jit_key, NvrtcCompileSnapshot* out) {
    if (!use_nvrtc || profiler_enable || jit_search_kernel) return false;
    if (!fop || fop->ops.empty() || fop->ops.size() > 128 || fop->vars.size() > 128) return false;
#ifdef IS_ROCM
    if (fop->execution_backend() != BackendId::Rocm || !hiprtc_api().available ||
        detect_hip_arch().empty()) return false;
    if ((jit_key ? extract_math_policy(*jit_key) : runtime_flag_cuda_kernel_math()) != "strict") return false;
#else
    if (fop->execution_backend() != BackendId::Cuda) return false;
    if (!nvrtc_api().available) return false;
#endif

    static const OpId id_fuse_transpose = get_op_id("fuse_transpose");
    bool has_high_rank_fuse_transpose = false;
    Var* forwarded = nullptr;
#ifndef IS_ROCM
    for (Op* op : fop->ops) {
        // A column sum can also return its elementwise producer. This
        // pair has distinct output domains and a single writer per column.
        if (op->type_id() == op_ids::reduce()) {
            auto* r = static_cast<ReduceOp*>(op);
            if (r->reduce_mask == 1 && r->ns == ns_add && r->x->shape.size() == 2 &&
                r->x->dtype() == ns_float32 && r->y->dtype() == ns_float32) {
                int x = fop->var_index.get(r->x), y = fop->var_index.get(r->y);
                if (x < 0 || y < 0) return false;
                if (fop->vars[x].type == 2 && fop->vars[y].type == 2) forwarded = r->x;
            }
        } else if (op->type_id() == id_fuse_transpose && op->type() == OpType::broadcast) {
            auto* ftop = static_cast<FuseTransposeOp*>(op);
            if (ftop->axes.size() > 4 && ftop->axes.size() <= 8) {
                has_high_rank_fuse_transpose = true;
                break;
            }
        }
    }
#endif

    bool use_fixed_shapes = false;
    // Loop options: allow empty, zero-valued options, or CPU-specific "FLAGS: -O3 "
    // (plus `compile_shapes:1` on ROCm HIPRTC, and FuseTransposeOp's automatic
    // `max_parallel_depth` for rank 5..8 pure permutes on CUDA NVRTC).
    // Check both serialized jit_key choices (when provided) and fop->loop_options.
    if (jit_key && !jit_key->empty()) {
        for (const auto& kv : parse_jit_keys(*jit_key)) {
            if (kv.first == "shapes") {
#ifdef IS_ROCM
                use_fixed_shapes = true;
#else
                return false;
#endif
            }
#ifdef IS_ROCM
            constexpr bool allow_compile_shapes = true;
#else
            constexpr bool allow_compile_shapes = false;
#endif
            if (kv.first == "choices" && !kv.second.empty()
                    && !parse_rtc_choices_allowed(
                        kv.second, allow_compile_shapes, has_high_rank_fuse_transpose)) {
                return false;
            }
        }
    }
    if (fop->loop_options && !fop->loop_options->empty()) {
        for (const auto& kv : *fop->loop_options) {
            if (kv.second == 0) continue;
            if (kv.first == "FLAGS: -O3 ") continue;
            if (has_high_rank_fuse_transpose && kv.first == "max_parallel_depth"
                    && kv.second >= 5 && kv.second <= 8) continue;
#ifdef IS_ROCM
            if (kv.first == "compile_shapes" && kv.second == 1) continue;
#endif
            return false;
        }
    }

    const int nvars = (int)fop->vars.size();
    const int nops = (int)fop->ops.size();

    // Check output shape agreement and index_t == int32
    NanoVector main_shape;
    bool has_main_shape = false;
    int main_rank = 0;
    for (int vi = 0; vi < nvars; ++vi) {
        Var* v = fop->vars[vi].var;
        int vtype = fop->vars[vi].type;
        if (!v || v->dsize() <= 0 || to_nvrtc_dtype(v->dtype()) == NvrtcDType::INVALID) return false;
#ifdef IS_ROCM
        // Strict FP64 device math is not available on all ROCm targets.
        if (v->dtype() == ns_float64) return false;
#endif
        if (v->shape.size() > 8) return false;
        if (v->num < 0) return false;
        for (size_t d = 0; d < v->shape.size(); ++d) {
            if (v->shape[d] < 0 || v->shape[d] >= std::numeric_limits<int32_t>::max()) return false;
            int64 st = v->storage_stride((uint)d);
            if (st < 0 || st >= std::numeric_limits<int32_t>::max()) return false;
        }
        if (vtype != 1) {
            if (v->num >= std::numeric_limits<int32_t>::max() ||
                v->storage_span_bytes() / v->dsize() >= std::numeric_limits<int32_t>::max())
                return false;
        }
        if (vtype == 2) {
            if (!v->is_contiguous()) return false;
            if (v == forwarded) continue;
            if (!has_main_shape) {
                main_shape = v->shape;
                main_rank = (int)v->shape.size();
                has_main_shape = true;
            } else if (v->shape != main_shape) {
                return false;
            }
        }
    }
    if (!has_main_shape) return false;

    static const OpId id_array = op_ids::array();
    static const OpId id_unary = get_op_id("unary");
    static const OpId id_binary = get_op_id("binary");
    static const OpId id_ternary = get_op_id("ternary");
    static const OpId id_broadcast = get_op_id("broadcast_to");
    static const OpId id_contiguous = op_ids::contiguous();
    static const OpId id_index = get_op_id("index");
    // Sibling reductions cross one domain boundary. Keep runtime extents
    // out of the generated source so a cached kernel can serve new shapes.
    int transform = -1;
    Var *source = nullptr, *result = nullptr;
    bool reduction = false;
    std::vector<ReduceOp*> reductions;
    std::vector<string> indexes, conditions;
#ifndef IS_ROCM
    static const OpId id_reindex = get_op_id("reindex");
    for (int oi = 0; oi < nops; ++oi) {
        Op* op = fop->ops[oi];
        if (op->type_id() != op_ids::reduce() && op->type_id() != id_reindex) continue;
        if (transform < 0) {
            transform = oi;
            source = op->input(0);
            result = op->output(0);
        } else {
            if (!reduction || op->type_id() != op_ids::reduce() || reductions.size() >= 4)
                return false;
            auto* r = static_cast<ReduceOp*>(op);
            if (r->reduce_mask != reductions.front()->reduce_mask ||
                r->x->shape != source->shape || r->y->shape != main_shape ||
                !is_float_dtype(to_nvrtc_dtype(source->dtype())) ||
                (r->x->dtype() != ns_float32 && r->x->dtype() != ns_float16 &&
                 r->x->dtype() != ns_bfloat16)) return false;
        }
        if (result->shape != main_shape || source->num >= std::numeric_limits<int32_t>::max())
            return false;
        int rank = source->shape.size();
        if (op->type_id() == op_ids::reduce()) {
            auto* r = static_cast<ReduceOp*>(op);
            // Leave standalone and full reductions to the existing wide
            // reduction kernels. A suffix mask is 11..1100..00 in rank bits.
            unsigned prefix = ((1u << rank)-1) ^ r->reduce_mask;
            if (nops == 1 || !prefix || (!forwarded && (prefix & (prefix+1))) || !r->reduce_mask ||
                !result->num || !source->num ||
                (result->num < 16 && source->num / result->num > 65536)) return false;
            if (r->ns != ns_add && r->ns != ns_mean && r->ns != ns_multiply &&
                r->ns != ns_maximum && r->ns != ns_minimum) return false;
            auto dt = to_nvrtc_dtype(source->dtype());
            if (dt != NvrtcDType::F32 && !is_half_dtype(dt) &&
                !((dt == NvrtcDType::I32 || dt == NvrtcDType::I64) && r->ns != ns_mean))
                return false;
            reductions.push_back(r);
            reduction = true;
        } else {
            auto* r = static_cast<ReindexOp*>(op);
            if (!r->extras.empty() || r->check_bounds || r->wrap_neg ||
                !rank || (int)r->indexes.size() != rank || r->overflow_conditions.size() > 32)
                return false;
            indexes.resize(rank);
            conditions.resize(r->overflow_conditions.size());
            for (int d = 0; d < rank; ++d)
                if (!AffineParser(r->indexes[d], main_rank).read(indexes[d], false)) return false;
            for (size_t j = 0; j < conditions.size(); ++j)
                if (!AffineParser(r->overflow_conditions[j], main_rank).read(conditions[j], true)) return false;
        }
    }
#endif
    uint32_t index_axes = 0;
#ifdef IS_ROCM
    // A standalone scalar ArrayOp already has a precompiled HIP kernel.
    if (nops == 1 && fop->ops[0]->type_id() == id_array) return false;
#endif

    // Determine structural var roles purely from the DAG (invariant under jit_key!):
    //   0 = unreached, 1 = scalar broadcast source (always 1 element),
    //   2 = main grid, 3 = permuted external input of a single BC=1 FuseTransposeOp.
    //   4 = grid before a ReduceOp or ReindexOp.
    // This guarantees that a kernel cached from a 1-element main_shape run never
    // misclassifies a scalar BroadcastToOp input as non-scalar on a later larger run.
    std::vector<uint8_t> var_role(nvars, 0);
    std::vector<int> transpose_input_op(nvars, -1);
    for (int vi = 0; vi < nvars; ++vi) {
        if (fop->vars[vi].type == 2) var_role[vi] = fop->vars[vi].var == forwarded ? 4 : 2;
    }
    auto assign_role = [&](int vi, uint8_t role) -> bool {
        if (vi < 0 || vi >= nvars) return false;
        if (var_role[vi] == 0) { var_role[vi] = role; return true; }
        return var_role[vi] == role;
    };
    for (int oi = nops - 1; oi >= 0; --oi) {
        Op* op = fop->ops[oi];
        if (!op->codegen().extra_flags.empty()) return false;
        OpId oid = op->type_id();
        if (oi == transform || (reduction && oid == op_ids::reduce())) {
            if (!assign_role(fop->var_index.get(op->output(0)), 2) ||
                !assign_role(fop->var_index.get(op->input(0)), 4)) return false;
        } else if (oid == id_array) {
            auto* aop = static_cast<ArrayOp*>(op);
            if (aop->output->num != 1 || !aop->host_value_known()) return false;
            int ovi = fop->var_index.get(aop->output);
            if (ovi < 0 || var_role[ovi] == 0) return false;
        } else if (oid == id_unary) {
            auto* uop = static_cast<UnaryOp*>(op);
            if (uop->layout_value) return false;
            int xvi = fop->var_index.get(uop->x);
            int yvi = fop->var_index.get(uop->y);
            if (xvi < 0 || yvi < 0 || var_role[yvi] == 0) return false;
            if (!assign_role(xvi, var_role[yvi])) return false;
        } else if (oid == id_binary) {
            auto* bop = static_cast<BinaryOp*>(op);
            if (bop->layout_value) return false;
            int xvi = fop->var_index.get(bop->x);
            int yvi = fop->var_index.get(bop->y);
            int zvi = fop->var_index.get(bop->z);
            if (xvi < 0 || yvi < 0 || zvi < 0 || var_role[zvi] == 0) return false;
            if (!assign_role(xvi, var_role[zvi]) || !assign_role(yvi, var_role[zvi])) return false;
        } else if (oid == id_ternary) {
            auto* top = static_cast<TernaryOp*>(op);
            int cvi = fop->var_index.get(top->cond);
            int xvi = fop->var_index.get(top->x);
            int yvi = fop->var_index.get(top->y);
            int zvi = fop->var_index.get(top->z);
            if (cvi < 0 || xvi < 0 || yvi < 0 || zvi < 0 || var_role[zvi] == 0) return false;
            if (!assign_role(cvi, var_role[zvi]) || !assign_role(xvi, var_role[zvi]) ||
                !assign_role(yvi, var_role[zvi])) return false;
        } else if (oid == id_contiguous) {
            // A fused contiguous read uses the same logical coordinates as
            // its consumers. The input binding already applies its strides.
            // Leave standalone copies on their specialized transpose path.
            if (nops == 1) return false;
            int xvi = fop->var_index.get(op->input(0));
            int yvi = fop->var_index.get(op->output(0));
            if (yvi < 0 || !var_role[yvi] || !assign_role(xvi, var_role[yvi])) return false;
        } else if (oid == id_broadcast) {
            auto* btop = static_cast<BroadcastToOp*>(op);
            if (btop->expand_is_view || btop->x->num != 1) return false;
            int xvi = fop->var_index.get(btop->x);
            int zvi = fop->var_index.get(btop->z);
            if (xvi < 0 || zvi < 0) return false;
#ifdef IS_ROCM
            if (btop->needs_shape_reinfer() || var_role[zvi] == 0) return false;
#else
            if (var_role[zvi] != 2 && var_role[zvi] != 4) return false;
#endif
            if (!assign_role(xvi, 1)) return false;
        } else if (oid == id_index) {
            // Shape-dependent IndexOps can carry additional graph inputs.
            // Only accept the form with no inputs and main-grid outputs.
            if (op->inputs().size()) return false;
            auto* idx = static_cast<IndexOp*>(op);
            int rank = idx->x[0]->shape.size();
            if (idx->dim < 0 || idx->dim > rank) return false;
            const bool all_axes = idx->dim == rank;
            if (op->outputs().size() != (all_axes ? rank : 1)) return false;
            for (int k = 0; k < (int)op->outputs().size(); ++k) {
                const int vi = fop->var_index.get(idx->x[k]);
                if (vi < 0 || (var_role[vi] != 2 && var_role[vi] != 4) ||
                    is_half_dtype(to_nvrtc_dtype(idx->x[k]->dtype()))) return false;
                index_axes |= 1u << (all_axes ? k : (int)idx->dim);
            }
#ifndef IS_ROCM
        } else if (oid == id_fuse_transpose) {
            // BC=1 FuseTransposeOp is a pure strided gather over output coordinates:
            // pxstride[d] = x->storage_stride(axes[d]). Because FuseTransposeOp::jit_prepare
            // omits `axes` from jit_key, NVRTC passes all `main_rank` permuted strides at
            // launch time so one kernel handles every permutation of a given rank/dtype.
            if (transform >= 0 || op->type() != OpType::broadcast) return false;
            auto* ftop = static_cast<FuseTransposeOp*>(op);
            if (main_rank < 2 || main_rank > 8 || (int)ftop->axes.size() != main_rank) return false;
            if ((int)ftop->x->shape.size() != main_rank || ftop->x->dtype() != ftop->y->dtype())
                return false;
            int xvi = fop->var_index.get(ftop->x);
            int yvi = fop->var_index.get(ftop->y);
            if (xvi < 0 || yvi < 0 || fop->vars[xvi].type != 0 || var_role[yvi] != 2)
                return false;
            if (transpose_input_op[xvi] != -1) return false;
            for (int d = 0; d < main_rank; ++d) {
                int ax = (int)ftop->axes[d];
                if (ax < 0 || ax >= main_rank || ftop->x->shape[ax] != main_shape[d])
                    return false;
            }
            if (!assign_role(xvi, 3)) return false;
            transpose_input_op[xvi] = oi;
#endif
        } else {
            return false;
        }
    }

    // Verify every var's runtime shape matches its structural role.
    for (int vi = 0; vi < nvars; ++vi) {
        Var* v = fop->vars[vi].var;
        if (var_role[vi] == 0) return false;
        if (var_role[vi] == 1) {
            if (v->num != 1) return false;
        } else if (var_role[vi] == 4) {
            if (v->shape != source->shape) return false;
        } else if (var_role[vi] == 3) {
            if ((int)v->shape.size() != main_rank) return false;
        } else {
            if (v->shape != main_shape) return false;
        }
    }

    NvrtcKernelPlan plan;
    plan.rank = main_rank;
    plan.transform_op = transform;
    plan.reduction = reduction;
    plan.reduction_count = (int)reductions.size();
    if (transform >= 0 && !reduction && main_rank == 2) {
        const auto& axes = static_cast<ReindexOp*>(fop->ops[transform])->indexes;
        plan.tiled_reindex = axes.size() == 2 && axes[0] == "i1" && axes[1] == "i0";
    }

    // Bind external inputs and outputs using structural roles.
    for (int vi = 0; vi < nvars; ++vi) {
        Var* v = fop->vars[vi].var;
        int vtype = fop->vars[vi].type;
        if (vtype == 0) {
            bool scalar_in = (var_role[vi] == 1);
            int ftop_idx = (var_role[vi] == 3) ? transpose_input_op[vi] : -1;
            bool strided = (ftop_idx >= 0) || ((!scalar_in) && !v->is_contiguous());
            uint32_t smask = 0u;
            if (ftop_idx >= 0) {
                smask = (1u << main_rank) - 1u;
            } else if (strided) {
                smask = v->stride_pattern();
            }
            plan.inputs.push_back({vi, to_nvrtc_dtype(v->dtype()), strided, scalar_in, smask, ftop_idx});
            auto& binding = plan.inputs.back();
            binding.before_transform = var_role[vi] == 4;
            // ReindexOp's key omits the source layout. Always pass strides.
            if (binding.before_transform && !reduction) binding.is_strided = true;
            if (strided) {
                plan.any_strided = true;
                plan.coordinate_mask |= smask;
            }
        } else if (vtype == 2) {
            plan.outputs.push_back({vi, to_nvrtc_dtype(v->dtype()), false});
        }
    }

    if (forwarded) {
        if (reductions.size() != 1 || plan.outputs.size() != 2 || source != forwarded)
            return false;
        if (plan.outputs.front().fop_var_idx == fop->var_index.get(forwarded))
            std::swap(plan.outputs[0], plan.outputs[1]);
        plan.column_write_through = true;
    }
    if (plan.inputs.size() > 24 || plan.outputs.size() > 16) return false;
    int strided_count = 0;
    for (const auto& ib : plan.inputs) if (ib.is_strided) ++strided_count;
    if (strided_count > 12) return false;

    // Validate every member op in topological order and collect descriptors
    struct OpDesc {
        int kind = 0; // 1=array, 2=unary, 3=binary, 4=ternary, 5=copy or broadcast, 6=index
        NanoString op_ns = ns_void;
        int in_vi[3] = {-1, -1, -1};
        int out_vi = -1;
        NvrtcDType in_dt[3] = {};
        NvrtcDType out_dt = NvrtcDType::INVALID;
        int scalar_slot = -1;
        int index_axis = -1;
    };
    std::vector<OpDesc> descs;
    if (out) descs.reserve(nops);

    for (int oi = 0; oi < nops; ++oi) {
        Op* op = fop->ops[oi];
        OpId oid = op->type_id();
        if (oi == transform || (reduction && oid == op_ids::reduce())) continue;

        if (oid == id_array) {
            auto* aop = static_cast<ArrayOp*>(op);
            int ovi = fop->var_index.get(aop->output);
            int sslot = (int)plan.scalar_arrays.size();
            NvrtcDType dt = to_nvrtc_dtype(aop->output->dtype());
            plan.scalar_arrays.push_back({oi, dt});
            if (out) {
                OpDesc d;
                d.kind = 1;
                d.out_vi = ovi;
                d.out_dt = dt;
                d.scalar_slot = sslot;
                descs.push_back(d);
            }
        } else if (oid == id_unary) {
            auto* uop = static_cast<UnaryOp*>(op);
            int xvi = fop->var_index.get(uop->x);
            int yvi = fop->var_index.get(uop->y);
            NvrtcDType tx = to_nvrtc_dtype(uop->x->dtype());
            NvrtcDType ty = to_nvrtc_dtype(uop->y->dtype());
#ifdef IS_ROCM
            if (!hiprtc_unary_supported(uop->ns, tx, ty)) return false;
#else
            if (!unary_op_supported(uop->ns, tx, ty)) return false;
#endif
            if (out) {
                OpDesc d{2, uop->ns};
                d.in_vi[0] = xvi;
                d.in_dt[0] = tx;
                d.out_vi = yvi;
                d.out_dt = ty;
                descs.push_back(d);
            }
        } else if (oid == id_binary) {
            auto* bop = static_cast<BinaryOp*>(op);
            int xvi = fop->var_index.get(bop->x);
            int yvi = fop->var_index.get(bop->y);
            int zvi = fop->var_index.get(bop->z);
            NvrtcDType tx = to_nvrtc_dtype(bop->x->dtype());
            NvrtcDType ty = to_nvrtc_dtype(bop->y->dtype());
            NvrtcDType tz = to_nvrtc_dtype(bop->z->dtype());
            if (!binary_op_supported(bop->ns, tx, ty, tz)) return false;
#ifdef IS_ROCM
            if (!hiprtc_binary_supported(bop->ns, tx, ty, tz)) return false;
#endif
            if (out) {
                OpDesc d{3, bop->ns};
                d.in_vi[0] = xvi; d.in_vi[1] = yvi;
                d.in_dt[0] = tx;  d.in_dt[1] = ty;
                d.out_vi = zvi;   d.out_dt = tz;
                descs.push_back(d);
            }
        } else if (oid == id_ternary) {
            auto* top = static_cast<TernaryOp*>(op);
            int cvi = fop->var_index.get(top->cond);
            int xvi = fop->var_index.get(top->x);
            int yvi = fop->var_index.get(top->y);
            int zvi = fop->var_index.get(top->z);
            NvrtcDType tc = to_nvrtc_dtype(top->cond->dtype());
            NvrtcDType tx = to_nvrtc_dtype(top->x->dtype());
            NvrtcDType ty = to_nvrtc_dtype(top->y->dtype());
            NvrtcDType tz = to_nvrtc_dtype(top->z->dtype());
            if (tc == NvrtcDType::INVALID || tx == NvrtcDType::INVALID ||
                ty == NvrtcDType::INVALID || tz == NvrtcDType::INVALID) return false;
            if (is_half_dtype(tz)
                    && (is_ext_int_dtype(tx) || is_ext_int_dtype(ty))) return false;
#ifdef IS_ROCM
            if ((tx != tz || ty != tz) &&
                (is_half_dtype(tx) || is_half_dtype(ty) || is_half_dtype(tz))) return false;
#endif
            if (out) {
                OpDesc d;
                d.kind = 4;
                d.in_vi[0] = cvi; d.in_vi[1] = xvi; d.in_vi[2] = yvi;
                d.in_dt[0] = tc;  d.in_dt[1] = tx;  d.in_dt[2] = ty;
                d.out_vi = zvi;   d.out_dt = tz;
                descs.push_back(d);
            }
        } else if (oid == id_broadcast || oid == id_contiguous
#ifndef IS_ROCM
                   || oid == id_fuse_transpose
#endif
        ) {
            if (out) {
                auto* x = op->input(0);
                auto* z = op->output(0);
                OpDesc d;
                d.kind = 5;
                d.in_vi[0] = fop->var_index.get(x);
                d.in_dt[0] = to_nvrtc_dtype(x->dtype());
                d.out_vi = fop->var_index.get(z);
                d.out_dt = to_nvrtc_dtype(z->dtype());
                descs.push_back(d);
            }
        } else if (oid == id_index) {
            auto* idx = static_cast<IndexOp*>(op);
            if (out) {
                for (int k = 0; k < (int)op->outputs().size(); ++k) {
                    OpDesc d;
                    d.kind = 6;
                    d.out_vi = fop->var_index.get(idx->x[k]);
                    d.out_dt = to_nvrtc_dtype(idx->x[k]->dtype());
                    d.index_axis = idx->dim == (int)idx->x[k]->shape.size() ? k : (int)idx->dim;
                    descs.push_back(d);
                }
            }
        } else {
            return false;
        }
    }

    if (plan.scalar_arrays.size() > 32) return false;
    if (transform >= 0) {
        int width = 8;
        bool has_load = false;
        for (const auto& ib : plan.inputs) {
            if (!ib.before_transform) continue;
            has_load = true;
            width = std::min(width, 16 / nvrtc_dtype_size(ib.dtype));
        }
        plan.vec_width = reduction && has_load ? width : 1;
        if (!reduction && !plan.tiled_reindex && main_rank == 2 && plan.outputs.size() == 1)
            plan.vec_width = std::min(conditions.empty() ? 8 : 4,
                                      16 / nvrtc_dtype_size(plan.outputs.front().dtype));
        if (!out) return true;
    }
    plan.coordinate_mask |= index_axes;
    // Empty launches return before indexing, and must not emit literal / 0.
    plan.fixed_coordinates = use_fixed_shapes &&
        fop->vars[plan.outputs.front().fop_var_idx].var->num > 0;
    const bool needs_coordinates = plan.coordinate_mask != 0 && !plan.fixed_coordinates;

    // Broadcast inputs can reuse one load for each pack, or load a
    // contiguous pack within a row. The launch checks the runtime strides
    // and row width before using the packed path.
    const uint32_t inner_axis = plan.rank ? 1u << (plan.rank - 1) : 0;
    const auto lane_broadcast = [&](const auto& input) {
        return input.is_scalar || (input.is_strided && !(input.stride_mask & inner_axis));
    };
    int max_dsize = 0;
    bool all_valid_dsize = true;
    auto track_dsize = [&](NvrtcDType dt) {
        const int ds = nvrtc_dtype_size(dt);
        if (ds != 1 && ds != 2 && ds != 4 && ds != 8) {
            all_valid_dsize = false;
            return;
        }
        if (ds > max_dsize) max_dsize = ds;
    };
    for (const auto& input : plan.inputs) {
        if (lane_broadcast(input)) continue;
        track_dsize(input.dtype);
    }
    for (const auto& output : plan.outputs) {
        track_dsize(output.dtype);
    }
    int vec_width = 1;
    if (all_valid_dsize && max_dsize > 0) {
        if (max_dsize <= 2) vec_width = 8;
        else if (max_dsize == 4) vec_width = 4;
        else if (max_dsize == 8) vec_width = 2;
    }
    if (transform < 0) plan.vec_width = vec_width;

    if (!out) return true;

    // Generate pure CUDA C kernel source (ZERO #includes!)
    std::ostringstream ss;
    ss << kRtcConversions << kNvrtcPrelude << "\n";
    if (needs_coordinates || transform >= 0) {
        ss << R"CUDA(
struct JtIndexDivisor {
    unsigned int value, reciprocal;

    __device__ __forceinline__ unsigned int div(unsigned int n) const {
        unsigned int quotient = __umulhi(n, reciprocal);
        // The truncated reciprocal underestimates the quotient by at most one.
        return quotient + (n - quotient * value >= value);
    }

    __device__ __forceinline__ unsigned int mod(unsigned int n) const {
        unsigned int quotient = __umulhi(n, reciprocal);
        unsigned int rem = n - quotient * value;
        return rem >= value ? rem - value : rem;
    }
};
)CUDA";
    }

    // Emit ops in topological order
    const auto emit_op = [&](const OpDesc& d) {
        ss << "    " << storage_ctype(d.out_dt) << " v" << d.out_vi << " = ";
        if (d.kind == 1) {
            ss << "sc" << d.scalar_slot;
        } else if (d.kind == 2) {
            ss << emit_unary_expr(d.op_ns, "v" + std::to_string(d.in_vi[0]), d.in_dt[0], d.out_dt);
        } else if (transform >= 0 && d.kind == 3 && d.out_dt == NvrtcDType::BF16 &&
                   (d.op_ns == ns_multiply || d.op_ns == ns_add)) {
            ss << "bfop(" << emit_cast("v"+std::to_string(d.in_vi[0]), d.in_dt[0], d.out_dt)
               << "," << emit_cast("v"+std::to_string(d.in_vi[1]), d.in_dt[1], d.out_dt)
               << "," << (d.op_ns == ns_multiply) << ")";
        } else if (d.kind == 3) {
            ss << emit_binary_expr(d.op_ns,
                "v" + std::to_string(d.in_vi[0]), d.in_dt[0],
                "v" + std::to_string(d.in_vi[1]), d.in_dt[1], d.out_dt);
        } else if (d.kind == 4) {
            std::string c = emit_as_bool("v" + std::to_string(d.in_vi[0]), d.in_dt[0]);
            std::string a = emit_cast("v" + std::to_string(d.in_vi[1]), d.in_dt[1], d.out_dt);
            std::string b = emit_cast("v" + std::to_string(d.in_vi[2]), d.in_dt[2], d.out_dt);
            ss << "(" << c << " ? (" << a << ") : (" << b << "))";
        } else if (d.kind == 5) {
            ss << emit_cast("v" + std::to_string(d.in_vi[0]), d.in_dt[0], d.out_dt);
        } else if (d.kind == 6) {
            ss << emit_cast("coord" + std::to_string(d.index_axis), NvrtcDType::I32, d.out_dt);
        }
        ss << ";\n";
    };

#ifndef IS_ROCM
    if (transform >= 0) {
        const auto emit_stage = [&](int role) {
            for (const auto& d : descs)
                if (var_role[d.out_vi] == role) emit_op(d);
        };
        // For a BF16 arithmetic chain, keep adjacent elements packed until
        // the reduction boundary. Scalar broadcasts still round to BF16
        // before the arithmetic. Other DAGs use the general lane emitter.
        const auto packed_bf16 = [&]() -> string {
            if (reductions.size() != 1 || plan.vec_width != 8 || detect_sm_arch() < 80) return {};
            std::ostringstream code;
            std::vector<bool> pair(nvars, false);
            code << "#pragma unroll\nfor (int l=0; l<4; ++l) {\n";
            for (size_t k = 0; k < plan.inputs.size(); ++k) {
                const auto& ib = plan.inputs[k];
                if (!ib.before_transform) continue;
                if (ib.dtype != NvrtcDType::BF16) return {};
                pair[ib.fop_var_idx] = true;
                code << "unsigned v" << ib.fop_var_idx << " = p" << k << ".pair[l];\n";
            }
            int reduced = fop->var_index.get(source);
            for (const auto& d : descs) {
                if (var_role[d.out_vi] != 4) continue;
                if (d.kind == 5 && var_role[d.in_vi[0]] == 1) {
                    code << "auto v" << d.out_vi << " = v" << d.in_vi[0] << ";\n";
                    continue;
                }
                if (d.kind == 2 && d.op_ns == ns_cast && d.out_vi == reduced &&
                    pair[d.in_vi[0]] && d.out_dt == NvrtcDType::F32) {
                    reduced = d.in_vi[0];
                    continue;
                }
                if (d.kind != 3 || d.out_dt != NvrtcDType::BF16 ||
                    (d.op_ns != ns_add && d.op_ns != ns_multiply)) return {};
                auto operand = [&](int i) {
                    string v = "v"+std::to_string(d.in_vi[i]);
                    if (pair[d.in_vi[i]]) return v;
                    return "(0x10001u*" + emit_cast(v, d.in_dt[i], NvrtcDType::BF16) + ")";
                };
                pair[d.out_vi] = true;
                code << "unsigned v" << d.out_vi << " = bfop2(" << operand(0)
                     << "," << operand(1) << "," << (d.op_ns == ns_multiply) << ");\n";
            }
            if (!pair[reduced]) return {};
            code << "a = combine(a, __uint_as_float(v" << reduced << " << 16));\n"
                 << "b = combine(b, __uint_as_float(v" << reduced << " & 0xffff0000u));\n}\n";
            return code.str();
        };
        emit_transform(ss, plan, source, result, fop->var_index.get(source),
                       fop->var_index.get(result), fop->ops[transform], fop, reductions, indexes,
                       conditions, packed_bf16(), emit_stage);
        out->jit_key = *jit_key;
        out->cuda_source = ss.str();
        out->math_policy = extract_math_policy(*jit_key);
        out->plan = std::move(plan);
        out->sm_arch = detect_sm_arch();
        return out->sm_arch > 0;
    }
#endif

    // Helper device function computing one element given loaded inputs and scalar args.
    // Using an inline helper avoids duplicating DAG code between vec4 and scalar tail!
    ss << "__device__ __forceinline__ void _jt_eval_elem(\n";
    bool first_arg = true;
    auto sep = [&]() { if (!first_arg) ss << ",\n"; first_arg = false; };
    for (int d = 0; d < plan.rank; ++d) {
        if (index_axes & (1u << d)) {
            sep();
            ss << "    int coord" << d;
        }
    }
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        sep();
        ss << "    " << storage_ctype(plan.inputs[k].dtype) << " in_v" << k;
    }
    for (size_t k = 0; k < plan.scalar_arrays.size(); ++k) {
        sep();
        ss << "    " << storage_ctype(plan.scalar_arrays[k].dtype) << " sc" << k;
    }
    for (size_t k = 0; k < plan.outputs.size(); ++k) {
        sep();
        ss << "    " << storage_ctype(plan.outputs[k].dtype) << "& out_v" << k;
    }
    ss << "\n) {\n";

    // Bind external inputs into v{vi}
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        int vi = plan.inputs[k].fop_var_idx;
        ss << "    " << storage_ctype(plan.inputs[k].dtype) << " v" << vi << " = in_v" << k << ";\n";
    }
    for (const auto& d : descs) emit_op(d);
    for (size_t k = 0; k < plan.outputs.size(); ++k) {
        int vi = plan.outputs[k].fop_var_idx;
        ss << "    out_v" << k << " = v" << vi << ";\n";
    }
#ifdef IS_ROCM
    ss << "    return;\n";
#endif
    ss << "}\n\n";

    // Kernel signature: flat typed parameters matching launch trampoline exact order
    ss << "extern \"C\" __global__ __launch_bounds__(256) void jittor_nvrtc_kernel(\n";
    ss << "    int num";
    if (plan.vec_width > 1) ss << ",\n    int vec_num";
#ifndef IS_ROCM
    // Alignment and pitches can change on a jit-key hit. The source-keyed
    // binary includes both load modes and selects one per input at launch.
    if (plan.vec_width > 1) ss << ",\n    unsigned int gather_mask";
#endif
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        ss << ",\n    const " << storage_ctype(plan.inputs[k].dtype) << "* in" << k;
    }
    for (size_t k = 0; k < plan.outputs.size(); ++k) {
        ss << ",\n    " << storage_ctype(plan.outputs[k].dtype) << "* out" << k;
    }
    for (size_t k = 0; k < plan.scalar_arrays.size(); ++k) {
        ss << ",\n    " << storage_ctype(plan.scalar_arrays[k].dtype) << " sc" << k;
    }
    if (needs_coordinates) {
        for (int d = 0; d < plan.rank; ++d) {
            if (!(plan.coordinate_mask & (1u << d))) continue;
            if (d > 0) ss << ",\n    JtIndexDivisor shape" << d;
            if (d < plan.rank - 1) ss << ",\n    JtIndexDivisor above" << d;
        }
    }
    if (plan.any_strided) {
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            if (!plan.inputs[k].is_strided) continue;
            for (int d = 0; d < plan.rank; ++d) {
                if (plan.inputs[k].stride_mask & (1u << d)) {
                    ss << ",\n    int stride_" << k << "_" << d;
                }
            }
        }
    }
    ss << "\n) {\n";
    // `num` is guaranteed < INT32_MAX and grid*block <= 65535*256 < 1.7e7,
    // so unsigned 32-bit induction variables cannot overflow and avoid 64-bit
    // loop arithmetic and extra register pressure.
    ss << "    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;\n";
    ss << "    unsigned int gstride = gridDim.x * blockDim.x;\n";

    // Use the same indexing for the first lane of a pack and each
    // scalar lane. Stride metadata remains a launch argument.
    const auto emit_offsets = [&](int only_input = -1) {
        uint32_t axes = only_input < 0 ? plan.coordinate_mask : plan.inputs[only_input].stride_mask;
        if (!plan.any_strided && !index_axes) return;
        for (int d = 0; d < plan.rank; ++d) {
            if (!(axes & (1u << d))) continue;
            ss << "        int c" << d << " = ";
            if (plan.rank == 1) ss << "i";
            else if (plan.fixed_coordinates) {
                int64 above = 1;
                for (int j = d + 1; j < plan.rank; ++j) above *= main_shape[j];
                ss << "(unsigned int)i / " << above << "u";
                if (d > 0) ss << " % " << main_shape[d] << "u";
            } else if (d == 0) ss << "above0.div(i)";
            else if (d == plan.rank - 1) ss << "shape" << d << ".mod(i)";
            else ss << "shape" << d << ".mod(above" << d << ".div(i))";
            ss << ";\n";
        }
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            const auto& input = plan.inputs[k];
            if (!input.is_strided || (only_input >= 0 && (int)k != only_input)) continue;
            ss << "        int off" << k << " = 0";
            for (int d = 0; d < plan.rank; ++d) {
                if (input.stride_mask & (1u << d))
                    ss << " + c" << d << " * stride_" << k << "_" << d;
            }
            ss << ";\n";
        }
    };
    const auto input_offset = [&](size_t k) -> std::string {
        const auto& input = plan.inputs[k];
        if (input.is_scalar) return "0";
        return input.is_strided ? "off" + std::to_string(k) : "i";
    };
    // A zero inner stride permits one load unless a pack crosses the
    // broadcast span. Only the crossing case needs distinct lane values.
    const auto broadcast_lanes = [&](const NvrtcInputBinding& input) {
#ifdef IS_ROCM
        return false;
#else
        return input.is_strided && input.stride_mask && lane_broadcast(input);
#endif
    };
    const auto emit_eval = [&](int lane, bool use_raw, bool fast_no_gather) {
        constexpr const char* fields[] = {".x", ".y", ".z", ".w"};
        std::string suffix;
        if (lane >= 0)
            suffix = use_raw ? "[" + std::to_string(lane) + "]" : fields[lane];
        ss << "        _jt_eval_elem(";
        bool first = true;
        const auto sep = [&]() { if (!first) ss << ", "; first = false; };
        for (int d = 0; d < plan.rank; ++d) {
            if (!(index_axes & (1u << d))) continue;
            sep();
            ss << "c" << d;
            if (d == plan.rank - 1 && lane > 0) ss << " + " << lane;
        }
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            sep();
            ss << "iv" << k;
            if (lane >= 0 && !fast_no_gather && broadcast_lanes(plan.inputs[k])) ss << "[" << lane << "]";
            else if (!lane_broadcast(plan.inputs[k])) ss << suffix;
        }
        for (size_t k = 0; k < plan.scalar_arrays.size(); ++k) {
            sep();
            ss << "sc" << k;
        }
        for (size_t k = 0; k < plan.outputs.size(); ++k) {
            sep();
            ss << "ov" << k << suffix;
        }
        ss << ");\n";
    };

#ifndef IS_ROCM
    const auto emit_crossing_load = [&](size_t k, int w, const std::string& target) {
        ss << "            #pragma unroll\n"
           << "            for (int j = 0; j < " << w << "; ++j) {\n"
           << "                int i = (int)(vi * " << w << "u) + j;\n";
        emit_offsets((int)k);
        ss << "                " << target << "[j] = in" << k << "[off" << k << "];\n"
           << "            }\n";
    };
#endif
    const auto emit_vec_loop_impl = [&](int w, bool use_raw, const char* count_expr, bool fast_no_gather) {
        // Load every input before storing outputs so a dying input buffer
        // can also serve as an output.
        ss << "    for (unsigned int vi = tid; vi < (unsigned int)" << count_expr << "; vi += gstride) {\n";
        const bool need_elem_i = plan.any_strided || index_axes != 0 || !fast_no_gather;
        if (need_elem_i) {
            ss << "        int i = (int)(vi * " << w << "u);\n";
        }
        std::string pack_index = "vi";
#ifndef IS_ROCM
        if (!fast_no_gather && plan.any_strided && plan.rank >= 2 && (plan.coordinate_mask & inner_axis)) {
            // Within each 16-row tile, consecutive threads take the same
            // pack from adjacent rows. A transposed operand then reads adjacent
            // words, and every output pack still belongs to exactly one thread.
            ss << "        if (gather_mask & " << kTransposeTile << "u) {\n";
            if (plan.fixed_coordinates) {
                ss << "            unsigned cols = " << main_shape[plan.rank - 1] << "u;\n"
                   << "            unsigned row = (unsigned)i / cols;\n";
            } else {
                ss << "            unsigned cols = shape" << (plan.rank - 1) << ".value;\n"
                   << "            unsigned row = shape" << (plan.rank - 1) << ".div(i);\n";
            }
            ss << "            unsigned base = (row & ~15u) * cols;\n"
               << "            unsigned col = (((unsigned)i - base) >> 4) & ~" << (w - 1) << "u;\n"
               << "            i = base + (vi & 15u) * cols + col;\n"
               << "        }\n";
            pack_index = "(unsigned)i / " + std::to_string(w) + "u";
        }
#endif
        emit_offsets();
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            auto dtype = plan.inputs[k].dtype;
            auto offset = input_offset(k);
#ifndef IS_ROCM
            if (!fast_no_gather && broadcast_lanes(plan.inputs[k])) {
                ss << "        " << storage_ctype(dtype) << " iv" << k << "[" << w << "];\n"
                   << "        if (gather_mask & " << (1u << k) << "u) {\n";
                emit_crossing_load(k, w, "iv" + std::to_string(k));
                ss << "        } else {\n"
                   << "            auto value = in" << k << "[" << offset << "];\n"
                   << "            #pragma unroll\n"
                   << "            for (int j = 0; j < " << w << "; ++j) iv" << k << "[j] = value;\n"
                   << "        }\n";
                continue;
            }
#endif
            if (lane_broadcast(plan.inputs[k])) {
                ss << "        " << storage_ctype(dtype) << " iv" << k
                   << " = in" << k << "[" << offset << "];\n";
            } else {
                const char* pack = use_raw ? nvrtc_raw_pack_ctype(dtype, w) : nvrtc_pack_ctype(dtype, w);
                const std::string var = "iv" + std::to_string(k) + (use_raw ? "_raw" : "");
                if (fast_no_gather) {
                    if (!plan.inputs[k].is_strided) {
                        ss << "        " << pack << " " << var
                           << " = reinterpret_cast<const " << pack << "*>(in" << k << ")[vi];\n";
                    } else {
                        ss << "        " << pack << " " << var
                           << " = *reinterpret_cast<const " << pack << "*>(in" << k << " + " << offset << ");\n";
                    }
                } else {
                    ss << "        " << pack << " " << var << ";\n";
#ifndef IS_ROCM
                    ss << "        if (gather_mask & " << (1u << k) << "u) {\n"
                       << "            auto* lanes = reinterpret_cast<" << storage_ctype(dtype)
                       << "*>(&" << var << ");\n";
                    if (plan.inputs[k].is_strided && plan.rank > 1) {
                        ss << "            if (gather_mask & " << kCrossRow << "u) {\n";
                        emit_crossing_load(k, w, "lanes");
                        ss << "            } else\n";
                    }
                    ss << "            #pragma unroll\n"
                       << "            for (int j = 0; j < " << w << "; ++j) lanes[j] = in"
                       << k << "[" << offset << " + j";
                    if (plan.inputs[k].is_strided)
                        ss << " * stride_" << k << "_" << (plan.rank - 1);
                    ss << "];\n        } else\n";
#endif
                    ss << "        " << var << " = *reinterpret_cast<const " << pack
                       << "*>(in" << k << " + " << offset << ");\n";
                }
                if (use_raw) {
                    ss << "        const auto* iv" << k << " = reinterpret_cast<const "
                       << storage_ctype(dtype) << "*>(&iv" << k << "_raw);\n";
                }
            }
        }
        for (size_t k = 0; k < plan.outputs.size(); ++k) {
            auto dtype = plan.outputs[k].dtype;
            const char* pack = use_raw ? nvrtc_raw_pack_ctype(dtype, w) : nvrtc_pack_ctype(dtype, w);
            ss << "        " << pack << " ov" << k << (use_raw ? "_raw" : "") << ";\n";
            if (use_raw) {
                ss << "        auto* ov" << k << " = reinterpret_cast<"
                   << storage_ctype(dtype) << "*>(&ov" << k << "_raw);\n";
            }
        }
        for (int lane = 0; lane < w; ++lane) emit_eval(lane, use_raw, fast_no_gather);
        for (size_t k = 0; k < plan.outputs.size(); ++k) {
            const char* pack = use_raw ? nvrtc_raw_pack_ctype(plan.outputs[k].dtype, w)
                                       : nvrtc_pack_ctype(plan.outputs[k].dtype, w);
            ss << "        reinterpret_cast<" << pack
               << "*>(out" << k << ")[" << pack_index << "] = ov" << k << (use_raw ? "_raw" : "") << ";\n";
        }
        ss << "    }\n";
    };

    const auto emit_vec_loop = [&](int w, bool use_raw, const char* count_expr) {
#ifdef IS_ROCM
        emit_vec_loop_impl(w, use_raw, count_expr, true);
#else
        // Hoist the warp-uniform gather_mask==0 check outside the hot loop so
        // ptxas never predicates scalar gather loads inside the aligned fast loop.
        ss << "    if (gather_mask == 0u) {\n";
        emit_vec_loop_impl(w, use_raw, count_expr, true);
        ss << "    } else {\n";
        emit_vec_loop_impl(w, use_raw, count_expr, false);
        ss << "    }\n";
#endif
    };

    const bool has_v4_fallback = (vec_width == 8 && plan.any_strided);
    if (has_v4_fallback) {
        ss << "    if (vec_num > 0) {\n";
        emit_vec_loop(8, true, "vec_num");
        ss << "    } else if (vec_num < 0) {\n";
        ss << "        int v4_num = -vec_num;\n";
        emit_vec_loop(4, true, "v4_num");
        ss << "    }\n";
        ss << "    unsigned int tail_start = (vec_num > 0) ? ((unsigned int)vec_num * 8u) : ((vec_num < 0) ? ((unsigned int)(-vec_num) * 4u) : 0u);\n";
        ss << "    unsigned int remaining = (unsigned int)num - tail_start;\n";
        ss << "    for (unsigned int t = tid; t < remaining; t += gstride) {\n";
        ss << "        int i = (int)(tail_start + t);\n";
    } else {
        if (vec_width > 1) {
            emit_vec_loop(vec_width, vec_width != 4, "vec_num");
        }
        // Scalar tail and the fallback for layouts that cannot load a pack.
        ss << "    unsigned int tail_start = ";
        if (vec_width > 1) ss << "(unsigned int)vec_num * " << vec_width << "u;\n";
        else ss << "0u;\n";
        ss << "    unsigned int remaining = (unsigned int)num - tail_start;\n";
        ss << "    for (unsigned int t = tid; t < remaining; t += gstride) {\n";
        ss << "        int i = (int)(tail_start + t);\n";
    }
    emit_offsets();
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        ss << "        " << storage_ctype(plan.inputs[k].dtype) << " iv" << k
           << " = in" << k << "[" << input_offset(k) << "];\n";
    }
    for (size_t k = 0; k < plan.outputs.size(); ++k)
        ss << "        " << storage_ctype(plan.outputs[k].dtype) << " ov" << k << ";\n";
    emit_eval(-1, false, true);
    for (size_t k = 0; k < plan.outputs.size(); ++k)
        ss << "        out" << k << "[i] = ov" << k << ";\n";
    ss << "    }\n";
#ifdef IS_ROCM
    ss << "    return;\n";
#endif
    ss << "}\n";

    out->jit_key = *jit_key;
    out->cuda_source = ss.str();
    out->math_policy = extract_math_policy(*jit_key);
    out->plan = std::move(plan);
#ifdef IS_ROCM
    out->hip_arch = detect_hip_arch();
    return !out->hip_arch.empty();
#else
    out->sm_arch = detect_sm_arch();
    return out->sm_arch > 0;
#endif
}

static uint64_t fnv1a_64(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct NvrtcDiskHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t sm_arch;
    uint32_t is_cubin;
    uint64_t source_hash;
    uint64_t image_size;
};

static bool load_cached_image(const std::string& path, int sm_arch, uint64_t src_hash,
                              std::vector<char>& image, bool& is_cubin) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    NvrtcDiskHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != kNvrtcCacheMagic || hdr.version != kNvrtcCacheVersion ||
        hdr.sm_arch != (uint32_t)sm_arch || hdr.source_hash != src_hash ||
        hdr.image_size == 0 || hdr.image_size > (64u << 20)) {
        return false;
    }
    image.resize((size_t)hdr.image_size);
    ifs.read(image.data(), (std::streamsize)hdr.image_size);
    if (!ifs || (size_t)ifs.gcount() != (size_t)hdr.image_size) {
        image.clear();
        return false;
    }
    is_cubin = hdr.is_cubin != 0;
    return true;
}

static void save_cached_image(const std::string& path, int sm_arch, uint64_t src_hash,
                              const std::vector<char>& image, bool is_cubin) {
    if (path.empty() || image.empty()) return;
    static std::atomic<uint64_t> tmp_seq{0};
    std::string tmp_path = path + ".tmp." + std::to_string(getpid()) + "."
        + std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
    NvrtcDiskHeader hdr{};
    hdr.magic = kNvrtcCacheMagic;
    hdr.version = kNvrtcCacheVersion;
    hdr.sm_arch = (uint32_t)sm_arch;
    hdr.is_cubin = is_cubin ? 1u : 0u;
    hdr.source_hash = src_hash;
    hdr.image_size = (uint64_t)image.size();
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(image.data(), (std::streamsize)image.size());
        ofs.flush();
        if (!ofs) {
            std::remove(tmp_path.c_str());
            return;
        }
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
    }
}

#endif // IS_CUDA && !IS_COREX && !_WIN32

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
// Shared compiled CUBIN/PTX binary + per-CUcontext loaded module cache,
// deduplicated across distinct jit_keys that emit identical CUDA kernel source.
struct NvrtcCompiledBinary {
    std::vector<char> image;
    bool is_cubin = true;
    int sm_arch = 0;

    struct DeviceFunc {
        CUmodule mod = nullptr;
        CUfunction func = nullptr;
    };
    std::mutex mu;
    // Keyed by CUcontext so multi-GPU and context switches stay 100% isolated.
    // Modules live for the process lifetime (matching dlopen'd JIT .so handles)
    // so unloading can never race with in-flight stream launches or exit teardown.
    std::unordered_map<CUcontext, DeviceFunc> loaded;
    // Immutable first-context lock-free fast slot (published once under `mu`).
    std::atomic<CUcontext> fast_ctx{nullptr};
    CUfunction fast_fn = nullptr;

    CUfunction get_or_load_for_current_context(bool allow_load = true) {
        auto& api = nvrtc_api();
        CUcontext ctx = nullptr;
        if (api.cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) {
            if (!allow_load) return nullptr;
            LOGf << "NVRTC launch failed: no active CUDA context on calling thread";
        }
        if (fast_ctx.load(std::memory_order_acquire) == ctx) {
            return fast_fn;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            auto it = loaded.find(ctx);
            if (it != loaded.end()) return it->second.func;
        }
        if (!allow_load) return nullptr;
        if (PREDICT_BRANCH_NOT_TAKEN(graph_capture_recording)) {
            // cuModuleLoadDataEx is disallowed during CUDA stream capture; mark
            // the recording retryable so the caller runs once outside capture
            // (loading the module) and captures cleanly on the next step.
            graph_capture_refuse("NVRTC module load during graph capture", true);
            return nullptr;
        }
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        CUresult rc = CUDA_SUCCESS;
        CUresult rc_fn = CUDA_SUCCESS;
        {
            // Release the Python GIL across driver module loading: CUPTI's
            // background callback thread holds CUPTI's internal lock while
            // acquiring the GIL (PyGILState_Ensure), and cuModuleLoadDataEx
            // acquires CUPTI's lock inside libcuda.so.1.
            GILReleaseScope gil_release;
            rc = api.cuModuleLoadDataEx(&mod, image.data(), 0, nullptr, nullptr);
            if (rc == CUDA_SUCCESS && mod) {
                rc_fn = api.cuModuleGetFunction(&fn, mod, "jittor_nvrtc_kernel");
            }
        }
        if (rc != CUDA_SUCCESS || !mod) {
            const char* err = "unknown";
            if (api.cuGetErrorString) api.cuGetErrorString(rc, &err);
            LOGf << "cuModuleLoadDataEx failed for NVRTC kernel (code=" >> rc << "):" << err >> take_device_index_fault();
        }
        if (rc_fn != CUDA_SUCCESS || !fn) {
            const char* err = "unknown";
            if (api.cuGetErrorString) api.cuGetErrorString(rc_fn, &err);
            LOGf << "cuModuleGetFunction failed for NVRTC kernel (code=" >> rc_fn << "):" << err >> take_device_index_fault();
        }
        CUfunction out_fn = nullptr;
        bool unload_dup = false;
        {
            std::lock_guard<std::mutex> lock(mu);
            auto& slot = loaded[ctx];
            if (!slot.func) {
                slot.mod = mod;
                slot.func = fn;
            } else {
                unload_dup = true;
            }
            out_fn = slot.func;
            if (!fast_ctx.load(std::memory_order_relaxed) && out_fn) {
                fast_fn = out_fn;
                fast_ctx.store(ctx, std::memory_order_release);
            }
        }
        if (unload_dup && mod && api.cuModuleUnload) {
            api.cuModuleUnload(mod);
        }
        return out_fn;
    }

    void preload_if_context_active() {
        if (graph_capture_recording) return;
        auto& api = nvrtc_api();
        if (!api.available) return;
        CUcontext ctx = nullptr;
        if (api.cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) return;
        get_or_load_for_current_context(true);
    }
};

struct NvrtcInflightCompile {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    std::shared_ptr<NvrtcCompiledBinary> result;
};

struct NvrtcBinaryCache {
    std::mutex mu;
    std::unordered_map<std::string, std::shared_ptr<NvrtcCompiledBinary>> by_source;
    std::unordered_map<std::string, std::shared_ptr<NvrtcInflightCompile>> inflight;
    std::atomic<int64_t> unique_binaries{0};
    std::atomic<int64_t> source_bytes{0};
    std::atomic<int64_t> image_bytes{0};
    std::atomic<int64_t> singleflight_owners{0};
    std::atomic<int64_t> singleflight_waiters{0};
};

static NvrtcBinaryCache& nvrtc_binary_cache() {
    static auto* cache = new NvrtcBinaryCache();
    return *cache;
}
#endif

} // namespace

struct NvrtcFusedKernel {
    NvrtcKernelPlan plan;
    std::once_flag fallback_once;
    std::shared_ptr<FusedOpContext> fallback_context;
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    std::shared_ptr<NvrtcCompiledBinary> binary;

    CUfunction get_or_load_for_current_context(bool allow_load = true) {
        return binary->get_or_load_for_current_context(allow_load);
    }

    void preload_if_context_active() {
        binary->preload_if_context_active();
    }
#elif defined(IS_ROCM)
    std::vector<char> image;
    bool is_cubin = true;
    int sm_arch = 0;
    std::mutex mu;
    // Modules remain resident for graph replay and asynchronous launches.
    std::unordered_map<int, hipFunction_t> loaded;
    std::atomic<hipFunction_t> fast_fn[16]{};

    hipFunction_t get_or_load_for_current_context(int dev) {
        if (static_cast<unsigned>(dev) < 16) {
            auto fn = fast_fn[dev].load(std::memory_order_acquire);
            if (fn) return fn;
        }
        std::lock_guard<std::mutex> lock(mu);
        auto it = loaded.find(dev);
        if (it != loaded.end()) return it->second;
        if (graph_capture_recording) {
            graph_capture_refuse("HIPRTC module load during graph capture", true);
            return nullptr;
        }
        hipModule_t module = nullptr;
        hipFunction_t fn = nullptr;
        auto rc = hipModuleLoadData(&module, image.data());
        if (rc == hipSuccess) rc = hipModuleGetFunction(&fn, module, "jittor_nvrtc_kernel");
        if (rc != hipSuccess || !fn) {
            if (module) (void)hipModuleUnload(module);
            LOGf << "HIPRTC module load failed:" << hipGetErrorString(rc);
        }
        loaded.emplace(dev, fn);
        if (static_cast<unsigned>(dev) < 16)
            fast_fn[dev].store(fn, std::memory_order_release);
        return fn;
    }

    void preload_if_context_active() {
        if (!graph_capture_recording) get_or_load_for_current_context(current_device());
    }
#endif
};

bool nvrtc_is_available() {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    return nvrtc_api().available;
#elif defined(IS_ROCM)
    return hiprtc_api().available && !detect_hip_arch().empty();
#else
    return false;
#endif
}

bool nvrtc_can_compile(FusedOp* fop) {
#if (defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)) || defined(IS_ROCM)
    return analyze_and_build(fop, nullptr, nullptr);
#else
    (void)fop;
    return false;
#endif
}

bool nvrtc_build_snapshot(FusedOp* fop, const std::string& jit_key, NvrtcCompileSnapshot& out) {
#if (defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)) || defined(IS_ROCM)
    return analyze_and_build(fop, &jit_key, &out);
#else
    (void)fop; (void)jit_key; (void)out;
    return false;
#endif
}

std::shared_ptr<NvrtcFusedKernel> nvrtc_compile_snapshot(const NvrtcCompileSnapshot& snap) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    auto& api = nvrtc_api();
    if (!api.available || snap.sm_arch <= 0 || snap.cuda_source.empty()) return nullptr;

    // Build the exact normalized compile option list and target mode BEFORE
    // computing the cache fingerprint so in-memory and disk keys always cover
    // the real NVRTC invocation (including sm_XX CUBIN vs compute_XX PTX).
    const bool emit_cubin = (api.nvrtcGetCUBINSize != nullptr && api.nvrtcGetCUBIN != nullptr);
    std::string arch_opt = std::string("--gpu-architecture=") +
        (emit_cubin ? "sm_" : "compute_") + std::to_string(snap.sm_arch);
    std::vector<const char*> opts;
    opts.push_back(arch_opt.c_str());
    if (snap.math_policy == "strict") {
        opts.push_back("--fmad=false");
        opts.push_back("--prec-div=true");
        opts.push_back("--prec-sqrt=true");
    } else if (snap.math_policy == "fast" || snap.math_policy == "default") {
        opts.push_back("--use_fast_math");
    }

    std::string cache_tag = (api.version_ok ? api.version : std::string("unknown"))
        + "|" + snap.math_policy
        + "|target=" + (emit_cubin ? "cubin" : "ptx");
    for (const char* opt : opts) {
        cache_tag.push_back('|');
        cache_tag += opt;
    }
    cache_tag.push_back('\n');
    cache_tag += snap.cuda_source;

    auto kernel = std::make_shared<NvrtcFusedKernel>();
    kernel->plan = snap.plan;

    // 1. In-memory source-content deduplication + per-key singleflight
    //    coordination: concurrent threads with distinct jit_keys emitting the
    //    same CUDA program wait on the first compiler instead of compiling
    //    redundantly. Failure erases the inflight entry so future calls retry.
    auto& bin_cache = nvrtc_binary_cache();
    std::shared_ptr<NvrtcInflightCompile> my_inflight;
    {
        std::shared_ptr<NvrtcInflightCompile> wait_inflight;
        {
            std::lock_guard<std::mutex> lock(bin_cache.mu);
            auto it = bin_cache.by_source.find(cache_tag);
            if (it != bin_cache.by_source.end()) {
                kernel->binary = it->second;
                return kernel;
            }
            auto inf = bin_cache.inflight.find(cache_tag);
            if (inf != bin_cache.inflight.end()) {
                wait_inflight = inf->second;
                bin_cache.singleflight_waiters.fetch_add(1, std::memory_order_relaxed);
            } else {
                my_inflight = std::make_shared<NvrtcInflightCompile>();
                bin_cache.inflight.emplace(cache_tag, my_inflight);
                bin_cache.singleflight_owners.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (wait_inflight) {
            {
                GILReleaseScope gil_release;
                std::unique_lock<std::mutex> wlock(wait_inflight->mu);
                wait_inflight->cv.wait(wlock, [&]() { return wait_inflight->done; });
            }
            if (wait_inflight->result) {
                kernel->binary = wait_inflight->result;
                return kernel;
            }
            return nullptr;
        }
    }

    struct InflightGuard {
        NvrtcBinaryCache& cache;
        const std::string& key;
        std::shared_ptr<NvrtcInflightCompile> slot;
        std::shared_ptr<NvrtcCompiledBinary> published;
        void publish(std::shared_ptr<NvrtcCompiledBinary>& bin) {
            std::lock_guard<std::mutex> lock(cache.mu);
            auto res = cache.by_source.emplace(key, bin);
            if (res.second) {
                cache.unique_binaries.fetch_add(1, std::memory_order_relaxed);
                cache.source_bytes.fetch_add((int64_t)key.size(), std::memory_order_relaxed);
                cache.image_bytes.fetch_add((int64_t)bin->image.size(), std::memory_order_relaxed);
            } else {
                bin = res.first->second;
            }
            published = bin;
        }
        ~InflightGuard() noexcept {
            {
                std::lock_guard<std::mutex> lock(cache.mu);
                auto it = cache.inflight.find(key);
                if (it != cache.inflight.end() && it->second == slot) {
                    cache.inflight.erase(it);
                }
            }
            {
                std::lock_guard<std::mutex> wlock(slot->mu);
                slot->result = published;
                slot->done = true;
            }
            slot->cv.notify_all();
        }
    } inflight_guard{bin_cache, cache_tag, my_inflight, nullptr};

    uint64_t src_hash = fnv1a_64(cache_tag.data(), cache_tag.size());
    std::string disk_path;
    // Skip persistent disk cache when nvrtcVersion() could not be queried.
    if (api.version_ok && !cache_path.empty() && !snap.jit_key.empty()) {
        disk_path = cache_path + "/jit/nvrtc_" + content_hash(cache_tag)
            + (emit_cubin ? ".nvrtc.cubin" : ".nvrtc.ptx");
    }

    auto bin = std::make_shared<NvrtcCompiledBinary>();
    bin->sm_arch = snap.sm_arch;

    if (!disk_path.empty() &&
        load_cached_image(disk_path, snap.sm_arch, src_hash, bin->image, bin->is_cubin)) {
        g_nvrtc_disk_hit_count.fetch_add(1, std::memory_order_relaxed);
        inflight_guard.publish(bin);
        kernel->binary = bin;
        LOGvv << "NVRTC disk cache hit:" << disk_path;
        return kernel;
    }

    nvrtcProgram prog = nullptr;
    nvrtcResult rc = api.nvrtcCreateProgram(
        &prog, snap.cuda_source.c_str(), "jittor_nvrtc.cu", 0, nullptr, nullptr);
    if (rc != NVRTC_SUCCESS || !prog) {
        g_nvrtc_fallback_count.fetch_add(1, std::memory_order_relaxed);
        LOGv << "nvrtcCreateProgram failed with code" << rc << ", falling back to nvcc";
        return nullptr;
    }

    {
        GILReleaseScope gil_release;
        if (PREDICT_BRANCH_NOT_TAKEN(snap.test_compile_delay_ms > 0)) {
            int ms = std::min(snap.test_compile_delay_ms, 5000);
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        }
        rc = api.nvrtcCompileProgram(prog, (int)opts.size(), opts.data());
    }
    if (rc != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        std::string log_msg;
        if (api.nvrtcGetProgramLogSize(prog, &log_sz) == NVRTC_SUCCESS && log_sz > 1) {
            log_msg.resize(log_sz);
            api.nvrtcGetProgramLog(prog, &log_msg[0]);
        }
        api.nvrtcDestroyProgram(&prog);
        g_nvrtc_fallback_count.fetch_add(1, std::memory_order_relaxed);
        LOGv << "nvrtcCompileProgram failed (code=" >> rc << "), falling back to nvcc. Log:\n" << log_msg;
        return nullptr;
    }

    size_t img_sz = 0;
    if (emit_cubin) {
        rc = api.nvrtcGetCUBINSize(prog, &img_sz);
        if (rc == NVRTC_SUCCESS && img_sz > 0) {
            bin->image.resize(img_sz);
            rc = api.nvrtcGetCUBIN(prog, bin->image.data());
            bin->is_cubin = true;
        }
    } else {
        rc = api.nvrtcGetPTXSize(prog, &img_sz);
        if (rc == NVRTC_SUCCESS && img_sz > 0) {
            bin->image.resize(img_sz);
            rc = api.nvrtcGetPTX(prog, bin->image.data());
            bin->is_cubin = false;
        }
    }
    api.nvrtcDestroyProgram(&prog);

    if (rc != NVRTC_SUCCESS || bin->image.empty()) {
        g_nvrtc_fallback_count.fetch_add(1, std::memory_order_relaxed);
        LOGv << "nvrtcGetCUBIN/PTX failed (code=" >> rc << "), falling back to nvcc";
        return nullptr;
    }

    g_nvrtc_compile_count.fetch_add(1, std::memory_order_relaxed);
    if (!disk_path.empty()) {
        save_cached_image(disk_path, snap.sm_arch, src_hash, bin->image, bin->is_cubin);
    }
    inflight_guard.publish(bin);
    kernel->binary = bin;
    LOGvv << "NVRTC compiled" << (bin->is_cubin ? "CUBIN" : "PTX")
          << "(" >> kernel->binary->image.size() << "bytes) for" << snap.jit_key;
    return kernel;
#elif defined(IS_ROCM)
    auto& api = hiprtc_api();
    if (!api.available || snap.hip_arch.empty() || snap.cuda_source.empty() || snap.math_policy != "strict")
        return nullptr;
    const std::string arch_opt = "--offload-arch=" + snap.hip_arch;
    const char* opts[] = {arch_opt.c_str(), "-O3", "-fno-fast-math", "-ffp-contract=off"};
    // The emitted program (including the argument ABI), compiler version,
    // ISA and options determine the image, not the graph's JIT key. In
    // particular, compile_shapes can distinguish graphs whose coordinates
    // never appear in the emitted source. Each caller still owns its plan.
    std::string tag = api.version + "|" + snap.math_policy;
    for (auto opt : opts) tag += std::string("|") + opt;
    tag += "\n" + snap.cuda_source;
    uint64_t hash = fnv1a_64(tag.data(), tag.size());
    std::string path;
    if (!cache_path.empty() && !snap.jit_key.empty())
        path = cache_path + "/jit/hiprtc_" + content_hash(tag) + ".hiprtc.hsaco";
    auto kernel = std::make_shared<NvrtcFusedKernel>();
    kernel->plan = snap.plan;
    auto disk_hit = [&] {
        if (path.empty() || !load_cached_image(path, 0, hash, kernel->image, kernel->is_cubin))
            return false;
        g_nvrtc_disk_hit_count.fetch_add(1, std::memory_order_relaxed);
        LOGvv << "HIPRTC disk cache hit:" << path << "for" << snap.jit_key;
        return true;
    };
    if (disk_hit()) return kernel;

    // DTK's LLVM compilation must remain serialized. Recheck under the
    // same mutex so multiple compile workers with identical source don't
    // all compile it after observing the initial disk miss. Publish before
    // releasing the mutex. Never wait for it while holding the Python GIL.
    GILReleaseScope gil_release;
    std::lock_guard<std::mutex> lock(api.compile_mu);
    if (disk_hit()) return kernel;
    hiprtcProgram prog = nullptr;
    auto rc = api.create(&prog, snap.cuda_source.c_str(), "jittor_hiprtc.hip", 0, nullptr, nullptr);
    if (rc == HIPRTC_SUCCESS && prog) {
        rc = api.compile(prog, sizeof(opts) / sizeof(opts[0]), opts);
        if (rc == HIPRTC_SUCCESS) {
            size_t size = 0;
            rc = api.code_size(prog, &size);
            if (rc == HIPRTC_SUCCESS && size > 0 && size <= (64u << 20)) {
                kernel->image.resize(size);
                rc = api.code(prog, kernel->image.data());
            }
        } else {
            size_t size = 0;
            if (api.log_size(prog, &size) == HIPRTC_SUCCESS && size > 1) {
                std::string log(size, '\0');
                api.log(prog, &log[0]);
                LOGv << "HIPRTC compile failed, falling back to hipcc:" << log;
            }
        }
        api.destroy(&prog);
    }
    if (rc != HIPRTC_SUCCESS || kernel->image.empty()) {
        g_nvrtc_fallback_count.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    g_nvrtc_compile_count.fetch_add(1, std::memory_order_relaxed);
    if (!path.empty()) save_cached_image(path, 0, hash, kernel->image, true);
    LOGvv << "HIPRTC compiled:" << path << "for" << snap.jit_key;
    return kernel;
#else
    (void)snap;
    return nullptr;
#endif
}

void nvrtc_fused_entry(Op* op) {
#if (defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)) || defined(IS_ROCM)
    auto* fop = static_cast<FusedOp*>(op);
    ASSERT(fop->context && fop->context->nvrtc_kernel);
    auto& kernel = *fop->context->nvrtc_kernel;
    const auto& plan = kernel.plan;

    // The parallel compiler can republish an already compiled segment
    // after use_nvrtc changes. Honor the current policy even on a hot hit.
    // The source profiler also needs nvcc's inspectable forwarded stores.
    if (PREDICT_BRANCH_NOT_TAKEN((!use_nvrtc && plan.reduction) ||
                                 (profiler_enable && plan.column_write_through))) {
        std::call_once(kernel.fallback_once, [&] {
            // Cached segment wires can omit edges and indices. Rebuild them
            // on a private copy, leaving the executing segment untouched.
            FusedOp copy(*fop);
            if (!copy.edges_valid) {
                copy.batch_plan = fop->batch_plan;
                copy.batch_var_fused = fop->batch_var_fused;
                copy.batch_stamp_wanted = fop->batch_stamp_wanted;
                copy.update_ops_and_edges();
            }
            copy.ensure_indices();
            auto ctx = std::make_shared<FusedOpContext>();
            copy.context_owner = ctx;
            copy.context = ctx.get();
            ctx->setup(&copy);
            copy.prepare_fused_key(get_jk());
            ctx->entry = OpCompiler::do_compile(&copy);
            kernel.fallback_context = std::move(ctx);
        });
        auto* original = fop->context;
        Deleter restore([&] { fop->context = original; });
        fop->context = kernel.fallback_context.get();
        fop->context->entry(fop);
        return;
    }

    // Output 0 defines the reduced domain, even with a forwarded source.
    Var* ref_out = fop->vars[plan.outputs[0].fop_var_idx].var;
    int num = (int)ref_out->num;
    if (num == 0) return;

    // Collect pointers and verify alignment for vectorized path
    void* in_ptrs[24];
    void* out_ptrs[16];
    const int inner_dim = plan.rank - 1;
    const int width = plan.vec_width;
    for (size_t k = 0; k < plan.inputs.size(); ++k) {
        Var* v = fop->vars[plan.inputs[k].fop_var_idx].var;
        in_ptrs[k] = v->ptr<void>();
    }
    for (size_t k = 0; k < plan.outputs.size(); ++k) {
        Var* v = fop->vars[plan.outputs[k].fop_var_idx].var;
        out_ptrs[k] = v->ptr<void>();
    }

    auto input_stride = [&](const NvrtcInputBinding& ib, int d) -> int64 {
        if (ib.transpose_op_idx >= 0) {
            auto* ftop = static_cast<FuseTransposeOp*>(fop->ops[ib.transpose_op_idx]);
            return ftop->x->storage_stride((uint)ftop->axes[d]);
        }
        return fop->vars[ib.fop_var_idx].var->storage_stride((uint)d);
    };

    uint32_t gather_mask = 0;
    auto select_pack = [&](int w) -> bool {
        if (num < w || (plan.any_strided && plan.rank <= 0)) return false;
        bool crossing = false;
        if (plan.coordinate_mask) {
            int64 span = ref_out->shape[inner_dim];
            if (!(plan.coordinate_mask & (1u << inner_dim))) {
                for (int d = inner_dim - 1; d >= 0 && !(plan.coordinate_mask & (1u << d)); --d)
                    span *= ref_out->shape[d];
            }
            if (span % w) {
#ifdef IS_ROCM
                return false;
#else
                // Prefer four row-local lanes to eight general gathers.
                if (!plan.any_strided || (w == 8 && span % 4 == 0)) return false;
                // IndexOp evaluates c_inner + lane, which cannot cross a row.
                static const OpId index_id = get_op_id("index");
                for (Op* member : fop->ops)
                    if (member->type_id() == index_id) return false;
                crossing = true;
#endif
            }
        }
        const auto aligned = [w](void* ptr, NvrtcDType dtype) {
            return !(reinterpret_cast<uintptr_t>(ptr) & (nvrtc_dtype_size(dtype) * w - 1u));
        };
        for (size_t k = 0; k < plan.outputs.size(); ++k)
            if (!aligned(out_ptrs[k], plan.outputs[k].dtype)) return false;

        uint32_t mask = crossing ? kCrossRow : 0;
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            const auto& input = plan.inputs[k];
            if (input.is_scalar) continue;
            bool direct = aligned(in_ptrs[k], input.dtype);
            if (input.is_strided) {
                if (!input.stride_mask) continue;
                if (!(input.stride_mask & (1u << inner_dim))) {
                    if (crossing) {
                        int64 span = 1;
                        for (int d = inner_dim; d >= 0 && !(input.stride_mask & (1u << d)); --d)
                            span *= ref_out->shape[d];
                        if (span % w) mask |= 1u << k;
                    }
                    continue;
                }
                const int64 step = input_stride(input, inner_dim);
#ifndef IS_ROCM
                if (!crossing && step >= 32 && inner_dim > 0 &&
                    (input.stride_mask & (1u << (inner_dim - 1))) &&
                    input_stride(input, inner_dim - 1) == 1 &&
                    ref_out->shape[inner_dim - 1] % 16 == 0)
                    mask |= kTransposeTile;
#endif
                direct &= !crossing && step == 1;
                for (int d = 0; direct && d < inner_dim; ++d)
                    if (input.stride_mask & (1u << d))
                        direct = input_stride(input, d) % w == 0;
            }
            if (!direct) mask |= 1u << k;
        }
#ifdef IS_ROCM
        if (mask) return false;
#endif
        gather_mask = mask;
        return true;
    };

    int vec_num = 0;
    if (plan.transform_op < 0 && width > 1) {
        if (!plan.any_strided && !plan.coordinate_mask) {
            if (num >= width) {
                bool out_aligned = true;
                for (size_t k = 0; k < plan.outputs.size(); ++k) {
                    if (reinterpret_cast<uintptr_t>(out_ptrs[k]) & (nvrtc_dtype_size(plan.outputs[k].dtype) * width - 1u)) {
                        out_aligned = false;
                        break;
                    }
                }
                if (out_aligned) {
                    uint32_t mask = 0;
                    for (size_t k = 0; k < plan.inputs.size(); ++k) {
                        const auto& input = plan.inputs[k];
                        if (input.is_scalar) continue;
                        if (reinterpret_cast<uintptr_t>(in_ptrs[k]) & (nvrtc_dtype_size(input.dtype) * width - 1u))
                            mask |= 1u << k;
                    }
#ifdef IS_ROCM
                    if (mask == 0u) {
                        gather_mask = 0u;
                        vec_num = num / width;
                    }
#else
                    gather_mask = mask;
                    vec_num = num / width;
#endif
                }
            }
        } else if (select_pack(width)) {
            vec_num = num / width;
        } else if (width == 8 && plan.any_strided && select_pack(4)) {
            vec_num = -(num / 4);
        }
    }

    // Read scalar ArrayOp payloads (up to 8 bytes each)
    alignas(8) char scalar_buf[32][8];
    for (size_t k = 0; k < plan.scalar_arrays.size(); ++k) {
        auto* aop = static_cast<ArrayOp*>(fop->ops[plan.scalar_arrays[k].fop_op_idx]);
        int ds = nvrtc_dtype_size(plan.scalar_arrays[k].dtype);
        std::memcpy(scalar_buf[k], aop->ptr<char>(), (size_t)ds);
    }

    // Stride metadata if any input is strided
    struct IndexDivisor {
        uint32_t value, reciprocal;
    };
    const auto index_divisor = [](uint32_t value) {
        return IndexDivisor{value, std::numeric_limits<uint32_t>::max() / value};
    };
    IndexDivisor shapes[8], aboves[8];
    int stride_vals[12 * 8];
    int stride_val_count = 0;

    const bool needs_coordinates = plan.transform_op < 0 && plan.coordinate_mask != 0 && !plan.fixed_coordinates;
    if (needs_coordinates) {
        uint32_t stride = 1;
        for (int d = plan.rank - 1; d >= 0; --d) {
            uint32_t size = ref_out->shape[d];
            if (plan.coordinate_mask & (1u << d)) {
                if (d > 0) shapes[d] = index_divisor(size);
                if (d < plan.rank - 1) aboves[d] = index_divisor(stride);
            }
            stride *= size;
        }
    }
    if (plan.transform_op < 0 && plan.any_strided) {
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            if (!plan.inputs[k].is_strided) continue;
            for (int d = 0; d < plan.rank; ++d) {
                if (plan.inputs[k].stride_mask & (1u << d)) {
                    stride_vals[stride_val_count++] = (int)input_stride(plan.inputs[k], d);
                }
            }
        }
    }

#ifdef IS_ROCM
    // Match the emitted AMDGPU kernarg ABI: natural alignment for primitive
    // arguments, and four-byte alignment for the two-uint IndexDivisor.
    // HIP copies this buffer at submission (including graph capture).
    alignas(8) char arg_buffer[2048];
    size_t arg_size = 0;
    const auto append = [&](const void* data, size_t size, size_t alignment) {
        size_t offset = (arg_size + alignment - 1) & ~(alignment - 1);
        // Initialize any ABI padding without clearing the entire stack buffer.
        if (offset != arg_size) std::memset(arg_buffer + arg_size, 0, offset - arg_size);
        std::memcpy(arg_buffer + offset, data, size);
        arg_size = offset + size;
    };
    append(&num, sizeof(num), alignof(int));
    if (plan.vec_width > 1) append(&vec_num, sizeof(vec_num), alignof(int));
    for (size_t k = 0; k < plan.inputs.size(); ++k) append(&in_ptrs[k], sizeof(void*), alignof(void*));
    for (size_t k = 0; k < plan.outputs.size(); ++k) append(&out_ptrs[k], sizeof(void*), alignof(void*));
    for (size_t k = 0; k < plan.scalar_arrays.size(); ++k) {
        size_t size = nvrtc_dtype_size(plan.scalar_arrays[k].dtype);
        append(scalar_buf[k], size, size);
    }
    if (needs_coordinates) {
        for (int d = 0; d < plan.rank; ++d) {
            if (!(plan.coordinate_mask & (1u << d))) continue;
            if (d > 0) append(&shapes[d], sizeof(IndexDivisor), alignof(IndexDivisor));
            if (d < plan.rank - 1) append(&aboves[d], sizeof(IndexDivisor), alignof(IndexDivisor));
        }
    }
    for (int si = 0; si < stride_val_count; ++si)
        append(&stride_vals[si], sizeof(int), alignof(int));
    ASSERT(arg_size <= sizeof(arg_buffer));
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, arg_buffer,
                     HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_size, HIP_LAUNCH_PARAM_END};
    int dev = current_device();
    auto func = kernel.get_or_load_for_current_context(dev);
#else
    // Assemble kernel parameter pointer array matching exact kernel parameter order
    void* params[256];
    int pi = 0;
    params[pi++] = &num;
    struct Domain { IndexDivisor shape[8], above[8]; };
    struct Strides { int s[8]; };
    Domain src, dst;
    Strides strides[24];
    int inner = 0, packed = 1, small = 0;
    if (plan.transform_op >= 0) {
        Op* transform = fop->ops[plan.transform_op];
        Var* source = transform->input(0);
        auto init_domain = [&](Domain& domain, Var* v) {
            domain = {};
            uint32_t above = 1;
            for (int d = (int)v->shape.size()-1; d >= 0; --d) {
                uint32_t size = v->shape[d];
                domain.shape[d] = size ? index_divisor(size) : IndexDivisor{};
                if (above) domain.above[d] = index_divisor(above);
                above *= size;
            }
        };
        init_domain(src, source);
        init_domain(dst, ref_out);
        params[pi++] = &src;
        params[pi++] = &dst;
        if (plan.reduction) {
            inner = source->num / num;
            params[pi++] = &inner;
            params[pi++] = &packed;
            // Enough independent rows hide load latency without a shared
            // reduction. Keep a full block for sparse or very wide rows.
            small = inner <= 512 || (inner <= 4096 && num >= 1024 && width == 8);
            params[pi++] = &small;
        } else {
            params[pi++] = &static_cast<ReindexOp*>(transform)->overflow_value;
        }
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            const auto& ib = plan.inputs[k];
            params[pi++] = &in_ptrs[k];
            Var* v = fop->vars[ib.fop_var_idx].var;
            if (ib.is_strided) {
                strides[k] = {};
                for (uint d = 0; d < v->shape.size(); ++d)
                    strides[k].s[d] = v->storage_stride(d);
                params[pi++] = &strides[k];
            }
            if (plan.reduction && ib.before_transform) {
                int last = v->shape.size()-1;
                if (reinterpret_cast<uintptr_t>(in_ptrs[k]) % (width*nvrtc_dtype_size(ib.dtype)) ||
                    ((ib.is_strided || inner != v->shape[last]) && v->shape[last] % width))
                    packed = 0;
                if (ib.is_strided) {
                    if (strides[k].s[last] != 1) packed = 0;
                    for (int d = 0; d < last; ++d)
                        if (strides[k].s[d] % width) packed = 0;
                }
            }
        }
        for (size_t k = 0; k < plan.outputs.size(); ++k) params[pi++] = &out_ptrs[k];
        for (size_t k = 0; k < plan.scalar_arrays.size(); ++k) params[pi++] = scalar_buf[k];
    } else {
        if (plan.vec_width > 1) {
            params[pi++] = &vec_num;
            params[pi++] = &gather_mask;
        }
        for (size_t k = 0; k < plan.inputs.size(); ++k) params[pi++] = &in_ptrs[k];
        for (size_t k = 0; k < plan.outputs.size(); ++k) params[pi++] = &out_ptrs[k];
        for (size_t k = 0; k < plan.scalar_arrays.size(); ++k) params[pi++] = scalar_buf[k];
        if (needs_coordinates) {
            for (int d = 0; d < plan.rank; ++d) {
                if (!(plan.coordinate_mask & (1u << d))) continue;
                if (d > 0) params[pi++] = &shapes[d];
                if (d < plan.rank - 1) params[pi++] = &aboves[d];
            }
        }
        for (int si = 0; si < stride_val_count; ++si) params[pi++] = &stride_vals[si];
    }
    ASSERT(pi <= 256);

    auto func = kernel.get_or_load_for_current_context();
    int dev = current_device();
#endif
    if (!func) return; // Capture refused as retryable; caller will re-run outside capture.
#ifdef IS_ROCM
    auto stream = reinterpret_cast<hipStream_t>(
        backend_stream({BackendId::Rocm, dev >= 0 ? dev : 0}, BackendStreamKind::Compute).handle);
#else
    CUstream stream = reinterpret_cast<CUstream>(
        backend_stream({BackendId::Cuda, dev >= 0 ? dev : 0}, BackendStreamKind::Compute).handle);
#endif

    int64_t work_items = (plan.vec_width > 1 && vec_num != 0)
        ? static_cast<int64_t>(vec_num > 0 ? vec_num : -vec_num)
        : static_cast<int64_t>(num);
#ifdef IS_ROCM
    // Avoid launching four wavefronts for a tiny scalar/vector tail.
    const unsigned int block = work_items <= 64 ? 64u : (work_items <= 128 ? 128u : 256u);
#else
    bool matrix = plan.transform_op >= 0 && !plan.reduction && plan.rank == 2;
    const unsigned int block = (small || plan.column_write_through) ? 256u :
        ((plan.reduction && inner <= 2048) || (matrix && !plan.tiled_reindex)) ? 128u : 256u;
    if (plan.column_write_through) work_items = int64_t(num) * 8;
    else if (plan.reduction)
        work_items = int64_t(num) * (small ? 32 : block);
    if (matrix && width > 1 && dst.shape[1].value % width == 0 &&
        !(reinterpret_cast<uintptr_t>(out_ptrs[0]) % (width*nvrtc_dtype_size(plan.outputs[0].dtype))))
        work_items = num / width;
#endif
    int64_t grid64 = (work_items + static_cast<int64_t>(block) - 1) / static_cast<int64_t>(block);
    if (grid64 < 1) grid64 = 1;
    if (grid64 > 65535) grid64 = 65535;
    unsigned int grid = static_cast<unsigned int>(grid64);

#ifdef IS_ROCM
    auto rc = hipModuleLaunchKernel(func, grid, 1, 1, block, 1, 1, 0, stream, nullptr, extra);
    if (rc != hipSuccess) LOGf << "HIPRTC kernel launch failed:" << hipGetErrorString(rc);
#else
    auto& api = nvrtc_api();
    unsigned gy = 1;
    if (plan.column_write_through && grid < 128 && inner >= 1024 &&
        plan.outputs[0].dtype == NvrtcDType::F32 && api.cuMemsetD32Async && num > 0) {
        const size_t out0_bytes = static_cast<size_t>(num) * sizeof(float);
        const Var* out0_var = fop->vars[plan.outputs[0].fop_var_idx].var;
        const int64 out0_span = out0_var ? out0_var->storage_span_bytes() : -1;
        const uintptr_t out0_begin = reinterpret_cast<uintptr_t>(out_ptrs[0]);
        const uintptr_t out0_end = out0_begin > UINTPTR_MAX - out0_bytes
            ? UINTPTR_MAX : out0_begin + out0_bytes;
        auto overlaps_out0 = [&](const Var* v, void* ptr) {
            if (!v) return true;
            if (!out0_bytes || v->num == 0) return false;
            const int64 span = v->storage_span_bytes();
            if (span < 0) return true;
            const size_t bytes = static_cast<size_t>(span);
            if (!bytes) return false;
            const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t end = begin > UINTPTR_MAX - bytes ? UINTPTR_MAX : begin + bytes;
            return out0_begin < end && begin < out0_end;
        };
        bool aliases = !out0_var || !out0_var->is_contiguous() ||
            out0_span < 0 || static_cast<size_t>(out0_span) != out0_bytes;
        for (size_t k = 0; k < plan.inputs.size() && !aliases; ++k)
            aliases |= overlaps_out0(fop->vars[plan.inputs[k].fop_var_idx].var, in_ptrs[k]);
        for (size_t k = 1; k < plan.outputs.size() && !aliases; ++k)
            aliases |= overlaps_out0(fop->vars[plan.outputs[k].fop_var_idx].var, out_ptrs[k]);
        if (!aliases) {
            gy = std::min(64u, std::max(1u,
                std::min(static_cast<unsigned>(inner / 128),
                         (256u + grid - 1u) / grid)));
            if (gy > 1) {
                CUresult zrc = api.cuMemsetD32Async(
                    reinterpret_cast<CUdeviceptr>(out_ptrs[0]), 0,
                    static_cast<size_t>(num), stream);
                if (zrc != CUDA_SUCCESS) gy = 1;
            }
        }
    }
    if (plan.tiled_reindex) {
        grid = (dst.shape[1].value+31)/32;
        gy = std::min(65535u, (dst.shape[0].value+31)/32);
    }
    CUresult rc = api.cuLaunchKernel(func, grid, gy, 1, block, 1, 1, 0, stream, params, nullptr);
    if (rc != CUDA_SUCCESS) {
        const char* err = "unknown";
        if (api.cuGetErrorString) api.cuGetErrorString(rc, &err);
        LOGf << "cuLaunchKernel failed for NVRTC fused kernel (code=" >> rc << "):" << err >> take_device_index_fault();
    }
#endif
    if (V_ON(10) && plan.transform_op >= 0)
        LOGvv << "NVRTC transform" << fop->ops[plan.transform_op]->name()
              << "reductions" << plan.reduction_count;
    if (V_ON(10) && vec_num) {
        bool alias = false;
        for (size_t k = 0; k < plan.inputs.size(); ++k)
            for (size_t j = 0; j < plan.outputs.size(); ++j)
                alias |= in_ptrs[k] == out_ptrs[j];
        LOGvv << "NVRTC pack" << (vec_num < 0 ? 4 : width)
              << "gather" << (gather_mask & kGatherInputs) << "alias" << int(alias)
              << "tiled" << int((gather_mask & kTransposeTile) != 0);
    }
    g_nvrtc_launch_count.fetch_add(1, std::memory_order_relaxed);
#else
    (void)op;
    LOGf << "nvrtc_fused_entry called without CUDA NVRTC support";
#endif
}

bool nvrtc_try_compile(FusedOp* fop, FusedOpContext& ctx, const std::string& jit_key) {
#if (defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)) || defined(IS_ROCM)
    NvrtcCompileSnapshot snap;
    if (!nvrtc_build_snapshot(fop, jit_key, snap)) return false;
    auto kernel = nvrtc_compile_snapshot(snap);
    if (!kernel) return false;
    ctx.nvrtc_kernel = std::move(kernel);
    ctx.entry = &nvrtc_fused_entry;
    return true;
#else
    (void)fop; (void)ctx; (void)jit_key;
    return false;
#endif
}

void nvrtc_preload_kernel(NvrtcFusedKernel& kernel) {
#if (defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)) || defined(IS_ROCM)
    kernel.preload_if_context_active();
#else
    (void)kernel;
#endif
}

bool nvrtc_try_compile_and_run(FusedOp* fop, JK& jk) {
#if (defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)) || defined(IS_ROCM)
    if (!use_nvrtc || profiler_enable || jit_search_kernel || graph_capture_recording) return false;
    if (!nvrtc_can_compile(fop)) return false;

    std::string jit_key = jk.to_string();
    auto ctx = std::make_shared<FusedOpContext>();
    {
        // Charge in-process NVRTC first-run compilation to compile_ns rather
        // than operator_launch in jt.profile / torch.profiler.
        StepTraceCompileScope trace_compile;
        if (!nvrtc_try_compile(fop, *ctx, jit_key)) return false;
        if (ctx->nvrtc_kernel) ctx->nvrtc_kernel->preload_if_context_active();
    }

    fop->context_owner = ctx;
    fop->context = ctx.get();
    jit_fused_ops.set(jit_key, ctx);
    publish_jit_key_mapping(jit_key, jit_key);
    Profiler::record_and_run(ctx->entry, fop, jit_key.c_str());
    return true;
#else
    (void)fop; (void)jk;
    return false;
#endif
}

bool nvrtc_choices_allowed(const string& choices) {
    return parse_rtc_choices_allowed(choices, /*allow_compile_shapes=*/false);
}

std::vector<int64> nvrtc_stats() {
    return {
        nvrtc_is_available() ? 1 : 0,
        g_nvrtc_compile_count.load(std::memory_order_relaxed),
        g_nvrtc_disk_hit_count.load(std::memory_order_relaxed),
        g_nvrtc_launch_count.load(std::memory_order_relaxed),
        g_nvrtc_fallback_count.load(std::memory_order_relaxed),
    };
}

std::vector<int64> nvrtc_binary_cache_stats() {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    auto& bin_cache = nvrtc_binary_cache();
    return {
        bin_cache.unique_binaries.load(std::memory_order_relaxed),
        bin_cache.source_bytes.load(std::memory_order_relaxed),
        bin_cache.image_bytes.load(std::memory_order_relaxed),
        bin_cache.singleflight_owners.load(std::memory_order_relaxed),
        bin_cache.singleflight_waiters.load(std::memory_order_relaxed),
    };
#else
    return {0, 0, 0, 0, 0};
#endif
}

bool py_nvrtc_compile_snapshot_for_test(
        const string& cuda_source, const string& math_policy,
        const string& jit_key, int test_hold_ms) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    NvrtcCompileSnapshot snap;
    snap.jit_key = jit_key;
    snap.cuda_source = cuda_source;
    snap.math_policy = math_policy;
    snap.sm_arch = detect_sm_arch();
    snap.test_compile_delay_ms = test_hold_ms > 0 ? test_hold_ms : 0;
    return nvrtc_compile_snapshot(snap) != nullptr;
#else
    (void)cuda_source; (void)math_policy; (void)jit_key; (void)test_hold_ms;
    return false;
#endif
}

std::vector<int64> nvrtc_code_stats() {
    return {
        g_nvrtc_code_compile_count.load(std::memory_order_relaxed),
        g_nvrtc_code_disk_hit_count.load(std::memory_order_relaxed),
        g_nvrtc_code_launch_count.load(std::memory_order_relaxed),
        g_nvrtc_code_fallback_count.load(std::memory_order_relaxed),
    };
}

// ===========================================================================
// Generalized Raw-Source NVRTC Compiler & Transparent CodeOp Auto-NVRTC
// ===========================================================================

struct NvrtcRawKernel {
    std::string kernel_name;
    std::string raw_source;
    std::vector<std::string> raw_options;
    bool raw_include_prelude = true;
    std::vector<char> image;
    bool is_cubin = true;
    int sm_arch = 0;

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    struct DeviceFunc {
        CUmodule mod = nullptr;
        CUfunction func = nullptr;
    };
    std::mutex mu;
    std::unordered_map<CUcontext, DeviceFunc> loaded;
    std::atomic<CUcontext> fast_ctx{nullptr};
    CUfunction fast_fn = nullptr;

    CUfunction get_or_load_for_current_context(CUcontext* out_ctx = nullptr, bool allow_load = true) {
        auto& api = nvrtc_api();
        CUcontext ctx = nullptr;
        if (api.cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) {
            if (!allow_load) return nullptr;
            int dev = current_device();
            if (dev < 0) dev = 0;
            (void)backend_stream({BackendId::Cuda, dev}, BackendStreamKind::Compute);
            if (api.cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) {
                LOGf << "NVRTC raw kernel launch failed: no active CUDA context";
            }
        }
        if (out_ctx) *out_ctx = ctx;
        if (fast_ctx.load(std::memory_order_acquire) == ctx) {
            return fast_fn;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            auto it = loaded.find(ctx);
            if (it != loaded.end()) return it->second.func;
        }
        if (!allow_load) return nullptr;
        if (PREDICT_BRANCH_NOT_TAKEN(graph_capture_recording)) {
            graph_capture_refuse("NVRTC raw kernel module load during graph capture", true);
            return nullptr;
        }
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        CUresult rc = CUDA_SUCCESS;
        CUresult rc_fn = CUDA_SUCCESS;
        {
            GILReleaseScope gil_release;
            rc = api.cuModuleLoadDataEx(&mod, image.data(), 0, nullptr, nullptr);
            if (rc == CUDA_SUCCESS && mod) {
                rc_fn = api.cuModuleGetFunction(&fn, mod, kernel_name.c_str());
            }
        }
        if (rc != CUDA_SUCCESS || !mod) {
            const char* err = "unknown";
            if (api.cuGetErrorString) api.cuGetErrorString(rc, &err);
            LOGf << "cuModuleLoadDataEx failed for NVRTC kernel" << kernel_name
                 << "(code=" >> rc << "):" << err >> take_device_index_fault();
        }
        if (rc_fn != CUDA_SUCCESS || !fn) {
            const char* err = "unknown";
            if (api.cuGetErrorString) api.cuGetErrorString(rc_fn, &err);
            LOGf << "cuModuleGetFunction failed for NVRTC kernel" << kernel_name
                 << "(code=" >> rc_fn << "):" << err >> take_device_index_fault();
        }
        CUfunction out_fn = nullptr;
        bool unload_dup = false;
        {
            std::lock_guard<std::mutex> lock(mu);
            auto& slot = loaded[ctx];
            if (!slot.func) {
                slot.mod = mod;
                slot.func = fn;
            } else {
                unload_dup = true;
            }
            out_fn = slot.func;
            if (!fast_ctx.load(std::memory_order_relaxed) && out_fn) {
                fast_fn = out_fn;
                fast_ctx.store(ctx, std::memory_order_release);
            }
        }
        if (unload_dup && mod && api.cuModuleUnload) {
            api.cuModuleUnload(mod);
        }
        return out_fn;
    }

    void preload_if_context_active() {
        if (graph_capture_recording) return;
        auto& api = nvrtc_api();
        if (!api.available) return;
        CUcontext ctx = nullptr;
        if (api.cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) return;
        get_or_load_for_current_context(nullptr, true);
    }
#endif
};

namespace {

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)

static const char* kNvrtcRawPrelude = R"CUDA(
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef size_t uintptr_t;

typedef float float32;
typedef double float64;
typedef int8_t int8;
typedef uint8_t uint8;
typedef int16_t int16;
typedef uint16_t uint16;
typedef int32_t int32;
typedef uint32_t uint32;
typedef int64_t int64;
typedef uint64_t uint64;
#ifdef JT_NVRTC_INDEX_I32
typedef int index_t;
#else
typedef long long index_t;
#endif
typedef bool bool_;

__device__ __forceinline__ float _jt_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short _jt_f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float _jt_bf16_to_f32(unsigned short b) {
    unsigned int u = ((unsigned int)b) << 16;
    return __uint_as_float(u);
}
__device__ __forceinline__ unsigned short _jt_f32_to_bf16(float f) {
#if __CUDA_ARCH__ >= 800
    unsigned short b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(f));
    return b;
#else
    unsigned int bits = __float_as_uint(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    unsigned int lsb = (bits >> 16) & 1u;
    return (unsigned short)((bits + 0x7fffu + lsb) >> 16);
#endif
}

struct float16 {
    unsigned short x;
    float16() = default;
    __device__ __forceinline__ float16(float v) : x(_jt_f32_to_f16(v)) {}
    __device__ __forceinline__ float16(double v) : x(_jt_f32_to_f16((float)v)) {}
    __device__ __forceinline__ float16(int v) : x(_jt_f32_to_f16((float)v)) {}
    __device__ __forceinline__ float16(long long v) : x(_jt_f32_to_f16((float)v)) {}
    __device__ __forceinline__ operator float() const { return _jt_f16_to_f32(x); }
    __device__ __forceinline__ float16& operator+=(float16 rhs) { x = _jt_f32_to_f16(_jt_f16_to_f32(x) + _jt_f16_to_f32(rhs.x)); return *this; }
    __device__ __forceinline__ float16& operator-=(float16 rhs) { x = _jt_f32_to_f16(_jt_f16_to_f32(x) - _jt_f16_to_f32(rhs.x)); return *this; }
    __device__ __forceinline__ float16& operator*=(float16 rhs) { x = _jt_f32_to_f16(_jt_f16_to_f32(x) * _jt_f16_to_f32(rhs.x)); return *this; }
    __device__ __forceinline__ float16& operator/=(float16 rhs) { x = _jt_f32_to_f16(_jt_f16_to_f32(x) / _jt_f16_to_f32(rhs.x)); return *this; }
    __device__ __forceinline__ float16& operator+=(float rhs) { x = _jt_f32_to_f16(_jt_f16_to_f32(x) + rhs); return *this; }
    __device__ __forceinline__ float16& operator-=(float rhs) { x = _jt_f32_to_f16(_jt_f16_to_f32(x) - rhs); return *this; }
    __device__ __forceinline__ float16& operator*=(float rhs) { x = _jt_f32_to_f16(_jt_f16_to_f32(x) * rhs); return *this; }
    __device__ __forceinline__ float16& operator/=(float rhs) { x = _jt_f32_to_f16(_jt_f16_to_f32(x) / rhs); return *this; }
};
__device__ __forceinline__ float16 operator+(float16 a, float16 b) { return float16((float)a + (float)b); }
__device__ __forceinline__ float16 operator-(float16 a, float16 b) { return float16((float)a - (float)b); }
__device__ __forceinline__ float16 operator*(float16 a, float16 b) { return float16((float)a * (float)b); }
__device__ __forceinline__ float16 operator/(float16 a, float16 b) { return float16((float)a / (float)b); }
__device__ __forceinline__ float16 operator-(float16 a) { return float16(-(float)a); }
__device__ __forceinline__ float16 operator+(float16 a) { return a; }

struct bfloat16 {
    unsigned short x;
    bfloat16() = default;
    __device__ __forceinline__ bfloat16(float v) : x(_jt_f32_to_bf16(v)) {}
    __device__ __forceinline__ bfloat16(double v) : x(_jt_f32_to_bf16((float)v)) {}
    __device__ __forceinline__ bfloat16(int v) : x(_jt_f32_to_bf16((float)v)) {}
    __device__ __forceinline__ bfloat16(long long v) : x(_jt_f32_to_bf16((float)v)) {}
    __device__ __forceinline__ operator float() const { return _jt_bf16_to_f32(x); }
    __device__ __forceinline__ bfloat16& operator+=(bfloat16 rhs) { x = _jt_f32_to_bf16(_jt_bf16_to_f32(x) + _jt_bf16_to_f32(rhs.x)); return *this; }
    __device__ __forceinline__ bfloat16& operator-=(bfloat16 rhs) { x = _jt_f32_to_bf16(_jt_bf16_to_f32(x) - _jt_bf16_to_f32(rhs.x)); return *this; }
    __device__ __forceinline__ bfloat16& operator*=(bfloat16 rhs) { x = _jt_f32_to_bf16(_jt_bf16_to_f32(x) * _jt_bf16_to_f32(rhs.x)); return *this; }
    __device__ __forceinline__ bfloat16& operator/=(bfloat16 rhs) { x = _jt_f32_to_bf16(_jt_bf16_to_f32(x) / _jt_bf16_to_f32(rhs.x)); return *this; }
    __device__ __forceinline__ bfloat16& operator+=(float rhs) { x = _jt_f32_to_bf16(_jt_bf16_to_f32(x) + rhs); return *this; }
    __device__ __forceinline__ bfloat16& operator-=(float rhs) { x = _jt_f32_to_bf16(_jt_bf16_to_f32(x) - rhs); return *this; }
    __device__ __forceinline__ bfloat16& operator*=(float rhs) { x = _jt_f32_to_bf16(_jt_bf16_to_f32(x) * rhs); return *this; }
    __device__ __forceinline__ bfloat16& operator/=(float rhs) { x = _jt_f32_to_bf16(_jt_bf16_to_f32(x) / rhs); return *this; }
};
__device__ __forceinline__ bfloat16 operator+(bfloat16 a, bfloat16 b) { return bfloat16((float)a + (float)b); }
__device__ __forceinline__ bfloat16 operator-(bfloat16 a, bfloat16 b) { return bfloat16((float)a - (float)b); }
__device__ __forceinline__ bfloat16 operator*(bfloat16 a, bfloat16 b) { return bfloat16((float)a * (float)b); }
__device__ __forceinline__ bfloat16 operator/(bfloat16 a, bfloat16 b) { return bfloat16((float)a / (float)b); }
__device__ __forceinline__ bfloat16 operator-(bfloat16 a) { return bfloat16(-(float)a); }
__device__ __forceinline__ bfloat16 operator+(bfloat16 a) { return a; }

#define _JT_DEF_HALF_CMP(T, OP) \
    __device__ __forceinline__ bool operator OP(T a, T b) { return (float)a OP (float)b; } \
    __device__ __forceinline__ bool operator OP(T a, float b) { return (float)a OP b; } \
    __device__ __forceinline__ bool operator OP(float a, T b) { return a OP (float)b; } \
    __device__ __forceinline__ bool operator OP(T a, double b) { return (double)(float)a OP b; } \
    __device__ __forceinline__ bool operator OP(double a, T b) { return a OP (double)(float)b; } \
    __device__ __forceinline__ bool operator OP(T a, int b) { return (float)a OP (float)b; } \
    __device__ __forceinline__ bool operator OP(int a, T b) { return (float)a OP (float)b; } \
    __device__ __forceinline__ bool operator OP(T a, long long b) { return (float)a OP (float)b; } \
    __device__ __forceinline__ bool operator OP(long long a, T b) { return (float)a OP (float)b; }

_JT_DEF_HALF_CMP(float16, ==)
_JT_DEF_HALF_CMP(float16, !=)
_JT_DEF_HALF_CMP(float16, <)
_JT_DEF_HALF_CMP(float16, <=)
_JT_DEF_HALF_CMP(float16, >)
_JT_DEF_HALF_CMP(float16, >=)
_JT_DEF_HALF_CMP(bfloat16, ==)
_JT_DEF_HALF_CMP(bfloat16, !=)
_JT_DEF_HALF_CMP(bfloat16, <)
_JT_DEF_HALF_CMP(bfloat16, <=)
_JT_DEF_HALF_CMP(bfloat16, >)
_JT_DEF_HALF_CMP(bfloat16, >=)
#undef _JT_DEF_HALF_CMP

namespace jittor {

namespace _nvrtc_detail {
template <bool B, typename U = void> struct enable_if {};
template <typename U> struct enable_if<true, U> { typedef U type; };
template <typename U> struct is_int { static const bool value = false; };
template <> struct is_int<signed char> { static const bool value = true; };
template <> struct is_int<unsigned char> { static const bool value = true; };
template <> struct is_int<short> { static const bool value = true; };
template <> struct is_int<unsigned short> { static const bool value = true; };
template <> struct is_int<int> { static const bool value = true; };
template <> struct is_int<unsigned int> { static const bool value = true; };
template <> struct is_int<long> { static const bool value = true; };
template <> struct is_int<unsigned long> { static const bool value = true; };
template <> struct is_int<long long> { static const bool value = true; };
template <> struct is_int<unsigned long long> { static const bool value = true; };
template <typename... Ts> struct all_int { static const bool value = true; };
template <typename Head, typename... Tail>
struct all_int<Head, Tail...> {
    static const bool value = is_int<Head>::value && all_int<Tail...>::value;
};
} // namespace _nvrtc_detail

__device__ __forceinline__ void jt_check_bounds(
    int64_t idx, int64_t bound, int dim = 0, const char* name = "tensor"
) {
#ifdef JT_CODE_DEBUG
    if (idx < 0 || idx >= bound) {
        printf("JT_CODE_DEBUG out-of-bounds: %s dim=%d idx=%lld bound=%lld "
               "(block=%u,%u,%u thread=%u,%u,%u)\n",
               name ? name : "tensor", dim, (long long)idx, (long long)bound,
               blockIdx.x, blockIdx.y, blockIdx.z,
               threadIdx.x, threadIdx.y, threadIdx.z);
        __trap();
    }
#else
    (void)idx; (void)bound; (void)dim; (void)name;
#endif
}

template <typename T, int D>
struct TensorView {
    static_assert(D >= 0 && D <= 6, "TensorView supports rank D = 0..6");
    static constexpr int ndim = D;
    T* ptr_;
    index_t shape_[D];
    index_t stride_[D];

    __device__ __forceinline__ TensorView() : ptr_(nullptr) {
        #pragma unroll
        for (int d = 0; d < D; ++d) { shape_[d] = 0; stride_[d] = 0; }
    }

    template <typename... S,
              typename _nvrtc_detail::enable_if<
                  (sizeof...(S) == D && _nvrtc_detail::all_int<S...>::value), int>::type = 0>
    __device__ __forceinline__ TensorView(T* p, S... dims) : ptr_(p) {
        const index_t s[D] = { static_cast<index_t>(dims)... };
        index_t st = 1;
        #pragma unroll
        for (int d = D - 1; d >= 0; --d) {
            shape_[d] = s[d];
            stride_[d] = st;
            st *= s[d];
        }
    }

    __device__ __forceinline__ TensorView(T* p, const index_t* shape) : ptr_(p) {
        index_t st = 1;
        #pragma unroll
        for (int d = D - 1; d >= 0; --d) {
            shape_[d] = shape[d];
            stride_[d] = st;
            st *= shape[d];
        }
    }

    __device__ __forceinline__ TensorView(T* p, const index_t* shape, const index_t* stride) : ptr_(p) {
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            shape_[d] = shape[d];
            stride_[d] = stride[d];
        }
    }

    __device__ __forceinline__ T* data() const { return ptr_; }

    __device__ __forceinline__ index_t size(int d) const {
        jt_check_bounds(d, D, d, "TensorView::size");
        return shape_[d];
    }

    __device__ __forceinline__ index_t stride(int d) const {
        jt_check_bounds(d, D, d, "TensorView::stride");
        return stride_[d];
    }

    __device__ __forceinline__ index_t numel() const {
        index_t n = 1;
        #pragma unroll
        for (int d = 0; d < D; ++d) n *= shape_[d];
        return n;
    }

    template <typename... Idx>
    __device__ __forceinline__ T& at(Idx... idxs) const {
        static_assert(sizeof...(Idx) == D, "TensorView index count must match rank D");
        const index_t idx[D] = { static_cast<index_t>(idxs)... };
        index_t off = 0;
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            jt_check_bounds(idx[d], shape_[d], d, "TensorView");
            off += idx[d] * stride_[d];
        }
        return ptr_[off];
    }

    template <typename... Idx>
    __device__ __forceinline__ T& operator()(Idx... idxs) const {
        return at(idxs...);
    }

    __device__ __forceinline__ TensorView<T, D - 1> operator[](index_t i0) const {
        jt_check_bounds(i0, shape_[0], 0, "TensorView");
        return TensorView<T, D - 1>(ptr_ + i0 * stride_[0], shape_ + 1, stride_ + 1);
    }
};

template <typename T>
struct TensorView<T, 1> {
    static constexpr int ndim = 1;
    T* ptr_;
    index_t shape_[1];
    index_t stride_[1];

    __device__ __forceinline__ TensorView() : ptr_(nullptr) {
        shape_[0] = 0;
        stride_[0] = 0;
    }

    template <typename S0,
              typename _nvrtc_detail::enable_if<_nvrtc_detail::is_int<S0>::value, int>::type = 0>
    __device__ __forceinline__ TensorView(T* p, S0 s0) : ptr_(p) {
        shape_[0] = static_cast<index_t>(s0);
        stride_[0] = 1;
    }

    __device__ __forceinline__ TensorView(T* p, const index_t* shape) : ptr_(p) {
        shape_[0] = shape[0];
        stride_[0] = 1;
    }

    __device__ __forceinline__ TensorView(T* p, const index_t* shape, const index_t* stride) : ptr_(p) {
        shape_[0] = shape[0];
        stride_[0] = stride[0];
    }

    __device__ __forceinline__ T* data() const { return ptr_; }

    __device__ __forceinline__ index_t size(int d) const {
        jt_check_bounds(d, 1, d, "TensorView::size");
        return shape_[0];
    }

    __device__ __forceinline__ index_t stride(int d) const {
        jt_check_bounds(d, 1, d, "TensorView::stride");
        return stride_[0];
    }

    __device__ __forceinline__ index_t numel() const { return shape_[0]; }

    __device__ __forceinline__ T& at(index_t i0) const {
        jt_check_bounds(i0, shape_[0], 0, "TensorView");
        return ptr_[i0 * stride_[0]];
    }

    __device__ __forceinline__ T& operator()(index_t i0) const { return at(i0); }
    __device__ __forceinline__ T& operator[](index_t i0) const { return at(i0); }
};

template <typename T>
struct TensorView<T, 0> {
    static constexpr int ndim = 0;
    T* ptr_;

    __device__ __forceinline__ TensorView() : ptr_(nullptr) {}
    __device__ __forceinline__ TensorView(T* p) : ptr_(p) {}

    __device__ __forceinline__ T* data() const { return ptr_; }

    __device__ __forceinline__ index_t size(int d) const {
        jt_check_bounds(d, 0, d, "TensorView::size");
        return 1;
    }

    __device__ __forceinline__ index_t stride(int d) const {
        jt_check_bounds(d, 0, d, "TensorView::stride");
        return 0;
    }

    __device__ __forceinline__ index_t numel() const { return 1; }
    __device__ __forceinline__ T& at() const { return *ptr_; }
    __device__ __forceinline__ T& operator()() const { return *ptr_; }
    __device__ __forceinline__ T& operator[](index_t i0) const {
        jt_check_bounds(i0, 1, 0, "TensorView");
        return ptr_[i0];
    }
};

} // namespace jittor

using jittor::jt_check_bounds;
using jittor::TensorView;
)CUDA";

std::mutex g_raw_kernel_mu;
std::unordered_map<std::string, std::shared_ptr<NvrtcRawKernel>> g_raw_kernel_mem_cache;
std::unordered_map<int64, std::shared_ptr<NvrtcRawKernel>> g_py_raw_kernels;
std::unordered_map<const NvrtcRawKernel*, int64> g_py_raw_kernel_ids;
std::unordered_map<int, CUcontext> g_retained_primary_ctxs;
int64 g_next_raw_kernel_id = 1;

static CUcontext get_or_retain_primary_ctx(int device_id) {
    auto& api = nvrtc_api();
    if (!api.available || !api.cuDeviceGet || !api.cuDevicePrimaryCtxRetain || device_id < 0)
        return nullptr;
    {
        std::lock_guard<std::mutex> lock(g_raw_kernel_mu);
        auto it = g_retained_primary_ctxs.find(device_id);
        if (it != g_retained_primary_ctxs.end()) return it->second;
    }
    CUdevice cu_dev = 0;
    if (api.cuDeviceGet(&cu_dev, device_id) != CUDA_SUCCESS) return nullptr;
    CUcontext ctx = nullptr;
    if (api.cuDevicePrimaryCtxRetain(&ctx, cu_dev) != CUDA_SUCCESS || !ctx) return nullptr;
    std::lock_guard<std::mutex> lock(g_raw_kernel_mu);
    auto& slot = g_retained_primary_ctxs[device_id];
    if (!slot) slot = ctx;
    return slot;
}

static std::string trim_nvrtc_log(const std::string& raw) {
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) {
        if (c != '\0') s += c;
    }
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    s = s.substr(start, end - start);
    constexpr size_t kMaxLog = 512;
    if (s.size() > kMaxLog) {
        s.resize(kMaxLog);
        s += "...";
    }
    return s.empty() ? "unknown error" : s;
}

static void record_nvrtc_code_fallback(const std::string& reason) {
    {
        std::lock_guard<std::mutex> lock(g_nvrtc_code_last_fallback_mu);
        g_nvrtc_code_last_fallback = reason;
    }
    LOGv << "CodeOp auto-NVRTC skipped (" << reason << "), falling back to nvcc";
}

#endif // IS_CUDA && !IS_COREX && !_WIN32

// Safe arithmetic expression AST for CodeOp launch grid/block/shared_mem config.
struct LaunchExpr {
    enum Kind {
        kConst, kInShape, kOutShape, kInNum, kOutNum, kDataKey, kScalarArg,
        kNeg, kAdd, kSub, kMul, kDiv, kMod, kMin, kMax, kBitAnd, kShl, kShr,
    };
    Kind kind = kConst;
    int64_t val = 0;
    int idx0 = 0;
    int idx1 = 0;
    std::string key;
    int lhs = -1;
    int rhs = -1;
};

struct LaunchExprPool {
    std::vector<LaunchExpr> nodes;

    int add(LaunchExpr e) {
        nodes.push_back(std::move(e));
        return static_cast<int>(nodes.size()) - 1;
    }

    int64_t eval(int node_idx, const CodeOp* cop) const {
        const auto& n = nodes[node_idx];
        switch (n.kind) {
            case LaunchExpr::kConst: return n.val;
            case LaunchExpr::kInShape: return static_cast<int64_t>(cop->_inputs[n.idx0]->shape[n.idx1]);
            case LaunchExpr::kOutShape: return static_cast<int64_t>(cop->_outputs[n.idx0]->shape[n.idx1]);
            case LaunchExpr::kInNum: return static_cast<int64_t>(cop->_inputs[n.idx0]->num);
            case LaunchExpr::kOutNum: return static_cast<int64_t>(cop->_outputs[n.idx0]->num);
            case LaunchExpr::kDataKey: {
                const auto& d = cop->effective_data();
                auto it = d.find(n.key);
                return it == d.end() ? 0 : static_cast<int64_t>(it->second);
            }
            case LaunchExpr::kScalarArg:
                return (n.idx0 >= 0 && static_cast<size_t>(n.idx0) < cop->scalar_args.size())
                    ? static_cast<int64_t>(cop->scalar_args[n.idx0]) : 0;
            case LaunchExpr::kNeg: return -eval(n.lhs, cop);
            case LaunchExpr::kAdd: return eval(n.lhs, cop) + eval(n.rhs, cop);
            case LaunchExpr::kSub: return eval(n.lhs, cop) - eval(n.rhs, cop);
            case LaunchExpr::kMul: return eval(n.lhs, cop) * eval(n.rhs, cop);
            case LaunchExpr::kDiv: {
                int64_t d = eval(n.rhs, cop);
                return d == 0 ? 0 : eval(n.lhs, cop) / d;
            }
            case LaunchExpr::kMod: {
                int64_t d = eval(n.rhs, cop);
                return d == 0 ? 0 : eval(n.lhs, cop) % d;
            }
            case LaunchExpr::kMin: return std::min(eval(n.lhs, cop), eval(n.rhs, cop));
            case LaunchExpr::kMax: return std::max(eval(n.lhs, cop), eval(n.rhs, cop));
            case LaunchExpr::kBitAnd: return eval(n.lhs, cop) & eval(n.rhs, cop);
            case LaunchExpr::kShl: return eval(n.lhs, cop) << eval(n.rhs, cop);
            case LaunchExpr::kShr: return eval(n.lhs, cop) >> eval(n.rhs, cop);
        }
        return 0;
    }
};

enum class NvrtcCodeScalarType : uint8_t {
    kFloat32 = 0,
    kFloat64 = 1,
    kInt32 = 2,
    kInt64 = 3,
    kUInt32 = 4,
    kUInt64 = 5,
    kIndex = 6,
};

struct NvrtcCodeExtraArg {
    enum Kind : uint8_t {
        kInputPtr = 0,
        kOutputPtr = 1,
        kScalarArg = 2,
        kLaunchExpr = 3,
        kDataFloat = 4,
    };
    Kind kind = kScalarArg;
    NvrtcCodeScalarType scalar_type = NvrtcCodeScalarType::kFloat32;
    int idx = 0;
    std::string key;
};

struct HostScalarBinding {
    int scalar_idx = -1;
};

struct HostLocalInt {
    int expr_idx = -1;
    NvrtcCodeScalarType abi_type = NvrtcCodeScalarType::kInt64;
    bool abi_type_known = true;
};

struct LaunchDim3Plan {
    int x = -1;
    int y = -1;
    int z = -1;
};

struct LaunchExprParser {
    const std::string& s;
    size_t pos = 0;
    LaunchExprPool& pool;
    int n_in = 0;
    int n_out = 0;
    std::vector<int> in_dims;
    std::vector<int> out_dims;
    const std::unordered_map<std::string, HostLocalInt>* local_ints = nullptr;
    const std::unordered_map<std::string, HostScalarBinding>* scalar_bindings = nullptr;
    bool* saw_uncast_double = nullptr;
    bool allow_scalar_ident = false;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }
    bool consume(const char* lit) {
        skip_ws();
        size_t len = std::strlen(lit);
        if (pos + len <= s.size() && s.compare(pos, len, lit) == 0) {
            pos += len;
            return true;
        }
        return false;
    }
    bool consume_char(char c) {
        skip_ws();
        if (pos < s.size() && s[pos] == c) { ++pos; return true; }
        return false;
    }
    bool peek_ident(std::string& out) {
        skip_ws();
        if (pos >= s.size() || !(std::isalpha(static_cast<unsigned char>(s[pos])) || s[pos] == '_'))
            return false;
        size_t start = pos;
        while (pos < s.size() && (std::isalnum(static_cast<unsigned char>(s[pos])) || s[pos] == '_'))
            ++pos;
        out = s.substr(start, pos - start);
        return true;
    }

    static bool is_int_cast_token(const std::string& tok) {
        return tok == "int" || tok == "int32_t" || tok == "int32"
            || tok == "signed" || tok == "unsigned" || tok == "long"
            || tok == "int64_t" || tok == "int64" || tok == "uint32_t"
            || tok == "uint64_t" || tok == "uint64" || tok == "size_t"
            || tok == "index_t" || tok == "uint";
    }

    bool consume_int_type_spec() {
        size_t save = pos;
        std::string tok;
        if (!peek_ident(tok) || !is_int_cast_token(tok)) {
            pos = save;
            return false;
        }
        while (true) {
            size_t before = pos;
            std::string tok2;
            if (peek_ident(tok2) && (tok2 == "int" || tok2 == "long")) continue;
            pos = before;
            break;
        }
        return true;
    }

    int parse_expr() { return parse_bitand(); }

    int parse_bitand() {
        int left = parse_shift();
        if (left < 0) return -1;
        while (true) {
            skip_ws();
            if (pos < s.size() && s[pos] == '&' && (pos + 1 >= s.size() || s[pos + 1] != '&')) {
                ++pos;
                int right = parse_shift();
                if (right < 0) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kBitAnd; e.lhs = left; e.rhs = right;
                left = pool.add(std::move(e));
            } else break;
        }
        return left;
    }

    int parse_shift() {
        int left = parse_add();
        if (left < 0) return -1;
        while (true) {
            if (consume("<<")) {
                int right = parse_add();
                if (right < 0) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kShl; e.lhs = left; e.rhs = right;
                left = pool.add(std::move(e));
            } else if (consume(">>")) {
                int right = parse_add();
                if (right < 0) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kShr; e.lhs = left; e.rhs = right;
                left = pool.add(std::move(e));
            } else break;
        }
        return left;
    }

    int parse_add() {
        int left = parse_mul();
        if (left < 0) return -1;
        while (true) {
            if (consume_char('+')) {
                int right = parse_mul();
                if (right < 0) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kAdd; e.lhs = left; e.rhs = right;
                left = pool.add(std::move(e));
            } else if (consume_char('-')) {
                int right = parse_mul();
                if (right < 0) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kSub; e.lhs = left; e.rhs = right;
                left = pool.add(std::move(e));
            } else break;
        }
        return left;
    }

    int parse_mul() {
        int left = parse_unary();
        if (left < 0) return -1;
        while (true) {
            if (consume_char('*')) {
                int right = parse_unary();
                if (right < 0) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kMul; e.lhs = left; e.rhs = right;
                left = pool.add(std::move(e));
            } else if (consume_char('/')) {
                int right = parse_unary();
                if (right < 0) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kDiv; e.lhs = left; e.rhs = right;
                left = pool.add(std::move(e));
            } else if (consume_char('%')) {
                int right = parse_unary();
                if (right < 0) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kMod; e.lhs = left; e.rhs = right;
                left = pool.add(std::move(e));
            } else break;
        }
        return left;
    }

    bool try_skip_c_cast() {
        skip_ws();
        size_t save = pos;
        if (!consume_char('(')) return false;
        if (!consume_int_type_spec()) { pos = save; return false; }
        if (!consume_char(')')) { pos = save; return false; }
        return true;
    }

    int parse_cast_operand() {
        // Explicit integer cast permits casting a bound double scalar_args identifier
        // directly (e.g. (int)alpha or (int)(alpha)), without allowing uncast double arithmetic.
        skip_ws();
        size_t save = pos;
        bool wrapped = consume_char('(');
        std::string id;
        if (scalar_bindings && peek_ident(id)) {
            auto it = scalar_bindings->find(id);
            if (it != scalar_bindings->end()) {
                if (!wrapped || consume_char(')')) {
                    LaunchExpr e;
                    e.kind = LaunchExpr::kScalarArg;
                    e.idx0 = it->second.scalar_idx;
                    return pool.add(std::move(e));
                }
            }
        }
        pos = save;
        bool prev_double = saw_uncast_double ? *saw_uncast_double : false;
        int inner = parse_unary();
        if (saw_uncast_double) *saw_uncast_double = prev_double;
        return inner;
    }

    int parse_unary() {
        skip_ws();
        if (consume_char('-')) {
            int sub = parse_unary();
            if (sub < 0) return -1;
            LaunchExpr e; e.kind = LaunchExpr::kNeg; e.lhs = sub;
            return pool.add(std::move(e));
        }
        if (consume_char('+')) return parse_unary();
        if (try_skip_c_cast()) return parse_cast_operand();
        return parse_primary();
    }

    int parse_primary() {
        skip_ws();
        if (consume_char('(')) {
            int inner = parse_expr();
            if (inner < 0 || !consume_char(')')) return -1;
            return inner;
        }
        if (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            int64_t val = 0;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
                val = val * 10 + (s[pos++] - '0');
            }
            // Reject floating-point literals (e.g. 1.5, 1e3) in integer launch expressions.
            if (pos < s.size() && (s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E')) return -1;
            while (pos < s.size() && (s[pos] == 'u' || s[pos] == 'U' || s[pos] == 'l' || s[pos] == 'L'))
                ++pos;
            LaunchExpr e; e.kind = LaunchExpr::kConst; e.val = val;
            return pool.add(std::move(e));
        }
        std::string id;
        if (!peek_ident(id)) return -1;
        // Handle static_cast<int_type>(expr)
        if (id == "static_cast") {
            if (!consume_char('<') || !consume_int_type_spec() || !consume_char('>')
                    || !consume_char('(')) return -1;
            size_t save = pos;
            std::string sc_id;
            if (scalar_bindings && peek_ident(sc_id)) {
                auto it = scalar_bindings->find(sc_id);
                if (it != scalar_bindings->end() && consume_char(')')) {
                    LaunchExpr e;
                    e.kind = LaunchExpr::kScalarArg;
                    e.idx0 = it->second.scalar_idx;
                    return pool.add(std::move(e));
                }
            }
            pos = save;
            bool prev_double = saw_uncast_double ? *saw_uncast_double : false;
            int inner = parse_expr();
            if (inner < 0 || !consume_char(')')) return -1;
            if (saw_uncast_double) *saw_uncast_double = prev_double;
            return inner;
        }
        // Handle std::min<T>(a,b) / std::max<T>(a,b) / min(a,b) / max(a,b)
        if (id == "std") {
            if (!consume("::")) return -1;
            if (!peek_ident(id)) return -1;
        }
        if (id == "min" || id == "max") {
            if (consume_char('<')) {
                int depth = 1;
                while (pos < s.size() && depth > 0) {
                    if (s[pos] == '<') ++depth;
                    else if (s[pos] == '>') --depth;
                    ++pos;
                }
                if (depth != 0) return -1;
            }
            if (!consume_char('(')) return -1;
            int a = parse_expr();
            if (a < 0 || !consume_char(',')) return -1;
            int b = parse_expr();
            if (b < 0 || !consume_char(')')) return -1;
            LaunchExpr e;
            e.kind = (id == "min") ? LaunchExpr::kMin : LaunchExpr::kMax;
            e.lhs = a; e.rhs = b;
            return pool.add(std::move(e));
        }
        // Handle functional casts: int(x), int32_t(x), int64_t(x), unsigned(x), size_t(x), index_t(x)
        if (is_int_cast_token(id) && id != "signed" && id != "long") {
            if (!consume_char('(')) return -1;
            size_t save = pos;
            std::string sc_id;
            if (scalar_bindings && peek_ident(sc_id)) {
                auto it = scalar_bindings->find(sc_id);
                if (it != scalar_bindings->end() && consume_char(')')) {
                    LaunchExpr e;
                    e.kind = LaunchExpr::kScalarArg;
                    e.idx0 = it->second.scalar_idx;
                    return pool.add(std::move(e));
                }
            }
            pos = save;
            bool prev_double = saw_uncast_double ? *saw_uncast_double : false;
            int inner = parse_expr();
            if (inner < 0 || !consume_char(')')) return -1;
            if (saw_uncast_double) *saw_uncast_double = prev_double;
            return inner;
        }
        // Handle previously declared host local integer variables
        if (local_ints) {
            auto it = local_ints->find(id);
            if (it != local_ints->end()) {
                return it->second.expr_idx;
            }
        }
        // Handle bound scalar_args identifier only when explicitly allowed (top-level int init)
        if (allow_scalar_ident && scalar_bindings) {
            auto it = scalar_bindings->find(id);
            if (it != scalar_bindings->end()) {
                if (saw_uncast_double) *saw_uncast_double = true;
                LaunchExpr e;
                e.kind = LaunchExpr::kScalarArg;
                e.idx0 = it->second.scalar_idx;
                return pool.add(std::move(e));
            }
        }
        // Handle data["key"] or data.at("key")
        if (id == "data") {
            bool is_at = consume(".at(");
            if (!is_at && !consume_char('[')) return -1;
            skip_ws();
            if (pos >= s.size() || s[pos] != '"') return -1;
            ++pos;
            std::string key;
            while (pos < s.size() && s[pos] != '"') key += s[pos++];
            if (pos >= s.size()) return -1;
            ++pos;
            if (is_at) { if (!consume_char(')')) return -1; }
            else { if (!consume_char(']')) return -1; }
            if (saw_uncast_double) *saw_uncast_double = true;
            LaunchExpr e; e.kind = LaunchExpr::kDataKey; e.key = std::move(key);
            return pool.add(std::move(e));
        }
        // Handle scalar_args[k]
        if (id == "scalar_args") {
            if (!consume_char('[')) return -1;
            skip_ws();
            if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return -1;
            int slot = 0;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos])))
                slot = slot * 10 + (s[pos++] - '0');
            if (!consume_char(']')) return -1;
            if (saw_uncast_double) *saw_uncast_double = true;
            LaunchExpr e; e.kind = LaunchExpr::kScalarArg; e.idx0 = slot;
            return pool.add(std::move(e));
        }
        // Handle in{i}_shape{j}, out{i}_shape{j}, out_shape{j}
        auto parse_idx_pair = [&](const char* prefix, bool is_out) -> int {
            size_t plen = std::strlen(prefix);
            if (id.compare(0, plen, prefix) != 0) return -1;
            size_t shp = id.find("_shape", plen);
            if (shp == std::string::npos) return -1;
            int v_idx = 0;
            if (shp > plen) {
                for (size_t k = plen; k < shp; ++k) {
                    if (!std::isdigit(static_cast<unsigned char>(id[k]))) return -1;
                    v_idx = v_idx * 10 + (id[k] - '0');
                }
            } else if (!is_out) {
                return -1;
            }
            size_t d_start = shp + 6;
            if (d_start >= id.size()) return -1;
            int d_idx = 0;
            for (size_t k = d_start; k < id.size(); ++k) {
                if (!std::isdigit(static_cast<unsigned char>(id[k]))) return -1;
                d_idx = d_idx * 10 + (id[k] - '0');
            }
            if (is_out) {
                if (v_idx < 0 || v_idx >= n_out || d_idx < 0 || d_idx >= out_dims[v_idx]) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kOutShape; e.idx0 = v_idx; e.idx1 = d_idx;
                return pool.add(std::move(e));
            } else {
                if (v_idx < 0 || v_idx >= n_in || d_idx < 0 || d_idx >= in_dims[v_idx]) return -1;
                LaunchExpr e; e.kind = LaunchExpr::kInShape; e.idx0 = v_idx; e.idx1 = d_idx;
                return pool.add(std::move(e));
            }
        };
        if (id.compare(0, 2, "in") == 0 && id.find("_shape") != std::string::npos)
            return parse_idx_pair("in", false);
        if (id.compare(0, 3, "out") == 0 && id.find("_shape") != std::string::npos)
            return parse_idx_pair("out", true);

        // Handle in{i}->num / in{i}->numel() / in{i}->shape[j] and out{i}->...
        auto parse_var_member = [&](bool is_out, int v_idx) -> int {
            if (!consume("->")) return -1;
            std::string mem;
            if (!peek_ident(mem)) return -1;
            if (mem == "num" || mem == "numel") {
                if (mem == "numel") {
                    if (!consume_char('(') || !consume_char(')')) return -1;
                }
                LaunchExpr e;
                e.kind = is_out ? LaunchExpr::kOutNum : LaunchExpr::kInNum;
                e.idx0 = v_idx;
                return pool.add(std::move(e));
            }
            if (mem == "shape") {
                if (!consume_char('[')) return -1;
                skip_ws();
                if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return -1;
                int d_idx = 0;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos])))
                    d_idx = d_idx * 10 + (s[pos++] - '0');
                if (!consume_char(']')) return -1;
                if (is_out) {
                    if (d_idx < 0 || d_idx >= out_dims[v_idx]) return -1;
                    LaunchExpr e; e.kind = LaunchExpr::kOutShape; e.idx0 = v_idx; e.idx1 = d_idx;
                    return pool.add(std::move(e));
                } else {
                    if (d_idx < 0 || d_idx >= in_dims[v_idx]) return -1;
                    LaunchExpr e; e.kind = LaunchExpr::kInShape; e.idx0 = v_idx; e.idx1 = d_idx;
                    return pool.add(std::move(e));
                }
            }
            return -1;
        };
        if (id.size() > 2 && id.compare(0, 2, "in") == 0 && std::isdigit(static_cast<unsigned char>(id[2]))) {
            int v_idx = 0;
            for (size_t k = 2; k < id.size(); ++k) {
                if (!std::isdigit(static_cast<unsigned char>(id[k]))) return -1;
                v_idx = v_idx * 10 + (id[k] - '0');
            }
            if (v_idx < 0 || v_idx >= n_in) return -1;
            return parse_var_member(false, v_idx);
        }
        if (id == "out" || (id.size() > 3 && id.compare(0, 3, "out") == 0 && std::isdigit(static_cast<unsigned char>(id[3])))) {
            int v_idx = 0;
            for (size_t k = 3; k < id.size(); ++k) {
                if (!std::isdigit(static_cast<unsigned char>(id[k]))) return -1;
                v_idx = v_idx * 10 + (id[k] - '0');
            }
            if (v_idx < 0 || v_idx >= n_out) return -1;
            return parse_var_member(true, v_idx);
        }
        return -1;
    }

    bool parse_dim3(LaunchDim3Plan& out) {
        skip_ws();
        size_t save = pos;
        std::string id;
        if (peek_ident(id) && id == "dim3" && consume_char('(')) {
            out.x = parse_expr();
            if (out.x < 0) return false;
            if (consume_char(',')) {
                out.y = parse_expr();
                if (out.y < 0) return false;
                if (consume_char(',')) {
                    out.z = parse_expr();
                    if (out.z < 0) return false;
                }
            }
            if (!consume_char(')')) return false;
            skip_ws();
            return pos == s.size();
        }
        pos = save;
        out.x = parse_expr();
        if (out.x < 0) return false;
        skip_ws();
        return pos == s.size();
    }
};

struct NvrtcCodePlan {
    LaunchExprPool pool;
    LaunchDim3Plan grid_plan;
    LaunchDim3Plan block_plan;
    int smem_expr = -1;
    int guard_expr = -1;
    bool guard_gt_zero = false;
    int n_in = 0;
    int n_out = 0;
    bool flat = false;
    static constexpr size_t max_extra_args = 32;
    std::vector<NvrtcCodeExtraArg> extra_args;
    std::vector<int> in_dims;
    std::vector<int> out_dims;
    std::string final_src;
    std::string kernel_name;
};

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)

struct NvrtcCodeKernel {
    std::shared_ptr<NvrtcRawKernel> raw;
    std::string final_src;
    std::vector<std::string> compile_opts;
    std::string cache_key_hint;
    mutable std::mutex arch_mu;
    mutable std::unordered_map<int, std::shared_ptr<NvrtcRawKernel>> arch_kernels;
    mutable std::unordered_set<int> failed_sms;
    mutable jit_op_entry_t nvcc_fallback = nullptr;
    mutable std::atomic<CUcontext> fast_ctx{nullptr};
    mutable CUfunction fast_fn = nullptr;
    LaunchExprPool pool;
    LaunchDim3Plan grid_plan;
    LaunchDim3Plan block_plan;
    int smem_expr = -1;
    int guard_expr = -1;
    bool guard_gt_zero = false;
    int n_in = 0;
    int n_out = 0;
    bool flat = false;
    bool use_int64 = false;
    static constexpr size_t max_extra_args = NvrtcCodePlan::max_extra_args;
    std::vector<NvrtcCodeExtraArg> extra_args;
    std::vector<int> in_dims;
    std::vector<int> out_dims;
};

jit_cache_map<const NvrtcCodeKernel*> g_nvrtc_code_kernels;

#endif // IS_CUDA && !IS_COREX && !_WIN32

static inline bool is_ident_start(char c) {
    unsigned char uc = static_cast<unsigned char>(c);
    return std::isalpha(uc) || c == '_';
}

static inline bool is_ident_char(char c) {
    unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) || c == '_';
}

static bool try_skip_raw_string(const std::string& s, size_t& i) {
    if (i > 0 && is_ident_char(s[i - 1])) return false;
    size_t q = std::string::npos;
    if (i + 1 < s.size() && s[i] == 'R' && s[i + 1] == '"') {
        q = i + 1;
    } else if (i + 2 < s.size() && (s[i] == 'L' || s[i] == 'u' || s[i] == 'U')
               && s[i + 1] == 'R' && s[i + 2] == '"') {
        q = i + 2;
    } else if (i + 3 < s.size() && s[i] == 'u' && s[i + 1] == '8'
               && s[i + 2] == 'R' && s[i + 3] == '"') {
        q = i + 3;
    } else {
        return false;
    }
    size_t d_start = q + 1;
    size_t p = d_start;
    while (p < s.size() && p - d_start <= 16 && s[p] != '(') {
        char c = s[p];
        if (c == ')' || c == '\\' || c == '"' || std::isspace(static_cast<unsigned char>(c)))
            return false;
        ++p;
    }
    if (p >= s.size() || s[p] != '(') return false;
    std::string close_seq = ")";
    close_seq.append(s, d_start, p - d_start);
    close_seq += '"';
    size_t close_pos = s.find(close_seq, p + 1);
    i = (close_pos == std::string::npos) ? s.size() : (close_pos + close_seq.size());
    return true;
}

static bool skip_string_char_or_number(const std::string& s, size_t& i) {
    if (i >= s.size()) return false;
    if (try_skip_raw_string(s, i)) return true;
    char c = s[i];
    if (c == '"' || c == '\'') {
        ++i;
        while (i < s.size()) {
            if (s[i] == '\\') {
                i += (i + 1 < s.size() ? 2 : 1);
            } else if (s[i] == c) {
                ++i;
                break;
            } else {
                ++i;
            }
        }
        return true;
    }
    // Consume numeric literals (including C++14 digit separators like 1'000'000)
    // so digit separators are never mistaken for character literals.
    if (std::isdigit(static_cast<unsigned char>(c)) && (i == 0 || !is_ident_char(s[i - 1]))) {
        ++i;
        while (i < s.size()) {
            unsigned char uc = static_cast<unsigned char>(s[i]);
            if (std::isalnum(uc) || s[i] == '_' || s[i] == '\'' || s[i] == '.') {
                if ((s[i] == 'e' || s[i] == 'E' || s[i] == 'p' || s[i] == 'P')
                        && i + 1 < s.size() && (s[i + 1] == '+' || s[i + 1] == '-')) {
                    i += 2;
                    continue;
                }
                ++i;
            } else {
                break;
            }
        }
        return true;
    }
    return false;
}

static void skip_ws_and_comments(const std::string& s, size_t& i) {
    while (i < s.size()) {
        if (std::isspace(static_cast<unsigned char>(s[i]))) {
            ++i;
            continue;
        }
        if (i + 1 < s.size() && s[i] == '/' && s[i + 1] == '/') {
            i += 2;
            while (i < s.size()) {
                if (s[i] == '\\' && i + 1 < s.size()) {
                    if (s[i + 1] == '\n') { i += 2; continue; }
                    if (s[i + 1] == '\r' && i + 2 < s.size() && s[i + 2] == '\n') { i += 3; continue; }
                }
                if (s[i] == '\n') { ++i; break; }
                ++i;
            }
            continue;
        }
        if (i + 1 < s.size() && s[i] == '/' && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) ++i;
            i = (i + 1 < s.size()) ? (i + 2) : s.size();
            continue;
        }
        break;
    }
}

static bool skip_comment_or_literal(const std::string& s, size_t& i) {
    if (i >= s.size()) return false;
    if (i + 1 < s.size() && s[i] == '/' && (s[i + 1] == '/' || s[i + 1] == '*')) {
        skip_ws_and_comments(s, i);
        return true;
    }
    return skip_string_char_or_number(s, i);
}

static bool read_ident(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || !is_ident_start(s[i])) return false;
    size_t start = i;
    ++i;
    while (i < s.size() && is_ident_char(s[i])) ++i;
    out.assign(s, start, i - start);
    return true;
}

// Split a jt.code CUDA source into lifted device/kernel definitions [0, offset)
// and host launch body [offset, end) using the shared lexical splitter in
// ops/composite/code_source_split.h (included via code_source.h).
static size_t nvrtc_find_host_body_offset(const std::string& src) {
    return find_code_host_body_offset(src);
}

static std::string strip_cpp_comments(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ) {
        if (i + 1 < text.size() && text[i] == '/' && text[i + 1] == '/') {
            i += 2;
            while (i < text.size()) {
                if (text[i] == '\\' && i + 1 < text.size()) {
                    if (text[i + 1] == '\n') { i += 2; continue; }
                    if (text[i + 1] == '\r' && i + 2 < text.size() && text[i + 2] == '\n') { i += 3; continue; }
                }
                if (text[i] == '\n') break;
                ++i;
            }
            continue;
        }
        if (i + 1 < text.size() && text[i] == '/' && text[i + 1] == '*') {
            i += 2;
            while (i + 1 < text.size() && !(text[i] == '*' && text[i + 1] == '/')) ++i;
            i = (i + 1 < text.size()) ? (i + 2) : text.size();
            out += ' ';
            continue;
        }
        if (text[i] == '#' && text.compare(i, 5, "#line") == 0
                && (i + 5 == text.size() || std::isspace(static_cast<unsigned char>(text[i + 5])))) {
            while (i < text.size() && text[i] != '\n') ++i;
            continue;
        }
        size_t lit_end = i;
        if (skip_string_char_or_number(text, lit_end)) {
            out.append(text, i, lit_end - i);
            i = lit_end;
            continue;
        }
        out += text[i++];
    }
    return out;
}

static std::string normalize_ws(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) out += c;
    }
    return out;
}

static const char* nvrtc_code_dtype_name_from_str(const std::string& dt) {
    if (dt == "float32") return "float32";
    if (dt == "float64") return "float64";
    if (dt == "float16") return "float16";
    if (dt == "bfloat16") return "bfloat16";
    if (dt == "int32") return "int32";
    if (dt == "int64") return "int64";
    if (dt == "int16") return "int16";
    if (dt == "uint16") return "uint16";
    if (dt == "int8") return "int8";
    if (dt == "uint8") return "uint8";
    if (dt == "bool" || dt == "bool_") return "bool_";
    return nullptr;
}

// Split comma-separated top-level arguments inside <<< ... >>> or (...)
static bool split_top_level_commas(const std::string& s, std::vector<std::string>& parts) {
    int paren = 0, angle = 0, bracket = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '"' || s[i] == '\'') {
            size_t next = i;
            if (skip_string_char_or_number(s, next)) {
                i = next - 1;
                continue;
            }
        }
        char c = s[i];
        if (c == '(') ++paren;
        else if (c == ')') { if (--paren < 0) return false; }
        else if (c == '[') ++bracket;
        else if (c == ']') { if (--bracket < 0) return false; }
        else if (c == '<') {
            if (i + 1 < s.size() && (s[i + 1] == '<' || s[i + 1] == '=')) { ++i; continue; }
            ++angle;
        } else if (c == '>') {
            if (angle == 0 && i + 1 < s.size() && (s[i + 1] == '>' || s[i + 1] == '=')) { ++i; continue; }
            if (angle > 0) --angle;
        } else if (c == ',' && paren == 0 && bracket == 0 && angle == 0) {
            parts.push_back(s.substr(start, i - start));
            start = i + 1;
        }
    }
    if (paren != 0 || bracket != 0) return false;
    parts.push_back(s.substr(start));
    return true;
}

struct GlobalKernelDefInfo {
    size_t repl_start = 0;
    size_t name_end = 0;
    std::string middle_keep;
    std::string params_str;
};

static bool tokenize_pure_idents(const std::string& text, std::vector<std::string>& out) {
    out.clear();
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        if (i >= text.size()) break;
        std::string tok;
        if (!read_ident(text, i, tok)) return false;
        out.push_back(std::move(tok));
    }
    return true;
}

static bool parse_scalar_type_tokens(
    const std::vector<std::string>& toks,
    NvrtcCodeScalarType& out_type
) {
    if (toks.size() == 1) {
        const std::string& t = toks[0];
        if (t == "float" || t == "float32") { out_type = NvrtcCodeScalarType::kFloat32; return true; }
        if (t == "double" || t == "float64") { out_type = NvrtcCodeScalarType::kFloat64; return true; }
        if (t == "int" || t == "int32_t" || t == "int32" || t == "signed") {
            out_type = NvrtcCodeScalarType::kInt32; return true;
        }
        if (t == "int64_t" || t == "int64" || t == "long") {
            out_type = NvrtcCodeScalarType::kInt64; return true;
        }
        if (t == "unsigned" || t == "uint32_t" || t == "uint") {
            out_type = NvrtcCodeScalarType::kUInt32; return true;
        }
        if (t == "uint64_t" || t == "uint64" || t == "size_t") {
            out_type = NvrtcCodeScalarType::kUInt64; return true;
        }
        if (t == "index_t") {
            out_type = NvrtcCodeScalarType::kIndex; return true;
        }
        return false;
    }
    if (toks.size() == 2) {
        if (toks[0] == "signed" && toks[1] == "int") { out_type = NvrtcCodeScalarType::kInt32; return true; }
        if ((toks[0] == "long" && (toks[1] == "long" || toks[1] == "int"))
                || (toks[0] == "signed" && toks[1] == "long")) {
            out_type = NvrtcCodeScalarType::kInt64; return true;
        }
        if (toks[0] == "unsigned" && toks[1] == "int") { out_type = NvrtcCodeScalarType::kUInt32; return true; }
        if (toks[0] == "unsigned" && toks[1] == "long") { out_type = NvrtcCodeScalarType::kUInt64; return true; }
        return false;
    }
    if (toks.size() == 3) {
        if ((toks[0] == "long" && toks[1] == "long" && toks[2] == "int")
                || (toks[0] == "signed" && toks[1] == "long" && (toks[2] == "long" || toks[2] == "int"))) {
            out_type = NvrtcCodeScalarType::kInt64; return true;
        }
        if (toks[0] == "unsigned" && toks[1] == "long" && (toks[2] == "long" || toks[2] == "int")) {
            out_type = NvrtcCodeScalarType::kUInt64; return true;
        }
        return false;
    }
    if (toks.size() == 4) {
        if (toks[0] == "signed" && toks[1] == "long" && toks[2] == "long" && toks[3] == "int") {
            out_type = NvrtcCodeScalarType::kInt64; return true;
        }
        if (toks[0] == "unsigned" && toks[1] == "long" && toks[2] == "long" && toks[3] == "int") {
            out_type = NvrtcCodeScalarType::kUInt64; return true;
        }
    }
    return false;
}

static bool is_type_keyword_tok(const std::string& t) {
    return t == "const" || t == "volatile" || t == "signed" || t == "unsigned"
        || t == "short" || t == "int" || t == "long" || t == "float" || t == "double"
        || t == "char" || t == "bool" || t == "void";
}

static bool parse_kernel_scalar_param(
    const std::string& param_str,
    NvrtcCodeScalarType& out_type
) {
    std::vector<std::string> toks;
    if (!tokenize_pure_idents(strip_cpp_comments(param_str), toks) || toks.empty())
        return false;
    // Try named parameter first (last token is param name, not a C type keyword).
    if (toks.size() >= 2 && !is_type_keyword_tok(toks.back())) {
        std::vector<std::string> type_toks;
        type_toks.reserve(toks.size() - 1);
        for (size_t i = 0; i + 1 < toks.size(); ++i) {
            if (toks[i] != "const") type_toks.push_back(toks[i]);
        }
        if (parse_scalar_type_tokens(type_toks, out_type)) return true;
    }
    // Also allow unnamed scalar parameter (e.g. `const float`).
    std::vector<std::string> type_toks;
    type_toks.reserve(toks.size());
    for (const auto& t : toks) {
        if (t != "const") type_toks.push_back(t);
    }
    return parse_scalar_type_tokens(type_toks, out_type);
}

static bool dtype_matches_ptr_tokens(
    const std::vector<std::string>& toks,
    const std::string& alias1,
    const std::string& alias2,
    const char* canonical_dtype
) {
    if (toks.empty()) return false;
    if (toks.size() == 1) {
        const std::string& t = toks[0];
        if (t == alias1 || (!alias2.empty() && t == alias2)) return true;
    }
    if (std::strcmp(canonical_dtype, "float32") == 0) {
        return toks.size() == 1 && (toks[0] == "float" || toks[0] == "float32");
    }
    if (std::strcmp(canonical_dtype, "float64") == 0) {
        return toks.size() == 1 && (toks[0] == "double" || toks[0] == "float64");
    }
    if (std::strcmp(canonical_dtype, "float16") == 0) {
        return toks.size() == 1 && toks[0] == "float16";
    }
    if (std::strcmp(canonical_dtype, "bfloat16") == 0) {
        return toks.size() == 1 && toks[0] == "bfloat16";
    }
    if (std::strcmp(canonical_dtype, "int32") == 0) {
        NvrtcCodeScalarType st;
        return parse_scalar_type_tokens(toks, st) && st == NvrtcCodeScalarType::kInt32;
    }
    if (std::strcmp(canonical_dtype, "int64") == 0) {
        NvrtcCodeScalarType st;
        return parse_scalar_type_tokens(toks, st) && st == NvrtcCodeScalarType::kInt64;
    }
    if (std::strcmp(canonical_dtype, "int16") == 0) {
        return (toks.size() == 1 && (toks[0] == "short" || toks[0] == "int16_t" || toks[0] == "int16"))
            || (toks.size() == 2 && toks[0] == "short" && toks[1] == "int");
    }
    if (std::strcmp(canonical_dtype, "uint16") == 0) {
        return (toks.size() == 1 && (toks[0] == "uint16_t" || toks[0] == "uint16"))
            || (toks.size() == 2 && toks[0] == "unsigned" && toks[1] == "short");
    }
    if (std::strcmp(canonical_dtype, "int8") == 0) {
        return (toks.size() == 1 && (toks[0] == "int8_t" || toks[0] == "int8"))
            || (toks.size() == 2 && toks[0] == "signed" && toks[1] == "char");
    }
    if (std::strcmp(canonical_dtype, "uint8") == 0) {
        return (toks.size() == 1 && (toks[0] == "uint8_t" || toks[0] == "uint8"))
            || (toks.size() == 2 && toks[0] == "unsigned" && toks[1] == "char");
    }
    if (std::strcmp(canonical_dtype, "bool_") == 0) {
        return toks.size() == 1 && (toks[0] == "bool" || toks[0] == "bool_");
    }
    return false;
}

static bool parse_kernel_ptr_param(
    const std::string& param_str,
    bool allow_const_pointee,
    const std::string& alias1,
    const std::string& alias2,
    const char* canonical_dtype
) {
    std::string clean = strip_cpp_comments(param_str);
    size_t star = clean.find('*');
    if (star == std::string::npos || clean.find('*', star + 1) != std::string::npos)
        return false;
    std::vector<std::string> left_toks, right_toks;
    if (!tokenize_pure_idents(clean.substr(0, star), left_toks) || left_toks.empty())
        return false;
    if (!tokenize_pure_idents(clean.substr(star + 1), right_toks))
        return false;
    std::vector<std::string> type_toks;
    bool saw_const = false;
    for (const auto& t : left_toks) {
        if (t == "const") { saw_const = true; continue; }
        type_toks.push_back(t);
    }
    if (saw_const && !allow_const_pointee) return false;
    if (!dtype_matches_ptr_tokens(type_toks, alias1, alias2, canonical_dtype)) return false;

    int name_count = 0;
    for (const auto& t : right_toks) {
        if (t == "const" || t == "__restrict__" || t == "__restrict" || t == "restrict")
            continue;
        ++name_count;
    }
    return name_count <= 1;
}

static std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

static std::string strip_outer_parens(const std::string& raw) {
    std::string s = trim_ws(raw);
    while (s.size() >= 2 && s.front() == '(' && s.back() == ')') {
        int depth = 0;
        bool wraps_all = true;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '(') ++depth;
            else if (s[i] == ')') {
                --depth;
                if (depth == 0 && i + 1 < s.size()) {
                    wraps_all = false;
                    break;
                }
            }
        }
        if (!wraps_all || depth != 0) break;
        s = trim_ws(s.substr(1, s.size() - 2));
    }
    return s;
}

static bool parse_io_ptr_call_arg(
    const std::string& arg_str,
    int n_in,
    int n_out,
    bool& is_out,
    int& io_idx
) {
    std::string s = strip_outer_parens(arg_str);
    if (s == "out_p") {
        if (n_out <= 0) return false;
        is_out = true;
        io_idx = 0;
        return true;
    }
    if (s.size() > 4 && s.compare(0, 2, "in") == 0 && s.compare(s.size() - 2, 2, "_p") == 0) {
        int idx = 0;
        for (size_t k = 2; k + 2 < s.size(); ++k) {
            if (!std::isdigit(static_cast<unsigned char>(s[k]))) return false;
            idx = idx * 10 + (s[k] - '0');
        }
        if (idx < 0 || idx >= n_in) return false;
        is_out = false;
        io_idx = idx;
        return true;
    }
    if (s.size() > 5 && s.compare(0, 3, "out") == 0 && s.compare(s.size() - 2, 2, "_p") == 0) {
        int idx = 0;
        for (size_t k = 3; k + 2 < s.size(); ++k) {
            if (!std::isdigit(static_cast<unsigned char>(s[k]))) return false;
            idx = idx * 10 + (s[k] - '0');
        }
        if (idx < 0 || idx >= n_out) return false;
        is_out = true;
        io_idx = idx;
        return true;
    }
    return false;
}

static bool parse_call_scalar_arg(
    const std::string& arg_str,
    const std::unordered_map<std::string, HostScalarBinding>& scalar_bindings,
    const std::unordered_map<std::string, HostLocalInt>& local_ints,
    LaunchExprPool& pool,
    int n_in,
    int n_out,
    const std::vector<int>& in_dims,
    const std::vector<int>& out_dims,
    NvrtcCodeExtraArg& out_arg
) {
    std::string s = strip_outer_parens(arg_str);
    if (s.empty()) return false;

    bool has_cast = false;
    NvrtcCodeScalarType cast_type = NvrtcCodeScalarType::kFloat32;
    std::string inner = s;

    // 1. static_cast<T>(expr)
    if (s.compare(0, 11, "static_cast") == 0
            && (s.size() == 11 || !is_ident_char(s[11]))) {
        size_t p = 11;
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
        if (p >= s.size() || s[p] != '<') return false;
        ++p;
        size_t gt = s.find('>', p);
        if (gt == std::string::npos) return false;
        std::vector<std::string> type_toks;
        if (!tokenize_pure_idents(s.substr(p, gt - p), type_toks)
                || !parse_scalar_type_tokens(type_toks, cast_type)) {
            return false;
        }
        p = gt + 1;
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
        if (p >= s.size() || s[p] != '(' || s.back() != ')') return false;
        inner = strip_outer_parens(s.substr(p + 1, s.size() - p - 2));
        has_cast = true;
    } else if (s.front() == '(') {
        // 2. C-style cast: (T)expr
        size_t close = s.find(')', 1);
        if (close != std::string::npos && close + 1 < s.size()) {
            std::vector<std::string> type_toks;
            if (tokenize_pure_idents(s.substr(1, close - 1), type_toks)
                    && parse_scalar_type_tokens(type_toks, cast_type)) {
                inner = strip_outer_parens(s.substr(close + 1));
                has_cast = true;
            }
        }
    } else {
        // 3. Functional cast: T(expr)
        size_t p = 0;
        std::string fn_id;
        if (read_ident(s, p, fn_id)) {
            size_t q = p;
            while (q < s.size() && std::isspace(static_cast<unsigned char>(s[q]))) ++q;
            if (q < s.size() && s[q] == '(' && s.back() == ')') {
                std::vector<std::string> one{fn_id};
                if (parse_scalar_type_tokens(one, cast_type)) {
                    inner = strip_outer_parens(s.substr(q + 1, s.size() - q - 2));
                    has_cast = true;
                }
            }
        }
    }

    if (inner.empty()) return false;

    // Case A: bare identifier referencing a scalar_args binding or host local int var
    {
        size_t p = 0;
        std::string ident;
        if (read_ident(inner, p, ident) && p == inner.size()) {
            auto sit = scalar_bindings.find(ident);
            if (sit != scalar_bindings.end()) {
                out_arg = NvrtcCodeExtraArg{};
                out_arg.kind = NvrtcCodeExtraArg::kScalarArg;
                out_arg.idx = sit->second.scalar_idx;
                out_arg.scalar_type = has_cast ? cast_type : NvrtcCodeScalarType::kFloat64;
                return true;
            }
            auto lit = local_ints.find(ident);
            if (lit != local_ints.end()) {
                if (!has_cast && !lit->second.abi_type_known) return false;
                out_arg = NvrtcCodeExtraArg{};
                out_arg.kind = NvrtcCodeExtraArg::kLaunchExpr;
                out_arg.idx = lit->second.expr_idx;
                out_arg.scalar_type = has_cast ? cast_type : lit->second.abi_type;
                return true;
            }
        }
    }

    // Case B: direct var shape/num atom (e.g. in0->num, out0->num, in0_shape0, out0_shape0)
    // Reject numeric literals or arbitrary arithmetic expressions here.
    if (is_ident_start(inner[0])) {
        LaunchExprParser lp{inner, 0, pool, n_in, n_out, in_dims, out_dims};
        int node = lp.parse_primary();
        lp.skip_ws();
        if (node >= 0 && lp.pos == inner.size()) {
            const auto kind = pool.nodes[node].kind;
            if (kind == LaunchExpr::kInNum || kind == LaunchExpr::kOutNum) {
                out_arg = NvrtcCodeExtraArg{};
                out_arg.kind = NvrtcCodeExtraArg::kLaunchExpr;
                out_arg.idx = node;
                out_arg.scalar_type = has_cast ? cast_type : NvrtcCodeScalarType::kInt64;
                return true;
            }
            if (kind == LaunchExpr::kInShape || kind == LaunchExpr::kOutShape) {
                out_arg = NvrtcCodeExtraArg{};
                out_arg.kind = NvrtcCodeExtraArg::kLaunchExpr;
                out_arg.idx = node;
                out_arg.scalar_type = has_cast ? cast_type : NvrtcCodeScalarType::kIndex;
                return true;
            }
        }
    }
    return false;
}

static bool is_reserved_host_var_name(const std::string& name) {
    if (name == "out" || name == "data" || name == "scalar_args" || name == "dim3"
            || name == "min" || name == "max" || name == "std" || name == "if"
            || name == "else" || name == "for" || name == "while" || name == "static"
            || name == "return" || name == "const" || name == "auto" || name == "sizeof") {
        return true;
    }
    if (is_type_keyword_tok(name)) return true;
    if (name.size() > 2 && name.compare(0, 2, "in") == 0
            && std::isdigit(static_cast<unsigned char>(name[2]))) return true;
    if (name.size() > 3 && name.compare(0, 3, "out") == 0
            && std::isdigit(static_cast<unsigned char>(name[3]))) return true;
    return false;
}

static bool parse_leading_host_decls(
    const std::string& exp_launch,
    size_t& l_pos,
    NvrtcCodePlan& plan,
    const std::vector<int>& in_dims,
    const std::vector<int>& out_dims,
    std::unordered_map<std::string, HostScalarBinding>& scalar_bindings,
    std::unordered_map<std::string, HostLocalInt>& local_ints
) {
    while (l_pos < exp_launch.size()) {
        while (l_pos < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[l_pos])))
            ++l_pos;
        if (l_pos >= exp_launch.size()) break;

        size_t stmt_start = l_pos;
        size_t p = l_pos;
        std::string tok0;
        if (!read_ident(exp_launch, p, tok0)) break;

        bool is_const = false;
        std::string first_type = tok0;
        if (tok0 == "const") {
            is_const = true;
            while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
            if (!read_ident(exp_launch, p, first_type)) {
                l_pos = stmt_start;
                return false;
            }
        }

        // 1. `[const] double <ident> = scalar_args[<idx>];`
        if (first_type == "double") {
            while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
            std::string var_name;
            if (!read_ident(exp_launch, p, var_name)) return false;
            if (is_reserved_host_var_name(var_name)
                    || scalar_bindings.count(var_name) || local_ints.count(var_name))
                return false;
            while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
            if (p >= exp_launch.size() || exp_launch[p] != '='
                    || (p + 1 < exp_launch.size() && exp_launch[p + 1] == '='))
                return false;
            ++p;
            while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
            std::string rhs_id;
            if (!read_ident(exp_launch, p, rhs_id) || rhs_id != "scalar_args") return false;
            while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
            if (p >= exp_launch.size() || exp_launch[p] != '[') return false;
            ++p;
            while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
            if (p >= exp_launch.size() || !std::isdigit(static_cast<unsigned char>(exp_launch[p]))) return false;
            int idx = 0;
            while (p < exp_launch.size() && std::isdigit(static_cast<unsigned char>(exp_launch[p]))) {
                idx = idx * 10 + (exp_launch[p++] - '0');
                if (idx >= 64) return false;
            }
            while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
            if (p >= exp_launch.size() || exp_launch[p] != ']') return false;
            ++p;
            while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
            if (p >= exp_launch.size() || exp_launch[p] != ';') return false;
            ++p;
            scalar_bindings[var_name] = HostScalarBinding{idx};
            l_pos = p;
            continue;
        }

        // 2. `[const] (int|int32_t|int64_t|index_t|size_t|unsigned|long|auto) <var> = <LaunchExpr>;`
        const bool is_auto = (first_type == "auto");
        if (!is_auto && !LaunchExprParser::is_int_cast_token(first_type)) {
            if (is_const) return false;
            l_pos = stmt_start;
            break;
        }

        std::vector<std::string> type_toks{first_type};
        if (!is_auto) {
            while (true) {
                size_t save = p;
                while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
                std::string next_t;
                if (read_ident(exp_launch, p, next_t)) {
                    if (next_t == "const") continue;
                    if (next_t == "int" || next_t == "long") {
                        type_toks.push_back(std::move(next_t));
                        continue;
                    }
                }
                p = save;
                break;
            }
        }
        NvrtcCodeScalarType decl_type = NvrtcCodeScalarType::kInt64;
        if (!is_auto && !parse_scalar_type_tokens(type_toks, decl_type)) {
            return false;
        }

        while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
        std::string var_name;
        if (!read_ident(exp_launch, p, var_name)) return false;
        if (is_reserved_host_var_name(var_name)
                || scalar_bindings.count(var_name) || local_ints.count(var_name)
                || local_ints.size() >= 16)
            return false;

        while (p < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[p]))) ++p;
        if (p >= exp_launch.size() || exp_launch[p] != '='
                || (p + 1 < exp_launch.size() && exp_launch[p + 1] == '='))
            return false;
        ++p;

        // Scan to terminating ';' (reject braces or kernel launch tokens inside initializer).
        size_t rhs_start = p;
        size_t semi = std::string::npos;
        while (p < exp_launch.size()) {
            if (exp_launch[p] == '"' || exp_launch[p] == '\'') {
                size_t next = p;
                if (skip_string_char_or_number(exp_launch, next)) { p = next; continue; }
            }
            if (exp_launch[p] == '{' || exp_launch[p] == '}') return false;
            if (exp_launch.compare(p, 3, "<<<") == 0) return false;
            if (exp_launch[p] == ';') { semi = p; break; }
            ++p;
        }
        if (semi == std::string::npos) return false;

        std::string rhs_str = trim_ws(exp_launch.substr(rhs_start, semi - rhs_start));
        if (rhs_str.empty()) return false;

        int node_idx = -1;
        bool saw_uncast_double = false;
        // For explicit non-auto integer declarations, allow direct truncation `int k = alpha;`.
        if (!is_auto) {
            std::string bare = strip_outer_parens(rhs_str);
            auto sit = scalar_bindings.find(bare);
            if (sit != scalar_bindings.end()) {
                LaunchExpr e;
                e.kind = LaunchExpr::kScalarArg;
                e.idx0 = sit->second.scalar_idx;
                node_idx = plan.pool.add(std::move(e));
            }
        }
        if (node_idx < 0) {
            LaunchExprParser rp{
                rhs_str, 0, plan.pool, plan.n_in, plan.n_out, in_dims, out_dims,
                &local_ints, &scalar_bindings, &saw_uncast_double, false
            };
            node_idx = rp.parse_expr();
            rp.skip_ws();
            if (node_idx < 0 || rp.pos != rhs_str.size()) return false;
            if (is_auto && saw_uncast_double) return false;
        }

        HostLocalInt info;
        info.expr_idx = node_idx;
        if (!is_auto) {
            info.abi_type = decl_type;
            info.abi_type_known = true;
        } else {
            const auto k = plan.pool.nodes[node_idx].kind;
            if (k == LaunchExpr::kInNum || k == LaunchExpr::kOutNum) {
                info.abi_type = NvrtcCodeScalarType::kInt64;
                info.abi_type_known = true;
            } else if (k == LaunchExpr::kInShape || k == LaunchExpr::kOutShape) {
                info.abi_type = NvrtcCodeScalarType::kIndex;
                info.abi_type_known = true;
            } else {
                info.abi_type = NvrtcCodeScalarType::kInt64;
                info.abi_type_known = false;
            }
        }
        local_ints[var_name] = info;
        l_pos = semi + 1;
    }
    return true;
}

static bool parse_optional_launch_guard(
    const std::string& exp_launch,
    size_t& l_pos,
    NvrtcCodePlan& plan,
    const std::vector<int>& in_dims,
    const std::vector<int>& out_dims,
    const std::unordered_map<std::string, HostLocalInt>& local_ints,
    const std::unordered_map<std::string, HostScalarBinding>& scalar_bindings
) {
    while (l_pos < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[l_pos])))
        ++l_pos;
    size_t save = l_pos;
    std::string tok;
    if (!read_ident(exp_launch, l_pos, tok) || tok != "if") {
        l_pos = save;
        return true;
    }
    while (l_pos < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[l_pos])))
        ++l_pos;
    if (l_pos >= exp_launch.size() || exp_launch[l_pos] != '(') return false;
    ++l_pos;
    int depth = 1;
    size_t c_start = l_pos;
    while (l_pos < exp_launch.size() && depth > 0) {
        if (exp_launch[l_pos] == '(') ++depth;
        else if (exp_launch[l_pos] == ')') --depth;
        if (depth > 0) ++l_pos;
    }
    if (depth != 0) return false;
    std::string cond = trim_ws(exp_launch.substr(c_start, l_pos - c_start));
    ++l_pos; // skip ')'
    if (cond.empty()) return false;

    bool gt_zero = false;
    std::string lhs_str = cond;
    // Support `if (expr)`, `if (expr > 0)`, `if (expr != 0)`
    size_t op_pos = cond.find("!=");
    if (op_pos != std::string::npos) {
        if (trim_ws(cond.substr(op_pos + 2)) != "0") return false;
        lhs_str = trim_ws(cond.substr(0, op_pos));
    } else {
        op_pos = cond.find('>');
        if (op_pos != std::string::npos) {
            if (op_pos + 1 < cond.size() && (cond[op_pos + 1] == '=' || cond[op_pos + 1] == '>'))
                return false;
            if (trim_ws(cond.substr(op_pos + 1)) != "0") return false;
            lhs_str = trim_ws(cond.substr(0, op_pos));
            gt_zero = true;
        }
    }
    bool saw_double = false;
    LaunchExprParser cp{
        lhs_str, 0, plan.pool, plan.n_in, plan.n_out, in_dims, out_dims,
        &local_ints, &scalar_bindings, &saw_double, false
    };
    int node = cp.parse_expr();
    cp.skip_ws();
    if (node < 0 || cp.pos != lhs_str.size() || saw_double) return false;
    plan.guard_expr = node;
    plan.guard_gt_zero = gt_zero;
    return true;
}

static bool parse_data_float_key_call_arg(const std::string& arg_str, std::string& out_key) {
    std::string s = trim_ws(arg_str);
    if (s.compare(0, 6, "data[\"") != 0 || s.size() < 9 || s.compare(s.size() - 2, 2, "\"]") != 0)
        return false;
    std::string key = s.substr(6, s.size() - 8);
    if (key.empty() || !is_ident_start(key[0])) return false;
    for (size_t i = 1; i < key.size(); ++i) {
        if (!is_ident_char(key[i])) return false;
    }
    out_key = std::move(key);
    return true;
}

static const char* find_disallowed_code_op_construct(const std::string& text) {
    static const char* kForbidden[] = {
        "#include", "cub::", "cublas", "cudnn", "curand", "cusparse",
        "cudaMemcpy", "cudaMemset", "cudaMalloc", "cudaFree", "cudaStream",
        "set_shape", "jittor::", "printf(", "std::vector", "std::string",
        "extern ", "CHECK_CUDA", "device_index_fault", "IndexFault",
        "__trap(", "template", "alloc_temp",
    };
    for (const char* pat : kForbidden) {
        if (text.find(pat) != std::string::npos) return pat;
    }
    return nullptr;
}

static bool has_standalone_token(const std::string& text, const char* tok) {
    const size_t tlen = std::strlen(tok);
    size_t pos = text.find(tok);
    while (pos != std::string::npos) {
        size_t end = pos + tlen;
        bool boundary_left = (pos == 0 || text[pos - 1] != '@');
        bool boundary_right = (end == text.size() || !is_ident_char(text[end]));
        if (boundary_left && boundary_right) return true;
        pos = text.find(tok, pos + 1);
    }
    return false;
}

// Locate `[static] [__launch_bounds__(...)] __global__ [static] [__launch_bounds__(...)] void <kname>(<params>) {`
// in `exp_device`. Comment- and string-aware; skips forward declarations ending in ';'.
static bool find_global_kernel_def(
    const std::string& exp_device,
    const std::string& kname,
    GlobalKernelDefInfo& info
) {
    size_t i = 0;
    bool have_prefix = false;
    size_t prefix_start = 0;
    std::string prefix_launch_bounds;
    while (i < exp_device.size()) {
        skip_ws_and_comments(exp_device, i);
        if (i >= exp_device.size()) break;
        if (skip_string_char_or_number(exp_device, i)) {
            have_prefix = false;
            prefix_launch_bounds.clear();
            continue;
        }
        size_t tok_start = i;
        std::string tok;
        if (!read_ident(exp_device, i, tok)) {
            ++i;
            have_prefix = false;
            prefix_launch_bounds.clear();
            continue;
        }
        if (tok == "static") {
            if (!have_prefix) {
                have_prefix = true;
                prefix_start = tok_start;
            }
            continue;
        }
        if (tok == "__launch_bounds__") {
            if (!have_prefix) {
                have_prefix = true;
                prefix_start = tok_start;
            }
            skip_ws_and_comments(exp_device, i);
            if (i < exp_device.size() && exp_device[i] == '(') {
                int d = 1;
                ++i;
                while (i < exp_device.size() && d > 0) {
                    if (skip_comment_or_literal(exp_device, i)) continue;
                    if (exp_device[i] == '(') ++d;
                    else if (exp_device[i] == ')') --d;
                    ++i;
                }
            }
            prefix_launch_bounds += " " + exp_device.substr(tok_start, i - tok_start);
            continue;
        }
        if (tok == "__global__") {
            size_t repl_start = have_prefix ? prefix_start : tok_start;
            std::string middle_keep = prefix_launch_bounds;
            have_prefix = false;
            prefix_launch_bounds.clear();

            size_t scan = i;
            bool saw_void = false;
            size_t name_start = std::string::npos, name_end = std::string::npos;
            while (scan < exp_device.size()) {
                skip_ws_and_comments(exp_device, scan);
                if (scan >= exp_device.size()) break;
                size_t st = scan;
                std::string t;
                if (!read_ident(exp_device, scan, t)) break;
                if (!saw_void && t == "static") continue;
                if (!saw_void && t == "__launch_bounds__") {
                    skip_ws_and_comments(exp_device, scan);
                    if (scan < exp_device.size() && exp_device[scan] == '(') {
                        int d = 1;
                        ++scan;
                        while (scan < exp_device.size() && d > 0) {
                            if (skip_comment_or_literal(exp_device, scan)) continue;
                            if (exp_device[scan] == '(') ++d;
                            else if (exp_device[scan] == ')') --d;
                            ++scan;
                        }
                    }
                    middle_keep += " " + exp_device.substr(st, scan - st);
                    continue;
                }
                if (!saw_void && t == "void") {
                    saw_void = true;
                    continue;
                }
                if (saw_void) {
                    name_start = st;
                    name_end = scan;
                    break;
                }
                break;
            }
            if (saw_void && name_start != std::string::npos
                    && exp_device.compare(name_start, name_end - name_start, kname) == 0) {
                size_t after_name = name_end;
                skip_ws_and_comments(exp_device, after_name);
                if (after_name < exp_device.size() && exp_device[after_name] == '(') {
                    size_t p_open = after_name + 1;
                    size_t p_scan = p_open;
                    int d = 1;
                    while (p_scan < exp_device.size() && d > 0) {
                        if (skip_comment_or_literal(exp_device, p_scan)) continue;
                        if (exp_device[p_scan] == '(') ++d;
                        else if (exp_device[p_scan] == ')') --d;
                        if (d > 0) ++p_scan;
                    }
                    if (d == 0) {
                        size_t p_close = p_scan;
                        size_t after_paren = p_close + 1;
                        skip_ws_and_comments(exp_device, after_paren);
                        if (after_paren < exp_device.size() && exp_device[after_paren] == '{') {
                            info.repl_start = repl_start;
                            info.name_end = name_end;
                            info.middle_keep = std::move(middle_keep);
                            info.params_str = exp_device.substr(p_open, p_close - p_open);
                            return true;
                        }
                    }
                }
            }
            continue;
        }
        have_prefix = false;
        prefix_launch_bounds.clear();
    }
    return false;
}

static bool rewrite_global_kernel_name(std::string& exp_device, const std::string& kname) {
    GlobalKernelDefInfo info;
    if (!find_global_kernel_def(exp_device, kname, info)) return false;
    std::string replacement = "extern \"C\" __global__" + info.middle_keep + " void jittor_code_nvrtc_k";
    exp_device.replace(info.repl_start, info.name_end - info.repl_start, replacement);
    return true;
}

} // namespace

std::shared_ptr<NvrtcRawKernel> nvrtc_compile_raw_kernel(
    const std::string& cuda_source,
    const std::string& kernel_name,
    const std::vector<std::string>& extra_options,
    const std::string& cache_key_hint,
    bool include_prelude,
    std::string* error_log,
    int target_sm_arch
) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    auto& api = nvrtc_api();
    if (!api.available || cuda_source.empty() || kernel_name.empty()) {
        if (error_log) *error_log = "NVRTC is not available on this runtime";
        return nullptr;
    }
    int sm_arch = (target_sm_arch > 0) ? target_sm_arch : detect_sm_arch();
    if (sm_arch <= 0) {
        if (error_log) *error_log = "Failed to detect target CUDA SM architecture";
        return nullptr;
    }

    std::string full_src;
    if (include_prelude) {
        full_src.reserve(std::strlen(kNvrtcRawPrelude) + cuda_source.size() + 4);
        full_src += kNvrtcRawPrelude;
        full_src += "\n";
        full_src += cuda_source;
    } else {
        full_src = cuda_source;
    }

    std::string cache_tag = "raw|v1|arch=" + std::to_string(sm_arch) + "|k=" + kernel_name;
    for (const auto& opt : extra_options) {
        cache_tag += "|";
        cache_tag += opt;
    }
    cache_tag += "\n";
    cache_tag += full_src;

    {
        std::lock_guard<std::mutex> lock(g_raw_kernel_mu);
        auto it = g_raw_kernel_mem_cache.find(cache_tag);
        if (it != g_raw_kernel_mem_cache.end()) return it->second;
    }

    uint64_t src_hash = fnv1a_64(cache_tag.data(), cache_tag.size());
    std::string disk_path;
    if (!cache_path.empty()) {
        std::stringstream ss;
        ss << cache_path << "/jit/nvrtc_raw_" << std::hex << src_hash << "_" << std::dec << sm_arch << ".nvrtc.cubin";
        disk_path = ss.str();
    }

    auto kernel = std::make_shared<NvrtcRawKernel>();
    kernel->kernel_name = kernel_name;
    kernel->raw_source = cuda_source;
    kernel->raw_options = extra_options;
    kernel->raw_include_prelude = include_prelude;
    kernel->sm_arch = sm_arch;

    if (!disk_path.empty() &&
        load_cached_image(disk_path, sm_arch, src_hash, kernel->image, kernel->is_cubin)) {
        if (!cache_key_hint.empty() && cache_key_hint.compare(0, 5, "code_") == 0)
            g_nvrtc_code_disk_hit_count.fetch_add(1, std::memory_order_relaxed);
        else
            g_nvrtc_disk_hit_count.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(g_raw_kernel_mu);
        auto& slot = g_raw_kernel_mem_cache[cache_tag];
        if (!slot) slot = kernel;
        return slot;
    }

    nvrtcProgram prog = nullptr;
    nvrtcResult rc = api.nvrtcCreateProgram(
        &prog, full_src.c_str(), "jittor_nvrtc_raw.cu", 0, nullptr, nullptr);
    if (rc != NVRTC_SUCCESS || !prog) {
        if (error_log) *error_log = "nvrtcCreateProgram failed (code=" + std::to_string(rc) + ")";
        return nullptr;
    }

    const bool emit_cubin = (api.nvrtcGetCUBINSize != nullptr && api.nvrtcGetCUBIN != nullptr);
    std::string arch_opt = std::string("--gpu-architecture=") +
        (emit_cubin ? "sm_" : "compute_") + std::to_string(sm_arch);
    std::vector<const char*> opts;
    opts.reserve(extra_options.size() + 2);
    opts.push_back(arch_opt.c_str());
    for (const auto& o : extra_options) opts.push_back(o.c_str());

    {
        GILReleaseScope gil_release;
        rc = api.nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
    }
    if (rc != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        std::string log_msg;
        if (api.nvrtcGetProgramLogSize(prog, &log_sz) == NVRTC_SUCCESS && log_sz > 1) {
            log_msg.resize(log_sz);
            api.nvrtcGetProgramLog(prog, &log_msg[0]);
        }
        api.nvrtcDestroyProgram(&prog);
        if (error_log) *error_log = log_msg.empty() ? ("nvrtcCompileProgram error " + std::to_string(rc)) : log_msg;
        return nullptr;
    }

    size_t img_sz = 0;
    if (emit_cubin) {
        rc = api.nvrtcGetCUBINSize(prog, &img_sz);
        if (rc == NVRTC_SUCCESS && img_sz > 0) {
            kernel->image.resize(img_sz);
            rc = api.nvrtcGetCUBIN(prog, kernel->image.data());
            kernel->is_cubin = true;
        }
    } else {
        rc = api.nvrtcGetPTXSize(prog, &img_sz);
        if (rc == NVRTC_SUCCESS && img_sz > 0) {
            kernel->image.resize(img_sz);
            rc = api.nvrtcGetPTX(prog, kernel->image.data());
            kernel->is_cubin = false;
        }
    }
    api.nvrtcDestroyProgram(&prog);

    if (rc != NVRTC_SUCCESS || kernel->image.empty()) {
        if (error_log) *error_log = "nvrtcGetCUBIN/PTX failed (code=" + std::to_string(rc) + ")";
        return nullptr;
    }

    if (!disk_path.empty()) {
        save_cached_image(disk_path, sm_arch, src_hash, kernel->image, kernel->is_cubin);
    }
    std::lock_guard<std::mutex> lock(g_raw_kernel_mu);
    auto& slot = g_raw_kernel_mem_cache[cache_tag];
    if (!slot) slot = kernel;
    return slot;
#else
    (void)cuda_source; (void)kernel_name; (void)extra_options; (void)cache_key_hint; (void)include_prelude; (void)target_sm_arch;
    if (error_log) *error_log = "NVRTC is only supported on Linux CUDA builds";
    return nullptr;
#endif
}

vector<int64> py_nvrtc_compile_raw_kernel(
    const string& source,
    const string& kernel_name,
    vector<string>&& options,
    bool include_prelude
) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    USER_CHECK(nvrtc_is_available()) << "NVRTC is not available on this device/build";
    std::string err_log;
    auto kernel = nvrtc_compile_raw_kernel(
        source, kernel_name, options, "", include_prelude, &err_log);
    USER_CHECK(kernel != nullptr)
        << "NVRTC compilation failed for kernel '" << kernel_name << "':\n" << err_log;
    kernel->preload_if_context_active();
    int64 id = 0;
    {
        std::lock_guard<std::mutex> lock(g_raw_kernel_mu);
        auto it_id = g_py_raw_kernel_ids.find(kernel.get());
        if (it_id != g_py_raw_kernel_ids.end()) {
            id = it_id->second;
        } else {
            id = g_next_raw_kernel_id++;
            g_py_raw_kernels.emplace(id, kernel);
            g_py_raw_kernel_ids.emplace(kernel.get(), id);
        }
    }
    return {id, static_cast<int64>(kernel->sm_arch), kernel->is_cubin ? 1 : 0};
#else
    (void)source; (void)kernel_name; (void)options; (void)include_prelude;
    USER_ERROR << "NVRTC raw kernel compilation requires Linux CUDA build";
    return {};
#endif
}

vector<uint64> py_nvrtc_raw_kernel_func(int64 handle_id, int device_id) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    std::shared_ptr<NvrtcRawKernel> kernel;
    {
        std::lock_guard<std::mutex> lock(g_raw_kernel_mu);
        auto it = g_py_raw_kernels.find(handle_id);
        USER_CHECK(it != g_py_raw_kernels.end()) << "Invalid NVRTC raw kernel handle: " << handle_id;
        kernel = it->second;
    }
    auto& api = nvrtc_api();
    int target_dev = device_id;
    if (target_dev < 0) {
        int d = current_device();
        if (d >= 0) {
            target_dev = d;
        } else {
            CUcontext cur_ctx = nullptr;
            CUdevice cur_dev = 0;
            if (api.cuCtxGetCurrent(&cur_ctx) == CUDA_SUCCESS && cur_ctx
                    && api.cuCtxGetDevice(&cur_dev) == CUDA_SUCCESS) {
                target_dev = static_cast<int>(cur_dev);
            } else {
                target_dev = 0;
            }
        }
    }
    const int target_sm = detect_device_sm_arch(target_dev);
    if (target_sm > 0 && target_sm != kernel->sm_arch && !kernel->raw_source.empty()) {
        std::string err_log;
        auto arch_kernel = nvrtc_compile_raw_kernel(
            kernel->raw_source, kernel->kernel_name, kernel->raw_options,
            "", kernel->raw_include_prelude, &err_log, target_sm);
        USER_CHECK(arch_kernel != nullptr)
            << "NVRTC compilation failed for target device " << target_dev
            << " (sm_" << target_sm << "):\n" << err_log;
        kernel = std::move(arch_kernel);
    }
    // Use thread-local CUDA driver context stack (cuCtxPushCurrent/PopCurrent)
    // so cross-device resolution never mutates Jittor's process-wide current_device().
    CUcontext target_ctx = get_or_retain_primary_ctx(target_dev);
    USER_CHECK(target_ctx != nullptr && api.cuCtxPushCurrent && api.cuCtxPopCurrent)
        << "Failed to obtain CUDA primary context for target device " << target_dev;
    USER_CHECK(api.cuCtxPushCurrent(target_ctx) == CUDA_SUCCESS)
        << "cuCtxPushCurrent failed for target device " << target_dev;
    struct CtxPopGuard {
        decltype(api.cuCtxPopCurrent) pop_fn;
        ~CtxPopGuard() {
            CUcontext popped = nullptr;
            if (pop_fn) pop_fn(&popped);
        }
    } ctx_pop_guard{api.cuCtxPopCurrent};

    CUcontext loaded_ctx = nullptr;
    CUfunction func = kernel->get_or_load_for_current_context(&loaded_ctx, true);
    USER_CHECK(func != nullptr) << "Failed to resolve NVRTC CUfunction for handle " << handle_id;
    CUdevice verify_dev = -1;
    USER_CHECK(loaded_ctx == target_ctx
               && api.cuCtxGetDevice(&verify_dev) == CUDA_SUCCESS
               && static_cast<int>(verify_dev) == target_dev)
        << "Resolved CUDA context does not match target device " << target_dev;
    return {
        reinterpret_cast<uint64>(func),
        reinterpret_cast<uint64>(loaded_ctx),
        static_cast<uint64>(target_dev),
    };
#else
    (void)handle_id; (void)device_id;
    USER_ERROR << "NVRTC raw kernel launch requires Linux CUDA build";
    return {};
#endif
}

const void* nvrtc_find_code_kernel(const char* jit_key, size_t len) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    const NvrtcCodeKernel* found = nullptr;
    if (g_nvrtc_code_kernels.find_copy(jit_key, len, found)) return found;
#else
    (void)jit_key; (void)len;
#endif
    return nullptr;
}

void nvrtc_code_op_entry(Op* op) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    auto* cop = static_cast<CodeOp*>(op);
    const auto* ck = static_cast<const NvrtcCodeKernel*>(cop->nvrtc_code_kernel);
    if (!ck) {
        JK& jk = get_jk();
        cop->do_jit_prepare(jk);
        ck = static_cast<const NvrtcCodeKernel*>(nvrtc_find_code_kernel(jk.to_cstring(), (size_t)jk.size));
        ASSERT(ck != nullptr) << "NVRTC CodeOp kernel missing for key";
        cop->nvrtc_code_kernel = ck;
    }

    if (ck->guard_expr >= 0) {
        int64_t gv = ck->pool.eval(ck->guard_expr, cop);
        if (ck->guard_gt_zero ? (gv <= 0) : (gv == 0)) return;
    }

    auto eval_dim = [&](int expr_idx) -> unsigned int {
        if (expr_idx < 0) return 1u;
        int64_t v = ck->pool.eval(expr_idx, cop);
        return v <= 0 ? 0u : static_cast<unsigned int>(v);
    };
    unsigned int gx = eval_dim(ck->grid_plan.x);
    unsigned int gy = eval_dim(ck->grid_plan.y);
    unsigned int gz = eval_dim(ck->grid_plan.z);
    if (gx == 0 || gy == 0 || gz == 0) return;

    unsigned int bx = eval_dim(ck->block_plan.x);
    unsigned int by = eval_dim(ck->block_plan.y);
    unsigned int bz = eval_dim(ck->block_plan.z);
    USER_CHECK(bx > 0 && by > 0 && bz > 0) << "NVRTC CodeOp invalid block dims";
    unsigned int smem = ck->smem_expr >= 0 ? static_cast<unsigned int>(std::max<int64_t>(0, ck->pool.eval(ck->smem_expr, cop))) : 0u;

    // Pack pointers, shapes (when !flat), and extra scalar/pointer arguments.
    // @ARGS signature: (in{i}_p, in{i}_shape{j}..., out{i}_p, out{i}_shape{j}..., int __tmp [, extra...])
    // Flat signature:  (extra_args... in exact declaration order)
    void* ptr_buf[64];
    int32_t shape_buf32[128];
    int64_t shape_buf64[128];
    float f32_buf[NvrtcCodeKernel::max_extra_args];
    double f64_buf[NvrtcCodeKernel::max_extra_args];
    int32_t i32_buf[NvrtcCodeKernel::max_extra_args];
    int64_t i64_buf[NvrtcCodeKernel::max_extra_args];
    uint32_t u32_buf[NvrtcCodeKernel::max_extra_args];
    uint64_t u64_buf[NvrtcCodeKernel::max_extra_args];
    void* params[256];
    int ptr_i = 0, shp_i = 0, pi = 0;
    int f32_i = 0, f64_i = 0, i32_i = 0, i64_i = 0, u32_i = 0, u64_i = 0;
    int tmp_arg = 0;

    if (!ck->flat) {
        for (int i = 0; i < ck->n_in; ++i) {
            Var* v = cop->_inputs[i];
            ptr_buf[ptr_i] = v->mem_ptr;
            params[pi++] = &ptr_buf[ptr_i++];
            for (int j = 0; j < ck->in_dims[i]; ++j) {
                if (ck->use_int64) {
                    shape_buf64[shp_i] = static_cast<int64_t>(v->shape[j]);
                    params[pi++] = &shape_buf64[shp_i++];
                } else {
                    shape_buf32[shp_i] = static_cast<int32_t>(v->shape[j]);
                    params[pi++] = &shape_buf32[shp_i++];
                }
            }
        }
        for (int i = 0; i < ck->n_out; ++i) {
            Var* v = cop->_outputs[i];
            ptr_buf[ptr_i] = v->mem_ptr;
            params[pi++] = &ptr_buf[ptr_i++];
            for (int j = 0; j < ck->out_dims[i]; ++j) {
                if (ck->use_int64) {
                    shape_buf64[shp_i] = static_cast<int64_t>(v->shape[j]);
                    params[pi++] = &shape_buf64[shp_i++];
                } else {
                    shape_buf32[shp_i] = static_cast<int32_t>(v->shape[j]);
                    params[pi++] = &shape_buf32[shp_i++];
                }
            }
        }
        params[pi++] = &tmp_arg;
    }

    auto pack_typed_double = [&](NvrtcCodeScalarType st, double v) {
        switch (st) {
            case NvrtcCodeScalarType::kFloat32:
                f32_buf[f32_i] = static_cast<float>(v);
                params[pi++] = &f32_buf[f32_i++];
                break;
            case NvrtcCodeScalarType::kFloat64:
                f64_buf[f64_i] = v;
                params[pi++] = &f64_buf[f64_i++];
                break;
            case NvrtcCodeScalarType::kInt32:
                i32_buf[i32_i] = static_cast<int32_t>(v);
                params[pi++] = &i32_buf[i32_i++];
                break;
            case NvrtcCodeScalarType::kInt64:
                i64_buf[i64_i] = static_cast<int64_t>(v);
                params[pi++] = &i64_buf[i64_i++];
                break;
            case NvrtcCodeScalarType::kUInt32:
                u32_buf[u32_i] = static_cast<uint32_t>(v);
                params[pi++] = &u32_buf[u32_i++];
                break;
            case NvrtcCodeScalarType::kUInt64:
                u64_buf[u64_i] = static_cast<uint64_t>(v);
                params[pi++] = &u64_buf[u64_i++];
                break;
            case NvrtcCodeScalarType::kIndex:
                if (ck->use_int64) {
                    i64_buf[i64_i] = static_cast<int64_t>(v);
                    params[pi++] = &i64_buf[i64_i++];
                } else {
                    i32_buf[i32_i] = static_cast<int32_t>(v);
                    params[pi++] = &i32_buf[i32_i++];
                }
                break;
        }
    };
    auto pack_typed_int64 = [&](NvrtcCodeScalarType st, int64_t v) {
        switch (st) {
            case NvrtcCodeScalarType::kFloat32:
                f32_buf[f32_i] = static_cast<float>(v);
                params[pi++] = &f32_buf[f32_i++];
                break;
            case NvrtcCodeScalarType::kFloat64:
                f64_buf[f64_i] = static_cast<double>(v);
                params[pi++] = &f64_buf[f64_i++];
                break;
            case NvrtcCodeScalarType::kInt32:
                i32_buf[i32_i] = static_cast<int32_t>(v);
                params[pi++] = &i32_buf[i32_i++];
                break;
            case NvrtcCodeScalarType::kInt64:
                i64_buf[i64_i] = v;
                params[pi++] = &i64_buf[i64_i++];
                break;
            case NvrtcCodeScalarType::kUInt32:
                u32_buf[u32_i] = static_cast<uint32_t>(v);
                params[pi++] = &u32_buf[u32_i++];
                break;
            case NvrtcCodeScalarType::kUInt64:
                u64_buf[u64_i] = static_cast<uint64_t>(v);
                params[pi++] = &u64_buf[u64_i++];
                break;
            case NvrtcCodeScalarType::kIndex:
                if (ck->use_int64) {
                    i64_buf[i64_i] = v;
                    params[pi++] = &i64_buf[i64_i++];
                } else {
                    i32_buf[i32_i] = static_cast<int32_t>(v);
                    params[pi++] = &i32_buf[i32_i++];
                }
                break;
        }
    };

    for (const auto& arg : ck->extra_args) {
        switch (arg.kind) {
            case NvrtcCodeExtraArg::kInputPtr:
                ptr_buf[ptr_i] = cop->_inputs[arg.idx]->mem_ptr;
                params[pi++] = &ptr_buf[ptr_i++];
                break;
            case NvrtcCodeExtraArg::kOutputPtr:
                ptr_buf[ptr_i] = cop->_outputs[arg.idx]->mem_ptr;
                params[pi++] = &ptr_buf[ptr_i++];
                break;
            case NvrtcCodeExtraArg::kScalarArg:
                USER_CHECK(arg.idx >= 0 && static_cast<size_t>(arg.idx) < cop->scalar_args.size())
                    << "NVRTC CodeOp scalar_args index " << arg.idx
                    << " out of range (size=" << cop->scalar_args.size() << ")";
                pack_typed_double(arg.scalar_type, cop->scalar_args[arg.idx]);
                break;
            case NvrtcCodeExtraArg::kLaunchExpr:
                pack_typed_int64(arg.scalar_type, ck->pool.eval(arg.idx, cop));
                break;
            case NvrtcCodeExtraArg::kDataFloat: {
                const auto& data = cop->effective_data();
                auto it = data.find(arg.key);
                // Match DataMap::operator[] for absent keys.
                f32_buf[f32_i] = it == data.end() ? 0.f : static_cast<float>(it->second);
                params[pi++] = &f32_buf[f32_i++];
                break;
            }
        }
    }

    int dev = current_device();
    auto& api = nvrtc_api();
    CUcontext cur_ctx = nullptr;
    CUfunction func = nullptr;
    if (api.cuCtxGetCurrent(&cur_ctx) == CUDA_SUCCESS && cur_ctx
            && ck->fast_ctx.load(std::memory_order_acquire) == cur_ctx) {
        func = ck->fast_fn;
    }
    if (!func) {
        int cur_sm = detect_sm_arch();
        std::shared_ptr<NvrtcRawKernel> raw_k = ck->raw;
        if (cur_sm > 0 && cur_sm != raw_k->sm_arch) {
            std::shared_ptr<NvrtcRawKernel> cached_sm;
            bool sm_failed = false;
            jit_op_entry_t nvcc_entry = nullptr;
            {
                std::lock_guard<std::mutex> lock(ck->arch_mu);
                auto it = ck->arch_kernels.find(cur_sm);
                if (it != ck->arch_kernels.end()) {
                    cached_sm = it->second;
                } else if (ck->failed_sms.count(cur_sm)) {
                    sm_failed = true;
                    nvcc_entry = ck->nvcc_fallback;
                }
            }
            auto run_nvcc_fallback = [&](bool mark_sm_failed) {
                if (!nvcc_entry) {
                    struct SkipNvrtcGuard {
                        bool prev;
                        SkipNvrtcGuard() : prev(g_nvrtc_skip_code_compile) { g_nvrtc_skip_code_compile = true; }
                        ~SkipNvrtcGuard() { g_nvrtc_skip_code_compile = prev; }
                    } skip_guard;
                    jit_op_entry_t compiled = OpCompiler::do_compile(op);
                    std::lock_guard<std::mutex> lock(ck->arch_mu);
                    if (!ck->nvcc_fallback) ck->nvcc_fallback = compiled;
                    nvcc_entry = ck->nvcc_fallback;
                }
                nvcc_entry(op);
                if (mark_sm_failed) {
                    std::lock_guard<std::mutex> lock(ck->arch_mu);
                    ck->failed_sms.insert(cur_sm);
                }
            };
            if (sm_failed) {
                run_nvcc_fallback(false);
                return;
            }
            if (!cached_sm) {
                std::string err_log;
                cached_sm = nvrtc_compile_raw_kernel(
                    ck->final_src, "jittor_code_nvrtc_k", ck->compile_opts,
                    ck->cache_key_hint, true, &err_log, cur_sm);
                if (!cached_sm) {
                    g_nvrtc_code_fallback_count.fetch_add(1, std::memory_order_relaxed);
                    record_nvrtc_code_fallback("NVRTC compile failed: " + trim_nvrtc_log(err_log));
                    {
                        std::lock_guard<std::mutex> lock(ck->arch_mu);
                        nvcc_entry = ck->nvcc_fallback;
                    }
                    run_nvcc_fallback(true);
                    return;
                }
                std::lock_guard<std::mutex> lock(ck->arch_mu);
                auto& slot = ck->arch_kernels[cur_sm];
                if (!slot) slot = cached_sm;
                else cached_sm = slot;
            }
            raw_k = std::move(cached_sm);
        }
        CUcontext loaded_ctx = nullptr;
        func = raw_k->get_or_load_for_current_context(&loaded_ctx);
        if (!func) return; // Capture refused as retryable
        if (loaded_ctx && !ck->fast_ctx.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(ck->arch_mu);
            if (!ck->fast_ctx.load(std::memory_order_relaxed)) {
                ck->fast_fn = func;
                ck->fast_ctx.store(loaded_ctx, std::memory_order_release);
            }
        }
    }
    CUstream stream = reinterpret_cast<CUstream>(
        backend_stream({BackendId::Cuda, dev >= 0 ? dev : 0}, BackendStreamKind::Compute).handle);
    CUresult rc = api.cuLaunchKernel(func, gx, gy, gz, bx, by, bz, smem, stream, params, nullptr);
    if (rc != CUDA_SUCCESS) {
        const char* err = "unknown";
        if (api.cuGetErrorString) api.cuGetErrorString(rc, &err);
        LOGf << "cuLaunchKernel failed for NVRTC CodeOp (code=" >> rc << "):" << err >> take_device_index_fault();
    }
    g_nvrtc_code_launch_count.fetch_add(1, std::memory_order_relaxed);
#else
    (void)op;
    LOGf << "nvrtc_code_op_entry called without CUDA NVRTC support";
#endif
}

static constexpr char kCodeBodyMark[] = "__JT_NVRTC_CODE_BODY_9F2A__";

// The macro template emits rank-specific #defines even for a flat kernel.
// Inspect the expanded body (including user headers), so e.g. @ARGS_DEF
// still contributes its exact parameter list to the raw kernel cache key.
static void trim_code_defines(std::string& device) {
    const auto mark = device.find(kCodeBodyMark);
    if (mark == std::string::npos) return;
    device.erase(mark, sizeof(kCodeBodyMark) - 1);
    // Keep all definitions for macro users, preprocessing directives,
    // line splicing, or code that can observe the prefix's line count.
    for (const char* token : {"_stride", "out_", "ARGS", "PRECALC", "#",
                              "%:", "??", "\\", "LINE", "assert"}) {
        if (device.find(token, mark) != std::string::npos) return;
    }
    // @alias also rewrites the bare identifier 'out', independent of rank.
    device.replace(0, mark, "#define out out0\n");
}

JIT_TEST(nvrtc_code_rank_defines) {
    auto source = [](int rank, const std::string& body) {
        std::string device = OpCompiler::precompile(
            {{"out0_dim", std::to_string(rank)}, {"out0_type", "float"}},
            std::string("@alias(out, out0)\n") + kCodeBodyMark + body);
        trim_code_defines(device);
        return device;
    };
    const std::string flat = "out[i] = x[i] * a;";
    ASSERT(source(0, flat) == "#define out out0\n" + flat);
    ASSERT(source(0, flat) == source(2, flat));
    ASSERT(source(1, flat) != source(1, "out[i] = -x[i];"));
    ASSERT(source(1, "int n = @out0_dim;") != source(2, "int n = @out0_dim;"));
    for (const char* body : {"out_dim", "out_shape0", "out0_stride0", "ARGS_DEF",
                             "PRECALC", "__LINE__", "#define CAT(x,y) x##y\n"}) {
        ASSERT(source(1, body) != source(2, body));
    }
}

vector<string> shsplit(const string& command);

// The flat path replaces an NVCC launch. Only use its fixed NVRTC options
// for the standard startup flags. In particular, "backend" preserves NVCC's
// --use_fast_math (including FTZ), unlike an empty NVRTC option list.
static bool flat_code_math_supported(const std::string& policy, const std::string& flags) {
    if (policy == "backend") return false;
    bool fast_math = false;
    for (const auto& token : shsplit(flags)) {
        if (token == "--use_fast_math") {
            fast_math = true;
            continue;
        }
        // Also reject short spellings, separate values and option files.
        for (const char* option : {"-ftz", "-fmad", "-prec-div", "-prec-sqrt",
                                   "-use_fast_math", "-options-file", "-optf"}) {
            if (token.find(option) != std::string::npos) return false;
        }
    }
    return policy == "strict" || fast_math;
}

JIT_TEST(nvrtc_flat_math_flags) {
    const std::string startup = " -O2 --use_fast_math ";
    ASSERT(flat_code_math_supported("strict", startup));
    ASSERT(flat_code_math_supported("fast", startup));
    ASSERT(!flat_code_math_supported("backend", startup));
    ASSERT(!flat_code_math_supported("fast", "-O2"));
    for (const char* extra : {"--ftz=true", "-ftz false", "--fmad=false",
                             "-prec-div=true", "--prec-sqrt=false", "-use_fast_math",
                             "--options-file=custom.flags", "-optf custom.flags"}) {
        ASSERT(!flat_code_math_supported("strict", startup + extra));
        ASSERT(!flat_code_math_supported("fast", startup + extra));
    }
}

JIT_TEST(nvrtc_find_host_body_offset) {
    // Leading comments + CRLF + braces inside strings/chars/raw-strings/comments
    const std::string s1 =
        "// leading comment\r\n"
        "/* block { comment } */\r\n"
        "static __device__ float sq(float x) {\r\n"
        "    const char* a = \"}}}\"; char b = '}'; int n = 1'000;\r\n"
        "    const char* r = R\"tag( } { )tag\";\r\n"
        "    /* } */ // {\r\n"
        "    return x * x;\r\n"
        "}\r\n"
        "inline __device__ float add1(float x) { return x + 1.0f; }\r\n"
        "extern \"C\" __global__ void k(float* y) { y[0] = sq(add1(1.0f)); }\r\n"
        "k<<<1, 1>>>(out0_p);\r\n";
    size_t off1 = nvrtc_find_host_body_offset(s1);
    ASSERT(s1.substr(off1).find("k<<<1, 1>>>(out0_p);") != std::string::npos);
    ASSERT(s1.substr(0, off1).find("extern \"C\" __global__") != std::string::npos);
    ASSERT(s1.substr(0, off1).find("k<<<") == std::string::npos);

    // Host static variable must NOT be lifted
    const std::string s2 = "static int n = in0_shape0;\nk<<<1, 1>>>(@ARGS);";
    ASSERT(nvrtc_find_host_body_offset(s2) == 0);
}

static bool nvrtc_analyze_code_source(
    const std::string& cuda_header,
    const std::string& cuda_src,
    const std::vector<int>& in_dims,
    const std::vector<std::string>& in_dtypes,
    const std::vector<int>& out_dims,
    const std::vector<std::string>& out_dtypes,
    NvrtcCodePlan& plan,
    std::string& reason,
    bool check_math_policy,
    const std::string& math_policy,
    const std::string& nvcc_flags_str
) {
    if (in_dims.size() != in_dtypes.size() || out_dims.size() != out_dtypes.size()) {
        reason = "mismatched dims and dtypes counts";
        return false;
    }
    if (in_dims.size() > 24 || out_dims.size() > 16 || out_dims.empty()) {
        reason = "input/output count exceeds auto-NVRTC limits";
        return false;
    }

    std::vector<const char*> in_types, out_types;
    in_types.reserve(in_dims.size());
    out_types.reserve(out_dims.size());
    int total_dims = 0;
    for (size_t i = 0; i < in_dims.size(); ++i) {
        if (in_dims[i] < 0 || in_dims[i] > 8) {
            reason = "dynamic shape or unsupported rank (>8)";
            return false;
        }
        const char* dt = nvrtc_code_dtype_name_from_str(in_dtypes[i]);
        if (!dt) {
            reason = "unsupported input/output dtype '" + in_dtypes[i] + "'";
            return false;
        }
        in_types.push_back(dt);
        total_dims += in_dims[i];
    }
    for (size_t i = 0; i < out_dims.size(); ++i) {
        if (out_dims[i] < 0 || out_dims[i] > 8) {
            reason = "dynamic shape or unsupported rank (>8)";
            return false;
        }
        const char* dt = nvrtc_code_dtype_name_from_str(out_dtypes[i]);
        if (!dt) {
            reason = "unsupported input/output dtype '" + out_dtypes[i] + "'";
            return false;
        }
        out_types.push_back(dt);
        total_dims += out_dims[i];
    }
    if (total_dims > 120) {
        reason = "input/output count exceeds auto-NVRTC limits";
        return false;
    }
    if (cuda_src.empty()) {
        reason = "CUDA source is empty";
        return false;
    }

    const std::string hdr_nocomment = strip_cpp_comments(cuda_header);
    const std::string src_nocomment = strip_cpp_comments(cuda_src);
    if (const char* pat = find_disallowed_code_op_construct(hdr_nocomment)) {
        reason = std::string("source contains disallowed construct '") + pat + "'";
        return false;
    }
    if (const char* pat = find_disallowed_code_op_construct(src_nocomment)) {
        reason = std::string("source contains disallowed construct '") + pat + "'";
        return false;
    }

    const bool flat = src_nocomment.find("@ARGS_DEF") == std::string::npos &&
                      hdr_nocomment.find("@ARGS_DEF") == std::string::npos;
    const bool uses_data_flat = flat && src_nocomment.find("data[\"") != std::string::npos;
    if (flat) {
        if (uses_data_flat) {
            bool flat_ok = cuda_header.empty()
                && out_types.size() == 1
                && std::strcmp(out_types[0], "float32") == 0
                && src_nocomment.find("out0->num") != std::string::npos
                && src_nocomment.find_first_of("#@") == std::string::npos;
            if (flat_ok) {
                for (const char* dt : in_types) {
                    if (std::strcmp(dt, "float32") != 0) {
                        flat_ok = false;
                        break;
                    }
                }
            }
            if (!flat_ok) {
                reason = "flat path requires empty header, single float32 output, float32 inputs, out0->num, and data[...]";
                return false;
            }
        } else {
            // Flat kernels cannot use @ macros in cuda_src, nor non-@alias macros in cuda_header.
            // Allow @alias(...) in cuda_header so CodeOp::grad() auto-injected @alias(dout, ...)
            // headers qualify seamlessly for Auto-NVRTC.
            bool has_disallowed_at = (src_nocomment.find('@') != std::string::npos);
            if (!has_disallowed_at) {
                for (size_t pos = hdr_nocomment.find('@'); pos != std::string::npos;
                        pos = hdr_nocomment.find('@', pos + 1)) {
                    if (hdr_nocomment.compare(pos, 7, "@alias(") != 0) {
                        has_disallowed_at = true;
                        break;
                    }
                }
            }
            if (has_disallowed_at) {
                reason = "flat kernel cannot use @ macros without @ARGS_DEF";
                return false;
            }
        }
    } else if (!has_standalone_token(src_nocomment, "@ARGS")) {
        reason = "cuda_src defines @ARGS_DEF but does not pass @ARGS";
        return false;
    }

    // Split src into lifted device definitions and host launch snippet.
    const size_t split = nvrtc_find_host_body_offset(cuda_src);
    std::string lifted_device = cuda_header + "\n" + cuda_src.substr(0, split);
    std::string launch_raw = cuda_src.substr(split);

    // Build macro defs matching code_op.cc and run Jittor's own OpCompiler::precompile.
    unordered_map<string, string> defs;
    defs["IN_SIZE"] = S(in_dims.size());
    defs["OUT_SIZE"] = S(out_dims.size());
    for (size_t i = 0; i < in_dims.size(); ++i) {
        defs["in" + S(i) + "_dim"] = S(in_dims[i]);
        defs["in" + S(i) + "_type"] = in_types[i];
    }
    for (size_t i = 0; i < out_dims.size(); ++i) {
        defs["out" + S(i) + "_dim"] = S(out_dims[i]);
        defs["out" + S(i) + "_type"] = out_types[i];
    }

    static const char* kSplitMark = "\n__JT_NVRTC_CODE_SPLIT_9F2A__\n";
    static const char* kArgsMark = "\n__JT_NVRTC_ARGS_REF_9F2A__\n";
    static const char* kArgsDefMark = "\n__JT_NVRTC_ARGS_DEF_9F2A__\n";
    std::string macro_tpl = R"JTMACRO(
@for(i, 0, IN_SIZE,
    @if(in@i@@_dim>0,@define(in@i@@_stride@{in@i@@_dim-1},1))
)
@for(i, 0, OUT_SIZE,
    @if(out@i@@_dim>0,@define(out@i@@_stride@{out@i@@_dim-1},1))
)
@define(ARGS_DEF, @for(i, 0, IN_SIZE, @( in@i@@_type* __restrict__ in@i@@_p, @for(j, 0, in@i@@_dim, @(index_t in@i@@_shape@j,)))) @for(i, 0, OUT_SIZE, @( out@i@@_type* __restrict__ out@i@@_p, @for(j, 0, out@i@@_dim, @(index_t out@i@@_shape@j,)))) int __tmp)
@define(ARGS, @for(i, 0, IN_SIZE, @( in@i@@_p, @for(j, 0, in@i@@_dim, @(in@i@@_shape@j,)))) @for(i, 0, OUT_SIZE, @( out@i@@_p, @for(j, 0, out@i@@_dim, @(out@i@@_shape@j,)))) 0)
@define(PRECALC, @for(i, 0, IN_SIZE, @for(j, in@i@@_dim-2, -1, -1, auto in@i@@_stride@j = in@i@@_stride@{j+1} * in@i@@_shape@{j+1};)) @for(i, 0, OUT_SIZE, @for(j, out@i@@_dim-2, -1, -1, auto out@i@@_stride@j = out@i@@_stride@{j+1} * out@i@@_shape@{j+1};)))
@alias(out, out0)
)JTMACRO";
    macro_tpl += kCodeBodyMark;
    macro_tpl += lifted_device + kSplitMark + launch_raw + kArgsMark + "@ARGS" + kArgsDefMark + "@ARGS_DEF";

    std::string expanded;
    try {
        expanded = OpCompiler::precompile(defs, macro_tpl);
    } catch (const std::exception& e) {
        reason = std::string("macro precompilation failed: ") + e.what();
        return false;
    } catch (...) {
        reason = "macro precompilation failed";
        return false;
    }
    size_t p_split = expanded.find(kSplitMark);
    size_t p_args = expanded.find(kArgsMark);
    size_t p_args_def = expanded.find(kArgsDefMark);
    if (p_split == std::string::npos || p_args == std::string::npos || p_args_def == std::string::npos) {
        reason = "macro precompilation failed";
        return false;
    }

    std::string exp_device = expanded.substr(0, p_split);
    // strip_cpp_comments preserves string literals (e.g. flat launch data["..."]) and strips #line directives.
    size_t launch_start = p_split + std::strlen(kSplitMark);
    std::string exp_launch = strip_cpp_comments(
        flat ? launch_raw : expanded.substr(launch_start, p_args - launch_start));
    std::string exp_args_str = expanded.substr(p_args + std::strlen(kArgsMark),
                                               p_args_def - (p_args + std::strlen(kArgsMark)));
    std::string exp_args_def_str = expanded.substr(p_args_def + std::strlen(kArgsDefMark));

    plan = NvrtcCodePlan{};
    plan.n_in = static_cast<int>(in_dims.size());
    plan.n_out = static_cast<int>(out_dims.size());
    plan.flat = flat;
    plan.in_dims = in_dims;
    plan.out_dims = out_dims;

    // Parse optional leading scalar_args bindings and simple host local integer bindings.
    size_t l_pos = 0;
    std::unordered_map<std::string, HostScalarBinding> scalar_bindings;
    std::unordered_map<std::string, HostLocalInt> local_ints;
    if (!parse_leading_host_decls(
            exp_launch, l_pos, plan, in_dims, out_dims, scalar_bindings, local_ints)) {
        reason = "host launch snippet is not a single <<<grid, block[, smem]>>> launch statement";
        return false;
    }
    if (!parse_optional_launch_guard(
            exp_launch, l_pos, plan, in_dims, out_dims, local_ints, scalar_bindings)) {
        reason = "host launch snippet is not a single <<<grid, block[, smem]>>> launch statement";
        return false;
    }

    // Parse single launch statement: <kname><<<grid, block[, smem]>>>(<args>);
    auto skip_launch_ws = [&]() {
        while (l_pos < exp_launch.size() && std::isspace(static_cast<unsigned char>(exp_launch[l_pos])))
            ++l_pos;
    };
    skip_launch_ws();
    size_t k_start = l_pos;
    while (l_pos < exp_launch.size() && (std::isalnum(static_cast<unsigned char>(exp_launch[l_pos])) || exp_launch[l_pos] == '_'))
        ++l_pos;
    std::string kname = exp_launch.substr(k_start, l_pos - k_start);
    if (kname.empty()) {
        reason = "host launch snippet is not a single <<<grid, block[, smem]>>> launch statement";
        return false;
    }
    skip_launch_ws();
    if (exp_launch.compare(l_pos, 3, "<<<") != 0) {
        reason = "host launch snippet is not a single <<<grid, block[, smem]>>> launch statement";
        return false;
    }
    l_pos += 3;
    size_t cfg_end = exp_launch.find(">>>", l_pos);
    if (cfg_end == std::string::npos) {
        reason = "host launch snippet is not a single <<<grid, block[, smem]>>> launch statement";
        return false;
    }
    std::string cfg_str = exp_launch.substr(l_pos, cfg_end - l_pos);
    l_pos = cfg_end + 3;
    skip_launch_ws();
    if (l_pos >= exp_launch.size() || exp_launch[l_pos] != '(') {
        reason = "host launch snippet is not a single <<<grid, block[, smem]>>> launch statement";
        return false;
    }
    ++l_pos;
    int depth = 1;
    size_t a_start = l_pos;
    while (l_pos < exp_launch.size() && depth > 0) {
        if (exp_launch[l_pos] == '"' || exp_launch[l_pos] == '\'') {
            size_t next = l_pos;
            if (skip_string_char_or_number(exp_launch, next)) {
                l_pos = next;
                continue;
            }
        }
        if (exp_launch[l_pos] == '(') ++depth;
        else if (exp_launch[l_pos] == ')') --depth;
        if (depth > 0) ++l_pos;
    }
    if (depth != 0) {
        reason = "host launch snippet is not a single <<<grid, block[, smem]>>> launch statement";
        return false;
    }
    auto args = exp_launch.substr(a_start, l_pos - a_start);
    ++l_pos; // skip ')'

    // Trailing text after launch may only contain ';', whitespace, and optional CHECK(0 == cudaGetLastError());
    std::string tail_norm = normalize_ws(exp_launch.substr(l_pos));
    auto strip_tail_stmt = [&](const char* stmt) {
        size_t sl = std::strlen(stmt);
        while (tail_norm.compare(0, sl, stmt) == 0) tail_norm.erase(0, sl);
    };
    while (!tail_norm.empty()) {
        size_t before = tail_norm.size();
        strip_tail_stmt(";");
        strip_tail_stmt("CHECK(0==cudaGetLastError());");
        strip_tail_stmt("CHECK(cudaGetLastError()==0);");
        strip_tail_stmt("CHECK(cudaGetLastError()==cudaSuccess);");
        strip_tail_stmt("cudaGetLastError();");
        if (tail_norm.size() == before) {
            reason = "unsupported trailing statements after kernel launch";
            return false;
        }
    }

    // Locate the __global__ kernel definition so we can verify ABI parameter types in lockstep.
    trim_code_defines(exp_device);
    GlobalKernelDefInfo def_info;
    if (!find_global_kernel_def(exp_device, kname, def_info)) {
        reason = "could not locate matching __global__ kernel definition '" + kname + "'";
        return false;
    }

    std::vector<std::string> def_parts, call_parts;
    if (!split_top_level_commas(def_info.params_str, def_parts)
            || !split_top_level_commas(args, call_parts)
            || def_parts.size() != call_parts.size()) {
        reason = "launch arguments do not match @ARGS (or supported flat float signature)";
        return false;
    }

    if (flat) {
        if (def_parts.empty() || def_parts.size() > NvrtcCodePlan::max_extra_args) {
            reason = "launch arguments do not match @ARGS (or supported flat float signature)";
            return false;
        }
        bool saw_output_ptr = false;
        bool saw_data_float = false;
        for (size_t i = 0; i < call_parts.size(); ++i) {
            bool is_out_ptr = false;
            int io_idx = -1;
            if (parse_io_ptr_call_arg(call_parts[i], plan.n_in, plan.n_out, is_out_ptr, io_idx)) {
                const std::string alias1 = (is_out_ptr ? "out" : "in") + std::to_string(io_idx) + "_type";
                const std::string alias2 = (is_out_ptr && io_idx == 0) ? "out_type" : "";
                const char* canon = is_out_ptr ? out_types[io_idx] : in_types[io_idx];
                if (!parse_kernel_ptr_param(def_parts[i], !is_out_ptr, alias1, alias2, canon)) {
                    reason = "launch argument pointer type does not match kernel parameter type";
                    return false;
                }
                NvrtcCodeExtraArg ea;
                ea.kind = is_out_ptr ? NvrtcCodeExtraArg::kOutputPtr : NvrtcCodeExtraArg::kInputPtr;
                ea.idx = io_idx;
                plan.extra_args.push_back(std::move(ea));
                if (is_out_ptr) saw_output_ptr = true;
                continue;
            }
            if (uses_data_flat) {
                std::string data_key;
                if (parse_data_float_key_call_arg(call_parts[i], data_key)) {
                    NvrtcCodeScalarType def_st;
                    if (!parse_kernel_scalar_param(def_parts[i], def_st)
                            || def_st != NvrtcCodeScalarType::kFloat32) {
                        reason = "launch argument type does not match kernel parameter type";
                        return false;
                    }
                    NvrtcCodeExtraArg ea;
                    ea.kind = NvrtcCodeExtraArg::kDataFloat;
                    ea.scalar_type = NvrtcCodeScalarType::kFloat32;
                    ea.key = std::move(data_key);
                    plan.extra_args.push_back(std::move(ea));
                    saw_data_float = true;
                    continue;
                }
            }
            NvrtcCodeScalarType def_st;
            NvrtcCodeExtraArg ea;
            if (!parse_kernel_scalar_param(def_parts[i], def_st)
                    || !parse_call_scalar_arg(call_parts[i], scalar_bindings, local_ints,
                                              plan.pool, plan.n_in, plan.n_out,
                                              in_dims, out_dims, ea)) {
                reason = "launch arguments do not match @ARGS (or supported flat float signature)";
                return false;
            }
            if (ea.scalar_type != def_st) {
                reason = "launch argument type does not match kernel parameter type";
                return false;
            }
            plan.extra_args.push_back(std::move(ea));
        }
        if (!saw_output_ptr || (uses_data_flat && !saw_data_float)) {
            reason = "launch arguments do not match @ARGS (or supported flat float signature)";
            return false;
        }
        plan.in_dims.assign(plan.n_in, 0);
        plan.out_dims.assign(plan.n_out, 0);
    } else {
        std::vector<std::string> base_call_parts, base_def_parts;
        if (!split_top_level_commas(exp_args_str, base_call_parts)
                || !split_top_level_commas(exp_args_def_str, base_def_parts)
                || base_call_parts.size() != base_def_parts.size()
                || call_parts.size() < base_call_parts.size()
                || call_parts.size() - base_call_parts.size() > NvrtcCodePlan::max_extra_args) {
            reason = "launch arguments do not match @ARGS (or supported flat float signature)";
            return false;
        }
        const size_t base_n = base_call_parts.size();
        for (size_t i = 0; i < base_n; ++i) {
            if (normalize_ws(call_parts[i]) != normalize_ws(base_call_parts[i])
                    || normalize_ws(strip_cpp_comments(def_parts[i])) != normalize_ws(base_def_parts[i])) {
                reason = "launch arguments do not match @ARGS (or supported flat float signature)";
                return false;
            }
        }
        for (size_t i = base_n; i < call_parts.size(); ++i) {
            NvrtcCodeScalarType def_st;
            NvrtcCodeExtraArg ea;
            if (!parse_kernel_scalar_param(def_parts[i], def_st)
                    || !parse_call_scalar_arg(call_parts[i], scalar_bindings, local_ints,
                                              plan.pool, plan.n_in, plan.n_out,
                                              in_dims, out_dims, ea)) {
                reason = "launch arguments do not match @ARGS (or supported flat float signature)";
                return false;
            }
            if (ea.scalar_type != def_st) {
                reason = "launch argument type does not match kernel parameter type";
                return false;
            }
            plan.extra_args.push_back(std::move(ea));
        }
    }

    // Parse <<<grid, block[, smem]>>>
    std::vector<std::string> cfg_parts;
    if (!split_top_level_commas(cfg_str, cfg_parts) || cfg_parts.size() < 2 || cfg_parts.size() > 3) {
        reason = "could not parse grid/block/smem launch dimensions";
        return false;
    }

    {
        LaunchExprParser gp{
            cfg_parts[0], 0, plan.pool, plan.n_in, plan.n_out, in_dims, out_dims,
            &local_ints, &scalar_bindings, nullptr, false
        };
        if (!gp.parse_dim3(plan.grid_plan)) {
            reason = "could not parse grid/block/smem launch dimensions";
            return false;
        }
    }
    {
        LaunchExprParser bp{
            cfg_parts[1], 0, plan.pool, plan.n_in, plan.n_out, in_dims, out_dims,
            &local_ints, &scalar_bindings, nullptr, false
        };
        if (!bp.parse_dim3(plan.block_plan)) {
            reason = "could not parse grid/block/smem launch dimensions";
            return false;
        }
    }
    if (cfg_parts.size() == 3) {
        LaunchExprParser sp{
            cfg_parts[2], 0, plan.pool, plan.n_in, plan.n_out, in_dims, out_dims,
            &local_ints, &scalar_bindings, nullptr, false
        };
        plan.smem_expr = sp.parse_expr();
        sp.skip_ws();
        if (plan.smem_expr < 0 || sp.pos != cfg_parts[2].size()) {
            reason = "could not parse grid/block/smem launch dimensions";
            return false;
        }
    }

    if (!rewrite_global_kernel_name(exp_device, kname)) {
        reason = "could not locate matching __global__ kernel definition '" + kname + "'";
        return false;
    }

    if (check_math_policy && flat && (!flat_code_math_supported(math_policy, nvcc_flags_str)
            || std::getenv("NVCC_PREPEND_FLAGS") || std::getenv("NVCC_APPEND_FLAGS"))) {
        reason = "math policy or NVCC flags incompatible with flat NVRTC path";
        return false;
    }

    // Assemble final NVRTC device source with input/output type typedefs.
    std::stringstream final_src;
    for (size_t i = 0; i < in_types.size(); ++i)
        final_src << "typedef " << in_types[i] << " in" << i << "_type;\n";
    for (size_t i = 0; i < out_types.size(); ++i)
        final_src << "typedef " << out_types[i] << " out" << i << "_type;\n";
    final_src << exp_device << "\n";
    plan.final_src = final_src.str();
    plan.kernel_name = std::move(kname);
    reason.clear();
    return true;
}

JIT_TEST(nvrtc_code_scalars_and_locals) {
    auto analyze = [](const std::string& src, NvrtcCodePlan& plan, std::string& reason) {
        return nvrtc_analyze_code_source(
            "", src, {1}, {"float32"}, {1}, {"float32"},
            plan, reason, /*check_math_policy=*/true, "strict", "");
    };

    // 1. compile_code scalar_args + @ARGS with mixed float/double/int32/int64 casts
    {
        const std::string src = R"(
            __global__ static void sc_args_k(@ARGS_DEF, float a, double b, int c, int64_t d) {
                @PRECALC
                int i = threadIdx.x + blockIdx.x * blockDim.x;
                if (i < in0_shape0) @out0(i) = @in0(i) * a + (float)b + (float)c + (float)d;
            }
            const double alpha = scalar_args[0];
            const double beta = scalar_args[1];
            #line 8 "jt.code source"
            int64_t n = in0->num;
            int blocks = (n + 255) / 256;
            sc_args_k<<<blocks, 256>>>(@ARGS, (float)alpha, beta, static_cast<int>(alpha), (int64_t)n);
        )";
        NvrtcCodePlan plan;
        std::string reason;
        ASSERT(analyze(src, plan, reason));
        ASSERT(!plan.flat);
        ASSERT(plan.extra_args.size() == 4);
        ASSERT(plan.extra_args[0].kind == NvrtcCodeExtraArg::kScalarArg
               && plan.extra_args[0].idx == 0
               && plan.extra_args[0].scalar_type == NvrtcCodeScalarType::kFloat32);
        ASSERT(plan.extra_args[1].kind == NvrtcCodeExtraArg::kScalarArg
               && plan.extra_args[1].idx == 1
               && plan.extra_args[1].scalar_type == NvrtcCodeScalarType::kFloat64);
        ASSERT(plan.extra_args[2].kind == NvrtcCodeExtraArg::kScalarArg
               && plan.extra_args[2].idx == 0
               && plan.extra_args[2].scalar_type == NvrtcCodeScalarType::kInt32);
        ASSERT(plan.extra_args[3].kind == NvrtcCodeExtraArg::kLaunchExpr
               && plan.extra_args[3].scalar_type == NvrtcCodeScalarType::kInt64);
    }

    // 2. compile_code scalar_args + flat pointer kernel
    {
        const std::string src = R"(
            __global__ static void flat_sc_k(
                const in0_type* __restrict__ x,
                out0_type* __restrict__ y,
                int64_t n,
                float a
            ) {
                int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n) y[i] = x[i] * a;
            }
            const double alpha = scalar_args[0];
            #line 11 "jt.code source"
            int64_t n = in0->num;
            flat_sc_k<<<(n + 255) / 256, 256>>>(in0_p, out0_p, n, (float)alpha);
            CHECK(0 == cudaGetLastError());
        )";
        NvrtcCodePlan plan;
        std::string reason;
        ASSERT(analyze(src, plan, reason));
        ASSERT(plan.flat);
        ASSERT(plan.extra_args.size() == 4);
        ASSERT(plan.extra_args[0].kind == NvrtcCodeExtraArg::kInputPtr && plan.extra_args[0].idx == 0);
        ASSERT(plan.extra_args[1].kind == NvrtcCodeExtraArg::kOutputPtr && plan.extra_args[1].idx == 0);
        ASSERT(plan.extra_args[2].kind == NvrtcCodeExtraArg::kLaunchExpr
               && plan.extra_args[2].scalar_type == NvrtcCodeScalarType::kInt64);
        ASSERT(plan.extra_args[3].kind == NvrtcCodeExtraArg::kScalarArg
               && plan.extra_args[3].idx == 0
               && plan.extra_args[3].scalar_type == NvrtcCodeScalarType::kFloat32);
    }

    // 3. Type mismatch between host cast (double)alpha and kernel float a -> rejected!
    {
        const std::string src = R"(
            __global__ static void bad_ty_k(@ARGS_DEF, float a) {
                @PRECALC
                int i = threadIdx.x + blockIdx.x * blockDim.x;
                if (i < in0_shape0) @out0(i) = @in0(i) * a;
            }
            const double alpha = scalar_args[0];
            bad_ty_k<<<(in0_shape0 + 255) / 256, 256>>>(@ARGS, (double)alpha);
        )";
        NvrtcCodePlan plan;
        std::string reason;
        ASSERT(!analyze(src, plan, reason));
        ASSERT(reason.find("type") != std::string::npos);
    }

    // 4. auto deducing double from scalar_args[0] must be rejected!
    {
        const std::string src = R"(
            __global__ static void bad_auto_k(@ARGS_DEF) {
                @PRECALC
                int i = threadIdx.x + blockIdx.x * blockDim.x;
                if (i < in0_shape0) @out0(i) = @in0(i);
            }
            auto x = scalar_args[0];
            bad_auto_k<<<(int)x, 256>>>(@ARGS);
        )";
        NvrtcCodePlan plan;
        std::string reason;
        ASSERT(!analyze(src, plan, reason));
    }
}

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
static bool nvrtc_analyze_code_op(
    Op* op,
    const std::string* jit_key,
    NvrtcCodePlan& plan,
    std::string& reason
) {
    if (!op || !op->is_op(op_ids::code())) {
        reason = "op is not a CUDA CodeOp";
        return false;
    }
    const BackendId exec_backend = op->execution_backend();
    if (exec_backend == BackendId::Cpu) {
        reason = "op executes on CPU";
        return false;
    }
    if (exec_backend != BackendId::Cuda) {
        reason = "op is not a CUDA CodeOp";
        return false;
    }
    if (!use_nvrtc) {
        reason = "use_nvrtc flag is disabled";
        return false;
    }
    if (!nvrtc_is_available()) {
        reason = "NVRTC is not available on this device/build";
        return false;
    }
    if (profiler_enable || jit_search_kernel || graph_capture_recording) {
        reason = "profiler, kernel search, or CUDA Graph capture is active";
        return false;
    }

    auto* cop = static_cast<CodeOp*>(op);
    if (cop->native_cuda_code.launch) {
        reason = "op uses precompiled native CUDA code";
        return false;
    }

    // Respect explicit custom FLAGS:/compile_options via nvcc.
    for (Var* out : cop->_outputs) {
        if (out->loop_options) {
            for (const auto& kv : out->loop_options.data()) {
                if (kv.second && kv.first.compare(0, 6, "FLAGS:") == 0) {
                    reason = "custom compile_options FLAGS specified";
                    return false;
                }
            }
        }
    }
    if (cop->_inputs.size() > 24 || cop->_outputs.size() > 16 || cop->_outputs.empty()) {
        reason = "input/output count exceeds auto-NVRTC limits";
        return false;
    }

    std::vector<int> in_dims, out_dims;
    std::vector<std::string> in_dtypes, out_dtypes;
    in_dims.reserve(cop->_inputs.size());
    in_dtypes.reserve(cop->_inputs.size());
    out_dims.reserve(cop->_outputs.size());
    out_dtypes.reserve(cop->_outputs.size());
    for (Var* v : cop->_inputs) {
        if (v->has_dynamic_shape() || v->shape.size() > 8) {
            reason = "dynamic shape or unsupported rank (>8)";
            return false;
        }
        in_dims.push_back(static_cast<int>(v->shape.size()));
        in_dtypes.emplace_back(v->dtype().to_cstring());
    }
    for (Var* v : cop->_outputs) {
        if (v->has_dynamic_shape() || v->shape.size() > 8) {
            reason = "dynamic shape or unsupported rank (>8)";
            return false;
        }
        out_dims.push_back(static_cast<int>(v->shape.size()));
        out_dtypes.emplace_back(v->dtype().to_cstring());
    }

    const std::string* hdr_ptr = &cop->cuda_header;
    const std::string* src_ptr = &cop->cuda_src;
    if (cop->prepared_cuda_source) {
        if (!code_source_raw(*cop->prepared_cuda_source, hdr_ptr, src_ptr)) {
            reason = "prepared CUDA source is not registered in source table";
            return false;
        }
    }
    if (!src_ptr || src_ptr->empty()) {
        reason = "CUDA source is empty";
        return false;
    }

    const std::string math_policy = jit_key
        ? extract_math_policy(*jit_key)
        : runtime_flag_cuda_kernel_math();
    if (!nvrtc_analyze_code_source(
            *hdr_ptr, *src_ptr, in_dims, in_dtypes, out_dims, out_dtypes,
            plan, reason, /*check_math_policy=*/true, math_policy, nvcc_flags)) {
        return false;
    }
    for (const auto& ea : plan.extra_args) {
        if (ea.kind == NvrtcCodeExtraArg::kScalarArg
                && (ea.idx < 0 || static_cast<size_t>(ea.idx) >= cop->scalar_args.size())) {
            reason = "scalar_args index out of range for CodeOp";
            return false;
        }
    }
    for (const auto& node : plan.pool.nodes) {
        if (node.kind == LaunchExpr::kScalarArg
                && (node.idx0 < 0 || static_cast<size_t>(node.idx0) >= cop->scalar_args.size())) {
            reason = "scalar_args index out of range for CodeOp";
            return false;
        }
    }
    return true;
}
#endif // IS_CUDA && !IS_COREX && !_WIN32

jit_op_entry_t nvrtc_try_compile_code_op(Op* op, const std::string& jit_key) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    if (g_nvrtc_skip_code_compile)
        return nullptr;

    NvrtcCodePlan plan;
    std::string reason;
    if (!nvrtc_analyze_code_op(op, &jit_key, plan, reason)) {
        record_nvrtc_code_fallback(reason);
        return nullptr;
    }
    auto* cop = static_cast<CodeOp*>(op);

    bool use_int64 = false;
    for (const auto& kv : parse_jit_keys(jit_key)) {
        if (kv.first == "index_t") {
            use_int64 = (kv.second == "int64");
            break;
        }
    }

    std::vector<std::string> opts;
    if (!use_int64) {
        opts.push_back("-DJT_NVRTC_INDEX_I32");
    }
    std::string math_policy = extract_math_policy(jit_key);
    if (math_policy == "strict") {
        opts.push_back("--fmad=false");
        opts.push_back("--prec-div=true");
        opts.push_back("--prec-sqrt=true");
    } else if (math_policy == "fast" || math_policy == "default") {
        opts.push_back("--use_fast_math");
    }

    std::string cache_hint = "code_" + jit_key;
    std::string err_log;
    auto raw = nvrtc_compile_raw_kernel(
        plan.final_src, "jittor_code_nvrtc_k", opts, cache_hint, true, &err_log);
    if (!raw) {
        g_nvrtc_code_fallback_count.fetch_add(1, std::memory_order_relaxed);
        record_nvrtc_code_fallback("NVRTC compile failed: " + trim_nvrtc_log(err_log));
        return nullptr;
    }
    raw->preload_if_context_active();
    auto ck = std::make_unique<NvrtcCodeKernel>();
    ck->pool = std::move(plan.pool);
    ck->grid_plan = plan.grid_plan;
    ck->block_plan = plan.block_plan;
    ck->smem_expr = plan.smem_expr;
    ck->guard_expr = plan.guard_expr;
    ck->guard_gt_zero = plan.guard_gt_zero;
    ck->n_in = plan.n_in;
    ck->n_out = plan.n_out;
    ck->flat = plan.flat;
    ck->use_int64 = use_int64;
    ck->extra_args = std::move(plan.extra_args);
    ck->in_dims = std::move(plan.in_dims);
    ck->out_dims = std::move(plan.out_dims);
    ck->final_src = std::move(plan.final_src);
    ck->compile_opts = std::move(opts);
    ck->cache_key_hint = std::move(cache_hint);
    ck->raw = std::move(raw);
    const NvrtcCodeKernel* raw_ptr = ck.release(); // process-lifetime, matching jit_ops
    g_nvrtc_code_kernels.set(jit_key, raw_ptr);
    cop->nvrtc_code_kernel = raw_ptr;
    g_nvrtc_code_compile_count.fetch_add(1, std::memory_order_relaxed);
    return &nvrtc_code_op_entry;
#else
    (void)op; (void)jit_key;
    return nullptr;
#endif
}

string nvrtc_code_last_fallback() {
    std::lock_guard<std::mutex> lock(g_nvrtc_code_last_fallback_mu);
    return g_nvrtc_code_last_fallback;
}

vector<string> py_nvrtc_code_explain_var(VarHolder* vh) {
    if (!vh || !vh->var || vh->var->is_finished() || !vh->var->input()
            || !vh->var->input()->is_op(op_ids::code())) {
        USER_ERROR << "_nvrtc_code_explain_var requires an unexecuted jt.code output Var";
    }
    Op* op = vh->var->input();
    auto* cop = static_cast<CodeOp*>(op);
    BackendId target = op->requested_backend();
    if (target == BackendId::Cpu && !op->flag(OpFlags::_cpu) && op->flag(OpFlags::_cuda)) {
        if (cop->backend == "rocm") target = BackendId::Rocm;
        else if (cop->backend == "acl") target = BackendId::Acl;
        else if (cop->backend == "corex") target = BackendId::Corex;
        else target = accelerator_backend_id();
    }
    if (target == BackendId::Cpu || !op->flag(OpFlags::_cuda)) {
        return {"cpu", "CodeOp executes on CPU"};
    }
    if (target != BackendId::Cuda) {
        return {backend_ops(target).name, "op is not a CUDA CodeOp"};
    }
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    ExecutionBackendScope backend_scope(target);
    NvrtcCodePlan plan;
    std::string reason;
    if (nvrtc_analyze_code_op(op, nullptr, plan, reason)) {
        return {"nvrtc", ""};
    }
    return {"nvcc", reason};
#else
    return {"nvcc", "NVRTC is only available in Linux CUDA builds"};
#endif
}

vector<string> py_nvrtc_code_explain_source(
    const string& cuda_header,
    const string& cuda_src,
    const vector<int>& in_dims,
    const vector<string>& in_dtypes,
    const vector<int>& out_dims,
    const vector<string>& out_dtypes
) {
    USER_CHECK(in_dims.size() == in_dtypes.size())
        << "_nvrtc_code_explain_source: in_dims and in_dtypes must have matching lengths";
    USER_CHECK(out_dims.size() == out_dtypes.size())
        << "_nvrtc_code_explain_source: out_dims and out_dtypes must have matching lengths";
    NvrtcCodePlan plan;
    std::string reason;
    if (nvrtc_analyze_code_source(
            cuda_header, cuda_src, in_dims, in_dtypes, out_dims, out_dtypes,
            plan, reason, /*check_math_policy=*/true,
            runtime_flag_cuda_kernel_math(), nvcc_flags)) {
        return {"nvrtc", ""};
    }
    return {"nvcc", reason};
}

} // namespace jittor
