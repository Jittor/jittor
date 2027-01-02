// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#ifdef IS_ROCM
#include <Python.h>
#include <hip/hip_runtime.h>
#include "bindings/pyjt/py_obj_holder.h"
#include "bindings/pyjt/py_rocm_fast_hooks.h"

namespace jittor {
namespace {

PyObject* rocm_device_properties_impl(int device) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || device < 0 || device >= count) {
        Py_RETURN_NONE;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
        Py_RETURN_NONE;
    }
    int warp_size = prop.warpSize;
    int shared_per_block = static_cast<int>(prop.sharedMemPerBlock);
    int l2_cache_size = prop.l2CacheSize;
    int sm_count = prop.multiProcessorCount;
    int regs_per_mp = 0;
    int attr_val = 0;
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeWarpSize, device) == hipSuccess
            && (attr_val == 32 || attr_val == 64)) {
        warp_size = attr_val;
    }
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeMaxSharedMemoryPerBlock, device) == hipSuccess
            && attr_val > 0) {
        shared_per_block = attr_val;
    }
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeL2CacheSize, device) == hipSuccess
            && attr_val > 0) {
        l2_cache_size = attr_val;
    }
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeMultiprocessorCount, device) == hipSuccess
            && attr_val > 0) {
        sm_count = attr_val;
    }
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeMaxRegistersPerMultiprocessor, device) == hipSuccess
            && attr_val > 0) {
        regs_per_mp = attr_val;
    }
    PyObjHolder out(PyDict_New());
    if (!out.obj) return nullptr;
    auto set_str = [&](const char* k, const char* v) -> bool {
        PyObjHolder val(PyUnicode_FromString(v ? v : ""));
        return val.obj && PyDict_SetItemString(out.obj, k, val.obj) == 0;
    };
    auto set_i64 = [&](const char* k, long long v) -> bool {
        PyObjHolder val(PyLong_FromLongLong(v));
        return val.obj && PyDict_SetItemString(out.obj, k, val.obj) == 0;
    };
    auto set_u64 = [&](const char* k, unsigned long long v) -> bool {
        PyObjHolder val(PyLong_FromUnsignedLongLong(v));
        return val.obj && PyDict_SetItemString(out.obj, k, val.obj) == 0;
    };
    if (!set_str("name", prop.name)
            || !set_str("gcn_arch_name", prop.gcnArchName)
            || !set_i64("major", prop.major)
            || !set_i64("minor", prop.minor)
            || !set_u64("total_memory", static_cast<unsigned long long>(prop.totalGlobalMem))
            || !set_i64("multi_processor_count", sm_count)
            || !set_i64("warp_size", warp_size)
            || !set_i64("shared_memory_per_block", shared_per_block)
            || !set_u64("shared_memory_per_multiprocessor",
                        static_cast<unsigned long long>(prop.maxSharedMemoryPerMultiProcessor))
            || !set_i64("l2_cache_size", l2_cache_size)
            || !set_i64("max_threads_per_block", prop.maxThreadsPerBlock)
            || !set_i64("max_threads_per_multi_processor", prop.maxThreadsPerMultiProcessor)
            || !set_i64("regs_per_multiprocessor", regs_per_mp)
            || !set_i64("is_integrated", prop.integrated)
            || !set_i64("is_multi_gpu_board", prop.isMultiGpuBoard)) {
        return nullptr;
    }
    return out.release();
}

struct RocmDevicePropsRegistrar {
    RocmDevicePropsRegistrar() {
        register_rocm_device_properties_hook(&rocm_device_properties_impl);
    }
} g_rocm_device_props_registrar;

} // namespace
} // namespace jittor
#endif
