// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: 
//     Guoye Yang <498731903@qq.com>. 
//     Dun Liang <randonlang@gmail.com>. 
// 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <Python.h>
#include <cstring>
#include <cuda_runtime.h>
#include <cufftXt.h>
#include "cufft_utils.h"

#include "utils/log.h"
#include "helper_cuda.h"
#include "fp16_emu.h"
#include "core/common.h"

namespace jittor {

/** Cache key of a 2-D cuFFT plan.

    The bytes of this struct are the key, so no string is built per call and
    nothing about the plan can be left out of it by accident. ``device`` is
    part of it because a cufftHandle belongs to the device that was current
    when the plan was created; a single-device key hands a plan built on one
    GPU to a transform running on another.
 */
struct CufftPlanKey {
    int64 n0, n1, batch, type, device;
    uint64 stream_tag;
};
static_assert(sizeof(CufftPlanKey) == sizeof(int64) * 5 + sizeof(uint64),
              "CufftPlanKey must have no padding");

struct CufftPlanKeyHash {
    size_t operator()(const CufftPlanKey& k) const {
        const unsigned char* p = (const unsigned char*)&k;
        uint64 h = 1469598103934665603ull;
        for (size_t i = 0; i < sizeof(k); i++) { h ^= p[i]; h *= 1099511628211ull; }
        return (size_t)h;
    }
};

struct CufftPlanKeyEq {
    bool operator()(const CufftPlanKey& a, const CufftPlanKey& b) const {
        return std::memcmp(&a, &b, sizeof(a)) == 0;
    }
};

EXTERN_LIB int cufft_max_cache_size;

/** The cached plan for this key, built on first use.

    Every plan owns a workspace, so an unbounded cache spends device memory on
    plans a workload of ever-changing shapes never reuses. Past
    ``cufft_max_cache_size`` per device the least recently used plan is destroyed.
 */
/** Execute a 2-D complex-to-complex cuFFT transform holding a shared plan lease. */
void cufft_execute_c2c(const CufftPlanKey& key, void* idata, void* odata,
                       bool is_double, bool inverse);
// @pyjt(cufft_stream_bind_count)
uint64 cufft_stream_bind_count(int device);

/** Destroy every cached plan. Reporting-only on failure: also runs at teardown. */
// @pyjt(cufft_clear_plan_cache)
void cufft_clear_plan_cache(int device=-1);

// Destroys every cached plan, reporting failures instead of raising. Idempotent.
void cufft_shutdown();

// @pyjt(cufft_set_plan_cache_size)
void cufft_set_plan_cache_size(int size);

// @pyjt(cufft_plan_cache_size)
int cufft_plan_cache_size(int device=-1);

// Counters are device-owned and retained across explicit clear operations.
// @pyjt(cufft_plan_build_count)
uint64 cufft_plan_build_count(int device=-1);
// @pyjt(cufft_plan_destroy_count)
uint64 cufft_plan_destroy_count(int device=-1);
// @pyjt(cufft_plan_destroy_failures)
uint64 cufft_plan_destroy_failures(int device=-1);

void cufft_scale_inplace_f32(float* p, int64_t n, float s, cudaStream_t stream);
void cufft_scale_inplace_f64(double* p, int64_t n, double s, cudaStream_t stream);
void cufft_copy_scale_f32(const float* src, float* dst, int64_t n, float s, cudaStream_t stream);
void cufft_copy_scale_f64(const double* src, double* dst, int64_t n, double s, cudaStream_t stream);
void cufft_expand_hermitian_f32(
    const float* half, float* full,
    int64_t batch, int64_t keep, int64_t L, float scale, int conj_all, cudaStream_t stream);
void cufft_expand_hermitian_f64(
    const double* half, double* full,
    int64_t batch, int64_t keep, int64_t L, double scale, int conj_all, cudaStream_t stream);

// Direct eager 1-D cuFFT entrypoints (R2C, C2R, C2C, real->full-C) for
// already-materialized contiguous CUDA tensors under no_grad / stop_grad.
// @pyjt(cufft_eager_rfft_1d)
PyObject* cufft_eager_rfft_1d(PyObject* x, double scale=1.0);
// @pyjt(cufft_eager_irfft_1d)
PyObject* cufft_eager_irfft_1d(PyObject* x, int64 length, double scale=1.0);
// @pyjt(cufft_eager_c2c_1d)
PyObject* cufft_eager_c2c_1d(PyObject* x, bool inverse, double scale=1.0);
// @pyjt(cufft_eager_fft_real_1d)
PyObject* cufft_eager_fft_real_1d(PyObject* x, bool inverse, double scale=1.0);

// C++ METH_FASTCALL | METH_KEYWORDS fast dispatchers for torch.fft.rfft / irfft.
// @pyjt(make_fast_rfft)
PyObject* make_fast_rfft(PyObject* fallback, PyObject* tensor_type, PyObject* param_type, PyObject* ctx_state, PyObject* orig_impl, PyObject* dispatch_mod, PyObject* fft_mod, PyObject* orig_tensor_tf, PyObject* orig_param_tf);
// @pyjt(make_fast_irfft)
PyObject* make_fast_irfft(PyObject* fallback, PyObject* tensor_type, PyObject* param_type, PyObject* ctx_state, PyObject* orig_impl, PyObject* dispatch_mod, PyObject* fft_mod, PyObject* orig_tensor_tf, PyObject* orig_param_tf);

} // jittor
