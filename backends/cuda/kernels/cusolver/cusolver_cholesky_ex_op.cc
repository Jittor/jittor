// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <climits>
#include "core/var.h"
#include "core/executor.h"
#include "cusolver_cholesky_ex_op.h"
#include "cusolver_wrapper.h"
#include "cusolver_layout.h"
#include "stream_compat.h"
#include "runtime/device.h"

using namespace std;

namespace jittor {

#ifndef JIT

CusolverCholeskyExOp::CusolverCholeskyExOp(Var* a, bool upper) : a(a), upper(upper) {
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    USER_CHECK(cusolver_dtype(a->dtype()))
        << "cusolver_cholesky_ex takes float32, float64, complex64 or complex128, but got"
        << a->dtype();
    out = create_output(nullptr, a->dtype());
    info = create_output(nullptr, ns_int32);
}

void CusolverCholeskyExOp::infer_shape() {
    auto rank = a->shape.size();
    USER_CHECK(rank >= 2 && a->shape[rank - 1] == a->shape[rank - 2])
        << "cusolver_cholesky_ex takes square matrices (..., n, n), but got shape" << a->shape;
    USER_CHECK(a->is_contiguous())
        << "cusolver_cholesky_ex needs a dense input; got strides" << a->storage_strides;
    USER_CHECK(a->shape[rank - 1] <= INT_MAX)
        << "cusolver_cholesky_ex takes matrices of at most" << INT_MAX
        << "rows and columns, but got" << a->shape;
    int64 batch = 1;
    for (uint i = 0; i + 2 < rank; ++i) batch *= a->shape[i];
    out->set_shape(a->shape);
    info->set_shape({batch});
}

void CusolverCholeskyExOp::jit_prepare(JK& jk) {
    jk << "«LPREFIX:" << cusolver_letter(a->dtype());
    jk << "«Tc:" << cusolver_ctype(a->dtype());
}

#else // JIT
#ifdef JIT_cuda

void CusolverCholeskyExOp::jit_run() {
    auto handle = cusolver_bind_stream();
    auto stream = (cudaStream_t)cuda_compute_stream(current_device());
    auto rank = a->shape.size();
    int m = (int)a->shape[rank - 1];
    int64 batch = 1;
    for (uint i = 0; i + 2 < rank; ++i) batch *= a->shape[i];
    if (!batch) return;
    if (!m) {
        checkCudaErrors(cudaMemsetAsync(info->ptr<int32>(), 0,
                                        sizeof(int32) * (size_t)batch, stream));
        return;
    }
    auto& exe = runtime_executor();
    int64 mm = (int64)m * m;
    auto w = exe.alloc_temp(sizeof(Tc) * (size_t)mm);
    Tc* wp = (Tc*)w.ptr;
    cublasFillMode_t uplo = upper ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    int lwork = 0;
    checkCudaErrors(cusolverDn@LPREFIX@@potrf_bufferSize(handle, uplo, m, wp, m, &lwork));
    lwork = std::max(lwork, 1);
    auto work = exe.alloc_temp(sizeof(Tc) * (size_t)lwork);
    int tri_mode = upper ? 1 : 2;
    const Tc* a_ptr = a->ptr<Tc>();
    Tc* out_ptr = out->ptr<Tc>();
    int32* info_ptr = info->ptr<int32>();
    for (int64 b = 0; b < batch; ++b) {
        cusolver_copy2d_ext<Tc>(m, m, a_ptr + b * mm, m, 1, wp, 1, m, 0, false, stream);
        checkCudaErrors(cusolverDn@LPREFIX@@potrf(handle, uplo, m, wp, m,
                                                  (Tc*)work.ptr, lwork, info_ptr + b));
        cusolver_copy2d_ext<Tc>(m, m, wp, 1, m, out_ptr + b * mm, m, 1, tri_mode, false, stream);
    }
}

#endif // JIT_cuda
#endif // JIT

} // jittor
