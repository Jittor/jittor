// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <climits>
#include "core/var.h"
#include "core/executor.h"
#include "cusolver_svd_op.h"
#include "cusolver_wrapper.h"
#include "cusolver_layout.h"
#include "stream_compat.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"

using namespace std;

namespace jittor {

#ifndef JIT

CusolverSvdOp::CusolverSvdOp(Var* a, bool full_matrices) : a(a), full_matrices(full_matrices) {
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    USER_CHECK(cusolver_dtype(a->dtype()))
        << "cusolver_svd takes float32, float64, complex64 or complex128, but got"
        << a->dtype();
    u = create_output(nullptr, a->dtype());
    s = create_output(nullptr, a->dtype());
    vh = create_output(nullptr, a->dtype());
}

void CusolverSvdOp::infer_shape() {
    auto rank = a->shape.size();
    USER_CHECK(rank >= 2)
        << "cusolver_svd takes matrices (..., m, n), but got shape" << a->shape;
    USER_CHECK(a->is_contiguous())
        << "cusolver_svd needs a dense input; got strides" << a->storage_strides;
    int64 m = a->shape[rank - 2], n = a->shape[rank - 1];
    USER_CHECK(m <= INT_MAX && n <= INT_MAX)
        << "cusolver_svd takes matrices of at most" << INT_MAX << "rows and columns, but got"
        << a->shape;
    int64 k = std::min(m, n);
    int64 u_cols = full_matrices ? m : k;
    int64 vh_rows = full_matrices ? n : k;
    NanoVector su, ss, svh;
    for (uint i = 0; i + 2 < rank; ++i) {
        su.push_back(a->shape[i]);
        ss.push_back(a->shape[i]);
        svh.push_back(a->shape[i]);
    }
    su.push_back(m);
    su.push_back(u_cols);
    ss.push_back(k);
    svh.push_back(vh_rows);
    svh.push_back(n);
    u->set_shape(su);
    s->set_shape(ss);
    vh->set_shape(svh);
}

void CusolverSvdOp::jit_prepare(JK& jk) {
    jk << "«LPREFIX:" << cusolver_letter(a->dtype());
    jk << "«Tc:" << cusolver_ctype(a->dtype());
    jk << "«Tr:" << cusolver_real_ctype(a->dtype());
}

#else // JIT
#ifdef JIT_cuda

void CusolverSvdOp::jit_run() {
    auto handle = cusolver_bind_stream();
    auto stream = (cudaStream_t)cuda_compute_stream(current_device());
    auto rank = a->shape.size();
    int m = (int)a->shape[rank - 2];
    int n = (int)a->shape[rank - 1];
    int k = std::min(m, n);
    int64 batch = 1;
    for (uint i = 0; i + 2 < rank; ++i) batch *= a->shape[i];
    if (!batch) return;
    auto& exe = runtime_executor();
    int u_cols = full_matrices ? m : k;
    int vh_rows = full_matrices ? n : k;
    if (!m || !n) {
        if (full_matrices) {
            for (int64 b = 0; b < batch; ++b) {
                if (m > 0) cusolver_identity<Tc>(m, u->ptr<Tc>() + b * (int64)m * m, stream);
                if (n > 0) cusolver_identity<Tc>(n, vh->ptr<Tc>() + b * (int64)n * n, stream);
            }
        }
        return;
    }
    signed char job = full_matrices ? 'A' : 'S';
    auto d_s_buf = exe.alloc_temp(sizeof(Tr) * (size_t)k);
    auto d_rwork_buf = exe.alloc_temp(sizeof(Tr) * (size_t)std::max(k, 1));
    auto d_info_buf = exe.alloc_temp(sizeof(int) * (size_t)batch);
    Tr* d_s = (Tr*)d_s_buf.ptr;
    Tr* d_rwork = (Tr*)d_rwork_buf.ptr;
    int* d_info = (int*)d_info_buf.ptr;
    const Tc* a_ptr = a->ptr<Tc>();
    Tc* u_ptr = u->ptr<Tc>();
    Tc* s_ptr = s->ptr<Tc>();
    Tc* vh_ptr = vh->ptr<Tc>();
    int64 mn = (int64)m * n;
    int64 u_stride = (int64)m * u_cols;
    int64 vh_stride = (int64)vh_rows * n;
    if (m >= n) {
        int lwork = 0;
        checkCudaErrors(cusolverDn@LPREFIX@@gesvd_bufferSize(handle, m, n, &lwork));
        lwork = std::max(lwork, 1);
        auto d_a_buf = exe.alloc_temp(sizeof(Tc) * (size_t)mn);
        auto d_u_buf = exe.alloc_temp(sizeof(Tc) * (size_t)u_stride);
        auto d_vt_buf = exe.alloc_temp(sizeof(Tc) * (size_t)vh_stride);
        auto d_work_buf = exe.alloc_temp(sizeof(Tc) * (size_t)lwork);
        Tc* d_a = (Tc*)d_a_buf.ptr;
        Tc* d_u = (Tc*)d_u_buf.ptr;
        Tc* d_vt = (Tc*)d_vt_buf.ptr;
        Tc* d_work = (Tc*)d_work_buf.ptr;
        for (int64 b = 0; b < batch; ++b) {
            cusolver_copy2d_ext<Tc>(m, n, a_ptr + b * mn, n, 1, d_a, 1, m, 0, false, stream);
            checkCudaErrors(cusolverDn@LPREFIX@@gesvd(
                handle, job, job, m, n, d_a, m, d_s, d_u, m, d_vt, vh_rows,
                d_work, lwork, d_rwork, d_info + b));
            cusolver_copy2d_ext<Tc>(m, u_cols, d_u, 1, m, u_ptr + b * u_stride, u_cols, 1, 0, false, stream);
            cusolver_copy2d_ext<Tc>(vh_rows, n, d_vt, 1, vh_rows, vh_ptr + b * vh_stride, n, 1, 0, false, stream);
            cusolver_real_to_elem<Tc, Tr>(k, d_s, s_ptr + b * k, stream);
        }
    } else {
        // cuSOLVER gesvd requires rows >= cols; factorize B = A^H (n x m), then
        // A = (V_B^H)^H * diag(S) * U_B^H.
        int lwork = 0;
        checkCudaErrors(cusolverDn@LPREFIX@@gesvd_bufferSize(handle, n, m, &lwork));
        lwork = std::max(lwork, 1);
        auto d_b_buf = exe.alloc_temp(sizeof(Tc) * (size_t)mn);
        auto d_ut_buf = exe.alloc_temp(sizeof(Tc) * (size_t)vh_stride);
        auto d_vht_buf = exe.alloc_temp(sizeof(Tc) * (size_t)u_stride);
        auto d_work_buf = exe.alloc_temp(sizeof(Tc) * (size_t)lwork);
        Tc* d_b = (Tc*)d_b_buf.ptr;
        Tc* d_ut = (Tc*)d_ut_buf.ptr;
        Tc* d_vht = (Tc*)d_vht_buf.ptr;
        Tc* d_work = (Tc*)d_work_buf.ptr;
        for (int64 b = 0; b < batch; ++b) {
            cusolver_copy2d_ext<Tc>(n, m, a_ptr + b * mn, 1, n, d_b, 1, n, 0, true, stream);
            checkCudaErrors(cusolverDn@LPREFIX@@gesvd(
                handle, job, job, n, m, d_b, n, d_s, d_ut, n, d_vht, u_cols,
                d_work, lwork, d_rwork, d_info + b));
            cusolver_copy2d_ext<Tc>(m, u_cols, d_vht, u_cols, 1, u_ptr + b * u_stride, u_cols, 1, 0, true, stream);
            cusolver_copy2d_ext<Tc>(vh_rows, n, d_ut, n, 1, vh_ptr + b * vh_stride, n, 1, 0, true, stream);
            cusolver_real_to_elem<Tc, Tr>(k, d_s, s_ptr + b * k, stream);
        }
    }
    if (graph_capture_recording) {
        graph_capture_refuse("SVD reads its convergence statuses back on the host");
        return;
    }
    vector<int> host_info(batch);
    checkCudaErrors(cudaMemcpyAsync(host_info.data(), d_info, sizeof(int) * (size_t)batch,
                                    cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    for (int64 b = 0; b < batch; ++b) {
        ASSERT(host_info[b] >= 0)
            << "linalg.svd: cuSOLVER gesvd reported an illegal argument (batch" << b
            << "devInfo" << host_info[b] << ")";
        _TYPED_ERROR_IF(UserLinAlgError, host_info[b] > 0)
            << "linalg.svd: cuSOLVER gesvd failed to converge (batch" << b
            << "devInfo" << host_info[b] << ")";
    }
}

#endif // JIT_cuda
#endif // JIT

} // jittor
