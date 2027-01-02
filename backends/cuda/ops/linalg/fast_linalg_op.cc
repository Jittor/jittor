// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/linalg/fast_linalg_op.h"
#include "ops/op_register.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"

namespace jittor {

FastLinalgOp::FastLinalgOp(Var* a, int mode, int arg)
    : a(a), b(nullptr), out0(nullptr), out1(nullptr), out2(nullptr),
      mode(mode), arg(arg), n_outputs(0) {
    init_common();
}

FastLinalgOp::FastLinalgOp(Var* a, Var* b, int mode, int arg)
    : a(a), b(b), out0(nullptr), out1(nullptr), out2(nullptr),
      mode(mode), arg(arg), n_outputs(0) {
    init_common();
}

void FastLinalgOp::init_common() {
    USER_CHECK(accelerator_backend_id() == BackendId::Cuda) << "fast_linalg requires CUDA";
    FastLinalgShapeSpec spec;
    USER_CHECK(fast_linalg_validate_shapes(a, b, mode, arg, spec))
        << "fast_linalg invalid inputs or shape for mode " << mode;
    if (!a->is_contiguous() || (b && !b->is_contiguous())) {
        VarPtr ac = a->is_contiguous() ? VarPtr() : contiguous_storage(a);
        VarPtr bc = (!b || b->is_contiguous()) ? VarPtr() : contiguous_storage(b);
        if (b) {
            static auto ctor2 = op_constructor<vector<VarPtr>, Var*, Var*, int, int>("fast_linalg");
            auto res = ctor2(ac ? ac.ptr : a, bc ? bc.ptr : b, mode, arg);
            for (auto& vp : res) forward(vp);
        } else {
            static auto ctor1 = op_constructor<vector<VarPtr>, Var*, int, int>("fast_linalg");
            auto res = ctor1(ac ? ac.ptr : a, mode, arg);
            for (auto& vp : res) forward(vp);
        }
        return;
    }
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    n_outputs = spec.n_outputs;
    out0 = create_output(nullptr, ns_float32);
    if (n_outputs >= 2) out1 = create_output(nullptr, ns_float32);
    if (n_outputs >= 3) out2 = create_output(nullptr, ns_float32);
}

void FastLinalgOp::infer_shape() {
    FastLinalgShapeSpec spec;
    USER_CHECK(fast_linalg_validate_shapes(a, b, mode, arg, spec))
        << "fast_linalg invalid shapes during infer_shape for mode " << mode;
    Var* outs[3] = {out0, out1, out2};
    for (int i = 0; i < spec.n_outputs; ++i) {
        outs[i]->set_shape(spec.out_shapes[i]);
        if (spec.out_is_scalar[i]) {
            outs[i]->set_flag(VarFlags::_is_scalar);
        }
    }
}

void FastLinalgOp::run() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    FastLinalgShapeSpec spec;
    USER_CHECK(fast_linalg_validate_shapes(a, b, mode, arg, spec))
        << "fast_linalg invalid shapes during run for mode " << mode;
    const int dev_id = (a->device_id >= 0) ? a->device_id : current_device();
    const float* a_ptr = static_cast<const float*>(a->mem_ptr);
    int rc = 0;
    switch (mode) {
        case kFastLinalgSolve:
            rc = cuda_fast_solve_batched_f32(
                dev_id, a_ptr, static_cast<const float*>(b->mem_ptr),
                static_cast<float*>(out0->mem_ptr),
                spec.batch, spec.N, spec.K);
            if (rc < 0) throw_fast_linalg_error("Singular matrix", rc, spec.batch);
            break;
        case kFastLinalgInv:
            rc = cuda_fast_inv_batched_f32(
                dev_id, a_ptr, static_cast<float*>(out0->mem_ptr),
                spec.batch, spec.N);
            if (rc < 0) throw_fast_linalg_error("Singular matrix", rc, spec.batch);
            break;
        case kFastLinalgDet:
            rc = cuda_fast_det_slogdet_batched_f32(
                dev_id, a_ptr, static_cast<float*>(out0->mem_ptr),
                nullptr, nullptr, spec.batch, spec.N);
            break;
        case kFastLinalgSlogdet:
            rc = cuda_fast_det_slogdet_batched_f32(
                dev_id, a_ptr, nullptr,
                static_cast<float*>(out0->mem_ptr),
                static_cast<float*>(out1->mem_ptr),
                spec.batch, spec.N);
            break;
        case kFastLinalgCholesky:
            rc = cuda_fast_cholesky_batched_f32(
                dev_id, a_ptr, static_cast<float*>(out0->mem_ptr),
                spec.batch, spec.N);
            if (rc < 0) throw_fast_linalg_error("Matrix is not positive definite", rc, spec.batch);
            break;
        case kFastLinalgQr:
            rc = cuda_fast_qr_batched_f32(
                dev_id, a_ptr,
                (arg == 2) ? nullptr : static_cast<float*>(out0->mem_ptr),
                static_cast<float*>((arg == 2 ? out0 : out1)->mem_ptr),
                spec.batch, spec.M, spec.N, arg);
            break;
        case kFastLinalgSvd:
            rc = cuda_fast_svd_batched_f32(
                dev_id, a_ptr,
                static_cast<float*>(out0->mem_ptr),
                static_cast<float*>(out1->mem_ptr),
                static_cast<float*>(out2->mem_ptr),
                spec.batch, spec.M, spec.N);
            if (rc < 0) {
                throw_fast_linalg_error(
                    "svd failed to converge or input contains non-finite values",
                    rc, spec.batch);
            }
            break;
        default:
            USER_ERROR << "fast_linalg unknown mode " << mode;
    }
    USER_CHECK(rc > 0) << "fast_linalg execution failed for mode " << mode;
#else
    USER_ERROR << "fast_linalg requires CUDA";
#endif
}

} // namespace jittor
