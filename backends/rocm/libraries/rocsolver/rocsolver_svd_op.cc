#include "rocsolver_svd_op.h"
#include "rocsolver_utils.h"

namespace jittor {
int rocsolver_batch_chunk(int device, int rows, int cols, int rhs, int batches) {
    if (device < 0 || backend_ops(BackendId::Rocm).current_device() != device) return 0;
    return rocm_solver::plan_for(device,rows,cols,rhs,batches).count;
}

RocsolverSvdOp::RocsolverSvdOp(Var* input) : x(input) {
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    u = create_output(nullptr, ns_float32);
    s = create_output(nullptr, ns_float32);
    vh = create_output(nullptr, ns_float32);
    info = create_output(nullptr, ns_int32);
}

void RocsolverSvdOp::infer_shape() {
    int batches = rocm_solver::batch_count(x);
    const int rank = x->shape.size();
    int64 m = x->shape[rank-2], n = x->shape[rank-1], k = std::min(m,n);
    NanoVector batch;
    for (int i=0; i<rank-2; ++i) batch.push_back(x->shape[i]);
    auto us = batch, vs = batch, ss = batch;
    us.push_back(m); us.push_back(k);
    vs.push_back(k); vs.push_back(n);
    ss.push_back(k);
    u->set_shape(us);
    s->set_shape(ss);
    vh->set_shape(vs);
    info->set_shape({batches});
}

void RocsolverSvdOp::run() {
    const int rank = x->shape.size(), m = x->shape[rank-2], n = x->shape[rank-1];
    const int k = std::min(m,n), batches = info->num;
    auto h = rocm_solver::bind_handle(u->device_id);
    const auto plan = rocm_solver::plan_for(u->device_id,m,n,0,batches);
    USER_CHECK(plan.count > 0) << "SVD has no bounded rocSOLVER workspace";
    auto& exe = runtime_executor();
    const size_t mn = size_t(m)*n, nk = size_t(n)*k, mk = size_t(m)*k;
    auto a = exe.alloc_temp(size_t(plan.count)*mn*sizeof(float));
    auto e = exe.alloc_temp(size_t(plan.count)*k*sizeof(float));
    auto scratch = exe.alloc_temp(plan.workspace);
    rocm_solver::Workspace bind(h.handle,scratch.ptr,plan.workspace);
    for (size_t first = 0; first < size_t(batches); first += plan.count) {
        const int count = std::min<size_t>(plan.count,batches-first);
        rocm_solver::check_hip(hipMemcpyAsync(a.ptr, x->ptr<float>()+first*mn, count*mn*sizeof(float),
            hipMemcpyDeviceToDevice, h.stream), "rocSOLVER copy SVD input");
        // Factor column-major A^T and swap its U/V^T destinations: the
        // resulting storage already represents row-major V^T/U.
        rocm_solver::check_solver(rocsolver_sgesvd_strided_batched(h.handle,
            rocblas_svect_singular, rocblas_svect_singular, n, m, static_cast<float*>(a.ptr),
            n, mn, s->ptr<float>()+first*k, k, vh->ptr<float>()+first*nk, n, nk,
            u->ptr<float>()+first*mk, k, mk, static_cast<float*>(e.ptr), k,
            rocblas_outofplace, info->ptr<int>()+first, count), "rocsolver_sgesvd_strided_batched");
    }
}
}
