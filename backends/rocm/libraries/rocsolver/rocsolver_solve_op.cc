#include "rocsolver_solve_op.h"
#include "rocsolver_utils.h"

namespace jittor {
RocsolverSolveOp::RocsolverSolveOp(Var* a, Var* b) : at(a), bt(b) {
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    xt = create_output(nullptr, ns_float32);
    info = create_output(nullptr, ns_int32);
}

void RocsolverSolveOp::infer_shape() {
    int batches = rocm_solver::batch_count(at);
    int rank = at->shape.size();
    USER_CHECK(at->shape[rank-1] == at->shape[rank-2] && bt->dtype() == ns_float32 &&
               bt->shape.size() == rank && bt->is_contiguous() && bt->shape[rank-1] == at->shape[rank-1] &&
               bt->shape[rank-2] > 0 && bt->shape[rank-2] <= INT_MAX &&
               bt->shape[rank-2]*int64(bt->shape[rank-1]) <= INT_MAX) << "invalid rocSOLVER solve geometry";
    for (int i=0; i<rank-2; ++i)
        USER_CHECK(at->shape[i] == bt->shape[i]) << "rocSOLVER solve expects matching batches";
    xt->set_shape(bt->shape);
    info->set_shape({batches});
}

void RocsolverSolveOp::run() {
    int rank = at->shape.size(), n = at->shape[rank-1], rhs = bt->shape[rank-2];
    int batches = info->num;
    auto h = rocm_solver::bind_handle(xt->device_id);
    const auto plan = rocm_solver::plan_for(xt->device_id,n,n,rhs,batches);
    USER_CHECK(plan.count > 0) << "solve has no bounded rocSOLVER workspace";
    auto& exe = runtime_executor();
    const size_t nn = size_t(n)*n, nr = size_t(n)*rhs;
    auto lu = exe.alloc_temp(size_t(plan.count)*nn*sizeof(float));
    auto piv = exe.alloc_temp(size_t(plan.count)*n*sizeof(rocblas_int));
    auto scratch = exe.alloc_temp(plan.workspace);
    rocm_solver::Workspace bind(h.handle,scratch.ptr,plan.workspace);
    rocm_solver::check_hip(hipMemcpyAsync(xt->mem_ptr, bt->mem_ptr, bt->size,
        hipMemcpyDeviceToDevice, h.stream), "rocSOLVER copy B");
    for (size_t first = 0; first < size_t(batches); first += plan.count) {
        const int count = std::min<size_t>(plan.count,batches-first);
        rocm_solver::check_hip(hipMemcpyAsync(lu.ptr, at->ptr<float>()+first*nn,
            count*nn*sizeof(float), hipMemcpyDeviceToDevice, h.stream), "rocSOLVER copy A");
        rocm_solver::check_solver(rocsolver_sgesv_strided_batched(h.handle,n,rhs,
            static_cast<float*>(lu.ptr),n,nn,static_cast<rocblas_int*>(piv.ptr),n,
            xt->ptr<float>()+first*nr,n,nr,info->ptr<int>()+first,count), "rocsolver_sgesv_strided_batched");
    }
}
}
