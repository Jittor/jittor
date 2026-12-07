#include "hipblas_linear_bias_op.h"
#include "hipblaslt_gemm.h"
#include "linear_bias.h"
#include "core/var.h"
#include "core/executor.h"
#include "mem/allocator.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/float32_precision.h"

namespace jittor {

HipblasLinearBiasOp::HipblasLinearBiasOp(Var* x, Var* weight, Var* bias)
    : x(x), weight(weight), bias(bias) {
    USER_CHECK(x->dtype() == weight->dtype() && x->dtype() == bias->dtype()
        && (x->dtype() == ns_float16 || x->dtype() == ns_bfloat16 || x->dtype() == ns_float32))
        << "hipBLAS biased linear requires matching FP16, BF16 or FP32 inputs";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_manual_set_vnbb);
    x->set_flag(VarFlags::_needed_by_backward);
    weight->set_flag(VarFlags::_needed_by_backward);
    y = create_output(nullptr, x->dtype());
}

void HipblasLinearBiasOp::infer_shape() {
    USER_CHECK(x->shape.size() >= 2 && weight->shape.size() == 2 && bias->shape.size() == 1
        && x->shape[x->shape.size()-1] == weight->shape[1] && bias->shape[0] == weight->shape[0])
        << "invalid hipBLAS biased linear dimensions";
    NanoVector out;
    for (uint i=0; i+1<x->shape.size(); ++i) out.push_back(x->shape[i]);
    out.push_back(weight->shape[0]);
    y->set_shape(out);
}

void HipblasLinearBiasOp::run() {
    if (!y->num) return;
    int64 n64 = weight->shape[0], k64 = weight->shape[1], m64 = y->num/n64;
    USER_CHECK(n64 > 0 && k64 > 0 && m64 > 0 && n64 <= INT_MAX && k64 <= INT_MAX && m64 <= INT_MAX)
        << "hipBLAS biased linear dimensions must fit positive int32";
    int m = int(m64), n = int(n64), k = int(k64), device = y->device_id;
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
    const bool bf16 = x->dtype() == ns_bfloat16;
    const bool fp32 = x->dtype() == ns_float32;
    const auto type = fp32 ? HIP_R_32F : (bf16 ? HIP_R_16BF : HIP_R_16F);
    // Preserve live relaxed FP32 policy changes through the normal matmul
    // owner rather than using the strict epilogue.
    if ((!fp32 || float32_matmul_tier() == F32_HIGHEST)
            && try_hipblaslt_gemm(device, stream, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k,
                weight->mem_ptr, k, x->mem_ptr, k, y->mem_ptr, n, type, type, bias->mem_ptr)) return;
    if (fp32) {
        hipblas_sgemm_policy(device, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k,
            weight->ptr<float>(), k, x->ptr<float>(), k, y->ptr<float>(), n, y->is_stop_grad());
        auto status = hip_linear_bias_f32(y->ptr<float>(), bias->ptr<float>(), y->num, n, stream);
        CHECK(status == hipSuccess) << hipGetErrorString(status);
        return;
    }
    // If the fused geometry is unsupported, still try a plain FP32-output
    // Lt product. Never round the product to FP16/BF16 before adding bias.
    Allocation accumulated(runtime_executor().temp_allocator, y->num*sizeof(float));
    hipblas_mixed_gemm(device, stream, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k,
        weight->mem_ptr, k, x->mem_ptr, k, accumulated.ptr, n, bf16);
    auto status = hip_linear_bias_cast(static_cast<const float*>(accumulated.ptr),
        bias->mem_ptr, y->mem_ptr, y->num, n, bf16, stream);
    CHECK(status == hipSuccess) << hipGetErrorString(status);
}

VarPtr HipblasLinearBiasOp::grad(Var*, Var* dout, Var*, int v_index) {
    auto matmul = op_constructor<VarPtr, Var*, Var*, bool, bool>("hipblas_matmul");
    auto cast = op_constructor<VarPtr, Var*, NanoString>("unary");
    VarPtr narrow;
    if (dout->dtype() != x->dtype()) {
        narrow = cast(dout, x->dtype());
        dout = narrow.ptr;
    }
    if (v_index == 0)
        return matmul(dout, weight, false, false);
    if (v_index == 1) {
        if (x->shape.size() == 2) return matmul(dout, x, true, false);
        auto reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
        auto xx = reshape(x, {x->num/weight->shape[1], weight->shape[1]});
        auto dd = reshape(dout, {dout->num/weight->shape[0], weight->shape[0]});
        return matmul(dd, xx, true, false);
    }
    NanoVector dims;
    for (uint i=0; i+1<dout->shape.size(); ++i) dims.push_back(i);
    auto reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
    auto wide = cast(dout, ns_float32);
    return cast(reduce(wide, ns_add, dims, false), bias->dtype());
}

} // namespace jittor
