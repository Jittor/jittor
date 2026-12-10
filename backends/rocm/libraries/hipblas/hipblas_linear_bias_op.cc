#ifdef IS_ROCM
#include "hipblas_linear_bias_op.h"
#include "hipblas_matmul_op.h"
#include "hipblaslt_gemm.h"
#include "linear_bias.h"
#include "core/var.h"
#include "core/executor.h"
#include "mem/allocator.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/float32_precision.h"

namespace jittor {
namespace {

bool plain_inputs(Op* op, size_t count) {
    if (op->_inputs.size() != count || op->_outputs.size() != 1) return false;
    for (auto& edge : op->_inputs)
        if (edge.is_control()) return false;
    return true;
}

// Planning owns one additional reference. Do not remove a value if a Python
// holder, another reader, an alias, or a retained graph can still observe it.
bool exclusive(Var* value, Op* consumer) {
    if (value->is_finished() || value->holder || value->allocator || value->mem_ptr
            || value->is_sharing() || value->share_next || value->flag(VarFlags::_kept)
            || value->flags.get(NodeFlags::_fetch) || value->_outputs.size() != 1
            || value->_outputs.front().node != consumer || !value->input()) return false;
    auto* producer = value->input();
    const int internal = 1 + (!producer->is_stop_grad() && producer->liveness.forward.active());
    return value->liveness.forward.count() == internal;
}

bool dense_operand(Var* v, Var* output) {
    return v->dtype() == output->dtype() && v->device_id == output->device_id
        && v->is_contiguous() && !v->storage_offset_bytes
        && (!v->placement.explicit_backend || v->placement.device.backend == BackendId::Rocm);
}

void linear_activation_pass(Var* product, Var* output, const void* bias, int width,
        HipblasLtEpilogue epilogue, hipStream_t stream) {
    const auto status = output->dtype() == ns_float32
        ? hip_linear_bias_act_f32(product->ptr<float>(), output->ptr<float>(), static_cast<const float*>(bias),
            output->num, width, epilogue, stream)
        : hip_linear_bias_act_cast(product->mem_ptr, bias, output->mem_ptr,
            output->num, width, output->dtype() == ns_bfloat16, false, epilogue, stream);
    CHECK(status == hipSuccess) << hipGetErrorString(status);
}
} // namespace

HipblasLinearBiasOp::HipblasLinearBiasOp(Var* x, Var* weight, Var* bias)
    : x(x), weight(weight), bias(bias), activation_input(nullptr) {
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

HipblasLinearBiasOp::HipblasLinearBiasOp(Var* input, int activation)
    : x(nullptr), weight(nullptr), bias(nullptr), activation_input(input),
      epilogue(static_cast<HipblasLtEpilogue>(activation)) {
    USER_CHECK(epilogue == HipblasLtEpilogue::Relu || epilogue == HipblasLtEpilogue::GeluTanh
        || epilogue == HipblasLtEpilogue::Silu) << "invalid hipBLASLt activation";
    USER_CHECK(input->is_stop_grad() && input->is_contiguous()
        && (input->dtype() == ns_float32 || input->dtype() == ns_float16 || input->dtype() == ns_bfloat16))
        << "hipBLASLt activation requires dense FP16, BF16 or FP32 inference input";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    set_flag(OpFlags::_has_gopt);
    y = create_output(nullptr, input->dtype());
}

void HipblasLinearBiasOp::graph_optimize() {
    auto* value = activation_input;
    if (!value || !plain_inputs(this, 1) || !exclusive(value, this)) return;
    auto* producer = value->input();
    auto* product = value;
    Var* b = nullptr;
    auto* add = dynamic_cast<BinaryOp*>(producer);
    if (add) {
        // The only separate add with the same rounding as a biased Lt
        // epilogue is FP32 (the biased low-precision op has one rounding).
        if (y->dtype() != ns_float32 || add->ns != ns_add || !plain_inputs(add, 2)) return;
        product = add->x;
        auto* expanded = add->y;
        if (!exclusive(product, add) || product->shape != value->shape
                || expanded->is_finished() || !expanded->input()) return;
        auto* broadcast = dynamic_cast<BroadcastToOp*>(expanded->input());
        if (!broadcast || !plain_inputs(broadcast, 1)) return;
        b = broadcast->x;
        if (b->shape.size() != 1 || !expanded->is_sharing() || expanded->share_src != b
                || expanded->share_offset || expanded->shape != value->shape
                || expanded->storage_stride(expanded->shape.size() - 1) != 1) return;
        for (int i = 0; i + 1 < expanded->shape.size(); ++i)
            if (expanded->storage_stride(i) != 0) return;
        producer = product->input();
    }
    Var* a;
    Var* w;
    if (auto* linear = dynamic_cast<HipblasLinearBiasOp*>(producer)) {
        if (add || linear->epilogue != HipblasLtEpilogue::None || !plain_inputs(linear, 3)) return;
        a = linear->x;
        w = linear->weight;
        b = linear->bias;
    } else if (auto* matmul = dynamic_cast<HipblasMatmulOp*>(producer)) {
        if (!plain_inputs(matmul, 2) || matmul->trans_a || !matmul->trans_b) return;
        a = matmul->a;
        w = matmul->b;
    } else return;
    if (producer->requested_backend() != BackendId::Rocm || !dense_operand(a, y) || !dense_operand(w, y)
            || !dense_operand(product, y) || !product->is_stop_grad()
            || w->shape.size() != 2 || a->shape.size() < 2
            || w->shape[0] < 16 || w->shape[0] > INT_MAX || w->shape[1] <= 0 || w->shape[1] > INT_MAX
            || (b && (!dense_operand(b, y) || b->shape != NanoVector{w->shape[0]}))) return;
    const auto rows = a->num / w->shape[1];
    const bool row_gemv = rows == 1 && y->dtype() != ns_float32
        && hip_row_gemv_supported(y->device_id, w->shape[0], w->shape[1]);
    if (!row_gemv && (rows < 16 || rows > INT_MAX || double(rows) * w->num < (1 << 24))) return;
    // Use the original GEMM's precision policy, including if it changes
    // between Linear construction and its activation.
    float32_precision = producer->float32_precision;
    x = a;
    weight = w;
    bias = b;
    activation_input = nullptr;
    if (b) set_inputs({a, w, b});
    else set_inputs({a, w});
    // Planning holds the retired Vars until submission. Detach their ops so
    // weak-sync cannot rediscover the redundant GEMM from its operands.
    if (add) add->release_inputs();
    producer->release_inputs();
    LOGvv << "ROCm linear activation epilogue" << int(epilogue) << "bias" << (b != nullptr)
          << "geometry" << rows << w->shape[0] << w->shape[1] << "dtype" << y->dtype();
}

void HipblasLinearBiasOp::infer_shape() {
    if (activation_input) {
        y->set_shape(activation_input->shape);
        return;
    }
    USER_CHECK(x->shape.size() >= 2 && weight->shape.size() == 2
        && x->shape[x->shape.size()-1] == weight->shape[1]
        && (!bias || bias->shape == NanoVector{weight->shape[0]}))
        << "invalid hipBLAS biased linear dimensions";
    NanoVector out;
    for (uint i=0; i+1<x->shape.size(); ++i) out.push_back(x->shape[i]);
    out.push_back(weight->shape[0]);
    y->set_shape(out);
}

void HipblasLinearBiasOp::run() {
    if (!y->num) return;
    if (activation_input) {
        auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(y->device_id));
        linear_activation_pass(activation_input, y, nullptr, 1, epilogue, stream);
        return;
    }
    int64 n64 = weight->shape[0], k64 = weight->shape[1], m64 = y->num/n64;
    USER_CHECK(n64 > 0 && k64 > 0 && m64 > 0 && n64 <= INT_MAX && k64 <= INT_MAX && m64 <= INT_MAX)
        << "hipBLAS biased linear dimensions must fit positive int32";
    int m = int(m64), n = int(n64), k = int(k64), device = y->device_id;
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
    const bool bf16 = x->dtype() == ns_bfloat16;
    const bool fp32 = x->dtype() == ns_float32;
    const auto type = fp32 ? HIP_R_32F : (bf16 ? HIP_R_16BF : HIP_R_16F);
    if (!fp32 && m == 1 && y->is_stop_grad() && !y->flag(VarFlags::_graph_freed)
            && x->is_contiguous() && weight->is_contiguous() && (!bias || bias->is_contiguous())
            && ((uintptr_t(x->mem_ptr) | uintptr_t(weight->mem_ptr)) & 15) == 0
            && hip_row_gemv_supported(device, n, k)) {
        auto status = hip_linear_row_gemv(x->mem_ptr, weight->mem_ptr, y->mem_ptr,
            n, k, bf16, stream, bias ? bias->mem_ptr : nullptr, epilogue);
        CHECK(status == hipSuccess) << hipGetErrorString(status);
        return;
    }
    if (epilogue != HipblasLtEpilogue::None) {
        auto fallback = [&] {
            if (fp32) {
                auto* output = y->ptr<float>();
                const bool biased_lt = bias && float32_matmul_tier() == F32_HIGHEST
                    && n64 >= 2 * k64 && y->num >= (1LL << 20) && double(y->num) * k >= (1LL << 27)
                    && try_hipblaslt_gemm(device, stream, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k,
                        weight->mem_ptr, k, x->mem_ptr, k, output, n, type, type, bias->mem_ptr);
                if (!biased_lt)
                    hipblas_sgemm_policy(device, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k,
                        weight->ptr<float>(), k, x->ptr<float>(), k, output, n, true);
                linear_activation_pass(y, y, bias && !biased_lt ? bias->mem_ptr : nullptr, n,
                    epilogue, stream);
            } else if (bias) {
                if (try_hipblaslt_gemm(device, stream, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k,
                        weight->mem_ptr, k, x->mem_ptr, k, y->mem_ptr, n, type, type, bias->mem_ptr)) {
                    linear_activation_pass(y, y, nullptr, n, epilogue, stream);
                } else {
                    Allocation accumulated(runtime_executor().temp_allocator, y->num*sizeof(float));
                    hipblas_mixed_gemm(device, stream, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k,
                        weight->mem_ptr, k, x->mem_ptr, k, accumulated.ptr, n, bf16);
                    auto status = hip_linear_bias_act_cast(accumulated.ptr, bias->mem_ptr, y->mem_ptr,
                        y->num, n, bf16, true, epilogue, stream);
                    CHECK(status == hipSuccess) << hipGetErrorString(status);
                }
            } else {
                const float alpha = 1, beta = 0;
                auto narrow = bf16 ? hipblas_gemm_types::bf16 : hipblas_gemm_types::f16;
                check_hipblas(hipblasGemmEx(hipblas_bind_stream(device), HIPBLAS_OP_T, HIPBLAS_OP_N,
                    n, m, k, &alpha, weight->mem_ptr, narrow, k, x->mem_ptr, narrow, k, &beta,
                    y->mem_ptr, narrow, n, hipblas_gemm_types::compute_f32, HIPBLAS_GEMM_DEFAULT),
                    "hipBLAS linear activation fallback");
                linear_activation_pass(y, y, nullptr, n, epilogue, stream);
            }
        };
        if ((!fp32 || float32_matmul_tier() == F32_HIGHEST)
                && try_hipblaslt_gemm(device, stream, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k,
                    weight->mem_ptr, k, x->mem_ptr, k, y->mem_ptr, n, type, type,
                    bias ? bias->mem_ptr : nullptr, epilogue, fallback)) return;
        fallback();
        return;
    }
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
    USER_CHECK(epilogue == HipblasLtEpilogue::None) << "hipBLASLt activation is inference-only";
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
#endif // IS_ROCM
