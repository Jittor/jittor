// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_indexing_rope_hooks.h"
#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
using namespace compat_fast_detail;

// Zero-initialized in .bss prior to any .init_array dynamic constructors.
IndexingRopeHooks g_indexing_rope_hooks;

void register_cuda_idx_cat_hooks(const CudaIdxCatHooks& hooks) noexcept {
    g_indexing_rope_hooks.cat = hooks;
}

void register_cuda_idx_rope_hooks(const CudaIdxRopeHooks& hooks) noexcept {
    g_indexing_rope_hooks.rope = hooks;
}

void register_cuda_idx_attn_infer_hooks(const CudaIdxAttnInferHooks& hooks) noexcept {
    g_indexing_rope_hooks.attn_infer = hooks;
}

void bind_masked_row_softmax(const string& header, const string& source, const string& project) {
    if (auto fn = g_indexing_rope_hooks.attn_infer.bind_masked_row_softmax)
        fn(header, source, project);
}

VarPtr try_masked_attention_value(Var* probabilities, Var* value) {
    if (auto fn = g_indexing_rope_hooks.attn_infer.try_masked_attention_value)
        return fn(probabilities, value);
    return {};
}

VarHolder* cuda_inference_unary_code(VarHolder* input, PyObject* source, PyObject* header,
                                     bool plain_row_softmax, PyObject* scaled_source) {
    if (auto fn = g_indexing_rope_hooks.attn_infer.inference_unary_code)
        return fn(input, source, header, plain_row_softmax, scaled_source);
    USER_CHECK(false) << "cuda_inference_unary_code requires CUDA backend";
    return nullptr;
}

PyObject* cuda_inference_gelu(PyObject* input, bool tanh) {
    if (auto fn = g_indexing_rope_hooks.attn_infer.inference_gelu)
        return fn(input, tanh);
    Py_RETURN_NONE;
}

PyObject* cuda_inference_layer_norm(PyObject* like, Var* input, Var* weight, Var* bias,
                                    int64 width, double eps) {
    if (auto fn = g_indexing_rope_hooks.attn_infer.inference_layer_norm)
        return fn(like, input, weight, bias, width, eps);
    return nullptr;
}

VarPtr cuda_inference_row_linear(Var* input, Var* weight) {
    if (auto fn = g_indexing_rope_hooks.attn_infer.inference_row_linear)
        return fn(input, weight);
    return {};
}

VarPtr cuda_inference_row_linear_bias(Var* input, Var* weight, Var* bias) {
    if (auto fn = g_indexing_rope_hooks.attn_infer.inference_row_linear_bias)
        return fn(input, weight, bias);
    return {};
}

VarHolder* cuda_inference_code(NanoVector shape, NanoString dtype,
                               vector<VarHolder*>&& inputs, PyObject* source, PyObject* header) {
    if (auto fn = g_indexing_rope_hooks.attn_infer.inference_code)
        return fn(shape, dtype, std::move(inputs), source, header);
    USER_CHECK(false) << "cuda_inference_code requires CUDA backend";
    return nullptr;
}

PyObject* cuda_dense_attention_code(PyObject* query, PyObject* key, PyObject* value,
                                    PyObject* scale, bool grouped, PyObject* prepare) {
    if (auto fn = g_indexing_rope_hooks.attn_infer.dense_attention_code)
        return fn(query, key, value, scale, grouped, prepare);
    Py_RETURN_NONE;
}

namespace compat_fast_detail {

PyObject* cuda_eager_stack_views(PyObject* tensors, int dim) {
    if (auto fn = g_indexing_rope_hooks.cat.eager_stack_views)
        return fn(tensors, dim);
    return none();
}

} // namespace compat_fast_detail

#ifdef IS_ACL
bool acl_try_var_std_ascendc(
    const void* x_ptr, void* out_ptr, int64 rows, int64 width,
    double correction, bool take_sqrt, NanoString dtype);

namespace {
bool acl_sole_builtin_var_std() {
    static uint64_t cached_epoch = 0;
    static bool cached_ok = false;
    uint64_t ep = kernel_registry_epoch();
    if (ep != cached_epoch) {
        cached_ok = !kernel_op_registered("math.var_std")
            || kernel_backend_sole_named_candidate(
                "math.var_std", "acl", "jittor.backends.acl.kernels.tensor",
                "var_std_acl", nullptr, {});
        cached_epoch = ep;
    }
    return cached_ok;
}
} // namespace
#endif

PyObject* cuda_eager_var_std_fast(
    PyObject* x, PyObject* dim_obj, double correction, bool keepdim, bool take_sqrt
) {
    if (auto fn = g_indexing_rope_hooks.cat.eager_var_std_fast)
        return fn(x, dim_obj, correction, keepdim, take_sqrt);
#ifdef IS_ACL
    if (keep_graph || save_mem || profiler_enable || amp_reg
            || graph_capture_active() || state_capture_active() || step_trace_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Acl)
        return none();
    if (!acl_sole_builtin_var_std())
        return none();
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id, true))
        return none();
    if (xv->placement.explicit_backend) {
        if (xv->placement.device.backend != BackendId::Acl) return none();
    } else if (!runtime_use_cuda()) {
        return none();
    }
    if (dev_id != current_device()) return none();
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend
            && (ambient.device.backend != BackendId::Acl
                || (ambient.device.index >= 0 && ambient.device.index != dev_id)))
        return none();
    const NanoString dt = xv->dtype();
    if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
        return none();
    const int nd = static_cast<int>(xv->shape.size());
    if (nd < 1 || xv->num <= 0) return none();

    int64 rows = 0;
    int64 width = 0;
    NanoVector out_shape;
    if (dim_obj == Py_None) {
        rows = 1;
        width = xv->num;
        if (keepdim) {
            for (int i = 0; i < nd; ++i) out_shape.push_back(1);
        }
    } else if (PyLong_CheckExact(dim_obj) && !PyBool_Check(dim_obj)) {
        int overflow = 0;
        int64 dim = PyLong_AsLongLongAndOverflow(dim_obj, &overflow);
        if (overflow) return none();
        if (dim < 0) dim += nd;
        if (dim != nd - 1) return none();
        width = xv->shape[nd - 1];
        rows = xv->num / width;
        for (int i = 0; i < nd - 1; ++i) out_shape.push_back(xv->shape[i]);
        if (keepdim) out_shape.push_back(1);
    } else {
        return none();
    }

    if (width < 1 || rows <= 0 || width > 65536)
        return none();

    VarPtr out;
    {
        FastEagerCudaScope scope(dev_id, true);
        out = alloc_cuda_var(out_shape, dt, dev_id, out_shape.size() == 0);
        StepTraceDirectOpScope trace(
            take_sqrt ? "acl_eager_std_fast" : "acl_eager_var_fast", dev_id, out->size);
        if (!acl_try_var_std_ascendc(
                xv->mem_ptr, out->mem_ptr, rows, width, correction, take_sqrt, dt))
            return none();
    }
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)dim_obj; (void)correction; (void)keepdim; (void)take_sqrt;
    return none();
#endif
}

PyObject* cuda_eager_sum_lastdim(PyObject* x, int64 dim, bool keepdim) {
    if (auto fn = g_indexing_rope_hooks.cat.eager_sum_lastdim)
        return fn(x, dim, keepdim);
    return none();
}

} // namespace jittor
