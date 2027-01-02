// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_indexing_rope_hooks.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include <cmath>
#include <limits>
#include <map>
#include <tuple>

#if defined(IS_CUDA) && !defined(IS_COREX)

namespace jittor {
using namespace compat_fast_detail;

namespace {

auto make_infer_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");
auto make_infer_strided_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&, bool>("code");
auto make_infer_native_cuda_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    NativeCudaCode>("code");

const string* masked_softmax_code = nullptr;
const string* masked_value_code = nullptr;

inline Op* pending_producer_op(Var* var) {
    return var->is_finished() ? nullptr : var->input();
}

const NanoVector* infer_transpose_axes(Op* op) {
    if (auto* transpose = dynamic_cast<TransposeOp*>(op)) return &transpose->axes;
    if (auto* transpose = dynamic_cast<FuseTransposeOp*>(op)) return &transpose->axes;
    return nullptr;
}

Var* unbroadcast(Var* value) {
    while (auto* op = pending_producer_op(value)) {
        if (!op->is_op(op_ids::broadcast_to()) || op->_inputs.size() != 1) break;
        value = op->input(0);
    }
    return value;
}

bool read_scalar(Var* value, float& scalar) {
    value = unbroadcast(value);
    auto* op = pending_producer_op(value);
    if (!op || !op->is_op(op_ids::array()) || value->num != 1 || value->dtype() != ns_float32
            || !can_read_original_storage(value))
        return false;
    auto* array = static_cast<ArrayOp*>(op);
    if (!array->host_value_known()) return false;
    scalar = *array->ptr<float>();
    return std::isfinite(scalar);
}

bool accepts_score_operand(Var* operand, Var* scores) {
    const int rank = operand->shape.size();
    if (rank > 4 || !operand->is_contiguous() || !can_read_original_storage(operand)
            || !operand->placement.explicit_backend || operand->placement != scores->placement)
        return false;
    for (int i = 0; i < rank; ++i)
        if (operand->shape[i] != 1 && operand->shape[i] != scores->shape[4 - rank + i])
            return false;
    return true;
}

// A bool comparison against a host zero commonly masks a slice of a
// precomputed attention bias. Read that slice directly, with its strides,
// instead of materializing a dense inverted copy.
Var* inverted_mask_source(Var* mask, Var* scores) {
    if (!can_read_original_storage(mask)) return nullptr;
    auto* comparison = pending_producer_op(mask);
    if (!comparison || !comparison->is_op(op_ids::binary()) || comparison->ns != ns_equal
            || comparison->_inputs.size() != 2) return nullptr;
    Var* source = comparison->input(0);
    Var* zero = unbroadcast(comparison->input(1));
    if (source->dtype() != ns_bool || source->shape != mask->shape
            || source->shape.size() > 4 || source->placement != scores->placement
            || !can_read_original_storage(source)
            || !(zero->dtype().is_int() || zero->dtype() == ns_bool)
            || zero->num != 1 || !can_read_original_storage(zero)) return nullptr;
    auto* producer = pending_producer_op(zero);
    if (!producer || !producer->is_op(op_ids::array())) return nullptr;
    auto* literal = static_cast<ArrayOp*>(producer);
    if (!literal->host_value_known()) return nullptr;
    const auto* bytes = literal->ptr<unsigned char>();
    for (size_t i = 0; i < size_t(zero->dsize()); ++i)
        if (bytes[i]) return nullptr;
    return source;
}

VarPtr try_masked_row_softmax(Var* scores) {
    if (!masked_softmax_code || scores->dtype() != ns_float32
            || !scores->placement.explicit_backend || scores->placement.device.backend != BackendId::Cuda
            || scores->shape.size() != 4 || scores->shape[2] > 4 || scores->shape[3] > 2048
            || scores->num <= 0 || scores->num > std::numeric_limits<int>::max()
            || !can_read_original_storage(scores))
        return {};
    auto* addition = pending_producer_op(scores);
    if (!addition || !addition->is_op(op_ids::binary()) || addition->ns != ns_add
            || addition->_inputs.size() != 2)
        return {};
    Var* masked = addition->input(0);
    Var* bias = unbroadcast(addition->input(1));
    auto* selection = pending_producer_op(masked);
    static const OpId ternary = get_op_id("ternary");
    if (!selection || !selection->is_op(ternary) || selection->_inputs.size() != 3
            || !can_read_original_storage(masked) || bias->dtype() != ns_float32
            || !accepts_score_operand(bias, scores))
        return {};
    Var* mask = unbroadcast(selection->input(0));
    Var* scaled = selection->input(2);
    float fill;
    if (mask->dtype() != ns_bool || !accepts_score_operand(mask, scores)
            || !read_scalar(selection->input(1), fill) || !can_read_original_storage(scaled))
        return {};
    auto* multiplication = pending_producer_op(scaled);
    if (!multiplication || !multiplication->is_op(op_ids::binary())
            || multiplication->ns != ns_multiply || multiplication->_inputs.size() != 2)
        return {};
    Var* unscaled = multiplication->input(0);
    float scale;
    if (unscaled->dtype() != ns_float32 || unscaled->shape != scores->shape
            || !accepts_score_operand(unscaled, scores) || !read_scalar(multiplication->input(1), scale))
        return {};
    Var* inverted = inverted_mask_source(mask, scores);
    return make_infer_strided_code(
        scores->shape, ns_float32, {unscaled, inverted ? inverted : mask, bias},
        masked_softmax_code,
        DataMap{{"scale", scale}, {"fill", fill}, {"invert_mask", bool(inverted)}},
        "cuda", true);
}

void bind_masked_row_softmax_impl(const string& header, const string& source, const string& project) {
    masked_softmax_code = &code_source_token(header, source);
    masked_value_code = &code_source_token(header, project);
}

VarPtr try_masked_attention_value_impl(Var* probabilities, Var* value) {
    if (!masked_value_code || probabilities->shape.size() != 4 || value->shape.size() != 4
            || probabilities->shape[2] > 4 || probabilities->shape[3] > 512
            || value->shape[3] < 32 || value->shape[3] > 256 || value->storage_stride(3) != 1
            || float32_matmul_tier() != F32_HIGHEST || !can_read_original_storage(probabilities))
        return {};
    auto* op = pending_producer_op(probabilities);
    static const auto code = get_op_id("code");
    if (!op || !op->is_op(code)) return {};
    auto* softmax = static_cast<CodeOp*>(op);
    if (softmax->prepared_cuda_source != masked_softmax_code || softmax->_inputs.size() != 3)
        return {};
    auto shape = probabilities->shape;
    return make_infer_strided_code(
        {shape[0], shape[1], shape[2], value->shape[3]}, ns_float32,
        {softmax->input(0), softmax->input(1), softmax->input(2), value},
        masked_value_code, DataMap(softmax->data), "cuda", true);
}

const string* inference_code_source(PyObject* source, PyObject* header) {
    USER_CHECK(PyUnicode_CheckExact(source) && PyUnicode_CheckExact(header))
        << "inference code sources and headers must be strings";
    struct Entry {
        PyObject* source = nullptr;
        PyObject* header = nullptr;
        const string* token = nullptr;
    };
    // The Python source owners are immutable strings. The actual token
    // remains valid while a queued operator owns it after this entry is reused.
    static Entry recent[16]{};
    static unsigned next = 0;
    const string* token = nullptr;
    for (const auto& entry : recent)
        if (entry.source == source && entry.header == header) {
            token = entry.token;
            break;
        }
    if (!token) {
        Py_ssize_t source_size, header_size;
        const char* source_text = PyUnicode_AsUTF8AndSize(source, &source_size);
        if (!source_text) throw std::invalid_argument("invalid CUDA source text");
        USER_CHECK(source_size) << "inference code requires a CUDA source";
        const char* header_text = PyUnicode_AsUTF8AndSize(header, &header_size);
        if (!header_text) throw std::invalid_argument("invalid CUDA header text");
        token = &code_source_token(string(header_text, header_size), string(source_text, source_size));
        auto& entry = recent[next];
        Py_XDECREF(entry.source);
        Py_XDECREF(entry.header);
        Py_INCREF(source);
        Py_INCREF(header);
        entry = {source, header, token};
        next = (next + 1) % 16;
    }
    return token;
}

VarHolder* cuda_inference_unary_code_impl(VarHolder* input, PyObject* source, PyObject* header,
                                          bool plain_row_softmax, PyObject* scaled_source) {
    USER_CHECK(runtime_flag_no_grad()) << "unary inference code requires no_grad";
    auto* value = input->grad_input();
    if (plain_row_softmax && !graph_capture_active()) {
        if (auto fused = try_masked_row_softmax(value))
            return new VarHolder(std::move(fused));
        // The scalar multiply rounds at the same FP32 boundary in the
        // softmax kernel. Preserve the original multiply for any other
        // readers, and exclude storage that could have been overwritten.
        auto* multiply = pending_producer_op(value);
        if (scaled_source && scaled_source != Py_None && value->dtype() == ns_float32
                && !amp_reg && runtime_flag_cuda_kernel_math() == "strict"
                && value->is_contiguous() && can_read_original_storage(value)
                && multiply && multiply->is_op(op_ids::binary())
                && multiply->ns == ns_multiply && multiply->_inputs.size() == 2) {
            Var* scores = multiply->input(0);
            float scale;
            if (scores->dtype() == ns_float32 && scores->shape == value->shape
                    && scores->is_contiguous() && scores->placement == value->placement
                    && !((scores->storage_offset_bytes
                          | reinterpret_cast<uintptr_t>(scores->mem_ptr)) & 15)
                    && read_scalar(multiply->input(1), scale)) {
                const auto* token = inference_code_source(scaled_source, header);
                return new VarHolder(make_infer_prepared_code(value->shape, ns_float32,
                    {scores}, token, {{"scale", scale}}, ""));
            }
        }
    }
    const auto* token = inference_code_source(source, header);
    return new VarHolder(make_infer_prepared_code(
        value->shape, value->dtype(), {value}, token, {}, ""));
}

PyObject* cuda_inference_gelu_impl(PyObject* input, bool tanh) {
    if (runtime_flag_no_grad() && !amp_reg && !keep_graph && accelerator_backend_id() == BackendId::Cuda
            && PyObject_TypeCheck(input, &PyjtVarHolder.ht_type)
            && runtime_flag_cuda_kernel_math() == "strict") {
        auto* value = GET_RAW_PTR(VarHolder, input)->grad_input();
        const NanoString dt = value->dtype();
        if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                && value->num > 0 && value->is_contiguous()
                && value->storage_offset_bytes == 0
                && value->placement.explicit_backend
                && value->placement.device.backend == BackendId::Cuda) {
            const auto op = tanh ? FastUnaryOp::GeluTanh : FastUnaryOp::Gelu;
            NativeCudaCode kernel{run_eager_gelu, static_cast<int>(op), 0, 0.0};
            PyTensorFrontendScope scope(input);
            auto output = try_eager_cuda_code(value->shape, dt, &value, 1, kernel,
                                              "cuda_eager_gelu");
            if (!output)
                output = make_infer_native_cuda_code(value->shape, dt, {value}, kernel);
            return to_py_object<VarHolder*>(new VarHolder(std::move(output)));
        }
    }
    Py_RETURN_NONE;
}

PyObject* cuda_inference_layer_norm_impl(PyObject* like, Var* input, Var* weight, Var* bias,
                                         int64 width, double eps) {
    if (!runtime_flag_no_grad() || keep_graph || width < 128 || width > 4096 || width % 4
            || input->num <= 0 || input->num / width >= 1024
            || ((input->storage_offset_bytes | reinterpret_cast<uintptr_t>(input->mem_ptr)) & 15)
            || !input->placement.explicit_backend
            || input->placement.device.backend != BackendId::Cuda
            || accelerator_backend_id() != BackendId::Cuda
            || runtime_flag_cuda_kernel_math() != "strict")
        return nullptr;
    Var* inputs[] = {input, weight, bias};
    const size_t count = bias ? 3 : 2;
    for (size_t i = 0; i != count; ++i)
        if (inputs[i]->dtype() != ns_float32 || !inputs[i]->is_contiguous()
                || inputs[i]->placement != input->placement)
            return nullptr;
    NativeCudaCode kernel{run_eager_layer_norm, width, static_cast<int64>(count) - 2, eps};
    PyTensorFrontendScope scope(like);
    auto output = try_eager_cuda_code(input->shape, ns_float32, inputs, count, kernel,
                                      "cuda_eager_layer_norm");
    if (!output)
        output = make_infer_native_cuda_code(input->shape, ns_float32, {inputs, inputs + count}, kernel);
    return to_py_object<VarHolder*>(new VarHolder(std::move(output)));
}

VarPtr cuda_inference_row_linear_impl(Var* input, Var* weight) {
    if (!runtime_flag_no_grad() || amp_reg || keep_graph || !weight->is_finished() || !weight->mem_ptr)
        return {};
    Var* in_ready = input;
#if !defined(_WIN32)
    if (!in_ready->is_finished()) in_ready = unwrap_ready_cuda_view(input);
#endif
    if (!in_ready || !in_ready->is_finished() || !in_ready->mem_ptr) return {};
    const auto dtype = input->dtype();
    const int64 width = weight->shape[1], columns = weight->shape[0];
    if (dtype == ns_float32) {
        if (float32_matmul_tier() != F32_HIGHEST) return {};
        if (input->num == width
                && cuda_fast_row_product_f32_supports(static_cast<const float*>(in_ready->mem_ptr),
                    static_cast<const float*>(weight->mem_ptr), width, columns)) {
            const auto rank = input->shape.size();
            NanoVector shape;
            for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
            shape.push_back_check_overflow(columns);
            Var* inputs[] = {in_ready, weight};
            return try_eager_cuda_code(shape, ns_float32, inputs, 2,
                {run_eager_row_product, width, columns, 0.0}, "cuda_eager_linear");
        }
#if !defined(_WIN32)
        if (weight->dtype() == ns_float32 && width >= 32 && columns >= 1
                && input->num > width && input->num % width == 0
                && in_ready->is_contiguous() && weight->is_contiguous()) {
            const int64 rows = input->num / width;
            if (rows >= 2 && rows <= 1024 && fast_cublas_eager_can_launch(in_ready->device_id)) {
                const auto rank = input->shape.size();
                NanoVector shape;
                for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
                shape.push_back_check_overflow(columns);
                Var* inputs[] = {in_ready, weight};
                return try_eager_cuda_code(shape, ns_float32, inputs, 2,
                    {run_eager_sgemm_nt, rows, columns, 0.0}, "cuda_eager_sgemm");
            }
        }
#endif
        return {};
    }
    if ((dtype == ns_bfloat16 || dtype == ns_float16) && weight->dtype() == dtype
            && width >= 64 && (width & 7) == 0 && columns >= 64
            && input->num > 0 && input->num % width == 0) {
        const int64 rows = input->num / width;
        if (rows >= 1 && rows <= 4
                && ((reinterpret_cast<uintptr_t>(in_ready->mem_ptr) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(weight->mem_ptr) & 15u) == 0)) {
            const auto rank = input->shape.size();
            NanoVector shape;
            for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
            shape.push_back_check_overflow(columns);
            Var* inputs[] = {in_ready, weight};
            return try_eager_cuda_code(shape, dtype, inputs, 2,
                {run_eager_gemv_16f, rows, columns, 0.0}, "cuda_eager_gemv_16f");
        }
    }
    return {};
}

VarPtr cuda_inference_row_linear_bias_impl(Var* input, Var* weight, Var* bias) {
    if (!runtime_flag_no_grad() || amp_reg || keep_graph
            || !input->is_finished() || !weight->is_finished() || !bias->is_finished()
            || !input->mem_ptr || !weight->mem_ptr || !bias->mem_ptr)
        return {};
    const auto dtype = input->dtype();
    if ((dtype != ns_bfloat16 && dtype != ns_float16)
            || weight->dtype() != dtype || bias->dtype() != dtype)
        return {};
    const int64 width = weight->shape[1], columns = weight->shape[0];
    if (width < 64 || (width & 7) != 0 || columns < 64
            || input->num <= 0 || input->num % width != 0)
        return {};
    const int64 rows = input->num / width;
    if (rows < 1 || rows > 4
            || ((reinterpret_cast<uintptr_t>(input->mem_ptr) & 15u) != 0)
            || ((reinterpret_cast<uintptr_t>(weight->mem_ptr) & 15u) != 0))
        return {};
    const auto rank = input->shape.size();
    NanoVector shape;
    for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
    shape.push_back_check_overflow(columns);
    Var* inputs[] = {input, weight, bias};
    return try_eager_cuda_code(shape, dtype, inputs, 3,
        {run_eager_gemv_16f_bias, rows, columns, 0.0}, "cuda_eager_gemv_16f_bias");
}

VarHolder* cuda_inference_code_impl(NanoVector shape, NanoString dtype,
                                    vector<VarHolder*>&& inputs, PyObject* source, PyObject* header) {
    USER_CHECK(runtime_flag_no_grad()) << "inference code requires no_grad";
    vector<Var*> values;
    values.reserve(inputs.size());
    for (auto* input : inputs) values.push_back(input->grad_input());
    const auto* token = inference_code_source(source, header);
    return new VarHolder(make_infer_prepared_code(shape, dtype, std::move(values), token, {}, ""));
}

PyObject* cuda_dense_attention_code_impl(PyObject* query, PyObject* key, PyObject* value,
                                         PyObject* scale, bool grouped, PyObject* prepare) {
    if (!runtime_flag_no_grad() || amp_reg || keep_graph || graph_capture_active()
            || (scale != Py_None && !PyFloat_CheckExact(scale) && !PyLong_CheckExact(scale)))
        Py_RETURN_NONE;
    PyObject* operands[] = {query, key, value};
    Var* inputs[3];
    for (int i = 0; i < 3; ++i) {
        if (!PyObject_TypeCheck(operands[i], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
        auto* holder = GET_RAW_PTR(VarHolder, operands[i]);
        Var* input = inputs[i] = holder->var;
        if (!input->placement.explicit_backend || input->placement.device.backend != BackendId::Cuda
                || input->shape.size() != 4 || input->num <= 0 || !input->is_contiguous())
            Py_RETURN_NONE;
        if (holder->transpose_view_axes().size() || infer_transpose_axes(pending_producer_op(input)))
            Py_RETURN_NONE;
        if (i && (input->placement != inputs[0]->placement || input->dtype() != inputs[0]->dtype()))
            Py_RETURN_NONE;
    }
    const auto q = inputs[0]->shape;
    const auto k = inputs[1]->shape;
    const auto dtype = inputs[0]->dtype();
    if (q == k || k != inputs[2]->shape || q[0] != k[0] || q[3] != k[3]
            || (q[1] != k[1] && (!grouped || q[1] % k[1]))
            || (q[2] <= 32 && k[2] >= 256) || std::min(q[2], k[2]) >= 256)
        Py_RETURN_NONE;
    if (dtype != ns_float16 && (dtype != ns_bfloat16 || q[3] < 32)) Py_RETURN_NONE;
    const double factor = scale == Py_None ? std::pow(double(q[3]), -0.5) : PyFloat_AsDouble(scale);
    if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
    if (!std::isfinite(factor)) Py_RETURN_NONE;
    using Key = std::tuple<int, int, int64, int64, int64, int64, int64, int64, double>;
    static PyObject* owner = nullptr;
    static std::map<Key, const string*> sources;
    if (prepare != owner) {
        Py_INCREF(prepare);
        Py_XDECREF(owner);
        owner = prepare;
        sources.clear();
    }
    const int device = inputs[0]->placement.device.index;
    const int dtype_code = dtype == ns_bfloat16;
    const Key signature{device, dtype_code, q[0], q[1], k[1], q[2], k[2], q[3], factor};
    const auto found = sources.find(signature);
    const string* token;
    if (found != sources.end()) {
        token = found->second;
    } else {
        // The preparation callback may release the GIL.
        VarPtr held[] = {VarPtr(inputs[0]), VarPtr(inputs[1]), VarPtr(inputs[2])};
        (void)held;
        PyObjHolder compiled(PyObject_CallFunction(prepare, "iiLLLLLLd", device, dtype_code,
            static_cast<long long>(q[0]), static_cast<long long>(q[1]),
            static_cast<long long>(k[1]), static_cast<long long>(q[2]),
            static_cast<long long>(k[2]), static_cast<long long>(q[3]), factor));
        if (!compiled.obj) return nullptr;
        if (compiled.obj == Py_None) Py_RETURN_NONE;
        if (GET_RAW_PTR(VarHolder, query)->var != inputs[0]
                || GET_RAW_PTR(VarHolder, key)->var != inputs[1]
                || GET_RAW_PTR(VarHolder, value)->var != inputs[2])
            Py_RETURN_NONE;
        USER_CHECK(PyTuple_CheckExact(compiled.obj) && PyTuple_GET_SIZE(compiled.obj) == 2)
            << "attention preparation requires a source and a header";
        token = inference_code_source(
            PyTuple_GET_ITEM(compiled.obj, 0), PyTuple_GET_ITEM(compiled.obj, 1));
        if (owner == prepare) {
            if (sources.size() >= 512) sources.clear();
            sources.emplace(signature, token);
        }
    }
    PyTensorFrontendScope scope(query);
    return to_py_object<VarHolder*>(new VarHolder(
        make_infer_prepared_code(q, dtype, {inputs[0], inputs[1], inputs[2]}, token, {}, "")));
}

struct CudaIdxAttnInferHooksRegistrar {
    CudaIdxAttnInferHooksRegistrar() {
        CudaIdxAttnInferHooks hooks = {
            bind_masked_row_softmax_impl,
            try_masked_attention_value_impl,
            cuda_inference_unary_code_impl,
            cuda_inference_gelu_impl,
            cuda_inference_layer_norm_impl,
            cuda_inference_row_linear_impl,
            cuda_inference_row_linear_bias_impl,
            cuda_inference_code_impl,
            cuda_dense_attention_code_impl,
        };
        register_cuda_idx_attn_infer_hooks(hooks);
    }
} g_cuda_idx_attn_infer_hooks_registrar;

} // namespace
} // namespace jittor

#endif // defined(IS_CUDA) && !defined(IS_COREX)
