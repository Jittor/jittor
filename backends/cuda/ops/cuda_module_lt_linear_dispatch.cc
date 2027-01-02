// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA cuBLASLt biased linear inference and fused activation epilogue dispatch.

#if defined(IS_CUDA) && !defined(IS_COREX)

#include "ops/cuda_module_dispatch_common.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "ops/composite/code_linear_epilogue.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/graph_capture.h"
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);

namespace cuda_module_dispatch {
namespace {

PyObject* lt_linear_header = nullptr;
PyObject* lt_linear_source_fn = nullptr;
PyObject* lt_linear_act_build_fn = nullptr;
PyObject* partial_type = nullptr;
PyObject* residual_offers = nullptr;
PyObject* fuse_activation_key = nullptr;
std::map<std::tuple<int64, int64, int64, uint32, bool, string>, const string*> lt_linear_sources;
string lt_linear_header_text;

auto make_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");

bool lt_linear_layout(Var* a, Var* w, Var* b, NanoString dtype) {
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16) return false;
    for (Var* operand : {a, w, b})
        if (!var_on_cuda_or_ambient(operand) || operand->placement != a->placement
                || operand->device_id != a->device_id || operand->dtype() != dtype
                || !operand->is_contiguous() || operand->storage_offset_bytes)
            return false;
    int rank = a->shape.size();
    if (w->shape.size() != 2 || b->shape.size() != 1 || rank < 2) return false;
    int64 cin = w->shape[1], cout = w->shape[0];
    return a->shape[rank - 1] == cin && b->shape[0] == cout
        && a->num > 0 && cin > 0 && cout > 0;
}

PyObject* build_lt_linear_inference(PyObject* module, PyObject* x, PyObject* weight, PyObject* bias,
                                    int64 rows, int64 cin, int64 cout,
                                    NanoString dtype, bool capture, const string& act) {
    if (!lt_linear_source_fn || !lt_linear_header || lt_linear_header_text.empty()) return nullptr;
    if (linear_dispatch_active(x, weight, bias)) {
        if (!module) Py_RETURN_NONE;
        return nullptr;
    }
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = GET_RAW_PTR(VarHolder, bias);
    Var* a = xh->var;
    Var* w = wh->var;
    Var* b = bh->var;
    auto key = std::make_tuple(rows, cin, cout, dtype.data, capture, act);
    auto found = lt_linear_sources.find(key);
    if (found == lt_linear_sources.end()) {
        VarPtr input_pin(a), weight_pin(w), bias_pin(b);
        const auto input_shape = a->shape;
        const auto placement = a->placement;
        const auto device = a->device_id;
        const auto epoch = kernel_registry_epoch();
        const int saved_keep_graph = keep_graph;
        const bool capturing_graph = graph_capture_active();
        const bool capturing_state = state_capture_active();
        Py_INCREF(lt_linear_source_fn);
        PyObjHolder generator(lt_linear_source_fn);
        Py_INCREF(lt_linear_header);
        PyObjHolder header(lt_linear_header);
        string source_text;
        {
            PyObjHolder src(PyObject_CallFunction(generator.obj, "LLLsOs",
                (long long)rows, (long long)cin, (long long)cout, dtype.to_cstring(),
                capture ? Py_True : Py_False, act.c_str()));
            if (!src.obj) return nullptr;
            Py_ssize_t size;
            const char* text = PyUnicode_AsUTF8AndSize(src.obj, &size);
            if (!text) return nullptr;
            source_text.assign(text, size);
        }
        a = xh->var;
        w = wh->var;
        b = bh->var;
        if (linear_dispatch_active(x, weight, bias) || epoch != kernel_registry_epoch()
                || a != input_pin.ptr || w != weight_pin.ptr || b != bias_pin.ptr
                || !linear_operands_current(module, weight, bias)
                || lt_linear_source_fn != generator.obj || lt_linear_header != header.obj
                || !runtime_flag_no_grad() || amp_reg
                || !runtime_flag_use_cuda() || backend_deterministic_algorithms_enabled()
                || keep_graph != saved_keep_graph || graph_capture_active() != capturing_graph
                || state_capture_active() != capturing_state
                || !lt_linear_layout(a, w, b, dtype) || a->shape != input_shape
                || a->placement != placement || a->device_id != device
                || w->shape[1] != cin || w->shape[0] != cout || a->num / cin != rows) {
            if (!module) Py_RETURN_NONE;
            return nullptr;
        }
        const auto& source = code_source_token(lt_linear_header_text, source_text);
        found = lt_linear_sources.emplace(key, &source).first;
    }
    int rank = a->shape.size();
    NanoVector shape;
    for (int i = 0; i < rank - 1; i++) shape.push_back(a->shape[i]);
    shape.push_back(cout);
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    VarPtr out_vp;
    {
        GraphEntryScope entry{true};
        out_vp = make_prepared_code(shape, dtype, {a, w, b}, found->second, {}, "");
        out_vp->set_stop_grad();
        if (act.empty() && rows >= 16 && !capture
                && runtime_flag_no_grad() && !amp_reg && keep_graph == 0
                && !graph_capture_active() && !state_capture_active()
                && !backend_deterministic_algorithms_enabled()
                && accelerator_backend_id() == BackendId::Cuda
                && out_vp && !out_vp->is_finished()) {
            if (auto* cop = dynamic_cast<CodeOp*>(out_vp->input())) {
                cop->enable_fused_epilogue();
                auto& offer = ensure_code_linear_epilogue(cop).offer;
                offer.rows = rows;
                offer.cin = cin;
                offer.cout = cout;
                offer.dtype = dtype;
                offer.x_ver_token = a->peek_storage_version();
                offer.w_ver_token = w->peek_storage_version();
                offer.b_ver_token = b->peek_storage_version();
                offer.x_ver = offer.x_ver_token
                    ? offer.x_ver_token->value.load(std::memory_order_relaxed) : 0;
                offer.w_ver = offer.w_ver_token
                    ? offer.w_ver_token->value.load(std::memory_order_relaxed) : 0;
                offer.b_ver = offer.b_ver_token
                    ? offer.b_ver_token->value.load(std::memory_order_relaxed) : 0;
                offer.capture = capture;
                offer.active = true;
            }
        }
    }
    return to_py_object<VarHolder*>(new VarHolder(move(out_vp)));
}

} // namespace

void bind_lt_linear_dispatch(PyObject* dispatch_parts) {
    bind_part(dispatch_parts, lt_linear_header, "lt_linear_header");
    bind_part(dispatch_parts, lt_linear_source_fn, "lt_linear_source");
    bind_part(dispatch_parts, lt_linear_act_build_fn, "lt_linear_act_build");
    bind_part(dispatch_parts, partial_type, "partial");
    bind_part(dispatch_parts, residual_offers, "residual_offers");
    lt_linear_header_text.clear();
    if (lt_linear_header && PyUnicode_Check(lt_linear_header)) {
        Py_ssize_t size;
        const char* text = PyUnicode_AsUTF8AndSize(lt_linear_header, &size);
        if (text) lt_linear_header_text.assign(text, size);
        else PyErr_Clear();
    }
    lt_linear_sources.clear();
}

bool lt_linear_ready() {
    return lt_linear_source_fn && !lt_linear_header_text.empty();
}

PyObject* biased_linear_inference(PyObject* module, PyObject* x, PyObject* weight, PyObject* bias) {
    if (GET_RAW_PTR(VarHolder, x)->var->dtype() == ns_bfloat16) {
        if (keep_graph || graph_capture_active()
                || !standard_linear_bindings(module, x, weight, bias)
                || !lt_linear_source_fn || !PyFunction_Check(lt_linear_source_fn))
            return nullptr;
        Py_INCREF(lt_linear_source_fn);
        PyObjHolder source(lt_linear_source_fn);
        PyObject* globals = PyFunction_GetGlobals(source.obj);
        if (PyDict_GetItemString(globals, "_source") != lt_linear_source_fn
                || PyDict_GetItemString(globals, "_HEADER") != lt_linear_header)
            return nullptr;
    }
    if (!linear_operands_current(module, weight, bias) || !runtime_flag_no_grad()
            || amp_reg || torch_dispatch_mode_active || !runtime_flag_use_cuda()) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    Var* b = GET_RAW_PTR(VarHolder, bias)->var;
    const NanoString dtype = a->dtype();
    if (!lt_linear_layout(a, w, b, dtype)) return nullptr;
    int64 cin = w->shape[1], cout = w->shape[0];
    int64 rows = a->num / cin;
    const bool large_enough = double(a->num) * cout >= (1 << 18);
    if (backend_deterministic_algorithms_enabled()) return nullptr;
    if (dtype == ns_bfloat16 && (keep_graph || graph_capture_active() || !large_enough))
        return nullptr;
    if (dtype == ns_float16 || dtype == ns_bfloat16) {
        PyTensorFrontendScope scope(x, nullptr, 0, false);
        if (linear_dispatch_active(x, weight, bias)) {
            if (!module) Py_RETURN_NONE;
            return nullptr;
        }
        if (auto output = cuda_inference_row_linear_bias(a, w, b))
            return to_py_object<VarHolder*>(new VarHolder(move(output)));
    }
    if (!large_enough) return nullptr;
    bool half = dtype == ns_float16;
    bool capture = half && keep_graph == 2;
    PyObject* y = build_lt_linear_inference(module, x, weight, bias, rows, cin, cout, dtype, capture, "");
    if (!y || !module) return y;
    {
        GraphEntryScope entry{true};
        Var* yv = GET_RAW_PTR(VarHolder, y)->var;
        auto* ycop = yv && !yv->is_finished() ? dynamic_cast<CodeOp*>(yv->input()) : nullptr;
        if (ycop && ycop->fusion_role() == FusionRole::kEpilogueFusible
                && peek_code_linear_epilogue_offer(ycop) != nullptr) {
            return y;
        }
    }
    if (rows >= 16 && lt_linear_act_build_fn && partial_type) {
        PyObjHolder holder(y);
        PyObjHolder build(PyObject_CallFunction(
            partial_type, "OOOOLLLOO", lt_linear_act_build_fn, x, weight, bias,
            (long long)rows, (long long)cin, (long long)cout,
            half ? Py_True : Py_False, capture ? Py_True : Py_False));
        if (!build.obj) return nullptr;
        if (!fuse_activation_key) fuse_activation_key = PyUnicode_InternFromString("_fuse_activation");
        PyObjHolder id(PyLong_FromLongLong(GET_RAW_PTR(VarHolder, y)->var->id));
        PyObjHolder entry(PyTuple_Pack(2, id.obj, build.obj));
        PyObject** ydict = _PyObject_GetDictPtr(y);
        if (!ydict) return nullptr;
        if (!*ydict) *ydict = PyDict_New();
        if (!*ydict || PyDict_SetItem(*ydict, fuse_activation_key, entry.obj) < 0) return nullptr;
        Py_INCREF(y);
        return y;
    }
    return y;
}

PyObject* build_lt_linear_inference_shared(PyObject* x, PyObject* weight, PyObject* bias,
                                           PyObject* header, PyObject* source_fn) {
    bool source_updated = false;
    if (!lt_linear_source_fn && source_fn && source_fn != Py_None) {
        assign_ref(lt_linear_source_fn, source_fn);
        source_updated = true;
    }
    if ((!lt_linear_header || lt_linear_header_text.empty())
            && header && PyUnicode_Check(header)) {
        Py_ssize_t sz = 0;
        const char* ptr = PyUnicode_AsUTF8AndSize(header, &sz);
        if (ptr) {
            if (lt_linear_header != header) {
                assign_ref(lt_linear_header, header);
                source_updated = true;
            }
            lt_linear_header_text.assign(ptr, sz);
        }
    }
    if (source_updated) {
        lt_linear_sources.clear();
    }
    if (!lt_linear_source_fn || lt_linear_header_text.empty()) return nullptr;
    if (GET_RAW_PTR(VarHolder, x)->var->dtype() == ns_bfloat16
            && (source_fn != lt_linear_source_fn || header != lt_linear_header || !runtime_flag_use_cuda()))
        return nullptr;
    TensorPlacementScope place(GET_RAW_PTR(VarHolder, x)->var->placement);
    return biased_linear_inference(nullptr, x, weight, bias);
}

PyObject* try_build_lt_linear_epilogue_consumer(PyObject* x, const char* act,
                                                int unary_op_id, PyObject* frontend_type) {
    if (!x || !act || !is_var(x)) return nullptr;
    if (!is_canonical_plain_torch_type(Py_TYPE(x), true)) return nullptr;
    const bool is_relu = (std::strcmp(act, "relu") == 0);
    const bool is_gelu_tanh = !is_relu && (std::strcmp(act, "gelu_tanh") == 0);
    if (!is_relu && !is_gelu_tanh) return nullptr;
    if (!lt_linear_source_fn || lt_linear_header_text.empty()) return nullptr;
    if (!runtime_flag_no_grad() || amp_reg || keep_graph != 0
            || graph_capture_active() || state_capture_active()
            || backend_deterministic_algorithms_enabled()
            || accelerator_backend_id() != BackendId::Cuda
            || !runtime_flag_use_cuda())
        return nullptr;
    if (residual_offers && PyDict_GET_SIZE(residual_offers) != 0) return nullptr;
    if (is_relu) {
        if (kernel_op_registered("nn.relu")) return nullptr;
    } else {
        if (!gelu_cuda_epilogue_override_ok()) return nullptr;
    }
    if (PyFunction_Check(lt_linear_source_fn)) {
        PyObject* globals = PyFunction_GetGlobals(lt_linear_source_fn);
        if (globals) {
            if (PyDict_GetItemString(globals, "_source") != lt_linear_source_fn)
                return nullptr;
            if (lt_linear_header
                    && PyDict_GetItemString(globals, "_HEADER") != lt_linear_header)
                return nullptr;
        }
    }

    int64 offer_rows = 0, offer_cin = 0, offer_cout = 0;
    NanoString offer_dtype{};
    bool offer_capture = false;
    NanoVector x_shape;
    {
        GraphEntryScope entry{true};
        Var* xv = GET_RAW_PTR(VarHolder, x)->var;
        if (!xv || xv->is_finished() || !xv->is_stop_grad()
                || !var_on_cuda_or_ambient(xv)
                || !xv->is_contiguous() || xv->storage_offset_bytes != 0
                || xv->has_dynamic_shape() || xv->has_unresolved_storage_layout())
            return nullptr;
        auto* prod = dynamic_cast<CodeOp*>(xv->input());
        const auto* offer = (prod && prod->fusion_role() == FusionRole::kEpilogueFusible)
            ? peek_code_linear_epilogue_offer(prod) : nullptr;
        if (!offer)
            return nullptr;
        if (offer->capture || offer->rows < 16 || offer->dtype != xv->dtype())
            return nullptr;
        offer_rows = offer->rows;
        offer_cin = offer->cin;
        offer_cout = offer->cout;
        offer_dtype = offer->dtype;
        offer_capture = offer->capture;
        x_shape = xv->shape;
    }

    const string act_str(act);
    auto key = std::make_tuple(
        offer_rows, offer_cin, offer_cout, offer_dtype.data, offer_capture, act_str);
    auto found = lt_linear_sources.find(key);
    if (found == lt_linear_sources.end()) {
        PyObjHolder src(PyObject_CallFunction(lt_linear_source_fn, "LLLsOs",
            (long long)offer_rows, (long long)offer_cin, (long long)offer_cout,
            offer_dtype.to_cstring(), offer_capture ? Py_True : Py_False, act));
        if (!src.obj) {
            PyErr_Clear();
            return nullptr;
        }
        Py_ssize_t size = 0;
        const char* text = PyUnicode_AsUTF8AndSize(src.obj, &size);
        if (!text) {
            PyErr_Clear();
            return nullptr;
        }
        const auto& source = code_source_token(lt_linear_header_text, string(text, size));
        found = lt_linear_sources.emplace(key, &source).first;
    }
    const string* fused_src = found->second;

    GraphEntryScope entry{true};
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (!xv || xv->is_finished() || !xv->is_stop_grad()
            || !var_on_cuda_or_ambient(xv)
            || !xv->is_contiguous() || xv->storage_offset_bytes != 0
            || xv->dtype() != offer_dtype || xv->shape != x_shape
            || xv->has_dynamic_shape() || xv->has_unresolved_storage_layout())
        return nullptr;
    auto* prod = dynamic_cast<CodeOp*>(xv->input());
    const auto* offer = (prod && prod->fusion_role() == FusionRole::kEpilogueFusible)
        ? peek_code_linear_epilogue_offer(prod) : nullptr;
    if (!offer
            || offer->rows != offer_rows
            || offer->cin != offer_cin
            || offer->cout != offer_cout
            || offer->dtype != offer_dtype
            || offer->capture != offer_capture)
        return nullptr;

    static auto make_native_code = op_constructor<
        VarPtr, NanoVector, NanoString, vector<Var*>&&, NativeCudaCode>("code");
    NativeCudaCode fallback_kernel{compat_fast_detail::run_eager_gelu, unary_op_id, 0, 0.0};
    auto build_consumer = [&]() -> PyObject* {
        TensorPlacementScope place(xv->placement);
        VarPtr out_vp = make_native_code(xv->shape, xv->dtype(), vector<Var*>{xv}, fallback_kernel);
        out_vp->set_stop_grad();
        if (auto* cop = dynamic_cast<CodeOp*>(out_vp->input())) {
            auto& cons = ensure_code_linear_epilogue(cop).consumer;
            cons.fused_cuda_source = fused_src;
            cons.rows = offer_rows;
            cons.cin = offer_cin;
            cons.cout = offer_cout;
            cons.dtype = offer_dtype;
            cons.capture = offer_capture;
            cons.active = true;
            cop->set_flag(OpFlags::_has_gopt);
        }
        return to_py_object<VarHolder*>(new VarHolder(move(out_vp)));
    };
    if (frontend_type) {
        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(frontend_type));
        return build_consumer();
    }
    PyTensorFrontendScope frontend(x, nullptr, 0, false);
    return build_consumer();
}

PyObject* lt_linear_act_build(PyObject* x, PyObject* weight, PyObject* bias,
                              int64 rows, int64 cin, int64 cout,
                              bool /*half*/, bool capture, const string& act) {
    if (act != "relu" && act != "gelu_tanh") {
        Py_INCREF(Py_None);
        return Py_None;
    }
    if (!is_var(x) || !is_var(weight) || !is_var(bias))
        throw std::runtime_error("_lt_linear_act_build needs three tensors");
    if (!lt_linear_source_fn || lt_linear_header_text.empty()) {
        Py_INCREF(Py_None);
        return Py_None;
    }
    const NanoString dtype = GET_RAW_PTR(VarHolder, x)->var->dtype();
    return build_lt_linear_inference(nullptr, x, weight, bias, rows, cin, cout, dtype, capture, act);
}

} // namespace cuda_module_dispatch
} // namespace jittor

#endif
