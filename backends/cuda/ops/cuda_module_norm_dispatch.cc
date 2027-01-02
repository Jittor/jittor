// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA LayerNorm, Residual+LayerNorm, and GroupNorm NHWC module fast-dispatch.

#if defined(IS_CUDA) && !defined(IS_COREX)

#include "ops/cuda_module_dispatch_common.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, auto_mixed_precision_level);
DECLARE_FLAG(int, keep_graph);

namespace cuda_module_dispatch {
namespace {

PyObject* nn_namespace = nullptr;
PyObject* partial_type = nullptr;
PyObject* fuse_activation_key = nullptr;

PyObject* layer_norm_impl = nullptr;
PyObject* layer_norm_source_fn = nullptr;
PyObject* layer_norm_weight_only_source_fn = nullptr;
PyObject* residual_layer_norm_source_fn = nullptr;
PyObject* layer_norm_name = nullptr;
std::map<std::tuple<int64, bool, bool>, const string*> layer_norm_sources;
std::map<std::tuple<int64, bool, bool, bool, bool, bool>, const string*> residual_layer_norm_sources;
CudaSoleCache ln_inf_sole_cache;

PyObject* group_norm_function = nullptr;
PyObject* group_norm_kernel = nullptr;
PyObject* group_norm_source_fn = nullptr;
PyObject* group_norm_activations = nullptr;
PyObject* group_norm_build_fn = nullptr;
PyObject* group_norm_name = nullptr;
struct GroupNormSource { string header, source; int64 rows, parts; };
std::map<std::tuple<int64, int64, int64, int64, int64, double, string>, GroupNormSource> group_norm_sources;

auto make_fast_layer_norm_0 = op_constructor<VarPtr, Var*, float64>("fast_layer_norm");
auto make_fast_layer_norm_1 = op_constructor<VarPtr, Var*, Var*, float64>("fast_layer_norm");
auto make_fast_layer_norm_2 = op_constructor<VarPtr, Var*, Var*, Var*, float64>("fast_layer_norm");
auto make_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");

bool host_float_bound(Var* var, float& out) {
    if (!var || var->num != 1 || var->is_finished()) return false;
    Op* producer = var->input();
    if (!producer || !producer->is_op(op_ids::array())) return false;
    auto* array = static_cast<ArrayOp*>(producer);
    if (!array->host_value_known()) return false;
    if (var->dtype() == ns_float32) { out = *array->ptr<float32>(); return true; }
    if (var->dtype() == ns_float16) {
#if PY_VERSION_HEX >= 0x030B0000
        out = static_cast<float>(PyFloat_Unpack2(array->ptr<char>(), PY_LITTLE_ENDIAN));
#else
        out = static_cast<float>(_PyFloat_Unpack2(array->ptr<unsigned char>(), PY_LITTLE_ENDIAN));
#endif
        return true;
    }
    if (var->dtype() == ns_bfloat16) {
        uint16 high;
        std::memcpy(&high, array->ptr<char>(), sizeof(high));
        uint32 bits = uint32(high) << 16;
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }
    if (var->dtype() == ns_float64) { out = static_cast<float>(*array->ptr<float64>()); return true; }
    return false;
}

Var* channel_scale_1d(Var* v, int64 hidden, NanoString dtype) {
    if (!v || v->dtype() != dtype) return nullptr;
    for (int depth = 0; depth < 4 && !v->is_finished(); ++depth) {
        Op* op = v->input();
        if (op && op->is_op(op_ids::broadcast_to()) && op->_inputs.size() == 1) {
            v = op->input(0);
            continue;
        }
        break;
    }
    if (v->is_contiguous() && v->num == hidden
            && v->shape.size() > 0 && v->shape[v->shape.size() - 1] == hidden) {
        return v;
    }
    if (v->shape.size() > 0 && v->shape[v->shape.size() - 1] == hidden
            && v->storage_strides.size() == v->shape.size()
            && v->storage_strides[v->storage_strides.size() - 1] == 1
            && v->storage_offset_bytes == 0) {
        bool all_zero_outer = true;
        for (uint i = 0; i + 1 < v->shape.size(); ++i) {
            if (v->shape[i] > 1 && v->storage_strides[i] != 0) {
                all_zero_outer = false;
                break;
            }
        }
        if (all_zero_outer) {
            if (v->share_src && v->share_offset == 0
                    && v->share_src->dtype() == dtype
                    && v->share_src->is_contiguous()
                    && v->share_src->num == hidden) {
                return v->share_src;
            }
            if (v->mem_ptr && v->share_next) {
                Var* cur = v->share_next;
                for (int hops = 0; cur && cur != v && hops < 8; ++hops, cur = cur->share_next) {
                    if (cur->mem_ptr == v->mem_ptr && cur->dtype() == dtype
                            && cur->is_contiguous() && cur->num == hidden) {
                        return cur;
                    }
                }
            }
        }
    }
    return nullptr;
}

PyObject* residual_layer_norm(PyObject* x, Var* gamma, Var* beta, int64 hidden, double eps) {
    if (!residual_layer_norm_source_fn || !runtime_flag_no_grad() || keep_graph == 1
            || accelerator_backend_id() != BackendId::Cuda || hidden < 128
            || hidden > 4096 || hidden % 8)
        return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* residual = holder->var;
    if ((residual->holder && residual->holder != holder) || holder->view || holder->views || holder->capture_record
            || residual->is_finished() || residual->mem_ptr || residual->share_src
            || residual->share_next || !residual->_outputs.empty()
            || residual->liveness.backward.count() != 1 || residual->num <= 0)
        return nullptr;
    auto version = residual->peek_storage_version();
    if (version && (version->value.load(std::memory_order_relaxed)
            || version->externally_visible.load(std::memory_order_relaxed)))
        return nullptr;

    auto dtype = residual->dtype();
    Var* sum = residual;
    Var* lower = nullptr;
    Var* upper = nullptr;
    if (auto* minimum = pending_binary(residual, ns_minimum)) {
        auto* maximum = pending_binary(minimum->input(1), ns_maximum);
        if (!maximum) return nullptr;
        lower = scalar_bound(maximum->input(0));
        upper = scalar_bound(minimum->input(0));
        if (!lower || !upper || lower->dtype() != dtype || upper->dtype() != dtype)
            return nullptr;
        sum = maximum->input(1);
    }
    auto* addition = pending_binary(sum, ns_add);
    if (!addition || sum->dtype() != dtype || sum->shape != residual->shape)
        return nullptr;
    Var* left = addition->input(0);
    Var* right = addition->input(1);
    Var* rscale = nullptr;
    if (!lower) {
        auto try_extract_rscale = [&](Var*& scaled_branch, Var* other_branch) -> bool {
            if (!other_branch || other_branch->dtype() != dtype
                    || !other_branch->is_contiguous() || other_branch->shape != residual->shape)
                return false;
            Op* mul = pending_binary(scaled_branch, ns_multiply);
            if (!mul || scaled_branch->dtype() != dtype || scaled_branch->shape != residual->shape)
                return false;
            Var* m0 = mul->input(0);
            Var* m1 = mul->input(1);
            if (Var* s = channel_scale_1d(m1, hidden, dtype)) {
                if (m0->dtype() == dtype && m0->is_contiguous() && m0->shape == residual->shape) {
                    scaled_branch = m0;
                    rscale = s;
                    return true;
                }
            }
            if (Var* s = channel_scale_1d(m0, hidden, dtype)) {
                if (m1->dtype() == dtype && m1->is_contiguous() && m1->shape == residual->shape) {
                    scaled_branch = m1;
                    rscale = s;
                    return true;
                }
            }
            return false;
        };
        if (try_extract_rscale(right, left)) {
            // left + right * rscale
        } else if (try_extract_rscale(left, right)) {
            std::swap(left, right);
        }
    }
    for (Var* value : {left, right, gamma, beta, rscale})
        if (value && (value->dtype() != dtype || !value->is_contiguous())) return nullptr;
    if (left->shape != residual->shape || right->shape != residual->shape)
        return nullptr;

    bool narrow = dtype != ns_float32;
    float lower_val = 0.0f, upper_val = 0.0f;
    bool const_bounds = lower && upper
        && host_float_bound(lower, lower_val) && host_float_bound(upper, upper_val);
    auto key = std::make_tuple(
        hidden, lower != nullptr, narrow, beta != nullptr, const_bounds, rscale != nullptr);
    auto found = residual_layer_norm_sources.find(key);
    if (found == residual_layer_norm_sources.end()) {
        PyObjHolder source(PyObject_CallFunction(residual_layer_norm_source_fn, "LOOOOO",
            static_cast<long long>(hidden), lower ? Py_True : Py_False,
            narrow ? Py_True : Py_False, beta ? Py_True : Py_False,
            const_bounds ? Py_True : Py_False, rscale ? Py_True : Py_False));
        if (!source.obj || !PyTuple_Check(source.obj) || PyTuple_GET_SIZE(source.obj) != 2)
            return nullptr;
        const char* header = PyUnicode_AsUTF8(PyTuple_GET_ITEM(source.obj, 0));
        const char* launch = PyUnicode_AsUTF8(PyTuple_GET_ITEM(source.obj, 1));
        if (!header || !launch) return nullptr;
        const auto& token = code_source_token(header, launch);
        found = residual_layer_norm_sources.emplace(key, &token).first;
    }

    static auto make_code_multi = op_constructor<vector<VarPtr>, vector<NanoVector>&&,
        vector<NanoString>&&, vector<Var*>&&, const string*, DataMap&&, string&&>("code");
    vector<Var*> inputs{left, right, gamma};
    if (beta) inputs.push_back(beta);
    if (rscale) inputs.push_back(rscale);
    DataMap data{{"eps", eps}};
    if (lower) {
        if (const_bounds) {
            data["lower"] = static_cast<double>(lower_val);
            data["upper"] = static_cast<double>(upper_val);
        } else {
            inputs.push_back(lower);
            inputs.push_back(upper);
        }
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    auto outputs = make_code_multi({residual->shape, residual->shape}, {dtype, dtype},
        move(inputs), found->second, move(data), "cuda");
    unique_ptr<VarHolder> normalized(new VarHolder(move(outputs[0])));
    normalized->stop_grad();
    PyObject* result = to_py_object<VarHolder*>(normalized.release());
    if (!result) return nullptr;
    VarHolder replacement(move(outputs[1]));
    replacement.var->set_storage_version(move(version));
    holder->swap(&replacement);
    return result;
}

PyObject* build_group_norm_nhwc(PyObject* like, Var* source, Var* weight, Var* bias,
                                int64 groups, double eps, const string& act) {
    if (!group_norm_source_fn) return nullptr;
    if (source->shape.size() != 4) return nullptr;
    int64 n = source->shape[0], h = source->shape[1], w = source->shape[2], c = source->shape[3];
    auto key = std::make_tuple(n, h, w, c, groups, eps, act);
    auto found = group_norm_sources.find(key);
    if (found == group_norm_sources.end()) {
        PyObjHolder shape(Py_BuildValue("(LLLL)", (long long)n, (long long)h, (long long)w, (long long)c));
        PyObjHolder made(PyObject_CallFunction(group_norm_source_fn, "OLds", shape.obj,
                                               (long long)groups, eps, act.c_str()));
        if (!PyTuple_Check(made.obj) || PyTuple_GET_SIZE(made.obj) != 4) return nullptr;
        GroupNormSource text;
        Py_ssize_t size;
        const char* header = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(made.obj, 0), &size);
        if (!header) return nullptr;
        text.header.assign(header, size);
        const char* source_text = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(made.obj, 1), &size);
        if (!source_text) return nullptr;
        text.source.assign(source_text, size);
        text.rows = PyLong_AsLongLong(PyTuple_GET_ITEM(made.obj, 2));
        text.parts = PyLong_AsLongLong(PyTuple_GET_ITEM(made.obj, 3));
        if (PyErr_Occurred()) return nullptr;
        found = group_norm_sources.emplace(key, std::move(text)).first;
    }
    static auto make_code_multi = op_constructor<vector<VarPtr>, vector<NanoVector>&&, vector<NanoString>&&,
        vector<Var*>&&, string&&, vector<string>&&, string&&, string&&, vector<string>&&, string&&,
        DataMap&&, string&&>("code");
    auto outs = make_code_multi(
        {source->shape, {found->second.rows}, {found->second.rows}, {found->second.parts}},
        {source->dtype(), ns_float32, ns_float32, ns_float32}, {source, weight, bias},
        "", {}, "", string(found->second.source), {}, string(found->second.header), {}, "");
    return wrap_like_input(like, storage_view_transpose(outs[0].ptr, {0, 3, 1, 2}));
}

} // namespace

void bind_norm_dispatch(PyObject* dispatch_parts) {
    bind_part(dispatch_parts, nn_namespace, "nn_namespace");
    bind_part(dispatch_parts, partial_type, "partial");
    bind_part(dispatch_parts, layer_norm_impl, "layer_norm_inference");
    bind_part(dispatch_parts, layer_norm_source_fn, "layer_norm_source");
    bind_part(dispatch_parts, layer_norm_weight_only_source_fn, "layer_norm_weight_only_source");
    bind_part(dispatch_parts, residual_layer_norm_source_fn, "residual_layer_norm_source");
    if (!layer_norm_name) layer_norm_name = PyUnicode_InternFromString("nn.layer_norm.inference");
    layer_norm_sources.clear();
    residual_layer_norm_sources.clear();
    ln_inf_sole_cache.epoch = 0;

    bind_part(dispatch_parts, group_norm_function, "group_norm_function");
    bind_part(dispatch_parts, group_norm_kernel, "group_norm_kernel");
    bind_part(dispatch_parts, group_norm_source_fn, "group_norm_nhwc_source");
    bind_part(dispatch_parts, group_norm_activations, "group_norm_activations");
    bind_part(dispatch_parts, group_norm_build_fn, "group_norm_nhwc_build");
    if (!group_norm_name) group_norm_name = PyUnicode_InternFromString("nn.group_norm");
    group_norm_sources.clear();
}

PyObject* layer_norm_inference(PyObject* dict, PyObject* x) {
    if (!layer_norm_impl || !layer_norm_source_fn || amp_reg
            || !dict || !is_var(x))
        return nullptr;
    static PyObject* k_ln_shape = nullptr;
    static PyObject* k_ln_eps = nullptr;
    static PyObject* k_ln_affine = nullptr;
    PyObject* shape = PyDict_GetItem(dict, interned(k_ln_shape, "normalized_shape"));
    PyObject* eps = PyDict_GetItem(dict, interned(k_ln_eps, "eps"));
    PyObject* affine = PyDict_GetItem(dict, interned(k_ln_affine, "elementwise_affine"));
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    if (!shape || !PyTuple_Check(shape) || PyTuple_GET_SIZE(shape) != 1
            || !eps || !(PyFloat_Check(eps) || PyLong_Check(eps)))
        return nullptr;
    bool w_is_var = weight && is_var(weight);
    bool b_is_var = bias && is_var(bias);
    bool w_is_none = !weight || weight == Py_None;
    bool b_is_none = !bias || bias == Py_None;
    if (affine == Py_True) {
        if (!w_is_var || (!b_is_var && !b_is_none)) return nullptr;
    } else if (affine == Py_False) {
        if (!w_is_none || !b_is_none) return nullptr;
    } else {
        return nullptr;
    }
    PyObject* size = PyTuple_GET_ITEM(shape, 0);
    if (!PyLong_CheckExact(size)) return nullptr;
    int64 hidden = PyLong_AsLongLong(size);
    double epsilon = PyFloat_AsDouble(eps);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    const bool has_bias = b_is_var;
    Var* gamma = w_is_var ? GET_RAW_PTR(VarHolder, weight)->var : nullptr;
    Var* beta = b_is_var ? GET_RAW_PTR(VarHolder, bias)->var : nullptr;
    int rank = a->shape.size();
    if (!rank || hidden <= 0 || a->shape[rank - 1] != hidden || a->num < 0) return nullptr;
    if (gamma && (gamma->shape.size() != 1 || gamma->shape[0] != hidden)) return nullptr;
    if (beta && (beta->shape.size() != 1 || beta->shape[0] != hidden)) return nullptr;
    if (!runtime_flag_no_grad() && (!a->is_stop_grad()
            || (gamma && !gamma->is_stop_grad())
            || (beta && !beta->is_stop_grad())))
        return nullptr;
    if (accelerator_backend_id() == BackendId::Cuda
            && is_fast_norm_dtype(a->dtype())
            && (!gamma || gamma->dtype() == a->dtype())
            && (!beta || beta->dtype() == a->dtype())
            && var_on_cuda_or_ambient(a)
            && (!gamma || (var_on_cuda_or_ambient(gamma)
                           && gamma->placement == a->placement && gamma->device_id == a->device_id))
            && (!beta || (var_on_cuda_or_ambient(beta)
                          && beta->placement == a->placement && beta->device_id == a->device_id))
            && has_op("fast_layer_norm")
            && ln_inf_sole_cache.check("nn.layer_norm.inference", layer_norm_impl)) {
        if (gamma) {
            PyObject* fused = residual_layer_norm(x, gamma, beta, hidden, epsilon);
            if (fused || PyErr_Occurred()) return fused;
        }
        PyTensorFrontendScope scope(x, nullptr, 0, false);
        VarPtr res;
        if (gamma && beta)      res = make_fast_layer_norm_2(a, gamma, beta, epsilon);
        else if (gamma)         res = make_fast_layer_norm_1(a, gamma, epsilon);
        else                    res = make_fast_layer_norm_0(a, epsilon);
        return to_py_object<VarHolder*>(new VarHolder(move(res)));
    }
    if (!gamma || !var_on_cuda_or_ambient(a) || !var_on_cuda_or_ambient(gamma)
            || (beta && !var_on_cuda_or_ambient(beta)))
        return nullptr;
    PyObjHolder zero_bias;
    if (!has_bias) {
        zero_bias.obj = PyFloat_FromDouble(0.0);
        if (!zero_bias.obj) return nullptr;
    }
    PyObjHolder call_args(PyTuple_Pack(5, x, shape, weight, has_bias ? bias : zero_bias.obj, eps));
    if (!call_args.obj) return nullptr;
    PyObjHolder chosen(kernel_select(layer_norm_name, call_args.obj, nullptr));
    if (!chosen.obj || chosen.obj != layer_norm_impl) {
        if (!chosen.obj) PyErr_Clear();
        return nullptr;
    }
    PyObject* fused = residual_layer_norm(x, gamma, beta, hidden, epsilon);
    if (fused || PyErr_Occurred()) return fused;
    if (auto* eager = cuda_inference_layer_norm(x, a, gamma, beta, hidden, epsilon))
        return eager;
    if (PyErr_Occurred()) return nullptr;
    bool warp = hidden <= 1024 && a->num / hidden >= 1024;
    auto key = std::make_tuple(hidden, warp, has_bias);
    auto found = layer_norm_sources.find(key);
    if (found == layer_norm_sources.end()) {
        PyObject* source_fn = has_bias ? layer_norm_source_fn : layer_norm_weight_only_source_fn;
        if (!source_fn) return nullptr;
        PyObjHolder src(PyObject_CallFunction(source_fn, "LO",
            (long long)hidden, warp ? Py_True : Py_False));
        if (!src.obj) return nullptr;
        Py_ssize_t length;
        const char* text = PyUnicode_AsUTF8AndSize(src.obj, &length);
        if (!text) return nullptr;
        const auto& source = code_source_token("", string(text, length));
        found = layer_norm_sources.emplace(key, &source).first;
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    auto inputs = beta ? vector<Var*>{a, gamma, beta} : vector<Var*>{a, gamma};
    unique_ptr<VarHolder> out(new VarHolder(make_prepared_code(a->shape, a->dtype(), move(inputs),
        found->second, DataMap{{"eps", epsilon}}, "")));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

PyObject* group_norm_inference(PyObject* dict, PyObject* x) {
    if (!nn_namespace || !group_norm_function || !group_norm_kernel || !group_norm_source_fn
            || !group_norm_build_fn || !partial_type || !group_norm_activations
            || !runtime_flag_no_grad() || amp_reg || auto_mixed_precision_level || !dict || !is_var(x))
        return nullptr;
    PyObject* groups_obj = PyDict_GetItemString(dict, "num_groups");
    PyObject* channels_obj = PyDict_GetItemString(dict, "num_channels");
    PyObject* eps_obj = PyDict_GetItemString(dict, "eps");
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    if (!groups_obj || !channels_obj || !eps_obj || !weight || !bias || !is_var(weight) || !is_var(bias)
            || !PyLong_CheckExact(groups_obj) || !PyLong_CheckExact(channels_obj)
            || !(PyFloat_CheckExact(eps_obj) || PyLong_CheckExact(eps_obj)))
        return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    if (a->shape.size() != 4 || a->shape[1] != PyLong_AsLongLong(channels_obj)) {
        PyErr_Clear();
        return nullptr;
    }
    PyObject* current = PyObject_GetAttrString(nn_namespace, "group_norm");
    Py_XDECREF(current);
    if (current != group_norm_function) { PyErr_Clear(); return nullptr; }
    VarPtr source = channels_last_source(a);
    if (!source) return nullptr;
    {
        PyObjHolder call_args(PyTuple_Pack(5, x, groups_obj, weight, bias, eps_obj));
        PyObjHolder kernel(kernel_select(group_norm_name, call_args.obj, nullptr));
        if (kernel.obj != group_norm_kernel) { PyErr_Clear(); return nullptr; }
    }
    int64 groups = PyLong_AsLongLong(groups_obj);
    double eps = PyFloat_AsDouble(eps_obj);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    Var* b = GET_RAW_PTR(VarHolder, bias)->var;
    PyObject* y = build_group_norm_nhwc(x, source.ptr, w, b, groups, eps, "");
    if (!y) return nullptr;
    PyObjHolder holder(y);
    PyObjHolder source_obj(wrap_like_input(x, move(source)));
    PyObjHolder build(PyObject_CallFunction(partial_type, "OOOOLd", group_norm_build_fn,
                                            source_obj.obj, weight, bias, (long long)groups, eps));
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

PyObject* group_norm_nhwc_build(PyObject* source, PyObject* weight, PyObject* bias,
                                int64 groups, double eps, const string& act) {
    if (!is_var(source) || !is_var(weight) || !is_var(bias) || !group_norm_activations)
        throw std::runtime_error("_group_norm_nhwc_build needs three tensors and a bound module call");
    PyObjHolder name(PyUnicode_FromStringAndSize(act.data(), act.size()));
    int known = PySequence_Contains(group_norm_activations, name.obj);
    if (known < 0) return nullptr;
    if (!known) { Py_INCREF(Py_None); return Py_None; }
    PyObject* out = build_group_norm_nhwc(source, GET_RAW_PTR(VarHolder, source)->var,
                                          GET_RAW_PTR(VarHolder, weight)->var,
                                          GET_RAW_PTR(VarHolder, bias)->var, groups, eps, act);
    if (!out && !PyErr_Occurred())
        throw std::runtime_error("_group_norm_nhwc_build could not build the group norm");
    return out;
}

} // namespace cuda_module_dispatch
} // namespace jittor

#endif
