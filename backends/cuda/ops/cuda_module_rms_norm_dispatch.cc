// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA RMSNorm, Add+RMSNorm, Sandwich-RMSNorm, and post-norm residual fusion.

#if defined(IS_CUDA) && !defined(IS_COREX)

#include "ops/cuda_module_dispatch_common.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include <cmath>
#include <map>
#include <tuple>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);

namespace cuda_module_dispatch {
namespace {

PyObject* rms_inference_impl = nullptr;
PyObject* rms_source_fn = nullptr;
PyObject* add_rms_source_fn = nullptr;
PyObject* sandwich_rms_source_fn = nullptr;
PyObject* rms_add_source_fn = nullptr;
bool sandwich_rms_lookup_tried = false;
PyObject* rms_training_name = nullptr;
PyObject* rms_inference_name = nullptr;

std::map<std::tuple<int64, uint32, bool, bool>, const string*> add_rms_sources;
std::map<std::tuple<int64, uint32, bool, bool, bool>, const string*> sandwich_rms_sources;
std::map<std::tuple<int64, uint32, bool>, const string*> rms_add_sources;
std::map<int64, const string*> rms_sources;

CudaSoleCache rms_inf_sole_cache;
uint64_t rms_train_epoch = 0;
bool rms_train_declines_no_grad = false;

auto make_fast_rms_norm = op_constructor<VarPtr, Var*, Var*, float64>("fast_rms_norm");
auto make_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");

bool ensure_sandwich_rms_helpers() {
    if (sandwich_rms_lookup_tried) return sandwich_rms_source_fn && rms_add_source_fn;
    sandwich_rms_lookup_tried = true;
    PyObjHolder mod(PyImport_ImportModule("jittor.backends.cuda.kernels.nn.rms_norm_cuda"));
    if (!mod.obj) { PyErr_Clear(); return false; }
    PyObject* sand = PyObject_GetAttrString(mod.obj, "_sandwich_rms_norm_source");
    PyObject* radd = PyObject_GetAttrString(mod.obj, "_rms_norm_add_source");
    if (!sand || !radd) {
        Py_XDECREF(sand);
        Py_XDECREF(radd);
        PyErr_Clear();
        return false;
    }
    sandwich_rms_source_fn = sand;
    rms_add_source_fn = radd;
    return true;
}

bool match_pending_rms_norm(Var* v, Var*& raw_x, Var*& w_post, double& eps_post, bool& post_rbw) {
    if (!v || v->holder || v->is_finished() || v->mem_ptr || v->share_src
            || v->share_next || v->_outputs.size() != 1)
        return false;
    auto* op = v->input();
    if (!op || !op->is_op(op_ids::code()) || op->_inputs.size() != 2 || op->_outputs.size() != 1)
        return false;
    auto* code = static_cast<CodeOp*>(op);
    auto rbw_it = code->data.find("_jt_rms_norm_rbw");
    auto eps_it = code->data.find("eps");
    if (rbw_it == code->data.end() || eps_it == code->data.end())
        return false;
    Var* rx = code->_inputs[0];
    Var* wp = code->_inputs[1];
    if (!rx || !wp || rx->shape != v->shape || rx->dtype() != v->dtype()
            || wp->dtype() != v->dtype() || !rx->is_contiguous() || !wp->is_contiguous()
            || rx->placement != v->placement || wp->placement != v->placement)
        return false;
    raw_x = rx;
    w_post = wp;
    eps_post = eps_it->second;
    post_rbw = (rbw_it->second != 0.0);
    return true;
}

PyObject* residual_rms_norm(PyObject* x, Var* gamma, int64 hidden, int64 threads, double eps,
                            bool round_before_weight = true) {
    if (!add_rms_source_fn || !runtime_flag_no_grad() || keep_graph == 1 || amp_reg || hidden % 8
            || accelerator_backend_id() != BackendId::Cuda) return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* residual = holder->var;
    const auto dtype = residual->dtype();
    if ((residual->holder && residual->holder != holder) || holder->view || holder->views || holder->capture_record
            || residual->is_finished() || residual->mem_ptr || residual->share_src
            || residual->share_next || !residual->_outputs.empty()
            || residual->liveness.backward.count() != 1 || residual->num <= 0
            || !residual->placement.explicit_backend
            || residual->placement.device.backend != BackendId::Cuda
            || (dtype != ns_bfloat16 && dtype != ns_float16 && dtype != ns_float32))
        return nullptr;
    auto version = residual->peek_storage_version();
    if (version && version->externally_visible.load(std::memory_order_relaxed)) return nullptr;
    Var* left = nullptr;
    Var* right = nullptr;
    Var* scale_var = nullptr;
    auto peel_single_cast = [](Var* v) -> Var* {
        if (!v || v->is_finished()) return v;
        auto* op = v->input();
        if (op && op->is_op(op_ids::unary()) && op->ns == ns_cast && op->_inputs.size() == 1) {
            Var* inner = op->input(0);
            if (inner && !inner->holder && !inner->is_finished()
                    && !inner->mem_ptr && !inner->share_src && !inner->share_next
                    && inner->_outputs.size() == 1)
                return inner;
        }
        return v;
    };
    if (auto* addition = pending_binary(residual, ns_add)) {
        left = addition->input(0);
        right = addition->input(1);
    } else {
        Var* mul_node = peel_single_cast(residual);
        if (auto* mul = pending_binary(mul_node, ns_multiply)) {
            Var* m0 = mul->input(0);
            Var* m1 = mul->input(1);
            Var* add_var = nullptr;
            Var* s_cand = nullptr;
            if (Var* sb = scalar_bound(m1)) { add_var = m0; s_cand = sb; }
            else if (Var* sb = scalar_bound(m0)) { add_var = m1; s_cand = sb; }
            if (add_var && s_cand) {
                add_var = peel_single_cast(add_var);
                if (auto* sop = s_cand->is_finished() ? nullptr : s_cand->input()) {
                    if (sop->is_op(op_ids::unary()) && sop->ns == ns_cast
                            && sop->_inputs.size() == 1 && sop->input(0)->num == 1) {
                        Var* s_orig = sop->input(0);
                        if (s_orig->dtype() == dtype || s_orig->dtype() == ns_float32)
                            s_cand = s_orig;
                    }
                }
                if (add_var && !add_var->holder && !add_var->is_finished()
                        && !add_var->mem_ptr && !add_var->share_src && !add_var->share_next
                        && add_var->_outputs.size() == 1
                        && (s_cand->dtype() == dtype || s_cand->dtype() == ns_float32)
                        && s_cand->is_contiguous() && var_on_cuda_or_ambient(s_cand)) {
                    if (auto* addition = pending_binary(add_var, ns_add)) {
                        left = addition->input(0);
                        right = addition->input(1);
                        scale_var = s_cand;
                    }
                }
            }
        }
    }
    if (!left || !right) return nullptr;
    for (const Var* value : {left, right, gamma})
        if (value->dtype() != dtype || !value->is_contiguous()
                || value->placement != residual->placement) return nullptr;
    if (left->shape != residual->shape || right->shape != residual->shape) return nullptr;
    const bool has_res_scale = (scale_var != nullptr);
    static auto make_code = op_constructor<vector<VarPtr>, vector<NanoVector>&&,
        vector<NanoString>&&, vector<Var*>&&, const string*, DataMap&&, string&&>("code");
    if ((dtype == ns_bfloat16 || dtype == ns_float16) && ensure_sandwich_rms_helpers()) {
        Var* raw_x = nullptr;
        Var* w_post = nullptr;
        Var* other = nullptr;
        double eps_post = 0.0;
        bool post_rbw = false;
        if (match_pending_rms_norm(right, raw_x, w_post, eps_post, post_rbw))
            other = left;
        else if (match_pending_rms_norm(left, raw_x, w_post, eps_post, post_rbw))
            other = right;
        if (other && raw_x && w_post) {
            const auto skey = std::make_tuple(hidden, uint32(dtype), post_rbw, round_before_weight, has_res_scale);
            auto sfound = sandwich_rms_sources.find(skey);
            if (sfound == sandwich_rms_sources.end()) {
                PyObjHolder src(PyObject_CallFunction(
                    sandwich_rms_source_fn, "LsOOO",
                    (long long)hidden, dtype.to_cstring(),
                    post_rbw ? Py_True : Py_False,
                    round_before_weight ? Py_True : Py_False,
                    has_res_scale ? Py_True : Py_False));
                if (!src.obj) return nullptr;
                const char* source = PyUnicode_AsUTF8(src.obj);
                if (!source) return nullptr;
                sfound = sandwich_rms_sources.emplace(skey, &code_source_token("", source)).first;
            }
            PyTensorFrontendScope scope(x, nullptr, 0, false);
            vector<Var*> sand_inputs = has_res_scale
                ? vector<Var*>{raw_x, w_post, other, gamma, scale_var}
                : vector<Var*>{raw_x, w_post, other, gamma};
            auto outputs = make_code({residual->shape, residual->shape}, {dtype, dtype},
                                     move(sand_inputs), sfound->second,
                                     {{"eps_post", eps_post}, {"eps_pre", eps}}, "cuda");
            unique_ptr<VarHolder> normalized(new VarHolder(move(outputs[0])));
            normalized->stop_grad();
            PyObject* result = to_py_object<VarHolder*>(normalized.release());
            if (!result) return nullptr;
            VarHolder replacement(move(outputs[1]));
            replacement.var->set_storage_version(move(version));
            holder->swap(&replacement);
            return result;
        }
    }
    const auto key = std::make_tuple(hidden, uint32(dtype), round_before_weight, has_res_scale);
    auto found = add_rms_sources.find(key);
    if (found == add_rms_sources.end()) {
        PyObjHolder src(PyObject_CallFunction(
            add_rms_source_fn, "LLsOOdO",
            (long long)hidden, (long long)threads, dtype.to_cstring(),
            round_before_weight ? Py_True : Py_False,
            Py_False, 0.0,
            has_res_scale ? Py_True : Py_False));
        if (!src.obj) return nullptr;
        const char* source = PyUnicode_AsUTF8(src.obj);
        if (!source) return nullptr;
        found = add_rms_sources.emplace(key, &code_source_token("", source)).first;
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    vector<Var*> code_inputs = has_res_scale
        ? vector<Var*>{left, right, gamma, scale_var}
        : vector<Var*>{left, right, gamma};
    auto outputs = make_code({residual->shape, residual->shape}, {dtype, dtype},
                             move(code_inputs), found->second, {{"eps", eps}}, "cuda");
    unique_ptr<VarHolder> normalized(new VarHolder(move(outputs[0])));
    normalized->stop_grad();
    PyObject* result = to_py_object<VarHolder*>(normalized.release());
    if (!result) return nullptr;
    VarHolder replacement(move(outputs[1]));
    replacement.var->set_storage_version(move(version));
    holder->swap(&replacement);
    return result;
}

} // namespace

void bind_rms_norm_dispatch(PyObject* dispatch_parts) {
    bind_part(dispatch_parts, rms_inference_impl, "rms_norm_inference");
    bind_part(dispatch_parts, rms_source_fn, "rms_norm_source");
    bind_part(dispatch_parts, add_rms_source_fn, "add_rms_norm_source");
    add_rms_sources.clear();
    Py_XDECREF(sandwich_rms_source_fn);
    Py_XDECREF(rms_add_source_fn);
    sandwich_rms_source_fn = nullptr;
    rms_add_source_fn = nullptr;
    sandwich_rms_lookup_tried = false;
    sandwich_rms_sources.clear();
    rms_add_sources.clear();
    if (!rms_training_name) rms_training_name = PyUnicode_InternFromString("nn.rms_norm.training");
    if (!rms_inference_name) rms_inference_name = PyUnicode_InternFromString("nn.rms_norm.inference");
    rms_sources.clear();
    rms_inf_sole_cache.epoch = 0;
    rms_train_epoch = 0;
}

void maybe_fuse_post_norm_residual(PyObject* x) {
    if (!runtime_flag_no_grad() || keep_graph == 1 || amp_reg || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda)
        return;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* v = holder->var;
    if (v->is_finished() || v->mem_ptr) return;
    const auto dtype = v->dtype();
    if (dtype != ns_bfloat16 && dtype != ns_float16) return;
    if ((v->holder && v->holder != holder) || holder->view || holder->views || holder->capture_record
            || v->share_src || v->share_next || !v->_outputs.empty()
            || v->liveness.backward.count() != 1 || v->num <= 0
            || !v->placement.explicit_backend
            || v->placement.device.backend != BackendId::Cuda)
        return;
    int rank = (int)v->shape.size();
    if (rank < 1) return;
    int64 hidden = v->shape[rank - 1];
    if (hidden <= 0 || (hidden % 8) != 0 || hidden > 16384) return;
    auto version = v->peek_storage_version();
    if (version && version->externally_visible.load(std::memory_order_relaxed)) return;
    auto* addition = pending_binary(v, ns_add);
    if (!addition) return;
    Var* left = addition->input(0);
    Var* right = addition->input(1);
    Var* raw_x = nullptr;
    Var* w_post = nullptr;
    Var* other = nullptr;
    double eps_post = 0.0;
    bool post_rbw = false;
    if (match_pending_rms_norm(right, raw_x, w_post, eps_post, post_rbw)) {
        other = left;
    } else if (match_pending_rms_norm(left, raw_x, w_post, eps_post, post_rbw)) {
        other = right;
    } else {
        return;
    }
    if (!other || other->dtype() != dtype || !other->is_contiguous()
            || other->shape != v->shape || other->placement != v->placement)
        return;
    if (!ensure_sandwich_rms_helpers()) return;
    const auto key = std::make_tuple(hidden, uint32(dtype), post_rbw);
    auto found = rms_add_sources.find(key);
    if (found == rms_add_sources.end()) {
        PyObjHolder src(PyObject_CallFunction(
            rms_add_source_fn, "LsO",
            (long long)hidden, dtype.to_cstring(),
            post_rbw ? Py_True : Py_False));
        if (!src.obj) { PyErr_Clear(); return; }
        const char* source = PyUnicode_AsUTF8(src.obj);
        if (!source) { PyErr_Clear(); return; }
        found = rms_add_sources.emplace(key, &code_source_token("", source)).first;
    }
    static auto make_code = op_constructor<vector<VarPtr>, vector<NanoVector>&&,
        vector<NanoString>&&, vector<Var*>&&, const string*, DataMap&&, string&&>("code");
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    auto outputs = make_code({v->shape}, {dtype},
                             vector<Var*>{raw_x, w_post, other},
                             found->second, {{"eps", eps_post}}, "cuda");
    VarHolder replacement(move(outputs[0]));
    replacement.stop_grad();
    replacement.var->set_storage_version(move(version));
    holder->swap(&replacement);
}

PyObject* rms_norm_inference(PyObject* dict, PyObject* x) {
    if (!rms_inference_impl || !rms_source_fn) return nullptr;
    static PyObject* k_var_eps = nullptr;
    static PyObject* k_eps = nullptr;
    static PyObject* k_with_scale = nullptr;
    static PyObject* k_norm_shape = nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* eps = PyDict_GetItem(dict, interned(k_var_eps, "variance_epsilon"));
    if (!eps) {
        PyObject* eps_attr = PyDict_GetItem(dict, interned(k_eps, "eps"));
        PyObject* with_scale = PyDict_GetItem(dict, interned(k_with_scale, "with_scale"));
        if (eps_attr && with_scale == Py_True && weight && is_var(weight)
                && (PyFloat_Check(eps_attr) || PyLong_Check(eps_attr))
                && PyDict_GetItem(dict, name_bias()) == nullptr
                && PyDict_GetItem(dict, interned(k_norm_shape, "normalized_shape")) == nullptr) {
            double epsilon = PyFloat_AsDouble(eps_attr);
            if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
            Var* a = GET_RAW_PTR(VarHolder, x)->var;
            Var* gamma = GET_RAW_PTR(VarHolder, weight)->var;
            int rank = (int)a->shape.size();
            if (rank >= 1 && a->dtype() == gamma->dtype() && is_fast_norm_dtype(a->dtype())
                    && std::isfinite(epsilon) && epsilon > 0.0
                    && gamma->shape.size() == 1 && gamma->shape[0] == a->shape[rank - 1]
                    && a->shape[rank - 1] <= 16384) {
                int64 hidden = a->shape[rank - 1];
                int64 threads = 32;
                while (threads < std::min<int64>(hidden, 1024)) threads *= 2;
                if (PyObject* fused = residual_rms_norm(x, gamma, hidden, threads, epsilon, false))
                    return fused;
                if (PyErr_Occurred()) return nullptr;
            }
        }
        return nullptr;
    }
    if (!weight || !is_var(weight) || !(PyFloat_Check(eps) || PyLong_Check(eps)))
        return nullptr;
    if (PyDict_GetItem(dict, name_bias()) != nullptr
            || PyDict_GetItem(dict, interned(k_norm_shape, "normalized_shape")) != nullptr)
        return nullptr;
    double epsilon = PyFloat_AsDouble(eps);
    if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* gamma = GET_RAW_PTR(VarHolder, weight)->var;
    if (a->dtype() != gamma->dtype()) return nullptr;
    if (accelerator_backend_id() == BackendId::Cuda
            && runtime_flag_no_grad() && !amp_reg && is_fast_norm_dtype(a->dtype())
            && var_on_cuda_or_ambient(a) && var_on_cuda_or_ambient(gamma)
            && a->placement == gamma->placement && a->device_id == gamma->device_id
            && module_call_rms_selector_ok()
            && std::isfinite(epsilon) && epsilon > 0.0
            && has_op("fast_rms_norm")) {
        int rank = (int)a->shape.size();
        bool dims_ok = rank >= 1;
        for (int i = 0; i < rank && dims_ok; ++i)
            if (a->shape[i] <= 0) dims_ok = false;
        if (dims_ok && a->shape[rank - 1] <= 16384
                && gamma->shape.size() == 1 && gamma->shape[0] == a->shape[rank - 1]) {
            uint64_t cur = kernel_registry_epoch();
            if (rms_train_epoch != cur) {
                rms_train_epoch = cur;
                rms_train_declines_no_grad =
                    kernel_cuda_declines_no_grad_rms_training("nn.rms_norm.training");
            }
            if (rms_train_declines_no_grad
                    && rms_inf_sole_cache.check("nn.rms_norm.inference", rms_inference_impl)) {
                int64 hidden = a->shape[rank - 1];
                int64 threads = 32;
                while (threads < std::min<int64>(hidden, 1024)) threads *= 2;
                if (PyObject* fused = residual_rms_norm(x, gamma, hidden, threads, epsilon, true))
                    return fused;
                if (PyErr_Occurred()) return nullptr;
                if (!(keep_graph == 2 && hidden <= 256 && (hidden % 8) == 0
                        && (a->dtype() == ns_bfloat16 || a->dtype() == ns_float16)
                        && (a->num / hidden) >= 1024)) {
                    PyTensorFrontendScope scope(x, nullptr, 0, false);
                    return to_py_object<VarHolder*>(
                        new VarHolder(make_fast_rms_norm(a, gamma, epsilon)));
                }
            }
        }
    }
    PyObjHolder call_args(PyTuple_Pack(3, x, weight, eps));
    PyObjHolder training(kernel_select(rms_training_name, call_args.obj, nullptr));
    if (!training.obj || training.obj != Py_None) return nullptr;
    PyObjHolder inference(kernel_select(rms_inference_name, call_args.obj, nullptr));
    if (!inference.obj || inference.obj != rms_inference_impl) return nullptr;
    int64 hidden = a->shape[a->shape.size() - 1];
    int64 threads = 32;
    while (threads < std::min<int64>(hidden, 1024)) threads *= 2;
    if (PyObject* fused = residual_rms_norm(x, gamma, hidden, threads, epsilon))
        return fused;
    if (PyErr_Occurred()) return nullptr;
    auto found = rms_sources.find(hidden);
    if (found == rms_sources.end()) {
        PyObjHolder src(PyObject_CallFunction(rms_source_fn, "LLLd",
            (long long)hidden, (long long)threads, (long long)(threads / 32), epsilon));
        if (!src.obj) return nullptr;
        Py_ssize_t size;
        const char* text = PyUnicode_AsUTF8AndSize(src.obj, &size);
        if (!text) return nullptr;
        const auto& source = code_source_token("", string(text, size));
        found = rms_sources.emplace(hidden, &source).first;
    }
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_prepared_code(a->shape, a->dtype(), {a, gamma},
        found->second, DataMap{{"eps", epsilon}, {"_jt_rms_norm_rbw", 1.0}}, "")));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

} // namespace cuda_module_dispatch
} // namespace jittor

#endif
