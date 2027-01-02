// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_decode_internal.h"
#include "bindings/pyjt/py_module_call.h"
#include "ops/composite/code_source.h"
#include "runtime/backend.h"
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
#include "bindings/pyjt/fast/py_cuda_decode_decl.h"
#endif
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>

namespace jittor {
using namespace compat_fast_detail;

namespace {

static PyObject* fk_padding_idx = nullptr;
static PyObject* fk_max_norm = nullptr;
static PyObject* fk_norm_type = nullptr;
static PyObject* fk_scale_grad_by_freq = nullptr;
static PyObject* fk_sparse = nullptr;
static PyObject* fk_weight = nullptr;
static PyObject* fk_bias = nullptr;
static PyObject* fk_eps = nullptr;
static PyObject* fk_stride = nullptr;
static PyObject* fk_padding = nullptr;
static PyObject* fk_dilation = nullptr;
static PyObject* fk_groups = nullptr;

inline void ensure_func_kw_interns() {
    if (PREDICT_BRANCH_NOT_TAKEN(!fk_weight)) {
        fk_weight = PyUnicode_InternFromString("weight");
        fk_bias = PyUnicode_InternFromString("bias");
        fk_eps = PyUnicode_InternFromString("eps");
        fk_stride = PyUnicode_InternFromString("stride");
        fk_padding = PyUnicode_InternFromString("padding");
        fk_dilation = PyUnicode_InternFromString("dilation");
        fk_groups = PyUnicode_InternFromString("groups");
        fk_padding_idx = PyUnicode_InternFromString("padding_idx");
        fk_max_norm = PyUnicode_InternFromString("max_norm");
        fk_norm_type = PyUnicode_InternFromString("norm_type");
        fk_scale_grad_by_freq = PyUnicode_InternFromString("scale_grad_by_freq");
        fk_sparse = PyUnicode_InternFromString("sparse");
    }
}

static std::map<int64, const string*> fast_sr_rms_sources;

inline bool parse_norm_1d_width(PyObject* shape_obj, int64& width) {
    if (exact_int_arg(shape_obj, width)) return width > 0;
    if (PyTuple_CheckExact(shape_obj) && PyTuple_GET_SIZE(shape_obj) == 1) {
        return exact_int_arg(PyTuple_GET_ITEM(shape_obj, 0), width) && width > 0;
    }
    if (PyList_CheckExact(shape_obj) && PyList_GET_SIZE(shape_obj) == 1) {
        return exact_int_arg(PyList_GET_ITEM(shape_obj, 0), width) && width > 0;
    }
    return false;
}

inline bool exact_int32_arg(PyObject* obj, int& out) {
    int64 v = 0;
    if (!exact_int_arg(obj, v)) return false;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_int_pair(PyObject* obj, int& a, int& b) {
    int v = 0;
    if (exact_int32_arg(obj, v)) { a = b = v; return true; }
    if (PyTuple_CheckExact(obj) && PyTuple_GET_SIZE(obj) == 2) {
        int v0 = 0, v1 = 0;
        if (exact_int32_arg(PyTuple_GET_ITEM(obj, 0), v0)
                && exact_int32_arg(PyTuple_GET_ITEM(obj, 1), v1)) {
            a = v0; b = v1; return true;
        }
    } else if (PyList_CheckExact(obj) && PyList_GET_SIZE(obj) == 2) {
        int v0 = 0, v1 = 0;
        if (exact_int32_arg(PyList_GET_ITEM(obj, 0), v0)
                && exact_int32_arg(PyList_GET_ITEM(obj, 1), v1)) {
            a = v0; b = v1; return true;
        }
    }
    return false;
}

inline bool parse_int_single(PyObject* obj, int& a) {
    int v = 0;
    if (exact_int32_arg(obj, v)) { a = v; return true; }
    if (PyTuple_CheckExact(obj) && PyTuple_GET_SIZE(obj) == 1) {
        if (exact_int32_arg(PyTuple_GET_ITEM(obj, 0), v)) { a = v; return true; }
    } else if (PyList_CheckExact(obj) && PyList_GET_SIZE(obj) == 1) {
        if (exact_int32_arg(PyList_GET_ITEM(obj, 0), v)) { a = v; return true; }
    }
    return false;
}

} // namespace

namespace compat_fast_detail {

template <int Kind>
PyObject* fast_functional_nn_call(PyObject* self_obj, PyObject* const* args,
                                  size_t nargsf, PyObject* kwnames) {
    try {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    Py_ssize_t n = PyVectorcall_NARGS(nargsf);
    PyObject* fallback = fn->fallback;
    PyObject* ttype = fn->tensor_type;
    PyObject* ptype = fn->param_type;
    PyObject* ac = fn->autocast_order;
    uint64 tid = fn->tid;
    PyObject* extra = fn->extra;
    (void)extra;

    if (n >= 1 && is_plain_compat_var(args[0], ttype, ptype)
            && !has_blocking_torch_wrapper_state(args[0])) {
        {
            if (Kind == FOP_RMS_NORM) {
                // F.rms_norm(input, normalized_shape, weight=None, eps=None)
                PyObject* shape_obj = (n >= 2) ? args[1] : nullptr;
                bool has_weight = (n >= 3);
                bool has_eps = (n >= 4);
                PyObject* weight_obj = has_weight ? args[2] : Py_None;
                PyObject* eps_obj = has_eps ? args[3] : Py_None;
                bool ok = (n >= 2 && n <= 4);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_weight && !has_weight) { has_weight = true; weight_obj = v; }
                        else if (k == fk_eps && !has_eps) { has_eps = true; eps_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 width = 0;
                double eps = 1.1920929e-07;
                if (ok && shape_obj && parse_norm_1d_width(shape_obj, width)
                        && (eps_obj == Py_None || (exact_double_arg(eps_obj, eps) && std::isfinite(eps) && eps >= 0.0))
                        && (weight_obj == Py_None || (is_plain_compat_var(weight_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(weight_obj)))
                        && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0) {
                    Var* xv = GET_RAW_PTR(VarHolder, args[0])->var;
                    int nd = static_cast<int>(xv->shape.size());
#ifdef IS_ACL
                    if (nd >= 1 && xv->shape[nd - 1] == width && weight_obj != Py_None
                            && runtime_flag_no_grad() && runtime_use_cuda()
                            && accelerator_backend_id() == BackendId::Acl) {
                        Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                        if (wv->dtype() == xv->dtype() && wv->shape.size() == 1 && wv->shape[0] == width) {
                            PyObject* eager = cuda_eager_rms_norm(args[0], weight_obj, eps, false);
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                        }
                    }
#endif
                    if (nd >= 1 && xv->shape[nd - 1] == width && runtime_flag_no_grad()
                            && var_targets_cuda(xv)) {
                        bool w_ok = (weight_obj == Py_None);
                        if (!w_ok) {
                            Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                            w_ok = (wv->dtype() == xv->dtype() && wv->shape.size() == 1 && wv->shape[0] == width);
                        }
                        PyObject* rms_sr_impl = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 1)
                            ? PyTuple_GET_ITEM(extra, 0) : nullptr;
                        PyObject* rms_src_fn = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 2)
                            ? PyTuple_GET_ITEM(extra, 1) : nullptr;
                        PyObject* rms_inf_impl = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 3)
                            ? PyTuple_GET_ITEM(extra, 2) : nullptr;
                        PyObject* rms_wl_impl = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 4)
                            ? PyTuple_GET_ITEM(extra, 3) : nullptr;
                        static FuncKernelEpochCache rms_cache;
                        static bool rms_wl_ok_cached = false;
                        static bool rms_sr_sole_cached = false;
                        const uint64_t rms_epoch = kernel_registry_epoch();
                        if (rms_cache.epoch != rms_epoch || rms_cache.extra != extra) {
                            rms_cache.epoch = rms_epoch;
                            rms_cache.extra = extra;
                            bool sr_def = kernel_cuda_has_no_candidates("nn.rms_norm.single_round.inference")
                                || (rms_sr_impl && rms_sr_impl != Py_None
                                    && kernel_cuda_sole_candidate("nn.rms_norm.single_round.inference", rms_sr_impl));
                            bool inf_def = kernel_cuda_has_no_candidates("nn.rms_norm.inference")
                                || (rms_inf_impl && rms_inf_impl != Py_None
                                    && kernel_cuda_sole_candidate("nn.rms_norm.inference", rms_inf_impl));
                            rms_wl_ok_cached = kernel_cuda_has_no_candidates("nn.rms_norm.weightless.inference")
                                || (rms_wl_impl && rms_wl_impl != Py_None
                                    && kernel_cuda_sole_candidate("nn.rms_norm.weightless.inference", rms_wl_impl));
                            rms_sr_sole_cached = rms_sr_impl && rms_sr_impl != Py_None
                                && kernel_cuda_sole_candidate("nn.rms_norm.single_round.inference", rms_sr_impl);
                            rms_cache.ok = sr_def && inf_def;
                        }
                        bool wl_default_ok = (weight_obj != Py_None) || rms_wl_ok_cached;
                        if (w_ok && rms_cache.ok && wl_default_ok) {
                            PyObject* eager = cuda_eager_rms_norm(args[0], weight_obj, eps, false);
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                            // Pending or strided CUDA tensor under no_grad with weight
                            NanoString dt = xv->dtype();
                            if (weight_obj != Py_None && xv->num > 0
                                    && width <= 16384 && eps > 0.0
                                    && xv->placement.explicit_backend
                                    && xv->placement.device.backend == BackendId::Cuda) {
                                Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                                if (wv->placement == xv->placement
                                        && wv->device_id == xv->device_id) {
                                    bool sr_ok = rms_sr_sole_cached;
                                    if (dt == ns_float32 && has_op("fast_rms_norm")) {
                                        GraphEntryScope entry{true};
                                        static auto make_frms = op_constructor<VarPtr, Var*, Var*, float64>("fast_rms_norm");
                                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                        TensorPlacementScope place(xv->placement);
                                        return to_py_object<VarHolder*>(new VarHolder(make_frms(xv, wv, eps)));
                                    }
                                    if ((dt == ns_bfloat16 || dt == ns_float16)
                                            && (nd <= 3 || width > 256)
                                            && sr_ok) {
                                        // Leave short, unit-stride rows to nn.rms_norm.view.inference.
                                        // Its single-round kernel also handles packed projection offsets.
                                        const bool short_view = width <= 256 && width % 8 == 0
                                            && !xv->is_contiguous() && wv->is_contiguous()
                                            && xv->storage_strides.size() == xv->shape.size()
                                            && xv->storage_strides[nd - 1] == 1;
                                        if (!short_view && (!xv->is_contiguous() || !wv->is_contiguous())
                                                && has_op("fast_rms_norm")) {
                                            GraphEntryScope entry{true};
                                            static auto make_frms_sr = op_constructor<VarPtr, Var*, Var*, float64, bool>("fast_rms_norm");
                                            PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                            TensorPlacementScope place(xv->placement);
                                            return to_py_object<VarHolder*>(new VarHolder(make_frms_sr(xv, wv, eps, false)));
                                        }
                                        if (xv->is_contiguous() && wv->is_contiguous()
                                                && rms_src_fn && rms_src_fn != Py_None) {
                                            auto found = fast_sr_rms_sources.find(width);
                                            if (found == fast_sr_rms_sources.end()) {
                                                int64 threads = 32;
                                                while (threads < std::min<int64>(width, 1024)) threads *= 2;
                                                PyObjHolder src(PyObject_CallFunction(rms_src_fn, "LLLdO",
                                                    (long long)width, (long long)threads, (long long)(threads / 32),
                                                    eps, Py_False));
                                                if (!src.obj) { PyErr_Clear(); }
                                                else {
                                                    Py_ssize_t sz = 0;
                                                    const char* txt = PyUnicode_AsUTF8AndSize(src.obj, &sz);
                                                    if (txt) {
                                                        const auto& tok = code_source_token("", string(txt, sz));
                                                        found = fast_sr_rms_sources.emplace(width, &tok).first;
                                                    } else {
                                                        PyErr_Clear();
                                                    }
                                                }
                                            }
                                            if (found != fast_sr_rms_sources.end()) {
                                                GraphEntryScope entry{true};
                                                static auto make_pcode = op_constructor<VarPtr, NanoVector, NanoString,
                                                    vector<Var*>&&, const string*, DataMap&&, string&&>("code");
                                                PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                                TensorPlacementScope place(xv->placement);
                                                unique_ptr<VarHolder> out(new VarHolder(make_pcode(
                                                    xv->shape, dt, {xv, wv}, found->second,
                                                    DataMap{{"eps", eps}, {"_jt_rms_norm_rbw", 0.0}}, "")));
                                                out->stop_grad();
                                                return to_py_object<VarHolder*>(out.release());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (Kind == FOP_LAYER_NORM) {
                // F.layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5)
                PyObject* shape_obj = (n >= 2) ? args[1] : nullptr;
                bool has_weight = (n >= 3);
                bool has_bias = (n >= 4);
                bool has_eps = (n >= 5);
                PyObject* weight_obj = has_weight ? args[2] : Py_None;
                PyObject* bias_obj = has_bias ? args[3] : Py_None;
                PyObject* eps_obj = has_eps ? args[4] : nullptr;
                bool ok = (n >= 2 && n <= 5);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_weight && !has_weight) { has_weight = true; weight_obj = v; }
                        else if (k == fk_bias && !has_bias) { has_bias = true; bias_obj = v; }
                        else if (k == fk_eps && !has_eps) { has_eps = true; eps_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 width = 0;
                double eps = 1e-5;
                static FuncKernelEpochCache ln_cache;
                const uint64_t ln_epoch = kernel_registry_epoch();
                if (ln_cache.epoch != ln_epoch || ln_cache.extra != extra) {
                    ln_cache.epoch = ln_epoch;
                    ln_cache.extra = extra;
                    ln_cache.ok = kernel_cuda_has_no_candidates("nn.layer_norm")
                        && (kernel_cuda_has_no_candidates("nn.layer_norm.inference")
                            || (extra && extra != Py_None
                                && kernel_cuda_sole_candidate("nn.layer_norm.inference", extra)));
                }
                bool ln_override_ok = ln_cache.ok;
#ifdef IS_ACL
                if (ok && shape_obj && parse_norm_1d_width(shape_obj, width)
                        && (!eps_obj || (exact_double_arg(eps_obj, eps) && std::isfinite(eps) && eps >= 0.0))
                        && (weight_obj == Py_None || (is_plain_compat_var(weight_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(weight_obj)))
                        && (bias_obj == Py_None || (is_plain_compat_var(bias_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(bias_obj)))
                        && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl) {
                    Var* xv = GET_RAW_PTR(VarHolder, args[0])->var;
                    int nd = static_cast<int>(xv->shape.size());
                    if (nd >= 1 && xv->shape[nd - 1] == width) {
                        if (runtime_flag_no_grad()) {
                            PyObject* eager = cuda_eager_layer_norm(args[0], weight_obj, bias_obj, eps);
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                        }
                        if (weight_obj != Py_None && bias_obj != Py_None) {
                            PyObject* mapped = acl_functional_layer_norm_fast(
                                args[0], width, weight_obj, bias_obj, eps);
                            if (mapped || PyErr_Occurred()) return mapped;
                        }
                    }
                }
#endif
                if (ok && ln_override_ok && shape_obj && parse_norm_1d_width(shape_obj, width)
                        && (!eps_obj || (exact_double_arg(eps_obj, eps) && std::isfinite(eps) && eps >= 0.0))
                        && (weight_obj == Py_None || (is_plain_compat_var(weight_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(weight_obj)))
                        && (bias_obj == Py_None || (is_plain_compat_var(bias_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(bias_obj)))
                        && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && runtime_flag_no_grad()
                        && accelerator_backend_id() == BackendId::Cuda) {
                    Var* xv = GET_RAW_PTR(VarHolder, args[0])->var;
                    int nd = static_cast<int>(xv->shape.size());
                    if (nd >= 1 && xv->shape[nd - 1] == width && var_targets_cuda(xv)) {
                        bool wb_ok = true;
                        if (weight_obj != Py_None) {
                            Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                            if (wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != width
                                    || wv->placement != xv->placement || wv->device_id != xv->device_id)
                                wb_ok = false;
                        }
                        if (wb_ok && bias_obj != Py_None) {
                            Var* bv = GET_RAW_PTR(VarHolder, bias_obj)->var;
                            if (bv->dtype() != xv->dtype() || bv->shape.size() != 1 || bv->shape[0] != width
                                    || bv->placement != xv->placement || bv->device_id != xv->device_id)
                                wb_ok = false;
                        }
                        if (wb_ok) {
                            PyObject* eager = cuda_eager_layer_norm(args[0], weight_obj, bias_obj, eps);
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                            // Pending or strided CUDA tensor under no_grad -> precompiled FastLayerNormOp
                            NanoString dt = xv->dtype();
                            bool wb_place_ok = true;
                            if (weight_obj != Py_None) {
                                Var* wv = GET_RAW_PTR(VarHolder, weight_obj)->var;
                                wb_place_ok = (wv->placement == xv->placement && wv->device_id == xv->device_id);
                            }
                            if (wb_place_ok && bias_obj != Py_None) {
                                Var* bv = GET_RAW_PTR(VarHolder, bias_obj)->var;
                                wb_place_ok = (bv->placement == xv->placement && bv->device_id == xv->device_id);
                            }
                            if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                                    && xv->placement.explicit_backend && xv->placement.device.backend == BackendId::Cuda
                                    && wb_place_ok && xv->num > 0
                                    && has_op("fast_layer_norm")) {
                                GraphEntryScope entry{true};
                                PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                TensorPlacementScope place(xv->placement);
                                if (weight_obj == Py_None && bias_obj == Py_None) {
                                    static auto make_fln0 = op_constructor<VarPtr, Var*, float64>("fast_layer_norm");
                                    return to_py_object<VarHolder*>(new VarHolder(make_fln0(xv, eps)));
                                } else if (weight_obj != Py_None && bias_obj == Py_None) {
                                    static auto make_fln1 = op_constructor<VarPtr, Var*, Var*, float64>("fast_layer_norm");
                                    return to_py_object<VarHolder*>(new VarHolder(
                                        make_fln1(xv, GET_RAW_PTR(VarHolder, weight_obj)->var, eps)));
                                } else if (weight_obj != Py_None && bias_obj != Py_None) {
                                    static auto make_fln2 = op_constructor<VarPtr, Var*, Var*, Var*, float64>("fast_layer_norm");
                                    return to_py_object<VarHolder*>(new VarHolder(
                                        make_fln2(xv, GET_RAW_PTR(VarHolder, weight_obj)->var,
                                                  GET_RAW_PTR(VarHolder, bias_obj)->var, eps)));
                                }
                            }
                        }
                    }
                }
            } else if (Kind == FOP_CONV2D || Kind == FOP_CONV1D) {
                // F.conv2d / F.conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)
                PyObject* w_obj = (n >= 2) ? args[1] : nullptr;
                bool has_b = (n >= 3);
                bool has_stride = (n >= 4);
                bool has_pad = (n >= 5);
                bool has_dil = (n >= 6);
                bool has_grp = (n >= 7);
                PyObject* b_obj = has_b ? args[2] : Py_None;
                PyObject* stride_obj = has_stride ? args[3] : nullptr;
                PyObject* pad_obj = has_pad ? args[4] : nullptr;
                PyObject* dil_obj = has_dil ? args[5] : nullptr;
                PyObject* grp_obj = has_grp ? args[6] : nullptr;
                bool ok = (n >= 2 && n <= 7);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_bias && !has_b) { has_b = true; b_obj = v; }
                        else if (k == fk_stride && !has_stride) { has_stride = true; stride_obj = v; }
                        else if (k == fk_padding && !has_pad) { has_pad = true; pad_obj = v; }
                        else if (k == fk_dilation && !has_dil) { has_dil = true; dil_obj = v; }
                        else if (k == fk_groups && !has_grp) { has_grp = true; grp_obj = v; }
                        else { ok = false; break; }
                    }
                }
                int64 groups = 1;
                if (ok && grp_obj && !exact_int_arg(grp_obj, groups)) ok = false;
#ifdef IS_ACL
                if (ok && Kind == FOP_CONV2D && groups > 0 && groups <= INT_MAX
                        && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl
                        && is_plain_compat_var(w_obj, ttype, ptype)
                        && !has_blocking_torch_wrapper_state(w_obj)
                        && (b_obj == Py_None || (is_plain_compat_var(b_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(b_obj)))) {
                    PyObject* mapped = acl_functional_conv2d_fast(
                        args[0], w_obj, b_obj, stride_obj, pad_obj, dil_obj, groups);
                    if (mapped || PyErr_Occurred()) return mapped;
                }
#endif
                if (ok && groups == 1 && !amp_reg && !graph_capture_active() && keep_graph == 0
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && accelerator_backend_id() == BackendId::Cuda
                        && has_op("cudnn_conv")
                        && is_plain_compat_var(w_obj, ttype, ptype)
                        && !has_blocking_torch_wrapper_state(w_obj)
                        && (b_obj == Py_None || (is_plain_compat_var(b_obj, ttype, ptype)
                            && !has_blocking_torch_wrapper_state(b_obj)))
                        && extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 2
                        && kernel_cuda_candidates_subset("conv2d",
                            PyTuple_GET_ITEM(extra, 0), PyTuple_GET_ITEM(extra, 1))
                        && (Kind == FOP_CONV2D
                            || kernel_cuda_has_no_candidates("conv1d_width")
                            || (PyTuple_GET_SIZE(extra) >= 3
                                && PyTuple_GET_ITEM(extra, 2) != Py_None
                                && kernel_cuda_sole_candidate("conv1d_width", PyTuple_GET_ITEM(extra, 2))))) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    auto* wh = GET_RAW_PTR(VarHolder, w_obj);
                    Var* xv = xh->var;
                    Var* wv = wh->var;
                    NanoString dt = xv->dtype();
                    const bool has_bias = (b_obj != Py_None);
                    VarHolder* bh = has_bias ? GET_RAW_PTR(VarHolder, b_obj) : nullptr;
                    Var* bv = bh ? bh->var : nullptr;
                    if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && wv->dtype() == dt && (!has_bias || bv->dtype() == dt)
                            && xv->placement.explicit_backend && xv->placement.device.backend == BackendId::Cuda
                            && xv->placement == wv->placement && xv->device_id == wv->device_id
                            && (!has_bias || (bv->placement == xv->placement && bv->device_id == xv->device_id))
                            && xv->is_contiguous() && wv->is_contiguous()
                            && (!has_bias || bv->is_contiguous())
                            && xv->num > 0 && wv->num > 0) {
                        static auto make_cudnn_conv_f = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                                       string, string, string>("cudnn_conv");
                        static auto make_bcast_f = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
                        static auto make_add_f = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
                        static auto make_reshape_f = op_constructor<VarPtr, Var*, NanoVector>("reshape");
                        if (Kind == FOP_CONV2D) {
                            int sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;
                            bool p_ok = (!stride_obj || parse_int_pair(stride_obj, sh, sw))
                                && (!pad_obj || parse_int_pair(pad_obj, ph, pw))
                                && (!dil_obj || parse_int_pair(dil_obj, dh, dw));
                            if (p_ok && sh > 0 && sw > 0 && dh > 0 && dw > 0 && ph >= 0 && pw >= 0
                                    && xv->shape.size() == 4 && wv->shape.size() == 4
                                    && xv->shape[1] == wv->shape[1]
                                    && (!has_bias || (bv->shape.size() == 1 && bv->shape[0] == wv->shape[0]))) {
                                int64 kh = wv->shape[2], kw = wv->shape[3];
                                int64 pad_h = xv->shape[2] + 2LL * ph;
                                int64 pad_w = xv->shape[3] + 2LL * pw;
                                int64 eff_kh = int64(dh) * (kh - 1) + 1;
                                int64 eff_kw = int64(dw) * (kw - 1) + 1;
                                int64 oh = (kh > 0 && pad_h >= eff_kh) ? ((pad_h - eff_kh) / sh + 1) : 0;
                                int64 ow = (kw > 0 && pad_w >= eff_kw) ? ((pad_w - eff_kw) / sw + 1) : 0;
                                bool is_1x1_n1 = (kh == 1 && kw == 1
                                    && sh == 1 && sw == 1 && ph == 0 && pw == 0
                                    && xv->shape[0] == 1 && oh * ow > 1);
                                bool is_pointwise_half = (dt != ns_float32
                                    && wv->shape[2] == 1 && wv->shape[3] == 1
                                    && sh == 1 && sw == 1 && ph == 0 && pw == 0);
                                // For small/medium NCHW dense conv2d (avoiding pointwise_pixel_cuda & large NHWC TensorCore epilogue fusion >512K elems)
                                if (oh > 0 && ow > 0 && !is_1x1_n1 && !is_pointwise_half
                                        && (dt == ns_float32 || !runtime_flag_no_grad()
                                            || xv->shape[0] * oh * ow * wv->shape[0] < (int64(1) << 19))) {
                                    GraphEntryScope entry{true};
                                    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                    TensorPlacementScope place(xv->placement);
                                    VarPtr y = make_cudnn_conv_f(xh->grad_input(), wh->grad_input(),
                                        sh, sw, ph, pw, dh, dw, 1, "abcd", "oihw", "abcd");
                                    if (has_bias) {
                                        NanoVector ysh = {xv->shape[0], wv->shape[0], oh, ow};
                                        VarPtr bb = make_bcast_f(bh->grad_input(), ysh, NanoVector{0, 2, 3});
                                        y = make_add_f(y.ptr, bb.ptr, ns_add);
                                    }
                                    return to_py_object<VarHolder*>(new VarHolder(move(y)));
                                }
                            }
                        } else {
                            // FOP_CONV1D: width geometry [N, C, 1, L] matching PyTorch & _conv1d_width
                            int s = 1, p = 0, d = 1;
                            bool p_ok = (!stride_obj || parse_int_single(stride_obj, s))
                                && (!pad_obj || parse_int_single(pad_obj, p))
                                && (!dil_obj || parse_int_single(dil_obj, d));
                            if (p_ok && s > 0 && d > 0 && p >= 0
                                    && xv->shape.size() == 3 && wv->shape.size() == 3
                                    && xv->shape[1] == wv->shape[1]
                                    && (!has_bias || (bv->shape.size() == 1 && bv->shape[0] == wv->shape[0]))) {
                                int64 kl = wv->shape[2];
                                int64 pad_l = xv->shape[2] + 2LL * p;
                                int64 eff_kl = int64(d) * (kl - 1) + 1;
                                int64 ol = (kl > 0 && pad_l >= eff_kl) ? ((pad_l - eff_kl) / s + 1) : 0;
                                bool is_pw_half_1d = (dt != ns_float32 && wv->shape[2] == 1 && s == 1 && p == 0);
                                if (ol > 0 && !is_pw_half_1d
                                        && (dt == ns_float32 || !runtime_flag_no_grad()
                                            || xv->shape[0] * wv->shape[0] * ol < (int64(1) << 19))) {
                                    GraphEntryScope entry{true};
                                    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                    TensorPlacementScope place(xv->placement);
                                    NanoVector x4_sh = {xv->shape[0], xv->shape[1], 1, xv->shape[2]};
                                    NanoVector w4_sh = {wv->shape[0], wv->shape[1], 1, wv->shape[2]};
                                    VarPtr x4 = make_reshape_f(xh->grad_input(), x4_sh);
                                    VarPtr w4 = make_reshape_f(wh->grad_input(), w4_sh);
                                    VarPtr y4 = make_cudnn_conv_f(x4.ptr, w4.ptr,
                                        1, s, 0, p, 1, d, 1, "abcd", "oihw", "abcd");
                                    if (has_bias) {
                                        NanoVector y4_sh = {xv->shape[0], wv->shape[0], 1, ol};
                                        VarPtr bb = make_bcast_f(bh->grad_input(), y4_sh, NanoVector{0, 2, 3});
                                        y4 = make_add_f(y4.ptr, bb.ptr, ns_add);
                                    }
                                    NanoVector y3_sh = {xv->shape[0], wv->shape[0], ol};
                                    VarPtr y3 = make_reshape_f(y4.ptr, y3_sh);
                                    return to_py_object<VarHolder*>(new VarHolder(move(y3)));
                                }
                            }
                        }
                    }
                }
            } else if (Kind == FOP_EMBEDDING && !torch_dispatch_mode_active) {
                // The Python adapter translates active modes to ATen weight-first order.
                // F.embedding(input, weight, padding_idx=None, max_norm=None,
                //             norm_type=2.0, scale_grad_by_freq=False, sparse=False)
                PyObject* w_obj = (n >= 2) ? args[1] : nullptr;
                bool has_pad = (n >= 3), has_mn = (n >= 4), has_nt = (n >= 5);
                bool has_sg = (n >= 6), has_sp = (n >= 7);
                PyObject* pad_obj = has_pad ? args[2] : Py_None;
                PyObject* mn_obj = has_mn ? args[3] : Py_None;
                PyObject* sg_obj = has_sg ? args[5] : Py_False;
                PyObject* sp_obj = has_sp ? args[6] : Py_False;
                bool ok = (n >= 2 && n <= 7);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_padding_idx && !has_pad) { has_pad = true; pad_obj = v; }
                        else if (k == fk_max_norm && !has_mn) { has_mn = true; mn_obj = v; }
                        else if (k == fk_norm_type && !has_nt) { has_nt = true; }
                        else if (k == fk_scale_grad_by_freq && !has_sg) { has_sg = true; sg_obj = v; }
                        else if (k == fk_sparse && !has_sp) { has_sp = true; sp_obj = v; }
                        else { ok = false; break; }
                    }
                }
                static FuncKernelEpochCache emb_kcache;
                const uint64_t emb_epoch = kernel_registry_epoch();
                if (emb_kcache.epoch != emb_epoch) {
                    emb_kcache.epoch = emb_epoch;
                    emb_kcache.ok = kernel_cuda_has_no_candidates("nn.embedding");
                }
                if (ok && w_obj && pad_obj == Py_None && mn_obj == Py_None
                        && sg_obj == Py_False && sp_obj == Py_False
                        && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && is_plain_compat_var(w_obj, ttype, ptype)
                        && !has_blocking_torch_wrapper_state(w_obj)
                        && emb_kcache.ok) {
                    auto* ih = GET_RAW_PTR(VarHolder, args[0]);
                    auto* wh = GET_RAW_PTR(VarHolder, w_obj);
                    Var* iv = ih->var;
                    Var* wv = wh->var;
                    const NanoString idt = iv->dtype();
                    const NanoString wdt = wv->dtype();
                    int dt_id = -1;
                    if (wdt == ns_float32) dt_id = 0;
                    else if (wdt == ns_float16) dt_id = 1;
                    else if (wdt == ns_bfloat16) dt_id = 2;
                    if (dt_id >= 0 && (idt == ns_int32 || idt == ns_int64)
                            && wv->shape.size() == 2 && wv->shape[0] > 0 && wv->shape[1] > 0
                            && iv->num > 0 && iv->shape.size() <= 9
                            && wv->placement.explicit_backend
                            && wv->placement.device.backend == BackendId::Cuda
                            && iv->placement == wv->placement && iv->device_id == wv->device_id
                            && accelerator_backend_id() == BackendId::Cuda) {
#if defined(IS_CUDA) && !defined(IS_COREX)
                        if (PyObject* eager_out = cuda_decode_ops::cuda_eager_embedding_launch(
                                args[0], w_obj, wdt, idt, dt_id, ttype)) {
                            return eager_out;
                        }
                        if (PyErr_Occurred()) return nullptr;
#endif
                        if (has_op("fast_embedding")) {
                            GraphEntryScope entry{true};
                            static auto make_femb = op_constructor<VarPtr, Var*, Var*, int64, bool, float, float>("fast_embedding");
                            PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                            TensorPlacementScope place(wv->placement);
                            return to_py_object<VarHolder*>(new VarHolder(
                                make_femb(wh->grad_input(), iv, -1, false, 0.0f, 2.0f)));
                        }
                    }
                }
            }
        }
    }
    return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in functional dispatch");
        return nullptr;
    }
}

template PyObject* fast_functional_nn_call<FOP_RMS_NORM>(
    PyObject*, PyObject* const*, size_t, PyObject*);
template PyObject* fast_functional_nn_call<FOP_LAYER_NORM>(
    PyObject*, PyObject* const*, size_t, PyObject*);
template PyObject* fast_functional_nn_call<FOP_CONV2D>(
    PyObject*, PyObject* const*, size_t, PyObject*);
template PyObject* fast_functional_nn_call<FOP_CONV1D>(
    PyObject*, PyObject* const*, size_t, PyObject*);
template PyObject* fast_functional_nn_call<FOP_EMBEDDING>(
    PyObject*, PyObject* const*, size_t, PyObject*);

} // namespace compat_fast_detail
} // namespace jittor
