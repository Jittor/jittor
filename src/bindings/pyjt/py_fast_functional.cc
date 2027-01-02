// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_fast_decode_internal.h"
#include "bindings/pyjt/py_module_call.h"
#include "runtime/backend.h"
#ifdef IS_ACL
#include "bindings/pyjt/fast/py_cuda_decode_decl.h"
#endif
#include <cmath>
#include <cstring>
#include <limits>

namespace jittor {
using namespace compat_fast_detail;

namespace {

inline bool parse_torch_fp_dtype(PyObject* dtype_obj, NanoString& out_dt) {
    static PyObject* cached_f32_obj = nullptr;
    static PyObject* cached_f16_obj = nullptr;
    static PyObject* cached_bf16_obj = nullptr;
    if (dtype_obj == cached_f32_obj && cached_f32_obj) { out_dt = ns_float32; return true; }
    if (dtype_obj == cached_f16_obj && cached_f16_obj) { out_dt = ns_float16; return true; }
    if (dtype_obj == cached_bf16_obj && cached_bf16_obj) { out_dt = ns_bfloat16; return true; }
    const char* name = nullptr;
    PyObjHolder s_hold;
    if (PyUnicode_CheckExact(dtype_obj)) {
        name = PyUnicode_AsUTF8(dtype_obj);
    } else {
        static PyObject* k_dtype_name = PyUnicode_InternFromString("name");
        PyObject* jt_dt = PyObject_GetAttr(dtype_obj, k_dtype_name);
        if (!jt_dt) {
            PyErr_Clear();
            return false;
        }
        s_hold.assign(jt_dt);
        if (PyUnicode_CheckExact(jt_dt))
            name = PyUnicode_AsUTF8(jt_dt);
    }
    if (!name) { PyErr_Clear(); return false; }
    if (std::strcmp(name, "float32") == 0) {
        out_dt = ns_float32;
        if (!cached_f32_obj && !PyUnicode_CheckExact(dtype_obj)) {
            Py_INCREF(dtype_obj);
            cached_f32_obj = dtype_obj;
        }
        return true;
    }
    if (std::strcmp(name, "float16") == 0) {
        out_dt = ns_float16;
        if (!cached_f16_obj && !PyUnicode_CheckExact(dtype_obj)) {
            Py_INCREF(dtype_obj);
            cached_f16_obj = dtype_obj;
        }
        return true;
    }
    if (std::strcmp(name, "bfloat16") == 0) {
        out_dt = ns_bfloat16;
        if (!cached_bf16_obj && !PyUnicode_CheckExact(dtype_obj)) {
            Py_INCREF(dtype_obj);
            cached_bf16_obj = dtype_obj;
        }
        return true;
    }
    return false;
}


static PyObject* fk_p = nullptr;
static PyObject* fk_training = nullptr;
static PyObject* fk_inplace = nullptr;
static PyObject* fk_approximate = nullptr;
static PyObject* fk_dim = nullptr;
static PyObject* fk_dtype = nullptr;
static PyObject* fk_stacklevel = nullptr;
static PyObject* fk_fuse_act = nullptr;

inline void ensure_func_kw_interns() {
    if (PREDICT_BRANCH_NOT_TAKEN(!fk_p)) {
        fk_p = PyUnicode_InternFromString("p");
        fk_training = PyUnicode_InternFromString("training");
        fk_inplace = PyUnicode_InternFromString("inplace");
        fk_approximate = PyUnicode_InternFromString("approximate");
        fk_dim = PyUnicode_InternFromString("dim");
        fk_dtype = PyUnicode_InternFromString("dtype");
        fk_stacklevel = PyUnicode_InternFromString("_stacklevel");
        fk_fuse_act = PyUnicode_InternFromString("_fuse_activation");
    }
}

inline bool has_activation_fusion_offer(PyObject* x, PyObject* residual_offers_dict) {
    Var* xv = GET_RAW_PTR(VarHolder, x)->var;
    if (xv->is_finished()) return false;
    PyObject** d = _PyObject_GetDictPtr(x);
    if (d && *d && PyDict_GET_SIZE(*d) > 0) {
        ensure_func_kw_interns();
        if (PyDict_GetItem(*d, fk_fuse_act) != nullptr) return true;
    }
    if (residual_offers_dict && PyDict_CheckExact(residual_offers_dict)
            && PyDict_GET_SIZE(residual_offers_dict) > 0) {
        Op* prod = xv->input();
        if (prod && ((prod->is_op(op_ids::binary()) && prod->ns == ns_add)
                     || prod->is_op(op_ids::transpose())))
            return true;
    }
    return false;
}

template <int Kind>
PyObject* fast_functional_call(PyObject* self_obj, PyObject* const* args,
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

    if (n >= 1 && is_plain_compat_var(args[0], ttype, ptype)
            && !has_blocking_torch_wrapper_state(args[0])) {
        {
            if (Kind == FOP_DROPOUT) {
                // Exact PyTorch signature: dropout(input, p=0.5, training=True, inplace=False)
                double p = 0.5;
                int training = 1;
                bool has_p = (n >= 2);
                bool has_training = (n >= 3);
                bool has_inplace = (n >= 4);
                bool ok = (n <= 4);
                if (ok && has_p) ok = exact_double_arg(args[1], p);
                if (ok && has_training) {
                    if (!PyBool_Check(args[2])) ok = false;
                    else training = (args[2] == Py_True) ? 1 : 0;
                }
                if (ok && has_inplace) {
                    if (!PyBool_Check(args[3])) ok = false;
                }
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_p && !has_p) {
                            has_p = true;
                            if (!exact_double_arg(v, p)) { ok = false; break; }
                        } else if (k == fk_training && !has_training) {
                            has_training = true;
                            if (!PyBool_Check(v)) { ok = false; break; }
                            training = (v == Py_True) ? 1 : 0;
                        } else if (k == fk_inplace && !has_inplace) {
                            has_inplace = true;
                            if (!PyBool_Check(v)) { ok = false; break; }
                        } else {
                            ok = false; break;
                        }
                    }
                }
                if (ok && p >= 0.0 && p <= 1.0 && (!training || p == 0.0)) {
                    Py_INCREF(args[0]);
                    return args[0];
                }
            } else if (Kind == FOP_RELU && !torch_dispatch_mode_active) {
                bool inplace = false;
                bool has_inplace = (n >= 2);
                // Leave unsupported dtypes to the functional error contract.
                const auto dtype = GET_RAW_PTR(VarHolder, args[0])->var->dtype();
                bool ok = n <= 2 && dtype != ns_bool && !dtype.is_complex();
                if (ok && has_inplace) {
                    if (!PyBool_Check(args[1])) ok = false;
                    else inplace = (args[1] == Py_True);
                }
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    if (!has_inplace && PyTuple_GET_SIZE(kwnames) == 1
                            && PyTuple_GET_ITEM(kwnames, 0) == fk_inplace) {
                        if (!PyBool_Check(args[n])) ok = false;
                        else inplace = (args[n] == Py_True);
                    } else {
                        ok = false;
                    }
                }
#ifdef IS_ACL
                if (ok && !inplace && !amp_reg && runtime_flag_no_grad()
                        && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], extra)) {
                    PyObject* eager = cuda_eager_unary(args[0], static_cast<int>(FastUnaryOp::Relu));
                    if (!eager) return nullptr;
                    if (eager != Py_None) return eager;
                    Py_DECREF(eager);
                }
#endif
                if (ok && !inplace && !amp_reg && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], extra)
                        && !kernel_op_registered("nn.relu")) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    Var* xv = xh->var;
                    if ((runtime_flag_no_grad() || xv->is_stop_grad())
                            && xv->placement.explicit_backend
                            && (xv->placement.device.backend == BackendId::Cuda
                                || xv->placement.device.backend == BackendId::Cpu)) {
                        if (xv->placement.device.backend == BackendId::Cuda
                                && (xv->dtype() == ns_float32 || xv->dtype() == ns_float16
                                    || xv->dtype() == ns_bfloat16)) {
                            if (runtime_flag_no_grad() && !xv->is_finished()) {
                                PyObject* epilogue = compat_fast_detail::try_build_lt_linear_epilogue_consumer(
                                    args[0], "relu", static_cast<int>(FastUnaryOp::Relu), ttype);
                                if (epilogue || PyErr_Occurred()) return epilogue;
                            }
                            PyObject* eager = cuda_eager_unary(args[0], static_cast<int>(FastUnaryOp::Relu));
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                        }
                        GraphEntryScope entry{true};
                        static auto make_relu_u = op_constructor<VarPtr, Var*, NanoString>("unary");
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        return to_py_object<VarHolder*>(new VarHolder(make_relu_u(xh->grad_input(), ns_relu)));
                    }
                }
            } else if (Kind == FOP_SILU && !torch_dispatch_mode_active) {
                bool inplace = false;
                bool has_inplace = (n >= 2);
                bool ok = (n <= 2);
                if (ok && has_inplace) {
                    if (!PyBool_Check(args[1])) ok = false;
                    else inplace = (args[1] == Py_True);
                }
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    if (!has_inplace && PyTuple_GET_SIZE(kwnames) == 1
                            && PyTuple_GET_ITEM(kwnames, 0) == fk_inplace) {
                        if (!PyBool_Check(args[n])) ok = false;
                        else inplace = (args[n] == Py_True);
                    } else {
                        ok = false;
                    }
                }
                PyObject* silu_offers = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 1)
                    ? PyTuple_GET_ITEM(extra, 0) : extra;
                PyObject* def_silu = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 2)
                    ? PyTuple_GET_ITEM(extra, 1) : nullptr;
                static FuncKernelEpochCache silu_cache;
                const uint64_t cur_epoch = kernel_registry_epoch();
                if (silu_cache.epoch != cur_epoch || silu_cache.extra != def_silu) {
                    const bool ok_cand = kernel_cuda_has_no_candidates("nn.silu")
                        || (def_silu && def_silu != Py_None
                            && kernel_cuda_sole_candidate("nn.silu", def_silu));
                    silu_cache.ok = ok_cand;
                    silu_cache.extra = def_silu;
                    silu_cache.epoch = cur_epoch;
                }
                bool silu_override_ok = silu_cache.ok;
#ifdef IS_ACL
                if (ok && !inplace && !amp_reg && runtime_flag_no_grad()
                        && !graph_capture_active() && !state_capture_active()
                        && accelerator_backend_id() == BackendId::Acl
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], silu_offers)) {
                    static uint64_t acl_silu_epoch = 0;
                    static bool acl_silu_sole = false;
                    if (acl_silu_epoch != cur_epoch) {
                        acl_silu_sole = kernel_backend_sole_unconditional_named_candidate(
                            "nn.silu", "acl",
                            "jittor.backends.acl.kernels.neural", "_silu_acl");
                        acl_silu_epoch = cur_epoch;
                    }
                    if (acl_silu_sole && acl_dispatch_owners_unchanged()) {
                        PyObject* eager = cuda_eager_silu(args[0]);
                        if (!eager) return nullptr;
                        if (eager != Py_None) return eager;
                        Py_DECREF(eager);
                    }
                }
#endif
                if (ok && !inplace && !amp_reg && !graph_capture_active()
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], silu_offers)
                        && silu_override_ok) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    Var* xv = xh->var;
                    NanoString dt = xv->dtype();
                    if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && xv->placement.explicit_backend
                            && xv->placement.device.backend == BackendId::Cuda
                            && accelerator_backend_id() == BackendId::Cuda
                            && xv->num > 0) {
                        if (!state_capture_active()) {
                            PyObject* eager = cuda_eager_silu(args[0]);
                            if (!eager) return nullptr;
                            if (eager != Py_None) return eager;
                            Py_DECREF(eager);
                        }
                        if ((!runtime_flag_no_grad() || !state_capture_active())
                                && has_op("fast_silu")) {
                            GraphEntryScope entry{true};
                            static auto make_fsilu = op_constructor<VarPtr, Var*>("fast_silu");
                            PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                            TensorPlacementScope place(xv->placement);
                            return to_py_object<VarHolder*>(new VarHolder(make_fsilu(xh->grad_input())));
                        }
                    }
                }
            } else if (Kind == FOP_GELU) {
                bool is_tanh = false;
                bool has_approx = (n >= 2);
                bool ok = (n <= 2);
                PyObject* approx_obj = has_approx ? args[1] : nullptr;
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    if (!has_approx && PyTuple_GET_SIZE(kwnames) == 1
                            && PyTuple_GET_ITEM(kwnames, 0) == fk_approximate) {
                        approx_obj = args[n];
                    } else {
                        ok = false;
                    }
                }
                if (ok && approx_obj) {
                    if (PyUnicode_Check(approx_obj)) {
                        if (PyUnicode_CompareWithASCIIString(approx_obj, "none") == 0) is_tanh = false;
                        else if (PyUnicode_CompareWithASCIIString(approx_obj, "tanh") == 0) is_tanh = true;
                        else ok = false;
                    } else {
                        ok = false;
                    }
                }
                // `extra` is tuple(residual_offers_dict, default_gelu_train_impl_or_None, default_gelu_inf_impl_or_None)
                PyObject* res_offers = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 1)
                    ? PyTuple_GET_ITEM(extra, 0) : nullptr;
                PyObject* def_gelu_train = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 2)
                    ? PyTuple_GET_ITEM(extra, 1) : nullptr;
                PyObject* def_gelu_inf = (extra && PyTuple_CheckExact(extra) && PyTuple_GET_SIZE(extra) >= 3)
                    ? PyTuple_GET_ITEM(extra, 2) : nullptr;
#ifdef IS_ACL
                if (ok && !amp_reg && runtime_flag_no_grad()
                        && !graph_capture_active() && !state_capture_active()
                        && runtime_use_cuda() && accelerator_backend_id() == BackendId::Acl
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], res_offers)) {
                    const int op_id = is_tanh ? static_cast<int>(FastUnaryOp::GeluTanh)
                                              : static_cast<int>(FastUnaryOp::Gelu);
                    PyObject* eager = cuda_eager_unary(args[0], op_id);
                    if (!eager) return nullptr;
                    if (eager != Py_None) return eager;
                    Py_DECREF(eager);
                }
#endif
                if (ok && !amp_reg && !graph_capture_active()
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0
                        && !has_activation_fusion_offer(args[0], res_offers)) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    Var* xv = xh->var;
                    NanoString dt = xv->dtype();
                    if ((dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && xv->placement.explicit_backend
                            && xv->placement.device.backend == BackendId::Cuda
                            && accelerator_backend_id() == BackendId::Cuda
                            && xv->num > 0 && has_op("fast_unary_ext")
                            && kernel_cuda_has_no_candidates("nn.gelu")) {
                        // Respect any custom override on BOTH nn.gelu.training and nn.gelu.inference.
                        bool train_ok = kernel_cuda_has_no_candidates("nn.gelu.training")
                            || (def_gelu_train && def_gelu_train != Py_None
                                && kernel_cuda_sole_candidate("nn.gelu.training", def_gelu_train));
                        bool inf_override_ok = kernel_cuda_has_no_candidates("nn.gelu.inference")
                            || (def_gelu_inf && def_gelu_inf != Py_None
                                && kernel_cuda_sole_candidate("nn.gelu.inference", def_gelu_inf));
                        if (train_ok && inf_override_ok) {
                            if (is_tanh && runtime_flag_no_grad() && !xv->is_finished()) {
                                PyObject* epilogue = compat_fast_detail::try_build_lt_linear_epilogue_consumer(
                                    args[0], "gelu_tanh", static_cast<int>(FastUnaryOp::GeluTanh), ttype);
                                if (epilogue || PyErr_Occurred()) return epilogue;
                            }
                            const int op_id = is_tanh ? static_cast<int>(FastUnaryOp::GeluTanh)
                                                      : static_cast<int>(FastUnaryOp::Gelu);
                            // Precompiled zero-JIT CUDA FastUnaryExtOp (exact FP32-opmath fwd & bwd!)
                            // Under no_grad, defer pending tensors (Linear -> GELU fusion). Under
                            // strict kernel math, gelu_inference_cuda -> _cuda_inference_gelu
                            // already launches cuda_fast_unary_16f eagerly for >=1M finished
                            // contiguous 16f inputs (both exact and tanh); dispatch it directly
                            // here to avoid Python dispatch overhead while keeping non-strict
                            // math on the lazy gelu_and_mul fusion path.
                            bool inf_gelu_ok = !runtime_flag_no_grad()
                                || (xv->is_finished() && xv->is_contiguous()
                                    && (dt == ns_float32 || xv->num < (int64(1) << 20)
                                        || runtime_flag_cuda_kernel_math() == "strict"));
                            if (inf_gelu_ok) {
                                if (dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16) {
                                    PyObject* eager = cuda_eager_unary(args[0], op_id);
                                    if (!eager) return nullptr;
                                    if (eager != Py_None) return eager;
                                    Py_DECREF(eager);
                                }
                                GraphEntryScope entry{true};
                                static auto make_fue = op_constructor<VarPtr, Var*, int, float64, float64, int>("fast_unary_ext");
                                PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                                TensorPlacementScope place(xv->placement);
                                return to_py_object<VarHolder*>(new VarHolder(make_fue(xh->grad_input(), op_id, 0.0, 0.0, 0)));
                            }
                        }
                    }
                }
            } else if (Kind == FOP_SOFTMAX || Kind == FOP_LOG_SOFTMAX) {
                bool has_dim = (n >= 2);
                bool has_stacklevel = (n >= 3);
                bool has_dtype = (n >= 4);
                PyObject* dim_obj = has_dim ? args[1] : nullptr;
                PyObject* dtype_obj = has_dtype ? args[3] : Py_None;
                bool ok = (n <= 4);
                if (ok && kwnames) {
                    ensure_func_kw_interns();
                    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
                    for (Py_ssize_t i = 0; i < nkw; ++i) {
                        PyObject* k = PyTuple_GET_ITEM(kwnames, i);
                        PyObject* v = args[n + i];
                        if (k == fk_dim && !has_dim) { has_dim = true; dim_obj = v; }
                        else if (k == fk_dtype && !has_dtype) { has_dtype = true; dtype_obj = v; }
                        else if (k == fk_stacklevel && !has_stacklevel) { has_stacklevel = true; }
                        else { ok = false; break; }
                    }
                }
                if (ok && !amp_reg
                        && PyThreadState_GetID(PyThreadState_Get()) == tid
                        && PyList_GET_SIZE(ac) == 0) {
                    auto* xh = GET_RAW_PTR(VarHolder, args[0]);
                    Var* xv = xh->var;
                    NanoString dt = xv->dtype();
                    NanoString target_dt = dt;
                    bool dt_ok = true;
                    if (dtype_obj != Py_None) {
                        dt_ok = parse_torch_fp_dtype(dtype_obj, target_dt);
                    }
                    int nd = static_cast<int>(xv->shape.size());
                    int64 dim = -1;
                    bool dim_ok = false;
                    if (dt_ok) {
                        // Omitted/None dimensions belong to the Python
                        // compatibility wrapper. It emits Torch's legacy
                        // rank-based dimension and deprecation warning.
                        // Letting this fast dispatcher choose a dimension
                        // would bypass that contract, especially for CUDA
                        // softmax where the old path defaulted to -1.
                        if (!dim_obj || dim_obj == Py_None) {
                            dim_ok = false;
                        } else if (exact_int_arg(dim_obj, dim)) {
                            if (dim < 0) dim += nd;
                            dim_ok = (nd > 0 && dim >= 0 && dim < nd);
                        }
                    }
#ifdef IS_ACL
                    if (dt_ok && dim_ok && target_dt == dt
                            && runtime_flag_no_grad() && !save_mem && !profiler_enable
                            && !step_trace_active() && runtime_use_cuda()
                            && accelerator_backend_id() == BackendId::Acl
                            && (dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && (dt != ns_bfloat16 || acl_soc_supports_bfloat16())) {
                        Var* av = nullptr;
                        int dev_id = -1;
                        if (can_eager_cuda_var(args[0], av, dev_id)
                                && (!av->placement.explicit_backend
                                    || av->placement.device.backend == BackendId::Acl)) {
                            VarPtr out;
                            bool launched = false;
                            {
                                FastEagerCudaScope scope(dev_id, true);
                                out = alloc_cuda_var(av->shape, dt, dev_id, false);
                                launched = acl_eager_softmax(
                                    av, static_cast<int>(dim), Kind == FOP_LOG_SOFTMAX, out.ptr);
                            }
                            if (launched) {
                                return wrap_like(args[0], new VarHolder(std::move(out)));
                            }
                        }
                    }
#endif
                    int64 sm_len = (dim_ok && nd > 0) ? xv->shape[nd - 1] : 0;
                    static const OpId sm_ternary_id = get_op_id("ternary");
                    bool sm_masked_gather = (Kind == FOP_SOFTMAX && nd == 4
                        && sm_len >= 16 && sm_len <= 2048 && target_dt == ns_float32
                        && target_dt == dt && !xv->is_finished()
                        && xv->input() && xv->input()->is_op(sm_ternary_id));
                    bool sm_short_attn = (Kind == FOP_SOFTMAX && runtime_flag_no_grad()
                        && !xv->is_finished() && (nd == 3 || nd == 4) && sm_len > 0
                        && ((nd == 4 && sm_len >= 16 && sm_len <= 64 && (xv->num / sm_len) >= 1024)
                            || sm_len >= 128));
                    static FuncKernelEpochCache sm_cache;
                    const uint64_t sm_epoch = kernel_registry_epoch();
                    if (sm_cache.epoch != sm_epoch || sm_cache.extra != extra) {
                        sm_cache.epoch = sm_epoch;
                        sm_cache.extra = extra;
                        sm_cache.ok = kernel_cuda_has_no_candidates("nn.softmax")
                            || (extra && extra != Py_None && kernel_cuda_sole_candidate("nn.softmax", extra));
                    }
                    bool sm_kernel_ok = sm_cache.ok;
                    if (dt_ok && dim_ok && dim == nd - 1 && xv->num > 0 && sm_len > 0
                            && Kind == FOP_SOFTMAX && sm_len <= 4096
                            && !sm_masked_gather && !sm_short_attn
                            && (dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16)
                            && (target_dt == ns_float32 || target_dt == ns_float16 || target_dt == ns_bfloat16)
                            && xv->placement.explicit_backend
                            && xv->placement.device.backend == BackendId::Cuda
                            && accelerator_backend_id() == BackendId::Cuda
                            && has_op("fast_softmax")
                            && sm_kernel_ok) {
                        GraphEntryScope entry{true};
                        static auto make_fsm = op_constructor<VarPtr, Var*, int, bool>("fast_softmax");
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        Var* sm_in = xh->grad_input();
                        VarPtr casted;
                        if (target_dt != dt) {
                            static auto make_cast = op_constructor<VarPtr, Var*, NanoString>("unary");
                            casted = make_cast(sm_in, target_dt);
                            sm_in = casted.ptr;
                        }
                        return to_py_object<VarHolder*>(new VarHolder(
                            make_fsm(sm_in, static_cast<int>(dim), Kind == FOP_LOG_SOFTMAX)));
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

} // namespace

PyObject* make_fast_functional_dispatch(PyObject* name_obj, PyObject* fallback,
                                        PyObject* tensor_type, PyObject* param_type,
                                        PyObject* autocast_order, PyObject* extra) {
    if (!PyUnicode_Check(name_obj)) {
        PyErr_SetString(PyExc_TypeError, "name must be a str");
        return nullptr;
    }
    const char* name = PyUnicode_AsUTF8(name_obj);
    if (!name) return nullptr;

    struct FastFopMeta {
        const char* name;
        const char* qualname;
        const char* module_name;
        const char* doc;
        const char* text_sig;
        vectorcallfunc fn;
        int repr_kind;
        bool bind_c_nn;
    };
    static const FastFopMeta metas[11] = {
        {"dropout", "dropout", "torch.nn.functional",
         "Randomly zeroes some elements of the input tensor during training.",
         "(input, p=0.5, training=True, inplace=False)",
         fast_functional_call<FOP_DROPOUT>, 0, false},
        {"relu", "relu", "torch.nn.functional",
         "Applies the rectified linear unit function element-wise.",
         "(input, inplace=False)",
         fast_functional_call<FOP_RELU>, 0, false},
        {"silu", "silu", "torch.nn.functional",
         "Applies the Sigmoid Linear Unit (SiLU) function element-wise.",
         "(input, inplace=False)",
         fast_functional_call<FOP_SILU>, 0, false},
        {"gelu", "gelu", "torch._C._nn",
         "Applies the Gaussian Error Linear Units function.",
         "(input, approximate='none')",
         fast_functional_call<FOP_GELU>, 1, true},
        {"softmax", "softmax", "torch.nn.functional",
         "Applies a softmax function.",
         "(input, dim=None, _stacklevel=3, dtype=None)",
         fast_functional_call<FOP_SOFTMAX>, 0, false},
        {"log_softmax", "log_softmax", "torch.nn.functional",
         "Applies a softmax followed by a logarithm.",
         "(input, dim=None, _stacklevel=3, dtype=None)",
         fast_functional_call<FOP_LOG_SOFTMAX>, 0, false},
        {"rms_norm", "rms_norm", "torch.nn.functional",
         "Applies Root Mean Square Layer Normalization.",
         "(input, normalized_shape, weight=None, eps=None)",
         compat_fast_detail::fast_functional_nn_call<FOP_RMS_NORM>, 0, false},
        {"layer_norm", "layer_norm", "torch.nn.functional",
         "Applies Layer Normalization.",
         "(input, normalized_shape, weight=None, bias=None, eps=1e-05)",
         compat_fast_detail::fast_functional_nn_call<FOP_LAYER_NORM>, 0, false},
        {"conv2d", "_VariableFunctionsClass.conv2d", "torch",
         "Applies a 2D convolution over an input image composed of several input planes.",
         "(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)",
         compat_fast_detail::fast_functional_nn_call<FOP_CONV2D>, 2, false},
        {"conv1d", "_VariableFunctionsClass.conv1d", "torch",
         "Applies a 1D convolution over an input signal composed of several input planes.",
         "(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)",
         compat_fast_detail::fast_functional_nn_call<FOP_CONV1D>, 2, false},
        {"embedding", "embedding", "torch.nn.functional",
         "A simple lookup table that looks up embeddings in a fixed dictionary and size.",
         "(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)",
         compat_fast_detail::fast_functional_nn_call<FOP_EMBEDDING>, 0, false},
    };
    int idx = -1;
    if (strcmp(name, "dropout") == 0) idx = FOP_DROPOUT;
    else if (strcmp(name, "relu") == 0) idx = FOP_RELU;
    else if (strcmp(name, "silu") == 0) idx = FOP_SILU;
    else if (strcmp(name, "gelu") == 0) idx = FOP_GELU;
    else if (strcmp(name, "softmax") == 0) idx = FOP_SOFTMAX;
    else if (strcmp(name, "log_softmax") == 0) idx = FOP_LOG_SOFTMAX;
    else if (strcmp(name, "rms_norm") == 0) idx = FOP_RMS_NORM;
    else if (strcmp(name, "layer_norm") == 0) idx = FOP_LAYER_NORM;
    else if (strcmp(name, "conv2d") == 0) idx = FOP_CONV2D;
    else if (strcmp(name, "conv1d") == 0) idx = FOP_CONV1D;
    else if (strcmp(name, "embedding") == 0) idx = FOP_EMBEDDING;
    if (idx < 0) {
        Py_INCREF(fallback);
        return fallback;
    }

    uint64 tid = PyThreadState_GetID(PyThreadState_Get());
    const auto& m = metas[idx];
    PyObject* c_nn_mod = m.bind_c_nn ? compat_fast_detail::lookup_torch_c_nn_module() : nullptr;
    PyObject* out = compat_fast_detail::make_fast_func_object(
        m.fn,
        fallback,
        tensor_type,
        param_type ? param_type : Py_None,
        autocast_order,
        tid,
        extra ? extra : Py_None,
        nullptr,
        nullptr,
        m.name,
        m.qualname,
        m.module_name,
        m.doc,
        m.text_sig,
        c_nn_mod,
        m.repr_kind);
    Py_XDECREF(c_nn_mod);
    return out;
}


} // namespace jittor
