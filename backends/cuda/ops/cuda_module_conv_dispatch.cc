// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA Conv2d (inference + training) and Conv1d module fast-dispatch.

#if defined(IS_CUDA) && !defined(IS_COREX)

#include "ops/cuda_module_dispatch_common.h"
#include "runtime/graph_capture.h"
#include <climits>
#include <limits>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);

namespace cuda_module_dispatch {
namespace {

PyObject* conv_cudnn_kernel = nullptr;
PyObject* conv2d_allowed_kernels = nullptr;
PyObject* conv1d_width_kernel = nullptr;
uint64_t conv2d_subset_epoch = 0;
bool conv2d_subset_ok = false;
uint64_t conv1d_width_epoch = 0;
bool conv1d_width_ok = false;
PyObject* cudnn_backend = nullptr;
PyObject* conv_filter_key = nullptr;
PyObject* conv2d_name = nullptr;
PyObject* depthwise_kwargs = nullptr;
PyObject* getattribute_key = nullptr;

auto make_linear_bias_add = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");

bool conv2d_builtin_kernels_ok() {
    if (!conv_cudnn_kernel || !conv2d_allowed_kernels) return false;
    uint64_t cur = kernel_registry_epoch();
    if (conv2d_subset_epoch != cur) {
        conv2d_subset_epoch = cur;
        conv2d_subset_ok = kernel_cuda_candidates_subset(
            "conv2d", conv_cudnn_kernel, conv2d_allowed_kernels);
    }
    return conv2d_subset_ok;
}

bool conv1d_width_kernels_ok() {
    uint64_t cur = kernel_registry_epoch();
    if (conv1d_width_epoch != cur) {
        conv1d_width_epoch = cur;
        conv1d_width_ok = kernel_cuda_has_no_candidates("conv1d_width")
            || (conv1d_width_kernel
                && kernel_cuda_sole_candidate("conv1d_width", conv1d_width_kernel));
    }
    return conv1d_width_ok;
}

inline bool py_int32_arg(PyObject* value, int& out) {
    if (!PyLong_Check(value)) return false;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    if (v < INT_MIN || v > INT_MAX) return false;
    out = static_cast<int>(v);
    return true;
}

bool pair_of_ints(PyObject* value, int& a, int& b) {
    int v = 0;
    if (py_int32_arg(value, v)) {
        a = b = v;
        return true;
    }
    if (!(PyTuple_Check(value) || PyList_Check(value)) || PySequence_Size(value) != 2) return false;
    PyObjHolder first(PySequence_GetItem(value, 0)), second(PySequence_GetItem(value, 1));
    int v0 = 0, v1 = 0;
    if (!py_int32_arg(first.obj, v0) || !py_int32_arg(second.obj, v1)) return false;
    a = v0;
    b = v1;
    return true;
}

inline bool fast_conv_output_size(
        int64 input, int64 kernel, int stride, int padding, int dilation, int64& out) {
    if (input < 0 || kernel <= 0 || stride <= 0 || padding < 0 || dilation <= 0)
        return false;
    int64 pad2 = 2LL * static_cast<int64>(padding);
    if (input > std::numeric_limits<int64>::max() - pad2) return false;
    int64 padded = input + pad2;
    int64 km1 = kernel - 1;
    if (km1 > 0 && static_cast<int64>(dilation) > (std::numeric_limits<int64>::max() - 1) / km1)
        return false;
    int64 eff_k = static_cast<int64>(dilation) * km1 + 1;
    if (padded < eff_k) return false;
    out = (padded - eff_k) / static_cast<int64>(stride) + 1;
    return out > 0;
}

inline bool conv_cuda_operands_ok(const Var* a, const Var* w, const Var* b,
                                  bool require_explicit_cuda) {
    if (accelerator_backend_id() != BackendId::Cuda)
        return false;
    auto on_cuda = [&](const Var* v) {
        if (require_explicit_cuda)
            return v->placement.explicit_backend && v->placement.device.backend == BackendId::Cuda;
        return var_on_cuda_or_ambient(v);
    };
    if (!on_cuda(a) || !on_cuda(w) || (b && !on_cuda(b)))
        return false;
    if (a->placement != w->placement || a->device_id != w->device_id)
        return false;
    if (b && (b->placement != a->placement || b->device_id != a->device_id))
        return false;
    return true;
}

} // namespace

bool conv_attrs_canonical(PyObject* module, bool is_conv1d) {
    PyTypeObject* module_type = Py_TYPE(module);
    PyObject* ga_key = interned(getattribute_key, "__getattribute__");
    static PyObject* base_ga = nullptr;
    if (!base_ga) base_ga = _PyType_Lookup(&PyBaseObject_Type, ga_key);
    if (_PyType_Lookup(module_type, ga_key) != base_ga)
        return false;
    static PyObject* k_groups = nullptr;
    static PyObject* k_padding_mode = nullptr;
    static PyObject* k_stride = nullptr;
    static PyObject* k_padding = nullptr;
    static PyObject* k_dilation = nullptr;
    static PyObject* k_conv = nullptr;
    static PyObject* k_in_channels = nullptr;
    if (!k_groups) {
        k_groups = PyUnicode_InternFromString("groups");
        k_padding_mode = PyUnicode_InternFromString("padding_mode");
        k_stride = PyUnicode_InternFromString("stride");
        k_padding = PyUnicode_InternFromString("padding");
        k_dilation = PyUnicode_InternFromString("dilation");
        k_conv = PyUnicode_InternFromString("_conv");
        k_in_channels = PyUnicode_InternFromString("in_channels");
    }
    if (_PyType_Lookup(module_type, name_weight())
            || _PyType_Lookup(module_type, name_bias())
            || _PyType_Lookup(module_type, k_groups)
            || _PyType_Lookup(module_type, k_stride)
            || _PyType_Lookup(module_type, k_padding)
            || _PyType_Lookup(module_type, k_dilation))
        return false;
    PyObject* pm_attr = _PyType_Lookup(module_type, k_padding_mode);
    if (pm_attr && !(PyUnicode_CheckExact(pm_attr)
            && PyUnicode_CompareWithASCIIString(pm_attr, "zeros") == 0))
        return false;
    if (is_conv1d) {
        if (_PyType_Lookup(module_type, k_conv)
                || _PyType_Lookup(module_type, k_in_channels))
            return false;
    }
    return true;
}

void bind_conv_dispatch(PyObject* dispatch_parts) {
    bind_part(dispatch_parts, conv_cudnn_kernel, "conv_cudnn_kernel");
    bind_part(dispatch_parts, cudnn_backend, "cudnn_backend");
    bind_part(dispatch_parts, conv_filter_key, "conv_filter_key");
    if (!conv2d_name) conv2d_name = PyUnicode_InternFromString("conv2d");
    if (!depthwise_kwargs) {
        depthwise_kwargs = PyDict_New();
        PyDict_SetItemString(depthwise_kwargs, "_depthwise_fast_path", Py_True);
    }
    conv2d_subset_epoch = 0;
    conv1d_width_epoch = 0;
}

void configure_conv_fast(PyObject* conv2d_allowed, PyObject* conv1d_width_impl) {
    assign_ref(conv2d_allowed_kernels, conv2d_allowed == Py_None ? nullptr : conv2d_allowed);
    assign_ref(conv1d_width_kernel, conv1d_width_impl == Py_None ? nullptr : conv1d_width_impl);
    conv2d_subset_epoch = 0;
    conv1d_width_epoch = 0;
}

PyObject* conv2d_inference(PyObject* module, PyObject* dict, PyObject* x) {
    if (!conv_cudnn_kernel || !cudnn_backend || !conv_filter_key || !runtime_flag_no_grad() || amp_reg
            || accelerator_backend_id() != BackendId::Cuda
            || !dict || !is_var(x) || !conv_attrs_canonical(module, false))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    PyObject* groups = PyDict_GetItemString(dict, "groups");
    PyObject* mode = PyDict_GetItemString(dict, "padding_mode");
    if (!weight || !is_var(weight) || !bias || !groups || !PyLong_Check(groups)
            || PyLong_AsLong(groups) != 1)
        return nullptr;
    if (mode && !(PyUnicode_Check(mode) && PyUnicode_CompareWithASCIIString(mode, "zeros") == 0))
        return nullptr;
    bool has_bias = bias != Py_None;
    if (has_bias && !is_var(bias)) return nullptr;
    int sh, sw, ph, pw, dh, dw;
    PyObject* stride = PyDict_GetItemString(dict, "stride");
    PyObject* padding = PyDict_GetItemString(dict, "padding");
    PyObject* dilation = PyDict_GetItemString(dict, "dilation");
    if (!stride || !padding || !dilation || !pair_of_ints(stride, sh, sw)
            || !pair_of_ints(padding, ph, pw) || !pair_of_ints(dilation, dh, dw)) {
        PyErr_Clear();
        return nullptr;
    }
    if (sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0 || ph < 0 || pw < 0) return nullptr;
    Var* a = GET_RAW_PTR(VarHolder, x)->var;
    Var* w = GET_RAW_PTR(VarHolder, weight)->var;
    Var* bv_opt = has_bias ? GET_RAW_PTR(VarHolder, bias)->var : nullptr;
    NanoString dtype = a->dtype();
    if (dtype == ns_float32 && w->dtype() == ns_float32
            && (!has_bias || bv_opt->dtype() == ns_float32)
            && conv_cuda_operands_ok(a, w, bv_opt, /*require_explicit_cuda=*/true)
            && a->is_contiguous() && w->is_contiguous() && (!has_bias || bv_opt->is_contiguous())
            && !has_op_dispatch_attr(x) && !has_op_dispatch_attr(weight)
            && (!has_bias || !has_op_dispatch_attr(bias))
            && a->shape.size() == 4 && w->shape.size() == 4 && a->shape[1] == w->shape[1]
            && a->num > 0 && w->num > 0
            && (!has_bias || (bv_opt->shape.size() == 1 && bv_opt->shape[0] == w->shape[0]))) {
        int64 oh = 0, ow = 0;
        if (!fast_conv_output_size(a->shape[2], w->shape[2], sh, ph, dh, oh)
                || !fast_conv_output_size(a->shape[3], w->shape[3], sw, pw, dw, ow))
            return nullptr;
        bool is_1x1_n1 = (w->shape[2] == 1 && w->shape[3] == 1 && sh == 1 && sw == 1
                          && ph == 0 && pw == 0 && a->shape[0] == 1 && oh * ow > 1);
        if (oh > 0 && ow > 0 && !is_1x1_n1 && keep_graph != 2
                && !channels_last_source(a) && has_op("cudnn_conv")) {
            bool sel_ok = conv2d_builtin_kernels_ok();
            if (!sel_ok) {
                PyObjHolder st(Py_BuildValue("(ii)", sh, sw)), pd(Py_BuildValue("(ii)", ph, pw)),
                    dl(Py_BuildValue("(ii)", dh, dw));
                PyObjHolder call_args(PyTuple_Pack(7, x, weight, bias, st.obj, pd.obj, dl.obj, groups));
                PyObjHolder kernel(kernel_select(conv2d_name, call_args.obj, depthwise_kwargs));
                if (kernel.obj == conv_cudnn_kernel) sel_ok = true;
                else PyErr_Clear();
            }
            if (sel_ok) {
                static auto make_cudnn_conv_f32 = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                                 string, string, string>("cudnn_conv");
                TensorPlacementScope place(a->placement);
                VarPtr y = make_cudnn_conv_f32(a, w, sh, sw, ph, pw, dh, dw, 1, "abcd", "oihw", "abcd");
                if (has_bias) {
                    static auto make_bcast_b = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
                    NanoVector ysh = {a->shape[0], w->shape[0], oh, ow};
                    VarPtr bb = make_bcast_b(bv_opt, ysh, NanoVector{0, 2, 3});
                    y = make_linear_bias_add(y.ptr, bb.ptr, ns_add);
                }
                return wrap_like_input(x, move(y));
            }
        }
        return nullptr;
    }
    if ((dtype != ns_float16 && dtype != ns_bfloat16) || w->dtype() != dtype) return nullptr;
    if (has_bias && bv_opt->dtype() != dtype) return nullptr;
    if (!conv_cuda_operands_ok(a, w, bv_opt, /*require_explicit_cuda=*/false)) return nullptr;
    if (a->shape.size() != 4 || w->shape.size() != 4 || a->shape[1] != w->shape[1]) return nullptr;
    int64 oh = 0, ow = 0;
    if (!fast_conv_output_size(a->shape[2], w->shape[2], sh, ph, dh, oh)
            || !fast_conv_output_size(a->shape[3], w->shape[3], sw, pw, dw, ow))
        return nullptr;
    if (keep_graph == 2 || a->shape[0] * oh * ow * w->shape[0] >= (int64(1) << 19))
        return nullptr;
    {
        PyObjHolder on(PyObject_GetAttrString(cudnn_backend, "channels_last_activations"));
        if (!on.obj || PyObject_IsTrue(on.obj) != 1) { PyErr_Clear(); return nullptr; }
    }
    bool is_pointwise_half = (w->shape[2] == 1 && w->shape[3] == 1
                              && sh == 1 && sw == 1 && ph == 0 && pw == 0);
    if (is_pointwise_half || !conv2d_builtin_kernels_ok()) {
        PyObjHolder st(Py_BuildValue("(ii)", sh, sw)), pd(Py_BuildValue("(ii)", ph, pw)),
            dl(Py_BuildValue("(ii)", dh, dw));
        PyObjHolder call_args(PyTuple_Pack(7, x, weight, bias, st.obj, pd.obj, dl.obj, groups));
        PyObjHolder kernel(kernel_select(conv2d_name, call_args.obj, depthwise_kwargs));
        if (kernel.obj != conv_cudnn_kernel) { PyErr_Clear(); return nullptr; }
    }
    VarPtr filter;
    int64 out_c = w->shape[0], in_c = w->shape[1];
    if (w->shape[2] == 1 && w->shape[3] == 1 && w->is_contiguous()) {
        static auto make_reshape_mc = op_constructor<VarPtr, Var*, NanoVector>("reshape");
        filter = make_reshape_mc(w, {out_c, 1, 1, in_c});
    } else {
        PyObject** wdict = _PyObject_GetDictPtr(weight);
        PyObject* moved = (wdict && *wdict) ? PyDict_GetItem(*wdict, conv_filter_key) : nullptr;
        if (!moved || !PyTuple_Check(moved) || PyTuple_GET_SIZE(moved) != 2) return nullptr;
        PyObject* ptr = PyTuple_GET_ITEM(moved, 0);
        PyObject* dense = PyTuple_GET_ITEM(moved, 1);
        if (!PyLong_Check(ptr) || (Var*)PyLong_AsVoidPtr(ptr) != w || !is_var(dense)) {
            PyErr_Clear();
            return nullptr;
        }
        filter = VarPtr(GET_RAW_PTR(VarHolder, dense)->var);
    }
    VarPtr source = channels_last_source(a);
    if (!source && !a->is_finished()) {
        Op* op = a->input();
        if (op && op->is_op(op_ids::contiguous()) && op->inputs().size() == 1)
            source = channels_last_source(op->inputs().front());
    }
    static auto make_cudnn_conv = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                 string, string, string>("cudnn_conv");
    VarPtr y = make_cudnn_conv(source ? source.ptr : a, filter.ptr, sh, sw, ph, pw, dh, dw, 1,
                               source ? "acdb" : "abcd", "ohwi", "acdb");
    PyObject* out = wrap_like_input(x, move(y));
    if (has_bias) {
        PyObject* sum = PyNumber_Add(out, bias);
        Py_DECREF(out);
        if (!sum) return nullptr;
        out = sum;
    }
    Var* nhwc = GET_RAW_PTR(VarHolder, out)->var;
    PyObject* view = wrap_like_input(x, storage_view_transpose(nhwc, {0, 3, 1, 2}));
    Py_DECREF(out);
    return view;
}

PyObject* conv2d_training(PyObject* module, PyObject* dict, PyObject* x) {
    if (runtime_flag_no_grad() || amp_reg || keep_graph || graph_capture_active()
            || accelerator_backend_id() != BackendId::Cuda
            || !dict || !is_var(x) || !has_op("cudnn_conv")
            || !conv2d_builtin_kernels_ok() || !conv_attrs_canonical(module, false))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    PyObject* groups = PyDict_GetItemString(dict, "groups");
    PyObject* mode = PyDict_GetItemString(dict, "padding_mode");
    if (!weight || !is_var(weight) || !bias || !groups || !PyLong_Check(groups)
            || PyLong_AsLong(groups) != 1)
        return nullptr;
    if (mode && !(PyUnicode_Check(mode) && PyUnicode_CompareWithASCIIString(mode, "zeros") == 0))
        return nullptr;
    bool has_bias = (bias != Py_None);
    if (has_bias && !is_var(bias)) return nullptr;
    if (has_op_dispatch_attr(x) || has_op_dispatch_attr(weight)
            || (has_bias && has_op_dispatch_attr(bias)))
        return nullptr;
    int sh, sw, ph, pw, dh, dw;
    PyObject* stride = PyDict_GetItemString(dict, "stride");
    PyObject* padding = PyDict_GetItemString(dict, "padding");
    PyObject* dilation = PyDict_GetItemString(dict, "dilation");
    if (!stride || !padding || !dilation || !pair_of_ints(stride, sh, sw)
            || !pair_of_ints(padding, ph, pw) || !pair_of_ints(dilation, dh, dw)) {
        PyErr_Clear();
        return nullptr;
    }
    if (sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0 || ph < 0 || pw < 0) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = has_bias ? GET_RAW_PTR(VarHolder, bias) : nullptr;
    Var* a = xh->var; Var* w = wh->var; Var* b = bh ? bh->var : nullptr;
    NanoString dt = a->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || w->dtype() != dt || (b && b->dtype() != dt))
        return nullptr;
    if (!a->is_contiguous() || !w->is_contiguous() || (b && !b->is_contiguous()))
        return nullptr;
    if (!conv_cuda_operands_ok(a, w, b, /*require_explicit_cuda=*/true))
        return nullptr;
    if (a->shape.size() != 4 || w->shape.size() != 4 || a->shape[1] != w->shape[1]
            || a->num <= 0 || w->num <= 0)
        return nullptr;
    if (b && (b->shape.size() != 1 || b->shape[0] != w->shape[0]))
        return nullptr;
    if (dt != ns_float32 && w->shape[2] == 1 && w->shape[3] == 1
            && sh == 1 && sw == 1 && ph == 0 && pw == 0)
        return nullptr;
    int64 oh = (a->shape[2] + 2 * ph - dh * (w->shape[2] - 1) - 1) / sh + 1;
    int64 ow = (a->shape[3] + 2 * pw - dw * (w->shape[3] - 1) - 1) / sw + 1;
    if (oh <= 0 || ow <= 0) return nullptr;
    static auto make_cudnn_conv_tr = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                    string, string, string>("cudnn_conv");
    static auto make_bcast_tr = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    TensorPlacementScope place(a->placement);
    VarPtr y = make_cudnn_conv_tr(xh->grad_input(), wh->grad_input(),
        sh, sw, ph, pw, dh, dw, 1, "abcd", "oihw", "abcd");
    if (has_bias) {
        NanoVector ysh = {a->shape[0], w->shape[0], oh, ow};
        VarPtr bb = make_bcast_tr(bh->grad_input(), ysh, NanoVector{0, 2, 3});
        y = make_linear_bias_add(y.ptr, bb.ptr, ns_add);
    }
    return wrap_like_input(x, move(y));
}

PyObject* conv1d_dispatch(PyObject* module, PyObject* dict, PyObject* x) {
    if (amp_reg || keep_graph || graph_capture_active()
            || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || !dict || !is_var(x) || !has_op("cudnn_conv")
            || !conv2d_builtin_kernels_ok() || !conv1d_width_kernels_ok()
            || !conv_attrs_canonical(module, true))
        return nullptr;
    PyObject* weight = PyDict_GetItem(dict, name_weight());
    PyObject* bias = PyDict_GetItem(dict, name_bias());
    PyObject* inner_list = PyDict_GetItemString(dict, "_conv");
    PyObject* in_ch_obj = PyDict_GetItemString(dict, "in_channels");
    if (!weight || !is_var(weight) || !bias || !inner_list || !PyList_Check(inner_list)
            || PyList_GET_SIZE(inner_list) != 1 || !in_ch_obj || !PyLong_Check(in_ch_obj))
        return nullptr;
    bool has_bias = (bias != Py_None);
    if (has_bias && !is_var(bias)) return nullptr;
    if (has_op_dispatch_attr(x) || has_op_dispatch_attr(weight)
            || (has_bias && has_op_dispatch_attr(bias)))
        return nullptr;
    PyObject* inner = PyList_GET_ITEM(inner_list, 0);
    if (!conv_attrs_canonical(inner, false)) return nullptr;
    PyObject** inner_dptr = _PyObject_GetDictPtr(inner);
    if (!inner_dptr || !*inner_dptr) return nullptr;
    PyObject* idict = *inner_dptr;
    PyObject* groups = PyDict_GetItemString(idict, "groups");
    PyObject* mode = PyDict_GetItemString(idict, "padding_mode");
    if (!groups || !PyLong_Check(groups) || PyLong_AsLong(groups) != 1) return nullptr;
    if (!mode || !PyUnicode_Check(mode) || PyUnicode_CompareWithASCIIString(mode, "zeros") != 0)
        return nullptr;
    int s, dummy_s, p, dummy_p, d, dummy_d;
    PyObject* stride = PyDict_GetItemString(idict, "stride");
    PyObject* padding = PyDict_GetItemString(idict, "padding");
    PyObject* dilation = PyDict_GetItemString(idict, "dilation");
    if (!stride || !padding || !dilation || PyUnicode_Check(padding)
            || !pair_of_ints(stride, s, dummy_s)
            || !pair_of_ints(padding, p, dummy_p)
            || !pair_of_ints(dilation, d, dummy_d)) {
        PyErr_Clear();
        return nullptr;
    }
    if (s <= 0 || d <= 0 || p < 0) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = has_bias ? GET_RAW_PTR(VarHolder, bias) : nullptr;
    Var* a = xh->var; Var* w = wh->var; Var* b = bh ? bh->var : nullptr;
    NanoString dt = a->dtype();
    if ((dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16)
            || w->dtype() != dt || (b && b->dtype() != dt))
        return nullptr;
    if (!a->is_contiguous() || !w->is_contiguous() || (b && !b->is_contiguous()))
        return nullptr;
    if (!conv_cuda_operands_ok(a, w, b, /*require_explicit_cuda=*/true))
        return nullptr;
    int64 in_c = PyLong_AsLongLong(in_ch_obj);
    if (a->shape.size() != 3 || w->shape.size() != 3 || a->shape[1] != in_c
            || w->shape[1] != in_c || a->num <= 0 || w->num <= 0)
        return nullptr;
    if (b && (b->shape.size() != 1 || b->shape[0] != w->shape[0]))
        return nullptr;
    if (dt != ns_float32 && w->shape[2] == 1 && s == 1 && p == 0)
        return nullptr;
    int64 ol = 0;
    if (!fast_conv_output_size(a->shape[2], w->shape[2], s, p, d, ol))
        return nullptr;
    if (runtime_flag_no_grad() && dt != ns_float32
            && a->shape[0] * w->shape[0] * ol >= (int64(1) << 19))
        return nullptr;
    static auto make_reshape_c1 = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    static auto make_cudnn_conv_c1 = op_constructor<VarPtr, Var*, Var*, int, int, int, int, int, int, int,
                                                    string, string, string>("cudnn_conv");
    static auto make_bcast_c1 = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");
    TensorPlacementScope place(a->placement);
    VarPtr x4 = make_reshape_c1(xh->grad_input(), NanoVector{a->shape[0], a->shape[1], 1, a->shape[2]});
    VarPtr w4 = make_reshape_c1(wh->grad_input(), NanoVector{w->shape[0], w->shape[1], 1, w->shape[2]});
    VarPtr y4 = make_cudnn_conv_c1(x4.ptr, w4.ptr, 1, s, 0, p, 1, d, 1, "abcd", "oihw", "abcd");
    if (has_bias) {
        NanoVector y4_sh = {a->shape[0], w->shape[0], 1, ol};
        VarPtr bb = make_bcast_c1(bh->grad_input(), y4_sh, NanoVector{0, 2, 3});
        y4 = make_linear_bias_add(y4.ptr, bb.ptr, ns_add);
    }
    VarPtr y3 = make_reshape_c1(y4.ptr, NanoVector{a->shape[0], w->shape[0], ol});
    return wrap_like_input(x, move(y3));
}

} // namespace cuda_module_dispatch
} // namespace jittor

#endif
