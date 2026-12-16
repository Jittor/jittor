#include "bindings/pyjt/py_matmul.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_module_call.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "core/var_holder.h"
#include "ops/op_register.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"
#include "type/nano_string.h"

namespace jittor {

DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);
DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {
auto make_cublas_batched_matmul =
    op_constructor<VarPtr, Var*, Var*, bool, bool, float>("cublas_batched_matmul");

struct MatmulPrecisionScope {
    int saved = amp_reg;
    explicit MatmulPrecisionScope(bool half_operands) {
        // Half operands keep their result dtype while the generic reduction
        // accumulates in float32, as in matrix._contraction_scope.
        if (half_operands) amp_reg &= ~(amp_prefer16 | amp_prefer_bfloat16);
        amp_reg |= amp_keep_reduce;
    }
    ~MatmulPrecisionScope() { amp_reg = saved; }
};
} // namespace

PyObject* matmul_contraction_call(PyObject* body, PyObject* fallback,
                                PyObject* a, PyObject* b) {
    if (!PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(b, &PyjtVarHolder.ht_type)) {
        return PyObject_CallFunctionObjArgs(fallback, a, b, nullptr);
    }
    Var* av = GET_RAW_PTR(VarHolder, a)->var;
    Var* bv = GET_RAW_PTR(VarHolder, b)->var;
    const auto& as = av->shape;
    const auto& bs = bv->shape;
    bool valid = as.size() >= 2 && as.size() == bs.size()
        && as[as.size()-1] == bs[bs.size()-2];
    if (valid) for (uint i = 0; i + 2 < as.size(); ++i) {
        if (as[i] != bs[i] && as[i] != 1 && bs[i] != 1) {
            valid = false;
            break;
        }
    }
    if (!valid)
        return PyObject_CallFunctionObjArgs(fallback, a, b, nullptr);
    auto ad = av->dtype(), bd = bv->dtype();
    MatmulPrecisionScope scope((ad == ns_float16 || ad == ns_bfloat16)
                               && (bd == ns_float16 || bd == ns_bfloat16));
    // RAII also restores the caller's flags when a provider raises or makes
    // a nested matrix product. No result or execution graph is retained.
    return PyObject_CallFunctionObjArgs(body, a, b, nullptr);
}

PyObject* cublas_matmul_matching_batch(PyObject* a, PyObject* b,
                                      bool trans_a, bool trans_b, float alpha) {
    if (!runtime_flag_no_grad() || accelerator_backend_id() != BackendId::Cuda
            || !has_op("cublas_batched_matmul")
            || !PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(b, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* left = GET_RAW_PTR(VarHolder, a);
    auto* right = GET_RAW_PTR(VarHolder, b);
    const auto& as = left->var->shape;
    const auto& bs = right->var->shape;
    if (as.size() < 3 || as.size() != bs.size() || left->var->num < 0 || right->var->num < 0)
        Py_RETURN_NONE;
    for (uint i = 0; i + 2 < as.size(); ++i)
        if (as[i] != bs[i]) Py_RETURN_NONE;
    PyObject* values[] = {a, b};
    PyTensorFrontendScope scope(nullptr, values, 2);
    auto* av = left->grad_input();
    auto* bv = right->grad_input();
    return to_py_object<VarHolder*>(
        new VarHolder(make_cublas_batched_matmul(av, bv, trans_a, trans_b, alpha)));
}

PyObject* cublas_matmul_frontend(PyObject* a, PyObject* b,
                                PyObject* tensor_type, PyObject* provider) {
    if (!runtime_flag_no_grad() || amp_reg || graph_capture_active()
            || reinterpret_cast<PyObject*>(Py_TYPE(a)) != tensor_type
            || reinterpret_cast<PyObject*>(Py_TYPE(b)) != tensor_type
            || !PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            || accelerator_backend_id() != BackendId::Cuda
            || !has_op("cublas_batched_matmul"))
        Py_RETURN_NONE;
    auto* left = GET_RAW_PTR(VarHolder, a);
    auto* right = GET_RAW_PTR(VarHolder, b);
    Var* av = left->var;
    Var* bv = right->var;
    if (av->dtype() != ns_float32 || bv->dtype() != ns_float32
            || !av->placement.explicit_backend || av->placement.device.backend != BackendId::Cuda
            || av->placement != bv->placement || av->num <= 0 || bv->num <= 0)
        Py_RETURN_NONE;
    const auto& as = av->shape;
    const auto& bs = bv->shape;
    const auto rank = as.size();
    if (rank < 3 || rank != bs.size() || as[rank - 1] != bs[rank - 2]) Py_RETURN_NONE;
    for (int i = 0; i + 2 < rank; ++i)
        if (as[i] != bs[i]) Py_RETURN_NONE;
    if (!kernel_selects_cublas("batched_matmul", provider, ns_float32)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }

    // Preserve the standard relay's interpretation of last-two-axis views
    // and the frontend's precision and result type.
    PyTensorFrontendScope frontend(Py_TYPE(a));
    MatmulPrecisionScope precision(false);
    if (auto product = try_masked_attention_value(av, bv))
        return to_py_object<VarHolder*>(new VarHolder(move(product)));
    unique_ptr<VarHolder> a_base, b_base;
    if (left->is_last2_transpose_view()) a_base.reset(left->transpose_view_base());
    if (right->is_last2_transpose_view()) b_base.reset(right->transpose_view_base());
    av = (a_base ? a_base.get() : left)->grad_input();
    bv = (b_base ? b_base.get() : right)->grad_input();
    return to_py_object<VarHolder*>(new VarHolder(
        make_cublas_batched_matmul(av, bv, bool(a_base), bool(b_base), 1.0f)));
}

// ============================================================================
// Unified C++ fast dispatch for torch.matmul, torch.bmm, Tensor.__matmul__,
// and F.linear (2D/3D/4D+, fp32/fp16/bf16, BOTH no_grad & grad).
// ============================================================================
namespace compat_fast_detail {

static auto make_cublas_mm =
    op_constructor<VarPtr, Var*, Var*, bool, bool, bool>("cublas_matmul");
static auto make_mm_binary =
    op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_mm_unary =
    op_constructor<VarPtr, Var*, NanoString>("unary");

inline bool is_plain_mm_var(PyObject* obj, PyObject* tensor_type, PyObject* param_type) {
    PyTypeObject* tp = Py_TYPE(obj);
    return tp == reinterpret_cast<PyTypeObject*>(tensor_type)
        || (param_type && param_type != Py_None && tp == reinterpret_cast<PyTypeObject*>(param_type));
}

inline bool is_gemm_dtype(NanoString dt) {
    return dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16;
}

static bool has_custom_op_dispatch(PyObject* obj) {
    static PyObject* k_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    static PyObject* k_batched_slice = PyUnicode_InternFromString("_jt_batched_slice");
    PyObject** dict = _PyObject_GetDictPtr(obj);
    if (!dict || !*dict || PyDict_GET_SIZE(*dict) == 0) return false;
    return PyDict_GetItem(*dict, k_dispatch) != nullptr
        || PyDict_GetItem(*dict, k_batched_slice) != nullptr;
}

PyObject* fast_matmul_dispatch(PyObject* a, PyObject* b, bool is_bmm,
                               PyObject* tensor_type, PyObject* param_type,
                               PyObject* autocast_order, uint64 thread_id,
                               PyObject* cublas_matmul_provider,
                               PyObject* cublas_bmm_provider) {
    if (amp_reg || graph_capture_active() || keep_graph == 2
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || !autocast_order
            || PyThreadState_GetID(PyThreadState_Get()) != thread_id
            || PyList_GET_SIZE(autocast_order) != 0
            || !is_plain_mm_var(a, tensor_type, param_type)
            || !is_plain_mm_var(b, tensor_type, param_type)
            || has_blocking_torch_wrapper_state(a)
            || has_blocking_torch_wrapper_state(b))
        return nullptr;

    auto* left = GET_RAW_PTR(VarHolder, a);
    auto* right = GET_RAW_PTR(VarHolder, b);
    Var* av = left->var;
    Var* bv = right->var;
    const NanoString dt = av->dtype();
    if (!is_gemm_dtype(dt) || bv->dtype() != dt
            || !av->placement.explicit_backend || av->placement.device.backend != BackendId::Cuda
            || av->placement != bv->placement || av->device_id != bv->device_id
            || av->num <= 0 || bv->num <= 0)
        return nullptr;

    const auto& as = av->shape;
    const auto& bs = bv->shape;
    const int rank = static_cast<int>(as.size());
    if (rank != static_cast<int>(bs.size())) return nullptr;
    if (is_bmm) {
        if (rank != 3) return nullptr;
    } else {
        if (rank < 2) return nullptr;
    }
    if (as[rank - 1] != bs[rank - 2]) return nullptr;

    if (rank == 2) {
        if (!has_op("cublas_matmul") || !cublas_matmul_provider || cublas_matmul_provider == Py_None)
            return nullptr;
        // Preserve batched slice matmul grouping for large 2D slices
        if (as[0] >= 64 && as[1] >= 128 && bs[1] >= 128) {
            if (has_custom_op_dispatch(b)) return nullptr;
            if (!bv->is_finished() && bv->input() && bv->input()->is_op(op_ids::getitem()))
                return nullptr;
        }
        if (!kernel_selects_cublas("matmul", cublas_matmul_provider, dt)) {
            if (PyErr_Occurred()) return nullptr;
            return nullptr;
        }
        const bool ng = runtime_flag_no_grad();
        bool ta = false, tb = false;
        unique_ptr<VarHolder> a_base, b_base;
        if (left->is_last2_transpose_view()) {
            if (!ng) return nullptr;
            a_base.reset(left->transpose_view_base());
            ta = true;
        }
        if (right->is_last2_transpose_view()) {
            if (!ng) return nullptr;
            b_base.reset(right->transpose_view_base());
            tb = true;
        }
        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
        TensorPlacementScope place(av->placement);
        MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
        Var* lhs = (a_base ? a_base.get() : left)->grad_input();
        Var* rhs = (b_base ? b_base.get() : right)->grad_input();
        return to_py_object<VarHolder*>(new VarHolder(make_cublas_mm(lhs, rhs, ta, tb, false)));
    }

    // rank >= 3: matching batch dimensions
    for (int i = 0; i + 2 < rank; ++i) {
        if (as[i] != bs[i]) return nullptr;
    }
    if (!has_op("cublas_batched_matmul") || !cublas_bmm_provider || cublas_bmm_provider == Py_None)
        return nullptr;
    if (!kernel_selects_cublas("batched_matmul", cublas_bmm_provider, dt)) {
        if (PyErr_Occurred()) return nullptr;
        return nullptr;
    }
    const bool ng = runtime_flag_no_grad();
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(av->placement);
    MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
    if (ng && dt == ns_float32) {
        if (auto product = try_masked_attention_value(av, bv))
            return to_py_object<VarHolder*>(new VarHolder(move(product)));
    }
    unique_ptr<VarHolder> a_base, b_base;
    bool ta = false, tb = false;
    if (left->is_last2_transpose_view()) {
        if (!ng) return nullptr;
        a_base.reset(left->transpose_view_base());
        ta = true;
    }
    if (right->is_last2_transpose_view()) {
        if (!ng) return nullptr;
        b_base.reset(right->transpose_view_base());
        tb = true;
    }
    Var* lhs = (a_base ? a_base.get() : left)->grad_input();
    Var* rhs = (b_base ? b_base.get() : right)->grad_input();
    return to_py_object<VarHolder*>(new VarHolder(
        make_cublas_batched_matmul(lhs, rhs, ta, tb, 1.0f)));
}

} // namespace compat_fast_detail

namespace {

static PyObject* lin_kw_bias = nullptr;
static PyObject* tmm_fallback = nullptr;
static PyObject* tmm_tensor_type = nullptr;
static PyObject* tmm_param_type = nullptr;
static PyObject* tmm_autocast_order = nullptr;
static PyObject* tmm_mm_prov = nullptr;
static PyObject* tmm_bmm_prov = nullptr;
static uint64 tmm_thread_id = 0;

inline void tmm_replace_ref(PyObject*& slot, PyObject* val) {
    Py_XINCREF(val);
    Py_XDECREF(slot);
    slot = val;
}

PyObject* fast_tensor_matmul_method(PyObject* self, PyObject* const* args,
                                    Py_ssize_t n, PyObject* kwnames) {
    try {
        if (n == 1 && !kwnames) {
            GraphEntryScope entry{true};
            PyObject* out = compat_fast_detail::fast_matmul_dispatch(
                self, args[0], false, tmm_tensor_type, tmm_param_type,
                tmm_autocast_order, tmm_thread_id, tmm_mm_prov, tmm_bmm_prov);
            if (out || PyErr_Occurred()) return out;
        }
        Py_ssize_t total = n + (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
        PyObject* stack_buf[8];
        vector<PyObject*> heap_buf;
        PyObject** argv = stack_buf;
        if (total + 1 > 8) {
            heap_buf.resize(total + 1);
            argv = heap_buf.data();
        }
        argv[0] = self;
        for (Py_ssize_t i = 0; i < total; ++i) argv[i + 1] = args[i];
        return PyObject_Vectorcall(tmm_fallback, argv, static_cast<size_t>(n + 1), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in __matmul__");
        return nullptr;
    }
}

PyObject* fast_linear_call(PyObject* state, PyObject* const* args,
                           Py_ssize_t n, PyObject* kwnames) {
    try {
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
    PyObject* ttype = PyTuple_GET_ITEM(state, 1);
    PyObject* ptype = PyTuple_GET_ITEM(state, 2);
    PyObject* ac = PyTuple_GET_ITEM(state, 3);
    uint64 tid = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 4));
    PyObject* mm_prov = PyTuple_GET_ITEM(state, 5);
    PyObject* lt_header = PyTuple_GET_ITEM(state, 6);
    PyObject* lt_source = PyTuple_GET_ITEM(state, 7);

    PyObject* x_obj = nullptr;
    PyObject* w_obj = nullptr;
    PyObject* b_obj = Py_None;
    bool args_ok = false;
    if ((!kwnames)) {
        if (n == 2) { x_obj = args[0]; w_obj = args[1]; args_ok = true; }
        else if (n == 3) { x_obj = args[0]; w_obj = args[1]; b_obj = args[2]; args_ok = true; }
    } else if (n == 2 && PyTuple_GET_SIZE(kwnames) == 1) {
        if (!lin_kw_bias) lin_kw_bias = PyUnicode_InternFromString("bias");
        if (PyTuple_GET_ITEM(kwnames, 0) == lin_kw_bias) {
            x_obj = args[0]; w_obj = args[1]; b_obj = args[2]; args_ok = true;
        }
    }

    if (args_ok && !amp_reg && !graph_capture_active() && keep_graph == 0
            && !is_parallel_linear_scope_active()
            && runtime_use_cuda() && accelerator_backend_id() == BackendId::Cuda
            && PyThreadState_GetID(PyThreadState_Get()) == tid
            && PyList_GET_SIZE(ac) == 0
            && compat_fast_detail::is_plain_mm_var(x_obj, ttype, ptype)
            && compat_fast_detail::is_plain_mm_var(w_obj, ttype, ptype)
            && (b_obj == Py_None || compat_fast_detail::is_plain_mm_var(b_obj, ttype, ptype))
            && !compat_fast_detail::has_blocking_torch_wrapper_state(x_obj)
            && !compat_fast_detail::has_blocking_torch_wrapper_state(w_obj)
            && !compat_fast_detail::has_custom_op_dispatch(x_obj)
            && !compat_fast_detail::has_custom_op_dispatch(w_obj)
            && (b_obj == Py_None || !compat_fast_detail::has_blocking_torch_wrapper_state(b_obj))) {
        try {
            GraphEntryScope entry{true};
            auto* xh = GET_RAW_PTR(VarHolder, x_obj);
            auto* wh = GET_RAW_PTR(VarHolder, w_obj);
            Var* xv = xh->var;
            Var* wv = wh->var;
            const NanoString dt = xv->dtype();
            const int xrank = static_cast<int>(xv->shape.size());
            const bool has_bias = (b_obj != Py_None);
            VarHolder* bh = has_bias ? GET_RAW_PTR(VarHolder, b_obj) : nullptr;
            Var* bv = bh ? bh->var : nullptr;
            if (compat_fast_detail::is_gemm_dtype(dt) && wv->dtype() == dt
                    && (!has_bias || bv->dtype() == dt)
                    && xrank >= 2 && wv->shape.size() == 2
                    && xv->shape[xrank - 1] == wv->shape[1]
                    && (!has_bias || (bv->shape.size() == 1 && bv->shape[0] == wv->shape[0]))
                    && xv->num > 0 && wv->num > 0
                    && xv->placement.explicit_backend && xv->placement.device.backend == BackendId::Cuda
                    && xv->placement == wv->placement && xv->device_id == wv->device_id
                    && (!has_bias || (bv->placement == xv->placement && bv->device_id == xv->device_id))
                    && has_op("cublas_matmul")
                    && mm_prov != Py_None
                    && kernel_selects_cublas("matmul", mm_prov, dt)) {
                const bool ng = runtime_flag_no_grad();
                const int64 cin = wv->shape[1];
                const int64 cout = wv->shape[0];
                const int64 rows = xv->num / cin;
                if (!has_bias) {
                    // Decode GEMV fast path for rows<=4 FP16/BF16 inference
                    if (ng && (dt == ns_float16 || dt == ns_bfloat16)
                            && xv->is_contiguous() && wv->is_contiguous()) {
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        if (auto out = cuda_inference_row_linear(xv, wv))
                            return to_py_object<VarHolder*>(new VarHolder(move(out)));
                    }
                    // Large training products defer to lt_linear_train_cuda tuning
                    if (ng || rows < 1024 || double(rows) * cout * cin < double(int64(1) << 28)) {
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
                        Var* xg = xh->grad_input();
                        Var* wg = wh->grad_input();
                        return to_py_object<VarHolder*>(new VarHolder(
                            compat_fast_detail::make_cublas_mm(xg, wg, false, true, false)));
                    }
                } else {
                    // Bias linear
                    if (ng && xv->is_contiguous() && wv->is_contiguous() && bv->is_contiguous()) {
                        if (dt == ns_float16 || dt == ns_bfloat16) {
                            PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                            TensorPlacementScope place(xv->placement);
                            if (auto out = cuda_inference_row_linear_bias(xv, wv, bv))
                                return to_py_object<VarHolder*>(new VarHolder(move(out)));
                        }
                        if ((dt == ns_float32 || dt == ns_float16)
                                && rows * cout * cin >= (int64(1) << 18)) {
                            PyObject* lt_out = compat_fast_detail::build_lt_linear_inference_shared(
                                x_obj, w_obj, b_obj, lt_header, lt_source);
                            if (lt_out || PyErr_Occurred()) return lt_out;
                        }
                    }
                    // General bias linear (fp32/fp16/bf16, both no_grad & grad, preserving 1-rounding bf16 accumulator!)
                    if ((ng || rows < 1024 || double(rows) * cout * cin < double(int64(1) << 28))
                            && xv->is_contiguous() && wv->is_contiguous() && bv->is_contiguous()) {
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
                        Var* xg = xh->grad_input();
                        Var* wg = wh->grad_input();
                        Var* bg = bh->grad_input();
                        if (dt == ns_bfloat16) {
                            // Exact 1-rounding BF16 accumulator matching _linear_bias_accumulator:
                            // (cublas_matmul(x, w, False, True, fp32_output=True) + bias.float32()).cast(bf16)
                            VarPtr prod = compat_fast_detail::make_cublas_mm(xg, wg, false, true, true);
                            VarPtr bf32 = compat_fast_detail::make_mm_unary(bg, ns_float32);
                            VarPtr sum = compat_fast_detail::make_mm_binary(prod.ptr, bf32.ptr, ns_add);
                            VarPtr out = compat_fast_detail::make_mm_unary(sum.ptr, ns_bfloat16);
                            return to_py_object<VarHolder*>(new VarHolder(move(out)));
                        }
                        if (!ng && rows >= 64 && rows <= 512 && cout >= 512 && cin >= 512) {
                            static auto make_biased_mm = op_constructor<VarPtr, Var*, Var*, bool, bool, bool, Var*>("cublas_matmul");
                            return to_py_object<VarHolder*>(new VarHolder(
                                make_biased_mm(xg, wg, false, true, false, bg)));
                        }
                        VarPtr prod = compat_fast_detail::make_cublas_mm(xg, wg, false, true, false);
                        VarPtr out = compat_fast_detail::make_mm_binary(prod.ptr, bg, ns_add);
                        return to_py_object<VarHolder*>(new VarHolder(move(out)));
                    }
                }
            }
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in linear");
        return nullptr;
    }
}

} // namespace

PyObject* make_fast_tensor_matmul(PyObject* fallback, PyObject* tensor_type,
                                  PyObject* param_type, PyObject* autocast_order,
                                  PyObject* cublas_matmul_provider,
                                  PyObject* cublas_bmm_provider) {
    USER_CHECK(PyType_Check(tensor_type)) << "tensor_type must be a type";
    tmm_replace_ref(tmm_fallback, fallback);
    tmm_replace_ref(tmm_tensor_type, tensor_type);
    tmm_replace_ref(tmm_param_type, param_type == Py_None ? nullptr : param_type);
    tmm_replace_ref(tmm_autocast_order, autocast_order);
    tmm_replace_ref(tmm_mm_prov, cublas_matmul_provider == Py_None ? nullptr : cublas_matmul_provider);
    tmm_replace_ref(tmm_bmm_prov, cublas_bmm_provider == Py_None ? nullptr : cublas_bmm_provider);
    tmm_thread_id = PyThreadState_GetID(PyThreadState_Get());
    static PyMethodDef def = {"__matmul__", reinterpret_cast<PyCFunction>(fast_tensor_matmul_method),
        METH_FASTCALL | METH_KEYWORDS,
        "__matmul__($self, /, other)\n--\n\nReturn self@other."};
    return PyDescr_NewMethod(reinterpret_cast<PyTypeObject*>(tensor_type), &def);
}

PyObject* make_fast_linear(PyObject* fallback, PyObject* tensor_type,
                           PyObject* param_type, PyObject* autocast_order,
                           PyObject* cublas_matmul_provider,
                           PyObject* lt_linear_header,
                           PyObject* lt_linear_source) {
    static PyMethodDef def = {"linear", reinterpret_cast<PyCFunction>(fast_linear_call),
        METH_FASTCALL | METH_KEYWORDS,
        "linear($self, /, input, weight, bias=None)\n--\n\nApplies a linear transformation."};
    uint64 tid = PyThreadState_GetID(PyThreadState_Get());
    PyObjHolder tid_obj(PyLong_FromUnsignedLongLong(tid));
    PyObjHolder state(PyTuple_Pack(8, fallback, tensor_type,
        param_type ? param_type : Py_None, autocast_order, tid_obj.obj,
        cublas_matmul_provider ? cublas_matmul_provider : Py_None,
        lt_linear_header ? lt_linear_header : Py_None,
        lt_linear_source ? lt_linear_source : Py_None));
    if (!state.obj) return nullptr;
    PyObject* owner = PyObject_GetAttrString(fallback, "__module__");
    if (!owner) { PyErr_Clear(); owner = Py_None; Py_INCREF(owner); }
    PyObjHolder owner_hold(owner);
    return PyCFunction_NewEx(&def, state.obj, owner_hold.obj);
}

} // namespace jittor
