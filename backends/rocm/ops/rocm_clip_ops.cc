#ifdef IS_ROCM
#include "rocm_multi_tensor_l2_norm_op.h"
#include "rocm_multi_tensor_clip_scale_op.h"
#include "multi_tensor_clip.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "core/executor.h"
#include "core/var_holder.h"
#include "ops/backend_dispatch.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#include "runtime/runtime.h"
#include <unordered_set>

namespace jittor {
DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {
RocmClipDtype clip_dtype(NanoString dtype) {
    if (dtype == ns_float32) return ClipF32;
    if (dtype == ns_float16) return ClipF16;
    if (dtype == ns_bfloat16) return ClipBF16;
    CHECK(dtype == ns_float64);
    return ClipF64;
}

RocmClipTensor describe(Var* v) {
    return {v->mem_ptr, uint64_t(v->num), clip_dtype(v->dtype())};
}

void configure_clip_op(Op* op) {
    op->set_flag(OpFlags::_cuda, 1);
    op->set_flag(OpFlags::_cpu, 0);
    op->set_flag(OpFlags::_manual_set_vnbb);
}

bool can_read_plain(PyObject* obj) {
    // Admit only exact native jt.Var or stock Torch compat Tensor, never
    // user Tensor subclasses, wrapper payloads, or custom op dispatchers.
    static auto* data_owner = PyUnicode_InternFromString("_torch_data_owner");
    static auto* jt_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    static auto* wrapper_meta = PyUnicode_InternFromString("_torch_wrapper_meta");
    static auto* tf_key = PyUnicode_InternFromString("__torch_function__");
    static auto* td_key = PyUnicode_InternFromString("__torch_dispatch__");
    static auto* force_cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
    static auto* obj_state = PyUnicode_InternFromString("_torch_object_state");
    if (!data_owner || !jt_dispatch || !wrapper_meta
            || !tf_key || !td_key || !force_cpu || !obj_state)
        return false;
    auto* type = Py_TYPE(obj);
    if (!is_canonical_plain_torch_type(type, /*allow_param_and_buffer=*/false)
            || type->tp_getattro != PyObject_GenericGetAttr)
        return false;
    for (PyObject* hook_key : {jt_dispatch, wrapper_meta, td_key}) {
        auto* hook = _PyType_Lookup(type, hook_key);
        if (hook && hook != Py_None) return false;
    }
    if (!is_canonical_disabled_torch_function(type))
        return false;
    auto** attrs = _PyObject_GetDictPtr(obj);
    if (!attrs || !*attrs) return true;
    for (PyObject* flag_key : {data_owner, jt_dispatch, wrapper_meta, tf_key, td_key, force_cpu}) {
        auto* flag = PyDict_GetItem(*attrs, flag_key);
        if (flag && flag != Py_None && flag != Py_False) return false;
    }
    if (auto* raw_state = PyDict_GetItem(*attrs, obj_state); raw_state && raw_state != Py_None) {
        if (!is_canonical_object_state_type(raw_state)) return false;
        Py_INCREF(obj);
        PyObjHolder obj_ref(obj);
        Py_INCREF(raw_state);
        PyObjHolder state_ref(raw_state);
        for (const char* field : {"data_owner", "force_cpu"}) {
            PyObject* attr = PyObject_GetAttrString(state_ref.obj, field);
            if (!attr) {
                if (PyErr_ExceptionMatches(PyExc_AttributeError)) PyErr_Clear();
                return false;
            }
            const bool active = (attr != Py_None && attr != Py_False);
            Py_DECREF(attr);
            if (active) return false;
        }
        attrs = _PyObject_GetDictPtr(obj);
        if (attrs && *attrs) {
            for (PyObject* flag_key : {data_owner, jt_dispatch, wrapper_meta, tf_key, td_key, force_cpu}) {
                auto* flag = PyDict_GetItem(*attrs, flag_key);
                if (flag && flag != Py_None && flag != Py_False) return false;
            }
        }
    }
    return true;
}

VarHolder* check_tensor(PyObject* obj, int device) {
    if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)
            || !can_read_plain(obj)
            || !GET_INITED_FLAG(VarHolder, 1, obj)) return nullptr;
    auto* holder = GET_RAW_PTR(VarHolder, obj);
    const auto* v = holder->var;
    if (!v || !(backend_dtype_bit(v->dtype()) & kDtypeFloat4) || v->num < 0
            || !v->is_contiguous()
            || (!runtime_flag_no_grad() && holder->get_requires_grad())) return nullptr;
    if (v->placement.explicit_backend) {
        if (v->placement.device.backend != BackendId::Rocm || v->placement.device.index != device)
            return nullptr;
    } else if (!runtime_use_cuda() || (v->device_id >= 0 && v->device_id != device)) {
        return nullptr;
    }
    return holder;
}

bool can_write(PyObject* obj, VarHolder* holder) {
    const Var* v = holder->var;
    if (holder->view || holder->views || v->flag(VarFlags::_kept)
            || v->share_src || v->share_next || v->storage_offset_bytes) return false;
    auto version = v->peek_storage_version();
    if (version && version->externally_visible.load(std::memory_order_relaxed)) return false;
    static auto* update = PyUnicode_InternFromString("update");
    if (!update || _PyType_Lookup(Py_TYPE(obj), update) != _PyType_Lookup(&PyjtVarHolder.ht_type, update))
        return false;
    auto** attrs = _PyObject_GetDictPtr(obj);
    return !attrs || !*attrs || !PyDict_GetItem(*attrs, update);
}

bool collect(PyObject* seq, int device, Var* norm, vector<Var*>& vars, bool& fp64, bool& narrow_round) {
    const bool list = PyList_CheckExact(seq);
    if (!list && !PyTuple_CheckExact(seq)) return false;
    const auto count = list ? PyList_GET_SIZE(seq) : PyTuple_GET_SIZE(seq);
    if (!count) return false;
    vars.reserve(count);
    narrow_round = true;
    std::unordered_set<Var*> seen;
    if (norm) {
        seen.reserve(count + 1);
        seen.insert(norm);
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* item = list ? PyList_GET_ITEM(seq, i) : PyTuple_GET_ITEM(seq, i);
        auto* holder = check_tensor(item, device);
        if (!holder) return false;
        auto* v = holder->var;
        if (norm && (!can_write(item, holder) || !seen.insert(v).second)) return false;
        fp64 |= v->dtype() == ns_float64;
        vars.push_back(v);
    }
    return true;
}

PyObject* dispatch_norm(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 4 || accelerator_backend_id() != BackendId::Rocm) return nullptr;
    if ((nargs > 1 && !PyBool_Check(args[1])) || (nargs > 2 && !PyBool_Check(args[2]))) return nullptr;
    if (nargs == 4) {
        const double order = PyFloat_AsDouble(args[3]);
        if (PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
        if (order != 2.0) return nullptr;
    }
    bool fp64 = nargs > 1 && args[1] == Py_True;
    const bool take_sqrt = nargs < 3 || args[2] == Py_True;
    const auto device = current_device();
    vector<Var*> vars;
    bool narrow_round = false;
    if (!collect(args[0], device, nullptr, vars, fp64, narrow_round) || (fp64 && !rocm_clip_has_fp64(device)))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, vector<Var*>&&, bool, bool, bool>("rocm_multi_tensor_l2_norm");
    return to_py_object<VarHolder*>(new VarHolder(ctor(move(vars), fp64, take_sqrt, narrow_round)));
}

PyObject* dispatch_scale(PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 3 || nargs > 4 || accelerator_backend_id() != BackendId::Rocm) return nullptr;
    const auto device = current_device();
    auto* holder = check_tensor(args[1], device);
    if (!holder || holder->var->num != 1 || holder->view || holder->var->is_sharing()
            || holder->var->share_next) return nullptr;
    const double limit = PyFloat_AsDouble(args[2]);
    if (PyErr_Occurred()) return nullptr;
    const double eps = nargs == 4 ? PyFloat_AsDouble(args[3]) : 1e-6;
    if (PyErr_Occurred()) return nullptr;
    bool fp64 = holder->var->dtype() == ns_float64;
    vector<Var*> vars;
    bool narrow_round = false;
    if (!collect(args[0], device, holder->var, vars, fp64, narrow_round)
            || (fp64 && !rocm_clip_has_fp64(device)))
        return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, vector<Var*>&&, Var*, float64, float64, bool>(
        "rocm_multi_tensor_clip_scale");
    return to_py_object<vector_to_tuple<VarHolder*>>(
        make_vh_vector(ctor(move(vars), holder->var, limit, eps, narrow_round)));
}

RegisterBackendOp reg_rocm_clip_l2(BackendId::Rocm, BackendOpSlot::MultiTensorL2Norm,
    dispatch_norm, "rocm_multi_tensor_l2_norm", kDtypeFloat4, /*allow_amp=*/true);
RegisterBackendOp reg_rocm_clip_scale(BackendId::Rocm, BackendOpSlot::MultiTensorClipScale,
    dispatch_scale, "rocm_multi_tensor_clip_scale", kDtypeFloat4, /*allow_amp=*/true);
} // namespace

RocmMultiTensorL2NormOp::RocmMultiTensorL2NormOp(vector<Var*>&& tensors, bool fp64, bool take_sqrt, bool narrow_round)
    : tensors(tensors), take_sqrt(take_sqrt), narrow_round(narrow_round) {
    configure_clip_op(this);
    out = create_output(nullptr, fp64 ? ns_float64 : ns_float32);
    out->set_stop_grad();
}

void RocmMultiTensorL2NormOp::infer_shape() {
    out->set_shape(NanoVector{});
    out->set_flag(VarFlags::_is_scalar);
}

void RocmMultiTensorL2NormOp::run() {
    vector<RocmClipTensor> batch;
    batch.reserve(tensors.size());
    size_t tiles = 0;
    bool narrow = false;
    for (auto* v : tensors) {
        auto t = describe(v);
        tiles += rocm_clip_tiles(t.size);
        narrow |= t.dtype == ClipF16 || t.dtype == ClipBF16;
        batch.push_back(t);
    }
    auto scratch = tiles ? runtime_executor().alloc_temp(tiles * out->dsize()) : Allocation();
    rocm_multi_tensor_norm(batch.data(), batch.size(), scratch.ptr, out->mem_ptr,
        out->dtype() == ns_float64, take_sqrt, narrow && take_sqrt && narrow_round);
}

RocmMultiTensorClipScaleOp::RocmMultiTensorClipScaleOp(
    vector<Var*>&& grads, Var* norm, float64 limit, float64 eps, bool narrow_round)
    : grads(grads), norm(norm), limit(limit), eps(eps), narrow_round(narrow_round) {
    configure_clip_op(this);
    outs.reserve(grads.size());
    for (auto* v : grads) {
        auto* out = create_output(nullptr, v->dtype());
        out->set_stop_grad();
        outs.push_back(out);
    }
}

void RocmMultiTensorClipScaleOp::infer_shape() {
    for (size_t i = 0; i < grads.size(); ++i) {
        outs[i]->set_shape(grads[i]->shape);
        outs[i]->share_with(grads[i]);
    }
    if (!ordered) {
        ordered = true;
        order_after_readers(this, grads);
    }
}

void RocmMultiTensorClipScaleOp::run() {
    vector<RocmClipTensor> batch;
    batch.reserve(outs.size());
    for (auto* v : outs) batch.push_back(describe(v));
    rocm_multi_tensor_scale(batch.data(), batch.size(), describe(norm), limit, eps, narrow_round);
}
} // namespace jittor
#endif
