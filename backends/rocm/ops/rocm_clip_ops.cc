#ifdef IS_ROCM
#include "rocm_multi_tensor_l2_norm_op.h"
#include "rocm_multi_tensor_clip_scale_op.h"
#include "multi_tensor_clip.h"
#include "bindings/pyjt/py_converter.h"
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

VarHolder* check_tensor(PyObject* obj, int device) {
    if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)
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
    // Preserve custom update hooks and Tensor subclasses. The stock frontend
    // opts in with its class-local marker; inherited markers are insufficient.
    static auto* marker = PyUnicode_InternFromString("_frontend_autograd_policy");
    static auto* update = PyUnicode_InternFromString("update");
    static auto* data_owner = PyUnicode_InternFromString("_torch_data_owner");
    const auto* type = Py_TYPE(obj);
    if (type != &PyjtVarHolder.ht_type
            && (!PyDict_GetItem(type->tp_dict, marker)
                || type->tp_getattro != PyObject_GenericGetAttr
                || _PyType_Lookup(Py_TYPE(obj), update) != _PyType_Lookup(&PyjtVarHolder.ht_type, update)))
        return false;
    auto** attrs = _PyObject_GetDictPtr(obj);
    return !attrs || !*attrs || (!PyDict_GetItem(*attrs, update) && !PyDict_GetItem(*attrs, data_owner));
}

bool collect(PyObject* seq, int device, Var* norm, vector<Var*>& vars, bool& fp64) {
    const bool list = PyList_CheckExact(seq);
    if (!list && !PyTuple_CheckExact(seq)) return false;
    const auto count = list ? PyList_GET_SIZE(seq) : PyTuple_GET_SIZE(seq);
    if (!count) return false;
    vars.reserve(count);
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
    if (nargs < 1 || nargs > 3 || accelerator_backend_id() != BackendId::Rocm) return nullptr;
    if ((nargs > 1 && !PyBool_Check(args[1])) || (nargs > 2 && !PyBool_Check(args[2]))) return nullptr;
    bool fp64 = nargs > 1 && args[1] == Py_True;
    const bool take_sqrt = nargs < 3 || args[2] == Py_True;
    const auto device = current_device();
    vector<Var*> vars;
    if (!collect(args[0], device, nullptr, vars, fp64) || (fp64 && !rocm_clip_has_fp64(device)))
        return nullptr;
    static auto ctor = op_constructor<VarPtr, vector<Var*>&&, bool, bool>("rocm_multi_tensor_l2_norm");
    return to_py_object<VarHolder*>(new VarHolder(ctor(move(vars), fp64, take_sqrt)));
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
    if (!collect(args[0], device, holder->var, vars, fp64) || (fp64 && !rocm_clip_has_fp64(device)))
        return nullptr;
    static auto ctor = op_constructor<vector<VarPtr>, vector<Var*>&&, Var*, float64, float64>(
        "rocm_multi_tensor_clip_scale");
    return to_py_object<vector_to_tuple<VarHolder*>>(make_vh_vector(ctor(move(vars), holder->var, limit, eps)));
}

RegisterBackendOp reg_rocm_clip_l2(BackendId::Rocm, BackendOpSlot::MultiTensorL2Norm,
    dispatch_norm, "rocm_multi_tensor_l2_norm", kDtypeFloat4, /*allow_amp=*/true);
RegisterBackendOp reg_rocm_clip_scale(BackendId::Rocm, BackendOpSlot::MultiTensorClipScale,
    dispatch_scale, "rocm_multi_tensor_clip_scale", kDtypeFloat4, /*allow_amp=*/true);
} // namespace

RocmMultiTensorL2NormOp::RocmMultiTensorL2NormOp(vector<Var*>&& tensors, bool fp64, bool take_sqrt)
    : tensors(tensors), take_sqrt(take_sqrt) {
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
        out->dtype() == ns_float64, take_sqrt, narrow && take_sqrt);
}

RocmMultiTensorClipScaleOp::RocmMultiTensorClipScaleOp(vector<Var*>&& grads, Var* norm, float64 limit, float64 eps)
    : grads(grads), norm(norm), limit(limit), eps(eps) {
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
    rocm_multi_tensor_scale(batch.data(), batch.size(), describe(norm), limit, eps);
}
} // namespace jittor
#endif
