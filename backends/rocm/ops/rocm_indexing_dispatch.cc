// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#ifdef IS_ROCM
#include "rocm_fast_common.h"
#include "ops/composite/setitem_op.h"
#include <climits>
#include <map>
#include <tuple>

namespace jittor {
namespace rocm_fast_ops {
namespace {
using namespace compat_fast_detail;

PyObject* gather_owners = nullptr;
PyObject* getitem_owner = nullptr;
PyObject* scatter_owners = nullptr;
PyObject* setitem_owner = nullptr;

struct IndexRegistry {
    enum class Gather { Blocked, Empty, Axis };
    uint64_t epoch = 0;
    Gather gather = Gather::Blocked;
    bool scatter = false;

    void refresh() {
        auto current = kernel_registry_epoch();
        if (epoch == current) return;
        gather = Gather::Blocked;
        if (kernel_backend_has_no_candidates("tensor.getitem", "rocm")) {
            if (kernel_backend_has_no_candidates("tensor.gather", "rocm"))
                gather = Gather::Empty;
            else if (kernel_backend_sole_named_candidate(
                    "tensor.gather", "rocm", "jittor.backends.rocm.kernels",
                    "_core.axis_gather_gather", "_core.axis_gather_supported",
                    {ns_float16, ns_bfloat16, ns_float32, ns_int32, ns_int64}))
                gather = Gather::Axis;
        }
        scatter = kernel_backend_has_no_candidates("tensor.scatter", "rocm")
            && kernel_backend_has_no_candidates("tensor.setitem", "rocm");
        epoch = current;
    }
};
IndexRegistry registry;

bool bindings_match(PyObject* bindings) {
    if (!bindings) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        auto* owner = PyTuple_GET_ITEM(bindings, i);
        if (PyDict_GetItem(PyTuple_GET_ITEM(owner, 0), PyTuple_GET_ITEM(owner, 1))
                != PyTuple_GET_ITEM(owner, 2)) return false;
    }
    return true;
}

bool method_matches(PyObject* x, PyObject* key, PyObject* owner) {
    if (!key || !owner || _PyType_Lookup(Py_TYPE(x), key) != owner) return false;
    auto** dict = _PyObject_GetDictPtr(x);
    return !dict || !*dict || !PyDict_GetItem(*dict, key);
}

bool axis_gather_candidate_matches(PyObject* x_obj, PyObject* index_obj) {
    if (!is_plain_frontend_var(x_obj) || !is_plain_frontend_var(index_obj)
            || !GET_INITED_FLAG(VarHolder, 1, x_obj)
            || !GET_INITED_FLAG(VarHolder, 1, index_obj)) return true;
    auto* x = GET_RAW_PTR(VarHolder, x_obj)->var;
    auto* idx = GET_RAW_PTR(VarHolder, index_obj)->var;
    if (!x || !idx) return true;
    const auto xd = x->dtype();
    const auto id = idx->dtype();
    const int nd = x->shape.size();
    const int64 last = idx->shape.size() ? idx->shape[idx->shape.size() - 1] : 0;
    return nd >= 2 && idx->num >= (1 << 14) && last >= 32 && last <= 2048
        && (xd == ns_float32 || xd == ns_float16 || xd == ns_bfloat16)
        && (id == ns_int32 || id == ns_int64);
}

PyObject* scatter_add_bindings = nullptr;
PyObject* scatter_add_types = nullptr;
PyObject* scatter_add_setitem_owner = nullptr;
PyObject* rocm_join_state = nullptr;
string rocm_join_header;
int64 rocm_join_mean_min = 0;
std::map<std::tuple<int, int, int>, const string*> rocm_join_sources;
std::map<std::tuple<int, int, int, uint32>, std::shared_ptr<CodeEntrySlot>> rocm_join_entries;
std::map<PyTypeObject*, unsigned int> rocm_join_type_versions;

auto make_rocm_join_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, const string*, CodeScalars&&, DataMap&&, string&&,
    std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
    std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");
auto make_rocm_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");

bool join_tensor_type_unchanged(PyObject* value, PyObject* types) {
    auto** dict = _PyObject_GetDictPtr(value);
    if (dict && *dict && PyDict_GET_SIZE(*dict))
        return bound_tensor_type_unchanged(value, types);
    auto* type = Py_TYPE(value);
    auto found = rocm_join_type_versions.find(type);
    if (found != rocm_join_type_versions.end()
            && PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
            && found->second == type->tp_version_tag) return true;
    if (!bound_tensor_type_unchanged(value, types)) return false;
    if (PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG))
        rocm_join_type_versions[type] = type->tp_version_tag;
    return true;
}

bool rocm_join_owners_match() {
    if (!rocm_join_state || !tracing_fn) return false;
    PyObject* checks = PyTuple_GET_ITEM(rocm_join_state, 0);
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
        PyObject* check = PyTuple_GET_ITEM(checks, i);
        PyObject* actual = PyDict_GetItem(PyTuple_GET_ITEM(check, 0), PyTuple_GET_ITEM(check, 1));
        PyObject* expected = PyTuple_GET_ITEM(check, 2);
        if (actual != expected && !(actual == nullptr && expected == Py_None)) return false;
    }
    auto* tracing = PyDict_GetItemString(PyTuple_GET_ITEM(rocm_join_state, 5), "_tracing");
    return tracing && (tracing == Py_None || tracing == tracing_fn);
}

bool private_basic_setitem(Op* op, Var* base) {
    if (!op || !op->is_op(op_ids::setitem()) || op->_inputs.size() != 2
            || op->input(0) != base || op->input(1) == base
            || !op->saved_storage_versions.empty()) return false;
    auto* set = static_cast<SetitemOp*>(op);
    if (set->op != ns_void) return false;
    for (int i = 0; i < set->vs.n; ++i) {
        const auto& s = set->vs.slices[i];
        if (!(s.is_int() || s.is_slice() || s.is_ellipsis())) return false;
    }
    return true;
}

} // namespace

bool ordinary_gather(PyObject* x, PyObject* index) {
    if (!gather_owners || !runtime_use_cuda() || !is_plain_frontend_var(x)
            || Py_TYPE(x)->tp_getattro != PyObject_GenericGetAttr) return false;
    if (!bindings_match(gather_owners)) return false;
    registry.refresh();
    if (registry.gather == IndexRegistry::Gather::Blocked
            || (registry.gather == IndexRegistry::Gather::Axis && axis_gather_candidate_matches(x, index)))
        return false;
    static auto* key = PyUnicode_InternFromString("getitem");
    return method_matches(x, key, getitem_owner);
}

bool ordinary_scatter(PyObject* x) {
    if (!runtime_use_cuda() || !is_plain_frontend_var(x)
            || Py_TYPE(x)->tp_getattro != PyObject_GenericGetAttr
            || !bindings_match(scatter_owners)) return false;
    registry.refresh();
    static auto* key = PyUnicode_InternFromString("setitem");
    return registry.scatter && method_matches(x, key, setitem_owner);
}

void gather_registry_bind_impl(PyObject* bindings, PyObject* owner) {
    Py_INCREF(bindings);
    Py_INCREF(owner);
    Py_XDECREF(gather_owners);
    Py_XDECREF(getitem_owner);
    gather_owners = bindings;
    getitem_owner = owner;
    auto* modules = PyImport_GetModuleDict();
    auto* advanced = PyDict_GetItemString(modules, "jittor.ops.advanced_indexing");
    auto* indexing = PyDict_GetItemString(modules, "jittor.ops.indexing");
    auto* scatter = advanced ? PyDict_GetItemString(PyModule_GetDict(advanced), "_rocm_scatter_bindings") : nullptr;
    auto* setitem = indexing ? PyDict_GetItemString(PyModule_GetDict(indexing), "var_setitem") : nullptr;
    Py_XINCREF(scatter);
    Py_XINCREF(setitem);
    Py_XDECREF(scatter_owners);
    Py_XDECREF(setitem_owner);
    scatter_owners = scatter;
    setitem_owner = setitem;
    registry.epoch = 0;
}

PyObject* try_gather_dispatch_impl(PyObject* self, PyObject* dim,
                                   PyObject* index, PyObject* frontend) {
    int64 axis;
    if (exact_int(dim, axis) && ordinary_gather(self, index)) {
        PyObjHolder active(current_tensor_frontend_type());
        const auto* type = reinterpret_cast<PyObject*>(Py_TYPE(self));
        auto* native = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
        if (frontend == Py_None ? (active.obj == type || (type == native && active.obj == native))
                                : (type == frontend && (active.obj == native || active.obj == frontend))) {
            auto* result = eager_gather_impl(self, axis, index);
            if (!result || result != Py_None) return result;
            Py_DECREF(result);
        }
    }
    return nullptr;
}

void join_bind_impl(PyObject* state) {
    if (state == Py_None) state = nullptr;
    string header;
    int64 limit = 0;
    if (state) {
        if (!PyTuple_CheckExact(state) || PyTuple_GET_SIZE(state) != 6
                || !PyTuple_CheckExact(PyTuple_GET_ITEM(state, 0))
                || !PyTuple_CheckExact(PyTuple_GET_ITEM(state, 1))
                || !PyCallable_Check(PyTuple_GET_ITEM(state, 2))
                || !PyUnicode_CheckExact(PyTuple_GET_ITEM(state, 3))
                || !PyLong_CheckExact(PyTuple_GET_ITEM(state, 4))
                || !PyDict_CheckExact(PyTuple_GET_ITEM(state, 5)))
            throw std::invalid_argument("invalid ROCm join bindings");
        auto* checks = PyTuple_GET_ITEM(state, 0);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
            auto* row = PyTuple_GET_ITEM(checks, i);
            if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3
                    || !PyDict_CheckExact(PyTuple_GET_ITEM(row, 0)))
                throw std::invalid_argument("invalid ROCm join owner");
        }
        auto* types = PyTuple_GET_ITEM(state, 1);
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
            auto* row = PyTuple_GET_ITEM(types, i);
            if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 2
                    || !PyType_Check(PyTuple_GET_ITEM(row, 0))
                    || !PyTuple_CheckExact(PyTuple_GET_ITEM(row, 1)))
                throw std::invalid_argument("invalid ROCm join tensor type");
            auto* slots = PyTuple_GET_ITEM(row, 1);
            for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(slots); ++j) {
                auto* slot = PyTuple_GET_ITEM(slots, j);
                if (!PyTuple_CheckExact(slot) || PyTuple_GET_SIZE(slot) != 2
                        || !PyUnicode_CheckExact(PyTuple_GET_ITEM(slot, 0)))
                    throw std::invalid_argument("invalid ROCm join tensor slot");
            }
        }
        Py_ssize_t length = 0;
        auto* ptr = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(state, 3), &length);
        limit = PyLong_AsLongLong(PyTuple_GET_ITEM(state, 4));
        if (!ptr || PyErr_Occurred() || limit <= 0)
            throw std::invalid_argument("invalid ROCm join source");
        header.assign(ptr, length);
    }
    Py_XINCREF(state);
    Py_XDECREF(rocm_join_state);
    rocm_join_state = state;
    rocm_join_header = move(header);
    rocm_join_mean_min = limit;
    rocm_join_sources.clear();
    rocm_join_entries.clear();
    rocm_join_type_versions.clear();
}

PyObject* try_join_impl(PyObject** items, Py_ssize_t count, vector<Var*>& vars,
                        int64 dim, NanoString dtype, bool& direct) {
    if (!runtime_flag_no_grad() || (amp_reg & ~amp_keep_reduce) || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Rocm || !rocm_join_state
            || count > 32 || kernel_op_registered("tensor.setitem")) return nullptr;
    if (!(dtype == ns_bool || dtype == ns_int8 || dtype == ns_int16 || dtype == ns_int32
            || dtype == ns_int64 || dtype == ns_float16 || dtype == ns_bfloat16
            || dtype == ns_float32 || dtype == ns_float64)) return nullptr;
    if (dtype == ns_float32) {
        int64 num = 0;
        bool dense = true, has_view = false;
        for (Py_ssize_t i = 0; i < count; ++i) {
            auto* v = vars[i];
            if (v->num <= 0 || v->num > INT_MAX - num) return nullptr;
            dense = dense && v->is_contiguous();
            has_view = has_view || GET_RAW_PTR(VarHolder, items[i])->has_view_provenance();
            num += v->num;
        }
        if (dense && num >= rocm_join_mean_min && !has_view) return nullptr;
    }
    if (!rocm_join_owners_match()) return nullptr;
    PyObjHolder frontend;
    frontend.obj = current_tensor_frontend_type();
    if (frontend.obj != reinterpret_cast<PyObject*>(Py_TYPE(items[0]))) return nullptr;
    PyObjHolder capture;
    capture.obj = PyObject_CallObject(tracing_fn, nullptr);
    if (!capture.obj) return nullptr;
    int active = PyObject_IsTrue(capture.obj);
    if (active != 0) return nullptr;
    int rank = vars[0]->shape.size();
    NanoVector shape = vars[0]->shape;
    int64 num = 0, extent = 0;
    bool dense = true, has_view = false;
    int device = current_device();
    PyObject* join_types = PyTuple_GET_ITEM(rocm_join_state, 1);
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!join_tensor_type_unchanged(items[i], join_types)) return nullptr;
        auto* holder = GET_RAW_PTR(VarHolder, items[i]);
        auto* v = vars[i] = holder->grad_input();
        has_view = has_view || holder->has_view_provenance();
        if (!v->placement.explicit_backend || v->placement.device.backend != BackendId::Rocm
                || v->device_id != device || v->num <= 0 || v->dtype() != dtype
                || (int)v->shape.size() != rank || v->num > INT_MAX - num) return nullptr;
        for (int d = 0; d < rank; ++d)
            if (v->shape[d] <= 0 || (d != dim && v->shape[d] != shape[d])) return nullptr;
        PyObjHolder hint;
        hint.obj = PyObject_GetAttrString(items[i], "_jittor_torch_force_cpu");
        if (hint.obj) {
            int truth = PyObject_IsTrue(hint.obj);
            if (truth != 0) return nullptr;
        } else if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
        } else return nullptr;
        dense = dense && v->is_contiguous();
        num += v->num;
        extent += v->shape[dim];
    }
    auto placement = frontend_placement_request();
    if (placement.explicit_backend && (placement.device.backend != BackendId::Rocm
            || placement.device.index != device)) return nullptr;
    if (!dense) {
        bool channels_last = rank == 4 && dim == 1 && num >= (1 << 18)
            && (dtype == ns_float16 || dtype == ns_bfloat16) && shape[0] <= 65535;
        int64 tiles = 0;
        if (channels_last) for (auto* v : vars) {
            int64 stride = 1;
            if (v->storage_offset_bytes) { channels_last = false; break; }
            for (int axis : {1, 3, 2, 0}) {
                if (v->shape[axis] > 1 && v->storage_stride(axis) != stride) {
                    channels_last = false; break;
                }
                stride *= v->shape[axis];
            }
            tiles += (v->shape[1] + 31) / 32;
            if (!channels_last || tiles > 65535) { channels_last = false; break; }
        }
        direct = !channels_last;
        return nullptr;
    }
    if (dtype == ns_float32 && num >= rocm_join_mean_min && !has_view) return nullptr;
    NanoVector output_shape;
    for (int d = 0; d < rank; ++d) output_shape.push_back(d == dim ? extent : shape[d]);
    const auto key = std::make_tuple(int(count), rank, int(dim));
    auto source = rocm_join_sources.find(key);
    if (source == rocm_join_sources.end()) {
        PyObjHolder text;
        text.obj = PyObject_CallFunction(PyTuple_GET_ITEM(rocm_join_state, 2), "iii", int(count), rank, int(dim));
        if (!text.obj) return nullptr;
        Py_ssize_t length = 0;
        const char* ptr = PyUnicode_AsUTF8AndSize(text.obj, &length);
        if (!ptr) return nullptr;
        if (rocm_join_sources.size() >= 128) rocm_join_sources.clear();
        const auto& token = code_source_token(rocm_join_header, string(ptr, length));
        source = rocm_join_sources.emplace(key, &token).first;
    }
    const auto abi = std::make_tuple(int(count), rank, int(dim), uint32(dtype));
    auto entry = rocm_join_entries.find(abi);
    if (entry == rocm_join_entries.end()) {
        if (rocm_join_entries.size() >= 128) rocm_join_entries.clear();
        entry = rocm_join_entries.emplace(abi, std::make_shared<CodeEntrySlot>()).first;
    }
    auto out = make_rocm_join_code(output_shape, dtype, vector<Var*>(vars),
        nullptr, source->second, {}, {}, "rocm", entry->second, {}, "", {}, "", nullptr, nullptr);
    out->set_stop_grad();
    return make_py_var_typed(Py_TYPE(items[0]), move(out), true);
}

void scatter_add_bind_impl(PyObject* bindings, PyObject* types, PyObject* setitem_owner_fn) {
    if (!PyTuple_CheckExact(bindings) || !PyTuple_CheckExact(types) || !PyCallable_Check(setitem_owner_fn))
        throw std::invalid_argument("invalid scatter dispatcher bindings");
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(bindings); ++i) {
        auto* row = PyTuple_GET_ITEM(bindings, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3
                || !PyDict_CheckExact(PyTuple_GET_ITEM(row, 0))
                || !PyUnicode_CheckExact(PyTuple_GET_ITEM(row, 1)))
            throw std::invalid_argument("invalid scatter dispatcher binding");
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* row = PyTuple_GET_ITEM(types, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 2
                || !PyType_Check(PyTuple_GET_ITEM(row, 0))
                || !PyTuple_CheckExact(PyTuple_GET_ITEM(row, 1)))
            throw std::invalid_argument("invalid scatter tensor type");
        auto* attrs = PyTuple_GET_ITEM(row, 1);
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(attrs); ++j) {
            auto* attr = PyTuple_GET_ITEM(attrs, j);
            if (!PyTuple_CheckExact(attr) || PyTuple_GET_SIZE(attr) != 2
                    || !PyUnicode_CheckExact(PyTuple_GET_ITEM(attr, 0)))
                throw std::invalid_argument("invalid scatter tensor attribute");
        }
    }
    Py_INCREF(bindings);
    Py_INCREF(types);
    Py_INCREF(setitem_owner_fn);
    Py_XDECREF(scatter_add_bindings);
    Py_XDECREF(scatter_add_types);
    Py_XDECREF(scatter_add_setitem_owner);
    scatter_add_bindings = bindings;
    scatter_add_types = types;
    scatter_add_setitem_owner = setitem_owner_fn;
}

PyObject* scatter_add_update_impl(PyObject* self, PyObject* dim, PyObject* index, PyObject* src) {
    if (!scatter_add_bindings || !scatter_add_types || !scatter_add_setitem_owner
            || !PyLong_CheckExact(dim) || !PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)
            || Py_TYPE(self) != Py_TYPE(index) || Py_TYPE(self) != Py_TYPE(src)
            || !GET_INITED_FLAG(VarHolder, 1, self) || !GET_INITED_FLAG(VarHolder, 1, index)
            || !GET_INITED_FLAG(VarHolder, 1, src)) return not_implemented();
    auto* data = GET_RAW_PTR(VarHolder, self);
    auto* ids = GET_RAW_PTR(VarHolder, index);
    auto* values = GET_RAW_PTR(VarHolder, src);
    Var* x = data->var;
    Var* i = ids->var;
    Var* y = values->var;
    if (!x->shape.size() || x->num <= 0 || i->num <= 0 || y->num != i->num
            || y->shape != i->shape || i->shape.size() != x->shape.size()
            || x->dtype() != y->dtype()
            || (i->dtype() != ns_int32 && i->dtype() != ns_int64)) return not_implemented();
    int overflow = 0;
    int64 axis = PyLong_AsLongLongAndOverflow(dim, &overflow);
    if (PyErr_Occurred()) return nullptr;
    int rank = x->shape.size();
    if (overflow || axis < -rank || axis >= rank) return not_implemented();
    if (axis < 0) axis += rank;
    for (int d = 0; d < rank; ++d)
        if (d != axis && i->shape[d] > x->shape[d]) return not_implemented();
    const auto& place = x->placement;
    if (!place.explicit_backend || place.device.backend != BackendId::Rocm
            || place.device.index != current_device()) return not_implemented();
    for (auto* v : {i, y}) {
        const auto& p = v->placement;
        if (!p.explicit_backend || p.device.backend != place.device.backend
                || p.device.index != place.device.index) return not_implemented();
    }
    PyObjHolder frontend;
    frontend.obj = current_tensor_frontend_type();
    PyObject* native = reinterpret_cast<PyObject*>(&PyjtVarHolder.ht_type);
    if (frontend.obj != native && frontend.obj != reinterpret_cast<PyObject*>(Py_TYPE(self)))
        return not_implemented();
    for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(scatter_add_bindings); ++j) {
        auto* row = PyTuple_GET_ITEM(scatter_add_bindings, j);
        if (PyDict_GetItem(PyTuple_GET_ITEM(row, 0), PyTuple_GET_ITEM(row, 1))
                != PyTuple_GET_ITEM(row, 2)) return not_implemented();
    }
    if (kernel_op_registered("tensor.scatter")) return not_implemented();
    for (auto* t : {self, index, src}) {
        if (!bound_tensor_type_unchanged(t, scatter_add_types)) return not_implemented();
        if (Py_TYPE(t) != &PyjtVarHolder.ht_type && rank == 1) {
            int scalar = logical_scalar_marker(t);
            if (scalar < 0) return nullptr;
            if (scalar) return not_implemented();
        }
    }
    PyObjHolder method;
    method.obj = PyObject_GetAttrString(self, "setitem");
    if (!method.obj) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return nullptr;
        PyErr_Clear();
        return not_implemented();
    }
    if (!PyMethod_Check(method.obj) || PyMethod_GET_FUNCTION(method.obj) != scatter_add_setitem_owner
            || PyMethod_GET_SELF(method.obj) != self) return not_implemented();
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    VarSlices slices(rank);
    i = ids->grad_input();
    for (int d = 0; d < rank; ++d) {
        if (d == axis) slices.slices[d].set_var(i);
        else slices.slices[d].set_str("i" + S(d));
    }
    return to_py_object<VarHolder*>(new VarHolder(
        make_rocm_setitem(data->grad_input(), move(slices), values->grad_input(), ns_add)));
}

bool try_defer_basic_setitem_impl(PyObject* self, PyObject* value) {
    if (!runtime_flag_no_grad() || graph_capture_active() || !runtime_use_cuda()
            || !is_var(self) || !is_var(value)) return false;
    PyTensorFrontendScope frontend(self, nullptr, 0, false);
    auto* target = GET_RAW_PTR(VarHolder, self);
    auto* replacement = GET_RAW_PTR(VarHolder, value);
    Var* a = target->var;
    Var* b = replacement->var;
    const auto dtype = a->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16) return false;
    if (a == b || target->view || target->views || replacement->view || replacement->views
            || a->holder != target || target->var_holder_prev != target || target->var_holder_next != target
            || b->holder != replacement || replacement->var_holder_prev != replacement
            || replacement->var_holder_next != replacement
            || a->liveness.forward.count() != 1 || b->liveness.forward.count() != 1
            || a->shape != b->shape || dtype != b->dtype() || a->num <= 0
            || !a->is_contiguous() || !b->is_contiguous()
            || !a->placement.explicit_backend || a->placement.device.backend != BackendId::Rocm
            || a->placement != b->placement || a->device_id != b->device_id
            || a->device_id != current_device() || !a->is_stop_grad() || !b->is_stop_grad()
            || b->mem_ptr || b->is_finished() || b->storage_offset_bytes || b->share_src || b->share_next
            || b->capture_owners || b->flag(VarFlags::_kept)) return false;
    auto* update = b->input();
    if (!private_basic_setitem(update, a)) return false;

    auto version = a->peek_storage_version();
    auto* alias = a->autograd_alias.get();
    if (version && version->externally_visible.load(std::memory_order_relaxed)) return false;
    if (alias && (alias->source || alias->version.use_count() != 1)) return false;
    int version_owners = 0, alias_owners = 0;
    auto* consumer = update;
    auto* node = a;
    bool reaches_empty = false;
    for (int depth = 0; depth < 16; ++depth) {
        if (!node || node->mem_ptr || node->is_finished() || node->storage_offset_bytes
                || node->share_src || node->share_next || node->capture_owners
                || node->flag(VarFlags::_kept) || !node->is_stop_grad()
                || !node->is_contiguous() || node->placement != a->placement
                || node->shape != a->shape || node->dtype() != dtype
                || (node != a && node->holder)) return false;
        if (version && node->peek_storage_version() == version) ++version_owners;
        if (alias && node->autograd_alias.get() == alias) ++alias_owners;
        int readers = 0;
        for (auto* reader : node->outputs())
            if (reader != consumer || ++readers > 1) return false;
        if (readers != 1) return false;
        auto* producer = node->input();
        if (!producer || !producer->saved_storage_versions.empty()) return false;
        if (producer->is_op(op_ids::empty())) { reaches_empty = true; break; }
        if (!producer->is_op(op_ids::setitem()) || producer->_inputs.size() != 2) return false;
        auto* previous = producer->input(0);
        if (!private_basic_setitem(producer, previous)) return false;
        consumer = producer;
        node = previous;
    }
    if (!reaches_empty || (version && version.use_count() != version_owners + 1)
            || (alias && a->autograd_alias.use_count() != alias_owners)) return false;
    if (!version) version = a->storage_version_token();
    target->assign(replacement);
    target->var->set_storage_version(move(version));
    return true;
}

} // namespace rocm_fast_ops
} // namespace jittor
#endif
