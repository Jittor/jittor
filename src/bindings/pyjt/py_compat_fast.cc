#include "bindings/pyjt/py_compat_fast.h"
#include "bindings/pyjt/py_converter.h"
#include "core/var_holder.h"
#include "core/grad.h"
#include "core/var_slices.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "bindings/pyjt/py_type_lifetime.h"
#include "ops/op_register.h"
#include "ops/broadcast_to_op.h"
#include "core/op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/fuse_transpose_op.h"
#include "ops/composite/fast_cat_n_op.h"
#include "mem/allocator.h"
#include <array>
#include <cmath>
#include <cstring>
#include "runtime/device.h"
#include "runtime/backend.h"
#include "runtime/backend_streams.h"
#include "runtime/dispatch_context.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/float32_precision.h"
#include "runtime/async_exec.h"
#include "runtime/launch_diagnostics.h"
#include "runtime/profiler/step_trace.h"
#include "runtime/profiler/profiler.h"
#include "runtime/runtime.h"
#include "runtime/tensor_placement.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/tier0_ops.h"
#include "codegen/nvrtc_compiler.h"
#include "mem/swap.h"
#include "ops/composite/index_bounds.h"
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <descrobject.h>
#include <unordered_map>
#include <unordered_set>
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace jittor {

DECLARE_FLAG(int, auto_flush_ops);
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
DECLARE_FLAG(string, nvcc_path);
#endif

bool pending_cuda_code_is(VarHolder* value, const string& source, const string& header) {
    auto* var = value->var;
    auto* op = var->input();
    if (var->is_finished() || !op || !op->is_op(get_op_id("code"))) return false;
    const auto* code = static_cast<const CodeOp*>(op);
    return code->cuda_src == source && code->cuda_header == header;
}

static double decode_ieee_fp16(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03ffu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

static inline bool op_has_control_deps(Op* op) {
    if (!op) return false;
    for (auto& e : op->_inputs) {
        if (e.reverse().index < 0) return true;
    }
    return false;
}

PyObject* pending_host_scalar(VarHolder* value) {
    if (!value || !value->var) Py_RETURN_NONE;
    Var* v = value->var;
    static const auto clone_id = get_op_id("clone");
    for (int hop = 0; hop < 4; ++hop) {
        if (v->is_finished()) break;
        Op* op = v->input();
        if (!op || op_has_control_deps(op)) Py_RETURN_NONE;
        if ((op->is_op(clone_id) || op->is_op(op_ids::broadcast_to())
                || (op->is_op(op_ids::unary()) && op->ns == ns_cast))
                && op->_inputs.size() == 1) {
            v = op->input(0);
            continue;
        }
        break;
    }
    if (v->is_finished() || v->num != 1) Py_RETURN_NONE;
    auto version = v->peek_storage_version();
    if (version && (version->value.load(std::memory_order_relaxed)
            || version->externally_visible.load(std::memory_order_relaxed)))
        Py_RETURN_NONE;
    Op* op = v->input();
    if (!op || !op->is_op(op_ids::array()) || op_has_control_deps(op)) Py_RETURN_NONE;
    auto* arr = static_cast<ArrayOp*>(op);
    if (!arr->host_value_known()) Py_RETURN_NONE;
    double out = 0.0;
    const NanoString dt = v->dtype();
    if (dt == ns_float32) {
        out = static_cast<double>(*arr->ptr<float32>());
    } else if (dt == ns_float64) {
        out = static_cast<double>(*arr->ptr<float64>());
    } else if (dt == ns_bfloat16) {
        uint32_t bits = static_cast<uint32_t>(*arr->ptr<uint16_t>()) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        out = static_cast<double>(f);
    } else if (dt == ns_float16) {
        out = decode_ieee_fp16(*arr->ptr<uint16_t>());
    } else if (dt == ns_int32) {
        out = static_cast<double>(*arr->ptr<int32>());
    } else if (dt == ns_int64) {
        out = static_cast<double>(*arr->ptr<int64>());
    } else if (dt == ns_int16) {
        out = static_cast<double>(*arr->ptr<int16>());
    } else if (dt == ns_int8) {
        out = static_cast<double>(*arr->ptr<int8>());
    } else if (dt == ns_uint8) {
        out = static_cast<double>(*arr->ptr<uint8>());
    } else if (dt == ns_bool) {
        out = *arr->ptr<bool>() ? 1.0 : 0.0;
    } else {
        Py_RETURN_NONE;
    }
    if (!std::isfinite(out)) Py_RETURN_NONE;
    return PyFloat_FromDouble(out);
}

#if defined(IS_CUDA) && !defined(IS_COREX)
static bool extract_pending_host_f32(Var* v, float& out_f32) {
    if (!v) return false;
    static const auto clone_id = get_op_id("clone");
    for (int hop = 0; hop < 4; ++hop) {
        if (v->is_finished()) return false;
        Op* op = v->input();
        if (!op || op_has_control_deps(op)) return false;
        if ((op->is_op(clone_id) || op->is_op(op_ids::broadcast_to())
                || (op->is_op(op_ids::unary()) && op->ns == ns_cast))
                && op->_inputs.size() == 1) {
            v = op->input(0);
            continue;
        }
        break;
    }
    if (v->is_finished() || v->num != 1) return false;
    auto version = v->peek_storage_version();
    if (version && (version->value.load(std::memory_order_relaxed)
            || version->externally_visible.load(std::memory_order_relaxed)))
        return false;
    Op* op = v->input();
    if (!op || !op->is_op(op_ids::array()) || op_has_control_deps(op)) return false;
    auto* arr = static_cast<ArrayOp*>(op);
    if (!arr->host_value_known()) return false;
    const NanoString dt = v->dtype();
    float val = 0.0f;
    if (dt == ns_float32) {
        val = *arr->ptr<float32>();
    } else if (dt == ns_float64) {
        val = static_cast<float>(*arr->ptr<float64>());
    } else if (dt == ns_int32) {
        val = static_cast<float>(*arr->ptr<int32>());
    } else if (dt == ns_int64) {
        val = static_cast<float>(*arr->ptr<int64>());
    } else {
        return false;
    }
    if (!std::isfinite(val)) return false;
    out_f32 = val;
    return true;
}
#endif

DECLARE_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);

PyObject* grad_optional_prepare(VarHolder* loss,
    const vector<VarHolder*>& targets, bool retain_graph, bool create_graph) {
    loss->observe_alias_history();
    vector<Var*> inputs;
    inputs.reserve(targets.size());
    for (auto* target : targets) {
        target->observe_alias_history();
        inputs.push_back(target->var);
    }
    // Use the same differentiation and alias observation as grad_optional.
    const int64 before_backward = total_node.load(std::memory_order_relaxed);
    auto grads = grad(loss->var, inputs, retain_graph, false);
    bool prepared = !graph_capture_active();
    for (size_t i = 0; i < grads.size(); ++i)
        if (grads[i] && grads[i]->dtype() != inputs[i]->dtype()) prepared = false;
    vector<Maybe<VarHolder>> holders;
    holders.reserve(grads.size());
    for (auto& value : grads) {
        if (!value) {
            holders.emplace_back(nullptr);
            continue;
        }
        // A newly produced, unaliased gradient with one owner can become
        // the stopped leaf directly. Saved values and gradients returned by
        // a hook can still belong to another tensor and need a detach view.
        bool fresh = !value->is_finished() && value->id > before_backward
            && value->liveness.forward.count() == 1 && !value->autograd_alias
            && !value->share_src && !value->share_next && value->input()
            && !value->input()->is_storage_view();
        if (prepared && !create_graph && !fresh) {
            auto placement = value->placement;
            TensorPlacementScope scope(placement.explicit_backend
                ? placement : current_tensor_placement());
            value = detach(value);
        }
        auto* holder = new VarHolder(move(value));
        // Torch detach stops the output holder, including its alias policy;
        // stopping just the clone operator is insufficient.
        if (prepared && !create_graph) holder->stop_grad();
        holders.emplace_back(holder);
    }
    PyObjHolder result(to_py_object(holders));
    return PyTuple_Pack(2, result.obj, prepared ? Py_True : Py_False);
}

bool try_optimizer_copies(PyObject* targets, PyObject* values) {
    if (!no_grad || graph_capture_active() || !runtime_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda
            || !PyList_CheckExact(targets) || !PyList_CheckExact(values))
        return false;
    auto count = PyList_GET_SIZE(targets);
    if (!count || count != PyList_GET_SIZE(values)) return false;
    // A backend copy can release the GIL. Caller-owned lists may then change;
    // immutable snapshots keep every holder alive throughout the whole batch.
    PyObjHolder target_owners(PyList_AsTuple(targets));
    PyObjHolder value_owners(PyList_AsTuple(values));
    vector<VarHolder*> dst, src;
    dst.reserve(count);
    src.reserve(count);
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* a = PyTuple_GET_ITEM(target_owners.obj, i);
        auto* b = PyTuple_GET_ITEM(value_owners.obj, i);
        if (!PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
                || !PyObject_TypeCheck(b, &PyjtVarHolder.ht_type)) return false;
        auto* d = GET_RAW_PTR(VarHolder, a);
        auto* s = GET_RAW_PTR(VarHolder, b);
        auto* dv = d->var;
        auto* sv = s->var;
        if (d->view || s->view || !dv->is_finished() || !sv->is_finished()
                || dv->flag(VarFlags::_kept) || sv->flag(VarFlags::_kept)
                || !dv->mem_ptr || !sv->mem_ptr || !dv->allocator || !sv->allocator
                || !dv->allocator->is_cuda() || !sv->allocator->is_cuda()
                || dv->device_id != sv->device_id || dv->dtype() != sv->dtype()
                || dv->shape != sv->shape || !dv->is_contiguous() || !sv->is_contiguous())
            return false;
        dst.push_back(d);
        src.push_back(s);
    }
    // Retain logical-alias refresh, saved-reader/version checks, source
    // synchronization and stream ordering in the existing copy primitives.
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!dst[i]->copy_view_into(src[i])) dst[i]->copy_into(src[i], true);
    }
    return true;
}

namespace {
bool canonical_optimizer_holder(PyObject* value, PyObject* types) {
    if (!PyTuple_CheckExact(types)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i)
        if ((PyObject*)Py_TYPE(value) == PyTuple_GET_ITEM(types, i))
            return PyObject_TypeCheck(value, &PyjtVarHolder.ht_type);
    return false;
}

PyObject* no_optimizer_metadata_batch() { Py_RETURN_NONE; }

void append_optimizer_index(PyObject* result, Py_ssize_t index) {
    PyObjHolder item(PyLong_FromSsize_t(index));
    if (!item.obj || PyList_Append(result, item.obj) < 0)
        throw std::runtime_error("could not publish optimizer metadata indices");
}
}

PyObject* try_optimizer_shape_changes(PyObject* params, PyObject* moments,
    PyObject* variances, PyObject* canonical_types) {
    if ((!PyList_CheckExact(params) && !PyTuple_CheckExact(params))
            || !PyList_CheckExact(moments)
            || !PyList_CheckExact(variances)) return no_optimizer_metadata_batch();
    auto parameter = [&](Py_ssize_t i) {
        return PyTuple_CheckExact(params) ? PyTuple_GET_ITEM(params, i)
                                         : PyList_GET_ITEM(params, i);
    };
    auto count = std::min(PyTuple_CheckExact(params) ? PyTuple_GET_SIZE(params)
                                                   : PyList_GET_SIZE(params),
        std::min(PyList_GET_SIZE(moments), PyList_GET_SIZE(variances)));
    // Validate before reading anything. A Python-owned shape must be observed
    // only by the original loop, including when it is in a later slot.
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!canonical_optimizer_holder(parameter(i), canonical_types)
                || !canonical_optimizer_holder(PyList_GET_ITEM(moments, i), canonical_types)
                || !canonical_optimizer_holder(PyList_GET_ITEM(variances, i), canonical_types))
            return no_optimizer_metadata_batch();
    }
    PyObjHolder result(PyList_New(0));
    for (Py_ssize_t i = 0; i < count; ++i) {
        const auto& shape = GET_RAW_PTR(VarHolder, parameter(i))->var->shape;
        if (shape != GET_RAW_PTR(VarHolder, PyList_GET_ITEM(moments, i))->var->shape
                || shape != GET_RAW_PTR(VarHolder, PyList_GET_ITEM(variances, i))->var->shape)
            append_optimizer_index(result.obj, i);
    }
    return result.release();
}


namespace {
bool optimizer_string_keys(PyObject* dict) {
    if (!PyDict_CheckExact(dict)) return false;
    Py_ssize_t position = 0;
    PyObject *key, *value;
    while (PyDict_Next(dict, &position, &key, &value))
        if (!PyUnicode_CheckExact(key)) return false;
    return true;
}

PyObject* optimizer_type_field(PyObject* type, const char* name) {
    PyObjHolder key;
    key.obj = PyUnicode_FromString(name);
    return key.obj ? _PyType_Lookup((PyTypeObject*)type, key.obj) : nullptr;
}

bool optimizer_function_code(PyObject* function, PyObject* code) {
    return code == Py_None || (PyFunction_Check(function)
        && PyFunction_GET_CODE(function) == code);
}

bool optimizer_function_bindings(PyObject* function, PyObject* expected) {
    if (!function || !PyFunction_Check(function) || !PyTuple_CheckExact(expected)) return false;
    auto* globals = PyFunction_GET_GLOBALS(function);
    if (!optimizer_string_keys(globals)) return false;
    PyObjHolder builtins;
#if PY_VERSION_HEX >= 0x030A0000
    builtins.obj = PyObject_GetAttrString(function, "__builtins__");
    if (!builtins.obj) return false;
#else
    // Older interpreters have no function.__builtins__; their normal Python
    // path remains available rather than guessing the function's environment.
    return false;
#endif
    if (!optimizer_string_keys(builtins.obj)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(expected); ++i) {
        auto* pair = PyTuple_GET_ITEM(expected, i);
        if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2) return false;
        auto* key = PyTuple_GET_ITEM(pair, 0);
        if (!PyUnicode_CheckExact(key)) return false;
        auto* value = PyDict_GetItemWithError(globals, key);
        if (!value) value = PyDict_GetItemWithError(builtins.obj, key);
        if (value != PyTuple_GET_ITEM(pair, 1)) return false;
    }
    return true;
}

bool optimizer_adam_protocol(PyObject* protocol, PyObject* types) {
    if (!PyTuple_CheckExact(protocol) || PyTuple_GET_SIZE(protocol) != 11
            || !PyTuple_CheckExact(types) || PyTuple_GET_SIZE(types) != 3)
        return false;
    auto* step_type = PyTuple_GET_ITEM(protocol, 0);
    auto* steps_type = PyTuple_GET_ITEM(protocol, 1);
    if (!PyType_Check(step_type) || !PyType_Check(steps_type)) return false;
    auto* contracts = PyTuple_GET_ITEM(protocol, 2);
    if (!PyTuple_CheckExact(contracts)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(contracts); ++i) {
        auto* contract = PyTuple_GET_ITEM(contracts, i);
        if (!PyTuple_CheckExact(contract) || PyTuple_GET_SIZE(contract) != 4)
            return false;
        auto* owner = PyTuple_GET_ITEM(contract, 0);
        auto* name = PyTuple_GET_ITEM(contract, 1);
        auto* method = PyTuple_GET_ITEM(contract, 2);
        if (!PyType_Check(owner) || !PyUnicode_CheckExact(name)
                || _PyType_Lookup((PyTypeObject*)owner, name) != method
                || !optimizer_function_code(method, PyTuple_GET_ITEM(contract, 3)))
            return false;
    }
    // Only private, detached epoch counters can bypass the Python property.
    // Guard the property and its accessor code, not just the containing class.
    auto* property_contract = PyTuple_GET_ITEM(protocol, 10);
    if (!PyTuple_CheckExact(property_contract) || PyTuple_GET_SIZE(property_contract) != 5)
        return false;
    auto* property = PyTuple_GET_ITEM(property_contract, 0);
    if (optimizer_type_field(step_type, "value") != property
            || Py_TYPE(property) != &PyProperty_Type
            || optimizer_type_field(step_type, "counter")
            || optimizer_type_field(step_type, "_value")
            || optimizer_type_field(step_type, "_capture_epoch")) return false;
    PyObjHolder getter, setter;
    getter.obj = PyObject_GetAttrString(property, "fget");
    setter.obj = PyObject_GetAttrString(property, "fset");
    if (getter.obj != PyTuple_GET_ITEM(property_contract, 1)
            || setter.obj != PyTuple_GET_ITEM(property_contract, 3)
            || !optimizer_function_code(getter.obj, PyTuple_GET_ITEM(property_contract, 2))
            || !optimizer_function_code(setter.obj, PyTuple_GET_ITEM(property_contract, 4)))
        return false;
    auto* globals = PyTuple_GET_ITEM(protocol, 7);
    if (!optimizer_string_keys(globals)
            || PyDict_GetItemString(globals, "_AdamStep") != step_type
            || PyDict_GetItemString(globals, "_AdamSteps") != steps_type
            || PyDict_GetItemString(globals, "jt") != PyTuple_GET_ITEM(protocol, 8))
        return false;
    auto* runtime = PyTuple_GET_ITEM(protocol, 8);
    if (!PyModule_Check(runtime)
            || Py_TYPE(runtime)->tp_getattro != PyModule_Type.tp_getattro
            || PyModule_GetDict(runtime) == nullptr
            || PyDict_GetItemString(PyModule_GetDict(runtime), "Var") != PyTuple_GET_ITEM(types, 0)
            || Py_TYPE(PyTuple_GET_ITEM(types, 0)) != &PyType_Type)
        return false;
    auto* builtins = PyTuple_GET_ITEM(protocol, 9);
    auto* int_method = optimizer_type_field(step_type, "__int__");
    auto* set_method = optimizer_type_field(steps_type, "__setitem__");
    if (!optimizer_function_bindings(int_method, builtins)
            || !optimizer_function_bindings(set_method, builtins)
            || !optimizer_function_bindings(getter.obj, builtins)
            || !optimizer_function_bindings(setter.obj, builtins)
            || !optimizer_function_bindings(
                optimizer_type_field(step_type, "_detach_capture_epoch"), builtins)) return false;
    auto* grad_getter = PyTuple_GET_ITEM(protocol, 6);
    if (!PyTuple_CheckExact(grad_getter) || PyTuple_GET_SIZE(grad_getter) != 2
            || !optimizer_function_code(PyTuple_GET_ITEM(grad_getter, 0),
                                        PyTuple_GET_ITEM(grad_getter, 1))) return false;
    auto* function = PyTuple_GET_ITEM(grad_getter, 0);
    if (!optimizer_function_bindings(function, builtins)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* type = PyTuple_GET_ITEM(types, i);
        if (!PyType_Check(type)
                || Py_TYPE(type)->tp_getattro != PyType_Type.tp_getattro
                || optimizer_type_field(type, "shape") != PyTuple_GET_ITEM(protocol, 3)
                || optimizer_type_field(type, "__getattribute__") != PyTuple_GET_ITEM(protocol, 5))
            return false;
        auto* descriptor = optimizer_type_field(type, "requires_grad");
        if (descriptor == PyTuple_GET_ITEM(protocol, 4)) continue;
        if (!descriptor || Py_TYPE(descriptor) != &PyProperty_Type
                || optimizer_type_field(type, "_frontend_native_requires_grad")
                    != PyTuple_GET_ITEM(protocol, 4)) return false;
        PyObjHolder fget;
        fget.obj = PyObject_GetAttrString(descriptor, "fget");
        if (fget.obj != function) return false;
    }
    return !PyErr_Occurred();
}

PyObject* optimizer_adam_counter(PyObject* value, PyObject* step_type,
                                 bool allow_integer) {
    if (allow_integer && PyLong_CheckExact(value)) return value;
    if ((PyObject*)Py_TYPE(value) != step_type) return nullptr;
    auto** pointer = _PyObject_GetDictPtr(value);
    if (!pointer || !*pointer || !optimizer_string_keys(*pointer)
            || PyDict_GetItemString(*pointer, "set")
            || PyDict_GetItemString(*pointer, "_detach_capture_epoch")
            || PyDict_GetItemString(*pointer, "_capture_epoch") != Py_None) return nullptr;
    auto* counter = PyDict_GetItemString(*pointer, "counter");
    auto* number = PyDict_GetItemString(*pointer, "_value");
    return counter == Py_None && number && PyLong_CheckExact(number) ? number : nullptr;
}
}

PyObject* try_optimizer_adam_entries(PyObject* group, PyObject* gradients,
    PyObject* steps, PyObject* types, PyObject* protocol, bool advance) {
    if (!runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || graph_capture_active() || !optimizer_string_keys(group)
            || !PyList_CheckExact(gradients) || !PyList_Check(steps))
        return no_optimizer_metadata_batch();
    auto* params = PyDict_GetItemString(group, "params");
    auto* moments = PyDict_GetItemString(group, "m");
    auto* variances = PyDict_GetItemString(group, "values");
    if (!params || !moments || !variances
            || (!PyList_CheckExact(params) && !PyTuple_CheckExact(params))
            || !PyList_CheckExact(moments) || !PyList_CheckExact(variances))
        return no_optimizer_metadata_batch();
    auto count = PyTuple_CheckExact(params) ? PyTuple_GET_SIZE(params) : PyList_GET_SIZE(params);
    PyObjHolder result;
    result.obj = PyList_New(count);
    if (!result.obj) return nullptr;
    // Allocate tracked Python containers before validating the live metadata.
    // No GC-triggering allocation then interrupts native holder/counter reads.
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* item = advance ? PyLong_FromSsize_t(i) : PyTuple_New(5);
        if (!item) return nullptr;
        PyList_SET_ITEM(result.obj, i, item);
    }
    if (!optimizer_adam_protocol(protocol, types))
        return PyErr_Occurred() ? nullptr : no_optimizer_metadata_batch();
    if ((PyObject*)Py_TYPE(steps) != PyTuple_GET_ITEM(protocol, 1))
        return no_optimizer_metadata_batch();
    // Allocation above may have run a finalizer. Re-read every group container
    // and validate the entire call before observing a holder or changing steps.
    if (!optimizer_string_keys(group)) return no_optimizer_metadata_batch();
    params = PyDict_GetItemString(group, "params");
    moments = PyDict_GetItemString(group, "m");
    variances = PyDict_GetItemString(group, "values");
    if (!params || !moments || !variances
            || (!PyList_CheckExact(params) && !PyTuple_CheckExact(params))
            || !PyList_CheckExact(moments) || !PyList_CheckExact(variances)
            || (PyTuple_CheckExact(params) ? PyTuple_GET_SIZE(params) : PyList_GET_SIZE(params)) != count
            || PyList_GET_SIZE(gradients) != count || PyList_GET_SIZE(moments) != count
            || PyList_GET_SIZE(variances) != count || PyList_GET_SIZE(steps) < count)
        return no_optimizer_metadata_batch();
    auto parameter = [&](Py_ssize_t i) {
        return PyTuple_CheckExact(params) ? PyTuple_GET_ITEM(params, i) : PyList_GET_ITEM(params, i);
    };
    auto* step_type = PyTuple_GET_ITEM(protocol, 0);
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* gradient = PyList_GET_ITEM(gradients, i);
        if (!canonical_optimizer_holder(parameter(i), types)
                || (gradient != Py_None && !canonical_optimizer_holder(gradient, types))
                || !optimizer_adam_counter(PyList_GET_ITEM(steps, i), step_type, !advance))
            return no_optimizer_metadata_batch();
    }
    Py_ssize_t used = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* p = parameter(i);
        auto* gradient = PyList_GET_ITEM(gradients, i);
        auto* holder = GET_RAW_PTR(VarHolder, p);
        if (!holder->get_requires_grad() || gradient == Py_None
                || holder->var->shape != GET_RAW_PTR(VarHolder, gradient)->var->shape)
            continue;
        auto* counter = PyList_GET_ITEM(steps, i);
        auto* number = optimizer_adam_counter(counter, step_type, !advance);
        if (advance) {
            PyObjHolder one, next;
            one.obj = PyLong_FromLong(1);
            if (!one.obj) return nullptr;
            next.obj = PyNumber_Add(number, one.obj);
            if (!next.obj || PyDict_SetItemString(*_PyObject_GetDictPtr(counter), "_value", next.obj) < 0)
                return nullptr;
            auto* index = PyList_GET_ITEM(result.obj, i);
            Py_INCREF(index);
            auto* previous = PyList_GET_ITEM(result.obj, used);
            PyList_SET_ITEM(result.obj, used, index);
            Py_DECREF(previous);
        } else {
            auto* row = PyList_GET_ITEM(result.obj, used);
            PyObject* values[] = {p, PyList_GET_ITEM(moments, i),
                PyList_GET_ITEM(variances, i), gradient, number};
            for (int j = 0; j < 5; ++j) {
                Py_INCREF(values[j]);
                PyTuple_SET_ITEM(row, j, values[j]);
            }
        }
        ++used;
    }
    if (PyList_SetSlice(result.obj, used, count, nullptr) < 0) return nullptr;
    return result.release();
}


namespace {
bool gradient_property_function(PyObject* function, PyObject* code,
    PyObject* closure, PyObject* protocol) {
    if (!PyFunction_Check(function) || PyFunction_GET_CODE(function) != code
            || !PyTuple_CheckExact(closure)) return false;
    auto* cells = PyFunction_GET_CLOSURE(function);
    if (!cells || PyTuple_GET_SIZE(cells) != PyTuple_GET_SIZE(closure)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(cells); ++i) {
        auto* actual = PyCell_GET(PyTuple_GET_ITEM(cells, i));
        auto* expected = PyTuple_GET_ITEM(closure, i);
        if (actual == expected) continue;
        if (!actual || !PyUnicode_CheckExact(actual) || !PyUnicode_CheckExact(expected)
                || PyUnicode_Compare(actual, expected) != 0) return false;
    }
    auto* globals = PyFunction_GET_GLOBALS(function);
    return optimizer_string_keys(globals)
        && PyDict_GetItemString(globals, "get_tensor_object_state") == PyTuple_GET_ITEM(protocol, 6)
        && optimizer_function_bindings(function, PyTuple_GET_ITEM(protocol, 8));
}

bool gradient_publication_protocol(PyObject* types, PyObject* protocol) {
    if (!PyTuple_CheckExact(protocol) || PyTuple_GET_SIZE(protocol) != 11) return false;
    auto* state_type = PyTuple_GET_ITEM(protocol, 0);
    auto* getter = PyTuple_GET_ITEM(protocol, 6);
    if (!PyType_Check(state_type)
            || ((PyTypeObject*)state_type)->tp_getattro != PyObject_GenericGetAttr
            || ((PyTypeObject*)state_type)->tp_setattro != PyObject_GenericSetAttr
            || optimizer_type_field(state_type, "grad") != PyTuple_GET_ITEM(protocol, 1)
            || Py_TYPE(PyTuple_GET_ITEM(protocol, 1)) != &PyMemberDescr_Type
            || !optimizer_function_code(getter, PyTuple_GET_ITEM(protocol, 7))
            || !optimizer_function_bindings(getter, PyTuple_GET_ITEM(protocol, 8))) return false;
    auto* globals = PyFunction_GET_GLOBALS(getter);
    auto* key = PyDict_GetItemString(globals, "_STATE_KEY");
    if (PyDict_GetItemString(globals, "TensorObjectState") != state_type
            || !key || !PyUnicode_CheckExact(key)
            || PyUnicode_CompareWithASCIIString(key, "_torch_object_state") != 0) return false;
    // Read the same property and underlying holder dict as vars()/object's
    // setter. A subclass, replaced descriptor, closure or helper stays Python.
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* type = PyTuple_GET_ITEM(types, i);
        if (optimizer_type_field(type, "__dict__") != PyTuple_GET_ITEM(protocol, 9)
                || optimizer_type_field(type, "stop_grad") != PyTuple_GET_ITEM(protocol, 10))
            return false;
        // Legacy native Vars have no frontend state property; they cannot
        // participate in this batch, but remain a canonical gradient type.
        auto* descriptor = optimizer_type_field(type, "_torch_grad");
        if (!descriptor) continue;
        if (Py_TYPE(descriptor) != &PyProperty_Type) return false;
        PyObjHolder get(PyObject_GetAttrString(descriptor, "fget"));
        PyObjHolder set(PyObject_GetAttrString(descriptor, "fset"));
        if (!get.obj || !set.obj
                || !gradient_property_function(get.obj, PyTuple_GET_ITEM(protocol, 2),
                    PyTuple_GET_ITEM(protocol, 3), protocol)
                || !gradient_property_function(set.obj, PyTuple_GET_ITEM(protocol, 4),
                    PyTuple_GET_ITEM(protocol, 5), protocol)) return false;
    }
    return !PyErr_Occurred();
}
}

namespace {
bool optimizer_batch_policy(PyObject* protocol, PyObject* writer) {
    if (!PyTuple_CheckExact(protocol) || PyTuple_GET_SIZE(protocol) != 3
            || !PyFunction_Check(PyTuple_GET_ITEM(protocol, 0))) return false;
    auto* function = PyTuple_GET_ITEM(protocol, 0);
    return optimizer_function_code(function, PyTuple_GET_ITEM(protocol, 1))
        && optimizer_function_bindings(function, PyTuple_GET_ITEM(protocol, 2))
        && PyDict_GetItemString(PyFunction_GET_GLOBALS(function), "_optimizer_update") == writer;
}

bool optimizer_plain_type_dicts(PyTypeObject* type,
                               std::unordered_set<PyTypeObject*>& checked) {
    if (!type->tp_mro || !PyTuple_CheckExact(type->tp_mro)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(type->tp_mro); ++i) {
        auto* base = PyTuple_GET_ITEM(type->tp_mro, i);
        if (!PyType_Check(base)) return false;
        auto* cls = (PyTypeObject*)base;
        if (checked.insert(cls).second
                && (!cls->tp_dict || !optimizer_string_keys(cls->tp_dict)))
            return false;
    }
    return true;
}

// Ordinary function lookup cannot run Python. A metaclass or descriptor can;
// leave those to the original getter rather than calling them speculatively.
int optimizer_plain_writer(PyTypeObject* type, PyObject* writer, PyObject* key,
                           std::unordered_set<PyTypeObject*>& checked) {
    auto* meta = Py_TYPE(type);
    if (meta->tp_getattro != PyType_Type.tp_getattro
            || !optimizer_plain_type_dicts(type, checked)
            || !optimizer_plain_type_dicts(meta, checked)
            || _PyType_Lookup(meta, key)) return -1;
    auto* found = _PyType_Lookup(type, key);
    if (found == writer) return 1;
    return !found || PyFunction_Check(found) ? 0 : -1;
}
}

PyObject* try_pack_optimizer_updates(PyObject* active, PyObject* updates,
    PyObject* types, PyObject* writer, PyObject* protocol) {
    auto sequence = [](PyObject* value) {
        return PyList_CheckExact(value) || PyTuple_CheckExact(value);
    };
    if (!sequence(active) || !sequence(updates) || !PyTuple_CheckExact(types)
            || !PyFunction_Check(writer)) Py_RETURN_NONE;
    auto size = [](PyObject* value) {
        return PyTuple_CheckExact(value) ? PyTuple_GET_SIZE(value) : PyList_GET_SIZE(value);
    };
    auto item = [](PyObject* value, Py_ssize_t i) {
        return PyTuple_CheckExact(value) ? PyTuple_GET_ITEM(value, i) : PyList_GET_ITEM(value, i);
    };
    auto count = size(active);
    if (count != size(updates) || count > PY_SSIZE_T_MAX / 3) Py_RETURN_NONE;
    PyObjHolder targets(PyList_New(count * 3)), values(PyList_New(count * 3));
    if (!targets.obj || !values.obj) return nullptr;
    PyObjHolder result(PyTuple_Pack(2, targets.obj, values.obj));
    if (!result.obj) return nullptr;
    PyObjHolder key(PyUnicode_FromString("_optimizer_update"));
    if (!key.obj) return nullptr;
    // Tracked allocations can run a finalizer. Read the original live lists
    // again afterwards; do not use an earlier parameter/update snapshot.
    if (size(active) != count || size(updates) != count
            || !optimizer_batch_policy(protocol, writer)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i) {
        auto* type = PyTuple_GET_ITEM(types, i);
        if (!PyType_Check(type)
                || Py_TYPE(type)->tp_richcompare != PyType_Type.tp_richcompare)
            Py_RETURN_NONE;
    }
    std::unordered_set<PyTypeObject*> checked, writers;
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* row = item(active, i);
        auto* triple = item(updates, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 5
                || !PyTuple_CheckExact(triple) || PyTuple_GET_SIZE(triple) != 3)
            Py_RETURN_NONE;
        for (int j = 0; j < 3; ++j) {
            auto* target = PyTuple_GET_ITEM(row, j);
            auto* value = PyTuple_GET_ITEM(triple, j);
            if (!canonical_optimizer_holder(target, types)
                    || !canonical_optimizer_holder(value, types)) Py_RETURN_NONE;
            auto* type = Py_TYPE(target);
            if (writers.insert(type).second
                    && optimizer_plain_writer(type, writer, key.obj, checked) != 1) {
                if (PyErr_Occurred()) return nullptr;
                Py_RETURN_NONE;
            }
            Py_INCREF(target);
            PyList_SET_ITEM(targets.obj, i * 3 + j, target);
            Py_INCREF(value);
            PyList_SET_ITEM(values.obj, i * 3 + j, value);
        }
    }
    return result.release();
}

PyObject* try_optimizer_writers(PyObject* targets, PyObject* writer, PyObject* protocol) {
    if ((!PyList_CheckExact(targets) && !PyTuple_CheckExact(targets))
            || !PyFunction_Check(writer)) Py_RETURN_NONE;
    PyObjHolder key(PyUnicode_FromString("_optimizer_update"));
    if (!key.obj) return nullptr;
    if (!optimizer_batch_policy(protocol, writer)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    std::unordered_set<PyTypeObject*> checked, writers;
    auto count = PyTuple_CheckExact(targets) ? PyTuple_GET_SIZE(targets) : PyList_GET_SIZE(targets);
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* target = PyTuple_CheckExact(targets)
            ? PyTuple_GET_ITEM(targets, i) : PyList_GET_ITEM(targets, i);
        auto* type = Py_TYPE(target);
        if (!writers.insert(type).second) continue;
        auto matches = optimizer_plain_writer(type, writer, key.obj, checked);
        if (PyErr_Occurred()) return nullptr;
        if (matches < 0) Py_RETURN_NONE;
        if (!matches) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

bool try_publish_fresh_gradients(PyObject* groups, PyObject* gradients,
    PyObject* filled, PyObject* types, PyObject* metadata_protocol,
    PyObject* state_protocol) {
    if (graph_capture_active() || !PyList_CheckExact(groups)
            || !PyDict_CheckExact(gradients) || Py_TYPE(filled) != &PySet_Type
            || PySet_Size(filled) != 0) return false;
    static PyObject* k_grad = PyUnicode_InternFromString("grad");
    static PyObject* k_params = PyUnicode_InternFromString("params");
    static PyObject* k_grads = PyUnicode_InternFromString("grads");
    static PyObject* k_state = PyUnicode_InternFromString("_torch_object_state");
    // Allocate the only tracked container before checking live metadata.
    // The remaining validation and slot writes invoke no Python callbacks or
    // GC-triggering allocations, and never release the GIL.
    PyObjHolder keys(PyList_New(0));
    if (!keys.obj) throw std::runtime_error("could not allocate gradient identities");
    if (!optimizer_adam_protocol(metadata_protocol, types)
            || !gradient_publication_protocol(types, state_protocol)) return false;
    Py_ssize_t position = 0;
    PyObject *key, *value;
    while (PyDict_Next(gradients, &position, &key, &value))
        if (!PyLong_CheckExact(key)) return false;
    struct Row { PyObject *parameter, *gradient, *state, *slots, *key; Py_ssize_t index; };
    vector<Row> rows;
    std::unordered_set<PyObject*> seen;
    for (Py_ssize_t j = 0; j < PyList_GET_SIZE(groups); ++j) {
        auto* group = PyList_GET_ITEM(groups, j);
        if (!optimizer_string_keys(group)) return false;
        auto* params = PyDict_GetItem(group, k_params);
        auto* slots = PyDict_GetItem(group, k_grads);
        if (!params || !PyList_CheckExact(params) || !slots || !PyList_CheckExact(slots)
                || PyList_GET_SIZE(params) != PyList_GET_SIZE(slots)) return false;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(params); ++i) {
            auto* p = PyList_GET_ITEM(params, i);
            if (!canonical_optimizer_holder(p, types) || !seen.insert(p).second
                    || PyList_GET_ITEM(slots, i) != Py_None
                    || !optimizer_type_field((PyObject*)Py_TYPE(p), "_torch_grad")) return false;
            auto* holder = GET_RAW_PTR(VarHolder, p);
            if (holder->view || !holder->get_requires_grad()) return false;
            PyObjHolder identity(PyLong_FromVoidPtr(p));
            if (!identity.obj || PyList_Append(keys.obj, identity.obj) < 0)
                throw std::runtime_error("could not allocate gradient identity");
            auto* g = PyDict_GetItemWithError(gradients, identity.obj);
            if (!g || !canonical_optimizer_holder(g, types)) return false;
            auto* gradient = GET_RAW_PTR(VarHolder, g);
            if (gradient->view || !gradient->var->is_stop_grad()
                    || holder->var->shape != gradient->var->shape
                    || holder->var->dtype() != gradient->var->dtype()) return false;
            auto** attrs = _PyObject_GetDictPtr(p);
            if (!attrs || !*attrs || !optimizer_string_keys(*attrs)) return false;
            auto* state = PyDict_GetItem(*attrs, k_state);
            if (!state || (PyObject*)Py_TYPE(state) != PyTuple_GET_ITEM(state_protocol, 0)) return false;
            PyObjHolder previous(PyObject_GetAttr(state, k_grad));
            if (!previous.obj) {
                if (!PyErr_ExceptionMatches(PyExc_AttributeError))
                    throw std::runtime_error("could not inspect gradient slot");
                PyErr_Clear();
                return false;
            }
            if (previous.obj != Py_None) return false;
            rows.push_back({p, g, state, slots, identity.obj, i});
        }
    }
    for (const auto& row : rows) {
        // stop_grad also resets alias/first-order policy on an already stopped
        // gradient. Keep that operation rather than assuming it is a no-op.
        GET_RAW_PTR(VarHolder, row.gradient)->stop_grad();
        Py_INCREF(row.gradient);
        if (PyList_SetItem(row.slots, row.index, row.gradient) < 0
                || PyObject_SetAttr(row.state, k_grad, row.gradient) < 0
                || PySet_Add(filled, row.key) < 0)
            throw std::runtime_error("could not publish fresh gradient");
    }
    return true;
}


namespace {
// Per frontend type: its dtype table, and the entries already looked up by
// native name. Dropped when the type is collected.
struct DtypeTable {
    PyObject* table = nullptr;
    std::array<PyObject*, ns_max_size> by_dtype{};
};
std::unordered_map<PyTypeObject*, DtypeTable> dtype_tables;

void forget_dtype_table(PyObject* type) {
    auto found = dtype_tables.find((PyTypeObject*)type);
    if (found == dtype_tables.end()) return;
    DtypeTable entry = move(found->second);
    dtype_tables.erase(found);
    for (auto* cached : entry.by_dtype) Py_XDECREF(cached);
    Py_DECREF(entry.table);
}
} // namespace

#if PY_VERSION_HEX >= 0x03090000
static void maybe_install_eager_mean();
#endif

PyObject* frontend_dtype(PyObject* self) {
#if PY_VERSION_HEX >= 0x03090000
    maybe_install_eager_mean();
#endif
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type))
        throw std::runtime_error("_frontend_dtype needs a Var");
    PyTypeObject* type = Py_TYPE(self);
    auto found = dtype_tables.find(type);
    if (found == dtype_tables.end()) {
        DtypeTable entry;
        entry.table = PyObject_GetAttrString((PyObject*)type, "_frontend_dtype_objects");
        if (!entry.table) throw std::runtime_error("frontend type without a dtype table");
        try {
            on_type_collected((PyObject*)type, forget_dtype_table);
        } catch (...) {
            Py_DECREF(entry.table);
            throw;
        }
        found = dtype_tables.emplace(type, move(entry)).first;
    }
    auto& entry = found->second;
    auto dtype = GET_RAW_PTR(VarHolder, self)->var->dtype();
    PyObject*& cached = entry.by_dtype[dtype.index()];
    if (cached) {
        Py_INCREF(cached);
        return cached;
    }
    PyObjHolder key(PyUnicode_FromString(dtype.to_cstring()));
    if (!key.obj) return nullptr;
    PyObject* value = PyObject_GetItem(entry.table, key.obj);
    if (!value) {
        PyErr_Clear();
        value = key.obj;
        Py_INCREF(value);
    }
    // The table is fixed for an installation; the entry keeps a reference.
    Py_INCREF(value);
    cached = value;
    return value;
}

namespace {
PyObject* tracing_fn = nullptr;
PyObject* concat_fallback_fn = nullptr;
PyObject* concat_selector_state = nullptr;
PyObject* getitem_selector_state = nullptr;
auto make_empty = op_constructor<VarPtr, NanoVector, NanoString>("empty");
auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
auto make_cat_cast = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&, string&&,
    vector<string>&&, string&&, string&&, vector<string>&&, string&&, DataMap&&, string&&>("code");
auto make_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");

auto make_strided_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&, bool>("code");
auto make_fast_cat2 = op_constructor<VarPtr, Var*, Var*, int, bool>("fast_cat2");
auto make_fast_cat_n = op_constructor<VarPtr, vector<Var*>&&, int>("fast_cat_n");

#if defined(IS_CUDA) && !defined(IS_COREX)
auto make_native_cuda_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    NativeCudaCode>("code");

inline VarPtr alloc_cuda_var(const NanoVector& shape, NanoString dtype, int dev_id, bool is_scalar);

VarPtr try_eager_cuda_code(const NanoVector& shape, NanoString dtype, Var* const* inputs,
                           size_t count, NativeCudaCode kernel, const char* name) {
    if (!no_grad || keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire))
        return {};
    const auto placement = inputs[0]->placement;
    if (!placement.explicit_backend || placement.device.backend != BackendId::Cuda
            || placement.device.index != current_device()
            || placement.device.index < 0 || placement.device.index >= 64)
        return {};
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend && ambient != placement) return {};
    for (size_t i = 0; i != count; ++i) {
        const auto* input = inputs[i];
        if (!input->is_finished() || input->flag(VarFlags::_kept)
                || input->flag(VarFlags::_execution_failed) || !input->mem_ptr
                || !input->allocator || !input->allocator->is_cuda()
                || input->placement != placement || input->device_id != placement.device.index
                || !input->is_contiguous())
            return {};
    }
    TryExecutorEntryScope entry;
    if (!entry.owns) return {};
    backend_compute_stream_acquire();
    // Normal batches acquire/release this same stream under the same lock.
    // Once the worker is idle (entry.owns && !async_exec_inflight), acquire
    // transfers stream ownership via a non-blocking GPU event wait.
    VarPtr output = alloc_cuda_var(shape, dtype, placement.device.index, shape.size() == 0);
    LaunchRecord launch;
    launch.origin = capture_launch_origin();
    std::strncpy(launch.name, name, sizeof(launch.name) - 1);
    LaunchOperationScope launch_scope(launch);
    record_active_launch(backend_stream(placement.device, BackendStreamKind::Compute));
    const auto traced = step_trace_mode.load(std::memory_order_relaxed) & st_ops;
    const int64 trace = traced ? step_trace_range_begin(name) : -1;
    try {
        kernel.launch(inputs, output, kernel);
    } catch (...) {
        if (traced) step_trace_range_end(trace);
        throw;
    }
    if (traced) step_trace_range_end(trace);
    backend_compute_stream_release(1ull << placement.device.index);
    output->finish_pending_liveness();
    return output;
}

void run_cat_pair(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_cat_pair(inputs[0]->ptr<void>(), inputs[1]->ptr<void>(), out->ptr<void>(),
        out->dsize(), kernel.first, kernel.second, out->num);
}

void run_eager_binary(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_binary_f32(static_cast<FastBinaryOp>(kernel.first), inputs[0]->ptr<float>(),
        inputs[1]->ptr<float>(), out->ptr<float>(), out->num);
}

void run_eager_gelu(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_unary_f32(static_cast<FastUnaryOp>(kernel.first), inputs[0]->ptr<float>(),
        out->ptr<float>(), out->num, 0, 0, 0);
}

void run_eager_layer_norm(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_layer_norm_f32(inputs[0]->ptr<float>(), inputs[1]->ptr<float>(),
        kernel.second ? inputs[2]->ptr<float>() : nullptr, out->ptr<float>(),
        out->num / kernel.first, kernel.first, kernel.scalar);
}

void run_eager_row_product(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    CHECK(cuda_fast_row_product_f32(inputs[0]->ptr<float>(), inputs[1]->ptr<float>(),
        out->ptr<float>(), kernel.first, kernel.second));
}

void run_eager_gemv_16f(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_gemv_16f(
        inputs[0]->mem_ptr, inputs[1]->mem_ptr, out->mem_ptr,
        kernel.first, kernel.second, inputs[1]->shape[1],
        inputs[0]->dtype() == ns_bfloat16 ? 1 : 0, 0, nullptr);
}

void run_eager_gemv_16f_bias(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_gemv_16f_bias(
        inputs[0]->mem_ptr, inputs[1]->mem_ptr, inputs[2]->mem_ptr, out->mem_ptr,
        kernel.first, kernel.second, inputs[1]->shape[1],
        inputs[0]->dtype() == ns_bfloat16 ? 1 : 0, 0, nullptr);
}

// Fast RAII scope for eager CUDA launches, copies, and allocations: avoids
// dropping/reacquiring the Python GIL, suspending the graph lock, and querying
// cudaGetDevice() twice when entry_mutex is uncontended, dev_id == current_device(),
// and the compute stream is already owned by this thread.
struct FastEagerCudaScope {
    TryExecutorEntryScope try_entry;
    std::unique_ptr<ExecutorEntryScope> slow_entry;
    int dev_id;
    int restore_dev = -1;
    bool need_stream;

    explicit FastEagerCudaScope(int d, bool stream = true) : dev_id(d), need_stream(stream) {
        if (!PREDICT_BRANCH_NOT_TAKEN(!(try_entry.owns && d == current_device()
                && (!stream || backend_compute_stream_owned_here())))) {
            return;
        }
        if (try_entry.owns) {
            int cur = current_device();
            if (d != cur) {
                restore_dev = cur;
                set_current_device(d);
            }
            if (stream) backend_compute_stream_acquire();
            return;
        }
        slow_entry.reset(new ExecutorEntryScope());
        if (d != current_device()) set_current_device(d);
        if (stream) backend_compute_stream_acquire();
    }

    ~FastEagerCudaScope() {
        if (need_stream && dev_id >= 0 && dev_id < 64) {
            try {
                backend_compute_stream_release(1ull << dev_id);
            } catch (const std::exception& error) {
                LOGe << "Eager CUDA compute handoff failed:" << error.what();
            }
        }
        if (restore_dev >= 0) {
            try {
                set_current_device(restore_dev);
            } catch (...) {}
        }
    }
    FastEagerCudaScope(const FastEagerCudaScope&) = delete;
    FastEagerCudaScope& operator=(const FastEagerCudaScope&) = delete;
};

#if !defined(_WIN32)
// Self-contained NVRTC-compiled float4-vectorized reduction & fused affine+mean
// kernels (compiled once per process, launched directly on compute stream).
struct FastMeanNvrtc {
    using nvrtcResult = int;
    using nvrtcProgram = void*;
    using CUresult = int;
    using CUmodule = void*;
    using CUfunction = void*;
    using CUstream = void*;
    using CUcontext = void*;
    using CUdevice = int;
    static constexpr nvrtcResult kNvrtcSuccess = 0;
    static constexpr CUresult kCudaSuccess = 0;
    static constexpr int kAttrMajor = 75;
    static constexpr int kAttrMinor = 76;

    struct CtxEntry {
        CUmodule mod = nullptr;
        CUfunction fn_mean_partial = nullptr;
        CUfunction fn_affine_mean_partial = nullptr;
        CUfunction fn_mean_finish = nullptr;
        CUfunction fn_swiglu = nullptr;
        CUfunction fn_gather_rows_2d = nullptr;
        CUfunction fn_gather_pairs_2d = nullptr;
        CUfunction fn_index_add_dim0 = nullptr;
    };

    bool available = false;
    void* builtins_h = nullptr;
    void* nvrtc_h = nullptr;
    void* cuda_h = nullptr;

    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*,
                                      int, const char* const*, const char* const*) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;

    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, void*, void**) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
    CUresult (*cuCtxGetDevice)(CUdevice*) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuMemsetD8Async)(unsigned long long, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(unsigned long long, const void*, size_t, CUstream) = nullptr;

    std::mutex mu;
    std::unordered_map<int, std::string> ptx_by_arch;
    std::unordered_map<void*, CtxEntry> by_ctx;
    void* last_ctx = nullptr;
    CtxEntry last_entry{};

    static FastMeanNvrtc& instance() {
        static FastMeanNvrtc* inst = new FastMeanNvrtc();
        static std::once_flag once;
        std::call_once(once, [&]() { inst->init(); });
        return *inst;
    }

    void init() {
        cuda_h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!cuda_h) cuda_h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!cuda_h) return;
        auto load_cu = [&](auto& fn, const char* sym) -> bool {
            using FnT = typename std::remove_reference<decltype(fn)>::type;
            fn = reinterpret_cast<FnT>(dlsym(cuda_h, sym));
            return fn != nullptr;
        };
        if (!load_cu(cuModuleLoadDataEx, "cuModuleLoadDataEx") ||
            !load_cu(cuModuleGetFunction, "cuModuleGetFunction") ||
            !load_cu(cuLaunchKernel, "cuLaunchKernel") ||
            !load_cu(cuCtxGetCurrent, "cuCtxGetCurrent") ||
            !load_cu(cuCtxGetDevice, "cuCtxGetDevice") ||
            !load_cu(cuDeviceGetAttribute, "cuDeviceGetAttribute")) {
            return;
        }
        load_cu(cuMemsetD8Async, "cuMemsetD8Async");
        if (!load_cu(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2"))
            load_cu(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync");

        std::vector<std::string> dirs;
        auto add_dir = [&](const std::string& d) {
            if (!d.empty() && std::find(dirs.begin(), dirs.end(), d) == dirs.end())
                dirs.push_back(d);
        };
        auto add_root = [&](const std::string& r) {
            if (r.empty()) return;
            add_dir(r + "/lib64");
            add_dir(r + "/lib");
            add_dir(r + "/targets/x86_64-linux/lib");
            add_dir(r + "/targets/aarch64-linux/lib");
        };
        if (!nvcc_path.empty()) {
            auto s1 = nvcc_path.rfind('/');
            if (s1 != std::string::npos) {
                std::string bin_dir = nvcc_path.substr(0, s1);
                auto s2 = bin_dir.rfind('/');
                if (s2 != std::string::npos) {
                    std::string root = bin_dir.substr(0, s2);
                    add_root(root);
                    auto s3 = root.rfind('/');
                    if (s3 != std::string::npos)
                        add_dir(root.substr(0, s3) + "/cuda_nvrtc/lib");
                }
            }
        }
        if (const char* ch = std::getenv("CUDA_HOME")) add_root(ch);
        if (const char* ch = std::getenv("CUDA_PATH")) add_root(ch);
        add_root("/usr/local/cuda");

        for (const auto& d : dirs) {
            if (!builtins_h) {
                DIR* dp = opendir(d.c_str());
                if (dp) {
                    while (struct dirent* ent = readdir(dp)) {
                        std::string n = ent->d_name;
                        if (n.rfind("libnvrtc-builtins.so", 0) == 0 && n.find(".alt.") == std::string::npos) {
                            std::string p = d + "/" + n;
                            void* h = dlopen(p.c_str(), RTLD_LAZY | RTLD_GLOBAL);
                            if (h) { builtins_h = h; break; }
                        }
                    }
                    closedir(dp);
                }
            }
            const char* names[] = {"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2"};
            for (const char* nm : names) {
                std::string p = d + "/" + nm;
                if (access(p.c_str(), R_OK) == 0) {
                    nvrtc_h = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
                    if (nvrtc_h) break;
                }
            }
            if (nvrtc_h) break;
        }
        if (!nvrtc_h) nvrtc_h = dlopen("libnvrtc.so.12", RTLD_LAZY | RTLD_LOCAL);
        if (!nvrtc_h) nvrtc_h = dlopen("libnvrtc.so", RTLD_LAZY | RTLD_LOCAL);
        if (!nvrtc_h) return;

        auto load_nv = [&](auto& fn, const char* sym) -> bool {
            using FnT = typename std::remove_reference<decltype(fn)>::type;
            fn = reinterpret_cast<FnT>(dlsym(nvrtc_h, sym));
            return fn != nullptr;
        };
        if (!load_nv(nvrtcCreateProgram, "nvrtcCreateProgram") ||
            !load_nv(nvrtcDestroyProgram, "nvrtcDestroyProgram") ||
            !load_nv(nvrtcCompileProgram, "nvrtcCompileProgram") ||
            !load_nv(nvrtcGetPTXSize, "nvrtcGetPTXSize") ||
            !load_nv(nvrtcGetPTX, "nvrtcGetPTX")) {
            return;
        }
        available = true;
    }

    static const char* kernel_source() {
        return R"(
extern "C" {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float local) {
    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    local = warp_reduce_sum(local);
    if (lane == 0) s_warp[wid] = local;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        out = warp_reduce_sum(v);
    }
    return out;
}

__global__ void k_mean_partial_f32(const float* __restrict__ x, float* __restrict__ out,
                                   long long n, int single_block) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (n >= 4 && (((unsigned long long)x) & 15ull) == 0ull) {
        long long n4 = n >> 2;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        for (long long i = tid; i < n4; i += stride) {
            float4 v = x4[i];
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
        long long tail_base = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < 4) {
            long long idx = tail_base + threadIdx.x;
            if (idx < n) s0 += x[idx];
        }
    } else {
        for (long long i = tid; i < n; i += stride) {
            s0 += x[i];
        }
    }
    float sum = block_reduce_sum((s0 + s1) + (s2 + s3));
    if (threadIdx.x == 0) {
        out[blockIdx.x] = single_block ? (float)((double)sum / (double)n) : sum;
    }
}

__device__ __forceinline__ float apply_affine_strict(float x, float a, float b, int mode) {
    switch (mode) {
        case 0: return __fadd_rn(__fmul_rn(x, a), b);
        case 1: return __fsub_rn(__fmul_rn(x, a), b);
        case 2: return __fsub_rn(b, __fmul_rn(x, a));
        case 3: return __fmul_rn(x, a);
        case 4: return __fadd_rn(x, b);
        case 5: return __fsub_rn(x, b);
        default: return __fsub_rn(b, x);
    }
}

__global__ void k_affine_mean_partial_f32(const float* __restrict__ src,
                                          float* __restrict__ dst,
                                          float* __restrict__ partial,
                                          long long n, float a, float b,
                                          int mode, int single_block) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (n >= 4 && (((unsigned long long)src) & 15ull) == 0ull
            && (((unsigned long long)dst) & 15ull) == 0ull) {
        long long n4 = n >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
        for (long long i = tid; i < n4; i += stride) {
            float4 v = s4[i];
            float4 r;
            r.x = apply_affine_strict(v.x, a, b, mode);
            r.y = apply_affine_strict(v.y, a, b, mode);
            r.z = apply_affine_strict(v.z, a, b, mode);
            r.w = apply_affine_strict(v.w, a, b, mode);
            d4[i] = r;
            s0 += r.x; s1 += r.y; s2 += r.z; s3 += r.w;
        }
        long long tail_base = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < 4) {
            long long idx = tail_base + threadIdx.x;
            if (idx < n) {
                float rv = apply_affine_strict(src[idx], a, b, mode);
                dst[idx] = rv;
                s0 += rv;
            }
        }
    } else {
        for (long long i = tid; i < n; i += stride) {
            float rv = apply_affine_strict(src[i], a, b, mode);
            dst[i] = rv;
            s0 += rv;
        }
    }
    float sum = block_reduce_sum((s0 + s1) + (s2 + s3));
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = single_block ? (float)((double)sum / (double)n) : sum;
    }
}

__global__ void k_mean_finish_f32(const float* __restrict__ partial,
                                  float* __restrict__ out,
                                  int blocks, long long n) {
    double acc = 0.0;
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
        acc += (double)partial[i];
    }
    __shared__ double s_val[256];
    s_val[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_val[threadIdx.x] += s_val[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[0] = (float)(s_val[0] / (double)n);
    }
}

__global__ void k_swiglu_f32(const float* __restrict__ gate,
                             const float* __restrict__ up,
                             float* __restrict__ out,
                             long long n) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (n >= 4 && ((((unsigned long long)gate | (unsigned long long)up | (unsigned long long)out) & 15ull) == 0ull)) {
        long long n4 = n >> 2;
        const float4* __restrict__ g4 = reinterpret_cast<const float4*>(gate);
        const float4* __restrict__ u4 = reinterpret_cast<const float4*>(up);
        float4* __restrict__ o4 = reinterpret_cast<float4*>(out);
        for (long long i = tid; i < n4; i += stride) {
            float4 g = g4[i];
            float4 u = u4[i];
            float4 r;
            r.x = (g.x / (1.0f + expf(-g.x))) * u.x;
            r.y = (g.y / (1.0f + expf(-g.y))) * u.y;
            r.z = (g.z / (1.0f + expf(-g.z))) * u.z;
            r.w = (g.w / (1.0f + expf(-g.w))) * u.w;
            o4[i] = r;
        }
        long long tail = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < 4) {
            long long i = tail + threadIdx.x;
            if (i < n) {
                float gx = gate[i];
                out[i] = (gx / (1.0f + expf(-gx))) * up[i];
            }
        }
    } else {
        for (long long i = tid; i < n; i += stride) {
            float gx = gate[i];
            out[i] = (gx / (1.0f + expf(-gx))) * up[i];
        }
    }
}

struct JtIndexFault {
    long long index;
    long long size;
    int dim;
    int claimed;
};

__device__ int printf(const char*, ...);

__device__ __forceinline__ long long jt_bounded_index(
        long long v, long long size, int dim, JtIndexFault* fault) {
    long long w = v < 0 ? v + size : v;
    if (w < 0 || w >= size) {
        if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
            fault->index = v;
            fault->size = size;
            __threadfence_system();
            fault->dim = dim;
            __threadfence_system();
        } else {
            printf("[jittor] index %lld is out of bounds for dimension %d "
                   "with size %lld\n", v, dim, size);
        }
        __trap();
        return 0;
    }
    return w;
}

__global__ void k_gather_rows_2d_f32(const float* __restrict__ x,
                                     const void* __restrict__ idx_raw,
                                     float* __restrict__ out,
                                     long long N, long long E, long long C,
                                     long long bpr, int idx_i32,
                                     JtIndexFault* fault) {
    long long total_blocks = E * bpr;
    bool vec16 = ((C * 4LL) & 15LL) == 0LL;
    long long n_vec = C >> 2;
    for (long long blk = (long long)blockIdx.x; blk < total_blocks; blk += (long long)gridDim.x) {
        long long row = blk / bpr;
        long long tile = blk - row * bpr;
        long long src_idx = idx_i32
            ? (long long)(reinterpret_cast<const int*>(idx_raw)[row])
            : reinterpret_cast<const long long*>(idx_raw)[row];
        src_idx = jt_bounded_index(src_idx, N, 0, fault);
        float* __restrict__ dst_row = out + row * C;
        const float* __restrict__ src_row = x + src_idx * C;
        long long start = tile * blockDim.x + threadIdx.x;
        long long step = bpr * blockDim.x;
        if (vec16 && ((((unsigned long long)dst_row | (unsigned long long)src_row) & 15ull) == 0ull)) {
            uint4* __restrict__ dv = reinterpret_cast<uint4*>(dst_row);
            const uint4* __restrict__ sv = reinterpret_cast<const uint4*>(src_row);
            for (long long i = start; i < n_vec; i += step) dv[i] = sv[i];
        } else {
            for (long long c = start; c < C; c += step) dst_row[c] = src_row[c];
        }
    }
}

__global__ void k_gather_pairs_2d_f32(const float* __restrict__ x,
                                      const void* __restrict__ idx0_raw,
                                      const void* __restrict__ idx1_raw,
                                      float* __restrict__ out,
                                      long long N, long long K, long long E,
                                      int idx0_i32, int idx1_i32,
                                      JtIndexFault* fault) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < E; e += stride) {
        long long r = idx0_i32
            ? (long long)(reinterpret_cast<const int*>(idx0_raw)[e])
            : reinterpret_cast<const long long*>(idx0_raw)[e];
        long long c = idx1_i32
            ? (long long)(reinterpret_cast<const int*>(idx1_raw)[e])
            : reinterpret_cast<const long long*>(idx1_raw)[e];
        r = jt_bounded_index(r, N, 0, fault);
        c = jt_bounded_index(c, K, 1, fault);
        out[e] = x[r * K + c];
    }
}

__global__ void k_index_add_dim0_f32(float* __restrict__ out,
                                     const void* __restrict__ idx_raw,
                                     const float* __restrict__ val,
                                     const float* __restrict__ scale,
                                     long long E, long long N, long long C,
                                     long long bpr, float alpha,
                                     int has_scale, int has_alpha, int idx_i32,
                                     JtIndexFault* fault) {
    long long total_blocks = E * bpr;
    for (long long blk = (long long)blockIdx.x; blk < total_blocks; blk += (long long)gridDim.x) {
        long long row = blk / bpr;
        long long tile = blk - row * bpr;
        long long dst = idx_i32
            ? (long long)(reinterpret_cast<const int*>(idx_raw)[row])
            : reinterpret_cast<const long long*>(idx_raw)[row];
        dst = jt_bounded_index(dst, N, 0, fault);
        float sf = has_scale ? scale[row] : 1.0f;
        float* __restrict__ dst_row = out + dst * C;
        const float* __restrict__ val_row = val + row * C;
        long long start = tile * blockDim.x + threadIdx.x;
        long long step = bpr * blockDim.x;
        if (!has_scale && !has_alpha) {
            for (long long c = start; c < C; c += step) atomicAdd(dst_row + c, val_row[c]);
        } else if (has_scale && !has_alpha) {
            for (long long c = start; c < C; c += step) atomicAdd(dst_row + c, val_row[c] * sf);
        } else if (!has_scale && has_alpha) {
            for (long long c = start; c < C; c += step) atomicAdd(dst_row + c, val_row[c] * alpha);
        } else {
            for (long long c = start; c < C; c += step) atomicAdd(dst_row + c, (val_row[c] * sf) * alpha);
        }
    }
}

} // extern "C"
)";
    }

    bool compile_ptx(int arch, std::string& ptx_out) {
        int candidates[3] = {arch, 80, 70};
        for (int c = 0; c < 3; ++c) {
            int a = candidates[c];
            if (a <= 0) continue;
            if (c > 0 && a >= arch) continue;
            nvrtcProgram prog = nullptr;
            if (nvrtcCreateProgram(&prog, kernel_source(), "fast_mean.cu", 0, nullptr, nullptr) != kNvrtcSuccess)
                return false;
            std::string arch_opt = "--gpu-architecture=compute_" + std::to_string(a);
            const char* opts[] = {arch_opt.c_str(), "--fmad=false"};
            nvrtcResult rc = nvrtcCompileProgram(prog, 2, opts);
            if (rc == kNvrtcSuccess) {
                size_t ptx_sz = 0;
                if (nvrtcGetPTXSize(prog, &ptx_sz) == kNvrtcSuccess && ptx_sz > 0) {
                    ptx_out.resize(ptx_sz);
                    if (nvrtcGetPTX(prog, &ptx_out[0]) == kNvrtcSuccess) {
                        nvrtcDestroyProgram(&prog);
                        return true;
                    }
                }
            }
            nvrtcDestroyProgram(&prog);
        }
        return false;
    }

    bool get_entry(CtxEntry& out) {
        if (!available) return false;
        CUcontext ctx = nullptr;
        if (cuCtxGetCurrent(&ctx) != kCudaSuccess || !ctx) return false;
        if (!PREDICT_BRANCH_NOT_TAKEN(!(ctx == last_ctx && last_entry.fn_mean_partial))) {
            out = last_entry;
            return true;
        }
        std::lock_guard<std::mutex> g(mu);
        auto it = by_ctx.find(ctx);
        if (it != by_ctx.end()) {
            last_ctx = ctx;
            last_entry = it->second;
            out = it->second;
            return true;
        }
        CUdevice cdev = 0;
        if (cuCtxGetDevice(&cdev) != kCudaSuccess) return false;
        int major = 7, minor = 0;
        cuDeviceGetAttribute(&major, kAttrMajor, cdev);
        cuDeviceGetAttribute(&minor, kAttrMinor, cdev);
        int arch = major * 10 + minor;
        auto pit = ptx_by_arch.find(arch);
        if (pit == ptx_by_arch.end()) {
            std::string ptx;
            if (!compile_ptx(arch, ptx)) return false;
            pit = ptx_by_arch.emplace(arch, std::move(ptx)).first;
        }
        CtxEntry entry{};
        if (cuModuleLoadDataEx(&entry.mod, pit->second.c_str(), 0, nullptr, nullptr) != kCudaSuccess)
            return false;
        if (cuModuleGetFunction(&entry.fn_mean_partial, entry.mod, "k_mean_partial_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_affine_mean_partial, entry.mod, "k_affine_mean_partial_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_mean_finish, entry.mod, "k_mean_finish_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_swiglu, entry.mod, "k_swiglu_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_gather_rows_2d, entry.mod, "k_gather_rows_2d_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_gather_pairs_2d, entry.mod, "k_gather_pairs_2d_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_index_add_dim0, entry.mod, "k_index_add_dim0_f32") != kCudaSuccess) {
            return false;
        }
        by_ctx.emplace(ctx, entry);
        last_ctx = ctx;
        last_entry = entry;
        out = entry;
        return true;
    }

    bool launch_mean(const float* x, float* out_mean, int64_t n, int dev_id) {
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        int64_t work = n >= 4 ? (n >> 2) : n;
        int blocks = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(1, (work + 255) / 256)));
        long long n_ll = static_cast<long long>(n);
        if (blocks == 1) {
            int single = 1;
            const void* x_p = x;
            void* o_p = out_mean;
            void* args[] = {&x_p, &o_p, &n_ll, &single};
            return cuLaunchKernel(e.fn_mean_partial, 1, 1, 1, 256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
        }
        Allocator* alloc = get_allocator(dev, false);
        Allocation partial(alloc, static_cast<size_t>(blocks) * sizeof(float));
        int single = 0;
        const void* x_p = x;
        void* p_p = partial.ptr;
        void* o_p = out_mean;
        void* args1[] = {&x_p, &p_p, &n_ll, &single};
        if (cuLaunchKernel(e.fn_mean_partial, static_cast<unsigned int>(blocks), 1, 1,
                           256, 1, 1, 0, stream, args1, nullptr) != kCudaSuccess)
            return false;
        void* args2[] = {&p_p, &o_p, &blocks, &n_ll};
        return cuLaunchKernel(e.fn_mean_finish, 1, 1, 1, 256, 1, 1, 0, stream, args2, nullptr) == kCudaSuccess;
    }

    bool launch_affine_mean(const float* src, float* dst, float* out_mean,
                            int64_t n, float a, float b, int mode, int dev_id) {
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        int64_t work = n >= 4 ? (n >> 2) : n;
        int blocks = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(1, (work + 255) / 256)));
        long long n_ll = static_cast<long long>(n);
        const void* s_p = src;
        void* d_p = dst;
        if (blocks == 1) {
            int single = 1;
            void* o_p = out_mean;
            void* args[] = {&s_p, &d_p, &o_p, &n_ll, &a, &b, &mode, &single};
            return cuLaunchKernel(e.fn_affine_mean_partial, 1, 1, 1, 256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
        }
        Allocator* alloc = get_allocator(dev, false);
        Allocation partial(alloc, static_cast<size_t>(blocks) * sizeof(float));
        int single = 0;
        void* p_p = partial.ptr;
        void* o_p = out_mean;
        void* args1[] = {&s_p, &d_p, &p_p, &n_ll, &a, &b, &mode, &single};
        if (cuLaunchKernel(e.fn_affine_mean_partial, static_cast<unsigned int>(blocks), 1, 1,
                           256, 1, 1, 0, stream, args1, nullptr) != kCudaSuccess)
            return false;
        void* args2[] = {&p_p, &o_p, &blocks, &n_ll};
        return cuLaunchKernel(e.fn_mean_finish, 1, 1, 1, 256, 1, 1, 0, stream, args2, nullptr) == kCudaSuccess;
    }

    bool memset_zero_async(void* ptr, size_t nbytes, int dev_id) {
        if (!available || !cuMemsetD8Async) return false;
        if (nbytes == 0) return true;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        unsigned long long dptr = reinterpret_cast<unsigned long long>(ptr);
        return cuMemsetD8Async(dptr, 0, nbytes, stream) == kCudaSuccess;
    }

    bool memcpy_htod_async(void* dst, const void* src, size_t nbytes, int dev_id) {
        if (!available || !cuMemcpyHtoDAsync) return false;
        if (nbytes == 0) return true;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        unsigned long long dptr = reinterpret_cast<unsigned long long>(dst);
        return cuMemcpyHtoDAsync(dptr, src, nbytes, stream) == kCudaSuccess;
    }

    bool launch_swiglu_f32(const float* gate, const float* up, float* out, int64_t n, int dev_id) {
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        int64_t work = n >= 4 ? (n >> 2) : n;
        int blocks = static_cast<int>(std::min<int64_t>(65535, std::max<int64_t>(1, (work + 255) / 256)));
        long long n_ll = static_cast<long long>(n);
        const void* g_p = gate;
        const void* u_p = up;
        void* o_p = out;
        void* args[] = {&g_p, &u_p, &o_p, &n_ll};
        return cuLaunchKernel(e.fn_swiglu, static_cast<unsigned int>(blocks), 1, 1,
                              256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
    }

    bool launch_gather_rows_2d_f32(const float* x, const void* idx, float* out,
                                   int64_t N, int64_t E, int64_t C, int idx_i32, int dev_id) {
        static_assert(offsetof(IndexFault, index) == 0 && offsetof(IndexFault, size) == 8
                      && offsetof(IndexFault, dim) == 16 && offsetof(IndexFault, claimed) == 20
                      && sizeof(IndexFault) == 24, "JtIndexFault ABI mismatch");
        if (E <= 0 || C <= 0 || N <= 0) return true;
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        bool vec16 = ((C * 4LL) & 15LL) == 0LL;
        int64_t work_per_row = vec16 ? (C >> 2) : C;
        long long bpr = static_cast<long long>(std::max<int64_t>(1, std::min<int64_t>((work_per_row + 255) / 256, 16)));
        int blocks = static_cast<int>(std::min<int64_t>(E * bpr, 65535));
        long long N_ll = static_cast<long long>(N);
        long long E_ll = static_cast<long long>(E);
        long long C_ll = static_cast<long long>(C);
        const void* x_p = x;
        const void* i_p = idx;
        void* o_p = out;
        void* fault_p = device_index_fault();
        void* args[] = {&x_p, &i_p, &o_p, &N_ll, &E_ll, &C_ll, &bpr, &idx_i32, &fault_p};
        return cuLaunchKernel(e.fn_gather_rows_2d, static_cast<unsigned int>(blocks), 1, 1,
                              256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
    }

    bool launch_gather_pairs_2d_f32(const float* x, const void* idx0, const void* idx1,
                                    float* out, int64_t N, int64_t K, int64_t E,
                                    int idx0_i32, int idx1_i32, int dev_id) {
        if (E <= 0 || N <= 0 || K <= 0) return true;
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        int blocks = static_cast<int>(std::min<int64_t>((E + 255) / 256, 65535));
        long long N_ll = static_cast<long long>(N);
        long long K_ll = static_cast<long long>(K);
        long long E_ll = static_cast<long long>(E);
        const void* x_p = x;
        const void* i0_p = idx0;
        const void* i1_p = idx1;
        void* o_p = out;
        void* fault_p = device_index_fault();
        void* args[] = {&x_p, &i0_p, &i1_p, &o_p, &N_ll, &K_ll, &E_ll, &idx0_i32, &idx1_i32, &fault_p};
        return cuLaunchKernel(e.fn_gather_pairs_2d, static_cast<unsigned int>(blocks), 1, 1,
                              256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
    }

    bool launch_index_add_dim0_f32(float* out, const void* idx, const float* val,
                                   const float* scale, int64_t E, int64_t N, int64_t C,
                                   float alpha, int has_scale, int has_alpha,
                                   int idx_i32, int dev_id) {
        if (E <= 0 || N <= 0 || C <= 0) return true;
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        long long bpr = static_cast<long long>(std::max<int64_t>(1, std::min<int64_t>((C + 255) / 256, 32)));
        int blocks = static_cast<int>(std::min<int64_t>(E * bpr, 65535));
        long long E_ll = static_cast<long long>(E);
        long long N_ll = static_cast<long long>(N);
        long long C_ll = static_cast<long long>(C);
        void* o_p = out;
        const void* i_p = idx;
        const void* v_p = val;
        const void* s_p = scale;
        void* fault_p = device_index_fault();
        void* args[] = {&o_p, &i_p, &v_p, &s_p, &E_ll, &N_ll, &C_ll, &bpr, &alpha, &has_scale, &has_alpha, &idx_i32, &fault_p};
        return cuLaunchKernel(e.fn_index_add_dim0, static_cast<unsigned int>(blocks), 1, 1,
                              256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
    }
};

struct FastCublasEager {
    using cublasHandle_t = void*;
    using cublasStatus_t = int;
    static constexpr cublasStatus_t kSuccess = 0;

    bool available = false;
    void* cublas_h = nullptr;
    cublasStatus_t (*cublasCreate_v2)(cublasHandle_t*) = nullptr;
    cublasStatus_t (*cublasSetStream_v2)(cublasHandle_t, void*) = nullptr;
    cublasStatus_t (*cublasSetMathMode)(cublasHandle_t, int) = nullptr;
    cublasStatus_t (*cublasSgemm_v2)(cublasHandle_t, int, int, int, int, int,
                                     const float*, const float*, int,
                                     const float*, int,
                                     const float*, float*, int) = nullptr;

    std::mutex mu;
    std::unordered_map<void*, cublasHandle_t> by_ctx;
    void* last_ctx = nullptr;
    cublasHandle_t last_handle = nullptr;

    static FastCublasEager& instance() {
        static FastCublasEager* inst = new FastCublasEager();
        static std::once_flag once;
        std::call_once(once, [&]() { inst->init(); });
        return *inst;
    }

    void init() {
        if (!FastMeanNvrtc::instance().cuCtxGetCurrent) return;
        std::vector<std::string> dirs;
        auto add_dir = [&](const std::string& d) {
            if (!d.empty() && std::find(dirs.begin(), dirs.end(), d) == dirs.end())
                dirs.push_back(d);
        };
        auto add_root = [&](const std::string& r) {
            if (r.empty()) return;
            add_dir(r + "/lib64");
            add_dir(r + "/lib");
            add_dir(r + "/targets/x86_64-linux/lib");
            add_dir(r + "/targets/aarch64-linux/lib");
        };
        if (!nvcc_path.empty()) {
            auto s1 = nvcc_path.rfind('/');
            if (s1 != std::string::npos) {
                std::string bin_dir = nvcc_path.substr(0, s1);
                auto s2 = bin_dir.rfind('/');
                if (s2 != std::string::npos) {
                    std::string root = bin_dir.substr(0, s2);
                    add_root(root);
                    auto s3 = root.rfind('/');
                    if (s3 != std::string::npos)
                        add_dir(root.substr(0, s3) + "/cublas/lib");
                }
            }
        }
        if (const char* ch = std::getenv("CUDA_HOME")) add_root(ch);
        if (const char* ch = std::getenv("CUDA_PATH")) add_root(ch);
        if (const char* ldp = std::getenv("LD_LIBRARY_PATH")) {
            std::string s(ldp);
            size_t pos = 0;
            while (pos < s.size()) {
                size_t next = s.find(':', pos);
                if (next == std::string::npos) next = s.size();
                if (next > pos) add_dir(s.substr(pos, next - pos));
                pos = next + 1;
            }
        }
        if (PyGILState_Check()) {
            PyObject* nc = PyImport_ImportModule("nvidia.cublas");
            if (nc) {
                PyObject* paths = PyObject_GetAttrString(nc, "__path__");
                if (paths) {
                    PyObject* it = PyObject_GetIter(paths);
                    if (it) {
                        while (PyObject* item = PyIter_Next(it)) {
                            if (PyUnicode_Check(item)) {
                                const char* p = PyUnicode_AsUTF8(item);
                                if (p && *p) {
                                    add_dir(std::string(p) + "/lib");
                                    add_dir(std::string(p) + "/lib64");
                                }
                            }
                            Py_DECREF(item);
                        }
                        Py_DECREF(it);
                    }
                    Py_DECREF(paths);
                }
                Py_DECREF(nc);
            }
            PyErr_Clear();
        }
        add_root("/usr/local/cuda");

        void* cublaslt_h = nullptr;
        const char* lt_names[] = {"libcublasLt.so.12", "libcublasLt.so.13", "libcublasLt.so", "libcublasLt.so.11"};
        const char* names[] = {"libcublas.so.12", "libcublas.so.13", "libcublas.so", "libcublas.so.11"};
        for (const auto& d : dirs) {
            if (!cublaslt_h) {
                for (const char* lnm : lt_names) {
                    std::string lp = d + "/" + lnm;
                    if (access(lp.c_str(), R_OK) == 0) {
                        cublaslt_h = dlopen(lp.c_str(), RTLD_LAZY | RTLD_GLOBAL);
                        if (cublaslt_h) break;
                    }
                }
            }
            for (const char* nm : names) {
                std::string p = d + "/" + nm;
                if (access(p.c_str(), R_OK) == 0) {
                    cublas_h = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
                    if (cublas_h) break;
                }
            }
            if (cublas_h) break;
        }
        (void)cublaslt_h;
        if (!cublas_h) cublas_h = dlopen("libcublas.so.12", RTLD_LAZY | RTLD_LOCAL);
        if (!cublas_h) cublas_h = dlopen("libcublas.so", RTLD_LAZY | RTLD_LOCAL);
        void* sym_src = cublas_h ? cublas_h : RTLD_DEFAULT;

        auto load_cb = [&](auto& fn, const char* sym) -> bool {
            using FnT = typename std::remove_reference<decltype(fn)>::type;
            fn = reinterpret_cast<FnT>(dlsym(sym_src, sym));
            return fn != nullptr;
        };
        if (!load_cb(cublasCreate_v2, "cublasCreate_v2") ||
            !load_cb(cublasSetStream_v2, "cublasSetStream_v2") ||
            !load_cb(cublasSetMathMode, "cublasSetMathMode") ||
            !load_cb(cublasSgemm_v2, "cublasSgemm_v2")) {
            return;
        }
        available = true;
    }

    cublasHandle_t get_handle() {
        if (!available) return nullptr;
        void* ctx = nullptr;
        if (FastMeanNvrtc::instance().cuCtxGetCurrent(&ctx) != 0 || !ctx) return nullptr;
        if (!PREDICT_BRANCH_NOT_TAKEN(!(ctx == last_ctx && last_handle))) {
            return last_handle;
        }
        std::lock_guard<std::mutex> g(mu);
        auto it = by_ctx.find(ctx);
        if (it != by_ctx.end()) {
            last_ctx = ctx;
            last_handle = it->second;
            return it->second;
        }
        cublasHandle_t h = nullptr;
        if (cublasCreate_v2(&h) != kSuccess || !h) return nullptr;
        cublasSetMathMode(h, 0); // CUBLAS_DEFAULT_MATH (strict FP32, no TF32)
        by_ctx.emplace(ctx, h);
        last_ctx = ctx;
        last_handle = h;
        return h;
    }

    bool launch_sgemm_nt(const float* x, const float* w, float* y,
                         int M, int N, int K, int dev_id) {
        cublasHandle_t h = get_handle();
        if (!h) return false;
        Device dev{BackendId::Cuda, dev_id};
        void* stream = backend_stream(dev, BackendStreamKind::Compute).handle;
        if (cublasSetStream_v2(h, stream) != kSuccess) return false;
        const float one = 1.0f;
        const float zero = 0.0f;
        // Row-major Y[M,N] = X[M,K] @ W[N,K]^T  <=>  Col-major Y^T[N,M] = W[N,K] @ X^T[K,M]
        return cublasSgemm_v2(h, 1 /*OP_T*/, 0 /*OP_N*/, N, M, K,
                              &one, w, K, x, K, &zero, y, N) == kSuccess;
    }
};

static Var* unwrap_ready_cuda_view(Var* v) {
    if (!v) return nullptr;
    static const auto clone_id = get_op_id("clone");
    static const auto reshape_id = get_op_id("reshape");
    Var* cur = v;
    for (int hop = 0; hop < 4 && cur; ++hop) {
        if (cur->is_finished()) {
            return (cur->mem_ptr && cur->allocator && cur->allocator->is_cuda()
                    && cur->is_contiguous()) ? cur : nullptr;
        }
        if (!cur->is_contiguous()) return nullptr;
        Op* op = cur->input();
        if (!op || op->_inputs.size() != 1 || op_has_control_deps(op)) return nullptr;
        if (!op->is_op(reshape_id) && !op->is_op(clone_id)) return nullptr;
        Var* src = op->input(0);
        if (!src || !src->is_contiguous() || src->dtype() != cur->dtype()
                || src->num != cur->num || src->placement != cur->placement)
            return nullptr;
        cur = src;
    }
    return nullptr;
}

void run_eager_sgemm_nt(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    CHECK(FastCublasEager::instance().launch_sgemm_nt(
        inputs[0]->ptr<float>(), inputs[1]->ptr<float>(), out->ptr<float>(),
        static_cast<int>(kernel.first), static_cast<int>(kernel.second),
        static_cast<int>(inputs[1]->shape[1]), out->device_id));
}

void run_eager_swiglu_f32(Var* const* inputs, Var* out, const NativeCudaCode&) {
    CHECK(FastMeanNvrtc::instance().launch_swiglu_f32(
        inputs[0]->ptr<float>(), inputs[1]->ptr<float>(), out->ptr<float>(),
        out->num, out->device_id));
}

void run_eager_gather_rows_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const int64 C = kernel.first;
    const int64 N = kernel.second >> 1;
    const int idx_i32 = static_cast<int>(kernel.second & 1);
    CHECK(FastMeanNvrtc::instance().launch_gather_rows_2d_f32(
        inputs[0]->ptr<float>(), inputs[1]->mem_ptr, out->ptr<float>(),
        N, inputs[1]->shape[0], C, idx_i32, out->device_id));
}

void run_eager_gather_pairs_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const int64 N = kernel.first >> 1;
    const int i0_i32 = static_cast<int>(kernel.first & 1);
    const int64 K = kernel.second >> 1;
    const int i1_i32 = static_cast<int>(kernel.second & 1);
    CHECK(FastMeanNvrtc::instance().launch_gather_pairs_2d_f32(
        inputs[0]->ptr<float>(), inputs[1]->mem_ptr, inputs[2]->mem_ptr, out->ptr<float>(),
        N, K, inputs[1]->shape[0], i0_i32, i1_i32, out->device_id));
}
#endif
#endif

struct ConcatAmpScope {
    int saved = amp_reg;
    ConcatAmpScope() { amp_reg |= amp_keep_reduce; }
    ~ConcatAmpScope() { amp_reg = saved; }
};

bool concat_selector_unchanged() {
    if (!concat_fallback_fn || !concat_selector_state) return false;
    PyObject* owner = PyTuple_GET_ITEM(concat_selector_state, 0);
    PyObject* dispatch = PyTuple_GET_ITEM(concat_selector_state, 2);
    return PyDict_GetItemString(owner, "select_kernel") == PyTuple_GET_ITEM(concat_selector_state, 1)
        && PyDict_GetItemString(dispatch, "dispatch_context") == PyTuple_GET_ITEM(concat_selector_state, 3)
        && PyDict_GetItemString(dispatch, "_NATIVE_SELECT") == PyTuple_GET_ITEM(concat_selector_state, 4);
}

bool basic_item(PyObject* item) {
    return PyLong_CheckExact(item) || PySlice_Check(item) || item == Py_None
        || item == Py_Ellipsis;
}

bool getitem_selector_unchanged() {
    if (!getitem_selector_state) return false;
    static PyObject* k_try_dispatch = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_select_kernel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_dispatch_context = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_native_select = PyUnicode_InternFromString("_NATIVE_SELECT");
    PyObject* owner = PyTuple_GET_ITEM(getitem_selector_state, 0);
    PyObject* dispatch = PyTuple_GET_ITEM(getitem_selector_state, 2);
    return PyDict_GetItem(owner, k_try_dispatch) == PyTuple_GET_ITEM(getitem_selector_state, 1)
        && PyDict_GetItem(dispatch, k_select_kernel) == PyTuple_GET_ITEM(getitem_selector_state, 3)
        && PyDict_GetItem(dispatch, k_dispatch_context) == PyTuple_GET_ITEM(getitem_selector_state, 4)
        && PyDict_GetItem(dispatch, k_native_select) == PyTuple_GET_ITEM(getitem_selector_state, 5);
}

// 1 for the new provider path's static subset, 0 for the Python path, -1 for
// a Python error. Exact ints exclude bool and arbitrary __index__ callbacks.
int positive_basic_item(PyObject* item) {
    if (PyLong_CheckExact(item) || item == Py_None || item == Py_Ellipsis) return 1;
    if (!PySlice_Check(item)) return 0;
    auto* slice = reinterpret_cast<PySliceObject*>(item);
    for (PyObject* bound : {slice->start, slice->stop, slice->step})
        if (bound != Py_None && !PyLong_CheckExact(bound)) return 0;
    if (slice->step == Py_None) return 1;
    int overflow = 0;
    long long step = PyLong_AsLongLongAndOverflow(slice->step, &overflow);
    if (PyErr_Occurred()) return -1;
    return overflow > 0 || (overflow == 0 && step > 0);
}

PyObject* not_implemented() {
    Py_INCREF(Py_NotImplemented);
    return Py_NotImplemented;
}

bool cached_retain_owner(PyTypeObject* type) {
    static PyTypeObject* last_type = nullptr;
    static bool last_retain = false;
    if (type == last_type) return last_retain;
    bool retain = false;
    if (type != &PyjtVarHolder.ht_type) {
        static PyObject* ownership = PyUnicode_InternFromString("_frontend_view_base_ownership");
        PyObjHolder requested(PyObject_GetAttr(reinterpret_cast<PyObject*>(type), ownership));
        if (!requested.obj) {
            PyErr_Clear();
        } else if (PyBool_Check(requested.obj)) {
            retain = requested.obj == Py_True;
        }
    }
    last_type = type;
    last_retain = retain;
    return retain;
}

PyObject* make_py_var_typed(PyTypeObject* vh_type, VarPtr&& vp, bool schedule_pending) {
    PyObjHolder obj(vh_type->tp_alloc(vh_type, 0));
    if (!obj.obj) return nullptr;
    auto* ptr = GET_RAW_PTR(VarHolder, obj.obj);
    new (ptr) VarHolder(std::move(vp));
    GET_INITED_FLAG(VarHolder, 1, obj.obj) = 1;
    ptr->bind_python_owner(obj.obj, cached_retain_owner(vh_type));
    if (schedule_pending) schedule_pending_from_python(ptr);
    return obj.release();
}

#if PY_VERSION_HEX >= 0x03090000
PyObject* eager_tensor_type = nullptr;
#endif
} // namespace

static bool cuda_fast_copy_impl(PyObject* dst_obj, PyObject* src_obj);

void compat_fast_bind(PyObject* tracing, PyObject* concat_fallback, PyObject* selector_state,
                      PyObject* getitem_state) {
    if (concat_fallback == Py_None) concat_fallback = nullptr;
    if (selector_state == Py_None) selector_state = nullptr;
    if (getitem_state == Py_None) getitem_state = nullptr;
    if (concat_fallback && !PyCallable_Check(concat_fallback))
        throw std::invalid_argument("concat continuation must be callable");
    if (selector_state && (!PyTuple_CheckExact(selector_state)
            || PyTuple_GET_SIZE(selector_state) != 5
            || !PyDict_Check(PyTuple_GET_ITEM(selector_state, 0))
            || !PyDict_Check(PyTuple_GET_ITEM(selector_state, 2))))
        throw std::invalid_argument("invalid concat selector state");
    if (getitem_state && (!PyTuple_CheckExact(getitem_state)
            || PyTuple_GET_SIZE(getitem_state) != 6
            || !PyDict_Check(PyTuple_GET_ITEM(getitem_state, 0))
            || !PyDict_Check(PyTuple_GET_ITEM(getitem_state, 2))))
        throw std::invalid_argument("invalid getitem selector state");
    Py_XINCREF(tracing);
    Py_XINCREF(concat_fallback);
    Py_XINCREF(selector_state);
    Py_XINCREF(getitem_state);
    Py_XDECREF(tracing_fn);
    Py_XDECREF(concat_fallback_fn);
    Py_XDECREF(concat_selector_state);
    Py_XDECREF(getitem_selector_state);
    tracing_fn = tracing;
    concat_fallback_fn = concat_fallback;
    concat_selector_state = selector_state;
    getitem_selector_state = getitem_state;
}

PyObject* fast_cat(PyObject* tensors, int64 dim) {
    if (!tracing_fn || !(PyList_CheckExact(tensors) || PyTuple_CheckExact(tensors)))
        return not_implemented();
    PyObjHolder seq(PySequence_Fast(tensors, "tensors"));
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    if (n < 2 || n > 64) return not_implemented();
    vector<Var*> vars(n);
    for (Py_ssize_t i = 0; i < n; i++) {
        if (!PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type)) return not_implemented();
        vars[i] = GET_RAW_PTR(VarHolder, items[i])->var;
    }
    Var* first = vars[0];
    if (first->placement.explicit_backend) {
        const auto ambient = frontend_placement_request();
        if (ambient.explicit_backend
                && (ambient.device.backend != first->placement.device.backend
                    || ambient.device.index != std::max(first->device_id, 0)))
            return not_implemented();
    }
    int ndim = first->shape.size();
    if (ndim == 0) return not_implemented();
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim) return not_implemented();
    NanoString dtype = first->dtype();
    if (dtype.is_unsigned()) return not_implemented();
#if defined(IS_CUDA) && !defined(IS_COREX)
    // Defer 4-D dim=1 inference concat on CUDA when any input is a channels-last
    // (NHWC) view to `jittor.concat` -> `try_concat_nhwc_channels_cuda` so it
    // stays in NHWC instead of transposing every NHWC input to NCHW.
    if (ndim == 4 && dim == 1 && no_grad && runtime_use_cuda()
            && accelerator_backend_id() == BackendId::Cuda
            && (dtype == ns_float16 || dtype == ns_bfloat16 || dtype == ns_float32)) {
        for (auto* v : vars) {
            if (!v->is_contiguous()
                    && v->storage_offset_bytes == 0
                    && v->storage_strides.size() == 4
                    && v->storage_strides[1] == 1) {
                return not_implemented();
            }
        }
    }
#endif
    NanoVector shape = first->shape;
    int64 total = 0;
    for (auto* v : vars) {
        if (v->dtype() != dtype || (int)v->shape.size() != ndim || v->num <= 0)
            return not_implemented();
        for (int d = 0; d < ndim; d++)
            if (d != dim && v->shape[d] != shape[d]) return not_implemented();
        total += v->shape[dim];
    }
    // A tensor moved to another device keeps no placement to follow; there
    // `jittor.concat` switches devices for the allocation.
    int device = first->device_id;
    if (device >= 0 && device != current_device()) return not_implemented();
    // Preserve ambient-placement conflict guard previously checked in Python.
    if (first->placement.explicit_backend) {
        auto ambient = current_tensor_placement();
        if (ambient.explicit_backend) {
            int first_dev = first->device_id >= 0 ? first->device_id : 0;
            if (ambient.device.backend != first->placement.device.backend
                    || ambient.device.index != first_dev)
                return not_implemented();
        }
    }
    const bool registered = kernel_op_registered("tensor.concat");
    if ((registered || concat_selector_state) && !concat_selector_unchanged())
        return not_implemented();
    ConcatAmpScope amp_scope;
    // Even uniform inputs may need promotion under AMP. The Python path owns
    // those casts, including the cast back to torch.cat's common input dtype.
    if (binary_dtype_infer(ns_add, dtype, dtype) != dtype) return not_implemented();
    PyTensorFrontendScope scope(nullptr, items, n, false);
    if (registered) {
        // torch.cat normalizes to a list before selection; concat then passes
        // a tuple of the promoted inputs to its provider. Keep that observable
        // distinction for custom supports predicates and implementations.
        PyObjHolder normalized(PySequence_List(tensors));
        PyObjHolder axis(PyLong_FromLongLong(dim));
        PyObjHolder select_args(PyTuple_Pack(2, normalized.obj, axis.obj));
        PyObjHolder name(PyUnicode_FromString("tensor.concat"));
        // A provider can rebind the fast paths while it runs. Keep this call's
        // continuation alive independently of the binding's next value.
        Py_INCREF(concat_fallback_fn);
        PyObjHolder continuation(concat_fallback_fn);
        PyObject* selected = kernel_select(name.obj, select_args.obj, nullptr);
        if (!selected) return nullptr;
        PyObjHolder kernel(selected);
        if (kernel.obj != Py_None) {
            PyObjHolder provider_inputs(PySequence_Tuple(normalized.obj));
            PyObjHolder provider_args(PyTuple_Pack(2, provider_inputs.obj, axis.obj));
            PyObject* result = PyObject_CallObject(kernel.obj, provider_args.obj);
            if (!result) return nullptr;
            PyObjHolder output(result);
            if (result != Py_None) {
                if (!PyObject_TypeCheck(result, &PyjtVarHolder.ht_type)) {
                    PyErr_SetString(PyExc_TypeError, "concat provider must return a Var or None");
                    return nullptr;
                }
                Var* value = GET_RAW_PTR(VarHolder, result)->var;
                if (value->dtype() != dtype)
                    return to_py_object<VarHolder*>(new VarHolder(make_cat_cast(value, dtype)));
                return output.release();
            }
        }
        PyObjHolder dtype_name(PyUnicode_FromString(dtype.to_cstring()));
        PyObjHolder fallback_args(PyTuple_Pack(3, normalized.obj, axis.obj, dtype_name.obj));
        return PyObject_CallObject(continuation.obj, fallback_args.obj);
    }
    NanoVector out_shape;
    for (int d = 0; d < ndim; d++) out_shape.push_back(d == dim ? total : shape[d]);

#if defined(IS_CUDA) && !defined(IS_COREX)
    // Eager fast path when both contiguous inputs are already materialized on
    // CUDA outside capture: launches directly without constructing graph nodes.
    constexpr int64 max_pair_elements = 1 << 24;
    constexpr int64 max_scalar_elements = 1 << 20;
    if (n == 2 && no_grad && runtime_use_cuda()
            && accelerator_backend_id() == BackendId::Cuda && !dtype.is_complex()
            && vars[0]->num <= max_pair_elements
            && vars[1]->num <= max_pair_elements - vars[0]->num
            && vars[0]->is_contiguous() && vars[1]->is_contiguous()
            && query_dispatch_context(vars).backend == "cuda") {
        int64 outer = 1;
        for (int axis = 0; axis < dim; ++axis) outer *= shape[axis];
        const int64 left = vars[0]->num / outer, right = vars[1]->num / outer;
        const int64 alignment = (left * dtype.dsize()) | (right * dtype.dsize())
            | vars[0]->storage_offset_bytes | vars[1]->storage_offset_bytes;
        if (vars[0]->num + vars[1]->num <= max_scalar_elements || (alignment & 15) == 0) {
            NativeCudaCode kernel{run_cat_pair, left, right};
            auto result = try_eager_cuda_code(out_shape, dtype, vars.data(), 2, kernel,
                                              "cuda_eager_cat");
            if (result) return to_py_object<VarHolder*>(new VarHolder(move(result)));
        }
    }
#endif
    // Single-kernel precompiled 2..32-tensor CUDA concatenation (works in both
    // inference and training, eager, GraphReplay, and StepCapture because
    // FastCat2Op/FastCatNOp are purely functional with exact slice backward).
    if (runtime_use_cuda()
            && accelerator_backend_id() == BackendId::Cuda
            && (dtype.dsize() == 1 || dtype.dsize() == 2
                || dtype.dsize() == 4 || dtype.dsize() == 8)) {
        if (n == 2
                && ((vars[0]->is_contiguous() && vars[1]->is_contiguous()) || ndim <= 4)
                && query_dispatch_context(vars).backend == "cuda") {
            VarPtr out = make_fast_cat2(vars[0], vars[1], (int)dim, false);
            return to_py_object<VarHolder*>(new VarHolder(move(out)));
        }
        if (n >= 3 && n <= 32 && query_dispatch_context(vars).backend == "cuda") {
            bool all_supported = true;
            for (auto* v : vars) {
                int64_t rs = 0;
                if (!fast_cat_n_row_stride_bytes(v, (int)dim, rs)) {
                    all_supported = false;
                    break;
                }
            }
            if (all_supported) {
                VarPtr out = make_fast_cat_n(move(vars), (int)dim);
                return to_py_object<VarHolder*>(new VarHolder(move(out)));
            }
        }
    }
#if defined(IS_CUDA) && !defined(IS_COREX)
    // Fallback vectorized pair copy for dtypes outside FastCat2Op's 1..8B set.
    if (n == 2 && no_grad && runtime_use_cuda()
            && accelerator_backend_id() == BackendId::Cuda && !dtype.is_complex()
            && vars[0]->num <= max_pair_elements
            && vars[1]->num <= max_pair_elements - vars[0]->num
            && vars[0]->is_contiguous() && vars[1]->is_contiguous()
            && query_dispatch_context(vars).backend == "cuda") {
        int64 outer = 1;
        for (int axis = 0; axis < dim; ++axis) outer *= shape[axis];
        const int64 left = vars[0]->num / outer, right = vars[1]->num / outer;
        const int64 alignment = (left * dtype.dsize()) | (right * dtype.dsize())
            | vars[0]->storage_offset_bytes | vars[1]->storage_offset_bytes;
        if (vars[0]->num + vars[1]->num <= max_scalar_elements || (alignment & 15) == 0) {
            NativeCudaCode kernel{run_cat_pair, left, right};
            auto result = make_native_cuda_code(out_shape, dtype, move(vars), kernel);
            return to_py_object<VarHolder*>(new VarHolder(move(result)));
        }
    }
#endif
    PyObjHolder capturing(PyObject_CallObject(tracing_fn, nullptr));
    if (!capturing.obj) return nullptr;
    int active = PyObject_IsTrue(capturing.obj);
    if (active < 0) return nullptr;
    if (active) return not_implemented();
    VarPtr out = make_empty(out_shape, dtype);
    // The scratch allocation is not a differentiable input to concatenation.
    // Only the tensors copied into it may contribute gradient edges.
    out->set_stop_grad();
    int64 offset = 0;
    for (auto* v : vars) {
        VarSlices slices(ndim);
        for (int d = 0; d < ndim; d++) {
            auto& s = slices.slices[d].slice;
            if (d == dim) {
                s.start = offset; s.stop = offset + v->shape[dim]; s.step = 1; s.mask = 4;
            } else {
                s.start = 0; s.stop = 0; s.step = 1; s.mask = 7;
            }
        }
        out = make_setitem(out, move(slices), v, ns_void);
        offset += v->shape[dim];
    }
    return to_py_object<VarHolder*>(new VarHolder(move(out)));
}

PyObject* fast_getitem(PyObject* self, PyObject* index) {
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)) return not_implemented();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    Var* var = holder->var;
    if (PyTuple_CheckExact(index)) {
        Py_ssize_t n = PyTuple_GET_SIZE(index);
        for (Py_ssize_t i = 0; i < n; i++)
            if (!basic_item(PyTuple_GET_ITEM(index, i))) return not_implemented();
        if (n > var->shape.size() && n > 1 && PyLong_CheckExact(PyTuple_GET_ITEM(index, 0))) {
            // The frontend validates this spelling before consulting a provider.
            bool trailing_full_slices = true;
            for (Py_ssize_t i = 1; i < n; ++i) {
                PyObject* item = PyTuple_GET_ITEM(index, i);
                if (!PySlice_Check(item)) { trailing_full_slices = false; break; }
                auto* slice = reinterpret_cast<PySliceObject*>(item);
                if (slice->start != Py_None || slice->stop != Py_None || slice->step != Py_None) {
                    trailing_full_slices = false;
                    break;
                }
            }
            if (trailing_full_slices) return not_implemented();
        }
    } else if (!basic_item(index)) {
        return not_implemented();
    }
    const bool registered = kernel_op_registered("tensor.getitem");
    if ((registered || getitem_selector_state) && !getitem_selector_unchanged())
        return not_implemented();
    if (registered) {
        if (!no_grad) return not_implemented();
        if (PyTuple_CheckExact(index)) {
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(index); ++i) {
                int accepted = positive_basic_item(PyTuple_GET_ITEM(index, i));
                if (accepted < 0) return nullptr;
                if (!accepted) return not_implemented();
            }
        } else {
            int accepted = positive_basic_item(index);
            if (accepted < 0) return nullptr;
            if (!accepted) return not_implemented();
        }
    }
    // A registered provider keeps the Python path for explicit CPU tensors;
    // without one, PyTensorFrontendScope propagates explicit CPU placement
    // directly unless an outer placement context disagrees.
    if (var->placement.explicit_backend && var->placement.device.backend == BackendId::Cpu) {
        if (registered) return not_implemented();
        const auto ambient = frontend_placement_request();
        if (ambient.explicit_backend && ambient != var->placement)
            return not_implemented();
    }
    PyObject** dict_ptr = _PyObject_GetDictPtr(self);
    if (dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0) {
        static PyObject* k_force_cpu = PyUnicode_InternFromString("_jittor_torch_force_cpu");
        static PyObject* k_data_owner = PyUnicode_InternFromString("_torch_data_owner");
        static PyObject* k_obj_state = PyUnicode_InternFromString("_torch_object_state");
        static PyObject* k_attr_data_owner = PyUnicode_InternFromString("data_owner");
        static PyObject* k_attr_force_cpu = PyUnicode_InternFromString("force_cpu");
        static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
        PyObject* d = *dict_ptr;
        if (!(PyDict_GET_SIZE(d) == 1 && PyDict_GetItem(d, k_ext_mutable) != nullptr)) {
            PyObject* force_cpu = PyDict_GetItem(d, k_force_cpu);
            if (force_cpu && force_cpu != Py_False)
                return not_implemented();
            PyObject* data_owner = PyDict_GetItem(d, k_data_owner);
            if (data_owner && data_owner != Py_None)
                return not_implemented();
            // The independent Tensor type keeps the same two facts in its object
            // state (`tensor_object_state.py`) behind properties; a `.data` view
            // there looked like a plain tensor, and a write through its index
            // never reached the tensor it was taken of.
            PyObject* state = PyDict_GetItem(d, k_obj_state);
            if (state) {
                // An owner is a tensor, whose truth value is not a question to
                // ask: being there is the answer.
                PyObject* owner = PyObject_GetAttr(state, k_attr_data_owner);
                if (!owner) { PyErr_Clear(); return not_implemented(); }
                bool viewed = owner != Py_None;
                Py_DECREF(owner);
                if (viewed) return not_implemented();
                PyObject* s_force_cpu = PyObject_GetAttr(state, k_attr_force_cpu);
                if (!s_force_cpu) { PyErr_Clear(); return not_implemented(); }
                int forced = PyObject_IsTrue(s_force_cpu);
                Py_DECREF(s_force_cpu);
                if (forced != 0) { PyErr_Clear(); return not_implemented(); }
            }
        }
    }
    if (!registered && no_grad && var->placement.explicit_backend
#if PY_VERSION_HEX >= 0x03090000
            && eager_tensor_type && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
#else
            && false
#endif
            && !frontend_placement_request().explicit_backend) {
        if (PyLong_CheckExact(index)) {
            int overflow = 0;
            int64 idx = PyLong_AsLongLongAndOverflow(index, &overflow);
            if (!overflow) {
                TensorPlacementScope placement_scope(var->placement);
                AutogradPolicyOverride policy_scope({true, true});
                VarSlices slices(1);
                slices.slices[0].set_int(idx);
                VarSlices recorded(slices);
                PyObjHolder obj(make_py_var_typed(
                    Py_TYPE(self), make_getitem(var, move(slices)), false));
                if (!obj.obj) return nullptr;
                auto* out_holder = GET_RAW_PTR(VarHolder, obj.obj);
                out_holder->set_view_of(holder, move(recorded));
                schedule_pending_from_python(out_holder);
                return obj.release();
            }
        } else if (PySlice_Check(index)) {
            Py_ssize_t start = 0, stop = 0, step = 1;
            if (PySlice_Unpack(index, &start, &stop, &step) < 0) return nullptr;
            auto* s = reinterpret_cast<PySliceObject*>(index);
            int mask = (s->start == Py_None)
                | ((s->stop == Py_None) << 1)
                | ((s->step == Py_None) << 2);
            TensorPlacementScope placement_scope(var->placement);
            AutogradPolicyOverride policy_scope({true, true});
            VarSlices slices(1);
            slices.slices[0].slice = {start, stop, step, mask};
            VarSlices recorded(slices);
            PyObjHolder obj(make_py_var_typed(
                Py_TYPE(self), make_getitem(var, move(slices)), false));
            if (!obj.obj) return nullptr;
            auto* out_holder = GET_RAW_PTR(VarHolder, obj.obj);
            out_holder->set_view_of(holder, move(recorded));
            schedule_pending_from_python(out_holder);
            return obj.release();
        }
    }
    vector<unique_ptr<VarHolder>> holders;
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    const bool cascade_integer = PyLong_CheckExact(index)
        || (PyTuple_CheckExact(index) && PyTuple_GET_SIZE(index) == 1
            && PyLong_CheckExact(PyTuple_GET_ITEM(index, 0)));
    if (registered && !cascade_integer) {
        // _dispatch_slices creates a fresh tuple for tuple indices. The items
        // need no conversion in this subset, but supports sees that same form.
        PyObjHolder normalized;
        if (PyTuple_CheckExact(index)) {
            normalized.assign(PyTuple_New(PyTuple_GET_SIZE(index)));
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(index); ++i) {
                PyObject* item = PyTuple_GET_ITEM(index, i);
                Py_INCREF(item);
                PyTuple_SET_ITEM(normalized.obj, i, item);
            }
        } else {
            Py_INCREF(index);
            normalized.assign(index);
        }
        PyObjHolder name(PyUnicode_FromString("tensor.getitem"));
        PyObjHolder call_args(PyTuple_Pack(3, self, normalized.obj, Py_None));
        PyObject* selected = kernel_select(name.obj, call_args.obj, nullptr);
        if (!selected) return nullptr;
        PyObjHolder kernel(selected);
        if (selected != Py_None) {
            PyObject* result = PyObject_CallObject(selected, call_args.obj);
            if (!result) return nullptr;
            PyObjHolder output(result);
            if (result != Py_None) {
                if (PyObject_TypeCheck(result, &PyjtVarHolder.ht_type)) {
                    auto* out = GET_RAW_PTR(VarHolder, result);
                    if (!out->is_view()) {
                        VarSlices recorded = from_py_object<VarSlices>(index, holders);
                        out->set_view_of(holder, move(recorded));
                    }
                }
                return output.release();
            }
        }
        // The old Python continuation reaches x.getitem(), which can retry
        // the same provider. This subset resumes at the native op instead,
        // giving a declining custom provider exactly one call.
        var = holder->var;
    }
    VarSlices slices = from_py_object<VarSlices>(index, holders);
    VarSlices recorded(slices);
    auto* out = new VarHolder(make_getitem(var, move(slices)));
    out->set_view_of(holder, move(recorded));
    return to_py_object<VarHolder*>(out);
}

PyObject* fast_split_slices(PyObject* self, PyObject* sizes, int64 dim, int gopt_disable) {
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)
            || !(PyList_CheckExact(sizes) || PyTuple_CheckExact(sizes))
            || kernel_op_registered("tensor.getitem"))
        Py_RETURN_NONE;
    auto** attributes = _PyObject_GetDictPtr(self);
    if (attributes && *attributes && PyDict_GetItemString(*attributes, "getitem"))
        Py_RETURN_NONE;
    auto* var = GET_RAW_PTR(VarHolder, self)->var;
    if (dim < 0 || dim >= var->shape.size() || var->num < 0
            || (dim == 0 && !gopt_disable && var->is_contiguous()))
        Py_RETURN_NONE;
    const auto count = Py_SIZE(sizes);
    if (count <= 0 || count > 64) Py_RETURN_NONE;
    auto* items = PySequence_Fast_ITEMS(sizes);
    int64 extents[64];
    int64 remainder = var->shape[dim];
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!PyLong_CheckExact(items[i])) Py_RETURN_NONE;
        int overflow;
        auto extent = PyLong_AsLongLongAndOverflow(items[i], &overflow);
        if (overflow || extent <= 0 || extent > remainder) Py_RETURN_NONE;
        extents[i] = extent;
        remainder -= extent;
    }
    if (remainder) Py_RETURN_NONE;

    PyTensorFrontendScope scope(self);
    PyObjHolder outputs(PyTuple_New(count));
    if (!outputs.obj) return nullptr;
    int64 offset = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        VarSlices slices(dim + 1);
        for (int axis = 0; axis < dim; ++axis)
            slices.slices[axis].slice = {0, 0, 1, 7};
        auto end = offset + extents[i];
        slices.slices[dim].slice = {offset, end, 1, 4};
        auto* result = to_py_object<VarHolder*>(new VarHolder(make_getitem(var, move(slices))));
        if (!result) return nullptr;
        PyTuple_SET_ITEM(outputs.obj, i, result);
        offset = end;
    }
    return outputs.release();
}

namespace {
Op* pending_producer(Var* var) {
    return var->is_finished() ? nullptr : var->input();
}

Var* without_clones(Var* var) {
    static const OpId clone = get_op_id("clone");
    while (auto* op = pending_producer(var)) {
        if (!op->is_op(clone) || op->_inputs.empty()) break;
        var = op->input(0);
    }
    return var;
}

Var* rope_factor_source(Var* factor, Var* source) {
    static const OpId clone = get_op_id("clone");
    while (factor != source) {
        auto* op = pending_producer(factor);
        if (!op || op->_inputs.empty()
                || (!op->is_op(clone) && !op->is_op(op_ids::broadcast_to())))
            break;
        factor = op->input(0);
    }
    return factor;
}

const NanoVector* transpose_axes(Op* op) {
    if (auto* transpose = dynamic_cast<TransposeOp*>(op)) return &transpose->axes;
    if (auto* transpose = dynamic_cast<FuseTransposeOp*>(op)) return &transpose->axes;
    return nullptr;
}

Var* before_matching_transpose(Var* value, const NanoVector& axes) {
    auto* op = pending_producer(value);
    const auto* inner_axes = transpose_axes(op);
    return inner_axes && nano_vector_content_eq(*inner_axes, axes) && !op->_inputs.empty()
        ? op->input(0) : nullptr;
}

Var* matching_rotate_half_source(Var* negative, Var* positive, int64 dim) {
    constexpr int rank = 4;
    if (dim != rank - 1 || negative->shape.size() != rank || positive->shape.size() != rank)
        return nullptr;
    const auto half = negative->shape[dim];
    if (half <= 0 || positive->shape[dim] != half) return nullptr;
    Op* negation = pending_producer(negative);
    if (!negation || !negation->is_op(op_ids::unary()) || negation->ns != ns_negative
            || negation->inputs().size() != 1 || negation->input(0)->shape != negative->shape)
        return nullptr;
    Var* upper = without_clones(negation->input(0));
    Var* lower = without_clones(positive);
    Op* upper_slice = pending_producer(upper);
    Op* lower_slice = pending_producer(lower);
    if (!upper_slice || !lower_slice || !upper_slice->is_op(op_ids::getitem())
            || !lower_slice->is_op(op_ids::getitem()) || upper_slice->_inputs.empty()
            || lower_slice->_inputs.empty())
        return nullptr;
    Var* source = lower_slice->input(0);
    if (source != upper_slice->input(0) || source->shape.size() != rank
            || source->shape[dim] != 2 * half || source->storage_stride(dim) != 1)
        return nullptr;
    for (int axis = 0; axis < rank; ++axis) {
        if (axis != dim && source->shape[axis] != negative->shape[axis]) return nullptr;
        const auto stride = source->storage_stride(axis);
        if (lower->storage_stride(axis) != stride || upper->storage_stride(axis) != stride)
            return nullptr;
    }
    const auto offset = source->storage_offset_bytes;
    if (lower->storage_offset_bytes != offset || upper->storage_offset_bytes != offset + half * source->dsize())
        return nullptr;
    return source;
}
} // namespace

PyObject* rotate_half_source(PyObject* negative, PyObject* positive, int64 dim) {
    if (PyObject_TypeCheck(negative, &PyjtVarHolder.ht_type)
            && PyObject_TypeCheck(positive, &PyjtVarHolder.ht_type)) {
        auto* source = matching_rotate_half_source(GET_RAW_PTR(VarHolder, negative)->var,
                                                   GET_RAW_PTR(VarHolder, positive)->var, dim);
        if (source) {
            PyTensorFrontendScope scope(positive);
            return to_py_object<VarHolder*>(new VarHolder(source));
        }
    }
    Py_RETURN_NONE;
}

PyObject* neox_rope_cosine(PyObject* product, PyObject* source) {
    if (!PyObject_TypeCheck(product, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(source, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* original = GET_RAW_PTR(VarHolder, source)->var;
    auto* multiply = pending_producer(GET_RAW_PTR(VarHolder, product)->var);
    const auto* outer_axes = transpose_axes(multiply);
    if (outer_axes) {
        const auto& axes = *outer_axes;
        const int rank = axes.size();
        if (!rank || multiply->_inputs.empty()) Py_RETURN_NONE;
        for (int i = 0; i < rank; ++i) {
            const auto axis = axes[i];
            if (axis < 0 || axis >= rank || axes[axis] != i) Py_RETURN_NONE;
        }
        multiply = pending_producer(multiply->input(0));
    }
    if (!multiply || !multiply->is_op(op_ids::binary()) || multiply->ns != ns_multiply
            || multiply->inputs().size() < 2)
        Py_RETURN_NONE;
    Var* left = multiply->input(0);
    Var* right = multiply->input(1);
    if (outer_axes) {
        left = before_matching_transpose(left, *outer_axes);
        right = before_matching_transpose(right, *outer_axes);
        if (!left || !right) Py_RETURN_NONE;
    }
    left = rope_factor_source(left, original);
    right = rope_factor_source(right, original);
    Var* other = left == original ? right : right == original ? left : nullptr;
    if (other) {
        PyTensorFrontendScope scope(product);
        return to_py_object<VarHolder*>(new VarHolder(other));
    }
    Py_RETURN_NONE;
}

PyObject* neox_rope(PyObject* x, PyObject* cos, PyObject* sin, PyObject* source_fn) {
    if (!PyObject_TypeCheck(x, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(cos, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(sin, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    auto* cosine = GET_RAW_PTR(VarHolder, cos);
    auto* sine = GET_RAW_PTR(VarHolder, sin);
    if (!no_grad && (holder->get_requires_grad() || cosine->get_requires_grad()
                    || sine->get_requires_grad()))
        Py_RETURN_NONE;

    Var* value = holder->var;
    const auto shape = value->shape;
    const auto dtype = value->dtype();
    if (shape.size() != 4 || (dtype != ns_float16 && dtype != ns_bfloat16 && dtype != ns_float32))
        Py_RETURN_NONE;
    for (int axis = 0; axis < 4; ++axis)
        if (shape[axis] <= 0) Py_RETURN_NONE;
    const auto width = shape[3];
    if (width % 2) Py_RETURN_NONE;
    // There is no matching source to stop at: walk through all identity
    // clones and broadcasts to get the original, smaller rotation factors.
    auto* c = rope_factor_source(cosine->var, nullptr);
    auto* s = rope_factor_source(sine->var, nullptr);
    if (c->dtype() != dtype || s->dtype() != dtype || c->shape.size() > 4
            || c->shape.size() != s->shape.size())
        Py_RETURN_NONE;
    int64 factors[4] = {1, 1, 1, 1};
    auto padding = 4 - c->shape.size();
    for (uint axis = 0; axis < c->shape.size(); ++axis) {
        auto extent = c->shape[axis];
        if (extent != s->shape[axis] || (extent != 1 && extent != shape[padding + axis]))
            Py_RETURN_NONE;
        factors[padding + axis] = extent;
    }
    if (factors[3] != width) Py_RETURN_NONE;

    const NanoVector swap_heads_sequence{0, 2, 1, 3};
    auto matching_axes = [](const NanoVector& axes) {
        return axes.size() == 4 && axes[0] == 0 && axes[1] == 2 && axes[2] == 1 && axes[3] == 3;
    };
    Var* producer_source = nullptr;
    bool transpose_view = false;
    bool permute_storage = false;
    if (!value->is_contiguous()) {
        auto* op = pending_producer(value);
        const auto* axes = transpose_axes(op);
        transpose_view = matching_axes(holder->transpose_view_axes());
        if (axes && matching_axes(*axes) && op->input(0)->shape.size() == 4)
            producer_source = op->input(0);
        const auto heads = shape[1], length = shape[2];
        permute_storage = !value->storage_offset_bytes && value->storage_stride(3) == 1
            && (heads == 1 || value->storage_stride(1) == width)
            && (length == 1 || value->storage_stride(2) == heads * width)
            && (shape[0] == 1 || value->storage_stride(0) == length * heads * width);
        if (!transpose_view && !producer_source && !permute_storage
                && (value->is_finished() || axes || (op && op->is_op(op_ids::reindex()))))
            Py_RETURN_NONE;
    }
    if (!source_fn || source_fn == Py_None) Py_RETURN_TRUE;

    // The view construction may submit a batch, so keep the live sources
    // while constructing the kernel rather than creating Python wrappers.
    VarPtr c_owner(c == cosine->var ? nullptr : c);
    VarPtr s_owner(s == sine->var ? nullptr : s);
    PyTensorFrontendScope scope(x);
    unique_ptr<VarHolder> dense;
    if (transpose_view)
        dense.reset(holder->transpose_view_source());
    else if (!producer_source && permute_storage)
        dense.reset(holder->storage_permute(swap_heads_sequence));
    VarPtr source(dense ? dense->var : producer_source ? producer_source : value);
    const bool seq_major = dense != nullptr || producer_source != nullptr;
    using SourceKey = std::tuple<int64, bool, bool, bool, bool, bool>;
    const SourceKey key{width, dtype == ns_float32, seq_major,
                        factors[0] > 1, factors[1] > 1, factors[2] > 1};
    // The registered provider formats source from this specialization only.
    // A different callable still supplies its own text on every invocation.
    static PyObject* source_owner = nullptr;
    static std::map<SourceKey, const string*> sources;
    if (!source_owner) {
        Py_INCREF(source_fn);
        source_owner = source_fn;
    }
    const bool cacheable = source_fn == source_owner;
    auto found = cacheable ? sources.find(key) : sources.end();
    const string* code;
    if (found != sources.end()) {
        code = found->second;
    } else {
        // A source callback can run Python, so the inputs must outlive it.
        if (!c_owner.ptr) c_owner = VarPtr(c);
        if (!s_owner.ptr) s_owner = VarPtr(s);
        PyObjHolder text(PyObject_CallFunction(source_fn, "Liiiii", static_cast<long long>(width),
            dtype == ns_float32, seq_major, factors[0] > 1, factors[1] > 1, factors[2] > 1));
        if (!text.obj) return nullptr;
        Py_ssize_t size;
        const char* bytes = PyUnicode_AsUTF8AndSize(text.obj, &size);
        if (!bytes) return nullptr;
        code = &code_source_token("", string(bytes, size));
        if (cacheable) {
            if (sources.size() >= 256) sources.clear();
            sources.emplace(key, code);
        }
    }
    unique_ptr<VarHolder> out(new VarHolder(make_prepared_code(shape, dtype,
        {source.ptr, c, s}, code, {}, "")));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

namespace {
const string* masked_softmax_code = nullptr;
const string* masked_value_code = nullptr;

bool can_read_original_storage(Var* value) {
    auto version = value->peek_storage_version();
    return !version || (!version->value.load(std::memory_order_relaxed)
        && !version->externally_visible.load(std::memory_order_relaxed));
}

Var* unbroadcast(Var* value) {
    while (auto* op = pending_producer(value)) {
        if (!op->is_op(op_ids::broadcast_to()) || op->_inputs.size() != 1) break;
        value = op->input(0);
    }
    return value;
}

bool read_scalar(Var* value, float& scalar) {
    value = unbroadcast(value);
    auto* op = pending_producer(value);
    if (!op || !op->is_op(op_ids::array()) || value->num != 1 || value->dtype() != ns_float32
            || !can_read_original_storage(value))
        return false;
    auto* array = static_cast<ArrayOp*>(op);
    if (!array->host_value_known()) return false;
    scalar = *array->ptr<float>();
    return std::isfinite(scalar);
}

bool accepts_score_operand(Var* operand, Var* scores) {
    const int rank = operand->shape.size();
    if (rank > 4 || !operand->is_contiguous() || !can_read_original_storage(operand)
            || !operand->placement.explicit_backend || operand->placement != scores->placement)
        return false;
    for (int i = 0; i < rank; ++i)
        if (operand->shape[i] != 1 && operand->shape[i] != scores->shape[4 - rank + i])
            return false;
    return true;
}

// A bool comparison against a host zero commonly masks a slice of a
// precomputed attention bias. Read that slice directly, with its strides,
// instead of materializing a dense inverted copy.
Var* inverted_mask_source(Var* mask, Var* scores) {
    if (!can_read_original_storage(mask)) return nullptr;
    auto* comparison = pending_producer(mask);
    if (!comparison || !comparison->is_op(op_ids::binary()) || comparison->ns != ns_equal
            || comparison->_inputs.size() != 2) return nullptr;
    Var* source = comparison->input(0);
    Var* zero = unbroadcast(comparison->input(1));
    if (source->dtype() != ns_bool || source->shape != mask->shape
            || source->shape.size() > 4 || source->placement != scores->placement
            || !can_read_original_storage(source)
            || !(zero->dtype().is_int() || zero->dtype() == ns_bool)
            || zero->num != 1 || !can_read_original_storage(zero)) return nullptr;
    auto* producer = pending_producer(zero);
    if (!producer || !producer->is_op(op_ids::array())) return nullptr;
    auto* literal = static_cast<ArrayOp*>(producer);
    if (!literal->host_value_known()) return nullptr;
    const auto* bytes = literal->ptr<unsigned char>();
    for (size_t i = 0; i < size_t(zero->dsize()); ++i)
        if (bytes[i]) return nullptr;
    return source;
}

VarPtr try_masked_row_softmax(Var* scores) {
    if (!masked_softmax_code || scores->dtype() != ns_float32
            || !scores->placement.explicit_backend || scores->placement.device.backend != BackendId::Cuda
            || scores->shape.size() != 4 || scores->shape[2] > 4 || scores->shape[3] > 2048
            || scores->num <= 0 || scores->num > std::numeric_limits<int>::max()
            || !can_read_original_storage(scores))
        return {};
    auto* addition = pending_producer(scores);
    if (!addition || !addition->is_op(op_ids::binary()) || addition->ns != ns_add
            || addition->_inputs.size() != 2)
        return {};
    Var* masked = addition->input(0);
    Var* bias = unbroadcast(addition->input(1));
    auto* selection = pending_producer(masked);
    static const OpId ternary = get_op_id("ternary");
    if (!selection || !selection->is_op(ternary) || selection->_inputs.size() != 3
            || !can_read_original_storage(masked) || bias->dtype() != ns_float32
            || !accepts_score_operand(bias, scores))
        return {};
    Var* mask = unbroadcast(selection->input(0));
    Var* scaled = selection->input(2);
    float fill;
    if (mask->dtype() != ns_bool || !accepts_score_operand(mask, scores)
            || !read_scalar(selection->input(1), fill) || !can_read_original_storage(scaled))
        return {};
    auto* multiplication = pending_producer(scaled);
    if (!multiplication || !multiplication->is_op(op_ids::binary())
            || multiplication->ns != ns_multiply || multiplication->_inputs.size() != 2)
        return {};
    Var* unscaled = multiplication->input(0);
    float scale;
    if (unscaled->dtype() != ns_float32 || unscaled->shape != scores->shape
            || !accepts_score_operand(unscaled, scores) || !read_scalar(multiplication->input(1), scale))
        return {};
    Var* inverted = inverted_mask_source(mask, scores);
    return make_strided_code(scores->shape, ns_float32, {unscaled, inverted ? inverted : mask, bias},
        masked_softmax_code, DataMap{{"scale", scale}, {"fill", fill}, {"invert_mask", bool(inverted)}},
        "cuda", true);
}
} // namespace

void bind_masked_row_softmax(const string& header, const string& source, const string& project) {
    masked_softmax_code = &code_source_token(header, source);
    masked_value_code = &code_source_token(header, project);
}

VarPtr try_masked_attention_value(Var* probabilities, Var* value) {
    if (!masked_value_code || probabilities->shape.size() != 4 || value->shape.size() != 4
            || probabilities->shape[2] > 4 || probabilities->shape[3] > 512
            || value->shape[3] < 32 || value->shape[3] > 256 || value->storage_stride(3) != 1
            || float32_matmul_tier() != F32_HIGHEST || !can_read_original_storage(probabilities))
        return {};
    auto* op = pending_producer(probabilities);
    static const auto code = get_op_id("code");
    if (!op || !op->is_op(code)) return {};
    auto* softmax = static_cast<CodeOp*>(op);
    if (softmax->prepared_cuda_source != masked_softmax_code || softmax->_inputs.size() != 3)
        return {};
    auto shape = probabilities->shape;
    return make_strided_code({shape[0], shape[1], shape[2], value->shape[3]}, ns_float32,
        {softmax->input(0), softmax->input(1), softmax->input(2), value}, masked_value_code,
        DataMap(softmax->data), "cuda", true);
}

namespace {
const string* inference_code_source(PyObject* source, PyObject* header) {
    USER_CHECK(PyUnicode_CheckExact(source) && PyUnicode_CheckExact(header))
        << "inference code sources and headers must be strings";
    struct Entry {
        PyObject* source = nullptr;
        PyObject* header = nullptr;
        const string* token = nullptr;
    };
    // The Python source owners are immutable strings. The actual token
    // remains valid while a queued operator owns it after this entry is reused.
    static Entry recent[16]{};
    static unsigned next = 0;
    const string* token = nullptr;
    for (const auto& entry : recent)
        if (entry.source == source && entry.header == header) {
            token = entry.token;
            break;
        }
    if (!token) {
        Py_ssize_t source_size, header_size;
        const char* source_text = PyUnicode_AsUTF8AndSize(source, &source_size);
        if (!source_text) throw std::invalid_argument("invalid CUDA source text");
        USER_CHECK(source_size) << "inference code requires a CUDA source";
        const char* header_text = PyUnicode_AsUTF8AndSize(header, &header_size);
        if (!header_text) throw std::invalid_argument("invalid CUDA header text");
        token = &code_source_token(string(header_text, header_size), string(source_text, source_size));
        auto& entry = recent[next];
        Py_XDECREF(entry.source);
        Py_XDECREF(entry.header);
        Py_INCREF(source);
        Py_INCREF(header);
        entry = {source, header, token};
        next = (next + 1) % 16;
    }
    return token;
}
} // namespace

VarHolder* cuda_inference_unary_code(VarHolder* input, PyObject* source, PyObject* header,
                                    bool plain_row_softmax, PyObject* scaled_source) {
    USER_CHECK(no_grad) << "unary inference code requires no_grad";
    auto* value = input->grad_input();
    if (plain_row_softmax && !graph_capture_active()) {
        if (auto fused = try_masked_row_softmax(value))
            return new VarHolder(move(fused));
        // The scalar multiply rounds at the same FP32 boundary in the
        // softmax kernel. Preserve the original multiply for any other
        // readers, and exclude storage that could have been overwritten.
        auto* multiply = pending_producer(value);
        if (scaled_source && scaled_source != Py_None && value->dtype() == ns_float32
                && !amp_reg && runtime_flag_cuda_kernel_math() == "strict"
                && value->is_contiguous() && can_read_original_storage(value)
                && multiply && multiply->is_op(op_ids::binary())
                && multiply->ns == ns_multiply && multiply->_inputs.size() == 2) {
            Var* scores = multiply->input(0);
            float scale;
            if (scores->dtype() == ns_float32 && scores->shape == value->shape
                    && scores->is_contiguous() && scores->placement == value->placement
                    && !((scores->storage_offset_bytes
                          | reinterpret_cast<uintptr_t>(scores->mem_ptr)) & 15)
                    && read_scalar(multiply->input(1), scale)) {
                const auto* token = inference_code_source(scaled_source, header);
                return new VarHolder(make_prepared_code(value->shape, ns_float32,
                    {scores}, token, {{"scale", scale}}, ""));
            }
        }
    }
    const auto* token = inference_code_source(source, header);
    return new VarHolder(make_prepared_code(value->shape, value->dtype(), {value}, token, {}, ""));
}

PyObject* cuda_inference_gelu(PyObject* input, bool tanh) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (no_grad && !amp_reg && !keep_graph && accelerator_backend_id() == BackendId::Cuda
            && PyObject_TypeCheck(input, &PyjtVarHolder.ht_type)
            && runtime_flag_cuda_kernel_math() == "strict") {
        auto* value = GET_RAW_PTR(VarHolder, input)->grad_input();
        if (value->dtype() == ns_float32 && value->num > 0 && value->is_contiguous()
                && value->placement.explicit_backend
                && value->placement.device.backend == BackendId::Cuda) {
            const auto op = tanh ? FastUnaryOp::GeluTanh : FastUnaryOp::Gelu;
            NativeCudaCode kernel{run_eager_gelu, static_cast<int>(op)};
            PyTensorFrontendScope scope(input);
            auto output = try_eager_cuda_code(value->shape, ns_float32, &value, 1, kernel,
                                              "cuda_eager_gelu");
            if (!output)
                output = make_native_cuda_code(value->shape, ns_float32, {value}, kernel);
            return to_py_object<VarHolder*>(new VarHolder(move(output)));
        }
    }
#else
    (void)input; (void)tanh;
#endif
    Py_RETURN_NONE;
}

PyObject* cuda_inference_layer_norm(PyObject* like, Var* input, Var* weight, Var* bias,
                                    int64 width, double eps) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!no_grad || keep_graph || width < 128 || width > 4096 || width % 4
            || input->num <= 0 || input->num / width >= 1024
            || ((input->storage_offset_bytes | reinterpret_cast<uintptr_t>(input->mem_ptr)) & 15)
            || !input->placement.explicit_backend
            || input->placement.device.backend != BackendId::Cuda
            || accelerator_backend_id() != BackendId::Cuda
            || runtime_flag_cuda_kernel_math() != "strict")
        return nullptr;
    Var* inputs[] = {input, weight, bias};
    const size_t count = bias ? 3 : 2;
    for (size_t i = 0; i != count; ++i)
        if (inputs[i]->dtype() != ns_float32 || !inputs[i]->is_contiguous()
                || inputs[i]->placement != input->placement)
            return nullptr;
    NativeCudaCode kernel{run_eager_layer_norm, width, (int64)count - 2, eps};
    PyTensorFrontendScope scope(like);
    auto output = try_eager_cuda_code(input->shape, ns_float32, inputs, count, kernel,
                                      "cuda_eager_layer_norm");
    if (!output)
        output = make_native_cuda_code(input->shape, ns_float32, {inputs, inputs + count}, kernel);
    return to_py_object<VarHolder*>(new VarHolder(move(output)));
#else
    (void)like; (void)input; (void)weight; (void)bias; (void)width; (void)eps;
    return nullptr;
#endif
}

VarPtr cuda_inference_row_linear(Var* input, Var* weight) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!no_grad || amp_reg || keep_graph || !weight->is_finished() || !weight->mem_ptr)
        return {};
    Var* in_ready = input;
#if !defined(_WIN32)
    if (!in_ready->is_finished()) in_ready = unwrap_ready_cuda_view(input);
#endif
    if (!in_ready || !in_ready->is_finished() || !in_ready->mem_ptr) return {};
    const auto dtype = input->dtype();
    const int64 width = weight->shape[1], columns = weight->shape[0];
    if (dtype == ns_float32) {
        if (float32_matmul_tier() != F32_HIGHEST) return {};
        if (input->num == width
                && cuda_fast_row_product_f32_supports(static_cast<const float*>(in_ready->mem_ptr),
                    static_cast<const float*>(weight->mem_ptr), width, columns)) {
            const auto rank = input->shape.size();
            NanoVector shape;
            for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
            shape.push_back_check_overflow(columns);
            Var* inputs[] = {in_ready, weight};
            return try_eager_cuda_code(shape, ns_float32, inputs, 2,
                {run_eager_row_product, width, columns}, "cuda_eager_linear");
        }
#if !defined(_WIN32)
        if (weight->dtype() == ns_float32 && width >= 32 && columns >= 1
                && input->num > width && input->num % width == 0
                && in_ready->is_contiguous() && weight->is_contiguous()) {
            const int64 rows = input->num / width;
            if (rows >= 2 && rows <= 1024 && FastCublasEager::instance().available) {
                const auto rank = input->shape.size();
                NanoVector shape;
                for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
                shape.push_back_check_overflow(columns);
                Var* inputs[] = {in_ready, weight};
                return try_eager_cuda_code(shape, ns_float32, inputs, 2,
                    {run_eager_sgemm_nt, rows, columns}, "cuda_eager_sgemm");
            }
        }
#endif
        return {};
    }
    if ((dtype == ns_bfloat16 || dtype == ns_float16) && weight->dtype() == dtype
            && width >= 64 && (width & 7) == 0 && columns >= 64
            && input->num > 0 && input->num % width == 0) {
        const int64 rows = input->num / width;
        if (rows >= 1 && rows <= 4
                && ((reinterpret_cast<uintptr_t>(in_ready->mem_ptr) & 15u) == 0)
                && ((reinterpret_cast<uintptr_t>(weight->mem_ptr) & 15u) == 0)) {
            const auto rank = input->shape.size();
            NanoVector shape;
            for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
            shape.push_back_check_overflow(columns);
            Var* inputs[] = {in_ready, weight};
            return try_eager_cuda_code(shape, dtype, inputs, 2,
                {run_eager_gemv_16f, rows, columns}, "cuda_eager_gemv_16f");
        }
    }
    return {};
#else
    (void)input; (void)weight;
    return {};
#endif
}

VarPtr cuda_inference_row_linear_bias(Var* input, Var* weight, Var* bias) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!no_grad || amp_reg || keep_graph
            || !input->is_finished() || !weight->is_finished() || !bias->is_finished()
            || !input->mem_ptr || !weight->mem_ptr || !bias->mem_ptr)
        return {};
    const auto dtype = input->dtype();
    if ((dtype != ns_bfloat16 && dtype != ns_float16)
            || weight->dtype() != dtype || bias->dtype() != dtype)
        return {};
    const int64 width = weight->shape[1], columns = weight->shape[0];
    if (width < 64 || (width & 7) != 0 || columns < 64
            || input->num <= 0 || input->num % width != 0)
        return {};
    const int64 rows = input->num / width;
    if (rows < 1 || rows > 4
            || ((reinterpret_cast<uintptr_t>(input->mem_ptr) & 15u) != 0)
            || ((reinterpret_cast<uintptr_t>(weight->mem_ptr) & 15u) != 0))
        return {};
    const auto rank = input->shape.size();
    NanoVector shape;
    for (int i = 0; i + 1 < rank; ++i) shape.push_back_check_overflow(input->shape[i]);
    shape.push_back_check_overflow(columns);
    Var* inputs[] = {input, weight, bias};
    return try_eager_cuda_code(shape, dtype, inputs, 3,
        {run_eager_gemv_16f_bias, rows, columns}, "cuda_eager_gemv_16f_bias");
#else
    (void)input; (void)weight; (void)bias;
    return {};
#endif
}

VarHolder* cuda_inference_code(NanoVector shape, NanoString dtype,
                              vector<VarHolder*>&& inputs, PyObject* source, PyObject* header) {
    USER_CHECK(no_grad) << "inference code requires no_grad";
    vector<Var*> values;
    values.reserve(inputs.size());
    for (auto* input : inputs) values.push_back(input->grad_input());
    const auto* token = inference_code_source(source, header);
    return new VarHolder(make_prepared_code(shape, dtype, move(values), token, {}, ""));
}

PyObject* cuda_dense_attention_code(PyObject* query, PyObject* key, PyObject* value,
                                    PyObject* scale, bool grouped, PyObject* prepare) {
    if (!no_grad || amp_reg || keep_graph || graph_capture_active()
            || (scale != Py_None && !PyFloat_CheckExact(scale) && !PyLong_CheckExact(scale)))
        Py_RETURN_NONE;
    PyObject* operands[] = {query, key, value};
    Var* inputs[3];
    for (int i = 0; i < 3; ++i) {
        if (!PyObject_TypeCheck(operands[i], &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
        auto* holder = GET_RAW_PTR(VarHolder, operands[i]);
        Var* input = inputs[i] = holder->var;
        if (!input->placement.explicit_backend || input->placement.device.backend != BackendId::Cuda
                || input->shape.size() != 4 || input->num <= 0 || !input->is_contiguous())
            Py_RETURN_NONE;
        if (holder->transpose_view_axes().size() || transpose_axes(pending_producer(input)))
            Py_RETURN_NONE;
        if (i && (input->placement != inputs[0]->placement || input->dtype() != inputs[0]->dtype()))
            Py_RETURN_NONE;
    }
    const auto q = inputs[0]->shape;
    const auto k = inputs[1]->shape;
    const auto dtype = inputs[0]->dtype();
    if (q == k || k != inputs[2]->shape || q[0] != k[0] || q[3] != k[3]
            || (q[1] != k[1] && (!grouped || q[1] % k[1]))
            || (q[2] <= 32 && k[2] >= 256) || std::min(q[2], k[2]) >= 256)
        Py_RETURN_NONE;
    if (dtype != ns_float16 && (dtype != ns_bfloat16 || q[3] < 32)) Py_RETURN_NONE;
    const double factor = scale == Py_None ? std::pow(double(q[3]), -0.5) : PyFloat_AsDouble(scale);
    if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
    if (!std::isfinite(factor)) Py_RETURN_NONE;
    using Key = std::tuple<int, int, int64, int64, int64, int64, int64, int64, double>;
    static PyObject* owner = nullptr;
    static std::map<Key, const string*> sources;
    if (prepare != owner) {
        Py_INCREF(prepare);
        Py_XDECREF(owner);
        owner = prepare;
        sources.clear();
    }
    const int device = inputs[0]->placement.device.index;
    const int dtype_code = dtype == ns_bfloat16;
    const Key signature{device, dtype_code, q[0], q[1], k[1], q[2], k[2], q[3], factor};
    const auto found = sources.find(signature);
    const string* token;
    if (found != sources.end()) {
        token = found->second;
    } else {
        // The preparation callback may release the GIL.
        VarPtr held[] = {VarPtr(inputs[0]), VarPtr(inputs[1]), VarPtr(inputs[2])};
        PyObjHolder compiled(PyObject_CallFunction(prepare, "iiLLLLLLd", device, dtype_code,
            (long long)q[0], (long long)q[1], (long long)k[1], (long long)q[2],
            (long long)k[2], (long long)q[3], factor));
        if (compiled.obj == Py_None) Py_RETURN_NONE;
        if (GET_RAW_PTR(VarHolder, query)->var != inputs[0]
                || GET_RAW_PTR(VarHolder, key)->var != inputs[1]
                || GET_RAW_PTR(VarHolder, value)->var != inputs[2])
            Py_RETURN_NONE;
        USER_CHECK(PyTuple_CheckExact(compiled.obj) && PyTuple_GET_SIZE(compiled.obj) == 2)
            << "attention preparation requires a source and a header";
        token = inference_code_source(
            PyTuple_GET_ITEM(compiled.obj, 0), PyTuple_GET_ITEM(compiled.obj, 1));
        if (owner == prepare) {
            if (sources.size() >= 512) sources.clear();
            sources.emplace(signature, token);
        }
    }
    PyTensorFrontendScope scope(query);
    return to_py_object<VarHolder*>(new VarHolder(
        make_prepared_code(q, dtype, {inputs[0], inputs[1], inputs[2]}, token, {}, "")));
}

namespace {
auto make_clamp_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_clamp_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
auto make_clamp_ternary = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
auto make_clamp_clone = op_constructor<VarPtr, Var*>("clone");

bool clamp_float_dtype(NanoString dtype) {
    return dtype == ns_float16 || dtype == ns_bfloat16 || dtype == ns_float32
        || dtype == ns_float64;
}

bool clamp_int_dtype(NanoString dtype) {
    return dtype == ns_int8 || dtype == ns_int16 || dtype == ns_int32 || dtype == ns_int64
        || dtype == ns_uint8 || dtype == ns_uint16 || dtype == ns_uint32 || dtype == ns_uint64;
}

// A Python number as the generated bindings receive one for a Var argument
// (`from_py_object<VarHolder*>(obj, holder)`): the scalar array, marked as a
// Python number.
VarPtr clamp_number(PyObject* value) {
    unique_ptr<VarHolder> holder(jit_op_maker::array__(value));
    mark_python_number(holder.get());
    return VarPtr(holder->var);
}

// `VarHolder::stop_grad`, on a Var no holder owns yet.
void clamp_stop_grad(Var* var) {
    if (var->autograd_alias) var->autograd_alias->own_requires_grad = false;
    var->set_stop_grad();
    var->set_flag(VarFlags::_requires_grad_disabled, 0);
    var->set_flag(VarFlags::_first_order_only, 0);
}

// `jt.unary(bound, dtype).stop_grad()`.
VarPtr clamp_bound(PyObject* bound, NanoString dtype) {
    VarPtr number = clamp_number(bound);
    VarPtr result = make_clamp_unary(number.ptr, dtype);
    clamp_stop_grad(result.ptr);
    return result;
}

// `prepare_bound` in `_clamp_cpu`, for a Python int or float bound.
VarPtr clamp_prepare(VarPtr& value, PyObject* bound) {
    if (clamp_float_dtype(value->dtype()))
        return clamp_bound(bound, value->dtype());
    if (PyFloat_CheckExact(bound)) {
        value = make_clamp_unary(value.ptr, ns_float32);
        return clamp_bound(bound, ns_float32);
    }
    return clamp_bound(bound, value->dtype());
}

// `select_bound` in `_clamp_cpu`.
VarPtr clamp_select(Var* value, Var* bound, bool lower) {
    VarPtr keep = make_clamp_binary(value, bound, lower ? ns_greater_equal : ns_less_equal);
    VarPtr result = make_clamp_ternary(keep.ptr, value, bound);
    if (clamp_float_dtype(value->dtype())) {
        VarPtr nan_value = make_clamp_clone(value);
        clamp_stop_grad(nan_value.ptr);
        VarPtr is_nan = make_clamp_binary(value, value, ns_not_equal);
        result = make_clamp_ternary(is_nan.ptr, nan_value.ptr, result.ptr);
    }
    return result;
}

bool clamp_scalar(PyObject* value) {
    if (value == Py_None || PyFloat_CheckExact(value)) return true;
    if (!PyLong_CheckExact(value)) return false;
    // The bindings read an int into an int32 (`ArrayOp(PyObject*)`); one that
    // does not fit is the Python path's to convert and report.
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) { PyErr_Clear(); return false; }
    return v >= std::numeric_limits<int32>::min() && v <= std::numeric_limits<int32>::max();
}
} // namespace

namespace {
auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");

// An index Var `_fast_getitem` hands to the native getitem as it is: one
// that is not a mask.
bool plain_index_var(PyObject* item) {
    if (!PyObject_TypeCheck(item, &PyjtVarHolder.ht_type)) return false;
    NanoString dtype = GET_RAW_PTR(VarHolder, item)->var->dtype();
    return dtype != ns_bool && dtype != ns_uint8;
}

// `x[index]` for the index forms `_fast_getitem` (ops/indexing.py) passes to
// the native getitem because they hold index Vars: a lone bool mask, as its
// `where()` coordinates; a lone index Var; a tuple of ints, slices, None,
// Ellipsis and index Vars, at least one of them a Var. Each is a gather, so
// no view is recorded. The ops are the ones that path builds -- `where`, its
// coordinates submitted as their conversion to Python submits them, then
// `getitem` -- without the four Python frames, the dtype-name lookups and the
// coordinate tuple in between: a mask-driven loop indexes by a mask
// thousands of times per second.
//
// NotImplemented, and the Python path decides, for anything else: a uint8
// mask, a mask inside a tuple, a 0-d mask, a lone index of a Var subclass
// (whose `_jittor_constant_index_value` the Python path reads), or with a
// getitem -- or, for a mask, a where -- kernel registered.
PyObject* var_index_getitem(PyObject* self, PyObject* index) {
    if (kernel_op_registered("tensor.getitem")) return not_implemented();
    Var* x = GET_RAW_PTR(VarHolder, self)->var;
    if (PyObject_TypeCheck(index, &PyjtVarHolder.ht_type)) {
        if (Py_TYPE(index) != &PyjtVarHolder.ht_type) return not_implemented();
        Var* cond = GET_RAW_PTR(VarHolder, index)->var;
        NanoString dtype = cond->dtype();
        if (dtype == ns_uint8) return not_implemented();
        if (dtype != ns_bool) {
            // `_maybe_constant_index_gather` answers a lone 1-d index whose
            // Var carries a constant value, set as an instance attribute.
            if (cond->shape.size() == 1 && x->shape.size() >= 1) {
                PyObject** dict_ptr = _PyObject_GetDictPtr(index);
                if (dict_ptr && *dict_ptr
                        && PyDict_GetItemString(*dict_ptr, "_jittor_constant_index_value"))
                    return not_implemented();
            }
            PyTensorFrontendScope scope(self, nullptr, 0, false);
            VarSlices slices(1);
            slices.slices[0].set_var(cond);
            return to_py_object<VarHolder*>(new VarHolder(make_getitem(x, move(slices))));
        }
        if (cond->shape.size() == 0 || kernel_op_registered("tensor.where"))
            return not_implemented();
        // `cond.where()`, as `jittor_core.ops.where(cond)` builds and returns
        // it: the binding reads its Var argument through `grad_input`.
        cond = GET_RAW_PTR(VarHolder, index)->grad_input();
        vector<unique_ptr<VarHolder>> coords;
        {
            PyTensorFrontendScope scope(nullptr, &index, 1, false);
            for (auto& out : make_where(cond, ns_int64))
                coords.emplace_back(new VarHolder(move(out)));
        }
        for (auto& coord : coords) schedule_pending_from_python(coord.get());
        PyTensorFrontendScope scope(self, nullptr, 0, false);
        VarSlices slices(coords.size());
        for (size_t i = 0; i < coords.size(); i++) slices.slices[i].set_var(coords[i]->var);
        return to_py_object<VarHolder*>(new VarHolder(make_getitem(x, move(slices))));
    }
    if (!PyTuple_CheckExact(index)) return not_implemented();
    Py_ssize_t n = PyTuple_GET_SIZE(index);
    bool has_var = false;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* item = PyTuple_GET_ITEM(index, i);
        if (PySlice_Check(item)) {
            // `_plain_slice`: exact ints or None, nothing the full path
            // would convert first.
            auto* sl = (PySliceObject*)item;
            for (PyObject* part : {sl->start, sl->stop, sl->step})
                if (part != Py_None && !PyLong_CheckExact(part)) return not_implemented();
        } else if (plain_index_var(item)) {
            has_var = true;
        } else if (!(PyLong_CheckExact(item) || item == Py_None || item == Py_Ellipsis)) {
            return not_implemented();
        }
    }
    if (!has_var) return not_implemented();
    vector<unique_ptr<VarHolder>> holders;
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    VarSlices slices = from_py_object<VarSlices>(index, holders);
    return to_py_object<VarHolder*>(new VarHolder(make_getitem(x, move(slices))));
}
} // namespace

PyObject* jt_basic_getitem(PyObject* self, PyObject* index, bool gather) {
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)) return not_implemented();
    GET_RAW_PTR(VarHolder, self)->grad_input();
    if (gather && Py_TYPE(self) == &PyjtVarHolder.ht_type
            && (PyObject_TypeCheck(index, &PyjtVarHolder.ht_type) || PyTuple_CheckExact(index))) {
        PyObject* result = var_index_getitem(self, index);
        if (result != Py_NotImplemented) return result;
        Py_DECREF(result);
    }
    return fast_getitem(self, index);
}

namespace {
auto make_setitem_op = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
auto make_ternary_op = op_constructor<VarPtr, Var*, Var*, Var*>("ternary");
auto make_broadcast_to_op = op_constructor<VarPtr, Var*, NanoVector, NanoVector>("broadcast_to");

// An index `var_index_getitem` or the basic path would take as it is:
// ints, plain slices, None, Ellipsis and index Vars, alone or in a tuple.
bool settable_item(PyObject* item) {
    if (PyLong_CheckExact(item) || item == Py_None || item == Py_Ellipsis) return true;
    if (PySlice_Check(item)) {
        auto* sl = (PySliceObject*)item;
        for (PyObject* part : {sl->start, sl->stop, sl->step})
            if (part != Py_None && !PyLong_CheckExact(part)) return false;
        return true;
    }
    return plain_index_var(item);
}

bool exact_number(PyObject* value) {
    return PyLong_CheckExact(value) || PyFloat_CheckExact(value) || PyBool_Check(value);
}

// `x.assign(result)`, and `x` back to Python as the assignment returns it.
PyObject* assign_result(PyObject* self, VarPtr&& result) {
    unique_ptr<VarHolder> holder(new VarHolder(move(result)));
    // What returning the result to Python would have done with it.
    schedule_pending_from_python(holder.get());
    GET_RAW_PTR(VarHolder, self)->assign(holder.get());
    Py_INCREF(self);
    return self;
}
} // namespace

PyObject* jt_setitem(PyObject* self, PyObject* index, PyObject* value) {
    if (Py_TYPE(self) != &PyjtVarHolder.ht_type) return not_implemented();
    // Exact Vars only, for the value and a lone index: the bindings this
    // stands in for take their frontend type from a frontend tensor among
    // their direct arguments.
    bool value_var = Py_TYPE(value) == &PyjtVarHolder.ht_type;
    if (!value_var && !exact_number(value)) return not_implemented();
    if (kernel_op_registered("tensor.setitem")) return not_implemented();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    if (holder->var->dtype() == ns_complex64) return not_implemented();
    // `_acl_assignment_value` converts the value for an ACL target.
    {
        auto backend = query_dispatch_context({holder->var}).backend;
        if (backend == "acl" || backend == "acl_legacy") return not_implemented();
    }
    bool mask = false;
    if (PyObject_TypeCheck(index, &PyjtVarHolder.ht_type)) {
        NanoString dtype = GET_RAW_PTR(VarHolder, index)->var->dtype();
        if (dtype == ns_uint8 || Py_TYPE(index) != &PyjtVarHolder.ht_type) return not_implemented();
        mask = dtype == ns_bool;
        if (mask && (GET_RAW_PTR(VarHolder, index)->var->shape.size() == 0
                     || kernel_op_registered("tensor.where")))
            return not_implemented();
    } else if (PyTuple_CheckExact(index)) {
        Py_ssize_t n = PyTuple_GET_SIZE(index);
        for (Py_ssize_t i = 0; i < n; i++)
            if (!settable_item(PyTuple_GET_ITEM(index, i))) return not_implemented();
    } else if (!settable_item(index)) {
        return not_implemented();
    }

    PyTensorFrontendScope scope(self, nullptr, 0, false);
    if (mask) {
        Var* x = holder->var;
        Var* cond = GET_RAW_PTR(VarHolder, index)->var;
        if (cond->shape == x->shape) {
            // `x.assign(mask.ternary(jt.array(value).broadcast(x.shape), x))`,
            // and for a one-element Var value `jt.broadcast(value, x.shape)`.
            VarPtr filled;
            if (!value_var) {
                unique_ptr<VarHolder> number(jit_op_maker::array__(value));
                // Torch casts the assigned scalar to the destination dtype;
                // `ternary` would instead promote the whole tensor (int32 x
                // with 0.25 became float32). The Python path performs that
                // cast, so decline here and let it own the assignment.
                if (number->var->dtype() != x->dtype()) return not_implemented();
                filled = make_broadcast_to_op(number->var, x->shape, NanoVector());
            } else {
                auto* v = GET_RAW_PTR(VarHolder, value);
                if (v->var->shape.size() == 1 && v->var->shape[0] == 1)
                    filled = make_broadcast_to_op(v->grad_input(), x->shape, NanoVector());
            }
            if (filled) {
                Var* c = GET_RAW_PTR(VarHolder, index)->grad_input();
                return assign_result(self, make_ternary_op(c, filled.ptr, holder->grad_input()));
            }
        }
    }
    // `x.setitem(slices, value)` -- `var_setitem`, with a mask as its
    // `where()` coordinates -- through the generated binding.
    vector<unique_ptr<VarHolder>> holders;
    VarSlices slices;
    if (mask) {
        Var* cond = GET_RAW_PTR(VarHolder, index)->grad_input();
        {
            PyTensorFrontendScope where_scope(nullptr, &index, 1, false);
            for (auto& out : make_where(cond, ns_int64))
                holders.emplace_back(new VarHolder(move(out)));
        }
        for (auto& coord : holders) schedule_pending_from_python(coord.get());
        slices = VarSlices(holders.size());
        for (size_t i = 0; i < holders.size(); i++) slices.slices[i].set_var(holders[i]->var);
    } else {
        slices = from_py_object<VarSlices>(index, holders);
    }
    unique_ptr<VarHolder> number;
    VarHolder* y = from_py_object<VarHolder*>(value, number);
    return assign_result(self,
        make_setitem_op(holder->grad_input(), move(slices), y->grad_input(), ns_void));
}

PyObject* jt_concat(PyObject* tensors, int64 dim) {
    if (PyList_CheckExact(tensors) || PyTuple_CheckExact(tensors)) {
        Py_ssize_t n = PySequence_Fast_GET_SIZE(tensors);
        PyObject** items = PySequence_Fast_ITEMS(tensors);
        for (Py_ssize_t i = 0; i < n; i++)
            if (PyObject_TypeCheck(items[i], &PyjtVarHolder.ht_type))
                GET_RAW_PTR(VarHolder, items[i])->grad_input();
    }
    return fast_cat(tensors, dim);
}

PyObject* fast_clamp(PyObject* self, PyObject* min_v, PyObject* max_v) {
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)) return not_implemented();
    PyTypeObject* self_type = Py_TYPE(self);
    if (self_type != &PyjtVarHolder.ht_type
            && (!self_type->tp_dict
                || PyDict_GetItemString(self_type->tp_dict, "_frontend_backend") == nullptr))
        return not_implemented();
    if (!clamp_scalar(min_v) || !clamp_scalar(max_v)) return not_implemented();
    if (min_v == Py_None && max_v == Py_None) return not_implemented();
    // Read as the bindings `_clamp_cpu` calls would read it.
    Var* x = GET_RAW_PTR(VarHolder, self)->grad_input();
    if (x->num <= 0) return not_implemented();
    NanoString dtype = x->dtype();
    bool is_float = clamp_float_dtype(dtype);
    if (!is_float && !clamp_int_dtype(dtype)) return not_implemented();
    if (kernel_op_registered("clamp.scalar")) return not_implemented();

#if defined(IS_CUDA) && !defined(IS_COREX)
    // Eager single-kernel float4 CUDA clamp for materialized float32 tensors
    if (dtype == ns_float32 && (no_grad || x->is_stop_grad()) && !graph_capture_active()
            && accelerator_backend_id() == BackendId::Cuda
            && x->mem_ptr && x->is_finished() && x->allocator && x->allocator->is_cuda()
            && x->is_contiguous() && x->device_id >= 0) {
        int cflags = 0;
        double lo = 0.0, hi = 0.0;
        bool ok = true;
        if (min_v != Py_None) {
            lo = PyFloat_AsDouble(min_v);
            if (lo == -1.0 && PyErr_Occurred()) { PyErr_Clear(); ok = false; }
            cflags |= 1;
        }
        if (ok && max_v != Py_None) {
            hi = PyFloat_AsDouble(max_v);
            if (hi == -1.0 && PyErr_Occurred()) { PyErr_Clear(); ok = false; }
            cflags |= 2;
        }
        if (ok && !std::isnan(lo) && !std::isnan(hi)) {
            PyObject* eager = cuda_eager_unary(self, (int)FastUnaryOp::Clamp, lo, hi, cflags);
            if (eager != Py_None) return eager;
            Py_DECREF(eager);
        }
    }
#endif
    // Preserve the original subclass dispatch unless the finite CUDA scalar
    // lowering below can implement the whole call.
    auto finite_bound = [](PyObject* bound) {
        return bound == Py_None || PyLong_CheckExact(bound)
            || std::isfinite(PyFloat_AS_DOUBLE(bound));
    };
    const bool finite_cuda = is_float && no_grad && !amp_reg
        && construction_target_backend(x) == BackendId::Cuda
        && binary_dtype_infer(ns_maximum, dtype, dtype) == dtype
        && finite_bound(min_v) && finite_bound(max_v);
    if (!finite_cuda && self_type != &PyjtVarHolder.ht_type)
        return not_implemented();

    PyTensorFrontendScope scope(self, nullptr, 0, false);
    if (!is_float && PyLong_CheckExact(min_v) && PyLong_CheckExact(max_v)) {
        int ordered = PyObject_RichCompareBool(min_v, max_v, Py_LE);
        if (ordered < 0) { PyErr_Clear(); return not_implemented(); }
        if (ordered) {
            // The integer fast path: maximum then minimum at x's dtype.
            VarPtr low = clamp_bound(min_v, dtype);
            VarPtr high = clamp_bound(max_v, dtype);
            VarPtr result = make_clamp_binary(x, low.ptr, ns_maximum);
            result = make_clamp_binary(result.ptr, high.ptr, ns_minimum);
            return to_py_object<VarHolder*>(new VarHolder(move(result)));
        }
    }
    VarPtr value(x);
    VarPtr low, high;
    // Keep a finite scalar clamp in the elementwise CUDA group. The value
    // is the second argument so equality, including signed zero, keeps it.
    // A finite bound also lets minimum/maximum propagate a NaN from x.
    if (finite_cuda) {
        if (min_v != Py_None) {
            low = clamp_bound(min_v, dtype);
            value = make_clamp_binary(low.ptr, value.ptr, ns_maximum);
        }
        if (max_v != Py_None) {
            high = clamp_bound(max_v, dtype);
            value = make_clamp_binary(high.ptr, value.ptr, ns_minimum);
        }
        return to_py_object<VarHolder*>(new VarHolder(move(value)));
    }
    if (min_v != Py_None) low = clamp_prepare(value, min_v);
    if (max_v != Py_None) high = clamp_prepare(value, max_v);
    if (low) value = clamp_select(value.ptr, low.ptr, true);
    if (high) value = clamp_select(value.ptr, high.ptr, false);
    return to_py_object<VarHolder*>(new VarHolder(move(value)));
}

namespace {
// The (dims_mask, keepdims_mask) constructor: unlike `reduce(x, op, dims,
// keepdims)` it keeps a bool input's dtype for the logical reductions.
auto make_reduce_mask = op_constructor<VarPtr, Var*, NanoString, uint, uint>("reduce");
} // namespace

PyObject* logical_reduce(PyObject* self, PyObject* dims_obj, bool keepdims, bool is_and) {
    // Frontend tensors share the native payload. Infer their result type in
    // the same scope as the general reduction binding below.
    if (!PyObject_TypeCheck(self, &PyjtVarHolder.ht_type)) return not_implemented();
    // Read as the generated `any_` binding would read it.
    Var* x = GET_RAW_PTR(VarHolder, self)->grad_input();
    if (x->dtype() != ns_bool) return not_implemented();
    // The placement and precision the generated binding would build under.
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    // ROCm has no narrow atomics (cuda_atomic.h), and the other backends
    // have not been asked to reduce into a bool.
    BackendId backend = construction_target_backend(x);
    if (backend != BackendId::Cpu && backend != BackendId::Cuda) return not_implemented();
    // `any_` takes one int or a sequence of them; anything else is left to its
    // overload resolution, and an out-of-range dim to its error.
    NanoVector dims;
    if (PyLong_CheckExact(dims_obj)) {
        int overflow = 0;
        long long dim = PyLong_AsLongLongAndOverflow(dims_obj, &overflow);
        if (overflow || (dim == -1 && PyErr_Occurred())) {
            PyErr_Clear();
            return not_implemented();
        }
        dims.push_back(dim);
    } else if (Py_TYPE(dims_obj) == &PyjtNanoVector) {
        dims = from_py_object<NanoVector>(dims_obj);
    } else if (PyTuple_CheckExact(dims_obj) || PyList_CheckExact(dims_obj)) {
        Py_ssize_t n = PySequence_Fast_GET_SIZE(dims_obj);
        PyObject** items = PySequence_Fast_ITEMS(dims_obj);
        for (Py_ssize_t i = 0; i < n; i++)
            if (!PyLong_CheckExact(items[i])) return not_implemented();
        dims = from_py_object<NanoVector>(dims_obj);
    } else {
        return not_implemented();
    }
    // The mask `ReduceOp(x, op, dims, keepdims)` derives.
    int64 xdim = x->shape.size();
    uint reduce_mask = 0;
    if (!dims.size()) {
        reduce_mask = xdim >= 32 ? ~0u : (1u << xdim) - 1;
    } else {
        for (auto dim : dims) {
            if (dim < 0) dim += xdim;
            if (dim < 0 || dim >= xdim) return not_implemented();
            reduce_mask |= 1u << dim;
        }
    }
    VarPtr y = make_reduce_mask(x, is_and ? ns_logical_and : ns_logical_or,
                                reduce_mask, keepdims ? ~0u : 0u);
    return to_py_object<VarHolder*>(new VarHolder(move(y)));
}

namespace {
enum BinaryCode { B_ADD, B_RADD, B_SUB, B_RSUB, B_MUL, B_RMUL, B_TRUEDIV, B_RTRUEDIV, B_COUNT };
binaryfunc binary_slots[B_COUNT] = {};
bool binary_reflected[B_COUNT] = {};
PyObject* mark_cpu_like_fn = nullptr;
// Whether a scalar divisor widens the division, as `_true_division` does on
// every backend but ACL (which has no float64 arithmetic).
bool widen_division = false;
auto make_unary = op_constructor<VarPtr, Var*, NanoString>("unary");
auto make_array = op_constructor<VarPtr, const void*, NanoVector, NanoString>("array");
auto make_reshape = op_constructor<VarPtr, Var*, NanoVector>("reshape");
auto make_transpose = op_constructor<VarPtr, Var*, NanoVector>("transpose");

bool is_var(PyObject* value) {
    return PyObject_TypeCheck(value, &PyjtVarHolder.ht_type);
}

bool is_floating(NanoString dtype) {
    return dtype == ns_float16 || dtype == ns_bfloat16 || dtype == ns_float32
        || dtype == ns_float64;
}

bool is_uint(NanoString dtype) {
    return dtype == ns_uint8 || dtype == ns_uint16 || dtype == ns_uint32
        || dtype == ns_uint64;
}

PyObject* none() {
    Py_INCREF(Py_None);
    return Py_None;
}

// `_mark_cpu_like`: a result without an explicit placement may still have to
// inherit a CPU residency hint from an operand, which the Python side keeps.
PyObject* mark_like(PyObject* out, PyObject* a, PyObject* b) {
    if (!is_var(out) || GET_RAW_PTR(VarHolder, out)->var->placement.explicit_backend)
        return out;
    PyObjHolder owned(out);
    return PyObject_CallFunctionObjArgs(mark_cpu_like_fn, out, a, b, nullptr);
}

// The new holder as a frontend tensor of `self`'s kind.
PyObject* wrap_like(PyObject* self, VarHolder* holder) {
    unique_ptr<VarHolder> owned(holder);
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    return to_py_object<VarHolder*>(owned.release());
}
} // namespace

void compat_fast_bind_binary(PyObject* natives, PyObject* mark_cpu_like, bool widen_scalar_division) {
    widen_division = widen_scalar_division;
    if (!PyTuple_Check(natives) || PyTuple_GET_SIZE(natives) != B_COUNT)
        throw std::runtime_error("_compat_fast_bind_binary needs one native per operator");
    for (int i = 0; i < B_COUNT; i++) {
        PyObject* native = PyTuple_GET_ITEM(natives, i);
        binary_slots[i] = nullptr;
        if (!Py_IS_TYPE(native, &PyWrapperDescr_Type)) continue;
        auto* descr = (PyWrapperDescrObject*)native;
        const char* name = descr->d_base->name;
        binary_slots[i] = (binaryfunc)descr->d_wrapped;
        binary_reflected[i] = name[0] == '_' && name[1] == '_' && name[2] == 'r';
    }
    Py_XINCREF(mark_cpu_like);
    Py_XDECREF(mark_cpu_like_fn);
    mark_cpu_like_fn = mark_cpu_like;
}

namespace {
// `_true_division` for a floating tensor over a Python float, op for op: the
// quotient is taken in float32 for half precision and float64 for float32 --
// the divisor a 0-d array of that dtype -- and cast back. In Python it built
// those three operators through a `result_type`, two dtype promotions and
// three install-context lookups, 21 us a call; every diffusers ResnetBlock2D
// ends in one (`/ self.output_scale_factor`), 45 a DDPM UNet forward.
PyObject* scalar_division(PyObject* self, PyObject* other, NanoString own) {
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    Var* x = GET_RAW_PTR(VarHolder, self)->var;
    TensorPlacementScope placement_scope(
        x->placement.explicit_backend ? x->placement : current_tensor_placement());
    PyObject* out;
    if (own == ns_float64) {
        out = binary_slots[B_TRUEDIV](self, other);
    } else {
        // float32 divides in float32: that is what torch does with a Python
        // float, measured -- `x / 0.28209479177387814` over 20000 float32 `x`
        // matches `x / float32(scale)` bit for bit, and differs from a float64
        // route on 12615 of them. Only half precision widens, to its float32
        // opmath. The float64 route this replaces was also the largest single
        // excess of the elementwise class on a 1/64-rate double part.
        const bool widen = own != ns_float32;
        double value = PyFloat_AS_DOUBLE(other);
        float narrow = (float)value;
        PyObjHolder a;
        PyObject* left = self;
        if (widen) {
            a.assign(wrap_like(self, new VarHolder(make_unary(x, ns_float32))));
            left = a.obj;
        }
        PyObjHolder b(wrap_like(self, new VarHolder(make_array(
            (const void*)&narrow, {}, ns_float32))));
        // This is a Python literal, not a trainable tensor operand. Native
        // floating ArrayOp defaults must not create a new autograd leaf.
        GET_RAW_PTR(VarHolder, b.obj)->stop_grad();
        out = binary_slots[B_TRUEDIV](left, b.obj);
    }
    if (!out || out == Py_NotImplemented || !is_var(out)) return out;
    Var* result = GET_RAW_PTR(VarHolder, out)->var;
    if (result->dtype() != own) {
        PyObjHolder uncast(out);
        out = wrap_like(self, new VarHolder(make_unary(result, own)));
    }
    return mark_like(out, self, other);
}
} // namespace

PyObject* fast_binary(PyObject* self, PyObject* other, int code) {
    if (code < 0 || code >= B_COUNT || !binary_slots[code] || !mark_cpu_like_fn
            || !is_var(self))
        return none();
    NanoString own = GET_RAW_PTR(VarHolder, self)->var->dtype();
    bool division = code >= B_TRUEDIV;
    bool scalar = false;
    if (is_var(other)) {
        Var* sv = GET_RAW_PTR(VarHolder, self)->var;
        Var* ov = GET_RAW_PTR(VarHolder, other)->var;
        if (ov->dtype() != own) return none();
        if (division ? !(is_floating(own) || own.is_complex()) : is_uint(own)) return none();
        // Algebraic identity: adding a length-1 IndexOp (always [0], e.g.
        // `torch.arange(1, device=dev) + cumulative_length` in StaticCache)
        // to an integer tensor of identical shape (1,) and backend is a no-op
        // clone that avoids launching two scalar kernels per layer.
        if ((code == B_ADD || code == B_RADD) && no_grad
                && own.is_int() && own != ns_bool
                && sv->shape.size() == 1 && sv->num == 1
                && ov->shape.size() == 1 && ov->num == 1
                && construction_target_backend(sv) == construction_target_backend(ov)) {
            auto is_zero_index1 = [](Var* v) {
                if (v->is_finished()) return false;
                Op* p = v->input();
                return p && p->is_op(op_ids::index());
            };
            Var* keep = nullptr;
            if (is_zero_index1(sv)) keep = ov;
            else if (is_zero_index1(ov)) keep = sv;
            if (keep) {
                static auto make_copy_op = op_constructor<VarPtr, Var*>("copy");
                VarPtr copied = make_copy_op(keep);
                copied->set_stop_grad();
                PyObject* out = wrap_like(self, new VarHolder(copied.ptr));
                return mark_like(out, self, other);
            }
        }
    } else if (division) {
        // A float divisor of a floating tensor, built as `_true_division`
        // builds it; anything else -- an int, a reflected division -- stays
        // there.
        if (code != B_TRUEDIV || !widen_division || !PyFloat_CheckExact(other)
                || !is_floating(own))
            return none();
        return scalar_division(self, other, own);
    } else if (PyFloat_CheckExact(other)) {
        if (!is_floating(own)) return none();
        scalar = true;
    } else if (PyLong_CheckExact(other)) {
        if (!is_floating(own) && !(own.is_int() && !is_uint(own) && own != ns_bool)
                && own != ns_uint8)
            return none();
        scalar = true;
    } else {
        return none();
    }
    PyObject* out = binary_reflected[code]
        ? binary_slots[code](other, self) : binary_slots[code](self, other);
    if (!out || out == Py_NotImplemented || !is_var(out)) return out;
    if (scalar) {
        // A scalar of these kinds leaves the tensor's dtype, as torch promotes.
        Var* result = GET_RAW_PTR(VarHolder, out)->var;
        if (result->dtype() != own) {
            PyObjHolder uncast(out);
            out = wrap_like(self, new VarHolder(make_unary(result, own)));
        }
    }
    return mark_like(out, self, other);
}

namespace {

PyObject* eager_rope_provider = nullptr;
PyObject* eager_rope_supports = nullptr;
PyObject* eager_rope_source = nullptr;

#if PY_VERSION_HEX >= 0x03090000
PyObject* eager_autocast_order = nullptr;
uint64 eager_binding_thread = 0;
PyObject* eager_binary_fallback[6] = {};
PyObject* eager_getitem_fallback = nullptr;
PyObject* eager_mean_fallback = nullptr;
bool eager_mean_checked = false;
PyObject* eager_graph_replay_state = nullptr;
PyObject* eager_core_dict = nullptr;
PyObject* eager_orig_fast_getitem = nullptr;
PyObject* stack_attr_key = nullptr;
PyObject* fast_getitem_key = nullptr;
PyObject* ext_mutable_key = nullptr;
PyObject* cat_dim_key = nullptr;
PyObject* rotate_half_key = nullptr;
PyObject* rope_sin_key = nullptr;
PyObject* add_offers[2] = {};
PyObject* mul_offers[5] = {};
auto make_eager_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");

inline void install_eager_mean_if_ready();

void replace_reference(PyObject*& slot, PyObject* value) {
    Py_INCREF(value);
    Py_XDECREF(slot);
    slot = value;
}

bool eager_cuda_arithmetic(PyObject* autocast_order, uint64 thread) {
    return no_grad && !keep_graph && !amp_reg
        && PyThreadState_GetID(PyThreadState_Get()) == thread
        && !PyList_GET_SIZE(autocast_order)
        && runtime_use_cuda() && accelerator_backend_id() == BackendId::Cuda;
}

PyObject* arithmetic_offer(PyObject* tensor, PyObject* key) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    return dict && *dict ? PyDict_GetItem(*dict, key) : nullptr;
}

inline bool has_any_offer(PyObject* tensor, PyObject* const* keys, size_t count) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    if (!dict || !*dict) return false;
    PyObject* d = *dict;
    Py_ssize_t sz = PyDict_GET_SIZE(d);
    if (sz == 0) return false;
    if (sz == 1 && ext_mutable_key && PyDict_GetItem(d, ext_mutable_key) != nullptr)
        return false;
    for (size_t i = 0; i < count; ++i)
        if (PyDict_GetItem(d, keys[i]) != nullptr) return true;
    return false;
}

bool same_cuda_placement(const Var* a, const Var* b) {
    return a->placement.explicit_backend && b->placement.explicit_backend
        && a->placement.device.backend == BackendId::Cuda
        && b->placement.device.backend == BackendId::Cuda
        && a->device_id == b->device_id;
}

PyObject* eager_rope_add(PyObject* product, PyObject* tag, const Var* like) {
    if (!eager_rope_provider || !PyTuple_CheckExact(tag) || PyTuple_GET_SIZE(tag) != 2)
        return none();
    PyObject* source = PyTuple_GET_ITEM(tag, 0);
    PyObject* sine = PyTuple_GET_ITEM(tag, 1);
    if (!is_var(source) || !is_var(sine)
            || !same_cuda_placement(like, GET_RAW_PTR(VarHolder, source)->var)
            || !same_cuda_placement(like, GET_RAW_PTR(VarHolder, sine)->var))
        return none();
    Py_INCREF(tag);
    PyObjHolder hold(tag);
    PyObject* cosine = neox_rope_cosine(product, source);
    if (!cosine || cosine == Py_None) return cosine;
    PyObjHolder factor(cosine);
    if (!same_cuda_placement(like, GET_RAW_PTR(VarHolder, cosine)->var)
            || !kernel_is_sole_cuda_provider("nn.neox_rope.inference",
                                            eager_rope_provider, eager_rope_supports))
        return none();
    return neox_rope(source, cosine, sine, eager_rope_source);
}

PyObject* eager_rotate_half(PyObject* like, Var* source) {
    const auto dtype = source->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16)
        return not_implemented();
    if (source->num <= 0 || source->num > std::numeric_limits<int>::max()
            || !can_read_original_storage(source) || !concat_selector_unchanged())
        return not_implemented();
    const auto ambient = frontend_placement_request();
    if ((ambient.explicit_backend && ambient != source->placement)
            || (source->device_id >= 0 && source->device_id != current_device()))
        return not_implemented();
    static const auto& code = code_source_token("", R"(
    __global__ static void rotate_halves(const in0_type* input, out0_type* out,
            long long count, int h, int s, int width, longlong3 strides) {
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
                i += (long long)gridDim.x * blockDim.x) {
            const int d = i % width;
            const long long row = i / width;
            const long long start = row / (h * s) * strides.x
                + row / s % h * strides.y + row % s * strides.z;
            const int half = width / 2;
            out[i] = d < half ? out0_type(-float(input[start + d + half]))
                               : input[start + d - half];
        }
    }
    const int blocks = std::min<int64_t>((out0->num + 255) / 256, 65535);
    rotate_halves<<<blocks, 256>>>(in0_p, out0_p, out0->num, in0_shape1, in0_shape2,
        in0_shape3, make_longlong3(in0->storage_stride(0), in0->storage_stride(1),
                                   in0->storage_stride(2)));
    CHECK(cudaGetLastError() == cudaSuccess);
    )");
    PyTensorFrontendScope scope(like);
    PyObjHolder original(to_py_object<VarHolder*>(new VarHolder(source)));
    PyObjHolder rotated(to_py_object<VarHolder*>(new VarHolder(
        make_strided_code(source->shape, dtype, {source}, &code, {}, "cuda", true))));
    if (PyObject_SetAttr(rotated.obj, rotate_half_key, original.obj) < 0) return nullptr;
    return rotated.release();
}

template <int Code>
PyObject* eager_binary_method(PyObject* self, PyObject* other) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
    if (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && Py_TYPE(self)->tp_getattro == PyObject_GenericGetAttr
            && eager_cuda_arithmetic(eager_autocast_order, eager_binding_thread)) {
        if (Py_TYPE(other) == Py_TYPE(self)) {
            try {
#if defined(IS_CUDA) && !defined(IS_COREX)
                if ((Code == B_ADD || Code == B_RADD || Code == B_SUB || Code == B_RSUB)
                        && auto_flush_ops > 0
                        && !graph_capture_active() && !state_capture_active()
                        && async_exec_inflight.load(std::memory_order_acquire) == 0) {
                    PyObject* to_flush = nullptr;
                    {
                        GraphEntryScope entry{true};
                        Var* a = GET_RAW_PTR(VarHolder, self)->var;
                        Var* b = GET_RAW_PTR(VarHolder, other)->var;
                        if (a->num == 1 && b->num == 1 && same_cuda_placement(a, b)) {
                            auto is_pending_reduction = [](Var* v) {
                                static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
                                static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
                                while (v && !v->is_finished()) {
                                    Op* op = v->input();
                                    if (!op || op->_inputs.empty()) return false;
                                    if ((has_op("reshape") && op->is_op(reshape_id))
                                            || (has_op("clone") && op->is_op(clone_id))) {
                                        v = op->inputs().front();
                                        continue;
                                    }
                                    if (op->is_op(op_ids::code()) || op->is_op(op_ids::reduce())) {
                                        Var* in0 = op->inputs().front();
                                        return in0 && in0->num >= (1 << 14);
                                    }
                                    return false;
                                }
                                return false;
                            };
                            if (is_pending_reduction(b)) to_flush = other;
                            else if (is_pending_reduction(a)) to_flush = self;
                        }
                    }
                    if (to_flush)
                        GET_RAW_PTR(VarHolder, to_flush)->sync(false, false);
                }
#endif
                GraphEntryScope entry{true};
                Var* a = GET_RAW_PTR(VarHolder, self)->var;
                Var* b = GET_RAW_PTR(VarHolder, other)->var;
                const auto dtype = a->dtype();
                bool plain = dtype == b->dtype() && is_floating(dtype)
                    && same_cuda_placement(a, b);
                if (Code == B_ADD || Code == B_RADD) {
                    PyObject* left = arithmetic_offer(self, rope_sin_key);
                    PyObject* right = arithmetic_offer(other, rope_sin_key);
                    if (plain && bool(left) != bool(right)) {
                        PyObject* fused = left ? eager_rope_add(other, left, a)
                                               : eager_rope_add(self, right, a);
                        if (!fused || fused != Py_None) return fused;
                        Py_DECREF(fused);
                    }
                    plain = plain && !has_any_offer(self, add_offers, 2)
                        && !has_any_offer(other, add_offers, 2);
                }
                if (Code == B_MUL || Code == B_RMUL) {
                    // The fallback can distribute multiplication over a pending
                    // addition behind a rank-three FP32 slice.
                    if (dtype == ns_float32 && ((a->shape.size() == 3 && !a->is_contiguous())
                            || (b->shape.size() == 3 && !b->is_contiguous()))) plain = false;
                    plain = plain && !has_any_offer(self, mul_offers, 5)
                        && !has_any_offer(other, mul_offers, 5);
                }
                if (plain) {
                    const NanoString op = Code < B_SUB ? ns_add
                        : Code < B_MUL ? ns_subtract : ns_multiply;
                    // The reflected methods select the other operand as the left
                    // input while keeping the original frontend scope.
                    if (Code % 2) std::swap(a, b);
                    const bool no_outer_placement = !frontend_placement_request().explicit_backend;
#if defined(IS_CUDA) && !defined(IS_COREX)
                    const bool same_or_scalar1 = (a->shape == b->shape)
                        || (a->num == 1 && b->num == 1);
                    if (dtype == ns_float32 && a->num > 0 && same_or_scalar1
                            && runtime_flag_cuda_kernel_math() == "strict") {
                        const auto eager_op = Code < B_SUB ? FastBinaryOp::Add
                            : Code < B_MUL ? FastBinaryOp::Sub : FastBinaryOp::Mul;
                        const NanoVector& out_shape = (a->shape.size() >= b->shape.size())
                            ? a->shape : b->shape;
#if !defined(_WIN32)
                        if ((Code == B_MUL || Code == B_RMUL) && a->shape == b->shape
                                && (a->is_finished() != b->is_finished())
                                && FastMeanNvrtc::instance().available) {
                            Var* pending_s = a->is_finished() ? b : a;
                            Var* ready_u = a->is_finished() ? a : b;
                            Op* sop = pending_s->input();
                            static const auto fast_silu_id = get_op_id("fast_silu");
                            if (sop && sop->is_op(fast_silu_id) && sop->_inputs.size() == 1) {
                                Var* gate_v = sop->input(0);
                                if (gate_v && gate_v->is_finished() && gate_v->dtype() == ns_float32
                                        && gate_v->shape == ready_u->shape
                                        && same_cuda_placement(gate_v, ready_u)) {
                                    Var* sg_in[] = {gate_v, ready_u};
                                    if (auto out = try_eager_cuda_code(out_shape, dtype, sg_in, 2,
                                            {run_eager_swiglu_f32, 0, 0}, "cuda_eager_swiglu")) {
                                        if (no_outer_placement)
                                            return make_py_var_typed(Py_TYPE(self), move(out), false);
                                        PyObject* operands[] = {self, other};
                                        PyTensorFrontendScope scope(nullptr, operands, 2, false);
                                        return to_py_object<VarHolder*>(new VarHolder(move(out)));
                                    }
                                }
                            }
                        }
#endif
                        // If both are 1-element scalars and one side is a pending
                        // host constant (e.g. `torch.zeros((1,))`), materialize the
                        // 4-byte constant eagerly on GPU so accumulator chains run
                        // directly without compiling an N-step fused graph.
                        VarPtr const_buf;
                        if (a->num == 1 && b->num == 1 && (a->is_finished() != b->is_finished())
                                && !save_mem && !profiler_enable
                                && !graph_capture_active() && !state_capture_active()
                                && async_exec_inflight.load(std::memory_order_acquire) == 0
                                && a->device_id >= 0 && a->device_id < 64
                                && a->device_id == current_device()) {
                            Var* pending_v = a->is_finished() ? b : a;
                            float cval = 0.0f;
                            if (extract_pending_host_f32(pending_v, cval)) {
                                FastEagerCudaScope scope(a->device_id, true);
                                const_buf = alloc_cuda_var(pending_v->shape, ns_float32,
                                    a->device_id, pending_v->shape.size() == 0);
                                uint32_t raw_u32 = 0;
                                std::memcpy(&raw_u32, &cval, sizeof(raw_u32));
                                cuda_tier0_fill_scalar(const_buf->mem_ptr, 4,
                                    static_cast<uint64_t>(raw_u32), 1);
                                if (pending_v == a) a = const_buf.ptr;
                                else b = const_buf.ptr;
                            }
                        }
                        Var* inputs[] = {a, b};
                        if (auto out = try_eager_cuda_code(out_shape, dtype, inputs, 2,
                                {run_eager_binary, static_cast<int>(eager_op)}, "cuda_eager_binary")) {
                            if (no_outer_placement)
                                return make_py_var_typed(Py_TYPE(self), move(out), false);
                            PyObject* operands[] = {self, other};
                            PyTensorFrontendScope scope(nullptr, operands, 2, false);
                            return to_py_object<VarHolder*>(new VarHolder(move(out)));
                        }
                    }
#endif
                    PyObjHolder result;
                    if (no_outer_placement) {
                        TensorPlacementScope placement_scope(a->placement);
                        result.assign(make_py_var_typed(
                            Py_TYPE(self), make_eager_binary(a, b, op), true));
                    } else {
                        PyObject* operands[] = {self, other};
                        PyTensorFrontendScope scope(nullptr, operands, 2, false);
                        result.assign(to_py_object<VarHolder*>(
                            new VarHolder(make_eager_binary(a, b, op))));
                    }
                    if (!result.obj) return nullptr;
                    if (Code == B_MUL || Code == B_RMUL) {
                        PyObject* first = Code % 2 ? other : self;
                        PyObject* second = Code % 2 ? self : other;
                        PyObject* src = arithmetic_offer(first, rotate_half_key);
                        if (!src) {
                            src = arithmetic_offer(second, rotate_half_key);
                            second = first;
                        }
                        if (src) {
                            PyObjHolder offer(PyTuple_Pack(2, src, second));
                            if (PyObject_SetAttr(result.obj, rope_sin_key, offer.obj) < 0) return nullptr;
                        }
                    }
                    return result.release();
                }
            } catch (const std::exception& error) {
                if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                return nullptr;
            }
        } else if (PyFloat_CheckExact(other) || PyLong_CheckExact(other)) {
            double val = PyFloat_CheckExact(other)
                ? PyFloat_AS_DOUBLE(other)
                : PyLong_AsDouble(other);
            if (val == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
            } else if (!((Code == B_ADD || Code == B_RADD) && val == 1.0)) {
                try {
                    GraphEntryScope entry{true};
                    Var* a = GET_RAW_PTR(VarHolder, self)->var;
                    const auto dtype = a->dtype();
                    bool plain = (dtype == ns_float32 || dtype == ns_float64)
                        && a->placement.explicit_backend
                        && a->placement.device.backend == BackendId::Cuda;
                    if (plain && (Code == B_ADD || Code == B_RADD)) {
                        plain = !has_any_offer(self, add_offers, 2);
                    }
                    if (plain && (Code == B_MUL || Code == B_RMUL)) {
                        plain = !has_any_offer(self, mul_offers, 5);
                    }
                    if (plain) {
                        const NanoString op = Code < B_SUB ? ns_add
                            : Code < B_MUL ? ns_subtract : ns_multiply;
                        if (!frontend_placement_request().explicit_backend) {
                            TensorPlacementScope placement_scope(a->placement);
                            VarPtr scalar;
                            if (dtype == ns_float32) {
                                float fval = static_cast<float>(val);
                                scalar = make_array(static_cast<const void*>(&fval), {}, ns_float32);
                            } else {
                                scalar = make_array(static_cast<const void*>(&val), {}, ns_float64);
                            }
                            scalar->set_stop_grad();
                            Var* lhs = a;
                            Var* rhs = scalar.ptr;
                            if (Code % 2) std::swap(lhs, rhs);
                            return make_py_var_typed(
                                Py_TYPE(self), make_eager_binary(lhs, rhs, op), true);
                        }
                        PyTensorFrontendScope scope(self, nullptr, 0, false);
                        VarPtr scalar;
                        if (dtype == ns_float32) {
                            float fval = static_cast<float>(val);
                            scalar = make_array(static_cast<const void*>(&fval), {}, ns_float32);
                        } else {
                            scalar = make_array(static_cast<const void*>(&val), {}, ns_float64);
                        }
                        scalar->set_stop_grad();
                        Var* lhs = a;
                        Var* rhs = scalar.ptr;
                        if (Code % 2) std::swap(lhs, rhs);
                        return to_py_object<VarHolder*>(
                            new VarHolder(make_eager_binary(lhs, rhs, op)));
                    }
                } catch (const std::exception& error) {
                    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                    return nullptr;
                }
            }
        }
    }
    return PyObject_CallFunctionObjArgs(eager_binary_fallback[Code], self, other, nullptr);
}

template <int Code>
PyObject* eager_binary_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (n == 1 && !keywords) return eager_binary_method<Code>(self, args[0]);
    // The explicit methods also accept other=, as do the Python handlers.
    try {
        PyObjHolder method(PyMethod_New(eager_binary_fallback[Code], self));
        return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}

struct EagerCatState {
    PyObject* values;
};

int eager_cat_traverse(PyObject* owner, visitproc visit, void* arg) {
    auto* state = static_cast<EagerCatState*>(PyModule_GetState(owner));
    if (state) Py_VISIT(state->values);
    return 0;
}

int eager_cat_clear(PyObject* owner) {
    auto* state = static_cast<EagerCatState*>(PyModule_GetState(owner));
    if (state) Py_CLEAR(state->values);
    return 0;
}

void eager_cat_free(void* owner) {
    eager_cat_clear(static_cast<PyObject*>(owner));
}

static PyModuleDef eager_cat_owner_definition = {
    PyModuleDef_HEAD_INIT, "_jittor_eager_cat_binding", nullptr,
    sizeof(EagerCatState), nullptr, nullptr,
    eager_cat_traverse, eager_cat_clear, eager_cat_free,
};

PyObject* eager_cat(PyObject* owner, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    // The function owns this private module for the entire call, including
    // callbacks and GIL release. Its native state cannot be changed by edits
    // to a module dictionary, so checks/refcounts belong at binding time.
    auto* binding = static_cast<EagerCatState*>(PyModule_GetState(owner));
    if (!binding || !binding->values) {
        PyErr_SetString(PyExc_RuntimeError, "native cat binding state was cleared");
        return nullptr;
    }
    PyObject* state = binding->values;
    PyObject* fallback = PyTuple_GET_ITEM(state, 2);
    uint64 binding_thread = PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(state, 3));
    if (PyErr_Occurred()) return nullptr;
    PyObject* dim = nullptr;
    if (!keywords && n == 2) dim = args[1];
    if (n == 1 && keywords && PyTuple_GET_SIZE(keywords) == 1
            && PyTuple_GET_ITEM(keywords, 0) == cat_dim_key) dim = args[1];
    if (((n == 1 && !keywords) || (dim && PyLong_CheckExact(dim)))
            && eager_cuda_arithmetic(PyTuple_GET_ITEM(state, 1),
                                     binding_thread)) {
        PyObject* tensors = args[0];
        if (PyTuple_CheckExact(tensors) || PyList_CheckExact(tensors)) {
            auto* type = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(state, 0));
            int overflow = 0;
            int64 axis = dim ? PyLong_AsLongLongAndOverflow(dim, &overflow) : 0;
            if (!overflow) {
                try {
                    GraphEntryScope entry{true};
                    const Py_ssize_t count = PySequence_Fast_GET_SIZE(tensors);
                    auto** items = PySequence_Fast_ITEMS(tensors);
                    bool plain = count >= 2 && count <= 64
                        && !kernel_op_registered("tensor.concat");
                    for (Py_ssize_t i = 0; plain && i < count; ++i) {
                        if (Py_TYPE(items[i]) != type) {
                            plain = false;
                            break;
                        }
                        plain = same_cuda_placement(GET_RAW_PTR(VarHolder, items[0])->var,
                                                   GET_RAW_PTR(VarHolder, items[i])->var);
                    }
                    if (plain) {
                        Var* source = nullptr;
                        if (count == 2 && (axis == -1 || axis == 3)) {
                            Var* negative = GET_RAW_PTR(VarHolder, items[0])->var;
                            Var* positive = GET_RAW_PTR(VarHolder, items[1])->var;
                            if (can_read_original_storage(negative) && can_read_original_storage(positive))
                                source = matching_rotate_half_source(negative, positive, 3);
                            if (source && (source->dtype() != negative->dtype()
                                    || source->dtype() != positive->dtype()
                                    || !same_cuda_placement(source, positive)))
                                source = nullptr;
                        }
                        PyObject* result = source ? eager_rotate_half(items[1], source)
                                                  : fast_cat(tensors, axis);
                        if (!result) return nullptr;
                        PyObjHolder out(result);
                        if (result != Py_NotImplemented) return out.release();
                    }
                } catch (const std::exception& error) {
                    if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
                    return nullptr;
                }
            }
        }
    }
    return PyObject_Vectorcall(fallback, args, size_t(n), keywords);
}

bool graph_replay_stack_active() {
    if (!eager_graph_replay_state) return false;
    PyObject* stack = PyObject_GetAttr(eager_graph_replay_state, stack_attr_key);
    if (!stack) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
            // Cache empty tuple on this thread's local state to avoid repeated
            // AttributeError allocations on subsequent calls.
            PyObjHolder empty_tuple(PyTuple_New(0));
            if (empty_tuple.obj) {
                if (PyObject_SetAttr(eager_graph_replay_state, stack_attr_key, empty_tuple.obj) < 0)
                    PyErr_Clear();
            } else {
                PyErr_Clear();
            }
            return false;
        }
        PyErr_Clear();
        return true;
    }
    bool active = PyTuple_Check(stack) ? (PyTuple_GET_SIZE(stack) > 0) : (PyObject_IsTrue(stack) != 0);
    Py_DECREF(stack);
    return active;
}

// The Tensor type owns the module; this index borrows its reference. Keeping
// references in C-owned, GC-visible module state allows fallback -> type cycles
// to be collected and prevents Python dictionary edits from injecting delegates.
struct EagerCopyState {
    PyObject* tensor_type;
    PyObject* fallback;
};
std::unordered_map<PyTypeObject*, PyObject*> eager_copy_owners;

int eager_copy_traverse(PyObject* owner, visitproc visit, void* arg) {
    auto* state = static_cast<EagerCopyState*>(PyModule_GetState(owner));
    if (state) {
        Py_VISIT(state->tensor_type);
        Py_VISIT(state->fallback);
    }
    return 0;
}

int eager_copy_clear(PyObject* owner) {
    auto* state = static_cast<EagerCopyState*>(PyModule_GetState(owner));
    if (state) {
        auto found = eager_copy_owners.find(reinterpret_cast<PyTypeObject*>(state->tensor_type));
        if (found != eager_copy_owners.end() && found->second == owner)
            eager_copy_owners.erase(found);
        Py_CLEAR(state->tensor_type);
        Py_CLEAR(state->fallback);
    }
    return 0;
}

void eager_copy_free(void* owner) {
    eager_copy_clear(static_cast<PyObject*>(owner));
}

static PyModuleDef eager_copy_owner_definition = {
    PyModuleDef_HEAD_INIT, "_jittor_eager_copy_binding", nullptr,
    sizeof(EagerCopyState), nullptr, nullptr,
    eager_copy_traverse, eager_copy_clear, eager_copy_free,
};

PyObject* eager_copy_call(PyObject* self, PyTypeObject* defining_class,
                          PyObject* const* args, size_t n, PyObject* keywords) {
    auto found = eager_copy_owners.find(defining_class);
    if (found == eager_copy_owners.end()) {
        PyErr_SetString(PyExc_RuntimeError, "native copy binding state was cleared");
        return nullptr;
    }
    Py_INCREF(found->second);
    PyObjHolder owner(found->second);
    auto* state = static_cast<EagerCopyState*>(PyModule_GetState(owner.obj));
    // Pin this call's delegate before any callback or reentrant installation.
    Py_INCREF(state->fallback);
    PyObjHolder fallback(state->fallback);
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
    if (n == 1 && !keywords && no_grad
            && Py_TYPE(self) == defining_class
            && !graph_replay_stack_active()) {
        try {
            GraphEntryScope entry{true};
            if (cuda_fast_copy_impl(self, args[0])) {
                Py_INCREF(self);
                return self;
            }
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    PyObjHolder method(PyMethod_New(fallback.obj, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
// Match a pending 1-op or 2-op float32 scalar affine chain on a finished
// contiguous CUDA tensor (e.g. `src * a + b`, `src * a`, `src + b`, `b - src * a`).
bool match_pending_affine_f32(Var* y, Var*& out_src, float& out_a, float& out_b, int& out_mode, int dev_id) {
    if (!y || y->is_finished() || y->dtype() != ns_float32) return false;
    Op* op1 = y->input();
    if (!op1 || !op1->is_op(op_ids::binary()) || op1->_inputs.size() != 2) return false;
    NanoString ns1 = op1->ns;
    if (ns1 != ns_add && ns1 != ns_subtract && ns1 != ns_multiply) return false;
    Var* in0 = op1->input(0);
    Var* in1 = op1->input(1);
    if (!in0 || !in1) return false;

    float s1 = 0.0f;
    bool lhs_scalar = false;
    Var* main1 = nullptr;
    if (!in1->is_finished() && extract_pending_host_f32(in1, s1)) {
        main1 = in0;
        lhs_scalar = false;
    } else if (!in0->is_finished() && extract_pending_host_f32(in0, s1)) {
        main1 = in1;
        lhs_scalar = true;
    } else {
        return false;
    }

    auto is_ready_src = [&](Var* v) {
        return v && v->is_finished() && v->mem_ptr && v->allocator && v->allocator->is_cuda()
            && v->is_contiguous() && v->dtype() == ns_float32 && v->shape == y->shape
            && v->device_id == dev_id && !v->flag(VarFlags::_kept)
            && !v->flag(VarFlags::_execution_failed);
    };

    if (is_ready_src(main1)) {
        out_src = main1;
        if (ns1 == ns_multiply) {
            out_a = s1; out_b = 0.0f; out_mode = 3;
        } else if (ns1 == ns_add) {
            out_a = 1.0f; out_b = s1; out_mode = 4;
        } else {
            out_a = 1.0f; out_b = s1; out_mode = lhs_scalar ? 6 : 5;
        }
        return true;
    }

    // 2-op chain: (src * a) +/- b or b +/- (src * a)
    if ((ns1 == ns_add || ns1 == ns_subtract) && !main1->is_finished()
            && !main1->holder && !main1->share_src && !main1->share_next
            && main1->_outputs.size() == 1
            && main1->shape == y->shape && main1->dtype() == ns_float32) {
        Op* op0 = main1->input();
        if (op0 && op0->is_op(op_ids::binary()) && op0->ns == ns_multiply && op0->_inputs.size() == 2) {
            Var* m0 = op0->input(0);
            Var* m1 = op0->input(1);
            float s0 = 0.0f;
            Var* src_cand = nullptr;
            if (m1 && !m1->is_finished() && extract_pending_host_f32(m1, s0)) {
                src_cand = m0;
            } else if (m0 && !m0->is_finished() && extract_pending_host_f32(m0, s0)) {
                src_cand = m1;
            }
            if (is_ready_src(src_cand)) {
                out_src = src_cand;
                out_a = s0;
                out_b = s1;
                if (ns1 == ns_add) out_mode = 0;
                else out_mode = lhs_scalar ? 2 : 1;
                return true;
            }
        }
    }
    return false;
}
#endif

PyObject* eager_mean_call(PyObject* self, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    if (n == 0 && !keywords
            && Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && Py_TYPE(self)->tp_getattro == PyObject_GenericGetAttr
            && eager_cuda_arithmetic(eager_autocast_order, eager_binding_thread)
            && !save_mem && !profiler_enable
            && !graph_capture_active() && !state_capture_active()
            && async_exec_inflight.load(std::memory_order_acquire) == 0
            && step_trace_mode.load(std::memory_order_relaxed) == 0
            && runtime_flag_cuda_kernel_math() == "strict") {
        try {
            GraphEntryScope entry{true};
            auto* holder = GET_RAW_PTR(VarHolder, self);
            Var* v = holder->var;
            const int cur_dev = current_device();
            if (v->dtype() == ns_float32 && v->num > 0
                    && v->placement.explicit_backend
                    && v->placement.device.backend == BackendId::Cuda
                    && v->device_id == cur_dev && cur_dev >= 0 && cur_dev < 64
                    && !v->flag(VarFlags::_kept) && !v->flag(VarFlags::_execution_failed)
                    && !frontend_placement_request().explicit_backend) {
                bool force_cpu = false;
                PyObject** dict_ptr = _PyObject_GetDictPtr(self);
                if (dict_ptr && *dict_ptr && PyDict_GET_SIZE(*dict_ptr) > 0) {
                    static PyObject* k_fc = PyUnicode_InternFromString("_jittor_torch_force_cpu");
                    PyObject* fc = PyDict_GetItem(*dict_ptr, k_fc);
                    if (fc && fc != Py_False) force_cpu = true;
                }
                if (!force_cpu && v->is_finished() && v->mem_ptr && v->allocator
                        && v->allocator->is_cuda() && v->is_contiguous()
                        && (!holder->view || v->storage_offset_bytes == 0)) {
                    FastEagerCudaScope scope(cur_dev, true);
                    VarPtr out_mean = alloc_cuda_var({}, ns_float32, cur_dev, true);
                    if (FastMeanNvrtc::instance().launch_mean(
                            static_cast<const float*>(v->mem_ptr),
                            static_cast<float*>(out_mean->mem_ptr),
                            v->num, cur_dev)) {
                        return make_py_var_typed(Py_TYPE(self), std::move(out_mean), false);
                    }
                } else if (!force_cpu && !v->is_finished() && !v->autograd_alias
                        && can_replace_pending_var(self, nullptr)) {
                    Var* src = nullptr;
                    float a = 1.0f, b = 0.0f;
                    int mode = 0;
                    if (match_pending_affine_f32(v, src, a, b, mode, cur_dev)) {
                        FastEagerCudaScope scope(cur_dev, true);
                        VarPtr out_y = alloc_cuda_var(v->shape, ns_float32, cur_dev, false);
                        VarPtr out_mean = alloc_cuda_var({}, ns_float32, cur_dev, true);
                        if (FastMeanNvrtc::instance().launch_affine_mean(
                                static_cast<const float*>(src->mem_ptr),
                                static_cast<float*>(out_y->mem_ptr),
                                static_cast<float*>(out_mean->mem_ptr),
                                v->num, a, b, mode, cur_dev)) {
                            auto ver = v->peek_storage_version();
                            if (ver) out_y->set_storage_version(std::move(ver));
                            VarHolder rep_holder(std::move(out_y));
                            holder->swap(&rep_holder);
                            return make_py_var_typed(Py_TYPE(self), std::move(out_mean), false);
                        }
                    }
                }
            }
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
#endif
    PyObjHolder method(PyMethod_New(eager_mean_fallback, self));
    if (!method.obj) return nullptr;
    return PyObject_Vectorcall(method.obj, args, size_t(n), keywords);
}

inline void install_eager_mean_if_ready() {
    if (!eager_tensor_type) return;
    auto* ttype = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    if (!ttype->tp_dict) return;
    static PyMethodDef mean_method = {
        "mean", reinterpret_cast<PyCFunction>(eager_mean_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObject* existing = PyDict_GetItemString(ttype->tp_dict, "mean");
    if (!existing) return;
    if (Py_TYPE(existing) == &PyMethodDescr_Type
            && reinterpret_cast<PyMethodDescrObject*>(existing)->d_method == &mean_method) {
        eager_mean_checked = true;
        return;
    }
    if (PyFunction_Check(existing)) {
        PyObject* fname = PyObject_GetAttrString(existing, "__name__");
        bool is_method_mean = fname && PyUnicode_CheckExact(fname)
            && strcmp(PyUnicode_AsUTF8(fname), "_method_mean") == 0;
        Py_XDECREF(fname);
        if (is_method_mean) {
            replace_reference(eager_mean_fallback, existing);
            PyObjHolder descr(PyDescr_NewMethod(ttype, &mean_method));
            if (descr.obj && PyObject_SetAttrString(eager_tensor_type, "mean", descr.obj) == 0) {
                eager_mean_checked = true;
            } else {
                PyErr_Clear();
            }
        }
    }
}

} // namespace

static void maybe_install_eager_mean() {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
}

namespace {

PyObject* eager_getitem_call(PyObject* self, PyObject* index) {
    if (Py_TYPE(self) == reinterpret_cast<PyTypeObject*>(eager_tensor_type)
            && eager_core_dict
            && PyDict_GetItem(eager_core_dict, fast_getitem_key) == eager_orig_fast_getitem) {
        try {
            GraphEntryScope entry{true};
            PyObject* fast = fast_getitem(self, index);
            if (fast != Py_NotImplemented) return fast;
            Py_DECREF(fast);
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }
    return PyObject_CallFunctionObjArgs(eager_getitem_fallback, self, index, nullptr);
}
#endif

} // namespace

void bind_eager_neox_rope(PyObject* provider, PyObject* supports, PyObject* source) {
    Py_INCREF(provider);
    Py_INCREF(supports);
    Py_INCREF(source);
    Py_XDECREF(eager_rope_provider);
    Py_XDECREF(eager_rope_supports);
    Py_XDECREF(eager_rope_source);
    eager_rope_provider = provider;
    eager_rope_supports = supports;
    eager_rope_source = source;
#if PY_VERSION_HEX >= 0x03090000
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
#endif
}

PyObject* compat_eager_arithmetic(PyObject* tensor_type, PyObject* operators,
                                  PyObject* autocast_order, PyObject* cat, PyObject* module_name) {
#if PY_VERSION_HEX >= 0x03090000
    USER_CHECK(PyType_Check(tensor_type) && PyTuple_CheckExact(operators)
        && PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(tensor_type), &PyjtVarHolder.ht_type)
        && PyTuple_GET_SIZE(operators) == 6 && PyList_CheckExact(autocast_order)
        && PyCallable_Check(cat) && PyUnicode_Check(module_name)
        && PyUnicode_GET_LENGTH(module_name) > 0)
        << "invalid eager arithmetic binding";
    for (Py_ssize_t i = 0; i < 6; ++i)
        USER_CHECK(PyCallable_Check(PyTuple_GET_ITEM(operators, i)))
            << "invalid eager arithmetic binding";
    static PyMethodDef methods[] = {
        {"__add__", reinterpret_cast<PyCFunction>(eager_binary_call<B_ADD>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__radd__", reinterpret_cast<PyCFunction>(eager_binary_call<B_RADD>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__sub__", reinterpret_cast<PyCFunction>(eager_binary_call<B_SUB>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__rsub__", reinterpret_cast<PyCFunction>(eager_binary_call<B_RSUB>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__mul__", reinterpret_cast<PyCFunction>(eager_binary_call<B_MUL>), METH_FASTCALL | METH_KEYWORDS, nullptr},
        {"__rmul__", reinterpret_cast<PyCFunction>(eager_binary_call<B_RMUL>), METH_FASTCALL | METH_KEYWORDS, nullptr},
    };
    const char* addition_keys[] = {"_jt_rope_sin", "_jt_mod_ln_mul"};
    const char* multiply_keys[] = {"_jt_silu_operand", "_jt_gelu_operand",
        "_jt_pointwise_sigmoid_mul", "_jt_plain_ln", "_jt_interleaved_rope"};
    if (!cat_dim_key) {
        cat_dim_key = PyUnicode_InternFromString("dim");
        stack_attr_key = PyUnicode_InternFromString("stack");
        fast_getitem_key = PyUnicode_InternFromString("_fast_getitem");
        ext_mutable_key = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
        rope_sin_key = PyUnicode_InternFromString(addition_keys[0]);
        rotate_half_key = PyUnicode_InternFromString("_jt_rotate_half_src");
        for (size_t i = 0; i < 2; ++i) add_offers[i] = PyUnicode_InternFromString(addition_keys[i]);
        for (size_t i = 0; i < 5; ++i) mul_offers[i] = PyUnicode_InternFromString(multiply_keys[i]);
    }
    eager_mean_checked = false;
    replace_reference(eager_tensor_type, tensor_type);
    replace_reference(eager_autocast_order, autocast_order);
    eager_binding_thread = PyThreadState_GetID(PyThreadState_Get());
    for (size_t i = 0; i < 6; ++i) {
        replace_reference(eager_binary_fallback[i], PyTuple_GET_ITEM(operators, i));
        PyObjHolder method(PyDescr_NewMethod(
            reinterpret_cast<PyTypeObject*>(tensor_type), &methods[i]));
        if (PyObject_SetAttrString(tensor_type, methods[i].ml_name, method.obj) < 0)
            return nullptr;
    }
    static PyMethodDef copy_method = {
        "copy_", reinterpret_cast<PyCFunction>(eager_copy_call),
        METH_METHOD | METH_FASTCALL | METH_KEYWORDS, nullptr};
    static PyMethodDef getitem_method = {
        "__getitem__", reinterpret_cast<PyCFunction>(eager_getitem_call),
        METH_O, nullptr};
    auto* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    if (ttype->tp_dict) {
        PyObject* existing_copy = PyDict_GetItemString(ttype->tp_dict, "copy_");
        if (existing_copy && !(Py_TYPE(existing_copy) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing_copy)->d_method == &copy_method)) {
            // Imports and attribute access below may run Python callbacks.
            // Keep the selected delegate alive even if a callback replaces it.
            Py_INCREF(existing_copy);
            PyObjHolder selected_copy(existing_copy);
            PyObjHolder gr_mod(PyImport_ImportModule("jittor._runtime.graph_replay"));
            if (gr_mod.obj) {
                PyObjHolder st(PyObject_GetAttrString(gr_mod.obj, "_capture_state"));
                if (st.obj) replace_reference(eager_graph_replay_state, st.obj);
                else PyErr_Clear();
            } else {
                PyErr_Clear();
            }
            PyObjHolder owner(PyModule_Create(&eager_copy_owner_definition));
            if (!owner.obj) return nullptr;
            auto* state = static_cast<EagerCopyState*>(PyModule_GetState(owner.obj));
            if (!state) return nullptr;
            Py_INCREF(tensor_type);
            state->tensor_type = tensor_type;
            Py_INCREF(existing_copy);
            state->fallback = existing_copy;
            PyObjHolder descr(PyDescr_NewMethod(ttype, &copy_method));
            if (!descr.obj) return nullptr;
            // Pin both old anchors while replacing them: a metaclass setter
            // can reject publication or reenter a currently installed method.
            PyObjHolder previous_owner;
            previous_owner.obj = PyDict_GetItemString(ttype->tp_dict, "_jittor_eager_copy_owner");
            Py_XINCREF(previous_owner.obj);
            PyObjHolder previous_copy;
            previous_copy.obj = PyDict_GetItemString(ttype->tp_dict, "copy_");
            Py_XINCREF(previous_copy.obj);
            PyObjHolder previous_binding;
            auto previous = eager_copy_owners.find(ttype);
            if (previous != eager_copy_owners.end()) {
                previous_binding.obj = previous->second;
                Py_INCREF(previous_binding.obj);
            }
            // Both setters may reenter installation or alter either anchor.
            // Accept our binding or a complete nested binding, never a stale
            // previous binding or a descriptor without its lifetime owner.
            auto binding_complete = [&]() {
                auto current = eager_copy_owners.find(ttype);
                PyObject* anchor = PyDict_GetItemString(ttype->tp_dict, "_jittor_eager_copy_owner");
                PyObject* current_copy = PyDict_GetItemString(ttype->tp_dict, "copy_");
                return current != eager_copy_owners.end()
                    && current->second == anchor && anchor != previous_binding.obj
                    && current_copy && Py_TYPE(current_copy) == &PyMethodDescr_Type
                    && PyDescr_TYPE(current_copy) == ttype
                    && reinterpret_cast<PyMethodDescrObject*>(current_copy)->d_method == &copy_method;
            };
            // The native index never trusts this writable attribute to resolve
            // a delegate. Restore our changes if either setter fails.
            int published = PyObject_SetAttrString(tensor_type, "_jittor_eager_copy_owner", owner.obj);
            if (published == 0) {
                PyObject* anchor = PyDict_GetItemString(ttype->tp_dict, "_jittor_eager_copy_owner");
                if (anchor == owner.obj) {
                    eager_copy_owners[ttype] = owner.obj;
                    published = PyObject_SetAttrString(tensor_type, "copy_", descr.obj);
                } else {
                    // A metaclass setter can finish a nested installation.
                    // Preserve that complete binding instead of indexing an
                    // outer owner which the type no longer keeps alive.
                    if (!binding_complete()) {
                        PyErr_SetString(PyExc_RuntimeError, "native copy owner publication was not retained");
                        published = -1;
                    }
                }
            }
            // In particular, the copy_ setter can return successfully after
            // discarding the owner checked above or ignoring the descriptor.
            if (published == 0 && !binding_complete()) {
                PyErr_SetString(PyExc_RuntimeError, "native copy publication was not retained");
                published = -1;
            }
            if (published < 0) {
                PyObject *error_type, *error_value, *error_traceback;
                PyErr_Fetch(&error_type, &error_value, &error_traceback);
                if (previous_binding.obj) eager_copy_owners[ttype] = previous_binding.obj;
                else eager_copy_owners.erase(ttype);
                // Restore the type dictionary directly so the failing setter
                // cannot prevent rollback or replace the original exception.
                if (previous_owner.obj)
                    PyDict_SetItemString(ttype->tp_dict, "_jittor_eager_copy_owner", previous_owner.obj);
                else
                    PyDict_DelItemString(ttype->tp_dict, "_jittor_eager_copy_owner");
                if (previous_copy.obj)
                    PyDict_SetItemString(ttype->tp_dict, "copy_", previous_copy.obj);
                else
                    PyDict_DelItemString(ttype->tp_dict, "copy_");
                PyType_Modified(ttype);
                PyErr_Restore(error_type, error_value, error_traceback);
                return nullptr;
            }
        }
        PyObject* existing_getitem = PyDict_GetItemString(ttype->tp_dict, "__getitem__");
        if (existing_getitem && !(Py_TYPE(existing_getitem) == &PyMethodDescr_Type
                && reinterpret_cast<PyMethodDescrObject*>(existing_getitem)->d_method == &getitem_method)) {
            PyObjHolder core_mod(PyImport_ImportModule("jittor_core"));
            if (core_mod.obj) {
                PyObject* cdict = PyModule_GetDict(core_mod.obj);
                PyObject* orig_fg = cdict ? PyDict_GetItem(cdict, fast_getitem_key) : nullptr;
                if (cdict && orig_fg) {
                    replace_reference(eager_core_dict, cdict);
                    replace_reference(eager_orig_fast_getitem, orig_fg);
                    replace_reference(eager_getitem_fallback, existing_getitem);
                    PyObjHolder descr(PyDescr_NewMethod(ttype, &getitem_method));
                    if (PyObject_SetAttrString(tensor_type, "__getitem__", descr.obj) < 0) return nullptr;
                }
            } else {
                PyErr_Clear();
            }
        }
    }
    static PyMethodDef cat_method = {"cat", reinterpret_cast<PyCFunction>(eager_cat),
        METH_FASTCALL | METH_KEYWORDS,
        "cat($self, /, tensors, dim=0, out=None, axis=None)\n--\n\n"
        "Concatenate tensors along a dimension."};
    PyObjHolder thread(PyLong_FromUnsignedLongLong(eager_binding_thread));
    if (!thread.obj) return nullptr;
    PyObjHolder state(PyTuple_Pack(4, tensor_type, autocast_order, cat, thread.obj));
    if (!state.obj) return nullptr;
    // A module-bound builtin uses its public module/name when pickled. A
    // tuple-bound builtin instead tries getattr(tuple, "cat") on restore.
    // Each binding gets its own private owner so reinstallation cannot change
    // the state seen by an already retained function. Do not publish it in
    // sys.modules or store the function back on the owner (which would cycle).
    PyObjHolder owner(PyModule_Create(&eager_cat_owner_definition));
    if (!thread.obj || !state.obj || !owner.obj) return nullptr;
    auto* binding = static_cast<EagerCatState*>(PyModule_GetState(owner.obj));
    if (!binding) {
        PyErr_SetString(PyExc_RuntimeError, "native cat binding state allocation failed");
        return nullptr;
    }
    Py_INCREF(state.obj);
    binding->values = state.obj;
    return PyCFunction_NewEx(&cat_method, owner.obj, module_name);
#else
    Py_INCREF(cat);
    return cat;
#endif
}

namespace {

// The body below as one kernel, in the same order and precision: float32
// throughout, the input widened and the result narrowed as `.float32()` and
// `.cast()` would. Taken for the output of a code operator -- a Linear's, in
// a transformer's MLP -- where the elementwise chain has nothing on its input
// side to fuse with, under no_grad on CUDA: one operator to build and launch
// instead of five.
const string& gelu_source() {
    static const string source = R"(
    __device__ __forceinline__ float jt_gelu_scalar(float v) {
        return (0.5f * v) * (1.0f + erff(v * 0.7071067811865476f));
    }
    __global__ static void jt_gelu_vec16(const in0_type* __restrict__ x, out0_type* __restrict__ y,
                                         long long n) {
        constexpr int VEC = 16 / sizeof(in0_type);
        long long nvec = n / VEC;
        long long stride = (long long)gridDim.x * blockDim.x;
        const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
        uint4* __restrict__ yv = reinterpret_cast<uint4*>(y);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < nvec; idx += stride) {
            uint4 in_raw = xv[idx];
            uint4 out_raw;
            const in0_type* in_e = reinterpret_cast<const in0_type*>(&in_raw);
            out0_type* out_e = reinterpret_cast<out0_type*>(&out_raw);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                out_e[k] = static_cast<out0_type>(jt_gelu_scalar(static_cast<float>(in_e[k])));
            }
            yv[idx] = out_raw;
        }
        long long tail = nvec * VEC;
        for (long long i = tail + (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            y[i] = static_cast<out0_type>(jt_gelu_scalar(static_cast<float>(x[i])));
        }
    }
    __global__ static void jt_gelu(const in0_type* __restrict__ x, out0_type* __restrict__ y,
                                   long long n) {
        long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            y[i] = static_cast<out0_type>(jt_gelu_scalar(static_cast<float>(x[i])));
        }
    }
    long long n = in0->num;
    constexpr int VEC = 16 / sizeof(in0_type);
    if (VEC > 1 && n >= VEC && ((((size_t)in0_p | (size_t)out0_p) & 15) == 0)) {
        long long blocks = ((n / VEC) + 255) / 256;
        if (blocks > 65536) blocks = 65536;
        jt_gelu_vec16<<<(unsigned)blocks, 256>>>(in0_p, out0_p, n);
    } else {
        long long blocks = (n + 255) / 256;
        if (blocks > 65536) blocks = 65536;
        jt_gelu<<<(unsigned)blocks, 256>>>(in0_p, out0_p, n);
    }
    )";
    return source;
}
} // namespace

PyObject* fast_gelu(PyObject* x) {
    if (!is_var(x) || !binary_slots[B_MUL] || !binary_slots[B_RMUL] || !binary_slots[B_RADD]
            || !mark_cpu_like_fn || kernel_op_registered("nn.gelu"))
        return none();
    Var* var = GET_RAW_PTR(VarHolder, x)->var;
    NanoString own = var->dtype();
    if (!is_floating(own)) return none();
    bool low = own == ns_float16 || own == ns_bfloat16;
    Op* producer = var->input();
    // A CUDA kernel source: only where the accelerator is CUDA (`use_cuda` is
    // also set on ACL).
    if (own != ns_float64 && !amp_reg && runtime_flag_use_cuda()
            && accelerator_backend_id() == BackendId::Cuda && producer
            && construction_target_backend(var) == BackendId::Cuda
            && var->num > 0 && var->is_contiguous()
            && (no_grad || var->is_stop_grad())) {
        const bool code_output = producer->is_op(op_ids::code());
        auto matmul = code_output ? nullptr : get_op_definition("cublas_matmul", false);
        if (code_output || (matmul && producer->is_op(matmul->id))) {
            PyTensorFrontendScope scope(x, nullptr, 0, false);
            static const auto& source = code_source_token("", gelu_source());
            unique_ptr<VarHolder> out(new VarHolder(make_prepared_code(var->shape, own, {var},
                &source, {}, "")));
            out->stop_grad();
            return to_py_object<VarHolder*>(out.release());
        }
    }
    static PyObject* half = PyFloat_FromDouble(0.5);
    static PyObject* one = PyFloat_FromDouble(1.0);
    static PyObject* inv_sqrt2 = PyFloat_FromDouble(0.7071067811865476);
    // Owned references, any of which may be null (a step that declined).
    struct Ref {
        PyObject* obj = nullptr;
        ~Ref() { Py_XDECREF(obj); }
        // A declined step (None) becomes null; an error stays an error.
        bool take(PyObject* out) {
            obj = out;
            if (out && out != Py_None && is_var(out)) return true;
            Py_XDECREF(out);
            obj = nullptr;
            return false;
        }
    } compute, scaled, inner, erf, shifted, out;
    auto bail = []() { return PyErr_Occurred() ? nullptr : none(); };
    if (low) {
        compute.obj = wrap_like(x, new VarHolder(
            make_unary(GET_RAW_PTR(VarHolder, x)->var, ns_float32)));
    } else {
        Py_INCREF(x);
        compute.obj = x;
    }
    if (!compute.obj) return nullptr;
    if (!scaled.take(fast_binary(compute.obj, half, B_RMUL))) return bail();
    if (!inner.take(fast_binary(compute.obj, inv_sqrt2, B_MUL))) return bail();
    erf.obj = wrap_like(inner.obj, new VarHolder(
        make_unary(GET_RAW_PTR(VarHolder, inner.obj)->var, ns_erf)));
    if (!erf.obj) return nullptr;
    if (!shifted.take(fast_binary(erf.obj, one, B_RADD))) return bail();
    if (!out.take(fast_binary(scaled.obj, shifted.obj, B_MUL))) return bail();
    if (!low) {
        PyObject* result = out.obj;
        out.obj = nullptr;
        return result;
    }
    return wrap_like(out.obj, new VarHolder(
        make_unary(GET_RAW_PTR(VarHolder, out.obj)->var, own)));
}

PyObject* fast_silu(PyObject* x) {
    if (!no_grad || amp_reg || !is_var(x) || kernel_op_registered("tensor.sigmoid"))
        return none();
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* value = holder->var;
    const NanoString dtype = value->dtype();
    if ((dtype != ns_float16 && dtype != ns_bfloat16)
            || construction_target_backend(value) != BackendId::Cuda)
        return none();
    static auto multiply = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    VarPtr wide = make_unary(holder->grad_input(), ns_float32);
    VarPtr sigmoid = make_unary(wide, ns_sigmoid);
    VarPtr product = multiply(wide, sigmoid, ns_multiply);
    return to_py_object<VarHolder*>(new VarHolder(make_unary(product, dtype)));
}

namespace {
bool exact_int(PyObject* value, int64& out) {
    if (!PyLong_CheckExact(value)) return false;
    int overflow = 0;
    out = PyLong_AsLongLongAndOverflow(value, &overflow);
    return !overflow && !(out == -1 && PyErr_Occurred());
}

PyObject* storage_view(PyObject* self, const NanoVector& shape) {
    auto* holder = GET_RAW_PTR(VarHolder, self);
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    unique_ptr<VarHolder> out(new VarHolder(make_reshape(holder->grad_input(), shape)));
    out->set_storage_view_of(holder, false);
    return to_py_object<VarHolder*>(out.release());
}
} // namespace

PyObject* fast_view(PyObject* self, PyObject* shape) {
    if (!is_var(self) || !PyTuple_Check(shape)) return none();
    PyObject* items = shape;
    if (PyTuple_GET_SIZE(shape) == 1) {
        PyObject* first = PyTuple_GET_ITEM(shape, 0);
        if (PyTuple_CheckExact(first) || PyList_CheckExact(first)) items = first;
    }
    PyObjHolder seq(PySequence_Fast(items, "shape"));
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    if (n == 0 || n > 10) return none();
    PyObject** values = PySequence_Fast_ITEMS(seq.obj);
    NanoVector target;
    int inferred = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        int64 size;
        if (!exact_int(values[i], size)) { PyErr_Clear(); return none(); }
        if (size < -1) return none();
        if (size == -1 && inferred++) return none();
        target.push_back(size);
    }
    Var* var = GET_RAW_PTR(VarHolder, self)->var;
    if (!var->is_contiguous()) return none();
    return storage_view(self, target);
}

bool try_ordered_unaliased_inplace(PyObject* self, PyObject* value) {
    if (!no_grad || graph_capture_active() || !runtime_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda
            || !is_var(self) || !is_var(value)) return false;
    PyTensorFrontendScope frontend(self, nullptr, 0, false);
    // Stay under the generated binding's graph lock, as assign does. This
    // builds new dependencies; it neither enters nor drains the executor.
    auto* target = GET_RAW_PTR(VarHolder, self);
    Var* a = target->var;
    Var* b = GET_RAW_PTR(VarHolder, value)->var;
    NanoString dtype = a->dtype();
    // WriteBack orders and copies storage without floating-point arithmetic.
    // Integer updates need the same alias/version guards, not a global drain.
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16
            && dtype != ns_int32 && dtype != ns_int64) return false;
    if (a == b || !a->mem_ptr || !a->is_finished() || !a->allocator
            || !a->allocator->is_cuda() || target->view || target->views
            || a->share_src || a->liveness.forward.count() != 1
            || a->capture_owners || a->flag(VarFlags::_kept) || b->flag(VarFlags::_kept)
            || !a->is_stop_grad() || !b->is_stop_grad()
            || !a->is_contiguous() || !b->is_contiguous()
            || a->shape != b->shape || a->dtype() != b->dtype()
            || a->placement != b->placement || a->device_id != b->device_id)
        return false;
    if (a->placement.explicit_backend && a->placement.device.backend != BackendId::Cuda)
        return false;
    // Foreign/DLPack allocations may still have consumers in another runtime.
    // Admit only storage from this device's current ordinary allocator stack.
    if (a->allocator != get_allocator(Device{BackendId::Cuda, a->device_id}, false))
        return false;
    Op* update = b->input();
    if (!update) return false;
    bool ok_update = update->is_op(op_ids::binary())
        || (update->is_op(op_ids::setitem())
            && !update->_inputs.empty() && update->inputs().front() == a);
    if (!ok_update) return false;
    bool consumes_target = false;
    for (Var* input : update->inputs())
        consumes_target = consumes_target || input == a;
    if (!consumes_target) return false;
    // An unexecuted native view has no physical share ring yet. Future reads
    // through that alias would not depend on the replacement holder. Also
    // decline if any live producer/consumer recorded a lazy saved storage version.
    if (a->input() && !a->input()->saved_storage_versions.empty()) return false;
    for (Op* reader : a->outputs()) {
        if (!reader->saved_storage_versions.empty()) return false;
        for (Var* output : reader->outputs())
            if (output->share_src == a) return false;
    }
    auto version = a->peek_storage_version();
    if (version && (version.use_count() != 2
            || version->externally_visible.load(std::memory_order_relaxed))) return false;
    if (a->autograd_alias && (a->autograd_alias.use_count() != 1
            || a->autograd_alias->version.use_count() != 1)) return false;
    {
        // The async executor links allocated aliases under this mutex.
        // Pending aliases were excluded above before their allocation.
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (a->share_next) return false;
    }
    static auto make_write_back = op_constructor<vector<VarPtr>, vector<Var*>&&, vector<Var*>&&>("write_back");
    auto written = make_write_back(vector<Var*>{a}, vector<Var*>{b});
    VarHolder result(move(written[0]));
    // WriteBackOp orders earlier readers and shares the destination's storage
    // and mutation token. assign advances that token exactly once.
    target->assign(&result);
    return true;
}

bool try_defer_unaliased_inplace(PyObject* self, PyObject* value, bool fresh_result) {
    if (!no_grad || graph_capture_active() || !runtime_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda
            || !is_var(self) || !is_var(value)) return false;
    PyTensorFrontendScope frontend(self, nullptr, 0, false);
    // The generated binding holds GraphEntryScope, as assign does. This
    // only constructs/rebinds nodes; entering the executor here would release
    // that graph lock and allow queued work to allocate the pending result.
    auto* target = GET_RAW_PTR(VarHolder, self);
    auto* replacement = GET_RAW_PTR(VarHolder, value);
    Var* a = target->var;
    Var* b = replacement->var;
    NanoString dtype = a->dtype();
    if (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16) return false;
    if (a == b || a->mem_ptr || a->is_finished() || target->view || target->views
            || a->share_src || a->share_next
            || !a->is_stop_grad() || !b->is_stop_grad() || !a->is_contiguous()
            || a->shape != b->shape || a->dtype() != b->dtype()
            || a->placement != b->placement || a->device_id != b->device_id)
        return false;
    if (a->placement.explicit_backend && a->placement.device.backend != BackendId::Cuda)
        return false;
    // These providers allocate a fresh result, rather than a view or an
    // output aliased with an input. Broader producers retain the store path.
    Op* producer = a->input();
    if (!producer || !producer->saved_storage_versions.empty()) return false;
    bool fresh_non_alias = false;
    if (fresh_result) {
        static OpId copy_id = has_op("copy") ? get_op_id("copy") : OpId{};
        static OpId fln_id = has_op("fast_layer_norm") ? get_op_id("fast_layer_norm") : OpId{};
        static OpId frms_id = has_op("fast_rms_norm") ? get_op_id("fast_rms_norm") : OpId{};
        static OpId fsilu_id = has_op("fast_silu") ? get_op_id("fast_silu") : OpId{};
        static OpId fcat2_id = has_op("fast_cat2") ? get_op_id("fast_cat2") : OpId{};
        static OpId fcatn_id = has_op("fast_cat_n") ? get_op_id("fast_cat_n") : OpId{};
        fresh_non_alias = producer->is_op(op_ids::unary())
            || producer->is_op(op_ids::binary())
            || producer->is_op(op_ids::setitem())
            || producer->is_op(op_ids::empty())
            || producer->is_op(op_ids::broadcast_to())
            || producer->is_op(op_ids::code())
            || (has_op("copy") && producer->is_op(copy_id))
            || (has_op("fast_layer_norm") && producer->is_op(fln_id))
            || (has_op("fast_rms_norm") && producer->is_op(frms_id))
            || (has_op("fast_silu") && producer->is_op(fsilu_id))
            || (has_op("fast_cat2") && producer->is_op(fcat2_id))
            || (has_op("fast_cat_n") && producer->is_op(fcatn_id));
    }
    if (!fresh_non_alias && !((has_op("cublas_matmul")
                && producer->is_op(get_op_id("cublas_matmul")))
            || (has_op("cublas_batched_matmul")
                && producer->is_op(get_op_id("cublas_batched_matmul"))))) return false;
    Op* update = b->input();
    if (!update || !update->saved_storage_versions.empty()) return false;
    const bool indexed = update->is_op(op_ids::setitem())
        && !update->_inputs.empty() && update->inputs().front() == a;
    if (!indexed && !update->is_op(op_ids::binary())) return false;
    int update_readers = 0;
    for (auto* consumer : a->outputs()) {
        if (consumer == update) {
            ++update_readers;
            continue;
        }
        // For a fresh non-indexed binary replacement (e.g. `x /= x.sum(-1, keepdim=True)`),
        // rebinding `target` to `b` leaves the unaliased pre-write Var `a` untouched for
        // existing pure value-reading consumers (reduce/unary/binary).
        if (!indexed && fresh_result && (consumer->is_op(op_ids::reduce())
                || consumer->is_op(op_ids::unary())
                || consumer->is_op(op_ids::binary()))) {
            continue;
        }
        return false;
    }
    if (update_readers != 1) return false;
    // A pending producer can contribute forward liveness even for a stopped
    // tensor. The backward claims on this destination must be exactly the
    // holder and its sole indexed reader. Aliases or queued batches add claims.
    if (indexed && a->liveness.backward.count() != 2) return false;
    auto version = a->peek_storage_version();
    if (version && (version.use_count() != 2
            || version->externally_visible.load(std::memory_order_relaxed))) return false;
    if (a->autograd_alias && (a->autograd_alias.use_count() != 1
            || a->autograd_alias->version.use_count() != 1)) return false;
    if (!version) version = a->storage_version_token();
    if (fresh_result) {
        target->assign(replacement);
    } else {
        // copy_(rhs) must leave the destination independent of its live RHS.
        static auto make_copy = op_constructor<VarPtr, Var*>("copy");
        VarHolder copied(make_copy(b));
        target->assign(&copied);
    }
    target->var->set_storage_version(move(version));
    return true;
}

PyObject* fast_contiguous(PyObject* self, PyObject* tensor_type) {
    if (!is_var(self) || !PyType_Check(tensor_type)) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    TensorPlacement placement = holder->var->placement;
    if (!placement.explicit_backend || (placement.device.backend != BackendId::Cpu
            && placement.device.backend != BackendId::Cuda)) return none();
    // As tensor_frontend(..., like=self): the owner selects the result type
    // and AD policy, while the input outranks any ambient construction device.
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope input_placement(placement);
    return to_py_object<VarHolder*>(new VarHolder(contiguous_storage(holder->grad_input())));
}

PyObject* fast_unsqueeze(PyObject* self, int64 dim) {
    if (!is_var(self)) return none();
    Var* var = GET_RAW_PTR(VarHolder, self)->var;
    int ndim = var->shape.size();
    if (dim < 0) dim += ndim + 1;
    if (dim < 0 || dim > ndim || ndim >= 10 || !var->is_contiguous()) return none();
    NanoVector target;
    for (int i = 0; i < ndim; i++) {
        if (i == dim) target.push_back(1);
        target.push_back(var->shape[i]);
    }
    if (dim == ndim) target.push_back(1);
    return storage_view(self, target);
}

namespace {
PyObject* storage_permute_by(PyObject* self, VarHolder* holder, const NanoVector& axes) {
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    unique_ptr<VarHolder> out(holder->storage_permute(axes));
    out->set_transpose_view_of(holder, axes);
    return to_py_object<VarHolder*>(out.release());
}

bool read_permutation(PyObject* axes, int ndim, NanoVector& order) {
    if (ndim <= 0 || ndim > 64 || PySequence_Fast_GET_SIZE(axes) != ndim) return false;
    PyObject** items = PySequence_Fast_ITEMS(axes);
    uint64 seen = 0;
    for (int i = 0; i < ndim; i++) {
        int64 axis;
        if (!exact_int(items[i], axis)) { PyErr_Clear(); return false; }
        if (axis < 0 || axis >= ndim || (seen >> axis & 1)) return false;
        seen |= uint64(1) << axis;
        order.push_back(axis);
    }
    return true;
}
} // namespace

PyObject* fast_storage_transpose(PyObject* self, PyObject* dims) {
    if (!is_var(self) || !PyTuple_Check(dims) || PyTuple_GET_SIZE(dims) != 2)
        return none();
    int64 first, second;
    if (!exact_int(PyTuple_GET_ITEM(dims, 0), first)
            || !exact_int(PyTuple_GET_ITEM(dims, 1), second)) {
        PyErr_Clear();
        return none();
    }
    auto* holder = GET_RAW_PTR(VarHolder, self);
    int ndim = holder->var->shape.size();
    if (!ndim || first < -ndim || first >= ndim || second < -ndim || second >= ndim)
        return none();
    if (first < 0) first += ndim;
    if (second < 0) second += ndim;
    NanoVector axes;
    for (int i = 0; i < ndim; ++i)
        axes.push_back(i == first ? second : i == second ? first : i);
    return storage_permute_by(self, holder, axes);
}

PyObject* fast_storage_permute(PyObject* self, PyObject* axes) {
    if (!is_var(self) || !(PyTuple_CheckExact(axes) || PyList_CheckExact(axes))) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector order;
    if (!read_permutation(axes, holder->var->shape.size(), order)) return none();
    return storage_permute_by(self, holder, order);
}

namespace {
// `jittor.transpose(self, axes)` for a valid permutation.
PyObject* transpose_by(PyObject* self, VarHolder* holder, NanoVector axes) {
    int ndim = holder->var->shape.size();
    if (kernel_op_registered("tensor.transpose")) return none();
    PyTensorFrontendScope scope(self, nullptr, 0, false);
    // A transpose of a transpose is one transpose of the source, and none at
    // all when the two cancel; see `jittor.transpose`. Not when the
    // intermediate tracks a gradient: the result would no longer depend on
    // it, and `jt.grad(loss, intermediate)` came back zero.
    unique_ptr<VarHolder> source;
    NanoVector prior;
    if (no_grad || holder->var->is_stop_grad()) {
        prior = holder->transpose_view_axes();
        if (prior.size()) {
            source.reset(holder->transpose_view_source());
        } else {
            prior = holder->producer_transpose_axes();
            if (prior.size()) source.reset(new VarHolder(holder->var->input()->inputs().front()));
        }
    }
    VarHolder* base = holder;
    if (source && (int)prior.size() == ndim) {
        NanoVector composed;
        bool identity = true;
        for (int i = 0; i < ndim; i++) {
            composed.push_back(prior[axes[i]]);
            identity = identity && composed[i] == i;
        }
        if (identity) return to_py_object<VarHolder*>(source.release());
        base = source.get();
        axes = composed;
    }
    unique_ptr<VarHolder> out(new VarHolder(make_transpose(base->var, axes)));
    out->set_transpose_view_of(base, axes);
    return to_py_object<VarHolder*>(out.release());
}
} // namespace

PyObject* fast_transpose(PyObject* self, int64 dim0, int64 dim1) {
    if (!is_var(self)) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    int ndim = holder->var->shape.size();
    if (ndim == 0) return none();
    if (dim0 < 0) dim0 += ndim;
    if (dim1 < 0) dim1 += ndim;
    if (dim0 < 0 || dim0 >= ndim || dim1 < 0 || dim1 >= ndim) return none();
    NanoVector axes;
    for (int i = 0; i < ndim; i++) axes.push_back(i == dim0 ? dim1 : i == dim1 ? dim0 : i);
    return transpose_by(self, holder, axes);
}

PyObject* fast_permute(PyObject* self, PyObject* axes) {
    if (!is_var(self) || !(PyTuple_Check(axes) || PyList_Check(axes))) return none();
    auto* holder = GET_RAW_PTR(VarHolder, self);
    NanoVector order;
    if (!read_permutation(axes, holder->var->shape.size(), order)) return none();
    return transpose_by(self, holder, order);
}

// =========================================================================
// Direct Eager Precompiled CUDA Float32 Fast Paths
// =========================================================================
namespace {

inline bool is_plain_frontend_var(PyObject* obj) {
#if PY_VERSION_HEX >= 0x03090000
    if (eager_tensor_type && Py_TYPE(obj) == reinterpret_cast<PyTypeObject*>(eager_tensor_type))
        return true;
#endif
    if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return false;
    PyTypeObject* t = Py_TYPE(obj);
    static PyObject* fb_key = PyUnicode_InternFromString("_frontend_backend");
    return t == &PyjtVarHolder.ht_type
        || (t->tp_dict && PyDict_GetItem(t->tp_dict, fb_key) != nullptr);
}

#if defined(IS_CUDA) && !defined(IS_COREX)

inline bool can_eager_cuda_var(PyObject* obj, Var*& out_var, int& dev_id, bool check_grad = true) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda) return false;
    if (!is_plain_frontend_var(obj)) return false;
    auto* vh = GET_RAW_PTR(VarHolder, obj);
    Var* v = vh->var;
    if (vh->view) {
        if (v->storage_offset_bytes != 0) return false;
        v->refresh_alias_requires_grad();
        if (!no_grad && v->autograd_alias && !v->autograd_alias->created_without_grad
                && v->autograd_alias->source
                && v->autograd_alias->creation_version != *v->autograd_alias->version)
            return false;
    }
    if (check_grad && !no_grad && !v->is_stop_grad()
            && !v->flag(VarFlags::_requires_grad_disabled)) return false;
    if (!v->mem_ptr || !v->is_finished() || !v->allocator || !v->allocator->is_cuda()) return false;
    if (!v->is_contiguous() || v->device_id < 0 || v->num <= 0) return false;
    out_var = v;
    dev_id = v->device_id;
    return true;
}

// Finished Vars can still have kernels queued on the async worker's compute
// stream. Join that stream before reading and publish this direct launch for
// the next executor batch. Leave work under construction to the executor.
struct EagerCudaLaunchScope {
    FastEagerCudaScope scope;
    explicit EagerCudaLaunchScope(int device) : scope(device, true) {}
};

struct EagerCudaStreamScope {
    FastEagerCudaScope scope;
    explicit EagerCudaStreamScope(int d) : scope(d, true) {}
};

inline VarPtr alloc_cuda_var(const NanoVector& shape, NanoString dtype, int dev_id, bool is_scalar = false) {
    VarPtr vp(shape, dtype);
    if (is_scalar) vp->set_flag(VarFlags::_is_scalar, 1);
    Device dev{BackendId::Cuda, dev_id};
    Allocator* alloc = get_allocator(dev, false);
    Allocation buf(alloc, vp->size);
    vp->mem_ptr = buf.ptr;
    vp->allocator = buf.allocator;
    vp->allocation = buf.allocation;
    buf.ptr = nullptr;
    buf.allocator = nullptr;
    buf.allocation = 0;
    vp->placement = TensorPlacement(dev);
    vp->device_id = dev_id;
    vp->set_flag(VarFlags::_stop_fuse, 1);
    vp->set_stop_grad();
    vp->finish_pending_liveness();
    return vp;
}

inline int64 pool_out_size_c(int64 size, int64 kernel, int64 stride, int64 pad, bool ceil_mode) {
    if (!ceil_mode) return (size + 2 * pad - kernel) / stride + 1;
    int64 out = (size + 2 * pad - kernel + stride - 1) / stride + 1;
    if ((out - 1) * stride >= size + pad) --out;
    return out;
}

#endif

} // namespace

PyObject* cuda_eager_unary(PyObject* x, int op_id, double p0, double p1, int flags) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, ns_float32, dev_id, xv->shape.size() == 0);
    cuda_fast_unary_f32(
        static_cast<FastUnaryOp>(op_id),
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        xv->num, static_cast<float>(p0), static_cast<float>(p1), flags);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)op_id; (void)p0; (void)p1; (void)flags;
    return none();
#endif
}

PyObject* cuda_eager_binary(PyObject* x, PyObject* y, int op_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    Var* yv = nullptr;
    int dev_x = -1, dev_y = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(y, yv, dev_y)) return none();
    if (dev_x != dev_y || xv->dtype() != ns_float32 || yv->dtype() != ns_float32) return none();
    if (xv->shape != yv->shape) return none();
    EagerCudaLaunchScope launch(dev_x);
    VarPtr out = alloc_cuda_var(xv->shape, ns_float32, dev_x, xv->shape.size() == 0);
    cuda_fast_binary_f32(
        static_cast<FastBinaryOp>(op_id),
        static_cast<const float*>(xv->mem_ptr),
        static_cast<const float*>(yv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        xv->num);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)y; (void)op_id;
    return none();
#endif
}

PyObject* cuda_eager_var_std(PyObject* x, int dim, double correction, bool keepdim, bool take_sqrt) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    int nd = (int)xv->shape.size();
    if (nd < 2) return none();
    if (dim < 0) dim += nd;
    if (dim != nd - 1) return none();
    int64 width = xv->shape[nd - 1];
    if (width < 2 || (double)width <= correction) return none();
    int64 rows = xv->num / width;
    NanoVector out_shape;
    for (int i = 0; i < nd - 1; ++i) out_shape.push_back(xv->shape[i]);
    if (keepdim) out_shape.push_back(1);
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var(out_shape, ns_float32, dev_id, out_shape.size() == 0);
    cuda_fast_var_std_lastdim_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        rows, width, static_cast<float>(correction), take_sqrt ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)dim; (void)correction; (void)keepdim; (void)take_sqrt;
    return none();
#endif
}

PyObject* cuda_eager_prod(PyObject* x, int dim, bool keepdim) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    int nd = (int)xv->shape.size();
    if (nd < 2) return none();
    if (dim < 0) dim += nd;
    if (dim != nd - 1) return none();
    int64 width = xv->shape[nd - 1];
    int64 rows = xv->num / width;
    if (width < 2 || width > 2048 || rows < 8) return none();
    NanoVector out_shape;
    for (int i = 0; i < nd - 1; ++i) out_shape.push_back(xv->shape[i]);
    if (keepdim) out_shape.push_back(1);
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var(out_shape, ns_float32, dev_id, out_shape.size() == 0);
    cuda_fast_prod_lastdim_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(out->mem_ptr), rows, width);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)dim; (void)keepdim;
    return none();
#endif
}

PyObject* cuda_eager_minmax_dim(PyObject* x, int dim, bool keepdim, bool is_min) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    int nd = (int)xv->shape.size();
    if (nd < 2) return none();
    if (dim < 0) dim += nd;
    if (dim != nd - 1) return none();
    int64 width = xv->shape[nd - 1];
    int64 rows = xv->num / width;
    if (width < 1 || width > 2048 || rows < 8) return none();
    NanoVector out_shape;
    for (int i = 0; i < nd - 1; ++i) out_shape.push_back(xv->shape[i]);
    if (keepdim) out_shape.push_back(1);
    EagerCudaLaunchScope launch(dev_id);
    VarPtr vals = alloc_cuda_var(out_shape, ns_float32, dev_id, out_shape.size() == 0);
    VarPtr idxs = alloc_cuda_var(out_shape, ns_int64, dev_id, out_shape.size() == 0);
    cuda_fast_arg_reduce_lastdim_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(vals->mem_ptr),
        static_cast<int64_t*>(idxs->mem_ptr),
        rows, width, is_min ? 1 : 0);
    PyObject* py_val = wrap_like(x, new VarHolder(std::move(vals)));
    if (!py_val) return nullptr;
    PyObject* py_idx = wrap_like(x, new VarHolder(std::move(idxs)));
    if (!py_idx) { Py_DECREF(py_val); return nullptr; }
    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, py_val);
    PyTuple_SET_ITEM(tup, 1, py_idx);
    return tup;
#else
    (void)x; (void)dim; (void)keepdim; (void)is_min;
    return none();
#endif
}

PyObject* cuda_eager_scan(PyObject* x, int dim, bool is_prod) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    int nd = (int)xv->shape.size();
    if (nd == 0) return none();
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) return none();
    int64 outer = 1, inner = 1;
    for (int i = 0; i < dim; ++i) outer *= xv->shape[i];
    int64 dim_size = xv->shape[dim];
    for (int i = dim + 1; i < nd; ++i) inner *= xv->shape[i];
    if (dim_size > 2048 || (inner == 1 && outer < 8 && dim_size > 256)) return none();
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, ns_float32, dev_id);
    cuda_fast_scan_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        outer, dim_size, inner, is_prod ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)dim; (void)is_prod;
    return none();
#endif
}

PyObject* cuda_eager_cross_entropy(PyObject* x, PyObject* target, PyObject* weight,
    bool has_ignore, int64 ignore_idx, int red_mode) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    Var* tv = nullptr;
    int dev_x = -1, dev_t = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(target, tv, dev_t, false)) return none();
    if (dev_x != dev_t || xv->dtype() != ns_float32) return none();
    if (xv->shape.size() != 2 || tv->shape.size() != 1 || tv->shape[0] != xv->shape[0]) return none();
    int t_i64 = (tv->dtype() == ns_int64) ? 1 : ((tv->dtype() == ns_int32) ? 0 : -1);
    if (t_i64 < 0) return none();
    const float* wp = nullptr;
    if (weight != Py_None) {
        Var* wv = nullptr;
        int dev_w = -1;
        if (!can_eager_cuda_var(weight, wv, dev_w, false) || dev_w != dev_x
                || wv->dtype() != ns_float32 || wv->shape.size() != 1 || wv->shape[0] != xv->shape[1])
            return none();
        wp = static_cast<const float*>(wv->mem_ptr);
    }
    int64 N = xv->shape[0], C = xv->shape[1];
    EagerCudaLaunchScope launch(dev_x);
    NanoVector out_shape = (red_mode == 0) ? NanoVector{N} : NanoVector{};
    VarPtr out = alloc_cuda_var(out_shape, ns_float32, dev_x, red_mode != 0);
    Allocator* talloc = get_allocator(Device{BackendId::Cuda, dev_x}, true);
    Allocation tmp_l(talloc, red_mode != 0 ? (size_t)N * sizeof(float) : 0);
    Allocation tmp_w(talloc, red_mode != 0 ? (size_t)N * sizeof(float) : 0);
    float* tl = red_mode != 0 ? static_cast<float*>(tmp_l.ptr) : nullptr;
    float* tw = red_mode != 0 ? static_cast<float*>(tmp_w.ptr) : nullptr;
    cuda_fast_cross_entropy_f32(
        static_cast<const float*>(xv->mem_ptr), tv->mem_ptr, t_i64, wp,
        static_cast<float*>(out->mem_ptr), tl, tw,
        N, C, has_ignore ? 1 : 0, ignore_idx, red_mode, device_index_fault());
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)target; (void)weight; (void)has_ignore; (void)ignore_idx; (void)red_mode;
    return none();
#endif
}

PyObject* cuda_eager_nll_loss(PyObject* x, PyObject* target, PyObject* weight,
    int64 ignore_idx, int red_mode) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    Var* tv = nullptr;
    int dev_x = -1, dev_t = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(target, tv, dev_t, false)) return none();
    if (dev_x != dev_t || xv->dtype() != ns_float32) return none();
    if (xv->shape.size() != 2 || tv->shape.size() != 1 || tv->shape[0] != xv->shape[0]) return none();
    int t_i64 = (tv->dtype() == ns_int64) ? 1 : ((tv->dtype() == ns_int32) ? 0 : -1);
    if (t_i64 < 0) return none();
    const float* wp = nullptr;
    if (weight != Py_None) {
        Var* wv = nullptr;
        int dev_w = -1;
        if (!can_eager_cuda_var(weight, wv, dev_w, false) || dev_w != dev_x
                || wv->dtype() != ns_float32 || wv->shape.size() != 1 || wv->shape[0] != xv->shape[1])
            return none();
        wp = static_cast<const float*>(wv->mem_ptr);
    }
    int64 N = xv->shape[0], C = xv->shape[1];
    EagerCudaLaunchScope launch(dev_x);
    NanoVector out_shape = (red_mode == 0) ? NanoVector{N} : NanoVector{};
    VarPtr out = alloc_cuda_var(out_shape, ns_float32, dev_x, red_mode != 0);
    Allocator* talloc = get_allocator(Device{BackendId::Cuda, dev_x}, true);
    Allocation tmp_l(talloc, red_mode != 0 ? (size_t)N * sizeof(float) : 0);
    Allocation tmp_w(talloc, red_mode != 0 ? (size_t)N * sizeof(float) : 0);
    float* tl = red_mode != 0 ? static_cast<float*>(tmp_l.ptr) : nullptr;
    float* tw = red_mode != 0 ? static_cast<float*>(tmp_w.ptr) : nullptr;
    cuda_fast_nll_loss_f32(
        static_cast<const float*>(xv->mem_ptr), tv->mem_ptr, t_i64, wp,
        static_cast<float*>(out->mem_ptr), tl, tw,
        N, C, ignore_idx, red_mode, device_index_fault());
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)target; (void)weight; (void)ignore_idx; (void)red_mode;
    return none();
#endif
}

PyObject* cuda_eager_bce_with_logits(PyObject* x, PyObject* target, int red_mode) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    Var* tv = nullptr;
    int dev_x = -1, dev_t = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(target, tv, dev_t)) return none();
    if (dev_x != dev_t || xv->dtype() != ns_float32 || tv->dtype() != ns_float32) return none();
    if (xv->shape != tv->shape) return none();
    EagerCudaLaunchScope launch(dev_x);
    NanoVector out_shape = (red_mode == 0) ? xv->shape : NanoVector{};
    VarPtr out = alloc_cuda_var(out_shape, ns_float32, dev_x, red_mode != 0);
    int n_blocks = (int)std::min<int64>(std::max<int64>((xv->num + 255) / 256, 1), 256);
    Allocator* talloc = get_allocator(Device{BackendId::Cuda, dev_x}, true);
    Allocation tmp_p(talloc, red_mode != 0 ? (size_t)n_blocks * sizeof(float) : 0);
    float* part = red_mode != 0 ? static_cast<float*>(tmp_p.ptr) : nullptr;
    cuda_fast_bce_with_logits_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<const float*>(tv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        part, xv->num, n_blocks, red_mode);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)target; (void)red_mode;
    return none();
#endif
}

PyObject* cuda_eager_adaptive_avg_pool2d(PyObject* x, int64 oh, int64 ow) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32 || xv->shape.size() != 4) return none();
    if (oh <= 0 || ow <= 0) return none();
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var({xv->shape[0], xv->shape[1], oh, ow}, ns_float32, dev_id);
    cuda_fast_adaptive_avg_pool2d_f32(
        static_cast<const float*>(xv->mem_ptr), static_cast<float*>(out->mem_ptr),
        xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3], oh, ow);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)oh; (void)ow;
    return none();
#endif
}

PyObject* cuda_eager_avg_pool2d(PyObject* x, int64 kh, int64 kw, int64 sh, int64 sw,
    int64 ph, int64 pw, bool ceil_mode, bool count_include_pad) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32 || xv->shape.size() != 4) return none();
    int64 oh = pool_out_size_c(xv->shape[2], kh, sh, ph, ceil_mode);
    int64 ow = pool_out_size_c(xv->shape[3], kw, sw, pw, ceil_mode);
    if (oh <= 0 || ow <= 0) return none();
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var({xv->shape[0], xv->shape[1], oh, ow}, ns_float32, dev_id);
    cuda_fast_avg_pool2d_f32(
        static_cast<const float*>(xv->mem_ptr), static_cast<float*>(out->mem_ptr),
        xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3], oh, ow,
        kh, kw, sh, sw, ph, pw, count_include_pad ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)kh; (void)kw; (void)sh; (void)sw; (void)ph; (void)pw; (void)ceil_mode; (void)count_include_pad;
    return none();
#endif
}

PyObject* cuda_eager_avg_pool3d(PyObject* x, int64 kd, int64 kh, int64 kw,
    int64 sd, int64 sh, int64 sw, int64 pd, int64 ph, int64 pw,
    bool ceil_mode, bool count_include_pad) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32 || xv->shape.size() != 5) return none();
    int64 od = pool_out_size_c(xv->shape[2], kd, sd, pd, ceil_mode);
    int64 oh = pool_out_size_c(xv->shape[3], kh, sh, ph, ceil_mode);
    int64 ow = pool_out_size_c(xv->shape[4], kw, sw, pw, ceil_mode);
    if (od <= 0 || oh <= 0 || ow <= 0) return none();
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var({xv->shape[0], xv->shape[1], od, oh, ow}, ns_float32, dev_id);
    cuda_fast_avg_pool3d_f32(
        static_cast<const float*>(xv->mem_ptr), static_cast<float*>(out->mem_ptr),
        xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3], xv->shape[4],
        od, oh, ow, kd, kh, kw, sd, sh, sw, pd, ph, pw, count_include_pad ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)kd; (void)kh; (void)kw; (void)sd; (void)sh; (void)sw; (void)pd; (void)ph; (void)pw;
    (void)ceil_mode; (void)count_include_pad;
    return none();
#endif
}

PyObject* cuda_eager_grid_sample_2d(PyObject* x, PyObject* grid, int mode_id, int pad_id, bool align_corners) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    Var* gv = nullptr;
    int dev_x = -1, dev_g = -1;
    if (!can_eager_cuda_var(x, xv, dev_x) || !can_eager_cuda_var(grid, gv, dev_g)) return none();
    if (dev_x != dev_g || xv->dtype() != ns_float32 || gv->dtype() != ns_float32) return none();
    if (xv->shape.size() != 4 || gv->shape.size() != 4 || gv->shape[3] != 2 || xv->shape[0] != gv->shape[0]) return none();
    EagerCudaLaunchScope launch(dev_x);
    VarPtr out = alloc_cuda_var({xv->shape[0], xv->shape[1], gv->shape[1], gv->shape[2]}, ns_float32, dev_x);
    cuda_fast_grid_sample_2d_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<const float*>(gv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3],
        gv->shape[1], gv->shape[2], mode_id, pad_id, align_corners ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)grid; (void)mode_id; (void)pad_id; (void)align_corners;
    return none();
#endif
}

PyObject* cuda_eager_resize_bilinear(PyObject* x, int64 oh, int64 ow, bool align_corners, bool tf_mode) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32 || xv->shape.size() != 4) return none();
    if (oh <= 0 || ow <= 0) return none();
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var({xv->shape[0], xv->shape[1], oh, ow}, ns_float32, dev_id);
    cuda_fast_resize_bilinear_f32(
        static_cast<const float*>(xv->mem_ptr), static_cast<float*>(out->mem_ptr),
        xv->shape[0], xv->shape[1], xv->shape[2], xv->shape[3], oh, ow,
        align_corners ? 1 : 0, tf_mode ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)oh; (void)ow; (void)align_corners; (void)tf_mode;
    return none();
#endif
}

PyObject* cuda_eager_affine_grid_4d(PyObject* theta, int64 n, int64 h, int64 w, bool align_corners) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* tv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(theta, tv, dev_id) || tv->dtype() != ns_float32) return none();
    if (tv->shape.size() != 3 || tv->shape[0] != n || tv->shape[1] != 2 || tv->shape[2] != 3) return none();
    if (n <= 0 || h <= 0 || w <= 0) return none();
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var({n, h, w, 2}, ns_float32, dev_id);
    cuda_fast_affine_grid_4d_f32(
        static_cast<const float*>(tv->mem_ptr), static_cast<float*>(out->mem_ptr),
        n, h, w, align_corners ? 1 : 0);
    return wrap_like(theta, new VarHolder(std::move(out)));
#else
    (void)theta; (void)n; (void)h; (void)w; (void)align_corners;
    return none();
#endif
}

PyObject* cuda_eager_triu_tril(PyObject* x, int64 diagonal, bool is_lower) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    int nd = (int)xv->shape.size();
    if (nd < 2) return none();
    int64 rows = xv->shape[nd - 2], cols = xv->shape[nd - 1];
    int64 batch = xv->num / (rows * cols);
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, ns_float32, dev_id);
    cuda_fast_triu_tril_f32(
        static_cast<const float*>(xv->mem_ptr), static_cast<float*>(out->mem_ptr),
        batch, rows, cols, diagonal, is_lower ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)diagonal; (void)is_lower;
    return none();
#endif
}

PyObject* cuda_eager_trace(PyObject* x) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32 || xv->shape.size() != 2) return none();
    int64 rows = xv->shape[0], cols = xv->shape[1];
    int64 size = rows < cols ? rows : cols;
    if (size <= 0) return none();
    EagerCudaLaunchScope launch(dev_id);
    VarPtr out = alloc_cuda_var({}, ns_float32, dev_id, true);
    cuda_fast_trace_f32(
        static_cast<const float*>(xv->mem_ptr), static_cast<float*>(out->mem_ptr),
        size, cols + 1);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x;
    return none();
#endif
}

bool can_replace_pending_var(PyObject* x, PyObject* ignore_consumer) {
    if (!no_grad || keep_graph == 1 || !is_var(x)) return false;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* residual = holder->var;
    if (residual->holder != holder || holder->view || holder->views || holder->capture_record
            || residual->is_finished() || residual->mem_ptr || residual->share_src
            || residual->share_next || residual->num <= 0 || !residual->is_contiguous())
        return false;
    auto version = residual->peek_storage_version();
    if (version && (version->value.load(std::memory_order_relaxed)
            || version->externally_visible.load(std::memory_order_relaxed)))
        return false;
    Op* allowed_op = nullptr;
    if (ignore_consumer && ignore_consumer != Py_None) {
        if (!is_var(ignore_consumer)) return false;
        auto* ig_h = GET_RAW_PTR(VarHolder, ignore_consumer);
        Var* ig = ig_h->var;
        Op* op = ig->input();
        if (!op || ig->is_finished() || ig->mem_ptr
                || ig_h->view || ig_h->views || ig_h->capture_record)
            return false;
        allowed_op = op;
    }
    int64 expected_refs = 1;
    for (Op* consumer : residual->outputs()) {
        if (consumer != allowed_op) return false;
        ++expected_refs;
    }
    if (residual->liveness.backward.count() != expected_refs) return false;
    return true;
}

bool replace_pending_var(PyObject* target, PyObject* replacement, PyObject* ignore_consumer) {
    if (!can_replace_pending_var(target, ignore_consumer) || !is_var(replacement)) return false;
    auto* holder = GET_RAW_PTR(VarHolder, target);
    auto* rep_holder = GET_RAW_PTR(VarHolder, replacement);
    Var* residual = holder->var;
    Var* rep = rep_holder->var;
    if (rep_holder == holder || rep->holder != rep_holder || rep_holder->view
            || rep_holder->views || rep_holder->capture_record
            || rep->is_finished() || rep->mem_ptr || rep->share_src
            || rep->share_next || !rep->_outputs.empty()
            || rep->shape != residual->shape || rep->dtype() != residual->dtype()
            || rep->placement != residual->placement)
        return false;
    auto version = residual->peek_storage_version();
    if (version) rep->set_storage_version(move(version));
    holder->swap(rep_holder);
    return true;
}

bool can_replace_pending_var_training(PyObject* x) {
    if (no_grad || keep_graph == 1 || !is_var(x)) return false;
    auto* holder = GET_RAW_PTR(VarHolder, x);
    Var* residual = holder->var;
    if (residual->holder != holder || holder->view || holder->views || holder->capture_record
            || residual->is_finished() || residual->mem_ptr || residual->share_src
            || residual->share_next || residual->num <= 0 || !residual->is_contiguous()
            || residual->is_stop_grad())
        return false;
    auto version = residual->peek_storage_version();
    if (version && (version->value.load(std::memory_order_relaxed)
            || version->externally_visible.load(std::memory_order_relaxed)))
        return false;
    if (!residual->_outputs.empty()) return false;
    if (residual->liveness.backward.count() != 1) return false;
    return true;
}

bool replace_pending_var_training(PyObject* target, PyObject* replacement) {
    if (!can_replace_pending_var_training(target) || !is_var(replacement)) return false;
    auto* holder = GET_RAW_PTR(VarHolder, target);
    auto* rep_holder = GET_RAW_PTR(VarHolder, replacement);
    Var* residual = holder->var;
    Var* rep = rep_holder->var;
    bool rep_is_tape = rep->input() && rep->input()->is_op(get_op_id("tape"));
    if (rep_holder == holder || rep->holder != rep_holder || rep_holder->view
            || rep_holder->views || rep_holder->capture_record
            || rep->is_finished() || rep->mem_ptr
            || (rep->share_src && !rep_is_tape)
            || rep->share_next || !rep->_outputs.empty()
            || rep->is_stop_grad() != residual->is_stop_grad()
            || rep->shape != residual->shape || rep->dtype() != residual->dtype()
            || rep->placement != residual->placement)
        return false;
    auto version = residual->peek_storage_version();
    if (version) rep->set_storage_version(move(version));
    holder->swap(rep_holder);
    return true;
}

#if defined(IS_CUDA) && !defined(IS_COREX)
namespace {
inline int eager_fp_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}
} // namespace
#endif

PyObject* cuda_eager_layer_norm(PyObject* x, PyObject* weight, PyObject* bias, double eps) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    int dt_id = eager_fp_dtype_id(xv->dtype());
    if (dt_id < 0 || xv->shape.size() < 1) return none();
    int64 hidden = xv->shape[xv->shape.size() - 1];
    if (hidden <= 0) return none();
    const void* wp = nullptr;
    if (weight != Py_None) {
        Var* wv = nullptr;
        int dev_w = -1;
        if (!can_eager_cuda_var(weight, wv, dev_w) || dev_w != dev_id
                || wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != hidden)
            return none();
        wp = wv->mem_ptr;
    }
    const void* bp = nullptr;
    if (bias != Py_None) {
        Var* bv = nullptr;
        int dev_b = -1;
        if (!can_eager_cuda_var(bias, bv, dev_b) || dev_b != dev_id
                || bv->dtype() != xv->dtype() || bv->shape.size() != 1 || bv->shape[0] != hidden)
            return none();
        bp = bv->mem_ptr;
    }
    int64 rows = xv->num / hidden;
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id);
    cuda_fast_layer_norm(xv->mem_ptr, wp, bp, out->mem_ptr, rows, hidden, static_cast<float>(eps), dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)weight; (void)bias; (void)eps;
    return none();
#endif
}

PyObject* cuda_eager_silu(PyObject* x) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    int dt_id = eager_fp_dtype_id(xv->dtype());
    if (dt_id < 0) return none();
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id, xv->shape.size() == 0);
    cuda_fast_silu(xv->mem_ptr, out->mem_ptr, xv->num, dt_id);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x;
    return none();
#endif
}

PyObject* cuda_eager_cumminmax(PyObject* x, int dim, bool is_min) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    int nd = (int)xv->shape.size();
    if (nd == 0) return none();
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) return none();
    int64 outer = 1, inner = 1;
    for (int i = 0; i < dim; ++i) outer *= xv->shape[i];
    int64 dim_size = xv->shape[dim];
    for (int i = dim + 1; i < nd; ++i) inner *= xv->shape[i];
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr vals = alloc_cuda_var(xv->shape, ns_float32, dev_id);
    VarPtr idxs = alloc_cuda_var(xv->shape, ns_int64, dev_id);
    cuda_fast_cumminmax_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(vals->mem_ptr),
        static_cast<int64_t*>(idxs->mem_ptr),
        outer, dim_size, inner, is_min ? 1 : 0);
    PyObject* py_val = wrap_like(x, new VarHolder(std::move(vals)));
    if (!py_val) return nullptr;
    PyObject* py_idx = wrap_like(x, new VarHolder(std::move(idxs)));
    if (!py_idx) { Py_DECREF(py_val); return nullptr; }
    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, py_val);
    PyTuple_SET_ITEM(tup, 1, py_idx);
    return tup;
#else
    (void)x; (void)dim; (void)is_min;
    return none();
#endif
}

PyObject* cuda_eager_histc(PyObject* x, int64 bins, double min_val, double max_val) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32) return none();
    if (bins <= 0 || !(max_val > min_val)) return none();
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var({bins}, ns_float32, dev_id);
    cuda_fast_histc_f32(
        static_cast<const float*>(xv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        xv->num, bins, static_cast<float>(min_val), static_cast<float>(max_val));
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)bins; (void)min_val; (void)max_val;
    return none();
#endif
}

PyObject* cuda_eager_cross(PyObject* a, PyObject* b, int dim) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* av = nullptr;
    Var* bv = nullptr;
    int dev_a = -1, dev_b = -1;
    if (!can_eager_cuda_var(a, av, dev_a) || !can_eager_cuda_var(b, bv, dev_b)) return none();
    if (dev_a != dev_b || av->dtype() != ns_float32 || bv->dtype() != ns_float32) return none();
    if (av->shape != bv->shape) return none();
    int nd = (int)av->shape.size();
    if (nd == 0) return none();
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd || av->shape[dim] != 3) return none();
    int64 outer = 1, inner = 1;
    for (int i = 0; i < dim; ++i) outer *= av->shape[i];
    for (int i = dim + 1; i < nd; ++i) inner *= av->shape[i];
    EagerCudaStreamScope stream_scope(dev_a);
    VarPtr out = alloc_cuda_var(av->shape, ns_float32, dev_a);
    cuda_fast_cross_f32(
        static_cast<const float*>(av->mem_ptr),
        static_cast<const float*>(bv->mem_ptr),
        static_cast<float*>(out->mem_ptr),
        outer, inner);
    return wrap_like(a, new VarHolder(std::move(out)));
#else
    (void)a; (void)b; (void)dim;
    return none();
#endif
}

PyObject* cuda_eager_dot(PyObject* a, PyObject* b) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* av = nullptr;
    Var* bv = nullptr;
    int dev_a = -1, dev_b = -1;
    if (!can_eager_cuda_var(a, av, dev_a) || !can_eager_cuda_var(b, bv, dev_b)) return none();
    if (dev_a != dev_b || av->dtype() != bv->dtype()) return none();
    int dt_id = eager_fp_dtype_id(av->dtype());
    if (dt_id < 0 || av->shape.size() != 1 || bv->shape.size() != 1 || av->shape[0] != bv->shape[0])
        return none();
    int64 n = av->shape[0];
    if (n <= 0) return none();
    EagerCudaStreamScope stream_scope(dev_a);
    VarPtr out = alloc_cuda_var({}, av->dtype(), dev_a, true);
    int64 elems_per_block = (dt_id == 0) ? 1024 : 512;
    int n_blocks = (int)std::min<int64>(std::max<int64>((n + elems_per_block - 1) / elems_per_block, 1), 256);
    Allocator* talloc = get_allocator(Device{BackendId::Cuda, dev_a}, true);
    Allocation tmp_p(talloc, (size_t)n_blocks * sizeof(float));
    float* part = static_cast<float*>(tmp_p.ptr);
    if (dt_id == 0) {
        cuda_fast_dot_f32(
            static_cast<const float*>(av->mem_ptr),
            static_cast<const float*>(bv->mem_ptr),
            static_cast<float*>(out->mem_ptr), part, n, n_blocks);
    } else {
        cuda_fast_dot_16f(av->mem_ptr, bv->mem_ptr, out->mem_ptr, part, n, n_blocks, dt_id == 2 ? 1 : 0);
    }
    return wrap_like(a, new VarHolder(std::move(out)));
#else
    (void)a; (void)b;
    return none();
#endif
}

PyObject* cuda_eager_where(PyObject* cond, PyObject* a, PyObject* b) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* cv = nullptr;
    Var* av = nullptr;
    Var* bv = nullptr;
    int dev_c = -1, dev_a = -1, dev_b = -1;
    if (!can_eager_cuda_var(cond, cv, dev_c, false)
            || !can_eager_cuda_var(a, av, dev_a)
            || !can_eager_cuda_var(b, bv, dev_b))
        return none();
    if (dev_c != dev_a || dev_a != dev_b) return none();
    if (cv->dtype() != ns_bool && cv->dtype() != ns_uint8) return none();
    if (av->dtype() != bv->dtype()) return none();
    int eb = (int)av->dsize();
    if (eb != 1 && eb != 2 && eb != 4 && eb != 8) return none();
    if (cv->shape != av->shape || av->shape != bv->shape) return none();
    EagerCudaStreamScope stream_scope(dev_a);
    VarPtr out = alloc_cuda_var(av->shape, av->dtype(), dev_a, av->shape.size() == 0);
    cuda_fast_where(
        static_cast<const uint8_t*>(cv->mem_ptr),
        av->mem_ptr, bv->mem_ptr, out->mem_ptr, av->num, eb);
    return wrap_like(a, new VarHolder(std::move(out)));
#else
    (void)cond; (void)a; (void)b;
    return none();
#endif
}

PyObject* cuda_eager_stack(PyObject* tensors, int dim) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!(PyList_CheckExact(tensors) || PyTuple_CheckExact(tensors))) return none();
    PyObjHolder seq(PySequence_Fast(tensors, "tensors"));
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.obj);
    if (n < 2 || n > 8) return none();
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    Var* first = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(items[0], first, dev_id)) return none();
    int eb = (int)first->dsize();
    if (eb != 1 && eb != 2 && eb != 4 && eb != 8) return none();
    int nd = (int)first->shape.size();
    int d = dim < 0 ? dim + nd + 1 : dim;
    if (d < 0 || d > nd) return none();
    const void* ptrs[8];
    int64_t dim_bytes[8];
    ptrs[0] = first->mem_ptr;
    for (Py_ssize_t i = 1; i < n; ++i) {
        Var* vi = nullptr;
        int dev_i = -1;
        if (!can_eager_cuda_var(items[i], vi, dev_i) || dev_i != dev_id
                || vi->dtype() != first->dtype() || vi->shape != first->shape)
            return none();
        ptrs[i] = vi->mem_ptr;
    }
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < d; ++i) outer *= first->shape[i];
    for (int i = d; i < nd; ++i) inner *= first->shape[i];
    int64_t chunk_bytes = inner * eb;
    for (Py_ssize_t i = 0; i < n; ++i) dim_bytes[i] = chunk_bytes;
    NanoVector out_shape;
    for (int i = 0; i < d; ++i) out_shape.push_back(first->shape[i]);
    out_shape.push_back((int64)n);
    for (int i = d; i < nd; ++i) out_shape.push_back(first->shape[i]);
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(out_shape, first->dtype(), dev_id);
    cuda_fast_cat_n_contig(ptrs, dim_bytes, (int)n, out->mem_ptr, outer);
    return wrap_like(items[0], new VarHolder(std::move(out)));
#else
    (void)tensors; (void)dim;
    return none();
#endif
}

PyObject* cuda_eager_avg_pool1d(PyObject* x, int64 k, int64 s, int64 p,
    bool ceil_mode, bool count_include_pad) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id) || xv->dtype() != ns_float32 || xv->shape.size() != 3)
        return none();
    int64 ol = pool_out_size_c(xv->shape[2], k, s, p, ceil_mode);
    if (ol <= 0) return none();
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var({xv->shape[0], xv->shape[1], ol}, ns_float32, dev_id);
    cuda_fast_avg_pool2d_f32(
        static_cast<const float*>(xv->mem_ptr), static_cast<float*>(out->mem_ptr),
        xv->shape[0], xv->shape[1], 1, xv->shape[2], 1, ol,
        1, k, 1, s, 0, p, count_include_pad ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)k; (void)s; (void)p; (void)ceil_mode; (void)count_include_pad;
    return none();
#endif
}

PyObject* cuda_eager_rms_norm(PyObject* x, PyObject* weight, double eps, bool round_before_weight) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    Var* xv = nullptr;
    int dev_id = -1;
    if (!can_eager_cuda_var(x, xv, dev_id)) return none();
    int dt_id = eager_fp_dtype_id(xv->dtype());
    if (dt_id < 0 || xv->shape.size() < 1) return none();
    int64 hidden = xv->shape[xv->shape.size() - 1];
    if (hidden <= 0) return none();
    const void* wp = nullptr;
    if (weight != Py_None) {
        Var* wv = nullptr;
        int dev_w = -1;
        if (!can_eager_cuda_var(weight, wv, dev_w) || dev_w != dev_id
                || wv->dtype() != xv->dtype() || wv->shape.size() != 1 || wv->shape[0] != hidden)
            return none();
        wp = wv->mem_ptr;
    }
    int64 rows = xv->num / hidden;
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var(xv->shape, xv->dtype(), dev_id);
    cuda_fast_rms_norm(
        xv->mem_ptr, wp, out->mem_ptr, rows, hidden, static_cast<float>(eps),
        dt_id, round_before_weight ? 1 : 0);
    return wrap_like(x, new VarHolder(std::move(out)));
#else
    (void)x; (void)weight; (void)eps; (void)round_before_weight;
    return none();
#endif
}

PyObject* cuda_eager_arange_i64(int64 start, int64 length, int64 step,
    PyObject* tensor_type, int dev_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || length < 0 || !PyType_Check(tensor_type))
        return none();
    if (dev_id < 0) dev_id = current_device();
    if (dev_id < 0) dev_id = 0;
    EagerCudaStreamScope stream_scope(dev_id);
    VarPtr out = alloc_cuda_var({length}, ns_int64, dev_id);
    if (length > 0) {
        cuda_fast_arange_i64(static_cast<int64_t*>(out->mem_ptr), start, step, length);
    }
    PyTensorFrontendScope scope(reinterpret_cast<PyTypeObject*>(tensor_type));
    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
#else
    (void)start; (void)length; (void)step; (void)tensor_type; (void)dev_id;
    return none();
#endif
}

#if defined(IS_CUDA) && !defined(IS_COREX)
static PyObject* cuda_fast_empty_args(PyObject* const* args, Py_ssize_t n,
    const char* dtype_name, PyObject* tensor_type, int dev_id) {
    if (keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || !dtype_name || !PyType_Check(tensor_type) || n <= 0)
        return none();
    NanoString dtype;
    if (strcmp(dtype_name, "float32") == 0) dtype = ns_float32;
    else if (strcmp(dtype_name, "float16") == 0) dtype = ns_float16;
    else if (strcmp(dtype_name, "bfloat16") == 0) dtype = ns_bfloat16;
    else if (strcmp(dtype_name, "float64") == 0) dtype = ns_float64;
    else if (strcmp(dtype_name, "int64") == 0) dtype = ns_int64;
    else if (strcmp(dtype_name, "int32") == 0) dtype = ns_int32;
    else if (strcmp(dtype_name, "int16") == 0) dtype = ns_int16;
    else if (strcmp(dtype_name, "int8") == 0) dtype = ns_int8;
    else if (strcmp(dtype_name, "uint8") == 0) dtype = ns_uint8;
    else if (strcmp(dtype_name, "bool") == 0) dtype = ns_bool;
    else return none();

    NanoVector shape;
    PyObject* const* dims = args;
    Py_ssize_t ndim = n;
    if (n == 1 && (PyTuple_Check(args[0]) || PyList_CheckExact(args[0]))) {
        ndim = Py_SIZE(args[0]);
        dims = PySequence_Fast_ITEMS(args[0]);
    }
    if (ndim <= 0 || ndim > 10) return none();
    int64 total = 1;
    for (Py_ssize_t i = 0; i < ndim; ++i) {
        int64 dim = 0;
        if (!exact_int(dims[i], dim) || dim <= 0) {
            PyErr_Clear();
            return none();
        }
        if (total > std::numeric_limits<int64>::max() / dim) return none();
        total *= dim;
        shape.push_back(dim);
    }
    if (total > std::numeric_limits<int64>::max() / static_cast<int64>(dtype.dsize()))
        return none();

    int cur_dev = current_device();
    if (cur_dev < 0) cur_dev = 0;
    if (dev_id < 0) dev_id = cur_dev;
    if (dev_id != cur_dev) return none();

    FastEagerCudaScope entry(dev_id, false);
    VarPtr out = alloc_cuda_var(shape, dtype, dev_id);
    PyObjHolder result(make_py_var_typed(
        reinterpret_cast<PyTypeObject*>(tensor_type), std::move(out), false));
    if (!result.obj) return nullptr;
    static PyObject* k_ext_mutable = PyUnicode_InternFromString("_jittor_torch_ext_mutable");
    if (PyObject_SetAttr(result.obj, k_ext_mutable, Py_True) < 0) return nullptr;
    return result.release();
}
#endif

PyObject* cuda_fast_empty(PyObject* shape_obj, const char* dtype_name,
    PyObject* tensor_type, int dev_id) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    PyObject* arg = shape_obj;
    return cuda_fast_empty_args(&arg, 1, dtype_name, tensor_type, dev_id);
#else
    (void)shape_obj; (void)dtype_name; (void)tensor_type; (void)dev_id;
    return none();
#endif
}

namespace {
#if PY_VERSION_HEX >= 0x03090000
PyObject* empty_kw_device = nullptr;
PyObject* empty_kw_dtype = nullptr;
PyObject* empty_kw_requires_grad = nullptr;
PyObject* empty_fresh_key = nullptr;
PyObject* empty_fimpls_key = nullptr;
PyObject* empty_name_key = nullptr;
PyObject* empty_type_attr = nullptr;
PyObject* empty_index_attr = nullptr;

#if defined(IS_CUDA) && !defined(IS_COREX)
int parse_cuda_dev_c(PyObject* dev) {
    static PyObject* k_cuda = PyUnicode_InternFromString("cuda");
    if (dev == k_cuda) return -1;
    if (PyUnicode_CheckExact(dev)) {
        const char* s = PyUnicode_AsUTF8(dev);
        if (!s) { PyErr_Clear(); return -2; }
        if (strcmp(s, "cuda") == 0) return -1;
        if (strncmp(s, "cuda:", 5) == 0 && s[5] != '\0') {
            char* end = nullptr;
            long v = strtol(s + 5, &end, 10);
            if (end && *end == '\0' && v >= 0 && v < 1024) return static_cast<int>(v);
        }
        return -2;
    }
    PyObject* dev_type = PyObject_GetAttr(dev, empty_type_attr);
    if (!dev_type) { PyErr_Clear(); return -2; }
    bool is_cuda = dev_type == k_cuda
        || (PyUnicode_CheckExact(dev_type) && strcmp(PyUnicode_AsUTF8(dev_type), "cuda") == 0);
    Py_DECREF(dev_type);
    if (!is_cuda) return -2;
    PyObject* idx = PyObject_GetAttr(dev, empty_index_attr);
    if (!idx) { PyErr_Clear(); return -1; }
    int res = -2;
    if (idx == Py_None) res = -1;
    else if (PyLong_CheckExact(idx)) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(idx, &overflow);
        if (!overflow && v >= 0 && v < 1024) res = static_cast<int>(v);
    }
    Py_DECREF(idx);
    return res;
}
#endif

PyObject* eager_empty_call(PyObject* state, PyObject* const* args, Py_ssize_t n, PyObject* keywords) {
    if (PREDICT_BRANCH_NOT_TAKEN(!eager_mean_checked)) install_eager_mean_if_ready();
    PyObject* fallback = PyTuple_GET_ITEM(state, 0);
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (n >= 1 && keywords) {
        Py_ssize_t nkw = PyTuple_GET_SIZE(keywords);
        if (nkw >= 1 && nkw <= 3) {
            PyObject* tensor_type = PyTuple_GET_ITEM(state, 1);
            PyObject* factories_dict = PyTuple_GET_ITEM(state, 2);
            PyObject* orig_fresh = PyTuple_GET_ITEM(state, 3);
            PyObject* dtype_cache = PyTuple_GET_ITEM(state, 4);
            PyObject* default_impl = PyTuple_GET_ITEM(state, 5);
            PyObject* ctx_state = PyTuple_GET_ITEM(state, 6);
            if (PyDict_GetItem(factories_dict, empty_fresh_key) == orig_fresh) {
                PyObject* dev = nullptr;
                PyObject* req_dtype = nullptr;
                bool ok = true;
                for (Py_ssize_t k = 0; k < nkw; ++k) {
                    PyObject* kw = PyTuple_GET_ITEM(keywords, k);
                    PyObject* val = args[n + k];
                    if (kw == empty_kw_device || (PyUnicode_CheckExact(kw) && PyUnicode_Compare(kw, empty_kw_device) == 0)) {
                        dev = val;
                    } else if (kw == empty_kw_dtype || (PyUnicode_CheckExact(kw) && PyUnicode_Compare(kw, empty_kw_dtype) == 0)) {
                        req_dtype = val;
                    } else if (kw == empty_kw_requires_grad || (PyUnicode_CheckExact(kw) && PyUnicode_Compare(kw, empty_kw_requires_grad) == 0)) {
                        if (val != Py_False) { ok = false; break; }
                    } else {
                        ok = false; break;
                    }
                }
                if (ok && dev && dev != Py_None && req_dtype && req_dtype != Py_None) {
                    int dev_id = parse_cuda_dev_c(dev);
                    if (dev_id >= -1) {
                        const char* dt_cstr = nullptr;
                        if (PyUnicode_CheckExact(req_dtype)) {
                            dt_cstr = PyUnicode_AsUTF8(req_dtype);
                        } else {
                            PyObject* cached = PyDict_GetItem(dtype_cache, req_dtype);
                            if (cached && PyUnicode_CheckExact(cached))
                                dt_cstr = PyUnicode_AsUTF8(cached);
                        }
                        if (dt_cstr) {
                            PyObject* fimpls = PyDict_GetItem(ctx_state, empty_fimpls_key);
                            PyObject* cur_impl_borrowed = nullptr;
                            PyObjHolder cur_impl_owned;
                            if (fimpls) {
                                if (PyDict_CheckExact(fimpls)) {
                                    cur_impl_borrowed = PyDict_GetItem(fimpls, empty_name_key);
                                } else {
                                    cur_impl_owned.assign(PyObject_GetItem(fimpls, empty_name_key));
                                    if (!cur_impl_owned.obj) PyErr_Clear();
                                    cur_impl_borrowed = cur_impl_owned.obj;
                                }
                            }
                            if (cur_impl_borrowed == default_impl) {
                                try {
                                    GraphEntryScope entry{true};
                                    PyObject* res = cuda_fast_empty_args(
                                        args, n, dt_cstr, tensor_type, dev_id);
                                    if (!res) return nullptr;
                                    if (res != Py_None) return res;
                                    Py_DECREF(res);
                                } catch (const std::exception& error) {
                                    if (!PyErr_Occurred())
                                        PyErr_SetString(python_error_class(error), error.what());
                                    return nullptr;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)state;
#endif
    return PyObject_Vectorcall(fallback, args, size_t(n), keywords);
}
#endif
} // namespace

PyObject* make_fast_empty(PyObject* fallback, PyObject* tensor_type,
    PyObject* factories_dict, PyObject* orig_fresh_empty,
    PyObject* dtype_cache, PyObject* default_impl, PyObject* ctx_state) {
#if PY_VERSION_HEX >= 0x03090000
    if (!empty_kw_device) {
        empty_kw_device = PyUnicode_InternFromString("device");
        empty_kw_dtype = PyUnicode_InternFromString("dtype");
        empty_kw_requires_grad = PyUnicode_InternFromString("requires_grad");
        empty_fresh_key = PyUnicode_InternFromString("_fresh_cuda_empty");
        empty_fimpls_key = PyUnicode_InternFromString("factory_implementations");
        empty_name_key = PyUnicode_InternFromString("empty");
        empty_type_attr = PyUnicode_InternFromString("type");
        empty_index_attr = PyUnicode_InternFromString("index");
    }
    static PyMethodDef empty_method = {
        "empty", reinterpret_cast<PyCFunction>(eager_empty_call),
        METH_FASTCALL | METH_KEYWORDS, nullptr};
    PyObjHolder state(PyTuple_Pack(7, fallback, tensor_type, factories_dict,
        orig_fresh_empty, dtype_cache, default_impl, ctx_state));
    if (!state.obj) return nullptr;
    PyObjHolder owner(PyObject_GetAttrString(fallback, "__module__"));
    if (!owner.obj) PyErr_Clear();
    return PyCFunction_NewEx(&empty_method, state.obj, owner.obj);
#else
    (void)tensor_type; (void)factories_dict; (void)orig_fresh_empty;
    (void)dtype_cache; (void)default_impl; (void)ctx_state;
    Py_INCREF(fallback);
    return fallback;
#endif
}

static bool cuda_fast_copy_impl(PyObject* dst_obj, PyObject* src_obj) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!no_grad || keep_graph || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !runtime_use_cuda() || accelerator_backend_id() != BackendId::Cuda
            || !is_plain_frontend_var(dst_obj) || !is_plain_frontend_var(src_obj))
        return false;
    auto* dst_holder = GET_RAW_PTR(VarHolder, dst_obj);
    auto* src_holder = GET_RAW_PTR(VarHolder, src_obj);
    Var* dst = dst_holder->var;
    Var* src = src_holder->var;
    if (!dst->mem_ptr || !dst->is_finished() || !dst->allocator
            || !dst->allocator->is_cuda() || !dst->is_contiguous()
            || dst->num <= 0
            || dst->dtype() != src->dtype() || dst->shape != src->shape)
        return false;
    if (dst->placement.explicit_backend && dst->placement.device.backend != BackendId::Cuda)
        return false;
    if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Cuda)
        return false;
    if (dst_holder->view || dst_holder->views || dst->share_src
            || dst->capture_owners || !dst->_outputs.empty())
        return false;
    auto ver = dst->peek_storage_version();
    if (ver && (ver.use_count() > 2
            || ver->externally_visible.load(std::memory_order_relaxed)))
        return false;
    {
        std::lock_guard<std::mutex> guard(share_ring_mutex());
        if (dst->share_next) return false;
    }

    const int dev_id = dst->device_id < 0
        ? allocation_device(dst->allocator).index : dst->device_id;
    if (dev_id < 0) return false;
    Var* sv = src;
    if (!sv->is_finished() && has_op("clone")) {
        static OpId clone_id = get_op_id("clone");
        while (sv && !sv->is_finished()) {
            Op* op = sv->input();
            if (!op || !op->is_op(clone_id) || op->_inputs.empty()) break;
            if (op_has_control_deps(op)) return false;
            Var* prev = op->inputs().front();
            if (!prev || prev->shape != dst->shape || prev->dtype() != dst->dtype()
                    || !prev->is_contiguous())
                return false;
            sv = prev;
        }
    }
    const void* src_ptr = nullptr;
    Allocator* src_alloc = nullptr;
    size_t src_allocation = 0;
    if (sv->mem_ptr && sv->is_finished()) {
        if (!sv->allocator || !sv->allocator->is_cuda() || !sv->is_contiguous())
            return false;
        const int src_dev = sv->device_id < 0
            ? allocation_device(sv->allocator).index : sv->device_id;
        if (src_dev != dev_id) return false;
        src_ptr = sv->mem_ptr;
        src_alloc = sv->allocator;
        src_allocation = sv->allocation;
    } else if (!sv->is_finished() && sv->is_contiguous() && sv->share_src) {
        // Pending zero-copy contiguous storage view (e.g. `src[:n]`) over an
        // already-materialized contiguous CUDA tensor on the same device.
        Op* sop = sv->input();
        static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
        if (!sop || op_has_control_deps(sop)
                || (!sop->is_op(op_ids::getitem())
                    && !(has_op("reshape") && sop->is_op(reshape_id))))
            return false;
        Var* base = sv->share_src;
        if (!base->mem_ptr || !base->is_finished() || !base->allocator
                || !base->allocator->is_cuda() || !base->is_contiguous())
            return false;
        // Walk every skipped view producer between `sv` and `base` so a control
        // dependency attached to any intermediate view cannot be bypassed.
        Var* cur = sv;
        int hops = 0;
        while (cur && cur != base && !cur->is_finished()) {
            if (++hops > 16) return false;
            Op* cur_op = cur->input();
            if (!cur_op || op_has_control_deps(cur_op) || cur_op->_inputs.empty())
                return false;
            cur = cur_op->inputs().front();
        }
        if (cur != base) return false;
        const int base_dev = base->device_id < 0
            ? allocation_device(base->allocator).index : base->device_id;
        if (base_dev != dev_id) return false;
        if (sv->share_offset + static_cast<size_t>(sv->size) > static_cast<size_t>(base->size))
            return false;
        src_ptr = static_cast<const char*>(base->mem_ptr) + sv->share_offset;
        src_alloc = base->allocator;
        src_allocation = base->allocation;
    } else {
        return false;
    }

    if (dst->mem_ptr != src_ptr && dst->allocator == src_alloc
            && dst->allocation == src_allocation) {
        auto dst_addr = reinterpret_cast<uintptr_t>(dst->mem_ptr);
        auto src_addr = reinterpret_cast<uintptr_t>(src_ptr);
        if (!(dst_addr + dst->size <= src_addr || src_addr + dst->size <= dst_addr))
            return false;
    }

    if (ver) dst->note_storage_mutation();
    ++*dst_holder->ensure_autograd_alias()->version;
    if (dst->mem_ptr == src_ptr) return true;

    Device dev{BackendId::Cuda, dev_id};
    EagerCudaStreamScope stream_scope(dev_id);
    backend_copy_async(dst->mem_ptr, dev, src_ptr, dev, dst->size,
                       backend_stream(dev, BackendStreamKind::Compute));
    return true;
#else
    (void)dst_obj; (void)src_obj;
    return false;
#endif
}

bool cuda_fast_copy(PyObject* dst_obj, PyObject* src_obj) {
    return cuda_fast_copy_impl(dst_obj, src_obj);
}

#if defined(IS_CUDA) && !defined(IS_COREX)
namespace {
Var* skip_pending_clones(Var* v) {
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    if (!has_op("clone")) return v;
    while (v && !v->is_finished()) {
        Op* op = v->input();
        if (!op || !op->is_op(clone_id) || op->_inputs.empty() || op_has_control_deps(op)) break;
        v = op->inputs().front();
    }
    return v;
}

bool unwrap_repeated_kv_heads(Var* tensor, VarPtr& out_src, int64& out_group) {
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    if (!has_op("reshape")) return false;
    tensor = skip_pending_clones(tensor);
    if (!tensor || tensor->is_finished()) return false;
    Op* r_op = tensor->input();
    if (!r_op || !r_op->is_op(reshape_id) || r_op->_inputs.empty() || op_has_control_deps(r_op)) return false;
    Var* expanded = skip_pending_clones(r_op->inputs().front());
    if (!expanded || expanded->is_finished()) return false;
    Op* e_op = expanded->input();
    if (e_op && e_op->is_op(op_ids::contiguous()) && !e_op->_inputs.empty() && !op_has_control_deps(e_op)) {
        expanded = skip_pending_clones(e_op->inputs().front());
        if (!expanded || expanded->is_finished()) return false;
        e_op = expanded->input();
    }
    if (!e_op || !e_op->is_op(op_ids::broadcast_to()) || e_op->_inputs.empty() || op_has_control_deps(e_op)) return false;
    if (expanded->shape.size() != 5 || tensor->shape.size() != 4) return false;
    int64 b = expanded->shape[0], heads = expanded->shape[1], group = expanded->shape[2],
          length = expanded->shape[3], dim = expanded->shape[4];
    if (tensor->shape[0] != b || tensor->shape[1] != heads * group
            || tensor->shape[2] != length || tensor->shape[3] != dim)
        return false;
    Var* unsqueezed = skip_pending_clones(e_op->inputs().front());
    if (!unsqueezed || unsqueezed->shape.size() != 5
            || unsqueezed->shape[0] != b || unsqueezed->shape[1] != heads
            || unsqueezed->shape[2] != 1 || unsqueezed->shape[3] != length
            || unsqueezed->shape[4] != dim)
        return false;
    if (!unsqueezed->is_finished()) {
        Op* u_op = unsqueezed->input();
        if (u_op && u_op->is_op(op_ids::getitem()) && !u_op->_inputs.empty() && !op_has_control_deps(u_op)) {
            Var* src = skip_pending_clones(u_op->inputs().front());
            if (src && src->shape.size() == 4
                    && src->shape[0] == b && src->shape[1] == heads
                    && src->shape[2] == length && src->shape[3] == dim) {
                out_src = VarPtr(src);
                out_group = group;
                return true;
            }
        }
    }
    static auto make_reshape_sdpa = op_constructor<VarPtr, Var*, NanoVector>("reshape");
    out_src = make_reshape_sdpa(unsqueezed, {b, heads, length, dim});
    out_group = group;
    return true;
}

inline bool sdpa_var_on_cuda(const Var* v) {
    if (v->placement.explicit_backend)
        return v->placement.device.backend == BackendId::Cuda;
    auto ambient = current_tensor_placement();
    return !ambient.explicit_backend || ambient.device.backend == BackendId::Cuda;
}
} // namespace
#endif

PyObject* fast_sdpa_decode(PyObject* q, PyObject* k, PyObject* v, PyObject* attn_mask,
    double dropout_p, bool is_causal, PyObject* scale_obj, bool enable_gqa,
    PyObject* default_impl) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!no_grad || dropout_p != 0.0 || !runtime_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda
            || !is_var(q) || !is_var(k) || !is_var(v)
            || !has_op("sdpa_decode"))
        return none();
    static uint64_t sdpa_epoch = 0;
    static PyObject* sdpa_cached_impl = nullptr;
    static bool sdpa_sole_ok = false;
    uint64_t cur_epoch = kernel_registry_epoch();
    if (sdpa_epoch != cur_epoch || sdpa_cached_impl != default_impl) {
        sdpa_epoch = cur_epoch;
        sdpa_cached_impl = default_impl;
        sdpa_sole_ok = kernel_cuda_sole_candidate("nn.sdpa_decode", default_impl);
    }
    if (!sdpa_sole_ok) return none();
    Var* qv = GET_RAW_PTR(VarHolder, q)->var;
    Var* kv = GET_RAW_PTR(VarHolder, k)->var;
    Var* vv = GET_RAW_PTR(VarHolder, v)->var;
    if (qv->shape.size() != 4 || qv->shape[2] != 1
            || kv->shape.size() != 4 || vv->shape.size() != 4)
        return none();
    int64 B = qv->shape[0], Hq = qv->shape[1], D = qv->shape[3];
    int64 Hkv = kv->shape[1], S = kv->shape[2];
    if ((is_causal && S > 1) || B <= 0 || Hq <= 0 || Hkv <= 0 || S <= 0 || D <= 0 || D > 256)
        return none();
    if (kv->shape[0] != B || kv->shape[3] != D
            || vv->shape[0] != B || vv->shape[1] != Hkv
            || vv->shape[2] != S || vv->shape[3] != D)
        return none();
    NanoString dt = qv->dtype();
    if ((dt != ns_bfloat16 && dt != ns_float16 && dt != ns_float32)
            || kv->dtype() != dt || vv->dtype() != dt)
        return none();
    if (!sdpa_var_on_cuda(qv) || !sdpa_var_on_cuda(kv) || !sdpa_var_on_cuda(vv))
        return none();
    Var* mv = nullptr;
    if (attn_mask != Py_None) {
        if (!is_var(attn_mask)) return none();
        mv = GET_RAW_PTR(VarHolder, attn_mask)->var;
        NanoString mdt = mv->dtype();
        if (mdt != ns_bool && mdt != ns_float32 && mdt != ns_float16 && mdt != ns_bfloat16)
            return none();
        if (!sdpa_var_on_cuda(mv)) return none();
        int mnd = (int)mv->shape.size();
        if (mnd < 1 || mnd > 4) return none();
        int64 ms[4] = {1, 1, 1, 1};
        for (int i = 0; i < mnd; ++i) ms[4 - mnd + i] = mv->shape[i];
        if ((ms[0] != 1 && ms[0] != B) || (ms[1] != 1 && ms[1] != Hq)
                || ms[2] != 1 || (ms[3] != 1 && ms[3] != S))
            return none();
    }
    double eff_scale = 0.0;
    if (scale_obj != Py_None) {
        if (!(PyFloat_Check(scale_obj) || PyLong_Check(scale_obj))) return none();
        eff_scale = PyFloat_AsDouble(scale_obj);
        if (PyErr_Occurred() || eff_scale == 0.0) { PyErr_Clear(); return none(); }
    }
    VarPtr unwrapped_k, unwrapped_v;
    if (Hkv != Hq) {
        if (!enable_gqa || (Hq % Hkv) != 0) return none();
    } else {
        int64 gk = 0, gv = 0;
        if (unwrap_repeated_kv_heads(kv, unwrapped_k, gk)
                && unwrap_repeated_kv_heads(vv, unwrapped_v, gv)
                && gk == gv && unwrapped_k->shape[1] > 0
                && (Hq % unwrapped_k->shape[1]) == 0) {
            kv = unwrapped_k.ptr;
            vv = unwrapped_v.ptr;
        }
    }
    static auto make_sdpa3 = op_constructor<VarPtr, Var*, Var*, Var*, float64>("sdpa_decode");
    static auto make_sdpa4 = op_constructor<VarPtr, Var*, Var*, Var*, Var*, float64>("sdpa_decode");
    PyTensorFrontendScope scope(q, nullptr, 0, false);
    VarPtr out = mv ? make_sdpa4(qv, kv, vv, mv, eff_scale) : make_sdpa3(qv, kv, vv, eff_scale);
    return to_py_object<VarHolder*>(new VarHolder(std::move(out)));
#else
    (void)q; (void)k; (void)v; (void)attn_mask; (void)dropout_p;
    (void)is_causal; (void)scale_obj; (void)enable_gqa; (void)default_impl;
    return none();
#endif
}

PyObject* cuda_eager_gather_rows_2d(PyObject* x_obj, PyObject* idx_obj, bool leading_none) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    if (!no_grad || amp_reg || keep_graph || save_mem || profiler_enable
            || !is_var(x_obj) || !is_var(idx_obj)
            || !FastMeanNvrtc::instance().available)
        Py_RETURN_NONE;
    Var* x = GET_RAW_PTR(VarHolder, x_obj)->var;
    Var* idx = GET_RAW_PTR(VarHolder, idx_obj)->var;
    if (x->dtype() != ns_float32 || x->shape.size() != 2 || idx->shape.size() != 1)
        Py_RETURN_NONE;
    const NanoString idt = idx->dtype();
    if (idt != ns_int64 && idt != ns_int32) Py_RETURN_NONE;
    const int64 N = x->shape[0];
    const int64 E = idx->shape[0];
    const int64 C = x->shape[1];
    if (E > 0 && (N <= 0 || C <= 0)) Py_RETURN_NONE;
    Var* xr = unwrap_ready_cuda_view(x);
    Var* ir = unwrap_ready_cuda_view(idx);
    if (!xr || !ir) Py_RETURN_NONE;
    NanoVector out_shape;
    if (leading_none) out_shape.push_back_check_overflow(1);
    out_shape.push_back_check_overflow(E);
    out_shape.push_back_check_overflow(C);
    Var* inputs[] = {xr, ir};
    const int64 packed_n = (N << 1) | (idt == ns_int32 ? 1 : 0);
    auto out = try_eager_cuda_code(out_shape, ns_float32, inputs, 2,
        {run_eager_gather_rows_2d_f32, C, packed_n}, "cuda_eager_gather_rows");
    if (!out) Py_RETURN_NONE;
    return make_py_var_typed(Py_TYPE(x_obj), move(out), false);
#else
    (void)x_obj; (void)idx_obj; (void)leading_none;
    Py_RETURN_NONE;
#endif
}

PyObject* cuda_eager_gather_pairs_2d(PyObject* x_obj, PyObject* idx0_obj, PyObject* idx1_obj,
                                     bool trailing_none) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    if (!no_grad || amp_reg || keep_graph || save_mem || profiler_enable
            || !is_var(x_obj) || !is_var(idx0_obj) || !is_var(idx1_obj)
            || !FastMeanNvrtc::instance().available)
        Py_RETURN_NONE;
    Var* x = GET_RAW_PTR(VarHolder, x_obj)->var;
    Var* i0 = GET_RAW_PTR(VarHolder, idx0_obj)->var;
    Var* i1 = GET_RAW_PTR(VarHolder, idx1_obj)->var;
    if (x->dtype() != ns_float32 || x->shape.size() != 2
            || i0->shape.size() != 1 || i1->shape.size() != 1
            || i0->shape[0] != i1->shape[0])
        Py_RETURN_NONE;
    const NanoString d0 = i0->dtype(), d1 = i1->dtype();
    if ((d0 != ns_int64 && d0 != ns_int32) || (d1 != ns_int64 && d1 != ns_int32))
        Py_RETURN_NONE;
    const int64 N = x->shape[0];
    const int64 K = x->shape[1];
    const int64 E = i0->shape[0];
    if (E > 0 && (N <= 0 || K <= 0)) Py_RETURN_NONE;
    Var* xr = unwrap_ready_cuda_view(x);
    Var* i0r = unwrap_ready_cuda_view(i0);
    Var* i1r = unwrap_ready_cuda_view(i1);
    if (!xr || !i0r || !i1r) Py_RETURN_NONE;
    NanoVector out_shape;
    out_shape.push_back_check_overflow(E);
    if (trailing_none) out_shape.push_back_check_overflow(1);
    Var* inputs[] = {xr, i0r, i1r};
    const int64 packed_n = (N << 1) | (d0 == ns_int32 ? 1 : 0);
    const int64 packed_k = (K << 1) | (d1 == ns_int32 ? 1 : 0);
    auto out = try_eager_cuda_code(out_shape, ns_float32, inputs, 3,
        {run_eager_gather_pairs_2d_f32, packed_n, packed_k},
        "cuda_eager_gather_pairs");
    if (!out) Py_RETURN_NONE;
    return make_py_var_typed(Py_TYPE(x_obj), move(out), false);
#else
    (void)x_obj; (void)idx0_obj; (void)idx1_obj; (void)trailing_none;
    Py_RETURN_NONE;
#endif
}

PyObject* cuda_eager_index_add_inplace(PyObject* x_obj, int dim, PyObject* idx_obj,
                                       PyObject* src_obj, double alpha) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    if (!no_grad || amp_reg || keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire)
            || dim != 0
            || !is_var(x_obj) || !is_var(idx_obj) || !is_var(src_obj)
            || !FastMeanNvrtc::instance().available)
        Py_RETURN_NONE;
    VarHolder* xh = GET_RAW_PTR(VarHolder, x_obj);
    Var* x = xh->var;
    Var* idx = GET_RAW_PTR(VarHolder, idx_obj)->var;
    Var* src = GET_RAW_PTR(VarHolder, src_obj)->var;
    if (xh->view || xh->views || x->share_next || x->capture_owners || xh->get_requires_grad()
            || x->flag(VarFlags::_kept) || x->flag(VarFlags::_execution_failed)
            || !x->_outputs.empty())
        Py_RETURN_NONE;
    static PyObject* data_owner_key = PyUnicode_InternFromString("_torch_data_owner");
    PyObject** xd = _PyObject_GetDictPtr(x_obj);
    if (xd && *xd && PyDict_GetItem(*xd, data_owner_key)) Py_RETURN_NONE;
    if (x->dtype() != ns_float32 || src->dtype() != ns_float32
            || x->shape.size() != 2 || src->shape.size() != 2 || idx->shape.size() != 1)
        Py_RETURN_NONE;
    const NanoString idt = idx->dtype();
    if (idt != ns_int64 && idt != ns_int32) Py_RETURN_NONE;
    const int64 N = x->shape[0], C = x->shape[1], E = idx->shape[0];
    if (src->shape[0] != E || src->shape[1] != C) Py_RETURN_NONE;
    if (E == 0) {
        Py_INCREF(x_obj);
        return x_obj;
    }
    if (N <= 0 || C <= 0) Py_RETURN_NONE;
    const auto placement = x->placement;
    if (!placement.explicit_backend || placement.device.backend != BackendId::Cuda
            || placement.device.index != current_device()
            || placement.device.index < 0 || placement.device.index >= 64)
        Py_RETURN_NONE;
    const int dev_id = placement.device.index;
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend && ambient != placement) Py_RETURN_NONE;
    auto ready_cuda = [&](Var* v) -> Var* {
        Var* r = unwrap_ready_cuda_view(v);
        if (!r || r->flag(VarFlags::_kept) || r->flag(VarFlags::_execution_failed)
                || r->placement != placement || r->device_id != dev_id)
            return nullptr;
        return r;
    };
    Var* idx_r = ready_cuda(idx);
    if (!idx_r) Py_RETURN_NONE;

    // Resolve src: either finished (E, C) or pending binary.multiply(val, scale_col).
    Var* val = nullptr;
    Var* scale = nullptr;
    if (Var* src_r = ready_cuda(src)) {
        val = src_r;
    } else if (!src->is_finished()) {
        static const auto clone_id = get_op_id("clone");
        static const auto reshape_id = get_op_id("reshape");
        Var* cur = src;
        if (cur->input() && cur->input()->is_op(clone_id)
                && cur->input()->_inputs.size() == 1 && !op_has_control_deps(cur->input()))
            cur = cur->input()->input(0);
        Op* mop = cur->is_finished() ? nullptr : cur->input();
        if (!mop || !mop->is_op(op_ids::binary()) || mop->ns != ns_multiply
                || mop->_inputs.size() != 2 || op_has_control_deps(mop))
            Py_RETURN_NONE;
        auto unwrap_scale = [&](Var* v) -> Var* {
            if (!v || v->dtype() != ns_float32
                    || v->shape.size() != 2 || v->shape[0] != E || v->shape[1] != C)
                return nullptr;
            // Peel at most 2 shape-preserving clone/reshape ops on (E, C).
            for (int hop = 0; hop < 2 && !v->is_finished(); ++hop) {
                Op* op = v->input();
                if (!op || op->_inputs.size() != 1 || op_has_control_deps(op)) return nullptr;
                if (op->is_op(op_ids::broadcast_to())) break;
                if (!op->is_op(clone_id) && !op->is_op(reshape_id)) return nullptr;
                Var* in0 = op->input(0);
                if (!in0 || in0->dtype() != ns_float32
                        || in0->shape.size() != 2 || in0->shape[0] != E || in0->shape[1] != C)
                    return nullptr;
                v = in0;
            }
            if (C == 1 && v->shape.size() == 2 && v->shape[0] == E && v->shape[1] == 1) {
                if (Var* r = ready_cuda(v)) return r;
            }
            if (v->is_finished()) return nullptr;
            Op* op = v->input();
            if (!op || !op->is_op(op_ids::broadcast_to())
                    || op->_inputs.size() != 1 || op_has_control_deps(op))
                return nullptr;
            auto* bop = static_cast<BroadcastToOp*>(op);
            // Require a row-scale broadcast: output axis 0 must not be broadcast
            // (when E > 1) and output axis 1 must be broadcast (when C > 1).
            if ((E > 1 && (bop->bcast_mask & 1u) != 0)
                    || (C > 1 && (bop->bcast_mask & 2u) == 0))
                return nullptr;
            Var* in_s = bop->input(0);
            if (!in_s || in_s->dtype() != ns_float32) return nullptr;
            const bool valid_row_shape =
                (in_s->shape.size() == 1 && in_s->shape[0] == E)
                || (in_s->shape.size() == 2 && in_s->shape[0] == E && in_s->shape[1] == 1);
            if (!valid_row_shape) return nullptr;
            return ready_cuda(in_s);
        };
        Var* l = mop->input(0);
        Var* r = mop->input(1);
        Var* sc = unwrap_scale(r);
        Var* vv = nullptr;
        if (sc) { vv = l; }
        else { sc = unwrap_scale(l); vv = r; }
        Var* vr = (sc && vv && vv->dtype() == ns_float32 && vv->shape.size() == 2
                && vv->shape[0] == E && vv->shape[1] == C) ? ready_cuda(vv) : nullptr;
        if (!vr) Py_RETURN_NONE;
        val = vr;
        scale = sc;
    } else {
        Py_RETURN_NONE;
    }

    // Check whether x is already finished or a pending zero-fill.
    bool x_pending_zero = false;
    if (x->is_finished() && !x->flag(VarFlags::_kept) && !x->flag(VarFlags::_execution_failed)
            && x->mem_ptr && x->allocator && x->allocator->is_cuda()
            && x->placement == placement && x->device_id == dev_id && x->is_contiguous()) {
        x_pending_zero = false;
    } else if (!x->is_finished()) {
        float cval = 1.0f;
        if (!extract_pending_host_f32(x, cval) || cval != 0.0f) Py_RETURN_NONE;
        x_pending_zero = true;
    } else {
        Py_RETURN_NONE;
    }

    VarPtr fresh_x;
    {
        TryExecutorEntryScope entry;
        if (!entry.owns) Py_RETURN_NONE;
        backend_compute_stream_acquire();
        float* dst_ptr = nullptr;
        if (x_pending_zero) {
            fresh_x = alloc_cuda_var(x->shape, ns_float32, dev_id, false);
            if (!FastMeanNvrtc::instance().memset_zero_async(
                    fresh_x->mem_ptr, static_cast<size_t>(fresh_x->num) * sizeof(float), dev_id)) {
                Py_RETURN_NONE;
            }
            dst_ptr = fresh_x->ptr<float>();
        } else {
            dst_ptr = x->ptr<float>();
        }
        const float alpha_f = static_cast<float>(alpha);
        const int has_scale = scale ? 1 : 0;
        const int has_alpha = (alpha_f != 1.0f) ? 1 : 0;
        const int idx_i32 = (idt == ns_int32) ? 1 : 0;
        bool ok = FastMeanNvrtc::instance().launch_index_add_dim0_f32(
            dst_ptr, idx_r->mem_ptr, val->ptr<float>(),
            scale ? scale->ptr<float>() : nullptr,
            E, N, C, alpha_f, has_scale, has_alpha, idx_i32, dev_id);
        backend_compute_stream_release(1ull << dev_id);
        if (!ok) Py_RETURN_NONE;
        if (fresh_x) fresh_x->finish_pending_liveness();
    }
    if (fresh_x) {
        VarHolder* tmp = new VarHolder(move(fresh_x));
        xh->assign(tmp);
        delete tmp;
    } else {
        xh->record_inplace_write();
    }
    Py_INCREF(x_obj);
    return x_obj;
#else
    (void)x_obj; (void)dim; (void)idx_obj; (void)src_obj; (void)alpha;
    Py_RETURN_NONE;
#endif
}

PyObject* cuda_upload_packed_slices_i64(PyObject* arr_obj, PyObject* bounds_obj,
                                        PyObject* tensor_type, int dev_id) {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    if (!no_grad || amp_reg || keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire)
            || !FastMeanNvrtc::instance().available
            || !PyType_Check(tensor_type)
            || dev_id < 0 || dev_id >= 64 || dev_id != current_device())
        Py_RETURN_NONE;
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend
            && (ambient.device.backend != BackendId::Cuda || ambient.device.index != dev_id))
        Py_RETURN_NONE;
    Py_buffer view;
    if (PyObject_GetBuffer(arr_obj, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    if (view.ndim != 2 || !view.shape || view.shape[0] != 2 || view.itemsize != 8) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    const int64 nnz = static_cast<int64>(view.shape[1]);
    if (nnz < 0) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    PyObjHolder seq(PySequence_Fast(bounds_obj, "bounds"));
    if (!seq.obj) {
        PyErr_Clear();
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    const Py_ssize_t n_bounds = PySequence_Fast_GET_SIZE(seq.obj);
    if (n_bounds < 2) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    const Py_ssize_t n_buckets = n_bounds - 1;
    std::vector<int64> bounds(static_cast<size_t>(n_bounds));
    PyObject** items = PySequence_Fast_ITEMS(seq.obj);
    for (Py_ssize_t i = 0; i < n_bounds; ++i) {
        long long v = PyLong_AsLongLong(items[i]);
        if (v == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            PyBuffer_Release(&view);
            Py_RETURN_NONE;
        }
        bounds[static_cast<size_t>(i)] = static_cast<int64>(v);
        if (v < 0 || v > nnz || (i > 0 && bounds[static_cast<size_t>(i)] < bounds[static_cast<size_t>(i - 1)])) {
            PyBuffer_Release(&view);
            Py_RETURN_NONE;
        }
    }
    if (bounds[static_cast<size_t>(n_buckets)] != nnz) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }

    VarPtr packed;
    std::vector<VarPtr> r0s;
    std::vector<VarPtr> r1s;
    r0s.reserve(static_cast<size_t>(n_buckets));
    r1s.reserve(static_cast<size_t>(n_buckets));
    {
        TryExecutorEntryScope entry;
        if (!entry.owns) {
            PyBuffer_Release(&view);
            Py_RETURN_NONE;
        }
        backend_compute_stream_acquire();
        NanoVector pshape;
        pshape.push_back_check_overflow(2);
        pshape.push_back_check_overflow(nnz);
        packed = alloc_cuda_var(pshape, ns_int64, dev_id, false);
        bool copy_ok = true;
        if (nnz > 0) {
            copy_ok = FastMeanNvrtc::instance().memcpy_htod_async(
                packed->mem_ptr, view.buf, static_cast<size_t>(2 * nnz) * sizeof(int64), dev_id);
        }
        backend_compute_stream_release(1ull << dev_id);
        if (!copy_ok) {
            PyBuffer_Release(&view);
            Py_RETURN_NONE;
        }
        Device dev{BackendId::Cuda, dev_id};
        auto make_slice = [&](int64 len, size_t byte_off) -> VarPtr {
            NanoVector sshape;
            sshape.push_back_check_overflow(len);
            VarPtr vp(sshape, ns_int64);
            vp->placement = TensorPlacement(dev);
            vp->device_id = dev_id;
            vp->set_flag(VarFlags::_stop_fuse, 1);
            vp->set_stop_grad();
            if (len > 0) {
                vp->share_with(packed.ptr, byte_off);
                vp->alloc(packed->allocator);
            } else {
                vp->alloc(packed->allocator);
            }
            vp->finish_pending_liveness();
            return vp;
        };
        for (Py_ssize_t bk = 0; bk < n_buckets; ++bk) {
            const int64 s = bounds[static_cast<size_t>(bk)];
            const int64 len = bounds[static_cast<size_t>(bk + 1)] - s;
            r0s.push_back(make_slice(len, static_cast<size_t>(s) * sizeof(int64)));
            r1s.push_back(make_slice(len, static_cast<size_t>(nnz + s) * sizeof(int64)));
        }
    }
    PyBuffer_Release(&view);

    PyTypeObject* ttype = reinterpret_cast<PyTypeObject*>(tensor_type);
    PyObjHolder packed_py(make_py_var_typed(ttype, move(packed), false));
    if (!packed_py.obj) return nullptr;
    PyObjHolder pairs_py(PyList_New(n_buckets));
    if (!pairs_py.obj) return nullptr;
    for (Py_ssize_t bk = 0; bk < n_buckets; ++bk) {
        PyObjHolder p0(make_py_var_typed(ttype, move(r0s[static_cast<size_t>(bk)]), false));
        PyObjHolder p1(make_py_var_typed(ttype, move(r1s[static_cast<size_t>(bk)]), false));
        if (!p0.obj || !p1.obj) return nullptr;
        PyObject* tup = PyTuple_New(2);
        if (!tup) return nullptr;
        PyTuple_SET_ITEM(tup, 0, p0.release());
        PyTuple_SET_ITEM(tup, 1, p1.release());
        PyList_SET_ITEM(pairs_py.obj, bk, tup);
    }
    PyObject* res = PyTuple_New(2);
    if (!res) return nullptr;
    PyTuple_SET_ITEM(res, 0, packed_py.release());
    PyTuple_SET_ITEM(res, 1, pairs_py.release());
    return res;
#else
    (void)arr_obj; (void)bounds_obj; (void)tensor_type; (void)dev_id;
    Py_RETURN_NONE;
#endif
}

bool module_state_valid(PyObject* members, PyObject* list_containers,
    PyObject* dict_containers, PyObject* parameters, PyObject* pointers,
    PyObject* grads) {
    if (!PyList_CheckExact(members) || !PyList_CheckExact(list_containers)
            || !PyList_CheckExact(dict_containers) || !PyList_CheckExact(parameters)
            || !PyList_CheckExact(pointers) || !PyList_CheckExact(grads))
        return false;

    static PyObject* k_is_train = PyUnicode_InternFromString("is_train");
    static PyObject* k_hook_table_created = PyUnicode_InternFromString("_hook_table_created");
    static PyObject* k_fwd_pre_hooks = PyUnicode_InternFromString("_forward_pre_hooks");
    static PyObject* k_fwd_hooks = PyUnicode_InternFromString("_forward_hooks");
    static PyObject* k_in_bwd_hooks = PyUnicode_InternFromString("_input_backward_hooks");
    static PyObject* k_out_bwd_hooks = PyUnicode_InternFromString("_output_backward_hooks");
    static PyObject* k_full_bwd_hooks = PyUnicode_InternFromString("_full_backward_hooks");
    static PyObject* k_forward = PyUnicode_InternFromString("forward");
    static PyObject* k_execute = PyUnicode_InternFromString("execute");
    static PyObject* k_fsdp_state = PyUnicode_InternFromString("_fsdp_state");
    static PyObject* k_hf_hook = PyUnicode_InternFromString("_hf_hook");

    const auto eq_id = [](PyObject* obj, PyObject* expected_id) -> bool {
        unsigned long long exp = PyLong_AsUnsignedLongLong(expected_id);
        if (exp == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        return static_cast<uintptr_t>(exp) == reinterpret_cast<uintptr_t>(obj);
    };
    const auto eq_key = [](PyObject* a, PyObject* b) -> bool {
        if (a == b) return true;
        int rc = PyObject_RichCompareBool(a, b, Py_EQ);
        if (rc < 0) {
            PyErr_Clear();
            return false;
        }
        return rc == 1;
    };

    const Py_ssize_t n_members = PyList_GET_SIZE(members);
    for (Py_ssize_t i = 0; i < n_members; ++i) {
        PyObject* item = PyList_GET_ITEM(members, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 6) return false;
        PyObject* weak = PyTuple_GET_ITEM(item, 0);
        PyObject* exp_cls = PyTuple_GET_ITEM(item, 1);
        PyObject* exp_keys = PyTuple_GET_ITEM(item, 2);
        PyObject* exp_vals = PyTuple_GET_ITEM(item, 3);
        PyObject* exp_fwd = PyTuple_GET_ITEM(item, 4);
        PyObject* exp_exec = PyTuple_GET_ITEM(item, 5);
        if (!PyWeakref_CheckRef(weak) || !PyTuple_CheckExact(exp_keys)
                || !PyTuple_CheckExact(exp_vals))
            return false;
        PyObject* child = PyWeakref_GetObject(weak);
        if (!child || child == Py_None || reinterpret_cast<PyObject*>(Py_TYPE(child)) != exp_cls)
            return false;
        PyObject** dict_ptr = _PyObject_GetDictPtr(child);
        if (!dict_ptr || !*dict_ptr || !PyDict_CheckExact(*dict_ptr)) return false;
        PyObject* attrs = *dict_ptr;

        PyObject* is_train = PyDict_GetItem(attrs, k_is_train);
        if (!is_train) is_train = _PyType_Lookup(Py_TYPE(child), k_is_train);
        if (!is_train) return false;
        if (is_train != Py_False) {
            int truthy = PyObject_IsTrue(is_train);
            if (truthy != 0) {
                if (truthy < 0) PyErr_Clear();
                return false;
            }
        }

        PyObject* hook_flag = PyDict_GetItem(attrs, k_hook_table_created);
        if (!hook_flag) hook_flag = _PyType_Lookup(Py_TYPE(child), k_hook_table_created);
        if (hook_flag && hook_flag != Py_False) {
            int ht = PyObject_IsTrue(hook_flag);
            if (ht < 0) {
                PyErr_Clear();
                return false;
            }
            if (ht != 0) {
                PyObject* const hook_keys[5] = {
                    k_fwd_pre_hooks, k_fwd_hooks, k_in_bwd_hooks, k_out_bwd_hooks, k_full_bwd_hooks
                };
                for (int h = 0; h < 5; ++h) {
                    PyObject* hdict = PyDict_GetItem(attrs, hook_keys[h]);
                    if (hdict) {
                        int non_empty = PyObject_IsTrue(hdict);
                        if (non_empty != 0) {
                            if (non_empty < 0) PyErr_Clear();
                            return false;
                        }
                    }
                }
            }
        }

        PyObject* cur_fwd = _PyType_Lookup(Py_TYPE(child), k_forward);
        if ((cur_fwd ? cur_fwd : Py_None) != exp_fwd) return false;
        PyObject* cur_exec = _PyType_Lookup(Py_TYPE(child), k_execute);
        if (cur_exec != exp_exec) return false;

        if (PyDict_GetItem(attrs, k_forward)
                || PyDict_GetItem(attrs, k_fsdp_state)
                || PyDict_GetItem(attrs, k_hf_hook))
            return false;

        const Py_ssize_t n_attrs = PyTuple_GET_SIZE(exp_keys);
        if (PyDict_GET_SIZE(attrs) != n_attrs || PyTuple_GET_SIZE(exp_vals) != n_attrs)
            return false;
        Py_ssize_t pos = 0, idx = 0;
        PyObject *k = nullptr, *v = nullptr;
        while (PyDict_Next(attrs, &pos, &k, &v)) {
            if (idx >= n_attrs
                    || !eq_key(k, PyTuple_GET_ITEM(exp_keys, idx))
                    || !eq_id(v, PyTuple_GET_ITEM(exp_vals, idx)))
                return false;
            ++idx;
        }
        if (idx != n_attrs) return false;
    }

    const Py_ssize_t n_lists = PyList_GET_SIZE(list_containers);
    for (Py_ssize_t i = 0; i < n_lists; ++i) {
        PyObject* item = PyList_GET_ITEM(list_containers, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 2) return false;
        PyObject* lst = PyTuple_GET_ITEM(item, 0);
        PyObject* exp_ids = PyTuple_GET_ITEM(item, 1);
        if (!PyList_CheckExact(lst) || !PyTuple_CheckExact(exp_ids)) return false;
        const Py_ssize_t n = PyTuple_GET_SIZE(exp_ids);
        if (PyList_GET_SIZE(lst) != n) return false;
        for (Py_ssize_t j = 0; j < n; ++j)
            if (!eq_id(PyList_GET_ITEM(lst, j), PyTuple_GET_ITEM(exp_ids, j)))
                return false;
    }

    const Py_ssize_t n_dicts = PyList_GET_SIZE(dict_containers);
    for (Py_ssize_t i = 0; i < n_dicts; ++i) {
        PyObject* item = PyList_GET_ITEM(dict_containers, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 3) return false;
        PyObject* dct = PyTuple_GET_ITEM(item, 0);
        PyObject* exp_keys = PyTuple_GET_ITEM(item, 1);
        PyObject* exp_ids = PyTuple_GET_ITEM(item, 2);
        if (!PyDict_CheckExact(dct) || !PyTuple_CheckExact(exp_keys)
                || !PyTuple_CheckExact(exp_ids))
            return false;
        const Py_ssize_t n = PyTuple_GET_SIZE(exp_keys);
        if (PyDict_GET_SIZE(dct) != n || PyTuple_GET_SIZE(exp_ids) != n) return false;
        Py_ssize_t pos = 0, idx = 0;
        PyObject *k = nullptr, *v = nullptr;
        while (PyDict_Next(dct, &pos, &k, &v)) {
            if (idx >= n
                    || !eq_key(k, PyTuple_GET_ITEM(exp_keys, idx))
                    || !eq_id(v, PyTuple_GET_ITEM(exp_ids, idx)))
                return false;
            ++idx;
        }
        if (idx != n) return false;
    }

    const Py_ssize_t n_params = PyList_GET_SIZE(parameters);
    if (PyList_GET_SIZE(pointers) != n_params || PyList_GET_SIZE(grads) != n_params)
        return false;
    for (Py_ssize_t i = 0; i < n_params; ++i) {
        PyObject* p_obj = PyList_GET_ITEM(parameters, i);
        if (!PyObject_TypeCheck(p_obj, &PyjtVarHolder.ht_type)) return false;
        auto* holder = GET_RAW_PTR(VarHolder, p_obj);
        long long exp_ptr = PyLong_AsLongLong(PyList_GET_ITEM(pointers, i));
        if (exp_ptr == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        bool exp_grad = (PyList_GET_ITEM(grads, i) == Py_True);
        if (holder->var_ptr() != static_cast<int64>(exp_ptr)
                || holder->get_requires_grad() != exp_grad)
            return false;
    }
    return true;
}

PyObject* region_tensor_specs(PyObject* tensors) {
    if (!PyList_CheckExact(tensors)) Py_RETURN_NONE;
    const Py_ssize_t n = PyList_GET_SIZE(tensors);
    PyObjHolder out(PyTuple_New(n));
    if (!out.obj) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* obj = PyList_GET_ITEM(tensors, i);
        if (!PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
        auto* holder = GET_RAW_PTR(VarHolder, obj);
        Var* v = holder->var;
        if (!v || !v->is_contiguous()) Py_RETURN_NONE;

        const Py_ssize_t ndim = static_cast<Py_ssize_t>(v->shape.size());
        PyObjHolder shape_t(PyTuple_New(ndim));
        PyObjHolder strides_t(PyTuple_New(ndim));
        if (!shape_t.obj || !strides_t.obj) return nullptr;
        for (Py_ssize_t d = 0; d < ndim; ++d) {
            PyObject* s = PyLong_FromLongLong(static_cast<long long>(v->shape[static_cast<size_t>(d)]));
            PyObject* st = PyLong_FromLongLong(static_cast<long long>(v->storage_stride(static_cast<uint>(d))));
            if (!s || !st) {
                Py_XDECREF(s);
                Py_XDECREF(st);
                return nullptr;
            }
            PyTuple_SET_ITEM(shape_t.obj, d, s);
            PyTuple_SET_ITEM(strides_t.obj, d, st);
        }

        PyObjHolder entry(PyTuple_New(7));
        if (!entry.obj) return nullptr;
        PyObject* ttype = reinterpret_cast<PyObject*>(Py_TYPE(obj));
        Py_INCREF(ttype);
        PyObject* dtype_id = PyLong_FromUnsignedLong(static_cast<unsigned long>(v->dtype().data));
        PyObject* backend_id = PyLong_FromLong(static_cast<long>(holder->placement_backend()));
        PyObject* dev_id = PyLong_FromLong(static_cast<long>(holder->device_id()));
        PyObject* req_grad = holder->get_requires_grad() ? Py_True : Py_False;
        Py_INCREF(req_grad);
        if (!dtype_id || !backend_id || !dev_id) {
            Py_DECREF(ttype);
            Py_XDECREF(dtype_id);
            Py_XDECREF(backend_id);
            Py_XDECREF(dev_id);
            Py_DECREF(req_grad);
            return nullptr;
        }
        PyTuple_SET_ITEM(entry.obj, 0, ttype);
        PyTuple_SET_ITEM(entry.obj, 1, shape_t.release());
        PyTuple_SET_ITEM(entry.obj, 2, dtype_id);
        PyTuple_SET_ITEM(entry.obj, 3, backend_id);
        PyTuple_SET_ITEM(entry.obj, 4, dev_id);
        PyTuple_SET_ITEM(entry.obj, 5, strides_t.release());
        PyTuple_SET_ITEM(entry.obj, 6, req_grad);
        PyTuple_SET_ITEM(out.obj, i, entry.release());
    }
    return out.release();
}

} // namespace jittor
