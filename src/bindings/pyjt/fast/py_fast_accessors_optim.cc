#include "bindings/pyjt/fast/py_fast_internal.h"
#include "mem/allocator/sfrl_allocator.h"
#include <algorithm>
#ifdef IS_ROCM
#include <hip/hip_runtime.h>
#endif

namespace jittor {
using namespace compat_fast_detail;

bool pending_cuda_code_is(VarHolder* value, const string& source, const string& header) {
    auto* var = value->var;
    auto* op = var->input();
    if (var->is_finished() || !op || !op->is_op(get_op_id("code"))) return false;
    const auto* code = static_cast<const CodeOp*>(op);
    return code->cuda_src == source && code->cuda_header == header;
}

bool pending_cuda_code_data_eq(VarHolder* value, const string& key, int64 expected) {
    auto* var = value->var;
    auto* op = var->input();
    if (var->is_finished() || !op || !op->is_op(get_op_id("code"))) return false;
    const auto* code = static_cast<const CodeOp*>(op);
    auto it = code->data.find(key);
    return it != code->data.end() && it->second == expected;
}

PyObject* rocm_device_properties(int device) {
#ifdef IS_ROCM
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || device < 0 || device >= count) {
        Py_RETURN_NONE;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
        Py_RETURN_NONE;
    }
    int warp_size = prop.warpSize;
    int shared_per_block = static_cast<int>(prop.sharedMemPerBlock);
    int l2_cache_size = prop.l2CacheSize;
    int sm_count = prop.multiProcessorCount;
    int regs_per_mp = 0;
    int attr_val = 0;
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeWarpSize, device) == hipSuccess
            && (attr_val == 32 || attr_val == 64)) {
        warp_size = attr_val;
    }
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeMaxSharedMemoryPerBlock, device) == hipSuccess
            && attr_val > 0) {
        shared_per_block = attr_val;
    }
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeL2CacheSize, device) == hipSuccess
            && attr_val > 0) {
        l2_cache_size = attr_val;
    }
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeMultiprocessorCount, device) == hipSuccess
            && attr_val > 0) {
        sm_count = attr_val;
    }
    if (hipDeviceGetAttribute(&attr_val, hipDeviceAttributeMaxRegistersPerMultiprocessor, device) == hipSuccess
            && attr_val > 0) {
        regs_per_mp = attr_val;
    }
    PyObjHolder out(PyDict_New());
    if (!out.obj) return nullptr;
    auto set_str = [&](const char* k, const char* v) -> bool {
        PyObjHolder val(PyUnicode_FromString(v ? v : ""));
        return val.obj && PyDict_SetItemString(out.obj, k, val.obj) == 0;
    };
    auto set_i64 = [&](const char* k, long long v) -> bool {
        PyObjHolder val(PyLong_FromLongLong(v));
        return val.obj && PyDict_SetItemString(out.obj, k, val.obj) == 0;
    };
    auto set_u64 = [&](const char* k, unsigned long long v) -> bool {
        PyObjHolder val(PyLong_FromUnsignedLongLong(v));
        return val.obj && PyDict_SetItemString(out.obj, k, val.obj) == 0;
    };
    if (!set_str("name", prop.name)
            || !set_str("gcn_arch_name", prop.gcnArchName)
            || !set_i64("major", prop.major)
            || !set_i64("minor", prop.minor)
            || !set_u64("total_memory", static_cast<unsigned long long>(prop.totalGlobalMem))
            || !set_i64("multi_processor_count", sm_count)
            || !set_i64("warp_size", warp_size)
            || !set_i64("shared_memory_per_block", shared_per_block)
            || !set_u64("shared_memory_per_multiprocessor",
                        static_cast<unsigned long long>(prop.maxSharedMemoryPerMultiProcessor))
            || !set_i64("l2_cache_size", l2_cache_size)
            || !set_i64("max_threads_per_block", prop.maxThreadsPerBlock)
            || !set_i64("max_threads_per_multi_processor", prop.maxThreadsPerMultiProcessor)
            || !set_i64("regs_per_multiprocessor", regs_per_mp)
            || !set_i64("is_integrated", prop.integrated)
            || !set_i64("is_multi_gpu_board", prop.isMultiGpuBoard)) {
        return nullptr;
    }
    return out.release();
#else
    (void)device;
    Py_RETURN_NONE;
#endif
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

PyObject* pending_host_scalar(VarHolder* value) {
    if (!value || !value->var) Py_RETURN_NONE;
    Var* v = value->var;
    static const auto clone_id = get_op_id("clone");
    NanoString cast_chain[4];
    int n_casts = 0;
    for (int hop = 0; hop < 4; ++hop) {
        if (v->is_finished()) break;
        Op* op = v->input();
        if (!op || op_has_control_deps(op)) Py_RETURN_NONE;
        if (op->is_op(op_ids::unary()) && op->ns == ns_cast && op->_inputs.size() == 1) {
            cast_chain[n_casts++] = v->dtype();
            v = op->input(0);
            continue;
        }
        if ((op->is_op(clone_id) || op->is_op(op_ids::broadcast_to()))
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
    for (int ci = n_casts - 1; ci >= 0; --ci) {
        const NanoString dst = cast_chain[ci];
        if (dst == ns_float64) {
            continue;
        } else if (dst == ns_float32) {
            out = static_cast<double>(static_cast<float>(out));
        } else if (dst == ns_bool) {
            out = (out != 0.0) ? 1.0 : 0.0;
        } else if (dst == ns_int32) {
            if (!(out >= -2147483648.0 && out <= 2147483647.0)) Py_RETURN_NONE;
            out = static_cast<double>(static_cast<int32>(out));
        } else if (dst == ns_int64) {
            if (!(out >= -9007199254740992.0 && out <= 9007199254740992.0)) Py_RETURN_NONE;
            out = static_cast<double>(static_cast<int64>(out));
        } else if (dst == ns_int16) {
            if (!(out >= -32768.0 && out <= 32767.0)) Py_RETURN_NONE;
            out = static_cast<double>(static_cast<int16>(out));
        } else if (dst == ns_int8) {
            if (!(out >= -128.0 && out <= 127.0)) Py_RETURN_NONE;
            out = static_cast<double>(static_cast<int8>(out));
        } else if (dst == ns_uint8) {
            if (!(out >= 0.0 && out <= 255.0)) Py_RETURN_NONE;
            out = static_cast<double>(static_cast<uint8>(out));
        } else {
            Py_RETURN_NONE;
        }
        if (!std::isfinite(out)) Py_RETURN_NONE;
    }
    return PyFloat_FromDouble(out);
}

#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
namespace compat_fast_detail {
bool extract_pending_host_f32(Var* v, float& out_f32) {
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
} // namespace compat_fast_detail
#endif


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
    isolate_shared_leaf_gradients(grads, before_backward);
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

void cuda_record_var_stream(VarHolder* holder, uint64 stream_handle) {
    if (!holder || !holder->var) return;
    Var* v = holder->var;
    if (!v->is_finished()) {
        // Materialize pending CUDA tensors so their backing allocation exists
        // and receives the cross-stream completion fence on free.
        if (v->placement.explicit_backend && v->placement.device.backend != BackendId::Cuda)
            return;
        holder->sync(false, false);
        v = holder->var;
        if (!v || !v->is_finished()) return;
    }
    if (!v->allocator || !v->allocator->is_cuda()) return;
    sfrl_record_block_stream(v->allocator, v->allocation, stream_handle);
}

uint64 cuda_fast_slice_write_vec16_count() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_fast_ops_test_slice_write_vec16_count();
#else
    return 0;
#endif
}

int cuda_fast_ops_test_scratch_wait_event_count_py() {
#if defined(IS_CUDA) && !defined(IS_COREX)
    return cuda_fast_ops_test_scratch_wait_event_count();
#else
    return 0;
#endif
}

PyObject* sfrl_cached_block_owner_tag_py(int device, uint64 ptr) {
    uint64 tag = 0;
    if (!sfrl_cached_block_owner_tag(device, ptr, tag)) {
        Py_RETURN_NONE;
    }
    return PyLong_FromUnsignedLongLong(tag);
}

bool try_optimizer_copies(PyObject* targets, PyObject* values) {
    if (!runtime_flag_no_grad() || graph_capture_active()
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

#if defined(IS_CUDA) && !defined(IS_COREX)
namespace {

inline bool holder_views_are_physical(VarHolder* h) {
    if (h->view && !h->storage_view_is_physical()) return false;
    VarHolder* base = (h->view && h->view->base) ? h->view->base : h;
    for (auto* record = base->views; record; record = record->next) {
        if (!record->owner->storage_view_is_physical()) return false;
    }
    return true;
}

inline bool is_pure_view_op_optim(Op* op) {
    if (!op) return false;
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    return op->is_op(op_ids::getitem())
        || (has_op("reshape") && op->is_op(reshape_id))
        || (has_op("clone") && op->is_op(clone_id));
}

inline bool finished_view_op_blocks_inplace_write(Op* op, int depth = 0) {
    if (depth > 8 || !op || !op->is_finished() || !is_pure_view_op_optim(op))
        return true;
    for (Var* ov : op->outputs()) {
        if (!ov) continue;
        if (!ov->is_finished() || ov->capture_owners || ov->flag(VarFlags::_kept))
            return true;
        if (!ov->mem_ptr && (ov->holder || ov->flag(VarFlags::_needed_by_backward)))
            return true;
        for (Op* next_op : ov->_outputs) {
            if (finished_view_op_blocks_inplace_write(next_op, depth + 1))
                return true;
        }
    }
    return false;
}

inline bool var_outputs_block_inplace_write(Var* v) {
    for (Op* out_op : v->_outputs) {
        if (finished_view_op_blocks_inplace_write(out_op))
            return true;
    }
    return false;
}

inline bool var_input_blocks_inplace_write(Var* v) {
    if (!v->input() || v->input()->saved_storage_versions.empty()) return false;
    return !(v->is_finished() && v->mem_ptr
             && v->input()->is_finished() && is_pure_view_op_optim(v->input()));
}

inline bool check_cuda_writable_share_ring(Var* v, vector<Var*>& written_vars) {
    if (v->capture_owners || var_outputs_block_inplace_write(v)
            || var_input_blocks_inplace_write(v))
        return false;
    if (!v->share_next) return true;
    if (!v->mem_ptr || !v->allocator) return false;
    const uintptr_t v_lo = reinterpret_cast<uintptr_t>(v->mem_ptr);
    const uintptr_t v_hi = v_lo + static_cast<size_t>(v->size);
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    for (Var* m = v->share_next; m != v; m = m->share_next) {
        bool overlaps = false;
        if (m->mem_ptr && m->allocator == v->allocator && m->allocation == v->allocation) {
            const uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
            const size_t m_span = static_cast<size_t>(m->storage_span_bytes());
            const uintptr_t m_hi = m_lo + m_span;
            overlaps = (m_span == 0) || !(m_hi <= v_lo || v_hi <= m_lo);
        }
        if (!overlaps) continue;
        if (m->capture_owners || var_outputs_block_inplace_write(m)
                || var_input_blocks_inplace_write(m))
            return false;
        written_vars.push_back(m);
    }
    return true;
}

inline bool resolve_finished_cuda_norm_src(Var* src, const void*& out_ptr, int& out_dev_id) {
    if (!src || src->is_meta || src->flag(VarFlags::_execution_failed)
            || src->flag(VarFlags::_kept) || !src->is_contiguous())
        return false;
    if (src->placement.explicit_backend && src->placement.device.backend != BackendId::Cuda)
        return false;
    static OpId clone_id = has_op("clone") ? get_op_id("clone") : OpId{};
    static OpId reshape_id = has_op("reshape") ? get_op_id("reshape") : OpId{};
    Var* sv = src;
    int hops = 0;
    while (sv && !sv->is_finished()) {
        if (++hops > 16) return false;
        Op* op = sv->input();
        if (!op || op_has_control_deps(op) || op->_inputs.empty()) break;
        if ((has_op("clone") && op->is_op(clone_id))
                || (has_op("reshape") && op->is_op(reshape_id))) {
            Var* prev = op->inputs().front();
            if (!prev || prev->num != sv->num || prev->dtype() != sv->dtype()
                    || !prev->is_contiguous())
                return false;
            sv = prev;
            continue;
        }
        break;
    }
    if (!sv || sv->flag(VarFlags::_execution_failed) || sv->flag(VarFlags::_kept)) return false;
    if (sv->num == 0) {
        out_ptr = nullptr;
        out_dev_id = -1;
        return true;
    }
    if (sv->mem_ptr && sv->is_finished()) {
        if (!sv->allocator || !sv->allocator->is_cuda() || !sv->is_contiguous()) return false;
        const int d = sv->device_id < 0 ? allocation_device(sv->allocator).index : sv->device_id;
        if (d < 0 || d >= 64) return false;
        out_ptr = sv->mem_ptr;
        out_dev_id = d;
        return true;
    }
    if (!sv->is_finished() && sv->is_contiguous() && sv->share_src) {
        Op* sop = sv->input();
        if (!sop || op_has_control_deps(sop)
                || (!sop->is_op(op_ids::getitem())
                    && !(has_op("reshape") && sop->is_op(reshape_id))
                    && !(has_op("clone") && sop->is_op(clone_id))))
            return false;
        Var* base = sv->share_src;
        if (base->mem_ptr && base->is_finished() && base->allocator && base->allocator->is_cuda()
                && base->is_contiguous() && !base->flag(VarFlags::_execution_failed)
                && !base->flag(VarFlags::_kept)) {
            Var* cur = sv;
            int vhops = 0;
            while (cur && cur != base && !cur->is_finished()) {
                if (++vhops > 16) return false;
                Op* cur_op = cur->input();
                if (!cur_op || op_has_control_deps(cur_op) || cur_op->_inputs.empty())
                    return false;
                cur = cur_op->inputs().front();
            }
            if (cur == base && sv->share_offset >= 0
                    && static_cast<size_t>(sv->share_offset) + static_cast<size_t>(sv->size)
                        <= static_cast<size_t>(base->size)) {
                const int d = base->device_id < 0
                    ? allocation_device(base->allocator).index : base->device_id;
                if (d < 0 || d >= 64) return false;
                out_ptr = static_cast<const char*>(base->mem_ptr) + sv->share_offset;
                out_dev_id = d;
                return true;
            }
        }
    }
    return false;
}

inline void invalidate_cuda_share_ring_peers(Var* v) {
    if (!v || !v->share_next || !v->mem_ptr || !v->allocator) return;
    const uintptr_t v_lo = reinterpret_cast<uintptr_t>(v->mem_ptr);
    const uintptr_t v_hi = v_lo + static_cast<size_t>(v->size);
    std::lock_guard<std::mutex> guard(share_ring_mutex());
    auto ver = v->peek_storage_version();
    for (Var* m = v->share_next; m != v; m = m->share_next) {
        if (!m->mem_ptr || m->allocator != v->allocator || m->allocation != v->allocation)
            continue;
        const uintptr_t m_lo = reinterpret_cast<uintptr_t>(m->mem_ptr);
        const size_t m_span = static_cast<size_t>(m->storage_span_bytes());
        const uintptr_t m_hi = m_lo + m_span;
        if (m_span != 0 && (m_hi <= v_lo || v_hi <= m_lo)) continue;
        auto peer = m->peek_storage_version();
        if (peer && peer != ver)
            peer->externally_visible.store(true, std::memory_order_relaxed);
    }
}

} // namespace
#endif

bool try_cuda_eager_fused_adamw(PyObject* active_entries, double lr, double beta1,
                                double beta2, double weight_decay, double eps) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!runtime_flag_no_grad() || keep_graph || save_mem || profiler_enable
            || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || accelerator_backend_id() != BackendId::Cuda
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || !PyList_CheckExact(active_entries))
        return false;
    const Py_ssize_t n = PyList_GET_SIZE(active_entries);
    if (n <= 0) return false;

    struct Entry {
        VarHolder* ph;
        VarHolder* mh;
        VarHolder* vh;
        void* p;
        void* m;
        void* v;
        const void* g;
        int64_t numel;
        size_t bytes;
        int64_t step;
        int dtype_id;
    };

    // Snapshot references so GIL-free executor locks never observe mutated lists.
    PyObjHolder entries_tuple(PyList_AsTuple(active_entries));
    if (!entries_tuple.obj) {
        PyErr_Clear();
        return false;
    }

    // Batch-materialize any pending contiguous CUDA gradients in one sync
    // instead of falling back to the graph AdamW op + sync_all.
    vector<VarHolder*> pending_grads;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_GET_ITEM(entries_tuple.obj, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 5) return false;
        PyObject* g_obj = PyTuple_GET_ITEM(item, 3);
        if (!PyObject_TypeCheck(g_obj, &PyjtVarHolder.ht_type)) return false;
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* gv = gh->var;
        if (!gv || gv->flag(VarFlags::_kept) || gv->flag(VarFlags::_execution_failed)
                || !gv->is_contiguous())
            return false;
        if (!gv->is_finished()) {
            if (gv->is_meta || (gv->placement.explicit_backend && gv->placement.device.backend != BackendId::Cuda))
                return false;
            pending_grads.push_back(gh);
        }
    }
    if (!pending_grads.empty()) {
        sync(pending_grads, false, false);
    }

    vector<Entry> parsed;
    parsed.reserve(static_cast<size_t>(n));
    vector<Var*> written_vars;
    written_vars.reserve(static_cast<size_t>(n) * 3);
    struct ByteSpan { uintptr_t lo, hi; };
    vector<ByteSpan> written_spans;
    written_spans.reserve(static_cast<size_t>(n) * 3);
    int dev_id = -1;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyTuple_GET_ITEM(entries_tuple.obj, i);
        PyObject* p_obj = PyTuple_GET_ITEM(item, 0);
        PyObject* m_obj = PyTuple_GET_ITEM(item, 1);
        PyObject* v_obj = PyTuple_GET_ITEM(item, 2);
        PyObject* g_obj = PyTuple_GET_ITEM(item, 3);
        PyObject* s_obj = PyTuple_GET_ITEM(item, 4);
        if (!PyObject_TypeCheck(p_obj, &PyjtVarHolder.ht_type)
                || !PyObject_TypeCheck(m_obj, &PyjtVarHolder.ht_type)
                || !PyObject_TypeCheck(v_obj, &PyjtVarHolder.ht_type)
                || !PyObject_TypeCheck(g_obj, &PyjtVarHolder.ht_type)
                || !PyLong_Check(s_obj))
            return false;
        int overflow = 0;
        long long step_val = PyLong_AsLongLongAndOverflow(s_obj, &overflow);
        if (overflow || (step_val == -1 && PyErr_Occurred()) || step_val < 0) {
            PyErr_Clear();
            return false;
        }
        auto* ph = GET_RAW_PTR(VarHolder, p_obj);
        auto* mh = GET_RAW_PTR(VarHolder, m_obj);
        auto* vh = GET_RAW_PTR(VarHolder, v_obj);
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* pv = ph->var;
        Var* mv = mh->var;
        Var* vv = vh->var;
        Var* gv = gh->var;
        if (!pv || !mv || !vv || !gv) return false;
        if (!holder_views_are_physical(ph) || !holder_views_are_physical(mh)
                || !holder_views_are_physical(vh))
            return false;
        if (has_blocking_torch_wrapper_state(p_obj)
                || has_blocking_torch_wrapper_state(m_obj)
                || has_blocking_torch_wrapper_state(v_obj))
            return false;
        const NanoString dt = pv->dtype();
        int dtype_id = -1;
        if (dt == ns_float32) dtype_id = 0;
        else if (dt == ns_float16) dtype_id = 1;
        else if (dt == ns_bfloat16) dtype_id = 2;
        else return false;
        if (mv->dtype() != dt || vv->dtype() != dt || gv->dtype() != dt) return false;
        if (pv->shape != mv->shape || pv->shape != vv->shape || pv->shape != gv->shape)
            return false;

        auto check_ready_writable = [&](Var* v) -> bool {
            if (!v->is_finished() || v->flag(VarFlags::_kept)
                    || v->flag(VarFlags::_execution_failed)
                    || !v->is_contiguous())
                return false;
            if (!check_cuda_writable_share_ring(v, written_vars)) return false;
            if (v->num == 0) return true;
            if (!v->mem_ptr || !v->allocator || !v->allocator->is_cuda()) return false;
            const int d = v->device_id < 0 ? allocation_device(v->allocator).index : v->device_id;
            if (d < 0 || d >= 64) return false;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) return false;
            return true;
        };
        if (!check_ready_writable(pv) || !check_ready_writable(mv) || !check_ready_writable(vv))
            return false;
        if (!gv->is_finished() || gv->flag(VarFlags::_kept)
                || gv->flag(VarFlags::_execution_failed) || !gv->is_contiguous())
            return false;
        if (gv->num > 0) {
            if (!gv->mem_ptr || !gv->allocator || !gv->allocator->is_cuda()) return false;
            const int gd = gv->device_id < 0
                ? allocation_device(gv->allocator).index : gv->device_id;
            if (gd < 0 || gd >= 64) return false;
            if (dev_id < 0) dev_id = gd;
            else if (dev_id != gd) return false;
        }
        const size_t elem_bytes = static_cast<size_t>(pv->size);
        if (pv->num > 0) {
            auto p_lo = reinterpret_cast<uintptr_t>(pv->mem_ptr);
            auto m_lo = reinterpret_cast<uintptr_t>(mv->mem_ptr);
            auto v_lo = reinterpret_cast<uintptr_t>(vv->mem_ptr);
            written_spans.push_back({p_lo, p_lo + elem_bytes});
            written_spans.push_back({m_lo, m_lo + elem_bytes});
            written_spans.push_back({v_lo, v_lo + elem_bytes});
            written_vars.push_back(pv);
            written_vars.push_back(mv);
            written_vars.push_back(vv);
        }
        parsed.push_back(Entry{
            ph, mh, vh, pv->mem_ptr, mv->mem_ptr, vv->mem_ptr, gv->mem_ptr,
            pv->num, elem_bytes, static_cast<int64_t>(step_val), dtype_id
        });
    }

    if (written_spans.size() > 1) {
        std::sort(written_spans.begin(), written_spans.end(),
                  [](const ByteSpan& a, const ByteSpan& b) { return a.lo < b.lo; });
        for (size_t i = 1; i < written_spans.size(); ++i) {
            if (written_spans[i - 1].hi > written_spans[i].lo) return false;
        }
    }
    for (const auto& e : parsed) {
        if (e.numel <= 0) continue;
        const uintptr_t g_lo = reinterpret_cast<uintptr_t>(e.g);
        const uintptr_t g_hi = g_lo + e.bytes;
        auto it = std::lower_bound(
            written_spans.begin(), written_spans.end(), g_lo,
            [](const ByteSpan& s, uintptr_t x) { return s.hi <= x; });
        if (it != written_spans.end() && it->lo < g_hi) return false;
    }
    if (dev_id < 0) {
        // Every active tensor was zero-sized: nothing to launch on GPU, but
        // still enforce the primary-CUDA-context contract before bumping versions.
        if (!parsed.empty()) cuda_assert_primary_context(-1);
        for (const auto& e : parsed) {
            e.ph->record_inplace_write();
            e.mh->record_inplace_write();
            e.vh->record_inplace_write();
        }
        return true;
    }

    // Group indices by (step, dtype_id). Most optimizer steps have 1 bucket.
    struct Bucket {
        int64_t step;
        int dtype_id;
        vector<void*> p, m, v;
        vector<const void*> g;
        vector<int64_t> numels;
    };
    vector<Bucket> buckets;
    for (const auto& e : parsed) {
        if (e.numel <= 0) continue;
        Bucket* target = nullptr;
        for (auto& b : buckets) {
            if (b.step == e.step && b.dtype_id == e.dtype_id) {
                target = &b;
                break;
            }
        }
        if (!target) {
            buckets.push_back(Bucket{e.step, e.dtype_id, {}, {}, {}, {}, {}});
            target = &buckets.back();
        }
        target->p.push_back(e.p);
        target->m.push_back(e.m);
        target->v.push_back(e.v);
        target->g.push_back(e.g);
        target->numels.push_back(e.numel);
    }

    {
        FastEagerCudaScope scope(dev_id, true);
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            return false;
        for (const auto& b : buckets) {
            cuda_fast_fused_adamw(
                b.p.data(), b.m.data(), b.v.data(), b.g.data(),
                b.numels.data(), static_cast<int>(b.p.size()),
                b.dtype_id, static_cast<double>(b.step + 1),
                lr, beta1, beta2, weight_decay, eps);
        }
    }
    for (const auto& e : parsed) {
        e.ph->record_inplace_write();
        e.mh->record_inplace_write();
        e.vh->record_inplace_write();
        invalidate_cuda_share_ring_peers(e.ph->var);
        invalidate_cuda_share_ring_peers(e.mh->var);
        invalidate_cuda_share_ring_peers(e.vh->var);
    }
    return true;
#else
    (void)active_entries; (void)lr; (void)beta1; (void)beta2; (void)weight_decay; (void)eps;
    return false;
#endif
}

PyObject* try_cuda_eager_clip_grad_norm(PyObject* grads_obj, double max_norm,
                                        double eps, PyObject* result_type, double order) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (amp_reg || keep_graph || save_mem || profiler_enable || step_trace_active()
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0
            || accelerator_backend_id() != BackendId::Cuda
            || (order != 2 && order != 1 && order != std::numeric_limits<double>::infinity())
            || !std::isfinite(max_norm) || !PyList_CheckExact(grads_obj)
            || !PyType_Check(result_type))
        Py_RETURN_NONE;
    const Py_ssize_t n = PyList_GET_SIZE(grads_obj);
    if (n <= 0) Py_RETURN_NONE;

    PyObjHolder grads_tuple(PyList_AsTuple(grads_obj));
    if (!grads_tuple.obj) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }

    const bool no_grad_mode = runtime_flag_no_grad();

    // Read-only eager norm mode (eps < 0): used by vector_norm / _foreach_norm
    // to run cuda_fast_multi_tensor_norm directly on already-finished CUDA
    // tensors (including .data / .detach() / contiguous views) without building
    // lazy graph ops or mutating inputs. eps <= -1.5 forces float64 output.
    if (eps < 0.0) {
        const bool force_f64 = (eps <= -1.5);
        vector<const void*> const_ptrs;
        vector<int64_t> numels;
        vector<uint8_t> dtypes;
        const_ptrs.reserve(static_cast<size_t>(n));
        numels.reserve(static_cast<size_t>(n));
        dtypes.reserve(static_cast<size_t>(n));
        bool has_f32 = false, has_f16 = false, has_bf16 = false, has_f64 = false;
        int dev_id = -1;
        int active = 0;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
            if (!is_plain_frontend_var(g_obj) || has_blocking_torch_wrapper_state(g_obj, true))
                Py_RETURN_NONE;
            auto* gh = GET_RAW_PTR(VarHolder, g_obj);
            Var* gv = gh->var;
            if (!gv || gv->is_meta) Py_RETURN_NONE;
            if (!no_grad_mode
                    && (gh->get_requires_grad()
                        || (!gv->is_stop_grad() && !gv->flag(VarFlags::_requires_grad_disabled))))
                Py_RETURN_NONE;
            const NanoString dt = gv->dtype();
            uint8_t dt_id = 255;
            if (dt == ns_float32) { dt_id = 0; has_f32 = true; }
            else if (dt == ns_float16) { dt_id = 1; has_f16 = true; }
            else if (dt == ns_bfloat16) { dt_id = 2; has_bf16 = true; }
            else if (dt == ns_float64) { dt_id = 3; has_f64 = true; }
            else Py_RETURN_NONE;

            const void* ptr = nullptr;
            int d = -1;
            if (!resolve_finished_cuda_norm_src(gv, ptr, d)) Py_RETURN_NONE;
            if (gv->num > 0) {
                if (d < 0) Py_RETURN_NONE;
                if (dev_id < 0) dev_id = d;
                else if (dev_id != d) Py_RETURN_NONE;
                ++active;
            }
            const_ptrs.push_back(ptr);
            numels.push_back(gv->num);
            dtypes.push_back(dt_id);
        }
        if (dev_id < 0 || active == 0) Py_RETURN_NONE;
        const bool out_is_f64 = force_f64 || has_f64;
        const int out_kind = (!out_is_f64 && !has_f32 && has_f16 && !has_bf16) ? 1
            : ((!out_is_f64 && !has_f32 && !has_f16 && has_bf16) ? 2 : 0);
        VarPtr total_norm;
        {
            FastEagerCudaScope scope(dev_id, true);
            total_norm = alloc_cuda_var(NanoVector(), out_is_f64 ? ns_float64 : ns_float32, dev_id, true);
            const int chunks = std::max(1, (active + 63) / 64);
            const size_t elem_sz = out_is_f64 ? sizeof(double) : sizeof(float);
            Device dev{BackendId::Cuda, dev_id};
            Allocation scratch(get_allocator(dev, true), static_cast<size_t>(chunks) * 512 * elem_sz);
            cuda_fast_multi_tensor_norm(
                const_ptrs.data(), numels.data(), dtypes.data(), static_cast<int>(const_ptrs.size()),
                total_norm->mem_ptr, scratch.ptr, out_is_f64 ? 1 : 0, order == 2 ? 1 : 0, order);
        }
        PyObjHolder norm_py(make_py_var_typed(
            reinterpret_cast<PyTypeObject*>(result_type), move(total_norm), false));
        if (!norm_py.obj) return nullptr;
        PyObjHolder kind_py(PyLong_FromLong(out_kind));
        if (!kind_py.obj) return nullptr;
        return PyTuple_Pack(2, norm_py.obj, kind_py.obj);
    }

    // Phase 1: pre-validate and collect any pending contiguous CUDA grads so
    // they can be materialized in a single batch sync before the 2-kernel clip.
    vector<VarHolder*> pending_grads;
    bool pre_f32 = false, pre_f16 = false, pre_bf16 = false, pre_f64 = false;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
        if (!is_plain_frontend_var(g_obj) || has_blocking_torch_wrapper_state(g_obj, true)) Py_RETURN_NONE;
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* gv = gh->var;
        if (!gv || gv->is_meta) Py_RETURN_NONE;
        if (!no_grad_mode
                && (gh->get_requires_grad()
                    || (!gv->is_stop_grad() && !gv->flag(VarFlags::_requires_grad_disabled))))
            Py_RETURN_NONE;
        if (gv->flag(VarFlags::_kept) || gv->flag(VarFlags::_execution_failed)
                || !gv->is_contiguous() || gv->capture_owners
                || var_outputs_block_inplace_write(gv))
            Py_RETURN_NONE;
        const NanoString dt = gv->dtype();
        if (dt == ns_float32) pre_f32 = true;
        else if (dt == ns_float16) pre_f16 = true;
        else if (dt == ns_bfloat16) pre_bf16 = true;
        else if (dt == ns_float64) pre_f64 = true;
        else Py_RETURN_NONE;
        if (!gv->is_finished()) {
            if (gv->placement.explicit_backend && gv->placement.device.backend != BackendId::Cuda)
                Py_RETURN_NONE;
            pending_grads.push_back(gh);
        }
    }
    const int pre_out_kind = (!pre_f64 && !pre_f32 && pre_f16 && !pre_bf16) ? 1
        : ((!pre_f64 && !pre_f32 && !pre_f16 && pre_bf16) ? 2 : 0);
    if (order == 1 && pre_out_kind != 0) Py_RETURN_NONE;

    if (!pending_grads.empty()) {
        sync(pending_grads, false, false);
    }

    vector<VarHolder*> holders;
    holders.reserve(static_cast<size_t>(n));
    vector<Var*> written_vars;
    written_vars.reserve(static_cast<size_t>(n));
    vector<const void*> const_ptrs;
    vector<void*> mut_ptrs;
    vector<int64_t> numels;
    vector<uint8_t> dtypes;
    const_ptrs.reserve(static_cast<size_t>(n));
    mut_ptrs.reserve(static_cast<size_t>(n));
    numels.reserve(static_cast<size_t>(n));
    dtypes.reserve(static_cast<size_t>(n));

    bool has_f32 = false, has_f16 = false, has_bf16 = false, has_f64 = false;
    int dev_id = -1;
    int active = 0;

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* g_obj = PyTuple_GET_ITEM(grads_tuple.obj, i);
        auto* gh = GET_RAW_PTR(VarHolder, g_obj);
        Var* gv = gh->var;
        if (!gv || !holder_views_are_physical(gh)) Py_RETURN_NONE;
        if (!gv->is_finished() || gv->flag(VarFlags::_kept)
                || gv->flag(VarFlags::_execution_failed)
                || !gv->is_contiguous())
            Py_RETURN_NONE;
        if (!check_cuda_writable_share_ring(gv, written_vars)) Py_RETURN_NONE;
        const NanoString dt = gv->dtype();
        uint8_t dt_id = 255;
        if (dt == ns_float32) { dt_id = 0; has_f32 = true; }
        else if (dt == ns_float16) { dt_id = 1; has_f16 = true; }
        else if (dt == ns_bfloat16) { dt_id = 2; has_bf16 = true; }
        else if (dt == ns_float64) { dt_id = 3; has_f64 = true; }
        else Py_RETURN_NONE;

        if (gv->num > 0) {
            if (!gv->mem_ptr || !gv->allocator || !gv->allocator->is_cuda()) Py_RETURN_NONE;
            const int d = gv->device_id < 0
                ? allocation_device(gv->allocator).index : gv->device_id;
            if (d < 0 || d >= 64) Py_RETURN_NONE;
            if (dev_id < 0) dev_id = d;
            else if (dev_id != d) Py_RETURN_NONE;
            written_vars.push_back(gv);
            ++active;
        }
        holders.push_back(gh);
        const_ptrs.push_back(gv->mem_ptr);
        mut_ptrs.push_back(gv->mem_ptr);
        numels.push_back(gv->num);
        dtypes.push_back(dt_id);
    }

    if (dev_id < 0) Py_RETURN_NONE;
    const bool out_is_f64 = has_f64;
    // out_kind: 0 = exact (f32 or f64), 1 = uniform f16, 2 = uniform bf16.
    const int out_kind = (!has_f64 && !has_f32 && has_f16 && !has_bf16) ? 1
        : ((!has_f64 && !has_f32 && !has_f16 && has_bf16) ? 2 : 0);

    // L1 can overflow when the accumulated sum is cast back to half.
    // Let the graph path scale with the same rounded scalar it returns.
    if (order == 1 && out_kind != 0) Py_RETURN_NONE;

    VarPtr total_norm;
    {
        FastEagerCudaScope scope(dev_id, true);
        if (!written_vars.empty() && !saved_storage_readers(written_vars).empty())
            Py_RETURN_NONE;
        total_norm = alloc_cuda_var(NanoVector(), out_is_f64 ? ns_float64 : ns_float32, dev_id, true);
        const int chunks = std::max(1, (active + 63) / 64);
        const size_t elem_sz = out_is_f64 ? sizeof(double) : sizeof(float);
        Device dev{BackendId::Cuda, dev_id};
        Allocation scratch(get_allocator(dev, true), static_cast<size_t>(chunks) * 512 * elem_sz);
        cuda_fast_multi_tensor_norm(
            const_ptrs.data(), numels.data(), dtypes.data(), static_cast<int>(const_ptrs.size()),
            total_norm->mem_ptr, scratch.ptr, out_is_f64 ? 1 : 0, 1, order);
        cuda_fast_multi_tensor_clip_scale(
            mut_ptrs.data(), numels.data(), dtypes.data(), static_cast<int>(mut_ptrs.size()),
            total_norm->mem_ptr, out_is_f64 ? 3 : 0, max_norm, eps);
    }
    for (VarHolder* gh : holders) {
        gh->record_inplace_write();
        invalidate_cuda_share_ring_peers(gh->var);
    }
    PyObjHolder norm_py(make_py_var_typed(
        reinterpret_cast<PyTypeObject*>(result_type), move(total_norm), false));
    if (!norm_py.obj) return nullptr;
    PyObjHolder kind_py(PyLong_FromLong(out_kind));
    if (!kind_py.obj) return nullptr;
    return PyTuple_Pack(2, norm_py.obj, kind_py.obj);
#else
    (void)grads_obj; (void)max_norm; (void)eps; (void)result_type; (void)order;
    Py_RETURN_NONE;
#endif
}

// Avoid executing user code while deciding whether a subtype check suffices.
static bool may_proxy_class(PyTypeObject* type) {
    static PyObject* key = PyUnicode_InternFromString("__class__");
    static auto* builtin = _PyType_Lookup(&PyBaseObject_Type, key);
    if (_PyType_Lookup(type, key) != builtin) return true;
    auto* getattro = type->tp_getattro;
    if (getattro == PyObject_GenericGetAttr
            || getattro == PyjtVarHolder.ht_type.tp_getattro
            || getattro == PyType_Type.tp_getattro
            || getattro == PyModule_Type.tp_getattro
            || getattro == PyMethod_Type.tp_getattro)
        return false;
    return true;
}

// Filter a single live attribute dictionary. Keep the outer traversal lazy:
// a caller may replace children and parameters between generator yields.
PyObject* module_attr_pairs(PyObject* attrs, PyObject* cls) {
    if (!PyDict_CheckExact(attrs)) Py_RETURN_NONE;
    PyObjHolder pairs(PyList_New(0));
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    const auto size = PyDict_GET_SIZE(attrs);
    // For a plain class, isinstance only needs a subtype check unless
    // __class__ can differ from the actual type. Keep the full protocol
    // for proxies, user descriptors and custom metaclasses.
    auto* plain = Py_TYPE(cls) == &PyType_Type ? reinterpret_cast<PyTypeObject*>(cls) : nullptr;
    while (PyDict_Next(attrs, &pos, &key, &value)) {
        if (plain) {
            if (PyObject_TypeCheck(value, plain)) {
                PyObjHolder pair(PyTuple_Pack(2, key, value));
                if (!pair.obj || PyList_Append(pairs.obj, pair.obj) < 0) return nullptr;
                continue;
            }
            if (!may_proxy_class(Py_TYPE(value))) continue;
        }
        // __class__ proxies may execute Python during isinstance.
        Py_INCREF(key);
        Py_INCREF(value);
        PyObjHolder name(key), item(value);
        int matches = PyObject_IsInstance(value, cls);
        if (matches < 0) return nullptr;
        if (PyDict_GET_SIZE(attrs) != size) {
            PyErr_SetString(PyExc_RuntimeError, "dictionary changed size during iteration");
            return nullptr;
        }
        if (matches) {
            PyObjHolder pair(PyTuple_Pack(2, key, value));
            if (PyList_Append(pairs.obj, pair.obj) < 0) return nullptr;
        }
    }
    return pairs.release();
}

// Check the live tree without invoking user code. Only skip repeated mode
// assignments when every visited module uses the stock training protocol.
bool module_training_matches(PyObject* root, PyObject* mode, PyObject* module_cls,
                             PyObject* methods, PyObject* setters, PyObject* seq_dfs) {
    if (!PyType_Check(module_cls) || !PyDict_CheckExact(methods)
            || !PyTuple_CheckExact(setters) || !PyBool_Check(mode)) return false;
    auto* base = reinterpret_cast<PyTypeObject*>(module_cls);
    static PyObject* flag = PyUnicode_InternFromString("is_train");
    static PyObject* dfs = PyUnicode_InternFromString("dfs");
    static PyObject* layers = PyUnicode_InternFromString("layers");
    static PyObject* setter = PyUnicode_InternFromString("__setattr__");
    static PyObject* values = PyUnicode_InternFromString("_values");
    std::unordered_map<PyTypeObject*, bool> types;
    std::unordered_set<PyObject*> seen;
    std::unordered_set<PyObject*> non_module;
    PyObjHolder non_module_refs(PyList_New(0));
    if (!non_module_refs.obj) {
        PyErr_Clear();
        return false;
    }
    vector<PyObject*> todo{root};
    while (!todo.empty()) {
        auto* mod = todo.back();
        todo.pop_back();
        auto* type = Py_TYPE(mod);
        auto** ptr = _PyObject_GetDictPtr(mod);
        if (!ptr || !*ptr || !PyDict_CheckExact(*ptr)) return false;
        auto* attrs = *ptr;
        if (PyDict_GetItem(attrs, flag) != mode) return false;
        if (!seen.insert(mod).second) continue;
        auto known = types.find(type);
        if (known == types.end()) {
            if (_PyType_Lookup(type, flag) || _PyType_Lookup(type, layers)) return false;
            auto* set = _PyType_Lookup(type, setter);
            bool allowed = false;
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(setters); ++i)
                allowed |= set == PyTuple_GET_ITEM(setters, i);
            if (!allowed) return false;
            Py_ssize_t pos = 0;
            PyObject *key, *value;
            while (PyDict_Next(methods, &pos, &key, &value)) {
                auto* impl = _PyType_Lookup(type, key);
                if (impl != value && !(key == dfs && impl == seq_dfs)) return false;
            }
            known = types.emplace(type, _PyType_Lookup(type, dfs) == seq_dfs).first;
        }
        auto* items = attrs;
        if (known->second) {
            items = PyDict_GetItem(attrs, layers);
            if (!items || (!PyDict_CheckExact(items) && Py_TYPE(items) != &PyODict_Type)
                    || PyDict_GetItem(items, flag)) return false;
        }
        auto* mapping = PyDict_GetItem(attrs, values);
        if (mapping && (!PyDict_Check(mapping) || PyDict_GetItem(mapping, flag))) return false;
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(methods, &pos, &key, &value))
            if (PyDict_GetItem(attrs, key)) return false;
        pos = 0;
        const auto items_size = PyDict_GET_SIZE(items);
        while (PyDict_Next(items, &pos, &key, &value)) {
            if (PyObject_TypeCheck(value, base)) todo.push_back(value);
            else if (may_proxy_class(Py_TYPE(value))) {
                if (PyWeakref_CheckProxy(value)) return false;
                if (non_module.find(value) != non_module.end()) continue;
                Py_INCREF(value);
                PyObjHolder hold(value);
                int matches = PyObject_IsInstance(value, module_cls);
                if (matches < 0) {
                    PyErr_Clear();
                    return false;
                }
                if (matches != 0 || PyDict_GET_SIZE(items) != items_size) return false;
                if (PyList_Append(non_module_refs.obj, value) < 0) {
                    PyErr_Clear();
                    return false;
                }
                non_module.insert(value);
            }
        }
    }
    return true;
}

PyObject* try_collect_module_params(PyObject* root, bool recurse,
    PyObject* module_cls, PyObject* module_dfs, PyObject* seq_dfs,
    PyObject* default_roles, PyObject* default_attrs, PyObject* leaf_reg, PyObject* dict_attrs) {
    if (!PyType_Check(module_cls) || !module_dfs || !default_roles || !default_attrs)
        Py_RETURN_NONE;
    auto* module_type = reinterpret_cast<PyTypeObject*>(module_cls);
    if (!PyObject_TypeCheck(root, module_type)) Py_RETURN_NONE;
    const bool check_leaf = (leaf_reg && leaf_reg != Py_None);
    if (check_leaf && !PyDict_Check(leaf_reg)) Py_RETURN_NONE;

    static PyObject* k_dfs = PyUnicode_InternFromString("dfs");
    static PyObject* k_var_roles = PyUnicode_InternFromString("_var_roles");
    static PyObject* k_var_attrs = PyUnicode_InternFromString("_var_attrs");
    static PyObject* k_layers = PyUnicode_InternFromString("layers");
    static PyObject* k_buffer_names = PyUnicode_InternFromString("_buffer_names");
    static PyObject* k_non_param_names = PyUnicode_InternFromString("_non_parameter_names");
    static PyObject* k_param_names = PyUnicode_InternFromString("_parameter_names");
    static PyObject* k_is_buffer = PyUnicode_InternFromString("is_buffer");
    static PyObject* k_persistent = PyUnicode_InternFromString("persistent");
    static PyObject* k_param_override = PyUnicode_InternFromString("_torch_parameter_mapping_override");

    PyObjHolder out(PyList_New(0));
    if (!out.obj) return nullptr;
    PyObjHolder missing;

    struct Frame { PyObject* mod; uint8_t mode; }; // 0=leave, 1=visit, 2=visit+descend
    vector<Frame> stack;
    stack.reserve(64);
    stack.push_back({root, static_cast<uint8_t>(recurse ? 2 : 1)});

    std::unordered_set<PyObject*> ancestors;
    std::unordered_set<PyObject*> seen_vars;
    vector<PyObject*> children;
    children.reserve(32);

    while (!stack.empty()) {
        Frame f = stack.back();
        stack.pop_back();
        PyObject* mod = f.mod;
        if (f.mode == 0) {
            ancestors.erase(mod);
            continue;
        }
        if (ancestors.count(mod)) continue;

        PyTypeObject* mtype = Py_TYPE(mod);
        if (Py_TYPE(mtype)->tp_getattro != PyType_Type.tp_getattro) Py_RETURN_NONE;
        if (_PyType_Lookup(mtype, k_var_roles) != default_roles) Py_RETURN_NONE;
        auto* attrs_fn = _PyType_Lookup(mtype, k_var_attrs);
        if (attrs_fn != default_attrs && attrs_fn != dict_attrs) Py_RETURN_NONE;
        PyObject* dfs_fn = _PyType_Lookup(mtype, k_dfs);
        const bool is_mod_dfs = (dfs_fn == module_dfs);
        const bool is_seq_dfs = (!is_mod_dfs && seq_dfs && seq_dfs != Py_None && dfs_fn == seq_dfs);
        if (!is_mod_dfs && !is_seq_dfs) Py_RETURN_NONE;

        PyObject** dptr = _PyObject_GetDictPtr(mod);
        if (!dptr || !*dptr || !PyDict_CheckExact(*dptr)) Py_RETURN_NONE;
        PyObject* d = *dptr;

        // An empty parameter dictionary has no direct Vars. Check its live
        // storage every time and delegate populated mappings to their owner.
        if (attrs_fn != default_attrs) {
            static PyObject* values = PyUnicode_InternFromString("_values");
            auto* mapping = PyDict_GetItem(d, values);
            if (PyDict_GetItem(d, k_var_attrs) || PyDict_GetItem(d, k_var_roles)
                    || !mapping || Py_TYPE(mapping) != &PyODict_Type || PyDict_GET_SIZE(mapping))
                Py_RETURN_NONE;
        }
        PyObject* param_override = PyDict_GetItem(d, k_param_override);
        if (param_override && param_override != Py_None) Py_RETURN_NONE;

        PyObject* buffer_names = PyDict_GetItem(d, k_buffer_names);
        if (buffer_names) {
            if (Py_TYPE(buffer_names) != &PySet_Type) Py_RETURN_NONE;
            if (PySet_GET_SIZE(buffer_names) == 0) buffer_names = nullptr;
        }
        PyObject* non_param_names = PyDict_GetItem(d, k_non_param_names);
        if (non_param_names) {
            if (Py_TYPE(non_param_names) != &PySet_Type) Py_RETURN_NONE;
            if (PySet_GET_SIZE(non_param_names) == 0) non_param_names = nullptr;
        }
        PyObject* param_names = PyDict_GetItem(d, k_param_names);
        if (param_names) {
            if (Py_TYPE(param_names) != &PySet_Type) Py_RETURN_NONE;
            if (PySet_GET_SIZE(param_names) == 0) param_names = nullptr;
        }

        const bool descend = (f.mode == 2);
        children.clear();

        Py_ssize_t pos = 0;
        PyObject *k = nullptr, *v = nullptr;
        while (PyDict_Next(d, &pos, &k, &v)) {
            if (PyObject_TypeCheck(v, &PyjtVarHolder.ht_type)) {
                if (attrs_fn != default_attrs) continue;
                if (PyUnicode_CheckExact(k) && PyUnicode_GET_LENGTH(k) > 0
                        && PyUnicode_READ_CHAR(k, 0) == '_') {
                    if (!param_names) continue;
                    int in_p = PySet_Contains(param_names, k);
                    if (in_p < 0) { PyErr_Clear(); Py_RETURN_NONE; }
                    if (in_p == 0) continue;
                }
                if (buffer_names) {
                    int in_b = PySet_Contains(buffer_names, k);
                    if (in_b < 0) { PyErr_Clear(); Py_RETURN_NONE; }
                    if (in_b != 0) continue;
                }
                if (non_param_names) {
                    int in_np = PySet_Contains(non_param_names, k);
                    if (in_np < 0) { PyErr_Clear(); Py_RETURN_NONE; }
                    if (in_np != 0) continue;
                }
                PyObject** vdptr = _PyObject_GetDictPtr(v);
                if (vdptr && *vdptr) {
                    if (!PyDict_CheckExact(*vdptr)) Py_RETURN_NONE;
                    if (PyDict_GetItem(*vdptr, k_is_buffer) == Py_True
                            || PyDict_GetItem(*vdptr, k_persistent) == Py_False)
                        continue;
                }
                if (seen_vars.insert(v).second) {
                    if (PyList_Append(out.obj, v) < 0) return nullptr;
                    if (check_leaf) {
                        PyObjHolder vid(PyLong_FromVoidPtr(v));
                        if (!vid.obj) return nullptr;
                        if (PyDict_GetItem(leaf_reg, vid.obj) == nullptr) {
                            if (!missing.obj) {
                                missing.obj = PyList_New(0);
                                if (!missing.obj) return nullptr;
                            }
                            if (PyList_Append(missing.obj, v) < 0) return nullptr;
                        }
                    }
                }
            } else if (descend && is_mod_dfs && PyObject_TypeCheck(v, module_type)) {
                children.push_back(v);
            }
        }

        if (descend && is_seq_dfs) {
            PyObject* layers = PyDict_GetItem(d, k_layers);
            if (!layers) Py_RETURN_NONE;
            if (PyDict_CheckExact(layers)) {
                Py_ssize_t lpos = 0;
                PyObject *lk = nullptr, *lv = nullptr;
                while (PyDict_Next(layers, &lpos, &lk, &lv)) {
                    if (PyObject_TypeCheck(lv, module_type)) children.push_back(lv);
                }
            } else if (PyDict_Check(layers)
                    && std::strcmp(Py_TYPE(layers)->tp_name, "collections.OrderedDict") == 0) {
                PyObject* it_raw = PyObject_GetIter(layers);
                if (!it_raw) { PyErr_Clear(); Py_RETURN_NONE; }
                PyObjHolder it(it_raw);
                while (true) {
                    PyObject* lk_raw = PyIter_Next(it.obj);
                    if (!lk_raw) {
                        if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
                        break;
                    }
                    PyObjHolder lk(lk_raw);
                    PyObject* lv = PyDict_GetItem(layers, lk.obj);
                    if (lv && PyObject_TypeCheck(lv, module_type)) children.push_back(lv);
                }
            } else {
                Py_RETURN_NONE;
            }
        }

        if (!children.empty()) {
            ancestors.insert(mod);
            stack.push_back({mod, 0});
            for (size_t i = children.size(); i > 0; --i) {
                stack.push_back({children[i - 1], 2});
            }
        }
    }

    if (missing.obj) {
        return PyTuple_Pack(2, out.obj, missing.obj);
    }
    return out.release();
}

namespace {

thread_local bool tls_inference_mode = false;

// C++ context manager for torch.no_grad() / torch.enable_grad() /
// torch.inference_mode(). Uses an inline 64-entry bitstack on the owning
// thread (zero heap allocation on the common single-thread path) plus a
// thread_local side map keyed by (ctx, generation) whenever another thread
// enters the same shared ctx instance concurrently, keeping thread-local
// gradient and inference-mode states 100% isolated across threads.
// mode == 0 (no_grad) and mode == 1 (enable_grad) modify only
// runtime_flag_no_grad(); mode == 2 (inference_mode) modifies and restores
// both runtime_flag_no_grad() and tls_inference_mode, matching PyTorch.
struct FastGradModeCtx {
    PyObject_HEAD
    PyObject* fallback;
    uint64_t owner_tid;
    uint64_t generation;
    uint64_t saved_bits;
    uint64_t saved_inf_bits;
    int depth;
    bool target_no_grad;
    int mode;  // 0=no_grad, 1=enable_grad, 2=inference_mode
};

struct GradModeThreadStack {
    uint64_t generation = 0;
    uint64_t saved_bits = 0;
    uint64_t saved_inf_bits = 0;
    int depth = 0;
};

static thread_local std::unordered_map<const FastGradModeCtx*, GradModeThreadStack> tls_shared_grad_stacks;
static uint64_t grad_ctx_next_generation = 1;

constexpr int kGradCtxFreelistCap = 32;
static FastGradModeCtx* grad_ctx_freelist[kGradCtxFreelistCap];
static int grad_ctx_freelist_len = 0;

static void fast_grad_ctx_dealloc(PyObject* self_obj) {
    auto* self = reinterpret_cast<FastGradModeCtx*>(self_obj);
    tls_shared_grad_stacks.erase(self);
    Py_CLEAR(self->fallback);
    if (grad_ctx_freelist_len < kGradCtxFreelistCap) {
        grad_ctx_freelist[grad_ctx_freelist_len++] = self;
        return;
    }
    PyObject_Del(self_obj);
}

static inline void set_runtime_no_grad_with_probe(bool enabled) {
    runtime_flag_no_grad() = enabled;
    if (PREDICT_BRANCH_NOT_TAKEN(
            step_backward_probe_active_count.load(std::memory_order_relaxed) != 0)) {
        note_step_backward_probe_no_grad_changed(enabled);
    }
}

static PyObject* fast_grad_ctx_enter(PyObject* self_obj, PyObject* Py_UNUSED(ignored)) {
    try {
        auto* self = reinterpret_cast<FastGradModeCtx*>(self_obj);
        const uint64_t tid = static_cast<uint64_t>(PyThreadState_GetID(PyThreadState_Get()));
        bool prev = runtime_flag_no_grad();
        bool prev_inf = tls_inference_mode;
        if (!PREDICT_BRANCH_NOT_TAKEN(tid != self->owner_tid)) {
            if (PREDICT_BRANCH_NOT_TAKEN(self->depth >= 64)) {
                PyErr_SetString(PyExc_RuntimeError, "grad mode context nesting depth exceeded 64");
                return nullptr;
            }
            if (prev) self->saved_bits |= (uint64_t(1) << self->depth);
            else self->saved_bits &= ~(uint64_t(1) << self->depth);
            if (prev_inf) self->saved_inf_bits |= (uint64_t(1) << self->depth);
            else self->saved_inf_bits &= ~(uint64_t(1) << self->depth);
            self->depth += 1;
        } else {
            auto& slot = tls_shared_grad_stacks[self];
            if (slot.generation != self->generation) {
                slot.generation = self->generation;
                slot.saved_bits = 0;
                slot.saved_inf_bits = 0;
                slot.depth = 0;
            }
            if (PREDICT_BRANCH_NOT_TAKEN(slot.depth >= 64)) {
                PyErr_SetString(PyExc_RuntimeError, "grad mode context nesting depth exceeded 64");
                return nullptr;
            }
            if (prev) slot.saved_bits |= (uint64_t(1) << slot.depth);
            else slot.saved_bits &= ~(uint64_t(1) << slot.depth);
            if (prev_inf) slot.saved_inf_bits |= (uint64_t(1) << slot.depth);
            else slot.saved_inf_bits &= ~(uint64_t(1) << slot.depth);
            slot.depth += 1;
        }
        set_runtime_no_grad_with_probe(self->target_no_grad);
        if (self->mode == 2) {
            tls_inference_mode = self->target_no_grad;
        }
        Py_RETURN_NONE;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in grad mode enter");
        return nullptr;
    }
}

static PyObject* fast_grad_ctx_exit(PyObject* self_obj, PyObject* const* args, Py_ssize_t nargs) {
    (void)args; (void)nargs;
    try {
        auto* self = reinterpret_cast<FastGradModeCtx*>(self_obj);
        const uint64_t tid = static_cast<uint64_t>(PyThreadState_GetID(PyThreadState_Get()));
        if (!PREDICT_BRANCH_NOT_TAKEN(tid != self->owner_tid)) {
            if (self->depth > 0) {
                self->depth -= 1;
                bool prev = ((self->saved_bits >> self->depth) & 1u) != 0;
                set_runtime_no_grad_with_probe(prev);
                if (self->mode == 2) {
                    bool prev_inf = ((self->saved_inf_bits >> self->depth) & 1u) != 0;
                    tls_inference_mode = prev_inf;
                }
            }
        } else {
            auto it = tls_shared_grad_stacks.find(self);
            if (it != tls_shared_grad_stacks.end()
                    && it->second.generation == self->generation
                    && it->second.depth > 0) {
                it->second.depth -= 1;
                bool prev = ((it->second.saved_bits >> it->second.depth) & 1u) != 0;
                set_runtime_no_grad_with_probe(prev);
                if (self->mode == 2) {
                    bool prev_inf = ((it->second.saved_inf_bits >> it->second.depth) & 1u) != 0;
                    tls_inference_mode = prev_inf;
                }
                if (it->second.depth == 0) {
                    tls_shared_grad_stacks.erase(it);
                }
            }
        }
        Py_RETURN_FALSE;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in grad mode exit");
        return nullptr;
    }
}

static PyObject* fast_grad_ctx_call(PyObject* self_obj, PyObject* args, PyObject* kwargs) {
    try {
        auto* self = reinterpret_cast<FastGradModeCtx*>(self_obj);
        if (kwargs && PyDict_GET_SIZE(kwargs) > 0) {
            PyErr_SetString(PyExc_TypeError, "grad mode decorator takes no keyword arguments");
            return nullptr;
        }
        if (PyTuple_GET_SIZE(args) != 1 || !self->fallback) {
            PyErr_SetString(PyExc_TypeError, "grad mode decorator expects a single callable");
            return nullptr;
        }
        PyObject* func = PyTuple_GET_ITEM(args, 0);
        if (self->mode == 2) {
            // inference_mode(bool)(func)
            PyObject* raw_mode = PyBool_FromLong(self->target_no_grad ? 1 : 0);
            if (!raw_mode) return nullptr;
            PyObjHolder mode_obj(raw_mode);
            PyObject* raw_ctx = PyObject_CallOneArg(self->fallback, mode_obj.obj);
            if (!raw_ctx) return nullptr;
            PyObjHolder ctx(raw_ctx);
            return PyObject_CallOneArg(ctx.obj, func);
        }
        PyObject* raw_ctx = PyObject_CallNoArgs(self->fallback);
        if (!raw_ctx) return nullptr;
        PyObjHolder ctx(raw_ctx);
        return PyObject_CallOneArg(ctx.obj, func);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in grad mode decorator");
        return nullptr;
    }
}

static PyMethodDef fast_grad_ctx_methods[] = {
    {"__enter__", fast_grad_ctx_enter, METH_NOARGS, nullptr},
    {"__exit__", reinterpret_cast<PyCFunction>(fast_grad_ctx_exit), METH_FASTCALL, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

static PyTypeObject FastGradModeCtxType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "_FastGradModeCtx",
    sizeof(FastGradModeCtx),
    0,
    fast_grad_ctx_dealloc,
    0, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr,
    nullptr,
    fast_grad_ctx_call,
    nullptr, nullptr, nullptr, nullptr,
    Py_TPFLAGS_DEFAULT,
    nullptr,
    nullptr, nullptr, nullptr, 0, nullptr, nullptr,
    fast_grad_ctx_methods,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
    nullptr, nullptr, nullptr,
};

static bool fast_grad_ctx_ready = false;

static PyObject* alloc_grad_ctx(PyObject* fallback, bool target_no_grad, int mode) {
    if (PREDICT_BRANCH_NOT_TAKEN(!fast_grad_ctx_ready)) {
        if (PyType_Ready(&FastGradModeCtxType) < 0) return nullptr;
        fast_grad_ctx_ready = true;
    }
    FastGradModeCtx* obj = nullptr;
    if (grad_ctx_freelist_len > 0) {
        obj = grad_ctx_freelist[--grad_ctx_freelist_len];
        Py_SET_REFCNT(obj, 1);
    } else {
        obj = PyObject_New(FastGradModeCtx, &FastGradModeCtxType);
        if (!obj) return nullptr;
    }
    Py_XINCREF(fallback);
    obj->fallback = fallback;
    obj->owner_tid = static_cast<uint64_t>(PyThreadState_GetID(PyThreadState_Get()));
    obj->generation = grad_ctx_next_generation++;
    obj->saved_bits = 0;
    obj->saved_inf_bits = 0;
    obj->depth = 0;
    obj->target_no_grad = target_no_grad;
    obj->mode = mode;
    return reinterpret_cast<PyObject*>(obj);
}

static PyObject* fast_grad_mode_call(PyObject* state, PyObject* const* args,
                                     Py_ssize_t nargs, PyObject* kwnames) {
    try {
        PyObject* fallback = PyTuple_GET_ITEM(state, 0);
        int mode = static_cast<int>(PyLong_AS_LONG(PyTuple_GET_ITEM(state, 1)));
        if ((!kwnames || PyTuple_GET_SIZE(kwnames) == 0)) {
            if (nargs == 0) {
                return alloc_grad_ctx(fallback, mode != 1, mode);
            }
            if (nargs == 1) {
                PyObject* a0 = args[0];
                if (a0 == Py_None && mode != 2) {
                    return alloc_grad_ctx(fallback, mode != 1, mode);
                }
                if (mode == 2 && PyBool_Check(a0)) {
                    return alloc_grad_ctx(fallback, a0 == Py_True, mode);
                }
            }
        }
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(nargs), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in grad mode call");
        return nullptr;
    }
}

} // namespace

PyObject* make_fast_grad_mode(PyObject* fallback, int mode) {
    if (!PyCallable_Check(fallback)) {
        PyErr_SetString(PyExc_TypeError, "fallback must be callable");
        return nullptr;
    }
    static PyMethodDef defs[3] = {
        {"no_grad", reinterpret_cast<PyCFunction>(fast_grad_mode_call),
         METH_FASTCALL | METH_KEYWORDS,
         "no_grad($self, /, func=None)\n--\n\nContext-manager that disables gradient calculation."},
        {"enable_grad", reinterpret_cast<PyCFunction>(fast_grad_mode_call),
         METH_FASTCALL | METH_KEYWORDS,
         "enable_grad($self, /, func=None)\n--\n\nContext-manager that enables gradient calculation."},
        {"inference_mode", reinterpret_cast<PyCFunction>(fast_grad_mode_call),
         METH_FASTCALL | METH_KEYWORDS,
         "inference_mode($self, /, mode=True)\n--\n\nContext-manager that enables or disables inference mode."},
    };
    int idx = (mode >= 0 && mode <= 2) ? mode : 0;
    PyObjHolder mode_obj(PyLong_FromLong(idx));
    PyObjHolder state(PyTuple_Pack(2, fallback, mode_obj.obj));
    if (!state.obj) return nullptr;
    PyObject* owner = PyObject_GetAttrString(fallback, "__module__");
    if (!owner) {
        PyErr_Clear();
        owner = Py_None;
        Py_INCREF(owner);
    }
    PyObjHolder owner_hold(owner);
    return PyCFunction_NewEx(&defs[idx], state.obj, owner_hold.obj);
}

bool is_inference_mode_enabled() {
    return tls_inference_mode;
}

bool set_inference_mode_enabled(bool enabled) {
    bool prev = tls_inference_mode;
    tls_inference_mode = enabled;
    return prev;
}

} // namespace jittor
