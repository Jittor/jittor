#include "bindings/pyjt/fast/py_fast_internal.h"
#include "ops/backend_dispatch.h"

namespace jittor {
using namespace compat_fast_detail;

bool pending_cuda_code_is(VarHolder* value, const string& source, const string& header) {
    auto* var = value->var;
    auto* op = var->input();
    if (var->is_finished() || !op || !op->is_op(get_op_id("code"))) return false;
    const auto* code = static_cast<const CodeOp*>(op);
    // Prepared CodeOps keep the launch program in the source table.
    if (code->prepared_cuda_source) {
        const string *h = nullptr, *src = nullptr;
        return code_source_raw(*code->prepared_cuda_source, h, src)
            && *src == source && *h == header;
    }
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
    auto fn = lookup_rocm_device_properties_hook();
    if (fn) return fn(device);
    Py_RETURN_NONE;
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


bool try_cuda_eager_fused_adamw(PyObject* active_entries, double lr, double beta1,
                                double beta2, double weight_decay, double eps,
                                bool torch_foreach, bool scalar_recip) {
    const auto* h = lookup_cuda_eager_adamw_hooks();
    if (h && h->try_fused_adamw) {
        return h->try_fused_adamw(
            active_entries, lr, beta1, beta2, weight_decay, eps, torch_foreach, scalar_recip);
    }
    return false;
}

PyObject* try_cuda_eager_clip_grad_norm(PyObject* grads_obj, double max_norm,
                                        double eps, PyObject* result_type, double order) {
    auto fn = lookup_cuda_eager_clip_grad_norm();
    if (fn) {
        return fn(grads_obj, max_norm, eps, result_type, order);
    }
    Py_RETURN_NONE;
}

PyObject* acl_eager_matmul_py(PyObject* a_obj, PyObject* b_obj,
                              bool trans_a, bool trans_b, bool allow_hf32) {
    const auto* h = lookup_acl_eager_matmul_hooks();
    if (h && h->matmul_py)
        return h->matmul_py(a_obj, b_obj, trans_a, trans_b, allow_hf32);
    Py_RETURN_NONE;
}

PyObject* acl_eager_matmul_fast(PyObject* a_obj, PyObject* b_obj,
                                bool is_bmm, PyObject* tensor_type) {
    const auto* h = lookup_acl_eager_matmul_hooks();
    if (h && h->matmul_fast)
        return h->matmul_fast(a_obj, b_obj, is_bmm, tensor_type);
    return nullptr;
}

PyObject* acl_eager_linear_dispatch(PyObject* x_obj, PyObject* w_obj,
                                    PyObject* bias_obj, bool allow_hf32) {
    const auto* h = lookup_acl_eager_matmul_hooks();
    if (h && h->linear_dispatch)
        return h->linear_dispatch(x_obj, w_obj, bias_obj, allow_hf32);
    return nullptr;
}

bool try_acl_eager_fused_adamw(PyObject* active_entries, double lr, double beta1,
                               double beta2, double weight_decay, double eps) {
    const auto* h = lookup_acl_eager_optim_hooks();
    if (h && h->try_fused_adamw)
        return h->try_fused_adamw(active_entries, lr, beta1, beta2, weight_decay, eps);
    return false;
}

PyObject* try_acl_eager_clip_grad_norm(PyObject* grads_obj, double max_norm,
                                       double eps, PyObject* result_type) {
    const auto* h = lookup_acl_eager_optim_hooks();
    if (h && h->try_clip_grad_norm)
        return h->try_clip_grad_norm(grads_obj, max_norm, eps, result_type);
    Py_RETURN_NONE;
}

int64 acl_adamw_graph_desc_count_py() {
    const auto* h = lookup_acl_eager_matmul_hooks();
    return (h && h->adamw_graph_desc_count) ? h->adamw_graph_desc_count() : 0;
}

vector<int64> acl_conv_bn_launch_counts_py() {
    const auto* h = lookup_acl_eager_matmul_hooks();
    return (h && h->conv_bn_launch_counts) ? h->conv_bn_launch_counts() : vector<int64>{0, 0};
}

vector<int64> acl_training_resize_launch_counts_py() {
    const auto* h = lookup_acl_eager_matmul_hooks();
    return (h && h->training_resize_launch_counts)
        ? h->training_resize_launch_counts() : vector<int64>{0, 0};
}

vector<int64> acl_workspace_stats_py() {
    const auto* h = lookup_acl_eager_matmul_hooks();
    return (h && h->workspace_stats) ? h->workspace_stats() : vector<int64>{0, 0, 0, 0};
}

PyObject* try_extract_acl_linear_ce_inputs(PyObject* logits_obj) {
    const auto* h = lookup_acl_eager_matmul_hooks();
    if (h && h->extract_linear_ce_inputs)
        return h->extract_linear_ce_inputs(logits_obj);
    Py_RETURN_NONE;
}

static inline bool provider_has_true_flag(PyObject* provider, PyObject* interned_key) {
    if (!provider || provider == Py_None) return true;
    if (PyFunction_Check(provider)) {
        PyObject** dict_ptr = _PyObject_GetDictPtr(provider);
        PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
        if (!dict || !PyDict_CheckExact(dict)) return false;
        PyObject* val = PyDict_GetItem(dict, interned_key);
        if (!val) return false;
        if (val == Py_True) return true;
        if (val == Py_False) return false;
        Py_INCREF(val);
        PyObjHolder hold(val);
        int truth = PyObject_IsTrue(val);
        if (truth < 0) {
            PyErr_Clear();
            return false;
        }
        return truth == 1;
    }
    PyObject* attr = PyObject_GetAttr(provider, interned_key);
    if (!attr) {
        PyErr_Clear();
        return false;
    }
    PyObjHolder holder(attr);
    int truth = PyObject_IsTrue(attr);
    if (truth < 0) {
        PyErr_Clear();
        return false;
    }
    return truth == 1;
}

static inline bool provider_is_builtin_adamw(PyObject* provider, BackendId backend) {
    if (!provider || provider == Py_None) return true;
    PyObject* k_id = nullptr;
    PyObject* k_flag = nullptr;
    if (backend == BackendId::Cuda) {
        static PyObject* s_cuda_id = PyUnicode_InternFromString("_builtin_cuda_fused_adamw_identity");
        static PyObject* s_cuda_flag = PyUnicode_InternFromString("_is_builtin_cuda_fused_adamw");
        k_id = s_cuda_id;
        k_flag = s_cuda_flag;
    } else if (backend == BackendId::Acl) {
        static PyObject* s_acl_id = PyUnicode_InternFromString("_builtin_acl_fused_adamw_identity");
        static PyObject* s_acl_flag = PyUnicode_InternFromString("_is_builtin_acl_fused_adamw");
        k_id = s_acl_id;
        k_flag = s_acl_flag;
    } else {
        return false;
    }
    static PyObject* k_wrapped = PyUnicode_InternFromString("__wrapped__");
    if (PyFunction_Check(provider)) {
        PyObject** dict_ptr = _PyObject_GetDictPtr(provider);
        PyObject* dict = dict_ptr ? *dict_ptr : nullptr;
        if (dict && PyDict_CheckExact(dict)) {
            if (PyDict_GetItem(dict, k_wrapped) != nullptr) return false;
            PyObject* id_val = PyDict_GetItem(dict, k_id);
            if (id_val != nullptr) return id_val == provider;
        }
        return provider_has_true_flag(provider, k_flag);
    }
    PyObject* wrapped_attr = PyObject_GetAttr(provider, k_wrapped);
    if (wrapped_attr) {
        Py_DECREF(wrapped_attr);
        return false;
    }
    PyErr_Clear();
    PyObject* id_attr = PyObject_GetAttr(provider, k_id);
    if (id_attr) {
        const bool same = (id_attr == provider);
        Py_DECREF(id_attr);
        return same;
    }
    PyErr_Clear();
    return provider_has_true_flag(provider, k_flag);
}

bool try_eager_fused_adamw(PyObject* active_entries, double lr, double beta1,
                           double beta2, double weight_decay, double eps,
                           bool torch_foreach, bool scalar_recip, PyObject* provider) {
    if (torch_dispatch_mode_active || keep_graph || save_mem || profiler_enable
            || step_trace_active() || graph_capture_active() || state_capture_active())
        return false;
    const BackendId backend = accelerator_backend_id();
    if ((backend != BackendId::Cuda && backend != BackendId::Acl)
            || !provider_is_builtin_adamw(provider, backend))
        return false;
    struct ScopedNoGrad {
        bool& flag;
        bool prev;
        bool changed;
        ScopedNoGrad() : flag(runtime_flag_no_grad()), prev(flag), changed(!prev) {
            if (changed) set_runtime_no_grad_with_probe(flag, true);
        }
        ~ScopedNoGrad() {
            if (changed) set_runtime_no_grad_with_probe(flag, prev);
        }
    } no_grad_scope;
    if (backend == BackendId::Cuda) {
        return try_cuda_eager_fused_adamw(
            active_entries, lr, beta1, beta2, weight_decay, eps, torch_foreach, scalar_recip);
    }
    return try_acl_eager_fused_adamw(
        active_entries, lr, beta1, beta2, weight_decay, eps);
}

PyObject* try_eager_clip_grad_norm(PyObject* grads_obj, double max_norm,
                                   double eps, PyObject* result_type, double order) {
    if (torch_dispatch_mode_active) Py_RETURN_NONE;
    const BackendId backend = accelerator_backend_id();
    if (backend == BackendId::Cuda) {
        return try_cuda_eager_clip_grad_norm(grads_obj, max_norm, eps, result_type, order);
    }
    if (backend == BackendId::Acl && eps >= 0.0 && order == 2.0) {
        return try_acl_eager_clip_grad_norm(grads_obj, max_norm, eps, result_type);
    }
    Py_RETURN_NONE;
}

} // namespace jittor
