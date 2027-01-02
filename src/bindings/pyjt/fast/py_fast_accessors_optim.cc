#include "bindings/pyjt/fast/py_fast_internal.h"
#if PY_VERSION_HEX < 0x030A0000
#include <frameobject.h>
#endif
#include "mem/allocator/sfrl_allocator.h"
#include "ops/backend_dispatch.h"
#include "ops/composite/tape_op.h"
#include "runtime/traversal_epoch.h"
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


#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
namespace {

PyObject* resolve_authentic_jittor_backend_module(PyObject* mod_name_obj, const char* mstr) {
    if (!mstr || strncmp(mstr, "jittor.backends.", 16) != 0 || mstr[16] == '\0')
        return nullptr;
    PyObject* sys_modules = PyImport_GetModuleDict();
    if (!sys_modules || !PyDict_Check(sys_modules)) return nullptr;
    PyObject* target_mod = PyDict_GetItem(sys_modules, mod_name_obj);
    if (!target_mod || !PyModule_Check(target_mod)) return nullptr;
    static PyObject* k_jittor = PyUnicode_InternFromString("jittor");
    if (!k_jittor) return nullptr;
    PyObject* cur = PyDict_GetItem(sys_modules, k_jittor);
    if (!cur || !PyModule_Check(cur)) return nullptr;
    // Walk the real imported package attribute chain `jittor.backends.<...>`
    // so an orphaned `sys.modules["jittor.backends.fake"]` entry cannot spoof
    // a built-in backend module.
    const char* seg = mstr + 7;  // right after "jittor."
    while (*seg != '\0') {
        const char* dot = strchr(seg, '.');
        const Py_ssize_t len = dot ? static_cast<Py_ssize_t>(dot - seg)
                                   : static_cast<Py_ssize_t>(strlen(seg));
        if (len <= 0) return nullptr;
        PyObjHolder seg_key(PyUnicode_FromStringAndSize(seg, len));
        if (!seg_key.obj) {
            PyErr_Clear();
            return nullptr;
        }
        PyObject* cur_dict = PyModule_GetDict(cur);
        if (!cur_dict || !PyDict_Check(cur_dict)) return nullptr;
        PyObject* next = PyDict_GetItem(cur_dict, seg_key.obj);
        if (!next || !PyModule_Check(next)) return nullptr;
        cur = next;
        if (!dot) break;
        seg = dot + 1;
    }
    return cur == target_mod ? target_mod : nullptr;
}

bool is_builtin_backend_tapes_fn(Op* op) {
    auto* top = dynamic_cast<Tapes*>(op);
    if (!top || !top->callback.python_callable) return false;
    PyObject* cb = reinterpret_cast<PyObject*>(top->callback.python_callable);
    if (!PyMethod_Check(cb)) return false;
    PyObject* self_obj = PyMethod_GET_SELF(cb);
    if (!self_obj) return false;
    PyTypeObject* tp = Py_TYPE(self_obj);
    if (!tp) return false;

    static PyObject* k_grad = PyUnicode_InternFromString("grad");
    static PyObject* k_execute = PyUnicode_InternFromString("execute");
    static PyObject* k_dunder_name = PyUnicode_InternFromString("__name__");
    static PyObject* k_dunder_module = PyUnicode_InternFromString("__module__");
    if (!k_grad || !k_execute || !k_dunder_name || !k_dunder_module) return false;

    // Inspect the class's own `grad` & `execute` PyFunction objects (Tapes
    // binds `self.grad_wrapper` from `jt.Function`). `PyFunction_GetGlobals`
    // is immutable at function creation and points directly to the defining
    // module's dict, so spoofing `cls.__module__` can never forge it.
    PyObject* grad_fn = _PyType_Lookup(tp, k_grad);
    PyObject* exec_fn = _PyType_Lookup(tp, k_execute);
    if (!grad_fn || !PyFunction_Check(grad_fn) || !exec_fn || !PyFunction_Check(exec_fn))
        return false;
    PyObject* fn_globals = PyFunction_GetGlobals(grad_fn);
    if (!fn_globals || !PyDict_Check(fn_globals) || PyFunction_GetGlobals(exec_fn) != fn_globals)
        return false;

    static constexpr int kMaxCachedTypes = 64;
    struct VerifiedBackendTapesEntry {
        PyObject* tp_weakref = nullptr;
        PyObject* grad_weakref = nullptr;
        PyObject* mod_name_key = nullptr;
        unsigned int tp_version_tag = 0;
    };
    static VerifiedBackendTapesEntry cache[kMaxCachedTypes] = {};
    static int next_evict = 0;

    // Fast path: match live weakrefs + tp_version_tag (mutating `cls.__module__`
    // or replacing `cls.grad`/`cls.execute` calls PyType_Modified, invalidating
    // tp_version_tag immediately) and verify sys.modules still owns `fn_globals`.
    const unsigned int cur_ver = tp->tp_version_tag;
    if (cur_ver != 0) {
        PyObject* sys_modules = PyImport_GetModuleDict();
        for (int i = 0; i < kMaxCachedTypes; ++i) {
            const auto& e = cache[i];
            if (e.tp_version_tag != cur_ver || !e.tp_weakref || !e.grad_weakref || !e.mod_name_key)
                continue;
            if (PyWeakref_GetObject(e.tp_weakref) == reinterpret_cast<PyObject*>(tp)
                    && PyWeakref_GetObject(e.grad_weakref) == grad_fn) {
                PyObject* mod_obj = sys_modules ? PyDict_GetItem(sys_modules, e.mod_name_key) : nullptr;
                if (mod_obj && PyModule_Check(mod_obj) && PyModule_GetDict(mod_obj) == fn_globals) {
                    return true;
                }
                break;
            }
        }
    }

    PyObject* g_mod_name = PyDict_GetItem(fn_globals, k_dunder_name);
    if (!g_mod_name || !PyUnicode_Check(g_mod_name)) return false;
    const char* g_mstr = PyUnicode_AsUTF8(g_mod_name);
    if (!g_mstr) {
        PyErr_Clear();
        return false;
    }
    PyObject* real_mod = resolve_authentic_jittor_backend_module(g_mod_name, g_mstr);
    if (!real_mod || PyModule_GetDict(real_mod) != fn_globals) return false;

    // Also verify the live `tp.__module__` matches the defining module so any
    // class whose `__module__` was mutated away immediately stops matching.
    PyObjHolder tp_mod(PyObject_GetAttr(reinterpret_cast<PyObject*>(tp), k_dunder_module));
    if (!tp_mod.obj) {
        PyErr_Clear();
        return false;
    }
    if (!PyUnicode_Check(tp_mod.obj) || PyUnicode_Compare(tp_mod.obj, g_mod_name) != 0) {
        if (PyErr_Occurred()) PyErr_Clear();
        return false;
    }

    const unsigned int verified_ver = tp->tp_version_tag;
    if (verified_ver != 0) {
        PyObject* tp_wr = PyWeakref_NewRef(reinterpret_cast<PyObject*>(tp), nullptr);
        PyObject* g_wr = tp_wr ? PyWeakref_NewRef(grad_fn, nullptr) : nullptr;
        if (tp_wr && g_wr) {
            int slot = -1;
            for (int i = 0; i < kMaxCachedTypes; ++i) {
                if (!cache[i].tp_weakref
                        || PyWeakref_GetObject(cache[i].tp_weakref) == Py_None
                        || PyWeakref_GetObject(cache[i].grad_weakref) == Py_None
                        || (PyWeakref_GetObject(cache[i].tp_weakref) == reinterpret_cast<PyObject*>(tp)
                            && PyWeakref_GetObject(cache[i].grad_weakref) == grad_fn)) {
                    slot = i;
                    break;
                }
            }
            if (slot < 0) {
                slot = next_evict;
                next_evict = (next_evict + 1) & (kMaxCachedTypes - 1);
            }
            Py_XDECREF(cache[slot].tp_weakref);
            Py_XDECREF(cache[slot].grad_weakref);
            Py_XDECREF(cache[slot].mod_name_key);
            Py_INCREF(g_mod_name);
            cache[slot] = {tp_wr, g_wr, g_mod_name, verified_ver};
        } else {
            Py_XDECREF(tp_wr);
            Py_XDECREF(g_wr);
            PyErr_Clear();
        }
    }
    return true;
}

bool is_vjp_seed_direct_tapes_fn(Op* op) {
    auto* top = dynamic_cast<Tapes*>(op);
    if (!top || !top->callback.python_callable) return false;
    PyObject* cb = reinterpret_cast<PyObject*>(top->callback.python_callable);
    if (!PyMethod_Check(cb)) return false;
    PyObject* self_obj = PyMethod_GET_SELF(cb);
    if (!self_obj) return false;
    PyTypeObject* tp = Py_TYPE(self_obj);
    if (!tp) return false;

    static PyObject* k_ag_mod = PyUnicode_InternFromString("jittor.compat.torch.autograd");
    static PyObject* k_vjp_cls = PyUnicode_InternFromString("_VJPSeedDirect");
    static PyObject* k_grad = PyUnicode_InternFromString("grad");
    static PyObject* k_dunder_module = PyUnicode_InternFromString("__module__");
    if (!k_ag_mod || !k_vjp_cls || !k_grad || !k_dunder_module) return false;
    PyObject* sys_modules = PyImport_GetModuleDict();
    PyObject* ag_mod = sys_modules ? PyDict_GetItem(sys_modules, k_ag_mod) : nullptr;
    if (!ag_mod || !PyModule_Check(ag_mod)) return false;
    PyObject* ag_dict = PyModule_GetDict(ag_mod);
    if (!ag_dict || !PyDict_Check(ag_dict)) return false;
    PyObject* expected_cls = PyDict_GetItem(ag_dict, k_vjp_cls);
    if (expected_cls != reinterpret_cast<PyObject*>(tp)) return false;
    PyObject* grad_fn = _PyType_Lookup(tp, k_grad);
    if (!grad_fn || !PyFunction_Check(grad_fn) || PyFunction_GetGlobals(grad_fn) != ag_dict)
        return false;
    PyObjHolder tp_mod(PyObject_GetAttr(reinterpret_cast<PyObject*>(tp), k_dunder_module));
    if (!tp_mod.obj) {
        PyErr_Clear();
        return false;
    }
    if (!PyUnicode_Check(tp_mod.obj) || PyUnicode_Compare(tp_mod.obj, k_ag_mod) != 0) {
        if (PyErr_Occurred()) PyErr_Clear();
        return false;
    }
    return true;
}

}  // namespace

static bool forward_graph_is_pure_native_accelerator(Var* root) {
    if (!root || root->is_finished()) return true;
    const BackendId expected_backend = accelerator_backend_id();
    if (!runtime_use_cuda()
            || (expected_backend != BackendId::Cuda && expected_backend != BackendId::Acl)
            || keep_graph || graph_capture_active() || state_capture_active()
            || save_mem || profiler_enable || step_trace_active()
            || async_exec_inflight.load(std::memory_order_acquire) != 0)
        return false;
    static constexpr int kMaxVars = 512;
    static constexpr int kMaxOps = 256;
    vector<Var*> stack;
    stack.reserve(64);
    // Vars and Ops are distinct Nodes. One epoch deduplicates both,
    // retaining the original bounds on each kind of graph node.
    TraversalEpoch seen("grad_optional_prepare.accelerator");
    int var_count = 1, op_count = 0;
    auto first_op = [&](Op* op) {
        if (seen.marked(op)) return false;
        seen.mark(op);
        ++op_count;
        return true;
    };
    std::unordered_set<const Var*> builtin_code_vars;
    stack.push_back(root);
    seen.mark(root);

    auto match_op = [](Op* op, OpId& slot, const char* key) -> bool {
        if (!slot && has_op(key)) slot = get_op_id(key);
        return slot && op->is_op(slot);
    };
    static OpId id_binary{}, id_unary{}, id_reduce{}, id_broadcast_to{};
    static OpId id_reindex{}, id_reindex_reduce{}, id_reshape{}, id_transpose{};
    static OpId id_clone{}, id_matmul{}, id_cublas_matmul{}, id_cublas_bmm{};
    static OpId id_fast_loss{}, id_fast_gelu{}, id_fast_silu{};
    static OpId id_fast_unary_ext{}, id_fast_binary_ext{};
    static OpId id_fast_ln{}, id_fast_rmsn{}, id_fast_cat2{}, id_fast_cat_n{};
    static OpId id_getitem{}, id_get_item{}, id_concat{};
    static OpId id_cudnn_conv{}, id_cudnn_conv3d{}, id_array{}, id_code{};

    auto op_allowed = [&](Op* op, Var* out_v) -> bool {
        if (match_op(op, id_binary, "binary")
                || match_op(op, id_unary, "unary")
                || match_op(op, id_reduce, "reduce")
                || match_op(op, id_broadcast_to, "broadcast_to")
                || match_op(op, id_reindex, "reindex")
                || match_op(op, id_reindex_reduce, "reindex_reduce")
                || match_op(op, id_reshape, "reshape")
                || match_op(op, id_transpose, "transpose")
                || match_op(op, id_clone, "clone")
                || match_op(op, id_matmul, "matmul")
                || match_op(op, id_cublas_matmul, "cublas_matmul")
                || match_op(op, id_cublas_bmm, "cublas_batched_matmul")
                || match_op(op, id_fast_loss, "fast_loss")
                || match_op(op, id_fast_gelu, "fast_gelu")
                || match_op(op, id_fast_silu, "fast_silu")
                || match_op(op, id_fast_unary_ext, "fast_unary_ext")
                || match_op(op, id_fast_binary_ext, "fast_binary_ext")
                || match_op(op, id_fast_ln, "fast_layer_norm")
                || match_op(op, id_fast_rmsn, "fast_rms_norm")
                || match_op(op, id_fast_cat2, "fast_cat2")
                || match_op(op, id_fast_cat_n, "fast_cat_n")
                || match_op(op, id_getitem, "getitem")
                || match_op(op, id_get_item, "get_item")
                || match_op(op, id_concat, "concat")
                || match_op(op, id_cudnn_conv, "cudnn_conv")
                || match_op(op, id_cudnn_conv3d, "cudnn_conv3d"))
            return true;
        if (match_op(op, id_array, "array") && out_v && out_v->num == 1)
            return true;
        if (expected_backend == BackendId::Acl) {
            // ACL backend dispatch keeps these operations as named graph nodes.
            // Admission remains guarded by placement, callback, meta, and
            // control-dependency checks in the traversal above.
            const char* name = op->name();
            static constexpr const char* kAclPureNames[] = {
                "embedding", "linear", "softmax", "layer_norm", "rms_norm",
                "mapped_relu", "mapped_relu_bwd", "mapped_softmax",
                "mapped_softmax_bwd", "mapped_layer_norm", "mapped_layer_norm_bwd",
                "mapped_rms_norm", "mapped_matmul", "mapped_packed_matmul",
                "mapped_gelu", "mapped_gelu_bwd", "mapped_concat", "mapped_conv2d",
                "mapped_conv2d_bwd", "mapped_max_pool2d", "mapped_max_pool2d_bwd",
                "acl_embedding", "acl_linear", "acl_softmax",
                "acl_layer_norm", "acl_rms_norm", "acl_matmul", "acl_bmm",
                "acl_convolution", "acl_conv2d", "acl_gather", "acl_reduce",
            };
            for (const char* allowed : kAclPureNames)
                if (name && std::strcmp(name, allowed) == 0) return true;
        }
        return false;
    };
    while (!stack.empty()) {
        Var* v = stack.back();
        stack.pop_back();
        if (!v || v->is_finished()) continue;
        if (v->is_meta || v->flag(VarFlags::_kept) || v->flag(VarFlags::_execution_failed))
            return false;
        Op* op = v->input();
        if (!op || op_has_control_deps(op))
            return false;
        // 1-element scalar ArrayOp constants (e.g. loss / accum_steps) are host-placed
        // and fused on GPU; they have no graph inputs.
        if (match_op(op, id_array, "array") && v->num == 1) {
            first_op(op);
            continue;
        }
        // Built-in jittor.backends.* jt.Function wrappers (e.g. GeluTrainingCUDA)
        // emit pure Jittor graph ops and hold a Tapes marker Var with default placement.
        // External / user torch.autograd.Function callbacks (3DGS, fused-ssim, Triton)
        // must keep the pre-backward forward sync.
        if (dynamic_cast<Tapes*>(op) != nullptr) {
            if (is_vjp_seed_direct_tapes_fn(op)) {
                if (!op->flag(OpFlags::_no_input_storage)) return false;
                for (Var* iv : op->inputs()) {
                    if (!iv || iv->is_meta || iv->flag(VarFlags::_execution_failed)
                            || iv->grad_hook)
                        return false;
                    if (iv->is_finished()) {
                        if (iv->num > 1 && (!iv->allocator
                                || allocation_device(iv->allocator).backend != expected_backend))
                            return false;
                    } else if (iv->placement.explicit_backend
                               && iv->placement.device.backend != expected_backend) {
                        return false;
                    }
                }
                if (first_op(op) && op_count > kMaxOps)
                    return false;
                continue;
            }
            if (!is_builtin_backend_tapes_fn(op)) return false;
        } else if (match_op(op, id_code, "code")) {
            if (v->placement.explicit_backend && v->placement.device.backend != expected_backend)
                return false;
            if (builtin_code_vars.count(v) == 0)
                return false;
        } else if (dynamic_cast<TapeOp*>(op) != nullptr) {
            if (v->placement.explicit_backend && v->placement.device.backend != expected_backend)
                return false;
            if (op->_inputs.size() >= 2) {
                Var* body_v = nullptr;
                bool has_builtin_tapes = false;
                for (Var* iv : op->inputs()) {
                    if (!body_v) {
                        body_v = iv;
                    } else if (iv && iv->input() && is_builtin_backend_tapes_fn(iv->input())) {
                        has_builtin_tapes = true;
                    }
                }
                if (has_builtin_tapes && body_v) {
                    builtin_code_vars.insert(body_v);
                }
            }
        } else {
            if (v->placement.explicit_backend && v->placement.device.backend != expected_backend)
                return false;
            if (!op_allowed(op, v))
                return false;
        }
        if (first_op(op)) {
            if (op_count > kMaxOps) return false;
            for (Var* iv : op->inputs()) {
                if (!iv) continue;
                if (iv->is_finished()) {
                    if (iv->is_meta || iv->flag(VarFlags::_execution_failed)) return false;
                    if (iv->num > 1 && (!iv->allocator
                            || allocation_device(iv->allocator).backend != expected_backend))
                        return false;
                    continue;
                }
                if (!seen.marked(iv)) {
                    seen.mark(iv);
                    if (++var_count > kMaxVars) return false;
                    stack.push_back(iv);
                }
            }
        }
    }
    return true;
}
#endif

PyObject* grad_optional_prepare(VarHolder* loss,
    const vector<VarHolder*>& targets, bool retain_graph, bool create_graph,
    PyObject* hook_results) {
    bool has_meta = (loss && loss->var && loss->var->is_meta);
    if (!has_meta) {
        for (auto* target : targets) {
            if (target && target->var && target->var->is_meta) {
                has_meta = true;
                break;
            }
        }
    }
    if (!has_meta && loss && loss->var && !loss->var->is_finished()) {
        // Also detect meta inputs beneath a non-meta scalar wrapper (e.g. _VJPSeedDirect).
        TraversalEpoch mvis("grad_optional_prepare.meta");
        std::vector<Var*> mstack;
        mstack.push_back(loss->var);
        while (!mstack.empty() && !has_meta) {
            Var* cur = mstack.back();
            mstack.pop_back();
            if (!cur || mvis.marked(cur)) continue;
            mvis.mark(cur);
            if (cur->is_meta) { has_meta = true; break; }
            if (cur->is_finished()) continue;
            Op* op = cur->input();
            if (!op) continue;
            for (Var* iv : op->inputs()) {
                if (iv) {
                    if (iv->is_meta) { has_meta = true; break; }
                    if (!iv->is_finished()) mstack.push_back(iv);
                }
            }
        }
    }
    if (!has_meta && loss && loss->var && !loss->var->is_finished()
            && !graph_capture_active() && !state_capture_active()) {
        bool need_fwd_sync = retain_graph || create_graph;
#if (defined(IS_CUDA) && !defined(IS_COREX)) || defined(IS_ACL)
        if (!need_fwd_sync) {
            need_fwd_sync = !forward_graph_is_pure_native_accelerator(loss->var);
        }
#else
        need_fwd_sync = true;
#endif
        if (need_fwd_sync) {
            loss->sync(false, false);
        }
    }
    // Use the same differentiation and alias observation as grad_optional,
    // including any live pre-mutation leaf aliases from no_grad metadata views.
    const int64 before_backward = total_node.load(std::memory_order_relaxed);
    auto grads = grad_with_prior_leaves(
        loss, targets, retain_graph, false, hook_results && PyDict_Check(hook_results));
    vector<Var*> inputs;
    inputs.reserve(targets.size());
    for (auto* target : targets) inputs.push_back(target->var);
    bool prepared = !graph_capture_active();
    // Check after traversal: even an unhooked target can receive a hook's
    // replacement unchanged. Detaching it here would lose its native ID.
    if (hook_results && PyDict_Check(hook_results) && PyDict_Size(hook_results))
        prepared = false;
    for (size_t i = 0; i < grads.size(); ++i)
        if (grads[i] && grads[i]->dtype() != inputs[i]->dtype()) prepared = false;
    std::unordered_map<const Var*, int> grad_ptr_counts;
    if (grads.size() > 1) {
        grad_ptr_counts.reserve(grads.size());
        for (const auto& gv : grads) {
            if (gv.ptr) ++grad_ptr_counts[gv.ptr];
        }
    }
    vector<Maybe<VarHolder>> holders;
    holders.reserve(grads.size());
    for (auto& value : grads) {
        if (!value) {
            holders.emplace_back(nullptr);
            continue;
        }
        // A newly produced, unaliased gradient with one owner can become
        // the stopped leaf directly. Saved values, duplicate outputs returned
        // for multiple leaves, and hook-retained gradients keep a detach view.
        const bool unique_in_grads = grad_ptr_counts.empty() || grad_ptr_counts[value.ptr] == 1;
        bool fresh = unique_in_grads && !value->is_finished() && value->id > before_backward
            && value->liveness.forward.count() == 1 && !value->autograd_alias
            && !value->share_src && !value->share_next && value->input()
            && !value->input()->is_storage_view();
        const bool val_private_alias = !value->autograd_alias
            || (value->autograd_alias.use_count() == 1
                && (!value->autograd_alias->version
                    || value->autograd_alias->version.use_count() == 1));
        if (!fresh && unique_in_grads && value->is_finished() && !value->is_meta && value->num > 0
                && value->id > before_backward
                && value->allocator != nullptr
                && value->liveness.forward.count() == 1
                && value->liveness.backward.count() == 1
                && val_private_alias
                && !value->borrowed_storage
                && !value->share_src && !value->share_prev && !value->share_next
                && (!value->storage || value->storage->ref_count() == 1)
                && !value->holder
                && value->capture_owners == 0
                && !value->flag(VarFlags::_kept)
                && !value->flag(VarFlags::_execution_failed)
                && !value->has_dynamic_shape()
                && !value->has_unresolved_storage_layout()
                && value->_outputs.empty()) {
            // Already-finished eager CUDA/Triton backward output owned solely by
            // grads[i]: keep finished without wrapping in a pending CloneOp.
            fresh = true;
        }
        Var* fresh_view_base = nullptr;
        if (!fresh && unique_in_grads && !value->is_finished() && value->id > before_backward
                && value->liveness.forward.count() == 1 && !value->autograd_alias
                && !value->share_prev && !value->share_next && !value->holder
                && value->_outputs.empty()
                && value->input() && value->input()->is_storage_view()
                && value->input()->_inputs.size() == 1) {
            Var* base = value->input()->inputs().front();
            if (base && (!value->share_src || value->share_src == base)
                    && !base->is_finished() && base->id > before_backward
                    && base->liveness.forward.count() == 0
                    && base->liveness.backward.count() == 1
                    && !base->autograd_alias
                    && !base->share_src && !base->share_prev && !base->share_next
                    && !base->holder
                    && base->_outputs.size() == 1
                    && base->input() && !base->input()->is_storage_view()) {
                fresh = true;
                fresh_view_base = base;
            }
        }
        if (prepared && !create_graph && !fresh) {
            auto placement = value->placement;
            TensorPlacementScope scope(placement.explicit_backend
                ? placement : current_tensor_placement());
            value = detach(value);
        }
        if (prepared && !create_graph && fresh_view_base) {
            fresh_view_base->set_stop_grad();
            fresh_view_base->set_flag(VarFlags::_requires_grad_disabled, 0);
            fresh_view_base->set_flag(VarFlags::_first_order_only, 0);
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
        // Materialize pending accelerator tensors so their backing allocation
        // exists and receives the cross-stream completion fence on free.
        if (v->placement.explicit_backend
                && (v->placement.device.backend == BackendId::Cpu
                    || v->placement.device.backend != accelerator_backend_id()))
            return;
        holder->sync(false, false);
        v = holder->var;
        if (!v || !v->is_finished()) return;
    }
    if (!v->allocator || !v->allocator->is_cuda()) return;
    sfrl_record_block_stream(v->allocator, v->allocation, stream_handle);
}

uint64 cuda_fast_slice_write_vec16_count() {
    const auto* h = lookup_cuda_eager_adamw_hooks();
    return (h && h->slice_write_vec16_count) ? h->slice_write_vec16_count() : 0;
}

int cuda_fast_ops_test_scratch_wait_event_count_py() {
    const auto* h = lookup_cuda_eager_adamw_hooks();
    return (h && h->scratch_wait_event_count) ? h->scratch_wait_event_count() : 0;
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

static bool is_plain_or_tracked_param_list(PyObject* obj);

PyObject* try_optimizer_shape_changes(PyObject* params, PyObject* moments,
    PyObject* variances, PyObject* canonical_types) {
    if ((!is_plain_or_tracked_param_list(params) && !PyTuple_CheckExact(params))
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
#if PY_VERSION_HEX >= 0x03060000 && PY_VERSION_HEX < 0x030C0000
    // PEP 509 guarantees ma_version_tag is globally unique across all dict
    // instances and bumped on every mutation; under the GIL a tiny ring cache
    // turns repeated scans of builtins/globals/type dicts into O(1) hits.
    const uint64_t ver = reinterpret_cast<PyDictObject*>(dict)->ma_version_tag;
    static constexpr int kCacheSize = 32;
    struct DictVerEntry { PyObject* dict; uint64_t ver; };
    static DictVerEntry cache[kCacheSize] = {};
    static int next_slot = 0;
    if (ver != 0) {
        for (int i = 0; i < kCacheSize; ++i) {
            if (cache[i].ver == ver && cache[i].dict == dict) return true;
        }
    }
#endif
    Py_ssize_t position = 0;
    PyObject *key, *value;
    while (PyDict_Next(dict, &position, &key, &value))
        if (!PyUnicode_CheckExact(key)) return false;
#if PY_VERSION_HEX >= 0x03060000 && PY_VERSION_HEX < 0x030C0000
    if (ver != 0) {
        for (int i = 0; i < kCacheSize; ++i) {
            if (cache[i].dict == dict) {
                cache[i].ver = ver;
                return true;
            }
        }
        cache[next_slot] = {dict, ver};
        next_slot = (next_slot + 1) & (kCacheSize - 1);
    }
#endif
    return true;
}

PyObject* intern_cstr_key(const char* name) {
    static constexpr int kMaxKeys = 64;
    struct KeyEntry { const char* ptr; PyObject* obj; };
    static KeyEntry entries[kMaxKeys] = {};
    static int count = 0;
    for (int i = 0; i < count; ++i) {
        if (entries[i].ptr == name) return entries[i].obj;
    }
    for (int i = 0; i < count; ++i) {
        if (strcmp(entries[i].ptr, name) == 0) return entries[i].obj;
    }
    PyObject* obj = PyUnicode_InternFromString(name);
    if (!obj) return nullptr;
    if (count < kMaxKeys) {
        entries[count++] = {name, obj};
        return obj;
    }
    Py_DECREF(obj);
    return nullptr;
}

PyObject* optimizer_type_field(PyObject* type, const char* name) {
    PyObject* key = intern_cstr_key(name);
    return key ? _PyType_Lookup((PyTypeObject*)type, key) : nullptr;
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
    static PyObject* k_builtins = PyUnicode_InternFromString("__builtins__");
    builtins.obj = k_builtins ? PyObject_GetAttr(function, k_builtins) : nullptr;
    if (!builtins.obj) return false;
#else
    // CPython < 3.10 frame construction (PyFrame_New) inherits the active
    // frame's f_builtins when caller and callee share globals; otherwise it
    // resolves builtins from globals["__builtins__"].
    PyFrameObject* frame = PyEval_GetFrame();
    if (!frame) return false;
    if (frame->f_globals == globals) {
        if (!frame->f_builtins || !PyDict_CheckExact(frame->f_builtins)) return false;
        Py_INCREF(frame->f_builtins);
        builtins.obj = frame->f_builtins;
    } else {
        static PyObject* k_builtins = PyUnicode_InternFromString("__builtins__");
        PyObject* raw_b = k_builtins ? PyDict_GetItemWithError(globals, k_builtins) : nullptr;
        if (!raw_b) return false;
        if (PyDict_CheckExact(raw_b)) {
            Py_INCREF(raw_b);
            builtins.obj = raw_b;
        } else if (PyModule_CheckExact(raw_b)) {
            PyObject* md = PyModule_GetDict(raw_b);
            if (!md || !PyDict_CheckExact(md)) return false;
            Py_INCREF(md);
            builtins.obj = md;
        } else {
            return false;
        }
    }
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
    static PyObject* k_fget = PyUnicode_InternFromString("fget");
    static PyObject* k_fset = PyUnicode_InternFromString("fset");
    getter.obj = k_fget ? PyObject_GetAttr(property, k_fget) : nullptr;
    setter.obj = k_fset ? PyObject_GetAttr(property, k_fset) : nullptr;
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
        auto* meta = Py_TYPE(type);
        if (!PyType_Check(type) || !is_standard_meta_getattro(meta)
                || optimizer_type_field(reinterpret_cast<PyObject*>(meta), "shape")
                || optimizer_type_field(reinterpret_cast<PyObject*>(meta), "requires_grad")
                || optimizer_type_field(reinterpret_cast<PyObject*>(meta), "_frontend_native_requires_grad")
                || (optimizer_type_field(type, "shape") != PyTuple_GET_ITEM(protocol, 3)
                    && !is_canonical_tensor_shape_descr(optimizer_type_field(type, "shape")))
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

static bool is_plain_or_tracked_param_list(PyObject* obj);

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
            || (!is_plain_or_tracked_param_list(params) && !PyTuple_CheckExact(params))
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
            || (!is_plain_or_tracked_param_list(params) && !PyTuple_CheckExact(params))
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
        static PyObject* k_fget2 = PyUnicode_InternFromString("fget");
        static PyObject* k_fset2 = PyUnicode_InternFromString("fset");
        PyObjHolder get(k_fget2 ? PyObject_GetAttr(descriptor, k_fget2) : nullptr);
        PyObjHolder set(k_fset2 ? PyObject_GetAttr(descriptor, k_fset2) : nullptr);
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
        if (!checked.insert(cls).second) continue;
#if PY_VERSION_HEX >= 0x030C0000
        // Static builtins such as object keep their dict in interpreter state.
        auto* dict = PyType_GetDict(cls);
#else
        auto* dict = cls->tp_dict;
#endif
        if (!dict || !optimizer_string_keys(dict)) return false;
    }
    return true;
}

// Ordinary function lookup cannot run Python. A metaclass or descriptor can;
// leave those to the original getter rather than calling them speculatively.
int optimizer_plain_writer(PyTypeObject* type, PyObject* writer, PyObject* key,
                           std::unordered_set<PyTypeObject*>& checked) {
    auto* meta = Py_TYPE(type);
    if (!is_standard_meta_getattro(meta)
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

static bool is_plain_or_tracked_param_list(PyObject* obj) {
    if (PyList_CheckExact(obj)) return true;
    if (!PyList_Check(obj)) return false;
    PyTypeObject* tp = Py_TYPE(obj);
    static PyObject* list_getitem = optimizer_type_field((PyObject*)&PyList_Type, "__getitem__");
    static PyObject* list_len = optimizer_type_field((PyObject*)&PyList_Type, "__len__");
    static PyObject* list_iter = optimizer_type_field((PyObject*)&PyList_Type, "__iter__");
    return optimizer_type_field((PyObject*)tp, "__getitem__") == list_getitem
        && optimizer_type_field((PyObject*)tp, "__len__") == list_len
        && optimizer_type_field((PyObject*)tp, "__iter__") == list_iter;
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
    auto protocols_match = [&] {
        return optimizer_adam_protocol(metadata_protocol, types)
            && gradient_publication_protocol(types, state_protocol);
    };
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
        if (!params || !is_plain_or_tracked_param_list(params)
                || !slots || !PyList_CheckExact(slots)
                || PyList_GET_SIZE(params) != PyList_GET_SIZE(slots)) return false;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(params); ++i) {
            if (PyList_GET_ITEM(slots, i) != Py_None) return false;
            auto* p = PyList_GET_ITEM(params, i);
            PyObjHolder identity(PyLong_FromVoidPtr(p));
            if (!identity.obj || PyList_Append(keys.obj, identity.obj) < 0)
                throw std::runtime_error("could not allocate gradient identity");
            auto* g = PyDict_GetItemWithError(gradients, identity.obj);
            if (!g) return false;
            // Backward visits every live optimizer. Defer the accessor checks
            // until the first matching gradient, before inspecting either holder.
            if (rows.empty() && !protocols_match()) return false;
            if (!canonical_optimizer_holder(p, types) || !seen.insert(p).second
                    || !optimizer_type_field((PyObject*)Py_TYPE(p), "_torch_grad")
                    || !canonical_optimizer_holder(g, types)) return false;
            auto* holder = GET_RAW_PTR(VarHolder, p);
            if (holder->view || !holder->get_requires_grad()) return false;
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
            if (PyList_GET_ITEM(slots, i) != Py_None || previous.obj != Py_None)
                return false;
            rows.push_back({p, g, state, slots, identity.obj, i});
        }
    }
    if (rows.empty()) return protocols_match();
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
