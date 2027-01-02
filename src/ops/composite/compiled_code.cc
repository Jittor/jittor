// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/compiled_code.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>

#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "codegen/op_compiler.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "ops/composite/code_op.h"
#include "ops/composite/code_source.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#include "runtime/jit_policy.h"
#include "runtime/runtime.h"

namespace jittor {

DECLARE_FLAG(int, try_use_32bit_index);
DECLARE_FLAG(fast_shared_ptr<loop_options_t>, compile_options);

namespace {

struct PyRefGuard {
    PyObject* obj = nullptr;
    PyRefGuard() = default;
    PyRefGuard(const PyRefGuard&) = delete;
    PyRefGuard& operator=(const PyRefGuard&) = delete;
    ~PyRefGuard() { Py_XDECREF(obj); }
    void reset(PyObject* next = nullptr) {
        Py_XDECREF(obj);
        obj = next;
    }
};

struct PyInputKeepAlive {
    SmallVector<PyObject*, 16> objs;
    SmallVector<VarPtr, 16> vars;
    PyInputKeepAlive() = default;
    PyInputKeepAlive(const PyInputKeepAlive&) = delete;
    PyInputKeepAlive& operator=(const PyInputKeepAlive&) = delete;
    ~PyInputKeepAlive() { clear(); }
    void clear() {
        vars.clear();
        for (PyObject* o : objs) Py_DECREF(o);
        objs.clear();
    }
};

static auto make_code_prepared_single = op_constructor<
    VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, const string*, CodeScalars&&, DataMap&&, string&&,
    std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
    std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");

static auto make_code_prepared_multi = op_constructor<
    vector<VarPtr>, vector<NanoVector>&&, vector<NanoString>&&, vector<Var*>&&,
    const string*, const string*, CodeScalars&&, DataMap&&, string&&,
    std::shared_ptr<CodeEntrySlot>, vector<string>&&, string&&, vector<string>&&, string&&,
    std::shared_ptr<CodeGradCache>, std::shared_ptr<const DataMap>>("code");

std::atomic<int64> g_py_src_cache_hits{0};
std::atomic<int64> g_py_src_cache_misses{0};

static void attach_compile_flags(Var* var, const string& compile_flags) {
    if (!var || compile_flags.empty()) return;
    if (var->loop_options) {
        auto it = var->loop_options.data().find(compile_flags);
        if (it != var->loop_options.data().end() && it->second == 1) return;
    }
    loop_options_t opts = var->loop_options ? var->loop_options.data() : loop_options_t{};
    opts[compile_flags] = 1;
    var->loop_options = move(opts);
}

struct ScopedCompileFlags {
    fast_shared_ptr<loop_options_t> prev;
    bool active = false;
    explicit ScopedCompileFlags(const string& flags) {
        if (!flags.empty()) {
            prev = compile_options;
            loop_options_t merged = prev ? prev.data() : loop_options_t{};
            merged[flags] = 1;
            compile_options = move(merged);
            active = true;
        }
    }
    ~ScopedCompileFlags() {
        if (active) {
            compile_options = move(prev);
        }
    }
    ScopedCompileFlags(const ScopedCompileFlags&) = delete;
    ScopedCompileFlags& operator=(const ScopedCompileFlags&) = delete;
};

// Split a jt.code source into lifted device definitions and host wrapper body
// using the shared lexical splitter in code_source_split.h.
static size_t find_host_body_offset(const string& src) {
    return find_code_host_body_offset(src);
}

static bool is_valid_c_ident(const string& name) {
    if (name.empty()) return false;
    if (!(std::isalpha(static_cast<unsigned char>(name[0])) || name[0] == '_')) return false;
    for (size_t i = 1; i < name.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(name[i]);
        if (!(std::isalnum(c) || c == '_')) return false;
    }
    return true;
}

static string inject_scalar_bindings(const string& src, const vector<string>& scalar_names) {
    if (src.empty() || scalar_names.empty()) return src;
    size_t split = find_host_body_offset(src);
    size_t orig_line = 1 + static_cast<size_t>(std::count(src.begin(), src.begin() + split, '\n'));
    string decls;
    decls.reserve(scalar_names.size() * 44 + 40);
    for (size_t i = 0; i < scalar_names.size(); ++i) {
        decls += "const double " + scalar_names[i] + " = scalar_args[" + std::to_string(i) + "];\n";
    }
    decls += "#line " + std::to_string(orig_line) + " \"jt.code source\"\n";
    string out;
    out.reserve(src.size() + decls.size() + 2);
    out.append(src, 0, split);
    out += '\n';
    out += decls;
    out.append(src, split, string::npos);
    return out;
}

static bool parse_data_dict(PyObject* obj, DataMap& out) {
    if (!obj || obj == Py_None) return true;
    if (!PyDict_Check(obj)) return false;
    // __float__ can clear or rewrite the dict. Own the entire snapshot before
    // converting any value, without allocating a Python list and tuple per item.
    struct Snapshot {
        SmallVector<PyObject*, 16> refs;
        ~Snapshot() {
            for (size_t i = refs.size(); i; --i) Py_DECREF(refs[i - 1]);
        }
    } items;
#ifdef Py_GIL_DISABLED
    Py_BEGIN_CRITICAL_SECTION(obj);
#endif
    items.refs.reserve(2 * static_cast<size_t>(PyDict_Size(obj)));
    Py_ssize_t pos = 0;
    PyObject *k, *v;
    while (PyDict_Next(obj, &pos, &k, &v)) {
        Py_INCREF(k);
        Py_INCREF(v);
        items.refs.push_back(k);
        items.refs.push_back(v);
    }
#ifdef Py_GIL_DISABLED
    Py_END_CRITICAL_SECTION();
#endif
    for (size_t i = 0; i < items.refs.size(); i += 2) {
        PyObject* key = items.refs[i];
        PyObject* val = items.refs[i + 1];
        Py_ssize_t klen = 0;
        const char* kstr = PyUnicode_AsUTF8AndSize(key, &klen);
        if (!kstr) { PyErr_Clear(); return false; }
        string k(kstr, static_cast<size_t>(klen));
        double dv = PyFloat_AsDouble(val);
        if (dv == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return false; }
        out.emplace(std::move(k), dv);
    }
    return true;
}

static bool parse_scalars_seq(PyObject* obj, CodeScalars& out) {
    if (!obj || obj == Py_None) return true;
    PyObject* fast = PySequence_Fast(obj, "scalars must be a sequence of numbers");
    if (!fast) return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    PyObject** raw_items = PySequence_Fast_ITEMS(fast);
    SmallVector<PyObject*, 16> owned;
    owned.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        Py_INCREF(raw_items[i]);
        owned.push_back(raw_items[i]);
    }
    Py_DECREF(fast);
    struct DecrefAll {
        SmallVector<PyObject*, 16>& v;
        ~DecrefAll() { for (PyObject* o : v) Py_DECREF(o); }
    } guard{owned};
    out.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        double v = PyFloat_AsDouble(owned[i]);
        if (v == -1.0 && PyErr_Occurred()) {
            return false;
        }
        out.push_back(v);
    }
    return true;
}

static bool parse_inputs_seq(
    PyObject* obj, vector<Var*>& out, SmallVector<PyObject*, 16>& raw_objs, PyInputKeepAlive& keep_alive
) {
    keep_alive.clear();
    if (!obj || obj == Py_None) return true;
    PyObject* fast = PySequence_Fast(obj, "inputs must be a sequence of Vars");
    if (!fast) return false;
    PyRefGuard seq_guard;
    seq_guard.reset(fast);
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    PyObject** items = PySequence_Fast_ITEMS(fast);
    out.reserve(static_cast<size_t>(n));
    keep_alive.objs.reserve(static_cast<size_t>(n));
    keep_alive.vars.reserve(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = items[i];
        if (!PyObject_TypeCheck(item, &PyjtVarHolder.ht_type)) {
            keep_alive.clear();
            out.clear();
            raw_objs.clear();
            return false;
        }
        auto* vh = GET_RAW_PTR(VarHolder, item);
        if (!vh || !vh->var) {
            keep_alive.clear();
            out.clear();
            raw_objs.clear();
            return false;
        }
        Var* v = vh->grad_input();
        Py_INCREF(item);
        keep_alive.objs.push_back(item);
        keep_alive.vars.push_back(v);
        out.push_back(v);
        raw_objs.push_back(item);
    }
    return true;
}

static bool is_single_shape_and_dtype(PyObject* shape_obj, PyObject* dtype_obj) {
    return is_type<NanoVector>(shape_obj) && is_type<NanoString>(dtype_obj);
}

static bool parse_multi_shapes_dtypes(
    PyObject* shapes_obj, PyObject* dtypes_obj,
    vector<NanoVector>& shapes, vector<NanoString>& dtypes
) {
    PyObject* s_fast = PySequence_Fast(shapes_obj, "shapes must be a sequence");
    if (!s_fast) { PyErr_Clear(); return false; }
    PyObject* d_fast = PySequence_Fast(dtypes_obj, "dtypes must be a sequence");
    if (!d_fast) { Py_DECREF(s_fast); PyErr_Clear(); return false; }
    Py_ssize_t ns = PySequence_Fast_GET_SIZE(s_fast);
    Py_ssize_t nd = PySequence_Fast_GET_SIZE(d_fast);
    if (ns <= 0 || ns != nd) {
        Py_DECREF(s_fast);
        Py_DECREF(d_fast);
        return false;
    }
    PyObject** s_items = PySequence_Fast_ITEMS(s_fast);
    PyObject** d_items = PySequence_Fast_ITEMS(d_fast);
    shapes.reserve(static_cast<size_t>(ns));
    dtypes.reserve(static_cast<size_t>(nd));
    for (Py_ssize_t i = 0; i < ns; ++i) {
        if (!is_type<NanoVector>(s_items[i]) || !is_type<NanoString>(d_items[i])) {
            Py_DECREF(s_fast);
            Py_DECREF(d_fast);
            return false;
        }
        shapes.push_back(from_py_object<NanoVector>(s_items[i]));
        dtypes.push_back(from_py_object<NanoString>(d_items[i]));
    }
    Py_DECREF(s_fast);
    Py_DECREF(d_fast);
    return true;
}

static uint64 compute_code_sig_hash(
    int backend_tag, int math_tag, int use_int64_tag,
    const vector<Var*>& inputs,
    const NanoVector* out_shapes, const NanoString* out_dtypes, size_t n_out
) {
    uint64 h = 14695981039346656037ull;
    auto mix = [&](uint64 v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(static_cast<uint64>(backend_tag));
    mix(static_cast<uint64>(math_tag));
    mix(static_cast<uint64>(use_int64_tag));
    mix(static_cast<uint64>(inputs.size()));
    mix(static_cast<uint64>(n_out));
    for (Var* v : inputs) {
        mix(static_cast<uint64>(v->dtype().data));
        mix(static_cast<uint64>(v->shape.size()));
    }
    for (size_t i = 0; i < n_out; ++i) {
        mix(static_cast<uint64>(out_dtypes[i].data));
        mix(static_cast<uint64>(out_shapes[i].size()));
    }
    return h;
}

static int infer_use_int64_tag(
    const vector<Var*>& inputs, const NanoVector* out_shapes, size_t n_out
) {
    if (try_use_32bit_index) return 0;
    constexpr int64 kI32Max = static_cast<int64>(std::numeric_limits<int32_t>::max());
    for (Var* v : inputs) {
        if (v->num >= kI32Max
                || (v->storage_strides.size() && v->num
                    && v->storage_span_bytes() / v->dsize() >= kI32Max))
            return 1;
    }
    for (size_t i = 0; i < n_out; ++i) {
        int64 prod = 1;
        bool known = true;
        for (size_t d = 0; d < out_shapes[i].size(); ++d) {
            int64 dim = out_shapes[i][d];
            if (dim <= 0) {
                known = false;
                break;
            }
            if (prod >= kI32Max / dim + 1) return 1;
            prod *= dim;
        }
        if (known && prod >= kI32Max) return 1;
    }
    return 0;
}

static int infer_target_backend_tag(const vector<Var*>& inputs, bool has_cuda_src) {
    BackendId requested = BackendId::Cpu;
    bool found_input = false;
    for (Var* v : inputs) {
        if (v->placement.explicit_backend) {
            requested = v->placement.device.backend;
            found_input = true;
            break;
        }
    }
    if (!found_input) {
        auto placement = current_tensor_placement();
        requested = placement.explicit_backend
            ? placement.device.backend
            : execution_target_backend();
    }
    if (requested != BackendId::Cpu && !has_cuda_src) {
        return static_cast<int>(BackendId::Cpu);
    }
    return static_cast<int>(requested);
}

// ===========================================================================
// 1. CompiledCodeHandle (jt.compile_code)
// ===========================================================================

struct CompiledCodeImpl {
    const string* cpu_token = nullptr;
    const string* cuda_token = nullptr;
    vector<string> scalar_names;
    string backend;
    string compile_flags;
    bool multi_grad = false;
    bool default_has_order_writes = false;
    std::shared_ptr<const DataMap> default_data_ptr;
    std::shared_ptr<CodeGradCache> grad_cache;

    static constexpr size_t kMaxCachedSigs = 16;
    struct SigCacheEntry {
        uint64 sig_hash = 0;
        std::shared_ptr<CodeEntrySlot> slot;
    };
    std::mutex cache_mu;
    SmallVector<SigCacheEntry, 8> sig_cache;

    std::shared_ptr<CodeEntrySlot> get_or_create_slot(uint64 sig_hash) {
        std::lock_guard<std::mutex> lock(cache_mu);
        for (const auto& e : sig_cache) {
            if (e.sig_hash == sig_hash) return e.slot;
        }
        if (sig_cache.size() >= kMaxCachedSigs) return nullptr;
        auto slot = std::make_shared<CodeEntrySlot>();
        sig_cache.push_back({sig_hash, slot});
        return slot;
    }
};

struct CompiledCodeObject {
    PyObject_HEAD
    CompiledCodeImpl* impl;
#if PY_VERSION_HEX >= 0x03090000
    vectorcallfunc vectorcall;
#endif
};

static void compiled_code_dealloc(PyObject* self_obj) {
    auto* self = reinterpret_cast<CompiledCodeObject*>(self_obj);
    delete self->impl;
    self->impl = nullptr;
    PyObject_Del(self_obj);
}

static PyObject* compiled_code_repr(PyObject* self_obj) {
    auto* self = reinterpret_cast<CompiledCodeObject*>(self_obj);
    return PyUnicode_FromFormat(
        "<jittor.CompiledCodeHandle cpu=%s cuda=%s scalars=%zu>",
        self->impl->cpu_token ? "yes" : "no",
        self->impl->cuda_token ? "yes" : "no",
        self->impl->scalar_names.size());
}

static PyObject* compiled_code_call_impl(
    CompiledCodeImpl* impl,
    PyObject* const* args,
    Py_ssize_t nargs_pos,
    PyObject* kwnames
) {
    PyObject* shape_obj = nullptr;
    PyObject* dtype_obj = nullptr;
    PyObject* inputs_obj = nullptr;
    PyObject* scalars_obj = nullptr;
    PyObject* data_obj = nullptr;

    if (nargs_pos >= 1) shape_obj = args[0];
    if (nargs_pos >= 2) dtype_obj = args[1];
    if (nargs_pos >= 3) inputs_obj = args[2];
    if (nargs_pos >= 4) scalars_obj = args[3];
    if (nargs_pos >= 5) data_obj = args[4];
    if (nargs_pos > 5) {
        PyErr_SetString(PyExc_TypeError, "CompiledCodeHandle takes at most 5 positional arguments");
        return nullptr;
    }

    if (kwnames) {
        Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
        for (Py_ssize_t i = 0; i < nkw; ++i) {
            PyObject* kw = PyTuple_GET_ITEM(kwnames, i);
            PyObject* val = args[nargs_pos + i];
            const char* name = PyUnicode_AsUTF8(kw);
            if (!name) return nullptr;
            if (std::strcmp(name, "shape") == 0 || std::strcmp(name, "shapes") == 0) shape_obj = val;
            else if (std::strcmp(name, "dtype") == 0 || std::strcmp(name, "dtypes") == 0) dtype_obj = val;
            else if (std::strcmp(name, "inputs") == 0) inputs_obj = val;
            else if (std::strcmp(name, "scalars") == 0) scalars_obj = val;
            else if (std::strcmp(name, "data") == 0) data_obj = val;
            else {
                PyErr_Format(PyExc_TypeError, "CompiledCodeHandle got unexpected keyword argument '%s'", name);
                return nullptr;
            }
        }
    }

    if (!shape_obj || !dtype_obj) {
        PyErr_SetString(PyExc_TypeError, "CompiledCodeHandle requires shape(s) and dtype(s)");
        return nullptr;
    }

    vector<Var*> inputs;
    SmallVector<PyObject*, 16> raw_input_objs;
    PyInputKeepAlive inputs_keep_alive;
    if (!parse_inputs_seq(inputs_obj, inputs, raw_input_objs, inputs_keep_alive)) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_TypeError, "CompiledCodeHandle inputs must be a sequence of jittor.Var");
        return nullptr;
    }

    CodeScalars scalars;
    if (!parse_scalars_seq(scalars_obj, scalars)) {
        return nullptr;
    }
    if (scalars.size() < impl->scalar_names.size()) {
        PyErr_Format(PyExc_ValueError,
            "CompiledCodeHandle expects at least %zu scalar argument(s), got %zu",
            impl->scalar_names.size(), scalars.size());
        return nullptr;
    }

    DataMap data;
    std::shared_ptr<const DataMap> shared_data;
    bool can_use_slot = !impl->default_has_order_writes;
    if (data_obj && data_obj != Py_None) {
        if (impl->default_data_ptr) {
            data = *impl->default_data_ptr;
        }
        DataMap override_data;
        if (!parse_data_dict(data_obj, override_data)) {
            PyErr_SetString(PyExc_TypeError, "CompiledCodeHandle data must be a dict[str, float]");
            return nullptr;
        }
        for (auto& kv : override_data) {
            data[kv.first] = kv.second;
        }
        if (impl->multi_grad && !data.count("multi_grad")) {
            data["multi_grad"] = 1.0;
        }
        can_use_slot = !data.count("_order_prepared_storage_writes");
    } else if (impl->backend == "acl") {
        shared_data = impl->default_data_ptr;
    } else if (impl->default_data_ptr) {
        // Non-ACL user kernels may read/write `data["k"]` (non-const), so give
        // each CodeOp its own mutable DataMap copy rather than aliasing shared_data.
        data = *impl->default_data_ptr;
    }
    if (!impl->compile_flags.empty()) {
        can_use_slot = false;
    }

    try {
        PyTensorFrontendScope frontend_scope(
            nullptr,
            raw_input_objs.empty() ? nullptr : &raw_input_objs[0],
            static_cast<int64>(raw_input_objs.size()),
            true);

        const int btag = infer_target_backend_tag(inputs, impl->cuda_token != nullptr);
        const int mtag = (btag != static_cast<int>(BackendId::Cpu))
            ? current_code_math_policy_tag() : 0;

        if (is_single_shape_and_dtype(shape_obj, dtype_obj)) {
            NanoVector shape = from_py_object<NanoVector>(shape_obj);
            NanoString dtype = from_py_object<NanoString>(dtype_obj);
            std::shared_ptr<CodeEntrySlot> slot;
            if (can_use_slot) {
                const int i64tag = infer_use_int64_tag(inputs, &shape, 1);
                uint64 sig = compute_code_sig_hash(btag, mtag, i64tag, inputs, &shape, &dtype, 1);
                slot = impl->get_or_create_slot(sig);
            }
            VarPtr out = make_code_prepared_single(
                move(shape), dtype, move(inputs),
                impl->cpu_token, impl->cuda_token,
                move(scalars), move(data), string(impl->backend),
                move(slot), {}, "", {}, "", impl->grad_cache, move(shared_data));
            if (!impl->compile_flags.empty()) {
                attach_compile_flags(out.ptr, impl->compile_flags);
            }
            return to_py_object<VarHolder*>(new VarHolder(move(out)));
        }

        vector<NanoVector> shapes;
        vector<NanoString> dtypes;
        if (!parse_multi_shapes_dtypes(shape_obj, dtype_obj, shapes, dtypes)) {
            PyErr_SetString(PyExc_TypeError,
                "CompiledCodeHandle requires matching shape/dtype or list of shapes/dtypes");
            return nullptr;
        }
        std::shared_ptr<CodeEntrySlot> slot;
        if (can_use_slot) {
            const int i64tag = infer_use_int64_tag(inputs, shapes.data(), shapes.size());
            uint64 sig = compute_code_sig_hash(btag, mtag, i64tag, inputs, shapes.data(), dtypes.data(), shapes.size());
            slot = impl->get_or_create_slot(sig);
        }
        vector<VarPtr> outs = make_code_prepared_multi(
            move(shapes), move(dtypes), move(inputs),
            impl->cpu_token, impl->cuda_token,
            move(scalars), move(data), string(impl->backend),
            move(slot), {}, "", {}, "", impl->grad_cache, move(shared_data));
        if (!impl->compile_flags.empty()) {
            for (auto& o : outs) {
                attach_compile_flags(o.ptr, impl->compile_flags);
            }
        }
        return to_py_object<vector_to_tuple<VarHolder*>>(make_vh_vector(move(outs)));
    } catch (const std::exception& e) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(e), e.what());
        return nullptr;
    }
}

#if PY_VERSION_HEX >= 0x03090000
static PyObject* compiled_code_vectorcall(
    PyObject* self_obj, PyObject* const* args, size_t nargsf, PyObject* kwnames
) {
    auto* self = reinterpret_cast<CompiledCodeObject*>(self_obj);
    Py_ssize_t nargs_pos = PyVectorcall_NARGS(nargsf);
    return compiled_code_call_impl(self->impl, args, nargs_pos, kwnames);
}
#else
static PyObject* compiled_code_tp_call(PyObject* self_obj, PyObject* args, PyObject* kwargs) {
    auto* self = reinterpret_cast<CompiledCodeObject*>(self_obj);
    Py_ssize_t nargs_pos = PyTuple_GET_SIZE(args);
    Py_ssize_t nkw = (kwargs && PyDict_Check(kwargs)) ? PyDict_GET_SIZE(kwargs) : 0;
    SmallVector<PyObject*, 16> flat_args;
    flat_args.reserve(static_cast<size_t>(nargs_pos + nkw));
    for (Py_ssize_t i = 0; i < nargs_pos; ++i) {
        flat_args.push_back(PyTuple_GET_ITEM(args, i));
    }
    PyRefGuard kwnames_guard;
    if (nkw > 0) {
        PyObject* kwnames = PyTuple_New(nkw);
        if (!kwnames) return nullptr;
        kwnames_guard.reset(kwnames);
        PyObject* key = nullptr;
        PyObject* val = nullptr;
        Py_ssize_t pos = 0;
        Py_ssize_t idx = 0;
        while (PyDict_Next(kwargs, &pos, &key, &val)) {
            Py_INCREF(key);
            PyTuple_SET_ITEM(kwnames, idx++, key);
            flat_args.push_back(val);
        }
    }
    return compiled_code_call_impl(
        self->impl,
        flat_args.empty() ? nullptr : &flat_args[0],
        nargs_pos,
        kwnames_guard.obj);
}
#endif

static PyTypeObject CompiledCodeType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "jittor_core.CompiledCodeHandle",
    sizeof(CompiledCodeObject),
    0,
    compiled_code_dealloc,
#if PY_VERSION_HEX >= 0x03090000
    offsetof(CompiledCodeObject, vectorcall),
#else
    0,
#endif
    nullptr, nullptr, nullptr,
    compiled_code_repr,
    nullptr, nullptr, nullptr, nullptr,
#if PY_VERSION_HEX >= 0x03090000
    PyVectorcall_Call,
#else
    compiled_code_tp_call,
#endif
    nullptr, nullptr, nullptr, nullptr,
#if PY_VERSION_HEX >= 0x03090000
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL,
#else
    Py_TPFLAGS_DEFAULT,
#endif
    "Zero-copy pre-interned jt.code kernel handle",
};

// ===========================================================================
// 2. Transparent PyObject* Source-Identity Cache Wrapper for jt.code(...)
// ===========================================================================

struct PySrcCacheEntry {
    PyObject* src_obj = nullptr;
    PyObject* hdr_obj = nullptr;
    const string* token = nullptr;
};

constexpr size_t kPySrcCacheSize = 256;
PySrcCacheEntry g_py_src_cache[kPySrcCacheSize]{};
size_t g_py_src_cache_next = 0;

static inline size_t py_src_hash(PyObject* src, PyObject* hdr) {
    uintptr_t a = reinterpret_cast<uintptr_t>(src) >> 4;
    uintptr_t b = reinterpret_cast<uintptr_t>(hdr) >> 4;
    return static_cast<size_t>((a * 11400714819323198485ull ^ (b * 14029467366897019727ull)) & (kPySrcCacheSize - 1));
}

static const string* lookup_or_intern_py_cuda_source(PyObject* src_obj, PyObject* hdr_obj) {
    // Direct-mapped probe + 4-way neighborhood keeps hit latency ~15 ns.
    size_t h = py_src_hash(src_obj, hdr_obj);
    for (size_t probe = 0; probe < 4; ++probe) {
        const auto& e = g_py_src_cache[(h + probe) & (kPySrcCacheSize - 1)];
        if (e.src_obj == src_obj && e.hdr_obj == hdr_obj && e.token) {
            g_py_src_cache_hits.fetch_add(1, std::memory_order_relaxed);
            return e.token;
        }
    }
    Py_ssize_t src_sz = 0, hdr_sz = 0;
    const char* src_p = PyUnicode_AsUTF8AndSize(src_obj, &src_sz);
    if (!src_p || src_sz == 0) { PyErr_Clear(); return nullptr; }
    const char* hdr_p = "";
    if (hdr_obj && hdr_obj != Py_None) {
        hdr_p = PyUnicode_AsUTF8AndSize(hdr_obj, &hdr_sz);
        if (!hdr_p) { PyErr_Clear(); return nullptr; }
    }
    const string* tok = &code_source_token(
        string(hdr_p, static_cast<size_t>(hdr_sz)),
        string(src_p, static_cast<size_t>(src_sz)));
    g_py_src_cache_misses.fetch_add(1, std::memory_order_relaxed);

    // Choose empty slot in the 4-way set, or evict via round-robin within the set.
    size_t victim = (h + (g_py_src_cache_next++ & 3)) & (kPySrcCacheSize - 1);
    for (size_t probe = 0; probe < 4; ++probe) {
        size_t idx = (h + probe) & (kPySrcCacheSize - 1);
        if (!g_py_src_cache[idx].token) { victim = idx; break; }
    }
    auto& slot = g_py_src_cache[victim];
    Py_XDECREF(slot.src_obj);
    Py_XDECREF(slot.hdr_obj);
    Py_INCREF(src_obj);
    Py_XINCREF(hdr_obj);
    slot = {src_obj, hdr_obj, tok};
    return tok;
}

struct FastCodeWrapperObject {
    PyObject_HEAD
    PyObject* orig_code;
#if PY_VERSION_HEX >= 0x03090000
    vectorcallfunc vectorcall;
#endif
};

static void fast_code_dealloc(PyObject* self_obj) {
    auto* self = reinterpret_cast<FastCodeWrapperObject*>(self_obj);
    Py_XDECREF(self->orig_code);
    self->orig_code = nullptr;
    PyObject_Del(self_obj);
}

static PyObject* fast_code_getattro(PyObject* self_obj, PyObject* name) {
    auto* self = reinterpret_cast<FastCodeWrapperObject*>(self_obj);
    if (self->orig_code) {
        PyObject* attr = PyObject_GetAttr(self->orig_code, name);
        if (attr) return attr;
        PyErr_Clear();
    }
    return PyObject_GenericGetAttr(self_obj, name);
}

static bool is_empty_str_or_none(PyObject* obj) {
    if (!obj || obj == Py_None) return true;
    return PyUnicode_Check(obj) && PyUnicode_GET_LENGTH(obj) == 0;
}

static bool is_empty_seq_or_none(PyObject* obj) {
    if (!obj || obj == Py_None) return true;
    if (PyList_Check(obj)) return PyList_GET_SIZE(obj) == 0;
    if (PyTuple_Check(obj)) return PyTuple_GET_SIZE(obj) == 0;
    return false;
}

#if PY_VERSION_HEX >= 0x03090000
static bool format_compile_flags_from_py(
    PyObject* flags_obj, PyObject* include_dirs_obj, PyObject* defines_obj,
    string& out_flags
) {
    static PyObject* fn = nullptr;
    if (!fn) {
        PyObject* mod = PyImport_ImportModule("jittor._core.code_compile");
        if (!mod) return false;
        fn = PyObject_GetAttrString(mod, "_format_compile_flags");
        Py_DECREF(mod);
        if (!fn) return false;
    }
    PyObject* call_args[3] = {
        flags_obj ? flags_obj : Py_None,
        include_dirs_obj ? include_dirs_obj : Py_None,
        defines_obj ? defines_obj : Py_None,
    };
    PyRefGuard res;
    res.reset(PyObject_Vectorcall(fn, call_args, 3, nullptr));
    if (!res.obj) return false;
    Py_ssize_t len = 0;
    const char* p = PyUnicode_AsUTF8AndSize(res.obj, &len);
    if (!p) return false;
    out_flags.assign(p, static_cast<size_t>(len));
    return true;
}

static void attach_compile_flags_to_py_result(PyObject* result, const string& compile_flags) {
    if (!result || compile_flags.empty()) return;
    if (PyObject_TypeCheck(result, &PyjtVarHolder.ht_type)) {
        auto* vh = GET_RAW_PTR(VarHolder, result);
        if (vh && vh->var) attach_compile_flags(vh->var, compile_flags);
        return;
    }
    if (PyTuple_Check(result)) {
        Py_ssize_t n = PyTuple_GET_SIZE(result);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PyTuple_GET_ITEM(result, i);
            if (PyObject_TypeCheck(item, &PyjtVarHolder.ht_type)) {
                auto* vh = GET_RAW_PTR(VarHolder, item);
                if (vh && vh->var) attach_compile_flags(vh->var, compile_flags);
            }
        }
        return;
    }
    if (PyList_Check(result)) {
        Py_ssize_t n = PyList_GET_SIZE(result);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PyList_GET_ITEM(result, i);
            if (PyObject_TypeCheck(item, &PyjtVarHolder.ht_type)) {
                auto* vh = GET_RAW_PTR(VarHolder, item);
                if (vh && vh->var) attach_compile_flags(vh->var, compile_flags);
            }
        }
    }
}

static bool is_enhanced_code_kwarg(const char* name) {
    switch (name[0]) {
        case 'b': return std::strcmp(name, "block") == 0;
        case 'c': return std::strcmp(name, "cuda_kernel") == 0;
        case 'd': return std::strcmp(name, "debug") == 0;
        case 'e': return std::strcmp(name, "eager_compile") == 0;
        case 'g':
            return std::strcmp(name, "grad_fn") == 0
                || std::strcmp(name, "grad_output") == 0
                || std::strcmp(name, "grad_input_count") == 0
                || std::strcmp(name, "grid") == 0;
        case 'i': return std::strcmp(name, "input_names") == 0;
        case 'k': return std::strcmp(name, "kernel_name") == 0;
        case 'l':
            return std::strcmp(name, "like") == 0
                || std::strcmp(name, "launch") == 0;
        case 'm': return std::strcmp(name, "multi_grad") == 0;
        case 'o': return std::strcmp(name, "output_names") == 0;
        case 'p':
            return std::strcmp(name, "params") == 0
                || std::strcmp(name, "pure") == 0;
        case 's':
            return std::strcmp(name, "scratch") == 0
                || std::strcmp(name, "save_inputs") == 0
                || std::strcmp(name, "save_outputs") == 0
                || std::strcmp(name, "shared_mem") == 0;
        case 'u': return std::strcmp(name, "uses_rng") == 0;
        default: return false;
    }
}

static PyObject* call_enhanced_code_from_py(
    PyObject* orig_code, PyObject* const* args, Py_ssize_t nargs_pos, PyObject* kwnames
) {
    static PyObject* fn = nullptr;
    if (!fn) {
        PyObject* mod = PyImport_ImportModule("jittor._core.code_user_api");
        if (!mod) return nullptr;
        fn = PyObject_GetAttrString(mod, "_enhanced_code_call");
        Py_DECREF(mod);
        if (!fn) return nullptr;
    }
    Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    SmallVector<PyObject*, 24> call_args;
    call_args.reserve(static_cast<size_t>(1 + nargs_pos + nkw));
    call_args.push_back(orig_code);
    for (Py_ssize_t i = 0; i < nargs_pos + nkw; ++i) {
        call_args.push_back(args[i]);
    }
    return PyObject_Vectorcall(
        fn,
        &call_args[0],
        static_cast<size_t>(1 + nargs_pos),
        kwnames);
}

static PyObject* fallback_orig_code(
    PyObject* orig_code, PyObject* const* args, size_t nargsf, PyObject* kwnames
) {
    Py_ssize_t nargs_pos = PyVectorcall_NARGS(nargsf);
    if ((nargs_pos >= 1 && PyDict_Check(args[0]))
            || (nargs_pos >= 2 && PyDict_Check(args[1]))
            || (nargs_pos >= 3 && PyDict_Check(args[2]))) {
        return call_enhanced_code_from_py(orig_code, args, nargs_pos, kwnames);
    }
    if (kwnames) {
        Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
        PyObject* flags_obj = nullptr;
        PyObject* include_dirs_obj = nullptr;
        PyObject* defines_obj = nullptr;
        Py_ssize_t stripped = 0;
        for (Py_ssize_t i = 0; i < nkw; ++i) {
            PyObject* kw = PyTuple_GET_ITEM(kwnames, i);
            const char* name = PyUnicode_AsUTF8(kw);
            if (!name) return nullptr;
            PyObject* val = args[nargs_pos + i];
            if (is_enhanced_code_kwarg(name)
                    || (std::strcmp(name, "inputs") == 0 && PyDict_Check(val))
                    || (std::strcmp(name, "outputs") == 0 && PyDict_Check(val))) {
                return call_enhanced_code_from_py(orig_code, args, nargs_pos, kwnames);
            }
            if (std::strcmp(name, "flags") == 0) {
                flags_obj = val;
                ++stripped;
            } else if (std::strcmp(name, "include_dirs") == 0) {
                include_dirs_obj = val;
                ++stripped;
            } else if (std::strcmp(name, "defines") == 0) {
                defines_obj = val;
                ++stripped;
            }
        }
        if (stripped > 0) {
            string compile_flags;
            if (!format_compile_flags_from_py(
                    flags_obj, include_dirs_obj, defines_obj, compile_flags)) {
                return nullptr;
            }
            Py_ssize_t kept_kw = nkw - stripped;
            SmallVector<PyObject*, 16> new_args;
            new_args.reserve(static_cast<size_t>(nargs_pos + kept_kw));
            for (Py_ssize_t i = 0; i < nargs_pos; ++i) {
                new_args.push_back(args[i]);
            }
            PyRefGuard new_kwnames;
            if (kept_kw > 0) {
                PyObject* tup = PyTuple_New(kept_kw);
                if (!tup) return nullptr;
                new_kwnames.reset(tup);
                Py_ssize_t dst = 0;
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    PyObject* kw = PyTuple_GET_ITEM(kwnames, i);
                    const char* name = PyUnicode_AsUTF8(kw);
                    if (!name) return nullptr;
                    if (std::strcmp(name, "flags") == 0
                            || std::strcmp(name, "include_dirs") == 0
                            || std::strcmp(name, "defines") == 0) {
                        continue;
                    }
                    Py_INCREF(kw);
                    PyTuple_SET_ITEM(tup, dst++, kw);
                    new_args.push_back(args[nargs_pos + i]);
                }
            }
            PyObject* ret = nullptr;
            {
                ScopedCompileFlags flags_scope(compile_flags);
                ret = PyObject_Vectorcall(
                    orig_code,
                    new_args.empty() ? nullptr : &new_args[0],
                    static_cast<size_t>(nargs_pos),
                    new_kwnames.obj);
            }
            if (ret && !compile_flags.empty()) {
                attach_compile_flags_to_py_result(ret, compile_flags);
            }
            return ret;
        }
    }
    return PyObject_Vectorcall(orig_code, args, nargsf, kwnames);
}

static PyObject* fast_code_vectorcall(
    PyObject* self_obj, PyObject* const* args, size_t nargsf, PyObject* kwnames
) {
    auto* self = reinterpret_cast<FastCodeWrapperObject*>(self_obj);
    Py_ssize_t nargs_pos = PyVectorcall_NARGS(nargsf);

    // Fast path handles (shape(s), dtype(s), [inputs], ...) with CUDA-only source
    // and no grad_src. All other overloads (explicit outputs, CPU, grad_src, errors,
    // or compile option kwargs) delegate through fallback_orig_code with zero extra
    // cost on the hot CUDA path.
    auto fallback = [&]() -> PyObject* {
        return fallback_orig_code(self->orig_code, args, nargsf, kwnames);
    };

    if (nargs_pos < 2 || nargs_pos > 3) return fallback();

    PyObject* shape_obj = args[0];
    PyObject* dtype_obj = args[1];
    PyObject* inputs_obj = (nargs_pos == 3) ? args[2] : nullptr;
    PyObject* cuda_src_obj = nullptr;
    PyObject* cuda_hdr_obj = nullptr;
    PyObject* data_obj = nullptr;
    PyObject* backend_obj = nullptr;

    if (!kwnames) return fallback();
    Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
    for (Py_ssize_t i = 0; i < nkw; ++i) {
        PyObject* kw = PyTuple_GET_ITEM(kwnames, i);
        PyObject* val = args[nargs_pos + i];
        const char* name = PyUnicode_AsUTF8(kw);
        if (!name) return fallback();
        if (std::strcmp(name, "cuda_src") == 0) cuda_src_obj = val;
        else if (std::strcmp(name, "cuda_header") == 0) cuda_hdr_obj = val;
        else if (std::strcmp(name, "data") == 0) data_obj = val;
        else if (std::strcmp(name, "backend") == 0) backend_obj = val;
        else if (std::strcmp(name, "inputs") == 0) {
            if (inputs_obj) return fallback();
            inputs_obj = val;
        } else if (std::strcmp(name, "cpu_src") == 0 || std::strcmp(name, "cpu_header") == 0) {
            if (!is_empty_str_or_none(val)) return fallback();
        } else if (std::strcmp(name, "cpu_grad_src") == 0 || std::strcmp(name, "cuda_grad_src") == 0) {
            if (!is_empty_seq_or_none(val)) return fallback();
        } else {
            return fallback();
        }
    }

    if (!cuda_src_obj || !PyUnicode_Check(cuda_src_obj) || PyUnicode_GET_LENGTH(cuda_src_obj) == 0)
        return fallback();
    if (cuda_hdr_obj && cuda_hdr_obj != Py_None && !PyUnicode_Check(cuda_hdr_obj))
        return fallback();

    string backend_str;
    if (backend_obj && backend_obj != Py_None) {
        if (!PyUnicode_Check(backend_obj)) return fallback();
        Py_ssize_t blen = 0;
        const char* bp = PyUnicode_AsUTF8AndSize(backend_obj, &blen);
        if (!bp) { PyErr_Clear(); return fallback(); }
        backend_str.assign(bp, static_cast<size_t>(blen));
        // Prepared CodeOp carries the explicit backend through unchanged.
        // ROCm and ACL providers use explicit backend tags to reject cross-backend
        // execution; that must not force them through the string-copying legacy overload.
        if (!backend_str.empty() && backend_str != "cuda"
                && backend_str != "rocm" && backend_str != "acl")
            return fallback();
    }

    // Must not match the explicit-output (inputs, outputs) overload.
    const bool single_form = is_single_shape_and_dtype(shape_obj, dtype_obj);
    vector<NanoVector> multi_shapes;
    vector<NanoString> multi_dtypes;
    if (!single_form) {
        if (!parse_multi_shapes_dtypes(shape_obj, dtype_obj, multi_shapes, multi_dtypes))
            return fallback();
    }

    vector<Var*> inputs;
    SmallVector<PyObject*, 16> raw_input_objs;
    PyInputKeepAlive inputs_keep_alive;
    if (!parse_inputs_seq(inputs_obj, inputs, raw_input_objs, inputs_keep_alive)) {
        PyErr_Clear();
        return fallback();
    }

    DataMap data;
    if (!parse_data_dict(data_obj, data)) {
        PyErr_Clear();
        return fallback();
    }
    if (data.count("multi_grad") || data.count("_order_prepared_storage_writes"))
        return fallback();

    const string* tok = lookup_or_intern_py_cuda_source(cuda_src_obj, cuda_hdr_obj);
    if (!tok) return fallback();

    try {
        PyTensorFrontendScope frontend_scope(
            nullptr,
            raw_input_objs.empty() ? nullptr : &raw_input_objs[0],
            static_cast<int64>(raw_input_objs.size()),
            true);

        if (single_form) {
            NanoVector shape = from_py_object<NanoVector>(shape_obj);
            NanoString dtype = from_py_object<NanoString>(dtype_obj);
            VarPtr out = make_code_prepared_single(
                move(shape), dtype, move(inputs),
                nullptr, tok, CodeScalars{}, move(data), move(backend_str),
                nullptr, {}, "", {}, "", nullptr, nullptr);
            return to_py_object<VarHolder*>(new VarHolder(move(out)));
        }
        vector<VarPtr> outs = make_code_prepared_multi(
            move(multi_shapes), move(multi_dtypes), move(inputs),
            nullptr, tok, CodeScalars{}, move(data), move(backend_str),
            nullptr, {}, "", {}, "", nullptr, nullptr);
        return to_py_object<vector_to_tuple<VarHolder*>>(make_vh_vector(move(outs)));
    } catch (const std::exception& e) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(e), e.what());
        return nullptr;
    }
}
#else
static PyObject* fast_code_tp_call(PyObject* self_obj, PyObject* args, PyObject* kwargs) {
    auto* self = reinterpret_cast<FastCodeWrapperObject*>(self_obj);
    return PyObject_Call(self->orig_code, args, kwargs);
}
#endif

static PyTypeObject FastCodeWrapperType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "jittor_core.FastCodeEntry",
    sizeof(FastCodeWrapperObject),
    0,
    fast_code_dealloc,
#if PY_VERSION_HEX >= 0x03090000
    offsetof(FastCodeWrapperObject, vectorcall),
#else
    0,
#endif
    nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, nullptr,
#if PY_VERSION_HEX >= 0x03090000
    PyVectorcall_Call,
#else
    fast_code_tp_call,
#endif
    nullptr,
    fast_code_getattro,
    nullptr, nullptr,
#if PY_VERSION_HEX >= 0x03090000
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL,
#else
    Py_TPFLAGS_DEFAULT,
#endif
    "Zero-copy source-cached jt.code entry point",
};

static bool ensure_types_ready() {
    static bool ready = false;
    if (!ready) {
        if (PyType_Ready(&CompiledCodeType) < 0) return false;
        if (PyType_Ready(&FastCodeWrapperType) < 0) return false;
        ready = true;
    }
    return true;
}

} // namespace

PyObject* make_compiled_code(
    const string& cpu_src,
    const string& cpu_header,
    vector<string>&& cpu_grad_src,
    const string& cuda_src,
    const string& cuda_header,
    vector<string>&& cuda_grad_src,
    vector<string>&& scalar_names,
    const string& backend,
    bool multi_grad,
    PyObject* default_data,
    const string& compile_flags
) {
    USER_CHECK(!cpu_src.empty() || !cuda_src.empty())
        << "compile_code requires at least one of cpu_src or cuda_src";
    USER_CHECK(backend.empty() || backend == "cuda" || backend == "acl"
               || backend == "rocm" || backend == "corex")
        << "compile_code backend must be empty, cuda, acl, rocm, or corex";
    if (!compile_flags.empty()) {
        USER_CHECK(compile_flags.find('\n') == string::npos
                   && compile_flags.find('\r') == string::npos)
            << "compile_code compile_flags must not contain newlines";
        USER_CHECK(compile_flags.compare(0, 6, "FLAGS:") == 0)
            << "compile_code compile_flags must start with 'FLAGS:'";
    }
    for (const auto& sname : scalar_names) {
        USER_CHECK(is_valid_c_ident(sname))
            << "compile_code invalid scalar_name: '" << sname << "'";
    }
    if (!ensure_types_ready()) return nullptr;

    auto impl = std::make_unique<CompiledCodeImpl>();
    impl->scalar_names = scalar_names;
    impl->backend = backend;
    impl->compile_flags = compile_flags;
    impl->multi_grad = multi_grad;
    DataMap parsed_default;
    if (default_data && default_data != Py_None) {
        if (!parse_data_dict(default_data, parsed_default)) {
            PyErr_SetString(PyExc_TypeError, "compile_code default_data must be a dict[str, float]");
            return nullptr;
        }
    }
    if (multi_grad && !parsed_default.count("multi_grad")) {
        parsed_default["multi_grad"] = 1.0;
    }
    if (!parsed_default.empty()) {
        impl->default_has_order_writes = parsed_default.count("_order_prepared_storage_writes") != 0;
        impl->default_data_ptr = std::make_shared<DataMap>(move(parsed_default));
    }

    if (!cpu_src.empty()) {
        string eff_cpu = inject_scalar_bindings(cpu_src, impl->scalar_names);
        impl->cpu_token = &code_source_token(cpu_header, eff_cpu);
    }
    if (!cuda_src.empty()) {
        string eff_cuda = inject_scalar_bindings(cuda_src, impl->scalar_names);
        impl->cuda_token = &code_source_token(cuda_header, eff_cuda);
    }
    if (!cpu_grad_src.empty() || !cuda_grad_src.empty()) {
        auto gcache = std::make_shared<CodeGradCache>();
        gcache->cpu_header = cpu_header;
        gcache->cuda_header = cuda_header;
        gcache->cpu_grad_src.reserve(cpu_grad_src.size());
        for (const auto& g : cpu_grad_src) {
            gcache->cpu_grad_src.push_back(inject_scalar_bindings(g, impl->scalar_names));
        }
        gcache->cuda_grad_src.reserve(cuda_grad_src.size());
        for (const auto& g : cuda_grad_src) {
            gcache->cuda_grad_src.push_back(inject_scalar_bindings(g, impl->scalar_names));
        }
        gcache->forward_default_data = impl->default_data_ptr;
        if (impl->default_data_ptr) {
            auto sg = std::make_shared<DataMap>(*impl->default_data_ptr);
            (*sg)["code_backward"] = 1;
            gcache->single_grad_data = move(sg);

            auto mg = std::make_shared<DataMap>(*impl->default_data_ptr);
            mg->erase("multi_grad");
            mg->erase("multi_grad_output");
            mg->erase("multi_grad_input_count");
            mg->erase("multi_grad_read_inputs_mask");
            mg->erase("multi_grad_read_outputs_mask");
            mg->erase("multi_grad_inplace_out0_from_pout");
            mg->erase("multi_grad_aux_output");
            mg->erase("multi_grad_aux_only_passthrough_mask");
            mg->erase("multi_grad_share_out0_to_in1");
            mg->erase("multi_grad_normalize_douts");
            (*mg)["code_backward"] = 1;
            gcache->multi_grad_data = move(mg);
        } else {
            auto bg = std::make_shared<DataMap>();
            (*bg)["code_backward"] = 1;
            gcache->single_grad_data = bg;
            gcache->multi_grad_data = bg;
        }
        impl->grad_cache = move(gcache);
    }

    auto* obj = PyObject_New(CompiledCodeObject, &CompiledCodeType);
    if (!obj) return nullptr;
    obj->impl = impl.release();
#if PY_VERSION_HEX >= 0x03090000
    obj->vectorcall = compiled_code_vectorcall;
#endif
    return reinterpret_cast<PyObject*>(obj);
}

PyObject* wrap_fast_code(PyObject* orig_code) {
    USER_CHECK(orig_code != nullptr) << "wrap_fast_code requires a callable";
#if PY_VERSION_HEX < 0x03090000
    Py_INCREF(orig_code);
    return orig_code;
#else
    if (!ensure_types_ready()) return nullptr;
    auto* obj = PyObject_New(FastCodeWrapperObject, &FastCodeWrapperType);
    if (!obj) return nullptr;
    Py_INCREF(orig_code);
    obj->orig_code = orig_code;
    obj->vectorcall = fast_code_vectorcall;
    return reinterpret_cast<PyObject*>(obj);
#endif
}

vector<int64> code_source_cache_stats() {
    return {
        g_py_src_cache_hits.load(std::memory_order_relaxed),
        g_py_src_cache_misses.load(std::memory_order_relaxed),
    };
}

int64 code_host_body_offset(const string& src) {
    size_t byte_off = find_code_host_body_offset(src);
    size_t char_off = 0;
    for (size_t i = 0; i < byte_off && i < src.size(); ++i) {
        if ((static_cast<unsigned char>(src[i]) & 0xC0u) != 0x80u) {
            ++char_off;
        }
    }
    return static_cast<int64>(char_off);
}

string dump_code_source(VarHolder* vh) {
    USER_CHECK(vh && vh->var) << "dump_code_source requires a valid jittor.Var";
    Var* var = vh->var;
    if (var->is_finished()) {
        USER_CHECK(false)
            << "dump_code_source requires an unexecuted jt.code output Var "
               "(run under lazy_execution=1 or inspect before sync())";
    }
    Op* op = var->input();
    USER_CHECK(op && op->is_op(op_ids::code()))
        << "dump_code_source requires an unexecuted jt.code output Var"
        << (op ? string(", got producer op '") + op->name() + "'" : string(""));
    auto* code_op = static_cast<CodeOp*>(op);
    USER_CHECK(!code_op->native_cuda_code.launch)
        << "dump_code_source is not supported for native precompiled CUDA CodeOps";
    BackendId target = op->requested_backend();
    if (target == BackendId::Cpu && !op->flag(OpFlags::_cpu) && op->flag(OpFlags::_cuda)) {
        if (code_op->backend == "rocm") target = BackendId::Rocm;
        else if (code_op->backend == "acl") target = BackendId::Acl;
        else if (code_op->backend == "corex") target = BackendId::Corex;
        else target = accelerator_backend_id();
    }
    ExecutionBackendScope backend_scope(target);
    USER_CHECK(op->execution_backend() != BackendId::Cpu || op->flag(OpFlags::_cpu))
        << "dump_code_source: CodeOp has no CPU source for CPU-placed output";
    OpCompiler oc(op);
    for (auto op_type : get_op_types())
        op_type->post_pass(&oc);
    return oc.src;
}

} // namespace jittor
