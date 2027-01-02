// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// CUDA standard cuBLAS Linear module fast-dispatch and unified
// CudaModuleCallHooks registration anchor.

#if defined(IS_CUDA) && !defined(IS_COREX)

#include "ops/cuda_module_dispatch_common.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "runtime/graph_capture.h"
#include <stdexcept>
#include <utility>

namespace jittor {

DECLARE_RUNTIME_FLAG(bool, no_grad);
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);

namespace cuda_module_dispatch {
namespace {

PyObject* linear_training_state = nullptr;
PyObject* matmul_kernel = nullptr;
PyObject* getattribute_key = nullptr;
PyObject* linear_input_keys[8] = {};

#if PY_VERSION_HEX < 0x030C0000
// These epochs describe code owners, never operands, graph nodes or results.
// CPython 3.12+ keeps the per-call owner checks below until its dictionary
// watcher API is used here; do not depend on its deprecated dict layout.
struct LinearOwnerEpochs {
    vector<std::pair<PyDictObject*, uint64_t>> dictionaries;
    vector<std::pair<PyTypeObject*, unsigned int>> types;
    bool valid = false;

    void clear() {
        valid = false;
        dictionaries.clear();
        types.clear();
    }

    bool unchanged() const {
        if (!valid) return false;
        for (const auto& item : dictionaries)
            if (item.first->ma_version_tag != item.second) return false;
        for (const auto& item : types)
            if (!PyType_HasFeature(item.first, Py_TPFLAGS_VALID_VERSION_TAG)
                    || item.first->tp_version_tag != item.second) return false;
        return true;
    }

    static bool inert_key(PyObject* key) {
        if (PyUnicode_CheckExact(key)) return true;
        if (!PyTuple_CheckExact(key)) return false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(key); ++i)
            if (!PyUnicode_CheckExact(PyTuple_GET_ITEM(key, i))) return false;
        return true;
    }

    static bool inert_dictionary(PyDictObject* scope) {
        // An exact-string lookup can still compare against a colliding key
        // already stored in the dictionary. Its equality may execute Python.
        Py_ssize_t position = 0;
        PyObject* key;
        while (PyDict_Next((PyObject*)scope, &position, &key, nullptr))
            if (!inert_key(key)) return false;
        return true;
    }

    void remember(PyObject* checks, PyObject* type_checks) {
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
            PyObject* item = PyTuple_GET_ITEM(checks, i);
            // User-defined hashes can run Python and mutate an earlier owner
            // while the full check runs. Such bindings keep those full checks.
            if (!inert_key(PyTuple_GET_ITEM(item, 1))) return;
            auto* scope = (PyDictObject*)PyTuple_GET_ITEM(item, 0);
            if (!scope->ma_version_tag) return;
            if (std::none_of(dictionaries.begin(), dictionaries.end(),
                    [&](const auto& entry) { return entry.first == scope; })) {
                if (!inert_dictionary(scope)) return;
                dictionaries.emplace_back(scope, scope->ma_version_tag);
            }
        }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(type_checks); ++i) {
            PyObject* item = PyTuple_GET_ITEM(type_checks, i);
            if (!PyUnicode_CheckExact(PyTuple_GET_ITEM(item, 1))) return;
            auto* type = (PyTypeObject*)PyTuple_GET_ITEM(item, 0);
            if (!PyType_HasFeature(type, Py_TPFLAGS_VALID_VERSION_TAG)
                    || !type->tp_version_tag) return;
            if (std::none_of(types.begin(), types.end(),
                    [&](const auto& entry) { return entry.first == type; }))
                types.emplace_back(type, type->tp_version_tag);
        }
        valid = true;
    }
} linear_owner_epochs;
#endif

struct CublasSelectCache {
    uint64_t epoch = 0;
    PyObject* impl = nullptr;
    uint32_t valid_mask = 0;
    uint32_t ok_mask = 0;

    static int slot(NanoString dt) {
        if (dt == ns_float32) return 0;
        if (dt == ns_float16) return 1;
        if (dt == ns_bfloat16) return 2;
        if (dt == ns_float64) return 3;
        return -1;
    }

    bool check(PyObject* expected, NanoString dt) {
        int s = slot(dt);
        if (s < 0) return kernel_selects_cublas("matmul", expected, dt);
        uint64_t cur = kernel_registry_epoch();
        if (epoch != cur || impl != expected) {
            epoch = cur;
            impl = expected;
            valid_mask = 0;
            ok_mask = 0;
        }
        uint32_t bit = 1u << s;
        if (!(valid_mask & bit)) {
            bool ok = kernel_selects_cublas("matmul", expected, dt);
            valid_mask |= bit;
            if (ok) ok_mask |= bit;
        }
        return (ok_mask & bit) != 0;
    }
} cublas_select_cache;

auto make_cublas_matmul = op_constructor<VarPtr, Var*, Var*, bool, bool, bool>("cublas_matmul");
auto make_linear_bias_add = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");

PyObject* linear_without_bias(PyObject* module, PyObject* weight, PyObject* x) {
    if (!matmul_kernel) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    bool frozen = false;
    Var* a = xh->var;
    Var* w = wh->var;
    int rank = a->shape.size();
    if (w->shape.size() != 2 || rank < 2 || a->shape[rank - 1] != w->shape[1]) return nullptr;
    if (a->dtype() != w->dtype() || !a->dtype().is_float()) return nullptr;
    if (var_on_cuda_or_ambient(a) && var_on_cuda_or_ambient(w) && !amp_reg) {
        int64 cin = w->shape[1], cout = w->shape[0];
        int64 rows = cin ? a->num / cin : 0;
        if (!runtime_flag_no_grad() && !w->is_stop_grad()) {
            const double min_product = (a->dtype() == ns_float32)
                ? double(int64(1) << 32)
                : (a->dtype() == ns_bfloat16
                    ? double(int64(1) << 33)
                    : double(int64(1) << 28));
            if (rows >= 1024 && double(rows) * cout * cin >= min_product) {
                if (wh->get_requires_grad() || keep_graph || graph_capture_active()
                        || state_capture_active() || wh->view || xh->view)
                    return nullptr;
                frozen = true;
            }
            if (keep_graph == 2 && rows >= 64
                    && (rows * cout * cin >= (int64(1) << 26)
                        || ((a->dtype() == ns_bfloat16 || a->dtype() == ns_float16)
                            && std::min(cin, cout) >= 8
                            && rows * cout * cin >= (int64(1) << 23))))
                return nullptr;
        } else if (runtime_flag_no_grad() && keep_graph == 2
                && (a->dtype() == ns_float16 || a->dtype() == ns_bfloat16)
                && ((rows >= 16 && std::min(cin, cout) >= 128
                     && rows * cout * cin >= (int64(1) << 25))
                    || (rows == 1 && cout >= 16384 && cin >= 512 && cin <= 4096
                        && (cin % 8) == 0))) {
            return nullptr;
        }
    }
    if (rank > 2 && !a->is_contiguous()) return nullptr;
    if (!var_on_cuda_or_ambient(a) || !var_on_cuda_or_ambient(w)
            || a->placement != w->placement || a->device_id != w->device_id
            || (a->dtype() == ns_float32 && (amp_reg & (amp_prefer16 | amp_prefer_bfloat16))))
        return nullptr;
    const auto input_id = a->id, weight_id = w->id;
    const auto epoch = kernel_registry_epoch();
    if (!cublas_select_cache.check(matmul_kernel, a->dtype())
            || !standard_linear_bindings(module, x, weight, nullptr)
            || epoch != kernel_registry_epoch())
        return nullptr;
    if (!linear_operands_current(module, weight, Py_None)) return nullptr;
    a = xh->var;
    w = wh->var;
    if (a->id != input_id || w->id != weight_id || torch_dispatch_mode_active) return nullptr;
    if (frozen && (runtime_flag_no_grad() || amp_reg || keep_graph || graph_capture_active()
            || state_capture_active() || wh->get_requires_grad() || wh->view || xh->view
            || !var_on_cuda_or_ambient(a) || !var_on_cuda_or_ambient(w)
            || a->storage_offset_bytes || w->storage_offset_bytes
            || !a->is_contiguous() || !w->is_contiguous()
            || a->placement != w->placement || a->device_id != w->device_id
            || a->dtype() != w->dtype() || (int)a->shape.size() != rank || w->shape.size() != 2
            || a->shape[rank - 1] != w->shape[1])) return nullptr;
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    if (runtime_flag_no_grad() && a->placement.explicit_backend) {
        if (auto output = cuda_inference_row_linear(a, w))
            return to_py_object<VarHolder*>(new VarHolder(move(output)));
    }
    return to_py_object<VarHolder*>(new VarHolder(make_cublas_matmul(a, w, false, true, false)));
}

PyObject* linear_with_bias_training(PyObject* module, PyObject* x, PyObject* weight, PyObject* bias) {
    if (amp_reg || keep_graph || graph_capture_active() || !runtime_flag_use_cuda()
            || accelerator_backend_id() != BackendId::Cuda)
        return nullptr;
    if (!standard_linear_bindings(module, x, weight, bias)) return nullptr;
    if (!has_op("cublas_matmul")) return nullptr;
    auto* xh = GET_RAW_PTR(VarHolder, x);
    auto* wh = GET_RAW_PTR(VarHolder, weight);
    auto* bh = GET_RAW_PTR(VarHolder, bias);
    auto eligible = [&]() {
        if (!linear_operands_current(module, weight, bias) || torch_dispatch_mode_active
                || runtime_flag_no_grad() || amp_reg || keep_graph || graph_capture_active()
                || !runtime_flag_use_cuda() || accelerator_backend_id() != BackendId::Cuda
                || wh->view || bh->view) return false;
        NanoString dt = xh->var->dtype();
        if (dt != ns_float32 && dt != ns_float16 && dt != ns_bfloat16) return false;
        for (auto* holder : {xh, wh, bh}) {
            Var* value = holder->var;
            if (value->storage_offset_bytes || !value->is_contiguous()
                    || value->dtype() != dt
                    || (value->placement.explicit_backend
                        && value->placement.device.backend != BackendId::Cuda))
                return false;
        }
        Var* a = xh->var; Var* w = wh->var; Var* b = bh->var;
        int rank = a->shape.size();
        if (rank < 2 || w->shape.size() != 2 || b->shape.size() != 1
                || a->num <= 0 || w->shape[0] <= 0 || w->shape[1] <= 0
                || a->shape[rank - 1] != w->shape[1] || b->shape[0] != w->shape[0]
                || a->placement != w->placement || a->placement != b->placement
                || a->device_id != w->device_id || a->device_id != b->device_id
                || !wh->get_requires_grad())
            return false;
        int64 rows = a->num / w->shape[1];
        const double min_product = (dt == ns_float32)
            ? double(int64(1) << 32)
            : double(int64(1) << 28);
        return rows < 1024
            || double(rows) * w->shape[0] * w->shape[1] < min_product;
    };
    if (!eligible()) return nullptr;
    for (auto* holder : {xh, wh, bh}) holder->observe_alias_history();
    if (!eligible()) return nullptr;
    PyTensorFrontendScope scope(x, nullptr, 0, false);
    NanoString dt = xh->var->dtype();
    const int64 rows = xh->var->num / wh->var->shape[1];
    if (dt == ns_bfloat16) {
        static auto make_cast_lt = op_constructor<VarPtr, Var*, NanoString>("unary");
        auto product32 = make_cublas_matmul(xh->var, wh->var, false, true, true);
        auto bias32 = make_cast_lt(bh->var, ns_float32);
        auto sum32 = make_linear_bias_add(product32.ptr, bias32.ptr, ns_add);
        return to_py_object<VarHolder*>(new VarHolder(make_cast_lt(sum32.ptr, ns_bfloat16)));
    }
    if (use_cublas_training_bias(dt, rows, wh->var->shape[1], wh->var->shape[0])) {
        static auto make_biased = op_constructor<VarPtr, Var*, Var*, bool, bool, bool, Var*>(
            "cublas_matmul");
        return to_py_object<VarHolder*>(new VarHolder(
            make_biased(xh->var, wh->var, false, true, false, bh->var)));
    }
    auto product = make_cublas_matmul(xh->var, wh->var, false, true, false);
    return to_py_object<VarHolder*>(new VarHolder(
        make_linear_bias_add(product, bh->var, ns_add)));
}

PyObject* linear_module_product_impl(PyObject* module, PyObject* x) {
    PyObject** slot = _PyObject_GetDictPtr(module);
    if (!slot || !*slot || !is_var(x)) return nullptr;
    Py_INCREF(x);
    PyObjHolder input(x);
    Py_INCREF(*slot);
    PyObjHolder dict(*slot);
    PyObject* w = PyDict_GetItemWithError(dict.obj, name_weight());
    if (!w || !is_var(w)) return nullptr;
    Py_INCREF(w);
    PyObjHolder weight(w);
    PyObject* b = PyDict_GetItemWithError(dict.obj, name_bias());
    if (!b || (b != Py_None && !is_var(b))) return nullptr;
    Py_INCREF(b);
    PyObjHolder bias(b);
    if (b == Py_None) return linear_without_bias(module, w, x);
    if (!runtime_flag_no_grad()) return linear_with_bias_training(module, x, w, b);
    if (!lt_linear_ready() || amp_reg
            || accelerator_backend_id() != BackendId::Cuda || !runtime_flag_use_cuda())
        return nullptr;
    return biased_linear_inference(module, x, w, b);
}

void on_bind_impl(PyObject* dispatch_parts) {
#if PY_VERSION_HEX < 0x030C0000
    linear_owner_epochs.clear();
#endif
    bind_part(dispatch_parts, linear_training_state, "linear_training_state");
    if (linear_training_state) {
        if (!PyTuple_CheckExact(linear_training_state)
                || PyTuple_GET_SIZE(linear_training_state) != 5)
            throw std::invalid_argument("invalid Linear training dispatch state");
        for (int group : {0, 1, 2})
            if (!PyTuple_CheckExact(PyTuple_GET_ITEM(linear_training_state, group)))
                throw std::invalid_argument("invalid Linear training dispatch entries");
        for (int group : {0, 1}) {
            PyObject* entries = PyTuple_GET_ITEM(linear_training_state, group);
            for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(entries); ++i) {
                PyObject* item = PyTuple_GET_ITEM(entries, i);
                if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 3
                        || (group == 0 && !PyDict_CheckExact(PyTuple_GET_ITEM(item, 0)))
                        || (group == 1 && (!PyType_Check(PyTuple_GET_ITEM(item, 0))
                            || !PyUnicode_Check(PyTuple_GET_ITEM(item, 1)))))
                    throw std::invalid_argument("invalid Linear training owner binding");
            }
        }
    }
    bind_part(dispatch_parts, matmul_kernel, "matmul_kernel");
    cublas_select_cache.epoch = 0;

    bind_lt_linear_dispatch(dispatch_parts);
    bind_conv_dispatch(dispatch_parts);
    bind_rms_norm_dispatch(dispatch_parts);
    bind_norm_dispatch(dispatch_parts);
    bind_mlp_act_dispatch(dispatch_parts);
}

struct CudaModuleCallHooksRegistrar {
    CudaModuleCallHooksRegistrar() {
        CudaModuleCallHooks hooks = {};
        hooks.on_bind = on_bind_impl;
        hooks.configure_conv_fast = configure_conv_fast;
        hooks.configure_conv_transpose2d_fast = configure_conv_transpose2d_fast;
        hooks.linear_module_product = linear_module_product_impl;
        hooks.build_lt_linear_inference_shared = build_lt_linear_inference_shared;
        hooks.try_build_lt_linear_epilogue_consumer = try_build_lt_linear_epilogue_consumer;
        hooks.lt_linear_act_build = lt_linear_act_build;
        hooks.conv2d_inference = conv2d_inference;
        hooks.conv2d_training = conv2d_training;
        hooks.conv1d_dispatch = conv1d_dispatch;
        hooks.conv_transpose2d_inference = conv_transpose2d_inference;
        hooks.maybe_fuse_post_norm_residual = maybe_fuse_post_norm_residual;
        hooks.rms_norm_inference = rms_norm_inference;
        hooks.layer_norm_inference = layer_norm_inference;
        hooks.group_norm_inference = group_norm_inference;
        hooks.group_norm_nhwc_build = group_norm_nhwc_build;
        hooks.build_gelu_activation = build_gelu_activation;
        hooks.try_fast_silu = try_fast_silu;
        hooks.try_fast_hard_act = try_fast_hard_act;
        hooks.fused_gelu_module_inference = fused_gelu_module_inference;
        hooks.grn_module_inference = grn_module_inference;
        hooks.gated_mlp_inference = gated_mlp_inference;
        hooks.maybe_record_gated_mlp_discovery = maybe_record_gated_mlp_discovery;
        register_cuda_module_call_hooks(hooks);
    }
};

CudaModuleCallHooksRegistrar g_cuda_module_call_hooks_registrar;

} // namespace

bool linear_dispatch_active(PyObject* x, PyObject* weight, PyObject* bias) {
    if (torch_dispatch_mode_active) return true;
    for (PyObject* operand : {x, weight, bias}) {
        if (!operand) continue;
        PyObject** slot = _PyObject_GetDictPtr(operand);
        if (!slot || !*slot) continue;
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(*slot, &pos, &key, &value)) {
            if (!PyUnicode_CheckExact(key)) return true;
            if (value != Py_None && PyUnicode_CompareWithASCIIString(key, "_jt_op_dispatch") == 0)
                return true;
        }
    }
    return false;
}

bool linear_operands_current(PyObject* module, PyObject* weight, PyObject* bias) {
    if (!module) return true;  // functional call owns its arguments
    PyObject** slot = _PyObject_GetDictPtr(module);
    if (!slot || !*slot) return false;
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    bool found_weight = false, found_bias = false;
    while (PyDict_Next(*slot, &pos, &key, &value)) {
        if (!PyUnicode_CheckExact(key)) return false;
        if (key == name_weight() || PyUnicode_CompareWithASCIIString(key, "weight") == 0)
            found_weight = value == weight;
        if (key == name_bias() || PyUnicode_CompareWithASCIIString(key, "bias") == 0)
            found_bias = value == bias;
        if (found_weight && found_bias) return true;
    }
    return false;
}

bool standard_linear_bindings(PyObject* module, PyObject* x, PyObject* weight, PyObject* bias) {
    if (!linear_training_state) return false;
    const auto epoch = kernel_registry_epoch();
    Py_INCREF(linear_training_state);
    PyObjHolder state(linear_training_state);
    PyObject* checks = PyTuple_GET_ITEM(state.obj, 0);
    PyObject* type_checks = PyTuple_GET_ITEM(state.obj, 1);
    PyObject* types = PyTuple_GET_ITEM(state.obj, 2);
    PyObject* missing = PyTuple_GET_ITEM(state.obj, 4);
    PyTypeObject* module_type = module ? Py_TYPE(module) : nullptr;
    if (module_type && (_PyType_Lookup(module_type, interned(getattribute_key, "__getattribute__"))
                != PyTuple_GET_ITEM(state.obj, 3)
            || _PyType_Lookup(module_type, name_weight())
            || _PyType_Lookup(module_type, name_bias())))
        return false;
    for (PyObject* operand : {x, weight, bias}) {
        if (!operand) continue;
        bool canonical = false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(types); ++i)
            canonical |= (PyObject*)Py_TYPE(operand) == PyTuple_GET_ITEM(types, i);
        if (!canonical) return false;
        PyObject** attributes = _PyObject_GetDictPtr(operand);
        if (attributes && *attributes) {
            Py_INCREF(*attributes);
            PyObjHolder attrs(*attributes);
            const char* names[] = {"_storage_is_contiguous", "dtype", "shape",
                                   "requires_grad", "placement_backend",
                                   "_jittor_fsdp2_entry", "_jt_op_dispatch", "_jt_batched_slice"};
            for (int i = 0; i < 8; ++i)
                if (PyDict_GetItem(attrs.obj, interned(linear_input_keys[i], names[i])))
                    return false;
        }
    }
    auto same_binding = [](PyObject* value, PyObject* expected) {
        if (value == expected) return true;
        if (!value || !PyTuple_CheckExact(value) || !PyTuple_CheckExact(expected)
                || PyTuple_GET_SIZE(value) != PyTuple_GET_SIZE(expected)) return false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(value); ++i)
            if (PyTuple_GET_ITEM(value, i) != PyTuple_GET_ITEM(expected, i)) return false;
        return true;
    };
    bool owners_current = false;
#if PY_VERSION_HEX < 0x030C0000
    owners_current = linear_owner_epochs.unchanged();
#endif
    if (!owners_current) {
#if PY_VERSION_HEX < 0x030C0000
        linear_owner_epochs.clear();
#endif
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
            PyObject* item = PyTuple_GET_ITEM(checks, i);
            PyObject* value = PyDict_GetItem(PyTuple_GET_ITEM(item, 0), PyTuple_GET_ITEM(item, 1));
            PyObject* expected = PyTuple_GET_ITEM(item, 2);
            if (expected == missing ? value != nullptr : !same_binding(value, expected)) return false;
        }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(type_checks); ++i) {
            PyObject* item = PyTuple_GET_ITEM(type_checks, i);
            PyObject* value = _PyType_Lookup((PyTypeObject*)PyTuple_GET_ITEM(item, 0),
                                            PyTuple_GET_ITEM(item, 1));
            PyObject* expected = PyTuple_GET_ITEM(item, 2);
            if (expected == missing ? value != nullptr : value != expected) return false;
        }
#if PY_VERSION_HEX < 0x030C0000
        if (state.obj != linear_training_state || epoch != kernel_registry_epoch()) return false;
        linear_owner_epochs.remember(checks, type_checks);
#endif
    }
    return state.obj == linear_training_state && epoch == kernel_registry_epoch()
        && !linear_dispatch_active(x, weight, bias);
}

} // namespace cuda_module_dispatch
} // namespace jittor

#endif
