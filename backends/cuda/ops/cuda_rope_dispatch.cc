// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/fast/py_cuda_arith_decl.h"

#if defined(IS_CUDA) && !defined(IS_COREX) && PY_VERSION_HEX >= 0x03090000

namespace jittor {
namespace cuda_arith {

using namespace compat_fast_detail;

namespace {

PyObject* eager_rope_rms_tag_impl = nullptr;
PyObject* eager_rope_allowed_pair = nullptr;
PyObject* eager_rms_norm_src_dict = nullptr;
PyObject* eager_parallel_planner_cv = nullptr;
bool eager_rope_companion_probed = false;
uint64_t eager_rope_epoch = 0;
uint8_t eager_rope_mode = 0; // 0 = blocked, 1 = sole, 2 = pair (provider + rms_or_tag)

inline void replace_py_ref(PyObject*& slot, PyObject* value) {
    Py_INCREF(value);
    Py_XDECREF(slot);
    slot = value;
}

inline PyObject* dict_offer(PyObject* tensor, PyObject* key) {
    PyObject** dict = _PyObject_GetDictPtr(tensor);
    return dict && *dict ? PyDict_GetItem(*dict, key) : nullptr;
}

void probe_rope_companion() {
    if (eager_rope_companion_probed) return;
    eager_rope_companion_probed = true;
    PyObject* mods = PyImport_GetModuleDict();
    if (!mods) return;
    PyObject* rms_mod = PyDict_GetItemString(mods, "jittor.backends.cuda.kernels.nn.rms_norm_cuda");
    if (rms_mod) {
        PyObject* md = PyModule_GetDict(rms_mod);
        if (md) {
            if (PyObject* fn = PyDict_GetItemString(md, "_neox_rope_rms_or_tag_cuda")) {
                PyObject* unwrapped = PyObject_GetAttrString(fn, "__wrapped__");
                if (unwrapped) {
                    replace_py_ref(eager_rope_rms_tag_impl, unwrapped);
                    Py_DECREF(unwrapped);
                } else {
                    PyErr_Clear();
                    replace_py_ref(eager_rope_rms_tag_impl, fn);
                }
            }
            PyObject* src_dict = PyDict_GetItemString(md, "_RMS_NORM_SRC");
            if (src_dict && PyDict_CheckExact(src_dict))
                replace_py_ref(eager_rms_norm_src_dict, src_dict);
        }
    }
    PyObject* pl_mod = PyDict_GetItemString(mods, "jittor.nn.functional._parallel_linear");
    if (pl_mod) {
        PyObject* pd = PyModule_GetDict(pl_mod);
        PyObject* cv = pd ? PyDict_GetItemString(pd, "_PLANNER") : nullptr;
        if (cv) replace_py_ref(eager_parallel_planner_cv, cv);
    }
}

bool rope_rms_or_tag_declines(const Var* xv) {
    const NanoString dt = xv->dtype();
    if (dt != ns_bfloat16 && dt != ns_float16) return true;
    const int nd = static_cast<int>(xv->shape.size());
    if (dt == ns_bfloat16 && nd == 4 && xv->shape[3] == 64) return false;
    if (!xv->is_finished()) {
        if (!eager_rms_norm_src_dict || PyDict_GET_SIZE(eager_rms_norm_src_dict) != 0)
            return false;
    }
    const int64 hidden = (nd >= 2) ? xv->shape[nd - 1] : 0;
    if (hidden >= 16 && hidden <= 512 && (hidden % 16) == 0) {
        if (!eager_parallel_planner_cv) {
            PyObject* mods = PyImport_GetModuleDict();
            PyObject* pl_mod = mods
                ? PyDict_GetItemString(mods, "jittor.nn.functional._parallel_linear") : nullptr;
            if (pl_mod) {
                PyObject* pd = PyModule_GetDict(pl_mod);
                PyObject* cv = pd ? PyDict_GetItemString(pd, "_PLANNER") : nullptr;
                if (cv) replace_py_ref(eager_parallel_planner_cv, cv);
            }
        }
        if (eager_parallel_planner_cv) {
            PyObject* val = nullptr;
            if (PyContextVar_Get(eager_parallel_planner_cv, Py_None, &val) < 0) {
                PyErr_Clear();
                return false;
            }
            const bool active = (val != nullptr && val != Py_None);
            Py_XDECREF(val);
            if (active) return false;
        }
    }
    return true;
}

} // namespace

int check_rope_provider_ready(PyObject* product, PyObject* sin_term_obj,
                              PyObject* source, PyObject* sine, PyObject* tag,
                              const Var* like, PyObject* rope_provider,
                              PyObject* rope_supports, PyObject* rope_sin_key) {
    const uint64_t cur_epoch = kernel_registry_epoch();
    if (eager_rope_epoch != cur_epoch) {
        auto* prod_h = GET_RAW_PTR(VarHolder, product);
        auto* st_h = GET_RAW_PTR(VarHolder, sin_term_obj);
        auto* src_h = GET_RAW_PTR(VarHolder, source);
        auto* sin_h = GET_RAW_PTR(VarHolder, sine);
        VarPtr prod_pin(prod_h->var);
        VarPtr st_pin(st_h->var);
        VarPtr src_pin(src_h->var);
        VarPtr sin_pin(sin_h->var);
        VarPtr like_pin(const_cast<Var*>(like));
        const uint64 prod_ver = prod_h->autograd_version();
        const uint64 st_ver = st_h->autograd_version();
        const uint64 src_ver = src_h->autograd_version();
        const uint64 sin_ver = sin_h->autograd_version();
        eager_rope_epoch = cur_epoch;
        eager_rope_mode = 0;
        bool ran_probe = false;
        if (kernel_is_sole_cuda_provider("nn.neox_rope.inference", rope_provider, rope_supports)) {
            eager_rope_mode = 1;
        } else {
            ran_probe = true;
            eager_rope_companion_probed = false;
            probe_rope_companion();
            if (eager_rope_rms_tag_impl) {
                PyObjHolder pair(PyTuple_Pack(2, rope_provider, eager_rope_rms_tag_impl));
                if (pair.obj && kernel_cuda_candidates_subset(
                        "nn.neox_rope.inference", rope_provider, pair.obj)) {
                    replace_py_ref(eager_rope_allowed_pair, pair.obj);
                    eager_rope_mode = 2;
                }
            }
        }
        if (PyErr_Occurred()) return -1;
        if (ran_probe) {
            if (prod_h->var != prod_pin.ptr || prod_h->autograd_version() != prod_ver
                    || st_h->var != st_pin.ptr || st_h->autograd_version() != st_ver
                    || src_h->var != src_pin.ptr || src_h->autograd_version() != src_ver
                    || sin_h->var != sin_pin.ptr || sin_h->autograd_version() != sin_ver
                    || dict_offer(sin_term_obj, rope_sin_key) != tag)
                return 0;
        }
    }
    if (eager_rope_mode == 0) return 0;
    Var* src_v = GET_RAW_PTR(VarHolder, source)->var;
    if (!src_v) return 0;
    if (eager_rope_mode == 2 && !rope_rms_or_tag_declines(src_v)) return 0;
    return 1;
}

} // namespace cuda_arith
} // namespace jittor

#endif // defined(IS_CUDA) && !defined(IS_COREX) && PY_VERSION_HEX >= 0x03090000
