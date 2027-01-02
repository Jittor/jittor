// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Shared argument parsing, CUDA target checks, and domain anchor declarations
// for per-domain dispatchers under backends/cuda/ops/*/*_dispatch.cc.
#pragma once

#include <limits>
#include "bindings/pyjt/py_converter.h"
#include "core/op.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "ops/backend_dispatch.h"
#include "ops/fast_direct_exec.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include "runtime/runtime.h"

namespace jittor {
namespace cuda_dispatch {

inline bool var_is_cuda_target(const Var* v) {
    if (!v) return false;
    if (v->placement.explicit_backend) {
        return v->placement.device.backend == BackendId::Cuda;
    }
    return runtime_use_cuda() && accelerator_backend_id() == BackendId::Cuda;
}

inline int var_cuda_device_index(const Var* v) {
    if (v->placement.explicit_backend) return v->placement.device.index;
    if (v->device_id >= 0) return v->device_id;
    return current_device();
}

inline VarHolder* check_cuda_vh(PyObject* obj, uint32_t dtype_mask = kDtypeAll,
                                bool allow_dynamic_shape = false) {
    if (!obj || !PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) return nullptr;
    VarHolder* vh = GET_RAW_PTR(VarHolder, obj);
    if (!vh || !vh->var) return nullptr;
    if (!var_is_cuda_target(vh->var)) return nullptr;
    if (!allow_dynamic_shape && vh->var->has_dynamic_shape()) return nullptr;
    if (dtype_mask != kDtypeAll && (backend_dtype_bit(vh->var->dtype()) & dtype_mask) == 0)
        return nullptr;
    return vh;
}

inline bool same_cuda_device(const Var* a, const Var* b) {
    return var_cuda_device_index(a) == var_cuda_device_index(b);
}

inline bool parse_int(PyObject* obj, int& out) {
    if (!obj) return false;
    long v = PyLong_AsLong(obj);
    if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); return false; }
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_int64(PyObject* obj, int64& out) {
    if (!obj) return false;
    long long v = PyLong_AsLongLong(obj);
    if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); return false; }
    out = static_cast<int64>(v);
    return true;
}

inline bool parse_double(PyObject* obj, double& out) {
    if (!obj) return false;
    double v = PyFloat_AsDouble(obj);
    if (v == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return false; }
    out = v;
    return true;
}

inline bool parse_bool(PyObject* obj, bool& out) {
    if (!obj) return false;
    if (!PyBool_Check(obj) && !PyLong_Check(obj)) return false;
    int v = PyObject_IsTrue(obj);
    if (v < 0) { PyErr_Clear(); return false; }
    out = (v != 0);
    return true;
}

inline bool parse_nanovec(PyObject* obj, NanoVector& out) {
    if (!obj || !is_type<NanoVector>(obj)) return false;
    out = from_py_object<NanoVector>(obj);
    return true;
}

inline PyObject* wrap_one(VarPtr&& vp) {
    return to_py_object<VarHolder*>(new VarHolder(move(vp)));
}

inline PyObject* wrap_many(vector<VarPtr>&& vps) {
    return to_py_object<vector_to_tuple<VarHolder*>>(make_vh_vector(move(vps)));
}

inline bool dsize_1_2_4_8(const Var* v) {
    size_t ds = v->dsize();
    return ds == 1 || ds == 2 || ds == 4 || ds == 8;
}

// Link-time anchor functions implemented by each per-domain dispatch.cc TU
// and referenced from backends/cuda/ops/cuda_ops_dispatch.cc.
void register_elementwise_ops();
void register_nn_ops();
void register_optim_ops();
void register_optim_eager_adamw();
void register_optim_eager_clip();
void register_gather_bridge();
void register_reduce_scan_ops();
void register_sorting_ops();
void register_indexing_ops();
void register_vision_ops();
void register_linalg_ops();

} // namespace cuda_dispatch
} // namespace jittor
