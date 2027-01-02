// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#if defined(IS_CUDA) && !defined(IS_COREX)
#include "bindings/pyjt/fast/py_cuda_decode_decl.h"
#include "ops/composite/array_op.h"

namespace jittor {

bool try_cuda_eager_eval_scalar_dag_to_var(Var* root, VarPtr& out_var);

namespace cuda_decode_ops {

inline int eager_common_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    if (dt == ns_int32) return 3;
    if (dt == ns_int64) return 4;
    if (dt == ns_bool) return 5;
    return -1;
}

inline int eager_fp_dtype_id(NanoString dt) {
    if (dt == ns_float32) return 0;
    if (dt == ns_float16) return 1;
    if (dt == ns_bfloat16) return 2;
    return -1;
}

// CUDA-internal cross-TU helpers shared among backends/cuda/ops/cuda_*.cc.
bool extract_scalar_array_op_double(ArrayOp* aop, double& out_val);
bool try_cuda_eager_scalar_expr_setitem(
    PyObject* self_obj, PyObject* slices_obj, PyObject* value_obj, VarHolder* src_holder);
bool try_cuda_fast_setitem_scalar_fill(
    PyObject* self_obj, PyObject* slices_obj, PyObject* value_obj);
bool try_cuda_eager_materialize_flat_cat(VarHolder* dh, VarHolder* owner_to_sync);
bool try_cuda_eager_eval_scalar_dag(VarHolder* sh);

} // namespace cuda_decode_ops
} // namespace jittor
#endif // defined(IS_CUDA) && !defined(IS_COREX)
