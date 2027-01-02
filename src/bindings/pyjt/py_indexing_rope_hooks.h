// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <Python.h>
#include "core/common.h"
#include "core/var_holder.h"

namespace jittor {

struct CudaIdxCatHooks {
    bool (*should_defer_nhwc_cat)(const vector<Var*>& vars, NanoString dtype);
    PyObject* (*try_fast_cat)(PyObject* seq_tuple, PyObject** items, Py_ssize_t n,
                              const vector<Var*>& vars, int ndim, int64 dim,
                              NanoString dtype);
    PyObject* (*try_fancy_getitem)(PyObject* self, PyObject* index);
    bool (*try_fast_clamp)(PyObject* self, Var* x, NanoString dtype,
                           PyObject* min_v, PyObject* max_v, PyObject*& out);
    PyObject* (*eager_stack_views)(PyObject* tensors, int dim);
    PyObject* (*eager_var_std_fast)(PyObject* x, PyObject* dim_obj,
                                    double correction, bool keepdim, bool take_sqrt);
    PyObject* (*eager_sum_lastdim)(PyObject* x, int64 dim, bool keepdim);
};

struct CudaIdxRopeHooks {
    PyObject* (*build_neox_rope)(
        PyObject* x, VarHolder* holder, Var* value, Var* producer_source,
        bool transpose_view, bool permute_storage,
        Var* c, bool collapse_c, Var* cos_orig,
        Var* s, bool collapse_s, Var* sin_orig,
        const int64 factors[4], PyObject* source_fn);
};

struct CudaIdxAttnInferHooks {
    void (*bind_masked_row_softmax)(const string& header, const string& source,
                                    const string& project);
    VarPtr (*try_masked_attention_value)(Var* probabilities, Var* value);
    VarHolder* (*inference_unary_code)(VarHolder* input, PyObject* source,
                                       PyObject* header, bool plain_row_softmax,
                                       PyObject* scaled_source);
    PyObject* (*inference_gelu)(PyObject* input, bool tanh);
    PyObject* (*inference_layer_norm)(PyObject* like, Var* input, Var* weight,
                                      Var* bias, int64 width, double eps);
    VarPtr (*inference_row_linear)(Var* input, Var* weight);
    VarPtr (*inference_row_linear_bias)(Var* input, Var* weight, Var* bias);
    VarHolder* (*inference_code)(NanoVector shape, NanoString dtype,
                                 vector<VarHolder*>&& inputs, PyObject* source,
                                 PyObject* header);
    PyObject* (*dense_attention_code)(PyObject* query, PyObject* key, PyObject* value,
                                      PyObject* scale, bool grouped, PyObject* prepare);
};

// Pure POD struct zero-initialized in .bss before any dynamic initializer runs.
struct IndexingRopeHooks {
    CudaIdxCatHooks cat;
    CudaIdxRopeHooks rope;
    CudaIdxAttnInferHooks attn_infer;
};

EXTERN_LIB IndexingRopeHooks g_indexing_rope_hooks;
EXTERN_LIB void register_cuda_idx_cat_hooks(const CudaIdxCatHooks& hooks) noexcept;
EXTERN_LIB void register_cuda_idx_rope_hooks(const CudaIdxRopeHooks& hooks) noexcept;
EXTERN_LIB void register_cuda_idx_attn_infer_hooks(const CudaIdxAttnInferHooks& hooks) noexcept;

inline const IndexingRopeHooks& indexing_rope_hooks() noexcept {
    return g_indexing_rope_hooks;
}

namespace indexing_rope_detail {

VarPtr recover_eager_transposed_factor(Var* transposed, const NanoVector& axes);
VarPtr collapse_eager_broadcast_factor(Var* factor);
bool matches_validated_rope_extents(Var* v, const int64 expected[4]);

} // namespace indexing_rope_detail

} // namespace jittor
