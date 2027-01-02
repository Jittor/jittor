// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_indexing_rope_hooks.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include <map>
#include <tuple>

#if defined(IS_CUDA) && !defined(IS_COREX)

namespace jittor {
using namespace compat_fast_detail;

namespace {

auto make_rope_prepared_code = op_constructor<VarPtr, NanoVector, NanoString, vector<Var*>&&,
    const string*, DataMap&&, string&&>("code");

PyObject* build_cuda_neox_rope_impl(
    PyObject* x, VarHolder* holder, Var* value, Var* producer_source,
    bool transpose_view, bool permute_storage,
    Var* c, bool collapse_c, Var* cos_orig,
    Var* s, bool collapse_s, Var* sin_orig,
    const int64 factors[4], PyObject* source_fn
) {
    // The view construction may submit a batch, so keep the live sources
    // while constructing the kernel rather than creating Python wrappers.
    VarPtr c_owner;
    if (collapse_c) {
        c_owner = indexing_rope_detail::collapse_eager_broadcast_factor(c);
        if (!c_owner || !indexing_rope_detail::matches_validated_rope_extents(c_owner.ptr, factors))
            Py_RETURN_NONE;
        c = c_owner.ptr;
    } else if (c != cos_orig) {
        c_owner = VarPtr(c);
    }
    VarPtr s_owner;
    if (collapse_s) {
        s_owner = indexing_rope_detail::collapse_eager_broadcast_factor(s);
        if (!s_owner || !indexing_rope_detail::matches_validated_rope_extents(s_owner.ptr, factors))
            Py_RETURN_NONE;
        s = s_owner.ptr;
    } else if (s != sin_orig) {
        s_owner = VarPtr(s);
    }

    const auto shape = value->shape;
    const auto dtype = value->dtype();
    const auto width = shape[3];
    const NanoVector swap_heads_sequence{0, 2, 1, 3};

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
        PyObjHolder text(PyObject_CallFunction(source_fn, "Liiiii",
            static_cast<long long>(width),
            dtype == ns_float32, seq_major,
            factors[0] > 1, factors[1] > 1, factors[2] > 1));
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

    VarPtr result = make_rope_prepared_code(shape, dtype, {source.ptr, c, s}, code, {}, "");
    unique_ptr<VarHolder> out(new VarHolder(std::move(result)));
    out->stop_grad();
    return to_py_object<VarHolder*>(out.release());
}

struct CudaIdxRopeHooksRegistrar {
    CudaIdxRopeHooksRegistrar() {
        CudaIdxRopeHooks hooks = {
            build_cuda_neox_rope_impl,
        };
        register_cuda_idx_rope_hooks(hooks);
    }
} g_cuda_idx_rope_hooks_registrar;

} // namespace
} // namespace jittor

#endif // defined(IS_CUDA) && !defined(IS_COREX)
