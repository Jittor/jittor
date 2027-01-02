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

// Construct a zero-copy C++ vectorcall CompiledCodeHandle for repeated
// jt.code launches (CPU and/or CUDA, optional grad sources, fixed-slot
// inline scalar_args, and per-signature cached jit_op_entry_t).
// @pyjt(_make_compiled_code)
PyObject* make_compiled_code(
    const string& cpu_src = "",
    const string& cpu_header = "",
    vector<string>&& cpu_grad_src = {},
    const string& cuda_src = "",
    const string& cuda_header = "",
    vector<string>&& cuda_grad_src = {},
    vector<string>&& scalar_names = {},
    const string& backend = "",
    bool multi_grad = false,
    PyObject* default_data = nullptr,
    const string& compile_flags = "");

// Expand and return the generated C++/CUDA JIT source for an unexecuted
// jt.code output Var without compiling or executing it.
// @pyjt(_dump_code_source)
string dump_code_source(VarHolder* vh);

// Return a zero-overhead C++ vectorcall wrapper around jt.ops.code that caches
// (cuda_src_py, cuda_header_py) -> interned token by PyObject* pointer identity
// and falls back transparently to `orig_code` for all other forms/errors.
// @pyjt(_wrap_fast_code)
PyObject* wrap_fast_code(PyObject* orig_code);

// Diagnostic stats for the PyObject* source-identity cache:
// [cache_hits, cache_misses]
// @pyjt(_code_source_cache_stats)
vector<int64> code_source_cache_stats();

// Return the Python character offset separating lifted device/helper
// definitions from the host wrapper body in a jt.code source string.
// @pyjt(_code_host_body_offset)
int64 code_host_body_offset(const string& src);

} // namespace jittor
