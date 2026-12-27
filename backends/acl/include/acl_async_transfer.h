// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <Python.h>
#include "acl_runtime.h"
#include "core/common.h"

namespace jittor {

// Enqueue a non-blocking H2D copy of raw host bytes (any C-contiguous Python
// buffer) into `dst` at `dst_byte_offset` via a per-device pinned host ring on
// the active ACL compute stream. Returns Py_True on success, Py_False if the
// fast path declined (caller should fall back to standard copy), or nullptr on
// Python exception.
PyObject* acl_copy_h2d_async_impl(PyObject* dst, PyObject* src, int64 dst_byte_offset);

// Enqueue a non-blocking D2H copy of a small contiguous ACL Var (<= 4096 bytes)
// onto a dedicated per-device ACL copy stream synchronized against the compute
// stream via an ACL event. Returns an AclAsyncD2HHandle (whose .wait_bytes(),
// .query(), and .release() methods are thread-safe and GIL-free), Py_None if
// declined, or nullptr on Python exception.
PyObject* acl_copy_d2h_async_impl(PyObject* src);

} // namespace jittor
