#pragma once
#include <Python.h>
#include "core/common.h"

namespace jittor {
// @pyjt(_backend_frontend_init)
void backend_frontend_init(PyObject* callback);
} // namespace jittor
