#pragma once
#include <Python.h>
#include "eager.h"

namespace jittor {
// @pyjt(launch_table)
inline PyObject* rocm_eager_launch_table() {
    return PyCapsule_New(const_cast<rocm_eager::Launchers*>(&rocm_eager::launchers()),
                         rocm_eager::capsule_name, nullptr);
}
} // namespace jittor
