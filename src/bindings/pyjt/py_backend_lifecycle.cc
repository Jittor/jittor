#include "bindings/pyjt/py_backend_lifecycle.h"
#include "runtime/executor_entry.h"
#include "runtime/async_exec.h"
#include <stdexcept>

namespace jittor {

// Enter explicitly from Python, never from an ACL launch or a worker thread.
// Serialize against earlier lazy work before the frontend takes its own lock.
void backend_frontend_init(PyObject* callback) {
    USER_CHECK(PyGILState_Check() && PyCallable_Check(callback))
        << "NPU initialization requires a Python callback and the GIL";
    if (!inside_executor()) async_exec_wait();
    ExecutorEntryScope entry;
    auto* result = PyObject_CallObject(callback, nullptr);
    if (!result) {
        // pyjt preserves the pending Python exception and its original cause.
        throw std::runtime_error("NPU frontend deferred initialization failed");
    }
    Py_DECREF(result);
}

} // namespace jittor
