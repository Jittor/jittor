#include "bindings/pyjt/py_backend_lifecycle.h"
#include "runtime/backend_lifecycle.h"
#include "runtime/executor_entry.h"
#include "runtime/async_exec.h"
#include <stdexcept>

namespace jittor {
DECLARE_FLAG(int, async_execution);
namespace {
// Process-lifetime reference, like the facade that owns the runtime. Never
// decref from an arbitrary native shutdown worker or after Python finalization.
PyObject* initializer = nullptr;
thread_local bool in_initializer = false;

void call_initializer(PyObject* callback) {
    if (in_initializer) return; // Callback's own NPU work; facade remains false.
    if (!Py_IsInitialized() || !PyGILState_Check())
        throw std::runtime_error("NPU frontend initialization requires a Python/GIL entry; "
                                 "initialize torch.npu before native worker work");
    if (async_execution != 0)
        throw std::runtime_error("First NPU frontend initialization currently requires async_execution=0");
    // Native queued work, if any, must finish before acquiring the executor.
    // This does not initialize a driver or change the scheduling flag.
    async_exec_wait();
    ExecutorEntryScope entry; // Executor first, Python initialization lock second.
    in_initializer = true;
    PyObject* result = nullptr;
    try { result = PyObject_CallObject(callback, nullptr); }
    catch (...) { in_initializer = false; throw; }
    in_initializer = false;
    if (!result) {
        // Leave PyErr untouched: generated pyjt wrappers propagate its original
        // type/cause/traceback rather than replacing it with this C++ message.
        throw std::runtime_error("NPU frontend deferred initialization failed");
    }
    Py_DECREF(result);
    backend_frontend_initialized();
}

void notify_frontend() {
    if (in_initializer) return;
    if (!initializer) throw std::runtime_error("Missing NPU Python initializer");
    // A deferred Python callback may itself submit a graph. Do not run it
    // halfway through another executor batch, even if that thread has a GIL.
    // Explicit facade/factory initialization occurs before graph submission.
    if (inside_executor())
        throw std::runtime_error("Initialize torch.npu before first direct Core executor work; "
                                 "deferred callbacks cannot drain inside an active batch");
    call_initializer(initializer);
}
}

void backend_register_frontend_init(PyObject* callback) {
    if (!PyCallable_Check(callback)) throw std::invalid_argument("NPU initializer must be callable");
    if (initializer && initializer != callback)
        throw std::runtime_error("A different canonical NPU Python owner is already installed");
    if (!initializer) { Py_INCREF(callback); initializer = callback; }
    register_backend_frontend_initializer(notify_frontend);
}

void backend_frontend_init(PyObject* callback) {
    if (callback != initializer)
        throw std::runtime_error("NPU initialization must use its registered canonical owner");
    call_initializer(callback);
}
} // namespace jittor
