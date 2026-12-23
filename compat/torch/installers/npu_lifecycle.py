"""Canonical NPU Python initialization, over the passive native ACL owner.

The queue deliberately stays intact after an exception: torch-npu retries the
whole queue, including callbacks that returned on a previous failed attempt.
"""
import os
import threading
import traceback
import weakref

import jittor as jt

_initialized = False
_original_pid = None
_tls = threading.local()
_initialization_lock = threading.Lock()
_queued_calls = []
default_generators = ()
_namespaces = weakref.WeakSet()


class DeferredNpuCallError(Exception):
    """A deferred NPU callback failed; its original exception is the cause."""


def _acl_build():
    """Whether this Jittor was built against ACL, not merely able to load it."""
    return getattr(jt.compiler, "has_acl", 0) and getattr(
        getattr(jt.compiler, "build_config", None), "backend", None) == "acl"


def _native_state():
    # This binding never initializes the runtime or consults build/use_cuda flags.
    pid, ready = jt.core._backend_initialization_state("acl")
    return int(pid), bool(ready)


def _is_in_bad_fork():
    native_pid, _ = _native_state()
    pid = os.getpid()
    return ((_original_pid is not None and _original_pid != pid)
            or (native_pid != 0 and native_pid != pid))


def is_initialized():
    native_pid, ready = _native_state()
    return (_initialized and _original_pid == os.getpid()
            and native_pid == os.getpid() and ready)


def _lazy_call(callback):
    if _initialized:
        callback()
    else:
        # Retain strings rather than traceback frames, just as the native API.
        _queued_calls.append((callback, traceback.format_stack()))


def _publish_generators():
    global default_generators
    from ..generator import Generator
    count = int(jt.core.backend_device_count("acl"))
    if count <= 0:
        raise RuntimeError("NPU initialization requires an available ACL device")
    if not default_generators:
        default_generators = tuple(Generator._from_global_acl(i) for i in range(count))
    elif len(default_generators) != count:
        raise RuntimeError("ACL device count changed after publishing default generators")
    for namespace in tuple(_namespaces):
        namespace.default_generators = default_generators


def _lazy_init_locked():
    global _initialized, _original_pid
    # Called only within the native ExecutorEntryScope, before this lock.
    if _initialized or hasattr(_tls, "is_initializing"):
        return
    with _initialization_lock:
        if _initialized:
            return
        if _is_in_bad_fork():
            raise RuntimeError("Cannot re-initialize NPU in forked subprocess; use spawn")
        jt.core._backend_initialize("acl")
        _original_pid = os.getpid()
        _publish_generators()
        _tls.is_initializing = True
        try:
            # Do not copy, pop, clear, or retain a success cursor. Appended calls
            # and failed-attempt retries follow the native list iteration order.
            for callback, original_traceback in _queued_calls:
                try:
                    callback()
                except Exception as error:
                    raise DeferredNpuCallError(
                        "NPU call failed lazily at initialization with error: "
                        + str(error) + "\n\nNPU call was originally invoked at:\n\n"
                        + "".join(original_traceback)) from error
        finally:
            del _tls.is_initializing
        _initialized = True


def _lazy_init():
    if _is_in_bad_fork():
        raise RuntimeError("Cannot re-initialize NPU in forked subprocess; use spawn")
    if is_initialized() or hasattr(_tls, "is_initializing"):
        return
    # A host-only build cannot initialize ACL. Do not enter the executor
    # or ask users to change async settings for a backend they do not have.
    if not _acl_build():
        raise RuntimeError("NPU initialization requires a Jittor build with ACL support")
    # The C++ scope takes Executor -> Python lock, and retains a real pending
    # initialization on failure. No GIL is acquired from arbitrary worker code.
    jt.core._backend_frontend_init(_lazy_init_locked)


def init():
    _lazy_init()


def _bind_namespace(namespace):
    _namespaces.add(namespace)
    namespace.default_generators = default_generators
    jt.core._backend_register_frontend_init(_lazy_init_locked)
