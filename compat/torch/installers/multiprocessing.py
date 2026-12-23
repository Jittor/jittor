"""Publish Torch worker APIs without patching Python's multiprocessing modules."""
import multiprocessing as _stdlib_mp
from types import ModuleType

from ..fidelity import Fidelity, register_api_bindings
from ..namespace import native_module_facade


_MP_SHARING_STRATEGIES = frozenset(("file_descriptor", "file_system"))
_mp_sharing_strategy = "file_descriptor"


def get_all_sharing_strategies():
    return set(_MP_SHARING_STRATEGIES)


def get_sharing_strategy():
    return _mp_sharing_strategy


def set_sharing_strategy(new_strategy):
    global _mp_sharing_strategy
    if new_strategy not in _MP_SHARING_STRATEGIES:
        raise ValueError(
            "Unsupported sharing strategy %r; expected one of %s"
            % (new_strategy, sorted(_MP_SHARING_STRATEGIES))
        )
    _mp_sharing_strategy = new_strategy


class ProcessException(Exception):
    """Base exception for errors raised in ``torch.multiprocessing.start_processes``."""

    def __init__(self, msg, error_index, pid):
        super().__init__(msg)
        self.msg = msg
        self.error_index = error_index
        self.pid = pid


class ProcessRaisedException(ProcessException, RuntimeError):
    """Raised when a spawned worker process terminates with a Python exception."""

    def __init__(self, msg, error_index, error_pid):
        super().__init__(msg, error_index, error_pid)


class ProcessExitedException(ProcessException, RuntimeError):
    """Raised when a spawned worker process exits abnormally."""

    def __init__(self, msg, error_index, error_pid, exit_code, signal_name=None):
        super().__init__(msg, error_index, error_pid)
        self.exit_code = exit_code
        self.signal_name = signal_name


def _mp_worker_entry(fn, rank, args, error_queue):
    try:
        fn(rank, *args)
    except KeyboardInterrupt:
        return
    except Exception:
        import traceback
        error_queue.put(traceback.format_exc())
        raise


class ProcessContext:
    """Handle returned by ``torch.multiprocessing.start_processes(..., join=False)``."""

    def __init__(self, processes, error_queues):
        self.processes = processes
        self.error_queues = error_queues

    def pids(self):
        return [int(proc.pid) for proc in self.processes if proc.pid is not None]

    def _terminate_remaining(self):
        for proc in self.processes:
            if proc.is_alive():
                proc.terminate()
        for proc in self.processes:
            proc.join(timeout=5.0)

    def join(self, timeout=None, grace_period=None):
        import time as _time

        deadline = None if timeout is None else (_time.monotonic() + float(timeout))
        for proc in self.processes:
            if not proc.is_alive():
                continue
            if deadline is None:
                proc.join()
            else:
                remaining = max(0.0, deadline - _time.monotonic())
                proc.join(timeout=remaining)

        for idx, (proc, eq) in enumerate(zip(self.processes, self.error_queues)):
            err_msg = None if eq.empty() else eq.get()
            if err_msg is not None:
                self._terminate_remaining()
                raise ProcessRaisedException(
                    f"\n\n-- Process {idx} terminated with the following error:\n{err_msg}",
                    idx,
                    proc.pid,
                )
            if proc.exitcode is not None and proc.exitcode != 0:
                self._terminate_remaining()
                raise ProcessExitedException(
                    f"process {idx} terminated with exit code {proc.exitcode}",
                    idx,
                    proc.pid,
                    proc.exitcode,
                )
        return all(not proc.is_alive() for proc in self.processes)


def start_processes(
    fn, args=(), nprocs=1, join=True, daemon=False, start_method="spawn"
):
    mp_ctx = _stdlib_mp.get_context(start_method)
    error_queues = []
    processes = []
    for rank in range(int(nprocs)):
        error_queue = mp_ctx.SimpleQueue()
        proc = mp_ctx.Process(
            target=_mp_worker_entry,
            args=(fn, rank, tuple(args), error_queue),
            daemon=daemon,
        )
        proc.start()
        error_queues.append(error_queue)
        processes.append(proc)
    context = ProcessContext(processes, error_queues)
    if not join:
        return context
    while not context.join():
        continue
    return None


def spawn(fn, args=(), nprocs=1, join=True, daemon=False, start_method="spawn"):
    return start_processes(
        fn, args=args, nprocs=nprocs, join=join, daemon=daemon, start_method=start_method
    )


class StorageWeakRef:
    """Weak reference wrapper matching ``torch.multiprocessing.reductions.StorageWeakRef``."""

    def __init__(self, storage):
        self.cdata = storage._cdata if hasattr(storage, "_cdata") else id(storage)
        self._storage_ref = None
        if not isinstance(storage, int):
            try:
                import weakref
                self._storage_ref = weakref.ref(storage)
            except TypeError:
                self._storage_ref = None

    def expired(self):
        return self._storage_ref is not None and self._storage_ref() is None

    def __hash__(self):
        return hash(self.cdata)

    def __eq__(self, other):
        if isinstance(other, StorageWeakRef):
            return self.cdata == other.cdata
        return False


def _identity(value):
    return value


def reduce_tensor(tensor):
    return (_identity, (tensor,))


def rebuild_cuda_tensor(*a, **k):
    return None


def rebuild_tensor(*a, **k):
    return a[0] if a else None


def _publish(module, bindings, detail, level=Fidelity.APPROXIMATE):
    names = tuple(binding.__name__ for binding in bindings)
    for name, binding in zip(names, bindings):
        setattr(module, name, binding)
    module.__all__ = getattr(module, "__all__", ()) + names
    register_api_bindings(module, module.__name__, names, level, detail)


def install(context):
    # In Python the spawn attribute must stay a module. resource_tracker
    # imports it and calls get_executable() when allocating shared memory.
    parent = native_module_facade(_stdlib_mp, "torch.multiprocessing")
    workers = (spawn, start_processes, ProcessContext, ProcessException,
               ProcessRaisedException, ProcessExitedException)
    settings = (get_sharing_strategy, get_all_sharing_strategies, set_sharing_strategy)
    detail = "Local worker launch and error propagation using Python process contexts."
    _publish(parent, workers, detail)
    _publish(parent, settings, "Process-local sharing preference for compatibility.")
    context.registry.publish(parent.__name__, parent)
    context.target_namespace.multiprocessing = parent

    child = ModuleType("torch.multiprocessing.spawn")
    _publish(child, workers, detail)
    context.registry.publish(child.__name__, child, bind_parent=False)

    reductions = ModuleType("torch.multiprocessing.reductions")
    _publish(reductions, (StorageWeakRef, reduce_tensor, rebuild_tensor),
             "Limited Python storage identity and tensor reconstruction helpers.")
    _publish(reductions, (rebuild_cuda_tensor,), "CUDA IPC reconstruction is unavailable.",
             level=Fidelity.UNIMPLEMENTED)
    context.registry.publish(reductions.__name__, reductions)
