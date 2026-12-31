"""Native process-group state and collective backend ownership."""

import contextlib
import os
import re
import threading

import jittor as jt


@contextlib.contextmanager
def _nccl_comm_device_scope(device_index=None):
    target_dev = device_index
    if target_dev is None:
        nccl = getattr(getattr(jt, "compile_extern", None), "nccl", None)
        comm_dev_fn = getattr(nccl, "nccl_comm_device", None)
        if callable(comm_dev_fn):
            dev = int(comm_dev_fn())
            if dev >= 0:
                target_dev = dev
    prev_dev = int(jt.current_device()) if callable(getattr(jt, "current_device", None)) else -1
    if target_dev is not None and target_dev >= 0 and prev_dev >= 0 and target_dev != prev_dev:
        jt.set_device(target_dev)
        try:
            yield
        finally:
            jt.set_device(prev_dev)
    else:
        yield


def _jittor_error():
    # process_group loads during jittor's own import, before jittor.JittorError
    # is bound; resolve the typed error at call time, fall back to RuntimeError.
    return getattr(jt, "JittorError", RuntimeError)


_STATE = {
    "initialized": False,
    "destroyed": False,
    "backend": None,
    "rank": 0,
    "world_size": 1,
    "local_rank": 0,
    "local_world_size": 1,
    "device": None,
    "store": None,
    "default_group": None,
    "pg_map": {},
    "comm_state": {},
}
_COMM_OBSERVER_LOCK = threading.Lock()
_COMM_OBSERVER_DEPTH = 0
_COMM_OBSERVER = threading.local()
_COMM_OBSERVER_PROBES = {}


@contextlib.contextmanager
def _observe_communicators(seen, probe_bytes=None):
    global _COMM_OBSERVER_DEPTH
    prev = getattr(_COMM_OBSERVER, "seen", None)
    _COMM_OBSERVER.seen = seen
    with _COMM_OBSERVER_LOCK:
        _COMM_OBSERVER_DEPTH += 1
        if probe_bytes is not None:
            _COMM_OBSERVER_PROBES.setdefault(probe_bytes, []).append(seen)
    try:
        yield
    finally:
        with _COMM_OBSERVER_LOCK:
            if probe_bytes is not None:
                sinks = _COMM_OBSERVER_PROBES.get(probe_bytes)
                if sinks is not None:
                    try:
                        sinks.remove(seen)
                    except ValueError:
                        pass
                    if not sinks:
                        _COMM_OBSERVER_PROBES.pop(probe_bytes, None)
            _COMM_OBSERVER_DEPTH -= 1
        _COMM_OBSERVER.seen = prev


def _notify_comm_observer(communicator, tensor=None, raw_bytes=None):
    if not _COMM_OBSERVER_DEPTH:
        return
    if tensor is not None:
        sink = getattr(tensor, "_jittor_ddp_comm_sink", None)
        if sink is not None:
            sink.append(communicator)
            return
    seen = getattr(_COMM_OBSERVER, "seen", None)
    if seen is not None:
        seen.append(communicator)
        return
    if raw_bytes is None and tensor is not None and _COMM_OBSERVER_PROBES:
        shape = getattr(tensor, "shape", None)
        if shape is not None and tuple(shape) == (32,) and not getattr(tensor, "requires_grad", False):
            to_numpy = getattr(tensor, "numpy", None)
            if callable(to_numpy):
                raw_bytes = to_numpy().tobytes()
    if raw_bytes is not None:
        with _COMM_OBSERVER_LOCK:
            sinks = _COMM_OBSERVER_PROBES.get(raw_bytes)
            target = sinks[0] if sinks and len(sinks) == 1 else None
        if target is not None:
            target.append(communicator)
_STORE_GROUP_SEQUENCE = 0
_GLOO_GROUP_SEQUENCE = 0


def _gloo_var_all_reduce(self, op="mean"):
    return _WORLD.all_reduce(self, op=op)


def _gloo_var_broadcast(self, root=0):
    return _WORLD.broadcast(self, src=root)


def _gloo_var_all_gather(self):
    return _WORLD.all_gather(self)


_GLOO_PREV_VAR_METHODS = {}


def _install_gloo_var_methods():
    for name, fn in (
        ("mpi_all_reduce", _gloo_var_all_reduce),
        ("mpi_broadcast", _gloo_var_broadcast),
        ("mpi_all_gather", _gloo_var_all_gather),
    ):
        if name not in _GLOO_PREV_VAR_METHODS:
            _GLOO_PREV_VAR_METHODS[name] = getattr(jt.core.Var, name, None)
        setattr(jt.core.Var, name, fn)


def _restore_gloo_var_methods():
    for name in list(_GLOO_PREV_VAR_METHODS):
        prev = _GLOO_PREV_VAR_METHODS.pop(name)
        if prev is None:
            if hasattr(jt.core.Var, name):
                delattr(jt.core.Var, name)
        else:
            setattr(jt.core.Var, name, prev)


def _launcher_group_unique_id(module, ranks):
    """Exchange subgroup identity without a shared filesystem or worker server."""
    if os.environ.get('JITTOR_LAUNCHER_EXTERNAL_STORE', '0') == '0':
        return None
    from .store import external_launcher_store
    store = external_launcher_store(timeout=float(os.environ.get('JT_RENDEZVOUS_TIMEOUT_S', '120')))
    if store is None:
        return None
    global _STORE_GROUP_SEQUENCE
    _STORE_GROUP_SEQUENCE += 1
    prefix = 'jittor/nccl/groups/{}/'.format(_STORE_GROUP_SEQUENCE)
    rank, world = _runtime_rank(), _runtime_world_size()
    descriptor = ','.join(str(value) for value in ranks).encode('ascii')
    try:
        store.set(prefix + 'spec/{}'.format(rank), descriptor)
        keys = [prefix + 'spec/{}'.format(peer) for peer in range(world)]
        store.wait(keys)
        if any(store.get(key) != descriptor for key in keys):
            raise ValueError('NCCL subgroup rank order differs between WORLD participants')
        if rank == ranks[0]:
            store.set(prefix + 'unique_id', bytes(module.nccl_get_unique_id()))
        return list(store.get(prefix + 'unique_id'))
    finally:
        store.close()


def _ensure_nccl_rootinfo_env():
    """Restore the env/file rendezvous path for later subgroup creation."""
    if os.environ.get("JT_NCCL_ROOTINFO_FILE", "").strip():
        return
    if os.environ.get("OMPI_COMM_WORLD_SIZE", "").strip():
        return
    rendezvous_dir = os.environ.get("JITTOR_DIST_RENDEZVOUS_DIR", "").strip()
    if not rendezvous_dir:
        local_world_size = int(os.environ.get(
            "LOCAL_WORLD_SIZE", os.environ.get("RAY_LOCAL_WORLD_SIZE", "1")))
        world_size = int(os.environ.get(
            "JT_NCCL_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1")))
        if local_world_size != world_size:
            raise _jittor_error()(
                "multi-node NCCL process groups require "
                "JITTOR_DIST_RENDEZVOUS_DIR or JT_NCCL_ROOTINFO_FILE")
        rendezvous_dir = "/tmp"
    address = os.environ.get("MASTER_ADDR", "localhost")
    port = os.environ.get("MASTER_PORT", "default")
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", "{}-{}".format(address, port))
    os.environ["JT_NCCL_ROOTINFO_FILE"] = os.path.join(
        rendezvous_dir, "jittor-nccl-{}.bin".format(key))


def _runtime_world_size():
    return int(getattr(jt, "world_size", 1))


def _runtime_rank():
    return int(getattr(jt, "rank", 0))


def _mpi_local_identity(name, fallback):
    getter = getattr(getattr(jt, "compile_extern", None), "get_library", None)
    if callable(getter):
        mpi = getter("mpi")
        query = getattr(mpi, name, None)
        if callable(query):
            return int(query())
    return int(fallback)


def _runtime_distributed():
    if _runtime_world_size() <= 1:
        return False
    return any(os.environ.get(name) is not None for name in (
        "JT_NCCL_WORLD_SIZE", "JT_HCCL_WORLD_SIZE", "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_NTASKS",
        "JT_MPI",
    )) or bool(getattr(jt, "in_mpi", False))


def _runtime_backend():
    if os.environ.get("JT_NCCL_WORLD_SIZE") is not None:
        return "nccl"
    if os.environ.get("JT_HCCL_WORLD_SIZE") is not None:
        return "hccl"
    compile_extern = getattr(jt, "compile_extern", None)
    if (getattr(compile_extern, "nccl_ops", None) is not None
            and bool(getattr(getattr(jt, "flags", None), "use_cuda", 0))):
        return "nccl"
    if getattr(compile_extern, "hccl_ops", None) is not None:
        return "hccl"
    if bool(getattr(jt, "in_mpi", False)):
        return "mpi"
    return None


def _default_backend_name():
    return _STATE["backend"] or _runtime_backend()


def is_initialized():
    """Return whether Jittor owns an active distributed process group."""
    if _STATE["destroyed"]:
        return False
    return bool(_STATE["initialized"] or _runtime_distributed())


def get_rank(group=None):
    """Return this process's rank, optionally translated to a subgroup rank."""
    if group is None or getattr(group, "ranks", None) is None:
        if _runtime_distributed():
            return _runtime_rank()
        return int(_STATE["rank"]) if _STATE["initialized"] else 0
    rank = _runtime_rank() if _runtime_distributed() else (
        int(_STATE["rank"]) if _STATE["initialized"] else 0)
    try:
        return tuple(group.ranks).index(rank)
    except ValueError:
        return -1


def get_world_size(group=None):
    """Return the process-group size, defaulting to WORLD."""
    if group is not None and getattr(group, "ranks", None) is not None:
        return len(group.ranks)
    if _runtime_distributed():
        return _runtime_world_size()
    return int(_STATE["world_size"]) if _STATE["initialized"] else 1


def get_local_rank():
    if _STATE["initialized"]:
        return int(_STATE["local_rank"])
    for name in ("LOCAL_RANK", "JT_NCCL_LOCAL_RANK", "JT_HCCL_LOCAL_RANK"):
        value = os.environ.get(name)
        if value is not None:
            return int(value)
    if _runtime_distributed() and bool(getattr(jt, "in_mpi", False)):
        return _mpi_local_identity("local_rank", _runtime_rank())
    return 0


def get_local_world_size():
    if _STATE["initialized"]:
        return int(_STATE["local_world_size"])
    for name in ("LOCAL_WORLD_SIZE", "JT_NCCL_LOCAL_WORLD_SIZE",
                 "JT_HCCL_LOCAL_WORLD_SIZE", "RAY_LOCAL_WORLD_SIZE"):
        value = os.environ.get(name)
        if value is not None:
            return int(value)
    if _runtime_distributed() and bool(getattr(jt, "in_mpi", False)):
        return _mpi_local_identity("local_size", _runtime_world_size())
    return 1


def get_device():
    if _STATE["initialized"]:
        return _STATE["device"]
    current_device = getattr(jt, "current_device", None)
    return current_device() if callable(current_device) else None


def get_backend(group=None):
    """Return the active backend name, or fail before backend initialization."""
    if not is_initialized():
        raise _jittor_error()("distributed process group is not initialized")
    if group is not None:
        backend = getattr(group, "_backend_kind", None) or _default_backend_name()
    else:
        backend = _default_backend_name()
    if backend is None:
        raise _jittor_error()("distributed process group has no active backend")
    return str(backend).lower()


class Work:
    """Completion handle shared by native and Torch collectives.

    Native synchronous calls retain their value and remain pickleable.
    An asynchronous caller can supply a transport future or an already
    launched device operation, independently of the value returned by wait.
    """

    def __init__(self, value=None, *, result=None, pending=None, native=None,
                 source=None, future=None):
        self._value = value
        self._result = result
        self._source = source
        self._native = native
        self._pending = pending
        self._future = future
        if future is not None:
            if pending is not None:
                pending.add_done_callback(self._complete)
            elif native is None or native.is_completed():
                future.set_result(result)

    def _complete(self, pending):
        if pending.cancelled():
            self._future.set_exception(RuntimeError("Work was cancelled"))
        elif pending.exception() is not None:
            self._future.set_exception(pending.exception())
        else:
            self._future.set_result(self._result)

    def wait(self, timeout=None):
        if self._pending is not None:
            seconds = timeout.total_seconds() if timeout is not None else None
            self._pending.result(timeout=seconds or None)
        elif self._native is not None and not self._native.is_completed():
            self._native.wait()
            self._future.set_result(self._result)
        return self._value

    def is_completed(self):
        if self._native is not None:
            return self._native.is_completed()
        return self._pending is None or self._pending.done()

    def is_success(self):
        return self.is_completed() and self.exception() is None

    def exception(self):
        if self._pending is not None and self._pending.done():
            if self._pending.cancelled():
                return RuntimeError("Work was cancelled")
            return self._pending.exception()
        return None

    def result(self):
        self.wait()
        return list(self._result) if self._result is not None else self._value

    def get_future(self):
        if self._future is None:
            raise NotImplementedError("This work has no future")
        if self._native is not None:
            self.wait()
        return self._future

    def synchronize(self):
        self.wait()

    def source_rank(self):
        self.wait()
        if self._pending is not None and self._source is None:
            self._source = self._pending.result()
        if self._source is None:
            raise RuntimeError("sourceRank() requires a receive operation")
        return self._source

    _source_rank = source_rank

    def block_current_stream(self):
        raise NotImplementedError("Work does not expose a CUDA stream event")

    def boxed(self):
        raise NotImplementedError("TorchScript Work boxing is unavailable")

    @staticmethod
    def unbox(boxed):
        raise NotImplementedError("TorchScript Work unboxing is unavailable")


class P2PWork(Work):
    """Completion handle for ``isend``/``irecv``.

    Unlike a collective's ``Work``, the point-to-point operator is flushed when
    the call returns (that is what makes the NCCL call pair with the peer);
    what is left for ``wait`` is the device wait, and for a receive the copy
    into the caller's tensor. ``is_completed`` reports whether this handle has
    been waited on -- Jittor has no non-blocking device query for a single
    operation, so "not yet waited" is the honest answer.
    """

    def __init__(self, finish=None):
        super().__init__(None)
        self._finish = finish
        self._completed = finish is None

    def wait(self, *args, **kwargs):
        if not self._completed:
            self._finish()
            self._completed = True
        return self._value

    def is_completed(self):
        return self._completed


class ProcessGroup:
    """A WORLD or subgroup view over Jittor's collective communicator."""

    def __init__(self, ranks=None, name="default"):
        self.ranks = None if ranks is None else tuple(int(rank) for rank in ranks)
        self._name = name
        self.group_name = name
        self.bound_device_id = 0
        self._backend_kind = None
        self._backend_handle = 0 if ranks is None else None
        self._gloo_comm = None

    def _create_backend_communicator(self):
        # A one-member group performs no collective: every entry point
        # short-circuits on `size() <= 1` before it asks for a communicator.
        # Creating one anyway took the first backend whose ops were published
        # -- MPI on a box with mpicc, whose wrapper refuses uninitialized MPI
        # -- and made a single-card run fail at engine start.
        if self.ranks is not None and len(self.ranks) <= 1:
            self._backend_kind = _default_backend_name()
            self._backend_handle = 0
            return
        if _STATE.get("backend") == "gloo":
            global _GLOO_GROUP_SEQUENCE
            _GLOO_GROUP_SEQUENCE += 1
            self._backend_kind = "gloo"
            self._backend_handle = _GLOO_GROUP_SEQUENCE
            local_rank = self.rank()
            if local_rank >= 0 and self.size() > 1:
                from .gloo import GlooCommunicator
                store = _STATE.get("store")
                timeout = float(os.environ.get("JT_RENDEZVOUS_TIMEOUT_S", "300"))
                self._gloo_comm = GlooCommunicator(
                    store,
                    rank=local_rank,
                    world_size=self.size(),
                    prefix="jittor/gloo/group/{}".format(_GLOO_GROUP_SEQUENCE),
                    timeout=timeout,
                )
            return
        compile_extern = jt.compile_extern
        choices = (
            ("nccl", getattr(compile_extern, "nccl", None),
             getattr(compile_extern, "nccl_ops", None)),
            ("hccl", getattr(compile_extern, "hccl_mod", None),
             getattr(compile_extern, "hccl_ops", None)),
            ("mpi", getattr(compile_extern, "mpi", None),
             getattr(compile_extern, "mpi_ops", None)),
        )
        for kind, module, ops in choices:
            create = getattr(
                module, "{}_create_process_group".format(kind), None
            )
            if module is None or ops is None or not callable(create):
                continue
            from jittor_utils import lock as _jit_lock
            if kind == "nccl":
                with _jit_lock.unlock_scope():
                    unique_id = _launcher_group_unique_id(module, self.ranks)
                    if unique_id is not None:
                        create_with_id = getattr(module, 'nccl_create_process_group_with_unique_id', None)
                        if not callable(create_with_id):
                            raise NotImplementedError('NCCL backend lacks launcher Store subgroup initialization')
                        handle = create_with_id(list(self.ranks), unique_id)
                        self._backend_kind = kind
                        self._backend_handle = int(handle)
                        return
                _ensure_nccl_rootinfo_env()
            with _jit_lock.unlock_scope():
                handle = create(list(self.ranks))
            self._backend_kind = kind
            self._backend_handle = int(handle)
            return
        if self.size() > 1:
            raise NotImplementedError(
                "Jittor process-group subgroups require NCCL, HCCL or MPI"
            )

    def _collective_backend(self):
        return self._backend_kind or _default_backend_name()

    def _collective_handle(self):
        if _STATE["destroyed"]:
            raise _jittor_error()(
                "distributed process group was destroyed; its backend "
                "communicator remains owned by the worker until process exit")
        if self.rank() < 0:
            return None
        if self.size() <= 1:
            return self._backend_handle
        if self._backend_handle is None:
            raise _jittor_error()("process group has no backend communicator")
        return self._backend_handle

    def all_reduce(self, tensor, op="mean"):
        """Return ``tensor`` reduced across this group, preserving autograd."""
        operation = str(op).lower()
        if operation == "avg":
            operation = "mean"
        bitwise = operation in ("band", "bor", "bxor")
        if not bitwise and operation not in ("sum", "mean", "max", "min", "product", "prod"):
            raise ValueError("unsupported all_reduce operation {!r}".format(op))
        if operation == "prod":
            operation = "product"
        if self.rank() < 0 or self.size() <= 1:
            return tensor
        if _COMM_OBSERVER_DEPTH:
            _notify_comm_observer(self, tensor=tensor)
        backend = self._collective_backend()
        handle = self._collective_handle()
        raw_dtype = getattr(tensor, "dtype", None)
        if raw_dtype is None:
            dtype_str = ""
        elif isinstance(raw_dtype, str):
            dtype_str = raw_dtype
        else:
            from jittor._core.dtypes import dtype_name as _dtype_name
            dtype_str = _dtype_name(raw_dtype)
        if backend == "gloo":
            from .gloo import gloo_all_reduce
            if operation == "mean" and dtype_str == "uint8":
                reduced = gloo_all_reduce(tensor.cast("int32"), self._gloo_comm, "sum")
                return (reduced // self.size()).cast("uint8")
            return gloo_all_reduce(tensor, self._gloo_comm, operation)
        if bitwise:
            raise NotImplementedError("bitwise all_reduce requires Gloo")
        if backend == "nccl":
            ops = getattr(jt.compile_extern, "nccl_ops", None)
            if ops is None:
                raise _jittor_error()("NCCL process-group backend is unavailable")
            if dtype_str == "bool":
                if operation == "mean":
                    raise RuntimeError("Cannot use ReduceOp.AVG with boolean inputs")
                if operation == "sum":
                    return ops.nccl_all_reduce(
                        tensor.cast("uint8"), handle or 0, "max").cast("bool")
            if operation in ("sum", "mean"):
                size = self.size()
                if operation == "mean" and dtype_str == "uint8":
                    reduced = ops.nccl_all_reduce(
                        tensor.cast("int32"), handle or 0, "sum")
                    return (reduced // size).cast("uint8")
                if dtype_str and dtype_str not in (
                        "float16", "bfloat16", "float32", "float64",
                        "int32", "int64", "uint8"):
                    result = self._all_reduce_from_gather(tensor, "sum")
                else:
                    result = ops.nccl_all_reduce(tensor, handle or 0, "sum")
                if operation == "mean":
                    if dtype_str in ("int8", "int16", "int32", "int64"):
                        q = result // size
                        return jt.where(
                            (result < 0) & ((result % size) != 0),
                            q + 1,
                            q,
                        ).cast(dtype_str)
                    if dtype_str in ("uint8", "uint16", "uint32", "uint64"):
                        return (result // size).cast(dtype_str)
                    return result / size
                return result
            if tensor.requires_grad:
                raise NotImplementedError(
                    "NCCL non-sum process-group reductions do not support autograd")
            reduce_op = "prod" if operation == "product" else operation
            if dtype_str == "bool":
                return ops.nccl_all_reduce(
                    tensor.cast("uint8"), handle or 0, reduce_op).cast("bool")
            if dtype_str in ("float16", "bfloat16", "float32", "float64",
                             "int32", "int64", "uint8"):
                return ops.nccl_all_reduce(tensor, handle or 0, reduce_op)
            return self._all_reduce_from_gather(tensor, operation)
        if backend == "hccl":
            ops = getattr(jt.compile_extern, "hccl_ops", None)
            if ops is None:
                raise _jittor_error()("HCCL process-group backend is unavailable")
            if operation == "mean" and dtype_str == "uint8":
                reduced = ops.hccl_all_reduce(tensor.cast("int32"), "sum", handle or 0)
                return (reduced // self.size()).cast("uint8")
            reduce_op = {"mean": "sum", "product": "prod"}.get(
                operation, operation)
            result = ops.hccl_all_reduce(tensor, reduce_op, handle or 0)
            return result / self.size() if operation == "mean" else result
        if backend == "mpi":
            if operation not in ("sum", "mean"):
                return self._all_reduce_from_gather(tensor, operation)
            if self.ranks is not None:
                ops = getattr(jt.compile_extern, "mpi_ops", None)
                if ops is None:
                    raise _jittor_error()("MPI process-group backend is unavailable")
                return ops.mpi_all_reduce(tensor, operation, handle)
            reducer = getattr(tensor, "mpi_all_reduce", None)
            if not callable(reducer):
                raise _jittor_error()("MPI all_reduce is unavailable for this tensor")
            return reducer(operation)
        raise _jittor_error()(
            "process group has no {} all_reduce implementation".format(
                backend or "active backend"))

    def _all_reduce_from_gather(self, tensor, operation):
        if operation != "sum" and tensor.requires_grad:
            raise NotImplementedError(
                "{} non-sum process-group reductions do not support autograd".format(
                    self._collective_backend().upper()))
        # NCCL/MPI provide SUM here. Their real group gather plus native
        # elementwise operators implement an explicit non-SUM composite.
        gathered = self.all_gather(tensor.reshape((-1,)))
        gathered = gathered.reshape((self.size(),) + tuple(tensor.shape))
        result = gathered[0]
        for rank in range(1, self.size()):
            if operation == "sum":
                result = result + gathered[rank]
            elif operation == "max":
                result = jt.maximum(result, gathered[rank])
            elif operation == "min":
                result = jt.minimum(result, gathered[rank])
            else:
                result = result * gathered[rank]
        return result

    def _all_reduce(self, tensor, reduce_name):
        """Backward-compatible private spelling used by the Torch installer."""
        return self.all_reduce(tensor, reduce_name)

    def broadcast(self, tensor, src=0):
        """Return the source rank's tensor, preserving the collective graph."""
        if self.rank() < 0 or self.size() <= 1:
            return tensor
        if _COMM_OBSERVER_DEPTH:
            _notify_comm_observer(self, tensor=tensor)
        source = int(src)
        ranks = (tuple(range(get_world_size())) if self.ranks is None
                 else self.ranks)
        try:
            root = ranks.index(source)
        except ValueError as error:
            raise ValueError(
                "broadcast source rank is outside the process group") from error
        backend = self._collective_backend()
        handle = self._collective_handle()
        if backend == "gloo":
            from .gloo import gloo_broadcast
            return gloo_broadcast(tensor, self._gloo_comm, root=root)
        if backend == "nccl":
            ops = getattr(jt.compile_extern, "nccl_ops", None)
            if ops is None:
                raise _jittor_error()("NCCL process-group backend is unavailable")
            return ops.nccl_broadcast(tensor, root, handle or 0)
        if backend == "hccl":
            ops = getattr(jt.compile_extern, "hccl_ops", None)
            if ops is None:
                raise _jittor_error()("HCCL process-group backend is unavailable")
            return ops.hccl_broadcast(tensor, root, handle or 0)
        if backend == "mpi":
            if self.ranks is not None:
                ops = getattr(jt.compile_extern, "mpi_ops", None)
                if ops is None:
                    raise _jittor_error()("MPI process-group backend is unavailable")
                return ops.mpi_broadcast(tensor, root, handle)
            broadcaster = getattr(tensor, "mpi_broadcast", None)
            if not callable(broadcaster):
                raise _jittor_error()("MPI broadcast is unavailable for this tensor")
            return broadcaster(source)
        raise _jittor_error()(
            "process group has no {} broadcast implementation".format(
                backend or "active backend"))

    def all_gather(self, tensor):
        """Concatenate equal-shaped tensor shards along their leading axis."""
        if self.rank() < 0 or self.size() <= 1:
            return tensor
        if not getattr(tensor, "shape", ()):
            raise ValueError("all_gather requires a tensor with at least one dimension")
        backend = self._collective_backend()
        handle = self._collective_handle()
        if backend == "gloo":
            from .gloo import gloo_all_gather
            return gloo_all_gather(tensor, self._gloo_comm)
        if backend == "nccl":
            ops = getattr(jt.compile_extern, "nccl_ops", None)
            gather = getattr(ops, "nccl_all_gather", None)
            if callable(gather):
                return gather(tensor, handle or 0)
        elif backend == "hccl":
            ops = getattr(jt.compile_extern, "hccl_ops", None)
            gather = getattr(ops, "hccl_all_gather", None)
            if callable(gather):
                return gather(tensor, handle or 0)
        elif backend == "mpi":
            if self.ranks is None:
                gather = getattr(tensor, "mpi_all_gather", None)
                if callable(gather):
                    return gather()
            ranks = (range(get_world_size()) if self.ranks is None else self.ranks)
            return jt.concat([self.broadcast(tensor, src=rank) for rank in ranks], dim=0)
        raise NotImplementedError(
            "{} process-group all_gather is unavailable".format(
                backend or "active backend"))

    def reduce_scatter(self, tensor, op="sum"):
        """Reduce and scatter equal leading-axis chunks across this group."""
        if self.rank() < 0 or self.size() <= 1:
            return tensor
        shape = tuple(int(dim) for dim in tensor.shape)
        if not shape or shape[0] % self.size():
            raise ValueError(
                "reduce_scatter expects dim0 divisible by process-group size")
        if op != "sum":
            reduced = self.all_reduce(tensor, op)
            chunk = shape[0] // self.size()
            start = self.rank() * chunk
            return reduced[start:start + chunk]
        backend = self._collective_backend()
        handle = self._collective_handle()
        if backend == "gloo":
            from .gloo import gloo_reduce_scatter
            return gloo_reduce_scatter(tensor, self._gloo_comm)
        if backend == "nccl":
            ops = getattr(jt.compile_extern, "nccl_ops", None)
            scatter = getattr(ops, "nccl_reduce_scatter", None)
            if callable(scatter):
                return scatter(tensor, handle or 0)
        elif backend == "hccl":
            ops = getattr(jt.compile_extern, "hccl_ops", None)
            scatter = getattr(ops, "hccl_reduce_scatter", None)
            if callable(scatter):
                return scatter(tensor, handle or 0)
        if backend in ("mpi", "hccl"):
            reduced = self.all_reduce(tensor, "sum")
            chunk = shape[0] // self.size()
            start = self.rank() * chunk
            return reduced[start:start + chunk]
        raise NotImplementedError(
            "{} process-group reduce_scatter is unavailable".format(
                backend or "active backend"))

    def _p2p_module(self):
        """The NCCL ops and wrapper module, or a refusal naming the backend.

        Point-to-point is NCCL-only here: the MPI/HCCL backends expose no send
        or receive operators, and silently emulating a send with a broadcast
        would change its semantics (a broadcast is collective; a send is not).
        """
        if not is_initialized():
            raise _jittor_error()(
                "distributed process group is not initialized")
        backend = self._collective_backend()
        if backend != "nccl":
            raise NotImplementedError(
                "Jittor point-to-point communication requires the NCCL backend; "
                "the active backend is {}".format(backend or "undefined"))
        ops = getattr(jt.compile_extern, "nccl_ops", None)
        module = getattr(jt.compile_extern, "nccl", None)
        if ops is None or module is None:
            raise _jittor_error()("NCCL process-group backend is unavailable")
        return ops, module

    def _p2p_handle(self):
        return self._collective_handle() or 0

    def _p2p_peer(self, peer):
        """Translate a WORLD rank into this group's local rank."""
        if self.rank() < 0:
            raise _jittor_error()(
                "calling rank is not a member of this process group")
        peer = int(peer)
        ranks = (tuple(range(get_world_size())) if self.ranks is None
                 else self.ranks)
        if peer not in ranks:
            raise ValueError(
                "point-to-point peer rank {} is outside the process group"
                .format(peer))
        local = ranks.index(peer)
        if local == self.rank():
            raise ValueError(
                "point-to-point peer cannot be the calling rank {}".format(peer))
        return local

    @staticmethod
    def _require_p2p_tensor(tensor):
        """Reject tensors NCCL point-to-point cannot transfer.

        NCCL reads and writes raw device pointers, so the buffer has to be
        allocated on CUDA and dense. A host-resident tensor under a CUDA build
        is the easy mistake (`torch.zeros(...)` without `.to(device)`), and
        NCCL would dereference a host pointer if we let it through.
        """
        if not hasattr(tensor, "sync") or not hasattr(tensor, "dtype"):
            raise TypeError(
                "point-to-point communication requires a Jittor tensor")
        is_cuda = getattr(tensor, "is_cuda", None)
        if is_cuda is None:
            # Native Var: flush the producer graph so location() reports the
            # device the tensor actually runs on rather than "none".
            tensor.sync()
            is_cuda = tensor.location() == "device"
        if not bool(is_cuda):
            raise ValueError(
                "NCCL point-to-point communication requires CUDA tensors")
        if not tensor._storage_is_contiguous():
            raise ValueError(
                "NCCL point-to-point communication requires contiguous tensors")
        return tensor

    def _p2p_send_var(self, tensor, peer, tag):
        ops, _ = self._p2p_module()
        return ops.nccl_send(tensor, peer, int(tag), self._p2p_handle())

    def _p2p_recv_var(self, tensor, peer, tag):
        ops, _ = self._p2p_module()
        return ops.nccl_recv(
            tuple(int(dim) for dim in tensor.shape), tensor.dtype,
            peer, int(tag), self._p2p_handle())

    @staticmethod
    def _p2p_copy_into(destination, received):
        # Same contract as the collective shim's copy: mutate the destination's
        # storage rather than rebinding it, so parameters and detached aliases
        # keep sharing their allocation. A receive writes bytes, it is not a
        # differentiable operation, hence no_grad.
        with jt.no_grad():
            jt.sync_all()
            destination._copy_into(received)

    def send(self, tensor, dst=0, tag=0):
        """Blocking send of ``tensor`` to WORLD rank ``dst``.

        NCCL has no message tags: as in torch's NCCL backend, matching is by
        peer and per-direction issue order, and ``tag`` is accepted but not
        transmitted. The call returns once the transfer has completed.
        """
        if self._collective_backend() == "gloo":
            if not is_initialized():
                raise _jittor_error()("distributed process group is not initialized")
            peer = self._p2p_peer(dst)
            self._gloo_comm.send_var(tensor, peer, tag=int(tag))
            return None
        _, module = self._p2p_module()
        self._require_p2p_tensor(tensor)
        peer = self._p2p_peer(dst)
        marker = self._p2p_send_var(tensor, peer, tag)
        marker.sync()
        module.nccl_p2p_sync()
        return None

    def recv(self, tensor, src=0, tag=0):
        """Blocking receive from WORLD rank ``src`` into ``tensor``.

        Torch's contract is that ``recv`` fills the tensor it is given, so the
        transfer lands in a fresh buffer first and is copied into ``tensor``
        once it has completed.
        """
        if self._collective_backend() == "gloo":
            if not is_initialized():
                raise _jittor_error()("distributed process group is not initialized")
            peer = self._p2p_peer(src)
            received = self._gloo_comm.recv_var(tensor, peer, tag=int(tag))
            self._p2p_copy_into(tensor, received)
            return None
        _, module = self._p2p_module()
        self._require_p2p_tensor(tensor)
        peer = self._p2p_peer(src)
        received = self._p2p_recv_var(tensor, peer, tag)
        received.sync()
        module.nccl_p2p_sync()
        self._p2p_copy_into(tensor, received)
        return None

    def isend(self, tensor, dst=0, tag=0):
        """Flush a send and return a ``P2PWork``; ``wait`` waits for it."""
        if self._collective_backend() == "gloo":
            self.send(tensor, dst=dst, tag=tag)
            return P2PWork()
        _, module = self._p2p_module()
        self._require_p2p_tensor(tensor)
        peer = self._p2p_peer(dst)
        marker = self._p2p_send_var(tensor, peer, tag)
        marker.sync()
        return P2PWork(lambda: module.nccl_p2p_sync())

    def irecv(self, tensor, src=0, tag=0):
        """Flush a receive; ``wait`` waits and fills ``tensor``."""
        if self._collective_backend() == "gloo":
            self.recv(tensor, src=src, tag=tag)
            return P2PWork()
        _, module = self._p2p_module()
        self._require_p2p_tensor(tensor)
        peer = self._p2p_peer(src)
        received = self._p2p_recv_var(tensor, peer, tag)
        received.sync()

        def finish():
            module.nccl_p2p_sync()
            self._p2p_copy_into(tensor, received)

        return P2PWork(finish)

    def batch_isend_irecv(self, ops):
        """Issue ``(is_send, tensor, WORLD peer, tag)`` tuples as one group.

        NCCL requires point-to-point operations that have to progress
        concurrently to sit inside one ``ncclGroupStart``/``ncclGroupEnd``.
        Issuing a bidirectional exchange as separate ``isend``/``irecv`` calls
        does not: each rank's communication stream stalls on its own send, and
        the receive queued behind it on that stream can never start. The bucket
        scope is the existing owner of that grouping, so a batch is submitted
        the same way a bucket of collectives is.
        """
        ops = list(ops)
        if not ops:
            return []
        if self._collective_backend() == "gloo":
            if not is_initialized():
                raise _jittor_error()("distributed process group is not initialized")
            import threading
            entries = [
                (is_send, tensor, self._p2p_peer(peer), int(tag))
                for is_send, tensor, peer, tag in ops
            ]
            # Run sends concurrently with receives so bidirectional transfers
            # never deadlock on TCP socket buffers.
            errors = []
            received_pairs = []
            threads = []
            for is_send, tensor, local, tag in entries:
                if is_send:
                    arr = tensor.clone()
                    arr.sync()
                    def _do_send(v=arr, p=local, t=tag):
                        try:
                            self._gloo_comm.send_var(v, p, tag=t)
                        except BaseException as exc:
                            errors.append(exc)
                    th = threading.Thread(target=_do_send, daemon=True)
                    th.start()
                    threads.append(th)
                else:
                    box = [None]
                    received_pairs.append((tensor, box))
                    def _do_recv(v=tensor, p=local, t=tag, out=box):
                        try:
                            out[0] = self._gloo_comm.recv_var(v, p, tag=t)
                        except BaseException as exc:
                            errors.append(exc)
                    th = threading.Thread(target=_do_recv, daemon=True)
                    th.start()
                    threads.append(th)
            for th in threads:
                th.join()
            if errors:
                raise errors[0]
            for destination, box in received_pairs:
                self._p2p_copy_into(destination, box[0])
            return [P2PWork() for _ in ops]
        _, module = self._p2p_module()
        # Validate and flush the operands before the group opens: a producer
        # executed inside the scope would be submitted as part of the NCCL
        # group, and the bucket contract is that the scope contains only the
        # point-to-point operators and their sync.
        entries = []
        for is_send, tensor, peer, tag in ops:
            self._require_p2p_tensor(tensor)
            entries.append((is_send, tensor, self._p2p_peer(peer), tag))
        from .bucket import bucket_scope
        received = []
        flushed = []
        with bucket_scope(defer_join=False):
            for is_send, tensor, local, tag in entries:
                if is_send:
                    flushed.append(self._p2p_send_var(tensor, local, tag))
                else:
                    var = self._p2p_recv_var(tensor, local, tag)
                    flushed.append(var)
                    received.append((tensor, var))
            # Only the point-to-point operators are launched here; their
            # outputs must not be consumed until the group is submitted.
            jt.sync(flushed)
        module.nccl_p2p_sync()
        for destination, var in received:
            self._p2p_copy_into(destination, var)
        return [P2PWork() for _ in ops]

    def barrier(self):
        if self.rank() < 0 or self.size() <= 1:
            return None
        if self._collective_backend() == "gloo" and self._gloo_comm is not None:
            self._gloo_comm.barrier()
            return None
        if self._collective_backend() == "nccl":
            with _nccl_comm_device_scope():
                marker = jt.array([self.rank()], dtype="int32")
                self.all_reduce(marker, "sum").sync(device_sync=True)
            return None
        marker = jt.array([self.rank()], dtype="int32")
        self.all_reduce(marker, "sum").sync(device_sync=True)
        return None

    def new_group(self, ranks, name="subgroup"):
        return new_group(ranks=ranks, name=name)

    def rank(self):
        rank = get_rank()
        if self.ranks is None:
            return rank
        try:
            return self.ranks.index(rank)
        except ValueError:
            return -1

    def size(self):
        return get_world_size() if self.ranks is None else len(self.ranks)

    def name(self):
        return self._name

    def _get_backend_name(self):
        return self._backend_kind or _default_backend_name() or "mpi"

    def _get_backend(self, device=None):
        return self


_WORLD = ProcessGroup(name="world")
_STATE["default_group"] = _WORLD
_STATE["pg_map"][_WORLD] = ("undefined",)


def get_default_group():
    return _STATE["default_group"]


def get_default_store():
    return _STATE["store"]


def _normalize_group_ranks(ranks, world_size):
    """Validate membership before acquiring a backend communicator."""
    normalized = tuple(range(world_size)) if ranks is None else tuple(
        int(rank) for rank in ranks)
    if not normalized:
        raise ValueError("process group ranks cannot be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError("process group ranks must be unique")
    if any(rank < 0 or rank >= world_size for rank in normalized):
        raise ValueError("process group rank is outside WORLD")
    return normalized


def new_group(ranks=None, name="subgroup"):
    normalized = _normalize_group_ranks(ranks, get_world_size())
    group = ProcessGroup(normalized, name)
    group._create_backend_communicator()
    _STATE["pg_map"][group] = (group._get_backend_name(),)
    return group


def get_global_rank(group, group_rank):
    local_rank = int(group_rank)
    ranks = getattr(group, "ranks", None)
    if ranks is None:
        if not 0 <= local_rank < get_world_size():
            raise ValueError("process-group rank is outside WORLD")
        return local_rank
    if not 0 <= local_rank < len(ranks):
        raise ValueError("group rank is outside process group")
    return int(ranks[local_rank])


def get_process_group_ranks(group=None):
    group = get_default_group() if group is None else group
    ranks = getattr(group, "ranks", None)
    return list(range(get_world_size())) if ranks is None else list(ranks)


def _backend_matches(requested, active):
    requested = str(requested).strip().lower()
    active = str(active).strip().lower()
    if requested == active:
        return True
    device = {"nccl": "cuda", "hccl": "npu", "mpi": "cpu", "gloo": "cpu"}.get(active)
    if not device:
        return False
    return any(item.strip() == "{}:{}".format(device, active)
               for item in requested.split(","))


def _is_gloo_request(backend_name):
    if backend_name is None:
        return False
    tokens = [item.strip() for item in str(backend_name).lower().split(",")]
    # A CPU mapping alongside an accelerator must not preempt native bootstrap.
    return all(token in ("gloo", "cpu:gloo") for token in tokens)


def _local_world_size(local_rank, local_size, world_size):
    # Ray may advertise the actor's single visible GPU as LOCAL_WORLD_SIZE
    # even when LOCAL_RANK indexes workers on the host. Prefer its host size.
    ray_size = os.environ.get("RAY_LOCAL_WORLD_SIZE")
    if (local_size == 1 and world_size > 1
            and (ray_size or os.environ.get("RAY_JOB_ID"))):
        local_size = int(ray_size or world_size)
    if local_size < 1 or not 0 <= local_rank < local_size:
        raise ValueError("invalid local rank/world-size configuration")
    return local_size


def init_process_group(backend=None, init_method=None, timeout=None,
                       world_size=-1, rank=-1, store=None, **kwargs):
    """Register the active native communicator as the default WORLD group.

    Backend initialization itself remains owned by the launcher/bootstrap and
    ``compile_extern`` for NCCL/HCCL/MPI, and by Jittor's native TCP ``gloo``
    communicator for MPI-free CPU distributed runs.
    """
    if _STATE["initialized"] and not _STATE["destroyed"]:
        raise _jittor_error()("distributed process group is already initialized")
    if store is not None and init_method is not None:
        raise ValueError("init_process_group accepts store or init_method, not both")
    backend_name = str(backend).lower() if backend is not None else None
    gloo_requested = _is_gloo_request(backend_name)
    if init_method is not None:
        from .store import rendezvous
        store, requested_rank, requested_world = next(rendezvous(
            init_method, rank=rank, world_size=world_size, timeout=timeout))
    else:
        requested_world = int(
            os.environ.get("WORLD_SIZE", _runtime_world_size())
            if world_size is None or int(world_size) < 0 else world_size)
        requested_rank = int(
            os.environ.get("RANK", _runtime_rank())
            if rank is None or int(rank) < 0 else rank)
    if requested_world < 1:
        raise ValueError("world_size must be positive")
    if not 0 <= requested_rank < requested_world:
        raise ValueError("rank {} is outside world size {}".format(
            requested_rank, requested_world))

    # Native MPI-free TCP CPU backend ("gloo"): works with zero MPI/NCCL/HCCL.
    if gloo_requested:
        local_rank = int(os.environ.get("LOCAL_RANK", requested_rank))
        local_world_size = _local_world_size(
            local_rank, int(os.environ.get("LOCAL_WORLD_SIZE", requested_world)), requested_world)
        if requested_world > 1 and store is None:
            from .store import rendezvous
            store, requested_rank, requested_world = next(rendezvous(
                "env://", rank=requested_rank, world_size=requested_world,
                timeout=timeout))
        gloo_comm = None
        if requested_world > 1:
            from .gloo import GlooCommunicator
            from .store import _timeout_seconds
            gloo_comm = GlooCommunicator(
                store,
                rank=requested_rank,
                world_size=requested_world,
                prefix="jittor/gloo/world",
                timeout=_timeout_seconds(timeout),
            )
            jt.compile_extern.rank = requested_rank
            jt.compile_extern.world_size = requested_world
            jt.compile_extern.in_mpi = True
            _install_gloo_var_methods()
        _WORLD._backend_kind = "gloo"
        _WORLD._backend_handle = 0
        _WORLD._gloo_comm = gloo_comm
        _STATE.update({
            "initialized": True,
            "destroyed": False,
            "backend": "gloo",
            "rank": requested_rank,
            "world_size": requested_world,
            "local_rank": local_rank,
            "local_world_size": local_world_size,
            "store": store,
            "device": (jt.current_device() if callable(
                getattr(jt, "current_device", None)) else None),
        })
        _STATE["pg_map"][_WORLD] = ("gloo",)
        return None

    if requested_world > 1 and not _runtime_distributed():
        raise _jittor_error()(
            "multi-rank initialization requires an active Jittor Gloo, MPI, "
            "NCCL, or HCCL communicator; refusing to fall back to a singleton")
    active_backend = _runtime_backend()
    if backend_name is None:
        backend_name = active_backend
    if backend_name is None and requested_world == 1:
        backend_name = "gloo"
    if requested_world > 1:
        if active_backend is None:
            raise _jittor_error()(
                "distributed was requested but no collective backend is active")
        if backend_name is None:
            raise _jittor_error()("distributed process group has no selected backend")
        ops_name = {"nccl": "nccl_ops", "hccl": "hccl_ops", "mpi": "mpi_ops"}.get(
            active_backend)
        if ops_name is None or getattr(jt.compile_extern, ops_name, None) is None:
            raise _jittor_error()(
                "distributed was requested with {} but its collective operators "
                "are unavailable; refusing to fall back to a singleton".format(
                    active_backend))
    if (requested_world > 1 and active_backend is not None and backend_name is not None
            and not _backend_matches(backend_name, active_backend)):
        raise _jittor_error()(
            "requested backend {} does not match active Jittor backend {}".format(
                backend_name, active_backend))
    runtime_rank = _runtime_rank() if _runtime_distributed() else requested_rank
    runtime_world = _runtime_world_size() if _runtime_distributed() else requested_world
    if (runtime_world != requested_world or runtime_rank != requested_rank):
        raise _jittor_error()(
            "requested rank/world {}/{} does not match active Jittor rank/world "
            "{}/{}".format(requested_rank, requested_world,
                           runtime_rank, runtime_world))
    local_rank = int(os.environ.get(
        "LOCAL_RANK", os.environ.get(
            "JT_NCCL_LOCAL_RANK", os.environ.get(
                "JT_HCCL_LOCAL_RANK", get_local_rank()))))
    local_world_size = int(os.environ.get(
        "LOCAL_WORLD_SIZE", os.environ.get(
            "RAY_LOCAL_WORLD_SIZE", os.environ.get(
                "JT_NCCL_LOCAL_WORLD_SIZE", os.environ.get(
                    "JT_HCCL_LOCAL_WORLD_SIZE", requested_world)))))
    local_world_size = _local_world_size(local_rank, local_world_size, requested_world)

    _STATE.update({
        "initialized": True,
        "destroyed": False,
        "backend": backend_name,
        "rank": requested_rank,
        "world_size": requested_world,
        "local_rank": local_rank,
        "local_world_size": local_world_size,
        "store": store,
        "device": (jt.current_device() if callable(
            getattr(jt, "current_device", None)) else None),
    })
    _STATE["pg_map"][_WORLD] = ((backend_name or "undefined"),)
    return None


def destroy_process_group(group=None):
    """Release Python registration, close Gloo TCP sockets, and close Store.

    NCCL/HCCL communicator destruction remains process-owned: the current
    backend wrappers expose teardown only through their process finalizer.
    They are released when the worker exits, not by this function.
    """
    if group is not None and group is not _WORLD:
        comm = getattr(group, "_gloo_comm", None)
        if comm is not None:
            _STATE["comm_state"].pop(("gloo_comm", id(comm)), None)
            comm.close()
            group._gloo_comm = None
        handle = getattr(group, "_backend_handle", None)
        if handle is not None and handle != 0:
            _STATE["comm_state"].pop((group._collective_backend(), handle), None)
        _STATE["pg_map"].pop(group, None)
        return None
    was_gloo = _STATE.get("backend") == "gloo"
    for pg in list(_STATE["pg_map"]):
        comm = getattr(pg, "_gloo_comm", None)
        if comm is not None:
            comm.close()
            pg._gloo_comm = None
    _WORLD._backend_kind = None
    _WORLD._gloo_comm = None
    if was_gloo:
        _restore_gloo_var_methods()
        jt.compile_extern.rank = 0
        jt.compile_extern.world_size = 1
        jt.compile_extern.in_mpi = False
    store = _STATE.get("store")
    close = getattr(store, "close", None)
    if callable(close):
        close()
    _STATE.update({
        "initialized": False,
        "destroyed": True,
        "backend": None,
        "rank": 0,
        "world_size": 1,
        "local_rank": 0,
        "local_world_size": 1,
        "store": None,
    })
    _STATE["comm_state"].clear()
    _STATE["pg_map"].clear()
    _STATE["pg_map"][_WORLD] = ("undefined",)
    return None


def all_reduce(tensor, op="mean", group=None, async_op=False):
    group = get_default_group() if group is None else group
    value = group.all_reduce(tensor, op)
    return Work(value) if async_op else value


def _optimizer_legacy_collectives():
    """Preserve MPI methods; route MPI-free optimizer sync to native owners.

    Bootstrap selection belongs to this communication domain, rather than
    optimizer arithmetic. Resolve the facade at call time so DDP and legacy
    callers observe the same public collective instrumentation.
    """
    native = bool(jt.compile_extern._jt_nccl_no_mpi
                  or jt.compile_extern._jt_hccl_no_mpi
                  or _STATE.get("backend") == "gloo")
    if native:
        from jittor import distributed
        return (lambda value: distributed.all_reduce(value, op="mean"),
                lambda value: distributed.broadcast(value, src=0))
    return (lambda value: value.mpi_all_reduce("mean"),
            lambda value: value.mpi_broadcast())


def broadcast(tensor, src=0, group=None, async_op=False):
    group = get_default_group() if group is None else group
    value = group.broadcast(tensor, src)
    return Work(value) if async_op else value


def all_gather(tensor, group=None, async_op=False):
    group = get_default_group() if group is None else group
    value = group.all_gather(tensor)
    return Work(value) if async_op else value


def reduce_scatter(tensor, group=None, async_op=False):
    group = get_default_group() if group is None else group
    value = group.reduce_scatter(tensor)
    return Work(value) if async_op else value


def send(tensor, dst=0, group=None, tag=0):
    group = get_default_group() if group is None else group
    return group.send(tensor, dst, tag)


def recv(tensor, src=0, group=None, tag=0):
    group = get_default_group() if group is None else group
    return group.recv(tensor, src, tag)


def isend(tensor, dst=0, group=None, tag=0):
    group = get_default_group() if group is None else group
    return group.isend(tensor, dst, tag)


def irecv(tensor, src=0, group=None, tag=0):
    group = get_default_group() if group is None else group
    return group.irecv(tensor, src, tag)


def batch_isend_irecv(ops, group=None):
    group = get_default_group() if group is None else group
    return group.batch_isend_irecv(ops)


def barrier(group=None, async_op=False):
    group = get_default_group() if group is None else group
    value = group.barrier()
    return Work(value) if async_op else None


def _get_state():
    """Private shared state hook used by compatibility installer integration."""
    return _STATE
