"""CPU process prefetch for batches that contain frontend tensors."""
import atexit
import importlib
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import weakref

import numpy as np

from ._dataloader_ipc import decode_batch, receive_frame, send_frame
from ..diagnostics import swallowed


_FORKSERVER_ENV_KEYS = (
    'JITTOR_HOME',
    'JITTOR_SOURCE_ROOT',
    'JITTOR_TORCH_CACHE_ROOT',
    'JT_CUDA_KERNEL_MATH',
    'JT_BACKEND',
    'JT_BUILD_NVCC_PATH',
    'nvcc_path',
    'JT_USE_CUDA',
    'use_cuda',
    'CUDA_VISIBLE_DEVICES',
    'JITTOR_TORCH_SHIM',
    'LD_LIBRARY_PATH',
    'HOME',
    'TMPDIR',
)
_FORKSERVER_LOCK = threading.Lock()
_FORKSERVER = None
_FORKSERVER_KEY = None
_FORKSERVER_PID = None
_FORKSERVER_UNAVAILABLE_KEY = None
_FORKSERVER_ATEXIT_REGISTERED = False


def _forkserver_key(environment):
    return (
        os.getpid(),
        sys.executable,
        tuple((key, environment.get(key)) for key in _FORKSERVER_ENV_KEYS),
    )


def _shutdown_forkserver():
    global _FORKSERVER, _FORKSERVER_KEY, _FORKSERVER_PID
    with _FORKSERVER_LOCK:
        server = _FORKSERVER
        pid = _FORKSERVER_PID
        _FORKSERVER = None
        _FORKSERVER_KEY = None
        _FORKSERVER_PID = None
    if server is not None:
        if pid == os.getpid():
            server.close()
        else:
            server.detach_after_fork()


def _forkserver_process(child_fd, environment):
    """Spawn one fresh worker via a single-threaded CPU-only forkserver."""
    global _FORKSERVER, _FORKSERVER_KEY, _FORKSERVER_PID
    global _FORKSERVER_UNAVAILABLE_KEY, _FORKSERVER_ATEXIT_REGISTERED
    server_environment = dict(environment)
    server_environment['DISABLE_MULTIPROCESSING'] = '1'
    server_environment['JT_USE_PARALLEL_OP_COMPILER'] = '0'
    key = _forkserver_key(server_environment)
    cwd = os.getcwd()
    sys_path = list(sys.path)
    with _FORKSERVER_LOCK:
        if _FORKSERVER is not None and _FORKSERVER_PID != os.getpid():
            _FORKSERVER.detach_after_fork()
            _FORKSERVER = None
            _FORKSERVER_KEY = None
            _FORKSERVER_PID = None
        if _FORKSERVER_UNAVAILABLE_KEY == key:
            return None
        from ._dataloader_forkserver import start_server
        for attempt in range(2):
            if _FORKSERVER is None or _FORKSERVER_KEY != key or not _FORKSERVER.is_alive():
                if _FORKSERVER is not None:
                    _FORKSERVER.close()
                    _FORKSERVER = None
                    _FORKSERVER_KEY = None
                    _FORKSERVER_PID = None
                server = start_server(server_environment)
                if server is None:
                    _FORKSERVER_UNAVAILABLE_KEY = key
                    return None
                _FORKSERVER = server
                _FORKSERVER_KEY = key
                _FORKSERVER_PID = os.getpid()
                if not _FORKSERVER_ATEXIT_REGISTERED:
                    atexit.register(_shutdown_forkserver)
                    _FORKSERVER_ATEXIT_REGISTERED = True
            try:
                return _FORKSERVER.spawn(child_fd, cwd, sys_path, server_environment)
            except (EOFError, OSError, RuntimeError) as error:
                swallowed('DataLoader forkserver spawn', error,
                          'restarting forkserver after channel failure')
                _FORKSERVER.close()
                _FORKSERVER = None
                _FORKSERVER_KEY = None
                _FORKSERVER_PID = None
                if attempt == 1:
                    raise
    return None


def supports_process_batch(value):
    if sys.version_info < (3, 8) or not hasattr(os, 'memfd_create') or not hasattr(socket, 'SOCK_SEQPACKET'):
        return False
    import jittor as jt
    if jt.compiler.has_accelerator and not jt.compiler.is_cuda:
        return False
    from .context import get_install_context
    tensor_type = get_install_context(jt).target_namespace.Tensor
    if isinstance(value, jt.Var):
        return (type(value) is tensor_type and value.device.type == 'cpu'
                and not value.requires_grad and value._storage_is_contiguous())
    if type(value) is dict:
        return all(supports_process_batch(item) for item in value.values())
    if type(value) in (tuple, list):
        return all(supports_process_batch(item) for item in value)
    return isinstance(value, (np.ndarray, np.generic, int, float, complex, str, bytes, bool, type(None)))


def _worker_environment():
    env = dict(os.environ)
    for name in list(env):
        if name.startswith(('OMPI_', 'PMI_', 'PMIX_', 'MV2_', 'TORCHELASTIC_',
                            'JT_NCCL_', 'JITTOR_DIST_')):
            env.pop(name)
    env.update(JT_USE_CUDA='0', use_cuda='0', CUDA_VISIBLE_DEVICES='',
               JITTOR_TORCH_SHIM='1',
               JT_BUILD_USE_MPI='0', JT_BUILD_USE_NCCL='0',
               JITTOR_TORCH_DISTRIBUTED_AUTO_INIT='0',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               RANK='0', LOCAL_RANK='0', WORLD_SIZE='1', LOCAL_WORLD_SIZE='1',
               USE_TORCH_XLA='0')
    # Spawn must be able to import the user's Dataset module, including paths
    # an application or pytest added after interpreter startup.
    env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(
        os.path.abspath(path or os.getcwd()) for path in sys.path))
    return env


class UnsupportedProcessBatchError(RuntimeError):
    """Raised when a worker produces a batch that cannot use CPU process IPC."""


class ProcessPrefetch:
    def __init__(self, loader, indices, seed, first_indices=None):
        self.indices = indices
        self._iterable_dataset = bool(getattr(loader, '_iterable_dataset', False))
        self._num_workers = max(1, int(loader.num_workers))
        self.maximum = self._num_workers * max(1, int(loader.prefetch_factor or 2))
        self.timeout = float(loader.timeout or 0)
        self.persistent = bool(loader.persistent_workers)
        self.in_order = loader.in_order
        self.results = queue.Queue()
        self.pending = {}
        self.current = self.sent = self.active = 0
        self.actors = []
        self.closed = False
        self._booted_workers = 0
        self._ready_workers = 0
        self._primed = False
        self._exhausted_workers = set()
        self._worker_of_req = {}
        self._rr = 0
        environment = _worker_environment()
        context = loader.multiprocessing_context
        method = context.get_start_method() if hasattr(context, 'get_start_method') else context
        use_forkserver = method is None and hasattr(os, 'fork')
        try:
            for worker_id in range(self._num_workers):
                parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                try:
                    process = None
                    if use_forkserver:
                        process = _forkserver_process(child.fileno(), environment)
                        if process is None:
                            use_forkserver = False
                    if process is None:
                        process = subprocess.Popen(
                            [sys.executable, '-m', 'jittor.compat.torch._dataloader_worker', str(child.fileno())],
                            env=environment, pass_fds=[child.fileno()])
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                actor = (parent, process)
                self.actors.append(actor)
                configuration = dict(
                    dataset=loader.dataset,
                    collate_fn=loader.collate_fn,
                    batch_size=loader.batch_size,
                    _auto_collation=bool(
                        getattr(loader, '_auto_collation', loader.batch_size is not None)
                    ),
                    drop_last=bool(getattr(loader, 'drop_last', False)),
                    _iterable_dataset=self._iterable_dataset,
                    num_workers=self._num_workers,
                    worker_init_fn=loader.worker_init_fn,
                    worker_id=worker_id,
                    seed=seed + worker_id,
                )
                send_frame(parent, 'initialize', None, configuration)
                threading.Thread(target=self._receive, args=(actor,), daemon=True,
                                 name='jt-loader-io-%d' % worker_id).start()
            if self._iterable_dataset:
                self._dispatch_one_iterable()
            elif first_indices is not None:
                send_frame(self.actors[0][0], 'fetch', 0, first_indices)
                self.sent = 1
                self.active = 1
            else:
                self._primed = True
                self._fill()
            if not self.in_order and not self._primed:
                self._fill()
        except BaseException:
            self.close()
            raise

    def _receive(self, actor):
        channel, process = actor
        mappings = {}
        owner = weakref.ref(self)

        def release(index):
            pool = owner()
            if pool is None or pool.closed:
                return
            try:
                send_frame(channel, 'release', None, index)
            except OSError as error:
                pool.results.put(('closed', process.pid, str(error)))

        try:
            while True:
                self.results.put(receive_frame(channel, mappings, release))
        except (EOFError, OSError, RuntimeError) as error:
            self.results.put(('closed', process.pid, str(error)))
        finally:
            mappings.clear()

    def _dispatch_one_iterable(self):
        n = len(self.actors)
        for _ in range(n):
            worker_id = self._rr % n
            self._rr += 1
            if worker_id not in self._exhausted_workers:
                req = self.sent
                self._worker_of_req[req] = worker_id
                send_frame(self.actors[worker_id][0], 'fetch', req, None)
                self.sent += 1
                self.active += 1
                return True
        return False

    def _fill(self):
        if self._iterable_dataset:
            while self.active < self.maximum:
                if not self._dispatch_one_iterable():
                    return
            return
        while self.active < self.maximum:
            try:
                indices = next(self.indices)
            except StopIteration:
                return
            send_frame(self.actors[self.sent % len(self.actors)][0], 'fetch', self.sent, indices)
            self.sent += 1
            self.active += 1

    def __iter__(self):
        return self

    def reset(self, batch_sampler):
        """Reuse drained workers and their RNG state for a new sampler pass."""
        if self.closed or self.active:
            return False
        dead = [(process.pid, process.returncode) for _, process in self.actors
                if process.poll() is not None]
        if dead:
            raise RuntimeError('DataLoader worker processes exited: %s' % (dead,))
        self.current = self.sent = 0
        self._primed = True
        if self._iterable_dataset:
            self._exhausted_workers.clear()
            self._worker_of_req.clear()
            self._rr = 0
            for channel, _ in self.actors:
                send_frame(channel, 'reset', None, None)
        else:
            self.indices = iter(batch_sampler)
        # Batch indices can restart after a drain. Shared-memory slot IDs are
        # independent and retain their leases across epochs.
        self._fill()
        return True

    def _wait_workers_booted(self, deadline=None):
        while self._booted_workers < len(self.actors):
            remaining = 0.25 if deadline is None else min(0.25, deadline - time.monotonic())
            if remaining <= 0:
                raise RuntimeError('DataLoader timed out after %s seconds' % self.timeout)
            try:
                frame = self.results.get(timeout=remaining)
            except queue.Empty:
                dead = [(process.pid, process.poll()) for _, process in self.actors
                        if process.poll() is not None]
                if dead:
                    raise RuntimeError('DataLoader worker processes exited: %s' % (dead,))
                continue
            if isinstance(frame, tuple):
                raise RuntimeError('DataLoader worker channel failed: %s' % (frame,))
            if frame.kind == 'booted':
                self._booted_workers += 1
                continue
            if frame.kind == 'ready':
                self._ready_workers += 1
                continue
            if frame.kind == 'error' and frame.index is None:
                _raise_worker_error(frame.decode())
            if frame.kind == 'done':
                wid = self._worker_of_req.get(frame.index)
                if wid is not None:
                    self._exhausted_workers.add(wid)
            self.pending[frame.index] = frame

    def _wait_workers_ready(self, deadline=None):
        while self._ready_workers < len(self.actors):
            remaining = 0.25 if deadline is None else min(0.25, deadline - time.monotonic())
            if remaining <= 0:
                raise RuntimeError('DataLoader timed out after %s seconds' % self.timeout)
            try:
                frame = self.results.get(timeout=remaining)
            except queue.Empty:
                dead = [(process.pid, process.poll()) for _, process in self.actors
                        if process.poll() is not None]
                if dead:
                    raise RuntimeError('DataLoader worker processes exited: %s' % (dead,))
                continue
            if isinstance(frame, tuple):
                raise RuntimeError('DataLoader worker channel failed: %s' % (frame,))
            if frame.kind == 'booted':
                self._booted_workers += 1
                continue
            if frame.kind == 'ready':
                self._ready_workers += 1
                continue
            if frame.kind == 'error' and frame.index is None:
                _raise_worker_error(frame.decode())
            if frame.kind == 'done':
                wid = self._worker_of_req.get(frame.index)
                if wid is not None:
                    self._exhausted_workers.add(wid)
            self.pending[frame.index] = frame

    def __next__(self):
        try:
            deadline = time.monotonic() + self.timeout if self.timeout else None
            if self._booted_workers < len(self.actors):
                self._wait_workers_booted(deadline=deadline)
            if self._ready_workers < len(self.actors):
                self._wait_workers_ready(deadline=deadline)
            while True:
                if self.active == 0:
                    if not self.persistent:
                        self.close()
                    raise StopIteration
                if deadline is None and self.timeout:
                    deadline = time.monotonic() + self.timeout
                while (self.current not in self.pending if self.in_order else not self.pending):
                    remaining = .25 if deadline is None else min(.25, deadline - time.monotonic())
                    if remaining <= 0:
                        raise RuntimeError('DataLoader timed out after %s seconds' % self.timeout)
                    try:
                        frame = self.results.get(timeout=remaining)
                    except queue.Empty:
                        dead = [(process.pid, process.poll()) for _, process in self.actors
                                if process.poll() is not None]
                        if dead:
                            raise RuntimeError('DataLoader worker processes exited: %s' % (dead,))
                        continue
                    if isinstance(frame, tuple):
                        raise RuntimeError('DataLoader worker channel failed: %s' % (frame,))
                    if frame.kind == 'booted':
                        self._booted_workers += 1
                        continue
                    if frame.kind == 'ready':
                        self._ready_workers += 1
                        continue
                    if frame.kind == 'error' and frame.index is None:
                        _raise_worker_error(frame.decode())
                    if frame.kind == 'done':
                        wid = self._worker_of_req.get(frame.index)
                        if wid is not None:
                            self._exhausted_workers.add(wid)
                    self.pending[frame.index] = frame
                # Dict insertion order records completion order, including
                # responses collected during worker initialization.
                request = self.current if self.in_order else next(iter(self.pending))
                frame = self.pending.pop(request)
                self._worker_of_req.pop(request, None)
                self.current += 1
                self.active -= 1
                if not self._primed:
                    self._primed = True
                if frame.kind == 'unsupported':
                    raise UnsupportedProcessBatchError('batch requires main-thread fallback')
                if frame.kind == 'done':
                    self._fill()
                    continue
                self._fill()
                if frame.kind == 'error':
                    _raise_worker_error(frame.decode())
                return decode_batch(frame.decode())
        except StopIteration:
            raise
        except BaseException:
            self.close()
            raise

    def close(self):
        if getattr(self, 'closed', True):
            return
        self.closed = True
        for channel, process in self.actors:
            try:
                channel.shutdown(socket.SHUT_RDWR)
            except OSError as error:
                swallowed('DataLoader process cleanup: channel.shutdown', error,
                          'the worker channel was already closed')
            channel.close()
            if process.poll() is None:
                process.terminate()
        for _, process in self.actors:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self.pending.clear()

    def __del__(self):
        self.close()


def _raise_worker_error(record):
    detail = 'DataLoader worker %s raised %s: %s\nWorker traceback:\n%s' % (
        record['worker_id'], record['name'], record['message'], record['traceback'])
    try:
        error_type = importlib.import_module(record['module'])
        for part in record['name'].split('.'):
            error_type = getattr(error_type, part)
        error = error_type(detail)
    except (ImportError, AttributeError, TypeError):
        raise RuntimeError(detail)
    raise error
