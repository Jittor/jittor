"""Public asynchronous host fetch handles and ordered flat-indexed storage writes.

Import from ``jittor.kernels`` (e.g. ``from jittor.kernels import fetch_async,
indexed_write_``). Provides two general-purpose serving and runtime primitives:

- ``fetch_async``: snapshot one or more ``jt.Var`` tensors and queue a
  side-stream ``jt.fetch`` into owned NumPy host buffers, returning an
  ``AsyncHostFetch`` handle with ``query()``, ``synchronize()``, ``wait()``,
  ``result()``, ``arrays()``, ``numpy()``, ``tolist()``, and lazy index views.
- ``indexed_write_``: ordered in-place flat-indexed scatter
  ``dst.reshape(-1)[indices[i]] = values[i]`` preserving ``dst``'s physical
  storage and ordering existing lazy readers before the write on both CPU and
  CUDA.
"""

import math
from threading import Event, Lock
import time

import numpy as np

from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import select_kernel

_INDEX_DTYPES = ("int32", "int64")
_VALUE_DTYPES = (
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
)


def _jt():
    import jittor as jt
    return jt


def _check_var(value, name, jt):
    if not isinstance(value, jt.Var):
        raise TypeError("%s must be a jittor.Var" % name)


def _check_timeout(timeout):
    if timeout is None:
        return None
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("timeout must be a non-negative finite float or None")
    val = float(timeout)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError("timeout must be a non-negative finite float or None")
    return val


def _maybe_load_cuda_kernels(jt):
    if jt.flags.use_cuda:
        import jittor.backends.cuda.kernels.nn.indexed_write_cuda  # noqa: F401


def _is_accelerator_var(value, jt):
    pb = getattr(value, "placement_backend", -1)
    if pb > 0:
        return True
    if pb == 0:
        return False
    return bool(jt.flags.use_cuda)


def _has_materialized_backing(value):
    """Return True if ``value`` is finished or a pure view chain over finished storage."""
    cur = value
    seen = set()
    while cur is not None:
        cid = getattr(cur, "id", None)
        key = cid if cid is not None else id(cur)
        if key in seen:
            return False
        seen.add(key)
        if bool(getattr(cur, "is_finished", False)):
            return True
        is_view = getattr(cur, "_producer_is_view", None)
        if is_view is None or not bool(is_view()):
            return False
        get_in = getattr(cur, "_input", None)
        if get_in is None:
            return False
        try:
            cur = get_in(0)
        except Exception:
            return False
    return False


def _write_storage_preserving(target, source, jt):
    """Write ``source`` into ``target``'s existing physical storage preserving lazy readers."""
    with jt.no_grad():
        if not target._copy_view_into(source):
            target._copy_into(source)


class AsyncHostArrayView(object):
    """Lazy indexed view over a single output of an :class:`AsyncHostFetch`."""

    __slots__ = ("_fetch", "_index")

    def __init__(self, fetch_handle, index):
        self._fetch = fetch_handle
        self._index = int(index)

    def synchronize(self, timeout=None):
        self._fetch.synchronize(timeout=timeout)

    def wait(self, stream=None):
        self._fetch.synchronize()

    def query(self):
        return self._fetch.query()

    def numpy(self, timeout=None):
        self._fetch.synchronize(timeout=timeout)
        return self._fetch._arrays[self._index]

    def tolist(self, timeout=None):
        return self.numpy(timeout=timeout).tolist()


class AsyncHostFetch(object):
    """Owned asynchronous host snapshot handle backed by ``jt.fetch``.

    Each source ``Var`` is isolated with a detached point-in-time clone before
    queueing ``jt.fetch``, so immediate in-place overwrites of the caller's
    source storage cannot race with either unsubmitted lazy fetches or
    side-stream accelerator copies. ``FetchOp`` releases its staging allocation
    as soon as its callback returns, so each fetched array is copied into an
    owned NumPy buffer inside the callback before readiness is signaled.

    :meth:`query` and ``synchronize(timeout=0)`` are strictly non-blocking:
    they never submit an unsubmitted lazy graph. For ``timeout > 0``,
    ``timeout`` bounds waiting for asynchronous transfer completion; when
    ``sync=False`` triggers synchronous CPU graph submission inside
    :meth:`synchronize`, execution of the host compute graph itself runs
    synchronously before transfer polling resumes.
    """

    def __init__(self, *values, timeout=120.0, sync=False, label="async host fetch"):
        jt = _jt()
        if not values:
            raise ValueError("fetch_async requires at least one jittor.Var")
        for idx, value in enumerate(values):
            _check_var(value, "values[%d]" % idx, jt)
        if not isinstance(sync, bool):
            raise TypeError("sync must be a bool")
        if not isinstance(label, str) or not label:
            raise TypeError("label must be a non-empty str")
        timeout_f = _check_timeout(timeout)

        # Isolate every input into a private detached snapshot on its own device
        # stream before queueing FetchOp so subsequent in-place mutations of the
        # caller's Vars cannot corrupt lazy fetches or race with copy_stream.
        # Materialize snapshots of already-materialized sources (including
        # zero-copy DLPack buffers and views over them) immediately without
        # triggering unrelated lazy compute graphs.
        snaps = []
        eager_snaps = []
        with jt.no_grad(), jt.flag_scope(amp_reg=0):
            for value in values:
                with _device_scope_like(value, prefer_reference=True):
                    snap = value.detach().clone()
                    snaps.append(snap)
                    if _has_materialized_backing(value):
                        eager_snaps.append(snap)
        snaps = tuple(snaps)
        if eager_snaps:
            jt.sync(eager_snaps, False, False)

        self._jt = jt
        self._count = len(snaps)
        self._ready = Event()
        self._lock = Lock()
        self._arrays = None
        self._error = None
        self._label = label
        self._timeout = timeout_f
        self._submitted = bool(sync) or (len(eager_snaps) == len(snaps))
        self._submitting = False
        self._polling = False
        self._has_accelerator = any(_is_accelerator_var(s, jt) for s in snaps)
        self._fetch_id = 0
        # Retain private snapshot Vars until the fetch callback completes.
        self._sources = snaps

        def _complete(*arrays):
            try:
                if len(arrays) != self._count:
                    raise RuntimeError(
                        "expected %d fetched arrays, got %d"
                        % (self._count, len(arrays))
                    )
                self._arrays = tuple(
                    arr if (isinstance(arr, np.ndarray) and arr.flags.owndata and arr.base is None)
                    else np.array(arr, copy=True)
                    for arr in arrays
                )
            except BaseException as error:
                self._error = error
            finally:
                self._sources = None
                self._ready.set()

        if sync:
            jt.sync(list(snaps), False, False)
        submit_now = bool(sync) or (len(eager_snaps) == len(snaps))
        create_fetch = getattr(jt.core, "_create_fetch", None)
        if create_fetch is not None:
            self._fetch_id = int(create_fetch(list(snaps), _complete, submit_now))
            self._submitted = submit_now
        else:
            get_latest_id = getattr(jt.core, "_latest_fetch_id", None)
            prev_id = int(get_latest_id()) if get_latest_id is not None else 0
            jt.fetch(*snaps, _complete)
            cur_id = int(get_latest_id()) if get_latest_id is not None else 0
            if cur_id != prev_id:
                self._fetch_id = cur_id
            if sync and not self._ready.is_set():
                self._submit_own()

    def _flush_events(self):
        jt = self._jt
        flush = getattr(jt.core, "flush_fetch_events", None)
        if flush is not None:
            flush()

    def _poll_own(self):
        jt = self._jt
        # Non-blocking lock acquisition guarantees query()/synchronize(timeout=0)
        # never block behind another thread's submission or reentrant callback.
        if not self._lock.acquire(blocking=False):
            return
        try:
            if self._ready.is_set() or self._submitting or self._polling:
                return
            self._polling = True
            fetch_id = self._fetch_id
            submitted = self._submitted
            has_acc = self._has_accelerator
        finally:
            self._lock.release()
        try:
            if fetch_id:
                complete_one = getattr(jt.core, "_complete_fetch", None)
                if complete_one is not None:
                    complete_one(fetch_id)
                    return
            if submitted and has_acc:
                self._flush_events()
        except BaseException as error:
            with self._lock:
                if self._error is None:
                    self._error = error
                self._sources = None
                self._ready.set()
        finally:
            with self._lock:
                self._polling = False

    def _retire_own(self):
        jt = self._jt
        if self._fetch_id:
            retire_one = getattr(jt.core, "_retire_fetch", None)
            if retire_one is not None:
                retire_one(self._fetch_id)

    def _submit_own(self):
        jt = self._jt
        with self._lock:
            if self._ready.is_set():
                self._submitted = True
                return
            if self._submitted or self._submitting:
                return
            self._submitting = True
            sources = self._sources
            fetch_id = self._fetch_id
        # Release lock BEFORE entering executor/native submission so concurrent
        # query()/synchronize(timeout=0) and reentrant callbacks never block or deadlock.
        did_submit = False
        try:
            if sources:
                jt.sync(list(sources), False, False)
            if fetch_id:
                submit_one = getattr(jt.core, "_submit_fetch", None)
                if submit_one is not None:
                    did_submit = bool(submit_one(fetch_id))
                else:
                    submit_ready = getattr(jt.core, "submit_ready_fetches", None)
                    if submit_ready is not None:
                        submit_ready()
                    else:
                        jt.sync_all(False)
                    did_submit = True
            else:
                submit_ready = getattr(jt.core, "submit_ready_fetches", None)
                if submit_ready is not None:
                    submit_ready()
                else:
                    jt.sync_all(False)
                did_submit = True
        except BaseException as error:
            self._retire_own()
            with self._lock:
                self._submitting = False
                if self._error is None:
                    self._error = error
                self._sources = None
                self._ready.set()
            raise
        else:
            with self._lock:
                self._submitting = False
                if did_submit or self._ready.is_set():
                    self._submitted = True

    def query(self):
        """Return True if all host snapshots have landed (strictly non-blocking)."""
        if self._ready.is_set():
            return True
        if not self._has_accelerator:
            if self._fetch_id:
                self._poll_own()
                return self._ready.is_set()
            return False
        if not self._submitted and not self._fetch_id:
            return False
        self._poll_own()
        return self._ready.is_set()

    def synchronize(self, timeout=None):
        """Wait for all host snapshots to land, raising on timeout or callback failure."""
        eff_timeout = self._timeout if timeout is None else _check_timeout(timeout)
        if not self._ready.is_set():
            if eff_timeout == 0.0:
                if not self.query():
                    raise TimeoutError("%s did not finish" % self._label)
            else:
                deadline = None if eff_timeout is None else (time.monotonic() + eff_timeout)
                while not self._ready.is_set():
                    if self._fetch_id:
                        self._poll_own()
                        if self._ready.is_set():
                            break
                    if not self._submitted:
                        # Submit only this handle's own producer subgraph so
                        # unrelated lazy fetches are never executed or waited on.
                        self._submit_own()
                    else:
                        self._poll_own()
                    if self._ready.is_set():
                        break
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            raise TimeoutError("%s did not finish" % self._label)
                        wait_s = 0.0005 if rem > 0.0005 else rem
                    else:
                        wait_s = 0.0005
                    self._ready.wait(wait_s)
        if self._error is not None:
            raise RuntimeError("%s failed" % self._label) from self._error

    def wait(self, stream=None):
        """Event-compatible alias for :meth:`synchronize`."""
        self.synchronize()

    def arrays(self, timeout=None):
        """Synchronize and return the tuple of owned NumPy snapshots."""
        self.synchronize(timeout=timeout)
        return self._arrays

    def result(self, timeout=None):
        """Synchronize and return one NumPy array (single input) or a tuple (multi-input)."""
        arrs = self.arrays(timeout=timeout)
        if self._count == 1:
            return arrs[0]
        return arrs

    def numpy(self, timeout=None):
        """Synchronize and return the single owned NumPy snapshot."""
        if self._count != 1:
            raise ValueError(
                "numpy() requires a single-Var fetch handle; use arrays() or handle[i].numpy()"
            )
        return self.arrays(timeout=timeout)[0]

    def tolist(self, timeout=None):
        """Synchronize and convert snapshot(s) to Python lists."""
        arrs = self.arrays(timeout=timeout)
        if self._count == 1:
            return arrs[0].tolist()
        return [arr.tolist() for arr in arrs]

    def __len__(self):
        return self._count

    def __getitem__(self, index):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("index must be an int")
        norm = index + self._count if index < 0 else index
        if norm < 0 or norm >= self._count:
            raise IndexError("fetch index %d out of range for %d values" % (index, self._count))
        return AsyncHostArrayView(self, norm)


def fetch_async(*values, timeout=120.0, sync=False, label="async host fetch"):
    """Queue an asynchronous side-stream host snapshot of one or more ``jt.Var`` tensors."""
    return AsyncHostFetch(*values, timeout=timeout, sync=sync, label=label)


def indexed_write_(dst, indices, values, *, check_bounds=False):
    """In-place ordered flat-indexed scatter ``dst.reshape(-1)[indices[i]] = values[i]``.

    Preserves ``dst``'s existing physical storage allocation and orders any
    existing lazy readers of ``dst`` before the write on both CPU and CUDA.
    Duplicate indices follow deterministic last-occurrence-wins semantics on
    both CPU and CUDA. Destinations requiring gradients must be written inside
    ``jt.no_grad()``, which preserves the caller's ``requires_grad`` policy.

    Parameters
    ----------
    dst : jt.Var
        Destination tensor of any rank with a supported scalar dtype.
    indices : jt.Var
        1D ``int32`` or ``int64`` flat element indices into ``dst.reshape(-1)``.
        When ``check_bounds=False``, out-of-range indices are ignored. When
        ``check_bounds=True``, any index outside ``[0, dst.numel())`` raises
        ``ValueError`` before ``dst`` is modified.
    values : jt.Var
        1D tensor matching ``indices.shape`` and ``dst.dtype``.
    check_bounds : bool, default False
        Validate all indices are in ``[0, dst.numel())`` before writing.
    """
    jt = _jt()
    _check_var(dst, "dst", jt)
    _check_var(indices, "indices", jt)
    _check_var(values, "values", jt)
    if not isinstance(check_bounds, bool):
        raise TypeError("check_bounds must be a bool")
    if not jt.flags.no_grad and bool(dst.requires_grad):
        raise RuntimeError(
            "indexed_write_ does not support destinations requiring gradients "
            "outside jt.no_grad()"
        )

    dst_dtype = _dtype_name(dst.dtype)
    val_dtype = _dtype_name(values.dtype)
    idx_dtype = _dtype_name(indices.dtype)
    if dst_dtype not in _VALUE_DTYPES:
        raise ValueError("dst dtype %s is not supported by indexed_write_" % dst_dtype)
    if val_dtype != dst_dtype:
        raise ValueError(
            "values dtype %s must match dst dtype %s" % (val_dtype, dst_dtype)
        )
    if idx_dtype not in _INDEX_DTYPES:
        raise ValueError("indices dtype must be int32 or int64, got %s" % idx_dtype)

    idx_shape = tuple(int(s) for s in indices.shape)
    val_shape = tuple(int(s) for s in values.shape)
    if len(idx_shape) != 1:
        raise ValueError("indices must be 1D, got shape %r" % (idx_shape,))
    if len(val_shape) != 1 or val_shape != idx_shape:
        raise ValueError(
            "values must be 1D matching indices shape %r, got %r"
            % (idx_shape, val_shape)
        )

    n = idx_shape[0]
    dst_shape = tuple(int(s) for s in dst.shape)
    dst_numel = 1
    for dim in dst_shape:
        dst_numel *= dim

    host_idx = None
    if check_bounds and n > 0:
        idx_v = indices.detach().int64()
        idx_v.sync(False, False)
        host_idx = np.ascontiguousarray(idx_v.numpy(), dtype=np.int64)
        if dst_numel == 0 or bool(np.any(host_idx < 0)) or bool(np.any(host_idx >= dst_numel)):
            raise ValueError(
                "indices contain out-of-range entries for dst with %d elements" % dst_numel
            )

    if n == 0 or dst_numel == 0:
        return dst

    _maybe_load_cuda_kernels(jt)
    kernel = select_kernel("kernels.indexed_write_cuda", dst, indices, values)
    if kernel is not None:
        res = kernel(dst, indices, values)
        if res is not None:
            return res

    # Portable CPU / non-contiguous-view fallback: copy only dst and values
    # without calling global sync_all (so unrelated pending/failed graphs and
    # unrelated fetch callbacks are never triggered). `_write_storage_preserving`
    # relies on C++ `order_after_readers` to order any lazy or zero-copy DLPack
    # alias readers of dst before mutating dst's physical storage.
    with _device_scope_like(dst, prefer_reference=True), jt.flag_scope(amp_reg=0):
        if host_idx is None:
            idx_v = indices.detach().int64()
            idx_v.sync(False, False)
            host_idx = np.ascontiguousarray(idx_v.numpy(), dtype=np.int64)

        valid = (host_idx >= 0) & (host_idx < dst_numel)
        if bool(np.any(valid)):
            # 1. Preserve pending readers and any related fetch callbacks of dst
            #    (and its storage aliases) FIRST so lazy values derived from dst
            #    capture pre-write bytes before any reentrant write runs.
            preserve_readers = getattr(jt.core, "_preserve_step_readers", None)
            if preserve_readers is not None:
                for _ in range(16):
                    if int(preserve_readers([dst])) <= 0:
                        break
            # 2. Materialize val_snap alone before constructing dst_buf so any
            #    jt.fetch(values, cb) that re-entrantly writes dst runs cleanly
            #    without an in-flight outer sync batch holding dst_buf.
            val_snap = values.detach().clone()
            val_snap.sync(False, False)
            # 3. Re-preserve any readers queued by callbacks fired in step 2.
            if preserve_readers is not None:
                for _ in range(16):
                    if int(preserve_readers([dst])) <= 0:
                        break
            # 4. Snapshot dst after all readers and value callbacks have settled.
            dst_buf = dst.detach().clone()
            dst_buf.sync(False, False)
            flat_buf = dst_buf.reshape((dst_numel,))
            if dst_dtype == "bfloat16":
                # Keep exact BF16 bits through Jittor slicing / setitem without FP32 round-trip,
                # deduplicating valid indices with deterministic last-occurrence-wins semantics.
                valid_pos = np.nonzero(valid)[0]
                valid_idx = host_idx[valid_pos]
                _, rev_first = np.unique(valid_idx[::-1], return_index=True)
                keep = valid_pos.size - 1 - rev_first
                v_idx = jt.array(valid_idx[keep].astype(np.int64), dtype="int64").stop_grad()
                v_pos = jt.array(valid_pos[keep].astype(np.int64), dtype="int64").stop_grad()
                flat_buf[v_idx] = val_snap[v_pos]
                dst_updated = flat_buf.reshape(dst_shape)
            else:
                dst_np = np.array(dst_buf.numpy(), copy=True).reshape((dst_numel,))
                val_np = np.asarray(val_snap.numpy()).reshape((n,))
                dst_np[host_idx[valid]] = val_np[valid]
                dst_updated = jt.array(dst_np.reshape(dst_shape), dtype=dst_dtype).stop_grad()
            _write_storage_preserving(dst, dst_updated, jt)
    return dst


__all__ = [
    "AsyncHostArrayView",
    "AsyncHostFetch",
    "fetch_async",
    "indexed_write_",
]
