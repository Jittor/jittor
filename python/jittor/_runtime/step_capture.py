"""Re-run a whole step -- forward, backward, optimizer update -- from its graph.

`graph_replay` does this for an inference module: the module is a function of
its inputs and parameters, and nothing it does outlives the call. A training
step is not like that. It *updates state* -- parameters, optimizer moments,
norm statistics -- and it runs Python that keeps its own books: the
optimizer's step count, the learning rate a scheduler set. A replay has to
reproduce both, without knowing which modules and optimizers the step touched.

State is found by asking the holders. Everything a step updates, it updates by
rebinding a holder the caller keeps to the Var that computes the new value --
`p.update(new)`, an in-place op, a norm layer assigning its running mean. While
the step is captured the runtime records every such rebinding
(`_state_capture_begin`); the kept graph reads the state's old Var, so after
the capture each holder is pointed back at that old Var and every replay
writes the new value into it. When the update was already in place -- the
fused AdamW writes parameters and moments into their own storage -- there is
nothing to write back.

Python-side books are the components' own business, and they say so while the
step is captured:

  - `live_array(value, refresh)` is a small array the graph reads that is
    re-filled from `refresh()` before every replay -- the fused AdamW's step
    count and learning rate;
  - `on_replay(hook)` runs `hook` before every replay -- the optimizer
    advancing the step counts it reports;
  - `guard(read)` re-captures whenever `read()` stops returning what it
    returned during the capture -- a scalar some component baked into the
    graph, such as a learning rate that is not live;
  - `refuse(reason)` says the step cannot be replayed at all.

What cannot be seen is refused rather than replayed wrongly: a step that reads
a value back to the host (its Python path then depends on tensor values), or
a result that replay cannot reconstruct. Explicit CUDA captures use a
live Philox seed/counter for supported random draws, including dropout; draws
stay fresh but need not match the eager RNG stream. Exact automatic captures
refuse random draws instead.
Every refusal is decided before the captured graph runs, and the refused call
then runs as written, so the step happens exactly once either way; a read in
the middle of the step switches it to running as written on the spot.

A device recording re-issues the addresses it saw, so it is checked against
its leaves before every launch (`graph_leaves_moved`): reading a parameter
back to the host migrates it, and that step goes through the executor while a
later one records again.

Typical use::

    step = jt.capture_step(train_step)
    for batch in loader:
        loss = step(batch)

and, under the torch frontend, ``torch.compile(train_step, mode="reduce-overhead")``.
The first call of a given input signature runs as written (it creates lazily
built state, such as optimizer moments); the second is captured; later calls
replay. `stats` says what happened.
"""

import copy
import functools
import ctypes
import sys
import threading
import weakref
from contextlib import contextmanager

import numpy as np

import jittor as jt
import jittor_core as _core

from .graph_replay import (_TRACING, _ModuleBindings, _auto_inputs, _capture_barriers,
                           _compile_rebuilder, _RERECORD_LIMIT, _Unreplayable, _WorkingSet,
                           _dense, _element_size, _empty_like, _host_state, _module_vars,
                           _native_dtype, _object_ids, _training,
                           _graph_has_nondeterministic_op,
                           _input_vars, _map_inputs, _no_auto, _output_template,
                           _rebuild, _release_capture_on_gc, _signature)



def _probe_dict_version_offset():
    """Return CPython 3.11 PyDictObject.ma_version_tag byte offset if verified."""
    if (sys.implementation.name != "cpython"
            or sys.version_info[:2] != (3, 11)
            or ctypes.sizeof(ctypes.c_void_p) != 8):
        return None
    d = {"a": 1}
    off = 24
    try:
        v0 = ctypes.c_uint64.from_address(id(d) + off).value
        d["b"] = 2
        v1 = ctypes.c_uint64.from_address(id(d) + off).value
        d["a"] = 3
        v2 = ctypes.c_uint64.from_address(id(d) + off).value
        del d["b"]
        v3 = ctypes.c_uint64.from_address(id(d) + off).value
        d.clear()
        v4 = ctypes.c_uint64.from_address(id(d) + off).value
    except Exception:
        return None
    if v0 != 0 and len({v0, v1, v2, v3, v4}) == 5:
        return off
    return None


_DICT_VER_OFFSET = _probe_dict_version_offset()


def _make_fast_module_bindings_guard(bindings):
    """O(1)-per-dict fast path for _ModuleBindings.valid() with exact fallback."""
    off = _DICT_VER_OFFSET
    if off is None or bindings.custom:
        return bindings.valid
    u64 = ctypes.c_uint64.from_address
    dict_checks = []
    slow_modes = []
    for (child_ref, fast_mode, mode, expected_keys,
         _var_slots, _mod_slots, _none_slots, _other_keys) in bindings.entries:
        child = child_ref()
        if child is None:
            return bindings.valid
        if expected_keys is None or not fast_mode:
            slow_modes.append((child_ref, mode))
            if expected_keys is None:
                continue
        attrs = child.__dict__
        if type(attrs) is not dict:
            return bindings.valid
        did = id(attrs)
        dict_checks.append((child_ref, did, u64(did + off).value))
    cdict_checks = []
    list_checks = []
    kind_to_attr = {"layers": "layers", "params": "params", "_values_dict": "_values"}
    for child_ref, kind, _keys, expected_vals in bindings.containers:
        child = child_ref()
        if child is None:
            return bindings.valid
        attr = kind_to_attr.get(kind)
        if attr is not None:
            cur = child.__dict__.get(attr)
            if type(cur) is not dict:
                return bindings.valid
            did = id(cur)
            cdict_checks.append((child_ref, attr, did, u64(did + off).value))
        elif kind == "_values_list":
            list_checks.append((child_ref, expected_vals))
        else:
            return bindings.valid
    dict_checks = tuple(dict_checks)
    cdict_checks = tuple(cdict_checks)
    list_checks = tuple(list_checks)
    slow_modes = tuple(slow_modes)
    fallback = bindings.valid

    def _fast_valid(_dict_checks=dict_checks, _cdict_checks=cdict_checks,
                    _list_checks=list_checks, _slow_modes=slow_modes,
                    _u64=u64, _off=off, _fallback=fallback):
        for ref, did, dver in _dict_checks:
            child = ref()
            if child is None:
                return False
            d = child.__dict__
            if type(d) is not dict or id(d) != did or _u64(did + _off).value != dver:
                return _fallback()
        for ref, attr, did, dver in _cdict_checks:
            child = ref()
            if child is None:
                return False
            d = child.__dict__.get(attr)
            if type(d) is not dict or id(d) != did or _u64(did + _off).value != dver:
                return _fallback()
        for ref, expected_vals in _list_checks:
            child = ref()
            if child is None:
                return False
            cur = child.__dict__.get("_values")
            if not isinstance(cur, list) or len(cur) != len(expected_vals):
                return _fallback()
            for val, exp in zip(cur, expected_vals):
                if val is not exp:
                    return _fallback()
        for ref, mode in _slow_modes:
            child = ref()
            if child is None or _training(child) != mode:
                return False
        return True

    return _fast_valid


def _collect_pending_inputs(args, kwargs):
    """Collect unique unfinished Var inputs from args/kwargs with cycle protection."""
    pending = None
    seen_vars = None
    seen_containers = None
    var_cls = jt.Var

    def _visit(val):
        nonlocal pending, seen_vars, seen_containers
        if isinstance(val, var_cls):
            if not val.is_finished:
                ptr = val.var_ptr
                if seen_vars is None:
                    seen_vars = {ptr}
                    pending = [val]
                elif ptr not in seen_vars:
                    seen_vars.add(ptr)
                    pending.append(val)
        elif isinstance(val, (tuple, list)):
            cid = id(val)
            if seen_containers is None:
                seen_containers = {cid}
            elif cid in seen_containers:
                return
            else:
                seen_containers.add(cid)
            for item in val:
                _visit(item)
        elif isinstance(val, dict):
            cid = id(val)
            if seen_containers is None:
                seen_containers = {cid}
            elif cid in seen_containers:
                return
            else:
                seen_containers.add(cid)
            for item in val.values():
                _visit(item)

    for val in args:
        _visit(val)
    if kwargs:
        for val in kwargs.values():
            _visit(val)
    return pending

#: The capture in progress on this thread, or None. Captures do not nest.
_ACTIVE = None

#: Re-captures tolerated before a step is left to run as written. A capture
#: costs one eager step and a graph build; a guard that changes every call
#: would otherwise pay that forever.
_GIVE_UP_AFTER = 8


_function_pools = weakref.WeakKeyDictionary()


class _GraphPool:
    def __init__(self):
        self.handle = _core._graph_pool_create()
        self._release = weakref.finalize(self, _core._graph_pool_release, self.handle)


def _accelerator_active():
    flags = jt.flags
    # Native Flags exposes one accelerator switch. Its legacy ACL and ROCm
    # properties are deprecated aliases. Other flag providers may split them.
    if isinstance(flags, _core.Flags):
        return bool(flags.use_cuda)
    return bool(flags.use_cuda or getattr(flags, "use_acl", 0) or getattr(flags, "use_rocm", 0))


def _cuda_free_and_total_bytes():
    """Return ``(available_bytes, total_bytes)`` for the active CUDA device,
    or ``(None, None)`` when CUDA is disabled or driver telemetry is unavailable.

    ``available_bytes`` is driver-reported free VRAM plus cached-but-unused bytes
    held by Jittor's globally reusable SFRL allocators on the active device;
    private ``GraphPool`` allocators and pinned pools are excluded so private
    graph pool reservations are never miscounted as globally free VRAM.
    """
    if not jt.flags.use_cuda:
        return None, None
    dev = int(_core.current_device())
    info = _core._device_driver_mem_info(dev)
    if len(info) != 2:
        return None, None
    driver_free = max(0, int(info[0]))
    total = int(info[1])
    if total <= 0:
        return None, None
    reclaimable = max(0, int(_core._device_global_unused_memory(dev)))
    avail = max(0, min(total, driver_free + reclaimable))
    return avail, total


def _function_pool(fn):
    device = int(_core.current_device())
    try:
        devices = _function_pools.setdefault(fn, {})
    except TypeError:  # A callable without a weak reference/hash gets its own pool.
        return _GraphPool()
    reference = devices.get(device)
    pool = reference() if reference is not None else None
    if pool is None:
        pool = _GraphPool()
        devices[device] = weakref.ref(pool)
    return pool


@contextmanager
def _pool_scope(pool, allocate=False):
    if pool is None:
        yield
        return
    token = _core._graph_pool_scope_begin(pool.handle, allocate)
    try:
        yield
    finally:
        _core._graph_pool_scope_end(token)


@contextmanager
def _pool_allocations(pool):
    if pool is None:
        yield
        return
    previous = _core._graph_pool_set_allocations(True)
    try:
        yield
    finally:
        _core._graph_pool_set_allocations(previous)


def active():
    """Whether a step is being captured right now."""
    return _ACTIVE is not None


def _remember_pure_code(value):
    """Offer a backend-owned, pure CodeOp result for constant folding."""
    if _ACTIVE is not None and jt.flags.no_grad:
        _ACTIVE.pure_code.append(value._alias())
    return value


def _remember_folded_leaves(entries):
    """Register original leaf tensors whose values were packed into a capture leaf."""
    if _ACTIVE is not None and entries:
        _ACTIVE.extra_folded_leaves.extend(entries)


def _input_storage_version(value):
    if value.placement_backend > 0:
        return tuple(value._step_guarded_storage_version())
    return ()


def _guarded_read(read):
    cap = _ACTIVE
    if cap is None or cap.scalar_epoch is None:
        return None
    result = read(cap.scalar_epoch)
    if result is None:
        return None
    value, guards = result
    for source, version, snapshot in guards:
        cap.scalar_guards.setdefault(id(source), (source, version, snapshot))
    cap.used_guarded_scalar = True
    return value


def _scalar_guards_unchanged(cap):
    for source, version, snapshot in cap.scalar_guards.values():
        if snapshot is None:
            if source._step_guarded_storage_version() != version:
                return False
        elif source._saved_storage_version() != version or source.fetch_sync().tobytes() != snapshot:
            return False
    return True


def guarded_scalar(value):
    """Read a shape scalar from small pure expressions over pre-trace leaves."""
    return _guarded_read(value._step_guarded_scalar)


def guarded_array(value):
    """Read a small pure tensor as an independent copy for Python metadata."""
    return _guarded_read(value._step_guarded_array)


def guarded_predicate(value):
    """Read a pure boolean predicate over constants and pre-trace leaves."""
    result = _guarded_read(value._step_guarded_predicate)
    return None if result is None else bool(result)


def tracing():
    """Whether the code running now is being traced for a replay.

    What `torch.compiler.is_compiling()` answers under the torch frontend.
    Libraries ask it to leave out what a traced graph cannot hold -- a value
    checked on the host, as Transformers does to drop an all-ones attention
    mask -- and a capture refuses exactly that.
    """
    return _ACTIVE is not None or _TRACING[0] > 0


def live_array(value, refresh, dtype="float32"):
    """`jt.array(value)`, re-filled from `refresh()` before every replay.

    Outside a capture this is just the array.
    """
    var = jt.array(value, dtype)
    cap = _ACTIVE
    if cap is None:
        return var
    # A leaf of the captured graph, so executed now: a replay re-runs pending
    # nodes, and an array's host staging is gone after its first run.
    before = jt.flags.keep_graph
    jt.flags.keep_graph = 0
    try:
        var.sync(False, False)
    finally:
        jt.flags.keep_graph = before
    # Written only when it changed, and straight into the Var's memory: a
    # learning rate is the same from one step to the next, and building an
    # array and copying it in was most of a ResNet-50 replay's host time
    # before its graph could launch.
    last = [_snapshot_guard_value(value)]

    def refill():
        now = refresh()
        if _guard_values_equal(now, last[0]):
            return
        last[0] = _snapshot_guard_value(now)
        var._write_inplace(np.asarray(now, dtype=dtype))
    cap.prologue.append(refill)
    return var


def on_replay(hook):
    """Run `hook()` before every replay of the step being captured."""
    if _ACTIVE is not None:
        _ACTIVE.prologue.append(hook)


def validate_capture_leaves(key, hook, watched_vars=()):
    """Validate finished leaves immediately during capture and on every replay.

    Runs `hook()` right away (before any downstream custom op is constructed)
    while discounting its internal host readback from the capture's data-dependent
    readback counter, and registers `hook` to re-run after input staging on every
    subsequent replay. Any mutation of `watched_vars` inside the captured step
    refuses capture so stale pre-mutation bytes can never pass replay validation.
    """
    if _ACTIVE is None:
        hook()
        return
    if key in _ACTIVE.post_stage_check_keys:
        return
    before_keep = jt.flags.keep_graph
    before_rb = _core._host_readback_count()
    jt.flags.keep_graph = 0
    try:
        hook()
    finally:
        jt.flags.keep_graph = before_keep
        _ACTIVE.ignored_readbacks += _core._host_readback_count() - before_rb
    _ACTIVE.post_stage_check_keys.add(key)
    _ACTIVE.post_stage_checks.append(hook)
    for v in watched_vars:
        ver = (
            tuple(v._step_guarded_storage_version())
            if hasattr(v, "_step_guarded_storage_version") else ()
        )
        _ACTIVE.post_stage_watched_vars.append((v, v.var_ptr, ver))


def validate_refused_now(reason, hook):
    """Refuse capture and validate dynamic non-leaf inputs immediately."""
    refuse(reason)
    before_keep = jt.flags.keep_graph
    jt.flags.keep_graph = 0
    try:
        hook()
    finally:
        jt.flags.keep_graph = before_keep


def mark_replay_validated(key):
    """Record a validated-metadata key scoped to the active capture."""
    if _ACTIVE is not None:
        _ACTIVE.post_stage_check_keys.add(key)


def is_replay_validated(key):
    """Return whether `key` was already validated in the active capture."""
    return _ACTIVE is not None and key in _ACTIVE.post_stage_check_keys


class _PrefixChanged(Exception):
    """Unwind references to a stale kept graph before rebuilding Python."""


class _ShapePrefix:
    """Own a read-only dynamic-shape guard independently of device recording."""
    def __init__(self, handle):
        self.handle = handle
        self.release = weakref.finalize(self, _core._step_shape_prefix_release, handle)

    def seal(self):
        _core._step_shape_prefix_seal(self.handle)

    def check(self):
        return _core._step_shape_prefix_check(self.handle)


def publish_gradients(leaves):
    """Remember holders whose final public gradients a captured backward wrote."""
    if _ACTIVE is not None:
        _ACTIVE.published_gradients.extend(leaves)


def captures_gradients_of(parameters):
    """Whether this step's own backward published each parameter gradient."""
    if _ACTIVE is None:
        return False
    own = {id(p) for p in _ACTIVE.published_gradients}
    return all(id(p) in own for p in parameters)


def keep_shape_dependency(indices):
    # Some dynamic outputs are used only through their Python shape. Their
    # coordinate producers still need to run during replay preflight, before
    # optimizer hooks or graph launch, so a changed extent re-enters Python.
    if _ACTIVE is not None:
        _ACTIVE.shape_dependencies.append(indices)


def _observe_dynamic_indices(values):
    """Retain coordinate lookups whose shape Python can inspect."""
    if _ACTIVE is not None:
        if any(value.is_finished for value in values):
            refuse("the step materialized dynamic indices outside the kept graph")
            return
        _ACTIVE.shape_dependencies.extend(values)


def _snapshot_guard_value(value):
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return value
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, tuple):
        return tuple(_snapshot_guard_value(item) for item in value)
    if isinstance(value, (list, dict, set)):
        return copy.deepcopy(value)
    return value


def _same_input_containers(lhs, rhs):
    """Exact structural + identity equality across plain argument containers."""
    if type(lhs) is not type(rhs):
        return False
    if type(lhs) in (tuple, list):
        return len(lhs) == len(rhs) and all(
            _same_input_containers(a, b) for a, b in zip(lhs, rhs)
        )
    if type(lhs) is dict:
        if len(lhs) != len(rhs):
            return False
        for (lk, lv), (rk, rv) in zip(lhs.items(), rhs.items()):
            if lk != rk or type(lk) is not type(rk):
                return False
            if not _same_input_containers(lv, rv):
                return False
        return True
    return lhs is rhs


def _guards_retain_any(guards, targets):
    """Return True if any guard closure/bound/slot state references a Var in `targets`."""
    if not guards or not targets:
        return False
    import functools as _functools
    import gc as _gc
    import types as _types
    target_ids = {id(t) for t in targets}
    seen = set()
    stack = []
    for read, expected in guards:
        stack.append(read)
        stack.append(expected)
    while stack:
        obj = stack.pop()
        oid = id(obj)
        if oid in target_ids:
            return True
        if (oid in seen or obj is None
                or isinstance(obj, (bool, int, float, str, bytes, type,
                                    _types.ModuleType, _types.CodeType))):
            continue
        seen.add(oid)
        if isinstance(obj, (tuple, list, set, frozenset)):
            stack.extend(obj)
            continue
        if isinstance(obj, dict):
            stack.extend(obj.keys())
            stack.extend(obj.values())
            continue
        if isinstance(obj, _functools.partial):
            stack.append(obj.func)
            stack.append(obj.args)
            if obj.keywords:
                stack.append(obj.keywords)
            continue
        closure = getattr(obj, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    stack.append(cell.cell_contents)
                except ValueError:
                    pass
        bound_self = getattr(obj, "__self__", None)
        if bound_self is not None:
            stack.append(bound_self)
        bound_func = getattr(obj, "__func__", None)
        if bound_func is not None:
            stack.append(bound_func)
        defaults = getattr(obj, "__defaults__", None)
        if defaults:
            stack.append(defaults)
        kwdefaults = getattr(obj, "__kwdefaults__", None)
        if kwdefaults:
            stack.append(kwdefaults)
        if not isinstance(obj, jt.Var) and not hasattr(obj, "__code__"):
            od = getattr(obj, "__dict__", None)
            if isinstance(od, dict):
                stack.append(od)
            for cls in type(obj).__mro__:
                slots = cls.__dict__.get("__slots__")
                if not slots:
                    continue
                if isinstance(slots, str):
                    slots = (slots,)
                for slot in slots:
                    if slot in ("__dict__", "__weakref__"):
                        continue
                    if slot.startswith("__") and not slot.endswith("__"):
                        attr = f"_{cls.__name__.lstrip('_')}{slot}"
                    else:
                        attr = slot
                    try:
                        stack.append(getattr(obj, attr))
                    except AttributeError:
                        pass
            for ref in _gc.get_referents(obj):
                if not isinstance(ref, (type, _types.ModuleType, _types.CodeType)):
                    stack.append(ref)
    return False


def _guard_values_equal(lhs, rhs):
    if isinstance(lhs, np.ndarray) or isinstance(rhs, np.ndarray):
        return (isinstance(lhs, np.ndarray) and isinstance(rhs, np.ndarray)
                and lhs.dtype == rhs.dtype and np.array_equal(lhs, rhs))
    return lhs == rhs


def guard(read):
    """Re-capture whenever `read()` differs from its value now."""
    if _ACTIVE is not None:
        _ACTIVE.guards.append((read, _snapshot_guard_value(read())))


def live_fused_update(impl, lr, steps, indices, read_lr, frozen, found_inf=None,
                      owner=None):
    """What a fused optimizer update passes as its learning rate while captured.

    A replay does not run the optimizer, so what it would have done between
    steps is handed over instead. ``steps[i]`` for each of `indices` is the
    step count the optimizer keeps for an entry of this update, already
    advanced for this step; every replay advances them again. The kernel reads
    the step and ``read_lr()`` -- a scheduler may change the rate at any step
    -- on the device. `frozen` supplies betas, decay and epsilon. Providers
    supporting live hyperparameters read them in a seven-element header;
    other providers guard their captured values. Returns a live array, or
    `lr` itself -- and a refusal -- when `impl` cannot read one.

    `found_inf`, a gradient scaler's device flag, makes it ``[step, lr,
    found_inf]``: the kernel skips a flagged step. The replay has advanced the
    counts regardless, so the skipped steps are counted on the device, on
    `owner`, and taken off the step the kernel sees -- the bias correction of
    the step after a skip is what it would have been in eager mode.
    """
    pack = getattr(impl, 'pack_live_adam_hyperparameters', None)
    if pack is not None and found_inf is not None:
        refuse("this optimizer header does not handle a device GradScaler skip")
        return lr
    if (not getattr(impl, "accepts_live_step", False) or not indices
            or len({int(steps[i]) for i in indices}) != 1):
        refuse("this optimizer update cannot read its step count on the device")
        return lr

    uniform = getattr(steps, '_capture_steps_uniform', None)
    if uniform is not None:
        guard(lambda: uniform(indices))
    else:
        guard(lambda: len({int(steps[i]) for i in indices}) == 1)

    advance_owned = getattr(steps, '_advance_capture_steps', None)
    def advance():
        if advance_owned is not None:
            advance_owned(indices)
        else:
            for i in indices:
                steps[i] = int(steps[i]) + 1
    on_replay(advance)
    first = indices[0]
    live_hyper = bool(getattr(impl, 'accepts_live_hyperparameters', False))
    dtype = getattr(impl, "live_hyperparameter_dtype", "float32")
    if pack is not None:
        def refresh_packed():
            betas, decay, epsilon = frozen()
            return pack(float(steps[first]), float(read_lr()), betas, decay, epsilon)
        packed = live_array(refresh_packed(), refresh_packed, dtype=dtype)
        packed._step_capture_live_header = True
        return packed
    if live_hyper:
        def refresh():
            betas, decay, epsilon = frozen()
            return [float(steps[first]), float(read_lr()), 0.,
                    float(betas[0]), float(betas[1]), float(decay), float(epsilon)]
        hyper = live_array(refresh(), refresh, dtype=dtype)
    else:
        guard(frozen)
        hyper = live_array([float(steps[first]), float(read_lr())],
                           lambda: [float(steps[first]), float(read_lr())])
    if found_inf is None:
        hyper._step_capture_live_header = True
        return hyper
    skipped = getattr(owner, "_amp_skipped_steps", None)
    if skipped is None:
        skipped = jt.zeros((1,), "float32")
        _materialize(skipped)
        owner._amp_skipped_steps = skipped
    found = found_inf.float32().reshape((1,))
    parts = [hyper[:1] - skipped.cast(dtype), hyper[1:2], found.cast(dtype)]
    if live_hyper:
        parts.append(hyper[3:])
    hyper = jt.concat(parts)
    skipped.update(skipped + found)
    hyper._step_capture_live_header = True
    return hyper


def _materialize(var):
    """Execute `var` now, as a finished leaf, even inside a capture."""
    before = jt.flags.keep_graph
    jt.flags.keep_graph = 0
    try:
        var.sync(False, False)
    finally:
        jt.flags.keep_graph = before


#: Philox draws for a step being captured, one kernel per draw. A thread
#: makes one Philox4x32-10 call -- counter (block of four elements, the draw's
#: slot in this step's stretch of the stream), key the seed -- and fills four
#: elements from it, so no two draws, in one step or across steps, read the
#: same counter. It used to set up a cuRAND state per element, a skip-ahead to
#: the element's subsequence, and draw in double precision: a BERT-base
#: dropout's mask took 26 us for 3 M elements, compute-bound.
_PHILOX_PREFIX = (
    r"""
#include <hip/hip_runtime.h>
__device__ __forceinline__ uint4 jt_philox4x32_10(uint4 c, uint2 k) {
    for (int r = 0; r < 10; ++r) {
        unsigned long long p0 = 0xD2511F53ull * c.x;
        unsigned long long p1 = 0xCD9E8D57ull * c.z;
        c = make_uint4(
            unsigned(p1 >> 32) ^ c.y ^ k.x, unsigned(p1),
            unsigned(p0 >> 32) ^ c.w ^ k.y, unsigned(p0));
        k.x += 0x9E3779B9u;
        k.y += 0xBB67AE85u;
    }
    return c;
}
"""
    if getattr(jt.compiler, "has_rocm", False)
    else r"""
#include <curand_kernel.h>
#define jt_philox4x32_10 curand_Philox4x32_10
"""
)
_PHILOX = _PHILOX_PREFIX + r"""
__device__ __forceinline__ uint4 jt_capture_bits(const long long* state, long long draw,
                                                 unsigned long long block) {
    unsigned long long slot = (unsigned long long)(state[1] + draw);
    unsigned long long seed = (unsigned long long)state[0];
    return jt_philox4x32_10(
        make_uint4((unsigned)block, (unsigned)(block >> 32), (unsigned)slot, (unsigned)(slot >> 32)),
        make_uint2((unsigned)seed, (unsigned)(seed >> 32)));
}
// [0, 1) from the top 24 bits, as jt.random draws.
__device__ __forceinline__ float jt_capture_u01(unsigned bits) {
    return (bits >> 8) * (1.0f / 16777216.0f);
}
template <typename T, bool NORMAL>
__global__ void jt_step_capture_philox(T* out, long long n, const long long* state,
                                       long long draw) {
    unsigned long long block = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long i = (long long)block * 4;
    if (i >= n) return;
    uint4 r = jt_capture_bits(state, draw, block);
    unsigned bits[4] = {r.x, r.y, r.z, r.w};
    float v[4];
    if (NORMAL) {
        // Box-Muller on two pairs; the first of each pair in (0, 1].
        for (int k = 0; k < 4; k += 2) {
            float u = 1.0f - jt_capture_u01(bits[k]);
            float radius = sqrtf(-2.0f * logf(u));
            float s, c;
            sincospif(2.0f * jt_capture_u01(bits[k + 1]), &s, &c);
            v[k] = radius * c;
            v[k + 1] = radius * s;
        }
    } else {
        for (int k = 0; k < 4; k++) v[k] = jt_capture_u01(bits[k]);
    }
    for (int k = 0; k < 4 && i + k < n; k++) out[i + k] = (T)v[k];
}
// `jt_step_capture_philox<float, false>` compared with `p` in the same pass:
// the dropout keep mask, without the float32 draw written out and read back.
__global__ void jt_step_capture_keep(bool* out, long long n, const long long* state,
                                     long long draw, float p) {
    unsigned long long block = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long i = (long long)block * 4;
    if (i >= n) return;
    uint4 r = jt_capture_bits(state, draw, block);
    unsigned bits[4] = {r.x, r.y, r.z, r.w};
    for (int k = 0; k < 4 && i + k < n; k++) out[i + k] = jt_capture_u01(bits[k]) > p;
}
"""


class _StepRandom:
    """The random stream of one captured step: where it starts, how much it uses."""

    __slots__ = ("state", "draws", "base", "_seed")

    def __init__(self, seed):
        self.base = 0
        self.draws = 0
        self.state = None
        self._seed = seed

    def slot(self):
        if self.state is None:
            self.state = live_array([self._seed, 0], self._advance, "int64").stop_grad()
        draw = self.draws
        self.draws += 1
        return draw

    def _advance(self):
        # Every replay is the next stretch of the stream, as many slots long
        # as the capture used.
        self.base += self.draws
        return [self._seed, self.base]


#: The Philox kernels below compile under both CUDA and ROCm/HIP. `use_cuda` is
#: set on ACL builds as well; there a step's draws stay the runtime's own random
#: ops, which a capture refuses (`_graph_has_nondeterministic_op`), so the step
#: runs as written instead of failing to compile.
_CUDA_BUILD = bool(getattr(jt.compiler, "is_cuda", False)
                   or getattr(jt.compiler, "has_rocm", False))


def random_draw(shape, dtype, type):
    """A random Var for a step being captured on the device, or None.

    The runtime's generators are host-side: cuRAND's host API bakes the
    stream offset into the launch, so a recorded graph repeats one draw on
    every launch. A capture draws through Philox instead, reading its seed
    and position from a live array the replay advances -- as PyTorch's CUDA
    graphs do. The numbers are not the eager generator's: the same
    distribution, a different stream.
    """
    cap = _ACTIVE
    if cap is None or not _CUDA_BUILD or _exact_refuses(cap):
        return None
    if dtype not in ("float32", "float64") or type not in ("uniform", "normal"):
        return None
    if cap.random is None:
        seed = int(jt.get_seed()) * 1000003 + id(cap) % 1000003
        cap.random = _StepRandom(seed)
    draw = cap.random.slot()
    ctype = "float" if dtype == "float32" else "double"
    normal = "true" if type == "normal" else "false"
    return jt.code(
        list(shape), dtype, [cap.random.state],
        data={"draw": draw},
        cuda_header=_PHILOX,
        cuda_src=f"""
        long long n = out0->num;
        if (n) jt_step_capture_philox<{ctype}, {normal}><<<((n + 3) / 4 + 255) / 256, 256>>>(
            out0_p, n, (const long long*)in0_p, (long long)data["draw"]);
        """).stop_grad()


def random_keep(shape, p):
    """``jt.random(shape) > p`` for a step being captured on the device, or None.

    A dropout keep mask, drawn and compared in one kernel: the bits of
    `random_draw`'s uniform draw, without its float32 tensor written out and
    read back -- 8 bytes an element and a launch per dropout, 25 of them in a
    BERT-base training step.
    """
    cap = _ACTIVE
    if cap is None or not _CUDA_BUILD or _exact_refuses(cap):
        return None
    if cap.random is None:
        seed = int(jt.get_seed()) * 1000003 + id(cap) % 1000003
        cap.random = _StepRandom(seed)
    draw = cap.random.slot()
    return jt.code(
        list(shape), "bool", [cap.random.state],
        data={"draw": draw, "p": float(p)},
        cuda_header=_PHILOX,
        cuda_src="""
        long long n = out0->num;
        if (n) jt_step_capture_keep<<<((n + 3) / 4 + 255) / 256, 256>>>(
            out0_p, n, (const long long*)in0_p, (long long)data["draw"], (float)data["p"]);
        """).stop_grad()


def _reserve_live_rng_token():
    """Reserve ``(full_64bit_seed, step_token)`` directly from backend RNG state.

    Advances the backend stream counter/engine so sequential captures get
    distinct seeds while any explicit reseed (including same-value A -> A)
    resets the sequence deterministically without swallowing backend errors.
    """
    if jt.flags.use_cuda and getattr(jt.compiler, "has_acl", False):
        dev = int(_core.current_device())
        seed, step = _core._reserve_live_rng_token("acl", dev)
        return int(seed), int(step)
    seed, step = _core._reserve_live_rng_token("cpu", 0)
    if jt.flags.use_cuda:
        dev = int(_core.current_device())
        step = int(step) ^ ((dev + 1) * 0x9e3779b97f4a7c15)
    return int(seed), int(step)


def can_use_live_rng():
    """Whether an active step capture permits live device RNG draws."""
    cap = _ACTIVE
    return cap is not None and not _exact_refuses(cap)


def live_rng_slot():
    """Return ``(state_var, draw_slot)`` for an active step capture, or None.

    Accelerator backends with their own device RNG kernel (such as Ascend ACL
    dropout) can read ``[seed, base]`` from the same live ``int64[2]`` array
    that ``_StepRandom`` advances before every replay, so recorded device graphs
    produce independent draws on each step without depending on the host RNG.
    """
    cap = _ACTIVE
    if cap is None or _exact_refuses(cap):
        return None
    if cap.random is None:
        base_seed, step_tok = _reserve_live_rng_token()
        # SplitMix64 mixing preserves all 64 bits of base_seed and step_tok
        # into a non-negative int64 capture seed.
        z = (base_seed ^ (((step_tok + 1) & 0xffffffffffffffff) * 0x9e3779b97f4a7c15)) & 0xffffffffffffffff
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & 0xffffffffffffffff
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & 0xffffffffffffffff
        z = (z ^ (z >> 31)) & 0x7fffffffffffffff
        cap.random = _StepRandom(z)
    draw = cap.random.slot()
    return cap.random.state, draw


def _exact_refuses(cap):
    """Whether `cap` must not change a draw, and is refused instead.

    A capture draws through Philox, a different stream from the one the call
    would have drawn from as written. Someone who asked for the capture
    accepted that; the automatic policy has nobody's word for it.
    """
    if not cap.exact:
        return False
    if cap.refused is None:
        cap.refused = ("the call draws random numbers, which a replay would draw "
                       "from a different stream than running it as written")
    return True


def live_rate(impl, read_lr, frozen):
    """The learning rate an update passes while a step is captured.

    ``[lr]`` as a live array when `impl` reads its rate on the device
    (``accepts_live_lr``), so a scheduler's change reaches a replay; otherwise
    the number itself, guarded, so a change re-captures. `frozen` returns the
    hyperparameters baked in either way, which are guarded.
    """
    guard(frozen)
    if getattr(impl, "accepts_live_lr", False):
        return live_array([float(read_lr())], lambda: [float(read_lr())])
    guard(read_lr)
    return read_lr()


def capture_already_refused():
    """Return True when an active capture has already been refused or did a host readback."""
    cap = _ACTIVE
    if cap is None:
        return False
    if cap.refused is not None:
        return True
    start_rb = cap.start_readbacks
    if start_rb is not None and (_core._host_readback_count() - cap.ignored_readbacks) != start_rb:
        cap.refused = (
            "the step read a value back to the host, so its path depends on "
            "tensor values and cannot be replayed")
        return True
    return False


def refuse(reason):
    """The step being captured cannot be replayed; it keeps running as written."""
    if _ACTIVE is not None and _ACTIVE.refused is None:
        _ACTIVE.refused = reason


_REPLAYED_RESULT_GRADIENT = (
    "jt.grad: the loss depends on the result of a captured or replayed "
    "jt.capture_step call, which has no autograd history: its values were "
    "copied out of the recorded step, so the gradient that flows into the step "
    "would silently be dropped. Compute the gradient inside the step function, "
    "or call the step under jt.no_grad() (or with stop_grad inputs and "
    "parameters) to use its result as a constant.")

_ReplayedResult = None


def _replayed_result(value, sources):
    """``value``, a replayed step's result, as an output of ``sources`` -- what
    the step read that asks for a gradient -- whose backward raises."""
    tag = getattr(_core, "_tag_replayed_result", None)
    if tag is not None:
        return tag(value, sources)
    global _ReplayedResult
    if _ReplayedResult is None:
        class _ReplayedResult(jt.Function):
            def __init__(self, value):
                self.value = value

            def execute(self, *sources):
                return self.value

            def grad(self, *grads):
                raise RuntimeError(_REPLAYED_RESULT_GRADIENT)
    return _ReplayedResult(value)(*sources)


class _Capture:
    __slots__ = ("inputs", "host_inputs", "outputs", "template", "roots", "state",
                 "state_lists", "prologue", "guards", "policy_guards", "fast_module_modes", "leaf_ptr_guards", "signature", "refused", "random",
                 "frozen_random", "exact", "graph_bytes", "private_input_bytes",
                 "packed_bytes", "published_gradients",
                 "gradient_leaves", "differentiable_leaves", "dynamic_prefix",
                 "shape_dependencies", "pending_roots", "folded_leaves", "extra_folded_leaves",
                 "scalar_epoch", "scalar_guards",
                 "used_guarded_scalar", "short_attention", "mask_terms", "pure_unary",
                 "object_arguments", "pure_code", "constant_inputs", "start_readbacks",
                 "mutated_inputs", "non_input_leaves", "output_aliases",
                 "post_stage_checks", "post_stage_check_keys",
                 "post_stage_watched_vars", "ignored_readbacks")

    def __init__(self):
        self.prologue = []
        self.post_stage_checks = []
        self.post_stage_check_keys = set()
        self.post_stage_watched_vars = []
        self.ignored_readbacks = 0
        self.guards = []
        self.policy_guards = []
        self.fast_module_modes = ()
        self.leaf_ptr_guards = None
        self.refused = None
        self.random = None
        self.exact = False
        self.graph_bytes = 0
        self.private_input_bytes = 0
        self.packed_bytes = 0
        self.published_gradients = []
        self.gradient_leaves = []
        self.differentiable_leaves = []
        self.dynamic_prefix = None
        self.shape_dependencies = []
        self.folded_leaves = None
        self.extra_folded_leaves = []
        self.scalar_epoch = None
        self.scalar_guards = {}
        self.used_guarded_scalar = False
        self.short_attention = {}
        self.mask_terms = {}
        self.pure_unary = {}
        self.object_arguments = None
        self.pure_code = []
        self.constant_inputs = ()
        self.start_readbacks = None
        self.mutated_inputs = ()
        self.non_input_leaves = ()
        self.output_aliases = {}


def _view_storage_root_id(v):
    """Walk pending zero-copy view ops to find the underlying base Var id."""
    cur = v
    seen = set()
    while isinstance(cur, jt.Var) and not cur.is_finished:
        cid = int(cur.id)
        if cid in seen:
            break
        seen.add(cid)
        if not cur._producer_is_view():
            break
        ins = cur._inputs()
        if not ins:
            break
        cur = ins[0]
    return int(cur.id) if isinstance(cur, jt.Var) else None


def _output_span_elements(shape, strides, numel):
    if numel <= 0:
        return 0
    return 1 + sum((sz - 1) * st for sz, st in zip(shape, strides) if sz > 0)


def _plan_output_aliases(outputs):
    """Group returned outputs that share storage and plan view reconstruction.

    Returns ``(alias_map, refusal)`` where ``alias_map`` maps each dependent
    output index ``j`` to ``(owner_idx, shape, strides, rel_offset,
    requires_grad, otype)`` so ``outs[j]`` is rebuilt as a live strided view of
    ``outs[owner_idx]`` on every call. If an aliased group has observable
    overlap that cannot be reconstructed from one contiguous returned output,
    returns ``(None, reason)`` so capture is declined instead of breaking
    aliasing silently.
    """
    n = len(outputs)
    if n < 2:
        return {}, None
    roots = [_view_storage_root_id(o) for o in outputs]
    parent = list(range(n))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    has_edge = False
    for i in range(n):
        oi = outputs[i]
        ri = roots[i]
        for j in range(i + 1, n):
            oj = outputs[j]
            if (ri is not None and ri == roots[j]) or _vars_alias_storage(oi, oj):
                _union(i, j)
                has_edge = True
    if not has_edge:
        return {}, None

    groups = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    alias_map = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        meta = {}
        for idx in members:
            o = outputs[idx]
            shape = tuple(int(s) for s in o.shape)
            strides = tuple(int(s) for s in o._storage_strides())
            offset = int(o._storage_offset())
            numel = int(o.numel())
            conj = bool(o._is_conj()) if hasattr(o, "_is_conj") else False
            meta[idx] = (
                o, shape, strides, offset, numel,
                bool(o._storage_is_contiguous()), o.dtype,
                o.location(), int(o.device_id), conj,
            )

        best_owner = None
        best_owner_key = None
        best_rels = None
        for cand in members:
            (oc, _sc, _stc, off_c, numel_c, contig_c,
             dt_c, loc_c, dev_c, conj_c) = meta[cand]
            if not contig_c:
                continue
            elem_size = _element_size(dt_c)
            ptr_c = oc._mem_ptr_now if oc.is_finished else 0
            rels = {}
            ok = True
            for j in members:
                if j == cand:
                    continue
                (oj, sh_j, st_j, off_j, numel_j, _contig_j,
                 dt_j, loc_j, dev_j, conj_j) = meta[j]
                if dt_j != dt_c or loc_j != loc_c or dev_j != dev_c or conj_j != conj_c:
                    ok = False
                    break
                if any(st < 0 for st in st_j):
                    ok = False
                    break
                rel = off_j - off_c
                ptr_j = oj._mem_ptr_now if oj.is_finished else 0
                if ptr_c and ptr_j:
                    diff = ptr_j - ptr_c
                    if diff < 0 or (elem_size and diff % elem_size != 0):
                        ok = False
                        break
                    rel = diff // elem_size if elem_size else 0
                span_j = _output_span_elements(sh_j, st_j, numel_j)
                if rel < 0 or rel + span_j > numel_c:
                    ok = False
                    break
                rels[j] = (sh_j, st_j, rel, bool(oj.requires_grad), type(oj))
            if ok:
                key = (-numel_c, cand)
                if best_owner_key is None or key < best_owner_key:
                    best_owner = cand
                    best_owner_key = key
                    best_rels = rels

        if best_owner is not None:
            for j, (sh_j, st_j, rel, req_j, otype_j) in best_rels.items():
                alias_map[j] = (best_owner, sh_j, st_j, rel, req_j, otype_j)
            continue

        # No single returned output covers the group. Allow capture only if
        # every pair in the group is provably disjoint in element offsets
        # (for example, `chunk` / `split` slices); otherwise decline capture so
        # overlapping aliases are preserved eagerly.
        all_disjoint = True
        for a_pos, ia in enumerate(members):
            oa, sh_a, st_a, off_a, num_a, _, dt_a, loc_a, dev_a, _ = meta[ia]
            if any(st < 0 for st in st_a):
                all_disjoint = False
                break
            span_a = _output_span_elements(sh_a, st_a, num_a)
            for ib in members[a_pos + 1:]:
                ob, sh_b, st_b, off_b, num_b, _, dt_b, loc_b, dev_b, _ = meta[ib]
                if (dt_a != dt_b or loc_a != loc_b or dev_a != dev_b
                        or any(st < 0 for st in st_b)):
                    all_disjoint = False
                    break
                span_b = _output_span_elements(sh_b, st_b, num_b)
                if roots[ia] is None or roots[ia] != roots[ib]:
                    all_disjoint = False
                    break
                if not (off_a + span_a <= off_b or off_b + span_b <= off_a):
                    all_disjoint = False
                    break
            if not all_disjoint:
                break
        if not all_disjoint:
            return None, (
                "the step returned overlapping aliased outputs whose storage "
                "relationship cannot be reconstructed from a single output"
            )
    return alias_map, None


def _vars_alias_storage(a, b):
    """Whether two Var holders refer to the same or overlapping storage."""
    if a is b or a.var_ptr == b.var_ptr:
        return True
    ver_a = a._step_guarded_storage_version()
    ver_b = b._step_guarded_storage_version()
    if len(ver_a) >= 2 and len(ver_b) >= 2 and ver_a[1] and ver_a[1] == ver_b[1]:
        return True
    ptr_a = a._mem_ptr_now
    ptr_b = b._mem_ptr_now
    if not ptr_a or not ptr_b or a.location() != b.location():
        return False
    if a.location() == "device" and int(a.device_id) != int(b.device_id):
        return False
    size_a = a.numel() * _element_size(a.dtype)
    size_b = b.numel() * _element_size(b.dtype)
    if size_a <= 0 or size_b <= 0:
        return ptr_a == ptr_b
    return ptr_a < ptr_b + size_b and ptr_b < ptr_a + size_a


def _collect_captured_modules(fn, args, kwargs):
    """Discover `jt.Module` instances reachable from `fn` and call arguments."""
    from jittor._core.module import _walk
    roots = []
    root_ids = set()
    visited = set()
    budget = [256]

    def visit(obj, depth):
        if obj is None or budget[0] <= 0 or depth > 4:
            return
        if isinstance(obj, (bool, int, float, str, bytes, jt.Var, type)):
            return
        if isinstance(obj, weakref.ReferenceType):
            visit(obj(), depth + 1)
            return
        obj_id = id(obj)
        if obj_id in visited:
            return
        visited.add(obj_id)
        budget[0] -= 1
        if isinstance(obj, jt.Module):
            if obj_id not in root_ids:
                root_ids.add(obj_id)
                roots.append(obj)
            return
        if type(obj) in (tuple, list, set, frozenset):
            for item in obj:
                visit(item, depth + 1)
            return
        if type(obj) is dict:
            for item in obj.values():
                visit(item, depth + 1)
            return
        if isinstance(obj, functools.partial):
            visit(obj.func, depth + 1)
            visit(obj.args, depth + 1)
            visit(obj.keywords, depth + 1)
            return
        owner = getattr(obj, "__self__", None)
        if owner is not None:
            visit(owner, depth + 1)
        wrapped = getattr(obj, "__wrapped__", None)
        if wrapped is not None:
            visit(wrapped, depth + 1)
        closure = getattr(obj, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    cell_val = cell.cell_contents
                except ValueError:
                    continue
                visit(cell_val, depth + 1)
        defaults = getattr(obj, "__defaults__", None)
        if defaults:
            for val in defaults:
                visit(val, depth + 1)
        kwdefaults = getattr(obj, "__kwdefaults__", None)
        if isinstance(kwdefaults, dict):
            for val in kwdefaults.values():
                visit(val, depth + 1)
        code = getattr(obj, "__code__", None)
        fn_globals = getattr(obj, "__globals__", None)
        if code is not None and isinstance(fn_globals, dict):
            for name in code.co_names:
                if name in fn_globals:
                    val = fn_globals[name]
                    if (isinstance(val, jt.Module)
                            or type(val) in (tuple, list, dict)
                            or hasattr(val, "__code__")
                            or isinstance(val, functools.partial)):
                        visit(val, depth + 1)
        elif not callable(obj) or not hasattr(obj, "__code__"):
            attrs = getattr(obj, "__dict__", None)
            if isinstance(attrs, dict):
                for val in attrs.values():
                    if isinstance(val, jt.Module) or type(val) in (tuple, list, dict):
                        visit(val, depth + 1)

    visit(fn, 0)
    visit(args, 0)
    if kwargs:
        visit(kwargs, 0)
    if not roots:
        return (), ()
    fast_modes = []
    custom_modes = []
    seen_mods = set()
    default_is_training = jt.Module.is_training
    for root in roots:
        for _, mod in _walk(root):
            mid = id(mod)
            if mid in seen_mods:
                continue
            seen_mods.add(mid)
            if type(mod).is_training is default_is_training:
                fast_modes.append((weakref.ref(mod), bool(mod.__dict__.get("is_train", True))))
            else:
                custom_modes.append((weakref.ref(mod), _training(mod)))
    return tuple(fast_modes), tuple(custom_modes)


def _module_modes_unchanged(fast_modes, custom_modes):
    for ref, expected in fast_modes:
        mod = ref()
        if mod is None or bool(mod.__dict__.get("is_train", True)) != expected:
            return False
    for ref, expected in custom_modes:
        mod = ref()
        if mod is None or _training(mod) != expected:
            return False
    return True


def _finish_normally(roots):
    """Finish a refused trace without repeating already executed state updates."""
    pending = [r for r in roots if not r.is_finished]
    if not pending:
        return
    before = jt.flags.keep_graph
    jt.flags.keep_graph = 0
    try:
        _core._finish_step_readouts(pending)
    finally:
        jt.flags.keep_graph = before


def _adopt(holder, old):
    """Take a value given to captured state from outside the step.

    The captured graph reads `old`; the caller rebound `holder` -- a cache
    reset between two `generate()` calls, a `load_state_dict`, an EMA update
    done outside the step. When the new value has the same shape, dtype and
    gradient policy, it is copied into `old` and the holder pointed back there,
    and the capture, device recording included, stays valid. Anything else is a
    different step, and the caller re-captures.
    """
    if (tuple(holder.shape) != tuple(old.shape)
            or str(_native_dtype(holder)) != str(_native_dtype(old))
            or bool(holder.requires_grad) != bool(old.requires_grad)):
        return False
    with jt.no_grad():
        old._copy_into(holder)
        holder._update(old)
    return True


def _commit_captured_state(records):
    """Commit graph writes into the storage read by the captured step."""
    state = []
    with jt.no_grad():
        for holder, old, new in records:
            inplace = old._mem_ptr_now == new._mem_ptr_now
            if not inplace:
                old._copy_into(new, False)
            holder._update(old)
            state.append((holder, old, new, inplace))
    return state


def _unique(vars_):
    seen, result = set(), []
    for v in vars_:
        if v.var_ptr not in seen:
            seen.add(v.var_ptr)
            result.append(v)
    return result


def _write_back_in_graph(state, roots):
    """Take a captured step's write-backs into its graph, as one op.

    A replay copied every piece of state the step updates out of place into
    the buffer it lives in, one copy each: 159 for a ResNet-50 step's batch
    norm statistics and counters, each its own node of the device recording.
    `write_back` writes them all in one launch, as part of the graph, which
    then leaves nothing to copy after it. Entries it takes are marked as
    written in place.
    """
    pending = [i for i, (_, _, _, inplace) in enumerate(state) if not inplace]
    if len(pending) < 2 or not hasattr(jt, "write_back"):
        return state
    targets = [state[i][1] for i in pending]
    values = [state[i][2] for i in pending]
    # The op has a device kernel only. `device_id` does not say where a Var
    # lives -- a host Var in a CUDA build reports device 0 -- so ask the
    # allocator, through the targets: they are executed, the values may not be.
    if any(v.location() != "device" for v in targets) or any(
            not v._storage_is_contiguous() for v in targets + values):
        return state
    # Capture already committed these values. Building the batched copy
    # with the caller's flush threshold (even one op) can execute the
    # update again before the first replay has supplied a new batch.
    with jt.flag_scope(keep_graph=2, auto_flush_ops=0, async_flush_ops=0):
        written = jt.write_back(targets, values)
        written = list(written) if isinstance(written, (list, tuple)) else [written]
        for var in written:
            var._mark_kept()
    roots.extend(written)
    state = list(state)
    for i in pending:
        holder, old, new, _ = state[i]
        state[i] = (holder, old, new, True)
    return state


_DEFAULT_TRY_STAGE_CUDA_STEP_INPUTS = getattr(_core, "_try_stage_cuda_step_inputs", None)
_MAX_DIRECT_INPUT_VARIANTS = 4
_DIRECT_INPUT_MIN_BYTES = 1 << 20
_MAX_DIRECT_INPUT_TRACKED_KEYS = 64
_MAX_DIRECT_VARIANT_OUT_BYTES = 2 << 30


_UNSET = object()


def _safe_template_eq(a, b):
    """Equality check for template keys/contexts that never raises on tensor `__eq__`."""
    if a is b:
        return True
    if isinstance(a, jt.Var) or isinstance(b, jt.Var):
        return False
    try:
        return bool(a == b)
    except (TypeError, RuntimeError, ValueError):
        return False


def _detach_and_release_direct_graph(direct_out_state, graph_out, handle):
    """Detach direct outputs and release a captured graph handle (teardown-safe)."""
    try:
        if direct_out_state is not None and graph_out:
            try:
                _core._prepare_cuda_step_direct_outputs(
                    direct_out_state, graph_out, True)
            except RuntimeError:
                # Match invalidate() teardown semantics: never abort graph_release
                # or outer teardown on a runtime detach failure.
                pass
    finally:
        if handle:
            _core.graph_release(handle)


def _same_output_template(a, b):
    """Structural equality on `_output_template` trees without comparing prototype
    dict/dataclass instances (which hold tensor values and raise on `!=`)."""
    if type(a) is not tuple or type(b) is not tuple or len(a) != len(b):
        return False
    tag = a[0]
    if tag != b[0]:
        return False
    if tag == "var":
        return a[1] == b[1]
    if tag == "const":
        va, vb = a[1], b[1]
        if type(va) is not type(vb):
            return False
        if va is None or isinstance(va, (bool, int, float, str, type)):
            return va == vb
        return va is vb
    if tag in ("seq", "namedtuple"):
        return (a[1] is b[1] and len(a[2]) == len(b[2])
                and all(_same_output_template(x, y) for x, y in zip(a[2], b[2])))
    if tag in ("dict", "dataclass"):
        if type(a[1]) is not type(b[1]) or len(a[2]) != len(b[2]):
            return False
        for (ka, va), (kb, vb) in zip(a[2], b[2]):
            if not _safe_template_eq(ka, kb) or not _same_output_template(va, vb):
                return False
        return True
    if tag == "state":
        if a[1] is not b[1] or len(a[2]) != len(b[2]):
            return False
        for (ka, va), (kb, vb) in zip(a[2], b[2]):
            if ka != kb or not _same_output_template(va, vb):
                return False
        return True
    if tag == "pytree":
        return (a[1] is b[1] and type(a[2]) is type(b[2])
                and _safe_template_eq(a[2], b[2])
                and len(a[3]) == len(b[3])
                and all(_same_output_template(x, y) for x, y in zip(a[3], b[3])))
    return False


class _DirectInputVariant:
    """Captured device graph bound directly to one recurring caller input pointer set."""
    __slots__ = (
        "handle", "graph_out", "direct_out_state", "fast_replay",
        "pool", "rebuilder", "out_bytes", "in_flight", "retired", "released",
    )

    def __init__(self, handle, graph_out, direct_out_state, fast_replay,
                 pool, rebuilder, out_bytes):
        self.handle = handle
        self.graph_out = graph_out
        self.direct_out_state = direct_out_state
        self.fast_replay = fast_replay
        self.pool = pool
        self.rebuilder = rebuilder
        self.out_bytes = out_bytes
        self.in_flight = 0
        self.retired = False
        self.released = False


class StepCapture:
    """A callable that replays `fn`'s captured step. See the module docstring."""

    def __init__(self, fn, *, record=True, exact_random=False, max_retained_bytes=None,
                 _guard_external_backward=False, _module_regions=False, _record_delay=2):
        """`exact_random` refuses a step that draws random numbers rather than
        drawing them from a capture's own stream; `max_retained_bytes` bounds
        what a device recording may keep allocated (see `_record_cuda_graph`).
        """
        self._fn = fn
        self._guard_external_backward = _guard_external_backward
        self._module_regions = _module_regions
        self._regions = None
        self._exact_random = exact_random
        self._max_retained_bytes = max_retained_bytes
        self._record_delay = int(_record_delay)
        self._capture = None
        self._refused = None
        self._grad_refused = None
        self._internal_no_grad = False
        self._seen = None
        self._input_versions = ()
        self._specialize_inputs = True
        self._linear_groups = ()
        self._fp32_nn_candidates = ()
        self._gated_mlp_pairs = ()
        self._gated_fallback_scope = None
        self._recaptures = 0
        self._cap_replays = 0
        self._cuda_graph = 0
        self._pool = None
        self._graph_out = None
        self._fast_replay = None
        self._fast_replay_output_kind = -1
        self._fast_rebuilder = None
        self._fast_has_state = False
        self._fast_has_constant_inputs = False
        self._fast_expect_no_grad = True
        self._direct_variants = ()
        self._direct_variant_capsules = []
        self._direct_variant_keys = set()
        self._direct_ptr_hits = {}
        self._direct_disabled = False
        self._direct_recording = False
        self._direct_gen = 0
        self._direct_inflight = 0
        self._direct_used = False
        self._direct_mt_synced = False
        self._direct_pending_variant = None
        self._direct_lock = threading.Condition(threading.Lock())
        self._owner_thread = threading.get_ident()
        self._multi_thread = False
        self._init_cudagraph_epoch = _core._step_cudagraph_mark_epoch()
        self._direct_out_state = None
        self._graph_has_host_prefix = False
        self._graph_has_dynamic_prefix = False
        self._graph_host_prefix_bytes = 0
        self._graph_refused = None if record else "recording was turned off"
        self._graph_refused_by_budget = False
        self._record_at = 2
        self._rerecords = 0
        #: Why the last capture was thrown away, for diagnosis.
        self.last_invalidated = None
        # Reported, with `stats` and any refusal, in every `jt.profile`.
        from jittor.profiling import register_replay_source
        register_replay_source(self)
        self.stats = {"eager": 0, "captured": 0, "replayed": 0, "graph": 0}

    def __del__(self):
        _release_capture_on_gc(self)

    @property
    def refused(self):
        """Why the step is not replayed, or None."""
        if self._refused is not None:
            return self._refused
        if self._grad_refused is not None and (not jt.flags.no_grad or self._capture is None):
            return self._grad_refused
        return None

    @property
    def graph_refused(self):
        """Why replays do not launch a recorded device graph, or None."""
        return self._graph_refused

    def _call_signature(self, args, kwargs):
        signature = _signature(args, kwargs)
        if self._guard_external_backward:
            return signature, bool(jt.flags.no_grad)
        return signature

    def _eager(self, args, kwargs):
        self.stats["eager"] += 1
        with _no_auto():
            if (not self._guard_external_backward or self._refused is not None
                    or (not jt.flags.no_grad and self._grad_refused is not None)):
                if (self._regions is not None and jt.flags.no_grad and _accelerator_active()
                        and not _core._state_capture_active() and not _core.graph_capture_active()):
                    launches = self.stats["region_graph"]
                    self._regions.begin_step()
                    try:
                        with self._regions.scope():
                            result = self._fn(*args, **kwargs)
                    finally:
                        self._regions.end_step()
                    # The outer call used CUDA graphs even when its host
                    # control flow required more than one region launch.
                    if self.stats["region_graph"] != launches:
                        self.stats["graph"] += 1
                    elif self._regions.exhausted():
                        self._regions = None
                    return result
                return self._fn(*args, **kwargs)
            grad_enabled = not bool(jt.flags.no_grad)
            token = _core._begin_step_backward_probe()
            completed = False
            internal_no_grad = False
            try:
                result = self._fn(*args, **kwargs)
                completed = True
            finally:
                if completed:
                    internal_no_grad = bool(_core._step_backward_probe_is_internal_no_grad(token))
                consumed = set(_core._end_step_backward_probe(token))
                if not completed:
                    # The failed warmup cannot establish capture eligibility.
                    self._seen = None
                    self._internal_no_grad = False
            outputs = []
            try:
                _output_template(result, outputs, {}, _object_ids((args, kwargs)))
            except _Unreplayable as exc:
                self._refused = str(exc)
            has_diff_output = any(v.requires_grad and int(v.id) not in consumed for v in outputs)
            if has_diff_output:
                self._internal_no_grad = False
                self._grad_refused = (
                    "the call returns differentiable outputs for an external backward; "
                    "whole-step replay has no external autograd boundary")
            elif grad_enabled and not consumed:
                if internal_no_grad:
                    self._internal_no_grad = True
                else:
                    # Frozen or detached outputs do not establish a permanent
                    # no-autograd contract: closure parameters may be unfrozen.
                    # Refuse grad-enabled calls only so later no_grad inference
                    # calls can still capture and replay CUDA graphs.
                    self._internal_no_grad = False
                    self._grad_refused = (
                        "a grad-enabled call must complete backward for whole-step replay; "
                        "inference replay requires a no_grad scope")
            else:
                self._internal_no_grad = False
            return result

    # -- capture -------------------------------------------------------
    def _capture_now(self, args, kwargs):
        """Run the step once, capturing it. Returns (capture or None, result)."""
        # Everything that exists now becomes a leaf of the graph: a replay
        # re-runs whatever is still pending, including a leaf's own producer.
        jt.sync_all()
        # Reclaim idle warmup segments before capture allocates long-lived
        # leaves (private inputs, packed weights, published gradients) so they
        # do not pin fragmented warmup segments in the default device pool.
        if jt.flags.use_cuda:
            jt.gc()

        original_inputs = _input_vars((args, kwargs), [])
        private_input_bytes = sum(
            int(v.numel()) * _element_size(v.dtype) for v in original_inputs
        )
        grouping = (
            _make_capture_packed_linears(
                self._linear_groups, self._fp32_nn_candidates, self._max_retained_bytes,
                reserved_bytes=private_input_bytes)
            if (self._linear_groups or self._fp32_nn_candidates) else None
        )
        self._linear_groups = ()
        self._fp32_nn_candidates = ()
        if self._gated_mlp_pairs:
            from jittor.backends.cuda.kernels.cublas.gated_pack import capture_with_gated_packs
            return capture_with_gated_packs(self, grouping, args, kwargs)
        return self._capture_prepared(grouping, args, kwargs)

    def _capture_prepared(self, grouping, args, kwargs):
        global _ACTIVE
        from jittor.nn.functional._parallel_linear import parallel_linear_scope

        original_inputs = _input_vars((args, kwargs), [])
        private_input_bytes = sum(
            int(v.numel()) * _element_size(v.dtype) for v in original_inputs
        )
        effective_no_grad = bool(jt.flags.no_grad) or self._internal_no_grad
        scalar_epoch = _core._step_scalar_epoch() if effective_no_grad else None
        objects = []
        if effective_no_grad:
            _auto_inputs((args, kwargs), None, objects)
        host_state = _host_state(objects) if objects else None

        def private_copy(value):
            copy = _empty_like(value)
            copy._mark_capture_dynamic()
            with jt.no_grad():
                copy._copy_into(value)
            return copy
        private_args, private_kwargs = _map_inputs((args, kwargs), private_copy)
        private_inputs = _input_vars((private_args, private_kwargs), [])
        private_input_index = {id(v): i for i, v in enumerate(private_inputs)}

        cap = _Capture()
        cap.scalar_epoch = scalar_epoch
        cap.exact = self._exact_random
        working = _WorkingSet()
        before = jt.flags.keep_graph
        # Build the whole step before submitting it. Both automatic flush
        # paths can submit while a kept graph is being built, including a
        # module-boundary flush that falls back to running inline. Submitting
        # a partial capture can make the final sync repeat state updates.
        flush_before = jt.flags.auto_flush_ops
        async_flush_before = jt.flags.async_flush_ops
        rank_before = jt.flags.auto_compile_shapes_rank
        jt.flags.auto_flush_ops = 0
        jt.flags.async_flush_ops = 0
        try:
            _ACTIVE = cap
            _core._state_capture_begin()
            jt.flags.keep_graph = 2
            if rank_before > 4:
                jt.flags.auto_compile_shapes_rank = 4
            records = []
            outputs = []
            template = None
            readbacks = _core._host_readback_count()
            cap.start_readbacks = readbacks
            probe_token = (
                _core._begin_step_backward_probe()
                if (self._guard_external_backward and not jt.flags.no_grad) else None
            )
            cap_internal_no_grad = False
            cap_consumed = set()
            cap_grad_refused = None
            try:
                with _capture_barriers() as barriers, _no_auto(), parallel_linear_scope(grouping):
                    fn_completed = False
                    try:
                        result = self._fn(*private_args, **private_kwargs)
                        fn_completed = True
                    finally:
                        if probe_token is not None:
                            if fn_completed:
                                cap_internal_no_grad = bool(
                                    _core._step_backward_probe_is_internal_no_grad(probe_token))
                            cap_consumed = set(_core._end_step_backward_probe(probe_token))
                    try:
                        template = _output_template(result, outputs, {}, _object_ids((args, kwargs)))
                    except _Unreplayable as exc:
                        cap.refused = cap.refused or str(exc)
                    if probe_token is not None and cap.refused is None:
                        if any(v.requires_grad and int(v.id) not in cap_consumed for v in outputs):
                            cap_grad_refused = (
                                "the call returns differentiable outputs for an external backward; "
                                "whole-step replay has no external autograd boundary")
                        elif not cap_consumed and not cap_internal_no_grad:
                            cap_grad_refused = (
                                "a grad-enabled call must complete backward for whole-step replay; "
                                "inference replay requires a no_grad scope")
                    if barriers:
                        cap.refused = cap.refused or (
                            "the step contains an opaque operation: " + barriers[0])
            finally:
                try:
                    records = _core._state_capture_end()
                finally:
                    jt.flags.auto_compile_shapes_rank = rank_before
                    jt.flags.keep_graph = before
                    _ACTIVE = None
                    cap.short_attention.clear()
                    cap.mask_terms.clear()
                    cap.pure_unary.clear()
            if (_core._host_readback_count() - cap.ignored_readbacks) != readbacks:
                if (self._module_regions and (jt.flags.no_grad or cap_internal_no_grad)
                        and _accelerator_active() and _core.graph_capture_supported()):
                    from .module_replay import ModuleRegions
                    self._regions = ModuleRegions(self.stats)
                cap.refused = cap.refused or (
                    "the step read a value back to the host, so its path depends on "
                    "tensor values and cannot be replayed")
            object_tensors = []
            if objects and (host_state is None or _host_state(objects, object_tensors) != host_state):
                cap.refused = cap.refused or "the step changed or could not inspect Python argument state"

            # Dense inside the graph, since every replay copies these as raw bytes
            # (see `_dense`). Keep auto-flush disabled until `_materialize_step_readouts`
            # finishes; otherwise `jt.contiguous` on a non-contiguous output (such as
            # a channels-last conv2d view) triggers `Executor::auto_flush` with
            # `keep_graph=0` and truncates the captured graph mid-model.
            alias_map, alias_refusal = _plan_output_aliases(outputs)
            if alias_refusal is not None:
                cap.refused = cap.refused or alias_refusal
                alias_map = {}
            cap.output_aliases = alias_map
            outputs[:] = [
                o if idx in alias_map else _dense(o)
                for idx, o in enumerate(outputs)
            ]
            # An indexed write can legitimately share a strided persistent cache.
            # Densifying it would turn that in-place write into a whole-cache copy
            # on each replay.
            records = [(holder, old, new if new._same_step_storage(old) else _dense(new))
                       for holder, old, new in records]
            published = {}
            for parameter in cap.published_gradients:
                gradient = getattr(parameter, "_torch_grad", None)
                if isinstance(gradient, jt.Var):
                    published[id(gradient)] = gradient
            gradient_sources = [(holder, _core._snapshot_step_gradient(holder))
                                for holder in published.values()]
            live_outputs = (
                [o for idx, o in enumerate(outputs) if idx not in alias_map]
                if alias_map else outputs
            )
            roots = _unique([source for _, source in gradient_sources]
                            + live_outputs + [new for _, _, new in records] + cap.shape_dependencies)
            mutated_arg_records = []
            mutated_non_input_leaves = ()
            mutated_arg_aliased = False
            for holder, old, new in records:
                arg_idx = private_input_index.get(id(holder))
                if arg_idx is not None:
                    mutated_arg_records.append((arg_idx, original_inputs[arg_idx], holder, old, new))
                elif any(_vars_alias_storage(holder, caller_var)
                         for caller_var in original_inputs):
                    cap.refused = cap.refused or (
                        "the step mutated captured state that aliases a caller argument")
                    mutated_arg_aliased = True
            if mutated_arg_records:
                mutated_non_input_leaves = tuple(
                    v for v in _core._step_leaf_holders(roots)
                    if id(v) not in private_input_index
                )
                for arg_idx, caller_var, holder, old, new in mutated_arg_records:
                    if (tuple(new.shape) != tuple(old.shape)
                            or str(_native_dtype(new)) != str(_native_dtype(old))
                            or int(new.device_id) != int(old.device_id)
                            or new.placement_backend != old.placement_backend):
                        cap.refused = cap.refused or (
                            "the step changed the shape, dtype, or device of a caller argument")
                    elif caller_var._is_view() or not caller_var._storage_is_contiguous():
                        cap.refused = cap.refused or (
                            "the step mutated a view or non-contiguous caller argument")
                    elif any(j != arg_idx and _vars_alias_storage(caller_var, other)
                             for j, other in enumerate(original_inputs)):
                        cap.refused = cap.refused or (
                            "the step mutated a caller argument that aliases another argument")
                        mutated_arg_aliased = True
                    elif any(_vars_alias_storage(caller_var, leaf)
                             for leaf in mutated_non_input_leaves):
                        cap.refused = cap.refused or (
                            "the step mutated a caller argument that aliases captured state")
                        mutated_arg_aliased = True
            # Everything that can refuse is decided before the graph runs: a
            # refused step then runs exactly once, as written. Deciding after --
            # running it kept, then putting the state back and running it again --
            # took a step twice wherever an update writes storage the capture
            # cannot see: the fused SGD writes its velocities into its own inputs.
            packed_leaves = grouping.guarded_leaves() if grouping is not None else []
            if grouping is not None:
                # Clear transient 4-D reshape view caches attached to packed
                # projection outputs (`base.__dict__["_jt_packed_4d_views"]`).
                # Those cached views hold a C++ base reference back to `base`,
                # forming a cycle that Python GC cannot break; any peeled view
                # not consumed by `roots` would survive as an unkept pending
                # sink and cause a later `jt.sync_all()` to re-run the kept
                # graph under `keep_graph=0`.
                for packed_out in grouping.memo.values():
                    packed_out.__dict__.pop("_jt_packed_4d_views", None)
                grouping.memo.clear()
                grouping.slices.clear()
            if packed_leaves:
                written = {old.var_ptr for _, old, _ in records}
                if any(ptr in written or tensor.var_ptr != ptr or tensor._saved_storage_version() != version
                       for tensor, ptr, version in packed_leaves):
                    cap.refused = cap.refused or "the step writes a packed projection parameter"
            if cap.post_stage_watched_vars:
                written_holders = {id(holder) for holder, _, _ in records}
                written_ptrs = {old.var_ptr for _, old, _ in records}
                for tensor, ptr, version in cap.post_stage_watched_vars:
                    cur_ver = (
                        tuple(tensor._step_guarded_storage_version())
                        if hasattr(tensor, "_step_guarded_storage_version") else ()
                    )
                    if (id(tensor) in written_holders
                            or tensor.var_ptr != ptr
                            or tensor.var_ptr in written_ptrs
                            or ptr in written_ptrs
                            or cur_ver != version
                            or any(_vars_alias_storage(tensor, holder)
                                   or _vars_alias_storage(tensor, old)
                                   or _vars_alias_storage(tensor, new)
                                   for holder, old, new in records)):
                        cap.refused = cap.refused or (
                            "the step updates validated replay metadata in place"
                        )
                        break
            if cap.refused is None and not roots:
                cap.refused = "the step computes nothing"
            # A host-generator draw left in the graph re-runs, and so draws again,
            # on every executor replay; only a device recording would freeze it.
            cap.frozen_random = _graph_has_nondeterministic_op()
            if cap.frozen_random and cap.exact and cap.refused is None:
                cap.refused = ("the call draws random numbers, which a replay would draw "
                               "again on every run")
            if cap.used_guarded_scalar and cap.refused is None:
                if (records or gradient_sources or cap.prologue or cap.frozen_random
                        or not _scalar_guards_unchanged(cap)):
                    cap.refused = "the step baked a scalar while updating captured state"
            if cap.refused is None:
                prefix = _core._step_shape_prefix_create(roots)
                if prefix < 0:
                    cap.refused = ("dynamic output shapes require an admissible "
                                   "read-only device prefix")
                elif prefix:
                    cap.dynamic_prefix = _ShapePrefix(prefix)
            if cap.refused is not None or cap_grad_refused is not None:
                if cap.refused is not None:
                    self._refused = cap.refused
                else:
                    self._grad_refused = cap_grad_refused
                    self._internal_no_grad = False
                cap.pure_code.clear()
                if ((mutated_arg_aliased
                     or (cap_grad_refused is not None and not cap_consumed and not records))
                        and (_core._host_readback_count() - cap.ignored_readbacks) == readbacks
                        and not barriers):
                    # Private input copies separated an argument from another
                    # argument or captured leaf it aliases. Nothing ran yet:
                    # drop the speculative trace and execute eager once.
                    with jt.no_grad():
                        for holder, old, _ in records:
                            holder._update(old)
                        for root in roots:
                            if not root.is_finished:
                                root._release_kept()
                    jt.flags.async_flush_ops = async_flush_before
                    jt.flags.auto_flush_ops = flush_before
                    with _no_auto():
                        return None, self._fn(*args, **kwargs)
                _finish_normally(roots)
                if mutated_arg_records:
                    non_arg_records = [r for r in records if id(r[0]) not in private_input_index]
                    _commit_captured_state(non_arg_records)
                    for _, caller_var, _, _, new in mutated_arg_records:
                        if (not caller_var._is_view()
                                and caller_var._storage_is_contiguous()
                                and tuple(new.shape) == tuple(caller_var.shape)
                                and str(_native_dtype(new)) == str(_native_dtype(caller_var))
                                and int(new.device_id) == int(caller_var.device_id)):
                            with jt.no_grad():
                                caller_var._copy_into(new, False)
                        else:
                            caller_var.assign(new)
                else:
                    _commit_captured_state(records)
                return None, result

            # Fold pure input-independent constant subgraphs (e.g. static position
            # biases, shifted-window masks, cuDNN attention mask checks) for
            # stateless inference captures before materializing the kept graph.
            if ((bool(jt.flags.no_grad) or cap_internal_no_grad) and not records
                    and not gradient_sources and not cap.prologue
                    and not cap.frozen_random and cap.dynamic_prefix is None):
                private_ptrs = {v.var_ptr for v in private_inputs}
                guarded_leaves = [v for v in _core._step_leaf_holders(roots)
                                  if v.var_ptr not in private_ptrs and v._step_guarded_storage_version()]
                # A stable, versioned argument can feed the same constant
                # subgraphs as closure parameters. Use its private copy as the
                # leaf, and validate the caller's version before every replay.
                stable = {}
                if self._input_versions:
                    for i, (source, version) in enumerate(zip(original_inputs, self._input_versions)):
                        if version and version == _input_storage_version(source):
                            stable[i] = (private_inputs[i], version)
                changing_inputs = [v for i, v in enumerate(private_inputs) if i not in stable]
                constant_copies = [v for v, _ in stable.values()]
                folded_ids = set(_core._fold_graph_constants(
                    roots, changing_inputs, guarded_leaves + constant_copies, pure_code=cap.pure_code))
                cap.constant_inputs = tuple((i, version) for i, (v, version) in stable.items()
                                            if int(v.id) in folded_ids)
                self._input_versions = ()
                if folded_ids:
                    cap.folded_leaves = [
                        (v, v.var_ptr, v._saved_storage_version())
                        for v in guarded_leaves if int(v.id) in folded_ids
                    ]

            cap.pure_code.clear()
            if cap.extra_folded_leaves:
                packed_leaves = list(packed_leaves or ()) + cap.extra_folded_leaves
                cap.extra_folded_leaves.clear()
            if packed_leaves:
                cap.folded_leaves = (cap.folded_leaves or []) + packed_leaves
            # Folding can finish a returned intermediate while evaluating one of
            # its consumers. Treat it as a leaf of the kept batch below.
            ready_roots = {id(root) for root in roots if root.is_finished}
            # Finish pending outputs without repeating already executed updates.
            jt.flags.keep_graph = 2
            if rank_before > 4:
                jt.flags.auto_compile_shapes_rank = 4
            try:
                # A fresh detach/clone or post-update readout can still be pending
                # even when the optimizer already ran. Resolve only new work,
                # using successfully executed kept values as temporary boundaries.
                _core._materialize_step_readouts(roots, bool(gradient_sources))
            finally:
                jt.flags.auto_compile_shapes_rank = rank_before
                jt.flags.keep_graph = before
        finally:
            jt.flags.async_flush_ops = async_flush_before
            jt.flags.auto_flush_ops = flush_before

        # Point every rebound holder back at its old Var, which the graph
        # reads, and give it the new value. The step has run once, so this is
        # its update; every replay repeats it.
        #
        # Committing is part of the capture, not a normal batch: `old` is a
        # storage the backward saved, so the copy resolves those readers
        # first (`VarHolder::copy_into`) -- which is the backward, and with it
        # the forward whose activations it saved. Outside `keep_graph` that
        # batch finishes those nodes, so the replay no longer has a forward to
        # run and reuses the captured one for every later input: an SGD step
        # replayed against a new batch returned the loss of the batch it was
        # captured on, and its update used that step's gradients.
        jt.flags.keep_graph = 2
        if rank_before > 4:
            jt.flags.auto_compile_shapes_rank = 4
        try:
            state = _commit_captured_state(records)
        finally:
            jt.flags.auto_compile_shapes_rank = rank_before
            jt.flags.keep_graph = before
        with jt.no_grad():
            state = _write_back_in_graph(state, roots)

        recorded_holders = {id(holder) for holder, _, _ in records}
        if objects:
            # Keep the objects alive for their identity guard. _adopt checks
            # tensor holders whose writes belong to the capture.
            reads = [(v, v.var_ptr) for v in object_tensors if id(v) not in recorded_holders]
            cap.object_arguments = objects, host_state, reads
        with jt.no_grad():
            for holder, source in gradient_sources:
                if id(holder) not in recorded_holders:
                    # `holder` is also the optimizer's gradient slot. The
                    # source remains a replay root; only the public holder
                    # changes to an inputless view of its storage.
                    holder._update(_core._ready_step_gradient(source))

        cap.inputs = private_inputs
        if mutated_arg_records:
            cap.mutated_inputs = tuple((arg_idx, old) for arg_idx, _, _, old, _ in mutated_arg_records)
            cap.non_input_leaves = mutated_non_input_leaves
        fast_modes, custom_modes = _collect_captured_modules(self._fn, args, kwargs)
        cap.fast_module_modes = fast_modes
        if custom_modes:
            cap.guards.append((
                lambda _c=custom_modes: _module_modes_unchanged((), _c),
                True,
            ))
        # What the step reads that asks for a gradient besides its inputs --
        # a parameter, a closure tensor. Its result then has gradients a
        # replay cannot give; see `_results`.
        private = {id(v) for v in cap.inputs}
        cap.differentiable_leaves = [
            v for v in _core._step_leaf_holders(roots)
            if id(v) not in private and bool(v.requires_grad)]
        cap.host_inputs = any(int(v.device_id) < 0 for v in cap.inputs)
        cap.outputs = outputs
        cap.template = template
        cap.roots = roots
        # Keep already materialized outputs as graph leaves for address checks
        # and readout copies. Only a root with captured work can lose that work.
        cap.pending_roots = [root for root in roots if id(root) not in ready_roots]
        cap.state = state
        cap.state_lists = ([holder for holder, _, _, _ in state],
                           [old for _, old, _, _ in state])
        if self._guard_external_backward:
            leaves = _core._step_leaf_holders(roots)
            cap.gradient_leaves = (leaves, [v.var_ptr for v in leaves],
                                   [bool(v.requires_grad) for v in leaves])
        cap.signature = self._call_signature(args, kwargs)
        # What a device recording of this step would hold, including private
        # input copies and any packed/pre-transposed linear weights kept alive
        # by the capture.
        packed_bytes = grouping.used_retained_bytes() if grouping is not None else 0
        cap.private_input_bytes = private_input_bytes
        cap.packed_bytes = packed_bytes
        cap.graph_bytes = working.bytes() + private_input_bytes + packed_bytes
        if cap.dynamic_prefix is not None:
            cap.dynamic_prefix.seal()
        if cap.mutated_inputs:
            self._commit_mutated_inputs(cap, original_inputs)
        return cap, self._results(cap, outputs, (args, kwargs))

    def _results(self, cap, sources, call_inputs, allow_direct=False):
        alias_map = cap.output_aliases
        if self._cuda_graph and sources is self._graph_out:
            outs = [None] * len(cap.outputs)
            no_grad = bool(jt.flags.no_grad)
            use_direct = bool(allow_direct) and (not alias_map)
            for idx, (value, source) in enumerate(zip(cap.outputs, sources)):
                if idx in alias_map:
                    continue
                req = (not no_grad) and bool(value.requires_grad)
                out = _core._try_snapshot_cuda_step_output(source, req, use_direct and (not req))
                if out is None:
                    out = _empty_like(value)
                    with jt.no_grad():
                        out._copy_into(source, False)
                outs[idx] = out
            if alias_map:
                with jt.no_grad():
                    for idx, (owner_idx, shape, strides, rel_offset, req_grad, otype) in alias_map.items():
                        token = _core._set_tensor_frontend_type(otype)
                        try:
                            view = outs[owner_idx]._strided_view(shape, strides, rel_offset)
                        finally:
                            _core._reset_tensor_frontend_type(token)
                        if (not no_grad) and req_grad:
                            view.start_grad()
                        else:
                            view.stop_grad()
                        outs[idx] = view
            if not no_grad:
                guarded = [i for i, out in enumerate(outs) if bool(out.requires_grad)]
                if guarded:
                    extra = [v for v in _input_vars(call_inputs, []) if bool(v.requires_grad)]
                    differentiable = _unique(cap.differentiable_leaves + extra) if extra else cap.differentiable_leaves
                    if differentiable:
                        for i in guarded:
                            outs[i] = _replayed_result(outs[i], differentiable)
            return _rebuild(cap.template, outs)

        outs = [None if idx in alias_map else _empty_like(o)
                for idx, o in enumerate(cap.outputs)]
        flags = jt.flags
        no_grad = flags.no_grad
        # Only the scalar no_grad flag is changed here; the generic flag_scope
        # machinery for device transitions and dictionary flags is unnecessary.
        try:
            flags.no_grad = 1
            for out, src in zip(outs, sources):
                if out is not None:
                    out._copy_into(src, False)
            if alias_map:
                for idx, (owner_idx, shape, strides, rel_offset, req_grad, otype) in alias_map.items():
                    token = _core._set_tensor_frontend_type(otype)
                    try:
                        view = outs[owner_idx]._strided_view(shape, strides, rel_offset)
                    finally:
                        _core._reset_tensor_frontend_type(token)
                    if (not no_grad) and req_grad:
                        view.start_grad()
                    else:
                        view.stop_grad()
                    outs[idx] = view
        finally:
            flags.no_grad = no_grad
        if not no_grad:
            guarded = [i for i, out in enumerate(outs) if bool(out.requires_grad)]
            if guarded:
                extra = [v for v in _input_vars(call_inputs, []) if bool(v.requires_grad)]
                differentiable = _unique(cap.differentiable_leaves + extra) if extra else cap.differentiable_leaves
                if differentiable:
                    for i in guarded:
                        outs[i] = _replayed_result(outs[i], differentiable)
        return _rebuild(cap.template, outs)

    # -- guards --------------------------------------------------------
    def _stale(self, cap, args, kwargs):
        if _core._first_finished(cap.pending_roots) >= 0:
            return "the captured graph was finished, most likely by a read"
        if self._call_signature(args, kwargs) != cap.signature:
            return "the inputs changed shape or dtype, or the gradient mode changed"
        if cap.object_arguments is not None:
            objects, host_state, reads = cap.object_arguments
            if _host_state(objects) != host_state or any(v.var_ptr != ptr for v, ptr in reads):
                return "Python argument state changed"
        if cap.folded_leaves:
            for holder, ptr, ver in cap.folded_leaves:
                if holder.var_ptr != ptr or holder._step_guarded_storage_version() != ver:
                    return "a folded constant leaf was replaced or mutated"
        if cap.post_stage_watched_vars:
            for holder, ptr, _ in cap.post_stage_watched_vars:
                if holder.var_ptr != ptr:
                    return "validated replay metadata was rebound"
        if not _scalar_guards_unchanged(cap):
            return "a scalar dependency was replaced or mutated"
        # Adopt rebound state holders (e.g. a StaticCache reset/prefill between
        # generate() calls) BEFORE checking leaf var_ptrs: _adopt restores each
        # state holder back to its captured `old` Var when shape, dtype and
        # gradient policy still match.
        holders, olds = cap.state_lists
        if holders:
            start = 0
            while True:
                rebound = _core._first_rebound(
                    holders if start == 0 else holders[start:],
                    olds if start == 0 else olds[start:])
                if rebound < 0:
                    break
                index = start + rebound
                if not _adopt(holders[index], olds[index]):
                    return "state the step updates was replaced from outside it"
                start = index + 1
        if cap.gradient_leaves and _core._first_changed_step_leaf(*cap.gradient_leaves) >= 0:
            return "a captured leaf was rebound or changed its gradient policy"
        if cap.leaf_ptr_guards:
            for holder, ptr in cap.leaf_ptr_guards:
                if holder.var_ptr != ptr:
                    return "a value the step baked in has changed"
        if cap.mutated_inputs:
            given = _input_vars((args, kwargs), [])
            for arg_idx, _ in cap.mutated_inputs:
                caller_var = given[arg_idx]
                if caller_var._is_view() or not caller_var._storage_is_contiguous():
                    return "a mutated caller argument is a view or non-contiguous"
                if any(j != arg_idx and _vars_alias_storage(caller_var, other)
                       for j, other in enumerate(given)):
                    return "a mutated caller argument aliases another argument"
                if any(_vars_alias_storage(caller_var, leaf) for leaf in cap.non_input_leaves):
                    return "a mutated caller argument aliases captured state"
        if cap.fast_module_modes and not _module_modes_unchanged(cap.fast_module_modes, ()):
            return "a value the step baked in has changed"
        for read, value in cap.guards:
            if read() != value:
                return "a value the step baked in has changed"
        return None

    # -- replay --------------------------------------------------------
    def _commit_mutated_inputs(self, cap, given):
        with jt.no_grad():
            for arg_idx, updated in cap.mutated_inputs:
                given[arg_idx]._copy_into(updated, False)

    def _write_back(self, cap):
        if not cap.state:
            return
        with jt.no_grad():
            for _, old, new, inplace in cap.state:
                if not inplace:
                    old._copy_into(new, False)

    def _refuse_if_over_budget(self, cap):
        limit = self._max_retained_bytes
        if limit and cap.graph_bytes > limit:
            # Replays through the executor free as they go; a recording or
            # private graph pool would keep it alive for the capture's lifetime.
            self._pool = None
            if self._graph_refused is None:
                self._graph_refused = (
                    "a recording would keep %.1f MiB alive, over the %.1f MiB allowed"
                    % (cap.graph_bytes / 2**20, limit / 2**20))
                self._graph_refused_by_budget = True
            return True
        return False

    def _record_cuda_graph(self, cap):
        """Record one replay -- the step and its write-backs -- as a device graph."""
        limit = self._max_retained_bytes
        if self._refuse_if_over_budget(cap):
            return
        if not _core.graph_capture_supported():
            self._graph_refused = "this build cannot record device graphs"
            return
        host = _core.graph_host_work(cap.roots)
        prefix_bytes = _core.graph_host_prefix_bytes(cap.roots, True) if host else 0
        if host and prefix_bytes < 0:
            self._graph_refused = ("part of the step runs on the host (%s), which a "
                                   "recording would drop without an admissible prefix" % host)
            return
        if host and limit and cap.graph_bytes + prefix_bytes > limit:
            self._graph_refused = (
                "a recording with its host prefix would keep %.1f MiB alive, "
                "over the %.1f MiB allowed" %
                ((cap.graph_bytes + prefix_bytes) / 2**20, limit / 2**20))
            self._graph_refused_by_budget = True
            return
        if cap.frozen_random:
            self._graph_refused = ("the step draws from the host generator, which a "
                                   "recording would repeat")
            return
        # Caller readouts must finish before capture begins: recording their
        # snapshots would repeat the copy on every later graph launch.
        if cap.state_lists[1]:
            before = jt.flags.keep_graph
            jt.flags.keep_graph = 0
            try:
                _core._preserve_step_readers(cap.state_lists[1])
            finally:
                jt.flags.keep_graph = before
        out_ids = {id(o) for o in cap.outputs}
        protected_base = (
            list(cap.inputs)
            + list(cap.state_lists[0])
            + list(cap.state_lists[1])
            + ([h for h, _, _ in cap.folded_leaves] if cap.folded_leaves else [])
            + [r for r in cap.roots if id(r) not in out_ids]
        )
        host_boundary_ids = (
            frozenset(_core.graph_host_prefix_boundary_ids(cap.roots, True))
            if host else ()
        )
        alias_map = cap.output_aliases
        alias_owners = {entry[0] for entry in alias_map.values()} if alias_map else ()
        direct_ptrs = []
        outs = []
        for idx, o in enumerate(cap.outputs):
            if idx in alias_map:
                direct_ptrs.append(-1)
                outs.append(None)
                continue
            if int(o.id) in host_boundary_ids or idx in alias_owners:
                ptr = 0
            else:
                prot = protected_base + [
                    other for j, other in enumerate(cap.outputs)
                    if j != idx and j not in alias_map
                ]
                ptr = _core._cuda_graph_direct_output_ptr(o, prot)
            direct_ptrs.append(ptr)
            outs.append(None if ptr else _empty_like(o))
        before = jt.flags.keep_graph
        rank_before = jt.flags.auto_compile_shapes_rank
        jt.flags.keep_graph = 2
        if rank_before > 4:
            jt.flags.auto_compile_shapes_rank = 4
        handle = 0
        direct_moved = False
        try:
            with _pool_scope(self._pool, allocate=True):
                began = (_core.graph_capture_begin_host_prefix(cap.roots, True) if host
                         else _core.graph_capture_begin())
                if not began:
                    self._graph_refused = "the device refused to start recording"
                    return
                try:
                    jt.sync(cap.roots, False, False)
                    self._write_back(cap)
                    with jt.no_grad():
                        for out, src, ptr in zip(outs, cap.outputs, direct_ptrs):
                            if ptr < 0:
                                continue
                            if ptr > 0:
                                if _core._cuda_graph_direct_output_ptr(src, None) != ptr:
                                    direct_moved = True
                                    break
                            else:
                                out._copy_into(src, False)
                finally:
                    handle = _core.graph_capture_end()
        except Exception as exc:            # a capture poisons its stream
            self._graph_refused = f"recording raised {type(exc).__name__}: {exc}"
            if handle:
                _core.graph_release(handle)
            return
        finally:
            jt.flags.auto_compile_shapes_rank = rank_before
            jt.flags.keep_graph = before
        if not handle:
            refusal = _core.graph_capture_refusal()
            if refusal.startswith("retryable: "):
                # Work done once per key (a library plan built on a miss)
                # cannot be recorded; the replay that follows does it, so
                # a later recording of the same step finds it done.
                self._rerecords += 1
                if self._rerecords < _RERECORD_LIMIT:
                    self._record_at = self.stats["replayed"] + 2
                    return
                refusal = refusal[len("retryable: "):]
            self._graph_refused = refusal or "the recording contained no device work"
            return
        if direct_moved:
            if handle:
                _core.graph_release(handle)
            self._graph_refused = "direct graph output moved during recording"
            return
        for idx, (src, ptr) in enumerate(zip(cap.outputs, direct_ptrs)):
            if ptr > 0:
                ready = _core._make_ready_cuda_graph_output(src)
                if ready is None:
                    _core.graph_release(handle)
                    self._graph_refused = "direct graph output could not be aliased"
                    return
                outs[idx] = ready
        self._cuda_graph = handle
        self._graph_has_host_prefix = bool(host)
        self._graph_has_dynamic_prefix = _core.graph_has_dynamic_prefix(handle)
        self._graph_host_prefix_bytes = prefix_bytes if host else 0
        self._graph_out = outs
        self._direct_out_state = (
            None if alias_map else _core._create_cuda_step_direct_out_state(
                outs, self._init_cudagraph_epoch)
        )
        _core.graph_bind_leaves(handle, cap.roots)

    def _replay(self, cap, args, kwargs):
        if (self._refuse_if_over_budget(cap) or cap.frozen_random
                or self._graph_refused is not None):
            self._pool = None
        elif (self._pool is None and _accelerator_active()
                and _core.graph_capture_supported()):
            # Eager warmup and capture allocated scratch in the default device
            # pool; reclaim its idle cached segments before entering a private
            # graph pool (C++ graph_pool_create skips gc_all() when reusing a
            # previously retired pool).
            jt.gc()
            self._pool = _function_pool(self._fn)
        if self._pool is None:
            return self._replay_in_pool(cap, args, kwargs)
        with _pool_scope(self._pool):
            return self._replay_in_pool(cap, args, kwargs)

    def _replay_in_pool(self, cap, args, kwargs):
        if cap.host_inputs and (self._cuda_graph or cap.dynamic_prefix is not None):
            # Finish the previous launch before preflight or a replay hook
            # writes host staging that its asynchronous H2D may still read.
            _core.graph_wait()
        # One positional tensor is already in flattening order and cannot
        # have duplicate holders. All other calls retain the recursive walk.
        if not kwargs and len(args) == 1 and isinstance(args[0], jt.Var):
            given = args
        else:
            given = _input_vars((args, kwargs), [])
        # Resolve feeds that may read the preceding replay before entering
        # keep_graph or copying into the captured input slots.
        pending = [value for value in given if not value.is_finished]
        if pending:
            jt.sync(pending, False, False)
        dynamic_prefix = cap.dynamic_prefix is not None
        skip_dynamic_preflight = (
            dynamic_prefix
            and not cap.prologue
            and not cap.state_lists[1]
            and bool(self._cuda_graph)
            and self._graph_has_host_prefix
            and not _core.graph_leaves_moved(self._cuda_graph)
        )
        _ptds_get = getattr(_core, "_cuda_user_stream_get_current", None)
        _ptds_enter = getattr(_core, "_cuda_legacy_ptds_enter", None)
        _ptds_leave = getattr(_core, "_cuda_legacy_ptds_leave", None)
        ptds_dev = -1
        if self._cuda_graph and _ptds_get is not None and _ptds_enter is not None:
            cur_dev = int(jt.current_device())
            if cur_dev >= 0 and _ptds_get(cur_dev):
                ptds_dev = cur_dev
        if dynamic_prefix and not skip_dynamic_preflight:
            # Dynamic extents must be checked before prologue hooks advance
            # optimizer counters or the RNG. Prefix work is read-only; an
            # incompatible extent therefore still permits exactly one eager
            # step on the original inputs and current training state.
            preflight_ptds = bool(_ptds_enter(ptds_dev)) if ptds_dev >= 0 else False
            try:
                with jt.no_grad(), jt.flag_scope(keep_graph=2):
                    staged = (self._cuda_graph and not cap.host_inputs
                              and _core._try_stage_cuda_step_inputs(cap.inputs, given, True))
                    if not staged:
                        for captured, src in zip(cap.inputs, given):
                            captured._copy_into(src)
                valid = (_core.graph_prepare_host_prefix(self._cuda_graph, True)
                         if self._cuda_graph else cap.dynamic_prefix.check())
            finally:
                if preflight_ptds:
                    _ptds_leave(ptds_dev)
            if not valid:
                raise _PrefixChanged
        for hook in cap.prologue:
            hook()
        # The copies into the captured leaves are part of the kept graph's
        # lifetime, not work the caller asked for. Outside `keep_graph` the
        # executor treats them as an ordinary batch and frees what it thinks
        # is dead behind them -- including the captured intermediate that the
        # replay is about to read. A failed replay then returned the value
        # that intermediate was captured with (a cast+scalar-multiply step
        # kept answering with the first feed's query), while intermediates
        # that happened to survive made the same step look correct. Retain
        # the graph from the first copy through the replay and its outputs.
        before = jt.flags.keep_graph
        jt.flags.keep_graph = 2
        ran = False
        replay_ptds = False
        try:
            # A graph built after the capture -- an unrelated forward from a
            # parameter, left pending -- saves activations whose inputs are
            # the storages this replay is about to write. Its readers did not
            # exist when the captured write-back ordered itself, and a kept
            # graph does not rebuild edges, so run them against the
            # forward-time bytes first. Held no-grad clones/readouts need the
            # same protection. This batch is not part of the kept
            # graph: its finished values are what that backward will read, so
            # their memory must be retained as an ordinary batch retains it
            # (`keep_graph=2` would free it after the batch, and the backward
            # would recompute the reader from the value the replay then wrote).
            if cap.state_lists[1]:
                outer_keep = jt.flags.keep_graph
                jt.flags.keep_graph = 0
                try:
                    preserved = _core._preserve_step_readers(cap.state_lists[1])
                finally:
                    jt.flags.keep_graph = outer_keep
                if preserved:
                    self.stats["preserved"] = self.stats.get("preserved", 0) + 1
            if ptds_dev >= 0 and self._cuda_graph:
                replay_ptds = bool(_ptds_enter(ptds_dev))
            if not dynamic_prefix or skip_dynamic_preflight:
                # Dynamic replay without prologue hooks stages inputs here so
                # graph_launch_host_prefix evaluates the dynamic prefix once.
                no_grad = jt.flags.no_grad
                try:
                    jt.flags.no_grad = 1
                    staged = (self._cuda_graph
                              and (not self._graph_has_host_prefix or skip_dynamic_preflight)
                              and not cap.host_inputs
                              and _core._try_stage_cuda_step_inputs(cap.inputs, given, True))
                    if not staged:
                        for target, source in zip(cap.inputs, given):
                            target._copy_into(source)
                finally:
                    jt.flags.no_grad = no_grad
            if cap.post_stage_checks:
                for check in cap.post_stage_checks:
                    check()
            if self._cuda_graph and not _core.graph_leaves_moved(self._cuda_graph):
                allow_direct = False
                if self._direct_out_state is not None and self._graph_out:
                    if replay_ptds:
                        _core._prepare_cuda_step_direct_outputs(
                            self._direct_out_state, self._graph_out, True)
                    else:
                        allow_direct = bool(_core._prepare_cuda_step_direct_outputs(
                            self._direct_out_state, self._graph_out, False))
                if self._graph_has_host_prefix:
                    # The pool scope above already orders shared temporary
                    # storage. Recompute the CPU prefix/H2D before each launch;
                    # false means a boundary moved and no device step ran.
                    recorded = _core.graph_launch_host_prefix(self._cuda_graph)
                    if not recorded and dynamic_prefix:
                        if skip_dynamic_preflight:
                            if not _core.graph_leaves_moved(self._cuda_graph):
                                raise _PrefixChanged
                        else:
                            # A user hook changed a previously admitted boundary.
                            # Retrying Python now would advance its counters twice.
                            self.invalidate()
                            raise RuntimeError("a replay hook changed the dynamic prefix; "
                                               "the training step was not launched")
                else:
                    _core.graph_launch(self._cuda_graph)
                    recorded = True
                if recorded:
                    self.stats["graph"] += 1
                    result = self._results(
                        cap, self._graph_out, (args, kwargs), allow_direct=allow_direct)
                    ran = True
                    return result
            if replay_ptds:
                _ptds_leave(ptds_dev)
                replay_ptds = False
            if self._cuda_graph:
                # A leaf the recording reads has moved -- a parameter read back
                # to the host migrates -- so its addresses are stale; this step
                # goes through the executor and a later one records again.
                if self._direct_out_state is not None and self._graph_out:
                    _core._prepare_cuda_step_direct_outputs(
                        self._direct_out_state, self._graph_out, True)
                _core.graph_release(self._cuda_graph)
                self._fast_replay = None
                self._fast_replay_output_kind = -1
                self._fast_rebuilder = None
                self._cuda_graph = 0
                self._graph_out = None
                self._direct_out_state = None
                self._retire_direct_variants()
                self._graph_has_host_prefix = False
                self._graph_has_dynamic_prefix = False
                self._graph_host_prefix_bytes = 0
                self._rerecords += 1
                if self._rerecords >= _RERECORD_LIMIT:
                    self._graph_refused = "the leaves a recording reads kept moving"
                else:
                    self._record_at = self.stats["replayed"] + 2
            if dynamic_prefix and cap.prologue and not cap.dynamic_prefix.check():
                # The executor path needs the same post-hook shape check as
                # graph_launch_host_prefix, before any kept update executes.
                self.invalidate()
                raise RuntimeError("a replay hook changed the dynamic prefix; "
                                   "the training step was not launched")
            rank_before = jt.flags.auto_compile_shapes_rank
            if rank_before > 4:
                jt.flags.auto_compile_shapes_rank = 4
            try:
                if self._pool is None:
                    jt.sync(cap.roots, False, False)
                    self._write_back(cap)
                else:
                    with _pool_allocations(self._pool):
                        jt.sync(cap.roots, False, False)
                        self._write_back(cap)
            finally:
                jt.flags.auto_compile_shapes_rank = rank_before
            result = self._results(cap, cap.outputs, (args, kwargs))
            ran = True
            return result
        finally:
            jt.flags.keep_graph = before
            if ran and cap.mutated_inputs:
                self._commit_mutated_inputs(cap, given)
            if replay_ptds:
                _ptds_leave(ptds_dev)

    def _build_fast_replay(self, cap, args, kwargs):
        self._fast_replay = None
        self._fast_replay_output_kind = -1
        self._fast_rebuilder = None
        self._fast_has_state = False
        self._fast_has_constant_inputs = False
        if cap.output_aliases:
            self._direct_disabled = True
            return
        if (not self._cuda_graph or self._graph_out is None
                or self._graph_has_host_prefix or cap.host_inputs
                or cap.dynamic_prefix is not None
                or cap.mutated_inputs
                or cap.post_stage_checks):
            return
        builder = getattr(_core, "_build_fast_cuda_step_replay", None)
        if builder is None:
            return
        scalar_guards_arg = None
        if cap.scalar_guards:
            scalar_guards_arg = []
            for source, version, snapshot in cap.scalar_guards.values():
                if snapshot is not None:
                    return
                scalar_guards_arg.append((source, version))
        obj_args_arg = None
        if cap.object_arguments is not None:
            objects, _, reads = cap.object_arguments
            obj_args_arg = (objects, reads if reads else None)
        leaf_ptr_guards_arg = cap.leaf_ptr_guards if cap.leaf_ptr_guards else None
        template = cap.template
        n_outs = len(self._graph_out)
        if template == ("var", 0) and n_outs == 1:
            output_kind = 0
        elif (isinstance(template, tuple) and len(template) == 3
              and template[0] == "seq" and template[1] in (tuple, list)
              and len(template[2]) == n_outs
              and all(child == ("var", i) for i, child in enumerate(template[2]))):
            output_kind = 1 if template[1] is tuple else 2
        else:
            output_kind = 3
        pool_handle = self._pool.handle if self._pool is not None else 0
        holders, olds = cap.state_lists
        out_reqs = [bool(o.requires_grad) for o in cap.outputs]
        cap_obj = builder(
            self._cuda_graph, pool_handle, bool(self._guard_external_backward),
            bool(jt.flags.no_grad), args, kwargs if kwargs else None,
            cap.inputs, cap.pending_roots, cap.folded_leaves,
            cap.gradient_leaves or None, cap.constant_inputs or None,
            holders if holders else None, olds if olds else None,
            cap.guards if cap.guards else None,
            cap.prologue if cap.prologue else None, out_reqs,
            cap.differentiable_leaves if cap.differentiable_leaves else None,
            self._graph_out, output_kind,
            obj_args_arg, scalar_guards_arg, leaf_ptr_guards_arg,
            self._direct_out_state,
            cap.fast_module_modes if cap.fast_module_modes else None)
        if cap_obj is not None:
            self._fast_replay = cap_obj
            self._fast_replay_output_kind = output_kind
            self._fast_rebuilder = _compile_rebuilder(template) if output_kind == 3 else None
            self._fast_has_state = bool(olds)
            self._fast_has_constant_inputs = bool(cap.constant_inputs)
            self._fast_expect_no_grad = bool(jt.flags.no_grad)

    def _release_direct_variant(self, variant):
        handle = variant.handle
        variant.handle = 0
        try:
            _detach_and_release_direct_graph(
                variant.direct_out_state, variant.graph_out, handle)
        finally:
            # Drop pool/rebuilder strictly AFTER graph_release(handle) so the
            # underlying `_GraphPool` always outlives its graph executable.
            variant.pool = None
            variant.rebuilder = None

    def _release_variants_unlocked(self, variants):
        for variant in variants:
            try:
                self._release_direct_variant(variant)
            except RuntimeError:
                # Match invalidate() teardown semantics: finish releasing remaining
                # variants rather than leaking handles on a runtime release failure.
                pass

    def _retire_direct_variants(self, mark_multi_thread=False):
        to_release = []
        need_mt_sync = False
        with self._direct_lock:
            if mark_multi_thread:
                self._multi_thread = True
            self._direct_gen += 1
            variants = self._direct_variants
            self._direct_variants = ()
            self._direct_variant_capsules = []
            self._direct_variant_keys = set()
            self._direct_ptr_hits = {}
            self._direct_disabled = False
            if self._direct_pending_variant is not None:
                self._direct_pending_variant.retired = True
                _core._retire_fast_cuda_step_replay(self._direct_pending_variant.fast_replay)
            for variant in variants:
                variant.retired = True
                _core._retire_fast_cuda_step_replay(variant.fast_replay)
                if variant.in_flight == 0 and not variant.released:
                    variant.released = True
                    to_release.append(variant)
            # Non-owner threads must wait for any owner-thread direct-variant
            # recording or in-flight launch on `self._pool` before launching
            # base `fast` on a different stream. Safe from deadlock: only
            # `self._owner_thread` records or holds `_direct_inflight > 0`, and
            # both always notify in `finally`.
            if mark_multi_thread:
                while self._direct_recording or self._direct_inflight > 0:
                    self._direct_lock.wait()
                need_mt_sync = self._direct_used and not self._direct_mt_synced
        if to_release:
            self._release_variants_unlocked(to_release)
        if need_mt_sync:
            # One-time single-thread -> multi-thread handoff: drain any prior
            # owner-thread direct-variant kernels sharing `self._pool` before
            # a non-owner thread launches base `fast` on another stream.
            _core.sync_all(True)
            with self._direct_lock:
                self._direct_mt_synced = True

    def _acquire_direct_snapshot(self):
        with self._direct_lock:
            if self._multi_thread or not self._direct_variants:
                return None, None, _UNSET
            snapshot = self._direct_variants
            caps = self._direct_variant_capsules
            rebuilder = snapshot[0].rebuilder
            self._direct_inflight += 1
            self._direct_used = True
            for variant in snapshot:
                variant.in_flight += 1
            return snapshot, caps, rebuilder

    def _end_direct_inflight(self, snapshot):
        to_release = []
        with self._direct_lock:
            self._direct_inflight -= 1
            for variant in snapshot:
                variant.in_flight -= 1
                if variant.retired and variant.in_flight == 0 and not variant.released:
                    variant.released = True
                    to_release.append(variant)
            if self._direct_inflight == 0:
                self._direct_lock.notify_all()
        if to_release:
            self._release_variants_unlocked(to_release)

    def _finish_fast_replay(self, out, rebuilder=_UNSET, count_replay=True):
        if count_replay:
            self._cap_replays += 1
            self.stats["replayed"] += 1
            self.stats["graph"] += 1
        rb = self._fast_rebuilder if rebuilder is _UNSET else rebuilder
        if rb is not None:
            return rb(out)
        return out

    def _can_use_direct_variants(self, cap, pool):
        if (cap is None or not self._cuda_graph or self._fast_replay is None
                or pool is None or self._graph_out is None
                or self._graph_has_host_prefix or cap.dynamic_prefix is not None
                or cap.host_inputs or cap.mutated_inputs or cap.post_stage_checks
                or cap.state or cap.state_lists[0] or cap.prologue
                or cap.constant_inputs or cap.random is not None or cap.frozen_random
                or cap.differentiable_leaves or cap.scalar_guards
                or cap.output_aliases
                or not cap.inputs or self._multi_thread):
            return False
        io_bytes = sum(int(t.numel()) * _element_size(t.dtype) for t in cap.inputs)
        io_bytes += sum(int(t.numel()) * _element_size(t.dtype) for t in cap.outputs)
        return io_bytes >= _DIRECT_INPUT_MIN_BYTES

    def _maybe_try_direct_variant(self, args, kwargs):
        if bool(jt.flags.no_grad) != self._fast_expect_no_grad:
            return None
        with self._direct_lock:
            if (self._multi_thread or self._direct_disabled or self._direct_recording
                    or len(self._direct_variants) >= _MAX_DIRECT_INPUT_VARIANTS):
                return None
            cap = self._capture
            fast = self._fast_replay
            pool = self._pool
            rebuilder = self._fast_rebuilder
            if cap is None or fast is None or pool is None:
                return None
            gen = self._direct_gen
            self._direct_recording = True
        replay_result = None
        try:
            if not self._can_use_direct_variants(cap, pool):
                with self._direct_lock:
                    if self._direct_gen == gen:
                        self._direct_disabled = True
                return None
            kw_arg = kwargs if kwargs else None
            if not _core._match_fast_cuda_step_replay_args(fast, args, kw_arg):
                return None
            given = _input_vars((args, kwargs), [])
            if len(given) != len(cap.inputs):
                return None
            ptrs = []
            for g, c_in in zip(given, cap.inputs):
                if (not g.is_finished or g.shape != c_in.shape or g.dtype != c_in.dtype
                        or not g._storage_is_contiguous()
                        or g.location() != "device"
                        or (not jt.flags.no_grad and g.requires_grad)):
                    return None
                p = int(g._mem_ptr_now)
                if not p:
                    return None
                ptrs.append(p)
            key = tuple(ptrs)
            with self._direct_lock:
                if self._multi_thread or self._direct_gen != gen or self._capture is not cap:
                    return None
                if key in self._direct_variant_keys:
                    return None
                if (len(self._direct_ptr_hits) >= _MAX_DIRECT_INPUT_TRACKED_KEYS
                        and key not in self._direct_ptr_hits):
                    self._direct_disabled = True
                    return None
                hits = self._direct_ptr_hits.get(key, 0) + 1
                self._direct_ptr_hits[key] = hits
                if hits < 2:
                    return None
            # Validate every base-capture guard before speculative tracing.
            if self._stale(cap, args, kwargs) is not None:
                return None
            variant = self._record_direct_input_variant(
                cap, gen, pool, rebuilder, given, args, kwargs)
            if variant is None:
                return None
            # Verify generation & multi-thread BEFORE running initial replay, and
            # track in_flight so concurrent invalidation / multi-thread handoff
            # defers release cleanly.
            with self._direct_lock:
                if (self._multi_thread or self._direct_gen != gen
                        or self._capture is not cap):
                    _core._retire_fast_cuda_step_replay(variant.fast_replay)
                    variant.retired = True
                    variant.released = True
                    stale_variant = variant
                else:
                    variant.in_flight = 1
                    self._direct_inflight += 1
                    self._direct_used = True
                    self._direct_pending_variant = variant
                    stale_variant = None
            if stale_variant is not None:
                self._release_direct_variant(stale_variant)
                return None
            out = None
            try:
                out = _core._try_fast_cuda_step_replay(variant.fast_replay, args, kw_arg)
            except BaseException:
                with self._direct_lock:
                    if self._direct_pending_variant is variant:
                        self._direct_pending_variant = None
                    variant.in_flight = 0
                    self._direct_inflight -= 1
                    variant.retired = True
                    variant.released = True
                    if self._direct_inflight == 0:
                        self._direct_lock.notify_all()
                self._release_direct_variant(variant)
                raise
            if out is None:
                with self._direct_lock:
                    if self._direct_pending_variant is variant:
                        self._direct_pending_variant = None
                    was_retired = variant.retired
                    variant.in_flight = 0
                    self._direct_inflight -= 1
                    variant.retired = True
                    variant.released = True
                    if self._direct_gen == gen and not was_retired:
                        self._direct_disabled = True
                    if self._direct_inflight == 0:
                        self._direct_lock.notify_all()
                self._release_direct_variant(variant)
                return None
            commit_ok = False
            with self._direct_lock:
                if self._direct_pending_variant is variant:
                    self._direct_pending_variant = None
                variant.in_flight = 0
                self._direct_inflight -= 1
                if self._direct_inflight == 0:
                    self._direct_lock.notify_all()
                if (not self._multi_thread and self._direct_gen == gen
                        and self._capture is cap and not variant.retired
                        and key not in self._direct_variant_keys
                        and len(self._direct_variants) < _MAX_DIRECT_INPUT_VARIANTS):
                    self._direct_variants = self._direct_variants + (variant,)
                    self._direct_variant_capsules = (
                        list(self._direct_variant_capsules) + [variant.fast_replay]
                    )
                    self._direct_variant_keys.add(key)
                    commit_ok = True
                else:
                    variant.retired = True
                    variant.released = True
                    _core._retire_fast_cuda_step_replay(variant.fast_replay)
            if not commit_ok:
                self._release_direct_variant(variant)
                replay_result = (out, rebuilder, False)
            else:
                replay_result = (out, rebuilder, True)
        finally:
            with self._direct_lock:
                self._direct_recording = False
                self._direct_lock.notify_all()
        if replay_result is not None:
            r_out, r_rb, r_count = replay_result
            return self._finish_fast_replay(r_out, rebuilder=r_rb, count_replay=r_count)
        return None

    def _record_direct_input_variant(self, cap, gen, pool, rebuilder, given, args, kwargs):
        global _ACTIVE
        out_bytes = sum(int(t.numel()) * _element_size(t.dtype) for t in cap.outputs)
        with self._direct_lock:
            if self._multi_thread or self._direct_gen != gen or self._capture is not cap:
                return None
            used_out_bytes = sum(var.out_bytes for var in self._direct_variants) + out_bytes
            existing_outs = list(self._graph_out or ())
            for var in self._direct_variants:
                existing_outs.extend(var.graph_out)
        limit = self._max_retained_bytes
        if ((limit and cap.graph_bytes + used_out_bytes > limit)
                or used_out_bytes > _MAX_DIRECT_VARIANT_OUT_BYTES):
            with self._direct_lock:
                if self._direct_gen == gen:
                    self._direct_disabled = True
            return None
        # Refuse if any caller input aliases existing graph outputs or any
        # base-capture non-input (closure/parameter) leaf — including exact
        # identity `x = w` — so closure leaves never lose migration guards.
        base_input_ptrs = {ci.var_ptr for ci in cap.inputs}
        base_non_input_leaves = [
            leaf for leaf in _core._step_leaf_holders(cap.roots)
            if leaf.var_ptr not in base_input_ptrs
        ]
        if cap.folded_leaves:
            base_non_input_leaves.extend(h for h, _, _ in cap.folded_leaves)
        if cap.leaf_ptr_guards:
            base_non_input_leaves.extend(h for h, _ in cap.leaf_ptr_guards)
        for g in given:
            for o in existing_outs:
                if o is not None and _vars_alias_storage(g, o):
                    return None
            for leaf in base_non_input_leaves:
                if leaf is not None and _vars_alias_storage(g, leaf):
                    return None
        host_objects = None
        host_before = None
        if cap.object_arguments is not None:
            host_objects, _, _ = cap.object_arguments
            host_before = _host_state(host_objects)
        before_keep = jt.flags.keep_graph
        flush_before = jt.flags.auto_flush_ops
        async_flush_before = jt.flags.async_flush_ops
        rank_before = jt.flags.auto_compile_shapes_rank
        prev_active = _ACTIVE
        v_cap = _Capture()
        v_cap.exact = self._exact_random
        v_roots = []
        state_records = []
        handle = 0
        direct_out_state = None
        outs = None
        handed_off = False

        def disable_direct():
            with self._direct_lock:
                if self._direct_gen == gen:
                    self._direct_disabled = True

        # Outermost finally unconditionally restores global _ACTIVE and jt.flags;
        # middle finally releases kept v_roots; inner finally rolls back state
        # records and releases uncommitted graph handles.
        try:
            jt.flags.auto_flush_ops = 0
            jt.flags.async_flush_ops = 0
            jt.flags.keep_graph = 2
            if rank_before > 4:
                jt.flags.auto_compile_shapes_rank = 4
            try:
                try:
                    _ACTIVE = v_cap
                    start_readbacks = _core._host_readback_count()
                    v_cap.start_readbacks = start_readbacks
                    args_copy, kwargs_copy = _map_inputs((args, kwargs), lambda v: v)
                    _core._state_capture_begin()
                    try:
                        with _capture_barriers() as barriers, _no_auto():
                            v_result = self._fn(*args_copy, **kwargs_copy)
                    finally:
                        state_records = _core._state_capture_end()
                        _ACTIVE = prev_active
                    expected_fn_guards = len(cap.guards) - len(cap.policy_guards)
                    if (state_records or barriers
                            or not _same_input_containers((args_copy, kwargs_copy), (args, kwargs))
                            or v_cap.refused is not None or v_cap.random is not None
                            or v_cap.prologue or v_cap.post_stage_checks
                            or v_cap.published_gradients
                            or v_cap.scalar_guards or v_cap.extra_folded_leaves
                            or v_cap.shape_dependencies
                            or len(v_cap.guards) != expected_fn_guards
                            or _guards_retain_any(v_cap.guards, given)
                            or (_core._host_readback_count() - v_cap.ignored_readbacks) != start_readbacks
                            or _graph_has_nondeterministic_op()
                            or (host_objects is not None
                                and (host_before is None
                                     or _host_state(host_objects) != host_before))):
                        disable_direct()
                        return None
                    v_outs = []
                    try:
                        v_template = _output_template(
                            v_result, v_outs, {},
                            _object_ids((args_copy, kwargs_copy)) | _object_ids((args, kwargs)))
                    except _Unreplayable:
                        disable_direct()
                        return None
                    v_outs[:] = [_dense(o) for o in v_outs]
                    if (not _same_output_template(v_template, cap.template)
                            or len(v_outs) != len(cap.outputs)
                            or any(a.shape != b.shape or a.dtype != b.dtype
                                   for a, b in zip(v_outs, cap.outputs))):
                        disable_direct()
                        return None
                    v_roots = [o for o in v_outs if not o.is_finished]
                    if (not v_roots or len(v_roots) != len(v_outs)
                            or _core.graph_host_work(v_roots)):
                        disable_direct()
                        return None
                    given_var_ptrs = {g.var_ptr for g in given}
                    v_non_input_leaves = list(base_non_input_leaves)
                    v_non_input_leaves.extend(
                        leaf for leaf in _core._step_leaf_holders(v_roots)
                        if leaf.var_ptr not in given_var_ptrs
                    )
                    for g in given:
                        if any(_vars_alias_storage(g, leaf) for leaf in v_non_input_leaves):
                            return None
                    protected_base = list(given) + existing_outs + v_non_input_leaves
                    # Speculative device warmup + graph capture: catch RuntimeError
                    # narrowly so OOM/capture failures disable direct variants and
                    # fall back cleanly to base `self._fast_replay`.
                    try:
                        # Warm up once outside the private graph pool so v_outs acquire
                        # default-allocator direct output addresses and complete lazy init.
                        jt.sync(v_roots, False, False)
                        direct_ptrs = []
                        for idx, o in enumerate(v_outs):
                            prot = protected_base + [other for j, other in enumerate(v_outs) if j != idx]
                            ptr = _core._cuda_graph_direct_output_ptr(o, prot)
                            if not ptr:
                                # Refuse direct-input variants unless every output is directly
                                # owned, avoiding any copied source lifetime ambiguity.
                                disable_direct()
                                return None
                            direct_ptrs.append(ptr)
                        with self._direct_lock:
                            if self._multi_thread or self._direct_gen != gen or self._capture is not cap:
                                return None
                        direct_moved = False
                        with _pool_scope(pool, allocate=True):
                            if not _core.graph_capture_begin():
                                disable_direct()
                                return None
                            try:
                                jt.sync(v_roots, False, False)
                                with jt.no_grad():
                                    for src, ptr in zip(v_outs, direct_ptrs):
                                        if _core._cuda_graph_direct_output_ptr(src, None) != ptr:
                                            direct_moved = True
                                            break
                            finally:
                                handle = _core.graph_capture_end()
                        if not handle or direct_moved:
                            disable_direct()
                            return None
                        outs = []
                        for src in v_outs:
                            ready = _core._make_ready_cuda_graph_output(src)
                            if ready is None:
                                disable_direct()
                                return None
                            outs.append(ready)
                        _core.graph_bind_leaves(handle, v_outs, given)
                        direct_out_state = _core._create_cuda_step_direct_out_state(
                            outs, self._init_cudagraph_epoch)
                        obj_args_arg = None
                        if cap.object_arguments is not None:
                            objects, _, reads = cap.object_arguments
                            obj_args_arg = (objects, reads if reads else None)
                        leaf_ptr_guards_arg = cap.leaf_ptr_guards if cap.leaf_ptr_guards else None
                        out_reqs = [bool(t.requires_grad) for t in cap.outputs]
                        variant_guards = list(v_cap.guards) + list(cap.policy_guards)
                        variant_capsule = _core._build_fast_cuda_step_replay(
                            handle, pool.handle, bool(self._guard_external_backward),
                            bool(self._fast_expect_no_grad), args, kwargs if kwargs else None,
                            given, (), cap.folded_leaves,
                            cap.gradient_leaves if cap.gradient_leaves else None,
                            (), None, None,
                            variant_guards if variant_guards else None,
                            None,
                            out_reqs,
                            cap.differentiable_leaves if cap.differentiable_leaves else None,
                            outs, self._fast_replay_output_kind,
                            obj_args_arg, None, leaf_ptr_guards_arg,
                            direct_out_state,
                            cap.fast_module_modes if cap.fast_module_modes else None,
                            True,  # direct_inputs=True
                        )
                    except RuntimeError:
                        disable_direct()
                        return None
                    if variant_capsule is None:
                        disable_direct()
                        return None
                    # Release kept roots BEFORE transferring ownership so no
                    # post-handoff exception can strand `handle` without an owner.
                    while v_roots:
                        r = v_roots.pop()
                        if not r.is_finished:
                            r._release_kept()
                    variant = _DirectInputVariant(
                        handle, outs, direct_out_state, variant_capsule,
                        pool, rebuilder, out_bytes)
                    handed_off = True
                    return variant
                finally:
                    v_cap.pure_code.clear()
                    v_cap.short_attention.clear()
                    v_cap.mask_terms.clear()
                    v_cap.pure_unary.clear()
                    if state_records:
                        with jt.no_grad():
                            for holder, old, _ in reversed(state_records):
                                holder._update(old)
                    if not handed_off:
                        _detach_and_release_direct_graph(
                            direct_out_state, outs, handle)
            finally:
                for r in v_roots:
                    if not r.is_finished:
                        r._release_kept()
        finally:
            _ACTIVE = prev_active
            jt.flags.auto_compile_shapes_rank = rank_before
            jt.flags.keep_graph = before_keep
            jt.flags.async_flush_ops = async_flush_before
            jt.flags.auto_flush_ops = flush_before

    def __call__(self, *args, **kwargs):
        fast = self._fast_replay
        if (fast is not None
                and _DEFAULT_TRY_STAGE_CUDA_STEP_INPUTS is not None
                and _core._try_stage_cuda_step_inputs is _DEFAULT_TRY_STAGE_CUDA_STEP_INPUTS):
            if self._owner_thread != threading.get_ident():
                if (not self._multi_thread or self._direct_recording
                        or self._direct_inflight > 0
                        or (self._direct_used and not self._direct_mt_synced)):
                    self._retire_direct_variants(mark_multi_thread=True)
            elif (not self._multi_thread and not jt.flags.keep_graph
                    and not _core.graph_capture_active()
                    and not _core._state_capture_active()):
                snapshot, caps, rebuilder = self._acquire_direct_snapshot()
                if snapshot is not None:
                    try:
                        out = _core._try_fast_cuda_step_replay_any(
                            caps, args, kwargs if kwargs else None)
                    finally:
                        self._end_direct_inflight(snapshot)
                    if out is not None:
                        return self._finish_fast_replay(out, rebuilder=rebuilder)
                if (not self._multi_thread and not self._direct_disabled
                        and len(self._direct_variants) < _MAX_DIRECT_INPUT_VARIANTS):
                    d_out = self._maybe_try_direct_variant(args, kwargs)
                    if d_out is not None:
                        return d_out
            # Re-read self._fast_replay in case a guard/callback or concurrent thread
            # invalidated the capture before fallback replay.
            fast = self._fast_replay
            if fast is not None:
                if (self._fast_has_state and not self._fast_has_constant_inputs
                        and jt.flags.no_grad and not jt.flags.keep_graph
                        and not _core.graph_capture_active()):
                    pending = _collect_pending_inputs(args, kwargs)
                    if pending:
                        jt.sync(pending, False, False)
                out = _core._try_fast_cuda_step_replay(fast, args, kwargs if kwargs else None)
                if out is not None:
                    return self._finish_fast_replay(out)
        fast = None
        if _core.graph_capture_active():
            # Leave leaf synchronization and graph recording to the caller.
            return self._eager(args, kwargs)
        if (self._guard_external_backward and not jt.flags.no_grad
                and any(v.requires_grad for v in _input_vars((args, kwargs), []))):
            # A private byte copy is not an autograd edge to the caller's input.
            # Keep the original CUDA graph rather than publishing missing grads,
            # while still allowing subsequent no_grad inference calls to capture.
            self.invalidate()
            self._grad_refused = "whole-step replay cannot preserve differentiable input gradients"
        if self._refused is not None:
            if self._gated_fallback_scope is not None:
                with self._gated_fallback_scope():
                    return self._eager(args, kwargs)
            return self._eager(args, kwargs)
        if not jt.flags.no_grad and self._grad_refused is not None:
            return self._eager(args, kwargs)
        cap = self._capture
        if cap is not None and cap.constant_inputs:
            values = _input_vars((args, kwargs), [])
            if any(i >= len(values) or _input_storage_version(values[i]) != version
                   for i, version in cap.constant_inputs):
                self.last_invalidated = "a folded input was replaced or mutated"
                self.invalidate()
                self._specialize_inputs = False
                self._input_versions = ()
                cap = None
        reason = self._stale(cap, args, kwargs) if cap is not None else None
        if reason is not None:
            reused = self._cap_replays
            self.last_invalidated = reason
            self.invalidate()
            cap = None
            # A capture that amortized across many replays (e.g. a full static
            # KV-cache generate() session) is a session boundary, not thrashing.
            if reused >= 4:
                self._recaptures = 0
            else:
                self._recaptures += 1
                if self._recaptures >= _GIVE_UP_AFTER:
                    self._refused = "the step kept changing, so it was re-captured too often"
                    return self._eager(args, kwargs)
        if cap is None:
            signature = self._call_signature(args, kwargs)
            if signature != self._seen:
                # The first call of a signature runs as written: it builds
                # whatever the step creates lazily, which must exist -- and
                # be executed -- before a capture can treat it as a leaf.
                self._seen = signature
                self._internal_no_grad = False
                if self._graph_refused_by_budget:
                    self._graph_refused = None
                    self._graph_refused_by_budget = False
                if jt.flags.no_grad and jt.flags.use_cuda and self._graph_refused is None:
                    inputs = _input_vars((args, kwargs), [])
                    limit = self._max_retained_bytes
                    input_bytes = sum(
                        int(v.numel()) * _element_size(v.dtype) for v in inputs
                    )
                    # When ample GPU memory is free before the first eager step,
                    # create the function's private graph pool now while the
                    # default allocator has no idle eager scratch segments to
                    # cudaFree (avoiding multi-second gc_all stalls on replay 1).
                    if (self._pool is None and _core.graph_capture_supported()
                            and not (limit and input_bytes > limit)):
                        free_bytes, total_bytes = _cuda_free_and_total_bytes()
                        if (free_bytes is not None and total_bytes is not None
                                and free_bytes >= max(8 << 30, (total_bytes * 9) // 20)):
                            self._pool = _function_pool(self._fn)
                    from jittor.nn.functional._parallel_linear import parallel_linear_scope
                    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import _GATED_DISCOVERY
                    discovery = _make_capture_linear_discovery(inputs)
                    gated_pairs = []
                    gated_token = _GATED_DISCOVERY.set(gated_pairs)
                    try:
                        with parallel_linear_scope(discovery):
                            result = self._eager(args, kwargs)
                    except BaseException:
                        # A failed warmup cannot establish capture eligibility.
                        self._seen = None
                        self._internal_no_grad = False
                        raise
                    finally:
                        _GATED_DISCOVERY.reset(gated_token)
                    if self._refused is not None:
                        self._pool = None
                    self._linear_groups = discovery.groups() if self._refused is None else ()
                    self._fp32_nn_candidates = discovery.fp32_nn_candidates() if self._refused is None else ()
                    self._gated_mlp_pairs = tuple(gated_pairs) if self._refused is None else ()
                    if self._gated_mlp_pairs and self._linear_groups:
                        gated_weights = {
                            id(w) for w_gate, w_up in self._gated_mlp_pairs
                            for w in (w_gate, w_up)
                        }
                        self._linear_groups = tuple(
                            group for group in self._linear_groups
                            if not any(id(operands[0]) in gated_weights for _, operands, _ in group[1])
                        )
                    if self._specialize_inputs and self._guard_external_backward and self._refused is None:
                        self._input_versions = tuple(map(_input_storage_version, inputs))
                    return result
                try:
                    return self._eager(args, kwargs)
                except BaseException:
                    # A failed warmup cannot establish capture eligibility.
                    self._seen = None
                    self._internal_no_grad = False
                    raise
            cap, result = self._capture_now(args, kwargs)
            self.stats["captured"] += 1
            if cap is None:
                self._pool = None
                self.stats["eager"] += 1
                return result
            if (self._refuse_if_over_budget(cap) or cap.frozen_random
                    or self._graph_refused is not None):
                self._pool = None
            self._capture = cap
            self._record_at = self.stats["replayed"] + self._record_delay
            return result
        if (not self._cuda_graph and self._graph_refused is None
                and self.stats["replayed"] >= self._record_at):
            self._record_before_replay(cap, args, kwargs)
        retry = False
        try:
            out = self._replay(cap, args, kwargs)
        except _PrefixChanged:
            self.last_invalidated = "a dynamic prefix changed shape or address"
            self.invalidate()
            cap = None
            retry = True
        if retry:
            # The exception's traceback and all local references to the old
            # cap must be gone: otherwise eager's writes can resolve its now
            # unmarked pending readers, executing the stale update once more.
            return self._eager(args, kwargs)
        self._cap_replays += 1
        self.stats["replayed"] += 1
        return out

    def _record_before_replay(self, cap, args, kwargs):
        """Record the device graph right before a replay, which then launches it.

        Recording executes nothing, and it needs every buffer and kernel in
        place -- which the executor replays before it have done. It does not
        need a run of its own: for a step, that run *is* a step, and it had to
        be undone again from a snapshot of all the state. Waiting for the
        device is enough to keep earlier work out of the recording.
        """
        # A CUDA build can expose graph APIs with no visible device. Keep
        # replaying the executor graph without a device wait in that case.
        if not _accelerator_active() or not _core.graph_capture_supported() or _core.current_device() < 0:
            self._graph_refused = "no active device for graph recording"
            self._pool = None
            return
        _core.graph_wait()
        self._record_cuda_graph(cap)
        if self._cuda_graph:
            self._build_fast_replay(cap, args, kwargs)
        else:
            self._pool = None

    def invalidate(self):
        """Release the captured step; the next call captures again.

        Without running it: running a step's graph is taking the step. The
        marks come off, so the graph is an ordinary pending one, and with the
        capture's references gone nothing holds the part that updates state.
        """
        self._fast_replay = None
        self._fast_replay_output_kind = -1
        self._fast_rebuilder = None
        self._fast_has_state = False
        self._fast_has_constant_inputs = False
        self._retire_direct_variants()
        if self._direct_out_state is not None and self._graph_out:
            try:
                _core._prepare_cuda_step_direct_outputs(
                    self._direct_out_state, self._graph_out, True)
            except Exception:
                pass
        if self._cuda_graph:
            _core.graph_release(self._cuda_graph)
            self._cuda_graph = 0
        self._graph_out = None
        self._direct_out_state = None
        self._graph_has_host_prefix = False
        self._graph_has_dynamic_prefix = False
        self._graph_host_prefix_bytes = 0
        self._cap_replays = 0
        self._linear_groups = ()
        self._fp32_nn_candidates = ()
        self._gated_mlp_pairs = ()
        self._gated_fallback_scope = None
        self._internal_no_grad = False
        if self._graph_refused_by_budget:
            self._graph_refused = None
            self._graph_refused_by_budget = False
        cap, self._capture = self._capture, None
        if cap is None:
            self._pool = None
            return
        if cap.dynamic_prefix is not None:
            cap.dynamic_prefix.release()
        for root in cap.roots:
            if not root.is_finished:
                root._release_kept()
        self._pool = None

    def prime(self, *args, **kwargs):
        """Mark ``(*args, **kwargs)``'s signature as already warmed up for capture.

        When the caller has already run a warmup pass for this exact input
        shape, dtype, aliasing, and (when external-backward guarding is
        enabled) ``no_grad`` signature, priming lets the next call capture
        immediately instead of running an extra eager warmup step. Fails
        closed if a graph/state capture is currently active or if
        external-backward guarding is enabled outside ``jt.no_grad()``.
        If a capture is currently held, invalidates it before priming; if the
        step is already permanently refused, returns ``self`` unchanged.
        Returns ``self``.
        """
        if _core.graph_capture_active() or _core._state_capture_active():
            raise RuntimeError(
                "StepCapture.prime cannot be called while a capture is active"
            )
        if self._guard_external_backward and not jt.flags.no_grad:
            raise RuntimeError(
                "StepCapture.prime requires jt.no_grad() when external-backward "
                "guarding is enabled"
            )
        if self._refused is not None:
            return self
        signature = self._call_signature(args, kwargs)
        self.invalidate()
        self._seen = signature
        self._input_versions = ()
        return self


class _PolicyStep(StepCapture):
    """A module call the automatic replay policy captures, state included.

    See the policy in `graph_replay`. Nobody asked for this capture, so it
    guards the module's parameters, buffers and training mode in addition
    to the inference step's argument-state guards.

    And it refuses a call that draws random numbers (`exact_random`).
    """

    def __init__(self, module, signature, max_retained_bytes):
        ref = weakref.ref(module)

        def call(*args, **kwargs):
            return ref()(*args, **kwargs)
        super().__init__(call, exact_random=True, max_retained_bytes=max_retained_bytes)
        self._module_ref = ref
        # The policy has run this signature as written already, which is what
        # the first call of a signature is for.
        self._seen = signature

    def _capture_now(self, args, kwargs):
        cap, result = super()._capture_now(args, kwargs)
        if cap is None:
            return cap, result
        module = self._module_ref()
        if module is None:
            self._refused = "the captured module is no longer alive"
            for root in cap.roots:
                if not root.is_finished:
                    root._release_kept()
            return None, result
        leaves = [v for v in _module_vars(module) if isinstance(v, jt.Var)]
        ref = self._module_ref
        cap.leaf_ptr_guards = [(v, v.var_ptr) for v in leaves]
        bindings = _ModuleBindings(module)
        policy_guards = [
            (_make_fast_module_bindings_guard(bindings), True),
            (lambda: _training(ref()), _training(module)),
        ]
        cap.policy_guards.extend(policy_guards)
        cap.guards.extend(policy_guards)
        return cap, result


def capture_step(fn, *, record=True, record_delay=2):
    """Replay `fn`'s step instead of rebuilding it. See the module docstring."""
    import operator as _operator
    if isinstance(record_delay, bool):
        raise TypeError(f"record_delay must be an integer, got bool ({record_delay!r})")
    delay = _operator.index(record_delay)
    if delay < 0:
        raise ValueError(f"record_delay must be >= 0, got {record_delay}")
    return StepCapture(fn, record=record, _record_delay=delay)


def _lt_fp32_nn_linear(value, w_t, bias, rows, cin, cout, orig_weight=None, packed_transpose=False):
    """Run a guarded projection using its selected physical weight layout."""
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import (
        _HEADER,
        _gemm_source,
        _source as _lt_bias_source,
    )
    from jittor.nn.functional.activation import offer_activation

    if not value.is_finished and value._producer_op() == "binary.add":
        from jittor.backends.cuda.kernels.nn.softmax_cuda import try_fused_bcast_sub_gather_add

        fused_in = try_fused_bcast_sub_gather_add(value)
        if fused_in is not None:
            value = fused_in

    shape = [int(d) for d in value.shape]
    src = _gemm_source(
        "fwd", rows, cin, cout, "float32",
        capture_tuning=True,
        transposed_weight=packed_transpose or (orig_weight is not None and w_t is not orig_weight),
        forward_bias=True,
    )
    out = jt.code(shape[:-1] + [cout], "float32", [value, w_t, bias],
                  cuda_header=_HEADER, cuda_src=src).stop_grad()
    if jt.flags.keep_graph == 2:
        out = _remember_pure_code(out)
    if orig_weight is not None and jt.flags.no_grad and not jt.flags.amp_reg and rows >= 16:
        def _build_act(act, _v=value, _w=orig_weight, _b=bias, _shape=shape,
                       _rows=rows, _cin=cin, _cout=cout):
            if act not in ("gelu_tanh", "relu"):
                return None
            act_src = _lt_bias_source(_rows, _cin, _cout, "float32", False, act)
            act_out = jt.code(_shape[:-1] + [_cout], "float32", [_v, _w, _b],
                              cuda_header=_HEADER, cuda_src=act_src).stop_grad()
            if jt.flags.keep_graph == 2:
                act_out = _remember_pure_code(act_out)
            return act_out
        offer_activation(out, _build_act)
    return out


def _make_capture_linear_discovery(inputs):
    from jittor._core.dtypes import dtype_name
    from jittor._runtime.dispatch import dispatch_context
    from jittor.nn.functional._parallel_linear import LinearDiscovery, _signature, _version

    class _CaptureLinearDiscovery(LinearDiscovery):
        def __init__(self, in_vars):
            super().__init__(in_vars)
            self._small_half = {}
            self._wide_half = {}
            self._fp32_nn = {}
            self._fp32_rows = {}

        def __call__(self, value, weight, bias, unpacked=None):
            out = super().__call__(value, weight, bias, unpacked)
            if value.ndim < 2 or weight.ndim != 2 or not value.numel():
                return out
            shape = tuple(int(s) for s in value.shape)
            cout, cin = int(weight.shape[0]), int(weight.shape[1])
            dtype = dtype_name(value.dtype)
            if dtype not in ("float32", "float16", "bfloat16") or weight.dtype != value.dtype:
                return out
            if cin != shape[-1] or not value._storage_is_contiguous():
                return out
            operands = (weight,) if bias is None else (weight, bias)
            if any(t.var_ptr in self.inputs or not t._storage_is_contiguous() for t in operands):
                return out
            if bias is not None and (tuple(bias.shape) != (cout,) or bias.dtype != weight.dtype):
                return out
            context = dispatch_context(value, *operands)
            if context.backend != "cuda":
                return out
            rows = int(value.numel()) // cin
            key = _signature(weight, bias)
            mark = (int(value.id), shape, dtype, context.device_id)
            call = (key, operands, tuple(_version(t) for t in operands))

            if dtype in ("float16", "bfloat16") and 16 <= rows < 32 and min(cin, cout) >= 256:
                self._small_half.setdefault(mark, []).append(call)
            if dtype in ("float16", "bfloat16") and rows >= 32 and min(cin, cout) >= 256:
                proj_bytes = rows * cout * 2
                if (2 << 20) < proj_bytes <= (8 << 20):
                    self._wide_half.setdefault(mark, []).append(call)
            if (dtype == "float32" and bias is not None and rows >= 48
                    and min(cin, cout) >= 128
                    and rows * cin * cout >= (1 << 20)
                    and cin * cout * 4 <= (32 << 20)):
                self._fp32_rows[key] = self._fp32_rows.get(key, 0) + rows
                if key not in self._fp32_nn:
                    self._fp32_nn[key] = (
                        weight, bias, tuple(_version(t) for t in operands), context.device_id)
            return out

        def groups(self):
            groups = list(super().groups())
            used = {key for _, calls in groups for key, _, _ in calls}
            for mark, calls in self._small_half.items():
                keys = {key for key, _, _ in calls}
                if (2 <= len(calls) <= 3 and not keys & used
                        and all(self.uses[k] == 1 for k in keys)):
                    total_cout = sum(int(op[0].shape[0]) for _, op, _ in calls)
                    if total_cout <= 16384:
                        groups.append((mark, calls))
                        used.update(keys)
            for mark, calls in self._wide_half.items():
                keys = {key for key, _, _ in calls}
                if (4 <= len(calls) <= 8 and not keys & used
                        and all(self.uses[k] == 1 for k in keys)):
                    total_cout = sum(int(op[0].shape[0]) for _, op, _ in calls)
                    if total_cout <= 16384:
                        groups.append((mark, calls))
                        used.update(keys)
            return groups

        def fp32_nn_candidates(self):
            return tuple(
                (key, (*entry, self._fp32_rows[key]))
                for key, entry in self._fp32_nn.items()
            )

    return _CaptureLinearDiscovery(inputs)


def _make_capture_packed_linears(groups, fp32_nn_candidates, max_retained_bytes, reserved_bytes=0):
    from jittor._core.dtypes import dtype_name
    from jittor._runtime.dispatch import dispatch_context
    from jittor.nn.functional._parallel_linear import (
        PackedLinears,
        _packed_group_bytes,
        _signature,
        _version,
    )

    def _pack_bytes(pack):
        weights, bias, _, dtype, _, _, _ = pack
        elem = 4 if dtype == "float32" else 2
        total = int(weights.numel()) * elem
        if bias is not None:
            total += int(bias.numel()) * elem
        return total

    class _CapturePackedLinears(PackedLinears):
        def __init__(self, grp, nn_cands, max_bytes, res_bytes=0):
            free_bytes, _ = _cuda_free_and_total_bytes()
            if free_bytes is None:
                # Telemetry unavailable: be conservative and skip speculative packing.
                vram_cap = 0
            else:
                vram_cap = min(3072 << 20, max(0, int(free_bytes)) // 4)
            if max_bytes is not None and max_bytes > 0:
                total_cap = min(vram_cap, max(0, int(max_bytes) - int(res_bytes)))
            else:
                total_cap = vram_cap
            super().__init__(grp, min(512 << 20, total_cap))
            used_bytes = 0
            seen_p = set()
            for pack, _, _ in self.by_parameter.values():
                if id(pack) not in seen_p:
                    seen_p.add(id(pack))
                    used_bytes += _pack_bytes(pack)
            # PackedLinears caps total packed parameter bytes at 512 MiB by
            # default, which truncates deep LLMs and multi-stream DiTs with
            # >1 GiB of MLP/QKV projections (leaving QKV or late layers
            # unpacked). When plenty of GPU VRAM is free and max_bytes allows,
            # extend the pack budget up to total_cap for remaining eligible groups.
            if grp and total_cap > used_bytes:
                packed_keys = set(self.by_parameter.keys())
                remaining = [
                    (mark, calls) for mark, calls in grp
                    if any(key not in packed_keys for key, _, _ in calls)
                ]
                if remaining:
                    extra_budget = total_cap - used_bytes
                    for (_, shape, dtype, device), calls in remaining:
                        if any(key in self.by_parameter for key, _, _ in calls):
                            continue
                        live = tuple(t for _, operands, _ in calls for t in operands)
                        checks = tuple(v for _, _, versions in calls for v in versions)
                        has_bias = any(len(operands) == 2 for _, operands, _ in calls)
                        size = _packed_group_bytes(calls, dtype)
                        if (size > extra_budget
                                or tuple(_version(t) for t in live) != checks
                                or any(not t._step_guarded_storage_version() for t in live)):
                            continue
                        weights = jt.concat(tuple(operands[0] for _, operands, _ in calls), 0)
                        if has_bias:
                            bias_parts = tuple(
                                operands[1] if len(operands) == 2
                                else jt.zeros((operands[0].shape[0],), dtype=dtype)
                                for _, operands, _ in calls
                            )
                            bias = jt.concat(bias_parts, 0)
                        else:
                            bias = None
                        tensors = [weights] if bias is None else [weights, bias]
                        jt.sync(tensors)
                        pack = (weights, bias, shape, dtype, device, live, checks)
                        start = 0
                        for key, operands, _ in calls:
                            stop = start + operands[0].shape[0]
                            self.by_parameter[key] = pack, start, stop
                            start = stop
                        extra_budget -= size
                        used_bytes += size
            self._fp32_nn_map = {}
            self._fp32_nn_used = {}
            self._packed_fp32_wt = {}

            # Keep one layout per pack. Rewrite all entries together so
            # the original concatenation dies before converting the next.
            # Replacing weights in-place keeps net packed retention unchanged.
            budget = min(512 << 20, total_cap)
            if max_bytes is not None and max_bytes > 0:
                budget = min(budget, max(0, int(max_bytes) // 2))
            keys_by_pack = {}
            for key, (pack, _, _) in self.by_parameter.items():
                keys_by_pack.setdefault(id(pack), []).append(key)
            for keys in keys_by_pack.values():
                pack = self.by_parameter[keys[0]][0]
                weights, bias, shape, dtype, device, live, checks = pack
                if dtype != "float32" or bias is None:
                    continue
                cin, cout = int(weights.shape[1]), int(weights.shape[0])
                rows = 1
                for d in shape[:-1]:
                    rows *= int(d)
                nbytes = cin * cout * 4
                if rows >= 48 and min(cin, cout) >= 128 and nbytes <= budget:
                    wt = weights.transpose((1, 0)).contiguous().stop_grad()
                    jt.sync([wt])
                    converted = (wt, *pack[1:])
                    for key in keys:
                        self.by_parameter[key] = (converted, *self.by_parameter[key][1:])
                    self._packed_fp32_wt[wt.var_ptr] = (wt, rows, cin, cout)
                    budget -= nbytes

            # Native TN avoids a second model-sized set of parameters. Only
            # consider NN when input + output traffic can amortize the extra
            # layout. Prioritize the most rows per weight element stored.
            copies = []
            standalone_bytes = 0
            for key, (weight, bias, checks, device, *usage) in nn_cands:
                if key in self.by_parameter:
                    continue
                live = (weight, bias)
                if (tuple(_version(t) for t in live) != checks
                        or any(not t._step_guarded_storage_version() for t in live)):
                    continue
                cin, cout = int(weight.shape[1]), int(weight.shape[0])
                self._fp32_nn_map[key] = (weight, bias, cin, cout, device, live, checks)
                nbytes = cin * cout * 4
                standalone_bytes += nbytes
                rows = usage[0] if usage else 0
                if rows * (cin + cout) >= cin * cout:
                    copies.append((rows, nbytes, key))

            # Bound the fraction duplicated on small graphs as well as the
            # absolute cost on deep ones. Packs consume the unified cap first.
            remaining_cap = max(0, total_cap - used_bytes)
            copy_budget = min(40 << 20, standalone_bytes // 6, remaining_cap)
            wt_bytes = 0
            for _, nbytes, key in sorted(copies, key=lambda item: (-item[0], item[1])):
                if nbytes > copy_budget:
                    continue
                entry = self._fp32_nn_map[key]
                wt = entry[0].transpose((1, 0)).contiguous().stop_grad()
                jt.sync([wt])
                self._fp32_nn_map[key] = (wt, *entry[1:])
                copy_budget -= nbytes
                wt_bytes += nbytes
            self.retained_bytes = used_bytes + wt_bytes

        def __call__(self, value, weight, bias, unpacked=None):
            key = _signature(weight, bias)
            match = self.by_parameter.get(key)
            if match is not None:
                pack, start, stop = match
                weights, pbias, shape, dtype, device, live, checks = pack
                wt_info = self._packed_fp32_wt.get(weights.var_ptr)
                if (wt_info is not None
                        and tuple(int(s) for s in value.shape) == tuple(int(s) for s in shape)
                        and dtype_name(value.dtype) == "float32"
                        and value._storage_is_contiguous()):
                    ctx = dispatch_context(value, weights)
                    if (ctx.backend == "cuda" and ctx.device_id == device
                            and tuple(_version(t) for t in live) == checks):
                        mkey = (weights.var_ptr, value.var_ptr, tuple(value._saved_storage_version()))
                        result = self.memo.get(mkey)
                        if result is None:
                            wt, rows, cin, cout = wt_info
                            result = self.memo[mkey] = _lt_fp32_nn_linear(
                                value, wt, pbias, rows, cin, cout, packed_transpose=True)
                            self.used[weights.var_ptr] = (live, checks)
                        out = result[..., start:stop].contiguous()
                        self.slices[out.id] = (result, start, stop)
                        return out
                if wt_info is not None:
                    return None
                return super().__call__(value, weight, bias, unpacked)

            nn_entry = self._fp32_nn_map.get(key)
            if nn_entry is None:
                return None
            wt, _, cin, cout, device, live, checks = nn_entry
            if (dtype_name(value.dtype) != "float32" or not value._storage_is_contiguous()
                    or value.ndim < 2 or int(value.shape[-1]) != cin):
                return None
            rows = int(value.numel()) // cin
            if rows < 48:
                return None
            ctx = dispatch_context(value, wt, bias)
            if ctx.backend != "cuda" or ctx.device_id != device:
                return None
            if tuple(_version(t) for t in live) != checks:
                return None
            self._fp32_nn_used[wt.var_ptr] = (live, checks)
            return _lt_fp32_nn_linear(value, wt, bias, rows, cin, cout, orig_weight=live[0])

        def guarded_leaves(self):
            leaves = list(super().guarded_leaves())
            for tensors, stamps in self._fp32_nn_used.values():
                for tensor, (pointer, version) in zip(tensors, stamps):
                    leaves.append((tensor, pointer, version))
            return leaves

        def used_retained_bytes(self):
            total = 0
            seen_packs = set()
            for pack, _, _ in self.by_parameter.values():
                weights, bias, _, dtype, _, _, _ = pack
                wptr = weights.var_ptr
                if wptr not in self.used or wptr in seen_packs:
                    continue
                seen_packs.add(wptr)
                elem = 4 if dtype == "float32" else 2
                wt_info = self._packed_fp32_wt.get(wptr)
                if wt_info is not None:
                    total += int(wt_info[0].numel()) * 4
                else:
                    total += int(weights.numel()) * elem
                if bias is not None:
                    total += int(bias.numel()) * elem
            for wt, _, cin, cout, _, live, _ in self._fp32_nn_map.values():
                if wt is not live[0] and wt.var_ptr in self._fp32_nn_used:
                    total += cin * cout * 4
            return total

    return _CapturePackedLinears(groups, fp32_nn_candidates, max_retained_bytes, reserved_bytes)
