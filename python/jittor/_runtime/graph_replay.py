"""Re-run an inference graph instead of rebuilding it every step.

Building the graph is the dominant cost of a small step. For a decode step of
an 8-layer d512 transformer (batch 1, one token) the 2.6 ms divides into about
1.7 ms of python-side graph construction, 0.1 ms of planning and 0.8 ms of
launch loop. Cutting per-op frontend cost cannot close that -- even a free
frontend leaves more than the whole step costs in PyTorch -- but not rebuilding
the graph at all can: the same step re-run from a captured graph measured
1.31 ms against 2.70 ms rebuilding it, and 1.37 ms for the equivalent PyTorch
step.

This is opt-in, and deliberately so. A captured graph is a photograph of one
set of shapes, one set of parameters and one path through the module's python
code; it cannot notice that any of those changed. What it *can* notice is
checked on every call, and a capture that stops being valid is thrown away
rather than used:

  - the arguments' shapes, dtypes and count,
  - whether the module is in training mode,
  - whether any parameter or registered buffer has been rebound (an optimizer
    step, a load, a device move) -- the graph reads the Vars it captured, and an
    update replaces them, so it would otherwise quietly answer with the old
    weights,
  - whether the captured graph is still unfinished. This is the one that
    matters most, because a finished graph does not fail: it keeps answering
    with the values it last computed. Reading a value out of a kept graph
    finishes it, and so does any batch that collects it outside the capture,
    so a long-lived capture does get retaken from time to time. `stats` says
    how often.

Two things make a graph unreplayable rather than merely stale, and capture
refuses both rather than answering wrongly: a graph that draws random numbers
(a replay would repeat the same draw), and a traced call that reads a value
back to the host, because then the python path taken depends on tensor values
and the next call's path may differ. The runtime counts the host's reads
(`_host_readback_count`), and a traced call that moved the count is refused.

This is inference, and only inference. The call runs under `no_grad` and the
result carries no gradient -- wrapping a module you are training does not
raise, it just hands back something you cannot backpropagate through. Checking
that by hand is not possible from here: a jittor float Var reports
`requires_grad` true by default, so the flag says nothing about intent, and
gating on whether the caller happens to be inside a `no_grad` scope would turn
the wrapper off for ordinary inference code that never opens one.

Typical use::

    replay = jt.graph_replay(model, example_input)
    for batch in stream:
        out = replay(batch)

Arguments may be positional or keyword, and plain tuples, lists and dicts of
Vars; anything else is matched by identity and treated as a constant of the
capture. The result may nest Vars in tuples, lists, named tuples, dicts,
dataclasses, registered pytree nodes and plain Python state containers. It
comes back as that same structure around fresh Vars of the module's own
tensor type. Under the torch frontend,
`torch.compile(model, mode="reduce-overhead")` wraps a module in this.

What it is worth, on the one shape that measured reproducibly here -- a
decode step, eager and replayed in separate processes, a different input every
call, every answer checked against eager:

    tf-d512-L8 decode b1s1   eager 2.54-2.67 ms   replayed 1.57-1.79 ms

About 1.5x, repeatable across runs. For reference the equivalent PyTorch step
is 1.37-1.43 ms, so this closes most of that gap without closing all of it.

The other shapes are not quoted because they did not measure reproducibly on
this machine: a b8s256 forward lands in one of two states about 2x apart
(14.06 ms or 6.49 ms) from run to run, on the eager side as much as here, and
the same bimodality shows up in prefill. Measure your own model rather than
believing a table.

Two ways to be fooled, both of which fooled the author:

  - Feeding the captured Var back in measures nothing. `_replay_once` skips
    the input copy when the argument *is* the captured Var, and with no input
    written the graph does not re-execute -- the call collapses to copying the
    output it already holds, and it still answers correctly, because the
    answer for that input has not changed. b8s256 "replayed" in 6.8 ms that
    way against 14.0 eager.
  - Timing both arms in one process measures the order. Whichever runs second
    starts warm: with replay refused, so that both arms ran the very same
    eager code, the second measured 1.57 ms against the first's 2.74.

Replay is not free money. A graph the runtime already overlaps well comes out
slower replayed -- an mlp forward measured 0.33 ms eager and 0.42 ms replayed,
a conv stack was level. **A/B your own model** before keeping this; the two
traps above say how to do it without fooling yourself.

`measure=True` will do that A/B once at capture and refuse for good if replay
loses, but it is off by default: the measurement perturbs the process it
measures, leaving every later replay executing 219 kernels instead of 132 and
the wrapper 30% slower than it is without it. That is more than the margin it
exists to protect.

`replay.stats` says what actually happened -- how many calls replayed, how
many fell back and why -- because a silent fallback that quietly costs the
speedup is worse than none.
"""

from collections import OrderedDict as _OrderedDict
from contextlib import contextmanager, nullcontext as _nullcontext
from contextvars import ContextVar, copy_context
import copy as _copy
import dataclasses as _dataclasses
import struct as _struct
import sys
import threading
import time
from types import GetSetDescriptorType
import weakref

import jittor as jt
import jittor_core as _core
from . import amp_context as _amp_context

from .. import flags


#: Module calls being traced for a capture right now; see `tracing()`.
_TRACING = [0]

#: Recordings dropped because a leaf moved before recording is given up.
_RERECORD_LIMIT = 8

#: Cached C++ fast-replay helpers, avoiding per-call getattr.
_MATCH_FAST_CUDA_STEP_REPLAY_ARGS = getattr(_core, "_match_fast_cuda_step_replay_args", None)
_BUILD_FAST_GRAPH_REPLAY = getattr(_core, "_build_fast_graph_replay", None)
_CHECK_FAST_GRAPH_REPLAY_AUTO = getattr(_core, "_check_fast_graph_replay_auto", None)
_TRY_FAST_GRAPH_REPLAY = getattr(_core, "_try_fast_graph_replay", None)
#: Cached non-blocking flush for pending post-replay ops.
_FLUSH_PENDING_NON_KEPT = getattr(_core, "_flush_pending_non_kept", None)
#: Monotonic node-id counter for identifying capture-local intermediates.
_TOTAL_NODE_ID = getattr(_core, "_total_node_id", None)
#: Event-fenced PTDS relay for executing CUDA graph replay transactions atomically.
_CUDA_USER_STREAM_GET_CURRENT = getattr(_core, "_cuda_user_stream_get_current", None)
_CUDA_LEGACY_PTDS_ENTER = getattr(_core, "_cuda_legacy_ptds_enter", None)
_CUDA_LEGACY_PTDS_LEAVE = getattr(_core, "_cuda_legacy_ptds_leave", None)


#: Ops whose output depends on more than their inputs. A captured graph
#: replays the values it recorded, so a graph containing one of these is not
#: re-runnable at all and capture refuses rather than repeating a draw.
_NONDETERMINISTIC_OPS = ("random", "curand_random", "hiprand_random")


_capture_state = threading.local()


def _push_trace_mask_terms():
    stack = getattr(_capture_state, "mask_terms_stack", None)
    if stack is None:
        stack = []
        _capture_state.mask_terms_stack = stack
    stack.append({})


def _pop_trace_mask_terms():
    stack = getattr(_capture_state, "mask_terms_stack", None)
    if stack:
        stack.pop()


def _current_trace_mask_terms():
    stack = getattr(_capture_state, "mask_terms_stack", None)
    return stack[-1] if stack else None
_module_regions = ContextVar("module regions", default=None)
_live_replays = weakref.WeakSet()
_runtime_exiting = False


def _prepare_runtime_exit(release_resources):
    """Retire global inference captures before native runtime cleanup.

    On successful exit the caller has already waited for submitted device
    work. Releasing the marks and graph handles must not execute the kept
    graph again, or evaluate any unrelated lazy output. On an error exit the
    device context may already be lost; only disable subsequent native work
    in the destructor and let process teardown reclaim the remaining state.
    """
    global _runtime_exiting
    if _runtime_exiting:
        return
    _runtime_exiting = True
    if release_resources:
        for replay in list(_live_replays):
            replay._discard_capture_without_execution()


def _release_capture_on_gc(owner):
    # A capture keeps executor nodes alive. Release them during ordinary GC
    # without leaking reentrant frontend changes into the caller's Context.
    # Once teardown begins the native graph and allocator may already be gone.
    try:
        if not _runtime_exiting and not sys.is_finalizing():
            copy_context().run(owner.invalidate)
    except Exception:
        # The constructor may have failed before installing all resources.
        pass


def graph_replay_barrier(reason):
    """Refuse replay capture containing an opaque operation or foreign write."""
    for reasons in getattr(_capture_state, "stack", ()):
        if not reasons:
            reasons.append(str(reason))


def capture_barrier_entry_id():
    """Return the node-id floor for the active barrier scope, or None."""
    ids = getattr(_capture_state, "entry_ids", ())
    return ids[-1] if ids else None


@contextmanager
def _capture_barriers():
    previous = getattr(_capture_state, "stack", ())
    prev_ids = getattr(_capture_state, "entry_ids", ())
    reasons = []
    entry_id = _TOTAL_NODE_ID() if _TOTAL_NODE_ID is not None else None
    _capture_state.stack = previous + (reasons,)
    _capture_state.entry_ids = prev_ids + (entry_id,)
    try:
        yield reasons
    finally:
        _capture_state.stack = previous
        _capture_state.entry_ids = prev_ids


class _no_auto:
    """Run a module call without the automatic policy looking at it.

    Everything in here calls the module directly, and those calls re-enter
    `Module.__call__` at depth 0 -- where the automatic policy engages. Left
    alone, an explicit `jt.graph_replay(model)` would end up with a second,
    automatic capture of the same module nested inside its own, and the two
    would take turns answering with each other's buffers.
    """

    __slots__ = ("_call_state", "_depth", "_regions")

    def __enter__(self):
        from jittor._core.module import _CALL_STATE
        self._call_state = _CALL_STATE
        self._depth = _CALL_STATE.depth
        _CALL_STATE.depth = self._depth + 1
        self._regions = _module_regions.set(None) if _module_regions.get() is not None else None
        return self

    def __exit__(self, *exc):
        self._call_state.depth = self._depth
        if self._regions is not None:
            _module_regions.reset(self._regions)
        return False


class _Capture:
    __slots__ = ("inputs", "host_inputs", "outputs", "template", "params", "bindings",
                 "training", "amp_state", "use_cuda", "device_id",
                 "signature", "other_refs", "graph_bytes", "output_bytes")


class _Unreplayable(Exception):
    """A module result the capture cannot hand back; the message says why."""


import dataclasses as _dataclasses

_MISSING_FIELD = object()
_FROZEN_DC_MAX_DEPTH = 16


def _is_frozen_scalar_or_value(value, depth):
    if value is None or type(value) in (int, float, bool, str):
        return True
    if depth >= _FROZEN_DC_MAX_DEPTH:
        return False
    if type(value) is tuple:
        return all(_is_frozen_scalar_or_value(x, depth + 1) for x in value)
    return _is_frozen_value_dataclass(value, depth + 1)


def _is_frozen_value_dataclass(value, _depth=0):
    if _depth >= _FROZEN_DC_MAX_DEPTH or isinstance(value, jt.Var):
        return False
    cls = type(value)
    params = getattr(cls, "__dataclass_params__", None)
    if params is None or not getattr(params, "frozen", False):
        return False
    if cls.__getattribute__ is not object.__getattribute__ or getattr(cls, "__getattr__", None) is not None:
        return False
    if not all(base is object or _dataclasses.is_dataclass(base) for base in cls.__mro__):
        return False
    fields = _dataclasses.fields(cls)
    field_names = {f.name for f in fields}
    inst_dict = getattr(value, "__dict__", None)
    if inst_dict is not None and not (set(inst_dict.keys()) <= field_names):
        return False
    for base in cls.__mro__:
        if base is object:
            continue
        slots = base.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot not in ("__dict__", "__weakref__") and slot not in field_names:
                return False
    for f in fields:
        fv = getattr(value, f.name, _MISSING_FIELD)
        if fv is _MISSING_FIELD:
            return False
        if not _is_frozen_scalar_or_value(fv, _depth + 1):
            return False
    return True

def _spec(value, seen_vars=None, other_out=None):
    """What has to match for a captured graph to still answer for `value`."""
    if isinstance(value, jt.Var):
        if seen_vars is not None:
            key = id(value)
            alias = seen_vars.get(key)
            if alias is not None:
                return ("var_alias", alias)
            seen_vars[key] = len(seen_vars)
        return ("var", type(value), tuple(value.shape), str(value.dtype))
    if value is None or isinstance(value, (int, float, bool, str)):
        if isinstance(value, float):
            return ("scalar", type(value).__name__, _struct.pack(">d", float(value)))
        return ("scalar", type(value).__name__, value)
    if type(value) in (tuple, list):
        return (type(value).__name__,) + tuple(_spec(v, seen_vars, other_out) for v in value)
    if type(value) is dict:
        return ("dict",) + tuple((k, _spec(v, seen_vars, other_out)) for k, v in value.items())
    if _is_frozen_value_dataclass(value):
        return ("frozen_dc", type(value), tuple((f.name, _spec(getattr(value, f.name), seen_vars, other_out)) for f in _dataclasses.fields(type(value))))
    if other_out is not None:
        other_out.append(value)
    return ("other", type(value).__name__, id(value))


def _signature(args, kwargs=None, other_out=None):
    seen_vars = {}
    if not kwargs:
        return tuple(_spec(a, seen_vars, other_out) for a in args)
    return (tuple(_spec(a, seen_vars, other_out) for a in args),
            tuple((k, _spec(v, seen_vars, other_out)) for k, v in kwargs.items()))


def _input_vars(value, out, _seen=None):
    """Every unique Var in `value`, in the order `_map_inputs` first visits them."""
    if _seen is None:
        _seen = set()
    if isinstance(value, jt.Var):
        key = id(value)
        if key not in _seen:
            _seen.add(key)
            out.append(value)
    elif type(value) in (tuple, list):
        for v in value:
            _input_vars(v, out, _seen)
    elif type(value) is dict:
        for v in value.values():
            _input_vars(v, out, _seen)
    return out


def _map_inputs(value, fn, _memo=None):
    """`value` with each unique Var replaced by `fn(var)` (preserving aliases).

    Only the plain containers are walked, the same ones `_spec` describes:
    anything else is matched by identity, so a Var hidden inside it is a
    constant of the capture, exactly as a closure variable would be.
    """
    if _memo is None:
        _memo = {}
    if isinstance(value, jt.Var):
        key = id(value)
        mapped = _memo.get(key)
        if mapped is None:
            mapped = _memo[key] = fn(value)
        return mapped
    if type(value) in (tuple, list):
        return type(value)(_map_inputs(v, fn, _memo) for v in value)
    if type(value) is dict:
        return {k: _map_inputs(v, fn, _memo) for k, v in value.items()}
    return value


def _plain_output_state(value):
    """State of a Python value object with ordinary allocation and copying."""
    cls = type(value)
    if any(getattr(cls, name, None) is not getattr(object, name, None) for name in (
        "__new__", "__getattribute__", "__setattr__", "__getstate__", "__setstate__",
        "__reduce__", "__reduce_ex__", "__copy__", "__del__",
    )):
        return None
    hierarchy = cls.__mro__
    if any(base.__dict__.get("__slots__") for base in hierarchy):
        return None
    descriptor = next((base.__dict__["__dict__"] for base in hierarchy
                       if "__dict__" in base.__dict__), None)
    if isinstance(descriptor, GetSetDescriptorType):
        return descriptor.__get__(value, cls) or None
    return None


def _output_template(value, leaves, index, passthrough=(), active=None):
    """Describe `value` as a tree over `leaves`, the distinct Vars it holds.

    What a module returns is rarely a lone Var: `nn.LSTM` returns a tuple, a
    diffusers UNet an output dataclass, a transformers model a `ModelOutput`
    (a dict subclass that is also a dataclass). The graph only needs the Vars;
    the rest is rebuilt around fresh ones on every call.

    An object that is none of these may still come back if it is one the
    caller passed in (`passthrough`, ids): Transformers' decode step returns
    the very `StaticCache` it was handed, whose tensors it updated in place.
    It is returned as it is -- a step capture tracks those updates as state.
    """
    if isinstance(value, jt.Var):
        i = index.get(id(value))
        if i is None:
            i = index[id(value)] = len(leaves)
            leaves.append(value)
        return ("var", i)
    if value is None or isinstance(value, (bool, int, float, str)):
        return ("const", value)
    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        raise _Unreplayable("the module returned a cyclic result, which replay cannot rebuild")
    active.add(identity)
    try:
        return _output_container(value, leaves, index, passthrough, active)
    finally:
        active.remove(identity)


def _output_container(value, leaves, index, passthrough, active):
    def visit(child):
        return _output_template(child, leaves, index, passthrough, active)

    if type(value) in (tuple, list):
        return ("seq", type(value), [visit(child) for child in value])
    if isinstance(value, tuple) and hasattr(type(value), "_fields"):
        return ("namedtuple", type(value), [visit(child) for child in value])
    if isinstance(value, dict):
        return ("dict", value, [(key, visit(child)) for key, child in value.items()])
    if _dataclasses.is_dataclass(value) and not isinstance(value, type):
        return ("dataclass", value,
                [(field.name, visit(getattr(value, field.name))) for field in _dataclasses.fields(value)])
    if id(value) in passthrough:
        if isinstance(passthrough, dict):
            return ("var", passthrough[id(value)])
        return ("const", value)
    pytree = sys.modules.get("torch.utils._pytree")
    node = getattr(pytree, "SUPPORTED_NODES", {}).get(type(value))
    if node is not None:
        children, context = node.flatten_fn(value)
        return ("pytree", node.unflatten_fn, context, [visit(child) for child in children])
    torch = sys.modules.get("torch")
    # Device descriptors have read-only type/index fields. Their context
    # manager state lives on the calling thread, outside the descriptor.
    if (isinstance(value, type) or type(value) is getattr(torch, "dtype", None)
            or type(value) is getattr(torch, "device", None)):
        return ("const", value)
    state = _plain_output_state(value)
    if state is not None:
        return ("state", type(value), [(name, visit(child)) for name, child in state.items()])
    raise _Unreplayable(f"the module returned a {type(value).__name__}, which "
                        "replay cannot rebuild")


def _object_ids(value, seen=None):
    """The ids of `value` and of everything inside its plain containers."""
    seen = set() if seen is None else seen
    seen.add(id(value))
    if type(value) in (tuple, list):
        for v in value:
            _object_ids(v, seen)
    elif type(value) is dict:
        for v in value.values():
            _object_ids(v, seen)
    return seen


def _rebuild(template, values):
    kind = template[0]
    if kind == "var":
        return values[template[1]]
    if kind == "const":
        return template[1]
    if kind == "seq":
        return template[1](_rebuild(t, values) for t in template[2])
    if kind == "namedtuple":
        return template[1](*[_rebuild(t, values) for t in template[2]])
    if kind == "pytree":
        return template[1]([_rebuild(child, values) for child in template[3]], template[2])
    if kind == "state":
        result = object.__new__(template[1])
        vars(result).update((name, _rebuild(child, values)) for name, child in template[2])
        return result
    if kind == "dict":
        if type(template[1]) is dict:
            return {k: _rebuild(t, values) for k, t in template[2]}
        # A dict subclass -- `ModelOutput`, diffusers' `BaseOutput` -- keeps
        # its fields both as items and as attributes, and assigning an item
        # updates both; a copy of the captured object keeps whatever else it
        # carries.
        result = _copy.copy(template[1])
        for k, t in template[2]:
            result[k] = _rebuild(t, values)
        return result
    result = _copy.copy(template[1])
    for name, t in template[2]:
        object.__setattr__(result, name, _rebuild(t, values))
    return result


def _compile_rebuilder(template):
    """Compile a low-overhead closure equivalent to ``_rebuild(template, values)``.

    Avoids per-call recursive dispatch and ``copy.copy`` overhead on common
    structured outputs such as HuggingFace ``ModelOutput`` / Diffusers
    ``BaseOutput`` (``OrderedDict`` subclasses with dataclass fields).
    """
    kind = template[0]
    if kind == "var":
        idx = template[1]
        return lambda values, _i=idx: values[_i]
    if kind == "const":
        val = template[1]
        return lambda values, _v=val: _v
    if kind == "seq":
        cls = template[1]
        children = tuple(_compile_rebuilder(t) for t in template[2])
        if cls is tuple:
            if len(children) == 2:
                c0, c1 = children
                return lambda values, _c0=c0, _c1=c1: (_c0(values), _c1(values))
            return lambda values, _cs=children: tuple(c(values) for c in _cs)
        if cls is list:
            return lambda values, _cs=children: [c(values) for c in _cs]
        return lambda values, _cls=cls, _cs=children: _cls(c(values) for c in _cs)
    if kind == "namedtuple":
        cls = template[1]
        children = tuple(_compile_rebuilder(t) for t in template[2])
        return lambda values, _cls=cls, _cs=children: _cls(*(c(values) for c in _cs))
    if kind == "dict":
        proto = template[1]
        cls = type(proto)
        items = tuple((k, _compile_rebuilder(t)) for k, t in template[2])
        if cls is dict:
            return lambda values, _it=items: {k: c(values) for k, c in _it}
        has_slots = any(base.__dict__.get("__slots__") for base in cls.__mro__)
        proto_dict = getattr(proto, "__dict__", None)
        if (not has_slots and isinstance(proto_dict, dict)
                and getattr(cls, "__copy__", None) is None
                and len(proto) == len(items)):
            base_new = None
            if issubclass(cls, _OrderedDict) and cls.__new__ is _OrderedDict.__new__:
                base_new = _OrderedDict.__new__
            elif cls.__new__ is dict.__new__:
                base_new = dict.__new__
            if base_new is not None:
                saved_attrs = dict(proto_dict)
                if saved_attrs:
                    def _build_dict_sub(values, _new=base_new, _cls=cls,
                                        _attrs=saved_attrs, _it=items):
                        res = _new(_cls)
                        res.__dict__.update(_attrs)
                        for k, c in _it:
                            res[k] = c(values)
                        return res
                    return _build_dict_sub
                def _build_dict_sub_noattrs(values, _new=base_new, _cls=cls, _it=items):
                    res = _new(_cls)
                    for k, c in _it:
                        res[k] = c(values)
                    return res
                return _build_dict_sub_noattrs
        return lambda values, _proto=proto, _it=items: _rebuild_dict_copy(_proto, _it, values)
    return lambda values, _tmpl=template: _rebuild(_tmpl, values)


def _rebuild_dict_copy(proto, items, values):
    result = _copy.copy(proto)
    for k, c in items:
        result[k] = c(values)
    return result


def _native_dtype(var):
    """The native dtype, also for a frontend tensor that reports its own."""
    native = getattr(type(var), "_frontend_native_dtype", None)
    if native is not None:
        return str(native.__get__(var, type(var)))
    return var.dtype


def _dense(var):
    """`var`, or a dense copy of it made inside the graph being captured.

    Every replay copies a capture's results out as raw bytes. A strided one
    -- a channels-last activation read as NCHW -- would have that copy build a
    densifying op on top of the kept graph first, and syncing it re-ran the
    whole graph: an SD1.5 VAE decode executed every kernel twice.
    """
    return var if var._storage_is_contiguous() else jt.contiguous(var)


def _empty_like(var):
    """A materialized, uninitialized Var shaped, typed and placed like `var`.

    Of `var`'s own Python type, not a plain Var: under the torch frontend the
    module's code calls tensor methods that only the frontend type has, and a
    caller expects the result type it would have got from the module. And on
    `var`'s placement: an explicitly placed tensor next to one the runtime
    placed is refused by the first op that sees both.
    """
    token = _core._set_tensor_frontend_type(type(var))
    placement = None
    construction = None
    try:
        backend = var.placement_backend
        if backend >= 0:
            device = max(int(var.device_id), 0)
            placement = _core._set_tensor_placement(backend, device)
            # Native constructors do not run inside a frontend binding scope.
            # Preserve construction placement too: otherwise a private copy
            # of an explicit CPU input is silently allocated on ambient ACL.
            construction = _core._set_construction_placement(backend, device)
        try:
            with _device_scope_like(var):
                result = jt.empty(var.shape, _native_dtype(var))
        finally:
            if placement is not None:
                _core._restore_construction_placement(construction)
                _core._reset_tensor_placement(placement)
    finally:
        _core._reset_tensor_frontend_type(token)
    # A capture computes on these copies, so what the graph decides from an
    # input's requires_grad it must decide the same way from its copy: a float
    # mask built from a copy that asked for a gradient kept the fused attention
    # kernels out of every captured Transformers step.
    if not var.requires_grad and result.requires_grad:
        result.requires_grad = False
    result.sync(False, False)
    return result


def _device_scope_like(var):
    """Allocate inside this block on ``var``'s device, not the ambient one."""
    device = int(var.device_id) if isinstance(var, jt.Var) else -1
    if device < 0:
        return _nullcontext()
    return jt.flag_scope(device_id=device)


def _training(module):
    is_training = getattr(module, "is_training", None)
    if callable(is_training):
        return bool(is_training())
    return bool(getattr(module, "training", False))


def _module_vars(module):
    """Parameter and registered-buffer holders, including child modules.

    A holder shared by the two views is guarded once. Distinct holders can
    point at the same Var and later be rebound independently, so deduplicate
    by holder identity rather than ``var_ptr``.
    """
    parameters = getattr(module, "parameters", None)
    leaves = list(parameters()) if callable(parameters) else []
    buffers = getattr(module, "named_buffers", None)
    if callable(buffers):
        leaves.extend(v for _, v in buffers(recurse=True))
    seen, result = set(), []
    for leaf in leaves:
        if id(leaf) not in seen:
            seen.add(id(leaf))
            result.append(leaf)
    return result


def _iter_module_role_vars(module, role):
    """Yield ``(qualified_name, var)`` for every registered parameter or buffer, preserving aliases."""
    method_name = "named_parameters" if role == "param" else "named_buffers"
    kind = "parameters" if role == "param" else "buffers"
    fn = getattr(module, method_name, None)
    if callable(fn):
        try:
            return fn(recurse=True, remove_duplicate=False)
        except TypeError:
            pass
    iter_named = getattr(module, "_iter_named_vars", None)
    if callable(iter_named):
        return iter_named(kind, recurse=True, remove_duplicate=False)
    if callable(fn):
        return fn(recurse=True)
    if role == "param":
        params = getattr(module, "parameters", None)
        if callable(params):
            return ((str(i), v) for i, v in enumerate(params()))
    return ()


def _module_var_bindings(module):
    """Named parameter and buffer binding snapshot, preserving shared aliases."""
    bindings = []
    holders = []
    for role in ("param", "buffer"):
        for name, v in _iter_module_role_vars(module, role):
            if v is None:
                bindings.append((role, name, None, None, None, None))
            else:
                holders.append(v)
                bindings.append((role, name, id(v), v.id, v.var_ptr, v._saved_storage_version()))
    return bindings, holders


class _ModuleBindings:
    """Guard current module attribute/container bindings and training modes.

    Guarding only the captured Var holders misses attribute rebinding such as
    ``m.bias = jt.array(...)`` or ``m.weights[0] = fresh_var``, which leaves
    the old holder intact while routing future eager calls to the new Var.
    Uses weak references to modules so automatic weak replays never retain a
    module tree.
    """

    __slots__ = ("entries", "containers", "custom")

    def __init__(self, module):
        from jittor._core.module import _walk
        entries = []
        containers = []
        custom = []
        default_is_training = jt.Module.is_training
        default_var_attrs = jt.Module._var_attrs
        if isinstance(module, jt.Module):
            walk_iter = _walk(module)
        else:
            walk_iter = (("", module),)
        for _, child in walk_iter:
            child_ref = weakref.ref(child)
            attrs = getattr(child, "__dict__", None)
            if attrs is None:
                entries.append((child_ref, False, _training(child), None, (), (), (), ()))
                continue
            fast_mode = getattr(type(child), "is_training", None) is default_is_training
            mode = bool(attrs.get("is_train", True)) if fast_mode else _training(child)
            var_slots = []
            mod_slots = []
            none_slots = []
            other_keys = []
            for key, value in attrs.items():
                if isinstance(value, jt.Var):
                    var_slots.append((key, value))
                elif isinstance(value, jt.Module):
                    mod_slots.append((key, weakref.ref(value)))
                elif value is None:
                    none_slots.append(key)
                else:
                    other_keys.append(key)
            entries.append((
                child_ref,
                fast_mode,
                mode,
                frozenset(attrs.keys()),
                tuple(var_slots),
                tuple(mod_slots),
                tuple(none_slots),
                tuple(other_keys),
            ))
            layers = attrs.get("layers")
            if isinstance(layers, dict):
                containers.append((
                    child_ref,
                    "layers",
                    tuple(layers.keys()),
                    tuple(weakref.ref(v) if isinstance(v, jt.Module) else v
                          for v in layers.values()),
                ))
            params = attrs.get("params")
            if isinstance(params, dict):
                containers.append((
                    child_ref,
                    "params",
                    tuple(params.keys()),
                    tuple(params.values()),
                ))
            values = attrs.get("_values")
            if isinstance(values, dict):
                containers.append((
                    child_ref,
                    "_values_dict",
                    tuple(values.keys()),
                    tuple(values.values()),
                ))
            elif isinstance(values, list):
                containers.append((
                    child_ref,
                    "_values_list",
                    None,
                    tuple(values),
                ))
            var_attrs_fn = getattr(type(child), "_var_attrs", None)
            if (var_attrs_fn is not None
                    and var_attrs_fn is not default_var_attrs
                    and not (isinstance(params, dict) and type(child).__name__ == "ParameterList")
                    and not (isinstance(values, (list, dict)) and "_values" in attrs)):
                custom.append((child_ref, tuple(child._var_attrs())))
        self.entries = tuple(entries)
        self.containers = tuple(containers)
        self.custom = tuple(custom)

    def valid(self):
        for (child_ref, fast_mode, mode, expected_keys,
             var_slots, mod_slots, none_slots, other_keys) in self.entries:
            child = child_ref()
            if child is None:
                return False
            if expected_keys is None:
                if _training(child) != mode:
                    return False
                continue
            attrs = child.__dict__
            cur_mode = bool(attrs.get("is_train", True)) if fast_mode else _training(child)
            if cur_mode != mode:
                return False
            for key, expected in var_slots:
                if attrs.get(key) is not expected:
                    return False
            for key, mod_ref in mod_slots:
                mod = mod_ref()
                if mod is None or attrs.get(key) is not mod:
                    return False
            for key in none_slots:
                if attrs.get(key, _MISSING) is not None:
                    return False
            for key in other_keys:
                if isinstance(attrs.get(key), (jt.Var, jt.Module)):
                    return False
            if attrs.keys() != expected_keys:
                for key, value in attrs.items():
                    if key not in expected_keys and isinstance(value, (jt.Var, jt.Module)):
                        return False
        for child_ref, kind, keys, expected_vals in self.containers:
            child = child_ref()
            if child is None:
                return False
            attrs = child.__dict__
            if kind == "layers":
                cur = attrs.get("layers")
                if not isinstance(cur, dict) or len(cur) != len(keys) or tuple(cur.keys()) != keys:
                    return False
                for val, exp in zip(cur.values(), expected_vals):
                    if isinstance(exp, weakref.ReferenceType):
                        if val is not exp():
                            return False
                    elif val is not exp:
                        return False
            elif kind == "params":
                cur = attrs.get("params")
                if not isinstance(cur, dict) or len(cur) != len(keys) or tuple(cur.keys()) != keys:
                    return False
                for val, exp in zip(cur.values(), expected_vals):
                    if val is not exp:
                        return False
            elif kind == "_values_dict":
                cur = attrs.get("_values")
                if not isinstance(cur, dict) or len(cur) != len(keys) or tuple(cur.keys()) != keys:
                    return False
                for val, exp in zip(cur.values(), expected_vals):
                    if val is not exp:
                        return False
            else:
                cur = attrs.get("_values")
                if not isinstance(cur, list) or len(cur) != len(expected_vals):
                    return False
                for val, exp in zip(cur, expected_vals):
                    if val is not exp:
                        return False
        for child_ref, expected_attrs in self.custom:
            child = child_ref()
            if child is None:
                return False
            cur_attrs = child._var_attrs()
            if len(cur_attrs) != len(expected_attrs):
                return False
            for (k1, v1), (k2, v2) in zip(cur_attrs, expected_attrs):
                if k1 != k2 or v1 is not v2:
                    return False
        return True


def _sync_result(output):
    """Finish whatever a module returned, whatever its structure.

    Calling ``.sync()`` on the return value directly assumed a single Var, and
    every multi-output module raised ``AttributeError: 'tuple' object has no
    attribute 'sync'`` from inside auto-replay instead: ``nn.RNN``,
    ``nn.LSTM`` and ``nn.GRU`` all return ``(output, hidden)``.
    """
    leaves = []
    try:
        _output_template(output, leaves, {})
    except _Unreplayable:
        pass
    if leaves:
        jt.sync(leaves)


class _WorkingSet:
    """What a call holds at its most, beyond what was live when it started.

    What a device recording of it keeps: while recording, a block the call
    frees is handed to a later allocation of the same recording, so the
    recording holds one call's peak, not every buffer the call touched. The
    bound used to count the latter, every byte the pools handed out: 640 MiB
    for BERT-base inference at batch 1, whose recording holds 12 MiB, and
    3.5 GiB for a Qwen3-0.6B 2048-token prefill holding 47 MiB -- both refused
    a recording they could well afford.
    """

    __slots__ = ("start",)

    def __init__(self):
        self.start = [(device, _core._device_memory_window_start(device))
                      for device in range(-1, _core.get_device_count())]

    def bytes(self):
        return sum(_core._device_memory_window_peak(device) - live
                   for device, live in self.start)


def _graph_has_nondeterministic_op():
    """True if anything still pending draws random numbers."""
    try:
        graphs = jt.dump_all_graphs()
    except Exception:
        # Introspection is a debug entry point; if it is unavailable, say so
        # by refusing the capture rather than replaying an unknown graph.
        return True
    for node in getattr(graphs, "nodes_info", ()):
        text = node if isinstance(node, str) else str(node)
        for name in _NONDETERMINISTIC_OPS:
            if name in text:
                return True
    return False


class GraphReplay:
    """A callable that re-runs `module`'s captured graph. See the module docstring."""

    def __init__(self, module, *example_inputs, measure=False, weak=False,
                 max_retained_bytes=None, _python_state=None):
        """`measure=True` times replay against eager once and refuses if it loses.

        Off by default, because the measurement does not leave the process as
        it found it: after it runs, every replay executes 219 kernels instead
        of 132 (nsys), and the wrapper measures 1.53 ms a call instead of 1.18.
        Where those extra kernels come from was not isolated -- capturing only
        the requested graph, sweeping pending work, and `jt.gc()` afterwards
        all left it unchanged -- so rather than ship a safety check that costs
        30% of what it is protecting, it is opt-in and the caller is told to
        A/B their own model instead.
        """
        # The automatic policy keeps its state on the module, so holding the
        # module back would be a cycle -- and a captured graph is never
        # finished by itself, so until something releases it the whole graph
        # stays pending and later batches sweep it up. Measured: an inference
        # phase left 417 Vars alive after its model was dropped, and the
        # training phase that followed in the same process went 6.57 -> 7.35 ms.
        # A weak reference lets the capture die with the module it belongs to.
        if weak:
            self._module_ref = weakref.ref(module)
            self._module_held = None
        else:
            self._module_ref = None
            self._module_held = module
        self._capture = None
        self._refused = None
        self._worth_it = None if measure else True
        self._python_state = _python_state
        # What a device recording may keep allocated; None for no bound. The
        # automatic policy sets one (`auto_graph_replay_retain_bytes`): it
        # engages on its own, and a recording holds every intermediate.
        self._max_retained_bytes = max_retained_bytes
        self._graph_bytes = 0
        self._pending_out_bytes = 0
        # The device-side recording of a replay, once there is one. Replaying
        # through the executor still costs about 4 us of host time per
        # operator -- the plan walk, the per-operator scopes, the allocation
        # check, the launch -- and a decode step has of the order of a hundred
        # operators. A recorded graph pays that once, at capture, and every
        # later call is a single launch: measured 2.24 us for a whole step.
        self._cuda_graph = 0
        self._graph_has_host_prefix = False
        self._graph_host_prefix_bytes = 0
        self._graph_out = None
        self._graph_refused = None
        self._fast_replay = None
        self._fast_rebuilder = None
        self._fast_input_bytes = 0
        # When to record next (a replay count), and how often a recording has
        # been dropped because a leaf it read moved.
        self._record_at = 3
        self._rerecords = 0
        self.stats = {"captured": 0, "replayed": 0, "rebuilt": 0, "graph": 0}
        # `jt.profile` reports these counters and any refusal for the region.
        from jittor.profiling import register_replay_source
        register_replay_source(self)
        _live_replays.add(self)
        if example_inputs:
            self(*example_inputs)

    @property
    def _module(self):
        """The wrapped module, or None once a weakly-held one has gone."""
        if self._module_ref is not None:
            return self._module_ref()
        return self._module_held

    def __del__(self):
        _release_capture_on_gc(self)

    # -- capture -------------------------------------------------------
    def _params(self):
        return _module_vars(self._module)

    def _capture_now(self, args, kwargs=None):
        kwargs = kwargs or {}
        params = self._params()
        given = _input_vars((args, kwargs), [])
        # Every leaf the graph reads must already be materialized: a re-run
        # re-executes whatever is still pending, including a leaf's own
        # producer, whose host staging is gone by then.
        for leaf in given + params:
            if isinstance(leaf, jt.Var):
                leaf.sync(True, False)

        # The graph is built on private copies of the inputs, never on the
        # caller's Vars. Otherwise an argument that *is* the Var the capture
        # was taken with skips the input copy -- and with no input written the
        # graph does not re-execute, so the call hands back whatever the
        # previous input produced. Correct-looking, silently wrong, and it
        # only shows when the same Var comes round again.
        #
        # On the argument's device, not the ambient one. `jt.empty` follows
        # the ambient `device_id`, so a module whose tensors live anywhere else
        # -- which is how a multi-device server drives one -- got a device-0
        # copy of a device-1 input, and the very first op inside the module
        # was handed a mix that `dispatch_context` refuses: "Expected all
        # inputs to be on the same device, but found 0 and 1".
        def private_copy(value):
            copy = _empty_like(value)
            copy._mark_capture_dynamic()
            copy._copy_into(value)
            return copy
        private_args, private_kwargs = _map_inputs((args, kwargs), private_copy)
        private_inputs = _input_vars((private_args, private_kwargs), [])
        private_ptrs = [v.var_ptr for v in private_inputs]

        before = jt.flags.keep_graph
        # 2, not 1: the graph stays re-runnable, but an intermediate's memory
        # goes back once the run has no further use for it, so a capture holds
        # what a normal call peaks at rather than the sum of everything it
        # allocates.
        jt.flags.keep_graph = 2
        # Built whole, as a replay runs it. CUDA's auto-flush otherwise
        # launches the traced call in pieces, and every piece's results stay
        # held for the rest of the kept graph: an SD1.5 VAE decode, cut five
        # times by the view ops of channels-last activations, captured 0.5 GB
        # above its eager peak.
        flush_before = jt.flags.auto_flush_ops
        async_flush_before = jt.flags.async_flush_ops
        jt.flags.auto_flush_ops = 0
        jt.flags.async_flush_ops = 0
        rank_before = jt.flags.auto_compile_shapes_rank
        if rank_before > 4:
            jt.flags.auto_compile_shapes_rank = 4
        readbacks = _core._host_readback_count()
        _push_trace_mask_terms()
        _TRACING[0] += 1
        try:
            with _capture_barriers() as barriers, _no_auto(), jt.no_grad():
                output = self._module(*private_args, **private_kwargs)
                if [v.var_ptr for v in private_inputs] != private_ptrs:
                    self._refused = (
                        "the traced call performed an in-place storage update on a tensor "
                        "argument, which graph replay cannot reproduce")
                    return None
                if barriers:
                    self._refused = "the traced call contains an opaque operation: " + barriers[0]
                    return None
                if _core._host_readback_count() != readbacks:
                    self._refused = ("the traced call read a value back to the host, so its "
                                     "path depends on tensor values and cannot be replayed")
                    return None
                outputs = []
                try:
                    template = _output_template(output, outputs, {},
                                                _object_ids((args, kwargs)))
                except _Unreplayable as exc:
                    self._refused = str(exc)
                    return None
                if _core._host_readback_count() != readbacks or barriers:
                    self._refused = "output flattening must not read tensors or execute opaque operations"
                    return None
                if not outputs:
                    self._refused = "the module returned no Var"
                    return None
                outputs[:] = [_dense(o) for o in outputs]
                if _graph_has_nondeterministic_op():
                    self._refused = "the graph draws random numbers, so a replay would repeat them"
                    return None
                private_inputs = _input_vars((private_args, private_kwargs), [])
                guarded_leaves = [p for p in params if isinstance(p, jt.Var)]
                _core._fold_graph_constants(outputs, private_inputs, guarded_leaves)
                # Measure the captured call's own working set (after all inputs
                # and parameters are materialized, with weak_sync=False and
                # keep_graph=2 matching recording block reuse). Measuring on the
                # earlier warm-up call included lazy parameter initializations
                # and unrelated pending work swept by weak sync.
                working = _WorkingSet()
                # These vars' own graph and nothing else. A plain `sync()` is a
                # weak sync: it also sweeps in whatever other holder vars happen
                # to be pending, and with `keep_graph` on those become part of
                # what the capture keeps alive and re-runs on every single
                # replay. Measured through nsys, a capture taken with unrelated
                # work pending executed 219 kernels a call instead of 132.
                jt.sync(outputs, False, False)
                graph_bytes = max(0, working.bytes())
            if any(o.is_finished for o in outputs):
                # Nothing outside this method has touched the graph yet, so
                # what can have finished it is the traced call reading a value
                # back -- its python path then depends on tensor values and the
                # next call's path may differ -- or an output that was never
                # computed here at all (an input or a parameter handed back).
                self._refused = ("the traced call read a value back to the host, or "
                                 "returned a Var it did not compute, so it cannot be replayed")
                return None
        finally:
            _TRACING[0] -= 1
            _pop_trace_mask_terms()
            jt.flags.auto_compile_shapes_rank = rank_before
            jt.flags.async_flush_ops = async_flush_before
            jt.flags.auto_flush_ops = flush_before
            jt.flags.keep_graph = before

        cap = _Capture()
        cap.inputs = _input_vars((private_args, private_kwargs), [])
        # A host input the graph copies to the device -- a diffusion
        # timestep, typically -- is read by a recorded graph when it *runs*.
        cap.host_inputs = any(int(v.device_id) < 0 for v in cap.inputs)
        cap.outputs = outputs
        cap.template = template
        # Identity and storage version: an optimizer step, load, or in-place
        # mutation changes the holder's Var or storage version, which must
        # invalidate both the captured graph and any folded constant leaves.
        cap.params = [(p, p.var_ptr, p._saved_storage_version()) for p in params]
        cap.bindings = _ModuleBindings(self._module)
        cap.training = _training(self._module)
        cap.amp_state = (int(jt.flags.amp_reg), _amp_context.torch_autocast_active())
        cap.use_cuda = int(jt.flags.use_cuda)
        cap.device_id = int(jt.flags.device_id)
        other_objs = []
        cap.signature = _signature(args, kwargs, other_objs)
        other_refs = []
        for obj in other_objs:
            try:
                other_refs.append((weakref.ref(obj), True))
            except TypeError:
                other_refs.append((obj, False))
        cap.other_refs = tuple(other_refs)
        cap.graph_bytes = graph_bytes
        cap.output_bytes = sum(o.numel() * _element_size(o.dtype) for o in outputs)
        return cap

    # -- guards --------------------------------------------------------
    def _stale(self, cap, args, kwargs=None):
        # The decisive one, and the only one that would otherwise be silent:
        # a finished graph still *answers*, with whatever it last computed.
        # Reading a value out of the captured output finishes it (the fetch
        # runs a batch, and a batch outside `keep_graph` finishes what it
        # collects), so anyone who reaches past this wrapper and reads the
        # captured Var lands here rather than on a stale number.
        for output in cap.outputs:
            if output.is_finished:
                return "the captured graph was finished, most likely by a read"
        cur_others = []
        if _signature(args, kwargs, cur_others) != cap.signature:
            return "the inputs changed shape or dtype"
        if len(cur_others) != len(cap.other_refs):
            return "an identity-keyed argument changed since the graph was captured"
        for cur_obj, (ref, is_weak) in zip(cur_others, cap.other_refs):
            saved = ref() if is_weak else ref
            if saved is not cur_obj:
                return "an identity-keyed argument changed since the graph was captured"
        if (int(jt.flags.amp_reg), _amp_context.torch_autocast_active()) != cap.amp_state:
            return "the AMP or autocast state changed since the graph was captured"
        if int(jt.flags.use_cuda) != cap.use_cuda:
            return "use_cuda changed since the graph was captured"
        if cap.use_cuda and int(jt.flags.device_id) != cap.device_id:
            return "device_id changed since the graph was captured"
        if _training(self._module) != cap.training:
            return "the module changed training mode"
        if not cap.bindings.valid():
            return "a parameter, buffer, or submodule binding changed since the graph was captured"
        for holder, ptr, ver in cap.params:
            if holder.var_ptr != ptr or holder._saved_storage_version() != ver:
                return "a parameter or buffer was replaced since the graph was captured"
        return None

    # -- is it actually faster? ----------------------------------------
    def _time(self, run, keep, rounds=3, per=10):
        """Wall time per call, with the device waited on.

        `keep` says whether the runs being timed are replays. It has to differ
        between the two arms and this is not a detail: with `keep_graph` on for
        the eager arm as well, each of its forwards leaves a graph that is
        never finished, and every later sync collects and re-runs all of them.
        The measurement then made the wrapper permanently 0.35 ms a call slower
        than it is -- 1.53 ms against 1.18 -- which is more than the whole
        difference it was supposed to be measuring.
        """
        best = float("inf")
        before = jt.flags.keep_graph
        jt.flags.keep_graph = 2 if keep else 0
        try:
            for _ in range(per):
                run()
            jt.sync_all(True)
            for _ in range(rounds):
                t0 = time.perf_counter()
                for _ in range(per):
                    run()
                jt.sync_all(True)
                best = min(best, (time.perf_counter() - t0) / per)
        finally:
            jt.flags.keep_graph = before
        return best

    def _measure(self, args, kwargs):
        """Time replay against eager once, and refuse if replay does not win.

        Both arms have to do the same work. That used to need a stand-in Var,
        because `_replay_once` skipped the input copy when handed the very Var
        the capture was taken with -- and with no input written the graph does
        not re-execute, so the call collapsed to copying the output it already
        held. Timed that way a b8s256 forward "replayed" in 6.8 ms against 14.0
        eager. The capture reads private buffers now, so the copy always
        happens and there is nothing left to fake.
        """
        def eager():
            with _no_auto(), jt.no_grad():
                _sync_result(self._module(*args, **kwargs))
        try:
            # No stand-in is needed: the capture reads private buffers, so
            # `_replay_once` copies the input on every call and the graph
            # re-executes whatever Var it is handed.
            # Alternate the two rather than running one and then the other:
            # whichever goes second starts warm, and that bias is worth more
            # than the difference being measured. With prefill refused -- both
            # arms running the very same eager code -- the second measured
            # 1.57 ms against the first's 2.74.
            replay_once = lambda: self._replay_once(self._capture, args, kwargs)
            replayed = rebuilt = float("inf")
            for _ in range(2):
                # The eager arm runs with keep_graph off, which means its final
                # sync_all finishes the capture too -- so take a fresh one
                # before each replay round rather than timing a dead graph.
                if self._capture is None or self._stale(self._capture, args, kwargs):
                    self._capture = self._capture_now(args, kwargs)
                    if self._capture is None:
                        self._worth_it = True
                        return
                replayed = min(replayed, self._time(replay_once, keep=True))
                rebuilt = min(rebuilt, self._time(eager, keep=False))
        except Exception:
            # Timing is an optimization, not a contract. If anything about the
            # measurement fails, keep the capture and let the guards do their
            # job rather than losing the feature to a measurement problem.
            self._worth_it = True
            self.invalidate()
            return
        # Refuse only a real loss, not a tie. A graph where the two are level
        # costs nothing to replay, and a threshold that demanded a win would
        # turn the wrapper off unpredictably on small graphs where the two
        # measurements sit inside each other's noise.
        self._worth_it = replayed < rebuilt * 1.05
        if not self._worth_it:
            self._refused = (f"replay was slower than rebuilding for this graph "
                             f"({replayed * 1e3:.3f} ms against {rebuilt * 1e3:.3f} ms), "
                             f"so every call goes to the module")
        # The measurement ran the graph many times and drained the device
        # around it; take a fresh capture rather than trusting that one.
        self.invalidate()
        # And sweep up. The replay arm drains the device with `keep_graph` on,
        # which leaves *everything* pending at that moment unfinished -- not
        # only the capture -- and an unfinished node is re-run by every later
        # sync. Left behind, that made every subsequent call 0.35 ms slower
        # (1.53 ms against 1.18) for the rest of the process.
        before = jt.flags.keep_graph
        jt.flags.keep_graph = 0
        try:
            jt.sync_all(True)
            jt.gc()
        finally:
            jt.flags.keep_graph = before

    # -- call ----------------------------------------------------------
    # -- device-side recording ------------------------------------------
    def _record_cuda_graph(self, cap):
        """Record one replay as a device graph, so later calls are one launch.

        Taken on a LATER call, never the first: a first execution allocates,
        compiles and asks the driver questions, and a recording allows none of
        those. By the time this runs the same graph has already executed at
        least twice, so every buffer is in place and every kernel is built.

        The results land in buffers of this wrapper's own (`_graph_out`),
        outside the captured graph, because a recording re-issues fixed
        pointers: the call still hands the caller fresh Vars, copied from
        those buffers without re-running anything.

        Refusal is not an error. Anything the recording cannot contain leaves
        `_graph_refused` set and every later call replays through the executor,
        which is what it did before.
        """
        if not _core.graph_capture_supported():
            self._graph_refused = "this build cannot record device graphs"
            return False
        host = _core.graph_host_work(cap.outputs)
        prefix_bytes = _core.graph_host_prefix_bytes(cap.outputs) if host else 0
        if host and prefix_bytes < 0:
            self._graph_refused = ("part of the graph runs on the host (%s), without "
                                   "an admissible explicit CPU prefix" % host)
            return False
        limit = self._max_retained_bytes
        if host and limit and self._graph_bytes + prefix_bytes > limit:
            self._graph_refused = (
                "a recording with its host prefix would keep %.1f MiB alive, "
                "over the %.1f MiB allowed" %
                ((self._graph_bytes + prefix_bytes) / 2**20, limit / 2**20))
            return False
        before = jt.flags.keep_graph
        rank_before = jt.flags.auto_compile_shapes_rank
        # 2, as for a replay: an intermediate's memory goes back after its
        # last use. While recording, the pools hold such a free for the
        # recording and hand the block to a later allocation of the same
        # recording, so the graph keeps what one call peaks at -- the way
        # PyTorch's private graph pool does -- rather than every buffer it
        # touches: an SD1.5 UNet step held 4.2 GB that way against 1.9 GB.
        jt.flags.keep_graph = 2
        if rank_before > 4:
            jt.flags.auto_compile_shapes_rank = 4
        try:
            # Drain first: the recording must contain the step, not the
            # backlog in front of it, and ensure kept output buffers are live
            # before inspecting direct-output eligibility.
            jt.sync(cap.outputs, True, False)
        except Exception as exc:
            self._graph_refused = f"recording raised {type(exc).__name__}: {exc}"
            return False
        finally:
            jt.flags.auto_compile_shapes_rank = rank_before
            jt.flags.keep_graph = before

        out_ids = {id(o) for o in cap.outputs}
        protected_base = (
            list(cap.inputs)
            + [p for p, _, _ in cap.params]
            + [v for v in _core._step_leaf_holders(cap.outputs) if id(v) not in out_ids]
        )
        direct_ptrs = []
        outs = []
        for idx, o in enumerate(cap.outputs):
            prot = protected_base + [other for j, other in enumerate(cap.outputs) if j != idx]
            ptr = _core._cuda_graph_direct_output_ptr(o, prot)
            direct_ptrs.append(ptr)
            outs.append(None if ptr else _empty_like(o))

        jt.flags.keep_graph = 2
        if rank_before > 4:
            jt.flags.auto_compile_shapes_rank = 4
        handle = 0
        direct_moved = False
        try:
            began = (_core.graph_capture_begin_host_prefix(cap.outputs) if host
                     else _core.graph_capture_begin())
            if not began:
                self._graph_refused = "the device refused to start recording"
                return False
            try:
                jt.sync(cap.outputs, False, False)
                # Inside the recording: direct outputs stay in their kept
                # buffers with zero in-graph copy; non-direct outputs copy
                # into wrapper-owned staging buffers.
                for out, src, ptr in zip(outs, cap.outputs, direct_ptrs):
                    if ptr:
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
            return False
        finally:
            jt.flags.auto_compile_shapes_rank = rank_before
            jt.flags.keep_graph = before
        if not handle:
            refusal = _core.graph_capture_refusal()
            if refusal.startswith("retryable: "):
                # Done once per key (a library plan built on a miss): the
                # replay that follows does it, and a later recording finds it.
                self._rerecords += 1
                if self._rerecords < _RERECORD_LIMIT:
                    self._record_at = self.stats["replayed"] + 2
                    return False
                refusal = refusal[len("retryable: "):]
            self._graph_refused = refusal or "the recording contained no device work"
            return False
        if direct_moved:
            _core.graph_release(handle)
            self._graph_refused = "direct graph output moved during recording"
            return False
        for idx, (src, ptr) in enumerate(zip(cap.outputs, direct_ptrs)):
            if ptr:
                ready = _core._make_ready_cuda_graph_output(src)
                if ready is None:
                    _core.graph_release(handle)
                    self._graph_refused = "direct graph output could not be aliased"
                    return False
                outs[idx] = ready
        self._cuda_graph = handle
        self._graph_has_host_prefix = bool(host)
        self._graph_host_prefix_bytes = prefix_bytes if host else 0
        self._graph_out = outs
        _core.graph_bind_leaves(handle, cap.outputs)
        return True

    def _recording_still_valid(self):
        """Drop the recording if a leaf it reads has moved; see graph_bind_leaves.

        Reading a parameter back to the host migrates it, and the recording
        would go on writing the block it left -- no longer the parameter, and
        free for anyone to take. The executor resolves addresses each run, so
        this call goes there, and a later one records again.
        """
        if not _core.graph_leaves_moved(self._cuda_graph):
            return True
        self._drop_recording()
        return False

    def _build_fast_replay(self, cap, args, kwargs):
        self._fast_replay = None
        self._fast_rebuilder = None
        self._fast_input_bytes = 0
        if (not self._cuda_graph or self._graph_out is None
                or self._graph_has_host_prefix or cap.host_inputs
                or cap.bindings.custom or _BUILD_FAST_GRAPH_REPLAY is None):
            return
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
        cap_obj = _BUILD_FAST_GRAPH_REPLAY(
            self._cuda_graph, args, kwargs if kwargs else None,
            cap.inputs, cap.outputs, self._graph_out,
            cap.params, cap.bindings.entries, cap.bindings.containers,
            jt.Module, _amp_context._state,
            int(cap.amp_state[0]), bool(cap.amp_state[1]),
            int(cap.output_bytes), output_kind)
        if cap_obj is not None:
            self._fast_replay = cap_obj
            self._fast_rebuilder = _compile_rebuilder(template) if output_kind == 3 else None
            self._fast_input_bytes = sum(
                v.numel() * _element_size(v.dtype) for v in cap.inputs)

    def _drop_recording(self):
        self._fast_replay = None
        self._fast_rebuilder = None
        self._fast_input_bytes = 0
        _core.graph_release(self._cuda_graph)
        self._cuda_graph = 0
        self._graph_has_host_prefix = False
        self._graph_host_prefix_bytes = 0
        self._graph_out = None
        self._rerecords += 1
        if self._rerecords >= _RERECORD_LIMIT:
            self._graph_refused = "the leaves a recording reads kept moving"
        else:
            self._record_at = self.stats["replayed"] + 2
        return False

    def _replay_once(self, cap, args, kwargs=None):
        # A recording copies a host input to the device when it runs, so the
        # previous launch has to be done with that buffer before it is
        # rewritten; the host is otherwise free to run ahead of the device.
        if self._cuda_graph and cap.host_inputs:
            _core.graph_wait()
        given_list = _input_vars((args, kwargs or {}), [])
        # When replaying a CUDA graph while a non-default user stream is active,
        # materialize pending inputs and allocate fresh output buffers on the
        # active user stream first, then wrap the entire replay transaction
        # (input copies + graph launch + output copies) inside one PTDS relay.
        ptds_dev = -1
        ptds_entered = False
        if (self._cuda_graph and _CUDA_USER_STREAM_GET_CURRENT is not None
                and _CUDA_LEGACY_PTDS_ENTER is not None):
            cur_dev = int(jt.current_device())
            if cur_dev >= 0 and _CUDA_USER_STREAM_GET_CURRENT(cur_dev):
                pending_in = [g for g in given_list if not g.is_finished]
                if pending_in:
                    jt.sync(pending_in, False, False)
                ptds_dev = cur_dev

        # Fresh Vars, so the answer is the caller's to keep. Allocating them
        # per call is free as long as they are not waited on: `_empty_like`
        # materializes without a device wait, whereas a wait here drains the
        # device every call -- that alone cost 1.76 ms a call. Rotating a
        # fixed pair of buffers instead measures exactly the same (1.183 vs
        # 1.182 ms) and would make the result alias after two calls, which is
        # not a contract worth accepting for nothing.
        #
        # Finished, too, with `keep_graph` still off. That matters for what
        # the *caller* then does: a var that is still pending makes the
        # caller's own `out.sync()` a weak sync, which sweeps in every other
        # pending holder -- the capture among them -- and finishes it.
        # `model(x).sync(False)`, which is how an inference loop is written,
        # then destroyed the capture on every single call: 13 captures for 14
        # replays, and the whole thing 3.5x slower than eager.
        # Replay bypasses lazy op construction, so post-replay pending ops
        # (such as `.sum()` or `.argmax()` chained onto large outputs) do not
        # trip `auto_flush_ops` on their own and would otherwise pin every
        # previous replay's output buffer until an explicit sync. Flush
        # pending non-kept roots non-blockingly before staging fresh output
        # buffers once cumulative replay output bytes cross `auto_flush_bytes`.
        if self._pending_out_bytes >= (1 << 20):
            flush_bytes = flags.auto_flush_bytes
            if (flush_bytes > 0 and flags.auto_flush_ops > 0
                    and self._pending_out_bytes >= flush_bytes):
                self._pending_out_bytes = 0
                if _FLUSH_PENDING_NON_KEPT is not None:
                    _FLUSH_PENDING_NON_KEPT()
        outs = [_empty_like(o) for o in cap.outputs]
        self._pending_out_bytes += cap.output_bytes

        if ptds_dev >= 0:
            ptds_entered = bool(_CUDA_LEGACY_PTDS_ENTER(ptds_dev))
        try:
            # Always, not "unless it is the same Var": the copy is what the graph
            # re-executes for, and the capture reads buffers no caller holds.
            for captured, given in zip(cap.inputs, given_list):
                captured._copy_into(given)

            # A recorded device graph re-issues the whole step with one call. The
            # input copies above are on the same stream (PTDS), so they are
            # ordered ahead of it without a host wait.
            recorded = False
            if self._cuda_graph and self._recording_still_valid():
                if self._graph_has_host_prefix:
                    recorded = _core.graph_launch_host_prefix(self._cuda_graph)
                    if not recorded:
                        # The CPU prefix has already run, but its device destination
                        # moved. Destroy the stale photograph before ordinary replay.
                        self._drop_recording()
                else:
                    _core.graph_launch(self._cuda_graph)
                    recorded = True
            if recorded:
                # `sync_src=False`: the launch already produced the bytes, and
                # syncing the captured outputs would run the whole graph again
                # through the executor -- which is exactly what the recording is
                # there to avoid.
                for out, src in zip(outs, self._graph_out):
                    out._copy_into(src, False)
                self.stats["graph"] += 1
                return _rebuild(cap.template, outs)
            before = jt.flags.keep_graph
            rank_before = jt.flags.auto_compile_shapes_rank
            jt.flags.keep_graph = 2
            if rank_before > 4:
                jt.flags.auto_compile_shapes_rank = 4
            try:
                # Syncing the captured outputs is what re-runs the graph, once
                # for all of them; the copies build no op, so it does not grow.
                jt.sync(cap.outputs, False, False)
                for out, src in zip(outs, cap.outputs):
                    out._copy_into(src, False)
            finally:
                jt.flags.auto_compile_shapes_rank = rank_before
                jt.flags.keep_graph = before
            return _rebuild(cap.template, outs)
        finally:
            if ptds_entered:
                _CUDA_LEGACY_PTDS_LEAVE(ptds_dev)

    def _eager(self, args, kwargs):
        self.stats["rebuilt"] += 1
        with _no_auto(), jt.no_grad():
            return self._module(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        fast = self._fast_replay
        if fast is not None and _TRY_FAST_GRAPH_REPLAY is not None:
            out = _TRY_FAST_GRAPH_REPLAY(fast, args, kwargs if kwargs else None)
            if out is not None:
                self.stats["replayed"] += 1
                self.stats["graph"] += 1
                rebuilder = self._fast_rebuilder
                return rebuilder(out) if rebuilder is not None else out
        # The outer device capture owns ordinary lazy operators for this call.
        if _core.graph_capture_active():
            return self._eager(args, kwargs)
        if self._refused is not None:
            return self._eager(args, kwargs)

        cap = self._capture
        if cap is not None:
            reason = self._stale(cap, args, kwargs)
            if reason is not None:
                self.invalidate()
                cap = None

        if cap is None:
            # One eager call first: it materializes the parameters and any
            # buffer the module builds lazily, so the capture that follows has
            # nothing pending underneath it.
            argument_state = (_signature(args, kwargs), _host_state((args, kwargs)))
            given_inputs = _input_vars((args, kwargs), [])
            input_versions = [(v.var_ptr, v._saved_storage_version()) for v in given_inputs]
            mod_bindings, _mod_holders_before = _module_var_bindings(self._module)
            if self._python_state is not None:
                python_before = self._python_state(self._module)
            with _capture_barriers() as barriers, _no_auto(), jt.no_grad():
                result = self._module(*args, **kwargs)
                _sync_result(result)
            if barriers:
                self._refused = "the warm-up contains an opaque operation: " + barriers[0]
                self.stats["rebuilt"] += 1
                return result
            # Capture runs the forward again. Keep the warmup result if
            # the frontend saw a Python write that would be applied twice.
            if self._python_state is not None and python_before != self._python_state(self._module):
                self._refused = "the warm-up modified Python state"
                self.stats["rebuilt"] += 1
                return result
            if argument_state != (_signature(args, kwargs), _host_state((args, kwargs))):
                # Plain list/dict inputs may be mutable caches or cursors.
                # Running Python again would apply their side effects twice,
                # and a later graph replay would omit those effects entirely.
                self._refused = "the warm-up modified Python argument state, which graph replay cannot reproduce"
                self.stats["rebuilt"] += 1
                return result
            if [(v.var_ptr, v._saved_storage_version()) for v in given_inputs] != input_versions:
                self._refused = (
                    "the warm-up performed an in-place storage update on a tensor "
                    "argument, which graph replay cannot reproduce")
                self.stats["rebuilt"] += 1
                return result
            after_mod_bindings, _mod_holders_after = _module_var_bindings(self._module)
            if after_mod_bindings != mod_bindings:
                self._refused = (
                    "the warm-up updated a module parameter or buffer, "
                    "which graph replay cannot reproduce")
                self.stats["rebuilt"] += 1
                return result
            cap = self._capture = self._capture_now(args, kwargs)
            self.stats["captured"] += 1
            if cap is None:
                # The warm-up already computed this call's answer.
                self.stats["rebuilt"] += 1
                return result
            # What a device recording of this graph would hold.
            self._graph_bytes = cap.graph_bytes
            if self._worth_it is None:
                self._measure(args, kwargs)
                if self._refused is not None:
                    return self._eager(args, kwargs)
                # `_measure` dropped the capture it timed; take a fresh one.
                cap = self._capture = self._capture_now(args, kwargs)
                self.stats["captured"] += 1
                if cap is None:
                    return self._eager(args, kwargs)
                self._graph_bytes = cap.graph_bytes

        # The results are copies, not the captured Vars: reading a captured
        # output directly would finish the graph -- `clone()` here finished it
        # outright, after which nothing re-ran and the replay silently kept
        # answering with the first input's result, in 0.08 ms.
        out = self._replay_once(cap, args, kwargs)
        self.stats["replayed"] += 1
        # Try to record only once per capture, and only after the graph has
        # run a few times: the first executions are the ones that allocate and
        # compile, and a recording tolerates neither.
        if (not self._cuda_graph and self._graph_refused is None
                and self.stats["replayed"] == self._record_at):
            limit = self._max_retained_bytes
            if limit and self._graph_bytes > limit:
                # Replays through the executor free as they go; a recording
                # would keep all of it, for as long as the capture lives.
                self._graph_refused = (
                    "a recording would keep %.1f MiB alive, over the %.1f MiB "
                    "allowed" % (self._graph_bytes / 2**20, limit / 2**20))
            else:
                if self._record_cuda_graph(cap):
                    self._build_fast_replay(cap, args, kwargs)
        return out

    def _detach_capture(self):
        # The recording points into this graph's buffers, so it dies with it.
        self._fast_replay = None
        self._fast_rebuilder = None
        self._fast_input_bytes = 0
        if self._cuda_graph:
            _core.graph_release(self._cuda_graph)
            self._cuda_graph = 0
        self._graph_has_host_prefix = False
        self._graph_host_prefix_bytes = 0
        self._graph_out = None
        self._graph_refused = None
        self._pending_out_bytes = 0
        cap, self._capture = self._capture, None
        return cap

    def _discard_capture_without_execution(self):
        cap = self._detach_capture()
        if cap is not None:
            for output in cap.outputs:
                if not output.is_finished:
                    output._release_kept()

    def invalidate(self):
        """Release the captured graph; the next call captures again.

        Dropping the python reference is not enough. The graph's nodes were
        deliberately left unfinished, and an unfinished node stays pending
        forever -- every later sync collects it and runs it again. Two
        recaptures and the device was executing three copies of the model per
        call: nsys counted 321 kernels a step against eager's 130. So the
        graph is handed back to the executor once with `keep_graph` off, which
        collects it, finishes it, and lets it be reclaimed. That costs one
        extra execution per invalidation, which is the price of not leaving a
        zombie behind.
        """
        if _runtime_exiting:
            return
        cap = self._detach_capture()
        if cap is None:
            return
        pending = [o for o in cap.outputs if not o.is_finished]
        if not pending:
            return
        before = jt.flags.keep_graph
        before_cuda = int(jt.flags.use_cuda)
        before_device = int(jt.flags.device_id)
        cap_cuda = getattr(cap, "use_cuda", before_cuda)
        cap_device = getattr(cap, "device_id", before_device)
        jt.flags.keep_graph = 0
        try:
            # Retire the kept graph on the backend/device it was captured for;
            # invalidating a CUDA capture after leaving `flag_scope(use_cuda=1)`
            # would otherwise execute CUDA-only ops against migrated CPU storage.
            if cap_cuda != before_cuda:
                jt.flags.use_cuda = cap_cuda
            if cap_cuda and cap_device >= 0 and int(jt.flags.device_id) != cap_device:
                jt.flags.device_id = cap_device
            # Take the mark off first: a marked node is never finished, by
            # design, so the sync below would otherwise run the graph and
            # leave it exactly as it was.
            for output in pending:
                output._release_kept()
            jt.sync(pending, False, True)
        except Exception:
            # Releasing is best effort: a graph that cannot run any more (its
            # parameters went away, say) must not turn into an exception from
            # whatever call happened to notice the capture was stale.
            pass
        finally:
            try:
                if int(jt.flags.use_cuda) != before_cuda:
                    jt.flags.use_cuda = before_cuda
            finally:
                try:
                    if int(jt.flags.device_id) != before_device:
                        jt.flags.device_id = before_device
                finally:
                    jt.flags.keep_graph = before

    @property
    def refused(self):
        """Why capture was refused, or None. Falls back to eager when set."""
        return self._refused


def reset_auto_replay(module):
    """Retire inference captures without opting the module out of future replay.

    A training-mode change or a grad-recording call cannot use the inference
    graph. Release its kept nodes as well as its recording; leaving them alive
    lets subsequent training synchronizations collect obsolete inference work.
    Preserve an explicit compile's permanent opt-out.
    """
    state = module.__dict__.get("_auto_graph_replay")
    if state is None:
        return
    for entry in state.entries.values():
        if entry.step is not None:
            entry.step.invalidate()
    state.entries.clear()
    if state.replay is not None:
        state.replay.invalidate()
        state.replay = None
    state.signature = None
    state.seen = 0
    state.previous = None


def release_auto_replay(module):
    """Permanently opt out of automatic replay before an explicit capture."""
    reset_auto_replay(module)
    state = module.__dict__.get("_auto_graph_replay")
    if state is None:
        state = module.__dict__["_auto_graph_replay"] = _AutoState()
    state.give_up = True


def _stateful_call(module, state, args, kw, objects, nbytes=0):
    """The `_StatefulCall` for a call that passes objects, or None."""
    if state.unstable >= _UNSTABLE_LIMIT:
        state.entries.clear()
        return None
    signature = _signature(args, kw)
    entries = state.entries
    entry = entries.pop(signature, None)
    if entry is not None and not entry.holds(objects):
        # The signature names objects by id, and these are new ones that
        # happen to have the old ones' ids.
        entry = None
    if entry is None:
        if len(entries) >= _AUTO_ENTRIES:
            evicted = entries.pop(next(iter(entries)))
            if evicted.step is not None:
                evicted.step.invalidate()
                state.recaptures += 1
                if state.recaptures >= _GIVE_UP_AFTER:
                    state.give_up = True
                    entries.clear()
                    return None
        try:
            entry = _StatefulCall(module, state, signature, objects, nbytes)
        except TypeError:
            # An object without weak references: nothing to tell it apart by
            # once it is gone.
            return None
    elif signature != state.previous:
        # Another signature came in between: start counting again.
        entry.last = None
    entries[signature] = entry
    state.previous = signature
    if entry.refused or (entry.step is not None and entry.step.refused is not None):
        # Refused for good; running it as written needs no wrapper.
        return None
    entry.nbytes = nbytes
    entry.objects = objects
    return entry


class _StatefulCall:
    """One signature of a module called with objects (see the policy comment).

    Runs the call as written, comparing the objects' host-side state around
    it, until two consecutive calls of this signature left it as they found
    it; the next one is captured by a `_PolicyStep`, which replays from then
    on. Until then the objects are only referenced weakly: a dynamic cache
    that is never captured must not outlive its `generate`.
    """

    __slots__ = ("module_ref", "auto", "signature", "refs", "objects", "last", "step", "nbytes", "refused")

    def __init__(self, module, auto, signature, objects, nbytes=0):
        self.module_ref = weakref.ref(module)
        self.auto = auto
        self.signature = signature
        self.refs = [weakref.ref(o) for o in objects]
        # This call's objects, for its duration only.
        self.objects = None
        self.last = None
        self.step = None
        self.refused = None
        self.nbytes = nbytes

    def holds(self, objects):
        refs = self.refs
        return len(refs) == len(objects) and all(r() is o for r, o in zip(refs, objects))

    def __call__(self, *args, **kw):
        objects, self.objects = self.objects, None
        step = self.step
        if step is not None:
            return step(*args, **kw)
        module = self.module_ref()
        before = _host_state(objects)
        result = module._dispatch_call(*args, **kw)
        after = _host_state(objects)
        if before is None or before != after:
            self.auto.unstable += 1
            self.last = None
            return result
        self.auto.unstable = 0
        if before == self.last:
            # We already have an eager result for this stable signature.
            # Check it before recording a whole step (and compiling capture
            # kernels) only to discover that replay cannot rebuild the result.
            try:
                _output_template(result, [], {}, _object_ids((args, kw)))
            except _Unreplayable as exc:
                self.refused = str(exc)
                return result
            from .step_capture import _PolicyStep
            self.step = _PolicyStep(module, self.signature,
                                    jt.flags.auto_graph_replay_retain_bytes)
        self.last = after
        return result


def graph_replay(module, *example_inputs, measure=False):
    """Wrap `module` so repeated inference re-runs its graph. See the module docstring."""
    return GraphReplay(module, *example_inputs, measure=measure)


# ---------------------------------------------------------------------------
# The automatic policy
#
# `jt.graph_replay(...)` is the explicit form and says exactly what it does.
# This is the same machinery applied without being asked, and it is deliberately
# narrow: the speedup is in not rebuilding a graph, which only dominates when
# the step is small, and a capture holds its intermediates for as long as it
# lives. So it engages only for a call that is
#
#   - under `no_grad`, because a replay carries no gradient;
#   - the outermost module call, not a submodule of one already running;
#   - all-positional, all-Var, with inputs totalling less than
#     `auto_graph_replay_bytes` -- the regime where rebuilding is the cost;
#   - repeating: the same shapes twice in a row, so a one-off call is never
#     captured;
#
# A capture replays through the executor and frees intermediates as it goes,
# so it costs about what a normal call peaks at. Recording it as a device
# graph, which is what makes a small step one launch, keeps every buffer, so
# that is only done for a graph allocating at most
# `auto_graph_replay_retain_bytes`. Small inputs do not bound it: an SD1.5 VAE
# decode takes a 32 KB latent and allocates 6.2 GB of 512x512 feature maps.
#
# Everything the capture cannot serve (a graph that draws random numbers, a
# traced call that read a value back, a result that is not Vars in tuples,
# lists, dicts or dataclasses) falls back and is not tried again for that
# module. So does a module whose shapes keep changing, after enough
# re-captures to show it.
#
# A call may also pass objects: Transformers hands every decode step its KV
# cache, ``model(input_ids=..., past_key_values=cache, ...)``, and the step
# writes the new keys into the cache's tensors in place. Matched by identity
# alone a capture would keep answering for the first step, so such a call
# goes through a step capture (`step_capture._PolicyStep`) instead, which
# replays the in-place updates as state, and only when the objects keep still
# on the host side:
#
#   - their host-side state -- every attribute and container entry reachable
#     from them, a scalar by value and anything else by identity (`_host_state`)
#     -- is the same after a call as before it, and as after the previous
#     call. A dynamic cache that appends a new tensor every step never is;
#   - a replay first checks that state again, and that no parameter and no
#     Var those objects hold was rebound from outside, and re-captures if one
#     was;
#   - a call that draws random numbers is refused, rather than replayed from a
#     different random stream.
#
# Like a call of Vars, such a call is captured only once it repeats: the same
# signature in consecutive calls. A model alternates between signatures here
# -- the prompt, then one token at a time, on every `generate` -- so the policy
# keeps track of the last `_AUTO_ENTRIES` signatures rather than only the
# latest; otherwise every prompt would throw the decode step's capture away.
# The prompt itself, once per run, is not captured.


#: Re-captures tolerated for one module before the policy leaves it alone. A
#: capture costs an eager forward, so a caller whose shapes change every call
#: would otherwise pay for a capture it never uses.
_GIVE_UP_AFTER = 8


#: Signatures of calls with objects a module keeps track of (see above).
_AUTO_ENTRIES = 2

#: Calls in a row that changed their objects' host-side state before the
#: policy stops looking at a module's object arguments -- each look walks them
#: twice.
_UNSTABLE_LIMIT = 8

#: The most host-side state the objects of one call may carry, in entries of
#: `_host_state`. Transformers' static cache for Qwen3-0.6B (28 layers) is 657,
#: which takes 0.13 ms to walk -- once a replayed decode step, 3.5% of it.
_HOST_STATE_LIMIT = 4096


class _AutoState:
    __slots__ = ("signature", "seen", "replay", "recaptures", "give_up",
                 "entries", "unstable", "previous", "retain_bytes", "arg_misses")

    def __init__(self):
        self.signature = None
        self.seen = 0
        self.replay = None
        self.recaptures = 0
        self.give_up = False
        # signature -> _StatefulCall, least recently used first.
        self.entries = {}
        self.unstable = 0
        # The signature of the last call that passed objects.
        self.previous = None
        self.retain_bytes = None
        self.arg_misses = 0


def _element_size(dtype):
    """Bytes per element, for a native dtype or a frontend one.

    The native NanoString spells this `dsize()`; a torch frontend tensor
    reports a `torch.dtype`, which spells it `itemsize` and has no `dsize` at
    all. Reading only the native spelling made every module call through the
    torch frontend die here with "'dtype' object has no attribute 'dsize'" --
    the replay policy runs for every outermost module call, so it took down
    plain `nn.LayerNorm(x)` under the shim.
    """
    size = getattr(dtype, "dsize", None)
    if size is not None:
        return size() if callable(size) else size
    size = getattr(dtype, "itemsize", None)
    if size is not None:
        return size() if callable(size) else size
    # Unknown spelling: report one byte rather than raising. The caller only
    # compares the total against a byte threshold, so under-reporting merely
    # lets a call through to the normal path.
    return 1


#: What an automatic replay accepts as an argument besides a Var: values that
#: `_spec` compares by value. Anything else is matched by identity -- right for
#: an explicit `graph_replay`, whose caller vouches for it, and wrong for a
#: policy nobody asked for: a KV cache object is the same object every decode
#: step while what it holds grows, and the capture would keep answering for the
#: first step.
_AUTO_SCALARS = (int, float, bool, str)


def _auto_inputs(value, found, objects):
    """Bytes of the Vars in `value`'s plain containers.

    `found` counts them when requested. Other objects go into `objects`.
    """
    if isinstance(value, jt.Var):
        if found is None:
            return 0
        found[0] += 1
        return value.numel() * _element_size(value.dtype)
    kind = type(value)
    if value is None or kind in _AUTO_SCALARS:
        return 0
    if kind is tuple or kind is list:
        return sum(_auto_inputs(v, found, objects) for v in value)
    if kind is dict:
        return sum(_auto_inputs(v, found, objects) for v in value.values())
    if _is_frozen_value_dataclass(value):
        return 0
    objects.append(value)
    return 0


def _auto_arguments(args, kw):
    """(total bytes of the Vars among the arguments, the other objects), or None.

    Keyword arguments count like positional ones. Transformers calls every
    model by keyword -- ``model(input_ids=..., attention_mask=...)`` -- and
    leaving those out meant no Hugging Face model was ever replayed. Plain
    tuples, lists and dicts are looked into, as `_spec` does: a Transformers
    decode step passes its attention masks as a dict. A call with no Var at
    all is not eligible.
    """
    found = [0]
    objects = []
    total = _auto_inputs(args, found, objects)
    if kw:
        total += _auto_inputs(kw, found, objects)
    return (total, objects) if found[0] else None


class _TooMuchState(Exception):
    pass


def _host_state(objects, vars_out=None):
    """How `objects` look from the host, as a list to compare, or None.

    Every attribute and container entry reachable from them: a scalar by
    value, anything else by identity -- a Var too, which `vars_out` collects.
    What a Var holds is the capture's business: state it updates, or a leaf
    whose rebinding the replay checks. Classes, functions and other callables
    are not looked into. None when there is more than `_HOST_STATE_LIMIT` of
    it, or an object that cannot be read.
    """
    out = []
    try:
        for value in objects:
            _walk_host_state(value, out, {}, vars_out)
    except _TooMuchState:
        return None
    return out


def _walk_host_state(value, out, seen, vars_out):
    if len(out) > _HOST_STATE_LIMIT:
        raise _TooMuchState
    kind = type(value)
    if value is None or kind in _AUTO_SCALARS:
        out.append(value)
        return
    if isinstance(value, jt.Var):
        out.append(id(value))
        if vars_out is not None:
            vars_out.append(value)
        return
    key = id(value)
    index = seen.get(key)
    if index is not None:
        out.append(("seen", index))
        return
    seen[key] = len(seen)
    out.append(kind)
    if kind is tuple or kind is list:
        out.append(len(value))
        for v in value:
            _walk_host_state(v, out, seen, vars_out)
        return
    if kind is dict:
        out.append(len(value))
        for k, v in value.items():
            _walk_host_state(k, out, seen, vars_out)
            _walk_host_state(v, out, seen, vars_out)
        return
    if isinstance(value, type) or callable(value):
        out.append(key)
        return
    attrs = getattr(value, "__dict__", None)
    slots = []
    for cls in kind.__mro__:
        raw_slots = getattr(cls, "__slots__", ())
        if isinstance(raw_slots, str):
            raw_slots = (raw_slots,)
        for name in raw_slots:
            if name not in ("__dict__", "__weakref__"):
                slots.append(name)
    if attrs is None and not slots:
        # Opaque: a number type, a dtype, a device. Identity is all there is.
        out.append(key)
        return
    if attrs is not None:
        out.append(len(attrs))
        for k, v in attrs.items():
            out.append(k)
            _walk_host_state(v, out, seen, vars_out)
    for name in slots:
        out.append(name)
        _walk_host_state(getattr(value, name, _MISSING), out, seen, vars_out)


#: An unset slot, for `_walk_host_state`.
_MISSING = object()
_NO_AUTO_FAST = object()


def try_fast_auto_replay(module, args, kw):
    """Single-call C++ fast path for auto_graph_replay hits (avoids double guard check)."""
    flags = jt.flags
    if not flags.no_grad or _core.graph_capture_active():
        return _NO_AUTO_FAST
    attributes = module.__dict__
    # Route instance forward overrides through auto_replay_for so it can
    # retire a previously captured graph before running Python side effects.
    if "forward" in attributes:
        return _NO_AUTO_FAST
    if "base_model" in attributes and "_peft_config" in attributes:
        return _NO_AUTO_FAST
    state = attributes.get("_auto_graph_replay")
    if (state is None or state.give_up
            or state.retain_bytes != flags.auto_graph_replay_retain_bytes):
        return _NO_AUTO_FAST
    replay = state.replay
    if (replay is None or replay._fast_replay is None
            or replay._fast_input_bytes > flags.auto_graph_replay_bytes
            or _TRY_FAST_GRAPH_REPLAY is None):
        return _NO_AUTO_FAST
    out = _TRY_FAST_GRAPH_REPLAY(replay._fast_replay, args, kw if kw else None)
    if out is None:
        return _NO_AUTO_FAST
    state.seen += 1
    replay.stats["replayed"] += 1
    replay.stats["graph"] += 1
    rebuilder = replay._fast_rebuilder
    return rebuilder(out) if rebuilder is not None else out


def auto_replay_for(module, args, kw):
    """The GraphReplay to use for this call, or None to run normally."""
    flags = jt.flags
    if _core.graph_capture_active():
        return None
    if not flags.no_grad:
        reset_auto_replay(module)
        return None
    if not flags.auto_graph_replay:
        return None
    # PEFT switches LoRA layers on and off in-place for reference-model
    # forwards.  No parameter is rebound and training mode stays unchanged,
    # so a captured student graph would silently stand in for the base model.
    # Automatic replay cannot observe this host-side control state.  Keep
    # explicit graph_replay/torch.compile opt-in available to the caller.
    attributes = module.__dict__
    # A per-instance forward may contain ordinary Python observation/control
    # state. Capturing it repeats those effects; replaying an earlier graph
    # skips it altogether. Retire that graph and keep the eager public call.
    if "forward" in attributes:
        reset_auto_replay(module)
        return None
    if "base_model" in attributes and "_peft_config" in attributes:
        return None
    state = attributes.get("_auto_graph_replay")
    if state is not None and state.give_up:
        return None
    retain_bytes = flags.auto_graph_replay_retain_bytes
    if (state is not None and not state.give_up and state.retain_bytes == retain_bytes):
        replay = state.replay
        if (replay is not None and replay._fast_replay is not None
                and replay._fast_input_bytes <= flags.auto_graph_replay_bytes
                and _CHECK_FAST_GRAPH_REPLAY_AUTO is not None
                and _CHECK_FAST_GRAPH_REPLAY_AUTO(
                    replay._fast_replay, args, kw if kw else None)):
            state.seen += 1
            return replay
        if state.previous is not None:
            prev_entry = state.entries.get(state.previous)
            if (prev_entry is not None and prev_entry.step is not None
                    and prev_entry.step._fast_replay is not None
                    and prev_entry.nbytes <= flags.auto_graph_replay_bytes):
                if (_MATCH_FAST_CUDA_STEP_REPLAY_ARGS is not None
                        and _MATCH_FAST_CUDA_STEP_REPLAY_ARGS(
                            prev_entry.step._fast_replay, args, kw if kw else None)):
                    return prev_entry.step
    found = _auto_arguments(args, kw)
    if found is None:
        return None
    nbytes, objects = found
    if state is None:
        if nbytes > flags.auto_graph_replay_bytes:
            return None
        # Written through __dict__: Module.__setattr__ classifies assignments
        # into parameters and buffers, and this is neither.
        state = attributes["_auto_graph_replay"] = _AutoState()
    if state.give_up:
        return None
    if state.retain_bytes != retain_bytes:
        # A runtime scope must also constrain graphs captured before it.
        # Release every signature's recording through its existing owner;
        # replacing the budget on a wrapper would leave fixed buffers alive.
        if state.replay is not None:
            state.replay.invalidate()
            state.replay = None
        for entry in state.entries.values():
            if entry.step is not None:
                entry.step.invalidate()
        state.entries.clear()
        state.previous = None
        state.retain_bytes = retain_bytes
    if nbytes > flags.auto_graph_replay_bytes:
        return None
    if objects:
        return _stateful_call(module, state, args, kw, objects, nbytes)
    # Input shapes alone are not stability: diffusion VAEs cast their weights
    # around every decode. Capturing again on every rebind executes the eager
    # warm-up, capture and replay instead of one forward. Wait for unchanged
    # parameter/buffer holders too. A live capture already owns this list, so
    # steady calls need no second traversal of the module tree.
    capture = state.replay._capture if state.replay is not None else None
    arg_sig = _signature(args, kw)
    prev_sig = state.signature
    # When argument signatures change on consecutive calls (e.g. advancing KV
    # cache position or varying sequence lengths), skip walking the full module
    # parameter tree until the input signature stabilizes again.
    if capture is None and prev_sig is not None and arg_sig != prev_sig[0]:
        state.arg_misses += 1
        if state.arg_misses >= 2:
            state.signature = (arg_sig, None)
            state.seen = 1
            return None
    elif prev_sig is not None and arg_sig == prev_sig[0]:
        state.arg_misses = 0
    bindings_valid = capture is not None and capture.bindings.valid()
    holders = (p for p, _, _ in capture.params) if bindings_valid else _module_vars(module)
    signature = (arg_sig,
                 tuple((id(p), p.var_ptr, p._saved_storage_version()) for p in holders))
    if (capture is not None and not bindings_valid) or signature != prev_sig:
        state.signature = signature
        state.seen = 1
        if state.replay is not None:
            state.replay.invalidate()
            state.replay = None
            state.recaptures += 1
            if state.recaptures >= _GIVE_UP_AFTER:
                state.give_up = True
        return None
    state.seen += 1
    if state.seen < 2:
        return None
    if state.replay is None:
        # `measure=False`: the timing check perturbs what it measures (see
        # `_measure`), and the eligibility rules above already restrict this to
        # the shape of step where replay wins.
        state.replay = GraphReplay(
            module, measure=False, weak=True,
            max_retained_bytes=retain_bytes)
    if state.replay.refused is not None:
        state.give_up = True
        state.replay = None
        return None
    return state.replay
