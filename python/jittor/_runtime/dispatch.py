"""Python kernel selection backed by the native runtime's device context.

Registration has no bootstrap or driver side effects. Selection examines all
tensor arguments without materializing them; selected implementations and
capability predicates propagate their errors without trying another backend.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.dtypes import is_dtype as _is_dtype

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
import sys
import threading
from typing import Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional, Tuple


class DispatchContext(NamedTuple):
    backend: str
    device_id: int
    dtypes: tuple


@dataclass(frozen=True)
class KernelRegistration:
    implementation: Callable[..., Any]
    dtypes: Optional[FrozenSet[str]] = None
    supports: Optional[Callable[..., bool]] = None
    priority: int = 0
    runtime_modes: Optional[FrozenSet[int]] = None


_lock = threading.RLock()
_kernels: Dict[Tuple[str, str], Tuple[KernelRegistration, ...]] = {}

#: Candidate lists per (op, backend), already merged with the "*" backend and
#: ordered by priority. `select_kernel` redid that merge and a `sorted` call on
#: every dispatched operator even though registration barely ever changes, and
#: a training step dispatches thousands of times. Every mutation of `_kernels`
#: replaces this map, so an entry can only be as old as the last registration.
_resolved: Dict[Tuple[str, str], Tuple[KernelRegistration, ...]] = {}

#: Every op name that has a registration for any backend. An op absent from
#: this set cannot match on any backend, so `select_kernel` can answer None
#: without walking the arguments or asking the runtime where they live. That
#: walk is most of a dispatch's cost, and the misses are not rare: with cuTT
#: absent, every `tensor.transpose` in every model is one.
_registered_ops: FrozenSet[str] = frozenset()


def _rebuild_op_names():
    """Callers must hold `_lock`."""
    global _registered_ops
    _registered_ops = frozenset(op for op, _backend in _kernels)


def _entry_priority(entry):
    return entry.priority


#: Moves on every registration change, for a caller that remembers what a
#: selection answered.
generation = 0


def _invalidate():
    """Drop the resolved candidate lists; callers must hold `_lock`."""
    global _resolved, generation
    _resolved = {}
    generation += 1
    _rebuild_op_names()
    if _NATIVE_SELECT:
        sys.modules["jittor"].core._kernel_select_invalidate(_registered_ops)


def _candidates(op, backend):
    key = (op, backend)
    entries = _resolved.get(key)
    if entries is not None:
        return entries
    with _lock:
        entries = _resolved.get(key)
        if entries is None:
            entries = _kernels.get(key, ()) + _kernels.get((op, "*"), ())
            if len(entries) > 1:
                # `sorted` is stable, so equal priorities keep the backend's
                # own entries ahead of the "*" ones, exactly as the merge did.
                entries = tuple(sorted(entries, key=_entry_priority, reverse=True))
            _resolved[key] = entries
    return entries


#: Canonical dtype names by the raw name `dtype_name` reads. That function is
#: a pure function of that one string, and it rebuilds its alias table from a
#: literal on every call; this runs once per tensor of every dispatched
#: operator, and a native NanoString reaches the `str()` arm every time.
_DTYPE_NAMES: Dict[str, str] = {}


def canonical_dtype_name(dtype):
    """`dtype_name(dtype)`, memoised on the raw name it would have read."""
    raw = getattr(dtype, "name", None)
    if raw.__class__ is not str:
        raw = getattr(dtype, "__name__", None)
        if raw.__class__ is not str:
            raw = str(dtype)
    name = _DTYPE_NAMES.get(raw)
    if name is None:
        name = _jittor_dtype_name(dtype)
        _DTYPE_NAMES[raw] = name
    return name


def _dtype_names(tensors):
    """Canonical dtype names of Vars, without a call per tensor.

    A Var's dtype is always a native ``NanoString``, which carries neither
    ``name`` nor ``__name__``; ``canonical_dtype_name`` therefore reaches
    ``str()`` for every one of them after two failed attribute lookups. The
    memo is the same one, so an unusual spelling still resolves through
    ``dtype_name`` exactly once.
    """
    if _VAR_TYPE is None:
        _bind_core()
    native_dtype = _NATIVE_DTYPE
    names = []
    for value in tensors:
        dtype = value.dtype if native_dtype is None else native_dtype.__get__(value, None)
        raw = str(dtype)
        name = _DTYPE_NAMES.get(raw)
        if name is None:
            name = _jittor_dtype_name(dtype)
            _DTYPE_NAMES[raw] = name
        names.append(name)
    return tuple(names)


def _canonical_backend(backend):
    return "acl" if backend == "acl_legacy" else backend


def _collect_tensors(values, var_type, tensors, active_containers):
    """Append the tensors reachable from `values` in argument order.

    One Python call per *container*, not per value.  This runs once per
    dispatched operator and is a measured 2.1 of the 3.2 us that
    `dispatch_context` used to cost (task 3.21): the old version defined a
    closure on every call and recursed into every scalar, so the flat argument
    list of a normal kernel -- five values, no nesting -- paid seven calls and
    two set mutations to find three tensors.

    `active_containers` is created by the caller only when a container is
    actually entered, so the flat case allocates no set either.  The cycle it
    guards against is a container reachable from itself; that check keeps its
    exact previous meaning, including that the same container appearing twice
    side by side is not a cycle.
    """
    for value in values:
        if isinstance(value, var_type):
            tensors.append(value)
        elif isinstance(value, (tuple, list, dict)):
            identity = id(value)
            if active_containers is None:
                active_containers = set()
            elif identity in active_containers:
                raise ValueError("cyclic kernel argument container")
            active_containers.add(identity)
            try:
                _collect_tensors(
                    value.values() if isinstance(value, dict) else value,
                    var_type, tensors, active_containers)
            finally:
                active_containers.remove(identity)


#: `jittor.core` and `jittor.core.Var`, looked up once. They are the same
#: objects for the life of the process once the extension is imported, and
#: finding them cost a `sys.modules` read, a `hasattr`, and two attribute
#: lookups on every dispatched operator -- of which a decode step has a
#: hundred.
_VAR_TYPE = None
_DISPATCH_CONTEXT_NATIVE = None
#: The native selection loop (`src/bindings/pyjt/py_kernel_select.h`), once
#: bound: the same walk over the arguments, placement query and candidate
#: loop as `select_kernel` below, without a frame per step.
_NATIVE_SELECT = None
#: The native Var's own `dtype` getter. A frontend tensor type overrides
#: `dtype` with a Python property returning its framework's dtype object; the
#: dispatcher only needs the name, and reading it here skips that property --
#: a Python call per tensor argument of every dispatched operator.
_NATIVE_DTYPE = None


def _bind_core():
    """Bind the native handles, or say that Jittor is not up yet."""
    global _VAR_TYPE, _DISPATCH_CONTEXT_NATIVE, _NATIVE_DTYPE
    native = sys.modules.get("jittor")
    if native is None or not hasattr(native, "core"):
        raise RuntimeError("Jittor must be initialized before selecting a kernel")
    core = native.core
    _VAR_TYPE = core.Var
    _DISPATCH_CONTEXT_NATIVE = core.dispatch_context
    _NATIVE_DTYPE = core.Var.__dict__.get("dtype")


#: `supports` predicates the native selector may evaluate itself, by the rule
#: that answers the same question (`src/bindings/pyjt/py_kernel_select.h`).
_NATIVE_RULES: Dict[Callable[..., bool], str] = {}


def native_rule(rule):
    """Declare that a ``supports`` predicate answers what native ``rule`` does.

    A dispatch evaluates a registered predicate for every candidate it tries,
    and for the relays every matrix product and every fused norm takes, that
    Python call was most of the selection's cost. The rule may still answer
    "cannot tell" -- then the predicate is called as before.
    """
    def mark(predicate):
        _NATIVE_RULES[predicate] = rule
        if _NATIVE_SELECT:
            sys.modules["jittor"].core._kernel_select_native_rule(predicate, rule)
        return predicate
    return mark


def _bind_native_select():
    """Hand the registry's resolver to the native selection loop."""
    global _NATIVE_SELECT
    if _VAR_TYPE is None:
        _bind_core()
    core = sys.modules["jittor"].core
    if not hasattr(core, "_kernel_select"):
        # A core without it -- a stand-in built by a test -- keeps the loop
        # below.
        _NATIVE_SELECT = False
        return False
    with _lock:
        core._kernel_select_bind(_candidates, canonical_dtype_name)
        core._kernel_select_invalidate(_registered_ops)
        for predicate, rule in _NATIVE_RULES.items():
            core._kernel_select_native_rule(predicate, rule)
        _NATIVE_SELECT = core._kernel_select
    return _NATIVE_SELECT


def _walk_container(container, var_type, tensors):
    """One container argument, cheaply when it holds no container of its own.

    A container argument is almost always a shape, a permutation or a dim list
    -- a flat tuple of ints. `_collect_tensors` handles the general case, but
    to do so it allocates a cycle set, an id, an add, a `try`/`finally` and a
    remove for every container it enters, including these. That bookkeeping
    only means anything once a container is reachable from inside itself, which
    needs at least one nested container, so it is deferred until one is seen --
    at which point whatever this found is dropped and the general walk redoes
    the whole container, cycle set and all.
    """
    mark = len(tensors)
    values = container.values() if isinstance(container, dict) else container
    for value in values:
        if isinstance(value, var_type):
            tensors.append(value)
        elif isinstance(value, (tuple, list, dict)):
            del tensors[mark:]
            _collect_tensors((container,), var_type, tensors, None)
            return


def _dispatch_placement(args, kwargs):
    """The argument Vars and the (backend, device_id) the runtime puts them on."""
    var_type = _VAR_TYPE
    if var_type is None:
        _bind_core()
        var_type = _VAR_TYPE
    tensors: List[Any] = []
    # `args` and `kwargs` are freshly built by this call, so neither can be
    # reachable from itself and neither needs an entry in the cycle set. A
    # kernel's arguments are almost always flat, so that case is walked here
    # and `_collect_tensors` is entered only for a container that really has
    # to be descended into.
    for value in args:
        if isinstance(value, var_type):
            tensors.append(value)
        elif isinstance(value, (tuple, list, dict)):
            _walk_container(value, var_type, tensors)
    if kwargs:
        for value in kwargs.values():
            if isinstance(value, var_type):
                tensors.append(value)
            elif isinstance(value, (tuple, list, dict)):
                _walk_container(value, var_type, tensors)
    backend, device_id = _DISPATCH_CONTEXT_NATIVE(tensors)
    # `_canonical_backend` inlined: it is one comparison, and this is the
    # innermost frame of every dispatched operator.
    return tensors, ("acl" if backend == "acl_legacy" else backend), device_id


def _dispatch_backend(args, kwargs):
    """The (backend, device_id, dtypes) triple without the named-tuple box."""
    tensors, backend, device_id = _dispatch_placement(args, kwargs)
    return backend, device_id, _dtype_names(tensors)


def dispatch_context(*args, **kwargs):
    return DispatchContext(*_dispatch_backend(args, kwargs))


def _backend_of(value):
    """``dispatch_context(value).backend`` for a single argument.

    The backend is all some callers read (assignment asks it of every target),
    and for one Var it is a single native query; the dtype names and the tuple
    the full context builds around it are skipped. Published as an attribute of
    the native ``dispatch_context`` only, so a stand-in that replaces it -- the
    way a caller states the device -- is never bypassed.
    """
    var_type = _VAR_TYPE
    if var_type is None:
        _bind_core()
        var_type = _VAR_TYPE
    if not isinstance(value, var_type):
        return dispatch_context(value).backend
    backend = _DISPATCH_CONTEXT_NATIVE([value])[0]
    return "acl" if backend == "acl_legacy" else backend


dispatch_context._backend_of = _backend_of


#: The function `select_kernel` reads placement through unless a caller has
#: replaced the module attribute. Kept so the fast path can tell "nobody
#: overrode this" from "a test states the device itself"; the override is a
#: published contract, so it cannot simply be bypassed.
_NATIVE_DISPATCH_CONTEXT = dispatch_context


def _query_backend(context_query, *args, **kwargs):
    """Read placement alone, while honoring a replaced context query.

    A caller that only branches on the backend needs neither canonical dtype
    names nor a DispatchContext object. Keep the same argument walk and native
    device checks; a replacement (including a wrapper) still runs in full.
    """
    if context_query is _NATIVE_DISPATCH_CONTEXT:
        # Flat tensor-only queries (attention, normalization, etc.) already
        # have the complete argument list. Avoid allocating another list and
        # walking it in Python. The native placement query still validates
        # every operand, including mixed devices and runtime placement.
        var_type = _VAR_TYPE
        if var_type is not None and not kwargs and args and all(
                isinstance(value, var_type) for value in args):
            backend = _DISPATCH_CONTEXT_NATIVE(args)[0]
            return "acl" if backend == "acl_legacy" else backend
        return _dispatch_placement(args, kwargs)[1]
    return context_query(*args, **kwargs).backend


def register_kernel(op, backend, implementation, *, dtypes=None,
                    supports=None, priority=0, runtime_modes=None):
    backend = _canonical_backend(backend)
    if not isinstance(op, str) or not op or not isinstance(backend, str) or not backend:
        raise ValueError("kernel operator and backend must be non-empty names")
    if not callable(implementation) or (supports is not None and not callable(supports)):
        raise TypeError("kernel implementation and predicate must be callable")
    if dtypes is not None:
        if isinstance(dtypes, str):
            raise TypeError("kernel dtypes must be a collection of dtype names")
        dtypes = frozenset(_jittor_dtype_name(value) if _is_dtype(value) else value
                           for value in dtypes)
        if any(not isinstance(dtype, str) for dtype in dtypes):
            raise TypeError("kernel dtypes must contain dtype names")
    if isinstance(priority, bool) or not isinstance(priority, int):
        raise TypeError("kernel priority must be an integer")
    if runtime_modes is not None:
        runtime_modes = frozenset(runtime_modes)
        if any(type(mode) is not int or mode not in (0, 1, 2) for mode in runtime_modes):
            raise ValueError("kernel runtime modes must be 0, 1, or 2")
    registration = KernelRegistration(implementation, dtypes, supports, priority, runtime_modes)
    with _lock:
        key = (op, backend)
        current = _kernels.get(key, ())
        for entry in current:
            if entry.implementation is implementation:
                if entry == registration:
                    return implementation
                raise ValueError("kernel already registered with different options: %s/%s" % key)
        _kernels[key] = tuple(sorted(current + (registration,),
                                     key=_entry_priority, reverse=True))
        _invalidate()
    return implementation


def unregister_kernel(op, backend, implementation):
    backend = _canonical_backend(backend)
    with _lock:
        key = (op, backend)
        current = _kernels.get(key, ())
        remaining = tuple(entry for entry in current if entry.implementation is not implementation)
        if len(remaining) == len(current):
            raise KeyError("kernel is not registered: %s/%s" % key)
        if remaining:
            _kernels[key] = remaining
        else:
            _kernels.pop(key)
        _invalidate()
    return implementation


def registered_kernel(op, backend):
    """Inspect publication only; this does not grant dtype/shape eligibility."""
    backend = _canonical_backend(backend)
    with _lock:
        entries = _kernels.get((op, backend), ())
        return entries[0].implementation if entries else None


def select_kernel(op, *args, **kwargs):
    # Nothing is registered under this name on any backend, so no argument
    # walk and no placement query can change the answer.
    if op not in _registered_ops:
        return None
    # Through the module-level name: replacing `dispatch_context` is how a
    # caller states which device the arguments are on, and the ACL clamp
    # facade's CPU contract is tested that way. Only when nobody has replaced
    # it does the native loop read placement itself.
    tensors = dtypes = None
    if dispatch_context is _NATIVE_DISPATCH_CONTEXT:
        native = _NATIVE_SELECT
        if native is None:
            native = _bind_native_select()
        if native:
            return native(op, args, kwargs)
        tensors, backend, _device_id = _dispatch_placement(args, kwargs)
    else:
        context = dispatch_context(*args, **kwargs)
        backend, dtypes = context.backend, context.dtypes
    entries = _resolved.get((op, backend))
    if entries is None:
        entries = _candidates(op, backend)
    for entry in entries:
        if entry.runtime_modes is not None:
            runtime_mode = sys.modules["jittor"].runtime.use_cuda
            # Explicit CPU/CUDA tensor placement can differ from the Runtime
            # default; mode eligibility follows the selected graph backend.
            selected_mode = 0 if backend == "cpu" else (runtime_mode or 1)
            if selected_mode not in entry.runtime_modes:
                continue
        if entry.dtypes is not None:
            if dtypes is None:
                dtypes = _dtype_names(tensors)
            if not entry.dtypes.issuperset(dtypes):
                continue
        if entry.supports is not None and not entry.supports(*args, **kwargs):
            continue
        return entry.implementation
    return None


_NATIVE_SELECT_OWNER = select_kernel


def try_dispatch(op, *args, **kwargs):
    # Fast path: nothing is registered under this op on any backend, so no
    # argument walk or placement query can change the answer. This spares the
    # `select_kernel` frame on the hot path of every wrapped operator
    # (`where`, `getitem`, `arg_reduce`, ...) in a pure-jittor run.
    if op not in _registered_ops:
        return None
    native = _NATIVE_SELECT
    if native and select_kernel is _NATIVE_SELECT_OWNER and dispatch_context is _NATIVE_DISPATCH_CONTEXT:
        implementation = native(op, args, kwargs)
    else:
        implementation = select_kernel(op, *args, **kwargs)
    return None if implementation is None else implementation(*args, **kwargs)


def _has_kernel_candidates(op, tensor):
    """Check the construction backend and wildcard without invoking supports."""
    return op in _registered_ops and bool(_candidates(op, dispatch_context(tensor).backend))


def _is_registered(op):
    """Whether anything is registered under ``op`` on any backend."""
    return op in _registered_ops


# On the native `try_dispatch` only: a caller that replaces it -- to observe or
# route calls -- has no shortcut to skip it with.
try_dispatch._is_registered = _is_registered


#: `_sole_default`'s answers, by operator, for the registry generation they were
#: computed in.
_sole_default_answers = {}


def _sole_default(op, implementation):
    """Whether ``implementation`` is the only kernel registered for ``op``.

    Then `try_dispatch(op, ...)` can only ever call it, on any backend, and a
    native rendering of that implementation may be called instead. Recomputed
    after any registration change.
    """
    answer = _sole_default_answers.get(op)
    if answer is not None and answer[0] == generation and answer[1] is implementation:
        return answer[2]
    with _lock:
        entries = [entry for (name, _backend), current in _kernels.items()
                   if name == op for entry in current]
        result = len(entries) == 1 and entries[0].implementation is implementation \
            and entries[0].supports is None and entries[0].dtypes is None \
            and entries[0].runtime_modes is None
        _sole_default_answers[op] = (generation, implementation, result)
    return result


def _bind_native_scatter(frontend=None):
    """Bind exact public owners; a custom selector or descriptor uses Python."""
    import inspect
    from ..ops import advanced_indexing, indexing
    jt = sys.modules['jittor']
    core = jt.core
    if not hasattr(core, '_jt_scatter_add_update'):
        return
    bindings = tuple((vars(module), name, getattr(module, name))
        for module, names in (
            (advanced_indexing, ('_scatter_into', 'try_dispatch', '_indexing_dim',
                                 '_indexing_index', '_jittor_dtype_name', '_numbers', 'Var')),
            (indexing, ('var_setitem', '_native_var_setitem', '_native_bool_coordinates',
                        '_tuple_bool_coordinates', '_acl_assignment_value', '_jittor_dtype_name', 'Var')),
            (sys.modules[__name__], ('try_dispatch', 'select_kernel', 'dispatch_context', '_NATIVE_SELECT')),
        ) for name in names)
    attrs = ('dtype', 'shape', 'ndim', 'numel', 'setitem', '__getattribute__', '__getattr__')
    types = tuple((kind, tuple((name, inspect.getattr_static(kind, name, None)) for name in attrs))
                  for kind in dict.fromkeys((jt.Var, frontend) if frontend is not None else (jt.Var,)))
    core._scatter_add_bind(bindings, types, indexing.var_setitem)
    try_dispatch._native_scatter_add = core._jt_scatter_add_update


def _bind_native_clamp(frontend):
    """Canonical FP32 ROCm Tensor scalar clamp uses the existing graph builder.

    Keep the wrapped comparison/classification/placement owners observable.
    A custom classification provider, altered descriptor, or tensor bounds
    belong to the ordinary Python path.
    """
    import inspect
    from .._core import var
    from ..ops import numerical
    from ..compat.torch.installers.tensor import method_api
    jt = sys.modules['jittor']
    core = jt.core
    if not hasattr(core, '_clamp_tensor_bind'):
        return
    default = _kernels.get(('misc.classify', '*'), ())
    if (len(default) != 1 or default[0].implementation is not numerical._classify_code
            or default[0].supports is not None or default[0].dtypes is not None
            or default[0].runtime_modes is not None or _kernels.get(('misc.classify', 'rocm'))):
        return
    bindings = tuple((vars(module), name, getattr(module, name))
        for module, names in (
            (jt, ('unary', 'ternary', 'isnan', 'misc')),
            (var, ('ops', '_jittor_dtype_name', 'device_scope_like', 'dispatch_acl_clamp', '_try_dispatch')),
            (var.ops, ('clone',)),
            (jt.misc, ('_classify', '_isnan_acl')),
            (numerical, ('_classify', '_isnan_acl', 'select_kernel', '_classify_code', '_native_ops')),
            (numerical._native_ops, ('unary',)),
            (method_api, ('_torch_ne', '_new_scope', '_binary_native', '_comparison_operand',
                          '_NativeVar', 'get_install_context', '_preserve_autocast_arithmetic', '_owner')),
            (method_api._owner, ('jt', '_mark_cpu_like')),
            (sys.modules[__name__], ('select_kernel', 'dispatch_context', '_NATIVE_SELECT', '_kernels')),
        ) for name in names)
    context = method_api.get_install_context(jt)
    bindings += ((context.state, 'tensor_native_api', context.state['tensor_native_api']),
                 (_kernels, ('misc.classify', '*'), default),
                 (_kernels, ('misc.classify', 'rocm'), None))
    attrs = ('dtype', 'device', 'shape', 'ndim', 'numel', '__ge__', '__le__', '__ne__',
             'stop_grad', '__getattribute__', '__getattr__', '__torch_function__')
    types = ((frontend, tuple((name, inspect.getattr_static(frontend, name, None)) for name in attrs)),)
    core._clamp_tensor_bind(bindings, types)


def _bind_native_entries():
    """Publish the native indexing and concatenation paths to the Python layer.

    `src/bindings/pyjt/py_compat_fast.h` builds a basic-index getitem (with its
    view record) and the direct concatenation natively; the Torch frontend has
    used them since they were written. Jittor's own `getitem` and `concat` reach
    them through these attributes -- on the native `try_dispatch` and
    `select_kernel`, not module globals, so a stand-in for either (a test that
    routes or observes calls) has no shortcut to bypass it with. Called once
    the core is up; the paths need the native selector bound and the capture
    query, which is what the frontend binds as well.
    """
    core = sys.modules["jittor"].core
    if not hasattr(core, "_jt_basic_getitem") or not hasattr(core, "_jt_concat"):
        return
    if _NATIVE_SELECT is None:
        _bind_native_select()
    if not _NATIVE_SELECT:
        return
    from .step_capture import tracing
    core._compat_fast_bind(tracing)
    try_dispatch._native_basic_getitem = core._jt_basic_getitem
    if hasattr(core, "_jt_gather") and hasattr(core, "_gather_fast_bind"):
        from ..ops import advanced_indexing, indexing
        # A gather passes through its own validation/selector and then the
        # Var.getitem owner. Keep each mutable Python binding observable.
        bindings = tuple((vars(module), name, getattr(module, name))
            for module, names in (
                (advanced_indexing, ("gather", "try_dispatch", "_indexing_dim",
                                    "_indexing_index", "_jittor_dtype_name")),
                (indexing, ("var_getitem", "try_dispatch", "_native_var_getitem",
                            "_native_bool_coordinates", "_tuple_bool_coordinates",
                            "_is_cascade_index", "_jittor_dtype_name")),
                (sys.modules[__name__], ("try_dispatch", "select_kernel", "dispatch_context",
                                         "_NATIVE_SELECT")),
            ) for name in names)
        core._gather_fast_bind(bindings, indexing.var_getitem)
        try_dispatch._native_gather = core._jt_gather
        advanced_indexing.gather._native_gather = core._jt_gather
    if hasattr(core, "_jt_setitem"):
        try_dispatch._native_setitem = core._jt_setitem
    _bind_native_scatter()
    if hasattr(core, "_fast_clamp"):
        try_dispatch._native_clamp = core._fast_clamp
        try_dispatch._sole_default = _sole_default
    select_kernel._native_concat = core._jt_concat
    select_kernel._is_registered = _is_registered


def optional_kernel(op, backend, *, dtypes=None, supports=None, priority=0,
                    runtime_modes=None):
    backends = (backend,) if isinstance(backend, str) else tuple(backend)
    if not backends or any(not isinstance(name, str) or not name for name in backends):
        raise ValueError("kernel backends must be non-empty names")

    def decorate(implementation):
        for name in backends:
            register_kernel(op, name, implementation, dtypes=dtypes,
                            supports=supports, priority=priority, runtime_modes=runtime_modes)

        @wraps(implementation)
        def optional(*args, **kwargs):
            # `try_dispatch` inlined. This wrapper is the published entry point
            # of every optional kernel -- `nn.gelu`, `nn.softmax`,
            # `nn.layer_norm.training`, `tensor.transpose` -- so the extra
            # frame is on the hot path of every one of them.
            native = _NATIVE_SELECT
            if (native and select_kernel is _NATIVE_SELECT_OWNER
                    and dispatch_context is _NATIVE_DISPATCH_CONTEXT):
                selected = native(op, args, kwargs)
            else:
                selected = select_kernel(op, *args, **kwargs)
            return None if selected is None else selected(*args, **kwargs)

        return optional
    return decorate


@contextmanager
def override_kernel(op, backend, implementation, *, dtypes=None,
                    supports=None, priority=0, runtime_modes=None):
    """Temporarily replace one backend's entries, restoring absence as well."""
    backend = _canonical_backend(backend)
    with _lock:
        previous = _kernels.pop((op, backend), ())
        _invalidate()
        try:
            if implementation is not None:
                register_kernel(op, backend, implementation, dtypes=dtypes,
                                supports=supports, priority=priority, runtime_modes=runtime_modes)
        except BaseException:
            if previous:
                _kernels[(op, backend)] = previous
            _invalidate()
            raise
    try:
        yield implementation
    finally:
        with _lock:
            if previous:
                _kernels[(op, backend)] = previous
            else:
                _kernels.pop((op, backend), None)
            _invalidate()


def _noop_backend_op(*args):
    return None


_BACKEND_OP_CACHE: Dict[str, Callable[..., Any]] = {}


def backend_op(slot_name: str) -> Callable[..., Any]:
    """Return a zero-overhead C++ backend dispatcher callable for ``slot_name``.

    Calling the returned handle dispatches directly into the active backend's
    registered differentiable C++ operator (checking tensor placement, dtype,
    device match, and AMP policy in C++), or returns ``None`` so the caller
    transparently falls back to the backend-agnostic reference implementation.
    """
    cached = _BACKEND_OP_CACHE.get(slot_name)
    if cached is not None:
        return cached
    native = sys.modules.get("jittor")
    core = getattr(native, "core", None) if native is not None else sys.modules.get("jittor_core")
    getter = getattr(core, "_get_backend_op", None) if core is not None else None
    if getter is None:
        return _noop_backend_op
    fn = getter(slot_name)
    _BACKEND_OP_CACHE[slot_name] = fn
    return fn
