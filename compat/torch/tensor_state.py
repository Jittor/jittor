"""Runtime-owned tensor bookkeeping and explicit weak frontend bindings.

Both independent and legacy activation keep state off public modules. Old
private registries can be adopted once, but are never published as aliases.
"""

from __future__ import annotations

from types import ModuleType
from weakref import WeakKeyDictionary, ref
from functools import wraps
from typing import Any, List

from ..transaction import InstallTransaction, TransactionConflict, _MISSING
from .holder_registry import HolderRegistry


_OWNERS: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_STATE_SERVICE = "jittor.torch.tensor_states"
_LEGACY_NAMES = ("_torch_tensor_state", "_torch_leaf_params", "_torch_retained",
                 "_active_optimizers", "_current_optimizer")

#: Memoized owner resolution. `compatibility_owner` is called several times per
#: tensor operation -- one MiniMax-H3 VAE decode makes 3.6M of them, and it plus
#: `get_install_context` was 14.8 of the 38.2 seconds cProfile attributes to that
#: decode. What it resolves changes only when `bind_tensor_state` runs, so the
#: answer is memoized and dropped from that one place.
#:
#: The stored value is the *weakref*, never the owner: a memoized entry must not
#: be able to keep an interpreter alive, which is the whole reason `_OWNERS` is
#: weak in the first place.
_OWNER_CACHE: dict = {}

#: The same memo for `context.get_install_context`, which is on the same path
#: (3.6M calls in that decode, 14.8 profiled seconds including the owner
#: resolution above). Kept here so both are dropped by the one clearer.
_CONTEXT_CACHE: dict = {}

#: Tensor state changes only when an installation binds a new compatibility
#: owner. Cache the resolved state with a weak owner identity so hot gradient
#: setters avoid the global installation lock and Runtime service lookup.
_STATE_CACHE: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()


_PLACEMENT_CACHE = {}


def _backend_accel_info(core):
    """Cache device counts only while the backend's placement owner is ready."""
    key = (id(core), core.registered_backends)
    cached = _PLACEMENT_CACHE.get(key)
    if cached is not None:
        info, ready = cached
        if ready is None or ready():
            return info
        _PLACEMENT_CACHE.pop(key, None)
        registered = info[0]
    else:
        registered = frozenset(core.registered_backends()) - {"cpu"}
    ready = None
    if "acl" in registered:
        from .installers import npu_lifecycle
        ready = npu_lifecycle._prepare_placement()
    default_accel = next(iter(registered), "cuda")
    counts = {name: core.backend_device_count(name) for name in registered}
    info = (registered, default_accel, counts)
    if ready is None or ready():
        if len(_PLACEMENT_CACHE) > 8:
            _PLACEMENT_CACHE.clear()
        _PLACEMENT_CACHE[key] = (info, ready)
    return info


_EXTRA_CACHE_CLEARERS = []


def _clear_resolution_caches():
    """Drop every memoized binding resolution. Called on rebind only."""
    _OWNER_CACHE.clear()
    _CONTEXT_CACHE.clear()
    _STATE_CACHE.clear()
    import sys as _sys
    for mod_name, fn_name in (
        ("jittor.compat.torch.installers.cuda.api", "_clear_cuda_runtime_cache"),
        ("jittor.compat.torch.installers.distributed", "_clear_dist_state_cache"),
        ("jittor.compat.torch.installers.tensor.method_api", "_clear_device_singletons"),
    ):
        mod = _sys.modules.get(mod_name)
        if mod is not None:
            clearer = getattr(mod, fn_name, None)
            if clearer is not None:
                clearer()


def _state_locked(function):
    @wraps(function)
    def locked(*args, **kwargs):
        # Creation and owner publication share installation's lock. Locking
        # only the Runtime's service factory does not protect its owner entries.
        with InstallTransaction._lock:
            return function(*args, **kwargs)
    return locked


def _bound_owner(module):
    binding = _OWNERS.get(module) if isinstance(module, ModuleType) else None
    if binding is None:
        return module
    owner = binding()
    if owner is None:
        _OWNERS.pop(module, None)
        return module
    return owner


def _cached_owner(module):
    """`_bound_owner`'s answer, without re-walking the binding chain.

    A hit is one dict lookup and one weakref dereference. What that skips is the
    `isinstance`, the `_OWNERS` lookup, the second `_OWNERS` lookup the chain
    check needs, and that check itself. Returns None when there is no memo --
    including for a non-module, which `compatibility_owner` never binds.
    """
    if not isinstance(module, ModuleType):
        return None
    binding = _OWNER_CACHE.get(module)
    if binding is None:
        return None
    owner = binding()
    if owner is None:
        _OWNER_CACHE.pop(module, None)
        return None
    return owner

class TorchTensorState(HolderRegistry):
    """Per-installed-module bookkeeping for Torch-facing tensor autograd.

    The object subclasses ``dict`` for the internal leaf mapping. Independent
    holders are weak entries; the dictionaries locate
    Python objects and never define their leaf identity or extend their life.
    """

    def __init__(self):
        super().__init__()
        self.retained = HolderRegistry()
        # The native tensor descriptor owns requires_grad. Only registries
        # consumed by backward belong here; do not retain tensors a second
        # time merely because their gradient flag was enabled.
        # Weak references to every live Torch-compatible optimizer.  Keep this
        # beside leaf/retain state so installers share one ownership boundary.
        self.active_optimizers = []

    @property
    def leaf_params(self):
        return self

def compatibility_owner(module):
    """Resolve an explicitly bound owner, never an inferred sys.modules root."""
    owner = _cached_owner(module)
    if owner is not None:
        return owner
    owner = _bound_owner(module)
    if owner is None or not hasattr(owner, "__dict__"):
        raise RuntimeError("invalid Torch compatibility owner binding")
    if _bound_owner(owner) is not owner:
        raise RuntimeError("Torch compatibility owner bindings must not form chains")
    if isinstance(module, ModuleType):
        _OWNER_CACHE[module] = ref(owner)
    return owner


def _state_table(module, create=False):
    from .namespace import TorchNamespace
    if isinstance(module, TorchNamespace):
        runtime = getattr(module.owner, "runtime", None)
    else:
        runtime = getattr(module, "runtime", None)
    if runtime is None:
        if create:
            raise RuntimeError("Torch tensor state requires the native Runtime service interface")
        return None
    return runtime.service_state(_STATE_SERVICE,
                                 factory=WeakKeyDictionary if create else None)


def _published_state(module):
    table = _state_table(module)
    state = table.get(module) if table is not None else None
    return state if isinstance(state, TorchTensorState) else None


def _existing_state(module):
    state = _published_state(module)
    if state is not None:
        return state
    local = vars(module)
    state = local.get("_torch_tensor_state")
    if not isinstance(state, TorchTensorState):
        state = local.get("_torch_leaf_params")
    return state if isinstance(state, TorchTensorState) else None


def _adopt_legacy_state(module):
    local = vars(module)
    state = TorchTensorState()
    leaves = local.get("_torch_leaf_params")
    if isinstance(leaves, dict):
        state.update(leaves)
    retained = local.get("_torch_retained")
    if isinstance(retained, dict):
        state.retained.update(retained)
    optimizers = local.get("_active_optimizers")
    if isinstance(optimizers, list):
        state.active_optimizers = optimizers
    return state


def _remove_legacy_aliases(module, transaction=None):
    for name in _LEGACY_NAMES:
        old = vars(module).get(name, _MISSING)
        if old is not _MISSING:
            if transaction is not None:
                transaction.record(module, name, old, _MISSING)
            delattr(module, name)


def _publish_state(module, state, transaction=None):
    table = _state_table(module, create=True)
    old = table.get(module, _MISSING)
    if old is not state:
        if transaction is not None:
            transaction.record(table, module, old, state,
                               undo=_state_publication_undo(table, module, old, state))
        table[module] = state
    _remove_legacy_aliases(module, transaction)


def _state_publication_undo(table, module, old, expected):
    def undo():
        if table.get(module, _MISSING) is not expected:
            raise TransactionConflict("tensor-state owner changed externally")
        if old is _MISSING:
            del table[module]
        else:
            table[module] = old
    return undo


@_state_locked
def _resolve_tensor_state(jittor_module):
    """Resolve and publish one state while installation ownership is locked."""
    owner = compatibility_owner(jittor_module)
    bound = isinstance(owner, ModuleType) and owner in _OWNERS
    state = _published_state(owner) if bound else _existing_state(owner)
    if not isinstance(state, TorchTensorState):
        if bound:
            raise RuntimeError("bound Torch owner has no local tensor state")
        state = _adopt_legacy_state(owner)
    if not bound:
        optimizers = vars(owner).get("_active_optimizers")
        if isinstance(optimizers, list) and not state.active_optimizers:
            state.active_optimizers = optimizers
        _publish_state(owner, state)
    try:
        _STATE_CACHE[jittor_module] = (ref(owner), state)
    except TypeError:
        # The public API accepts module-shaped objects; an exotic owner that
        # cannot be weak-referenced keeps the original locked lookup.
        return state
    return state


def get_tensor_state(jittor_module):
    """Return the active-owner state, resolving it again only after a rebind."""
    try:
        cached = _STATE_CACHE.get(jittor_module)
    except TypeError:
        cached = None
    # Binding and transaction rollback clear this cache together with the
    # owner cache. A live hit already names that binding's owner; resolving it
    # again pays for a second lookup on every leaf/gradient operation.
    if cached is not None and cached[0]() is not None:
        return cached[1]
    return _resolve_tensor_state(jittor_module)


def latest_optimizer(module):
    """Resolve the most recently registered live optimizer without owning it."""
    state = _existing_state(compatibility_owner(module))
    if state is None:
        return None
    registry = state.active_optimizers
    for reference in reversed(registry):
        optimizer = reference()
        if optimizer is not None:
            return optimizer
    return None


@_state_locked
def bind_tensor_state(native_backend, target, transaction, state=None):
    """Provision one owner before installers run; every binding is reversible."""
    if transaction.state != "open":
        raise RuntimeError("tensor-state binding requires an open install transaction")
    if not isinstance(native_backend, ModuleType) or not isinstance(target, ModuleType):
        raise TypeError("Torch owner binding requires module objects")
    previous_owner = _bound_owner(native_backend)
    if previous_owner is not native_backend and previous_owner is not target:
        raise RuntimeError("native backend already has a different active Torch owner")
    if _bound_owner(target) is not target:
        raise RuntimeError("target is already bound to a different Torch owner")
    for owner in (native_backend, target):
        if owner in _OWNERS:
            bound_owner = compatibility_owner(owner)
            if _published_state(bound_owner) is None:
                raise RuntimeError("bound Torch owner has no local tensor state")
    if state is not None and not isinstance(state, TorchTensorState):
        raise TypeError("tensor state must be a TorchTensorState")
    candidates = [item for item in
                  (state, _existing_state(native_backend), _existing_state(target))
                  if item is not None]
    if candidates and any(item is not candidates[0] for item in candidates[1:]):
        raise RuntimeError("native backend and target have conflicting tensor states")
    state = candidates[0] if candidates else None
    if state is not None:
        for owner in (native_backend, target):
            if _existing_state(owner) is None and any(
                    vars(owner).get(name) for name in
                    ("_torch_leaf_params", "_torch_retained", "_active_optimizers")):
                raise RuntimeError("existing tensor state conflicts with legacy registries")
    if state is None:
        sources: List[Any] = []
        for owner in (native_backend, target):
            if any(vars(owner).get(name) for name in
                   ("_torch_leaf_params", "_torch_retained", "_active_optimizers")):
                if all(owner is not previous for previous in sources):
                    sources.append(owner)
        if len(sources) > 1:
            raise RuntimeError("native backend and target have conflicting legacy registries")
        # Preserve an existing empty optimizer list's identity as well.
        state = _adopt_legacy_state(sources[0] if sources else native_backend)
    _publish_state(target, state, transaction)
    if native_backend is not target:
        _remove_legacy_aliases(native_backend, transaction)
    for owner in (target,) if target is native_backend else (target, native_backend):
        previous = _OWNERS.get(owner, _MISSING)
        if previous is _MISSING or previous() is not target:
            binding = ref(target)
            transaction.record(_OWNERS, owner, previous, binding)
            _OWNERS[owner] = binding
    _clear_resolution_caches()
    return state


def snapshot_tensor_state(state):
    """Capture entry identities, preserving the three original containers."""
    return {
        "state": state,
        "leaves": dict(state),
        "retained": state.retained,
        "retained_entries": dict(state.retained),
        "optimizers": state.active_optimizers,
        "optimizer_entries": tuple(state.active_optimizers),
    }


def _record_mapping_changes(transaction, mapping, before):
    transaction.record_mapping_diffs(mapping, before)


def _record_list_entry(transaction, values, index, old, new):
    def undo():
        current = values[index] if index < len(values) else _MISSING
        if current is not new:
            raise TransactionConflict("optimizer registry entry %r changed externally" % index)
        if old is _MISSING:
            del values[index]
        elif new is _MISSING:
            if len(values) != index:
                raise TransactionConflict("optimizer registry insertion boundary changed")
            values.insert(index, old)
        else:
            values[index] = old
    transaction.record(values, index, old, new, undo=undo)


def record_tensor_state_changes(transaction, state, before):
    """Record per-entry undo before rollback; never replace a whole registry."""
    if before["state"] is not state:
        raise ValueError("tensor-state snapshot belongs to a different state")
    _record_mapping_changes(transaction, state, before["leaves"])
    retained = before["retained"]
    _record_mapping_changes(transaction, retained, before["retained_entries"])
    values, old = before["optimizers"], before["optimizer_entries"]
    # Removed tail entries undo in ascending order, after existing slots have
    # been restored. Appended slots undo from the end and preserve foreign tails.
    for index in reversed(range(len(values), len(old))):
        _record_list_entry(transaction, values, index, old[index], _MISSING)
    for index in range(min(len(old), len(values))):
        if old[index] is not values[index]:
            _record_list_entry(transaction, values, index, old[index], values[index])
    for index in range(len(old), len(values)):
        _record_list_entry(transaction, values, index, _MISSING, values[index])
    for name, original in (("retained", retained), ("active_optimizers", values)):
        current = getattr(state, name)
        if current is not original:
            transaction.record(state, name, original, current,
                               undo=_attribute_undo(state, name, original, current))


def _attribute_undo(state, name, original, expected):
    # TorchTensorState is a dict subclass, so the generic ledger's dict entry
    # handling cannot restore these two object attributes.
    def undo():
        if getattr(state, name) is not expected:
            raise TransactionConflict("tensor-state container %r changed externally" % name)
        setattr(state, name, original)
    return undo


__all__ = [
    "TorchTensorState", "get_tensor_state", "compatibility_owner",
    "bind_tensor_state", "snapshot_tensor_state", "record_tensor_state_changes",
]


def _base_tensor_type(obj_or_cls, backend):
    cls = obj_or_cls if isinstance(obj_or_cls, type) else type(obj_or_cls)
    base_t = getattr(cls, "_frontend_result_type", None)
    if base_t is not None:
        return base_t
    return getattr(compatibility_owner(backend), "Tensor", backend.Var)


def get_requires_grad_raw(backend, tensor):
    return bool(type.__getattribute__(_base_tensor_type(tensor, backend), "requires_grad").__get__(tensor))


def set_requires_grad_raw(backend, tensor, flag):
    type.__getattribute__(_base_tensor_type(tensor, backend), "requires_grad").__set__(tensor, bool(flag))
