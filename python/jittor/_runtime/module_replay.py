"""Replay inference calls with explicit tensor state inside a broken step."""

from contextlib import contextmanager
from time import perf_counter
import weakref

import jittor as jt

from .graph_replay import (
    _Unreplayable, _capture_barriers, _element_size, _module_regions,
    _module_vars, _no_auto, _output_template, _plain_output_state, _rebuild,
)
from .step_capture import StepCapture, _GraphPool


# Region recordings are additional to the usual inference working set. Limit
# both the number of specializations and the space they can retain per device.
_MAX_VARIANTS = 128
_MAX_RETAINED = 8 << 30
_MIN_HOST_TIME = 0.0005
_MISSING = object()


class _Arguments:
    """An input tree, the tensor leaves, and the caller's writable tensor slots.

    Only ordinary Python objects and built-in containers are traversed. Scalars
    are guards by value. The trace may replace tensors in an object's fields
    but may not replace containers, edit scalar fields, or mutate input storage.
    """

    def __init__(self, args, kwargs, scalar_types):
        self.tensors = []
        self.index = {}
        self.containers = {}
        self.seen_containers = set()
        self.slots = {}
        self.objects = {}
        self.scalar_types = scalar_types
        # The call's own kwargs dictionary is fresh even if the function
        # forwards one of the caller's dictionaries with ** expansion.
        self.layout = (self.pack(args, (0,)), self.pack(kwargs, (1,), root=True))

    def pack(self, value, path, slot=None, *, state=False, root=False):
        kind = type(value)
        if isinstance(value, jt.Var):
            index = self.index.setdefault(id(value), len(self.tensors))
            if index == len(self.tensors):
                self.tensors.append(value)
            if state:
                self.slots[path] = slot, value
            return "var", index
        if kind in self.scalar_types:
            return "scalar", kind, value
        if not root:
            if id(value) in self.seen_containers:
                raise _Unreplayable("shared or cyclic argument container")
            self.seen_containers.add(id(value))
            self.containers[path] = value
        if kind in (tuple, list):
            return "sequence", kind, tuple(
                self.pack(child, path + (i,), (value, i) if kind is list else None, state=state)
                for i, child in enumerate(value)
            )
        if kind is dict:
            return "mapping", self.pack_fields(value, path, state)
        fields = _plain_output_state(value)
        if fields is None or callable(value):
            raise _Unreplayable("opaque Python argument")
        self.objects[path] = value
        return "object", kind, self.pack_fields(fields, path, True)

    def pack_fields(self, fields, path, state):
        if any(type(key) not in (int, str) for key in fields):
            raise _Unreplayable("unsupported argument key")
        return tuple((key, self.pack(value, path + (key,), (fields, key), state=state))
                     for key, value in fields.items())

    def signature(self):
        # Concrete strides are significant even for equal extents. Private
        # feeds use dense slots, so decline nondense input storage.
        if any(not value._storage_is_contiguous() for value in self.tensors):
            raise _Unreplayable("noncontiguous region input")
        return self.layout, tuple(
            (type(value), tuple(value.shape), value.dtype, value.placement_backend,
             value.device_id, tuple(value._storage_strides()), bool(value.requires_grad))
            for value in self.tensors
        ), jt.flags.amp_reg


def _restore(layout, tensors):
    kind = layout[0]
    if kind == "var":
        return tensors[layout[1]]
    if kind == "scalar":
        return layout[2]
    if kind == "sequence":
        return layout[1](_restore(child, tensors) for child in layout[2])
    if kind == "mapping":
        return {key: _restore(child, tensors) for key, child in layout[1]}
    value = object.__new__(layout[1])
    vars(value).update((key, _restore(child, tensors)) for key, child in layout[2])
    return value


def _changes(before, after):
    if (before.containers.keys() != after.containers.keys()
            or any(value is not after.containers[path] for path, value in before.containers.items())
            or before.layout != after.layout):
        raise _Unreplayable("region changed the structure of its arguments")
    changed = []
    for path, (slot, old) in before.slots.items():
        new = after.slots[path][1]
        if new is not old:
            if slot is None or id(new) in before.index or new._is_view():
                raise _Unreplayable("region rebound a tensor with unsupported aliasing")
            changed.append(path)
    return tuple(changed)


def _versions(tensors):
    return tuple((value.var_ptr, value._saved_storage_version()) for value in tensors)


class _ModuleState:
    """Guard the module tree, including replacements of parameters and hooks."""

    def __init__(self, module):
        from jittor._core.module import _walk

        self.members = []
        self.containers = []
        for _, child in _walk(module):
            attrs = vars(child)
            self.members.append((weakref.ref(child), tuple(attrs), tuple(map(id, attrs.values())),
                                 getattr(type(child), "forward", None), type(child).execute))
            for value in attrs.values():
                if type(value) is list:
                    self.containers.append((value, tuple(map(id, value))))
                elif type(value) is dict:
                    self.containers.append((value, (tuple(value), tuple(map(id, value.values())))))
        self.parameters = _module_vars(module)
        self.pointers = [value.var_ptr for value in self.parameters]
        self.grads = [bool(value.requires_grad) for value in self.parameters]

    def valid(self):
        for member, keys, values, forward, execute in self.members:
            child = member()
            if (child is None or child.is_training() or child._has_hooks()
                    or getattr(type(child), "forward", None) is not forward
                    or type(child).execute is not execute):
                return False
            attrs = vars(child)
            if ("forward" in attrs or "_fsdp_state" in attrs or "_hf_hook" in attrs
                    or tuple(attrs) != keys or tuple(map(id, attrs.values())) != values):
                return False
        for container, expected in self.containers:
            current = ((tuple(container), tuple(map(id, container.values()))) if type(container) is dict
                       else tuple(map(id, container)))
            if current != expected:
                return False
        return jt.core._first_changed_step_leaf(self.parameters, self.pointers, self.grads) < 0


class _Region:
    def __init__(self, module, call, arguments, changes, limit, pool):
        self.module = weakref.ref(module)
        self.template = None
        self.arguments = tuple(arguments.objects)
        self.changes = changes
        self.layout = arguments.layout
        self.scalar_types = arguments.scalar_types
        self.call = call
        self_ref = weakref.ref(self)

        def trace(*tensors):
            return self_ref().trace(*tensors)

        self.step = StepCapture(trace, exact_random=True, max_retained_bytes=limit)
        self.step._seen = self.step._call_signature(arguments.tensors, {})
        self.step._record_at = 1
        self.step._pool = pool

    def trace(self, *tensors):
        args, kwargs = (_restore(layout, tensors) for layout in self.layout)
        before = _Arguments(args, kwargs, self.scalar_types)
        versions = _versions(before.tensors)
        result = self.call(self.module(), args, kwargs)
        after = _Arguments(args, kwargs, self.scalar_types)
        if _versions(before.tensors) != versions or _changes(before, after) != self.changes:
            raise _Unreplayable("region changed its tensor writes")
        updates = [after.slots[path][1] for path in self.changes]
        # Input aliases (including the state object returned by a decoder)
        # are supplied by the caller at rebuild time.
        feeds = list(tensors) + [before.objects[path] for path in self.arguments]
        leaves = feeds + updates
        index = {id(value): i for i, value in enumerate(leaves)}
        aliases = {id(value): index[id(value)] for value in feeds[len(tensors):]}
        self.template = _output_template(result, leaves, index, aliases)
        input_ids = {int(value.id) for value in tensors}
        if any(value._is_view() and value._view_base_id() in input_ids
               for value in leaves[len(feeds):]):
            raise _Unreplayable("region returned a view of a cloned input")
        return tuple(leaves[len(feeds):])

    def run(self, arguments):
        with _no_auto():
            outputs = self.step(*arguments.tensors)
        for path, value in zip(self.changes, outputs):
            (owner, key), _ = arguments.slots[path]
            owner[key] = value
        aliases = [arguments.objects[path] for path in self.arguments]
        return _rebuild(self.template, [*arguments.tensors, *aliases, *outputs])


class ModuleRegions:
    """Bounded, exact-shape region replay owned by a compiled inference call."""

    def __init__(self, stats):
        self.stats = stats
        stats.update(region_graph=0, region_captured=0, region_replayed=0)
        self.modules = {}
        self.variants = 0
        self.retained = 0
        self.pool = None
        import torch

        self.scalar_types = (type(None), bool, int, float, str, torch.device, torch.dtype)
        self.precision = lambda: (torch.get_float32_matmul_precision(),
                                  torch.backends.cudnn.allow_tf32,
                                  torch.are_deterministic_algorithms_enabled())
        device = jt.core.current_device()
        free, total = torch.cuda.mem_get_info(device)
        self.device = device
        self.budget = min(_MAX_RETAINED, free // 2, total // 3)

    @contextmanager
    def scope(self):
        token = _module_regions.set(self)
        try:
            yield
        finally:
            _module_regions.reset(token)

    def call(self, module, args, kwargs, eager):
        if module._has_hooks():
            with _no_auto():
                return eager(module, args, kwargs)
        # A plain tensor-only operation remains in the surrounding lazy
        # graph. Input staging and a launch per small module are more
        # expensive than constructing those operations together.
        if (not jt.flags.no_grad or jt.flags.keep_graph
                or not any(not isinstance(value, jt.Var) and type(value) not in self.scalar_types
                           and _plain_output_state(value) is not None
                           for value in (*args, *kwargs.values()))):
            return eager(module, args, kwargs)

        try:
            arguments = _Arguments(args, kwargs, self.scalar_types)
            key = arguments.signature(), self.precision()
        except _Unreplayable:
            return eager(module, args, kwargs)
        if not arguments.slots or jt.core.current_device() != self.device:
            return eager(module, args, kwargs)

        owner = id(module)
        entry = self.modules.get(owner)
        if entry is None or entry[0]() is not module:
            if len(self.modules) >= _MAX_VARIANTS:
                return eager(module, args, kwargs)
            state = _ModuleState(module)
            if not state.valid():
                return eager(module, args, kwargs)
            entry = self.modules[owner] = weakref.ref(module), state, {}
        _, state, variants = entry
        if not state.valid():
            for variant in variants.values():
                if isinstance(variant, _Region):
                    variant.step.invalidate()
            del self.modules[owner]
            return eager(module, args, kwargs)

        region = variants.get(key, _MISSING)
        if region is False:
            return eager(module, args, kwargs)
        if region is _MISSING:
            return self.observe(variants, key, module, args, kwargs, eager, state, arguments)
        if isinstance(region, tuple):
            remaining = self.budget - self.retained
            feeds = sum(value.numel() * _element_size(value.dtype) for value in arguments.tensors)
            if self.variants >= _MAX_VARIANTS or remaining < 3 * feeds:
                return eager(module, args, kwargs)
            limit = max(1, min(jt.flags.auto_graph_replay_retain_bytes or remaining, remaining - feeds))
            if self.pool is None:
                # Sequential regions can recycle scratch while their own
                # input and output slots stay live for later calls.
                self.pool = _GraphPool()
            region = variants[key] = _Region(module, eager, arguments, region, limit, self.pool)
            self.retained += feeds
            self.variants += 1

        before = region.step.stats.copy()
        try:
            result = region.run(arguments)
        except _Unreplayable:
            region.step.invalidate()
            variants[key] = False
        else:
            if region.step._capture is not None and not before["captured"]:
                self.retained += region.step._capture.graph_bytes
            for label in ("graph", "captured", "replayed"):
                self.stats["region_" + label] += region.step.stats[label] - before[label]
            if region.step.refused or region.step.graph_refused:
                region.step.invalidate()
                variants[key] = False
            return result
        return eager(module, args, kwargs)

    def observe(self, variants, key, module, args, kwargs, eager, state, arguments):
        if len(variants) >= _MAX_VARIANTS or self.retained >= self.budget:
            return eager(module, args, kwargs)
        versions = _versions(arguments.tensors)
        reads = jt.core._host_readback_count()
        start = perf_counter()
        with _capture_barriers() as barriers, _no_auto():
            result = eager(module, args, kwargs)
        variants[key] = False
        if (perf_counter() - start < _MIN_HOST_TIME or barriers
                or jt.core._host_readback_count() != reads or not state.valid()
                or _versions(arguments.tensors) != versions):
            return result
        try:
            updated = _Arguments(args, kwargs, self.scalar_types)
            changes = _changes(arguments, updated)
            _output_template(result, [], {}, {id(value) for value in updated.objects.values()})
        except _Unreplayable:
            return result
        if changes:
            variants[key] = changes
        return result
