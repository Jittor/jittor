"""Replay inference calls with explicit tensor state inside a broken step."""

from time import perf_counter
import weakref

import jittor as jt

from .graph_replay import (
    _TRACING, _Unreplayable, _capture_barriers, _element_size, _module_vars,
    _no_auto, _output_template, _rebuild,
)
from .step_capture import StepCapture, _GraphPool


# Region recordings are additional to the usual inference working set. Limit
# both the number of specializations and the space they can retain per device.
_MAX_VARIANTS = 256
_MAX_RETAINED = 8 << 30
_MIN_HOST_TIME = 0.0005
_MISSING = object()
_PLAIN_DESC_CACHE = weakref.WeakKeyDictionary()
_NO_PLAIN_DESC = object()
_NATIVE_MODULE_STATE_VALID = getattr(jt.core, "_module_state_valid", None)
_NATIVE_REGION_TENSOR_SPECS = getattr(jt.core, "_region_tensor_specs", None)


def _fast_plain_state(value):
    cls = type(value)
    desc = _PLAIN_DESC_CACHE.get(cls)
    if desc is None:
        from types import GetSetDescriptorType
        if any(getattr(cls, name, None) is not getattr(object, name, None) for name in (
            "__new__", "__getattribute__", "__setattr__", "__getstate__", "__setstate__",
            "__reduce__", "__reduce_ex__", "__copy__", "__del__",
        )) or any(base.__dict__.get("__slots__") for base in cls.__mro__):
            desc = _NO_PLAIN_DESC
        else:
            found = next((base.__dict__["__dict__"] for base in cls.__mro__
                          if "__dict__" in base.__dict__), None)
            desc = found if isinstance(found, GetSetDescriptorType) else _NO_PLAIN_DESC
        try:
            _PLAIN_DESC_CACHE[cls] = desc
        except TypeError:
            pass
    if desc is _NO_PLAIN_DESC:
        return None
    return desc.__get__(value, cls) or None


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
            vid = id(value)
            index = self.index.get(vid)
            if index is None:
                index = len(self.tensors)
                self.index[vid] = index
                self.tensors.append(value)
            if state:
                self.slots[path] = (slot, value)
            return ("var", index)
        if kind in self.scalar_types or (state and isinstance(value, type)):
            return ("scalar", type if isinstance(value, type) else kind, value)
        if not root:
            vid = id(value)
            if vid in self.seen_containers:
                raise _Unreplayable("shared or cyclic argument container")
            self.seen_containers.add(vid)
            self.containers[path] = value
        if kind is tuple:
            items = []
            for i, child in enumerate(value):
                items.append(self.pack(child, path + (i,), None, state=state))
            return ("sequence", tuple, tuple(items))
        if kind is list:
            items = []
            for i, child in enumerate(value):
                items.append(self.pack(child, path + (i,), (value, i), state=state))
            return ("sequence", list, tuple(items))
        if kind is dict:
            return ("mapping", self.pack_fields(value, path, state))
        fields = _fast_plain_state(value)
        if fields is None or callable(value):
            raise _Unreplayable("opaque Python argument")
        self.objects[path] = value
        return ("object", kind, self.pack_fields(fields, path, True))

    def pack_fields(self, fields, path, state):
        items = []
        for key, value in fields.items():
            kt = type(key)
            if kt is not str and kt is not int:
                raise _Unreplayable("unsupported argument key")
            items.append((key, self.pack(value, path + (key,), (fields, key), state=state)))
        return tuple(items)

    def signature(self):
        # Concrete strides are significant even for equal extents. Private
        # feeds use dense slots, so decline nondense input storage.
        native_specs = _NATIVE_REGION_TENSOR_SPECS
        if native_specs is not None:
            specs = native_specs(self.tensors)
            if specs is None:
                raise _Unreplayable("noncontiguous region input")
            return self.layout, specs, jt.flags.amp_reg
        specs = []
        for value in self.tensors:
            if not value._storage_is_contiguous():
                raise _Unreplayable("noncontiguous region input")
            specs.append((
                type(value), tuple(value.shape), value.dtype, value.placement_backend,
                value.device_id, tuple(value._storage_strides()), bool(value.requires_grad),
            ))
        return self.layout, tuple(specs), jt.flags.amp_reg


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

        # Walking parameters lazily creates traversal caches on the module
        # and its children. Finish that walk before recording attribute IDs.
        self.parameters = _module_vars(module)
        self.members = []
        self.dict_containers = []
        self.list_containers = []
        for _, child in _walk(module):
            attrs = child.__dict__
            cls = type(child)
            self.members.append((
                weakref.ref(child), cls, tuple(attrs), tuple(map(id, attrs.values())),
                getattr(cls, "forward", None), cls.execute,
            ))
            def _record_container(value, depth):
                if depth > 4:
                    return
                vt = type(value)
                if vt is list:
                    self.list_containers.append((value, tuple(map(id, value))))
                    for item in value:
                        if type(item) in (list, dict):
                            _record_container(item, depth + 1)
                elif vt is dict:
                    self.dict_containers.append((value, tuple(value), tuple(map(id, value.values()))))
                    for item in value.values():
                        if type(item) in (list, dict):
                            _record_container(item, depth + 1)

            for value in attrs.values():
                if type(value) in (list, dict):
                    _record_container(value, 0)
        self.pointers = [value.var_ptr for value in self.parameters]
        self.grads = [bool(value.requires_grad) for value in self.parameters]

    def valid(self):
        native_valid = _NATIVE_MODULE_STATE_VALID
        if native_valid is not None:
            return native_valid(
                self.members, self.list_containers, self.dict_containers,
                self.parameters, self.pointers, self.grads,
            )
        for member, cls, keys, values, forward, execute in self.members:
            child = member()
            if child is None or type(child) is not cls:
                return False
            attrs = child.__dict__
            if (attrs.get("is_train", True)
                    or (child._hook_table_created and child._has_hooks())
                    or getattr(cls, "forward", None) is not forward
                    or cls.execute is not execute):
                return False
            if ("forward" in attrs or "_fsdp_state" in attrs or "_hf_hook" in attrs
                    or tuple(attrs) != keys or tuple(map(id, attrs.values())) != values):
                return False
        for container, expected in self.list_containers:
            if tuple(map(id, container)) != expected:
                return False
        for container, exp_keys, exp_vals in self.dict_containers:
            if tuple(container) != exp_keys or tuple(map(id, container.values())) != exp_vals:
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

        self.step = StepCapture(
            trace, exact_random=True, max_retained_bytes=limit, _record_delay=0)
        self.step._seen = self.step._call_signature(arguments.tensors, {})
        self.step._record_at = 0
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
        self._composite = {}
        self._observing = False
        self._empty_steps = 0
        self._step_progress = False
        self.variants = 0
        self.retained = 0
        self._pool_scratch = 0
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

    def begin_step(self):
        self._step_progress = False

    def end_step(self):
        if self._step_progress or self.variants > 0:
            self._empty_steps = 0
        else:
            self._empty_steps += 1

    def exhausted(self):
        return self._empty_steps >= 2 and self.variants == 0

    def _is_composite(self, module):
        owner = id(module)
        entry = self._composite.get(owner)
        if entry is not None and entry[0]() is module:
            return entry[1]
        is_comp = any(isinstance(v, jt.nn.Module) for v in vars(module).values())
        self._composite[owner] = (weakref.ref(module), is_comp)
        return is_comp

    def scope(self):
        from jittor.compat.torch.nn_frontend import module_replay_scope

        return module_replay_scope(self)

    def call(self, module, args, kwargs, eager):
        if self._observing or not jt.flags.no_grad or jt.flags.keep_graph:
            return eager(module, args, kwargs)
        if module._has_hooks():
            with _no_auto():
                return eager(module, args, kwargs)
        has_state_obj = False
        if not kwargs and len(args) == 1 and isinstance(args[0], jt.Var):
            if not self._is_composite(module):
                return eager(module, args, kwargs)
        else:
            scalar_types = self.scalar_types
            for value in args:
                if (not isinstance(value, jt.Var) and type(value) not in scalar_types
                        and _fast_plain_state(value) is not None):
                    has_state_obj = True
                    break
            if not has_state_obj and kwargs:
                for value in kwargs.values():
                    if (not isinstance(value, jt.Var) and type(value) not in scalar_types
                            and _fast_plain_state(value) is not None):
                        has_state_obj = True
                        break
            if not has_state_obj and not self._is_composite(module):
                return eager(module, args, kwargs)

        owner = id(module)
        entry = self.modules.get(owner)
        has_regions = entry is not None and entry[0]() is module and entry[3]
        try:
            arguments = _Arguments(args, kwargs, self.scalar_types)
            key = arguments.signature(), self.precision()
        except _Unreplayable:
            if has_regions:
                self._observing = True
                try:
                    return eager(module, args, kwargs)
                finally:
                    self._observing = False
            return eager(module, args, kwargs)
        if (has_state_obj and not arguments.slots) or not arguments.tensors or jt.core.current_device() != self.device:
            if has_regions:
                self._observing = True
                try:
                    return eager(module, args, kwargs)
                finally:
                    self._observing = False
            return eager(module, args, kwargs)

        if entry is None or entry[0]() is not module:
            if len(self.modules) >= _MAX_VARIANTS:
                return eager(module, args, kwargs)
            state = _ModuleState(module)
            if not state.valid():
                return eager(module, args, kwargs)
            entry = self.modules[owner] = [weakref.ref(module), state, {}, False]
        _, state, variants, has_regions = entry
        region = variants.get(key, _MISSING)
        if region is False:
            if has_regions:
                self._observing = True
                try:
                    return eager(module, args, kwargs)
                finally:
                    self._observing = False
            return eager(module, args, kwargs)
        if not state.valid():
            for variant in variants.values():
                if isinstance(variant, _Region):
                    variant.step.invalidate()
            del self.modules[owner]
            return eager(module, args, kwargs)
        if region is _MISSING:
            return self.observe(variants, key, module, args, kwargs, eager, state, arguments)
        created_feeds = 0
        if isinstance(region, tuple):
            remaining = self.budget - self.retained
            feeds = sum(value.numel() * _element_size(value.dtype) for value in arguments.tensors)
            if self.variants >= _MAX_VARIANTS or remaining < 3 * feeds:
                return eager(module, args, kwargs)
            # StepCapture.graph_bytes already includes private_input_bytes (== feeds),
            # outputs, scratch, and packed_bytes, so pass the full remaining region
            # budget rather than deducting feeds a second time.
            limit = max(1, min(jt.flags.auto_graph_replay_retain_bytes or remaining, remaining))
            if self.pool is None:
                # Sequential regions can recycle scratch while their own
                # input and output slots stay live for later calls.
                self.pool = _GraphPool()
            region = variants[key] = _Region(module, eager, arguments, region, limit, self.pool)
            entry[3] = True
            self.retained += feeds
            created_feeds = feeds
            self.variants += 1
            self._step_progress = True

        before = region.step.stats.copy()
        try:
            result = region.run(arguments)
        except _Unreplayable:
            region.step.invalidate()
            if created_feeds:
                self.retained = max(0, self.retained - created_feeds)
            variants[key] = False
        else:
            for label in ("graph", "captured", "replayed"):
                self.stats["region_" + label] += region.step.stats[label] - before[label]
            if region.step.refused or region.step.graph_refused:
                region.step.invalidate()
                if created_feeds:
                    self.retained = max(0, self.retained - created_feeds)
                variants[key] = False
            else:
                if region.step._capture is not None and not before["captured"]:
                    cap = region.step._capture
                    out_bytes = sum(o.numel() * _element_size(o.dtype) for o in cap.outputs)
                    # private_input_bytes was already charged via `feeds` above;
                    # packed_bytes is persistent per-region storage; only the
                    # remaining working-set bytes share the region scratch pool.
                    persistent = out_bytes + cap.packed_bytes
                    scratch = max(0, cap.graph_bytes - cap.private_input_bytes - persistent)
                    extra_scratch = max(0, scratch - self._pool_scratch)
                    self._pool_scratch += extra_scratch
                    self.retained += persistent + extra_scratch
                self._step_progress = True
            return result
        return eager(module, args, kwargs)

    def observe(self, variants, key, module, args, kwargs, eager, state, arguments):
        if len(variants) >= _MAX_VARIANTS or self.retained >= self.budget:
            return eager(module, args, kwargs)
        versions = _versions(arguments.tensors)
        reads = jt.core._host_readback_count()
        start = perf_counter()
        self._observing = True
        _TRACING[0] += 1
        try:
            with _capture_barriers() as barriers, _no_auto():
                result = eager(module, args, kwargs)
        finally:
            _TRACING[0] -= 1
            self._observing = False
        elapsed = perf_counter() - start
        variants[key] = False
        min_time = _MIN_HOST_TIME if arguments.slots else _MIN_HOST_TIME * 4
        if (elapsed < min_time or barriers
                or jt.core._host_readback_count() != reads or not state.valid()
                or _versions(arguments.tensors) != versions):
            return result
        try:
            updated = _Arguments(args, kwargs, self.scalar_types)
            changes = _changes(arguments, updated)
            out_leaves = []
            _output_template(result, out_leaves, {}, {id(value) for value in updated.objects.values()})
        except _Unreplayable:
            return result
        if changes or (not arguments.slots and out_leaves):
            variants[key] = changes
            self._step_progress = True
        return result
