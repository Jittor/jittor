"""Installation-owned NN types; implementation lives outside type factories."""
from collections import OrderedDict
import types
import inspect
from contextlib import contextmanager
from functools import partial
from threading import Lock

from jittor._core.dtypes import dtype_name
from jittor._runtime.graph_replay import _module_regions
from .frontend import _default_tensor_dtype, make_parameter_type, tensor_frontend
from .parameter_containers import make_parameter_containers
from .nn_adoption import adopt_owned_children

_EMPTY_EXTERNAL = frozenset()
_FLOATING_DTYPES = frozenset(
    ("float16", "bfloat16", "float32", "float64", "complex64", "complex128")
)
_POSITIONAL_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)
_KEYWORD_KINDS = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


def _lstm_execute(self, input, hx=None):
    # Torch accepts both [h, c] and (h, c). Native recurrence uses a tuple
    # to distinguish the two states from a single tensor with a layer axis.
    if isinstance(hx, list):
        hx = tuple(hx)
    return self._torch_native_layer.execute(self, input, hx)


def _recurrent_all_weights(module):
    """Resolve live parameters in Torch layer, direction and gate-group order."""
    names = ["weight_ih", "weight_hh"]
    if module.bias:
        names.extend(("bias_ih", "bias_hh"))
    if module.proj_size:
        names.append("weight_hr")
    directions = ("", "_reverse") if module.bidirectional else ("",)
    return [
        [getattr(module, f"{name}_l{layer}{direction}") for name in names]
        for layer in range(module.num_layers)
        for direction in directions
    ]


def module_setattr(module, name, value):
    owner = type(module)._nn_frontend_owner
    attributes = vars(module)
    if attributes.get("_native_parameter_construction", False):
        return owner.native_module.__setattr__(module, name, value)
    layers = attributes.get("layers")
    if layers is not None and isinstance(module, owner.sequential_type) and name in layers:
        if value is not None and not isinstance(value, owner.native_module):
            raise TypeError(f"cannot assign '{type(value).__name__}' as child module '{name}'")
        # Sequential's registry, traversal and forward all read this mapping.
        layers[name] = value
        return
    tv = type(value)
    if tv is int or tv is float or tv is bool or tv is str or tv is bytes:
        object.__setattr__(module, name, value)
        return
    if value is None:
        return owner.native_module.__setattr__(module, name, value)
    if getattr(tv, "_torch_is_buffer", False) and not name.startswith("_"):
        module.register_buffer(name, value, persistent=getattr(value, "persistent", True))
        return
    param_type = owner.Parameter
    is_param = tv is param_type
    is_var = is_param or tv is owner.tensor_type or isinstance(value, owner.var_type)
    if is_var:
        if not is_param:
            is_param = isinstance(value, param_type)
        if not name.startswith("_"):
            parameters = attributes.setdefault("_parameter_names", set())
            non_parameters = attributes.setdefault("_non_parameter_names", set())
            if is_param:
                parameters.add(name)
                non_parameters.discard(name)
                attributes.setdefault("_buffer_names", set()).discard(name)
                attributes.setdefault("_non_persistent_buffer_names", set()).discard(name)
            elif name not in attributes.get("_buffer_names", ()):
                if name not in parameters:
                    non_parameters.add(name)
        if is_param and name in attributes and not isinstance(attributes[name], owner.module_or_var):
            del attributes[name]
        object.__setattr__(module, name, value)
        return
    # torch registers a submodule or parameter when one is first assigned. A
    # name that held something else until then -- diffusers writes
    # `self.mid_block = None` and builds the block later -- is registered at
    # that point, after everything registered in between. Attributes keep the
    # position of their first assignment, so move the name to the end: without
    # it `named_parameters()` listed an SD UNet's mid block before its up
    # blocks, where torch lists it after, and anything pairing parameters by
    # position paired the wrong ones.
    if isinstance(value, owner.native_module):
        if name in attributes and not isinstance(attributes[name], owner.module_or_var):
            del attributes[name]
        return owner.native_module.__setattr__(module, name, value)
    object.__setattr__(module, name, value)


#: The native module call (`src/bindings/pyjt/py_module_call.h`), once the
#: nn installer has bound it: the same scope and dispatch, without the frames.
_NATIVE_CALL = None
_SET_MODULE_CALL_BYPASS = None
_GLOBAL_HOOKS_ACTIVE = False
_region_scope_lock = Lock()
_region_scope_count = 0
_region_dispatch = None


def _sync_module_call_bypass():
    setter = _SET_MODULE_CALL_BYPASS
    if setter is not None:
        setter(bool(_GLOBAL_HOOKS_ACTIVE or _region_scope_count > 0))


def set_global_hooks_active(active):
    global _GLOBAL_HOOKS_ACTIVE
    _GLOBAL_HOOKS_ACTIVE = bool(active)
    _sync_module_call_bypass()


def module_call(module, *args, **kwargs):
    native = _NATIVE_CALL
    if native is not None and not _GLOBAL_HOOKS_ACTIVE:
        return native(module, args, kwargs)
    return python_module_call(module, *args, **kwargs)


def _python_call(module, args, kwargs):
    return python_module_call(module, *args, **kwargs)


def _call_replay_region(eager, module, args, kwargs):
    regions = _module_regions.get()
    if regions is None:
        return eager(module, args, kwargs)
    return regions.call(module, args, kwargs, eager)


@contextmanager
def module_replay_scope(replay):
    """Install the replay dispatcher for the duration of a broken step."""
    global _NATIVE_CALL, _region_scope_count, _region_dispatch
    with _region_scope_lock:
        if _region_scope_count == 0:
            original = _NATIVE_CALL
            eager = _python_call if original is None else original
            dispatch = partial(_call_replay_region, eager)
            _region_dispatch = original, dispatch
            _NATIVE_CALL = dispatch
        _region_scope_count += 1
        _sync_module_call_bypass()
    token = _module_regions.set(replay)
    try:
        yield
    finally:
        _module_regions.reset(token)
        with _region_scope_lock:
            _region_scope_count -= 1
            if _region_scope_count == 0:
                original, dispatch = _region_dispatch
                if _NATIVE_CALL is dispatch:
                    _NATIVE_CALL = original
                _region_dispatch = None
            _sync_module_call_bypass()


def module_init(module, *args, **kwargs):
    """The native ``Module`` initializer, republished on ``torch.nn.Module``.

    Torch subclasses reach it with ``super(nn.Linear, self).__init__()``. A
    ``super`` lookup reads only each class's own dict along the instance MRO,
    so this entry has to exist here: without it the lookup walked past
    ``torch.nn.Module`` down to the adapted class's native layer and demanded
    that layer's arguments (PEFT's VERA and BoFT adapters call it this way).
    """
    type(module)._torch_native_module.__init__(module, *args, **kwargs)


def register_full_backward_hook(module, hook, prepend=False):
    """Register a hook receiving this call's positional input and output gradients."""
    return module._add_hook("_full_backward_hooks", hook, prepend=prepend)


def python_module_call(module, *args, **kwargs):
    owner = type(module)._nn_frontend_owner
    # A forward follows its inputs' device; only constructors use the default.
    # The first tensor argument is the reference, as `*_like` uses its source.
    # When it has no explicit placement the module's own placement decides
    # (`_placement_reference`), never the default one.
    with tensor_frontend(owner.tensor_type,
                         like=_placement_reference(owner, module, args, kwargs),
                         default_placement=False):
        return owner.native_module.__call__(module, *args, **kwargs)


def _placement_reference(owner, module, args, kwargs):
    """The tensor a forward's allocations follow.

    The first tensor argument, when it carries an explicit placement: the
    input decides, as before. An argument with none leaves the choice open,
    and then the module's own explicitly placed parameters decide, because
    they are the operands that cannot follow. A torch module left at its
    default CPU placement and called with an unplaced accelerator tensor has
    to run where its parameters live: letting the runtime decide put the
    forward's intermediates on the accelerator while the parameters stayed on
    the host, and the first two-operand op refused the mix. Under autocast in
    particular the portable convolution builds that contraction itself, which
    put the forward on the parameters' device.
    """
    backend = getattr(owner.tensor_type, "_frontend_backend", None)
    reference = _first_tensor(owner, args, kwargs)
    if backend is None:
        return reference
    var_type = backend.Var
    if reference is not None and getattr(reference, "placement_backend", -1) >= 0:
        return reference
    for value in getattr(module, "__dict__", {}).values():
        if isinstance(value, var_type) and getattr(value, "placement_backend", -1) >= 0:
            return value
    return reference


def _first_tensor(owner, args, kwargs):
    # No backend, no placement to follow -- `tensor_frontend` passes those
    # straight through too.
    backend = getattr(owner.tensor_type, "_frontend_backend", None)
    if backend is None:
        return None
    var_type = backend.Var
    for value in args:
        if isinstance(value, var_type):
            return value
    for value in kwargs.values():
        if isinstance(value, var_type):
            return value
    return None


def _init_group_norm(native_init, module, num_groups, num_channels, eps=1e-5,
                     affine=True, device=None, dtype=None, *, is_train=True):
    # The frontend applies device and dtype around the native initializer.
    native_init(module, num_groups, num_channels, eps, affine, is_train)


def _init_instance_norm(native_init, module, num_features, eps=1e-5, momentum=0.1,
                        affine=False, track_running_stats=False, device=None,
                        dtype=None, *, is_train=True, sync=True):
    native_init(module, num_features, eps, 0.1, affine, is_train, sync)
    module.momentum = momentum
    module.track_running_stats = bool(track_running_stats)
    if not affine:
        module.weight = None
        module.bias = None
    if module.track_running_stats:
        backend = module._nn_frontend_owner.backend
        module.register_buffer(
            "running_mean", backend.zeros((num_features,), dtype="float32").stop_grad()
        )
        module.register_buffer(
            "running_var", backend.ones((num_features,), dtype="float32").stop_grad()
        )
        module.register_buffer(
            "num_batches_tracked", backend.array(0, dtype="int64").stop_grad()
        )
    else:
        module.register_buffer("running_mean", None)
        module.register_buffer("running_var", None)
        module.register_buffer("num_batches_tracked", None)


def _instance_norm_execute(self, x):
    backend = self._nn_frontend_owner.backend
    if not self.track_running_stats:
        return self._torch_native_layer.execute(self, x)
    ndim = x.ndim
    spatial_rank = self._spatial_dims
    if spatial_rank is not None and ndim not in (spatial_rank + 1, spatial_rank + 2):
        raise ValueError(f"expected {spatial_rank + 1}D or {spatial_rank + 2}D input (got {ndim}D input)")
    batched = spatial_rank is None or ndim == spatial_rank + 2
    channel_axis = 1 if batched else 0
    c = int(self.num_features)
    if x.shape[channel_axis] != c:
        raise ValueError(f"expected {c} channels, got {x.shape[channel_axis]}")
    spatial_dims = tuple(range(channel_axis + 1, ndim))
    bcast_shape = (1,) * channel_axis + (c,) + (1,) * len(spatial_dims)
    if self.is_training() or self.running_mean is None or self.running_var is None:
        mean = x.mean(dims=spatial_dims, keepdims=True)
        diff = x - mean
        var = (diff * diff).mean(dims=spatial_dims, keepdims=True)
        out = diff / backend.sqrt(var + self.eps)
        if self.is_training() and self.running_mean is not None and self.running_var is not None:
            n_spatial = 1
            for d in spatial_dims:
                n_spatial *= int(x.shape[d])
            with backend.no_grad():
                factor = 0.0 if self.momentum is None else float(self.momentum)
                var_unbiased = var * (float(n_spatial) / float(n_spatial - 1)) if n_spatial > 1 else var
                if batched:
                    stat_mean = mean.mean(dims=(0,)).reshape((c,))
                    stat_var = var_unbiased.mean(dims=(0,)).reshape((c,))
                else:
                    stat_mean = mean.reshape((c,))
                    stat_var = var_unbiased.reshape((c,))
                self.running_mean.assign(
                    (1.0 - factor) * self.running_mean + factor * stat_mean.cast(self.running_mean.dtype)
                )
                self.running_var.assign(
                    (1.0 - factor) * self.running_var + factor * stat_var.cast(self.running_var.dtype)
                )
    else:
        r_mean = self.running_mean.reshape(bcast_shape).cast(x.dtype)
        r_var = self.running_var.reshape(bcast_shape).cast(x.dtype)
        out = (x - r_mean) / backend.sqrt(r_var + self.eps)
    if self.weight is not None:
        out = out * self.weight.reshape(bcast_shape)
    if self.bias is not None:
        out = out + self.bias.reshape(bcast_shape)
    return out


def _reset_multihead_parameters(module, dtype_name=None):
    # The Torch frontend owns the public init namespace. Resolve it afresh
    # so normal initialization scopes and user overrides are observed, and
    # keep existing Parameter objects rather than reassigning casts.
    owner = type(module)._nn_frontend_owner
    init = owner.modules[id(owner.backend.nn)].init
    if module._qkv_same_embed_dim:
        init.xavier_uniform_(module.in_proj_weight)
    else:
        init.xavier_uniform_(module.q_proj_weight)
        init.xavier_uniform_(module.k_proj_weight)
        init.xavier_uniform_(module.v_proj_weight)
    if module.in_proj_bias is not None:
        init.constant_(module.in_proj_bias, 0.0)
        init.constant_(module.out_proj.bias, 0.0)
    if module.bias_k is not None:
        init.xavier_normal_(module.bias_k)
    if module.bias_v is not None:
        init.xavier_normal_(module.bias_v)


_SEQUENTIAL_OWNED_ATTRS = frozenset((
    "layers",
    "_modules",
    "_parameters",
    "_buffers",
    "_native_parameter_construction",
))


def _is_primitive(value):
    kind = type(value)
    return (value is None or kind is int or kind is float or kind is bool
            or kind is str or kind is bytes)


def _constructor_external_objects(owner, args, kwargs):
    for value in args:
        if not _is_primitive(value):
            return owner.external_objects(args, kwargs)
    if kwargs:
        for value in kwargs.values():
            if not _is_primitive(value):
                return owner.external_objects(args, kwargs)
    return _EMPTY_EXTERNAL


def _is_adopted_sequential_container(owner, module):
    attrs = vars(module)
    layers = attrs.get("layers")
    if not isinstance(layers, dict):
        return False
    if not attrs.keys() <= _SEQUENTIAL_OWNED_ATTRS:
        return False
    frontend_module = owner.Module
    for value in layers.values():
        if value is not None and not isinstance(value, frontend_module):
            return False
    return True


_MISSING = object()


def _can_skip_sequential_external_scan(owner, native, module, args):
    cls = type(module)
    if (
        inspect.getattr_static(cls, "__getattribute__", _MISSING) is not object.__getattribute__
        or inspect.getattr_static(cls, "__setattr__", _MISSING) is not inspect.getattr_static(native, "__setattr__", _MISSING)
        or inspect.getattr_static(cls, "add_module", _MISSING) is not inspect.getattr_static(native, "add_module", _MISSING)
        or inspect.getattr_static(cls, "append", _MISSING) is not inspect.getattr_static(native, "append", _MISSING)
        or inspect.getattr_static(cls, "_modules", _MISSING) is not inspect.getattr_static(native, "_modules", _MISSING)
        or inspect.getattr_static(cls, "layers", _MISSING) is not _MISSING
    ):
        return False
    if not vars(module).keys() <= _SEQUENTIAL_OWNED_ATTRS:
        return False
    frontend_module = owner.Module
    for arg in args:
        if arg is None:
            continue
        arg_type = type(arg)
        if arg_type is OrderedDict:
            for key, item in arg.items():
                if type(key) is not str:
                    return False
                if item is not None and not isinstance(item, frontend_module):
                    return False
        elif arg_type is list or arg_type is tuple:
            for item in arg:
                if item is not None and not isinstance(item, frontend_module):
                    return False
        elif (
            isinstance(arg, frontend_module)
            and not isinstance(arg, (OrderedDict, list, tuple, types.GeneratorType))
        ):
            continue
        else:
            return False
    return True


class LayerInitializer:
    """Descriptor binds one native initializer to one frontend owner."""
    def __init__(self, owner, native):
        self.owner = owner
        self.native = native
        nn_mod = owner.backend.nn
        self._sequential = native is getattr(nn_mod, "Sequential", None)
        self._group_norm = native is getattr(nn_mod, "GroupNorm", None)
        self._conv1d = native is getattr(nn_mod, "Conv1d", None)
        self._is_embedding = native.__name__ == "Embedding"
        bn_base = getattr(nn_mod, "BatchNorm", ())
        self._is_batch_norm = isinstance(bn_base, type) and issubclass(native, bn_base)
        standard_norms = tuple(
            getattr(nn_mod, name, None)
            for name in ("BatchNorm", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d")
        )
        self._is_standard_batch_norm = self._is_batch_norm and (native in standard_norms)
        self._needs_dtype_cast = (
            native.__name__ not in ("Linear", "Embedding")
            and not getattr(native, "_torch_typed_initializer", False)
        )
        if self._group_norm:
            self.original = partial(_init_group_norm, native.__init__)
        elif (isinstance(native, type)
              and isinstance(getattr(nn_mod, "InstanceNorm", None), type)
              and issubclass(native, nn_mod.InstanceNorm)):
            self.original = partial(_init_instance_norm, native.__init__)
        else:
            self.original = native.__init__
        self.signature = inspect.signature(self.original)
        self._has_padding_mode = "padding_mode" in self.signature.parameters
        self._init_fast_bind()
        self.__wrapped__ = self.original
        self.__name__ = "__init__"

    def _init_fast_bind(self):
        params = tuple(self.signature.parameters.values())
        self._fast_bind = False
        self._max_pos = 0
        self._has_var_kw = False
        self._kw_names = _EMPTY_EXTERNAL
        self._pos_by_name = {}
        self._dtype_pos = -1
        self._dtype_kw = False
        self._device_pos = -1
        self._device_kw = False
        self._freeze_pos = -1
        self._freeze_kw = False
        self._sync_pos = -1
        self._sync_kw = False
        if not params or params[0].kind not in _POSITIONAL_KINDS:
            return
        kw_names = set()
        pos_by_name = {}
        pos_idx = 0
        for param in params[1:]:
            kind = param.kind
            if kind is inspect.Parameter.VAR_POSITIONAL:
                return
            if kind is inspect.Parameter.VAR_KEYWORD:
                self._has_var_kw = True
                continue
            pname = param.name
            if kind in _POSITIONAL_KINDS:
                if kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
                    kw_names.add(pname)
                    pos_by_name[pname] = pos_idx
                if pname == "dtype":
                    self._dtype_pos = pos_idx
                    self._dtype_kw = kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                elif pname == "device":
                    self._device_pos = pos_idx
                    self._device_kw = kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                elif pname == "_freeze":
                    self._freeze_pos = pos_idx
                    self._freeze_kw = kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                elif pname == "sync":
                    self._sync_pos = pos_idx
                    self._sync_kw = kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                pos_idx += 1
            elif kind is inspect.Parameter.KEYWORD_ONLY:
                kw_names.add(pname)
                if pname == "dtype":
                    self._dtype_kw = True
                elif pname == "device":
                    self._device_kw = True
                elif pname == "_freeze":
                    self._freeze_kw = True
                elif pname == "sync":
                    self._sync_kw = True
        self._max_pos = pos_idx
        self._kw_names = frozenset(kw_names)
        self._pos_by_name = pos_by_name
        self._fast_bind = True

    def _extract_init_options(self, module, args, kwargs):
        if self._fast_bind:
            n_args = len(args)
            if n_args <= self._max_pos:
                valid = True
                if kwargs:
                    kw_names = self._kw_names
                    pos_by_name = self._pos_by_name
                    has_var_kw = self._has_var_kw
                    for k in kwargs:
                        if not has_var_kw and k not in kw_names:
                            valid = False
                            break
                        pos = pos_by_name.get(k)
                        if pos is not None and pos < n_args:
                            valid = False
                            break
                if valid:
                    dp = self._dtype_pos
                    if dp >= 0 and dp < n_args:
                        requested_dtype = args[dp]
                    elif self._dtype_kw and "dtype" in kwargs:
                        requested_dtype = kwargs["dtype"]
                    else:
                        requested_dtype = None
                    devp = self._device_pos
                    if devp >= 0 and devp < n_args:
                        requested_device = args[devp]
                    elif self._device_kw and "device" in kwargs:
                        requested_device = kwargs["device"]
                    else:
                        requested_device = None
                    frozen = False
                    if self._is_embedding:
                        fp = self._freeze_pos
                        if fp >= 0 and fp < n_args:
                            frozen = bool(args[fp])
                        elif self._freeze_kw and "_freeze" in kwargs:
                            frozen = bool(kwargs["_freeze"])
                    sync_supplied = False
                    if self._is_standard_batch_norm:
                        sp = self._sync_pos
                        sync_supplied = (
                            (sp >= 0 and sp < n_args)
                            or (self._sync_kw and "sync" in kwargs)
                        )
                    return requested_dtype, requested_device, frozen, sync_supplied
        arguments = self.signature.bind_partial(module, *args, **kwargs).arguments
        requested_dtype = arguments.get("dtype")
        requested_device = arguments.get("device")
        frozen = bool(arguments.get("_freeze", False)) if self._is_embedding else False
        sync_supplied = "sync" in arguments if self._is_standard_batch_norm else False
        return requested_dtype, requested_device, frozen, sync_supplied

    def __get__(self, instance, owner=None):
        return self if instance is None else types.MethodType(self, instance)

    def __call__(self, module, *args, **kwargs):
        owner = self.owner
        sequential = self._sequential and not kwargs
        skip_external = sequential and _can_skip_sequential_external_scan(
            owner, self.native, module, args
        )
        padding_mode = self._take_torch_only_kwargs(kwargs) if kwargs else None
        requested_dtype, requested_device, frozen, sync_supplied = self._extract_init_options(
            module, args, kwargs
        )
        external = None if skip_external else _constructor_external_objects(owner, args, kwargs)
        with tensor_frontend(owner.tensor_type, device=requested_device):
            previous = vars(module).get("_native_parameter_construction")
            object.__setattr__(module, "_native_parameter_construction", True)
            try:
                self.original(module, *args, **kwargs)
                if sequential and _is_adopted_sequential_container(owner, module):
                    for _view_attr in ("_modules", "_parameters", "_buffers"):
                        getattr(module, _view_attr, None)
                    return
                if external is None:
                    external = _constructor_external_objects(owner, args, kwargs)
                if self._conv1d:
                    # The native Conv1d owns a singleton-width Conv2d. Torch
                    # exposes only the logical (length,) dimension on its
                    # frontend module; e.g. downstream codecs unpack it.
                    for name in ("kernel_size", "stride", "padding", "dilation"):
                        value = getattr(module, name)
                        if not isinstance(value, str):
                            object.__setattr__(module, name, tuple(value[:1]))
                if padding_mode is not None:
                    # torch layers expose what they were built with.
                    object.__setattr__(module, "padding_mode", padding_mode)
                adopt_owned_children(owner, module, external, frozen)
                for _view_attr in ("_modules", "_parameters", "_buffers"):
                    getattr(module, _view_attr, None)
                if self._is_batch_norm:
                    if self._is_standard_batch_norm and not sync_supplied:
                        # Torch BatchNorm keeps rank-local statistics. Global
                        # statistics belong to the explicit SyncBatchNorm API.
                        object.__setattr__(module, "sync", False)
                    # Native Jittor keeps a non-persistent int32 vector for its
                    # checkpoint format. Torch owns a persistent scalar int64
                    # counter instead; change only this frontend instance.
                    counter = (owner.backend.array(0, dtype="int64").stop_grad()
                               if module.track_running_stats else None)
                    module.register_buffer("num_batches_tracked", counter)
                # Linear and Embedding already have typed Torch initializers.
                # Other native layers may construct parameters with an
                # explicit float32 spelling, ignoring Torch's default dtype
                # and even a public dtype= argument. Checkpoint loaders infer
                # their destination dtype from these freshly built tensors.
                if self._needs_dtype_cast:
                    target_dtype = (_default_tensor_dtype(owner.backend)
                                    if requested_dtype is None else dtype_name(requested_dtype))
                    _cast_owned_constructor_tensors(owner, module, external, target_dtype)
            finally:
                if previous is None:
                    vars(module).pop("_native_parameter_construction", None)
                else:
                    object.__setattr__(module, "_native_parameter_construction", previous)

    def _take_torch_only_kwargs(self, kwargs):
        """Remove torch-only keyword arguments the native ``__init__`` lacks.

        Torch's convolution layers take ``padding_mode``. The native
        Conv1d/Conv2d/Conv3d implement it and receive it unchanged; a native
        layer without the parameter -- the transposed convolutions, for which
        torch itself accepts only ``'zeros'`` -- has it removed and recorded
        on the module, and any other mode is refused rather than ignored.
        """
        if "padding_mode" not in kwargs or self._has_padding_mode:
            return None
        mode = kwargs.pop("padding_mode")
        if mode != "zeros":
            raise ValueError('Only "zeros" padding mode is supported for torch.nn.%s, got %r'
                             % (self.native.__name__, mode))
        return mode


def _cast_owned_constructor_tensors(owner, module, external, target_dtype):
    """Apply a Torch constructor's dtype without touching supplied objects."""
    seen, converted, pending = set(), {}, [module]
    floating = _FLOATING_DTYPES
    has_external = bool(external)
    native_module = owner.native_module
    while pending:
        current = pending.pop()
        cid = id(current)
        if cid in seen or (has_external and cid in external):
            continue
        seen.add(cid)
        for child in current._modules.values():
            if isinstance(child, native_module):
                pending.append(child)
        for name, value, role in tuple(current._var_roles()):
            if (role not in ("parameter", "buffer", "non_persistent_buffer")
                    or (has_external and id(value) in external)):
                continue
            source_dtype = dtype_name(value.dtype)
            if source_dtype not in floating or source_dtype == target_dtype:
                continue
            if id(value) not in converted:
                converted[id(value)] = value.cast(target_dtype)
            replacement = converted[id(value)]
            if role == "parameter":
                # Construction owns these parameters, but their aliases still
                # have to see the same Parameter object and requires_grad bit.
                value.assign(replacement.detach())
            else:
                for attribute in ("is_buffer", "persistent"):
                    if hasattr(value, attribute):
                        setattr(replacement, attribute, getattr(value, attribute))
                setattr(current, name, replacement)


class NNFrontendOwner:
    """Own types and memoized namespace copies for a single installation."""
    def __init__(self, backend, tensor_type):
        self.backend = backend
        self.tensor_type = tensor_type
        self.native_module = backend.nn.Module
        self.var_type = getattr(backend, "Var", ())
        self.sequential_type = getattr(backend.nn, "Sequential", ())
        self.module_or_var = (
            (self.native_module, self.var_type)
            if isinstance(self.var_type, type)
            else self.native_module
        )
        self.Parameter = make_parameter_type(backend, tensor_type)
        self.Module = type("Module", (self.native_module,), {
            "__module__": "torch.nn", "__slots__": (),
            "_frontend_tensor_type": tensor_type, "_nn_frontend_owner": self,
            "_torch_native_module": self.native_module,
            "__setattr__": module_setattr, "__call__": module_call,
            "__init__": module_init, "register_full_backward_hook": register_full_backward_hook,
        })
        self.adapters = {self.native_module: self.Module}
        self.modules = {}

    def external_objects(self, args, kwargs):
        pending = None
        for v in args:
            if _is_primitive(v):
                continue
            if pending is None:
                pending = [v]
            else:
                pending.append(v)
        if kwargs:
            for v in kwargs.values():
                if _is_primitive(v):
                    continue
                if pending is None:
                    pending = [v]
                else:
                    pending.append(v)
        if pending is None:
            return _EMPTY_EXTERNAL
        seen = set()
        seen_add = seen.add
        native_module = self.native_module
        tensor_type = self.tensor_type
        param_type = self.Parameter
        pop = pending.pop
        extend = pending.extend
        while pending:
            value = pop()
            if _is_primitive(value):
                continue
            tv = type(value)
            vid = id(value)
            if vid in seen:
                continue
            seen_add(vid)
            if tv is tensor_type or tv is param_type:
                continue
            if tv is dict:
                if value:
                    extend(value.values())
            elif tv is list or tv is tuple:
                if value:
                    extend(value)
            elif isinstance(value, native_module):
                attrs = getattr(value, "__dict__", None)
                if attrs:
                    extend(attrs.values())
            elif isinstance(value, dict):
                extend(value.values())
            elif isinstance(value, (tuple, list)):
                extend(value)
        return seen

    def adapt_class(self, native):
        known = self.adapters.get(native)
        if known is not None:
            return known
        namespace = {
            "__module__": "torch.nn", "__slots__": (),
            "__init__": LayerInitializer(self, native),
            "_torch_native_layer": native,
        }
        if (isinstance(native, type)
                and isinstance(getattr(self.backend.nn, "InstanceNorm", None), type)
                and issubclass(native, self.backend.nn.InstanceNorm)):
            namespace["execute"] = _instance_norm_execute
        recurrent = getattr(self.backend.nn, "RNNBase", None)
        if isinstance(recurrent, type) and issubclass(native, recurrent):
            namespace["all_weights"] = property(_recurrent_all_weights)
        if native is getattr(self.backend.nn, "LSTM", None):
            namespace["execute"] = _lstm_execute
        if native is getattr(self.backend.nn, "MultiheadAttention", None):
            namespace["_reset_parameters"] = _reset_multihead_parameters
        # `super(nn.Linear, self).__init__()` must reach `nn.Module.__init__`,
        # as it does in torch, where Linear's next base is Module. PEFT's VERA
        # and BoFT adapters write exactly that. The super lookup reads only
        # each class's own dict, so this bridge -- transparent everywhere else
        # -- puts the Module initializer next in line while keeping the native
        # layer ahead of the frontend Module for every real method.
        bridge = type(native.__name__, (native,), {
            "__module__": "torch.nn", "__slots__": (),
            "__init__": module_init,
        })
        adapted = type(native.__name__, (bridge, self.Module), namespace)
        self.adapters[native] = adapted
        return adapted

    def copy_module(self, source, name):
        known = self.modules.get(id(source))
        if known is not None:
            return known
        result = types.ModuleType(name)
        result.__package__ = name
        if hasattr(source, "__path__"):
            result.__path__ = []
        self.modules[id(source)] = result
        for key, value in vars(source).items():
            if key.startswith("__") and key not in ("__all__", "__doc__"):
                continue
            if value is self.backend.nn.Parameter:
                value = self.Parameter
            elif isinstance(value, type) and issubclass(value, self.native_module):
                value = self.adapt_class(value)
            elif isinstance(value, types.ModuleType) and (
                    value.__name__.startswith("jittor.nn") or value is self.backend.init):
                value = self.copy_module(value, name + "." + key)
            elif isinstance(value, (dict, list, set)):
                value = value.copy()
            setattr(result, key, value)
        return result


def prepare_nn_namespace(context):
    target, backend = context.target_namespace, context.native_backend
    existing = context.state.get("nn_frontend")
    if (existing is not None and context.state.get("nn_frontend_tensor")
            is context.state["Var"]):
        target.nn = existing
        target.Module = context.state["Module"]
        return existing
    tensor_type = context.state["Var"]
    owner = NNFrontendOwner(backend, tensor_type)
    Module, Parameter = owner.Module, owner.Parameter
    namespace = owner.copy_module(backend.nn, "torch.nn")
    namespace.Module = Module
    ParameterList, ParameterDict = make_parameter_containers(Module, Parameter, backend.Var)
    namespace.ParameterList = ParameterList
    namespace.ParameterDict = ParameterDict
    namespace.modules.ParameterList = ParameterList
    namespace.modules.ParameterDict = ParameterDict
    namespace.modules.parameter.ParameterList = ParameterList
    namespace.modules.parameter.ParameterDict = ParameterDict
    # Parameter's public module may not exist in the native tree yet.
    parameter_module = types.ModuleType("torch.nn.parameter")
    setattr(parameter_module, "Parameter", Parameter)
    setattr(parameter_module, "_ParameterMeta", type(Parameter))
    setattr(parameter_module, "ParameterList", ParameterList)
    setattr(parameter_module, "ParameterDict", ParameterDict)
    source_parameter_module = getattr(backend.nn, "parameter", None)
    if source_parameter_module is not None:
        for name in ("UninitializedTensorMixin", "UninitializedParameter", "UninitializedBuffer", "is_lazy"):
            if name in vars(source_parameter_module):
                setattr(parameter_module, name, vars(source_parameter_module)[name])
    namespace.parameter = parameter_module
    context.state["Module"] = Module
    context.state["Parameter"] = Parameter
    context.state["nn_frontend"] = namespace
    context.state["nn_frontend_tensor"] = tensor_type
    context.state["nn_layer_adapters"] = owner.adapters
    context.state["nn_class_adapter"] = owner.adapt_class
    context.state["nn_frontend_owner"] = owner
    target.Module = Module
    target.nn = namespace
    return namespace
