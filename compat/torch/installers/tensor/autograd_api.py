"""Stable Tensor gradient APIs using the shared native Var/Op graph."""
from importlib import import_module
from weakref import ReferenceType as _WEAKREF_TYPE
from ...context import get_install_context
from ..._dispatch_mode import (
    _active_threads,
    _disable_current_modes,
    any_torch_dispatch_mode_on_stack,
)
from ...tensor_object_state import (
    _GRAD_PUBLICATION_PROTOCOL,
    TensorObjectState as _TensorObjectState,
)
from .distributed import _HCCL_OVERLAP_BUCKETS, _ddp_backward_bucket_scope
from ..autograd_func_batch44 import validate_grad_assignment
from jittor._runtime import step_capture as _step_capture
from jittor._runtime.graph_replay import _capture_state as _GRAPH_REPLAY_STATE
_owner = import_module(__package__)
_NativeVar = _owner.jt.Var
_FRESH_GRAD_PROTOCOL = _GRAD_PUBLICATION_PROTOCOL + (
    _NativeVar.__dict__.get("__dict__"), _NativeVar.stop_grad,
)

def _register_leaf(v):
    _owner._torch_register_leaf(v)


def _initial_leaf_gradient(parameter, gradient):
    """Apply AccumulateGrad's dense layout contract without changing AD edges."""
    sizes, strides = tuple(parameter.shape), parameter.stride()
    grad_shape = tuple(gradient.shape)
    # The overwhelmingly common leaf contract is a dense contiguous parameter
    # receiving an identically shaped dense gradient. Avoid the stride sorting,
    # layout checks, and temporary allocation probes in that case.
    if sizes == grad_shape and parameter._storage_is_contiguous() and gradient._storage_is_contiguous():
        return gradient
    if sizes != grad_shape:
        # An integration may temporarily release a parameter's visible data
        # after forward. It must opt in only for its own managed leaves; an
        # ordinary .data shape change still follows Torch's error path.
        from ...gradient_task import _resolve_leaf_gradient_layout
        resolved = _resolve_leaf_gradient_layout(parameter, gradient)
        if resolved is not None:
            if not isinstance(resolved, _NativeVar):
                raise TypeError("leaf gradient layout resolver must return a Tensor or None")
            if (tuple(resolved.shape) != tuple(gradient.shape) or resolved.dtype != gradient.dtype
                    or resolved.device != gradient.device):
                raise RuntimeError("leaf gradient layout resolver changed gradient shape, dtype or device")
            return resolved
        if (sizes == (0,) and parameter.__dict__.get("_torch_post_accumulate_hooks")
                and parameter.is_backward_leaf and gradient.numel()):
            # A hook may consume the full gradient after the module has
            # released its storage. The empty placeholder has no layout.
            return gradient.contiguous()
    extent = 1
    dense = True
    for axis in sorted(range(len(sizes)), key=lambda i: strides[i]):
        if sizes[axis] > 1:
            dense = dense and strides[axis] == extent
            extent *= sizes[axis]
    if not dense:
        return gradient.contiguous()
    grad_sizes, grad_strides = tuple(gradient.shape), gradient.stride()
    # .data may have reduced the visible rank after this gradient's contract
    # was recorded. Check only existing stride axes, never index beyond the
    # current layout; the native graph separately validates recorded shape.
    obeys = all(
        (size == 1 and grad_strides[i] != 0)
        or (size != 1 and (i >= len(strides) or grad_strides[i] == strides[i]))
        for i, size in enumerate(grad_sizes)
    )
    if obeys:
        return gradient
    if getattr(parameter, "_is_meta", False) or getattr(gradient, "_is_meta", False):
        return _owner.jt.core.meta_to(gradient, _owner._jittor_dtype_name(gradient.dtype), list(strides))
    # Existing as_strided implements dense permutations as real native views.
    # Avoid empty_strided's documented contiguous-only allocation restriction.
    target = get_install_context(_owner.jt).target_namespace
    result = target.empty(sizes, dtype=gradient.dtype, device=parameter.device)
    with _owner.jt.flag_scope(transpose_storage_view=1):
        if not parameter.is_contiguous():
            result = result.reshape(-1).as_strided(sizes, strides)
        result.copy_(gradient)
    return result


def _rg_get(self):
    # The frontend type owns the descriptor; read native state on every call.
    # No tensor flag is cached, including for inherited Parameter subclasses.
    cls = type(self)
    return bool(cls._frontend_native_requires_grad.__get__(self, cls))


def _rg_set(self, v):
    # The native descriptor owns the reversible-vs-permanent distinction:
    # requires_grad_(False) preserves old edges, while stop_grad() does not.
    _context = get_install_context(_owner.jt)
    _native = _context.state["tensor_native_api"]
    _native_requires_grad = _native['_native_requires_grad']
    if not isinstance(v, bool):
        raise RuntimeError("requires_grad must be a bool")
    if v:
        if self._is_inference() and not _owner.jt.core._is_inference_mode_enabled():
            raise RuntimeError(
                "Setting requires_grad=True on inference tensor outside InferenceMode is not allowed."
            )
        dt = _DTYPE_NAME(self.dtype)
        if not (dt.startswith("float") or dt == "bfloat16" or dt.startswith("complex")):
            raise RuntimeError(
                "only Tensors of floating point and complex dtype can require gradients"
            )
    fsdp_entry = getattr(self, "_jittor_fsdp2_entry", None)
    fsdp_state = getattr(self, "_jittor_fsdp2_state", None)
    if fsdp_entry is not None and fsdp_state is not None:
        fsdp_entry.requires_grad = v
        for peer in (getattr(fsdp_entry, "shard", None),
                     getattr(fsdp_entry, "full_param", None)):
            if not isinstance(peer, _NativeVar) or peer is self:
                continue
            # A shard view is not a backward leaf, and the leaf rule the
            # public setter enforces does not apply to a tensor that only
            # mirrors its owner's policy.
            if peer.is_backward_leaf:
                _native_requires_grad.__set__(peer, v)
            else:
                peer._set_requires_grad_mirrored(v)
            # The gathered leaf and packed buffer already cover this view.
            if v and not (peer is fsdp_entry.shard and getattr(fsdp_state, "true_fsdp_flat", False)):
                _register_leaf(peer)
        if getattr(fsdp_state, "true_fsdp_flat", False):
            flat = getattr(fsdp_state, "true_fsdp_flat_shard", None)
            any_trainable = any(getattr(entry, "requires_grad", True)
                                for entry in fsdp_state.true_fsdp_params)
            if isinstance(flat, _NativeVar):
                _native_requires_grad.__set__(flat, any_trainable)
                if any_trainable:
                    _register_leaf(flat)
    _native_requires_grad.__set__(self, v)
    if v:
        _register_leaf(self)


def requires_grad_(self, requires_grad=True):
    if not isinstance(requires_grad, bool):
        raise TypeError(
            "requires_grad_(): argument 'requires_grad' (position 1) must be bool, "
            f"not {type(requires_grad).__name__}"
        )
    self.requires_grad = requires_grad
    if requires_grad:
        _register_leaf(self)
    return self


def _register_post_accumulate_grad_hook(self, hook):
    if not self.requires_grad:
        raise RuntimeError("cannot register a hook on a tensor that does not require gradient")
    if not self.is_backward_leaf:
        raise RuntimeError("post accumulate grad hooks cannot be registered on non-leaf tensors")
    if not callable(hook):
        raise TypeError("post accumulate grad hook must be callable")
    from jittor._core.hooks import _RemovableHandle
    hooks = self.__dict__.setdefault("_torch_post_accumulate_hooks", {})
    key = self.__dict__.get("_torch_post_accumulate_next_id", 0)
    self.__dict__["_torch_post_accumulate_next_id"] = key + 1
    hooks[key] = hook
    _register_leaf(self)
    return _RemovableHandle(lambda: hooks.pop(key, None), key)


def _run_post_accumulate_hooks(leaves, grad_by_id, create_graph=False):
    # Differentiate once with the native engine, then notify observers of the
    # accumulated storage. Optimizer slots are already published, so a hook's
    # p.grad mutation/clearing writes through the existing gradient owner.
    if not any(parameter.__dict__.get("_torch_post_accumulate_hooks") for parameter in leaves):
        return
    from ...gradient_task import _participation_scope
    grad_scope = _owner.jt.enable_grad() if create_graph else _owner.jt.no_grad()
    with grad_scope, _participation_scope(leaves, grad_by_id):
        for parameter in leaves:
            if id(parameter) not in grad_by_id:
                continue
            hooks = parameter.__dict__.get("_torch_post_accumulate_hooks")
            if not hooks:
                continue
            for key, hook in tuple(hooks.items()):
                if key in hooks and hook(parameter) is not None:
                    raise RuntimeError("Tensor post accumulate grad hook must return None")


_CACHED_ADAM_METADATA_PROTOCOL = None
_CACHED_AUTOGRAD_MOD = None
_TRACKED_PARAM_LIST_CLS = None
_CUDA_FAST_INPLACE_ADD = getattr(_owner.jt.core, "_cuda_fast_inplace_add", None)
from jittor._core.dtypes import dtype_name as _DTYPE_NAME
from jittor.autograd.checkpoint import _replay_accumulator as _REPLAY_ACCUMULATOR


def _get_adam_metadata_protocol():
    global _CACHED_ADAM_METADATA_PROTOCOL
    if _CACHED_ADAM_METADATA_PROTOCOL is None:
        from ...optimizer_adam import _ADAM_METADATA_PROTOCOL
        _CACHED_ADAM_METADATA_PROTOCOL = _ADAM_METADATA_PROTOCOL
    return _CACHED_ADAM_METADATA_PROTOCOL


def _get_autograd_mod():
    global _CACHED_AUTOGRAD_MOD
    if _CACHED_AUTOGRAD_MOD is None:
        from ... import autograd as _mod
        _CACHED_AUTOGRAD_MOD = _mod
    return _CACHED_AUTOGRAD_MOD


def _fill_opt_grads(opt, grad_by_id, filled_param_ids=None, create_graph=False):
    # Replicate the grad-storage half of jittor's Optimizer.backward() but
    # from an already-computed {id(param): grad} map (so a SINGLE jt.grad
    # pass feeds every optimizer + every leaf — no N-times-repeated backward).
    # Tolerates a param whose shape changed (3DGS densify replaces params) by
    # replacing — not .update()-ing — the stored grad Var.
    if filled_param_ids is None:
        filled_param_ids = set()
    # The common zero_grad()/backward() cycle publishes into empty slots.
    # A native batch validates current accessors and every slot first. Shared
    # parameters, accumulation, create_graph and custom Python protocols keep
    # the loop below.
    param_groups = opt.param_groups
    has_sparse_grad = any(getattr(gv, "is_sparse", False) for gv in grad_by_id.values())
    if not create_graph and not has_sparse_grad:
        frontend = get_install_context(_owner.jt).target_namespace
        published = _owner.jt.core._try_publish_fresh_gradients(
            param_groups, grad_by_id, filled_param_ids,
            (_NativeVar, frontend.Tensor, frontend.nn.Parameter),
            _get_adam_metadata_protocol(), _FRESH_GRAD_PROTOCOL,
        )
        if published:
            _finish_opt_gradient_publication(opt)
            return
    can_fast_add = (
        not create_graph
        and _CUDA_FAST_INPLACE_ADD is not None
        and not _owner.jt.flags.keep_graph
        and not _owner.jt.core.graph_capture_active()
        and not _step_capture.active()
        and not _step_capture.tracing()
        and not getattr(_GRAPH_REPLAY_STATE, "stack", ())
    )
    fast_add = _CUDA_FAST_INPLACE_ADD
    grad_get = grad_by_id.get
    filled_add = filled_param_ids.add
    # Canonical unmodified Tensor._torch_grad / TensorObjectState.grad check:
    # avoids redundant descriptor writes when fast_add accumulates in place
    # into an existing grad already published in both grads_list[i] and state.
    default_grad_slot = _FRESH_GRAD_PROTOCOL[2]
    default_state_cls = _FRESH_GRAD_PROTOCOL[0]
    default_tensor_prop = _FRESH_GRAD_PROTOCOL[3]
    for pg in param_groups:
        grads_list = pg.get("grads")
        if grads_list is None:
            grads_list = pg["grads"] = [None] * len(pg["params"])
        g_len = len(grads_list)
        for i, p in enumerate(pg["params"]):
            pid = id(p)
            g = grad_get(pid)
            if g is None:
                continue
            if not isinstance(p, _NativeVar) or not p.requires_grad:
                continue
            if pid in filled_param_ids:
                while g_len <= i:
                    grads_list.append(None)
                    g_len += 1
                grads_list[i] = getattr(p, "_torch_grad", None)
                continue
            existing = grads_list[i] if i < g_len else None
            if (can_fast_add and type(existing) is not type(None)
                    and isinstance(existing, _NativeVar)
                    and existing.shape == g.shape
                    and fast_add(existing, g, 1.0)):
                st = p.__dict__.get("_torch_object_state")
                if (type(st) is default_state_cls
                        and getattr(type(p), "_torch_grad", None) is default_tensor_prop
                        and getattr(default_state_cls, "grad", None) is default_grad_slot
                        and default_grad_slot.__get__(st) is existing):
                    filled_add(pid)
                    continue
                stored = existing
            else:
                if getattr(g, "is_sparse", False):
                    if existing is None:
                        existing = getattr(p, "_torch_grad", None)
                    if existing is None:
                        stored = g
                    elif getattr(existing, "is_sparse", False):
                        existing += g
                        stored = existing
                    else:
                        raise RuntimeError("Trying to accumulate a sparse gradient into a dense gradient")
                else:
                    if not create_graph and not g.is_stop_grad():
                        g = g.stop_grad()
                    if not isinstance(existing, _NativeVar):
                        existing = getattr(p, "_torch_grad", None)
                    if getattr(existing, "is_sparse", False):
                        raise RuntimeError("Trying to accumulate a dense gradient into a sparse gradient")
                if not getattr(g, "is_sparse", False) and isinstance(existing, _NativeVar) and existing.shape == g.shape:
                    if create_graph:
                        stored = existing + g
                    else:
                        # zero_grad(set_to_none=False) already zeroes existing in
                        # place; accumulating here preserves any manual .grad edits
                        # performed after zero_grad(set_to_none=False).
                        if can_fast_add and fast_add(existing, g, 1.0):
                            stored = existing
                        else:
                            g = existing + g
                            existing.update(g)
                            stored = existing
                elif not getattr(g, "is_sparse", False):
                    stored = g
            if i >= g_len:
                while g_len <= i:
                    grads_list.append(None)
                    g_len += 1
                grads_list[i] = stored
                object.__setattr__(p, "_torch_grad", stored)
            else:
                if grads_list[i] is not stored:
                    grads_list[i] = stored
                if getattr(p, "_torch_grad", None) is not stored:
                    object.__setattr__(p, "_torch_grad", stored)
            filled_add(pid)
    _finish_opt_gradient_publication(opt)


def _finish_opt_gradient_publication(opt):
    object.__setattr__(opt, "_Optimizer__zero_grad", False)
    # Invalidate the cached map so find_grad() rebuilds lazily on demand
    # instead of scanning every parameter on every backward step.
    try:
        object.__setattr__(opt, "_grad_map", {})
    except _owner.EXPECTED as exc:
        _owner.swallowed("torch/installers/tensor.py _fill_opt_grads: opt._grad_map = {}", exc,
                  "the optimizer keeps the grad map from before this backward, so "
                  "step() may apply stale or missing gradients")


def _optimizer_maybe_has_fsdp_params(opt):
    for _pg in getattr(opt, "param_groups", []):
        for _p in _pg.get("params", []):
            if getattr(_p, "_jittor_fsdp2_state", None) is not None:
                return True
    return False


def _accumulate_replayed_leaves(values, leaves, gradients):
    """Finish a reentrant backward phase before replaying the next block."""
    parameters = []
    published = {}
    with _owner.jt.no_grad():
        for i, (parameter, leaf, grad) in enumerate(zip(values, leaves, gradients)):
            # Only original hook-managed leaves can be accumulated here.
            # Detached inputs and functional parameters use the outer tape.
            if (grad is None or leaf is not parameter
                    or not parameter.__dict__.get("_torch_post_accumulate_hooks")):
                continue
            if grad.dtype != parameter.dtype:
                grad = grad.cast(parameter.dtype)
            previous = parameter.grad
            if previous is None:
                parameter.grad = _initial_leaf_gradient(parameter, grad)
            else:
                previous.add_(grad)
            gradients[i] = None
            parameters.append(parameter)
            published[id(parameter)] = grad
    if parameters:
        _run_post_accumulate_hooks(parameters, published)


_accumulate_replayed_leaves._jittor_hook_only = True


def _backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
    if _active_threads and any_torch_dispatch_mode_on_stack():
        if not self.requires_grad or not self._has_gradient_edge():
            raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
        self_complex = _DTYPE_NAME(self.dtype).startswith("complex")
        if gradient is None:
            if self.numel() != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            if self_complex:
                raise RuntimeError("grad can be implicitly created only for real scalar outputs")
        else:
            if not isinstance(gradient, _NativeVar):
                raise TypeError(
                    "gradients can be either Tensors or None, but got %s"
                    % type(gradient).__name__)
            grad_complex = _DTYPE_NAME(gradient.dtype).startswith("complex")
            if self_complex and not grad_complex:
                raise RuntimeError(
                    "Expected complex gradient for complex output, got %s" % gradient.dtype)
            if not self_complex and grad_complex:
                raise RuntimeError(
                    "Expected real gradient for real output, got %s" % gradient.dtype)
            if tuple(gradient.shape) != tuple(self.shape):
                raise RuntimeError(
                    "Mismatch in shape: grad_output[0] has a shape of %s and "
                    "output[0] has a shape of %s." % (tuple(gradient.shape), tuple(self.shape)))
        target_var_ids = None
        if inputs is not None:
            from ..._autograd_validation import validate_backward_inputs
            req_inputs = validate_backward_inputs(inputs)
            target_var_ids = {int(t.id) for t in req_inputs}
        from ..._dispatch_backward import emit_backward_dispatch_events, graph_is_released
        graph_info = _owner.jt.core._grad_fn_info(self)
        if not graph_is_released(graph_info):
            emit_backward_dispatch_events(self, gradient, graph_info, target_var_ids=target_var_ids)
        with _disable_current_modes():
            return _backward(self, gradient=gradient, retain_graph=retain_graph,
                             create_graph=create_graph, inputs=inputs)
    accumulator = _accumulate_replayed_leaves if inputs is None and not create_graph else None
    token = _REPLAY_ACCUMULATOR.set(accumulator)
    try:
        with _get_autograd_mod()._backward_callbacks():
            return _backward_impl(self, gradient, retain_graph, create_graph, inputs=inputs)
    finally:
        _REPLAY_ACCUMULATOR.reset(token)


def _backward_impl(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
    orig_self = self
    if not self.requires_grad or not self._has_gradient_edge():
        raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
    _dtype_name = _DTYPE_NAME
    self_complex = _dtype_name(self.dtype).startswith("complex")
    retain_graph = bool(create_graph) if retain_graph is None else bool(retain_graph)
    sync_roots = None
    if gradient is None:
        if self.numel() != 1:
            raise RuntimeError("grad can be implicitly created only for scalar outputs")
        if self_complex:
            raise RuntimeError("grad can be implicitly created only for real scalar outputs")
    else:
        if not isinstance(gradient, _NativeVar):
            raise TypeError(
                "gradients can be either Tensors or None, but got %s"
                % type(gradient).__name__)
        grad_complex = _dtype_name(gradient.dtype).startswith("complex")
        if self_complex and not grad_complex:
            raise RuntimeError(
                "Expected complex gradient for complex output, got %s" % gradient.dtype)
        if not self_complex and grad_complex:
            raise RuntimeError(
                "Expected real gradient for real output, got %s" % gradient.dtype)
        if tuple(gradient.shape) != tuple(self.shape):
            raise RuntimeError(
                "Mismatch in shape: grad_output[0] has a shape of %s and "
                "output[0] has a shape of %s." % (tuple(gradient.shape), tuple(self.shape)))
        with _owner.jt.enable_grad():
            grad_cast = gradient.cast(self.dtype)
            if create_graph and getattr(grad_cast, "requires_grad", False):
                self = _get_autograd_mod()._VJPSeed()(self, grad_cast)
            else:
                grad_det = grad_cast.detach()
                grad_det.stop_grad()
                if self_complex:
                    self = (self * grad_det.conj()).real.sum()
                else:
                    if not create_graph:
                        # Hooks can mutate storage backing a lazy seed. Settle both
                        # operands without executing the synthetic product and sum.
                        sync_roots = [self, grad_det]
                    self = (self * grad_det).sum()
    # Materialize the loss's FORWARD graph before computing gradients. A custom
    # CUDA-ext Function (3DGS rasterizer / fused-ssim) writes its outputs
    # out-of-band; if the forward is left lazy, jt.grad recomputes that
    # subgraph during the backward pass and the ext's lazy "empty/full"
    # factory op re-runs WITHOUT the kernel's writes -> garbage/NaN loss
    # (proven: a plain float(loss) before backward makes train.py finite).
    # Forcing the forward to settle once here decouples it from the grad pass.
    #
    # Not while a step is being captured: a capture builds the step whole and
    # runs it once, and a forward settled in the middle of it had its buffers
    # freed after their last use and was computed again by that run -- a
    # Qwen3 training step's forward ran twice to capture it. Nor can a
    # capture replay an extension that writes out of band anyway.
    _defer_fwd_sync = (
        sync_roots is None
        and not create_graph and not retain_graph
        and _owner.jt.flags.use_cuda
        and not _step_capture.active() and not _step_capture.tracing()
        and not getattr(self, "_is_meta", False)
        and not getattr(_GRAPH_REPLAY_STATE, "stack", ())
    )
    if not _defer_fwd_sync and not _step_capture.active() and not getattr(self, "_is_meta", False):
        if sync_roots is None:
            _NativeVar.sync(self, weak_sync=False)
        else:
            _owner.jt.sync(sync_roots, weak_sync=False)
    # Collect EVERY live optimizer (torch allows several at once — 3DGS uses a
    # Gaussian Adam + an exposure Adam; routing to just _current_optimizer
    # left the other's params with .grad=None -> KeyError 'grads' in step()).
    tensor_state = _cached_tensor_state()
    reg = tensor_state.active_optimizers
    opts = []
    if reg:
        alive = []
        for r in reg:
            o = r() if callable(r) else r
            if o is not None:
                alive.append(r)
                opts.append(o)
        reg[:] = alive
    # The union of grad targets: every optimizer's trainable params, plus
    # retain_grad'd non-leaves (3DGS's screenspace `means2D`, read by
    # densification as .grad). Without optimizers, fall back to the global
    # leaf registry so standalone Tensor.backward() still works.
    #
    # When optimizers are live, their current param_groups are authoritative:
    # torch code such as 3DGS replaces parameters during densification, and
    # stale strong refs in the registry would otherwise keep old params and
    # their Jittor graphs alive until OOM.
    # Ask the seam rather than importing fsdp2: this file is *below* fsdp2
    # in the dependency order. A process without the provider has no
    # FSDP-managed parameters to check.
    _fsdp2_backward = _owner._fsdp_hooks.provider()
    fsdp_opts = [o for o in opts if _optimizer_maybe_has_fsdp_params(o)] \
        if _fsdp2_backward is not None else []
    fsdp_leaves = (_fsdp2_backward.collect_fsdp_full_params_for_backward(fsdp_opts)
                   if _fsdp2_backward is not None else ())
    if not fsdp_opts and not fsdp_leaves:
        _fsdp2_backward = None
    fsdp_opt_ids = {id(o) for o in fsdp_opts} if _fsdp2_backward is not None else set()
    leaf_map = {}
    opt_ids = set()
    filled_param_ids = set()
    for o in opts:
        od = getattr(o, "__dict__", None)
        pgs = od.get("param_groups") if od is not None else None
        if pgs is None:
            pgs = getattr(o, "param_groups", ())
        for pg in pgs:
            for p in pg.get("params", ()):
                if not isinstance(p, _NativeVar):
                    continue
                if not p.requires_grad:
                    continue
                pid = id(p)
                if _fsdp2_backward is not None and _fsdp2_backward.is_fsdp_managed_param(p):
                    opt_ids.add(pid)
                    continue
                if pid not in leaf_map:
                    leaf_map[pid] = p
                opt_ids.add(pid)
    if fsdp_leaves:
        for p in fsdp_leaves:
            if isinstance(p, _NativeVar) and p.requires_grad:
                pid = id(p)
                if pid not in leaf_map:
                    leaf_map[pid] = p
                opt_ids.add(pid)
    retained = tensor_state.retained
    retained_ids = set()
    if retained:
        for v in list(retained.values()):
            if isinstance(v, _NativeVar) and v.requires_grad:
                vid = id(v)
                if vid not in leaf_map:
                    leaf_map[vid] = v
                retained_ids.add(vid)
    leaf_reg = tensor_state.leaf_params
    has_legacy = False
    if leaf_reg:
        for raw in dict.values(leaf_reg):
            if type(raw) is not _WEAKREF_TYPE:
                has_legacy = True
                break
    if has_legacy:
        if opts:
            # Optimizer parameter groups supersede stale Parameter objects after
            # parameter replacement, but unrelated input leaves must still receive
            # gradients just as they do in Torch.
            _owner._torch_prune_leaf_registry(
                opt_ids | retained_ids if retained_ids else opt_ids,
                keep_non_parameters=True,
            )
        else:
            _owner._torch_prune_leaf_registry()
    if inputs is not None:
        from ..._autograd_validation import validate_backward_inputs
        req_inputs = validate_backward_inputs(inputs)
        leaf_map = {}
        for target in req_inputs:
            leaf_map.setdefault(id(target), target)
        opt_ids &= set(leaf_map)
        retained_ids &= set(leaf_map)
    elif leaf_reg:
        if not has_legacy:
            for vid, raw in list(dict.items(leaf_reg)):
                if vid in leaf_map:
                    continue
                v = raw()
                if v is not None and isinstance(v, _NativeVar) and v.requires_grad and v.is_backward_leaf:
                    leaf_map[vid] = v
        else:
            for vid, v in leaf_reg.items(exclude=leaf_map):
                if isinstance(v, _NativeVar) and v.requires_grad and v.is_backward_leaf:
                    leaf_map[vid] = v
    if not leaf_map:
        if _defer_fwd_sync and not self.is_finished:
            _NativeVar.sync(self, weak_sync=False)
        return None
    leaves = list(leaf_map.values())
    # torch leaves a disconnected target at grad=None. Keep jt.grad's
    # historical zero-materialization untouched and use the compatibility
    # core entry point that preserves missing gradients explicitly.
    _use_ddp_scope = (not create_graph and _owner._collectives._world_size() > 1)
    _ag_mod = _get_autograd_mod()
    _cg = bool(create_graph)
    _capturing_step = _step_capture.active() or _step_capture.tracing()

    def _run_backward_body():
        # Nested backward must not inherit an outer autograd.grad hook registry.
        _anom = _ag_mod._anomaly_mode
        try:
            if _anom._ACTIVE_CHECK_THREADS and _anom.is_anomaly_check_active():
                with _anom.anomaly_backward_scope((orig_self,)) as detected_anomalies:
                    with _owner.jt.enable_grad(), _ag_mod._create_graph_scope(_cg, unrestricted=inputs is None):
                        if _capturing_step:
                            grads = _owner.jt.core.grad_optional(self, leaves, retain_graph)
                            prepared = False
                        else:
                            grads, prepared = _owner.jt.core._grad_optional_prepare(
                                self, leaves, retain_graph, create_graph)
                if detected_anomalies:
                    _anom.raise_if_anomaly_detected(detected_anomalies)
            else:
                with _owner.jt.enable_grad(), _ag_mod._create_graph_scope(_cg, unrestricted=inputs is None):
                    if _capturing_step:
                        grads = _owner.jt.core.grad_optional(self, leaves, retain_graph)
                        prepared = False
                    else:
                        grads, prepared = _owner.jt.core._grad_optional_prepare(
                            self, leaves, retain_graph, create_graph)
        except _owner.jt.JittorError as exc:
            msg = str(exc)
            if "modified by an inplace operation" in msg:
                from ..._autograd_graph import format_inplace_version_error
                raise RuntimeError(format_inplace_version_error(msg)) from None
            raise
        # Flush all newly computed CUDA leaf gradients in one fused async batch
        # before per-parameter accumulation or post-accumulate hooks consume
        # them one by one (which would otherwise split backward into N tiny batches).
        _has_ddp_leaves = any(
            p.__dict__.get("_jittor_ddp_state") is not None for p in leaves
        )
        if (not create_graph and not retain_graph and _owner.jt.flags.use_cuda
                and not _HCCL_OVERLAP_BUCKETS.get()
                and not (_use_ddp_scope and _has_ddp_leaves)
                and not _capturing_step
                and not getattr(_GRAPH_REPLAY_STATE, "stack", ())):
            pending_grads = [
                g for g in grads
                if g is not None and not g.is_finished and not getattr(g, "_is_meta", False)
            ]
            if _defer_fwd_sync and not self.is_finished:
                pending_grads.append(self)
            if len(pending_grads) >= 2 or (_defer_fwd_sync and pending_grads):
                _owner.jt.sync(pending_grads, False, False)
        has_pending_sparse = any(
            p.__dict__.get("_torch_pending_sparse_grads") for p in leaves
        )
        if prepared and not has_pending_sparse and _fsdp2_backward is None and len(opt_ids) == len(leaves):
            grad_by_id = {id(p): gr for p, gr in zip(leaves, grads) if gr is not None}
        else:
            grad_by_id = {}
            for p, gr in zip(leaves, grads):
                pending_sp = p.__dict__.pop("_torch_pending_sparse_grads", None) if has_pending_sparse else None
                if gr is None:
                    if (id(p) not in opt_ids and id(p) not in retained_ids
                            and not tensor_state.leaf_params.is_weak(id(p))):
                        tensor_state.leaf_params.pop(id(p), None)
                    continue
                if pending_sp:
                    if len(pending_sp) == 1:
                        gr = pending_sp[0]
                    else:
                        acc_sp = pending_sp[0].clone()
                        for extra_sp in pending_sp[1:]:
                            acc_sp += extra_sp
                        gr = acc_sp
                elif not prepared:
                    if gr.dtype != p.dtype:
                        if (_DTYPE_NAME(gr.dtype).startswith("complex")
                                and not _DTYPE_NAME(p.dtype).startswith("complex")):
                            raise RuntimeError(
                                "Expected isFloatingType(grad.scalar_type()) || "
                                "(input_is_complex == grad_is_complex) to be true, but got false.  "
                                "(Could this error message be improved?  "
                                "If so, please report an enhancement request to PyTorch.)"
                            )
                        gr = gr.cast(p.dtype)
                    if not create_graph:
                        gr = gr.detach()
                grad_by_id[id(p)] = gr
                if id(p) not in opt_ids:
                    prev = getattr(p, "_torch_grad", None)
                    if getattr(gr, "is_sparse", False):
                        if prev is None:
                            object.__setattr__(p, "_torch_grad", gr)
                        elif getattr(prev, "is_sparse", False):
                            prev += gr
                            object.__setattr__(p, "_torch_grad", prev)
                        else:
                            raise RuntimeError("Trying to accumulate a sparse gradient into a dense gradient")
                    elif prev is None:
                        object.__setattr__(p, "_torch_grad", _initial_leaf_gradient(p, gr))
                    elif getattr(prev, "is_sparse", False):
                        raise RuntimeError("Trying to accumulate a dense gradient into a sparse gradient")
                    else:
                        if create_graph:
                            object.__setattr__(p, "_torch_grad", prev + gr)
                        else:
                            with _owner.jt.no_grad():
                                prev.add_(gr)
        # fill each optimizer's pg["grads"] so its step(loss=None) consumes them
        if _fsdp2_backward is not None:
            _fsdp2_backward.fill_fsdp_optimizer_grads_from_grad_map(fsdp_opts, grad_by_id)
        multi_opt = len(opts) > 1
        for o in opts:
            if _fsdp2_backward is not None and id(o) in fsdp_opt_ids \
                    and not _fsdp2_backward.optimizer_has_non_fsdp_params(o):
                continue
            if (inputs is not None or multi_opt) and not any(
                id(p) in grad_by_id
                for pg in getattr(o, "param_groups", ())
                for p in pg.get("params", ())
            ):
                continue
            _fill_opt_grads(o, grad_by_id, filled_param_ids, create_graph=_cg)
        # DDP's synchronisation point, deliberately here rather than next to
        # grad_optional above: it has to average the *accumulated* gradient.
        # `no_sync()` exists so several micro-batches accumulate locally and
        # only the closing backward pays for one collective -- averaging each
        # backward's own contribution instead would leave everything gathered
        # under no_sync() unsynchronised for good. By this line `p._torch_grad`
        # is the accumulated Var and, for optimizer parameters, is the very Var
        # in `pg["grads"]`, so one in-place assign updates `p.grad` and what
        # step() consumes together. Still before backward() returns, which is
        # what torch's autograd hooks guarantee: clipping and norm logging in
        # between must see the synchronised gradient.
        _run_post_accumulate_hooks(leaves, grad_by_id, create_graph=_cg)
        if _has_ddp_leaves:
            _active_ddp_states = {
                id(p.__dict__["_jittor_ddp_state"])
                for p in leaves
                if id(p) in grad_by_id and p.__dict__.get("_jittor_ddp_state") is not None
            }
            _ddp_leaves = []
            for p in leaves:
                _st = p.__dict__.get("_jittor_ddp_state")
                if _st is not None and (
                    id(_st) in _active_ddp_states
                    or getattr(_st, "find_unused_parameters", False)
                ):
                    _ddp_leaves.append(p)
            if _ddp_leaves:
                _owner._ddp_all_reduce_grads(_ddp_leaves)
        return grad_by_id
    if _use_ddp_scope:
        with _ddp_backward_bucket_scope(leaves, create_graph):
            grad_by_id = _run_backward_body()
    else:
        grad_by_id = _run_backward_body()
    if _step_capture._ACTIVE is not None:
        _step_capture.publish_gradients(
            parameter for parameter in leaves if id(parameter) in grad_by_id)
    # Independent retain_grad lasts as long as its weakly indexed holder.
    # Preserve bounded cleanup only for legacy non-weak-referenceable Vars.
    if retained:
        retained.clear_legacy()
    return None


def _grad_get(self):
    # _backward publishes _torch_grad on every leaf (for optimizer params it
    # points AT pg["grads"][i], so in-place grad clipping mutates the very Var
    # step() consumes). Fall back to any live optimizer's grad map if a param
    # hasn't gone through _backward yet.
    g = getattr(self, "_torch_grad", None)
    if g is not None:
        return g
    for r in _owner.get_tensor_state(_owner.jt).active_optimizers:
        o = r() if callable(r) else r
        if o is None:
            continue
        try:
            return o.find_grad(self)
        except _owner.EXPECTED as exc:
            _owner.swallowed("torch/installers/tensor.py _grad_get: return o.find_grad(self)", exc)
    return None


def _param_slots(opt, param):
    """Every (group, index) at which ``opt`` holds ``param``.

    Answered from an index kept on the optimizer. Scanning every parameter of
    every group on each assignment made ``zero_grad(set_to_none=True)``, which
    assigns ``p.grad = None`` for each parameter, quadratic in the parameter
    count: 21 ms of a 90 ms DDPM training step at 450 parameters. A hit is
    checked against the group it names before it is used and a miss rescans,
    so an index made stale by a parameter replaced in place (3DGS
    densification does ``group["params"][0] = new``) or a group added later
    is rebuilt, never trusted.
    """
    global _TRACKED_PARAM_LIST_CLS
    od = opt.__dict__
    index = od.get("_torch_param_slots")
    pid = id(param)
    if index is not None:
        slots = index.get(pid)
        if slots is not None:
            for pg, i in slots:
                params = pg.get("params", ())
                if i >= len(params) or params[i] is not param:
                    break
            else:
                return slots
        else:
            # Only trust cached_sig on a genuine miss; a stale positive slot
            # above must unconditionally force a full rebuild below.
            cached_sig = od.get("_torch_param_slots_sig")
            if cached_sig is not None:
                tracked_cls = _TRACKED_PARAM_LIST_CLS
                if tracked_cls is None:
                    from ...optim_frontend import _TrackedParamList as tracked_cls
                    _TRACKED_PARAM_LIST_CLS = tracked_cls
                pgs = od.get("param_groups")
                if pgs is None:
                    pgs = getattr(opt, "param_groups", ())
                if len(pgs) == len(cached_sig):
                    for pg, (exp_pg_id, exp_pl_uid, exp_ver) in zip(pgs, cached_sig):
                        pl = pg.get("params")
                        if (id(pg) != exp_pg_id or type(pl) is not tracked_cls
                                or pl._uid != exp_pl_uid or pl._version != exp_ver):
                            break
                    else:
                        return ()
    tracked_cls = _TRACKED_PARAM_LIST_CLS
    if tracked_cls is None:
        from ...optim_frontend import _TrackedParamList as tracked_cls
        _TRACKED_PARAM_LIST_CLS = tracked_cls
    index = {}
    sig = []
    all_tracked = True
    for pg in getattr(opt, "param_groups", []):
        pl = pg.get("params", ())
        if type(pl) is tracked_cls:
            sig.append((id(pg), pl._uid, pl._version))
        else:
            all_tracked = False
        for i, p in enumerate(pl):
            index.setdefault(id(p), []).append((pg, i))
    object.__setattr__(opt, "_torch_param_slots", index)
    object.__setattr__(opt, "_torch_param_slots_sig", tuple(sig) if all_tracked else None)
    return index.get(pid, ())


_STOCK_GRAD_PROP = None
_STOCK_GRAD_TENSOR_CLS = None
_STOCK_GRAD_PARAM_CLS = None
_TENSOR_STATE_CACHE = None


def _clear_autograd_state_cache():
    """Clear cached public gradient descriptors and tensor state during shim rollback."""
    global _STOCK_GRAD_PROP, _STOCK_GRAD_TENSOR_CLS, _STOCK_GRAD_PARAM_CLS, _TENSOR_STATE_CACHE
    _STOCK_GRAD_PROP = None
    _STOCK_GRAD_TENSOR_CLS = None
    _STOCK_GRAD_PARAM_CLS = None
    _TENSOR_STATE_CACHE = None


def _cached_tensor_state():
    global _TENSOR_STATE_CACHE
    ts = _TENSOR_STATE_CACHE
    if ts is None:
        ts = _owner.get_tensor_state(_owner.jt)
        _TENSOR_STATE_CACHE = ts
    return ts
def _grad_set(self, value):
    validate_grad_assignment(self, value, _NativeVar)
    global _TRACKED_PARAM_LIST_CLS
    global _STOCK_GRAD_PROP, _STOCK_GRAD_TENSOR_CLS, _STOCK_GRAD_PARAM_CLS
    sd = self.__dict__
    st = sd.get("_torch_object_state") if sd else None
    cls = type(self)
    if _STOCK_GRAD_PROP is None:
        gp = getattr(cls, "_torch_grad", None)
        if (isinstance(gp, property) and gp.fset is not None
                and gp.fset.__module__ == "jittor.compat.torch.tensor_object_state"):
            _STOCK_GRAD_PROP = gp
            if "_torch_grad" in cls.__dict__:
                _STOCK_GRAD_TENSOR_CLS = cls
            else:
                _STOCK_GRAD_PARAM_CLS = cls
    elif _STOCK_GRAD_PARAM_CLS is None and cls is not _STOCK_GRAD_TENSOR_CLS:
        if "_torch_grad" not in cls.__dict__ and getattr(cls, "_torch_grad", None) is _STOCK_GRAD_PROP:
            _STOCK_GRAD_PARAM_CLS = cls
    if (type(st) is _TensorObjectState
            and ((cls is _STOCK_GRAD_TENSOR_CLS
                  and cls.__dict__.get("_torch_grad") is _STOCK_GRAD_PROP)
                 or (cls is _STOCK_GRAD_PARAM_CLS
                     and "_torch_grad" not in cls.__dict__
                     and getattr(cls, "_torch_grad", None) is _STOCK_GRAD_PROP))):
        st.grad = value
    else:
        object.__setattr__(self, "_torch_grad", value)
    fsdp_entry = sd.get("_jittor_fsdp2_entry") if sd else None
    if fsdp_entry is not None:
        fsdp_role = sd.get("_jittor_fsdp2_role")
        try:
            if value is None:
                fsdp_entry.last_grad = None
                fsdp_entry.full_public_grad = None
                object.__setattr__(fsdp_entry.shard, "_torch_grad", None)
                full = getattr(fsdp_entry, "full_param", None)
                if full is not None and full is not self:
                    object.__setattr__(full, "_torch_grad", None)
            elif fsdp_role != "full":
                fsdp_entry.last_grad = value
                full = getattr(fsdp_entry, "full_param", None)
                if full is not None and full is not self:
                    object.__setattr__(full, "_torch_grad", None)
        except (AttributeError, TypeError) as exc:
            _owner.swallowed("torch/installers/tensor.py _grad_set: if value is None:", exc)
    # Write through by identity so step() sees manual grad assignment and,
    # critically, p.grad=None cannot leave an old optimizer slot behind.
    active = _cached_tensor_state().active_optimizers
    if not active:
        return
    pid = id(self)
    has_dead = False
    for r in active:
        o = r() if type(r) is _WEAKREF_TYPE else (r() if callable(r) else r)
        if o is None:
            has_dead = True
            continue
        changed = False
        if fsdp_entry is None:
            od = o.__dict__
            pgs_raw = od.get("param_groups")
            if type(pgs_raw) is list and len(pgs_raw) == 1:
                pg0 = pgs_raw[0]
                pl0 = pg0.get("params") if type(pg0) is dict else None
                tracked_cls = _TRACKED_PARAM_LIST_CLS
                if tracked_cls is None:
                    from ...optim_frontend import _TrackedParamList as tracked_cls
                    _TRACKED_PARAM_LIST_CLS = tracked_cls
                if type(pl0) is tracked_cls:
                    if pl0._index_ver != pl0._version:
                        pl0._rebuild_index()
                    slot = pl0._index.get(pid)
                    if slot is None:
                        grad_map = od.get("_grad_map")
                        if isinstance(grad_map, dict) and grad_map:
                            grad_map.pop(pid, None)
                        continue
                    grads = pg0.get("grads")
                    if grads is None:
                        grads = [None] * len(pl0)
                        pg0["grads"] = grads
                    if type(slot) is int:
                        while len(grads) <= slot:
                            grads.append(None)
                        grads[slot] = value
                    else:
                        for i in slot:
                            while len(grads) <= i:
                                grads.append(None)
                            grads[i] = value
                    changed = True
                    slots = ()
                elif type(pl0) is list and len(pl0) <= 8:
                    if len(pl0) == 1:
                        if pl0[0] is self:
                            slots = ((pg0, 0),)
                        else:
                            grad_map = od.get("_grad_map")
                            if isinstance(grad_map, dict) and grad_map:
                                grad_map.pop(pid, None)
                            continue
                    else:
                        slots = [(pg0, i) for i, p in enumerate(pl0) if p is self]
                        if not slots:
                            grad_map = od.get("_grad_map")
                            if isinstance(grad_map, dict) and grad_map:
                                grad_map.pop(pid, None)
                            continue
                else:
                    slots = _param_slots(o, self)
            else:
                slots = _param_slots(o, self)
        else:
            # An FSDP shard answers for its full parameter too, which only a
            # scan comparing entries finds.
            slots = []
            for pg in getattr(o, "param_groups", []):
                for i, p in enumerate(pg.get("params", [])):
                    same_fsdp_entry = getattr(p, "_jittor_fsdp2_entry", None) is fsdp_entry
                    if p is not self and not same_fsdp_entry:
                        continue
                    if fsdp_role == "full" and value is not None and p is not self:
                        continue
                    slots.append((pg, i))
        for pg, i in slots:
            if value is None:
                grads = pg.get("grads")
                if grads is not None and i < len(grads):
                    grads[i] = None
            else:
                count = len(pg.get("params", []))
                grads = pg.get("grads")
                if grads is None:
                    grads = pg["grads"] = [None] * count
                while len(grads) < count:
                    grads.append(None)
                grads[i] = value
            changed = True
        od = o.__dict__
        if not changed:
            # A parameter removed in place may still be cached by find_grad.
            # It no longer has a slot to invalidate through the write above.
            grad_map = od.get("_grad_map")
            if isinstance(grad_map, dict) and grad_map:
                grad_map.pop(pid, None)
        else:
            try:
                if od.get("_grad_map"):
                    object.__setattr__(o, "_grad_map", {})
                if value is None:
                    if od.get("_torch_backward_advanced_n_step", True):
                        object.__setattr__(o, "_torch_backward_advanced_n_step", False)
                else:
                    if od.get("_Optimizer__zero_grad", True):
                        object.__setattr__(o, "_Optimizer__zero_grad", False)
            except (AttributeError, TypeError) as exc:
                _owner.swallowed("torch/installers/tensor.py _grad_set: object.__setattr__(o, '_grad_map', {})", exc)
    if has_dead:
        active[:] = [r for r in active if not callable(r) or r() is not None]


from ..._autograd_graph import (
    AccumulateGrad as _AccumulateGrad,
    _SyntheticExpandBackward0 as _ExpandBackward,
    _TorchGradNodeBase as _TorchGradFn,
    _set_post_accumulate_installer,
    accumulate_grad_node as _accumulate_grad_node,
    attach_expand_grad_fn as _attach_expand_grad_fn,
    get_grad_fn_or_grad_acc as _get_grad_fn_or_grad_acc,
    get_tensor_grad_fn as _grad_fn,
)

_set_post_accumulate_installer(_register_post_accumulate_grad_hook)


def _retain_grad(self):
    if not self.requires_grad:
        raise RuntimeError("cannot retain_grad on a Tensor with requires_grad=False")
    if self.is_backward_leaf:
        return None
    self._torch_retains_grad = True
    _owner.get_tensor_state(_owner.jt).retained[id(self)] = self
    return None

