from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.dispatch import dispatch_context
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers:
#     Guowei Yang <471184555@qq.com>
#     Guoye Yang <498731903@qq.com>
#     Wenyang Zhou <576825820@qq.com>
#     Meng-Hao Guo <guomenghao1997@gmail.com>
#     Dun Liang <randonlang@gmail.com>.
#
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import jittor as jt
import numpy as np
import warnings


_NATIVE_DISPATCH_CONTEXT = dispatch_context
_EFFECTIVE_DEVICE_FAST = getattr(jt.core, "_effective_device_fast", None)
_OPTIM_PARAMS_PLAIN = getattr(jt.core, "_optim_params_plain", None)
_OPTIM_STATE_BUFFERS_ALIGNED = getattr(jt.core, "_optim_state_buffers_aligned", None)
_OPTIM_BATCH_UPDATE_VARS = getattr(jt.core, "_optim_batch_update_vars", None)
_OPTIM_BATCH_STORE_GRADS = getattr(jt.core, "_optim_batch_store_grads", None)
_OPTIM_BATCH_ZERO_GRAD = getattr(jt.core, "_optim_batch_zero_grad", None)


def _grad_matches_param(p, g):
    if not isinstance(g, jt.Var) or g.shape != p.shape:
        return False
    pb = p.placement_backend
    if pb >= 0 and g.placement_backend == pb and g.device_id == p.device_id:
        return True
    if _EFFECTIVE_DEVICE_FAST is not None and dispatch_context is _NATIVE_DISPATCH_CONTEXT:
        return _EFFECTIVE_DEVICE_FAST(g) == _EFFECTIVE_DEVICE_FAST(p)
    return _effective_device(g) == _effective_device(p)

def _param_requires_grad(p):
    return bool(p.requires_grad)

#: Group-dict keys that are not per-parameter state buffers.
_NON_STATE_KEYS = frozenset(("params", "param_steps", "_adagrad_steps"))
_EMPTY_FROZENSET = frozenset()

# Lazily cached submodules to avoid per-step import overhead while preserving
# import layering and test monkeypatching on module attributes.
_STEP_CAPTURE_MOD = None
_FSDP_OPT_MOD = None
_DDP_MOD = None


def _get_step_capture():
    global _STEP_CAPTURE_MOD
    if _STEP_CAPTURE_MOD is None:
        from jittor._runtime import step_capture as _mod
        _STEP_CAPTURE_MOD = _mod
    return _STEP_CAPTURE_MOD


def _get_fsdp_opt_mod():
    global _FSDP_OPT_MOD
    if _FSDP_OPT_MOD is None:
        from jittor.distributed.fsdp import optimizer as _mod
        _FSDP_OPT_MOD = _mod
    return _FSDP_OPT_MOD


def _get_ddp_mod():
    global _DDP_MOD
    if _DDP_MOD is None:
        from jittor.nn.parallel import distributed_data_parallel as _mod
        _DDP_MOD = _mod
    return _DDP_MOD


def _state_buffer(param):
    """A zeroed per-parameter state buffer, on the parameter's own device.

    ``jt.zeros(param.shape, param.dtype)`` allocates on the *ambient* device,
    so an optimizer built for parameters that are not on it put its momentum /
    moment buffers on the wrong card from the start. ``zeros_like`` follows the
    parameter, which is what every other ``*_like`` in jittor does.
    """
    if getattr(type(param), "_torch_uninitialized", False):
        # The holder is registered before its first forward. Keep an empty
        # state on its device until the Torch optimizer sees the real gradient
        # shape and rebuilds its moments.
        param = param.data
    return jt.zeros_like(param).stop_grad()


def _realign_state_buffers(param_groups, on_realign=None):
    """Move per-parameter optimizer state back onto its parameter's device.

    ``Module.to("cuda:1")`` is in place, so an optimizer built before the move
    keeps the very Parameter objects that moved -- but not its own buffers,
    which were allocated where the parameters used to be. The next step then
    handed a fused kernel a parameter on cuda:1 and a momentum buffer on
    cuda:0 and died in the middle of training with "Expected all tensor inputs
    on the same backend and device". torch gets away with it by creating its
    state lazily at the first ``step()``, i.e. after the move; jittor
    allocates at construction, so the alignment is checked here instead.

    Runs over the group dicts generically: any list of Vars parallel to
    ``params`` is state, whatever the algorithm calls it (``values``, ``m``,
    ``v``, ``d``, ``pre_grad``, ...). After each move, an optional frontend
    hook receives the group, buffer list, slot index and relocated buffer.
    """
    var_type = jt.core.Var
    for group in param_groups:
        params = group.get("params")
        if not params:
            continue
        n_params = len(params)
        state_lists = None
        for key, buffers in group.items():
            if key in _NON_STATE_KEYS or type(buffers) is not list or len(buffers) != n_params:
                continue
            if key == "grads" and all(g is None for g in buffers):
                continue
            if state_lists is None:
                state_lists = [buffers]
            else:
                state_lists.append(buffers)
        if not state_lists:
            continue
        if (
            _OPTIM_STATE_BUFFERS_ALIGNED is not None
            and _OPTIM_STATE_BUFFERS_ALIGNED(params, state_lists, var_type)
        ):
            continue
        for i, param in enumerate(params):
            if not isinstance(param, var_type):
                continue
            # Frozen leaves have no update to run. Leave dormant state where
            # it was until the leaf is unfrozen or receives an explicit grad.
            if not _param_requires_grad(param) and getattr(param, "_torch_grad", None) is None:
                grads = group.get("grads")
                if not grads or i >= len(grads) or grads[i] is None:
                    continue
            p_backend = param.placement_backend
            p_device = param.device_id
            target = None
            for buffers in state_lists:
                buffer = buffers[i]
                if not isinstance(buffer, var_type):
                    continue
                if buffer.placement_backend == p_backend and buffer.device_id == p_device:
                    continue
                if target is None:
                    target = _effective_device(param)
                if (_effective_device(buffer) == target
                        and not (p_backend >= 0 and buffer.placement_backend != p_backend)):
                    continue
                # `update` keeps the buffer's object identity, which a caller
                # reading `optimizer.state[p][...]` and the algorithms' own
                # in-place kernels both rely on.
                buffer.update(buffer._copy_to_cpu() if target < 0
                              else buffer.to_device(target))
                if on_realign is not None:
                    on_realign(group, buffers, i, buffer)


def _effective_device(var):
    """Where ``var`` logically belongs: ``-1`` for the host, else the device index.

    Explicit placement (``placement_backend >= 0``) is authoritative. Unplaced
    Vars follow the dispatch table rather than temporary host staging
    (``migrate_to_cpu()``), matching graph construction and execution.
    """
    if _EFFECTIVE_DEVICE_FAST is not None and dispatch_context is _NATIVE_DISPATCH_CONTEXT:
        return _EFFECTIVE_DEVICE_FAST(var)
    backend = var.placement_backend
    if backend == 0:
        return -1
    if backend > 0:
        return int(var.device_id)
    if getattr(var, "_pending_host_copy", False):
        return -1
    if dispatch_context(var).backend == "cpu":
        return -1
    index = int(var.device_id)
    return index if index >= 0 else int(jt.current_device())


def _update_preserve_dtype(target, value):
    if value.dtype != target.dtype and _jittor_dtype_name(value.dtype) != _jittor_dtype_name(target.dtype):
        value = value.to(target.dtype)
    if type(target) is jt.Var:
        keep_grad = not target.is_stop_grad()
        target.update(value)
        if keep_grad and target.is_stop_grad():
            target.start_grad()
        return
    # Frontends may require writes into retained storage rather than native
    # holder rebinding. The tensor type owns that policy, not each optimizer.
    writer = getattr(type(target), "_optimizer_update", None)
    if writer is None:
        target.update(value)
    else:
        writer(target, value)


def _update_many_preserve_dtype(targets, values):
    if not targets:
        return
    first_t = type(targets[0])
    if first_t is jt.Var:
        if _OPTIM_BATCH_UPDATE_VARS is not None:
            t_list = targets if type(targets) is list else list(targets)
            v_list = values if type(values) is list else list(values)
            keep_grad = [t for t in t_list if not t.is_stop_grad()]
            if _OPTIM_BATCH_UPDATE_VARS(t_list, v_list, jt.Var):
                for t in keep_grad:
                    if t.is_stop_grad():
                        t.start_grad()
                return
    else:
        writer = getattr(first_t, "_optimizer_update", None)
        batch_commit = getattr(writer, "_batch_commit", None)
        if batch_commit is not None and all(
            getattr(type(t), "_optimizer_update", None) is writer
            and (v.dtype == t.dtype or _jittor_dtype_name(v.dtype) == _jittor_dtype_name(t.dtype))
            for t, v in zip(targets, values)
        ):
            if batch_commit(targets, values):
                return
    for target, value in zip(targets, values):
        _update_preserve_dtype(target, value)

def _normalize_param_group(group):
    """Keep parameters reusable before state initialization consumes an iterable."""
    if 'params' in group and not isinstance(group['params'], (list, tuple)):
        group['params'] = list(group['params'])


class Optimizer(object):
    """ Basic class of Optimizer.

    Example::

        optimizer = nn.SGD(model.parameters(), lr)
        optimizer.step(loss)
    """
    def __init__(self, params, lr, param_sync_iter=10000):
        self.param_groups = []
        self.lr = lr
        self.param_sync_iter = param_sync_iter

        if len(params) == 0:
            raise ValueError("Length of parameters should not be zero")
        if not isinstance(params[0], dict):
            params = [{'params': params}]
        seen_params = set()
        for pg in params:
            if not isinstance(pg, dict):
                raise TypeError("optimizer parameter groups must be dictionaries")
            _normalize_param_group(pg)
            group_params = pg.get("params", ())
            group_ids = set()
            has_within_dup = False
            for p in group_params:
                pid = id(p)
                if pid in group_ids:
                    has_within_dup = True
                else:
                    group_ids.add(pid)
            if has_within_dup:
                import warnings as _warnings
                _warnings.warn(
                    "optimizer contains a parameter group with duplicate parameters",
                    UserWarning,
                    stacklevel=2,
                )
            if seen_params.intersection(group_ids):
                raise ValueError("some parameters appear in more than one parameter group")
            seen_params.update(group_ids)
            self.param_groups.append(pg)
        self.n_step = 0
        # __zero_grad is a value for fast determ the grad is zero or not
        # so we can omit 0+x
        self.__zero_grad = True
        self._grad_map = {}
        # id() of the parameters no backward since the last zero_grad reached;
        # see `backward`. Empty means "nothing known to be missing".
        self._absent_grads = set()
        self.__input_params = []

    def _apply_group_defaults(self, group):
        existing = {id(p) for pg in self.param_groups for p in pg.get("params", ())}
        group_params = group.get("params", ())
        group_ids = set()
        has_within_dup = False
        for p in group_params:
            pid = id(p)
            if pid in group_ids:
                has_within_dup = True
            else:
                group_ids.add(pid)
        if has_within_dup:
            import warnings as _warnings
            _warnings.warn(
                "optimizer contains a parameter group with duplicate parameters",
                UserWarning,
                stacklevel=3,
            )
        if existing.intersection(group_ids):
            raise ValueError("some parameters appear in more than one parameter group")
        if hasattr(self, "lr"):
            group.setdefault("lr", self.lr)
        defaults = getattr(self, "defaults", None)
        if isinstance(defaults, dict):
            for key, value in defaults.items():
                if key not in ("param_groups", "params"):
                    group.setdefault(key, value)

    def add_param_group(self, group):
        _normalize_param_group(group)
        self._apply_group_defaults(group)
        self.param_groups.append(group)

    def _advance_step_count(self, pg):
        """Number of optimizer steps this param group has taken, 1-based.

        Bias corrections must use this, not ``self.n_step``: ``n_step`` counts
        ``backward`` calls, and the gradient-accumulation loop documented on
        ``backward`` calls it once per micro-batch, so a correction keyed on it
        runs ahead by the accumulation factor. Kept inside the param group so
        it rides along in ``state_dict``/``load_state_dict`` and so a group
        added mid-training starts its own correction at step 1.
        """
        # Baked into the update as a constant, so a replay would repeat it.
        _get_step_capture().refuse("the optimizer bakes its step count into the graph")
        n = int(pg.get("n_step", 0)) + 1
        pg["n_step"] = n
        return n

    def set_input_into_param_group(self, inputs):
        """ This function adds inputs to the optimizer as variables that need tuning.
            This is to enforce the calculation of gradients from the output to the input,
            ensuring that the backward hook is called correctly.

        Args:
            inputs: List of the input
        """
        self.__input_params = []
        if isinstance(inputs, jt.Var):
            self.__input_params.append(inputs)
        elif isinstance(inputs, (list, tuple)):
            for v in inputs:
                if isinstance(v, jt.Var):
                    self.__input_params.append(v)
        else:
            raise NotImplementedError

    def _grads_are_untouched_zeros(self):
        if not self.__zero_grad:
            return False
        cache = self.__dict__.get("_zero_grad_cache")
        zero_lists = self.__dict__.get("_zero_grad_lists")
        for pg in self.param_groups:
            pg_grads = pg.get("grads")
            if not pg_grads:
                continue
            zlist = zero_lists.get(id(pg)) if zero_lists is not None else None
            if (
                zlist is not None
                and len(zlist) == len(pg_grads)
                and all(
                    g is not None
                    and getattr(g, "id", None) == getattr(z, "id", -1)
                    for g, z in zip(pg_grads, zlist)
                )
            ):
                continue
            if cache is None:
                return False
            for g in pg_grads:
                if g is None:
                    continue
                if id(g) not in cache or getattr(g, "id", None) != getattr(cache[id(g)], "id", -1):
                    return False
        return True

    def clip_grad_norm(self, max_norm:float, norm_type:int=2):
        r"""Clips gradient norm of this optimizer.
        The norm is computed over all gradients together.

        Args:
            max_norm (float or int): max norm of the gradients
            norm_type (int): 1-norm or 2-norm

        Example::

            a = jt.ones(2)
            opt = jt.optim.SGD([a], 0.1)

            loss = a*a
            opt.zero_grad()
            opt.backward(loss)

            print(opt.param_groups[0]['grads'][0].norm()) # output: 2.83
            opt.clip_grad_norm(0.01, 2)
            print(opt.param_groups[0]['grads'][0].norm()) # output: 0.01

            opt.step()

        """
        _realign_state_buffers(self.param_groups, getattr(self, "_on_state_realign", None))
        grads = []
        for pg in self.param_groups:
            for p, g in zip(pg["params"], pg.get("grads") or ()):
                if not _param_requires_grad(p) or not _grad_matches_param(p, g): continue
                grads.append(g)
        if len(grads) == 0: return
        if self._grads_are_untouched_zeros():
            return
        self.__zero_grad = False
        any_f64 = any(str(g.dtype) == "float64" for g in grads)
        if float(norm_type) == 2.0:
            from jittor._runtime.dispatch import backend_op as _backend_op
            _mt_l2 = _backend_op("multi_tensor_l2_norm")
            _mt_scale = _backend_op("multi_tensor_clip_scale")
            total_norm = _mt_l2(grads, any_f64, True)
            if total_norm is not None:
                scaled = _mt_scale(grads, total_norm, float(max_norm), 1e-6)
                if scaled is not None:
                    for g, ng in zip(grads, scaled):
                        _update_preserve_dtype(g, ng)
                    return
        # Compute norm in float64 if any gradient is float64 (avoiding FP32
        # overflow on >3.4e38 values), else float32 across mixed-dtype grads.
        acc_dtype = "float64" if any_f64 else "float32"
        flat_grads = [g.flatten().cast(acc_dtype) for g in grads]
        total_norm = jt.norm(jt.concat(flat_grads), norm_type)
        clip_coef = jt.minimum(max_norm / (total_norm + 1e-6), 1.0)
        for g in grads:
            dname = str(g.dtype)
            if dname in ("float16", "bfloat16"):
                _update_preserve_dtype(g, (g.float32() * clip_coef).cast(g.dtype))
            else:
                _update_preserve_dtype(g, g * clip_coef.cast(g.dtype))

    @property
    def defaults(self):
        exclude = set(("defaults", "pre_step", "step"))
        return { k:v for k, v in self.__dict__.items()
            if k[0] != '_' and k not in exclude and not callable(v) }

    def state_dict(self):
        from jittor._core.var import device_scope_like

        memo = {}

        def _snapshot(x):
            obj_id = id(x)
            if obj_id in memo:
                return memo[obj_id]
            if isinstance(x, list):
                res = []
                memo[obj_id] = res
                res.extend(_snapshot(value) for value in x)
                return res
            if isinstance(x, tuple):
                res = tuple(_snapshot(value) for value in x)
                memo[obj_id] = res
                return res
            if isinstance(x, dict):
                res = {}
                memo[obj_id] = res
                for key, value in x.items():
                    res[key] = _snapshot(value)
                return res
            if isinstance(x, np.ndarray):
                return x.copy()
            if isinstance(x, jt.Var):
                with device_scope_like(x, prefer_reference=True):
                    return jt.copy(x.contiguous()).stop_grad()
            return x

        defaults = {}
        for k, v in self.defaults.items():
            if k == "param_groups" and isinstance(v, (list, tuple)):
                groups = []
                for pg in v:
                    if isinstance(pg, dict):
                        groups.append({
                            gk: (
                                list(gv)
                                if gk == "params" and isinstance(gv, (list, tuple))
                                else _snapshot(gv)
                            )
                            for gk, gv in pg.items()
                            if gk != "param_groups"
                        })
                    else:
                        groups.append(_snapshot(pg))
                defaults[k] = groups
            else:
                defaults[k] = _snapshot(v)
        absent = getattr(self, "_absent_grads", None)
        absent_coords = []
        if absent:
            for gi, pg in enumerate(self.param_groups):
                for pi, p in enumerate(pg["params"]):
                    if id(p) in absent:
                        absent_coords.append((gi, pi))
        return {
            "defaults": defaults,
            "_zero_grad": self._grads_are_untouched_zeros(),
            "_absent_grads": absent_coords,
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict) or not isinstance(state.get("defaults"), dict):
            raise ValueError(
                "optimizer state_dict must be a dictionary containing a 'defaults' mapping"
            )

        defaults = state["defaults"]
        param_groups = defaults.get("param_groups", None)
        _PER_PARAM_BUFFER_KEYS = (
            "values",
            "m",
            "v",
            "d",
            "pre_grad",
            "grad_avgs",
            "momentum_buffers",
            "_adagrad_steps",
            "param_steps",
            "momentum_initialized",
        )
        if param_groups is not None:
            if not isinstance(param_groups, (list, tuple)):
                raise ValueError("loaded state dict 'param_groups' must be a list or tuple")
            if len(param_groups) != len(self.param_groups):
                raise ValueError(
                    "loaded state dict has a different number of parameter groups "
                    "(%d vs %d)" % (len(param_groups), len(self.param_groups))
                )
            for i, (target_pg, saved_pg) in enumerate(zip(self.param_groups, param_groups)):
                if not isinstance(saved_pg, dict):
                    raise ValueError(
                        "loaded state dict param_groups[%d] must be a dictionary" % i
                    )
                expected_n = len(target_pg["params"])
                if "params" in saved_pg:
                    saved_params = saved_pg["params"]
                    if not isinstance(saved_params, (list, tuple)):
                        raise ValueError(
                            "loaded state dict parameter group %d 'params' must be a list or tuple" % i
                        )
                    if len(saved_params) != expected_n:
                        raise ValueError(
                            "loaded state dict parameter group %d has %d parameters, expected %d"
                            % (i, len(saved_params), expected_n)
                        )
                for key in _PER_PARAM_BUFFER_KEYS:
                    if key in saved_pg:
                        buf = saved_pg[key]
                        if not isinstance(buf, (list, tuple)) or len(buf) != expected_n:
                            actual = (
                                "%d entries" % len(buf)
                                if isinstance(buf, (list, tuple))
                                else type(buf).__name__
                            )
                            raise ValueError(
                                "loaded state dict parameter group %d '%s' has %s, expected %d"
                                % (i, key, actual, expected_n)
                            )
                if "grads" in saved_pg:
                    saved_grads = saved_pg["grads"]
                    if saved_grads is not None:
                        if (
                            not isinstance(saved_grads, (list, tuple))
                            or len(saved_grads) not in (0, expected_n)
                        ):
                            actual = (
                                "%d entries" % len(saved_grads)
                                if isinstance(saved_grads, (list, tuple))
                                else type(saved_grads).__name__
                            )
                            raise ValueError(
                                "loaded state dict parameter group %d 'grads' has %s, expected %d"
                                % (i, actual, expected_n)
                            )

        saved_absent = state.get("_absent_grads", None)
        if saved_absent is not None:
            if not isinstance(saved_absent, (list, tuple)):
                raise ValueError("loaded state dict '_absent_grads' must be a list or tuple")
            for coord in saved_absent:
                if (
                    not isinstance(coord, (list, tuple))
                    or len(coord) != 2
                    or isinstance(coord[0], bool)
                    or isinstance(coord[1], bool)
                    or not isinstance(coord[0], int)
                    or not isinstance(coord[1], int)
                    or not (0 <= coord[0] < len(self.param_groups))
                    or not (0 <= coord[1] < len(self.param_groups[coord[0]]["params"]))
                ):
                    raise ValueError(
                        "loaded state dict '_absent_grads' contains invalid coordinate %r"
                        % (coord,)
                    )

        def dfs(x):
            if isinstance(x, list):
                return [dfs(value) for value in x]
            if isinstance(x, tuple):
                return tuple(dfs(value) for value in x)
            if isinstance(x, dict):
                return {key: dfs(value) for key, value in x.items()}
            if isinstance(x, np.ndarray):
                return jt.array(x).stop_grad()
            if isinstance(x, jt.Var):
                # A copy with storage of its own, not the native `clone` op: that
                # is a view sharing the source's storage, and the fused CUDA
                # optimizer kernels update their state buffers in place. B
                # restored from A's state_dict then wrote A's momentum buffer
                # on every step, and A wrote B's. torch deep-copies here too.
                # (`Var.clone()` itself copies since then; see tensor_protocol.)
                from jittor._core.var import device_scope_like
                with device_scope_like(x, prefer_reference=True):
                    return jt.copy(x.contiguous()).stop_grad()
            return x

        exclude = set(("param_groups", "params"))
        for k, v in defaults.items():
            if k not in exclude:
                setattr(self, k, dfs(v))
        if param_groups is not None:
            for i in range(len(param_groups)):
                expected_n = len(self.param_groups[i]["params"])
                for k, v in param_groups[i].items():
                    if k in ("params", "param_groups"):
                        continue
                    if k == "grads" and isinstance(v, (list, tuple)) and len(v) == 0 and expected_n > 0:
                        # Normalize legacy empty grads list to None so the next
                        # backward() lazily initializes buffers instead of indexing [].
                        self.param_groups[i]["grads"] = None
                    elif (k in _PER_PARAM_BUFFER_KEYS or k == "grads") and isinstance(v, tuple):
                        self.param_groups[i][k] = list(dfs(v))
                    else:
                        self.param_groups[i][k] = dfs(v)
            self.__dict__.pop("_zero_grad_cache", None)
            self.__dict__.pop("_zero_grad_lists", None)
            self._grad_map = {}
            if "_zero_grad" in state:
                restored_is_zero = bool(state["_zero_grad"])
            else:
                # Legacy checkpoint without explicit '_zero_grad': inspect
                # restored grad buffers without migrating them off-device to
                # distinguish post-step all-zero buffers from pending grads.
                from jittor._core.var import device_scope_like
                has_nonzero = False
                with jt.no_grad():
                    for pg in self.param_groups:
                        for g in (pg.get("grads") or ()):
                            if g is None or g.numel() == 0:
                                continue
                            with device_scope_like(g, prefer_reference=True):
                                if bool((g != 0).any().item()):
                                    has_nonzero = True
                                    break
                        if has_nonzero:
                            break
                restored_is_zero = not has_nonzero
            if restored_is_zero:
                # Re-bind restored zero buffers through zero_grad() so
                # _zero_grad_cache holds independent zero VarHolders (never
                # aliased to the live grad slots in pg["grads"]).
                self.__zero_grad = False
                self.zero_grad()
            else:
                self.__zero_grad = False
                if saved_absent is not None:
                    self._absent_grads = {
                        id(self.param_groups[gi]["params"][pi])
                        for gi, pi in saved_absent
                    }
                else:
                    self._absent_grads = set()



    def zero_grad(self):
        ''' Reset the accumulated gradients of every param group to zero.

        The buffers in ``pg["grads"]`` are cleared, not just marked: they are
        public (``opt_grad``, ``clip_grad_norm`` and user code all read them),
        and ``post_step`` calls this after every step, so leaving the consumed
        gradients in place made every later reader silently work on stale data.

        The write is skipped when the gradients are already known to be zero,
        and in the ordinary training loop the zeros are overwritten by the next
        ``backward`` before anything can observe them, so jittor's lazy graph
        drops them without ever running the fill.

        The zero itself is built once per gradient and reused. `zeros_like` is
        a broadcast of a scalar and carries no storage, so what a fresh one per
        step per gradient costs is not memory but host time: building the Var
        and rebinding the holder ran 96 times a step on an 8-layer transformer
        and measured 1.03 ms of an 8.49 ms training step. Reuse is safe because
        nothing writes a gradient buffer in place -- every path that changes a
        gradient (`update`, `assign`, `+=`) rebinds the holder to a new Var and
        leaves the one cached here alone.
        '''
        if not self._grads_are_untouched_zeros():
            # id(grad holder) -> a zeros Var of its shape. Per instance, not
            # per class: a class attribute would be shared by every optimizer
            # in the process and would never be released.
            cache = self.__dict__.setdefault("_zero_grad_cache", {})
            zero_lists = self.__dict__.setdefault("_zero_grad_lists", {})
            # A changed slot without a backward since the last reset can be a
            # caller-supplied gradient. The caller may reuse both its list and
            # its Vars across steps. Clear the optimizer's public slots without
            # ever passing those inputs to either zeroing writer.
            supplied = self.__zero_grad
            if supplied:
                self._grad_map.clear()
                cache.clear()
                zero_lists.clear()
            for pg in self.param_groups:
                pg_grads = pg.get("grads")
                if not pg_grads:
                    continue
                if supplied:
                    pg_grads = pg["grads"] = [
                        jt.zeros_like(g).stop_grad() if g is not None else None
                        for g in pg_grads
                    ]
                zlist = zero_lists.get(id(pg))
                if (
                    zlist is not None
                    and _OPTIM_BATCH_ZERO_GRAD is not None
                    and _OPTIM_BATCH_ZERO_GRAD(pg_grads, zlist, jt.Var)
                ):
                    continue
                new_zlist = []
                all_plain = True
                for g in pg_grads:
                    if g is None:
                        all_plain = False
                        continue
                    key = id(g)
                    zero = cache.get(key)
                    if (zero is None or zero.shape != g.shape or zero.dtype != g.dtype
                            or zero.placement_backend != g.placement_backend
                            or zero.device_id != g.device_id
                            or (g.placement_backend < 0
                                and _effective_device(zero) != _effective_device(g))):
                        zero = cache[key] = jt.zeros_like(g).stop_grad()
                    if supplied:
                        # Keep a separate holder for the reusable zero. Writing
                        # to a live slot must not rebind the cached holder.
                        g.assign(zero)
                    else:
                        g.update(zero)
                    if type(g) is jt.Var and type(zero) is jt.Var:
                        new_zlist.append(zero)
                    else:
                        all_plain = False
                if all_plain and len(new_zlist) == len(pg_grads):
                    zero_lists[id(pg)] = new_zlist
                else:
                    zero_lists.pop(id(pg), None)
        self._finish_zero_grad()

    def _finish_zero_grad(self):
        """Reset accumulation and DDP state after the frontend clears its slots."""
        seen_ddp_states = None
        for pg in self.param_groups:
            pg_params = pg["params"]
            if (
                _OPTIM_PARAMS_PLAIN is not None
                and _OPTIM_PARAMS_PLAIN(pg_params, jt.Var, False)
            ):
                continue
            for p in pg_params:
                state = getattr(p, "_jittor_ddp_state", None)
                if state is not None:
                    if seen_ddp_states is None:
                        seen_ddp_states = set()
                    state_id = id(state)
                    if state_id not in seen_ddp_states:
                        state.has_unsynced_grads = False
                        seen_ddp_states.add(state_id)
        if self._absent_grads:
            self._absent_grads = set()
        self.__zero_grad = True

    def backward(self, loss, retain_graph=False):
        '''
        optimize.backward(loss) is used for accumulate multiple step,
        it can be used as following:

        Origin source code ::

        n_iter = 10000
        batch_size = 100
        ...
        for i in range(n_iter):
            ...
            loss = calc_loss()
            optimizer.step(loss)

        Accumulation version ::

        n_iter = 10000
        batch_size = 100
        accumulation_steps = 10
        n_iter *= accumulation_steps
        batch_size //= accumulation_steps
        ...
        for i in range(n_iter):
            ...
            loss = calc_loss()
            # if loss is a mean across batch, we need to divide accumulation_steps
            optimizer.backward(loss / accumulation_steps)
            if (i+1) % accumulation_steps == 0:
                optimizer.step()


        '''
        precomputed_grads = None
        # Fast path for plain single-group non-distributed trainable params with
        # already-allocated grad slots and fresh zero_grad state.
        if (
            _OPTIM_PARAMS_PLAIN is not None
            and _OPTIM_BATCH_STORE_GRADS is not None
            and self.__zero_grad
            and not self.__input_params
            and not jt.in_mpi
            and len(self.param_groups) == 1
            and type(loss) is jt.Var
        ):
            pg0 = self.param_groups[0]
            pg0_params = pg0["params"]
            pg0_grads = pg0.get("grads")
            if (
                pg0_grads is not None
                and len(pg0_grads) == len(pg0_params)
                and _OPTIM_PARAMS_PLAIN(pg0_params, jt.Var, True)
            ):
                sync_before_bwd = getattr(jt.core, "_sync_before_backward", None)
                if sync_before_bwd is not None:
                    sync_before_bwd(pg0_params, loss)
                else:
                    jt.sync(pg0_params)
                grads = jt.core.grad_optional(loss, pg0_params, retain_graph)
                if _OPTIM_BATCH_STORE_GRADS(pg0_grads, grads, jt.Var):
                    if self._absent_grads:
                        self._absent_grads = set()
                    self.__zero_grad = False
                    self.n_step += 1
                    if (
                        not getattr(self, "_in_pre_step", False)
                        and not jt.flags.keep_graph
                        and not jt.core.graph_capture_active()
                        and not jt.core._state_capture_active()
                        and pg0_grads
                    ):
                        jt.sync(pg0_grads)
                    return
                precomputed_grads = grads
        # clean prev grads
        params = []
        params_has_grad = []
        tp_parameters = None
        has_ddp_params = False
        for pg in self.param_groups:
            for p in pg['params']:
                params.append(p)
                if _param_requires_grad(p):
                    params_has_grad.append(p)
                if getattr(p, "_jittor_tp_spec", None) is not None:
                    if tp_parameters is None:
                        tp_parameters = [p]
                    else:
                        tp_parameters.append(p)
                if not has_ddp_params and getattr(p, "_jittor_ddp_state", None) is not None:
                    has_ddp_params = True
        n_param_grads = len(params_has_grad)
        if self.__input_params:
            for p in self.__input_params:
                if _param_requires_grad(p):
                    params_has_grad.append(p)

        # TP shards are different parameters on different ranks. Their
        # communication adjoints already produce the correct local gradient;
        # legacy data-parallel synchronization would mix unrelated shards.
        if tp_parameters:
            from jittor.distributed.tensor_parallel import _validate_optimizer_parameter
            if self.__input_params:
                raise NotImplementedError("TP optimizers require explicit jt.grad for input gradients")
            for parameter in tp_parameters:
                _validate_optimizer_parameter(parameter)
            tp_parameter_ids = {id(p) for p in tp_parameters}
        else:
            tp_parameter_ids = _EMPTY_FROZENSET

        fsdp_opt = _get_fsdp_opt_mod()
        grad_targets, fsdp_parameter_ids = fsdp_opt._prepare_backward(
            self, params, params_has_grad, retain_graph)
        if fsdp_parameter_ids and self.__input_params:
            raise NotImplementedError("native FSDP does not support extra optimizer input parameters")

        # Gathered parameters own this forward's graph; native optimizers still
        # consume only the resulting rank-local gradient and master shards.
        if precomputed_grads is None:
            sync_before_bwd = getattr(jt.core, "_sync_before_backward", None)
            if (
                sync_before_bwd is not None
                and not fsdp_parameter_ids
                and not tp_parameters
                and not has_ddp_params
                and not jt.in_mpi
                and isinstance(loss, jt.Var)
            ):
                sync_before_bwd(grad_targets, loss)
            else:
                jt.sync(grad_targets)
        # get gradient. `grad_optional` says which parameters the loss does not
        # reach at all (None) instead of handing back a zero indistinguishable
        # from a real one: torch.optim skips such a parameter for the step
        # (its .grad is None), and an algorithm with state has to know it to
        # do the same -- SGD seeded a momentum buffer from the stand-in zero.
        # Native FSDP's shard reduction consumes a gradient for every
        # gathered parameter, so it keeps the dense `jt.grad` result.
        if precomputed_grads is not None:
            grads = precomputed_grads
        elif fsdp_parameter_ids:
            grads = jt.grad(loss, grad_targets, retain_graph)
        else:
            grads = jt.core.grad_optional(loss, grad_targets, retain_graph)
        grads = list(fsdp_opt._finish_backward(params, grad_targets, grads))
        for k in range(n_param_grads):
            if grads[k] is None:
                p = params_has_grad[k]
                message = (
                    f"optimizer: parameter {k} ({p.dtype}{list(p.shape)}"
                    + (f", named '{p.name()}'" if p.name() else "")
                    + ") does not depend on the loss through a differentiable"
                    " path and receives no gradient")
                if jt.flags.missing_grad_error:
                    raise RuntimeError(
                        message + ". Drop it from the optimizer, or clear "
                        "jt.flags.missing_grad_error to get a warning instead.")
                warnings.warn(message + ". Set jt.flags.missing_grad_error=1 "
                              "to raise instead.", stacklevel=2)

        # A parameter whose gradient is missing from every backward since the
        # last zero_grad. Only the collective-free path records it: under MPI
        # or DDP another rank may have produced a gradient for it, and
        # skipping it on this rank alone would desynchronize the replicas.
        absent = None

        # set up grads in param_groups
        pid = 0
        entries = []
        in_mpi = jt.in_mpi
        for pg in self.param_groups:
            pg_grads = pg.get("grads")
            if pg_grads is None:
                pg_grads = pg["grads"] = [ jt.zeros_like(p).stop_grad().stop_fuse() for p in pg['params'] ]
            for i, p in enumerate(pg['params']):
                if _param_requires_grad(p):
                    # accumulate grad and stop grad of grad
                    g = grads[pid]
                    pid += 1
                    ddp_state = getattr(p, "_jittor_ddp_state", None)
                    if g is None:
                        if not in_mpi and ddp_state is None:
                            if absent is None:
                                absent = {id(p)}
                            else:
                                absent.add(id(p))
                        g = jt.zeros_like(p)
                    g = g.stop_grad()
                    if ddp_state is not None and not _grad_matches_param(p, g):
                        g = jt.zeros_like(p).stop_grad()
                    slot = pg_grads[i]
                    if slot is None:
                        pg_grads[i] = g
                    else:
                        if not self.__zero_grad:
                            target = _effective_device(g)
                            if _effective_device(slot) != target:
                                slot.update(slot._copy_to_cpu() if target < 0
                                            else slot.to_device(target))
                            g = g + slot
                        slot.update(g)
                    entries.append((p, pg_grads[i]))
        if absent is None:
            self._absent_grads = set()
        else:
            if not self.__zero_grad:
                absent &= getattr(self, "_absent_grads", set())
            self._absent_grads = absent
        self.__zero_grad = False
        self.n_step += 1

        ddp_parameter_ids, dep = _get_ddp_mod()._sync_optimizer_gradients(entries)

        # Synchronize parameters outside a DDP wrapper. MPI-free backends
        # load their operators lazily, so the historical Var.mpi_* aliases
        # may not exist yet; use the native collective owner in that mode.
        # Keep the original MPI protocol when MPI owns the communicator.
        if jt.in_mpi:
            from jittor.distributed.process_group import _optimizer_legacy_collectives
            collective_mean, collective_broadcast = _optimizer_legacy_collectives()

            def add_dep(value):
                nonlocal dep
                value._add_dependency(dep)
                dep = [value]

            def reduce_gradient(gradient):
                reduced = collective_mean(gradient)
                if reduced is not gradient:
                    gradient.assign(reduced)
                    add_dep(gradient._input(0))

            managed_parameter_ids = ddp_parameter_ids | tp_parameter_ids | fsdp_parameter_ids
            for parameter, gradient in entries:
                if id(parameter) in managed_parameter_ids:
                    continue
                reduce_gradient(gradient)
            for gradient in grads[pid:]:
                if gradient is None:
                    continue
                reduce_gradient(gradient)
            if self.n_step % self.param_sync_iter == 0:
                for parameter in params:
                    if id(parameter) in managed_parameter_ids:
                        continue
                    synchronized = collective_broadcast(parameter)
                    if synchronized is not parameter:
                        parameter.assign(synchronized)
                        add_dep(parameter)

        # Standalone `optimizer.backward(loss)` is used for gradient
        # accumulation across micro-batches. Materialize the accumulated
        # gradients so previous micro-batch forward activations are released
        # immediately instead of growing memory linearly with acc_step.
        # Keep `optimizer.step(loss)` (`pre_step`) and graph/step capture lazy.
        if (
            not getattr(self, "_in_pre_step", False)
            and not jt.flags.keep_graph
            and not jt.core.graph_capture_active()
            and not jt.core._state_capture_active()
        ):
            sync_vars = [gradient for _, gradient in entries if gradient is not None]
            for gradient in grads[pid:]:
                if gradient is not None:
                    sync_vars.append(gradient)
            if sync_vars:
                jt.sync(sync_vars)

    def pre_step(self, loss, retain_graph=False):
        """ something should be done before step, such as calc gradients, mpi sync, and so on.

        Example::

            class MyOptimizer(Optimizer):
                def step(self, loss):
                    self.pre_step(loss)
                    ...
                    self.post_step()
        """
        if loss is not None:
            prev = getattr(self, "_in_pre_step", False)
            self._in_pre_step = True
            try:
                self.backward(loss, retain_graph)
            finally:
                self._in_pre_step = prev
        _realign_state_buffers(self.param_groups, getattr(self, "_on_state_realign", None))
        all_plain = (
            _OPTIM_PARAMS_PLAIN is not None
            and all(_OPTIM_PARAMS_PLAIN(pg["params"], jt.Var, False) for pg in self.param_groups)
        )
        if not all_plain:
            _get_ddp_mod()._assert_ddp_step_ready(self)
            _get_fsdp_opt_mod()._assert_step_ready(self)
        jt.flags.node_order = 1

    def post_step(self):
        """ something should be done before step, such as zero grad, and so on.

        Example::

            class MyOptimizer(Optimizer):
                def step(self, loss):
                    self.pre_step(loss)
                    ...
                    self.post_step()
        """
        jt.flags.node_order = 0
        self.zero_grad()
        flush_after = getattr(jt.core, "_flush_after_step", None)
        if (
            flush_after is not None
            and jt.flags.async_execution
            and not jt.in_mpi
            and not jt.flags.keep_graph
            and not jt.core.graph_capture_active()
        ):
            step_vars = []
            has_distributed = False
            for pg in self.param_groups:
                pg_params = pg["params"]
                if (
                    _OPTIM_PARAMS_PLAIN is not None
                    and _OPTIM_PARAMS_PLAIN(pg_params, jt.Var, False)
                ):
                    step_vars.extend(pg_params)
                    for key in ("values", "m", "v"):
                        bufs = pg.get(key)
                        if bufs:
                            if _OPTIM_PARAMS_PLAIN(bufs, jt.Var, False):
                                step_vars.extend(bufs)
                            else:
                                for b in bufs:
                                    if isinstance(b, jt.Var):
                                        step_vars.append(b)
                    continue
                for p in pg_params:
                    if (
                        getattr(p, "_jittor_ddp_state", None) is not None
                        or getattr(p, "_jittor_tp_spec", None) is not None
                        or getattr(p, "_jittor_fsdp_state", None) is not None
                        or getattr(p, "_jittor_fsdp2_entry", None) is not None
                    ):
                        has_distributed = True
                        break
                    if isinstance(p, jt.Var):
                        step_vars.append(p)
                if has_distributed:
                    break
                for key in ("values", "m", "v"):
                    bufs = pg.get(key)
                    if bufs:
                        for b in bufs:
                            if isinstance(b, jt.Var):
                                step_vars.append(b)
            if not has_distributed and step_vars:
                flush_after(step_vars)


    def step(self, loss=None, retain_graph=False):
        self.pre_step(loss, retain_graph)
        for pg in self.param_groups:
            lr = pg.get("lr", self.lr)
            for p, g in zip(pg["params"], pg.get("grads") or ()):
                if not _param_requires_grad(p) or not _grad_matches_param(p, g): continue
                _update_preserve_dtype(p, p - g * lr)
        self.post_step()

    def _build_grad_map(self):
        _grad_map = {}
        slots = {}
        for pg in self.param_groups:
            for i, (p, g) in enumerate(zip(pg["params"], pg.get("grads") or ())):
                if not _grad_matches_param(p, g):
                    continue
                _grad_map[id(p)] = g
                slots[id(p)] = (pg, i)
        self._grad_map = _grad_map
        self._grad_slots = slots

    def find_grad(self, v:jt.Var) -> jt.Var:
        # The public group can receive a different list or just one new
        # gradient. Check the requested slot before reusing its cached Var.
        if id(v) in self._grad_map:
            group, index = self._grad_slots[id(v)]
            grads = group.get("grads")
            if grads is not None and index < len(grads) and grads[index] is self._grad_map[id(v)]:
                return grads[index]
        self._build_grad_map()
        if id(v) not in self._grad_map:
            raise RuntimeError("This variable is not managed by this optimizer")
        return self._grad_map[id(v)]

def opt_grad(v:jt.Var, opt:Optimizer):
    ''' Get grad of certain variable in optimizer, Example::


    model = Model()
    optimizer = SGD(model.parameters())
    ...
    optimizer.backward(loss)

    for p in model.parameters():
        grad = p.opt_grad(optimizer)
    '''
    return opt.find_grad(v)


jt.Var.opt_grad = opt_grad
