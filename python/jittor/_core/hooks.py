"""Removable hooks and explicit taped-gradient attachment."""
from contextvars import ContextVar
from jittor_core import Var
import warnings
import weakref

# Explicit grad-enabled mode override for Torch backward callbacks and hooks.
# None preserves native jt.grad's ambient grad mode; False disables grad;
# True enables grad (create_graph=True).
_backward_grad_mode = ContextVar("torch_backward_create_graph", default=None)
_legacy_bwd_hook_active = ContextVar("torch_legacy_bwd_hook_active", default=False)
_LEGACY_BWD_SENTINEL = "__legacy_bwd_sentinel__"


class _RemovableHandle:
    ''' torch-compatible handle returned by ``register_forward_hook`` etc.

    Calling ``.remove()`` (idempotent) detaches the hook. Also usable as a
    context manager, mirroring ``torch.utils.hooks.RemovableHandle``.
    '''
    def __init__(self, remove_fn, hook_id=None):
        self.id = hook_id
        self._remove_fn = remove_fn
    def remove(self):
        if self._remove_fn is not None:
            self._remove_fn()
            self._remove_fn = None
    def __enter__(self):
        return self
    def __exit__(self, *a):
        self.remove()
        return False


def grad_hooker(args, hook):
    from .function import GradHooker
    hooker = GradHooker(hook)
    return hooker(*args)


class _ModuleBackwardHooks:
    """Connect the input and output gradient edges for one forward call."""

    def __init__(self, module, hooks):
        self.module = module
        self.hooks = hooks
        self.output_gradients = None

    @staticmethod
    def _attach(values, indices, hook):
        if not indices:
            return values
        count = len(values)

        def unpack(gradients):
            slots = [None] * count
            for index, gradient in zip(indices, gradients):
                slots[index] = gradient
            replacements = hook(tuple(slots))
            if replacements is None:
                return None
            return tuple(replacements[index] for index in indices)

        wrapped = list(values)
        for index, tensor in zip(indices, grad_hooker(tuple(values[i] for i in indices), unpack)):
            tensor._mark_custom_backward_view(values[index])
            wrapped[index] = tensor
        if type(values) is tuple:
            return tuple(wrapped)
        return type(values)(*wrapped)

    @staticmethod
    def _differentiable(values):
        return [i for i, value in enumerate(values)
                if isinstance(value, Var) and value.requires_grad]

    def wrap_inputs(self, args):
        self.input_indices = self._differentiable(args)
        self.input_count = len(args)
        return self._attach(args, self.input_indices, self._on_inputs)

    def _invoke_input_hooks(self, gradients, outputs):
        for hook in self.hooks:
            replacement = hook(self.module, gradients, outputs)
            if replacement is None:
                continue
            if len(replacement) != self.input_count:
                raise RuntimeError(
                    f"Backward hook returned an invalid number of grad_input, "
                    f"got {len(replacement)}, but expected {self.input_count}")
            gradients = replacement
        return gradients

    def _on_inputs(self, gradients):
        outputs, self.output_gradients = self.output_gradients, None
        if outputs is None:
            return None
        mode = _backward_grad_mode.get()
        if mode is None:
            return self._invoke_input_hooks(gradients, outputs)
        from .flags import enable_grad, no_grad
        with (enable_grad() if mode else no_grad()):
            return self._invoke_input_hooks(gradients, outputs)

    def _invoke_output_hooks(self, inputs, gradients):
        for hook in self.hooks:
            replacement = hook(self.module, inputs, gradients)
            if replacement is not None and not (
                isinstance(replacement, tuple) and all(item is None for item in replacement)
            ):
                raise RuntimeError("Backward hook cannot replace gradients when no "
                                   "positional input requires gradients")

    def _on_outputs(self, gradients):
        if self.input_indices:
            self.output_gradients = gradients
            return

        warnings.warn(
            "Full backward hook is firing when gradients are computed with respect to module outputs "
            "since no inputs require gradients. See "
            "https://docs.pytorch.org/docs/main/generated/torch.nn.Module.html#torch.nn.Module.register_full_backward_hook "
            "for more details.",
            stacklevel=3,
        )
        inputs = (None,) * self.input_count
        mode = _backward_grad_mode.get()
        if mode is None:
            self._invoke_output_hooks(inputs, gradients)
            return
        from .flags import enable_grad, no_grad
        with (enable_grad() if mode else no_grad()):
            self._invoke_output_hooks(inputs, gradients)

    def wrap_outputs(self, result):
        if isinstance(result, Var):
            return self._attach((result,), self._differentiable((result,)), self._on_outputs)[0]
        if isinstance(result, tuple):
            return self._attach(result, self._differentiable(result), self._on_outputs)
        warnings.warn(
            f"For backward hooks to be called, module output should be a Tensor or a tuple of Tensors "
            f"but received {type(result)}",
            stacklevel=3,
        )
        return result


_tensor_hook_runner = ContextVar("jittor_tensor_hook_runner", default=None)


class _TensorGradientHooks:
    def __init__(self):
        self.hooks = {}
        self.next_id = 0

    def __call__(self, gradient):
        if not self.hooks:
            return gradient
        runner = _tensor_hook_runner.get()
        if runner is not None:
            return runner(self, gradient)
        return self._run(gradient)

    def _invoke(self, gradient):
        for key, hook in tuple(self.hooks.items()):
            if key not in self.hooks:
                continue
            replacement = hook(gradient)
            if replacement is not None:
                if not isinstance(replacement, Var):
                    raise TypeError("Tensor gradient hook must return a Var or None")
                # A pass-through hook would compare the Var's metadata to itself.
                if replacement is gradient:
                    continue
                if tuple(replacement.shape) != tuple(gradient.shape):
                    raise RuntimeError("Tensor gradient hook changed the gradient shape")
                if replacement.dtype != gradient.dtype:
                    raise RuntimeError("Tensor gradient hook changed the gradient dtype")
                gradient = replacement
        return gradient

    def _run(self, gradient):
        mode = _backward_grad_mode.get()
        if mode is None:
            return self._invoke(gradient)
        from .flags import enable_grad, no_grad
        with (enable_grad() if mode else no_grad()):
            return self._invoke(gradient)


def register_hook(v, hook):
    """Run a hook on this node's complete gradient before propagating it.

    Registration leaves the graph and the tensor's leaf identity intact.
    Hooks run in registration order and may return a replacement gradient.
    The returned handle detaches its hook without retaining the tensor.
    """
    if not callable(hook):
        raise TypeError("Tensor gradient hook must be callable")
    if not v.requires_grad:
        raise RuntimeError("cannot register a hook on a tensor that does not require gradient")
    state = getattr(v, "_jittor_gradient_hooks", None)
    if state is None or not v._has_grad_hook():
        state = _TensorGradientHooks()
        v._jittor_gradient_hooks = state
        v._set_grad_hook(state)
    key = state.next_id
    state.next_id += 1
    state.hooks[key] = hook
    reference = weakref.ref(state)
    def remove():
        current = reference()
        if current is not None:
            current.hooks.pop(key, None)
    return _RemovableHandle(remove, key)

Var.register_hook = register_hook


class _LegacyLinearAddmm:
    def __call__(self, bias, x, wt):
        from .function import Function
        import jittor as jt

        class _Op(Function):
            def execute(self, b, a, w):
                self.saved = (b, a, w)
                return jt.matmul(a, w) + b

            def grad(self, grad_out):
                b, a, w = self.saved
                gb = grad_out.sum(0) if b.requires_grad else None
                ga = jt.matmul(grad_out, w.transpose(0, 1)) if a.requires_grad else None
                gw = jt.matmul(a.transpose(0, 1), grad_out) if w.requires_grad else None
                return gb, ga, gw

        return _Op()(bias, x, wt)


def _find_first_output_var(result):
    var = result
    while not isinstance(var, Var):
        if isinstance(var, dict):
            var = next((v for v in var.values() if isinstance(v, Var)), None)
            if var is None:
                return None
        elif isinstance(var, (tuple, list)) and len(var) > 0:
            var = var[0]
        else:
            return None
    return var


def _replace_target_var(result, target_var, replacement):
    if result is target_var:
        return replacement
    if isinstance(result, tuple):
        changed = False
        items = []
        for item in result:
            new_item = _replace_target_var(item, target_var, replacement)
            if new_item is not item:
                changed = True
            items.append(new_item)
        if not changed:
            return result
        return tuple(items) if type(result) is tuple else type(result)(*items)
    if isinstance(result, list):
        changed = False
        items = []
        for item in result:
            new_item = _replace_target_var(item, target_var, replacement)
            if new_item is not item:
                changed = True
            items.append(new_item)
        return items if changed else result
    if isinstance(result, dict):
        changed = False
        out = {}
        for k, item in result.items():
            new_item = _replace_target_var(item, target_var, replacement)
            if new_item is not item:
                changed = True
            out[k] = new_item
        return out if changed else result
    return result


def _maybe_warn_non_full_backward_hook(inputs, result, target_var):
    if not isinstance(result, Var):
        if not (isinstance(result, tuple) and all(isinstance(r, Var) for r in result)):
            warnings.warn(
                "Using non-full backward hooks on a Module that does not return a "
                "single Tensor or a tuple of Tensors is deprecated and will be removed "
                "in future versions. This hook will be missing some of the grad_output. "
                "Please use register_full_backward_hook to get the documented behavior.",
                FutureWarning,
                stacklevel=3,
            )
            return
    else:
        result = (result,)

    if not isinstance(inputs, Var):
        if not (isinstance(inputs, tuple) and all(isinstance(i, Var) for i in inputs)):
            warnings.warn(
                "Using non-full backward hooks on a Module that does not take as input a "
                "single Tensor or a tuple of Tensors is deprecated and will be removed "
                "in future versions. This hook will be missing some of the grad_input. "
                "Please use register_full_backward_hook to get the documented behavior.",
                FutureWarning,
                stacklevel=3,
            )
            return
    else:
        inputs = (inputs,)

    out_grad_fn = {int(r.grad_fn_node_id) for r in result if r.grad_fn is not None}
    target_op = int(target_var.grad_fn_node_id) if target_var.grad_fn is not None else None
    if len(out_grad_fn) == 0 or (len(out_grad_fn) == 1 and target_op not in out_grad_fn):
        warnings.warn(
            "Using a non-full backward hook when outputs are nested in python data structure "
            "is deprecated and will be removed in future versions. This hook will be missing "
            "some grad_output.",
            FutureWarning,
            stacklevel=3,
        )
    elif len(out_grad_fn) > 1:
        warnings.warn(
            "Using a non-full backward hook when outputs are generated by different autograd Nodes "
            "is deprecated and will be removed in future versions. This hook will be missing "
            "some grad_output. Please use register_full_backward_hook to get the documented behavior.",
            FutureWarning,
            stacklevel=3,
        )
    else:
        inputs_grad_fn = {
            ("op", int(i.grad_fn_node_id)) for i in inputs if i.grad_fn is not None
        }
        next_functions = set()
        raw_op_inputs = getattr(target_var, "_legacy_op_inputs", None)
        if raw_op_inputs is None:
            raw_op_inputs = tuple(target_var._inputs())
        for u in raw_op_inputs:
            if not isinstance(u, Var) or not u.requires_grad:
                next_functions.add(None)
            elif u.grad_fn is not None:
                next_functions.add(("op", int(u.grad_fn_node_id)))
            else:
                next_functions.add(("acc", id(u)))
        if inputs_grad_fn != next_functions:
            warnings.warn(
                "Using a non-full backward hook when the forward contains multiple autograd Nodes "
                "is deprecated and will be removed in future versions. This hook will be missing "
                "some grad_input. Please use register_full_backward_hook to get the documented "
                "behavior.",
                FutureWarning,
                stacklevel=3,
            )


def attach_legacy_backward_hooks(module, inputs, result, hooks):
    target_var = _find_first_output_var(result)
    if target_var is None or target_var.grad_fn is None:
        return result
    _maybe_warn_non_full_backward_hook(inputs, result, target_var)
    op_inputs = getattr(target_var, "_legacy_op_inputs", None)
    if op_inputs is None:
        op_inputs = tuple(target_var._inputs())
    diff_indices = [
        idx for idx, u in enumerate(op_inputs)
        if isinstance(u, Var) and u.requires_grad
    ]
    if not diff_indices:
        return result
    diff_vars = [op_inputs[idx] for idx in diff_indices]
    from .function import Function

    class _LegacyOpBackwardHook(Function):
        def execute(self, *dvars):
            return target_var.clone()

        def grad(self, grad_out):
            import jittor as jt
            from .flags import enable_grad, no_grad
            mode = _backward_grad_mode.get()
            if grad_out is None:
                raw_grads = [None] * len(diff_vars)
            else:
                with enable_grad():
                    go = grad_out if mode else grad_out.detach()
                    vjp_loss = (target_var * go).sum()
                    raw_grads = jt.grad(
                        vjp_loss,
                        diff_vars,
                        retain_graph=True,
                    )
                if not isinstance(raw_grads, (list, tuple)):
                    raw_grads = [raw_grads]
            slots = [None] * len(op_inputs)
            for idx, g in zip(diff_indices, raw_grads):
                slots[idx] = g
            grad_input = tuple(slots)
            grad_output = (grad_out,)
            if mode is None:
                grad_input = self._invoke(grad_input, grad_output)
            else:
                with (enable_grad() if mode else no_grad()):
                    grad_input = self._invoke(grad_input, grad_output)
            res_grads = tuple(grad_input[idx] for idx in diff_indices)
            return res_grads[0] if len(res_grads) == 1 else res_grads

        def _invoke(self, grad_input, grad_output):
            for hook in hooks:
                res = hook(module, grad_input, grad_output)
                if res is not None:
                    if not isinstance(res, tuple):
                        raise RuntimeError(
                            f"hook '{getattr(hook, '__name__', repr(hook))}' has changed the type "
                            f"of value (was tuple got {type(res).__name__})"
                        )
                    if len(res) != len(grad_input):
                        raise RuntimeError(
                            f"hook '{getattr(hook, '__name__', repr(hook))}' has changed the size of value"
                        )
                    grad_input = res
            return grad_input

    wrapped = _LegacyOpBackwardHook()(*diff_vars)
    return _replace_target_var(result, target_var, wrapped)
