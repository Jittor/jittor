"""Torch-compatible ``torch.autograd.functional`` operations."""

import jittor as jt
from jittor._arg_policy import unsupported as _unsupported_arg

from .context import get_install_context


__all__ = ["vjp", "jvp", "jacobian", "hessian", "hvp", "vhp"]

_STRICT_CONSEQUENCE = (
    "jittor's autograd returns zero gradients for unused inputs in functional transforms "
    "so strict=True independence detection is unsupported"
)


def _reject_strict(api, strict):
    if strict:
        _unsupported_arg(api, "strict", True, _STRICT_CONSEQUENCE)


def _torch_ns():
    return get_install_context(jt).target_namespace


def _is_diff_dtype(tensor):
    return bool(tensor.is_floating_point() or tensor.is_complex())


def _as_tuple_nocheck(x):
    if isinstance(x, tuple):
        return x
    if isinstance(x, list):
        return tuple(x)
    return (x,)


def _as_tuple(inp, arg_name=None, fn_name=None):
    if arg_name is None and fn_name is None:
        return _as_tuple_nocheck(inp)
    is_inp_tuple = True
    if not isinstance(inp, tuple):
        inp = (inp,)
        is_inp_tuple = False
    for i, el in enumerate(inp):
        if not isinstance(el, jt.Var):
            if is_inp_tuple:
                raise TypeError(
                    f"The {arg_name} given to {fn_name} must be either a Tensor or a tuple of "
                    f"Tensors but the value at index {i} has type {type(el)}."
                )
            raise TypeError(
                f"The {arg_name} given to {fn_name} must be either a Tensor or a tuple of "
                f"Tensors but the given {arg_name} has type {type(el)}."
            )
    return is_inp_tuple, inp


def _tuple_postprocess(res, to_unpack):
    if isinstance(to_unpack, tuple):
        if len(to_unpack) != 2:
            raise ValueError("autograd: to_unpack tuple must contain two flags")
        if not to_unpack[1]:
            res = tuple(el[0] for el in res)
        if not to_unpack[0]:
            res = res[0]
    elif not to_unpack:
        res = res[0]
    return res


def _grad_preprocess(inputs, create_graph, need_graph):
    res = []
    for inp in inputs:
        if need_graph and not _is_diff_dtype(inp):
            raise RuntimeError(
                "only Tensors of floating point dtype can require gradients"
            )
        if create_graph and inp.requires_grad:
            res.append(inp.reshape(inp.shape))
        else:
            if need_graph:
                ninp = inp.detach().start_grad()
            else:
                ninp = inp.detach().stop_grad()
            res.append(ninp)
    return tuple(res)


def _grad_postprocess(inputs, create_graph):
    if not inputs:
        return inputs
    if isinstance(inputs[0], jt.Var):
        if not create_graph:
            out = []
            for inp in inputs:
                det = inp.detach()
                det.stop_grad()
                out.append(det)
            return tuple(out)
        return inputs
    return tuple(_grad_postprocess(inp, create_graph) for inp in inputs)


def _validate_v(v, other, is_other_tuple):
    if len(other) != len(v):
        if is_other_tuple:
            raise RuntimeError(
                f"v is a tuple of invalid length: should be {len(other)} but got {len(v)}."
            )
        raise RuntimeError("The given v should contain a single Tensor.")
    for idx, (el_v, el_other) in enumerate(zip(v, other)):
        if tuple(el_v.shape) != tuple(el_other.shape):
            prepend = f"Entry {idx} in " if is_other_tuple else ""
            raise RuntimeError(
                f"{prepend}v has invalid size: should be {el_other.shape} but got {el_v.shape}."
            )


def _autograd_grad(outputs, inputs, grad_outputs=None, create_graph=True, retain_graph=None):
    torch_ns = _torch_ns()
    if grad_outputs is None:
        grad_outputs = (None,) * len(outputs)
    new_outputs = []
    new_grad_outputs = []
    for out, go in zip(outputs, grad_outputs):
        if out is not None and bool(out.requires_grad) and out._has_gradient_edge():
            new_outputs.append(out)
            new_grad_outputs.append(go)
    if not new_outputs or not inputs:
        return (None,) * len(inputs)
    if retain_graph is None:
        retain_graph = create_graph
    return torch_ns.autograd.grad(
        new_outputs,
        inputs,
        grad_outputs=new_grad_outputs,
        create_graph=create_graph,
        retain_graph=retain_graph,
        allow_unused=True,
    )


def _fill_in_zeros(grads, refs):
    torch_ns = _torch_ns()
    res = []
    for grad, ref in zip(grads, refs):
        if grad is None:
            z = torch_ns.zeros_like(ref)
            z.stop_grad()
            res.append(z)
        else:
            res.append(grad)
    return tuple(res)


def vjp(func, inputs, v=None, create_graph=False, strict=False):
    """Compute the vector-Jacobian product of ``func`` at ``inputs`` with vector ``v``."""
    _reject_strict("torch.autograd.functional.vjp", strict)
    with jt.enable_grad():
        is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "vjp")
        inputs = _grad_preprocess(inputs, create_graph=create_graph, need_graph=True)

        outputs = func(*inputs)
        is_outputs_tuple, outputs = _as_tuple(
            outputs, "outputs of the user-provided function", "vjp"
        )

        if v is not None:
            _, v = _as_tuple(v, "v", "vjp")
            v = _grad_preprocess(v, create_graph=create_graph, need_graph=False)
            _validate_v(v, outputs, is_outputs_tuple)
        else:
            if len(outputs) != 1 or int(outputs[0].numel()) != 1:
                raise RuntimeError(
                    "The vector v can only be None if the "
                    "user-provided function returns "
                    "a single Tensor with a single element."
                )

    with jt.enable_grad():
        grad_res = _autograd_grad(outputs, inputs, v, create_graph=create_graph)
        vjp_res = _fill_in_zeros(grad_res, inputs)

    outputs = _grad_postprocess(outputs, create_graph)
    vjp_res = _grad_postprocess(vjp_res, create_graph)
    return _tuple_postprocess(outputs, is_outputs_tuple), _tuple_postprocess(
        vjp_res, is_inputs_tuple
    )


def jvp(func, inputs, v=None, create_graph=False, strict=False):
    """Compute the Jacobian-vector product of ``func`` at ``inputs`` with tangent ``v``."""
    _reject_strict("torch.autograd.functional.jvp", strict)
    torch_ns = _torch_ns()
    with jt.enable_grad():
        is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "jvp")
        inputs = _grad_preprocess(inputs, create_graph=create_graph, need_graph=True)

        if v is not None:
            _, v = _as_tuple(v, "v", "jvp")
            v = _grad_preprocess(v, create_graph=create_graph, need_graph=False)
            _validate_v(v, inputs, is_inputs_tuple)
        else:
            if len(inputs) != 1 or int(inputs[0].numel()) != 1:
                raise RuntimeError(
                    "The vector v can only be None if the input to "
                    "the user-provided function is a single Tensor "
                    "with a single element."
                )
            v = (torch_ns.ones_like(inputs[0]),)

        outputs = func(*inputs)
        is_outputs_tuple, outputs = _as_tuple(
            outputs, "outputs of the user-provided function", "jvp"
        )
        for out in outputs:
            if not _is_diff_dtype(out):
                raise RuntimeError(
                    "Only Tensors of floating point and complex dtype can require gradients"
                )

        grad_outputs = tuple(torch_ns.zeros_like(out, requires_grad=True) for out in outputs)
        grad_inputs = _autograd_grad(outputs, inputs, grad_outputs=grad_outputs, create_graph=True)
        active = [(g, vi) for g, vi in zip(grad_inputs, v) if g is not None and g.requires_grad]
        if active:
            g_vals, v_vals = zip(*active)
            grad_res = _autograd_grad(g_vals, grad_outputs, grad_outputs=v_vals, create_graph=create_graph)
        else:
            grad_res = (None,) * len(grad_outputs)
        jvp_res = _fill_in_zeros(grad_res, outputs)

    outputs = _grad_postprocess(outputs, create_graph)
    jvp_res = _grad_postprocess(jvp_res, create_graph)
    return _tuple_postprocess(outputs, is_outputs_tuple), _tuple_postprocess(
        jvp_res, is_outputs_tuple
    )


def _jacfwd_jvp_single(func, inputs, tangents, preserve_inner_graph):
    from .installers.compiler import _jvp_leaf, _jvp_restore_grad

    with jt.enable_grad():
        work_inputs = [x.clone() for x in inputs]
        temporary = set()
        for x in work_inputs:
            if not x.requires_grad:
                x.start_grad()
                temporary.add(x.id)
        raw_out = func(*work_inputs)
        is_outputs_tuple, outputs = _as_tuple(
            raw_out, "outputs of the user-provided function", "jacobian"
        )
        dys = [_jvp_leaf(y, work_inputs, tangents, strict=False) for y in outputs]

    if not preserve_inner_graph:
        dys = [_jvp_restore_grad(dy, temporary) for dy in dys]
    shared = tuple(p for p in work_inputs if p.id not in temporary)
    if shared:
        kept = []
        for dy in dys:
            if dy.requires_grad:
                dy = dy._alias()
                dy._jvp_inputs = shared
            kept.append(dy)
        dys = kept
    return is_outputs_tuple, outputs, dys


def _jacfwd(func, inputs, strict, vectorize, *, preserve_inner_graph=False):
    torch_ns = _torch_ns()
    is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "jacobian")
    for inp in inputs:
        if not _is_diff_dtype(inp):
            raise RuntimeError(
                "only Tensors of floating point dtype can require gradients"
            )
    total_input_numel = sum(int(inp.numel()) for inp in inputs)
    if total_input_numel == 0:
        with jt.enable_grad():
            pre_in = _grad_preprocess(inputs, create_graph=False, need_graph=True)
            raw_out = func(*pre_in)
        is_outputs_tuple, outputs = _as_tuple(
            raw_out, "outputs of the user-provided function", "jacobian"
        )
        if any(int(out.numel()) > 0 for out in outputs):
            raise RuntimeError(
                "Batching rule not implemented for aten::sum. "
                "The fallback path does not support vmap over dims of size 0."
            )
        jac_res = tuple(
            tuple(
                torch_ns.zeros(tuple(out.shape) + tuple(inp.shape), dtype=out.dtype, device=out.device)
                for inp in inputs
            )
            for out in outputs
        )
        return _tuple_postprocess(jac_res, (is_outputs_tuple, is_inputs_tuple))

    zero_tangents = [torch_ns.zeros_like(inp) for inp in inputs]
    is_outputs_tuple = None
    outputs_ref = None
    columns = None
    for j, inp in enumerate(inputs):
        inp_numel = int(inp.numel())
        for k in range(inp_numel):
            unit = torch_ns.zeros(inp_numel, dtype=inp.dtype, device=inp.device)
            unit[k] = 1
            tangents = list(zero_tangents)
            tangents[j] = unit.reshape(inp.shape)
            is_out_t, outs, dys = _jacfwd_jvp_single(
                func, inputs, tuple(tangents), preserve_inner_graph
            )
            if outputs_ref is None:
                is_outputs_tuple = is_out_t
                outputs_ref = outs
                columns = [[[] for _ in inputs] for _ in outs]
            for i, dy in enumerate(dys):
                columns[i][j].append(dy)

    jacobian_res = []
    for i, out in enumerate(outputs_ref):
        row_blocks = []
        for j, inp in enumerate(inputs):
            target_shape = tuple(out.shape) + tuple(inp.shape)
            cols = columns[i][j]
            if not cols:
                block = torch_ns.zeros(target_shape, dtype=out.dtype, device=out.device)
            else:
                block = torch_ns.stack(cols, dim=-1).reshape(target_shape)
            row_blocks.append(block)
        jacobian_res.append(tuple(row_blocks))
    return _tuple_postprocess(tuple(jacobian_res), (is_outputs_tuple, is_inputs_tuple))


def _jacobian_impl(
    func,
    inputs,
    create_graph=False,
    strict=False,
    vectorize=False,
    strategy="reverse-mode",
    *,
    preserve_inner_graph=False,
):
    _reject_strict("torch.autograd.functional.jacobian", strict)
    assert strategy in ("forward-mode", "reverse-mode"), (
        'Expected strategy to be either "forward-mode" or "reverse-mode". Hint: If your '
        'function has more outputs than inputs, "forward-mode" tends to be more performant. '
        'Otherwise, prefer to use "reverse-mode".'
    )
    if strategy == "forward-mode":
        if create_graph:
            raise NotImplementedError(
                "torch.autograd.functional.jacobian: `create_graph=True` and "
                '`strategy="forward-mode"` are not supported together (yet). '
                'Please either set `create_graph=False` or `strategy="reverse-mode"`.'
            )
        if not vectorize:
            raise NotImplementedError(
                "Computing Jacobian using forward-AD or forward-over-reverse Hessian is"
                "only implemented for `vectorize=True`."
            )
        return _jacfwd(
            func, inputs, strict, vectorize, preserve_inner_graph=preserve_inner_graph
        )

    torch_ns = _torch_ns()
    with jt.enable_grad():
        is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "jacobian")
        inputs = _grad_preprocess(inputs, create_graph=create_graph, need_graph=True)

        outputs = func(*inputs)
        is_outputs_tuple, outputs = _as_tuple(
            outputs, "outputs of the user-provided function", "jacobian"
        )

        jacobian_res = ()
        for out in outputs:
            if bool(out.requires_grad) and out.is_complex():
                raise RuntimeError("grad can be implicitly created only for real scalar outputs")
            out_numel = int(out.numel())
            if out_numel == 0:
                raise RuntimeError("stack expects a non-empty TensorList")
            rows = tuple([] for _ in inputs)
            flat = out.reshape(-1)
            for j in range(out_numel):
                vj = _autograd_grad(
                    (flat[j],), inputs, create_graph=create_graph, retain_graph=True
                )
                for rows_el, vj_el, inp_el in zip(rows, vj, inputs):
                    if vj_el is None:
                        z = torch_ns.zeros_like(inp_el)
                        z.stop_grad()
                        rows_el.append(z)
                    else:
                        rows_el.append(vj_el.reshape(inp_el.shape))
            blocks = tuple(
                torch_ns.stack(rows_el, dim=0).reshape(tuple(out.shape) + tuple(inp_el.shape))
                for rows_el, inp_el in zip(rows, inputs)
            )
            jacobian_res += (blocks,)

        jacobian_res = _grad_postprocess(jacobian_res, create_graph)
        return _tuple_postprocess(jacobian_res, (is_outputs_tuple, is_inputs_tuple))


def jacobian(func, inputs, create_graph=False, strict=False, vectorize=False, strategy="reverse-mode"):
    """Compute the Jacobian of ``func`` with respect to ``inputs``."""
    return _jacobian_impl(
        func,
        inputs,
        create_graph=create_graph,
        strict=strict,
        vectorize=vectorize,
        strategy=strategy,
    )


def hessian(
    func,
    inputs,
    create_graph=False,
    strict=False,
    vectorize=False,
    outer_jacobian_strategy="reverse-mode",
):
    """Compute the Hessian of scalar-valued ``func`` with respect to ``inputs``."""
    _reject_strict("torch.autograd.functional.hessian", strict)
    is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "hessian")
    assert outer_jacobian_strategy in ("forward-mode", "reverse-mode"), (
        'Expected strategy to be either "forward-mode" or "reverse-mode".'
    )
    for inp in inputs:
        if not _is_diff_dtype(inp):
            raise RuntimeError(
                "only Tensors of floating point dtype can require gradients"
            )

    def ensure_single_output_function(*inp):
        out = func(*inp)
        is_out_tuple, t_out = _as_tuple(out, "outputs of the user-provided function", "hessian")
        if is_out_tuple or not isinstance(out, jt.Var):
            raise RuntimeError("The function given to hessian should return a single Tensor")
        if int(out.numel()) != 1:
            raise RuntimeError(
                "The Tensor returned by the function given to hessian should contain a single element"
            )
        return out.squeeze()

    def jac_func(*inp):
        return jacobian(ensure_single_output_function, inp, create_graph=True)

    res = _jacobian_impl(
        jac_func,
        inputs,
        create_graph=create_graph,
        strict=strict,
        vectorize=vectorize,
        strategy=outer_jacobian_strategy,
        preserve_inner_graph=(outer_jacobian_strategy == "forward-mode"),
    )
    return _tuple_postprocess(res, (is_inputs_tuple, is_inputs_tuple))


def _hv_product(api_name, func, inputs, v=None, create_graph=False, strict=False):
    _reject_strict(f"torch.autograd.functional.{api_name}", strict)
    torch_ns = _torch_ns()
    with jt.enable_grad():
        is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", api_name)
        inputs = _grad_preprocess(inputs, create_graph=create_graph, need_graph=True)

        if v is not None:
            _, v = _as_tuple(v, "v", api_name)
            v = _grad_preprocess(v, create_graph=create_graph, need_graph=False)
            _validate_v(v, inputs, is_inputs_tuple)
        else:
            if len(inputs) != 1 or int(inputs[0].numel()) != 1:
                raise RuntimeError(
                    "The vector v can only be None if the input to the user-provided "
                    "function is a single Tensor with a single element."
                )
            v = (torch_ns.ones_like(inputs[0]),)

        outputs = func(*inputs)
        is_outputs_tuple, outputs = _as_tuple(
            outputs, "outputs of the user-provided function", api_name
        )
        if is_outputs_tuple or len(outputs) != 1 or int(outputs[0].numel()) != 1:
            raise RuntimeError(
                f"The function given to {api_name} should return a single Tensor with a single element"
            )
        grad1 = _autograd_grad(outputs, inputs, create_graph=True)
        grad1 = _fill_in_zeros(grad1, inputs)
        dots = [(g * vi).sum() for g, vi in zip(grad1, v) if g is not None]
        if dots:
            dot = dots[0]
            for term in dots[1:]:
                dot = dot + term
            res = _autograd_grad((dot,), inputs, create_graph=create_graph)
        else:
            res = (None,) * len(inputs)
        res = _fill_in_zeros(res, inputs)

    outputs = _grad_postprocess(outputs, create_graph)
    res = _grad_postprocess(res, create_graph)
    return _tuple_postprocess(outputs, is_outputs_tuple), _tuple_postprocess(
        res, is_inputs_tuple
    )


def hvp(func, inputs, v=None, create_graph=False, strict=False):
    """Compute the dot product between a vector ``v`` and the Hessian of a scalar function."""
    return _hv_product("hvp", func, inputs, v=v, create_graph=create_graph, strict=strict)


def vhp(func, inputs, v=None, create_graph=False, strict=False):
    """Compute the dot product between a vector ``v`` and the Hessian of a scalar function."""
    return _hv_product("vhp", func, inputs, v=v, create_graph=create_graph, strict=strict)
