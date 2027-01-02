"""Functional automatic-differentiation operations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

# Reference: PyTorch torch/autograd/functional.py at commit 8ea5b572.
import jittor as jt

__all__ = ["jvp", "vjp", "jacobian", "hessian"]

from .._arg_policy import unsupported as _unsupported_arg

_STRICT_CONSEQUENCE = (
    "jittor's jt.grad returns a zero-filled Var for an input the output does "
    "not depend on, never None, so the independence check strict mode exists "
    "for cannot fire and strict=True would silently behave exactly like "
    "strict=False"
)


def _reject_strict(api, strict):
    """``strict=True`` cannot be honoured here, so say so instead of pretending.

    torch's strict mode raises when the output turns out to be independent of
    some input. Both branches that would raise that here key off ``grads_i is
    None``, and ``_autograd_grad`` gets its grads from ``jt.grad``, which
    returns a **zero Var** for an unrelated input (it even logs "doesn't have
    gradient. It will be set to zero"). So the branch was unreachable and
    ``strict=True`` returned byte-identical results to ``strict=False`` --
    a switch the caller believes turned a check on, which checked nothing.

    This is ``unsupported`` rather than ``ignored`` because the caller acts on
    the answer: they asked to be told about an unexpected independence and were
    told nothing, so they conclude their function depends on every input when
    it may not.
    """
    if strict:
        _unsupported_arg(api, "strict", True, _STRICT_CONSEQUENCE)

# Utility functions
def _is_native_complex(x):
    from ..vmap import BatchedVar

    # A native complex64/complex128 jt.Var (the new first-class complex dtype), as
    # opposed to the legacy jt.nn.ComplexNumber real/imag-pair simulation (not a Var).
    return isinstance(x, (jt.Var, BatchedVar)) and "complex" in _jittor_dtype_name(x.dtype)


def _zeros_seed_like(out):
    # A grad-output seed full of zeros matching `out`. Used by jvp where the value of
    # the seed is irrelevant (the backward is linear in it) but it must be finite and
    # the right kind/shape. Polymorphic over native complex64, ComplexNumber and Vars.
    # The second backward differentiates with respect to this seed. In
    # particular a constant broadcast (e.g. float64 zeros) may be stopped.
    if isinstance(out, jt.nn.ComplexNumber):
        return jt.nn.ComplexNumber(jt.zeros_like(out.value).start_grad(), is_concat_value=True)
    seed = jt.zeros_like(out)
    return seed.start_grad() if out.dtype.is_float() or _is_native_complex(out) else seed


def _as_tuple_nocheck(x):
    if isinstance(x, tuple):
        return x
    elif isinstance(x, list):
        return tuple(x)
    else:
        return (x,)

def _as_tuple(inp, arg_name=None, fn_name=None):
    from ..vmap import BatchedVar

    # Ensures that inp is a tuple of Tensors
    # Returns whether or not the original inp was a tuple and the tupled version of the input
    if arg_name is None and fn_name is None:
        return _as_tuple_nocheck(inp)

    is_inp_tuple = True
    if not isinstance(inp, tuple):
        inp = (inp,)
        is_inp_tuple = False

    for i, el in enumerate(inp):
        if not isinstance(el, (jt.Var, jt.nn.ComplexNumber, BatchedVar)):
            if is_inp_tuple:
                raise TypeError(
                    f"The {arg_name} given to {fn_name} must be either a Tensor or a tuple of Tensors but the"
                    f" value at index {i} has type {type(el)}."
                )
            else:
                raise TypeError(
                    f"The {arg_name} given to {fn_name} must be either a Tensor or a tuple of Tensors but the"
                    f" given {arg_name} has type {type(el)}."
                )

    return is_inp_tuple, inp


def _tuple_postprocess(res, to_unpack):
    # Unpacks a potentially nested tuple of Tensors
    # to_unpack should be a single boolean or a tuple of two booleans.
    # It is used to:
    # - invert _as_tuple when res should match the inp given to _as_tuple
    # - optionally remove nesting of two tuples created by multiple calls to _as_tuple
    if isinstance(to_unpack, tuple):
        if len(to_unpack) != 2:
            raise ValueError("autograd: to_unpack tuple must contain two flags")
        if not to_unpack[1]:
            res = tuple(el[0] for el in res)
        if not to_unpack[0]:
            res = res[0]
    else:
        if not to_unpack:
            res = res[0]
    return res


def _grad_preprocess(inputs, create_graph, need_graph):
    # Preprocess the inputs to make sure they require gradient
    # inputs is a tuple of Tensors to preprocess
    # create_graph specifies if the user wants gradients to flow back to the Tensors in inputs
    # need_graph specifies if we internally want gradients to flow back to the Tensors in res
    # Note that we *always* create a new Tensor object to be able to see the difference between
    # inputs given as arguments and the same Tensors automatically captured by the user function.
    # Check this issue for more details on how that can happen: https://github.com/pytorch/pytorch/issues/32576
    res = []
    for inp in inputs:
        if create_graph and inp.requires_grad:
            # Create at least a new Tensor object in a differentiable way
            # Use .reshae() to get a shallow copy
            res.append(inp.reshape(inp.shape))
        else:
            if need_graph:
                ninp = inp.detach().start_grad()
            else:
                ninp = inp.detach().stop_grad()
            res.append(ninp)
    return tuple(res)


def _grad_postprocess(inputs, create_graph):
    from ..vmap import BatchedVar

    # Postprocess the generated Tensors to avoid returning Tensors with history when the user did not
    # request it.
    if isinstance(inputs[0], (jt.Var, jt.nn.ComplexNumber, BatchedVar)):
        if not create_graph:
            return tuple(inp.detach() for inp in inputs)
        else:
            return inputs
    else:
        return tuple(_grad_postprocess(inp, create_graph) for inp in inputs)


def _validate_v(v, other, is_other_tuple):
    # This assumes that other is the correct shape, and v should match
    # Both are assumed to be tuples of Tensors
    if len(other) != len(v):
        if is_other_tuple:
            raise RuntimeError(
                f"v is a tuple of invalid length: should be {len(other)} but got {len(v)}."
            )
        else:
            raise RuntimeError("The given v should contain a single Tensor.")

    for idx, (el_v, el_other) in enumerate(zip(v, other)):
        if el_v.shape != el_other.shape:
            prepend = ""
            if is_other_tuple:
                prepend = f"Entry {idx} in "
            raise RuntimeError(
                f"{prepend}v has invalid size: should be {el_other.shape} but got {el_v.shape}."
            )


def _check_requires_grad(inputs, input_type, strict):
    # Used to make all the necessary checks to raise nice errors in strict mode.
    if not strict:
        return

    if input_type not in ["outputs", "grad_inputs", "jacobian", "hessian"]:
        raise RuntimeError("Invalid input_type to _check_requires_grad")
    for i, inp in enumerate(inputs):
        if inp is None:
            # This can only be reached for grad_inputs.
            raise RuntimeError(
                f"The output of the user-provided function is independent of input {i}."
                " This is not allowed in strict mode."
            )
        if not inp.requires_grad:
            if input_type == "hessian":
                raise RuntimeError(
                    f"The hessian of the user-provided function with respect to input {i}"
                    " is independent of the input. This is not allowed in strict mode."
                    " You should ensure that your function is thrice differentiable and that"
                    " the hessian depends on the inputs."
                )
            elif input_type == "jacobian":
                raise RuntimeError(
                    "While computing the hessian, found that the jacobian of the user-provided"
                    f" function with respect to input {i} is independent of the input. This is not"
                    " allowed in strict mode. You should ensure that your function is twice"
                    " differentiable and that the jacobian depends on the inputs (this would be"
                    " violated by a linear function for example)."
                )
            elif input_type == "grad_inputs":
                raise RuntimeError(
                    f"The gradient with respect to input {i} is independent of the inputs of the"
                    " user-provided function. This is not allowed in strict mode."
                )
            else:
                raise RuntimeError(
                    f"Output {i} of the user-provided function does not require gradients."
                    " The outputs must be computed in a differentiable manner from the input"
                    " when running in strict mode."
                )


def _autograd_grad(
    outputs,
    inputs,
    grad_outputs=None,
    create_graph=True,
    retain_graph=None,
):
    # Version of grad that accepts `None` in outputs and do not compute gradients for them.
    # This has the extra constraint that inputs has to be a tuple
    if not isinstance(outputs, tuple):
        raise TypeError("autograd.grad: outputs must be a tuple")
    if grad_outputs is None:
        grad_outputs = (None,) * len(outputs)
    if not isinstance(grad_outputs, tuple):
        raise TypeError("autograd.grad: grad_outputs must be a tuple")
    if len(outputs) != len(grad_outputs):
        raise ValueError("autograd.grad: outputs and grad_outputs must have equal length")

    new_outputs = ()
    new_grad_outputs = ()
    for out, grad_out in zip(outputs, grad_outputs):
        if out is not None and out.requires_grad:
            new_outputs += (out,)
            new_grad_outputs += (grad_out,)

    if len(new_outputs) == 0:
        # No differentiable output, we don't need to call the autograd engine
        return (None,) * len(inputs)
    else:
        acc_loss = None
        # ``new_grad_outputs`` -- not ``grad_outputs``: outputs that are None or
        # do not require grad were dropped above, so pairing the survivors with
        # the *unfiltered* seeds shifts every seed onto the wrong output (and
        # silently discards the trailing ones, because zip stops at the shorter).
        for new_output, grad_output in zip(new_outputs, new_grad_outputs):
            if isinstance(new_output, jt.nn.ComplexNumber):
                # Legacy ComplexNumber: the value is a real [..., 2] (real, imag) stack,
                # so the real-valued seeded loss is just <out.value, grad.value>.
                if grad_output is not None:
                    loss = (new_output.value * grad_output.value).sum()
                else:
                    loss = new_output.value.sum()
            elif _is_native_complex(new_output):
                # Native complex64 Var: jt.grad needs a *real* loss (a complex sum
                # would raise "Loss should be float"). Build the same real seeded loss
                # the ComplexNumber path uses: Re(<out, grad>) over the (real, imag) pair,
                # i.e. sum(out.real*g.real + out.imag*g.imag). This yields, for a real
                # downstream scalar, exactly torch's conjugate (Wirtinger) input grad.
                if grad_output is not None:
                    loss = (new_output.real * grad_output.real
                            + new_output.imag * grad_output.imag).sum()
                else:
                    # grad_output == 1 (+0j): only reachable for a single-element output.
                    loss = new_output.real.sum()
            else:
                if grad_output is not None:
                    new_output = new_output * grad_output
                loss = new_output.sum()
            if acc_loss is None:
                acc_loss = loss
            else:
                acc_loss += loss

        complex_inds = []
        var_inputs = []
        for idx, inp in enumerate(inputs):
            if isinstance(inp, jt.nn.ComplexNumber):
                # ComplexNumber is not a Var: differentiate its real [..., 2] value and
                # re-wrap the grad afterwards.
                var_inputs.append(inp.value)
                complex_inds.append(idx)
            else:
                # Native complex64 Vars are first-class differentiable Vars: jt.grad
                # returns a complex64 grad directly, so they flow through untouched.
                var_inputs.append(inp)

        if retain_graph is None:
            retain_graph = create_graph
        grads = jt.grad(acc_loss, var_inputs, retain_graph=retain_graph)
        for complex_ind in complex_inds:
            grads[complex_ind] = jt.nn.ComplexNumber(grads[complex_ind], is_concat_value=True)
        return tuple(grads)


def _fill_in_zeros(grads, refs, strict, create_graph, stage):
    # Used to detect None in the grads and depending on the flags, either replace them
    # with Tensors full of 0s of the appropriate size based on the refs or raise an error.
    # strict and create graph allow us to detect when it is appropriate to raise an error
    # stage gives us information of which backward call we consider to give good error message
    if stage not in ["back", "back_trick", "double_back", "double_back_trick"]:
        raise RuntimeError(f"Invalid stage argument '{stage}' to _fill_in_zeros")

    res = ()
    for i, grads_i in enumerate(grads):
        if grads_i is None:
            if strict:
                if stage == "back":
                    raise RuntimeError(
                        "The output of the user-provided function is independent of "
                        f"input {i}. This is not allowed in strict mode."
                    )
                elif stage == "back_trick":
                    raise RuntimeError(
                        f"The gradient with respect to the input is independent of entry {i}"
                        " in the grad_outputs when using the double backward trick to compute"
                        " forward mode gradients. This is not allowed in strict mode."
                    )
                elif stage == "double_back":
                    raise RuntimeError(
                        "The jacobian of the user-provided function is independent of "
                        f"input {i}. This is not allowed in strict mode."
                    )
                else:
                    raise RuntimeError(
                        "The hessian of the user-provided function is independent of "
                        f"entry {i} in the grad_jacobian. This is not allowed in strict "
                        "mode as it prevents from using the double backward trick to "
                        "replace forward mode AD."
                    )

            refs_i = refs[i]
            if isinstance(refs_i, jt.nn.ComplexNumber):
                grads_i = jt.nn.ComplexNumber(jt.zeros_like(refs_i.value), is_concat_value=True)
            else:
                grads_i = jt.zeros_like(refs_i)
        else:
            if strict and create_graph and not grads_i.requires_grad:
                if "double" not in stage:
                    raise RuntimeError(
                        "The jacobian of the user-provided function is independent of "
                        f"input {i}. This is not allowed in strict mode when create_graph=True."
                    )
                else:
                    raise RuntimeError(
                        "The hessian of the user-provided function is independent of "
                        f"input {i}. This is not allowed in strict mode when create_graph=True."
                    )

        res += (grads_i,)

    return res


# Public API

def vjp(func, inputs, v=None, create_graph=False, strict=False):
    r"""Compute the dot product between a vector ``v`` and the Jacobian of the given function at the point given by the inputs.

    Args:
        func (function): a Python function that takes Tensor inputs and returns
            a tuple of Tensors or a Tensor.
        inputs (tuple of Tensors or Tensor): inputs to the function ``func``.
        v (tuple of Tensors or Tensor): The vector for which the vector
            Jacobian product is computed.  Must be the same size as the output
            of ``func``. This argument is optional when the output of ``func``
            contains a single element and (if it is not provided) will be set
            as a Tensor containing a single ``1``.
        create_graph (bool, optional): If ``True``, both the output and result
            will be computed in a differentiable way. Note that when ``strict``
            is ``False``, the result can not require gradients or be
            disconnected from the inputs.  Defaults to ``False``.
        strict (bool, optional): If ``True``, an error will be raised when we
            detect that there exists an input such that all the outputs are
            independent of it. If ``False``, we return a Tensor of zeros as the
            vjp for said inputs, which is the expected mathematical value.
            Defaults to ``False``.

    Returns:
        output (tuple): tuple with:
            func_output (tuple of Tensors or Tensor): output of ``func(inputs)``

            vjp (tuple of Tensors or Tensor): result of the dot product with
            the same shape as the inputs.
    """
    _reject_strict("jittor.autograd.functional.vjp", strict)
    with jt.enable_grad():
        is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "vjp")
        inputs = _grad_preprocess(inputs, create_graph=create_graph, need_graph=True)

        outputs = func(*inputs)
        is_outputs_tuple, outputs = _as_tuple(
            outputs, "outputs of the user-provided function", "vjp"
        )
        _check_requires_grad(outputs, "outputs", strict=strict)

        if v is not None:
            _, v = _as_tuple(v, "v", "vjp")
            v = _grad_preprocess(v, create_graph=create_graph, need_graph=False)
            _validate_v(v, outputs, is_outputs_tuple)
        else:
            if len(outputs) != 1 or outputs[0].numel() != 1:
                raise RuntimeError(
                    "The vector v can only be None if the "
                    "user-provided function returns "
                    "a single Tensor with a single element."
                )

    with jt.enable_grad():
        grad_res = _autograd_grad(outputs, inputs, v, create_graph=create_graph)
        vjp = _fill_in_zeros(grad_res, inputs, strict, create_graph, "back")

    # Cleanup objects and return them to the user
    outputs = _grad_postprocess(outputs, create_graph)
    vjp = _grad_postprocess(vjp, create_graph)

    return _tuple_postprocess(outputs, is_outputs_tuple), _tuple_postprocess(
        vjp, is_inputs_tuple
    )


def jvp(func, inputs, v=None, create_graph=False, strict=False):
    r"""Compute the dot product between the Jacobian of the given function at the point given by the inputs and a vector ``v``.

    Args:
        func (function): a Python function that takes Tensor inputs and returns
            a tuple of Tensors or a Tensor.
        inputs (tuple of Tensors or Tensor): inputs to the function ``func``.
        v (tuple of Tensors or Tensor): The vector for which the Jacobian
            vector product is computed. Must be the same size as the input of
            ``func``. This argument is optional when the input to ``func``
            contains a single element and (if it is not provided) will be set
            as a Tensor containing a single ``1``.
        create_graph (bool, optional): If ``True``, both the output and result
            will be computed in a differentiable way. Note that when ``strict``
            is ``False``, the result can not require gradients or be
            disconnected from the inputs.  Defaults to ``False``.
        strict (bool, optional): If ``True``, an error will be raised when we
            detect that there exists an input such that all the outputs are
            independent of it. If ``False``, we return a Tensor of zeros as the
            jvp for said inputs, which is the expected mathematical value.
            Defaults to ``False``.

    Returns:
        output (tuple): tuple with:
            func_output (tuple of Tensors or Tensor): output of ``func(inputs)``

            jvp (tuple of Tensors or Tensor): result of the dot product with
            the same shape as the output.

    """
    _reject_strict("jittor.autograd.functional.jvp", strict)
    with jt.enable_grad():
        is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "jvp")
        inputs = _grad_preprocess(inputs, create_graph=create_graph, need_graph=True)

        if v is not None:
            _, v = _as_tuple(v, "v", "jvp")
            v = _grad_preprocess(v, create_graph=create_graph, need_graph=False)
            _validate_v(v, inputs, is_inputs_tuple)
        else:
            if len(inputs) != 1 or inputs[0].numel() != 1:
                raise RuntimeError(
                    "The vector v can only be None if the input to "
                    "the user-provided function is a single Tensor "
                    "with a single element."
                )

        outputs = func(*inputs)
        is_outputs_tuple, outputs = _as_tuple(
            outputs, "outputs of the user-provided function", "jvp"
        )
        _check_requires_grad(outputs, "outputs", strict=strict)

        # The double-backward trick also works for native complex64 operators
        # whose backward is differentiable. Individual opaque callbacks still
        # need their own higher-order implementation; do not reject the dtype.
        # The backward is linear so the value of grad_outputs is not important as
        # it won't appear in the double backward graph. We only need to ensure that
        # it does not contain inf or nan.
        grad_outputs = tuple(_zeros_seed_like(out) for out in outputs)

        grad_inputs = _autograd_grad(outputs, inputs, grad_outputs=grad_outputs, create_graph=True)
        _check_requires_grad(grad_inputs, "grad_inputs", strict=strict)

        # The second backward must also record the seeded loss when the
        # caller is in no_grad. create_graph only controls the result graph.
        # Integer seeds cannot be targets of jt.grad, so restore their slots
        # after differentiating the other seeds.
        seeds = tuple(seed for seed in grad_outputs if seed.requires_grad)
        grads = iter(_autograd_grad(grad_inputs, seeds, v, create_graph=create_graph))
        grad_res = tuple(next(grads) if seed.requires_grad else None for seed in grad_outputs)
        jvp = _fill_in_zeros(grad_res, outputs, strict, create_graph, "back_trick")

    # Cleanup objects and return them to the user
    outputs = _grad_postprocess(outputs, create_graph)
    jvp = _grad_postprocess(jvp, create_graph)

    return _tuple_postprocess(outputs, is_outputs_tuple), _tuple_postprocess(
        jvp, is_outputs_tuple
    )


def _jacobian_layout(parts, out, inp, *, forward=False):
    """Stack rows or columns into the ``out.shape + inp.shape`` layout."""
    shape = tuple(out.shape) + tuple(inp.shape)
    if not parts or parts[0].numel() == 0:
        # An empty block has no rows or no columns. Use the input for
        # reverse-mode placement and dtype, and the output for forward mode.
        return (out if forward else inp).new_zeros(shape)
    return jt.stack(parts, dim=-1 if forward else 0).reshape(shape)


def _unit_tangent(other, index):
    tangent = jt.zeros_like(other).reshape(-1)
    tangent[index] = 1
    return tangent.reshape(other.shape)


def _jacfwd(func, inputs, strict, vectorize):
    # Forward mode as one jvp per input element. torch batches these with vmap
    # when ``vectorize=True``; the columns, and therefore the result, are the same.
    is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "jacobian")
    with jt.enable_grad():
        outputs = func(*_grad_preprocess(inputs, create_graph=False, need_graph=True))
    is_outputs_tuple, outputs = _as_tuple(outputs, "outputs of the user-provided function", "jacobian")
    # columns[i][j]: d outputs[i] / d inputs[j], one flattened column per input element.
    columns = [[[] for _ in inputs] for _ in outputs]
    for j, inp in enumerate(inputs):
        for k in range(inp.numel()):
            tangent = tuple(
                _unit_tangent(other, k)
                if index == j else jt.zeros_like(other)
                for index, other in enumerate(inputs))
            _, jvp_out = jvp(func, inputs, tangent, create_graph=False, strict=strict)
            for i, value in enumerate(_as_tuple_nocheck(jvp_out)):
                columns[i][j].append(value)
    jacobian_res = tuple(
        tuple(_jacobian_layout(columns[i][j], out, inp, forward=True)
              for j, inp in enumerate(inputs))
        for i, out in enumerate(outputs))
    jacobian_res = _grad_postprocess(jacobian_res, False)
    return _tuple_postprocess(jacobian_res, (is_outputs_tuple, is_inputs_tuple))


def jacobian(func, inputs, create_graph=False, strict=False, vectorize=False, strategy="reverse-mode"):
    r"""Compute the Jacobian of a given function.

    Args:
        func (function): a Python function that takes Tensor inputs and returns
            a tuple of Tensors or a Tensor.
        inputs (tuple of Tensors or Tensor): inputs to the function ``func``.
        create_graph (bool, optional): If ``True``, the Jacobian will be
            computed in a differentiable manner.
        strict (bool, optional): unsupported here; see ``vjp``.
        vectorize (bool, optional): torch computes the rows with ``vmap`` when
            ``True``. The rows are computed one by one here; the values are the
            same either way.
        strategy (str, optional): ``"reverse-mode"`` (one vjp per output
            element) or ``"forward-mode"`` (one jvp per input element). As in
            torch, forward mode requires ``vectorize=True`` and does not
            support ``create_graph``.

    Returns:
        Jacobian (Tensor or nested tuple of Tensors): ``Jacobian[i][j]`` has
        shape ``outputs[i].shape + inputs[j].shape``, unpacked like torch when
        the inputs or outputs are single Tensors.
    """
    _reject_strict("jittor.autograd.functional.jacobian", strict)
    if strategy not in ("forward-mode", "reverse-mode"):
        raise ValueError(
            'Expected strategy to be either "forward-mode" or "reverse-mode". Hint: If your '
            'function has more outputs than inputs, "forward-mode" tends to be more performant. '
            'Otherwise, prefer to use "reverse-mode".')
    if strategy == "forward-mode":
        if create_graph:
            raise NotImplementedError(
                "torch.autograd.functional.jacobian: `create_graph=True` and `strategy=\"forward-mode\"` "
                "are not supported together (yet). Please either set `create_graph=False` or "
                "`strategy=\"reverse-mode\"`.")
        if not vectorize:
            raise NotImplementedError(
                "Computing Jacobian using forward-AD or forward-over-reverse Hessian is"
                "only implemented for `vectorize=True`.")
        return _jacfwd(func, inputs, strict, vectorize)

    with jt.enable_grad():
        is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "jacobian")
        inputs = _grad_preprocess(inputs, create_graph=create_graph, need_graph=True)

        outputs = func(*inputs)
        is_outputs_tuple, outputs = _as_tuple(
            outputs, "outputs of the user-provided function", "jacobian"
        )
        _check_requires_grad(outputs, "outputs", strict=strict)

        jacobian_res = ()
        for out in outputs:
            if out.requires_grad and (_is_native_complex(out) or isinstance(out, jt.nn.ComplexNumber)):
                # torch.autograd.grad seeds each element with an implicit 1,
                # which it only does for real outputs. An output without a
                # graph is skipped before seeding, so its rows are zeros.
                raise RuntimeError("grad can be implicitly created only for real scalar outputs")
            rows = tuple([] for _ in inputs)
            flat = out.reshape(-1)
            for j in range(out.numel()):
                # Retain the graph: every row backpropagates through it again.
                vj = _autograd_grad((flat[j],), inputs, create_graph=create_graph, retain_graph=True)
                for rows_el, vj_el, inp_el in zip(rows, vj, inputs):
                    rows_el.append(jt.zeros_like(inp_el) if vj_el is None else vj_el.reshape(inp_el.shape))
            jacobian_res += (tuple(_jacobian_layout(rows_el, out, inp_el)
                                   for rows_el, inp_el in zip(rows, inputs)),)

        jacobian_res = _grad_postprocess(jacobian_res, create_graph)

        return _tuple_postprocess(jacobian_res, (is_outputs_tuple, is_inputs_tuple))


def hessian(func, inputs, create_graph=False, strict=False, vectorize=False,
            outer_jacobian_strategy="reverse-mode"):
    r"""Compute the Hessian of a given scalar function.

    Args:
        func (function): a Python function that takes Tensor inputs and returns
            a Tensor with a single element.
        inputs (tuple of Tensors or Tensor): inputs to the function ``func``.
        create_graph (bool, optional): If ``True``, the Hessian will be
            computed in a differentiable manner.
        strict (bool, optional): unsupported here; see ``vjp``.
        vectorize (bool, optional): see ``jacobian``; the values are the same.
        outer_jacobian_strategy (str, optional): strategy of the outer
            ``jacobian`` (the inner one is always reverse mode), as in torch.

    Returns:
        Hessian (Tensor or a tuple of tuple of Tensors): ``Hessian[i][j]`` has
        shape ``inputs[i].shape + inputs[j].shape``.
    """
    _reject_strict("jittor.autograd.functional.hessian", strict)
    is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "hessian")
    if outer_jacobian_strategy not in ("forward-mode", "reverse-mode"):
        raise ValueError('Expected strategy to be either "forward-mode" or "reverse-mode".')

    def ensure_single_output_function(*inp):
        out = func(*inp)
        is_out_tuple, t_out = _as_tuple(out, "outputs of the user-provided function", "hessian")
        _check_requires_grad(t_out, "outputs", strict=strict)
        if is_out_tuple or not isinstance(out, jt.Var):
            raise RuntimeError("The function given to hessian should return a single Tensor")
        if out.numel() != 1:
            raise RuntimeError(
                "The Tensor returned by the function given to hessian should contain a single element")
        return out.squeeze()

    def jac_func(*inp):
        jac = jacobian(ensure_single_output_function, inp, create_graph=True)
        _check_requires_grad(jac, "jacobian", strict=strict)
        return jac

    res = jacobian(jac_func, inputs, create_graph=create_graph, strict=strict,
                   vectorize=vectorize, strategy=outer_jacobian_strategy)
    return _tuple_postprocess(res, (is_inputs_tuple, is_inputs_tuple))


def hvp(func, inputs, v=None, create_graph=False, strict=False):
    r"""Compute the dot product between a vector ``v`` and the Hessian of a scalar function."""
    _reject_strict("jittor.autograd.functional.hvp", strict)
    with jt.enable_grad():
        is_inputs_tuple, inputs = _as_tuple(inputs, "inputs", "hvp")
        inputs = _grad_preprocess(inputs, create_graph=create_graph, need_graph=True)

        if v is not None:
            _, v = _as_tuple(v, "v", "hvp")
            v = _grad_preprocess(v, create_graph=create_graph, need_graph=False)
            _validate_v(v, inputs, is_inputs_tuple)
        else:
            if len(inputs) != 1 or inputs[0].numel() != 1:
                raise RuntimeError(
                    "The vector v can only be None if the input to the user-provided "
                    "function is a single Tensor with a single element."
                )
            v = (jt.ones_like(inputs[0]),)

        outputs = func(*inputs)
        is_outputs_tuple, outputs = _as_tuple(
            outputs, "outputs of the user-provided function", "hvp"
        )
        _check_requires_grad(outputs, "outputs", strict=strict)
        if is_outputs_tuple or len(outputs) != 1 or outputs[0].numel() != 1:
            raise RuntimeError(
                "The function given to hvp should return a single Tensor with a single element"
            )
        grad1 = _autograd_grad(outputs, inputs, create_graph=True)
        grad1 = _fill_in_zeros(grad1, inputs, strict, True, "back")
        dots = [
            (g * vi).sum()
            for g, vi in zip(grad1, v)
            if g is not None
        ]
        if dots:
            dot = dots[0]
            for term in dots[1:]:
                dot = dot + term
            hvp_res = _autograd_grad((dot,), inputs, create_graph=create_graph)
        else:
            hvp_res = tuple(None for _ in inputs)
        hvp_res = _fill_in_zeros(hvp_res, inputs, strict, create_graph, "back")

    outputs = _grad_postprocess(outputs, create_graph)
    hvp_res = _grad_postprocess(hvp_res, create_graph)
    return _tuple_postprocess(outputs, is_outputs_tuple), _tuple_postprocess(
        hvp_res, is_inputs_tuple
    )
