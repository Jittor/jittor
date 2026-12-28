"""Check analytical gradients against finite differences."""
import numpy as np

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name


def _gradcheck_outputs(value):
    if isinstance(value, jt.Var):
        return [value]
    if isinstance(value, (tuple, list)) and value and all(
            isinstance(item, jt.Var) for item in value):
        return list(value)
    raise TypeError("gradcheck expects func to return a Tensor or a tuple of Tensors")


def _gradcheck_numpy(tensor):
    return np.array(tensor.detach().numpy(), dtype=np.float64, copy=True)


def _gradcheck_real_vector(tensor):
    arr = np.asarray(tensor.detach().numpy())
    if np.iscomplexobj(arr):
        return np.concatenate([
            np.array(arr.real, dtype=np.float64, copy=True).reshape(-1),
            np.array(arr.imag, dtype=np.float64, copy=True).reshape(-1),
        ])
    return np.array(arr, dtype=np.float64, copy=True).reshape(-1)


def _gradcheck_var(array, like):
    from .frontend import tensor_frontend
    name = _jittor_dtype_name(like.dtype)
    with tensor_frontend(type(like), device=like.device):
        out = jt.array(array, dtype=name)
        return out if _jittor_dtype_name(out.dtype) == name else out.cast(name)


def _gradcheck_perturbed(inputs, positions, column, element, delta):
    perturbed = list(inputs)
    position = positions[column]
    array = _gradcheck_numpy(inputs[position])
    array.reshape(-1)[element] += delta
    perturbed[position] = _gradcheck_var(array, inputs[position])
    return tuple(perturbed)


def _gradcheck_evaluate(func, inputs, checked_indices=None):
    with jt.no_grad():
        all_outputs = _gradcheck_outputs(func(*inputs))
    selected = all_outputs if checked_indices is None else [all_outputs[i] for i in checked_indices]
    if not selected:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate([_gradcheck_real_vector(item) for item in selected])


def _gradcheck_unit_weights(part):
    from jittor._core.var import device_scope_like
    numel = int(part.numel())
    dt = _jittor_dtype_name(part.dtype)
    with device_scope_like(part):
        if numel == 1:
            return [jt.ones(part.shape, dt)]
        weights = []
        for flat_index in range(numel):
            flat = jt.zeros(numel, dtype=dt)
            flat[flat_index] = 1.0
            weights.append(flat.reshape(tuple(part.shape)))
        return weights


def gradcheck(func, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, raise_exception=True,
              check_undefined_grad=True, nondet_tol=0.0, check_grad_dtypes=False,
              check_batched_grad=False, check_forward_ad=False, check_backward_ad=True,
              fast_mode=False, masked=None):
    """Finite-difference gradient check against torch.autograd.grad."""
    from .autograd import grad as _autograd_grad
    if masked is not None:
        raise NotImplementedError("gradcheck(masked=...) is not implemented")
    if check_forward_ad:
        raise NotImplementedError("gradcheck(check_forward_ad=True) is not implemented")
    if check_batched_grad:
        raise NotImplementedError("gradcheck(check_batched_grad=True) is not implemented")
    if not check_backward_ad:
        raise NotImplementedError("gradcheck(check_backward_ad=False) is not implemented")
    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)
    inputs = tuple(inputs)
    if not all(isinstance(item, jt.Var) or np.isscalar(item) for item in inputs):
        raise TypeError("gradcheck inputs must be tensors or scalars")
    positions = [index for index, tensor in enumerate(inputs)
                 if isinstance(tensor, jt.Var) and bool(tensor.requires_grad)
                 and "float" in _jittor_dtype_name(tensor.dtype)]
    if not positions:
        raise RuntimeError("gradcheck expects at least one floating-point input that requires grad")
    all_outputs = _gradcheck_outputs(func(*inputs))
    float_indices = [
        i for i, output in enumerate(all_outputs)
        if _jittor_dtype_name(output.dtype).startswith(("float", "bfloat", "complex"))
    ]
    diff_indices = [i for i in float_indices if all_outputs[i]._has_gradient_edge()]
    # Match PyTorch gradcheck: when any output is differentiable, compare only
    # those outputs' Jacobians; only when NO output has a gradient edge do we
    # verify numerical derivatives are zero across all floating/complex outputs.
    checked_indices = diff_indices if diff_indices else float_indices
    outputs = [all_outputs[i] for i in checked_indices]
    zero_row = lambda: [np.zeros(int(inputs[index].numel())) for index in positions]
    checked = tuple(inputs[index] for index in positions)
    analytic = []
    for output in outputs:
        numel = int(output.numel())
        is_complex = _jittor_dtype_name(output.dtype).startswith("complex")
        if numel == 0:
            continue
        if not output._has_gradient_edge():
            for _ in range(2 * numel if is_complex else numel):
                analytic.append(zero_row())
            continue
        parts = (output.real, output.imag) if is_complex else (output,)
        for part in parts:
            for weight in _gradcheck_unit_weights(part):
                grads = _autograd_grad(part, checked, grad_outputs=weight,
                                       retain_graph=True, allow_unused=True)
                row = []
                for index, gradient in zip(positions, grads):
                    size = int(inputs[index].numel())
                    row.append(np.zeros(size) if gradient is None
                               else _gradcheck_numpy(gradient).reshape(-1))
                analytic.append(row)
    total = len(analytic)
    if total == 0:
        return True
    numeric = [[np.zeros(int(inputs[index].numel())) for index in positions]
               for _ in range(total)]
    for column, index in enumerate(positions):
        size = int(inputs[index].numel())
        for element in range(size):
            plus = _gradcheck_evaluate(
                func, _gradcheck_perturbed(inputs, positions, column, element, eps),
                checked_indices=checked_indices)
            minus = _gradcheck_evaluate(
                func, _gradcheck_perturbed(inputs, positions, column, element, -eps),
                checked_indices=checked_indices)
            difference = (plus - minus) / (2.0 * eps)
            for row in range(total):
                numeric[row][column][element] = difference[row]
    mismatches = []
    for row in range(total):
        for column in range(len(positions)):
            for element in range(int(inputs[positions[column]].numel())):
                actual = analytic[row][column][element]
                expected = numeric[row][column][element]
                # NaNs must fail even when both Jacobians contain them;
                # subtract-and-compare alone accepts NaN because NaN > tol
                # is false. isclose also rejects finite-vs-infinite entries.
                if np.isclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False):
                    continue
                difference = abs(actual - expected)
                if np.isfinite(difference) and nondet_tol and difference <= nondet_tol:
                    continue
                tolerance = atol + rtol * abs(expected)
                mismatches.append((row, column, element, actual, expected,
                                   difference, tolerance))

    if mismatches:
        detail = "; ".join(
            "output %d input %d element %d: analytic %r vs numeric %r (diff %r > %r)"
            % item for item in mismatches[:5])
        if raise_exception:
            raise RuntimeError("Jacobian mismatch for gradcheck: " + detail)
        return False
    return True
