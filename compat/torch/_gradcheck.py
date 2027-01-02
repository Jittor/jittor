"""Finite-difference ``gradcheck`` and ``gradgradcheck`` contracts."""

import math

import jittor as jt
import numpy as np
from jittor._core.dtypes import dtype_name as _jittor_dtype_name


class GradcheckError(RuntimeError):
    """Raised by ``gradcheck`` and ``gradgradcheck`` when numerical and analytical Jacobians disagree."""


def _gradcheck_outputs(value):
    if isinstance(value, (tuple, list)):
        return list(value)
    return [value]


def _gradcheck_numpy(tensor):
    arr = np.asarray(tensor._jt_host_numpy())
    if np.iscomplexobj(arr):
        return np.array(arr, dtype=np.complex128, copy=True)
    return np.array(arr, dtype=np.float64, copy=True)


def _gradcheck_real_vector(tensor):
    arr = np.asarray(tensor._jt_host_numpy())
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


def _validate_tolerance(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if math.isnan(val) or val < 0.0:
        raise RuntimeError(f"{name} must be greater than or equal to zero, but got {val:g}")


_NO_REQUIRES_GRAD_ERR = (
    "gradcheck expects at least one input tensor to require gradient, "
    "but none of the them have requires_grad=True."
)


def gradcheck(
    func,
    inputs,
    eps=1e-6,
    atol=1e-5,
    rtol=1e-3,
    raise_exception=True,
    check_undefined_grad=True,
    nondet_tol=0.0,
    check_grad_dtypes=False,
    check_batched_grad=False,
    check_batched_forward_grad=False,
    check_forward_ad=False,
    check_backward_ad=True,
    fast_mode=False,
    masked=None,
):
    """Finite-difference gradient check against ``torch.autograd.grad``."""
    from .autograd import grad as _autograd_grad
    if not (check_forward_ad or check_backward_ad):
        raise AssertionError(
            "Expected at least one of check_forward_ad or check_backward_ad to be True"
        )
    if check_batched_forward_grad and not check_forward_ad:
        raise AssertionError(
            "Setting check_batched_forward_grad=True requires check_forward_ad to be True"
        )
    if masked is not None and not isinstance(masked, bool):
        raise TypeError("gradcheck expected masked to be bool or None")
    if check_forward_ad:
        raise NotImplementedError("gradcheck(check_forward_ad=True) is not implemented")
    if check_batched_grad:
        raise NotImplementedError("gradcheck(check_batched_grad=True) is not implemented")
    if check_batched_forward_grad:
        raise NotImplementedError("gradcheck(check_batched_forward_grad=True) is not implemented")
    if not check_backward_ad:
        raise NotImplementedError("gradcheck(check_backward_ad=False) is not implemented")
    if isinstance(inputs, jt.Var) or not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)
    else:
        inputs = tuple(inputs)
    if masked and any(isinstance(item, jt.Var) and getattr(item, "is_sparse", False) for item in inputs):
        raise NotImplementedError("gradcheck(masked=True) on sparse tensors is not implemented")
    positions = []
    input_is_complex = []
    for index, item in enumerate(inputs):
        if isinstance(item, jt.Var) and bool(item.requires_grad):
            dt_name = _jittor_dtype_name(item.dtype)
            if not dt_name.startswith(("float", "bfloat", "complex")):
                raise TypeError(
                    f"gradcheck expects differentiable inputs to have floating or complex dtype, "
                    f"got {dt_name} at index {index}"
                )
            positions.append(index)
            input_is_complex.append(dt_name.startswith("complex"))
    if not positions:
        raise ValueError(_NO_REQUIRES_GRAD_ERR)
    all_outputs = _gradcheck_outputs(func(*inputs))
    diff_flags = [bool(output.requires_grad) for output in all_outputs]
    float_indices = [
        i for i, output in enumerate(all_outputs)
        if isinstance(output, jt.Var)
        and _jittor_dtype_name(output.dtype).startswith(("float", "bfloat", "complex"))
    ]
    diff_indices = [i for i in float_indices if diff_flags[i] and all_outputs[i]._has_gradient_edge()]
    checked_indices = diff_indices if diff_indices else float_indices
    outputs = [all_outputs[i] for i in checked_indices]
    checked = [inputs[index] for index in positions]
    col_widths = [
        (2 * int(inputs[pos].numel()) if is_cplx else int(inputs[pos].numel()))
        for pos, is_cplx in zip(positions, input_is_complex)
    ]

    def zero_row():
        return [np.zeros(w, dtype=np.float64) for w in col_widths]

    def compute_analytic():
        rows = []
        for output in outputs:
            numel = int(output.numel())
            is_complex = _jittor_dtype_name(output.dtype).startswith("complex")
            if numel == 0:
                continue
            if not output._has_gradient_edge():
                for _ in range(2 * numel if is_complex else numel):
                    rows.append(zero_row())
                continue
            parts = (output.real, output.imag) if is_complex else (output,)
            for part in parts:
                for weight in _gradcheck_unit_weights(part):
                    grads = _autograd_grad(
                        part, checked, grad_outputs=weight, retain_graph=True, allow_unused=True
                    )
                    row = []
                    for col, gradient in enumerate(grads):
                        w = col_widths[col]
                        if gradient is None:
                            row.append(np.zeros(w, dtype=np.float64))
                        else:
                            row.append(_gradcheck_real_vector(gradient))
                    rows.append(row)
        return rows

    _validate_tolerance("atol", atol)
    _validate_tolerance("rtol", rtol)

    analytic = compute_analytic()
    total = len(analytic)
    if total == 0:
        return True
    recomputed = compute_analytic()
    numeric = [[np.zeros(w, dtype=np.float64) for w in col_widths] for _ in range(total)]
    for column, index in enumerate(positions):
        size = int(inputs[index].numel())
        is_cplx = input_is_complex[column]
        for element in range(size):
            plus = _gradcheck_evaluate(
                func,
                _gradcheck_perturbed(inputs, positions, column, element, eps),
                checked_indices=checked_indices,
            )
            minus = _gradcheck_evaluate(
                func,
                _gradcheck_perturbed(inputs, positions, column, element, -eps),
                checked_indices=checked_indices,
            )
            diff_re = (plus - minus) / (2.0 * eps)
            for row in range(total):
                numeric[row][column][element] = diff_re[row]
            if is_cplx:
                plus_im = _gradcheck_evaluate(
                    func,
                    _gradcheck_perturbed(inputs, positions, column, element, 1j * eps),
                    checked_indices=checked_indices,
                )
                minus_im = _gradcheck_evaluate(
                    func,
                    _gradcheck_perturbed(inputs, positions, column, element, -1j * eps),
                    checked_indices=checked_indices,
                )
                diff_im = (plus_im - minus_im) / (2.0 * eps)
                for row in range(total):
                    numeric[row][column][size + element] = diff_im[row]
    mismatches = []
    for row in range(total):
        for column, width in enumerate(col_widths):
            for element in range(width):
                actual = analytic[row][column][element]
                expected = numeric[row][column][element]
                if np.isclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False):
                    continue
                difference = abs(actual - expected)
                tolerance = atol + rtol * abs(expected)
                mismatches.append((row, column, element, actual, expected, difference, tolerance))
    if mismatches:
        detail = "; ".join(
            "output %d input %d element %d: analytic %r vs numeric %r (diff %r > %r)" % item
            for item in mismatches[:5]
        )
        if raise_exception:
            raise GradcheckError("Jacobian mismatch for gradcheck: " + detail)
        return False

    for row in range(total):
        for column, width in enumerate(col_widths):
            for element in range(width):
                first = analytic[row][column][element]
                second = recomputed[row][column][element]
                if np.isnan(first) or np.isnan(second) or not (abs(first - second) <= nondet_tol):
                    if raise_exception:
                        raise GradcheckError(
                            "Backward is not reentrant, i.e., running backward with same input "
                            "and grad_output multiple times gives different values, although "
                            "analytical gradient matches numerical gradient."
                            f"The tolerance for nondeterminism was {nondet_tol}."
                        )
                    return False
    return True


def gradgradcheck(
    func,
    inputs,
    grad_outputs=None,
    eps=1e-6,
    atol=1e-5,
    rtol=1e-3,
    gen_non_contig_grad_outputs=False,
    raise_exception=True,
    nondet_tol=0.0,
    check_undefined_grad=True,
    check_grad_dtypes=False,
    check_batched_grad=False,
    check_fwd_over_rev=False,
    check_rev_over_rev=True,
    fast_mode=False,
    masked=False,
):
    """Finite-difference second-derivative check via ``gradcheck``."""
    from .autograd import grad as _autograd_grad
    from ._grad_hooks import _materialized_zero_like
    from .frontend import tensor_frontend
    if not (check_fwd_over_rev or check_rev_over_rev):
        raise AssertionError(
            "Expected at least one of check_fwd_over_rev or check_rev_over_rev to be True"
        )
    if check_fwd_over_rev:
        raise NotImplementedError("gradgradcheck(check_fwd_over_rev=True) is not implemented")
    if check_batched_grad:
        raise NotImplementedError("gradgradcheck(check_batched_grad=True) is not implemented")
    if not check_rev_over_rev:
        raise NotImplementedError("gradgradcheck(check_rev_over_rev=False) is not implemented")
    if isinstance(inputs, jt.Var) or not isinstance(inputs, (tuple, list)):
        tupled_inputs = (inputs,)
    else:
        tupled_inputs = tuple(inputs)
    if not any(isinstance(item, jt.Var) and bool(item.requires_grad) for item in tupled_inputs):
        raise ValueError(_NO_REQUIRES_GRAD_ERR)
    if grad_outputs is None:
        outputs = _gradcheck_outputs(func(*tupled_inputs))
        _ = [bool(o.requires_grad) for o in outputs]
        g_outs = []
        for o in outputs:
            dt_name = _jittor_dtype_name(o.dtype)
            if dt_name.startswith(("float", "bfloat", "complex")) and bool(o.requires_grad):
                with tensor_frontend(type(o), device=o.device):
                    w = jt.ones(o.shape, dtype=dt_name)
                w.start_grad()
                g_outs.append(w)
        tupled_grad_outputs = tuple(g_outs)
        if not tupled_grad_outputs:
            _validate_tolerance("atol", atol)
            _validate_tolerance("rtol", rtol)
            return True
    else:
        if isinstance(grad_outputs, jt.Var) or not isinstance(grad_outputs, (tuple, list)):
            raw_gos = (grad_outputs,)
        else:
            raw_gos = tuple(grad_outputs)
        prepared_gos = []
        for w in raw_gos:
            _ = w.requires_grad
            if isinstance(w, jt.Var):
                wc = w.clone().detach()
                if _jittor_dtype_name(wc.dtype).startswith(("float", "bfloat", "complex")):
                    wc.start_grad()
                prepared_gos.append(wc)
            else:
                prepared_gos.append(w)
        tupled_grad_outputs = tuple(prepared_gos)

    num_outputs = len(tupled_grad_outputs)
    diff_in_slots = [
        idx for idx, t in enumerate(tupled_inputs)
        if isinstance(t, jt.Var) and bool(t.requires_grad)
    ]
    diff_go_slots = [
        idx for idx, w in enumerate(tupled_grad_outputs)
        if isinstance(w, jt.Var) and bool(w.requires_grad)
    ]
    all_args = tupled_inputs + tupled_grad_outputs

    def _first_grad(*args):
        with jt.enable_grad():
            cur_in = list(args[:-num_outputs])
            for idx in diff_in_slots:
                if idx < len(cur_in) and not cur_in[idx].requires_grad:
                    cur_in[idx] = cur_in[idx].clone()
                    cur_in[idx].start_grad()
            cur_go = list(args[-num_outputs:]) if num_outputs > 0 else []
            for idx in diff_go_slots:
                if idx < len(cur_go) and not cur_go[idx].requires_grad:
                    cur_go[idx] = cur_go[idx].clone()
                    cur_go[idx].start_grad()
            cur_outs = _gradcheck_outputs(func(*cur_in))
            diff_outs = [
                o for o in cur_outs
                if isinstance(o, jt.Var) and bool(o.requires_grad) and o._has_gradient_edge()
            ]
            diff_in = [cur_in[idx] for idx in diff_in_slots]
            if not diff_outs:
                return tuple(_materialized_zero_like(t, False) for t in diff_in)
            if len(cur_go) < len(diff_outs):
                raise RuntimeError(f"got {len(diff_outs)} tensors and {len(cur_go)} gradients")
            d_ws = tuple(cur_go[:len(diff_outs)])
            gs = _autograd_grad(
                diff_outs, diff_in, grad_outputs=d_ws, create_graph=True, allow_unused=True
            )
            return tuple(
                (_materialized_zero_like(t, False) if g is None else g)
                for t, g in zip(diff_in, gs)
            )

    return gradcheck(
        _first_grad,
        all_args,
        eps=eps,
        atol=atol,
        rtol=rtol,
        raise_exception=raise_exception,
        check_undefined_grad=check_undefined_grad,
        nondet_tol=nondet_tol,
        check_grad_dtypes=check_grad_dtypes,
        fast_mode=fast_mode,
        masked=masked,
    )


gradcheck.GradcheckError = GradcheckError
for _gc_obj in (GradcheckError, gradcheck, gradgradcheck):
    _gc_obj.__module__ = "jittor.compat.torch.autograd"
