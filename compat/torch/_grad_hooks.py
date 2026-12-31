"""Tensor hook dispatch and gradient recovery for torch.autograd.grad."""
from contextlib import nullcontext

import jittor as jt
import numpy as np
from jittor._core.dtypes import dtype_name as _jittor_dtype_name


class _GradHookResults(dict):
    """Preserve hook tensors across a single native grad traversal."""

    def __init__(self, inputs, create_graph):
        self.create_graph = create_graph
        self.inputs = inputs
        self.targets = None

    def _replacement(self, gradient):
        # Addition backward can forward a replacement to another hook or
        # directly to an unhooked target. A later callback may have rebound
        # the saved Python holder, in which case only the native Var is valid.
        result = self.get(gradient.id)
        if result is not None:
            return result if result.id == gradient.id else gradient

    def __call__(self, hooks, gradient):
        engine_id = gradient.id
        incoming = self._replacement(gradient)
        with nullcontext() if self.create_graph else jt.no_grad():
            if incoming is None:
                incoming = gradient if self.create_graph else gradient.detach()
            incoming_id = incoming.id
            version = incoming._autograd_version()
            result = hooks._run(incoming)

        # A nonterminal target reports its pre-hook gradient. Its detached
        # wrapper has a different ID and belongs only to this registry.
        if self.targets is None:
            self.targets = {getattr(t, "_jittor_gradient_hooks", None) for t in self.inputs}
        if hooks in self.targets:
            self[hooks, engine_id] = incoming_id, incoming
        if (result is incoming and incoming.id == incoming_id
                and incoming._autograd_version() == version):
            return gradient

        # A hook can rebind its argument in place. Send the actual result
        # through native shape, dtype and device validation in that case too.
        self[result.id] = result
        return result

    def recover(self, target, gradient):
        result = self._replacement(gradient)
        if result is not None:
            return result
        hooks = getattr(target, "_jittor_gradient_hooks", None)
        observed = self.get((hooks, gradient.id))
        if observed is not None:
            incoming_id, incoming = observed
            if incoming.id == incoming_id:
                return incoming


def _rebind_save_for_backward_tensors(ctx, tensors, var_type):
    """Map taped Function inputs and their aliases back to caller Vars, recording rebinds."""
    d = ctx.__dict__
    origins = d.get("_torch_saved_input_origins")
    vid_origins = d.get("_torch_saved_input_vids")
    if not origins and not vid_origins:
        return tensors
    out = []
    rebinds = None
    aliases = None
    for t in tensors:
        if t is not None and (type(t) is var_type or isinstance(t, var_type)):
            c = origins.get(id(t)) if origins else None
            if c is not None:
                if rebinds is None:
                    rebinds = {}
                rebinds[t.id] = c.id
                out.append(c)
                continue
            if vid_origins:
                c = vid_origins.get(t.id)
                if c is not None:
                    if rebinds is None:
                        rebinds = {}
                    rebinds[t.id] = c.id
                    # Repeated saves of one holder must share its replacement.
                    # Distinct holders can share a Var id, so key by Python identity.
                    if aliases is None:
                        aliases = {}
                    key = id(t)
                    if key not in aliases:
                        aliases[key] = c._alias()
                    out.append(aliases[key])
                    continue
        out.append(t)
    ctx._saved_tensors_rebound = True
    if rebinds:
        prev = d.get("_taped_input_rebinds")
        if prev is None:
            ctx._taped_input_rebinds = rebinds
        else:
            prev.update(rebinds)
    return tuple(out)


def _merge_saved_rebinds(ctx, prev):
    if not prev:
        return
    d = ctx.__dict__
    cur = d.get("_taped_input_rebinds")
    if cur is None or cur is prev:
        d["_taped_input_rebinds"] = prev
    else:
        merged = dict(prev)
        merged.update(cur)
        d["_taped_input_rebinds"] = merged


def _is_meta_var(v):
    return bool(getattr(v, "_is_meta", False) or getattr(v, "_jittor_torch_meta", False))


def _vjp_term_device_key(v):
    if _is_meta_var(v):
        return ("meta", -1)
    pb = int(v.placement_backend)
    if pb == 0 or (pb < 0 and not jt.flags.use_cuda):
        return ("cpu", -1)
    dev = int(v.device_id)
    if dev < 0:
        dev = int(jt.flags.device_id) if jt.flags.use_cuda else 0
    return (pb if pb > 0 else 1, dev)


class _MultiRootVJP(jt.Function):
    """Aggregate scalar VJP terms across distinct devices without cross-device ops."""

    def execute(self, *terms):
        from .context import get_install_context
        specs = []
        first_real = None
        for t in terms:
            key = _vjp_term_device_key(t)
            specs.append((tuple(t.shape), t.dtype, t.device))
            if first_real is None and key[0] != "meta":
                first_real = (t.dtype, t.device)
        self._term_specs = tuple(specs)
        torch_ns = get_install_context(jt).target_namespace
        if first_real is None:
            return torch_ns.zeros((), dtype=terms[0].dtype, device="meta", requires_grad=True)
        return torch_ns.zeros((), dtype=first_real[0], device=first_real[1], requires_grad=True)

    def grad(self, grad_out):
        from .context import get_install_context
        torch_ns = get_install_context(jt).target_namespace
        out_grads = []
        for shape, dtype, dev in self._term_specs:
            g = torch_ns.ones(shape, dtype=dtype, device=dev).detach()
            g.stop_grad()
            out_grads.append(g)
        return tuple(out_grads)


def _combine_vjp_terms(terms):
    if len(terms) == 1:
        return terms[0]
    first_key = _vjp_term_device_key(terms[0])
    if all(_vjp_term_device_key(t) == first_key for t in terms[1:]):
        loss = terms[0]
        for term in terms[1:]:
            loss = loss + term
        return loss
    return _MultiRootVJP()(*terms)


_IS_COMPLEX_DTYPE_CACHE = {}
_NANO_STRING_TYPE = type(jt.core.NanoString("float32"))


def _is_complex_var(var):
    if not isinstance(var, jt.Var): return False
    dt = var.dtype
    if type(dt) is _NANO_STRING_TYPE: return str(dt).startswith("complex")
    try: res = _IS_COMPLEX_DTYPE_CACHE.get(dt)
    except TypeError: return _jittor_dtype_name(dt).startswith("complex")
    if res is None:
        res = _jittor_dtype_name(dt).startswith("complex")
        if len(_IS_COMPLEX_DTYPE_CACHE) < 64: _IS_COMPLEX_DTYPE_CACHE[dt] = res
    return res


class _VJPSeed(jt.Function):
    """Form the real VJP inner product without differentiating ``seed`` in this pass."""

    def execute(self, out, seed):
        self._seed = seed
        if _is_complex_var(out):
            return (out * seed.conj()).real.sum()
        return (out * seed).sum()

    def grad(self, grad_out):
        return grad_out * self._seed, None


class _VJPSeedDirect(jt.Function):
    def execute(self, out):
        if _is_meta_var(out):
            return __import__('jittor.compat.torch.context', fromlist=['get_install_context']).get_install_context(jt).target_namespace.zeros((), dtype=out.dtype, device="meta", requires_grad=True)
        pb = out.placement_backend
        if pb == 0 and jt.flags.use_cuda:
            with jt.flag_scope(use_cuda=0): return jt.core.ops.array(0.0).cpu()
        z = jt.core.ops.array(0.0)
        return z.to_device(out.device_id) if (pb > 0 and out.device_id >= 0 and out.device_id != jt.flags.device_id) else z
    def grad(self, grad_out): return self._seed





def _vjp_term(out, weight, *, create_graph, allow_non_scalar_none=False):
    out_complex = _is_complex_var(out)
    if weight is None:
        if not allow_non_scalar_none and isinstance(out, jt.Var) and out.numel() != 1:
            raise RuntimeError(
                "grad can be implicitly created only for scalar outputs "
                "(got output shape(s) %s); pass grad_outputs="
                % str(tuple(out.shape)))
        if out_complex:
            raise RuntimeError(
                "grad can be implicitly created only for real scalar outputs, "
                "got %s" % out.dtype)
        # Core autograd already seeds a scalar root with one. Reduce
        # higher-rank singletons so multiple VJP terms stay scalar.
        return out if out.ndim == 0 else out.sum()
    if not isinstance(weight, jt.Var):
        raise TypeError(
            "grad_outputs must contain Tensors or None, got %s"
            % type(weight).__name__)
    w_complex = _is_complex_var(weight)
    if out_complex and not w_complex:
        raise RuntimeError(
            "Expected complex grad_output for complex output, got %s" % weight.dtype)
    if not out_complex and w_complex:
        raise RuntimeError(
            "Expected real grad_output for real output, got %s" % weight.dtype)
    w = weight
    if tuple(w.shape) != tuple(out.shape):
        raise RuntimeError(
            "Mismatch in shape: grad_output[0] has a shape of %s and "
            "output[0] has a shape of %s." % (tuple(w.shape), tuple(out.shape)))
    if w.dtype != out.dtype:
        w = w.cast(out.dtype)
    if not out_complex:
        out_meta = bool(getattr(out, "_is_meta", False) or getattr(out, "_jittor_torch_meta", False))
        w_meta = bool(getattr(w, "_is_meta", False) or getattr(w, "_jittor_torch_meta", False))
        if out_meta or w_meta:
            if out_meta != w_meta:
                raise RuntimeError("Expected all tensors to be on the same device, but grad_outputs and outputs are on different devices")
        else:
            out_pb, w_pb = int(out.placement_backend), int(w.placement_backend)
            cur_dev = int(jt.flags.device_id) if jt.flags.use_cuda else -1
            out_eff = (0, -1) if (out_pb == 0 or (out_pb < 0 and not jt.flags.use_cuda)) else (out_pb if out_pb > 0 else 1, int(out.device_id) if int(out.device_id) >= 0 else cur_dev)
            w_eff = (0, -1) if (w_pb == 0 or (w_pb < 0 and not jt.flags.use_cuda)) else (w_pb if w_pb > 0 else 1, int(w.device_id) if int(w.device_id) >= 0 else cur_dev)
            if out_eff != w_eff:
                raise RuntimeError("Expected all tensors to be on the same device, but grad_outputs and outputs are on different devices")
        if create_graph and getattr(w, "requires_grad", False):
            seed = w
        else:
            seed = w.detach() if (getattr(w, "requires_grad", False) or w._has_gradient_edge()) else w
            if seed is not w:
                seed.stop_grad()
        fn = _VJPSeedDirect(); fn._seed = seed
        return fn(out)
    if create_graph and getattr(w, "requires_grad", False):
        return _VJPSeed()(out, w)
    w_det = w.detach()
    w_det.stop_grad()
    return (out * w_det.conj()).real.sum()


def _build_vjp_loss(outs, gos, *, create_graph, allow_non_scalar_none=False):
    if gos is None:
        terms = [
            _vjp_term(o, None, create_graph=create_graph,
                      allow_non_scalar_none=allow_non_scalar_none)
            for o in outs
        ]
    else:
        if len(gos) != len(outs):
            raise RuntimeError(
                "got %d grad_outputs for %d outputs" % (len(gos), len(outs)))
        terms = [
            _vjp_term(o, w, create_graph=create_graph,
                      allow_non_scalar_none=allow_non_scalar_none)
            for o, w in zip(outs, gos)
        ]
    return _combine_vjp_terms(terms)



_COMPLEX_GRAD_FOR_REAL_ERR = (
    "Expected isFloatingType(grad.scalar_type()) || (input_is_complex == grad_is_complex) "
    "to be true, but got false.  (Could this error message be improved?  "
    "If so, please report an enhancement request to PyTorch.)"
)


def _materialized_zero_like(inp, create_graph, *, shape=None):
    from .context import get_install_context
    torch_ns = get_install_context(jt).target_namespace
    if shape is None:
        shape = tuple(inp.shape)
    zero = torch_ns.zeros(shape, dtype=inp.dtype, device=inp.device)
    if create_graph:
        zero.start_grad()
    else:
        zero.stop_grad()
    return zero


def _sum_grad_to(grad, shape, *, requires_grad=True, fn_name=None, input_index=None):
    if grad is None or shape is None or not isinstance(grad, jt.Var):
        return grad
    gshape = tuple(int(s) for s in grad.shape)
    tshape = tuple(int(s) for s in shape)
    if gshape == tshape:
        return grad
    extra = len(gshape) - len(tshape)
    if extra < 0 or any(t != g and t != 1 for t, g in zip(tshape, gshape[extra:])):
        if requires_grad:
            name = f"Function {fn_name}" if fn_name is not None else "Function"
            index = f" at index {input_index}" if input_index is not None else ""
            raise RuntimeError(
                f"{name} returned an invalid gradient{index} - got {list(gshape)} "
                f"but expected shape compatible with {list(tshape)}")
        return _materialized_zero_like(grad, create_graph=False, shape=tshape)
    reduce_dims = tuple(range(extra)) + tuple(
        extra + i for i, (t, g) in enumerate(zip(tshape, gshape[extra:]))
        if t == 1 and g != 1)
    if extra and len(reduce_dims) > extra:
        return grad.sum(dims=reduce_dims, keepdims=True).reshape(tshape)
    return grad.sum(dims=reduce_dims, keepdims=(extra == 0))


def _normalize_index(idx):
    if isinstance(idx, jt.Var):
        cpu = getattr(idx.detach(), "cpu")
        arr = np.asarray(cpu().numpy())
        if arr.ndim == 0:
            return bool(arr.item()) if arr.dtype == np.bool_ else int(arr.item())
        if arr.dtype == np.bool_:
            return [int(i) for i in np.flatnonzero(arr)]
        return [int(x) for x in arr.reshape(-1)]
    if isinstance(idx, tuple):
        return tuple(_normalize_index(i) for i in idx)
    if isinstance(idx, list):
        return [_normalize_index(i) for i in idx]
    return idx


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
                analytic.append(row)
    total = len(analytic)
    if total == 0:
        return True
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
                if np.isfinite(difference) and nondet_tol and difference <= nondet_tol:
                    continue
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
    from .frontend import tensor_frontend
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
    outputs = _gradcheck_outputs(func(*tupled_inputs))
    _ = [bool(o.requires_grad) for o in outputs]
    if grad_outputs is None:
        g_outs = []
        for o in outputs:
            dt_name = _jittor_dtype_name(o.dtype)
            if dt_name.startswith(("float", "bfloat", "complex")):
                with tensor_frontend(type(o), device=o.device):
                    w = jt.ones(o.shape, dtype=dt_name)
                w.start_grad()
                g_outs.append(w)
            else:
                g_outs.append(None)
    else:
        raw_gos = (grad_outputs,) if (isinstance(grad_outputs, jt.Var) or not isinstance(grad_outputs, (tuple, list))) else tuple(grad_outputs)
        g_outs = []
        for w in raw_gos:
            if w is None:
                g_outs.append(None)
            else:
                wc = w.clone().detach()
                if _jittor_dtype_name(wc.dtype).startswith(("float", "bfloat", "complex")):
                    wc.start_grad()
                g_outs.append(wc)
    n_in = len(tupled_inputs)
    diff_in_slots = [idx for idx, t in enumerate(tupled_inputs) if isinstance(t, jt.Var) and bool(t.requires_grad)]
    go_var_slots = [idx for idx, w in enumerate(g_outs) if isinstance(w, jt.Var)]
    all_args = tupled_inputs + tuple(g_outs[idx] for idx in go_var_slots)

    def _first_grad(*args):
        with jt.enable_grad():
            cur_in = list(args[:n_in])
            for idx in diff_in_slots:
                if not cur_in[idx].requires_grad:
                    cur_in[idx] = cur_in[idx].clone()
                    cur_in[idx].start_grad()
            cur_go = list(g_outs)
            for offset, slot in enumerate(go_var_slots):
                w_arg = args[n_in + offset]
                if not w_arg.requires_grad:
                    w_arg = w_arg.clone()
                    w_arg.start_grad()
                cur_go[slot] = w_arg
            cur_outs = _gradcheck_outputs(func(*cur_in))
            diff_in = [cur_in[idx] for idx in diff_in_slots]
            pairs = [
                (o, w) for o, w in zip(cur_outs, cur_go)
                if isinstance(o, jt.Var) and o._has_gradient_edge() and w is not None
            ]
            if not pairs:
                return tuple(_materialized_zero_like(t, False) for t in diff_in)
            d_outs, d_ws = zip(*pairs)
            gs = _autograd_grad(
                d_outs, diff_in, grad_outputs=d_ws, create_graph=True, allow_unused=True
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
