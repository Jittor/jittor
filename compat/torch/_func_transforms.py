"""PyTorch-aligned functional transforms for ``torch.func``."""

import jittor as jt

from .context import get_install_context
from .installers.autograd_func_batch44 import _tree_flatten, _tree_unflatten
from .installers.numerical.batching import _vmap_randomness_scope


def _collect_reachable_leaf_ids(values):
    """Return native Var IDs of all real AccumulateGrad leaves reachable from ``values``."""
    leaf_ids = set()
    stack = []
    for val in values:
        if not isinstance(val, jt.Var) or not val.requires_grad:
            continue
        root = val.grad_fn
        if root is None:
            leaf_ids.add(val.id)
        else:
            stack.append(root)
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        leaf = getattr(node, "variable", None)
        if leaf is not None:
            leaf_ids.add(leaf.id)
        stack.extend(child for child, _ in getattr(node, "next_functions", ()) if child is not None)
    return leaf_ids


def _restore_grad(value, temporary, outer_grad, allowed_leaf_ids=None):
    """Detach results that only depend on temporary clones, synthetic backward seeds, or no_grad."""
    if not isinstance(value, jt.Var) or not value.requires_grad:
        return value
    if not outer_grad:
        out = value.detach()
        out.stop_grad()
        return out
    root = value.grad_fn
    if root is None:
        keep = (value.id in allowed_leaf_ids) if allowed_leaf_ids is not None else (value.id not in temporary)
        if not keep:
            out = value.detach()
            out.stop_grad()
            return out
        return value
    if allowed_leaf_ids is not None and not allowed_leaf_ids:
        out = value.detach()
        out.stop_grad()
        return out
    stack = [root]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        leaf = getattr(node, "variable", None)
        if leaf is not None:
            if allowed_leaf_ids is not None:
                if leaf.id in allowed_leaf_ids:
                    return value
            elif leaf.id not in temporary:
                return value
        stack.extend(child for child, _ in getattr(node, "next_functions", ()) if child is not None)
    out = value.detach()
    out.stop_grad()
    return out


def _restore_tree(value, temporary, outer_grad, allowed_leaf_ids=None):
    leaves, spec = _tree_flatten(value)
    restored = [_restore_grad(leaf, temporary, outer_grad, allowed_leaf_ids) for leaf in leaves]
    unflattened, _ = _tree_unflatten(restored, spec)
    return unflattened


def _normalize_argnums(argnums, num_args):
    if isinstance(argnums, int):
        single = True
        raw = (argnums,)
    elif isinstance(argnums, tuple) and all(isinstance(a, int) for a in argnums):
        single = False
        raw = argnums
    else:
        raise RuntimeError(f"argnums must be int or Tuple[int, ...], got: {type(argnums)}")
    if not raw:
        raise RuntimeError("argnums must be non-empty")
    normalized = []
    for argnum in raw:
        if argnum >= num_args or argnum < -num_args:
            raise RuntimeError(f"Got argnum={argnum}, but only {num_args} positional inputs")
        normalized.append(argnum + num_args if argnum < 0 else argnum)
    if len(set(normalized)) != len(normalized):
        raise RuntimeError(f"argnums elements must be unique, got {argnums}")
    return single, tuple(normalized)


def _prepare_diff_args(args, nums, outer_grad):
    call_args = list(args)
    inputs = []
    orig_inputs = []
    temporary = set()
    for idx in nums:
        value = call_args[idx]
        orig_inputs.append(value)
        if isinstance(value, jt.Var):
            if outer_grad and bool(value.requires_grad):
                cloned = value.clone()
                call_args[idx] = cloned
                inputs.append(cloned)
            else:
                cloned = value.detach().clone()
                cloned.start_grad()
                temporary.add(cloned.id)
                call_args[idx] = cloned
                inputs.append(cloned)
        else:
            inputs.append(value)
    return call_args, inputs, orig_inputs, temporary


def _grad_impl(func, argnums, has_aux, want_value):
    def wrapped(*args, **kwargs):
        torch_ns = get_install_context(jt).target_namespace
        single, nums = _normalize_argnums(argnums, len(args))
        outer_grad = bool(torch_ns.is_grad_enabled())
        with jt.enable_grad():
            call_args, inputs, orig_inputs, temporary = _prepare_diff_args(args, nums, outer_grad)
            out = func(*call_args, **kwargs)
            aux = None
            if has_aux:
                if not (isinstance(out, tuple) and len(out) == 2):
                    raise RuntimeError(
                        "grad_and_value(f)(*args): output of function f should be a tuple: "
                        "(output, aux) if has_aux is True"
                    )
                out, aux = out
            if not isinstance(out, jt.Var):
                raise RuntimeError(
                    f"grad_and_value(f)(*args): Expected f(*args) to return a Tensor, got {type(out)}"
                )
            if out.ndim != 0:
                raise RuntimeError(
                    "grad_and_value(f)(*args): Expected f(*args) to return a scalar Tensor, "
                    f"got tensor with {out.ndim} dims. Maybe you wanted to use the vjp or jacrev APIs instead?"
                )
            real_leaves = (
                _collect_reachable_leaf_ids((out,)) - temporary
                if outer_grad else set()
            )
            if out.requires_grad and out._has_gradient_edge():
                raw_grads = torch_ns.autograd.grad(
                    out, inputs, create_graph=outer_grad, allow_unused=True
                )
            else:
                raw_grads = (None,) * len(inputs)
            grads = []
            for g, orig in zip(raw_grads, orig_inputs):
                if g is None:
                    z = torch_ns.zeros_like(orig)
                    z.stop_grad()
                    grads.append(z)
                else:
                    grads.append(_restore_grad(g, temporary, outer_grad, real_leaves))
        grad_result = grads[0] if single else tuple(grads)
        if want_value:
            pub_out = _restore_grad(out, temporary, outer_grad, real_leaves)
            if has_aux:
                pub_aux = _restore_tree(aux, temporary, outer_grad, real_leaves)
                return grad_result, (pub_out, pub_aux)
            return grad_result, pub_out
        if has_aux:
            pub_aux = _restore_tree(aux, temporary, outer_grad, real_leaves)
            return grad_result, pub_aux
        return grad_result

    return wrapped


def grad(func, argnums=0, has_aux=False):
    """Return a function computing the gradient of scalar-valued ``func``."""
    return _grad_impl(func, argnums, has_aux, want_value=False)


def grad_and_value(func, argnums=0, has_aux=False):
    """Return a function computing both the gradient and value of ``func``."""
    return _grad_impl(func, argnums, has_aux, want_value=True)


def jacrev(func, argnums=0, *, has_aux=False, chunk_size=None):
    """Compute the reverse-mode Jacobian of ``func``."""
    if chunk_size is not None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise TypeError(
                f"can't multiply sequence by non-int of type '{type(chunk_size).__name__}'"
            )
        if chunk_size <= 0:
            raise ValueError("jacrev: `chunk_size` should be greater than 0.")

    def wrapped(*args, **kwargs):
        torch_ns = get_install_context(jt).target_namespace
        single, nums = _normalize_argnums(argnums, len(args))
        outer_grad = bool(torch_ns.is_grad_enabled())
        with jt.enable_grad():
            call_args, inputs, orig_inputs, temporary = _prepare_diff_args(args, nums, outer_grad)
            result = func(*call_args, **kwargs)
            aux = None
            if has_aux:
                if not (isinstance(result, tuple) and len(result) == 2):
                    raise RuntimeError(
                        "vjp(f, *primals): output of function f should be a tuple: "
                        "(output, aux) if has_aux is True"
                    )
                result, aux = result
            output_leaves, output_spec = _tree_flatten(result)
            for output in output_leaves:
                if not isinstance(output, jt.Var):
                    raise RuntimeError(
                        "vjp(f, *primals): expected f(*primals) to return only tensors, "
                        f"got unsupported type {type(output)}"
                    )
                if not (output.is_floating_point() or output.is_complex()):
                    raise RuntimeError(
                        "vjp(f, ...): All outputs of f must be floating-point or complex Tensors, "
                        f"got Tensor with dtype {output.dtype}"
                    )
            real_leaves = (
                _collect_reachable_leaf_ids(output_leaves) - temporary
                if outer_grad else set()
            )
            jacobians = []
            for value, orig in zip(inputs, orig_inputs):
                pieces = []
                for output in output_leaves:
                    out_shape = tuple(output.shape)
                    inp_shape = tuple(orig.shape)
                    target_shape = out_shape + inp_shape
                    numel = int(output.numel())
                    if numel == 0:
                        z = torch_ns.zeros(target_shape, dtype=orig.dtype, device=orig.device)
                        z.stop_grad()
                        pieces.append(z)
                        continue
                    if not (output.requires_grad and output._has_gradient_edge()):
                        z = torch_ns.zeros(target_shape, dtype=orig.dtype, device=orig.device)
                        z.stop_grad()
                        pieces.append(z)
                        continue
                    flat = output.reshape(-1)
                    rows = []
                    for i in range(numel):
                        (g,) = torch_ns.autograd.grad(
                            flat[i],
                            [value],
                            create_graph=outer_grad,
                            retain_graph=True,
                            allow_unused=True,
                        )
                        if g is None:
                            row = torch_ns.zeros(inp_shape, dtype=orig.dtype, device=orig.device)
                            row.stop_grad()
                        else:
                            row = g.reshape(inp_shape)
                        rows.append(row)
                    stacked = torch_ns.stack(rows, dim=0).reshape(target_shape)
                    pieces.append(_restore_grad(stacked, temporary, outer_grad, real_leaves))
                jacobian, _ = _tree_unflatten(pieces, output_spec)
                jacobians.append(jacobian)
        jac_result = jacobians[0] if single else tuple(jacobians)
        if has_aux:
            pub_aux = _restore_tree(aux, temporary, outer_grad, real_leaves)
            return jac_result, pub_aux
        return jac_result

    return wrapped


def jacfwd(func, argnums=0, has_aux=False, *, randomness="error"):
    """Compute the forward-mode Jacobian of ``func`` via ``torch.func.jvp``."""
    if randomness not in ("error", "different", "same"):
        raise RuntimeError(
            f"Only allowed values for randomness are 'error', 'different', or 'same'. Got {randomness}"
        )

    def wrapped(*args, **kwargs):
        torch_ns = get_install_context(jt).target_namespace
        jvp_fn = torch_ns.func.jvp
        single, nums = _normalize_argnums(argnums, len(args))
        primals_sel = tuple(args[idx] for idx in nums)

        def _f_sel(*sel_args):
            call_args = list(args)
            for pos, val in zip(nums, sel_args):
                call_args[pos] = val
            return func(*call_args, **kwargs)

        with _vmap_randomness_scope(randomness):
            # Handle zero-element inputs without failing on empty basis.
            total_el = sum(int(p.numel()) for p in primals_sel if isinstance(p, jt.Var))
            if total_el == 0:
                raw = _f_sel(*primals_sel)
                aux = None
                if has_aux:
                    if not (isinstance(raw, tuple) and len(raw) == 2):
                        raise RuntimeError(
                            "jvp(f, primals, tangents): output of function f should be a tuple: "
                            "(output, aux) if has_aux is True"
                        )
                    raw, aux = raw
                out_leaves, out_spec = _tree_flatten(raw)
                jacobians = []
                for p in primals_sel:
                    pieces = [
                        torch_ns.zeros(
                            tuple(o.shape) + tuple(p.shape),
                            dtype=o.dtype,
                            device=o.device,
                        )
                        for o in out_leaves
                    ]
                    jac, _ = _tree_unflatten(pieces, out_spec)
                    jacobians.append(jac)
                jac_result = jacobians[0] if single else tuple(jacobians)
                return (jac_result, aux) if has_aux else jac_result

            zero_tangents = [torch_ns.zeros_like(p) for p in primals_sel]
            aux_val = None
            out_leaves_ref = None
            out_spec = None
            jacobians = []
            for p_idx, p in enumerate(primals_sel):
                p_numel = int(p.numel())
                if p_numel == 0:
                    if out_leaves_ref is None:
                        raw = _f_sel(*primals_sel)
                        if has_aux:
                            if not (isinstance(raw, tuple) and len(raw) == 2):
                                raise RuntimeError(
                                    "jvp(f, primals, tangents): output of function f should be a tuple: "
                                    "(output, aux) if has_aux is True"
                                )
                            raw, aux_val = raw
                        out_leaves_ref, out_spec = _tree_flatten(raw)
                    pieces = [
                        torch_ns.zeros(
                            tuple(o.shape) + tuple(p.shape),
                            dtype=o.dtype,
                            device=o.device,
                        )
                        for o in out_leaves_ref
                    ]
                    jac, _ = _tree_unflatten(pieces, out_spec)
                    jacobians.append(jac)
                    continue

                cols_by_out = None
                for k in range(p_numel):
                    unit = torch_ns.zeros(p_numel, dtype=p.dtype, device=p.device)
                    unit[k] = 1
                    tangents = list(zero_tangents)
                    tangents[p_idx] = unit.reshape(p.shape)
                    res = jvp_fn(_f_sel, primals_sel, tuple(tangents), has_aux=has_aux)
                    if has_aux:
                        primal_out, tangent_out, aux_cur = res
                        if aux_val is None:
                            aux_val = aux_cur
                    else:
                        primal_out, tangent_out = res
                    if out_leaves_ref is None:
                        out_leaves_ref, out_spec = _tree_flatten(primal_out)
                    t_leaves, _ = _tree_flatten(tangent_out)
                    if cols_by_out is None:
                        cols_by_out = [[] for _ in t_leaves]
                    for oi, t_leaf in enumerate(t_leaves):
                        cols_by_out[oi].append(t_leaf)
                pieces = []
                for oi, out_ref in enumerate(out_leaves_ref):
                    target_shape = tuple(out_ref.shape) + tuple(p.shape)
                    stacked = torch_ns.stack(cols_by_out[oi], dim=-1).reshape(target_shape)
                    pieces.append(stacked)
                jac, _ = _tree_unflatten(pieces, out_spec)
                jacobians.append(jac)

        jac_result = jacobians[0] if single else tuple(jacobians)
        return (jac_result, aux_val) if has_aux else jac_result

    return wrapped


def vjp(func, *primals, has_aux=False):
    """Compute primal outputs and reverse-mode pullback for ``func(*primals)``."""
    torch_ns = get_install_context(jt).target_namespace
    primal_leaves, primals_spec = _tree_flatten(primals)
    for leaf in primal_leaves:
        if not isinstance(leaf, jt.Var):
            raise ValueError(f"Thing passed to transform API must be Tensor, got {type(leaf)}")

    outer_grad = bool(torch_ns.is_grad_enabled())
    temporary = set()

    with jt.enable_grad():
        diff_leaves = []
        for leaf in primal_leaves:
            if outer_grad and bool(leaf.requires_grad):
                diff_leaves.append(leaf.clone())
            else:
                cloned = leaf.detach().clone()
                cloned.requires_grad_(True)
                temporary.add(cloned.id)
                diff_leaves.append(cloned)
        call_args, _ = _tree_unflatten(diff_leaves, primals_spec)
        raw_out = func(*call_args)
        aux = None
        if has_aux:
            if not (isinstance(raw_out, tuple) and len(raw_out) == 2):
                raise RuntimeError(
                    "vjp(f, *primals): output of function f should be a tuple: (output, aux) "
                    "if has_aux is True"
                )
            raw_out, raw_aux = raw_out
            aux_leaves, aux_spec = _tree_flatten(raw_aux)
            for item in aux_leaves:
                if not isinstance(item, jt.Var):
                    raise RuntimeError(
                        f"Expected tensors, got unsupported type {type(item)}"
                    )
            real_aux_leaves = (
                _collect_reachable_leaf_ids(aux_leaves) - temporary
                if outer_grad else set()
            )
            aux = _restore_tree(raw_aux, temporary, outer_grad, real_aux_leaves)

        output_leaves, output_spec = _tree_flatten(raw_out)
        if not output_leaves:
            raise RuntimeError("vjp(f, *primals): expected f to return at least one Tensor")
        for out_leaf in output_leaves:
            if not isinstance(out_leaf, jt.Var):
                raise RuntimeError(
                    f"vjp(f, *primals): expected f(*primals) to return only tensors, "
                    f"got unsupported type {type(out_leaf)}"
                )
            if not (out_leaf.is_floating_point() or out_leaf.is_complex()):
                raise RuntimeError(
                    "vjp(f, ...): All outputs of f must be floating-point or complex Tensors, "
                    f"got Tensor with dtype {out_leaf.dtype}"
                )

        real_out_leaves = (
            _collect_reachable_leaf_ids(output_leaves) - temporary
            if outer_grad else set()
        )
        public_out = _restore_tree(raw_out, temporary, outer_grad, real_out_leaves)

    def pullback(cotangents, retain_graph=True, create_graph=None):
        cotangent_leaves, cotangent_spec = _tree_flatten(cotangents)
        if cotangent_spec != output_spec:
            raise RuntimeError(
                "Expected pytree structure of cotangents to be the same as pytree "
                "structure of outputs to the function."
            )
        for ct in cotangent_leaves:
            if not isinstance(ct, jt.Var):
                raise RuntimeError(f"Expected tensors, got unsupported type {type(ct)}")
        if not diff_leaves:
            return ()
        cg = bool(torch_ns.is_grad_enabled()) if create_graph is None else bool(create_graph)
        real_vjp_leaves = (
            (_collect_reachable_leaf_ids(output_leaves) - temporary)
            | _collect_reachable_leaf_ids(cotangent_leaves)
            if cg else set()
        )
        diff_pairs = [
            (o, ct) for o, ct in zip(output_leaves, cotangent_leaves)
            if bool(o.requires_grad) and o._has_gradient_edge()
        ]
        if not diff_pairs:
            grads = (None,) * len(diff_leaves)
        else:
            diff_outs, diff_cts = zip(*diff_pairs)
            grads = torch_ns.autograd.grad(
                diff_outs,
                diff_leaves,
                grad_outputs=diff_cts,
                retain_graph=retain_graph,
                create_graph=cg,
                allow_unused=True,
            )
        resolved = []
        for g, inp in zip(grads, diff_leaves):
            if g is None:
                z = torch_ns.zeros_like(inp)
                z.stop_grad()
                resolved.append(z)
            else:
                resolved.append(_restore_grad(g, temporary, cg, real_vjp_leaves))
        unflattened, _ = _tree_unflatten(resolved, primals_spec)
        return unflattened

    return (public_out, pullback, aux) if has_aux else (public_out, pullback)


def functionalize(func, *, remove="mutations"):
    """Validate ``remove`` option matching PyTorch's ``torch.func.functionalize``."""
    if remove not in ("mutations", "mutations_and_views"):
        raise RuntimeError(
            f"functionalize(f, remove='mutations'): received invalid argument for remove={remove}. "
            "Valid options are:\n"
            "remove='mutations': all inplace and out= operators will be removed from the program, "
            "and replaced with their out-of-place equivalents.\n"
            "remove='mutations_and_views': In addition to the above, all aliasing operators {view} "
            "will be replaced with their non-aliasing counterparts, {view}_copy."
        )
    return func


def stack_module_state(models):
    """Stack parameters and buffers of structurally identical modules into detached leaves."""
    torch_ns = get_install_context(jt).target_namespace
    models = list(models)
    if not models:
        raise RuntimeError("stack_module_state: Expected at least one model, got 0.")
    first_training = bool(models[0].training)
    if any(bool(m.training) != first_training for m in models[1:]):
        raise RuntimeError(
            "stack_module_state: Expected all models to have the same training/eval mode."
        )

    ps = [dict(m.named_parameters()) for m in models]
    bs = [dict(m.named_buffers()) for m in models]
    first_p_keys = set(ps[0].keys())
    first_b_keys = set(bs[0].keys())
    for d in ps[1:]:
        if set(d.keys()) != first_p_keys:
            raise RuntimeError("stack_module_state: Expected all models to have the same parameters.")
    for d in bs[1:]:
        if set(d.keys()) != first_b_keys:
            raise RuntimeError("stack_module_state: Expected all models to have the same buffers.")

    def _stack_group(dicts, keys):
        out = {}
        for key in keys:
            tensors = [d[key] for d in dicts]
            first_req = bool(tensors[0].requires_grad)
            if any(bool(t.requires_grad) != first_req for t in tensors[1:]):
                raise RuntimeError(
                    f"Expected {key} from each model to have the same .requires_grad"
                )
            with jt.no_grad():
                stacked = torch_ns.stack([t.detach() for t in tensors], dim=0)
            leaf = stacked.detach()
            if first_req:
                leaf.requires_grad_(True)
            else:
                leaf.stop_grad()
            out[key] = leaf
        return out

    params = _stack_group(ps, list(ps[0].keys()))
    buffers = _stack_group(bs, list(bs[0].keys())) if bs[0] else {}
    return params, buffers
