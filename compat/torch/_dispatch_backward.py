"""TorchDispatchMode reverse-mode ATen event emission and backward eager kernels."""
from math import prod
import re

import jittor as jt

from ._dispatch_mode import _disable_current_modes
from .context import get_install_context

_OP_NODE_RE = re.compile(r"^Op\((\d+):[^,]*,([^->]+)->")
_VAR_NODE_RE = re.compile(r"^Var\(\d+:[^,]*,([^,]*),[^)]*\)\[([^\]]*)\]")
_MATMUL_OP_NAMES = frozenset((
    "blas_matmul", "cublas_matmul", "matmul", "fn:_ProductOfOperands",
    "blas_batched_matmul", "cublas_batched_matmul", "batched_matmul", "bmm",
))


def native_layer_norm_backward_eager(
    torch_mod, grad_out, input, normalized_shape, mean, rstd, weight, bias, output_mask
):
    """Eager implementation of ``aten.native_layer_norm_backward``."""
    n_dims = len(normalized_shape)
    norm_dims = tuple(range(input.ndim - n_dims, input.ndim))
    outer_dims = tuple(range(input.ndim - n_dims))
    xhat = (input - mean) * rstd

    dx = dw = db = None
    if output_mask[0]:
        g = grad_out * weight if weight is not None else grad_out
        mg = g.mean(dim=norm_dims, keepdim=True)
        mgx = (g * xhat).mean(dim=norm_dims, keepdim=True)
        dx = rstd * (g - mg - xhat * mgx)
        if dx.dtype != input.dtype:
            dx = dx.cast(input.dtype)
    if output_mask[1] and weight is not None:
        prod_gx = grad_out * xhat
        dw = prod_gx.sum(dim=outer_dims) if outer_dims else prod_gx
        if dw.dtype != weight.dtype:
            dw = dw.cast(weight.dtype)
    if output_mask[2] and bias is not None:
        db = grad_out.sum(dim=outer_dims) if outer_dims else grad_out
        if db.dtype != bias.dtype:
            db = db.cast(bias.dtype)
    return dx, dw, db


def graph_is_released(graph_info):
    """Return True if ``graph_info`` contains a released backward node."""
    if graph_info is None:
        return False
    seen = set()
    stack = [graph_info]
    while stack:
        node = stack.pop()
        if not isinstance(node, tuple) or len(node) < 3:
            continue
        nid = node[0]
        if nid in seen:
            continue
        seen.add(nid)
        if node[1] == "ReleasedBackward0":
            return True
        for edge in node[2]:
            if isinstance(edge, tuple) and len(edge) >= 2 and edge[0] == "op":
                stack.append(edge[1])
    return False


def _collect_graph_op_shapes():
    """Map live Jittor op IDs to ``(shape_tuple, dtype_str)`` and ``tapes -> tape`` IDs."""
    dg = jt.core.dump_all_graphs()
    nodes = dg.nodes_info
    outputs = dg.outputs
    var_info = {}
    op_ids_by_idx = {}
    for idx, info in enumerate(nodes):
        m = _VAR_NODE_RE.match(info)
        if m is not None:
            dt = m.group(1)
            raw_dims = m.group(2).strip()
            shape = tuple(int(d) for d in raw_dims.split(",") if d) if raw_dims else ()
            var_info[idx] = (shape, dt)
        else:
            om = _OP_NODE_RE.match(info)
            if om is not None:
                op_ids_by_idx[idx] = (int(om.group(1)), om.group(2))
    op_shapes = {}
    tapes_to_tape = {}
    for idx, (op_id, op_name) in op_ids_by_idx.items():
        outs = outputs[idx]
        if not outs:
            continue
        v_idx = outs[0]
        if op_name == "tapes":
            # tapes -> dummy 0-size var -> tape op -> real output var.
            v_outs = outputs[v_idx] if v_idx < len(outputs) else ()
            if v_outs:
                t_idx = v_outs[0]
                if t_idx in op_ids_by_idx:
                    tapes_to_tape[op_id] = op_ids_by_idx[t_idx][0]
                t_outs = outputs[t_idx] if t_idx < len(outputs) else ()
                if t_outs and t_outs[0] in var_info:
                    op_shapes[op_id] = var_info[t_outs[0]]
                    continue
        if v_idx in var_info:
            op_shapes[op_id] = var_info[v_idx]
    return op_shapes, tapes_to_tape


def _unwrap_broadcast_leaf(edge, *, require_broadcast=False):
    """Unwrap ``broadcast_to(leaf)`` (or bare ``leaf`` when allowed) -> ``(tensor, var_id, via_broadcast)``."""
    if not isinstance(edge, tuple) or len(edge) < 2:
        return None
    if edge[0] == "op":
        node = edge[1]
        if node[1] == "broadcast_to" and len(node[2]) == 1 and isinstance(node[2][0], tuple):
            child = node[2][0]
            if child[0] == "leaf":
                return (child[1], child[2], True)
    if not require_broadcast and edge[0] == "leaf":
        return (edge[1], edge[2], False)
    return None


def _match_ln_mul_or_core(node):
    """Match ``binary.multiply(fn:_LN(x), weight)`` or bare ``fn:_LN(x[, w, b])``."""
    weight = None
    bias = None
    cur = node
    if cur[1] == "binary.multiply":
        mul_edges = [e for e in cur[2] if e is not None]
        if len(mul_edges) == 1 and mul_edges[0][0] == "op":
            cur = mul_edges[0][1]
        elif len(mul_edges) == 2:
            left, right = mul_edges[0], mul_edges[1]
            w_cand = _unwrap_broadcast_leaf(right)
            if left[0] == "op" and left[1][1] == "fn:_LN" and w_cand is not None:
                weight = w_cand[0]
                cur = left[1]
            else:
                w_cand = _unwrap_broadcast_leaf(left)
                if right[0] == "op" and right[1][1] == "fn:_LN" and w_cand is not None:
                    weight = w_cand[0]
                    cur = right[1]
                else:
                    return None
        else:
            return None

    if cur[1] != "fn:_LN":
        return None
    ln_edges = cur[2]
    if not ln_edges or ln_edges[0] is None:
        return None
    x_edge = ln_edges[0]
    if weight is None and len(ln_edges) >= 2 and ln_edges[1] is not None and ln_edges[1][0] == "leaf":
        weight = ln_edges[1][1]
    if len(ln_edges) >= 3 and ln_edges[2] is not None and ln_edges[2][0] == "leaf":
        bias = ln_edges[2][1]
    # Reject degenerate weight matching x itself (not a broadcast/param weight).
    if weight is not None and x_edge[0] == "leaf" and weight is x_edge[1]:
        return None
    return (x_edge, weight, bias, cur[0])


def _match_fused_layernorm(node, tapes_to_tape=None):
    """Match Jittor's LayerNorm subgraph without swallowing residual adds like ``ln(x) + x``.

    Returns ``(x_edge, weight_or_None, bias_or_None, ln_op_id)`` or ``None``.
    """
    if node[1] == "binary.add":
        add_edges = [e for e in node[2] if e is not None]
        if len(add_edges) == 1 and add_edges[0][0] == "op":
            # Jittor's layer_norm(bias=False) emits binary.add(mul(fn:_LN, w), 0.0).
            if add_edges[0][1][1] not in ("binary.multiply", "fn:_LN"):
                return None
            return _match_ln_mul_or_core(add_edges[0][1])
        if len(add_edges) == 2:
            left, right = add_edges[0], add_edges[1]
            for inner_edge, bias_edge in ((left, right), (right, left)):
                if inner_edge[0] != "op" or inner_edge[1][1] not in ("binary.multiply", "fn:_LN"):
                    continue
                core = _match_ln_mul_or_core(inner_edge[1])
                if core is None:
                    continue
                x_edge, weight, core_bias, ln_op_id = core
                if core_bias is not None:
                    continue
                b_cand = _unwrap_broadcast_leaf(bias_edge)
                if b_cand is None:
                    continue
                b_tensor, b_vid, via_bcast = b_cand
                # Reject residual add `ln(x) + x` or same-shape non-param tensor.
                if x_edge[0] == "leaf" and (b_vid == x_edge[2] or b_tensor is x_edge[1]):
                    continue
                if weight is not None and tuple(int(d) for d in b_tensor.shape) != tuple(int(d) for d in weight.shape):
                    continue
                if not via_bcast and weight is None:
                    from jittor.nn.functional.normalization import _LN_NODE_META
                    meta = _LN_NODE_META.get(ln_op_id)
                    if meta is None and tapes_to_tape:
                        meta = _LN_NODE_META.get(tapes_to_tape.get(ln_op_id))
                    if meta is None or b_tensor.ndim != len(meta[0]):
                        continue
                return (x_edge, weight, b_tensor, ln_op_id)
        return None
    return _match_ln_mul_or_core(node)


def _resolve_torch_dtype(torch, dt_str, fallback):
    if not dt_str:
        return fallback
    return getattr(torch, dt_str.replace("torch.", ""), fallback)


def _broadcast_shape(shapes):
    if not shapes:
        return ()
    max_nd = max(len(s) for s in shapes)
    out = []
    for i in range(max_nd):
        dim = 1
        for s in shapes:
            off = max_nd - len(s)
            d = s[i - off] if i >= off else 1
            if d > dim:
                dim = d
        out.append(dim)
    return tuple(out)


def _estimate_forward(torch, edge, cache, op_shapes, root_shape, root_dtype, root_device):
    """Estimate detached non-zero forward tensors with exact shapes under disabled modes."""
    if edge is None:
        return None
    kind = edge[0]
    if kind == "leaf":
        return edge[1]
    if kind != "op":
        return None
    node = edge[1]
    nid, raw_name, edges = node
    if nid in cache:
        return cache[nid]

    ln_match = _match_fused_layernorm(node)
    if ln_match is not None:
        x_val = _estimate_forward(
            torch, ln_match[0], cache, op_shapes, root_shape, root_dtype, root_device
        )
        exact = op_shapes.get(nid)
        if exact is not None:
            dt = _resolve_torch_dtype(torch, exact[1], x_val.dtype if x_val is not None else root_dtype)
            est = torch.ones(exact[0], dtype=dt, device=root_device)
        elif x_val is not None:
            est = torch.ones(tuple(int(d) for d in x_val.shape), dtype=x_val.dtype, device=root_device)
        else:
            est = torch.ones(root_shape, dtype=root_dtype, device=root_device)
        cache[nid] = est
        return est

    vals = [
        _estimate_forward(torch, e, cache, op_shapes, root_shape, root_dtype, root_device)
        for e in edges
    ]
    non_none = [v for v in vals if v is not None]
    exact = op_shapes.get(nid)
    if exact is not None:
        dt = _resolve_torch_dtype(torch, exact[1], non_none[0].dtype if non_none else root_dtype)
        est = torch.ones(exact[0], dtype=dt, device=root_device)
        cache[nid] = est
        return est

    if not non_none:
        est = torch.ones(root_shape, dtype=root_dtype, device=root_device)
    elif raw_name == "transpose" and non_none[0].ndim == 2:
        sh = (int(non_none[0].shape[1]), int(non_none[0].shape[0]))
        est = torch.ones(sh, dtype=non_none[0].dtype, device=non_none[0].device)
    elif raw_name in _MATMUL_OP_NAMES and len(non_none) == 2:
        a, b = non_none
        if a.ndim >= 2 and b.ndim >= 2:
            batch = _broadcast_shape([tuple(int(d) for d in a.shape[:-2]), tuple(int(d) for d in b.shape[:-2])])
            if raw_name != "fn:_ProductOfOperands" and a.shape[-1] == b.shape[-1] and a.shape[-1] != b.shape[-2]:
                out_shape = batch + (int(a.shape[-2]), int(b.shape[-2]))
            else:
                out_shape = batch + (int(a.shape[-2]), int(b.shape[-1]))
            est = torch.ones(out_shape, dtype=a.dtype, device=a.device)
        else:
            est = torch.ones(tuple(int(d) for d in a.shape), dtype=a.dtype, device=a.device)
    elif raw_name in ("binary.add", "binary.subtract", "binary.multiply", "binary.divide"):
        out_shape = _broadcast_shape([tuple(int(d) for d in v.shape) for v in non_none])
        est = torch.ones(out_shape, dtype=non_none[0].dtype, device=non_none[0].device)
    elif raw_name in ("reduce.add", "reduce.mean"):
        est = torch.ones(root_shape, dtype=non_none[0].dtype, device=non_none[0].device)
    else:
        est = torch.ones(tuple(int(d) for d in non_none[0].shape), dtype=non_none[0].dtype, device=non_none[0].device)
    cache[nid] = est
    return est


def _broadcast_reduce_dims(grad_shape, target_shape):
    lead = len(grad_shape) - len(target_shape)
    dims = list(range(max(lead, 0)))
    for i, td in enumerate(target_shape):
        gi = i + max(lead, 0)
        if gi < len(grad_shape) and td == 1 and grad_shape[gi] != 1:
            dims.append(gi)
    return dims


def _reduce_to_shape(aten, g, target_shape):
    g_shape = tuple(int(d) for d in g.shape)
    if g_shape == target_shape:
        return g
    rdims = _broadcast_reduce_dims(g_shape, target_shape)
    if rdims:
        g_red = aten.sum.dim_IntList(g, rdims, True)
        if tuple(int(d) for d in g_red.shape) != target_shape:
            return aten.view.default(g_red, list(target_shape))
        return g_red
    if prod(g_shape) == prod(target_shape):
        return aten.view.default(g, list(target_shape))
    return g


def _align_reduced_grad(aten, g, child_shape):
    """Align reduced gradient ``g`` to ``child_shape`` via ``view`` + ``expand``."""
    g_shape = tuple(int(d) for d in g.shape)
    if g_shape == child_shape:
        return g
    if len(g_shape) == 0 or len(g_shape) == len(child_shape):
        return aten.expand.default(g, list(child_shape))
    aligned = []
    gi = 0
    for cd in child_shape:
        if gi < len(g_shape) and g_shape[gi] == cd:
            aligned.append(cd)
            gi += 1
        else:
            aligned.append(1)
    if gi == len(g_shape):
        return aten.expand.default(aten.view.default(g, aligned), list(child_shape))
    if prod(g_shape) == 1:
        return aten.expand.default(aten.view.default(g, [1] * len(child_shape)), list(child_shape))
    return aten.expand.default(g, list(child_shape))


def _replay_matmul_backward(aten, raw_name, g, v0, v1, need0, need1):
    """Emit reverse-mode matmul ATen ops for 2D, 3D, and higher-rank batched matmuls."""
    if g.ndim == 2 and v0.ndim == 2 and v1.ndim == 2:
        a1, b0, b1, n_g = int(v0.shape[1]), int(v1.shape[0]), int(v1.shape[1]), int(g.shape[1])
        transpose_b = (
            raw_name != "fn:_ProductOfOperands"
            and a1 == b1 and n_g == b0
            and (a1 != b0 or hasattr(v1, "_is_param") and getattr(v1, "_is_param", False))
        )
        g0 = g1 = None
        if transpose_b:
            if need0:
                g0 = aten.mm.default(g, v1)
            if need1:
                g1 = aten.mm.default(aten.t.default(g), v0)
        else:
            if need0:
                g0 = aten.mm.default(g, aten.t.default(v1))
            if need1:
                g1 = aten.mm.default(aten.t.default(v0), g)
        return g0, g1

    if g.ndim >= 3 and v0.ndim >= 2 and v1.ndim >= 2:
        # Batched matmul: broadcast leading batch dims and run bmm over flattened batch.
        batch_g = tuple(int(d) for d in g.shape[:-2])
        b_size = prod(batch_g)
        m, n = int(g.shape[-2]), int(g.shape[-1])
        k = int(v0.shape[-1])
        transpose_b = (
            raw_name != "fn:_ProductOfOperands"
            and int(v0.shape[-1]) == int(v1.shape[-1])
            and n == int(v1.shape[-2])
            and (int(v0.shape[-1]) != int(v1.shape[-2]) or getattr(v1, "_is_param", False))
        )
        g_3d = aten.view.default(g, [b_size, m, n])
        v0_exp = aten.expand.default(v0, list(batch_g) + [int(v0.shape[-2]), int(v0.shape[-1])])
        v1_exp = aten.expand.default(v1, list(batch_g) + [int(v1.shape[-2]), int(v1.shape[-1])])
        v0_3d = aten.view.default(v0_exp, [b_size, int(v0.shape[-2]), int(v0.shape[-1])])
        v1_3d = aten.view.default(v1_exp, [b_size, int(v1.shape[-2]), int(v1.shape[-1])])
        g0 = g1 = None
        if transpose_b:
            if need0:
                raw0 = aten.bmm.default(g_3d, v1_3d)
                g0 = _reduce_to_shape(aten, aten.view.default(raw0, list(batch_g) + [m, k]), tuple(int(d) for d in v0.shape))
            if need1:
                raw1 = aten.bmm.default(aten.transpose.int(g_3d, 1, 2), v0_3d)
                g1 = _reduce_to_shape(aten, aten.view.default(raw1, list(batch_g) + [n, k]), tuple(int(d) for d in v1.shape))
        else:
            if need0:
                raw0 = aten.bmm.default(g_3d, aten.transpose.int(v1_3d, 1, 2))
                g0 = _reduce_to_shape(aten, aten.view.default(raw0, list(batch_g) + [m, k]), tuple(int(d) for d in v0.shape))
            if need1:
                raw1 = aten.bmm.default(aten.transpose.int(v0_3d, 1, 2), g_3d)
                g1 = _reduce_to_shape(aten, aten.view.default(raw1, list(batch_g) + [k, n]), tuple(int(d) for d in v1.shape))
        return g0, g1
    return None, None


def _transpose_backward(aten, g, child_shape):
    g_shape = tuple(int(d) for d in g.shape)
    if g_shape == child_shape:
        return g
    if g.ndim == 2 and len(child_shape) == 2:
        return aten.t.default(g)
    if len(g_shape) == len(child_shape):
        diffs = [i for i in range(len(g_shape)) if g_shape[i] != child_shape[i]]
        if len(diffs) == 2:
            return aten.transpose.int(g, diffs[0], diffs[1])
        # General permutation matching child_shape dimensions.
        used = [False] * len(g_shape)
        perm = []
        for cd in child_shape:
            for j, gd in enumerate(g_shape):
                if not used[j] and gd == cd:
                    perm.append(j)
                    used[j] = True
                    break
        if len(perm) == len(g_shape):
            return aten.permute.default(g, perm)
    return aten.view.default(g, list(child_shape)) if prod(g_shape) == prod(child_shape) else g


def emit_backward_dispatch_events(root, gradient, graph_info, *, target_var_ids=None):
    """Emit PyTorch-equivalent ATen backward events for ``root.backward()`` under TorchDispatchMode."""
    torch = get_install_context(jt).target_namespace
    aten = torch.ops.aten

    if gradient is None:
        grad_root = aten.ones_like.default(
            root, memory_format=torch.preserve_format, pin_memory=False
        )
    else:
        grad_root = gradient

    if graph_info is None:
        return

    root_shape = tuple(int(d) for d in root.shape)
    root_dtype = root.dtype
    root_device = getattr(root, "device", None)

    # Pass 1 (under disabled modes): collect exact op shapes, fused LayerNorm patterns,
    # forward non-zero estimates, target reachability, and topological order.
    with _disable_current_modes(), torch.no_grad():
        op_shapes, tapes_to_tape = _collect_graph_op_shapes()
        val_cache = {}
        root_edge = ("op", graph_info, 0)
        _estimate_forward(
            torch, root_edge, val_cache, op_shapes, root_shape, root_dtype, root_device
        )

        nodes_by_id = {}
        fused_ln = {}
        order = []
        visited = set()

        def _collect(edge):
            if edge is None or edge[0] != "op":
                return
            node = edge[1]
            nid = node[0]
            if nid in visited:
                return
            visited.add(nid)
            nodes_by_id[nid] = node
            ln_match = _match_fused_layernorm(node, tapes_to_tape)
            if ln_match is not None:
                fused_ln[nid] = ln_match
                _collect(ln_match[0])
            else:
                for child in reversed(node[2]):
                    _collect(child)
            order.append(nid)

        _collect(root_edge)

        needed_nodes = set()

        def _leaf_needed(tensor, vid=None):
            if target_var_ids is None:
                return True
            if vid is not None and int(vid) in target_var_ids:
                return True
            return tensor is not None and int(tensor.id) in target_var_ids

        def _edge_needed(edge):
            if edge is None:
                return False
            if target_var_ids is None:
                return True
            if edge[0] == "leaf":
                return _leaf_needed(edge[1], edge[2])
            if edge[0] == "op":
                return edge[1][0] in needed_nodes
            return False

        for nid in order:
            if target_var_ids is None:
                needed_nodes.add(nid)
            elif nid in fused_ln:
                x_edge, weight, bias, _ln_id = fused_ln[nid]
                if (_edge_needed(x_edge)
                        or (weight is not None and _leaf_needed(weight))
                        or (bias is not None and _leaf_needed(bias))):
                    needed_nodes.add(nid)
            else:
                if any(_edge_needed(c) for c in nodes_by_id[nid][2]):
                    needed_nodes.add(nid)

    # Pass 2 (with active TorchDispatchMode): replay reverse-mode ATen ops in reverse
    # topological order (root -> leaves) under no_grad matching PyTorch backward.
    cotangents = {("op", graph_info[0]): grad_root}

    def _edge_key(edge):
        if edge is None:
            return None
        if edge[0] == "leaf":
            return ("leaf", edge[2])
        if edge[0] == "op":
            return ("op", edge[1][0])
        return None

    def _edge_val(edge):
        if edge is None:
            return None
        if edge[0] == "leaf":
            return edge[1]
        if edge[0] == "op":
            return val_cache.get(edge[1][0])
        return None

    def _accum(key, contrib):
        if key is None or contrib is None:
            return
        if key in cotangents:
            cotangents[key] = aten.add.Tensor(cotangents[key], contrib)
        else:
            cotangents[key] = contrib

    def _replay_node(nid):
        if nid not in needed_nodes:
            return
        g = cotangents.get(("op", nid))
        if g is None:
            return
        node = nodes_by_id[nid]
        raw_name = node[1]
        edges = node[2]

        if nid in fused_ln:
            x_edge, weight, bias, ln_op_id = fused_ln[nid]
            x_val = _edge_val(x_edge)
            if x_val is None:
                return
            with _disable_current_modes(), torch.no_grad():
                from jittor.nn.functional.normalization import _LN_NODE_META
                meta = _LN_NODE_META.get(ln_op_id) or _LN_NODE_META.get(tapes_to_tape.get(ln_op_id))
                if meta is not None:
                    dims, eps = meta
                    norm_dims = tuple(d % x_val.ndim for d in dims)
                    norm_shape = [int(x_val.shape[d]) for d in norm_dims]
                else:
                    eps = 1e-5
                    norm_shape = (
                        [int(d) for d in weight.shape]
                        if weight is not None
                        else [int(x_val.shape[-1])]
                    )
                    n_dims = len(norm_shape)
                    norm_dims = tuple(range(x_val.ndim - n_dims, x_val.ndim))
                x_det = x_val.detach()
                mean = x_det.mean(dim=norm_dims, keepdim=True)
                dev = x_det - mean
                rstd = jt.rsqrt((dev * dev).mean(dim=norm_dims, keepdim=True) + eps)
                if type(mean) is jt.Var:
                    from ._dispatch_mode import _wrap_raw_jt_var
                    mean = _wrap_raw_jt_var(mean, torch.Tensor)
                if type(rstd) is jt.Var:
                    from ._dispatch_mode import _wrap_raw_jt_var
                    rstd = _wrap_raw_jt_var(rstd, torch.Tensor)
                output_mask = [
                    _edge_needed(x_edge),
                    bool(weight is not None and weight.requires_grad and _leaf_needed(weight)),
                    bool(bias is not None and bias.requires_grad and _leaf_needed(bias)),
                ]
            dx, _dw, _db = aten.native_layer_norm_backward.default(
                g, x_val, norm_shape, mean, rstd, weight, bias, output_mask
            )
            if output_mask[0]:
                _accum(_edge_key(x_edge), dx)
            return

        if raw_name == "reduce.add":
            if edges and _edge_needed(edges[0]):
                child_val = _edge_val(edges[0])
                if child_val is not None:
                    child_shape = tuple(int(d) for d in child_val.shape)
                    _accum(_edge_key(edges[0]), _align_reduced_grad(aten, g, child_shape))
            return

        if raw_name == "reduce.mean":
            if edges and _edge_needed(edges[0]):
                child_val = _edge_val(edges[0])
                if child_val is not None:
                    child_shape = tuple(int(d) for d in child_val.shape)
                    g_exp = _align_reduced_grad(aten, g, child_shape)
                    count = prod(child_shape) // max(prod(int(d) for d in g.shape), 1)
                    _accum(_edge_key(edges[0]), aten.div.Tensor(g_exp, count))
            return

        if raw_name == "binary.multiply":
            if len(edges) == 2 and edges[0] is not None and edges[1] is not None:
                v0, v1 = _edge_val(edges[0]), _edge_val(edges[1])
                if _edge_needed(edges[0]) and v1 is not None:
                    c0 = aten.mul.Tensor(g, v1)
                    if v0 is not None:
                        c0 = _reduce_to_shape(aten, c0, tuple(int(d) for d in v0.shape))
                    _accum(_edge_key(edges[0]), c0)
                if _edge_needed(edges[1]) and v0 is not None:
                    c1 = aten.mul.Tensor(g, v0)
                    if v1 is not None:
                        c1 = _reduce_to_shape(aten, c1, tuple(int(d) for d in v1.shape))
                    _accum(_edge_key(edges[1]), c1)
            else:
                for edge in edges:
                    if _edge_needed(edge):
                        cv = _edge_val(edge)
                        c = aten.mul.Tensor(g, 1.0)
                        if cv is not None:
                            c = _reduce_to_shape(aten, c, tuple(int(d) for d in cv.shape))
                        _accum(_edge_key(edge), c)
            return

        if raw_name == "binary.add":
            for edge in edges:
                if _edge_needed(edge):
                    cv = _edge_val(edge)
                    c = _reduce_to_shape(aten, g, tuple(int(d) for d in cv.shape)) if cv is not None else g
                    _accum(_edge_key(edge), c)
            return

        if raw_name == "binary.subtract":
            if len(edges) >= 1 and _edge_needed(edges[0]):
                cv0 = _edge_val(edges[0])
                c0 = _reduce_to_shape(aten, g, tuple(int(d) for d in cv0.shape)) if cv0 is not None else g
                _accum(_edge_key(edges[0]), c0)
            if len(edges) >= 2 and _edge_needed(edges[1]):
                cv1 = _edge_val(edges[1])
                c1 = aten.neg.default(g)
                if cv1 is not None:
                    c1 = _reduce_to_shape(aten, c1, tuple(int(d) for d in cv1.shape))
                _accum(_edge_key(edges[1]), c1)
            return

        if raw_name == "binary.divide":
            if len(edges) == 2 and edges[0] is not None and edges[1] is not None:
                v0, v1 = _edge_val(edges[0]), _edge_val(edges[1])
                if _edge_needed(edges[0]) and v1 is not None:
                    c0 = aten.div.Tensor(g, v1)
                    if v0 is not None:
                        c0 = _reduce_to_shape(aten, c0, tuple(int(d) for d in v0.shape))
                    _accum(_edge_key(edges[0]), c0)
                if _edge_needed(edges[1]) and v0 is not None and v1 is not None:
                    denom = aten.mul.Tensor(v1, v1)
                    c1 = aten.neg.default(aten.div.Tensor(aten.mul.Tensor(g, v0), denom))
                    c1 = _reduce_to_shape(aten, c1, tuple(int(d) for d in v1.shape))
                    _accum(_edge_key(edges[1]), c1)
            elif len(edges) >= 1 and _edge_needed(edges[0]):
                cv0 = _edge_val(edges[0])
                c0 = aten.div.Tensor(g, 1.0)
                if cv0 is not None:
                    c0 = _reduce_to_shape(aten, c0, tuple(int(d) for d in cv0.shape))
                _accum(_edge_key(edges[0]), c0)
            elif len(edges) >= 2 and _edge_needed(edges[1]):
                v1 = _edge_val(edges[1])
                if v1 is not None:
                    denom = aten.mul.Tensor(v1, v1)
                    c1 = aten.neg.default(aten.div.Tensor(g, denom))
                    c1 = _reduce_to_shape(aten, c1, tuple(int(d) for d in v1.shape))
                    _accum(_edge_key(edges[1]), c1)
            return

        if raw_name in _MATMUL_OP_NAMES:
            if len(edges) == 2:
                v0, v1 = _edge_val(edges[0]), _edge_val(edges[1])
                need0, need1 = _edge_needed(edges[0]), _edge_needed(edges[1])
                if v0 is not None and v1 is not None:
                    g0, g1 = _replay_matmul_backward(aten, raw_name, g, v0, v1, need0, need1)
                    if need0 and g0 is not None:
                        _accum(_edge_key(edges[0]), g0)
                    if need1 and g1 is not None:
                        _accum(_edge_key(edges[1]), g1)
            return

        if raw_name == "broadcast_to":
            if edges and _edge_needed(edges[0]):
                child_val = _edge_val(edges[0])
                if child_val is not None:
                    _accum(_edge_key(edges[0]), _reduce_to_shape(aten, g, tuple(int(d) for d in child_val.shape)))
            return

        if raw_name == "reshape":
            if edges and _edge_needed(edges[0]):
                child_val = _edge_val(edges[0])
                if child_val is not None:
                    t_shape = tuple(int(d) for d in child_val.shape)
                    if prod(int(d) for d in g.shape) == prod(t_shape):
                        _accum(_edge_key(edges[0]), aten.view.default(g, list(t_shape)))
            return

        if raw_name == "transpose":
            if edges and _edge_needed(edges[0]):
                child_val = _edge_val(edges[0])
                if child_val is not None:
                    _accum(_edge_key(edges[0]), _transpose_backward(aten, g, tuple(int(d) for d in child_val.shape)))
                else:
                    _accum(_edge_key(edges[0]), aten.t.default(g) if g.ndim == 2 else g)
            return

        if raw_name in ("getitem", "slice"):
            if edges and _edge_needed(edges[0]):
                child_val = _edge_val(edges[0])
                if child_val is not None:
                    t_shape = tuple(int(d) for d in child_val.shape)
                    if tuple(int(d) for d in g.shape) != t_shape:
                        with _disable_current_modes(), torch.no_grad():
                            g_pad = torch.zeros(t_shape, dtype=g.dtype, device=g.device)
                        _accum(_edge_key(edges[0]), g_pad)
                    else:
                        _accum(_edge_key(edges[0]), g)
            return

        if raw_name == "unary.neg":
            if edges and _edge_needed(edges[0]):
                _accum(_edge_key(edges[0]), aten.neg.default(g))
            return

        # Generic fallback: propagate shape-compatible cotangent to needed children.
        for edge in edges:
            if not _edge_needed(edge):
                continue
            cv = _edge_val(edge)
            if cv is not None and tuple(int(d) for d in cv.shape) != tuple(int(d) for d in g.shape):
                c = _reduce_to_shape(aten, g, tuple(int(d) for d in cv.shape))
                if tuple(int(d) for d in c.shape) != tuple(int(d) for d in cv.shape):
                    with _disable_current_modes(), torch.no_grad():
                        c = torch.ones(tuple(int(d) for d in cv.shape), dtype=g.dtype, device=g.device)
                _accum(_edge_key(edge), c)
            else:
                _accum(_edge_key(edge), g)

    with torch.no_grad():
        for nid in reversed(order):
            _replay_node(nid)
