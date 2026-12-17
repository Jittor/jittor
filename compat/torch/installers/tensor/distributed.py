"""Torch tensor distributed ownership."""
from contextlib import contextmanager
from contextvars import ContextVar


_EAGER_BUCKETS = ContextVar("jittor_eager_ddp_buckets", default=False)


def _has_cuda_ddp_gradients(leaves):
    for leaf in leaves:
        state = getattr(leaf, '_jittor_ddp_state', None)
        if (state is not None and state.sync_enabled
                and getattr(state, "process_group", None) is None
                and not getattr(state, "find_unused_parameters", False)
                and leaf.device.type == 'cuda'):
            return True
    return False


@contextmanager
def _ddp_backward_bucket_scope(leaves, create_graph):
    from importlib import import_module
    from jittor._runtime import step_capture

    owner = import_module(__package__)
    jt = owner.jt
    nccl = getattr(jt.compile_extern, 'nccl', None)
    if (create_graph or not jt.flags.lazy_execution or jt.flags.keep_graph
            or step_capture.tracing()
            or not callable(getattr(nccl, 'nccl_all_reduce_buckets', None))
            or owner._collectives._world_size() <= 1
            or not _has_cuda_ddp_gradients(leaves)):
        yield
        return

    # Returning native gradient holders can trigger auto-flush. Keep their
    # producers available to the same plan as the buckets and final join.
    with jt.flag_scope(auto_flush_ops=0, async_flush_ops=0):
        token = _EAGER_BUCKETS.set(True)
        try:
            yield
        finally:
            _EAGER_BUCKETS.reset(token)


def _ddp_zero_like_param(jt, param):
    from jittor._runtime.dispatch import dispatch_context
    ctx = dispatch_context(param)
    if ctx.backend == "cpu":
        with jt.flag_scope(use_cuda=0):
            z = jt.zeros(param.shape, dtype=param.dtype).cpu()
    else:
        z = jt.zeros(param.shape, dtype=param.dtype)
        if ctx.device_id >= 0 and getattr(z, "device_id", -1) != ctx.device_id:
            z = z.to_device(ctx.device_id)
    return z.stop_grad()


def _ddp_all_reduce_one(owner, grad, state):
    group = getattr(state, "process_group", None)
    if group is not None:
        from jittor import distributed as _dist
        reduced = _dist.all_reduce(grad, op="mean", group=group)
        return grad if reduced is None else reduced
    return owner._collectives._all_reduce_mean(grad)


def _ddp_all_reduce_unused_state(owner, state):
    jt = owner.jt
    from jittor import distributed as _dist
    group = getattr(state, "process_group", None)
    params = [
        p for p in getattr(state, "parameters", ())
        if isinstance(p, jt.Var) and getattr(p, "requires_grad", not p.is_stop_grad())
    ]
    if not params:
        return
    # Reduce a usage-count vector across the group so every rank agrees on
    # which parameters were globally unused while still participating in all
    # parameter collectives in registered order.
    local_used = [
        1.0 if isinstance(getattr(p, "_torch_grad", None), jt.Var) else 0.0
        for p in params
    ]
    ref = params[0]
    from jittor._runtime.dispatch import dispatch_context
    ref_ctx = dispatch_context(ref)
    if ref_ctx.backend == "cpu":
        with jt.flag_scope(use_cuda=0):
            mask_var = jt.array(local_used, dtype="float32").cpu().stop_grad()
    else:
        mask_var = jt.array(local_used, dtype="float32").stop_grad()
        if ref_ctx.device_id >= 0 and getattr(mask_var, "device_id", -1) != ref_ctx.device_id:
            mask_var = mask_var.to_device(ref_ctx.device_id)
    reduced_mask = _dist.all_reduce(mask_var, op="sum", group=group)
    if reduced_mask is None:
        reduced_mask = mask_var
    global_used = reduced_mask.numpy().reshape(-1)
    dep = []
    for idx, p in enumerate(params):
        grad = getattr(p, "_torch_grad", None)
        had_local = isinstance(grad, jt.Var)
        contrib = grad if had_local else _ddp_zero_like_param(jt, p)
        reduced = _ddp_all_reduce_one(owner, contrib, state)
        try:
            producer = reduced._input(0)
        except owner.EXPECTED as exc:
            owner.swallowed("torch/installers/tensor.py _ddp_all_reduce_unused_state: "
                            "reduced._input(0) for the collective ordering chain", exc)
        else:
            producer._add_dependency(dep)
            dep = [producer]
        if float(global_used[idx]) > 0.0:
            if had_local:
                grad.assign(reduced)
            else:
                reduced_copy = reduced.stop_grad()
                p.grad = reduced_copy
        else:
            # Globally unused: materialize collective synchronization cleanly
            # while leaving p.grad unset on every rank.
            reduced.sync()


def _ddp_all_reduce_grads(leaves):
    """Average DDP-managed gradients across ranks, in a rank-stable order.

    ``_jittor_ddp_state`` is set only by ``DistributedDataParallel`` (see
    installers/nn.py), which sits *above* this file -- the marker carries the
    state so nothing here has to import it, the same inversion FSDP2 uses.

    Operates on the accumulated ``_torch_grad`` and assigns in place, because
    that Var is also the one in the optimizer's ``pg["grads"]``: one write
    updates ``p.grad`` and what ``step()`` consumes.

    The ordering matters and is not incidental. Jittor's collectives are graph
    ops, and every rank must issue them in the same sequence or they pair up
    wrongly and the run deadlocks or mixes gradients between parameters. The
    backward's own leaf collection is keyed by ``id()`` and differs between
    processes; DDP stamps ``_jittor_ddp_order`` in ``module.parameters()``
    order, identical on every rank, and that is what this sorts by. The
    dependency chain then stops the scheduler reordering them again -- the same
    guard jittor's own ``optim/base.py`` puts around its all-reduce.
    """
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    if _owner._collectives._world_size() <= 1:
        return
    unused_states = []
    seen_unused = set()
    pending = []
    cuda_parameters = True
    acl_parameters = True
    has_custom_group = False
    for leaf in leaves:
        state = getattr(leaf, "_jittor_ddp_state", None)
        if state is None or not getattr(state, "sync_enabled", False):
            continue
        if getattr(state, "world_size", _owner._collectives._world_size()) <= 1:
            continue
        if getattr(state, "find_unused_parameters", False):
            sid = id(state)
            if sid not in seen_unused:
                seen_unused.add(sid)
                unused_states.append(state)
            continue
        order = getattr(leaf, "_jittor_ddp_order", None)
        grad = getattr(leaf, "_torch_grad", None)
        if order is None or not isinstance(grad, _owner.jt.Var):
            continue
        if getattr(state, "process_group", None) is not None:
            has_custom_group = True
        pending.append((order, grad, state))
        # A lazy native gradient may not yet have resident device storage.
        # The parameter's declared device is authoritative for DDP placement.
        cuda_parameters = cuda_parameters and (
            leaf.placement_backend == 1 or leaf.device.type == 'cuda')
        acl_parameters = acl_parameters and (
            leaf.placement_backend == 2 or leaf.device.type in ('npu', 'acl'))
    for state in unused_states:
        _ddp_all_reduce_unused_state(_owner, state)
    if not pending:
        return
    pending.sort(key=lambda item: item[0])
    if cuda_parameters and not has_custom_group:
        ops = getattr(_owner.jt.compile_extern, 'nccl_ops', None)
        if ops is not None and callable(getattr(ops, 'nccl_all_reduce_many', None)):
            _ddp_all_reduce_grouped(pending)
            return
    if acl_parameters and not has_custom_group:
        hccl_ops = getattr(_owner.jt.compile_extern, 'hccl_ops', None)
        world_size = int(getattr(_owner.jt.compile_extern, 'world_size', 1) or 1)
        if (hccl_ops is not None and world_size > 1
                and callable(getattr(hccl_ops, 'hccl_all_reduce', None))):
            _ddp_all_reduce_hccl_bucketed(_owner, pending, hccl_ops, world_size)
            return
    dep = []
    for _order, grad, state in pending:
        grad.assign(_ddp_all_reduce_one(_owner, grad, state))
        try:
            producer = grad._input(0)
        except _owner.EXPECTED as exc:
            _owner.swallowed("torch/installers/tensor.py _ddp_all_reduce_grads: "
                      "grad._input(0) for the collective ordering chain", exc,
                      "the all-reduces may be scheduled in a different order "
                      "on different ranks")
        else:
            producer._add_dependency(dep)
            dep = [producer]


def _ddp_all_reduce_hccl_bucketed(owner, pending, hccl_ops, world_size,
                                  bucket_bytes=128 << 20, max_bucket_tensors=256):
    """Pack same-dtype ACL gradients into contiguous HCCL buckets before all-reduce.

    ``pending`` is already sorted by ``_jittor_ddp_order`` (identical on every
    rank). Grouping by first-seen dtype with deterministic byte and tensor-count
    caps guarantees rank-identical bucket schedules while turning hundreds of
    serial ``hccl_all_reduce`` + ``cast/div`` ops into a handful of bulk
    collectives and one scalar multiply per bucket. Uses raw ``jt.core.ops``
    primitives inside ``no_grad`` so packing/unpacking never enters Torch
    wrapper-subclass ``__torch_function__`` dispatch.
    """
    jt = owner.jt
    var_cls = getattr(jt, "Var", None)
    core_ops = getattr(getattr(jt, "core", None), "ops", None)
    reshape_op = getattr(core_ops, "reshape", None)
    contiguous_op = getattr(core_ops, "contiguous", None)
    getitem_op = getattr(core_ops, "getitem", None)
    mapped_concat = getattr(core_ops, "mapped_concat", None)
    broadcast_op = getattr(core_ops, "broadcast_to", None)
    binary_op = getattr(core_ops, "binary", None)
    use_raw = (
        var_cls is not None
        and reshape_op is not None
        and contiguous_op is not None
        and getitem_op is not None
    )
    eff_max_tensors = max_bucket_tensors if mapped_concat is not None else min(max_bucket_tensors, 64)
    buckets, open_by_dtype = [], {}
    for _order, grad, _state in pending:
        count = int(grad.numel())
        if count == 0:
            continue
        key = str(grad.dtype)
        size = int(grad.nbytes)
        bucket = open_by_dtype.get(key)
        if (bucket is None
                or (bucket[1] > 0 and bucket[1] + size > bucket_bytes)
                or len(bucket[0]) >= eff_max_tensors):
            bucket = [[], 0]
            open_by_dtype[key] = bucket
            buckets.append(bucket[0])
        bucket[0].append((grad, count))
        bucket[1] += size
    if not buckets:
        return
    inv_world = 1.0 / float(world_size)
    scale_by_dtype = {}
    dep = []
    with jt.no_grad():
        for bucket in buckets:
            raw_bucket = use_raw and all(isinstance(g, var_cls) for g, _ in bucket)
            if len(bucket) == 1:
                g0, _c0 = bucket[0]
                if raw_bucket:
                    flat = g0 if g0._storage_is_contiguous() else contiguous_op(g0)
                    if len(flat.shape) != 1:
                        flat = reshape_op(flat, (-1,))
                else:
                    flat = g0 if g0._storage_is_contiguous() else g0.contiguous()
                    if flat.ndim != 1:
                        flat = flat.reshape((-1,))
            else:
                if raw_bucket:
                    pieces = []
                    for g, _cnt in bucket:
                        c = g if g._storage_is_contiguous() else contiguous_op(g)
                        pieces.append(c if len(c.shape) == 1 else reshape_op(c, (-1,)))
                    flat = mapped_concat(pieces, 0) if mapped_concat is not None else jt.concat(pieces, dim=0)
                else:
                    pieces = [
                        (g if g._storage_is_contiguous() else g.contiguous()).reshape((-1,))
                        for g, _cnt in bucket
                    ]
                    flat = jt.concat(pieces, dim=0)
            reduced = hccl_ops.hccl_all_reduce(flat, "sum")
            if not reduced.is_finished:
                reduced.stop_fuse()
                if dep:
                    reduced._add_dependency(dep)
                dep = [reduced]
            dt = str(reduced.dtype)
            scale = scale_by_dtype.get(dt)
            if scale is None:
                scale = jt.array(inv_world, dtype=reduced.dtype).stop_grad()
                scale_by_dtype[dt] = scale
            if (raw_bucket and isinstance(reduced, var_cls)
                    and broadcast_op is not None and binary_op is not None):
                averaged = binary_op(reduced, broadcast_op(scale, reduced.shape), "multiply")
            else:
                averaged = reduced * scale
            if len(bucket) == 1:
                g0, _c0 = bucket[0]
                if raw_bucket and isinstance(averaged, var_cls):
                    out0 = averaged if tuple(averaged.shape) == tuple(g0.shape) else reshape_op(averaged, g0.shape)
                    g0.assign(out0)
                else:
                    g0.assign(averaged.reshape(g0.shape) if tuple(averaged.shape) != tuple(g0.shape) else averaged)
            else:
                offset = 0
                raw_avg = raw_bucket and isinstance(averaged, var_cls)
                for g, count in bucket:
                    if raw_avg:
                        sl = getitem_op(averaged, (slice(offset, offset + count),))
                        g.assign(sl if tuple(sl.shape) == tuple(g.shape) else reshape_op(sl, g.shape))
                    else:
                        g.assign(averaged[offset:offset + count].reshape(g.shape))
                    offset += count


def _sparse_gather_profitable(grad_var, n_max, world_size, idx_dsize=8):
    table_bytes = int(grad_var.nbytes)
    if table_bytes < (8 << 20) or n_max <= 0 or world_size <= 1:
        return False
    rows = int(grad_var.shape[0]) if len(grad_var.shape) >= 2 else 0
    if rows <= 0:
        return False
    row_bytes = table_bytes // rows
    gather_bytes = int(world_size) * int(n_max) * (row_bytes + int(idx_dsize))
    return gather_bytes * 2 <= table_bytes


def _pad_sparse_tensors(jt, idx_var, val_var, shape, target_n, inv_world=None):
    """Flatten, optionally scale, and zero-pad sparse (idx, val) to target_n."""
    idx_flat = idx_var.reshape((-1,))
    val_flat = val_var.reshape((-1,) + tuple(shape[1:]))
    if inv_world is not None:
        scale = jt.array(inv_world, dtype=val_flat.dtype).stop_grad()
        val_flat = val_flat * scale
    local_n = int(idx_flat.numel())
    if local_n < target_n:
        pad = target_n - local_n
        pad_idx = jt.zeros((pad,), dtype=idx_flat.dtype).stop_grad()
        pad_val = jt.zeros((pad,) + tuple(shape[1:]), dtype=val_flat.dtype).stop_grad()
        idx_flat = jt.concat([idx_flat, pad_idx], dim=0)
        val_flat = jt.concat([val_flat, pad_val], dim=0)
    if not idx_flat._storage_is_contiguous():
        idx_flat = idx_flat.contiguous()
    if not val_flat._storage_is_contiguous():
        val_flat = val_flat.contiguous()
    return idx_flat, val_flat


def _build_bucket_sizes(variables, bucket_bytes, first_bucket_bytes=None):
    buckets, bucket_len, size = [], 0, 0
    limit = first_bucket_bytes or bucket_bytes
    for value in variables:
        value_bytes = value.nbytes
        if (bucket_len and size + value_bytes > limit
                and (limit == bucket_bytes or size * 2 >= limit)):
            buckets.append(bucket_len)
            bucket_len, size = 0, 0
            limit = min(bucket_bytes, 4 * limit)
        if value_bytes >= bucket_bytes:
            if bucket_len:
                buckets.append(bucket_len)
            buckets.append(1)
            bucket_len, size = 0, 0
            limit = bucket_bytes
            continue
        bucket_len += 1
        size += value_bytes
        if size >= limit:
            buckets.append(bucket_len)
            bucket_len, size = 0, 0
            limit = min(bucket_bytes, 4 * limit)
    if bucket_len:
        buckets.append(bucket_len)
    return buckets


def _ddp_all_reduce_grouped(pending):
    from importlib import import_module
    from ...context import get_install_context
    owner = import_module(__package__)
    from jittor._runtime import step_capture
    state = pending[0][2]
    cap = getattr(state, 'bucket_cap_bytes', 25 * 1024**2)
    capturing = step_capture.active()
    eager_buckets = _EAGER_BUCKETS.get() and not capturing
    ops = getattr(owner.jt.compile_extern, 'nccl_ops', None)
    base = owner.jt.core.Var
    dtype = getattr(base, "_frontend_native_dtype", None) or base.__dict__["dtype"]
    first_dtype = dtype.__get__(pending[0][1])
    supported_dtypes = (
        owner.jt.core.NanoString("float32"),
        owner.jt.core.NanoString("bfloat16"),
        owner.jt.core.NanoString("float16"),
    )
    bucketed = (state is not None
            and all(item[2] is state for item in pending)
            and first_dtype in supported_dtypes
            and all(dtype.__get__(item[1]) == first_dtype for item in pending)
            and sum(grad.nbytes for _, grad, _ in pending) >= cap
            and callable(getattr(ops, 'nccl_all_reduce_deferred', None))
            and callable(getattr(ops, 'nccl_wait_many', None)))
    if bucketed and not capturing and not hasattr(state, 'bucket_param_order'):
        # Registration order can place shared, late gradients first (e.g.
        # relative-position embeddings), blocking all subsequent buckets.
        # Build once during the ordinary warmup, before tracing. Only rank
        # zero's metadata order is authoritative: local graph IDs differ.
        # IMPORTANT: Inspect the pending backward graph and compute all
        # producer-depth estimates BEFORE any `.cpu().numpy()` sync (which
        # flushes the graph and turns pending Vars into finished leaves).
        world_size = owner._collectives._world_size()
        nccl_mod = getattr(owner.jt.compile_extern, 'nccl', None)
        decompose = getattr(nccl_mod, 'nccl_decompose_sparse_scatter', None) if nccl_mod is not None else None
        scatter_add = getattr(nccl_mod, 'nccl_scatter_add_inplace', None) if nccl_mod is not None else None
        estimates = owner.jt.core._gradient_producer_orders([g for _, g, _ in pending])
        local_bases = {}
        spec_rows = None
        if callable(decompose) and callable(scatter_add) and callable(getattr(ops, 'nccl_all_gather', None)):
            spec_rows = []
            for order_id, g, _ in pending:
                parts = decompose(g, world_size)
                if len(parts) == 3:
                    d_base, d_val = owner.jt.core._gradient_producer_orders([parts[2], parts[1]])
                    if d_base + 4 < d_val:
                        spec_rows.extend((int(parts[0].numel()), 1))
                        local_bases[order_id] = parts[2]
                    else:
                        spec_rows.extend((-1, -1))
                elif len(parts) == 2:
                    spec_rows.extend((int(parts[0].numel()), 0))
                else:
                    spec_rows.extend((-1, -1))
        cap_estimates = None
        if local_bases:
            order_vars = [
                local_bases[order_id] if order_id in local_bases else g
                for order_id, g, _ in pending
            ]
            cap_estimates = owner.jt.core._gradient_producer_orders(order_vars)

        context = get_install_context(owner.jt)
        target = context.target_namespace
        device_str = 'cuda:%d' % owner.jt.core.current_device()
        agreed_sparse = {}
        agreed_sparse_equal = {}
        if spec_rows is not None:
            spec_tensor = target.tensor(spec_rows, dtype=target.int64, device=device_str)
            gathered = ops.nccl_all_gather(spec_tensor).cpu().numpy().reshape((world_size, len(pending), 2))
            for idx_i, (order_id, grad_var, _) in enumerate(pending):
                n0 = int(gathered[0, idx_i, 0])
                b0 = int(gathered[0, idx_i, 1])
                if n0 > 0 and all(
                    int(gathered[r, idx_i, 0]) > 0 and int(gathered[r, idx_i, 1]) == b0
                    for r in range(1, world_size)
                ):
                    n_max = max(int(gathered[r, idx_i, 0]) for r in range(world_size))
                    if _sparse_gather_profitable(grad_var, n_max, world_size):
                        agreed_sparse[order_id] = (n_max, bool(b0))
                        agreed_sparse_equal[order_id] = all(
                            int(gathered[r, idx_i, 0]) == n0 for r in range(1, world_size)
                        )
        state.sparse_scatter_specs = agreed_sparse
        state.sparse_scatter_equal = agreed_sparse_equal
        indices = sorted(range(len(pending)), key=lambda i: (estimates[i], -pending[i][0]))
        ordered = [pending[i][0] for i in indices]
        tensor = target.tensor(ordered, dtype=target.int64, device=device_str)
        agreed = ops.nccl_broadcast(tensor, 0).cpu().numpy().reshape(-1).tolist()
        if sorted(agreed) != sorted(order for order, _, _ in pending):
            raise RuntimeError('DDP bucket order does not cover the same parameters on every rank')
        state.bucket_param_order = tuple(int(order) for order in agreed)
        if cap_estimates is not None and any(has_base for _, has_base in agreed_sparse.values()):
            # For tied embeddings whose dense base (e.g. lm_head grad) is ready at
            # the start of backward, order the captured sparse plan by the base so
            # its reduction overlaps with the full backward pass while keeping
            # eager mode's full-gradient bucket_param_order untouched.
            eff_estimates = [
                cap_estimates[i] if (pending[i][0] in agreed_sparse and agreed_sparse[pending[i][0]][1]) else estimates[i]
                for i in range(len(pending))
            ]
            cap_indices = sorted(range(len(pending)), key=lambda i: (eff_estimates[i], -pending[i][0]))
            cap_ordered = [pending[i][0] for i in cap_indices]
            cap_tensor = target.tensor(cap_ordered, dtype=target.int64, device=device_str)
            cap_agreed = ops.nccl_broadcast(cap_tensor, 0).cpu().numpy().reshape(-1).tolist()
            state.captured_bucket_param_order = tuple(int(order) for order in cap_agreed)
        else:
            state.captured_bucket_param_order = state.bucket_param_order
    if bucketed and (capturing or eager_buckets):
        order = getattr(state, 'bucket_param_order', None)
        cap_order = getattr(state, 'captured_bucket_param_order', order)
        lookup = {index: grad for index, grad, _ in pending}
        if order is not None and set(order) == set(lookup):
            gradients = [lookup[index] for index in order]
            if capturing:
                step_capture.guard(lambda s=state: (
                    s.bucket_param_order,
                    getattr(s, 'captured_bucket_param_order', None),
                    getattr(s, 'sparse_scatter_specs', None),
                ))
        elif capturing:
            gradients = [grad for _, grad, _ in reversed(pending)]
        else:
            gradients = None
        if gradients is not None:
            nccl_mod = getattr(owner.jt.compile_extern, 'nccl', None)
            total_grad_bytes = sum(g.nbytes for g in gradients)
            if eager_buckets:
                cap = getattr(state, 'eager_bucket_cap_bytes', cap)
                first_bucket = getattr(state, 'eager_first_bucket_bytes', None)
                if first_bucket is None and total_grad_bytes >= (1 << 30):
                    first_bucket = 1 << 20
            else:
                first_bucket = getattr(state, 'first_bucket_bytes', None)
                if first_bucket is not None and total_grad_bytes >= (1 << 30):
                    cap = max(cap, 64 << 20)
            sparse_specs = getattr(state, 'sparse_scatter_specs', None) if cap_order is not None else None
            if sparse_specs:
                world_size = owner._collectives._world_size()
                decompose = getattr(nccl_mod, 'nccl_decompose_sparse_scatter', None) if nccl_mod is not None else None
                scatter_add = getattr(nccl_mod, 'nccl_scatter_add_inplace', None) if nccl_mod is not None else None
                buckets_sparse = getattr(nccl_mod, 'nccl_all_reduce_buckets_sparse', None) if nccl_mod is not None else None
                host_ag = getattr(nccl_mod, 'nccl_host_allgather_int64', None) if nccl_mod is not None else None
                can_run_sparse = (
                    callable(decompose)
                    and callable(scatter_add)
                    and callable(getattr(ops, 'nccl_all_gather', None))
                    and (capturing or callable(buckets_sparse))
                )
                if can_run_sparse:
                    sparse_orders = [ord_id for ord_id in cap_order if ord_id in sparse_specs]
                    local_parts = {}
                    local_lens = []
                    for ord_id in sparse_orders:
                        grad_var = lookup[ord_id]
                        _spec_n, spec_has_base = sparse_specs[ord_id]
                        parts = decompose(grad_var, world_size)
                        if len(parts) in (2, 3) and (len(parts) == 3) == spec_has_base:
                            local_parts[ord_id] = parts
                            local_lens.append(int(parts[0].numel()))
                        else:
                            local_lens.append(-1)
                    gathered_lens = (
                        list(host_ag(local_lens))
                        if (sparse_orders and callable(host_ag)) else []
                    )
                    sparse_equal = getattr(state, 'sparse_scatter_equal', {})
                    active_sparse = {}
                    if len(gathered_lens) == world_size * len(sparse_orders):
                        stride = len(sparse_orders)
                        for k, ord_id in enumerate(sparse_orders):
                            col = [int(gathered_lens[r * stride + k]) for r in range(world_size)]
                            if min(col) > 0:
                                n_max = max(col)
                                grad_var = lookup[ord_id]
                                idx_dsize = int(local_parts[ord_id][0].element_size())
                                if _sparse_gather_profitable(grad_var, n_max, world_size, idx_dsize):
                                    active_sparse[ord_id] = (n_max, sparse_specs[ord_id][1], local_parts[ord_id])
                    else:
                        # Fallback without local host SHM: require equal static length from step 0.
                        for k, ord_id in enumerate(sparse_orders):
                            spec_n, spec_has_base = sparse_specs[ord_id]
                            if (sparse_equal.get(ord_id, True)
                                    and local_lens[k] == spec_n
                                    and ord_id in local_parts):
                                active_sparse[ord_id] = (spec_n, spec_has_base, local_parts[ord_id])
                    if active_sparse:
                        dense_targets, dense_tensors, sparse_targets, sparse_gathers = [], [], [], []
                        detach_pairs = []
                        for ord_id in cap_order:
                            grad_var = lookup[ord_id]
                            entry = active_sparse.get(ord_id)
                            if entry is None:
                                dense_targets.append(grad_var)
                                dense_tensors.append(grad_var)
                                continue
                            target_n, has_base, parts = entry
                            shape = tuple(grad_var.shape)
                            if has_base:
                                base_pos = len(dense_tensors)
                                dense_targets.append(None)
                                dense_tensors.append(parts[2])
                                detach_pairs.append((grad_var, parts[2]))
                            else:
                                base_pos = None
                                detach_pairs.append((grad_var, parts[1]))
                            sparse_targets.append(grad_var)
                            sparse_gathers.append((parts[0], parts[1], shape, base_pos, target_n))
                        # Release the original SetitemOp output reference before
                        # constructing nccl_all_reduce_many so tied base tensors
                        # have a single consumer and reduce in place with 0 extra VRAM.
                        for grad_var, keep_var in detach_pairs:
                            grad_var.assign(keep_var)
                        if capturing:
                            padded_gathers = []
                            for idx_var, val_var, shape, base_pos, target_n in sparse_gathers:
                                p_idx, p_val = _pad_sparse_tensors(
                                    owner.jt, idx_var, val_var, shape, target_n, inv_world=None)
                                padded_gathers.append((p_idx, p_val, shape, base_pos))
                            dense_out, sparse_out = owner._collectives._all_reduce_mean_bucketed(
                                dense_tensors, cap, grouped=False,
                                first_bucket_bytes=first_bucket, inplace_inputs=True,
                                sparse_gathers=padded_gathers)
                        else:
                            inv_world = 1.0 / world_size
                            sparse_idx_vars, sparse_val_vars = [], []
                            for idx_var, val_var, shape, _base_pos, target_n in sparse_gathers:
                                p_idx, p_val = _pad_sparse_tensors(
                                    owner.jt, idx_var, val_var, shape, target_n, inv_world=inv_world)
                                sparse_idx_vars.append(p_idx)
                                sparse_val_vars.append(p_val)
                            bucket_sizes = _build_bucket_sizes(dense_tensors, cap, first_bucket)
                            joined = list(buckets_sparse(
                                dense_tensors, bucket_sizes,
                                sparse_idx_vars, sparse_val_vars, True))
                            dense_count = len(dense_tensors)
                            dense_out = joined[:dense_count]
                            sparse_out = []
                            cursor = dense_count
                            for _idx_var, _val_var, shape, base_pos, _target_n in sparse_gathers:
                                w_idx = joined[cursor]
                                w_val = joined[cursor + 1]
                                cursor += 2
                                if base_pos is not None:
                                    base_ready = dense_out[base_pos]
                                else:
                                    base_ready = owner.jt.zeros(shape, dtype=w_val.dtype)
                                sparse_out.append(scatter_add(base_ready, w_idx, w_val))
                        for grad_var, value in zip(dense_targets, dense_out):
                            if grad_var is not None:
                                grad_var.assign(value)
                        for grad_var, value in zip(sparse_targets, sparse_out):
                            grad_var.assign(value)
                        return
            reduced = owner._collectives._all_reduce_mean_bucketed(
                gradients, cap, grouped=eager_buckets,
                first_bucket_bytes=first_bucket, inplace_inputs=True)
            for grad, value in zip(gradients, reduced):
                grad.assign(value)
            return
    gradients = [grad for _, grad, _ in pending]
    reduced = owner._collectives._all_reduce_mean_many(gradients)
    for grad, value in zip(gradients, reduced):
        grad.assign(value)
