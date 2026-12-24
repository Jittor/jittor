"""Torch tensor distributed ownership."""
from contextlib import contextmanager
from contextvars import ContextVar


_EAGER_BUCKETS = ContextVar("jittor_eager_ddp_buckets", default=False)
_HCCL_OVERLAP_BUCKETS = ContextVar("jittor_hccl_overlap_ddp_buckets", default=False)


def _has_cuda_ddp_gradients(leaves):
    for leaf in leaves:
        state = getattr(leaf, '_jittor_ddp_state', None)
        if (state is not None and state.sync_enabled
                and getattr(state, "process_group", None) is None
                and not getattr(state, "find_unused_parameters", False)
                and leaf.device.type in ('cuda', 'npu')):
            return True
    return False


@contextmanager
def _ddp_backward_bucket_scope(leaves, create_graph):
    from importlib import import_module
    from jittor._runtime import step_capture

    owner = import_module(__package__)
    jt = owner.jt
    nccl = getattr(jt.compile_extern, 'nccl', None)
    hccl = jt.compile_extern.get_library("hccl") if hasattr(jt.compile_extern, "get_library") else None
    has_nccl_buckets = callable(getattr(nccl, 'nccl_all_reduce_buckets', None))
    has_hccl_buckets = (
        not has_nccl_buckets
        and callable(getattr(hccl, 'hccl_ddp_all_reduce_buckets', None))
    )
    if (create_graph or not jt.flags.lazy_execution or jt.flags.keep_graph
            or step_capture.tracing()
            or not (has_nccl_buckets or has_hccl_buckets)
            or owner._collectives._world_size() <= 1
            or not _has_cuda_ddp_gradients(leaves)):
        yield
        return

    # Returning native gradient holders can trigger auto-flush. Keep their
    # producers available to the same plan as the buckets and final join.
    # Keep NCCL's _EAGER_BUCKETS isolated from HCCL's _HCCL_OVERLAP_BUCKETS so
    # NCCL/CUDA backward batching and bucket scheduling remain untouched.
    bucket_var = _HCCL_OVERLAP_BUCKETS if has_hccl_buckets else _EAGER_BUCKETS
    with jt.flag_scope(auto_flush_ops=0, async_flush_ops=0):
        token = bucket_var.set(True)
        try:
            yield
        finally:
            bucket_var.reset(token)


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


def _ddp_state_sort_key(state):
    ordinal = getattr(state, "instance_ordinal", None)
    return (ordinal is None, ordinal if ordinal is not None else 0)


def _ddp_collective_dep_target(owner, reduced, contrib, label):
    if not isinstance(reduced, owner.jt.Var) or getattr(reduced, "is_finished", False):
        return None
    # Two-op averages (e.g. nccl_all_reduce(..., "sum") / world_size) wrap the
    # collective output in a trailing binary scale op; attach the control edge
    # to the collective output itself when present, otherwise to `reduced`.
    try:
        op_name = reduced._producer_name() if callable(getattr(reduced, "_producer_name", None)) else ""
        if op_name == "binary":
            inner = reduced._input(0)
            if (isinstance(inner, owner.jt.Var) and inner is not contrib
                    and not getattr(inner, "is_finished", False)):
                return inner
    except owner.EXPECTED as exc:
        owner.swallowed(label, exc)
    return reduced


def _ddp_chain_collective_dep(owner, reduced, contrib, dep, label, hint=None):
    target = _ddp_collective_dep_target(owner, reduced, contrib, label)
    if target is None:
        return dep
    live_dep = [v for v in dep if isinstance(v, owner.jt.Var) and not getattr(v, "is_finished", False)]
    if live_dep:
        try:
            target._add_dependency(live_dep)
        except owner.EXPECTED as exc:
            owner.swallowed(label, exc, hint)
            return live_dep
    return [target]


def _ddp_all_reduce_unused_state(owner, state, dep=None):
    jt = owner.jt
    from jittor import distributed as _dist
    group = getattr(state, "process_group", None)
    dep = [
        v for v in (dep or ())
        if isinstance(v, jt.Var) and not getattr(v, "is_finished", False)
    ]
    params = [
        p for p in getattr(state, "parameters", ())
        if isinstance(p, jt.Var) and getattr(p, "requires_grad", not p.is_stop_grad())
    ]
    if not params:
        return dep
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
    if dep:
        _ddp_chain_collective_dep(
            owner,
            reduced_mask,
            mask_var,
            dep,
            "torch/installers/tensor.py _ddp_all_reduce_unused_state: "
            "reduced_mask collective ordering chain",
        )
    global_used = reduced_mask.numpy().reshape(-1)
    # Drop any dependencies already materialized by reduced_mask.numpy(), while
    # preserving still-pending dependencies (e.g. when reduced_mask was eager).
    dep = [v for v in dep if not getattr(v, "is_finished", False)]
    for idx, p in enumerate(params):
        grad = getattr(p, "_torch_grad", None)
        had_local = isinstance(grad, jt.Var)
        contrib = grad if had_local else _ddp_zero_like_param(jt, p)
        reduced = _ddp_all_reduce_one(owner, contrib, state)
        dep = _ddp_chain_collective_dep(
            owner,
            reduced,
            contrib,
            dep,
            "torch/installers/tensor.py _ddp_all_reduce_unused_state: "
            "reduced collective ordering chain",
        )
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
            dep = [v for v in dep if not getattr(v, "is_finished", False)]
    return dep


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
        use_acl = bool(getattr(getattr(_owner.jt, 'compiler', None), 'has_acl', False))
        cuda_parameters = cuda_parameters and (
            leaf.placement_backend == 1
            or (leaf.device.type == 'cuda' and not use_acl))
        acl_parameters = acl_parameters and (
            leaf.placement_backend == 2
            or leaf.device.type in ('npu', 'acl')
            or (leaf.device.type == 'cuda' and use_acl))
    if len(unused_states) > 1:
        unused_states.sort(key=_ddp_state_sort_key)
    dep = []
    for state in unused_states:
        next_dep = (
            _ddp_all_reduce_unused_state(_owner, state, dep=dep)
            if dep else _ddp_all_reduce_unused_state(_owner, state)
        )
        if next_dep is not None:
            dep = list(next_dep)
    if not pending:
        return
    pending.sort(key=lambda item: (_ddp_state_sort_key(item[2]), item[0]))
    live_unused_dep = [
        v for v in dep
        if isinstance(v, _owner.jt.Var) and not getattr(v, "is_finished", False)
    ]
    if cuda_parameters and not has_custom_group:
        ops = getattr(_owner.jt.compile_extern, 'nccl_ops', None)
        if ops is not None and callable(getattr(ops, 'nccl_all_reduce_many', None)):
            if live_unused_dep:
                _owner.jt.sync(live_unused_dep, False, False)
            _ddp_all_reduce_grouped(pending)
            return
    if acl_parameters and not has_custom_group:
        hccl_ops = getattr(_owner.jt.compile_extern, 'hccl_ops', None)
        world_size = int(getattr(_owner.jt.compile_extern, 'world_size', 1) or 1)
        if (hccl_ops is not None and world_size > 1
                and callable(getattr(hccl_ops, 'hccl_all_reduce', None))):
            if live_unused_dep:
                _owner.jt.sync(live_unused_dep, False, False)
            _ddp_all_reduce_hccl_bucketed(_owner, pending, hccl_ops, world_size)
            return
    dep = live_unused_dep
    for _order, grad, state in pending:
        reduced = _ddp_all_reduce_one(_owner, grad, state)
        dep = _ddp_chain_collective_dep(
            _owner,
            reduced,
            grad,
            dep,
            "torch/installers/tensor.py _ddp_all_reduce_grads: "
            "collective ordering chain",
            "the all-reduces may be scheduled in a different order "
            "on different ranks",
        )
        grad.assign(reduced)


def _build_hccl_bucket_schedule(ordered_pending, bucket_bytes, first_limit, eff_max_tensors):
    """Partition non-empty ``ordered_pending`` entries into homogeneous-dtype HCCL buckets.

    Returns ``(ordered_orders, bucket_lengths)`` where ``ordered_orders`` lists
    each non-empty parameter's ``_jittor_ddp_order`` in exact bucket order and
    ``bucket_lengths`` lists the tensor count of each bucket.
    """
    buckets = []
    cur_orders, cur_dtype, cur_size = [], None, 0
    limit = first_limit
    for order, grad, _state in ordered_pending:
        count = int(grad.numel())
        if count == 0:
            continue
        order_id = int(order)
        key = str(grad.dtype)
        size = int(grad.nbytes)
        if cur_orders and (
                key != cur_dtype
                or (cur_size + size > limit and (limit == bucket_bytes or cur_size * 2 >= limit))
                or len(cur_orders) >= eff_max_tensors):
            buckets.append(cur_orders)
            cur_orders, cur_dtype, cur_size = [], None, 0
            limit = min(bucket_bytes, 4 * limit)
        if size >= bucket_bytes:
            if cur_orders and cur_dtype == key and cur_size < (bucket_bytes // 2) and len(cur_orders) < eff_max_tensors:
                cur_orders.append(order_id)
                buckets.append(cur_orders)
                cur_orders, cur_dtype, cur_size = [], None, 0
            else:
                if cur_orders:
                    buckets.append(cur_orders)
                    cur_orders, cur_dtype, cur_size = [], None, 0
                buckets.append([order_id])
            limit = bucket_bytes
            continue
        if cur_dtype is None:
            cur_dtype = key
        cur_orders.append(order_id)
        cur_size += size
        if cur_size >= limit or len(cur_orders) >= eff_max_tensors:
            buckets.append(cur_orders)
            cur_orders, cur_dtype, cur_size = [], None, 0
            limit = min(bucket_bytes, 4 * limit)
    if cur_orders:
        buckets.append(cur_orders)
    ordered_orders = tuple(o for b in buckets for o in b)
    bucket_lengths = tuple(len(b) for b in buckets)
    return ordered_orders, bucket_lengths


def _encode_hccl_bucket_schedule(ordered_orders, bucket_lengths):
    """Encode ``(ordered_orders, bucket_lengths)`` into a rank-invariant ``2*N + 1`` int64 list."""
    n = len(ordered_orders)
    k = len(bucket_lengths)
    payload = [0] * (2 * n + 1)
    payload[0] = k
    for i, blen in enumerate(bucket_lengths):
        payload[1 + i] = int(blen)
    for i, order_id in enumerate(ordered_orders):
        payload[1 + n + i] = int(order_id)
    return payload


def _decode_hccl_bucket_schedule(encoded, expected_orders, by_order):
    """Decode and validate a broadcast ``2*N + 1`` HCCL bucket schedule."""
    n = len(expected_orders)
    if len(encoded) != 2 * n + 1:
        return None
    k = int(encoded[0])
    if k <= 0 or k > n:
        return None
    bucket_lengths = tuple(int(encoded[1 + i]) for i in range(k))
    if any(blen <= 0 for blen in bucket_lengths) or sum(bucket_lengths) != n:
        return None
    agreed_orders = tuple(int(encoded[1 + n + i]) for i in range(n))
    if set(agreed_orders) != expected_orders:
        return None
    cursor = 0
    for blen in bucket_lengths:
        dt0 = str(by_order[agreed_orders[cursor]][1].dtype)
        for j in range(1, blen):
            if str(by_order[agreed_orders[cursor + j]][1].dtype) != dt0:
                return None
        cursor += blen
    return agreed_orders, bucket_lengths


def _materialize_hccl_buckets(schedule, by_order):
    agreed_orders, bucket_lengths = schedule
    buckets = []
    cursor = 0
    for blen in bucket_lengths:
        bucket = []
        for o in agreed_orders[cursor:cursor + blen]:
            grad = by_order[o][1]
            bucket.append((grad, int(grad.numel())))
        buckets.append(bucket)
        cursor += blen
    return buckets


def _ddp_all_reduce_hccl_bucketed(owner, pending, hccl_ops, world_size,
                                  bucket_bytes=None, max_bucket_tensors=256):
    """Pack same-dtype ACL gradients into backward-ordered HCCL buckets and overlap.

    On the first non-captured step of a DDP instance, inspects the lazy backward
    graph via ``_gradient_producer_orders`` before any sync and broadcasts rank
    0's complete bucket schedule (parameter order + exact bucket boundaries) via
    ``hccl_broadcast`` so every rank executes the exact same collective count and
    sizes even if rank-local bucket cap settings differ. Subsequent steps
    materialize and launch each bucket as its backward producers complete,
    overlapping ``HcclAllReduce``, in-place averaging, and unpack on
    ``comm_stream`` with the remaining backward compute on ``aclstream``.
    """
    from jittor._core.dtypes import dtype_name as _dtype_name
    from jittor._core.var import device_scope_like
    from jittor._runtime import step_capture
    jt = owner.jt
    collectives = owner._collectives
    with jt.no_grad():
        non_empty = [item for item in pending if int(item[1].numel()) > 0]
        if not non_empty:
            return
        state = non_empty[0][2]
        same_state = state is not None and all(item[2] is state for item in non_empty)
        if not same_state and all(item[2] is not None for item in non_empty):
            # Multiple distinct DDP instances in the same backward pass each
            # number _jittor_ddp_order from 0. Partition per DDP instance and
            # order instances by their rank-stable construction ordinal
            # (instance_ordinal) and parameters by parameter_order so every
            # rank issues collectives in the exact same logical sequence even
            # if local leaf enumeration differs across ranks.
            by_state_id = {}
            state_entries = []
            for item in non_empty:
                st = item[2]
                sid = id(st)
                if sid not in by_state_id:
                    by_state_id[sid] = []
                    ordinal = getattr(st, "instance_ordinal", None)
                    state_entries.append((
                        0 if ordinal is not None else 1,
                        int(ordinal) if ordinal is not None else len(state_entries),
                        len(state_entries),
                        sid,
                    ))
                by_state_id[sid].append(item)
            state_entries.sort()
            for _, _, _, sid in state_entries:
                items = sorted(by_state_id[sid], key=lambda it: int(it[0]))
                _ddp_all_reduce_hccl_bucketed(
                    owner, items, hccl_ops, world_size,
                    bucket_bytes=bucket_bytes,
                    max_bucket_tensors=max_bucket_tensors,
                )
            return

        by_order = {int(item[0]): item for item in non_empty}
        unique_orders = len(by_order) == len(non_empty)
        expected_orders = set(by_order)

        groups = {getattr(s, "process_group", None) for _, _, s in non_empty}
        resolved_group_id = None
        if groups == {None}:
            resolved_group_id = 0
        elif len(groups) == 1:
            pg = next(iter(groups))
            if (getattr(pg, "_backend_kind", None) == "hccl"
                    and isinstance(getattr(pg, "_backend_handle", None), int)
                    and pg._backend_handle >= 0):
                resolved_group_id = int(pg._backend_handle)
        capturing = bool(step_capture.active() or getattr(jt.flags, "keep_graph", 0))

        raw_ops = collectives._raw_collective_ops(jt, is_hccl=True)
        var_cls = raw_ops[1]
        mapped_concat = raw_ops[6]
        broadcast_op = raw_ops[7]
        binary_op = raw_ops[8]
        eff_max_tensors = max_bucket_tensors if mapped_concat is not None else min(max_bucket_tensors, 64)

        def _compute_local_limits(ordered_items):
            cap = bucket_bytes
            if cap is None:
                cap = int(getattr(state, "bucket_cap_bytes", 25 * 1024 * 1024)) if same_state else (25 << 20)
            cap = max(int(cap), 1 << 20)
            total_b = sum(int(g.nbytes) for _, g, _ in ordered_items)
            if same_state and getattr(state, "first_bucket_bytes", None) is not None:
                first_b = min(cap, int(state.first_bucket_bytes))
            elif total_b >= (32 << 20):
                first_b = min(cap, 2 << 20)
            else:
                first_b = cap
            return cap, first_b

        schedule = None
        if same_state and unique_orders:
            cached_sched = getattr(state, "hccl_bucket_schedule", None)
            if cached_sched is not None and len(cached_sched[0]) == len(non_empty):
                if set(cached_sched[0]) == expected_orders:
                    # Verify per-bucket dtype homogeneity before reusing cached schedule.
                    valid_cached = True
                    cursor = 0
                    for blen in cached_sched[1]:
                        if blen <= 0 or cursor + blen > len(cached_sched[0]):
                            valid_cached = False
                            break
                        dt0 = str(by_order[cached_sched[0][cursor]][1].dtype)
                        for j in range(1, blen):
                            if str(by_order[cached_sched[0][cursor + j]][1].dtype) != dt0:
                                valid_cached = False
                                break
                        if not valid_cached:
                            break
                        cursor += blen
                    if valid_cached and cursor == len(cached_sched[0]):
                        schedule = cached_sched

        # Discover and broadcast rank 0's complete bucket schedule (parameter order +
        # exact bucket lengths) once during warmup so all ranks always run identical
        # collective counts & sizes even when local bucket caps differ.
        if (schedule is None and same_state and unique_orders and not capturing
                and resolved_group_id is not None
                and callable(getattr(hccl_ops, "hccl_broadcast", None))):
            if len(non_empty) > 1 and callable(getattr(jt.core, "_gradient_producer_orders", None)):
                estimates = jt.core._gradient_producer_orders([g for _, g, _ in non_empty])
                if len(set(estimates)) > 1:
                    ranked = sorted(range(len(non_empty)), key=lambda i: (estimates[i], i))
                else:
                    ranked = list(range(len(non_empty) - 1, -1, -1))
                local_ordered = [non_empty[i] for i in ranked]
            else:
                local_ordered = list(non_empty)
            cap, first_b = _compute_local_limits(local_ordered)
            local_orders, local_lens = _build_hccl_bucket_schedule(
                local_ordered, cap, first_b, eff_max_tensors
            )
            payload = _encode_hccl_bucket_schedule(local_orders, local_lens)
            with device_scope_like(non_empty[0][1]):
                sched_var = jt.array(payload, dtype="int64").stop_grad()
                agreed = hccl_ops.hccl_broadcast(sched_var, 0, resolved_group_id).numpy().reshape(-1)
            decoded = _decode_hccl_bucket_schedule(agreed, expected_orders, by_order)
            if decoded is not None:
                state.hccl_bucket_param_order = decoded[0]
                state.hccl_bucket_schedule = decoded
                schedule = decoded

        if not unique_orders:
            # Never collapse duplicate order keys through by_order; key by
            # positional index so every gradient is preserved exactly once.
            indexed_items = [(idx, g, s) for idx, (_, g, s) in enumerate(non_empty)]
            by_pos = {idx: item for idx, item in enumerate(indexed_items)}
            cap, first_b = _compute_local_limits(indexed_items)
            schedule = _build_hccl_bucket_schedule(indexed_items, cap, first_b, eff_max_tensors)
            buckets = _materialize_hccl_buckets(schedule, by_pos)
        else:
            if schedule is None:
                ordered_items = non_empty
                if same_state:
                    cached_order = getattr(state, "hccl_bucket_param_order", None)
                    if cached_order is not None and len(cached_order) == len(non_empty) and set(cached_order) == expected_orders:
                        ordered_items = [by_order[o] for o in cached_order]
                cap, first_b = _compute_local_limits(ordered_items)
                schedule = _build_hccl_bucket_schedule(ordered_items, cap, first_b, eff_max_tensors)
            buckets = _materialize_hccl_buckets(schedule, by_order)
        if not buckets:
            return
        inv_world = 1.0 / float(world_size)
        if resolved_group_id is not None and not getattr(jt.flags, "keep_graph", 0):
            hccl_lib = jt.compile_extern.get_library("hccl")
            fast_ddp = getattr(hccl_lib, "hccl_ddp_all_reduce_buckets", None) if hccl_lib is not None else None
            if callable(fast_ddp):
                flat_grads = [g for b in buckets for g, _ in b]
                bucket_sizes = [len(b) for b in buckets]
                if fast_ddp(flat_grads, bucket_sizes, inv_world, resolved_group_id):
                    return
        scale_by_key = {}
        dep = []
        for bucket in buckets:
            flat, raw_bucket = collectives._pack_flat_bucket([g for g, _ in bucket], raw_ops)
            reduced = hccl_ops.hccl_all_reduce(flat, "sum")
            if not reduced.is_finished:
                reduced.stop_fuse()
                if dep:
                    reduced._add_dependency(dep)
                dep = [reduced]
            dt = _dtype_name(reduced.dtype)
            dev_id = int(getattr(reduced, "device_id", -1))
            skey = (dt, dev_id)
            scale = scale_by_key.get(skey)
            if scale is None:
                with device_scope_like(reduced):
                    if dt == "bfloat16":
                        scale = jt.array(inv_world, dtype="float32").cast("bfloat16").stop_grad()
                    else:
                        scale = jt.array(inv_world, dtype=dt).stop_grad()
                scale_by_key[skey] = scale
            if (raw_bucket and isinstance(reduced, var_cls)
                    and broadcast_op is not None and binary_op is not None):
                averaged = binary_op(reduced, broadcast_op(scale, reduced.shape), "multiply")
            else:
                averaged = reduced * scale
            unpacked = collectives._unpack_flat_bucket(
                averaged, [(g.shape, cnt) for g, cnt in bucket], raw_ops, raw_bucket
            )
            for (g, _cnt), piece in zip(bucket, unpacked):
                g.assign(piece)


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
