"""Torch tensor distributed ownership."""
from contextlib import contextmanager
from contextvars import ContextVar


_EAGER_BUCKETS = ContextVar("jittor_eager_ddp_buckets", default=False)


def _has_cuda_ddp_gradients(leaves):
    for leaf in leaves:
        state = getattr(leaf, '_jittor_ddp_state', None)
        if state is not None and state.sync_enabled and leaf.device.type == 'cuda':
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
    pending = []
    cuda_parameters = True
    for leaf in leaves:
        state = getattr(leaf, "_jittor_ddp_state", None)
        if state is None or not getattr(state, "sync_enabled", False):
            continue
        order = getattr(leaf, "_jittor_ddp_order", None)
        grad = getattr(leaf, "_torch_grad", None)
        if order is None or not isinstance(grad, _owner.jt.Var):
            continue
        pending.append((order, grad, state))
        # A lazy native gradient may not yet have resident device storage.
        # The parameter's declared device is authoritative for DDP placement.
        cuda_parameters = cuda_parameters and (
            leaf.placement_backend == 1 or leaf.device.type == 'cuda')
    if not pending:
        return
    pending.sort(key=lambda item: item[0])
    if cuda_parameters:
        ops = getattr(_owner.jt.compile_extern, 'nccl_ops', None)
        if ops is not None and callable(getattr(ops, 'nccl_all_reduce_many', None)):
            _ddp_all_reduce_grouped(pending)
            return
    dep = []
    for _order, grad, _state in pending:
        grad.assign(_owner._collectives._all_reduce_mean(grad))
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
        if spec_rows is not None:
            spec_tensor = target.tensor(spec_rows, dtype=target.int64, device=device_str)
            gathered = ops.nccl_all_gather(spec_tensor).cpu().numpy().reshape((world_size, len(pending), 2))
            for idx_i, (order_id, _, _) in enumerate(pending):
                n0 = int(gathered[0, idx_i, 0])
                b0 = int(gathered[0, idx_i, 1])
                if n0 > 0 and all(
                    int(gathered[r, idx_i, 0]) == n0 and int(gathered[r, idx_i, 1]) == b0
                    for r in range(1, world_size)
                ):
                    agreed_sparse[order_id] = (n0, bool(b0))
        state.sparse_scatter_specs = agreed_sparse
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
        cap_order = getattr(state, 'captured_bucket_param_order', order) if capturing else order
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
            if eager_buckets:
                cap = getattr(state, 'eager_bucket_cap_bytes', cap)
                first_bucket = getattr(state, 'eager_first_bucket_bytes', None)
            else:
                first_bucket = getattr(state, 'first_bucket_bytes', None)
                if first_bucket is not None and sum(g.nbytes for g in gradients) >= (1 << 30):
                    cap = max(cap, 64 << 20)
            sparse_specs = getattr(state, 'sparse_scatter_specs', None) if capturing and cap_order is not None else None
            if sparse_specs:
                world_size = owner._collectives._world_size()
                nccl_mod = getattr(owner.jt.compile_extern, 'nccl', None)
                decompose = getattr(nccl_mod, 'nccl_decompose_sparse_scatter', None) if nccl_mod is not None else None
                scatter_add = getattr(nccl_mod, 'nccl_scatter_add_inplace', None) if nccl_mod is not None else None
                if callable(decompose) and callable(scatter_add) and callable(getattr(ops, 'nccl_all_gather', None)):
                    dense_targets, dense_tensors, sparse_targets, sparse_gathers = [], [], [], []
                    detach_pairs = []
                    matched = True
                    for ord_id in cap_order:
                        grad_var = lookup[ord_id]
                        spec = sparse_specs.get(ord_id)
                        if spec is None:
                            dense_targets.append(grad_var)
                            dense_tensors.append(grad_var)
                            continue
                        spec_numel, spec_has_base = spec
                        parts = decompose(grad_var, world_size)
                        if (len(parts) not in (2, 3)
                                or int(parts[0].numel()) != spec_numel
                                or (len(parts) == 3) != spec_has_base):
                            matched = False
                            break
                        shape = tuple(grad_var.shape)
                        if spec_has_base:
                            base_pos = len(dense_tensors)
                            dense_targets.append(None)
                            dense_tensors.append(parts[2])
                            detach_pairs.append((grad_var, parts[2]))
                        else:
                            base_pos = None
                            detach_pairs.append((grad_var, parts[1]))
                        sparse_targets.append(grad_var)
                        sparse_gathers.append((parts[0], parts[1], shape, base_pos))
                    if matched and sparse_gathers:
                        # Release the original SetitemOp output reference before
                        # constructing nccl_all_reduce_many so tied base tensors
                        # have a single consumer and reduce in place with 0 extra VRAM.
                        for grad_var, keep_var in detach_pairs:
                            grad_var.assign(keep_var)
                        dense_out, sparse_out = owner._collectives._all_reduce_mean_bucketed(
                            dense_tensors, cap, grouped=False,
                            first_bucket_bytes=first_bucket, inplace_inputs=True,
                            sparse_gathers=sparse_gathers)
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
