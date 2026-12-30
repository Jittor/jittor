"""Rank/world queries and the two collectives the sharded paths are built on.

These lived in ``fsdp2/common.py``, whose docstring already called them
"low-level collective helpers" -- but nothing about ``_all_gather_shards`` is
specific to FSDP, and ``compat/torch/installers/distributed.py`` was reaching
*up* into ``fsdp2.common`` to borrow it for ``all_gather``,
``all_gather_object`` and ``all_gather_into_tensor``. That made the distributed
installer depend on FSDP2, the exact inversion of the intended layering
(``core -> tensor -> nn/optim -> distributed -> fsdp``).

Both sides now depend on this module instead, which depends on nothing but
jittor itself. ``fsdp2.common`` re-exports every name here, so the FSDP2 code
that says ``common._all_gather_shards(...)`` keeps working unchanged.
"""

from __future__ import absolute_import

import os

import jittor as jt

from .diagnostics import EXPECTED, swallowed

__all__ = ["_world_size", "_rank", "_in_true_distributed", "_nccl_ops",
           "_slice_flat", "_all_gather_shards", "_reduce_scatter_padded",
           "_all_reduce_mean", "_broadcast_from_rank0", "_reduce_scalar"]


def _world_size():
    # Deliberately not wrapped in try/except. If jittor's world_size cannot be
    # read, returning 1 here does not degrade gracefully -- it turns an N-rank
    # job into N independent single-rank jobs that each train the full model and
    # never exchange anything, which looks like it is working. 6.B04.
    return int(getattr(jt, "world_size", 1))


def _rank():
    # Same reasoning as _world_size: a swallowed error here makes every rank
    # believe it is rank 0 and shard identically.
    return int(getattr(jt, "rank", 0))


def _in_true_distributed():
    return _world_size() > 1 and (
        os.environ.get("JT_NCCL_WORLD_SIZE") is not None
        or os.environ.get("OMPI_COMM_WORLD_SIZE") is not None
        or getattr(jt, "in_mpi", False)
    )


def _nccl_ops():
    """NCCL, setting it up on demand if this is a real multi-rank CUDA job.

    The shim's preflight used to default ``use_nccl=0`` unconditionally, and
    ``compile_extern.setup_nccl()`` reads that variable once, during ``import
    jittor``. The only other place setting it back (installers/distributed.py)
    runs after that import. So under ``import jittor as torch`` NCCL was always
    absent and every FSDP2 shard gather raised "Jittor NCCL all_gather is not
    available": FSDP2 could not run multi-rank in torch mode at all.

    That is fixed where it belongs -- shim/preflight.py now leaves NCCL on when
    the launcher says there is more than one rank, before the core loads.
    """
    try:
        ops = getattr(jt.compile_extern, "nccl_ops", None)
        if ops is not None:
            return ops
        if os.environ.get("JT_NCCL_WORLD_SIZE") is None:
            return None
        # Only the MPI-free rendezvous is set up from here, and only because
        # that launcher sets its variable after the shim's preflight has run.
        # NCCL is otherwise decided in shim/preflight.py, *before* the core is
        # imported, which is the only safe place: `setup_nccl()` reads
        # `use_nccl` once during that import, and initialising a communicator
        # any later -- from inside a collective, underneath a graph that is
        # already executing -- kills the next matmul with
        # CUBLAS_STATUS_EXECUTION_FAILED.
        os.environ.setdefault("use_nccl", "1")
        setup = getattr(jt.compile_extern, "setup_nccl", None)
        if callable(setup):
            setup()
        return getattr(jt.compile_extern, "nccl_ops", None)
    except EXPECTED as exc:
        swallowed("collectives.py _nccl_ops: setting NCCL up for a %d-rank "
                  "CUDA job" % _world_size(), exc,
                  "the sharded collectives will refuse instead of running")
        return None


def _slice_flat(flat, start, length):
    start = int(start)
    length = int(length)
    return flat[start:start + length]


def _all_gather_shards(local_shard):
    # On one rank the gather is the local shard itself. Say so before reaching
    # for a collective: ``fully_shard`` on a single process is a supported
    # configuration -- it is how the FSDP2 paths in ms-swift and verl run on
    # CPU -- and demanding NCCL there turns a no-op into a hard failure.
    if _world_size() <= 1:
        return local_shard
    if not jt.flags.use_cuda:
        from jittor import distributed
        if distributed.get_backend() in ("mpi", "gloo"):
            return distributed.all_gather(local_shard)
    ops = _nccl_ops()
    if ops is not None and callable(getattr(ops, "nccl_all_gather", None)):
        return ops.nccl_all_gather(local_shard)
    hops = getattr(jt.compile_extern, "hccl_ops", None)
    if hops is not None and callable(getattr(hops, "hccl_all_gather", None)):
        return hops.hccl_all_gather(local_shard)
    if callable(getattr(local_shard, "mpi_all_gather", None)):
        return local_shard.mpi_all_gather()
    raise RuntimeError("Jittor NCCL/HCCL all_gather is not available; launch with distributed HCCL/NCCL")


def _reduce_scatter_padded(full_grad):
    # Likewise the identity on one rank: nothing to reduce against, and rank 0's
    # shard is the whole padded gradient.
    if _world_size() <= 1:
        return full_grad
    ops = _nccl_ops()
    if ops is not None and callable(getattr(ops, "nccl_reduce_scatter", None)):
        return ops.nccl_reduce_scatter(full_grad)
    hops = getattr(jt.compile_extern, "hccl_ops", None)
    if hops is not None and callable(getattr(hops, "hccl_reduce_scatter", None)):
        return hops.hccl_reduce_scatter(full_grad)
    # Correct fallback for environments with all_reduce but without native
    # reduce_scatter.  It communicates more than needed, but preserves semantics.
    reduced = full_grad.mpi_all_reduce("sum")
    shard = int(reduced.shape[0]) // max(_world_size(), 1)
    return _slice_flat(reduced, _rank() * shard, shard)


def _all_reduce_mean(var):
    """Average ``var`` across every rank. The identity on one rank."""
    if _world_size() <= 1:
        return var
    if not callable(getattr(var, "mpi_all_reduce", None)):
        raise RuntimeError(
            "this Jittor build has no mpi_all_reduce, so gradients cannot be "
            "synchronised across the %d ranks it was launched with. Build "
            "with MPI (mpicc on PATH at build time) or launch with NCCL."
            % _world_size())
    return var.mpi_all_reduce("mean")


def _all_reduce_mean_many(variables):
    """Group CUDA averages in one replayable op, retaining dtype semantics."""
    variables = list(variables)
    if not variables or _world_size() <= 1:
        return variables
    ops = _nccl_ops()
    grouped = getattr(ops, 'nccl_all_reduce_many', None) if ops is not None else None
    if callable(grouped):
        if all(str(value.dtype).rsplit('.', 1)[-1] in ('float32', 'bfloat16', 'float16') for value in variables):
            return grouped([value.contiguous() for value in variables], mean=True)
        reduced = grouped([value.contiguous() for value in variables])
        return [value / _world_size() for value in reduced]
    return [_all_reduce_mean(value) for value in variables]


def _all_reduce_mean_bucketed(variables, bucket_bytes, *, grouped=False,
                              first_bucket_bytes=None, inplace_inputs=False,
                              sparse_gathers=None):
    """Overlap ordered CUDA buckets, then publish only joined results."""
    from jittor._runtime.dispatch import select_kernel

    variables = list(variables)
    has_sparse = sparse_gathers is not None and len(sparse_gathers) > 0
    if (not variables and not has_sparse) or _world_size() <= 1:
        return (variables, []) if sparse_gathers is not None else variables
    ops = _nccl_ops()
    real_nccl = ops is not None and ops is getattr(jt.compile_extern, 'nccl_ops', None)
    nccl_mod = getattr(jt.compile_extern, 'nccl', None) if real_nccl else None
    wait_buckets = getattr(nccl_mod, 'nccl_wait_buckets', None) if nccl_mod is not None else None
    many_op = getattr(ops, 'nccl_all_reduce_many', None)
    first_dtype = str(variables[0].dtype).rsplit('.', 1)[-1] if variables else 'float32'
    use_many = (not grouped) and callable(many_op) and (
        real_nccl or first_dtype in ('bfloat16', 'float16'))
    split_on_overflow = grouped or use_many
    buckets, bucket, size = [], [], 0
    limit = first_bucket_bytes or bucket_bytes
    for value in variables:
        value_bytes = value.nbytes
        if (split_on_overflow and bucket and size + value_bytes > limit
                and (limit == bucket_bytes or size * 2 >= limit)):
            buckets.append(bucket)
            bucket, size = [], 0
            limit = min(bucket_bytes, 4 * limit)
        if value_bytes >= bucket_bytes:
            if bucket:
                buckets.append(bucket)
            buckets.append([value])
            bucket, size = [], 0
            limit = bucket_bytes
            continue
        bucket.append(value)
        size += value_bytes
        if size >= limit:
            buckets.append(bucket)
            bucket, size = [], 0
            limit = min(bucket_bytes, 4 * limit)
    if bucket:
        buckets.append(bucket)
    if grouped:
        nccl = jt.compile_extern.nccl
        if inplace_inputs:
            return nccl.nccl_all_reduce_buckets(
                variables, [len(bucket) for bucket in buckets], True)
        return nccl.nccl_all_reduce_buckets(
            variables, [len(bucket) for bucket in buckets])

    # Zero-copy grouped deferred NCCL all-reduces avoid packing copy kernels
    # and scratch buffers, reduce private gradients in place, and attach
    # per-bucket completion waits so early optimizer updates overlap with tail
    # communication (including inside CUDA Graph capture).
    if use_many:
        futures = []
        for bucket in buckets:
            with jt.flag_scope(node_order=1):
                pieces = [v if v._storage_is_contiguous() else v.contiguous() for v in bucket]
                if real_nccl:
                    vals = list(many_op(pieces, 0, True, True, inplace_inputs))
                else:
                    vals = list(many_op(pieces, 0, True, True))
                if futures and vals:
                    vals[0]._add_dependency([futures[-1]])
                futures.extend(vals)
        dense_count = len(futures)
        if has_sparse:
            gather_op = ops.nccl_all_gather
            inv_world = 1.0 / _world_size()
            for idx_var, val_var, shape, _base_pos in sparse_gathers:
                idx_flat = idx_var.reshape((-1,))
                if not idx_flat._storage_is_contiguous():
                    idx_flat = idx_flat.contiguous()
                val_flat = val_var.reshape((-1,) + tuple(shape[1:]))
                scale = jt.array(inv_world, dtype=val_flat.dtype).stop_grad()
                scaled_val = val_flat * scale
                if not scaled_val._storage_is_contiguous():
                    scaled_val = scaled_val.contiguous()
                with jt.flag_scope(node_order=1):
                    g_idx = gather_op(idx_flat, 0, True)
                    if futures:
                        g_idx._add_dependency([futures[-1]])
                    futures.append(g_idx)
                    g_val = gather_op(scaled_val, 0, True)
                    g_val._add_dependency([futures[-1]])
                    futures.append(g_val)
        if callable(wait_buckets) and (len(buckets) + (2 * len(sparse_gathers) if has_sparse else 0)) > 1:
            joined = list(wait_buckets(futures))
        else:
            with jt.flag_scope(node_order=2):
                joined = list(ops.nccl_wait_many(futures))
        dense_out = joined[:dense_count]
        if sparse_gathers is None:
            return dense_out
        sparse_out = []
        scatter_add = nccl_mod.nccl_scatter_add_inplace
        cursor = dense_count
        for _idx_var, _val_var, shape, base_pos in sparse_gathers:
            w_idx = joined[cursor]
            w_val = joined[cursor + 1]
            cursor += 2
            if base_pos is not None:
                base_ready = dense_out[base_pos]
            else:
                base_ready = jt.zeros(shape, dtype=w_val.dtype)
            sparse_out.append(scatter_add(base_ready, w_idx, w_val))
        return dense_out, sparse_out

    futures, layouts = [], []
    for bucket in buckets:
        # A rank-agreed readiness order is supplied by DDP. Start each bucket as
        # soon as its local gradients are ready, in the same order per rank.
        vec_elems = max(1, 16 // max(1, bucket[0].element_size()))
        layout = sorted(range(len(bucket)), key=lambda index: bucket[index].numel() % vec_elems != 0)
        layouts.append(layout)
        with jt.flag_scope(node_order=1):
            if len(bucket) == 1:
                if real_nccl:
                    v0 = bucket[0]
                    flat = v0 if v0._storage_is_contiguous() else v0.contiguous()
                    future = ops.nccl_all_reduce_deferred(
                        flat, 0, True, inplace_inputs, True)
                else:
                    flat = bucket[0].reshape((-1,))
                    future = ops.nccl_all_reduce_deferred(flat, mean=True)
            else:
                pieces = [bucket[index].reshape((-1,)) for index in layout]
                pack = select_kernel("collective.pack_flat", pieces)
                flat = pack(pieces) if pack is not None else jt.concat(pieces)
                if real_nccl:
                    future = ops.nccl_all_reduce_deferred(flat, 0, True, True, False)
                else:
                    future = ops.nccl_all_reduce_deferred(flat, mean=True)
            if futures:
                future._add_dependency([futures[-1]])
            futures.append(future)
    # Every published gradient depends on every collective launch. Per-bucket
    # waits preserve rank-stable launch order while letting consumers of early
    # buckets overlap with tail reductions on the communication stream.
    if callable(wait_buckets) and len(futures) > 1:
        reduced = wait_buckets(futures)
    else:
        with jt.flag_scope(node_order=2):
            reduced = ops.nccl_wait_many(futures)
    results = []
    for bucket, layout, flat in zip(buckets, layouts, reduced):
        if len(bucket) == 1 and real_nccl:
            results.append(flat)
            continue
        views = [None] * len(bucket)
        offset = 0
        for index in layout:
            value = bucket[index]
            count = value.numel()
            views[index] = flat[offset:offset+count].reshape(value.shape)
            offset += count
        results.extend(views)
    return results


def _raw_collective_ops(jt_mod=None, *, is_hccl=False):
    """Return raw ``jt.core.ops`` primitives for wrapper-free bucket pack/unpack."""
    mod = jt if jt_mod is None else jt_mod
    var_cls = getattr(mod, "Var", None)
    core_ops = getattr(getattr(mod, "core", None), "ops", None)
    reshape_op = getattr(core_ops, "reshape", None)
    contiguous_op = getattr(core_ops, "contiguous", None)
    getitem_op = getattr(core_ops, "getitem", None)
    # mapped_concat is registered on all builds but only accepts ACL inputs.
    mapped_concat = None
    if is_hccl and getattr(mod.flags, "no_grad", 0):
        mapped_concat = getattr(core_ops, "mapped_concat", None)
    broadcast_op = getattr(core_ops, "broadcast_to", None)
    binary_op = getattr(core_ops, "binary", None)
    use_raw = (
        var_cls is not None
        and reshape_op is not None
        and contiguous_op is not None
        and getitem_op is not None
    )
    return (
        mod, var_cls, use_raw, reshape_op, contiguous_op,
        getitem_op, mapped_concat, broadcast_op, binary_op,
    )


def _pack_flat_bucket(tensors, raw_ops):
    """Pack a non-empty list of same-dtype tensors into a 1-D contiguous buffer."""
    mod, var_cls, use_raw, reshape_op, contiguous_op, _gi, mapped_concat, _bc, _bin = raw_ops
    raw_bucket = use_raw and all(isinstance(v, var_cls) for v in tensors)
    if len(tensors) == 1:
        t0 = tensors[0]
        if raw_bucket:
            flat = t0 if t0._storage_is_contiguous() else contiguous_op(t0)
            if len(flat.shape) != 1:
                flat = reshape_op(flat, (-1,))
        else:
            flat = t0 if t0._storage_is_contiguous() else t0.contiguous()
            if flat.ndim != 1:
                flat = flat.reshape((-1,))
        return flat, raw_bucket
    if raw_bucket:
        pieces = []
        for value in tensors:
            c = value if value._storage_is_contiguous() else contiguous_op(value)
            pieces.append(c if len(c.shape) == 1 else reshape_op(c, (-1,)))
        flat = mapped_concat(pieces, 0) if mapped_concat is not None else mod.concat(pieces, dim=0)
    else:
        pieces = [
            (value if value._storage_is_contiguous() else value.contiguous()).reshape((-1,))
            for value in tensors
        ]
        flat = mod.concat(pieces, dim=0)
    return flat, raw_bucket


def _unpack_flat_bucket(flat, shapes_and_counts, raw_ops, raw_bucket):
    """Slice and reshape a 1-D collective buffer back to each member's shape."""
    _mod, var_cls, _use_raw, reshape_op, _cont, getitem_op, _mc, _bc, _bin = raw_ops
    raw_flat = raw_bucket and isinstance(flat, var_cls)
    if len(shapes_and_counts) == 1:
        shape0, _c0 = shapes_and_counts[0]
        if raw_flat:
            return [flat if tuple(flat.shape) == tuple(shape0) else reshape_op(flat, shape0)]
        return [flat if tuple(flat.shape) == tuple(shape0) else flat.reshape(shape0)]
    out = []
    offset = 0
    for shape, count in shapes_and_counts:
        if raw_flat:
            sl = getitem_op(flat, (slice(offset, offset + count),))
            out.append(sl if tuple(sl.shape) == tuple(shape) else reshape_op(sl, shape))
        else:
            out.append(flat[offset:offset + count].reshape(shape))
        offset += count
    return out


def _coalesced_broadcast(variables, grouped, *, is_hccl=False):
    """Pack small tensors by dtype before issuing collective broadcasts."""
    raw_ops = _raw_collective_ops(jt, is_hccl=is_hccl)
    mapped_concat = raw_ops[6]
    if is_hccl and mapped_concat is not None:
        max_bucket_bytes = 128 << 20
        max_bucket_tensors = 256
    else:
        max_bucket_bytes = 64 << 20
        max_bucket_tensors = 64
    buckets, tails = [], {}
    result = list(variables)
    for index, value in enumerate(variables):
        count = int(value.numel())
        if count:
            key = str(value.dtype)
            size = count * value.element_size()
            bucket = tails.get(key)
            # Large parameters are sent directly, and packing small ones
            # never needs an allocation as large as the entire model.
            if bucket is None or (bucket[1] > 0 and bucket[1] + size > max_bucket_bytes) or len(bucket[0]) >= max_bucket_tensors:
                bucket = [[], 0]
                tails[key] = bucket
                buckets.append(bucket[0])
            bucket[0].append((index, value, count))
            bucket[1] += size
    packed, layouts = [], []
    for bucket in buckets:
        flat, raw_bucket = _pack_flat_bucket([v for _, v, _ in bucket], raw_ops)
        packed.append(flat)
        layouts.append((bucket, raw_bucket))
    if not packed:
        return result
    for flat, (bucket, raw_bucket) in zip(grouped(packed), layouts):
        unpacked = _unpack_flat_bucket(
            flat, [(v.shape, count) for _, v, count in bucket], raw_ops, raw_bucket
        )
        for (index, _value, _count), piece in zip(bucket, unpacked):
            result[index] = piece
    return result


def _hccl_broadcast_many_fn(hccl_ops):
    def _run(packed):
        out = []
        dep = []
        for buf in packed:
            b = hccl_ops.hccl_broadcast(buf, 0)
            if not b.is_finished:
                b.stop_fuse()
                if dep:
                    b._add_dependency(dep)
                dep = [b]
            out.append(b)
        return out
    return _run


def _broadcast_eager_chunks(variables, grouped, is_hccl, *, max_bytes=256 << 20):
    # The packer caps individual buckets, but retaining all their outputs
    # until publication can still duplicate the model. Drop packed buffers
    # and unpacked views before constructing the next group.
    def publish(chunk):
        reduced = _coalesced_broadcast(chunk, grouped, is_hccl=is_hccl)
        jt.sync(reduced, False, False)
        for target, source in zip(chunk, reduced):
            target._copy_into(source, False)

    start = size = 0
    for i, value in enumerate(variables):
        nbytes = int(value.numel()) * value.element_size()
        # Each rank follows parameter order. A single oversized parameter
        # travels on its own without splitting its storage.
        if i > start and size + nbytes > max_bytes:
            publish(variables[start:i])
            start, size = i, 0
        size += nbytes
    if start < len(variables):
        publish(variables[start:] if start else variables)


def _broadcast_from_rank0_many(variables):
    """Broadcast accelerator storages together, preserving holders and aliases."""
    variables = list(variables)
    if not variables or _world_size() <= 1:
        return variables
    from jittor._runtime import step_capture
    use_acl = bool(getattr(getattr(jt, "compiler", None), "has_acl", False))
    ops = _nccl_ops()
    grouped = getattr(ops, 'nccl_broadcast_many', None) if ops is not None else None
    is_hccl = False
    if callable(grouped) and all(
        getattr(v, "placement_backend", 0) == 1
        or (v.device.type == 'cuda' and not use_acl)
        for v in variables
    ):
        pass
    else:
        hccl_ops = getattr(jt.compile_extern, 'hccl_ops', None)
        if (hccl_ops is not None
                and callable(getattr(hccl_ops, 'hccl_broadcast', None))
                and all(
                    getattr(v, "placement_backend", 0) == 2
                    or v.device.type in ('npu', 'acl')
                    or (v.device.type == 'cuda' and use_acl)
                    for v in variables
                )):
            grouped = _hccl_broadcast_many_fn(hccl_ops)
            is_hccl = True
        else:
            return [_broadcast_from_rank0(value) for value in variables]
    with jt.no_grad():
        if step_capture.active():
            # A physical store is executed only while tracing and does not
            # connect the collective to the retained training graph. Record
            # each write instead: the capture commits to the original storage
            # and preserves aliases after accepting the complete step.
            reduced = _coalesced_broadcast(variables, grouped, is_hccl=is_hccl)
            for target, source in zip(variables, reduced):
                target.assign(source)
            return variables
        jt.core._preserve_step_readers(variables)
        _broadcast_eager_chunks(variables, grouped, is_hccl)
    return variables


def _broadcast_from_rank0(var):
    """Replace ``var`` with rank 0's copy in place. The identity on one rank."""
    if _world_size() <= 1:
        return var
    if not callable(getattr(var, "mpi_broadcast", None)):
        raise RuntimeError(
            "this Jittor build has no mpi_broadcast, so parameters cannot be "
            "broadcast to the %d ranks it was launched with." % _world_size())
    with jt.no_grad():
        from jittor._runtime import step_capture
        if step_capture.active():
            var.assign(var.mpi_broadcast())
            return var
        # Preserve the allocation: detached aliases and captured readers keep
        # referring to this storage after a broadcast, just as in Torch.
        var._copy_into(var.mpi_broadcast())
    return var

def _reduce_scalar(var, how):
    """Combine a 0-d/1-element Var across ranks. The identity on one rank.

    Built on ``_all_gather_shards`` rather than ``mpi_all_reduce`` because
    Jittor's all-reduce implements only ``mean`` and ``add``
    (``mpi_all_reduce_op.cc`` asserts on anything else), while a p-norm needs
    ``max`` and ``min`` as well for the infinity norms. The payload is one
    number per rank, so gathering and reducing locally costs nothing.
    """
    if _world_size() <= 1:
        return var
    gathered = _all_gather_shards(var.reshape((1,)))
    if how == "sum":
        return gathered.sum()
    if how == "max":
        return gathered.max()
    if how == "min":
        return gathered.min()
    raise ValueError("unsupported cross-rank reduction %r" % (how,))
