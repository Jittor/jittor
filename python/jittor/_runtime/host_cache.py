"""Zero-sync host scalar & small-mask snapshot cache for eager accelerator routing loops.

When Python iterates over a small integer/bool CUDA tensor (e.g. expert counts or
active expert indices) or repeatedly invokes ``torch.where`` on views of a small
integer/bool mask tensor, doing a separate GPU->CPU sync and 1-element scalar
kernel per iteration causes hundreds of pipeline stalls.

This module lazily snapshots the small contiguous parent tensor ONCE on the first
host readback. Lookups compare the stored version with ``_host_cache_version()``,
which rejects storage writable through an independent counter or raw pointer.
During StepCapture tracing (``keep_graph == 2``), a cache hit still counts as a
host readback so value-dependent control flow cannot be replayed.
"""

import numpy as np

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._core.var import device_scope_like

_INT_BOOL_DTYPES = frozenset(("int64", "int32", "bool"))
_NP_DTYPES = {
    "int64": np.int64,
    "int32": np.int32,
    "bool": np.bool_,
}
_MAX_ITER_ELEMS_CUDA = 512
_MAX_ITER_ELEMS_ACL = 1024
_MAX_WHERE_BASE_ELEMS = 8192

# Plain dict keyed by id(var) avoids Var.__setattr__ -> get_tensor_object_state overhead.
# Store only nonempty versions. The empty guard for externally visible storage
# must never match, even when the address escaped after a tag was created.
_HOST_TAGS = {}
_HOST_TAGS_MAX = 4096
# Snapshot cache keyed by C++ var_ptr (validated by _host_cache_version()) so
# fresh Python VarHolder wrappers returned by op._inputs() share the exact same
# host numpy snapshot with downstream views.
_HOST_SNAP_NP = {}
_HOST_SNAP_NP_MAX = 256


def _get_or_snap_base_np(base):
    cur_ptr = base.var_ptr
    cur_ver = base._host_cache_version()
    snap = _HOST_SNAP_NP.get(cur_ptr)
    if snap is not None and snap[0] == cur_ver:
        return cur_ptr, cur_ver, snap[1]
    flat_np = np.ascontiguousarray(base.numpy()).ravel()
    cur_ptr = base.var_ptr
    cur_ver = base._saved_storage_version()
    if len(_HOST_SNAP_NP) >= _HOST_SNAP_NP_MAX:
        _HOST_SNAP_NP.pop(next(iter(_HOST_SNAP_NP)))
    _HOST_SNAP_NP[cur_ptr] = (cur_ver, flat_np)
    return cur_ptr, cur_ver, flat_np
_INT_BOOL_STR = {
    "int64": "int64",
    "torch.int64": "int64",
    "int32": "int32",
    "torch.int32": "int32",
    "bool": "bool",
    "torch.bool": "bool",
}


def _fast_dtype_name(dt):
    return _INT_BOOL_STR.get(str(dt))


_BOOL_NP = (np.asarray(False, dtype=np.bool_), np.asarray(True, dtype=np.bool_))
_INT64_NP_CACHE = {}
_INT32_NP_CACHE = {}
_SET_TENSOR_PLACEMENT = jt.core._set_tensor_placement
_RESET_TENSOR_PLACEMENT = jt.core._reset_tensor_placement
_SET_CONSTR_PLACEMENT = jt.core._set_construction_placement
_RESTORE_CONSTR_PLACEMENT = jt.core._restore_construction_placement
_OPS_ARRAY = jt.ops.array
_FAST_GETITEM = jt.core._fast_getitem
_CUDA_UPLOAD_PACKED_SLICES_I64 = getattr(jt.core, "_cuda_upload_packed_slices_i64", None)


def _set_host_tag(var, tag):
    if len(_HOST_TAGS) >= _HOST_TAGS_MAX:
        _HOST_TAGS.clear()
    _HOST_TAGS[id(var)] = tag


def _refuse_active_capture():
    if jt.flags.keep_graph == 2:
        from jittor._runtime.step_capture import refuse
        refuse(
            "the step read a value back to the host, so its path depends on "
            "tensor values and cannot be replayed"
        )


def _capture_allows_host_eval():
    if jt.flags.keep_graph != 2:
        return True
    from jittor._runtime.step_capture import capture_already_refused
    return capture_already_refused()


def tag_iter_elements(parent, elems):
    """Lazily bind elements yielded by ``iter(parent)`` to their small CUDA parent."""
    if not jt.flags.no_grad:
        return elems
    if parent.placement_backend not in (1, 2):
        return elems
    ndim = parent.ndim
    if ndim not in (1, 2):
        return elems
    if ndim == 2 and int(parent.shape[1]) != 1:
        return elems
    numel = int(parent.numel())
    max_iter_elems = _MAX_ITER_ELEMS_ACL if parent.placement_backend == 2 else _MAX_ITER_ELEMS_CUDA
    if numel < 1 or numel > max_iter_elems:
        return elems
    if _fast_dtype_name(parent.dtype) not in _INT_BOOL_DTYPES:
        return elems
    if not parent._storage_is_contiguous():
        return elems
    if len(_HOST_TAGS) + numel >= _HOST_TAGS_MAX:
        _HOST_TAGS.clear()
    tags = _HOST_TAGS
    for i, elem in enumerate(elems):
        ver = elem._host_cache_version()
        if ver:
            tags[id(elem)] = ("elem", parent, i, elem.var_ptr, ver)
    return elems


def _get_parent_snap_list(parent, allow_sync):
    snap = getattr(parent, "_jt_host_snap_list", None)
    cur_ptr = parent.var_ptr
    cur_ver = parent._host_cache_version()
    if not cur_ver:
        return None
    if snap is not None and snap[0] == cur_ptr and snap[1] == cur_ver:
        return snap[2]
    if not allow_sync or not parent._storage_is_contiguous():
        return None
    arr = parent.numpy().reshape(-1).tolist()
    parent._jt_host_snap_list = (parent.var_ptr, parent._saved_storage_version(), arr)
    return arr


def read_host_scalar(var, *, allow_sync=True):
    """Return ``(True, py_scalar)`` if ``var`` resolves via the host snapshot cache."""
    tag = _HOST_TAGS.get(id(var))
    if tag is None:
        return False, None
    kind = tag[0]
    if kind == "val":
        _, ptr, ver, val = tag
        if var.var_ptr == ptr and var._host_cache_version() == ver:
            if jt.flags.keep_graph == 2:
                _refuse_active_capture()
            return True, val
        _HOST_TAGS.pop(id(var), None)
        return False, None
    if kind == "elem":
        _, parent, idx, ptr, ver = tag
        if var.var_ptr != ptr or var._host_cache_version() != ver:
            _HOST_TAGS.pop(id(var), None)
            return False, None
        arr = _get_parent_snap_list(parent, allow_sync)
        if arr is None or idx >= len(arr):
            return False, None
        val = arr[idx]
        _HOST_TAGS[id(var)] = ("val", ptr, ver, val)
        if jt.flags.keep_graph == 2:
            _refuse_active_capture()
        return True, val
    if kind == "expr":
        _, op, left, right, ptr, ver = tag
        if var.var_ptr != ptr or var._host_cache_version() != ver:
            _HOST_TAGS.pop(id(var), None)
            return False, None
        if isinstance(left, (int, bool)):
            ok_l, vl = True, left
        else:
            ok_l, vl = read_host_scalar(left, allow_sync=allow_sync)
        if not ok_l:
            return False, None
        if isinstance(right, (int, bool)):
            ok_r, vr = True, right
        else:
            ok_r, vr = read_host_scalar(right, allow_sync=allow_sync)
        if not ok_r:
            return False, None
        if op == "eq":
            val = bool(vl == vr)
        elif op == "add":
            val = int(vl) + int(vr)
        elif op == "sub":
            val = int(vl) - int(vr)
        else:
            return False, None
        _HOST_TAGS[id(var)] = ("val", ptr, ver, val)
        if jt.flags.keep_graph == 2:
            _refuse_active_capture()
        return True, val
    return False, None


def _get_np_scalar(val, dtype_str):
    if dtype_str == "bool":
        return _BOOL_NP[1 if val else 0]
    if dtype_str == "int64":
        if 0 <= val <= 4096:
            arr = _INT64_NP_CACHE.get(val)
            if arr is None:
                arr = np.asarray(val, dtype=np.int64)
                _INT64_NP_CACHE[val] = arr
            return arr
        return np.asarray(val, dtype=np.int64)
    if dtype_str == "int32":
        if 0 <= val <= 4096:
            arr = _INT32_NP_CACHE.get(val)
            if arr is None:
                arr = np.asarray(val, dtype=np.int32)
                _INT32_NP_CACHE[val] = arr
            return arr
        return np.asarray(val, dtype=np.int32)
    return np.asarray(val, dtype=_NP_DTYPES[dtype_str])


def _make_host_scalar_var(val, dtype_str, ref_var):
    np_val = _get_np_scalar(val, dtype_str)
    need_i64 = dtype_str == "int64"
    dev = ref_var.device_id
    if dev < 0:
        dev = 0
    flags = jt.flags
    pb = int(ref_var.placement_backend)
    tok = _SET_TENSOR_PLACEMENT(pb, dev)
    prev_place = _SET_CONSTR_PLACEMENT(pb, dev)
    if need_i64:
        prev64 = flags.auto_convert_64_to_32
        flags.auto_convert_64_to_32 = 0
        try:
            out = _OPS_ARRAY(np_val).stop_grad()
        finally:
            flags.auto_convert_64_to_32 = prev64
            _RESTORE_CONSTR_PLACEMENT(prev_place)
            _RESET_TENSOR_PLACEMENT(tok)
    else:
        try:
            out = _OPS_ARRAY(np_val).stop_grad()
        finally:
            _RESTORE_CONSTR_PLACEMENT(prev_place)
            _RESET_TENSOR_PLACEMENT(tok)
    out._torch_0d = True
    _set_host_tag(out, ("val", out.var_ptr, out._saved_storage_version(), val))
    return out


def try_host_scalar_binary(op, left, right, fallback_builder=None):
    """Evaluate 0-d int/bool scalar binary op on host when operands come from host cache.

    Never initiates a new GPU sync on its own unless one operand's parent was already
    snapshotted; when an operand is an unsnapshotted ``elem``, attaches a lazy ``expr``
    tag to the fallback output so ``bool(out)`` / ``int(out)`` resolves via the single
    parent snapshot instead of launching a 1-element GPU kernel.
    """
    if not jt.flags.no_grad:
        return None
    left_is_var = isinstance(left, jt.Var)
    right_is_var = isinstance(right, jt.Var)
    if left_is_var and left.ndim != 0:
        return None
    if right_is_var and right.ndim != 0:
        return None
    if not left_is_var and not isinstance(left, (int, bool)):
        return None
    if not right_is_var and not isinstance(right, (int, bool)):
        return None
    ref_var = left if left_is_var else right
    if ref_var.placement_backend not in (1, 2):
        return None
    dl = None
    if left_is_var:
        dl = _fast_dtype_name(left.dtype)
        if dl is None:
            return None
    dr = None
    if right_is_var:
        dr = _fast_dtype_name(right.dtype)
        if dr is None:
            return None
    # Fast check: try resolving both sides WITHOUT triggering a new sync.
    if _capture_allows_host_eval():
        ok_l, vl = (True, left) if not left_is_var else read_host_scalar(left, allow_sync=False)
        ok_r, vr = (True, right) if not right_is_var else read_host_scalar(right, allow_sync=False)
    else:
        ok_l, vl = False, None
        ok_r, vr = False, None
    if ok_l and ok_r:
        if op == "eq":
            return _make_host_scalar_var(bool(vl == vr), "bool", ref_var)
        if op == "add":
            # Promote int32/int64/bool to match torch promotion rules.
            if left_is_var and right_is_var:
                if dl == "bool" and dr == "bool":
                    return _make_host_scalar_var(bool(vl or vr), "bool", ref_var)
                out_dt = "int64" if (dl == "int64" or dr == "int64") else ("int32" if (dl == "int32" or dr == "int32") else "int64")
            else:
                ref_dt = dl if left_is_var else dr
                if ref_dt == "bool" and isinstance(vl if not left_is_var else vr, bool):
                    return _make_host_scalar_var(bool(vl or vr), "bool", ref_var)
                out_dt = "int64" if ref_dt == "bool" else ref_dt
            return _make_host_scalar_var(int(vl) + int(vr), out_dt, ref_var)
        if op == "sub":
            if left_is_var and right_is_var:
                out_dt = "int64" if (dl == "int64" or dr == "int64") else ("int32" if (dl == "int32" or dr == "int32") else "int64")
            else:
                ref_dt = dl if left_is_var else dr
                out_dt = "int64" if ref_dt == "bool" else ref_dt
            return _make_host_scalar_var(int(vl) - int(vr), out_dt, ref_var)
        return None

    # One side is an unsnapshotted ``elem`` (first iteration of a loop).
    # Build the fallback lazy Var, and attach a lazy ``expr`` tag so if ``bool(out)``
    # is called next, it snapshots the parent ONCE without running the GPU scalar op!
    if fallback_builder is not None:
        out = fallback_builder()
        if isinstance(out, jt.Var) and out.ndim == 0:
            _set_host_tag(out, ("expr", op, left, right, out.var_ptr, out._saved_storage_version()))
        return out
    return None


def tag_lazy_host_expr(out, op, left, right):
    """Attach a lazy host-evaluable ``expr`` tag to a 0-d CUDA int/bool fallback output."""
    if (isinstance(out, jt.Var) and out.ndim == 0 and jt.flags.no_grad
            and out.placement_backend in (1, 2)
            and _fast_dtype_name(out.dtype) in _INT_BOOL_DTYPES):
        _set_host_tag(out, ("expr", op, left, right, out.var_ptr, out._saved_storage_version()))
    return out


def try_host_where(condition):
    """Serve 1-arg ``torch.where(cond)`` on views of small CUDA int/bool tensors via 1-time host snapshot."""
    if not jt.flags.no_grad:
        return None
    if not isinstance(condition, jt.Var) or condition.placement_backend not in (1, 2):
        return None
    if not condition._is_view():
        return None
    base = condition._view_base_object()
    if base is None or not isinstance(base, jt.Var):
        return None
    # Ultra-fast O(1) cache hit for repeated 2D slices of the same 3D base tensor.
    entry = getattr(base, "_jt_host_where_3d", None)
    if entry is not None:
        cur_ptr, cur_ver, c_shape, c_strides, off_div, n_buckets, pairs, packed_cuda, packed_ver = entry
        if (base.var_ptr == cur_ptr and base._host_cache_version() == cur_ver
                and condition.shape == c_shape and condition._storage_strides() == c_strides
                and packed_cuda._host_cache_version() == packed_ver):
            off = condition._storage_offset()
            bk = off if off_div == 1 else (off // off_div if (off >= 0 and off % off_div == 0) else -1)
            if 0 <= bk < n_buckets:
                _refuse_active_capture()
                return pairs[bk]
    dt = _fast_dtype_name(condition.dtype)
    if dt not in _INT_BOOL_DTYPES:
        return None
    if base.placement_backend not in (1, 2) or not base._storage_is_contiguous():
        return None
    if _fast_dtype_name(base.dtype) != dt:
        return None
    base_numel = int(base.numel())
    if base_numel < 1 or base_numel > _MAX_WHERE_BASE_ELEMS:
        return None
    offset = int(condition._storage_offset())
    if offset < 0:
        return None
    shape = tuple(int(s) for s in condition.shape)
    strides = tuple(int(s) for s in condition._storage_strides())
    if len(shape) != len(strides) or any(s < 0 for s in strides):
        return None
    # Verify strided bounds stay inside base_numel.
    if shape:
        max_off = offset
        for dim_len, st in zip(shape, strides):
            if dim_len == 0:
                # Empty condition: return empty int64 index tensors on same device.
                _refuse_active_capture()
                with device_scope_like(condition), jt.flag_scope(auto_convert_64_to_32=0):
                    empty = np.empty((0,), dtype=np.int64)
                    return tuple(jt.ops.array(empty).stop_grad() for _ in range(len(shape)))
            max_off += (dim_len - 1) * st
        if max_off >= base_numel:
            return None

    _refuse_active_capture()
    cur_ptr = base.var_ptr
    cur_ver = base._saved_storage_version()

    # Fast 1-shot batched path for 2D slices of a contiguous 3D base tensor
    # (e.g. permuted one-hot routing masks sliced along one axis per iteration).
    # Runs np.nonzero once and uploads a single packed (2, nnz) CUDA index buffer,
    # serving every subsequent slice via O(1) zero-copy C++ _fast_getitem views.
    if base.ndim == 3 and len(shape) == 2:
        d0, d1, d2 = int(base.shape[0]), int(base.shape[1]), int(base.shape[2])
        if d0 > 1 and d1 > 1 and d2 > 1:
            layout_kind = None
            bucket_k = -1
            if shape == (d1, d0) and strides == (d2, d1 * d2) and offset < d2:
                layout_kind = "210"
                bucket_k = offset
            elif shape == (d0, d1) and strides == (d1 * d2, d2) and offset < d2:
                layout_kind = "201"
                bucket_k = offset
            elif shape == (d1, d2) and strides == (d2, 1) and offset % (d1 * d2) == 0:
                bk = offset // (d1 * d2)
                if bk < d0:
                    layout_kind = "012"
                    bucket_k = bk
            if layout_kind is not None:
                off_div = 1 if layout_kind != "012" else (d1 * d2)
                cur_ptr, cur_ver, flat_np = _get_or_snap_base_np(base)
                arr3d = flat_np.reshape(d0, d1, d2)
                if layout_kind == "210":
                    keys, c0, c1 = np.nonzero(arr3d.transpose(2, 1, 0))
                    n_buckets = d2
                elif layout_kind == "201":
                    keys, c0, c1 = np.nonzero(arr3d.transpose(2, 0, 1))
                    n_buckets = d2
                else:
                    keys, c0, c1 = np.nonzero(arr3d)
                    n_buckets = d0
                counts = np.bincount(keys, minlength=n_buckets)
                bounds = np.empty(n_buckets + 1, dtype=np.int64)
                bounds[0] = 0
                np.cumsum(counts, out=bounds[1:])
                bounds_list = bounds.tolist()
                nnz = int(bounds_list[-1])
                packed = np.empty((2, nnz), dtype=np.int64)
                if nnz > 0:
                    packed[0] = c0
                    packed[1] = c1
                dev = condition.device_id
                if dev < 0:
                    dev = 0
                fast_res = None
                pb = int(condition.placement_backend)
                if pb == 1 and _CUDA_UPLOAD_PACKED_SLICES_I64 is not None:
                    fast_res = _CUDA_UPLOAD_PACKED_SLICES_I64(packed, bounds_list, type(condition), dev)
                if fast_res is not None:
                    packed_cuda, pairs = fast_res
                else:
                    flags = jt.flags
                    tok = _SET_TENSOR_PLACEMENT(pb, dev)
                    prev_place = _SET_CONSTR_PLACEMENT(pb, dev)
                    prev64 = flags.auto_convert_64_to_32
                    flags.auto_convert_64_to_32 = 0
                    try:
                        packed_cuda = _OPS_ARRAY(packed).stop_grad()
                    finally:
                        flags.auto_convert_64_to_32 = prev64
                        _RESTORE_CONSTR_PLACEMENT(prev_place)
                        _RESET_TENSOR_PLACEMENT(tok)
                    # Materialize the tiny packed index buffer and all bucket slice
                    # views once (non-blocking) so every slice is finished and eligible
                    # for direct C++ eager kernels with O(1) tuple lookup.
                    packed_cuda.sync(False, False)
                    row0 = _FAST_GETITEM(packed_cuda, 0)
                    row1 = _FAST_GETITEM(packed_cuda, 1)
                    if row0 is NotImplemented:
                        row0 = packed_cuda[0]
                    if row1 is NotImplemented:
                        row1 = packed_cuda[1]
                    pairs = []
                    to_sync = [row0, row1]
                    for bk in range(n_buckets):
                        sl = slice(bounds_list[bk], bounds_list[bk + 1])
                        r0 = _FAST_GETITEM(row0, sl)
                        r1 = _FAST_GETITEM(row1, sl)
                        if r0 is NotImplemented:
                            r0 = row0[sl]
                        if r1 is NotImplemented:
                            r1 = row1[sl]
                        pairs.append((r0, r1))
                        to_sync.append(r0)
                        to_sync.append(r1)
                    jt.sync(to_sync, False, False)
                packed_ver = packed_cuda._saved_storage_version()
                base._jt_host_where_3d = (
                    cur_ptr, cur_ver, condition.shape, condition._storage_strides(),
                    off_div, n_buckets, pairs, packed_cuda, packed_ver,
                )
                return pairs[bucket_k]

    _, _, flat_np = _get_or_snap_base_np(base)

    byte_strides = tuple(st * flat_np.itemsize for st in strides)
    view_np = np.lib.stride_tricks.as_strided(
        flat_np[offset:], shape=shape, strides=byte_strides, writeable=False
    )
    coords = np.nonzero(view_np)
    dev = condition.device_id
    if dev < 0:
        dev = 0
    pb = int(condition.placement_backend)
    flags = jt.flags
    tok = _SET_TENSOR_PLACEMENT(pb, dev)
    prev_place = _SET_CONSTR_PLACEMENT(pb, dev)
    prev64 = flags.auto_convert_64_to_32
    flags.auto_convert_64_to_32 = 0
    try:
        return tuple(
            _OPS_ARRAY(np.ascontiguousarray(c, dtype=np.int64)).stop_grad()
            for c in coords
        )
    finally:
        flags.auto_convert_64_to_32 = prev64
        _RESTORE_CONSTR_PLACEMENT(prev_place)
        _RESET_TENSOR_PLACEMENT(tok)


def _try_eval_greater_sum_3d_on_host(t):
    """If ``t`` is ``greater(sum(permute(base), dim=(-1,-2)), 0)`` on a small 3D CUDA int/bool base,
    snapshot ``base`` once (populating ``_jt_host_snap_np`` for downstream ``try_host_where``)
    and return the 1D bool numpy result directly without launching reduce/greater kernels."""
    if t.is_finished or t._producer_op() != "binary.greater":
        return None
    ins = t._inputs()
    if len(ins) != 2:
        return None
    lhs, rhs = ins[0], ins[1]
    # Verify rhs is constant 0 (unwrapping broadcast_to / device_copy / clone / cast)
    rhs_cur = rhs
    for _ in range(5):
        if rhs_cur.is_finished:
            break
        rop = rhs_cur._producer_op()
        if rop in ("broadcast_to", "device_copy", "clone", "unary.cast"):
            rins = rhs_cur._inputs()
            if len(rins) == 1:
                rhs_cur = rins[0]
                continue
        break
    rv = jt.core._pending_host_scalar(rhs_cur)
    if rv is None or float(rv) != 0.0:
        return None
    if lhs.is_finished or lhs._producer_op() != "reduce.add":
        return None
    lins = lhs._inputs()
    if len(lins) != 1:
        return None
    src = lins[0]
    if src.ndim != 3:
        return None
    base = None
    if src._is_view():
        base = src._view_base_object()
    elif not src.is_finished and src._producer_op() == "transpose":
        sins = src._inputs()
        if len(sins) == 1:
            base = sins[0]
    if (base is None or not isinstance(base, jt.Var)
            or base.ndim != 3 or base.placement_backend not in (1, 2)
            or not base._storage_is_contiguous()):
        return None
    bdt = _fast_dtype_name(base.dtype)
    if bdt not in _INT_BOOL_DTYPES:
        return None
    d0, d1, d2 = int(base.shape[0]), int(base.shape[1]), int(base.shape[2])
    if d0 * d1 * d2 > _MAX_WHERE_BASE_ELEMS or int(src._storage_offset()) != 0:
        return None
    sshape = tuple(int(x) for x in src.shape)
    sstrides = tuple(int(x) for x in src._storage_strides())
    # Match permute(2, 1, 0) or permute(2, 0, 1) reduced over last 2 dims -> shape (d2,)
    # Require d2 to be distinct from d0 and d1 so reducing over another axis pair
    # cannot produce the same output length.
    if (int(t.shape[0]) == d2 and d2 != d0 and d2 != d1
            and ((sshape == (d2, d1, d0) and sstrides == (1, d2, d1 * d2))
                 or (sshape == (d2, d0, d1) and sstrides == (1, d1 * d2, d2)))):
        _, _, flat_np = _get_or_snap_base_np(base)
        return flat_np.reshape(d0, d1, d2).sum(axis=(0, 1)) > 0
    return None


def try_host_nonzero_1d_bool(t):
    """Serve ``nonzero(as_tuple=False)`` on tiny 1D CUDA bool tensors via host readback + pre-cached snapshot."""
    if not jt.flags.no_grad or jt.flags.amp_reg:
        return None
    if not isinstance(t, jt.Var) or t.placement_backend not in (1, 2) or t.ndim != 1:
        return None
    n = int(t.shape[0])
    if n < 1 or n > 256:
        return None
    if _fast_dtype_name(t.dtype) != "bool" or not t._storage_is_contiguous():
        return None
    if not _capture_allows_host_eval():
        return None
    _refuse_active_capture()
    arr = _try_eval_greater_sum_3d_on_host(t)
    if arr is None:
        arr = t.numpy()
    nz = np.flatnonzero(arr).astype(np.int64).reshape(-1, 1)
    dev = t.device_id
    if dev < 0:
        dev = 0
    pb = int(t.placement_backend)
    flags = jt.flags
    tok = _SET_TENSOR_PLACEMENT(pb, dev)
    prev_place = _SET_CONSTR_PLACEMENT(pb, dev)
    prev64 = flags.auto_convert_64_to_32
    flags.auto_convert_64_to_32 = 0
    try:
        out = _OPS_ARRAY(nz).stop_grad()
    finally:
        flags.auto_convert_64_to_32 = prev64
        _RESTORE_CONSTR_PLACEMENT(prev_place)
        _RESET_TENSOR_PLACEMENT(tok)
    out._jt_host_snap_list = (out.var_ptr, out._saved_storage_version(), nz.reshape(-1).tolist())
    return out
