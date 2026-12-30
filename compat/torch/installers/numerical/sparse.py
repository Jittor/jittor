"""Torch numerical sparse operations."""
import functools as _functools
import math as _math

from jittor._core.dtypes import dtype_name as _jittor_dtype_name


_CHECK_SPARSE_TENSOR_INVARIANTS = False


class check_sparse_tensor_invariants:
    """Context manager, decorator, and toggle matching ``torch.sparse.check_sparse_tensor_invariants``."""

    def __init__(self, enable=True):
        self.state = bool(enable)
        self.saved_state = None
        self._entered = False

    def __enter__(self):
        global _CHECK_SPARSE_TENSOR_INVARIANTS
        if self._entered:
            raise RuntimeError("check_sparse_tensor_invariants context manager is not reentrant")
        self._entered = True
        self.saved_state = _CHECK_SPARSE_TENSOR_INVARIANTS
        _CHECK_SPARSE_TENSOR_INVARIANTS = self.state
        return None

    def __exit__(self, type, value, tb):
        global _CHECK_SPARSE_TENSOR_INVARIANTS
        if self._entered:
            _CHECK_SPARSE_TENSOR_INVARIANTS = self.saved_state
            self._entered = False
        return False

    def __call__(self, func):
        state = self.state

        @_functools.wraps(func)
        def wrapped(*args, **kwargs):
            with check_sparse_tensor_invariants(state):
                return func(*args, **kwargs)

        return wrapped

    @staticmethod
    def is_enabled():
        return _CHECK_SPARSE_TENSOR_INVARIANTS

    @staticmethod
    def enable():
        global _CHECK_SPARSE_TENSOR_INVARIANTS
        _CHECK_SPARSE_TENSOR_INVARIANTS = True

    @staticmethod
    def disable():
        global _CHECK_SPARSE_TENSOR_INVARIANTS
        _CHECK_SPARSE_TENSOR_INVARIANTS = False


def _validate_coo_invariants(indices, values, size, *, is_coalesced=False):
    import numpy as _np

    size = tuple(int(s) for s in size)
    if any(s < 0 for s in size):
        raise RuntimeError(f"size is inconsistent with indices: negative size {size}")
    if indices.ndim != 2:
        raise RuntimeError(f"expected 2D indices tensor, got {indices.ndim}D")
    sparse_dim = int(indices.shape[0])
    nnz = int(indices.shape[1])
    if len(size) < sparse_dim:
        raise RuntimeError(
            f"size {size} has fewer dimensions than sparse_dim={sparse_dim}"
        )
    if values.ndim == 0:
        if nnz != 1 or len(size) != sparse_dim:
            raise RuntimeError(
                f"values shape {tuple(values.shape)} does not match indices nnz={nnz}"
            )
    else:
        if int(values.shape[0]) != nnz:
            raise RuntimeError(
                f"values shape {tuple(values.shape)} does not match indices nnz={nnz}"
            )
        if tuple(int(s) for s in values.shape[1:]) != size[sparse_dim:]:
            raise RuntimeError(
                f"size {size} is inconsistent with values shape {tuple(values.shape)}"
            )
    if getattr(indices, "_is_meta", False):
        return
    if nnz > 0:
        from . import jt
        from jittor._core.var import device_scope_like

        with jt.no_grad(), device_scope_like(indices, prefer_reference=True):
            idx64 = indices.int64().reshape((sparse_dim, nnz))
            if sparse_dim > 0:
                bounds = jt.array(_np.asarray(size[:sparse_dim], dtype=_np.int64)).reshape((sparse_dim, 1))
                neg_mask = idx64 < 0
                oob_mask = idx64 >= bounds
                bad_bounds = bool((neg_mask.any() | oob_mask.any()).item())
                if bad_bounds:
                    for dim in range(sparse_dim):
                        dim_min = int(idx64[dim].min().item())
                        dim_max = int(idx64[dim].max().item())
                        if dim_min < 0:
                            raise RuntimeError(
                                f"size is inconsistent with indices: for dim {dim}, "
                                f"min index {dim_min} is negative (out of bounds for size {size[dim]})"
                            )
                        if dim_max >= size[dim]:
                            raise RuntimeError(
                                f"size is inconsistent with indices: for dim {dim}, "
                                f"size is {size[dim]} but max index is {dim_max} (out of bounds)"
                            )
            if is_coalesced and nnz > 1:
                if sparse_dim == 0:
                    raise RuntimeError(
                        "coalesced COO indices cannot have duplicate coordinates for sparse_dim=0"
                    )
                prev_all_eq = jt.ones((nnz - 1,), dtype="bool")
                strict_gt = jt.zeros((nnz - 1,), dtype="bool")
                for dim in range(sparse_dim):
                    left_d = idx64[dim, :-1]
                    right_d = idx64[dim, 1:]
                    strict_gt = strict_gt | (prev_all_eq & (right_d > left_d))
                    prev_all_eq = prev_all_eq & (right_d == left_d)
                if bool(prev_all_eq.any().item()):
                    raise RuntimeError("coalesced COO indices contain duplicate coordinates")
                if not bool(strict_gt.all().item()):
                    raise RuntimeError(
                        "coalesced COO indices must be sorted in strictly increasing lexicographical order"
                    )


def _validate_csr_invariants(crow_indices, col_indices, values, size):
    import numpy as _np

    size = tuple(int(s) for s in size)
    if any(s < 0 for s in size):
        raise RuntimeError(f"invalid CSR sparse tensor size {size}")
    crow_dt = _jittor_dtype_name(crow_indices.dtype)
    col_dt = _jittor_dtype_name(col_indices.dtype)
    if crow_dt not in ("int32", "int64") or col_dt not in ("int32", "int64"):
        raise RuntimeError(
            f"CSR crow_indices and col_indices must have int32 or int64 dtype, "
            f"got {crow_indices.dtype} and {col_indices.dtype}"
        )
    if crow_dt != col_dt:
        raise RuntimeError(
            f"crow_indices and col_indices must have the same dtype, "
            f"got {crow_indices.dtype} and {col_indices.dtype}"
        )
    if crow_indices.ndim < 1:
        raise RuntimeError(f"crow_indices must be at least 1D, got {crow_indices.ndim}D")
    batch_ndim = crow_indices.ndim - 1
    if len(size) < batch_ndim + 2:
        raise RuntimeError(
            f"size {size} has fewer dimensions than required {batch_ndim + 2} for CSR"
        )
    batch = size[:batch_ndim]
    nrows, ncols = size[batch_ndim], size[batch_ndim + 1]
    dense_tail = size[batch_ndim + 2:]
    if col_indices.ndim != crow_indices.ndim:
        raise RuntimeError(
            f"expected {crow_indices.ndim}D col_indices tensor, got {col_indices.ndim}D"
        )
    if tuple(int(s) for s in crow_indices.shape) != batch + (nrows + 1,):
        raise RuntimeError(
            f"crow_indices shape {tuple(crow_indices.shape)} is inconsistent with size {size}"
        )
    nnz = int(col_indices.shape[-1])
    if tuple(int(s) for s in col_indices.shape) != batch + (nnz,):
        raise RuntimeError(
            f"col_indices shape {tuple(col_indices.shape)} is inconsistent with size {size}"
        )
    expected_val_shape = batch + (nnz,) + dense_tail
    if tuple(int(s) for s in values.shape) != expected_val_shape:
        raise RuntimeError(
            f"values shape {tuple(values.shape)} does not match expected CSR values shape {expected_val_shape}"
        )
    is_meta = bool(
        getattr(crow_indices, "_is_meta", False)
        or getattr(col_indices, "_is_meta", False)
    )
    if is_meta:
        if nnz > 0:
            raise RuntimeError(
                "cannot validate CSR index invariants on meta tensors with nnz > 0"
            )
        return
    if 0 in batch:
        return
    from . import jt
    from jittor._core.var import device_scope_like
    from jittor.ops.search import searchsorted

    with jt.no_grad(), device_scope_like(crow_indices, prefer_reference=True):
        crow64 = crow_indices.int64().reshape((-1, nrows + 1))
        nbatch = int(crow64.shape[0])
        col64 = col_indices.int64().reshape((nbatch, nnz))
        bad_start = (crow64[:, 0] != 0).any()
        bad_end = (crow64[:, -1] != nnz).any()
        if nrows > 0:
            row_counts = crow64[:, 1:] - crow64[:, :-1]
            bad_mono = (row_counts < 0).any()
            bad_row_nnz = (row_counts > ncols).any()
        else:
            bad_mono = jt.array(False)
            bad_row_nnz = jt.array(False)
        if nnz > 0:
            bad_col_bounds = ((col64 < 0) | (col64 >= ncols)).any()
        else:
            bad_col_bounds = jt.array(False)
        if bool((bad_start | bad_end | bad_mono | bad_row_nnz | bad_col_bounds).item()):
            if bool(bad_start.item()):
                raise RuntimeError("crow_indices must start with 0")
            if bool(bad_end.item()):
                raise RuntimeError(f"crow_indices last element must equal nnz={nnz}")
            if bool(bad_mono.item()):
                raise RuntimeError("crow_indices must be monotonically non-decreasing")
            if bool(bad_row_nnz.item()):
                raise RuntimeError(
                    f"CSR row nonzero count exceeds ncols={ncols}"
                )
            c_min = int(col64.min().item())
            c_max = int(col64.max().item())
            raise RuntimeError(
                f"col_indices out of bounds for ncols={ncols}: range [{c_min}, {c_max}]"
            )
        if nnz > 1 and nrows > 0:
            positions = jt.arange(nnz, dtype="int64").reshape((1, nnz)).broadcast((nbatch, nnz))
            rows = searchsorted(crow64[:, 1:], positions, right=True)
            same_row = rows[:, 1:] == rows[:, :-1]
            if bool((same_row & (col64[:, 1:] <= col64[:, :-1])).any().item()):
                raise RuntimeError(
                    "col_indices within each CSR row must be strictly increasing without duplicates"
                )

def _coo_pairs_to_dense(indices, values, size):
    """Materialize dense tensor from COO ``(indices, values, size)``."""
    import numpy as _np
    from . import jt
    from jittor._core.var import device_scope_like
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if values.ndim == 0:
        values = values.reshape((1,))
    full = [int(s) for s in size]
    rank = int(indices.shape[0])
    nnz = int(indices.shape[1])
    sparse_shape, tail_shape = full[:rank], full[rank:]
    prod = 1
    for d in sparse_shape:
        prod *= int(d)
    owner = compatibility_owner(jt)
    dev = getattr(values, "device", "cpu")
    with device_scope_like(values, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
        flat = jt.zeros([prod] + tail_shape, dtype=_jittor_dtype_name(values.dtype))
        if nnz > 0:
            idx_np = _np.asarray(indices.numpy(), dtype=_np.int64).reshape(rank, nnz)
            linear = _np.zeros(nnz, dtype=_np.int64)
            stride = 1
            for s in range(rank - 1, -1, -1):
                linear = linear + idx_np[s] * stride
                stride *= int(sparse_shape[s])
            flat = flat.index_add(0, jt.array(linear).int64(), values.reshape([nnz] + tail_shape))
        return flat.reshape(sparse_shape + tail_shape)


_TORCH_SCALAR_TYPE_NAMES = {
    "bool": "Bool",
    "uint8": "Byte",
    "int8": "Char",
    "int16": "Short",
    "int32": "Int",
    "int64": "Long",
    "float16": "Half",
    "bfloat16": "BFloat16",
    "float32": "Float",
    "float64": "Double",
    "complex64": "ComplexFloat",
    "complex128": "ComplexDouble",
}


def _torch_scalar_type_name(dt):
    return _TORCH_SCALAR_TYPE_NAMES.get(dt, dt)


def _check_sparse_inplace_dtype(dst_dt, src_dt):
    from ..core import _promote_pair, can_cast

    calc_dt = _promote_pair(dst_dt, src_dt)
    if not can_cast(calc_dt, dst_dt):
        raise RuntimeError(
            f"Can't convert result type {_torch_scalar_type_name(calc_dt)} to output {_torch_scalar_type_name(dst_dt)} in add operation"
        )


def _merge_add_coo_pairs(s_idx, s_vals, o_idx, o_vals, dst_dt):
    """Two-pointer COO merge-addition matching PyTorch's ``add_out_sparse_cpu``."""
    import numpy as _np
    from . import jt
    from jittor._core.var import device_scope_like
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if s_vals.ndim == 0:
        s_vals = s_vals.reshape((1,))
    if o_vals.ndim == 0:
        o_vals = o_vals.reshape((1,))
    sparse_dim = int(s_idx.shape[0])
    s_nnz = int(s_idx.shape[1])
    o_nnz = int(o_idx.shape[1])
    tail_shape = [int(d) for d in s_vals.shape[1:]]
    s_np = _np.asarray(s_idx.numpy(), dtype=_np.int64).reshape(sparse_dim, s_nnz)
    o_np = _np.asarray(o_idx.numpy(), dtype=_np.int64).reshape(sparse_dim, o_nnz)
    i = 0
    j = 0
    out_coords = []
    s_pos = []
    o_pos = []
    while i < s_nnz and j < o_nnz:
        s_c = tuple(int(s_np[d, i]) for d in range(sparse_dim))
        o_c = tuple(int(o_np[d, j]) for d in range(sparse_dim))
        k = len(out_coords)
        if s_c == o_c:
            out_coords.append(s_c)
            s_pos.append(k)
            o_pos.append(k)
            i += 1
            j += 1
        elif s_c < o_c:
            out_coords.append(s_c)
            s_pos.append(k)
            i += 1
        else:
            out_coords.append(o_c)
            o_pos.append(k)
            j += 1
    while i < s_nnz:
        s_pos.append(len(out_coords))
        out_coords.append(tuple(int(s_np[d, i]) for d in range(sparse_dim)))
        i += 1
    while j < o_nnz:
        o_pos.append(len(out_coords))
        out_coords.append(tuple(int(o_np[d, j]) for d in range(sparse_dim)))
        j += 1

    out_nnz = len(out_coords)
    if sparse_dim == 0:
        out_idx_np = _np.empty((0, out_nnz), dtype=_np.int64)
    else:
        out_idx_np = _np.asarray(out_coords, dtype=_np.int64).T
    from ..core import _promote_pair

    calc_dt = _promote_pair(
        _jittor_dtype_name(s_vals.dtype), _jittor_dtype_name(o_vals.dtype)
    )
    owner = compatibility_owner(jt)
    dev = getattr(s_vals, "device", "cpu")
    dev_str = str(dev).lower()
    if calc_dt == "bool" or (calc_dt == "float16" and not dev_str.startswith("cuda")):
        raise NotImplementedError(
            f'"cadd_sparse" not implemented for \'{_torch_scalar_type_name(calc_dt)}\''
        )
    with device_scope_like(s_vals, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
        out_idx = jt.array(out_idx_np).int64()
        out_vals = jt.zeros([out_nnz] + tail_shape, dtype=calc_dt)
        out_vals = out_vals.index_add(0, jt.array(s_pos).int64(), s_vals.cast(calc_dt))
        out_vals = out_vals.index_add(0, jt.array(o_pos).int64(), o_vals.cast(calc_dt))
        if calc_dt != dst_dt:
            out_vals = out_vals.cast(dst_dt)
        return out_idx, out_vals


def _coalesce_coo_pairs(indices, values):
    """Coalesce COO ``(indices, values)`` preserving explicit zeros and dense tails."""
    import numpy as _np
    from . import jt
    from jittor._core.var import device_scope_like
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if values.ndim == 0:
        values = values.reshape((1,))
    sparse_dim = int(indices.shape[0])
    nnz = int(indices.shape[1])
    tail_shape = [int(d) for d in values.shape[1:]]
    owner = compatibility_owner(jt)
    dev = getattr(values, "device", "cpu")
    with device_scope_like(values, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
        if nnz <= 1:
            return indices.int64().clone(), values.clone()
        if sparse_dim == 0:
            merged_idx = jt.empty((0, 1), dtype="int64")
            merged_vals = values.sum(dim=0).reshape([1] + tail_shape)
            return merged_idx, merged_vals
        idx_np = _np.asarray(indices.numpy(), dtype=_np.int64).reshape(sparse_dim, nnz)
        order = _np.lexsort(idx_np[::-1])
        sorted_idx = idx_np[:, order]
        diff = (sorted_idx[:, 1:] != sorted_idx[:, :-1]).any(axis=0)
        group_starts = _np.concatenate((_np.array([0], dtype=_np.int64), _np.flatnonzero(diff) + 1))
        unique_idx_np = sorted_idx[:, group_starts]
        num_unique = int(unique_idx_np.shape[1])
        if num_unique == nnz and bool(_np.array_equal(order, _np.arange(nnz, dtype=_np.int64))):
            return indices.int64().clone(), values.clone()
        sorted_group_ids = _np.zeros(nnz, dtype=_np.int64)
        if num_unique > 1:
            sorted_group_ids[group_starts[1:]] = 1
            sorted_group_ids = _np.cumsum(sorted_group_ids)
        inv_group_ids = _np.empty(nnz, dtype=_np.int64)
        inv_group_ids[order] = sorted_group_ids
        out_idx = jt.array(unique_idx_np).int64()
        out_vals = jt.zeros([num_unique] + tail_shape, dtype=_jittor_dtype_name(values.dtype))
        out_vals = out_vals.index_add(0, jt.array(inv_group_ids).int64(), values)
        return out_idx, out_vals


class _SparseCOO:
    is_sparse = True

    def __init__(self, dense=None, *, coo=None, coalesced=False, indices=None, values=None,
                 raw_indices=None, raw_values=None, raw_size=None, validated=False):
        self._dense = dense
        self._coo = coo
        self._coalesced = coalesced
        self._indices = indices
        self._values = values
        self._raw_indices = raw_indices
        self._raw_values = raw_values
        self._raw_size = raw_size
        self._validated_ver = None
        if validated:
            self._validated_ver = self._invariant_versions()

    def _invariant_versions(self):
        if self._coo is not None:
            return (
                getattr(self._coo.indices, "_version", None),
                getattr(self._coo.values, "_version", None),
            )
        if self._raw_indices is not None and self._raw_values is not None:
            return (
                getattr(self._raw_indices, "_version", None),
                getattr(self._raw_values, "_version", None),
            )
        return None

    def to_dense(self):
        if self._coo is not None:
            if check_sparse_tensor_invariants.is_enabled():
                ver = self._invariant_versions()
                if self._validated_ver is None or ver != self._validated_ver or None in ver:
                    _validate_coo_invariants(
                        self._coo.indices,
                        self._coo.values,
                        tuple(int(s) for s in self._coo.shape),
                        is_coalesced=self._coalesced,
                    )
                    self._validated_ver = ver
            return self._coo.to_dense()
        if (self._raw_indices is not None
                and self._raw_values is not None
                and self._raw_size is not None):
            if check_sparse_tensor_invariants.is_enabled():
                ver = self._invariant_versions()
                if self._validated_ver is None or ver != self._validated_ver or None in ver:
                    _validate_coo_invariants(
                        self._raw_indices,
                        self._raw_values,
                        self._raw_size,
                        is_coalesced=self._coalesced,
                    )
                    self._validated_ver = ver
            return _coo_pairs_to_dense(
                self._raw_indices, self._raw_values, self._raw_size
            )
        return self._dense

    @property
    def shape(self):
        if self._coo is not None:
            return self._coo.shape
        if self._raw_size is not None:
            return self._raw_size
        return self._dense.shape

    @property
    def ndim(self):
        return len(self.shape)

    def dim(self):
        return len(self.shape)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    @property
    def dtype(self):
        if self._coo is not None:
            return self._coo.dtype
        if self._raw_values is not None:
            return self._raw_values.dtype
        if self._values is not None:
            return self._values.dtype
        return self._dense.dtype

    @property
    def device(self):
        if self._coo is not None:
            return self._coo.values.device
        if self._raw_values is not None:
            return self._raw_values.device
        if self._values is not None:
            return self._values.device
        return self._dense.device

    def _scalar_coo(self):
        if self._coo is not None:
            return self._coo
        pairs = self._coo_pairs()
        if pairs is not None:
            idx, vals = pairs
            shape = self.shape
            if (len(shape) == 2 and idx.ndim == 2 and int(idx.shape[0]) == 2
                    and vals.ndim == 1):
                from . import jt
                from jittor._core.var import device_scope_like
                from jittor.sparse import sparse_array
                with device_scope_like(vals, prefer_reference=True):
                    self._coo = sparse_array(idx, vals, jt.NanoVector(shape))
                return self._coo
        raise NotImplementedError("this operation requires a 2-D scalar COO tensor")

    def _nnz(self):
        if self._coo is not None:
            return int(self._coo.nnz)
        if self._values is not None:
            return int(self._values.shape[0])
        if self._raw_values is not None:
            return int(self._raw_values.shape[0])
        return int(self.coalesce()._values.shape[0])

    def is_coalesced(self):
        return self._coalesced

    def _coo_pairs(self):
        if self._coo is not None:
            return self._coo.indices, self._coo.values
        if self._indices is not None and self._values is not None:
            return self._indices, self._values
        if self._raw_indices is not None and self._raw_values is not None:
            return self._raw_indices, self._raw_values
        return None

    def coalesce(self):
        from . import jt
        from jittor._core.var import device_scope_like
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner

        if self._coalesced:
            return self
        if self._coo is not None:
            with device_scope_like(self._coo.values, prefer_reference=True):
                return _SparseCOO(coo=self._coo.coalesce(), coalesced=True)
        if self._raw_indices is not None and self._raw_values is not None:
            idx, vals = _coalesce_coo_pairs(self._raw_indices, self._raw_values)
            size = self._raw_size if self._raw_size is not None else tuple(int(s) for s in self._dense.shape)
            return _SparseCOO(
                dense=None,
                coalesced=True,
                indices=idx,
                values=vals,
                raw_indices=idx,
                raw_values=vals,
                raw_size=size,
            )
        dense = self._dense
        rank = dense.ndim
        owner = compatibility_owner(jt)
        dev = getattr(dense, "device", "cpu")
        with device_scope_like(dense, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
            nz = dense != 0
            coords = jt.where(nz)
            if isinstance(coords, tuple):
                nnz = int(coords[0].shape[0]) if len(coords) > 0 else 0
                if nnz == 0:
                    idx = jt.empty((rank, 0), dtype="int64")
                    vals = jt.empty((0,), dtype=dense.dtype)
                else:
                    idx = jt.stack([c.int64() for c in coords], dim=0)
                    vals = dense[coords]
            else:
                nnz = int(coords.shape[0])
                idx = coords.int64().unsqueeze(0)
                vals = dense[coords]
        return _SparseCOO(dense=dense, coalesced=True, indices=idx, values=vals)

    def indices(self):
        if not self._coalesced:
            raise RuntimeError("Cannot get indices on an uncoalesced tensor. Call coalesce() first.")
        if self._coo is not None:
            return self._coo.indices
        return self._indices

    def values(self):
        if not self._coalesced:
            raise RuntimeError("Cannot get values on an uncoalesced tensor. Call coalesce() first.")
        if self._coo is not None:
            return self._coo.values
        return self._values

    # Retain the existing dense arithmetic for consumers such as PEFT's SHiRA.
    def __mul__(self, other):
        return _SparseCOO(self.to_dense() * _as_dense(other))
    __rmul__ = __mul__
    def __add__(self, other):
        return self.to_dense() + _as_dense(other)
    __radd__ = __add__
    def __sub__(self, other):
        return self.to_dense() - _as_dense(other)
    def __rsub__(self, other):
        return _as_dense(other) - self.to_dense()
    def __neg__(self):
        return _SparseCOO(-self.to_dense())
    def __iadd__(self, other):
        if hasattr(other, "device"):
            self_dev = self.device
            other_dev = other.device
            if self_dev != other_dev and str(self_dev) != str(other_dev):
                raise RuntimeError(
                    "Expected all tensors to be on the same device, but found at least two devices, %s and %s!"
                    % (self_dev, other_dev)
                )
        self_pairs = self._coo_pairs()
        other_pairs = other._coo_pairs() if isinstance(other, _SparseCOO) else None
        self_shape = tuple(int(s) for s in self.shape)
        other_shape = tuple(int(s) for s in other.shape) if isinstance(other, _SparseCOO) else None
        self_dt = _jittor_dtype_name(self.dtype)
        other_dt = _jittor_dtype_name(other.dtype) if hasattr(other, "dtype") else self_dt
        _check_sparse_inplace_dtype(self_dt, other_dt)
        if (self_pairs is not None
                and other_pairs is not None
                and self_shape == other_shape):
            s_idx, s_vals = self_pairs
            o_idx, o_vals = other_pairs
            if s_vals.ndim == 0:
                s_vals = s_vals.reshape((1,))
            if o_vals.ndim == 0:
                o_vals = o_vals.reshape((1,))
            if (int(s_idx.shape[0]) == int(o_idx.shape[0])
                    and tuple(int(d) for d in s_vals.shape[1:]) == tuple(int(d) for d in o_vals.shape[1:])):
                s_nnz = int(s_idx.shape[1])
                o_nnz = int(o_idx.shape[1])
                if o_nnz == 0:
                    return self
                if s_nnz == 0:
                    if self_dt == "bool":
                        raise RuntimeError(
                            "result type Long can't be cast to the desired output type Bool"
                        )
                    o_idx_copy = o_idx.clone()
                    o_cast = o_vals.cast(self_dt).clone()
                    self._dense = None
                    self._coo = None
                    self._coalesced = bool(other._coalesced)
                    self._indices = o_idx_copy if other._coalesced else None
                    self._values = o_cast if other._coalesced else None
                    self._raw_indices = o_idx_copy
                    self._raw_values = o_cast
                    self._raw_size = self_shape
                    self._validated_ver = None
                    return self
                both_coalesced = bool(self._coalesced and other._coalesced)
                c_idx, c_vals = _merge_add_coo_pairs(s_idx, s_vals, o_idx, o_vals, self_dt)
                self._dense = None
                self._coo = None
                self._coalesced = both_coalesced
                self._indices = c_idx if both_coalesced else None
                self._values = c_vals if both_coalesced else None
                self._raw_indices = c_idx
                self._raw_values = c_vals
                self._raw_size = self_shape
                self._validated_ver = None
                return self
        self_dense = self.to_dense()
        other_dense = _as_dense(other)
        self._dense = (self_dense + other_dense).cast(self_dt)
        self._coo = None
        self._coalesced = False
        self._indices = None
        self._values = None
        self._raw_indices = None
        self._raw_values = None
        self._raw_size = None
        self._validated_ver = None
        return self
    def t(self):
        if self._coo is not None:
            return _SparseCOO(coo=self._coo.t())
        return _SparseCOO(self.to_dense().t())
    def sum(self, dim=None, dtype=None):
        from ...types import _dtype_to_str
        dense = self.to_dense()
        if dtype is not None:
            dense = dense.cast(_dtype_to_str(dtype))
        if dim is None:
            return dense.sum()
        dims = (int(dim),) if isinstance(dim, int) else tuple(int(d) for d in dim)
        norm_dims = tuple(d + dense.ndim if d < 0 else d for d in dims)
        reduced = dense.sum(dim=norm_dims)
        if len(set(norm_dims)) >= dense.ndim:
            return reduced.reshape(())
        return _SparseCOO(reduced)


def _as_dense(value):
    return value.to_dense() if isinstance(value, (_SparseCOO, _SparseCSR)) else value


class _SparseCSR:
    is_sparse = False
    is_sparse_csr = True

    def __init__(self, crow_indices, col_indices, values, size):
        self._crow_indices = crow_indices
        self._col_indices = col_indices
        self._values = values
        self._size = tuple(int(s) for s in size)

    @property
    def shape(self):
        return self._size

    @property
    def ndim(self):
        return len(self._size)

    def dim(self):
        return len(self._size)

    def size(self, dim=None):
        return self._size if dim is None else self._size[dim]

    @property
    def dtype(self):
        return self._values.dtype

    @property
    def device(self):
        return self._values.device

    @property
    def layout(self):
        from . import jt
        from ...tensor_state import compatibility_owner
        return compatibility_owner(jt).sparse_csr

    def crow_indices(self):
        return self._crow_indices

    def col_indices(self):
        return self._col_indices

    def values(self):
        return self._values

    def _nnz(self):
        return int(self._col_indices.shape[-1]) if self._col_indices.ndim > 0 else 0

    def _invariant_versions(self):
        return (
            getattr(self._crow_indices, "_version", None),
            getattr(self._col_indices, "_version", None),
            getattr(self._values, "_version", None),
        )

    def to_dense(self):
        from . import jt
        from jittor._core.var import device_scope_like
        from jittor.ops.search import searchsorted

        if check_sparse_tensor_invariants.is_enabled():
            ver = self._invariant_versions()
            if getattr(self, "_validated_ver", None) is None or ver != self._validated_ver or None in ver:
                _validate_csr_invariants(
                    self._crow_indices, self._col_indices, self._values, self._size
                )
                self._validated_ver = ver
        values = self._values
        batch_ndim = self._crow_indices.ndim - 1
        batch = self._size[:batch_ndim]
        nrows, ncols = self._size[batch_ndim], self._size[batch_ndim + 1]
        dense_tail = self._size[batch_ndim + 2:]
        with device_scope_like(values):
            dense = jt.zeros(batch + (nrows * ncols,) + dense_tail, dtype=values.dtype)
            if values.numel() == 0:
                return (dense + values.sum()).reshape(self._size)
            nnz = int(self._col_indices.shape[-1])
            positions = jt.arange(nnz, dtype="int64").broadcast(self._col_indices.shape)
            rows = searchsorted(self._crow_indices[..., 1:], positions, right=True)
            indices = rows.cast("int64") * ncols + self._col_indices.cast("int64")
            if dense_tail:
                expanded = indices.reshape(batch + (nnz,) + (1,) * len(dense_tail)).broadcast(values.shape)
                return dense.scatter_add(batch_ndim, expanded, values).reshape(self._size)
            return dense.scatter_add(-1, indices, values).reshape(self._size)


def sparse_csr_tensor(crow_indices, col_indices, values, size=None, *, dtype=None,
                      device=None, pin_memory=False, requires_grad=False,
                      check_invariants=None):
    """Construct a CSR sparse tensor matching ``torch.sparse_csr_tensor``."""
    from . import jt
    from ...types import _dtype_to_str
    from ...tensor_state import compatibility_owner
    owner = compatibility_owner(jt)
    val_dt = _dtype_to_str(dtype)
    val_t = owner.as_tensor(values, dtype=val_dt, device=device)
    dev = device if device is not None else val_t.device
    should_check = (
        check_sparse_tensor_invariants.is_enabled()
        if check_invariants is None
        else bool(check_invariants)
    )
    crow_dt = (
        crow_indices.dtype
        if isinstance(crow_indices, jt.Var)
        else owner.int64
    )
    col_dt = (
        col_indices.dtype
        if isinstance(col_indices, jt.Var)
        else owner.int64
    )
    if not should_check:
        if _jittor_dtype_name(crow_dt) not in ("int32", "int64"):
            crow_dt = owner.int64
        if _jittor_dtype_name(col_dt) not in ("int32", "int64"):
            col_dt = owner.int64
    crow_t = owner.as_tensor(crow_indices, dtype=crow_dt, device=dev)
    col_t = owner.as_tensor(col_indices, dtype=col_dt, device=dev)
    if requires_grad and not val_t.requires_grad:
        val_t = val_t.detach().requires_grad_(True)
    if size is None:
        nrows = int(crow_t.shape[-1]) - 1
        ncols = int(col_t.max().item()) + 1 if int(col_t.numel()) > 0 else 0
        dense_tail = tuple(int(s) for s in val_t.shape[crow_t.ndim:]) if val_t.ndim > crow_t.ndim else ()
        size = tuple(int(s) for s in crow_t.shape[:-1]) + (nrows, ncols) + dense_tail
    else:
        size = tuple(int(s) for s in size)
    if should_check:
        _validate_csr_invariants(crow_t, col_t, val_t, size)
    csr = _SparseCSR(crow_t, col_t, val_t, size)
    if should_check:
        csr._validated_ver = csr._invariant_versions()
    return csr


def sparse_coo_tensor(indices=None, values=None, size=None, dtype=None, device=None,
                      requires_grad=False, is_coalesced=None, check_invariants=None,
                      **kwargs):
    """Construct a COO compatibility tensor, retaining scalar 2-D sparse storage."""
    from . import (
        _SparseCOO,
        jt,
        np,
    )
    from ...types import _dtype_to_str
    selected = _dtype_to_str(dtype)
    # Support PyTorch's empty-constructor forms:
    #   torch.sparse_coo_tensor(size=(2, 3), ...)
    #   torch.sparse_coo_tensor((2, 3), ...)
    if values is None:
        if size is None and indices is not None and isinstance(indices, (tuple, list)):
            size = tuple(int(s) for s in indices)
            indices = None
        if indices is None:
            size = tuple(int(s) for s in size) if size is not None else (0,)
            from ...tensor_state import compatibility_owner
            owner = compatibility_owner(jt)
            val_dt = selected or _jittor_dtype_name(owner.get_default_dtype())
            indices = owner.empty((len(size), 0), dtype=owner.int64, device=device)
            values = owner.empty((0,), dtype=val_dt, device=device)
        else:
            raise TypeError("sparse_coo_tensor() missing required argument 'values'")
    from jittor._core.var import device_scope_like
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    owner = compatibility_owner(jt)
    if device is not None:
        val_device = device
    elif isinstance(values, owner.Var):
        val_device = None
    elif isinstance(indices, owner.Var):
        val_device = indices.device
    else:
        val_device = "cpu"
    values = owner.as_tensor(values, dtype=selected, device=val_device)
    idx_device = (
        values.device
        if (device is not None or not isinstance(indices, owner.Var) or indices.device != values.device)
        else None
    )
    indices = owner.as_tensor(indices, dtype=owner.int64, device=idx_device)
    if requires_grad and not values.requires_grad:
        values = values.detach().requires_grad_(True)
    target_device = values.device

    should_check = (
        check_sparse_tensor_invariants.is_enabled()
        if check_invariants is None
        else bool(check_invariants)
    )
    if should_check and indices.ndim != 2:
        raise RuntimeError(f"expected 2D indices tensor, got {indices.ndim}D")
    rank = int(indices.shape[0])
    nnz = int(indices.shape[1]) if indices.ndim == 2 else int(indices.shape[0])
    if values.ndim == 0 and nnz == 1:
        values = values.reshape((1,))
    tail = [int(d) for d in values.shape[1:]]
    if indices.ndim == 2 and rank == 2 and values.ndim == 1 and (size is None or len(size) == 2):
        from jittor.sparse import sparse_array

        with device_scope_like(values, prefer_reference=True):
            if size is None:
                size = tuple(int(indices[axis].max().item()) + 1 if nnz else 0 for axis in range(rank))
            else:
                size = tuple(int(s) for s in size)
            coalesced = nnz < 2 if is_coalesced is None else bool(is_coalesced)
            if should_check:
                _validate_coo_invariants(indices, values, size, is_coalesced=coalesced)
            return _SparseCOO(
                coo=sparse_array(indices, values, jt.NanoVector(size)),
                coalesced=coalesced,
                validated=should_check,
            )

    if size is not None:
        full = [int(s) for s in size]
    else:
        idx_np = indices.numpy().astype("int64").reshape(rank, nnz)
        full = [int(idx_np[s].max()) + 1 if nnz > 0 else 0 for s in range(rank)] + tail
    coalesced = nnz < 2 if is_coalesced is None else bool(is_coalesced)
    if should_check:
        _validate_coo_invariants(indices, values, full, is_coalesced=coalesced)
    return _SparseCOO(
        None,
        coalesced=coalesced,
        indices=indices if coalesced else None,
        values=values if coalesced else None,
        raw_indices=indices,
        raw_values=values,
        raw_size=tuple(full),
        validated=should_check,
    )


def sparse_mm(left, right):
    from . import jt
    from jittor._core.var import device_scope_like
    from jittor.sparse import sparse_array, spmm

    if left.device != right.device or left.dtype != right.dtype:
        raise RuntimeError("torch.sparse.mm requires matching devices and dtypes")
    if isinstance(left, _SparseCSR):
        if len(left._size) != 2:
            raise RuntimeError("torch.sparse.mm expects 2-D sparse CSR matrix")
        with device_scope_like(right, prefer_reference=True):
            values = left._values
            nnz = int(values.shape[-1])
            if nnz == 0:
                indices = jt.empty((2, 0), dtype="int64")
            else:
                from jittor.ops.search import searchsorted
                positions = jt.arange(nnz, dtype="int64")
                crow_i64 = left._crow_indices.int64()
                col_i64 = left._col_indices.int64()
                rows = searchsorted(crow_i64[1:], positions, right=True).int64()
                indices = jt.stack([rows, col_i64], dim=0)
            coo = sparse_array(indices, values, jt.NanoVector(left._size))
            output = spmm(coo, right)
            if not nnz:
                output = output + values.sum() + right[:0].sum()
            return output
    coo = left._scalar_coo()
    with device_scope_like(right):
        output = spmm(coo, right)
        if not coo.nnz:
            # Preserve zero gradients for the empty operand and the dense input.
            output = output + coo.values.sum() + right[:0].sum()
        return output


class SparseFloatTensor:
    """Legacy ``torch.sparse.FloatTensor`` COO constructor."""

    def __new__(cls, *args, **kwargs):
        from . import jt
        dtype = kwargs.pop("dtype", "float32")
        device = kwargs.pop("device", None)
        if len(args) == 0:
            return sparse_coo_tensor(jt.empty((1, 0), dtype="int64"), jt.empty((0,), dtype="float32"), size=(0,), dtype=dtype, device=device)
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            size = tuple(int(s) for s in args[0])
            return sparse_coo_tensor(jt.empty((len(size), 0), dtype="int64"), jt.empty((0,), dtype="float32"), size=size, dtype=dtype, device=device)
        if all(isinstance(a, int) for a in args):
            size = tuple(int(a) for a in args)
            return sparse_coo_tensor(jt.empty((len(size), 0), dtype="int64"), jt.empty((0,), dtype="float32"), size=size, dtype=dtype, device=device)
        if len(args) == 2:
            return sparse_coo_tensor(args[0], args[1], dtype=dtype, device=device, **kwargs)
        if len(args) == 3:
            return sparse_coo_tensor(args[0], args[1], size=args[2], dtype=dtype, device=device, **kwargs)
        raise TypeError(f"sparse.FloatTensor expected 0-3 arguments, got {len(args)}")


class _SparseFactoryMeta(type):
    def __instancecheck__(cls, value):
        from ...types import _dtype_to_str
        return isinstance(value, _SparseCOO) and _dtype_to_str(value.dtype) == cls._value_type


_MISSING_SIZE = object()


def _legacy_shape(dims):
    from operator import index

    if any(isinstance(dim, bool) for dim in dims):
        raise TypeError("expected integer dimensions")
    shape = tuple(index(dim) for dim in dims)
    if any(dim < 0 for dim in shape):
        raise RuntimeError("negative dimension in sparse tensor size")
    return shape


def _legacy_coo(indices, values, size=_MISSING_SIZE, *, device=None):
    from . import jt

    if not isinstance(indices, jt.Var) or not isinstance(values, jt.Var):
        raise TypeError("indices and values must be tensors")
    shape = None if size is _MISSING_SIZE else _legacy_shape(size)
    return sparse_coo_tensor(indices, values, size=shape, device=device)


class _SparseFactory(metaclass=_SparseFactoryMeta):
    """Legacy sparse constructors select a dtype only for size-only forms."""

    def __new__(cls, *args, device=None, **kwargs):
        from . import jt
        from ...tensor_state import compatibility_owner

        owner = compatibility_owner(jt)
        if device is not None and owner.device(device).type != "cpu":
            raise RuntimeError("legacy sparse constructor expects a CPU device")
        if not args and kwargs.keys() == {"size"}:
            shape = _legacy_shape(kwargs["size"])
        elif kwargs or (args and isinstance(args[0], jt.Var)):
            return _legacy_coo(*args, device=device, **kwargs)
        elif len(args) == 1 and isinstance(args[0], owner.Size):
            shape = _legacy_shape(args[0])
        else:
            shape = _legacy_shape(args or (0,))
        return sparse_coo_tensor(size=shape, dtype=cls._value_type, device=device)


class SparseHalfTensor(_SparseFactory):
    """Legacy half-precision COO constructor."""
    _value_type = "float16"


class SparseDoubleTensor(_SparseFactory):
    """Legacy double-precision COO constructor."""
    _value_type = "float64"
