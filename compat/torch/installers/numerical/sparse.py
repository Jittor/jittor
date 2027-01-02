"""Torch numerical sparse operations."""
import functools as _functools
import math as _math

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from ...dtype_metadata import _torch_scalar_type_name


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


def _validate_coo_structure(indices, values, size):
    """Validate the always-on shape contract for a COO tensor."""
    size = tuple(int(s) for s in size)
    if any(s < 0 for s in size):
        raise RuntimeError("numel: integer multiplication overflow")
    if indices.ndim != 2:
        raise RuntimeError(
            f"indices must be sparse_dim x nnz, but got: {list(indices.shape)}"
        )
    sparse_dim = int(indices.shape[0])
    nnz = int(indices.shape[1])
    dense_dim = max(int(values.ndim) - 1, 0)
    if len(size) != sparse_dim + dense_dim:
        raise RuntimeError(
            f"'len(size) == sparse_dim + dense_dim' is not satisfied: len(size) = {len(size)}, sparse_dim = {sparse_dim}, dense_dim = {dense_dim}"
        )
    if values.ndim == 0:
        if nnz != 1:
            raise RuntimeError(
                f"indices and values must have same nnz, but got nnz from indices: {nnz}, nnz from values: 1"
            )
    elif int(values.shape[0]) != nnz:
        raise RuntimeError(
            f"indices and values must have same nnz, but got nnz from indices: {nnz}, "
            f"nnz from values: {int(values.shape[0])}"
        )
    expected_tail = size[sparse_dim:]
    actual_tail = tuple(int(s) for s in values.shape[1:])
    if actual_tail != expected_tail:
        expected_values = (nnz,) + expected_tail
        raise RuntimeError(
            f"values has incorrect size, expected {list(expected_values)}, got {list(values.shape)}"
        )


def _validate_coo_invariants(indices, values, size, *, is_coalesced=False):
    import numpy as _np

    size = tuple(int(s) for s in size)
    _validate_coo_structure(indices, values, size)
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


def _validate_csr_size(size):
    if any(int(s) < 0 for s in size):
        raise RuntimeError("numel: integer multiplication overflow")


def _validate_csr_structure(crow_indices, col_indices, values, size):
    """Validate the always-on shape and dtype contract for CSR."""
    size = tuple(int(s) for s in size)
    if any(s < 0 for s in size):
        raise RuntimeError("numel: integer multiplication overflow")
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

def _sparse_detach_if_static(result, source):
    if not bool(getattr(source, "requires_grad", False)):
        return result.stop_grad()
    return result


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
            idx_np = _np.asarray(indices._jt_host_numpy(), dtype=_np.int64).reshape(rank, nnz)
            linear = _np.zeros(nnz, dtype=_np.int64)
            stride = 1
            for s in range(rank - 1, -1, -1):
                linear = linear + idx_np[s] * stride
                stride *= int(sparse_shape[s])
            flat = flat.index_add(0, jt.array(linear).int64(), values.reshape([nnz] + tail_shape))
        return _sparse_detach_if_static(flat.reshape(sparse_shape + tail_shape), values)


def _check_sparse_inplace_dtype(dst_dt, src_dt):
    from ..core import _promote_pair, _can_cast_names

    calc_dt = _promote_pair(dst_dt, src_dt)
    if not _can_cast_names(calc_dt, dst_dt):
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
    s_np = _np.asarray(s_idx._jt_host_numpy(), dtype=_np.int64).reshape(sparse_dim, s_nnz)
    o_np = _np.asarray(o_idx._jt_host_numpy(), dtype=_np.int64).reshape(sparse_dim, o_nnz)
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
        if not (bool(getattr(s_vals, "requires_grad", False))
                or bool(getattr(o_vals, "requires_grad", False))):
            out_vals = out_vals.stop_grad()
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
    source_requires_grad = bool(getattr(values, "requires_grad", False))
    owner = compatibility_owner(jt)
    dev = getattr(values, "device", "cpu")
    with device_scope_like(values, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
        if nnz <= 1:
            result = values.clone()
            if not source_requires_grad:
                result = result.stop_grad()
            return indices.int64().clone(), result
        if sparse_dim == 0:
            merged_idx = jt.empty((0, 1), dtype="int64")
            merged_vals = values.sum(dim=0).reshape([1] + tail_shape)
            if not source_requires_grad:
                merged_vals = merged_vals.stop_grad()
            return merged_idx, merged_vals
        idx_np = _np.asarray(indices._jt_host_numpy(), dtype=_np.int64).reshape(sparse_dim, nnz)
        order = _np.lexsort(idx_np[::-1])
        sorted_idx = idx_np[:, order]
        diff = (sorted_idx[:, 1:] != sorted_idx[:, :-1]).any(axis=0)
        group_starts = _np.concatenate((_np.array([0], dtype=_np.int64), _np.flatnonzero(diff) + 1))
        unique_idx_np = sorted_idx[:, group_starts]
        num_unique = int(unique_idx_np.shape[1])
        if num_unique == nnz and bool(_np.array_equal(order, _np.arange(nnz, dtype=_np.int64))):
            result = values.clone()
            if not source_requires_grad:
                result = result.stop_grad()
            return indices.int64().clone(), result
        sorted_group_ids = _np.zeros(nnz, dtype=_np.int64)
        if num_unique > 1:
            sorted_group_ids[group_starts[1:]] = 1
            sorted_group_ids = _np.cumsum(sorted_group_ids)
        inv_group_ids = _np.empty(nnz, dtype=_np.int64)
        inv_group_ids[order] = sorted_group_ids
        out_idx = jt.array(unique_idx_np).int64()
        out_vals = jt.zeros([num_unique] + tail_shape, dtype=_jittor_dtype_name(values.dtype))
        out_vals = out_vals.index_add(0, jt.array(inv_group_ids).int64(), values)
        if not source_requires_grad:
            out_vals = out_vals.stop_grad()
        return out_idx, out_vals


def _parse_sparse_to_args(current_dtype, current_device, args, kwargs):
    """Parse ``Tensor.to(...)`` positional/keyword arguments for sparse wrappers."""
    from . import jt
    from ...tensor_state import compatibility_owner
    owner = compatibility_owner(jt)
    dtype = kwargs.get("dtype", None)
    device = kwargs.get("device", None)
    copy = bool(kwargs.get("copy", False))
    for arg in args:
        if arg is None or isinstance(arg, bool):
            continue
        if isinstance(arg, (jt.Var, _SparseCOO, _SparseCSR)):
            if device is None:
                device = arg.device
            if dtype is None:
                dtype = arg.dtype
        elif isinstance(arg, owner.dtype):
            dtype = arg
        elif isinstance(arg, (str, int, owner.device)):
            # Distinguish string dtype vs string device
            if isinstance(arg, str) and hasattr(owner, arg) and isinstance(getattr(owner, arg), owner.dtype):
                dtype = getattr(owner, arg)
            else:
                device = arg
        elif hasattr(arg, "type") and hasattr(arg, "index"):
            device = arg
        else:
            dtype = arg
    target_dtype = current_dtype if dtype is None else dtype
    target_device = current_device if device is None else device
    return target_device, target_dtype, copy


class _SparseCOO:
    is_sparse = True
    is_sparse_csr = False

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
            return _sparse_detach_if_static(self._coo.to_dense(), self._coo.values)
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

    def resize_as_sparse_(self, the_template):
        if isinstance(the_template, _SparseCSR):
            raise RuntimeError(
                "resize_as_sparse_compressed_: self expected sparse compressed tensor layout but got Sparse"
            )
        if not isinstance(the_template, _SparseCOO):
            raise RuntimeError("resize_as_sparse_ expects a sparse template tensor")
        cur_shape = tuple(int(s) for s in self.shape)
        target_shape = tuple(int(s) for s in the_template.shape)
        cur_sdim = self.sparse_dim()
        tgt_sdim = the_template.sparse_dim()
        cur_ddim = self.dense_dim()
        tgt_ddim = the_template.dense_dim()
        nnz = self._nnz()
        if nnz > 0:
            if cur_sdim != tgt_sdim:
                raise RuntimeError(
                    f"changing the number of sparse dimensions (from {cur_sdim} to {tgt_sdim}) "
                    "on a non-empty sparse tensor is not supported."
                )
            if cur_ddim != tgt_ddim:
                raise RuntimeError(
                    f"changing the number of dense dimensions (from {cur_ddim} to {tgt_ddim}) "
                    "on a non-empty sparse tensor is not supported."
                )
            if any(target_shape[i] < cur_shape[i] for i in range(cur_sdim)):
                raise RuntimeError(
                    f"shrinking the size of sparse dimensions (from {list(cur_shape[:cur_sdim])} "
                    f"to {list(target_shape[:tgt_sdim])}) on a non-empty sparse tensor is not supported."
                )
            if any(target_shape[cur_sdim + i] < cur_shape[cur_sdim + i] for i in range(cur_ddim)):
                raise RuntimeError(
                    f"shrinking the size of dense dimensions (from {list(cur_shape[cur_sdim:])} "
                    f"to {list(target_shape[tgt_sdim:])}) on a non-empty sparse tensor is not supported."
                )
        from . import jt
        from jittor._core.var import device_scope_like
        from jittor.sparse import sparse_array
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner

        vals_ref = self._values_var()
        owner = compatibility_owner(jt)
        dev = vals_ref.device
        if nnz == 0:
            with device_scope_like(vals_ref, prefer_reference=True), tensor_frontend(owner.Var, device=dev), jt.no_grad():
                empty_idx = jt.empty((tgt_sdim, 0), dtype="int64")
                empty_vals = jt.empty((0,) + target_shape[tgt_sdim:], dtype=vals_ref.dtype)
            if tgt_sdim == 2 and tgt_ddim == 0 and self._coo is not None:
                with device_scope_like(vals_ref, prefer_reference=True):
                    self._coo = sparse_array(empty_idx, empty_vals, jt.NanoVector(target_shape))
            else:
                self._coo = None
                self._raw_indices = empty_idx
                self._raw_values = empty_vals
                self._raw_size = target_shape
                if self._coalesced:
                    self._indices = empty_idx
                    self._values = empty_vals
            if self._dense is not None:
                self._dense = self._dense.new_zeros(target_shape)
        else:
            if cur_ddim > 0 and target_shape[cur_sdim:] != cur_shape[cur_sdim:]:
                def _grow_dense_tail(v):
                    with device_scope_like(v, prefer_reference=True), tensor_frontend(owner.Var, device=v.device), jt.no_grad():
                        out = jt.zeros((nnz,) + target_shape[tgt_sdim:], dtype=v.dtype)
                        if v.numel() > 0:
                            slices = (slice(0, nnz),) + tuple(
                                slice(0, s) for s in cur_shape[cur_sdim:]
                            )
                            out[slices] = v
                        return out

                if self._raw_values is not None:
                    self._raw_values = _grow_dense_tail(self._raw_values)
                if self._values is not None:
                    self._values = _grow_dense_tail(self._values)
            if self._coo is not None:
                with device_scope_like(self._coo.values, prefer_reference=True):
                    self._coo = sparse_array(
                        self._coo.indices, self._coo.values, jt.NanoVector(target_shape)
                    )
            if self._raw_size is not None:
                self._raw_size = target_shape
            if self._dense is not None:
                new_dense = self._dense.new_zeros(target_shape)
                if self._dense.numel() > 0:
                    new_dense[tuple(slice(0, s) for s in cur_shape)] = self._dense
                self._dense = new_dense
        self._validated_ver = None
        return self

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

    @property
    def layout(self):
        from . import jt
        from ...tensor_state import compatibility_owner
        return compatibility_owner(jt).sparse_coo

    def _values_var(self):
        if self._coo is not None:
            return self._coo.values
        if self._raw_values is not None:
            return self._raw_values
        if self._values is not None:
            return self._values
        return self._dense

    @property
    def requires_grad(self):
        return bool(getattr(self._values_var(), "requires_grad", False))

    @requires_grad.setter
    def requires_grad(self, mode):
        self.requires_grad_(mode)

    def requires_grad_(self, mode=True):
        self._values_var().requires_grad_(bool(mode))
        return self

    @property
    def is_leaf(self):
        return bool(getattr(self._values_var(), "is_leaf", True))

    def sparse_dim(self):
        pairs = self._coo_pairs()
        if pairs is not None:
            return int(pairs[0].shape[0])
        return len(self.shape)

    def dense_dim(self):
        return len(self.shape) - self.sparse_dim()

    def numel(self):
        total = 1
        for s in self.shape:
            total *= int(s)
        return total

    def __len__(self):
        if self.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return int(self.shape[0])

    def _ensure_coo_pairs(self):
        pairs = self._coo_pairs()
        if pairs is not None:
            return pairs, tuple(int(s) for s in self.shape), bool(self._coalesced)
        c = self.coalesce()
        return (c._indices, c._values), tuple(int(s) for s in c.shape), True

    def _from_transformed_vals(self, fn, *, preserve_coalesced=True):
        (idx, vals), shp, coal = self._ensure_coo_pairs()
        new_idx = idx.clone()
        new_vals = fn(vals)
        is_coal = coal if preserve_coalesced else False
        return sparse_coo_tensor(
            new_idx, new_vals, size=shp,
            dtype=new_vals.dtype, device=new_vals.device,
            is_coalesced=is_coal, check_invariants=False,
        )

    def clone(self):
        (idx, vals), shp, coal = self._ensure_coo_pairs()
        return sparse_coo_tensor(
            idx.clone(), vals.clone(), size=shp,
            dtype=vals.dtype, device=vals.device,
            is_coalesced=coal, check_invariants=False,
        )

    def detach(self):
        (idx, vals), shp, coal = self._ensure_coo_pairs()
        return sparse_coo_tensor(
            idx.detach(), vals.detach(), size=shp,
            dtype=vals.dtype, device=vals.device,
            is_coalesced=coal, check_invariants=False,
        )

    def to(self, *args, **kwargs):
        target_device, target_dtype, copy = _parse_sparse_to_args(
            self.dtype, self.device, args, kwargs
        )
        (idx, vals), shp, coal = self._ensure_coo_pairs()
        new_vals = vals.to(device=target_device, dtype=target_dtype, copy=copy)
        new_idx = idx.to(device=new_vals.device, copy=copy)
        if not copy and new_vals is vals and new_idx is idx:
            return self
        return sparse_coo_tensor(
            new_idx, new_vals, size=shp,
            dtype=new_vals.dtype, device=new_vals.device,
            is_coalesced=coal, check_invariants=False,
        )

    def cpu(self):
        return self.to(device="cpu")

    def cuda(self, device=None):
        return self.to(device="cuda" if device is None else device)

    def to_sparse_coo(self):
        return self

    def to_sparse_csr(self, dense_dim=None):
        import numpy as _np
        from . import jt
        from jittor._core.var import device_scope_like
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner
        c = self.coalesce()
        sdim = c.sparse_dim()
        if sdim != 2 or (dense_dim is not None and int(dense_dim) != c.dense_dim()):
            raise RuntimeError("to_sparse_csr expects a sparse tensor with sparse_dim == 2")
        shp = tuple(int(s) for s in c.shape)
        nrows = shp[0]
        idx, vals = c.indices(), c.values()
        nnz = int(idx.shape[1])
        owner = compatibility_owner(jt)
        dev = vals.device
        with device_scope_like(vals, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
            if nnz == 0:
                crow = jt.zeros((nrows + 1,), dtype="int64")
                cols = jt.empty((0,), dtype="int64")
                out_vals = vals.clone()
            else:
                rows_np = _np.asarray(idx[0]._jt_host_numpy(), dtype=_np.int64).reshape(nnz)
                counts = _np.bincount(rows_np, minlength=nrows)
                crow_np = _np.zeros(nrows + 1, dtype=_np.int64)
                crow_np[1:] = _np.cumsum(counts, dtype=_np.int64)
                crow = jt.array(crow_np).int64()
                cols = idx[1].int64().clone()
                out_vals = vals.clone()
        return sparse_csr_tensor(crow, cols, out_vals, size=shp, dtype=out_vals.dtype, device=dev)

    def __getitem__(self, key):
        import numpy as _np
        from . import jt
        from jittor._core.var import device_scope_like
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner
        if isinstance(key, int) and not isinstance(key, bool):
            norm_key = (key,)
        elif isinstance(key, tuple) and all(isinstance(k, int) and not isinstance(k, bool) for k in key):
            norm_key = key
        else:
            return self.to_dense()[key]
        shp = tuple(int(s) for s in self.shape)
        if len(norm_key) > len(shp):
            raise IndexError(f"too many indices for tensor of dimension {len(shp)}")
        checked = []
        for axis, k in enumerate(norm_key):
            dim_s = shp[axis]
            nk = k + dim_s if k < 0 else k
            if nk < 0 or nk >= dim_s:
                raise IndexError(f"index {k} is out of bounds for dimension {axis} with size {dim_s}")
            checked.append(nk)
        (idx, vals), _, coal = self._ensure_coo_pairs()
        if vals.ndim == 0:
            vals = vals.reshape((1,))
        sdim = int(idx.shape[0])
        nnz = int(idx.shape[1])
        tail_shape = list(shp[sdim:])
        owner = compatibility_owner(jt)
        dev = vals.device
        idx_np = _np.asarray(idx._jt_host_numpy(), dtype=_np.int64).reshape(sdim, nnz) if nnz > 0 else _np.empty((sdim, 0), dtype=_np.int64)
        k_sp = min(len(checked), sdim)
        if nnz > 0 and k_sp > 0:
            mask = _np.ones(nnz, dtype=bool)
            for ax in range(k_sp):
                mask &= (idx_np[ax] == checked[ax])
            pos = _np.flatnonzero(mask)
        else:
            pos = _np.arange(nnz, dtype=_np.int64)
        with device_scope_like(vals, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
            if len(checked) < sdim:
                rem_sdim = sdim - len(checked)
                rem_shape = shp[len(checked):]
                if len(pos) == 0:
                    sub_idx = jt.empty((rem_sdim, 0), dtype="int64")
                    sub_vals = jt.empty([0] + tail_shape, dtype=_jittor_dtype_name(vals.dtype))
                else:
                    pos_v = jt.array(pos).int64()
                    sub_idx = jt.array(idx_np[len(checked):, pos]).int64().reshape((rem_sdim, len(pos)))
                    sub_vals = vals[pos_v]
                return sparse_coo_tensor(
                    sub_idx, sub_vals, size=rem_shape,
                    dtype=vals.dtype, device=dev,
                    is_coalesced=coal, check_invariants=False,
                )
            if len(pos) == 0:
                dense_item = owner.zeros(tail_shape, dtype=vals.dtype, device=dev)
            elif len(pos) == 1:
                dense_item = vals[int(pos[0])]
                if not tail_shape:
                    dense_item = dense_item.reshape(())
            else:
                pos_v = jt.array(pos).int64()
                dense_item = vals[pos_v].sum(dim=0)
                if not tail_shape:
                    dense_item = dense_item.reshape(())
            if len(checked) > sdim:
                dense_item = dense_item[tuple(checked[sdim:])]
            return dense_item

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

    def __mul__(self, other):
        from . import jt
        if isinstance(other, (int, float, bool, complex)) or (isinstance(other, jt.Var) and other.ndim == 0):
            return self._from_transformed_vals(lambda v: v * other)
        dense_prod = self.to_dense() * _as_dense(other)
        return dense_prod.to_sparse()
    __rmul__ = __mul__

    def __truediv__(self, other):
        from . import jt
        if isinstance(other, (int, float, bool, complex)) or (isinstance(other, jt.Var) and other.ndim == 0):
            return self._from_transformed_vals(lambda v: v / other)
        raise TypeError(f"unsupported operand type(s) for /: '_SparseCOO' and {type(other).__name__!r}")

    def __add__(self, other):
        if isinstance(other, _SparseCOO):
            out = self.clone()
            out += other
            return out
        raise RuntimeError("add(sparse, dense) is not supported. Use add(dense, sparse) instead.")

    def __radd__(self, other):
        return _as_dense(other) + self.to_dense()

    def __sub__(self, other):
        if isinstance(other, _SparseCOO):
            out = self.clone()
            out += (-other)
            return out
        raise RuntimeError("add(sparse, dense) is not supported. Use add(dense, sparse) instead.")

    def __rsub__(self, other):
        return _as_dense(other) - self.to_dense()

    def __neg__(self):
        return self._from_transformed_vals(lambda v: -v)
    def __iadd__(self, other):
        if not isinstance(other, _SparseCOO):
            raise RuntimeError(
                "add(sparse, dense) is not supported. Use add(dense, sparse) instead."
            )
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
    def transpose(self, dim0, dim1):
        import numpy as _np
        from . import jt
        from jittor._core.var import device_scope_like
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner
        ndim = self.ndim
        d0 = dim0 + ndim if dim0 < 0 else dim0
        d1 = dim1 + ndim if dim1 < 0 else dim1
        if d0 < 0 or d0 >= ndim or d1 < 0 or d1 >= ndim:
            raise IndexError("Dimension out of range")
        if d0 == d1:
            return self.clone()
        (idx, vals), shp, _ = self._ensure_coo_pairs()
        sdim = int(idx.shape[0])
        if d0 < sdim and d1 < sdim:
            perm = list(range(sdim))
            perm[d0], perm[d1] = perm[d1], perm[d0]
            new_shp = list(shp)
            new_shp[d0], new_shp[d1] = new_shp[d1], new_shp[d0]
            owner = compatibility_owner(jt)
            dev = vals.device
            with device_scope_like(vals, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
                perm_v = jt.array(_np.asarray(perm, dtype=_np.int64)).int64()
                new_idx = idx[perm_v]
            return sparse_coo_tensor(
                new_idx, vals.clone(), size=tuple(new_shp),
                dtype=vals.dtype, device=dev,
                is_coalesced=False, check_invariants=False,
            )
        return self.to_dense().transpose(d0, d1).to_sparse()

    def t(self):
        if self.ndim != 2:
            raise RuntimeError(f"t() expects a tensor with <= 2 dimensions, but self is {self.ndim}D")
        return self.transpose(0, 1)

    @property
    def T(self):
        if self.ndim == 2:
            return self.transpose(0, 1)
        t = self
        for i in range(self.ndim // 2):
            t = t.transpose(i, self.ndim - 1 - i)
        return t

    def sum(self, dim=None, dtype=None):
        import numpy as _np
        from . import jt
        from jittor._core.var import device_scope_like
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner
        from ...types import _dtype_to_str
        (idx, vals), shp, _ = self._ensure_coo_pairs()
        if vals.ndim == 0:
            vals = vals.reshape((1,))
        owner = compatibility_owner(jt)
        dev = vals.device
        with device_scope_like(vals, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
            if dtype is not None:
                vals = vals.cast(_dtype_to_str(dtype))
            elif _jittor_dtype_name(vals.dtype) in ("bool", "uint8", "int8", "int16", "int32"):
                vals = vals.cast("int64")
            ndim = len(shp)
            sdim = int(idx.shape[0])
            nnz = int(idx.shape[1])
            if dim is None:
                if nnz == 0:
                    return owner.zeros((), dtype=vals.dtype, device=dev)
                return vals.sum().reshape(())
            dims = (int(dim),) if isinstance(dim, int) else tuple(int(d) for d in dim)
            norm_set = set()
            for d in dims:
                nd = d + ndim if d < 0 else d
                if nd < 0 or nd >= ndim:
                    raise IndexError(f"Dimension out of range (got {d} for {ndim}D tensor)")
                norm_set.add(nd)
            if len(norm_set) == 0:
                return self.coalesce()
            # Reduce any dense tail dimensions first on vals (axes shifted by sdim - 1).
            dense_reduce = sorted(nd - sdim + 1 for nd in norm_set if nd >= sdim)
            cur_vals = vals
            if dense_reduce:
                if nnz == 0:
                    rem_dense_shape = [shp[ax] for ax in range(sdim, ndim) if ax not in norm_set]
                    cur_vals = jt.empty([0] + rem_dense_shape, dtype=_jittor_dtype_name(vals.dtype))
                else:
                    cur_vals = cur_vals.sum(dim=tuple(dense_reduce))
            kept_sparse = [ax for ax in range(sdim) if ax not in norm_set]
            rem_dense_shape = [shp[ax] for ax in range(sdim, ndim) if ax not in norm_set]
            if not kept_sparse:
                if nnz == 0:
                    return owner.zeros(tuple(rem_dense_shape), dtype=cur_vals.dtype, device=dev)
                out_dense = cur_vals.sum(dim=0)
                return out_dense.reshape(tuple(rem_dense_shape))
            out_shape = tuple(shp[ax] for ax in kept_sparse) + tuple(rem_dense_shape)
            if nnz == 0:
                out_idx = jt.empty((len(kept_sparse), 0), dtype="int64")
                out_vals = jt.empty([0] + rem_dense_shape, dtype=_jittor_dtype_name(cur_vals.dtype))
            else:
                kept_v = jt.array(_np.asarray(kept_sparse, dtype=_np.int64)).int64()
                rem_idx = idx[kept_v].reshape((len(kept_sparse), nnz))
                out_idx, out_vals = _coalesce_coo_pairs(rem_idx, cur_vals)
            return sparse_coo_tensor(
                out_idx, out_vals, size=out_shape,
                dtype=out_vals.dtype, device=dev,
                is_coalesced=True, check_invariants=False,
            )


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

    def resize_as_sparse_(self, the_template):
        if isinstance(the_template, _SparseCOO):
            raise RuntimeError(
                "resize_as_sparse_compressed_: src expected sparse compressed tensor layout but got Sparse"
            )
        if not isinstance(the_template, _SparseCSR):
            raise RuntimeError("resize_as_sparse_ expects a sparse template tensor")
        d1, d2 = self.device, the_template.device
        k1 = (getattr(d1, "type", str(d1)), getattr(d1, "index", None))
        k2 = (getattr(d2, "type", str(d2)), getattr(d2, "index", None))
        if k1 != k2:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found {d1} and {d2}"
            )
        from . import jt
        from jittor._core.var import device_scope_like
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner

        owner = compatibility_owner(jt)
        target_shape = tuple(int(s) for s in the_template.shape)
        old_vals = self._values
        target_val_shape = tuple(int(s) for s in the_template._values.shape)
        crow_dt = self._crow_indices.dtype
        col_dt = self._col_indices.dtype
        with (
            device_scope_like(old_vals, prefer_reference=True),
            tensor_frontend(owner.Var, device=d1),
            jt.no_grad(),
        ):
            new_crow = the_template._crow_indices.detach().clone()
            if new_crow.dtype != crow_dt:
                new_crow = new_crow.cast(crow_dt)
            new_col = the_template._col_indices.detach().clone()
            if new_col.dtype != col_dt:
                new_col = new_col.cast(col_dt)
            new_vals = jt.zeros(target_val_shape, dtype=old_vals.dtype)
            if old_vals.numel() > 0 and new_vals.numel() > 0:
                if old_vals.ndim == new_vals.ndim:
                    slices = tuple(
                        slice(0, min(int(a), int(b)))
                        for a, b in zip(old_vals.shape, target_val_shape)
                    )
                    new_vals[slices] = old_vals[slices]
                else:
                    n_copy = min(int(old_vals.numel()), int(new_vals.numel()))
                    flat_new = jt.zeros((int(new_vals.numel()),), dtype=old_vals.dtype)
                    flat_new[:n_copy] = old_vals.reshape(-1)[:n_copy]
                    new_vals = flat_new.reshape(target_val_shape)
        self._crow_indices = new_crow
        self._col_indices = new_col
        self._values = new_vals
        self._size = target_shape
        self._validated_ver = None
        return self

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

    def numel(self):
        total = 1
        for s in self._size:
            total *= int(s)
        return total

    @property
    def requires_grad(self):
        return bool(getattr(self._values, "requires_grad", False))

    @property
    def is_leaf(self):
        return bool(getattr(self._values, "is_leaf", True))

    def clone(self):
        return sparse_csr_tensor(
            self._crow_indices.clone(), self._col_indices.clone(), self._values.clone(),
            size=self._size, check_invariants=False,
        )

    def detach(self):
        return sparse_csr_tensor(
            self._crow_indices.detach(), self._col_indices.detach(), self._values.detach(),
            size=self._size, check_invariants=False,
        )

    def to(self, *args, **kwargs):
        target_device, target_dtype, copy = _parse_sparse_to_args(
            self.dtype, self.device, args, kwargs
        )
        new_vals = self._values.to(device=target_device, dtype=target_dtype, copy=copy)
        new_crow = self._crow_indices.to(device=new_vals.device, copy=copy)
        new_col = self._col_indices.to(device=new_vals.device, copy=copy)
        if not copy and new_vals is self._values and new_crow is self._crow_indices and new_col is self._col_indices:
            return self
        return sparse_csr_tensor(new_crow, new_col, new_vals, size=self._size, check_invariants=False)

    def to_sparse_csr(self):
        return self

    def to_sparse_coo(self):
        from . import jt
        from jittor._core.var import device_scope_like
        from jittor.ops.search import searchsorted
        from ...frontend import tensor_frontend
        from ...tensor_state import compatibility_owner
        if self._crow_indices.ndim != 1:
            return self.to_dense().to_sparse()
        owner = compatibility_owner(jt)
        dev = self._values.device
        nnz = self._nnz()
        with device_scope_like(self._values, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
            if nnz == 0:
                idx = jt.empty((2, 0), dtype="int64")
            else:
                positions = jt.arange(nnz, dtype="int64")
                crow64 = self._crow_indices.int64()
                col64 = self._col_indices.int64()
                rows = searchsorted(crow64[1:], positions, right=True).int64()
                idx = jt.stack([rows, col64], dim=0)
            return sparse_coo_tensor(
                idx, self._values.clone(), size=self._size,
                dtype=self._values.dtype, device=dev,
                is_coalesced=True, check_invariants=False,
            )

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
                return _sparse_detach_if_static((dense + values.sum()).reshape(self._size), values)
            nnz = int(self._col_indices.shape[-1])
            positions = jt.arange(nnz, dtype="int64").broadcast(self._col_indices.shape)
            rows = searchsorted(self._crow_indices[..., 1:], positions, right=True)
            indices = rows.cast("int64") * ncols + self._col_indices.cast("int64")
            if dense_tail:
                expanded = indices.reshape(batch + (nnz,) + (1,) * len(dense_tail)).broadcast(values.shape)
                return _sparse_detach_if_static(dense.scatter_add(batch_ndim, expanded, values).reshape(self._size), values)
            return _sparse_detach_if_static(dense.scatter_add(-1, indices, values).reshape(self._size), values)


def sparse_csr_tensor(crow_indices, col_indices, values, size=None, *, dtype=None,
                      device=None, pin_memory=False, requires_grad=False,
                      check_invariants=None):
    """Construct a CSR sparse tensor matching ``torch.sparse_csr_tensor``."""
    from . import jt
    from ...tensor_state import compatibility_owner
    owner = compatibility_owner(jt)
    val_t = owner.as_tensor(values, dtype=dtype, device=device)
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
    _validate_csr_size(size)
    if should_check:
        _validate_csr_structure(crow_t, col_t, val_t, size)
        _validate_csr_invariants(crow_t, col_t, val_t, size)
    csr = _SparseCSR(crow_t, col_t, val_t, size)
    if should_check:
        csr._validated_ver = csr._invariant_versions()
    return csr


def sparse_coo_tensor(indices=None, values=None, size=None, dtype=None, device=None,
                      requires_grad=False, is_coalesced=None, check_invariants=None,
                      pin_memory=False, **kwargs):
    """Construct a COO compatibility tensor, retaining scalar 2-D sparse storage."""
    del pin_memory
    if kwargs:
        bad = next(iter(kwargs))
        raise TypeError(
            f"sparse_coo_tensor() received an invalid combination of arguments - unexpected keyword argument {bad!r}"
        )
    from . import (
        _SparseCOO,
        jt,
        np,
    )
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
            val_dtype = owner.get_default_dtype() if dtype is None else dtype
            indices = owner.empty((len(size), 0), dtype=owner.int64, device=device)
            values = owner.empty((0,), dtype=val_dtype, device=device)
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
    values = owner.as_tensor(values, dtype=dtype, device=val_device)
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
    if indices.ndim != 2:
        raise RuntimeError(
            f"indices must be sparse_dim x nnz, but got: {list(indices.shape)}"
        )
    rank = int(indices.shape[0])
    nnz = int(indices.shape[1])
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
            _validate_coo_structure(indices, values, size)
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
        idx_np = indices._jt_host_numpy().astype("int64").reshape(rank, nnz)
        full = [int(idx_np[s].max()) + 1 if nnz > 0 else 0 for s in range(rank)] + tail
    coalesced = nnz < 2 if is_coalesced is None else bool(is_coalesced)
    _validate_coo_structure(indices, values, full)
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


def _sparse_coo_matmul_coo(left: _SparseCOO, right: _SparseCOO) -> _SparseCOO:
    import numpy as _np
    from . import jt
    from jittor._core.var import device_scope_like
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if left.ndim != 2 or right.ndim != 2:
        raise RuntimeError("torch.sparse.mm expects 2-D matrices")
    m, k1 = int(left.shape[0]), int(left.shape[1])
    k2, n = int(right.shape[0]), int(right.shape[1])
    if k1 != k2:
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({m}x{k1} and {k2}x{n})")
    lc = left.coalesce()
    rc = right.coalesce()
    l_idx, l_vals = lc.indices(), lc.values()
    r_idx, r_vals = rc.indices(), rc.values()
    owner = compatibility_owner(jt)
    dev = l_vals.device
    l_nnz = int(l_idx.shape[1])
    r_nnz = int(r_idx.shape[1])
    with device_scope_like(l_vals, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
        if l_nnz == 0 or r_nnz == 0:
            return sparse_coo_tensor(
                jt.empty((2, 0), dtype="int64"),
                jt.empty((0,), dtype=_jittor_dtype_name(l_vals.dtype)),
                size=(m, n), dtype=l_vals.dtype, device=dev,
                is_coalesced=True, check_invariants=False,
            )
        l_np = _np.asarray(l_idx._jt_host_numpy(), dtype=_np.int64).reshape(2, l_nnz)
        r_np = _np.asarray(r_idx._jt_host_numpy(), dtype=_np.int64).reshape(2, r_nnz)
        # Group right entries by row index k.
        by_k = {}
        for r_pos in range(r_nnz):
            by_k.setdefault(int(r_np[0, r_pos]), []).append(r_pos)
        out_i = []
        out_j = []
        l_sel = []
        r_sel = []
        for l_pos in range(l_nnz):
            k_val = int(l_np[1, l_pos])
            matches = by_k.get(k_val)
            if not matches:
                continue
            row_i = int(l_np[0, l_pos])
            for r_pos in matches:
                out_i.append(row_i)
                out_j.append(int(r_np[1, r_pos]))
                l_sel.append(l_pos)
                r_sel.append(r_pos)
        if not l_sel:
            return sparse_coo_tensor(
                jt.empty((2, 0), dtype="int64"),
                jt.empty((0,), dtype=_jittor_dtype_name(l_vals.dtype)),
                size=(m, n), dtype=l_vals.dtype, device=dev,
                is_coalesced=True, check_invariants=False,
            )
        pair_idx = jt.array(_np.asarray([out_i, out_j], dtype=_np.int64)).int64()
        prod_vals = l_vals[jt.array(_np.asarray(l_sel, dtype=_np.int64)).int64()] * r_vals[jt.array(_np.asarray(r_sel, dtype=_np.int64)).int64()]
        c_idx, c_vals = _coalesce_coo_pairs(pair_idx, prod_vals)
        return sparse_coo_tensor(
            c_idx, c_vals, size=(m, n),
            dtype=l_vals.dtype, device=dev,
            is_coalesced=True, check_invariants=False,
        )


def _validate_sparse_mm_dense(value, *, argument, csr=False):
    ndim = int(value.ndim)
    if argument == "mat1" and ndim == 1:
        raise IndexError(
            "Dimension out of range (expected to be in range of [-1, 0], but got -2)"
        )
    if argument == "mat1" and ndim == 0:
        raise IndexError("Dimension specified as -2 but tensor has no dimensions")
    if csr and ndim >= 3:
        raise RuntimeError(f"mat2 must be a matrix, got {ndim}-D tensor")
    if csr and argument == "mat2" and ndim == 1:
        raise RuntimeError("mat2 must be a matrix, got 1-D tensor")
    if ndim == 0:
        raise IndexError("Dimension specified as -2 but tensor has no dimensions")
    if ndim == 1:
        raise IndexError(
            "Dimension out of range (expected to be in range of [-1, 0], but got 1)"
        )
    if ndim != 2:
        raise RuntimeError(f"addmm: matrices expected, got {ndim}D tensor")
    return argument


class _RejectSparseCSRBackward:
    """Attach a backward edge that matches CPU dense-by-CSR autograd failure."""

    def __init__(self, value):
        self._value = value

    def __call__(self):
        from . import jt
        class Reject(jt.Function):
            def execute(inner, x):
                out = jt.zeros_like(x)
                out.start_grad()
                return out
            def grad(inner, grad_out):
                raise RuntimeError(
                    "sparse_addmm_sparse_backward: unsupported combination of layouts, "
                    "grad: Strided, mat1: SparseCsc, mat2: Strided"
                )
        return Reject()(self._value)


def sparse_mm(left, right):
    from . import jt
    from jittor._core.var import device_scope_like
    from jittor.sparse import sparse_array, spmm

    sparse_left = isinstance(left, (_SparseCOO, _SparseCSR))
    sparse_right = isinstance(right, (_SparseCOO, _SparseCSR))
    if not sparse_left and sparse_right:
        _validate_sparse_mm_dense(left, argument="mat1", csr=isinstance(right, _SparseCSR))
        if int(right.ndim) != 2:
            raise RuntimeError(f"addmm: matrices expected, got {right.ndim}D tensor")
        if int(left.shape[1]) != int(right.shape[0]):
            raise RuntimeError(
                f"addmm: Argument #3 (dense): Expected dim 0 size {right.shape[0]}, got {left.shape[1]}"
            )
        if left.device != right.device or left.dtype != right.dtype:
            raise RuntimeError("torch.sparse.mm requires matching devices and dtypes")
        right_dense = right.to_dense()
        if isinstance(right, _SparseCSR):
            right_dense = right_dense.detach()
        result = left.matmul(right_dense)
        if isinstance(right, _SparseCSR) and bool(getattr(right._values, "requires_grad", False)):
            anchor = _RejectSparseCSRBackward(right._values)().sum() * 0
            result = result + anchor
        return result
    if not sparse_left:
        raise TypeError("torch.sparse.mm expects a sparse input tensor")
    if not sparse_right:
        _validate_sparse_mm_dense(right, argument="mat2", csr=isinstance(left, _SparseCSR))
        if int(left.shape[1]) != int(right.shape[0]):
            raise RuntimeError(
                f"addmm: Argument #3 (dense): Expected dim 0 size {left.shape[1]}, got {right.shape[0]}"
            )
        if left.device != right.device or left.dtype != right.dtype:
            raise RuntimeError("torch.sparse.mm requires matching devices and dtypes")
    else:
        if left.device != right.device or left.dtype != right.dtype:
            raise RuntimeError("torch.sparse.mm requires matching devices and dtypes")
        if isinstance(left, _SparseCOO) != isinstance(right, _SparseCOO):
            if isinstance(left, _SparseCOO):
                message = "addmm: computation on CPU is not implemented for SparseCsr + Sparse @ SparseCsr"
            else:
                message = "addmm: computation on CPU is not implemented for Sparse + SparseCsr @ Sparse"
            raise RuntimeError(message)

    if isinstance(left, _SparseCOO) and isinstance(right, _SparseCOO):
        return _sparse_coo_matmul_coo(left, right)
    if isinstance(left, _SparseCSR) and isinstance(right, _SparseCSR):
        return _sparse_coo_matmul_coo(left.to_sparse_coo(), right.to_sparse_coo()).to_sparse_csr()
    if isinstance(left, _SparseCSR):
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
            output = output + coo.values.sum() + right[:0].sum()
        return output

def sparse_addmm(input, mat1, mat2, *, beta=1, alpha=1):
    mm_res = sparse_mm(mat1, mat2)
    if isinstance(mm_res, (_SparseCOO, _SparseCSR)):
        mm_res = mm_res.to_dense()
    in_dense = _as_dense(input)
    if beta == 0:
        return (mm_res * alpha).broadcast(in_dense.shape) if tuple(in_dense.shape) != tuple(mm_res.shape) else mm_res * alpha
    return in_dense * beta + mm_res * alpha


def sparse_sampled_addmm(input, mat1, mat2, *, beta=1, alpha=1):
    from . import jt
    from jittor._core.var import device_scope_like
    from jittor.ops.search import searchsorted
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner

    if isinstance(input, _SparseCOO):
        backend = "SparseCUDA" if str(input.device).startswith("cuda") else "SparseCPU"
        raise NotImplementedError(
            f"Could not run 'aten::sparse_sampled_addmm' with arguments from the '{backend}' backend."
        )
    if not isinstance(input, _SparseCSR):
        raise TypeError("torch.sparse.sampled_addmm expects a sparse CSR input tensor")
    if len(input._size) != 2 or mat1.ndim != 2 or mat2.ndim != 2:
        raise RuntimeError("torch.sparse.sampled_addmm expects 2-D matrices")
    m, n = input._size
    if int(mat1.shape[0]) != m or int(mat2.shape[1]) != n or int(mat1.shape[1]) != int(mat2.shape[0]):
        raise RuntimeError("torch.sparse.sampled_addmm shape mismatch")
    owner = compatibility_owner(jt)
    vals = input._values
    dev = vals.device
    nnz = input._nnz()
    with device_scope_like(vals, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
        if nnz == 0:
            new_vals = vals * beta
        else:
            crow64 = input._crow_indices.int64()
            col64 = input._col_indices.int64()
            positions = jt.arange(nnz, dtype="int64")
            rows = searchsorted(crow64[1:], positions, right=True).int64()
            dots = (mat1[rows] * mat2.transpose(0, 1)[col64]).sum(dim=-1)
            new_vals = dots * alpha if beta == 0 else vals * beta + dots * alpha
        return sparse_csr_tensor(
            input._crow_indices.clone(), input._col_indices.clone(), new_vals,
            size=input._size, check_invariants=False,
        )


def sparse_softmax(input, dim, *, dtype=None):
    import numpy as _np
    from . import jt
    from jittor._core.var import device_scope_like
    from ...frontend import tensor_frontend
    from ...tensor_state import compatibility_owner
    from ...types import _dtype_to_str

    if not isinstance(input, _SparseCOO):
        raise TypeError("torch.sparse.softmax expects a sparse COO tensor")
    c = input.coalesce()
    ndim = c.ndim
    sdim = c.sparse_dim()
    d = int(dim)
    if d < 0:
        d += ndim
    if d < 0 or d >= ndim:
        raise IndexError(f"Dimension out of range (got {dim} for {ndim}D tensor)")
    if d >= sdim:
        raise RuntimeError(
            f"torch.sparse.softmax: dim {d} must be a sparse dimension (< {sdim})"
        )
    idx, vals = c.indices(), c.values()
    owner = compatibility_owner(jt)
    dev = vals.device
    nnz = int(idx.shape[1])
    with device_scope_like(vals, prefer_reference=True), tensor_frontend(owner.Var, device=dev):
        if dtype is not None:
            vals = vals.cast(_dtype_to_str(dtype))
        if nnz == 0:
            return sparse_coo_tensor(
                idx.clone(), vals.clone(), size=c.shape,
                dtype=vals.dtype, device=dev,
                is_coalesced=True, check_invariants=False,
            )
        other_axes = [ax for ax in range(sdim) if ax != d]
        if not other_axes:
            mx = vals.max(dim=0, keepdims=True)
            ex = jt.exp(vals - mx)
            sm = ex / ex.sum(dim=0, keepdims=True)
        else:
            idx_np = _np.asarray(idx._jt_host_numpy(), dtype=_np.int64).reshape(sdim, nnz)
            keys = idx_np[other_axes]
            order = _np.lexsort(keys[::-1])
            sorted_keys = keys[:, order]
            diff = (sorted_keys[:, 1:] != sorted_keys[:, :-1]).any(axis=0)
            starts = _np.concatenate((_np.array([0], dtype=_np.int64), _np.flatnonzero(diff) + 1))
            num_groups = int(starts.shape[0])
            sorted_gid = _np.zeros(nnz, dtype=_np.int64)
            if num_groups > 1:
                sorted_gid[starts[1:]] = 1
                sorted_gid = _np.cumsum(sorted_gid)
            gid_np = _np.empty(nnz, dtype=_np.int64)
            gid_np[order] = sorted_gid
            # Compute group-wise max in numpy/device safely, then differentiable exp / index_add sum.
            vals_np = _np.asarray(vals._jt_host_numpy())
            grp_max_np = _np.full((num_groups,) + vals_np.shape[1:], -_np.inf, dtype=vals_np.dtype)
            _np.maximum.at(grp_max_np, gid_np, vals_np)
            gid_v = jt.array(gid_np).int64()
            max_per_entry = jt.array(grp_max_np)[gid_v].cast(_jittor_dtype_name(vals.dtype))
            ex = jt.exp(vals - max_per_entry)
            tail_shape = [int(s) for s in vals.shape[1:]]
            grp_sum = jt.zeros([num_groups] + tail_shape, dtype=_jittor_dtype_name(vals.dtype))
            grp_sum = grp_sum.index_add(0, gid_v, ex)
            sm = ex / grp_sum[gid_v]
        return sparse_coo_tensor(
            idx.clone(), sm, size=c.shape,
            dtype=sm.dtype, device=dev,
            is_coalesced=True, check_invariants=False,
        )


class SparseFloatTensor:
    """Legacy ``torch.sparse.FloatTensor`` COO constructor."""

    def __new__(cls, *args, **kwargs):
        from . import jt
        from ...tensor_state import compatibility_owner
        owner = compatibility_owner(jt)
        dtype = kwargs.pop("dtype", owner.float32)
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
        return sparse_coo_tensor(size=shape, dtype=getattr(owner, cls._value_type), device=device)


class SparseHalfTensor(_SparseFactory):
    """Legacy half-precision COO constructor."""
    _value_type = "float16"


class SparseDoubleTensor(_SparseFactory):
    """Legacy double-precision COO constructor."""
    _value_type = "float64"
