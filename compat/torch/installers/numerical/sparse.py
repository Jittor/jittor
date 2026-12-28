"""Torch numerical sparse operations."""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

class _SparseCOO:
    is_sparse = True

    def __init__(self, dense=None, *, coo=None, coalesced=False, indices=None, values=None):
        self._dense = dense
        self._coo = coo
        self._coalesced = coalesced
        self._indices = indices
        self._values = values

    def to_dense(self):
        if self._coo is not None:
            return self._coo.to_dense()
        return self._dense

    @property
    def shape(self):
        return (self._coo if self._coo is not None else self._dense).shape

    @property
    def ndim(self):
        return len(self.shape)

    def dim(self):
        return len(self.shape)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    @property
    def dtype(self):
        return (self._coo if self._coo is not None else self._dense).dtype

    @property
    def device(self):
        return (self._coo.values if self._coo is not None else self._dense).device

    def _scalar_coo(self):
        if self._coo is None:
            raise NotImplementedError("this operation requires a 2-D scalar COO tensor")
        return self._coo

    def _nnz(self):
        if self._coo is not None:
            return int(self._coo.nnz)
        if self._values is not None:
            return int(self._values.shape[0])
        return int(self.coalesce()._values.shape[0])

    def is_coalesced(self):
        return self._coalesced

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
        self._dense = self.to_dense() + _as_dense(other)
        self._coo = None
        self._coalesced = False
        self._indices = None
        self._values = None
        return self
    def t(self):
        if self._coo is not None:
            return _SparseCOO(coo=self._coo.t())
        return _SparseCOO(self._dense.t())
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
        return int(self._values.shape[-1]) if self._values.ndim > 0 else 0

    def to_dense(self):
        from . import jt
        from jittor._core.var import device_scope_like
        from jittor.ops.search import searchsorted

        values = self._values
        batch = self._size[:-2]
        nrows, ncols = self._size[-2:]
        with device_scope_like(values):
            dense = jt.zeros(batch + (nrows * ncols,), dtype=values.dtype)
            if values.numel() == 0:
                return (dense + values.sum()).reshape(self._size)
            positions = jt.arange(values.shape[-1], dtype="int64").broadcast(values.shape)
            rows = searchsorted(self._crow_indices[..., 1:], positions, right=True)
            indices = rows.cast("int64") * ncols + self._col_indices.cast("int64")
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
    crow_dt = (
        crow_indices.dtype
        if isinstance(crow_indices, jt.Var) and _jittor_dtype_name(crow_indices.dtype) in ("int32", "int64")
        else owner.int64
    )
    col_dt = (
        col_indices.dtype
        if isinstance(col_indices, jt.Var) and _jittor_dtype_name(col_indices.dtype) in ("int32", "int64")
        else owner.int64
    )
    crow_t = owner.as_tensor(crow_indices, dtype=crow_dt, device=dev)
    col_t = owner.as_tensor(col_indices, dtype=col_dt, device=dev)
    if requires_grad and not val_t.requires_grad:
        val_t = val_t.detach().requires_grad_(True)
    if size is None:
        nrows = int(crow_t.shape[-1]) - 1
        ncols = int(col_t.max().item()) + 1 if int(col_t.numel()) > 0 else 0
        size = tuple(int(s) for s in crow_t.shape[:-1]) + (nrows, ncols)
    else:
        size = tuple(int(s) for s in size)
    return _SparseCSR(crow_t, col_t, val_t, size)


def sparse_coo_tensor(indices=None, values=None, size=None, dtype=None, device=None,
                      requires_grad=False, is_coalesced=None, **kwargs):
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

    rank = int(indices.shape[0])
    nnz = int(indices.shape[1]) if indices.ndim == 2 else int(indices.shape[0])
    tail = [int(d) for d in values.shape[1:]]
    if indices.ndim == 2 and rank == 2 and values.ndim == 1 and (size is None or len(size) == 2):
        from jittor.sparse import sparse_array

        with device_scope_like(values, prefer_reference=True):
            if size is None:
                size = tuple(int(indices[axis].max().item()) + 1 if nnz else 0 for axis in range(rank))
            coalesced = nnz < 2 if is_coalesced is None else bool(is_coalesced)
            return _SparseCOO(coo=sparse_array(indices, values, jt.NanoVector(size)), coalesced=coalesced)

    idx_np = indices.numpy().astype("int64").reshape(rank, -1)
    if size is not None:
        full = [int(s) for s in size]
    else:
        full = [int(idx_np[s].max()) + 1 if nnz > 0 else 0 for s in range(rank)] + tail
    sparse_shape, tail_shape = full[:rank], full[rank:]
    prod = 1
    for d in sparse_shape:
        prod *= int(d)
    linear = np.zeros(nnz, dtype="int64")
    stride = 1
    for s in range(rank - 1, -1, -1):
        linear = linear + idx_np[s] * stride
        stride *= int(sparse_shape[s])
    with device_scope_like(values, prefer_reference=True), tensor_frontend(
        owner.Var, device=target_device
    ):
        flat = jt.zeros([prod] + tail_shape, dtype=_jittor_dtype_name(values.dtype))
        if nnz > 0:
            linear_t = jt.array(linear).int64()
            flat = flat.index_add(0, linear_t, values.reshape([nnz] + tail_shape))
        dense_out = flat.reshape(sparse_shape + tail_shape)
    return _SparseCOO(dense_out)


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
