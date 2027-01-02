"""Nested tensor, tensor-size, and leaf-parameter compatibility."""
from operator import index
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import numpy as np
from typing import Any, cast
import jittor as jt
from jittor_core import Var as _NativeVar
from ..diagnostics import EXPECTED, swallowed
from .tensor_state import get_tensor_state, compatibility_owner

_STRIDED_LAYOUT_OBJ: Any = None
_JAGGED_LAYOUT_OBJ: Any = None
_LAYOUT_TYPE: Any = None
_NEXT_RAGGED_ID = 0


def _bind_nested_layouts(strided_obj, jagged_obj, layout_type):
    global _STRIDED_LAYOUT_OBJ, _JAGGED_LAYOUT_OBJ, _LAYOUT_TYPE
    _STRIDED_LAYOUT_OBJ = strided_obj
    _JAGGED_LAYOUT_OBJ = jagged_obj
    _LAYOUT_TYPE = layout_type


class _RaggedSymInt:
    """Symbolic ragged dimension marker (e.g. ``j1``, ``j2``) for jagged NestedTensor."""

    __slots__ = ("_id",)

    def __init__(self, sym_id):
        self._id = int(sym_id)

    def __repr__(self):
        return f"j{self._id}"

    def __str__(self):
        return f"j{self._id}"

    def __eq__(self, other):
        if isinstance(other, _RaggedSymInt):
            return self._id == other._id
        return False

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(("_RaggedSymInt", self._id))

    def __reduce__(self):
        return (_RaggedSymInt, (self._id,))


def _next_ragged_symint():
    global _NEXT_RAGGED_ID
    _NEXT_RAGGED_ID += 1
    return _RaggedSymInt(_NEXT_RAGGED_ID)


_tuple_new, _tuple_getitem, _tuple_add, _tuple_mul = (
    tuple.__new__, tuple.__getitem__, tuple.__add__, tuple.__mul__
)


class Size(tuple):
    """torch.Size tuple subclass with .numel(); module-level so it pickles cleanly."""
    __slots__ = ()

    def __new__(cls, sizes=()):
        # torch.Size stores plain ints read through __index__, while allowing
        # symbolic ragged markers from jagged NestedTensor.shape.
        st = type(sizes)
        if st is _TorchSize and cls is _TorchSize:
            return sizes
        if st is tuple or st is list:
            for d in sizes:
                if type(d) is not int:
                    break
            else:
                return _tuple_new(cls, sizes)
        return _tuple_new(cls, (d if isinstance(d, _RaggedSymInt) else index(d) for d in sizes))

    def __repr__(self):
        return f"torch.Size({list(self)!r})"

    def numel(self):
        n = 1
        for d in self:
            n *= d if type(d) is int else index(d)
        return n

    def __getitem__(self, key):
        return _tuple_new(_TorchSize, _tuple_getitem(self, key)) if type(key) is slice else _tuple_getitem(self, key)

    def __add__(self, other):
        if type(other) is _TorchSize:
            return _tuple_new(_TorchSize, _tuple_add(self, other))
        return _TorchSize(_tuple_add(self, other)) if isinstance(other, tuple) else NotImplemented

    def __radd__(self, other):
        return _TorchSize(other + tuple(self)) if isinstance(other, tuple) else NotImplemented

    def __mul__(self, count):
        res = _tuple_mul(self, count)
        return _tuple_new(_TorchSize, res) if res is not NotImplemented else NotImplemented

    def __rmul__(self, count):
        res = _tuple_mul(self, count)
        return _tuple_new(_TorchSize, res) if res is not NotImplemented else NotImplemented


_TorchSize = Size


def _coerce_nested_rows(tensors, *, dtype=None, device=None):
    items = list(tensors)
    if len(items) == 0:
        raise RuntimeError("Cannot construct a nested tensor from an empty tensor list")
    owner = compatibility_owner(jt)
    rows = []
    for t in items:
        if isinstance(t, jt.Var) and dtype is None and device is None:
            if type(t) is jt.Var and owner is not jt:
                from .frontend import tensor_as_subclass
                t = tensor_as_subclass(t, owner.Tensor)
            rows.append(t)
        else:
            rows.append(owner.as_tensor(t, dtype=dtype, device=device))
    if any(int(r.ndim) == 0 for r in rows):
        raise RuntimeError("Cannot construct a nested tensor from a list of zero-dim tensors")
    sample_dim = int(rows[0].ndim)
    if any(int(r.ndim) != sample_dim for r in rows):
        raise RuntimeError("All tensors in a nested tensor must have the same number of dimensions")
    return rows


class _NestedTensorBase:
    """Common nested-tensor protocol shared by strided and jagged layouts."""

    is_nested = True
    _tensors: list

    def unbind(self, dim=0):
        if dim not in (0, None):
            raise NotImplementedError("nested tensor shim only supports unbind(dim=0)")
        return tuple(self._tensors)

    def __len__(self):
        return len(self._tensors)

    def __iter__(self):
        return iter(self._tensors)

    def numel(self):
        return sum(int(t.numel()) for t in self._tensors)

    def _nested_tensor_size(self):
        """Return an int64 tensor of per-element shapes matching PyTorch's nested tensor API."""
        rows = [[int(d) for d in t.shape] for t in self._tensors]
        owner = compatibility_owner(jt)
        arr = np.asarray(rows, dtype=np.int64)
        if owner is not jt:
            return owner.tensor(arr, dtype=owner.int64, device="cpu")
        return jt.array(arr).int64()

    def numpy(self):
        return cast(Any, self).to_padded_tensor(0).numpy()

    def tolist(self):
        return [cast(Any, t).tolist() for t in self._tensors]

    def equal(self, other):
        if not isinstance(other, _NestedTensorBase):
            return False
        if type(self) is not type(other) or len(self) != len(other):
            return False
        return all(
            bool(cast(Any, (a == b)).all().item()) if tuple(a.shape) == tuple(b.shape) else False
            for a, b in zip(self._tensors, other._tensors)
        )


class _StridedNestedTensor(_NestedTensorBase):
    """Strided nested tensor view returned when ``layout=torch.strided`` (the default)."""

    def __init__(self, tensors, *, dtype=None, device=None):
        self._tensors = _coerce_nested_rows(tensors, dtype=dtype, device=device)

    @classmethod
    def from_tensors(cls, tensors, *, dtype=None, device=None):
        return cls(tensors, dtype=dtype, device=device)

    @property
    def layout(self):
        return _STRIDED_LAYOUT_OBJ if _STRIDED_LAYOUT_OBJ is not None else "strided"

    @property
    def ndim(self):
        return 1 + int(self._tensors[0].ndim)

    def dim(self):
        return self.ndim

    @property
    def dtype(self):
        return self._tensors[0].dtype

    @property
    def device(self):
        return self._tensors[0].device

    @property
    def shape(self):
        raise RuntimeError(
            "Internal error: NestedTensorImpl doesn't support sizes. Please file an issue."
        )

    def size(self, dim=None):
        if dim is None:
            raise RuntimeError(
                "Internal error: NestedTensorImpl doesn't support sizes. Please file an issue."
            )
        d = index(dim)
        nd = self.ndim
        if not (-nd <= d < nd):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {d})"
            )
        d %= nd
        if d == 0:
            return len(self._tensors)
        sizes = {int(t.shape[d - 1]) for t in self._tensors}
        if len(sizes) == 1:
            return next(iter(sizes))
        raise RuntimeError(f"Given dimension {d} is irregular and does not have a size.")

    def is_contiguous(self, *args, **kwargs):
        return True

    def contiguous(self):
        return self

    def to_padded_tensor(self, padding=0.0, output_size=None):
        rows = self._tensors
        inner_ndim = int(rows[0].ndim)
        max_inner = [max(int(r.shape[k]) for r in rows) for k in range(inner_ndim)]
        if output_size is not None:
            out_sz = tuple(int(x) for x in output_size)
            if len(out_sz) != 1 + inner_ndim:
                raise ValueError(
                    f"output_size length {len(out_sz)} does not match nested tensor dim {1 + inner_ndim}"
                )
            if out_sz[0] != len(rows):
                raise ValueError(
                    f"output_size batch {out_sz[0]} does not match nested tensor batch {len(rows)}"
                )
            for k in range(inner_ndim):
                if out_sz[1 + k] < max_inner[k]:
                    raise ValueError(
                        f"output_size[{1 + k}]={out_sz[1 + k]} is smaller than the longest nested sample ({max_inner[k]})"
                    )
            target_inner = list(out_sz[1:])
        else:
            target_inner = max_inner
        owner = compatibility_owner(jt)
        padded_rows = []
        for row in rows:
            cur = row
            for k, tgt in enumerate(target_inner):
                cur_len = int(cur.shape[k])
                if cur_len < tgt:
                    pad_shape = [int(s) for s in cur.shape]
                    pad_shape[k] = tgt - cur_len
                    pad_chunk = owner.full(pad_shape, padding, dtype=self.dtype, device=cur.device)
                    cur = owner.cat([cur, pad_chunk], dim=k)
            padded_rows.append(cur)
        return owner.stack(padded_rows, dim=0)

    def clone(self):
        return _StridedNestedTensor.from_tensors([t.clone() for t in self._tensors])

    def detach(self):
        return _StridedNestedTensor.from_tensors([t.detach() for t in self._tensors])

    def cpu(self):
        return _StridedNestedTensor.from_tensors([cast(Any, t).cpu() for t in self._tensors])

    def cuda(self, *args, **kwargs):
        return _StridedNestedTensor.from_tensors([cast(Any, t).cuda(*args, **kwargs) for t in self._tensors])

    def bool(self):
        return self.to(dtype=compatibility_owner(jt).bool)

    def to(self, *args, **kwargs):
        converted = [t.to(*args, **kwargs) for t in self._tensors]
        if all(a is b for a, b in zip(converted, self._tensors)):
            return self
        return _StridedNestedTensor.from_tensors(converted)

    def __getitem__(self, item):
        if isinstance(item, (int, np.integer)):
            return self._tensors[int(item)]
        if isinstance(item, slice):
            return _StridedNestedTensor.from_tensors(self._tensors[item])
        raise TypeError(f"strided nested tensor does not support indexing with {type(item)}")

    def __reduce__(self):
        return (_rebuild_strided_nested_tensor, (_encode_nested_reduce(self._tensors),))

    def __repr__(self):
        body = ",\n  ".join(repr(t) for t in self._tensors)
        return f"nested_tensor([\n  {body}\n])"


_StridedNestedTensor.__name__ = "Tensor"


def _encode_nested_reduce(tensors):
    return [
        (t._jt_host_numpy(), _jittor_dtype_name(t.dtype)) if isinstance(t, jt.Var) else t
        for t in tensors
    ]


def _decode_nested_reduce(encoded_tensors):
    return [
        item if isinstance(item, jt.Var) else _rebuild_var_from_numpy(*item)
        for item in encoded_tensors
    ]


def _rebuild_strided_nested_tensor(encoded_tensors):
    return _StridedNestedTensor.from_tensors(_decode_nested_reduce(encoded_tensors))


class NestedTensor(_NestedTensorBase):
    """Jagged nested-tensor implementation matching ``torch.jagged`` layout."""

    def __init__(self, tensors, ragged_idx=None, *, dtype=None, device=None):
        self._tensors = _coerce_nested_rows(tensors, dtype=dtype, device=device)
        owner = compatibility_owner(jt)
        sample_dim = int(self._tensors[0].ndim)
        self._ragged_idx = 1 if ragged_idx is None else int(ragged_idx)
        if not (1 <= self._ragged_idx <= sample_dim):
            raise ValueError(
                f"ragged_idx must be in [1, {sample_dim}], got {self._ragged_idx}"
            )
        cat_dim = self._ragged_idx - 1
        for row in self._tensors[1:]:
            for d in range(sample_dim):
                if d != cat_dim and int(row.shape[d]) != int(self._tensors[0].shape[d]):
                    raise RuntimeError(
                        "Found dimension inconsistency when constructing jagged NestedTensor"
                    )
        self._values = owner.cat(self._tensors, dim=cat_dim) if hasattr(owner, "cat") else jt.concat(self._tensors, dim=cat_dim)
        lengths = [int(t.shape[cat_dim]) for t in self._tensors]
        offs = [0]
        for length in lengths:
            offs.append(offs[-1] + length)
        self._offsets = owner.tensor(offs, dtype=owner.int64, device=self._values.device)
        self._lengths = None
        self._min_seqlen = None
        self._max_seqlen = None
        self._ragged_size = _next_ragged_symint()

    @classmethod
    def from_tensors(cls, tensors, ragged_idx=None, *, dtype=None, device=None):
        return cls(list(tensors), ragged_idx=ragged_idx, dtype=dtype, device=device)

    @classmethod
    def from_jagged(
        cls,
        values,
        offsets=None,
        lengths=None,
        jagged_dim=None,
        min_seqlen=None,
        max_seqlen=None,
        *,
        ragged_idx=None,
    ):
        if offsets is None and lengths is None:
            raise RuntimeError(
                "nested_tensor_from_jagged(): At least one of offsets or lengths is required."
            )
        owner = compatibility_owner(jt)
        if not isinstance(values, jt.Var):
            values = owner.as_tensor(values)
        elif type(values) is jt.Var and owner is not jt:
            from .frontend import tensor_as_subclass
            values = tensor_as_subclass(values, owner.Tensor)

        if jagged_dim is not None:
            eff_jagged_dim = int(jagged_dim)
        elif ragged_idx is not None:
            eff_jagged_dim = int(ragged_idx)
        else:
            eff_jagged_dim = 1
        if eff_jagged_dim < 1:
            raise ValueError(f"Expected jagged_dim >=1, but got {eff_jagged_dim}.")
        if eff_jagged_dim > int(values.ndim):
            raise IndexError("tuple index out of range")

        def _as_meta_tensor(meta):
            if not isinstance(meta, jt.Var):
                return owner.tensor(meta, dtype=owner.int64, device=values.device)
            if type(meta) is jt.Var and owner is not jt:
                from .frontend import tensor_as_subclass
                return tensor_as_subclass(meta, owner.Tensor)
            return meta

        if offsets is None:
            len_t = _as_meta_tensor(lengths)
            zero = owner.zeros((1,), dtype=owner.int64, device=values.device)
            csum = len_t.to(dtype=owner.int64).cumsum(0)
            offsets = owner.cat([zero, csum], dim=0)
            stored_lengths = None
        else:
            offsets = _as_meta_tensor(offsets)
            stored_lengths = None if lengths is None else _as_meta_tensor(lengths)

        offs = [int(x) for x in np.asarray(
            offsets._jt_host_numpy()).reshape(-1)]
        result = cls.__new__(cls)
        result._ragged_idx = eff_jagged_dim
        result._values = values
        result._offsets = offsets
        result._lengths = stored_lengths
        result._min_seqlen = None if min_seqlen is None else int(min_seqlen)
        result._max_seqlen = None if max_seqlen is None else int(max_seqlen)
        result._ragged_size = _next_ragged_symint()
        result._tensors = list(result._rows(offsets_host=offs))
        return result

    @property
    def shape(self):
        sample = [int(s) for s in self._tensors[0].shape]
        sample[self._ragged_idx - 1] = self._ragged_size
        return _TorchSize((len(self._tensors), *sample))

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def dtype(self):
        return self._values.dtype

    @property
    def device(self):
        return self._values.device

    @property
    def layout(self):
        return _JAGGED_LAYOUT_OBJ if _JAGGED_LAYOUT_OBJ is not None else "jagged"

    def dim(self):
        return self.ndim

    def size(self, dim=None):
        if dim is None:
            return self.shape
        d = index(dim)
        nd = self.ndim
        if not (-nd <= d < nd):
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-nd}, {nd - 1}], but got {d})"
            )
        return self.shape[d % nd]

    def values(self):
        return self._values

    def offsets(self):
        return self._offsets

    def lengths(self):
        return self._lengths

    def is_contiguous(self, *args, **kwargs):
        return self._lengths is None

    def contiguous(self):
        return self

    def _rows(self, *, offsets_host=None):
        values, lengths = self._values, self._lengths
        cat_dim = self._ragged_idx - 1
        offs = offsets_host
        if offs is None:
            offs = [int(x) for x in np.asarray(
                self._offsets._jt_host_numpy()).reshape(-1)]
        lens = None if lengths is None else [int(x) for x in
            np.asarray(lengths._jt_host_numpy()).reshape(-1)]
        if lens is not None and len(lens) != len(offs) - 1:
            raise ValueError("lengths must contain one entry per nested sample")
        tensors = []
        for idx_i, (start, end) in enumerate(zip(offs[:-1], offs[1:])):
            if lens is not None:
                end = start + lens[idx_i]
            if start < 0 or end < start or end > int(values.shape[cat_dim]):
                raise ValueError("nested offsets/lengths exceed the values buffer")
            sl = [slice(None)] * values.ndim
            sl[cat_dim] = slice(start, end)
            tensors.append(values[tuple(sl)])
        if not tensors:
            raise NotImplementedError("empty nested batch is not supported")
        return tuple(tensors)

    def sum(self, dim=None, keepdim=False, *, dtype=None):
        if dim is None:
            if keepdim:
                raise NotImplementedError("nested complete sum with keepdim is not implemented")
            return self._values.sum(dtype=dtype)
        if isinstance(dim, (tuple, list)):
            if len(dim) != 1:
                raise NotImplementedError("nested sum supports one ragged dimension")
            dim = dim[0]
        axis = index(dim)
        if not -self.ndim <= axis < self.ndim:
            raise IndexError("nested sum dimension out of range")
        axis %= self.ndim
        if axis != self._ragged_idx:
            raise NotImplementedError("nested sum supports only the ragged dimension")
        if self._lengths is not None:
            raise RuntimeError(
                "sum(): reducing across the ragged dimension is not supported "
                "for non-contiguous nested tensors with holes"
            )
        owner = compatibility_owner(jt)
        return owner.stack([
            row.sum(dim=axis - 1, keepdim=keepdim, dtype=dtype)
            for row in self._rows()
        ], dim=0)

    def to_padded_tensor(self, padding=0, output_size=None):
        if self._lengths is not None:
            raise RuntimeError(
                "to_padded_tensor(): not supported for nested tensors with holes"
            )
        cat_dim = self._ragged_idx - 1
        rows = self._rows()
        max_len = max(int(row.shape[cat_dim]) for row in rows)
        sample_shape = [int(s) for s in rows[0].shape]
        if output_size is not None:
            output_size = tuple(int(x) for x in output_size)
            if len(output_size) != 1 + len(sample_shape):
                raise ValueError(
                    f"output_size length {len(output_size)} does not match nested tensor dim {1 + len(sample_shape)}"
                )
            if output_size[0] != len(rows):
                raise ValueError(
                    f"output_size batch {output_size[0]} does not match nested tensor batch {len(rows)}"
                )
            sample_shape = list(output_size[1:])
            if sample_shape[cat_dim] < max_len:
                raise ValueError(
                    f"output_size[{1 + cat_dim}]={sample_shape[cat_dim]} is smaller than the longest nested sample ({max_len})"
                )
        else:
            sample_shape[cat_dim] = (
                self._max_seqlen if self._max_seqlen is not None else max_len
            )
        target_len = sample_shape[cat_dim]
        owner = compatibility_owner(jt)
        padded_rows = []
        for row in rows:
            cur_len = int(row.shape[cat_dim])
            if cur_len > target_len:
                sl = [slice(None)] * row.ndim
                sl[cat_dim] = slice(0, target_len)
                row = row[tuple(sl)]
            elif cur_len < target_len:
                pad_shape = [int(s) for s in row.shape]
                pad_shape[cat_dim] = target_len - cur_len
                pad_chunk = owner.full(pad_shape, padding, dtype=self.dtype, device=row.device)
                row = owner.cat([row, pad_chunk], dim=cat_dim)
            padded_rows.append(row)
        return owner.stack(padded_rows, dim=0)

    def __getitem__(self, item):
        tail = ()
        if isinstance(item, tuple):
            if not item:
                return self
            item, tail = item[0], item[1:]

        def _tensor_item(t):
            return t[tail] if tail else t

        if isinstance(item, jt.Var):
            arr = np.asarray(cast(Any, item)._jt_host_numpy())
            if arr.ndim == 0:
                return _tensor_item(self._tensors[int(arr)])
            indices = np.flatnonzero(arr).tolist() if arr.dtype == np.bool_ else [int(x) for x in arr.reshape(-1)]
            return NestedTensor.from_tensors([_tensor_item(self._tensors[i]) for i in indices], self._ragged_idx)
        if isinstance(item, np.ndarray):
            if item.ndim == 0:
                return _tensor_item(self._tensors[int(item)])
            indices = np.flatnonzero(item).tolist() if item.dtype == np.bool_ else [int(x) for x in item.reshape(-1)]
            return NestedTensor.from_tensors([_tensor_item(self._tensors[i]) for i in indices], self._ragged_idx)
        if isinstance(item, slice):
            return NestedTensor.from_tensors([_tensor_item(t) for t in self._tensors[item]], self._ragged_idx)
        if isinstance(item, (list, tuple)):
            if item and all(isinstance(x, (bool, np.bool_)) for x in item):
                indices = [i for i, flag in enumerate(item) if flag]
            else:
                indices = [int(x) for x in item]
            return NestedTensor.from_tensors([_tensor_item(self._tensors[i]) for i in indices], self._ragged_idx)
        if isinstance(item, (int, np.integer)):
            return _tensor_item(self._tensors[int(item)])
        raise TypeError(f"nested tensor shim does not support indexing with {type(item)}")

    def clone(self):
        return NestedTensor.from_tensors([t.clone() for t in self._tensors], self._ragged_idx)

    def detach(self):
        return NestedTensor.from_tensors([t.detach() for t in self._tensors], self._ragged_idx)

    def cpu(self):
        return NestedTensor.from_tensors([cast(Any, t).cpu() for t in self._tensors], self._ragged_idx)

    def cuda(self, *args, **kwargs):
        return NestedTensor.from_tensors([cast(Any, t).cuda(*args, **kwargs) for t in self._tensors], self._ragged_idx)

    def bool(self):
        return self.to(dtype=compatibility_owner(jt).bool)

    def to(self, *args, **kwargs):
        values = self._values.to(*args, **kwargs)
        if values is self._values:
            return self
        offsets = self._offsets.to(device=values.device)
        lengths = (None if self._lengths is None else
                   self._lengths.to(device=values.device))
        return type(self).from_jagged(
            values,
            offsets,
            lengths=lengths,
            jagged_dim=self._ragged_idx,
            min_seqlen=self._min_seqlen,
            max_seqlen=self._max_seqlen,
        )

    def unsqueeze(self, dim):
        sample_dim = self._tensors[0].ndim
        d = int(dim)
        if d < 0:
            d += sample_dim + 1
        if d == 0:
            d = 1
        return NestedTensor.from_tensors(
            [cast(Any, t).unsqueeze(d - 1 if d > 0 else d) for t in self._tensors],
            self._ragged_idx,
        )

    def _nested_tensor_size(self):
        rows = [[int(d) for d in t.shape] for t in self._tensors]
        arr = np.asarray(rows, dtype=np.int64)
        owner = compatibility_owner(jt)
        if owner is not jt:
            return owner.tensor(arr, dtype=owner.int64, device=self._values.device)
        out = jt.array(arr).int64()
        if getattr(self._values, "is_cuda", False) and hasattr(out, "cuda"):
            return out.cuda()
        return out

    def __reduce__(self):
        return (_rebuild_nested_tensor, (_encode_nested_reduce(self._tensors), self._ragged_idx))

    def __repr__(self):
        return f"NestedTensor(values={self._values}, offsets={self._offsets})"


_NestedTensor = NestedTensor


def _rebuild_nested_tensor(encoded_tensors, ragged_idx):
    return NestedTensor.from_tensors(_decode_nested_reduce(encoded_tensors), ragged_idx=ragged_idx)


_TensorMetaBase = jt.core._tensor_meta_base() if hasattr(jt.core, "_tensor_meta_base") else type


class _TensorIdentityMeta(_TensorMetaBase):
    # A ragged shape cannot be stored in a dense VarHolder. Recognize the
    # packed representation only at the public Tensor root, never through
    # an inherited check on Parameter or a user-defined Tensor subclass.
    def __instancecheck__(cls, instance):
        if cls.__base__ is _NativeVar and (
            issubclass(type(instance), _NestedTensorBase)
            or getattr(type(instance), "_is_dtensor_class", False)
        ):
            return True
        return type.__instancecheck__(cls, instance)

    def __subclasscheck__(cls, subclass):
        return (type.__subclasscheck__(cls, subclass) or
                (cls.__base__ is _NativeVar and (
                    issubclass(subclass, _NestedTensorBase)
                    or getattr(subclass, "_is_dtensor_class", False))))


def nested_tensor_type():
    """Return the jagged type without allocating or changing Tensor identity."""
    return _NestedTensor


def nested_tensor_rebuild(template, values, offsets, *, lengths=None,
                          preserve_ragged_identity=False):
    if not isinstance(template, _NestedTensor):
        raise TypeError("a compatible nested template is required")
    if type(preserve_ragged_identity) is not bool:
        raise TypeError("preserve_ragged_identity must be bool")
    return _NestedTensor.from_jagged(
        values,
        offsets,
        lengths=lengths,
        jagged_dim=template._ragged_idx,
        min_seqlen=template._min_seqlen,
        max_seqlen=template._max_seqlen,
    )


def _rebuild_var_from_numpy(np_arr, dtype_str=None):
    """Reconstruct a jittor Var from a (numpy array, dtype string) pair.

    Module-level so pickle can reference it by qualified name. Used as the
    second half of ``Var.__reduce__`` (see _install_tensor_methods): the torch
    shim makes ``Var.data`` return a *Var* (torch semantics) instead of jittor's
    native numpy ndarray, which turns jittor's stock ``__reduce__`` -- ``(Var,
    (self.data,))`` -- into infinite recursion. Serializing via numpy + dtype
    keeps Vars picklable for Ray / multiprocessing (e.g. verl ships a DataProto
    of token tensors to a reward actor)."""
    from .tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    if target is not jt:
        dtype = None if dtype_str is None else getattr(target, _jittor_dtype_name(dtype_str))
        return target.tensor(np_arr, dtype=dtype)
    v = jt.array(np_arr)
    if dtype_str is not None and _jittor_dtype_name(v.dtype) != dtype_str:
        # numpy can't represent bfloat16 (.numpy() upcasts to float32); restore
        # the original dtype. Values are preserved (bf16->fp32 is lossless and
        # the original was already bf16-representable).
        try:
            v = cast(Any, v).astype(_jittor_dtype_name(dtype_str))
        except EXPECTED as exc:
            swallowed("torch/nested.py _rebuild_var_from_numpy: v = v.astype(dtype_str)", exc,
                      "the tensor keeps the dtype numpy inferred, not the one that "
                      "was saved")
    return v


def _torch_register_leaf(v):
    """Track torch-facing leaves so Tensor.backward() can publish .grad.

    The native non-consuming accumulator query decides eligibility. Registering
    a flag change must not perform the public is_leaf/grad_fn history query.
    This index locates holders
    on which Python can publish gradients; it does not keep independent
    Tensor holders alive.
    Constructors such as torch.rand(..., requires_grad=True) need to register
    their result immediately; Var.requires_grad_ also calls this helper later.
    """
    try:
        if isinstance(v, jt.Var) and v._has_leaf_accumulator():
            get_tensor_state(jt).leaf_params[id(v)] = v
    except EXPECTED as exc:
        swallowed("torch/nested.py _torch_register_leaf: if isinstance(v, jt.Var) and v.requires_grad:", exc)

def _torch_prune_leaf_registry(keep_ids=None, keep_non_parameters=False):
    """Drop stale torch-facing leaves from the global backward registry."""
    try:
        reg = get_tensor_state(jt).leaf_params
        keep = None if keep_ids is None else set(keep_ids)
        for k, v in reg.legacy_items():
            if (
                keep is not None
                and k not in keep
                and not (
                    keep_non_parameters
                    and not isinstance(v, jt.nn.Parameter)
                )
            ):
                reg.pop(k, None)
                continue
            if not (isinstance(v, jt.Var) and v.requires_grad):
                reg.pop(k, None)
    except EXPECTED as exc:
        swallowed("torch/nested.py _torch_prune_leaf_registry: reg = getattr(jt, '_torch_leaf_params', None)", exc)

def _torch_make_parameter(data=None, requires_grad=True):
    """Rebuild through the active frontend's real Parameter constructor."""
    from .tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    return target.nn.Parameter(data, requires_grad=requires_grad)
