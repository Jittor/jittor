"""Nested tensor, tensor-size, and leaf-parameter compatibility."""
from operator import index
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import numpy as np
from typing import Any, cast
import jittor as jt
from jittor_core import Var as _NativeVar
from ..diagnostics import EXPECTED, swallowed
from .tensor_state import get_tensor_state, compatibility_owner


class _TorchSize(tuple):
    """torch.Size stand-in (a tuple with .numel()). MODULE-LEVEL so it pickles by
    qualified name -- a local class breaks plain pickle of any TensorDict whose
    batch_size is a torch.Size (e.g. verl's DataProto over the Ray boundary)."""
    def __new__(cls, sizes=()):
        # torch.Size stores plain ints read through __index__, so
        # torch.Size((2, np.int64(1))) compares equal to a tensor's shape.
        return super().__new__(cls, map(index, sizes))

    def numel(self):
        n = 1
        for d in self:
            n *= d
        return n

    def __getitem__(self, key):
        res = super().__getitem__(key)
        return _TorchSize(res) if isinstance(key, slice) else res

    def __add__(self, other):
        if isinstance(other, tuple):
            return _TorchSize(super().__add__(other))
        return NotImplemented

    def __radd__(self, other):
        if isinstance(other, tuple):
            return _TorchSize(other + tuple(self))
        return NotImplemented

    def __mul__(self, count):
        res = super().__mul__(count)
        return _TorchSize(res) if res is not NotImplemented else NotImplemented

    def __rmul__(self, count):
        res = super().__rmul__(count)
        return _TorchSize(res) if res is not NotImplemented else NotImplemented


class _NestedTensor:
    """Small jagged nested-tensor stand-in for torch.nested paths used by verl."""

    is_nested = True

    def __init__(self, tensors, ragged_idx=None, *, dtype=None, device=None):
        if len(tensors) == 0:
            raise ValueError("nested tensor requires at least one tensor")
        owner = compatibility_owner(jt)
        # Use the frontend's dtype inference and placement for Python rows.
        # Keep existing Tensor rows and their gradient edges when possible.
        self._tensors = [
            t if isinstance(t, jt.Var) and dtype is None and device is None
            else owner.as_tensor(t, dtype=dtype, device=device)
            for t in tensors
        ]
        sample_dim = int(self._tensors[0].ndim)
        self._ragged_idx = 1 if ragged_idx is None else int(ragged_idx)
        if not (1 <= self._ragged_idx <= sample_dim):
            raise ValueError(
                f"ragged_idx must be in [1, {sample_dim}], got {self._ragged_idx}"
            )
        cat_dim = self._ragged_idx - 1
        self._values = jt.concat(self._tensors, dim=cat_dim)
        lengths = [int(t.shape[cat_dim]) for t in self._tensors]
        offs = [0]
        for length in lengths:
            offs.append(offs[-1] + length)
        self._offsets = owner.tensor(offs, dtype=owner.int64, device=self._values.device)
        self._lengths = None

    @classmethod
    def from_tensors(cls, tensors, ragged_idx=None, *, dtype=None, device=None):
        return cls(list(tensors), ragged_idx=ragged_idx, dtype=dtype, device=device)

    @classmethod
    def from_jagged(cls, values, offsets, ragged_idx=None, lengths=None):
        values = values if isinstance(values, jt.Var) else jt.array(values)
        owner = compatibility_owner(jt)
        if not isinstance(offsets, jt.Var):
            offsets = owner.tensor(offsets, dtype=owner.int64, device=values.device)
        elif type(offsets) is jt.Var:
            from .frontend import tensor_as_subclass
            offsets = tensor_as_subclass(offsets, owner.Tensor)
        lengths = None if lengths is None else (
            lengths if isinstance(lengths, jt.Var) else jt.array(lengths))
        offs = [int(x) for x in np.asarray(
            offsets.detach().cpu().numpy()).reshape(-1)]
        if ragged_idx is None:
            total = offs[-1] if offs else 0
            matches = [i for i, size in enumerate(values.shape) if int(size) == total]
            ragged_idx = (matches[0] + 1) if matches else 1
        else:
            ragged_idx = int(ragged_idx)
        # Preserve the supplied packed buffer and metadata verbatim: a rebuild
        # from per-row slices would erase holes encoded by offsets/lengths.
        result = cls.__new__(cls)
        result._ragged_idx = ragged_idx
        result._values = values
        result._offsets = offsets
        result._lengths = lengths
        result._tensors = list(result._rows(offsets_host=offs))
        return result

    @property
    def shape(self):
        sample = list(self._tensors[0].shape)
        sample[self._ragged_idx - 1] = -1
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
        return "jagged"

    def dim(self):
        return self.ndim

    def size(self, dim=None):
        if dim is None:
            return self.shape
        return self.shape[int(dim) % self.ndim]

    def values(self):
        return self._values

    def offsets(self):
        return self._offsets

    def lengths(self):
        return self._lengths

    def is_contiguous(self, *args, **kwargs):
        return True

    def contiguous(self):
        return self

    def unbind(self, dim=0):
        if dim not in (0, None):
            raise NotImplementedError("nested tensor shim only supports unbind(dim=0)")
        return tuple(self._tensors)

    def _rows(self, *, offsets_host=None):
        """Current packed metadata owns row views, never a construction-time cache.

        Only from_jagged supplies its just-read local offsets to avoid a second
        transfer. Every later row operation rereads the actual public metadata.
        This existing host control path does not relocate the packed payload.
        """
        values, lengths = self._values, self._lengths
        cat_dim = self._ragged_idx - 1
        offs = offsets_host
        if offs is None:
            offs = [int(x) for x in np.asarray(
                self._offsets.detach().cpu().numpy()).reshape(-1)]
        lens = None if lengths is None else [int(x) for x in
            np.asarray(lengths.detach().cpu().numpy()).reshape(-1)]
        if lens is not None and len(lens) != len(offs) - 1:
            raise ValueError("lengths must contain one entry per nested sample")
        tensors = []
        for index, (start, end) in enumerate(zip(offs[:-1], offs[1:])):
            if lens is not None:
                end = start + lens[index]
            if start < 0 or end < start or end > int(values.shape[cat_dim]):
                raise ValueError("nested offsets/lengths exceed the values buffer")
            sl = [slice(None)] * values.ndim
            sl[cat_dim] = slice(start, end)
            tensors.append(values[tuple(sl)])
        if not tensors:
            raise NotImplementedError("empty nested batch is not supported")
        return tuple(tensors)

    def sum(self, dim=None, keepdim=False, *, dtype=None):
        """Reduce the packed buffer, or each row along its ragged axis.

        Complete reduction includes holes, as native Torch does. Row reduction
        rejects holes and delegates values, dtype, and device computation to
        the dense Tensor reduction; metadata only determines row boundaries.
        """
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
            sample_shape[cat_dim] = max_len
        target_len = sample_shape[cat_dim]
        owner = compatibility_owner(jt)
        padded_rows = []
        for row in rows:
            cur_len = int(row.shape[cat_dim])
            if cur_len < target_len:
                pad_shape = [int(s) for s in row.shape]
                pad_shape[cat_dim] = target_len - cur_len
                pad_chunk = owner.full(pad_shape, padding, dtype=self.dtype, device=row.device)
                row = owner.cat([row, pad_chunk], dim=cat_dim)
            padded_rows.append(row)
        return owner.stack(padded_rows, dim=0)

    def __len__(self):
        return len(self._tensors)

    def __iter__(self):
        return iter(self._tensors)

    def __getitem__(self, item):
        tail = ()
        if isinstance(item, tuple):
            if not item:
                return self
            item, tail = item[0], item[1:]

        def _tensor_item(t):
            return t[tail] if tail else t

        if isinstance(item, jt.Var):
            arr = np.asarray(cast(Any, item).detach().cpu().numpy())
            if arr.ndim == 0:
                return _tensor_item(self._tensors[int(arr)])
            if arr.dtype == np.bool_:
                indices = np.flatnonzero(arr).tolist()
            else:
                indices = [int(x) for x in arr.reshape(-1)]
            return _NestedTensor.from_tensors([_tensor_item(self._tensors[i]) for i in indices], self._ragged_idx)
        if isinstance(item, np.ndarray):
            if item.ndim == 0:
                return _tensor_item(self._tensors[int(item)])
            indices = np.flatnonzero(item).tolist() if item.dtype == np.bool_ else [int(x) for x in item.reshape(-1)]
            return _NestedTensor.from_tensors([_tensor_item(self._tensors[i]) for i in indices], self._ragged_idx)
        if isinstance(item, slice):
            return _NestedTensor.from_tensors([_tensor_item(t) for t in self._tensors[item]], self._ragged_idx)
        if isinstance(item, (list, tuple)):
            if item and all(isinstance(x, (bool, np.bool_)) for x in item):
                indices = [i for i, flag in enumerate(item) if flag]
            else:
                indices = [int(x) for x in item]
            return _NestedTensor.from_tensors([_tensor_item(self._tensors[i]) for i in indices], self._ragged_idx)
        if isinstance(item, (int, np.integer)):
            return _tensor_item(self._tensors[int(item)])
        raise TypeError(f"nested tensor shim does not support indexing with {type(item)}")

    def clone(self):
        return _NestedTensor.from_tensors([t.clone() for t in self._tensors], self._ragged_idx)

    def detach(self):
        return _NestedTensor.from_tensors([t.detach() for t in self._tensors], self._ragged_idx)

    def cpu(self):
        return _NestedTensor.from_tensors([cast(Any, t).cpu() for t in self._tensors], self._ragged_idx)

    def bool(self):
        from .tensor_state import compatibility_owner
        return self.to(dtype=compatibility_owner(jt).bool)

    def to(self, *args, **kwargs):
        values = self._values.to(*args, **kwargs)
        if values is self._values:
            return self
        # A values dtype conversion must not cast offsets or erase packed holes.
        offsets = self._offsets.to(device=values.device)
        lengths = (None if self._lengths is None else
                   self._lengths.to(device=values.device))
        return type(self).from_jagged(
            values, offsets, ragged_idx=self._ragged_idx, lengths=lengths)

    def unsqueeze(self, dim):
        sample_dim = self._tensors[0].ndim
        d = int(dim)
        if d < 0:
            d += sample_dim + 1
        if d == 0:
            d = 1
        return _NestedTensor.from_tensors([cast(Any, t).unsqueeze(d - 1 if d > 0 else d) for t in self._tensors], self._ragged_idx)

    def equal(self, other):
        if not isinstance(other, _NestedTensor) or len(self) != len(other):
            return False
        return all(bool(cast(Any, (a == b)).all().item()) if tuple(a.shape) == tuple(b.shape) else False
                   for a, b in zip(self._tensors, other._tensors))

    def numel(self):
        return sum(int(t.numel()) for t in self._tensors)

    def _nested_tensor_size(self):
        """Return an int64 tensor of per-element shapes matching PyTorch's nested tensor API."""
        rows = [[int(d) for d in t.shape] for t in self._tensors]
        arr = np.asarray(rows, dtype=np.int64)
        out = jt.array(arr).int64()
        if getattr(self._values, "is_cuda", False) and hasattr(out, "cuda"):
            return out.cuda()
        return out

    def numpy(self):
        return self.to_padded_tensor(0).numpy()

    def tolist(self):
        return [cast(Any, t).tolist() for t in self._tensors]

    def __reduce__(self):
        return (_rebuild_nested_tensor, ([(t.numpy(), _jittor_dtype_name(t.dtype)) for t in self._tensors], self._ragged_idx))

    def __repr__(self):
        return f"NestedTensor(values={self._values}, offsets={self._offsets})"


def _rebuild_nested_tensor(encoded_tensors, ragged_idx):
    tensors = [_rebuild_var_from_numpy(arr, dtype_str) for arr, dtype_str in encoded_tensors]
    return _NestedTensor.from_tensors(tensors, ragged_idx=ragged_idx)


_TensorMetaBase = jt.core._tensor_meta_base() if hasattr(jt.core, "_tensor_meta_base") else type


class _TensorIdentityMeta(_TensorMetaBase):
    # A ragged shape cannot be stored in a dense VarHolder. Recognize the
    # packed representation only at the public Tensor root, never through
    # an inherited check on Parameter or a user-defined Tensor subclass.
    def __instancecheck__(cls, instance):
        if cls.__base__ is _NativeVar and issubclass(type(instance), _NestedTensor):
            return True
        return type.__instancecheck__(cls, instance)

    def __subclasscheck__(cls, subclass):
        return (type.__subclasscheck__(cls, subclass) or
                (cls.__base__ is _NativeVar and issubclass(subclass, _NestedTensor)))


def nested_tensor_type():
    """Return the jagged type without allocating or changing Tensor identity."""
    return _NestedTensor


def nested_tensor_rebuild(template, values, offsets, *, lengths=None,
                          preserve_ragged_identity=False):
    """Rebuild packed jagged data through the compatibility nested owner.

    Values are used as supplied; callers that need detached data must detach
    them explicitly. ``preserve_ragged_identity`` is accepted for frontend
    compatibility only: this implementation has no symbolic ragged-size
    registry, so there is no identity to rebind.
    """
    if not isinstance(template, _NestedTensor):
        raise TypeError("a compatible nested template is required")
    if type(preserve_ragged_identity) is not bool:
        raise TypeError("preserve_ragged_identity must be bool")
    return _NestedTensor.from_jagged(
        values, offsets, ragged_idx=template._ragged_idx, lengths=lengths)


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
        return target.tensor(np_arr, dtype=dtype_str)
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
