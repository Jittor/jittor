"""Family-owned Torch compatibility installer.

This module contains source moved from the former monolithic installer without
changing the compatibility semantics.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from collections.abc import Mapping, MutableMapping, MutableSequence, Sequence
import concurrent.futures as _futures_data
import copy as _copy_data
import numbers as _numbers_data
import random as _random_data
import re as _re_data
import threading as _threading_data
import typing as _typing_data
import warnings
from contextlib import contextmanager
from contextvars import ContextVar

_NP_STR_OBJ_ARRAY_PATTERN = _re_data.compile(r"[SaUO]")
_COLLATE_FN_T = _typing_data.Callable[[_typing_data.List[_typing_data.Any]], _typing_data.Any]

import jittor as jt

from ..context import registry_for, get_install_context
from ..fidelity import Fidelity, register_fidelity
from ... import stub_policy as _stub_policy_data
from ...diagnostics import EXPECTED, swallowed


def _install_torchdata_stateful_dataloader(g, registry=None):
    """Provide torchdata.stateful_dataloader for verl trainer imports.

    Newer torchdata packages may omit the stateful_dataloader namespace while
    verl still imports it.  A single-process fallback can use the installed
    torch.utils.data.DataLoader and expose no-op state_dict hooks.
    """
    _modules = registry_for(g, registry).module_map
    import types as _types

    torchdata = _modules.get("torchdata")
    if torchdata is None:
        torchdata = _types.ModuleType("torchdata")
        torchdata.__version__ = "0.0.jittor"
        _modules["torchdata"] = torchdata

    stateful = _types.ModuleType("torchdata.stateful_dataloader")
    sampler_mod = _types.ModuleType("torchdata.stateful_dataloader.sampler")
    data_mod = getattr(getattr(g, "utils", None), "data", None)
    base_loader = getattr(data_mod, "DataLoader", object)
    if base_loader is _DataLoader:
        stateful.StatefulDataLoader = StatefulDataLoader
    else:
        stateful.StatefulDataLoader = _stateful_loader_type(
            base_loader, get_install_context(g))
    if data_mod is not None:
        for name in ("RandomSampler", "SequentialSampler", "BatchSampler", "Sampler"):
            if hasattr(data_mod, name):
                setattr(sampler_mod, name, getattr(data_mod, name))
    _modules["torchdata.stateful_dataloader"] = stateful
    _modules["torchdata.stateful_dataloader.sampler"] = sampler_mod
    setattr(torchdata, "stateful_dataloader", stateful)


_T_co_data = _typing_data.TypeVar("_T_co", covariant=True)


class _TorchDataset(_typing_data.Generic[_T_co_data]):
    def __getitem__(self, i):
        raise NotImplementedError
    def __add__(self, other):
        return _ConcatDataset([self, other])


class _IterableDataset(_TorchDataset[_T_co_data], _typing_data.Iterable[_T_co_data]):
    def __iter__(self):
        raise NotImplementedError


class IterDataPipe(_IterableDataset):
    """Base iterable DataPipe (``torch.utils.data.IterDataPipe``)."""


class MapDataPipe(_TorchDataset):
    """Base map-style DataPipe (``torch.utils.data.MapDataPipe``)."""


class ShufflerIterDataPipe(IterDataPipe):
    """Buffered reservoir shuffler (``torch.utils.data.datapipes.iter.combinatorics.ShufflerIterDataPipe``)."""

    def __init__(self, datapipe, *, buffer_size=10000, unbatch_level=0):
        super().__init__()
        if buffer_size <= 0:
            raise ValueError("'buffer_size' is required to be a positive integer.")
        self.datapipe = datapipe
        self.buffer_size = int(buffer_size)
        self.unbatch_level = int(unbatch_level)
        self._enabled = True
        self._seed = None
        self._rng = _random_data.Random()

    def set_shuffle(self, shuffle=True):
        self._enabled = bool(shuffle)
        return self

    def set_seed(self, seed):
        self._seed = seed
        return self

    def __iter__(self):
        if not self._enabled:
            yield from self.datapipe
            return
        rng = _random_data.Random(self._seed) if self._seed is not None else self._rng
        buf = []
        for item in self.datapipe:
            if len(buf) == self.buffer_size:
                idx = rng.randrange(len(buf))
                yield buf[idx]
                buf[idx] = item
            else:
                buf.append(item)
        rng.shuffle(buf)
        while buf:
            yield buf.pop()

    def __len__(self):
        return len(self.datapipe)


class _TensorDataset(_TorchDataset):
    def __init__(self, *tensors):
        self.tensors = tensors
    def __getitem__(self, i):
        return tuple(t[i] for t in self.tensors)
    def __len__(self):
        return len(self.tensors[0]) if self.tensors else 0


def _tensor_dataset_batch(loader, batch_indices):
    """Gather a TensorDataset batch in one indexing op when that is exact.

    Equivalent to stacking individual rows for repeated and negative indices,
    including scatter-add gradients, without the per-row view/unsqueeze/setitem
    graph that default collation builds.
    """
    dataset = loader.dataset
    if not (type(dataset) is _TensorDataset
            and loader.collate_fn is _default_collate
            and isinstance(batch_indices, (list, tuple)) and batch_indices
            and all(isinstance(index, _numbers_data.Integral)
                    and not isinstance(index, bool) for index in batch_indices)):
        return None
    from ..tensor_state import compatibility_owner
    g = compatibility_owner(jt)
    tensor_types = (g.Tensor, g.nn.Parameter)
    size = len(dataset)
    if not all(type(tensor) in tensor_types and len(tensor) == size
               and tensor.device.type != "meta"
               and jt.core.dispatch_context([tensor])[0] in ("cpu", "cuda")
               for tensor in dataset.tensors):
        return None
    if not all(-size <= index < size for index in batch_indices):
        return None
    from ..frontend import tensor_frontend
    indices_by_device = {}
    result = []
    for tensor in dataset.tensors:
        device = tensor.device
        key = (device.type, device.index)
        if key not in indices_by_device:
            indices_by_device[key] = g.tensor(
                batch_indices, dtype=g.int64, device=device)
        index = indices_by_device[key]
        if tensor._storage_is_contiguous():
            with tensor_frontend(g.Var, like=tensor):
                result.append(tensor.getitem(index))
        else:
            result.append(tensor[index])
    return result


class _ConcatDataset(_TorchDataset[_T_co_data]):
    def __init__(self, datasets):
        self.datasets = list(datasets)
        if not self.datasets:
            raise AssertionError("datasets should not be an empty iterable")
        if any(isinstance(dataset, _IterableDataset) for dataset in self.datasets):
            raise AssertionError("ConcatDataset does not support IterableDataset")
        self.cumulative_sizes = []
        total = 0
        for dataset in self.datasets:
            total += len(dataset)
            self.cumulative_sizes.append(total)

    @property
    def cummulative_sizes(self):
        warnings.warn("`cummulative_sizes` attribute is renamed to `cumulative_sizes`",
                      FutureWarning, stacklevel=2)
        return self.cumulative_sizes

    def __len__(self):
        return self.cumulative_sizes[-1]
    def __getitem__(self, idx):
        import bisect as _bisect
        if idx < 0:
            if -idx > len(self):
                raise ValueError("absolute value of index should not exceed dataset length")
            idx = len(self) + idx
        dataset_idx = _bisect.bisect_right(self.cumulative_sizes, idx)
        prev = self.cumulative_sizes[dataset_idx - 1] if dataset_idx else 0
        return self.datasets[dataset_idx][idx - prev]


class _Subset(_TorchDataset[_T_co_data]):
    def __init__(self, dataset, indices):
        if (type(self).__getitem__ is not _Subset.__getitem__
                and type(self).__getitems__ is _Subset.__getitems__):
            raise NotImplementedError(
                f"{type(self).__name__} overrides __getitem__ but not __getitems__. "
                "When subclassing Subset and overriding __getitem__, you must also override "
                "__getitems__ to ensure DataLoader works correctly with your custom logic. "
                "A simple implementation:\n\ndef __getitems__(self, indices):\n"
                "    return [self.__getitem__(idx) for idx in indices]"
            )
        self.dataset = dataset
        self.indices = list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return self.dataset[[self.indices[i] for i in idx]]
        return self.dataset[self.indices[idx]]
    def __getitems__(self, indices):
        if callable(getattr(self.dataset, "__getitems__", None)):
            return self.dataset.__getitems__([self.indices[idx] for idx in indices])
        return [self.dataset[self.indices[idx]] for idx in indices]


def _random_split(dataset, lengths, generator=None):
    """Randomly split a dataset into non-overlapping new datasets of given lengths.

    Follows ``torch.utils.data.random_split`` for integer lengths, fractional
    lengths summing to 1 (floor + round-robin remainder with zero-split
    warnings), and generator reproducibility, with an explicit safety guard
    rejecting negative integer lengths instead of slicing from the end.
    """
    import itertools as _itertools
    import math as _math
    import operator as _operator
    import warnings as _warnings
    import numpy as _np

    lengths = list(lengths)
    for idx, val in enumerate(lengths):
        if not isinstance(val, (_numbers_data.Real, _np.number)):
            raise TypeError(
                f"length at index {idx} must be an int or float, got {type(val).__name__}"
            )

    total_dataset = len(dataset)
    total_raw = sum(lengths)
    if lengths and _math.isclose(total_raw, 1) and total_raw <= 1:
        subset_lengths = []
        for i, frac in enumerate(lengths):
            if frac < 0 or frac > 1:
                raise ValueError(f"Fraction at index {i} is not between 0 and 1")
            n_items_in_split = _math.floor(total_dataset * frac)
            subset_lengths.append(n_items_in_split)
        remainder = total_dataset - sum(subset_lengths)
        for i in range(remainder):
            idx_to_add_at = i % len(subset_lengths)
            subset_lengths[idx_to_add_at] += 1
        lengths = subset_lengths
        for i, length in enumerate(lengths):
            if length == 0:
                _warnings.warn(
                    f"Length of split at index {i} is 0. "
                    f"This might result in an empty dataset.",
                    stacklevel=2,
                )
    else:
        if total_raw != total_dataset:
            raise ValueError(
                "Sum of input lengths does not equal the length of the input dataset!"
            )
        int_lengths = []
        for i, length in enumerate(lengths):
            if not isinstance(length, (_numbers_data.Integral, _np.integer)):
                raise TypeError(
                    f"slice indices must be integers, got {type(length).__name__} at index {i}"
                )
            ival = _operator.index(length)
            if ival < 0:
                raise ValueError(f"Length at index {i} must be non-negative, got {ival}")
            int_lengths.append(ival)
        lengths = int_lengths

    total = sum(lengths)
    if total != total_dataset:
        raise ValueError(
            "Sum of input lengths does not equal the length of the input dataset!"
        )

    ns = _torch_ns()
    if generator is not None:
        indices = [int(i) for i in ns.randperm(total, generator=generator).tolist()]
    else:
        indices = [int(i) for i in ns.randperm(total).tolist()]
    return [
        _Subset(dataset, indices[offset - length : offset])
        for offset, length in zip(_itertools.accumulate(lengths), lengths)
    ]


class _StackDataset(_TorchDataset):
    """Stack multiple datasets of equal length into tuple or dict samples."""

    def __init__(self, *args, **kwargs):
        if args and kwargs:
            raise ValueError("StackDataset accepts either positional or keyword datasets, not both")
        if args:
            self.datasets = tuple(args)
            lengths = [len(d) for d in self.datasets]
        elif kwargs:
            self.datasets = dict(kwargs)
            lengths = [len(d) for d in self.datasets.values()]
        else:
            raise ValueError("StackDataset requires at least one dataset")
        if len(set(lengths)) != 1:
            raise ValueError("Size mismatch between datasets in StackDataset")
        self._length = lengths[0]

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        if isinstance(self.datasets, dict):
            return {k: d[idx] for k, d in self.datasets.items()}
        return tuple(d[idx] for d in self.datasets)

    def __getitems__(self, indices):
        named = isinstance(self.datasets, dict)
        parents = self.datasets.values() if named else self.datasets
        columns = []
        for dataset in parents:
            fetch = getattr(dataset, "__getitems__", None)
            items = fetch(indices) if callable(fetch) else [dataset[i] for i in indices]
            if len(items) != len(indices):
                raise ValueError(
                    f"Nested dataset's output size mismatch. Expected {len(indices)}, got {len(items)}"
                )
            columns.append(items)
        rows = zip(*columns)
        return [dict(zip(self.datasets, row)) for row in rows] if named else list(rows)


_SamplerT = _typing_data.TypeVar("_SamplerT", covariant=True)


class _Sampler(_typing_data.Generic[_SamplerT]):
    def __init__(self, data_source=None):
        self.data_source = data_source
    def __iter__(self):
        raise NotImplementedError


class _SequentialSampler(_Sampler):
    def __iter__(self):
        return iter(range(len(self.data_source)))
    def __len__(self):
        return len(self.data_source)


class _InfiniteConstantSampler(_Sampler):
    """Yields ``None`` indefinitely, matching ``torch.utils.data.dataloader._InfiniteConstantSampler``."""

    def __init__(self):
        super().__init__(None)

    def __iter__(self):
        while True:
            yield None


class _RandomSampler(_Sampler):
    def __init__(self, data_source, replacement=False, num_samples=None, generator=None):
        self.data_source = data_source
        self.replacement = replacement
        self._num_samples = num_samples
        self.generator = generator
    @property
    def num_samples(self):
        return len(self.data_source) if self._num_samples is None else self._num_samples
    def __iter__(self):
        """Every index comes from `self.generator` when one was given.

        A sampler handed a generator promises three things: the indices came
        from that generator, it advanced by exactly those draws, and restoring
        its state replays them. Drawing from python's global `random` instead
        -- which is what this did, while storing `self.generator` and never
        reading it -- keeps none of them, and says nothing on the first run: the
        order only comes out different after a resume, which is the run nobody
        is watching.

        `torch.randint` / `torch.randperm` already draw from a generator's own
        stream, so this routes through them rather than growing a second
        sampling owner with its own state rules.
        """
        import random as _random
        n = len(self.data_source)
        if n == 0:
            return
        if self.generator is None:
            if self.replacement:
                for _ in range(self.num_samples):
                    yield _random.randrange(n)
                return
            for _ in range(self.num_samples // n):
                indices = list(range(n))
                _random.shuffle(indices)
                yield from indices
            rem = self.num_samples % n
            if rem:
                indices = list(range(n))
                _random.shuffle(indices)
                yield from indices[:rem]
            return
        ns = _torch_ns()
        if self.replacement:
            for _ in range(self.num_samples // 32):
                yield from (
                    int(i)
                    for i in ns.randint(0, n, (32,), dtype=ns.int64, generator=self.generator).tolist()
                )
            rem = self.num_samples % 32
            if rem:
                yield from (
                    int(i)
                    for i in ns.randint(0, n, (rem,), dtype=ns.int64, generator=self.generator).tolist()
                )
            return
        for _ in range(self.num_samples // n):
            yield from (int(i) for i in ns.randperm(n, generator=self.generator).tolist())
        rem = self.num_samples % n
        yield from (int(i) for i in ns.randperm(n, generator=self.generator).tolist()[:rem])
    def __len__(self):
        return self.num_samples


def _torch_ns():
    """The installed torch namespace, for the generator-aware factories.

    Imported at call time rather than read out of the module registry:
    publishing names into that registry is the publication layer's business,
    not an installer's (``compat/tests/structure/test_torch_compat_structure.py``
    fails any installer that touches it, as a substring), and a plain call-time
    ``import`` gets the same object the caller sees -- this frontend when it is
    active, the real PyTorch when it is not.
    """
    import torch
    return torch


class _SubsetRandomSampler(_Sampler):
    def __init__(self, indices, generator=None):
        self.indices = list(indices)
        self.generator = generator
    def __iter__(self):
        # Same contract as RandomSampler: a generator that was handed in is the
        # one the permutation comes from.
        import random as _random
        indices = list(self.indices)
        if self.generator is None:
            _random.shuffle(indices)
            return iter(indices)
        order = _torch_ns().randperm(len(indices), generator=self.generator).tolist()
        return iter(indices[int(i)] for i in order)
    def __len__(self):
        return len(self.indices)


class _WeightedRandomSampler(_Sampler):
    def __init__(self, weights, num_samples, replacement=True, generator=None):
        if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples <= 0:
            raise ValueError(
                f"num_samples should be a positive integer value, but got num_samples={num_samples}"
            )
        if not isinstance(replacement, bool):
            raise ValueError(
                f"replacement should be a boolean value, but got replacement={replacement}"
            )
        if isinstance(weights, str):
            raise TypeError("new(): invalid data type 'str'")
        if weights is None:
            raise TypeError("must be real number, not NoneType")
        torch = _torch_ns()
        self.weights = torch.as_tensor(weights, dtype=torch.float64)
        if self.weights.ndim != 1:
            raise ValueError(
                f"weights should be a 1d sequence but given weights have shape {tuple(self.weights.shape)}"
            )
        self.num_samples = num_samples
        self.replacement = replacement
        self.generator = generator

    def __iter__(self):
        # Native multinomial does not validate probability values. Check the
        # current Tensor here so edits made after construction are respected.
        import numpy as np
        if not self.replacement and self.num_samples > len(self.weights):
            raise RuntimeError("cannot sample n_sample > prob_dist.size(-1) samples without replacement")
        weights = self.weights.detach().cpu().numpy()
        single_or_unique = self.num_samples == 1 or not self.replacement
        if not weights.size and single_or_unique:
            raise RuntimeError(
                "min(): Expected reduction dim to be specified for input.numel() == 0. "
                "Specify the reduction dim with the 'dim' argument."
            )
        if not np.isfinite(weights).all() or (weights < 0).any():
            if single_or_unique:
                raise RuntimeError("probability tensor contains either `inf`, `nan` or element < 0")
            reason = "< 0" if (weights < 0).any() else "= infinity or NaN"
            raise RuntimeError(f"invalid multinomial distribution (encountering probability entry {reason})")
        if not weights.any():
            raise RuntimeError("invalid multinomial distribution (sum of probabilities <= 0)")
        indices = _torch_ns().multinomial(
            self.weights, self.num_samples, replacement=self.replacement, generator=self.generator)
        yield from indices.tolist()

    def __len__(self):
        return self.num_samples


def _validate_batch_options(batch_size, drop_last):
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(
            f"batch_size should be a positive integer value, but got batch_size={batch_size}"
        )
    if not isinstance(drop_last, bool):
        raise ValueError(
            f"drop_last should be a boolean value, but got drop_last={drop_last}"
        )


class _BatchSampler(_Sampler):
    def __init__(self, sampler, batch_size, drop_last):
        _validate_batch_options(batch_size, drop_last)
        self.sampler = sampler
        self.batch_size = batch_size
        self.drop_last = drop_last
    def __iter__(self):
        batch = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch
    def __len__(self):
        n = len(self.sampler)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size


class _UnbatchedSampler(_Sampler):
    """Yield one index at a time for ``DataLoader(batch_size=None)``."""
    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        return iter(([index] for index in self.sampler))

    def __len__(self):
        return len(self.sampler)


class _IterableBatchSampler(_Sampler):
    """Batch values from an IterableDataset for the shared loader iterator."""
    def __init__(self, dataset, batch_size=1, drop_last=False):
        if batch_size is not None:
            _validate_batch_options(batch_size, drop_last)
        self.dataset = dataset
        self.batch_size = 1 if batch_size is None else batch_size
        self.drop_last = drop_last

    def __iter__(self):
        batch = []
        for value in self.dataset:
            batch.append(value)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self):
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size


class _DistributedSampler(_Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True,
                 seed=0, drop_last=False):
        import math as _math
        from jittor import distributed as _dist
        self.dataset = dataset
        if num_replicas is None:
            num_replicas = _dist.get_world_size() if _dist.is_initialized() else 1
        if rank is None:
            rank = _dist.get_rank() if _dist.is_initialized() else 0
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        if self.num_replicas <= 0:
            raise ValueError(f"Invalid num_replicas {self.num_replicas}")
        if self.rank < 0 or self.rank >= self.num_replicas:
            raise ValueError(
                f"Invalid rank {self.rank}, rank should be in the interval "
                f"[0, {self.num_replicas - 1}]"
            )
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        if self.drop_last and len(self.dataset) % self.num_replicas != 0:
            self.num_samples = _math.ceil((len(self.dataset) - self.num_replicas) / self.num_replicas)
        else:
            self.num_samples = _math.ceil(len(self.dataset) / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas
    def __iter__(self):
        import random as _random
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            rng = _random.Random(self.seed + self.epoch)
            rng.shuffle(indices)
        if not self.drop_last:
            padding = self.total_size - len(indices)
            if padding > 0:
                indices += (indices * ((padding + len(indices) - 1) // len(indices)))[:padding]
        else:
            indices = indices[:self.total_size]
        return iter(indices[self.rank:self.total_size:self.num_replicas])
    def __len__(self):
        return self.num_samples
    def set_epoch(self, epoch):
        self.epoch = int(epoch)


_COLLATE_DTYPES = frozenset({
    "float16", "float32", "float64", "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64", "complex64", "complex128",
})


def _cpu_collate_allowed(g):
    from ..types import active_device_context
    return (active_device_context() is None and str(g.get_default_device()) == "cpu"
            and not jt.flags.keep_graph and not jt.core.graph_capture_active()
            and not jt.core._state_capture_active())


def _collate_cpu_tensors(batch, g):
    import numpy as np
    first = batch[0]
    cls = type(first)
    if ((cls is not g.Tensor and cls is not jt.Var) or first.placement_backend != 0
            or not first.is_finished or not hasattr(np.ndarray, "__dlpack__")):
        return None
    dtype = first.dtype
    name = _jittor_dtype_name(dtype)
    if name != "bool" and name not in _COLLATE_DTYPES:
        return None
    # Parallel concat wins for large samples in smaller batches.
    large = first.numel() * np.dtype(name).itemsize > 256 * 1024
    if (large and len(batch) < 128) or not _cpu_collate_allowed(g):
        return None
    shape = first.shape
    for value in batch:
        if (type(value) is not cls or value.placement_backend != 0 or not value.is_finished
                or value.requires_grad or not value._storage_is_contiguous()
                or value.shape != shape):
            return None
        # Torch dtypes are singletons. Native Var dtypes compare by value.
        if value.dtype is not dtype and value.dtype != dtype:
            return None
    # As in DataLoader IPC, the native data descriptor pins CPU storage
    # without the copy made by Tensor.numpy(). Only stack reads these views.
    native = get_install_context(jt).state["tensor_native_api"]
    view = native["_native_data_descriptor"].__get__
    # For large batches use the runtime's CPU allocator so subsequent
    # device copies still benefit from its pinned host memory policy.
    out = None
    if large:
        out = view(g.empty((len(batch), *shape), device="cpu", dtype=name))
    values = np.stack([view(value) for value in batch], out=out)
    if name == "bool":
        # Own the completed rows before their NumPy backing arrays can be
        # recycled. NumPy does not consistently export bool via DLPack.
        return g.from_numpy(values)
    return g.Tensor(jt.from_dlpack(values, copy=False).stop_grad())


def _collate_tensor_fn(batch, *, collate_fn_map=None):
    from ..tensor_state import compatibility_owner
    g = compatibility_owner(jt)
    if len(batch) >= 2:
        result = _collate_cpu_tensors(batch, g)
        if result is not None:
            return result
    from ..frontend import tensor_frontend
    with tensor_frontend(g.Var, default_placement=False):
        dtype = batch[0].dtype
        for index, value in enumerate(batch[1:], 1):
            if not isinstance(value, jt.Var):
                raise TypeError(
                    f"expected Tensor as element {index} in argument 0, but got {type(value).__name__}"
                )
            if value.dtype != dtype:
                dtype = g.promote_types(dtype, value.dtype)
        result = jt.stack([v if v.dtype == dtype else v.to(dtype=dtype) for v in batch], dim=0)
        if not any(value.requires_grad for value in batch):
            result.requires_grad_(False)
        return result


_DEFAULT_COLLATE_FN_MAP = {jt.Var: _collate_tensor_fn}


_SIGNAL_WORKER_PIDS_LOCK = _threading_data.Lock()
_SIGNAL_WORKER_PIDS = {}
_SIGCHLD_HANDLER_SET = False


def _signal_set_worker_pids(key, child_pids):
    with _SIGNAL_WORKER_PIDS_LOCK:
        _SIGNAL_WORKER_PIDS[key] = tuple(int(pid) for pid in child_pids)


def _signal_remove_worker_pids(loader_id):
    with _SIGNAL_WORKER_PIDS_LOCK:
        _SIGNAL_WORKER_PIDS.pop(loader_id, None)


def _signal_set_SIGCHLD_handler():
    global _SIGCHLD_HANDLER_SET
    _SIGCHLD_HANDLER_SET = True


def _rebuild_mapping(source, values):
    try:
        if isinstance(source, MutableMapping):
            result = _copy_data.copy(source)
            result.update(values)
            return result
        return type(source)(values)
    except TypeError:
        # Some read-only containers have no constructor accepting a dict.
        return values


def _rebuild_sequence(source, values):
    if isinstance(source, tuple):
        return type(source)(*values) if hasattr(source, "_fields") else values
    try:
        if isinstance(source, MutableSequence):
            result = _copy_data.copy(source)
            for i, value in enumerate(values):
                result[i] = value
            return result
        return type(source)(values)
    except TypeError:
        # For example, range cannot be reconstructed from a list.
        return values


def _default_convert(value):
    import numpy as np
    if isinstance(value, (jt.Var, str)):
        return value
    if isinstance(value, np.ndarray) and value.dtype.kind in "SUO":
        return value
    if isinstance(value, np.bytes_):
        raise TypeError("new(): invalid data type 'numpy.bytes_'")
    if isinstance(value, (np.ndarray, np.generic)):
        return _torch_ns().as_tensor(value)
    if isinstance(value, Mapping):
        return _rebuild_mapping(value, {key: _default_convert(value[key]) for key in value})
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return _rebuild_sequence(value, [_default_convert(item) for item in value])
    return value


def _collate_error(found):
    return TypeError(
        "default_collate: batch must contain tensors, numpy arrays, numbers, "
        f"dicts or lists; found {found}"
    )


def _default_collate(batch):
    from ..tensor_state import compatibility_owner
    g = compatibility_owner(jt)
    import numpy as _np
    elem = batch[0]
    collate_mod = getattr(
        getattr(getattr(getattr(g, "utils", None), "data", None), "_utils", None),
        "collate",
        None,
    )
    collate_map = getattr(collate_mod, "default_collate_fn_map", None)
    if collate_map:
        elem_type = type(elem)
        if elem_type in collate_map:
            return collate_map[elem_type](batch, collate_fn_map=collate_map)
        for cls in collate_map:
            if isinstance(elem, cls):
                return collate_map[cls](batch, collate_fn_map=collate_map)
    if isinstance(elem, jt.Var):
        return _collate_tensor_fn(batch)
    if isinstance(elem, (str, bytes)):
        return batch
    if isinstance(elem, (_np.ndarray, _np.generic)):
        if elem.dtype.kind in "SUO":
            raise _collate_error(elem.dtype)
        if any(not isinstance(v, (_np.ndarray, _np.generic))
               or v.dtype != elem.dtype or v.shape != elem.shape for v in batch):
            return _collate_tensor_fn([g.as_tensor(v) for v in batch])
        values = _np.stack(batch)
        if (_cpu_collate_allowed(g) and type(values) is _np.ndarray
                and values.dtype.name in _COLLATE_DTYPES and values.dtype.isnative
                and values.flags.c_contiguous and values.flags.writeable
                and values.flags.owndata and hasattr(values, "__dlpack__")
                and all(v.flags.carray and v.dtype.isnative if type(v) is _np.ndarray
                        else isinstance(v, _np.generic) for v in batch)):
            # Only transfer the fresh stack allocation, never a sample's storage.
            return g.Tensor(jt.from_dlpack(values, copy=False).stop_grad())
        return g.as_tensor(values, dtype=_jittor_dtype_name(values.dtype)).requires_grad_(False)
    if isinstance(elem, int):
        return g.as_tensor(batch).requires_grad_(False)
    if isinstance(elem, float):
        return g.as_tensor(batch, dtype=g.float64).requires_grad_(False)
    if isinstance(elem, Mapping):
        return _rebuild_mapping(elem, {k: _default_collate([d[k] for d in batch]) for k in elem})
    if isinstance(elem, Sequence):
        if not all(len(item) == len(elem) for item in batch):
            raise RuntimeError("each element in list of batch should be of equal size")
        return _rebuild_sequence(elem, [_default_collate(items) for items in zip(*batch)])
    raise _collate_error(type(elem))


class _BaseDataLoaderIter:
    def __len__(self):
        return len(self._loader._index_sampler)

    def __iter__(self):
        return self


class _SingleProcessDataLoaderIter(_BaseDataLoaderIter):
    def __init__(self, loader):
        self._loader = loader
        # Iterable datasets yield values, not the placeholder indices exposed
        # by the public sampler. Never iterate the infinite sampler here.
        batches = loader._iterable_batches if loader._iterable_dataset else loader.batch_sampler
        self._batch_iter = iter(batches)

    def __next__(self):
        return _fetch_batch(self._loader, next(self._batch_iter))


class _WorkerInfo:
    def __init__(self, id, num_workers, seed, dataset):
        self.id = id
        self.num_workers = num_workers
        self.seed = seed
        self.dataset = dataset


_worker_state = _threading_data.local()


def _get_worker_info():
    return getattr(_worker_state, "info", None)


def _contains_jittor_var(value):
    """Whether a fetched batch holds jittor Vars anywhere.

    A pipeline that builds Vars cannot run on the background workers: jittor's
    graph is not thread safe, and the known-failing
    ``tests/core/test_executor_python_threads.py`` documents the segfault that
    concurrent graph building produces. Vars are what the check has to see --
    the dataset's ``ToTensor`` or the default collate create them, not the
    loader.
    """
    if isinstance(value, jt.Var):
        return True
    if isinstance(value, dict):
        return any(_contains_jittor_var(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_jittor_var(item) for item in value)
    return False


def _fetch_batch(loader, batch_indices):
    """Fetch one batch, using a formatted dataset's column batch when present."""
    worker_info = _get_worker_info()
    dataset = worker_info.dataset if worker_info is not None else loader.dataset
    auto_collation = getattr(loader, "_auto_collation", loader.batch_size is not None)
    if not loader._iterable_dataset and auto_collation:
        fetch = getattr(dataset, "__getitems__", None)
        if fetch:
            # Map-style datasets may fetch a list of samples in one call.
            # Preserve their indexing, exceptions and custom collation rather
            # than rebuilding an expensive formatter once per sample.
            return loader.collate_fn(fetch(batch_indices))
    if dataset is loader.dataset:
        batch = _tensor_dataset_batch(loader, batch_indices)
        if batch is not None:
            return batch
    if (not loader._iterable_dataset
            and auto_collation
            and loader.collate_fn is _default_collate
            and getattr(dataset, "_format_type", None) == "torch"
            and isinstance(batch_indices, (list, tuple)) and batch_indices):
        # A formatted ``datasets`` Dataset indexes a list of rows as one
        # column batch; asking it per row rebuilds the formatter for every
        # sample.  The result already has the collated layout, so it must not
        # be fed through default_collate again.
        try:
            columns = dataset[batch_indices]
        except EXPECTED as exc:
            swallowed("torch/installers/data.py _fetch_batch: formatted batch index", exc)
        else:
            batch = _column_batch(columns, len(batch_indices))
            if batch is not None:
                return batch
    values = (batch_indices if loader._iterable_dataset else
              [dataset[i] for i in batch_indices])
    return loader.collate_fn(values if auto_collation else values[0])


def _column_batch(value, size):
    """A per-column batch from a formatted dataset, or None.

    The formatted ``datasets`` Dataset returns a mapping whose values already
    have the batch as their leading dimension.  Any other shape (a row dict, a
    list of rows, a scalar column) is left to the normal per-row collate.
    """
    if not isinstance(value, dict) or not value:
        return None
    for column in value.values():
        shape = getattr(column, "shape", None)
        if shape is None or len(shape) == 0 or int(shape[0]) != size:
            return None
    return value


def _copy_worker_dataset(dataset):
    import copy as _copy
    try:
        return _copy.copy(dataset)
    except (TypeError, AttributeError, RuntimeError) as exc:
        swallowed("torch/installers/data.py _copy_worker_dataset", exc)
        return dataset


def _dataset_has_non_process_var(value, _depth=0):
    if _depth > 3:
        return False
    if isinstance(value, jt.Var):
        from ..context import get_install_context
        tensor_type = get_install_context(jt).target_namespace.Tensor
        return (type(value) is not tensor_type or value.device.type != 'cpu'
                or bool(value.requires_grad) or not value._storage_is_contiguous())
    if isinstance(value, (list, tuple)):
        return any(_dataset_has_non_process_var(v, _depth + 1) for v in value[:8])
    if isinstance(value, dict):
        return any(_dataset_has_non_process_var(v, _depth + 1) for v in list(value.values())[:8])
    d = getattr(value, "__dict__", None)
    if isinstance(d, dict):
        return any(_dataset_has_non_process_var(v, _depth + 1) for v in list(d.values())[:16])
    return False


def _should_use_process_workers(loader):
    import os as _os
    import pickle as _pickle
    import socket as _socket
    import sys as _sys
    if (_sys.version_info < (3, 8) or not hasattr(_os, 'memfd_create')
            or not hasattr(_socket, 'SOCK_SEQPACKET')):
        return False
    if jt.compiler.has_accelerator and not jt.compiler.is_cuda:
        return False
    context = loader.multiprocessing_context
    method = context.get_start_method() if hasattr(context, 'get_start_method') else context
    if method not in (None, 'spawn'):
        return False
    if _dataset_has_non_process_var(loader.dataset):
        return False
    if not (loader.collate_fn is _default_collate or loader.collate_fn is _default_convert):
        if '<locals>' in getattr(type(loader.dataset), '__qualname__', ''):
            return False
    from .._dataloader_ipc import HAS_CLOUDPICKLE, references_main_module
    if not HAS_CLOUDPICKLE:
        try:
            if references_main_module((loader.dataset, loader.collate_fn, loader.worker_init_fn)):
                return False
        except (TypeError, _pickle.PicklingError, AttributeError):
            return False
    return True


# These three default streams belong to the process. Keep a snapshot for
# each logical worker and switch only while the caller is waiting for a batch.
_fallback_rng_lock = _threading_data.RLock()


def _rng_snapshot():
    import numpy as np
    return jt.core.rng_state("cpu"), _random_data.getstate(), np.random.get_state()


def _restore_rng(snapshot):
    import numpy as np
    cpu, python, numpy = snapshot
    jt.core.set_rng_state("cpu", cpu)
    _random_data.setstate(python)
    np.random.set_state(numpy)


class _FallbackWorker:
    def __init__(self, loader, worker_id, base_seed):
        self.info = _WorkerInfo(worker_id, loader.num_workers, base_seed + worker_id,
                                _copy_worker_dataset(loader.dataset))
        self.rng = None
        self.fetcher = None

    @contextmanager
    def activate(self):
        import numpy as np
        with _fallback_rng_lock:
            caller = _rng_snapshot()
            previous = _get_worker_info()
            _worker_state.info = self.info
            try:
                if self.rng is None:
                    seed = self.info.seed
                    jt.core.rng_manual_seed("cpu", seed)
                    _random_data.seed(seed)
                    np.random.seed(seed % (2 ** 32))
                else:
                    _restore_rng(self.rng)
                try:
                    yield
                finally:
                    self.rng = _rng_snapshot()
            finally:
                _worker_state.info = previous
                _restore_rng(caller)

    def fetch(self, loader, indices):
        with self.activate():
            if not loader._iterable_dataset:
                return _fetch_batch(loader, indices)
            if self.fetcher is None:
                self.fetcher = _IterableDatasetFetcher(
                    self.info.dataset, loader._auto_collation, loader.collate_fn, loader.drop_last)
            return self.fetcher.fetch(indices)


class _MultiProcessingDataLoaderIter(_BaseDataLoaderIter):
    """Background fetching for DataLoader(num_workers>0), when it is safe.

    Contiguous detached CPU Tensor batches use isolated CPU processes with
    shared-memory transport so ``worker_init_fn`` and the first batch both run
    inside the worker. Non-Var pipelines with local closures use worker
    threads, and non-transportable Var pipelines fall back to serial execution
    while preserving per-worker state and independent IterableDataset iterators.
    """

    def __init__(self, loader):
        self._loader = loader
        self._batch_iter = iter(loader.batch_sampler) if not loader._iterable_dataset else None
        self._num_workers = loader.num_workers
        self._timeout = float(loader.timeout) or None
        self._pool = None
        self._process_pool = None
        self._workers = []
        self._serial = None
        # Build a positive 63-bit seed from draws within randint's exact
        # integer range. An explicit generator owns these draws as in Torch.
        torch = _torch_ns()
        high, middle, low = torch.randint(
            0, 1 << 21, (3,), generator=loader.generator, dtype=torch.int64, device="cpu"
        ).tolist()
        self._base_seed = (high << 42) | (middle << 21) | low

    def _reset_fallback(self):
        self._active = list(self._workers)
        self._next_worker = 0
        for worker in self._active:
            worker.fetcher = None

    def _fallback_batch(self, indices):
        while self._active:
            index = self._next_worker % len(self._active)
            worker = self._active[index]
            try:
                if self._pool is None:
                    batch = worker.fetch(self._loader, indices)
                else:
                    future = self._pool.submit(worker.fetch, self._loader, indices)
                    batch = future.result(timeout=self._timeout)
            except _futures_data.TimeoutError:
                self._shutdown()
                raise RuntimeError(
                    f"DataLoader timed out after {self._timeout} seconds waiting for a worker batch"
                ) from None
            except StopIteration:
                if not self._loader._iterable_dataset:
                    raise
                self._active.pop(index)
                self._next_worker = index
                continue
            self._next_worker = index + 1
            return batch
        raise StopIteration

    def _decide(self):
        """Select process, thread, or serial mode and produce the first batch."""
        import pickle as _pickle
        first_indices = None
        if _should_use_process_workers(self._loader):
            from ..dataloader_workers import ProcessPrefetch, UnsupportedProcessBatchError
            if not self._loader._iterable_dataset:
                try:
                    first_indices = next(self._batch_iter)
                except StopIteration:
                    self._serial = True
                    raise
            indices = self._batch_iter
            if indices is not None and not self._loader.in_order:
                # Relaxed ordering can dispatch several batches before we know
                # whether the first result can be transported. Keep a replay
                # cursor until we can commit to the process path.
                from itertools import tee
                indices, self._batch_iter = tee(indices)
            try:
                self._process_pool = ProcessPrefetch(
                    self._loader, indices, self._base_seed,
                    first_indices=first_indices)
            except (TypeError, _pickle.PicklingError, AttributeError):
                if self._process_pool is not None:
                    self._process_pool.close()
                    self._process_pool = None
            else:
                try:
                    batch = next(self._process_pool)
                    self._batch_iter = indices
                    self._serial = False
                    return batch
                except StopIteration:
                    self._serial = True
                    if self._process_pool is not None and not self._process_pool.persistent:
                        self._shutdown()
                    raise
                except UnsupportedProcessBatchError:
                    if self._process_pool is not None:
                        self._process_pool.close()
                        self._process_pool = None

        self._workers = [
            _FallbackWorker(self._loader, wid, self._base_seed) for wid in range(self._num_workers)
        ]
        self._reset_fallback()
        if self._loader.worker_init_fn is not None:
            # Initialize even those workers that receive no indices in a short epoch.
            for worker in self._workers:
                with worker.activate():
                    self._loader.worker_init_fn(worker.info.id)

        # Probe on the caller thread because a custom collator may build Vars.
        self._serial = True
        if self._loader._iterable_dataset:
            return self._next_iterable()
        if first_indices is None:
            first_indices = next(self._batch_iter)
        batch = self._fallback_batch(first_indices)
        if _contains_jittor_var(batch):
            _stub_policy_data.degraded(
                "torch.utils.data.DataLoader(num_workers>0)",
                "background fetching is disabled because the pipeline builds "
                "jittor Vars, and jittor's graph is single-threaded",
                "fetch and collate on the training thread; jittor does not "
                "support building its graph on more than one Python thread.")
        else:
            # Prefetching across a yield would expose the worker RNG to the
            # training loop. Only isolated processes can prefetch safely.
            self._serial = False
            self._pool = _futures_data.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="jt-dataloader")
            _stub_policy_data.degraded(
                "torch.utils.data.DataLoader(num_workers>0)",
                "worker THREADS share process RNGs, so fallback batches run one at a time",
                "use process-compatible data and the default context for parallel prefetch.")
        return batch

    def _next_iterable(self):
        size = self._loader.batch_size
        return self._fallback_batch(None if size is None else range(size))

    def __next__(self):
        if self._serial is None:
            return self._decide()
        if self._process_pool is not None:
            try:
                return next(self._process_pool)
            except StopIteration:
                if not self._process_pool.persistent:
                    self._shutdown()
                raise
            except BaseException:
                self._shutdown()
                raise
        if self._loader._iterable_dataset:
            return self._next_iterable()
        try:
            indices = next(self._batch_iter)
        except StopIteration:
            self._shutdown()
            raise
        return self._fallback_batch(indices)

    def _reset_epoch(self):
        if self._workers:
            if not self._loader._iterable_dataset:
                self._batch_iter = iter(self._loader.batch_sampler)
            self._reset_fallback()
            return True
        pool = self._process_pool
        if pool is None or not pool.persistent:
            return False
        try:
            if pool.reset(self._loader.batch_sampler):
                self._batch_iter = pool.indices
                return True
        except BaseException:
            self._shutdown()
            raise
        # An abandoned pass still has outstanding responses. Retire its
        # workers instead of interpreting those responses as a new epoch.
        self._shutdown()
        return False

    def _shutdown(self):
        processes = getattr(self, '_process_pool', None)
        if processes is not None:
            self._process_pool = None
            processes.close()
        pool = getattr(self, "_pool", None)
        if pool is not None and not self._loader.persistent_workers:
            self._pool = None
            pool.shutdown(wait=False)

    def __del__(self):
        try:
            processes = getattr(self, '_process_pool', None)
            if processes is not None:
                processes.close()
            pool = getattr(self, "_pool", None)
            if pool is not None:
                pool.shutdown(wait=False)
        except EXPECTED as exc:
            swallowed("torch/installers/data.py __del__: pool = getattr(self, '_pool', None)", exc)


class _DatasetKind:
    Map = 0
    Iterable = 1


class DataLoader:
    @classmethod
    def __class_getitem__(cls, item):
        return cls

    @property
    def multiprocessing_context(self):
        return self._multiprocessing_context

    @multiprocessing_context.setter
    def multiprocessing_context(self, multiprocessing_context):
        import multiprocessing as _mp
        from multiprocessing.context import BaseContext
        if multiprocessing_context is None:
            self._multiprocessing_context = None
        elif self.num_workers == 0:
            raise ValueError(
                "multiprocessing_context can only be used with multi-process loading "
                "(num_workers > 0), but got num_workers=0"
            )
        elif isinstance(multiprocessing_context, str):
            methods = _mp.get_all_start_methods()
            if multiprocessing_context not in methods:
                raise ValueError(
                    f"multiprocessing_context option should specify a valid start method in {methods}, "
                    f"but got multiprocessing_context={multiprocessing_context!r}"
                )
            self._multiprocessing_context = _mp.get_context(multiprocessing_context)
        elif isinstance(multiprocessing_context, BaseContext):
            self._multiprocessing_context = multiprocessing_context
        else:
            raise TypeError(
                "multiprocessing_context option should be a valid context object or a string "
                f"specifying the start method, but got multiprocessing_context={multiprocessing_context}"
            )

    @property
    def _index_sampler(self):
        return self.batch_sampler if self._auto_collation else self.sampler

    def __init__(self, dataset, batch_size=1, shuffle=None, sampler=None,
                 batch_sampler=None, num_workers=0, collate_fn=None,
                 pin_memory=False, drop_last=False, timeout=0,
                 worker_init_fn=None, multiprocessing_context=None, generator=None, *,
                 prefetch_factor=None, persistent_workers=False, pin_memory_device="",
                 in_order=True):
        if num_workers < 0:
            raise ValueError(
                "num_workers option should be non-negative; use num_workers=0 to disable multiprocessing."
            )
        if timeout < 0:
            raise ValueError("timeout option should be non-negative")
        if num_workers == 0 and prefetch_factor is not None:
            raise ValueError(
                "prefetch_factor option could only be specified in multiprocessing."
                "let num_workers > 0 to enable multiprocessing, otherwise set prefetch_factor to None."
            )
        if num_workers > 0 and prefetch_factor is None:
            prefetch_factor = 2
        elif prefetch_factor is not None and prefetch_factor < 0:
            raise ValueError("prefetch_factor option should be non-negative")
        if persistent_workers and num_workers == 0:
            raise ValueError("persistent_workers option needs num_workers > 0")

        self.num_workers = num_workers
        self.multiprocessing_context = multiprocessing_context
        self.dataset = dataset
        self._iterable_dataset = (
            isinstance(dataset, _IterableDataset)
            or (not hasattr(dataset, "__len__") and not hasattr(dataset, "__getitem__"))
        )
        if self._iterable_dataset:
            if shuffle and not isinstance(dataset, IterDataPipe):
                raise ValueError(
                    "DataLoader with IterableDataset: expected unspecified "
                    f"shuffle option, but got shuffle={shuffle}"
                )
            if sampler is not None:
                raise ValueError(
                    "DataLoader with IterableDataset: expected unspecified "
                    f"sampler option, but got sampler={sampler}"
                )
            if batch_sampler is not None:
                raise ValueError(
                    "DataLoader with IterableDataset: expected unspecified "
                    f"batch_sampler option, but got batch_sampler={batch_sampler}"
                )
        if batch_sampler is not None:
            if batch_size != 1 or shuffle or sampler is not None or drop_last:
                raise ValueError(
                    "batch_sampler option is mutually exclusive with "
                    "batch_size, shuffle, sampler, and drop_last"
                )
            batch_size = None
            drop_last = False
        elif batch_size is None:
            if drop_last:
                raise ValueError(
                    "batch_size=None option disables auto-batching and is "
                    "mutually exclusive with drop_last"
                )
        if sampler is not None and shuffle:
            raise ValueError("sampler option is mutually exclusive with shuffle")

        self._auto_collation = (batch_sampler is not None) or (batch_size is not None)
        self.batch_size = batch_size
        self.drop_last = drop_last
        self._dataset_kind = _DatasetKind.Iterable if self._iterable_dataset else _DatasetKind.Map
        self.in_order = in_order
        self.pin_memory_device = pin_memory_device
        self.pin_memory = pin_memory
        self.timeout = timeout
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self.collate_fn = (collate_fn if collate_fn is not None else
                           (_default_collate if self._auto_collation else _default_convert))
        self.worker_init_fn = worker_init_fn
        self.generator = generator
        if batch_sampler is not None:
            self.batch_sampler = batch_sampler
            self.sampler = None
        elif self._iterable_dataset:
            self.sampler = _InfiniteConstantSampler()
            self.batch_sampler = (None if batch_size is None else
                                  _BatchSampler(self.sampler, batch_size, drop_last))
            self._iterable_batches = _IterableBatchSampler(dataset, batch_size, drop_last)
        else:
            self.sampler = sampler if sampler is not None else (
                _RandomSampler(dataset, generator=generator) if shuffle else _SequentialSampler(dataset))
            self.batch_sampler = (_UnbatchedSampler(self.sampler) if batch_size is None
                                  else _BatchSampler(self.sampler, batch_size, drop_last))
        self._iterator = None

    def __iter__(self):
        if self.pin_memory and self.pin_memory_device:
            warnings.warn(
                "pin_memory_device is deprecated, the current accelerator will be used as the device,"
                f"ignore pin_memory_device='{self.pin_memory_device}'.", stacklevel=2,
            )
        if self.num_workers > 0:
            if self.prefetch_factor <= 0:
                raise AssertionError("prefetch_factor must be greater than 0 for MultiProcessingDataLoaderIter")
            if (self.persistent_workers and isinstance(self._iterator, _MultiProcessingDataLoaderIter)
                    and self._iterator._reset_epoch()):
                return self._iterator
            self._iterator = _MultiProcessingDataLoaderIter(self)
        else:
            if self.timeout != 0:
                raise AssertionError("timeout must be 0 for single-process loading")
            self._iterator = _SingleProcessDataLoaderIter(self)
        return self._iterator
    def __len__(self):
        if self._iterable_dataset:
            return len(self._iterable_batches)
        return len(self.batch_sampler)

    def check_worker_number_rationality(self):
        return None


# Keep the installer alias while exposing the public constructor name in
# Python's signature and unexpected-keyword errors.
_DataLoader = DataLoader


class _BaseDatasetFetcher:
    """Base dataset fetcher matching ``torch.utils.data._utils.fetch._BaseDatasetFetcher``."""

    def __init__(self, dataset, auto_collation, collate_fn, drop_last):
        self.dataset = dataset
        self.auto_collation = auto_collation
        self.collate_fn = collate_fn
        self.drop_last = drop_last

    def fetch(self, possibly_batched_index):
        raise NotImplementedError()


class _IterableDatasetFetcher(_BaseDatasetFetcher):
    def __init__(self, dataset, auto_collation, collate_fn, drop_last):
        super().__init__(dataset, auto_collation, collate_fn, drop_last)
        self.dataset_iter = iter(dataset)
        self.ended = False

    def fetch(self, possibly_batched_index):
        if self.ended:
            raise StopIteration
        if self.auto_collation:
            data = []
            for _ in possibly_batched_index:
                try:
                    data.append(next(self.dataset_iter))
                except StopIteration:
                    self.ended = True
                    break
            if len(data) == 0 or (self.drop_last and len(data) < len(possibly_batched_index)):
                raise StopIteration
        else:
            data = next(self.dataset_iter)
        return self.collate_fn(data)


class _MapDatasetFetcher(_BaseDatasetFetcher):
    def fetch(self, possibly_batched_index):
        if self.auto_collation:
            if hasattr(self.dataset, "__getitems__") and self.dataset.__getitems__:
                data = self.dataset.__getitems__(possibly_batched_index)
            else:
                data = [self.dataset[idx] for idx in possibly_batched_index]
        else:
            data = self.dataset[possibly_batched_index]
        return self.collate_fn(data)


def _get_device_states(*args):
    """Collect unique accelerator device indices and their RNG states from ``args``."""
    from .utilities import _tree_map

    device_type = _infer_device_type(*args)
    device_module = _get_device_module(device_type)
    seen = set()
    devices = []

    def _collect(item):
        if isinstance(item, jt.Var):
            dev = getattr(item, "device", None)
            dev_type = getattr(dev, "type", str(dev).split(":")[0] if dev is not None else "cpu")
            if dev_type not in ("cpu", "meta") and dev_type == device_type:
                idx = getattr(dev, "index", None)
                if idx is None and hasattr(device_module, "current_device"):
                    idx = device_module.current_device()
                if idx is not None:
                    idx = int(idx)
                    if idx not in seen:
                        seen.add(idx)
                        devices.append(idx)

    _tree_map(_collect, args)
    states = []
    if devices:
        get_rng = getattr(device_module, "get_rng_state", None)
        if get_rng is not None:
            for dev in devices:
                ctx = getattr(device_module, "device", None)
                if callable(ctx):
                    with ctx(dev):
                        states.append(get_rng())
                else:
                    states.append(get_rng(dev))
    return devices, states


def _set_device_states(devices, states, *, device_type=None):
    """Restore per-device RNG states captured by ``get_device_states``."""
    from ..context import get_install_context
    g = get_install_context(jt).target_namespace
    if device_type is None:
        device_type = DefaultDeviceType.get_device_type()
    if device_type == "meta":
        return
    device_module = getattr(g, device_type)
    for dev, state in zip(devices, states):
        with device_module.device(dev):
            device_module.set_rng_state(state)


def _generate_state(base_seed, worker_id):
    import random as _random_worker
    rng = _random_worker.Random(int(base_seed) + int(worker_id))
    return [rng.randrange(0, 2**32) for _ in range(4)]


def _worker_loop(dataset_kind, dataset, index_queue, data_queue, done_event,
                 auto_collation, collate_fn, drop_last, base_seed, init_fn,
                 worker_id, num_workers, persistent_workers, shared_seed):
    """DataLoader worker loop matching ``torch.utils.data._utils.worker._worker_loop``."""
    import queue as _queue
    if init_fn is not None:
        init_fn(worker_id)
    fetcher_cls = _MapDatasetFetcher if dataset_kind == _DatasetKind.Map else _IterableDatasetFetcher
    fetcher = fetcher_cls(dataset, auto_collation, collate_fn, drop_last)
    while True:
        try:
            r = index_queue.get(timeout=5.0)
        except _queue.Empty:
            if done_event is not None and done_event.is_set():
                break
            continue
        if r is None:
            break
        idx, index = r
        data = fetcher.fetch(index)
        data_queue.put((idx, data))


def noop_context_fn():
    """Return a pair of no-op context managers matching ``torch.utils.checkpoint.noop_context_fn``."""
    import contextlib as _cl
    return _cl.nullcontext(), _cl.nullcontext()


def check_backward_validity(inputs):
    """Warn if none of ``inputs`` require gradients, matching ``torch.utils.checkpoint``."""
    import warnings
    if not any(isinstance(inp, jt.Var) and getattr(inp, "requires_grad", False) for inp in inputs):
        warnings.warn(
            "None of the inputs have requires_grad=True. Gradients will be None",
            UserWarning,
            stacklevel=2,
        )


def detach_variable(inputs):
    """Detach tensors in ``inputs`` while keeping leaf ``requires_grad`` flags."""
    if not isinstance(inputs, tuple):
        raise RuntimeError(
            "Only tuple of tensors is supported. Got Unsupported input type: ",
            type(inputs).__name__,
        )
    out = []
    for inp in inputs:
        if not isinstance(inp, jt.Var):
            out.append(inp)
            continue
        x = inp.detach()
        x.requires_grad = bool(getattr(inp, "requires_grad", False))
        out.append(x)
    return tuple(out)


class DefaultDeviceType:
    """Default accelerator device type used by ``torch.utils.checkpoint``."""
    _default_device_type = None

    @staticmethod
    def set_device_type(device="cuda"):
        DefaultDeviceType._default_device_type = str(device)

    @staticmethod
    def get_device_type():
        if not DefaultDeviceType._default_device_type:
            from ..context import get_install_context
            g = get_install_context(jt).target_namespace
            accelerator = getattr(g, "accelerator", None)
            current = (accelerator.current_accelerator(True)
                       if accelerator is not None else None)
            DefaultDeviceType._default_device_type = (
                getattr(current, "type", None) if current is not None else "cpu"
            )
        return DefaultDeviceType._default_device_type


def _infer_device_type(*args):
    """Infer the non-CPU device type from tensors anywhere in ``args``."""
    device_types = []

    def add_device_types(value):
        if isinstance(value, jt.Var):
            dev = getattr(value, "device", None)
            dev_type = getattr(dev, "type", str(dev).split(":")[0] if dev is not None else "cpu")
            if dev_type != "cpu":
                device_types.append(dev_type)

    from .utilities import _tree_map
    _tree_map(add_device_types, args)
    device_types_set = set(device_types)
    if len(device_types_set) > 1:
        import warnings
        warnings.warn(
            "Tensor arguments, excluding CPU tensors, are detected on at least two types "
            "of devices. Device state will only be saved for devices of a single device type, "
            "and the remaining devices will be ignored. Consequently, if any checkpointed "
            "functions involve randomness, this may result in incorrect gradients. "
            "(Note that if CUDA devices are among the devices detected, it will be "
            "prioritized; otherwise, the first device encountered will be selected.)"
            f"\nDevice types: {sorted(device_types_set)} first device type: {device_types[0]}",
            UserWarning,
            stacklevel=2,
        )
    if not device_types:
        return DefaultDeviceType.get_device_type()
    if "cuda" in device_types_set:
        return "cuda"
    return device_types[0]


def _get_device_module(device="cuda"):
    """Return the device module for ``device``."""
    from ..context import get_install_context
    g = get_install_context(jt).target_namespace
    if device == "meta":
        return g.device("meta")
    return getattr(g, device)


def _get_autocast_kwargs(device="cuda"):
    """Return ``(device_autocast_kwargs, cpu_autocast_kwargs)`` matching ``torch.utils.checkpoint``."""
    from ..amp import (autocast_is_enabled, autocast_configured_dtype,
                      autocast_cache_enabled, is_autocast_available)
    cache_enabled = autocast_cache_enabled()
    dev_type = str(device).split(":")[0]
    from ..context import get_install_context
    target = get_install_context(jt).target_namespace
    gpu_autocast_kwargs = None
    if is_autocast_available(dev_type):
        dtype_name = autocast_configured_dtype(dev_type)
        gpu_autocast_kwargs = {
            "enabled": autocast_is_enabled(dev_type),
            "dtype": getattr(target, dtype_name, dtype_name),
            "cache_enabled": cache_enabled,
        }
    cpu_dtype_name = autocast_configured_dtype("cpu")
    cpu_autocast_kwargs = {
        "enabled": autocast_is_enabled("cpu"),
        "dtype": getattr(target, cpu_dtype_name, cpu_dtype_name),
        "cache_enabled": cache_enabled,
    }
    return gpu_autocast_kwargs, cpu_autocast_kwargs


_DEFAULT_DETERMINISM_MODE = "default"


def _checkpoint_without_reentrant_generator(
    function,
    preserve_rng_state=True,
    context_fn=noop_context_fn,
    determinism_check=_DEFAULT_DETERMINISM_MODE,
    debug=False,
    early_stop=True,
    *args,
    **kwargs,
):
    """Scope the caller's forward graph for native activation rematerialization."""
    forward_context, _ = _checkpoint_contexts(context_fn, determinism_check, debug)
    lease = jt.core._RematerializationLease(preserve_rng_state)
    try:
        with forward_context:
            yield
    finally:
        lease.close()
        lease.release()


class CheckpointFunction:
    """Reentrant activation checkpoint ``Function`` surface matching ``torch.utils.checkpoint.CheckpointFunction``."""

    @classmethod
    def apply(cls, run_function, preserve_rng_state, *args):
        return _checkpoint(run_function, *args, use_reentrant=True,
                           preserve_rng_state=bool(preserve_rng_state))

    @staticmethod
    def forward(ctx, run_function, preserve_rng_state, *args):
        check_backward_validity(args)
        ctx.run_function = run_function
        ctx.preserve_rng_state = bool(preserve_rng_state)
        ctx.save_for_backward(*[a for a in args if isinstance(a, jt.Var)])
        with jt.no_grad():
            return run_function(*args)

    @staticmethod
    def backward(ctx, *args):
        raise RuntimeError(
            "CheckpointFunction.backward should be invoked through CheckpointFunction.apply"
        )


_checkpoint_debug = ContextVar("checkpoint_debug", default=None)
_checkpoint_early_stop = ContextVar("checkpoint_early_stop", default=None)


@contextmanager
def set_checkpoint_debug_enabled(enabled):
    token = _checkpoint_debug.set(enabled)
    try:
        yield
    finally:
        _checkpoint_debug.reset(token)


@contextmanager
def set_checkpoint_early_stop(enable):
    """Scope the Torch option. Native replay always recomputes the full function."""
    token = _checkpoint_early_stop.set(enable)
    try:
        yield
    finally:
        _checkpoint_early_stop.reset(token)


def _checkpoint_contexts(context_fn, determinism_check, debug):
    override = _checkpoint_debug.get()
    if (debug if override is None else override) and context_fn is not noop_context_fn:
        raise ValueError("debug=True is incompatible with non-default context_fn")
    if determinism_check not in ("default", "none"):
        raise ValueError(f"determinism_check should be one of ['default', 'none'], but got {determinism_check}")
    return context_fn()


def _resolve_reentrant(use_reentrant):
    if use_reentrant is None:
        warnings.warn(
            "torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly. "
            "Starting in PyTorch 2.9, calling checkpoint without use_reentrant will raise "
            "an exception. use_reentrant=False is recommended.",
            UserWarning, stacklevel=3,
        )
        return True
    return use_reentrant


def _checkpoint(function, *args, use_reentrant=None, preserve_rng_state=True,
                context_fn=noop_context_fn, determinism_check="default", debug=False,
                early_stop=True, **kwargs):
    """Use native first-order replay for both Torch calling conventions."""
    if _resolve_reentrant(use_reentrant):
        if kwargs:
            raise ValueError("Unexpected keyword arguments: " + ",".join(kwargs))
        if context_fn is not noop_context_fn or debug is not False:
            raise ValueError("Passing `context_fn` or `debug` is only supported when use_reentrant=False.")
        check_backward_validity(args)
        forward, recompute = noop_context_fn()
    else:
        forward, recompute = _checkpoint_contexts(context_fn, determinism_check, debug)

    from ..amp import autocast, autocast_is_enabled, autocast_configured_dtype, autocast_cache_enabled
    device = "npu" if jt.flags.use_cuda and jt.compiler.has_acl else "cuda" if jt.flags.use_cuda else "cpu"
    enabled = autocast_is_enabled(device)
    dtype = autocast_configured_dtype(device)
    cache_enabled = autocast_cache_enabled()

    @contextmanager
    def replay_context():
        with autocast(device_type=device, enabled=enabled, dtype=dtype, cache_enabled=cache_enabled), recompute:
            yield

    with forward:
        return jt.autograd.checkpoint(function, *args, preserve_rng_state=preserve_rng_state,
                                      context_fn=replay_context, **kwargs)


def checkpoint_sequential(functions, segments, input, use_reentrant=None, **kwargs):
    use_reentrant = _resolve_reentrant(use_reentrant)
    preserve = kwargs.pop("preserve_rng_state", True)
    if kwargs:
        raise ValueError("Unexpected keyword arguments: " + ",".join(kwargs))
    if isinstance(functions, jt.nn.Sequential):
        functions = list(functions.children())
    size = len(functions) // segments

    def segment(layers):
        def run(value):
            for layer in layers:
                value = layer(value)
            return value
        return run

    # The final segment, including any remainder, runs with gradients recorded.
    end = size * (segments - 1)
    for start in range(0, end, size):
        input = _checkpoint(segment(functions[start:start + size]), input,
                            use_reentrant=use_reentrant, preserve_rng_state=preserve)
    return segment(functions[end:])(input)


def _is_stateful_component(value):
    return (value is not None
            and callable(getattr(value, "state_dict", None))
            and callable(getattr(value, "load_state_dict", None)))


class _ListBatchSampler(_Sampler):
    """Replay a precomputed sequence of map-style index batches."""

    def __init__(self, batches):
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)


class _StatefulIterableIter(_BaseDataLoaderIter):
    """Single-epoch iterable iterator tracking exact consumed items and dataset state."""

    def __init__(self, loader, *, skip_items=0, batches_yielded=0, items_yielded=0,
                 dataset_state=None):
        self._loader = loader
        self._dataset = loader.dataset
        self._has_dataset_state = _is_stateful_component(self._dataset)
        self._batch_size = getattr(loader, "batch_size", 1)
        self._drop_last = bool(getattr(loader, "drop_last", False))
        self._data_iter = iter(self._dataset)
        if skip_items > 0:
            for _ in range(skip_items):
                try:
                    next(self._data_iter)
                except StopIteration:
                    break
        self._batches_yielded = int(batches_yielded)
        self._items_yielded = int(items_yielded)
        self._in_epoch = True
        self._exhausted = False
        self._last_dataset_state = (
            _copy_data.deepcopy(dataset_state)
            if dataset_state is not None
            else (_copy_data.deepcopy(self._dataset.state_dict()) if self._has_dataset_state else None)
        )

    def __next__(self):
        if self._exhausted:
            raise StopIteration
        target_size = 1 if self._batch_size is None else int(self._batch_size)
        batch = []
        while len(batch) < target_size:
            try:
                batch.append(next(self._data_iter))
            except StopIteration:
                break
        if not batch or (self._drop_last and self._batch_size is not None and len(batch) < target_size):
            self._exhausted = True
            self._in_epoch = False
            self._batches_yielded = 0
            self._items_yielded = 0
            self._last_dataset_state = None
            raise StopIteration
        result = _fetch_batch(self._loader, batch)
        self._batches_yielded += 1
        self._items_yielded += len(batch)
        if self._has_dataset_state:
            self._last_dataset_state = _copy_data.deepcopy(self._dataset.state_dict())
        return result

    def snapshot(self):
        if not self._in_epoch:
            return {
                "version": 1,
                "kind": "iterable",
                "in_epoch": False,
                "batches_yielded": 0,
                "items_yielded": 0,
                "has_dataset_state": self._has_dataset_state,
                "dataset_state": None,
            }
        return {
            "version": 1,
            "kind": "iterable",
            "in_epoch": True,
            "batches_yielded": self._batches_yielded,
            "items_yielded": self._items_yielded,
            "has_dataset_state": self._has_dataset_state,
            "dataset_state": _copy_data.deepcopy(self._last_dataset_state),
        }


class _StatefulMapIter(_BaseDataLoaderIter):
    """Map-style epoch iterator recording yielded batches against the epoch's batch plan."""

    def __init__(self, loader, epoch_batches, batches_yielded=0):
        self._loader = loader
        self._epoch_batches = [list(batch) for batch in epoch_batches]
        self._batches_yielded = int(batches_yielded)
        self._in_epoch = True
        self._exhausted = False
        remaining = self._epoch_batches[self._batches_yielded:]
        if int(getattr(loader, "num_workers", 0) or 0) > 0 and isinstance(loader, _DataLoader):
            original_sampler = loader.batch_sampler
            loader.batch_sampler = _ListBatchSampler(remaining)
            try:
                self._inner = _MultiProcessingDataLoaderIter(loader)
            finally:
                loader.batch_sampler = original_sampler
        else:
            self._inner = None
            self._remaining_iter = iter(remaining)

    def __next__(self):
        if self._exhausted:
            raise StopIteration
        try:
            if self._inner is not None:
                batch = next(self._inner)
            else:
                batch = _fetch_batch(self._loader, next(self._remaining_iter))
        except StopIteration:
            self._exhausted = True
            self._in_epoch = False
            self._batches_yielded = 0
            self._epoch_batches = []
            raise
        self._batches_yielded += 1
        return batch

    def snapshot(self):
        sampler = getattr(self._loader, "sampler", None)
        has_sampler_state = _is_stateful_component(sampler)
        if not self._in_epoch:
            return {
                "version": 1,
                "kind": "map",
                "in_epoch": False,
                "batches_yielded": 0,
                "epoch_batches": [],
                "has_sampler_state": has_sampler_state,
                "sampler_state": _copy_data.deepcopy(sampler.state_dict()) if has_sampler_state else None,
            }
        return {
            "version": 1,
            "kind": "map",
            "in_epoch": True,
            "batches_yielded": self._batches_yielded,
            "epoch_batches": [list(batch) for batch in self._epoch_batches],
            "has_sampler_state": has_sampler_state,
            "sampler_state": _copy_data.deepcopy(sampler.state_dict()) if has_sampler_state else None,
        }


class _StatefulLoaderState:
    def __init__(self, *args, snapshot_every_n_steps=1, **kwargs):
        if snapshot_every_n_steps is not None:
            steps = int(snapshot_every_n_steps)
            if steps < 1:
                raise ValueError("snapshot_every_n_steps must be >= 1, got %r" % (snapshot_every_n_steps,))
            self.snapshot_every_n_steps = steps
        else:
            self.snapshot_every_n_steps = None
        super().__init__(*args, **kwargs)
        self._stateful_pending = None
        self._stateful_active = None

    def _is_iterable_loader(self):
        dataset = getattr(self, "dataset", None)
        if hasattr(self, "_iterable_dataset"):
            return bool(self._iterable_dataset)
        return isinstance(dataset, _IterableDataset) or not hasattr(dataset, "__len__")

    def __iter__(self):
        pending = self._stateful_pending
        self._stateful_pending = None
        if self._is_iterable_loader():
            skip_items = 0
            batches_yielded = 0
            items_yielded = 0
            dataset_state = None
            if pending is not None and pending.get("in_epoch", False):
                batches_yielded = int(pending.get("batches_yielded", 0))
                items_yielded = int(pending.get("items_yielded", 0))
                if pending.get("has_dataset_state"):
                    dataset_state = pending.get("dataset_state")
                else:
                    skip_items = items_yielded
            iterator = _StatefulIterableIter(
                self,
                skip_items=skip_items,
                batches_yielded=batches_yielded,
                items_yielded=items_yielded,
                dataset_state=dataset_state,
            )
            self._stateful_active = iterator
            self._iterator = iterator
            return iterator
        if pending is not None and pending.get("in_epoch", False):
            epoch_batches = pending["epoch_batches"]
            batches_yielded = int(pending["batches_yielded"])
        else:
            epoch_batches = [list(batch) for batch in self.batch_sampler]
            batches_yielded = 0
        iterator = _StatefulMapIter(self, epoch_batches, batches_yielded=batches_yielded)
        self._stateful_active = iterator
        self._iterator = iterator
        return iterator

    def state_dict(self):
        if self._stateful_pending is not None:
            return _copy_data.deepcopy(self._stateful_pending)
        if self._stateful_active is not None:
            return self._stateful_active.snapshot()
        if self._is_iterable_loader():
            dataset = getattr(self, "dataset", None)
            has_dataset_state = _is_stateful_component(dataset)
            return {
                "version": 1,
                "kind": "iterable",
                "in_epoch": False,
                "batches_yielded": 0,
                "items_yielded": 0,
                "has_dataset_state": has_dataset_state,
                "dataset_state": _copy_data.deepcopy(dataset.state_dict()) if has_dataset_state else None,
            }
        sampler = getattr(self, "sampler", None)
        has_sampler_state = _is_stateful_component(sampler)
        return {
            "version": 1,
            "kind": "map",
            "in_epoch": False,
            "batches_yielded": 0,
            "epoch_batches": [],
            "has_sampler_state": has_sampler_state,
            "sampler_state": _copy_data.deepcopy(sampler.state_dict()) if has_sampler_state else None,
        }

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict):
            raise TypeError("StatefulDataLoader.load_state_dict expects a dict, got %s"
                            % type(state_dict).__name__)
        if "version" not in state_dict or state_dict.get("kind") not in ("iterable", "map"):
            raise ValueError("Invalid StatefulDataLoader state_dict: missing version or kind")
        expected_kind = "iterable" if self._is_iterable_loader() else "map"
        if state_dict["kind"] != expected_kind:
            raise ValueError("StatefulDataLoader checkpoint kind %r does not match %r loader"
                             % (state_dict["kind"], expected_kind))
        copied = _copy_data.deepcopy(state_dict)
        if expected_kind == "map" and copied.get("in_epoch", False):
            if "epoch_batches" not in copied or "batches_yielded" not in copied:
                raise ValueError("Map-style StatefulDataLoader checkpoint is missing epoch_batches/batches_yielded")
            if int(copied["batches_yielded"]) < 0 or int(copied["batches_yielded"]) > len(copied["epoch_batches"]):
                raise ValueError("Invalid batches_yielded %r for epoch of %d batches"
                                 % (copied["batches_yielded"], len(copied["epoch_batches"])))
        if expected_kind == "iterable":
            if int(copied.get("batches_yielded", 0)) < 0 or int(copied.get("items_yielded", 0)) < 0:
                raise ValueError("Iterable StatefulDataLoader checkpoint has negative progress counters")
            if copied.get("has_dataset_state") and copied.get("dataset_state") is not None:
                dataset = getattr(self, "dataset", None)
                if not _is_stateful_component(dataset):
                    raise ValueError(
                        "Checkpoint contains dataset state, but dataset does not implement load_state_dict"
                    )
                dataset.load_state_dict(_copy_data.deepcopy(copied["dataset_state"]))
        elif copied.get("has_sampler_state") and copied.get("sampler_state") is not None:
            sampler = getattr(self, "sampler", None)
            if _is_stateful_component(sampler):
                sampler.load_state_dict(_copy_data.deepcopy(copied["sampler_state"]))
        self._stateful_active = None
        self._stateful_pending = copied
        return None


class StatefulDataLoader(_StatefulLoaderState, _DataLoader):
    pass


def _stateful_loader_type(base_loader, context):
    """Retain an explicitly supplied loader base without copying its behavior."""
    adapters = context.state.setdefault("stateful_loader_types", {})
    if base_loader not in adapters:
        adapters[base_loader] = type("StatefulDataLoader", (_StatefulLoaderState, base_loader),
                                     {"__module__": "torchdata.stateful_dataloader"})
    return adapters[base_loader]


_DATA_APIS = {
    "Dataset": _TorchDataset, "IterableDataset": _IterableDataset,
    "TensorDataset": _TensorDataset, "ConcatDataset": _ConcatDataset,
    "Subset": _Subset, "StackDataset": _StackDataset, "random_split": _random_split,
    "Sampler": _Sampler,
    "SequentialSampler": _SequentialSampler, "RandomSampler": _RandomSampler,
    "SubsetRandomSampler": _SubsetRandomSampler, "WeightedRandomSampler": _WeightedRandomSampler,
    "BatchSampler": _BatchSampler,
    "DistributedSampler": _DistributedSampler, "DataLoader": _DataLoader,
    "default_collate": _default_collate, "default_convert": _default_convert,
    "get_worker_info": _get_worker_info,
}
for _name, _implementation in _DATA_APIS.items():
    register_fidelity(
        "torch.utils.data." + _name, _implementation, Fidelity.APPROXIMATE,
        "Ordered batching; on Linux CPU/CUDA builds detached contiguous CPU Tensor batches use isolated "
        "CPU processes with default/spawn context. Fallback workers share process RNGs "
        "and fetch one batch at a time. Pinned memory and complete Torch worker "
        "semantics are not provided",
    )
register_fidelity(
    "torch.utils.checkpoint.checkpoint", _checkpoint, Fidelity.APPROXIMATE,
    "native first-order reentrant activation replay with RNG and captured parameter gradients; "
    "both modes replay the full function with native output checks and no debug trace",
)
register_fidelity(
    "torchdata.stateful_dataloader.StatefulDataLoader", StatefulDataLoader,
    Fidelity.APPROXIMATE,
    "ordered data loading with state_dict/load_state_dict checkpoint and resume for "
    "map-style and iterable datasets (including stateful IterableDataset); "
    "multi-worker worker-local RNG state is not serialized",
)


def _mark_python_exit(mod):
    mod.python_exit_status = True


def install(ctx):
    _modules = ctx.registry.module_map
    g = ctx.jittor_module
    import types as _types2
    if "torch.utils.data" not in _modules:
        _data = _types2.ModuleType("torch.utils.data")
        _data.__path__ = []

        for _name, _value in _DATA_APIS.items():
            setattr(_data, _name, _value)
        _data.IterDataPipe = IterDataPipe
        _data.MapDataPipe = MapDataPipe
        _modules["torch.utils.data"] = _data
        g.utils.data = _data
        _du = _types2.ModuleType("torch.utils.data._utils")
        _du.__path__ = []
        _duc = _types2.ModuleType("torch.utils.data._utils.collate")
        _duw = _types2.ModuleType("torch.utils.data._utils.worker")
        _duf = _types2.ModuleType("torch.utils.data._utils.fetch")
        _duc.default_collate = _default_collate
        _duc.default_convert = _default_convert
        _duc.collate_tensor_fn = _collate_tensor_fn
        _collate_map = dict(_DEFAULT_COLLATE_FN_MAP)
        if hasattr(g, "Tensor"):
            _collate_map[g.Tensor] = _collate_tensor_fn
        _duc.default_collate_fn_map = _collate_map
        _duc.np_str_obj_array_pattern = _NP_STR_OBJ_ARRAY_PATTERN
        _du.collate = _duc
        _duw._generate_state = _generate_state
        _duw._worker_loop = _worker_loop
        _du.worker = _duw
        _duf._BaseDatasetFetcher = _BaseDatasetFetcher
        _duf._IterableDatasetFetcher = _IterableDatasetFetcher
        _duf._MapDatasetFetcher = _MapDatasetFetcher
        _du.fetch = _duf
        _du_exit = _types2.ModuleType("torch.utils.data._utils.python_exit_status")
        _du_exit.python_exit_status = False
        import atexit as _atexit
        import functools as _functools
        _atexit.register(_functools.partial(_mark_python_exit, _du_exit))
        _du.python_exit_status = _du_exit
        _du_sig = _types2.ModuleType("torch.utils.data._utils.signal_handling")
        _du_sig._set_worker_pids = _signal_set_worker_pids
        _du_sig._remove_worker_pids = _signal_remove_worker_pids
        _du_sig._set_SIGCHLD_handler = _signal_set_SIGCHLD_handler
        _du.signal_handling = _du_sig
        _modules["torch.utils.data._utils"] = _du
        _modules["torch.utils.data._utils.collate"] = _duc
        _modules["torch.utils.data._utils.worker"] = _duw
        _modules["torch.utils.data._utils.fetch"] = _duf
        _modules["torch.utils.data._utils.python_exit_status"] = _du_exit
        _modules["torch.utils.data._utils.signal_handling"] = _du_sig
        _data._utils = _du
        _dist_data = _types2.ModuleType("torch.utils.data.distributed")
        _dist_data.DistributedSampler = _DistributedSampler
        _modules["torch.utils.data.distributed"] = _dist_data
        _data.distributed = _dist_data
        _dataset_mod = _types2.ModuleType("torch.utils.data.dataset")
        for _name in ("Dataset", "IterableDataset", "TensorDataset", "ConcatDataset", "Subset", "StackDataset", "random_split"):
            setattr(_dataset_mod, _name, getattr(_data, _name))
        _modules["torch.utils.data.dataset"] = _dataset_mod
        _data.dataset = _dataset_mod
        _sampler_mod = _types2.ModuleType("torch.utils.data.sampler")
        for _name in ("Sampler", "SequentialSampler", "RandomSampler", "SubsetRandomSampler", "WeightedRandomSampler", "BatchSampler", "DistributedSampler"):
            setattr(_sampler_mod, _name, getattr(_data, _name))
        _modules["torch.utils.data.sampler"] = _sampler_mod
        _data.sampler = _sampler_mod
        _dataloader_mod = _types2.ModuleType("torch.utils.data.dataloader")
        _dataloader_mod.DataLoader = _DataLoader
        _dataloader_mod.IterableDataset = _data.IterableDataset
        _dataloader_mod.default_collate = _default_collate
        _dataloader_mod.default_convert = _default_convert
        _dataloader_mod._collate_fn_t = _COLLATE_FN_T
        _dataloader_mod._DatasetKind = _DatasetKind
        _dataloader_mod._InfiniteConstantSampler = _InfiniteConstantSampler
        _dataloader_mod._BaseDataLoaderIter = _BaseDataLoaderIter
        _dataloader_mod._SingleProcessDataLoaderIter = _SingleProcessDataLoaderIter
        _dataloader_mod._MultiProcessingDataLoaderIter = _MultiProcessingDataLoaderIter
        _modules["torch.utils.data.dataloader"] = _dataloader_mod
        _data.dataloader = _dataloader_mod
        _dp = _types2.ModuleType("torch.utils.data.datapipes")
        _dp.__path__ = []
        _dp.IterDataPipe = IterDataPipe
        _dp.MapDataPipe = MapDataPipe
        _dp_iter = _types2.ModuleType("torch.utils.data.datapipes.iter")
        _dp_iter.__path__ = []
        _dp_comb = _types2.ModuleType("torch.utils.data.datapipes.iter.combinatorics")
        _dp_comb.ShufflerIterDataPipe = ShufflerIterDataPipe
        _dp_comb.Shuffler = ShufflerIterDataPipe
        _dp_iter.combinatorics = _dp_comb
        _dp_iter.Shuffler = ShufflerIterDataPipe
        _dp_iter.ShufflerIterDataPipe = ShufflerIterDataPipe
        _dp.iter = _dp_iter
        _modules["torch.utils.data.datapipes"] = _dp
        _modules["torch.utils.data.datapipes.iter"] = _dp_iter
        _modules["torch.utils.data.datapipes.iter.combinatorics"] = _dp_comb
        _data.datapipes = _dp
    else:
        g.utils.data = _modules["torch.utils.data"]
    if "torch.utils.checkpoint" not in _modules:
        _ckpt = _types2.ModuleType("torch.utils.checkpoint")
        _modules["torch.utils.checkpoint"] = _ckpt
    else:
        _ckpt = _modules["torch.utils.checkpoint"]
    import contextlib as _ckpt_contextlib
    from typing import ContextManager as _CkptContextManager
    _ckpt.contextlib = _ckpt_contextlib
    _ckpt.ContextManager = _CkptContextManager
    _ckpt.checkpoint = _checkpoint
    _ckpt.checkpoint_sequential = checkpoint_sequential
    _ckpt.set_checkpoint_debug_enabled = set_checkpoint_debug_enabled
    _ckpt.set_checkpoint_early_stop = set_checkpoint_early_stop
    _ckpt.get_device_states = _get_device_states
    _ckpt.set_device_states = _set_device_states
    _ckpt.noop_context_fn = noop_context_fn
    _ckpt.check_backward_validity = check_backward_validity
    _ckpt.detach_variable = detach_variable
    _ckpt.CheckpointFunction = CheckpointFunction
    _ckpt._checkpoint_without_reentrant_generator = _checkpoint_without_reentrant_generator
    _ckpt._get_device_module = _get_device_module
    _ckpt._get_autocast_kwargs = _get_autocast_kwargs
    _ckpt._DEFAULT_DETERMINISM_MODE = _DEFAULT_DETERMINISM_MODE
    _ckpt.DefaultDeviceType = DefaultDeviceType
    _ckpt._infer_device_type = _infer_device_type
    g.utils.checkpoint = _ckpt
    _install_torchdata_stateful_dataloader(g, ctx.registry)
