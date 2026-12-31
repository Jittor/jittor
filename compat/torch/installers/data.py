"""Family-owned Torch compatibility installer.

This module contains source moved from the former monolithic installer without
changing the compatibility semantics.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import collections as _collections_data
import concurrent.futures as _futures_data
import copy as _copy_data
import itertools as _itertools_data
import numbers as _numbers_data
import random as _random_data
import re as _re_data
import threading as _threading_data
import typing as _typing_data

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
        self.cumulative_sizes = []
        total = 0
        for dataset in self.datasets:
            total += len(dataset)
            self.cumulative_sizes.append(total)
    def __len__(self):
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0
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
        import numpy as _np
        if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples <= 0:
            raise ValueError(
                f"num_samples should be a positive integer value, but got num_samples={num_samples}"
            )
        if not isinstance(replacement, bool):
            raise ValueError(
                f"replacement should be a boolean value, but got replacement={replacement}"
            )
        if hasattr(weights, "numpy"):
            w = _np.asarray(weights.detach().cpu().numpy() if hasattr(weights, "detach") else weights.numpy(), dtype=_np.float64)
        else:
            w = _np.asarray(list(weights), dtype=_np.float64)
        if w.ndim != 1:
            raise ValueError("weights should be a 1d sequence")
        if w.size == 0 or not _np.all(_np.isfinite(w)) or _np.any(w < 0) or float(w.sum()) <= 0.0:
            raise RuntimeError(
                "invalid multinomial distribution (weights must be non-negative, finite, and have positive sum)"
            )
        if not replacement and num_samples > int(_np.count_nonzero(w > 0)):
            raise RuntimeError(
                "cannot sample more elements without replacement than positive weights"
            )
        self.weights = w
        self.num_samples = int(num_samples)
        self.replacement = bool(replacement)
        self.generator = generator

    def __iter__(self):
        torch_ns = _torch_ns()
        w_tensor = torch_ns.tensor(self.weights, dtype=torch_ns.float64, device="cpu")
        idx = torch_ns.multinomial(
            w_tensor, self.num_samples,
            replacement=self.replacement,
            generator=self.generator,
        )
        return iter(int(i) for i in idx.tolist())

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
    if name not in _COLLATE_DTYPES:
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
        result = jt.stack(list(batch), dim=0)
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
    if isinstance(elem, (_np.ndarray, _np.generic)):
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
    if isinstance(elem, bool):
        return g.as_tensor(batch, dtype=g.bool).requires_grad_(False)
    if isinstance(elem, type(0)):
        return g.as_tensor(batch, dtype=g.int64).requires_grad_(False)
    if isinstance(elem, type(0.0)):
        return g.as_tensor(batch, dtype=g.float64).requires_grad_(False)
    if isinstance(elem, (tuple, list)):
        it = iter(batch)
        elem_size = len(next(it))
        if not all(len(item) == elem_size for item in it):
            raise RuntimeError("each element in list of batch should be of equal size")
        transposed = list(zip(*batch))
        if isinstance(elem, tuple) and hasattr(elem, "_fields"):
            return type(elem)(*(_default_collate(list(items)) for items in transposed))
        return [_default_collate(list(items)) for items in transposed]
    if isinstance(elem, dict):
        return {key: _default_collate([d[key] for d in batch]) for key in elem}
    return batch


class _BaseDataLoaderIter:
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


class _SerialIterableWorkerPool:
    """Per-worker isolated iterators for serial multi-worker IterableDataset fallback."""

    def __init__(self, loader, num_workers, base_seed):
        self._loader = loader
        self._workers = []
        self._rr = 0
        for wid in range(num_workers):
            ds = _copy_worker_dataset(loader.dataset)
            info = _WorkerInfo(wid, num_workers, base_seed + wid, ds)
            self._workers.append([info, None, False])  # [info, dataset_iter, inited]

    def next_batch(self):
        while self._workers:
            idx = self._rr % len(self._workers)
            entry = self._workers[idx]
            info = entry[0]
            prev = getattr(_worker_state, "info", None)
            _worker_state.info = info
            try:
                if not entry[2]:
                    entry[2] = True
                    if self._loader.worker_init_fn is not None:
                        self._loader.worker_init_fn(info.id)
                    entry[1] = iter(info.dataset)
                ds_iter = entry[1]
                if self._loader.batch_size is None:
                    try:
                        sample = next(ds_iter)
                    except StopIteration:
                        self._workers.pop(idx)
                        continue
                    batch = self._loader.collate_fn(sample)
                else:
                    bs = int(self._loader.batch_size)
                    values = []
                    for _ in range(bs):
                        try:
                            values.append(next(ds_iter))
                        except StopIteration:
                            break
                    if not values or (self._loader.drop_last and len(values) < bs):
                        self._workers.pop(idx)
                        continue
                    batch = self._loader.collate_fn(values)
                self._rr = (idx + 1) % max(1, len(self._workers))
                return batch
            finally:
                _worker_state.info = prev
        raise StopIteration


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
        self._num_workers = max(1, int(loader.num_workers or 0))
        prefetch = loader.prefetch_factor
        self._prefetch = max(1, int(prefetch if prefetch else 2))
        self._timeout = float(loader.timeout or 0) or None
        self._pending = _collections_data.deque()
        self._pool = None
        self._process_pool = None
        self._iterable_workers = None
        # None until the first batch decides between process, thread, and serial.
        self._serial = None
        self._base_seed = 0
        self._worker0_info = None
        self._worker0_inited = False
        try:
            self._base_seed = int(jt.get_seed())
        except EXPECTED as exc:
            swallowed("torch/installers/data.py __init__: base_seed = int(jt.get_seed())", exc)
            self._base_seed = 0

    def _with_worker0(self, fn, *args, run_init=False):
        prev_worker = getattr(_worker_state, "info", None)
        if self._worker0_info is None:
            ds = _copy_worker_dataset(self._loader.dataset)
            self._worker0_info = _WorkerInfo(
                0, self._num_workers, self._base_seed, ds)
        _worker_state.info = self._worker0_info
        try:
            if run_init and not self._worker0_inited:
                self._worker0_inited = True
                if self._loader.worker_init_fn is not None:
                    self._loader.worker_init_fn(0)
            return fn(*args)
        finally:
            _worker_state.info = prev_worker

    def _start_pool(self, fill=True):
        worker_id_counter = _itertools_data.count()
        self._pool = _futures_data.ThreadPoolExecutor(
            max_workers=self._num_workers,
            thread_name_prefix="jt-dataloader",
            initializer=_init_worker,
            initargs=(self._loader, self._base_seed, worker_id_counter))
        _stub_policy_data.degraded(
            "torch.utils.data.DataLoader(num_workers>0)",
            "batches are prefetched by %d worker THREADS rather than "
            "worker processes" % self._num_workers,
            "Datasets holding jittor Vars cannot be forked; "
            "pass num_workers=0 for strictly serial fetching.")
        if fill:
            self._fill()

    def _fetch(self, batch_indices):
        return _fetch_batch(self._loader, batch_indices)

    def _fetch_with_worker_info(self, batch_indices):
        return _fetch_batch(self._loader, batch_indices), _get_worker_info()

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
            try:
                self._process_pool = ProcessPrefetch(
                    self._loader, self._batch_iter, self._base_seed,
                    first_indices=first_indices)
            except (TypeError, _pickle.PicklingError, AttributeError):
                if self._process_pool is not None:
                    self._process_pool.close()
                    self._process_pool = None
            else:
                try:
                    batch = next(self._process_pool)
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

        if self._loader._iterable_dataset:
            self._iterable_workers = _SerialIterableWorkerPool(
                self._loader, self._num_workers, self._base_seed)
            batch = self._iterable_workers.next_batch()
            self._serial = True
            if _contains_jittor_var(batch):
                _stub_policy_data.degraded(
                    "torch.utils.data.DataLoader(num_workers>0)",
                    "background fetching is disabled because the pipeline builds "
                    "jittor Vars, and jittor's graph is single-threaded",
                    "fetch and collate on the training thread; jittor does not "
                    "support building its graph on more than one Python thread.")
            return batch

        if first_indices is None:
            try:
                first_indices = next(self._batch_iter)
            except StopIteration:
                self._serial = True
                raise

        # When process workers were not selected and default_collate is active,
        # default_collate materializes jittor Vars for numbers/arrays/tensors.
        # Route directly to serial mode BEFORE calling worker_init_fn so the
        # user initializer runs once on the same worker state used for every batch.
        if self._loader.collate_fn is _default_collate:
            batch = self._with_worker0(self._fetch, first_indices, run_init=True)
            if _contains_jittor_var(batch):
                self._serial = True
                _stub_policy_data.degraded(
                    "torch.utils.data.DataLoader(num_workers>0)",
                    "background fetching is disabled because the pipeline builds "
                    "jittor Vars, and jittor's graph is single-threaded",
                    "fetch and collate on the training thread; jittor does not "
                    "support building its graph on more than one Python thread.")
                return batch
            # Pure non-Var batch (e.g. strings) with default_collate: stay serial
            # if worker_init_fn already ran so worker 0 is not re-initialized.
            if self._loader.worker_init_fn is not None:
                self._serial = True
                return batch
            self._serial = False
            self._start_pool()
            return batch

        if self._loader.worker_init_fn is not None:
            self._start_pool(fill=False)
            future = self._pool.submit(self._fetch_with_worker_info, first_indices)
            try:
                batch, worker_info = future.result(timeout=self._timeout)
            except _futures_data.TimeoutError:
                self._shutdown()
                raise RuntimeError(
                    "DataLoader timed out after %s seconds waiting for a "
                    "worker batch" % self._timeout)
            if _contains_jittor_var(batch):
                pool = self._pool
                self._pool = None
                pool.shutdown(wait=True)
                # Preserve the initialized worker state so subsequent serial
                # batches reuse it without re-running worker_init_fn.
                if worker_info is not None:
                    self._worker0_info = worker_info
                    self._worker0_inited = True
                self._serial = True
                _stub_policy_data.degraded(
                    "torch.utils.data.DataLoader(num_workers>0)",
                    "background fetching is disabled because the pipeline builds "
                    "jittor Vars, and jittor's graph is single-threaded",
                    "fetch and collate on the training thread; jittor does not "
                    "support building its graph on more than one Python thread.")
                return batch
            self._serial = False
            self._fill()
            return batch

        batch = self._with_worker0(self._fetch, first_indices)
        if _contains_jittor_var(batch):
            self._serial = True
            _stub_policy_data.degraded(
                "torch.utils.data.DataLoader(num_workers>0)",
                "background fetching is disabled because the pipeline builds "
                "jittor Vars, and jittor's graph is single-threaded",
                "fetch and collate on the training thread; jittor does not "
                "support building its graph on more than one Python thread.")
            return batch
        self._serial = False
        self._start_pool()
        return batch

    def _fill(self):
        want = self._num_workers * self._prefetch
        while len(self._pending) < want:
            try:
                batch_indices = next(self._batch_iter)
            except StopIteration:
                return
            self._pending.append(self._pool.submit(self._fetch, batch_indices))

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
        if self._serial:
            if self._iterable_workers is not None:
                return self._iterable_workers.next_batch()
            batch_indices = next(self._batch_iter)
            return self._with_worker0(self._fetch, batch_indices, run_init=True)
        if not self._pending:
            self._shutdown()
            raise StopIteration
        future = self._pending.popleft()
        try:
            batch = future.result(timeout=self._timeout)
        except _futures_data.TimeoutError:
            self._shutdown()
            raise RuntimeError(
                "DataLoader timed out after %s seconds waiting for a "
                "worker batch" % self._timeout)
        self._fill()
        return batch

    def _reset_process_epoch(self):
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


_worker_ids = _itertools_data.count()


def _init_worker(loader, base_seed, worker_id_counter=None):
    worker_id = (
        next(worker_id_counter)
        if worker_id_counter is not None
        else next(_worker_ids)
    ) % max(1, int(loader.num_workers or 1))
    worker_dataset = _copy_worker_dataset(loader.dataset)
    _worker_state.info = _WorkerInfo(
        worker_id, int(loader.num_workers or 0),
        base_seed + worker_id, worker_dataset)
    if loader.worker_init_fn is not None:
        loader.worker_init_fn(worker_id)


class _DataLoader:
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
        elif isinstance(multiprocessing_context, str):
            self._multiprocessing_context = _mp.get_context(multiprocessing_context)
        elif isinstance(multiprocessing_context, BaseContext):
            self._multiprocessing_context = multiprocessing_context
        else:
            raise TypeError(
                "multiprocessing_context option should be a string, a multiprocessing "
                f"context, or None, got {type(multiprocessing_context).__name__}"
            )

    def __init__(self, dataset, batch_size=1, shuffle=False, sampler=None,
                 batch_sampler=None, num_workers=0, collate_fn=None,
                 pin_memory=False, drop_last=False, timeout=0,
                 worker_init_fn=None, generator=None, prefetch_factor=None,
                 persistent_workers=False, **kwargs):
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
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.timeout = timeout
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self._multiprocessing_context = None
        self.multiprocessing_context = kwargs.get("multiprocessing_context", None)
        self.shuffle = shuffle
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
        if int(self.num_workers or 0) > 0:
            if (self.persistent_workers and isinstance(self._iterator, _MultiProcessingDataLoaderIter)
                    and self._iterator._reset_process_epoch()):
                return self._iterator
            self._iterator = _MultiProcessingDataLoaderIter(self)
        else:
            self._iterator = _SingleProcessDataLoaderIter(self)
        return self._iterator
    def __len__(self):
        if self._iterable_dataset:
            return len(self._iterable_batches)
        return len(self.batch_sampler)

    def check_worker_number_rationality(self):
        return None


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
    """Collect unique CUDA device indices and their RNG states from ``args``."""
    from ..context import get_install_context
    g = get_install_context(jt).target_namespace
    cuda = getattr(g, "cuda", None)
    seen = set()
    devices = []

    def _collect(item):
        if isinstance(item, jt.Var):
            dev = getattr(item, "device", None)
            if getattr(dev, "type", None) == "cuda":
                idx = dev.index if getattr(dev, "index", None) is not None else cuda.current_device()
                if idx not in seen:
                    seen.add(idx)
                    devices.append(int(idx))
        elif isinstance(item, (tuple, list)):
            for sub in item:
                _collect(sub)
        elif isinstance(item, dict):
            for sub in item.values():
                _collect(sub)

    for arg in args:
        _collect(arg)
    states = [cuda.get_rng_state(dev) for dev in devices] if (devices and cuda is not None) else []
    return devices, states


def _set_device_states(devices, states, *, device_type=None):
    """Restore per-device RNG states captured by ``get_device_states``."""
    from ..context import get_install_context
    g = get_install_context(jt).target_namespace
    cuda = getattr(g, "cuda", None)
    if cuda is None:
        return
    for dev, state in zip(devices, states):
        cuda.set_rng_state(state, dev)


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
    fetcher_cls = _MapDatasetFetcher if dataset_kind == 1 else _IterableDatasetFetcher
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
        raise RuntimeError(f"Only tuple of tensors is supported. Got Unsupported input type: {type(inputs).__name__}")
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
    _default_device_type = "cuda"

    @staticmethod
    def set_device_type(device="cuda"):
        DefaultDeviceType._default_device_type = str(device)

    @staticmethod
    def get_device_type():
        return DefaultDeviceType._default_device_type


def _infer_device_type(*args):
    """Infer non-CPU accelerator device type from ``args`` tensors."""
    device_types = []
    for arg in args:
        if isinstance(arg, jt.Var):
            dev = getattr(arg, "device", None)
            dev_type = getattr(dev, "type", str(dev).split(":")[0] if dev is not None else "cpu")
            if dev_type not in ("cpu", "meta") and dev_type not in device_types:
                device_types.append(dev_type)
    if len(device_types) == 1:
        return device_types[0]
    if len(device_types) > 1:
        import warnings
        warnings.warn(
            f"Tensor arguments, providing different devices: {device_types}. "
            f"Using {DefaultDeviceType.get_device_type()} as default.",
            UserWarning,
            stacklevel=2,
        )
    return DefaultDeviceType.get_device_type()


def _get_device_module(device="cuda"):
    """Return the device module for ``device`` (delegating to ``torch.get_device_module``)."""
    from ..context import get_install_context
    return get_install_context(jt).target_namespace.get_device_module(device)


def _get_autocast_kwargs(device="cuda"):
    """Return ``(device_autocast_kwargs, cpu_autocast_kwargs)`` matching ``torch.utils.checkpoint``."""
    from ..amp import autocast_is_enabled, autocast_configured_dtype, autocast_cache_enabled
    cache_enabled = autocast_cache_enabled()
    dev_type = str(device).split(":")[0]
    gpu_autocast_kwargs = {
        "enabled": autocast_is_enabled(dev_type),
        "dtype": autocast_configured_dtype(dev_type),
        "cache_enabled": cache_enabled,
    }
    cpu_autocast_kwargs = {
        "enabled": autocast_is_enabled("cpu"),
        "dtype": autocast_configured_dtype("cpu"),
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
    if determinism_check not in ("default", "none"):
        raise ValueError(f"unknown determinism_check: {determinism_check}")
    if debug and context_fn is not noop_context_fn:
        raise ValueError("debug=True is incompatible with a non-default context_fn")
    forward_context, _ = context_fn()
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


def _checkpoint(fn, *args, use_reentrant=None, preserve_rng_state=True,
                context_fn=None, determinism_check="default", debug=False, **kwargs):
    """Adapt Torch's reentrant checkpoint to native activation replay.

    Nested tensors and keyword arguments are supported. For the tensor replay
    subset shared by both Torch checkpoint modes, either ``use_reentrant``
    selection uses the same native rematerialization path. Custom context_fn and
    debug tracing remain separate contracts.
    """
    if context_fn is not None or debug or determinism_check != "default":
        raise NotImplementedError("checkpoint supports only default replay contexts and determinism checks")
    from ..amp import autocast, autocast_is_enabled, autocast_configured_dtype, autocast_cache_enabled
    device = "npu" if jt.flags.use_cuda and jt.compiler.has_acl else "cuda" if jt.flags.use_cuda else "cpu"
    enabled = autocast_is_enabled(device)
    dtype = autocast_configured_dtype(device)
    cache_enabled = autocast_cache_enabled()

    def replay_context():
        return autocast(device_type=device, enabled=enabled, dtype=dtype, cache_enabled=cache_enabled)

    return jt.autograd.checkpoint(fn, *args, preserve_rng_state=preserve_rng_state,
                                  context_fn=replay_context, **kwargs)


def _default_convert(value):
    return value


def _is_stateful_component(value):
    return (value is not None
            and callable(getattr(value, "state_dict", None))
            and callable(getattr(value, "load_state_dict", None)))


def _distributed_sampler(loader):
    # A supplied BatchSampler can own the distributed index sampler directly.
    sampler = getattr(getattr(loader, "batch_sampler", None), "sampler", None)
    if sampler is None:
        sampler = getattr(loader, "sampler", None)
    return sampler if isinstance(sampler, _DistributedSampler) else None


def _stateful_sampler(loader):
    # An explicit batch sampler owns the plan. It can expose its own epoch
    # state or wrap a stateful index sampler (e.g. BatchSampler).
    batches = getattr(loader, "batch_sampler", None)
    if _is_stateful_component(batches):
        return batches
    sampler = getattr(loader, "sampler", None)
    return sampler if sampler is not None else getattr(batches, "sampler", None)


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
                    raise ValueError("StatefulDataLoader cursor exceeds the available items") from None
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
                "dataset_state": (_copy_data.deepcopy(self._dataset.state_dict())
                                  if self._has_dataset_state else None),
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
        sampler = _stateful_sampler(self._loader)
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
        self._stateful_config = None

    def _is_iterable_loader(self):
        dataset = getattr(self, "dataset", None)
        if hasattr(self, "_iterable_dataset"):
            return bool(self._iterable_dataset)
        return isinstance(dataset, _IterableDataset) or not hasattr(dataset, "__len__")

    def _loader_config(self, expected=None, *, restoring=False):
        config = {key: getattr(self, key, None) for key in (
            "batch_size", "drop_last", "num_workers", "persistent_workers")}
        if not self._is_iterable_loader() and hasattr(self.dataset, "__len__"):
            config["dataset_size"] = len(self.dataset)
        if config["batch_size"] is None and not self._is_iterable_loader():
            # Unbatched and custom-batched loaders both expose batch_size=None.
            config["auto_collation"] = bool(getattr(self, "_auto_collation", False))
            if expected is not None and "auto_collation" not in expected:
                expected = dict(expected, auto_collation=config["auto_collation"])
        sampler = _distributed_sampler(self)
        if sampler is not None:
            topology = {name: getattr(sampler, name) for name in (
                "rank", "num_replicas", "seed", "shuffle", "drop_last", "epoch")}
            if restoring:
                # A legacy rank-local plan has no proof of ownership. Keep
                # accepting legacy snapshots for non-distributed loaders.
                saved = (expected or {}).get("distributed_sampler")
                if not isinstance(saved, dict) or any(
                        type(saved.get(k)) is not type(v) for k, v in topology.items()):
                    raise ValueError("Invalid or missing distributed sampler configuration")
                # Each rank restores its own epoch, never the sender's rank.
                topology["epoch"] = saved["epoch"]
            config["distributed_sampler"] = topology
        if expected is not None and expected != config:
            raise ValueError("StatefulDataLoader configuration changed since the snapshot")
        return config

    def __iter__(self):
        pending = self._stateful_pending
        config = self._loader_config(self._stateful_config if pending is not None else None)
        if self._is_iterable_loader():
            skip_items = 0
            batches_yielded = 0
            items_yielded = 0
            dataset_state = None
            if pending is not None and pending["in_epoch"]:
                batches_yielded = pending["batches_yielded"]
                items_yielded = pending["items_yielded"]
                if pending["has_dataset_state"]:
                    dataset_state = pending["dataset_state"]
                else:
                    skip_items = items_yielded
            iterator = _StatefulIterableIter(
                self,
                skip_items=skip_items,
                batches_yielded=batches_yielded,
                items_yielded=items_yielded,
                dataset_state=dataset_state,
            )
        else:
            if pending is not None and pending["in_epoch"]:
                epoch_batches = pending["epoch_batches"]
                batches_yielded = pending["batches_yielded"]
            else:
                epoch_batches = [list(batch) for batch in self.batch_sampler]
                batches_yielded = 0
            iterator = _StatefulMapIter(self, epoch_batches, batches_yielded=batches_yielded)
        self._stateful_config = config
        self._stateful_pending = None
        self._stateful_active = iterator
        self._iterator = iterator
        return iterator

    def state_dict(self):
        config = self._loader_config(self._stateful_config)
        if self._stateful_pending is not None:
            return _copy_data.deepcopy(self._stateful_pending)
        state = self._snapshot_loader()
        state["configuration"] = config
        return state

    def _snapshot_loader(self):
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
        sampler = _stateful_sampler(self)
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

    def _validate_epoch_batches(self, batches, position, active):
        if not isinstance(batches, (list, tuple)) or position > len(batches):
            raise ValueError("Invalid StatefulDataLoader batch plan or position")
        if not active:
            if batches:
                raise ValueError("An inactive loader cannot contain a batch plan")
            return
        if any(not isinstance(batch, (list, tuple)) for batch in batches):
            raise ValueError("Invalid StatefulDataLoader batch")
        # Custom samplers can legitimately use non-integral keys and ragged batches.
        sampler = getattr(self, "sampler", None)
        if type(sampler) not in (_SequentialSampler, _RandomSampler, _DistributedSampler):
            return
        size = len(self.dataset)
        width = self.batch_size or 1
        full, tail = divmod(len(sampler), width)
        if len(batches) != full + int(bool(tail) and not self.drop_last):
            raise ValueError("Invalid StatefulDataLoader batch count")
        for i, batch in enumerate(batches):
            if len(batch) != (width if i < full else tail):
                raise ValueError("Invalid StatefulDataLoader batch length")
            if any(isinstance(index, bool) or not isinstance(index, _numbers_data.Integral)
                   or not 0 <= index < size for index in batch):
                raise ValueError("Invalid StatefulDataLoader dataset index")

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict):
            raise TypeError("StatefulDataLoader.load_state_dict expects a dict, got %s"
                            % type(state_dict).__name__)
        iterable = self._is_iterable_loader()
        kind = "iterable" if iterable else "map"
        component = "dataset" if iterable else "sampler"
        payload = component + "_state"
        flag = "has_" + payload
        fields = {"version", "kind", "in_epoch", "batches_yielded", flag, payload,
                  "items_yielded" if iterable else "epoch_batches"}
        if state_dict.get("kind") != kind:
            raise ValueError("StatefulDataLoader checkpoint kind does not match the loader")
        if set(state_dict) - {"configuration"} != fields:
            raise ValueError("Invalid StatefulDataLoader checkpoint fields")
        if type(state_dict["version"]) is not int or state_dict["version"] != 1:
            raise ValueError("Unsupported StatefulDataLoader checkpoint version")
        # Older version-one checkpoints did not record loader configuration.
        if "configuration" in state_dict and not isinstance(state_dict["configuration"], dict):
            raise ValueError("Invalid StatefulDataLoader configuration")
        config = self._loader_config(state_dict.get("configuration"), restoring=True)
        active = state_dict["in_epoch"]
        if type(active) is not bool or type(state_dict[flag]) is not bool:
            raise ValueError("Invalid StatefulDataLoader checkpoint flags")
        batches = state_dict["batches_yielded"]
        if type(batches) is not int or batches < 0 or (batches and not active):
            raise ValueError("Invalid StatefulDataLoader batches_yielded")
        if iterable:
            items = state_dict["items_yielded"]
            width = config["batch_size"] or 1
            if (type(items) is not int or items < 0 or (items + width - 1) // width != batches
                    or (config["drop_last"] and items % width)):
                raise ValueError("Invalid StatefulDataLoader item count")
        else:
            self._validate_epoch_batches(state_dict["epoch_batches"], batches, active)

        target = self.dataset if iterable else _stateful_sampler(self)
        if (active or state_dict[flag]) and state_dict[flag] != _is_stateful_component(target):
            raise ValueError("Cannot restore StatefulDataLoader " + payload)
        if state_dict[payload] is not None and not state_dict[flag]:
            raise ValueError("Unexpected StatefulDataLoader " + payload)
        if active and state_dict[flag] and state_dict[payload] is None:
            raise ValueError("Missing StatefulDataLoader " + payload)

        # Do not call user restoration code or discard a live cursor on invalid metadata.
        copied = _copy_data.deepcopy(state_dict)
        if copied[payload] is not None:
            target.load_state_dict(_copy_data.deepcopy(copied[payload]))
        if "distributed_sampler" in config:
            _distributed_sampler(self).set_epoch(config["distributed_sampler"]["epoch"])
        self._stateful_config = config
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
        "CPU processes with default/spawn context, after a caller-thread first batch. "
        "Pure Python batches use threads; other Tensor batches stay serial. "
        "default_convert preserves its input; pinned memory, persistent process workers "
        "and complete Torch worker semantics are not provided",
    )
register_fidelity(
    "torch.utils.checkpoint.checkpoint", _checkpoint, Fidelity.APPROXIMATE,
    "Native first-order tensor replay with RNG and captured parameter gradients for "
    "both use_reentrant=True and use_reentrant=False. Full non-reentrant semantics, "
    "explicit context_fn, debug=True and non-default determinism_check are unsupported.",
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
        _dataloader_mod._collate_fn_t = _COLLATE_FN_T
        _dataloader_mod._DatasetKind = type("_DatasetKind", (), {"Iterable": 0, "Map": 1})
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
