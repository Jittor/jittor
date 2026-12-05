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


class _TorchDataset:
    @classmethod
    def __class_getitem__(cls, item):
        # torch's Dataset takes a type parameter (`class VisionDataset(Dataset[T_co])`);
        # the parameter is static typing only, so the answer is the class.
        return cls

    def __getitem__(self, i):
        raise NotImplementedError
    def __add__(self, other):
        return _ConcatDataset([self, other])


class _IterableDataset(_TorchDataset):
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


class _ConcatDataset(_TorchDataset):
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


class _Subset(_TorchDataset):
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
        if self.generator is None:
            if self.replacement:
                return iter(_random.randrange(n) for _ in range(self.num_samples))
            indices = list(range(n))
            _random.shuffle(indices)
            return iter(indices[:self.num_samples])
        if self.replacement:
            draws = _torch_ns().randint(0, n, (int(self.num_samples),),
                                        generator=self.generator)
            return iter(int(i) for i in draws.tolist())
        order = _torch_ns().randperm(n, generator=self.generator).tolist()
        return iter(int(i) for i in order[:self.num_samples])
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


class _BatchSampler(_Sampler):
    def __init__(self, sampler, batch_size, drop_last):
        self.sampler = sampler
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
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
        self.dataset = dataset
        self.batch_size = 1 if batch_size is None else int(batch_size)
        self.drop_last = bool(drop_last)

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


def _collate_tensor_fn(batch, *, collate_fn_map=None):
    from ..tensor_state import compatibility_owner
    from ..frontend import tensor_frontend
    g = compatibility_owner(jt)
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
    if isinstance(elem, jt.Var):
        return _collate_tensor_fn(batch)
    if isinstance(elem, (_np.ndarray, _np.generic)):
        values = _np.stack(batch)
        from ..types import _DEVICE_CTX_STACK
        if (_get_worker_info() is not None and not _DEVICE_CTX_STACK
                and str(g.get_default_device()) == 'cpu'
                and type(values) is _np.ndarray and values.dtype.kind in 'fiuc'
                and values.dtype.isnative and values.flags.c_contiguous
                and values.flags.writeable and hasattr(values, '__dlpack__')):
            # stack already owns a fresh CPU batch. Import that allocation
            # directly instead of copying it once more before IPC transport.
            return g.Tensor(jt.from_dlpack(values, copy=False).stop_grad())
        return g.as_tensor(values, dtype=_jittor_dtype_name(values.dtype)).requires_grad_(False)
    if isinstance(elem, bool):
        return g.as_tensor(batch, dtype=g.bool).requires_grad_(False)
    if isinstance(elem, type(0)):
        return g.as_tensor(batch, dtype=g.int64).requires_grad_(False)
    if isinstance(elem, type(0.0)):
        return g.as_tensor(batch, dtype=g.float64).requires_grad_(False)
    if isinstance(elem, (tuple, list)):
        return [_default_collate(list(items)) for items in zip(*batch)]
    if isinstance(elem, dict):
        return {key: _default_collate([d[key] for d in batch]) for key in elem}
    return batch


class _BaseDataLoaderIter:
    def __iter__(self):
        return self


class _SingleProcessDataLoaderIter(_BaseDataLoaderIter):
    def __init__(self, loader):
        self._loader = loader
        self._batch_iter = iter(loader.batch_sampler)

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
    if not loader._iterable_dataset and loader.batch_size is not None:
        fetch = getattr(loader.dataset, "__getitems__", None)
        if fetch:
            # Map-style datasets may fetch a list of samples in one call.
            # Preserve their indexing, exceptions and custom collation rather
            # than rebuilding an expensive formatter once per sample.
            return loader.collate_fn(fetch(batch_indices))
    batch = _tensor_dataset_batch(loader, batch_indices)
    if batch is not None:
        return batch
    if (not loader._iterable_dataset
            and loader.batch_size is not None
            and loader.collate_fn is _default_collate
            and getattr(loader.dataset, "_format_type", None) == "torch"
            and isinstance(batch_indices, (list, tuple)) and batch_indices):
        # A formatted ``datasets`` Dataset indexes a list of rows as one
        # column batch; asking it per row rebuilds the formatter for every
        # sample.  The result already has the collated layout, so it must not
        # be fed through default_collate again.
        try:
            columns = loader.dataset[batch_indices]
        except EXPECTED as exc:
            swallowed("torch/installers/data.py _fetch_batch: formatted batch index", exc)
        else:
            batch = _column_batch(columns, len(batch_indices))
            if batch is not None:
                return batch
    values = (batch_indices if loader._iterable_dataset else
              [loader.dataset[i] for i in batch_indices])
    return loader.collate_fn(values[0] if loader.batch_size is None else values)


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


class _MultiProcessingDataLoaderIter(_BaseDataLoaderIter):
    """Background fetching for DataLoader(num_workers>0), when it is safe.

    This class used to be ``pass``: DataLoader recorded num_workers,
    prefetch_factor, worker_init_fn and persistent_workers and then
    built a single-process iterator regardless, so every input pipeline
    silently ran serially in the training thread -- which reads as "the
    framework is slow" rather than "the flag did nothing".

    When the pipeline produces no jittor Vars, batches are prepared by
    ``num_workers`` background workers with a bounded look-ahead of
    ``prefetch_factor`` batches each, delivered strictly in order.  The
    workers are threads, not processes (see the one-time warning): datasets
    here hold jittor Vars, which do not survive a fork, and the win being
    bought -- overlapping file IO and decode with compute -- is available to
    threads.

    Contiguous detached CPU Tensor batches use isolated CPU processes with
    shared-memory transport. Only the training thread restores backend
    tensors. Other Var batches stay serial: constructing Vars on background
    threads races the executor. The first batch is made on the calling thread
    to select the mode before any worker exists.
    """

    def __init__(self, loader):
        self._loader = loader
        self._batch_iter = iter(loader.batch_sampler)
        self._num_workers = max(1, int(loader.num_workers or 0))
        prefetch = loader.prefetch_factor
        self._prefetch = max(1, int(prefetch if prefetch else 2))
        self._timeout = float(loader.timeout or 0) or None
        self._pending = _collections_data.deque()
        self._pool = None
        self._process_pool = None
        # None until the first batch decides between background and serial.
        self._serial = None
        self._base_seed = 0
        try:
            self._base_seed = int(jt.get_seed())
        except EXPECTED as exc:
            swallowed("torch/installers/data.py __init__: base_seed = int(jt.get_seed())", exc)
            self._base_seed = 0

    def _start_pool(self):
        self._pool = _futures_data.ThreadPoolExecutor(
            max_workers=self._num_workers,
            thread_name_prefix="jt-dataloader",
            initializer=_init_worker,
            initargs=(self._loader, self._base_seed))
        _stub_policy_data.degraded(
            "torch.utils.data.DataLoader(num_workers>0)",
            "batches are prefetched by %d worker THREADS rather than "
            "worker processes" % self._num_workers,
            "Datasets holding jittor Vars cannot be forked; "
            "pass num_workers=0 for strictly serial fetching.")
        self._fill()

    def _fetch(self, batch_indices):
        return _fetch_batch(self._loader, batch_indices)

    def _decide(self):
        """Make the first batch on this thread and pick the fetch mode.

        The fetch itself must not move to a worker: what decides the mode is
        whether making it built Vars, and the first place that can be observed
        is the batch it returns.
        """
        try:
            batch_indices = next(self._batch_iter)
        except StopIteration:
            self._serial = True
            raise
        batch = self._fetch(batch_indices)
        if _contains_jittor_var(batch):
            from ..dataloader_workers import ProcessPrefetch, supports_process_batch
            context = self._loader.multiprocessing_context
            method = context.get_start_method() if hasattr(context, 'get_start_method') else context
            if (not self._loader._iterable_dataset and method in (None, 'spawn')
                    and supports_process_batch(batch)):
                self._process_pool = ProcessPrefetch(self._loader, self._batch_iter, self._base_seed)
                self._serial = False
                return batch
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
            return self._fetch(next(self._batch_iter))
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


def _init_worker(loader, base_seed):
    worker_id = next(_worker_ids) % max(1, int(loader.num_workers or 1))
    _worker_state.info = _WorkerInfo(
        worker_id, int(loader.num_workers or 0),
        base_seed + worker_id, loader.dataset)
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
        self._iterable_dataset = (isinstance(dataset, _IterableDataset)
                                  or not hasattr(dataset, "__len__"))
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
                           (_default_convert if batch_size is None else _default_collate))
        self.worker_init_fn = worker_init_fn
        self.generator = generator
        if batch_sampler is not None:
            self.batch_sampler = batch_sampler
            self.sampler = None
        else:
            self.sampler = sampler if sampler is not None else (
                _IterableBatchSampler(dataset, batch_size, drop_last) if self._iterable_dataset else
                (_RandomSampler(dataset, generator=generator) if shuffle else _SequentialSampler(dataset)))
            self.batch_sampler = (_IterableBatchSampler(dataset, batch_size, drop_last) if self._iterable_dataset else
                                  (_UnbatchedSampler(self.sampler) if batch_size is None
                                  else _BatchSampler(self.sampler, batch_size, drop_last)))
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
    "Subset": _Subset, "StackDataset": _StackDataset, "Sampler": _Sampler,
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
    "native first-order reentrant activation replay with RNG and captured parameter gradients; "
    "non-reentrant and debug/context_fn variants are not implemented",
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
        for _name in ("Dataset", "IterableDataset", "TensorDataset", "ConcatDataset", "Subset", "StackDataset"):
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
