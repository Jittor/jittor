# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Hao-Yang Peng
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
from numbers import Integral as _Integral

import jittor as jt
from .dataset import Dataset
import numpy as np
from PIL import Image


class Sampler():
    def __init__(self, dataset):
        self.dataset = dataset
        # MUST set sampler here
        dataset.sampler = self

    def __iter__(self):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


class SequentialSampler(Sampler):
    def __init__(self, dataset):
        # MUST set sampler here
        dataset.sampler = self
        self.dataset = dataset

    def __iter__(self):
        return iter(range(self.dataset.__real_len__() if hasattr(self.dataset,"__real_len__") else self.dataset.__len__()))

    def __len__(self):
        return self.dataset.__real_len__() if hasattr(self.dataset,"__real_len__") else self.dataset.__len__()


def _dataset_size(dataset):
    return dataset.__real_len__() if hasattr(dataset, "__real_len__") else len(dataset)


def _is_integer(value):
    return isinstance(value, _Integral) and not isinstance(value, bool)


class RandomSampler(Sampler):
    def __init__(self, dataset, replacement=False, num_samples=None):
        if not isinstance(replacement, (bool, np.bool_)):
            raise ValueError("replacement must be a boolean")
        if num_samples is not None:
            if not _is_integer(num_samples) or num_samples < 0:
                raise ValueError("num_samples must be a non-negative integer")
            num_samples = int(num_samples)
            if num_samples and _dataset_size(dataset) == 0:
                raise ValueError("cannot sample from an empty dataset")
        super().__init__(dataset)
        self.rep = replacement
        self._num_samples = num_samples
        self._shuffle_rng = np.random.default_rng(1)

    @property
    def num_samples(self):
        if self._num_samples is None:
            return _dataset_size(self.dataset)
        return self._num_samples

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        n = _dataset_size(self.dataset)
        count = n if self._num_samples is None else self._num_samples
        if count == 0:
            return
        if n == 0:
            raise ValueError("cannot sample from an empty dataset")
        if self.rep:
            yield from self._shuffle_rng.integers(0, n, size=count, dtype=np.int64).tolist()
            return
        # Each complete pass visits every sample once, in a fresh random order.
        passes, remainder = divmod(count, n)
        for _ in range(passes):
            yield from self._shuffle_rng.permutation(n).tolist()
        if remainder:
            yield from self._shuffle_rng.permutation(n)[:remainder].tolist()


class SkipFirstBatchesSampler(Sampler):
    def __init__(self, sampler, num_skip_batches):
        # MUST set sampler here
        sampler.dataset.sampler = self
        self.sampler = sampler
        self.num_skip_batches = num_skip_batches

    def __len__(self):
        return len(self.sampler) - self.num_skip_batches

    def __iter__(self):
        return iter(list(iter(self.sampler))[self.num_skip_batches:])


class SubsetRandomSampler(Sampler):
    def __init__(self, dataset, indice):
        '''
        testdataset = TestSamplerDataset()
        subsetsampler = SubsetRandomSampler(testdataset, (20, 30))

        for i, data in enumerate(testdataset):
            # data between 20 ~ 29
            ......
            
        '''
        dlen = _dataset_size(dataset)
        if (len(indice) != 2 or not all(_is_integer(i) for i in indice)
                or not 0 <= indice[0] < indice[1] <= dlen):
            raise ValueError(
                "SubsetRandomSampler: indice must be a non-empty range within dataset length {}".format(
                    dlen
                )
            )
        super().__init__(dataset)
        self.indices = (int(indice[0]), int(indice[1]))

    def __iter__(self):
        return (int(i) + self.indices[0] for i in np.random.permutation(self.indices[1] - self.indices[0]))

    def __len__(self):
        return self.indices[1] - self.indices[0]


class BatchSampler(Sampler):
    def __init__(self, sampler, batch_size, drop_last):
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
        if len(batch) > 0 and not self.drop_last:
            yield batch

    def __len__(self):
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        else:
            return (len(self.sampler) + self.batch_size - 1) // self.batch_size
