import jittor as jt
from jittor.dataset import *
from PIL import Image
import numpy as np
import unittest



class SamplerDataset(Dataset):
    def __init__(self):
        super().__init__()
        self.set_attrs(total_len=40, batch_size=1)

    def __getitem__(self, idx):
        return idx**2


class TestSampler(unittest.TestCase):
    def test_sequential_sampler(self):
        testdataset = SamplerDataset()
        seqsampler = SequentialSampler(testdataset)
        assert len(seqsampler) == 40
        for idx, batch in enumerate(seqsampler):
            assert idx == batch
        for i, data in enumerate(testdataset):
            assert data.item() == i**2

    def test_random_sampler(self):
        testdataset = SamplerDataset()
        randomsampler = RandomSampler(testdataset)
        assert len(randomsampler) == 40
        diff = 0
        for i, data in enumerate(testdataset):
            diff += data.item() == i**2
        assert diff < 10

    def test_random_sampler_num_samples_without_replacement(self):
        dataset = SamplerDataset().set_attrs(total_len=5)
        for count in (0, 3, 5, 12):
            with self.subTest(count=count):
                sampler = RandomSampler(dataset, num_samples=count)
                indices = list(sampler)
                self.assertEqual(len(indices), len(sampler))
                for start in range(0, count, 5):
                    chunk = indices[start:start + 5]
                    self.assertEqual(len(set(chunk)), len(chunk))
                    self.assertTrue(set(chunk).issubset(range(5)))
                self.assertEqual(len(list(dataset)), count)

    def test_random_sampler_with_replacement(self):
        dataset = SamplerDataset().set_attrs(total_len=5)
        sampler = RandomSampler(dataset, replacement=True, num_samples=np.int64(12))
        indices = list(sampler)
        self.assertEqual(len(indices), 12)
        self.assertEqual(len(sampler), 12)
        self.assertTrue(set(indices).issubset(range(5)))

    def test_random_sampler_empty_dataset(self):
        dataset = SamplerDataset().set_attrs(total_len=0)
        for replacement in (False, True):
            with self.subTest(replacement=replacement):
                previous = RandomSampler(dataset, replacement=replacement)
                self.assertEqual(list(previous), [])
                with self.assertRaises(ValueError):
                    RandomSampler(dataset, replacement=replacement, num_samples=1)
                self.assertIs(dataset.sampler, previous)

    def test_invalid_random_sampler_preserves_active_sampler(self):
        dataset = SamplerDataset()
        previous = SequentialSampler(dataset)
        for kwargs in (dict(num_samples=-1), dict(num_samples=1.5),
                       dict(num_samples=True), dict(replacement="false")):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RandomSampler(dataset, **kwargs)
                self.assertIs(dataset.sampler, previous)

    def test_subset_random_sampler(self):
        testdataset = SamplerDataset()
        subsetsampler = SubsetRandomSampler(testdataset, (20, 30))
        assert len(subsetsampler) == 10
        s = 0
        for i, data in enumerate(testdataset):
            s += data.item()
        s2 = 0 
        for i in range(20,30):
            s2 += i**2
        assert s == s2, (s, s2)

    def test_subset_random_sampler_includes_last_sample(self):
        dataset = SamplerDataset()
        for subset in ((0, 40), (39, 40)):
            with self.subTest(subset=subset):
                sampler = SubsetRandomSampler(dataset, subset)
                self.assertCountEqual(sampler, range(*subset))
                self.assertCountEqual((batch.item() for batch in dataset),
                                      (idx**2 for idx in range(*subset)))

    def test_invalid_subset_preserves_active_sampler(self):
        dataset = SamplerDataset()
        previous = SequentialSampler(dataset)
        for subset in ((-1, 2), (0, 41), (10, 10), (2, 1), (0, 2.5), (0,)):
            with self.subTest(subset=subset):
                with self.assertRaises(ValueError):
                    SubsetRandomSampler(dataset, subset)
                self.assertIs(dataset.sampler, previous)

    def test_batch_sampler(self):
        testdataset = SamplerDataset()
        seqforbatch = SequentialSampler(testdataset)
        batchsampler = BatchSampler(seqforbatch, 4, drop_last=False)
        assert len(batchsampler) == 10
        for batch in batchsampler:
            assert len(batch) == 4


if __name__ == "__main__":
    unittest.main()
