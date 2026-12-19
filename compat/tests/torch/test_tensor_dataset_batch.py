"""Numeric and dispatch contracts for TensorDataset batched fetching."""

import os
import unittest
import warnings
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


_DEVICE = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]


def tensor(data, **kwargs):
    return torch.tensor(data, device=_DEVICE, **kwargs)


def values(tensor):
    return tensor.detach().clone().cpu().numpy().copy()


class TestTensorDatasetBatch(unittest.TestCase):
    @unittest.skipUnless(hasattr(torch, "_torch_compat_install_context"),
                         "native dispatch spy is Jittor-specific")
    def test_exact_tensor_dataset_uses_native_batch_fetch(self):
        from jittor.compat.torch.installers import data

        x = tensor(np.arange(12, dtype=np.float32).reshape(4, 3))
        native_getitem = torch.Tensor.getitem
        calls = []

        def observed_getitem(source, index):
            # The Torch-facing getitem re-enters the native one for its own
            # scalar slices; only the batch gather carries an index tensor.
            if hasattr(index, "shape"):
                calls.append(tuple(index.shape))
            return native_getitem(source, index)

        with mock.patch.object(torch.Tensor, "getitem", observed_getitem), \
                mock.patch.object(data, "_default_collate", wraps=data._default_collate) as collate:
            batch = next(iter(DataLoader(TensorDataset(x), batch_size=2)))
            np.testing.assert_array_equal(values(batch[0]), [[0.0, 1.0, 2.0],
                                                            [3.0, 4.0, 5.0]])
        self.assertEqual(calls, [(2,)])
        collate.assert_not_called()

    def test_reordered_duplicate_negative_indices_and_gradient(self):
        source = np.arange(24, dtype=np.float32).reshape(6, 4)
        x = tensor(source, requires_grad=True)
        ids = tensor(np.arange(6, dtype=np.int64))
        loader = DataLoader(TensorDataset(x, ids), batch_sampler=[[4, 1, 4, -1], [2]])
        expected_gradient = np.zeros_like(source)
        for indices, batch in zip(([4, 1, 4, -1], [2]), loader):
            self.assertIsInstance(batch, list)
            xb, yb = batch
            self.assertIs(type(xb), torch.Tensor)
            self.assertIs(type(yb), torch.Tensor)
            self.assertEqual(xb.device, x.device)
            self.assertEqual(yb.device, ids.device)
            np.testing.assert_array_equal(values(xb), source[indices])
            np.testing.assert_array_equal(values(yb), np.arange(6)[indices])
            self.assertEqual(yb.dtype, torch.int64)
            self.assertTrue(xb.requires_grad)
            (xb * xb).sum().backward()
            np.add.at(expected_gradient, indices, 2.0 * source[indices])
        np.testing.assert_allclose(values(x.grad), expected_gradient, rtol=1e-6, atol=1e-6)

    def test_batch_is_a_copy_and_tail_preserves_shape_dtype(self):
        source = np.arange(15, dtype=np.float32).reshape(5, 3)
        x = tensor(source)
        batches = list(DataLoader(TensorDataset(x), batch_size=2))
        self.assertEqual([tuple(batch[0].shape) for batch in batches], [(2, 3), (2, 3), (1, 3)])
        self.assertTrue(all(batch[0].dtype == torch.float32 for batch in batches))
        self.assertTrue(all(not batch[0].requires_grad for batch in batches))
        batches[0][0].fill_(-1.0)
        np.testing.assert_array_equal(values(x), source)

    def test_parameter_source_produces_frontend_tensor_batches(self):
        x = torch.nn.Parameter(tensor(np.arange(12, dtype=np.float32).reshape(4, 3)))
        batch = next(iter(DataLoader(TensorDataset(x), batch_size=2)))
        self.assertIs(type(batch[0]), torch.Tensor)
        self.assertEqual(batch[0].device, x.device)
        batch[0].sum().backward()
        np.testing.assert_array_equal(values(x.grad), [[1.0] * 3, [1.0] * 3,
                                                      [0.0] * 3, [0.0] * 3])

    def test_subclass_getitem_is_honored(self):
        class Shifted(TensorDataset):
            def __getitem__(self, index):
                return tuple(value + 100.0 for value in super().__getitem__(index))

        x = tensor(np.arange(12, dtype=np.float32).reshape(4, 3))
        batch = next(iter(DataLoader(Shifted(x), batch_size=2)))
        np.testing.assert_array_equal(values(batch[0]), np.arange(6).reshape(2, 3) + 100.0)

    def test_custom_collate_receives_original_samples(self):
        x = tensor(np.arange(12, dtype=np.float32).reshape(4, 3))
        loader = DataLoader(TensorDataset(x), batch_size=2, collate_fn=lambda samples: samples)
        batch = next(iter(loader))
        self.assertEqual(len(batch), 2)
        self.assertIsInstance(batch[0], tuple)
        np.testing.assert_array_equal(values(batch[0][0]), [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(values(batch[1][0]), [3.0, 4.0, 5.0])

    def test_noncontiguous_source_and_drop_last(self):
        source = np.arange(15, dtype=np.float32).reshape(3, 5).T
        x = tensor(source.T.copy()).permute(1, 0)
        batches = list(DataLoader(TensorDataset(x), batch_size=2, drop_last=True))
        self.assertEqual(len(batches), 2)
        for batch, indices in zip(batches, ([0, 1], [2, 3])):
            np.testing.assert_array_equal(values(batch[0]), source[indices])

    def test_invalid_sampler_indices_keep_scalar_index_errors(self):
        x = tensor(np.arange(12, dtype=np.float32).reshape(4, 3))
        for index in (4, -5):
            with self.subTest(index=index):
                loader = DataLoader(TensorDataset(x), batch_sampler=[[0, index]])
                with self.assertRaises((IndexError, RuntimeError)) as scalar_error:
                    x[index]
                with self.assertRaises(type(scalar_error.exception)):
                    next(iter(loader))

    def test_worker_fetch_preserves_order_and_tail(self):
        source = np.arange(15, dtype=np.float32).reshape(5, 3)
        x = tensor(source)
        for batch in DataLoader(TensorDataset(x), batch_size=2):
            values(batch[0])
        loader = DataLoader(TensorDataset(x), batch_size=2, num_workers=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            batches = list(loader)
        self.assertEqual([tuple(batch[0].shape) for batch in batches], [(2, 3), (2, 3), (1, 3)])
        for batch, indices in zip(batches, ([0, 1], [2, 3], [4])):
            np.testing.assert_array_equal(values(batch[0]), source[indices])

    def test_random_split_integers_fractions_generator_and_validation(self):
        from torch.utils.data import Subset, random_split
        import torch.utils.data.dataset as dataset_mod

        self.assertIs(dataset_mod.random_split, random_split)

        ds = TensorDataset(torch.arange(10))
        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        a1, b1 = random_split(ds, [7, 3], generator=g1)
        a2, b2 = random_split(ds, [7, 3], generator=g2)
        self.assertIsInstance(a1, Subset)
        self.assertIsInstance(b1, Subset)
        self.assertEqual((len(a1), len(b1)), (7, 3))
        self.assertEqual(a1.indices, a2.indices)
        self.assertEqual(b1.indices, b2.indices)
        self.assertEqual(sorted(a1.indices + b1.indices), list(range(10)))

        # Fractional lengths use floor + round-robin remainder (matches PyTorch 2.11).
        f1, f2, f3 = random_split(
            ds, [0.33, 0.33, 0.34], generator=torch.Generator().manual_seed(7)
        )
        self.assertEqual((len(f1), len(f2), len(f3)), (4, 3, 3))
        self.assertEqual(sorted(f1.indices + f2.indices + f3.indices), list(range(10)))

        # Default generator obeys torch.manual_seed.
        torch.manual_seed(99)
        s1, s2 = random_split(ds, [0.6, 0.4])
        torch.manual_seed(99)
        s1b, s2b = random_split(ds, [0.6, 0.4])
        self.assertEqual(s1.indices, s1b.indices)
        self.assertEqual(s2.indices, s2b.indices)

        # Zero-length fractional split emits a warning like PyTorch.
        small = TensorDataset(torch.arange(5))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            z1, z2 = random_split(small, [0.99, 0.01])
        self.assertEqual((len(z1), len(z2)), (5, 0))
        self.assertTrue(any("Length of split at index 1 is 0" in str(w.message) for w in caught))

        # Empty dataset & empty splits.
        empty = TensorDataset(torch.arange(0))
        e1, e2 = random_split(empty, [0, 0])
        self.assertEqual((len(e1), len(e2)), (0, 0))
        self.assertEqual(random_split(empty, []), [])

        # Validation errors matching PyTorch 2.11.
        with self.assertRaisesRegex(ValueError, "Sum of input lengths"):
            random_split(ds, [6, 3])
        with self.assertRaisesRegex(ValueError, "Sum of input lengths"):
            random_split(ds, [0.5, 0.3])
        with self.assertRaisesRegex(ValueError, "Sum of input lengths"):
            random_split(ds, [float("nan"), 1.0])
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            random_split(ds, [-0.5, 1.5])
        with self.assertRaises(TypeError):
            random_split(ds, [7.0, 3.0])
        with self.assertRaises(TypeError):
            random_split(empty, [], generator="not-a-generator")

        # Intentional Jittor safety guard: reject negative lengths instead of
        # silently slicing from the end of the permutation.
        with self.assertRaisesRegex(ValueError, "non-negative"):
            random_split(ds, [-1, 11])

    def test_dataloader_mutual_exclusion_validation(self):
        import types
        from jittor.compat.torch.installers import data as data_mod
        from torch.utils.data import IterDataPipe, IterableDataset, SequentialSampler

        class _SimpleStream(IterableDataset):
            def __iter__(self):
                return iter((1, 2, 3))

        class _SimplePipe(IterDataPipe):
            def __iter__(self):
                return iter((1, 2, 3))

        class _UnsizedMap:
            def __getitem__(self, idx):
                return idx * 10

        ds = TensorDataset(torch.arange(6))
        sampler = SequentialSampler(ds)

        with self.assertRaisesRegex(ValueError, "sampler option is mutually exclusive with shuffle"):
            DataLoader(ds, batch_size=2, shuffle=True, sampler=sampler)

        for bad_kwargs in (
            dict(batch_sampler=[[0, 1]], batch_size=2),
            dict(batch_sampler=[[0, 1]], batch_size=None),
            dict(batch_sampler=[[0, 1]], shuffle=True),
            dict(batch_sampler=[[0, 1]], sampler=sampler),
            dict(batch_sampler=[[0, 1]], drop_last=True),
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaisesRegex(ValueError, "batch_sampler option is mutually exclusive"):
                    DataLoader(ds, **bad_kwargs)

        with self.assertRaisesRegex(ValueError, "batch_size=None.*drop_last"):
            DataLoader(ds, batch_size=None, drop_last=True)

        # Valid batch_sampler clears batch_size to None like PyTorch while keeping auto-collation.
        loader = DataLoader(ds, batch_sampler=[[0, 2], [4]])
        self.assertIsNone(loader.batch_size)
        self.assertEqual([b[0].tolist() for b in loader], [[0, 2], [4]])

        # Unsized map-style dataset (__getitem__ without __len__) works with sampler/batch_sampler.
        self.assertEqual(
            [b.tolist() for b in DataLoader(_UnsizedMap(), batch_size=2, sampler=[3, 4])],
            [[30, 40]],
        )
        self.assertEqual(
            [b.tolist() for b in DataLoader(_UnsizedMap(), batch_sampler=[[3, 4]])],
            [[30, 40]],
        )

        # IterDataPipe accepts shuffle=True (matching PyTorch), whereas plain IterableDataset rejects it.
        pipe_loader = DataLoader(_SimplePipe(), batch_size=2, shuffle=True)
        self.assertEqual([b.tolist() for b in pipe_loader], [[1, 2], [3]])

        with self.assertRaisesRegex(ValueError, "IterableDataset.*shuffle"):
            DataLoader(_SimpleStream(), shuffle=True)
        with self.assertRaisesRegex(ValueError, "IterableDataset.*sampler"):
            DataLoader(_SimpleStream(), sampler=sampler)
        with self.assertRaisesRegex(ValueError, "IterableDataset.*batch_sampler"):
            DataLoader(_SimpleStream(), batch_sampler=[[0, 1]])

        # Worker SimpleNamespace configuration (mirroring dataloader_workers.ProcessPrefetch)
        # must preserve _auto_collation across regular batching, custom batch_sampler, and unbatched.
        for label, ldr, sample_indices, expected in (
            ("batched", DataLoader(ds, batch_size=2), [0, 1], [0, 1]),
            ("batch_sampler", DataLoader(ds, batch_sampler=[[0, 2], [4]]), [0, 2], [0, 2]),
            ("unbatched", DataLoader(ds, batch_size=None), [3], 3),
        ):
            with self.subTest(worker_config=label):
                worker_ns = types.SimpleNamespace(
                    dataset=ldr.dataset,
                    collate_fn=ldr.collate_fn,
                    batch_size=ldr.batch_size,
                    _auto_collation=bool(
                        getattr(ldr, "_auto_collation", ldr.batch_size is not None)
                    ),
                    drop_last=bool(getattr(ldr, "drop_last", False)),
                    _iterable_dataset=ldr._iterable_dataset,
                    num_workers=2,
                )
                fetched = data_mod._fetch_batch(worker_ns, sample_indices)
                self.assertEqual(fetched[0].tolist(), expected)


if __name__ == "__main__":
    unittest.main()
