"""StatefulDataLoader checkpoint/resume tests across iterable, map, and CUDA workloads."""
import pickle
import unittest

import numpy as np
import jittor as jt
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from jittor._runtime.fallback import forbid_backend_fallbacks


class _StatefulRangeIterable(torch.utils.data.IterableDataset):
    def __init__(self, total):
        self.total = int(total)
        self._position = 0

    def state_dict(self):
        return {"position": int(self._position)}

    def load_state_dict(self, state_dict):
        self._position = int(state_dict["position"])

    def __iter__(self):
        pos = self._position
        while pos < self.total:
            self._position = pos + 1
            yield {"data": np.int64(pos)}
            pos += 1


class _StatelessRangeIterable(torch.utils.data.IterableDataset):
    def __init__(self, total):
        self.total = int(total)

    def __iter__(self):
        for idx in range(self.total):
            yield {"data": np.int64(idx)}


class TestStatefulDataLoader(unittest.TestCase):
    def test_stateful_iterable_checkpoint_and_double_resume(self):
        ds1 = _StatefulRangeIterable(64)
        loader1 = StatefulDataLoader(ds1, batch_size=8, num_workers=0)
        it1 = iter(loader1)
        consumed = torch.cat([next(it1)["data"] for _ in range(3)])
        np.testing.assert_array_equal(consumed.numpy(), np.arange(24, dtype=np.int64))

        snap1 = pickle.dumps(loader1.state_dict(), protocol=5)
        future1 = torch.cat([batch["data"] for batch in it1])
        np.testing.assert_array_equal(future1.numpy(), np.arange(24, 64, dtype=np.int64))

        # Resume in a brand-new loader/dataset instance
        ds2 = _StatefulRangeIterable(64)
        loader2 = StatefulDataLoader(ds2, batch_size=8, num_workers=0)
        loader2.load_state_dict(pickle.loads(snap1))
        it2 = iter(loader2)
        mid = torch.cat([next(it2)["data"] for _ in range(2)])
        np.testing.assert_array_equal(mid.numpy(), np.arange(24, 40, dtype=np.int64))

        # Second checkpoint taken partway through the resumed epoch
        snap2 = pickle.dumps(loader2.state_dict(), protocol=5)
        tail2 = torch.cat([batch["data"] for batch in it2])
        np.testing.assert_array_equal(tail2.numpy(), np.arange(40, 64, dtype=np.int64))

        ds3 = _StatefulRangeIterable(64)
        loader3 = StatefulDataLoader(ds3, batch_size=8, num_workers=0)
        loader3.load_state_dict(pickle.loads(snap2))
        tail3 = torch.cat([batch["data"] for batch in loader3])
        np.testing.assert_array_equal(tail3.numpy(), np.arange(40, 64, dtype=np.int64))

    def test_stateless_iterable_resume_skips_consumed_items(self):
        loader1 = StatefulDataLoader(_StatelessRangeIterable(20), batch_size=4, num_workers=0)
        it1 = iter(loader1)
        first = torch.cat([next(it1)["data"] for _ in range(2)])
        np.testing.assert_array_equal(first.numpy(), np.arange(8, dtype=np.int64))
        snap = pickle.dumps(loader1.state_dict(), protocol=5)

        loader2 = StatefulDataLoader(_StatelessRangeIterable(20), batch_size=4, num_workers=0)
        loader2.load_state_dict(pickle.loads(snap))
        rest = torch.cat([batch["data"] for batch in loader2])
        np.testing.assert_array_equal(rest.numpy(), np.arange(8, 20, dtype=np.int64))

    def test_map_style_shuffled_checkpoint_and_resume(self):
        ds = torch.utils.data.TensorDataset(torch.arange(24, dtype=torch.int64))
        gen = torch.Generator()
        gen.manual_seed(1234)
        loader1 = StatefulDataLoader(ds, batch_size=4, shuffle=True, generator=gen, num_workers=0)
        it1 = iter(loader1)
        head = [next(it1)[0].numpy() for _ in range(2)]
        snap = pickle.dumps(loader1.state_dict(), protocol=5)
        tail1 = [batch[0].numpy() for batch in it1]

        loader2 = StatefulDataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
        loader2.load_state_dict(pickle.loads(snap))
        tail2 = [batch[0].numpy() for batch in loader2]

        self.assertEqual(len(tail1), 4)
        self.assertEqual(len(tail2), 4)
        for a, b in zip(tail1, tail2):
            np.testing.assert_array_equal(a, b)
        combined = np.concatenate(head + tail2)
        np.testing.assert_array_equal(np.sort(combined), np.arange(24, dtype=np.int64))

    def test_validation_rejects_malformed_or_mismatched_state(self):
        map_loader = StatefulDataLoader(torch.utils.data.TensorDataset(torch.arange(8)), batch_size=2)
        iter_loader = StatefulDataLoader(_StatelessRangeIterable(8), batch_size=2)
        with self.assertRaises(TypeError):
            map_loader.load_state_dict([])
        with self.assertRaises(ValueError):
            map_loader.load_state_dict({})
        with self.assertRaises(ValueError):
            map_loader.load_state_dict(iter_loader.state_dict())
        with self.assertRaises(ValueError):
            StatefulDataLoader(torch.utils.data.TensorDataset(torch.arange(4)), snapshot_every_n_steps=0)

    @unittest.skipUnless(jt.has_cuda, "requires a real CUDA device")
    def test_stateful_iterable_resume_on_cuda_zero_fallback(self):
        class _CudaStream(torch.utils.data.IterableDataset):
            def __init__(self, n):
                self.n = n
                self._pos = 0

            def state_dict(self):
                return {"pos": self._pos}

            def load_state_dict(self, sd):
                self._pos = int(sd["pos"])

            def __iter__(self):
                pos = self._pos
                while pos < self.n:
                    self._pos = pos + 1
                    yield torch.tensor([float(pos)], device="cuda")
                    pos += 1

        before = jt.core.backend_fallback_count()
        with jt.runtime.scope(use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
            loader1 = StatefulDataLoader(_CudaStream(12), batch_size=3, num_workers=0)
            it1 = iter(loader1)
            b0 = next(it1)
            self.assertEqual(b0.device.type, "cuda")
            np.testing.assert_array_equal(b0.cpu().numpy(), [[0.0], [1.0], [2.0]])
            snap = pickle.dumps(loader1.state_dict(), protocol=5)

            loader2 = StatefulDataLoader(_CudaStream(12), batch_size=3, num_workers=0)
            loader2.load_state_dict(pickle.loads(snap))
            rem = list(loader2)
            self.assertEqual(len(rem), 3)
            self.assertTrue(all(batch.device.type == "cuda" for batch in rem))
            rest = torch.cat(rem, dim=0)
            np.testing.assert_array_equal(
                rest.cpu().numpy(),
                np.arange(3, 12, dtype=np.float32).reshape(-1, 1),
            )
        self.assertEqual(jt.core.backend_fallback_count() - before, 0)


if __name__ == "__main__":
    unittest.main()
