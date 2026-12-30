"""StatefulDataLoader checkpoint/resume tests across iterable, map, and CUDA workloads."""
import copy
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

    def test_restore_validates_config_and_preserves_legacy_snapshots(self):
        dataset = list(range(5))
        loader = StatefulDataLoader(dataset, batch_size=2, collate_fn=list)
        original = loader.state_dict()
        for target in (
            StatefulDataLoader(dataset[:-1], batch_size=2),
            StatefulDataLoader(dataset, batch_size=3),
            StatefulDataLoader(dataset, batch_size=2, drop_last=True),
            StatefulDataLoader(dataset, batch_size=2, persistent_workers=True),
        ):
            with self.assertRaisesRegex(ValueError, "configuration"):
                target.load_state_dict(original)
        self.assertEqual(next(iter(loader)), [0, 1])
        legacy = loader.state_dict()
        del legacy["configuration"]
        resumed = StatefulDataLoader(dataset, batch_size=2, collate_fn=list)
        resumed.load_state_dict(legacy)
        self.assertEqual(resumed.state_dict(), legacy)
        self.assertEqual(list(resumed), [[2, 3], [4]])
        dataset.pop()
        with self.assertRaisesRegex(ValueError, "configuration"):
            loader.state_dict()

    def test_distributed_sampler_snapshot_restores_epoch_and_rejects_foreign_plans(self):
        dataset = list(range(12))

        def loader(**changes):
            options = dict(rank=0, num_replicas=2, shuffle=False, seed=17, drop_last=False)
            sampler = torch.utils.data.DistributedSampler(dataset, **dict(options, **changes))
            return StatefulDataLoader(dataset, sampler=sampler, batch_size=2, collate_fn=list)

        source = loader()
        source.sampler.set_epoch(4)
        iterator = iter(source)
        self.assertEqual(next(iterator), [0, 2])
        state = source.state_dict()
        for changed in (dict(rank=1), dict(num_replicas=3), dict(seed=19),
                        dict(shuffle=True), dict(drop_last=True)):
            with self.subTest(changed=changed):
                other = loader(**changed)
                other.sampler.set_epoch(9)
                live = iter(other)
                next(live)
                before = other.state_dict()
                with self.assertRaisesRegex(ValueError, "sampler|configuration"):
                    other.load_state_dict(state)
                self.assertEqual(other.state_dict(), before)
                self.assertEqual(other.sampler.epoch, 9)
        resumed = loader()
        resumed.load_state_dict(state)
        self.assertEqual(resumed.sampler.epoch, 4)
        self.assertEqual(list(resumed), [[4, 6], [8, 10]])
        self.assertEqual(list(iterator), [[4, 6], [8, 10]])

    def test_distributed_sampler_resume_retains_shuffle_epoch(self):
        dataset = list(range(16))

        def make(world_size=2):
            sampler = torch.utils.data.DistributedSampler(dataset, rank=1, num_replicas=world_size,
                                                          shuffle=True, seed=42)
            return StatefulDataLoader(dataset, sampler=sampler, batch_size=2, collate_fn=list)

        original, resumed = make(), make()
        original.sampler.set_epoch(7)
        iterator = iter(original)
        next(iterator)
        state = original.state_dict()
        resumed.load_state_dict(state)
        self.assertEqual(resumed.sampler.epoch, 7)
        self.assertEqual(list(resumed), list(iterator))
        self.assertEqual(list(resumed), list(original))

        # Both worlds yield four indices per rank. Batch counts and index
        # bounds alone cannot detect an unrelated partition.
        source, other = make(4), make(5)
        self.assertEqual(len(source.sampler), len(other.sampler))
        next(iter(source))
        with self.assertRaisesRegex(ValueError, "configuration"):
            other.load_state_dict(source.state_dict())

    def test_wrapped_distributed_sampler_requires_typed_rank_metadata(self):
        dataset = list(range(8))

        def make(rank):
            sampler = torch.utils.data.DistributedSampler(dataset, rank=rank, num_replicas=2,
                                                          shuffle=False)
            batches = torch.utils.data.BatchSampler(sampler, batch_size=2, drop_last=False)
            return StatefulDataLoader(dataset, batch_sampler=batches, collate_fn=list)

        original, resumed = make(0), make(1)
        self.assertEqual(next(iter(original)), [0, 2])
        state = original.state_dict()
        with self.assertRaisesRegex(ValueError, "configuration"):
            resumed.load_state_dict(state)
        target = make(0)
        for field in ("rank", "epoch"):
            bad = copy.deepcopy(state)
            bad["configuration"]["distributed_sampler"][field] = False
            with self.assertRaisesRegex(ValueError, "configuration"):
                target.load_state_dict(bad)
        legacy = copy.deepcopy(state)
        del legacy["configuration"]["distributed_sampler"]
        with self.assertRaisesRegex(ValueError, "configuration"):
            target.load_state_dict(legacy)
        del legacy["configuration"]
        with self.assertRaisesRegex(ValueError, "configuration"):
            target.load_state_dict(legacy)
        target.load_state_dict(state)
        self.assertEqual(list(target), [[4, 6]])

    def test_invalid_batch_plan_does_not_replace_pending_resume(self):
        loader = StatefulDataLoader(list(range(4)), batch_size=2, collate_fn=list)
        next(iter(loader))
        original = loader.state_dict()
        loader.load_state_dict(original)
        for key, value in (
            ("version", True), ("version", 2), ("in_epoch", 1),
            ("batches_yielded", True), ("batches_yielded", 1.5),
            ("batches_yielded", -1), ("batches_yielded", 3),
            ("epoch_batches", [[0, 1]]), ("epoch_batches", [[0], [2, 3]]),
            ("epoch_batches", [[0, 1], [2, 4]]), ("workers", [{"seed": 1}]),
            ("sampler_state", {"cursor": 1}),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                loader.load_state_dict({**original, key: value})
            self.assertEqual(loader.state_dict(), original)
        with self.assertRaisesRegex(ValueError, "sampler_state"):
            loader.load_state_dict({**original, "has_sampler_state": True, "sampler_state": {}})
        self.assertEqual(list(loader), [[2, 3]])

    def test_invalid_item_count_does_not_advance_dataset_or_iterator(self):
        dataset = _StatefulRangeIterable(5)
        loader = StatefulDataLoader(dataset, batch_size=2, collate_fn=list)
        iterator = iter(loader)
        next(iterator)
        original = loader.state_dict()
        for changes in (
            {"items_yielded": True}, {"items_yielded": 3, "dataset_state": {"position": 5}},
            {"items_yielded": -1}, {"has_dataset_state": False}, {"dataset_state": None},
            {"has_dataset_state": False, "dataset_state": None}, {"in_epoch": False},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                loader.load_state_dict({**original, **changes})
            self.assertEqual(loader.state_dict(), original)
            self.assertEqual(dataset.state_dict(), {"position": 2})
        self.assertEqual([row["data"] for row in next(iterator)], [2, 3])

    def test_custom_sampler_can_resume_non_integer_keys(self):
        dataset = {"a": 7, "b": 8}
        loader = StatefulDataLoader(dataset, batch_sampler=[["b", "b"], ["a"]], collate_fn=list)
        self.assertEqual(next(iter(loader)), [8, 8])
        loader.load_state_dict(loader.state_dict())
        self.assertEqual(list(loader), [[7]])

    def test_custom_batch_sampler_resumes_the_following_epoch(self):
        class Batches:
            def __init__(self):
                self.epoch = 0

            def __iter__(self):
                first, last = ("a", "b") if self.epoch % 2 == 0 else ("b", "a")
                self.epoch += 1
                yield [first, first]
                yield [last]

            def state_dict(self):
                return {"epoch": self.epoch}

            def load_state_dict(self, state):
                self.epoch = state["epoch"]

        data = {"a": 7, "b": 8}
        source = StatefulDataLoader(data, batch_sampler=Batches(), collate_fn=list)
        self.assertEqual(next(iter(source)), [7, 7])
        saved = source.state_dict()
        target = StatefulDataLoader(data, batch_sampler=Batches(), collate_fn=list)
        target.load_state_dict(saved)
        self.assertEqual(list(iter(target)), [[8]])
        self.assertEqual(list(iter(target)), [[8, 8], [7]])
        with self.assertRaisesRegex(ValueError, "sampler_state"):
            StatefulDataLoader(data, batch_sampler=[["a"], ["b"]]).load_state_dict(saved)

    def test_custom_batches_are_distinct_from_unbatched_samples(self):
        source = StatefulDataLoader([1, 2], batch_sampler=[[0], [1]], collate_fn=list)
        self.assertEqual(next(iter(source)), [1])
        saved = source.state_dict()
        with self.assertRaisesRegex(ValueError, "configuration"):
            StatefulDataLoader([1, 2], batch_size=None).load_state_dict(saved)
        del saved["configuration"]["auto_collation"]
        source.load_state_dict(saved)
        self.assertEqual(list(iter(source)), [[2]])

    def test_exhausted_iterable_keeps_its_own_position_after_drop_last(self):
        source = StatefulDataLoader(_StatefulRangeIterable(3), batch_size=2, drop_last=True, collate_fn=list)
        self.assertEqual([row["data"] for batch in source for row in batch], [0, 1])
        target = StatefulDataLoader(_StatefulRangeIterable(3), batch_size=2, drop_last=True, collate_fn=list)
        target.load_state_dict(source.state_dict())
        self.assertEqual(target.dataset.state_dict(), {"position": 3})
        self.assertEqual(list(iter(target)), [])

    def test_stateless_replay_rejects_an_unreachable_cursor(self):
        source = StatefulDataLoader(_StatelessRangeIterable(3), batch_size=2, collate_fn=list)
        next(iter(source))
        saved = source.state_dict()
        target = StatefulDataLoader(_StatelessRangeIterable(1), batch_size=2, collate_fn=list)
        target.load_state_dict(saved)
        with self.assertRaisesRegex(ValueError, "cursor"):
            iter(target)
        self.assertEqual(target.state_dict(), saved)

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
