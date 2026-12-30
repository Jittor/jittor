"""The eager Dynamo timer records seconds without invoking a compiler."""

import unittest


class TestDynamoTiming(unittest.TestCase):
    def test_timing_tracks_normal_and_exceptional_exits(self):
        from torch._dynamo.utils import compilation_time_metrics, dynamo_timed
        key = "eager_import_context"
        before = len(compilation_time_metrics[key])
        with dynamo_timed(key):
            pass
        with self.assertRaisesRegex(ValueError, "unchanged"):
            with dynamo_timed(key, metadata={}):
                raise ValueError("unchanged")
        self.assertEqual(len(compilation_time_metrics[key]), before + 2)
        self.assertTrue(all(v >= 0 for v in compilation_time_metrics[key][-2:]))

    def test_nested_and_decorated_entries_are_distinct(self):
        from torch._dynamo.utils import compilation_time_metrics, dynamo_timed

        key = "nested_eager_context"
        timer = dynamo_timed(key)
        before = len(compilation_time_metrics[key])

        @timer
        def run():
            with timer as active:
                self.assertIs(active, timer)
                return 42

        with timer:
            self.assertEqual(run(), 42)
        samples = compilation_time_metrics[key][before:]
        self.assertEqual(len(samples), 3)
        self.assertGreaterEqual(samples[2], samples[1])
        self.assertGreaterEqual(samples[1], samples[0])
