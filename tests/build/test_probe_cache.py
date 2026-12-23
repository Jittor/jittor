"""Toolchain probes must be answered from disk, not by starting processes.

A warm ``import jittor`` used to run ``g++ --version``, ``git branch``,
``python3-config`` twice, ``nvcc --version`` six times, ``gdb --version``,
``mpicc --showme`` three times and a whole second interpreter to read the
GPUs' compute capabilities -- every time, in every process, including every
DataLoader worker and every gate subprocess.
"""

from contextlib import ExitStack
import json
import os
import tempfile
import time
import unittest
from unittest import mock

import jittor_utils as jit_utils
from jittor_utils import probe

from _helpers.child_process import run_python_child


class TestProbeCache(unittest.TestCase):

    def setUp(self):
        # A second worker can be checking a real warm import while these
        # tests change tool stamps or deliberately truncate the cache.
        resources = ExitStack()
        self.addCleanup(resources.close)
        folder = resources.enter_context(tempfile.TemporaryDirectory())
        path = os.path.join(folder, "probe.json")
        resources.enter_context(mock.patch.object(probe, "cache_file", lambda: path))
        resources.enter_context(mock.patch.object(probe, "_entries", None))
        resources.enter_context(mock.patch.object(probe, "MISSES", 0))
        self.calls = []

    def _compute(self, value):
        def run():
            self.calls.append(value)
            return value
        return run

    def test_answer_is_reused_until_the_tool_changes(self):
        with tempfile.TemporaryDirectory() as d:
            tool = os.path.join(d, "tool")
            with open(tool, "w") as f:
                f.write("v1")
            key = "test:" + tool
            self.assertEqual(probe.cached(key, [tool], self._compute("a")), "a")
            self.assertEqual(probe.cached(key, [tool], self._compute("b")), "a")
            self.assertEqual(self.calls, ["a"], "the second call re-probed")

            # Same size, different content: mtime is what moves.
            time.sleep(0.01)
            with open(tool, "w") as f:
                f.write("v2")
            self.assertEqual(probe.cached(key, [tool], self._compute("c")), "c")

    def test_a_tool_that_cannot_report_a_version_is_remembered_as_failing(self):
        """A broken tool on PATH must not be re-run on every import."""
        with tempfile.TemporaryDirectory() as d:
            tool = os.path.join(d, "broken-tool")
            with open(tool, "w") as f:
                f.write("#!/bin/sh\nexit 1\n")
            os.chmod(tool, 0o755)
            before = probe.MISSES
            with self.assertRaises(RuntimeError):
                jit_utils.get_version(tool)
            self.assertEqual(probe.MISSES, before + 1)
            with self.assertRaises(RuntimeError):
                jit_utils.get_version(tool)
            self.assertEqual(probe.MISSES, before + 1, "the failure was probed again")
            # Repairing the tool changes its file, and that is what re-probes.
            time.sleep(0.01)
            with open(tool, "w") as f:
                f.write("#!/bin/sh\necho 'tool 1.2.3'\n")
            self.assertEqual(jit_utils.get_version(tool), "(1.2.3)")
            self.assertEqual(probe.MISSES, before + 2)

    def test_a_missing_tool_is_a_state_of_its_own(self):
        with tempfile.TemporaryDirectory() as d:
            tool = os.path.join(d, "later")
            key = "test-missing:" + tool
            self.assertEqual(probe.cached(key, [tool], self._compute("no")), "no")
            with open(tool, "w") as f:
                f.write("now here")
            self.assertEqual(probe.cached(key, [tool], self._compute("yes")), "yes")

    def test_extra_key_invalidates(self):
        key = "test-extra"
        self.assertEqual(probe.cached(key, [], self._compute("d1"), extra="r1"), "d1")
        self.assertEqual(probe.cached(key, [], self._compute("d2"), extra="r2"), "d2")

    def test_the_cache_survives_a_damaged_file(self):
        """A truncated probe.json must not stop the process from starting."""
        with open(probe.cache_file(), "w") as f:
            f.write("{not json")
        self.assertEqual(probe.cached("test-damaged", [], self._compute("ok")), "ok")
        with open(probe.cache_file()) as f:
            self.assertEqual(json.load(f)["entries"]["test-damaged"]["value"], "ok")


class TestWarmImportRunsNoProbes(unittest.TestCase):
    """The acceptance criterion: a warm import spawns no probe subprocess."""

    def _import_and_report(self):
        script = ("import jittor;"
                  "from jittor_utils import probe;"
                  "print('MISSES', probe.MISSES)")
        out = run_python_child(["-c", script], text=False)
        assert out.returncode == 0, out.stderr.decode()[-4000:]
        for line in out.stdout.decode().splitlines():
            if line.startswith("MISSES "):
                return int(line.split()[1])
        raise AssertionError("child did not report: " + out.stdout.decode()[-2000:])

    def test_second_import_probes_nothing(self):
        probe.forget()
        first = self._import_and_report()
        self.assertGreater(first, 0, "nothing was probed even from an empty cache")
        self.assertEqual(self._import_and_report(), 0,
                         "a warm import is still starting probe subprocesses")


if __name__ == "__main__":
    unittest.main()
