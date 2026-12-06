# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
#
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""jittor.distributed.launch: failure propagation and one shared JIT cache (8.10).

No GPU and no jittor import in the ranks -- the launcher's own behaviour is
what is under test, so the ranks here are three-line python programs. That is
deliberate: the defect below is entirely in how the launcher waits, and a test
that needed N cards would never run.

The defect: the launcher waited on its ranks **in rank order**
(``for rank, (p, logf) in enumerate(procs): p.wait()``), with the kill only in
a ``finally``. So when rank 3 crashed, the launcher was still blocked on
rank 0 -- and rank 0 was in all likelihood hung *because* rank 3 had died, in
the collective it would now wait for forever. The job never ended, no rank
reported anything, and the launcher printed nothing until someone killed it by
hand. Every extra rank makes this more likely, which is the wrong direction.
"""
import ast
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

import pytest

from _helpers.child_process import DEFAULT_TIMEOUT, PYTHON, run_python_child

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LAUNCH = _REPO_ROOT / "python" / "jittor" / "distributed" / "launch.py"

# Rank 1 fails immediately; every other rank would otherwise outlive the test.
# `flush` before sleeping so the "started" marker is on disk when we look.
_RANK_0_SLEEPS = """
import os, sys, time
rank = int(os.environ["JT_NCCL_RANK"])
print("rank %d up" % rank, flush=True)
print("rank_start_monotonic_ns=%d" % time.monotonic_ns(), flush=True)
if rank == 1:
    sys.exit(7)
time.sleep(600)
"""

_PRINT_TORCH_ENV = """
import os
print("env=" + ",".join(os.environ.get(k, "-") for k in
      ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")), flush=True)
"""

# The store env:// rendezvous a Torch-style `init_process_group()` performs:
# with WORLD_SIZE > 1 it needs MASTER_ADDR/MASTER_PORT, and every rank must
# reach rank 0's store. `store.py` is loaded straight off disk: importing
# jittor in a rank would start NCCL, which needs a GPU per rank.
_ENV_RENDEZVOUS = """
import importlib.util
spec = importlib.util.spec_from_file_location("store", STORE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
store, rank, world = next(module.rendezvous("env://"))
store.set("rank%d" % rank, str(rank))
store.wait(["rank%d" % r for r in range(world)])
# The master owns the TCP server. It must stay alive until every client has
# received its final wait response; observing all keys is not that guarantee.
# arrive() flushes its reply before publishing the completion marker.
if rank == 0:
    store.wait(["client_done/%d" % r for r in range(1, world)])
else:
    store.arrive("client_done/%d" % rank)
print("rendezvous %d/%d" % (rank, world), flush=True)
"""

_PRINT_CACHE_NAME = """
import os
print("cache_name=%r" % os.environ.get("cache_name"), flush=True)
"""

_PRINT_TORCHRUN_RANKS = """
import os
keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "JT_NCCL_RANK", "JT_NCCL_LOCAL_RANK", "JT_NCCL_WORLD_SIZE")
print("ranks=" + repr({k: os.environ.get(k) for k in keys}), flush=True)
"""


def _launch(nproc, code, logdir, timeout, *, env=None):
    # Through _helpers.child_process: the launcher itself imports jittor (for
    # the peer-access probe) and passes its environment down to every rank, so
    # an unpinned PYTHONPATH here would put another checkout in all of them.
    # The ranks need no GPU, and --backend nccl keeps _detect_backend (which
    # also imports jittor) out of the picture.
    start = time.time()
    monotonic_start = time.monotonic_ns()
    done = run_python_child(
        [os.fspath(_LAUNCH), "-n", str(nproc), "--backend", "nccl",
         "--logdir", logdir, "--", PYTHON, "-c", code],
        cwd=_REPO_ROOT, merge_stderr=True, timeout=timeout, env=env)
    elapsed = time.time() - start
    monotonic_end = time.monotonic_ns()
    # Diagnostic only: the original elapsed value and all assertions remain.
    rank_starts = {}
    for rank in range(nproc):
        log = Path(logdir, "rank%d.log" % rank)
        if log.is_file():
            for line in log.read_text().splitlines():
                if line.startswith("rank_start_monotonic_ns="):
                    rank_starts[str(rank)] = int(line.split("=", 1)[1])
    diagnostic = {
        "elapsed_seconds": elapsed,
        "monotonic_start_ns": monotonic_start,
        "monotonic_end_ns": monotonic_end,
        "rank_start_monotonic_ns": rank_starts,
        "returncode": done.returncode,
    }
    # pytest retains this captured output on failure, after TemporaryDirectory
    # cleanup. Do not truncate the import/lock messages to the last 3000 bytes.
    print("launcher timing: " + json.dumps(diagnostic, sort_keys=True))
    if done.returncode not in (0, 7) or elapsed >= 60:
        print("launcher complete output:\n" + done.stdout)
    return done, elapsed


# Keep one class fixture under loadgroup. The private warm cache isolates
# launcher timing from unrelated tests; cold compilation is explicit setup.
@pytest.mark.xdist_group(name="launch_failure_propagation")
class TestLaunchFailurePropagation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._launch_cache = tempfile.TemporaryDirectory(prefix="jittor-launch-")
        cls._launch_env = {
            "JITTOR_HOME": os.fspath(Path(cls._launch_cache.name, "home")),
            "JITTOR_SHARED_CACHE": "",
        }
        try:
            # Real backend/device discovery and peer-access probe, unchanged.
            done, _ = _launch(
                1, "pass", os.fspath(Path(cls._launch_cache.name, "warmup")),
                timeout=DEFAULT_TIMEOUT, env=cls._launch_env)
            if done.returncode != 0:
                raise AssertionError("launcher cache warmup failed:\n" + done.stdout)
        except BaseException:
            # The child helper reaps on return and kills the owned process
            # group before raising on timeout/interruption.
            cls._launch_cache.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        try:
            # Calls are synchronous: launcher main stops/reaps ranks, then
            # run_python_child drains/reaps the launcher before returning.
            cls._launch_cache.cleanup()
        finally:
            super().tearDownClass()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_one_failing_rank_ends_the_job(self):
        """Rank 1 exits 7 while rank 0 sleeps for ten minutes.

        The launcher must come back in seconds with rc 7, not in ten minutes.
        Before 8.10 it blocked on rank 0 first, so this hung until the harness
        gave up -- which is why the subprocess timeout here is 120s and not the
        600s rank 0 would otherwise take.
        """
        done, elapsed = _launch(4, _RANK_0_SLEEPS, self.tmp.name, timeout=120, env=self._launch_env)
        self.assertEqual(done.returncode, 7, done.stdout[-3000:])
        self.assertLess(elapsed, 60,
                        "launcher took %.0fs: it is still waiting in rank "
                        "order:\n%s" % (elapsed, done.stdout[-3000:]))
        # It says which rank failed, and points at that rank's log rather than
        # leaving the operator to guess among N of them.
        self.assertIn("rank 1", done.stdout)
        self.assertIn("rank1.log", done.stdout)
        # The sleeping ranks are gone too: _stop_all waits for them before the
        # launcher returns, so "came back in seconds" also means "did not leave
        # three ten-minute sleepers behind".

    def test_rendezvous_files_are_cleaned_up(self):
        """No rootinfo and no watchdog heartbeats left in the log directory.

        A heartbeat left behind by a killed rank would make the next job
        started on the same path see a peer that is not there.
        """
        Path(self.tmp.name).mkdir(exist_ok=True)
        _launch(2, _RANK_0_SLEEPS, self.tmp.name, timeout=120, env=self._launch_env)
        left = sorted(p for p in os.listdir(self.tmp.name)
                      if "rootinfo" in p or ".hb" in p)
        self.assertEqual(left, [], "left behind: %s" % left)

    def test_all_ranks_share_one_jit_cache(self):
        """The launcher must not give each rank a cache of its own.

        It used to set ``cache_name=<backend><rank>``, so an N-card job
        compiled the same kernels N times into N directories: minutes and
        gigabytes per extra card, for nothing. One cache is what the mpirun
        path has always used; jittor.lock serializes the builds.
        """
        done, _ = _launch(3, _PRINT_CACHE_NAME, self.tmp.name, timeout=120, env=self._launch_env)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:])
        names = set()
        for rank in range(3):
            text = Path(self.tmp.name, "rank%d.log" % rank).read_text()
            self.assertIn("cache_name=", text, text)
            names.add(text.strip().split("cache_name=", 1)[1])
        self.assertEqual(len(names), 1,
                         "ranks got different JIT caches: %s" % sorted(names))

    def test_torchrun_rank_aliases_are_exported(self):
        """Torch-compatible children see the same rank as Jittor children.

        Downstream torch shims inspect the conventional variables before they
        import their distributed module. The Jittor-specific variables remain
        the launcher contract; these aliases make the launcher a drop-in
        replacement for torchrun.
        """
        done, _ = _launch(2, _PRINT_TORCHRUN_RANKS, self.tmp.name, timeout=120, env=self._launch_env)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:])
        for rank in range(2):
            text = Path(self.tmp.name, "rank%d.log" % rank).read_text()
            ranks = ast.literal_eval(text.strip().split("ranks=", 1)[1])
            self.assertEqual(ranks["RANK"], str(rank), text)
            self.assertEqual(ranks["WORLD_SIZE"], "2", text)
            self.assertEqual(ranks["JT_NCCL_RANK"], str(rank), text)
            # The alias, not a fixed value: a rank pinned to one device by
            # CUDA_VISIBLE_DEVICES has local rank 0, and one that is not (a
            # CPU-only run) has its global rank, single node.
            self.assertEqual(ranks["LOCAL_RANK"], ranks["JT_NCCL_LOCAL_RANK"], text)
            self.assertIsNotNone(ranks["LOCAL_RANK"], text)


    def test_ranks_get_torchrun_variables(self):
        """RANK/WORLD_SIZE/LOCAL_RANK and one MASTER_ADDR/MASTER_PORT for all."""
        done, _ = _launch(2, _PRINT_TORCH_ENV, self.tmp.name, timeout=120, env=self._launch_env)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:])
        masters = set()
        for rank in range(2):
            text = Path(self.tmp.name, "rank%d.log" % rank).read_text()
            values = text.strip().split("env=", 1)[1].split(",")
            self.assertEqual(values[:2], [str(rank), "2"], text)
            self.assertNotEqual(values[2], "-", text)
            self.assertTrue(values[4].isdigit(), text)
            masters.add(tuple(values[3:]))
        self.assertEqual(len(masters), 1, masters)

    def test_env_rendezvous_reaches_every_rank(self):
        store = _REPO_ROOT / "python" / "jittor" / "distributed" / "store.py"
        done, _ = _launch(2, _ENV_RENDEZVOUS.replace("STORE_PATH", repr(os.fspath(store))),
                          self.tmp.name, timeout=120, env=self._launch_env)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:])
        for rank in range(2):
            text = Path(self.tmp.name, "rank%d.log" % rank).read_text()
            self.assertIn("rendezvous %d/2" % rank, text)


if __name__ == "__main__":
    unittest.main()
