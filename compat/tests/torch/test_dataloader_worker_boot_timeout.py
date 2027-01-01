"""DataLoader worker boot wait honors unbounded timeouts and explicit deadlines."""
import queue
from types import SimpleNamespace

import pytest

from jittor.compat.torch import dataloader_workers


class _AliveProcess:
    pid = 12345

    def poll(self):
        return None


class _ExitedProcess:
    pid = 54321

    def poll(self):
        return 1


def _fake_prefetch(results, actors, timeout=0):
    prefetch = dataloader_workers.ProcessPrefetch.__new__(dataloader_workers.ProcessPrefetch)
    prefetch.actors = actors
    prefetch.results = results
    prefetch.timeout = timeout
    prefetch._booted_workers = 0
    prefetch._ready_workers = 0
    prefetch._worker_of_req = {}
    prefetch._exhausted_workers = set()
    prefetch.pending = {}
    return prefetch


def test_wait_workers_booted_unbounded_waits_past_60s(monkeypatch):
    clock = iter([0.0, 120.0, 240.0])
    monkeypatch.setattr(dataloader_workers.time, "monotonic", lambda: next(clock))

    class _DelayedQueue:
        def __init__(self):
            self.calls = 0

        def get(self, timeout=None):
            assert timeout == 0.25
            self.calls += 1
            if self.calls < 3:
                raise queue.Empty
            return SimpleNamespace(kind="booted")

    results = _DelayedQueue()
    prefetch = _fake_prefetch(results, [(None, _AliveProcess())])
    prefetch._wait_workers_booted(deadline=None)
    assert prefetch._booted_workers == 1
    assert results.calls == 3


def test_wait_workers_booted_enforces_explicit_deadline(monkeypatch):
    monkeypatch.setattr(dataloader_workers.time, "monotonic", lambda: 10.0)
    prefetch = _fake_prefetch(queue.Queue(), [(None, _AliveProcess())], timeout=5.0)
    with pytest.raises(RuntimeError, match="DataLoader timed out after 5.0 seconds"):
        prefetch._wait_workers_booted(deadline=10.0)


def test_wait_workers_booted_reports_exited_worker_immediately():
    class _EmptyQueue:
        def get(self, timeout=None):
            raise queue.Empty

    prefetch = _fake_prefetch(_EmptyQueue(), [(None, _ExitedProcess())])
    with pytest.raises(RuntimeError, match="DataLoader worker processes exited"):
        prefetch._wait_workers_booted(deadline=None)


@pytest.mark.parametrize("in_order,expected", [(True, [0, 1]), (False, [1, 0])])
def test_pending_process_batches_follow_requested_order(in_order, expected):
    pool = _fake_prefetch(queue.Queue(), [])
    pool._iterable_dataset = False
    pool.in_order = in_order
    pool.persistent = True
    pool.active = pool.maximum = 2
    pool.current = 0
    pool.indices = iter(())
    pool._primed = True
    for i in (1, 0):
        pool.pending[i] = SimpleNamespace(kind="batch", decode=lambda i=i: ("value", i))
    assert list(pool) == expected
