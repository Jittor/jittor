"""Failure timing and callback ordering for Torch futures."""

from concurrent.futures import ThreadPoolExecutor
import threading

import pytest
import torch


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_explicit_exception_waits_for_all_slots_and_retains_the_error(error_type):
    failed = torch.futures.Future()
    pending = torch.futures.Future()
    error = error_type("explicit")
    failed.set_exception(error)
    aggregate = torch.futures.collect_all([failed, pending, failed])
    nested = torch.futures.collect_all([aggregate, pending])
    assert not aggregate.done() and not nested.done()
    pending.set_result(None)
    assert aggregate.done() and nested.done()
    for future in (failed, aggregate, nested):
        with pytest.raises(error_type, match="explicit") as raised:
            future.wait()
        assert raised.value is error


def test_callback_failure_wakes_aggregate_and_allows_reentrant_completion():
    def fail(future):
        raise ValueError("callback")

    started = torch.futures.Future()
    late = torch.futures.Future()
    failed = started.then(fail)
    aggregate = torch.futures.collect_all([late, failed, late])
    observed = []

    def complete_other(future):
        observed.append((future.done(), late.done()))
        late.set_result(17)

    aggregate.add_done_callback(complete_other)
    started.set_result(1)
    assert aggregate.done()
    assert observed == [(True, False)]
    assert late.wait() == 17
    with pytest.raises(ValueError, match="callback"):
        aggregate.wait()


def test_collect_all_keeps_an_exception_returned_as_a_regular_value():
    result = ValueError("value")
    future = torch.futures.Future()
    future.set_result(result)
    assert torch.futures.collect_all([future]).wait() == [future]
    assert torch.futures.wait_all([future]) == [result]


def test_collect_all_finishes_once_when_workers_complete_simultaneously():
    items = [torch.futures.Future() for _ in range(4)]
    order = [items[2], items[1], items[2], items[3], items[0]]
    combined = torch.futures.collect_all(order)
    events = []
    callback = combined.then(lambda result: events.append([f.wait() for f in result.wait()]))
    barrier = threading.Barrier(len(items), timeout=10)

    def complete(index):
        barrier.wait()
        items[index].set_result(index)

    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        list(pool.map(complete, range(len(items))))
    assert combined.done() and callback.done()
    assert combined.wait() == order
    assert events == [[2, 1, 2, 3, 0]]


def test_wait_all_prioritizes_a_failed_callback_over_a_deferred_error():
    explicit, source = torch.futures.Future(), torch.futures.Future()
    explicit.set_exception(ValueError("deferred"))

    def fail(future):
        raise RuntimeError("callback failed")

    failed = source.then(fail)
    source.set_result(1)
    with pytest.raises(RuntimeError, match="callback failed"):
        torch.futures.wait_all([explicit, failed])
