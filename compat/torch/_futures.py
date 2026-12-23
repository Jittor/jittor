"""Torch future completion, independent of process groups and device setup."""

import concurrent.futures
import threading


class _DeferredFailure:
    """An explicit set_exception is a completed value, raised when unwrapped."""

    __slots__ = ("error",)

    def __init__(self, error):
        self.error = error


class Future:
    def __init__(self, devices=None):
        self._future = concurrent.futures.Future()

    @classmethod
    def __class_getitem__(cls, item):
        import types as _types
        return _types.GenericAlias(cls, item)

    def done(self):
        return self._future.done()

    def set_result(self, value):
        self._future.set_result(value)

    def set_exception(self, exception):
        if not isinstance(exception, Exception):
            raise AssertionError("Future.set_exception expects an Exception")
        self._future.set_result(_DeferredFailure(exception))

    def value(self):
        if not self.done():
            raise RuntimeError("Future doesn't have a value")
        return self.wait()

    def wait(self):
        value = self._future.result()
        if isinstance(value, _DeferredFailure):
            raise value.error
        return value

    def add_done_callback(self, callback):
        self._future.add_done_callback(lambda _: callback(self))

    def then(self, callback):
        result = Future()

        def complete(source):
            try:
                value = callback(source)
            except Exception as error:
                # An exception escaping a callback fails the operation itself.
                # Other callbacks can depend on being notified immediately.
                result._future.set_exception(error)
            else:
                result.set_result(value)

        self.add_done_callback(complete)
        return result


def collect_all(futures):
    """Preserve input order and duplicates, including already completed entries."""
    items = list(futures)
    result = Future()
    remaining = len(items)
    if not remaining:
        result.set_result(items)
        return result

    lock = threading.Lock()

    def completed(child):
        nonlocal remaining
        failure = child._future.exception()
        with lock:
            if not remaining:
                return
            remaining = 0 if failure is not None else remaining - 1
            if remaining:
                return

        # The last slot or the first failed callback is the sole publisher.
        # A callback on result can synchronously finish another child.
        if failure is not None:
            result._future.set_exception(failure)
            return
        for item in items:
            outcome = item._future.result()
            if isinstance(outcome, _DeferredFailure):
                result.set_result(outcome)
                return
        result.set_result(items)

    for item in items:
        item.add_done_callback(completed)
    return result


def wait_all(futures):
    """Return values in input order once the group settles."""
    return [future.wait() for future in collect_all(futures).wait()]
