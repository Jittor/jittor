"""Exact, position-independent reads for lazy checkpoint tensors."""

from concurrent.futures import ThreadPoolExecutor
import os
import threading


_BLOCK = 4 * 1024 * 1024
_WORKERS = 8


def _read_into(file, view, offset):
    """Fill a disjoint span. A non-empty short read may still make progress."""
    done = 0
    while done < len(view):
        target = view[done:]
        if hasattr(os, "preadv"):
            n = os.preadv(file.fileno(), [target], offset + done)
        elif hasattr(os, "pread"):
            chunk = os.pread(file.fileno(), len(target), offset + done)
            n = len(chunk)
            target[:n] = chunk
        else:
            # The caller holds the position lock for the entire seek/read.
            n = file.readinto(target)
        if not n:
            raise EOFError("short safetensors payload at byte %d" % (offset + done))
        done += n


class RangeReader:
    """Share an unbuffered handle across a context and all its active reads.

    Slices can outlive their context. Each read holds its own reference until
    every worker has finished, even when another thread exits the context.
    """

    def __init__(self, filename):
        self.filename = filename
        self.file = None
        self._users = 0
        self._lock = threading.Lock()
        self._parallel = threading.Lock()

    def __enter__(self):
        with self._lock:
            if self.file is None:
                self.file = open(self.filename, "rb", buffering=0)
            self._users += 1
            return self.file

    def __exit__(self, *args):
        with self._lock:
            self._users -= 1
            if not self._users:
                file, self.file = self.file, None
                file.close()

    def read(self, offset, length):
        buf = bytearray(length)
        if not length:
            return buf
        with self as file, memoryview(buf) as view:
            if not hasattr(os, "preadv") and not hasattr(os, "pread"):
                with self._lock:
                    file.seek(offset)
                    _read_into(file, view, offset)
            elif (length >= 2 * _BLOCK and hasattr(os, "preadv")
                  and self._parallel.acquire(blocking=False)):
                try:
                    _parallel_read(file, view, offset)
                finally:
                    self._parallel.release()
            else:
                _read_into(file, view, offset)
        return buf


def _parallel_read(file, view, offset):
    # A scoped pool joins even if submission or one of the reads fails. It
    # neither survives a fork as a global executor nor retains shard handles.
    workers = min(_WORKERS, len(view) // _BLOCK)
    step = (len(view) + workers - 1) // workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_read_into, file, view[i:i + step], offset + i)
            for i in range(0, len(view), step)
        ]
        for future in futures:
            future.result()
