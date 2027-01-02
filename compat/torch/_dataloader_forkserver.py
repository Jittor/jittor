"""Single-threaded CPU-only forkserver for isolated Torch DataLoader workers."""
import array
import errno
import os
import pickle
import signal
import socket
import subprocess
import sys
import threading
import time

from ..diagnostics import swallowed


def _process_thread_count():
    """Return the OS thread count on Linux, or None when unavailable."""
    try:
        with open('/proc/self/status', 'r', encoding='utf-8') as handle:
            for line in handle:
                if line.startswith('Threads:'):
                    return int(line.split()[1])
    except (OSError, ValueError) as error:
        swallowed('DataLoader forkserver: read /proc/self/status', error,
                  'Linux thread count probe is unavailable on this platform')
    return None


def _is_single_threaded(jt):
    threads = _process_thread_count()
    if threads is not None:
        return threads == 1, threads
    py_threads = threading.active_count()
    if jt.compiler.has_accelerator:
        # Without an OS thread count probe, avoid forking after loading an
        # accelerator-built core library that may own background threads.
        return False, py_threads
    return py_threads == 1, py_threads


class _ForkedProcess:
    """Subprocess-compatible handle for a worker forked and reaped by the server."""

    def __init__(self, pid):
        self.pid = int(pid)
        self.returncode = None

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            self.returncode = 0
        except OSError as error:
            if error.errno == errno.ESRCH:
                self.returncode = 0
            else:
                raise
        return self.returncode

    def terminate(self):
        if self.poll() is None:
            try:
                os.kill(self.pid, signal.SIGTERM)
            except ProcessLookupError:
                self.returncode = 0

    def kill(self):
        if self.poll() is None:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                self.returncode = -signal.SIGKILL

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.pid, timeout)
            time.sleep(.005)
        return self.returncode


class _ForkServerClient:
    def __init__(self, channel, process, base_env):
        self.channel = channel
        self.process = process
        self.base_env = dict(base_env)
        self._closed = False

    def is_alive(self):
        return not self._closed and self.process.poll() is None

    def spawn(self, child_fd, cwd, sys_path, environment):
        env_updates = {k: v for k, v in environment.items()
                       if self.base_env.get(k) != v}
        env_removed = [k for k in self.base_env if k not in environment]
        header = pickle.dumps(
            ('spawn', cwd, list(sys_path), env_updates, env_removed),
            protocol=5,
        )
        self.channel.sendmsg(
            [header],
            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [child_fd]))],
        )
        payload = self.channel.recv(1 << 20)
        if not payload:
            raise EOFError('DataLoader forkserver channel closed')
        response = pickle.loads(payload)
        if response[0] != 'pid':
            raise RuntimeError('DataLoader forkserver failed: %s' % (response,))
        return _ForkedProcess(response[1])

    def detach_after_fork(self):
        """Drop inherited client state in a child without stopping the parent's server."""
        if self._closed:
            return
        self._closed = True
        try:
            self.channel.close()
        except OSError as error:
            swallowed('DataLoader forkserver detach: channel.close', error,
                      'the inherited forkserver socket was already closed')

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.channel.send(pickle.dumps(('stop',), protocol=5))
        except OSError as error:
            swallowed('DataLoader forkserver close: channel.send', error,
                      'the forkserver channel was already closed')
        try:
            self.channel.close()
        except OSError as error:
            swallowed('DataLoader forkserver close: channel.close', error,
                      'the forkserver socket was already closed')
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()


def start_server(environment):
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        process = subprocess.Popen(
            [sys.executable, '-m', 'jittor.compat.torch._dataloader_forkserver',
             str(child.fileno())],
            env=environment, pass_fds=[child.fileno()],
        )
    except BaseException:
        parent.close()
        raise
    finally:
        child.close()
    try:
        payload = parent.recv(1 << 20)
        if not payload:
            raise EOFError('DataLoader forkserver exited before ready')
        response = pickle.loads(payload)
        if response[0] == 'multithreaded':
            parent.close()
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=3.0)
            return None
        if response[0] != 'ready':
            raise RuntimeError('DataLoader forkserver failed: %s' % (response,))
    except BaseException:
        parent.close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    return _ForkServerClient(parent, process, environment)


def _receive_command(channel):
    header, ancillary, flags, _ = channel.recvmsg(1 << 20, socket.CMSG_SPACE(4))
    if not header:
        raise EOFError
    descriptors = array.array('i')
    for level, kind, data in ancillary:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            descriptors.frombytes(
                data[:len(data) // descriptors.itemsize * descriptors.itemsize]
            )
    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
        for fd in descriptors:
            os.close(fd)
        raise RuntimeError('incomplete DataLoader forkserver frame')
    message = pickle.loads(header)
    command = message[0]
    if command == 'stop':
        for fd in descriptors:
            os.close(fd)
        return message, None
    if len(descriptors) != 1:
        for fd in descriptors:
            os.close(fd)
        raise RuntimeError('incomplete DataLoader forkserver frame')
    return message, descriptors[0]


def main():
    # Pay the CPU runtime and torch-compat import once in this isolated
    # server so non-persistent epochs fork fresh workers without re-importing.
    import jittor as jt
    from .context import get_install_context
    from .installers import data as _loader_api  # noqa: F401
    from . import _dataloader_worker

    get_install_context(jt)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    channel = socket.socket(fileno=int(sys.argv[1]))
    channel.set_inheritable(False)
    try:
        single_threaded, thread_count = _is_single_threaded(jt)
        if not single_threaded:
            channel.send(pickle.dumps(('multithreaded', thread_count), protocol=5))
            return
        signal.signal(signal.SIGCHLD, signal.SIG_IGN)
        channel.send(pickle.dumps(('ready', os.getpid()), protocol=5))
        while True:
            try:
                message, descriptor = _receive_command(channel)
            except EOFError:
                return
            command = message[0]
            if command == 'stop':
                return
            if command != 'spawn':
                if descriptor is not None:
                    os.close(descriptor)
                raise RuntimeError('unknown DataLoader forkserver command %r' % (command,))
            _, cwd, sys_path, env_updates, env_removed = message
            pid = os.fork()
            if pid == 0:
                channel.close()
                # Restore default SIGCHLD in the worker so child subprocesses
                # (such as JIT compilation) can waitpid() normally.
                signal.signal(signal.SIGCHLD, signal.SIG_DFL)
                try:
                    for key in env_removed:
                        os.environ.pop(key, None)
                    if env_updates:
                        os.environ.update(env_updates)
                    if sys_path is not None:
                        sys.path[:] = sys_path
                    if cwd:
                        try:
                            os.chdir(cwd)
                        except OSError as error:
                            swallowed('DataLoader forkserver child: os.chdir', error,
                                      'parent working directory is unavailable')
                    _dataloader_worker.main(descriptor)
                finally:
                    os._exit(0)
            os.close(descriptor)
            channel.send(pickle.dumps(('pid', pid), protocol=5))
    finally:
        channel.close()


if __name__ == '__main__':
    main()
