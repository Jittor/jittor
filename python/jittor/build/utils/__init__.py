# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers: Dun Liang <randonlang@gmail.com>.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
from multiprocessing import Pool
from multiprocessing.pool import RemoteTraceback  # type: ignore[attr-defined]  # missing from typeshed
import builtins
import multiprocessing as mp
import subprocess as sp
import os
import re
import sys
import inspect
import datetime
import contextlib
import platform
import threading
import time
import shutil
import tempfile
import urllib.request

if platform.system() == 'Darwin':
    mp.set_start_method('fork')

from pathlib import Path
import json
from typing import Any, Optional, Set

from . import env_config
from .env_config import build_env, build_flag, runtime_env
from . import probe


def _user_config_file(create=False):
    src_path = os.path.join(str(Path.home()), ".cache", "jittor")
    if create:
        os.makedirs(src_path, exist_ok=True)
    return os.path.join(src_path, "config.json")


def _read_user_config():
    """Read the persistent user configuration, tolerating a damaged file.

    Several Jittor processes can start at once, so this file may be observed
    while it is being replaced. A configuration that cannot be parsed is not a
    reason to refuse to start: the defaults below are always usable.
    """
    path = _user_config_file()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_user_config(data):
    """Replace the configuration atomically so readers never see a partial file."""
    path = _user_config_file(create=True)
    temporary = "%s.%d.tmp" % (path, os.getpid())
    try:
        with open(temporary, "w") as f:
            json.dump(data, f)
        os.replace(temporary, path)
    except OSError:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def set_home(path):
    """Persist ``path`` as this user's default Jittor home directory."""
    global _jittor_home
    resolved = os.path.abspath(os.path.expanduser(path))
    os.makedirs(resolved, exist_ok=True)
    data = _read_user_config()
    data["JITTOR_HOME"] = resolved
    _write_user_config(data)
    _jittor_home = resolved
    return resolved


_jittor_home = None


def _writable_home(path):
    """Return whether *path* can hold Jittor's generated cache files."""
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".jittor-write-%d" % os.getpid())
        with open(probe, "w"):
            pass
        os.remove(probe)
        return True
    except OSError:
        try:
            os.remove(probe)
        except (OSError, UnboundLocalError):
            pass
        return False


def _fallback_home():
    """Choose a writable per-user temporary home for read-only environments."""
    uid = getattr(os, "getuid", lambda: 0)()
    return os.path.join(tempfile.gettempdir(), "jittor-%s" % uid)


def home():
    global _jittor_home
    if _jittor_home is not None:
        return _jittor_home

    default_path = _read_user_config().get("JITTOR_HOME", str(Path.home()))

    # A ``JITTOR_HOME`` in the environment is a per-process override -- test
    # runs, CI jobs and multi-device jobs rely on it to keep caches apart. It is
    # deliberately not written back to the shared configuration: doing so made
    # one isolated run silently become every later run's default. Use
    # ``set_home`` to change the persistent default on purpose.
    explicit = os.environ.get("JITTOR_HOME")
    _home_path = explicit or default_path

    if not _writable_home(_home_path):
        if explicit:
            raise OSError("JITTOR_HOME is not writable: %s" % _home_path)
        fallback = _fallback_home()
        if not _writable_home(fallback):
            raise OSError("neither Jittor home nor temporary fallback is writable: "
                          "%s, %s" % (_home_path, fallback))
        _home_path = fallback
    _home_path = os.path.abspath(_home_path)

    _jittor_home = _home_path
    return _home_path


def _available_cpu_ids():
    get_affinity = getattr(os, "sched_getaffinity", None)
    if get_affinity is not None:
        try:
            return sorted(get_affinity(0))
        except OSError:
            pass
    logical = os.cpu_count()
    return list(range(logical)) if logical else []


def _physical_core_count_from_sysfs(cpu_ids,
                                    root="/sys/devices/system/cpu"):
    """Count the distinct SMT sibling groups visible to this process."""
    sibling_groups = set()
    for cpu_id in cpu_ids:
        path = os.path.join(root, "cpu%d" % cpu_id, "topology",
                            "thread_siblings_list")
        try:
            with open(path) as handle:
                siblings = handle.read().strip()
        except OSError:
            return None
        if not siblings:
            return None
        sibling_groups.add(siblings)
    return len(sibling_groups) or None


def _physical_core_count_from_cpuinfo(cpu_ids, path="/proc/cpuinfo"):
    try:
        with open(path) as handle:
            text = handle.read()
    except OSError:
        return None
    allowed = set(cpu_ids) if cpu_ids else None
    cores = set()
    for block in text.split("\n\n"):
        fields = {}
        for line in block.splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                fields[key.strip()] = value.strip()
        try:
            cpu_id = int(fields["processor"])
            package = fields["physical id"]
            core = fields["core id"]
        except (KeyError, ValueError):
            continue
        if allowed is None or cpu_id in allowed:
            cores.add((package, core))
    return len(cores) or None


def physical_core_count():
    """Cores that can retire instructions in parallel, not SMT siblings.

    Returns ``None`` when the topology is not readable, which is the signal to
    leave the OpenMP default alone rather than guess.
    """
    cpu_ids = _available_cpu_ids()
    physical = _physical_core_count_from_sysfs(cpu_ids)
    if physical is not None:
        return physical
    return _physical_core_count_from_cpuinfo(cpu_ids)


def limit_openmp_to_physical_cores(environ):
    """Default OpenMP to one thread per physical core.

    OpenMP's own default is one thread per *logical* CPU. On an SMT machine
    that oversubscribes every core, and the cost is not a gentle slowdown: on a
    dual 32-core host, one batched oneDNN call took 437us with 64 threads and
    5955us with 128, because the barrier across twice as many threads dominates
    everything else. PyTorch defaults to the physical count for the same
    reason.

    Returns the value set, or ``None`` when the environment already chose one
    or the topology could not be read. An explicit ``OMP_NUM_THREADS`` always
    wins -- this only fills in a default.
    """
    if environ.get("OMP_NUM_THREADS", "").strip():
        return None
    physical = physical_core_count()
    if not physical:
        return None
    logical = os.cpu_count() or physical
    if physical >= logical:
        return None
    environ["OMP_NUM_THREADS"] = str(physical)
    return physical


class Logwrapper:
    def __init__(self):
        self.log_silent = int(runtime_env("log_silent", "0"))
        self.log_v = int(runtime_env("log_v", "0"))

    def log_capture_start(self):
        cc.log_capture_start()

    def log_capture_stop(self):
        cc.log_capture_stop()

    def log_capture_read(self):
        return cc.log_capture_read()

    def _log(self, level, verbose, *msg):
        # Same rule as send_log in log.cc: log_silent hides info and warnings,
        # never an error -- some errors are followed by sys.exit.
        if (self.log_silent and level in "iw") or verbose > self.log_v:
            return
        text = ""
        for m in msg:
            if callable(m):
                m = m()
            text += str(m)
        f = inspect.currentframe()
        caller = f.f_back.f_back if f is not None and f.f_back is not None else None
        # A frame referencing itself also keeps the caller's tensor locals alive.
        del f
        try:
            if caller is not None:
                info = inspect.getframeinfo(caller)
                fileline = f"{os.path.basename(info.filename)}:{info.lineno}"
            else:
                fileline = "?"
        finally:
            del caller
        if cc and hasattr(cc, "log"):
            cc.log(fileline, level, verbose, text)
        else:
            time = datetime.datetime.now().strftime("%m%d %H:%M:%S.%f")
            tid = threading.get_ident()%100
            v = f" v{verbose}" if verbose else ""
            print(f"[{level} {time} {tid:02}{v} {fileline}] {text}")

    def V(self, verbose, *msg): self._log('i', verbose, *msg)
    def v(self, *msg): self._log('i', 1, *msg)
    def vv(self, *msg): self._log('i', 10, *msg)
    def vvv(self, *msg): self._log('i', 100, *msg)
    def vvvv(self, *msg): self._log('i', 1000, *msg)
    def i(self, *msg): self._log('i', 0, *msg)
    def w(self, *msg): self._log('w', 0, *msg)
    def e(self, *msg): self._log('e', 0, *msg)
    def f(self, *msg): self._log('f', 0, *msg)

class DelayProgress:
    def __init__(self, msg, n):
        self.msg = msg
        self.n = n
        self.time = time.time()

    # Without a terminal to redraw in, every `\r` update is kept: a log or CI
    # transcript of one core build carried 242 of them. There it is a line at
    # most this often, and one at the end.
    _PIPE_INTERVAL = 10.0

    def update(self, i):
        if LOG.log_silent:
            return
        used = time.time() - self.time
        if used > 2:
            eta = used / (i+1) * (self.n-i-1)
            line = f"{self.msg}({i+1}/{self.n}) used: {used:.3f}s eta: {eta:.3f}s"
            last = i == self.n-1
            if _redraws_in_place():
                print(line, end='\r')
                if last: print()
            elif last or used - getattr(self, "_printed", 0.0) >= self._PIPE_INTERVAL:
                self._printed = used
                print(line)


def _redraws_in_place():
    """Whether stdout shows a `\r` progress line as one line redrawn."""
    try:
        return sys.stdout.isatty() or in_ipynb()
    except (AttributeError, ValueError):
        return False

# check is in jupyter notebook
def in_ipynb():
    """True inside a Jupyter kernel.

    A running IPython shell injects ``get_ipython`` into builtins, so the
    presence of that name *is* the whole test -- and it is the only form of
    the test that works without IPython on the path. Importing IPython to ask
    the question instead costs 0.27 s of every ``import jittor`` on a machine
    where IPython happens to be installed and unused, which was 18% of a
    hot-cache import (measured 2026-09-07, `9.01`).
    """
    get_ipython = getattr(builtins, "get_ipython", None)
    if get_ipython is None:
        return False
    try:
        return "IPKernelApp" in get_ipython().config
    except (AttributeError, TypeError):
        # An IPython shell that is not a kernel: get_ipython() may hand back
        # None, or a shell whose config is not subscriptable.
        return False

@contextlib.contextmanager
def simple_timer(name):
    print("Timer start", name)
    now = time.time()
    yield
    print("Time stop", name, time.time()-now)

@contextlib.contextmanager
def import_scope(flags):
    if os.name != 'nt':
        prev = sys.getdlopenflags()
        sys.setdlopenflags(flags)
    yield
    if os.name != 'nt':
        sys.setdlopenflags(prev)

def try_import_jit_utils_core(silent=None):
    global cc
    if cc: return
    # These write the canonical name the core reads, not the deprecated
    # unprefixed one: jit_utils_core's static initializers run on the import
    # below, and a framework that configures itself through a deprecated name
    # makes every process report a deprecation the user did not ask for.
    silent_var = env_config.prefixed_name("log_silent", "runtime")
    if not (silent is None):
        prev = os.environ.get(silent_var)
        os.environ[silent_var] = str(int(silent))
    try:
        # if is in notebook, must log sync, and we redirect the log
        if is_in_ipynb:
            os.environ[env_config.prefixed_name("log_sync", "runtime")] = "1"
        import jit_utils_core as cc
        if is_in_ipynb:
            if os.name != 'nt':
                # windows jupyter has import error
                # disable ostream redirect
                # TODO: find a better way
                cc.ostream_redirect(True, True)
    except Exception as _:
        if int(runtime_env("log_v", "0")) > 0:
            print(_)
        pass
    if not (silent is None):
        # Restoring "" rather than removing it would leave a variable the caller
        # never set, and int("") raises out of Logwrapper.
        if prev is None:
            os.environ.pop(silent_var, None)
        else:
            os.environ[silent_var] = prev

def c_locale_environment():
    """``os.environ`` with the *message* locale pinned to C.

    Only for commands whose output text is parsed or hashed. A compiler's
    diagnostics are translated, so the same probe on the same machine returns
    different bytes to a Chinese shell than to an English one -- and
    ``target_arch_key`` hashes exactly those bytes into the cache directory
    name. Pinning the locale for the probe (rather than asking every caller to
    export LC_ALL) keeps the answer a property of the toolchain.
    """
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    # LANGUAGE overrides both above for message translation, and an empty
    # value is not the same as an absent one to gettext.
    env.pop("LANGUAGE", None)
    env.pop("LC_MESSAGES", None)
    return env


def run_cmd(cmd, cwd=None, err_msg=None, print_error=True, env=None):
    LOG.v(f"Run cmd: {cmd}")
    if cwd:
        r = sp.run(cmd, cwd=cwd, shell=True, stdout=sp.PIPE, stderr=sp.STDOUT,
                   env=env)
    else:
        r = sp.run(cmd, shell=True, stdout=sp.PIPE, stderr=sp.STDOUT, env=env)
    try:
        s = r.stdout.decode('utf8')
    except UnicodeDecodeError:
        s = r.stdout.decode('gbk')
    if r.returncode != 0:
        if print_error:
            sys.stderr.write(s)
        if err_msg is None:
            err_msg = f"Run cmd failed: {cmd}"
        if not print_error:
            err_msg += "\n"+s
        raise Exception(err_msg)
    if len(s) and s[-1] == '\n': s = s[:-1]
    return s


def do_compile(args):
    cmd, cache_path, jittor_path = args
    try_import_jit_utils_core(True)
    if cc:
        try:
            return cc.cache_compile(cmd, cache_path, jittor_path)
        except RuntimeError as error:
            # The pool pickles the exception back to the parent, and pickling
            # jittor.JittorError looks it up as `jittor.JittorError`: in a
            # worker that is half way through `import jittor`, or (forkserver)
            # never imported it and would start to, under the parent's lock.
            raise RuntimeError(str(error)) from None
    else:
        run_cmd(cmd)
        return True

pool_size = 0
#: The compile process pool, created on the first run_cmds() that needs one
#: and torn down by the atexit hook registered alongside it.
p: Any = None

def pool_cleanup():
    global p
    p.__exit__(None, None, None)
    del p

def pool_initializer():
    if os.name == 'nt':
        os.environ[env_config.prefixed_name('log_silent', 'runtime')] = '1'
        os.environ[env_config.prefixed_name('gdb_path', 'runtime')] = ""
    if cc is None:
        try_import_jit_utils_core()
    if cc:
        cc.init_subprocess()

@contextlib.contextmanager
def _main_module_not_reexecuted():
    """Stop multiprocessing children from re-running ``__main__``.

    Every start method except ``fork`` rebuilds ``__main__`` in the child so
    that objects pickled out of it can be unpickled back. When ``__main__``
    is a plain script (``python3 train.py``) it has no ``__spec__``, so
    ``spawn.get_preparation_data`` falls back to ``init_main_from_path`` and
    the child *executes the script again* under the name ``__mp_main__``.
    ``forkserver`` does it twice over: once in the fork server itself, during
    the ``['__main__']`` preload, and once per worker in ``spawn.prepare``.

    That is fatal here and not merely wasteful. ``run_cmds`` is reached from
    ``import jittor``, which runs inside ``lock_scope()`` -- this process is
    holding ``jittor.lock``. The re-executed script reaches its own
    ``import jittor``, blocks in ``lock.py:_acquire`` waiting for that same
    lock, and therefore never gets as far as serving the fork request the
    parent is blocked waiting for:

        parent    holds jittor.lock -> blocked in connect_to_new_process()
                  reading the fork server's AF_UNIX socket
        server    blocked in _acquire() polling for jittor.lock

    Neither side can move, and no compiler is ever launched.

    Handing ``__main__`` a stand-in ``__spec__`` with a ``name`` sends
    ``get_preparation_data`` down the ``init_main_from_name`` branch instead.
    The fork server then gets no ``main_path`` to preload, and each worker's
    ``_fixup_main_from_name('__main__')`` returns immediately. Nothing the
    compile pool sends to a worker lives in ``__main__`` -- ``do_compile``
    and ``pool_initializer`` are attributes of this module -- so there is
    nothing for the children to lose.

    This was a Windows-only workaround ("a hack way to by pass windows
    multiprocess spawn init_main_from_path"). Python 3.14 made ``forkserver``
    the default start method on Linux too, which is what turned a Windows
    quirk into a deadlock everywhere. Hence: no platform test, and the scope
    covers the whole pool -- creating it *and* using it -- so that a worker
    replaced mid-run by ``_maintain_pool`` is prepared the same way as the
    ones created up front.
    """
    main = sys.modules.get('__main__')
    spec = getattr(main, '__spec__', None)
    if main is None or getattr(spec, 'name', None) is not None:
        # -m pytest, -c, an interactive session: `__spec__.name` is already
        # set (or there is no __main__ at all) and the path branch is not
        # taken. This is why the same compile succeeds under pytest and
        # deadlocks under a bare script.
        yield
        return
    # A stand-in __spec__ that only has to answer .name; the object is
    # intentionally not a ModuleSpec, hence Any.
    tmp: Any = lambda x: x
    tmp.name = '__main__'
    try:
        main.__spec__ = tmp
    except Exception:
        # An embedded or otherwise unusual __main__ that refuses the
        # attribute is not a reason to fail the build.
        yield
        return
    try:
        yield
    finally:
        main.__spec__ = spec


def compile_pool_size(mem_bytes, cpus):
    """Compiler processes for `run_cmds`: one per 3 GiB of memory, at most 16,
    and no more than the CPUs this process may run on.

    The CPU bound is the affinity's, as the native parallel compiler's is
    (`parallel_compile_worker_count`). Without it a worker pinned to one CPU
    started 16 compilers that all shared that CPU, each holding a compiler's
    memory and none finishing sooner.
    """
    by_memory = min(16, max(int(mem_bytes / (1024.**3) // 3), 1))
    return min(by_memory, max(int(cpus), 1)) if cpus else by_memory


def run_cmds(cmds, cache_path, jittor_path, msg="run_cmds"):
    global pool_size, p
    # Under MPI (mpirun), the OpenMPI runtime installs atfork handlers and a
    # registration cache that make fork() after MPI_Init unsafe -- forking the
    # compile Pool there triggers SIGBUS. Compile serially in-process instead.
    # (Compilation under MPI should be rare anyway: warm the cache first.)
    under_mpi = ("OMPI_COMM_WORLD_SIZE" in os.environ) or ("PMI_SIZE" in os.environ)
    if under_mpi:
        n = len(cmds)
        dp = DelayProgress(msg, n)
        for i, cmd in enumerate(cmds):
            do_compile([cmd, cache_path, jittor_path])
            dp.update(i)
        return
    # `_config` is multiprocessing's private process state: the daemon flag is
    # lifted so this (possibly daemonic) process may start the compile pool.
    process: Any = mp.current_process()
    bk = process._config.get('daemon')
    process._config['daemon'] = False
    with _main_module_not_reexecuted():
        if pool_size == 0:
            try:
                mem_bytes = get_total_mem()
                pool_size = compile_pool_size(mem_bytes, len(_available_cpu_ids()))
                LOG.i(f"Total mem: {mem_bytes/(1024.**3):.2f}GB, using {pool_size} procs for compiling.")
            except ValueError:
                # On macOS, python with version lower than 3.9 do not support SC_PHYS_PAGES.
                # Use hard coded pool size instead.
                pool_size = 4
                LOG.i(f"using {pool_size} procs for compiling.")
            p = Pool(pool_size, initializer=pool_initializer)
            p.__enter__()
            import atexit
            atexit.register(pool_cleanup)
        cmds = [ [cmd, cache_path, jittor_path] for cmd in cmds ]
        try:
            n = len(cmds)
            dp = DelayProgress(msg, n)
            for i,_ in enumerate(p.imap_unordered(do_compile, cmds)):
                dp.update(i)
        except Exception as error:
            # The pool chains the worker's traceback as the cause, and it ends
            # in this same message: the compiler diagnostic was printed twice.
            if isinstance(error.__cause__, RemoteTraceback):
                error.__cause__ = None
                error.__suppress_context__ = True
            raise
        finally:
            process._config['daemon'] = bk

if os.name=='nt' and getattr(mp.current_process(), '_inheriting', False):
    # when windows spawn multiprocess, disable sub-subprocess
    os.environ["DISABLE_MULTIPROCESSING"] = '1'
    os.environ[env_config.prefixed_name("log_silent", "runtime")] = '1'

if os.environ.get("DISABLE_MULTIPROCESSING", '0') == '1':
    os.environ[env_config.prefixed_name("use_parallel_op_compiler", "runtime")] = '0'
    def run_cmds(cmds, cache_path, jittor_path, msg="run_cmds"):
        cmds = [ [cmd, cache_path, jittor_path] for cmd in cmds ]
        n = len(cmds)
        dp = DelayProgress(msg, n)
        for i,cmd in enumerate(cmds):
            dp.update(i)
            do_compile(cmd)


def download(url, filename):
    """Fetch ``url`` to ``filename`` if it is not already there.

    Not dead code -- tests/compiler/test_trace_var.py fetches its sample image
    with it. There is no checksum to check for an arbitrary URL, but the two
    bad habits are gone: "the file is bigger than 100 bytes so it must be
    complete" (a truncated download passes that, and passes it forever), and
    downloading onto the destination path so that an interrupted transfer
    leaves exactly such a file.
    """
    if os.path.isfile(filename):
        LOG.v("Already downloaded", filename)
        return
    LOG.v("Downloading", url)
    part = filename + ".part"
    try:
        urllib.request.urlretrieve(url, part)
    except Exception:
        if os.path.isfile(part):
            os.remove(part)
        raise
    os.replace(part, filename)
    LOG.v("Download finished")

def get_jittor_version():
    path = Path(__file__).resolve().parents[2]
    with open(path / "__init__.py", "r", encoding='utf8') as fh:
        for line in fh:
            if line.startswith('__version__'):
                version = line.split("'")[1]
                break
        else:
            raise RuntimeError("Unable to find version string.")
    return version

def get_str_hash(s):
    import hashlib
    md5 = hashlib.md5()
    md5.update(s.encode())
    return md5.hexdigest()

def get_cpu_version():
    v = platform.processor()
    try:
        if sys.platform == "win32":
            import winreg
            key_name = r"Hardware\Description\System\CentralProcessor\0"
            field_name = "ProcessorNameString"
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_name)
            value = winreg.QueryValueEx(key, field_name)[0]
            winreg.CloseKey(key)
            v = value
        elif platform.system() == "Darwin":
            r, s = sp.getstatusoutput("sysctl -a sysctl machdep.cpu.brand_string")
            if r==0:
                v = s.split(":")[-1].strip()
        else:
            with open("/proc/cpuinfo", 'r') as f:
                for cpu_line in f:
                    if cpu_line.startswith("model name"):
                        v = cpu_line.split(':')[-1].strip()
                        break
    except OSError:
        pass
    return v

def short(s):
    ss = ""
    for c in s:
        if str.isidentifier(c) or str.isnumeric(c) \
            or str.isalpha(c) or c in '.-+':
            ss += c
    if len(ss)>14:
        return ss[:14]+'x'+get_str_hash(ss)[:2]
    return ss

# Environment variables that change what the compiler is asked to produce
# without changing any component of the cache directory below. Two processes
# that disagree on any of these produce *different* object code, and used to
# write it into the same directory: the torch shim, for example, appends
# ``--fmad=false --prec-div=true --prec-sqrt=true`` to ``nvcc_flags`` and drops
# ``--use_fast_math``, so turning it on or off recompiled every CUDA kernel
# into the same ``jit/`` directory -- and when the two ran at once, the second
# writer replaced a shared library the first had already dlopen'd.
BUILD_CONFIG_VARS = (
    "cc_flags",
    "nvcc_flags",
    "kernel_flags",
    "cuda_archs",
    "enable_lto",
    # nvcc_path decides -DHAS_CUDA and a whole set of include directories, so
    # it is a build configuration in the same sense as the flags above. It
    # also has to distinguish "not set" (find nvcc if it is there) from "set
    # to empty" (the documented way to force a CPU-only build), which is why
    # get_build_config() records None rather than "" for a variable that is
    # absent -- otherwise the CPU-only fast loop and the CUDA round share one
    # directory and rebuild jit_utils_core from under each other.
    "nvcc_path",
)


def save_mem_build_flags(env=None):
    """The compiler flags implied by ``JT_SAVE_MEM``.

    The documented way to enable swapping is ``export JT_SAVE_MEM=1``, but
    nothing ever turned that into the ``-DJT_SAVE_MEM=1`` that
    ``src/mem/swap.h`` actually reads, so the whole subsystem was unreachable
    in every build while the documentation said otherwise. Swapping is still
    unfinished (see the TODO list at the top of that header), which is exactly
    why it stays a build switch instead of a runtime flag: an ordinary build
    folds every ``if (save_mem)`` away, including the two on the Var release
    path.
    """
    if env is None:
        env = os.environ
    value = (env.get("JT_SAVE_MEM") or "").strip()
    if value.lower() in ("", "0", "false", "off", "no"):
        return ""
    return " -DJT_SAVE_MEM=1 "


def get_build_config():
    """The build knobs whose values decide what the compiled products are.

    A variable that is not set records as None, which is a different
    configuration from one set to the empty string.

    The lookups go through ``env_config`` so that a setting given under its
    canonical ``JT_BUILD_`` name reaches the fingerprint. Reading only the
    unprefixed name here would have made ``JT_BUILD_CC_FLAGS=-O1`` compile
    different object code into the directory an ordinary build already owns.
    """
    config = {name: build_env(name) for name in BUILD_CONFIG_VARS}
    # Optional SDK selection is part of the produced binary, but absent
    # settings must not invalidate ordinary CPU/CUDA cache directories.
    for name in ("JT_BACKEND", "ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH",
                 "ROCM_HOME", "ROCM_PATH", "HIP_PATH", "hipcc_path", "COREX_HOME"):
        if os.environ.get(name):
            config[name] = os.environ[name]
    if build_env("tikcc_path"):
        config["tikcc_path"] = build_env("tikcc_path")
    # Keep the normal cache name stable, but isolate the explicitly unsafe
    # opt-in: an unlocked writer must not leave partial state in the cache used
    # by ordinary locked processes.
    if build_flag("disable_lock"):
        config["disable_lock"] = "1"
    # A build that swaps shares no object code with one that does not, so it
    # needs its own directory. Recorded only when it is switched on: "off" is
    # the configuration every existing cache directory was built with, and
    # naming it would invalidate all of them for no reason.
    save_mem = save_mem_build_flags()
    if save_mem:
        config["JT_SAVE_MEM"] = save_mem
    # Same reasoning for the graph-build probes of task 3.21, and here sharing
    # a directory would not merely be wasteful: a JIT kernel compiled with the
    # probes on refers to the counters in the core, which a core built without
    # them does not export, so dlopen of a cached kernel would fail.
    if (os.environ.get("JT_GRAPH_BUILD_PROFILE") or "").strip() not in ("", "0"):
        config["JT_GRAPH_BUILD_PROFILE"] = "1"
    # Fast-dev CUDA builds omit redundant PTX (compute_XX) generation and keep
    # only local sm_XX SASS, so isolate their cache from production builds.
    if (os.environ.get("JT_FAST_DEV") or "").strip().lower() not in ("", "0", "false", "off", "no"):
        config["JT_FAST_DEV"] = "1"
    return config


def build_config_fingerprint(config=None):
    """A short, stable directory name for one build configuration."""
    import hashlib
    if config is None:
        config = get_build_config()
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf8")).hexdigest()
    return "cfg" + digest[:8]


def _write_build_config(path, config):
    """Leave the knobs next to the products, so ``cfgXXXXXXXX`` can be read back.

    Written once and never rewritten: every process that lands in this
    directory computed the same fingerprint from the same values, so the file
    is either absent or already correct.
    """
    record = os.path.join(path, "build_config.json")
    if os.path.exists(record):
        return
    temporary = "%s.%d.tmp" % (record, os.getpid())
    try:
        with open(temporary, "w") as f:
            json.dump(config, f, indent=1, sort_keys=True)
        os.replace(temporary, record)
    except OSError:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def check_cache_disk_space(path, minimum_mb=None):
    """Refuse to start a build on a filesystem that cannot hold one.

    A full disk does not announce itself. The compiler writes a truncated
    object file, ``cache_compile`` still records a matching key for it, and
    what the user sees afterwards is scattered compile failures and segfaults
    in operators that have nothing to do with anything they changed -- the
    same picture a concurrently corrupted cache produces. One ``statvfs``
    before any of that turns it into a sentence.

    ``JT_MIN_FREE_SPACE_MB`` overrides the threshold; 0 disables the check.
    """
    if minimum_mb is None:
        try:
            minimum_mb = float(os.environ.get("JT_MIN_FREE_SPACE_MB", 512))
        except ValueError:
            minimum_mb = 512.0
    if minimum_mb <= 0:
        return
    try:
        st = os.statvfs(path)
    except (OSError, AttributeError, ValueError):
        # Windows, or a filesystem that will not answer. Not a reason to
        # refuse to run.
        return
    free_mb = st.f_bavail * st.f_frsize / float(1 << 20)
    if free_mb < minimum_mb:
        raise RuntimeError(
            f"only {free_mb:.0f} MB free on the filesystem holding the Jittor "
            f"cache ({path}), and a build needs at least {minimum_mb:.0f} MB. "
            f"Free some space or point JITTOR_HOME at a larger filesystem "
            f"(JT_MIN_FREE_SPACE_MB=0 disables this check). Running out of "
            f"space part-way through a build is not reported as such: it "
            f"looks like scattered compile failures and segfaults in "
            f"unrelated operators.")
    if free_mb < minimum_mb * 4:
        LOG.w(f"only {free_mb:.0f} MB free for the Jittor cache ({path}); "
              f"a cold build writes on the order of 1 GB")


# Set by find_cache_path(). Deliberately *above* the build-configuration
# directory: the lock also guards the third-party downloads (mkl, cutt, cub)
# that every configuration on this toolchain shares.
lock_path: Optional[str] = None




def cache_root():
    """``<home>/.cache/jittor`` -- everything Jittor caches lives under here."""
    return os.path.join(home(), ".cache", "jittor")


def version_dir_name():
    """First component of the build tree: ``jt<major.minor>``."""
    return "jt" + get_jittor_version().rsplit('.', 1)[0]


#: What Jittor writes directly under :func:`cache_root`, grouped by what it is.
#:
#: One description, used by :func:`find_cache_path` to build the tree and by
#: ``jittor_utils.clean_cache`` to take it apart. They used to be written out
#: independently and had drifted apart in three ways, each of which made
#: ``clean_cache`` quietly do the wrong thing:
#:
#: * it deleted ``<root>/default`` and ``<root>/master``, which stopped being
#:   top-level directories when the cache name became the *ninth* path
#:   component -- so those two lines had not removed anything in a long time;
#: * ``clean_core``'s ``jt*`` glob matched ``jtcuda`` as well, so "clean the
#:   compiled products" also deleted the bundled CUDA toolkit that
#:   ``clean_cuda`` is supposed to own;
#: * ``clean_swap`` deleted ``<root>/tmp``, which has never existed: swap
#:   files go in a ``tmp`` *inside* each build tree.
#:
#: and ``mkl``, ``msvc``, ``cutlass``, ``auto_diff`` and ``probe.json`` were
#: not reachable from any subcommand at all.
CACHE_GROUPS = (
    ("core", "compiled products, one tree per Jittor version"),
    ("cuda", "CUDA toolkits and CUDA-only third-party sources"),
    ("deps", "third-party archives every build on this machine shares"),
    ("dataset", "downloaded datasets"),
    ("probe", "remembered toolchain probe results"),
    ("swap", "swap files, which live inside the build trees"),
)

#: Names owned by a group other than ``core``. ``core`` is "every build tree",
#: which is ``jt*`` minus these -- spelling that out is what keeps ``jtcuda``
#: and ``jtnvcc`` from being deleted as though they were build trees.
_CACHE_GROUP_NAMES = {
    "cuda": ("jtcuda", "jtnvcc", "cutt", "cub", "nccl", "cutlass"),
    "deps": ("mkl", "msvc", "torch-shim", "auto_diff"),
    "dataset": ("dataset",),
    "probe": ("probe.json",),
}


def cache_group_paths(group, root=None):
    """Absolute paths a ``clean_cache`` subcommand should remove."""
    root = root or cache_root()
    if group == "core":
        owned: Set[str] = set()
        for names in _CACHE_GROUP_NAMES.values():
            owned.update(names)
        return sorted(
            os.path.join(root, name)
            for name in _listdir(root)
            if name.startswith("jt") and name not in owned)
    if group == "swap":
        # Inside each build tree, at whatever depth the configuration and
        # CUDA-key components put it.
        found = []
        for tree in cache_group_paths("core", root):
            for current, directories, _ in os.walk(tree):
                if os.path.basename(current) == "tmp":
                    found.append(current)
                    directories[:] = []
        return sorted(found)
    return [os.path.join(root, name)
            for name in _CACHE_GROUP_NAMES.get(group, ())]


def _listdir(path):
    try:
        return os.listdir(path)
    except OSError:
        return []


def _read_target_arch(cc):
    """Exactly what this compiler turns ``-march=native`` into, as text.

    ``-march=native`` is added to every CPU compile, so the machine's
    instruction set is part of what the products are -- but the cache path used
    to encode the CPU as the first 14 characters of its ``model name`` plus two
    hash characters. That is wrong in both directions: two machines with the
    same marketing name but different microcode or a different microarchitecture
    revision share a directory and can be handed an illegal instruction, while
    the *hostname* (which changes nothing about the code) was in the path and
    made every node of a cluster rebuild from scratch.

    Asking the compiler removes the guesswork: this is the concrete
    ``-march=``/``-mtune=`` and the state of every target feature.
    """
    # In the C locale, always. The per-feature state is printed through
    # gettext ("[enabled]" / "[\u542f\u7528]"), this text is hashed into the
    # cache directory name, and hashing a translation made the same compiler
    # on the same CPU own two caches. See
    # tests/build/test_build_config_cache.py.
    locale = c_locale_environment()
    out = run_cmd(f'"{cc}" -march=native -Q --help=target', env=locale)
    lines = [line.strip() for line in out.splitlines()
             if line.strip().startswith("-m")]
    if lines:
        return "\n".join(lines)
    # clang has no -Q --help=target; its cc1 line carries the same facts.
    out = run_cmd(f'"{cc}" -march=native -E -v - < /dev/null', env=locale)
    for line in out.splitlines():
        if "-target-cpu" in line or "cc1" in line:
            return line.strip()
    raise RuntimeError("could not read the -march=native expansion from " + cc)


def _cpu_fingerprint():
    """What identifies this CPU cheaply enough to check on every import.

    The ``-march=native`` expansion is memoised in the home's probe.json, and a
    home is routinely shared between machines -- a cluster's shared filesystem,
    a CI build cache restored onto whichever runner picked the job up. Keyed on
    the compiler alone, the first machine's answer was handed to every other
    one: they all landed in its cache directory and loaded products built for
    its instruction set, which is SIGILL on a CPU without (say) AVX-512.
    """
    model = flags = ""
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if not model and line.startswith("model name"):
                    model = line.split(":", 1)[-1].strip()
                elif not flags and line.startswith("flags"):
                    flags = line.split(":", 1)[-1].strip()
                if model and flags:
                    break
    except OSError:
        pass
    import hashlib
    text = (model or get_cpu_version()) + "\n" + flags
    return hashlib.sha256(text.encode("utf8")).hexdigest()[:16]


def target_arch_key(cc=None):
    """A short, stable directory component for this machine's instruction set.

    Falls back to the CPU model string when the compiler cannot be asked, which
    is no worse than what the path used to carry.
    """
    cc = cc or cc_path
    if not cc or cc_type == "cl" or platform.machine() not in ("x86_64", "AMD64"):
        return short(get_cpu_version())
    try:
        # The slot is named for *how* the answer is obtained, not just for the
        # compiler. probe.json is keyed on the compiler alone, so a home that
        # memoised a translated expansion would keep answering out of it --
        # target_arch_key() and its own cache would disagree, and the machine
        # would stay on whichever directory the first locale to ask picked.
        # Renaming the slot re-probes once per home and lands every one of them
        # on the same key.
        expansion = probe.cached("target_arch:c-locale:" + resolve_exe(cc),
                                 [resolve_exe(cc)],
                                 lambda: _read_target_arch(cc),
                                 extra=_cpu_fingerprint())
    except Exception as error:
        LOG.v(f"could not read the -march=native expansion: {error}")
        return short(get_cpu_version())
    import hashlib
    # 10 hex digits keeps the whole component under short()'s 14-character
    # limit, so it survives into the path intact rather than being truncated
    # and re-hashed.
    return "arch" + hashlib.sha256(expansion.encode("utf8")).hexdigest()[:10]


def find_cache_path():
    global lock_path
    path = home()
    # jittor version key
    jtv = version_dir_name()
    # cc version key
    ccv = cc_type+get_version(cc_path)[1:-1] \
        if cc_type != "cl" else cc_type
    # os version key. Deliberately without platform.node(): the hostname
    # changes nothing about the compiled products, and having it here meant
    # every node of a cluster rebuilt the whole framework instead of sharing
    # one cache on a shared filesystem.
    osv = platform.platform()
    if len(osv)>14:
        osv = osv[:14] + 'x'+get_str_hash(osv)[:2]
    # py version
    pyv = "py"+platform.python_version()
    # what -march=native actually expands to, rather than the CPU's name
    cpuv = target_arch_key()
    # Which checkout this is. Four hex digits is a 65536-slot space that two
    # parallel worktrees can collide in -- and a collision means two different
    # source trees sharing one cache directory, which presents as products
    # rebuilding for no reason or, worse, not rebuilding when they should.
    # Keep the established checkout cache key across the physical build move.
    # The standalone entry point remains beside the jittor package in both
    # checkouts and installations, independent of this implementation's depth.
    python_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    bootstrap_path = os.path.join(python_root, "jittor_utils", "__init__.py")
    jittor_path_key = get_str_hash(bootstrap_path)[:12]
    dirs = [".cache", "jittor", jtv, ccv, pyv, osv, cpuv, jittor_path_key]
    dirs = list(map(short, dirs))
    # An explicitly named isolation slot, and nothing else.
    #
    # This used to default to the current git branch, which coupled the cache
    # to something that has no bearing on what gets compiled. Switching
    # branches rebuilt everything from scratch instead of letting
    # cache_compile's content hashes rebuild only what changed; a detached HEAD
    # walked off the end of a for/else and produced a cache named after
    # whatever the last line of `git branch` happened to be; and a pip install
    # that landed inside somebody's git repository silently inherited that
    # repository's branch name. Nothing is lost by dropping it: two checkouts
    # are already kept apart by jittor_path_key above, and two branches in one
    # checkout *should* share a cache and rebuild incrementally.
    cache_name = build_env("cache_name", "default")
    for c in " (){}": cache_name = cache_name.replace(c, "_")
    if build_flag("debug"):
        dirs[-1] += "_debug"
    for name in os.path.normpath(cache_name).split(os.path.sep):
        dirs.append(name)
    # Deliberately not written back into os.environ: an import that mutates the
    # environment changes the behaviour of every child process the user starts
    # afterwards, and did so differently depending on whether the parent had
    # imported jittor.
    LOG.v("cache_name: ", cache_name)
    path = os.path.join(path, *dirs)
    lock_path = os.path.abspath(os.path.join(path, os.pardir, "jittor.lock"))
    config = get_build_config()
    path = os.path.join(path, build_config_fingerprint(config))
    os.makedirs(path, exist_ok=True)
    check_cache_disk_space(path)
    _write_build_config(path, config)
    if path not in sys.path:
        sys.path.append(path)
    return path

def resolve_exe(name):
    """Absolute path of the tool a probe is about, so it can be stamped."""
    if os.path.sep in name or (os.altsep and os.altsep in name):
        return name
    return shutil.which(name) or name


def get_version(output):
    """``--version`` of a tool, remembered until that tool's file changes.

    Six of these were ``nvcc --version``, one per CUDA library, every import.
    """
    tool = resolve_exe(output)
    answer = probe.cached("version:" + tool, [tool],
                          lambda: _read_version_record(output))
    if isinstance(answer, dict):
        raise RuntimeError(answer["error"])
    return answer


def _read_version_record(output):
    """The version, or the failure to read one -- both are states of the tool's
    file and both are remembered under its stamp. Otherwise every import
    re-spawns a subprocess that failed last time and will fail the same way
    until the file changes (a broken ``mpicc`` wrapper on PATH did exactly
    that)."""
    try:
        return _read_version(output)
    except Exception as error:
        return {"error": "%s: %s" % (type(error).__name__, error)}


def _read_version(output):
    if output.endswith("mpicc"):
        version = run_cmd(f"\"{output}\" --showme:version")
    elif os.name == 'nt' and (
        output.endswith("cl") or output.endswith("cl.exe")):
        version = run_cmd(output)
    else:
        version = run_cmd(f"\"{output}\" --version")
    v = re.findall("[0-9]+\\.[0-9]+\\.[0-9]+", version)
    if len(v) == 0:
        v = re.findall("[0-9]+\\.[0-9]+", version)
    if len(v) == 0:
        raise RuntimeError(
            f"could not read a version number out of {output!r}'s output: "
            f"{version!r}. Jittor puts this version in the cache directory "
            f"name, so it cannot continue without it.")
    if 'clang' in version and platform.system() == 'Darwin':
        version = "("+v[-3]+")"
    else:
        version = "("+v[-1]+")"
    return version

def get_int_version(output):
    ver = get_version(output)
    ver = ver[1:-1].split('.')
    ver = tuple(( int(v) for v in ver ))
    return ver

def find_exe(name, check_version=True, silent=False):
    output = shutil.which(name)
    if not output:
        if name == "g++" and platform.system() == "Linux":
            from jittor_utils import cuda_wheel as _cuda_wheel
            raise RuntimeError(
                "g++ not found. Install a system C++ compiler (e.g. `apt install g++` "
                "or `dnf install gcc-c++`), or without root install Jittor's relocatable "
                f"GCC wheel: `pip install jittor-gcc --extra-index-url {_cuda_wheel.JITTOR_WHL_INDEX_URL}`"
            )
        raise RuntimeError(f"{name} not found")
    if check_version:
        version = get_version(name)
    else:
        version = ""
    if not silent:
        LOG.i(f"Found {name}{version} at {output}.")
    return output

#: "Not configured" for a build variable whose empty value is meaningful.
#: ``nvcc_path=""`` is the documented way to force a CPU-only build, so it must
#: not read as "go and look for nvcc".
_UNSET = object()


def check_configured_exe(name, path, bname):
    """Raise, naming the variable, when a configured tool path cannot run.

    Running it anyway fails as ``Run cmd failed: "<path>" --version`` after a
    shell's "not found", which names neither the variable nor the fix.
    """
    if shutil.which(path):
        return
    variable = env_config.resolved().get(
        name, (env_config.prefixed_name(name, "build"),))[0]
    problem = ("is not an executable file" if os.path.isfile(path)
               else "does not exist")
    raise RuntimeError(
        f"{variable}={path} {problem}. Point it at {bname}, or unset it to let "
        f"Jittor search for one.")


def env_or_find(name, bname, silent=False):
    path = build_env(name, _UNSET)
    if path is not _UNSET:
        if path != "":
            check_configured_exe(name, path, bname)
            version = get_version(path)
            if not silent:
                LOG.i(f"Found {bname}{version} at {path}")
        return path
    return find_exe(bname, silent=silent)

def env_or_try_find(name, bname):
    path = build_env(name, _UNSET)
    if path is not _UNSET:
        if path != "":
            check_configured_exe(name, path, bname)
            version = get_version(path)
            LOG.i(f"Found {bname}{version} at {path}")
        return path
    return try_find_exe(bname)

def try_find_exe(*args):
    try:
        return find_exe(*args)
    except RuntimeError:
        LOG.v(f"{args[0]} not found.")
        return ""

def get_cc_type(cc_path):
    bname = os.path.basename(cc_path)
    if "clang" in bname: return "clang"
    if "icc" in bname or "icpc" in bname: return "icc"
    if "g++" in bname: return "g++"
    if "cl" in bname: return "cl"
    LOG.f(f"Unknown cc type: {bname}")

def get_py3_link_path():
    py3_link_path = os.path.join(
            os.path.dirname(sys.executable),
            "libs",
    )
    if not os.path.exists(py3_link_path):
        candidate = [os.path.dirname(sys.executable)] + sys.path
        for p in candidate:
            p = os.path.join(p, "libs")
            if os.path.exists(p):
                py3_link_path = p
                break
    return py3_link_path

def get_py3_config_path():
    global _py3_config_path
    if _py3_config_path:
        return _py3_config_path

    if os.name == 'nt':
        return None
    else:
        # Search python3.x-config
        # Note:
        #   This may be called via c++ console. In that case, sys.executable will
        #   be a path to the executable file, rather than python. So, we cannot infer
        #   python-config path only from sys.executable.
        #   To address this issue, we add predefined paths to search,
        #       - Linux: /usr/bin/python3.x-config
        #       - macOS:
        #           - shiped with macOS 13: /Library/Developer/CommandLineTools/Library/Frameworks/
        #                                   Python3.framework/Versions/3.x/lib/python3.x/config-3.x-darwin/python-config.py
        #           - installed via homebrew: /usr/local/bin/python3.x-config
        #   There may be issues under other cases, e.g., installed via conda.
        py3_config_paths = [
            os.path.dirname(sys.executable) + f"/python3.{sys.version_info.minor}-config",
            sys.executable + "-config",
            os.path.dirname(sys.executable) + "/python3-config",
        ]
        # A venv may use a base interpreter whose config helper is outside the
        # venv, as with uv-managed CPython installations. Ask Python where its
        # matching installation keeps the helper before trying system paths.
        try:
            import sysconfig
            config_bindir = sysconfig.get_config_var("BINDIR")
        except (ImportError, TypeError):
            config_bindir = None
        if config_bindir:
            py3_config_paths.extend([
                os.path.join(config_bindir, f"python3.{sys.version_info.minor}-config"),
                os.path.join(config_bindir, "python3-config"),
            ])
        py3_config_paths.extend([
            f"/usr/bin/python3.{sys.version_info.minor}-config",
            f"/usr/local/bin/python3.{sys.version_info.minor}-config",
        ])
        if platform.system() == "Darwin":
            if "homebrew" in sys.executable:
                py3_config_paths.append(f'/opt/homebrew/bin/python3.{sys.version_info.minor}-config')
            else:
                py3_config_paths.append(f'/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/'\
                                        f'Versions/3.{sys.version_info.minor}/lib/python3.{sys.version_info.minor}/'\
                                        f'config-3.{sys.version_info.minor}-darwin/python-config.py')

        configured = build_env("python_config_path")
        if configured is not None:
            py3_config_paths.insert(0, configured)

        for py3_config_path in py3_config_paths:
            if os.path.isfile(py3_config_path):
                break
        else:
            raise RuntimeError(f"python3.{sys.version_info.minor}-config "
                f"not found in {py3_config_paths}, please specify "
                f"environment variable 'JT_BUILD_PYTHON_CONFIG_PATH',"
                f" or install python3.{sys.version_info.minor}-dev")
        _py3_config_path = py3_config_path
        return py3_config_path

def get_py3_include_path():
    global _py3_include_path
    if _py3_include_path:
        return _py3_include_path

    if os.name == 'nt':
        # Windows
        sys.executable = sys.executable.lower()
        candidate = [os.path.dirname(sys.executable)] + sys.path
        for p in candidate:
            include_path = os.path.join(p, "include")
            if os.path.exists(include_path):
                break
        else:
            raise RuntimeError("Python include path not found. please report this bug to us.")
        _py3_include_path = '-I"' + include_path + '"'
    else:
        config_path = get_py3_config_path()
        includes = probe.cached(
            "py3_includes:" + config_path, [config_path, sys.executable],
            lambda: run_cmd(config_path+" --includes"))

        # macOS (>=13) is shiped with a fake python3-config which outputs wrong include paths
        # check the include paths and fix them
        if platform.system() == "Darwin":
            is_real_path = False
            for include_path in includes.strip().split():
                if os.path.exists(include_path[2:]):
                    is_real_path = True
            if not is_real_path:
                includes = f"-I/Library/Developer/CommandLineTools/Library/Frameworks/"\
                           f"Python3.framework/Versions/3.{sys.version_info.minor}/Headers"
        _py3_include_path = includes
    return _py3_include_path


def get_py3_extension_suffix():
    global _py3_extension_suffix
    if _py3_extension_suffix:
        return _py3_extension_suffix

    if os.name == 'nt':
        # Windows
        _py3_extension_suffix = f".cp3{sys.version_info.minor}-win_amd64.pyd"
    else:
        config_path = get_py3_config_path()
        _py3_extension_suffix = probe.cached(
            "py3_extension_suffix:" + config_path,
            [config_path, sys.executable],
            lambda: run_cmd(config_path+" --extension-suffix"))
    return _py3_extension_suffix

def get_total_mem():
    if sys.platform == "win32":
        from ctypes import Structure, c_int32, c_uint64, sizeof, byref, windll
        class MemoryStatusEx(Structure):
            _fields_ = [
                ('length', c_int32),
                ('memoryLoad', c_int32),
                ('totalPhys', c_uint64),
                ('availPhys', c_uint64),
                ('totalPageFile', c_uint64),
                ('availPageFile', c_uint64),
                ('totalVirtual', c_uint64),
                ('availVirtual', c_uint64),
                ('availExtendedVirtual', c_uint64)]
            def __init__(self):
                self.length = sizeof(self)
        m = MemoryStatusEx()
        assert windll.kernel32.GlobalMemoryStatusEx(byref(m))
        return m.totalPhys
    else:
        memory = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        if platform.system() == 'Linux':
            from .cgroup import limit_memory
            memory = limit_memory(memory)
        return memory

def dirty_fix_pytorch_runtime_error():
    ''' This funtion should be called before pytorch.

    Example::

        import jittor as jt
        jt.dirty_fix_pytorch_runtime_error()
        import torch
    '''
    import os, platform

    if platform.system() == 'Linux':
        import jittor_utils
        # RTLD_DEEPBIND is incompatible with sanitizer runtimes
        # (sanitizers#611); JITTOR_NO_DEEPBIND=1 drops it for an ASan run.
        flags = os.RTLD_GLOBAL | os.RTLD_NOW
        if not os.environ.get("JITTOR_NO_DEEPBIND"):
            flags |= getattr(os, "RTLD_DEEPBIND", 0)
        with jittor_utils.import_scope(flags):
            __import__("torch")

is_in_ipynb = in_ipynb()
#: The compiled jit_utils_core extension, or None until it is imported.
#: Any rather than ModuleType: callers reach for attributes that only exist
#: on the compiled module. A type comment, not an annotation: Python 3.7
#: rejects annotating a module name after a function above declared it
#: ``global`` ("annotated name 'cc' can't be global").
cc = None  # type: Any
LOG = Logwrapper()

check_msvc_install = False
msvc_path = ""
if os.name == 'nt' and build_env("cc_path", "") == "":
    msvc_path = os.path.join(home(), ".cache", "jittor", "msvc")
    cc_path = os.path.join(msvc_path, "VC", r"_\_\_\_\_\bin", "cl.exe")
    check_msvc_install = True
elif platform.system() == "Darwin":
    # macOS has a fake "g++" which is actually clang++, so we search clang.
    cc_path = env_or_find('cc_path', 'clang++', silent=True)
else:
    if build_env('cc_path', _UNSET) is _UNSET:
        from jittor_utils import cuda_wheel as _cuda_wheel
        cc_path = _cuda_wheel.discover_jittor_gcc() or ""
    else:
        cc_path = ""
    if not cc_path:
        cc_path = env_or_find('cc_path', 'g++', silent=True)
# Keep the resolved compiler in this module's configuration.  Importing
# jittor_utils must not alter the caller's environment; callers that spawn
# tools should construct an explicit environment from ``cc_path``.
cc_type = get_cc_type(cc_path)
cache_path = find_cache_path()

# Type comments for the reason given at ``cc`` above.
_py3_config_path = None  # type: Optional[str]
_py3_include_path = None  # type: Optional[str]
_py3_extension_suffix = None  # type: Optional[str]
# NOTE: this used to be
#     ssl._create_default_https_context = ssl._create_unverified_context
# with no condition and no way to turn it off. That statement does not affect
# jittor's downloads; it affects *every* use of stdlib ssl anywhere in the
# process, including the user's own HTTPS calls made later, silently and for
# the lifetime of the interpreter. A framework cannot make that decision on
# an application's behalf. If certificate verification fails on your machine,
# point SSL_CERT_FILE / SSL_CERT_DIR at your CA bundle (or install certifi),
# which affects this process's downloads without disarming anyone else's.

try:
    import sys
    sys.setrecursionlimit(10**6)
    if os.name != 'nt':
        import resource
        resource.setrlimit(resource.RLIMIT_STACK, (2**29,-1))
except (ValueError, OSError):
    # A hard limit below the request; the default stack is used.
    pass

if os.name == 'nt':
    if check_msvc_install:
        if not os.path.isfile(cc_path):
            from jittor_utils import install_msvc
            install_msvc.install(msvc_path)
    mpath = os.path.join(home(), ".cache", "jittor", "msvc")
    if cc_path.startswith(mpath):
        msvc_path = mpath
    os.RTLD_NOW = os.RTLD_GLOBAL = os.RTLD_DEEPBIND = 0
    path = os.path.dirname(cc_path).replace('/', '\\')
    if path:
        sys.path.insert(0, path)
        os.environ["PATH"] = path+';'+os.environ["PATH"]
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(path)

_module_build_services = None


def configure_module_build(services):
    global _module_build_services
    _module_build_services = services

from . import lock
@lock.lock_scope()
def compile_module(source, flags, *, services=None):
    """
    quick c extension:
    Example:

        import jittor as jt

        import jittor_utils
        import jittor.compiler as compiler


        mod = jittor_utils.compile_module('''
        #include "core/common.h"
        namespace jittor {
        // @pyjt(hello)
        string hello(const string& src) {
            LOGir << "hello" << src;
        }
        }''', compiler.cc_flags)

        mod.hello("aaa")

    """
    services = services or _module_build_services
    if services is None:
        raise RuntimeError(
            "compile_module requires explicit ModuleBuildServices; import jittor "
            "first to install its binding generator and compiler configuration")
    module_cache_path = services.cache_path
    tmp_path = os.path.join(module_cache_path, "tmp")
    os.makedirs(tmp_path, exist_ok=True)
    hash = "hash_" + get_str_hash(source)
    so = get_py3_extension_suffix()
    header_name = os.path.join(tmp_path, hash+".h")
    source_name = os.path.join(tmp_path, hash+".cc")
    lib_name = hash+so
    with open(header_name, "w", encoding="utf8") as f:
        f.write(source)
    ok = services.compile_single(header_name, source_name)
    assert ok, "no pyjt interface found"

    entry_src = f'''
static void init_module(PyModuleDef* mdef, PyObject* m) {{
    mdef->m_doc = "generated py jittor_utils.compile_module";
    jittor::pyjt_def_{hash}(m);
}}
PYJT_MODULE_INIT({hash});
// Keep one translation unit: a shared -MF file for two compiler inputs
// otherwise contains only the last input's headers.
#include "bindings/pyjt/py_arg_printer.cc"
    '''
    with open(source_name, "r", encoding="utf8") as f:
        src = f.read()
    with open(source_name, "w", encoding="utf8") as f:
        f.write(src + entry_src)
    do_compile([services.fix_flags(
        f"\"{services.cc_path}\" \"{source_name}\" {flags} "
        f"-o \"{module_cache_path+'/'+lib_name}\" "),
        module_cache_path, services.jittor_path])
    # use __import__ (returns the module object) rather than
    # `exec("import X"); locals()["X"]`: since Python 3.13 (PEP 667) exec() no
    # longer leaks names into an optimized function's locals(), so the old
    # pattern raised KeyError on 3.13.
    with lock.unlock_scope():
        try:
            with import_scope(os.RTLD_GLOBAL | os.RTLD_NOW):
                mod = __import__(hash)
        except Exception:
            with import_scope(os.RTLD_GLOBAL | os.RTLD_LAZY):
                mod = __import__(hash)

    return mod

class time_scope:
    def __init__(self, name):
        self.name = name
    def __enter__(self):
        self.start_time = time.time()
    def __exit__(self, *exc):
        self.end_time = time.time()
        self.execution_time = self.end_time - self.start_time
        print(f"exec[{self.name}] time: {self.execution_time}s")
    def __call__(self, func):
        def inner(*args, **kw):
            with self:
                ret = func(*args, **kw)
            return ret
        return inner
