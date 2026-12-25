"""Log capture, profiling, distributed scopes and process cleanup."""

import sys
import traceback

import jittor_core as core
from jittor_core import sync_all
from jittor_utils import dirty_fix_pytorch_runtime_error

from . import flags as _flag_state
from .flags import _call_no_record_scope, flag_scope

_core_profiler = core.profiler


single_log_capture = None

class log_capture_scope(_call_no_record_scope):
    """log capture scope

    Example::

        with jt.log_capture_scope(log_v=0) as logs:
            LOG.v("...")
        print(logs)
    """
    def __init__(self, **jt_flags):
        jt_flags["use_parallel_op_compiler"] = 0
        self.fs = flag_scope(**jt_flags)

    def __enter__(self):
        import jittor as jt
        from jittor.compiler import LOG

        global single_log_capture
        assert not single_log_capture
        single_log_capture = jt.single_log_capture = True
        self.logs = []
        LOG.log_capture_start()
        try:
            self.fs.__enter__()
            if "log_v" in self.fs.jt_flags:
                LOG.log_v = self.fs.jt_flags["log_v"]
            return self.logs
        except:
            LOG.log_capture_stop()
            single_log_capture = jt.single_log_capture = None
            raise

    def __exit__(self, *exc):
        import jittor as jt
        from jittor.compiler import LOG

        global single_log_capture
        self.fs.__exit__(*exc)
        if "log_v" in self.fs.jt_flags:
            LOG.log_v = _flag_state.flags.log_v
        LOG.log_capture_stop()
        self.logs.extend(LOG.log_capture_read())
        single_log_capture = jt.single_log_capture = None


class profile_scope(_call_no_record_scope):
    """Per-operator kernel micro-benchmark.

    Every operator executed in the scope is timed on its own: the device is
    synchronized after it (and it is re-run ``rerun`` times after ``warmup``
    runs), so the report answers "how long does this kernel take in
    isolation". It does not describe a step: the synchronization serializes
    host and device, so the scope's own wall time and the report's totals are
    not the step's. For where a step's time and memory go -- host split,
    device kernels, memory at the peak -- use :func:`jittor.profile`.

    Device-graph launches (``jt.graph_replay``) bypass the executor and are
    not in this report.

    example::

        with jt.profile_scope() as report:
            ......
        print(report)
    """
    def __init__(self, warmup=0, rerun=0, **jt_flags):
        # `auto_flush_ops` launches everything pending once that many operators
        # have been built, without waiting for the device. Work built *inside*
        # this scope would then be launched by the flush rather than by the
        # caller's sync, and the report would be missing exactly the operators
        # the caller opened the scope to see (KI-EXEC-002). Off for the
        # duration unless the caller says otherwise -- profiling is a
        # measurement, and the pipelining it would measure is not the thing
        # being asked about.
        jt_flags.setdefault("auto_flush_ops", 0)
        self.fs = flag_scope(**jt_flags)
        self.warmup = warmup
        self.rerun = rerun

    def __enter__(self):
        assert not _flag_state.flags.profiler_enable
        self.report = []
        self._graph_launches = core.graph_launch_count()
        fs_entered = False
        try:
            self.fs.__enter__()
            fs_entered = True
            _core_profiler.start(self.warmup, self.rerun)
            return self.report
        except:
            _core_profiler.stop()
            if fs_entered:
                self.fs.__exit__(*sys.exc_info())
            raise

    def __exit__(self, *exc):
        try:
            _core_profiler.stop()
            self.report.extend(_core_profiler.report())
        finally:
            self.fs.__exit__(*exc)
        # A report with a header and no operators is not "it ran fast"; it is
        # "nothing was measured", and the two used to be indistinguishable.
        # Anything dividing by the total then gets a zero -- which is how
        # KI-EXEC-002 was found, as a ZeroDivisionError in a bandwidth
        # calculation that named neither the profiler nor the cause.
        launches = core.graph_launch_count() - self._graph_launches
        if exc[0] is None and len(self.report) <= 1 and launches:
            import warnings
            warnings.warn(
                "profile_scope recorded no operators, but %d device-graph "
                "launch(es) ran in the scope: a replayed graph (jt.graph_replay) "
                "runs without the executor, so this per-operator report cannot "
                "see it. Use jt.profile() to profile replayed steps." % launches,
                RuntimeWarning, stacklevel=2)
        elif exc[0] is None and len(self.report) <= 1:
            import warnings
            warnings.warn(
                "profile_scope recorded no operators. The work was most "
                "likely executed before the scope opened: jittor builds its "
                "graph lazily, but `auto_flush_ops` launches pending work "
                "during construction, so a graph built before `with "
                "jt.profile_scope()` may already have run by the time the "
                "scope starts. Build the graph inside the scope, or set "
                "jt.flags.auto_flush_ops = 0 around the construction as well "
                "(KI-EXEC-002).",
                RuntimeWarning, stacklevel=2)


class profile_mark(_call_no_record_scope):
    def __init__(self, mark_name: str):
        ''' profiler mark is used for profiling part of code,

        Example::

        a = jt.rand(1000,1000)
        b = jt.rand(1000,1000)
        jt.sync_all()
        results = []
        with jt.profile_scope() as rep:
            results.append(jt.matmul(a, b))
            with jt.profile_mark("mark1"):
                results.append(jt.matmul(a, b))
                with jt.profile_mark("mark2"):
                    results.append(jt.matmul(a, b))
            with jt.profile_mark("mark3"):
                results.append(jt.matmul(a, b))
            results.append(jt.matmul(a, b))

        Output::

        Total time:    46.8ms
        Total Memory Access:    57.2MB
        [Mark mark3] time:       9ms
        [Mark mark2] time:    8.28ms
        [Mark mark1] time:    17.7ms

        '''
        self.mark_name = mark_name
    def __enter__(self):
        self.options = dict(_flag_state.flags.compile_options)
        new_options = dict(self.options)
        prev_marks = "_marks:"
        for x in self.options:
            if x.startswith(prev_marks):
                prev_marks = x
                del new_options[x]
        new_marks = prev_marks + self.mark_name + ','
        new_options[new_marks] = 1
        _flag_state.flags.compile_options = new_options

    def __exit__(self, *exc):
        _flag_state.flags.compile_options = self.options

class __single_process_scope:
    def __init__(self, rank=0):
        self.rank = rank

    def __enter__(self):
        from jittor import compile_extern

        # compile_extern owns in_mpi; this module used to keep its own copy
        # (pulled in by `from jittor import *` at import time) and mutate that
        # alongside, so a later correction to compile_extern.in_mpi left this
        # copy stale and mpi_param_broadcast() below silently did nothing. 6.B15.
        self.bk_in_mpi = compile_extern.in_mpi
        mpi = self._mpi = compile_extern.get_library("mpi")
        if mpi:
            self.bk_mpi_state = mpi.get_state()
        if not self.bk_in_mpi:
            return True

        ret = self.rank == mpi.world_rank()
        compile_extern.in_mpi = False
        mpi.set_state(False)
        return ret

    def __exit__(self, *exc):
        from jittor import compile_extern

        compile_extern.in_mpi = self.bk_in_mpi
        mpi = self._mpi
        if mpi:
            mpi.set_state(self.bk_mpi_state)

def single_process_scope(rank=0):
    """ single_process_scope

    Code in this scope will only be executed by single process.

    All the mpi code inside this scope will have not affect.
    mpi.world_rank() and mpi.local_rank() will return 0, world_size() will return 1,

    example::

        @jt.single_process_scope(rank=0)
        def xxx():
            ...
    """
    def outer(func):
        def inner(*args, **kw):
            ret = None
            sync_all()
            with __single_process_scope(rank) as flag:
                if flag:
                    ret = func(*args, **kw)
            return ret
        return inner
    return outer

def clean():
    import gc
    # make sure python do a full collection
    gc.collect()
    core.gc()

def liveness_info():
    return {
        "hold_vars": core.number_of_hold_vars(),
        "lived_vars": core.number_of_lived_vars(),
        "lived_ops": core.number_of_lived_ops(),
    }


def display_memory_info():
    import inspect, os
    f = inspect.currentframe()
    fileline = inspect.getframeinfo(f.f_back)
    fileline = f"{os.path.basename(fileline.filename)}:{fileline.lineno}"
    core.display_memory_info(fileline)

class ExitHooks(object):
    def __init__(self):
        self.exit_code = None
        self.exception = None

    def hook(self):
        self._orig_exit = sys.exit
        sys.exit = self.exit
        sys.excepthook = self.exc_handler

    def exit(self, code=0):
        self.exit_code = code
        self._orig_exit(code)

    def exc_handler(self, exc_type, exc, *args):
        self.exception = exc
        traceback.print_exception(exc_type, exc, *args)

hooks = ExitHooks()

def jittor_exit():
    # Only on a successful exit: a failing one has already said why, and
    # waiting on a broken device then would only bury that under a second
    # report. `jt.sync_all(True)` is not the wait wanted either -- it would run
    # every lazy Var the program built and never read.
    clean_exit = hooks.exception is None and hooks.exit_code in (None, 0)
    if clean_exit:
        try:
            core._wait_for_devices()
        except Exception as error:
            _exit_on_unreported_device_error(error)
    # Do not import new runtime modules at exit. A globally held GraphReplay
    # can outlive this native cleanup; retire existing captures without a
    # final execution while their native library resources are still valid.
    replay = sys.modules.get("jittor._runtime.graph_replay")
    try:
        if replay is not None:
            replay._prepare_runtime_exit(clean_exit)
    finally:
        core.cleanup()


def _exit_on_unreported_device_error(error):
    """A kernel failed after the last read of its results.

    `Var.sync()` and `jt.sync_all()` only hand the work to the device, so
    nothing raised, and the process was about to exit 0 with every result
    computed on the device after the fault silently wrong. Say so and exit 1.
    The teardown that would follow only fails on the lost context, so skip it.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    sys.stderr.write(
        "jittor: the program finished, but a device error was still pending "
        "and is reported only now. `Var.sync()` and `jt.sync_all()` do not "
        "wait for the device, and no later read of a result did; results "
        "computed on the device since the failing operator are wrong. Call "
        "`jt.sync_all(True)` where the work must be finished to see the error "
        "there.\n%s: %s\n" % (type(error).__qualname__, error))
    sys.stderr.flush()
    import os
    os._exit(1)

# Bootstrap registers hooks.hook() and atexit.register(jittor_exit) only
# after composing the native API, preserving the original installation order.
