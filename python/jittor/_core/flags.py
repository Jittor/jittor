"""Native flag scopes and their single shared runtime state."""

import functools as _functools
import sys as _sys

import jittor_core as core
from jittor_core import Var, sync_all

from jittor._runtime.state import RuntimeContext, RuntimeState


class _call_no_record_scope:
    def __enter__(self): pass
    def __exit__(self, *exc): pass

    def _new_scope(self):
        """A fresh scope object for one decorated call.

        ``__call__`` used to close over ``self`` and re-enter that one instance
        on every call, which is half of why ``@jt.no_grad()`` leaked: a
        recursive call re-entered the same object. Scopes that keep no
        per-entry state can go on returning ``self``; :class:`flag_scope`
        overrides this.
        """
        return self

    def __call__(self, func):
        @_functools.wraps(func)
        def inner(*args, **kw):
            with self._new_scope():
                ret = func(*args, **kw)
            return ret
        return inner

class flag_scope(_call_no_record_scope):
    """Set jittor flags for the duration of a ``with`` block or a call.

    The saved values live on a **stack**, not on a single attribute. With one
    attribute, entering the same scope object twice without leaving it in
    between overwrote the outer entry's backup with the inner one's, and the
    outer ``__exit__`` then "restored" the inner scope's values -- permanently.

    That is not an exotic case: ``__call__`` decorates a function with one
    scope instance, so ``@jt.no_grad()`` on a **recursive** function hits it on
    the first recursive call. The outer frame saved ``no_grad=0``, the inner
    frame overwrote that backup with ``no_grad=1`` (already inside the scope),
    and on the way out the process was left with ``no_grad=1`` for good --
    every subsequent ``jt.grad`` silently returning zeros, no error, training
    loss simply not moving.
    """

    def __init__(self, **jt_flags):
        self.jt_flags = jt_flags
        # one entry per active __enter__, so nesting and recursion compose
        self._flags_bk_stack = []

    def _new_scope(self):
        # a decorated call gets its own scope object as well as its own stack
        # entry; both are needed for reentrancy across threads and generators
        return type(self)(**self.jt_flags)

    def _flush_if_device_changes(self, wanted):
        """Run everything still pending before the device flag moves.

        Execution is lazy, so an op built inside ``flag_scope(use_cuda=1)`` can
        still be pending when the scope restores the old value, and it then runs
        on the other device -- with an op that has no CPU version (a bfloat16
        cast, say) that is a hard failure, and with one that has both it is a
        silent device switch. Only a scope that actually moves ``use_cuda`` pays
        for this, and such a scope is a device boundary anyway.
        """
        # Compare device mode without constructing scalar tensor operations.
        if not any(key in self.jt_flags for key in ("use_cuda", "use_acl")):
            return
        current = getattr(flags, "use_cuda")
        if (current != 0) == (wanted != 0):
            return
        sync_all()

    def __enter__(self):
        jt_flags = self.jt_flags
        if "use_cuda" not in jt_flags and "use_acl" not in jt_flags:
            # Most scopes set no device flag -- `no_grad`, `compile_options`
            # around a `jt.code` -- and for them the device steps below are
            # no-ops: nothing to push, nothing to flush. This is the same
            # sequence without them; it runs around every such op.
            flags_bk = {}
            self._flags_bk_stack.append([flags_bk, None])
            try:
                if len(jt_flags) == 1:
                    # A lone flag cannot alias another one, so there is no
                    # snapshot to take before the write.
                    for k, v in jt_flags.items():
                        origin = getattr(flags, k)
                        if not isinstance(origin, dict) and origin == v:
                            return
                        flags_bk[k] = origin
                        if isinstance(origin, dict):
                            for ok, ov in origin.items():
                                if ok not in v:
                                    v[ok] = ov
                        setattr(flags, k, v)
                    return
                originals = {key: getattr(flags, key) for key in jt_flags}
                for k, v in jt_flags.items():
                    origin = originals[k]
                    if not isinstance(origin, dict) and origin == v:
                        continue
                    flags_bk[k] = origin
                    if isinstance(origin, dict):
                        for ok, ov in origin.items():
                            if ok not in v:
                                v[ok] = ov
                    setattr(flags, k, v)
            except BaseException:
                self.__exit__(*_sys.exc_info())
                raise
            return
        flags_bk = {}
        # push BEFORE setting anything, so the __exit__ in the except branch
        # below pops this entry and not an enclosing scope's
        entry = [flags_bk, None]
        self._flags_bk_stack.append(entry)
        try:
            # Snapshot all values before the first write: use_acl/use_cuda
            # share storage, so reading an alias after writing its sibling
            # would save the scope's new value instead of the caller's value.
            originals = {key: getattr(flags, key) for key in self.jt_flags}
            if any(key in self.jt_flags for key in ("use_cuda", "use_acl")):
                entry[1] = core._push_device_mode_scope()
            for key, wanted in reversed(tuple(self.jt_flags.items())):
                if key in ("use_cuda", "use_acl"):
                    self._flush_if_device_changes(wanted)
                    break
            for k,v in self.jt_flags.items():
                origin = originals[k]
                # Include the attempted write: a setter can mutate then fail.
                flags_bk[k] = origin
                # merge dict attrs
                if isinstance(origin, dict):
                    for ok, ov in origin.items():
                        if ok not in v:
                            v[ok] = ov
                setattr(flags, k, v)
        except BaseException:
            # A failed entry is already unwinding. Do not flush pending work
            # again and replace the original setter/flush error during rollback.
            self.__exit__(*_sys.exc_info())
            raise

    def __exit__(self, *exc):
        stack = self._flags_bk_stack
        if not stack:
            # __exit__ without a matching __enter__; nothing was saved
            return
        flags_bk, device_snapshot = stack.pop()
        if device_snapshot is None and "use_cuda" not in flags_bk and "use_acl" not in flags_bk:
            # No device flag: nothing to flush, so only the restore below,
            # with the same rule -- every flag is restored, and the first
            # restore error is raised unless an exception is unwinding.
            restore_error = None
            for k, v in flags_bk.items():
                try:
                    setattr(flags, k, v)
                except BaseException:
                    if restore_error is None:
                        restore_error = _sys.exc_info()
            if restore_error is not None and not (exc and exc[0] is not None):
                raise restore_error[1].with_traceback(restore_error[2])
            return
        # Not while an exception is unwinding: the pending work is likely what
        # raised, and a second error here would bury the first one.
        unwinding = len(exc) > 0 and exc[0] is not None
        restore_error = None
        try:
            if not unwinding:
                for key in ("use_cuda", "use_acl"):
                    if key in flags_bk:
                        self._flush_if_device_changes(flags_bk[key])
                        break
        except BaseException:
            restore_error = _sys.exc_info()
        finally:
            # Restoring the flags is not optional: leaving the scope's values in
            # place because the flush raised would corrupt everything after it.
            for k,v in flags_bk.items():
                if k in ("use_cuda", "use_acl") and (unwinding or restore_error):
                    continue
                try:
                    setattr(flags, k, v)
                except BaseException:
                    if restore_error is None:
                        restore_error = _sys.exc_info()
            if device_snapshot is not None:
                core._pop_device_mode_scope(
                    device_snapshot, unwinding or restore_error is not None)
        if restore_error is not None and not unwinding:
            raise restore_error[1].with_traceback(restore_error[2])

class no_grad(flag_scope):
    ''' no_grad scope, all variable created inside this
scope will stop grad.

Example::

    import jittor as jt

    with jt.no_grad():
        ...

    '''
    def __init__(self, **jt_flags):
        # flag_scope.__init__ inlined: this is built around every no-grad op.
        jt_flags["no_grad"] = 1
        self.jt_flags = jt_flags
        self._flags_bk_stack = []

class enable_grad(flag_scope):
    ''' enable_grad scope, all variable created inside this
scope will start grad.

Example::

    import jittor as jt

    with jt.enable_grad():
        ...

    '''
    def __init__(self, **jt_flags):
        jt_flags["no_grad"] = 0
        super().__init__(**jt_flags)


def _output_requires_grad(*values):
    """Whether an op built from ``values`` must preserve an autograd path.

    Process-wide grad mode is only half of that decision.  Outside a
    ``no_grad`` scope an operation whose tensor inputs are all stopped still
    produces a stopped output, so inference-only fused kernels are safe for
    it.  Containers are accepted because stack/cache dispatchers receive
    lists and dictionaries of tensors.
    """
    if flags.no_grad:
        return False
    end = len(values)
    if end == 1:
        value = values[0]
        if isinstance(value, Var):
            return bool(value.requires_grad)
        if type(value) is tuple:
            # Exact tuples are immutable and already kept alive by the caller;
            # scan them in reverse without allocating a work list.
            values = value
            end = len(values)
            pending = None
        elif isinstance(value, (list, tuple)):
            pending = list(value)
            value = None
        elif isinstance(value, dict):
            pending = list(value.values())
            value = None
        else:
            return False
    else:
        pending = None

    if pending is None:
        # Match the stack's reverse pop order without allocating a work list
        # for flat operands. On the first nested container, hand the remaining
        # unvisited prefix over to a single shared work stack.
        while end:
            end -= 1
            value = values[end]
            if isinstance(value, Var):
                if value.requires_grad:
                    return True
            elif value is None:
                continue
            elif isinstance(value, (list, tuple)):
                pending = list(values[:end])
                pending.extend(value)
                break
            elif isinstance(value, dict):
                pending = list(values[:end])
                pending.extend(value.values())
                break
        else:
            return False
        value = None

    while pending:
        value = pending.pop()
        if isinstance(value, Var):
            if value.requires_grad:
                return True
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
    return False


def _stop_grad_outputs(value):
    """Mark an inference fusion's returned tensors as non-differentiable."""
    if isinstance(value, Var):
        value.stop_grad()
    elif isinstance(value, list):
        for item in value:
            _stop_grad_outputs(item)
    elif isinstance(value, tuple):
        for item in value:
            _stop_grad_outputs(item)
    elif isinstance(value, dict):
        for item in value.values():
            _stop_grad_outputs(item)
    return value

_core_flags = core.Flags()
flags = _core_flags


_runtime_context = RuntimeContext(flags)
runtime = RuntimeState(_runtime_context, flag_scope)
