"""``triton`` compatibility shim for jittor (``import jittor as torch``).

Goal
----
Make ``import triton`` / ``import triton.language as tl`` *succeed* on a jittor
environment so that torch-targeted libraries (transformers, ``diffusers``, ...)
can take their ``if is_triton_available(): ...`` branch without crashing at
import time, while keeping the contract **"clear error beats silent wrong /
crash"**:

* host-side utilities that are trivially implementable are implemented for real
  (``triton.cdiv``, ``triton.next_power_of_2``, ``tl.cdiv``);
* ``@triton.jit`` decorates the kernel, supports the ``kernel[grid](args...)``
  launch syntax, and raises a **clear** ``NotImplementedError`` on launch
  (jittor cannot yet JIT-compile a triton kernel) — it never silently no-ops
  and never segfaults;
* the in-kernel ``tl.*`` primitives are stubs that raise a clear "only usable
  inside @triton.jit" ``NotImplementedError`` if executed.

This is intentionally a *shim* (API surface), not a triton backend.

Bridge mode — running **real** triton kernels
---------------------------------------------
If a genuine upstream ``triton`` *is* installed **and** jittor has CUDA, this
package switches to **bridge mode** instead of shadowing it: ``import triton``
keeps resolving to the real package, but its ``JITFunction.run`` is patched so
that a kernel launched with jittor ``Var`` arguments is **compiled by upstream
triton and executed by jittor** on its own device pointers
(:mod:`jittor.compat.triton.backend`). This runs the kernels the naive tracer
cannot — ``tl.dot`` matmul, 2-D softmax, fused layernorm, flash-attention,
fp16/bf16, ``@triton.autotune`` — verified in ``test_triton_backend.py``::

    import jittor as jt; jt.flags.use_cuda = 1
    import jittor.compat.triton            # auto-bridges a real triton
    import triton, triton.language as tl

    @triton.jit
    def add(x, y, o, n, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B); m = i < n
        tl.store(o + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)

    x, y = jt.rand(1024), jt.rand(1024); o = jt.zeros(1024)
    add[(triton.cdiv(1024, 256),)](x, y, o, 1024, B=256)   # runs on the GPU

The backend uses triton purely as a *compiler* (``triton.compile`` with an
explicit ``GPUTarget``) and launches the resulting cubin itself via the CUDA
driver API — it never touches triton's own runtime driver.

This makes triton **torch-compatible** as well: under jittor's torch shim a
``torch`` tensor *is* a jittor ``Var``, and the bridge additionally duck-types
any object with ``data_ptr`` / ``dtype`` / ``shape``, so existing ``import torch``
+ triton library code (transformers / unsloth-style fused kernels) launches on
jittor unmodified. CUDA only; the shim / tracer below remains the fallback when
triton or a GPU is absent.

Enabling ``import triton``
--------------------------
Three ways, increasing in transparency:

1. Direct use (no global registration)::

       from jittor.compat.triton import triton
       import jittor.compat.triton.language as tl

2. Register into ``sys.modules`` for the current process so a *bare*
   ``import triton`` / ``import triton.language as tl`` resolves to this shim::

       import jittor.compat.triton
       jittor.compat.triton.install()        # idempotent
       import triton                        # -> this shim
       import triton.language as tl         # -> jittor.compat.triton.language

   ``install()`` is also run automatically the first time this package is
   imported (best-effort), so step 2 usually reduces to ``import
   jittor.compat.triton``.

3. Persistent, no jittor import required first (via the canonical deploy CLI)::

       jittor-triton-shim
       python -m jittor.compat.triton.deploy        # writes triton/ into site-packages
       python -m jittor.compat.triton.deploy --check

   After deploy, a plain ``import triton`` in that environment resolves to a
   tiny redirect module that re-exports this shim — even before ``import
   jittor``.
"""
import os
import sys
import threading
import types
import weakref

from . import language
from ..diagnostics import EXPECTED, swallowed

def batch_launches(kernels, *, allow_strided=False):
    """Group eager Triton launches, allowing stride-aware kernels to opt in."""
    from .batch import batch_launches as launch_batch
    return launch_batch(kernels, allow_strided=allow_strided)


__all__ = [
    "batch_launches",
    "register_compile_only_descriptor",
    "unregister_compile_only_descriptor",
    "is_compile_only_descriptor",
    "jit", "JITFunction", "KernelInterface",
    "cdiv", "next_power_of_2", "Config", "autotune", "heuristics",
    "language", "runtime", "OutOfResources", "TritonError",
    "install", "is_shim", "__version__",
]

# Version string. transformers/accelerate gate features on triton version via
# ``importlib.metadata.version("triton")`` or ``triton.__version__``; advertise
# a recent-ish version so feature gates that *require* triton evaluate true.
__version__ = "3.1.0"

#: marker so callers can detect "this is the jittor stub, not real triton".
__triton_shim__ = True


def is_shim():
    """Return True — this ``triton`` is the jittor compatibility shim."""
    return True


# --------------------------------------------------------------------------- #
#  Errors (subset of triton's public exception surface)
# --------------------------------------------------------------------------- #
class TritonError(Exception):
    """Base triton error (shim)."""


class OutOfResources(TritonError):
    """Raised by real triton when a kernel exceeds HW limits (shim)."""

    def __init__(self, required=None, limit=None, name=None):
        self.required = required
        self.limit = limit
        self.name = name
        super().__init__(
            "out of resource: {0}, required: {1}, limit: {2}".format(name, required, limit)
        )


# --------------------------------------------------------------------------- #
#  Host-side utilities (real implementations)
# --------------------------------------------------------------------------- #
def cdiv(x, div):
    """Ceiling division ``ceil(x / div)``."""
    return -(-int(x) // int(div))


def next_power_of_2(n):
    """Smallest power of two ``>= n`` (matches ``triton.next_power_of_2``)."""
    n = int(n)
    if n <= 1:
        return 1
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    return n + 1


# --------------------------------------------------------------------------- #
#  @triton.jit  +  kernel[grid](...) launch syntax
# --------------------------------------------------------------------------- #
class KernelInterface:
    """Mixin providing the ``kernel[grid]`` indexing -> launcher protocol."""

    def __getitem__(self, grid):
        # real triton: ``kernel[grid]`` returns a callable bound to that grid.
        def _launcher(*args, **kwargs):
            return self._launch(grid, args, kwargs)

        _launcher.__name__ = getattr(self, "__name__", "triton_kernel") + "_launcher"
        return _launcher


class JITFunction(KernelInterface):
    """What ``@triton.jit`` returns: a record of the kernel + a launch stub.

    * Decorating works (no exception at definition time).
    * ``kernel.fn`` keeps the original Python function (real triton does too),
      so a library may still call it directly / introspect it.
    * Launching — ``kernel[grid](args...)`` (or a direct call, which real triton
      forbids) — raises a clear ``NotImplementedError`` instead of crashing.
    """

    def __init__(self, fn, **options):
        self.fn = fn
        self.options = options
        # mirror useful attributes of the wrapped function
        self.__name__ = getattr(fn, "__name__", "triton_kernel")
        self.__qualname__ = getattr(fn, "__qualname__", self.__name__)
        self.__doc__ = getattr(fn, "__doc__", None)
        self.__module__ = getattr(fn, "__module__", None)
        self.__wrapped__ = fn
        # introspectable arg names (some libs read these)
        try:
            import inspect
            self.arg_names = list(inspect.signature(fn).parameters.keys())
        except (TypeError, ValueError):
            self.arg_names = []
        self.constexprs = []
        self.cache = {}

    # -- launch -------------------------------------------------------------- #
    def _launch(self, grid, args, kwargs):
        # First try the naive executor: it can actually *run* a narrow class of
        # 1-D elementwise kernels by tracing the body once and lowering tl.* to
        # jittor ops over whole Vars (grid/BLOCK are irrelevant — jittor
        # vectorises). If the kernel is outside that subset it raises a clear
        # NotImplementedError/TracingError and we keep the original contract.
        try:
            from . import launch as _launch_mod
        except EXPECTED as exc:
            swallowed("triton/__init__.py _launch: from . import launch as _launch_mod", exc)
            _launch_mod = None
        if _launch_mod is not None:
            try:
                return _launch_mod.run_kernel(self, grid, args, kwargs)
            except _launch_mod.TracingError as e:
                # unsupported construct -> fall through to the clear stub error,
                # but surface *why* so the failure is diagnosable, not opaque.
                raise NotImplementedError(
                    "triton kernel {0!r} could not be run by the jittor naive "
                    "triton executor (only 1-D elementwise kernels are "
                    "supported). Reason: {1} Use the pure-PyTorch path — guard "
                    "the triton launch behind `is_triton_available()` or a "
                    "try/except so the library falls back. (grid={2!r})".format(
                        self.__name__, e, grid)
                ) from e
        raise NotImplementedError(
            "triton kernel {0!r} cannot be executed on jittor: the jittor "
            "triton shim provides the triton API surface (so `import triton` "
            "and @triton.jit do not crash) but does not JIT-compile/run kernels. "
            "Use the pure-PyTorch path — guard the triton launch behind "
            "`is_triton_available()` or a try/except ImportError so the library "
            "falls back. (grid={1!r})".format(self.__name__, grid)
        )

    def __call__(self, *args, **kwargs):
        # real triton raises if you call a @jit fn outside another @jit fn;
        # give the same "must be launched" guidance, clearly.
        raise NotImplementedError(
            "triton kernel {0!r} was called directly. triton kernels must be "
            "launched as `{0}[grid](args...)`; and on jittor even that raises "
            "NotImplementedError (no triton backend). Use the pure-PyTorch "
            "fallback path.".format(self.__name__)
        )

    # let ``kernel.warmup(...)`` / ``kernel.run(...)`` exist but be clear
    def warmup(self, *args, **kwargs):
        raise NotImplementedError(
            "triton kernel {0!r}.warmup is not supported on the jittor triton "
            "shim (no triton backend).".format(self.__name__)
        )

    def run(self, *args, **kwargs):
        grid = kwargs.pop("grid", None)
        return self._launch(grid, args, kwargs)

    def __repr__(self):
        return "<jittor-triton-shim JITFunction {0!r} (no backend)>".format(self.__name__)


def jit(fn=None, **options):
    """``@triton.jit`` decorator (shim).

    Usable bare (``@triton.jit``) or parameterised
    (``@triton.jit(do_not_specialize=[...])``). Returns a :class:`JITFunction`
    that records the kernel and supports ``kernel[grid](...)`` launch syntax
    (which raises a clear ``NotImplementedError`` — no triton backend on jittor).
    """
    if fn is None:
        # called with kwargs: @triton.jit(...) -> return the real decorator
        def _decorator(real_fn):
            return JITFunction(real_fn, **options)

        return _decorator
    return JITFunction(fn, **options)


# --------------------------------------------------------------------------- #
#  autotune / heuristics / Config  (decorators must be no-op-passthrough-safe)
# --------------------------------------------------------------------------- #
class Config:
    """Autotuning config descriptor (shim) — stores kwargs, otherwise inert."""

    def __init__(self, kwargs=None, num_warps=4, num_stages=2, num_ctas=1,
                 maxnreg=None, pre_hook=None, **extra):
        self.kwargs = dict(kwargs or {})
        self.kwargs.update(extra)
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.num_ctas = num_ctas
        self.maxnreg = maxnreg
        self.pre_hook = pre_hook

    def __repr__(self):
        return "triton.Config({0!r}, num_warps={1}, num_stages={2})".format(
            self.kwargs, self.num_warps, self.num_stages
        )

    # some code does ``config.all_kwargs()``
    def all_kwargs(self):
        d = dict(self.kwargs)
        d.update(num_warps=self.num_warps, num_stages=self.num_stages,
                 num_ctas=self.num_ctas)
        return d


def autotune(configs=None, key=None, **kwargs):
    """``@triton.autotune`` (shim): returns a decorator that just wraps the
    kernel with :func:`jit` semantics (records configs, no actual tuning)."""

    def _decorator(fn):
        kf = fn if isinstance(fn, JITFunction) else JITFunction(fn)
        kf.configs = list(configs or [])
        kf.autotune_key = list(key or [])
        return kf

    return _decorator


def heuristics(values=None, **kwargs):
    """``@triton.heuristics`` (shim): returns a passthrough decorator."""

    def _decorator(fn):
        kf = fn if isinstance(fn, JITFunction) else JITFunction(fn)
        kf.heuristics = dict(values or {})
        return kf

    return _decorator


# --------------------------------------------------------------------------- #
#  ``triton.runtime`` namespace (a few libs touch it)
# --------------------------------------------------------------------------- #
runtime = types.ModuleType("triton.runtime")
runtime.__doc__ = "Stub triton.runtime namespace (jittor shim)."
runtime.driver = types.SimpleNamespace(
    active=types.SimpleNamespace(
        get_current_device=lambda: 0,
        get_current_stream=lambda *a, **k: 0,
        utils=types.SimpleNamespace(),
    )
)
runtime.jit = jit
runtime.Autotuner = autotune
runtime.Config = Config


# --------------------------------------------------------------------------- #
#  Registration:  make ``import triton`` resolve to this shim
# --------------------------------------------------------------------------- #
#: True once we have monkeypatched a real triton's JITFunction for jittor.
_bridge_active = False


def _detect_real_triton():
    """Return a genuine upstream ``triton`` module if installed, else ``None``.

    Never returns this shim or the deploy redirect (both carry a
    ``__*triton_shim__`` marker). Imports the real package only when one is
    actually on the path (so a no-triton environment stays lightweight).
    """
    import importlib
    import importlib.util

    existing = sys.modules.get("triton")
    if existing is not None:
        if existing is _self_module or \
           getattr(existing, "__triton_shim__", False) or \
           getattr(existing, "__jittor_triton_shim__", False):
            return None
        return existing  # a real triton is already imported
    try:
        spec = importlib.util.find_spec("triton")
    except EXPECTED as exc:
        swallowed("triton/__init__.py _detect_real_triton: spec = importlib.util.find_spec('triton')", exc)
        spec = None
    if spec is None:
        return None
    # don't import our own deploy-redirect as if it were the real thing
    origin = getattr(spec, "origin", "") or ""
    if origin and os.path.isfile(origin):
        try:
            with open(origin) as f:
                head = f.read(2048)
            if "__jittor_triton_shim__" in head or "__triton_shim__" in head:
                return None
        except OSError as exc:
            swallowed("triton/__init__.py _detect_real_triton: with open(origin) as f:", exc)
    try:
        real = importlib.import_module("triton")
    except EXPECTED as exc:
        swallowed("triton/__init__.py _detect_real_triton: real = importlib.import_module('triton')", exc)
        return None
    if getattr(real, "__triton_shim__", False) or \
       getattr(real, "__jittor_triton_shim__", False):
        return None
    return real


_COMPILE_ONLY_DESCRIPTOR_LOCK = threading.RLock()
_COMPILE_ONLY_DESCRIPTOR_REFS = {}
_COMPILE_ONLY_DESCRIPTOR_SNAPSHOT = ()
_COMPILE_ONLY_DESCRIPTOR_VER = 0
_DESCRIPTOR_TOKEN_UNSET = object()


class _DescriptorLockGuard(object):
    """Interrupt-safe RAII guard keeping descriptor refs, snapshot, and lock consistent."""
    __slots__ = ("_lock", "_held", "_undo_add", "_undo_pop", "_dirty")

    def __init__(self, lock):
        self._lock = lock
        self._held = False
        self._undo_add = None
        self._undo_pop = None
        self._dirty = False
        self._held = lock.acquire()

    def close(self):
        global _COMPILE_ONLY_DESCRIPTOR_VER
        try:
            if self._held:
                undo_add = self._undo_add
                if undo_add is not None:
                    cid, token = undo_add
                    cur = _COMPILE_ONLY_DESCRIPTOR_REFS.get(cid)
                    if cur is not None and cur[1] is token:
                        _COMPILE_ONLY_DESCRIPTOR_REFS.pop(cid, None)
                        self._dirty = True
                    self._undo_add = None
                undo_pop = self._undo_pop
                if undo_pop is not None:
                    cid, existing, desc_type = undo_pop
                    if (cid not in _COMPILE_ONLY_DESCRIPTOR_REFS
                            and existing[0]() is desc_type):
                        _COMPILE_ONLY_DESCRIPTOR_REFS[cid] = existing
                        self._dirty = True
                    self._undo_pop = None
                if self._dirty:
                    _COMPILE_ONLY_DESCRIPTOR_VER += 1
                    _refresh_descriptor_snapshot_locked()
                    self._dirty = False
        finally:
            if self._held:
                self._held = bool(self._lock.release())

    def __del__(self):
        if getattr(self, "_held", False):
            self.close()


def _refresh_descriptor_snapshot_locked():
    global _COMPILE_ONLY_DESCRIPTOR_SNAPSHOT
    # Rebuild an immutable tuple from dict.copy() (single C-level copy immune to
    # GC callbacks mutating the live dict during iteration) and retry if a
    # re-entrant GC eviction updated _COMPILE_ONLY_DESCRIPTOR_VER mid-copy.
    while True:
        ver = _COMPILE_ONLY_DESCRIPTOR_VER
        copied = _COMPILE_ONLY_DESCRIPTOR_REFS.copy()
        snap = tuple(ref for ref, _ in copied.values())
        if ver == _COMPILE_ONLY_DESCRIPTOR_VER:
            _COMPILE_ONLY_DESCRIPTOR_SNAPSHOT = snap
            return


def _evict_compile_only_descriptor(dead_ref, cid):
    global _COMPILE_ONLY_DESCRIPTOR_VER
    guard = None
    try:
        guard = _DescriptorLockGuard(_COMPILE_ONLY_DESCRIPTOR_LOCK)
        entry = _COMPILE_ONLY_DESCRIPTOR_REFS.get(cid)
        if entry is not None and entry[0] is dead_ref:
            guard._dirty = bool(_COMPILE_ONLY_DESCRIPTOR_REFS.pop(cid, None))
            _COMPILE_ONLY_DESCRIPTOR_VER += 1
            _refresh_descriptor_snapshot_locked()
            guard._dirty = False
        guard.close()
    except BaseException:
        if guard is not None:
            guard.close()
        raise
    finally:
        if guard is not None:
            guard.close()


def _jittor_var_type():
    jt_mod = sys.modules.get("jittor")
    if jt_mod is None:
        return None
    vt = getattr(jt_mod, "Var", None)
    return vt if isinstance(vt, type) else None


def _make_descriptor_weakref(descriptor_type, cid):
    try:
        return weakref.ref(
            descriptor_type,
            lambda r, _cid=cid: _evict_compile_only_descriptor(r, _cid),
        )
    except TypeError as exc:
        raise TypeError(
            "compile-only Triton descriptor type must support weak references"
        ) from exc


def register_compile_only_descriptor(descriptor_type, *, return_token=False):
    """Register a pointer-descriptor class used only during Triton ``warmup=True``.

    Registered descriptors (and classes defining ``__jittor_triton_compile_only__
    = True``) are never treated as live Jittor tensors by the Triton bridge.
    Calls with ``warmup=True`` delegate straight to upstream Triton's compiler
    and reject mixing compile-only descriptors with real ``jittor.Var`` values.

    When ``return_token=True``, returns ``(descriptor_type, token)`` where
    ``token`` is a unique ownership handle if this call created the live
    registration, or ``None`` if ``descriptor_type`` was already registered.
    """
    global _COMPILE_ONLY_DESCRIPTOR_VER
    if not isinstance(descriptor_type, type):
        raise TypeError("compile-only Triton descriptor must be a type")
    if getattr(descriptor_type, "__module__", None) == "builtins":
        raise ValueError(
            "cannot register builtin type %s as a compile-only Triton descriptor"
            % descriptor_type.__name__
        )
    try:
        matches_object = isinstance(object(), descriptor_type)
    except TypeError as exc:
        raise TypeError(
            "compile-only Triton descriptor type %r does not support isinstance()"
            % (descriptor_type,)
        ) from exc
    if matches_object:
        raise ValueError(
            "cannot register %s as a compile-only Triton descriptor"
            % descriptor_type.__name__
        )
    vt = _jittor_var_type()
    if vt is not None:
        try:
            var_related = issubclass(vt, descriptor_type) or issubclass(descriptor_type, vt)
        except TypeError as exc:
            raise TypeError(
                "compile-only Triton descriptor type %r does not support issubclass()"
                % (descriptor_type,)
            ) from exc
        if var_related:
            raise ValueError(
                "cannot register jittor.Var, its base classes, or its subclasses "
                "as a compile-only Triton descriptor"
            )
    cid = id(descriptor_type)
    token = None
    guard = None
    try:
        guard = _DescriptorLockGuard(_COMPILE_ONLY_DESCRIPTOR_LOCK)
        existing = _COMPILE_ONLY_DESCRIPTOR_REFS.get(cid)
        if existing is None or existing[0]() is not descriptor_type:
            ref = _make_descriptor_weakref(descriptor_type, cid)
            token = object()
            guard._undo_add = (cid, token)
            _COMPILE_ONLY_DESCRIPTOR_REFS[cid] = (ref, token)
            guard._dirty = True
            _COMPILE_ONLY_DESCRIPTOR_VER += 1
            _refresh_descriptor_snapshot_locked()
            guard._undo_add = None
            guard._dirty = False
        guard.close()
    except BaseException:
        if guard is not None:
            guard.close()
        raise
    finally:
        if guard is not None:
            guard.close()
    if return_token:
        return descriptor_type, token
    return descriptor_type


def unregister_compile_only_descriptor(descriptor_type, *, token=_DESCRIPTOR_TOKEN_UNSET):
    """Remove a previously registered compile-only Triton descriptor type.

    When ``token`` is supplied, removal succeeds only if the currently live
    registration carries that exact ownership token; ``token=None`` never
    removes an entry.
    """
    global _COMPILE_ONLY_DESCRIPTOR_VER
    if not isinstance(descriptor_type, type):
        return False
    if token is None:
        return False
    cid = id(descriptor_type)
    guard = None
    try:
        guard = _DescriptorLockGuard(_COMPILE_ONLY_DESCRIPTOR_LOCK)
        existing = _COMPILE_ONLY_DESCRIPTOR_REFS.get(cid)
        removed = False
        if existing is not None and existing[0]() is descriptor_type:
            if token is _DESCRIPTOR_TOKEN_UNSET or existing[1] is token:
                guard._undo_pop = (cid, existing, descriptor_type)
                _COMPILE_ONLY_DESCRIPTOR_REFS.pop(cid, None)
                guard._dirty = True
                _COMPILE_ONLY_DESCRIPTOR_VER += 1
                _refresh_descriptor_snapshot_locked()
                guard._undo_pop = None
                guard._dirty = False
                removed = True
        guard.close()
        return removed
    except BaseException:
        if guard is not None:
            guard.close()
        raise
    finally:
        if guard is not None:
            guard.close()


def is_compile_only_descriptor(value):
    """Return True if ``value`` is an instance of a compile-only Triton descriptor."""
    if isinstance(value, type):
        return False
    vt = _jittor_var_type()
    if vt is not None and isinstance(value, vt):
        return False
    for cls in type(value).__mro__:
        if "__jittor_triton_compile_only__" in cls.__dict__:
            if cls.__dict__["__jittor_triton_compile_only__"] is True:
                return True
            break
    refs = _COMPILE_ONLY_DESCRIPTOR_SNAPSHOT
    if refs:
        for ref in refs:
            cls = ref()
            if cls is not None and isinstance(value, cls):
                return True
    return False


def _constexpr_wrapper_types():
    types_out = []
    for mod_name in ("triton.language", "triton.language.core", __name__ + ".language",
                     "jittor.compat.triton.language"):
        mod = sys.modules.get(mod_name)
        cls = getattr(mod, "constexpr", None) if mod is not None else None
        if isinstance(cls, type) and cls not in types_out:
            types_out.append(cls)
    return tuple(types_out)


def _iter_nested_values(args, kwargs):
    """Iteratively yield all values across nested containers and constexpr wrappers (cycle-safe)."""
    stack = list(args)
    if kwargs:
        stack.extend(kwargs.values())
    constexpr_types = _constexpr_wrapper_types()
    seen = set()
    keepalive = []
    while stack:
        val = stack.pop()
        yield val
        if isinstance(val, (tuple, list, set, frozenset, dict)):
            vid = id(val)
            if vid in seen:
                continue
            seen.add(vid)
            keepalive.append(val)
            if isinstance(val, tuple):
                stack.extend(tuple.__iter__(val))
            elif isinstance(val, list):
                stack.extend(list.__iter__(val))
            elif isinstance(val, set):
                stack.extend(set.__iter__(val))
            elif isinstance(val, frozenset):
                stack.extend(frozenset.__iter__(val))
            else:
                stack.extend(dict.keys(val))
                stack.extend(dict.values(val))
        elif constexpr_types and isinstance(val, constexpr_types):
            vid = id(val)
            if vid in seen:
                continue
            seen.add(vid)
            keepalive.append(val)
            if hasattr(val, "value"):
                stack.append(val.value)


def _args_have_compile_only_descriptor(args, kwargs):
    for val in _iter_nested_values(args, kwargs):
        if is_compile_only_descriptor(val):
            return True
    return False


def _args_have_real_jittor_var(args, kwargs, vt):
    if vt is None:
        return False
    for val in _iter_nested_values(args, kwargs):
        if isinstance(val, vt):
            return True
    return False


def _args_have_jittor_var(args, kwargs):
    """True if any launch arg is a device tensor we should run on jittor.

    Covers a jittor ``Var`` (which is also what jittor's torch shim hands out, so
    ``import jittor as torch`` code is included) and, duck-typed, any torch-like
    tensor (has ``data_ptr`` + ``dtype`` + ``shape``) — so real torch+triton code
    routes through jittor's backend in bridge mode.
    """
    try:
        import jittor as jt
        Var = jt.Var
    except EXPECTED as exc:
        swallowed("triton/__init__.py _args_have_jittor_var: import jittor as jt", exc)
        Var = ()

    # These buffers are already inside a native external_kernel node. Sending
    # their warmup through the eager compatibility bridge calls jt.sync() on
    # the unfinished node and recursively executes its callback until it crashes.
    # Leave compilation/launch to upstream Triton and the executor's stream.
    native_buffers = getattr(sys.modules.get("jittor.kernels"), "_Buffer", ())

    for v in _iter_nested_values(args, kwargs):
        if native_buffers and isinstance(v, native_buffers):
            continue
        if is_compile_only_descriptor(v):
            continue
        if Var and isinstance(v, Var):
            return True
        if hasattr(v, "data_ptr") and hasattr(v, "dtype") and hasattr(v, "shape"):
            return True
    return False


def _ensure_libcuda_linkable():
    """Make ``gcc -lcuda`` succeed for triton's *internal* driver compile.

    The jittor backend launches kernels itself (it never needs triton's runtime
    driver), but some triton versions (e.g. 3.2's ``Autotuner.__init__`` ->
    ``driver.active.get_benchmarker()``) **eagerly** initialise that driver at
    *import* time, which compiles a small ``driver.c`` linking ``-lcuda``. On
    boxes that ship only ``libcuda.so.1`` (the runtime soname) without the
    ``libcuda.so`` *dev symlink*, that link fails and import blows up before any
    kernel runs. The CUDA toolkit ships a stub ``libcuda.so`` for exactly this
    (link against the stub; the real driver is used at runtime), so we prepend a
    stub dir to ``LIBRARY_PATH`` when no linkable ``libcuda.so`` is found.

    Best-effort and idempotent; never raises.
    """
    import os
    import glob
    try:
        # already linkable? (dev symlink present on the default search path)
        for d in ("/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu",
                  "/usr/lib64", "/usr/lib"):
            if os.path.exists(os.path.join(d, "libcuda.so")):
                return
        for d in os.environ.get("LIBRARY_PATH", "").split(os.pathsep):
            if d and os.path.exists(os.path.join(d, "libcuda.so")):
                return
        # find a stub libcuda.so: jittor's jtcuda first, then CUDA toolkits.
        cands = []
        try:
            import jittor.compiler as _c
            nv = getattr(_c, "nvcc_path", "") or ""
            if nv:
                home = os.path.dirname(os.path.dirname(nv))
                cands.append(os.path.join(home, "lib64", "stubs", "libcuda.so"))
        except EXPECTED as exc:
            swallowed("triton/__init__.py _ensure_libcuda_linkable: import jittor.compiler as _c", exc)
        cands += glob.glob("/usr/local/cuda*/targets/x86_64-linux/lib/stubs/libcuda.so")
        cands += glob.glob("/usr/local/cuda*/lib64/stubs/libcuda.so")
        for so in cands:
            if os.path.isfile(so):
                d = os.path.dirname(so)
                cur = os.environ.get("LIBRARY_PATH", "")
                if d not in cur.split(os.pathsep):
                    os.environ["LIBRARY_PATH"] = (d + os.pathsep + cur) if cur else d
                return
    except EXPECTED as exc:
        swallowed("triton/__init__.py _ensure_libcuda_linkable: for d in ('/usr/lib/x86_64-linux-gnu', '/lib/x86_64-lin...", exc)


def _install_benchmarker_without_driver_init(active, bench):
    """Let Triton autotune use our timer without resolving a lazy CUDA driver."""
    import inspect
    if active is not None and inspect.getattr_static(active, "get_benchmarker", None) is None:
        type(active).get_benchmarker = lambda self, *a, **k: bench


_AUTOTUNER_DTYPE_ID_CACHE = {}
_AUTOTUNER_SCALAR_TYPES = frozenset((int, float, bool, str, type(None)))
# Side-table for per-Config autotuner fast-path state keyed by id(config).
# Never attach _jt_* attributes onto triton.Config instances: Triton 3.x disk
# autotune caching serializes ``config.__dict__`` via ``json.dumps`` and
# reloads it via ``Config(**config)``.
_AUTOTUNER_CONFIG_STATE = {}


def _evict_at_config_state(dead_ref, cid, _state=_AUTOTUNER_CONFIG_STATE):
    cur = _state.get(cid)
    if cur is not None and cur[0] is dead_ref:
        _state.pop(cid, None)


_C_PLANS_KEY = object()


def _install_fast_autotuner_hooks(at_mod, _backend=None):
    """Accelerate Triton Autotuner.run (cache hits) and Heuristics.run without altering semantics."""
    _try_ufd_bkey_h = getattr(_backend, "_try_ultra_fast_direct_bkey", None) if _backend is not None else None
    _compile_heur_fused = getattr(_backend, "_compile_heur_fused_fn", None) if _backend is not None else None
    _compile_heur_c = getattr(_backend, "_compile_heur_c_plan", None) if _backend is not None else None
    _get_fast_mod_h = getattr(_backend, "_fast_launcher", None) if _backend is not None else None
    _run_resolved = getattr(_backend, "_run_with_resolved_grid", None) if _backend is not None else None
    _post_grid_tag = getattr(_backend, "_POST_GRID_TAG", None) if _backend is not None else None
    _dispatch_box = [None]

    def _get_dispatch():
        d = _dispatch_box[0]
        if d is None and _get_fast_mod_h is not None:
            fm = _get_fast_mod_h()
            if fm is not None:
                d = getattr(fm, "dispatch_plans", None)
                if d is not None:
                    _dispatch_box[0] = d
        return d

    AT = getattr(at_mod, "Autotuner", None)
    Heur = getattr(at_mod, "Heuristics", None)
    if Heur is not None and not getattr(Heur, "_jt_fast_heuristics", False):
        orig_heur_run = Heur.run

        def _fast_heur_run(self, *args, **kwargs):
            values = self.values
            if not values:
                return self.fn.run(*args, **kwargs)
            if not args:
                # kwargs is a freshly constructed dict for this call.
                for v, heur in values.items():
                    kwargs[v] = heur(dict(kwargs))
                fn = self.fn
                if AT is not None and isinstance(fn, AT):
                    return fn.run(**kwargs)
                fused = self.__dict__.get("_jt_heur_fused")
                if fused is not None:
                    cplans = fused.get(_C_PLANS_KEY)
                    if cplans is not None:
                        disp = _dispatch_box[0]
                        if disp is not None:
                            res = disp(cplans, self, (), kwargs)
                            if res is True:
                                return None
                            if res is not False:
                                kwargs.pop("grid", None)
                                kwargs.pop("warmup", None)
                                return _run_resolved(fn, (), kwargs, res[0], res[1])
                    kw_keys = tuple(kwargs)
                    flist = fused.get(kw_keys)
                    if flist is not None:
                        for fi, ffn in enumerate(flist):
                            res = ffn(self, kwargs)
                            if res is True:
                                if fi > 1 and fi < len(flist) and flist[fi] is ffn:
                                    flist[0], flist[fi] = flist[fi], flist[0]
                                return None
                            if res is not False:
                                kwargs.pop("grid", None)
                                kwargs.pop("warmup", None)
                                return _run_resolved(fn, (), kwargs, res[0], res[1])
                hcache = getattr(fn, "_jt_hot_direct_cache", None)
                if hcache is not None and _try_ufd_bkey_h is not None:
                    full_kw_keys = tuple(kwargs)
                    grid = kwargs.pop("grid", None)
                    warmup = kwargs.pop("warmup", False)
                    if grid is not None and not warmup:
                        bkey = (0, tuple(kwargs), callable(grid))
                        matched_desc = _try_ufd_bkey_h(fn, (), kwargs, grid, hcache, bkey)
                        if matched_desc is not None:
                            if matched_desc[0] is _post_grid_tag:
                                return _run_resolved(fn, (), kwargs, matched_desc[1], matched_desc[2])
                            cplan = None
                            if _compile_heur_c is not None and _get_dispatch() is not None:
                                cplan = _compile_heur_c(self, fn, full_kw_keys, matched_desc)
                            if cplan is not None:
                                if fused is None:
                                    fused = {}
                                    self._jt_heur_fused = fused
                                cplans = fused.get(_C_PLANS_KEY)
                                if cplans is None:
                                    cplans = []
                                    fused[_C_PLANS_KEY] = cplans
                                if len(cplans) >= 16:
                                    cplans.pop()
                                cplans.insert(0, cplan)
                            elif _compile_heur_fused is not None:
                                if fused is None:
                                    fused = {}
                                    self._jt_heur_fused = fused
                                flist = fused.setdefault(full_kw_keys, [])
                                if len(flist) < 16:
                                    ffn = _compile_heur_fused(self, fn, full_kw_keys, matched_desc)
                                    if ffn is not None:
                                        flist.insert(0, ffn)
                            return None
                    return fn.run(grid=grid, warmup=warmup, **kwargs)
                return fn.run(**kwargs)
            merged = dict(zip(self.arg_names, args))
            if kwargs:
                merged.update(kwargs)
            for v, heur in values.items():
                res = heur(dict(merged))
                kwargs[v] = res
                merged[v] = res
            return self.fn.run(*args, **kwargs)

        _fast_heur_run._jittor_orig = orig_heur_run
        Heur.run = _fast_heur_run
        Heur._jt_fast_heuristics = True

    if AT is not None and not getattr(AT, "_jt_fast_autotuner", False):
        orig_at_run = AT.run
        _dtype_id_cache = _AUTOTUNER_DTYPE_ID_CACHE
        _scalar_types = _AUTOTUNER_SCALAR_TYPES
        _cfg_state = _AUTOTUNER_CONFIG_STATE
        _evict_cfg = _evict_at_config_state
        _wref = weakref.ref

        def _dt_str_slow(dt):
            s = str(dt)
            if len(_dtype_id_cache) < 512:
                _dtype_id_cache[id(dt)] = (dt, s)
            return s

        def _compile_at_key_builder(self, args, kwargs, kw_keys):
            arg_names = self.arg_names
            arg_set = getattr(self, "_jt_arg_names_set", None)
            if arg_set is None:
                arg_set = frozenset(arg_names)
                self._jt_arg_names_set = arg_set
            loc = {}
            ordered_locs = []
            pos_limit = min(len(args), len(arg_names))
            for i in range(pos_limit):
                loc[arg_names[i]] = (False, i)
            for k in kw_keys:
                if k in arg_set:
                    loc[k] = (True, k)
            seen = set()
            for i in range(pos_limit):
                name = arg_names[i]
                seen.add(name)
                ordered_locs.append(loc[name])
            for k in kw_keys:
                if k in arg_set and k not in seen:
                    seen.add(k)
                    ordered_locs.append((True, k))
            key_locs = [loc[k] for k in self.keys if k in loc]

            ns = {
                "_dt_cache": _dtype_id_cache,
                "_dt_slow": _dt_str_slow,
                "_scalar_types": _scalar_types,
                "_id": id,
                "_type": type,
            }
            lines = ["def _make_key(args, kwargs):"]
            tuple_elems = []
            for is_kw, k in key_locs:
                tuple_elems.append(f"kwargs[{k!r}]" if is_kw else f"args[{k}]")
            for oi, (is_kw, k) in enumerate(ordered_locs):
                expr = f"kwargs[{k!r}]" if is_kw else f"args[{k}]"
                sample = kwargs[k] if is_kw else args[k]
                ts = type(sample)
                if ts in _scalar_types:
                    lines.append(f"    if _type({expr}) not in _scalar_types: return None")
                elif hasattr(sample, "dtype"):
                    vt = f"_vt{oi}"
                    ns[vt] = ts
                    dn = f"_ds{oi}"
                    lines.append(f"    _a{oi} = {expr}")
                    lines.append(f"    if _type(_a{oi}) is not {vt}: return None")
                    lines.append(f"    _dt{oi} = _a{oi}.dtype")
                    lines.append(f"    _ce{oi} = _dt_cache.get(_id(_dt{oi}))")
                    lines.append(f"    if _ce{oi} is not None and _ce{oi}[0] is _dt{oi}:")
                    lines.append(f"        {dn} = _ce{oi}[1]")
                    lines.append(f"    else:")
                    lines.append(f"        {dn} = _dt_slow(_dt{oi})")
                    tuple_elems.append(dn)
                else:
                    return None
            t_expr = "(" + ", ".join(tuple_elems) + ("," if len(tuple_elems) == 1 else "") + ")"
            lines.append(f"    return {t_expr}")
            exec(compile("\n".join(lines) + "\n", "<jittor-triton-at-key>", "exec"), ns)
            return ns["_make_key"]

        _try_ufd_bkey = getattr(_backend, "_try_ultra_fast_direct_bkey", None) if _backend is not None else None
        _compile_at_fused = getattr(_backend, "_compile_at_fused_fn", None) if _backend is not None else None
        _compile_at_c = getattr(_backend, "_compile_at_c_plan", None) if _backend is not None else None
        _cfg_fp = getattr(_backend, "_triton_cfg_fingerprint", None) if _backend is not None else None

        def _fast_at_run(self, *args, **kwargs):
            fused = self.__dict__.get("_jt_fused_plans")
            if fused is not None:
                cplans = fused.get(_C_PLANS_KEY)
                if cplans is not None:
                    disp = _dispatch_box[0]
                    if disp is not None:
                        res = disp(cplans, self, args, kwargs)
                        if res is True:
                            return None
                        if res is not False:
                            merged_kw = dict(kwargs)
                            merged_kw.pop("grid", None)
                            merged_kw.pop("warmup", None)
                            merged_kw.update(res[2])
                            return _run_resolved(self.fn, args, merged_kw, res[0], res[1])
            kw_keys = tuple(kwargs) if kwargs else ()
            if fused and kw_keys:
                flist = fused.get((len(args), kw_keys))
                if flist is not None:
                    for fi, ffn in enumerate(flist):
                        res = ffn(self, args, kwargs)
                        if res is True:
                            if fi > 1 and fi < len(flist) and flist[fi] is ffn:
                                flist[0], flist[fi] = flist[fi], flist[0]
                            return None
                        if res is not False:
                            merged_kw = dict(kwargs)
                            merged_kw.pop("grid", None)
                            merged_kw.pop("warmup", None)
                            merged_kw.update(res[2])
                            return _run_resolved(self.fn, args, merged_kw, res[0], res[1])
            cache = self.cache
            if len(self.configs) > 1 and cache:
                plans = getattr(self, "_jt_key_builders", None)
                if plans is None:
                    plans = {}
                    self._jt_key_builders = plans
                pkey = (len(args), kw_keys)
                builders = plans.get(pkey)
                key = None
                if builders is not None:
                    for b in builders:
                        key = b(args, kwargs)
                        if key is not None:
                            break
                if key is None:
                    builder = _compile_at_key_builder(self, args, kwargs, kw_keys)
                    if builder is not None:
                        if builders is None:
                            if len(plans) < 64:
                                plans[pkey] = [builder]
                        elif len(builders) < 8:
                            builders.append(builder)
                        key = builder(args, kwargs)
                if key is not None:
                    config = cache.get(key)
                    if config is not None and config.pre_hook is None:
                        self.best_config = config
                        fp_now = _cfg_fp(config) if _cfg_fp is not None else (tuple(sorted(config.all_kwargs().items())), getattr(config, "pre_hook", None))
                        cid = id(config)
                        entry = _cfg_state.get(cid)
                        if entry is not None and entry[0]() is config:
                            if entry[1] == fp_now:
                                all_kw, disj, bkeys = entry[2], entry[3], entry[4]
                            else:
                                all_kw = dict(config.all_kwargs())
                                disj = set()
                                bkeys = {}
                                _cfg_state[cid] = (entry[0], fp_now, all_kw, disj, bkeys)
                        else:
                            all_kw = dict(config.all_kwargs())
                            disj = set()
                            bkeys = {}
                            try:
                                ref = _wref(config, lambda _r, _cid=cid: _evict_cfg(_r, _cid))
                            except TypeError:
                                ref = None
                            if ref is not None:
                                if len(_cfg_state) >= 4096:
                                    _cfg_state.clear()
                                _cfg_state[cid] = (ref, fp_now, all_kw, disj, bkeys)
                        if kw_keys in disj or all_kw.keys().isdisjoint(kwargs):
                            if len(disj) < 32:
                                disj.add(kw_keys)
                            fn = self.fn
                            hot_cache = getattr(fn, "_jt_hot_direct_cache", None)
                            if hot_cache and all_kw.get("ir_override") is None:
                                caller_kw_snap = dict(kwargs) if (_compile_at_c is not None or _compile_at_fused is not None) else None
                                grid = kwargs.pop("grid", None)
                                warmup = kwargs.pop("warmup", False)
                                if grid is not None and not warmup:
                                    kwargs.update(all_kw)
                                    is_cg = callable(grid)
                                    mk = (len(args), kw_keys, is_cg)
                                    bkey = bkeys.get(mk)
                                    if bkey is None:
                                        bkey = (len(args), tuple(kwargs), is_cg)
                                        if len(bkeys) < 32:
                                            bkeys[mk] = bkey
                                    matched_desc = _try_ufd_bkey(fn, args, kwargs, grid, hot_cache, bkey) if _try_ufd_bkey is not None else None
                                    if matched_desc is not None:
                                        if matched_desc[0] is _post_grid_tag:
                                            return _run_resolved(fn, args, kwargs, matched_desc[1], matched_desc[2])
                                        fp_after = _cfg_fp(config) if _cfg_fp is not None else (tuple(sorted(config.all_kwargs().items())), getattr(config, "pre_hook", None))
                                        if fp_after != fp_now or config.pre_hook is not None:
                                            _cfg_state.pop(cid, None)
                                            return None
                                        cplan = None
                                        if _compile_at_c is not None and caller_kw_snap is not None and _get_dispatch() is not None:
                                            cplan = _compile_at_c(
                                                self, config, fn, args, caller_kw_snap, kw_keys, all_kw, matched_desc
                                            )
                                        if cplan is not None:
                                            if fused is None:
                                                fused = {}
                                                self._jt_fused_plans = fused
                                            cplans = fused.get(_C_PLANS_KEY)
                                            if cplans is None:
                                                cplans = []
                                                fused[_C_PLANS_KEY] = cplans
                                            if len(cplans) >= 16:
                                                cplans.pop()
                                            cplans.insert(0, cplan)
                                        elif _compile_at_fused is not None and caller_kw_snap is not None:
                                            if fused is None:
                                                fused = {}
                                                self._jt_fused_plans = fused
                                            flist = fused.setdefault(pkey, [])
                                            if len(flist) < 16:
                                                ffn = _compile_at_fused(
                                                    self, config, fn, args, caller_kw_snap, kw_keys, all_kw, matched_desc
                                                )
                                                if ffn is not None:
                                                    flist.insert(0, ffn)
                                        return None
                                    return fn.run(*args, grid=grid, warmup=False, **kwargs)
                                kwargs.update(all_kw)
                                return fn.run(*args, grid=grid, warmup=warmup, **kwargs)
                            kwargs.update(all_kw)
                            return fn.run(*args, **kwargs)
            return orig_at_run(self, *args, **kwargs)

        _fast_at_run._jittor_orig = orig_at_run
        AT.run = _fast_at_run
        AT._jt_fast_autotuner = True


def activate_bridge(real=None):
    """Patch a real triton's ``JITFunction.run`` to run on jittor Vars.

    *Bridge mode*: when upstream triton + a CUDA GPU are present, a real
    ``@triton.jit`` kernel launched with jittor ``Var`` arguments is compiled by
    upstream triton and executed by jittor's CUDA-driver launcher
    (:mod:`jittor.compat.triton.backend`). Launches with non-jittor args fall
    through to triton's own runtime unchanged. Idempotent; returns True if the
    bridge is active. Safe to call when triton is absent (returns False).
    """
    global _bridge_active
    if _bridge_active:
        return True
    if real is None:
        real = _detect_real_triton()
    if real is None:
        return False
    try:
        from . import backend
        if not backend.is_available():
            return False
        # triton may eagerly init its runtime driver at import (compiling a
        # -lcuda stub); make that link succeed even without the dev symlink.
        _ensure_libcuda_linkable()
        JF = real.runtime.jit.JITFunction
        if getattr(JF, "_jittor_bridge", False):
            _bridge_active = True
            return True
        orig_run = JF.run
        _backend_run = backend.run
        _run_resolved = backend._run_with_resolved_grid
        _ultra_fast = backend._try_ultra_fast_direct
        _var_type_box = [None]

        def _bridge_run(self, *args, grid=None, warmup=False, **kwargs):
            if not warmup:
                _hcache = getattr(self, "_jt_hot_direct_cache", None)
                if _hcache is not None:
                    _ures = _ultra_fast(self, args, kwargs, grid, _hcache)
                    if _ures is True:
                        return None
                    if _ures is not False:
                        return _run_resolved(self, args, kwargs, _ures[0], _ures[1])
            vt = _var_type_box[0]
            if vt is None:
                _jt = sys.modules.get("jittor")
                if _jt is not None:
                    vt = getattr(_jt, "Var", None)
                    _var_type_box[0] = vt
            if warmup and _args_have_compile_only_descriptor(args, kwargs):
                if vt is not None and _args_have_real_jittor_var(args, kwargs, vt):
                    raise TypeError("compile-only warmup cannot mix real Jittor tensors")
                return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
            has_jittor = False
            if vt is not None:
                for _v in args:
                    if isinstance(_v, vt):
                        has_jittor = True
                        break
                if not has_jittor and kwargs:
                    for _v in kwargs.values():
                        if isinstance(_v, vt):
                            has_jittor = True
                            break
            if not has_jittor:
                has_jittor = _args_have_jittor_var(args, kwargs)
            if has_jittor:
                if _args_have_compile_only_descriptor(args, kwargs):
                    raise TypeError(
                        "compile-only Triton descriptor requires warmup=True and "
                        "cannot be launched with Jittor tensors"
                    )
                return _backend_run(self, args, kwargs, grid, warmup=warmup)
            return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)

        _bridge_run._jittor_orig = orig_run
        JF.run = _bridge_run
        JF._jittor_bridge = True

        # @triton.autotune benchmarks configs via triton.testing.do_bench, which
        # routes through torch._dynamo (absent/incompatible here). Swap in a
        # torch-free timer so autotuned kernels select a config and run.
        try:
            bench = backend.make_do_bench()
            import triton.testing as _tt
            _tt.do_bench = bench
            try:
                import triton.runtime.autotuner as _at
                _at.do_bench = bench  # rebind the name already imported there
                _install_fast_autotuner_hooks(_at, backend)
            except (AttributeError, TypeError) as exc:
                swallowed("triton/__init__.py activate_bridge: import triton.runtime.autotuner as _at", exc)
            # Triton >=3.2's Autotuner.__init__ does
            #   self.do_bench = driver.active.get_benchmarker()
            # instead of using triton.testing.do_bench directly. The jittor
            # backend's driver lacks get_benchmarker -> AttributeError at the
            # first @triton.autotune kernel (flaky: only when autotuning runs).
            # Provide it (returns our torch-free bench, which Triton calls as
            # do_bench(kernel_call, quantiles=...)). Inspect without invoking
            # LazyProxy.__getattr__: hasattr would initialize Triton's CUDA
            # driver and compile its extension just to import the shim.
            try:
                from triton.runtime import driver as _drv
                _active = getattr(_drv, "active", None)
                _install_benchmarker_without_driver_init(_active, bench)
            except EXPECTED as exc:
                swallowed("triton/__init__.py activate_bridge: from triton.runtime import driver as _drv", exc)
        except EXPECTED as exc:
            swallowed("triton/__init__.py activate_bridge: bench = backend.make_do_bench()", exc)

        _bridge_active = True
        return True
    except EXPECTED as exc:
        swallowed("triton/__init__.py activate_bridge: from . import backend", exc)
        return False


_DEPLOYED_REDIRECT_SIGNATURES = {
    "triton": ("__init__.py", "from jittor.compat.triton import *"),
    "triton.language": (
        "language.py",
        "from jittor.compat.triton.language import *",
    ),
}


def _is_deployed_redirect(name, module):
    """Recognize only redirect modules written by this package's deploy CLI."""

    signature = _DEPLOYED_REDIRECT_SIGNATURES.get(name)
    if signature is None:
        return False
    expected_file, expected_import = signature
    source = getattr(module, "__file__", None)
    if not source:
        return False
    path = os.path.realpath(os.fspath(source))
    if not (
        getattr(module, "__jittor_triton_shim__", False)
        and getattr(module, "__name__", "") == name
        and os.path.basename(path) == expected_file
        and os.path.basename(os.path.dirname(path)) == "triton"
        and os.path.isfile(path)
    ):
        return False
    try:
        with open(path, "r", encoding="utf-8") as source:
            head = source.read(4096)
    except (OSError, UnicodeError):
        return False
    return (
        "__jittor_triton_shim__ = True" in head
        and expected_import in head
    )


def install(force=False):
    """Make ``import triton`` work for jittor — bridge a real triton, or shim it.

    Two modes, decided automatically:

    * **Bridge mode** — if a genuine upstream ``triton`` is installed (and a CUDA
      GPU is present), we do *not* shadow it: ``import triton`` keeps resolving
      to the real package, and we patch its ``JITFunction.run`` so kernels
      launched on jittor ``Var`` s are compiled by triton and run by jittor
      (:mod:`jittor.compat.triton.backend`). This unlocks real ``tl.dot`` / tiled /
      fused kernels that the naive tracer cannot run.
    * **Shim mode** — if no real triton is installed, register this shim as
      ``triton`` / ``triton.language`` in ``sys.modules`` so a bare ``import
      triton`` resolves here (graceful: ``@triton.jit`` works, the naive executor
      runs a 1-D elementwise subset, everything else raises clearly).

    ``force=True`` skips real-package detection, but it never overwrites a real
    or conflicting preloaded module graph. The only replaceable foreign objects
    are source-verified redirects generated by :mod:`jittor.compat.triton.deploy`.

    Idempotent. Returns the module now acting as ``triton`` (the real package in
    bridge mode, or this shim).
    """
    if not force:
        real = _detect_real_triton()
        if real is not None:
            activate_bridge(real)
            return real

    managed = {
        "triton": _self_module,
        "triton.language": language,
        "triton.runtime": runtime,
        "triton.runtime.jit": runtime,
        "triton.runtime.autotuner": runtime,
    }
    conflicts = []
    for name, module in managed.items():
        current = sys.modules.get(name)
        if current in (None, module) or _is_deployed_redirect(name, current):
            continue
        conflicts.append(name)
    if conflicts:
        raise RuntimeError(
            "cannot install the Jittor Triton shim over a preloaded Triton "
            "module graph: %s" % ", ".join(sorted(conflicts))
        )
    for name, module in managed.items():
        sys.modules[name] = module
    # ``triton.language`` should be reachable as an attribute too
    setattr(_self_module, "language", language)
    return _self_module


# resolve our own module object for self-registration
_self_module = sys.modules[__name__]

# Convenience alias so the "no global registration" path works:
#     from jittor.compat.triton import triton
# `triton` here is simply this package module itself.
triton = _self_module

# Best-effort auto-install on import so ``import jittor.compat.triton`` is enough
# to make ``import triton`` work — bridging a real triton (preferred) or
# shadowing with the shim when none is installed. install() never clobbers a
# real triton (it patches it for jittor instead), so this is safe to call here.
try:
    install()
except EXPECTED as exc:
    # never let registration failure break ``import jittor.compat.triton``
    swallowed("triton/__init__.py <module>: install()", exc)
