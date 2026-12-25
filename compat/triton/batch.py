"""Explicitly ordered eager launches with one operand barrier per batch."""

from contextlib import contextmanager
from functools import lru_cache
import threading
from typing import NamedTuple

import jittor as jt

from .argument_binding import bind_arguments


_scope = threading.local()
_COMPILER_OPTIONS = {"num_warps", "num_stages"}


class _Command(NamedTuple):
    kernel: object
    args: tuple
    kwargs: dict
    grid: object
    signature: dict
    constants: dict
    runtime: list
    options: dict
    launch_grid: tuple


@lru_cache(maxsize=128)
def _parameter_descriptors(kernel):
    return tuple((parameter.name, parameter.is_constexpr) for parameter in kernel.params)


@lru_cache(maxsize=128)
def _alignment_positions(kernel):
    if not hasattr(kernel, "_pack_args"):
        return {}
    return {parameter.name: index for index, parameter in enumerate(kernel.params)
            if not getattr(parameter, "do_not_specialize", False)
            and not getattr(parameter, "do_not_specialize_on_alignment", False)}


def _argument_words(call, pointers, backend):
    positions = _alignment_positions(call.kernel)
    words, aligned = [], []
    for name, kind, value in call.runtime:
        if kind.startswith("*"):
            pointer = pointers[id(value)]
            words.append(pointer)
            divisible = pointer != 0 and pointer % 16 == 0
        else:
            words.append(backend._scalar_bits(kind, value))
            divisible = type(value) is int and value % 16 == 0
        if divisible:
            index = positions.get(name[0] if isinstance(name, tuple) else name)
            if index is not None and isinstance(name, tuple):
                index = (index,) + name[1:]
            if index is not None:
                aligned.append(index)
    return words, tuple(aligned)


def _batch_const_key(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return (bool, v)
    if isinstance(v, int):
        return (type(v), v)
    if isinstance(v, float):
        import struct as _struct
        return (type(v), _struct.pack("!d", v))
    if isinstance(v, tuple):
        return (type(v), tuple(_batch_const_key(x) for x in v))
    if hasattr(v, "tobytes") and hasattr(v, "dtype"):
        return (type(v), str(v.dtype), v.tobytes())
    return (type(v), v)


def _decode_batch_const(key_item):
    if isinstance(key_item, tuple):
        if len(key_item) == 2:
            t, val = key_item
            if t is float and isinstance(val, bytes):
                import struct as _struct
                return _struct.unpack("!d", val)[0]
            if t is tuple and isinstance(val, tuple):
                return tuple(_decode_batch_const(x) for x in val)
            return val
        if len(key_item) == 3 and isinstance(key_item[2], bytes):
            import numpy as _np
            return _np.frombuffer(key_item[2], dtype=key_item[1])[0]
    return key_item


@lru_cache(maxsize=128)
def _launch_fields(driver, kernel, signature, constants_key, options_key, aligned):
    from . import backend

    constants = {k: _decode_batch_const(v) for k, v in constants_key}
    options = {k: _decode_batch_const(v) for k, v in options_key}
    info = backend._compile(kernel, dict(signature), constants, options,
                            device=driver.ordinal, aligned=aligned)
    if info["scratch"] or info["profile_scratch"]:
        return None
    driver.check_shared_memory(info["shared"])
    function = driver.get_function(info["cubin"], info["name"])
    driver.ensure_dynamic_shared(function, info["shared"])
    return (function.value, info["num_warps"] * 32, info["shared"], info["n_ptx_params"],
            int(info["has_scratch"]) + int(info["has_profile_scratch"]))


def current_batch():
    return getattr(_scope, "current", None)


def _force_eager_dispatch():
    return getattr(_scope, "force_eager_depth", 0) > 0


@contextmanager
def _without_active_batch():
    """Temporarily detach any active TLS batch and force eager dispatch.

    Used around post-compile hook callbacks so launches triggered inside a
    hook execute immediately on the current stream instead of queueing onto a
    flushing batch or deferring as lazy graph nodes after an outer launch whose
    device pointers were already collected.
    """
    previous = current_batch()
    prev_depth = getattr(_scope, "force_eager_depth", 0)
    _scope.current = None
    _scope.force_eager_depth = prev_depth + 1
    try:
        yield
    finally:
        _scope.force_eager_depth = prev_depth
        _scope.current = previous


class _LaunchBatch:
    def __init__(self, kernels, *, allow_strided=False):
        from . import backend

        self._kernels = frozenset(kernels)
        self._allow_strided = allow_strided
        self._commands = []
        self.submitted_launches = 0
        self._device = jt.current_device()
        self._launcher = (backend._fast_launcher() if self._device >= 0
                          and jt.flags.no_grad and not backend._guard_enabled()
                          and backend._fast_sync_enabled()
                          and backend._launch_stream() is not None else None)

    def enqueue(self, kernel, args, kwargs, grid):
        from . import backend

        if self._launcher is None or kernel not in self._kernels or not jt.flags.no_grad:
            return False
        shape = kernel.signature
        parameters = shape.parameters
        argument_options, compiler_options = {}, {}
        for name, value in kwargs.items():
            if name in parameters:
                argument_options[name] = value
            elif name in _COMPILER_OPTIONS:
                compiler_options[name] = value
            elif name == "num_ctas" and value == 1:
                continue
            else:
                return False

        bound = bind_arguments(kernel, shape, args, argument_options)
        signature, constants, runtime = {}, {}, []
        saw_tensor = False
        for index, (name, is_constexpr) in enumerate(_parameter_descriptors(kernel)):
            value = bound[name]
            if value is None or is_constexpr:
                constant = getattr(value, "value", value)
                backend._reject_tensor_in_constexpr(constant)
                signature[name] = "constexpr"
                constants[name] = constant
                continue
            if isinstance(value, tuple):
                signature[name] = backend._tuple_signature(name, value, index, constants, runtime)
                continue
            if isinstance(value, jt.Var):
                kind = backend._ptr_sig(value)
            else:
                value = getattr(value, "value", value)
                kind = backend._scalar_sig(value)
            signature[name] = kind
            runtime.append((name, kind, value))
        for _, kind, value in runtime:
            if not kind.startswith("*"):
                continue
            if (not isinstance(value, jt.Var)
                    or (value.placement_backend != 1 and not backend._tensor_is_cuda(value))
                    or value.device_id not in (-1, self._device)
                    or (not self._allow_strided and not backend._tensor_is_contiguous(value))):
                return False
            saw_tensor = True
        if not saw_tensor:
            return False
        dimensions = grid(bound) if callable(grid) else grid
        if isinstance(dimensions, int):
            dimensions = (dimensions,)
        else:
            dimensions = tuple(dimensions)
        if not 1 <= len(dimensions) <= 3 or any(type(dim) is not int or dim < 0 for dim in dimensions):
            return False
        self._commands.append(_Command(
            kernel, args, kwargs, grid, signature, constants, runtime, compiler_options, dimensions))
        return True

    def flush(self):
        if not self._commands:
            return
        from . import backend

        commands, self._commands = self._commands, []
        if jt.current_device() != self._device:
            with self.suspend():
                for call in commands:
                    backend.run(call.kernel, call.args, call.kwargs, call.launch_grid)
            return

        buffers = {id(value): value for call in commands for _, kind, value in call.runtime
                   if kind.startswith("*")}
        operands = list(buffers.values())
        jt.sync(operands, False, False)
        # Like a standalone foreign launch, any pointer may be written.
        jt.core._preserve_step_readers(operands)
        pointers = {key: value.device_ptr_ready for key, value in buffers.items()}
        driver = backend._Driver.get(self._device)
        driver.ensure_ctx()
        stream = backend._launch_stream()
        for call in commands:
            words, aligned = _argument_words(call, pointers, backend)
            # The specialization includes live pointer alignment, but no
            # tensor address or scalar value is kept in the launch cache.
            fields = _launch_fields(
                driver, call.kernel, tuple(call.signature.items()),
                tuple((k, _batch_const_key(v)) for k, v in call.constants.items()),
                tuple(sorted((k, _batch_const_key(v)) for k, v in call.options.items())), aligned,
            )
            if fields is None:
                with self.suspend():
                    backend.run(call.kernel, call.args, call.kwargs, call.launch_grid)
                continue
            function, threads, shared, parameter_count, extra_slots = fields
            words.extend((0,) * extra_slots)
            if parameter_count and parameter_count != len(words):
                raise backend.JittorTritonError("Batched Triton launch argument count differs")
            gx, gy, gz = (call.launch_grid + (1, 1))[:3]
            if gx and gy and gz:
                status = self._launcher.launch(function, gx, gy, gz, threads, 1, 1,
                                               shared, stream, words)
                if status:
                    raise backend.JittorTritonError(f"Batched Triton launch failed with CUDA error {status}")
            self.submitted_launches += 1

    @contextmanager
    def suspend(self):
        """Submit the queued launches before doing immediate work, such as tuning."""
        self.flush()
        previous = current_batch()
        _scope.current = None
        try:
            yield
        finally:
            _scope.current = previous


@contextmanager
def batch_launches(kernels, *, allow_strided=False):
    """Group explicit CUDA Triton launches in a caller-owned inference pipeline.

    Pass upstream JITFunction objects for the allowed kernels. The surrounding
    code may allocate buffers and inspect metadata. It must flush before reading
    their values, constructing dependent Jittor computations, switching devices,
    or timing autotuning trials. The scope submits fresh launches on every call.
    Set `allow_strided` when all selected kernels honor the physical strides
    of any noncontiguous tensor arguments. Otherwise these launches are
    submitted individually.
    """
    previous = current_batch()
    if previous is not None:
        previous.flush()
    batch = _LaunchBatch(kernels, allow_strided=allow_strided)
    _scope.current = batch
    try:
        yield batch
        batch.flush()
    except BaseException:
        batch._commands.clear()
        raise
    finally:
        _scope.current = previous
