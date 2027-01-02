"""Autograd anomaly detection state, context managers, and backward NaN checks."""

import contextlib
import threading
import warnings

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from ._autograd_graph import AccumulateGrad, get_tensor_grad_fn


_TLS = threading.local()
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_CHECK_THREADS = 0


def is_anomaly_enabled() -> bool:
    """Return True if anomaly detection is currently enabled on this thread."""
    return bool(getattr(_TLS, "enabled", False))


def is_anomaly_check_nan_enabled() -> bool:
    """Return True if NaN checking is enabled when anomaly detection is active."""
    return bool(getattr(_TLS, "check_nan", True))


def is_anomaly_check_active() -> bool:
    """Fast-path check whether anomaly NaN detection is active on this thread."""
    if not _ACTIVE_CHECK_THREADS:
        return False
    return bool(getattr(_TLS, "enabled", False) and getattr(_TLS, "check_nan", True))


def set_anomaly_enabled(mode: bool, check_nan: bool = True) -> None:
    """Enable or disable autograd anomaly detection on the current thread."""
    if type(mode) is not bool:
        raise TypeError(
            "set_anomaly_enabled(): argument 'enabled' (position 1) must be bool, "
            f"not {type(mode).__name__}"
        )
    if type(check_nan) is not bool:
        raise TypeError(
            "set_anomaly_enabled(): argument 'check_nan' (position 2) must be bool, "
            f"not {type(check_nan).__name__}"
        )
    global _ACTIVE_CHECK_THREADS
    prev_active = bool(getattr(_TLS, "enabled", False) and getattr(_TLS, "check_nan", True))
    _TLS.enabled = mode
    _TLS.check_nan = check_nan
    new_active = mode and check_nan
    if new_active != prev_active:
        with _ACTIVE_LOCK:
            _ACTIVE_CHECK_THREADS += 1 if new_active else -1


class detect_anomaly:
    """Context-manager that enables anomaly detection for the autograd engine."""

    def __init__(self, check_nan=True) -> None:
        self.check_nan = check_nan
        self._prev_stack = []
        warnings.warn(
            "Anomaly Detection has been enabled. This mode will increase "
            "the runtime and should only be enabled for debugging.",
            UserWarning,
            stacklevel=2,
        )

    def __enter__(self) -> None:
        prev = (is_anomaly_enabled(), is_anomaly_check_nan_enabled())
        self._prev_stack.append(prev)
        try:
            set_anomaly_enabled(True, self.check_nan)
        except Exception:
            self._prev_stack.pop()
            raise

    def __exit__(self, *args) -> None:
        if self._prev_stack:
            prev, prev_check_nan = self._prev_stack.pop()
            set_anomaly_enabled(prev, prev_check_nan)


class set_detect_anomaly:
    """Context-manager and toggle that sets anomaly detection on or off."""

    def __init__(self, mode: bool, check_nan: bool = True) -> None:
        prev = is_anomaly_enabled()
        prev_check_nan = is_anomaly_check_nan_enabled()
        set_anomaly_enabled(mode, check_nan)
        self.prev = prev
        self.prev_check_nan = prev_check_nan
        self._mode = mode
        self._check_nan = check_nan
        self._prev_stack = [(prev, prev_check_nan)]
        self._entered_once = False

    def __enter__(self) -> None:
        if self._entered_once:
            prev = (is_anomaly_enabled(), is_anomaly_check_nan_enabled())
            self._prev_stack.append(prev)
            set_anomaly_enabled(self._mode, self._check_nan)
        else:
            self._entered_once = True

    def __exit__(self, *args) -> None:
        if self._prev_stack:
            prev, prev_check_nan = self._prev_stack.pop()
            set_anomaly_enabled(prev, prev_check_nan)


def _var_has_nan(value):
    if value is None or not isinstance(value, jt.Var):
        return False
    dt = _jittor_dtype_name(value.dtype)
    if not dt.startswith(("float", "bfloat", "complex")):
        return False
    if getattr(value, "_is_meta", False) or int(value.numel()) == 0:
        return False
    with jt.no_grad():
        detached = value.detach()
        if dt.startswith("complex"):
            return (
                bool(jt.isnan(detached.real).any().item())
                or bool(jt.isnan(detached.imag).any().item())
            )
        return bool(jt.isnan(detached).any().item())


def check_function_backward_grads(bw_label, grads):
    """Raise RuntimeError if any custom Function backward output contains NaN."""
    if not is_anomaly_check_active():
        return
    for idx, grad in enumerate(grads):
        if _var_has_nan(grad):
            raise RuntimeError(
                f"Function '{bw_label}' returned nan values in its {idx}th output."
            )


def raise_if_anomaly_detected(detected):
    if detected:
        fn_name, out_idx = detected[0]
        raise RuntimeError(
            f"Function '{fn_name}' returned nan values in its {out_idx}th output."
        )


@contextlib.contextmanager
def anomaly_backward_scope(roots):
    """Attach temporary node posthooks to detect backward NaNs when anomaly mode is active."""
    if not is_anomaly_check_active():
        yield None
        return
    handles = []
    detected = []
    visited = set()
    stack = []
    for root in roots:
        if isinstance(root, jt.Var):
            node = get_tensor_grad_fn(root)
            if node is not None:
                stack.append(node)
    while stack:
        node = stack.pop()
        if node is None or isinstance(node, AccumulateGrad):
            continue
        nid = getattr(node, "node_id", None)
        if nid is None or nid in visited:
            continue
        visited.add(nid)
        node_name = node.name()

        def _make_hook(name):
            def _check(grad_inputs, grad_outputs):
                if detected:
                    return None
                for idx, grad in enumerate(grad_inputs):
                    if _var_has_nan(grad):
                        detected.append((name, idx))
                        break
                return None
            return _check

        handles.append(node.register_hook(_make_hook(node_name)))
        for child, _ in getattr(node, "next_functions", ()):
            if child is not None and not isinstance(child, AccumulateGrad):
                stack.append(child)
    try:
        yield detected
    finally:
        for handle in handles:
            handle.remove()


for _public_obj in (
    detect_anomaly,
    set_detect_anomaly,
    is_anomaly_enabled,
    is_anomaly_check_nan_enabled,
    set_anomaly_enabled,
):
    _public_obj.__module__ = "jittor.compat.torch.autograd"
