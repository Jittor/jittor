"""Optional dense FP32 LSTM/GRU inference through native MIOpen."""

import sys
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.backend_libraries import get_library, get_library_ops
from jittor._runtime.core_api import _stop_grad_outputs


_MODES = {"LSTM": 2, "GRU": 3}


def _stock_model(model):
    native = {'LSTM': jt.nn.LSTM, 'GRU': jt.nn.GRU}.get(getattr(model, 'mode', None))
    if native is None:
        return False
    cls = type(model)
    if cls is native:
        return True
    # The Torch frontend publishes distinct canonical subclasses. Admit only
    # those unchanged stock classes, without importing external torch in
    # native mode or bypassing an application's overridden recurrence.
    torch = sys.modules.get('torch')
    return (torch is not None and hasattr(torch, '_torch_compat_install_context')
            and cls is getattr(torch.nn, native.__name__, None)
            and isinstance(model, native)
            and cls.call_rnn_cell is native.call_rnn_cell
            and cls.call_rnn_sequence is native.call_rnn_sequence)


def _operands(x, hx, model):
    """Validate the exact stock layer and return its ordered, live tensors."""
    # This native op has no adjoint. In eval mode with grad enabled (including
    # frozen parameters), leave the existing differentiable recurrence alone.
    if (not _stock_model(model)
            or not jt.flags.no_grad or jt.flags.amp_reg or model.is_training()
            or model.bidirectional or model.proj_size != 0 or model.dropout != 0
            or jt.core.graph_capture_active()
            or "call_rnn_cell" in model.__dict__ or "call_rnn_sequence" in model.__dict__):
        return None
    mode = _MODES.get(model.mode)
    if mode is None or not isinstance(x, jt.Var) or x.ndim != 3:
        return None
    t, b, i = x.shape
    h, l = model.hidden_size, model.num_layers
    gates = 4 if mode == 2 else 3
    if (not 0 < t <= 16384 or not 0 < l <= 64 or i != model.input_size
            or not all(0 < v <= 2147483647 for v in (b, i, h))
            or gates * h > 2147483647 or max(t*b*i, t*b*h, l*b*h) > 2147483647):
        return None
    if mode == 2:
        if not isinstance(hx, tuple) or len(hx) != 2:
            return None
        states = list(hx)
    else:
        states = [hx]
    if any(not isinstance(s, jt.Var) or tuple(s.shape) != (l, b, h) for s in states):
        return None
    weights = []
    for layer in range(l):
        incoming = i if layer == 0 else h
        attrs = [(f"weight_ih_l{layer}", (gates*h, incoming)),
                 (f"weight_hh_l{layer}", (gates*h, h))]
        if model.bias:
            attrs += [(f"bias_ih_l{layer}", (gates*h,)),
                      (f"bias_hh_l{layer}", (gates*h,))]
        for name, shape in attrs:
            value = getattr(model, name, None)
            if not isinstance(value, jt.Var) or tuple(value.shape) != shape:
                return None
            weights.append(value)
    if not all(dtype_name(v.dtype) == "float32" for v in (x, *states, *weights)):
        return None
    return mode, states, weights


def supported(x, hx, model, parameters):
    operands = _operands(x, hx, model)
    if operands is None:
        return False
    library, ops = get_library("hipblas"), get_library_ops("hipblas")
    available = getattr(library, "miopen_rnn_inference_available", None)
    if available is None or getattr(ops, "miopen_rnn_inference", None) is None:
        # SDK without optional MIOpen: registration remains importable and the
        # previous same-device generic route stays available.
        return False
    mode, states, weights = operands
    backend, device = jt.core.dispatch_context([x, *states, *weights])
    if backend != "rocm":
        return False
    t, b, i = x.shape
    return available(device, mode, t, b, i, model.hidden_size, model.num_layers, model.bias)


def inference(x, hx, model, parameters):
    mode, states, weights = _operands(x, hx, model)
    contiguous = lambda v: v if v._storage_is_contiguous() else v.contiguous()
    # RNNBase already converted batch_first to time-major. Materialize actual
    # dense buffers (including noncontiguous weight views) for the SDK.
    state_values, weight_values = [contiguous(v) for v in states], [contiguous(v) for v in weights]
    out = get_library_ops("hipblas").miopen_rnn_inference(
        contiguous(x), state_values, weight_values, mode, model.hidden_size, model.num_layers, model.bias)
    out = _stop_grad_outputs(tuple(out))
    if mode == 2:
        return out[0], (out[1], out[2])
    return out[0], out[1]
