"""PyTorch-compatible ``torch.utils.flop_counter`` for Jittor Torch shim."""
from __future__ import annotations

from collections import defaultdict
from functools import wraps
from math import prod
import threading
import warnings
from typing import Any, Callable

import jittor as jt

suffixes = ["", "K", "M", "B", "T"]
flop_registry: dict[Any, Callable[..., int]] = {}

_ACTIVE_MODES: list["FlopCounterMode"] = []
_SAVED_ATTRS: list[tuple[Any, str, Any]] = []
_HOOK_LOCK = threading.RLock()
_LOCAL = threading.local()
_DEFAULTS_REGISTERED = False
def get_suffix_str(number: int | float) -> str:
    index = max(0, min(len(suffixes) - 1, (len(str(int(number))) - 2) // 3))
    return suffixes[index]
def convert_num_with_suffix(number: int | float, suffix: str) -> str:
    index = suffixes.index(suffix)
    value = f"{number / 1000 ** index:.3f}"
    return value + suffixes[index]
def convert_to_percent_str(num: int | float, denom: int | float) -> str:
    if denom == 0:
        return "0%"
    return f"{num / denom:.2%}"
def _tree_map(fn: Callable[[Any], Any], obj: Any) -> Any:
    if isinstance(obj, list):
        return [_tree_map(fn, x) for x in obj]
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_tree_map(fn, x) for x in obj))
        return tuple(_tree_map(fn, x) for x in obj)
    if isinstance(obj, dict):
        return {k: _tree_map(fn, v) for k, v in obj.items()}
    return fn(obj)

class _ShapeBox(tuple):
    pass
def get_shape(i: Any) -> Any:
    if isinstance(i, _ShapeBox):
        return tuple(i)
    if isinstance(i, jt.Var) or hasattr(i, "shape"):
        shape = getattr(i, "shape", None)
        if shape is not None and not isinstance(i, type):
            return tuple(int(d) for d in shape)
    return i
def shape_wrapper(f: Callable[..., int]) -> Callable[..., int]:
    @wraps(f)
    def nf(*args: Any, out_val: Any = None, **kwargs: Any) -> int:
        args_s, kwargs_s, out_shape = _tree_map(get_shape, (args, kwargs, out_val))
        return f(*args_s, out_shape=out_shape, **kwargs_s)

    return nf
def _get_torch_ns() -> Any:
    from .context import get_install_context
    return get_install_context(jt).target_namespace
def _is_overload_packet(target: Any) -> bool:
    from ._library_aten_dispatch import _AtenOpOverloadProxy, _AtenOpProxy
    from .library_metadata import _OpOverloadPacketProxy
    if isinstance(target, _AtenOpOverloadProxy):
        return False
    if isinstance(target, (_AtenOpProxy, _OpOverloadPacketProxy)):
        return True
    torch_ns = _get_torch_ns()
    ops_mod = getattr(torch_ns, "_ops", None)
    packet_cls = getattr(ops_mod, "OpOverloadPacket", None)
    if packet_cls is not None and isinstance(target, packet_cls):
        # _RegisteredOp serves both packet and overload; reject explicit `.default` style if overload set
        name = getattr(target, "__name__", "")
        qual = getattr(target, "_qualname", "")
        if "." in name and qual.endswith("." + name.split(".")[-1]):
            return False
        return True
    return type(target).__name__ == "JITFunction"
def register_flop_formula(
    targets: Any, get_raw: bool = False
) -> Callable[[Callable[..., int]], Callable[..., int]]:
    def register_fun(flop_formula: Callable[..., int]) -> Callable[..., int]:
        wrapped = flop_formula
        if not get_raw:
            wrapped = shape_wrapper(flop_formula)
        else:
            setattr(wrapped, "_get_raw", True)

        def register(target: Any) -> None:
            if not _is_overload_packet(target):
                raise ValueError(
                    "register_flop_formula(targets): expected each target to be "
                    "OpOverloadPacket (i.e. torch.ops.mylib.foo), or JitFunction"
                    f", got {target} which is of type {type(target)}"
                )
            if target in flop_registry:
                raise RuntimeError(f"duplicate registrations for {target}")
            flop_registry[target] = wrapped

        _tree_map(register, targets)
        return wrapped

    return register_fun
def mm_flop(a_shape: Any, b_shape: Any, *args: Any, out_shape: Any = None, **kwargs: Any) -> int:
    m, k = a_shape
    k2, n = b_shape
    if k != k2:
        raise AssertionError(f"matmul: inner dimensions must match (k == k2), got {k} and {k2}")
    return int(m * n * 2 * k)
def addmm_flop(
    self_shape: Any, a_shape: Any, b_shape: Any, out_shape: Any = None, **kwargs: Any
) -> int:
    return mm_flop(a_shape, b_shape)
def bmm_flop(a_shape: Any, b_shape: Any, out_shape: Any = None, **kwargs: Any) -> int:
    b, m, k = a_shape
    b2, k2, n = b_shape
    if b != b2:
        raise AssertionError(f"bmm: batch dimensions must match (b == b2), got {b} and {b2}")
    if k != k2:
        raise AssertionError(f"bmm: inner dimensions must match (k == k2), got {k} and {k2}")
    return int(b * m * n * 2 * k)
def baddbmm_flop(
    self_shape: Any, a_shape: Any, b_shape: Any, out_shape: Any = None, **kwargs: Any
) -> int:
    return bmm_flop(a_shape, b_shape)
def _scaled_mm_flop(
    a_shape: Any, b_shape: Any, *args: Any, out_shape: Any = None, **kwargs: Any
) -> int:
    return mm_flop(a_shape, b_shape)
def conv_flop_count(
    x_shape: list[int] | tuple[int, ...],
    w_shape: list[int] | tuple[int, ...],
    out_shape: list[int] | tuple[int, ...],
    transposed: bool = False,
) -> int:
    batch_size = x_shape[0]
    conv_shape = (x_shape if transposed else out_shape)[2:]
    c_out, c_in, *filter_size = w_shape
    return int(prod(conv_shape) * prod(filter_size) * batch_size * c_out * c_in * 2)
def conv_flop(
    x_shape: Any,
    w_shape: Any,
    _bias: Any = None,
    _stride: Any = None,
    _padding: Any = None,
    _dilation: Any = None,
    transposed: bool = False,
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    return conv_flop_count(x_shape, w_shape, out_shape, transposed=bool(transposed))
def conv_backward_flop(
    grad_out_shape: Any,
    x_shape: Any,
    w_shape: Any,
    _bias: Any,
    _stride: Any,
    _padding: Any,
    _dilation: Any,
    transposed: bool,
    _output_padding: Any,
    _groups: Any,
    output_mask: Any,
    out_shape: Any,
) -> int:
    def t(shape: Any) -> list[int]:
        return [shape[1], shape[0]] + list(shape[2:])

    flop_count = 0
    if output_mask[0]:
        grad_input_shape = get_shape(out_shape[0])
        flop_count += conv_flop_count(grad_out_shape, w_shape, grad_input_shape, not transposed)
    if output_mask[1]:
        grad_weight_shape = get_shape(out_shape[1])
        if transposed:
            flop_count += conv_flop_count(t(grad_out_shape), t(x_shape), t(grad_weight_shape), transposed=False)
        else:
            flop_count += conv_flop_count(t(x_shape), t(grad_out_shape), t(grad_weight_shape), transposed=False)
    return int(flop_count)
def sdpa_flop_count(query_shape: Any, key_shape: Any, value_shape: Any) -> int:
    b, h, s_q, d_q = query_shape
    _b2, _h2, s_k, _d2 = key_shape
    _b3, _h3, _s3, d_v = value_shape
    if not (b == _b2 == _b3 and h == _h2 == _h3 and d_q == _d2 and s_k == _s3):
        raise AssertionError("sdpa_flop_count: query/key/value shapes are incompatible")
    total = bmm_flop((b * h, s_q, d_q), (b * h, d_q, s_k))
    total += bmm_flop((b * h, s_q, s_k), (b * h, s_k, d_v))
    return int(total)
def sdpa_flop(
    query_shape: Any, key_shape: Any, value_shape: Any, *args: Any, out_shape: Any = None, **kwargs: Any
) -> int:
    return sdpa_flop_count(query_shape, key_shape, value_shape)
def sdpa_backward_flop_count(
    grad_out_shape: Any, query_shape: Any, key_shape: Any, value_shape: Any
) -> int:
    b, h, s_q, d_q = query_shape
    _b2, _h2, s_k, _d2 = key_shape
    _b3, _h3, _s3, d_v = value_shape
    _b4, _h4, _s4, _d4 = grad_out_shape
    if not (b == _b2 == _b3 == _b4 and h == _h2 == _h3 == _h4 and d_q == _d2):
        raise AssertionError("sdpa_backward_flop_count: batch/heads/dimension mismatch among tensors")
    if not (d_v == _d4 and s_k == _s3 and s_q == _s4):
        raise AssertionError("sdpa_backward_flop_count: grad_out/value/key/query shapes are incompatible")
    total = bmm_flop((b * h, s_q, d_q), (b * h, d_q, s_k))
    total += bmm_flop((b * h, s_q, d_v), (b * h, d_v, s_k))
    total += bmm_flop((b * h, s_k, s_q), (b * h, s_q, d_v))
    total += bmm_flop((b * h, s_q, s_k), (b * h, s_k, d_q))
    total += bmm_flop((b * h, d_q, s_q), (b * h, s_q, s_k))
    return int(total)
def sdpa_backward_flop(
    grad_out_shape: Any,
    query_shape: Any,
    key_shape: Any,
    value_shape: Any,
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    return sdpa_backward_flop_count(grad_out_shape, query_shape, key_shape, value_shape)
def ensure_default_formulas(torch_ns: Any) -> None:
    global _DEFAULTS_REGISTERED, mm_flop, addmm_flop, bmm_flop, baddbmm_flop
    global _scaled_mm_flop, conv_flop, conv_backward_flop, sdpa_flop, sdpa_backward_flop
    ops_obj = getattr(torch_ns, "ops", None)
    if _DEFAULTS_REGISTERED or ops_obj is None or not hasattr(ops_obj, "aten"):
        return
    aten = ops_obj.aten
    _DEFAULTS_REGISTERED = True
    mm_flop = register_flop_formula(aten.mm)(mm_flop)
    addmm_flop = register_flop_formula(aten.addmm)(addmm_flop)
    bmm_flop = register_flop_formula(aten.bmm)(bmm_flop)
    baddbmm_flop = register_flop_formula(aten.baddbmm)(baddbmm_flop)
    _scaled_mm_flop = register_flop_formula(aten._scaled_mm)(_scaled_mm_flop)
    conv_flop = register_flop_formula([
        aten.convolution,
        aten._convolution,
        aten.cudnn_convolution,
        aten._slow_conv2d_forward,
        aten.convolution_overrideable,
    ])(conv_flop)
    conv_backward_flop = register_flop_formula(aten.convolution_backward)(conv_backward_flop)
    sdpa_flop = register_flop_formula([
        aten._scaled_dot_product_efficient_attention,
        aten._scaled_dot_product_flash_attention,
        aten._scaled_dot_product_cudnn_attention,
    ])(sdpa_flop)
    sdpa_backward_flop = register_flop_formula([
        aten._scaled_dot_product_efficient_attention_backward,
        aten._scaled_dot_product_flash_attention_backward,
        aten._scaled_dot_product_cudnn_attention_backward,
    ])(sdpa_backward_flop)
    utils_mod = getattr(torch_ns, "utils", None)
    fc_mod = getattr(utils_mod, "flop_counter", None)
    if fc_mod is not None:
        for _fn_name in ("mm_flop", "addmm_flop", "bmm_flop", "baddbmm_flop", "conv_flop", "conv_backward_flop", "sdpa_flop", "sdpa_backward_flop"):
            setattr(fc_mod, _fn_name, globals()[_fn_name])
def _emit_op(
    packet: Any,
    out: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    bwd_fn: Callable[[Any], list[tuple[Any, tuple[Any, ...], Any]]] | None = None,
) -> Any:
    for fc in list(_ACTIVE_MODES):
        fc._count_flops(packet, out, args, kwargs)
        if bwd_fn is not None and isinstance(out, jt.Var) and getattr(out, "requires_grad", False):
            parents = tuple(fc._current_parents())
            out.register_hook(fc._make_backward_hook(parents, bwd_fn))
    return out
def _matmul_decompose(aten: Any, a: Any, b: Any, out: Any) -> None:
    if not (hasattr(a, "shape") and hasattr(b, "shape")):
        return
    sa = tuple(int(x) for x in a.shape)
    sb = tuple(int(x) for x in b.shape)
    da, db = len(sa), len(sb)
    req_a = bool(getattr(a, "requires_grad", False))
    req_b = bool(getattr(b, "requires_grad", False))
    if da == 1 and db == 1:
        _emit_op(aten.dot, out, (a, b), {})
    elif da == 2 and db == 1:
        _emit_op(aten.mv, out, (a, b), {})
    elif da == 1 and db == 2:
        eff_a = _ShapeBox((1, sa[0]))
        eff_b = _ShapeBox(sb)
        bwd = (
            (lambda _g: ([
                *( [(aten.mm, (_ShapeBox((1, sb[1])), _ShapeBox((sb[1], sa[0]))), _ShapeBox((1, sa[0])))] if req_a else [] ),
                *( [(aten.mm, (_ShapeBox((sa[0], 1)), _ShapeBox((1, sb[1]))), eff_b)] if req_b else [] ),
            ]))
            if (req_a or req_b)
            else None
        )
        _emit_op(aten.mm, out, (eff_a, eff_b), {}, bwd)
    elif da >= 2 and db == 2:
        m = prod(sa[:-1])
        k = sa[-1]
        n = sb[1]
        eff_a = _ShapeBox((m, k))
        eff_b = _ShapeBox(sb)
        bwd = (
            (lambda _g: ([
                *( [(aten.mm, (_ShapeBox((m, n)), _ShapeBox((n, k))), eff_a)] if req_a else [] ),
                *( [(aten.mm, (_ShapeBox((k, m)), _ShapeBox((m, n))), eff_b)] if req_b else [] ),
            ]))
            if (req_a or req_b)
            else None
        )
        _emit_op(aten.mm, out, (eff_a, eff_b), {}, bwd)
    elif db >= 3 and da >= 1:
        so = tuple(int(x) for x in out.shape)
        batch = prod(so[:-2]) if len(so) > 2 else 1
        m = 1 if da == 1 else sa[-2]
        k = sa[-1]
        n = sb[-1]
        eff_a = _ShapeBox((batch, m, k))
        eff_b = _ShapeBox((batch, sb[-2], n))
        bwd = (
            (lambda _g: ([
                *( [(aten.bmm, (_ShapeBox((batch, m, n)), _ShapeBox((batch, n, k))), eff_a)] if req_a else [] ),
                *( [(aten.bmm, (_ShapeBox((batch, k, m)), _ShapeBox((batch, m, n))), eff_b)] if req_b else [] ),
            ]))
            if (req_a or req_b)
            else None
        )
        _emit_op(aten.bmm, out, (eff_a, eff_b), {}, bwd)
def _install_hooks(torch_ns: Any) -> None:
    if _SAVED_ATTRS:
        return
    from ._library_aten_dispatch import _AtenOpOverloadProxy, _AtenOpProxy
    from .library_metadata import _OpOverloadPacketProxy
    aten = torch_ns.ops.aten
    tensor_cls = torch_ns.Tensor
    F = torch_ns.nn.functional
    def save_and_set(obj: Any, attr: str, replacement: Any) -> None:
        orig = obj.__dict__.get(attr, getattr(obj, attr))
        _SAVED_ATTRS.append((obj, attr, orig))
        setattr(obj, attr, replacement)

    # Module hierarchy tracking via nn.Module.__call__
    mod_cls = torch_ns.nn.Module
    orig_mod_call = mod_cls.__call__
    def _tracked_mod_call(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
        pushed: list[FlopCounterMode] = []
        for fc in list(_ACTIVE_MODES):
            fc._enter_module(self_mod)
            pushed.append(fc)
        try:
            return orig_mod_call(self_mod, *args, **kwargs)
        finally:
            for fc in reversed(pushed):
                fc._exit_module()

    save_and_set(mod_cls, "__call__", _tracked_mod_call)
    def _guard_call(orig: Callable[..., Any], handler: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(orig)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if getattr(_LOCAL, "in_hook", False) or not _ACTIVE_MODES:
                return orig(*args, **kwargs)
            _LOCAL.in_hook = True
            try:
                out = orig(*args, **kwargs)
                handler(out, *args, **kwargs)
                return out
            finally:
                _LOCAL.in_hook = False

        return wrapper

    # mm / bmm / addmm / baddbmm / matmul
    for holder in (torch_ns, tensor_cls):
        if hasattr(holder, "mm"):
            orig_mm = getattr(holder, "mm")
            save_and_set(
                holder,
                "mm",
                _guard_call(orig_mm, lambda out, a, b, *rest, **kw: _matmul_decompose(aten, a, b, out)),
            )
        if hasattr(holder, "bmm"):
            orig_bmm = getattr(holder, "bmm")
            save_and_set(
                holder,
                "bmm",
                _guard_call(orig_bmm, lambda out, a, b, *rest, **kw: _matmul_decompose(aten, a, b, out)),
            )
        if hasattr(holder, "matmul"):
            orig_matmul = getattr(holder, "matmul")
            save_and_set(
                holder,
                "matmul",
                _guard_call(orig_matmul, lambda out, a, b, *rest, **kw: _matmul_decompose(aten, a, b, out)),
            )
        if hasattr(holder, "addmm"):
            orig_addmm = getattr(holder, "addmm")

            def _on_addmm(out: Any, inp: Any, m1: Any, m2: Any, *rest: Any, **kw: Any) -> None:
                sa = tuple(int(x) for x in m1.shape)
                sb = tuple(int(x) for x in m2.shape)
                req1 = bool(getattr(m1, "requires_grad", False))
                req2 = bool(getattr(m2, "requires_grad", False))
                bwd = (
                    (lambda _g: ([
                        *( [(aten.mm, (_ShapeBox((sa[0], sb[1])), _ShapeBox((sb[1], sa[1]))), _ShapeBox(sa))] if req1 else [] ),
                        *( [(aten.mm, (_ShapeBox((sa[1], sa[0])), _ShapeBox((sa[0], sb[1]))), _ShapeBox(sb))] if req2 else [] ),
                    ]))
                    if (req1 or req2)
                    else None
                )
                _emit_op(aten.addmm, out, (inp, m1, m2), {}, bwd)

            save_and_set(holder, "addmm", _guard_call(orig_addmm, _on_addmm))
        if hasattr(holder, "baddbmm"):
            orig_baddbmm = getattr(holder, "baddbmm")

            def _on_baddbmm(out: Any, inp: Any, b1: Any, b2: Any, *rest: Any, **kw: Any) -> None:
                sa = tuple(int(x) for x in b1.shape)
                sb = tuple(int(x) for x in b2.shape)
                req1 = bool(getattr(b1, "requires_grad", False))
                req2 = bool(getattr(b2, "requires_grad", False))
                bwd = (
                    (lambda _g: ([
                        *( [(aten.bmm, (_ShapeBox((sa[0], sa[1], sb[2])), _ShapeBox((sa[0], sb[2], sa[2]))), _ShapeBox(sa))] if req1 else [] ),
                        *( [(aten.bmm, (_ShapeBox((sa[0], sa[2], sa[1])), _ShapeBox((sa[0], sa[1], sb[2]))), _ShapeBox(sb))] if req2 else [] ),
                    ]))
                    if (req1 or req2)
                    else None
                )
                _emit_op(aten.baddbmm, out, (inp, b1, b2), {}, bwd)

            save_and_set(holder, "baddbmm", _guard_call(orig_baddbmm, _on_baddbmm))

    if hasattr(tensor_cls, "__matmul__"):
        orig_tmm = getattr(tensor_cls, "__matmul__")
        save_and_set(
            tensor_cls,
            "__matmul__",
            _guard_call(orig_tmm, lambda out, a, b: _matmul_decompose(aten, a, b, out)),
        )

    # F.linear & nn.Linear.execute
    def _record_linear(out: Any, inp: Any, weight: Any, bias: Any = None) -> None:
        sx = tuple(int(d) for d in inp.shape)
        sw = tuple(int(d) for d in weight.shape)
        n, k = sw[0], sw[1]
        m = 1 if len(sx) == 1 else prod(sx[:-1])
        eff_x = _ShapeBox((m, k))
        eff_wt = _ShapeBox((k, n))
        req_x = bool(getattr(inp, "requires_grad", False))
        req_w = bool(getattr(weight, "requires_grad", False))
        bwd = (
            (lambda _g: ([
                *( [(aten.mm, (_ShapeBox((m, n)), _ShapeBox((n, k))), eff_x)] if req_x else [] ),
                *( [(aten.mm, (_ShapeBox((n, m)), eff_x), _ShapeBox((n, k)))] if req_w else [] ),
            ]))
            if (req_x or req_w)
            else None
        )
        if bias is not None and len(sx) >= 2:
            _emit_op(aten.addmm, out, (bias, eff_x, eff_wt), {}, bwd)
        else:
            _emit_op(aten.mm, out, (eff_x, eff_wt), {}, bwd)

    if hasattr(F, "linear"):
        orig_flin = F.linear
        save_and_set(F, "linear", _guard_call(orig_flin, _record_linear))
    lin_cls = getattr(torch_ns.nn, "Linear", None)
    if lin_cls is not None and hasattr(lin_cls, "execute"):
        orig_lin_exec = lin_cls.execute
        save_and_set(
            lin_cls,
            "execute",
            _guard_call(orig_lin_exec, lambda out, self_l, x: _record_linear(out, x, self_l.weight, self_l.bias)),
        )

    # Convolutions
    for conv_name, transposed in (
        ("conv1d", False),
        ("conv2d", False),
        ("conv3d", False),
        ("conv_transpose1d", True),
        ("conv_transpose2d", True),
        ("conv_transpose3d", True),
    ):
        if hasattr(F, conv_name):
            orig_conv = getattr(F, conv_name)

            def _make_conv_handler(is_transposed: bool) -> Callable[..., None]:
                def _on_conv(out: Any, inp: Any, weight: Any, bias: Any = None, *rest: Any, **kw: Any) -> None:
                    req_x = bool(getattr(inp, "requires_grad", False))
                    req_w = bool(getattr(weight, "requires_grad", False))
                    req_b = bool(bias is not None and getattr(bias, "requires_grad", False))
                    mask = (req_x, req_w, req_b)
                    sx = _ShapeBox(tuple(int(d) for d in inp.shape))
                    sw = _ShapeBox(tuple(int(d) for d in weight.shape))
                    so = _ShapeBox(tuple(int(d) for d in out.shape))
                    bwd = (
                        (lambda _g: [(
                            aten.convolution_backward,
                            (so, sx, sw, None, None, None, None, is_transposed, None, 1, mask),
                            (sx if req_x else None, sw if req_w else None, None),
                        )])
                        if (req_x or req_w)
                        else None
                    )
                    _emit_op(aten.convolution, out, (inp, weight, bias, None, None, None, is_transposed), {}, bwd)

                return _on_conv

            save_and_set(F, conv_name, _guard_call(orig_conv, _make_conv_handler(transposed)))

    # SDPA (CUDA matches PyTorch fused kernel counting; CPU math path has 0 in PyTorch)
    if hasattr(F, "scaled_dot_product_attention"):
        orig_sdpa = F.scaled_dot_product_attention

        def _on_sdpa(out: Any, q: Any, k: Any, v: Any, *rest: Any, **kw: Any) -> None:
            if not getattr(q, "is_cuda", False):
                return
            sq = _ShapeBox(tuple(int(d) for d in q.shape))
            sk = _ShapeBox(tuple(int(d) for d in k.shape))
            sv = _ShapeBox(tuple(int(d) for d in v.shape))
            so = _ShapeBox(tuple(int(d) for d in out.shape))
            any_grad = any(bool(getattr(t, "requires_grad", False)) for t in (q, k, v))
            bwd = (
                (lambda _g: [(aten._scaled_dot_product_flash_attention_backward, (so, sq, sk, sv), None)])
                if any_grad
                else None
            )
            _emit_op(aten._scaled_dot_product_flash_attention, out, (q, k, v), {}, bwd)

        save_and_set(F, "scaled_dot_product_attention", _guard_call(orig_sdpa, _on_sdpa))

    # Direct torch.ops.<ns>.<op> calls (for custom register_flop_formula & direct aten calls)
    for proxy_cls, get_packet in (
        (_AtenOpProxy, lambda self_p: self_p),
        (_AtenOpOverloadProxy, lambda self_p: object.__getattribute__(self_p, "_packet")),
        (_OpOverloadPacketProxy, lambda self_p: self_p),
    ):
        orig_pcall = proxy_cls.__call__

        def _make_proxy_call(orig_c: Callable[..., Any], pkt_fn: Callable[[Any], Any]) -> Callable[..., Any]:
            def _pcall(self_p: Any, *args: Any, **kwargs: Any) -> Any:
                if getattr(_LOCAL, "in_hook", False) or not _ACTIVE_MODES:
                    return orig_c(self_p, *args, **kwargs)
                pkt = pkt_fn(self_p)
                _LOCAL.in_hook = True
                try:
                    out = orig_c(self_p, *args, **kwargs)
                    if pkt is not None:
                        _emit_op(pkt, out, args, kwargs)
                    return out
                finally:
                    _LOCAL.in_hook = False

            return _pcall

        save_and_set(proxy_cls, "__call__", _make_proxy_call(orig_pcall, get_packet))

    ops_mod = getattr(torch_ns, "_ops", None)
    reg_cls = getattr(ops_mod, "OpOverloadPacket", None)
    if reg_cls is not None and hasattr(reg_cls, "__call__"):
        orig_rcall = reg_cls.__call__

        def _rcall(self_r: Any, *args: Any, **kwargs: Any) -> Any:
            if getattr(_LOCAL, "in_hook", False) or not _ACTIVE_MODES:
                return orig_rcall(self_r, *args, **kwargs)
            _LOCAL.in_hook = True
            try:
                out = orig_rcall(self_r, *args, **kwargs)
                _emit_op(self_r, out, args, kwargs)
                return out
            finally:
                _LOCAL.in_hook = False

        save_and_set(reg_cls, "__call__", _rcall)
def _uninstall_hooks() -> None:
    while _SAVED_ATTRS:
        obj, attr, orig = _SAVED_ATTRS.pop()
        setattr(obj, attr, orig)

class FlopCounterMode:
    """Context manager counting tensor operator FLOPs matching ``torch.utils.flop_counter.FlopCounterMode``."""
    def __init__(
        self,
        mods: Any = None,
        depth: int = 2,
        display: bool = True,
        custom_mapping: dict[Any, Any] | None = None,
    ) -> None:
        torch_ns = _get_torch_ns()
        ensure_default_formulas(torch_ns)
        self.flop_counts: dict[str, dict[Any, int]] = defaultdict(lambda: defaultdict(int))
        self.depth = depth
        self.display = display
        self._active = False
        self._mod_stack: list[str] = []
        self._mod_names: dict[int, str] = {}
        if custom_mapping is None:
            custom_mapping = {}
        if mods is not None:
            warnings.warn("mods argument is not needed anymore, you can stop passing it", stacklevel=2)
        self.flop_registry = {
            **flop_registry,
            **{
                k: v if getattr(v, "_get_raw", False) else shape_wrapper(v)
                for k, v in custom_mapping.items()
            },
        }
    def _enter_module(self, mod: Any) -> None:
        if not self._mod_stack and hasattr(mod, "named_modules"):
            root_name = type(mod).__name__
            for sub_path, sub in mod.named_modules():
                self._mod_names[id(sub)] = f"{root_name}.{sub_path}" if sub_path else root_name
        name = self._mod_names.get(id(mod)) or type(mod).__name__
        self._mod_stack.append(name)
    def _exit_module(self) -> None:
        if self._mod_stack:
            self._mod_stack.pop()
    def _current_parents(self) -> set[str]:
        return {"Global", *self._mod_stack}
    def _make_backward_hook(
        self,
        parents: tuple[str, ...],
        bwd_fn: Callable[[Any], list[tuple[Any, tuple[Any, ...], Any]]],
    ) -> Callable[[Any], None]:
        def _hook(grad: Any) -> None:
            if not self._active:
                return
            for pkt, bwd_args, bwd_out in bwd_fn(grad):
                if pkt in self.flop_registry:
                    cnt = int(self.flop_registry[pkt](*bwd_args, out_val=bwd_out))
                    if cnt:
                        for par in parents:
                            self.flop_counts[par][pkt] += cnt

        return _hook
    def _count_flops(self, func_packet: Any, out: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if func_packet in self.flop_registry:
            flop_count_func = self.flop_registry[func_packet]
            flop_count = int(flop_count_func(*args, **kwargs, out_val=out))
            if flop_count:
                for par in self._current_parents():
                    self.flop_counts[par][func_packet] += flop_count
        return out
    def get_total_flops(self) -> int:
        return int(sum(self.flop_counts["Global"].values()))
    def get_flop_counts(self) -> dict[str, dict[Any, int]]:
        return {k: dict(v) for k, v in self.flop_counts.items() if v}
    def get_table(self, depth: int | None = None) -> str:
        if depth is None:
            depth = self.depth
        if depth is None:
            depth = 999999

        header = ["Module", "FLOP", "% Total"]
        values: list[list[str]] = []
        global_flops = self.get_total_flops()
        global_suffix = get_suffix_str(global_flops)
        is_global_subsumed = False

        def process_mod(mod_name: str, cur_depth: int) -> list[list[str]]:
            nonlocal is_global_subsumed
            total_flops = sum(self.flop_counts[mod_name].values())
            is_global_subsumed |= total_flops >= global_flops
            padding = " " * cur_depth
            rows = [[
                padding + mod_name,
                convert_num_with_suffix(total_flops, global_suffix),
                convert_to_percent_str(total_flops, global_flops),
            ]]
            for k, v in self.flop_counts[mod_name].items():
                rows.append([
                    padding + " - " + str(k),
                    convert_num_with_suffix(v, global_suffix),
                    convert_to_percent_str(v, global_flops),
                ])
            return rows

        for mod in sorted(self.flop_counts.keys()):
            if mod == "Global" or not self.flop_counts[mod]:
                continue
            mod_depth = mod.count(".") + 1
            if mod_depth > depth:
                continue
            values.extend(process_mod(mod, mod_depth - 1))

        if "Global" in self.flop_counts and self.flop_counts["Global"] and not is_global_subsumed:
            for value in values:
                value[0] = " " + value[0]
            values = process_mod("Global", 0) + values

        if not values:
            values = [["Global", "0", "0%"]]

        try:
            import tabulate as _tabulate
        except ImportError:
            widths = [
                max(len(header[col]), *(len(row[col]) for row in values))
                for col in range(3)
            ]
            sep = "  ".join("-" * w for w in widths)
            hdr = f"{header[0]:<{widths[0]}}  {header[1]:>{widths[1]}}  {header[2]:>{widths[2]}}"
            body = [
                f"{r[0]:<{widths[0]}}  {r[1]:>{widths[1]}}  {r[2]:>{widths[2]}}"
                for r in values
            ]
            return "\n".join([hdr, sep, *body])

        _tabulate.PRESERVE_WHITESPACE = True
        return _tabulate.tabulate(values, headers=header, colalign=("left", "right", "right"))
    def __enter__(self) -> "FlopCounterMode":
        torch_ns = _get_torch_ns()
        ensure_default_formulas(torch_ns)
        self.flop_counts.clear()
        self._mod_stack.clear()
        self._mod_names.clear()
        with _HOOK_LOCK:
            if not _ACTIVE_MODES:
                _install_hooks(torch_ns)
            self._active = True
            _ACTIVE_MODES.append(self)
        return self
    def __exit__(self, *args: Any) -> bool:
        if not self._active:
            raise AssertionError("Internal error: FlopCounter.__exit__ called but mode is not active")
        self._active = False
        with _HOOK_LOCK:
            if self in _ACTIVE_MODES:
                _ACTIVE_MODES.remove(self)
            if not _ACTIVE_MODES:
                _uninstall_hooks()
        self._mod_stack.clear()
        if self.display:
            print(self.get_table(self.depth))
        return False

__all__ = [
    "FlopCounterMode",
    "addmm_flop",
    "baddbmm_flop",
    "bmm_flop",
    "conv_backward_flop",
    "conv_flop",
    "conv_flop_count",
    "convert_num_with_suffix",
    "convert_to_percent_str",
    "flop_registry",
    "get_shape",
    "get_suffix_str",
    "mm_flop",
    "register_flop_formula",
    "sdpa_backward_flop",
    "sdpa_backward_flop_count",
    "sdpa_flop",
    "sdpa_flop_count",
    "shape_wrapper",
    "suffixes",
]
