"""PyTorch-compatible Tensor string formatting and printoptions support."""

import math


def _get_print_opts(jt_mod):
    from ...context import get_install_context
    ctx = get_install_context(jt_mod, required=False)
    if ctx is not None:
        mod = ctx.registry.module_map.get("torch._tensor_str")
        if mod is not None and hasattr(mod, "PRINT_OPTS"):
            return mod.PRINT_OPTS
    from ..core import _PrintOptions
    return _PrintOptions


class _FloatElemFormatter:
    def __init__(self, values, precision, sci_mode):
        # Validate precision format specifier up front on a probe float so invalid
        # values (e.g. -1 or "x") raise Python's `ValueError: Format specifier missing precision`
        # even on empty / non-finite tensors when formatting floats.
        f"{0.0:.{precision}f}"
        self.precision = precision
        finite_vals = [float(v) for v in values if math.isfinite(float(v))]
        self.int_mode = True
        for v in finite_vals:
            av = abs(v)
            if math.ceil(av) != av or av >= 1e16:
                self.int_mode = False
                break
        if sci_mode is not None:
            self.sci_mode = bool(sci_mode)
        else:
            nz = [abs(v) for v in finite_vals if v != 0.0]
            if not nz:
                self.sci_mode = False
            else:
                mx = max(nz)
                mn = min(nz)
                if (mn > 0.0 and mx / mn > 1000.0) or mx > 1e8 or mn < 1e-4:
                    self.sci_mode = True
                    self.int_mode = False
                else:
                    self.sci_mode = False
        if self.sci_mode:
            self.int_mode = False
        self.max_width = 0
        for v in values:
            s = self._raw_format(float(v))
            if len(s) > self.max_width:
                self.max_width = len(s)

    def _raw_format(self, fv: float) -> str:
        if math.isnan(fv):
            return "nan"
        if math.isinf(fv):
            return "inf" if fv > 0 else "-inf"
        if self.sci_mode:
            return f"{fv:.{self.precision}e}"
        if self.int_mode:
            if self.precision == 0:
                return f"{fv:.0f}"
            return f"{fv:.0f}."
        return f"{fv:.{self.precision}f}"

    def format(self, v) -> str:
        s = self._raw_format(float(v))
        if self.max_width > len(s):
            return s.rjust(self.max_width)
        return s


class _IntBoolFormatter:
    def __init__(self, values, is_bool: bool):
        self.is_bool = is_bool
        self.max_width = 0
        for v in values:
            s = self._raw_format(v)
            if len(s) > self.max_width:
                self.max_width = len(s)

    def _raw_format(self, v) -> str:
        if self.is_bool:
            return "True" if bool(v) else "False"
        return str(int(v))

    def format(self, v) -> str:
        s = self._raw_format(v)
        if self.max_width > len(s):
            return s.rjust(self.max_width)
        return s


class _ComplexFormatter:
    def __init__(self, values, precision, sci_mode):
        reals = [complex(v).real for v in values]
        imags = [complex(v).imag for v in values]
        self.rf = _FloatElemFormatter(reals, precision, sci_mode)
        self.imf = _FloatElemFormatter(imags, precision, sci_mode)
        self.imf.max_width = 0
        max_im = max((len(self.imf._raw_format(abs(im))) for im in imags), default=0)
        self.max_width = self.rf.max_width + 1 + max_im + 1

    def format(self, v) -> str:
        cv = complex(v)
        rs = self.rf.format(cv.real)
        ims = self.imf._raw_format(abs(cv.imag))
        sign = "-" if (cv.imag < 0 or math.copysign(1.0, cv.imag) < 0) else "+"
        return f"{rs}{sign}{ims}j"


def _collect_visible_scalars(arr, summarize: bool, edgeitems: int, out_list: list):
    if arr.ndim == 0:
        out_list.append(arr.item())
        return
    n = arr.shape[0]
    if summarize and not edgeitems:
        return
    if summarize and n > 2 * edgeitems:
        indices = list(range(edgeitems)) + list(range(n - edgeitems, n))
    else:
        indices = list(range(n))
    if arr.ndim == 1:
        for i in indices:
            out_list.append(arr[i].item())
    else:
        for i in indices:
            _collect_visible_scalars(arr[i], summarize, edgeitems, out_list)


def _wrap_1d_items(items, elem_width: int, indent: int, linewidth: int) -> str:
    if not items:
        return "[]"
    element_length = max(1, elem_width) + 2
    elements_per_line = max(1, math.floor((linewidth - indent) / element_length))
    data_lines = [
        items[i : i + elements_per_line] for i in range(0, len(items), elements_per_line)
    ]
    lines = [", ".join(line) for line in data_lines]
    return "[" + ("," + "\n" + " " * (indent + 1)).join(lines) + "]"


def _format_nd(arr, formatter, indent: int, summarize: bool, edgeitems: int, linewidth: int) -> str:
    n = arr.shape[0]
    if n == 0:
        return "[]"
    if arr.ndim == 1:
        if summarize and not edgeitems:
            parts = ["..."]
        elif summarize and n > 2 * edgeitems:
            parts = (
                [formatter.format(arr[i].item()) for i in range(edgeitems)]
                + [" ..."]
                + [formatter.format(arr[i].item()) for i in range(n - edgeitems, n)]
            )
        else:
            parts = [formatter.format(arr[i].item()) for i in range(n)]
        return _wrap_1d_items(parts, formatter.max_width, indent, linewidth)

    sep = ",\n" + ("\n" * (arr.ndim - 2)) + (" " * (indent + 1))
    if summarize and not edgeitems:
        body = "..."
    elif summarize and n > 2 * edgeitems:
        head = [
            _format_nd(arr[i], formatter, indent + 1, summarize, edgeitems, linewidth)
            for i in range(edgeitems)
        ]
        tail = [
            _format_nd(arr[i], formatter, indent + 1, summarize, edgeitems, linewidth)
            for i in range(n - edgeitems, n)
        ]
        body = sep.join(head + ["..."] + tail)
    else:
        sub = [
            _format_nd(arr[i], formatter, indent + 1, summarize, edgeitems, linewidth)
            for i in range(n)
        ]
        body = sep.join(sub)
    return "[" + body + "]"


def _needs_dtype_suffix(dt_name: str, default_float_name: str) -> bool:
    if dt_name == "bool":
        return False
    if dt_name in ("int64",):
        return False
    if dt_name in ("float16", "bfloat16", "float32", "float64"):
        return dt_name != default_float_name
    if dt_name == "complex64":
        return default_float_name != "float32"
    if dt_name == "complex128":
        return default_float_name != "float64"
    return True


def format_torch_tensor(self, indent: int = 0) -> str:
    from jittor._core.dtypes import dtype_name as _jittor_dtype_name
    from ...context import get_install_context
    from . import jt
    from .method_api import _internal_host_numpy

    ctx = get_install_context(jt)
    target = ctx.target_namespace
    opts = _get_print_opts(jt)
    precision = opts.precision
    threshold = opts.threshold
    edgeitems = int(opts.edgeitems)
    linewidth = int(opts.linewidth)
    sci_mode = opts.sci_mode

    prefix = "tensor("
    base_indent = indent + len(prefix)
    dt_name = _jittor_dtype_name(self.dtype)
    default_dt = _jittor_dtype_name(target.get_default_dtype())
    is_meta = bool(getattr(self, "_is_meta", False))
    shape = tuple(int(s) for s in self.shape)
    numel = int(self.numel())

    is_float = dt_name in ("float16", "bfloat16", "float32", "float64")
    is_complex = dt_name in ("complex64", "complex128")
    is_bool = dt_name == "bool"
    grad_fn = getattr(self, "grad_fn", None)
    is_leaf = bool(getattr(self, "is_leaf", True))
    req_grad = bool(getattr(self, "requires_grad", False))

    if is_meta or numel == 0:
        if is_float or is_complex:
            f"{0.0:.{precision}f}"
        data_str = "..." if is_meta else "[]"
    else:
        arr = _internal_host_numpy(self)
        if self.ndim == 0:
            val = arr.reshape(()).item()
            if is_float:
                f"{0.0:.{precision}f}"
                fv = float(val)
                if math.isnan(fv):
                    data_str = "nan"
                elif math.isinf(fv):
                    data_str = "inf" if fv > 0 else "-inf"
                else:
                    use_sci = bool(sci_mode) if sci_mode is not None else (
                        fv != 0.0 and (abs(fv) > 1e8 or abs(fv) < 1e-4)
                    )
                    if use_sci:
                        data_str = f"{fv:.{precision}e}"
                    else:
                        data_str = f"{fv:.{precision}f}"
            elif is_complex:
                fmt = _ComplexFormatter([val], precision, sci_mode)
                data_str = fmt.format(val)
            elif is_bool:
                data_str = "True" if bool(val) else "False"
            else:
                data_str = str(int(val))
        else:
            arr = arr.reshape(shape)
            summarize = numel > threshold
            samples = []
            _collect_visible_scalars(arr, summarize, edgeitems, samples)
            if is_float:
                formatter = _FloatElemFormatter(samples, precision, sci_mode)
            elif is_complex:
                formatter = _ComplexFormatter(samples, precision, sci_mode)
            else:
                formatter = _IntBoolFormatter(samples, is_bool=is_bool)
            data_str = _format_nd(arr, formatter, base_indent, summarize, edgeitems, linewidth)

    suffixes = []
    dev = self.device
    dev_type = getattr(dev, "type", str(dev).split(":")[0])
    if is_meta:
        suffixes.append("device='meta'")
    elif dev_type != "cpu":
        suffixes.append(f"device='{dev}'")

    if is_meta or (numel == 0 and shape != (0,)):
        suffixes.append(f"size={shape}")

    if _needs_dtype_suffix(dt_name, default_dt):
        suffixes.append(f"dtype=torch.{dt_name}")

    if grad_fn is not None and not is_leaf:
        gname = getattr(grad_fn, "name", None) or repr(grad_fn)
        if not gname.startswith("<"):
            gname = f"<{gname}>"
        suffixes.append(f"grad_fn={gname}")
    elif req_grad:
        suffixes.append("requires_grad=True")

    if suffixes:
        return prefix + data_str + ", " + ", ".join(suffixes) + ")"
    return prefix + data_str + ")"
