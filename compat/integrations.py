"""Independent optional runtime integrations and their structured report."""

from __future__ import absolute_import
from importlib import import_module
from importlib.util import find_spec

from .diagnostics import EXPECTED, swallowed
from .transaction import active_transaction


def _warning(logger, message):
    if logger is not None:
        logger.w(message)


def _vllm_report(entries):
    """Keep the legacy report key. Only the installed plugin owns activation."""
    selected = [entry for entry in entries
                if entry.kind == "entry_point" and entry.name == "jittor_vllm"]
    if not selected:
        from .module_patcher import MODULE_PATCH_ENTRY_POINT
        for item in entries:
            if (item.kind == "entry_point" and item.name == MODULE_PATCH_ENTRY_POINT
                    and item.status == "failed"):
                return {"ok": False, "armed": False, "status": "failed", "error": item.detail}
        return {"ok": True, "armed": False, "status": "unavailable"}
    if len(selected) != 1:
        return {"ok": False, "armed": False, "status": "ambiguous",
                "error": "Multiple jittor_vllm entry points"}
    entry = selected[0]
    armed = entry.status in ("loaded", "already_loaded")
    result = {"ok": armed or entry.status == "unavailable", "armed": armed, "status": entry.status}
    if not result["ok"]:
        result["error"] = entry.detail or "vLLM registration failed"
    return result


def _optional_shim(name, logger):
    path = "jittor.compat." + name
    try:
        if find_spec(path) is None:
            return {"ok": False, "status": "unavailable", "error": path + " is not installed"}
        import_module(path)
        return {"ok": True}
    except EXPECTED as error:
        # A missing dependency inside an installed shim is a real failure.
        swallowed("integrations.py optional shim " + name, error)
        _warning(logger, "external runtime patch %s skipped: %s" % (name, error))
        return {"ok": False, "error": "%s: %s" % (type(error).__name__, error)}


def apply_external_runtime_patches(logger=None, transaction=None):
    report = {"triton_shim": _optional_shim("triton", logger)}

    try:
        from jittor.compat.module_patcher import install_module_patches

        transaction = transaction or active_transaction()
        patch_report = install_module_patches(transaction=transaction)
        results = [
            {
                "kind": item.kind,
                "name": item.name,
                "callback": item.callback,
                "status": item.status,
                "detail": item.detail,
            }
            for item in patch_report.results
        ]
        report["module_patches"] = {"ok": patch_report.ok, "results": results}
        report["vllm_shim"] = _vllm_report(patch_report.results)
        for item in patch_report.failures:
            _warning(
                logger,
                "external module patch %s (%s) failed: %s"
                % (item.name, item.callback, item.detail or "unknown error"),
            )
    except EXPECTED as error:
        swallowed("integrations.py apply_external_runtime_patches: from jittor.compat.module_patcher import install_module...", error)
        report["module_patches"] = {
            "ok": False,
            "error": "%s: %s" % (type(error).__name__, error),
        }
        report["vllm_shim"] = dict(report["module_patches"], armed=False, status="failed")
        _warning(logger, "external module patch registry failed: %s" % error)

    try:
        from jittor.compat.external_backend import load_external_backend_entry_points

        transaction = transaction or active_transaction()
        backend_results = load_external_backend_entry_points(transaction=transaction)
        results = [
            {
                "name": item.name,
                "value": item.value,
                "status": item.status,
                "detail": item.detail,
            }
            for item in backend_results
        ]
        failures = [item for item in backend_results if item.status == "failed"]
        report["external_backends"] = {"ok": not failures, "results": results}
        for item in failures:
            _warning(
                logger,
                "external backend %s (%s) failed: %s"
                % (item.name, item.value, item.detail or "unknown error"),
            )
    except EXPECTED as error:
        swallowed("integrations.py apply_external_runtime_patches: from jittor.compat.external_backend import load_externa...", error)
        report["external_backends"] = {
            "ok": False,
            "error": "%s: %s" % (type(error).__name__, error),
        }
        _warning(logger, "external backend registry failed: %s" % error)

    apply_external_runtime_patches.last_report = report
    return report


apply_external_runtime_patches.last_report = {}


# ---------------------------------------------------------------------------
# Custom-operator replacements for specific downstream libraries.
#
# torch.library.custom_op is a generic registration API and must not know any
# model's operator names; it used to carry a hard-coded branch for
# "transformers::grouped_mm_fallback" that discarded the caller's own
# implementation.  The knowledge lives here instead, where library-specific
# adaptation belongs, and torch.library looks it up by name.
# ---------------------------------------------------------------------------

def _transformers_grouped_mm_fallback(input, weight, offs=None, *, offsets=None):
    """Row-grouped matmul for the existing Transformers custom op.

    Transformers' schema uses ``offs``; older callers use the ``offsets``
    keyword. The offsets are cumulative row counts. Empty experts are allowed
    and the original fallback promises zeros after the final offset (unlike
    the public grouped GEMM, whose uncovered output rows are unspecified).
    """
    import jittor as jt
    from jittor._core.dtypes import dtype_name
    from .torch.context import get_install_context
    from .torch.frontend import tensor_frontend

    if offs is not None and offsets is not None:
        raise TypeError("grouped_mm received both offs and offsets")
    offs = offsets if offs is None else offs
    if not all(isinstance(value, jt.Var) for value in (input, weight, offs)):
        raise TypeError("grouped_mm requires input, weight and integer offsets tensors")
    if input.ndim != 2 or weight.ndim != 3 or input.shape[1] != weight.shape[1]:
        raise RuntimeError("grouped_mm requires (rows, K) and (groups, K, N) operands")
    if offs.ndim != 1 or offs.shape[0] != weight.shape[0]:
        raise RuntimeError("grouped_mm needs one offset per expert")
    if dtype_name(offs.dtype) not in ("int32", "int64"):
        raise RuntimeError("grouped_mm requires int32 or int64 offsets")
    if input.device != weight.device:
        raise RuntimeError("grouped_mm requires matrix operands on the same device")
    if dtype_name(input.dtype) != dtype_name(weight.dtype):
        raise RuntimeError("grouped_mm requires matrix operands of the same dtype")

    # One host read of the small offset vector (the original custom op also
    # obtains it through tolist()). Validate before building any GEMMs.
    values = offs.numpy().tolist()
    start, rows, width = 0, input.shape[0], weight.shape[2]
    for end in values:
        if end < start or end > rows:
            raise RuntimeError("grouped_mm offsets must be nondecreasing and within the input rows")
        start = end
    context = get_install_context(jt)
    from jittor._core.var import device_scope_like
    with tensor_frontend(context.state["Var"], device=input.device, like=input, default_placement=False), device_scope_like(input, prefer_reference=True):
        # Each weight's existing transpose/view is passed to matmul. One join
        # replaces repeated writes through slices of a large destination; no
        # operand data are transferred through the host.
        start = 0
        pieces = []
        for index, end in enumerate(values):
            if end > start:
                pieces.append(jt.matmul(input[start:end], weight[index]))
            start = end
        has_active = bool(pieces)
        if start < rows or not pieces:
            pieces.append(jt.zeros((rows - start, width), dtype=input.dtype))
        out = pieces[0] if len(pieces) == 1 else jt.concat(pieces, dim=0)
        if not has_active and not jt.flags.no_grad:
            if input.requires_grad:
                out = out + input[:0].sum().cast(input.dtype)
            if weight.requires_grad:
                out = out + weight[:, :0, :].sum().cast(input.dtype)
        return out


_CUSTOM_OP_OVERRIDES = {
    "transformers::grouped_mm_fallback": _transformers_grouped_mm_fallback,
}


def custom_op_overrides():
    """{"namespace::op": implementation} that replace a library's own version."""
    return dict(_CUSTOM_OP_OVERRIDES)
