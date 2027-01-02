"""Canonical ``torch.return_types`` structseq definitions and registration."""
import inspect
from operator import itemgetter

import jittor as jt


# Complete PyTorch 2.11 ``torch.return_types`` structseq field table (67 types).
RETURN_TYPE_SPECS = (
    ("aminmax", ("min", "max")),
    ("aminmax_out", ("min", "max")),
    ("cummax", ("values", "indices")),
    ("cummax_out", ("values", "indices")),
    ("cummin", ("values", "indices")),
    ("cummin_out", ("values", "indices")),
    ("frexp", ("mantissa", "exponent")),
    ("frexp_out", ("mantissa", "exponent")),
    ("geqrf", ("a", "tau")),
    ("geqrf_out", ("a", "tau")),
    ("histogram", ("hist", "bin_edges")),
    ("histogram_out", ("hist", "bin_edges")),
    ("histogramdd", ("hist", "bin_edges")),
    ("kthvalue", ("values", "indices")),
    ("kthvalue_out", ("values", "indices")),
    ("linalg_cholesky_ex", ("L", "info")),
    ("linalg_cholesky_ex_out", ("L", "info")),
    ("linalg_eig", ("eigenvalues", "eigenvectors")),
    ("linalg_eig_out", ("eigenvalues", "eigenvectors")),
    ("linalg_eigh", ("eigenvalues", "eigenvectors")),
    ("linalg_eigh_out", ("eigenvalues", "eigenvectors")),
    ("linalg_inv_ex", ("inverse", "info")),
    ("linalg_inv_ex_out", ("inverse", "info")),
    ("linalg_ldl_factor", ("LD", "pivots")),
    ("linalg_ldl_factor_ex", ("LD", "pivots", "info")),
    ("linalg_ldl_factor_ex_out", ("LD", "pivots", "info")),
    ("linalg_ldl_factor_out", ("LD", "pivots")),
    ("linalg_lstsq", ("solution", "residuals", "rank", "singular_values")),
    ("linalg_lstsq_out", ("solution", "residuals", "rank", "singular_values")),
    ("linalg_lu", ("P", "L", "U")),
    ("linalg_lu_factor", ("LU", "pivots")),
    ("linalg_lu_factor_ex", ("LU", "pivots", "info")),
    ("linalg_lu_factor_ex_out", ("LU", "pivots", "info")),
    ("linalg_lu_factor_out", ("LU", "pivots")),
    ("linalg_lu_out", ("P", "L", "U")),
    ("linalg_qr", ("Q", "R")),
    ("linalg_qr_out", ("Q", "R")),
    ("linalg_slogdet", ("sign", "logabsdet")),
    ("linalg_slogdet_out", ("sign", "logabsdet")),
    ("linalg_solve_ex", ("result", "info")),
    ("linalg_solve_ex_out", ("result", "info")),
    ("linalg_svd", ("U", "S", "Vh")),
    ("linalg_svd_out", ("U", "S", "Vh")),
    ("lu_unpack", ("P", "L", "U")),
    ("lu_unpack_out", ("P", "L", "U")),
    ("max", ("values", "indices")),
    ("max_out", ("values", "indices")),
    ("median", ("values", "indices")),
    ("median_out", ("values", "indices")),
    ("min", ("values", "indices")),
    ("min_out", ("values", "indices")),
    ("mode", ("values", "indices")),
    ("mode_out", ("values", "indices")),
    ("nanmedian", ("values", "indices")),
    ("nanmedian_out", ("values", "indices")),
    ("qr", ("Q", "R")),
    ("qr_out", ("Q", "R")),
    ("slogdet", ("sign", "logabsdet")),
    ("slogdet_out", ("sign", "logabsdet")),
    ("sort", ("values", "indices")),
    ("sort_out", ("values", "indices")),
    ("svd", ("U", "S", "V")),
    ("svd_out", ("U", "S", "V")),
    ("topk", ("values", "indices")),
    ("topk_out", ("values", "indices")),
    ("triangular_solve", ("solution", "cloned_coefficient")),
    ("triangular_solve_out", ("solution", "cloned_coefficient")),
)


def _make_structseq(name, fields):
    """Build a CPython PyStructSequence-compatible tuple subclass."""
    fields = tuple(fields)
    n_fields = len(fields)

    def __new__(cls, sequence, dict_arg=None):
        if dict_arg is not None and not isinstance(dict_arg, dict):
            raise TypeError(
                f"torch.return_types.{name}() takes a dict as second arg, if any"
            )
        inst = tuple.__new__(cls, sequence)
        if len(inst) != n_fields:
            raise TypeError(
                f"torch.return_types.{name}() takes a {n_fields}-sequence "
                f"({len(inst)}-sequence given)"
            )
        return inst

    def __repr__(self):
        body = ",\n".join(f"{field}={value!r}" for field, value in zip(fields, self))
        return f"torch.return_types.{name}(\n{body})"

    def __reduce__(self):
        return (type(self), (tuple(self), {}))

    namespace = {
        "__module__": "torch.return_types",
        "__qualname__": name,
        "__slots__": (),
        "__match_args__": fields,
        "__new__": __new__,
        "__repr__": __repr__,
        "__reduce__": __reduce__,
        "n_fields": n_fields,
        "n_sequence_fields": n_fields,
        "n_unnamed_fields": 0,
    }
    for idx, field in enumerate(fields):
        namespace[field] = property(itemgetter(idx))
    return type(name, (tuple,), namespace)


RETURN_TYPES = {name: _make_structseq(name, fields) for name, fields in RETURN_TYPE_SPECS}
ALL_RETURN_TYPES = tuple(RETURN_TYPES.values())
globals().update(RETURN_TYPES)


def install_return_types(g, registry):
    """Populate ``torch._C._return_types`` and ``torch.return_types`` and register pytree nodes."""
    c_mod = registry.ensure("torch._C._return_types")
    rt_mod = registry.ensure("torch.return_types")

    pytree = getattr(getattr(g, "utils", None), "_pytree", None)
    seq_key = getattr(pytree, "SequenceKey", None)
    register_node = getattr(pytree, "register_pytree_node", None)
    supported_nodes = getattr(pytree, "SUPPORTED_NODES", None)

    def pytree_register_structseq(cls):
        def structseq_flatten(structseq):
            return list(structseq), None

        def structseq_flatten_with_keys(structseq):
            values, context = structseq_flatten(structseq)
            return [(seq_key(i), v) for i, v in enumerate(values)], context

        def structseq_unflatten(values, context):
            return cls(values)

        register_node(
            cls,
            structseq_flatten,
            structseq_unflatten,
            flatten_with_keys_fn=structseq_flatten_with_keys,
        )

    for name, cls in RETURN_TYPES.items():
        setattr(c_mod, name, cls)
        setattr(rt_mod, name, cls)
        if register_node is not None and (supported_nodes is None or cls not in supported_nodes):
            pytree_register_structseq(cls)

    if hasattr(g, "_C"):
        setattr(g._C, "_return_types", c_mod)

    rt_mod.torch = g
    rt_mod.inspect = inspect
    rt_mod.return_types = c_mod
    rt_mod.all_return_types = list(ALL_RETURN_TYPES)
    rt_mod.pytree_register_structseq = pytree_register_structseq
    if seq_key is not None:
        rt_mod.SequenceKey = seq_key
    if register_node is not None:
        rt_mod.register_pytree_node = register_node
    rt_mod.__all__ = ["pytree_register_structseq", "all_return_types", *RETURN_TYPES.keys()]
    g.return_types = rt_mod
    return rt_mod


_NATIVE_RETURN_KEYS = {
    "kthvalue": ("kthvalue", "kthvalue_out"),
    "cummax": ("cummax", "cummax_out"),
    "cummin": ("cummin", "cummin_out"),
    "linalg.svd": ("linalg_svd", "linalg_svd_out"),
    "linalg.inv_ex": ("linalg_inv_ex", "linalg_inv_ex_out"),
}


def wrap_native_return(op_key, result, out_target, args, jittor_mod):
    """Wrap native multi-output results into canonical ``torch.return_types`` structseqs."""
    if op_key == "linalg.svd" and isinstance(result, tuple) and len(result) == 3 and hasattr(result[1], "dtype"):
        from jittor._core.dtypes import dtype_name as _dt_name
        if _dt_name(result[1].dtype).startswith("complex"):
            result = (result[0], result[1].real, result[2])
    pair = _NATIVE_RETURN_KEYS.get(op_key)
    if pair is None:
        return result
    rt_name, out_name = pair
    if out_target is not None:
        from .installers.tensor.ordering import _write_ordering_out
        if (not isinstance(out_target, (tuple, list)) or len(out_target) != 2
                or not all(isinstance(t, jittor_mod.Var) for t in out_target)):
            raise TypeError(f"{op_key}(): out must be a pair of tensors")
        if not jittor_mod.flags.no_grad and any(t.requires_grad for t in (args[0], *out_target)):
            raise RuntimeError(f"{op_key}(): out= does not support automatic differentiation")
        return _write_ordering_out(out_target, result[0], result[1], RETURN_TYPES[out_name], op_key)
    if isinstance(result, tuple):
        return RETURN_TYPES[rt_name](result)
    return result


def tensor_kthvalue(self, k, dim=-1, keepdim=False, *, out=None):
    from .native_api import operation
    op = operation("kthvalue")
    return op(self, k, dim=dim, keepdim=keepdim) if out is None else op(self, k, dim=dim, keepdim=keepdim, out=out)


def tensor_cummax(self, dim, *, out=None):
    from .native_api import operation
    op = operation("cummax")
    return op(self, dim) if out is None else op(self, dim, out=out)


def tensor_cummin(self, dim, *, out=None):
    from .native_api import operation
    op = operation("cummin")
    return op(self, dim) if out is None else op(self, dim, out=out)

