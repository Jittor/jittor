"""Regression tests for ``torch.return_types`` structseq contract and namespace."""
import copy
import pickle

import pytest
import torch
import torch.utils._pytree as pytree


EXPECTED_RETURN_TYPE_NAMES = frozenset({
    "aminmax", "aminmax_out",
    "cummax", "cummax_out",
    "cummin", "cummin_out",
    "frexp", "frexp_out",
    "geqrf", "geqrf_out",
    "histogram", "histogram_out", "histogramdd",
    "kthvalue", "kthvalue_out",
    "linalg_cholesky_ex", "linalg_cholesky_ex_out",
    "linalg_eig", "linalg_eig_out",
    "linalg_eigh", "linalg_eigh_out",
    "linalg_inv_ex", "linalg_inv_ex_out",
    "linalg_ldl_factor", "linalg_ldl_factor_out",
    "linalg_ldl_factor_ex", "linalg_ldl_factor_ex_out",
    "linalg_lstsq", "linalg_lstsq_out",
    "linalg_lu", "linalg_lu_out",
    "linalg_lu_factor", "linalg_lu_factor_out",
    "linalg_lu_factor_ex", "linalg_lu_factor_ex_out",
    "linalg_qr", "linalg_qr_out",
    "linalg_slogdet", "linalg_slogdet_out",
    "linalg_solve_ex", "linalg_solve_ex_out",
    "linalg_svd", "linalg_svd_out",
    "lu_unpack", "lu_unpack_out",
    "max", "max_out",
    "median", "median_out",
    "min", "min_out",
    "mode", "mode_out",
    "nanmedian", "nanmedian_out",
    "qr", "qr_out",
    "slogdet", "slogdet_out",
    "sort", "sort_out",
    "svd", "svd_out",
    "topk", "topk_out",
    "triangular_solve", "triangular_solve_out",
})


def _assert_structseq_contract(result, rt_name, expected_fields):
    expected_cls = getattr(torch.return_types, rt_name)
    assert type(result) is expected_cls
    assert isinstance(result, expected_cls)
    assert isinstance(result, tuple)
    assert expected_cls.__module__ == "torch.return_types"
    assert expected_cls.__name__ == rt_name
    assert not hasattr(result, "_fields")
    assert not hasattr(expected_cls, "_fields")
    n = len(expected_fields)
    assert (result.n_fields, result.n_sequence_fields, result.n_unnamed_fields) == (n, n, 0)
    assert expected_cls.__match_args__ == tuple(expected_fields)
    assert repr(result).startswith(f"torch.return_types.{rt_name}(\n")
    for idx, field in enumerate(expected_fields):
        assert getattr(result, field) is result[idx]
    with pytest.raises(AttributeError):
        setattr(result, expected_fields[0], None)

    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is expected_cls
    assert len(restored) == n

    copied = copy.copy(result)
    deep = copy.deepcopy(result)
    assert type(copied) is expected_cls
    assert type(deep) is expected_cls

    leaves, spec = pytree.tree_flatten(result)
    rebuilt = pytree.tree_unflatten(leaves, spec)
    assert type(rebuilt) is expected_cls
    assert len(rebuilt) == n


def test_return_types_namespace_completeness():
    rt = torch.return_types
    assert hasattr(rt, "return_types")
    assert hasattr(rt, "all_return_types")
    assert hasattr(rt, "pytree_register_structseq")
    assert hasattr(rt, "register_pytree_node")
    assert hasattr(rt, "SequenceKey")
    assert not hasattr(rt, "eigh")
    exposed_types = {
        name for name in dir(rt)
        if not name.startswith("_") and isinstance(getattr(rt, name), type)
        and issubclass(getattr(rt, name), tuple)
    }
    assert exposed_types == EXPECTED_RETURN_TYPE_NAMES
    assert len(rt.all_return_types) == len(EXPECTED_RETURN_TYPE_NAMES)
    for cls in rt.all_return_types:
        assert cls.__module__ == "torch.return_types"
        assert cls in pytree.SUPPORTED_NODES
        assert getattr(rt.return_types, cls.__name__) is cls


@pytest.mark.parametrize(
    "label,call,rt_name,fields",
    [
        ("sort", lambda x, e, o: torch.sort(x, dim=-1), "sort", ("values", "indices")),
        ("sort_method", lambda x, e, o: x.sort(dim=-1), "sort", ("values", "indices")),
        ("topk", lambda x, e, o: torch.topk(x, 2, dim=-1), "topk", ("values", "indices")),
        ("topk_method", lambda x, e, o: x.topk(2, dim=-1), "topk", ("values", "indices")),
        ("median", lambda x, e, o: torch.median(x, dim=-1), "median", ("values", "indices")),
        ("nanmedian", lambda x, e, o: torch.nanmedian(x, dim=-1), "nanmedian", ("values", "indices")),
        ("kthvalue", lambda x, e, o: torch.kthvalue(x, 2, dim=-1), "kthvalue", ("values", "indices")),
        ("kthvalue_method", lambda x, e, o: x.kthvalue(2, dim=-1), "kthvalue", ("values", "indices")),
        ("max", lambda x, e, o: torch.max(x, dim=-1), "max", ("values", "indices")),
        ("max_method", lambda x, e, o: x.max(dim=-1), "max", ("values", "indices")),
        ("min", lambda x, e, o: torch.min(x, dim=-1), "min", ("values", "indices")),
        ("min_method", lambda x, e, o: x.min(dim=-1), "min", ("values", "indices")),
        ("mode", lambda x, e, o: torch.mode(x, dim=-1), "mode", ("values", "indices")),
        ("mode_method", lambda x, e, o: x.mode(dim=-1), "mode", ("values", "indices")),
        ("cummax", lambda x, e, o: torch.cummax(x, dim=-1), "cummax", ("values", "indices")),
        ("cummax_method", lambda x, e, o: x.cummax(dim=-1), "cummax", ("values", "indices")),
        ("cummin", lambda x, e, o: torch.cummin(x, dim=-1), "cummin", ("values", "indices")),
        ("cummin_method", lambda x, e, o: x.cummin(dim=-1), "cummin", ("values", "indices")),
        ("aminmax", lambda x, e, o: torch.aminmax(x), "aminmax", ("min", "max")),
        ("aminmax_method", lambda x, e, o: x.aminmax(), "aminmax", ("min", "max")),
        ("svd", lambda x, e, o: torch.svd(e), "svd", ("U", "S", "V")),
        ("linalg_qr", lambda x, e, o: torch.linalg.qr(e), "linalg_qr", ("Q", "R")),
        ("linalg_svd", lambda x, e, o: torch.linalg.svd(e), "linalg_svd", ("U", "S", "Vh")),
        ("linalg_lstsq", lambda x, e, o: torch.linalg.lstsq(e, o), "linalg_lstsq",
         ("solution", "residuals", "rank", "singular_values")),
        ("linalg_cholesky_ex", lambda x, e, o: torch.linalg.cholesky_ex(e), "linalg_cholesky_ex", ("L", "info")),
        ("linalg_eigh", lambda x, e, o: torch.linalg.eigh(e), "linalg_eigh", ("eigenvalues", "eigenvectors")),
        ("linalg_eig", lambda x, e, o: torch.linalg.eig(e), "linalg_eig", ("eigenvalues", "eigenvectors")),
        ("linalg_inv_ex", lambda x, e, o: torch.linalg.inv_ex(e), "linalg_inv_ex", ("inverse", "info")),
        ("linalg_lu_factor", lambda x, e, o: torch.linalg.lu_factor(e), "linalg_lu_factor", ("LU", "pivots")),
        ("linalg_lu_factor_ex", lambda x, e, o: torch.linalg.lu_factor_ex(e), "linalg_lu_factor_ex",
         ("LU", "pivots", "info")),
    ],
)
def test_operator_return_types_contract(label, call, rt_name, fields):
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    eye = torch.eye(3)
    ones = torch.ones(3, 1)
    result = call(x, eye, ones)
    _assert_structseq_contract(result, rt_name, fields)


def test_out_variant_return_types_contract():
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    eye = torch.eye(3)

    _assert_structseq_contract(
        torch.sort(x, dim=-1, out=(torch.empty_like(x), torch.empty(3, 4, dtype=torch.long))),
        "sort_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.topk(x, 2, dim=-1, out=(torch.empty(3, 2), torch.empty(3, 2, dtype=torch.long))),
        "topk_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.median(x, dim=-1, out=(torch.empty(3), torch.empty(3, dtype=torch.long))),
        "median_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.nanmedian(x, dim=-1, out=(torch.empty(3), torch.empty(3, dtype=torch.long))),
        "nanmedian_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.max(x, dim=-1, out=(torch.empty(3), torch.empty(3, dtype=torch.long))),
        "max_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.min(x, dim=-1, out=(torch.empty(3), torch.empty(3, dtype=torch.long))),
        "min_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.mode(x, dim=-1, out=(torch.empty(3), torch.empty(3, dtype=torch.long))),
        "mode_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.kthvalue(x, 2, dim=-1, out=(torch.empty(3), torch.empty(3, dtype=torch.long))),
        "kthvalue_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.cummax(x, dim=-1, out=(torch.empty_like(x), torch.empty(3, 4, dtype=torch.long))),
        "cummax_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.cummin(x, dim=-1, out=(torch.empty_like(x), torch.empty(3, 4, dtype=torch.long))),
        "cummin_out", ("values", "indices"),
    )
    _assert_structseq_contract(
        torch.aminmax(x, out=(torch.empty(()), torch.empty(()))),
        "aminmax_out", ("min", "max"),
    )
    _assert_structseq_contract(
        torch.linalg.eigh(eye, out=(torch.empty(3), torch.empty(3, 3))),
        "linalg_eigh_out", ("eigenvalues", "eigenvectors"),
    )
    _assert_structseq_contract(
        torch.linalg.cholesky_ex(eye, out=(torch.empty(3, 3), torch.empty((), dtype=torch.int32))),
        "linalg_cholesky_ex_out", ("L", "info"),
    )
    _assert_structseq_contract(
        torch.linalg.lu_factor(eye, out=(torch.empty(3, 3), torch.empty(3, dtype=torch.int32))),
        "linalg_lu_factor_out", ("LU", "pivots"),
    )
    _assert_structseq_contract(
        torch.linalg.lu_factor_ex(
            eye, out=(torch.empty(3, 3), torch.empty(3, dtype=torch.int32), torch.empty((), dtype=torch.int32)),
        ),
        "linalg_lu_factor_ex_out", ("LU", "pivots", "info"),
    )


def test_structseq_constructor_validation():
    s = torch.return_types.sort((torch.tensor([1.0]), torch.tensor([0])))
    assert type(s) is torch.return_types.sort
    with pytest.raises(TypeError, match="takes a dict as second arg"):
        torch.return_types.sort(torch.tensor([1.0]), torch.tensor([0]))
    with pytest.raises(TypeError, match="takes a 2-sequence"):
        torch.return_types.sort((torch.tensor([1.0]),))
