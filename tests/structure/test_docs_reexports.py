"""Exercise reference reuse without importing either compute frontend."""

import ast
from pathlib import Path
import runpy

_DOCS = Path(__file__).resolve().parents[2] / "docs"


def _reference_aliases(groups, pages):
    # As in test_docs_structure, keep Sphinx optional for the structure tier.
    path = _DOCS / "_myst_autodoc.py"
    function = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(node, ast.FunctionDef) and node.name == "_reference_aliases")
    scope = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope["_reference_aliases"](groups, pages)


def test_catalog_reports_only_the_same_object_with_the_same_calling_convention():
    find = runpy.run_path(str(_DOCS / "_api_catalog.py"))["_reexports"]

    class Operator:
        def __eq__(self, other):
            raise AssertionError("Identity checks must not call user code")

        def __call__(self, x):
            return x

    operation = Operator()
    records = [
        ("jt.ops.scale", operation, "function", "(x)"),
        ("jt.scale", operation, "function", "(x)"),
        ("jt.other.scale", Operator(), "function", "(x)"),
        ("jt.Tensor.scale", operation, "method", "(x)"),
        ("jt.scale_alt", operation, "function", "(x, axis=-1)"),
    ]
    assert find(records) == [["jt.ops.scale", "jt.scale"]]


def test_separate_reference_pages_are_never_overwritten():
    names = ["torch.nn.Sequential", "torch.nn.ModuleList", "torch.nn.extra"]
    pages = {"torch.nn.Sequential": "api/reference/torch-sequential"}
    assert _reference_aliases([names], pages) == {
        "torch.nn.ModuleList": "torch.nn.Sequential",
        "torch.nn.extra": "torch.nn.Sequential",
    }
    pages["torch.nn.ModuleList"] = "api/reference/torch-module-list"
    assert _reference_aliases([names], pages) == {}
    assert _reference_aliases([names], {}) == {}
