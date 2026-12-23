"""Exercise native operator registration generation without importing Jittor."""

import ast
from pathlib import Path
import re

import pytest

from _helpers.op_registration_generator import load_op_registration_generator as _load_generator
from _helpers.op_registration_generator import compiler_state_free_ast


ROOT = Path(__file__).resolve().parents[3]
JITTOR = ROOT / "python/jittor"


@pytest.mark.parametrize("backend,mask", [
    (None, None),
    ("cpu", "OpBackendCpu"),
    ("accelerator", "OpBackendAccelerator"),
    ("both", "OpBackendAny"),
])
def test_generator_registers_typed_definition_with_explicit_or_class_backend(backend, mask, tmp_path):
    header = ROOT / "src/ops/composite/array_op.h"
    source = _load_generator(tmp_path)([str(header)], backend=backend)
    assert '#include "ops/composite/op_registration.h"' in source
    registration = next(line.strip() for line in source.splitlines()
                        if "register_op_definition<ArrayOp>" in line)
    assert f'R"({header.with_suffix(".cc")})"' in registration
    assert "op_constructor_entry(&make_array)" in registration
    assert "VAR_MEMBER_NAME_AND_OFFSET(output, ArrayOp)" in registration
    assert registration.endswith(f", {mask});" if mask else "});")
    assert "op_registe(" not in source


def test_generator_rejects_unknown_backend_before_reading_headers():
    with pytest.raises(ValueError, match="backend must be"):
        _load_generator()(["missing_op.h"], backend="typo")


@pytest.mark.parametrize("relative", ["src/ops", "src/ops/composite", "backends/cuda/kernels/cublas",
                                      "backends/cpu/libraries/mkl"])
def test_generator_preserves_every_operator_definition(relative, tmp_path):
    headers = sorted((ROOT / relative).glob("*_op.h"))
    assert headers
    source = _load_generator(tmp_path)([str(header) for header in headers], export="registration_test")
    registered = re.findall(r'register_op_definition<\w+>\(\{ "([^"]+)"', source)
    expected = [header.stem[:-3] for header in headers]
    assert registered == expected
    assert "PYJT_MODULE_INIT(registration_test)" in source


def test_custom_library_forwards_backend_into_registration_generator():
    tree = compiler_state_free_ast(ast.parse(
        (JITTOR / "build" / "compilation.py").read_text(encoding="utf8")))
    custom = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "compile_custom_ops")
    assert custom.args.args[-1].arg == "backend"
    assert isinstance(custom.args.defaults[-1], ast.Constant)
    assert custom.args.defaults[-1].value is None
    calls = [node for node in ast.walk(custom) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "gen_jit_op_maker"]
    assert len(calls) == 1
    argument = next(arg.value for arg in calls[0].keywords if arg.arg == "backend")
    assert isinstance(argument, ast.Name) and argument.id == "backend"


@pytest.mark.parametrize("relative,expected", [
    ("build/compile_extern.py", {"mkl": "cpu", "blas": "cpu", "culib": "accelerator", "cutt": "accelerator",
                           "nccl": "accelerator", "hccl": "accelerator", "mpi": None}),
])
def test_optional_libraries_declare_their_actual_backend_family(relative, expected):
    tree = ast.parse((JITTOR / relative).read_text(encoding="utf8"))
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        function = node.value.func
        name = function.id if isinstance(function, ast.Name) else getattr(function, "attr", None)
        if name != "compile_custom_ops":
            continue
        target = node.targets[0].id
        assert target in expected
        backend = next((ast.literal_eval(arg.value) for arg in node.value.keywords
                        if arg.arg == "backend"), None)
        assert backend == expected[target]
        found.add(target)
    assert found == set(expected)

def test_setitem_acl_provenance_members_are_registered_and_null_initialized(tmp_path):
    """The parser and both constructors must agree on all relayable Var* fields."""
    header = ROOT / "src/ops/composite/setitem_op.h"
    cc = ROOT / "src/ops/composite/setitem_op.cc"
    names = ["acl_strided_grad_base", "acl_strided_grad_values",
             "acl_strided_grad_index", "acl_strided_grad_output"]

    generated = _load_generator(tmp_path)([str(header)])
    registration = next(line.strip() for line in generated.splitlines()
                        if "register_op_definition<SetitemOp>" in line)
    registered = re.findall(r"VAR_MEMBER_NAME_AND_OFFSET\(([^,]+), SetitemOp\)", registration)
    assert registered == names

    header_text = header.read_text(encoding="utf8")
    for name in names:
        assert re.search(rf"^\s*Var\s*\*\s*{name}\s*;\s*$", header_text, re.M), name
        assert not re.search(rf"^\s*Var\s*\*\s*{name}\s*=", header_text, re.M), name

    cc_text = cc.read_text(encoding="utf8")
    initializers = re.findall(r"SetitemOp::SetitemOp\([^{};]*\)\s*:\s*([^{}]*)\{", cc_text, re.S)
    assert len(initializers) == 2, len(initializers)
    for initializer in initializers:
        for name in names:
            assert re.search(rf"(?:^|,)\s*{name}\s*\(\s*nullptr\s*\)", initializer), (name, initializer)
