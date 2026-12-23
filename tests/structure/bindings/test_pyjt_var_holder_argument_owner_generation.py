"""Generated argument owners include their actual complete C++ type."""
import ast
import logging
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
COMPILER = ROOT / "python/jittor/build/pyjt_compiler.py"
COMPLETE_INCLUDE = '#include "core/var_holder.h"'


@pytest.fixture
def generate():
    # Execute the real pure generator, excluding only utility-package imports.
    # No fake Core module is installed and no framework is imported.
    tree = ast.parse(COMPILER.read_text())
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom)
        and (node.module or "").split(".")[0] == "jittor_utils")]

    class GeneratorLog:
        def __getattr__(self, name):
            assert name in {"vv", "vvv", "vvvv"}, name

            def debug(message, *args):
                logging.getLogger(__name__).debug(
                    "%s %s", message() if callable(message) else message, args)
            return debug

    namespace = {"LOG": GeneratorLog()}
    exec(compile(tree, str(COMPILER), "exec"), namespace)
    return namespace["compile_src"]


@pytest.mark.parametrize("argument", [
    "VarHolder* value", "VarHolder* value=nullptr", "VarSlices value",
])
def test_holder_argument_owns_a_complete_type_for_any_header_name(generate, argument):
    source = "// @pyjt(accept)\nvoid accept(" + argument + ");\n"
    generated = generate(source, "arbitrary_forward_declarations.h", "forward_probe")
    assert generated.count(COMPLETE_INCLUDE) == 1
    assert generated.index(COMPLETE_INCLUDE) < generated.index(
        '#include "arbitrary_forward_declarations.h"')
    argument_type = argument.split(" ", 1)[0]
    owner_type = ("vector<unique_ptr<VarHolder>>" if argument_type == "VarSlices"
                  else "unique_ptr<VarHolder>")
    assert f"{owner_type} arg0_holder;" in generated
    converter = generate.__globals__["get_pytype_map"](argument_type, 0)
    # VarHolder* stays positional in get_def_code; VarSlices may use keywords.
    source_argument = "args[0]" if argument_type == "VarHolder*" else "_slots[0]"
    assert f"{converter}({source_argument}, arg0_holder)" in generated


def test_actual_public_stream_tensor_binding_includes_its_argument_owner(generate):
    header = ROOT / "src/runtime/public_streams.h"
    source = header.read_text()
    assert "struct VarHolder;" in source
    assert COMPLETE_INCLUDE not in source
    generated = generate(source, str(header), "public_streams")
    assert generated.count(COMPLETE_INCLUDE) == 1
    assert "unique_ptr<VarHolder> arg0_holder;" in generated
    assert "public_stream_record_tensor(arg0,arg1)" in generated


@pytest.mark.parametrize("declaration", [
    "float scalar();", "VarHolder* borrowed();", "void ordinary(int value);",
])
def test_bindings_without_holder_argument_do_not_acquire_the_dependency(generate, declaration):
    generated = generate("// @pyjt(probe)\n" + declaration, "scalar_only.h", "probe")
    assert COMPLETE_INCLUDE not in generated
    assert "unique_ptr<VarHolder>" not in generated
