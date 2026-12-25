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


def test_dump_graphs_reserves_inited_flag_slot_and_destructor(generate):
    graph_h = (ROOT / "src/core/graph.h").read_text(encoding="utf-8")
    generated = generate(graph_h, "core/graph.h", "graph")
    assert "tp.tp_basicsize += sizeof(uint64); // GET_INITED_FLAG slot" in generated
    assert "tp.tp_dealloc =" in generated
    assert "~DumpGraphs()" in generated
