"""Structural contract guarding CodeOp decoupling from epilogue fusion and RoPE tokens."""

from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[3]


def _read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def test_code_op_header_decouples_linear_epilogue_state():
    header = _read("src/ops/composite/code_op.h")
    assert "struct LinearEpilogueOffer" not in header
    assert "struct LinearEpilogueConsumer" not in header
    assert "linear_epilogue_offer" not in header
    assert "linear_epilogue_consumer" not in header
    assert "try_fuse_linear_epilogue(" not in header

    assert "struct CodeLinearEpilogueState;" in header
    assert "std::unique_ptr<CodeLinearEpilogueState> linear_epilogue;" in header
    assert "~CodeOp() override;" in header


def test_code_op_and_code_source_do_not_own_epilogue_or_rope_token():
    code_op_cc = _read("src/ops/composite/code_op.cc")
    code_source_h = _read("src/ops/composite/code_source.h")

    assert "rotate_half_code_token" not in code_op_cc
    assert "rotate_half_code_token" not in code_source_h
    assert "CodeOp::try_fuse_linear_epilogue" not in code_op_cc
    assert "CodeOp::~CodeOp()" in code_op_cc
    assert "code_try_fuse_linear_epilogue(" in code_op_cc


def test_linear_epilogue_module_owns_state_helpers_and_fusion():
    header = _read("src/ops/composite/code_linear_epilogue.h")
    source = _read("src/ops/composite/code_linear_epilogue.cc")

    for symbol in (
        "struct LinearEpilogueOffer",
        "struct LinearEpilogueConsumer",
        "struct CodeLinearEpilogueState",
        "ensure_code_linear_epilogue(",
        "peek_code_linear_epilogue_offer(",
        "code_has_active_linear_epilogue_consumer(",
        "bool code_try_fuse_linear_epilogue(CodeOp* consumer_op, bool planning_held);",
    ):
        assert symbol in header, symbol

    assert "bool code_try_fuse_linear_epilogue(CodeOp* consumer_op, bool planning_held)" in source


def test_rope_code_token_module_owns_rotate_half_token():
    header = _read("src/ops/composite/rope_code_token.h")
    source = _read("src/ops/composite/rope_code_token.cc")

    assert "const string& rotate_half_code_token();" in header
    assert "const string& rotate_half_code_token()" in source
    assert "code_source_token(" in source

    for caller in (
        "src/bindings/pyjt/fast/py_fast_arithmetic_views.cc",
        "src/bindings/pyjt/py_rope_provenance.cc",
        "src/ops/rocm_rotary_fusion.h",
    ):
        assert '#include "ops/composite/rope_code_token.h"' in _read(caller), caller


def test_no_stale_inline_linear_epilogue_field_references():
    stale_pattern = re.compile(
        r"\b(?:linear_epilogue_offer|linear_epilogue_consumer)\b"
        r"|->try_fuse_linear_epilogue\("
        r"|\bCodeOp::try_fuse_linear_epilogue\b"
    )
    offenders = []
    for root_name in ("src", "backends"):
        root = REPO_ROOT / root_name
        if not root.is_dir():
            continue
        for suffix in ("*.h", "*.cc"):
            for path in sorted(root.rglob(suffix)):
                text = path.read_text(encoding="utf-8")
                for lineno, line in enumerate(text.splitlines(), 1):
                    if stale_pattern.search(line):
                        offenders.append(
                            f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}"
                        )
    assert not offenders, "stale CodeOp inline linear epilogue references:\n" + "\n".join(offenders)
