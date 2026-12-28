"""Source scans shared by the standalone build tools and the runtime compiler."""
import re

# Mask comments and literals before looking at braces. A raw string can contain
# a complete second C++ program, including declarations and unmatched quotes.
_NON_CODE = re.compile(
    r'R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"'
    r'|"(?:\\.|[^"\\])*"'
    r"|(?<!\w)'(?:\\.|[^'\\])*'"
    r'|(?P<comment>//[^\n]*|/\*.*?(?:\*/|\Z))',
    re.DOTALL,
)


def strip_cxx_comments(source, *, mask_literals=False):
    """Leave flag descriptions intact unless scanning for C++ declarations."""
    def replace(match):
        if mask_literals or match.group("comment") is not None:
            return " " + "\n" * match.group().count("\n")
        return match.group()

    return _NON_CODE.sub(replace, source)


_CLASS = re.compile(
    r"\b(?:struct|class)\s+(\w+)\s*(?:final\s*)?(?::\s*([^;{}]*))?\{")
_BRACE = re.compile(r"[{}]")
_VAR_MEMBER_DECL = re.compile(
    r"Var\s*\*\s*(?P<names>\w+(?:\s*,\s*\*\s*\w+)*)\s*;")
_VAR_MEMBER_LOOSE = re.compile(r"^[ \t]*(?:const\s+)?(?:\w+::)*Var\s*\*", re.M)


def _member_sections(source, start, header):
    """Text at class scope, excluding inline function and nested type bodies."""
    depth = 0
    for brace in _BRACE.finditer(source, start):
        if not depth:
            yield source[start:brace.start()]
            if brace.group() == "}":
                return
        depth += 1 if brace.group() == "{" else -1
        if not depth:
            start = brace.end()
    raise ValueError(f"{header}: unterminated operator definition")


def parse_var_members(src, header="<src>", *, owner=None):
    """Collect direct Var* members of the registered operator in source order.

    Code generation supplies its exact class name. A standalone header check
    instead visits all classes deriving from Op, including names without an
    Op suffix. Reject declarations the relay's offset table cannot represent.
    """
    source = strip_cxx_comments(src, mask_literals=True)
    found = False
    names = []
    for match in _CLASS.finditer(source):
        if owner is not None:
            if match[1] != owner:
                continue
        elif not re.search(r"\bOp\b", match[2] or ""):
            continue
        found = True
        for section in _member_sections(source, match.end(), header):
            for raw in re.findall(r"[^;]+(?:;|$)", section):
                statement = re.sub(r"^\s*(?:public|private|protected)\s*:", "", raw)
                statement = re.sub(r"^[ \t]*#.*$", "", statement, flags=re.M).strip()
                # A declaration macro above a field need not end in ';'.
                pointer = _VAR_MEMBER_LOOSE.search(statement)
                if not pointer:
                    continue
                before = statement[:pointer.start()]
                if before.count("(") > before.count(")"):
                    continue  # function parameter on its own line
                if re.match(r"\s*\w+\s*\(", statement[pointer.end():]):
                    continue  # member function returning Var*
                field = _VAR_MEMBER_DECL.fullmatch(statement[pointer.start():].lstrip())
                if field is None:
                    raise AssertionError(
                        f"{header}: unsupported Var member declaration {statement!r} "
                        f"in {match[1]}. Use Var* name; or Var* a, * b;")
                names.extend(re.findall(r"\w+", field["names"]))
    if owner is not None and not found:
        raise ValueError(f"{header}: operator definition for {owner} not found")
    return names
