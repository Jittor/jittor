"""Bounded schema parsing shared by registration checks and mutation lowering."""
import ast
import inspect
import re


def _split(text):
    """Split schema fields without splitting an alias annotation or default."""
    result, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        elif char == "," and depth == 0:
            result.append(text[start:index].strip())
            start = index + 1
    if depth:
        raise NotImplementedError("opcheck: unbalanced schema")
    if text[start:].strip():
        result.append(text[start:].strip())
    return result


_TYPE = re.compile(r"^(Tensor|int|float|bool|str|Scalar|SymInt)(?:\(([a-zA-Z][a-zA-Z0-9_]*)(!)?\)|(!))?(\?)?$")


def _type(text):
    match = _TYPE.fullmatch(text)
    if match is None:
        raise NotImplementedError("opcheck: unsupported schema type " + text)
    kind, alias, annotated_mutable, mutable, optional = match.groups()
    if kind != "Tensor" and (alias or mutable or annotated_mutable):
        raise NotImplementedError("opcheck: aliases require Tensor schema arguments")
    return kind, alias, bool(mutable or annotated_mutable), bool(optional)


def _parse_schema(text):
    if not isinstance(text, str):
        raise NotImplementedError("opcheck: operator needs a declared schema")
    match = re.fullmatch(r"[^()]+\((.*)\)\s*->\s*(.*)", text)
    if match is None:
        raise NotImplementedError("opcheck: unsupported operator schema " + text)
    arguments, returns = match.groups()
    parameters, metadata = [], {}
    keyword_only = False
    for field in _split(arguments):
        if field == "*":
            keyword_only = True
            continue
        declaration, equals, default = field.partition("=")
        pieces = declaration.strip().split()
        if len(pieces) != 2:
            raise NotImplementedError("opcheck: unsupported argument " + field)
        type_text, name = pieces
        metadata[name] = _type(type_text)
        value = inspect.Parameter.empty
        if equals:
            try:
                value = ast.literal_eval(default.strip())
            except (ValueError, SyntaxError) as exc:
                raise NotImplementedError("opcheck: unsupported schema default " + default) from exc
        kind = inspect.Parameter.KEYWORD_ONLY if keyword_only else inspect.Parameter.POSITIONAL_OR_KEYWORD
        parameters.append(inspect.Parameter(name, kind, default=value))
    if returns.startswith("(") and returns.endswith(")"):
        returns = returns[1:-1]
    return_types = []
    for item in _split(returns):
        pieces = item.split()
        if len(pieces) > 2:
            raise NotImplementedError("opcheck: unsupported return schema " + item)
        return_types.append(_type(pieces[0]))
    return inspect.Signature(parameters), metadata, return_types


def _validate_value(value, spec, torch):
    kind, _, _, optional = spec
    if value is None and optional:
        return
    expected = {"Tensor": torch.Tensor, "int": int, "SymInt": int,
                "float": (int, float), "Scalar": (bool, int, float, complex),
                "bool": bool, "str": str}[kind]
    if not isinstance(value, expected):
        raise TypeError("opcheck: value does not match schema type " + kind)



def _validate_return_value(value, specs, torch):
    """Validate schema arity/types and canonicalize multiple dispatcher returns."""
    if not specs:
        if value is not None:
            raise RuntimeError("void operator schema requires a None return")
        return None
    if len(specs) == 1:
        # A single Tensor return is the Tensor itself, not [Tensor]/(Tensor,).
        _validate_value(value, specs[0], torch)
        return value
    if not isinstance(value, (tuple, list)) or len(value) != len(specs):
        raise RuntimeError("operator return arity differs from its schema")
    for item, spec in zip(value, specs):
        _validate_value(item, spec, torch)
    return tuple(value)
