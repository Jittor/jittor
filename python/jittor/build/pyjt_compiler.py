# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers: Dun Liang <randonlang@gmail.com>.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import re
import os
from jittor_utils.backend_resources import core_root
from jittor_utils import LOG
import json
from collections import OrderedDict
import glob
from typing import Any, Dict, List

hash_to_key_map: Dict[int, str] = {}

def parse_attrs(s):
    '''parse @attrs(..., x=y) syntax'''
    attrs: Dict[str, Any] = {}
    if s is None: return attrs
    for a in s.split(','):
        a = a.strip()
        if len(a)==0: continue
        if '=' in a:
            k, v = a.split('=')
            attrs[k] = v
        else:
            attrs[a] = 1
    return attrs


pytype_map = {
    "const char*": ["PyUnicode_AsUTF8", "PyUnicode_FromString", "PyUnicode_CheckExact"],
    # The As* conversions are range-checked (pyjt_as_*, in pyjt/py_converter.h):
    # PyLong_AsLong hands back a 64-bit value that used to be truncated into a
    # narrower parameter without a word.
    "int": ["pyjt_as_int32", "PyLong_FromLong", "PyLong_CheckExact"],
    "int64": ["PyLong_AsLongLong", "PyLong_FromLongLong", "PyLong_CheckExact"],
    "uint": ["pyjt_as_uint32", "PyLong_FromUnsignedLong", "PyLong_CheckExact"],
    "uint8": ["pyjt_as_uint8", "PyLong_FromUnsignedLong", "PyLong_CheckExact"],
    "uint16": ["pyjt_as_uint16", "PyLong_FromUnsignedLong", "PyLong_CheckExact"],
    "uint64": ["PyLong_AsUnsignedLongLong", "PyLong_FromUnsignedLongLong", "PyLong_CheckExact"],
    "void": ["...", "GET_PY_NONE", "..."],
    "PyObject*": ["","",""],
}
def get_pytype_map(T, i):
    assert T != ""
    if T in pytype_map:
        return pytype_map[T][i]
    return ["from_py_object", "to_py_object", "is_type"][i]+"<"+T+">"

binary_number_slots = {
    "__add__": "nb_add",
    "__sub__": "nb_subtract",
    "__mul__": "nb_multiply",
    "__mod__": "nb_remainder",
    "__divmod__": "nb_divmod",
    "__pow__": "nb_power",
    "__lshift__": "nb_lshift",
    "__rshift__": "nb_rshift",
    "__and__": "nb_and",
    "__xor__": "nb_xor",
    "__or__": "nb_or",
    "__floordiv__": "nb_floor_divide",
    "__truediv__": "nb_true_divide",
    "__matmul__": "nb_matrix_multiply",
}

for k,v in list(binary_number_slots.items()):
    # __add__: nb_add ----> __iadd: nb_inplace_add
    binary_number_slots["__i"+k[2:]] = "nb_inplace"+v[2:]

unary_number_slots = {
    "__neg__": "nb_negative",
    "__abs__": "nb_absolute",
}

def skip_literal_or_comment(s, i):
    """Return the index just past a string/char literal or comment at ``s[i]``.

    Returns ``i`` unchanged when ``s[i]`` starts neither.  The C++ "parser"
    here is a character scan, so a ``)`` inside ``"..."`` or a ``,`` inside
    ``/* ... */`` used to be read as real punctuation and silently produced a
    wrong parameter list.
    """
    c = s[i]
    if c in "\"'":
        j = i+1
        while j < len(s):
            if s[j] == '\\': j += 2; continue
            if s[j] == c: return j+1
            j += 1
        raise ValueError(f"unterminated {c} literal in C++ source: {s[i:i+40]!r}")
    if c == '/' and i+1 < len(s):
        if s[i+1] == '/':
            j = s.find('\n', i)
            return len(s) if j < 0 else j+1
        if s[i+1] == '*':
            j = s.find('*/', i+2)
            if j < 0:
                raise ValueError(f"unterminated block comment: {s[i:i+40]!r}")
            return j+2
    return i

def split_args(s):
    """Split a C++ parameter list on the commas that separate parameters.

    Counts (), [], {} as well as <>, because only counting angle brackets split
    ``int a=g(1,2), int b`` in the middle of ``g(1,2)``.  A ``>`` never pushes
    the depth below zero either: it used to, and from then on ``presum`` could
    never return to 0, so *every* later comma was ignored and the whole tail of
    the signature collapsed into one parameter.  Anything left unbalanced at the
    end raises instead of returning a plausible-looking wrong answer.
    """
    s = s.strip()
    if s=="": return []
    prev = -1
    round_depth = 0
    angle_depth = 0
    args = []
    i = 0
    while i < len(s):
        j = skip_literal_or_comment(s, i)
        if j != i:
            i = j
            continue
        c = s[i]
        if c in "([{":
            round_depth += 1
        elif c in ")]}":
            round_depth -= 1
            if round_depth < 0:
                raise ValueError(f"unbalanced '{c}' in C++ parameter list: {s!r}")
        elif c == '<':
            # `<<` and `<=` are operators, not the start of a template argument
            # list; both characters have to be consumed or the second `<` opens
            # a bracket that never closes.  A bare `a < b` does count here, and
            # the balance check at the end turns that into an error rather than
            # a silent mis-split.
            if s[i+1:i+2] in ("<", "="):
                i += 2
                continue
            angle_depth += 1
        elif c == '>':
            # A `>` only ever closes something that was opened: `->`, `>=` and
            # a top-level comparison leave the depth alone.  This is what used
            # to drive it negative, after which it could never return to 0 and
            # every remaining comma was ignored.
            if s[i-1:i] == '-':
                pass
            elif s[i+1:i+2] == '=':
                i += 2
                continue
            elif s[i+1:i+2] == '>':
                # `vector<vector<int>>` closes two; `8 >> 1` closes none.
                angle_depth -= min(angle_depth, 2)
                i += 2
                continue
            elif angle_depth > 0:
                angle_depth -= 1
        elif c == ',' and round_depth == 0 and angle_depth == 0:
            args.append(s[prev+1:i])
            prev = i
        i += 1
    if round_depth != 0 or angle_depth != 0:
        raise ValueError(
            f"unbalanced brackets in C++ parameter list (round={round_depth}, "
            f"angle={angle_depth}): {s!r}")
    args.append(s[prev+1:])
    return args

def get_def_code(df, scope_name, pyname, self_as_arg0=False):
    is_fast_call = not pyname.startswith("__")
    no_need_convert = pyname == "__getitem__"
    args = df["args"]
    # n==1 && PyXXX__CheckExact(args[0]) && ...
    max_args = len(args)
    min_args = max_args
    for tid, a in enumerate(args):
        if a[2] != "":
            min_args = tid
            break
    arg_names = [ f"args[{i}]" for i in range(len(args))]
    if self_as_arg0:
        max_args -= 1
        min_args -= 1
        arg_names = ["self"] + arg_names[:-1]
    # C++ parameters that a keyword may fill.  Var parameters stay positional.
    kw_args_id = []
    for aid, arg in enumerate(args):
        if "VarHolder*" != arg[0] and is_fast_call:
            if self_as_arg0 and aid == 0: continue
            kw_args_id.append(aid)

    # Keyword arguments are mapped to parameter slots BEFORE any type check or
    # conversion runs.  Doing it the other way round -- probing args[tid] first
    # and filling keywords afterwards -- went wrong three ways: under FASTCALL
    # args[tid] holds a *keyword value* once tid >= n, so overload selection
    # depended on the order the caller wrote its keywords; a signature with no
    # keyword-fillable parameter did not look at kw at all and silently ignored
    # whatever was passed; and the single PyErr_Occurred() check sat before the
    # keyword conversions, so an overflowing keyword value was converted, left
    # its OverflowError set, and the wrong number was used anyway.
    slot_of = lambda tid: tid - (1 if self_as_arg0 else 0)
    use_slots = is_fast_call and len(kw_args_id) > 0
    func_prepare = ""
    if use_slots:
        for tid in range(len(args)):
            if self_as_arg0 and tid == 0: continue
            arg_names[tid] = f"_slots[{slot_of(tid)}]"
        kw_cases = "".join([f'''
                                if ({get_hash_condition(args[aid][1])}) {{
                                    // hash match {args[aid][1]}
                                    if (_slots[{slot_of(aid)}]) {{ _kwok = false; break; }}
                                    _slots[{slot_of(aid)}] = vo;
                                    continue;
                                }}
                        '''
                        for aid in kw_args_id
                        ])
        func_prepare = f"""
                    PyObject* _slots[{max(max_args, 1)}] = {{}};
                    (void)_slots;
                    bool _kwok = n <= {max_args};
                    for (int64 i=0; i<n && i<{max_args}; i++) _slots[i] = args[i];
                    if (_kwok && kw) {{
                        auto kw_n = Py_SIZE(kw);
                        for (int i=0; i<kw_n; i++) {{
                            auto ko = PyTuple_GET_ITEM(kw, i);
                            auto vo = args[i+n];
                            auto ks = PyUnicode_AsUTF8(ko);
                            uint khash = hash(ks);
                            {kw_cases}
                            // not a keyword of this overload
                            _kwok = false; break;
                        }}
                    }}
        """
        func_quick_check_size = "_kwok"
    elif is_fast_call:
        # No keyword-fillable parameter: a keyword can only be a mistake, and
        # must make this overload not match instead of being dropped.
        func_quick_check_size = \
            f"n<={max_args} && n>={min_args} && (kw==nullptr || Py_SIZE(kw)==0)"
    else:
        func_quick_check_size = f"n<={max_args} && n>={min_args}"

    func_quick_check_runable = ""
    fill_with_default = ""
    func_args_convert = ""
    func_call = df["func_name"]+"("
    pytypes = [ get_pytype_map(a[0],0) for a in args ]
    for tid, tpc in enumerate(pytypes):
        check = get_pytype_map(args[tid][0],2)
        default_arg = args[tid][2]
        jtp = args[tid][0]
        holder_dec = ""
        holder_set = ""
        if jtp == "VarHolder*":
            holder_dec = f"unique_ptr<VarHolder> arg{tid}_holder"
            holder_set = f", arg{tid}_holder"
        if jtp == "VarSlices":
            holder_dec = f"vector<unique_ptr<VarHolder>> arg{tid}_holder"
            holder_set = f", arg{tid}_holder"
        is_self = self_as_arg0 and tid == 0
        if use_slots and not is_self:
            present = arg_names[tid]
        else:
            present = f"n>{slot_of(tid)}"
        if len(default_arg):
            func_args_convert += f"""
                        {holder_dec};
                        {jtp} arg{tid};
                        if ({present}) {{
                            CHECK(({check}({arg_names[tid]})));
                            arg{tid} = {tpc}({arg_names[tid]}{holder_set});
                            arg_filled |= 1ull << {tid};
                        }} else {{
                            arg{tid} = {default_arg};
                        }}
            """
        else:
            if use_slots and not is_self:
                func_quick_check_runable += \
                    f" && {arg_names[tid]} && {check}({arg_names[tid]})"
            else:
                func_quick_check_runable += f" && {check}({arg_names[tid]})"
            func_args_convert += f"""
                        {holder_dec};
                        {jtp} arg{tid} = {tpc}({arg_names[tid]}{holder_set});
            """
        if tid: func_call += ","
        if args[tid][3].endswith("&&"):
            func_call += f"move(arg{tid})"
        else:
            func_call += f"arg{tid}"
    if pyname == "__richcmp__":
        for rname in [ "__lt__", "__le__", "__gt__",
            "__ge__", "__eq__", "__ne__"]:
            if rname in df["attrs"]:
                func_quick_check_runable += " && op==Py_"+rname[2:-2].upper()

    if len(args):
        # Every value -- positional and keyword alike -- has been converted by
        # now, so one check here really does cover them all.
        func_args_convert += """
                        CHECK(!PyErr_Occurred());
        """
    func_call += ")"
    if df["is_property"]:
        if pyname.startswith("__get__"):
            func_call = df["func_name"]
        else:
            assert pyname.startswith("__set__"), pyname
            func_call = df["func_name"] + "= arg0"
    has_return = df["return_t"]!="void" and df["return_t"]!=""
    # add XXX::xxx or XXX->xxx if is class def
    if df["is_scope_def"]:
        if df["is_static"]:
            func_call = f"{scope_name}::" + func_call
        else:
            func_call = f"(GET_RAW_PTR({scope_name},self))->" + func_call
    if pyname == "__init__":
        # XXX->xxx(...) ---> new XXX xxx(...)
        assert "->" in func_call, func_call
        ctor_call = "new " + func_call.replace("->", " ")
        if scope_name == "DumpGraphs":
            # Reset an already-initialized DumpGraphs by move-assignment instead
            # of placement-newing over live std::vector allocations.
            value_call = func_call.split("->", 1)[1]
            func_call = (
                f"(GET_INITED_FLAG(DumpGraphs, 0, self) "
                f"? (void)(*GET_RAW_PTR(DumpGraphs, self) = {value_call}) "
                f": (void)({ctor_call}))"
            )
        else:
            func_call = ctor_call
    if no_need_convert:
        func_quick_check_runable = ""
        func_args_convert = ""
        fill_with_default = ""
        func_prepare = ""
    return (
        func_quick_check_size + func_quick_check_runable,
        func_args_convert,
        fill_with_default,
        func_call,
        has_return,
        func_prepare
    )

def get_hash(s):
    global hash_to_key_map
    mask = (1<<32)-1
    v=0
    mul = 1
    for c in s:
        v += mul * ord(c)
        mul *= 55
        v &= mask
        mul &= mask
    if v in hash_to_key_map:
        assert hash_to_key_map[v] == s, \
            f"hash conflict {hash_to_key_map[v]} {s} {hash_to_key_map}"
    hash_to_key_map[v] = s
    return v

def get_hash_condition(s):
    if s == "keepdims":
        return f"khash == {get_hash(s)}u || khash == {get_hash('keepdim')}u"
    return f"khash == {get_hash(s)}u"

reg = re.compile(
    # The doc-comment group must not run past its own `*/`.  With `(.*?)` and
    # re.DOTALL it could: a `/** ... */` that is NOT followed by an @pyjt
    # annotation made the engine keep expanding to the next `*/` that IS one,
    # swallowing every annotation in between.  A single doc comment written
    # above an ordinary declaration was enough to eat the `// @pyjt(Var)` that
    # opens a class, after which every method of that class was emitted as a
    # free function -- "was not declared in this scope", from a comment.
    '(/\\*((?:(?!\\*/)[\\s\\S])*)\\*/\\s*)?(//\\s*@pyjt\\(([^\\n]*)\\)\\s*)'
    # ^^^^^^^^^^^^^^^^^          ^^^^    ^^^^
    # doc string $1              pyjt    args $3
    +
    '(//\\s*@attrs\\(([^\\n]*)\\)\\s*)?'
    #        ^^^^^   ^^^^^^^
    #        attrs    args $5
, re.DOTALL)

def _unknown_name_hint(args):
    """The PyUnknownNameHint for a wrapper whose parameters are `args`."""
    names = [arg.strip().split(" ")[-1] for arg in args]
    if "PyObject**" in " ".join(args):
        fast = next(n for arg, n in zip(args, names) if arg.strip().startswith("PyObject** "))
        return "PyUnknownNameHint{%s, n, kw, nullptr, nullptr}" % fast
    tuple_arg = next((n for n in names if n in ("args", "_args")), "nullptr")
    dict_arg = "kw" if "kw" in names else "nullptr"
    return "PyUnknownNameHint{nullptr, 0, nullptr, %s, %s}" % (tuple_arg, dict_arg)


def generate_error_code_from_func_header(func_head, target_scope_name, name, dfs, basename, h, class_info):
    # func_head is a string like:
    # (PyObject* self, PyObject** args, int64 n, PyObject* kw) -> PyObject*
    lib_name = os.path.basename(h).split("_")[0]
    # TODO: fix/add var help
    if target_scope_name == "Var": target_scope_name = None
    if target_scope_name:
        if target_scope_name == "flags":
            help_name = "flags"
        else:
            help_name = ""+target_scope_name+'.'+name
    else:
        help_name = name
    if lib_name in ["mpi", "nccl", "cudnn", "curand", "cufft", "cublas", "mkl", "cusparse"]:
        help_name = lib_name+'.'+help_name
    help_cmd = f"help(jt.{help_name})"

    LOG.vvv("gen err from func_head", func_head)
    args = func_head[1:].split(")")[0].split(",")
    error_code = (f" << \"{name}() got arguments that match none of its signatures "
                  f"(see {help_cmd}).\"")
    if any("NanoString" in str(arg) for df in dfs for arg in df["args"]):
        error_code += " << " + _unknown_name_hint(args)
    error_code += r' << "\n\nYour arguments:\n"'
    for arg in args:
        arg = arg.strip()
        if arg.startswith("PyObject* "):
            t, n = arg.split(' ')
            if n == "args" or n == "_args":
                error_code += f" << PyTupleArgPrinter{{{n}, \"args\"}} "
            elif n == "kw":
                error_code += f" << PyKwArgPrinter{{{n}}} "
            else:
                error_code += f" << PyArgPrinter{{{n}, \"{n}\"}} "
        elif arg.startswith("PyObject** "):
            t, n = arg.split(' ')
            error_code += f" << PyFastCallArgPrinter{{{n}, n, kw}} "
            break
        else:
            LOG.vvv("Unhandled arg", arg)
    LOG.vvv("gen err from func_head", func_head, " -> ", error_code)
    return error_code

_PYTHON_SPELLING = (
    (r"\bvector\s*<\s*VarHolder\s*\*\s*>", "list[Var]"),
    (r"\bVarHolder\s*\*", "Var"),
    (r"\bvector\s*<\s*NanoVector\s*>", "list[shape]"),
    (r"\bNanoVector\b", "shape"),
    (r"\bNanoString\b", "dtype|str"),
    (r"\b(?:std::)?string\b", "str"),
    (r"\bu?int(?:8|16|32|64)?(?:_t)?\b", "int"),
    (r"\b(?:float32|float64|double|float)\b", "float"),
)


def python_signature(dec):
    """A C++ binding declaration as a Python caller reads it.

    `VarHolder* unary(VarHolder* x, NanoString op)` -> `unary(x: Var, op: dtype|str)`.
    Types without a Python spelling here are left as they are; a declaration
    this does not parse is returned unchanged.
    """
    head, paren, rest = dec.partition("(")
    if not paren or not rest.rstrip().endswith(")"):
        return dec
    name = head.split()[-1] if head.split() else ""
    params = []
    for param in shsplit_params(rest.rstrip()[:-1]):
        param, eq, default = param.partition("=")
        param = re.sub(r"\bconst\b|&", " ", param).split()
        if not param:
            continue
        kind, pname = " ".join(param[:-1]), param[-1]
        for pattern, spelled in _PYTHON_SPELLING:
            kind = re.sub(pattern, spelled, kind)
        text = "%s: %s" % (pname, kind) if kind else pname
        params.append(text + ("=" + default.strip() if eq else ""))
    return "%s(%s)" % (name, ", ".join(params))


def shsplit_params(text):
    """Split a parameter list on the commas that are not inside <>, () or {}."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c in "<({":
            depth += 1
        elif c in ">)}":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    if text[start:].strip():
        parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def compile_src(src, h, basename):
    # `reg.finditer(src, re.S)` passed the flag where `pos` goes, so scanning
    # started at offset 16 and an annotation in the first 16 characters of a
    # header was never seen -- the binding was silently not generated.  Every
    # real header opens with a copyright banner, which is why nothing was ever
    # missing; a header that did not would have lost its bindings with no
    # error.  (`reg` is already compiled with re.DOTALL; the argument was
    # redundant as well as wrong.)
    res = list(reg.finditer(src))
    if len(res)==0: return
    class_ranges = None
    class_name = None
    class_info = None
    submodule_name = None
    submodule_ranges = None
    submodule_info = None
    defs = []
    LOG.vv(("find in", h))
    for x in res:
        LOG.vvv((x, x.groups()))
        g = x.groups()
        doc = g[1]
        pyjt = g[3]
        attrs = g[5]
        esplit = lambda x: [] if x==None else \
            [ a.strip() for a in x.split(",") if len(a.strip()) ]
        attrs = parse_attrs(attrs)
        pynames = esplit(pyjt)
        end = x.end()
        def find_bc(i):
            # Locate the opening bracket of the declaration that follows the
            # annotation, and its match.  Both scans skip string/char literals
            # and comments: `void f(const char* s = ")")` used to end the
            # parameter list at the `)` inside the literal, and a `,` or brace
            # inside a comment counted as punctuation.
            while True:
                j = skip_literal_or_comment(src, i)
                if j != i:
                    i = j
                    continue
                if src[i] in "({;":
                    break
                i += 1
            j = i+1
            if src[i]==';':
                return i, j
            closing = {'(': ')', '{': '}', '[': ']'}
            stack = [src[i]]
            while True:
                if j >= len(src):
                    raise ValueError(
                        "unterminated declaration after @pyjt: "
                        + src[i:i+80])
                k = skip_literal_or_comment(src, j)
                if k != j:
                    j = k
                    continue
                if src[j] in "({[":
                    stack.append(src[j])
                elif src[j] in ")}]":
                    opener = stack.pop()
                    assert closing[opener] == src[j], \
                        "braces not match " + opener + src[j]
                    if not stack:
                        return i, j
                j += 1
        # // @pyjt(DType)
        # struct DType {
        #              ^ --> a
        #     .....
        # } <--- b
        # or
        # // @pyjt(hash)
        # inline uint hash(const char* input)
        #                 ^ --> a           ^ --> b
        a, b = find_bc(end)
        is_property = 0
        if src[a] == ';':
            # This case
            # class XXX {
            #     // @pyjt(property)
            #     T property;
            # }
            is_property = 1
        if src[a] == '{':
            assert len(pynames)==1
            if "submodule" in attrs:
                assert submodule_ranges==None
                submodule_ranges = (a, b)
                submodule_name = src[end:a-1].strip().split()[-1]
                submodule_info = {
                    "pynames": pynames,
                    "attrs": attrs
                }
                continue
            assert class_ranges==None
            class_ranges = (a, b)
            class_name = src[end:a-1].strip().split()[-1]
            class_info = {
                "pynames": pynames,
                "attrs": attrs
            }
            continue
        is_scope_def = False
        is_static = False
        scope_name = ""
        if class_ranges is not None:
            assert class_info is not None
            if class_ranges[0] < a and a < class_ranges[1]:
                is_scope_def = True
                scope_name = class_name or ""
        if submodule_ranges is not None:
            assert submodule_info is not None
            if submodule_ranges[0] < a and a < submodule_ranges[1]:
                is_scope_def = True
                scope_name = submodule_name or ""
                is_static = True
        dec = src[end:b+1].strip()
        arr = src[end:a].strip().split()
        func_name = arr[-1]
        # `VarHolder *foo(...)` splits into ["VarHolder", "*foo"], which used to
        # make the function name literally "*foo" and emit `*foo(...)` as the
        # call.  The pointer belongs to the return type.
        return_prefix = ""
        while func_name[:1] in ("*", "&"):
            return_prefix += func_name[0]
            func_name = func_name[1:]
        assert func_name and re.fullmatch(r"[A-Za-z_~][A-Za-z_0-9]*", func_name), \
            f"cannot read a function name out of {src[end:a].strip()!r} in {h}"

        is_constructor = False
        if is_scope_def and func_name==class_name:
            is_constructor = True

        args = []
        for arg in split_args(src[a+1:b]):
            if arg=="": continue
            default = ""
            if "=" in arg:
                # split once: a default value may itself contain `==`, `>=` or
                # `<=`, which used to raise "too many values to unpack" during
                # the build.
                arg, default = arg.split('=', 1)
                assert "=" not in arg, \
                    f"cannot read a parameter out of {arg + '=' + default!r} in {h}"
            arg = arg.strip()
            name = arg.split(' ')[-1]
            tp = arg[:-len(name)]
            tp = tp.strip()
            prev_tp = tp
            # const string& ----> string
            if tp.startswith("const") and tp.endswith("&"):
                tp = tp[5:-1].strip()
            # T&& -> T
            if tp.endswith("&&"):
                tp = tp[:-2].strip()
            # ArrayArgs& -> ArrayArgs
            if tp.endswith("&"):
                tp = tp[:-1].strip()
            args.append((tp, name.strip(), default.strip(), prev_tp))
        return_t = ""
        for a in arr[:-1]:
            if a in ["", "inline", "constexpr"]: continue
            if a == "static":
                is_static = True
                continue
            if return_t != "": return_t += " "
            return_t += a
        return_t += return_prefix

        if is_scope_def and class_info and "submodule" in class_info["attrs"]:
            is_static = True

        for pid, pyname in enumerate(pynames):
            for rname in [ "__lt__", "__le__", "__gt__",
                "__ge__", "__eq__", "__ne__"]:
                if pyname.endswith(rname):
                    attrs[rname] = 1
                    pynames[pid] = pyname.replace(rname, "__richcmp__")

        def_info = {
            "is_scope_def": is_scope_def,
            "is_constructor": is_constructor,
            "is_static": is_static,
            "is_property": is_property,
            "func_name": func_name,
            "args": args, # [(type,name,defaut), ...]
            "return_t": return_t, # return type
            "dec": dec, # full string of xxx(A a, B b)
            "pynames": pynames, # names in @pyjt(...)
            "attrs": attrs, # attrs in @attrs(...)
            "doc": doc,
            "scope_name": scope_name,
        }
        if is_property:
            # This case
            # class XXX {
            #     // @pyjt(property)
            #     T property;
            # }
            assert is_scope_def and not is_static
            def_info["is_property"] = 1
            def_info["pynames"] = ["__get__"+n for n in pynames]
            assert return_t != "void"
            defs.append(dict(def_info))
            def_info["pynames"] = ["__set__"+n for n in pynames]
            assert len(args) == 0
            def_info["args"] = [(def_info["return_t"], func_name, "", "")]
            def_info["return_t"] = "void"
            defs.append(dict(def_info))
            continue
        else:
            defs.append(def_info)
        LOG.vvv(lambda: json.dumps(def_info, indent=4))
    # deal with defs
    if not defs and submodule_info is None:
        return
    # include_name = h[4:] # remove "src/" prefix
    include_name = h
    code = []
    class_defs_code = []
    class_getsets_code = []
    class_gets = OrderedDict()
    class_sets = OrderedDict()
    class_slots_code = []
    submodule_defs_code = []
    def_targets: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()
    # A binding header may describe either a class or a submodule; the
    # generated code below only reaches these paths after the corresponding
    # declaration marker has been parsed.
    if class_info is None:
        class_info = {"pynames": [class_name or ""], "attrs": {}}
    if submodule_info is None:
        submodule_info = {"pynames": [submodule_name or ""], "attrs": {}}
    has_attr_dict = class_name in ["VarHolder"]
    for df in defs:
        for name in df["pynames"]:
            if df["is_scope_def"] and '.' not in name:
                if df["scope_name"] == class_name:
                    name = class_info["pynames"][0] + '.' + name
                else:
                    name = submodule_info["pynames"][0] + '.' + name
            if name not in def_targets:
                def_targets[name] = []
            def_targets[name].append(df)
    # Types that declare __dealloc__ carry one extra word after the payload
    # (and after the instance dict, if any) recording whether tp_init actually
    # constructed the C++ object.  See GET_INITED_FLAG in pyjt/py_converter.h.
    has_dealloc = any(
        n.split(".")[-1] == "__dealloc__" for n in def_targets)
    inited_flag = f"GET_INITED_FLAG({class_name}, {1 if has_attr_dict else 0}, self)"
    for name in def_targets:
        dfs = def_targets[name]
        target_scope_name = None
        LOG.vv(name)
        if "." in name:
            target_scope_name, name = name.split(".")
        # array for each df:
        arr_func_quick_check_runable = []
        arr_func_args_convert = []
        arr_fill_with_default = []
        arr_func_call = []
        arr_has_return: List[Any] = []
        arr_func_prepare = []
        self_as_arg0 = False
        for df in dfs:
            self_as_arg0 = bool(class_info) and \
                target_scope_name == class_info["pynames"][0] and \
                df["scope_name"] == submodule_name \
                and not name.startswith("__")
            res = get_def_code(df, df["scope_name"], name, bool(self_as_arg0))
            arr_func_quick_check_runable.append(res[0])
            arr_func_args_convert.append(res[1])
            arr_fill_with_default.append(res[2])
            arr_func_call.append(res[3])
            arr_has_return.append(res[4])
            arr_func_prepare.append(res[5])

        slot_name = None
        func_cast = ""
        func_fill = ""
        before_return = ""
        # appended to tp_init's success return so tp_dealloc knows a C++
        # constructor really ran on this instance
        init_success_mark = ""
        if name == "__init__":
            slot_name = "tp_init"
            func_head = "(PyObject* self, PyObject* _args, PyObject* kw) -> int"
            func_fill = """
                int64 n = Py_SIZE(_args);
                auto args = (PyObject**)&PyTuple_GET_ITEM(_args, 0);
                (void)n, (void)args;
                // TODO: support kw
                CHECK(kw==0);
            """
            if has_attr_dict:
                # Left NULL and created on demand; see the note in
                # py_converter.h's to_py_object. PyType_GenericNew has already
                # zeroed the slot, so there is nothing to do here.
                pass
            if has_dealloc:
                init_success_mark = f"{inited_flag} = 1, "
                if class_name == "VarHolder":
                    init_success_mark += "bind_python_tensor_owner(self), "

        elif name == "__repr__":
            slot_name = "tp_repr"
            func_head = "(PyObject* self) -> PyObject*"
            func_fill = "int64 n = 0; (void)n;"

        elif name.startswith("__get__"):
            slot_name = "tp_gets"
            name = name[len("__get__"):]
            func_head = "(PyObject* self, void*) -> PyObject*"
            inited_guard = (
                f'if (!{inited_flag}) {{ '
                f'PyErr_SetString(PyExc_RuntimeError, "DumpGraphs instance is not initialized"); '
                f'return nullptr; }}\n'
                if class_name == "DumpGraphs" and has_dealloc else ""
            )
            func_fill = f"{inited_guard}int64 n = 0; (void)n;"

        elif name.startswith("__set__"):
            slot_name = "tp_sets"
            name = name[len("__set__"):]
            func_head = "(PyObject* self, PyObject* arg, void*) -> int"
            inited_guard = (
                f'if (!{inited_flag}) {{ '
                f'PyErr_SetString(PyExc_RuntimeError, "DumpGraphs instance is not initialized"); '
                f'return -1; }}\n'
                if class_name == "DumpGraphs" and has_dealloc else ""
            )
            func_fill = f"""
                {inited_guard}
                int64 n=1;
                PyObject** args = &arg;
                (void)n, (void)args;
            """

        elif name == "__call__":
            slot_name = "tp_call"
            func_head = "(PyObject* self, PyObject* _args, PyObject* kw) -> PyObject*"
            func_fill = """
                int64 n = Py_SIZE(_args);
                auto args = (PyObject**)&PyTuple_GET_ITEM(_args, 0);
                (void)n, (void)args;
                // TODO: support kw
                CHECK(kw==0);
            """

        elif name == "__dealloc__":
            slot_name = "tp_dealloc"
            func_head = "(PyObject* self) -> void"
            before_return = "Py_TYPE(self)->tp_free((PyObject *) self);"
            if class_name == "VarHolder":
                # A Python subtype's deallocator delegates the type-reference
                # release to a heap-type base. Save it before freeing self.
                before_return = ("{ PyTypeObject* instance_type = Py_TYPE(self); "
                                 "instance_type->tp_free((PyObject*) self); "
                                 "Py_DECREF(instance_type); }")
            if has_attr_dict:
                before_return = f"Py_XDECREF(((PyObject**)(((char*)self) + sizeof(PyObject) + sizeof({class_name})))[0]);" + before_return
            # tp_init returns -1 for an unmatched overload and CPython then
            # calls tp_dealloc on the still-zeroed instance; running ~T() there
            # dereferences members that were never initialised.  The storage is
            # zeroed by PyType_GenericNew, so the dict pointer is null and
            # Py_XDECREF on it is a no-op.
            # A GC-tracked instance has to leave the collector's list before
            # its storage goes away; untracking an object that was never
            # tracked is a no-op, so this is safe on the failed-tp_init path.
            untrack = "PyObject_GC_UnTrack(self);\n" if has_attr_dict else ""
            if class_name == "VarHolder":
                # Invalidate borrowed Python back-pointers and detach surviving
                # views BEFORE running weakref callbacks/finalizers, so
                # re-entrant lookups (e.g. `_view_base_object()` or
                # `_storage_view_base_object()`) can never resurrect a dying
                # VarHolder during tp_dealloc.
                func_fill = (
                    f"int64 n = 0; (void)n;\n{untrack}"
                    f"if (!{inited_flag}) {{ PyObject_ClearWeakRefs(self); {before_return} return; }}\n"
                    f"GET_RAW_PTR(VarHolder, self)->detach_for_dealloc();\n"
                    f"PyObject_ClearWeakRefs(self);\n"
                )
            else:
                func_fill = (f"int64 n = 0; (void)n;\n{untrack}"
                    f"if (!{inited_flag}) {{ {before_return} return; }}")

        elif name in binary_number_slots:
            slot_name = "tp_as_number->"+binary_number_slots[name]
            func_head = "(PyObject* self, PyObject* b) -> PyObject*"
            if name.endswith("pow__"):
                func_head = "(PyObject* self, PyObject* b, PyObject*) -> PyObject*"
            func_fill = """
                int64 n = 2;
                PyObject* args[] = {self, b};
                (void)n, (void)args;
            """

        elif name in unary_number_slots:
            slot_name = "tp_as_number->"+unary_number_slots[name]
            func_head = "(PyObject* self) -> PyObject*"
            func_fill = """
                int64 n = 1;
                PyObject* args[] = {self};
                (void)n, (void)args;
            """

        elif name == "__str__":
            slot_name = "tp_str"
            func_head = "(PyObject* self) -> PyObject*"
            func_fill = """
                int64 n = 0;
                PyObject* args[] = {self};
                (void)n, (void)args;
            """

        elif name == "__hash__":
            slot_name = "tp_hash"
            func_head = "(PyObject* self) -> Py_hash_t"
            func_fill = """
                int64 n = 1;
                PyObject* args[] = {self};
                (void)n, (void)args;
            """

        elif name == "__richcmp__":
            slot_name = "tp_richcompare"
            func_head = "(PyObject* self, PyObject* b, int op) -> PyObject*"
            func_fill = """
                int64 n = 2;
                PyObject* args[] = {self, b};
                (void)n, (void)args;
            """

        elif name == "__len__":
            slot_name = "tp_as_sequence->sq_length"
            func_head = "(PyObject* self) -> Py_ssize_t"
            func_fill = """
                int64 n = 0;
                (void)n;
            """

        elif name == "__map_len__":
            slot_name = "tp_as_mapping->mp_length"
            func_head = "(PyObject* self) -> Py_ssize_t"
            func_fill = """
                int64 n = 0;
                (void)n;
            """

        elif name == "__getitem__":
            slot_name = "tp_as_sequence->sq_item"
            func_head = "(PyObject* self, Py_ssize_t arg0) -> PyObject*"
            func_fill = f"""
                int64 n = 1;
                (void)n;
                if (arg0 >= GET_RAW_PTR({dfs[0]["scope_name"]},self)->size()) {{
                    PyErr_SetString(PyExc_IndexError, "");
                    return (PyObject*)nullptr;
                }}
            """

        elif name == "__map_getitem__":
            slot_name = "tp_as_mapping->mp_subscript"
            func_head = "(PyObject* self, PyObject* arg0) -> PyObject*"
            func_fill = f"""
                int64 n = 1;
                PyObject* args[] = {{arg0}};
                (void)n;
            """

        elif name.startswith("__"):
            LOG.f(f"Not support slot {name}")
            continue

        else:
            func_head = "(PyObject* self, PyObject** args, int64 n, PyObject* kw) -> PyObject*"
            func_cast = "(PyCFunction)(PyObject* (*)(PyObject*,PyObject**,int64,PyObject*))"
            # if not return, return py_none
            arr_has_return = [ True for _ in arr_has_return ]

        arr_func_return = []
        doc_all = ""
        decs = "Signatures:\n"
        for did, has_return in enumerate(arr_has_return):
            df = dfs[did]
            func_call = arr_func_call[did]
            if df["doc"] and not (did > 0 and df["doc"] == dfs[did - 1]["doc"]):
                doc_all += "Document:\n"
                doc_all += df["doc"]+'\n'
            doc_all += "Declaration:\n"
            doc_all += df["dec"]+'\n\n'
            decs += "  " + python_signature(df["dec"]) + '\n'
            if has_return:
                assert "-> int" not in func_head
                if "-> PyObject*" in func_head:
                    if "return_self" in df["attrs"]:
                        arr_func_return.append(
                            f"return (({func_call}), Py_INCREF(self), self)")
                    else:
                        arr_func_return.append(
                            f"return {get_pytype_map(df['return_t'],1)}(({func_call}))")
                    func_return_failed = "return nullptr"
                else:
                    arr_func_return.append(
                        f"return ({func_call});")
                    func_return_failed = "return -1"
            else:
                if "-> int" in func_head:
                    arr_func_return.append(
                        f"return ({func_call},{init_success_mark}0)")
                    func_return_failed = "return -1"
                else:
                    assert "-> void" in func_head, func_head
                    arr_func_return.append(f"{func_call};{before_return}return")
                    # `before_return` releases the instance (and its dict, if
                    # it has one).  It has to run on the *failure* path too:
                    # tp_dealloc is the only chance the storage ever gets, and
                    # a destructor that throws used to fall through to a bare
                    # `return`, leaking the object for the life of the process.
                    func_return_failed = f"{before_return}return"
        # generate error msg when not a valid call
        error_log_code = generate_error_code_from_func_header(func_head, target_scope_name, name, dfs, basename ,h, class_info)
        # Task 3.21: with -DJT_GRAPH_BUILD_PROFILE every entry point is the
        # boundary between "time in the core" and "time in Python", which is
        # what makes the two shares add up; without it the scope expands to
        # nothing.  The probe's own accessors are the exception: they are pyjt
        # entries too, so a scope there would mean that reading the table
        # changes it -- `graph_build_profile_counts()` would report the call
        # that asked for the counts, and a reset would not read back as clean.
        gbp_entry_scope = ("" if name.startswith("graph_build_profile")
                           else "JT_GBP_SCOPE(gbp_pyjt_entry);")
        # Every binding holds the graph lock while a batch runs on the worker
        # thread (runtime/async_exec.h); a deallocator too, since releasing a
        # Var releases liveness. Non-blocking pollers marked `no_graph_entry`
        # acquire GraphEntryScope::NonBlocking themselves.
        skip_graph_entry = all("no_graph_entry" in df["attrs"] for df in dfs)
        if not skip_graph_entry:
            gbp_entry_scope = ("GraphEntryScope _jt_graph_entry{%s};\n            "
                               % ("false" if name == "__dealloc__" else "true")) + gbp_entry_scope
        # A frontend subtype keeps the native VarHolder payload and graph.
        # Carry its Python allocation type across the complete conversion and
        # call, including tuple/vector results. Never enter a scope in dealloc.
        #
        # Only a call that can create a Var needs the scope: what it sets --
        # the result's Python type, the autograd policy, the placement and
        # float32 precision -- is read when an op or a VarHolder is made, and
        # an op keeps its precision for execution. A method of VarHolder that
        # takes and returns no Var (`shape`, `dtype`, `placement_backend`,
        # `numel()`) made none, yet entered the scope on every call: 0.55 us
        # of a torch.Tensor attribute read against 0.05 us on a native Var,
        # several reads per operator of every frontend call.
        frontend_scope = ""
        frontend_arg_types = [arg[0] for df in dfs for arg in df["args"]]
        makes_vars = (
            slot_name in ("tp_init", "tp_call", "tp_sets")
            or any("VarHolder" in df["return_t"] or "PyObject" in df["return_t"]
                   or "return_self" in df["attrs"] for df in dfs)
            or any("VarHolder" in kind or "PyObject" in kind or "GradCallback" in kind
                   for kind in frontend_arg_types))
        if slot_name != "tp_dealloc" and makes_vars and (
                class_name == "VarHolder" or
                any("VarHolder" in df["return_t"] for df in dfs) or
                any("VarHolder" in kind for kind in frontend_arg_types)):
            has_args = "PyObject** args" in func_head or "args" in func_fill
            count = ("n + (kw ? PyTuple_GET_SIZE(kw) : 0)"
                     if "PyObject** args" in func_head else "n")
            sequences = str(any("VarHolder" in kind and "vector" in kind
                                for kind in frontend_arg_types)).lower()
            frontend_scope = (
                f"PyTensorFrontendScope tensor_frontend(self, args, {count}, {sequences});"
                if has_args else
                "PyTensorFrontendScope tensor_frontend(self);")
        # A binary number slot that matches no overload has to hand the
        # operation back with NotImplemented: that is what makes Python try
        # the other operand's reflected method (`Var * obj` reaching
        # `obj.__rmul__`), and raise the usual TypeError when there is none.
        if name in binary_number_slots:
            no_overload_code = "Py_INCREF(Py_NotImplemented); return Py_NotImplemented;"
        elif name == "__richcmp__":
            no_overload_code = (
                "if (op == Py_EQ || op == Py_NE) { "
                "Py_INCREF(Py_NotImplemented); return Py_NotImplemented; } "
                'no_overload=true; LOGf << "Not a valid call.";'
            )
        else:
            no_overload_code = 'no_overload=true; LOGf << "Not a valid call.";'
        func = f"""
        {func_cast}[]{func_head} {{
            {gbp_entry_scope}
            bool matched_overload=false;
            bool no_overload=false;
            try {{
                {func_fill};
                {frontend_scope}
                uint64 arg_filled=0;
                (void)arg_filled;
                {"".join([f'''
                {{
                {arr_func_prepare[did]}
                if ({arr_func_quick_check_runable[did]}) {{
                    {arr_func_args_convert[did]};
                    {arr_fill_with_default[did]};
                    // Only now is the overload really matched.  Setting this
                    // before the conversions made a failed *argument*
                    // conversion report as an operator error: the catch below
                    // trusts matched_overload to decide between "your
                    // arguments are wrong, here are the signatures" and "the
                    // operator itself failed".
                    matched_overload=true;
                    {arr_func_return[did]};
                }}
                }}
                '''
                for did in range(len(arr_func_return))
                ])}
                {no_overload_code}
            }} catch (const std::exception& e) {{
                if (!PyErr_Occurred()) {{
                    std::stringstream ss;
                    if (check_async_executor_error(e, ss)) {{
                        PyErr_SetString(python_error_class(e), ss.str().c_str());
                    }} else if (matched_overload) {{
                        // An overload matched the argument types and its body threw
                        // at runtime -> this is a real op error, NOT bad arguments.
                        // Surface jittor's actual message (carries [OP TYPE]/[Input]/
                        // [Reason]) instead of the misleading "Wrong inputs arguments".
                        PyErr_SetString(python_error_class(e), e.what());
                    }} else {{
                        ss {error_log_code};
                        // No overload took the types: the signatures are the
                        // reason. Otherwise a conversion threw, and says why.
                        PyErr_Format(python_type_error_class(),
                            "%s\\n%s%s%s",
                            ss.str().c_str(),
                            R""({decs})"",
                            no_overload ? "" : "\\nReason: ",
                            no_overload ? "" : e.what()
                        );
                    }}
                }}
            }} catch (...) {{
                // Every binding is an extern "C" function called from CPython,
                // which has no C++ frames to unwind through: an exception that
                // is not caught here reaches the language boundary and calls
                // std::terminate, killing the interpreter with no traceback.
                // `catch (const std::exception&)` above does not cover a throw
                // of a pointer, an integer, or any type outside the std
                // hierarchy -- pyjt_console.h's own `throw new
                // std::runtime_error(...)` throws a *pointer* and misses it --
                // nor an exception from third-party C++ in a custom op.
                if (!PyErr_Occurred()) {{
                    PyErr_Format(PyExc_RuntimeError,
                        "%s\\n%s",
                        "Unknown c++ exception (not derived from std::exception)"
                        " raised while calling:",
                        R""({decs})""
                    );
                }}
            }}
            {func_return_failed};
        }}
        """

        if slot_name:
            if slot_name=="tp_gets":
                class_gets[name] = {
                    "func": func,
                    "doc": doc_all
                }
                continue
            if slot_name=="tp_sets":
                class_sets[name] = {
                    "func": func,
                    "doc": ""
                }
                continue
            if slot_name == "tp_dealloc":
                # A deallocator may not change the interpreter's exception
                # state.  CPython calls it from arbitrary points -- including
                # while another exception is propagating -- and there is no
                # caller to report to, so an error set here surfaces at
                # whatever unrelated bytecode runs next.  Park what was in
                # flight, run the body, put it back.
                func = f"""
            [](PyObject* self) -> void {{
                PyObject *_dealloc_type, *_dealloc_value, *_dealloc_tb;
                PyErr_Fetch(&_dealloc_type, &_dealloc_value, &_dealloc_tb);
                ({func})(self);
                // A destructor that failed is still a defect, so it is
                // reported rather than swallowed -- sys.unraisablehook is
                // where CPython puts what cannot be raised.  `self` has been
                // freed by now, so nothing may look at it: pass nullptr.
                if (PyErr_Occurred()) PyErr_WriteUnraisable(nullptr);
                PyErr_Restore(_dealloc_type, _dealloc_value, _dealloc_tb);
            }}
            """
            class_slots_code.append(f"""
            tp.{slot_name} = {func};
            """)
            continue
        need_static = ""
        if df["is_scope_def"] and df["is_static"] and \
            df["scope_name"] == class_name and \
            "submodule" not in class_info["attrs"]:
            need_static = " | METH_STATIC"
        func = (f"""
        {{ R""({name})"",
        {func},
        METH_FASTCALL | METH_KEYWORDS{need_static},
        R""({doc_all})""
        }}""")
        if df["is_scope_def"]:
            if df["scope_name"] == class_name or \
                (class_info and \
                    target_scope_name == class_info["pynames"][0]):
                class_defs_code.append(func)
            else:
                submodule_defs_code.append(func)
        else:
            code.append(func)
    prop_names = list(set(class_gets.keys()).union(class_sets.keys()))
    prop_names = sorted(prop_names)
    for prop_name in prop_names:
        get_func = "NULL"
        set_func = "NULL"
        doc = ""
        if prop_name in class_gets:
            get_func = class_gets[prop_name]["func"]
            if class_gets[prop_name]["doc"]:
                doc += class_gets[prop_name]["doc"]
        if prop_name in class_sets:
            set_func = class_sets[prop_name]["func"]
            if class_sets[prop_name]["doc"]:
                doc += class_sets[prop_name]["doc"]
        class_getsets_code.append(f"""
            {{"{prop_name}", {get_func}, {set_func}, R""({doc})""}}
        """)
    code.append("{0,0,0,0}")
    class_defs_code.append("{0,0,0,0}")
    if has_attr_dict:
        # A type that carries an instance dict still needs the `__dict__`
        # descriptor spelled out: PyType_Ready does not synthesise one, only
        # Python-level class creation does. Without it `tp_dictoffset` is set,
        # attribute assignment works, and yet `vars(obj)` and `obj.__dict__`
        # both fail -- which breaks any library that copies attributes between
        # tensors (vLLM's meta-tensor path does exactly that).
        class_getsets_code.append(
            '{"__dict__", PyObject_GenericGetDict, PyObject_GenericSetDict, '
            'R""(instance attribute dictionary)""}')
    class_getsets_code.append("{0,0,0,0}")
    submodule_defs_code.append("{0,0,0,0}")
    core_name = "jittor_core"
    if class_info and "attrs" in class_info and "core_name" in class_info["attrs"]:
        core_name = class_info["attrs"]["core_name"]
    if submodule_info and "attrs" in submodule_info and "core_name" in submodule_info["attrs"]:
        core_name = submodule_info["attrs"]["core_name"]
    has_map = class_name in ["VarHolder", "NanoVector"]
    has_seq = class_name in ["VarHolder", "NanoVector"]
    # add extra include to avoid compile error
    # A type carrying an instance dict can close a reference cycle through it
    # -- `v.foo = v`, or the grad/_base back-pointers a torch shim hangs off a
    # tensor.  Without Py_TPFLAGS_HAVE_GC plus traverse/clear those cycles are
    # never collected, and every leaked wrapper pins its whole computation
    # graph and the device memory behind it.
    gc_type_code = ""
    if has_attr_dict:
        dict_slot = (f"((PyObject**)(((char*)self) + sizeof(PyObject) + "
                     f"sizeof({class_name})))[0]")
        gc_type_code = f"""
        tp.tp_flags |= Py_TPFLAGS_HAVE_GC;
        tp.tp_traverse = [](PyObject* self, visitproc visit, void* arg) -> int {{
            Py_VISIT({dict_slot});
            {"if (GET_INITED_FLAG(VarHolder, 1, self)) { Py_VISIT(GET_RAW_PTR(VarHolder, self)->collectable_grad_hook()); }" if class_name == "VarHolder" else ""}
            {"if (GET_INITED_FLAG(VarHolder, 1, self)) { Py_VISIT(GET_RAW_PTR(VarHolder, self)->collectable_view_base()); }" if class_name == "VarHolder" else ""}
            {"if (Py_TYPE(self) != &PyjtVarHolder.ht_type) { Py_VISIT(Py_TYPE(self)); }" if class_name == "VarHolder" else ""}
            return 0;
        }};
        tp.tp_clear = [](PyObject* self) -> int {{
            {"if (GET_INITED_FLAG(VarHolder, 1, self)) GET_RAW_PTR(VarHolder, self)->clear_collectable_grad_hook();" if class_name == "VarHolder" else ""}
            {"if (GET_INITED_FLAG(VarHolder, 1, self)) GET_RAW_PTR(VarHolder, self)->clear_collectable_view_base();" if class_name == "VarHolder" else ""}
            Py_CLEAR({dict_slot});
            return 0;
        }};
        tp.tp_free = PyObject_GC_Del;
        """
    src_code = ""
    # Argument conversion owns temporary VarHolder objects, including those
    # inside VarSlices. Their unique_ptr destructors require the complete
    # type in this generated translation unit, even when the bound header
    # only declares a borrowed VarHolder* parameter.
    owns_var_holder_argument = any(
        arg[0] in ("VarHolder*", "VarSlices")
        for df in defs for arg in df["args"])
    if include_name.endswith("var_slices.h") or owns_var_holder_argument:
        src_code += '#include "core/var_holder.h"\n'
    src_code += f"""
    #include "utils/seh.h"
    #include "bindings/pyjt/py_converter.h"
    #include "bindings/pyjt/py_arg_printer.h"
    #include "core/common.h"
    #include "utils/graph_build_profile.h"
    #include "runtime/async_exec.h"
    #include "{include_name}"

    namespace jittor {{

    {
    "" if class_name is None else
    f"PyHeapTypeObject Pyjt{class_name};" if "heaptype" in class_info["attrs"] else
    f"PyTypeObject Pyjt{class_name};"
    }

    void pyjt_def_{basename}(PyObject* m) {{
        static PyMethodDef defs[] = {{
            {",".join(code)}
        }};
        ASSERT(PyModule_AddFunctions(m, defs)==0);
        {
        f'''
        static PyMethodDef class_defs[] = {{
            {",".join(class_defs_code)}
        }};
        static PyGetSetDef class_getsets[] = {{
            {",".join(class_getsets_code)}
        }};

        static PyNumberMethods number_methods = {{0}};
        {f"auto& htp =Pyjt{class_name}; auto& tp = htp.ht_type;"
        if "heaptype" in class_info["attrs"] else
        f"auto& tp = Pyjt{class_name};"}
        tp.tp_as_number = &number_methods;

        {"static PyMappingMethods class_map_defs = {0};" if has_map else ""}
        {"tp.tp_as_mapping = &class_map_defs;" if has_map else ""}

        {"static PySequenceMethods class_seq_defs = {0};" if has_seq else ""}
        {"tp.tp_as_sequence = &class_seq_defs;" if has_seq else ""}

        tp.tp_name = "{core_name}.{class_info["pynames"][0]}";
        tp.tp_basicsize = GET_OBJ_SIZE({class_name});
        {"tp.tp_dictoffset = tp.tp_basicsize; tp.tp_basicsize += sizeof(PyObject*); " if has_attr_dict else ""}
        {"tp.tp_basicsize += sizeof(uint64); // GET_INITED_FLAG slot" if has_dealloc else ""}
        tp.tp_new = PyType_GenericNew;
        tp.tp_flags = Py_TPFLAGS_DEFAULT;
        {"tp.tp_weaklistoffset = tp.tp_basicsize; tp.tp_basicsize += sizeof(PyObject*);" if class_name == "VarHolder" else ""}
        {"tp.tp_flags |= Py_TPFLAGS_BASETYPE;" if class_name == "VarHolder" else ""}
        {gc_type_code}
        {"tp.tp_flags |= Py_TPFLAGS_HEAPTYPE; htp.ht_name = htp.ht_qualname = to_py_object<string>(tp.tp_name);"
        if "heaptype" in class_info["attrs"] else ""}
        tp.tp_methods = &class_defs[0];
        tp.tp_getset = &class_getsets[0];
        {"".join(class_slots_code)};
        ASSERT(0==PyType_Ready(&tp)) << (PyErr_Print(), 0);
        Py_INCREF(&tp);
        ASSERT(0==PyModule_AddObject(m, "{class_info["pynames"][0]}", (PyObject*)&tp));
        ''' if class_name is not None else ""
        }
        {f'''

        // sub module def
        static PyMethodDef submodule_defs[] = {{
            {",".join(submodule_defs_code)}
        }};
        auto sub = PyImport_AddModule("{core_name}.{submodule_info["pynames"][0]}");
        ASSERT(PyModule_AddFunctions(sub, submodule_defs)==0);
        ASSERT(sub);
        ASSERT(0==PyModule_AddObject(m, "{submodule_info["pynames"][0]}", sub));
        ''' if submodule_name is not None else ""
        }

    }}

    }}
    """
    return src_code

def compile_single(head_file_name, src_file_name, src=None):
    basename = os.path.basename(head_file_name).split(".")[0]
    if src==None:
        with open(head_file_name, 'r', encoding='utf8') as f:
            src = f.read()
    code = compile_src(src, head_file_name, basename)
    if not code: return False
    LOG.vvv("write to", src_file_name)
    LOG.vvvv(code)
    with open(src_file_name, 'w', encoding='utf8') as f:
        f.write(code)
    return True

def ordered_binding_headers(cache_path, jittor_path):
    """Keep generated binding registration stable across directory layouts.

    ``glob`` follows filesystem directory order.  On a fresh NFS cache this
    can swap generated headers and change pyjt_all.cc (and its JIT key) even
    when the header contents are identical.  Core headers retain precedence
    over generated headers while each group gets a stable order.
    """
    headers1 = sorted(glob.glob(core_root(jittor_path)+"/**/*.h", recursive=True))
    headers2 = sorted(glob.glob(cache_path+"/gen/**/*.h", recursive=True))
    return headers1 + headers2


def compile(cache_path, jittor_path):
    headers = ordered_binding_headers(cache_path, jittor_path)
    basenames = []
    pyjt_names = []
    for h in headers:
        with open(h, 'r', encoding='utf8') as f:
            src = f.read()

        bh = os.path.basename(h)
        # jit_op_maker.h merge compile with var_holder.h
        if bh == "var_holder.h": continue
        if bh == "jit_op_maker.h":
            with open(os.path.join(core_root(jittor_path), "core", "var_holder.h"), "r", encoding='utf8') as f:
                src = f.read() + src
        basename = bh.split(".")[0]
        fname = "pyjt_"+basename+".cc"
        fname = os.path.join(cache_path, "gen", fname)
        check = compile_single(h, fname, src)

        if not check: continue

        basenames.append(basename)
        pyjt_names.append(fname)

    code = f"""
    #include "bindings/pyjt/py_converter.h"
    #include "core/common.h"

    namespace jittor {{

    { " ".join([f"extern void pyjt_def_{n}(PyObject* m);" for n in basenames])}

    void pyjt_def_all(PyObject* m) {{
        { " ".join([f"pyjt_def_{n}(m);" for n in basenames])}
    }}

    }}
    """
    fname = os.path.join(cache_path, "gen", "pyjt_all.cc")
    LOG.vvv(("write to", fname))
    LOG.vvvv(code)
    with open(fname, "w", encoding='utf8') as f:
        f.write(code)
    pyjt_names.append(fname)
    return pyjt_names
