#!/usr/bin/env python3
"""Syntax-check ACL backend sources on a host that has no CANN SDK.

Usage:

    python syntax_check.py --repo <worktree> --jittor-cache <cfg dir> \\
        backends/acl/kernels/native/where_op_acl.cc ...

What it does and does not prove
-------------------------------
It runs ``g++ -fsyntax-only`` over the real translation unit, with the real
Jittor core headers and a generated stub CANN tree (``make_cann_stub.py``). So
it does catch: parse errors, unknown identifiers, wrong argument counts to
Jittor-side helpers, and -- the reason this exists for the executeOp launcher
migration -- a launcher that does not convert to ``BaseOpRunner::launch``'s
``AclExecuteLauncher``, because
the stub declares every ``aclnn`` execute entry point with its real
``(void*, uint64_t, aclOpExecutor*, aclrtStream)`` ABI.

It does not prove the operator is called correctly. The per-operator
``aclnnXxxGetWorkspaceSize`` signatures are not knowable without the SDK, so
they are stubbed variadic. The registry now explicitly adapts its live query
families rather than selecting an overloaded constructor. No header diagnostic
is filtered: a nonzero compiler status always fails. Argument-level mistakes
in an SDK workspace query still need a build against the real target CANN SDK.

``--check-launchers`` adds a separate generated translation unit that asserts
every ``launch(ret, <symbol>, ...)`` site names a function with the exact
execute ABI. This is needed because ``-fsyntax-only`` alone cannot catch a
workspace query passed where a launcher belongs: ``std::function`` accepts a
variadic stub, so the mistake compiles. Comparing raw function pointer types
does reject it.
"""

import argparse
import pathlib
import platform
import re
import subprocess
import sys

import make_cann_stub

DIAGNOSTIC = re.compile(r"^(?P<file>[^\s:][^:]*):(?P<line>\d+):(?P<col>\d+): "
                        r"(?P<kind>error|warning|fatal error):")

# Match the launcher argument independently of the workspace expression.
# Also audit explicit calls in helpers, outside executeOp, where a launcher
# can otherwise be missed merely by renaming the workspace or executor.
LAUNCH_SITE = re.compile(r"\blaunch\s*\([^;]*?,\s*&?(aclnn\w+)\s*[,)]")
DIRECT_SITE = re.compile(r"\b(aclnn(?!Status\b)\w+)\s*\(")


def launcher_symbols(text):
    text = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', ' ', text, flags=re.S)
    direct = {name for name in DIRECT_SITE.findall(text) if not name.endswith("GetWorkspaceSize")}
    return direct | set(LAUNCH_SITE.findall(text))


LAUNCHER_TU = """#include "acl/acl.h"
#include "acl/aclnn_entry_points.h"
#include <type_traits>

typedef aclnnStatus (*AclExecuteAbi)(void *, uint64_t, aclOpExecutor *, aclrtStream);
{asserts}
"""


def compile_flags(repo, cache, stub, cuda_include):
    acl = repo / "backends" / "acl"
    extra = []
    if platform.machine() != "aarch64":
        # __fp16 is an aarch64 builtin. On an x86_64
        # review host the equivalent storage type is _Float16; without this the
        # fp16 branch of binary_op_acl.cc cannot be parsed at all.
        extra.append("-D__fp16=_Float16")
    return extra + [
        # IS_CUDA is what makes the CUDA helper header self-consistent:
        # without it the header still parses findCudaDevice but not the
        # helper_string.h it calls into.
        "-fsyntax-only", "-std=c++14", "-fPIC",
        "-DHAS_CUDA", "-DIS_CUDA", "-DIS_ACL", "-w",
        "-I", str(stub), "-I", str(stub / "acl"),
        "-I", str(repo / "src"),
        "-I", str(acl / "include"),
        "-I", str(acl / "include" / "aclnn"),
        "-I", str(acl / "include" / "aclops"),
        "-I", str(repo / "backends" / "cuda" / "include"),
        "-I", str(repo / "backends" / "cuda"),
        "-I", str(cuda_include),
        "-I", str(cache),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="worktree root")
    parser.add_argument("--jittor-cache", required=True,
                        help="jittor.compiler cache_path (holds generated headers)")
    parser.add_argument("--python-include", required=True)
    parser.add_argument("--stub", required=True, help="where to build the CANN stub tree")
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--cuda-include", required=True,
                        help="CUDA compatibility headers for this build configuration")
    parser.add_argument("--check-launchers", action="store_true",
                        help="also assert every launch() site names an execute ABI")
    parser.add_argument("sources", nargs="+")
    args = parser.parse_args()

    repo = pathlib.Path(args.repo).resolve()
    stub = pathlib.Path(args.stub).resolve()
    acl_root = repo / "backends" / "acl"

    make_cann_stub.build(acl_root, stub)

    flags = compile_flags(repo, pathlib.Path(args.jittor_cache), stub,
                          pathlib.Path(args.cuda_include))
    flags += ["-I", args.python_include]

    failed = False
    for source in args.sources:
        result = subprocess.run([args.cxx] + flags + [source],
                                cwd=str(repo), capture_output=True, text=True)
        unexpected = []
        for line in result.stderr.splitlines():
            match = DIAGNOSTIC.match(line)
            if match:
                unexpected.append(line)
        if result.returncode != 0 or unexpected:
            failed = True
            print("FAIL {}".format(source))
            for line in unexpected or result.stderr.splitlines()[:40]:
                print("  " + line)
        else:
            print("ok   {}".format(source))

    if args.check_launchers:
        asserts = []
        for source in args.sources:
            text = (repo / source).read_text(encoding="utf-8")
            for symbol in sorted(launcher_symbols(text)):
                asserts.append(
                    'static_assert(std::is_same<decltype(&{0}), AclExecuteAbi>::value,\n'
                    '    "{0} is used as an ACL launcher but does not have the '
                    'aclnn execute ABI");'.format(symbol))
        if asserts:
            tu = stub / "launcher_abi_check.cc"
            tu.write_text(LAUNCHER_TU.format(asserts="\n".join(asserts)), encoding="utf-8")
            result = subprocess.run(
                [args.cxx, "-fsyntax-only", "-std=c++14",
                 "-I", str(stub), "-I", str(stub / "acl"), str(tu)],
                capture_output=True, text=True)
            if result.returncode != 0:
                failed = True
                print("FAIL launcher ABI check")
                print(result.stderr.strip())
            else:
                print("ok   launcher ABI ({} symbols)".format(len(asserts)))

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
