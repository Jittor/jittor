#!/usr/bin/python3
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: Dun Liang <randonlang@gmail.com>. 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
from ctypes import cdll
import os
from pathlib import Path
import shlex
import sys
import tempfile


def _shell_join(arguments):
    return " ".join(shlex.quote(argument) for argument in arguments)


def rewrite_compile_command(command, mode):
    arguments = shlex.split(command)
    if mode == "cc_to_s":
        remove = {"-g", "-lstdc++", "-ldl"}
        arguments = [argument for argument in arguments if argument not in remove]
        arguments = [
            "-S" if argument == "-shared" else argument.replace("_op.so", "_op.s")
            for argument in arguments
        ]
    elif mode == "s_to_so":
        arguments = [argument for argument in arguments if argument != "-g"]
        arguments = [argument.replace("_op.cc", "_op.s") for argument in arguments]
    else:
        raise ValueError("unsupported compile rewrite: " + mode)
    return _shell_join(arguments)


def run_cmd(command):
    print("Run cmd:", command)
    status = os.system(command)
    if status != 0:
        raise RuntimeError("Run cmd failed: " + command)


def _compile(library, command, mode):
    """Publish a complete tuning result, preserving readers of the previous inode."""
    product = library.with_suffix(".s") if mode == "cc_to_s" else library
    build = command if mode == "cc_to_so" else rewrite_compile_command(command, mode)
    args = shlex.split(build)
    if args.count("-o") != 1:
        raise ValueError("Expected one compiler output")
    index = args.index("-o") + 1
    if index == len(args) or Path(args[index]).absolute() != product.absolute():
        raise ValueError("Unexpected compiler output for " + str(product))

    # The original library can be in use by this process, another tuning
    # worker, or the JIT loader. A linker truncates its output before writing.
    with tempfile.TemporaryDirectory(dir=product.parent, prefix=".jtune-") as tmp:
        staged = Path(tmp) / product.name
        args[index] = str(staged)
        run_cmd(_shell_join(args))
        if not staged.is_file() or not staged.stat().st_size:
            raise RuntimeError("Compiler produced no output for " + str(product))
        if product == library:
            # Drop the recorded hashes before publication. A later normal
            # JIT lookup must revalidate the source after a manual rebuild.
            key = Path(tmp) / "command.key"
            key.write_text(command, encoding="utf-8")
            os.replace(key, str(library) + ".key")
        os.replace(staged, product)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    lib_path = argv[0]
    cmd = argv[1]
    if not lib_path.endswith(".so"):
        i = -1
        while lib_path[i] != '.':
            i -= 1
        if i > -10:
            lib_path = lib_path[:i]
        lib_path += ".so"

    if cmd == "run_so":
        lib = cdll.LoadLibrary(lib_path)
        lib.fake_main()
        return 0

    with open(lib_path + ".key") as f:
        cpcmd = f.read().splitlines()[0]

    if cmd in ("cc_to_so", "cc_to_s", "s_to_so"):
        _compile(Path(lib_path), cpcmd, cmd)
    elif cmd == "perf_so":
        perf_cmd = "perf record " + __file__ + " " + lib_path + " run_so && perf annotate"
        run_cmd(perf_cmd)
    elif cmd == "vtune_so":
        if os.path.isdir("./__res"):
            run_cmd("rm -r ./__res")
        vtune_cmd = "amplxe-cl -collect uarch-exploration -r ./__res " \
            + __file__ + " " + lib_path + " run_so"
        run_cmd(vtune_cmd)
    else:
        raise AssertionError("unknown cmd: {cmd}".format(cmd=cmd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
