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


def _publish_lock():
    """Return the cross-process build lock shared with normal JIT compilation."""
    from jittor_utils.lock import lock_scope
    return lock_scope()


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
        with _publish_lock():
            if product == library:
                # Revalidate that the compile command in .key was not replaced by
                # a concurrent build while compiling, then publish .key and .so
                # together under the cross-process build lock so normal JIT
                # compilation cannot interleave a hashed .key with this .so.
                key_path = Path(str(library) + ".key")
                if not key_path.is_file():
                    raise RuntimeError("Key file disappeared before publication: " + str(key_path))
                current_lines = key_path.read_text(encoding="utf-8").splitlines()
                if not current_lines or current_lines[0] != command:
                    raise RuntimeError("Concurrent build changed compile command for " + str(library))
                key = Path(tmp) / "command.key"
                key.write_text(command, encoding="utf-8")
                os.replace(key, key_path)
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
