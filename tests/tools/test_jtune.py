import contextlib
# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: Dun Liang <randonlang@gmail.com>. 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import os
from pathlib import Path
import re
import shlex
import tempfile
import unittest
from unittest import mock

import jittor as jt
from jittor.tools import jtune

from _helpers.child_process import PYTHON, shell


class TestJtunePublication(unittest.TestCase):
    def test_readers_never_see_a_partial_tuning_output(self):
        for mode in ("cc_to_so", "cc_to_s", "s_to_so"):
            for fail in (True, False):
                with self.subTest(mode=mode, fail=fail), tempfile.TemporaryDirectory(
                    prefix="build with spaces "
                ) as folder:
                    self._check_publication(Path(folder), mode, fail)

    def _check_publication(self, folder, mode, fail):
        library = folder / "kernel_op.so"
        key = folder / "kernel_op.so.key"
        assembly = library.with_suffix(".s")
        target = assembly if mode == "cc_to_s" else library
        command = 'g++ "kernel_op.cc" -shared -o "' + str(library) + '"'
        library.write_bytes(b"live")
        assembly.write_bytes(b"live")
        key.write_text(command + "\noriginal hash", encoding="utf-8")
        original_key = key.read_bytes()

        def compile_product(cmd):
            args = shlex.split(cmd)
            stage = Path(args[args.index("-o") + 1])
            stage.write_bytes(b"partial")
            self.assertEqual(target.read_bytes(), b"live")
            self.assertEqual(key.read_bytes(), original_key)
            if fail:
                raise RuntimeError("compiler failed")
            stage.write_bytes(b"complete")

        with target.open("rb") as reader, mock.patch.object(jtune, "run_cmd", compile_product):
            # Only POSIX supports replacing a file while a reader has it open.
            if os.name == "nt":
                reader.close()
            if fail:
                with self.assertRaisesRegex(RuntimeError, "compiler failed"):
                    jtune.main([str(library), mode])
            else:
                jtune.main([str(library), mode])
            if not reader.closed:
                self.assertEqual(reader.read(), b"live")
        self.assertEqual(target.read_bytes(), b"live" if fail else b"complete")
        expect_key = original_key if fail or target == assembly else command.encode()
        self.assertEqual(key.read_bytes(), expect_key)
        self.assertEqual(set(folder.iterdir()), {library, key, assembly})

    def test_an_unrelated_output_is_rejected_before_compilation(self):
        with tempfile.TemporaryDirectory() as folder:
            lib = Path(folder, "kernel_op.so")
            Path(str(lib) + ".key").write_text("cc src.cc -o another.so", encoding="utf-8")
            with mock.patch.object(jtune, "run_cmd") as run:
                with self.assertRaisesRegex(ValueError, "output"):
                    jtune.main([str(lib), "cc_to_so"])
                run.assert_not_called()

    def test_publish_acquires_build_lock_around_key_and_so_swap(self):
        from jittor_utils import lock as jittor_lock

        events = []

        class _RecordingScope:
            def __enter__(self):
                events.append("enter")
                return self

            def __exit__(self, *exc):
                events.append("exit")

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            lib = folder / "kernel_op.so"
            key = folder / "kernel_op.so.key"
            command = f'g++ "kernel_op.cc" -shared -o "{lib}"'
            lib.write_bytes(b"old")
            key.write_text(command + "\noldhash", encoding="utf-8")

            def fake_compile(cmd):
                events.append("compile")
                args = shlex.split(cmd)
                Path(args[args.index("-o") + 1]).write_bytes(b"new")

            orig_replace = os.replace

            def tracking_replace(src, dst):
                events.append(("replace", Path(dst).name))
                return orig_replace(src, dst)

            with mock.patch.object(jtune, "run_cmd", fake_compile),                  mock.patch.object(jittor_lock, "lock_scope", _RecordingScope),                  mock.patch.object(os, "replace", tracking_replace):
                jtune.main([str(lib), "cc_to_so"])

            self.assertEqual(
                events,
                ["compile", "enter", ("replace", "kernel_op.so.key"), ("replace", "kernel_op.so"), "exit"],
            )
            self.assertEqual(lib.read_bytes(), b"new")
            self.assertEqual(key.read_text(encoding="utf-8"), command)


    def test_compile_publish_failure_restores_existing_key_or_removes_new_key(self):
        from jittor_utils import lock as jittor_lock

        for had_key in (True, False):
            with self.subTest(had_key=had_key), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                lib = root / "kernel_op.so"
                key = root / "kernel_op.so.key"
                lib.write_bytes(b"old-so")
                if had_key:
                    key.write_text("old-key", encoding="utf-8")
                command = f'g++ "{root / "op.cc"}" -shared -o "{lib}"'

                def fake_compile(cmd):
                    args = shlex.split(cmd)
                    Path(args[args.index("-o") + 1]).write_bytes(b"new-so")

                orig_replace = os.replace

                def fail_on_so(src, dst):
                    if Path(dst) == lib:
                        raise OSError("so replace failed")
                    return orig_replace(src, dst)

                with mock.patch.object(jtune, "run_cmd", fake_compile),                      mock.patch.object(jittor_lock, "lock_scope", contextlib.nullcontext),                      mock.patch.object(os, "replace", side_effect=fail_on_so):
                    with self.assertRaisesRegex(OSError, "so replace failed"):
                        jtune._compile(lib, command, "cc_to_so")

                self.assertEqual(lib.read_bytes(), b"old-so")
                if had_key:
                    self.assertEqual(key.read_text(encoding="utf-8"), "old-key")
                else:
                    self.assertFalse(key.exists())

class TestJtune(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        n, m, k = 2, 6, 16
        a = jt.random((n, m, 1))
        b = jt.random((1, m, k))
        jt.fetch_sync([a,b])
        with jt.profile_scope(
            compile_options = {"jtune":1}
        ) as rep:
            c = (a*b).sum(1)
            c.sync()
        assert len(rep) == 2
        self.fname = rep[1][1]
        self.jtune_path = os.path.join(jt.introspection.policy.startup.jittor_path, "tools/jtune.py")

    def run_cmd(self, cmd):
        # jtune.py is run out of the package under test, so the child has to
        # reach *this* checkout.
        cmd = f"warmup=0 rerun=0 {PYTHON} {shlex.quote(self.jtune_path)} {shlex.quote(self.fname)} {cmd}"
        return shell(cmd, merge_stderr=True, check=True).stdout

    def test_run_so(self):
        res = self.run_cmd("run_so").splitlines()
        entry = res.index("Enter fake_main entry.")
        assert res[entry+1]=="     Count TotalTime   AvgTime   MinTime   MaxTime     Input    Output   Compute", res
        nums = res[entry+2].split()
        assert nums[0]=="1", nums

    def test_cc_to_so(self):
        self.run_cmd("cc_to_so")

    def test_unknown_command_reports_the_requested_name(self):
        with self.assertRaisesRegex(AssertionError, "unknown cmd: unsupported_jtune_command"):
            jtune.main([self.fname, "unsupported_jtune_command"])

    def test_cc_to_s(self):
        self.run_cmd("cc_to_s")
        sname = self.fname[:-2] + 's'
        with open(sname, encoding="utf-8") as f:
            src = f.read()
        fma_ins = re.findall("fma.*", src)
        assert len(fma_ins)>=4, f"fma instructions should be used for matmul. {fma_ins}"
        self.run_cmd("s_to_so")

    def test_compile_rewrite_preserves_paths_containing_dash_g(self):
        command = (
            'g++ "/tmp/merge-gate/op.cc" -g -L"/tmp/linux-gnu" '
            '-lstdc++ -ldl -shared -o "/tmp/merge-gate/kernel_op.so"'
        )
        arguments = shlex.split(jtune.rewrite_compile_command(command, "cc_to_s"))
        self.assertIn("/tmp/merge-gate/op.cc", arguments)
        self.assertIn("-L/tmp/linux-gnu", arguments)
        self.assertIn("/tmp/merge-gate/kernel_op.s", arguments)
        self.assertIn("-S", arguments)
        for removed in ("-g", "-lstdc++", "-ldl", "-shared"):
            self.assertNotIn(removed, arguments)
        

if __name__ == "__main__":
    unittest.main()
