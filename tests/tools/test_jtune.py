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
