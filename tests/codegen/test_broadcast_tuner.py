# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Guowei Yang <471184555@qq.com>
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import sys
import os
import pathlib
import shutil
import subprocess
import jittor as jt
import unittest
import re
import numpy as np
from _helpers.tuner_parser import simple_parser


def _broadcast_candidates(logs):
    """Associate each tuner verdict with the kernel that requested it."""
    key = ""
    for entry in logs:
        message = entry["msg"]
        if "Jit op key not found:" in message:
            key = message.split("Jit op key not found:", 1)[1]
        match = re.search(r"Run tuner broadcast: confidence\((\d+)\) candidates\((.*)\)$", message)
        if match and "test_broadcast_tuner:" in key:
            operations = tuple(re.findall(r"«OP:(\w+)", key))
            yield operations, int(match[1]), simple_parser(match[2])


class TestBroadcastTuner(unittest.TestCase):
    def check(self, size, l1):
        a = jt.random([size, size])
        values = a.numpy()
        with jt.flag_scope(l1_cache_size=l1), jt.log_capture_scope(
                log_v=0, log_vprefix="fused_op=1000,tuner_manager=100",
                compile_options={"test_broadcast_tuner": l1}) as logs:
            mean = jt.mean(a, dims=[0], keepdims=1)
            squares = jt.mean(a * a, dims=[0], keepdims=1)
            norm = (a - mean.broadcast_var(a)) / jt.sqrt(squares - mean * mean).broadcast_var(a)
            actual = norm.numpy()

        # The statistics segment reads two distinct fp32 inputs. The
        # normalization segment reads three. The tuner rounds the number
        # fitting in L1 down to a power of two.
        inputs = {
            ("divide", "divide", "multiply", "subtract", "sqrt"): 2,
            ("subtract", "divide"): 3,
        }
        seen = []
        for operations, confidence, candidates in _broadcast_candidates(logs):
            if operations not in inputs:
                continue
            seen.append(operations)
            self.assertEqual(confidence, 20)
            capacity = l1 // (4 * inputs[operations])
            split = 1 << (capacity.bit_length() - 1)
            self.assertEqual(candidates, {
                "order0": [0], "order1": [1], "order2": [0], "split1": [split],
            })
        self.assertCountEqual(seen, inputs.keys())

        # Compare every element while bounding reference memory at 8192².
        for col in range(0, size, 128):
            block = values[:, col:col + 128].astype(np.float64)
            expected = (block - block.mean(0)) / block.std(0)
            np.testing.assert_allclose(actual[:, col:col + 128], expected, rtol=1e-4, atol=5e-5)

    @jt.flag_scope(use_cuda=0)
    def test_broadcast_tuner(self):
        self.check(8192, 32768)

    @jt.flag_scope(use_cuda=0)
    def test_broadcast_tuner_accounts_for_l1_size(self):
        self.check(256, 16384)


class TestOutputStoresStayOrdinary(unittest.TestCase):
    """No CPU kernel may store its output non-temporally, one element at a time.

    A non-temporal output store is worth real bandwidth, but only when the
    whole loop streams. Measured on this hardware, writing 256 MiB that is
    never read back:

        ordinary store                        15.0 GB/s   (g++ and clang)
        per-element non-temporal store         9.1 GB/s   g++ (_mm_stream_si32)
        per-element non-temporal store        14.6 GB/s   clang (__builtin_
                                                          nontemporal_store)
        _mm256_stream_ps over the whole loop  25.3 GB/s

    The middle two are what a pass that rewrites one store *statement* can
    emit, and neither compiler will widen such a store back into a vector one
    -- so the rewrite buys nothing on clang and costs 40% on g++. That is why
    UseMovntPass and the `use_movnt` tuner candidate were deleted rather than
    ported to g++.

    This test disassembles the kernel that actually got built, because a
    non-temporal store computes exactly the same numbers as an ordinary one:
    checking the result cannot tell the two apart.
    """

    def _cpu_kernels(self, tag):
        """Every kernel the broadcast subtract runs, compiled now or cached.

        Keyed on "Opening jit lib" rather than on "Generate", because a kernel
        already in the on-disk cache is never regenerated and a test watching
        for compilation would quietly check nothing from its second run on.
        Opening is only logged the first time a key is used in a process, so
        each test passes its own ``tag`` to keep its key to itself.
        """
        values = np.arange(4096, dtype=np.float32)
        lhs = jt.array(values)
        rhs = jt.ones((32, 4096), dtype="float32")
        with jt.log_capture_scope(
                log_v=0,
                log_vprefix="jit_compiler.cc=1000",
                compile_options={"test_output_store_form": tag}) as logs:
            result = (rhs-lhs.broadcast_var(rhs)).numpy()
        # Correct numbers are a precondition, not the evidence.
        np.testing.assert_array_equal(result[7], 1-values)

        opened = [entry["msg"].split("Opening jit lib:", 1)[1].strip()
                  for entry in logs if "Opening jit lib:" in entry["msg"]]
        self.assertTrue(opened, "no kernel was loaded, so nothing was checked")
        return opened

    def test_the_generated_source_assigns_the_output_normally(self):
        # Kernel file names are truncated to stay within the filesystem limit,
        # so the fused kernel is found by what its source defines, not by name.
        sources = []
        for library in self._cpu_kernels(1):
            source = library.replace("_op.so", "_op.cc")
            if not os.path.exists(source):
                continue
            text = open(source, encoding="utf-8").read()
            if "#define op2_OP subtract" in text:
                sources.append((source, text))
        self.assertTrue(sources, "no fused subtract kernel, so nothing was checked")
        for path, source in sources:
            with self.subTest(kernel=os.path.basename(path)):
                self.assertIn("op2_zp[op2_i] =", source)
                self.assertNotIn("__builtin_nontemporal_store", source)
                self.assertNotIn("_mm_stream", source)
                # Markers the deleted asm_tuner chain keyed its rewriting on.
                self.assertNotIn("//@begin", source)
                self.assertNotIn("//@end", source)

    def test_the_built_shared_object_holds_no_non_temporal_store(self):
        if shutil.which("objdump") is None:
            self.skipTest("objdump is needed to read back what was compiled")
        checked = 0
        for library in self._cpu_kernels(2):
            if not os.path.exists(library):
                continue
            dump = subprocess.run(["objdump", "-d", library],
                                  stdout=subprocess.PIPE, text=True).stdout
            found = [line.strip() for line in dump.splitlines() if "movnt" in line]
            self.assertEqual(
                found, [],
                "%s stores its output non-temporally. Per-element movnt was "
                "measured at 9.1 GB/s (g++) and 14.6 GB/s (clang) against "
                "15.0 GB/s for an ordinary store; see this class's docstring "
                "before putting it back." % os.path.basename(library))
            checked += 1
        self.assertTrue(checked, "no .so was disassembled, so nothing was checked")


def _codegen_root():
    # The C++ core lives beside the package (``src/``, see ``core_root``), and
    # the optimisation passes and tuners under its ``codegen/`` tree.
    from jittor_utils.backend_resources import core_root
    return pathlib.Path(core_root(jt.introspection.policy.startup.jittor_path)) / "codegen"


class TestUseMovntIsGone(unittest.TestCase):
    def test_the_pass_and_its_sources_are_removed(self):
        passes = _codegen_root() / "opt" / "pass"
        self.assertFalse((passes / "use_movnt_pass.h").exists())
        self.assertFalse((passes / "use_movnt_pass.cc").exists())
        manager = (passes.parent / "pass_manager.cc").read_text()
        self.assertNotIn("UseMovntPass", manager)
        self.assertNotIn("use_movnt_pass.h", manager)

    def test_the_broadcast_tuner_no_longer_offers_the_candidate(self):
        tuner = (_codegen_root() / "opt" / "tuner"
                 / "broadcast_tuner.cc").read_text()
        self.assertNotIn('add_candidate("use_movnt"', tuner)


if __name__ == "__main__":
    unittest.main()
