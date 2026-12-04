# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Which JT_* macros the environment can turn on, declared in one place.

`cache_compile.cc` used to discover these by scanning every source it was
already reading for dependencies, and then rewriting the compiler command line
in place. Two unrelated jobs in one pass: deciding the command line (before a
compile) and collecting dependencies (only knowable after one). While they
shared a scanner, the compiler's own `-MD -MF` could not replace the
hand-written include scanner at all, because the first cold compile would have
gone out without its `-D`.

The list now lives in `compiler.JT_CONFIG_MACROS`. A declared list can go stale,
so this greps the sources and fails when it does.
"""

import os
import re
import unittest

import jittor.compiler as compiler


#: The C++ core (``src/``, found through ``core_root``) and the backend trees
#: beside it; both moved out of the package in 4.15.
def _source_roots():
    from jittor_utils.backend_resources import core_root
    jittor_path = os.path.dirname(os.path.dirname(compiler.__file__))
    core = core_root(jittor_path)
    return (core, os.path.join(os.path.dirname(core), "backends"))
SOURCE_SUFFIXES = (".cc", ".h", ".cu", ".cuh")
CONDITIONAL = re.compile(r"^\s*#\s*(?:ifdef|ifndef|if)\b([^\r\n]*)", re.M)
JT_MACRO = re.compile(r"\bJT_[A-Za-z0-9_]+\b")

#: ``compile_extern`` injects these into the BLAS translation unit with the
#: backend's function names (``JT_BLAS_SGEMM=cblas_sgemm``); they are not
#: environment toggles whose value is 0/1, so they are outside this contract.
BUILD_PROVIDED = frozenset((
    "JT_BLAS_SGEMM", "JT_BLAS_DGEMM", "JT_BLAS_CGEMM", "JT_BLAS_ZGEMM",
    "JT_BLAS_INT", "JT_BLAS_SET_THREADS", "JT_BLAS_GET_THREADS",
    # node_pool.h derives these from the compiler sanitizer and debug mode.
    "JT_NODE_POOL_ASAN", "JT_NODE_POOL_ENABLED",
    # py_var_tracer.cc derives this from the Python ABI, not the environment.
    "JT_HAVE_CPYTHON_311_FRAME",
    # nvrtc_compiler.cc derives this device-source macro from the JIT index_t.
    "JT_NVRTC_INDEX_I32",
    # complex_compute.h derives host/device annotations from the backend build flags.
    "JT_CPLX_HD",
))


def _macros_used_in_sources():
    found = set()
    for directory in _source_roots():
        for current, _dirs, files in os.walk(directory):
            for name in files:
                if not name.endswith(SOURCE_SUFFIXES):
                    continue
                path = os.path.join(current, name)
                with open(path, encoding="utf-8", errors="replace") as handle:
                    for condition in CONDITIONAL.findall(handle.read()):
                        found.update(JT_MACRO.findall(condition))
    return found


class TestJtConfigMacros(unittest.TestCase):
    def test_the_declared_list_matches_the_sources(self):
        used = _macros_used_in_sources() - BUILD_PROVIDED
        declared = set(compiler.JT_CONFIG_MACROS)
        self.assertEqual(
            used - declared, set(),
            "a source tests one of these with #ifdef but compiler.py will "
            "never define it, so setting the environment variable does "
            "nothing: add it to JT_CONFIG_MACROS")
        self.assertEqual(
            declared - used, set(),
            "JT_CONFIG_MACROS names a macro no source tests any more; "
            "remove it")

    def test_nvrtc_index_width_macro_is_derived_from_the_jit_key(self):
        path = os.path.join(_source_roots()[0], "codegen", "nvrtc_compiler.cc")
        with open(path, encoding="utf8") as handle:
            source = handle.read()
        self.assertIn('static const char* kNvrtcRawPrelude = R"CUDA(', source)
        self.assertIn('#ifdef JT_NVRTC_INDEX_I32\ntypedef int index_t;\n#else\ntypedef long long index_t;', source)
        self.assertIn('if (kv.first == "index_t") {\n            use_int64 = (kv.second == "int64");', source)
        self.assertIn('if (!use_int64) {\n        opts.push_back("-DJT_NVRTC_INDEX_I32");\n    }', source)
        self.assertNotIn("JT_NVRTC_INDEX_I32", compiler.JT_CONFIG_MACROS)

    def test_complex_host_device_macro_is_derived_from_the_compiler(self):
        path = os.path.join(_source_roots()[0], "type", "complex_compute.h")
        with open(path, encoding="utf8") as handle:
            source = handle.read()
        self.assertIn("#if defined(JIT_cuda) && !defined(IS_ACL)", source)
        self.assertIn("#define JT_CPLX_HD __host__ __device__", source)
        self.assertIn("#define JT_CPLX_HD\n", source)
        self.assertNotIn("JT_CPLX_HD", compiler.JT_CONFIG_MACROS)

    def test_an_unset_macro_adds_no_flag(self):
        self.assertEqual(compiler.jt_config_macro_flags({}), "")

    def test_save_mem_off_spellings_match_the_cache_config(self):
        for value in ("", "0", "false", "off", "no"):
            self.assertEqual(
                compiler.jt_config_macro_flags({"JT_SAVE_MEM": value}), "",
                value)

    def test_a_set_macro_becomes_a_define(self):
        flags = compiler.jt_config_macro_flags({"JT_SAVE_MEM": "1"})
        self.assertIn("-DJT_SAVE_MEM=1", flags)
        self.assertEqual(flags.count("-DJT_SAVE_MEM=1"), 1)
        # One token, and separated from its neighbours -- these are pasted
        # straight into a command line.
        self.assertTrue(flags.startswith(" ") and flags.endswith(" "))
        self.assertEqual(len(flags.split()), 1)

    def test_the_order_does_not_depend_on_the_environment(self):
        """The flags land in the cache key, so two processes that set the same
        macros must produce the same command line."""
        first = compiler.jt_config_macro_flags(
            {"JT_SAVE_MEM": "1", "JT_HAS_HALF_SIMD": "1"})
        second = compiler.jt_config_macro_flags(
            {"JT_HAS_HALF_SIMD": "1", "JT_SAVE_MEM": "1"})
        self.assertEqual(first, second)

    def test_nothing_is_set_by_default(self):
        """So this change moves no command line for anyone who has not opted
        in, which is why it costs no rebuild."""
        self.assertEqual(compiler.jt_config_macro_flags(os.environ), "")


if __name__ == "__main__":
    unittest.main()
