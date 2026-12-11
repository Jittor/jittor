# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for user-facing error types, source attribution, and diagnostics."""

import os
import subprocess
import unittest
from pathlib import Path

import numpy as np

import jittor as jt
from _helpers.child_process import PYTHON, child_env


ROOT = Path(__file__).resolve().parents[2]


class TestBatch1CoreAndPythonErrorTypes(unittest.TestCase):

    def _raised(self, fn):
        with jt.flag_scope(use_cuda=0):
            with self.assertRaises(Exception) as caught:
                fn()
        return caught.exception

    def test_binary_broadcast_names_conflicting_dim_and_raises_shape_error(self):
        err = self._raised(lambda: (jt.ones((2, 3, 4)) + jt.ones((2, 5, 4))).sync())
        self.assertIsInstance(err, jt.JittorShapeError)
        self.assertIsInstance(err, ValueError)
        text = str(err)
        self.assertIn("Shape not match for binary op 'add'", text)
        self.assertIn("at dim 1", text)
        self.assertIn("3 vs 5", text)

    def test_reshape_errors_raise_shape_error(self):
        err_multi = self._raised(lambda: jt.ones((2, 3)).reshape((-1, -1)))
        self.assertIsInstance(err_multi, jt.JittorShapeError)
        self.assertIn("at most one -1", str(err_multi))

        err_size = self._raised(lambda: jt.ones((2, 3)).reshape((4, 4)))
        self.assertIsInstance(err_size, jt.JittorShapeError)
        self.assertIn("target size 16", str(err_size))

    def test_broadcast_dim_and_arg_reduce_dim_raise_index_error(self):
        err_bcast = self._raised(lambda: jt.ones((2, 3)).broadcast((2, 3, 4), dims=[5]))
        self.assertIsInstance(err_bcast, jt.JittorIndexError)
        self.assertIsInstance(err_bcast, IndexError)
        self.assertIn("out of range", str(err_bcast))

        err_argmax = self._raised(lambda: jt.argmax(jt.ones((2, 3)), dim=5))
        self.assertIsInstance(err_argmax, IndexError)

        err_arg = self._raised(lambda: jt.arg_reduce(jt.ones((2, 3)), "max", 5, False))
        self.assertIsInstance(err_arg, jt.JittorIndexError)
        self.assertIsInstance(err_arg, IndexError)

    def test_broadcast_negative_shape_raises_value_error(self):
        err = self._raised(lambda: jt.ones((2, 3)).broadcast((-1, 3)))
        self.assertIsInstance(err, jt.JittorValueError)
        self.assertIsInstance(err, ValueError)
        self.assertIn("non-negative", str(err))

    def test_python_nn_functional_guards_do_not_raise_assertion_error(self):
        cases = [
            ("conv_transpose channels",
             lambda: jt.nn.conv_transpose(jt.ones((1, 4, 4, 4)), jt.ones((3, 2, 3, 3))),
             jt.JittorShapeError),
            ("conv_transpose output_padding",
             lambda: jt.nn.conv_transpose(jt.ones((1, 3, 4, 4)), jt.ones((3, 2, 3, 3)), stride=1, output_padding=2),
             jt.JittorValueError),
            ("grid_sample mode",
             lambda: jt.nn.grid_sample(jt.ones((1, 1, 4, 4)), jt.zeros((1, 2, 2, 2)), mode="cubic"),
             jt.JittorValueError),
            ("grid_sample shape",
             lambda: jt.nn.grid_sample(jt.ones((1, 1, 4, 4)), jt.zeros((2, 2, 2, 2))),
             jt.JittorShapeError),
            ("affine_grid size",
             lambda: jt.nn.affine_grid(jt.zeros((1, 2, 3)), (1, 1, 0, 4)),
             jt.JittorValueError),
            ("unfold ndim",
             lambda: jt.nn.unfold(jt.ones((2, 3)), 2),
             jt.JittorShapeError),
            ("fold kernel_size",
             lambda: jt.nn.fold(jt.ones((1, 4, 4)), (4, 4), 0),
             jt.JittorValueError),
            ("dropout prob",
             lambda: jt.nn.dropout(jt.ones((2, 3)), p=1.5),
             jt.JittorValueError),
            ("embedding_bag mode",
             lambda: jt.nn.embedding_bag(jt.array([[0, 1]]), jt.ones((4, 3)), mode="median"),
             jt.JittorValueError),
            ("pad mode",
             lambda: jt.nn.pad(jt.ones((2, 3)), (1, 1), mode="mirror"),
             jt.JittorValueError),
            ("view_as_complex shape",
             lambda: jt.nn.view_as_complex(jt.ones((2, 3))),
             jt.JittorShapeError),
            ("view_as_real dtype",
             lambda: jt.nn.view_as_real(jt.ones((2, 3))),
             jt.JittorTypeError),
            ("prelu weight",
             lambda: jt.nn.prelu(jt.ones((2, 4, 3)), jt.ones((5,))),
             jt.JittorShapeError),
            ("numpy_cumsum dim",
             lambda: jt.numpy_cumsum(jt.ones((2, 3)), dim=5),
             IndexError),
        ]
        for label, fn, expected in cases:
            with self.subTest(label):
                err = self._raised(fn)
                self.assertNotIsInstance(err, AssertionError)
                self.assertIsInstance(err, expected)


class TestBatch2AsyncSourceAndAutogradDiagnostics(unittest.TestCase):

    def test_async_error_shows_device_tags_and_source_line(self):
        with jt.flag_scope(use_cuda=0, trace_py_var=0):
            src = jt.array(np.arange(5, dtype="float32"))
            idx = jt.array([99])
            failing = src[idx]  # UNIQUE_MARKER_SINGLE_OP
            with self.assertRaises(jt.JittorIndexError) as caught:
                failing.sync()
        text = str(caught.exception)
        self.assertIn("@cpu", text)
        self.assertIn("The failing operator was created at:", text)
        self.assertIn("UNIQUE_MARKER_SINGLE_OP", text)

    def test_fused_async_error_shows_member_sites_and_source_lines(self):
        with jt.flag_scope(use_cuda=0, trace_py_var=0):
            a = jt.code(
                (2,), "float32", [jt.ones((2,))],
                cpu_src='throw std::runtime_error("fused_diag_boom");',
            )
            b = a + 1.0  # UNIQUE_MARKER_FUSED_ADD
            with self.assertRaises(RuntimeError) as caught:
                b.sync()
        text = str(caught.exception)
        self.assertIn("fused_diag_boom", text)
        self.assertIn("@cpu", text)
        self.assertIn("The failing operator was created at:", text)
        self.assertIn("code", text)

    def test_grad_non_float_loss_and_target_report_dtype_and_shape(self):
        with jt.flag_scope(use_cuda=0):
            x = jt.array([1, 2, 3], dtype="int32")
            with self.assertRaises(jt.JittorError) as caught_loss:
                jt.grad(x, [jt.ones((3,))])
            self.assertIn("int32", str(caught_loss.exception))
            self.assertIn("[3,]", str(caught_loss.exception))

            loss = jt.ones((1,)).sum()
            with self.assertRaises(jt.JittorError) as caught_target:
                jt.grad(loss, [x])
            self.assertIn("target[0]", str(caught_target.exception))
            self.assertIn("int32", str(caught_target.exception))

    def test_custom_function_bad_grad_shape_is_shape_error_not_internal_bug(self):
        class BadGradFn(jt.Function):
            def execute(self, x):
                return x * 2.0

            def grad(self, grad_out):
                return jt.ones((7, 7))

        with jt.flag_scope(use_cuda=0):
            x = jt.ones((2, 3)).start_grad()
            y = BadGradFn.apply(x).sum()
            with self.assertRaises(jt.JittorShapeError) as caught:
                jt.grad(y, [x])
        text = str(caught.exception)
        self.assertNotIsInstance(caught.exception, jt.JittorInternalError)
        self.assertNotIn("internal Jittor invariant", text)
        self.assertIn("Custom backward", text)
        self.assertIn("[7,7,]", text)
        self.assertIn("[2,3,]", text)
        self.assertIn("test_error_diagnostics_ux.py:", text)


class TestBatch3ColorAndBackendContracts(unittest.TestCase):

    def test_non_tty_and_no_color_emit_no_ansi_escapes(self):
        env = dict(os.environ)
        env["TERM"] = "xterm-256color"
        env["NO_COLOR"] = "1"
        env.pop("FORCE_COLOR", None)
        env.pop("CLICOLOR_FORCE", None)
        proc = subprocess.run(
            [
                PYTHON, "-c",
                "import jittor as jt; jt.flags.use_cuda=0; "
                "jt.core.LOGi if hasattr(jt.core, 'LOGi') else None; "
                "print('COLOR_OK')",
            ],
            env=child_env(env, inherit=False),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("COLOR_OK", proc.stdout)
        self.assertNotIn("\x1b[", proc.stderr)
        self.assertNotIn("\033[", proc.stderr)

    def test_rocm_acl_oom_and_cuda_graph_notes_present(self):
        rocm = (ROOT / "backends/rocm/runtime/driver.cc").read_text()
        acl = (ROOT / "backends/acl/src/backend.cc").read_text()
        helper_cuda = (ROOT / "backends/cuda/include/helper_cuda.h").read_text()
        mpi = (ROOT / "backends/comm/mpi/src/mpi_wrapper.cc").read_text()
        self.assertIn("DeviceOutOfMemoryError", rocm)
        self.assertIn("device_out_of_memory_message", rocm)
        self.assertIn("DeviceOutOfMemoryError", acl)
        self.assertIn("device_out_of_memory_message", acl)
        self.assertIn("cudaErrorStreamCaptureUnsupported", helper_cuda)
        self.assertIn("mpi_world_rank", mpi)


if __name__ == "__main__":
    unittest.main()
