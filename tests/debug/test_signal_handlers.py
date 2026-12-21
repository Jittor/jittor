"""Process-level signal handlers must respect embedded host ownership."""

import os
import signal
import unittest

from _helpers.child_process import run_python_child

_JUPYTER_CHILD_PROBE = r"""
import os
import signal
import subprocess
import sys

import jittor

child = subprocess.run([
    sys.executable,
    "-c",
    "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
])
print("CHILD_RETURN", child.returncode)
print("HOST_STILL_ALIVE")
"""


_SIGCHLD_PIPE_PROBE = r"""
import os
import subprocess
import sys

import jittor as jt

# Deliver SIGCHLD while system_popen is blocked reading a compiler-like pipe.
bg = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.1)"])
writer = (
    f'"{sys.executable}" -c "import os, signal, sys, time; '
    'signal.signal(signal.SIGPIPE, signal.SIG_IGN); '
    'time.sleep(0.25); '
    'os.write(1, b\'COMPILER_OK\\n\'); '
    'sys.exit(0)"'
)
out = jt.compiler.run_cmd(writer)
bg.wait()
assert "COMPILER_OK" in out, f"unexpected output: {out!r}"
print("PIPE_SURVIVED_SIGCHLD")
"""


@unittest.skipIf(os.name == "nt", "uses POSIX SIGCHLD semantics")
class TestSignalHandlerOwnership(unittest.TestCase):
    def test_jupyter_host_keeps_sigchld_ownership(self):
        environment = dict(os.environ)
        for name in (
            "DISABLE_MULTIPROCESSING",
            "JT_NO_SIGNAL_HANDLER",
            "OMPI_COMM_WORLD_SIZE",
            "PMI_SIZE",
        ):
            environment.pop(name, None)
        environment.update({
            "JPY_PARENT_PID": str(os.getpid()),
            "CUDA_VISIBLE_DEVICES": "",
            "nvcc_path": "",
            "use_cuda": "0",
            "JITTOR_TORCH_SHIM": "0",
        })
        # inherit=False: this environment had four variables *removed*, and
        # merging it back onto os.environ would put every one of them back.
        completed = run_python_child(
            ["-c", _JUPYTER_CHILD_PROBE],
            env=environment,
            inherit=False,
            merge_stderr=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout)
        self.assertIn("CHILD_RETURN -{}".format(signal.SIGKILL), completed.stdout)
        self.assertIn("HOST_STILL_ALIVE", completed.stdout)

    def test_sigchld_does_not_close_compiler_pipe_early(self):
        environment = dict(os.environ)
        for name in (
            "DISABLE_MULTIPROCESSING",
            "JT_NO_SIGNAL_HANDLER",
            "JPY_PARENT_PID",
            "OMPI_COMM_WORLD_SIZE",
            "PMI_SIZE",
        ):
            environment.pop(name, None)
        environment.update({
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "nvcc_path": "",
            "use_cuda": "0",
            "JITTOR_TORCH_SHIM": "0",
        })
        completed = run_python_child(
            ["-c", _SIGCHLD_PIPE_PROBE],
            env=environment,
            inherit=False,
            merge_stderr=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout)
        self.assertIn("PIPE_SURVIVED_SIGCHLD", completed.stdout)


if __name__ == "__main__":
    unittest.main()
