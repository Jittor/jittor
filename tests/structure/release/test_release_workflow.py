"""Structural contracts for the dual-package Jittor 2.0 release workflow."""

from __future__ import print_function

from pathlib import Path
import unittest

try:
    import yaml
except ImportError:  # pragma: no cover - stdlib-only unittest invocation
    yaml = None


REPO_ROOT = Path(__file__).resolve().parents[3]
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"


def _split_jobs_stdlib(text):
    """Extract top-level job blocks under `jobs:` without third-party packages."""
    lines = text.splitlines()
    jobs = {}
    in_jobs = False
    current_job = None
    buffer = []
    for line in lines:
        if not in_jobs:
            if line == "jobs:":
                in_jobs = True
            continue
        if line and not line.startswith(" ") and not line.startswith("#"):
            break
        if line.startswith("  ") and not line.startswith("   ") and line.rstrip().endswith(":"):
            if current_job is not None:
                jobs[current_job] = "\n".join(buffer)
            current_job = line.strip()[:-1]
            buffer = [line]
        elif current_job is not None:
            buffer.append(line)
    if current_job is not None:
        jobs[current_job] = "\n".join(buffer)
    return jobs


class TestDualPackageReleaseWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        cls.job_blocks = _split_jobs_stdlib(cls.raw)
        cls.parsed = yaml.safe_load(cls.raw) if yaml is not None else None

    def test_triggers_support_tag_release_and_dry_run_dispatch(self):
        self.assertIn("workflow_dispatch:", self.raw)
        self.assertIn("expected_version:", self.raw)
        if self.parsed is not None:
            triggers = self.parsed.get("on", self.parsed.get(True))
            self.assertIn("v*", triggers["push"]["tags"])
            dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
            self.assertIn("expected_version", dispatch_inputs)
            self.assertFalse(dispatch_inputs["expected_version"].get("required", False))

    def test_expected_jobs_and_dependency_graph(self):
        expected_jobs = (
            "baseline",
            "canonical",
            "platform-validation",
            "gpu-validation",
            "publish-pypi",
            "publish-github",
        )
        for job_name in expected_jobs:
            self.assertIn(job_name, self.job_blocks, "missing release job: %s" % job_name)

        if self.parsed is not None:
            jobs = self.parsed["jobs"]
            self.assertEqual(tuple(jobs.keys()), expected_jobs)
            self.assertEqual(jobs["canonical"]["needs"], "baseline")
            self.assertEqual(jobs["platform-validation"]["needs"], ["baseline", "canonical"])
            self.assertEqual(jobs["gpu-validation"]["needs"], ["baseline", "canonical"])
            self.assertEqual(
                jobs["gpu-validation"]["runs-on"],
                "${{ fromJSON(needs.baseline.outputs.cuda_runner_labels) }}",
            )
            self.assertEqual(
                jobs["publish-pypi"]["needs"],
                ["baseline", "canonical", "platform-validation", "gpu-validation"],
            )
            self.assertEqual(
                jobs["publish-github"]["needs"],
                ["baseline", "canonical", "platform-validation", "gpu-validation", "publish-pypi"],
            )

    def test_canonical_builds_verifies_and_audits_both_distributions(self):
        canonical = self.job_blocks["canonical"]
        required_tokens = (
            "tools/build/generate_manifest.py --check",
            "python -m build --no-isolation --sdist --wheel --outdir dist",
            "python -m build --no-isolation --sdist --wheel --outdir dist compat",
            "INPUT_EXPECTED_VERSION",
            'github_ref.startswith("refs/tags/v")',
            "jittor-{expected_version}-py3-none-any.whl",
            "jittor-{expected_version}.tar.gz",
            "jittor_compat-{expected_version}-py3-none-any.whl",
            "jittor_compat-{expected_version}.tar.gz",
            "canonical wheel must be universal",
            "Requires-Dist",
            "jittor=={expected_version}",
            "jittor-torch-shim",
            "jittor-triton-shim",
            "tools/release/check_wheel_contents.py compare",
            "tools/release/check_sdist_contents.py",
            "tools/release/check_wheel_contents.py audit",
            "--profile compat",
            "tools/release/check_sdist_contents.py --profile compat",
            "--wheel-dir sdist-wheel",
            "--wheel-dir compat-sdist-wheel",
            "--old-wheel",
        )
        for token in required_tokens:
            with self.subTest(token=token):
                self.assertIn(token, canonical)

    def test_platform_validation_handles_windows_msvc_boundary_and_linux_torch_shim(self):
        validation = self.job_blocks["platform-validation"]
        required_tokens = (
            "fromJSON(needs.baseline.outputs.release_platform_matrix)",
            "python -m venv",
            "--find-links canonical-dist",
            'distribution("jittor")',
            'distribution("jittor-compat")',
            "jittor/src/core/common.h",
            '("jittor/compat/", "torch/")',
            "jittor/compat/shim/_entry/torch/__init__.py",
            "jittor_compat_entry.pth",
            'path.startswith("torch/") for path in compat_files',
            'PYTHONPATH: ""',
            "VsDevCmd.bat",
            "cl.exe",
            "JT_BUILD_CC_PATH=cl.exe",
            'DISABLE_MULTIPROCESSING: "1"',
            'JT_USE_PARALLEL_OP_COMPILER: "0"',
            'JITTOR_TORCH_SHIM: "0"',
            "if: runner.os == 'Windows'",
            "if: runner.os != 'Windows'",
            "if: runner.os == 'Linux'",
            "Path(jt.__file__).resolve()",
            "Path(module.__file__).resolve()",
            'cd "${RUNNER_TEMP}"',
            'JT_BUILD_NVCC_PATH=""',
            "-m jittor.selftest",
            "jittor-torch-shim",
            "--check",
            "import torch",
        )
        for token in required_tokens:
            with self.subTest(token=token):
                self.assertIn(token, validation)

        if self.parsed is not None:
            steps = self.parsed["jobs"]["platform-validation"]["steps"]
            install_step = next(
                s for s in steps if "Install and verify canonical wheels" in s["name"]
            )
            self.assertEqual(install_step["env"]["PYTHONPATH"], "")
            self.assertIn('("jittor/compat/", "torch/")', install_step["run"])

            unix_step = next(s for s in steps if "(Unix)" in s["name"])
            self.assertEqual(unix_step["if"], "runner.os != 'Windows'")
            self.assertEqual(unix_step["env"]["PYTHONPATH"], "")
            self.assertIn("venv_root not in jt_path.parents", unix_step["run"])

            win_step = next(s for s in steps if "(Windows MSVC)" in s["name"])
            self.assertEqual(win_step["if"], "runner.os == 'Windows'")
            self.assertEqual(win_step["shell"], "cmd")
            self.assertEqual(win_step["working-directory"], "${{ runner.temp }}")
            self.assertEqual(win_step["env"]["PYTHONPATH"], "")
            self.assertEqual(win_step["env"]["DISABLE_MULTIPROCESSING"], "1")
            self.assertEqual(win_step["env"]["JT_USE_PARALLEL_OP_COMPILER"], "0")
            self.assertEqual(win_step["env"]["JITTOR_TORCH_SHIM"], "0")
            self.assertIn("VsDevCmd.bat", win_step["run"])
            self.assertIn("JT_BUILD_CC_PATH=cl.exe", win_step["run"])
            self.assertIn("assert venv in p.parents", win_step["run"])

            linux_step = next(s for s in steps if "Deploy torch shim" in s["name"])
            self.assertEqual(linux_step["if"], "runner.os == 'Linux'")
            self.assertEqual(linux_step["env"]["PYTHONPATH"], "")
            self.assertIn("venv_root not in mod_path.parents", linux_step["run"])
            self.assertIn("jittor-torch-shim", linux_step["run"])
            self.assertIn("--check", linux_step["run"])

    def test_gpu_validation_runs_real_cuda_selftest_and_torch_matmul(self):
        gpu = self.job_blocks["gpu-validation"]
        required_tokens = (
            "fromJSON(needs.baseline.outputs.cuda_runner_labels)",
            "/dev/nvidiactl",
            "JITTOR_CI_PYTHON",
            "nvidia-smi",
            "nvcc",
            "--find-links canonical-dist",
            'PYTHONPATH: ""',
            "Path(jt.__file__).resolve()",
            "Path(module.__file__).resolve()",
            "venv_root not in jt_path.parents",
            "venv_root not in mod_path.parents",
            'cd "${RUNNER_TEMP}"',
            "JT_USE_CUDA=1",
            "-m jittor.selftest",
            "Jittor self-test passed (cuda):",
            "jittor-torch-shim",
            "--check",
            "torch.cuda.is_available()",
            'device="cuda"',
            "c.is_cuda",
        )
        for token in required_tokens:
            with self.subTest(token=token):
                self.assertIn(token, gpu)

        if self.parsed is not None:
            steps = self.parsed["jobs"]["gpu-validation"]["steps"]
            cuda_step = next(s for s in steps if "run CUDA validation" in s["name"])
            self.assertEqual(cuda_step["env"]["PYTHONPATH"], "")
            self.assertIn("venv_root not in jt_path.parents", cuda_step["run"])
            self.assertIn("venv_root not in mod_path.parents", cuda_step["run"])

    def test_publish_jobs_are_tag_gated_ordered_and_idempotent(self):
        pypi = self.job_blocks["publish-pypi"]
        github = self.job_blocks["publish-github"]
        self.assertIn("pypa/gh-action-pypi-publish@release/v1", pypi)
        self.assertIn("packages-dir: canonical-dist/", pypi)
        self.assertIn("skip-existing: true", pypi)
        self.assertIn("canonical-dist/*", github)
        self.assertNotIn("https://pypi.org/p/jittor", pypi)
        for block in (pypi, github):
            self.assertIn("startsWith(github.ref, 'refs/tags/v')", block)
            self.assertIn("platform-validation", block)
            self.assertIn("gpu-validation", block)
        self.assertIn("publish-pypi", github)

        if self.parsed is not None:
            pypi_job = self.parsed["jobs"]["publish-pypi"]
            github_job = self.parsed["jobs"]["publish-github"]

            self.assertEqual(pypi_job["permissions"], {"id-token": "write"})
            self.assertEqual(pypi_job["environment"], "pypi")
            self.assertIn("startsWith(github.ref, 'refs/tags/v')", pypi_job["if"])
            self.assertIn("github.event_name == 'push'", pypi_job["if"])
            publish_step = next(
                s
                for s in pypi_job["steps"]
                if s.get("uses") == "pypa/gh-action-pypi-publish@release/v1"
            )
            self.assertEqual(publish_step["with"]["packages-dir"], "canonical-dist/")
            self.assertIs(publish_step["with"]["skip-existing"], True)

            self.assertEqual(github_job["permissions"], {"contents": "write"})
            self.assertIn("publish-pypi", github_job["needs"])
            self.assertIn("startsWith(github.ref, 'refs/tags/v')", github_job["if"])
            self.assertIn("github.event_name == 'push'", github_job["if"])


if __name__ == "__main__":
    unittest.main()
