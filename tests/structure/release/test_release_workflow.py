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
            for publish_job in ("publish-pypi", "publish-github"):
                self.assertEqual(
                    jobs[publish_job]["needs"],
                    ["baseline", "canonical", "platform-validation", "gpu-validation"],
                )

    def test_canonical_builds_verifies_and_audits_both_distributions(self):
        canonical = self.job_blocks["canonical"]
        required_tokens = (
            "tools/build/generate_manifest.py --check",
            "python -m build --no-isolation --sdist --wheel --outdir dist",
            "python -m build --no-isolation --sdist --wheel --outdir dist compat",
            'os.environ["GITHUB_REF_NAME"][1:]',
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

    def test_platform_validation_installs_both_wheels_and_runs_shim_and_torch_smoke(self):
        validation = self.job_blocks["platform-validation"]
        required_tokens = (
            "fromJSON(needs.baseline.outputs.release_platform_matrix)",
            "python -m venv",
            "--find-links canonical-dist",
            'distribution("jittor")',
            'distribution("jittor-compat")',
            "jittor/src/core/common.h",
            "torch/__init__.py",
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

    def test_gpu_validation_runs_real_cuda_selftest_and_torch_matmul(self):
        gpu = self.job_blocks["gpu-validation"]
        required_tokens = (
            "fromJSON(needs.baseline.outputs.cuda_runner_labels)",
            "/dev/nvidiactl",
            "JITTOR_CI_PYTHON",
            "nvidia-smi",
            "nvcc",
            "--find-links canonical-dist",
            "distribution(dist_name)",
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

    def test_publish_jobs_distribute_all_canonical_artifacts(self):
        pypi = self.job_blocks["publish-pypi"]
        github = self.job_blocks["publish-github"]
        self.assertIn("pypa/gh-action-pypi-publish@release/v1", pypi)
        self.assertIn("packages-dir: canonical-dist/", pypi)
        self.assertIn("canonical-dist/*", github)
        for block in (pypi, github):
            self.assertIn("platform-validation", block)
            self.assertIn("gpu-validation", block)


if __name__ == "__main__":
    unittest.main()
