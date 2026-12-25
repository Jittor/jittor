"""The gate's scope is the tree minus stated exceptions, and it stays that way.

Before this, the gate was a hand-written list of paths in ``noxfile.py``.
Nothing tied it to the tree, so it drifted until 98 of 332 test files were
reachable from any workflow and 234 were reachable from none -- tests that were
written, reviewed, merged, and then never run again. The drift was invisible
because a shrinking gate looks exactly like a passing one.

These tests make the scope falsifiable: the reachable share is asserted, every
exclusion has to justify itself, and the runner used locally has to select the
same files as the gate.
"""

import ast
import importlib
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_ROOT = REPO_ROOT / "tests"

if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))

from _helpers import gate_scope  # noqa: E402
from _helpers.child_process import run_python_child  # noqa: E402
from _helpers.paths import iter_test_files as all_test_files


def _all_test_files():
    return {
        path.relative_to(REPO_ROOT).as_posix()
        for path in all_test_files()
    }


def _gate_files():
    native = gate_scope.selected_files(REPO_ROOT, gate_scope.native_arguments())
    torch = gate_scope.selected_files(REPO_ROOT, gate_scope.torch_arguments())
    return native | torch


def test_the_cpu_gate_reaches_every_test_file_it_does_not_exclude():
    expected = _all_test_files() - set(gate_scope.excluded_paths())
    missing = sorted(expected - _gate_files())
    assert missing == [], (
        "these test files are in the tree but no CPU gate would run them:\n"
        + "\n".join(missing)
    )


def test_acl_batch2_uses_the_torch_process_for_frontend_operations():
    path = "tests/backends/acl/test_acl_batch2_ops.py"
    native = gate_scope.selected_files(REPO_ROOT, gate_scope.native_arguments())
    torch = gate_scope.selected_files(REPO_ROOT, gate_scope.torch_arguments())
    assert path in torch
    assert path not in native


def test_core_property_tests_are_owned_by_the_cpu_gate():
    """10.18: graph, liveness, and executor properties stay in both modes.

    The CPU gate is intentionally tree-based, so a future exclusion or mode
    split must not silently remove the tests that protect the core runtime.
    Keep this contract focused on representative property suites rather than
    freezing the entire ``tests/core`` directory.
    """
    required = {
        "tests/core/test_traversal_state_isolation.py",
        "tests/bindings/test_pyjt_binding_protocol.py",
        "tests/autograd/test_autograd_engine.py",
        # The graph/liveness property sweep. It is the only thing standing
        # between the known backward-liveness over-release (2.10) and a silent
        # return of it, and one of its cases is a strict xfail that has to run
        # to report the day the defect is fixed.
        "tests/core/test_core_invariant_properties.py",
        # The bridge that turns every src/tests/*.cc JIT_TEST into a pytest
        # node, which is where the executor-plan properties live. Losing it
        # would take 86 C++ unit tests out of the gate at once, and the file
        # itself is the only thing that would notice.
        "tests/codegen/test_jit_tests.py",
    }
    native = gate_scope.selected_files(REPO_ROOT, gate_scope.native_arguments())
    torch = gate_scope.selected_files(REPO_ROOT, gate_scope.torch_arguments())
    assert required <= native, "native CPU gate lost core property tests"
    assert required <= (native | torch), "CPU gate lost core property tests"


def test_the_two_sessions_do_not_run_the_same_file_twice():
    """Torch mode is a split, not an overlap: each file has exactly one owner."""
    native = gate_scope.selected_files(REPO_ROOT, gate_scope.native_arguments())
    torch = gate_scope.selected_files(REPO_ROOT, gate_scope.torch_arguments())
    assert sorted(native & torch) == []


def test_public_fsdp2_compat_tests_do_not_enter_native_collection():
    """Importing compat FSDP2 loads its Torch-facing helper modules."""
    target = "compat/tests/fsdp2/test_fsdp2_flat_policy.py"
    native = gate_scope.selected_files(REPO_ROOT, gate_scope.native_arguments())
    torch = gate_scope.selected_files(REPO_ROOT, gate_scope.torch_arguments())
    assert target not in native
    assert target in torch


def test_every_exclusion_states_a_reason_and_still_exists():
    problems = []
    for entry in gate_scope.EXCLUDED:
        path, reason = entry
        if not reason or not reason.strip():
            problems.append("%s is excluded with no reason" % path)
        if not (REPO_ROOT / path).exists():
            problems.append("%s is excluded but no longer exists" % path)
    assert problems == [], "\n".join(problems)


def test_xdist_controller_receives_worker_collection_before_session_policy():
    """Parallel collection must preserve real empty-file detection."""
    policy = importlib.import_module("_helpers.pytest_policy")
    selected_before = set(policy._SELECTED_FILES)
    collected_before = set(policy._COLLECTED_FILES)
    try:
        policy._SELECTED_FILES.clear()
        policy._SELECTED_FILES.update({"tests/collected.py", "tests/empty.py"})
        policy._COLLECTED_FILES.clear()

        worker = SimpleNamespace(workerinput={"workerid": "gw0"}, workeroutput={})
        policy._publish_xdist_collected_files(worker, {"tests/collected.py"})

        controller = SimpleNamespace(workeroutput=worker.workeroutput)
        policy.pytest_testnodedown(controller, None)

        assert policy._files_that_collected_nothing() == ["tests/empty.py"]
    finally:
        policy._SELECTED_FILES.clear()
        policy._SELECTED_FILES.update(selected_before)
        policy._COLLECTED_FILES.clear()
        policy._COLLECTED_FILES.update(collected_before)


def test_unavailable_cuda_skip_retains_backend_identity_for_execution_policy():
    from _helpers import capability

    unavailable = SimpleNamespace(
        kind="backend",
        name="cuda",
        state=SimpleNamespace(value="disabled"),
        reason="registered backend reports 0 visible logical device(s)",
    )
    with pytest.raises(unittest.SkipTest, match="backend cuda is disabled") as skipped:
        capability._skip(unavailable)

    policy = importlib.import_module("_helpers.pytest_policy")
    reason = str(skipped.value).lower()
    assert policy.classify_skip_reason_bucket(reason) == "accelerator"
    assert policy._environment_explains({reason})


def _run_execution_policy_fixture(tmp_path, files, selection=()):
    """Exercise real pytest filtering and collection in an isolated project."""
    root = tmp_path / "project"
    tests = root / "tests"
    tests.mkdir(parents=True)
    (tests / "test_fast.py").write_text("def test_runs():\n    assert 2 + 2 == 4\n")
    for name, content in files.items():
        (tests / name).write_text(content)
    script = """
import sys
from pathlib import Path
import pytest
from _helpers import pytest_policy as policy
root = Path(sys.argv[1])
policy.REPO_ROOT = root
policy.TEST_ROOT = root / 'tests'
policy.TEST_ROOTS = (policy.TEST_ROOT,)
raise SystemExit(pytest.main([
    '-p', '_helpers.pytest_policy', '--rootdir', str(root),
    '--confcutdir', str(root), '-o', 'addopts=', '-p', 'no:cacheprovider',
    '-q', str(root / 'tests'), *sys.argv[2:]]))
"""
    return run_python_child(
        ["-c", script, str(root), *selection], cwd=root,
        env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_PLUGINS": "",
             "JITTOR_TEST_REQUIRE_EXECUTION": "1", "JITTOR_TEST_STATE_LEAKS": "0",
             "JITTOR_SESSION_SENTINEL": str(tmp_path / "session.json")},
        without_torch_mode=True, merge_stderr=True, timeout=30,
    )


def test_xdist_reports_subtests_with_nonserializable_parameters(tmp_path):
    pytest.importorskip("xdist", reason="pytest-xdist is required for worker transport")
    pytest.importorskip("pytest", minversion="9", reason="requires built-in pytest subtests")
    source = """
import unittest

class TestLabels(unittest.TestCase):
    def test_parameters(self):
        for label in (list, (slice(1, 3),), (i for i in range(2)), -(2**63)):
            with self.subTest(label=label):
                self.assertIsNotNone(label)

def test_actual_failure(subtests):
    with subtests.test("bad range", index=slice(3, 5), axis=2):
        assert 1 == 2, "original failure"
"""
    result = _run_execution_policy_fixture(
        tmp_path, {"test_labels.py": source}, ("-p", "xdist.plugin", "-n", "2"))
    assert result.returncode == 1, result.stdout
    assert "4 subtests passed" in result.stdout, result.stdout
    assert "JITTOR-SESSION-COMPLETE collected=3 executed=3" in result.stdout, result.stdout
    assert "SUBFAILED[bad range]" in result.stdout, result.stdout
    assert "slice(3, 5, None)" in result.stdout, result.stdout
    assert "axis=2" in result.stdout, result.stdout
    assert "AssertionError: original failure" in result.stdout, result.stdout
    assert "DumpError" not in result.stdout and "cannot pickle" not in result.stdout, result.stdout


@pytest.mark.parametrize("selection", [("-m", "not slow"), ("-k", "not filtered")])
def test_filtered_files_do_not_count_as_unexecuted(tmp_path, selection):
    result = _run_execution_policy_fixture(tmp_path, {
        "test_slow.py": "import pytest\n@pytest.mark.slow\ndef test_filtered():\n"
                        "    raise AssertionError('filtered test executed')\n",
    }, selection)
    assert result.returncode == 0, result.stdout
    assert "1 passed, 1 deselected" in result.stdout
    assert "proved nothing about" not in result.stdout


def test_module_collection_skip_keeps_its_environment_reason(tmp_path):
    result = _run_execution_policy_fixture(tmp_path, {
        "test_optional.py": "import pytest\n"
                            "pytest.importorskip('jittor_gate_absent_array_api', "
                            "reason='requires NumPy 1.x Array API')\n"
                            "def test_optional():\n    raise AssertionError('unavailable')\n",
    })
    assert result.returncode == 0, result.stdout
    assert "1 passed, 1 skipped" in result.stdout
    assert "1 skipped: environment" in result.stdout
    assert "collected 0 tests" not in result.stdout


def test_execution_gate_names_a_collected_file_with_no_executions(tmp_path):
    result = _run_execution_policy_fixture(tmp_path, {
        "test_rank.py": "import pytest\n"
                        "def test_needs_launch():\n"
                        "    pytest.skip('requires an explicit two-rank gloo or hccl run')\n",
    })
    assert result.returncode == 1, result.stdout
    assert "1 passed, 1 skipped" in result.stdout
    assert "Execution gate failed: no tests ran in tests/test_rank.py" in result.stdout


def test_accelerator_count_failure_reports_counts_without_assuming_cuda(tmp_path, monkeypatch):
    monkeypatch.setenv("JITTOR_TEST_ACCELERATOR_MIN_EXECUTED", "1")
    result = _run_execution_policy_fixture(tmp_path, {})
    assert result.returncode == 1, result.stdout
    assert "Execution gate failed: accelerator cases counted 0, minimum 1" in result.stdout


def test_accelerator_minimum_counts_cases_once_with_subtests(tmp_path, monkeypatch):
    monkeypatch.setenv("JITTOR_TEST_ACCELERATOR_MIN_EXECUTED", "2")
    # Only the backend-specific name should count. The fixture runs on the host.
    source = """
import unittest

class TestExample(unittest.TestCase):
    def test_cuda_example(self):
        for value in range(3):
            with self.subTest(value=value):
                self.assertGreaterEqual(value, 0)
"""
    result = _run_execution_policy_fixture(tmp_path, {"test_single.py": source})
    assert result.returncode == 1, result.stdout
    assert "Execution gate failed: accelerator cases counted 1, minimum 2" in result.stdout
    assert "JITTOR-SESSION-COMPLETE collected=2 executed=2" in result.stdout


def test_genuinely_empty_collection_still_fails_execution_policy(tmp_path):
    result = _run_execution_policy_fixture(tmp_path, {
        "test_empty.py": "class TestEmpty:\n    __test__ = False\n"
                         "    def test_missing(self):\n        raise AssertionError('uncollected')\n",
    })
    assert result.returncode == 1, result.stdout
    assert "tests/test_empty.py  collected 0 tests" in result.stdout


def test_unexplained_module_collection_skip_still_fails_execution_policy(tmp_path):
    result = _run_execution_policy_fixture(tmp_path, {
        "test_unexplained.py": "import pytest\n"
                              "pytest.skip('unexplained omission', allow_module_level=True)\n"
                              "def test_missing():\n    raise AssertionError('unavailable')\n",
    })
    assert result.returncode == 1, result.stdout
    assert "1 skipped: other" in result.stdout


def test_the_gate_covers_almost_the_whole_tree():
    """A floor, so a future exclusion spree has to argue with a number.

    The audit measured 74 of 289 files reachable. The point of the rewrite is
    that the ratio cannot quietly fall back.
    """
    total = len(_all_test_files())
    reached = len(_gate_files())
    assert total >= 280, total
    assert reached >= total - 5, (
        "gate reaches %d of %d test files; excluding this many needs a much "
        "better reason than any recorded in gate_scope.EXCLUDED"
        % (reached, total)
    )


def test_the_noxfile_has_no_hand_written_test_whitelist_for_cpu():
    """The CPU gate must not grow a second, silently-drifting source of truth."""
    source = (REPO_ROOT / "noxfile.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="noxfile.py")
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            assert getattr(target, "id", None) != "CPU_TESTS", (
                "CPU_TESTS is back; the CPU gate selects by exclusion from "
                "tests/_helpers/gate_scope.py"
            )


def test_the_local_runner_and_the_gate_select_the_same_files():
    """``tools/run_test_suite.py`` is what a developer runs before pushing."""
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "jittor_run_test_suite", REPO_ROOT / "tools" / "run_test_suite.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(REPO_ROOT / "tools"))
    assert module._session_arguments("native") == list(gate_scope.native_arguments())
    assert module._session_arguments("torch") == list(gate_scope.torch_arguments())


def test_local_runner_matches_gate_execution_contract():
    """The CLI must fail closed and use nox's smoke distribution policy."""
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "jittor_run_test_suite_execution_contract",
            REPO_ROOT / "tools" / "run_test_suite.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(REPO_ROOT / "tools"))
    assert module._session_environment("native")[
        "JITTOR_TEST_REQUIRE_EXECUTION"] == "1"
    # A CPU session must empty the canonical nvcc name too: it outranks the
    # legacy one, so a shell exporting JT_BUILD_NVCC_PATH made the CPU gate
    # build CUDA and fail its own readiness probe before running a test.
    previous = os.environ.get("JT_BUILD_NVCC_PATH")
    os.environ["JT_BUILD_NVCC_PATH"] = "/opt/cuda/bin/nvcc"
    try:
        cpu = module._session_environment("native", backend="cpu")
    finally:
        if previous is None:
            os.environ.pop("JT_BUILD_NVCC_PATH", None)
        else:
            os.environ["JT_BUILD_NVCC_PATH"] = previous
    assert cpu["JT_BUILD_NVCC_PATH"] == cpu["nvcc_path"] == ""
    assert cpu["JT_USE_PARALLEL_OP_COMPILER"] == "16"
    assert "use_parallel_op_compiler" not in cpu
    if "gdb_path" not in os.environ:
        assert cpu["JT_GDB_PATH"] == ""
        assert "gdb_path" not in cpu
    # Both halves the docstring claims, and which one this checkout can be
    # asked depends on a declared dev tool. Without pytest-xdist the runner
    # must refuse rather than run serially and report a wall clock for a gate
    # nobody runs; with it, the arguments are nox's smoke policy.
    try:
        import xdist  # noqa: F401
    except ImportError:
        with pytest.raises(SystemExit, match="pytest-xdist"):
            module._parallel_arguments(2, distribution="loadgroup")
    else:
        assert module._parallel_arguments(2, distribution="loadgroup") == [
            "-n", "2", "--dist", "loadgroup"]


def test_standalone_runner_uses_runtime_worker_policy_when_jobs_omitted(monkeypatch):
    """The local command and nox must start the same effective worker count."""
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "jittor_run_test_suite_worker_policy",
            REPO_ROOT / "tools" / "run_test_suite.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(REPO_ROOT / "tools"))
    monkeypatch.setenv("JITTOR_GATE_WORKERS", "4")
    from _helpers.tiers import effective_cpu_count, runtime_workers
    assert module._runtime_jobs(None) == runtime_workers(
        4, available=effective_cpu_count())
    assert module._runtime_jobs(0) == 0


def test_standalone_runner_splits_all_thread_pools_like_nox(monkeypatch):
    """Every worker-visible thread pool must obey the shared worker budget."""
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "jittor_run_test_suite_thread_policy",
            REPO_ROOT / "tools" / "run_test_suite.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(REPO_ROOT / "tools"))
    import _helpers.tiers as tiers
    monkeypatch.setattr(tiers, "worker_thread_budget", lambda jobs: 3)
    environment = {name: "99" for name in module._THREAD_ENV_NAMES}
    module._split_threads(environment, jobs=4)
    assert {environment[name] for name in module._THREAD_ENV_NAMES} == {"3"}


def test_default_nox_sessions_include_the_cpu_numeric_gate():
    """A default green nox run must exercise numerical CPU behavior (10.02)."""
    source = (REPO_ROOT / "noxfile.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="noxfile.py")
    sessions = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(getattr(target, "id", None) == "sessions"
               or getattr(target, "attr", None) == "sessions"
               for target in node.targets):
            sessions = ast.literal_eval(node.value)
            break
    assert sessions is not None
    assert "cpu" in sessions


def test_full_nox_session_is_the_periodic_complete_gate():
    """The scheduled CI entry point must target the full CPU session (10.01)."""
    source = (REPO_ROOT / "noxfile.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="noxfile.py")
    full = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "full"
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "cpu"
        for node in ast.walk(full)
    )
    workflow = (REPO_ROOT / ".github" / "workflows" / "cpu.yml").read_text(
        encoding="utf-8"
    )
    assert "python -m nox -s full" in workflow


def test_backend_workflow_caches_use_the_same_runner_temp_root_as_nox():
    """Keep CPU and CUDA nox caches under the same Actions temp root (10.28)."""
    expected_cache = "${{ runner.temp }}/jittor-lab/_state/nox/cache"
    jobs = {
        "cpu.yml": ("smoke", "cpu"),
        "cuda.yml": ("cuda",),
    }
    for filename, job_names in jobs.items():
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github" / "workflows" / filename).read_text(encoding="utf-8")
        )
        for job_name in job_names:
            steps = workflow["jobs"][job_name]["steps"]
            root_steps = [
                step for step in steps if step.get("name") == "Set the Jittor state root"
            ]
            assert len(root_steps) == 1
            assert 'JITTOR_LAB_ROOT=${RUNNER_TEMP}/jittor-lab' in root_steps[0]["run"]
            assert '"$GITHUB_ENV"' in root_steps[0]["run"]
            cache_steps = [
                step
                for step in steps
                if step.get("uses", "").startswith("actions/cache/")
                and step.get("with", {}).get("key", "").startswith("jittor-build")
            ]
            assert cache_steps
            assert all(step["with"]["path"] == expected_cache for step in cache_steps)
            assert all(".." not in step["with"]["path"] for step in cache_steps)


def test_cpu_test_jobs_install_git_and_ca_trust_before_checkout():
    jobs = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "cpu.yml").read_text(encoding="utf-8")
    )["jobs"]
    for name in ("smoke", "cpu"):
        steps = jobs[name]["steps"]
        install_index = next(
            i
            for i, step in enumerate(steps)
            if step.get("name") == "Install native CPU toolchain"
        )
        checkout_index = next(
            i for i, step in enumerate(steps) if step.get("name") == "Check out source"
        )
        packages = steps[install_index]["run"].split()
        assert "git" in packages, name
        assert "ca-certificates" in packages, name
        assert install_index < checkout_index, name


def test_optional_skip_requires_absence_and_no_requirement(monkeypatch):
    from _helpers import pytest_policy as policy

    def missing(name):
        raise policy._metadata.PackageNotFoundError(name)

    for name in ("ACCELERATE", "ONNX", "ONNXRUNTIME"):
        monkeypatch.delenv(f"JITTOR_REQUIRE_{name}", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(policy._metadata, "distribution", missing)
    for reason, dependency in policy._OPTIONAL_MISSING.items():
        report = "skipped: " + reason
        assert policy.classify_skip_reason_bucket(report) == "environment"
        assert policy._environment_explains({report})
        assert not policy._environment_explains({report, "arbitrary skip"})
        with monkeypatch.context() as override:
            override.setenv(f"JITTOR_REQUIRE_{dependency.upper()}", "1")
            assert policy.classify_skip_reason_bucket(report) == "other"
            assert not policy._environment_explains({report})
        with monkeypatch.context() as override:
            override.setattr(importlib.util, "find_spec", lambda name: object())
            assert policy.classify_skip_reason_bucket(report) == "other"
        with monkeypatch.context() as override:
            override.setattr(policy._metadata, "distribution", lambda name: object())
            assert policy.classify_skip_reason_bucket(report) == "other"
    monkeypatch.setenv("JITTOR_REQUIRE_ONNX", "yes")
    assert not policy._missing_optional_dependency("could not import 'onnxruntime': No module named 'onnxruntime'")
    for reason in ("accelerated computation failed", "accelerate is not installed properly",
                   "could not import 'accelerate': No module named 'other'"):
        assert policy.classify_skip_reason_bucket(reason) == "other"
        assert not policy._environment_explains({reason})


def test_skip_reason_buckets_are_stable_and_other_is_counted(monkeypatch):
    """10.05: accepted environment reasons are separated from unexplained ones."""
    from _helpers import pytest_policy as policy

    previous = policy._SKIP_REASON_BUCKETS.copy()
    try:
        policy._SKIP_REASON_BUCKETS.clear()
        policy._SKIP_REASON_BUCKETS.update({
            policy.classify_skip_reason_bucket("CUDA backend missing"): 2,
            policy.classify_skip_reason_bucket("mystery skip"): 1,
        })
        buckets = dict(policy._skip_reason_buckets())
        assert buckets["accelerator"] == 2
        assert buckets["other"] == 1
        assert policy.classify_skip_reason_bucket("torch download") == "torch"
        assert policy.classify_skip_reason_bucket("manual backend") == "backend"
        process_transport = (
            "CPU process transport requires os.memfd_create and socket.SOCK_SEQPACKET"
        )
        assert policy.classify_skip_reason_bucket(process_transport) == "environment"
        assert policy._environment_explains({process_transport.lower()})
        # A declared divergence names the Torch comparison; it is neither an
        # unexplained skip nor a missing independent oracle.
        semantic_diff = (
            "SEMANTIC-DIFF: jittor .long() returns int32 whereas torch returns int64"
        )
        suspected_bug = (
            "SUSPECTED-BUG: promotion differs from the torch result_type lattice"
        )
        assert policy.classify_skip_reason_bucket(semantic_diff) == "declared"
        assert policy.classify_skip_reason_bucket(suspected_bug) == "declared"
        assert not policy._blames_missing_torch(semantic_diff)
        assert not policy._blames_missing_torch(suspected_bug)
        assert policy._blames_missing_torch("independent torch is unavailable")
        # "wants more devices than this box has" is not "this box has no
        # accelerator": the reason names CUDA either way, so without its own
        # bucket the first reads as an environment fact and the lost coverage
        # is never counted. Both directions are asserted so the split cannot
        # collapse back by widening either pattern list.
        assert policy.classify_skip_reason_bucket(
            "two CUDA devices are required") == "insufficient-devices"
        assert policy.classify_skip_reason_bucket(
            "at least 2 devices are required") == "insufficient-devices"
        assert policy.classify_skip_reason_bucket("No CUDA found") == "accelerator"
        assert policy.classify_skip_reason_bucket("cuda is required") == "accelerator"
        assert (
            policy.classify_skip_reason_bucket("needs /dev/nvidia* nodes to be meaningful")
            == "environment"
        )
        assert (
            policy.classify_skip_reason_bucket("requires launcher-owned Store subgroup transport")
            == "environment"
        )
        assert policy._other_skip_count() == 1
    finally:
        policy._SKIP_REASON_BUCKETS.clear()
        policy._SKIP_REASON_BUCKETS.update(previous)


def test_skip_reason_summary_and_threshold_are_wired():
    """10.05: CI summary prints buckets and the execution gate rejects other>0."""
    source = (REPO_ROOT / "tests/_helpers/pytest_policy.py").read_text(encoding="utf-8")
    assert "_report_skip_reason_buckets(terminalreporter)" in source
    assert "other skipped:" in source
    assert "_other_skip_count() > 0" in source
    # A bare count reds the run and says nothing about what to do. Naming the
    # reasons is what makes it actionable -- five of this machine's six turned
    # out to be build facts (no jt_graph_build_profile, no cub, no MKL, no gdb)
    # and the sixth a placeholder reason string.
    assert "_OTHER_SKIP_REASONS[reason] += 1" in source
    assert "_OTHER_SKIP_REASONS.most_common(10)" in source


def test_smoke_ignore_arguments_exclude_whole_slow_files_before_collection():
    from _helpers import tiers

    ignores = gate_scope.smoke_ignore_arguments()
    assert len(ignores) == len(tiers.slow_paths())
    assert all(arg.startswith("--ignore=") for arg in ignores)

    smoke_native = gate_scope.selected_files(REPO_ROOT, gate_scope.native_arguments() + ignores)
    smoke_torch = gate_scope.selected_files(REPO_ROOT, gate_scope.torch_arguments() + ignores)
    assert (smoke_native | smoke_torch) & set(tiers.slow_paths()) == set()

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "jittor_run_test_suite_smoke_ignores",
            REPO_ROOT / "tools" / "run_test_suite.py",
        )
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
    finally:
        sys.path.remove(str(REPO_ROOT / "tools"))
    smoke_args = runner._tier_arguments("smoke")
    assert "-m" in smoke_args and "not slow" in smoke_args
    for ignore in ignores:
        assert ignore in smoke_args


def test_cpu_workflow_separates_smoke_and_full_and_uses_ccache():
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "cpu.yml").read_text(encoding="utf-8")
    )
    jobs = workflow["jobs"]
    smoke_if = jobs["smoke"].get("if", "")
    cpu_if = jobs["cpu"].get("if", "")
    assert "github.event_name == 'pull_request'" in smoke_if
    assert "!contains(github.event.pull_request.labels.*.name, 'ci:full')" in smoke_if
    assert "github.event.action != 'labeled'" in smoke_if
    assert "github.event.label.name == 'ci:full'" in cpu_if
    assert "JT_CCACHE" in str(jobs["smoke"]["steps"])
    assert "JT_CCACHE" in str(jobs["cpu"]["steps"])
    smoke_save = [
        s for s in jobs["smoke"]["steps"] if s.get("uses") == "actions/cache/save@v4"
    ]
    assert smoke_save == [], "smoke only runs on PRs and should not race full on cache save"


def test_junit_output_is_opt_in_and_unique_per_invocation(monkeypatch, tmp_path):
    monkeypatch.delenv("JITTOR_TEST_JUNIT_DIR", raising=False)
    assert gate_scope.junit_arguments((), "native") == ()
    monkeypatch.setenv("JITTOR_TEST_JUNIT_DIR", str(tmp_path))
    for args in (("--junitxml=custom.xml",), ("--junit-xml", "custom.xml")):
        assert gate_scope.junit_arguments(args, "torch") == ()
    reports = [gate_scope.junit_arguments((), mode)[0] for mode in ("native", "native", "torch")]
    assert len(set(reports)) == 3
    assert all(arg.startswith("--junitxml=") and Path(arg.split("=", 1)[1]).parent == tmp_path
               for arg in reports)
