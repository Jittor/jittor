from pathlib import Path
from contextlib import contextmanager
import sys
from types import SimpleNamespace
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_ROOT = REPO_ROOT / ".github" / "workflows"
TEST_SYSTEM = REPO_ROOT / "docs" / "development" / "testing" / "test-system.md"
MANUAL_SESSIONS = ("optional", "rocm", "mpi", "nccl")


#: The two status words the CI matrix uses. They are vocabulary, not wording:
#: the document defines "手动" in the prose directly under the table -- a
#: maintainer has to run the named fail-closed session on a configured machine
#: before the interface may be called verified.
AUTOMATED = "自动"
MANUAL = "手动"


def _workflow_text():
    return "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(WORKFLOW_ROOT.glob("*.yml"))
    )


#: Header of the CI matrix. Named so the lookup below cannot drift onto the
#: marker table further up, which also has a `cuda` row -- and whose second
#: column says what the marker requires, not how it is scheduled.
CI_MATRIX_HEADER = "| 会话 | CI 状态 | Runner 与触发 |"


def _ci_matrix_rows():
    lines = TEST_SYSTEM.read_text(encoding="utf-8").splitlines()
    start = lines.index(CI_MATRIX_HEADER) + 2      # header, then the --- rule
    for line in lines[start:]:
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 4:
            return
        yield cells[1], cells[2]


def _documented_ci_status(session):
    """The CI-status cell the matrix gives ``session``, or ``None``.

    Reads the row rather than matching a whole rendered line: the status is
    what this gate is about, and the third column (runner and trigger) is
    prose expected to change without the schedule changing.
    """
    for name, status in _ci_matrix_rows():
        if name == "`%s`" % session:
            return status
    return None


def test_manual_hardware_sessions_are_documented_and_not_scheduled():
    workflows = _workflow_text()

    for session in MANUAL_SESSIONS:
        assert _documented_ci_status(session) == MANUAL, session
        assert "nox -s %s" % session not in workflows


def test_cuda_labeled_pull_requests_run_the_real_cuda_session():
    workflow = (WORKFLOW_ROOT / "cuda.yml").read_text(encoding="utf-8")

    assert "pull_request:" in workflow
    assert "types: [labeled, reopened, synchronize]" in workflow
    assert "contains(github.event.pull_request.labels.*.name, 'ci:cuda')" in workflow
    assert '"${JITTOR_CI_PYTHON}" -m nox -s cuda' in workflow
    assert _documented_ci_status("cuda") == AUTOMATED


def test_cuda_session_requires_real_device_and_an_executed_accelerator_case():
    source = (REPO_ROOT / "noxfile.py").read_text(encoding="utf-8")
    cuda_start = source.index("def cuda(session):")
    cuda_end = source.index("\n\n@nox.session", cuda_start)
    cuda = source[cuda_start:cuda_end]
    assert 'env["JITTOR_TEST_REQUIRE_CUDA"] = "1"' in cuda
    assert 'env["JITTOR_TEST_ACCELERATOR_MIN_EXECUTED"] = "1"' in cuda

    policy = (REPO_ROOT / "tests/_helpers/pytest_policy.py").read_text(encoding="utf-8")
    assert "jt.introspection.capabilities.backend(name)" in policy
    assert '("cuda", require_cuda)' in policy
    assert "_ACCELERATOR_EXECUTED < required_accelerator" in policy


def test_npu_session_requires_real_acl_and_an_executed_accelerator_case():
    source = (REPO_ROOT / "noxfile.py").read_text(encoding="utf-8")
    npu_start = source.index("def npu(session):")
    npu_end = source.index("\n\n@nox.session", npu_start)
    npu = source[npu_start:npu_end]
    assert 'env["JITTOR_TEST_REQUIRE_ACL"] = "1"' in npu
    assert 'env["JITTOR_TEST_ACCELERATOR_MIN_EXECUTED"] = "1"' in npu

    policy = (REPO_ROOT / "tests/_helpers/pytest_policy.py").read_text(encoding="utf-8")
    assert "JITTOR_TEST_REQUIRE_ACL" in policy
    assert '("acl", require_acl)' in policy
    assert "capability.state.value, capability.reason" in policy
    assert "_ACCELERATOR_EXECUTED < required_accelerator" in policy


def test_nccl_session_rejects_an_all_skipped_communication_gate():
    source = (REPO_ROOT / "noxfile.py").read_text(encoding="utf-8")
    nccl_start = source.index("def nccl(session):")
    nccl_end = len(source)
    nccl = source[nccl_start:nccl_end]
    assert 'env["JITTOR_TEST_REQUIRE_EXECUTION"] = "1"' in nccl
    assert 'env["JITTOR_TEST_ACCELERATOR_MIN_EXECUTED"] = "1"' in nccl

    policy = (REPO_ROOT / "tests/_helpers/pytest_policy.py").read_text(encoding="utf-8")
    assert '"nccl", "hccl"' in policy


def test_accelerator_execution_counter_uses_cuda_nodeids(monkeypatch):
    from _helpers import pytest_policy as policy

    class Report:
        nodeid = "tests/backends/cuda/test_matmul.py::test_forward"

    class CpuReport:
        nodeid = "tests/backends/cpu/test_matmul.py::test_forward"

    assert policy._is_accelerator_case(Report())
    assert not policy._is_accelerator_case(CpuReport())

    class NcclReport:
        nodeid = "tests/backends/comm/nccl/test_nccl_comm_stream.py::test_all_reduce"

    assert policy._is_accelerator_case(NcclReport())
    monkeypatch.setenv("JITTOR_TEST_ACCELERATOR_MIN_EXECUTED", "2")
    assert policy._required_accelerator_executions() == 2


def test_accelerator_execution_counter_recognizes_backend_markers():
    from _helpers import pytest_policy as policy

    cuda_report = SimpleNamespace(
        nodeid="compat/tests/torch/test_fsdp_activation_checkpoint.py::TestFSDPActivationCheckpoint::test_roundtrip",
        keywords={"cuda": True},
    )
    cpu_report = SimpleNamespace(
        nodeid="tests/core/test_example.py::TestExample::test_value",
        keywords={"cpu": True},
    )

    assert policy._is_accelerator_case(cuda_report)
    assert not policy._is_accelerator_case(cpu_report)


def _capability(state):
    return SimpleNamespace(enabled=state == "available", failed=state == "failed",
                           unprobed=state == "unprobed", state=SimpleNamespace(value=state),
                           reason="driver/probe evidence")


@pytest.mark.parametrize(
    "parameter,expected",
    [
        ("cuda", True),
        ("cuda-float64", True),
        ("float64-cuda", True),
        ("float64-cuda-scalar", True),
        ("rocm-float32", True),
        ("npu-float32", True),
        ("cpu-float64", False),
        ("nocuda", False),
        ("cudagraph", False),
    ],
)
def test_accelerator_execution_counter_recognizes_backend_parameters(
    parameter, expected
):
    from _helpers import pytest_policy as policy

    report = SimpleNamespace(
        nodeid="tests/core/test_numeric.py::test_value[%s]" % parameter
    )
    assert policy._is_accelerator_case(report) is expected


@pytest.mark.parametrize("class_name,expected", [
    ("TestCustomModuleStateCUDA", True),
    ("EcosystemParityCUDA", True),
    ("TestNumericROCM", True),
    ("TestNumericNPU", True),
    ("TestNumericCPU", False),
    ("TestNumericCUDAConfig", False),
    ("TestCudagraph", False),
])
def test_accelerator_counter_recognizes_generated_class_suffix(class_name, expected):
    from _helpers import pytest_policy as policy

    report = SimpleNamespace(nodeid="tests/core/test_numeric.py::%s::test_value" % class_name)
    assert policy._is_accelerator_case(report) is expected


@pytest.mark.parametrize("name,variable", [("cuda", "JITTOR_TEST_REQUIRE_CUDA"), ("acl", "JITTOR_TEST_REQUIRE_ACL")])
@pytest.mark.parametrize("state", ["available", "disabled", "failed", "unprobed"])
def test_declared_gate_observes_the_requested_backend(monkeypatch, name, variable, state):
    from _helpers import pytest_policy as policy
    calls = []
    def query(backend):
        calls.append(backend)
        return _capability(state)
    owner = SimpleNamespace(introspection=SimpleNamespace(capabilities=SimpleNamespace(backend=query)))
    monkeypatch.setitem(sys.modules, "jittor", owner)
    monkeypatch.delenv("JITTOR_TEST_REQUIRE_CUDA", raising=False)
    monkeypatch.delenv("JITTOR_TEST_REQUIRE_ACL", raising=False)
    monkeypatch.setenv(variable, "1")
    if state == "available":
        policy._require_real_accelerator()
    else:
        with pytest.raises(pytest.UsageError, match=state + ": driver/probe evidence"):
            policy._require_real_accelerator()
    assert calls == [name]


def test_rocm_fixture_scope_covers_yield_and_failure(monkeypatch):
    from _helpers import pytest_policy as policy
    values = {"use_rocm": 0}
    @contextmanager
    def scope(**changes):
        assert changes == {"use_rocm": 1}
        before = values["use_rocm"]
        values.update(changes)
        try:
            yield
        finally:
            values["use_rocm"] = before
    owner = SimpleNamespace(runtime=SimpleNamespace(scope=scope), introspection=SimpleNamespace(
        capabilities=SimpleNamespace(backend=lambda name: _capability("available"))))
    monkeypatch.setitem(sys.modules, "jittor", owner)
    request = SimpleNamespace(node=SimpleNamespace(get_closest_marker=lambda name: object()))
    fixture = policy.rocm_backend.__wrapped__(request)
    next(fixture)
    assert values["use_rocm"] == 1
    with pytest.raises(ValueError, match="body failed"):
        fixture.throw(ValueError("body failed"))
    assert values["use_rocm"] == 0


@pytest.mark.parametrize("state", ["disabled", "failed", "unprobed"])
def test_rocm_fixture_never_skips_a_failed_or_unprobed_backend(monkeypatch, state):
    from _helpers import pytest_policy as policy
    owner = SimpleNamespace(introspection=SimpleNamespace(capabilities=SimpleNamespace(
        backend=lambda name: _capability(state))))
    monkeypatch.setitem(sys.modules, "jittor", owner)
    request = SimpleNamespace(node=SimpleNamespace(get_closest_marker=lambda name: object()))
    expected = pytest.skip.Exception if state == "disabled" else pytest.UsageError
    with pytest.raises(expected, match=state):
        next(policy.rocm_backend.__wrapped__(request))


def test_cuda_torch_gate_requires_every_parameter_once(monkeypatch, tmp_path):
    from xml.etree import ElementTree
    from _helpers.nox_probe import _load_noxfile

    module = _load_noxfile(monkeypatch, tmp_path)
    cases = module["_cuda_torch_cases"]()
    check = module["_check_cuda_torch_results"]
    assert len(cases) == len(set(cases)) == 92
    assert module["_mode_env"]({}, cases)["JITTOR_TORCH_SHIM"] == "1"
    assert all((REPO_ROOT / case.split("::", 1)[0]).is_file() for case in cases)
    # The pinned cases and mixed CUDA session share this invocation path.
    # pytest 9 imports an unqualified compat root as a top-level package.
    from _helpers.nox_probe import _FakeSession

    harness = _FakeSession(tmp_path, "/usr/bin/python3-config")
    tf32 = "compat/tests/torch/test_torch_compat_cuda_tf32.py"
    native = "tests/ops/test_ops.py"
    args = (*cases, tf32, native, "--junitxml=cases.xml")
    env = module["_mode_env"]({"JITTOR_TEST_REQUIRE_CUDA": "1"}, args)
    module["_run_pytest_once"](harness, args, env)
    command, options = harness.calls[-1]
    prefix = "python/jittor/" if (REPO_ROOT / "python/jittor" / tf32).is_file() else ""
    expected = tuple(prefix + item for item in (*cases, tf32))
    assert command[-len(args):] == (*expected, native, "--junitxml=cases.xml")
    assert options["env"]["JITTOR_TORCH_SHIM"] == "1"
    module["_run_pytest_once"](harness, (tf32,), module["_mode_env"]({}, (tf32,)))
    assert harness.calls[-1][0][-1] == tf32

    report = tmp_path / "report.xml"
    suite = ElementTree.Element("testsuite")
    for case in cases:
        path, *owners, name = case.split("::")
        cls = ".".join(["tests.torch", Path(path).stem, *owners])
        ElementTree.SubElement(suite, "testcase", classname=cls, name=name)
    ElementTree.ElementTree(suite).write(report)
    check(cases, report)
    ElementTree.SubElement(suite[1], "skipped")
    ElementTree.ElementTree(suite).write(report)
    with pytest.raises(ValueError, match="did not pass"):
        check(cases, report)
    suite.remove(suite[1])
    suite.append(suite[-1])
    ElementTree.ElementTree(suite).write(report)
    with pytest.raises(ValueError, match="coverage changed"):
        check(cases, report)


def _ast_pytest_markers(path: Path):
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def extract_marks(node):
        marks = set()
        if isinstance(node, ast.Call):
            node = node.func
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
            if (isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "pytest"
                    and node.value.attr == "mark"):
                marks.add(node.attr)
        elif isinstance(node, (ast.List, ast.Tuple)):
            for elt in node.elts:
                marks.update(extract_marks(elt))
        return marks

    module_marks = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets):
                module_marks.update(extract_marks(stmt.value))

    per_target = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            marks = set(module_marks)
            for dec in stmt.decorator_list:
                marks.update(extract_marks(dec))
            per_target[stmt.name] = marks
        elif isinstance(stmt, ast.ClassDef):
            cls_marks = set(module_marks)
            for dec in stmt.decorator_list:
                cls_marks.update(extract_marks(dec))
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    marks = set(cls_marks)
                    for dec in item.decorator_list:
                        marks.update(extract_marks(dec))
                    per_target[f"{stmt.name}::{item.name}"] = marks
    return per_target


def test_every_cuda_torch_case_is_recognized_as_accelerator_case(monkeypatch, tmp_path):
    from _helpers import pytest_policy as policy
    from _helpers.nox_probe import _load_noxfile

    module = _load_noxfile(monkeypatch, tmp_path)
    cases = module["_cuda_torch_cases"]()
    marker_cache = {}
    unrecognized = []
    for case in cases:
        rel_path, selector = case.split("::", 1)
        base_selector = selector.split("[", 1)[0]
        file_path = REPO_ROOT / rel_path
        if file_path not in marker_cache:
            marker_cache[file_path] = _ast_pytest_markers(file_path)
        marks = marker_cache[file_path].get(base_selector)
        assert marks is not None, f"Pinned CUDA Torch case not found in AST: {case}"
        report = SimpleNamespace(
            nodeid=case,
            keywords={name: 1 for name in marks},
        )
        if not policy._is_accelerator_case(report):
            unrecognized.append(case)
    assert unrecognized == [], f"Cases not recognized by _is_accelerator_case(): {unrecognized}"


def test_cuda_torch_xml_report_uses_junit_dir_when_set(monkeypatch, tmp_path):
    from xml.etree import ElementTree
    from _helpers.nox_probe import _FakeSession, _load_noxfile

    junit_dir = tmp_path / "junit-out"
    monkeypatch.setenv("JITTOR_TEST_JUNIT_DIR", str(junit_dir))
    module = _load_noxfile(monkeypatch, tmp_path)
    cases = module["_cuda_torch_cases"]()

    class _RecordingSession(_FakeSession):
        def run(self, *args, **kwargs):
            super().run(*args, **kwargs)
            for arg in args:
                if isinstance(arg, str) and arg.startswith("--junitxml="):
                    report = Path(arg.split("=", 1)[1])
                    suite = ElementTree.Element("testsuite")
                    for case in cases:
                        path, *owners, name = case.split("::")
                        cls = ".".join(["tests.torch", Path(path).stem, *owners])
                        ElementTree.SubElement(suite, "testcase", classname=cls, name=name)
                    ElementTree.ElementTree(suite).write(report)

    session = _RecordingSession(tmp_path, "/usr/bin/python3-config")
    module["_run_cuda_torch_cases"](session, "python", {"JITTOR_TEST_REQUIRE_CUDA": "1"})
    expected_xml = junit_dir.resolve() / "cuda-torch.xml"
    assert expected_xml.is_file()
    pytest_call = session.calls[-1][0]
    assert f"--junitxml={expected_xml}" in pytest_call


def test_cuda_torch_failures_preserve_earlier_reports(monkeypatch, tmp_path):
    from _helpers.nox_probe import _FakeSession, _load_noxfile

    monkeypatch.setenv("JITTOR_TEST_JUNIT_DIR", str(tmp_path))
    existing = tmp_path / "cuda-torch.xml"
    existing.write_text("earlier run", encoding="utf-8")
    module = _load_noxfile(monkeypatch, tmp_path)
    reports = []

    class FailedRun(_FakeSession):
        def run(self, *args, **kwargs):
            super().run(*args, **kwargs)
            for arg in args:
                if isinstance(arg, str) and arg.startswith("--junitxml="):
                    path = Path(arg.split("=", 1)[1])
                    reports.append(path)
                    path.write_text("<testsuite/>", encoding="utf-8")

    session = FailedRun(tmp_path, "/usr/bin/python3-config")
    for _ in range(2):
        with pytest.raises(ValueError, match="CUDA Torch coverage changed"):
            module["_run_cuda_torch_cases"](session, "python", {"JITTOR_TEST_REQUIRE_CUDA": "1"})
    assert existing.read_text(encoding="utf-8") == "earlier run"
    assert len(set(reports)) == len(reports) == 2
    assert all(path.parent == tmp_path.resolve() and path.is_file() for path in reports)


def test_nox_controlled_wheel_and_compat_installs_keep_no_deps():
    source = (REPO_ROOT / "noxfile.py").read_text(encoding="utf-8")
    compat_start = source.index("def _install_compat_source(")
    compat_end = source.index("\n\ndef _install_ecosystem_adapter(", compat_start)
    assert source[compat_start:compat_end].count('"--no-deps"') == 2
    pkg_start = source.index("def packaging(session):")
    pkg_end = source.index("\n\n@nox.session", pkg_start)
    # pip wheel sdist + pip install core wheel + pip install core+compat wheels
    assert source[pkg_start:pkg_end].count('"--no-deps"') >= 3
