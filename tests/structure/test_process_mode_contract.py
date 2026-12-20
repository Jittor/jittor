"""Which process mode a test session runs in is stated, not inferred.

Torch compatibility mode is process-global: it changes lazy execution,
reduction defaults and what a gradient means for everything in the interpreter.
It used to be selected by reading ``sys.argv`` -- if the selection mentioned a
Torch-mode path, the *whole process* switched. So naming one more directory on
the command line changed the semantics of every other directory named with it,
and the same test passed or failed depending on how it was invoked. ``-k``,
xdist workers and IDE runners each produced a different answer from the same
source, and the CPU gate's ``--collect-only tests`` never even checked that the
62 Torch-mode files still imported.

Now ``JITTOR_TORCH_SHIM`` decides and nothing else does. The command line is
read in exactly one place and for exactly one purpose: to say what is wrong
when a native session is pointed at Torch-mode paths, instead of importing them
natively and failing on a module-scope import somewhere unrelated.
"""

import ast
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_ROOT = REPO_ROOT / "tests"

if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))

from _helpers.child_process import run_python_child  # noqa: E402
from _helpers.process_modes import is_torch_mode_path  # noqa: E402

#: A native file, and a Torch-mode file that is cheap to collect.
_NATIVE_TARGET = "tests/runtime/test_flags.py"
_TORCH_TARGET = "compat/tests/torch/test_torch_compiler_fidelity.py"
_TORCH_TRITON_BACKEND_TARGET = "compat/tests/triton/test_triton_backend.py"


#: ``compiler.JIT_UTILS_UPDATED_EXIT_CODE``. Duplicated rather than imported
#: because importing it means importing jittor, and this module is collected in
#: Torch mode where that is the thing under test.
_JIT_UTILS_UPDATED_EXIT_CODE = 3


def _collect(targets, torch_mode=False, attempts=3):
    """Collect ``targets`` in a child, re-running a child that rebuilt jit_utils.

    The first ``import jittor`` against a cold cache rebuilds ``jit_utils``,
    which cannot be reloaded in the process that built it, so the child exits 3
    and says "rerun the same command". That is not this contract failing -- the
    child never reached collection -- but the assertions below read the exit
    code, so a cold cache made them fail with a message about process modes
    that had nothing to do with the mode. ``tests/integration/test_notebooks.py``
    already retries on this code; the same rule applies here.
    """
    # Keep the parent's backend checks. They may import Jittor before
    # collection, when an inherited Torch runtime root alone activates the
    # shim even with JITTOR_TORCH_SHIM cleared.
    environment = {"JITTOR_TORCH_SHIM": "1"} if torch_mode else {}
    for _attempt in range(attempts):
        completed = run_python_child(
            ["-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
            + list(targets),
            cwd=REPO_ROOT, env=environment, without_torch_mode=not torch_mode,
            merge_stderr=True, timeout=900)
        if completed.returncode != _JIT_UTILS_UPDATED_EXIT_CODE:
            return completed
    raise AssertionError(
        "jit_utils reported a rebuild %d times in a row, so the cache never "
        "became usable; the process-mode contract was never exercised:\n%s"
        % (attempts, completed.stdout[-3000:]))


def test_conftest_does_not_read_the_command_line_to_choose_a_mode():
    """The regression this file exists for, caught statically and for free."""
    source = (TEST_ROOT / "_helpers/pytest_policy.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="conftest.py")
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "argv":
            if isinstance(node.value, ast.Name) and node.value.id == "sys":
                offenders.append(node.lineno)
    assert offenders == [], (
        "conftest.py reads sys.argv at line(s) %s; the process mode comes from "
        "JITTOR_TORCH_SHIM" % offenders)


def test_process_mode_owns_both_compat_path_spellings():
    """The gate's runnable symlink path must retain its canonical mode."""
    assert is_torch_mode_path("compat/tests/fsdp2/test_fsdp2_flat_policy.py")
    assert is_torch_mode_path(
        "python/jittor/compat/tests/fsdp2/test_fsdp2_flat_policy.py")
    assert not is_torch_mode_path("python/jittor/compat/tests/data/test_dataset.py")


def test_triton_backend_compat_tests_are_torch_mode():
    """Backend contract methods still import the Torch compatibility frontend."""
    assert is_torch_mode_path(_TORCH_TRITON_BACKEND_TARGET)
    assert not is_torch_mode_path(_NATIVE_TARGET)


def test_native_collection_stays_native_after_importing_jittor(tmp_path):
    """An inherited Torch runtime can activate the shim during a backend check."""
    probe = tmp_path / "test_native_import.py"
    probe.write_text(
        "import sys\n"
        "import jittor\n"
        "assert not hasattr(sys.modules.get('torch'), '_torch_compat_install_context')\n"
        "def test_native_import(): pass\n",
        encoding="utf-8")
    result = _collect([_NATIVE_TARGET, str(probe)])
    assert result.returncode == 0, result.stdout[-3000:]
    assert "::test_native_import" in result.stdout, result.stdout[-3000:]


def test_naming_a_torch_path_alongside_a_native_one_does_not_change_its_meaning():
    """Adding a directory must not silently reinterpret the others.

    Before: this selection set ``JITTOR_TORCH_SHIM=1`` for the whole process, so
    ``tests/runtime/test_flags.py`` -- a native file nobody asked to change -- ran
    with the shim installed. After: the session refuses and says which variable
    to set, so the two meanings can never be produced by the same command.
    """
    alone = _collect([_NATIVE_TARGET])
    assert alone.returncode == 0, alone.stdout[-3000:]
    assert _NATIVE_TARGET in alone.stdout

    together = _collect([_NATIVE_TARGET, _TORCH_TARGET])
    assert together.returncode != 0, (
        "a native selection silently absorbed a Torch-mode path:\n"
        + together.stdout[-3000:])
    assert "JITTOR_TORCH_SHIM" in together.stdout, together.stdout[-3000:]


def test_the_same_selection_is_collectable_once_the_mode_is_stated():
    """The error is a missing decision, not a ban."""
    stated = _collect([_NATIVE_TARGET, _TORCH_TARGET], torch_mode=True)
    assert stated.returncode == 0, stated.stdout[-3000:]
    assert _TORCH_TARGET in stated.stdout, stated.stdout[-3000:]


def test_manual_probes_are_opt_in_by_variable_not_by_selection_shape():
    """``JITTOR_TEST_MANUAL``, not "did you name a whole directory".

    The old rule read the shape of the selection, and applied it *before* some
    of the markers were attached: ``test_notebooks.py`` got its ``manual``
    marker after the skip decision had already been made, so a whole-tree run
    executed it anyway -- 537 seconds, the slowest item in the suite.
    """
    source = (TEST_ROOT / "_helpers/pytest_policy.py").read_text(encoding="utf-8")
    assert "SELECTION_IS_BROAD" not in source
    assert "JITTOR_TEST_MANUAL" in source
    tree = ast.parse(source, filename="conftest.py")
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "pytest_collection_modifyitems")
    lines = ast.unparse(function).splitlines()
    marked = next(i for i, line in enumerate(lines)
                  if "pytest.mark.manual" in line)
    decided = next(i for i, line in enumerate(lines)
                   if "manual_enabled" in line and "not " in line)
    assert marked < decided, (
        "the manual marker is attached after the decision that reads it; that "
        "ordering is why test_notebooks.py was never actually deselected")


def test_execution_snapshot_obeys_native_only_collection_ownership(tmp_path, monkeypatch):
    """Ignoring the other mode must not hide an uncollected file in this mode.

    A whole-directory selection expands to every file under it. The native-only
    paths are refused by ``pytest_ignore_collect`` in Torch mode, so they are
    not selected files there either -- otherwise the execution snapshot would
    report them as files that collected nothing and fail a run in which they
    were deliberately kept out.
    """
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "_isolated_pytest_policy", TEST_ROOT / "_helpers/pytest_policy.py")
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    monkeypatch.setattr(policy, "TEST_ROOT", tmp_path / "tests")
    monkeypatch.setattr(policy, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(policy, "_PYTEST_ROOT", tmp_path)
    native = policy.NATIVE_MODE_PATHS[0]
    ordinary = "tests/structure/test_uncollected.py"
    for relative in (native, ordinary):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_present(): pass\n", encoding="utf-8")
    config = SimpleNamespace(
        args=[str(tmp_path / "tests/structure")],
        invocation_params=SimpleNamespace(dir=tmp_path),
        option=SimpleNamespace(ignore=[]))
    for torch_mode in (True, False):
        monkeypatch.setattr(policy, "_torch_mode_is_active", lambda: torch_mode)
        policy._SELECTED_FILES.clear()
        policy._COLLECTED_FILES.clear()
        policy._snapshot_selected_files(config)
        expected = {ordinary} if torch_mode else {native, ordinary}
        assert policy._SELECTED_FILES == expected
        assert set(policy._files_that_collected_nothing()) == expected
        assert policy.pytest_ignore_collect(tmp_path / native, config) is (
            True if torch_mode else None)
        policy._COLLECTED_FILES.add(ordinary)
        assert set(policy._files_that_collected_nothing()) == (
            set() if torch_mode else {native})


if __name__ == "__main__":
    print(os.environ.get("JITTOR_TORCH_SHIM"))
