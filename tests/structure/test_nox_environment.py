import os
from pathlib import Path
import subprocess

from _helpers.nox_probe import _FakeSession, _load_noxfile


def test_cpu_gate_trusts_only_its_checkout_with_isolated_home(monkeypatch, tmp_path):
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")

    env = module["_cpu_gate_env"](session)

    assert env["HOME"] != os.environ.get("HOME")
    assert env["GIT_CONFIG_COUNT"] == "0"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    private_config = Path(env["GIT_CONFIG_GLOBAL"])
    assert private_config.parent == Path(env["HOME"])
    allowed = subprocess.check_output(
        ["git", "config", "--file", str(private_config), "--get-all", "safe.directory"],
        text=True,
    )
    assert allowed.splitlines() == [str(module["REPO_ROOT"])]
    # A wildcard in the isolated home's default config must not be inherited.
    owner_probe = {key: value for key, value in env.items() if value is not None}
    owner_probe["GIT_TEST_ASSUME_DIFFERENT_OWNER"] = "1"
    global_config = Path(env["HOME"]) / ".gitconfig"
    global_config.write_text("[safe]\n\tdirectory = *\n", encoding="utf-8")
    trusted = subprocess.run(
        ["git", "-C", str(module["REPO_ROOT"]), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        env=owner_probe,
    )
    assert trusted.stdout.strip() == str(module["REPO_ROOT"])

    untrusted_root = tmp_path / "another-repository"
    subprocess.run(["git", "init", "--quiet", str(untrusted_root)], check=True)
    untrusted = subprocess.run(
        ["git", "-C", str(untrusted_root), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        env=owner_probe,
    )
    assert untrusted.returncode != 0
    assert "detected dubious ownership" in untrusted.stderr


def test_session_env_uses_the_session_interpreters_python_config(monkeypatch, tmp_path):
    expected = "/opt/python-3.11/bin/python3.11-config"
    monkeypatch.setenv("python_config_path", "/opt/python-3.12/bin/python3.12-config")
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, expected)

    _root, env = module["_session_env"](session, "structure")

    assert env["python_config_path"] == expected
    assert session.calls[0][0][:2] == ("python", "-c")


def test_structure_session_installs_xdist_for_execution_recorder(monkeypatch, tmp_path):
    module = _load_noxfile(monkeypatch, tmp_path)

    class Session(_FakeSession):
        def __init__(self, root, python_config):
            super().__init__(root, python_config)
            self.installs = []

        def install(self, *packages):
            self.installs.extend(packages)

    session = Session(tmp_path, "/usr/bin/python3.11-config")
    module["structure"](session)

    assert module["PYTEST_XDIST"] in session.installs
    # The transport regression requires pytest's built-in subtest reports.
    tools = (module["REPO_ROOT"] / "requirements/dev-tools.txt").read_text().splitlines()
    expected, = [pin for pin in tools if pin.startswith("pytest==")]
    assert int(expected.partition("==")[2].split(".")[0]) >= 9
    for packages in (session.installs, module["CPU_GATE_REQUIREMENTS"]):
        assert [pin for pin in packages if pin.startswith("pytest==")] == [expected]
        assert module["PYTEST_XDIST"] in packages


def test_cuda_gate_requires_cutt_without_enabling_implicit_downloads(monkeypatch, tmp_path):
    module = _load_noxfile(monkeypatch, tmp_path)
    configure = module["_configure_cuda_libraries"]
    monkeypatch.setenv("JT_BUILD_USE_CUTT", "0")
    monkeypatch.delenv("JT_AUTO_INSTALL_CUTT", raising=False)
    monkeypatch.setenv("CUTT_PATH", str(tmp_path / "local"))
    monkeypatch.setenv("JT_BUILD_USE_NCCL", "1")
    base = module["_isolated_outer_environment"]()
    full = dict(base)
    configure(full, full=True)
    assert full["JT_BUILD_USE_CUTT"] == "1"
    assert full["CUTT_PATH"] == str(tmp_path / "local")
    assert not full.get("JT_AUTO_INSTALL_CUTT")
    assert not full.get("JT_BUILD_USE_NCCL")
    targeted = dict(base)
    configure(targeted, full=False)
    assert targeted == base
    monkeypatch.setenv("JT_BUILD_USE_CUTT", "1")
    monkeypatch.setenv("JT_AUTO_INSTALL_CUTT", "1")
    monkeypatch.delenv("CUTT_PATH")
    configure(targeted, full=False)
    assert targeted["JT_BUILD_USE_CUTT"] == "1"
    assert targeted["JT_AUTO_INSTALL_CUTT"] == "1"
    assert not targeted.get("CUTT_PATH")


def test_nccl_warms_serially_then_launches_native_and_torch_modes(monkeypatch, tmp_path):
    monkeypatch.setenv("nvcc_path", "/opt/cuda/bin/nvcc")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setenv("JITTOR_NCCL_WORLD_SIZE", "2")
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")
    module["nccl"](session)
    native_targets, torch_targets = module["_by_process_mode"](module["NCCL_TESTS"])
    assert native_targets and torch_targets
    warm = [(i, args, kw) for i, (args, kw) in enumerate(session.calls)
            if "-c" in args and "probe_library('nccl', load=True)" in str(args)]
    launch = [(i, args, kw) for i, (args, kw) in enumerate(session.calls)
              if any(str(arg).endswith("distributed/launch.py") for arg in args)]
    assert len(warm) == len(launch) == 2
    assert max(i for i, _, _ in warm) < min(i for i, _, _ in launch)
    assert [kw["env"]["CUDA_VISIBLE_DEVICES"] for _, _, kw in warm] == ["3", "5"]
    assert len({kw["env"]["cache_name"] for _, _, kw in warm}) == 2
    assert all(kw["env"]["JITTOR_TORCH_SHIM"] == "0" for _, _, kw in warm)
    assert [kw["env"]["JITTOR_TORCH_SHIM"] for _, _, kw in launch] == ["0", "1"]
    # One launch per process mode, carrying every target of that mode. The
    # gate owns more than one file per mode now, so membership is checked for
    # the whole group rather than by position in NCCL_TESTS.
    assert all(target in launch[0][1] for target in native_targets)
    assert all(target in launch[1][1] for target in torch_targets)
    assert not any(target in launch[0][1] for target in torch_targets)
    logs = [args[args.index("--logdir") + 1] for _, args, _ in launch]
    assert len(set(logs)) == 2


def test_nccl_target_overrides_preserve_pytest_flags_and_choose_their_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("nvcc_path", "/opt/cuda/bin/nvcc")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setenv("JITTOR_NCCL_WORLD_SIZE", "2")
    module = _load_noxfile(monkeypatch, tmp_path)
    for target in module["NCCL_TESTS"]:
        expected_mode = "1" if module["is_torch_mode_path"](target) else "0"
        session = _FakeSession(tmp_path, "/usr/bin/python3-config")
        session.posargs = (target + "::selected_case", "-k", "selection", "-q")
        module["nccl"](session)
        launch = [(args, kw) for args, kw in session.calls
                  if any(str(arg).endswith("distributed/launch.py") for arg in args)]
        assert len(launch) == 1
        args, kw = launch[0]
        assert args[-4:] == session.posargs
        assert kw["env"]["JITTOR_TORCH_SHIM"] == expected_mode


def test_sessions_share_one_jittor_cache(monkeypatch, tmp_path):
    """A session must not start from an empty Jittor cache.

    Every session used to get its own JITTOR_HOME under the scratch directory
    it wipes on entry, so each one rebuilt the C++ core and every operator and
    re-downloaded MKL, cub, cutt and NCCL first. Nothing about that was under
    test: the build is a function of the build configuration, which the cache
    path already partitions by.
    """
    monkeypatch.delenv("JITTOR_NOX_SHARED_CACHE", raising=False)
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")

    root, first = module["_session_env"](session, "structure")
    _root, second = module["_session_env"](session, "py312")

    assert first["JITTOR_HOME"] == second["JITTOR_HOME"]
    assert Path(first["JITTOR_HOME"]) == module["NOX_JITTOR_CACHE"]
    assert root not in Path(first["JITTOR_HOME"]).parents
    # The scratch directories stay under the session root; only the cache
    # moves out of it.
    for name in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "JITTOR_TEST_STATE_ROOT"):
        assert Path(first[name]).is_relative_to(root), name


def test_the_shared_cache_can_be_turned_off(monkeypatch, tmp_path):
    monkeypatch.setenv("JITTOR_NOX_SHARED_CACHE", "0")
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")

    root, env = module["_session_env"](session, "structure")

    assert Path(env["JITTOR_HOME"]).is_relative_to(root)


def test_a_populated_mirror_is_offered_to_the_session(monkeypatch, tmp_path):
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")

    _root, env = module["_session_env"](session, "structure")
    assert "JITTOR_OFFLINE_PATH" not in env

    module["NOX_JITTOR_ASSETS"].mkdir(parents=True, exist_ok=True)
    _root, env = module["_session_env"](session, "structure")
    assert Path(env["JITTOR_OFFLINE_PATH"]) == module["NOX_JITTOR_ASSETS"]


def test_session_env_clears_an_inherited_config_when_the_helper_is_absent(monkeypatch, tmp_path):
    monkeypatch.setenv("python_config_path", "/opt/python-3.12/bin/python3.12-config")
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "")

    _root, env = module["_session_env"](session, "py37")

    assert env["python_config_path"] is None


def test_hardware_session_uses_the_external_interpreters_python_config(monkeypatch, tmp_path):
    expected = "/opt/hardware-python/bin/python3.10-config"
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, expected)
    env = {"python_config_path": "/opt/host-python/bin/python3.12-config"}

    module["_set_hardware_python_config"](session, "/opt/hardware-python/bin/python", env)

    assert env["python_config_path"] == expected
    args, kwargs = session.calls[0]
    assert args[:2] == ("/opt/hardware-python/bin/python", "-c")
    assert kwargs["external"] is True


def test_session_env_blocks_host_test_controls(monkeypatch, tmp_path):
    monkeypatch.setenv("OMP_NUM_THREADS", "999")
    monkeypatch.setenv("OMP_PROC_BIND", "close")
    monkeypatch.setenv("MKL_DYNAMIC", "true")
    monkeypatch.setenv("HOST_ONLY_TEST_CONTROL", "must-not-leak")
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")

    _root, env = module["_session_env"](session, "cpu")

    assert env["HOST_ONLY_TEST_CONTROL"] is None
    assert env["OMP_NUM_THREADS"] != "999"
    assert int(env["OMP_NUM_THREADS"]) > 0
    assert env["OMP_PROC_BIND"] == "false"
    assert env["OMP_DYNAMIC"] == "false"
    assert env["MKL_DYNAMIC"] == "false"
    assert env["PATH"] == os.environ["PATH"]


def test_session_env_records_the_exact_cpu_affinity(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {7, 3, 5})
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")

    _root, env = module["_session_env"](session, "cpu")

    assert env["JITTOR_GATE_CPU_AFFINITY"] == "3,5,7"
    probe_env = session.calls[0][1]["env"]
    assert probe_env is env


def test_parallel_gates_report_a_lost_worker_without_rescheduling(monkeypatch, tmp_path):
    module = _load_noxfile(monkeypatch, tmp_path)
    arguments = module["_xdist"]
    assert arguments(0) == arguments(1) == ()
    for distribution in ("loadfile", "loadgroup"):
        args = arguments(5, distribution)
        assert args == ("-n", "5", "--dist", distribution, "--max-worker-restart=0")
    assert arguments(5) == arguments(5, "loadfile")


def test_worker_split_updates_every_thread_pool(monkeypatch, tmp_path):
    """Every thread-pool variable gets the shared per-worker budget.

    The expected value comes from ``_helpers.tiers``, which is where the
    budget is defined and what ``noxfile._split_threads`` delegates to. It
    used to be read out of the noxfile's own namespace, which stopped
    containing the name once the noxfile narrowed its import to
    ``apply_worker_thread_budget`` -- so the check failed with a ``KeyError``
    on its own expectation and never reached the split it exists to measure.
    """
    from _helpers.tiers import worker_thread_budget

    module = _load_noxfile(monkeypatch, tmp_path)
    env = {name: "99" for name in module["_THREAD_ENV_NAMES"]}

    split = module["_split_threads"](env, workers=4)

    expected = str(worker_thread_budget(4))
    assert {split[name] for name in module["_THREAD_ENV_NAMES"]} == {expected}
    assert expected != "99"


def test_gate_workers_respect_a_smaller_cgroup_quota(monkeypatch, tmp_path):
    """xdist must not create idle workers beyond the CPU quota."""
    module = _load_noxfile(monkeypatch, tmp_path)
    module["_runtime_gate_workers"].__globals__["GATE_WORKERS"] = 4
    module["_runtime_gate_workers"].__globals__["effective_cpu_count"] = lambda: 1

    assert module["_runtime_gate_workers"]() == 1


def test_gate_workers_keep_the_configured_count_when_quota_is_sufficient(
        monkeypatch, tmp_path):
    module = _load_noxfile(monkeypatch, tmp_path)
    module["_runtime_gate_workers"].__globals__["GATE_WORKERS"] = 4
    module["_runtime_gate_workers"].__globals__["effective_cpu_count"] = lambda: 8

    assert module["_runtime_gate_workers"]() == 4


def test_smoke_budget_log_reports_actual_and_configured_workers(
        monkeypatch, tmp_path):
    module = _load_noxfile(monkeypatch, tmp_path)
    module["_enforce_smoke_budget"].__globals__["GATE_WORKERS"] = 4
    module["_enforce_smoke_budget"].__globals__["budget_report"] = (
        lambda workers, configured_workers: {
            "predicted_seconds": 120.0,
            "budget_seconds": 480.0,
            "headroom_seconds": 360.0,
            "workers": workers,
            "configured_workers": configured_workers,
            "effective_cpus": 1,
            "threads_per_worker": 1,
        })
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")

    module["_enforce_smoke_budget"](session, workers=1)

    assert session.logs == [
        "smoke budget: predicted 120s / 480s (headroom 360s; 1 actual/4 "
        "configured workers; 1 CPU quota; 1 threads/worker)"
    ]


def test_verl_gate_keeps_cpu_explicit_and_uses_real_registered_test(monkeypatch, tmp_path):
    oracle = tmp_path / "oracle-python"
    oracle.touch()
    monkeypatch.setenv("REAL_TORCH_PYTHON", str(oracle))
    monkeypatch.setenv("JITTOR_CI_PYTHON", "/preprovisioned/shim-python")
    monkeypatch.setenv("JITTOR_TEST_DEVICES", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "allocated-but-not-for-cpu")
    monkeypatch.setenv("nvcc_path", "/cuda/bin/nvcc")
    monkeypatch.setenv("JITTOR_ECOSYSTEM_SPEED_RATIO", "1.01")
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")
    session.python = False
    module["ecosystem_verl"](session)
    launches = [(args, kw) for args, kw in session.calls if "pytest" in args]
    assert len(launches) == 1
    args, kw = launches[0]
    assert module["VERL_COMPONENT_TESTS"][0] in args
    assert args[0] == "/preprovisioned/shim-python"
    env = kw["env"]
    assert env["JITTOR_TEST_DEVICES"] == "cpu"
    assert env["CUDA_VISIBLE_DEVICES"] == env["nvcc_path"] == env["JT_BUILD_NVCC_PATH"] == ""
    assert env["JT_USE_CUDA"] == env["use_cuda"] == "0"
    assert env["JITTOR_REQUIRE_REAL_TORCH"] == env["JITTOR_TEST_REQUIRE_EXECUTION"] == "1"
    assert env["backend_fallback"] == "error"
    assert env["JITTOR_ECOSYSTEM_SPEED_RATIO"] == ""
    assert env["JITTOR_REQUIRE_VERL"] == "1"
    assert env["cache_name"] == "nox_ecosystem_verl_cpu"
    assert "verl-jittor-cache" in env["JITTOR_HOME"]
    oracle_calls = [(args, kw) for args, kw in session.calls if args[0] == str(oracle)]
    assert len(oracle_calls) == 1
    assert oracle_calls[0][1]["env"]["JITTOR_TORCH_SHIM"] == "0"
    assert oracle_calls[0][1]["env"]["PYTHONPATH"] == ""
    code = oracle_calls[0][0][-1]
    assert "Version('2.0')" in code and "Version('5.5.3')" in code
    assert "_torch_compat_install_context" in code


def test_verl_gate_rejects_missing_oracle_and_implicit_cuda(monkeypatch, tmp_path):
    import pytest

    monkeypatch.delenv("REAL_TORCH_PYTHON", raising=False)
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")
    with pytest.raises(AssertionError, match="independent PyTorch"):
        module["ecosystem_verl"](session)
    oracle = tmp_path / "oracle-python"
    oracle.touch()
    monkeypatch.setenv("REAL_TORCH_PYTHON", str(oracle))
    monkeypatch.setenv("JITTOR_TEST_DEVICES", "cuda")
    monkeypatch.setenv("nvcc_path", "/cuda/bin/nvcc")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(AssertionError, match="explicitly allocated"):
        module["ecosystem_verl"](session)
    assert not any("pytest" in args for args, _kw in session.calls)


def test_verl_gate_cuda_cannot_silently_select_cpu(monkeypatch, tmp_path):
    oracle = tmp_path / "oracle-python"
    oracle.touch()
    monkeypatch.setenv("REAL_TORCH_PYTHON", str(oracle))
    monkeypatch.setenv("JITTOR_TEST_DEVICES", "cuda")
    monkeypatch.setenv("nvcc_path", "/cuda/bin/nvcc")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "allocated")
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")
    module["ecosystem_verl"](session)
    args, kw = next((args, kw) for args, kw in session.calls if "pytest" in args)
    assert kw["env"]["JITTOR_TEST_DEVICES"] == "cuda"
    assert kw["env"]["JT_USE_CUDA"] == kw["env"]["use_cuda"] == "1"
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "allocated"
    assert kw["env"]["JT_BUILD_NVCC_PATH"] == "/cuda/bin/nvcc"
    assert kw["env"]["cache_name"] == "nox_ecosystem_verl_cuda"
    oracle_call = next(args for args, _kw in session.calls if args[0] == str(oracle))
    assert "assert torch.cuda.is_available()" in oracle_call[-1]


def test_full_gate_requires_the_requested_oracle_only_in_its_own_process(monkeypatch, tmp_path):
    monkeypatch.setenv("REAL_TORCH_SITE", str(tmp_path / "oracle"))
    monkeypatch.setenv("JITTOR_REQUIRE_REAL_TORCH", "1")
    module = _load_noxfile(monkeypatch, tmp_path)
    session = _FakeSession(tmp_path, "/usr/bin/python3-config")
    session.install = lambda *args: None
    module["full"](session)
    invocations = [(args, options["env"]) for args, options in session.calls if "pytest" in args]
    assert len(invocations) == 4
    for _, env in invocations[:3]:
        assert env["REAL_TORCH_SITE"] == ""
        assert not env.get("JITTOR_REQUIRE_REAL_TORCH")
    args, oracle = invocations[-1]
    assert set(module["CPU_TORCH_ORACLE_TESTS"]) <= set(args)
    assert oracle["REAL_TORCH_SITE"] == str(tmp_path / "oracle")
    assert oracle["JITTOR_REQUIRE_REAL_TORCH"] == "1"
