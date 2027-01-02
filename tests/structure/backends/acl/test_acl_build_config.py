"""ACL configuration ownership without importing Jittor or loading CANN."""

import ast
import importlib.util
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "backends/acl/__init__.py"


def _load_module(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def acl(monkeypatch):
    # Initialize the shared build utility separately: this assertion concerns
    # the provider import, not the utility package's one-time compiler lookup.
    import jittor_utils.env_config

    def unexpected_probe(*args, **kwargs):
        raise AssertionError("module import probed the toolchain")
    with monkeypatch.context() as guard:
        guard.setattr(shutil, "which", unexpected_probe)
        return _load_module(monkeypatch, "acl_build_config_test", SOURCE)


@pytest.fixture
def setup(acl, monkeypatch, tmp_path):
    # The provider now returns BuildSource values, and BuildConfig validates
    # them with isinstance. A second copy of build_config.py loaded by path
    # would define a different BuildSource class than the provider imports, so
    # take the canonical module -- the same one the ROCm provider test uses.
    import jittor_utils.build_config as api
    toolkit = tmp_path / "toolkit"
    toolkit.mkdir()
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", str(toolkit))
    monkeypatch.setenv("tikcc_path", "selected-ccec")
    monkeypatch.setenv("use_mkl", "1")
    monkeypatch.setattr(acl.shutil, "which", lambda name: "/cann/bin/" + name)
    calls = []
    library = object()
    base = api.BuildConfig(
        cc_path="/host/bin/c++", kernel_flags=" -O2 ",
        cc_flags="-std=c++14 -I/source/src", jittor_path="/source",
        cache_path="/cache", extra_core_files=("existing.cc",),
        environment={"existing_env": "yes"}, resources={"existing_resource": 3},
    )
    def compile_module(source, flags):
        calls.append(("compile", source, flags))
        return object()
    def load_library(name, mode):
        calls.append(("load", name, mode))
        return library
    context = api.BuildContext(base, compile_module, load_library=load_library)
    return SimpleNamespace(api=api, context=context, base=base, calls=calls,
                           library=library)


def test_configure_returns_complete_value_without_global_writes(acl, setup):
    before_environment = dict(os.environ)
    config = acl.configure(setup.context)
    assert config.backend == "acl"
    assert config.has_acl and config.has_cuda and config.has_accelerator and not config.is_cuda
    assert not config.has_rocm and not config.has_corex
    assert config.nvcc_path == config.tikcc_path == "/cann/bin/selected-ccec"
    # No fake CUDA libraries: that path compiles backends/cuda/kernels/<lib>,
    # which are CUDA/cuDNN translation units. They only built under ACL while
    # the 1.x provider rewrote every jittor source through process_acl(); this
    # provider exposes no converter.
    assert not config.setup_fake_cuda_lib
    assert config.has_accelerator
    # The provider runtime retains BuildSource flags; registration units
    # link beside the kernels in the core.
    assert sorted(os.path.basename(source.path) for source in config.backend_sources) == [
        "backend.cc", "foreach_coefficients.cc", "workspace.cc"]
    assert all(isinstance(source, setup.api.BuildSource)
               for source in config.backend_sources)
    # A generated ACL operator is host C++ calling aclnn, not ccec device source.
    assert config.kernel_language == "cxx"
    assert config.kernel_compiler == setup.base.cc_path
    assert config.kernel_compile_flags == config.cc_flags
    assert config.kernel_source_suffix == ".cc"
    assert not config.kernel_device_link
    assert "-I/source/src" in config.cc_flags
    assert "-DIS_ACL" in config.cc_flags
    # Accelerator-guarded headers can precede core/common.h (e.g. fetch_op.cc).
    # The macro must therefore exist from the start of every translation unit.
    assert "-DHAS_ACCELERATOR" in config.cc_flags.split()
    assert config.nvcc_flags == config.cc_flags.replace("-std=c++14", "")
    assert config.kernel_compiler == "/host/bin/c++"
    assert config.kernel_language == "cxx"
    assert config.kernel_source_suffix == ".cc"
    assert not config.kernel_device_link
    assert config.kernel_source_roots == config.kernel_flag_filter == ()
    assert config.convert_nvcc_flags is None
    assert config.environment == {"existing_env": "yes", "use_mkl": "0"}
    assert "acl_initializer" not in config.resources
    assert config.resources["acl_library"] is setup.library
    assert config.resources["existing_resource"] == 3
    assert config.extra_core_files[0] == "existing.cc"
    expected_extra = [str(SOURCE.parent / "src" / name) for name in
                      ("acl_async_transfer.cc", "acl_op_exec.cc", "acl_sequence_planner.cc", "acl_fused_ascendc.cc")]
    expected_extra.extend(str(path) for path in sorted(
        (SOURCE.parent / "kernels/native").glob("*.cc")))
    registration_sources = [str(SOURCE.parent / "src" / name) for name in (
        "acl_error_code.cc", "acl_jittor.cc", "aclnn.cc")]
    # Includes the measured last-axis vector-norm native unit and native async transfer runtime.
    assert len(expected_extra) == 63
    assert {"acl_eager_matmul_dispatch.cc", "acl_eager_ops.cc", "acl_eager_optim_dispatch.cc", "linalg_op_acl.cc", "grid_sample_op_acl.cc", "topk_op_acl.cc", "vector_norm_op_acl.cc", "tile_contraction_op_acl.cc", "reindex_op_acl.cc", "scan_op_acl.cc", "segmented_op_acl.cc"} <= {
        os.path.basename(path) for path in expected_extra}
    assert len(registration_sources) == 3
    assert len(config.extra_core_files) == len(expected_extra) + len(registration_sources) + 1
    assert set(config.extra_core_files) == {"existing.cc", *expected_extra, *registration_sources}
    # Configuration must not load a module with unresolved core references.
    assert [call[0] for call in setup.calls] == ["load"]
    assert setup.calls[0][1:] == ("libascendcl.so", os.RTLD_NOW | os.RTLD_GLOBAL)
    for name in ("backend.cc", "workspace.cc"):
        assert str(SOURCE.parent / "src" / name) not in config.extra_core_files
    assert {source.path for source in config.backend_sources} == {
        str(SOURCE.parent / "src" / name)
        for name in ("backend.cc", "workspace.cc", "foreach_coefficients.cc")}
    for source in config.backend_sources:
        assert isinstance(source, setup.api.BuildSource)
        assert source.language == "cxx" and source.compiler == ""
        assert "-DHAS_ACCELERATOR" in source.flags.split()
        assert "-DIS_ACL" in source.flags.split()
    assert setup.base.backend_sources == ()
    for directory in ("include", "include/aclnn", "include/aclops"):
        assert "-I" + str(SOURCE.parent / directory) in config.cc_flags
    assert setup.base.extra_core_files == ("existing.cc",)
    assert setup.base.cc_flags == "-std=c++14 -I/source/src"
    assert setup.base.environment == {"existing_env": "yes"}
    assert dict(os.environ) == before_environment
    assert acl.configure(setup.context) == config
    with pytest.raises(TypeError):
        config.environment["use_mkl"] = "1"


@pytest.mark.parametrize("initial_cuda", [False, True])
def test_configuration_declares_accelerator_independently_of_nvcc(acl, setup, initial_cuda):
    from dataclasses import replace
    base = setup.base.evolve(has_cuda=initial_cuda)
    context = replace(setup.context, config=base)
    config = acl.configure(context)
    assert config.has_cuda and config.has_accelerator
    assert acl.install_extern(context) is False


def test_provider_sources_preserve_existing_units_and_override_kernel_defaults(acl, setup):
    existing = setup.api.BuildSource("existing-runtime.cc")
    base = setup.base.evolve(
        backend_sources=(existing,), kernel_compiler="old-nvcc",
        kernel_language="cuda", kernel_compile_flags="--use_fast_math",
        kernel_source_roots=("old-cuda-kernels",), kernel_source_suffix=".cu",
        kernel_device_link=True, kernel_flag_filter=("old-filter",),
    )
    config = acl.configure(setup.context.with_config(base))
    assert config.backend_sources[0] is existing
    assert {os.path.basename(source.path) for source in config.backend_sources[1:]} == {
        "backend.cc", "foreach_coefficients.cc", "workspace.cc"}
    assert config.kernel_compiler == base.cc_path
    assert config.kernel_language == "cxx"
    assert "--use_fast_math" not in config.kernel_compile_flags
    assert config.kernel_source_roots == config.kernel_flag_filter == ()
    assert config.kernel_source_suffix == ".cc" and not config.kernel_device_link


@pytest.mark.parametrize("compiler", ["", "missing-ccec"])
def test_selected_acl_missing_compiler_fails_before_work(acl, setup, monkeypatch, compiler):
    monkeypatch.setenv("tikcc_path", compiler)
    monkeypatch.setattr(acl.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="compiler was not found"):
        acl.configure(setup.context)
    assert not setup.calls


def test_configure_finds_ccec_only_when_selected(acl, setup, monkeypatch):
    monkeypatch.delenv("tikcc_path")
    assert acl.configure(setup.context).tikcc_path == "/cann/bin/ccec"


@pytest.mark.parametrize("toolkit", [None, "/nonexistent/cann/toolkit"])
def test_missing_toolkit_fails_before_work(acl, setup, monkeypatch, toolkit):
    if toolkit is None:
        monkeypatch.delenv("ASCEND_TOOLKIT_HOME")
    else:
        monkeypatch.setenv("ASCEND_TOOLKIT_HOME", toolkit)
    with pytest.raises(RuntimeError, match="ASCEND_TOOLKIT_HOME"):
        acl.configure(setup.context)
    assert not setup.calls


@pytest.mark.parametrize("service", ["load_library"])
def test_configuration_failures_propagate(acl, setup, service):
    from dataclasses import replace
    def failure(*args, **kwargs):
        raise RuntimeError(service + " failed")
    context = replace(setup.context, **{service: failure})
    with pytest.raises(RuntimeError, match=service + " failed"):
        acl.configure(context)
    assert setup.base.environment == {"existing_env": "yes"}
    assert os.environ["use_mkl"] == "1"


def test_post_process_registers_through_loaded_core(acl, setup):
    from dataclasses import replace
    config = acl.configure(setup.context)
    core = SimpleNamespace(initialize_backend_operators=lambda: setup.calls.append(("init",)))
    context = replace(setup.context.with_config(config), native_core=core)
    acl.post_process(context)
    assert [call[0] for call in setup.calls] == ["load", "init"]
    before = list(setup.calls)
    acl.post_process(setup.context)
    assert setup.calls == before


def test_configuration_never_imports_registration_before_core(acl, setup):
    from dataclasses import replace
    def premature_import(*args, **kwargs):
        raise AssertionError("core symbols are unavailable during configuration")
    config = acl.configure(replace(setup.context, compile_module=premature_import))
    assert all(str(SOURCE.parent / name) in config.extra_core_files
               for name in acl.REGISTRATION_SOURCES)


def test_backend_has_no_mutable_configuration_or_compiler_imports(acl):
    assert not any(name in vars(acl) for name in
                   ("has_acl", "cc_flags", "tikcc_path", "mod", "compiler", "jt", "check"))
    tree = ast.parse(SOURCE.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "jittor.compiler" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "jittor.compiler"
    assert not any(isinstance(node, ast.Global) for node in ast.walk(tree))


def test_provider_source_inventory_is_explicit_and_complete(acl):
    sources = acl.REGISTRATION_SOURCES + acl.CORE_SOURCES
    assert len(sources) == len(set(sources)) == 66
    assert all((SOURCE.parent / name).is_file() for name in sources)
    actual = {str(path.relative_to(SOURCE.parent))
              for path in SOURCE.parent.rglob("*.cc")}
    assert actual == set(sources) | {"src/backend.cc", "src/foreach_coefficients.cc",
                                     "src/workspace.cc"}
    assert "glob" not in vars(acl)


def test_configure_discovers_cann91_devkit_lib64_without_top_level_lib64(
    acl, setup, monkeypatch, tmp_path
):
    toolkit = tmp_path / "cann-9.1.1"
    arch_lib = toolkit / "aarch64-linux" / "lib64"
    arch_lib.mkdir(parents=True)
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", str(toolkit))
    config = acl.configure(setup.context)
    flags = config.cc_flags.split()
    assert f"-L{arch_lib}/" in flags
    assert f"-L{toolkit / 'lib64'}/" not in flags

    runtime_lib = toolkit / "runtime" / "lib64"
    runtime_lib.mkdir(parents=True)
    config_with_runtime = acl.configure(setup.context)
    flags_with_runtime = config_with_runtime.cc_flags.split()
    assert f"-L{arch_lib}/" in flags_with_runtime
    assert f"-L{runtime_lib}/" in flags_with_runtime
    assert flags_with_runtime.index(f"-L{arch_lib}/") < flags_with_runtime.index(f"-L{runtime_lib}/")


def test_configure_preserves_traditional_lib64_and_deduplicates_symlinks(
    acl, setup, monkeypatch, tmp_path
):
    # Empty toolkit falls back to traditional <home>/lib64.
    empty_toolkit = tmp_path / "empty-cann"
    empty_toolkit.mkdir()
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", str(empty_toolkit))
    assert f"-L{empty_toolkit / 'lib64'}/" in acl.configure(setup.context).cc_flags.split()

    # Traditional <home>/lib64 symlinked to <home>/aarch64-linux/lib64 deduplicates.
    symlink_toolkit = tmp_path / "cann-8.x-symlink"
    arch_lib = symlink_toolkit / "aarch64-linux" / "lib64"
    arch_lib.mkdir(parents=True)
    top_lib = symlink_toolkit / "lib64"
    top_lib.symlink_to(arch_lib)
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", str(symlink_toolkit))
    symlink_flags = [f for f in acl.configure(setup.context).cc_flags.split() if f.startswith("-L")]
    assert symlink_flags == [f"-L{top_lib}/"]

    # Distinct <home>/lib64, <home>/x86_64-linux/lib64, and <home>/runtime/lib64 are all emitted.
    multi_toolkit = tmp_path / "cann-multi"
    for rel in ("lib64", "x86_64-linux/lib64", "runtime/lib64"):
        (multi_toolkit / rel).mkdir(parents=True)
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", str(multi_toolkit))
    multi_flags = [f for f in acl.configure(setup.context).cc_flags.split() if f.startswith("-L")]
    assert multi_flags == [
        f"-L{multi_toolkit / 'lib64'}/",
        f"-L{multi_toolkit / 'x86_64-linux/lib64'}/",
        f"-L{multi_toolkit / 'runtime/lib64'}/",
    ]
