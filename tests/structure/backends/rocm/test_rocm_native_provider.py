"""Contracts for the source-owned ROCm provider."""

import ast
import importlib.util
import os
from pathlib import Path
import shlex
from types import SimpleNamespace

import pytest

from jittor_utils.build_config import BuildConfig, BuildContext, BuildSource


ROOT = Path(__file__).resolve().parents[4]
PROVIDER = ROOT / "backends" / "rocm" / "__init__.py"


def test_legacy_entrypoint_is_only_a_compatibility_forwarder():
    source = (ROOT / "backends/rocm/__init__.py").read_text()
    tree = ast.parse(source)
    assert "rocm_cache" not in source
    assert "transform_sources" not in source
    assert "process_rocm" not in source
    assert not any(isinstance(node, (ast.Import, ast.ImportFrom)) and
                   any((alias.name or "").startswith("jittor_utils")
                       for alias in node.names) for node in ast.walk(tree))


@pytest.mark.parametrize("library_dir", ["lib", "lib64", "hip/lib", "hip/lib64"])
@pytest.mark.parametrize("major", [6, 7])
def test_native_provider_returns_build_config_without_transform(tmp_path, monkeypatch, library_dir, major):
    sdk = tmp_path / "rocm"
    (sdk / "include/hip").mkdir(parents=True)
    (sdk / "include/hip/hip_version.h").write_text(
        f"#define HIP_VERSION_MAJOR {major}\n#define HIP_VERSION_MINOR 3\n"
        "#define HIP_VERSION_PATCH 12345\n")
    hipcc = sdk / "bin" / "hipcc"
    hipcc.parent.mkdir()
    hipcc.write_text("#!/bin/sh\nexit 0\n")
    hipcc.chmod(0o755)
    (sdk / library_dir).mkdir(parents=True)
    (sdk / library_dir / "libamdhip64.so").touch()
    monkeypatch.setenv("ROCM_HOME", str(sdk))
    monkeypatch.setenv("hipcc_path", str(hipcc))

    spec = importlib.util.spec_from_file_location("rocm_native_provider", PROVIDER)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)

    config = BuildConfig(cc_flags=" -std=c++14 ", jittor_path=str(ROOT / "python/jittor"),
                         backend_link_flags=" -lretained ")
    context = BuildContext(config=config, compile_module=lambda *args: None)
    result = provider.configure(context)
    assert result.backend == "rocm"
    assert result.has_rocm and result.has_accelerator
    assert result.resources["hip_version"] == f"{major}.3.12345"
    assert result.nvcc_path == result.hipcc_path == str(hipcc)
    expected_std = "-std=c++17" if major >= 7 else "-std=c++14"
    for flags in (result.cc_flags, result.nvcc_flags, result.backend_sources[0].flags):
        assert [f for f in shlex.split(flags) if f.startswith("-std=")][-1] == expected_std
    assert result.kernel_language == "hip"
    assert "-D__HIP_PLATFORM_AMD__" in shlex.split(result.cc_flags)
    assert "-D__HIP_PLATFORM_AMD__" in shlex.split(result.kernel_compile_flags)
    assert "--gpu-max-threads-per-block=1024" in shlex.split(result.kernel_compile_flags)
    assert len(result.backend_sources) == 2
    driver, clip = result.backend_sources
    assert all(isinstance(source, BuildSource) and source.language == "hip"
               for source in (driver, clip))
    assert driver.path.endswith("backends/rocm/runtime/driver.cc")
    assert clip.path.endswith("backends/rocm/ops/multi_tensor_clip.cu")
    assert "-fgpu-default-stream=per-thread" in shlex.split(clip.flags)
    assert result.backend_op_roots == (str(ROOT / "backends/rocm/ops"),)
    assert "-lamdhip64" in shlex.split(result.backend_link_flags)
    assert "-lretained" in shlex.split(result.backend_link_flags)
    assert "-Wl,-rpath," + str(sdk / library_dir) in shlex.split(result.backend_link_flags)
    assert "rocm_converter" not in result.resources


def test_runtime_dependency_is_required_and_paths_are_quoted(tmp_path):
    spec = importlib.util.spec_from_file_location("rocm_runtime_dependency", PROVIDER)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)
    sdk = tmp_path / "ROCm SDK"
    with pytest.raises(RuntimeError, match="runtime library libamdhip64.so"):
        provider._runtime_link_flags(str(sdk))
    (sdk / "lib64").mkdir(parents=True)
    (sdk / "lib64/libamdhip64.so").touch()
    flags = shlex.split(provider._runtime_link_flags(str(sdk)))
    assert "-L" + str(sdk / "lib64") in flags
    assert "-Wl,-rpath," + str(sdk / "lib64") in flags
    assert "-lamdhip64" in flags


def test_hip_version_requires_complete_unambiguous_sdk_metadata(tmp_path):
    spec = importlib.util.spec_from_file_location("rocm_sdk_version", PROVIDER)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)
    with pytest.raises(RuntimeError, match="HIP version header is missing"):
        provider._hip_sdk_version(tmp_path)
    header = tmp_path / "include/hip/hip_version.h"
    header.parent.mkdir(parents=True)
    header.write_text("#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 1\n")
    with pytest.raises(RuntimeError, match="numeric HIP_VERSION_PATCH"):
        provider._hip_sdk_version(tmp_path)
    header.write_text(header.read_text() + "#define HIP_VERSION_PATCH unknown\n")
    with pytest.raises(RuntimeError, match="numeric HIP_VERSION_PATCH"):
        provider._hip_sdk_version(tmp_path)
    header.write_text("#define HIP_VERSION_MAJOR 7 // major\n"
                      "#define HIP_VERSION_MINOR 1\n#define HIP_VERSION_PATCH 12\n")
    assert provider._hip_sdk_version(tmp_path) == "7.1.12"
    header.write_text(header.read_text() + "#define HIP_VERSION_PATCH 13\n")
    with pytest.raises(RuntimeError, match="one numeric HIP_VERSION_PATCH"):
        provider._hip_sdk_version(tmp_path)


@pytest.mark.parametrize("flags,expected", [
    ("-O2", "-std=c++17"),
    ("-std=c++14 -std=c++20", "-std=c++20"),
    ("-std=gnu++11", "-std=gnu++17"),
    ("-std=c++20 -std=c++14", "-std=c++17"),
    ("-std=c++1z", "-std=c++1z"),
])
def test_cxx17_minimum_preserves_effective_newer_standard(flags, expected):
    spec = importlib.util.spec_from_file_location("rocm_cxx_version", PROVIDER)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)
    result = provider._cxx17_minimum(flags)
    assert shlex.split(result)[-1] == expected


@pytest.mark.parametrize("is_galaxy", [False, True])
def test_pre_load_core_loads_only_hygon_runtime(tmp_path, is_galaxy):
    spec = importlib.util.spec_from_file_location("rocm_runtime_pre_load", PROVIDER)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    runtime = lib_dir / "libamdhip64.so"
    target = lib_dir / ("libgalaxyhip.so.5" if is_galaxy else "libamdhip64.so.6")
    target.touch()
    runtime.symlink_to(target.name)
    calls = []
    context = BuildContext(config=BuildConfig(resources={"rocm_home": str(tmp_path)}),
                           compile_module=lambda *args: None,
                           load_library=lambda *args: calls.append(args))
    provider.pre_load_core(context)
    assert calls == ([(str(runtime), os.RTLD_NOW | os.RTLD_GLOBAL)] if is_galaxy else [])


def test_native_library_provider_rejects_unimplemented_miopen_and_rccl(tmp_path):
    path = ROOT / "backends/rocm/build.py"
    spec = importlib.util.spec_from_file_location("rocm_native_build", path)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)

    for name in ("MIOpen", "rccl"):
        with pytest.raises(NotImplementedError, match="no native ROCm library provider"):
            build.library_build(tmp_path, ROOT / "backends/rocm", name)


def test_rocm_offload_arch_override_and_flags(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("rocm_offload_arch", PROVIDER)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)

    monkeypatch.setenv("JT_ROCM_ARCH", "gfx928, gfx928;gfx90a")
    archs = provider._detect_rocm_archs(str(tmp_path))
    assert archs == ("gfx928", "gfx90a")
    assert shlex.split(provider._rocm_offload_arch_flags(archs)) == [
        "--offload-arch=gfx928", "--offload-arch=gfx90a",
    ]

    monkeypatch.setenv("JT_ROCM_ARCH", "all")
    assert provider._detect_rocm_archs(str(tmp_path)) == ()
    assert provider._rocm_offload_arch_flags(()) == ""
