"""Verify AscendC toolchain link-directory discovery across CANN layouts."""

import os
from pathlib import Path
import shlex
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "backends/acl/src/acl_fused_ascendc.cc"


@pytest.fixture(scope="module")
def link_probe(tmp_path_factory):
    text = SOURCE.read_text(encoding="utf-8")

    def section(start: str, end: str) -> str:
        i = text.index(start)
        j = text.index(end, i)
        return text[i:j]

    cpp_source = (
        "#include <iostream>\n"
        "#include <string>\n"
        "#include <unistd.h>\n"
        "using std::string;\n"
        + section("bool dir_exists(const string &p)", "string ascend_home()")
        + section("string find_devkit(const string &home)", "int vector_cores()")
        + r"""
int main(int argc, char **argv) {
    string home = argv[1];
    string devkit = argc > 2 ? string(argv[2]) : find_devkit(home);
    std::cout << devkit << std::endl << acl_link_flags(home, devkit) << std::endl;
    return 0;
}
"""
    )
    tmp = tmp_path_factory.mktemp("acl_link_probe")
    cpp = tmp / "probe.cc"
    binary = tmp / "probe"
    cpp.write_text(cpp_source, encoding="utf-8")
    subprocess.run(
        [*shlex.split(os.environ.get("CXX", "g++")), "-std=c++17", "-Wall", "-Wextra", "-Werror",
         str(cpp), "-o", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    return binary


def _probe(binary: Path, home: Path, devkit: str | None = None) -> tuple[str, str]:
    cmd = [str(binary), str(home)]
    if devkit is not None:
        cmd.append(devkit)
    out = subprocess.check_output(cmd, text=True).splitlines()
    return out[0], out[1]


def test_cann91_top_level_root_links_devkit_lib64_without_top_level_lib64(link_probe, tmp_path):
    home = tmp_path / "cann-9.1.1"
    devkit = home / "aarch64-linux"
    (devkit / "data" / "platform_config").mkdir(parents=True)
    (devkit / "lib64").mkdir(parents=True)

    found_devkit, flags = _probe(link_probe, home)
    assert found_devkit == str(devkit)
    assert flags == f' -L"{devkit}/lib64" -lascendcl -lruntime'

    (home / "runtime" / "lib64").mkdir(parents=True)
    _, flags_rt = _probe(link_probe, home)
    assert flags_rt == f' -L"{devkit}/lib64" -L"{home}/runtime/lib64" -lascendcl -lruntime'


def test_traditional_cann_layout_and_direct_devkit_root(link_probe, tmp_path):
    # Traditional layout with both <devkit>/lib64 and <home>/lib64.
    home = tmp_path / "cann-8.x"
    devkit = home / "aarch64-linux"
    (devkit / "data" / "platform_config").mkdir(parents=True)
    (devkit / "lib64").mkdir(parents=True)
    (home / "lib64").mkdir(parents=True)
    found_devkit, flags = _probe(link_probe, home)
    assert found_devkit == str(devkit)
    assert flags == f' -L"{devkit}/lib64" -L"{home}/lib64" -lascendcl -lruntime'

    # Traditional layout with only <home>/lib64 (no <devkit>/lib64).
    home_only = tmp_path / "cann-home-only"
    devkit_only = home_only / "x86_64-linux"
    (devkit_only / "data" / "platform_config").mkdir(parents=True)
    (home_only / "lib64").mkdir(parents=True)
    found_devkit_only, flags_only = _probe(link_probe, home_only)
    assert found_devkit_only == str(devkit_only)
    assert flags_only == f' -L"{home_only}/lib64" -lascendcl -lruntime'

    # ASCEND_TOOLKIT_HOME pointing directly at devkit (devkit == home) must not duplicate -L.
    found_direct, flags_direct = _probe(link_probe, devkit)
    assert found_direct == str(devkit)
    assert flags_direct == f' -L"{devkit}/lib64" -lascendcl -lruntime'


def test_acl_link_flags_falls_back_to_home_lib64_when_none_exist(link_probe, tmp_path):
    home = tmp_path / "empty-cann"
    devkit = home / "aarch64-linux"
    (devkit / "data" / "platform_config").mkdir(parents=True)
    found_devkit, flags = _probe(link_probe, home)
    assert found_devkit == str(devkit)
    assert flags == f' -L"{home}/lib64" -lascendcl -lruntime'


def test_both_ascendc_toolchains_use_acl_link_flags():
    text = SOURCE.read_text(encoding="utf-8")
    vec_tc = text[text.index("const Toolchain &toolchain()") : text.index("const Toolchain &mix_toolchain()")]
    mix_tc = text[text.index("const Toolchain &mix_toolchain()") : text.index("// ---- compiled kernel cache")]
    assert "out.link = acl_link_flags(home, devkit);" in vec_tc
    assert "out.link = acl_link_flags(home, devkit);" in mix_tc
    assert 'home + "/lib64"' not in vec_tc
    assert 'home + "/lib64"' not in mix_tc
