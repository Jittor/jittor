#!/usr/bin/env python3
# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Build a slim, relocatable ``jittor-gcc`` wheel from a conda-forge GCC 12 root.

Packages a self-contained Linux host C++ toolchain (``g++``, ``gcc``, ``cc1``,
``cc1plus``, ``as``, ``ld``, ``libstdc++``, ``libgomp``, and a pruned glibc
sysroot) with **zero symlinks** inside the ZIP archive so ``pip`` and ``uv``
install it cleanly into ``site-packages/jittor_gcc/`` without requiring root
access or system ``g++`` / ``libgomp1`` packages.

Example::

    python tools/release/build_gcc_wheel.py \\
        --gcc-root /path/to/conda-gcc12 \\
        --output-dir dist/gcc-wheels \\
        --self-test
"""

from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path
import platform
import re
import stat
import subprocess
import tempfile
import zipfile


def _triplet_for_arch(arch: str) -> str:
    if arch in ("aarch64", "arm64"):
        return "aarch64-conda-linux-gnu"
    return "x86_64-conda-linux-gnu"


def _wheel_platform_tag(arch: str) -> str:
    if arch in ("aarch64", "arm64"):
        return "manylinux_2_17_aarch64"
    return "manylinux_2_17_x86_64"


def detect_gcc_version(gcc_root: Path, triplet: str) -> str:
    """Return the X.Y.Z version reported by ``<triplet>-g++ --version``."""
    exe = gcc_root / "bin" / f"{triplet}-g++"
    out = subprocess.check_output([str(exe), "-dumpfullversion"], text=True).strip()
    if not re.match(r"^\d+\.\d+\.\d+$", out):
        raise RuntimeError(f"Unexpected GCC version from {exe}: {out!r}")
    return out


def _make_wrapper(triplet: str, tool: str) -> bytes:
    """Generate a relocatable POSIX shell wrapper for ``g++`` / ``gcc``."""
    return (
        "#!/bin/sh\n"
        'ROOT="$(cd "$(dirname "$0")/.." && pwd)"\n'
        f'SYSROOT="$ROOT/{triplet}/sysroot"\n'
        "LINKING=1\n"
        'for arg in "$@"; do\n'
        '  case "$arg" in\n'
        "    -c|-E|-S|-M|-MM|-fsyntax-only|--version|-v|-dumpversion|-dumpfullversion|-dumpmachine|-print-*)\n"
        "      LINKING=0\n"
        "      break\n"
        "      ;;\n"
        "  esac\n"
        "done\n"
        'if [ "$LINKING" = "1" ]; then\n'
        f'  exec "$ROOT/bin/{triplet}-{tool}" \\\n'
        '    --sysroot="$SYSROOT" \\\n'
        f'    -B"$ROOT/{triplet}/bin" \\\n'
        '    -B"$ROOT/bin" \\\n'
        '    -B"$SYSROOT/usr/lib64" \\\n'
        f'    -L"$ROOT/{triplet}/lib" \\\n'
        '    -L"$ROOT/lib" \\\n'
        '    -L"$SYSROOT/usr/lib64" \\\n'
        f'    -Wl,-rpath,"$ROOT/{triplet}/lib:$ROOT/lib" \\\n'
        '    "$@"\n'
        "else\n"
        f'  exec "$ROOT/bin/{triplet}-{tool}" \\\n'
        '    --sysroot="$SYSROOT" \\\n'
        f'    -B"$ROOT/{triplet}/bin" \\\n'
        '    -B"$ROOT/bin" \\\n'
        '    "$@"\n'
        "fi\n"
    ).encode("utf-8")


# Runtime shared libraries placed in `<root>/lib/` (stored once by SONAME,
# with tiny GNU ld scripts providing the unversioned `.so` link name).
LIB_SONAME_MAP = (
    ("libgomp.so.1", "libgomp.so"),
    ("libgcc_s.so.1", None),
    ("libatomic.so.1", "libatomic.so"),
)

# Shared libraries placed in `<root>/<triplet>/lib/` so binutils in
# `<triplet>/bin/` (`$ORIGIN/../lib`) find `libzstd.so.1` and `libstdc++.so.6`
# (`$ORIGIN/../../lib`) finds `libgcc_s.so.1` in `<root>/lib/` with zero host
# runtime dependencies.
TRIPLET_LIB_SONAMES = (
    ("libstdc++.so.6", "libstdc++.so"),
    ("libzstd.so.1", None),
)

# Binutils tools placed directly under `<triplet>/bin/` (no symlinks).
BINUTILS_TOOLS = (
    "as",
    "ld",
    "ar",
    "nm",
    "ranlib",
    "objcopy",
    "objdump",
    "strip",
    "addr2line",
    "c++filt",
)

# Top-level compiler drivers kept under `bin/`.
DRIVER_BINARIES = (
    "g++",
    "gcc",
    "cpp",
    "addr2line",
    "c++filt",
)

# Compiler internal executables kept under `libexec/gcc/<triplet>/<ver>/`.
# `lto1` (~34 MB) is omitted because Jittor JIT builds do not enable LTO by
# default and omitting `liblto_plugin.so` makes GCC skip the LTO linker plugin.
LIBEXEC_KEEP = frozenset((
    "cc1",
    "cc1plus",
    "collect2",
    "liblto_plugin.so",
    "lto-wrapper",
))

# Sysroot lib64 SONAME libraries required for linking user-space C/C++/OpenMP.
SYSROOT_LIB64_SONAMES = (
    "ld-linux-x86-64.so.2",
    "ld-linux-aarch64.so.1",
    "libc.so.6",
    "libm.so.6",
    "libmvec.so.1",
    "libpthread.so.0",
    "libdl.so.2",
    "librt.so.1",
    "libutil.so.1",
    "libresolv.so.2",
    "libanl.so.1",
)

# Unversioned sysroot `/usr/lib64/*.so` linker scripts pointing into `/lib64/`.
SYSROOT_USR_LIB64_SCRIPTS = {
    "libpthread.so": "INPUT ( /lib64/libpthread.so.0 )\n",
    "libdl.so": "INPUT ( /lib64/libdl.so.2 )\n",
    "librt.so": "INPUT ( /lib64/librt.so.1 )\n",
    "libmvec.so": "INPUT ( /lib64/libmvec.so.1 )\n",
    "libutil.so": "INPUT ( /lib64/libutil.so.1 )\n",
    "libresolv.so": "INPUT ( /lib64/libresolv.so.2 )\n",
    "libanl.so": "INPUT ( /lib64/libanl.so.1 )\n",
}


def _sanitize_specs(raw: str) -> bytes:
    """Remove any hardcoded build-prefix `-rpath` from conda-forge's GCC specs."""
    cleaned = re.sub(r"%\{!static:-rpath\s+[^}]+\}", "", raw)
    return cleaned.encode("utf-8")


def _file_mode(path: Path) -> int:
    st = path.stat()
    return 0o755 if (st.st_mode & stat.S_IXUSR) else 0o644


def collect_gcc_files(
    gcc_root: Path, arch: str = "x86_64", version: str | None = None
) -> tuple[str, list[tuple[str, Path | bytes, int]]]:
    """Collect a minimal, symlink-free, relocatable GCC tree."""
    gcc_root = gcc_root.resolve()
    triplet = _triplet_for_arch(arch)
    ver = version or detect_gcc_version(gcc_root, triplet)
    entries: list[tuple[str, Path | bytes, int]] = []
    seen: set[str] = set()

    def add(rel: str, payload: Path | bytes, mode: int) -> None:
        if rel in seen:
            return
        seen.add(rel)
        entries.append((rel, payload, mode))

    # 1. Relocatable g++ / gcc shell wrappers + compiler drivers.
    add("bin/g++", _make_wrapper(triplet, "g++"), 0o755)
    add("bin/gcc", _make_wrapper(triplet, "gcc"), 0o755)
    for name in DRIVER_BINARIES:
        src = gcc_root / "bin" / f"{triplet}-{name}"
        if src.exists():
            add(f"bin/{triplet}-{name}", src.resolve(), 0o755)

    # 2. Binutils in `<triplet>/bin/` (dereferenced, no symlinks).
    for name in BINUTILS_TOOLS:
        cand = gcc_root / triplet / "bin" / name
        if not cand.exists():
            cand = gcc_root / "bin" / f"{triplet}-{name}"
        if name == "ld":
            bfd = gcc_root / "bin" / f"{triplet}-ld.bfd"
            if bfd.exists():
                cand = bfd
        if cand.exists():
            add(f"{triplet}/bin/{name}", cand.resolve(), 0o755)

    # 3. `libexec/gcc/<triplet>/<ver>/` (skip cc1obj / cc1objplus).
    libexec_dir = gcc_root / "libexec" / "gcc" / triplet / ver
    if not libexec_dir.is_dir():
        raise FileNotFoundError(f"Missing {libexec_dir}")
    for item in sorted(libexec_dir.iterdir()):
        if item.name in LIBEXEC_KEEP and item.exists():
            add(
                f"libexec/gcc/{triplet}/{ver}/{item.name}",
                item.resolve(),
                0o755,
            )

    # 4. Runtime shared libs in `lib/` and `<triplet>/lib/` (stored once by SONAME).
    lib_dir = gcc_root / "lib"
    triplet_lib_dir = gcc_root / triplet / "lib"
    for soname, unversioned in LIB_SONAME_MAP:
        src = triplet_lib_dir / soname
        if not src.exists():
            src = lib_dir / soname
        if src.exists():
            add(f"lib/{soname}", src.resolve(), 0o755)
            if unversioned:
                add(f"lib/{unversioned}", f"INPUT({soname})\n".encode("utf-8"), 0o644)

    for soname, unversioned in TRIPLET_LIB_SONAMES:
        # Prefer `<triplet>/lib/libstdc++.so.6` (GCC 12's own matching runtime,
        # ~12 MB) over top-level `lib/libstdc++.so.6` (~23 MB newer conda runtime).
        src = triplet_lib_dir / soname
        if not src.exists():
            src = lib_dir / soname
        if src.exists():
            add(f"{triplet}/lib/{soname}", src.resolve(), 0o755)
            if unversioned:
                add(
                    f"{triplet}/lib/{unversioned}",
                    f"INPUT({soname})\n".encode("utf-8"),
                    0o644,
                )

    # `libgcc_s.so` linker script and `libgomp.spec` (lives in `<triplet>/lib/`
    # in conda-forge; mirror into `lib/` and `lib/gcc/<triplet>/<ver>/` so
    # `-fopenmp` always finds it).
    for extra_name in ("libgcc_s.so", "libgomp.spec"):
        src = triplet_lib_dir / extra_name
        if not src.is_file():
            src = lib_dir / extra_name
        if src.is_file():
            data = src.read_bytes()
            add(f"lib/{extra_name}", data, 0o644)
            add(f"{triplet}/lib/{extra_name}", data, 0o644)
            if extra_name == "libgomp.spec":
                add(f"lib/gcc/{triplet}/{ver}/{extra_name}", data, 0o644)

    # 5. `lib/gcc/<triplet>/<ver>/` (headers, crt*.o, libgcc*.a, libsupc++.a,
    #    sanitized specs — skip plugin/, install-tools/, sanitizers, static
    #    libstdc++/libgomp archives, and duplicate `.so` symlinks already in `lib/`).
    gcc_lib_dir = lib_dir / "gcc" / triplet / ver
    if not gcc_lib_dir.is_dir():
        raise FileNotFoundError(f"Missing {gcc_lib_dir}")
    skip_dirs = {"plugin", "install-tools", "finclude"}
    skip_exact = {
        "libstdc++.a",
        "libstdc++fs.a",
        "libgomp.a",
        "libiberty.a",
        "libgcov.a",
    }
    skip_prefixes = (
        "libasan",
        "libtsan",
        "liblsan",
        "libubsan",
        "libitm",
        "libquadmath",
        "libstdc++.so",
        "libgomp.so",
        "libgcc_s.so",
        "libatomic.so",
    )
    for item in sorted(gcc_lib_dir.rglob("*")):
        rel_parts = item.relative_to(gcc_lib_dir).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        if item.is_dir():
            continue
        rel = f"lib/gcc/{triplet}/{ver}/" + item.relative_to(gcc_lib_dir).as_posix()
        if item.name == "specs":
            add(rel, _sanitize_specs(item.read_text(encoding="utf-8")), 0o644)
            continue
        if (
            item.name in skip_exact
            or item.name.endswith(".la")
            or any(item.name.startswith(p) for p in skip_prefixes)
        ):
            continue
        resolved = item.resolve()
        if resolved.is_file():
            add(rel, resolved, _file_mode(resolved))

    # 6. C++ standard library headers (`<triplet>/include/c++/<ver>`).
    cxx_inc = gcc_root / triplet / "include"
    if cxx_inc.is_dir():
        for item in sorted(cxx_inc.rglob("*")):
            if item.is_file():
                rel = f"{triplet}/include/" + item.relative_to(cxx_inc).as_posix()
                add(rel, item.resolve(), 0o644)

    # Also keep `lib/gcc/...` or `<triplet>/lib/libstdc++*` / `ldscripts` if needed.
    ldscripts = gcc_root / triplet / "lib" / "ldscripts"
    if ldscripts.is_dir():
        for item in sorted(ldscripts.iterdir()):
            if item.is_file():
                # Keep only native 64-bit linker scripts to stay compact.
                if arch == "x86_64" and not item.name.startswith("elf_x86_64"):
                    continue
                add(f"{triplet}/lib/ldscripts/{item.name}", item.resolve(), 0o644)

    # 7. Pruned glibc sysroot (`usr/include`, `lib64` SONAMEs, `usr/lib64` CRT/scripts).
    sysroot = gcc_root / triplet / "sysroot"
    sys_inc = sysroot / "usr" / "include"
    if not sys_inc.is_dir():
        raise FileNotFoundError(f"Missing sysroot headers at {sys_inc}")
    for item in sorted(sys_inc.rglob("*")):
        if item.is_file():
            rel = f"{triplet}/sysroot/usr/include/" + item.relative_to(sys_inc).as_posix()
            add(rel, item.resolve(), 0o644)

    sys_lib64 = sysroot / "lib64"
    for soname in SYSROOT_LIB64_SONAMES:
        src = sys_lib64 / soname
        if src.exists():
            add(f"{triplet}/sysroot/lib64/{soname}", src.resolve(), 0o755)

    sys_usr_lib64 = sysroot / "usr" / "lib64"
    for item in sorted(sys_usr_lib64.iterdir()):
        if item.is_dir():
            continue  # Skip locale/ (108 MB), gconv/ (5 MB), audit/
        if item.name in SYSROOT_USR_LIB64_SCRIPTS:
            add(
                f"{triplet}/sysroot/usr/lib64/{item.name}",
                SYSROOT_USR_LIB64_SCRIPTS[item.name].encode("utf-8"),
                0o644,
            )
            continue
        if item.name in ("libc.so", "libm.so") or item.name.endswith((".o", ".a")):
            # Skip huge unused libc.a/libm-2.28.a static archives; keep *_nonshared.a & CRT .o
            if item.name in ("libc.a", "libm.a", "libm-2.28.a", "libpthread.a", "libmvec.a"):
                continue
            resolved = item.resolve()
            if resolved.is_file():
                add(
                    f"{triplet}/sysroot/usr/lib64/{item.name}",
                    resolved,
                    0o644,
                )

    return ver, entries


def _record_entry(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={encoded},{len(data)}"


def _zip_info(arcname: str, mode: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = ((stat.S_IFREG | mode) & 0xFFFF) << 16
    return info


def build_gcc_wheel(
    gcc_root: Path,
    output_dir: Path,
    arch: str = "x86_64",
    version_override: str | None = None,
) -> Path:
    """Build ``jittor_gcc-<ver>-py3-none-<plat>.whl`` into ``output_dir``."""
    version, entries = collect_gcc_files(gcc_root, arch=arch, version=version_override)
    dist_name = "jittor-gcc"
    dist_norm = "jittor_gcc"
    plat_tag = _wheel_platform_tag(arch)
    wheel_path = output_dir / f"{dist_norm}-{version}-py3-none-{plat_tag}.whl"
    dist_info = f"{dist_norm}-{version}.dist-info"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = "\n".join(
        [
            "Metadata-Version: 2.1",
            f"Name: {dist_name}",
            f"Version: {version}",
            f"Summary: Relocatable GCC {version} + glibc sysroot + OpenMP host compiler for Jittor",
            "Requires-Python: >=3.7",
            "License: GPL-3.0-or-later WITH GCC-exception-3.1",
            "",
        ]
    ).encode("utf-8")

    wheel_meta = "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: jittor-build-gcc-wheel",
            "Root-Is-Purelib: false",
            f"Tag: py3-none-{plat_tag}",
            "",
        ]
    ).encode("utf-8")

    init_py = (
        f'"""Relocatable GCC {version} host compiler for Jittor."""\n'
        f'__version__ = "{version}"\n'
    ).encode("utf-8")

    triplet = _triplet_for_arch(arch)
    # Detect the bundled libstdc++ minor version (e.g. 6.0.30 for GCC 12.4)
    # so `_preload.py` only preloads when the host's libstdc++.so.6 is missing
    # or older (never downgrading a newer host libstdc++ on Ubuntu 24.04+).
    bundled_stdcxx_ver = (6, 0, 30)
    raw_stdcxx = (gcc_root / triplet / "lib" / "libstdc++.so.6")
    if not raw_stdcxx.exists():
        raw_stdcxx = gcc_root / "lib" / "libstdc++.so.6"
    if raw_stdcxx.exists():
        m_ver = re.search(r"libstdc\+\+\.so\.(\d+)\.(\d+)\.(\d+)$", raw_stdcxx.resolve().name)
        if m_ver:
            bundled_stdcxx_ver = (int(m_ver.group(1)), int(m_ver.group(2)), int(m_ver.group(3)))

    preload_py = (
        '"""Preload bundled libstdc++.so.6 only when the host copy is missing or older."""\n'
        "import ctypes\n"
        "import os\n"
        "import re\n"
        "import sys\n"
        "\n"
        f"_BUNDLED_VERSION = {bundled_stdcxx_ver!r}\n"
        f"_TRIPLET = {triplet!r}\n"
        "\n"
        "\n"
        "def _parse_version(path):\n"
        "    real = os.path.realpath(path)\n"
        "    match = re.search(r'libstdc\\+\\+\\.so\\.(\\d+)\\.(\\d+)\\.(\\d+)$', os.path.basename(real))\n"
        "    if not match:\n"
        "        return None\n"
        "    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))\n"
        "\n"
        "\n"
        "def _host_libstdcxx_version():\n"
        "    dirs = []\n"
        "    ld_path = os.environ.get('LD_LIBRARY_PATH', '')\n"
        "    if ld_path:\n"
        "        dirs.extend(p for p in ld_path.split(':') if p)\n"
        "    dirs.append(os.path.join(sys.prefix, 'lib'))\n"
        "    dirs.extend([\n"
        "        '/lib/x86_64-linux-gnu',\n"
        "        '/usr/lib/x86_64-linux-gnu',\n"
        "        '/lib/aarch64-linux-gnu',\n"
        "        '/usr/lib/aarch64-linux-gnu',\n"
        "        '/lib64',\n"
        "        '/usr/lib64',\n"
        "        '/lib',\n"
        "        '/usr/lib',\n"
        "    ])\n"
        "    for directory in dirs:\n"
        "        cand = os.path.join(directory, 'libstdc++.so.6')\n"
        "        if os.path.isfile(cand):\n"
        "            ver = _parse_version(cand)\n"
        "            if ver is not None:\n"
        "                return ver\n"
        "    return None\n"
        "\n"
        "\n"
        "def maybe_preload():\n"
        "    if not sys.platform.startswith('linux'):\n"
        "        return\n"
        "    if os.environ.get('JITTOR_GCC_NO_PRELOAD', '').lower() in ('1', 'true', 'yes'):\n"
        "        return\n"
        "    host_ver = _host_libstdcxx_version()\n"
        "    if host_ver is not None and host_ver >= _BUNDLED_VERSION:\n"
        "        return\n"
        "    pkg_dir = os.path.dirname(os.path.abspath(__file__))\n"
        "    bundled = os.path.join(pkg_dir, _TRIPLET, 'lib', 'libstdc++.so.6')\n"
        "    if os.path.isfile(bundled):\n"
        "        try:\n"
        "            ctypes.CDLL(bundled, os.RTLD_NOW | os.RTLD_GLOBAL)\n"
        "        except OSError:\n"
        "            pass\n"
        "\n"
        "\n"
        "maybe_preload()\n"
    ).encode("utf-8")

    pth_bytes = b"import jittor_gcc._preload\n"

    records: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, data in (
            ("jittor_gcc/__init__.py", init_py),
            ("jittor_gcc/_preload.py", preload_py),
            ("jittor_gcc.pth", pth_bytes),
        ):
            zf.writestr(_zip_info(arcname, 0o644), data)
            records.append(_record_entry(arcname, data))

        for rel, payload, mode in entries:
            arcname = f"jittor_gcc/{rel}"
            data = payload if isinstance(payload, bytes) else payload.read_bytes()
            zf.writestr(_zip_info(arcname, mode), data)
            records.append(_record_entry(arcname, data))

        for name, data in (
            (f"{dist_info}/METADATA", metadata),
            (f"{dist_info}/WHEEL", wheel_meta),
        ):
            zf.writestr(_zip_info(name, 0o644), data)
            records.append(_record_entry(name, data))

        record_name = f"{dist_info}/RECORD"
        records.append(f"{record_name},,")
        zf.writestr(_zip_info(record_name, 0o644), ("\n".join(records) + "\n").encode("utf-8"))

    return wheel_path


def self_test_wheel(
    wheel_path: Path,
    nvcc_path: Path | None = None,
    cuda_include: Path | None = None,
) -> None:
    """Extract into an isolated temp dir and verify C++17+OpenMP and optional nvcc compile."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(wheel_path, "r") as zf:
            for info in zf.infolist():
                target = root / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info))
                mode = (info.external_attr >> 16) & 0o777
                if mode:
                    target.chmod(mode)

        gxx = root / "jittor_gcc" / "bin" / "g++"
        ver = subprocess.check_output([str(gxx), "--version"], text=True).splitlines()[0]
        print(f"[self-test] extracted g++: {ver}")

        # 1. Compile & link a C++17 + OpenMP shared library with empty PATH (no system g++).
        cpp_src = root / "omp_probe.cc"
        so_out = root / "omp_probe.so"
        cpp_src.write_text(
            "#include <omp.h>\n"
            "#include <vector>\n"
            "#include <cmath>\n"
            "extern \"C\" double run_sum(int n) {\n"
            "  std::vector<double> v(n, 1.5);\n"
            "  double s = 0.0;\n"
            "  #pragma omp parallel for reduction(+:s)\n"
            "  for (int i = 0; i < n; ++i) s += std::sqrt(v[i]);\n"
            "  return s;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [str(gxx), "-std=c++17", "-O2", "-fPIC", "-shared", "-fopenmp",
             str(cpp_src), "-o", str(so_out)],
            env={"PATH": "/bin"},
            check=True,
        )
        # Load the built .so and call run_sum(100).
        import ctypes
        libgomp = root / "jittor_gcc" / "lib" / "libgomp.so.1"
        ctypes.CDLL(str(libgomp), mode=ctypes.RTLD_GLOBAL)
        lib = ctypes.CDLL(str(so_out))
        lib.run_sum.restype = ctypes.c_double
        val = lib.run_sum(100)
        assert abs(val - 100 * (1.5 ** 0.5)) < 1e-6, val
        print(f"[self-test] C++17+OpenMP .so compiled & executed: run_sum(100)={val:.4f}")

        # 2. Optional: test as nvcc -ccbin host compiler.
        if nvcc_path is not None and cuda_include is not None:
            cu_src = root / "cu_probe.cu"
            cu_obj = root / "cu_probe.o"
            cu_src.write_text(
                "#include <cuda_runtime.h>\n"
                "__global__ void k(float *x) { x[threadIdx.x] += 1.0f; }\n",
                encoding="utf-8",
            )
            subprocess.run(
                [str(nvcc_path), "-c", str(cu_src), "-o", str(cu_obj),
                 f"-I{cuda_include}", f"-ccbin={gxx}"],
                env={"PATH": "/bin"},
                check=True,
            )
            print(f"[self-test] nvcc -ccbin=jittor_gcc compiled {cu_obj.name} ({cu_obj.stat().st_size} bytes)")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gcc-root", required=True, type=Path,
                        help="Path to a conda-forge gxx_linux-64 + sysroot environment.")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Directory where the built wheel is written.")
    parser.add_argument("--arch", default=platform.machine(), choices=("x86_64", "aarch64"))
    parser.add_argument("--version", default=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--nvcc-path", type=Path, default=None)
    parser.add_argument("--cuda-include", type=Path, default=None)
    args = parser.parse_args(argv)

    whl = build_gcc_wheel(args.gcc_root, args.output_dir, arch=args.arch, version_override=args.version)
    print(f"Built wheel: {whl} ({whl.stat().st_size / (1024 * 1024):.1f} MiB)")
    print(f"  sha256: {_sha256_file(whl)}")
    if args.self_test:
        self_test_wheel(whl, nvcc_path=args.nvcc_path, cuda_include=args.cuda_include)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
