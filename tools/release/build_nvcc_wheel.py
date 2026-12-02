#!/usr/bin/env python3
# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Build a slim, relocatable ``jittor-nvcc-cu<MM>`` wheel (and optional tarball).

NVIDIA's CUDA 12 PyPI wheels (`nvidia-cuda-nvcc-cu12`) ship only ``ptxas`` and
NVVM, omitting the ``nvcc`` compiler driver. This script extracts only the
minimal compiler toolchain (~55-75 MB compressed instead of a ~2 GB toolkit)
from an existing CUDA toolkit or conda-forge ``cuda-nvcc`` root and packages it
as a standard PEP 427 wheel installed under ``site-packages/jittor_nvcc/cu<MM>/``.

Example::

    python tools/release/build_nvcc_wheel.py \\
        --cuda-root /path/to/cuda-12.8 \\
        --output-dir dist/nvcc-wheels \\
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
import tarfile
import tempfile
import zipfile


RELOCATABLE_NVCC_PROFILE = """\
TOP              = $(_HERE_)/..

CICC_PATH        = $(TOP)/nvvm/bin
NVVMIR_LIBRARY_DIR = $(TOP)/nvvm/libdevice

LD_LIBRARY_PATH += $(TOP)/lib:
PATH            += $(TOP)/bin:$(CICC_PATH):

INCLUDES        += "-I$(TOP)/include" $(_SPACE_)

LIBRARIES        =+ $(_SPACE_) "-L$(TOP)/lib"

CUDAFE_FLAGS    +=
PTXAS_FLAGS     +=
"""

# Minimal binaries required for nvcc host/device compilation and device linking.
REQUIRED_BINARIES = (
    "nvcc",
    "cudafe++",
    "fatbinary",
    "nvlink",
    "ptxas",
    "bin2c",
)
OPTIONAL_BINARIES = (
    "__nvcc_device_query",
)
REQUIRED_BIN_CRT_FILES = (
    "link.stub",
    "prelink.stub",
)


def detect_nvcc_version(nvcc_exe: Path) -> str:
    """Parse the full X.Y.Z release version from ``nvcc --version``."""
    out = subprocess.check_output(
        [str(nvcc_exe), "--version"], stderr=subprocess.STDOUT, text=True
    )
    match = re.search(r"\bV(\d+\.\d+\.\d+)\b", out)
    if not match:
        raise RuntimeError(f"Could not parse nvcc version from:\n{out}")
    return match.group(1)


def _target_arch_dir(arch: str) -> str:
    if arch in ("aarch64", "arm64"):
        return "sbsa-linux"
    return "x86_64-linux"


def _wheel_platform_tag(arch: str) -> str:
    if arch in ("aarch64", "arm64"):
        return "manylinux_2_17_aarch64"
    return "manylinux_2_17_x86_64"


def _find_first_existing(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Missing {label}; searched: {tried}")


def collect_nvcc_files(
    cuda_root: Path, arch: str = "x86_64"
) -> list[tuple[str, Path | bytes, int]]:
    """Collect minimal compiler files relative to the package's cu<MM> root.

    Returns ``[(relative_posix_path, source_path_or_bytes, unix_mode), ...]``.
    """
    cuda_root = cuda_root.resolve()
    target_dir = cuda_root / "targets" / _target_arch_dir(arch)
    entries: list[tuple[str, Path | bytes, int]] = []

    bin_dir = cuda_root / "bin"
    for name in REQUIRED_BINARIES:
        src = _find_first_existing([bin_dir / name], f"bin/{name}")
        entries.append((f"bin/{name}", src.resolve(), 0o755))
    for name in OPTIONAL_BINARIES:
        src = bin_dir / name
        if src.is_file():
            entries.append((f"bin/{name}", src.resolve(), 0o755))
    for name in REQUIRED_BIN_CRT_FILES:
        src = _find_first_existing([bin_dir / "crt" / name], f"bin/crt/{name}")
        entries.append((f"bin/crt/{name}", src.resolve(), 0o644))

    # Relocatable nvcc.profile pointing strictly to $(_HERE_)/..
    entries.append(
        ("bin/nvcc.profile", RELOCATABLE_NVCC_PROFILE.encode("utf-8"), 0o644)
    )

    # NVVM compiler (cicc) and libdevice bitcode.
    cicc = _find_first_existing(
        [cuda_root / "nvvm" / "bin" / "cicc", target_dir / "nvvm" / "bin" / "cicc"],
        "nvvm/bin/cicc",
    )
    entries.append(("nvvm/bin/cicc", cicc.resolve(), 0o755))

    libdevice_dir = _find_first_existing(
        [cuda_root / "nvvm" / "libdevice", target_dir / "nvvm" / "libdevice"],
        "nvvm/libdevice",
    )
    libdevice_files = sorted(libdevice_dir.glob("libdevice*.bc"))
    if not libdevice_files:
        raise FileNotFoundError(f"No libdevice*.bc found in {libdevice_dir}")
    for bc in libdevice_files:
        entries.append((f"nvvm/libdevice/{bc.name}", bc.resolve(), 0o644))

    # Compiler-owned CRT headers + fatbinary_section.h (not shipped by
    # nvidia-cuda-runtime-cu12).
    crt_include = _find_first_existing(
        [target_dir / "include" / "crt", cuda_root / "include" / "crt"],
        "include/crt",
    )
    for item in sorted(crt_include.rglob("*")):
        if item.is_file():
            rel = item.relative_to(crt_include).as_posix()
            entries.append((f"include/crt/{rel}", item.resolve(), 0o644))

    fatbin_hdr = None
    for cand in (
        target_dir / "include" / "fatbinary_section.h",
        cuda_root / "include" / "fatbinary_section.h",
    ):
        if cand.is_file():
            fatbin_hdr = cand.resolve()
            break
    if fatbin_hdr is not None:
        entries.append(("include/fatbinary_section.h", fatbin_hdr, 0o644))

    # Device runtime static archive for device linking (`-dc` / `nvlink`).
    cudadevrt = _find_first_existing(
        [
            target_dir / "lib" / "libcudadevrt.a",
            cuda_root / "lib64" / "libcudadevrt.a",
            cuda_root / "lib" / "libcudadevrt.a",
        ],
        "lib/libcudadevrt.a",
    )
    entries.append(("lib/libcudadevrt.a", cudadevrt.resolve(), 0o644))

    return entries


def _record_entry(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={encoded},{len(data)}"


def _zip_info(arcname: str, mode: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = ((stat.S_IFREG | mode) & 0xFFFF) << 16
    return info


def build_nvcc_wheel(
    cuda_root: Path,
    output_dir: Path,
    arch: str = "x86_64",
    version_override: str | None = None,
    also_tarball: bool = False,
) -> tuple[Path, Path | None]:
    """Build ``jittor_nvcc_cu<MM>-<ver>-py3-none-<plat>.whl`` into ``output_dir``."""
    nvcc_exe = cuda_root / "bin" / "nvcc"
    version = version_override or detect_nvcc_version(nvcc_exe)
    parts = version.split(".")
    if len(parts) < 2:
        raise ValueError(f"Invalid nvcc version: {version}")
    major, minor = int(parts[0]), int(parts[1])
    tag_short = f"cu{major}{minor}"
    dist_name = f"jittor-nvcc-{tag_short}"
    dist_norm = dist_name.replace("-", "_")
    plat_tag = _wheel_platform_tag(arch)
    wheel_filename = f"{dist_norm}-{version}-py3-none-{plat_tag}.whl"
    dist_info = f"{dist_norm}-{version}.dist-info"
    pkg_prefix = f"jittor_nvcc/{tag_short}"

    entries = collect_nvcc_files(cuda_root, arch=arch)
    output_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = output_dir / wheel_filename

    metadata_text = "\n".join(
        [
            "Metadata-Version: 2.1",
            f"Name: {dist_name}",
            f"Version: {version}",
            f"Summary: Minimal relocatable NVIDIA nvcc {major}.{minor} compiler toolchain for Jittor",
            "Requires-Python: >=3.7",
            "License: NVIDIA CUDA Toolkit EULA",
            "",
        ]
    ).encode("utf-8")

    wheel_text = "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: jittor-build-nvcc-wheel",
            "Root-Is-Purelib: false",
            f"Tag: py3-none-{plat_tag}",
            "",
        ]
    ).encode("utf-8")

    init_text = (
        f'"""Relocatable nvcc {version} toolchain for Jittor."""\n'
        f'__version__ = "{version}"\n'
    ).encode("utf-8")

    records: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, payload, mode in [
            ("jittor_nvcc/__init__.py", init_text, 0o644),
            (f"{pkg_prefix}/__init__.py", init_text, 0o644),
        ]:
            zf.writestr(_zip_info(arcname, mode), payload)
            records.append(_record_entry(arcname, payload))

        for rel, src_or_bytes, mode in entries:
            arcname = f"{pkg_prefix}/{rel}"
            data = src_or_bytes if isinstance(src_or_bytes, bytes) else src_or_bytes.read_bytes()
            zf.writestr(_zip_info(arcname, mode), data)
            records.append(_record_entry(arcname, data))

        for name, data in (
            (f"{dist_info}/METADATA", metadata_text),
            (f"{dist_info}/WHEEL", wheel_text),
        ):
            zf.writestr(_zip_info(name, 0o644), data)
            records.append(_record_entry(name, data))

        record_name = f"{dist_info}/RECORD"
        records.append(f"{record_name},,")
        zf.writestr(_zip_info(record_name, 0o644), ("\n".join(records) + "\n").encode("utf-8"))

    tar_path: Path | None = None
    if also_tarball:
        tar_name = f"jtnvcc_{version}_linux_{arch}.tar.xz"
        tar_path = output_dir / tar_name
        tar_root = f"cu{major}.{minor}"
        with tarfile.open(tar_path, "w:xz") as tf:
            for rel, src_or_bytes, mode in entries:
                arcname = f"{tar_root}/{rel}"
                if isinstance(src_or_bytes, bytes):
                    import io

                    ti = tarfile.TarInfo(arcname)
                    ti.size = len(src_or_bytes)
                    ti.mode = mode
                    tf.addfile(ti, io.BytesIO(src_or_bytes))
                else:
                    ti = tf.gettarinfo(str(src_or_bytes), arcname=arcname)
                    ti.mode = mode
                    with open(src_or_bytes, "rb") as fh:
                        tf.addfile(ti, fh)

    return wheel_path, tar_path


def self_test_wheel(
    wheel_path: Path, runtime_include: Path | None = None, cc_path: str = "g++"
) -> None:
    """Extract the wheel into a fresh temp dir and verify nvcc compiles a kernel."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(wheel_path, "r") as zf:
            for info in zf.infolist():
                target = tmp_path / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info))
                mode = (info.external_attr >> 16) & 0o777
                if mode:
                    target.chmod(mode)

        nvcc_matches = list(tmp_path.glob("jittor_nvcc/cu*/bin/nvcc"))
        if len(nvcc_matches) != 1:
            raise RuntimeError(f"Expected 1 nvcc in wheel, found: {nvcc_matches}")
        nvcc = nvcc_matches[0]
        version = detect_nvcc_version(nvcc)
        print(f"[self-test] extracted nvcc {version} at {nvcc}")

        if runtime_include is not None:
            src = tmp_path / "probe.cu"
            obj = tmp_path / "probe.o"
            src.write_text(
                "#include <cuda_runtime.h>\n"
                "__global__ void k(float *x) { x[threadIdx.x] += 1.0f; }\n",
                encoding="utf-8",
            )
            cmd = [
                str(nvcc),
                "-c",
                str(src),
                "-o",
                str(obj),
                f"-I{runtime_include}",
                f"-ccbin={cc_path}",
            ]
            subprocess.run(cmd, check=True)
            print(f"[self-test] compiled {src.name} -> {obj.name} ({obj.stat().st_size} bytes)")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda-root", required=True, type=Path,
        help="Path to a CUDA toolkit or conda-forge cuda-nvcc root (containing bin/nvcc).",
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path,
        help="Directory where the built wheel (and optional tarball) is written.",
    )
    parser.add_argument(
        "--arch", default=platform.machine(), choices=("x86_64", "aarch64"),
        help="Target Linux architecture (default: host machine).",
    )
    parser.add_argument(
        "--version", default=None,
        help="Override detected nvcc X.Y.Z version.",
    )
    parser.add_argument(
        "--also-tarball", action="store_true",
        help="Also emit a slim jtnvcc_<ver>_linux_<arch>.tar.xz archive.",
    )
    parser.add_argument(
        "--self-test", action="store_true",
        help="Extract the built wheel and verify nvcc --version (and compile a kernel if --runtime-include is given).",
    )
    parser.add_argument(
        "--runtime-include", type=Path, default=None,
        help="CUDA runtime include dir (e.g. nvidia/cuda_runtime/include) for --self-test kernel compile.",
    )
    args = parser.parse_args(argv)

    wheel_path, tar_path = build_nvcc_wheel(
        args.cuda_root,
        args.output_dir,
        arch=args.arch,
        version_override=args.version,
        also_tarball=args.also_tarball,
    )
    print(f"Built wheel: {wheel_path} ({wheel_path.stat().st_size / (1024 * 1024):.1f} MiB)")
    print(f"  sha256: {_sha256_file(wheel_path)}")
    if tar_path is not None:
        print(f"Built tarball: {tar_path} ({tar_path.stat().st_size / (1024 * 1024):.1f} MiB)")
        print(f"  sha256: {_sha256_file(tar_path)}")

    if args.self_test:
        rt_inc = args.runtime_include
        if rt_inc is None:
            for cand in (
                args.cuda_root / "targets" / _target_arch_dir(args.arch) / "include",
                args.cuda_root / "include",
            ):
                if (cand / "cuda_runtime.h").is_file():
                    rt_inc = cand
                    break
        self_test_wheel(wheel_path, runtime_include=rt_inc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
