"""Reproducible deployment of the jittor torch-shim into a python environment.

Installs the shim so that `import torch` (and torchvision/torchaudio/torchdata)
resolve to jittor, letting torch-targeted libraries (transformers, diffusers,
LlamaFactory, ...) run unmodified. Replaces the error-prone manual `cp` documented
in README.md with a single command:

    jittor-torch-shim                              # deploy into the active env
    jittor-torch-shim --check                      # verify what's deployed
    jittor-torch-shim --target /path/to/site-packages

It copies:
  - resources/torch/__init__.py             -> <site-packages>/torch/__init__.py
  - resources/stubs/<pkg>/**/*.py           -> <site-packages>/<pkg>/**/*.py
  - resources/torch_dist_info/*             -> <site-packages>/torch-<ver>.dist-info/*
  - resources/flash_attn_dist_info/*         -> <site-packages>/flash_attn-<ver>.dist-info/*

Idempotent and safe to re-run after editing the packaged resources.
"""
import csv
import hashlib
import json
import os
import sys
import shutil
import sysconfig
import tempfile

try:
    from .preflight import resources_root
except ImportError:  # filesystem-only tests load this leaf without its package
    from pathlib import Path

    def resources_root():
        return Path(__file__).resolve().parent / "resources"


def _default_site_packages():
    sp = sysconfig.get_paths().get("purelib")
    if sp and os.path.isdir(sp):
        return sp
    # fall back to the first site-packages on sys.path
    for p in sys.path:
        if p.endswith("site-packages") and os.path.isdir(p):
            return p
    raise RuntimeError("could not locate site-packages; pass --target")


def _version(resource_root=None):
    root = os.fspath(resource_root or resources_root())
    meta = os.path.join(root, "torch_dist_info", "METADATA")
    return _metadata_version(meta, "torch metadata")


def _metadata_version(meta, label):
    _required_source_file(meta, label)
    with open(meta, encoding="utf-8") as meta_file:
        for line in meta_file:
            if line.lower().startswith("version:"):
                version = line.split(":", 1)[1].strip()
                if version:
                    return version
    raise RuntimeError("%s has no Version field: %s" % (label, meta))


def _normalise_target(target):
    return os.path.realpath(os.path.expanduser(os.fspath(target)))


def _safe_component(component, label):
    component = os.fspath(component)
    if (
        not isinstance(component, str)
        or not component
        or component in (os.curdir, os.pardir)
        or os.path.splitdrive(component)[0]
        or os.path.basename(component) != component
        or os.path.sep in component
        or (os.path.altsep and os.path.altsep in component)
    ):
        raise RuntimeError("unsafe %s path component: %r" % (label, component))
    return component


def _required_source_file(path, label):
    if os.path.islink(path) or not os.path.isfile(path):
        raise RuntimeError("missing or unsafe %s: %s" % (label, path))
    return path


def _destination(target, *parts):
    target = _normalise_target(target)
    safe_parts = [_safe_component(part, "deployment") for part in parts]
    destination = os.path.abspath(os.path.join(target, *safe_parts))
    try:
        inside_target = os.path.commonpath((target, destination)) == target
    except ValueError:
        inside_target = False
    if not inside_target:
        raise RuntimeError("deployment path escapes target: %s" % destination)
    return destination


#: Stub packages that alter upstream framework auto-detection (for example,
#: Transformers/Accelerate switch into XLA mode whenever ``torch_xla`` is
#: importable unless ``USE_TORCH_XLA=0`` is set). Keep them opt-in via
#: ``jittor-torch-shim --with-xla`` / ``deploy(..., include_xla=True)``.
OPTIONAL_STUBS = frozenset(("torch_xla",))


def _stub_python_files(stubs, include_optional=()):
    """Yield stub Python files and their paths relative to ``stubs``."""
    if os.path.islink(stubs) or not os.path.isdir(stubs):
        raise RuntimeError("missing or unsafe stubs directory: %s" % stubs)
    enabled_optional = frozenset(include_optional)
    package_count = 0
    for package in sorted(os.listdir(stubs)):
        package_root = os.path.join(stubs, package)
        if os.path.islink(package_root):
            raise RuntimeError("stub source directory is a symlink: %s" % package_root)
        if not os.path.isdir(package_root):
            continue
        if package == "__pycache__":
            continue
        if package in OPTIONAL_STUBS and package not in enabled_optional:
            continue
        package_init = os.path.join(package_root, "__init__.py")
        if not os.path.isfile(package_init):
            raise RuntimeError(
                "stub package directory is missing __init__.py: %s" % package_root
            )
        _required_source_file(package_init, "stub package initializer")
        package_count += 1
        _safe_component(package, "stub")
        for root, dirs, files in os.walk(
            package_root, topdown=True, followlinks=False
        ):
            dirs.sort()
            files.sort()
            for dirname in dirs:
                path = os.path.join(root, dirname)
                if os.path.islink(path):
                    raise RuntimeError("stub source directory is a symlink: %s" % path)
            for filename in files:
                if not filename.endswith(".py"):
                    continue
                source = os.path.join(root, filename)
                if os.path.islink(source) or not os.path.isfile(source):
                    raise RuntimeError("stub source is not a regular file: %s" % source)
                relative = os.path.relpath(source, stubs)
                parts = relative.split(os.path.sep)
                for part in parts:
                    _safe_component(part, "stub")
                yield source, parts
    if package_count == 0:
        raise RuntimeError("stubs directory contains no Python packages: %s" % stubs)


def _plan(target, resource_root=None, include_xla=False):
    """Return list of (src, dst) copy operations."""
    target = _normalise_target(target)
    root = os.fspath(resource_root or resources_root())
    torch_init = _required_source_file(
        os.path.join(root, "torch", "__init__.py"), "torch shim"
    )
    ops = [(
        torch_init,
        _destination(target, "torch", "__init__.py"),
    )]
    stubs = os.path.join(root, "stubs")
    include_optional = ("torch_xla",) if include_xla else ()
    for source, parts in _stub_python_files(stubs, include_optional=include_optional):
        ops.append((source, _destination(target, *parts)))
    meta = _required_source_file(
        os.path.join(root, "torch_dist_info", "METADATA"), "torch metadata"
    )
    version_dir = "torch-%s.dist-info" % _safe_component(
        _version(root), "version"
    )
    ops.append((meta, _destination(target, version_dir, "METADATA")))
    # `importlib.metadata.packages_distributions()` reads `top_level.txt` (or a
    # RECORD) to map an import name back to its distribution. Without it the
    # deployed `torch` distribution is invisible and the mapping falls to
    # `jittor-compat`, whose own version is Jittor's: Transformers then reads
    # `torch` as 1.3.x, decides PyTorch < 2.5, and disables its model code.
    top_level = _required_source_file(
        os.path.join(root, "torch_dist_info", "top_level.txt"),
        "torch top-level metadata",
    )
    ops.append((
        top_level,
        _destination(target, version_dir, "top_level.txt"),
    ))
    flash_root = os.path.join(root, "flash_attn_dist_info")
    flash_meta = _required_source_file(
        os.path.join(flash_root, "METADATA"), "flash-attn metadata")
    flash_top_level = _required_source_file(
        os.path.join(flash_root, "top_level.txt"),
        "flash-attn top-level metadata",
    )
    flash_version_dir = "flash_attn-%s.dist-info" % _safe_component(
        _metadata_version(flash_meta, "flash-attn metadata"), "version"
    )
    ops.append((
        flash_meta,
        _destination(target, flash_version_dir, "METADATA"),
    ))
    ops.append((
        flash_top_level,
        _destination(target, flash_version_dir, "top_level.txt"),
    ))
    tv_root = os.path.join(root, "torchvision_dist_info")
    tv_meta = _required_source_file(
        os.path.join(tv_root, "METADATA"), "torchvision metadata")
    tv_top_level = _required_source_file(
        os.path.join(tv_root, "top_level.txt"),
        "torchvision top-level metadata",
    )
    tv_version_dir = "torchvision-%s.dist-info" % _safe_component(
        _metadata_version(tv_meta, "torchvision metadata"), "version"
    )
    ops.append((
        tv_meta,
        _destination(target, tv_version_dir, "METADATA"),
    ))
    ops.append((
        tv_top_level,
        _destination(target, tv_version_dir, "top_level.txt"),
    ))
    tc_root = os.path.join(root, "torchcodec_dist_info")
    tc_meta = _required_source_file(
        os.path.join(tc_root, "METADATA"), "torchcodec metadata")
    tc_top_level = _required_source_file(
        os.path.join(tc_root, "top_level.txt"),
        "torchcodec top-level metadata",
    )
    tc_version_dir = "torchcodec-%s.dist-info" % _safe_component(
        _metadata_version(tc_meta, "torchcodec metadata"), "version"
    )
    ops.append((
        tc_meta,
        _destination(target, tc_version_dir, "METADATA"),
    ))
    ops.append((
        tc_top_level,
        _destination(target, tc_version_dir, "top_level.txt"),
    ))

    destinations = [destination for _source, destination in ops]
    if len(destinations) != len(set(destinations)):
        raise RuntimeError("torch-shim deployment plan has duplicate destinations")
    return ops


def _unsafe_path(target, destination):
    """Return an existing path component that makes a destination unsafe."""
    target = _normalise_target(target)
    relative = os.path.relpath(destination, target)
    if relative == os.pardir or relative.startswith(os.pardir + os.path.sep):
        raise RuntimeError("deployment path escapes target: %s" % destination)

    current = target
    for component in relative.split(os.path.sep)[:-1]:
        current = os.path.join(current, component)
        if os.path.lexists(current):
            if os.path.islink(current):
                return "symlink", current
            if not os.path.isdir(current):
                return "non-directory", current
    if os.path.lexists(destination):
        if os.path.islink(destination):
            return "symlink", destination
        if not os.path.isfile(destination):
            return "non-file", destination
    return None


def _ensure_safe_parent(target, destination):
    """Reject existing path components that make a destination unsafe."""
    unsafe = _unsafe_path(target, destination)
    if unsafe is not None:
        kind, path = unsafe
        raise RuntimeError(
            "unsafe deployment path component (%s): %s" % (kind, path)
        )


def _same_file(source, destination):
    if not os.path.lexists(destination):
        return False
    try:
        return os.path.samefile(source, destination)
    except OSError:
        return False


def _ensure_distinct_files(source, destination):
    if _same_file(source, destination):
        raise RuntimeError(
            "unsafe deployment path component (same-file): %s" % destination
        )


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_details(target=None, resource_root=None, include_xla=None):
    """Return ``(target, [(kind, path), ...])`` for deployment differences."""
    target = _normalise_target(target or _default_site_packages())
    if include_xla is None:
        include_xla = os.path.lexists(os.path.join(target, "torch_xla"))
    plan = _plan(target, resource_root=resource_root, include_xla=bool(include_xla))
    expected = {destination: source for source, destination in plan}
    problems = []

    for destination, source in expected.items():
        if _unsafe_path(target, destination) is not None:
            problems.append(("unsafe", destination))
        elif _same_file(source, destination):
            problems.append(("unsafe", destination))
        elif not os.path.isfile(destination):
            problems.append(("missing", destination))
        elif _sha256(source) != _sha256(destination):
            problems.append(("modified", destination))
    return target, problems


def _reported_path(requested_target, normalised_target, path):
    relative = os.path.relpath(path, normalised_target)
    return os.path.join(os.fspath(requested_target), relative)


def _remove_stale_xla(target, resource_root):
    """Retire a previous opt-in deployment, leaving foreign packages intact."""
    package = os.path.join(target, "torch_xla")
    if not os.path.isdir(package) or os.path.islink(package):
        return
    source = os.path.join(resource_root or resources_root(), "stubs", "torch_xla")
    # Leaving even an empty directory makes find_spec see a namespace package.
    # Only remove a tree matching our shipped stub, including after import.
    if (not os.path.isfile(os.path.join(package, "__init__.py"))
            or not os.path.isfile(os.path.join(source, "__init__.py"))
            or os.path.samefile(source, package)):
        return
    for root, dirs, files in os.walk(package):
        relative = os.path.relpath(root, package)
        for name in dirs + files:
            if os.path.islink(os.path.join(root, name)):
                return
        for name in dirs:
            if name != "__pycache__" and not os.path.isdir(os.path.join(source, relative, name)):
                return
        for name in files:
            if os.path.basename(root) == "__pycache__" and name.endswith(".pyc"):
                continue
            original = os.path.join(source, relative, name)
            deployed = os.path.join(root, name)
            if (not os.path.isfile(original) or not os.path.isfile(deployed)
                    or _sha256(original) != _sha256(deployed)):
                return
    shutil.rmtree(package)


MANIFEST_FILENAME = ".jittor-torch-shim-manifest.json"
_LEGACY_SHIM_DIST_PREFIXES = ("torch-", "flash_attn-", "torchvision-", "torchcodec-")


def _rel_posix(target, path):
    return os.path.relpath(path, target).replace(os.sep, "/")


def _rel_key(relative_posix):
    return os.path.normcase(relative_posix)


def _load_manifest(target):
    """Load the per-file shim ownership manifest when present."""
    manifest_path = os.path.join(target, MANIFEST_FILENAME)
    if not os.path.lexists(manifest_path):
        return False, {}
    if os.path.islink(manifest_path) or not os.path.isfile(manifest_path):
        raise RuntimeError("unsafe deployment manifest: " + manifest_path)
    try:
        with open(manifest_path, encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, ValueError) as exc:
        raise RuntimeError("corrupt deployment manifest: " + manifest_path) from exc
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 1
        or not isinstance(payload.get("files"), dict)
    ):
        raise RuntimeError("invalid deployment manifest format: " + manifest_path)
    owned = {}
    for rel, digest in payload["files"].items():
        if not isinstance(rel, str) or not rel or not isinstance(digest, str):
            raise RuntimeError("invalid entry in deployment manifest: " + manifest_path)
        parts = rel.replace("\\", "/").split("/")
        for part in parts:
            _safe_component(part, "manifest")
        norm_rel = "/".join(parts)
        owned[_rel_key(norm_rel)] = (norm_rel, digest)
    return True, owned


def _write_manifest(target, plan):
    """Atomically record every file path and SHA-256 owned by this shim deploy."""
    files = {}
    for _src, dst in plan:
        rel = _rel_posix(target, dst)
        files[rel] = _sha256(dst)
    payload = json.dumps({"version": 1, "files": dict(sorted(files.items()))}, indent=2) + "\n"
    manifest_path = os.path.join(target, MANIFEST_FILENAME)
    if os.path.lexists(manifest_path) and (
        os.path.islink(manifest_path) or not os.path.isfile(manifest_path)
    ):
        raise RuntimeError("unsafe deployment manifest: " + manifest_path)
    fd, tmp_path = tempfile.mkstemp(prefix=".jittor-shim-manifest-", suffix=".tmp", dir=target)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        os.replace(tmp_path, manifest_path)
    except Exception:
        if os.path.lexists(tmp_path):
            os.unlink(tmp_path)
        raise


def _is_legacy_shim_dist_info(target, dirname):
    """Identify a pre-manifest dist-info directory written by jittor-torch-shim."""
    lower = dirname.lower()
    if not lower.endswith(".dist-info") or not any(
        lower.startswith(prefix) for prefix in _LEGACY_SHIM_DIST_PREFIXES
    ):
        return False
    dist_dir = os.path.join(target, dirname)
    if os.path.islink(dist_dir) or not os.path.isdir(dist_dir):
        return False
    entries = [name for name in os.listdir(dist_dir) if name != "__pycache__"]
    if "RECORD" in entries or not entries:
        return False
    if any(name not in ("METADATA", "top_level.txt") for name in entries):
        return False
    meta = os.path.join(dist_dir, "METADATA")
    if os.path.islink(meta) or not os.path.isfile(meta) or os.stat(meta).st_nlink > 1:
        return False
    try:
        with open(meta, encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.lower().startswith("summary:") and "jittor" in line.lower():
                    return True
    except OSError:
        return False
    return False


def _is_legacy_shim_torch_entry(target):
    entry = os.path.join(target, "torch", "__init__.py")
    if not os.path.lexists(entry):
        return True
    if os.path.islink(entry) or not os.path.isfile(entry) or os.stat(entry).st_nlink > 1:
        return False
    try:
        with open(entry, encoding="utf-8", errors="replace") as stream:
            content = stream.read(4096)
    except OSError:
        return False
    return "jittor.compat" in content


def _check_ownership(target, plan):
    """Reject collisions before copying even the first shim file."""
    if not os.path.isdir(target):
        return False, {}, []
    destinations = {_rel_key(_rel_posix(target, dst)) for _, dst in plan}
    for name in os.listdir(target):
        if not name.lower().endswith(".dist-info"):
            continue
        record = os.path.join(target, name, "RECORD")
        if not os.path.isfile(record):
            continue
        with open(record, encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                if row and _rel_key(os.path.normpath(row[0]).replace(os.sep, "/")) in destinations:
                    raise RuntimeError(
                        "refusing to overwrite {} owned by {}. Use a separate shim target."
                        .format(row[0], name)
                    )

    has_manifest, owned = _load_manifest(target)
    if has_manifest:
        for _src, dst in plan:
            if not os.path.exists(dst):
                continue
            rel_key = _rel_key(_rel_posix(target, dst))
            if os.stat(dst).st_nlink > 1 or rel_key not in owned:
                raise RuntimeError("refusing to replace an unmanaged file: " + dst)
        return True, owned, []

    # Pre-manifest migration: allow upgrading a prior shim deployment only when
    # its Jittor-authored .dist-info metadata (without wheel RECORD) and torch
    # entrypoint are verified. Never overwrite unmanaged optional stubs.
    legacy_dirs = [
        name for name in sorted(os.listdir(target))
        if _is_legacy_shim_dist_info(target, name)
    ]
    legacy_dir_keys = {os.path.normcase(name) for name in legacy_dirs}
    legacy_active = (
        any(name.lower().startswith("torch-") for name in legacy_dirs)
        and _is_legacy_shim_torch_entry(target)
    )
    for src, dst in plan:
        if not os.path.exists(dst):
            continue
        if os.stat(dst).st_nlink > 1:
            raise RuntimeError("refusing to replace an unmanaged file: " + dst)
        rel = _rel_posix(target, dst)
        top = rel.split("/", 1)[0]
        if top.lower().endswith(".dist-info"):
            allowed = os.path.normcase(top) in legacy_dir_keys
        elif top in OPTIONAL_STUBS:
            allowed = legacy_active and _sha256(src) == _sha256(dst)
        else:
            allowed = legacy_active
        if not allowed:
            raise RuntimeError("refusing to replace an unmanaged file: " + dst)
    return False, {}, legacy_dirs


def _retire_stale_dist_info(target, plan, has_manifest, owned, legacy_dirs):
    """Remove superseded shim .dist-info metadata after a version upgrade."""
    planned_keys = {_rel_key(_rel_posix(target, dst)) for _src, dst in plan}
    stale_dirs = set()
    if has_manifest:
        for rel_key, (rel_posix, _digest) in owned.items():
            if rel_key in planned_keys:
                continue
            top = rel_posix.split("/", 1)[0]
            if not top.lower().endswith(".dist-info"):
                continue
            dist_dir = os.path.join(target, top)
            if os.path.isfile(os.path.join(dist_dir, "RECORD")):
                continue
            stale_path = os.path.join(target, *rel_posix.split("/"))
            if (
                os.path.isfile(stale_path)
                and not os.path.islink(stale_path)
                and os.stat(stale_path).st_nlink == 1
            ):
                os.unlink(stale_path)
                stale_dirs.add(dist_dir)
    else:
        planned_dirs = {
            os.path.normcase(_rel_posix(target, dst).split("/", 1)[0])
            for _src, dst in plan
        }
        for name in legacy_dirs:
            if os.path.normcase(name) in planned_dirs:
                continue
            dist_dir = os.path.join(target, name)
            if os.path.isfile(os.path.join(dist_dir, "RECORD")):
                continue
            for filename in ("METADATA", "top_level.txt"):
                stale_path = os.path.join(dist_dir, filename)
                if (
                    os.path.isfile(stale_path)
                    and not os.path.islink(stale_path)
                    and os.stat(stale_path).st_nlink == 1
                ):
                    os.unlink(stale_path)
            stale_dirs.add(dist_dir)
    for dist_dir in stale_dirs:
        if os.path.isdir(dist_dir) and not os.listdir(dist_dir):
            os.rmdir(dist_dir)


def deploy(target=None, resource_root=None, include_xla=False):
    requested_target = target or _default_site_packages()
    normalised_target = _normalise_target(requested_target)
    done = []
    plan = _plan(
        normalised_target,
        resource_root=resource_root,
        include_xla=bool(include_xla),
    )
    for src, dst in plan:
        _ensure_safe_parent(normalised_target, dst)
        _ensure_distinct_files(src, dst)
    has_manifest, owned, legacy_dirs = _check_ownership(normalised_target, plan)
    os.makedirs(normalised_target, exist_ok=True)
    for src, dst in plan:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        done.append(_reported_path(requested_target, normalised_target, dst))
    _retire_stale_dist_info(normalised_target, plan, has_manifest, owned, legacy_dirs)
    if not include_xla:
        _remove_stale_xla(normalised_target, resource_root)
    _write_manifest(normalised_target, plan)
    return requested_target, done


def check(target=None, resource_root=None, include_xla=None):
    """Return the historical ``(target, problem_paths)`` result shape."""
    requested_target = target or _default_site_packages()
    normalised_target, problems = check_details(
        requested_target, resource_root=resource_root, include_xla=include_xla
    )
    return requested_target, [
        _reported_path(requested_target, normalised_target, path)
        for _kind, path in problems
    ]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    target = None
    include_xla = "--with-xla" in argv
    if "--target" in argv:
        i = argv.index("--target")
        if i + 1 >= len(argv) or argv[i + 1] in ("--check", "--target", "--with-xla"):
            print("torch-shim deploy: --target requires a path")
            return 2
        target = argv[i + 1]
    if "--check" in argv:
        t, problems = check_details(
            target, include_xla=True if include_xla else None
        )
        if problems:
            print(f"torch-shim NOT fully deployed in {t}; found {len(problems)} problem(s):")
            for kind, path in problems:
                print("  - %s: %s" % (kind, os.path.relpath(path, t)))
            return 1
        print(f"torch-shim deployed in {t} (all files present and match source)")
        return 0
    t, done = deploy(target, include_xla=include_xla)
    print(f"torch-shim deployed into {t}:")
    for d in done:
        print("  +", os.path.relpath(d, t))
    print(
        "verify with:  python -c 'import torch; "
        "print(torch.__file__, torch.__torch_version__, "
        "torch.version.__version__)'"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
