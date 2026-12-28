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
import contextlib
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


MANIFEST_NAME = ".jittor_torch_shim_manifest.json"
PENDING_MANIFEST_NAME = ".jittor_torch_shim_pending.json"


def _manifest_path(target):
    return _destination(target, MANIFEST_NAME)


def _pending_manifest_path(target):
    return _destination(target, PENDING_MANIFEST_NAME)


def _norm_rel(path):
    return os.path.normcase(os.path.normpath(path))


def _record_owned_paths(target):
    """Return normalized relpath -> dist-info name for wheel-installed files."""
    owners = {}
    if not os.path.isdir(target):
        return owners
    for name in sorted(os.listdir(target)):
        if not name.lower().endswith(".dist-info"):
            continue
        dist_dir = os.path.join(target, name)
        if os.path.islink(dist_dir) or not os.path.isdir(dist_dir):
            continue
        record = os.path.join(dist_dir, "RECORD")
        if os.path.islink(record) or not os.path.isfile(record):
            continue
        with open(record, encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                if row and row[0]:
                    owners.setdefault(_norm_rel(row[0]), name)
    return owners


def _safe_manifest_destination(target, rel):
    parts = [part for part in rel.replace("\\", "/").split("/") if part]
    if not parts or rel.startswith("/") or os.path.splitdrive(rel)[0]:
        raise RuntimeError("corrupted torch-shim ownership manifest entry: " + repr(rel))
    return _destination(target, *parts)


def _load_manifest_file(target, path, label):
    """Load and validate a manifest/journal file; return None if absent."""
    if not os.path.lexists(path):
        return None
    _ensure_safe_parent(target, path)
    if os.stat(path).st_nlink > 1:
        raise RuntimeError(f"unsafe {label}: " + path)
    try:
        with open(path, encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"corrupted {label}: " + path) from exc
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise RuntimeError(f"corrupted {label}: " + path)
    files = payload.get("files")
    if not isinstance(files, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in files.items()
    ):
        raise RuntimeError(f"corrupted {label}: " + path)
    entries = {}
    for rel, digest in files.items():
        _safe_manifest_destination(target, rel)
        entries[_norm_rel(rel)] = (rel, digest)
    return entries


def _load_manifest(target):
    """Return normalized relpath -> (relpath, sha256) or None if no manifest exists."""
    return _load_manifest_file(
        target, _manifest_path(target), "torch-shim ownership manifest"
    )


def _load_pending_journal(target):
    """Return ``(files_map, retire_rels)`` from pending journal, or ``(None, [])``."""
    path = _pending_manifest_path(target)
    entries = _load_manifest_file(target, path, "torch-shim pending journal")
    if entries is None:
        return None, []
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    retire = payload.get("retire", [])
    if not isinstance(retire, list) or not all(isinstance(r, str) for r in retire):
        raise RuntimeError("corrupted torch-shim pending journal: " + path)
    for rel in retire:
        _safe_manifest_destination(target, rel)
    return entries, list(retire)


def _write_json_atomic(target, dest_path, payload_obj, prefix):
    payload = json.dumps(payload_obj, indent=2, sort_keys=True) + "\n"
    fd, tmp_path = tempfile.mkstemp(prefix=prefix, dir=target)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
        os.replace(tmp_path, dest_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _write_manifest(target, plan):
    """Atomically record the exact relative paths and SHA-256 digests deployed."""
    files = {}
    for _src, dst in plan:
        rel = os.path.relpath(dst, target).replace(os.sep, "/")
        files[rel] = _sha256(dst)
    _write_json_atomic(
        target,
        _manifest_path(target),
        {"version": 1, "files": files},
        ".jittor-shim-manifest-",
    )


def _write_pending_journal(target, files_map, retire_rels=()):
    """Durably record staged payloads and verified retirement paths before publication."""
    payload = {"version": 1, "files": files_map}
    if retire_rels:
        payload["retire"] = sorted(set(retire_rels))
    _write_json_atomic(
        target, _pending_manifest_path(target), payload, ".jittor-shim-pending-"
    )


def _legacy_owned_paths(target, resource_root, record_owners):
    """Validate a complete pre-manifest default shim installation for migration.

    Every file of the shipped default (non-XLA) plan must already exist as a
    regular single-link non-RECORD file byte-identical to our shipped sources,
    and none of its ``.dist-info`` directories may contain a wheel ``RECORD``.
    Partial matches or unmanaged files (including external ``torch_xla``) are
    never adopted.
    """
    default_plan = _plan(target, resource_root=resource_root, include_xla=False)
    if not default_plan:
        return {}
    migrated = {}
    for src, dst in default_plan:
        if not os.path.lexists(dst) or _unsafe_path(target, dst) is not None:
            return {}
        if os.stat(dst).st_nlink > 1:
            return {}
        rel = os.path.relpath(dst, target).replace(os.sep, "/")
        norm = _norm_rel(rel)
        if norm in record_owners:
            return {}
        parent_name = os.path.basename(os.path.dirname(dst)).lower()
        if parent_name.endswith(".dist-info") and os.path.lexists(
            os.path.join(os.path.dirname(dst), "RECORD")
        ):
            return {}
        digest = _sha256(dst)
        if digest != _sha256(src):
            return {}
        migrated[norm] = (rel, digest)
    return migrated


def _check_ownership(target, plan, resource_root=None):
    """Validate copy and retirement ownership before modifying the target."""
    if not os.path.isdir(target):
        return {}, [], [], {}
    manifest_path = _manifest_path(target)
    if os.path.lexists(manifest_path):
        _ensure_safe_parent(target, manifest_path)
    pending_path = _pending_manifest_path(target)
    if os.path.lexists(pending_path):
        _ensure_safe_parent(target, pending_path)

    record_owners = _record_owned_paths(target)
    plan_norms = set()
    for _src, dst in plan:
        rel = os.path.relpath(dst, target)
        norm = _norm_rel(rel)
        plan_norms.add(norm)
        if norm in record_owners:
            raise RuntimeError(
                "refusing to overwrite {} owned by {}. Use a separate shim target."
                .format(rel.replace(os.sep, "/"), record_owners[norm])
            )

    manifest_owned = _load_manifest(target)
    pending_owned, pending_retire = _load_pending_journal(target)
    if manifest_owned is None:
        any_existing = any(os.path.lexists(dst) for _src, dst in plan)
        owned = (
            _legacy_owned_paths(target, resource_root, record_owners)
            if any_existing and pending_owned is None
            else {}
        )
    else:
        owned = manifest_owned

    # Require manifest ownership (or complete validated legacy migration, or an
    # exact digest-verified entry from an interrupted-deployment pending
    # journal) for every existing destination; never silently adopt unmanaged
    # files even if their contents happen to match shipped resources.
    for _src, dst in plan:
        if not os.path.lexists(dst):
            continue
        if os.stat(dst).st_nlink > 1:
            raise RuntimeError("refusing to replace an unmanaged file: " + dst)
        norm = _norm_rel(os.path.relpath(dst, target))
        if norm in owned:
            continue
        if pending_owned is not None and norm in pending_owned:
            if _sha256(dst) == pending_owned[norm][1]:
                continue
        raise RuntimeError("refusing to replace an unmanaged file: " + dst)

    # Combine previously committed manifest entries and interrupted-journal
    # entries when determining obsolete files to retire, verifying each file's
    # current SHA-256 against the recorded digest before scheduling deletion so
    # user-modified or externally replaced files are never silently removed.
    retirement_candidates = {}
    if manifest_owned is not None:
        retirement_candidates.update(manifest_owned)
    if pending_owned is not None:
        for norm, entry in pending_owned.items():
            retirement_candidates.setdefault(norm, entry)

    obsolete_entries = []
    prune_only_entries = []
    seen_prune_norms = set()
    for norm in sorted(set(retirement_candidates) - plan_norms):
        rel, recorded_digest = retirement_candidates[norm]
        obs_path = _safe_manifest_destination(target, rel)
        if norm in record_owners:
            raise RuntimeError(
                "refusing to remove {} owned by {}. Use a separate shim target."
                .format(rel, record_owners[norm])
            )
        if os.path.lexists(obs_path):
            _ensure_safe_parent(target, obs_path)
            if os.stat(obs_path).st_nlink > 1:
                raise RuntimeError("refusing to remove an unmanaged file: " + obs_path)
            if _sha256(obs_path) != recorded_digest:
                raise RuntimeError(
                    "refusing to remove modified file: " + obs_path
                )
            obsolete_entries.append((norm, rel, obs_path))
        else:
            # File was already moved away in an interrupted retirement; retain
            # its verified path so empty obsolete directories are still pruned.
            prune_only_entries.append((norm, rel, obs_path))
            seen_prune_norms.add(norm)

    # Also carry forward any already-retired paths recorded in an incomplete
    # pending journal (e.g. crash after manifest commit, before dir pruning).
    for rel in pending_retire:
        norm = _norm_rel(rel)
        if norm in plan_norms or norm in seen_prune_norms or norm in record_owners:
            continue
        obs_path = _safe_manifest_destination(target, rel)
        if not os.path.lexists(obs_path):
            prune_only_entries.append((norm, rel, obs_path))
            seen_prune_norms.add(norm)

    return owned, obsolete_entries, prune_only_entries, record_owners


def _prune_retired_pycache(directory, target, record_owners):
    """Remove safe ``__pycache__/*.pyc`` left solely by retired shim modules."""
    if os.path.islink(directory) or not os.path.isdir(directory):
        return
    entries = os.listdir(directory)
    if entries != ["__pycache__"]:
        return
    pycache = os.path.join(directory, "__pycache__")
    if os.path.islink(pycache) or not os.path.isdir(pycache):
        return
    pyc_paths = []
    for name in os.listdir(pycache):
        candidate = os.path.join(pycache, name)
        if (
            not name.endswith(".pyc")
            or os.path.islink(candidate)
            or not os.path.isfile(candidate)
            or os.stat(candidate).st_nlink > 1
        ):
            return
        rel = os.path.relpath(candidate, target)
        if _norm_rel(rel) in record_owners:
            return
        pyc_paths.append(candidate)
    for candidate in pyc_paths:
        os.unlink(candidate)
    with contextlib.suppress(OSError):
        os.rmdir(pycache)


def _prune_empty_ancestors(target, paths, record_owners, prune_pycache=False):
    """Prune empty parent directories under ``target`` (never ``target`` itself)."""
    norm_target = os.path.normcase(os.path.normpath(target))
    parent_dirs = set()
    for path in paths:
        current = os.path.dirname(path)
        while current and os.path.normcase(os.path.normpath(current)) != norm_target:
            parent_dirs.add(current)
            next_parent = os.path.dirname(current)
            if next_parent == current:
                break
            current = next_parent
    for directory in sorted(parent_dirs, key=lambda p: len(p), reverse=True):
        if not os.path.isdir(directory) or os.path.islink(directory):
            continue
        if prune_pycache:
            _prune_retired_pycache(directory, target, record_owners)
        with contextlib.suppress(OSError):
            os.rmdir(directory)


def _retire_obsolete_files(target, obsolete_entries, backup_dir, retired):
    """Stage obsolete files out of ``target`` into ``backup_dir``, logging each move immediately."""
    for idx, (_norm, _rel, obs_path) in enumerate(obsolete_entries):
        if not os.path.lexists(obs_path):
            continue
        saved = os.path.join(backup_dir, f"retire_{idx}")
        os.replace(obs_path, saved)
        retired.append((obs_path, saved))


def _preserve_unrecovered_backups(unrecovered, target):
    """Move unrecovered transaction backups outside automatic temp cleanup."""
    candidates = [target]
    parent = os.path.dirname(target)
    if parent:
        candidates.append(parent)
    candidates.append(tempfile.gettempdir())

    recovery_root = None
    last_exc = None
    for candidate in candidates:
        if not candidate or not os.path.isdir(candidate):
            continue
        try:
            recovery_root = tempfile.mkdtemp(prefix=".jittor-shim-recovery-", dir=candidate)
            break
        except OSError as exc:
            last_exc = exc
    if recovery_root is None:
        raise last_exc or OSError("Unable to create shim rollback recovery directory")

    preserved = []
    manifest_map = {}
    for idx, (dest, saved) in enumerate(unrecovered):
        if saved is None or not os.path.lexists(saved):
            continue
        rel = os.path.relpath(dest, target).replace(os.sep, "/")
        backup_name = f"{idx}_{os.path.basename(dest)}"
        backup_dst = os.path.join(recovery_root, backup_name)
        try:
            os.replace(saved, backup_dst)
        except OSError:
            shutil.copy2(saved, backup_dst)
        preserved.append((rel, backup_dst))
        manifest_map[backup_name] = rel
    with open(
        os.path.join(recovery_root, "recovery_manifest.json"), "w", encoding="utf-8"
    ) as stream:
        json.dump({"version": 1, "backups": manifest_map}, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return recovery_root, preserved


@contextlib.contextmanager
def _deployment_lock(target):
    # The manifest and journal are replaced or removed during publication.
    # Lock the stable directory instead, without writing to an unowned site.
    if os.name != "posix":
        yield
        return

    import fcntl

    fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        # A waiter can hold an open descriptor to a directory that was moved.
        if not os.path.samestat(os.fstat(fd), os.stat(target)):
            raise RuntimeError("deployment target changed while waiting for lock")
        yield
    finally:
        os.close(fd)


def deploy(target=None, resource_root=None, include_xla=False):
    requested_target = target or _default_site_packages()
    normalised_target = _normalise_target(requested_target)
    plan = _plan(
        normalised_target,
        resource_root=resource_root,
        include_xla=bool(include_xla),
    )
    os.makedirs(normalised_target, exist_ok=True)
    with _deployment_lock(normalised_target):
        return _deploy_locked(requested_target, normalised_target, plan, resource_root)


def _deploy_locked(requested_target, normalised_target, plan, resource_root):
    done = []
    for src, dst in plan:
        _ensure_safe_parent(normalised_target, dst)
        _ensure_distinct_files(src, dst)
    _owned, obsolete_entries, prune_only_entries, record_owners = _check_ownership(
        normalised_target, plan, resource_root=resource_root
    )

    pending_path = _pending_manifest_path(normalised_target)
    with tempfile.TemporaryDirectory(
        prefix=".jittor-shim-tx-", dir=normalised_target
    ) as tx_dir:
        stage_dir = os.path.join(tx_dir, "stage")
        backup_dir = os.path.join(tx_dir, "backup")
        os.mkdir(stage_dir)
        os.mkdir(backup_dir)

        # Preserve any incoming pending journal so a failed recovery attempt
        # restores it intact instead of stranding the next retry.
        prev_pending_backup = None
        if os.path.lexists(pending_path):
            prev_pending_backup = os.path.join(backup_dir, "pending_prev.json")
            shutil.copy2(pending_path, prev_pending_backup)

        # 1. Stage every payload privately before modifying any live destination.
        staged_plan = []
        pending_files = {}
        for idx, (src, dst) in enumerate(plan):
            staged = os.path.join(stage_dir, f"payload_{idx}")
            shutil.copyfile(src, staged)
            rel = os.path.relpath(dst, normalised_target).replace(os.sep, "/")
            pending_files[rel] = _sha256(staged)
            staged_plan.append((staged, dst))

        # 2. Persist a durable pending-operation journal (including verified
        #    retirement paths) so crashes at any boundary — before or after
        #    manifest commit — remain cleanly recoverable on redeploy.
        retire_rels = [rel for _n, rel, _p in obsolete_entries] + [
            rel for _n, rel, _p in prune_only_entries
        ]
        _write_pending_journal(normalised_target, pending_files, retire_rels=retire_rels)

        applied = []
        retired = []
        created_dir_anchors = []
        try:
            for idx, (staged, dst) in enumerate(staged_plan):
                parent_dir = os.path.dirname(dst)
                if not os.path.exists(parent_dir):
                    created_dir_anchors.append(dst)
                os.makedirs(parent_dir, exist_ok=True)
                saved = None
                if os.path.lexists(dst):
                    saved = os.path.join(backup_dir, f"write_{idx}")
                    try:
                        os.link(dst, saved)
                    except OSError:
                        shutil.copy2(dst, saved)
                os.replace(staged, dst)
                applied.append((dst, saved))
                done.append(_reported_path(requested_target, normalised_target, dst))

            _retire_obsolete_files(
                normalised_target, obsolete_entries, backup_dir, retired
            )
            _write_manifest(normalised_target, plan)
        except BaseException as publish_exc:
            rollback_errors = []
            unrecovered = []
            for obs_path, saved in reversed(retired):
                try:
                    os.makedirs(os.path.dirname(obs_path), exist_ok=True)
                    os.replace(saved, obs_path)
                except OSError as restore_exc:
                    rollback_errors.append((obs_path, restore_exc))
                    if os.path.lexists(saved):
                        unrecovered.append((obs_path, saved))
            created_paths = []
            for dst, saved in reversed(applied):
                try:
                    if saved is not None:
                        os.replace(saved, dst)
                    elif os.path.lexists(dst):
                        os.unlink(dst)
                        created_paths.append(dst)
                except OSError as restore_exc:
                    rollback_errors.append((dst, restore_exc))
                    if saved is not None and os.path.lexists(saved):
                        unrecovered.append((dst, saved))
            prune_targets = created_paths + created_dir_anchors
            if prune_targets:
                _prune_empty_ancestors(
                    normalised_target, prune_targets, record_owners, prune_pycache=False
                )
            if not rollback_errors:
                if prev_pending_backup is not None:
                    try:
                        os.replace(prev_pending_backup, pending_path)
                    except OSError as restore_exc:
                        rollback_errors.append((pending_path, restore_exc))
                        if os.path.lexists(prev_pending_backup):
                            unrecovered.append((pending_path, prev_pending_backup))
                else:
                    with contextlib.suppress(OSError):
                        if os.path.lexists(pending_path):
                            os.unlink(pending_path)
            if rollback_errors:
                recovery_note = ""
                if unrecovered:
                    try:
                        recovery_root, preserved = _preserve_unrecovered_backups(
                            unrecovered, normalised_target
                        )
                        mapping = "; ".join(f"{rel} -> {dst}" for rel, dst in preserved)
                        recovery_note = f"; preserved backups in {recovery_root} ({mapping})"
                    except OSError as preserve_exc:
                        recovery_note = f"; failed to preserve backups: {preserve_exc}"
                details = "; ".join(f"{path}: {err}" for path, err in rollback_errors)
                raise RuntimeError(
                    f"torch-shim deployment failed ({publish_exc}) and rollback failed for "
                    f"{len(rollback_errors)} path(s): {details}{recovery_note}"
                ) from publish_exc
            raise

        # 3. Manifest is committed; finalize obsolete directory cleanup BEFORE
        #    clearing the pending journal so late interruptions still prune them.
        cleanup_paths = [obs_path for obs_path, _saved in retired] + [
            obs_path for _n, _rel, obs_path in prune_only_entries
        ]
        if cleanup_paths:
            _prune_empty_ancestors(
                normalised_target,
                cleanup_paths,
                record_owners,
                prune_pycache=True,
            )
        with contextlib.suppress(OSError):
            if os.path.lexists(pending_path):
                os.unlink(pending_path)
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
