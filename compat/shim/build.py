"""Build and staleness handling for discovered native extensions."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import glob
import importlib.machinery
import hashlib
import json
import os
import pathlib
import subprocess
import sys
from typing import List, Optional, Sequence, Tuple, Union

from .discovery import (
    NativeExtension, _extension_from_root, _log,
)
from .preflight import (
    _ensure_dir,
    _prepend_env_path,
    project_dir as _project_dir,
)
from ..diagnostics import EXPECTED, swallowed

def _deploy_torch_shim(target: pathlib.Path) -> None:
    from jittor.compat.shim import deploy

    deploy.deploy(os.fspath(target))


def _write_build_sitecustomize(target: pathlib.Path) -> None:
    """Install a tiny sitecustomize for extension-build child processes.

    Some editable/package installs add internal package directories to
    ``sys.path``.  If a directory such as ``.../site-packages/tvm_ffi`` is on the
    path, stdlib imports like ``import dataclasses`` can resolve to
    ``tvm_ffi/dataclasses`` during ``setup.py`` startup.  Keep the fix local to
    Jittor's runtime shim site so the user's conda environment is untouched.
    """

    path = target / "sitecustomize.py"
    path.write_text(
        """
import importlib.util as _iu
import os as _os
import sys as _sys
import sysconfig as _sc

# Child processes inherit the shim site through PYTHONPATH.  Keep bootstrap
# diagnostics off stdout so programs that use stdout as a data channel (for
# example logger level probes) see only their requested output.
_os.environ.setdefault("JITTOR_TORCH_QUIET", "1")

def _jt_drop_internal_package_paths():
    _bad = (
        _os.path.sep + "site-packages" + _os.path.sep + "tvm_ffi",
    )
    _sys.path[:] = [
        _p for _p in _sys.path
        if not any(_p.endswith(_s) for _s in _bad)
    ]

def _jt_preload_stdlib_dataclasses():
    _stdlib = _sc.get_path("stdlib")
    if not _stdlib:
        return
    _path = _os.path.join(_stdlib, "dataclasses.py")
    if not _os.path.isfile(_path):
        return
    _cur = _sys.modules.get("dataclasses")
    _cur_file = _os.path.abspath(str(getattr(_cur, "__file__", ""))) if _cur else ""
    if _cur_file == _os.path.abspath(_path):
        return
    _spec = _iu.spec_from_file_location("dataclasses", _path)
    if _spec is None or _spec.loader is None:
        return
    _mod = _iu.module_from_spec(_spec)
    _sys.modules["dataclasses"] = _mod
    _spec.loader.exec_module(_mod)

_jt_drop_internal_package_paths()
_jt_preload_stdlib_dataclasses()

def _jt_chain_environment_sitecustomize():
    # Run the project's own sitecustomize, which this file shadows: the shim
    # site goes first on a child process's path, so site.py answers with this
    # file and an environment-provided sitecustomize.py (the usual hook for
    # shim platform patches) is never imported.  The driver applied those
    # patches and every spawned worker silently did not -- the ACL
    # ConvTranspose kernel was registered in the parent and missing in every
    # DiffusionWorker.  Load the next one on PYTHONPATH explicitly.
    # Only chain once per process: importing the environment sitecustomize
    # imports torch, the shim bootstrap can execute this file again, and the
    # chain would re-enter the module that is still initializing.
    # Interpreter-local: an environment marker would also disable the hook
    # in every spawned Python worker inheriting the parent's environment.
    if "_jt_env_sitecustomize" in _sys.modules:
        return
    here = _os.path.abspath(__file__)
    entries = _os.environ.get("PYTHONPATH", "").split(_os.pathsep)
    for entry in entries:
        if not entry:
            continue
        candidate = _os.path.join(entry, "sitecustomize.py")
        if not _os.path.isfile(candidate) or _os.path.abspath(candidate) == here:
            continue
        spec = _iu.spec_from_file_location("_jt_env_sitecustomize", candidate)
        if spec is None or spec.loader is None:
            continue
        _mod = _iu.module_from_spec(spec)
        _sys.modules["_jt_env_sitecustomize"] = _mod
        spec.loader.exec_module(_mod)
        return

_jt_chain_environment_sitecustomize()
""".lstrip(),
        encoding="utf-8",
    )


def _pythonpath_for_child(paths: Sequence[Union[str, os.PathLike]]) -> str:
    out: List[str] = []
    for p in paths:
        s = os.fspath(p)
        if s and s not in out:
            out.append(s)
    existing = os.environ.get("PYTHONPATH")
    if existing:
        for p in existing.split(os.pathsep):
            if p and p not in out:
                out.append(p)
    return os.pathsep.join(out)


def _preload_jittor_cores(verbose: bool) -> List[str]:
    loaded: List[str] = []
    try:
        import jittor as jt  # noqa: F401
        from jittor import compiler
        search_root = pathlib.Path(compiler.cache_path).parent
    except EXPECTED as exc:
        swallowed("shim/build.py _preload_jittor_cores: import jittor as jt # noqa: F401", exc)
        return loaded
    for name in ("jit_utils_core", "jittor_core"):
        # If the interpreter already imported this core, that exact file is the
        # only one that may be preloaded. The cache holds one build per
        # configuration -- a CPU one and a CUDA one, both for this Python -- and
        # picking by shortest path lands on the CPU build while the CUDA one is
        # already loaded. Two copies of the runtime's static state then free the
        # same exit-handler block twice and the process aborts with "double free
        # or corruption" once every test has already passed. Re-loading the file
        # that is in use is a no-op, which is the point.
        imported = sys.modules.get(name)
        origin = getattr(imported, "__file__", None) if imported is not None else None
        if origin:
            hits = [origin]
        else:
            hits = glob.glob(
                os.path.join(os.fspath(search_root), "**", name + ".*.so"),
                recursive=True)
            hits = _matching_abi(name, hits)
            hits.sort(key=lambda p: len(p))
        for so in hits[:1]:
            try:
                ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                loaded.append(so)
                _prepend_env_path(
                    os.environ, "LD_LIBRARY_PATH", pathlib.Path(so).parent
                )
            except EXPECTED as e:
                swallowed("shim/build.py _preload_jittor_cores: ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)", e)
                _log(verbose, "could not preload %s: %s" % (so, e))
    return loaded


def _matching_abi(name: str, hits: Sequence[str]) -> List[str]:
    """Keep only builds this interpreter can load.

    The cache can hold a core built for another Python -- anything that shells
    out to the wrong ``python3`` leaves one behind. ``ctypes.CDLL`` loads it
    without complaint, and the process then carries two copies of the runtime's
    static state; at shutdown they free the same exit-handler block twice and
    the process aborts with "double free or corruption" after every test has
    already passed.
    """
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    return [
        hit for hit in hits
        if os.path.basename(hit)[len(name):] in suffixes
    ]


def _extension_from_user_item(item: Union[NativeExtension, str, os.PathLike]) -> Optional[NativeExtension]:
    if isinstance(item, NativeExtension):
        return item
    root = _project_dir(item)
    ext = _extension_from_root(root)
    if ext is not None:
        return ext
    setup_py = root / "setup.py"
    if setup_py.is_file():
        return NativeExtension(root=os.fspath(root), setup_py=os.fspath(setup_py), reason="explicit setup.py")
    return None


def _extension_outputs(root: str, exclude: Optional[pathlib.Path] = None) -> List[str]:
    outputs: List[str] = []
    # Both the walk root and the active cache come from resolved paths.
    if exclude == pathlib.Path(root):
        exclude = exclude / "setuptools"
    for cur, dirs, files in os.walk(root):
        if exclude is not None and pathlib.Path(cur) == exclude:
            dirs.clear()
            continue
        dirs[:] = [d for d in dirs if d not in {"build", "__pycache__", ".git"}]
        for name in files:
            if name.endswith((".so", ".pyd", ".dylib")):
                outputs.append(os.path.join(cur, name))
    outputs.sort()
    return outputs


def _config_paths(ext: NativeExtension) -> List[str]:
    paths: List[str] = []
    seen = set()
    root = pathlib.Path(ext.root)
    candidates = [ext.setup_py, ext.pyproject_toml, ext.cmake_lists]
    for name in ("setup.py", "setup.cfg", "pyproject.toml", "CMakeLists.txt"):
        candidate = root / name
        if candidate.is_file():
            candidates.append(os.fspath(candidate))
    for path in candidates:
        if path:
            norm = os.path.abspath(path)
            if norm not in seen:
                seen.add(norm)
                paths.append(path)
    return paths


def _extension_inputs(ext: NativeExtension) -> List[str]:
    inputs = _config_paths(ext)
    inputs += list(ext.sources)
    inputs.extend(ext.depends)
    return inputs


def _newest_mtime(paths: Sequence[str]) -> Optional[float]:
    if not paths:
        return None
    newest_input = 0.0
    for path in paths:
        try:
            newest_input = max(newest_input, os.path.getmtime(path))
        except OSError:
            return None
    return newest_input


def _same_file_contents(a: str, b: str) -> bool:
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                ca = fa.read(1024 * 1024)
                cb = fb.read(1024 * 1024)
                if ca != cb:
                    return False
                if not ca:
                    return True
    except OSError:
        return False


def _setuptools_build_dirs(
    ext_root: pathlib.Path,
    env: Optional[dict] = None,
) -> Tuple[pathlib.Path, pathlib.Path]:
    env = env or {}
    build_root = pathlib.Path(
        env.get("JITTOR_TORCH_EXTENSIONS_DIR")
        or os.environ.get("JITTOR_TORCH_EXTENSIONS_DIR")
        or (pathlib.Path.home() / ".cache" / "jittor_torch_extensions")
    ).expanduser().resolve()
    digest = hashlib.sha256(os.fspath(ext_root).encode("utf-8")).hexdigest()[:16]
    base = build_root / "setuptools" / ext_root.name / digest
    return base / "temp", base / "lib"


@contextmanager
def _build_lock(root):
    # The in-place tree is shared even by callers with different cache roots.
    # Keep the lock file in place so waiters always lock the same inode.
    if os.name == "posix":
        import fcntl
        with (root / ".jittor-build.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
    else:
        yield


def _setuptools_overrides(env):
    # These options configure setuptools' own compiler independently of cfg().
    keys = ("CC", "CXX", "CPP", "LDSHARED", "LDCXXSHARED", "AR", "ARFLAGS", "RANLIB",
            "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "ARCHFLAGS", "SDKROOT")
    return {key: env[key] for key in keys if key in env}


def _file_state(path):
    # Different cache roots can replace the same in-place file, preserving mtime.
    st = os.stat(path)
    return [st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _input_state(ext):
    # setuptools can round the in-place copy's mtime down to whole seconds.
    # Compare inputs with the snapshot taken before setup instead.
    try:
        return [_file_state(path) for path in _extension_inputs(ext)]
    except OSError:
        return None


def _config_state(ext):
    try:
        return {
            os.path.basename(path): _file_state(path)
            for path in _config_paths(ext)
        }
    except OSError:
        return None


def _output_files(root, exclude=None):
    return {os.path.relpath(path, root): path
            for path in _extension_outputs(os.fspath(root), exclude)}


def _valid_relative_path(value):
    if not isinstance(value, str) or not value or "\0" in value:
        return False
    path = pathlib.PureWindowsPath(value)  # Also reject drive names and backslash traversal.
    return (not path.anchor and ".." not in path.parts
            and path.suffix in (".so", ".pyd", ".dylib"))


def _read_manifest(build_lib):
    try:
        data = json.loads((build_lib.parent / "plain-outputs.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if (not isinstance(data, dict) or not isinstance(data.get("outputs"), list)
            or not data["outputs"] or not isinstance(data.get("toolchain"), dict)
            or not isinstance(data.get("setuptools"), dict)):
        return {}
    for field in ("cached", "retired"):
        if not isinstance(data.get(field), dict) or not all(map(_valid_relative_path, data[field])):
            return {}
    for pair in data["outputs"]:
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(map(_valid_relative_path, pair))
                or pair[0] in data["retired"]
                or os.path.basename(pair[0]) != os.path.basename(pair[1])):
            return {}
    return data


def _managed_stamp(check, path):
    # Older shims sometimes stamped project-local build-lib files as source
    # outputs. Only the custom builder's own stamps can exempt a cached binary.
    stamp = check.read_stamp(path)
    if stamp and "root" not in stamp and stamp.get("binary") == _file_state(path):
        return stamp
    return None


def _retired_provenance(previous, rel, state):
    # An inactive library was not built by this run. Only carry forward
    # provenance established for this exact file, even across multiple builds.
    retired = previous.get("retired", {}).get(rel)
    if isinstance(retired, dict) and retired.get("binary") == state:
        return retired
    if previous.get("cached", {}).get(rel) == state:
        return {"binary": state, "toolchain": previous["toolchain"],
                "setuptools": previous["setuptools"]}
    return {"binary": state}


def _prepare_outputs(ext_root, build_lib, config, previous):
    """Require BuildExtension to reclaim its outputs when build config changes."""
    from jittor.compat.shim import cpp_extension

    cache_root = build_lib.parents[3]
    cached = _output_files(build_lib)
    before = {path: _file_state(path) for path in _output_files(ext_root, cache_root).values()}
    before.update({path: _file_state(path) for path in cached.values()})
    old_config = previous.get("config")
    if isinstance(old_config, dict) and config is not None and old_config == config:
        return before, False

    check = cpp_extension._ToolchainCheck(cache_root)
    invalidated = False
    for path in cached.values():
        if _managed_stamp(check, path):
            os.unlink(check._path(path))
            invalidated = True
    return before, invalidated


def _same_provenance(provenance, overrides, check):
    return (provenance.get("setuptools") == overrides
            and provenance.get("toolchain") == check.signature())


def _record_outputs(ext_root, build_lib, env, inputs, config, before, previous):
    from jittor.compat.shim import cpp_extension

    cache_root = build_lib.parents[3]
    check = cpp_extension._ToolchainCheck(cache_root)
    overrides = _setuptools_overrides(env)
    outputs = _output_files(ext_root, cache_root)
    by_name = {}
    for dest in outputs:
        by_name.setdefault(os.path.basename(dest), []).append(dest)

    # Learn package_dir destinations from the actual copies. The filename
    # alone is ambiguous when different packages export the same module.
    pairs = []
    cached = {}
    retired = {}
    managed = set()
    for rel, path in _output_files(build_lib).items():
        state = _file_state(path)
        copies = [dest for dest in by_name.get(os.path.basename(rel), ())
                  if _same_file_contents(path, outputs[dest])]
        if _managed_stamp(check, path):
            managed.update(copies)
        else:
            provenance = _retired_provenance(previous, rel, state)
            untouched = before.get(path) == state and all(
                before.get(outputs[dest]) == _file_state(outputs[dest]) for dest in copies)
            if not copies or (untouched and not _same_provenance(provenance, overrides, check)):
                retired[rel] = dict(provenance, copies={dest: before[outputs[dest]] for dest in copies})
                continue
            cached[rel] = state
        pairs.extend([rel, dest] for dest in copies)

    for dest, path in outputs.items():
        state = _file_state(path)
        if before.get(path) == state:
            continue
        payload = {"root": os.fspath(ext_root), "binary": state}
        if dest not in managed:
            payload["setuptools"] = overrides
        check.write_stamp(path, payload)

    index = build_lib.parent / "plain-outputs.json"
    if pairs or index.exists():
        cpp_extension._atomic_write_json(index, {
            "toolchain": check.signature(), "setuptools": overrides,
            "inputs": inputs, "config": config, "cached": cached, "outputs": pairs, "retired": retired,
        })


def _build_mode(ext: NativeExtension, env: Optional[dict] = None, *,
                force=False, build_lib=None) -> str:
    if force:
        return "force"
    from jittor.compat.shim import cpp_extension

    root = pathlib.Path(ext.root).resolve()
    if build_lib is None:
        _, build_lib = _setuptools_build_dirs(root, env)
    cache_root = build_lib.parents[3]
    check = cpp_extension._ToolchainCheck(cache_root)
    overrides = _setuptools_overrides(env if env is not None else os.environ)
    outputs = _output_files(root, cache_root)
    manifest = _read_manifest(build_lib)
    destinations = {}
    for rel, dest in manifest.get("outputs", ()):
        destinations.setdefault(rel, []).append(dest)

    # Check every surviving library before deciding that a missing sibling
    # merely needs copying. Setuptools itself only compares timestamps.
    managed = {}
    inactive = set()
    incremental = False
    rebuild_mode = "incremental"
    for rel, path in _output_files(build_lib).items():
        stamp = _managed_stamp(check, path)
        if stamp:
            # BuildExtension owns object invalidation and ignores --force.
            current = stamp["toolchain"] == check.signature()
            for dest in destinations.get(rel, [rel]):
                managed[dest] = path if current else None
            continue
        state = _file_state(path)
        retired = manifest.get("retired", {}).get(rel)
        if isinstance(retired, dict) and retired.get("binary") == state:
            copies = retired.get("copies", {})
            if isinstance(copies, dict):
                inactive.update(dest for dest in copies.keys() & outputs.keys()
                                if copies[dest] == _file_state(outputs[dest]))
            # An unchanged project can still skip. Any invocation of setup.py
            # could reactivate this library and copy it without recompiling.
            if not _same_provenance(retired, overrides, check):
                rebuild_mode = "force"
            continue
        if (rel not in destinations or manifest["cached"].get(rel) != state
                or manifest.get("setuptools") != overrides
                or manifest.get("toolchain") != check.signature()):
            return "force"

    expected = {dest for copies in destinations.values() for dest in copies}
    for dest in (outputs.keys() - inactive) | expected | managed.keys():
        path = root / dest
        stamp = check.read_stamp(path)
        binary_changed = (dest in outputs and stamp and "binary" in stamp
                          and stamp["binary"] != _file_state(path))
        if dest in managed:
            cached = managed[dest]
            if not cached or dest not in outputs:
                incremental = True
            elif not stamp or stamp["toolchain"] != check.signature() or binary_changed:
                if not _same_file_contents(path, cached):
                    incremental = True
                else:
                    check.write_stamp(path, {"root": ext.root, "mirrored_from": cached,
                                             "binary": _file_state(path)})
            continue
        if stamp and (stamp["toolchain"] != check.signature() or binary_changed
                      or stamp.get("setuptools", {}) != overrides):
            return "force"
        if not stamp or dest not in outputs:
            incremental = True

    if incremental or not outputs:
        return rebuild_mode
    if manifest:
        snapshot = _input_state(ext)
        config = _config_state(ext)
        if (snapshot is None or manifest.get("inputs") != snapshot
                or config is None or manifest.get("config") != config):
            return rebuild_mode
        return "skip"

    # Standalone and legacy source stamps have no setup input snapshot.
    inputs = _extension_inputs(ext)
    newest_input = _newest_mtime(inputs)
    newest_output = _newest_mtime(list(outputs.values()))
    if inputs and (newest_input is None or newest_output is None or newest_output < newest_input):
        return "incremental"
    return "skip"


def _needs_build(ext: NativeExtension, env: Optional[dict] = None) -> bool:
    with _build_lock(pathlib.Path(ext.root).resolve()):
        return _build_mode(ext, env) != "skip"


def _build_timeout_seconds() -> Optional[float]:
    raw = os.environ.get("JITTOR_TORCH_EXT_BUILD_TIMEOUT", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def build_extension_dirs(
    extensions: Sequence[Union[NativeExtension, str, os.PathLike]],
    env: Optional[dict] = None,
    force: bool = False,
    verbose: bool = True,
) -> List[str]:
    """Build setuptools native extension directories with the active Python."""

    built: List[str] = []
    for raw in extensions:
        ext = _extension_from_user_item(raw)
        if ext is None:
            continue
        if not ext.setup_py:
            _log(verbose, "skip native extension without setup.py: %s" % ext.root)
            continue
        child_env = (env or os.environ).copy()
        ext_root = pathlib.Path(ext.root).resolve()
        build_temp_path, build_lib_path = _setuptools_build_dirs(ext_root, child_env)
        build_root = build_lib_path.parents[3]
        child_env["JITTOR_TORCH_EXTENSIONS_DIR"] = os.fspath(build_root)
        with _build_lock(ext_root):
            mode = _build_mode(ext, child_env, force=force, build_lib=build_lib_path)
            if mode == "skip":
                _log(verbose, "extension up-to-date: %s" % ext.root)
                continue
            _log(verbose, "build_ext: %s" % ext.root)
            build_temp = _ensure_dir(build_temp_path)
            build_lib = _ensure_dir(build_lib_path)
            # setup.py may import torch before any outputs exist. Its shim must
            # not start another automatic build of the same extension.
            child_env["JITTOR_TORCH_SKIP_EXT_BUILD"] = "1"
            cmd = [
                sys.executable,
                os.path.basename(ext.setup_py),
                "build_ext",
                "--inplace",
                "--build-temp",
                os.fspath(build_temp),
                "--build-lib",
                os.fspath(build_lib),
            ]
            inputs = _input_state(ext)
            config = _config_state(ext)
            previous = _read_manifest(build_lib)
            before, invalidated = _prepare_outputs(ext_root, build_lib, config, previous)
            if mode == "force" or invalidated:
                cmd.append("--force")
            try:
                subprocess.run(
                    cmd,
                    cwd=ext.root,
                    env=child_env,
                    check=True,
                    timeout=_build_timeout_seconds(),
                )
            except subprocess.TimeoutExpired:
                if force or _build_mode(ext, child_env, build_lib=build_lib) != "skip":
                    raise
                _log(verbose, "build_ext timed out after usable outputs were produced: %s" % ext.root)
            _record_outputs(ext_root, build_lib, child_env, inputs, config, before, previous)
        built.append(ext.root)
    return built
