"""Module-level utility APIs; installation only publishes their namespace."""
import collections.abc as _collections_abc
import operator as _operator
import weakref as _weakref
from collections import OrderedDict, defaultdict, deque, namedtuple
import json
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt
from tqdm import tqdm as _tqdm_hub

from ..context import get_install_context, registry_for
from ..fidelity import Fidelity, register_api_bindings, register_fidelity
from .. import benchmark as _torch_benchmark
from .. import profiler as _torch_profiler

from ..grad_scaler import _GradScaler
from ..amp import (
    autocast as _autocast,
    autocast_decorator as _autocast_decorator,
    custom_fwd as _custom_fwd,
    custom_bwd as _custom_bwd,
    cuda_custom_fwd as _cuda_custom_fwd,
    cuda_custom_bwd as _cuda_custom_bwd,
    is_autocast_available as _is_autocast_available,
    amp_definitely_not_available as _amp_definitely_not_available,
    _amp_cast,
    _CudaAutocast, _CpuAutocast, _CudaGradScaler, _CpuGradScaler,
    OptState as _OptState,
)
from ..library import Tag
from ..nested import (
    _torch_make_parameter,
)
from ...diagnostics import EXPECTED, swallowed

_TORCH_PROFILER_NAMES = ("ProfilerActivity", "ProfilerAction", "profile", "schedule",
                         "tensorboard_trace_handler", "record_function", "kineto_available")


def _is_compiling():
    """Whether a Jittor step capture is currently tracing executable work."""
    from jittor._runtime.step_capture import tracing
    return tracing()


def _install_external_adapter(ctx, entry_point):
    from ...module_patcher import install_module_patches
    from ...transaction import active_transaction
    return install_module_patches(
        transaction=active_transaction(ctx),
        expected_entry_points=(entry_point,),
    )


def _install_flash_attn_shim(registry=None):
    """Register the Jittor-backed flash_attn stub for the bare jittor path."""
    _modules = registry_for(jt, registry).module_map
    import importlib.util as _ilu
    import os as _os
    torch_mod = _modules.get("torch")
    if torch_mod is not None and torch_mod is not jt:
        # When the deployed `import torch` shim imports jittor, the `torch`
        # package body is still half-built. The optional flash_attn stub imports
        # torch.nn.functional, so importing it at that point can abort the core
        # torch_compat install. deploy.py installs a normal flash_attn package
        # for that path; only register this direct stub for `import jittor as
        # torch` flows.
        return
    mod = _modules.get("flash_attn")
    if mod is not None and getattr(mod, "_jittor_flash_attn_stub", False):
        return
    from jittor.compat.shim import deploy as _shim_deploy

    src = _os.path.join(
        _shim_deploy.resources_root(),
        "stubs",
        "flash_attn",
        "__init__.py",
    )
    if not _os.path.isfile(src):
        return
    spec = _ilu.spec_from_file_location("flash_attn", src)
    shim = _ilu.module_from_spec(spec)
    old_flash = _modules.get("flash_attn")
    _modules["flash_attn"] = shim
    _modules["torch"] = jt
    try:
        spec.loader.exec_module(shim)
    except EXPECTED as exc:
        swallowed("torch/installers/utilities.py _install_flash_attn_shim: spec.loader.exec_module(shim)", exc)
        if old_flash is None:
            _modules.pop("flash_attn", None)
        else:
            _modules["flash_attn"] = old_flash
        raise
    shim._jittor_flash_attn_stub = True


import contextlib as _ctxlib_utils
import os
import os as _os_hub
import types as _types2
import urllib.request as _urlreq_hub
from urllib.parse import urlparse as _urlparse_hub


def _utilities_context():
    return get_install_context(jt)


def _has_triton_package():
    """Whether the real Triton compiler is available to Jittor's bridge."""
    from jittor.compat.triton.backend import real_triton

    return real_triton() is not None


def _has_triton():
    """Whether that compiler can launch through Jittor on this CUDA host."""
    from jittor.compat.triton.backend import is_available

    return is_available()


class _NodeDef:
    def __init__(self, flatten_fn, unflatten_fn, flatten_with_keys_fn=None):
        self.flatten_fn = flatten_fn
        self.unflatten_fn = unflatten_fn
        self.flatten_with_keys_fn = flatten_with_keys_fn


class FunctionalTensor:
    """Annotation placeholder; no functionalization semantics."""


def _api_is_fbcode():
    """Return False: this runtime is not Meta's internal fbcode environment."""
    return False


class OrderedSet(_collections_abc.MutableSet):
    """Insertion-ordered mutable set matching ``torch.utils._ordered_set.OrderedSet``."""

    __slots__ = ("_dict",)

    def __init__(self, iterable=None):
        self._dict = dict.fromkeys(iterable) if iterable is not None else {}

    @staticmethod
    def _from_dict(dict_inp):
        result = OrderedSet()
        result._dict = dict_inp
        return result

    def __contains__(self, elem):
        return elem in self._dict

    def __iter__(self):
        return iter(self._dict)

    def __len__(self):
        return len(self._dict)

    def __reversed__(self):
        return reversed(self._dict)

    def add(self, elem):
        self._dict[elem] = None

    def discard(self, elem):
        self._dict.pop(elem, None)

    def clear(self):
        self._dict.clear()

    @classmethod
    def _wrap_iter_in_set(cls, other):
        if not isinstance(other, _collections_abc.Set) and isinstance(other, _collections_abc.Iterable):
            return cls(other)
        return other

    def pop(self):
        if not self:
            raise KeyError("pop from an empty set")
        return self._dict.popitem()[0]

    def copy(self):
        return OrderedSet._from_dict(self._dict.copy())

    def update(self, *others):
        for other in others:
            for elem in other:
                self._dict[elem] = None

    def difference_update(self, *others):
        for other in others:
            self -= other

    def intersection_update(self, *others):
        for other in others:
            other_set = other if isinstance(other, (set, frozenset, OrderedSet)) else set(other)
            self._dict = {k: None for k in self._dict if k in other_set}

    def union(self, *others):
        res = self.copy()
        res.update(*others)
        return res

    def intersection(self, *others):
        res = self.copy()
        res.intersection_update(*others)
        return res

    def difference(self, *others):
        res = self.copy()
        res.difference_update(*others)
        return res

    def issubset(self, other):
        return self <= self._wrap_iter_in_set(other)

    def issuperset(self, other):
        return self >= self._wrap_iter_in_set(other)

    def symmetric_difference(self, other):
        return self ^ other

    def symmetric_difference_update(self, other):
        self ^= other

    def __repr__(self):
        if not self._dict:
            return "OrderedSet()"
        return "OrderedSet(%r)" % (list(self._dict.keys()),)

    def __eq__(self, other):
        if isinstance(other, OrderedSet):
            return len(self._dict) == len(other._dict) and self._dict.keys() == other._dict.keys()
        if isinstance(other, (set, frozenset, _collections_abc.Set)):
            return self._dict.keys() == other
        return NotImplemented


class WeakIdRef(_weakref.ref):
    """Weak reference hashed and compared by referent identity."""

    __slots__ = ("_id",)

    def __new__(cls, key, callback=None):
        self = super().__new__(cls, key, callback)
        self._id = id(key)
        return self

    def __init__(self, key, callback=None):
        pass

    def __call__(self):
        return super().__call__()

    def __hash__(self):
        return self._id

    def __eq__(self, other):
        a = self()
        b = other() if isinstance(other, WeakIdRef) else None
        if a is not None and b is not None:
            return a is b
        return self is other


class TensorWeakRef:
    def __init__(self, tensor):
        if not isinstance(tensor, jt.Var):
            raise AssertionError(f"expected torch.Tensor, got {type(tensor)}.")
        self.ref = _weakref.ref(tensor)

    def __call__(self):
        return self.ref()


class WeakIdKeyDictionary(_collections_abc.MutableMapping):
    """Weak key dictionary keyed by object identity, matching ``torch.utils.weak.WeakIdKeyDictionary``."""

    def __init__(self, dict=None, ref_type=WeakIdRef):
        self.data = {}
        self.ref_type = ref_type
        self._remove = self._make_remove()
        if dict is not None:
            self.update(dict)

    def __repr__(self):
        return f"<{type(self).__name__} at {id(self):#x}>"

    def __eq__(self, other):
        if not isinstance(other, _collections_abc.Mapping):
            return NotImplemented
        return {id(k): v for k, v in self.items()} == {id(k): v for k, v in other.items()}

    def _make_remove(self):
        self_ref = _weakref.ref(self)

        def remove(k):
            d = self_ref()
            if d is not None:
                d.data.pop(k, None)

        return remove

    def __delitem__(self, key):
        del self.data[self.ref_type(key)]

    def __getitem__(self, key):
        return self.data[self.ref_type(key)]

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        for ref in list(self.data.keys()):
            obj = ref()
            if obj is not None:
                yield obj

    def __contains__(self, key):
        try:
            wr = self.ref_type(key)
        except TypeError:
            return False
        return wr in self.data

    def __setitem__(self, key, value):
        self.data[self.ref_type(key, self._remove)] = value

    def copy(self):
        new = WeakIdKeyDictionary(ref_type=self.ref_type)
        for key, value in self.items():
            new[key] = value
        return new

    __copy__ = copy

    def __deepcopy__(self, memo):
        from copy import deepcopy
        new = type(self)(ref_type=self.ref_type)
        for key, value in self.items():
            new[key] = deepcopy(value, memo)
        return new

    def popitem(self):
        while True:
            ref, value = self.data.popitem()
            key = ref()
            if key is not None:
                return key, value

    def __ior__(self, other):
        self.update(other)
        return self

    def __or__(self, other):
        if isinstance(other, _collections_abc.Mapping):
            result = self.copy()
            result.update(other)
            return result
        return NotImplemented

    def __ror__(self, other):
        if isinstance(other, _collections_abc.Mapping):
            result = type(self)()
            result.update(other)
            result.update(self)
            return result
        return NotImplemented

    def keyrefs(self):
        return list(self.data.keys())


class Thunk:
    """Lazy one-shot computation wrapper matching ``torch.utils._thunk.Thunk``."""

    __slots__ = ("f", "r")

    def __init__(self, f):
        self.f = f
        self.r = None

    def force(self):
        if self.f is not None:
            self.r = self.f()
            self.f = None
        return self.r

    def has_computed(self):
        return self.f is None


def _device_constructors():
    """Return the frozenset of tensor-creation factory functions on ``torch``."""
    target = _utilities_context().target_namespace
    names = (
        "empty", "empty_strided", "empty_quantized", "zeros", "ones", "full",
        "rand", "randn", "randint", "randperm", "arange", "range",
        "linspace", "logspace", "eye", "tensor", "as_tensor", "scalar_tensor",
        "sparse_coo_tensor", "tril_indices", "triu_indices",
        "bartlett_window", "blackman_window", "hamming_window",
        "hann_window", "kaiser_window", "normal",
    )
    return frozenset(
        getattr(target, name) for name in names if hasattr(target, name)
    )



def _set_obj_state(obj, state):
    """Restore pickled object state (dict or (dict, slots) tuple), matching torch._utils."""
    if isinstance(state, tuple):
        if len(state) != 2:
            raise RuntimeError("Invalid state tuple length %d" % len(state))
        obj_state, slot_state = state
    else:
        obj_state, slot_state = state, None
    if obj_state:
        obj.__dict__.update(obj_state)
    if slot_state:
        for k, v in slot_state.items():
            setattr(obj, k, v)
    return obj


def _flatten_dense_tensors(tensors):
    tensors = list(tensors)
    if len(tensors) == 1:
        return tensors[0].reshape(-1).clone()
    return jt.concat([t.reshape(-1) for t in tensors]) if tensors else jt.array([])


def _unflatten_dense_tensors(flat, tensors):
    outputs, offset = [], 0
    for t in tensors:
        n = 1
        for s in t.shape:
            n *= int(s)
        outputs.append(flat[offset:offset + n].reshape(t.shape))
        offset += n
    return outputs


def _take_tensors(tensors, size_limit):
    buckets = {}
    for t in tensors:
        key = _jittor_dtype_name(getattr(t, "dtype", "object"))
        b = buckets.setdefault(key, [[], 0])
        n = int(t.numel()) if hasattr(t, "numel") else 1
        b[0].append(t)
        b[1] += n * 4
        if b[1] >= size_limit:
            yield b[0]
            buckets[key] = [[], 0]
    for b in buckets.values():
        if b[0]:
            yield b[0]


def _get_available_device_type():
    target = _utilities_context().target_namespace
    accelerator = target.accelerator.current_accelerator(check_available=True)
    if accelerator is not None:
        return accelerator.type
    if hasattr(target, "mps") and target.mps.is_available():
        return "mps"
    return None


def _get_device_module(device_type):
    if device_type is None:
        return None
    return getattr(_utilities_context().target_namespace, str(device_type), None)


import re as _re_hub_top
_HUB_DIR_OVERRIDE = None
_HUB_HASH_REGEX = _re_hub_top.compile(r"-([a-f0-9]*)\.")


def _api_hub_get_torch_home():
    default_home = _os_hub.path.join(
        _os_hub.getenv("XDG_CACHE_HOME", "~/.cache"), "torch"
    )
    return _os_hub.path.expanduser(_os_hub.getenv("TORCH_HOME", default_home))


def _hub_dir():
    return _api_hub_get_torch_home()


def _hub_checkpoints_dir():
    path = _os_hub.path.join(_api_hub_get_dir(), "checkpoints")
    _os_hub.makedirs(path, exist_ok=True)
    return path


def _api_hub_set_dir(d):
    global _HUB_DIR_OVERRIDE
    _HUB_DIR_OVERRIDE = _os_hub.path.expanduser(str(d))


def _hub_parse_repo_info(github):
    if ":" in github:
        repo_info, ref = github.split(":", 1)
    else:
        repo_info, ref = github, None
    parts = [p for p in repo_info.strip("/").split("/") if p]
    if len(parts) != 2:
        raise ValueError(f"Invalid GitHub repo specification {github!r}; expected 'owner/repo[:ref]'")
    return parts[0], parts[1], ref


_HUB_IMPORT_LOCK = threading.RLock()
_HUB_OWNERS = {"facebookresearch", "facebookincubator", "pytorch", "fairinternal"}


@contextmanager
def _hub_lock(path):
    import fcntl

    with open(path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _hub_check_trust(root, owner, repo, cache_dir_name, legacy_dir_name, trust_repo):
    if (
        trust_repo is not True
        and trust_repo is not False
        and trust_repo is not None
        and trust_repo != "check"
    ):
        raise ValueError('trust_repo must be True, False, "check" or None')
    owner_name = f"{owner}_{repo}"
    path = root / "trusted_list"
    with _hub_lock(root / ".trusted_list.lock"):
        if not path.exists():
            path.touch()
        trusted_repos = tuple(
            line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        )
        trusted_repos_legacy = set(next(_os_hub.walk(str(root)))[1])
        is_trusted = (
            owner_name in trusted_repos
            or cache_dir_name in trusted_repos_legacy
            or legacy_dir_name in trusted_repos_legacy
            or owner.lower() in _HUB_OWNERS
        )
        if (trust_repo is False) or (trust_repo in ("check", None) and not is_trusted):
            response = input(
                f"The repository {owner_name} does not belong to the list of "
                "trusted repositories and as such cannot be downloaded. Do you "
                "trust this repository and wish to add it to the trusted list "
                "of repositories (y/N)?"
            )
            if response.lower() in ("y", "yes"):
                if is_trusted:
                    print("The repository is already trusted.")
            elif response.lower() in ("n", "no", ""):
                raise Exception("Untrusted repository.")
            else:
                raise ValueError(f"Unrecognized response {response}.")
        if not is_trusted:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(owner_name + "\n")


def _hub_github_api(owner, repo, suffix=""):
    req = _urlreq_hub.Request(
        f"https://api.github.com/repos/{owner}/{repo}{suffix}",
        headers={"User-Agent": "jittor-torch-hub"},
    )
    with _urlreq_hub.urlopen(req, timeout=10) as resp:
        return json.load(resp)


def _hub_validate_ref(owner, repo, ref):
    # A commit lookup alone also finds commits from forks. Only accept refs
    # published by the owner, and download the resolved SHA to avoid ref races.
    for kind in ("branches", "tags"):
        page = 1
        while True:
            entries = _hub_github_api(owner, repo, f"/{kind}?per_page=100&page={page}")
            for entry in entries:
                sha = entry["commit"]["sha"]
                if entry["name"] == ref or (len(ref) >= 7 and sha.startswith(ref)):
                    return sha
            if len(entries) < 100:
                break
            page += 1
    raise ValueError(f"Ref {ref!r} is not a branch or tag of {owner}/{repo}")


def _hub_publish(root, cached, url, verbose, verified_sha):
    import zipfile

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / "repo.zip"
        _download_url_to_file(url, str(archive), progress=verbose)
        unpacked = Path(tmp) / "unpacked"
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(unpacked)
        entries = list(unpacked.iterdir()) if unpacked.exists() else []
        if len(entries) != 1 or not (entries[0] / "hubconf.py").is_file():
            raise RuntimeError("Invalid GitHub archive, expected a single root with hubconf.py")
        # An unchecked archive must never masquerade as a verified cache hit.
        (entries[0] / ".hub-verified-sha").write_text(verified_sha or "", encoding="ascii")
        previous = Path(tmp) / "previous"
        if cached.exists():
            cached.replace(previous)
        try:
            entries[0].replace(cached)
        finally:
            if not cached.exists() and previous.exists():
                previous.replace(cached)


@contextmanager
def _hub_repo(repo_or_dir, source, force_reload, verbose, trust_repo, skip_validation):
    import re
    from urllib.parse import quote

    source = str(source).lower()
    if source == "local":
        repo_dir = Path(repo_or_dir).expanduser().resolve()
        if not repo_dir.is_dir():
            raise FileNotFoundError(f"Local torch.hub repo directory does not exist: {repo_dir}")
        with _hub_import_scope(repo_dir) as module:
            yield module
        return
    if source != "github":
        raise ValueError(f"Unknown torch.hub source {source!r}")
    owner, repo, ref = _hub_parse_repo_info(str(repo_or_dir))
    if (not re.fullmatch(r"[a-zA-Z0-9-]+", owner) or not re.fullmatch(r"[\w.-]+", repo)
            or repo in (".", "..")):
        raise ValueError("Invalid GitHub owner or repository")
    root = Path(_api_hub_get_dir()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if ref is None:
        ref = next((b for b in ("main", "master")
                    if not force_reload and (root / f"{owner}_{repo}_{b}" / "hubconf.py").is_file()), None)
        if ref is None:
            ref = _hub_github_api(owner, repo)["default_branch"]
    if not ref or any(part in ("", ".", "..") for part in ref.split("/")):
        raise ValueError("Invalid GitHub ref")
    # Escape separators so a repo/ref pair cannot alias a different cache key.
    cache_ref = quote(ref, safe="").replace("_", "%5F")
    cached = root / f"{owner}_{repo}_{cache_ref}"
    legacy_name = f"{owner}_{repo}_{ref.replace('/', '_')}"
    _hub_check_trust(root, owner, repo, cached.name, legacy_name, trust_repo)
    with _hub_lock(root / f".{cached.name}.lock"):
        verified = None if skip_validation else _hub_validate_ref(owner, repo, ref)
        marker = cached / ".hub-verified-sha"
        stale = verified is not None and (not marker.is_file() or marker.read_text() != verified)
        if force_reload or stale or not (cached / "hubconf.py").is_file():
            revision = verified or quote(ref, safe="/")
            url = f"https://github.com/{owner}/{repo}/zipball/{revision}"
            _hub_publish(root, cached, url, verbose, verified)
        with _hub_import_scope(cached) as module:
            yield module


@contextmanager
def _hub_import_scope(repo_dir):
    import sys as _sys_hub

    # Imports inside entrypoints need the same scope as hubconf itself.
    with _HUB_IMPORT_LOCK:
        original_path = _sys_hub.path
        path = original_path[:]
        names = {p.stem if p.is_file() else p.name for p in repo_dir.iterdir()
                 if p.suffix == ".py" or (p.is_dir() and p.name.isidentifier())}
        saved = {k: v for k, v in _sys_hub.modules.copy().items() if k.partition(".")[0] in names}
        cleanup = names
        try:
            for name in saved:
                _sys_hub.modules.pop(name, None)
            _sys_hub.path.insert(0, str(repo_dir))
            yield _hub_load_hubconf(repo_dir)
            # A returned model may import submodules lazily via its package's
            # __path__. Keep successful imports unless they displaced a package.
            cleanup = {key.partition(".")[0] for key in saved}
        finally:
            _sys_hub.path = original_path
            _sys_hub.path[:] = path
            for name in tuple(_sys_hub.modules):
                if name.partition(".")[0] in cleanup:
                    _sys_hub.modules.pop(name, None)
            _sys_hub.modules.update(saved)


def _hub_load_hubconf(repo_dir):
    import importlib as _importlib_hub
    import importlib.util as _importlib_util_hub
    hubconf_path = _os_hub.path.join(repo_dir, "hubconf.py")
    if not _os_hub.path.isfile(hubconf_path):
        raise FileNotFoundError(f"hubconf.py not found in {repo_dir}")

    spec = _importlib_util_hub.spec_from_file_location("hubconf", hubconf_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {hubconf_path}")
    hub_module = _importlib_util_hub.module_from_spec(spec)
    spec.loader.exec_module(hub_module)

    deps = getattr(hub_module, "dependencies", None)
    if deps:
        missing = []
        for dep in deps:
            try:
                _importlib_hub.import_module(dep)
            except ImportError:
                missing.append(dep)
        if missing:
            raise RuntimeError(f"Missing dependencies for torch.hub repo {repo_dir}: {', '.join(missing)}")
    return hub_module


def _api_hub_list(github, force_reload=False, skip_validation=False, trust_repo="check", verbose=True):
    with _hub_repo(github, "github", force_reload, verbose, trust_repo, skip_validation) as module:
        return sorted(name for name, obj in vars(module).items() if not name.startswith("_") and callable(obj))


def _hub_entry(module, model, source):
    entry = getattr(module, model, None)
    if not callable(entry):
        raise RuntimeError(f"Cannot find callable {model!r} in hubconf.py of {source!r}")
    return entry


def _api_hub_help(github, model, force_reload=False, skip_validation=False, trust_repo="check"):
    with _hub_repo(github, "github", force_reload, False, trust_repo, skip_validation) as module:
        return _hub_entry(module, model, github).__doc__ or ""


def _api_hub_load(repo_or_dir, model, *args, source="github", trust_repo="check",
                  force_reload=False, verbose=True, skip_validation=False, **kwargs):
    with _hub_repo(repo_or_dir, source, force_reload, verbose, trust_repo, skip_validation) as module:
        return _hub_entry(module, model, repo_or_dir)(*args, **kwargs)


def _download_url_to_file(url, dst, hash_prefix=None, progress=True):
    import hashlib as _hashlib_hub
    import shutil as _shutil_hub

    dst_expanded = _os_hub.path.expanduser(str(dst))
    dst_dir = _os_hub.path.dirname(_os_hub.path.abspath(dst_expanded))
    req = _urlreq_hub.Request(url, headers={"User-Agent": "torch.hub"})
    u = _urlreq_hub.urlopen(req)
    f = tempfile.NamedTemporaryFile(delete=False, dir=dst_dir)
    sha256 = _hashlib_hub.sha256() if hash_prefix is not None else None
    try:
        while True:
            buffer = u.read(8192)
            if len(buffer) == 0:
                break
            f.write(buffer)
            if sha256 is not None:
                sha256.update(buffer)
        f.close()
        u.close()
        if sha256 is not None:
            digest = sha256.hexdigest()
            if digest[:len(hash_prefix)] != hash_prefix:
                raise RuntimeError(
                    f'invalid hash value (expected "{hash_prefix}", got "{digest}")'
                )
        _shutil_hub.move(f.name, dst_expanded)
    finally:
        f.close()
        u.close()
        if _os_hub.path.exists(f.name):
            _os_hub.remove(f.name)


def _load_state_dict_from_url(url, model_dir=None, map_location=None, progress=True,
                              check_hash=False, file_name=None, weights_only=False):
    import sys as _sys_dl

    if model_dir is None:
        model_dir = _hub_checkpoints_dir()
    _os_hub.makedirs(model_dir, exist_ok=True)
    parts = _urlparse_hub(url)
    filename = file_name or _os_hub.path.basename(parts.path)
    cached_file = _os_hub.path.join(model_dir, filename)
    if not _os_hub.path.exists(cached_file):
        _sys_dl.stdout.write(f'Downloading: "{url}" to {cached_file}\n')
        hash_prefix = None
        if check_hash:
            r = _HUB_HASH_REGEX.search(filename)
            hash_prefix = r.group(1) if r else None
        _download_url_to_file(url, cached_file, hash_prefix, progress=progress)
    return _utilities_context().target_namespace.load(cached_file, map_location=map_location, weights_only=weights_only)


class _HParamSummary:
    """Structured fallback summary container when tensorboardX/tensorboard is absent."""

    def __init__(self, tag, data):
        self.tag = tag
        self.data = data

    def __repr__(self):
        return f"_HParamSummary(tag={self.tag!r}, data={self.data!r})"


def _tensorboard_summary_hparams(hparam_dict=None, metric_dict=None, hparam_domain_discrete=None, run_name=None):
    """``torch.utils.tensorboard.summary.hparams``."""
    try:
        from tensorboardX.summary import hparams as _real_hparams
        return _real_hparams(
            hparam_dict=hparam_dict,
            metric_dict=metric_dict,
            hparam_domain_discrete=hparam_domain_discrete,
            run_name=run_name,
        )
    except EXPECTED as exc:
        swallowed("torch/installers/utilities.py _tensorboard_summary_hparams: from tensorboardX.summary import hparams", exc)
    if hparam_dict is None or not isinstance(hparam_dict, dict):
        raise TypeError("hparam_dict should be a dictionary")
    if metric_dict is None or not isinstance(metric_dict, dict):
        raise TypeError("metric_dict should be a dictionary")
    exp = _HParamSummary("experiment", {"hparams": dict(hparam_dict), "metrics": dict(metric_dict), "domain_discrete": hparam_domain_discrete})
    ssi = _HParamSummary("session_start_info", {"hparams": dict(hparam_dict), "run_name": run_name})
    sei = _HParamSummary("session_end_info", {"status": "STATUS_SUCCESS"})
    return exp, ssi, sei


class DeviceContext:
    """``torch.utils._device.DeviceContext``: scoped default device override."""

    def __init__(self, device):
        target = get_install_context(jt).target_namespace
        self.device = target.device(device)
        self._prev_device = None

    def __enter__(self):
        target = get_install_context(jt).target_namespace
        self._prev_device = target.get_default_device() if hasattr(target, "get_default_device") else None
        self._flag_scope = jt.flag_scope(use_cuda=int(getattr(jt.flags, "use_cuda", 0)))
        self._flag_scope.__enter__()
        if hasattr(target, "set_default_device"):
            target.set_default_device(self.device)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        target = get_install_context(jt).target_namespace
        try:
            if hasattr(target, "set_default_device"):
                target.set_default_device(self._prev_device if self._prev_device is not None else "cpu")
        finally:
            if getattr(self, "_flag_scope", None) is not None:
                self._flag_scope.__exit__(exc_type, exc_val, exc_tb)
                self._flag_scope = None
        return False


def device_decorator(device, func):
    import functools

    @functools.wraps(func)
    def _wrapped(*args, **kwargs):
        with DeviceContext(device):
            return func(*args, **kwargs)

    return _wrapped


def _real_summary_writer():
    """The genuine tensorboard writer, if one is installed.

    Only tensorboardX is probed: `torch.utils.tensorboard` IS this
    module under the shim, so importing it back would be circular.
    """
    try:
        from tensorboardX import SummaryWriter as _RealWriter
        return _RealWriter
    except EXPECTED as exc:
        swallowed("torch/installers/utilities.py _real_summary_writer: from tensorboardX import SummaryWriter as _RealWriter", exc)
        return None


class SummaryWriter:
    """torch.utils.tensorboard.SummaryWriter.

    Every add_* method used to return None and write nothing, and this
    branch was always taken -- so a training run's entire logging
    output silently vanished while the script reported success.

    Now: delegate to a real writer when one is installed, otherwise
    refuse at construction. Nothing here pretends to log.
    """

    def __new__(cls, *args, **kwargs):
        real = _real_summary_writer()
        if real is not None:
            return real(*args, **kwargs)
        return object.__new__(cls)

    def __init__(self, log_dir=None, comment="", purge_step=None, max_queue=10,
                 flush_secs=120, filename_suffix="", *args, **kwargs):
        from ...stub_policy import unimplemented
        unimplemented(
            "torch.utils.tensorboard.SummaryWriter",
            "accept every add_scalar/add_image/add_graph call and write "
            "nothing, silently discarding the whole training log",
            "Install tensorboardX (or tensorboard) to get a real "
            "writer.")
        self.log_dir = log_dir
        self.comment = comment
        self.purge_step = purge_step
        self.max_queue = max_queue
        self.flush_secs = flush_secs
        self.filename_suffix = filename_suffix
        self.args = args
        self.kwargs = kwargs
    def add_scalar(self, *a, **k): return None
    def add_scalars(self, *a, **k): return None
    def add_image(self, *a, **k): return None
    def add_images(self, *a, **k): return None
    def add_graph(self, *a, **k): return None
    def add_histogram(self, *a, **k): return None
    def add_text(self, *a, **k): return None
    def add_embedding(self, *a, **k): return None
    def flush(self): return None
    def close(self): return None
    def __enter__(self): return self
    def __exit__(self, *exc):
        self.close()
        return False


class _SympyFunctions(_types2.ModuleType):
    """Keep the optional symbolic engine off the normal Torch import path."""

    __all__ = ("FloorDiv", "CleanDiv", "Mod", "ModularIndexing",
               "CeilToInt", "FloorToInt", "RoundToInt", "TruncToInt")

    def __getattr__(self, name):
        if name not in self.__all__:
            raise AttributeError(name)
        from .. import _sympy_functions
        return getattr(_sympy_functions, name)


class _UtilsNS(_types2.ModuleType):
    def __getattr__(self, name):
        full = "torch.utils." + name
        if full in _utilities_context().registry.module_map:
            return _utilities_context().registry.module_map[full]
        raise AttributeError(name)


import dataclasses as _dataclasses


_TREESPEC_DATACLASS_KW = {
    "init": False,
    "frozen": True,
    "eq": True,
    "repr": False,
}
if hasattr(_dataclasses, "KW_ONLY"):
    # ``slots`` was added to dataclasses.dataclass in Python 3.10.  The
    # supported Jittor NPU environment is Python 3.9, where the same
    # immutable record remains valid without the optional storage layout.
    _TREESPEC_DATACLASS_KW["slots"] = True


@_dataclasses.dataclass(**_TREESPEC_DATACLASS_KW)
class TreeSpec:
    type: object
    _context: object
    _children: list
    num_nodes: int = _dataclasses.field(init=False)
    num_leaves: int = _dataclasses.field(init=False)
    num_children: int = _dataclasses.field(init=False)

    def __init__(self, type, context, children_specs):
        object.__setattr__(self, "type", type)
        object.__setattr__(self, "_context", context)
        object.__setattr__(self, "_children", list(children_specs))
        if type is None:
            if context is not None or children_specs:
                raise AssertionError("leaf node should not have a context or children")
            num_nodes, num_leaves, num_children = 1, 1, 0
        else:
            num_nodes = 1 + sum(child.num_nodes for child in self._children)
            num_leaves = sum(child.num_leaves for child in self._children)
            num_children = len(self._children)
        object.__setattr__(self, "num_nodes", num_nodes)
        object.__setattr__(self, "num_leaves", num_leaves)
        object.__setattr__(self, "num_children", num_children)

    @property
    def context(self):
        return self._context

    @property
    def children_specs(self):
        return self._children

    def __repr__(self, indent=0):
        if self.is_leaf():
            return "*"
        prefix = f"TreeSpec({self.type.__name__}, {self.context}, ["
        if self.num_children == 0:
            return prefix + "])"
        child_indent = indent + 2
        first = self._children[0].__repr__(child_indent)
        if self.num_children == 1:
            return prefix + first + "])"
        rest = ",\n" + " " * child_indent
        return prefix + first + rest + rest.join(
            child.__repr__(child_indent) for child in self._children[1:]
        ) + "])"

    def __eq__(self, other):
        if self is other:
            return True
        if type(self) is not type(other):
            return NotImplemented
        return (self.type is other.type and self.context == other.context
                and self.children_specs == other.children_specs)

    def is_leaf(self):
        return self.num_nodes == 1 and self.num_leaves == 1

    def children(self):
        return self._children.copy()

    def child(self, index):
        return self._children[index]

    def unflatten(self, leaves):
        if not isinstance(leaves, (list, tuple)):
            leaves = list(leaves)
        if len(leaves) != self.num_leaves:
            raise ValueError(
                f"treespec.unflatten(leaves): `leaves` has length {len(leaves)} "
                f"but the spec refers to a pytree that holds {self.num_leaves} items ({self})."
            )
        if self.is_leaf():
            return leaves[0]
        nodes = _utilities_context().state["pytree_nodes"]
        children = []
        start = 0
        for child in self._children:
            end = start + child.num_leaves
            children.append(child.unflatten(leaves[start:end]))
            start = end
        return nodes[self.type].unflatten_fn(children, self.context)

    def flatten_up_to(self, tree):
        """Match this prefix, preserving whole subtrees at leaf positions."""
        if self.is_leaf():
            return [tree]
        kind = _get_node_type(tree)
        mappings = (dict, OrderedDict, defaultdict)
        mapping = self.type in mappings and kind in mappings
        if not mapping and kind is not self.type:
            raise ValueError(f"Node type mismatch; expected {self.type}, but got {kind}.")

        if mapping:
            keys = self.context[1] if self.type is defaultdict else self.context
            size = len(tree)
        else:
            node = _utilities_context().state["pytree_nodes"][kind]
            children, context = node.flatten_fn(tree)
            size = len(children)
        arity = len(self.children_specs)
        if size != arity:
            raise ValueError(f"Node arity mismatch; expected {arity}, but got {size}.")
        if mapping:
            missing = set(keys) - tree.keys()
            if missing:
                extra = tree.keys() - set(keys)
                raise ValueError(f"Node keys mismatch; missing key(s): {missing}; extra key(s): {extra}.")
            children = [tree[key] for key in keys]
        elif kind is not deque and context != self.context:
            raise ValueError(f"Node context mismatch for node type {kind}; "
                             f"expected {self.context}, but got {context}.")
        leaves = []
        for spec, child in zip(self.children_specs, children):
            leaves.extend(spec.flatten_up_to(child))
        return leaves

    def __hash__(self):
        if self.type is defaultdict:
            factory, keys = self.context
            context = factory, tuple(keys)
        elif self.type in (dict, OrderedDict):
            context = tuple(self.context)
        elif self.type in (list, tuple, None):
            context = self.context
        else:
            # Custom node contexts may be unhashable. Equal specs still have
            # equal hashes when their context is omitted from the hash.
            context = None
        return hash((self.type, context, tuple(self.children_specs)))


class LeafSpec(TreeSpec):
    __slots__ = ()

    def __init__(self):
        super().__init__(None, None, [])

    def __repr__(self, indent=0):
        return "*"


_LEAF_SPEC = LeafSpec()


class MappingKey:
    def __init__(self, key):
        self.key = key
    def __hash__(self):
        return hash(self.key)
    def __eq__(self, other):
        return isinstance(other, MappingKey) and self.key == other.key
    def __repr__(self):
        return f"MappingKey(key={self.key!r})"
    def __str__(self):
        return f"[{self.key!r}]"
    def get(self, parent):
        return parent[self.key]


class SequenceKey:
    def __init__(self, idx):
        self.idx = idx
    def __hash__(self):
        return hash(self.idx)
    def __eq__(self, other):
        return isinstance(other, SequenceKey) and self.idx == other.idx
    def __repr__(self):
        return f"SequenceKey(idx={self.idx!r})"
    def __str__(self):
        return f"[{self.idx}]"
    def get(self, parent):
        return parent[self.idx]


class GetAttrKey:
    def __init__(self, name):
        self.name = name
    def __hash__(self):
        return hash(self.name)
    def __eq__(self, other):
        return isinstance(other, GetAttrKey) and self.name == other.name
    def __repr__(self):
        return f"GetAttrKey(name={self.name!r})"
    def __str__(self):
        return "." + str(self.name)
    def get(self, parent):
        return getattr(parent, self.name)


def _list_flatten(x):
    return list(x), None


def _list_unflatten(values, context):
    return list(values)


def _list_flatten_with_keys(x):
    return [(SequenceKey(i), v) for i, v in enumerate(x)], None


def _tuple_flatten(x):
    return list(x), None


def _dict_flatten(x):
    keys = list(x.keys())
    return [x[k] for k in keys], keys


def _dict_flatten_with_keys(x):
    return [(MappingKey(k), v) for k, v in x.items()], list(x)


def _dict_unflatten(values, context):
    return dict(zip(context, values))


def _tuple_unflatten(values, context):
    return tuple(values)


def _ordereddict_unflatten(values, context):
    return OrderedDict(zip(context, values))


def _defaultdict_flatten(x):
    return list(x.values()), (x.default_factory, list(x))


def _defaultdict_flatten_with_keys(x):
    return [(MappingKey(k), v) for k, v in x.items()], (x.default_factory, list(x))


def _defaultdict_unflatten(values, context):
    factory, keys = context
    return defaultdict(factory, zip(keys, values))


def _namedtuple_flatten(x):
    return list(x), type(x)


def _namedtuple_flatten_with_keys(x):
    return [(GetAttrKey(name), value) for name, value in zip(x._fields, x)], type(x)


def _namedtuple_unflatten(values, context):
    return context(*values)


def _deque_flatten(x):
    return list(x), x.maxlen


def _deque_flatten_with_keys(x):
    return [(SequenceKey(i), value) for i, value in enumerate(x)], x.maxlen


def _deque_unflatten(values, context):
    return deque(values, maxlen=context)


def _get_node_type(x):
    cls = type(x)
    if isinstance(x, tuple) and hasattr(cls, "_fields") and hasattr(cls, "_make"):
        return namedtuple
    return cls


def _tree_is_leaf(tree, is_leaf=None):
    if is_leaf is not None and is_leaf(tree):
        return True
    return _get_node_type(tree) not in _utilities_context().state["pytree_nodes"]


def _treespec_dumps(treespec, protocol=None):
    if not isinstance(treespec, (TreeSpec, LeafSpec)):
        raise TypeError("treespec must be a TreeSpec")
    if protocol is not None and protocol != 1:
        raise ValueError(f"Unknown protocol {protocol}. Available protocols: [1]")
    nodes = _utilities_context().state["pytree_nodes"]
    builtin_names = {list: "builtins.list", tuple: "builtins.tuple",
                     dict: "builtins.dict", OrderedDict: "collections.OrderedDict",
                     defaultdict: "collections.defaultdict", deque: "collections.deque"}

    def encode(spec):
        if isinstance(spec, LeafSpec):
            return {"type": None, "context": None, "children_spec": []}
        if not isinstance(spec, TreeSpec):
            raise TypeError("TreeSpec children must be TreeSpecs")
        node = nodes.get(spec.type)
        name = getattr(node, "serialized_type_name", None) or builtin_names.get(spec.type)
        if name is None:
            raise NotImplementedError("No registered serialization name for %s" % spec.type)
        convert = getattr(node, "to_dumpable_context", None)
        if convert is not None:
            context = convert(spec.context)
        elif spec.type is defaultdict:
            factory, keys = spec.context
            context = {"default_factory_module": factory.__module__,
                       "default_factory_name": factory.__qualname__, "dict_context": keys}
        else:
            context = json.dumps(spec.context)
        return {"type": name, "context": context,
                "children_spec": [encode(child) for child in spec.children_specs]}

    return json.dumps([1, encode(treespec)])


def _treespec_loads(serialized):
    """Deserialize a ``TreeSpec`` JSON string produced by ``treespec_dumps``."""
    import importlib
    raw = json.loads(serialized)
    if not isinstance(raw, list) or len(raw) != 2 or raw[0] != 1:
        raise ValueError(f"Unsupported serialized TreeSpec format: {raw!r}")
    nodes = _utilities_context().state["pytree_nodes"]
    builtin_types = {
        "builtins.list": list,
        "builtins.tuple": tuple,
        "builtins.dict": dict,
        "collections.OrderedDict": OrderedDict,
        "collections.defaultdict": defaultdict,
        "collections.deque": deque,
    }
    by_name = dict(builtin_types)
    for node_cls, node_def in nodes.items():
        sname = getattr(node_def, "serialized_type_name", None)
        if sname:
            by_name[sname] = node_cls

    def decode(data):
        tname = data["type"]
        if tname is None:
            return _LEAF_SPEC
        node_cls = by_name.get(tname)
        if node_cls is None:
            raise NotImplementedError(f"Unknown serialized TreeSpec type: {tname!r}")
        node_def = nodes.get(node_cls)
        from_dump = getattr(node_def, "from_dumpable_context", None)
        raw_ctx = data["context"]
        if from_dump is not None:
            ctx = from_dump(raw_ctx)
        elif node_cls is defaultdict and isinstance(raw_ctx, dict):
            mod = importlib.import_module(raw_ctx["default_factory_module"])
            factory = getattr(mod, raw_ctx["default_factory_name"])
            ctx = (factory, raw_ctx["dict_context"])
        elif isinstance(raw_ctx, str):
            ctx = json.loads(raw_ctx)
        else:
            ctx = raw_ctx
        children = [decode(c) for c in data["children_spec"]]
        return TreeSpec(node_cls, ctx, children)

    return decode(raw[1])


def _broadcast_to_and_flatten(tree, treespec, is_leaf=None):
    """Prefix-broadcast ``tree`` to match ``treespec`` and return flattened leaves, or ``None``."""
    if _tree_is_leaf(tree, is_leaf):
        return [tree] * getattr(treespec, "num_leaves", 1)
    if isinstance(treespec, LeafSpec):
        return None
    node_type = _get_node_type(tree)
    if node_type is not treespec.type:
        return None
    nodes = _utilities_context().state["pytree_nodes"]
    node_def = nodes.get(node_type)
    if node_def is None:
        return None
    children, context = node_def.flatten_fn(tree)
    if context != treespec.context or len(children) != len(treespec.children_specs):
        return None
    out = []
    for child, child_spec in zip(children, treespec.children_specs):
        sub = _broadcast_to_and_flatten(child, child_spec, is_leaf)
        if sub is None:
            return None
        out.extend(sub)
    return out


def _tree_flatten(tree, is_leaf=None):
    nodes = _utilities_context().state["pytree_nodes"]
    leaves = []

    def rec(value):
        node_type = _get_node_type(value)
        if (is_leaf is not None and is_leaf(value)) or node_type not in nodes:
            leaves.append(value)
            return _LEAF_SPEC
        children, context = nodes[node_type].flatten_fn(value)
        return TreeSpec(node_type, context, [rec(child) for child in children])

    return leaves, rec(tree)


def _tree_unflatten(leaves, treespec):
    spec = treespec
    if not isinstance(spec, (TreeSpec, LeafSpec)):
        if not isinstance(leaves, (TreeSpec, LeafSpec)):
            raise TypeError("Expected `treespec` to be an instance of PyTreeSpec "
                            f"but got item of type {type(spec)}.")
        leaves, spec = spec, leaves
    values = list(leaves)
    position = 0
    nodes = _utilities_context().state["pytree_nodes"]

    def rec(s):
        nonlocal position
        if isinstance(s, LeafSpec):
            if position == len(values):
                raise ValueError("Too few leaves for the TreeSpec")
            value = values[position]
            position += 1
            return value
        children = [rec(c) for c in s.children_specs]
        return nodes[s.type].unflatten_fn(children, s.context)

    result = rec(spec)
    if position != len(values):
        raise ValueError("Too many leaves for the TreeSpec")
    return result


def _tree_flatten_with_path(tree, is_leaf=None):
    nodes = _utilities_context().state["pytree_nodes"]
    leaves = []

    def rec(value, path):
        node_type = _get_node_type(value)
        if (is_leaf is not None and is_leaf(value)) or node_type not in nodes:
            leaves.append((path, value))
            return _LEAF_SPEC
        node = nodes[node_type]
        if node.flatten_with_keys_fn is None:
            raise ValueError("No flatten_with_keys_fn registered for " + str(node_type))
        children, context = node.flatten_with_keys_fn(value)
        specs = [rec(child, path + (key,)) for key, child in children]
        return TreeSpec(node_type, context, specs)

    spec = rec(tree, ())
    return leaves, spec


def _tree_map(f, tree, *rests, is_leaf=None):
    leaves, spec = _tree_flatten(tree, is_leaf)
    others = [spec.flatten_up_to(rest) for rest in rests]
    return _tree_unflatten(map(f, leaves, *others), spec)


def _tree_map_(f, tree, *rests, is_leaf=None):
    leaves, spec = _tree_flatten(tree, is_leaf)
    others = [spec.flatten_up_to(rest) for rest in rests]
    for args in zip(leaves, *others):
        f(*args)
    return tree


def _tree_map_only(typ, func, tree, is_leaf=None):
    def apply(leaf):
        matches = typ(leaf) if callable(typ) and not isinstance(typ, type) else isinstance(leaf, typ)
        return func(leaf) if matches else leaf
    return _tree_map(apply, tree, is_leaf=is_leaf)


class _DecoratorContextManager(_ctxlib_utils.ContextDecorator):
    def clone(self):
        return type(self)()
    def __call__(self, orig_func):
        return super().__call__(orig_func)


class RemovableHandle:
    next_id = 0

    def __init__(self, hooks_dict, *, extra_dict=None):
        self.hooks_dict_ref = _weakref.ref(hooks_dict)
        extras = [extra_dict] if isinstance(extra_dict, dict) else extra_dict or ()
        self.extra_dict_ref = tuple(_weakref.ref(table) for table in extras)
        # A removed handle must never acquire the id of a later registration.
        self.id = RemovableHandle.next_id
        RemovableHandle.next_id += 1

    def remove(self):
        for ref in (self.hooks_dict_ref, *self.extra_dict_ref):
            table = ref()
            if table is not None:
                table.pop(self.id, None)

    def __getstate__(self):
        return (
            self.hooks_dict_ref(),
            self.id,
            tuple(ref() for ref in self.extra_dict_ref),
        )

    def __setstate__(self, state):
        hooks_dict = state[0]
        self.hooks_dict_ref = _weakref.ref(hooks_dict if hooks_dict is not None else OrderedDict())
        self.id = state[1]
        RemovableHandle.next_id = max(RemovableHandle.next_id, self.id + 1)
        extras = state[2] if len(state) >= 3 else None
        self.extra_dict_ref = () if extras is None else tuple(_weakref.ref(table) for table in extras)

    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.remove()


import enum as _enum_dl


class DLDeviceType(_enum_dl.IntEnum):
    """DLPack device type enum matching ``torch.utils.dlpack.DLDeviceType``."""
    kDLCPU = 1
    kDLCUDA = 2
    kDLCUDAHost = 3
    kDLOpenCL = 4
    kDLVulkan = 7
    kDLMetal = 8
    kDLVPI = 9
    kDLROCM = 10
    kDLROCMHost = 11
    kDLExtDev = 12
    kDLCUDAManaged = 13
    kDLOneAPI = 14
    kDLWebGPU = 15
    kDLHexagon = 16


def to_dlpack(tensor):
    """Export a tensor to a DLPack capsule via Jittor's native C++ DLPack owner."""
    if bool(getattr(tensor, "requires_grad", False)):
        raise BufferError("Can't export tensors that require gradient, use tensor.detach()")
    return jt.to_dlpack(tensor)


def from_dlpack(ext_tensor, *, device=None, copy=None):
    """Import a tensor from a DLPack capsule or ``__dlpack__`` producer."""
    import numpy as _np
    from ..frontend import tensor_frontend
    from ..types import _make_cpu_resident
    from .tensor import _import_numpy_zero_copy, _is_non_overlapping_and_dense, _validate_numpy_array_for_torch

    target = get_install_context(jt).target_namespace
    if bool(getattr(ext_tensor, "requires_grad", False)):
        raise BufferError("Can't export tensors that require gradient, use tensor.detach()")
    if isinstance(ext_tensor, _np.ndarray) and not ext_tensor.flags.writeable and copy in (None, False):
        _validate_numpy_array_for_torch(ext_tensor, caller="from_dlpack")
        result = _import_numpy_zero_copy(ext_tensor, warn_readonly=False)
        if device is not None:
            result = result.to(device=device)
        result.requires_grad_(False)
        return result

    src_strides = None
    if copy is True and isinstance(ext_tensor, jt.Var) and not ext_tensor._storage_is_contiguous() and int(ext_tensor.numel()) > 0:
        src_strides = tuple(int(s) for s in ext_tensor.stride())
    elif copy is True and isinstance(ext_tensor, _np.ndarray) and not ext_tensor.flags.c_contiguous and ext_tensor.size > 0:
        itemsize = int(ext_tensor.dtype.itemsize)
        if all(st >= 0 and st % itemsize == 0 for st in ext_tensor.strides):
            src_strides = tuple(int(st // itemsize) for st in ext_tensor.strides)

    with tensor_frontend(target.Tensor, default_placement=False):
        result = jt.from_dlpack(ext_tensor, copy=copy)
        if not isinstance(result, target.Tensor):
            result = target.Tensor(result)
        result.stop_grad()
        result.requires_grad_(False)
    if result.dlpack_device()[0] == DLDeviceType.kDLCPU:
        result = _make_cpu_resident(result, inplace=True)
    if device is not None:
        result = result.to(device=device)
    if src_strides is not None and _is_non_overlapping_and_dense(tuple(int(d) for d in result.shape), src_strides):
        shp = tuple(int(d) for d in result.shape)
        max_elem = sum((d - 1) * st for d, st in zip(shp, src_strides) if d > 1)
        buf = target.empty((max_elem + 1,), dtype=result.dtype, device=result.device)
        strided = buf.as_strided(shp, src_strides, 0)
        strided.copy_(result)
        strided.requires_grad_(False)
        return strided
    result.requires_grad_(False)
    return result


class FlopCounterMode:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get_total_flops(self):
        return 0

    def get_flop_counts(self):
        return {}


def _to_numpy_for_compare(value):
    import numpy as np
    if isinstance(value, jt.Var):
        name = str(value.dtype)
        if "bfloat16" in name:
            return value.float()._jt_host_numpy()
        return value._jt_host_numpy() if hasattr(value, '_jt_host_numpy') else value.numpy()
    if hasattr(value, "numpy") and callable(value.numpy):
        return value._jt_host_numpy() if hasattr(value, '_jt_host_numpy') else value.numpy()
    return np.asarray(value)


_CLOSE_TOLERANCES = {
    "float16": (1e-3, 1e-5), "bfloat16": (1.6e-2, 1e-5),
    "float32": (1.3e-6, 1e-5), "float64": (1e-7, 1e-7),
    "complex32": (1e-3, 1e-5), "complex64": (1.3e-6, 1e-5), "complex128": (1e-7, 1e-7),
}
_LEGACY_TOLERANCES = {
    "float16": (1e-3, 1e-3), "float32": (1e-4, 1e-5), "float64": (1e-5, 1e-8),
}


def _close_tolerances(actual, expected, rtol, atol, table=_CLOSE_TOLERANCES):
    if (rtol is None) != (atol is None):
        missing = "rtol" if rtol is None else "atol"
        raise ValueError("Both 'rtol' and 'atol' must be either specified or omitted, "
                         f"but got no {missing}.")
    if rtol is not None:
        return rtol, atol
    left = table.get(_jittor_dtype_name(actual.dtype), (0., 0.))
    right = table.get(_jittor_dtype_name(expected.dtype), (0., 0.))
    return max(left[0], right[0]), max(left[1], right[1])


def assert_close(actual, expected, *, allow_subclasses=True, rtol=None, atol=None, equal_nan=False,
                 check_device=True, check_dtype=True, check_layout=True,
                 check_stride=False, msg=None):
    metas = not_close_error_metas(
        actual, expected, pair_types=(NonePair, BooleanPair, NumberPair, TensorLikePair),
        allow_subclasses=allow_subclasses, rtol=rtol, atol=atol, equal_nan=equal_nan,
        check_device=check_device, check_dtype=check_dtype, check_layout=check_layout,
        check_stride=check_stride,
    )
    if metas:
        raise metas[0].to_error(msg)


def assert_allclose(actual, expected, rtol=None, atol=None, equal_nan=True, msg=""):
    import warnings
    warnings.warn("torch.testing.assert_allclose() is deprecated. Use torch.testing.assert_close() instead.",
                  FutureWarning, stacklevel=2)
    torch = _utilities_context().target_namespace
    if not isinstance(actual, jt.Var):
        actual = torch.tensor(actual)
    if not isinstance(expected, jt.Var):
        expected = torch.tensor(expected, dtype=actual.dtype)
    rtol, atol = _close_tolerances(actual, expected, rtol, atol, _LEGACY_TOLERANCES)
    assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=equal_nan,
                 check_dtype=False, msg=msg or None)


def make_tensor(*shape, dtype, device, low=None, high=None, requires_grad=False,
                noncontiguous=False, exclude_zero=False, memory_format=None):
    """Sample a test tensor on the requested device."""
    import math
    torch = _utilities_context().target_namespace
    if len(shape) == 1 and isinstance(shape[0], _collections_abc.Sequence):
        shape = tuple(shape[0])
    if noncontiguous and memory_format is not None:
        raise ValueError("The parameters `noncontiguous` and `memory_format` are mutually exclusive")
    noncontiguous = noncontiguous and math.prod(shape) > 1
    if noncontiguous:
        shape = (*shape[:-1], shape[-1] * 2)
    integral = not (dtype.is_floating_point or dtype.is_complex)
    if requires_grad and integral:
        raise ValueError("`requires_grad=True` is not supported for boolean and integral dtypes")
    if dtype == torch.bool:
        lower, upper = 0, 2
    else:
        info = torch.iinfo(dtype) if integral else torch.finfo(dtype)
        lower, upper = info.min, info.max + int(integral)
    low = max(lower, -9 if low is None else low)
    high = min(upper, (10 if integral else 9) if high is None else high)
    if low >= high:
        raise ValueError(f"`low` must be less than `high`, but got {low} >= {high}")
    if integral:
        result = torch.randint(math.ceil(low), math.ceil(high), shape, dtype=dtype, device=device)
    elif dtype.is_complex:
        real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        real = torch.empty(shape, device=device, dtype=real_dtype).uniform_(low, high)
        imag = torch.empty(shape, device=device, dtype=real_dtype).uniform_(low, high)
        result = torch.complex(real, imag).to(dtype=dtype)
    else:
        result = torch.empty(shape, device=device, dtype=dtype).uniform_(low, high)
    if noncontiguous:
        result = result[..., 1::2]
    elif memory_format is not None:
        result = result.clone(memory_format=memory_format)
    if exclude_zero:
        result[result == 0] = 1 if integral else torch.finfo(dtype).tiny
    if requires_grad:
        result.requires_grad_(True)
    return result


def assert_equal(actual, expected, *, msg=None, **kwargs):
    assert_close(actual, expected, rtol=0.0, atol=0.0, equal_nan=True, msg=msg, **kwargs)


class ErrorMeta:
    """Lightweight comparison mismatch descriptor matching torch.testing._comparison.ErrorMeta."""

    def __init__(self, type, msg, id=()):
        self.type = type
        self.msg = msg
        self.id = tuple(id) if isinstance(id, (list, tuple)) else (id,)

    def to_error(self, msg=None):
        detail = self.msg
        if self.id:
            path = "".join(f"[{key!r}]" for key in self.id)
            detail += f"\n\nThe failure occurred for item {path}"
        text = detail if msg is None else (msg(detail) if callable(msg) else str(msg))
        return self.type(text)


class Pair:
    """Base comparison pair for torch.testing._comparison."""

    def __init__(self, actual, expected, *, id=(), **other_parameters):
        self.actual = actual
        self.expected = expected
        self.id = tuple(id)
        self._other_parameters = other_parameters

    def _fail(self, type, msg, *, id=None):
        raise ErrorMeta(type, msg, id=self.id if id is None else id).to_error()

    def compare(self):
        if self.actual != self.expected:
            self._fail(AssertionError, f"Values are not equal: {self.actual!r} != {self.expected!r}")


class ObjectPair(Pair):
    pass


class NonePair(Pair):
    def compare(self):
        if self.actual is not None or self.expected is not None:
            self._fail(AssertionError, f"Expected both values to be None, got {self.actual!r} and {self.expected!r}")


class BooleanPair(Pair):
    def compare(self):
        if bool(self.actual) != bool(self.expected):
            self._fail(AssertionError, f"Boolean mismatch: {self.actual!r} != {self.expected!r}")


class NumberPair(Pair):
    def __init__(self, actual, expected, *, rtol=None, atol=None, equal_nan=False, check_dtype=False, **kwargs):
        super().__init__(actual, expected, **kwargs)
        self.rtol = rtol
        self.atol = atol
        self.equal_nan = equal_nan
        self.check_dtype = check_dtype

    def compare(self):
        import numpy as np
        a, b = np.asarray(self.actual), np.asarray(self.expected)
        rtol, atol = _close_tolerances(a, b, self.rtol, self.atol)
        if self.check_dtype and type(self.actual) is not type(self.expected):
            self._fail(AssertionError, f"The (d)types do not match: {type(self.actual)} != {type(self.expected)}.")
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=self.equal_nan)


class TensorLikePair(Pair):
    def __init__(
        self,
        actual,
        expected,
        *,
        allow_subclasses=True,
        rtol=None,
        atol=None,
        equal_nan=False,
        check_device=True,
        check_dtype=True,
        check_layout=True,
        check_stride=False,
        **kwargs,
    ):
        super().__init__(actual, expected, **kwargs)
        self.allow_subclasses = allow_subclasses
        self.rtol = rtol
        self.atol = atol
        self.equal_nan = equal_nan
        self.check_device = check_device
        self.check_dtype = check_dtype
        self.check_layout = check_layout
        self.check_stride = check_stride

    def compare(self):
        import numpy as np
        a, b = self.actual, self.expected
        rtol, atol = _close_tolerances(a, b, self.rtol, self.atol)

        def check(name, left, right):
            if left != right:
                self._fail(AssertionError, f"The values for attribute '{name}' do not match: {left} != {right}.")

        check("shape", tuple(a.shape), tuple(b.shape))
        if self.check_device and not isinstance(a, np.ndarray):
            check("device", a.device, b.device)
        if self.check_dtype:
            check("dtype", a.dtype, b.dtype)
        if not isinstance(a, np.ndarray):
            if self.check_layout:
                check("layout", a.layout, b.layout)
            if self.check_stride and a.layout == b.layout == _utilities_context().target_namespace.strided:
                check("stride()", a.stride(), b.stride())
            if a.device.type == "meta" or b.device.type == "meta":
                return
            if a.layout != _utilities_context().target_namespace.strided or a.layout != b.layout:
                from .numerical.sparse import _as_dense
                a, b = _as_dense(a), _as_dense(b)
        elif self.check_stride:
            check("stride()", tuple(x // a.itemsize for x in a.strides),
                  tuple(x // b.itemsize for x in b.strides))
        np.testing.assert_allclose(_to_numpy_for_compare(a), _to_numpy_for_compare(b),
                                   rtol=rtol, atol=atol, equal_nan=self.equal_nan)


TensorOrArrayPair = TensorLikePair


def _make_comparison_pair(actual, expected, pair_types, **kwargs):
    import numpy as np
    if actual is None or expected is None:
        return NonePair(actual, expected, **kwargs)
    if isinstance(actual, np.generic):
        actual = actual.item()
    if isinstance(expected, np.generic):
        expected = expected.item()
    if isinstance(actual, bool) and isinstance(expected, bool):
        return BooleanPair(actual, expected, **kwargs)
    if isinstance(actual, (int, float, complex)) and isinstance(expected, (int, float, complex)):
        return NumberPair(actual, expected, **kwargs)
    # Sparse layouts are represented by wrappers rather than Var subclasses.
    from .numerical.sparse import _SparseCOO, _SparseCSR

    def public_type(value):
        if isinstance(value, (_SparseCOO, _SparseCSR)):
            return _utilities_context().target_namespace.Tensor
        return type(value)

    left, right = public_type(actual), public_type(expected)
    related = issubclass(left, right) or issubclass(right, left)
    if (issubclass(left, (jt.Var, np.ndarray)) and issubclass(right, (jt.Var, np.ndarray))
            and related and (kwargs.get("allow_subclasses", True) or left is right)):
        for cls in pair_types:
            if issubclass(cls, TensorLikePair):
                return cls(actual, expected, **kwargs)
    if ObjectPair in pair_types:
        return ObjectPair(actual, expected, **kwargs)
    raise TypeError("No comparison pair was able to handle inputs of type "
                    f"{type(actual)} and {type(expected)}.")


def not_close_error_metas(
    actual,
    expected,
    *,
    pair_types=(TensorLikePair, ObjectPair),
    sequence_types=(_collections_abc.Sequence,),
    mapping_types=(_collections_abc.Mapping,),
    rtol=None,
    atol=None,
    equal_nan=False,
    check_device=True,
    check_dtype=True,
    check_layout=True,
    check_stride=False,
    **kwargs,
):
    """Return a list of ErrorMeta objects describing any differences between actual and expected."""
    metas = []

    def _walk(a, e, path):
        if (isinstance(a, sequence_types) and not isinstance(a, str)
                and isinstance(e, sequence_types) and not isinstance(e, str)):
            if len(a) != len(e):
                raise ErrorMeta(AssertionError, f"The length of the sequences mismatch: {len(a)} != {len(e)}",
                                id=path).to_error()
            for idx, (ai, ei) in enumerate(zip(a, e)):
                _walk(ai, ei, path + (idx,))
            return
        if isinstance(a, mapping_types) and isinstance(e, mapping_types):
            missing, extra = set(e) - set(a), set(a) - set(e)
            if missing or extra:
                detail = ("The keys of the mappings do not match:\n"
                          f"Missing keys in the actual mapping: {sorted(missing, key=repr)}\n"
                          f"Additional keys in the actual mapping: {sorted(extra, key=repr)}")
                raise ErrorMeta(AssertionError, detail, id=path).to_error()
            for key in a:
                _walk(a[key], e[key], path + (key,))
            return
        pair = _make_comparison_pair(
            a,
            e,
            pair_types,
            rtol=rtol,
            atol=atol,
            equal_nan=equal_nan,
            check_device=check_device,
            check_dtype=check_dtype,
            check_layout=check_layout,
            check_stride=check_stride,
            **kwargs,
        )
        try:
            pair.compare()
        except AssertionError as exc:
            metas.append(ErrorMeta(AssertionError, str(exc), id=path))

    _walk(actual, expected, ())
    return metas


load_url = _load_state_dict_from_url


def _api_tutils__rebuild_tensor(data, *a, **k):
    return data


def _api_tutils__rebuild_tensor_v2(data, *a, **k):
    return data


def _api_tutils__rebuild_parameter(data, requires_grad=True, *a, **k):
    return _torch_make_parameter(data, requires_grad)


def _api_tutils__rebuild_parameter_with_state(data, requires_grad=True, backward_hooks=None, state=None):
    return _torch_make_parameter(data, requires_grad)


def _api_tutils__element_size(dtype):
    """Return byte size of ``dtype``, matching ``torch._utils._element_size``."""
    from ..wrapper_subclass import _dtype_element_size
    return _dtype_element_size(dtype)


def _rebuild_from_type_v2(func, new_type, args, state):
    """Rebuild a tensor or tensor subclass via ``func(*args)`` and restore ``state``."""
    ret = func(*args)
    if state:
        _set_obj_state(ret, state)
    if new_type is not None and isinstance(new_type, type) and not isinstance(ret, new_type):
        if hasattr(new_type, "_make_subclass"):
            ret = new_type._make_subclass(new_type, ret, getattr(ret, "requires_grad", False))
    return ret


def _api_hub_get_dir():
    if _os_hub.getenv("TORCH_HUB"):
        warnings.warn(
            "TORCH_HUB is deprecated, please use env TORCH_HOME instead",
            stacklevel=2,
        )
    if _HUB_DIR_OVERRIDE is not None:
        return _HUB_DIR_OVERRIDE
    return _os_hub.path.join(_api_hub_get_torch_home(), "hub")


def _api_g_compiled_with_cxx11_abi():
    from jittor.compat.shim import cpp_extension as _cpp_extension
    return bool(_cpp_extension.CXX11_ABI)


def _api_pytree_tree_all(pred, x, is_leaf=None):
    return all(pred(leaf) for leaf in _tree_flatten(x, is_leaf)[0])


def _api_pytree_tree_any(pred, x, is_leaf=None):
    return any(pred(leaf) for leaf in _tree_flatten(x, is_leaf)[0])


def _api_pytree_tree_leaves(x, is_leaf=None):
    return _tree_flatten(x, is_leaf)[0]


def _api_pytree_register_pytree_node(
        cls, flatten_fn, unflatten_fn, *, serialized_type_name=None,
        to_dumpable_context=None, from_dumpable_context=None,
        flatten_with_keys_fn=None):
    nodes = _utilities_context().state["pytree_nodes"]
    if cls in nodes:
        raise ValueError(str(cls) + " is already registered as a pytree node")
    if not callable(flatten_fn) or not callable(unflatten_fn):
        raise TypeError("Pytree flatten and unflatten functions must be callable")
    if (to_dumpable_context is None) != (from_dumpable_context is None):
        raise ValueError("Both context serialization callbacks must be provided together")
    node = _NodeDef(flatten_fn, unflatten_fn, flatten_with_keys_fn)
    # Keep serialization identity and context conversion with the node.
    node.serialized_type_name = serialized_type_name
    node.to_dumpable_context = to_dumpable_context
    node.from_dumpable_context = from_dumpable_context
    nodes[cls] = node


def _api_pytree__register_pytree_node(*args, **kwargs):
    return _api_pytree_register_pytree_node(*args, **kwargs)


def _api_pytree_register_constant(cls, name=None, namespace=None):
    """Mark a class as a pytree constant.

    A constant is a leaf: flattening already ends at anything that is not a
    registered container, so the class needs no node registration. The call is
    kept for the API contract and returns the class, as torch does.
    """
    return cls


_INTRA_OP_THREADS = None


def _api_g_get_num_threads():
    if _INTRA_OP_THREADS is not None:
        return _INTRA_OP_THREADS
    requested = os.environ.get("OMP_NUM_THREADS", "").strip()
    if requested.isdigit() and int(requested) > 0:
        return int(requested)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def _api_g_set_num_threads(threads):
    global _INTRA_OP_THREADS
    if isinstance(threads, bool):
        raise TypeError("set_num_threads expects an integer")
    try:
        threads = _operator.index(threads)
    except TypeError:
        raise TypeError("set_num_threads expects an integer")
    if threads <= 0:
        raise RuntimeError("set_num_threads expects a positive integer")
    jt.core.set_num_threads(threads)
    _INTRA_OP_THREADS = threads
    return None


def _api_g_get_num_interop_threads():
    return os.cpu_count() or 1


def _api_g_set_num_interop_threads(*args, **kwargs):
    return None


_UTILITY_PLACEHOLDERS = frozenset((
    FunctionalTensor,
    _api_g_set_num_threads, _api_g_set_num_interop_threads,
    load_url,
))


def _register_utility_fidelity(ctx):
    namespaces = [("torch", ctx.target_namespace)]
    namespaces.extend((name, module) for name, module in ctx.registry.module_map.items()
                      if name in ("torch._utils", "torch._environment", "torch.hub", "torch.profiler")
                      or name.startswith(("torch.utils", "torch._subclasses", "torch.testing")))
    for namespace, module in namespaces:
        for name, implementation in tuple(vars(module).items()):
            if not callable(implementation) or getattr(implementation, "__module__", None) != __name__:
                continue
            placeholder = implementation in _UTILITY_PLACEHOLDERS
            detail = ("Unsupported placeholder; existing no-op or explicit refusal is retained."
                      if placeholder else
                      "Existing utility behavior retained; restricted arguments and external dependency behavior may differ from PyTorch.")
            if implementation in (_download_url_to_file, _load_state_dict_from_url):
                detail = "Download/cache facade with SHA-256 hash_prefix/check_hash verification."
            register_fidelity(namespace + "." + name, implementation,
                              Fidelity.UNIMPLEMENTED if placeholder else Fidelity.APPROXIMATE, detail)



#: ``torch.amp`` is a package: ``from torch.amp.autocast_mode import autocast``
#: and ``from torch.amp.grad_scaler import GradScaler`` are both spellings that
#: appear in the wild (apex, deepspeed and diffusers all use one of them), and
#: ``torch.cuda.amp``/``torch.cpu.amp`` carry the legacy device-pinned classes.
#: This builds the whole tree from the one set of owner objects in
#: :mod:`jittor.compat.torch.grad` so every path resolves to the same class.
def _install_amp_namespace(g, _modules):
    amp = _types2.ModuleType("torch.amp")
    amp.__path__ = []
    amp.__package__ = "torch.amp"
    amp.autocast = _autocast
    amp.GradScaler = _GradScaler
    amp.custom_fwd = _custom_fwd
    amp.custom_bwd = _custom_bwd
    amp.is_autocast_available = _is_autocast_available
    amp.__all__ = ["autocast", "custom_bwd", "custom_fwd",
                   "is_autocast_available", "GradScaler"]

    autocast_mode = _types2.ModuleType("torch.amp.autocast_mode")
    autocast_mode.autocast = _autocast
    autocast_mode.custom_fwd = _custom_fwd
    autocast_mode.custom_bwd = _custom_bwd
    autocast_mode.is_autocast_available = _is_autocast_available
    autocast_mode.autocast_decorator = _autocast_decorator
    autocast_mode._cast = _amp_cast
    autocast_mode.__all__ = ["autocast", "custom_fwd", "custom_bwd",
                             "autocast_decorator", "is_autocast_available"]
    amp.autocast_mode = autocast_mode

    grad_scaler = _types2.ModuleType("torch.amp.grad_scaler")
    grad_scaler.GradScaler = _GradScaler
    grad_scaler.OptState = _OptState
    grad_scaler.__all__ = ["GradScaler", "OptState"]
    amp.grad_scaler = grad_scaler

    _modules["torch.amp"] = amp
    _modules["torch.amp.autocast_mode"] = autocast_mode
    _modules["torch.amp.grad_scaler"] = grad_scaler
    g.amp = amp

    for device_name, autocast_class, scaler_class in (
            ("cuda", _CudaAutocast, _CudaGradScaler),
            ("cpu", _CpuAutocast, _CpuGradScaler)):
        root = getattr(g, device_name, None)
        if root is None:
            continue
        dotted = "torch." + device_name + ".amp"
        device_amp = _types2.ModuleType(dotted)
        device_amp.__path__ = []
        device_amp.__package__ = dotted
        device_amp.autocast = autocast_class
        device_amp.GradScaler = scaler_class
        device_amp.autocast_mode = _types2.ModuleType(dotted + ".autocast_mode")
        device_amp.autocast_mode.autocast = autocast_class
        device_amp.grad_scaler = _types2.ModuleType(dotted + ".grad_scaler")
        device_amp.grad_scaler.GradScaler = scaler_class
        device_amp.grad_scaler.OptState = _OptState
        if device_name == "cuda":
            # torch keeps custom_fwd/custom_bwd only on the CUDA legacy module.
            device_amp.custom_fwd = _cuda_custom_fwd
            device_amp.custom_bwd = _cuda_custom_bwd
            common = _types2.ModuleType("torch.cuda.amp.common")
            common.amp_definitely_not_available = _amp_definitely_not_available
            common.__all__ = ["amp_definitely_not_available"]
            device_amp.common = common
            device_amp.amp_definitely_not_available = _amp_definitely_not_available
            _modules["torch.cuda.amp.common"] = common
        root.amp = device_amp
        _modules[dotted] = device_amp
        _modules[dotted + ".autocast_mode"] = device_amp.autocast_mode
        _modules[dotted + ".grad_scaler"] = device_amp.grad_scaler



def install(ctx):
    _modules = ctx.registry.module_map
    g = ctx.jittor_module
    # ---- torch._utils ----
    _tutils = _types2.ModuleType("torch._utils")
    _tutils._flatten_dense_tensors = _flatten_dense_tensors
    _tutils._unflatten_dense_tensors = _unflatten_dense_tensors
    _tutils._take_tensors = _take_tensors
    _tutils._get_available_device_type = _get_available_device_type
    _tutils._get_device_module = _get_device_module
    _tutils._rebuild_tensor = _api_tutils__rebuild_tensor
    _tutils._rebuild_tensor_v2 = _api_tutils__rebuild_tensor_v2
    _tutils._rebuild_parameter = _api_tutils__rebuild_parameter
    _tutils._rebuild_parameter_with_state = _api_tutils__rebuild_parameter_with_state
    _tutils._set_obj_state = _set_obj_state
    _tutils._element_size = _api_tutils__element_size
    _modules["torch._utils"] = _tutils
    _tutils.is_compiling = _is_compiling
    g._utils = _tutils

    if "torch._tensor" not in _modules:
        _ttensor = _types2.ModuleType("torch._tensor")
        _ttensor.Tensor = getattr(g, "Tensor", jt.Var)
        _ttensor._rebuild_from_type_v2 = _rebuild_from_type_v2
        _modules["torch._tensor"] = _ttensor
    g._tensor = _modules["torch._tensor"]

    # PyTorch also publishes these helpers through the private C namespace.
    # DeepSpeed ZenFlow uses that spelling directly. Keep both owners pointed
    # at the same implementation so flatten/unflatten semantics cannot drift.
    _c_nn = _modules.get("torch._C._nn")
    if _c_nn is not None:
        _c_nn.flatten_dense_tensors = _flatten_dense_tensors
        _c_nn.unflatten_dense_tensors = _unflatten_dense_tensors

    # ---- torch.hub ----
    import types as _types_hub
    import os as _os_hub
    import urllib.request as _urlreq_hub
    from urllib.parse import urlparse as _urlparse_hub
    hub = _types_hub.ModuleType("torch.hub")
    hub.download_url_to_file = _download_url_to_file
    hub.load_state_dict_from_url = _load_state_dict_from_url
    hub.get_dir = _api_hub_get_dir
    hub.set_dir = _api_hub_set_dir
    hub.list = _api_hub_list
    hub.help = _api_hub_help
    hub.load = _api_hub_load
    hub.HASH_REGEX = _HUB_HASH_REGEX
    hub.tqdm = _tqdm_hub
    hub.urlparse = _urlparse_hub
    hub.urlopen = _urlreq_hub.urlopen
    hub.Request = _urlreq_hub.Request
    hub._get_torch_home = _api_hub_get_torch_home
    g.hub = hub
    _modules.setdefault("torch.hub", hub)

    # torch.profiler runs jittor.profiling.profile underneath; see
    # compat/torch/profiler.py for what maps and what does not.
    _profiler = _types2.ModuleType("torch.profiler")
    for _name in _TORCH_PROFILER_NAMES:
        setattr(_profiler, _name, getattr(_torch_profiler, _name))
    _modules["torch.profiler"] = _profiler
    g.profiler = _profiler
    register_api_bindings(_profiler, "torch.profiler", _TORCH_PROFILER_NAMES, Fidelity.APPROXIMATE,
                          "Backed by jittor.profiling: PyTorch's events, averages, table and Kineto trace "
                          "over jittor operators, record_function ranges and CUPTI kernels; no Python "
                          "function or CUDA runtime events, flops or modules.")

    if "torch.utils.tensorboard" not in _modules:
        _tb = _types2.ModuleType("torch.utils.tensorboard")
        _tb.__path__ = []
        _tb.SummaryWriter = SummaryWriter
        _tb_summary = _types2.ModuleType("torch.utils.tensorboard.summary")
        _tb_summary.hparams = _tensorboard_summary_hparams
        _tb.summary = _tb_summary
        _modules["torch.utils.tensorboard"] = _tb
        _modules["torch.utils.tensorboard.summary"] = _tb_summary

    _install_amp_namespace(g, _modules)

    # `import jittor as torch; torch.utils.data.Dataset` (attribute access, used by some
    # HF/training code as a base class) needs a `utils` namespace on the jittor module --
    # the `from torch.utils.data import X` form already resolves via _modules. Lazily
    # resolve torch.utils.<sub> (data/checkpoint/rnn/...) on access.
    if not hasattr(g, "utils") or not isinstance(getattr(g, "utils"), _types2.ModuleType):
        g.utils = _UtilsNS("torch.utils")
    g.utils.__path__ = []
    g.utils.__package__ = "torch"
    _modules["torch.utils"] = g.utils
    if "torch.utils._sympy" not in _modules:
        package = _types2.ModuleType("torch.utils._sympy")
        package.__path__ = []
        _modules["torch.utils._sympy"] = package
    if "torch.utils._sympy.functions" not in _modules:
        _modules["torch.utils._sympy.functions"] = _SympyFunctions("torch.utils._sympy.functions")
    g.utils._sympy = _modules["torch.utils._sympy"]
    # Optional libraries query this public Torch helper before choosing their
    # Triton kernels. Ask the existing real compiler/launcher bridge lazily;
    # merely importing torch.utils must not initialize a device or Triton.
    if "torch.utils._triton" not in _modules:
        _triton = _types2.ModuleType("torch.utils._triton")
        _triton.has_triton_package = _has_triton_package
        _triton.has_triton = _has_triton
        _modules["torch.utils._triton"] = _triton
    g.utils._triton = _modules["torch.utils._triton"]
    if "torch.utils.tensorboard" in _modules:
        g.utils.tensorboard = _modules["torch.utils.tensorboard"]
    if "torch.utils._device" not in _modules:
        _device_mod = _types2.ModuleType("torch.utils._device")
        _device_mod.DeviceContext = DeviceContext
        _device_mod.device_decorator = device_decorator
        _device_mod._device_constructors = _device_constructors
        _device_mod.CURRENT_DEVICE = None
        _modules["torch.utils._device"] = _device_mod
    g.utils._device = _modules["torch.utils._device"]
    if "torch.utils._ordered_set" not in _modules:
        _ordered_set_mod = _types2.ModuleType("torch.utils._ordered_set")
        _ordered_set_mod.OrderedSet = OrderedSet
        _modules["torch.utils._ordered_set"] = _ordered_set_mod
    g.utils._ordered_set = _modules["torch.utils._ordered_set"]
    if "torch.utils.weak" not in _modules:
        _weak_mod = _types2.ModuleType("torch.utils.weak")
        _weak_mod.WeakIdRef = WeakIdRef
        _weak_mod.WeakIdKeyDictionary = WeakIdKeyDictionary
        _weak_mod.WeakTensorKeyDictionary = WeakIdKeyDictionary
        _weak_mod.TensorWeakRef = TensorWeakRef
        _modules["torch.utils.weak"] = _weak_mod
    g.utils.weak = _modules["torch.utils.weak"]
    if "torch.utils._thunk" not in _modules:
        _thunk_mod = _types2.ModuleType("torch.utils._thunk")
        _thunk_mod.Thunk = Thunk
        _modules["torch.utils._thunk"] = _thunk_mod
    g.utils._thunk = _modules["torch.utils._thunk"]
    if "torch._environment" not in _modules:
        _env_mod = _types2.ModuleType("torch._environment")
        _env_mod.is_fbcode = _api_is_fbcode
        _modules["torch._environment"] = _env_mod
    g._environment = _modules["torch._environment"]
    if "torch.utils._pytree" not in _modules:
        _pytree = _types2.ModuleType("torch.utils._pytree")
        SUPPORTED_NODES = {
            list: _NodeDef(_list_flatten, _list_unflatten, _list_flatten_with_keys),
            tuple: _NodeDef(_tuple_flatten, _tuple_unflatten, _list_flatten_with_keys),
            namedtuple: _NodeDef(_namedtuple_flatten, _namedtuple_unflatten, _namedtuple_flatten_with_keys),
            deque: _NodeDef(_deque_flatten, _deque_unflatten, _deque_flatten_with_keys),
            dict: _NodeDef(_dict_flatten, _dict_unflatten, _dict_flatten_with_keys),
            OrderedDict: _NodeDef(_dict_flatten, _ordereddict_unflatten, _dict_flatten_with_keys),
            defaultdict: _NodeDef(_defaultdict_flatten, _defaultdict_unflatten, _defaultdict_flatten_with_keys),
        }
        ctx.state["pytree_nodes"] = SUPPORTED_NODES
        _pytree.SUPPORTED_NODES = SUPPORTED_NODES
        _pytree.LeafSpec = LeafSpec
        _pytree.TreeSpec = TreeSpec
        _pytree.PyTreeSpec = TreeSpec
        _pytree._LEAF_SPEC = _LEAF_SPEC
        _pytree.treespec_leaf = lambda: _LEAF_SPEC
        _pytree.PyTree = object
        _pytree.Context = object
        _pytree.MappingKey = MappingKey
        _pytree.SequenceKey = SequenceKey
        _pytree.GetAttrKey = GetAttrKey
        _pytree.KeyEntry = (MappingKey, SequenceKey, GetAttrKey)
        _pytree.FlattenFunc = object
        _pytree.UnflattenFunc = object
        _pytree._get_node_type = _get_node_type
        _pytree.tree_is_leaf = _tree_is_leaf
        _pytree._is_leaf = _tree_is_leaf
        _pytree.treespec_dumps = _treespec_dumps
        _pytree.treespec_loads = _treespec_loads
        _pytree._broadcast_to_and_flatten = _broadcast_to_and_flatten
        _pytree._list_flatten = _list_flatten
        _pytree._list_unflatten = _list_unflatten
        _pytree._list_flatten_with_keys = _list_flatten_with_keys
        _pytree._dict_flatten = _dict_flatten
        _pytree._dict_flatten_with_keys = _dict_flatten_with_keys
        _pytree._dict_unflatten = _dict_unflatten
        _pytree.tree_flatten = _tree_flatten
        _pytree.tree_flatten_with_path = _tree_flatten_with_path
        _pytree.tree_unflatten = _tree_unflatten


        _pytree.tree_map = _tree_map
        _pytree.tree_map_only = _tree_map_only
        _pytree.tree_map_ = _tree_map_
        _pytree.tree_all = _api_pytree_tree_all
        _pytree.tree_any = _api_pytree_tree_any
        _pytree.tree_leaves = _api_pytree_tree_leaves
        _pytree.register_pytree_node = _api_pytree_register_pytree_node
        _pytree._register_pytree_node = _api_pytree__register_pytree_node
        _pytree.register_constant = _api_pytree_register_constant
        _modules["torch.utils._pytree"] = _pytree
    g.utils._pytree = _modules["torch.utils._pytree"]
    if "torch.utils._contextlib" not in _modules:
        _contextlib_mod = _types2.ModuleType("torch.utils._contextlib")
        import contextlib as _ctxlib_utils
        _contextlib_mod._DecoratorContextManager = _DecoratorContextManager
        _modules["torch.utils._contextlib"] = _contextlib_mod
    g.utils._contextlib = _modules["torch.utils._contextlib"]
    if "torch.utils.hooks" not in _modules:
        _hooks = _types2.ModuleType("torch.utils.hooks")
        _hooks.RemovableHandle = RemovableHandle
        _modules["torch.utils.hooks"] = _hooks
    g.utils.hooks = _modules["torch.utils.hooks"]
    if "torch.utils.dlpack" not in _modules:
        _dlpack = _types2.ModuleType("torch.utils.dlpack")
        _dlpack.DLDeviceType = DLDeviceType
        _dlpack.from_dlpack = from_dlpack
        _dlpack.to_dlpack = to_dlpack
        _modules["torch.utils.dlpack"] = _dlpack
    g.utils.dlpack = _modules["torch.utils.dlpack"]
    g.from_dlpack = from_dlpack
    if "torch._subclasses.fake_tensor" not in _modules:
        from .. import fake_tensor
        from ...permissive import PermissiveModule
        from .cuda.api import _DisableTorchDispatch

        _subclasses = ctx.registry.ensure("torch._subclasses")
        _subclasses.__path__ = []
        _fake_tensor = ctx.registry.ensure("torch._subclasses.fake_tensor")
        _fake_tensor.FakeTensor = fake_tensor.make_fake_tensor_type(g)
        for name in ("FakeTensorMode", "FakeTensorConverter", "UnsupportedFakeTensorException",
                     "DataDependentOutputException", "DynamicOutputShapeException",
                     "unset_fake_temporarily", "is_fake", "maybe_get_fake_mode"):
            setattr(_fake_tensor, name, getattr(fake_tensor, name))
        _functional_tensor = ctx.registry.ensure("torch._subclasses.functional_tensor")
        _functional_tensor.FunctionalTensor = FunctionalTensor
        _subclasses.fake_tensor = _fake_tensor
        _subclasses.functional_tensor = _functional_tensor
        _subclasses.FunctionalTensor = FunctionalTensor
        for name in ("FakeTensor", "FakeTensorMode", "UnsupportedFakeTensorException"):
            setattr(_subclasses, name, getattr(_fake_tensor, name))
        g._subclasses = _subclasses
        guards = PermissiveModule("torch._guards")
        guards.TracingContext = fake_tensor.TracingContext
        guards.tracing = fake_tensor.tracing
        guards.active_fake_mode = fake_tensor.active_fake_mode
        guards.detect_fake_mode = fake_tensor.detect_fake_mode
        _modules["torch._guards"] = g._guards = guards
        mode_utils = ctx.registry.ensure("torch.utils._mode_utils")
        mode_utils.no_dispatch = _DisableTorchDispatch
        mode_utils.all_same_mode = fake_tensor.all_same_mode
        g.utils._mode_utils = mode_utils
        for module in (_fake_tensor, _subclasses, guards, mode_utils):
            register_api_bindings(module, module.__name__,
                                  (name for name in vars(module) if not name.startswith("_")
                                   and name != "FunctionalTensor"),
                                  Fidelity.APPROXIMATE,
                                  "Concrete-shape fake dispatch on meta tensors without symbolic shape execution.")
    if "torch.utils.flop_counter" not in _modules:
        from jittor.compat.torch import flop_counter as _torch_flop_counter
        _torch_flop_counter.ensure_default_formulas(g)
        _flop_counter = _types2.ModuleType("torch.utils.flop_counter")
        for _fc_name in _torch_flop_counter.__all__:
            setattr(_flop_counter, _fc_name, getattr(_torch_flop_counter, _fc_name))
        _modules["torch.utils.flop_counter"] = _flop_counter
        register_api_bindings(
            _flop_counter,
            "torch.utils.flop_counter",
            ("FlopCounterMode", "register_flop_formula"),
            Fidelity.APPROXIMATE,
            "Operator FLOP counting for matmul/mm/bmm/addmm/baddbmm/linear/conv/CUDA-SDPA and registered torch.ops formulas.",
        )
    g.utils.flop_counter = _modules["torch.utils.flop_counter"]
    if "torch.utils.benchmark" not in _modules:
        _bench = _types2.ModuleType("torch.utils.benchmark")
        _bench.__path__ = []
        _bench_utils = _types2.ModuleType("torch.utils.benchmark.utils")
        _bench_utils.__path__ = []
        _bench_common = _types2.ModuleType("torch.utils.benchmark.utils.common")
        _bench_timer = _types2.ModuleType("torch.utils.benchmark.utils.timer")
        _bench_compare = _types2.ModuleType("torch.utils.benchmark.utils.compare")
        _bench.Timer = _torch_benchmark.Timer
        _bench.Measurement = _torch_benchmark.Measurement
        _bench.TaskSpec = _torch_benchmark.TaskSpec
        _bench.Compare = _torch_benchmark.Compare
        _bench.Language = _torch_benchmark.Language
        _bench.Colorize = _torch_benchmark.Colorize
        _bench.select_unit = _torch_benchmark.select_unit
        _bench.trim_sigfig = _torch_benchmark.trim_sigfig
        _bench.ordered_unique = _torch_benchmark.ordered_unique
        _bench_common.Measurement = _torch_benchmark.Measurement
        _bench_common.TaskSpec = _torch_benchmark.TaskSpec
        _bench_common.select_unit = _torch_benchmark.select_unit
        _bench_common.trim_sigfig = _torch_benchmark.trim_sigfig
        _bench_common.ordered_unique = _torch_benchmark.ordered_unique
        _bench_timer.Timer = _torch_benchmark.Timer
        _bench_timer.Language = _torch_benchmark.Language
        _bench_compare.Compare = _torch_benchmark.Compare
        _bench_compare.Colorize = _torch_benchmark.Colorize
        _bench_utils.common = _bench_common
        _bench_utils.timer = _bench_timer
        _bench_utils.compare = _bench_compare
        _bench.utils = _bench_utils
        _modules["torch.utils.benchmark"] = _bench
        _modules["torch.utils.benchmark.utils"] = _bench_utils
        _modules["torch.utils.benchmark.utils.common"] = _bench_common
        _modules["torch.utils.benchmark.utils.timer"] = _bench_timer
        _modules["torch.utils.benchmark.utils.compare"] = _bench_compare
        register_api_bindings(
            _bench, "torch.utils.benchmark",
            ("Timer", "Measurement", "TaskSpec", "Compare"),
            Fidelity.APPROXIMATE,
            "Python timeit-backed timing with Jittor CUDA synchronization; C++ timer language and callgrind are not implemented.",
        )
    g.utils.benchmark = _modules["torch.utils.benchmark"]
    from jittor.compat.shim import cpp_extension as _cpp_extension
    from jittor.compat.shim.cpp_extension.torch_utils import install_cpp_extension

    g.compiled_with_cxx11_abi = _api_g_compiled_with_cxx11_abi
    g._C._GLIBCXX_USE_CXX11_ABI = bool(_cpp_extension.CXX11_ABI)
    install_cpp_extension(g.utils, registry=ctx.registry)
    _register_utility_fidelity(ctx)


def install_torchmetrics(ctx):
    return _install_external_adapter(ctx, "jittor_torchmetrics")


def install_transformers(ctx):
    return _install_external_adapter(ctx, "jittor_transformers")


def install_flash(ctx):
    _install_flash_attn_shim(ctx.registry)


def _return_and_correct_aliasing(func, args, kwargs, out):
    """Return the eager result; the frontend does not rewrite wrapper aliases."""
    return out


def install_parity(ctx):
    g = ctx.jittor_module
    registry = ctx.registry
    module = registry.ensure
    testing = module("torch.testing")
    testing.__path__ = []
    testing.__package__ = "torch.testing"
    testing.make_tensor = make_tensor
    if not hasattr(testing, "assert_close"):
        testing.assert_close = assert_close
    if not hasattr(testing, "assert_allclose"):
        testing.assert_allclose = assert_allclose
    if not hasattr(testing, "assert_equal"):
        testing.assert_equal = assert_equal
    comparison = module("torch.testing._comparison")
    comparison.ErrorMeta = ErrorMeta
    comparison.Pair = Pair
    comparison.ObjectPair = ObjectPair
    comparison.NonePair = NonePair
    comparison.BooleanPair = BooleanPair
    comparison.NumberPair = NumberPair
    comparison.TensorLikePair = TensorLikePair
    comparison.TensorOrArrayPair = TensorOrArrayPair
    comparison.not_close_error_metas = not_close_error_metas
    comparison.assert_close = assert_close
    comparison.assert_equal = assert_equal
    testing._comparison = comparison
    g.testing = testing

    model_zoo = module("torch.utils.model_zoo")
    hub = module("torch.hub")
    model_zoo.load_url = hub.load_state_dict_from_url
    model_zoo.tqdm = hub.tqdm
    g.utils.model_zoo = model_zoo

    python_dispatch = module("torch.utils._python_dispatch")
    from .. import _dispatch_mode
    for name in (
        "TorchDispatchMode", "BaseTorchDispatchMode", "_push_mode", "_pop_mode",
        "_pop_mode_temporarily", "_get_current_dispatch_mode", "_disable_current_modes",
        "_get_current_dispatch_mode_stack", "_len_torch_dispatch_stack",
        "is_in_torch_dispatch_mode", "any_torch_dispatch_mode_on_stack",
    ):
        setattr(python_dispatch, name, getattr(_dispatch_mode, name))
    python_dispatch._len_torch_dispatch_mode_stack = _dispatch_mode._len_torch_dispatch_stack
    python_dispatch.return_and_correct_aliasing = _return_and_correct_aliasing
    g.utils._python_dispatch = python_dispatch
    _register_utility_fidelity(ctx)


def install_runtime_knobs(ctx):
    """Thread-count knobs and the canonical torch.Tag enum.

    Jittor sizes its own thread pools, so the setters are accepted and ignored
    while the getters report the machine's CPU count -- code that reads one back
    to size a work queue then gets a sane number rather than an AttributeError.
    torch.Tag is published here before the compiler-family installer reaches
    torch.library; both paths use the same canonical enum object.
    """
    import os

    g = ctx.jittor_module

    if not hasattr(g, "get_num_threads"):
        g.get_num_threads = _api_g_get_num_threads
    if not hasattr(g, "set_num_threads"):
        g.set_num_threads = _api_g_set_num_threads
    if not hasattr(g, "get_num_interop_threads"):
        g.get_num_interop_threads = _api_g_get_num_interop_threads
    if not hasattr(g, "set_num_interop_threads"):
        g.set_num_interop_threads = _api_g_set_num_interop_threads

    g.Tag = Tag
    _register_utility_fidelity(ctx)
