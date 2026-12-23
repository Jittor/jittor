"""String-compatible frontend version comparisons using PEP 440.

The published text remains the selected Jittor or frontend API version. Like
PyTorch's TorchVersion, invalid PEP 440 inputs retain ordinary string behavior.
"""
from collections.abc import Iterable
from types import ModuleType

from packaging.version import InvalidVersion, Version


class TorchVersion(str):
    """A version string comparable with strings, release tuples and Version."""

    __slots__ = ()
    __module__ = "torch.torch_version"
    # Rich comparison definitions must preserve the native string hash policy.
    __hash__ = str.__hash__

    def _convert_to_version(self, value):
        if isinstance(value, Version):
            return value
        if isinstance(value, str):
            return Version(value)
        if isinstance(value, Iterable):
            return Version(".".join(str(item) for item in value))
        raise InvalidVersion(value)

    def _cmp_wrapper(self, other, method):
        try:
            return getattr(Version(self), method)(self._convert_to_version(other))
        except InvalidVersion:
            return getattr(str, method)(self, other)

    @property
    def base_version(self):
        try:
            return Version(self).base_version
        except InvalidVersion:
            return str(self)

    def __lt__(self, other):
        return self._cmp_wrapper(other, "__lt__")

    def __le__(self, other):
        return self._cmp_wrapper(other, "__le__")

    def __eq__(self, other):
        return self._cmp_wrapper(other, "__eq__")

    def __ne__(self, other):
        return self._cmp_wrapper(other, "__ne__")

    def __gt__(self, other):
        return self._cmp_wrapper(other, "__gt__")

    def __ge__(self, other):
        return self._cmp_wrapper(other, "__ge__")


def install(context):
    """Publish one version module per frontend, independent of CUDA installation."""
    publish_version(context.target_namespace, context.native_backend, context.registry)


def publish_version(target, backend, registry):
    """Share backend identity and per-frontend modules with legacy installers."""
    from ..diagnostics import EXPECTED, swallowed
    from .fidelity import Fidelity, register_fidelity

    modules = registry.module_map
    api = "2.11.0"
    native = vars(target).get("__jittor_version__", getattr(target, "__version__", None))
    target.__jittor_version__ = native
    target.__torch_version__ = api
    version = modules.get("torch.version") or ModuleType("torch.version")
    version.__version__ = api
    version.jittor = native
    compiler = getattr(backend, "compiler", None)
    config = getattr(compiler, "build_config", None)
    if getattr(config, "has_rocm", False):
        version.cuda = None
        version.hip = config.resources.get("hip_version")
        if not isinstance(version.hip, str) or not version.hip:
            raise RuntimeError("ROCm build metadata is missing the HIP SDK version")
    else:
        try:
            nvcc = getattr(compiler, "nvcc_version", None)
            version.cuda = ".".join(map(str, nvcc[:2])) if nvcc else None
        except EXPECTED as exc:
            swallowed("torch.version.cuda", exc)
            version.cuda = None
        version.hip = None
    version.xpu = None
    version.git_version = "jittor"
    target.version = registry.publish("torch.version", version)

    # The submodule records the frontend API level. Only the root version
    # follows compat_report_torch_api_version or its native default.
    module = modules.get("torch.torch_version") or ModuleType("torch.torch_version")
    module.TorchVersion = TorchVersion
    module.internal_version = api
    module.__version__ = TorchVersion(api)
    module.__all__ = ("TorchVersion",)
    target.torch_version = registry.publish("torch.torch_version", module)
    register_fidelity("torch.torch_version.TorchVersion", TorchVersion, Fidelity.APPROXIMATE,
                      "PEP 440 comparisons with string-compatible fallback and unchanged version text")

    build_info = getattr(target, "__config__", None)
    if build_info is None:
        build_info = modules.get("torch.__config__")
    if build_info is None:
        build_info = ModuleType("torch.__config__")
    if not hasattr(build_info, "show"):
        def _show_config():
            toolkit = (f"HIP Runtime {version.hip}" if version.hip else
                       f"CUDA {version.cuda}" if version.cuda else "CPU")
            return (f"Jittor {native} (Torch API {api})\n"
                    f"  - {toolkit}\n"
                    "  - Torch native backend: USE_MKL=OFF")
        build_info.show = _show_config
    if not hasattr(build_info, "parallel_info"):
        build_info.parallel_info = lambda: (
            f"Jittor parallel backend (HIP {version.hip})" if version.hip
            else f"Jittor parallel backend (CUDA {version.cuda})" if version.cuda
            else "Jittor parallel backend (CPU)"
        )
    if not hasattr(build_info, "_cxx_flags"):
        build_info._cxx_flags = lambda: ""
    target.__config__ = registry.publish("torch.__config__", build_info)


__all__ = ["TorchVersion"]
