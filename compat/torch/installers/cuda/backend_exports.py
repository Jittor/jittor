"""Public torch.backends.cuda names, including dependencies of star imports."""

import jittor as jt

from .api import _MatmulBackend, _cuda_device_index, _cuda_target


def is_built():
    return bool(jt.compiler.has_cuda)


def preferred_linalg_library(backend=None):
    if backend not in (None, "default"):
        raise NotImplementedError("Jittor does not support selecting a CUDA linear algebra library")
    return "default"


def preferred_rocm_fa_library(backend=None):
    if backend not in (None, "default"):
        raise NotImplementedError("Jittor does not support selecting a ROCm Flash Attention library")
    return "default"


def _cufft():
    from jittor._runtime.backend_libraries import get_library
    return get_library("cufft", load=True)


class cuFFTPlanCacheAttrContextProp:
    def __init__(self, getter, setter):
        self.getter = getter
        self.setter = setter

    def __get__(self, obj, owner):
        return self if obj is None else self.getter(obj.device_index)

    def __set__(self, obj, value):
        if isinstance(self.setter, str):
            raise RuntimeError(self.setter)
        self.setter(obj.device_index, value)


class cuFFTPlanCache:
    def __init__(self, device_index):
        self.device_index = device_index

    size = cuFFTPlanCacheAttrContextProp(
        lambda index: _cufft().cufft_plan_cache_size(index), "cuFFT plan cache size is read-only"
    )

    def clear(self):
        _cufft().cufft_clear_plan_cache(self.device_index)


class cuFFTPlanCacheManager:
    def __init__(self):
        self._caches = {}

    def __getitem__(self, device):
        index = _cuda_device_index(device)
        if index >= _cuda_target().cuda.device_count():
            raise RuntimeError(f"Invalid CUDA device index {index}")
        if index not in self._caches:
            self._caches[index] = cuFFTPlanCache(index)
        return self._caches[index]

    def __getattr__(self, name):
        return getattr(self[None], name)


def install_cuda_exports(cuda):
    cuda.is_built = is_built
    cuda.cuFFTPlanCacheAttrContextProp = cuFFTPlanCacheAttrContextProp
    cuda.cuFFTPlanCache = cuFFTPlanCache
    cuda.cuFFTPlanCacheManager = cuFFTPlanCacheManager
    cuda.cuBLASModule = _MatmulBackend
    cuda.preferred_linalg_library = preferred_linalg_library
    cuda.preferred_rocm_fa_library = preferred_rocm_fa_library
    if not hasattr(cuda, "cufft_plan_cache"):
        cuda.cufft_plan_cache = cuFFTPlanCacheManager()
    cuda.__all__ = [
        "is_built", "cuFFTPlanCacheAttrContextProp", "cuFFTPlanCache",
        "cuFFTPlanCacheManager", "cuBLASModule", "preferred_linalg_library",
        "preferred_blas_library", "preferred_rocm_fa_library", "cufft_plan_cache",
        "matmul", "SDPAParams", "enable_cudnn_sdp", "cudnn_sdp_enabled",
        "enable_flash_sdp", "flash_sdp_enabled", "enable_mem_efficient_sdp",
        "mem_efficient_sdp_enabled", "math_sdp_enabled", "enable_math_sdp",
        "allow_fp16_bf16_reduction_math_sdp", "fp16_bf16_reduction_math_sdp_allowed",
        "is_flash_attention_available", "can_use_flash_attention",
        "can_use_efficient_attention", "can_use_cudnn_attention", "sdp_kernel",
    ]
