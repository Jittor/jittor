#!/usr/bin/env python3
# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Build a precompiled, pure C-ABI ``jittor-gsplat-cu<MAJOR>`` wheel.

Compiles upstream ``nerfstudio-project/gsplat`` 3D Gaussian Splatting CUDA
kernels (quaternion/scale -> covariance, spherical harmonics, fused EWA
projection, tile intersection + CUB radix sort, and forward/backward tiled
rasterization across channel dimensions 1..129) into a standalone
multi-architecture fatbin shared library (``libjittor_gsplat.so``) with
**zero** PyTorch, libtorch, ``Python.h``, or ``jittor_core`` ABI dependencies,
and packages it together with the pure Python ``gsplat_jittor`` runtime
bridge into a single ``py3-none-manylinux_2_17_<arch>.whl``.

Example::

    python tools/release/build_gsplat_wheel.py \\
        --gsplat-root /path/to/gsplat \\
        --output-dir dist/gsplat-wheels \\
        --nvcc-path /path/to/nvcc \\
        --cuda-include /path/to/cuda_runtime/include \\
        --cuda-include /path/to/cuda_cccl/include \\
        --cuda-lib /path/to/cuda_runtime/lib \\
        --archs 80,86,89,90 \\
        --jobs 16
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile


DEFAULT_CDIMS = (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129)

UPSTREAM_KERNEL_FILES = (
    "QuatScaleToCovarCUDA.cu",
    "SphericalHarmonicsCUDA.cu",
    "ProjectionEWA3DGSFused.cu",
    "IntersectTile.cu",
    "RasterizeToPixels3DGSFwd.cu",
    "RasterizeToPixels3DGSBwd.cu",
)

_STRIP_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*(?:<ATen/|<c10/|"QuatScaleToCovar\.h"|"SphericalHarmonics\.h"'
    r'|"Projection\.h"|"Intersect\.h"|"Rasterization\.h")'
)
_STRIP_FUNC_START_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?void\s+(?:launch_|radix_sort_|segmented_radix_sort_)"
)


def extract_pure_cuda_kernels(src_path: Path) -> str:
    """Strip PyTorch ATen/c10 includes and host launch wrappers from an upstream .cu file."""
    lines = src_path.read_text(encoding="utf-8").splitlines(keepends=True)
    out: list[str] = [
        "#pragma once\n",
        "#include <cuda_runtime.h>\n",
        "#include <cstdint>\n",
        "#include <cmath>\n",
        "#ifndef JGS_GPU_ATOMIC_ADD_DEFINED\n",
        "#define JGS_GPU_ATOMIC_ADD_DEFINED\n",
        "template <typename T>\n",
        "static inline __device__ void gpuAtomicAdd(T* address, T val) {\n",
        "    atomicAdd(address, val);\n",
        "}\n",
        "#endif\n",
    ]

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if _STRIP_INCLUDE_RE.match(line):
            i += 1
            continue
        if line.lstrip().startswith("#define __INS__"):
            while i < n and not lines[i].lstrip().startswith("#undef __INS__"):
                i += 1
            if i < n:
                i += 1
            continue
        # Handle `template <uint32_t CDIM>\nvoid launch_...` split across 2 lines.
        if (
            line.lstrip().startswith("template <")
            and i + 1 < n
            and _STRIP_FUNC_START_RE.match(lines[i + 1])
        ):
            i += 1
            line = lines[i]
        if _STRIP_FUNC_START_RE.match(line):
            brace_depth = 0
            saw_open = False
            while i < n:
                cur = lines[i]
                # Count braces outside line comments.
                code_part = cur.split("//", 1)[0]
                for ch in code_part:
                    if ch == "{":
                        brace_depth += 1
                        saw_open = True
                    elif ch == "}":
                        brace_depth -= 1
                i += 1
                if saw_open and brace_depth <= 0:
                    break
            continue
        out.append(line)
        i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Pure C-ABI CUDA translation units (zero PyTorch / Python.h / cudaMalloc)
# ---------------------------------------------------------------------------

JGS_COMMON_H = r"""#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

extern "C" {
void jgs_set_last_error(const char* msg);
const char* jgs_last_error(void);
}

#define JGS_CHECK_CUDA(EXPR)                                                   \
    do {                                                                       \
        cudaError_t _err = (EXPR);                                             \
        if (_err != cudaSuccess) {                                             \
            std::string _m = std::string(#EXPR " failed: ") +                  \
                             cudaGetErrorString(_err);                         \
            jgs_set_last_error(_m.c_str());                                    \
            return -2;                                                         \
        }                                                                      \
    } while (0)
"""


JGS_QUAT_COVAR_CU = r"""#include "jgs_common.h"
#include "kernels/QuatScaleToCovarCUDA.cuh"

extern "C" {

int jgs_quat_scale_to_covar_preci_fwd(
    uint32_t N,
    const float* quats,
    const float* scales,
    int triu,
    float* covars,
    float* precis,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    if (N == 0) {
        return 0;
    }
    dim3 threads(256);
    dim3 grid((N + threads.x - 1) / threads.x);
    gsplat::quat_scale_to_covar_preci_fwd_kernel<float><<<grid, threads, 0, stream>>>(
        N, quats, scales, triu != 0, covars, precis
    );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

int jgs_quat_scale_to_covar_preci_bwd(
    uint32_t N,
    const float* quats,
    const float* scales,
    int triu,
    const float* v_covars,
    const float* v_precis,
    float* v_quats,
    float* v_scales,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    if (N == 0) {
        return 0;
    }
    if (v_covars == nullptr && v_precis == nullptr) {
        JGS_CHECK_CUDA(cudaMemsetAsync(v_quats, 0, static_cast<size_t>(N) * 4 * sizeof(float), stream));
        JGS_CHECK_CUDA(cudaMemsetAsync(v_scales, 0, static_cast<size_t>(N) * 3 * sizeof(float), stream));
        return 0;
    }
    dim3 threads(256);
    dim3 grid((N + threads.x - 1) / threads.x);
    gsplat::quat_scale_to_covar_preci_bwd_kernel<float><<<grid, threads, 0, stream>>>(
        N, quats, scales, triu != 0, v_covars, v_precis, v_quats, v_scales
    );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

}  // extern "C"
"""


JGS_SH_CU = r"""#include "jgs_common.h"
#include "kernels/SphericalHarmonicsCUDA.cuh"

extern "C" {

int jgs_spherical_harmonics_fwd(
    uint32_t N,
    uint32_t K,
    uint32_t degrees_to_use,
    const float* dirs,
    const float* coeffs,
    const bool* masks,
    float* colors,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    if (N == 0) {
        return 0;
    }
    if (masks != nullptr) {
        JGS_CHECK_CUDA(cudaMemsetAsync(colors, 0, static_cast<size_t>(N) * 3 * sizeof(float), stream));
    }
    uint32_t n_elements = N * 3;
    dim3 threads(256);
    dim3 grid((n_elements + threads.x - 1) / threads.x);
    gsplat::spherical_harmonics_fwd_kernel<float><<<grid, threads, 0, stream>>>(
        N,
        K,
        degrees_to_use,
        reinterpret_cast<const gsplat::vec3*>(dirs),
        coeffs,
        masks,
        colors
    );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

int jgs_spherical_harmonics_bwd(
    uint32_t N,
    uint32_t K,
    uint32_t degrees_to_use,
    const float* dirs,
    const float* coeffs,
    const bool* masks,
    const float* v_colors,
    float* v_coeffs,
    float* v_dirs,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    if (N == 0) {
        return 0;
    }
    JGS_CHECK_CUDA(cudaMemsetAsync(v_coeffs, 0, static_cast<size_t>(N) * K * 3 * sizeof(float), stream));
    if (v_dirs != nullptr) {
        JGS_CHECK_CUDA(cudaMemsetAsync(v_dirs, 0, static_cast<size_t>(N) * 3 * sizeof(float), stream));
    }
    uint32_t n_elements = N * 3;
    dim3 threads(256);
    dim3 grid((n_elements + threads.x - 1) / threads.x);
    gsplat::spherical_harmonics_bwd_kernel<float><<<grid, threads, 0, stream>>>(
        N,
        K,
        degrees_to_use,
        reinterpret_cast<const gsplat::vec3*>(dirs),
        coeffs,
        masks,
        v_colors,
        v_coeffs,
        v_dirs
    );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

}  // extern "C"
"""


JGS_PROJ_CU = r"""#include "jgs_common.h"
#include "kernels/ProjectionEWA3DGSFused.cuh"

extern "C" {

int jgs_projection_ewa_3dgs_fused_fwd(
    uint32_t B,
    uint32_t C,
    uint32_t N,
    const float* means,
    const float* covars,
    const float* quats,
    const float* scales,
    const float* opacities,
    const float* viewmats,
    const float* Ks,
    uint32_t image_width,
    uint32_t image_height,
    float eps2d,
    float near_plane,
    float far_plane,
    float radius_clip,
    int camera_model,
    int32_t* radii,
    float* means2d,
    float* depths,
    float* conics,
    float* compensations,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    size_t total = static_cast<size_t>(B) * C * N;
    if (total == 0) {
        return 0;
    }
    JGS_CHECK_CUDA(cudaMemsetAsync(radii, 0, total * 2 * sizeof(int32_t), stream));
    JGS_CHECK_CUDA(cudaMemsetAsync(means2d, 0, total * 2 * sizeof(float), stream));
    JGS_CHECK_CUDA(cudaMemsetAsync(depths, 0, total * sizeof(float), stream));
    JGS_CHECK_CUDA(cudaMemsetAsync(conics, 0, total * 3 * sizeof(float), stream));
    if (compensations != nullptr) {
        JGS_CHECK_CUDA(cudaMemsetAsync(compensations, 0, total * sizeof(float), stream));
    }
    dim3 threads(256);
    dim3 grid(static_cast<uint32_t>((total + threads.x - 1) / threads.x));
    gsplat::projection_ewa_3dgs_fused_fwd_kernel<float><<<grid, threads, 0, stream>>>(
        B,
        C,
        N,
        means,
        covars,
        quats,
        scales,
        opacities,
        viewmats,
        Ks,
        image_width,
        image_height,
        eps2d,
        near_plane,
        far_plane,
        radius_clip,
        static_cast<gsplat::CameraModelType>(camera_model),
        radii,
        means2d,
        depths,
        conics,
        compensations
    );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

int jgs_projection_ewa_3dgs_fused_bwd(
    uint32_t B,
    uint32_t C,
    uint32_t N,
    const float* means,
    const float* covars,
    const float* quats,
    const float* scales,
    const float* viewmats,
    const float* Ks,
    uint32_t image_width,
    uint32_t image_height,
    float eps2d,
    int camera_model,
    const int32_t* radii,
    const float* conics,
    const float* compensations,
    const float* v_means2d,
    const float* v_depths,
    const float* v_conics,
    const float* v_compensations,
    float* v_means,
    float* v_covars,
    float* v_quats,
    float* v_scales,
    float* v_viewmats,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    size_t total = static_cast<size_t>(B) * C * N;
    size_t bn = static_cast<size_t>(B) * N;
    if (v_means != nullptr && bn > 0) {
        JGS_CHECK_CUDA(cudaMemsetAsync(v_means, 0, bn * 3 * sizeof(float), stream));
    }
    if (v_covars != nullptr && bn > 0) {
        JGS_CHECK_CUDA(cudaMemsetAsync(v_covars, 0, bn * 6 * sizeof(float), stream));
    }
    if (v_quats != nullptr && bn > 0) {
        JGS_CHECK_CUDA(cudaMemsetAsync(v_quats, 0, bn * 4 * sizeof(float), stream));
    }
    if (v_scales != nullptr && bn > 0) {
        JGS_CHECK_CUDA(cudaMemsetAsync(v_scales, 0, bn * 3 * sizeof(float), stream));
    }
    if (v_viewmats != nullptr && static_cast<size_t>(B) * C > 0) {
        JGS_CHECK_CUDA(cudaMemsetAsync(v_viewmats, 0, static_cast<size_t>(B) * C * 16 * sizeof(float), stream));
    }
    if (total == 0) {
        return 0;
    }
    dim3 threads(256);
    dim3 grid(static_cast<uint32_t>((total + threads.x - 1) / threads.x));
    gsplat::projection_ewa_3dgs_fused_bwd_kernel<float><<<grid, threads, 0, stream>>>(
        B,
        C,
        N,
        means,
        covars,
        quats,
        scales,
        viewmats,
        Ks,
        image_width,
        image_height,
        eps2d,
        static_cast<gsplat::CameraModelType>(camera_model),
        radii,
        conics,
        compensations,
        v_means2d,
        v_depths,
        v_conics,
        v_compensations,
        v_means,
        v_covars,
        v_quats,
        v_scales,
        v_viewmats
    );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

}  // extern "C"
"""


JGS_ISECT_CU = r"""#include "jgs_common.h"
#include "kernels/IntersectTile.cuh"
#include <cub/cub.cuh>
#include <cmath>

namespace {

inline uint32_t calc_n_bits(uint32_t count) {
    if (count <= 1) {
        return 1;
    }
    return static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(count)))) + 1;
}

}  // namespace

extern "C" {

int jgs_intersect_tile_count(
    int packed,
    uint32_t I,
    uint32_t N,
    uint32_t nnz,
    const float* means2d,
    const int32_t* radii,
    const float* depths,
    uint32_t tile_size,
    uint32_t tile_width,
    uint32_t tile_height,
    int32_t* tiles_per_gauss,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    uint32_t n_elements = packed ? nnz : (I * N);
    if (n_elements == 0) {
        return 0;
    }
    uint32_t n_tiles = tile_width * tile_height;
    uint32_t tile_n_bits = calc_n_bits(n_tiles);
    uint32_t image_n_bits = calc_n_bits(I);
    dim3 threads(256);
    dim3 grid((n_elements + threads.x - 1) / threads.x);
    gsplat::intersect_tile_kernel<float><<<grid, threads, 0, stream>>>(
        packed != 0,
        I,
        N,
        nnz,
        nullptr,
        nullptr,
        means2d,
        radii,
        depths,
        nullptr,
        tile_size,
        tile_width,
        tile_height,
        tile_n_bits,
        image_n_bits,
        tiles_per_gauss,
        nullptr,
        nullptr
    );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

int jgs_intersect_tile_fill(
    int packed,
    uint32_t I,
    uint32_t N,
    uint32_t nnz,
    const int64_t* image_ids,
    const int64_t* gaussian_ids,
    const float* means2d,
    const int32_t* radii,
    const float* depths,
    const int64_t* cum_tiles_per_gauss,
    uint32_t tile_size,
    uint32_t tile_width,
    uint32_t tile_height,
    int64_t* isect_ids,
    int32_t* flatten_ids,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    uint32_t n_elements = packed ? nnz : (I * N);
    if (n_elements == 0) {
        return 0;
    }
    uint32_t n_tiles = tile_width * tile_height;
    uint32_t tile_n_bits = calc_n_bits(n_tiles);
    uint32_t image_n_bits = calc_n_bits(I);
    dim3 threads(256);
    dim3 grid((n_elements + threads.x - 1) / threads.x);
    gsplat::intersect_tile_kernel<float><<<grid, threads, 0, stream>>>(
        packed != 0,
        I,
        N,
        nnz,
        image_ids,
        gaussian_ids,
        means2d,
        radii,
        depths,
        cum_tiles_per_gauss,
        tile_size,
        tile_width,
        tile_height,
        tile_n_bits,
        image_n_bits,
        nullptr,
        isect_ids,
        flatten_ids
    );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

int jgs_radix_sort_temp_bytes(
    uint32_t n_isects,
    uint32_t begin_bit,
    uint32_t end_bit,
    uint64_t* out_bytes
) {
    jgs_set_last_error("");
    if (out_bytes == nullptr) {
        jgs_set_last_error("out_bytes is null");
        return -1;
    }
    if (n_isects == 0) {
        *out_bytes = 0;
        return 0;
    }
    size_t temp_bytes = 0;
    uint32_t clamped_end = end_bit > 64 ? 64 : end_bit;
    JGS_CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
        nullptr,
        temp_bytes,
        static_cast<const int64_t*>(nullptr),
        static_cast<int64_t*>(nullptr),
        static_cast<const int32_t*>(nullptr),
        static_cast<int32_t*>(nullptr),
        static_cast<int>(n_isects),
        static_cast<int>(begin_bit),
        static_cast<int>(clamped_end),
        nullptr
    ));
    *out_bytes = static_cast<uint64_t>(temp_bytes);
    return 0;
}

int jgs_radix_sort_pairs(
    uint32_t n_isects,
    uint32_t begin_bit,
    uint32_t end_bit,
    const int64_t* keys_in,
    const int32_t* vals_in,
    int64_t* keys_out,
    int32_t* vals_out,
    void* temp_storage,
    uint64_t temp_storage_bytes,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    if (n_isects == 0) {
        return 0;
    }
    size_t temp_bytes = static_cast<size_t>(temp_storage_bytes);
    uint32_t clamped_end = end_bit > 64 ? 64 : end_bit;
    JGS_CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
        temp_storage,
        temp_bytes,
        keys_in,
        keys_out,
        vals_in,
        vals_out,
        static_cast<int>(n_isects),
        static_cast<int>(begin_bit),
        static_cast<int>(clamped_end),
        stream
    ));
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

int jgs_intersect_offset(
    uint32_t n_isects,
    const int64_t* isect_ids,
    uint32_t I,
    uint32_t tile_width,
    uint32_t tile_height,
    int32_t* offsets,
    cudaStream_t stream
) {
    jgs_set_last_error("");
    uint32_t n_tiles = tile_width * tile_height;
    if (n_isects == 0) {
        if (I * n_tiles > 0) {
            JGS_CHECK_CUDA(cudaMemsetAsync(
                offsets, 0, static_cast<size_t>(I) * n_tiles * sizeof(int32_t), stream
            ));
        }
        return 0;
    }
    uint32_t tile_n_bits = calc_n_bits(n_tiles);
    dim3 threads(256);
    dim3 grid((n_isects + threads.x - 1) / threads.x);
    gsplat::intersect_offset_kernel<<<grid, threads, 0, stream>>>(
        n_isects, isect_ids, I, n_tiles, tile_n_bits, offsets
    );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}

}  // extern "C"
"""


JGS_RASTER_FWD_TEMPLATE = r"""#include "jgs_common.h"
#include "kernels/RasterizeToPixels3DGSFwd.cuh"

namespace jgs_internal {{

int launch_raster_fwd_{cdim}(
    uint32_t I,
    uint32_t N,
    uint32_t n_isects,
    bool packed,
    const float* means2d,
    const float* conics,
    const float* colors,
    const float* opacities,
    const float* backgrounds,
    const bool* masks,
    uint32_t image_width,
    uint32_t image_height,
    uint32_t tile_size,
    uint32_t tile_width,
    uint32_t tile_height,
    const int32_t* tile_offsets,
    const int32_t* flatten_ids,
    float* render_colors,
    float* render_alphas,
    int32_t* last_ids,
    cudaStream_t stream
) {{
    dim3 threads = {{tile_size, tile_size, 1}};
    dim3 grid = {{I, tile_height, tile_width}};
    int64_t shmem_size = static_cast<int64_t>(tile_size) * tile_size *
        (sizeof(int32_t) + sizeof(gsplat::vec3) + sizeof(gsplat::vec3));
    if (cudaFuncSetAttribute(
            gsplat::rasterize_to_pixels_3dgs_fwd_kernel<{cdim}, float>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shmem_size)
        ) != cudaSuccess) {{
        jgs_set_last_error("Failed to set max dynamic shared memory for raster_fwd");
        return -3;
    }}
    gsplat::rasterize_to_pixels_3dgs_fwd_kernel<{cdim}, float>
        <<<grid, threads, static_cast<size_t>(shmem_size), stream>>>(
            I,
            N,
            n_isects,
            packed,
            reinterpret_cast<const gsplat::vec2*>(means2d),
            reinterpret_cast<const gsplat::vec3*>(conics),
            colors,
            opacities,
            backgrounds,
            masks,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            tile_offsets,
            flatten_ids,
            render_colors,
            render_alphas,
            last_ids
        );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}}

}}  // namespace jgs_internal
"""


JGS_RASTER_BWD_TEMPLATE = r"""#include "jgs_common.h"
#include "kernels/RasterizeToPixels3DGSBwd.cuh"

namespace jgs_internal {{

int launch_raster_bwd_{cdim}(
    uint32_t I,
    uint32_t N,
    uint32_t n_isects,
    bool packed,
    const float* means2d,
    const float* conics,
    const float* colors,
    const float* opacities,
    const float* backgrounds,
    const bool* masks,
    uint32_t image_width,
    uint32_t image_height,
    uint32_t tile_size,
    uint32_t tile_width,
    uint32_t tile_height,
    const int32_t* tile_offsets,
    const int32_t* flatten_ids,
    const float* render_alphas,
    const int32_t* last_ids,
    const float* v_render_colors,
    const float* v_render_alphas,
    float* v_means2d_abs,
    float* v_means2d,
    float* v_conics,
    float* v_colors,
    float* v_opacities,
    cudaStream_t stream
) {{
    dim3 threads = {{tile_size, tile_size, 1}};
    dim3 grid = {{I, tile_height, tile_width}};
    int64_t shmem_size = static_cast<int64_t>(tile_size) * tile_size *
        (sizeof(int32_t) + sizeof(gsplat::vec3) + sizeof(gsplat::vec3) +
         sizeof(float) * {cdim});
    if (cudaFuncSetAttribute(
            gsplat::rasterize_to_pixels_3dgs_bwd_kernel<{cdim}, float>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shmem_size)
        ) != cudaSuccess) {{
        jgs_set_last_error("Failed to set max dynamic shared memory for raster_bwd");
        return -3;
    }}
    gsplat::rasterize_to_pixels_3dgs_bwd_kernel<{cdim}, float>
        <<<grid, threads, static_cast<size_t>(shmem_size), stream>>>(
            I,
            N,
            n_isects,
            packed,
            reinterpret_cast<const gsplat::vec2*>(means2d),
            reinterpret_cast<const gsplat::vec3*>(conics),
            colors,
            opacities,
            backgrounds,
            masks,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            tile_offsets,
            flatten_ids,
            render_alphas,
            last_ids,
            v_render_colors,
            v_render_alphas,
            reinterpret_cast<gsplat::vec2*>(v_means2d_abs),
            reinterpret_cast<gsplat::vec2*>(v_means2d),
            reinterpret_cast<gsplat::vec3*>(v_conics),
            v_colors,
            v_opacities
        );
    JGS_CHECK_CUDA(cudaGetLastError());
    return 0;
}}

}}  // namespace jgs_internal
"""


def _render_dispatch_cu(cdims: tuple[int, ...], gsplat_version: str) -> str:
    fwd_decls = "\n".join(
        f"int launch_raster_fwd_{c}(uint32_t,uint32_t,uint32_t,bool,"
        f"const float*,const float*,const float*,const float*,const float*,const bool*,"
        f"uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,const int32_t*,const int32_t*,"
        f"float*,float*,int32_t*,cudaStream_t);"
        for c in cdims
    )
    bwd_decls = "\n".join(
        f"int launch_raster_bwd_{c}(uint32_t,uint32_t,uint32_t,bool,"
        f"const float*,const float*,const float*,const float*,const float*,const bool*,"
        f"uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,const int32_t*,const int32_t*,"
        f"const float*,const int32_t*,const float*,const float*,"
        f"float*,float*,float*,float*,float*,cudaStream_t);"
        for c in cdims
    )
    fwd_cases = "\n".join(
        f"    case {c}: return jgs_internal::launch_raster_fwd_{c}("
        "I, N, n_isects, packed != 0, means2d, conics, colors, opacities, "
        "backgrounds, masks, image_width, image_height, tile_size, tile_width, "
        "tile_height, tile_offsets, flatten_ids, render_colors, render_alphas, last_ids, stream);"
        for c in cdims
    )
    bwd_cases = "\n".join(
        f"    case {c}: return jgs_internal::launch_raster_bwd_{c}("
        "I, N, n_isects, packed != 0, means2d, conics, colors, opacities, "
        "backgrounds, masks, image_width, image_height, tile_size, tile_width, "
        "tile_height, tile_offsets, flatten_ids, render_alphas, last_ids, "
        "v_render_colors, v_render_alphas, v_means2d_abs, v_means2d, v_conics, "
        "v_colors, v_opacities, stream);"
        for c in cdims
    )
    return f"""#include "jgs_common.h"
#include <string>

namespace {{
thread_local std::string g_jgs_last_error;
}}  // namespace

namespace jgs_internal {{
{fwd_decls}
{bwd_decls}
}}  // namespace jgs_internal

extern "C" {{

void jgs_set_last_error(const char* msg) {{
    g_jgs_last_error = msg ? msg : "";
}}

const char* jgs_last_error(void) {{
    return g_jgs_last_error.c_str();
}}

const char* jgs_version(void) {{
    return "{gsplat_version}";
}}

int jgs_rasterize_to_pixels_3dgs_fwd(
    uint32_t cdim,
    uint32_t I,
    uint32_t N,
    uint32_t n_isects,
    int packed,
    const float* means2d,
    const float* conics,
    const float* colors,
    const float* opacities,
    const float* backgrounds,
    const bool* masks,
    uint32_t image_width,
    uint32_t image_height,
    uint32_t tile_size,
    uint32_t tile_width,
    uint32_t tile_height,
    const int32_t* tile_offsets,
    const int32_t* flatten_ids,
    float* render_colors,
    float* render_alphas,
    int32_t* last_ids,
    cudaStream_t stream
) {{
    jgs_set_last_error("");
    if (I == 0 || image_width == 0 || image_height == 0) {{
        return 0;
    }}
    switch (cdim) {{
{fwd_cases}
    default:
        jgs_set_last_error("Unsupported channel dimension for rasterize_to_pixels_3dgs_fwd");
        return -1;
    }}
}}

int jgs_rasterize_to_pixels_3dgs_bwd(
    uint32_t cdim,
    uint32_t I,
    uint32_t N,
    uint32_t n_isects,
    uint32_t n_gauss_elems,
    int packed,
    const float* means2d,
    const float* conics,
    const float* colors,
    const float* opacities,
    const float* backgrounds,
    const bool* masks,
    uint32_t image_width,
    uint32_t image_height,
    uint32_t tile_size,
    uint32_t tile_width,
    uint32_t tile_height,
    const int32_t* tile_offsets,
    const int32_t* flatten_ids,
    const float* render_alphas,
    const int32_t* last_ids,
    const float* v_render_colors,
    const float* v_render_alphas,
    float* v_means2d_abs,
    float* v_means2d,
    float* v_conics,
    float* v_colors,
    float* v_opacities,
    cudaStream_t stream
) {{
    jgs_set_last_error("");
    if (n_gauss_elems > 0) {{
        if (v_means2d_abs != nullptr) {{
            JGS_CHECK_CUDA(cudaMemsetAsync(v_means2d_abs, 0, static_cast<size_t>(n_gauss_elems) * 2 * sizeof(float), stream));
        }}
        JGS_CHECK_CUDA(cudaMemsetAsync(v_means2d, 0, static_cast<size_t>(n_gauss_elems) * 2 * sizeof(float), stream));
        JGS_CHECK_CUDA(cudaMemsetAsync(v_conics, 0, static_cast<size_t>(n_gauss_elems) * 3 * sizeof(float), stream));
        JGS_CHECK_CUDA(cudaMemsetAsync(v_colors, 0, static_cast<size_t>(n_gauss_elems) * cdim * sizeof(float), stream));
        JGS_CHECK_CUDA(cudaMemsetAsync(v_opacities, 0, static_cast<size_t>(n_gauss_elems) * sizeof(float), stream));
    }}
    if (n_isects == 0 || I == 0 || image_width == 0 || image_height == 0) {{
        return 0;
    }}
    switch (cdim) {{
{bwd_cases}
    default:
        jgs_set_last_error("Unsupported channel dimension for rasterize_to_pixels_3dgs_bwd");
        return -1;
    }}
}}

}}  // extern "C"
"""


# ---------------------------------------------------------------------------
# Pure Python runtime package: gsplat_jittor
# ---------------------------------------------------------------------------

PY_LIB_TEMPLATE = '''"""Dynamic loader for the bundled pure C-ABI libjittor_gsplat.so library."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

__version__ = "{gsplat_version}"
CUDA_MAJOR = {cuda_major}
BUILT_ARCHS = {built_archs!r}
SUPPORTED_CDIMS = {supported_cdims!r}

_LIB_HANDLE: Optional[ctypes.CDLL] = None
_LIB_LOAD_ERROR: Optional[str] = None


def library_path() -> Path:
    return Path(__file__).resolve().parent / "lib" / "libjittor_gsplat.so"


def _preload_cuda_runtime() -> None:
    """Ensure libcudart.so.<major> from nvidia-cuda-runtime-cu12 is loaded."""
    try:
        from jittor import compiler

        if hasattr(compiler, "preload_cuda_library"):
            compiler.preload_cuda_library("cudart", required=False)
            return
    except Exception:
        pass

    try:
        import nvidia.cuda_runtime as _cr

        for base in getattr(_cr, "__path__", []):
            cand = Path(base) / "lib" / f"libcudart.so.{{CUDA_MAJOR}}"
            if cand.is_file():
                ctypes.CDLL(
                    str(cand),
                    mode=getattr(os, "RTLD_NOW", 0) | ctypes.RTLD_GLOBAL,
                )
                return
    except Exception:
        pass


def _configure_symbols(lib: ctypes.CDLL) -> None:
    lib.jgs_last_error.argtypes = []
    lib.jgs_last_error.restype = ctypes.c_char_p

    lib.jgs_version.argtypes = []
    lib.jgs_version.restype = ctypes.c_char_p

    lib.jgs_radix_sort_temp_bytes.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.jgs_radix_sort_temp_bytes.restype = ctypes.c_int


def load_library() -> ctypes.CDLL:
    global _LIB_HANDLE, _LIB_LOAD_ERROR
    if _LIB_HANDLE is not None:
        return _LIB_HANDLE
    path = library_path()
    if not path.is_file():
        _LIB_LOAD_ERROR = f"libjittor_gsplat.so not found at {{path}}"
        raise RuntimeError(_LIB_LOAD_ERROR)
    _preload_cuda_runtime()
    try:
        lib = ctypes.CDLL(
            str(path),
            mode=getattr(os, "RTLD_NOW", 0) | ctypes.RTLD_GLOBAL,
        )
        _configure_symbols(lib)
    except Exception as exc:
        _LIB_LOAD_ERROR = str(exc)
        raise RuntimeError(f"Failed to load {{path}}: {{exc}}") from exc
    _LIB_HANDLE = lib
    return lib


def last_error() -> str:
    lib = load_library()
    raw = lib.jgs_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


def radix_sort_temp_bytes(n_isects: int, begin_bit: int, end_bit: int) -> int:
    lib = load_library()
    out = ctypes.c_uint64(0)
    rc = int(
        lib.jgs_radix_sort_temp_bytes(
            int(n_isects), int(begin_bit), int(end_bit), ctypes.byref(out)
        )
    )
    if rc != 0:
        raise RuntimeError(f"jgs_radix_sort_temp_bytes failed: {{last_error()}}")
    return int(out.value)


def is_available() -> bool:
    if os.environ.get("JITTOR_DISABLE_GSPLAT", "").strip() in ("1", "true", "yes"):
        return False
    try:
        load_library()
        return True
    except Exception:
        return False


def info() -> dict:
    return {{
        "version": __version__,
        "cuda_major": CUDA_MAJOR,
        "archs": list(BUILT_ARCHS),
        "supported_cdims": list(SUPPORTED_CDIMS),
        "library_path": str(library_path()),
        "available": is_available(),
        "load_error": _LIB_LOAD_ERROR,
    }}
'''


PY_OPS_SRC = r'''"""Zero-recompilation jt.code wrappers and differentiable 3DGS operators."""

from __future__ import annotations

import math

from ._lib import SUPPORTED_CDIMS, load_library, radix_sort_temp_bytes


_CAMERA_MODEL_IDS = {
    "pinhole": 0,
    "ortho": 1,
    "fisheye": 2,
}


def _ensure_cuda_enabled() -> None:
    import jittor as jt

    if not jt.flags.use_cuda:
        raise RuntimeError(
            "gsplat_jittor requires CUDA (set jittor.flags.use_cuda = 1)."
        )


def _as_f32(x):
    return x if str(x.dtype) == "float32" else x.cast("float32")


def _calc_n_bits(count: int) -> int:
    if count <= 1:
        return 1
    return int(math.floor(math.log2(count))) + 1


# ---------------------------------------------------------------------------
# jt.code CUDA C++ snippets (compiled once per op, zero recompilation)
# ---------------------------------------------------------------------------

_QUAT_COVAR_FWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsQuatFwdFn = int (*)(uint32_t, const float*, const float*, int, float*, float*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsQuatFwdFn _jgs_quat_fwd_fn() {
    static JgsQuatFwdFn fn = reinterpret_cast<JgsQuatFwdFn>(
        dlsym(RTLD_DEFAULT, "jgs_quat_scale_to_covar_preci_fwd"));
    CHECK(fn != nullptr) << "jgs_quat_scale_to_covar_preci_fwd not loaded";
    return fn;
}
static const char* _jgs_qf_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_QUAT_COVAR_FWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
float* cov_p = (data["want_cov"] != 0.0) ? reinterpret_cast<float*>(out0_p) : nullptr;
float* pre_p = (data["want_pre"] != 0.0) ? reinterpret_cast<float*>(out1_p) : nullptr;
int rc = _jgs_quat_fwd_fn()(
    static_cast<uint32_t>(data["N"]),
    reinterpret_cast<const float*>(in0_p),
    reinterpret_cast<const float*>(in1_p),
    static_cast<int>(data["triu"]),
    cov_p,
    pre_p,
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_quat_scale_to_covar_preci_fwd failed: " << _jgs_qf_err();
"""

_QUAT_COVAR_BWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsQuatBwdFn = int (*)(
    uint32_t, const float*, const float*, int,
    const float*, const float*, float*, float*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsQuatBwdFn _jgs_quat_bwd_fn() {
    static JgsQuatBwdFn fn = reinterpret_cast<JgsQuatBwdFn>(
        dlsym(RTLD_DEFAULT, "jgs_quat_scale_to_covar_preci_bwd"));
    CHECK(fn != nullptr) << "jgs_quat_scale_to_covar_preci_bwd not loaded";
    return fn;
}
static const char* _jgs_qb_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_QUAT_COVAR_BWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
const float* v_cov = (data["has_vcov"] != 0.0) ? reinterpret_cast<const float*>(in2_p) : nullptr;
const float* v_pre = (data["has_vpre"] != 0.0) ? reinterpret_cast<const float*>(in3_p) : nullptr;
int rc = _jgs_quat_bwd_fn()(
    static_cast<uint32_t>(data["N"]),
    reinterpret_cast<const float*>(in0_p),
    reinterpret_cast<const float*>(in1_p),
    static_cast<int>(data["triu"]),
    v_cov,
    v_pre,
    reinterpret_cast<float*>(out0_p),
    reinterpret_cast<float*>(out1_p),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_quat_scale_to_covar_preci_bwd failed: " << _jgs_qb_err();
"""

_SH_FWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsShFwdFn = int (*)(
    uint32_t, uint32_t, uint32_t, const float*, const float*, const bool*, float*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsShFwdFn _jgs_sh_fwd_fn() {
    static JgsShFwdFn fn = reinterpret_cast<JgsShFwdFn>(
        dlsym(RTLD_DEFAULT, "jgs_spherical_harmonics_fwd"));
    CHECK(fn != nullptr) << "jgs_spherical_harmonics_fwd not loaded";
    return fn;
}
static const char* _jgs_shf_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_SH_FWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
const bool* mask_p = (data["has_mask"] != 0.0) ? reinterpret_cast<const bool*>(in2_p) : nullptr;
int rc = _jgs_sh_fwd_fn()(
    static_cast<uint32_t>(data["N"]),
    static_cast<uint32_t>(data["K"]),
    static_cast<uint32_t>(data["deg"]),
    reinterpret_cast<const float*>(in0_p),
    reinterpret_cast<const float*>(in1_p),
    mask_p,
    reinterpret_cast<float*>(out0_p),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_spherical_harmonics_fwd failed: " << _jgs_shf_err();
"""

_SH_BWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsShBwdFn = int (*)(
    uint32_t, uint32_t, uint32_t, const float*, const float*, const bool*,
    const float*, float*, float*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsShBwdFn _jgs_sh_bwd_fn() {
    static JgsShBwdFn fn = reinterpret_cast<JgsShBwdFn>(
        dlsym(RTLD_DEFAULT, "jgs_spherical_harmonics_bwd"));
    CHECK(fn != nullptr) << "jgs_spherical_harmonics_bwd not loaded";
    return fn;
}
static const char* _jgs_shb_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_SH_BWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
const bool* mask_p = (data["has_mask"] != 0.0) ? reinterpret_cast<const bool*>(in2_p) : nullptr;
float* v_dirs_p = (data["need_vdirs"] != 0.0) ? reinterpret_cast<float*>(out1_p) : nullptr;
int rc = _jgs_sh_bwd_fn()(
    static_cast<uint32_t>(data["N"]),
    static_cast<uint32_t>(data["K"]),
    static_cast<uint32_t>(data["deg"]),
    reinterpret_cast<const float*>(in0_p),
    reinterpret_cast<const float*>(in1_p),
    mask_p,
    reinterpret_cast<const float*>(in3_p),
    reinterpret_cast<float*>(out0_p),
    v_dirs_p,
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_spherical_harmonics_bwd failed: " << _jgs_shb_err();
"""

_PROJ_FWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsProjFwdFn = int (*)(
    uint32_t, uint32_t, uint32_t,
    const float*, const float*, const float*, const float*, const float*,
    const float*, const float*,
    uint32_t, uint32_t, float, float, float, float, int,
    int32_t*, float*, float*, float*, float*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsProjFwdFn _jgs_proj_fwd_fn() {
    static JgsProjFwdFn fn = reinterpret_cast<JgsProjFwdFn>(
        dlsym(RTLD_DEFAULT, "jgs_projection_ewa_3dgs_fused_fwd"));
    CHECK(fn != nullptr) << "jgs_projection_ewa_3dgs_fused_fwd not loaded";
    return fn;
}
static const char* _jgs_pf_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_PROJ_FWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
const float* cov_p = (data["has_cov"] != 0.0) ? reinterpret_cast<const float*>(in1_p) : nullptr;
const float* quat_p = (data["has_quat"] != 0.0) ? reinterpret_cast<const float*>(in2_p) : nullptr;
const float* scale_p = (data["has_scale"] != 0.0) ? reinterpret_cast<const float*>(in3_p) : nullptr;
const float* opac_p = (data["has_opac"] != 0.0) ? reinterpret_cast<const float*>(in4_p) : nullptr;
float* comp_p = (data["want_comp"] != 0.0) ? reinterpret_cast<float*>(out4_p) : nullptr;
int rc = _jgs_proj_fwd_fn()(
    static_cast<uint32_t>(data["B"]),
    static_cast<uint32_t>(data["C"]),
    static_cast<uint32_t>(data["N"]),
    reinterpret_cast<const float*>(in0_p),
    cov_p,
    quat_p,
    scale_p,
    opac_p,
    reinterpret_cast<const float*>(in5_p),
    reinterpret_cast<const float*>(in6_p),
    static_cast<uint32_t>(data["W"]),
    static_cast<uint32_t>(data["H"]),
    static_cast<float>(data["eps2d"]),
    static_cast<float>(data["near_plane"]),
    static_cast<float>(data["far_plane"]),
    static_cast<float>(data["radius_clip"]),
    static_cast<int>(data["cam_model"]),
    reinterpret_cast<int32_t*>(out0_p),
    reinterpret_cast<float*>(out1_p),
    reinterpret_cast<float*>(out2_p),
    reinterpret_cast<float*>(out3_p),
    comp_p,
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_projection_ewa_3dgs_fused_fwd failed: " << _jgs_pf_err();
"""

_PROJ_BWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsProjBwdFn = int (*)(
    uint32_t, uint32_t, uint32_t,
    const float*, const float*, const float*, const float*,
    const float*, const float*,
    uint32_t, uint32_t, float, int,
    const int32_t*, const float*, const float*,
    const float*, const float*, const float*, const float*,
    float*, float*, float*, float*, float*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsProjBwdFn _jgs_proj_bwd_fn() {
    static JgsProjBwdFn fn = reinterpret_cast<JgsProjBwdFn>(
        dlsym(RTLD_DEFAULT, "jgs_projection_ewa_3dgs_fused_bwd"));
    CHECK(fn != nullptr) << "jgs_projection_ewa_3dgs_fused_bwd not loaded";
    return fn;
}
static const char* _jgs_pb_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_PROJ_BWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
const float* cov_p = (data["has_cov"] != 0.0) ? reinterpret_cast<const float*>(in1_p) : nullptr;
const float* quat_p = (data["has_quat"] != 0.0) ? reinterpret_cast<const float*>(in2_p) : nullptr;
const float* scale_p = (data["has_scale"] != 0.0) ? reinterpret_cast<const float*>(in3_p) : nullptr;
const float* comp_p = (data["has_comp"] != 0.0) ? reinterpret_cast<const float*>(in8_p) : nullptr;
const float* v_comp_p = (data["has_vcomp"] != 0.0) ? reinterpret_cast<const float*>(in12_p) : nullptr;
float* v_cov_p = (data["has_cov"] != 0.0) ? reinterpret_cast<float*>(out1_p) : nullptr;
float* v_quat_p = (data["has_quat"] != 0.0) ? reinterpret_cast<float*>(out2_p) : nullptr;
float* v_scale_p = (data["has_scale"] != 0.0) ? reinterpret_cast<float*>(out3_p) : nullptr;
float* v_vm_p = (data["want_vvm"] != 0.0) ? reinterpret_cast<float*>(out4_p) : nullptr;
int rc = _jgs_proj_bwd_fn()(
    static_cast<uint32_t>(data["B"]),
    static_cast<uint32_t>(data["C"]),
    static_cast<uint32_t>(data["N"]),
    reinterpret_cast<const float*>(in0_p),
    cov_p,
    quat_p,
    scale_p,
    reinterpret_cast<const float*>(in4_p),
    reinterpret_cast<const float*>(in5_p),
    static_cast<uint32_t>(data["W"]),
    static_cast<uint32_t>(data["H"]),
    static_cast<float>(data["eps2d"]),
    static_cast<int>(data["cam_model"]),
    reinterpret_cast<const int32_t*>(in6_p),
    reinterpret_cast<const float*>(in7_p),
    comp_p,
    reinterpret_cast<const float*>(in9_p),
    reinterpret_cast<const float*>(in10_p),
    reinterpret_cast<const float*>(in11_p),
    v_comp_p,
    reinterpret_cast<float*>(out0_p),
    v_cov_p,
    v_quat_p,
    v_scale_p,
    v_vm_p,
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_projection_ewa_3dgs_fused_bwd failed: " << _jgs_pb_err();
"""

_ISECT_COUNT_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsIsectCountFn = int (*)(
    int, uint32_t, uint32_t, uint32_t,
    const float*, const int32_t*, const float*,
    uint32_t, uint32_t, uint32_t, int32_t*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsIsectCountFn _jgs_ic_fn() {
    static JgsIsectCountFn fn = reinterpret_cast<JgsIsectCountFn>(
        dlsym(RTLD_DEFAULT, "jgs_intersect_tile_count"));
    CHECK(fn != nullptr) << "jgs_intersect_tile_count not loaded";
    return fn;
}
static const char* _jgs_ic_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_ISECT_COUNT_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
int rc = _jgs_ic_fn()(
    static_cast<int>(data["packed"]),
    static_cast<uint32_t>(data["I"]),
    static_cast<uint32_t>(data["N"]),
    static_cast<uint32_t>(data["nnz"]),
    reinterpret_cast<const float*>(in0_p),
    reinterpret_cast<const int32_t*>(in1_p),
    reinterpret_cast<const float*>(in2_p),
    static_cast<uint32_t>(data["tile_size"]),
    static_cast<uint32_t>(data["tile_w"]),
    static_cast<uint32_t>(data["tile_h"]),
    reinterpret_cast<int32_t*>(out0_p),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_intersect_tile_count failed: " << _jgs_ic_err();
"""

_ISECT_FILL_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsIsectFillFn = int (*)(
    int, uint32_t, uint32_t, uint32_t,
    const int64_t*, const int64_t*,
    const float*, const int32_t*, const float*, const int64_t*,
    uint32_t, uint32_t, uint32_t, int64_t*, int32_t*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsIsectFillFn _jgs_if_fn() {
    static JgsIsectFillFn fn = reinterpret_cast<JgsIsectFillFn>(
        dlsym(RTLD_DEFAULT, "jgs_intersect_tile_fill"));
    CHECK(fn != nullptr) << "jgs_intersect_tile_fill not loaded";
    return fn;
}
static const char* _jgs_if_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_ISECT_FILL_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
const int64_t* img_p = (data["packed"] != 0.0) ? reinterpret_cast<const int64_t*>(in4_p) : nullptr;
const int64_t* gid_p = (data["packed"] != 0.0) ? reinterpret_cast<const int64_t*>(in5_p) : nullptr;
int rc = _jgs_if_fn()(
    static_cast<int>(data["packed"]),
    static_cast<uint32_t>(data["I"]),
    static_cast<uint32_t>(data["N"]),
    static_cast<uint32_t>(data["nnz"]),
    img_p,
    gid_p,
    reinterpret_cast<const float*>(in0_p),
    reinterpret_cast<const int32_t*>(in1_p),
    reinterpret_cast<const float*>(in2_p),
    reinterpret_cast<const int64_t*>(in3_p),
    static_cast<uint32_t>(data["tile_size"]),
    static_cast<uint32_t>(data["tile_w"]),
    static_cast<uint32_t>(data["tile_h"]),
    reinterpret_cast<int64_t*>(out0_p),
    reinterpret_cast<int32_t*>(out1_p),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_intersect_tile_fill failed: " << _jgs_if_err();
"""

_RADIX_SORT_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsRadixSortFn = int (*)(
    uint32_t, uint32_t, uint32_t,
    const int64_t*, const int32_t*, int64_t*, int32_t*,
    void*, uint64_t, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsRadixSortFn _jgs_rs_fn() {
    static JgsRadixSortFn fn = reinterpret_cast<JgsRadixSortFn>(
        dlsym(RTLD_DEFAULT, "jgs_radix_sort_pairs"));
    CHECK(fn != nullptr) << "jgs_radix_sort_pairs not loaded";
    return fn;
}
static const char* _jgs_rs_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_RADIX_SORT_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
int rc = _jgs_rs_fn()(
    static_cast<uint32_t>(data["n_isects"]),
    static_cast<uint32_t>(data["begin_bit"]),
    static_cast<uint32_t>(data["end_bit"]),
    reinterpret_cast<const int64_t*>(in0_p),
    reinterpret_cast<const int32_t*>(in1_p),
    reinterpret_cast<int64_t*>(out0_p),
    reinterpret_cast<int32_t*>(out1_p),
    static_cast<void*>(in2_p),
    static_cast<uint64_t>(data["temp_bytes"]),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_radix_sort_pairs failed: " << _jgs_rs_err();
"""

_ISECT_OFFSET_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsIsectOffFn = int (*)(
    uint32_t, const int64_t*, uint32_t, uint32_t, uint32_t, int32_t*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsIsectOffFn _jgs_io_fn() {
    static JgsIsectOffFn fn = reinterpret_cast<JgsIsectOffFn>(
        dlsym(RTLD_DEFAULT, "jgs_intersect_offset"));
    CHECK(fn != nullptr) << "jgs_intersect_offset not loaded";
    return fn;
}
static const char* _jgs_io_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_ISECT_OFFSET_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
int rc = _jgs_io_fn()(
    static_cast<uint32_t>(data["n_isects"]),
    reinterpret_cast<const int64_t*>(in0_p),
    static_cast<uint32_t>(data["I"]),
    static_cast<uint32_t>(data["tile_w"]),
    static_cast<uint32_t>(data["tile_h"]),
    reinterpret_cast<int32_t*>(out0_p),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_intersect_offset failed: " << _jgs_io_err();
"""

_RASTER_FWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsRasterFwdFn = int (*)(
    uint32_t, uint32_t, uint32_t, uint32_t, int,
    const float*, const float*, const float*, const float*, const float*, const bool*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const int32_t*, const int32_t*,
    float*, float*, int32_t*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsRasterFwdFn _jgs_rf_fn() {
    static JgsRasterFwdFn fn = reinterpret_cast<JgsRasterFwdFn>(
        dlsym(RTLD_DEFAULT, "jgs_rasterize_to_pixels_3dgs_fwd"));
    CHECK(fn != nullptr) << "jgs_rasterize_to_pixels_3dgs_fwd not loaded";
    return fn;
}
static const char* _jgs_rf_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_RASTER_FWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
const float* bg_p = (data["has_bg"] != 0.0) ? reinterpret_cast<const float*>(in6_p) : nullptr;
const bool* mask_p = (data["has_mask"] != 0.0) ? reinterpret_cast<const bool*>(in7_p) : nullptr;
int rc = _jgs_rf_fn()(
    static_cast<uint32_t>(data["cdim"]),
    static_cast<uint32_t>(data["I"]),
    static_cast<uint32_t>(data["N"]),
    static_cast<uint32_t>(data["n_isects"]),
    static_cast<int>(data["packed"]),
    reinterpret_cast<const float*>(in0_p),
    reinterpret_cast<const float*>(in1_p),
    reinterpret_cast<const float*>(in2_p),
    reinterpret_cast<const float*>(in3_p),
    bg_p,
    mask_p,
    static_cast<uint32_t>(data["W"]),
    static_cast<uint32_t>(data["H"]),
    static_cast<uint32_t>(data["tile_size"]),
    static_cast<uint32_t>(data["tile_w"]),
    static_cast<uint32_t>(data["tile_h"]),
    reinterpret_cast<const int32_t*>(in4_p),
    reinterpret_cast<const int32_t*>(in5_p),
    reinterpret_cast<float*>(out0_p),
    reinterpret_cast<float*>(out1_p),
    reinterpret_cast<int32_t*>(out2_p),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_rasterize_to_pixels_3dgs_fwd failed: " << _jgs_rf_err();
"""

_RASTER_BWD_HEADER = r"""
#include <dlfcn.h>
#include <cstdint>
#include "stream_compat.h"
using JgsRasterBwdFn = int (*)(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int,
    const float*, const float*, const float*, const float*, const float*, const bool*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    const int32_t*, const int32_t*,
    const float*, const int32_t*, const float*, const float*,
    float*, float*, float*, float*, float*, cudaStream_t);
using JgsLastErrFn = const char* (*)(void);
static JgsRasterBwdFn _jgs_rb_fn() {
    static JgsRasterBwdFn fn = reinterpret_cast<JgsRasterBwdFn>(
        dlsym(RTLD_DEFAULT, "jgs_rasterize_to_pixels_3dgs_bwd"));
    CHECK(fn != nullptr) << "jgs_rasterize_to_pixels_3dgs_bwd not loaded";
    return fn;
}
static const char* _jgs_rb_err() {
    static JgsLastErrFn fn = reinterpret_cast<JgsLastErrFn>(dlsym(RTLD_DEFAULT, "jgs_last_error"));
    return fn ? fn() : "unknown";
}
"""

_RASTER_BWD_SRC = r"""
int device = 0;
CHECK(cudaGetDevice(&device) == cudaSuccess);
const float* bg_p = (data["has_bg"] != 0.0) ? reinterpret_cast<const float*>(in6_p) : nullptr;
const bool* mask_p = (data["has_mask"] != 0.0) ? reinterpret_cast<const bool*>(in7_p) : nullptr;
float* v_abs_p = (data["absgrad"] != 0.0) ? reinterpret_cast<float*>(out4_p) : nullptr;
int rc = _jgs_rb_fn()(
    static_cast<uint32_t>(data["cdim"]),
    static_cast<uint32_t>(data["I"]),
    static_cast<uint32_t>(data["N"]),
    static_cast<uint32_t>(data["n_isects"]),
    static_cast<uint32_t>(data["n_gauss"]),
    static_cast<int>(data["packed"]),
    reinterpret_cast<const float*>(in0_p),
    reinterpret_cast<const float*>(in1_p),
    reinterpret_cast<const float*>(in2_p),
    reinterpret_cast<const float*>(in3_p),
    bg_p,
    mask_p,
    static_cast<uint32_t>(data["W"]),
    static_cast<uint32_t>(data["H"]),
    static_cast<uint32_t>(data["tile_size"]),
    static_cast<uint32_t>(data["tile_w"]),
    static_cast<uint32_t>(data["tile_h"]),
    reinterpret_cast<const int32_t*>(in4_p),
    reinterpret_cast<const int32_t*>(in5_p),
    reinterpret_cast<const float*>(in8_p),
    reinterpret_cast<const int32_t*>(in9_p),
    reinterpret_cast<const float*>(in10_p),
    reinterpret_cast<const float*>(in11_p),
    v_abs_p,
    reinterpret_cast<float*>(out0_p),
    reinterpret_cast<float*>(out1_p),
    reinterpret_cast<float*>(out2_p),
    reinterpret_cast<float*>(out3_p),
    jittor::cuda_compute_stream(device));
CHECK(rc == 0) << "jgs_rasterize_to_pixels_3dgs_bwd failed: " << _jgs_rb_err();
"""


# ---------------------------------------------------------------------------
# Differentiable Jittor Function wrappers
# ---------------------------------------------------------------------------

_QUAT_FN_CLS = None
_SH_FN_CLS = None
_PROJ_FN_CLS = None
_RASTER_FN_CLS = None


def _get_quat_fn():
    global _QUAT_FN_CLS
    if _QUAT_FN_CLS is not None:
        return _QUAT_FN_CLS
    import jittor as jt

    class _QuatScaleToCovarPreciFn(jt.Function):
        def __init__(self, compute_covar: bool, compute_preci: bool, triu: bool):
            self.compute_covar = bool(compute_covar)
            self.compute_preci = bool(compute_preci)
            self.triu = bool(triu)

        def execute(self, quats, scales):
            load_library()
            lead = tuple(int(d) for d in quats.shape[:-1])
            n = 1
            for d in lead:
                n *= d
            q_f = _as_f32(quats).reshape(n, 4)
            s_f = _as_f32(scales).reshape(n, 3)
            mat_tail = (6,) if self.triu else (3, 3)
            cov_shape = (lead + mat_tail) if self.compute_covar else (1,)
            pre_shape = (lead + mat_tail) if self.compute_preci else (1,)
            cov, pre = jt.code(
                shapes=[cov_shape, pre_shape],
                dtypes=["float32", "float32"],
                inputs=[q_f, s_f],
                cuda_header=_QUAT_COVAR_FWD_HEADER,
                cuda_src=_QUAT_COVAR_FWD_SRC,
                data={
                    "N": float(n),
                    "triu": 1.0 if self.triu else 0.0,
                    "want_cov": 1.0 if self.compute_covar else 0.0,
                    "want_pre": 1.0 if self.compute_preci else 0.0,
                },
            )
            self._saved = (q_f, s_f, lead, n)
            return cov, pre

        def grad(self, v_cov, v_pre):
            q_f, s_f, lead, n = self._saved
            has_vcov = self.compute_covar and (v_cov is not None)
            has_vpre = self.compute_preci and (v_pre is not None)
            if not has_vcov and not has_vpre:
                return None, None
            dummy = jt.zeros((1,), dtype="float32")
            vc_in = _as_f32(v_cov) if has_vcov else dummy
            vp_in = _as_f32(v_pre) if has_vpre else dummy
            vq, vs = jt.code(
                shapes=[lead + (4,), lead + (3,)],
                dtypes=["float32", "float32"],
                inputs=[q_f, s_f, vc_in, vp_in],
                cuda_header=_QUAT_COVAR_BWD_HEADER,
                cuda_src=_QUAT_COVAR_BWD_SRC,
                data={
                    "N": float(n),
                    "triu": 1.0 if self.triu else 0.0,
                    "has_vcov": 1.0 if has_vcov else 0.0,
                    "has_vpre": 1.0 if has_vpre else 0.0,
                },
            )
            return vq, vs

    _QUAT_FN_CLS = _QuatScaleToCovarPreciFn
    return _QUAT_FN_CLS


def quat_scale_to_covar_preci(
    quats,
    scales,
    compute_covar: bool = True,
    compute_preci: bool = True,
    triu: bool = False,
):
    """Convert quaternions [..., 4] and scales [..., 3] to covariance/precision matrices."""
    _ensure_cuda_enabled()
    fn = _get_quat_fn()(compute_covar=compute_covar, compute_preci=compute_preci, triu=triu)
    cov, pre = fn(quats, scales)
    return (cov if compute_covar else None), (pre if compute_preci else None)


def _get_sh_fn():
    global _SH_FN_CLS
    if _SH_FN_CLS is not None:
        return _SH_FN_CLS
    import jittor as jt

    class _SphericalHarmonicsFn(jt.Function):
        def __init__(self, degrees_to_use: int, masks=None):
            self.degrees_to_use = int(degrees_to_use)
            self.masks = masks

        def execute(self, dirs, coeffs):
            load_library()
            lead = tuple(int(d) for d in dirs.shape[:-1])
            n = 1
            for d in lead:
                n *= d
            k = int(coeffs.shape[-2])
            d_f = _as_f32(dirs).reshape(n, 3)
            c_f = _as_f32(coeffs).reshape(n, k, 3)
            has_mask = self.masks is not None
            m_b = self.masks.cast("bool").reshape(n) if has_mask else jt.zeros((1,), dtype="bool")
            colors = jt.code(
                shape=lead + (3,),
                dtype="float32",
                inputs=[d_f, c_f, m_b],
                cuda_header=_SH_FWD_HEADER,
                cuda_src=_SH_FWD_SRC,
                data={
                    "N": float(n),
                    "K": float(k),
                    "deg": float(self.degrees_to_use),
                    "has_mask": 1.0 if has_mask else 0.0,
                },
            )
            self._saved = (d_f, c_f, m_b, has_mask, lead, n, k, not dirs.is_stop_grad())
            return colors

        def grad(self, v_colors):
            if v_colors is None:
                return None, None
            d_f, c_f, m_b, has_mask, lead, n, k, need_vdirs = self._saved
            vc = _as_f32(v_colors).reshape(n, 3)
            v_coeffs, v_dirs = jt.code(
                shapes=[lead + (k, 3), lead + (3,) if need_vdirs else (1,)],
                dtypes=["float32", "float32"],
                inputs=[d_f, c_f, m_b, vc],
                cuda_header=_SH_BWD_HEADER,
                cuda_src=_SH_BWD_SRC,
                data={
                    "N": float(n),
                    "K": float(k),
                    "deg": float(self.degrees_to_use),
                    "has_mask": 1.0 if has_mask else 0.0,
                    "need_vdirs": 1.0 if need_vdirs else 0.0,
                },
            )
            return (v_dirs if need_vdirs else None), v_coeffs

    _SH_FN_CLS = _SphericalHarmonicsFn
    return _SH_FN_CLS


def spherical_harmonics(degrees_to_use: int, dirs, coeffs, masks=None):
    """Evaluate spherical harmonics colors [..., 3] from directions [..., 3] and coeffs [..., K, 3]."""
    _ensure_cuda_enabled()
    fn = _get_sh_fn()(degrees_to_use=degrees_to_use, masks=masks)
    return fn(dirs, coeffs)


def _get_proj_fn():
    global _PROJ_FN_CLS
    if _PROJ_FN_CLS is not None:
        return _PROJ_FN_CLS
    import jittor as jt

    class _FullyFusedProjectionFn(jt.Function):
        def __init__(
            self,
            width: int,
            height: int,
            eps2d: float,
            near_plane: float,
            far_plane: float,
            radius_clip: float,
            calc_compensations: bool,
            camera_model: str,
            has_covars: bool,
            has_opacities: bool,
            batch_dims: tuple[int, ...],
        ):
            self.width = int(width)
            self.height = int(height)
            self.eps2d = float(eps2d)
            self.near_plane = float(near_plane)
            self.far_plane = float(far_plane)
            self.radius_clip = float(radius_clip)
            self.calc_compensations = bool(calc_compensations)
            self.cam_id = _CAMERA_MODEL_IDS[camera_model]
            self.has_covars = bool(has_covars)
            self.has_opacities = bool(has_opacities)
            self.batch_dims = tuple(batch_dims)

        def execute(self, means, covars, quats, scales, viewmats, Ks, opacities):
            load_library()
            B = 1
            for d in self.batch_dims:
                B *= d
            N = int(means.shape[-2])
            C = int(viewmats.shape[-3])
            m_f = _as_f32(means).reshape(B, N, 3)
            cov_f = _as_f32(covars).reshape(B, N, 6) if self.has_covars else jt.zeros((1,), dtype="float32")
            q_f = _as_f32(quats).reshape(B, N, 4) if not self.has_covars else jt.zeros((1,), dtype="float32")
            s_f = _as_f32(scales).reshape(B, N, 3) if not self.has_covars else jt.zeros((1,), dtype="float32")
            op_f = _as_f32(opacities).reshape(B, N) if self.has_opacities else jt.zeros((1,), dtype="float32")
            vm_f = _as_f32(viewmats).reshape(B, C, 4, 4)
            k_f = _as_f32(Ks).reshape(B, C, 3, 3)

            out_lead = self.batch_dims + (C, N)
            comp_shape = out_lead if self.calc_compensations else (1,)
            radii, means2d, depths, conics, compensations = jt.code(
                shapes=[
                    out_lead + (2,),
                    out_lead + (2,),
                    out_lead,
                    out_lead + (3,),
                    comp_shape,
                ],
                dtypes=["int32", "float32", "float32", "float32", "float32"],
                inputs=[m_f, cov_f, q_f, s_f, op_f, vm_f, k_f],
                cuda_header=_PROJ_FWD_HEADER,
                cuda_src=_PROJ_FWD_SRC,
                data={
                    "B": float(B),
                    "C": float(C),
                    "N": float(N),
                    "W": float(self.width),
                    "H": float(self.height),
                    "eps2d": self.eps2d,
                    "near_plane": self.near_plane,
                    "far_plane": self.far_plane,
                    "radius_clip": self.radius_clip,
                    "cam_model": float(self.cam_id),
                    "has_cov": 1.0 if self.has_covars else 0.0,
                    "has_quat": 0.0 if self.has_covars else 1.0,
                    "has_scale": 0.0 if self.has_covars else 1.0,
                    "has_opac": 1.0 if self.has_opacities else 0.0,
                    "want_comp": 1.0 if self.calc_compensations else 0.0,
                },
            )
            radii.stop_grad()
            self._saved = (
                B,
                C,
                N,
                m_f,
                cov_f,
                q_f,
                s_f,
                vm_f,
                k_f,
                radii,
                conics,
                compensations,
                not viewmats.is_stop_grad(),
            )
            return radii, means2d, depths, conics, compensations

        def grad(self, v_radii, v_means2d, v_depths, v_conics, v_comp):
            (
                B,
                C,
                N,
                m_f,
                cov_f,
                q_f,
                s_f,
                vm_f,
                k_f,
                radii,
                conics,
                compensations,
                want_vvm,
            ) = self._saved
            out_lead = self.batch_dims + (C, N)
            vm2d = _as_f32(v_means2d) if v_means2d is not None else jt.zeros(out_lead + (2,), dtype="float32")
            vd = _as_f32(v_depths) if v_depths is not None else jt.zeros(out_lead, dtype="float32")
            vcon = _as_f32(v_conics) if v_conics is not None else jt.zeros(out_lead + (3,), dtype="float32")
            has_vcomp = self.calc_compensations and (v_comp is not None)
            vcomp_in = _as_f32(v_comp) if has_vcomp else jt.zeros((1,), dtype="float32")

            v_means, v_covars, v_quats, v_scales, v_viewmats = jt.code(
                shapes=[
                    self.batch_dims + (N, 3),
                    self.batch_dims + (N, 6) if self.has_covars else (1,),
                    self.batch_dims + (N, 4) if not self.has_covars else (1,),
                    self.batch_dims + (N, 3) if not self.has_covars else (1,),
                    self.batch_dims + (C, 4, 4) if want_vvm else (1,),
                ],
                dtypes=["float32", "float32", "float32", "float32", "float32"],
                inputs=[
                    m_f,
                    cov_f,
                    q_f,
                    s_f,
                    vm_f,
                    k_f,
                    radii,
                    conics,
                    compensations,
                    vm2d,
                    vd,
                    vcon,
                    vcomp_in,
                ],
                cuda_header=_PROJ_BWD_HEADER,
                cuda_src=_PROJ_BWD_SRC,
                data={
                    "B": float(B),
                    "C": float(C),
                    "N": float(N),
                    "W": float(self.width),
                    "H": float(self.height),
                    "eps2d": self.eps2d,
                    "cam_model": float(self.cam_id),
                    "has_cov": 1.0 if self.has_covars else 0.0,
                    "has_quat": 0.0 if self.has_covars else 1.0,
                    "has_scale": 0.0 if self.has_covars else 1.0,
                    "has_comp": 1.0 if self.calc_compensations else 0.0,
                    "has_vcomp": 1.0 if has_vcomp else 0.0,
                    "want_vvm": 1.0 if want_vvm else 0.0,
                },
            )
            return (
                v_means,
                v_covars if self.has_covars else None,
                v_quats if not self.has_covars else None,
                v_scales if not self.has_covars else None,
                v_viewmats if want_vvm else None,
                None,
                None,
            )

    _PROJ_FN_CLS = _FullyFusedProjectionFn
    return _PROJ_FN_CLS


def fully_fused_projection(
    means,
    covars,
    quats,
    scales,
    viewmats,
    Ks,
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    calc_compensations: bool = False,
    camera_model: str = "pinhole",
    opacities=None,
):
    """Project 3D Gaussians into 2D screen space (fused EWA projection)."""
    import jittor as jt

    _ensure_cuda_enabled()
    if camera_model not in _CAMERA_MODEL_IDS:
        raise ValueError(
            f"Unsupported camera_model={camera_model!r}; expected one of {tuple(_CAMERA_MODEL_IDS)}"
        )
    has_covars = covars is not None
    if not has_covars and (quats is None or scales is None):
        raise ValueError("Either covars or both (quats, scales) must be provided.")
    batch_dims = tuple(int(d) for d in means.shape[:-2])
    dummy = jt.zeros((1,), dtype="float32")
    fn = _get_proj_fn()(
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        calc_compensations=calc_compensations,
        camera_model=camera_model,
        has_covars=has_covars,
        has_opacities=opacities is not None,
        batch_dims=batch_dims,
    )
    cov_in = covars if has_covars else dummy
    if has_covars and int(cov_in.shape[-1]) == 3 and cov_in.ndim == len(batch_dims) + 3:
        # Pack symmetric [..., N, 3, 3] into upper-triangular [..., N, 6].
        cov_in = jt.stack(
            [
                cov_in[..., 0, 0],
                cov_in[..., 0, 1],
                cov_in[..., 0, 2],
                cov_in[..., 1, 1],
                cov_in[..., 1, 2],
                cov_in[..., 2, 2],
            ],
            dim=-1,
        )
    radii, means2d, depths, conics, comps = fn(
        means,
        cov_in,
        dummy if has_covars else quats,
        dummy if has_covars else scales,
        viewmats,
        Ks,
        opacities if opacities is not None else dummy,
    )
    return radii, means2d, depths, conics, (comps if calc_compensations else None)


def isect_tiles(
    means2d,
    radii,
    depths,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
    packed: bool = False,
    n_images: int | None = None,
    image_ids=None,
    gaussian_ids=None,
):
    """Map projected 2D Gaussians to intersecting screen tiles and sort by (image, tile, depth)."""
    import jittor as jt

    _ensure_cuda_enabled()
    load_library()
    if packed:
        if n_images is None or image_ids is None or gaussian_ids is None:
            raise ValueError("packed=True requires n_images, image_ids, and gaussian_ids")
        I = int(n_images)
        N = 0
        nnz = int(means2d.shape[0])
        lead = (nnz,)
    else:
        lead = tuple(int(d) for d in means2d.shape[:-1])
        N = int(means2d.shape[-2])
        I = 1
        for d in means2d.shape[:-2]:
            I *= int(d)
        nnz = 0

    m2d = _as_f32(means2d)
    rad = radii if str(radii.dtype) == "int32" else radii.cast("int32")
    dep = _as_f32(depths)

    tiles_per_gauss = jt.code(
        shape=lead,
        dtype="int32",
        inputs=[m2d, rad, dep],
        cuda_header=_ISECT_COUNT_HEADER,
        cuda_src=_ISECT_COUNT_SRC,
        data={
            "packed": 1.0 if packed else 0.0,
            "I": float(I),
            "N": float(N),
            "nnz": float(nnz),
            "tile_size": float(tile_size),
            "tile_w": float(tile_width),
            "tile_h": float(tile_height),
        },
    )
    tiles_per_gauss.stop_grad()

    flat_counts = tiles_per_gauss.reshape(-1).cast("int64")
    if int(flat_counts.shape[0]) == 0:
        return (
            tiles_per_gauss,
            jt.zeros((0,), dtype="int64"),
            jt.zeros((0,), dtype="int32"),
        )
    cum_tiles = jt.cumsum(flat_counts, dim=0)
    n_isects = int(cum_tiles[-1].item())
    if n_isects == 0:
        return (
            tiles_per_gauss,
            jt.zeros((0,), dtype="int64"),
            jt.zeros((0,), dtype="int32"),
        )

    dummy_i64 = jt.zeros((1,), dtype="int64")
    img_in = image_ids.cast("int64") if packed else dummy_i64
    gid_in = gaussian_ids.cast("int64") if packed else dummy_i64
    isect_ids, flatten_ids = jt.code(
        shapes=[(n_isects,), (n_isects,)],
        dtypes=["int64", "int32"],
        inputs=[m2d, rad, dep, cum_tiles, img_in, gid_in],
        cuda_header=_ISECT_FILL_HEADER,
        cuda_src=_ISECT_FILL_SRC,
        data={
            "packed": 1.0 if packed else 0.0,
            "I": float(I),
            "N": float(N),
            "nnz": float(nnz),
            "tile_size": float(tile_size),
            "tile_w": float(tile_width),
            "tile_h": float(tile_height),
        },
    )

    if sort:
        n_tiles = tile_width * tile_height
        tile_n_bits = _calc_n_bits(n_tiles)
        image_n_bits = _calc_n_bits(I)
        end_bit = min(64, 32 + tile_n_bits + image_n_bits)
        temp_bytes = radix_sort_temp_bytes(n_isects, 0, end_bit)
        temp_buf = jt.empty((max(1, temp_bytes),), dtype="uint8")
        isect_ids, flatten_ids = jt.code(
            shapes=[(n_isects,), (n_isects,)],
            dtypes=["int64", "int32"],
            inputs=[isect_ids, flatten_ids, temp_buf],
            cuda_header=_RADIX_SORT_HEADER,
            cuda_src=_RADIX_SORT_SRC,
            data={
                "n_isects": float(n_isects),
                "begin_bit": 0.0,
                "end_bit": float(end_bit),
                "temp_bytes": float(temp_bytes),
            },
        )

    isect_ids.stop_grad()
    flatten_ids.stop_grad()
    return tiles_per_gauss, isect_ids, flatten_ids


def isect_offset_encode(
    isect_ids,
    n_images: int,
    tile_width: int,
    tile_height: int,
):
    """Encode sorted tile intersection IDs into per-tile offset ranges [I, tile_height, tile_width]."""
    import jittor as jt

    _ensure_cuda_enabled()
    load_library()
    n_isects = int(isect_ids.shape[0])
    if n_isects == 0:
        out = jt.zeros((int(n_images), int(tile_height), int(tile_width)), dtype="int32")
        out.stop_grad()
        return out
    ids = isect_ids if str(isect_ids.dtype) == "int64" else isect_ids.cast("int64")
    offsets = jt.code(
        shape=(int(n_images), int(tile_height), int(tile_width)),
        dtype="int32",
        inputs=[ids],
        cuda_header=_ISECT_OFFSET_HEADER,
        cuda_src=_ISECT_OFFSET_SRC,
        data={
            "n_isects": float(n_isects),
            "I": float(n_images),
            "tile_w": float(tile_width),
            "tile_h": float(tile_height),
        },
    )
    offsets.stop_grad()
    return offsets


def _next_supported_cdim(channels: int) -> int:
    for c in SUPPORTED_CDIMS:
        if c >= channels:
            return c
    raise ValueError(
        f"Channel dimension {channels} exceeds max compiled CDIM {max(SUPPORTED_CDIMS)}"
    )


def _get_raster_fn():
    global _RASTER_FN_CLS
    if _RASTER_FN_CLS is not None:
        return _RASTER_FN_CLS
    import jittor as jt

    class _RasterizeToPixelsFn(jt.Function):
        def __init__(
            self,
            image_width: int,
            image_height: int,
            tile_size: int,
            isect_offsets,
            flatten_ids,
            masks=None,
            packed: bool = False,
            absgrad: bool = False,
            absgrad_sink: list | None = None,
        ):
            self.image_width = int(image_width)
            self.image_height = int(image_height)
            self.tile_size = int(tile_size)
            self.isect_offsets = isect_offsets
            self.flatten_ids = flatten_ids
            self.masks = masks
            self.packed = bool(packed)
            self.absgrad = bool(absgrad)
            self.absgrad_sink = absgrad_sink

        def execute(self, means2d, conics, colors, opacities, backgrounds):
            load_library()
            has_bg = backgrounds is not None and int(backgrounds.ndim) >= 1 and int(backgrounds.shape[-1]) == int(colors.shape[-1])
            cdim = int(colors.shape[-1])
            tile_height = int(self.isect_offsets.shape[-2])
            tile_width = int(self.isect_offsets.shape[-1])
            image_dims = tuple(int(d) for d in self.isect_offsets.shape[:-2])
            I = 1
            for d in image_dims:
                I *= d
            N = 0 if self.packed else int(means2d.shape[-2])
            n_isects = int(self.flatten_ids.shape[0])
            n_gauss = int(means2d.shape[0]) if self.packed else (I * N)

            m2d = _as_f32(means2d)
            con = _as_f32(conics)
            col = _as_f32(colors)
            opac = _as_f32(opacities)
            offs = self.isect_offsets.cast("int32")
            fids = self.flatten_ids.cast("int32")
            bg_in = _as_f32(backgrounds) if has_bg else jt.zeros((1,), dtype="float32")
            has_mask = self.masks is not None
            mask_in = self.masks.cast("bool") if has_mask else jt.zeros((1,), dtype="bool")

            out_colors, out_alphas, last_ids = jt.code(
                shapes=[
                    image_dims + (self.image_height, self.image_width, cdim),
                    image_dims + (self.image_height, self.image_width, 1),
                    image_dims + (self.image_height, self.image_width),
                ],
                dtypes=["float32", "float32", "int32"],
                inputs=[m2d, con, col, opac, offs, fids, bg_in, mask_in],
                cuda_header=_RASTER_FWD_HEADER,
                cuda_src=_RASTER_FWD_SRC,
                data={
                    "cdim": float(cdim),
                    "I": float(I),
                    "N": float(N),
                    "n_isects": float(n_isects),
                    "packed": 1.0 if self.packed else 0.0,
                    "W": float(self.image_width),
                    "H": float(self.image_height),
                    "tile_size": float(self.tile_size),
                    "tile_w": float(tile_width),
                    "tile_h": float(tile_height),
                    "has_bg": 1.0 if has_bg else 0.0,
                    "has_mask": 1.0 if has_mask else 0.0,
                },
            )
            last_ids.stop_grad()
            self._saved = (
                cdim,
                I,
                N,
                n_isects,
                n_gauss,
                tile_width,
                tile_height,
                has_bg,
                has_mask,
                m2d,
                con,
                col,
                opac,
                offs,
                fids,
                bg_in,
                mask_in,
                out_alphas,
                last_ids,
                tuple(int(d) for d in means2d.shape),
                tuple(int(d) for d in conics.shape),
                tuple(int(d) for d in colors.shape),
                tuple(int(d) for d in opacities.shape),
                tuple(int(d) for d in backgrounds.shape) if has_bg else (),
            )
            return out_colors, out_alphas

        def grad(self, v_render_colors, v_render_alphas):
            (
                cdim,
                I,
                N,
                n_isects,
                n_gauss,
                tile_width,
                tile_height,
                has_bg,
                has_mask,
                m2d,
                con,
                col,
                opac,
                offs,
                fids,
                bg_in,
                mask_in,
                out_alphas,
                last_ids,
                m2d_shape,
                con_shape,
                col_shape,
                opac_shape,
                bg_shape,
            ) = self._saved
            v_rc = (
                _as_f32(v_render_colors)
                if v_render_colors is not None
                else jt.zeros(tuple(int(d) for d in out_alphas.shape[:-1]) + (cdim,), dtype="float32")
            )
            v_ra = (
                _as_f32(v_render_alphas)
                if v_render_alphas is not None
                else jt.zeros(tuple(int(d) for d in out_alphas.shape), dtype="float32")
            )
            v_m2d, v_con, v_col, v_opac, v_m2d_abs = jt.code(
                shapes=[
                    m2d_shape,
                    con_shape,
                    col_shape,
                    opac_shape,
                    m2d_shape if self.absgrad else (1,),
                ],
                dtypes=["float32", "float32", "float32", "float32", "float32"],
                inputs=[
                    m2d,
                    con,
                    col,
                    opac,
                    offs,
                    fids,
                    bg_in,
                    mask_in,
                    out_alphas,
                    last_ids,
                    v_rc,
                    v_ra,
                ],
                cuda_header=_RASTER_BWD_HEADER,
                cuda_src=_RASTER_BWD_SRC,
                data={
                    "cdim": float(cdim),
                    "I": float(I),
                    "N": float(N),
                    "n_isects": float(n_isects),
                    "n_gauss": float(n_gauss),
                    "packed": 1.0 if self.packed else 0.0,
                    "W": float(self.image_width),
                    "H": float(self.image_height),
                    "tile_size": float(self.tile_size),
                    "tile_w": float(tile_width),
                    "tile_h": float(tile_height),
                    "has_bg": 1.0 if has_bg else 0.0,
                    "has_mask": 1.0 if has_mask else 0.0,
                    "absgrad": 1.0 if self.absgrad else 0.0,
                },
            )
            if self.absgrad and self.absgrad_sink is not None:
                self.absgrad_sink.append(v_m2d_abs)
            v_bg = None
            if has_bg:
                # Background contribution is (1 - alpha) * bg per pixel.
                v_bg = (v_rc * (1.0 - out_alphas)).sum(dims=(-3, -2)).reshape(bg_shape)
            return v_m2d, v_con, v_col, v_opac, v_bg

    _RASTER_FN_CLS = _RasterizeToPixelsFn
    return _RASTER_FN_CLS


def rasterize_to_pixels(
    means2d,
    conics,
    colors,
    opacities,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets,
    flatten_ids,
    backgrounds=None,
    masks=None,
    packed: bool = False,
    absgrad: bool = False,
    absgrad_sink: list | None = None,
):
    """Differentiable 3DGS tile-based rasterization to pixels."""
    import jittor as jt

    _ensure_cuda_enabled()
    channels = int(colors.shape[-1])
    target_cdim = _next_supported_cdim(channels)
    pad = target_cdim - channels
    if pad > 0:
        col_in = jt.concat(
            [_as_f32(colors), jt.zeros(tuple(int(d) for d in colors.shape[:-1]) + (pad,), dtype="float32")],
            dim=-1,
        )
        if backgrounds is not None:
            bg_in = jt.concat(
                [_as_f32(backgrounds), jt.zeros(tuple(int(d) for d in backgrounds.shape[:-1]) + (pad,), dtype="float32")],
                dim=-1,
            )
        else:
            bg_in = jt.zeros((0,), dtype="float32")
    else:
        col_in = _as_f32(colors)
        bg_in = _as_f32(backgrounds) if backgrounds is not None else jt.zeros((0,), dtype="float32")

    fn = _get_raster_fn()(
        image_width=image_width,
        image_height=image_height,
        tile_size=tile_size,
        isect_offsets=isect_offsets,
        flatten_ids=flatten_ids,
        masks=masks,
        packed=packed,
        absgrad=absgrad,
        absgrad_sink=absgrad_sink,
    )
    render_colors, render_alphas = fn(means2d, conics, col_in, opacities, bg_in)
    if pad > 0:
        render_colors = render_colors[..., :channels]
    return render_colors, render_alphas
'''


PY_RENDERING_SRC = r'''"""High-level gsplat-compatible rasterization() API for Jittor."""

from __future__ import annotations

import math

from ._ops import (
    fully_fused_projection,
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels,
    spherical_harmonics,
)


def _camera_centers_from_viewmats(viewmats):
    """Compute world-space camera centers -R^T t from world-to-camera [..., C, 4, 4] viewmats."""
    import jittor as jt

    # For rigid SE(3) viewmat [R | t; 0 | 1], inverse translation is -R^T @ t.
    R = viewmats[..., :3, :3]
    t = viewmats[..., :3, 3:4]
    campos = -jt.matmul(R.transpose(-1, -2), t).squeeze(-1)
    return campos


def rasterization(
    means,
    quats,
    scales,
    opacities,
    colors,
    viewmats,
    Ks,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    sh_degree: int | None = None,
    tile_size: int = 16,
    backgrounds=None,
    render_mode: str = "RGB",
    absgrad: bool = False,
    rasterize_mode: str = "classic",
    channel_chunk: int = 32,
    camera_model: str = "pinhole",
    covars=None,
):
    """Differentiable 3D Gaussian Splatting rasterizer matching gsplat.rasterization().

    Args:
        means: [..., N, 3] 3D Gaussian centers.
        quats: [..., N, 4] quaternions (w, x, y, z); ignored if covars is provided.
        scales: [..., N, 3] 3D scales; ignored if covars is provided.
        opacities: [..., N] opacities in [0, 1].
        colors: [..., N, D] or [..., C, N, D] features, or [..., (C,) N, K, 3] SH coeffs.
        viewmats: [..., C, 4, 4] world-to-camera extrinsic matrices.
        Ks: [..., C, 3, 3] camera intrinsic matrices.
        width: Output image width in pixels.
        height: Output image height in pixels.
        sh_degree: If not None, evaluate spherical harmonics up to this degree.
        render_mode: One of "RGB", "D", "ED", "RGB+D", "RGB+ED".
        rasterize_mode: "classic" or "antialiased".
        camera_model: "pinhole", "ortho", or "fisheye".

    Returns:
        (render_colors, render_alphas, meta)
    """
    import jittor as jt

    if render_mode not in ("RGB", "D", "ED", "RGB+D", "RGB+ED"):
        raise ValueError(f"Unsupported render_mode={render_mode!r}")
    if rasterize_mode not in ("classic", "antialiased"):
        raise ValueError(f"Unsupported rasterize_mode={rasterize_mode!r}")

    batch_dims = tuple(int(d) for d in means.shape[:-2])
    num_batch_dims = len(batch_dims)
    B = 1
    for d in batch_dims:
        B *= d
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    I = B * C

    radii, means2d, depths, conics, compensations = fully_fused_projection(
        means=means,
        covars=covars,
        quats=quats,
        scales=scales,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        calc_compensations=(rasterize_mode == "antialiased"),
        camera_model=camera_model,
        opacities=opacities,
    )

    opac_bc = opacities.unsqueeze(-2).expand(batch_dims + (C, N))
    if compensations is not None:
        opac_bc = opac_bc * compensations

    if sh_degree is None:
        if colors.ndim == num_batch_dims + 2:
            col_bc = colors.unsqueeze(-3).expand(batch_dims + (C, N, int(colors.shape[-1])))
        else:
            col_bc = colors
    else:
        campos = _camera_centers_from_viewmats(viewmats)  # [..., C, 3]
        dirs = means.unsqueeze(-3) - campos.unsqueeze(-2)  # [..., C, N, 3]
        masks = (radii[..., 0] > 0) & (radii[..., 1] > 0)
        if colors.ndim == num_batch_dims + 3:
            K = int(colors.shape[-2])
            shs = colors.unsqueeze(-4).expand(batch_dims + (C, N, K, 3))
        else:
            shs = colors
        col_bc = spherical_harmonics(sh_degree, dirs, shs, masks=masks)
        col_bc = jt.maximum(col_bc + 0.5, 0.0)

    if render_mode in ("RGB+D", "RGB+ED"):
        col_bc = jt.concat([col_bc, depths.unsqueeze(-1)], dim=-1)
        if backgrounds is not None:
            backgrounds = jt.concat(
                [backgrounds, jt.zeros(tuple(int(d) for d in backgrounds.shape[:-1]) + (1,), dtype="float32")],
                dim=-1,
            )
    elif render_mode in ("D", "ED"):
        col_bc = depths.unsqueeze(-1)
        if backgrounds is not None:
            backgrounds = jt.zeros(tuple(int(d) for d in backgrounds.shape[:-1]) + (1,), dtype="float32")

    tile_width = int(math.ceil(width / float(tile_size)))
    tile_height = int(math.ceil(height / float(tile_size)))
    tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d=means2d,
        radii=radii,
        depths=depths,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        sort=True,
        packed=False,
    )
    isect_offsets = isect_offset_encode(isect_ids, I, tile_width, tile_height)
    isect_offsets = isect_offsets.reshape(batch_dims + (C, tile_height, tile_width))

    channels = int(col_bc.shape[-1])
    absgrad_sink: list = []
    if channels > channel_chunk and channels > 129:
        out_chunks = []
        render_alphas = None
        for start in range(0, channels, channel_chunk):
            end = min(channels, start + channel_chunk)
            bg_c = backgrounds[..., start:end] if backgrounds is not None else None
            rc, ra = rasterize_to_pixels(
                means2d=means2d,
                conics=conics,
                colors=col_bc[..., start:end],
                opacities=opac_bc,
                image_width=width,
                image_height=height,
                tile_size=tile_size,
                isect_offsets=isect_offsets,
                flatten_ids=flatten_ids,
                backgrounds=bg_c,
                packed=False,
                absgrad=(absgrad and start == 0),
                absgrad_sink=absgrad_sink if (absgrad and start == 0) else None,
            )
            out_chunks.append(rc)
            if render_alphas is None:
                render_alphas = ra
        render_colors = jt.concat(out_chunks, dim=-1)
    else:
        render_colors, render_alphas = rasterize_to_pixels(
            means2d=means2d,
            conics=conics,
            colors=col_bc,
            opacities=opac_bc,
            image_width=width,
            image_height=height,
            tile_size=tile_size,
            isect_offsets=isect_offsets,
            flatten_ids=flatten_ids,
            backgrounds=backgrounds,
            packed=False,
            absgrad=absgrad,
            absgrad_sink=absgrad_sink if absgrad else None,
        )

    if render_mode in ("ED", "RGB+ED"):
        alpha_clamped = jt.maximum(render_alphas, 1e-10)
        if render_mode == "ED":
            render_colors = render_colors / alpha_clamped
        else:
            rgb_part = render_colors[..., :-1]
            d_part = render_colors[..., -1:] / alpha_clamped
            render_colors = jt.concat([rgb_part, d_part], dim=-1)

    meta = {
        "camera_ids": None,
        "gaussian_ids": None,
        "radii": radii,
        "means2d": means2d,
        "depths": depths,
        "conics": conics,
        "opacities": opac_bc,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "tiles_per_gauss": tiles_per_gauss,
        "isect_ids": isect_ids,
        "flatten_ids": flatten_ids,
        "isect_offsets": isect_offsets,
        "width": width,
        "height": height,
        "tile_size": tile_size,
        "n_cameras": C,
        "absgrad_sink": absgrad_sink,
    }
    return render_colors, render_alphas, meta
'''


PY_INIT_SRC = '''"""Precompiled pure C-ABI gsplat (3D Gaussian Splatting) package for Jittor."""

from ._lib import (
    BUILT_ARCHS,
    CUDA_MAJOR,
    SUPPORTED_CDIMS,
    __version__,
    info,
    is_available,
    library_path,
    load_library,
)
from ._ops import (
    fully_fused_projection,
    isect_offset_encode,
    isect_tiles,
    quat_scale_to_covar_preci,
    rasterize_to_pixels,
    spherical_harmonics,
)
from .rendering import rasterization

__all__ = [
    "BUILT_ARCHS",
    "CUDA_MAJOR",
    "SUPPORTED_CDIMS",
    "__version__",
    "fully_fused_projection",
    "info",
    "is_available",
    "isect_offset_encode",
    "isect_tiles",
    "library_path",
    "load_library",
    "quat_scale_to_covar_preci",
    "rasterization",
    "rasterize_to_pixels",
    "spherical_harmonics",
]
'''


# ---------------------------------------------------------------------------
# Build / packaging helpers
# ---------------------------------------------------------------------------

def detect_gsplat_version(gsplat_root: Path) -> str:
    ver_py = gsplat_root / "gsplat" / "version.py"
    if ver_py.is_file():
        m = re.search(
            r'__version__\s*=\s*["\']([^"\']+)["\']',
            ver_py.read_text(encoding="utf-8", errors="ignore"),
        )
        if m:
            return m.group(1)
    return "1.5.3"


def parse_archs(spec: str) -> tuple[int, ...]:
    vals: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v < 75:
            raise ValueError(f"gsplat precompiled wheel requires SM >= 75, got {v}")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError("Empty --archs list")
    return tuple(sorted(vals))


def parse_cdims(spec: str) -> tuple[int, ...]:
    if spec.strip().lower() == "all":
        return DEFAULT_CDIMS
    vals: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v <= 0:
            raise ValueError(f"Invalid CDIM: {v}")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError("Empty --cdims list")
    return tuple(sorted(vals))


def _gencode_flags(archs: tuple[int, ...]) -> list[str]:
    flags: list[str] = []
    for sm in archs:
        flags.extend(["-gencode", f"arch=compute_{sm},code=sm_{sm}"])
    top = max(archs)
    flags.extend(["-gencode", f"arch=compute_{top},code=compute_{top}"])
    return flags


def _compile_one(cmd: list[str], label: str) -> tuple[str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Compilation failed for {label}:\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    return label, time.monotonic() - t0


def compile_gsplat_so(
    gsplat_root: Path,
    build_dir: Path,
    nvcc_path: Path,
    cuda_includes: list[Path],
    cuda_libs: list[Path],
    ccbin: Path | None,
    archs: tuple[int, ...],
    cdims: tuple[int, ...],
    gsplat_version: str,
    cuda_major: int,
    jobs: int,
    threads_per_nvcc: int,
) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    kernels_dir = build_dir / "kernels"
    kernels_dir.mkdir(parents=True, exist_ok=True)
    src_dir = build_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    obj_dir = build_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    csrc_root = gsplat_root / "gsplat" / "cuda" / "csrc"
    inc_root = gsplat_root / "gsplat" / "cuda" / "include"
    glm_root = csrc_root / "third_party" / "glm"
    if not glm_root.is_dir():
        raise FileNotFoundError(
            f"gsplat glm submodule not found at {glm_root}; clone with --recursive"
        )

    for fname in UPSTREAM_KERNEL_FILES:
        src = csrc_root / fname
        if not src.is_file():
            raise FileNotFoundError(f"Expected gsplat kernel file not found: {src}")
        extracted = extract_pure_cuda_kernels(src)
        (kernels_dir / (src.stem + ".cuh")).write_text(extracted, encoding="utf-8")

    (build_dir / "jgs_common.h").write_text(JGS_COMMON_H, encoding="utf-8")

    cu_sources: list[Path] = []
    for name, content in (
        ("jgs_quat_covar.cu", JGS_QUAT_COVAR_CU),
        ("jgs_sh.cu", JGS_SH_CU),
        ("jgs_proj.cu", JGS_PROJ_CU),
        ("jgs_isect.cu", JGS_ISECT_CU),
        ("jgs_dispatch.cu", _render_dispatch_cu(cdims, gsplat_version)),
    ):
        p = src_dir / name
        p.write_text(content, encoding="utf-8")
        cu_sources.append(p)

    for cdim in cdims:
        fwd_p = src_dir / f"jgs_raster_fwd_{cdim}.cu"
        fwd_p.write_text(JGS_RASTER_FWD_TEMPLATE.format(cdim=cdim), encoding="utf-8")
        cu_sources.append(fwd_p)

        bwd_p = src_dir / f"jgs_raster_bwd_{cdim}.cu"
        bwd_p.write_text(JGS_RASTER_BWD_TEMPLATE.format(cdim=cdim), encoding="utf-8")
        cu_sources.append(bwd_p)

    include_dirs = [build_dir, inc_root, glm_root, *cuda_includes]
    inc_flags = [f"-I{d}" for d in include_dirs if d.is_dir()]
    gencodes = _gencode_flags(archs)

    tasks: list[tuple[list[str], str, Path]] = []
    for src in cu_sources:
        obj = obj_dir / (src.stem + ".o")
        cmd = [
            str(nvcc_path),
            "-c",
            str(src),
            "-o",
            str(obj),
            "-std=c++17",
            "-O3",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "-DGLM_ENABLE_EXPERIMENTAL",
            "-Xcompiler=-fPIC,-O3",
            *gencodes,
            *inc_flags,
        ]
        if threads_per_nvcc > 1:
            cmd.append(f"--threads={threads_per_nvcc}")
        if ccbin is not None:
            cmd.append(f"-ccbin={ccbin}")
        tasks.append((cmd, src.name, obj))

    t0 = time.monotonic()
    print(
        f"[build-gsplat] Compiling {len(tasks)} translation units for SM {archs} "
        f"(CDIMs={cdims}, jobs={jobs}) ...",
        flush=True,
    )
    objs: list[Path] = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = {pool.submit(_compile_one, cmd, label): (label, obj) for cmd, label, obj in tasks}
        done = 0
        for fut in as_completed(futs):
            label, obj = futs[fut]
            _, dt = fut.result()
            done += 1
            objs.append(obj)
            print(f"[build-gsplat] [{done}/{len(tasks)}] {label} ({dt:.1f}s)", flush=True)

    so_path = build_dir / "libjittor_gsplat.so"
    link_cmd = [
        str(nvcc_path),
        "-shared",
        "--compiler-options=-fPIC",
        "-Xlinker",
        "-soname,libjittor_gsplat.so",
        "-o",
        str(so_path),
    ]
    if cuda_libs:
        link_cmd.extend(["--cudart", "none"])
    else:
        link_cmd.extend(["--cudart", "shared"])
    if ccbin is not None:
        link_cmd.append(f"-ccbin={ccbin}")
    link_cmd.extend(str(o) for o in sorted(objs))
    if cuda_libs:
        for lib_dir in cuda_libs:
            link_cmd.append(f"-L{lib_dir}")
        link_cmd.extend(["-Xlinker", f"-l:libcudart.so.{cuda_major}"])

    print(f"[build-gsplat] Linking {so_path.name} ...", flush=True)
    proc = subprocess.run(link_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc link failed:\n{proc.stdout}\n{proc.stderr}")
    elapsed = time.monotonic() - t0
    print(
        f"[build-gsplat] Built {so_path} ({so_path.stat().st_size / (1024 * 1024):.1f} MiB) "
        f"in {elapsed:.1f}s",
        flush=True,
    )
    return so_path


def _wheel_platform_tag(arch: str) -> str:
    if arch in ("aarch64", "arm64"):
        return "manylinux_2_17_aarch64"
    return "manylinux_2_17_x86_64"


def _record_entry(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={encoded},{len(data)}"


def _zip_info(arcname: str, mode: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = ((stat.S_IFREG | mode) & 0xFFFF) << 16
    return info


def _make_python_files(
    gsplat_version: str,
    cuda_major: int,
    archs: tuple[int, ...],
    cdims: tuple[int, ...],
) -> dict[str, bytes]:
    return {
        "gsplat_jittor/__init__.py": PY_INIT_SRC.encode("utf-8"),
        "gsplat_jittor/_lib.py": PY_LIB_TEMPLATE.format(
            gsplat_version=gsplat_version,
            cuda_major=cuda_major,
            built_archs=archs,
            supported_cdims=cdims,
        ).encode("utf-8"),
        "gsplat_jittor/_ops.py": PY_OPS_SRC.encode("utf-8"),
        "gsplat_jittor/rendering.py": PY_RENDERING_SRC.encode("utf-8"),
    }


def package_gsplat_wheel(
    so_path: Path,
    output_dir: Path,
    gsplat_version: str,
    cuda_major: int = 12,
    archs: tuple[int, ...] = (80, 86, 89, 90),
    cdims: tuple[int, ...] = DEFAULT_CDIMS,
    arch: str = "x86_64",
) -> Path:
    dist_name = f"jittor-gsplat-cu{cuda_major}"
    dist_norm = f"jittor_gsplat_cu{cuda_major}"
    plat_tag = _wheel_platform_tag(arch)
    wheel_path = output_dir / f"{dist_norm}-{gsplat_version}-py3-none-{plat_tag}.whl"
    dist_info = f"{dist_norm}-{gsplat_version}.dist-info"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = "\n".join(
        [
            "Metadata-Version: 2.1",
            f"Name: {dist_name}",
            f"Version: {gsplat_version}",
            f"Summary: Precompiled pure C-ABI gsplat {gsplat_version} (CUDA {cuda_major}) 3DGS wheel for Jittor",
            "Requires-Python: >=3.9",
            "License: Apache-2.0",
            "",
        ]
    ).encode("utf-8")

    wheel_meta = "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: jittor-build-gsplat-wheel",
            "Root-Is-Purelib: false",
            f"Tag: py3-none-{plat_tag}",
            "",
        ]
    ).encode("utf-8")

    py_files = _make_python_files(gsplat_version, cuda_major, archs, cdims)
    so_bytes = so_path.read_bytes()

    records: list[str] = []
    with zipfile.ZipFile(
        wheel_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for arcname, data in sorted(py_files.items()):
            zf.writestr(_zip_info(arcname, 0o644), data)
            records.append(_record_entry(arcname, data))

        so_arc = "gsplat_jittor/lib/libjittor_gsplat.so"
        zf.writestr(_zip_info(so_arc, 0o755), so_bytes)
        records.append(_record_entry(so_arc, so_bytes))

        for name, data in (
            (f"{dist_info}/METADATA", metadata),
            (f"{dist_info}/WHEEL", wheel_meta),
        ):
            zf.writestr(_zip_info(name, 0o644), data)
            records.append(_record_entry(name, data))

        record_name = f"{dist_info}/RECORD"
        records.append(f"{record_name},,")
        zf.writestr(
            _zip_info(record_name, 0o644), ("\n".join(records) + "\n").encode("utf-8")
        )

    return wheel_path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gsplat-root",
        required=True,
        type=Path,
        help="Path to nerfstudio-project/gsplat checkout (with third_party/glm).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where the wheel is written.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Optional persistent build/object cache directory.",
    )
    parser.add_argument(
        "--nvcc-path",
        type=Path,
        default=None,
        help="Path to nvcc (defaults to PATH nvcc).",
    )
    parser.add_argument(
        "--cuda-include",
        action="append",
        type=Path,
        default=[],
        help="Extra CUDA include directory (repeatable).",
    )
    parser.add_argument(
        "--cuda-lib",
        action="append",
        type=Path,
        default=[],
        help="Extra CUDA library directory containing libcudart.so.<MAJOR>.",
    )
    parser.add_argument(
        "--ccbin",
        type=Path,
        default=None,
        help="Host C++ compiler passed to nvcc -ccbin.",
    )
    parser.add_argument("--cuda-major", type=int, default=12)
    parser.add_argument(
        "--archs",
        default="80,86,89,90",
        help="Comma-separated CUDA SM architectures (default: 80,86,89,90 + compute_90 PTX).",
    )
    parser.add_argument(
        "--cdims",
        default="all",
        help="Comma-separated channel dimensions or 'all' (1..129).",
    )
    parser.add_argument("--version", default=None)
    parser.add_argument(
        "--arch", default=platform.machine(), choices=("x86_64", "aarch64")
    )
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 8, 16))
    parser.add_argument("--threads-per-nvcc", type=int, default=1)
    args = parser.parse_args(argv)

    nvcc = args.nvcc_path or Path(shutil.which("nvcc") or "")
    if not nvcc or not nvcc.is_file():
        print("Error: nvcc not found; pass --nvcc-path", file=sys.stderr)
        return 2

    gsplat_version = args.version or detect_gsplat_version(args.gsplat_root)
    archs = parse_archs(args.archs)
    cdims = parse_cdims(args.cdims)

    if args.build_dir is not None:
        so_path = compile_gsplat_so(
            args.gsplat_root,
            args.build_dir,
            nvcc,
            args.cuda_include,
            args.cuda_lib,
            args.ccbin,
            archs,
            cdims,
            gsplat_version,
            args.cuda_major,
            args.jobs,
            args.threads_per_nvcc,
        )
        whl = package_gsplat_wheel(
            so_path,
            args.output_dir,
            gsplat_version,
            args.cuda_major,
            archs,
            cdims,
            args.arch,
        )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            so_path = compile_gsplat_so(
                args.gsplat_root,
                Path(tmp),
                nvcc,
                args.cuda_include,
                args.cuda_lib,
                args.ccbin,
                archs,
                cdims,
                gsplat_version,
                args.cuda_major,
                args.jobs,
                args.threads_per_nvcc,
            )
            whl = package_gsplat_wheel(
                so_path,
                args.output_dir,
                gsplat_version,
                args.cuda_major,
                archs,
                cdims,
                args.arch,
            )

    print(f"Built wheel: {whl} ({whl.stat().st_size / (1024 * 1024):.1f} MiB)")
    print(f"  sha256: {_sha256_file(whl)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
