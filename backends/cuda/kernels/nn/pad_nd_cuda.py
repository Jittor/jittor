"""CUDA fast path for 3-D and 5-D tensor padding (forward + lock-free backward).

Supports ``constant``, ``replicate``, ``reflect``, and ``circular`` modes across
``float32``, ``float16``, ``bfloat16``, ``float64``, ``int32``, and ``int64``
with zero host synchronization (CUDA-graph capture safe).

Backward:
- ``constant`` mode returns a zero-copy slice matching ``FastPad4dOp::grad``,
  allowing upstream elementwise gradients to fuse with zero extra VRAM.
- ``replicate`` / ``reflect`` / ``circular`` modes use an input-centric gather
  formulation with zero ``atomicAdd`` and zero ``cudaMemsetAsync``, making
  gradients 100% deterministic and immune to border atomic contention.
"""

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._runtime.dispatch import optional_kernel

_PAD_MODES = {
    "constant": 0,
    "replicate": 1,
    "reflect": 2,
    "circular": 3,
}

_HEADER = r"""
#include <stdint.h>

template <int MODE>
__device__ __forceinline__ int64_t jt_pad_map_idx(
        int64_t out_idx, int64_t S, int64_t p0, bool& oob) {
    int64_t i = out_idx - p0;
    if constexpr (MODE == 0) {
        if (i < 0 || i >= S) { oob = true; return 0; }
        return i;
    } else if constexpr (MODE == 1) {
        if (i < 0) return 0;
        if (i >= S) return S - 1;
        return i;
    } else if constexpr (MODE == 2) {
        if (i < 0) return -i;
        if (i >= S) return 2 * (S - 1) - i;
        return i;
    } else {
        if (i < 0) return i + S;
        if (i >= S) return i - S;
        return i;
    }
}

template <int MODE>
__device__ __forceinline__ int jt_pad_bwd_indices(
        int64_t i, int64_t S, int64_t p0, int64_t p1, int64_t out_idx[3]) {
    int cnt = 0;
    out_idx[cnt++] = i + p0;
    if constexpr (MODE == 2) {
        if (i >= 1 && i <= p0) out_idx[cnt++] = p0 - i;
        if (i >= S - 1 - p1 && i <= S - 2) out_idx[cnt++] = 2 * (S - 1) + p0 - i;
    } else if constexpr (MODE == 3) {
        if (i >= S - p0) out_idx[cnt++] = i - (S - p0);
        if (i < p1) out_idx[cnt++] = p0 + S + i;
    }
    return cnt;
}

template <typename T, int MODE>
__global__ static void jt_pad_3d_fwd_k(
        const T* __restrict__ x, T* __restrict__ y,
        int64_t NC, int64_t W, int64_t oW,
        int64_t pl, T fill_val) {
    for (int64_t ow = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         ow < oW;
         ow += (int64_t)gridDim.x * blockDim.x) {
        bool oob = false;
        const int64_t iw = jt_pad_map_idx<MODE>(ow, W, pl, oob);
        for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
            y[nc * oW + ow] = oob ? fill_val : x[nc * W + iw];
        }
    }
}

// 128-bit vectorized 3D forward: pure uint4 copy across the entire interior
// [pl, pl + W), exact per-element mapping only on the small left/right borders.
template <typename T, int MODE>
__global__ static void jt_pad_3d_fwd_u4_k(
        const T* __restrict__ x, T* __restrict__ y,
        int64_t NC, int64_t W, int64_t oW,
        int64_t pl, T fill_val, uint4 fill_v) {
    constexpr int V = 16 / (int)sizeof(T);
    const int64_t Wv = W / V;
    const int64_t oWv = oW / V;
    const int64_t plv = pl / V;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4* y4 = reinterpret_cast<uint4*>(y);
    for (int64_t owv = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         owv < oWv;
         owv += (int64_t)gridDim.x * blockDim.x) {
        const int64_t iwv = owv - plv;
        if (iwv >= 0 && iwv < Wv) {
            for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                y4[nc * oWv + owv] = x4[nc * Wv + iwv];
            }
        } else if constexpr (MODE == 0) {
            for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                y4[nc * oWv + owv] = fill_v;
            }
        } else {
            const int64_t ow0 = owv * V;
            int64_t iws[V];
            #pragma unroll
            for (int r = 0; r < V; ++r) {
                bool oob = false;
                iws[r] = jt_pad_map_idx<MODE>(ow0 + r, W, pl, oob);
            }
            for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                const T* xrow = x + nc * W;
                T tmp[V];
                #pragma unroll
                for (int r = 0; r < V; ++r) tmp[r] = xrow[iws[r]];
                uint4 packed;
                memcpy(&packed, tmp, 16);
                y4[nc * oWv + owv] = packed;
            }
        }
    }
}

template <typename T, typename AccT, int MODE>
__global__ static void jt_pad_3d_bwd_k(
        const T* __restrict__ dy, T* __restrict__ dx,
        int64_t NC, int64_t W, int64_t oW,
        int64_t pl, int64_t pr) {
    for (int64_t iw = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         iw < W;
         iw += (int64_t)gridDim.x * blockDim.x) {
        if constexpr (MODE == 0) {
            const int64_t ow = iw + pl;
            for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                dx[nc * W + iw] = dy[nc * oW + ow];
            }
        } else if constexpr (MODE == 1) {
            const int64_t w0 = (iw == 0) ? 0 : (iw + pl);
            const int64_t w1 = (iw == W - 1) ? (oW - 1) : (iw + pl);
            if (w0 == w1) {
                for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                    dx[nc * W + iw] = dy[nc * oW + w0];
                }
            } else {
                for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                    const T* row = dy + nc * oW;
                    AccT acc = static_cast<AccT>(0);
                    for (int64_t ow = w0; ow <= w1; ++ow) {
                        acc += static_cast<AccT>(row[ow]);
                    }
                    dx[nc * W + iw] = static_cast<T>(acc);
                }
            }
        } else {
            int64_t ows[3];
            const int nw = jt_pad_bwd_indices<MODE>(iw, W, pl, pr, ows);
            if (nw == 1) {
                const int64_t ow = ows[0];
                for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                    dx[nc * W + iw] = dy[nc * oW + ow];
                }
            } else {
                for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                    const T* row = dy + nc * oW;
                    AccT acc = static_cast<AccT>(0);
                    for (int a = 0; a < nw; ++a) {
                        acc += static_cast<AccT>(row[ows[a]]);
                    }
                    dx[nc * W + iw] = static_cast<T>(acc);
                }
            }
        }
    }
}

// 128-bit vectorized 3D backward for replicate/reflect/circular: interior
// chunks copy uint4 directly; only chunks touching boundary indices accumulate.
template <typename T, typename AccT, int MODE>
__global__ static void jt_pad_3d_bwd_u4_k(
        const T* __restrict__ dy, T* __restrict__ dx,
        int64_t NC, int64_t W, int64_t oW,
        int64_t pl, int64_t pr) {
    constexpr int V = 16 / (int)sizeof(T);
    const int64_t Wv = W / V;
    const int64_t oWv = oW / V;
    const int64_t plv = pl / V;
    const uint4* dy4 = reinterpret_cast<const uint4*>(dy);
    uint4* dx4 = reinterpret_cast<uint4*>(dx);
    for (int64_t iwv = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         iwv < Wv;
         iwv += (int64_t)gridDim.x * blockDim.x) {
        const int64_t iw0 = iwv * V;
        const int64_t iw1 = iw0 + V - 1;
        bool interior = false;
        if constexpr (MODE == 1) {
            interior = (iw0 > 0 && iw1 < W - 1);
        } else if constexpr (MODE == 2) {
            interior = (iw0 > pl && iw1 < W - 1 - pr);
        } else if constexpr (MODE == 3) {
            interior = (iw0 >= pr && iw1 < W - pl);
        }
        if (interior) {
            const int64_t owv = iwv + plv;
            for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                dx4[nc * Wv + iwv] = dy4[nc * oWv + owv];
            }
        } else {
            for (int64_t nc = blockIdx.y; nc < NC; nc += gridDim.y) {
                const T* row = dy + nc * oW;
                T tmp[V];
                #pragma unroll
                for (int r = 0; r < V; ++r) {
                    const int64_t iw = iw0 + r;
                    if constexpr (MODE == 1) {
                        const int64_t w0 = (iw == 0) ? 0 : (iw + pl);
                        const int64_t w1 = (iw == W - 1) ? (oW - 1) : (iw + pl);
                        AccT acc = static_cast<AccT>(0);
                        for (int64_t ow = w0; ow <= w1; ++ow) acc += static_cast<AccT>(row[ow]);
                        tmp[r] = static_cast<T>(acc);
                    } else {
                        int64_t ows[3];
                        const int nw = jt_pad_bwd_indices<MODE>(iw, W, pl, pr, ows);
                        AccT acc = static_cast<AccT>(0);
                        for (int a = 0; a < nw; ++a) acc += static_cast<AccT>(row[ows[a]]);
                        tmp[r] = static_cast<T>(acc);
                    }
                }
                uint4 packed;
                memcpy(&packed, tmp, 16);
                dx4[nc * Wv + iwv] = packed;
            }
        }
    }
}

struct JtFastDiv32 {
    uint32_t d;
    uint32_t m;
    uint32_t sh1;
    uint32_t sh2;
};

static inline JtFastDiv32 jt_make_fast_div32(uint32_t d) {
    JtFastDiv32 fd;
    fd.d = d;
    if (d <= 1u) {
        fd.m = 0u; fd.sh1 = 0u; fd.sh2 = 0u;
        return fd;
    }
    uint32_t l = 0u;
    uint32_t p = 1u;
    while (p < d) { p <<= 1; ++l; }
    uint64_t num = (1ULL << 32) * (uint64_t)(p - d);
    fd.m = (uint32_t)(num / d) + 1u;
    fd.sh1 = 1u;
    fd.sh2 = l - 1u;
    return fd;
}

__device__ __forceinline__ uint32_t jt_fast_divmod32(
        uint32_t n, const JtFastDiv32& fd, uint32_t& rem) {
    uint32_t t = __umulhi(n, fd.m);
    uint32_t q = (t + ((n - t) >> fd.sh1)) >> fd.sh2;
    rem = n - q * fd.d;
    return q;
}

template <typename T>
__device__ __forceinline__ void jt_store_pair(T* dst, uint32_t pair_idx, T v0, T v1) {
    if constexpr (sizeof(T) == 2) {
        uint16_t a, b;
        memcpy(&a, &v0, 2);
        memcpy(&b, &v1, 2);
        uint32_t packed = (uint32_t)a | ((uint32_t)b << 16);
        reinterpret_cast<uint32_t*>(dst)[pair_idx] = packed;
    } else if constexpr (sizeof(T) == 4) {
        uint32_t a, b;
        memcpy(&a, &v0, 4);
        memcpy(&b, &v1, 4);
        reinterpret_cast<uint2*>(dst)[pair_idx] = make_uint2(a, b);
    } else {
        dst[(int64_t)pair_idx * 2] = v0;
        dst[(int64_t)pair_idx * 2 + 1] = v1;
    }
}

// Flat 100%-active-lane 5D forward with Granlund-Montgomery FastDiv32 and
// coalesced 2-element stores (uint32_t for fp16/bf16, uint2 for fp32/int32).
template <typename T, int MODE>
__global__ static void jt_pad_5d_fwd_vec2_k(
        const T* __restrict__ x, T* __restrict__ y,
        uint32_t total2, int32_t D, int32_t H, int32_t W,
        JtFastDiv32 fd_oW2, JtFastDiv32 fd_oH, JtFastDiv32 fd_oD,
        int32_t pd0, int32_t pt, int32_t pl, T fill_val) {
    const uint32_t HW = (uint32_t)H * (uint32_t)W;
    const uint32_t DHW = (uint32_t)D * HW;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total2;
         idx += gridDim.x * blockDim.x) {
        uint32_t ow2, oh, od, nc;
        uint32_t t1 = jt_fast_divmod32(idx, fd_oW2, ow2);
        uint32_t t2 = jt_fast_divmod32(t1, fd_oH, oh);
        nc = jt_fast_divmod32(t2, fd_oD, od);
        bool oob_dh = false;
        const int64_t id = jt_pad_map_idx<MODE>((int64_t)od, D, pd0, oob_dh);
        const int64_t ih = jt_pad_map_idx<MODE>((int64_t)oh, H, pt, oob_dh);
        if (oob_dh) {
            jt_store_pair<T>(y, idx, fill_val, fill_val);
        } else {
            const T* x_row = x + (int64_t)nc * DHW + id * HW + ih * W;
            const int64_t ow0 = (int64_t)(ow2 << 1);
            if (ow0 >= pl && (ow0 + 1 - pl) < W) {
                const int64_t iw0 = ow0 - pl;
                jt_store_pair<T>(y, idx, x_row[iw0], x_row[iw0 + 1]);
            } else {
                bool oob0 = false, oob1 = false;
                const int64_t iw0 = jt_pad_map_idx<MODE>(ow0, W, pl, oob0);
                const int64_t iw1 = jt_pad_map_idx<MODE>(ow0 + 1, W, pl, oob1);
                jt_store_pair<T>(y, idx, oob0 ? fill_val : x_row[iw0], oob1 ? fill_val : x_row[iw1]);
            }
        }
    }
}

template <typename T, int MODE>
__global__ static void jt_pad_5d_fwd_flat_k(
        const T* __restrict__ x, T* __restrict__ y,
        uint32_t total, int32_t D, int32_t H, int32_t W,
        JtFastDiv32 fd_oW, JtFastDiv32 fd_oH, JtFastDiv32 fd_oD,
        int32_t pd0, int32_t pt, int32_t pl, T fill_val) {
    const uint32_t HW = (uint32_t)H * (uint32_t)W;
    const uint32_t DHW = (uint32_t)D * HW;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += gridDim.x * blockDim.x) {
        uint32_t ow, oh, od, nc;
        uint32_t t1 = jt_fast_divmod32(idx, fd_oW, ow);
        uint32_t t2 = jt_fast_divmod32(t1, fd_oH, oh);
        nc = jt_fast_divmod32(t2, fd_oD, od);
        bool oob = false;
        const int64_t id = jt_pad_map_idx<MODE>((int64_t)od, D, pd0, oob);
        const int64_t ih = jt_pad_map_idx<MODE>((int64_t)oh, H, pt, oob);
        const int64_t iw = jt_pad_map_idx<MODE>((int64_t)ow, W, pl, oob);
        y[idx] = oob ? fill_val : x[(int64_t)nc * DHW + id * HW + ih * W + iw];
    }
}

// Flat 100%-active-lane 5D backward (replicate/reflect/circular), lock-free.
template <typename T, typename AccT, int MODE>
__device__ __forceinline__ T jt_pad_5d_bwd_elem(
        const T* __restrict__ vol, int64_t oHW, int64_t oW,
        int64_t D, int64_t H, int64_t W, int64_t oD, int64_t oH,
        int64_t pd0, int64_t pd1, int64_t pt, int64_t pb, int64_t pl, int64_t pr,
        int64_t id, int64_t ih, int64_t iw) {
    if constexpr (MODE == 1) {
        const int64_t d0 = (id == 0) ? 0 : (id + pd0);
        const int64_t d1 = (id == D - 1) ? (oD - 1) : (id + pd0);
        const int64_t h0 = (ih == 0) ? 0 : (ih + pt);
        const int64_t h1 = (ih == H - 1) ? (oH - 1) : (ih + pt);
        const int64_t w0 = (iw == 0) ? 0 : (iw + pl);
        const int64_t w1 = (iw == W - 1) ? (oW - 1) : (iw + pl);
        if (d0 == d1 && h0 == h1 && w0 == w1) {
            return vol[d0 * oHW + h0 * oW + w0];
        }
        AccT acc = static_cast<AccT>(0);
        for (int64_t od = d0; od <= d1; ++od) {
            const T* sl = vol + od * oHW;
            for (int64_t oh = h0; oh <= h1; ++oh) {
                const T* row = sl + oh * oW;
                for (int64_t ow = w0; ow <= w1; ++ow) {
                    acc += static_cast<AccT>(row[ow]);
                }
            }
        }
        return static_cast<T>(acc);
    } else {
        int64_t ods[3], ohs[3], ows[3];
        const int nd = jt_pad_bwd_indices<MODE>(id, D, pd0, pd1, ods);
        const int nh = jt_pad_bwd_indices<MODE>(ih, H, pt, pb, ohs);
        const int nw = jt_pad_bwd_indices<MODE>(iw, W, pl, pr, ows);
        if (nd == 1 && nh == 1 && nw == 1) {
            return vol[ods[0] * oHW + ohs[0] * oW + ows[0]];
        }
        AccT acc = static_cast<AccT>(0);
        for (int a = 0; a < nd; ++a) {
            const T* sl = vol + ods[a] * oHW;
            for (int b = 0; b < nh; ++b) {
                const T* row = sl + ohs[b] * oW;
                for (int c = 0; c < nw; ++c) {
                    acc += static_cast<AccT>(row[ows[c]]);
                }
            }
        }
        return static_cast<T>(acc);
    }
}

template <typename T, typename AccT, int MODE>
__global__ static void jt_pad_5d_bwd_vec2_k(
        const T* __restrict__ dy, T* __restrict__ dx,
        uint32_t total2, int32_t D, int32_t H, int32_t W,
        int32_t oD, int32_t oH, int32_t oW,
        JtFastDiv32 fd_W2, JtFastDiv32 fd_H, JtFastDiv32 fd_D,
        int32_t pd0, int32_t pd1, int32_t pt, int32_t pb, int32_t pl, int32_t pr) {
    const int64_t oHW = (int64_t)oH * oW;
    const int64_t oDHW = (int64_t)oD * oHW;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total2;
         idx += gridDim.x * blockDim.x) {
        uint32_t iw2, ih, id, nc;
        uint32_t t1 = jt_fast_divmod32(idx, fd_W2, iw2);
        uint32_t t2 = jt_fast_divmod32(t1, fd_H, ih);
        nc = jt_fast_divmod32(t2, fd_D, id);
        const T* vol = dy + (int64_t)nc * oDHW;
        const int64_t iw0 = (int64_t)(iw2 << 1);
        T v0 = jt_pad_5d_bwd_elem<T, AccT, MODE>(vol, oHW, oW, D, H, W, oD, oH, pd0, pd1, pt, pb, pl, pr, id, ih, iw0);
        T v1 = jt_pad_5d_bwd_elem<T, AccT, MODE>(vol, oHW, oW, D, H, W, oD, oH, pd0, pd1, pt, pb, pl, pr, id, ih, iw0 + 1);
        jt_store_pair<T>(dx, idx, v0, v1);
    }
}

template <typename T, typename AccT, int MODE>
__global__ static void jt_pad_5d_bwd_flat_k(
        const T* __restrict__ dy, T* __restrict__ dx,
        uint32_t total, int32_t D, int32_t H, int32_t W,
        int32_t oD, int32_t oH, int32_t oW,
        JtFastDiv32 fd_W, JtFastDiv32 fd_H, JtFastDiv32 fd_D,
        int32_t pd0, int32_t pd1, int32_t pt, int32_t pb, int32_t pl, int32_t pr) {
    const int64_t oHW = (int64_t)oH * oW;
    const int64_t oDHW = (int64_t)oD * oHW;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += gridDim.x * blockDim.x) {
        uint32_t iw, ih, id, nc;
        uint32_t t1 = jt_fast_divmod32(idx, fd_W, iw);
        uint32_t t2 = jt_fast_divmod32(t1, fd_H, ih);
        nc = jt_fast_divmod32(t2, fd_D, id);
        const T* vol = dy + (int64_t)nc * oDHW;
        dx[idx] = jt_pad_5d_bwd_elem<T, AccT, MODE>(vol, oHW, oW, D, H, W, oD, oH, pd0, pd1, pt, pb, pl, pr, id, ih, iw);
    }
}

// Warp-per-row 5D forward: each warp decodes (nc, od, oh) -> (id, ih, oob_dh)
// ONCE per row, then streams coalesced W elements with zero divisions in the
// inner loop. For constant-pad OOB (d, h) rows, fills without reading x.
template <typename T, int MODE>
__global__ static void jt_pad_5d_fwd_k(
        const T* __restrict__ x, T* __restrict__ y,
        int64_t NC, int64_t D, int64_t H, int64_t W,
        int64_t oD, int64_t oH, int64_t oW,
        int64_t pd0, int64_t pt, int64_t pl, T fill_val) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t warps_per_block = blockDim.x >> 5;
    const int64_t oDH = oD * oH;
    const int64_t total_rows = NC * oDH;
    const int64_t DHW = D * H * W;
    const int64_t HW = H * W;
    for (int64_t row = (int64_t)blockIdx.x * warps_per_block + warp_in_block;
         row < total_rows;
         row += (int64_t)gridDim.x * warps_per_block) {
        int64_t nc, od, oh;
        if (total_rows < 2147483647LL) {
            const int r32 = (int)row, oDH32 = (int)oDH, oH32 = (int)oH;
            const int nc32 = r32 / oDH32;
            const int dh32 = r32 - nc32 * oDH32;
            const int od32 = dh32 / oH32;
            nc = nc32; od = od32; oh = dh32 - od32 * oH32;
        } else {
            nc = row / oDH;
            const int64_t dh = row - nc * oDH;
            od = dh / oH;
            oh = dh - od * oH;
        }
        T* y_row = y + row * oW;
        bool oob_dh = false;
        const int64_t id = jt_pad_map_idx<MODE>(od, D, pd0, oob_dh);
        const int64_t ih = jt_pad_map_idx<MODE>(oh, H, pt, oob_dh);
        if (oob_dh) {
            for (int64_t ow = lane; ow < oW; ow += 32) {
                y_row[ow] = fill_val;
            }
        } else {
            const T* x_row = x + nc * DHW + id * HW + ih * W;
            for (int64_t ow = lane; ow < oW; ow += 32) {
                bool oob_w = false;
                const int64_t iw = jt_pad_map_idx<MODE>(ow, W, pl, oob_w);
                y_row[ow] = oob_w ? fill_val : x_row[iw];
            }
        }
    }
}

// Warp-per-row 5D backward (replicate/reflect/circular): zero atomics, zero
// memset, decodes (nc, id, ih) once per row, interior rows stream 1D gather.
template <typename T, typename AccT, int MODE>
__global__ static void jt_pad_5d_bwd_k(
        const T* __restrict__ dy, T* __restrict__ dx,
        int64_t NC, int64_t D, int64_t H, int64_t W,
        int64_t oD, int64_t oH, int64_t oW,
        int64_t pd0, int64_t pd1, int64_t pt, int64_t pb, int64_t pl, int64_t pr) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t warps_per_block = blockDim.x >> 5;
    const int64_t DH = D * H;
    const int64_t total_rows = NC * DH;
    const int64_t oHW = oH * oW;
    const int64_t oDHW = oD * oHW;
    for (int64_t row = (int64_t)blockIdx.x * warps_per_block + warp_in_block;
         row < total_rows;
         row += (int64_t)gridDim.x * warps_per_block) {
        int64_t nc, id, ih;
        if (total_rows < 2147483647LL) {
            const int r32 = (int)row, DH32 = (int)DH, H32 = (int)H;
            const int nc32 = r32 / DH32;
            const int dh32 = r32 - nc32 * DH32;
            const int id32 = dh32 / H32;
            nc = nc32; id = id32; ih = dh32 - id32 * H32;
        } else {
            nc = row / DH;
            const int64_t dh = row - nc * DH;
            id = dh / H;
            ih = dh - id * H;
        }
        T* dx_row = dx + row * W;
        const T* vol = dy + nc * oDHW;
        if constexpr (MODE == 1) {
            const int64_t d0 = (id == 0) ? 0 : (id + pd0);
            const int64_t d1 = (id == D - 1) ? (oD - 1) : (id + pd0);
            const int64_t h0 = (ih == 0) ? 0 : (ih + pt);
            const int64_t h1 = (ih == H - 1) ? (oH - 1) : (ih + pt);
            if (d0 == d1 && h0 == h1) {
                const T* dy_row = vol + d0 * oHW + h0 * oW;
                for (int64_t iw = lane; iw < W; iw += 32) {
                    const int64_t w0 = (iw == 0) ? 0 : (iw + pl);
                    const int64_t w1 = (iw == W - 1) ? (oW - 1) : (iw + pl);
                    if (w0 == w1) {
                        dx_row[iw] = dy_row[w0];
                    } else {
                        AccT acc = static_cast<AccT>(0);
                        for (int64_t ow = w0; ow <= w1; ++ow) acc += static_cast<AccT>(dy_row[ow]);
                        dx_row[iw] = static_cast<T>(acc);
                    }
                }
            } else {
                for (int64_t iw = lane; iw < W; iw += 32) {
                    const int64_t w0 = (iw == 0) ? 0 : (iw + pl);
                    const int64_t w1 = (iw == W - 1) ? (oW - 1) : (iw + pl);
                    AccT acc = static_cast<AccT>(0);
                    for (int64_t od = d0; od <= d1; ++od) {
                        const T* plane = vol + od * oHW;
                        for (int64_t oh = h0; oh <= h1; ++oh) {
                            const T* dy_row = plane + oh * oW;
                            for (int64_t ow = w0; ow <= w1; ++ow) {
                                acc += static_cast<AccT>(dy_row[ow]);
                            }
                        }
                    }
                    dx_row[iw] = static_cast<T>(acc);
                }
            }
        } else {
            int64_t ods[3], ohs[3];
            const int nd = jt_pad_bwd_indices<MODE>(id, D, pd0, pd1, ods);
            const int nh = jt_pad_bwd_indices<MODE>(ih, H, pt, pb, ohs);
            if (nd == 1 && nh == 1) {
                const T* dy_row = vol + ods[0] * oHW + ohs[0] * oW;
                for (int64_t iw = lane; iw < W; iw += 32) {
                    int64_t ows[3];
                    const int nw = jt_pad_bwd_indices<MODE>(iw, W, pl, pr, ows);
                    if (nw == 1) {
                        dx_row[iw] = dy_row[ows[0]];
                    } else {
                        AccT acc = static_cast<AccT>(0);
                        for (int a = 0; a < nw; ++a) acc += static_cast<AccT>(dy_row[ows[a]]);
                        dx_row[iw] = static_cast<T>(acc);
                    }
                }
            } else {
                for (int64_t iw = lane; iw < W; iw += 32) {
                    int64_t ows[3];
                    const int nw = jt_pad_bwd_indices<MODE>(iw, W, pl, pr, ows);
                    AccT acc = static_cast<AccT>(0);
                    for (int ad = 0; ad < nd; ++ad) {
                        const T* plane = vol + ods[ad] * oHW;
                        for (int ah = 0; ah < nh; ++ah) {
                            const T* dy_row = plane + ohs[ah] * oW;
                            for (int aw = 0; aw < nw; ++aw) {
                                acc += static_cast<AccT>(dy_row[ows[aw]]);
                            }
                        }
                    }
                    dx_row[iw] = static_cast<T>(acc);
                }
            }
        }
    }
}

template <typename T>
__host__ static inline uint4 jt_pad_splat_u4(T v) {
    uint4 out;
    unsigned char buf[16];
    constexpr size_t es = sizeof(T);
    for (size_t i = 0; i < 16; i += es) {
        memcpy(buf + i, &v, es);
    }
    memcpy(&out, buf, 16);
    return out;
}
"""

_PAD_3D_FWD_SRC = r"""
    int64_t NC = in0_shape0 * in0_shape1;
    int64_t W = in0_shape2;
    int64_t oW = out0_shape2;
    int64_t pl = (int64_t)data["pl"];
    int mode = (int)data["mode"];
    out0_type fill_val = static_cast<out0_type>(data["fill_val"]);
    if (NC <= 0 || oW <= 0) return;
    unsigned gy = (unsigned)(NC > 65535 ? 65535 : NC);
    constexpr int64_t es = (int64_t)sizeof(out0_type);
    if (16 % es == 0) {
        int64_t V = 16 / es;
        if ((W % V == 0) && (oW % V == 0) && (pl % V == 0)
                && ((((size_t)in0_p | (size_t)out0_p) & 15) == 0)) {
            int64_t oWv = oW / V;
            unsigned gx = (unsigned)((oWv + 255) / 256);
            if (gx > 65535u) gx = 65535u;
            uint4 fv = jt_pad_splat_u4<out0_type>(fill_val);
            if (mode == 0)      jt_pad_3d_fwd_u4_k<out0_type, 0><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, fill_val, fv);
            else if (mode == 1) jt_pad_3d_fwd_u4_k<out0_type, 1><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, fill_val, fv);
            else if (mode == 2) jt_pad_3d_fwd_u4_k<out0_type, 2><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, fill_val, fv);
            else                jt_pad_3d_fwd_u4_k<out0_type, 3><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, fill_val, fv);
            CHECK(0 == cudaGetLastError());
            return;
        }
    }
    unsigned gx = (unsigned)((oW + 255) / 256);
    if (gx > 65535u) gx = 65535u;
    if (mode == 0)      jt_pad_3d_fwd_k<out0_type, 0><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, fill_val);
    else if (mode == 1) jt_pad_3d_fwd_k<out0_type, 1><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, fill_val);
    else if (mode == 2) jt_pad_3d_fwd_k<out0_type, 2><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, fill_val);
    else                jt_pad_3d_fwd_k<out0_type, 3><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, fill_val);
    CHECK(0 == cudaGetLastError());
"""


def _pad_3d_bwd_src(acc_t):
    return f"""
    int64_t NC = out0_shape0 * out0_shape1;
    int64_t W = out0_shape2;
    int64_t oW = in0_shape2;
    int64_t pl = (int64_t)data["pl"];
    int64_t pr = (int64_t)data["pr"];
    int mode = (int)data["mode"];
    if (NC <= 0 || W <= 0) return;
    unsigned gy = (unsigned)(NC > 65535 ? 65535 : NC);
    constexpr int64_t es = (int64_t)sizeof(out0_type);
    if (mode > 0 && (16 % es == 0)) {{
        int64_t V = 16 / es;
        if ((W % V == 0) && (oW % V == 0) && (pl % V == 0)
                && ((((size_t)in0_p | (size_t)out0_p) & 15) == 0)) {{
            int64_t Wv = W / V;
            unsigned gx = (unsigned)((Wv + 255) / 256);
            if (gx > 65535u) gx = 65535u;
            if (mode == 1)      jt_pad_3d_bwd_u4_k<out0_type, {acc_t}, 1><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, pr);
            else if (mode == 2) jt_pad_3d_bwd_u4_k<out0_type, {acc_t}, 2><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, pr);
            else                jt_pad_3d_bwd_u4_k<out0_type, {acc_t}, 3><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, pr);
            CHECK(0 == cudaGetLastError());
            return;
        }}
    }}
    unsigned gx = (unsigned)((W + 255) / 256);
    if (gx > 65535u) gx = 65535u;
    if (mode == 0)      jt_pad_3d_bwd_k<out0_type, {acc_t}, 0><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, pr);
    else if (mode == 1) jt_pad_3d_bwd_k<out0_type, {acc_t}, 1><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, pr);
    else if (mode == 2) jt_pad_3d_bwd_k<out0_type, {acc_t}, 2><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, pr);
    else                jt_pad_3d_bwd_k<out0_type, {acc_t}, 3><<<dim3(gx, gy), 256>>>(in0_p, out0_p, NC, W, oW, pl, pr);
    CHECK(0 == cudaGetLastError());
"""


_PAD_5D_FWD_SRC = r"""
    int64_t NC = in0_shape0 * in0_shape1;
    int64_t D = in0_shape2, H = in0_shape3, W = in0_shape4;
    int64_t oD = out0_shape2, oH = out0_shape3, oW = out0_shape4;
    int64_t pd0 = (int64_t)data["pd0"];
    int64_t pt = (int64_t)data["pt"];
    int64_t pl = (int64_t)data["pl"];
    int mode = (int)data["mode"];
    out0_type fill_val = static_cast<out0_type>(data["fill_val"]);
    int64_t total_rows = NC * oD * oH;
    if (total_rows <= 0 || oW <= 0) return;
    int64_t total = total_rows * oW;
    if (total < 2147483647LL && (NC * D * H * W) < 2147483647LL) {
        JtFastDiv32 fd_oH = jt_make_fast_div32((uint32_t)oH);
        JtFastDiv32 fd_oD = jt_make_fast_div32((uint32_t)oD);
        constexpr size_t es = sizeof(out0_type);
        bool can_vec2 = (es == 2 || es == 4) && ((oW & 1) == 0) && (((size_t)out0_p & (2 * es - 1)) == 0);
        if (can_vec2) {
            uint32_t total2 = (uint32_t)(total >> 1);
            JtFastDiv32 fd_oW2 = jt_make_fast_div32((uint32_t)(oW >> 1));
            unsigned gx = (unsigned)((total2 + 255u) / 256u);
            if (gx > 65535u) gx = 65535u;
            if (mode == 0)      jt_pad_5d_fwd_vec2_k<out0_type, 0><<<gx, 256>>>(in0_p, out0_p, total2, (int32_t)D, (int32_t)H, (int32_t)W, fd_oW2, fd_oH, fd_oD, (int32_t)pd0, (int32_t)pt, (int32_t)pl, fill_val);
            else if (mode == 1) jt_pad_5d_fwd_vec2_k<out0_type, 1><<<gx, 256>>>(in0_p, out0_p, total2, (int32_t)D, (int32_t)H, (int32_t)W, fd_oW2, fd_oH, fd_oD, (int32_t)pd0, (int32_t)pt, (int32_t)pl, fill_val);
            else if (mode == 2) jt_pad_5d_fwd_vec2_k<out0_type, 2><<<gx, 256>>>(in0_p, out0_p, total2, (int32_t)D, (int32_t)H, (int32_t)W, fd_oW2, fd_oH, fd_oD, (int32_t)pd0, (int32_t)pt, (int32_t)pl, fill_val);
            else                jt_pad_5d_fwd_vec2_k<out0_type, 3><<<gx, 256>>>(in0_p, out0_p, total2, (int32_t)D, (int32_t)H, (int32_t)W, fd_oW2, fd_oH, fd_oD, (int32_t)pd0, (int32_t)pt, (int32_t)pl, fill_val);
        } else {
            uint32_t tot32 = (uint32_t)total;
            JtFastDiv32 fd_oW = jt_make_fast_div32((uint32_t)oW);
            unsigned gx = (unsigned)((tot32 + 255u) / 256u);
            if (gx > 65535u) gx = 65535u;
            if (mode == 0)      jt_pad_5d_fwd_flat_k<out0_type, 0><<<gx, 256>>>(in0_p, out0_p, tot32, (int32_t)D, (int32_t)H, (int32_t)W, fd_oW, fd_oH, fd_oD, (int32_t)pd0, (int32_t)pt, (int32_t)pl, fill_val);
            else if (mode == 1) jt_pad_5d_fwd_flat_k<out0_type, 1><<<gx, 256>>>(in0_p, out0_p, tot32, (int32_t)D, (int32_t)H, (int32_t)W, fd_oW, fd_oH, fd_oD, (int32_t)pd0, (int32_t)pt, (int32_t)pl, fill_val);
            else if (mode == 2) jt_pad_5d_fwd_flat_k<out0_type, 2><<<gx, 256>>>(in0_p, out0_p, tot32, (int32_t)D, (int32_t)H, (int32_t)W, fd_oW, fd_oH, fd_oD, (int32_t)pd0, (int32_t)pt, (int32_t)pl, fill_val);
            else                jt_pad_5d_fwd_flat_k<out0_type, 3><<<gx, 256>>>(in0_p, out0_p, tot32, (int32_t)D, (int32_t)H, (int32_t)W, fd_oW, fd_oH, fd_oD, (int32_t)pd0, (int32_t)pt, (int32_t)pl, fill_val);
        }
        CHECK(0 == cudaGetLastError());
        return;
    }
    int64_t nblocks = (total_rows + 7) / 8;
    unsigned gx = (unsigned)(nblocks > 65535 ? 65535 : nblocks);
    if (mode == 0)      jt_pad_5d_fwd_k<out0_type, 0><<<gx, 256>>>(in0_p, out0_p, NC, D, H, W, oD, oH, oW, pd0, pt, pl, fill_val);
    else if (mode == 1) jt_pad_5d_fwd_k<out0_type, 1><<<gx, 256>>>(in0_p, out0_p, NC, D, H, W, oD, oH, oW, pd0, pt, pl, fill_val);
    else if (mode == 2) jt_pad_5d_fwd_k<out0_type, 2><<<gx, 256>>>(in0_p, out0_p, NC, D, H, W, oD, oH, oW, pd0, pt, pl, fill_val);
    else                jt_pad_5d_fwd_k<out0_type, 3><<<gx, 256>>>(in0_p, out0_p, NC, D, H, W, oD, oH, oW, pd0, pt, pl, fill_val);
    CHECK(0 == cudaGetLastError());
"""


def _pad_5d_bwd_src(acc_t):
    return f"""
    int64_t NC = out0_shape0 * out0_shape1;
    int64_t D = out0_shape2, H = out0_shape3, W = out0_shape4;
    int64_t oD = in0_shape2, oH = in0_shape3, oW = in0_shape4;
    int64_t pd0 = (int64_t)data["pd0"], pd1 = (int64_t)data["pd1"];
    int64_t pt = (int64_t)data["pt"], pb = (int64_t)data["pb"];
    int64_t pl = (int64_t)data["pl"], pr = (int64_t)data["pr"];
    int mode = (int)data["mode"];
    int64_t total_rows = NC * D * H;
    if (total_rows <= 0 || W <= 0) return;
    int64_t total = total_rows * W;
    if (total < 2147483647LL && (NC * oD * oH * oW) < 2147483647LL) {{
        JtFastDiv32 fd_H = jt_make_fast_div32((uint32_t)H);
        JtFastDiv32 fd_D = jt_make_fast_div32((uint32_t)D);
        constexpr size_t es = sizeof(out0_type);
        bool can_vec2 = (es == 2 || es == 4) && ((W & 1) == 0) && (((size_t)out0_p & (2 * es - 1)) == 0);
        if (can_vec2) {{
            uint32_t total2 = (uint32_t)(total >> 1);
            JtFastDiv32 fd_W2 = jt_make_fast_div32((uint32_t)(W >> 1));
            unsigned gx = (unsigned)((total2 + 255u) / 256u);
            if (gx > 65535u) gx = 65535u;
            if (mode == 1)      jt_pad_5d_bwd_vec2_k<out0_type, {acc_t}, 1><<<gx, 256>>>(in0_p, out0_p, total2, (int32_t)D, (int32_t)H, (int32_t)W, (int32_t)oD, (int32_t)oH, (int32_t)oW, fd_W2, fd_H, fd_D, (int32_t)pd0, (int32_t)pd1, (int32_t)pt, (int32_t)pb, (int32_t)pl, (int32_t)pr);
            else if (mode == 2) jt_pad_5d_bwd_vec2_k<out0_type, {acc_t}, 2><<<gx, 256>>>(in0_p, out0_p, total2, (int32_t)D, (int32_t)H, (int32_t)W, (int32_t)oD, (int32_t)oH, (int32_t)oW, fd_W2, fd_H, fd_D, (int32_t)pd0, (int32_t)pd1, (int32_t)pt, (int32_t)pb, (int32_t)pl, (int32_t)pr);
            else                jt_pad_5d_bwd_vec2_k<out0_type, {acc_t}, 3><<<gx, 256>>>(in0_p, out0_p, total2, (int32_t)D, (int32_t)H, (int32_t)W, (int32_t)oD, (int32_t)oH, (int32_t)oW, fd_W2, fd_H, fd_D, (int32_t)pd0, (int32_t)pd1, (int32_t)pt, (int32_t)pb, (int32_t)pl, (int32_t)pr);
        }} else {{
            uint32_t tot32 = (uint32_t)total;
            JtFastDiv32 fd_W = jt_make_fast_div32((uint32_t)W);
            unsigned gx = (unsigned)((tot32 + 255u) / 256u);
            if (gx > 65535u) gx = 65535u;
            if (mode == 1)      jt_pad_5d_bwd_flat_k<out0_type, {acc_t}, 1><<<gx, 256>>>(in0_p, out0_p, tot32, (int32_t)D, (int32_t)H, (int32_t)W, (int32_t)oD, (int32_t)oH, (int32_t)oW, fd_W, fd_H, fd_D, (int32_t)pd0, (int32_t)pd1, (int32_t)pt, (int32_t)pb, (int32_t)pl, (int32_t)pr);
            else if (mode == 2) jt_pad_5d_bwd_flat_k<out0_type, {acc_t}, 2><<<gx, 256>>>(in0_p, out0_p, tot32, (int32_t)D, (int32_t)H, (int32_t)W, (int32_t)oD, (int32_t)oH, (int32_t)oW, fd_W, fd_H, fd_D, (int32_t)pd0, (int32_t)pd1, (int32_t)pt, (int32_t)pb, (int32_t)pl, (int32_t)pr);
            else                jt_pad_5d_bwd_flat_k<out0_type, {acc_t}, 3><<<gx, 256>>>(in0_p, out0_p, tot32, (int32_t)D, (int32_t)H, (int32_t)W, (int32_t)oD, (int32_t)oH, (int32_t)oW, fd_W, fd_H, fd_D, (int32_t)pd0, (int32_t)pd1, (int32_t)pt, (int32_t)pb, (int32_t)pl, (int32_t)pr);
        }}
        CHECK(0 == cudaGetLastError());
        return;
    }}
    int64_t nblocks = (total_rows + 7) / 8;
    unsigned gx = (unsigned)(nblocks > 65535 ? 65535 : nblocks);
    if (mode == 1)      jt_pad_5d_bwd_k<out0_type, {acc_t}, 1><<<gx, 256>>>(in0_p, out0_p, NC, D, H, W, oD, oH, oW, pd0, pd1, pt, pb, pl, pr);
    else if (mode == 2) jt_pad_5d_bwd_k<out0_type, {acc_t}, 2><<<gx, 256>>>(in0_p, out0_p, NC, D, H, W, oD, oH, oW, pd0, pd1, pt, pb, pl, pr);
    else                jt_pad_5d_bwd_k<out0_type, {acc_t}, 3><<<gx, 256>>>(in0_p, out0_p, NC, D, H, W, oD, oH, oW, pd0, pd1, pt, pb, pl, pr);
    CHECK(0 == cudaGetLastError());
"""


_PAD_3D_BWD_F32 = _pad_3d_bwd_src("float")
_PAD_3D_BWD_F64 = _pad_3d_bwd_src("double")
_PAD_5D_BWD_F32 = _pad_5d_bwd_src("float")
_PAD_5D_BWD_F64 = _pad_5d_bwd_src("double")


class _Pad3dCudaBwd(jt.Function):
    def execute(self, dy, in_shape, pl, pr, mode):
        dt = _dtype_name(dy.dtype)
        bwd_src = _PAD_3D_BWD_F64 if dt == "float64" else _PAD_3D_BWD_F32
        dx = jt.code(
            in_shape,
            dy.dtype,
            [dy],
            cuda_header=_HEADER,
            cuda_src=bwd_src,
            data={"pl": int(pl), "pr": int(pr), "mode": int(mode)},
        )
        self.saved = (int(pl), int(pr), int(mode))
        return dx

    def grad(self, ddx):
        pl, pr, mode = self.saved
        return _Pad3dCuda.apply(ddx, pl, pr, mode, 0.0), None, None, None, None


class _Pad3dCuda(jt.Function):
    def execute(self, x, pl, pr, mode, fill_val):
        n, c, w = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        out_shape = (n, c, w + int(pl) + int(pr))
        out = jt.code(
            out_shape,
            x.dtype,
            [x],
            cuda_header=_HEADER,
            cuda_src=_PAD_3D_FWD_SRC,
            data={"pl": int(pl), "mode": int(mode), "fill_val": float(fill_val)},
        )
        self.saved = ((n, c, w), _dtype_name(x.dtype), int(pl), int(pr), int(mode))
        return out

    def grad(self, dy):
        in_shape, x_dt, pl, pr, mode = self.saved
        if _dtype_name(dy.dtype) != x_dt:
            dy = dy.cast(x_dt)
        if mode == 0:
            return dy[:, :, pl:pl + in_shape[2]], None, None, None, None
        return _Pad3dCudaBwd.apply(dy, in_shape, pl, pr, mode), None, None, None, None


class _Pad5dCudaBwd(jt.Function):
    def execute(self, dy, in_shape, pl, pr, pt, pb, pd0, pd1, mode):
        dt = _dtype_name(dy.dtype)
        bwd_src = _PAD_5D_BWD_F64 if dt == "float64" else _PAD_5D_BWD_F32
        dx = jt.code(
            in_shape,
            dy.dtype,
            [dy],
            cuda_header=_HEADER,
            cuda_src=bwd_src,
            data={
                "pl": int(pl), "pr": int(pr),
                "pt": int(pt), "pb": int(pb),
                "pd0": int(pd0), "pd1": int(pd1),
                "mode": int(mode),
            },
        )
        self.saved = (int(pl), int(pr), int(pt), int(pb), int(pd0), int(pd1), int(mode))
        return dx

    def grad(self, ddx):
        pl, pr, pt, pb, pd0, pd1, mode = self.saved
        return _Pad5dCuda.apply(ddx, pl, pr, pt, pb, pd0, pd1, mode, 0.0), None, None, None, None, None, None, None, None


class _Pad5dCuda(jt.Function):
    def execute(self, x, pl, pr, pt, pb, pd0, pd1, mode, fill_val):
        n, c, d, h, w = (int(s) for s in x.shape)
        out_shape = (n, c, d + int(pd0) + int(pd1), h + int(pt) + int(pb), w + int(pl) + int(pr))
        out = jt.code(
            out_shape,
            x.dtype,
            [x],
            cuda_header=_HEADER,
            cuda_src=_PAD_5D_FWD_SRC,
            data={
                "pd0": int(pd0), "pt": int(pt), "pl": int(pl),
                "mode": int(mode), "fill_val": float(fill_val),
            },
        )
        self.saved = ((n, c, d, h, w), _dtype_name(x.dtype), int(pl), int(pr), int(pt), int(pb), int(pd0), int(pd1), int(mode))
        return out

    def grad(self, dy):
        in_shape, x_dt, pl, pr, pt, pb, pd0, pd1, mode = self.saved
        if _dtype_name(dy.dtype) != x_dt:
            dy = dy.cast(x_dt)
        if mode == 0:
            _, _, d, h, w = in_shape
            return dy[:, :, pd0:pd0 + d, pt:pt + h, pl:pl + w], None, None, None, None, None, None, None, None
        return _Pad5dCudaBwd.apply(dy, in_shape, pl, pr, pt, pb, pd0, pd1, mode), None, None, None, None, None, None, None, None


def _supports_pad_nd(x, padding, mode, value):
    if not isinstance(x, jt.Var):
        return False
    if x.ndim not in (3, 5):
        return False
    if mode not in _PAD_MODES:
        return False
    if any(int(w) < 0 for w in padding):
        return False
    if x.ndim == 3:
        if len(padding) != 2:
            return False
        pl, pr = int(padding[0]), int(padding[1])
        in_w = int(x.shape[2])
        if mode == "constant":
            return True
        if mode == "replicate":
            return in_w > 0
        if mode == "reflect":
            return pl < in_w and pr < in_w
        return in_w > 0 and pl <= in_w and pr <= in_w
    if len(padding) not in (2, 4, 6):
        return False
    pl, pr = int(padding[0]), int(padding[1])
    pt = int(padding[2]) if len(padding) >= 4 else 0
    pb = int(padding[3]) if len(padding) >= 4 else 0
    pd0 = int(padding[4]) if len(padding) == 6 else 0
    pd1 = int(padding[5]) if len(padding) == 6 else 0
    in_d, in_h, in_w = int(x.shape[2]), int(x.shape[3]), int(x.shape[4])
    if mode == "constant":
        return True
    if mode == "replicate":
        return in_d > 0 and in_h > 0 and in_w > 0
    if mode == "reflect":
        return (pl < in_w and pr < in_w and pt < in_h and pb < in_h
                and pd0 < in_d and pd1 < in_d)
    return (in_d > 0 and in_h > 0 and in_w > 0
            and pl <= in_w and pr <= in_w and pt <= in_h and pb <= in_h
            and pd0 <= in_d and pd1 <= in_d)


@optional_kernel(
    "nn.pad_nd",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=("float32", "float16", "bfloat16", "float64", "int32", "int64"),
    supports=_supports_pad_nd,
)
def _pad_nd_cuda(x, padding, mode, value):
    pm = _PAD_MODES[mode]
    fill = 0.0 if value is None else float(value)
    if x.ndim == 3:
        return _Pad3dCuda.apply(x, int(padding[0]), int(padding[1]), pm, fill)
    pl, pr = int(padding[0]), int(padding[1])
    pt = int(padding[2]) if len(padding) >= 4 else 0
    pb = int(padding[3]) if len(padding) >= 4 else 0
    pd0 = int(padding[4]) if len(padding) == 6 else 0
    pd1 = int(padding[5]) if len(padding) == 6 else 0
    return _Pad5dCuda.apply(x, pl, pr, pt, pb, pd0, pd1, pm, fill)


__all__ = ["_pad_nd_cuda"]
