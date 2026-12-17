"""Read-only BF16 CUDA projections for one to eight input rows.

One warp owns eight output columns. It streams weights in tensor-core
fragment order, restoring the original BF16 bits before each MMA. A group of
eight rows with any unencodable value reads the original matrix instead.
GEMV may select an explicit reduction order. Other shapes use cuBLAS.
"""
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime import step_capture

from .direct_linear import project


# A tile is 8 x 128 BF16 values. Each lane owns 32 values. In the wide
# representation, the magnitude has constant bits 14:12 == 011 (exponents
# 96..127). Store the other 12 bits in three uint4 loads per lane and keep
# all signs in a fourth, single-word plane. Narrow tiles with exponents
# 108..123 fit both the biased magnitude and sign in 12 bits. Skip reading
# the sign plane for these. Bit 31 of each group header selects raw weights.
# The other 31 bits select wide tiles. Longer reductions always use wide.
_PACK = r"""
__global__ static void pack_projection(const unsigned* w, unsigned* p, int n, int k) {
    const int g = blockIdx.x, lane = threadIdx.x;
    unsigned flags = 0;
    for (int z = 0; z < k/128; ++z) {
        unsigned a[16], signs = 0;
        bool wide = false, raw = false;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            unsigned v = w[(g*8 + lane/4)*(k/2) + z*64 + i*4 + (lane&3)];
            raw |= (v & 0x70007000u) != 0x30003000u;
            // If the low half underflows, its high bit alone forces 'wide'.
            wide |= (((v & 0x7fff7fffu) - 0x36003600u) & 0xf800f800u) != 0;
            signs |= (v & 0x80008000u) >> i;
            a[i] = v;
        }
        wide = __any_sync(0xffffffffu, wide) || k > 31*128;
        if (__any_sync(0xffffffffu, raw)) flags |= 0x80000000u;
        if (wide && k <= 31*128) flags |= 1u << z;
        unsigned* tile = p + (g*(k/128) + z)*416;
        tile[384 + lane] = signs;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            unsigned v = a[i];
            a[i] = wide ? (v & 0x0fff0fffu)
                        : ((v & 0x7fff7fffu) - 0x36003600u) | ((v & 0x80008000u) >> 4);
        }
        // Distribute the last four pairs among the unused high nibbles.
        #pragma unroll
        for (int i = 0; i < 12; ++i)
            a[i] |= (a[12+i%4] << (12-(i/4)*4)) & 0xf000f000u;
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            reinterpret_cast<uint4*>(tile)[32*i + lane] =
                make_uint4(a[4*i], a[4*i+1], a[4*i+2], a[4*i+3]);
    }
    if (!lane) p[(n/8)*(k/128)*416 + g] = flags;
}
pack_projection<<<in0_shape0/8, 32>>>((const unsigned*)in0_p, (unsigned*)out0_p,
                                      in0_shape0, in0_shape1);
CHECK(cudaGetLastError() == cudaSuccess);
"""

_PROJECT = r"""
__global__ static void project_bf16(const unsigned* __restrict__ x,
                                    const unsigned* __restrict__ w,
                                    const unsigned* __restrict__ p,
                                    unsigned* __restrict__ y,
                                    int n, int k, int batch) {
    const int lane = threadIdx.x, g = blockIdx.x, row = lane/4;
    const unsigned* in = x + (row < batch ? row : 0)*(k/2) + (lane&3);
    const unsigned flags = p[(n/8)*(k/128)*416 + g];
    #if VECTOR_LANES
    // Four physical lanes share an output. Each owns two adjacent
    // products out of every eight, with one FP32 sum per logical lane.
    constexpr int C = VECTOR_LANES / 4;
    float sums[C] = {};
    #else
    float lo = 0.f, hi = 0.f;
    #endif
    #pragma unroll UNROLL_FACTOR
    for (int z = 0; z < k/128; ++z) {
        unsigned a[16];
        if (flags & 0x80000000u) {
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                a[i] = __ldg(w + (g*8 + lane/4)*(k/2) + z*64 + i*4 + (lane&3));
        } else {
            const unsigned* tile = p + (g*(k/128) + z)*416;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                uint4 b = __ldcs(reinterpret_cast<const uint4*>(tile) + 32*i + lane);
                a[4*i] = b.x; a[4*i+1] = b.y; a[4*i+2] = b.z; a[4*i+3] = b.w;
            }
            const bool wide = LONG_REDUCTION || ((flags >> (z&31)) & 1u);
            unsigned signs = wide ? __ldcs(tile+384+lane) : 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                a[12+i] = ((a[i]&0xf000f000u) >> 12) | ((a[i+4]&0xf000f000u) >> 8)
                        | ((a[i+8]&0xf000f000u) >> 4);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                unsigned v = a[i];
                a[i] = wide ? ((v & 0x0fff0fffu) | 0x30003000u | ((signs << i) & 0x80008000u))
                            : (((v & 0x07ff07ffu) + 0x36003600u) | ((v << 4) & 0x80008000u));
            }
        }
        #if VECTOR_LANES
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            unsigned xv = __ldg(in + z*64 + 4*i);
            float x0 = __uint_as_float(xv << 16), x1 = __uint_as_float(xv & 0xffff0000u);
            float w0 = __uint_as_float(a[i] << 16), w1 = __uint_as_float(a[i] & 0xffff0000u);
            sums[(2*i)%C] = __fmaf_rn(x0, w0, sums[(2*i)%C]);
            sums[(2*i+1)%C] = __fmaf_rn(x1, w1, sums[(2*i+1)%C]);
        }
        #else
        // Accumulate in increasing K order. The bottom eight rows of A
        // are zero. Do not split the reduction across independent warps.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned x0 = __ldg(in + z*64 + 8*i);
            unsigned x1 = __ldg(in + z*64 + 8*i + 4);
            float pad0 = 0.f, pad1 = 0.f;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%6,%5,%6}, {%7,%8}, {%0,%1,%2,%3};"
                         : "+f"(lo), "+f"(hi), "+f"(pad0), "+f"(pad1)
                         : "r"(x0), "r"(x1), "r"(0u), "r"(a[2*i]), "r"(a[2*i+1]));
        }
        #endif
    }
    #if VECTOR_LANES
    // Halve the logical stride at every level. Strides >= 8 are local.
    // Strides 4 and 2 exchange pairs within each group of four lanes.
    #pragma unroll
    for (int dist = C/2; dist > 1; dist >>= 1) {
        #pragma unroll
        for (int i = 0; i < dist; ++i)
            sums[i] = __fadd_rn(sums[i], sums[i+dist]);
    }
    #pragma unroll
    for (int dist = 2; dist > 0; dist >>= 1) {
        sums[0] = __fadd_rn(sums[0], __shfl_down_sync(0xffffffffu, sums[0], dist, 4));
        sums[1] = __fadd_rn(sums[1], __shfl_down_sync(0xffffffffu, sums[1], dist, 4));
    }
    if ((lane & 3) == 0) {
        unsigned short word;
        float value = __fadd_rn(sums[0], sums[1]);
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(word) : "f"(value));
        reinterpret_cast<unsigned short*>(y)[g*8 + row] = word;
    }
    #else
    if (row < batch) {
        unsigned result;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(hi), "f"(lo));
        y[row*(n/2) + g*4 + (lane&3)] = result;
    }
    #endif
}
project_bf16<<<in1_shape0/8, 32>>>((const unsigned*)in0_p, (const unsigned*)in1_p,
                                   (const unsigned*)in2_p, (unsigned*)out0_p,
                                   in1_shape0, in0_shape1, in0_shape0);
CHECK(cudaGetLastError() == cudaSuccess);
"""


def _check_matrix(value, device):
    if not jt.flags.no_grad:
        raise RuntimeError("Prepared BF16 projection requires no_grad")
    if not isinstance(value, jt.Var) or dtype_name(value.dtype) != "bfloat16":
        raise TypeError("Expected a BF16 Jittor tensor")
    if value.ndim != 2 or not value.numel() or value.numel() > 2**31 - 1:
        raise ValueError("Expected a nonempty 2D matrix with int32 addressing")
    if not value._storage_is_contiguous() or value._storage_offset() % 2:
        raise ValueError("Expected contiguous, pair-aligned BF16 storage")
    if (not jt.flags.use_cuda or not jt.has_cuda or jt.current_device() != device
            or value.placement_backend not in (-1, 1) or value.device_id not in (-1, device)):
        raise ValueError("Expected a matrix on the current CUDA device")


class PreparedBF16Linear:
    """A version-guarded inference projection with an extra read-only layout."""

    def __init__(self, weight, *, vector_lanes=None):
        if vector_lanes is not None and (type(vector_lanes) is not int or vector_lanes not in (16, 32)):
            raise ValueError("vector_lanes must be None, 16 or 32")
        self._vector = None
        if not jt.flags.use_cuda or not jt.has_cuda:
            raise ValueError("Prepared BF16 projection requires CUDA")
        self.device = jt.current_device()
        _check_matrix(weight, self.device)
        if not jt.flags.cuda_archs or min(jt.flags.cuda_archs) < 80:
            raise ValueError("Prepared BF16 projection requires SM80 or newer")
        n, k = map(int, weight.shape)
        if n % 8 or k % 128:
            raise ValueError("Expected output columns divisible by 8 and inner dimension divisible by 128")
        self._weight = weight
        self._shape = (n, k)
        # Keep cuBLAS for narrow outputs and large two-dimensional tiles,
        # where it may select split reductions. Avoid allocating an unused
        # layout. The prepared kernel uses a single ordered reduction.
        if n < 2048 or (n > 4096 and k > 4096):
            self._layout = None
            self._stamp = self._version()
            return
        self._layout = jt.code([n*k//32*13 + n//8], jt.int32, [weight], cuda_src=_PACK)
        self._layout.sync(True, False)
        self._stamp = self._version()
        source = _PROJECT.replace("LONG_REDUCTION", "true" if k > 31*128 else "false")
        self._src = source.replace("VECTOR_LANES", "0").replace("UNROLL_FACTOR", "1" if k > 31*128 else "4")
        if vector_lanes is not None:
            vector = source.replace("VECTOR_LANES", str(vector_lanes))
            self._vector = vector.replace("UNROLL_FACTOR", "1")

    @property
    def extra_bytes(self):
        return 0 if self._layout is None else int(self._layout.numel()) * 4

    def _version(self):
        return self._weight.var_ptr, self._weight._saved_storage_version()

    def __call__(self, x):
        _check_matrix(x, self.device)
        n, k = self._shape
        if x.shape[1] != k:
            raise ValueError("Incompatible input for prepared BF16 projection")
        if self._stamp != self._version():
            raise RuntimeError("Prepared BF16 weight changed, prepare it again")
        step_capture.guard(self._version)
        rows = x.shape[0]
        if self._layout is None or rows > 8 or (rows == 1 and self._vector is None):
            return project(x, self._weight)
        return jt.code([rows, n], x.dtype, [x, self._weight, self._layout],
                       cuda_src=self._vector if rows == 1 else self._src)
