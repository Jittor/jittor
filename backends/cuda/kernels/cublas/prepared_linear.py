"""Read-only BF16 CUDA projections for one to eight input rows.

One warp owns eight output columns. It streams weights in tensor-core
fragment order, restoring the original BF16 bits before each MMA. An 8 x 128
tile with any unencodable value reads the original matrix instead.
GEMV may select an explicit reduction order. Other shapes use cuBLAS.
"""
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime import step_capture
from jittor.kernels import _has_nvidia_cuda, prepared_bf16_linear_bytes

from .direct_linear import _PAIR_CHECKS, project


# An 8 x 128 tile holds 1024 BF16 values. With exponents 96..127, bits
# 14:12 of each magnitude equal 011. A 12-bit field retains the sign
# and the low 11 magnitude bits biased to reconstruct exponents 108..123.
# For all other values in the wider range only bit 11 needs correction.
# One header holds a two-bit count and up to three ten-bit positions.
# More corrections or values outside the wide range cause a dense tile
# read. 0xffffffff cannot encode three distinct positions, so it is a
# safe sentinel. Payloads and headers occupy separate contiguous arrays.
_PACK = r"""
__global__ static void pack_projection(const unsigned* w, unsigned* p, int n, int k) {
    const int g = blockIdx.x, lane = threadIdx.x, tiles = k/128;
    for (int z = 0; z < tiles; ++z) {
        const int tile = g*tiles + z;
        unsigned a[16], corrections = 0;
        bool raw = false;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            unsigned v = w[(g*8 + lane/4)*(k/2) + z*64 + i*4 + (lane&3)];
            raw |= (v & 0x70007000u) != 0x30003000u;
            // This modular bias cannot carry into the other BF16 half.
            unsigned low = ((v & 0x07ff07ffu) + 0x02000200u) & 0x07ff07ffu;
            unsigned diff = (low + 0x36003600u) ^ v;
            corrections |= ((diff & 0x08000800u) >> 11) << i;
            a[i] = low | ((v & 0x80008000u) >> 4);
        }
        unsigned header = 0, count = 0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            unsigned lanes = __ballot_sync(0xffffffffu, corrections != 0);
            if (!lanes) break;
            int first = __ffs(lanes) - 1;
            unsigned bits = __shfl_sync(0xffffffffu, corrections, first);
            unsigned index = first*32 + __ffs(bits) - 1;
            header |= index << (10*i);
            ++count;
            if (lane == first) corrections &= corrections - 1;
        }
        bool miss = __any_sync(0xffffffffu, raw || corrections);
        if (!lane) p[(n/8)*tiles*384 + tile] = miss ? 0xffffffffu : header | (count << 30);
        // Distribute the last four pairs among the unused high nibbles.
        #pragma unroll
        for (int i = 0; i < 12; ++i)
            a[i] |= (a[12+i%4] << (12-(i/4)*4)) & 0xf000f000u;
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            reinterpret_cast<uint4*>(p + tile*384)[32*i + lane] =
                make_uint4(a[4*i], a[4*i+1], a[4*i+2], a[4*i+3]);
    }
}
CHECK(reinterpret_cast<uintptr_t>(in0_p) % 4 == 0);
CHECK(reinterpret_cast<uintptr_t>(out0_p) % 16 == 0);
pack_projection<<<in0_shape0/8, 32>>>((const unsigned*)in0_p, (unsigned*)out0_p,
                                      in0_shape0, in0_shape1);
CHECK(cudaGetLastError() == cudaSuccess);
"""

_UNPACK = r"""
template <bool Correct>
__device__ __forceinline__ void unpack_projection(const unsigned* tile, unsigned header,
                                                   unsigned* a, int lane) {
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        uint4 b = __ldcs(reinterpret_cast<const uint4*>(tile) + 32*i + lane);
        a[4*i] = b.x; a[4*i+1] = b.y; a[4*i+2] = b.z; a[4*i+3] = b.w;
    }
    unsigned mask = 0;
    if (Correct) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            unsigned entry = header >> (10*i);
            if (i < (header >> 30) && ((entry >> 5) & 31) == lane)
                mask |= 1u << (entry & 31);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        a[12+i] = ((a[i]&0xf000f000u) >> 12) | ((a[i+4]&0xf000f000u) >> 8)
                | ((a[i+8]&0xf000f000u) >> 4);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        unsigned v = a[i];
        v = ((v & 0x07ff07ffu) + 0x36003600u) | ((v << 4) & 0x80008000u);
        if (Correct) v ^= ((mask >> i) & 0x00010001u) << 11;
        a[i] = v;
    }
}
"""

_PROJECT = r"""
__global__ static void project_bf16(const unsigned* __restrict__ x,
                                    const unsigned* __restrict__ w,
                                    const unsigned* __restrict__ p,
                                    unsigned* __restrict__ y,
                                    int n, int k, int batch) {
    const int lane = threadIdx.x, g = blockIdx.x, row = lane/4;
    const unsigned* in = x + (row < batch ? row : 0)*(k/2) + (lane&3);
    const int tiles = k / 128;
    const unsigned* metadata = p + (n/8)*tiles*384 + g*tiles;
    #if HEADER_WORDS
    // Distribute short header arrays over the warp. Bound register
    // use for very long reductions by reading those headers on demand.
    unsigned local[HEADER_WORDS];
    #pragma unroll
    for (int i = 0; i < HEADER_WORDS; ++i)
        local[i] = i*32 + lane < tiles ? __ldg(metadata + i*32 + lane) : 0;
    #endif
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
        #if HEADER_WORDS
        unsigned part = local[0];
        #pragma unroll
        for (int i = 1; i < HEADER_WORDS; ++i)
            if (z >= i*32) part = local[i];
        unsigned header = __shfl_sync(0xffffffffu, part, z&31);
        #else
        unsigned header = __ldg(metadata+z);
        #endif
        unsigned a[16];
        const unsigned* payload = p + (g*tiles+z)*384;
        if (header == 0xffffffffu) {
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                a[i] = __ldg(w + (g*8 + row)*(k/2) + z*64 + i*4 + (lane&3));
        } else if (header) {
            unpack_projection<true>(payload, header, a, lane);
        } else {
            unpack_projection<false>(payload, header, a, lane);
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
""" + _PAIR_CHECKS + r"""
CHECK(reinterpret_cast<uintptr_t>(in2_p) % 16 == 0);
CHECK(reinterpret_cast<uintptr_t>(out0_p) % 4 == 0);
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
    # DLPack can expose an offset address as a new storage base. Lazy
    # operands are checked again by the host wrapper after allocation.
    if (not value._storage_is_contiguous() or value._storage_offset() % 2
            or value._mem_ptr_now % 4):
        raise ValueError("Expected contiguous, pair-aligned BF16 storage")
    if (not jt.flags.use_cuda or not _has_nvidia_cuda() or jt.current_device() != device
            or value.placement_backend not in (-1, 1) or value.device_id not in (-1, device)):
        raise ValueError("Expected a matrix on the current CUDA device")


class PreparedBF16Linear:
    """A version-guarded inference projection with an extra read-only layout."""

    def __init__(self, weight, *, vector_lanes=None):
        if jt.core.graph_capture_active() or step_capture.active():
            raise RuntimeError("Prepare BF16 weights outside CUDA Graph and step capture")
        if vector_lanes is not None and (type(vector_lanes) is not int or vector_lanes not in (16, 32)):
            raise ValueError("vector_lanes must be None, 16 or 32")
        self._vector = None
        if not jt.flags.use_cuda or not _has_nvidia_cuda():
            raise ValueError("Prepared BF16 projection requires NVIDIA CUDA")
        self.device = jt.current_device()
        _check_matrix(weight, self.device)
        if not jt.flags.cuda_archs or min(jt.flags.cuda_archs) < 80:
            raise ValueError("Prepared BF16 projection requires SM80 or newer for every cuda_archs target")
        n, k = map(int, weight.shape)
        storage = prepared_bf16_linear_bytes(n, k)
        self._weight = weight
        self._shape = (n, k)
        if not storage:
            self._layout = None
            self._stamp = self._version()
            return
        self._layout = jt.code([storage // 4], jt.int32, [weight], cuda_src=_PACK)
        self._layout.sync(True, False)
        self._stamp = self._version()
        depth = (k + 4095) // 4096
        source = _PROJECT.replace("HEADER_WORDS", str(depth if depth <= 3 else 0))
        self._src = source.replace("VECTOR_LANES", "0").replace("UNROLL_FACTOR", "2" if depth == 1 else "1")
        if vector_lanes is not None:
            vector = source.replace("VECTOR_LANES", str(vector_lanes))
            self._vector = vector.replace("UNROLL_FACTOR", "2" if depth > 1 else "1")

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
            return project(x, self._weight, require_pair_alignment=True)
        return jt.code([rows, n], x.dtype, [x, self._weight, self._layout],
                       cuda_header=_UNPACK, cuda_src=self._vector if rows == 1 else self._src)
