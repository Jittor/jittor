#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#include "ops/composite/contiguous_op.h"
#include "core/var.h"
#include "ops/composite/contiguous_transpose_cuda.h"
#include "runtime/backend.h"
#include "runtime/device.h"

namespace jittor {
static int transpose_column_begin(const Var* input, int unit_axis, int64& columns) {
    columns = input->shape[unit_axis];
    while (unit_axis > 0) {
        const int axis = unit_axis - 1;
        if (input->shape[axis] != 1 && input->storage_stride(axis) != columns) break;
        columns *= input->shape[axis];
        unit_axis = axis;
    }
    return unit_axis;
}

#ifndef JIT
static int packed_cuda_copy_width(const Var* input) {
    const int rank = input->shape.size();
    const int element_bytes = input->dsize();
    if (input->storage_stride(rank - 1) != 1) return 1;
    for (int copy_bytes : {16, 8, 4}) {
        if (copy_bytes <= element_bytes) break;
        const int width = copy_bytes / element_bytes;
        if (input->shape[rank - 1] % width || input->storage_offset_bytes % copy_bytes)
            continue;
        bool aligned = true;
        for (int axis = 0; axis < rank - 1; ++axis) {
            if (input->shape[axis] > 1 && input->storage_stride(axis) % width) {
                aligned = false;
                break;
            }
        }
        if (aligned) return width;
    }
    return 1;
}

static int tiled_cuda_transpose_axis(const Var* input) {
    const int last = input->shape.size() - 1;
    // Complex types have constructors and cannot be declared in the shared tile.
    if (input->storage_stride(last) <= 1 || input->dtype().is_complex())
        return -1;
    int unit_axis = -1;
    for (int axis = last - 1; axis >= 0; --axis) {
        const auto stride = input->storage_stride(axis);
        if (stride <= 0) return -1;
        if (stride == 1 && (unit_axis < 0 || input->shape[unit_axis] == 1))
            unit_axis = axis;
    }
    if (unit_axis >= 0 && input->num >= (1 << 15)) {
        int64 columns;
        transpose_column_begin(input, unit_axis, columns);
        const int64 row_stride = input->storage_stride(last);
        // Gather directly when densely packed matrices leave most of the
        // shared tile empty. A single warp can store multiple short rows.
        if (row_stride == columns && ((columns < 16 && input->num >= (1 << 18))
                || (columns <= 32 && input->shape[last] <= 4)))
            return -1;
    }
    return unit_axis;
}

void ContiguousOp::update_cuda_specialization() {
    cuda_copy_width = 1;
    cuda_transpose_axis = -1;
    if (x->has_dynamic_shape() || x->has_unresolved_storage_layout()) return;
    const auto backend = x->placement.explicit_backend
        ? x->placement.device.backend : execution_target_backend();
    if (backend == BackendId::Cuda && x->num > 0 && x->shape.size() >= 2) {
        cuda_copy_width = packed_cuda_copy_width(x);
        if (cuda_copy_width == 1)
            cuda_transpose_axis = tiled_cuda_transpose_axis(x);
    }
}

ContiguousOp::ContiguousOp(Var* input) : x(input) {
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_manual_set_vnbb);
    if (x->is_contiguous()) { forward(x); return; }
    set_type(OpType::element);
    y = create_output(nullptr, x->dtype());
}
void ContiguousOp::infer_shape() {
    y->set_shape(x->shape);
    update_cuda_specialization();
}
VarPtr ContiguousOp::grad(Var*, Var* dout, Var*, int) { return dout; }

namespace {

template <typename ElemT>
static void copy_strided_elements_cpu(
    const char* __restrict__ src_base,
    char* __restrict__ dst_base,
    const int64* dims,
    const int64* byte_strides,
    int ndims,
    int64 total_num
) {
    const int64 last_dim = dims[ndims - 1];
    const int64 last_stride = byte_strides[ndims - 1];
    ElemT* __restrict__ dst = reinterpret_cast<ElemT*>(dst_base);
    if (ndims == 1) {
        if (last_stride == 0) {
            const ElemT val = *reinterpret_cast<const ElemT*>(src_base);
            #pragma omp parallel for if(total_num >= 65536)
            for (int64 i = 0; i < last_dim; ++i)
                dst[i] = val;
        } else {
            #pragma omp parallel for if(total_num >= 65536)
            for (int64 i = 0; i < last_dim; ++i)
                dst[i] = *reinterpret_cast<const ElemT*>(src_base + i * last_stride);
        }
        return;
    }
    if (ndims == 2) {
        const int64 d0 = dims[0], s0 = byte_strides[0];
        if (last_stride == 0) {
            #pragma omp parallel for if(total_num >= 65536)
            for (int64 i0 = 0; i0 < d0; ++i0) {
                const ElemT val = *reinterpret_cast<const ElemT*>(src_base + i0 * s0);
                ElemT* __restrict__ out = dst + i0 * last_dim;
                for (int64 i1 = 0; i1 < last_dim; ++i1)
                    out[i1] = val;
            }
            return;
        }
        if (s0 == (int64)sizeof(ElemT) && d0 >= 16 && last_dim >= 16) {
            constexpr int64 kTile = 16;
            const int64 t0_cnt = (d0 + kTile - 1) / kTile;
            const int64 t1_cnt = (last_dim + kTile - 1) / kTile;
            #pragma omp parallel for collapse(2) if(total_num >= 65536)
            for (int64 t0 = 0; t0 < t0_cnt; ++t0) {
                for (int64 t1 = 0; t1 < t1_cnt; ++t1) {
                    const int64 r0 = t0 * kTile;
                    const int64 r_end = std::min(r0 + kTile, d0);
                    const int64 c0 = t1 * kTile;
                    const int64 c_end = std::min(c0 + kTile, last_dim);
                    for (int64 r = r0; r < r_end; ++r) {
                        ElemT* __restrict__ out = dst + r * last_dim;
                        const char* sp = src_base + r * s0 + c0 * last_stride;
                        for (int64 c = c0; c < c_end; ++c) {
                            out[c] = *reinterpret_cast<const ElemT*>(sp);
                            sp += last_stride;
                        }
                    }
                }
            }
            return;
        }
        #pragma omp parallel for if(total_num >= 65536)
        for (int64 i0 = 0; i0 < d0; ++i0) {
            const char* sp = src_base + i0 * s0;
            ElemT* __restrict__ out = dst + i0 * last_dim;
            for (int64 i1 = 0; i1 < last_dim; ++i1) {
                out[i1] = *reinterpret_cast<const ElemT*>(sp);
                sp += last_stride;
            }
        }
        return;
    }
    if (ndims == 3) {
        const int64 d0 = dims[0], d1 = dims[1];
        const int64 s0 = byte_strides[0], s1 = byte_strides[1];
        #pragma omp parallel for collapse(2) if(total_num >= 65536)
        for (int64 i0 = 0; i0 < d0; ++i0) {
            for (int64 i1 = 0; i1 < d1; ++i1) {
                const char* sp = src_base + i0 * s0 + i1 * s1;
                ElemT* __restrict__ out = dst + (i0 * d1 + i1) * last_dim;
                if (last_stride == 0) {
                    const ElemT val = *reinterpret_cast<const ElemT*>(sp);
                    for (int64 i2 = 0; i2 < last_dim; ++i2)
                        out[i2] = val;
                } else {
                    for (int64 i2 = 0; i2 < last_dim; ++i2) {
                        out[i2] = *reinterpret_cast<const ElemT*>(sp);
                        sp += last_stride;
                    }
                }
            }
        }
        return;
    }
    const int outer_ndims = ndims - 1;
    int64 outer_count = total_num / last_dim;
    int64 coords_stack[32] = {};
    std::vector<int64> coords_heap;
    int64* coords = coords_stack;
    if (outer_ndims > 32) {
        coords_heap.assign(outer_ndims, 0);
        coords = coords_heap.data();
    }
    const char* row_src = src_base;
    ElemT* out = dst;
    for (int64 row = 0; row < outer_count; ++row) {
        if (last_stride == 0) {
            const ElemT val = *reinterpret_cast<const ElemT*>(row_src);
            for (int64 j = 0; j < last_dim; ++j)
                out[j] = val;
        } else {
            const char* sp = row_src;
            for (int64 j = 0; j < last_dim; ++j) {
                out[j] = *reinterpret_cast<const ElemT*>(sp);
                sp += last_stride;
            }
        }
        out += last_dim;
        for (int k = outer_ndims - 1; k >= 0; --k) {
            if (++coords[k] < dims[k]) {
                row_src += byte_strides[k];
                break;
            }
            coords[k] = 0;
            row_src -= (dims[k] - 1) * byte_strides[k];
        }
    }
}

static void copy_strided_bytes_cpu(
    const char* __restrict__ src_base,
    char* __restrict__ dst_base,
    const int64* dims,
    const int64* byte_strides,
    int ndims,
    size_t chunk_bytes,
    int64 total_num
) {
    if (ndims == 1) {
        const int64 d0 = dims[0], s0 = byte_strides[0];
        #pragma omp parallel for if(total_num >= 65536)
        for (int64 i0 = 0; i0 < d0; ++i0)
            std::memcpy(dst_base + (size_t)i0 * chunk_bytes, src_base + i0 * s0, chunk_bytes);
        return;
    }
    if (ndims == 2) {
        const int64 d0 = dims[0], d1 = dims[1];
        const int64 s0 = byte_strides[0], s1 = byte_strides[1];
        #pragma omp parallel for collapse(2) if(total_num >= 65536)
        for (int64 i0 = 0; i0 < d0; ++i0) {
            for (int64 i1 = 0; i1 < d1; ++i1) {
                std::memcpy(
                    dst_base + (size_t)(i0 * d1 + i1) * chunk_bytes,
                    src_base + i0 * s0 + i1 * s1,
                    chunk_bytes);
            }
        }
        return;
    }
    if (ndims == 3) {
        const int64 d0 = dims[0], d1 = dims[1], d2 = dims[2];
        const int64 s0 = byte_strides[0], s1 = byte_strides[1], s2 = byte_strides[2];
        #pragma omp parallel for collapse(2) if(total_num >= 65536)
        for (int64 i0 = 0; i0 < d0; ++i0) {
            for (int64 i1 = 0; i1 < d1; ++i1) {
                const char* p1 = src_base + i0 * s0 + i1 * s1;
                char* q1 = dst_base + (size_t)((i0 * d1 + i1) * d2) * chunk_bytes;
                for (int64 i2 = 0; i2 < d2; ++i2)
                    std::memcpy(q1 + (size_t)i2 * chunk_bytes, p1 + i2 * s2, chunk_bytes);
            }
        }
        return;
    }
    const int64 last_dim = dims[ndims - 1];
    const int64 last_stride = byte_strides[ndims - 1];
    const int outer_ndims = ndims - 1;
    int64 outer_count = 1;
    for (int k = 0; k < outer_ndims; ++k) outer_count *= dims[k];
    int64 coords_stack[32] = {};
    std::vector<int64> coords_heap;
    int64* coords = coords_stack;
    if (outer_ndims > 32) {
        coords_heap.assign(outer_ndims, 0);
        coords = coords_heap.data();
    }
    const char* row_src = src_base;
    char* out = dst_base;
    for (int64 row = 0; row < outer_count; ++row) {
        const char* sp = row_src;
        for (int64 j = 0; j < last_dim; ++j) {
            std::memcpy(out, sp, chunk_bytes);
            out += chunk_bytes;
            sp += last_stride;
        }
        for (int k = outer_ndims - 1; k >= 0; --k) {
            if (++coords[k] < dims[k]) {
                row_src += byte_strides[k];
                break;
            }
            coords[k] = 0;
            row_src -= (dims[k] - 1) * byte_strides[k];
        }
    }
}

} // namespace

bool ContiguousOp::can_native_cuda_run() const {
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (!x || !y) return false;
    if (x->has_dynamic_shape() || x->has_unresolved_storage_layout()) return false;
    const int rank = static_cast<int>(x->shape.size());
    if (rank < 0 || rank > 32) return false;
    const size_t item_size = static_cast<size_t>(x->dsize());
    if (!item_size || item_size > 16 || (item_size & (item_size - 1))) return false;
    for (int d = 0; d < rank; ++d) {
        if (x->storage_stride(d) < 0) return false;
    }
    return backend_ops(BackendId::Cuda).copy_dense_from_strided != nullptr;
#else
    return false;
#endif
}

void ContiguousOp::run() {
    if (x->num <= 0) return;
#if defined(IS_CUDA) && !defined(IS_COREX)
    if (execution_backend() == BackendId::Cuda) {
        const int rank = static_cast<int>(x->shape.size());
        CHECK(rank >= 0 && rank <= 32);
        int64 shape[32];
        int64 strides[32];
        for (int d = 0; d < rank; ++d) {
            shape[d] = x->shape[d];
            strides[d] = x->storage_stride(d);
        }
        const int dev = (y->allocator && y->allocator->is_cuda())
            ? y->allocator->device()
            : ((x->allocator && x->allocator->is_cuda())
                ? x->allocator->device() : current_device());
        CHECK(backend_copy_dense_from_strided(
            y->ptr<void>(), x->ptr<void>(), Device{BackendId::Cuda, dev},
            shape, strides, rank, static_cast<size_t>(x->dsize())));
        return;
    }
#endif
    pack_strided_cpu(x, x->ptr<void>(), y->ptr<void>());
}

void pack_strided_cpu(const Var* x, const void* src, void* dst) {
    if (x->num <= 0) return;
    const size_t elem_bytes = (size_t)x->dsize();
    const char* __restrict__ src_base = static_cast<const char*>(src);
    char* __restrict__ dst_base = static_cast<char*>(dst);
    const int rank = (int)x->shape.size();
    if (rank == 0) {
        std::memcpy(dst_base, src_base, elem_bytes);
        return;
    }
    int64 inner_elems = 1;
    int split = rank - 1;
    for (; split >= 0; --split) {
        const int64 ext = x->shape[split];
        if (ext == 1) continue;
        if (x->storage_stride(split) == inner_elems) {
            inner_elems *= ext;
        } else {
            break;
        }
    }
    if (inner_elems == x->num) {
        std::memcpy(dst_base, src_base, (size_t)x->num * elem_bytes);
        return;
    }
    int64 dims_stack[32];
    int64 strides_stack[32];
    std::vector<int64> dims_heap, strides_heap;
    int64* dims = dims_stack;
    int64* byte_strides = strides_stack;
    if (split + 1 > 32) {
        dims_heap.resize(split + 1);
        strides_heap.resize(split + 1);
        dims = dims_heap.data();
        byte_strides = strides_heap.data();
    }
    int ndims = 0;
    for (int d = 0; d <= split; ++d) {
        const int64 ext = x->shape[d];
        if (ext == 1) continue;
        const int64 bstride = x->storage_stride(d) * (int64)elem_bytes;
        if (ndims > 0 && byte_strides[ndims - 1] == bstride * ext) {
            dims[ndims - 1] *= ext;
            byte_strides[ndims - 1] = bstride;
        } else {
            dims[ndims] = ext;
            byte_strides[ndims] = bstride;
            ++ndims;
        }
    }
    if (inner_elems > 1) {
        copy_strided_bytes_cpu(
            src_base, dst_base, dims, byte_strides, ndims,
            (size_t)inner_elems * elem_bytes, x->num);
        return;
    }
    switch (elem_bytes) {
        case 1:
            copy_strided_elements_cpu<uint8_t>(src_base, dst_base, dims, byte_strides, ndims, x->num);
            return;
        case 2:
            copy_strided_elements_cpu<uint16_t>(src_base, dst_base, dims, byte_strides, ndims, x->num);
            return;
        case 4:
            copy_strided_elements_cpu<uint32_t>(src_base, dst_base, dims, byte_strides, ndims, x->num);
            return;
        case 8:
            copy_strided_elements_cpu<uint64_t>(src_base, dst_base, dims, byte_strides, ndims, x->num);
            return;
        default:
            copy_strided_bytes_cpu(src_base, dst_base, dims, byte_strides, ndims, elem_bytes, x->num);
            return;
    }
}
void ContiguousOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype() << "«DIM=" << JK::hex(x->shape.size());
    // Which axes move the physical index at all. A view's zero-stride axes
    // contribute nothing to the offset, so saying so in the key lets the copy
    // skip them instead of dividing them away once per element; an all-zero
    // pattern (a scalar broadcast) then reads element 0 for every i. There is
    // deliberately no `offset = i` shortcut here, unlike the elementwise ops:
    // this kernel may be handed a view whose every stride is zero, where `i`
    // would index past the four bytes the source actually owns.
    // Standalone CUDA packed/tiled contiguous kernels iterate all axes at runtime
    // without consulting XSMASK; keeping XSMASK=0 avoids recompiling separate .so
    // files when a single extent transitions between 1 and >1 (e.g. KV-cache len 1->2).
    const bool standalone_cuda_fast =
        execution_backend() == BackendId::Cuda
        && (cuda_copy_width > 1 || cuda_transpose_axis >= 0)
        && jk.size >= 10 && std::memcmp(jk.buffer, "contiguous", 10) == 0;
    uint mask = standalone_cuda_fast ? 0u : x->stride_pattern();
    uint last_log2 = 0;
#ifdef IS_ROCM
    // Attention and other blocked layouts often permute outer axes while
    // keeping a dense, power-of-two inner axis. Specializing just that axis
    // lets adjacent vector lanes share their row offset; otherwise every
    // element repeats the runtime division/modulo chain.
    const int rank = x->shape.size();
    if (rank > 1 && x->storage_stride(rank-1) == 1) {
        const int64 width = x->shape[rank-1];
        if (width >= 16 && width <= 1024 && !(width & (width-1))) {
            for (int64 w=width; w>1; w>>=1) ++last_log2;
            for (int d=0; d<rank-1; ++d)
                if (x->shape[d] == 1) mask &= ~(1u << d);
        }
    }
    if (rank > 1 && (x->dsize() == 2 || x->dsize() == 4)) {
        if (!last_log2 || rank <= 6)
            jk << "«XTRANSPOSE_ABI=2";
    }
#endif
    jk << "«XSMASK=" << JK::hex(mask) << "«XBLOCK_LOG2=" << JK::hex(last_log2);
    jk << "«COPY_WIDTH=" << JK::hex(cuda_copy_width);
}
#else
#if defined(JIT_cuda) && COPY_WIDTH > 1 && !defined(JIT_fuser)
namespace {
constexpr size_t copy_bytes = COPY_WIDTH * sizeof(Tx);
using CopyVector = std::conditional_t<copy_bytes == 16, uint4,
                   std::conditional_t<copy_bytes == 8, uint2, uint32_t>>;

struct ContiguousCopy {
    index_t shape[DIM];
    index_t stride[DIM];
    uint32_t reciprocal[DIM];
    index_t vectors;
};

template<bool aligned>
__global__ void packed_contiguous(const Tx* __restrict__ input,
                                  Tx* __restrict__ output, ContiguousCopy copy) {
    const index_t step = (index_t)gridDim.x * blockDim.x;
    for (index_t vector = (index_t)blockIdx.x * blockDim.x + threadIdx.x;
            vector < copy.vectors; vector += step) {
        index_t index = vector, offset = 0;
        #pragma unroll
        for (int axis = DIM-1; axis > 0; --axis) {
            const index_t extent = copy.shape[axis];
            if (extent == 1) continue;
            index_t quotient;
            if constexpr (sizeof(index_t) == sizeof(uint32_t)) {
                const uint32_t numerator = index;
                const uint32_t estimate = __umulhi(numerator, copy.reciprocal[axis]);
                quotient = estimate - (estimate * uint32_t(extent) > numerator);
            } else {
                quotient = index / extent;
            }
            offset += (index - quotient * extent) * copy.stride[axis];
            index = quotient;
        }
        offset += index * copy.stride[0];
        const Tx* src = input + offset;
        Tx* dst = output + vector * COPY_WIDTH;
        if constexpr (aligned) {
            *reinterpret_cast<CopyVector*>(dst) = *reinterpret_cast<const CopyVector*>(src);
        } else {
            #pragma unroll
            for (int lane = 0; lane < COPY_WIDTH; ++lane)
                dst[lane] = src[lane];
        }
    }
}
#if DIM == 4
// With the first and last axes unchanged, each block can use head and batch
// coordinates directly. The fastest threads copy consecutive vectors of a row.
__global__ void packed_swap_middle(const CopyVector* __restrict__ input,
                                  CopyVector* __restrict__ output,
                                  index_t middle, index_t inner, index_t columns) {
    const index_t row = (index_t)blockIdx.x * blockDim.y + threadIdx.y;
    const index_t column = threadIdx.x;
    if (row >= inner || column >= columns) return;
    const index_t batch = blockIdx.z;
    const index_t group = blockIdx.y;
    const index_t src_row = (batch * inner + row) * middle + group;
    const index_t dst_row = (batch * middle + group) * inner + row;
    output[dst_row * columns + column] = input[src_row * columns + column];
}
#endif

void launch_packed_contiguous(Var* x, Var* y) {
    auto* __restrict__ xp = x->ptr<Tx>();
    auto* __restrict__ yp = y->ptr<Tx>();
    ContiguousCopy copy{};
    copy.vectors = y->num / COPY_WIDTH;
    if (!copy.vectors) return;
    for (int axis = 0; axis < DIM; ++axis) {
        copy.shape[axis] = x->shape[axis];
        copy.stride[axis] = x->storage_stride(axis);
    }
    copy.shape[DIM-1] /= COPY_WIDTH;
    copy.stride[DIM-1] = COPY_WIDTH;
    if constexpr (sizeof(index_t) == sizeof(uint32_t)) {
        for (int axis = 1; axis < DIM; ++axis) {
            const uint64_t extent = copy.shape[axis];
            copy.reciprocal[axis] = extent > 1 ? ((uint64_t(1) << 32) + extent - 1) / extent : 0;
        }
    }
    constexpr int threads = 256;
    const int blocks = std::min<index_t>((copy.vectors - 1) / threads + 1, 4096);
    // Foreign storage may publish a base pointer that is already offset.
    const bool aligned = ((((size_t)xp | (size_t)yp) & (copy_bytes - 1)) == 0);
#if DIM == 4
    const index_t batches = copy.shape[0], middle = copy.shape[1], inner = copy.shape[2];
    const index_t columns = copy.shape[3];
    const index_t row_length = columns * COPY_WIDTH;
    // With at most one warp of work per group, pack multiple groups
    // into a block using the general contiguous kernel below.
    if (aligned && columns >= 4 && columns <= 32 && !(columns & (columns - 1))
            && inner * columns > 32
            && batches <= 65535 && middle <= 65535
            && copy.stride[1] == row_length
            && copy.stride[2] == middle * row_length
            && (batches == 1 || copy.stride[0] == inner * copy.stride[2])) {
        const int row_threads = threads / columns;
        const dim3 block(columns, row_threads);
        const dim3 grid((inner - 1) / row_threads + 1, middle, batches);
        packed_swap_middle<<<grid, block>>>(reinterpret_cast<const CopyVector*>(xp),
                                            reinterpret_cast<CopyVector*>(yp),
                                            middle, inner, columns);
        return;
    }
#endif
    if (aligned)
        packed_contiguous<true><<<blocks, threads>>>(xp, yp, copy);
    else
        packed_contiguous<false><<<blocks, threads>>>(xp, yp, copy);
}
} // namespace
#endif

#if defined(JIT_cuda) && defined(TILED_TRANSPOSE) && !defined(JIT_fuser)
namespace {
constexpr int transpose_tile_size = 32;
constexpr int transpose_block_rows = 8;

struct TransposeCopy {
    index_t rows, columns;
    index_t input_row_stride, output_column_stride;
    index_t column_tiles, matrix_tiles, tiles;
    int batch_dims;
    index_t batch_shape[DIM];
    index_t input_batch_stride[DIM];
    index_t output_batch_stride[DIM];
};

__global__ void tiled_contiguous(const Tx* __restrict__ input,
                                 Tx* __restrict__ output, TransposeCopy copy) {
    // Give subword elements a full 32-bit bank word. The extra column
    // avoids bank conflicts when the warp reads down the tile.
    struct alignas(sizeof(Tx) < 4 ? 4 : alignof(Tx)) TileElement {
        Tx value;
    };
    __shared__ TileElement tile[transpose_tile_size][transpose_tile_size + 1];
    const index_t step = gridDim.x;
    for (index_t block = blockIdx.x; ; block += step) {
        const index_t matrix_tile = block % copy.matrix_tiles;
        const index_t row = (matrix_tile / copy.column_tiles) * transpose_tile_size;
        const index_t column = (matrix_tile % copy.column_tiles) * transpose_tile_size;
        index_t batch = block / copy.matrix_tiles;
        index_t input_base = 0, output_base = 0;
        for (int axis = 0; axis < copy.batch_dims; ++axis) {
            index_t coord = batch;
            if (axis + 1 < copy.batch_dims) {
                coord %= copy.batch_shape[axis];
                batch /= copy.batch_shape[axis];
            }
            input_base += coord * copy.input_batch_stride[axis];
            output_base += coord * copy.output_batch_stride[axis];
        }
        #pragma unroll
        for (int j = threadIdx.y; j < transpose_tile_size; j += transpose_block_rows) {
            const index_t r = row + j, c = column + threadIdx.x;
            if (r < copy.rows && c < copy.columns)
                tile[j][threadIdx.x].value = input[input_base + r * copy.input_row_stride + c];
        }
        __syncthreads();
        #pragma unroll
        for (int j = threadIdx.y; j < transpose_tile_size; j += transpose_block_rows) {
            const index_t r = row + threadIdx.x, c = column + j;
            if (r < copy.rows && c < copy.columns)
                output[output_base + c * copy.output_column_stride + r] = tile[threadIdx.x][j].value;
        }
        if (copy.tiles - block <= step) break;
        __syncthreads();
    }
}

void launch_tiled_contiguous(Var* x, Var* y, int unit_axis) {
    if (!y->num) return;
    TransposeCopy copy{};
    int64 columns;
    const int column_begin = transpose_column_begin(x, unit_axis, columns);
    int row_begin = DIM - 1;
    copy.columns = columns;
    copy.rows = x->shape[row_begin];
    const int64 row_stride = x->storage_stride(row_begin);
    copy.input_row_stride = row_stride;
    // Fold adjacent axes with consecutive row addresses. Together with
    // transpose_column_begin this treats H and W as one matrix dimension.
    while (row_begin > unit_axis + 1) {
        const int axis = row_begin - 1;
        const int64 stride = x->storage_stride(axis);
        if (x->shape[axis] != 1 && (stride / row_stride != copy.rows || stride % row_stride)) break;
        copy.rows *= x->shape[axis];
        row_begin = axis;
    }
    index_t output_stride = 1;
    for (int axis = DIM - 1; axis >= 0; --axis) {
        const index_t size = x->shape[axis];
        if (axis == unit_axis) copy.output_column_stride = output_stride;
        if (size > 1 && (axis < column_begin || (axis > unit_axis && axis < row_begin))) {
            const int batch_axis = copy.batch_dims++;
            copy.batch_shape[batch_axis] = size;
            copy.input_batch_stride[batch_axis] = x->storage_stride(axis);
            copy.output_batch_stride[batch_axis] = output_stride;
        }
        output_stride *= size;
    }
    bool dense = copy.input_row_stride == copy.columns && copy.output_column_stride == copy.rows;
    for (int d = 0; d < copy.batch_dims; ++d)
        dense &= copy.input_batch_stride[d] == copy.output_batch_stride[d];
    if (dense && (sizeof(Tx) == 2 || sizeof(Tx) == 4 || sizeof(Tx) == 8)) {
        using Raw = std::conditional_t<sizeof(Tx) == 2, uint16_t,
                    std::conditional_t<sizeof(Tx) == 4, uint32_t, uint64_t>>;
        if (cuda_transpose::launch<Raw>(x->ptr<Tx>(), y->ptr<Tx>(), copy.rows,
                                        copy.columns, y->num, cudaStreamPerThread)) return;
    }
    copy.column_tiles = (copy.columns - 1) / transpose_tile_size + 1;
    const index_t row_tiles = (copy.rows - 1) / transpose_tile_size + 1;
    copy.matrix_tiles = row_tiles * copy.column_tiles;
    copy.tiles = copy.matrix_tiles * (y->num / copy.rows / copy.columns);
    const int blocks = std::min<index_t>(copy.tiles, 65535);
    const dim3 threads(transpose_tile_size, transpose_block_rows);
    // Var::ptr starts at the first logical element of a view.
    tiled_contiguous<<<blocks, threads>>>(x->ptr<Tx>(), y->ptr<Tx>(), copy);
}
} // namespace
#endif

void ContiguousOp::jit_run() {
    @if(@is_def(JIT_cuda) && !@is_def(JIT_fuser) && (COPY_WIDTH > 1 || @is_def(TILED_TRANSPOSE)),
        @if(COPY_WIDTH > 1,
            launch_packed_contiguous(x, y);
        ,
            launch_tiled_contiguous(x, y, cuda_transpose_axis);
        )
    ,
        auto* __restrict__ xp = x->ptr<Tx>();
        auto* __restrict__ yp = y->ptr<Tx>();
        @for(d, 0, DIM, index_t xshape@d = x->shape[@d];)
        @for(d, 0, DIM, index_t xstride@d = x->storage_stride(@d);)
        // The product of the higher axes' shapes gives one division per axis.
        // Avoid naming this `xabove@d`: FusedOp's `KernelIR::replace()` matches
        // `opN_x` as a prefix and strips `!inside_loop` defines when fusing an
        // upstream producer into ContiguousOp.
        index_t above@{DIM-1} = 1;
        @for(d, DIM-2, -1, -1, index_t above@d = above@{d+1} * xshape@{d+1};)
        // For a 2-D view the address is i*s1 + (i/cols)*(s0-cols*s1).
        // Subtract in unsigned arithmetic: the row adjustment may be
        // negative or overflow even when the final storage index fits.
        @if(@is_def(JIT_cuda) && !@is_def(JIT_rocm) && DIM==2 && @strcmp(@index_t,int32)==0,
            uint32 row_gap_value = (uint32)xstride0 - (uint32)xshape1 * (uint32)xstride1;
        )
        index_t num = y->num;
        for (index_t i=0; i<num; ++i) {
            @if(@is_def(JIT_cuda) && !@is_def(JIT_rocm) && DIM==2 && @strcmp(@index_t,int32)==0,
                index_t offset = (index_t)((uint32)i * (uint32)xstride1
                    + (row_gap_value ? (uint32)(i / xshape1) * row_gap_value : 0u));
            ,
                @if(XBLOCK_LOG2,
                    index_t row = i >> @{XBLOCK_LOG2};
                    index_t offset = i & ((1 << @{XBLOCK_LOG2})-1);
                    @for(d, 0, DIM-1,
                        @if(XSMASK>>d&1,
                            offset += @if(d, (row / (above@d >> @{XBLOCK_LOG2}) % xshape@d), (row / (above@d >> @{XBLOCK_LOG2}))) * xstride@d;
                        )
                    )
                ,
                    // get_jit_define rebuilds a member key with the standalone
                    // prefix. Packed and tiled keys omit the mask so their
                    // fused scalar body must read every live stride including zero.
                    index_t offset = 0;
                    @for(d, 0, DIM,
                        @if(XSMASK>>d&1 || COPY_WIDTH > 1 || @is_def(TILED_TRANSPOSE),
                            offset += @if(d, (i / above@d % xshape@d), (i / above@d)) * xstride@d;
                        )
                    )
                )
            )
            yp[i] = xp[offset];
        }
    )
}
#endif
}
