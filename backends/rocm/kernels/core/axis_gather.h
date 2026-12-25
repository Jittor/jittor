#pragma once

#include "ops/composite/getitem_op.h"
#include "ops/composite/index_bounds.h"
#include "runtime/backend.h"
#include <hip/hip_runtime.h>
#include <climits>
#include <type_traits>

namespace jittor {
namespace rocm {

// A tile covers the contiguous output suffix. The grid also covers all
// batch coordinates and every position along the indexed dimension.
template<int Rank>
struct AxisGatherLayout {
    unsigned extent[Rank];
    unsigned width, rows;
    int src_stride[Rank], idx_stride[Rank], axis_size;
};

// Positive in-range indices need only one unsigned comparison. Preserve the
// full signed value in the slow path (negative wrap and fault diagnostics).
template<class I>
__device__ inline int axis_gather_index(I key, int size, int axis, IndexFault* fault) {
    using U = typename std::make_unsigned<I>::type;
    return U(key) < U(size) ? int(key) : int(bounded_index(int64(key), size, axis, fault));
}

template<class T, class I, int Rank, int Axis, int Pack, bool RowTile, bool SharedIndex = false>
__global__ __launch_bounds__(256) void axis_gather(
        const T* source, const I* indices, T* output,
        AxisGatherLayout<Rank> layout, IndexFault* fault) {
    const unsigned pitch = layout.width / Pack;
    unsigned row, cell;
    if constexpr (RowTile) {
        // Row coordinates and strides are wave-uniform on wide rows.
        row = blockIdx.y + blockIdx.z * gridDim.y;
        cell = blockIdx.x * 256 + threadIdx.x;
        if (cell >= pitch) return;
    } else {
        const unsigned tid = blockIdx.x * 256 + threadIdx.x;
        row = tid / pitch;
        cell = tid - row * pitch;
    }
    if (row >= layout.rows) return;
    unsigned coordinate = row;
    const unsigned col = cell * Pack, out = row * layout.width + col;
    unsigned src = 0, ids = col * layout.idx_stride[Rank - 1];
    #pragma unroll
    for (int d = Rank - 2; d >= 0; --d) {
        const unsigned q = d == 0 ? 0 : coordinate / layout.extent[d];
        const unsigned i = coordinate - q * layout.extent[d];
        if (d != Axis) src += i * layout.src_stride[d];
        ids += i * layout.idx_stride[d];
        coordinate = q;
    }
    if constexpr (Axis != Rank - 1) src += col * layout.src_stride[Rank - 1];

    if constexpr (SharedIndex) {
        // A broadcast index across the contiguous suffix selects an entire
        // vector from one source row. It needs one bounds check per vector.
        const auto k = axis_gather_index(indices[ids], layout.axis_size, Axis, fault);
        const auto* ptr = source + src + k * layout.src_stride[Axis];
        __builtin_memcpy(__builtin_assume_aligned(output + out, 16),
                         __builtin_assume_aligned(ptr, 16), 16);
        return;
    }
    I keys[Pack];
    if constexpr (Pack > 1) {
        // The host checks every row stride as well as the base alignment.
        __builtin_memcpy(keys, __builtin_assume_aligned(indices + ids, 16), sizeof(keys));
    } else {
        keys[0] = indices[ids];
    }
    T values[Pack];
    #pragma unroll
    for (int j = 0; j < Pack; ++j) {
        const auto k = axis_gather_index(keys[j], layout.axis_size, Axis, fault);
        const auto inner = Axis == Rank - 1 ? 0 : j * layout.src_stride[Rank - 1];
        values[j] = source[src + inner + k * layout.src_stride[Axis]];
    }
    if constexpr (Pack > 1)
        __builtin_memcpy(__builtin_assume_aligned(output + out, sizeof(values)), values, sizeof(values));
    else
        output[out] = values[0];
    return;
}

template<int Rank, int Axis, class T, class I>
bool try_axis_gather(GetitemOp& op, Var* input, Var* output, T*, I*) {
    if constexpr (!(std::is_same<I, int32>::value || std::is_same<I, int64>::value)
            || !(sizeof(T) == 2 || sizeof(T) == 4)) {
        return false;
    } else {
        if (output->shape.size() != Rank) return false;
        const auto width = output->shape[Rank - 1];
        if (width < 32 || output->num < (1 << 16) || output->num > INT_MAX
                || input->shape[Axis] <= 0 || input->shape[Axis] > INT_MAX || op.outputs().size() != 1
                || input->storage_span_bytes() / sizeof(T) > INT_MAX)
            return false;
        AxisGatherLayout<Rank> layout{};
        layout.width = unsigned(width);
        layout.rows = unsigned(output->num / width);
        layout.axis_size = input->shape[Axis];
        for (int d = 0; d < Rank; ++d) {
            if (op.i_to_vs[d] < 0 || op.i_to_o[d] != -1) return false;
            auto& slice = op.vs.slices[op.i_to_vs[d]];
            if (d == Axis ? !slice.is_var() : (!slice.is_str()
                    || slice.get_str() != "i" + std::to_string(d)
                    || input->shape[d] < output->shape[d])) return false;
            layout.extent[d] = unsigned(output->shape[d]);
            const auto stride = input->storage_stride(d);
            if (stride < 0) return false;
            if (input->shape[d] != 1) layout.src_stride[d] = int(stride);
        }
        auto* index = op.vs.slices[op.i_to_vs[Axis]].var;
        if (index->shape != output->shape || index->storage_span_bytes() / sizeof(I) > INT_MAX)
            return false;
        constexpr unsigned pack = 16 / sizeof(I);
        const T* src = input->ptr<T>();
        const I* ids = index->ptr<I>();
        T* dst = output->ptr<T>();
        bool aligned = width % pack == 0 && index->storage_stride(Rank - 1) == 1
            && reinterpret_cast<uintptr_t>(ids) % 16 == 0
            && reinterpret_cast<uintptr_t>(dst) % (pack * sizeof(T)) == 0;
        for (int d = 0; d < Rank; ++d) {
            const auto stride = index->storage_stride(d);
            if (stride < 0) return false;
            if (index->shape[d] != 1) layout.idx_stride[d] = int(stride);
            if (d < Rank - 1 && layout.extent[d] > 1 && layout.idx_stride[d] % pack)
                aligned = false;
        }
        auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(output->device_id));
        auto* fault = device_index_fault();
        const unsigned size = unsigned(output->num);
        const unsigned y = std::min(layout.rows, 65535u);
        const unsigned z = (layout.rows + y - 1) / y;
        if constexpr (Axis != Rank - 1) {
            constexpr unsigned vec = 16 / sizeof(T);
            bool vector_copy = width % vec == 0 && layout.idx_stride[Rank - 1] == 0
                && layout.src_stride[Rank - 1] == 1
                && (reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) % 16 == 0;
            for (int d = 0; d < Rank - 1; ++d)
                vector_copy &= (d != Axis && layout.extent[d] == 1) || layout.src_stride[d] % vec == 0;
            if (vector_copy) {
                axis_gather<T, I, Rank, Axis, vec, false, true><<<(size / vec + 255) / 256, 256, 0, stream>>>(
                    src, ids, dst, layout, fault);
                CHECK(hipGetLastError() == hipSuccess);
                return true;
            }
        }
        if (aligned && width >= 128 * pack) {
            const dim3 grid((layout.width / pack + 255) / 256, y, z);
            axis_gather<T, I, Rank, Axis, pack, true><<<grid, 256, 0, stream>>>(src, ids, dst, layout, fault);
        } else if (aligned) {
            axis_gather<T, I, Rank, Axis, pack, false><<<(size / pack + 255) / 256, 256, 0, stream>>>(src, ids, dst, layout, fault);
        } else if (width >= 128) {
            const dim3 grid((layout.width + 255) / 256, y, z);
            axis_gather<T, I, Rank, Axis, 1, true><<<grid, 256, 0, stream>>>(src, ids, dst, layout, fault);
        } else {
            axis_gather<T, I, Rank, Axis, 1, false><<<(size + 255) / 256, 256, 0, stream>>>(src, ids, dst, layout, fault);
        }
        CHECK(hipGetLastError() == hipSuccess);
        return true;
    }
}

} // namespace rocm
} // namespace jittor
