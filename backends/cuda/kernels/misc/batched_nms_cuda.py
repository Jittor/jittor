"""Class-aware greedy non-maximum suppression on CUDA."""

import jittor as jt
from jittor._core.var import device_scope_like
from jittor._runtime.dispatch import register_kernel


_HEADER = r"""
namespace jittor {
constexpr int nms_word_bits = 32;
constexpr int nms_mask_threads = 256;
// W = ceil(L/32). Each of the first W-1 blocks uses 32*(W-block)
// words, and each remaining row uses one: L + 16*W*(W-1) in total.
// For W <= 126, 16*W*(W-1) <= 63*32*(W-1) <= 63*L. Thus even
// the shortest class in each packed bucket fits its L*64 allocation.
constexpr int nms_max_packed_words = 126;

// Index of the diagonal word. The first block rows each skip zero
// words, the next 32 skip one each, and so on.
__device__ static inline int64_t nms_mask_start(
        int row, int begin, int words, int active_words) {
    const int r = row - begin;
    const int block = r / nms_word_bits;
    if (active_words <= words) return int64_t(row) * words + block;
    const int64_t offset = int64_t(block) * 32 * active_words
        - int64_t(16) * block * (block - 1) + (r % 32) * (active_words - block);
    return int64_t(begin) * words + offset;
}

template<class T>
__global__ static void find_nms_groups(
        const T* classes, int size, int2* groups, int* count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= size || (row && classes[row - 1] == classes[row])) return;
    int begin = row + 1, end = size;
    while (begin < end) {
        const int mid = begin + (end - begin) / 2;
        if (classes[mid] == classes[row]) begin = mid + 1;
        else end = mid;
    }
    groups[atomicAdd(count, 1)] = make_int2(row, begin);
}

__global__ static void set_nms_ranges(const int2* groups, const int* count, int2* ranges) {
    for (int group = blockIdx.x; group < *count; group += gridDim.x) {
        const int2 span = groups[group];
        for (int i = span.x + threadIdx.x; i < span.y; i += blockDim.x)
            ranges[i] = span;
    }
}

template<class T, class Math>
struct NmsBox {
    T a0, a1, a2, a3;
    Math area;

    __device__ explicit NmsBox(const T* a)
        : a0(a[0]), a1(a[1]), a2(a[2]), a3(a[3]),
          area((Math(a2) - Math(a0)) * Math(a3 - a1)) {}

    __device__ bool overlaps(const T* b, float threshold) const {
        const T width = max(T(0), min(a2, b[2]) - max(a0, b[0]));
        const T height = max(T(0), min(a3, b[3]) - max(a1, b[1]));
        const Math intersection = Math(width) * Math(height);
        const Math area_b = (Math(b[2]) - Math(b[0])) * Math(b[3] - b[1]);
        return intersection / (area + area_b - intersection) > threshold;
    }
};

template<class T, class Math>
__global__ static void build_nms_masks(
        const T* boxes, const int2* ranges, int size, int words, uint32_t* masks,
        float threshold) {
    constexpr int rows_per_block = nms_mask_threads / nms_word_bits;
    const int row = blockIdx.x * rows_per_block + threadIdx.x / nms_word_bits;
    if (row >= size) return;
    const int2 span = ranges[row];
    const int length = span.y - span.x;
    if (length > nms_max_packed_words * nms_word_bits) return;
    const int lane = threadIdx.x % nms_word_bits;
    const int first = (row - span.x) / nms_word_bits;
    const int active_words = (length + nms_word_bits - 1) / nms_word_bits;
    if (first + blockIdx.y >= active_words) return;
    const NmsBox<T, Math> a(boxes + int64_t(row) * 4);
    uint32_t* mask = masks + nms_mask_start(row, span.x, words, active_words);
    for (int word = first + blockIdx.y; word < active_words; word += gridDim.y) {
        const int other = span.x + word * nms_word_bits + lane;
        const bool suppressed = other > row && other < span.y &&
            a.overlaps(boxes + int64_t(other) * 4, threshold);
        const uint32_t bits = __ballot_sync(0xffffffffu, suppressed);
        if (lane == 0) mask[word - first] = bits;
    }
}

template<class T, class Math>
__global__ static void select_nms_boxes(
        const T* boxes, const int* score_ranks, const int2* groups, const int* group_count,
        const uint32_t* masks, uint8_t* flags, bool* keep, int words, float threshold) {
    extern __shared__ uint32_t removed[];
    for (int group = blockIdx.x; group < *group_count; group += gridDim.x) {
        const int2 span = groups[group];
        const int length = span.y - span.x;
        if (length > nms_max_packed_words * nms_word_bits) {
            // Bounded scratch for large classes. Compare only surviving rows.
            for (int i = span.x + threadIdx.x; i < span.y; i += blockDim.x) flags[i] = 0;
            for (int i = span.x; i < span.y; ++i) {
                __syncthreads();
                if (flags[i]) continue;
                if (threadIdx.x == 0) keep[score_ranks[i]] = true;
                for (int j = i + 1 + threadIdx.x; j < span.y; j += blockDim.x)
                    if (NmsBox<T, Math>(boxes + int64_t(i) * 4).overlaps(
                            boxes + int64_t(j) * 4, threshold))
                        flags[j] = 1;
            }
            __syncthreads();
            continue;
        }
        const int active_words = (length + nms_word_bits - 1) / nms_word_bits;
        for (int word = threadIdx.x; word < active_words; word += blockDim.x) removed[word] = 0;
        __syncthreads();
        for (int word = 0; word < active_words; ++word) {
            const int base = span.x + word * nms_word_bits;
            const int valid = min(span.y - base, nms_word_bits);
            const uint32_t valid_bits = 0xffffffffu >> (nms_word_bits - valid);
            while (const uint32_t next = valid_bits & ~removed[word]) {
                const int lane = __ffs(next) - 1;
                const int row = base + lane;
                if (threadIdx.x == 0) keep[score_ranks[row]] = true;
                const uint32_t* mask = masks + nms_mask_start(row, span.x, words, active_words);
                __syncthreads();
                for (int j = word + threadIdx.x; j < active_words; j += blockDim.x)
                    removed[j] |= mask[j - word] | (j == word ? 1u << lane : 0u);
                __syncthreads();
            }
        }
        __syncthreads();
    }
}
}  // namespace jittor
"""

_LAUNCH = r"""
    using Math = typename std::conditional<std::is_same<in0_type, double>::value, double, float>::type;
    const int size = in0_shape0;
    const int words = out3_shape1;
    auto* groups = reinterpret_cast<int2*>(out1_p);
    auto* ranges = reinterpret_cast<int2*>(out2_p);
    auto* count = out4_p;
    CHECK(0 == cudaMemsetAsync(count, 0, sizeof(int)));
    CHECK(0 == cudaMemsetAsync(out0_p, 0, size * sizeof(bool)));
    constexpr int threads = 128;
    const int group_blocks = min(size, 256);
    const float threshold = data["threshold"];
    find_nms_groups<<<(size - 1) / threads + 1, threads>>>(in1_p, size, groups, count);
    set_nms_ranges<<<group_blocks, threads>>>(groups, count, ranges);
    const dim3 mask_blocks((size - 1) / (nms_mask_threads / nms_word_bits) + 1, min(words, 4));
    build_nms_masks<in0_type, Math><<<mask_blocks, nms_mask_threads>>>(
        in0_p, ranges, size, words, out3_p, threshold);
    const int max_active_words = size > words * nms_word_bits ? nms_max_packed_words : words;
    // Use more lanes for the strided comparisons when a class can exceed
    // the packed limit. Keep the original block size for mask-only inputs.
    const int select_threads = size > nms_max_packed_words * nms_word_bits ? 128 : 64;
    select_nms_boxes<in0_type, Math><<<group_blocks, select_threads, max_active_words * sizeof(uint32_t)>>>(
        in0_p, in2_p, groups, count, out3_p, out5_p, out0_p, words, threshold);
    CHECK(0 == cudaGetLastError());
"""


def _batched_nms_cuda(boxes, scores, classes, iou_threshold):
    size = boxes.shape[0]
    if size == 0:
        with device_scope_like(boxes):
            return jt.empty((0,), dtype="int64")
    order, _ = jt.argsort(scores, descending=True, stable=True)
    group_order, sorted_classes = jt.argsort(classes[order], stable=True)
    sorted_boxes = boxes[order[group_order]].contiguous()
    words = (min(size, 2048) + 31) // 32
    keep, *_ = jt.code(
        [(size,), (size, 2), (size, 2), (size, words), (1,), (size,)],
        ["bool", "int32", "int32", "uint32", "int32", "uint8"],
        [sorted_boxes, sorted_classes, group_order],
        cuda_header=_HEADER, cuda_src=_LAUNCH, backend="cuda", data={"threshold": iou_threshold})
    return order[jt.where(keep)[0]].int64()


register_kernel("vision.batched_nms", "cuda", _batched_nms_cuda,
                dtypes={"float16", "float32", "float64", "int32", "int64"},
                supports=lambda boxes, scores, classes, threshold: boxes.shape[0] <= 2**31 - 1)
