#pragma once
#ifdef IS_ROCM
#include <cstdint>
#include <cstddef>

namespace jittor {

enum RocmClipDtype : uint32_t { ClipF32, ClipF16, ClipBF16, ClipF64 };

struct RocmClipTensor {
    void* ptr;
    uint64_t size;
    RocmClipDtype dtype;
};

constexpr uint32_t rocm_clip_batch_size = 128;
constexpr uint32_t rocm_clip_max_tiles = 128;
constexpr uint32_t rocm_clip_tile_size = 2048;
inline uint32_t rocm_clip_tiles(uint64_t size) {
    if (!size) return 0;
    const auto tiles = 1 + (size - 1) / rocm_clip_tile_size;
    return tiles < rocm_clip_max_tiles ? tiles : rocm_clip_max_tiles;
}
void rocm_multi_tensor_norm(const RocmClipTensor* tensors, size_t count,
    void* scratch, void* out, bool out_is_f64, bool take_sqrt, bool round_tensor_norms);
void rocm_multi_tensor_scale(const RocmClipTensor* tensors, size_t count,
    RocmClipTensor norm, double limit, double eps, bool round_narrow_coef = false);
bool rocm_clip_has_fp64(int device);

} // namespace jittor
#endif
