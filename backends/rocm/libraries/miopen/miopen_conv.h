#pragma once

#include "core/var.h"
#ifdef HAS_ROCM_MIOPEN
#include <miopen/miopen.h>
#include <functional>
#endif

namespace jittor {

enum class MiopenDirection : int { Forward, BackwardData, BackwardWeights };

#ifdef HAS_ROCM_MIOPEN
// Share the stream-bound per-device handle with other native MIOpen ops.
void with_miopen_handle(int device, const std::function<void(miopenHandle_t)>& launch);

// Query all three directions before admitting a differentiable convolution.
// x, w, y use packed NCHW or NCDHW layout. Spatial parameters follow the
// tensor's spatial axis order. Each direction uses a workspace-capped plan.
bool miopen_training_available(const NanoVector& x, const NanoVector& w,
    const NanoVector& y, NanoString dtype, int device,
    const NanoVector& stride, const NanoVector& padding, const NanoVector& dilation, int groups=1);

// x, w and y always describe the original forward convolution. The selected
// direction identifies which of the three buffers is the output.
bool try_miopen_conv(Var* x, Var* weight, Var* y, MiopenDirection direction,
    const NanoVector& stride, const NanoVector& padding, const NanoVector& dilation, int groups=1);

// An explicitly non-differentiable call needs a bounded plan for just its
// execution direction (forward for grouped inference, backward-data for transpose).
bool miopen_direction_available(MiopenDirection direction, const NanoVector& x, const NanoVector& w,
    const NanoVector& y, NanoString dtype, int device, const NanoVector& stride,
    const NanoVector& padding, const NanoVector& dilation, int groups);

bool try_miopen_conv_inference(Var* x, Var* weight, Var* y,
    const NanoVector& stride, const NanoVector& padding, const NanoVector& dilation);

#else
// An optional library caller can ask the same question in a hipBLAS-only
// build. It receives no plan and can continue with its native HIP kernel.
static inline bool miopen_direction_available(MiopenDirection, const NanoVector&,
    const NanoVector&, const NanoVector&, NanoString, int, const NanoVector&,
    const NanoVector&, const NanoVector&, int) { return false; }

static inline bool miopen_training_available(const NanoVector&, const NanoVector&,
    const NanoVector&, NanoString, int, const NanoVector&, const NanoVector&,
    const NanoVector&, int=1) { return false; }

static inline bool try_miopen_conv(Var*, Var*, Var*, MiopenDirection,
    const NanoVector&, const NanoVector&, const NanoVector&, int=1) { return false; }

static inline bool try_miopen_conv_inference(Var*, Var*, Var*, const NanoVector&,
    const NanoVector&, const NanoVector&) { return false; }
#endif

} // namespace jittor
