// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"

namespace jittor {

// Register optional wheel-shipped CUDA library path for lazy dlopen
// (kind: 0=cublas, 1=cudnn, 2=cusolver).
// @pyjt(_cuda_eager_set_lib_path)
void cuda_eager_set_lib_path(int kind, const string& path);

} // namespace jittor
