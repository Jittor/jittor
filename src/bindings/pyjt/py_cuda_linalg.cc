// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_cuda_linalg.h"
#include "runtime/cuda_fast_ops.h"

namespace jittor {

void cuda_eager_set_lib_path(int kind, const string& path) {
#if defined(IS_CUDA) && !defined(IS_COREX)
    cuda_fast_set_lib_path(kind, path.c_str());
#else
    (void)kind;
    (void)path;
#endif
}

} // namespace jittor
