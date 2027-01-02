// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

namespace jittor {
struct Op;
void exec_acl_tile_contraction(Op *op);
void exec_acl_tile_contraction_act_bwd(Op *op);
} // namespace jittor
