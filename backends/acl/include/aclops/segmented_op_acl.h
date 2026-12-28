// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <string>

namespace jittor {

struct Op;

std::string acl_segmented_unsupported_reason(Op *op);
void exec_acl_segmented(Op *op);

} // namespace jittor
