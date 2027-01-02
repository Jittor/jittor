// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"

namespace jittor {

// Shared prepared-code token for eager rotate_half so both eager cat and
// backend rotary fusion recognize the same op without duplicating source.
const string& rotate_half_code_token();

} // namespace jittor
