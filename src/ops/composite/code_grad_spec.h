// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"

namespace jittor {

typedef unordered_map<string, double> DataMap;

inline uint64 code_grad_full_mask(size_t count) {
    return count >= 64 ? ~uint64(0) : ((uint64(1) << count) - 1);
}

struct CodeGradSpec {
    bool enabled = false;
    int output_index = 0;
    int aux_output_index = -1;
    int input_count = 0;
    bool has_aux_passthrough_mask = false;
    uint64 aux_only_passthrough_mask = 0;
    bool has_custom_masks = false;
    uint64 read_inputs_mask = ~uint64(0);
    uint64 read_outputs_mask = ~uint64(0);
    bool share_out0_to_in1 = false;
    bool normalize_douts = false;
    int inplace_out0_from_pout = -1;
};

// Parse and validate multi_grad_* control keys from a CodeOp DataMap.
// When `multi_grad` is absent or 0, returns a default disabled spec.
EXTERN_LIB CodeGradSpec parse_code_grad_spec(
    const DataMap& d, size_t n_in, size_t n_out);

// Erase all multi_grad_* control keys from a DataMap before forwarding it
// to a generated backward CodeOp.
EXTERN_LIB void strip_code_grad_control_keys(DataMap& d);

} // namespace jittor
