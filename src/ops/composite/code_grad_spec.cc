// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "ops/composite/code_grad_spec.h"
#include <cmath>

namespace jittor {

namespace {

constexpr const char* kCodeGradControlKeys[] = {
    "multi_grad",
    "multi_grad_output",
    "multi_grad_aux_output",
    "multi_grad_aux_only_passthrough_mask",
    "multi_grad_input_count",
    "multi_grad_read_inputs_mask",
    "multi_grad_read_outputs_mask",
    "multi_grad_share_out0_to_in1",
    "multi_grad_normalize_douts",
    "multi_grad_inplace_out0_from_pout",
};

} // namespace

CodeGradSpec parse_code_grad_spec(const DataMap& d, size_t n_in, size_t n_out) {
    CodeGradSpec spec;
    const uint64 all_in = code_grad_full_mask(n_in);
    const uint64 all_out = code_grad_full_mask(n_out);
    spec.read_inputs_mask = all_in;
    spec.read_outputs_mask = all_out;

    auto it_mg = d.find("multi_grad");
    if (it_mg == d.end() || it_mg->second == 0.0) {
        return spec;
    }
    spec.enabled = true;

    spec.output_index = 0;
    auto it_out_idx = d.find("multi_grad_output");
    if (it_out_idx != d.end()) {
        USER_CHECK(std::isfinite(it_out_idx->second)
                   && std::floor(it_out_idx->second) == it_out_idx->second
                   && it_out_idx->second >= 0.0
                   && it_out_idx->second < static_cast<double>(n_out))
            << "multi_grad_output must be a valid integer output index";
        spec.output_index = static_cast<int>(it_out_idx->second);
    }
    USER_CHECKop(spec.output_index, >=, 0);
    USER_CHECKop(spec.output_index, <, n_out);

    spec.aux_output_index = -1;
    auto it_aux = d.find("multi_grad_aux_output");
    if (it_aux != d.end()) {
        USER_CHECK(std::isfinite(it_aux->second)
                   && std::floor(it_aux->second) == it_aux->second
                   && it_aux->second >= 0.0
                   && it_aux->second < static_cast<double>(n_out)
                   && static_cast<int>(it_aux->second) != spec.output_index)
            << "multi_grad_aux_output must be a valid distinct integer output index";
        spec.aux_output_index = static_cast<int>(it_aux->second);
    }

    spec.input_count = static_cast<int>(n_in);
    auto it_in_cnt = d.find("multi_grad_input_count");
    if (it_in_cnt != d.end()) {
        USER_CHECK(std::isfinite(it_in_cnt->second)
                   && std::floor(it_in_cnt->second) == it_in_cnt->second
                   && it_in_cnt->second > 0.0
                   && it_in_cnt->second <= static_cast<double>(n_in))
            << "multi_grad_input_count must be an integer within the input list";
        spec.input_count = static_cast<int>(it_in_cnt->second);
    }
    USER_CHECKop(spec.input_count, >, 0);
    USER_CHECKop(spec.input_count, <=, n_in);

    auto it_pt = d.find("multi_grad_aux_only_passthrough_mask");
    if (it_pt != d.end()) {
        USER_CHECK(std::isfinite(it_pt->second)
                   && std::floor(it_pt->second) == it_pt->second
                   && it_pt->second >= 0.0
                   && it_pt->second <= static_cast<double>(uint64(1) << 53)
                   && spec.input_count <= 53)
            << "multi_grad_aux_only_passthrough_mask must be a non-negative integer bitmask";
        spec.has_aux_passthrough_mask = true;
        spec.aux_only_passthrough_mask = static_cast<uint64>(it_pt->second);
    }

    auto it_in = d.find("multi_grad_read_inputs_mask");
    if (it_in != d.end()) {
        USER_CHECK(std::isfinite(it_in->second)
                   && std::floor(it_in->second) == it_in->second
                   && it_in->second >= 0.0
                   && it_in->second <= static_cast<double>(uint64(1) << 53)
                   && n_in <= 53)
            << "multi_grad_read_inputs_mask must be a non-negative integer bitmask";
        spec.read_inputs_mask = static_cast<uint64>(it_in->second) & all_in;
        spec.has_custom_masks = true;
    }

    auto it_out = d.find("multi_grad_read_outputs_mask");
    if (it_out != d.end()) {
        USER_CHECK(std::isfinite(it_out->second)
                   && std::floor(it_out->second) == it_out->second
                   && it_out->second >= 0.0
                   && it_out->second <= static_cast<double>(uint64(1) << 53)
                   && n_out <= 53)
            << "multi_grad_read_outputs_mask must be a non-negative integer bitmask";
        spec.read_outputs_mask = static_cast<uint64>(it_out->second) & all_out;
        spec.has_custom_masks = true;
    }

    auto it_share = d.find("multi_grad_share_out0_to_in1");
    if (it_share != d.end() && it_share->second != 0.0) {
        spec.share_out0_to_in1 = true;
    }

    auto it_norm = d.find("multi_grad_normalize_douts");
    if (it_norm != d.end() && it_norm->second != 0.0) {
        spec.normalize_douts = true;
    }

    auto it_inplace = d.find("multi_grad_inplace_out0_from_pout");
    if (it_inplace != d.end()) {
        if (std::isfinite(it_inplace->second)
                && std::floor(it_inplace->second) == it_inplace->second
                && it_inplace->second >= 0.0
                && it_inplace->second < static_cast<double>(n_out)) {
            spec.inplace_out0_from_pout = static_cast<int>(it_inplace->second);
        }
    }

    return spec;
}

void strip_code_grad_control_keys(DataMap& d) {
    for (const char* key : kCodeGradControlKeys) {
        d.erase(key);
    }
}

} // namespace jittor
