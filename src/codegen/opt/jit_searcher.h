// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"

namespace jittor {

DECLARE_FLAG(int, jit_search_kernel);
DECLARE_FLAG(int, jit_search_timeout);
DECLARE_FLAG(int, jit_search_max_candidates);

struct Searcher {
    OpCompiler* oc;
    int64_t timeout, best_time;
    loop_options_t best_choices;
    
    Searcher(OpCompiler* oc);
    void reset();
    int64_t get_time_of_current_choices();
    // Returns true when a measured choice was installed in the op and its key.
    bool search(const loop_option_candidates_t& candidates);
};

}