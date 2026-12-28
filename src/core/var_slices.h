// ***************************************************************
// Copyright (c) 2023 Jittor.  All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "type/nano_vector.h"
#include "core/var.h"

namespace jittor {

struct Slice;

union VarSlice {
    Slice slice;
    Var* var;
    int64 i;
    // Storage offsets are nonnegative, in-range tensor indices generated
    // from checked view geometry. They obey the normal tensor index ABI.
    static constexpr int storage_offsets_mask = -6;
    inline bool is_storage_offsets() const { return slice.mask == storage_offsets_mask; }
    inline bool is_var() const { return slice.mask == -1 || is_storage_offsets(); }
    inline bool is_ellipsis() const { return slice.mask == -2; }
    inline bool is_none() const { return slice.mask == -3; }
    inline bool is_int() const { return slice.mask == -4; }
    inline bool is_str() const { return slice.mask == -5; }
    inline bool is_slice() const { return slice.mask >= 0; }
    inline void set_var(Var* v) { slice.mask = -1; var = v; }
    inline void set_storage_offsets(Var* v) { slice.mask = storage_offsets_mask; var = v; }
    inline void set_ellipsis() { slice.mask = -2; }
    inline void set_none() { slice.mask = -3; }
    inline void set_int(int64 v) { slice.mask = -4; i = v; }
    inline void set_str(const string& s) {
        slice.mask = -5;
        USER_CHECK(s.size() < 16) << "String slice too long" << s;
        auto v = (int64*)s.c_str();
        slice.start = v[0];
        slice.stop = v[1];
        slice.step = s.size();
    }
    inline char* get_str() {return (char*)this;}
};

struct VarSlices  {
    VarSlice* slices;
    int n;
    inline VarSlices() : slices(nullptr), n(0) {}
    inline VarSlices(int n) : slices(n ? new VarSlice[n] : nullptr), n(n) {}
    inline ~VarSlices() {if (slices) delete[] slices;}
    inline VarSlices(VarSlices&& other) : slices(other.slices), n(other.n) {
        other.slices = nullptr;
        other.n = 0;
    }
    inline VarSlices(const VarSlices& other, bool negtive_set_none=false)
        : slices(other.n ? new VarSlice[other.n] : nullptr), n(other.n) {
        for (int i=0; i<n; i++) {
            slices[i] = other.slices[i];
            if (negtive_set_none &&
                slices[i].is_slice() &&
                slices[i].slice.step < 0) {
                if (slices[i].slice.start == -1 &&
                    slices[i].slice.stop == -1 &&
                    (slices[i].slice.mask & 3) == 0) {
                    slices[i].slice = Slice{0, 0, 1, 0};
                } else if (slices[i].slice.stop < 0) {
                    slices[i].slice.mask |= 2;
                }
            }
        }
    }
    inline void operator=(VarSlices&& other) {
        if (slices) delete[] slices;
        n = other.n;
        slices = other.slices;
        other.slices = nullptr;
    }
    inline void operator=(const VarSlices& other) {
        if (this == &other) return;
        if (slices) delete[] slices;
        slices = other.n ? new VarSlice[other.n] : nullptr;
        n = other.n;
        for (int i=0; i<n; i++)
            slices[i] = other.slices[i];
    }
};

std::ostream& operator<<(std::ostream& os, const VarSlices& vs);
std::ostream& operator<<(std::ostream& os, const VarSlice& s);
std::ostream& operator<<(std::ostream& os, const Slice& s);

inline void adapt_index_storage(VarSlices& slices, vector<VarPtr>& owners) {
    for (int i=0; i<slices.n; ++i) {
        auto& slice = slices.slices[i];
        if (!slice.is_var() || slice.var->is_contiguous()) continue;
        owners.emplace_back(contiguous_storage(slice.var));
        slice.var = owners.back().ptr;
    }
}

// @pyjt(_print_var_slice)
inline void _print_var_slice(VarSlices&& vs) {
    LOGi << vs;
}

} // jittor
