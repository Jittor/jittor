// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/common.h"
#include "core/op.h"
#include "core/var.h"

namespace jittor {

class ReindexOp;
class SetitemOp;

// Recursively fold a finished CPU or pending ArrayOp/UnaryOp/BinaryOp/view
// 1-element scalar expression without syncing or reading exported/foreign storage.
bool try_eval_host_const_scalar(Var* v, double& out, int depth = 0);

// Strip prefix-padding BroadcastToOp wrappers from a pending rotary operand.
Var* rope_strip_broadcast(Var* v);

// Check whether `v` aliases `sin_v` with matching broadcast strides onto `out_shape`.
bool rope_var_matches_sin(Var* v, Var* sin_v, const NanoVector& out_shape);

// Read a non-exported 1-element int32/int64 host scalar or 2-element int32 pair.
bool rope_read_int_scalar(Var* v, int64& out);
bool rope_read_int32_pair(Var* v, int32_t& a, int32_t& b);

// Validate SetitemOp / TernaryOp+ReindexOp / ConcatOp rotate_half graph producers.
bool validate_setitem_rotate_half(Op* rot_op, Var* src_v,
                                  Var* neg_v_opt = nullptr, Var* pos_v_opt = nullptr);
bool validate_ternary_rotate_half(Op* ternary_op, Var* src_v,
                                  Var* neg_v_opt = nullptr, Var* pos_v_opt = nullptr);
bool validate_rotate_half_concat_op(Op* rot_op, Var* rot_v, Var* src_v);

// Compute compatible strided-view strides matching ReshapeOp::infer_shape 1:1.
bool compute_strided_view_strides(const Var* var, const NanoVector& yshape,
                                  NanoVector& out_strides);

} // namespace jittor
