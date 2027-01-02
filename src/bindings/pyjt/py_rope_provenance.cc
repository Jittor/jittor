// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_rope_provenance.h"
#include "ops/backend_dispatch.h"
#include "ops/binary_op.h"
#include "ops/composite/rope_code_token.h"

namespace jittor {
using namespace compat_fast_detail;

namespace {

PyObject* rocm_rope_checks = nullptr;

inline bool rope_check_u64_item(PyObject* item, uint64 expected) {
    if (!PyLong_CheckExact(item)) return false;
    unsigned long long val = PyLong_AsUnsignedLongLong(item);
    if (val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    return static_cast<uint64>(val) == expected;
}

bool check_rotate_half_stamp_4(PyObject* rot_obj, PyObject* src_obj, Var* rot_v, Var* src_v,
                               bool& has_stamp_out) {
    has_stamp_out = false;
    PyObject* k_stamp = k_rotate_half_stamp();
    PyObject* raw_st = (rot_obj && k_stamp) ? arithmetic_offer(rot_obj, k_stamp) : nullptr;
    if (!raw_st) return true;
    has_stamp_out = true;
    if (!src_obj || !PyTuple_CheckExact(raw_st) || PyTuple_GET_SIZE(raw_st) != 4)
        return false;
    auto* rot_h = GET_RAW_PTR(VarHolder, rot_obj);
    auto* src_h = GET_RAW_PTR(VarHolder, src_obj);
    return rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 0), reinterpret_cast<uintptr_t>(rot_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 1), rot_h->autograd_version())
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 2), reinterpret_cast<uintptr_t>(src_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 3), src_h->autograd_version());
}

bool check_rope_sin_stamp_8(PyObject* sin_term_obj, PyObject* src_obj, PyObject* sin_obj,
                            Var* st_v, Var* src_v, Var* sin_v, Var* rot_in,
                            bool require_stamp, bool& has_stamp_out) {
    has_stamp_out = false;
    PyObject* k_stamp = k_rope_sin_stamp();
    PyObject* raw_st = (sin_term_obj && k_stamp) ? arithmetic_offer(sin_term_obj, k_stamp) : nullptr;
    if (!raw_st) return !require_stamp;
    has_stamp_out = true;
    if (!PyTuple_CheckExact(raw_st) || PyTuple_GET_SIZE(raw_st) != 8)
        return false;
    auto* st_h = GET_RAW_PTR(VarHolder, sin_term_obj);
    auto* src_h = GET_RAW_PTR(VarHolder, src_obj);
    auto* sin_h = GET_RAW_PTR(VarHolder, sin_obj);
    const uint64 rot_ver = rot_in->autograd_alias ? *rot_in->autograd_alias->version : 0;
    return rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 0), reinterpret_cast<uintptr_t>(st_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 1), st_h->autograd_version())
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 2), reinterpret_cast<uintptr_t>(src_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 3), src_h->autograd_version())
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 4), reinterpret_cast<uintptr_t>(sin_v))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 5), sin_h->autograd_version())
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 6), reinterpret_cast<uintptr_t>(rot_in))
        && rope_check_u64_item(PyTuple_GET_ITEM(raw_st, 7), rot_ver);
}

bool invoke_concat_ok_callback(PyObject* concat_ok_cb, PyObject* rot_obj,
                               Var* rot_v, PyObject* src_obj) {
    if (!concat_ok_cb || concat_ok_cb == Py_None || !src_obj) return false;
    PyObjHolder rot_tmp;
    PyObject* rot_arg = rot_obj;
    if (!rot_arg) {
        PyTensorFrontendScope scope(src_obj);
        rot_tmp.assign(to_py_object<VarHolder*>(new VarHolder(rot_v)));
        if (!rot_tmp.obj) return false;
        rot_arg = rot_tmp.obj;
    }
    PyObjHolder pair(PyTuple_Pack(2, rot_arg, src_obj));
    if (!pair.obj) return false;
    Py_INCREF(concat_ok_cb);
    PyObjHolder cb_hold(concat_ok_cb);
    PyObjHolder res(PyObject_CallFunctionObjArgs(cb_hold.obj, pair.obj, nullptr));
    return res.obj && PyObject_IsTrue(res.obj) > 0;
}

bool verify_opaque_rotate_owner(PyObject* concat_ok_cb, PyObject* rot_obj, PyObject* src_obj,
                                Var* rot_v, Var* src_v, Op* rot_op, bool require_stamp) {
    if (concat_ok_cb && concat_ok_cb != Py_None) {
        VarPtr rot_pin(rot_v);
        VarPtr src_pin(src_v);
        if (!invoke_concat_ok_callback(concat_ok_cb, rot_obj, rot_v, src_obj))
            return false;
        if (rot_obj && GET_RAW_PTR(VarHolder, rot_obj)->var != rot_v) return false;
        if (src_obj && GET_RAW_PTR(VarHolder, src_obj)->var != src_v) return false;
        bool has_st2 = false;
        return !rot_v->is_finished() && rot_v->input() == rot_op
            && rot_v->shape == src_v->shape
            && check_rotate_half_stamp_4(rot_obj, src_obj, rot_v, src_v, has_st2)
            && (!require_stamp || has_st2);
    }
    if (accelerator_backend_id() == BackendId::Rocm)
        return rocm_rope_owners_match();
    return !kernel_op_registered("tensor.concat");
}

} // namespace

PyObject* k_rotate_half_src() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rotate_half_src");
    return k;
}
PyObject* k_rotate_half_stamp() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rotate_half_stamp");
    return k;
}
PyObject* k_rotate_half_no_grad() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rotate_half_no_grad");
    return k;
}
PyObject* k_rope_sin() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rope_sin");
    return k;
}
PyObject* k_rope_sin_stamp() {
    static PyObject* k = PyUnicode_InternFromString("_jt_rope_sin_stamp");
    return k;
}

void set_rocm_rope_checks(PyObject* checks) {
    Py_XINCREF(checks);
    Py_XDECREF(rocm_rope_checks);
    rocm_rope_checks = checks;
}

bool rocm_rope_owners_match() {
    return owners_match(rocm_rope_checks);
}

bool set_rotate_half_tags(PyObject* rotated_obj, PyObject* source_obj, bool mark_no_grad) {
    PyObject* k_src = k_rotate_half_src();
    PyObject* k_stamp = k_rotate_half_stamp();
    if (!k_src || !k_stamp) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
        return false;
    }
    if (PyObject_SetAttr(rotated_obj, k_src, source_obj) < 0) return false;
    auto* rot_h = GET_RAW_PTR(VarHolder, rotated_obj);
    auto* src_h = GET_RAW_PTR(VarHolder, source_obj);
    PyObjHolder stamp(Py_BuildValue(
        "(KKKK)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(rot_h->var)),
        static_cast<unsigned long long>(rot_h->autograd_version()),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(src_h->var)),
        static_cast<unsigned long long>(src_h->autograd_version())));
    if (!stamp.obj || PyObject_SetAttr(rotated_obj, k_stamp, stamp.obj) < 0) return false;
    if (mark_no_grad) {
        PyObject* k_ng = k_rotate_half_no_grad();
        if (!k_ng) {
            if (!PyErr_Occurred()) PyErr_NoMemory();
            return false;
        }
        if (PyObject_SetAttr(rotated_obj, k_ng, Py_True) < 0) return false;
    }
    return true;
}

bool set_rope_sin_tags(PyObject* result_obj, PyObject* src_obj,
                       PyObject* sin_obj, PyObject* rot_obj) {
    PyObject* k_sin = k_rope_sin();
    PyObject* k_stamp = k_rope_sin_stamp();
    if (!k_sin || !k_stamp) {
        if (!PyErr_Occurred()) PyErr_NoMemory();
        return false;
    }
    PyObjHolder offer(PyTuple_Pack(2, src_obj, sin_obj));
    if (!offer.obj || PyObject_SetAttr(result_obj, k_sin, offer.obj) < 0) return false;
    auto* res_h = GET_RAW_PTR(VarHolder, result_obj);
    auto* src_h = GET_RAW_PTR(VarHolder, src_obj);
    auto* sin_h = GET_RAW_PTR(VarHolder, sin_obj);
    auto* rot_h = GET_RAW_PTR(VarHolder, rot_obj);
    PyObjHolder stamp(Py_BuildValue(
        "(KKKKKKKK)",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(res_h->var)),
        static_cast<unsigned long long>(res_h->autograd_version()),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(src_h->var)),
        static_cast<unsigned long long>(src_h->autograd_version()),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(sin_h->var)),
        static_cast<unsigned long long>(sin_h->autograd_version()),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(rot_h->var)),
        static_cast<unsigned long long>(rot_h->autograd_version())));
    return stamp.obj && PyObject_SetAttr(result_obj, k_stamp, stamp.obj) >= 0;
}

bool validate_rotate_half_producer(Var* rot_v, Var* src_v, PyObject* rot_obj,
                                   PyObject* src_obj, bool require_stamp_for_opaque,
                                   bool allow_python_opaque_producers,
                                   PyObject* concat_ok_cb) {
    if (!rot_v || !src_v || rot_v->is_finished() || rot_v->shape != src_v->shape)
        return false;
    Op* rot_op = rot_v->input();
    if (!rot_op) return false;
    bool has_stamp = false;
    if (!check_rotate_half_stamp_4(rot_obj, src_obj, rot_v, src_v, has_stamp))
        return false;
    if (validate_rotate_half_concat_op(rot_op, rot_v, src_v))
        return true;
    if (rot_op->is_op(op_ids::code())) {
        if (require_stamp_for_opaque && !has_stamp) return false;
        auto* code_op = static_cast<CodeOp*>(rot_op);
        if (code_op->prepared_cuda_source != &rotate_half_code_token()
                || !concat_selector_unchanged() || rot_op->_inputs.size() != 1
                || rot_op->input(0) != src_v)
            return false;
        return verify_opaque_rotate_owner(concat_ok_cb, rot_obj, src_obj,
                                          rot_v, src_v, rot_op, require_stamp_for_opaque);
    }
    if (allow_python_opaque_producers) {
        static const OpId setitem_id = has_op("setitem") ? get_op_id("setitem") : OpId{};
        static const OpId ternary_id = has_op("ternary") ? get_op_id("ternary") : OpId{};
        const bool is_setitem_cat = has_op("setitem") && rot_op->is_op(setitem_id);
        const bool is_ternary_cat = has_op("ternary") && rot_op->is_op(ternary_id);
        if (is_setitem_cat || is_ternary_cat) {
            if ((require_stamp_for_opaque && !has_stamp) || !concat_selector_unchanged())
                return false;
            if (is_setitem_cat ? !validate_setitem_rotate_half(rot_op, src_v)
                               : !validate_ternary_rotate_half(rot_op, src_v))
                return false;
            return verify_opaque_rotate_owner(concat_ok_cb, rot_obj, src_obj,
                                              rot_v, src_v, rot_op, require_stamp_for_opaque);
        }
    }
    return false;
}

bool validate_rope_sin_term(PyObject* sin_term_obj, PyObject* src_obj, PyObject* sin_obj,
                            bool require_stamp, bool allow_python_opaque_producers,
                            PyObject* concat_ok_cb) {
    if (!is_var(sin_term_obj) || !is_var(src_obj) || !is_var(sin_obj))
        return false;
    Var* st_v = GET_RAW_PTR(VarHolder, sin_term_obj)->var;
    Var* src_v = GET_RAW_PTR(VarHolder, src_obj)->var;
    Var* sin_v = GET_RAW_PTR(VarHolder, sin_obj)->var;
    if (!st_v || !src_v || !sin_v || st_v->is_finished() || st_v->shape != src_v->shape)
        return false;
    Op* st_mul = st_v->input();
    if (!st_mul || !st_mul->is_op(op_ids::binary()) || st_mul->ns != ns_multiply
            || st_mul->inputs().size() < 2)
        return false;
    Var* st_l = rope_strip_broadcast(st_mul->input(0));
    Var* st_r = rope_strip_broadcast(st_mul->input(1));
    Var* rot_in = rope_var_matches_sin(st_l, sin_v, st_v->shape) ? st_r
        : (rope_var_matches_sin(st_r, sin_v, st_v->shape) ? st_l : nullptr);
    if (!rot_in || rot_in->is_finished() || rot_in->shape != src_v->shape)
        return false;
    bool has_sin_stamp = false;
    if (!check_rope_sin_stamp_8(sin_term_obj, src_obj, sin_obj,
                                st_v, src_v, sin_v, rot_in, require_stamp, has_sin_stamp))
        return false;
    const bool has_cb = (concat_ok_cb && concat_ok_cb != Py_None);
    VarPtr st_pin = has_cb ? VarPtr(st_v) : VarPtr();
    VarPtr src_pin = has_cb ? VarPtr(src_v) : VarPtr();
    VarPtr sin_pin = has_cb ? VarPtr(sin_v) : VarPtr();
    VarPtr rot_pin = has_cb ? VarPtr(rot_in) : VarPtr();
    if (!validate_rotate_half_producer(
            rot_in, src_v, nullptr, src_obj,
            /*require_stamp_for_opaque=*/!has_sin_stamp,
            allow_python_opaque_producers, concat_ok_cb))
        return false;
    if (has_cb) {
        if (GET_RAW_PTR(VarHolder, sin_term_obj)->var != st_v
                || GET_RAW_PTR(VarHolder, src_obj)->var != src_v
                || GET_RAW_PTR(VarHolder, sin_obj)->var != sin_v
                || st_v->is_finished() || st_v->input() != st_mul)
            return false;
        bool has_st2 = false;
        if (!check_rope_sin_stamp_8(sin_term_obj, src_obj, sin_obj,
                                    st_v, src_v, sin_v, rot_in, require_stamp, has_st2))
            return false;
    }
    return true;
}

PyObject* try_tag_rotate_half_py(PyObject* result, PyObject* negative, PyObject* positive, int64 dim) {
    if ((dim != -1 && dim != 3)
            || !is_var(result) || !is_var(negative) || !is_var(positive))
        Py_RETURN_FALSE;
    try {
        GraphEntryScope entry{true};
        Var* res_v = GET_RAW_PTR(VarHolder, result)->var;
        Var* neg_v = GET_RAW_PTR(VarHolder, negative)->var;
        Var* pos_v = GET_RAW_PTR(VarHolder, positive)->var;
        if (!res_v || !neg_v || !pos_v || res_v->is_finished()
                || res_v->shape.size() != 4 || neg_v->shape.size() != 4 || pos_v->shape.size() != 4)
            Py_RETURN_FALSE;
        Op* res_op = res_v->input();
        if (!res_op) Py_RETURN_FALSE;
        static const OpId concat_id = has_op("concat") ? get_op_id("concat") : OpId{};
        static const OpId mapped_concat_id = has_op("mapped_concat") ? get_op_id("mapped_concat") : OpId{};
        static const OpId fast_cat2_id = has_op("fast_cat2") ? get_op_id("fast_cat2") : OpId{};
        static const OpId setitem_id = has_op("setitem") ? get_op_id("setitem") : OpId{};
        static const OpId ternary_id = has_op("ternary") ? get_op_id("ternary") : OpId{};
        const bool is_cat_op = (has_op("concat") && res_op->is_op(concat_id))
            || (has_op("mapped_concat") && res_op->is_op(mapped_concat_id))
            || (has_op("fast_cat2") && res_op->is_op(fast_cat2_id));
        const bool is_code_op = res_op->is_op(op_ids::code());
        const bool is_setitem_op = has_op("setitem") && res_op->is_op(setitem_id);
        const bool is_ternary_op = has_op("ternary") && res_op->is_op(ternary_id);
        if (!is_cat_op && !is_code_op && !is_setitem_op && !is_ternary_op) Py_RETURN_FALSE;
        if (res_v->dtype() != neg_v->dtype() || neg_v->dtype() != pos_v->dtype())
            Py_RETURN_FALSE;
        VarPtr src = matching_rotate_half_source_owned(neg_v, pos_v, 3);
        if (!src || src->shape != res_v->shape || src->dtype() != res_v->dtype())
            Py_RETURN_FALSE;
        if (is_cat_op) {
            if (res_op->_inputs.size() != 2) Py_RETURN_FALSE;
            Var* r0 = res_op->input(0);
            Var* r1 = res_op->input(1);
            if (!r0 || !r1) Py_RETURN_FALSE;
            const bool is_fast_cat2_neg = has_op("fast_cat2") && res_op->is_op(fast_cat2_id)
                && is_fast_cat2_neg_a_dim(res_op, 3);
            if (is_fast_cat2_neg) {
                VarPtr op_src = matching_rotate_half_slices_owned(r0, r1, 3);
                if (!op_src || op_src.ptr != src.ptr)
                    Py_RETURN_FALSE;
            } else if (r0 != neg_v || r1 != pos_v) {
                VarPtr op_src = matching_rotate_half_source_owned(r0, r1, 3);
                if (!op_src || op_src.ptr != src.ptr)
                    Py_RETURN_FALSE;
            }
        } else if (is_code_op) {
            auto* code_op = static_cast<CodeOp*>(res_op);
            if (code_op->prepared_cuda_source != &rotate_half_code_token()
                    || res_op->_inputs.size() != 1
                    || res_op->input(0) != src.ptr)
                Py_RETURN_FALSE;
        } else if (is_setitem_op) {
            if (!validate_setitem_rotate_half(res_op, src.ptr, neg_v, pos_v))
                Py_RETURN_FALSE;
        } else if (is_ternary_op) {
            if (!validate_ternary_rotate_half(res_op, src.ptr, neg_v, pos_v))
                Py_RETURN_FALSE;
        }
        const bool mark_no_grad = !src->is_stop_grad()
            && (res_v->is_stop_grad() || neg_v->is_stop_grad() || pos_v->is_stop_grad());
        PyObjHolder orig;
        {
            PyTensorFrontendScope scope(positive);
            orig.assign(to_py_object<VarHolder*>(new VarHolder(std::move(src))));
        }
        if (!orig.obj) return nullptr;
        if (!set_rotate_half_tags(result, orig.obj, mark_no_grad)) return nullptr;
        Py_RETURN_TRUE;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}

PyObject* try_tag_rope_sin_mul_py(PyObject* left, PyObject* right, PyObject* result,
                                  PyObject* concat_ok_cb) {
    if (!is_var(left) || !is_var(right) || !is_var(result))
        Py_RETURN_FALSE;
    try {
        GraphEntryScope entry{true};
        PyObject* k_src = k_rotate_half_src();
        if (!k_src) {
            if (!PyErr_Occurred()) PyErr_NoMemory();
            return nullptr;
        }
        auto try_side = [&](PyObject* rot_obj, PyObject* sin_obj) -> int {
            PyObject* raw_src = arithmetic_offer(rot_obj, k_src);
            if (!raw_src || !is_var(raw_src)) return 0;
            Py_INCREF(raw_src);
            PyObjHolder src_hold(raw_src);
            Var* rot_v = GET_RAW_PTR(VarHolder, rot_obj)->var;
            Var* src_v = GET_RAW_PTR(VarHolder, src_hold.obj)->var;
            Var* sin_v0 = GET_RAW_PTR(VarHolder, sin_obj)->var;
            Var* res_v0 = GET_RAW_PTR(VarHolder, result)->var;
            if (!rot_v || !src_v || !sin_v0 || !res_v0 || res_v0->is_finished()
                    || res_v0->shape != src_v->shape)
                return 0;
            VarPtr rot_pin(rot_v);
            VarPtr src_pin(src_v);
            VarPtr sin_pin(sin_v0);
            VarPtr res_pin(res_v0);
            if (!validate_rotate_half_producer(
                    rot_v, src_v, rot_obj, src_hold.obj,
                    /*require_stamp_for_opaque=*/true,
                    /*allow_python_opaque_producers=*/true,
                    concat_ok_cb)) {
                return PyErr_Occurred() ? -1 : 0;
            }
            bool had_stamp_before = false;
            Op* rot_op_before = rot_v->input();
            if (!check_rotate_half_stamp_4(rot_obj, src_hold.obj, rot_v, src_v, had_stamp_before))
                return 0;
            bool ran_bool = false;
            if (!runtime_flag_no_grad()) {
                PyObject* k_ng = k_rotate_half_no_grad();
                PyObject* rh_ng = k_ng ? arithmetic_offer(rot_obj, k_ng) : nullptr;
                if (rh_ng) {
                    ran_bool = true;
                    Py_INCREF(rh_ng);
                    const int truth = PyObject_IsTrue(rh_ng);
                    Py_DECREF(rh_ng);
                    if (truth < 0) return -1;
                    if (truth > 0) return 0;
                }
            }
            Var* rv = GET_RAW_PTR(VarHolder, rot_obj)->var;
            Var* sv = GET_RAW_PTR(VarHolder, src_hold.obj)->var;
            Var* fv = GET_RAW_PTR(VarHolder, sin_obj)->var;
            Var* ov = GET_RAW_PTR(VarHolder, result)->var;
            if (!rv || !sv || !fv || !ov
                    || rv != rot_v || sv != src_v || fv != sin_v0 || ov != res_v0
                    || rv->is_finished() || ov->is_finished()
                    || rv->input() != rot_op_before
                    || rv->shape != sv->shape || ov->shape != sv->shape)
                return 0;
            if (ran_bool) {
                if (arithmetic_offer(rot_obj, k_src) != src_hold.obj)
                    return 0;
                bool has_st_after = false;
                if (!check_rotate_half_stamp_4(rot_obj, src_hold.obj, rv, sv, has_st_after))
                    return 0;
                if (had_stamp_before && !has_st_after)
                    return 0;
            }
            Op* out_op = ov->input();
            if (!out_op || !out_op->is_op(op_ids::binary()) || out_op->ns != ns_multiply
                    || out_op->inputs().size() < 2)
                return 0;
            Var* mul_l = rope_strip_broadcast(out_op->input(0));
            Var* mul_r = rope_strip_broadcast(out_op->input(1));
            const bool operands_match =
                (mul_l == rv && rope_var_matches_sin(mul_r, fv, ov->shape))
                || (mul_r == rv && rope_var_matches_sin(mul_l, fv, ov->shape));
            if (!operands_match) return 0;
            if (!runtime_flag_no_grad()) {
                if ((!sv->is_stop_grad() && (rv->is_stop_grad() || ov->is_stop_grad()))
                        || (!fv->is_stop_grad() && ov->is_stop_grad()))
                    return 0;
            }
            if (!set_rope_sin_tags(result, src_hold.obj, sin_obj, rot_obj))
                return -1;
            return 1;
        };
        int r = try_side(left, right);
        if (r < 0) return nullptr;
        if (r > 0) Py_RETURN_TRUE;
        r = try_side(right, left);
        if (r < 0) return nullptr;
        if (r > 0) Py_RETURN_TRUE;
        Py_RETURN_FALSE;
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}

PyObject* try_neox_rope_operands_py(PyObject* cos_term, PyObject* sin_term,
                                    PyObject* concat_ok_cb) {
    if (!is_var(cos_term) || !is_var(sin_term))
        Py_RETURN_NONE;
    try {
        GraphEntryScope entry{true};
        PyObject* k_sin = k_rope_sin();
        if (!k_sin) {
            if (!PyErr_Occurred()) PyErr_NoMemory();
            return nullptr;
        }
        PyObject* raw_tag = arithmetic_offer(sin_term, k_sin);
        if (!raw_tag || !PyTuple_CheckExact(raw_tag) || PyTuple_GET_SIZE(raw_tag) != 2)
            Py_RETURN_NONE;
        PyObject* src_obj = PyTuple_GET_ITEM(raw_tag, 0);
        PyObject* sin_obj = PyTuple_GET_ITEM(raw_tag, 1);
        Py_INCREF(src_obj);
        PyObjHolder hold_src(src_obj);
        Py_INCREF(sin_obj);
        PyObjHolder hold_sin(sin_obj);
        if (!is_var(src_obj) || !is_var(sin_obj))
            Py_RETURN_NONE;
        Var* cos_v = GET_RAW_PTR(VarHolder, cos_term)->var;
        Var* src_v = GET_RAW_PTR(VarHolder, src_obj)->var;
        Var* sin_v0 = GET_RAW_PTR(VarHolder, sin_obj)->var;
        if (!cos_v || !src_v || !sin_v0 || cos_v->is_finished()
                || cos_v->shape != src_v->shape)
            Py_RETURN_NONE;
        VarPtr cos_pin(cos_v);
        VarPtr src_pin(src_v);
        VarPtr sin_pin(sin_v0);
        if (!validate_rope_sin_term(sin_term, src_obj, sin_obj,
                                    /*require_stamp=*/true,
                                    /*allow_python_opaque_producers=*/true,
                                    concat_ok_cb)) {
            if (PyErr_Occurred()) return nullptr;
            Py_RETURN_NONE;
        }
        Var* cv = GET_RAW_PTR(VarHolder, cos_term)->var;
        Var* sv = GET_RAW_PTR(VarHolder, src_obj)->var;
        Var* stv = GET_RAW_PTR(VarHolder, sin_term)->var;
        Var* sinv = GET_RAW_PTR(VarHolder, sin_obj)->var;
        if (!cv || !sv || !stv || !sinv
                || cv != cos_v || sv != src_v || sinv != sin_v0
                || cv->is_finished() || cv->shape != sv->shape)
            Py_RETURN_NONE;
        if (!runtime_flag_no_grad()) {
            if (!sv->is_stop_grad() && (cv->is_stop_grad() || stv->is_stop_grad()))
                Py_RETURN_NONE;
            if (!sinv->is_stop_grad() && stv->is_stop_grad())
                Py_RETURN_NONE;
        }
        PyObject* cos_tensor = neox_rope_cosine(cos_term, src_obj);
        if (!cos_tensor) return nullptr;
        PyObjHolder hold_cos(cos_tensor);
        if (cos_tensor == Py_None || !is_var(cos_tensor))
            Py_RETURN_NONE;
        if (!runtime_flag_no_grad()) {
            Var* ct_v = GET_RAW_PTR(VarHolder, cos_tensor)->var;
            Var* cv2 = GET_RAW_PTR(VarHolder, cos_term)->var;
            if (!ct_v || !cv2 || (!ct_v->is_stop_grad() && cv2->is_stop_grad()))
                Py_RETURN_NONE;
        }
        return PyTuple_Pack(3, src_obj, cos_tensor, sin_obj);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    }
}

} // namespace jittor
