// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "bindings/pyjt/py_obj_holder.h"
#include "core/common.h"
#include "type/nano_string.h"
#include "ops/composite/array_op.h"

namespace jittor {

// ABI-stable prefix shared by NumPy 1.x and 2.x PyArray_Descr.
// Fields after `type_num` (`flags`, `elsize`, `alignment`, ...) moved in
// NumPy 2.0 and must not be added or read through this proxy struct.
struct PyArrayDescr_Proxy {
    PyObject_HEAD
    PyObject* typeobj;
    char kind;
    char type;
    char byteorder;
    char _former_flags;
    int type_num;
};

struct PyArray_Proxy {
    PyObject_HEAD
    char* data;
    int nd;
    Py_ssize_t* dimensions;
    Py_ssize_t* strides;
    PyObject *base;
    PyArrayDescr_Proxy *descr;
    int flags;
};

enum NPY_TYPES {    
    NPY_BOOL=0,
    NPY_BYTE, NPY_UBYTE,
    NPY_SHORT, NPY_USHORT,
    NPY_INT, NPY_UINT,
    NPY_LONG, NPY_ULONG,
    NPY_LONGLONG, NPY_ULONGLONG,
    NPY_FLOAT, NPY_DOUBLE, NPY_LONGDOUBLE,
    NPY_CFLOAT, NPY_CDOUBLE, NPY_CLONGDOUBLE,
    NPY_OBJECT=17,
    NPY_HALF=23,
    NPY_END=24,
};

EXTERN_LIB NanoString npy2ns[];
EXTERN_LIB NPY_TYPES ns2npy[];

#define NPY_ARRAY_C_CONTIGUOUS    0x0001
#define NPY_ARRAY_ALIGNED         0x0100
#define NPY_ARRAY_WRITEABLE       0x0400

inline bool is_native_byteorder(char byteorder) {
    if (byteorder == '=' || byteorder == '|')
        return true;
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    return byteorder == '>';
#else
    return byteorder == '<';
#endif
}

// C-contiguous AND native byteorder so raw memory copy / aliasing is valid.
inline bool is_c_style(PyArray_Proxy* obj) {
    return (obj->flags & NPY_ARRAY_C_CONTIGUOUS) &&
           is_native_byteorder(obj->descr->byteorder);
}
inline NanoString get_type_str(PyArray_Proxy* obj) {
    int type_num = obj->descr->type_num;
    NanoString type = ns_void;
    if (type_num >= 0 && type_num < NPY_END)
        type = npy2ns[type_num];
    USER_CHECK(type != ns_void) << "Numpy type not support, type_num:"
        << type_num << " type_char:" << obj->descr->type;
    return type;
}

inline int get_typenum(NanoString ns) {
    return ns2npy[ns.index()];
}

typedef Py_intptr_t npy_intp;

EXTERN_LIB unordered_map<string, int> np_typenum_map;

EXTERN_LIB void** PyArray_API;
EXTERN_LIB PyTypeObject *PyArray_Type;
EXTERN_LIB PyTypeObject *PyBoolArrType_Type;
EXTERN_LIB PyTypeObject *PyNumberArrType_Type;
EXTERN_LIB PyTypeObject *PyArrayDescr_Type;
EXTERN_LIB PyObject* (*PyArray_New)(PyTypeObject *, int, npy_intp const *, int, npy_intp const *, void *, int, int, PyObject *);
EXTERN_LIB PyObject* (*PyArray_FromAny)(PyObject *, PyArrayDescr_Proxy *, int, int, int, PyObject *);
EXTERN_LIB unsigned int (*PyArray_GetNDArrayCFeatureVersion)();
EXTERN_LIB int (*PyArray_SetBaseObject)(PyObject *arr, PyObject *obj);
EXTERN_LIB PyObject* (*PyArray_NewCopy)(PyObject *, int);
EXTERN_LIB int (*PyArray_CopyInto)(PyObject *, PyObject *);

#define PyArray_Copy(obj) PyArray_NewCopy(obj, 0)

#define NPY_ARRAY_BEHAVED      (NPY_ARRAY_ALIGNED | \
                                NPY_ARRAY_WRITEABLE)

#define NPY_ARRAY_CARRAY       (NPY_ARRAY_C_CONTIGUOUS | \
                                NPY_ARRAY_BEHAVED)

#define PyArray_SimpleNew(nd, dims, typenum) \
        PyArray_New(PyArray_Type, nd, dims, typenum, NULL, NULL, 0, 0, NULL)

#define PyArray_FROM_O(m) PyArray_FromAny(m, NULL, 0, 0, 0, NULL)

// NOTE: do NOT read arr->descr->elsize here. numpy 2.0 reorganized
// PyArray_Descr and moved `elsize` out of the legacy struct layout that
// PyArrayDescr_Proxy mirrors, so `arr->descr->elsize` reads 0 on numpy>=2,
// which silently yields size==0 (memcpy copies nothing -> garbage data).
// Derive the item size from the (ABI-stable) type_num instead.
inline int64 PyArray_Size(PyArray_Proxy* arr) {
    int64 size = 1;
    for (int i=0; i<arr->nd; i++)
        size *= arr->dimensions[i];
    size *= get_type_str(arr).dsize();
    return size;
}

// Staging storage for turning one Python scalar into a 1-element array.
// It used to be a single process-wide instance; every scalar conversion
// returned *its address*, so the value only survived until the next scalar
// went through -- and a python callback running inside `sync()` (numpy_code,
// fetch) is enough to make that happen mid-call.  Each conversion now owns
// its own storage.
union tmp_data_t {
    int32 i32;
    int64 i64;
    float32 f32;
    int8 i8;
    // complex64 is a (real, imag) float32 pair; see type/complex_compute.h.
    float32 c64[2];
    // complex128 is a (real, imag) float64 pair.
    float64 c128[2];
};

void numpy_init();

} // jittor
