// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "bindings/pyjt/py_ring_buffer.h"
#include "bindings/pyjt/py_obj_holder.h"
#include "bindings/pyjt/py_converter.h"
#include "ops/composite/array_op.h"
#include "core/var_holder.h"
#include <limits>

namespace jittor {

// Ring storage contains bytes, never live NanoVectors (which may own a heap).
// Preserve the packed wire format's single reservation: splitting its words
// would change padding when the shape straddles the ring end.
static void push_shape(RingBuffer* rb, const NanoVector& shape, uint64& offset) {
    if (!shape.is_spilled()) {
        const int64 words[] = {shape.data, shape.offset};
        rb->push(sizeof(words), offset);
        std::memcpy(rb->get_ptr(sizeof(words), offset), words, sizeof(words));
    } else {
        rb->push_t<int64>(shape.size(), offset);
        for (int i=0; i<shape.size(); ++i)
            rb->push_t<int64>(shape[i], offset);
    }
}

static NanoVector pop_shape(RingBuffer* rb, bool spilled, uint64& offset) {
    NanoVector shape;
    if (spilled) {
        auto rank = rb->pop_t<int64>(offset);
        USER_CHECK(rank >= 0 && rank <= NanoVector::max_tensor_rank)
            << "Invalid ring tensor rank:" << rank;
        for (int i=0; i<rank; ++i) {
            auto dim = rb->pop_t<int64>(offset);
            USER_CHECK(dim >= 0) << "Invalid ring tensor dimension:" << dim;
            // A first value needing 64 bits is still packed. Set its local
            // words directly to avoid a shift by 64 in set_data.
            if (i == 0 && NanoVector::get_nbits(dim) == 64) {
                shape.data = dim;
                shape.offset = 1;
            } else
                shape.push_back(dim);
        }
    } else {
        int64 words[2];
        rb->pop(sizeof(words), offset);
        std::memcpy(words, rb->get_ptr(sizeof(words), offset), sizeof(words));
        auto data = (uint64)words[0], ends = (uint64)words[1];
        int rank = ends & ((1<<NanoVector::size_nbits)-1);
        // Reject the heap tag before touching what could be a sender pointer.
        USER_CHECK(rank <= NanoVector::packed_max_size)
            << "Invalid packed ring tensor rank:" << rank;
        int begin = 0;
        for (int i=0; i<rank; ++i) {
            int end = (ends >> (NanoVector::size_nbits+i*NanoVector::offset_nbits)) & 63;
            if (!end) end = 64;
            USER_CHECK(end > begin) << "Invalid packed ring tensor offsets";
            int width = end-begin;
            uint64 bits = data >> begin;
            if (width < 64) bits &= (uint64(1)<<width)-1;
            USER_CHECK(!(bits & (uint64(1)<<(width-1))))
                << "Invalid ring tensor dimension: negative";
            USER_CHECK(NanoVector::get_nbits((int64)bits) == width)
                << "Invalid packed ring tensor encoding";
            begin = end;
        }
        int used = NanoVector::size_nbits+rank*NanoVector::offset_nbits;
        USER_CHECK((used == 64 || !(ends >> used)) &&
                   (begin == 64 || !(data >> begin)))
            << "Invalid packed ring tensor encoding";
        // These are verified packed words in an owned local object. Avoid
        // rebuilding a 64-bit entry via NanoVector::set_data's width shift.
        shape.data = words[0];
        shape.offset = words[1];
    }
    return shape;
}

static int64 tensor_bytes(const NanoVector& shape, NanoString dtype) {
    USER_CHECK(shape.size() <= NanoVector::max_tensor_rank)
        << "Invalid ring tensor rank:" << shape.size();
    bool empty = false;
    for (int i=0; i<shape.size(); ++i) {
        USER_CHECK(shape[i] >= 0) << "Invalid ring tensor dimension:" << shape[i];
        empty |= shape[i] == 0;
    }
    // A zero anywhere makes the payload empty, even when earlier dimensions
    // would overflow a product. Still validate every dimension above.
    if (empty) return 0;
    int64 size = dtype.dsize();
    for (int i=0; i<shape.size(); ++i) {
        USER_CHECK(shape[i] <= std::numeric_limits<int64>::max()/size)
            << "Ring tensor byte size overflow";
        size *= shape[i];
    }
    return size;
}

static void push_py_object_pickle(RingBuffer* rb, PyObject* obj, uint64& __restrict__ offset) {
    PyObjHolder pickle(PyImport_ImportModule("pickle"));
    PyObjHolder dumps(PyObject_GetAttrString(pickle.obj, "dumps"));
    PyObjHolder proto(PyObject_GetAttrString(pickle.obj, "HIGHEST_PROTOCOL"));
    rb->push_t<uint8>(6, offset);
    PyObjHolder ret(PyObject_CallFunctionObjArgs(dumps.obj, obj, proto.obj, nullptr));
    obj = ret.obj;
    Py_ssize_t size;
    char* s;
    ASSERT(0 == PyBytes_AsStringAndSize(ret.obj, &s, &size));
    rb->push_t<int64>(size, offset);
    rb->push(size, offset);
    // LOGir << string(rb->get_ptr(size, offset), size);
    std::memcpy(rb->get_ptr(size, offset), s, size);
    return;
}

static PyObject* pop_py_object_pickle(RingBuffer* rb, uint64& __restrict__ offset) {
    PyObjHolder pickle(PyImport_ImportModule("pickle"));
    PyObjHolder loads(PyObject_GetAttrString(pickle.obj, "loads"));

    auto size = rb->pop_t<int64>(offset);
    rb->pop(size, offset);
    PyObjHolder s(PyBytes_FromStringAndSize(rb->get_ptr(size, offset), size));

    PyObjHolder ret(PyObject_CallFunctionObjArgs(loads.obj, s.obj, nullptr));
    return ret.release();
}


static void push_py_object(RingBuffer* rb, PyObject* obj, uint64& __restrict__ offset) {
    if (PyLong_CheckExact(obj)) {
        int64 x = PyLong_AsLongLong(obj);
        rb->push_t<uint8>(0, offset);
        rb->push_t<int64>(x, offset);
        return;
    }
    if (PyFloat_CheckExact(obj)) {
        float64 x = PyFloat_AS_DOUBLE(obj);
        rb->push_t<uint8>(1, offset);
        rb->push_t<float64>(x, offset);
        return;
    }
    if (PyUnicode_CheckExact(obj)) {
        Py_ssize_t size;
        const char* s = PyUnicode_AsUTF8AndSize(obj, &size);
        rb->push_t<uint8>(2, offset);
        rb->push_t<int64>(size, offset);
        rb->push(size, offset);
        std::memcpy(rb->get_ptr(size, offset), s, size);
        return;
    }
    if (PyList_CheckExact(obj) || PyTuple_CheckExact(obj)) {
        rb->push_t<uint8>(3, offset);
        auto size = Py_SIZE(obj);
        auto arr = PySequence_Fast_ITEMS(obj);
        rb->push_t<int64>(size, offset);
        for (int64 i=0; i<size; i++) {
            auto oi = arr[i];
            push_py_object(rb, oi, offset);
        }
        return;
    }
    if (PyDict_CheckExact(obj)) {
        rb->push_t<uint8>(4, offset);
        auto size = Py_SIZE(obj);
        rb->push_t<int64>(size, offset);
        PyObject *key, *value;
        Py_ssize_t pos = 0;
        while (PyDict_Next(obj, &pos, &key, &value)) {
            push_py_object(rb, key, offset);
            push_py_object(rb, value, offset);
        }
        return;
    }
    if (PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type) ||
        Py_TYPE(obj) == PyArray_Type) {
        ArrayArgs args;
        int64 size=0;
        uint8 protocol = Py_TYPE(obj) == PyArray_Type ? 5 : 7;
        if (PyObject_TypeCheck(obj, &PyjtVarHolder.ht_type)) {
            auto ptr = GET_RAW_PTR(VarHolder, obj);
            args = move(fetch_sync({ptr}).at(0));
            size = tensor_bytes(args.shape, args.dtype);
            rb->push_t<uint8>(args.shape.is_spilled() ? 9 : protocol, offset);
        } else {
            auto arr = (PyArray_Proxy*)obj;
            USER_CHECK(arr->nd >= 0 && arr->nd <= NanoVector::max_tensor_rank)
                << "Invalid ring tensor rank:" << arr->nd;
            if (arr->nd)
                args.shape = NanoVector::make(arr->dimensions, arr->nd);
            else
                args.shape.push_back(1);
            args.dtype = get_type_str(arr);
            size = tensor_bytes(args.shape, args.dtype);
            rb->push_t<uint8>(args.shape.is_spilled() ? 8 : protocol, offset);
            if (!is_c_style(arr)) {
                push_shape(rb, args.shape, offset);
                rb->push_t<NanoString>(args.dtype, offset);
                rb->push(size, offset);
                args.ptr = rb->get_ptr(size, offset);
#if defined(__linux__) || defined(_WIN32)
                STACK_ALLOC(int64_t, dims, args.shape.size());
#elif defined(__APPLE__)
                long dims[args.shape.size()];
#endif
                for (int i=0; i<args.shape.size(); i++)
                    dims[i] = args.shape[i];
                PyObjHolder oh(PyArray_New(
                    PyArray_Type, // subtype
                    args.shape.size(), // nd
                    dims, // dims
                    get_typenum(args.dtype), // type_num
                    NULL, // strides
                    (void*)args.ptr, // data
                    0, // itemsize
                    NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_WRITEABLE, // flags
                    NULL // obj
                ));
                ASSERT(0==PyArray_CopyInto(oh.obj, obj));
                return;
            } else {
                args.ptr = arr->data;
            }
        }
        push_shape(rb, args.shape, offset);
        rb->push_t<NanoString>(args.dtype, offset);
        rb->push(size, offset);
        std::memcpy(rb->get_ptr(size, offset), args.ptr, size);
        return;
    }
    push_py_object_pickle(rb, obj, offset);
}


static PyObject* to_py_object3(ArrayArgs&& a) {
    return to_py_object(jit_op_maker::array_(move(a)));
}

static PyObject* pop_py_object(RingBuffer* rb, uint64& __restrict__ offset, bool keep_numpy_array) {
    auto t = rb->pop_t<uint8>(offset);
    if (t==0) {
        auto x = rb->pop_t<int64>(offset);
        return PyLong_FromLongLong(x);
    }
    if (t==1) {
        auto x = rb->pop_t<float64>(offset);
        return PyFloat_FromDouble(x);
    }
    if (t==2) {
        auto size = rb->pop_t<int64>(offset);
        rb->pop(size, offset);
        return PyUnicode_FromStringAndSize(rb->get_ptr(size, offset), size);
    }
    if (t==3) {
        auto size = rb->pop_t<int64>(offset);
        PyObjHolder list(PyList_New(size));
        for (uint i=0; i<size; i++) {
            PyObject* o = pop_py_object(rb, offset, keep_numpy_array);
            PyList_SET_ITEM(list.obj, i, o);
        }
        return list.release();
    }
    if (t==4) {
        auto size = rb->pop_t<int64>(offset);
        PyObjHolder dict(PyDict_New());
        for (int64 i=0; i<size; i++) {
            PyObjHolder key(pop_py_object(rb, offset, keep_numpy_array));
            PyObjHolder value(pop_py_object(rb, offset, keep_numpy_array));
            PyDict_SetItem(dict.obj, key.obj, value.obj);
        }
        return dict.release();
    }
    if (t==5 || t==7 || t==8 || t==9) {
        ArrayArgs args;
        args.shape = pop_shape(rb, t==8 || t==9, offset);
        args.dtype = rb->pop_t<NanoString>(offset);
        int64 size = tensor_bytes(args.shape, args.dtype);
        rb->pop(size, offset);
        args.ptr = rb->get_ptr(size, offset);
        if (!keep_numpy_array || t==7 || t==9)
            // become jittor var
            return to_py_object3(move(args));
        else
            return to_py_object<ArrayArgs>(args);
    }
    if (t==6) {
        return pop_py_object_pickle(rb, offset);
    }
    if (t == 255) {
        LOGf << "WorkerError:" << rb->pop_string(offset);
    } else
        LOGf << "unsupport type:" << (int)t;
    return nullptr;
}

void PyMultiprocessRingBuffer::push(PyObject* obj) {
    auto offset = rb->r.load(std::memory_order_relaxed);
    auto offset_bk = offset;
    try {
        push_py_object(rb, obj, offset);
    } catch (const std::exception& e) {
        offset = offset_bk;
        rb->push_t<uint8>(255, offset);
        rb->push_string(string(e.what()), offset);
    }
    rb->commit_push(offset);
}

PyObject* PyMultiprocessRingBuffer::pop() {
    auto offset = rb->l.load(std::memory_order_relaxed);
    auto obj = pop_py_object(rb, offset, _keep_numpy_array);
    rb->commit_pop(offset);
    return obj;
}

PyObject* PyMultiprocessRingBuffer::pop_for(uint64 timeout_ms) {
    auto offset = rb->l.load(std::memory_order_relaxed);
    std::exception_ptr wait_exception;
    Py_BEGIN_ALLOW_THREADS
    try {
        rb->wait_pop_for(offset + 1, timeout_ms);
    } catch (...) {
        wait_exception = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (wait_exception)
        std::rethrow_exception(wait_exception);
    auto obj = pop_py_object(rb, offset, _keep_numpy_array);
    rb->commit_pop(offset);
    return obj;
}

PyMultiprocessRingBuffer::PyMultiprocessRingBuffer(uint64 size, uint64 buffer, bool init) {
    this->buffer = buffer;
    this->init = init;
    if (buffer) {
        auto mobj = (PyObject*)buffer;
        auto buf = PyMemoryView_GET_BUFFER(mobj);
        buffer = (uint64)buf->buf;
    }
    rb = RingBuffer::make_ring_buffer(size, 1, buffer, init);
}

PyMultiprocessRingBuffer::~PyMultiprocessRingBuffer() {
    RingBuffer::free_ring_buffer(rb, buffer, init);
}

// Exercise malformed wire data here, without exposing raw ring storage to
// Python or changing the public RingBuffer API just for tests.
JIT_TEST(py_ring_buffer_shape_wire) {
    PyMultiprocessRingBuffer buffer(2048);
    auto rb = buffer.rb;
    for (uint64 start : {uint64(0), uint64(2047), uint64(2048), uint64(4096)}) {
        rb->clear();
        rb->l = rb->r = start;
        rb->l_cache = rb->r_cache = start;
        auto write = start, read = start;
        rb->push(0, write);
        rb->pop(0, read);
        ASSERTop(write, ==, start);
        ASSERTop(read, ==, start);
    }
    NanoVector packed(2, 3);
    for (uint64 start : {uint64(0), uint64(2037)}) {
        rb->clear();
        rb->l = rb->r = start;
        rb->l_cache = rb->r_cache = start;
        std::memset(&rb->_ptr, 255, rb->size);
        auto write = start;
        push_shape(rb, packed, write);
        ASSERTop(write, ==, start == 0 ? 16u : 2064u);
        int64 words[2];
        std::memcpy(words, rb->get_ptr(16, write), 16);
        ASSERTop(words[0], ==, 26);
        ASSERTop(words[1], ==, 6194);
        rb->commit_push(write);
        auto read = start;
        ASSERT(pop_shape(rb, false, read) == packed);
        ASSERTop(read, ==, write);
    }
    for (int64 value : {int64(1)<<62, std::numeric_limits<int64>::max()}) {
        rb->clear();
        NanoVector widest;
        widest.data = value;
        widest.offset = 1; // One entry ending at bit 64 (encoded as zero).
        uint64 write = 0, read = 0;
        push_shape(rb, widest, write);
        rb->commit_push(write);
        auto decoded = pop_shape(rb, false, read);
        ASSERTop(decoded[0], ==, value);
        ASSERTop(tensor_bytes(decoded, ns_uint8), ==, value);
        expect_error([&]() { tensor_bytes(decoded, ns_float64); });
        rb->clear();
        write = read = 0;
        rb->push_t<int64>(1, write);
        rb->push_t<int64>(value, write);
        rb->commit_push(write);
        decoded = pop_shape(rb, true, read);
        ASSERTop(decoded[0], ==, value);
    }
    for (bool spilled : {false, true}) {
        rb->clear();
        uint64 write = 0, read = 0;
        if (spilled) rb->push_t<int64>(0, write);
        else push_shape(rb, NanoVector(), write);
        rb->commit_push(write);
        auto empty = pop_shape(rb, spilled, read);
        ASSERTop(empty.size(), ==, 0);
        ASSERTop(tensor_bytes(empty, ns_uint8), ==, 1);
    }
    for (int rank : {11, 32}) {
        rb->clear();
        NanoVector shape;
        for (int i=0; i<rank; ++i) shape.push_back(i+1);
        uint64 write = 0, read = 0;
        push_shape(rb, shape, write);
        ASSERTop(write, ==, uint64(8+8*rank));
        rb->commit_push(write);
        ASSERT(pop_shape(rb, true, read) == shape);
        ASSERTop(read, ==, write);
    }
    // Spilling can be caused by value bits even below rank eleven.
    NanoVector wide(int64(1)<<40, int64(1)<<40, 0);
    ASSERT(wide.is_spilled() && wide.size() == 3);
    ASSERTop(tensor_bytes(wide, ns_float64), ==, 0);
    rb->clear();
    uint64 write = 0, read = 0;
    push_shape(rb, wide, write);
    rb->commit_push(write);
    ASSERT(pop_shape(rb, true, read) == wide);
    expect_error([&]() { tensor_bytes(NanoVector(int64(1)<<40, int64(1)<<40), ns_uint8); });
    expect_error([&]() { tensor_bytes(NanoVector(int64(1)<<62), ns_float64); });
    expect_error([&]() { tensor_bytes(NanoVector(0, -1), ns_uint8); });
    NanoVector too_many;
    for (int i=0; i<33; ++i) too_many.push_back(1);
    expect_error([&]() { tensor_bytes(too_many, ns_uint8); });

    auto invalid = [&](bool spilled, int64 first, int64 second) {
        rb->clear();
        uint64 offset = 0;
        rb->push_t<uint8>(spilled ? 8 : 5, offset);
        if (spilled) {
            rb->push_t<int64>(first, offset);
            rb->push_t<int64>(second, offset);
        } else {
            const int64 words[] = {first, second};
            rb->push(sizeof(words), offset);
            std::memcpy(rb->get_ptr(sizeof(words), offset), words, sizeof(words));
        }
        rb->commit_push(offset);
        expect_error([&]() { buffer.pop(); });
        ASSERTop(buffer.total_pop(), ==, 0u);
        expect_error([&]() { buffer.pop_for(1); });
        ASSERTop(buffer.total_pop(), ==, 0u);
    };
    invalid(false, 0, 15); // A null heap pointer must never be dereferenced.
    invalid(false, 0, 11); // Reserved packed rank.
    invalid(false, 0, 2 | (3<<4) | (2<<10)); // Descending bit ends.
    invalid(false, 1, 1 | (1<<4)); // Negative dimension.
    invalid(false, 0, 1 | (2<<4)); // Noncanonical packed zero.
    invalid(true, -1, 0);
    invalid(true, 33, 0);
    invalid(true, 1, -1);
    for (bool overflow : {false, true}) {
        rb->clear();
        uint64 offset = 0;
        rb->push_t<uint8>(8, offset);
        rb->push_t<int64>(2, offset);
        rb->push_t<int64>(int64(1)<<40, offset);
        rb->push_t<int64>(overflow ? int64(1)<<40 : 1, offset);
        rb->push_t<NanoString>(ns_uint8, offset);
        rb->commit_push(offset);
        expect_error([&]() { buffer.pop(); });
        ASSERTop(buffer.total_pop(), ==, 0u);
    }
}

}
