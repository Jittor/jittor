/*
 * Launch a cubin's kernel through cuLaunchKernel without building the
 * ctypes parameter array in Python.  Every argument the kernel declares
 * occupies one 8-byte slot here; `argv` points at the slots.  This is the
 * same layout the Python path produces with `ctypes.c_void_p * n`, moved
 * into one C call: the per-launch cost of that array (a cast per argument)
 * showed up in the bridge's launch time.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <dlfcn.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>

typedef int (*cuLaunch_t)(void *, unsigned, unsigned, unsigned,
                          unsigned, unsigned, unsigned, unsigned,
                          void *, void **, void **);

static cuLaunch_t g_launch;
static void *g_lib;

/* Cached env-var key bytes objects for fast C-level env_ok() checks. */
static PyObject *k_graph_node = NULL;
static PyObject *k_debug = NULL;
static PyObject *k_ptrtrace = NULL;
static PyObject *k_stats = NULL;
static PyObject *k_legacy_stream = NULL;
static PyObject *k_sync_before = NULL;
static PyObject *k_sync_after = NULL;
static PyObject *k_fastlaunch = NULL;
static PyObject *k_guard = NULL;
static PyObject *k_fast_sync = NULL;
static PyObject *k_torch_shim = NULL;

static int init_env_keys(void) {
    if (k_graph_node) {
        return 0;
    }
    k_graph_node = PyBytes_FromString("JITTOR_TRITON_GRAPH_NODE");
    k_debug = PyBytes_FromString("JT_TRITON_DEBUG");
    k_ptrtrace = PyBytes_FromString("JT_TRITON_PTRTRACE");
    k_stats = PyBytes_FromString("JITTOR_TRITON_STATS");
    k_legacy_stream = PyBytes_FromString("JITTOR_TRITON_LEGACY_STREAM");
    k_sync_before = PyBytes_FromString("JITTOR_TRITON_SYNC_BEFORE_LAUNCH");
    k_sync_after = PyBytes_FromString("JITTOR_TRITON_SYNC_AFTER_LAUNCH");
    k_fastlaunch = PyBytes_FromString("JITTOR_TRITON_FASTLAUNCH");
    k_guard = PyBytes_FromString("JITTOR_TRITON_GUARD_ENABLE");
    k_fast_sync = PyBytes_FromString("JITTOR_TRITON_FAST_SYNC");
    k_torch_shim = PyBytes_FromString("JITTOR_TORCH_SHIM");
    return (k_graph_node && k_debug && k_ptrtrace && k_stats &&
            k_legacy_stream && k_sync_before && k_sync_after &&
            k_fastlaunch && k_guard && k_fast_sync && k_torch_shim) ? 0 : -1;
}

static inline int bytes_is_truthy(PyObject *obj) {
    if (!obj || !PyBytes_Check(obj)) return 0;
    const char *s = PyBytes_AS_STRING(obj);
    Py_ssize_t n = PyBytes_GET_SIZE(obj);
    while (n > 0 && isspace((unsigned char)*s)) { s++; n--; }
    while (n > 0 && isspace((unsigned char)s[n - 1])) { n--; }
    if (n == 1) return s[0] == '1';
    if (n == 2) return (s[0] == 'o' || s[0] == 'O') && (s[1] == 'n' || s[1] == 'N');
    if (n == 3) return (s[0] == 'y' || s[0] == 'Y') && (s[1] == 'e' || s[1] == 'E') && (s[2] == 's' || s[2] == 'S');
    if (n == 4) return (s[0] == 't' || s[0] == 'T') && (s[1] == 'r' || s[1] == 'R') && (s[2] == 'u' || s[2] == 'U') && (s[3] == 'e' || s[3] == 'E');
    return 0;
}

static inline int bytes_is_falsey(PyObject *obj) {
    if (!obj || !PyBytes_Check(obj)) return 0;
    const char *s = PyBytes_AS_STRING(obj);
    Py_ssize_t n = PyBytes_GET_SIZE(obj);
    while (n > 0 && isspace((unsigned char)*s)) { s++; n--; }
    while (n > 0 && isspace((unsigned char)s[n - 1])) { n--; }
    if (n == 1) return s[0] == '0';
    if (n == 2) return (s[0] == 'n' || s[0] == 'N') && (s[1] == 'o' || s[1] == 'O');
    if (n == 3) return (s[0] == 'o' || s[0] == 'O') && (s[1] == 'f' || s[1] == 'F') && (s[2] == 'f' || s[2] == 'F');
    if (n == 5) return (s[0] == 'f' || s[0] == 'F') && (s[1] == 'a' || s[1] == 'A') && (s[2] == 'l' || s[2] == 'L') && (s[3] == 's' || s[3] == 'S') && (s[4] == 'e' || s[4] == 'E');
    return 0;
}

static PyObject *fast_env_ok(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "env_ok(env_dict, guard_default) takes 2 arguments");
        return NULL;
    }
    PyObject *d = args[0];
    if (!PyDict_CheckExact(d)) {
        Py_RETURN_FALSE;
    }
    int guard_default = PyObject_IsTrue(args[1]);
    if (guard_default < 0) return NULL;
    if (init_env_keys() != 0) return NULL;

    PyObject *v;
    v = PyDict_GetItem(d, k_debug);
    if (v && PyBytes_Check(v) && PyBytes_GET_SIZE(v) > 0) Py_RETURN_FALSE;
    v = PyDict_GetItem(d, k_ptrtrace);
    if (v && PyBytes_Check(v) && PyBytes_GET_SIZE(v) > 0) Py_RETURN_FALSE;
    if (bytes_is_truthy(PyDict_GetItem(d, k_graph_node))) Py_RETURN_FALSE;
    if (bytes_is_truthy(PyDict_GetItem(d, k_stats))) Py_RETURN_FALSE;
    if (bytes_is_truthy(PyDict_GetItem(d, k_legacy_stream))) Py_RETURN_FALSE;
    if (bytes_is_truthy(PyDict_GetItem(d, k_sync_before))) Py_RETURN_FALSE;
    if (bytes_is_truthy(PyDict_GetItem(d, k_sync_after))) Py_RETURN_FALSE;
    v = PyDict_GetItem(d, k_fastlaunch);
    if (v && PyBytes_Check(v) && PyBytes_GET_SIZE(v) == 1 && PyBytes_AS_STRING(v)[0] == '0') Py_RETURN_FALSE;

    v = PyDict_GetItem(d, k_guard);
    if (!bytes_is_falsey(v)) {
        if (guard_default || bytes_is_truthy(v)) Py_RETURN_FALSE;
    }
    v = PyDict_GetItem(d, k_fast_sync);
    if (bytes_is_falsey(v)) Py_RETURN_FALSE;
    if (!bytes_is_truthy(v) && !bytes_is_truthy(PyDict_GetItem(d, k_torch_shim))) Py_RETURN_FALSE;

    Py_RETURN_TRUE;
}

static int load_cuda(void) {
    if (g_launch) {
        return 0;
    }
    const char *names[] = {"libcuda.so.1", "libcuda.so", "nvcuda.dll"};
    for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        g_lib = dlopen(names[i], RTLD_NOW | RTLD_GLOBAL);
        if (g_lib) {
            break;
        }
    }
    if (!g_lib) {
        return -1;
    }
    g_launch = (cuLaunch_t)dlsym(g_lib, "cuLaunchKernel");
    return g_launch ? 0 : -2;
}

static inline int parse_u32(PyObject *obj, unsigned *out) {
    unsigned long v = PyLong_AsUnsignedLong(obj);
    if (v == (unsigned long)-1 && PyErr_Occurred()) {
        return -1;
    }
    if (v > 0xFFFFFFFFUL) {
        PyErr_SetString(PyExc_OverflowError, "argument overflows unsigned int");
        return -1;
    }
    *out = (unsigned)v;
    return 0;
}

static PyObject *fast_launch(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 10) {
        PyErr_Format(PyExc_TypeError,
                     "launch() takes exactly 10 arguments (%zd given)", nargs);
        return NULL;
    }
    unsigned long long fn = PyLong_AsUnsignedLongLong(args[0]);
    if (fn == (unsigned long long)-1 && PyErr_Occurred()) {
        return NULL;
    }
    unsigned gx, gy, gz, bx, by, bz, shared;
    if (parse_u32(args[1], &gx) || parse_u32(args[2], &gy) || parse_u32(args[3], &gz) ||
        parse_u32(args[4], &bx) || parse_u32(args[5], &by) || parse_u32(args[6], &bz) ||
        parse_u32(args[7], &shared)) {
        return NULL;
    }
    unsigned long long stream = PyLong_AsUnsignedLongLong(args[8]);
    if (stream == (unsigned long long)-1 && PyErr_Occurred()) {
        return NULL;
    }
    if (!g_launch && load_cuda() != 0) {
        PyErr_SetString(PyExc_RuntimeError,
                        "cuLaunchKernel is not available");
        return NULL;
    }
    PyObject *values = args[9];
    PyObject *seq = NULL;
    PyObject **items = NULL;
    Py_ssize_t n = 0;
    if (PyTuple_CheckExact(values)) {
        n = PyTuple_GET_SIZE(values);
        items = ((PyTupleObject *)values)->ob_item;
    } else if (PyList_CheckExact(values)) {
        n = PyList_GET_SIZE(values);
        items = ((PyListObject *)values)->ob_item;
    } else {
        seq = PySequence_Fast(values, "values must be a sequence");
        if (!seq) {
            return NULL;
        }
        n = PySequence_Fast_GET_SIZE(seq);
        items = PySequence_Fast_ITEMS(seq);
    }
    if (n > 256) {
        Py_XDECREF(seq);
        PyErr_SetString(PyExc_ValueError, "too many kernel arguments");
        return NULL;
    }
    uint64_t slots[256];
    void *argv[256];
    for (Py_ssize_t i = 0; i < n; i++) {
        unsigned long long v = PyLong_AsUnsignedLongLong(items[i]);
        if (v == (unsigned long long)-1 && PyErr_Occurred()) {
            Py_XDECREF(seq);
            return NULL;
        }
        slots[i] = (uint64_t)v;
        argv[i] = &slots[i];
    }
    Py_XDECREF(seq);
    int rc = g_launch((void *)fn, gx, gy, gz, bx, by, bz, shared,
                      (void *)stream, argv, NULL);
    return PyLong_FromLong(rc);
}

static PyMethodDef methods[] = {
    {"launch", (PyCFunction)fast_launch, METH_FASTCALL,
     "cuLaunchKernel(fn, grid, block, shared, stream, values)"},
    {"env_ok", (PyCFunction)fast_env_ok, METH_FASTCALL,
     "Check direct fast-launch environment flags in C"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_fastlaunch", NULL, -1, methods,
};

PyMODINIT_FUNC PyInit__fastlaunch(void) {
    return PyModule_Create(&module);
}
