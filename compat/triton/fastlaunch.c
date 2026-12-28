/*
 * Launch a cubin's kernel through cuLaunchKernel without building the
 * ctypes parameter array in Python, plus a C-level fused plan executor
 * (`FastPlan`) that validates Autotuner/Heuristics guards, extracts Jittor
 * Var device pointers via version-guarded C descriptors, packs scalar
 * arguments, and invokes cuLaunchKernel in a single C call.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>

typedef int (*cuLaunch_t)(void *, unsigned, unsigned, unsigned,
                          unsigned, unsigned, unsigned, unsigned,
                          void *, void **, void **);

static cuLaunch_t g_launch;
static void *g_lib;
typedef int (*LaunchGuard)(int (*)(void *, void *), void *);
static LaunchGuard g_guard;

static PyObject *bind_launch_guard(PyObject *self, PyObject *capsule) {
    (void)self;
    LaunchGuard guard = (LaunchGuard)PyCapsule_GetPointer(capsule, "jittor.cuda_direct_launch_guard.v1");
    if (!guard) return NULL;
    g_guard = guard;
    Py_RETURN_NONE;
}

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

/* Interned attribute/dict keys for FastPlan checks. */
static PyObject *s_GUARD_ENABLE = NULL;
static PyObject *s_compile = NULL;
static PyObject *s_Driver = NULL;
static PyObject *s_guard_enabled = NULL;
static PyObject *s_stats_on = NULL;
static PyObject *s_current = NULL;
static PyObject *s_force_eager_depth = NULL;
static PyObject *s_stack = NULL;
static PyObject *s_fn = NULL;
static PyObject *s_params = NULL;
static PyObject *s_signature = NULL;
static PyObject *s_all_kwargs = NULL;
static PyObject *s_pre_hook = NULL;
static PyObject *s_ir_override = NULL;
static PyObject *s_kwargs = NULL;
static PyObject *s_cache = NULL;
static PyObject *s_best_config = NULL;
static PyObject *s_grid = NULL;
static PyObject *s_warmup = NULL;
static PyObject *s_use_cuda = NULL;
static PyObject *s_dtype = NULL;
static PyObject *s_device_id = NULL;
static PyObject *s_placement_backend = NULL;
static PyObject *s_is_finished = NULL;
static PyObject *s_device_ptr_ready = NULL;
static PyObject *s_numel = NULL;
static PyObject *s_dunder_dict = NULL;
static PyObject *s_cuda_user_stream_get_current = NULL;
static PyObject *s_sync = NULL;

static int init_keys(void) {
    if (k_graph_node && s_sync) {
        return 0;
    }
    if (!k_graph_node) {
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
        if (!k_graph_node || !k_debug || !k_ptrtrace || !k_stats ||
            !k_legacy_stream || !k_sync_before || !k_sync_after ||
            !k_fastlaunch || !k_guard || !k_fast_sync || !k_torch_shim) {
            return -1;
        }
    }
    if (!s_sync) {
        s_GUARD_ENABLE = PyUnicode_InternFromString("GUARD_ENABLE");
        s_compile = PyUnicode_InternFromString("_compile");
        s_Driver = PyUnicode_InternFromString("_Driver");
        s_guard_enabled = PyUnicode_InternFromString("_guard_enabled");
        s_stats_on = PyUnicode_InternFromString("_stats_on");
        s_current = PyUnicode_InternFromString("current");
        s_force_eager_depth = PyUnicode_InternFromString("force_eager_depth");
        s_stack = PyUnicode_InternFromString("stack");
        s_fn = PyUnicode_InternFromString("fn");
        s_params = PyUnicode_InternFromString("params");
        s_signature = PyUnicode_InternFromString("signature");
        s_all_kwargs = PyUnicode_InternFromString("all_kwargs");
        s_pre_hook = PyUnicode_InternFromString("pre_hook");
        s_ir_override = PyUnicode_InternFromString("ir_override");
        s_kwargs = PyUnicode_InternFromString("kwargs");
        s_cache = PyUnicode_InternFromString("cache");
        s_best_config = PyUnicode_InternFromString("best_config");
        s_grid = PyUnicode_InternFromString("grid");
        s_warmup = PyUnicode_InternFromString("warmup");
        s_use_cuda = PyUnicode_InternFromString("use_cuda");
        s_dtype = PyUnicode_InternFromString("dtype");
        s_device_id = PyUnicode_InternFromString("device_id");
        s_placement_backend = PyUnicode_InternFromString("placement_backend");
        s_is_finished = PyUnicode_InternFromString("is_finished");
        s_device_ptr_ready = PyUnicode_InternFromString("device_ptr_ready");
        s_numel = PyUnicode_InternFromString("numel");
        s_dunder_dict = PyUnicode_InternFromString("__dict__");
        s_cuda_user_stream_get_current = PyUnicode_InternFromString("_cuda_user_stream_get_current");
        s_sync = PyUnicode_InternFromString("sync");
        if (!s_GUARD_ENABLE || !s_compile || !s_Driver || !s_guard_enabled ||
            !s_stats_on || !s_current || !s_force_eager_depth || !s_stack ||
            !s_fn || !s_params || !s_signature || !s_all_kwargs || !s_pre_hook ||
            !s_ir_override || !s_kwargs || !s_cache || !s_best_config ||
            !s_grid || !s_warmup || !s_use_cuda || !s_dtype || !s_device_id ||
            !s_placement_backend || !s_is_finished || !s_device_ptr_ready ||
            !s_numel || !s_dunder_dict || !s_cuda_user_stream_get_current || !s_sync) {
            return -1;
        }
    }
    return 0;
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

static inline int env_ok_c(PyObject *d, int guard_default) {
    if (!d || !PyDict_CheckExact(d)) return 0;
    PyObject *v;
    v = PyDict_GetItem(d, k_debug);
    if (v && PyBytes_Check(v) && PyBytes_GET_SIZE(v) > 0) return 0;
    v = PyDict_GetItem(d, k_ptrtrace);
    if (v && PyBytes_Check(v) && PyBytes_GET_SIZE(v) > 0) return 0;
    if (bytes_is_truthy(PyDict_GetItem(d, k_graph_node))) return 0;
    if (bytes_is_truthy(PyDict_GetItem(d, k_stats))) return 0;
    if (bytes_is_truthy(PyDict_GetItem(d, k_legacy_stream))) return 0;
    if (bytes_is_truthy(PyDict_GetItem(d, k_sync_before))) return 0;
    if (bytes_is_truthy(PyDict_GetItem(d, k_sync_after))) return 0;
    v = PyDict_GetItem(d, k_fastlaunch);
    if (v && PyBytes_Check(v) && PyBytes_GET_SIZE(v) == 1 && PyBytes_AS_STRING(v)[0] == '0') return 0;

    v = PyDict_GetItem(d, k_guard);
    if (!bytes_is_falsey(v)) {
        if (guard_default || bytes_is_truthy(v)) return 0;
    }
    v = PyDict_GetItem(d, k_fast_sync);
    if (bytes_is_falsey(v)) return 0;
    if (!bytes_is_truthy(v) && !bytes_is_truthy(PyDict_GetItem(d, k_torch_shim))) return 0;
    return 1;
}

static PyObject *fast_env_ok(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "env_ok(env_dict, guard_default) takes 2 arguments");
        return NULL;
    }
    int guard_default = PyObject_IsTrue(args[1]);
    if (guard_default < 0) return NULL;
    if (init_keys() != 0) return NULL;
    if (env_ok_c(args[0], guard_default)) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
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

typedef struct {
    void *fn;
    unsigned gx, gy, gz, bx, by, bz, shared;
    void **argv;
} LaunchArgs;

static int submit_kernel(void *ptr, void *stream) {
    LaunchArgs *a = (LaunchArgs *)ptr;
    return g_launch(a->fn, a->gx, a->gy, a->gz, a->bx, a->by, a->bz,
                    a->shared, stream, a->argv, NULL);
}

static int guarded_launch(LaunchArgs *a, void *stream) {
    if (stream != (void *)(uintptr_t)2) return submit_kernel(a, stream);
    if (!g_guard) {
        PyErr_SetString(PyExc_RuntimeError, "Jittor direct-launch guard is unavailable");
        return -1;
    }
    return g_guard(submit_kernel, a);
}

static PyObject *fast_launch(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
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
    LaunchArgs launch = {(void *)(uintptr_t)fn, gx, gy, gz, bx, by, bz, shared, argv};
    int rc = guarded_launch(&launch, (void *)(uintptr_t)stream);
    if (rc < 0) return NULL;
    return PyLong_FromLong(rc);
}

/* =========================================================================
 * C-level Fused Plan Executor (Autotuner & Heuristics -> cuLaunchKernel)
 * ========================================================================= */

#define FP_MODE_AT 0
#define FP_MODE_HEUR 1

#define FP_VAL_NONE 0
#define FP_VAL_BOOL 1
#define FP_VAL_FLOAT 2
#define FP_VAL_EQ 3

#define FP_SCALAR_INT 0
#define FP_SCALAR_FLOAT 1
#define FP_SCALAR_BOOL 2

#define FP_PACK_I32 0
#define FP_PACK_I64 1
#define FP_PACK_FP32 2
#define FP_PACK_FP64 3

#define FP_MAX_SLOTS 256

typedef struct {
    int kind;
    PyObject *expected;
    PyTypeObject *exp_type;
    uint64_t f64_bits;
    int is_nan;
} ValueCheck;

typedef struct {
    int is_kw;
    Py_ssize_t pos_idx;
    PyObject *kw_key;
    ValueCheck vc;
} ConstCheckSpec;

typedef struct {
    PyObject *key;
    ValueCheck vc;
} NamedValueCheck;

typedef struct {
    int is_kw;
    Py_ssize_t pos_idx;
    PyObject *kw_key;
    PyTypeObject *vtype;
    unsigned int vtype_ver;
    PyObject *exp_dt;
    int exp_align;        /* -1 = any, 0 = unaligned, 1 = aligned 16 */
    int slot_idx;
    getter get_dtype; void *clo_dtype;
    getter get_dev_id; void *clo_dev_id;
    getter get_pb; void *clo_pb;
    getter get_fin; void *clo_fin;
    getter get_ptr; void *clo_ptr;
    PyCFunction fn_numel;
    int numel_noargs;
} VarSpec;

typedef struct {
    int is_kw;            /* 0=pos, 1=kw, 2=bound constant from all_kw */
    Py_ssize_t pos_idx;
    PyObject *kw_key;
    PyObject *const_val;
    int exp_type;         /* FP_SCALAR_* */
    int pack_kind;        /* FP_PACK_* */
    int exp_div16;        /* -1=none, 0=not div16, 1=div16 */
    int has_bounds;
    int is_u64;           /* 1 when u64 requires [u64_lo, 2^64) */
    uint64_t u64_lo;
    int64_t int_lo;
    int64_t int_hi_incl;
    int has_excl;
    int64_t excl_lo;
    int64_t excl_hi_incl;
    int slot_idx;
} ScalarSpec;

typedef struct {
    int is_kw;
    Py_ssize_t pos_idx;
    PyObject *kw_key;
    int kind;             /* 0 = scalar type check, 1 = extra dtype check */
    PyTypeObject *vtype;
    unsigned int vtype_ver;
    PyObject *exp_dt;
    getter get_dtype; void *clo_dtype;
} ExtraATCheck;

typedef struct {
    int is_const;
    int is_kw;
    Py_ssize_t pos_idx;
    PyObject *kw_key;
    PyObject *const_obj;
} ATKeyElem;

typedef struct {
    PyObject *name;
    int is_var;
    int idx;
} DynMetaSpec;

typedef struct {
    PyObject_HEAD
    int mode;
    Py_ssize_t n_pos;
    Py_ssize_t n_kw;
    int has_warmup_kw;
    int is_callable_grid;

    /* Owned runtime hooks & references */
    PyObject *bmod_dict;
    PyObject *env_data;
    PyObject *bscope;
    PyObject *cs;
    PyObject *gcap;
    PyObject *scap;
    PyObject *jt_cur_dev;
    PyObject *jt_core_dict;
    PyObject *jt_mod_dict;
    PyObject *sync_fn;
    PyObject *preserve_fn;
    PyObject *jt_flags;
    PyObject *def_compile;
    PyObject *def_drv;
    PyObject *def_guard;
    PyObject *def_stats;
    PyObject *jitfn;
    PyTypeObject *owner_cls;
    unsigned int owner_cls_ver;
    PyTypeObject *jitfn_cls;
    unsigned int jitfn_cls_ver;
    PyObject *compile_cache;
    PyObject *compile_key;
    PyObject *info;
    PyObject *driver_insts;
    PyObject *drv;
    PyObject *params_ref;
    PyObject *sig_ref;
    PyObject *launch_dev_obj;
    PyObject *err_cls;
    PyObject *meta_template;

    /* Launch constants */
    int launch_dev;
    void *func_ptr;
    unsigned bx;
    unsigned shared;
    void *stream_ptr;
    int total_slots;
    int n_null_scratch;

    /* Autotuner-specific fields */
    PyObject *exp_cfg;
    PyTypeObject *exp_cfg_cls;
    unsigned int exp_cfg_cls_ver;
    PyObject *orig_all_kw;
    PyObject *exp_ckw;
    PyObject *all_kw_snap;
    PyObject *static_at_key;
    NamedValueCheck cfg_attrs[4];
    int n_cfg_attrs;
    NamedValueCheck *cfg_kw_checks;
    Py_ssize_t n_cfg_kw;
    ExtraATCheck *extra_at;
    Py_ssize_t n_extra_at;
    ATKeyElem *at_key_elems;
    Py_ssize_t n_at_key;

    /* Specs */
    ConstCheckSpec *consts;
    Py_ssize_t n_consts;
    VarSpec *vars;
    Py_ssize_t n_vars;
    ScalarSpec *scalars;
    Py_ssize_t n_scalars;
    PyObject **extra_kw_keys;
    Py_ssize_t n_extra_kw;
    PyObject **kw_order_keys;
    Py_ssize_t n_kw_order;
    DynMetaSpec *dyn_meta;
    Py_ssize_t n_dyn_meta;
} FastPlan;

/* UB-free IEEE-754 double -> float32 bit conversion (matches Native Triton & C float overflow). */
static inline uint32_t double_to_f32_bits(double dv) {
    float fv;
    if (isfinite(dv)) {
        if (dv >= 0x1.ffffffp+127) {
            fv = INFINITY;
        } else if (dv <= -0x1.ffffffp+127) {
            fv = -INFINITY;
        } else {
            fv = (float)dv;
        }
    } else {
        fv = (float)dv;
    }
    uint32_t u32;
    memcpy(&u32, &fv, sizeof(u32));
    return u32;
}

static void init_value_check(ValueCheck *vc, PyObject *expected) {
    Py_INCREF(expected);
    vc->expected = expected;
    vc->exp_type = Py_TYPE(expected);
    vc->f64_bits = 0;
    vc->is_nan = 0;
    if (expected == Py_None) {
        vc->kind = FP_VAL_NONE;
    } else if (PyBool_Check(expected)) {
        vc->kind = FP_VAL_BOOL;
    } else if (PyFloat_CheckExact(expected)) {
        vc->kind = FP_VAL_FLOAT;
        double d = PyFloat_AS_DOUBLE(expected);
        memcpy(&vc->f64_bits, &d, sizeof(uint64_t));
        vc->is_nan = isnan(d) ? 1 : 0;
    } else {
        vc->kind = FP_VAL_EQ;
    }
}

static inline int check_value(const ValueCheck *vc, PyObject *v) {
    if (!v) return 0;
    switch (vc->kind) {
        case FP_VAL_NONE:
            return v == Py_None;
        case FP_VAL_BOOL:
            return v == vc->expected;
        case FP_VAL_FLOAT: {
            if (!PyFloat_CheckExact(v)) return 0;
            if (vc->is_nan) return v == vc->expected;
            double d = PyFloat_AS_DOUBLE(v);
            uint64_t b;
            memcpy(&b, &d, sizeof(uint64_t));
            return b == vc->f64_bits;
        }
        default: {
            if (v == vc->expected) return 1;
            if (Py_TYPE(v) != vc->exp_type) return 0;
            int eq = PyObject_RichCompareBool(v, vc->expected, Py_EQ);
            if (eq < 0) {
                PyErr_Clear();
                return 0;
            }
            return eq;
        }
    }
}

static inline PyObject *getattr_optional(PyObject *obj, PyObject *name, int *err_out) {
    PyObject *v = PyObject_GetAttr(obj, name);
    if (!v) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
            return NULL;
        }
        *err_out = 1;
        return NULL;
    }
    return v;
}

static inline PyObject *get_fast_attr(PyObject *obj, getter fn, void *clo, PyObject *name) {
    if (fn) {
        return fn(obj, clo);
    }
    return PyObject_GetAttr(obj, name);
}

static inline unsigned int valid_type_version(PyTypeObject *tp) {
    if (!PyType_HasFeature(tp, Py_TPFLAGS_VALID_VERSION_TAG) || tp->tp_version_tag == 0) {
        return 0;
    }
    return tp->tp_version_tag;
}

static inline int type_version_matches(PyTypeObject *tp, unsigned int ver) {
    return PyType_HasFeature(tp, Py_TPFLAGS_VALID_VERSION_TAG) && tp->tp_version_tag == ver;
}

static int has_data_descr(PyTypeObject *tp, PyObject *name) {
    PyObject *d = _PyType_Lookup(tp, name);
    return (d != NULL && Py_TYPE(d)->tp_descr_set != NULL);
}

static void resolve_getset(PyTypeObject *tp, PyObject *name, getter *out_fn, void **out_clo) {
    *out_fn = NULL;
    *out_clo = NULL;
    PyObject *d = _PyType_Lookup(tp, name);
    if (d && Py_IS_TYPE(d, &PyGetSetDescr_Type)) {
        PyGetSetDescrObject *gs = (PyGetSetDescrObject *)d;
        if (gs->d_getset && gs->d_getset->get) {
            *out_fn = gs->d_getset->get;
            *out_clo = gs->d_getset->closure;
        }
    }
}

static void resolve_numel(PyTypeObject *tp, PyCFunction *out_fn, int *out_noargs) {
    *out_fn = NULL;
    *out_noargs = 0;
    PyObject *d = _PyType_Lookup(tp, s_numel);
    if (d && Py_IS_TYPE(d, &PyMethodDescr_Type)) {
        PyMethodDescrObject *md = (PyMethodDescrObject *)d;
        if (md->d_method && md->d_method->ml_meth) {
            int flags = md->d_method->ml_flags;
            if ((flags & METH_NOARGS) && !(flags & METH_KEYWORDS)) {
                *out_fn = md->d_method->ml_meth;
                *out_noargs = 1;
            }
        }
    }
}

static inline PyObject *fetch_arg(int is_kw, Py_ssize_t pos_idx, PyObject *kw_key,
                                  PyObject *args, PyObject *kwargs) {
    if (is_kw) {
        return PyDict_GetItem(kwargs, kw_key);
    }
    return PyTuple_GET_ITEM(args, pos_idx);
}

static inline int is_scalar_at_type(PyObject *v) {
    return (PyLong_CheckExact(v) || PyFloat_CheckExact(v) ||
            PyBool_Check(v) || PyUnicode_CheckExact(v) || v == Py_None);
}

static inline int parse_grid_u32(PyObject *obj, unsigned *out) {
    if (!PyLong_CheckExact(obj)) return -1;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow != 0 || v < 0 || v > 0xFFFFFFFFLL) return -1;
    *out = (unsigned)v;
    return 0;
}

static int parse_grid_obj(PyObject *g, unsigned *gx, unsigned *gy, unsigned *gz) {
    if (PyTuple_CheckExact(g)) {
        Py_ssize_t n = PyTuple_GET_SIZE(g);
        if (n == 1) {
            *gy = 1; *gz = 1;
            return parse_grid_u32(PyTuple_GET_ITEM(g, 0), gx);
        } else if (n == 2) {
            *gz = 1;
            if (parse_grid_u32(PyTuple_GET_ITEM(g, 0), gx) != 0) return -1;
            return parse_grid_u32(PyTuple_GET_ITEM(g, 1), gy);
        } else if (n == 3) {
            if (parse_grid_u32(PyTuple_GET_ITEM(g, 0), gx) != 0) return -1;
            if (parse_grid_u32(PyTuple_GET_ITEM(g, 1), gy) != 0) return -1;
            return parse_grid_u32(PyTuple_GET_ITEM(g, 2), gz);
        }
        return -1;
    }
    if (PyList_CheckExact(g)) {
        Py_ssize_t n = PyList_GET_SIZE(g);
        if (n == 1) {
            *gy = 1; *gz = 1;
            return parse_grid_u32(PyList_GET_ITEM(g, 0), gx);
        } else if (n == 2) {
            *gz = 1;
            if (parse_grid_u32(PyList_GET_ITEM(g, 0), gx) != 0) return -1;
            return parse_grid_u32(PyList_GET_ITEM(g, 1), gy);
        } else if (n == 3) {
            if (parse_grid_u32(PyList_GET_ITEM(g, 0), gx) != 0) return -1;
            if (parse_grid_u32(PyList_GET_ITEM(g, 1), gy) != 0) return -1;
            return parse_grid_u32(PyList_GET_ITEM(g, 2), gz);
        }
        return -1;
    }
    if (PyLong_CheckExact(g)) {
        *gy = 1; *gz = 1;
        return parse_grid_u32(g, gx);
    }
    return -1;
}

static inline PyObject *call_noargs(PyObject *fn) {
#if PY_VERSION_HEX >= 0x03090000
    return PyObject_Vectorcall(fn, NULL, 0, NULL);
#else
    return PyObject_CallObject(fn, NULL);
#endif
}

static inline PyObject *call_onearg(PyObject *fn, PyObject *arg) {
#if PY_VERSION_HEX >= 0x03090000
    PyObject *a[1] = {arg};
    return PyObject_Vectorcall(fn, a, 1, NULL);
#else
    return PyObject_CallFunctionObjArgs(fn, arg, NULL);
#endif
}

/* Returns 1 if default compute stream is active, 0 if a non-default user stream is active, -1 on error. */
static int active_user_stream_is_default(const FastPlan *p) {
    if (!p->jt_core_dict || !PyDict_CheckExact(p->jt_core_dict)) {
        return 1;
    }
    PyObject *fn = PyDict_GetItem(p->jt_core_dict, s_cuda_user_stream_get_current);
    if (!fn) {
        return 1;
    }
    PyObject *res = call_onearg(fn, p->launch_dev_obj);
    if (!res) {
        return -1;
    }
    if (res == Py_None) {
        Py_DECREF(res);
        return 1;
    }
    unsigned long long h = PyLong_AsUnsignedLongLong(res);
    Py_DECREF(res);
    if (h == (unsigned long long)-1 && PyErr_Occurred()) {
        PyErr_Clear();
        return 0;
    }
    return (h == 0) ? 1 : 0;
}

/* Validate env, batch/capture state, monkeypatch guards, cache/driver liveness, device, and user stream.
 * Returns 1 on pass, 0 on guard miss, -1 on Python exception. */
static int check_runtime_guards(const FastPlan *p) {
    PyObject *ge_obj = PyDict_GetItem(p->bmod_dict, s_GUARD_ENABLE);
    int guard_default = ge_obj ? PyObject_IsTrue(ge_obj) : 0;
    if (guard_default < 0) return -1;
    if (!env_ok_c(p->env_data, guard_default)) return 0;

    /* Thread-local __dict__ lookup avoids allocating AttributeError on unset keys. */
    PyObject *bdict = PyObject_GetAttr(p->bscope, s_dunder_dict);
    if (!bdict) return -1;
    if (PyDict_CheckExact(bdict)) {
        PyObject *cur = PyDict_GetItem(bdict, s_current);
        if (cur && cur != Py_None) { Py_DECREF(bdict); return 0; }
        PyObject *fed = PyDict_GetItem(bdict, s_force_eager_depth);
        if (fed) {
            long depth = PyLong_AsLong(fed);
            if (depth == -1 && PyErr_Occurred()) {
                PyErr_Clear();
                Py_DECREF(bdict);
                return 0;
            }
            if (depth > 0) { Py_DECREF(bdict); return 0; }
        }
        Py_DECREF(bdict);
    } else {
        Py_DECREF(bdict);
        return 0;
    }

    PyObject *csdict = PyObject_GetAttr(p->cs, s_dunder_dict);
    if (!csdict) return -1;
    if (PyDict_CheckExact(csdict)) {
        PyObject *stk = PyDict_GetItem(csdict, s_stack);
        if (stk) {
            int st = PyObject_IsTrue(stk);
            Py_DECREF(csdict);
            if (st < 0) return -1;
            if (st) return 0;
        } else {
            Py_DECREF(csdict);
        }
    } else {
        Py_DECREF(csdict);
        return 0;
    }

    PyObject *tmp = call_noargs(p->gcap);
    if (!tmp) return -1;
    int cap_on = PyObject_IsTrue(tmp);
    Py_DECREF(tmp);
    if (cap_on < 0) return -1;
    if (cap_on) return 0;

    tmp = call_noargs(p->scap);
    if (!tmp) return -1;
    cap_on = PyObject_IsTrue(tmp);
    Py_DECREF(tmp);
    if (cap_on < 0) return -1;
    if (cap_on) return 0;

    if (PyDict_GetItem(p->bmod_dict, s_compile) != p->def_compile ||
        PyDict_GetItem(p->bmod_dict, s_Driver) != p->def_drv ||
        PyDict_GetItem(p->bmod_dict, s_guard_enabled) != p->def_guard ||
        PyDict_GetItem(p->bmod_dict, s_stats_on) != p->def_stats) {
        return 0;
    }

    if (PyDict_GetItem(p->compile_cache, p->compile_key) != p->info ||
        PyDict_GetItem(p->driver_insts, p->launch_dev_obj) != p->drv) {
        return 0;
    }

    tmp = call_noargs(p->jt_cur_dev);
    if (!tmp) return -1;
    long cur_dev = PyLong_AsLong(tmp);
    Py_DECREF(tmp);
    if (cur_dev == -1 && PyErr_Occurred()) return -1;
    if (cur_dev != p->launch_dev) return 0;

    return active_user_stream_is_default(p);
}

/* Validate one Var operand against VarSpec (type, dtype, device/placement, numel > 0).
 * Returns 1 on pass, 0 on mismatch, -1 on Python exception. */
static int validate_var_spec(const FastPlan *p, const VarSpec *vs, PyObject *v) {
    if (!v || Py_TYPE(v) != vs->vtype ||
        !type_version_matches(vs->vtype, vs->vtype_ver)) {
        return 0;
    }
    PyObject *dt = get_fast_attr(v, vs->get_dtype, vs->clo_dtype, s_dtype);
    if (!dt) return -1;
    int dt_ok = (dt == vs->exp_dt);
    if (!dt_ok && Py_TYPE(dt) == Py_TYPE(vs->exp_dt)) {
        dt_ok = PyObject_RichCompareBool(dt, vs->exp_dt, Py_EQ);
        if (dt_ok < 0) {
            Py_DECREF(dt);
            return -1;
        }
    }
    Py_DECREF(dt);
    if (!dt_ok) return 0;

    PyObject *dev_obj = get_fast_attr(v, vs->get_dev_id, vs->clo_dev_id, s_device_id);
    if (!dev_obj) return -1;
    long vid = PyLong_AsLong(dev_obj);
    Py_DECREF(dev_obj);
    if (vid == -1 && PyErr_Occurred()) return -1;
    if (vid != p->launch_dev) {
        if (vid >= 0) return 0;
        PyObject *pb_obj = get_fast_attr(v, vs->get_pb, vs->clo_pb, s_placement_backend);
        if (!pb_obj) return -1;
        long pb = PyLong_AsLong(pb_obj);
        Py_DECREF(pb_obj);
        if (pb == -1 && PyErr_Occurred()) return -1;
        if (pb != 1) {
            if (pb != -1) return 0;
            PyObject *uc = PyObject_GetAttr(p->jt_flags, s_use_cuda);
            if (!uc) return -1;
            int uct = PyObject_IsTrue(uc);
            Py_DECREF(uc);
            if (uct < 0) return -1;
            if (!uct) return 0;
        }
    }

    PyObject *num_obj = vs->numel_noargs
        ? vs->fn_numel(v, NULL)
        : PyObject_CallMethodNoArgs(v, s_numel);
    if (!num_obj) return -1;
    long long nel = PyLong_AsLongLong(num_obj);
    Py_DECREF(num_obj);
    if (nel == -1 && PyErr_Occurred()) return -1;
    if (nel <= 0) return 0;
    return 1;
}

/* Validate and bit-pack one scalar argument into *slot_out. Returns 1 on pass, 0 on mismatch. */
static int validate_and_pack_scalar(const ScalarSpec *ss, PyObject *s, uint64_t *slot_out) {
    if (!s) return 0;
    if (ss->exp_type == FP_SCALAR_INT) {
        if (!PyLong_CheckExact(s)) return 0;
        if (ss->is_u64) {
            unsigned long long uv = PyLong_AsUnsignedLongLong(s);
            if (uv == (unsigned long long)-1 && PyErr_Occurred()) {
                PyErr_Clear();
                return 0;
            }
            if ((uint64_t)uv < ss->u64_lo) return 0;
            if (ss->exp_div16 >= 0 && (((uv & 15ULL) == 0) != ss->exp_div16)) return 0;
            *slot_out = (uint64_t)uv;
            return 1;
        }
        int overflow = 0;
        long long iv = PyLong_AsLongLongAndOverflow(s, &overflow);
        if (overflow != 0) return 0;
        if (ss->has_bounds && (iv < ss->int_lo || iv > ss->int_hi_incl)) return 0;
        if (ss->has_excl && (iv >= ss->excl_lo && iv <= ss->excl_hi_incl)) return 0;
        if (ss->exp_div16 >= 0 && (((iv & 15LL) == 0) != ss->exp_div16)) return 0;
        if (ss->pack_kind == FP_PACK_I32) {
            *slot_out = (uint64_t)(uint32_t)iv;
        } else if (ss->pack_kind == FP_PACK_I64) {
            *slot_out = (uint64_t)iv;
        } else if (ss->pack_kind == FP_PACK_FP32) {
            *slot_out = (uint64_t)double_to_f32_bits((double)iv);
        } else {
            double dv = (double)iv;
            uint64_t u64;
            memcpy(&u64, &dv, sizeof(u64));
            *slot_out = u64;
        }
        return 1;
    }
    if (ss->exp_type == FP_SCALAR_FLOAT) {
        if (!PyFloat_CheckExact(s)) return 0;
        double dv = PyFloat_AS_DOUBLE(s);
        if (ss->pack_kind == FP_PACK_FP32) {
            *slot_out = (uint64_t)double_to_f32_bits(dv);
        } else {
            uint64_t u64;
            memcpy(&u64, &dv, sizeof(u64));
            *slot_out = u64;
        }
        return 1;
    }
    if (!PyBool_Check(s)) return 0;
    int bv = (s == Py_True) ? 1 : 0;
    if (ss->pack_kind == FP_PACK_I32 || ss->pack_kind == FP_PACK_I64) {
        *slot_out = (uint64_t)bv;
    } else if (ss->pack_kind == FP_PACK_FP32) {
        *slot_out = (uint64_t)double_to_f32_bits(bv ? 1.0 : 0.0);
    } else {
        double dv = bv ? 1.0 : 0.0;
        uint64_t u64;
        memcpy(&u64, &dv, sizeof(u64));
        *slot_out = u64;
    }
    return 1;
}

/* Execute one FastPlan.
 * Returns:
 *   1: launch / zero-grid noop hit (*out_fallback == NULL)
 *   0: pre-grid guard miss (callable grid was NOT invoked; *out_fallback == NULL)
 *   2: post-grid fallback (callable grid WAS invoked once; *out_fallback owns
 *      (gres, meta, all_kw_snap) for AT mode or (gres, meta) for HEUR mode)
 *  -1: Python exception (*out_fallback == NULL)
 */
static int fast_plan_exec(FastPlan *p, PyObject *owner, PyObject *args,
                          PyObject *kwargs, PyObject **out_fallback) {
    *out_fallback = NULL;
    if (!p->bmod_dict || PyTuple_GET_SIZE(args) != p->n_pos || PyDict_GET_SIZE(kwargs) != p->n_kw) {
        return 0;
    }

    /* 1. Const checks first for instant rejection on alternating variants. */
    for (Py_ssize_t i = 0; i < p->n_consts; i++) {
        const ConstCheckSpec *c = &p->consts[i];
        PyObject *v = fetch_arg(c->is_kw, c->pos_idx, c->kw_key, args, kwargs);
        if (!v || !check_value(&c->vc, v)) return 0;
    }

    /* 2. Warmup & grid checks. */
    if (p->has_warmup_kw) {
        PyObject *w = PyDict_GetItem(kwargs, s_warmup);
        if (!w) return 0;
        int wt = PyObject_IsTrue(w);
        if (wt < 0) return -1;
        if (wt != 0) return 0;
    }
    PyObject *grid_obj = PyDict_GetItem(kwargs, s_grid);
    if (!grid_obj) return 0;
    int grid_is_call = PyCallable_Check(grid_obj) ? 1 : 0;
    if (grid_is_call != p->is_callable_grid) return 0;

    /* 3. Caller kwarg key match (exact insertion order for Autotuner, exact key-set otherwise). */
    if (p->n_kw_order > 0) {
        Py_ssize_t pos = 0, ki = 0;
        PyObject *dk = NULL, *dv = NULL;
        while (PyDict_Next(kwargs, &pos, &dk, &dv)) {
            if (ki >= p->n_kw_order) return 0;
            PyObject *exp_k = p->kw_order_keys[ki++];
            if (dk != exp_k) {
                if (!PyUnicode_CheckExact(dk) || PyUnicode_Compare(dk, exp_k) != 0) {
                    return 0;
                }
            }
        }
        if (ki != p->n_kw_order) return 0;
    } else {
        for (Py_ssize_t i = 0; i < p->n_extra_kw; i++) {
            if (!PyDict_GetItem(kwargs, p->extra_kw_keys[i])) return 0;
        }
    }

    /* 4. Environment, batch, capture, monkeypatch, cache, driver, device, user-stream guards. */
    int rg = check_runtime_guards(p);
    if (rg <= 0) return rg;

    /* 5. Owner -> JITFunction guards. */
    if (Py_TYPE(owner) != p->owner_cls ||
        !type_version_matches(p->owner_cls, p->owner_cls_ver)) {
        return 0;
    }
    PyObject *owner_dict = PyObject_GenericGetDict(owner, NULL);
    if (!owner_dict || !PyDict_CheckExact(owner_dict)) {
        PyErr_Clear();
        Py_XDECREF(owner_dict);
        return 0;
    }
    if (PyDict_GetItem(owner_dict, s_fn) != p->jitfn) {
        Py_DECREF(owner_dict);
        return 0;
    }

    if (Py_TYPE(p->jitfn) != p->jitfn_cls ||
        !type_version_matches(p->jitfn_cls, p->jitfn_cls_ver)) {
        Py_DECREF(owner_dict);
        return 0;
    }
    PyObject *jdict = PyObject_GenericGetDict(p->jitfn, NULL);
    if (!jdict || !PyDict_CheckExact(jdict)) {
        PyErr_Clear();
        Py_XDECREF(jdict);
        Py_DECREF(owner_dict);
        return 0;
    }
    int jit_ok = (PyDict_GetItem(jdict, s_params) == p->params_ref &&
                  PyDict_GetItem(jdict, s_signature) == p->sig_ref);
    Py_DECREF(jdict);
    if (!jit_ok) { Py_DECREF(owner_dict); return 0; }

    /* 6. Autotuner Config mutation checks. */
    if (p->mode == FP_MODE_AT) {
        PyObject *cfg = p->exp_cfg;
        if (Py_TYPE(cfg) != p->exp_cfg_cls ||
            !type_version_matches(p->exp_cfg_cls, p->exp_cfg_cls_ver) ||
            _PyType_Lookup(p->exp_cfg_cls, s_all_kwargs) != p->orig_all_kw) {
            Py_DECREF(owner_dict);
            return 0;
        }
        PyObject *cdict = PyObject_GenericGetDict(cfg, NULL);
        if (!cdict || !PyDict_CheckExact(cdict)) {
            PyErr_Clear();
            Py_XDECREF(cdict);
            Py_DECREF(owner_dict);
            return 0;
        }
        if (PyDict_GetItem(cdict, s_all_kwargs) != NULL) {
            Py_DECREF(cdict); Py_DECREF(owner_dict); return 0;
        }
        PyObject *ph = PyDict_GetItem(cdict, s_pre_hook);
        if (ph != Py_None) {
            if (ph != NULL) { Py_DECREF(cdict); Py_DECREF(owner_dict); return 0; }
            int err = 0;
            PyObject *pha = getattr_optional(cfg, s_pre_hook, &err);
            if (err) { Py_DECREF(cdict); Py_DECREF(owner_dict); return -1; }
            int ok = (pha == NULL || pha == Py_None);
            Py_XDECREF(pha);
            if (!ok) { Py_DECREF(cdict); Py_DECREF(owner_dict); return 0; }
        }
        PyObject *iro = PyDict_GetItem(cdict, s_ir_override);
        if (iro != Py_None) {
            if (iro != NULL) { Py_DECREF(cdict); Py_DECREF(owner_dict); return 0; }
            int err = 0;
            PyObject *iroa = getattr_optional(cfg, s_ir_override, &err);
            if (err) { Py_DECREF(cdict); Py_DECREF(owner_dict); return -1; }
            int ok = (iroa == NULL || iroa == Py_None);
            Py_XDECREF(iroa);
            if (!ok) { Py_DECREF(cdict); Py_DECREF(owner_dict); return 0; }
        }
        for (int i = 0; i < p->n_cfg_attrs; i++) {
            PyObject *av = PyDict_GetItem(cdict, p->cfg_attrs[i].key);
            if (av) {
                if (!check_value(&p->cfg_attrs[i].vc, av)) {
                    Py_DECREF(cdict); Py_DECREF(owner_dict); return 0;
                }
            } else {
                int err = 0;
                PyObject *ava = getattr_optional(cfg, p->cfg_attrs[i].key, &err);
                if (err) { Py_DECREF(cdict); Py_DECREF(owner_dict); return -1; }
                int ok = check_value(&p->cfg_attrs[i].vc, ava ? ava : Py_None);
                Py_XDECREF(ava);
                if (!ok) { Py_DECREF(cdict); Py_DECREF(owner_dict); return 0; }
            }
        }
        PyObject *ckw = PyDict_GetItem(cdict, s_kwargs);
        Py_DECREF(cdict);
        if (ckw != p->exp_ckw || !PyDict_CheckExact(ckw) ||
            PyDict_GET_SIZE(ckw) != p->n_cfg_kw) {
            Py_DECREF(owner_dict);
            return 0;
        }
        for (Py_ssize_t i = 0; i < p->n_cfg_kw; i++) {
            PyObject *cv = PyDict_GetItem(ckw, p->cfg_kw_checks[i].key);
            if (!cv || !check_value(&p->cfg_kw_checks[i].vc, cv)) {
                Py_DECREF(owner_dict);
                return 0;
            }
        }
    }

    /* 7. Initial Var argument validation (type, dtype, device, numel). */
    PyObject *vars_arr[FP_MAX_SLOTS];
    for (Py_ssize_t vi = 0; vi < p->n_vars; vi++) {
        const VarSpec *vs = &p->vars[vi];
        PyObject *v = fetch_arg(vs->is_kw, vs->pos_idx, vs->kw_key, args, kwargs);
        int vr = validate_var_spec(p, vs, v);
        if (vr <= 0) {
            Py_DECREF(owner_dict);
            return vr;
        }
        vars_arr[vi] = v;
    }

    /* 8. Autotuner extra checks + cache lookup (defer best_config write until scalars match). */
    if (p->mode == FP_MODE_AT) {
        for (Py_ssize_t ei = 0; ei < p->n_extra_at; ei++) {
            const ExtraATCheck *ec = &p->extra_at[ei];
            PyObject *v = fetch_arg(ec->is_kw, ec->pos_idx, ec->kw_key, args, kwargs);
            if (!v) { Py_DECREF(owner_dict); return 0; }
            if (ec->kind == 0) {
                if (!is_scalar_at_type(v)) { Py_DECREF(owner_dict); return 0; }
            } else {
                if (Py_TYPE(v) != ec->vtype ||
                    !type_version_matches(ec->vtype, ec->vtype_ver)) {
                    Py_DECREF(owner_dict);
                    return 0;
                }
                PyObject *dt = get_fast_attr(v, ec->get_dtype, ec->clo_dtype, s_dtype);
                if (!dt) { Py_DECREF(owner_dict); return -1; }
                int ok = (dt == ec->exp_dt);
                if (!ok && Py_TYPE(dt) == Py_TYPE(ec->exp_dt)) {
                    ok = PyObject_RichCompareBool(dt, ec->exp_dt, Py_EQ);
                    if (ok < 0) {
                        Py_DECREF(dt);
                        Py_DECREF(owner_dict);
                        return -1;
                    }
                }
                Py_DECREF(dt);
                if (!ok) { Py_DECREF(owner_dict); return 0; }
            }
        }
        PyObject *at_cache = PyDict_GetItem(owner_dict, s_cache);
        if (!at_cache || !PyDict_CheckExact(at_cache)) {
            Py_DECREF(owner_dict);
            return 0;
        }
        PyObject *hit = NULL;
        if (p->static_at_key) {
            hit = PyDict_GetItem(at_cache, p->static_at_key);
        } else {
            PyObject *kt = PyTuple_New(p->n_at_key);
            if (!kt) { Py_DECREF(owner_dict); return -1; }
            for (Py_ssize_t ki = 0; ki < p->n_at_key; ki++) {
                const ATKeyElem *ke = &p->at_key_elems[ki];
                PyObject *elem = ke->is_const
                    ? ke->const_obj
                    : fetch_arg(ke->is_kw, ke->pos_idx, ke->kw_key, args, kwargs);
                if (!elem) {
                    Py_DECREF(kt);
                    Py_DECREF(owner_dict);
                    return 0;
                }
                Py_INCREF(elem);
                PyTuple_SET_ITEM(kt, ki, elem);
            }
            hit = PyDict_GetItem(at_cache, kt);
            Py_DECREF(kt);
        }
        if (hit != p->exp_cfg) {
            Py_DECREF(owner_dict);
            return 0;
        }
    }

    /* 9. Initial scalar argument validation & bit-packing into slots[]. */
    uint64_t slots[FP_MAX_SLOTS];
    PyObject *scalars_arr[FP_MAX_SLOTS];
    for (Py_ssize_t si = 0; si < p->n_scalars; si++) {
        const ScalarSpec *ss = &p->scalars[si];
        PyObject *s = (ss->is_kw == 2)
            ? ss->const_val
            : fetch_arg(ss->is_kw, ss->pos_idx, ss->kw_key, args, kwargs);
        if (!validate_and_pack_scalar(ss, s, &slots[ss->slot_idx])) {
            Py_DECREF(owner_dict);
            return 0;
        }
        scalars_arr[si] = s;
    }

    /* All pre-grid guards matched! Publish Autotuner.best_config before calling grid(meta)
     * so callbacks observing best_config match Native Triton semantics. */
    if (p->mode == FP_MODE_AT) {
        if (PyDict_GetItem(owner_dict, s_best_config) != p->exp_cfg) {
            if (PyDict_SetItem(owner_dict, s_best_config, p->exp_cfg) < 0) {
                Py_DECREF(owner_dict);
                return -1;
            }
        }
    }
    Py_DECREF(owner_dict);

    /* 10. Evaluate grid (exactly once) and rebind/revalidate any runtime mutations in meta. */
    unsigned gx = 1, gy = 1, gz = 1;
    PyObject *meta = NULL;
    PyObject *gres = NULL;
    PyObject *owned_vars[FP_MAX_SLOTS];
    int has_owned_vars = 0;
    int called_grid = 0;

    if (p->is_callable_grid) {
        if (p->n_vars > 0) {
            memset(owned_vars, 0, (size_t)p->n_vars * sizeof(PyObject *));
            has_owned_vars = 1;
        }
        meta = PyDict_Copy(p->meta_template);
        if (!meta) return -1;
        for (Py_ssize_t di = 0; di < p->n_dyn_meta; di++) {
            const DynMetaSpec *dm = &p->dyn_meta[di];
            PyObject *val = dm->is_var ? vars_arr[dm->idx] : scalars_arr[dm->idx];
            if (PyDict_SetItem(meta, dm->name, val) < 0) {
                Py_DECREF(meta);
                return -1;
            }
        }
        gres = call_onearg(grid_obj, meta);
        if (!gres) {
            Py_DECREF(meta);
            return -1;
        }
        called_grid = 1;

        /* Re-check runtime environment/device/stream in case grid(meta) mutated global state. */
        int rg2 = check_runtime_guards(p);
        if (rg2 < 0) goto err_post_grid;
        if (rg2 == 0) goto post_grid_fallback;

        /* Rebind any mutated runtime tensor/scalar args from meta and revalidate them. */
        for (Py_ssize_t di = 0; di < p->n_dyn_meta; di++) {
            const DynMetaSpec *dm = &p->dyn_meta[di];
            PyObject *new_val = PyDict_GetItem(meta, dm->name);
            if (dm->is_var) {
                PyObject *orig_v = vars_arr[dm->idx];
                if (new_val != NULL && new_val != orig_v) {
                    Py_INCREF(new_val);
                    Py_XDECREF(owned_vars[dm->idx]);
                    owned_vars[dm->idx] = new_val;
                    vars_arr[dm->idx] = new_val;
                }
                /* Always revalidate post-grid (handles both rebinding AND in-place Var mutation). */
                int vr = validate_var_spec(p, &p->vars[dm->idx], vars_arr[dm->idx]);
                if (vr < 0) goto err_post_grid;
                if (vr == 0) goto post_grid_fallback;
            } else {
                PyObject *orig_s = scalars_arr[dm->idx];
                if (new_val != NULL && new_val != orig_s) {
                    scalars_arr[dm->idx] = new_val;
                    if (!validate_and_pack_scalar(&p->scalars[dm->idx], new_val,
                                                  &slots[p->scalars[dm->idx].slot_idx])) {
                        goto post_grid_fallback;
                    }
                }
            }
        }

        if (parse_grid_obj(gres, &gx, &gy, &gz) != 0) {
            goto post_grid_fallback;
        }
    } else {
        if (parse_grid_obj(grid_obj, &gx, &gy, &gz) != 0) return 0;
    }

    if (gx == 0 || gy == 0 || gz == 0) {
        if (has_owned_vars) {
            for (Py_ssize_t k = 0; k < p->n_vars; k++) Py_XDECREF(owned_vars[k]);
        }
        Py_XDECREF(gres);
        Py_XDECREF(meta);
        return 1;
    }

    /* 11. Check readiness AFTER grid(meta), sync unfinished Vars, preserve step readers,
     * extract device pointers, and revalidate alignment. */
    if (p->n_vars > 0) {
        uint8_t var_fin[FP_MAX_SLOTS];
        int all_finished = 1;
        for (Py_ssize_t vi = 0; vi < p->n_vars; vi++) {
            const VarSpec *vs = &p->vars[vi];
            PyObject *fin_obj = get_fast_attr(vars_arr[vi], vs->get_fin, vs->clo_fin, s_is_finished);
            if (!fin_obj) goto err_post_grid;
            int fin = (fin_obj == Py_True) ? 1 : (fin_obj == Py_False ? 0 : PyObject_IsTrue(fin_obj));
            Py_DECREF(fin_obj);
            if (fin < 0) goto err_post_grid;
            var_fin[vi] = (uint8_t)fin;
            if (!fin) all_finished = 0;
        }
        if (!all_finished) {
            PyObject *ulist = PyList_New(0);
            if (!ulist) goto err_post_grid;
            for (Py_ssize_t vi = 0; vi < p->n_vars; vi++) {
                if (!var_fin[vi]) {
                    if (PyList_Append(ulist, vars_arr[vi]) < 0) {
                        Py_DECREF(ulist);
                        goto err_post_grid;
                    }
                }
            }
            PyObject *cur_sync = (p->jt_mod_dict && PyDict_CheckExact(p->jt_mod_dict))
                ? PyDict_GetItem(p->jt_mod_dict, s_sync)
                : NULL;
            if (!cur_sync) cur_sync = p->sync_fn;
#if PY_VERSION_HEX >= 0x03090000
            PyObject *sargs[3] = {ulist, Py_False, Py_False};
            PyObject *sres = PyObject_Vectorcall(cur_sync, sargs, 3, NULL);
#else
            PyObject *sres = PyObject_CallFunctionObjArgs(cur_sync, ulist, Py_False, Py_False, NULL);
#endif
            Py_DECREF(ulist);
            if (!sres) goto err_post_grid;
            Py_DECREF(sres);
        }
        PyObject *vtup = PyTuple_New(p->n_vars);
        if (!vtup) goto err_post_grid;
        for (Py_ssize_t vi = 0; vi < p->n_vars; vi++) {
            Py_INCREF(vars_arr[vi]);
            PyTuple_SET_ITEM(vtup, vi, vars_arr[vi]);
        }
        PyObject *pres = call_onearg(p->preserve_fn, vtup);
        Py_DECREF(vtup);
        if (!pres) goto err_post_grid;
        Py_DECREF(pres);

        for (Py_ssize_t vi = 0; vi < p->n_vars; vi++) {
            const VarSpec *vs = &p->vars[vi];
            PyObject *pobj = get_fast_attr(vars_arr[vi], vs->get_ptr, vs->clo_ptr, s_device_ptr_ready);
            if (!pobj) goto err_post_grid;
            unsigned long long ptr = PyLong_AsUnsignedLongLong(pobj);
            Py_DECREF(pobj);
            if (ptr == (unsigned long long)-1 && PyErr_Occurred()) goto err_post_grid;
            if (ptr == 0 ||
                (vs->exp_align == 1 && (ptr & 15ULL) != 0) ||
                (vs->exp_align == 0 && (ptr & 15ULL) == 0)) {
                if (called_grid) goto post_grid_fallback;
                return 0;
            }
            slots[vs->slot_idx] = (uint64_t)ptr;
        }
    }

    /* 12. Zero null scratch slots and call cuLaunchKernel directly! */
    if (!g_launch && load_cuda() != 0) {
        PyErr_SetString(PyExc_RuntimeError, "cuLaunchKernel is not available");
        goto err_post_grid;
    }
    int base_slots = p->total_slots - p->n_null_scratch;
    for (int i = base_slots; i < p->total_slots; i++) {
        slots[i] = 0;
    }
    void *argv[FP_MAX_SLOTS];
    for (int i = 0; i < p->total_slots; i++) {
        argv[i] = &slots[i];
    }
    LaunchArgs launch = {p->func_ptr, gx, gy, gz, p->bx, 1, 1, p->shared, argv};
    int rc = guarded_launch(&launch, p->stream_ptr);
    if (rc < 0) goto err_post_grid;
    if (has_owned_vars) {
        for (Py_ssize_t k = 0; k < p->n_vars; k++) Py_XDECREF(owned_vars[k]);
    }
    Py_XDECREF(gres);
    Py_XDECREF(meta);
    if (rc != 0) {
        PyErr_Format(p->err_cls, "cuLaunchKernel -> cudaError %d", rc);
        return -1;
    }
    return 1;

post_grid_fallback:
    if (has_owned_vars) {
        for (Py_ssize_t k = 0; k < p->n_vars; k++) Py_XDECREF(owned_vars[k]);
    }
    {
        PyObject *fb = (p->mode == FP_MODE_AT)
            ? PyTuple_Pack(3, gres, meta, p->all_kw_snap)
            : PyTuple_Pack(2, gres, meta);
        Py_DECREF(gres);
        Py_DECREF(meta);
        if (!fb) return -1;
        *out_fallback = fb;
        return 2;
    }

err_post_grid:
    if (has_owned_vars) {
        for (Py_ssize_t k = 0; k < p->n_vars; k++) Py_XDECREF(owned_vars[k]);
    }
    Py_XDECREF(gres);
    Py_XDECREF(meta);
    return -1;
}

static int FastPlan_traverse(FastPlan *p, visitproc visit, void *arg) {
    Py_VISIT(p->bmod_dict);
    Py_VISIT(p->env_data);
    Py_VISIT(p->bscope);
    Py_VISIT(p->cs);
    Py_VISIT(p->gcap);
    Py_VISIT(p->scap);
    Py_VISIT(p->jt_cur_dev);
    Py_VISIT(p->jt_core_dict);
    Py_VISIT(p->jt_mod_dict);
    Py_VISIT(p->sync_fn);
    Py_VISIT(p->preserve_fn);
    Py_VISIT(p->jt_flags);
    Py_VISIT(p->def_compile);
    Py_VISIT(p->def_drv);
    Py_VISIT(p->def_guard);
    Py_VISIT(p->def_stats);
    Py_VISIT(p->jitfn);
    Py_VISIT((PyObject *)p->owner_cls);
    Py_VISIT((PyObject *)p->jitfn_cls);
    Py_VISIT(p->compile_cache);
    Py_VISIT(p->compile_key);
    Py_VISIT(p->info);
    Py_VISIT(p->driver_insts);
    Py_VISIT(p->drv);
    Py_VISIT(p->params_ref);
    Py_VISIT(p->sig_ref);
    Py_VISIT(p->launch_dev_obj);
    Py_VISIT(p->err_cls);
    Py_VISIT(p->meta_template);
    Py_VISIT(p->exp_cfg);
    Py_VISIT((PyObject *)p->exp_cfg_cls);
    Py_VISIT(p->orig_all_kw);
    Py_VISIT(p->exp_ckw);
    Py_VISIT(p->all_kw_snap);
    Py_VISIT(p->static_at_key);

    for (int i = 0; i < p->n_cfg_attrs; i++) {
        Py_VISIT(p->cfg_attrs[i].key);
        Py_VISIT(p->cfg_attrs[i].vc.expected);
    }
    if (p->cfg_kw_checks) {
        for (Py_ssize_t i = 0; i < p->n_cfg_kw; i++) {
            Py_VISIT(p->cfg_kw_checks[i].key);
            Py_VISIT(p->cfg_kw_checks[i].vc.expected);
        }
    }
    if (p->extra_at) {
        for (Py_ssize_t i = 0; i < p->n_extra_at; i++) {
            Py_VISIT(p->extra_at[i].kw_key);
            Py_VISIT((PyObject *)p->extra_at[i].vtype);
            Py_VISIT(p->extra_at[i].exp_dt);
        }
    }
    if (p->at_key_elems) {
        for (Py_ssize_t i = 0; i < p->n_at_key; i++) {
            Py_VISIT(p->at_key_elems[i].kw_key);
            Py_VISIT(p->at_key_elems[i].const_obj);
        }
    }
    if (p->consts) {
        for (Py_ssize_t i = 0; i < p->n_consts; i++) {
            Py_VISIT(p->consts[i].kw_key);
            Py_VISIT(p->consts[i].vc.expected);
        }
    }
    if (p->vars) {
        for (Py_ssize_t i = 0; i < p->n_vars; i++) {
            Py_VISIT(p->vars[i].kw_key);
            Py_VISIT((PyObject *)p->vars[i].vtype);
            Py_VISIT(p->vars[i].exp_dt);
        }
    }
    if (p->scalars) {
        for (Py_ssize_t i = 0; i < p->n_scalars; i++) {
            Py_VISIT(p->scalars[i].kw_key);
            Py_VISIT(p->scalars[i].const_val);
        }
    }
    if (p->extra_kw_keys) {
        for (Py_ssize_t i = 0; i < p->n_extra_kw; i++) {
            Py_VISIT(p->extra_kw_keys[i]);
        }
    }
    if (p->kw_order_keys) {
        for (Py_ssize_t i = 0; i < p->n_kw_order; i++) {
            Py_VISIT(p->kw_order_keys[i]);
        }
    }
    if (p->dyn_meta) {
        for (Py_ssize_t i = 0; i < p->n_dyn_meta; i++) {
            Py_VISIT(p->dyn_meta[i].name);
        }
    }
    return 0;
}

static int FastPlan_clear(FastPlan *p) {
    Py_CLEAR(p->bmod_dict);
    Py_CLEAR(p->env_data);
    Py_CLEAR(p->bscope);
    Py_CLEAR(p->cs);
    Py_CLEAR(p->gcap);
    Py_CLEAR(p->scap);
    Py_CLEAR(p->jt_cur_dev);
    Py_CLEAR(p->jt_core_dict);
    Py_CLEAR(p->jt_mod_dict);
    Py_CLEAR(p->sync_fn);
    Py_CLEAR(p->preserve_fn);
    Py_CLEAR(p->jt_flags);
    Py_CLEAR(p->def_compile);
    Py_CLEAR(p->def_drv);
    Py_CLEAR(p->def_guard);
    Py_CLEAR(p->def_stats);
    Py_CLEAR(p->jitfn);
    Py_CLEAR(p->owner_cls);
    Py_CLEAR(p->jitfn_cls);
    Py_CLEAR(p->compile_cache);
    Py_CLEAR(p->compile_key);
    Py_CLEAR(p->info);
    Py_CLEAR(p->driver_insts);
    Py_CLEAR(p->drv);
    Py_CLEAR(p->params_ref);
    Py_CLEAR(p->sig_ref);
    Py_CLEAR(p->launch_dev_obj);
    Py_CLEAR(p->err_cls);
    Py_CLEAR(p->meta_template);
    Py_CLEAR(p->exp_cfg);
    Py_CLEAR(p->exp_cfg_cls);
    Py_CLEAR(p->orig_all_kw);
    Py_CLEAR(p->exp_ckw);
    Py_CLEAR(p->all_kw_snap);
    Py_CLEAR(p->static_at_key);

    for (int i = 0; i < p->n_cfg_attrs; i++) {
        Py_CLEAR(p->cfg_attrs[i].key);
        Py_CLEAR(p->cfg_attrs[i].vc.expected);
    }
    if (p->cfg_kw_checks) {
        for (Py_ssize_t i = 0; i < p->n_cfg_kw; i++) {
            Py_CLEAR(p->cfg_kw_checks[i].key);
            Py_CLEAR(p->cfg_kw_checks[i].vc.expected);
        }
    }
    if (p->extra_at) {
        for (Py_ssize_t i = 0; i < p->n_extra_at; i++) {
            Py_CLEAR(p->extra_at[i].kw_key);
            Py_CLEAR(p->extra_at[i].vtype);
            Py_CLEAR(p->extra_at[i].exp_dt);
        }
    }
    if (p->at_key_elems) {
        for (Py_ssize_t i = 0; i < p->n_at_key; i++) {
            Py_CLEAR(p->at_key_elems[i].kw_key);
            Py_CLEAR(p->at_key_elems[i].const_obj);
        }
    }
    if (p->consts) {
        for (Py_ssize_t i = 0; i < p->n_consts; i++) {
            Py_CLEAR(p->consts[i].kw_key);
            Py_CLEAR(p->consts[i].vc.expected);
        }
    }
    if (p->vars) {
        for (Py_ssize_t i = 0; i < p->n_vars; i++) {
            Py_CLEAR(p->vars[i].kw_key);
            Py_CLEAR(p->vars[i].vtype);
            Py_CLEAR(p->vars[i].exp_dt);
        }
    }
    if (p->scalars) {
        for (Py_ssize_t i = 0; i < p->n_scalars; i++) {
            Py_CLEAR(p->scalars[i].kw_key);
            Py_CLEAR(p->scalars[i].const_val);
        }
    }
    if (p->extra_kw_keys) {
        for (Py_ssize_t i = 0; i < p->n_extra_kw; i++) {
            Py_CLEAR(p->extra_kw_keys[i]);
        }
    }
    if (p->kw_order_keys) {
        for (Py_ssize_t i = 0; i < p->n_kw_order; i++) {
            Py_CLEAR(p->kw_order_keys[i]);
        }
    }
    if (p->dyn_meta) {
        for (Py_ssize_t i = 0; i < p->n_dyn_meta; i++) {
            Py_CLEAR(p->dyn_meta[i].name);
        }
    }
    return 0;
}

static void FastPlan_dealloc(FastPlan *p) {
    PyObject_GC_UnTrack(p);
    FastPlan_clear(p);
    PyMem_Free(p->cfg_kw_checks); p->cfg_kw_checks = NULL;
    PyMem_Free(p->extra_at); p->extra_at = NULL;
    PyMem_Free(p->at_key_elems); p->at_key_elems = NULL;
    PyMem_Free(p->consts); p->consts = NULL;
    PyMem_Free(p->vars); p->vars = NULL;
    PyMem_Free(p->scalars); p->scalars = NULL;
    PyMem_Free(p->extra_kw_keys); p->extra_kw_keys = NULL;
    PyMem_Free(p->kw_order_keys); p->kw_order_keys = NULL;
    PyMem_Free(p->dyn_meta); p->dyn_meta = NULL;
    PyObject_GC_Del(p);
}

static PyTypeObject FastPlanType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_fastlaunch.FastPlan",
    .tp_basicsize = sizeof(FastPlan),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)FastPlan_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse = (traverseproc)FastPlan_traverse,
    .tp_clear = (inquiry)FastPlan_clear,
};

static PyObject *intern_unicode_ref(PyObject *obj) {
    if (!PyUnicode_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "expected str key");
        return NULL;
    }
    Py_INCREF(obj);
    PyUnicode_InternInPlace(&obj);
    return obj;
}

static PyObject *dict_req(PyObject *d, const char *name) {
    PyObject *v = PyDict_GetItemString(d, name);
    if (!v) {
        PyErr_Format(PyExc_KeyError, "missing FastPlan spec key '%s'", name);
        return NULL;
    }
    return v;
}

#define SET_OWNED_FIELD(dst, key) do { \
    PyObject *_v = dict_req(spec, (key)); \
    if (!_v) goto fail; \
    Py_INCREF(_v); \
    (dst) = _v; \
} while (0)

/* Build a FastPlan from a specification dict constructed by backend.py. */
static PyObject *make_plan(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 1 || !PyDict_CheckExact(args[0])) {
        PyErr_SetString(PyExc_TypeError, "make_plan(spec_dict) expects a dict");
        return NULL;
    }
    if (init_keys() != 0) return NULL;
    PyObject *spec = args[0];

    FastPlan *p = PyObject_GC_New(FastPlan, &FastPlanType);
    if (!p) return NULL;
    memset((char *)p + sizeof(PyObject), 0, sizeof(FastPlan) - sizeof(PyObject));
    PyObject_GC_Track(p);

    PyObject *v;
    v = dict_req(spec, "mode"); if (!v) goto fail;
    p->mode = (int)PyLong_AsLong(v);
    if (p->mode != FP_MODE_AT && p->mode != FP_MODE_HEUR) {
        PyErr_SetString(PyExc_ValueError, "invalid FastPlan mode");
        goto fail;
    }
    v = dict_req(spec, "n_pos"); if (!v) goto fail;
    p->n_pos = PyLong_AsSsize_t(v);
    v = dict_req(spec, "n_kw"); if (!v) goto fail;
    p->n_kw = PyLong_AsSsize_t(v);
    v = dict_req(spec, "has_warmup_kw"); if (!v) goto fail;
    p->has_warmup_kw = PyObject_IsTrue(v);
    v = dict_req(spec, "is_callable_grid"); if (!v) goto fail;
    p->is_callable_grid = PyObject_IsTrue(v);
    if (PyErr_Occurred()) goto fail;

    SET_OWNED_FIELD(p->bmod_dict, "bmod_dict");
    if (!PyDict_CheckExact(p->bmod_dict)) {
        PyErr_SetString(PyExc_TypeError, "bmod_dict must be dict");
        goto fail;
    }
    SET_OWNED_FIELD(p->env_data, "env_data");
    SET_OWNED_FIELD(p->bscope, "bscope");
    SET_OWNED_FIELD(p->cs, "cs");
    SET_OWNED_FIELD(p->gcap, "gcap");
    SET_OWNED_FIELD(p->scap, "scap");
    SET_OWNED_FIELD(p->jt_cur_dev, "jt_cur_dev");
    v = PyDict_GetItemString(spec, "jt_core_dict");
    if (v && v != Py_None) {
        if (!PyDict_CheckExact(v)) {
            PyErr_SetString(PyExc_TypeError, "jt_core_dict must be dict or None");
            goto fail;
        }
        Py_INCREF(v);
        p->jt_core_dict = v;
    }
    v = PyDict_GetItemString(spec, "jt_mod_dict");
    if (v && v != Py_None) {
        if (!PyDict_CheckExact(v)) {
            PyErr_SetString(PyExc_TypeError, "jt_mod_dict must be dict or None");
            goto fail;
        }
        Py_INCREF(v);
        p->jt_mod_dict = v;
    }
    SET_OWNED_FIELD(p->sync_fn, "sync_fn");
    SET_OWNED_FIELD(p->preserve_fn, "preserve_fn");
    SET_OWNED_FIELD(p->jt_flags, "jt_flags");
    SET_OWNED_FIELD(p->def_compile, "def_compile");
    SET_OWNED_FIELD(p->def_drv, "def_drv");
    SET_OWNED_FIELD(p->def_guard, "def_guard");
    SET_OWNED_FIELD(p->def_stats, "def_stats");
    SET_OWNED_FIELD(p->jitfn, "jitfn");
    SET_OWNED_FIELD(p->compile_cache, "compile_cache");
    SET_OWNED_FIELD(p->compile_key, "compile_key");
    SET_OWNED_FIELD(p->info, "info");
    SET_OWNED_FIELD(p->driver_insts, "driver_insts");
    SET_OWNED_FIELD(p->drv, "drv");
    SET_OWNED_FIELD(p->params_ref, "params_ref");
    SET_OWNED_FIELD(p->sig_ref, "sig_ref");
    SET_OWNED_FIELD(p->launch_dev_obj, "launch_dev");
    SET_OWNED_FIELD(p->err_cls, "err_cls");

    v = dict_req(spec, "owner_cls"); if (!v || !PyType_Check(v)) goto fail;
    Py_INCREF(v); p->owner_cls = (PyTypeObject *)v;
    /* Refuse C plan if owner or jitfn classes use data descriptors for checked attrs
     * or lack a valid tp_version_tag after _PyType_Lookup. */
    if (has_data_descr(p->owner_cls, s_fn) ||
        (p->mode == FP_MODE_AT && (has_data_descr(p->owner_cls, s_cache) ||
                                   has_data_descr(p->owner_cls, s_best_config)))) {
        Py_DECREF(p);
        Py_RETURN_NONE;
    }
    p->owner_cls_ver = valid_type_version(p->owner_cls);
    if (p->owner_cls_ver == 0) {
        Py_DECREF(p);
        Py_RETURN_NONE;
    }
    p->jitfn_cls = Py_TYPE(p->jitfn);
    Py_INCREF((PyObject *)p->jitfn_cls);
    if (has_data_descr(p->jitfn_cls, s_params) || has_data_descr(p->jitfn_cls, s_signature)) {
        Py_DECREF(p);
        Py_RETURN_NONE;
    }
    p->jitfn_cls_ver = valid_type_version(p->jitfn_cls);
    if (p->jitfn_cls_ver == 0) {
        Py_DECREF(p);
        Py_RETURN_NONE;
    }

    if (!PyDict_CheckExact(p->compile_cache) || !PyDict_CheckExact(p->driver_insts)) {
        PyErr_SetString(PyExc_TypeError, "compile_cache and driver_insts must be dicts");
        goto fail;
    }

    p->launch_dev = (int)PyLong_AsLong(p->launch_dev_obj);
    v = dict_req(spec, "func_val"); if (!v) goto fail;
    p->func_ptr = (void *)(uintptr_t)PyLong_AsUnsignedLongLong(v);
    v = dict_req(spec, "bx"); if (!v) goto fail;
    if (parse_u32(v, &p->bx) != 0) goto fail;
    v = dict_req(spec, "shared"); if (!v) goto fail;
    if (parse_u32(v, &p->shared) != 0) goto fail;
    v = dict_req(spec, "stream"); if (!v) goto fail;
    p->stream_ptr = (void *)(uintptr_t)PyLong_AsUnsignedLongLong(v);
    v = dict_req(spec, "total_slots"); if (!v) goto fail;
    p->total_slots = (int)PyLong_AsLong(v);
    v = dict_req(spec, "n_null_scratch"); if (!v) goto fail;
    p->n_null_scratch = (int)PyLong_AsLong(v);
    if (PyErr_Occurred()) goto fail;
    if (p->total_slots < 0 || p->total_slots > FP_MAX_SLOTS ||
        p->n_null_scratch < 0 || p->n_null_scratch > p->total_slots) {
        PyErr_SetString(PyExc_ValueError, "invalid slot counts");
        goto fail;
    }

    if (p->is_callable_grid) {
        SET_OWNED_FIELD(p->meta_template, "meta_template");
        if (!PyDict_CheckExact(p->meta_template)) {
            PyErr_SetString(PyExc_TypeError, "meta_template must be dict");
            goto fail;
        }
    }

    /* const_checks */
    v = dict_req(spec, "const_checks"); if (!v) goto fail;
    if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
    p->n_consts = PySequence_Fast_GET_SIZE(v);
    if (p->n_consts > 0) {
        p->consts = PyMem_Calloc((size_t)p->n_consts, sizeof(ConstCheckSpec));
        if (!p->consts) { PyErr_NoMemory(); goto fail; }
        PyObject **items = PySequence_Fast_ITEMS(v);
        for (Py_ssize_t i = 0; i < p->n_consts; i++) {
            PyObject *it = items[i];
            if (!PyTuple_CheckExact(it) || PyTuple_GET_SIZE(it) != 3) goto fail;
            p->consts[i].is_kw = PyObject_IsTrue(PyTuple_GET_ITEM(it, 0));
            if (p->consts[i].is_kw) {
                p->consts[i].kw_key = intern_unicode_ref(PyTuple_GET_ITEM(it, 1));
                if (!p->consts[i].kw_key) goto fail;
            } else {
                p->consts[i].pos_idx = PyLong_AsSsize_t(PyTuple_GET_ITEM(it, 1));
                if (p->consts[i].pos_idx < 0 || p->consts[i].pos_idx >= p->n_pos) goto fail;
            }
            init_value_check(&p->consts[i].vc, PyTuple_GET_ITEM(it, 2));
        }
    }

    /* var_specs */
    v = dict_req(spec, "var_specs"); if (!v) goto fail;
    if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
    p->n_vars = PySequence_Fast_GET_SIZE(v);
    if (p->n_vars > FP_MAX_SLOTS) goto fail;
    if (p->n_vars > 0) {
        p->vars = PyMem_Calloc((size_t)p->n_vars, sizeof(VarSpec));
        if (!p->vars) { PyErr_NoMemory(); goto fail; }
        PyObject **items = PySequence_Fast_ITEMS(v);
        for (Py_ssize_t i = 0; i < p->n_vars; i++) {
            PyObject *it = items[i];
            if (!PyTuple_CheckExact(it) || PyTuple_GET_SIZE(it) != 6) goto fail;
            VarSpec *vs = &p->vars[i];
            vs->is_kw = PyObject_IsTrue(PyTuple_GET_ITEM(it, 0));
            if (vs->is_kw) {
                vs->kw_key = intern_unicode_ref(PyTuple_GET_ITEM(it, 1));
                if (!vs->kw_key) goto fail;
            } else {
                vs->pos_idx = PyLong_AsSsize_t(PyTuple_GET_ITEM(it, 1));
                if (vs->pos_idx < 0 || vs->pos_idx >= p->n_pos) goto fail;
            }
            PyObject *vt = PyTuple_GET_ITEM(it, 2);
            if (!PyType_Check(vt)) goto fail;
            Py_INCREF(vt);
            vs->vtype = (PyTypeObject *)vt;
            vs->exp_dt = PyTuple_GET_ITEM(it, 3);
            Py_INCREF(vs->exp_dt);
            vs->exp_align = (int)PyLong_AsLong(PyTuple_GET_ITEM(it, 4));
            vs->slot_idx = (int)PyLong_AsLong(PyTuple_GET_ITEM(it, 5));
            if (PyErr_Occurred() || vs->slot_idx < 0 || vs->slot_idx >= p->total_slots) goto fail;
            resolve_getset(vs->vtype, s_dtype, &vs->get_dtype, &vs->clo_dtype);
            resolve_getset(vs->vtype, s_device_id, &vs->get_dev_id, &vs->clo_dev_id);
            resolve_getset(vs->vtype, s_placement_backend, &vs->get_pb, &vs->clo_pb);
            resolve_getset(vs->vtype, s_is_finished, &vs->get_fin, &vs->clo_fin);
            resolve_getset(vs->vtype, s_device_ptr_ready, &vs->get_ptr, &vs->clo_ptr);
            resolve_numel(vs->vtype, &vs->fn_numel, &vs->numel_noargs);
            vs->vtype_ver = valid_type_version(vs->vtype);
            if (vs->vtype_ver == 0) {
                Py_DECREF(p);
                Py_RETURN_NONE;
            }
        }
    }

    /* scalar_specs: (is_kw_mode, key_or_idx, const_val, exp_type, pack_kind,
     *                exp_div16, has_bounds, is_u64, u64_lo, int_lo, int_hi_incl,
     *                has_excl, excl_lo, excl_hi_incl, slot_idx) */
    v = dict_req(spec, "scalar_specs"); if (!v) goto fail;
    if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
    p->n_scalars = PySequence_Fast_GET_SIZE(v);
    if (p->n_scalars > FP_MAX_SLOTS) goto fail;
    if (p->n_scalars > 0) {
        p->scalars = PyMem_Calloc((size_t)p->n_scalars, sizeof(ScalarSpec));
        if (!p->scalars) { PyErr_NoMemory(); goto fail; }
        PyObject **items = PySequence_Fast_ITEMS(v);
        for (Py_ssize_t i = 0; i < p->n_scalars; i++) {
            PyObject *it = items[i];
            if (!PyTuple_CheckExact(it) || PyTuple_GET_SIZE(it) != 15) goto fail;
            ScalarSpec *ss = &p->scalars[i];
            ss->is_kw = (int)PyLong_AsLong(PyTuple_GET_ITEM(it, 0));
            if (ss->is_kw == 1) {
                ss->kw_key = intern_unicode_ref(PyTuple_GET_ITEM(it, 1));
                if (!ss->kw_key) goto fail;
            } else if (ss->is_kw == 0) {
                ss->pos_idx = PyLong_AsSsize_t(PyTuple_GET_ITEM(it, 1));
                if (ss->pos_idx < 0 || ss->pos_idx >= p->n_pos) goto fail;
            } else if (ss->is_kw == 2) {
                ss->const_val = PyTuple_GET_ITEM(it, 2);
                Py_INCREF(ss->const_val);
            } else {
                goto fail;
            }
            ss->exp_type = (int)PyLong_AsLong(PyTuple_GET_ITEM(it, 3));
            ss->pack_kind = (int)PyLong_AsLong(PyTuple_GET_ITEM(it, 4));
            ss->exp_div16 = (int)PyLong_AsLong(PyTuple_GET_ITEM(it, 5));
            ss->has_bounds = PyObject_IsTrue(PyTuple_GET_ITEM(it, 6));
            ss->is_u64 = PyObject_IsTrue(PyTuple_GET_ITEM(it, 7));
            if (ss->is_u64) {
                if (ss->pack_kind != FP_PACK_I64) goto fail;
                ss->u64_lo = (uint64_t)PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(it, 8));
            } else if (ss->has_bounds) {
                ss->int_lo = PyLong_AsLongLong(PyTuple_GET_ITEM(it, 9));
                ss->int_hi_incl = PyLong_AsLongLong(PyTuple_GET_ITEM(it, 10));
            }
            ss->has_excl = PyObject_IsTrue(PyTuple_GET_ITEM(it, 11));
            if (ss->has_excl) {
                ss->excl_lo = PyLong_AsLongLong(PyTuple_GET_ITEM(it, 12));
                ss->excl_hi_incl = PyLong_AsLongLong(PyTuple_GET_ITEM(it, 13));
            }
            ss->slot_idx = (int)PyLong_AsLong(PyTuple_GET_ITEM(it, 14));
            if (PyErr_Occurred() || ss->slot_idx < 0 || ss->slot_idx >= p->total_slots) goto fail;
        }
    }

    /* extra_kw_keys */
    v = dict_req(spec, "extra_kw_keys"); if (!v) goto fail;
    if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
    p->n_extra_kw = PySequence_Fast_GET_SIZE(v);
    if (p->n_extra_kw > 0) {
        p->extra_kw_keys = PyMem_Calloc((size_t)p->n_extra_kw, sizeof(PyObject *));
        if (!p->extra_kw_keys) { PyErr_NoMemory(); goto fail; }
        PyObject **items = PySequence_Fast_ITEMS(v);
        for (Py_ssize_t i = 0; i < p->n_extra_kw; i++) {
            p->extra_kw_keys[i] = intern_unicode_ref(items[i]);
            if (!p->extra_kw_keys[i]) goto fail;
        }
    }

    /* kw_order_keys (optional exact insertion-order guard, used by Autotuner) */
    v = PyDict_GetItemString(spec, "kw_order_keys");
    if (v && v != Py_None) {
        if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
        p->n_kw_order = PySequence_Fast_GET_SIZE(v);
        if (p->n_kw_order > 0) {
            p->kw_order_keys = PyMem_Calloc((size_t)p->n_kw_order, sizeof(PyObject *));
            if (!p->kw_order_keys) { PyErr_NoMemory(); goto fail; }
            PyObject **items = PySequence_Fast_ITEMS(v);
            for (Py_ssize_t i = 0; i < p->n_kw_order; i++) {
                p->kw_order_keys[i] = intern_unicode_ref(items[i]);
                if (!p->kw_order_keys[i]) goto fail;
            }
        }
    }

    /* dyn_meta */
    v = dict_req(spec, "dyn_meta"); if (!v) goto fail;
    if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
    p->n_dyn_meta = PySequence_Fast_GET_SIZE(v);
    if (p->n_dyn_meta > 0) {
        p->dyn_meta = PyMem_Calloc((size_t)p->n_dyn_meta, sizeof(DynMetaSpec));
        if (!p->dyn_meta) { PyErr_NoMemory(); goto fail; }
        PyObject **items = PySequence_Fast_ITEMS(v);
        for (Py_ssize_t i = 0; i < p->n_dyn_meta; i++) {
            PyObject *it = items[i];
            if (!PyTuple_CheckExact(it) || PyTuple_GET_SIZE(it) != 3) goto fail;
            p->dyn_meta[i].name = intern_unicode_ref(PyTuple_GET_ITEM(it, 0));
            if (!p->dyn_meta[i].name) goto fail;
            p->dyn_meta[i].is_var = PyObject_IsTrue(PyTuple_GET_ITEM(it, 1));
            p->dyn_meta[i].idx = (int)PyLong_AsLong(PyTuple_GET_ITEM(it, 2));
            if (PyErr_Occurred()) goto fail;
            if (p->dyn_meta[i].is_var) {
                if (p->dyn_meta[i].idx < 0 || p->dyn_meta[i].idx >= p->n_vars) goto fail;
            } else {
                if (p->dyn_meta[i].idx < 0 || p->dyn_meta[i].idx >= p->n_scalars) goto fail;
            }
        }
    }

    /* Autotuner-only fields */
    if (p->mode == FP_MODE_AT) {
        SET_OWNED_FIELD(p->exp_cfg, "exp_cfg");
        v = dict_req(spec, "exp_cfg_cls"); if (!v || !PyType_Check(v)) goto fail;
        Py_INCREF(v); p->exp_cfg_cls = (PyTypeObject *)v;
        if (has_data_descr(p->exp_cfg_cls, s_pre_hook) ||
            has_data_descr(p->exp_cfg_cls, s_ir_override) ||
            has_data_descr(p->exp_cfg_cls, s_kwargs) ||
            has_data_descr(p->exp_cfg_cls, s_all_kwargs)) {
            Py_DECREF(p);
            Py_RETURN_NONE;
        }
        SET_OWNED_FIELD(p->orig_all_kw, "orig_all_kw");
        SET_OWNED_FIELD(p->exp_ckw, "exp_ckw");
        v = PyDict_GetItemString(spec, "all_kw_snap");
        if (v != NULL) {
            if (!PyDict_CheckExact(v)) {
                PyErr_SetString(PyExc_TypeError, "all_kw_snap must be dict");
                goto fail;
            }
            Py_INCREF(v);
            p->all_kw_snap = v;
        } else {
            p->all_kw_snap = PyDict_New();
            if (!p->all_kw_snap) goto fail;
        }

        v = dict_req(spec, "cfg_attrs"); if (!v) goto fail;
        if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
        Py_ssize_t nca = PySequence_Fast_GET_SIZE(v);
        if (nca > 4) goto fail;
        p->n_cfg_attrs = (int)nca;
        PyObject **ca_items = PySequence_Fast_ITEMS(v);
        for (int i = 0; i < p->n_cfg_attrs; i++) {
            PyObject *it = ca_items[i];
            if (!PyTuple_CheckExact(it) || PyTuple_GET_SIZE(it) != 2) goto fail;
            p->cfg_attrs[i].key = intern_unicode_ref(PyTuple_GET_ITEM(it, 0));
            if (!p->cfg_attrs[i].key) goto fail;
            if (has_data_descr(p->exp_cfg_cls, p->cfg_attrs[i].key)) {
                Py_DECREF(p);
                Py_RETURN_NONE;
            }
            init_value_check(&p->cfg_attrs[i].vc, PyTuple_GET_ITEM(it, 1));
        }
        /* Snapshot exp_cfg_cls version AFTER all _PyType_Lookup calls on it. */
        p->exp_cfg_cls_ver = valid_type_version(p->exp_cfg_cls);
        if (p->exp_cfg_cls_ver == 0) {
            Py_DECREF(p);
            Py_RETURN_NONE;
        }

        v = dict_req(spec, "cfg_kw_checks"); if (!v) goto fail;
        if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
        p->n_cfg_kw = PySequence_Fast_GET_SIZE(v);
        if (p->n_cfg_kw > 0) {
            p->cfg_kw_checks = PyMem_Calloc((size_t)p->n_cfg_kw, sizeof(NamedValueCheck));
            if (!p->cfg_kw_checks) { PyErr_NoMemory(); goto fail; }
            PyObject **ck_items = PySequence_Fast_ITEMS(v);
            for (Py_ssize_t i = 0; i < p->n_cfg_kw; i++) {
                PyObject *it = ck_items[i];
                if (!PyTuple_CheckExact(it) || PyTuple_GET_SIZE(it) != 2) goto fail;
                p->cfg_kw_checks[i].key = intern_unicode_ref(PyTuple_GET_ITEM(it, 0));
                if (!p->cfg_kw_checks[i].key) goto fail;
                init_value_check(&p->cfg_kw_checks[i].vc, PyTuple_GET_ITEM(it, 1));
            }
        }

        v = dict_req(spec, "extra_at"); if (!v) goto fail;
        if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
        p->n_extra_at = PySequence_Fast_GET_SIZE(v);
        if (p->n_extra_at > 0) {
            p->extra_at = PyMem_Calloc((size_t)p->n_extra_at, sizeof(ExtraATCheck));
            if (!p->extra_at) { PyErr_NoMemory(); goto fail; }
            PyObject **ea_items = PySequence_Fast_ITEMS(v);
            for (Py_ssize_t i = 0; i < p->n_extra_at; i++) {
                PyObject *it = ea_items[i];
                if (!PyTuple_CheckExact(it) || PyTuple_GET_SIZE(it) < 3) goto fail;
                ExtraATCheck *ec = &p->extra_at[i];
                ec->is_kw = PyObject_IsTrue(PyTuple_GET_ITEM(it, 0));
                if (ec->is_kw) {
                    ec->kw_key = intern_unicode_ref(PyTuple_GET_ITEM(it, 1));
                    if (!ec->kw_key) goto fail;
                } else {
                    ec->pos_idx = PyLong_AsSsize_t(PyTuple_GET_ITEM(it, 1));
                    if (ec->pos_idx < 0 || ec->pos_idx >= p->n_pos) goto fail;
                }
                ec->kind = (int)PyLong_AsLong(PyTuple_GET_ITEM(it, 2));
                if (PyErr_Occurred() || (ec->kind != 0 && ec->kind != 1)) goto fail;
                if (ec->kind == 1) {
                    if (PyTuple_GET_SIZE(it) != 5) goto fail;
                    PyObject *vt = PyTuple_GET_ITEM(it, 3);
                    if (!PyType_Check(vt)) goto fail;
                    Py_INCREF(vt); ec->vtype = (PyTypeObject *)vt;
                    ec->exp_dt = PyTuple_GET_ITEM(it, 4);
                    Py_INCREF(ec->exp_dt);
                    resolve_getset(ec->vtype, s_dtype, &ec->get_dtype, &ec->clo_dtype);
                    ec->vtype_ver = valid_type_version(ec->vtype);
                    if (ec->vtype_ver == 0) {
                        Py_DECREF(p);
                        Py_RETURN_NONE;
                    }
                }
            }
        }

        v = dict_req(spec, "static_at_key"); if (!v) goto fail;
        if (v != Py_None) {
            if (!PyTuple_CheckExact(v)) goto fail;
            Py_INCREF(v);
            p->static_at_key = v;
        } else {
            v = dict_req(spec, "at_key_elems"); if (!v) goto fail;
            if (!PyList_CheckExact(v) && !PyTuple_CheckExact(v)) goto fail;
            p->n_at_key = PySequence_Fast_GET_SIZE(v);
            if (p->n_at_key > 0) {
                p->at_key_elems = PyMem_Calloc((size_t)p->n_at_key, sizeof(ATKeyElem));
                if (!p->at_key_elems) { PyErr_NoMemory(); goto fail; }
                PyObject **ak_items = PySequence_Fast_ITEMS(v);
                for (Py_ssize_t i = 0; i < p->n_at_key; i++) {
                    PyObject *it = ak_items[i];
                    if (!PyTuple_CheckExact(it) || PyTuple_GET_SIZE(it) < 2) goto fail;
                    ATKeyElem *ke = &p->at_key_elems[i];
                    ke->is_const = PyObject_IsTrue(PyTuple_GET_ITEM(it, 0));
                    if (ke->is_const) {
                        ke->const_obj = PyTuple_GET_ITEM(it, 1);
                        Py_INCREF(ke->const_obj);
                    } else {
                        if (PyTuple_GET_SIZE(it) != 3) goto fail;
                        ke->is_kw = PyObject_IsTrue(PyTuple_GET_ITEM(it, 1));
                        if (ke->is_kw) {
                            ke->kw_key = intern_unicode_ref(PyTuple_GET_ITEM(it, 2));
                            if (!ke->kw_key) goto fail;
                        } else {
                            ke->pos_idx = PyLong_AsSsize_t(PyTuple_GET_ITEM(it, 2));
                            if (ke->pos_idx < 0 || ke->pos_idx >= p->n_pos) goto fail;
                        }
                    }
                }
            }
        }
    }
    return (PyObject *)p;

fail:
    if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_ValueError, "invalid FastPlan specification");
    }
    Py_DECREF(p);
    return NULL;
}

#undef SET_OWNED_FIELD

/* dispatch_plans(plans_list, owner, args_tuple, kwargs_dict) -> True | False | (gres, meta[, all_kw]) */
static PyObject *dispatch_plans(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "dispatch_plans(plans, owner, args, kwargs) takes 4 arguments");
        return NULL;
    }
    PyObject *plans = args[0];
    PyObject *owner = args[1];
    PyObject *call_args = args[2];
    PyObject *call_kwargs = args[3];
    if (!PyList_CheckExact(plans) || !PyTuple_CheckExact(call_args) || !PyDict_CheckExact(call_kwargs)) {
        Py_RETURN_FALSE;
    }
    Py_ssize_t n = PyList_GET_SIZE(plans);
    for (Py_ssize_t i = 0; i < n && i < PyList_GET_SIZE(plans); i++) {
        PyObject *item = PyList_GET_ITEM(plans, i);
        if (!Py_IS_TYPE(item, &FastPlanType)) continue;
        Py_INCREF(item);
        PyObject *fallback = NULL;
        int rc = fast_plan_exec((FastPlan *)item, owner, call_args, call_kwargs, &fallback);
        if (rc < 0) {
            Py_DECREF(item);
            return NULL;
        }
        if (rc == 2) {
            Py_DECREF(item);
            return fallback;
        }
        if (rc == 1) {
            if (i > 1 && i < PyList_GET_SIZE(plans) && PyList_GET_ITEM(plans, i) == item) {
                PyObject *first = PyList_GET_ITEM(plans, 0);
                PyList_SET_ITEM(plans, 0, item);
                PyList_SET_ITEM(plans, i, first);
            }
            Py_DECREF(item);
            Py_RETURN_TRUE;
        }
        Py_DECREF(item);
    }
    Py_RETURN_FALSE;
}

static PyMethodDef methods[] = {
    {"bind_launch_guard", (PyCFunction)bind_launch_guard, METH_O,
     "Install Jittor's executor-owned direct-launch guard"},
    {"launch", (PyCFunction)(void (*)(void))fast_launch, METH_FASTCALL,
     "cuLaunchKernel(fn, grid, block, shared, stream, values)"},
    {"env_ok", (PyCFunction)(void (*)(void))fast_env_ok, METH_FASTCALL,
     "Check direct fast-launch environment flags in C"},
    {"make_plan", (PyCFunction)(void (*)(void))make_plan, METH_FASTCALL,
     "Compile a C-level FastPlan for Autotuner or Heuristics direct launch"},
    {"dispatch_plans", (PyCFunction)(void (*)(void))dispatch_plans, METH_FASTCALL,
     "Dispatch a list of C FastPlans with MRU promotion"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_fastlaunch", NULL, -1, methods,
    NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__fastlaunch(void) {
    if (PyType_Ready(&FastPlanType) < 0) {
        return NULL;
    }
    PyObject *m = PyModule_Create(&module);
    if (!m) return NULL;
    Py_INCREF(&FastPlanType);
    if (PyModule_AddObject(m, "FastPlan", (PyObject *)&FastPlanType) < 0) {
        Py_DECREF(&FastPlanType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
