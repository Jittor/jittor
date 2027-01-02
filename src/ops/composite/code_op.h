// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved. 
// Maintainers: Dun Liang <randonlang@gmail.com>. 
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <atomic>
#include <memory>
#include <mutex>
#include "core/node_pool.h"
#include "core/op.h"

namespace jittor {

typedef unordered_map<string,double> DataMap;
typedef SmallVector<double, 8> CodeScalars;

struct CodeOp;

int current_code_math_policy_tag();

struct CodeEntrySlot {
    std::atomic<int> state{0}; // 0=empty, 1=publishing, 2=ready
    jit_op_entry_t entry = nullptr;
    const void* nvrtc_kernel = nullptr;
    int backend = -1;
    int use_int64 = -1;
    int math_tag = -1;

    bool try_load(
        jit_op_entry_t& out_entry,
        const void*& out_nvrtc,
        int& out_backend,
        int& out_use_int64,
        int& out_math_tag
    ) const {
        if (state.load(std::memory_order_acquire) != 2) return false;
        out_entry = entry;
        out_nvrtc = nvrtc_kernel;
        out_backend = backend;
        out_use_int64 = use_int64;
        out_math_tag = math_tag;
        return out_entry != nullptr;
    }

    void try_publish(
        jit_op_entry_t in_entry,
        const void* in_nvrtc,
        int in_backend,
        int in_use_int64,
        int in_math_tag
    ) {
        if (!in_entry) return;
        int expected = 0;
        if (!state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel))
            return;
        entry = in_entry;
        nvrtc_kernel = in_nvrtc;
        backend = in_backend;
        use_int64 = in_use_int64;
        math_tag = in_math_tag;
        state.store(2, std::memory_order_release);
    }
};

struct CodeGradCache {
    vector<string> cpu_grad_src;
    string cpu_header;
    vector<string> cuda_grad_src;
    string cuda_header;

    struct TokenEntry {
        int v_index = 0;
        int n_in = 0;
        int n_out = 0;
        int out_index = 0;
        int aux_out_index = -1;
        uint64 in_mask = ~uint64(0);
        uint64 out_mask = ~uint64(0);
        const string* cpu_tok = nullptr;
        const string* cuda_tok = nullptr;
    };
    struct SlotEntry {
        uint64 key = 0;
        std::shared_ptr<CodeEntrySlot> slot;
    };

    std::mutex mu;
    SmallVector<TokenEntry, 8> token_entries;
    SmallVector<SlotEntry, 16> slot_entries;
    std::shared_ptr<const DataMap> forward_default_data;
    std::shared_ptr<const DataMap> single_grad_data;
    std::shared_ptr<const DataMap> multi_grad_data;

    bool has_grad() const { return !cpu_grad_src.empty() || !cuda_grad_src.empty(); }

    std::shared_ptr<CodeEntrySlot> get_or_create_slot(uint64 key) {
        std::lock_guard<std::mutex> lock(mu);
        for (const auto& e : slot_entries) {
            if (e.key == key) return e.slot;
        }
        if (slot_entries.size() >= 32) return nullptr;
        auto slot = std::make_shared<CodeEntrySlot>();
        slot_entries.push_back({key, slot});
        return slot;
    }
};

struct NativeCudaCode {
    void (*launch)(Var* const*, Var*, const NativeCudaCode&);
    int64 first = 0;
    int64 second = 0;
    double scalar = 0;
};

struct LinearEpilogueOffer {
    int64 rows = 0;
    int64 cin = 0;
    int64 cout = 0;
    NanoString dtype{};
    StorageVersionPtr x_ver_token;
    StorageVersionPtr w_ver_token;
    StorageVersionPtr b_ver_token;
    uint64 x_ver = 0;
    uint64 w_ver = 0;
    uint64 b_ver = 0;
    bool capture = false;
    bool active = false;
};

struct LinearEpilogueConsumer {
    const string* fused_cuda_source = nullptr;
    int64 rows = 0;
    int64 cin = 0;
    int64 cout = 0;
    NanoString dtype{};
    bool capture = false;
    bool active = false;
};

struct CodeOp : Op {
    JT_DECLARE_NODE_POOL()
    vector<Var*> _inputs;
    vector<Var*> _outputs;
    string cpu_src;
    vector<string> cpu_grad_src;
    string cpu_header;
    string cuda_src;
    vector<string> cuda_grad_src;
    string cuda_header;
    DataMap data;
    std::shared_ptr<const DataMap> shared_data;
    CodeScalars scalar_args;
    inline const DataMap& effective_data() const { return shared_data ? *shared_data : data; }
    string backend;
    bool order_bound_outputs = false;
    bool is_code_backward = false;
    bool debug_mode = false;
    inline bool is_debug_code() const { return debug_mode; }
    const string* prepared_cpu_source = nullptr;
    const string* prepared_cuda_source = nullptr;
    jit_op_entry_t cached_jit_entry = nullptr;
    const void* nvrtc_code_kernel = nullptr;
    int cached_entry_backend = -1;
    int cached_entry_use_int64 = -1;
    int cached_entry_math_tag = -1;
    std::shared_ptr<CodeEntrySlot> entry_cache_slot;
    std::shared_ptr<CodeGradCache> grad_cache;
    NativeCudaCode native_cuda_code{};
    LinearEpilogueOffer linear_epilogue_offer{};
    LinearEpilogueConsumer linear_epilogue_consumer{};
    bool has_custom_loop_options() const;
    bool cached_entry_matches(BackendId actual_backend);
    /**
    Code Operator for easily customized op.

    ----------------

    * [in] shape:   the output shape, a integer array
    
    * [in] dtype:   the output data type
    
    * [in] inputs:  A list of input jittor Vars
    
    * [in] cpu_src: cpu source code string, buildin value:

            *   in{x}, in{x}_shape{y}, in{x}_stride{y}, in{x}_type, in{x}_p, @in0(...)
            *   out{x}, out{x}_shape{y}, out{x}_stride{y}, out{x}_type, out{x}_p, @out0(...)
            *   out, out_shape{y}, out_stride{y}, out_type, out_p, @out(...)
    
    * [in] cpu_header: cpu header code string.

    * [in] cuda_src: cuda source code string.

    * [in] cuda_header: cuda header code string.
    * [in] backend: accelerator source provenance (cuda, acl, rocm, corex).
    *     Empty preserves the ordinary generated-source path; ACL SDK code
    *     requires backend="acl". The marker does not select a device and
    *     is inherited by gradient CodeOps. CPU source remains independent.

    ----------------
    
    Example-1::

        from jittor import Function
        import jittor as jt

        class Func(Function):
            def execute(self, x):
                self.save_vars = x
                return jt.code(x.shape, x.dtype, [x],
                    cpu_src='''
                        for (int i=0; i<in0_shape0; i++)
                            @out(i) = @in0(i)*@in0(i)*2;
                    ''')

            def grad(self, grad_x):
                x = self.save_vars
                return jt.code(x.shape, x.dtype, [x, grad_x],
                    cpu_src='''
                        for (int i=0; i<in0_shape0; i++)
                            @out(i) = @in1(i)*@in0(i)*4;
                    ''')

        a = jt.random([10])
        func = Func()
        b = func(a)
        print(b)
        print(jt.grad(b,a))

    Example-2::

        a = jt.array([3,2,1])
        b = jt.code(a.shape, a.dtype, [a],
            cpu_header="""
                #include <algorithm>
                @alias(a, in0)
                @alias(b, out)
            """,
            cpu_src="""
                for (int i=0; i<a_shape0; i++)
                    @b(i) = @a(i);
                std::sort(&@b(0), &@b(in0_shape0));
            """
        )
        assert (b.data==[1,2,3]).all()

    Example-3::

        #This example shows how to set multiple outputs in code op.
        a = jt.array([3,2,1])
        b,c = jt.code([(1,), (1,)], [a.dtype, a.dtype], [a],
            cpu_header="""
                #include <iostream>
                using namespace std;
            """,
            cpu_src="""
                @alias(a, in0)
                @alias(b, out0)
                @alias(c, out1)
                @b(0) = @c(0) = @a(0);
                for (int i=0; i<a_shape0; i++) {
                    @b(0) = std::min(@b(0), @a(i));
                    @c(0) = std::max(@c(0), @a(i));
                }
                cout << "min:" << @b(0) << " max:" << @c(0) << endl;
            """
        )
        assert b.data == 1, b
        assert c.data == 3, c

    Example-4::

        #This example shows how to use dynamic shape of jittor variables.
        a = jt.array([5,-4,3,-2,1])
        
        # negtive shape for max size of vary dimension
        b,c = jt.code([(-5,), (-5,)], [a.dtype, a.dtype], [a],
            cpu_src="""
                @alias(a, in0)
                @alias(b, out0)
                @alias(c, out1)
                int num_b=0, num_c=0;
                for (int i=0; i<a_shape0; i++) {
                    if (@a(i)>0)
                        @b(num_b++) = @a(i);
                    else
                        @c(num_c++) = @a(i);
                }
                b->set_shape({num_b});
                c->set_shape({num_c});
            """
        )
        assert (b.data == [5,3,1]).all()
        assert (c.data == [-4,-2]).all()

    Example-5::

        # This example shows how to customize code op
        # compilation flags, such as add include search
        # path, add definitions, or any command line options

        a = jt.random([10])
        b = jt.code(a.shape, a.dtype, [a],
            cpu_src='''
                @out0(0) = HAHAHA;
            ''')
        # HAHAHA is defined in flags below
        # /any/include/path can be change to any path you want to include
        b.compile_options = {"FLAGS: -DHAHAHA=233 -I/any/include/path ": 1}
        print(b[0])
        # will output 233

    Example-6::
    

        # This example shows how to pass custom data
        # into code op kernel without kernel recompiling.
        # In this example, the data {"x":123} canbe vary
        # and kernel will not recompile.
        # NOTE: the data type pass into kernel is float64
        # cast to int if you want

        a = jt.code([1], "float32", inputs=[], 
            data = {"x":123},
            cpu_src='''
                @out0(0) = data["x"];
            ''').sync()
        assert a.item() == 123

    CUDA Example-1::

        #This example shows how to use CUDA in code op.
        import jittor as jt
        from jittor import Function
        jt.flags.use_cuda = 1

        class Func(Function):
            def execute(self, a, b):
                self.save_vars = a, b
                return jt.code(a.shape, a.dtype, [a,b],
                    cuda_src='''
                        __global__ static void kernel1(@ARGS_DEF) {
                            @PRECALC
                            int i = threadIdx.x + blockIdx.x * blockDim.x;
                            int stride = blockDim.x * gridDim.x;
                            for (; i<in0_shape0; i+=stride)
                                @out(i) = @in0(i)*@in1(i);
                        }
                        kernel1<<<(in0_shape0-1)/1024+1, 1024>>>(@ARGS);
                    ''')

            def grad(self, grad):
                a, b = self.save_vars
                return jt.code([a.shape, b.shape], [a.dtype, b.dtype], [a, b, grad],
                    cuda_src='''
                        __global__ static void kernel2(@ARGS_DEF) {
                            @PRECALC
                            int i = threadIdx.x + blockIdx.x * blockDim.x;
                            int stride = blockDim.x * gridDim.x;
                            for (; i<in0_shape0; i+=stride) {
                                @out0(i) = @in2(i)*@in1(i);
                                @out1(i) = @in2(i)*@in0(i);
                            }
                        }
                        kernel2<<<(in0_shape0-1)/1024+1, 1024>>>(@ARGS);
                    ''')
                
        a = jt.random([100000])
        b = jt.random([100000])
        func = Func()
        c = func(a,b)
        print(c)
        print(jt.grad(c, [a, b]))

    CUDA Example-2::
    
        #This example shows how to use multi dimension data with CUDA.
        import jittor as jt
        from jittor import Function
        jt.flags.use_cuda = 1

        class Func(Function):
            def execute(self, a, b):
                self.save_vars = a, b
                return jt.code(a.shape, a.dtype, [a,b],
                    cuda_src='''
                        __global__ static void kernel1(@ARGS_DEF) {
                            @PRECALC
                            for (int i=blockIdx.x; i<in0_shape0; i+=gridDim.x)
                            for (int j=threadIdx.x; j<in0_shape1; j+=blockDim.x)
                                @out(i,j) = @in0(i,j)*@in1(i,j);
                        }
                        kernel1<<<32, 32>>>(@ARGS);
                    ''')

            def grad(self, grad):
                a, b = self.save_vars
                return jt.code([a.shape, b.shape], [a.dtype, b.dtype], [a, b, grad],
                    cuda_src='''
                        __global__ static void kernel2(@ARGS_DEF) {
                            @PRECALC
                            for (int i=blockIdx.x; i<in0_shape0; i+=gridDim.x)
                            for (int j=threadIdx.x; j<in0_shape1; j+=blockDim.x) {
                                @out0(i,j) = @in2(i,j)*@in1(i,j);
                                @out1(i,j) = @in2(i,j)*@in0(i,j);
                            }
                        }
                        kernel2<<<32, 32>>>(@ARGS);
                    ''')
                
        a = jt.random((100,100))
        b = jt.random((100,100))
        func = Func()
        c = func(a,b)
        print(c)
        print(jt.grad(c, [a, b]))
     */
    CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs={}, string&& cpu_src="", vector<string>&& cpu_grad_src={}, string&& cpu_header="", string&& cuda_src="", vector<string>&& cuda_grad_src={}, string&& cuda_header="", DataMap&& data={}, string&& backend="");

    // Native inference builders reuse a process-lifetime source token.
    // @pybind(None)
    CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs,
           const string* cuda_token, DataMap&& data, string&& backend);

    // Pre-interned handle constructor (single output, CPU and/or CUDA, inline scalars).
    // @pybind(None)
    CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs,
           const string* cpu_token, const string* cuda_token,
           CodeScalars&& scalar_args, DataMap&& data, string&& backend,
           std::shared_ptr<CodeEntrySlot> cache_slot,
           vector<string>&& cpu_grad_src, string&& cpu_header,
           vector<string>&& cuda_grad_src, string&& cuda_header,
           std::shared_ptr<CodeGradCache> grad_cache,
           std::shared_ptr<const DataMap> shared_data);

    // @attrs(multiple_outputs)
    CodeOp(vector<NanoVector>&& shapes, vector<NanoString>&& dtypes, vector<Var*>&& inputs={}, string&& cpu_src="", vector<string>&& cpu_grad_src={}, string&& cpu_header="", string&& cuda_src="", vector<string>&& cuda_grad_src={}, string&& cuda_header="", DataMap&& data={}, string&& backend="");

    // @pybind(None)
    // @attrs(multiple_outputs)
    CodeOp(vector<NanoVector>&& shapes, vector<NanoString>&& dtypes, vector<Var*>&& inputs,
           const string* cuda_token, DataMap&& data, string&& backend);

    // Pre-interned handle constructor (multiple outputs, CPU and/or CUDA, inline scalars).
    // @pybind(None)
    // @attrs(multiple_outputs)
    CodeOp(vector<NanoVector>&& shapes, vector<NanoString>&& dtypes, vector<Var*>&& inputs,
           const string* cpu_token, const string* cuda_token,
           CodeScalars&& scalar_args, DataMap&& data, string&& backend,
           std::shared_ptr<CodeEntrySlot> cache_slot,
           vector<string>&& cpu_grad_src, string&& cpu_header,
           vector<string>&& cuda_grad_src, string&& cuda_header,
           std::shared_ptr<CodeGradCache> grad_cache,
           std::shared_ptr<const DataMap> shared_data);

    // Internal CUDA source which reads every strided input through its layout.
    // @pybind(None)
    // @attrs(strided_inputs)
    CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs,
           const string* cuda_token, DataMap&& data, string&& backend, bool strided_inputs);

    /* Explicit-output form: the kernel writes into the given output Vars.

    The outputs are passed in and keep their own storage, shapes and dtypes;
    nothing is allocated for them. Each output must own writable storage that
    matches its shape -- a broadcast or a strided view whose storage is
    smaller than its shape cannot be written.

    The outputs are ordinary Vars, so the write is tracked by the graph:
    operations created afterwards that read them see the new values, and a
    second call accumulates on the first. Elements the kernel does not write
    keep their previous values.

    The kernel is one launch, so it may read and write the same buffer only
    when the regions are disjoint: no thread may read a region another
    thread writes in the same launch. An input and an output may share a Var
    as long as every thread keeps its reads out of the written regions.

    Returns the same output Vars, in order.

    Example::

        cache = jt.array(np.zeros((4, 8), dtype="float32"))
        row = jt.array(np.ones(8, dtype="float32"))
        with jt.flag_scope(use_cuda=0):
            jt.code([row], [cache], cpu_src="""
                for (int i=0; i<in0_shape0; ++i) @out0(2,i) = @in0(i);
            """)
        # cache[2] is now one, the other rows are still zero
    */
    // @attrs(multiple_outputs,replace_outputs)
    CodeOp(vector<Var*>&& inputs, vector<Var*>&& outputs, string&& cpu_src="", vector<string>&& cpu_grad_src={}, string&& cpu_header="", string&& cuda_src="", vector<string>&& cuda_grad_src={}, string&& cuda_header="", DataMap&& data={}, string&& backend="");


    void infer_shape() override;
    bool needs_concrete_shapes_for_grad() const override { return pending_dynamic_inputs; }
    const char* name() const override { return "code"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void grads(Var** douts, VarPtr* dins) override;
    void configure_grad();
    void init_multi_outputs(const vector<NanoVector>& shapes, const vector<NanoString>& dtypes);
    // @pybind(None)
    CodeOp(NanoVector shape, NanoString dtype, vector<Var*>&& inputs, NativeCudaCode native);
    bool try_fuse_linear_epilogue(bool planning_held);
    void graph_optimize() override;
    void run() override;
    DECLARE_jit_run;
};

} // jittor
